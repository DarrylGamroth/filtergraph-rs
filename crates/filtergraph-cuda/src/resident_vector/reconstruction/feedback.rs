//! Cold selection of 32-part FP64 feedback projections.
//! Every trial owns private captures, status and publication slots.
use super::{Arguments, Buffers, CudaDenseVectorReconstructor as Dense, FeedbackKernel, Matrix};
use crate::{Error, driver::Stream};
use filtergraph_algorithms::{DenseVectorReconstructorPlan, GemvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

impl Buffers {
    // Called only with this node's owned vectors or its rebound group slots.
    pub(super) fn tile(
        &self,
        stream: &Arc<Stream>,
        input: [u64; 2],
        output: [u64; 2],
        compile: bool,
    ) -> Result<(), Error> {
        let Matrix::WideF32(weights) = &self.matrix else {
            return Err(Error::Invalid("missing feedback matrix"));
        };
        super::super::feedback_tile::feedback(
            stream,
            weights,
            input,
            output,
            self.kernel == FeedbackKernel::TileOneWarp,
            compile,
        )
    }
}

impl Dense {
    pub(crate) fn enqueue_group_tile(
        &self,
        stream: &Arc<Stream>,
        args: &Arguments,
    ) -> Result<(), Error> {
        let buffers = &self.replay.adopted().prepared.buffers;
        if buffers.kernel != FeedbackKernel::Oxide {
            // Use the validator's rebound operand, including a predecessor's
            // output when the group keeps that edge entirely on the device.
            let [input, output, _] = args.slices[..] else {
                return Err(Error::Invalid("unexpected feedback validator operands"));
            };
            buffers.tile(stream, input, output, false)?;
        }
        Ok(())
    }
}

fn sample(d: &mut Dense, input: &[f32]) -> Result<Vec<f32>, Error> {
    d.upload_input(input)?;
    d.process()?;
    let mut result = vec![0.; d.plan.rows()];
    d.download_output(&mut result)?;
    Ok(result)
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn qualify(d: &mut Dense, input: &[f32], expected: &[f32]) -> Result<bool, Error> {
    let result = sample(d, input)?;
    if !same_bits(&result, expected) {
        return Ok(false);
    }
    let n = input.len();
    let mut weights = vec![0.; n * expected.len()];
    for row in weights.chunks_exact_mut(n) {
        row[0] = 2.;
    }
    d.replace_reconstructor(&weights)?;
    let mut x = vec![f32::MAX; n];
    for (last, failure) in [
        (f32::MAX, GemvError::NonFiniteOutput),
        (f32::NAN, GemvError::NonFiniteInput),
    ] {
        x[n - 1] = last;
        d.upload_input(&x)?;
        match d.process() {
            Err(Error::Reconstruction(e)) if e == failure => (),
            Ok(_) | Err(Error::Reconstruction(_)) => return Ok(false),
            Err(e) => return Err(e),
        }
    }
    let mut retained = vec![0.; expected.len()];
    d.download_output(&mut retained)?;
    if !same_bits(&retained, &result) {
        return Ok(false);
    }
    if n >= 17 {
        for row in weights.chunks_exact_mut(n) {
            row[0] = (1u64 << 60) as f32;
            row[1] = 1.;
            row[16] = -row[0];
        }
        d.replace_reconstructor(&weights)?;
        x.fill(1.);
        if sample(d, &x)?.iter().any(|&v| v != 1.) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn median_replay(d: &mut Dense) -> Result<Duration, Error> {
    for _ in 0..16 {
        d.process()?;
    }
    let mut samples = [Duration::ZERO; 41];
    for sample in &mut samples {
        let start = Instant::now();
        d.process()?;
        *sample = start.elapsed();
    }
    Ok(*samples.select_nth_unstable(20).1)
}

// A wrong answer or an unsupported specialization only disqualifies the
// candidate. Never continue after a driver or capture failure.
fn candidate_score(result: Result<Option<Duration>, Error>) -> Result<Option<Duration>, Error> {
    match result {
        Err(
            Error::TileCompilation(_)
            | Error::Reconstruction(GemvError::NonFiniteInput | GemvError::NonFiniteOutput),
        ) => Ok(None),
        other => other,
    }
}

pub(super) fn select(
    device: usize,
    plan: &DenseVectorReconstructorPlan,
) -> Result<FeedbackKernel, Error> {
    use FeedbackKernel::*;
    let Some(weights) = plan.fp64_accumulation_coefficients() else {
        return Ok(Oxide);
    };
    let n = plan.columns();
    if n == 2 || plan.rows() >= (1 << 24) || weights.len() > i32::MAX as usize {
        return Ok(Oxide);
    }
    let probe: Vec<_> = (1..=n)
        .map(|i| ((i % 17) as f32 - 8.) / (16. * n as f32))
        .collect();
    let mut base = Dense::with_kernel(device, plan, Oxide)?;
    let expected = sample(&mut base, &probe)?;
    let mut best = median_replay(&mut base)?;
    drop(base);
    let mut winner = Oxide;
    for choice in [Tile, TileOneWarp] {
        let trial = || {
            let mut d = Dense::with_kernel(device, plan, choice)?;
            if !qualify(&mut d, &probe, &expected)? {
                return Ok(None);
            }
            d.replace_reconstructor(weights)?;
            let recovered = sample(&mut d, &probe)?;
            if !same_bits(&recovered, &expected) {
                return Ok(None);
            }
            median_replay(&mut d).map(Some)
        };
        if let Some(elapsed) = candidate_score(trial())?
            && elapsed < best
        {
            winner = choice;
            best = elapsed;
        }
    }
    Ok(winner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CudaExecutionGroup, CudaGraphBuilder,
        CudaGroupInput::{External, Link},
        CudaGroupNode, CudaGroupStage,
    };
    use filtergraph_algorithms::{
        DenseVectorReconstructorF32, DenseVectorReconstructorF32Configuration, schemas,
    };

    #[test]
    fn disqualify_numerical_mismatches_without_masking_execution_errors() {
        for e in [GemvError::NonFiniteInput, GemvError::NonFiniteOutput] {
            assert!(candidate_score(Err(e.into())).unwrap().is_none());
        }
        assert!(
            candidate_score(Err(Error::TileCompilation(String::new())))
                .unwrap()
                .is_none()
        );
        assert!(candidate_score(Err(Error::Invalid("capture failed"))).is_err());
        assert!(!same_bits(&[0.], &[-0.]));
    }

    fn check_fp32_boundary(d: &mut Dense, m: usize, n: usize) {
        let mut matrix = vec![0.; n * m];
        for row in matrix.chunks_exact_mut(n) {
            row[..2].fill(1.);
        }
        d.replace_reconstructor(&matrix).unwrap();
        let mut x = vec![0.; n];
        x[0] = f32::from_bits(1);
        assert_eq!(sample(d, &x).unwrap(), vec![x[0]; m]);
        // The FP32 overflow midpoint is exactly representable in the FP64 sum.
        let half_ulp = 2f32.powi(103);
        x[0] = f32::MAX;
        x[1] = half_ulp.next_down();
        assert_eq!(sample(d, &x).unwrap(), vec![f32::MAX; m]);
        x[1] = half_ulp;
        assert!(matches!(
            sample(d, &x),
            Err(Error::Reconstruction(GemvError::NonFiniteOutput))
        ));
        let mut retained = vec![0.; m];
        d.download_output(&mut retained).unwrap();
        assert_eq!(retained, vec![f32::MAX; m]);
    }

    #[test]
    #[ignore = "requires CUDA and the cuTile compiler with one-warp hint support"]
    fn force_each_feedback_graph_through_a_rebound_input() {
        for (m, n) in [(9usize, 129usize), (3, 519)] {
            let mut matrix = vec![0.; n * m];
            for (i, row) in matrix.chunks_exact_mut(n).enumerate() {
                row[3] = (1u64 << 60) as f32;
                row[1] = 1.;
                row[19] = -row[3];
                row[n - 1] = (i + 2) as f32;
            }
            let cpu =
                DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
                    input_count: n,
                    output_count: m,
                    initial_reconstructor: Some(matrix.clone()),
                    input_schema: schemas::NATIVE_PDM_CONSTRAINT_FEEDBACK_V1.into(),
                    output_schema: schemas::CONTROLLER_CONSTRAINT_FEEDBACK_V1.into(),
                    reconstructor_schema: "org.example.feedback/1".into(),
                    coefficient_storage: "fp32".into(),
                })
                .unwrap();
            for kernel in [
                FeedbackKernel::Oxide,
                FeedbackKernel::Tile,
                FeedbackKernel::TileOneWarp,
            ] {
                let mut dense = Dense::with_kernel(0, cpu.plan(), kernel).unwrap();
                assert_eq!(dense.feedback_kernel(), Some(kernel));
                assert!(dense.output_device_address().is_err());
                let mut x = vec![1.; n];
                let expected: Vec<_> = (0..m).map(|i| (i + 3) as f32).collect();
                assert!(!qualify(&mut dense, &x, &vec![0.; m]).unwrap());
                assert!(
                    qualify(&mut dense, &x, &expected).unwrap(),
                    "{kernel:?} {m}x{n}"
                );
                check_fp32_boundary(&mut dense, m, n);
                dense.replace_reconstructor(&matrix).unwrap();
                let mut builder = CudaGraphBuilder::new(0).unwrap();
                let input = builder.input_f32(n).unwrap();
                let output = builder.ndarray_copy_f32(&input).unwrap();
                let copy = builder.build_host(input, output).unwrap();
                let mut group = CudaExecutionGroup::new(
                    0,
                    vec![
                        CudaGroupNode {
                            stage: CudaGroupStage::Copy(Box::new(copy)),
                            inputs: vec![External],
                            outputs: vec![false],
                        },
                        CudaGroupNode {
                            stage: CudaGroupStage::Dense(Box::new(dense)),
                            inputs: vec![Link { node: 0, port: 0 }],
                            outputs: vec![true],
                        },
                    ],
                )
                .unwrap();
                for bad in [f32::INFINITY, f32::NAN, f32::MAX] {
                    x[n - 1] = 1.;
                    assert!(group.process_f32(&x).unwrap());
                    assert_eq!(group.output(1, 0).unwrap(), expected);
                    x[n - 1] = bad;
                    assert!(!group.process_f32(&x).unwrap());
                    assert!(group.output(1, 0).is_none());
                    group.reset();
                }
                x[n - 1] = 0.;
                assert!(group.process_f32(&x).unwrap());
                assert_eq!(group.output(1, 0).unwrap(), vec![1.; m]);
            }
            let tuned = Dense::new(0, cpu.plan()).unwrap();
            assert!(tuned.feedback_kernel().is_some());
            assert!(tuned.output_device_address().is_err());
        }
    }
}
