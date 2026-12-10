#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmProcessResult, ExposureMeanError, ExposureMeanPlan, SampleMetadata,
};
use filtergraph_cuda::{CudaExposureMean, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn split_exposure_ticks_adopt_once_and_keep_deferred_outputs_private() {
    const N: usize = 257;
    let plan = ExposureMeanPlan::new(N, 5, 8, 7, 1).unwrap();
    let mut workspace = plan.workspace();
    let mut gpu = CudaExposureMean::new(0, &plan).unwrap();
    let input_address = gpu.input_device_address();
    assert!(matches!(
        gpu.process(None),
        Err(Error::ExposureMean(
            ExposureMeanError::MissingSampleMetadata
        ))
    ));
    assert!(gpu.upload_input(&[0.0]).is_err());
    let mut expected = [0.0; N];
    let mut actual = [0.0; N];
    let mut has_publication = false;

    for (frame, (tick, intensity, invalid_tail, corrupt, offset)) in [
        (0, 2.0, false, false, 0),
        (1, 4.0, true, false, 0),
        (1, 4.0, false, false, 0),
        (2, 6.0, false, false, 1),
        (2, 6.0, false, false, 0),
        (3, 8.0, true, false, 0),
        (3, 8.0, false, false, 0),
        (4, f32::NAN, false, true, 0),
        (5, 10.0, false, false, 0),
        (6, 12.0, false, false, 0),
        (6, 14.0, false, false, 0),
        (7, 14.0, false, false, 0),
    ]
    .into_iter()
    .enumerate()
    {
        let mut input = [intensity; N];
        if invalid_tail {
            input[N - 1] = f32::NAN;
        }
        let sample = SampleMetadata::new(tick, offset).with_corrupted(corrupt);
        let cpu = plan.process(&mut expected, &mut workspace, &input, sample);
        let previous = gpu.output_device_address().ok();
        gpu.upload_input(&input).unwrap();
        let outcome = gpu.process(Some(sample));

        match cpu {
            Err(expected_error) => {
                assert!(
                    matches!(outcome, Err(Error::ExposureMean(actual)) if actual == expected_error)
                );
                assert_eq!(gpu.output_device_address().ok(), previous);
            }
            Ok(result) => {
                assert_eq!(outcome.unwrap(), result);
                if result.is_complete() {
                    has_publication = true;
                    assert_ne!(gpu.output_device_address().ok(), previous);
                } else {
                    assert_eq!(gpu.output_device_address().ok(), previous);
                }
            }
        }
        if has_publication {
            gpu.download_output(&mut actual).unwrap();
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        } else {
            assert!(gpu.output_device_address().is_err());
        }
        assert_eq!(gpu.input_device_address(), input_address);
        record(
            frame,
            cpu,
            has_publication.then_some(actual[0]),
            has_publication.then_some(actual[N - 1]),
        );
    }

    let published = gpu.output_device_address().unwrap();
    workspace.reset();
    gpu.reset();
    let input = [21.0; N];
    gpu.upload_input(&input).unwrap();
    let sample = SampleMetadata::new(0, 0);
    assert_eq!(
        gpu.process(Some(sample)).unwrap(),
        plan.process(&mut expected, &mut workspace, &input, sample)
            .unwrap()
    );
    assert_eq!(gpu.output_device_address().unwrap(), published);
    gpu.download_output(&mut actual).unwrap();
    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
}

fn record(
    frame: usize,
    result: Result<AlgorithmProcessResult, ExposureMeanError>,
    first: Option<f32>,
    last: Option<f32>,
) {
    let bits = |value: Option<f32>| {
        value.map_or_else(
            || String::from("-"),
            |value| format!("{:08x}", value.to_bits()),
        )
    };
    let outcome = match result {
        Ok(AlgorithmProcessResult::Complete {
            metadata: Some(sample),
        }) => {
            assert_eq!(sample.offset(), 0);
            assert!(sample.is_terminal());
            format!(
                "complete:{},{}",
                sample.sequence(),
                u8::from(sample.is_discontinuous())
            )
        }
        Ok(AlgorithmProcessResult::Deferred) => "deferred".into(),
        Err(ExposureMeanError::Offset) => "offset".into(),
        Err(ExposureMeanError::Sequence) => "sequence".into(),
        Err(ExposureMeanError::NonFiniteInput) => "nonfinite".into(),
        unexpected => panic!("{unexpected:?}"),
    };
    println!(
        "ORACLE exposure-{frame} {outcome} {},{}",
        bits(first),
        bits(last)
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn ignores_nonoverlapping_ticks_and_clamps_a_complete_maximum_mean() {
    let plan = ExposureMeanPlan::new(1, 2, 8, 2, 3).unwrap();
    let mut workspace = plan.workspace();
    let mut gpu = CudaExposureMean::new(0, &plan).unwrap();
    let mut expected = [0.0; 1];
    let mut actual = [0.0; 1];
    for (tick, value) in [f32::NAN, f32::MAX, f32::MAX, f32::INFINITY]
        .into_iter()
        .enumerate()
    {
        let sample = SampleMetadata::new(tick as u64, 0);
        gpu.upload_input(&[value]).unwrap();
        let cpu = plan
            .process(&mut expected, &mut workspace, &[value], sample)
            .unwrap();
        assert_eq!(gpu.process(Some(sample)).unwrap(), cpu);
        if tick >= 2 {
            gpu.download_output(&mut actual).unwrap();
            assert_eq!(actual.map(f32::to_bits), [f32::MAX.to_bits()]);
        }
    }

    let plan = ExposureMeanPlan::new(1, u64::MAX, u64::MAX, u64::MAX, 0).unwrap();
    let mut workspace = plan.workspace();
    let mut gpu = CudaExposureMean::new(0, &plan).unwrap();
    let sample = SampleMetadata::new(u64::MAX, 0);
    gpu.upload_input(&[f32::MAX]).unwrap();
    assert_eq!(
        gpu.process(Some(sample)).unwrap(),
        plan.process(&mut expected, &mut workspace, &[f32::MAX], sample)
            .unwrap(),
    );
    gpu.download_output(&mut actual).unwrap();
    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
}

#[test]
#[ignore = "requires a CUDA device"]
fn exposure_products_round_in_float64_before_accumulation() {
    // The exact Float64 product has a low-order term that rounds away.
    // Equal and opposite rounded products cancel to positive zero.
    let fast = (1_u64 << 53) + 3;
    let plan = ExposureMeanPlan::new(1, fast, 2 * fast, 2 * fast, 0).unwrap();
    let mut gpu = CudaExposureMean::new(0, &plan).unwrap();
    let intensity = f32::from_bits(0x3f80_0001);
    gpu.upload_input(&[intensity]).unwrap();
    assert_eq!(
        gpu.process(Some(SampleMetadata::new(0, 0))).unwrap(),
        AlgorithmProcessResult::deferred()
    );
    gpu.upload_input(&[-intensity]).unwrap();
    assert!(
        gpu.process(Some(SampleMetadata::new(1, 0)))
            .unwrap()
            .is_complete()
    );
    let mut output = [f32::NAN];
    gpu.download_output(&mut output).unwrap();
    assert_eq!(output.map(f32::to_bits), [0]);
    println!("ORACLE exposure-cancellation {:08x}", output[0].to_bits());
}
