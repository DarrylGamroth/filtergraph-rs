#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, SampleMetadata, SccWeightedRegularizedReconstructionError as Disposition,
    SccWeightedRegularizedReconstructionPlan as Plan,
};
use filtergraph_cuda::{CudaSccWeightedRegularizedReconstructor, Error};

fn compare(
    plan: &Plan,
    gpu: &mut CudaSccWeightedRegularizedReconstructor,
    measurements: &[f32],
    weights: &[f32],
    metadata: Option<SampleMetadata>,
) -> Result<Vec<f32>, Disposition> {
    let mut expected = vec![f32::NAN; plan.controller_count()];
    let mut actual = expected.clone();
    gpu.upload_inputs(measurements, weights).unwrap();
    match plan.process(
        &mut expected,
        &mut plan.workspace(),
        (measurements, weights),
    ) {
        Ok(()) => {
            assert_eq!(gpu.process(metadata).unwrap().metadata(), metadata);
            gpu.download_output(&mut actual).unwrap();
            for (i, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(actual.to_bits(), expected.to_bits(), "coordinate {i}");
            }
            Ok(actual)
        }
        Err(expected) => {
            let actual = gpu.process(metadata);
            assert!(
                matches!(&actual, Err(Error::SccWeightedRegularizedReconstruction(e)) if *e == expected),
                "expected {expected:?}, got {actual:?}"
            );
            Err(expected)
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn rectangular_weighted_pcg_retains_ordered_float32_and_publication() {
    const N: usize = 273;
    const M: usize = 275;
    const L: usize = 274;
    let mut interaction = vec![0.; M * N];
    let mut regularization = vec![0.; L * N];
    for i in 0..N {
        interaction[i * N + i] = (1 + i % 4) as f32;
        interaction[(i + 2) * N + i] = -0.125;
        regularization[i * N + i] = 1.;
        regularization[(i + 1) * N + i] = -0.375;
    }
    let mut plan = Plan::new(M, N, L, interaction, regularization, 0.25, 64, 1e-6, 1e-8).unwrap();
    let mut gpu = CudaSccWeightedRegularizedReconstructor::new(0, &plan).unwrap();
    assert!(gpu.output_device_address().is_err());
    let mut y: Vec<_> = (0..M).map(|i| ((i % 19) as f32 - 9.) * 0.25).collect();
    let mut weights: Vec<_> = (0..M).map(|i| (1 + i % 3) as f32 * 0.5).collect();
    let metadata = SampleMetadata::new(10, 3);
    y[M - 1] = f32::NAN;
    weights[M - 1] = -0.;
    assert!(matches!(
        gpu.upload_inputs(&y, &weights[..32]),
        Err(Error::SccWeightedRegularizedReconstruction(
            Disposition::DimensionMismatch
        ))
    ));
    let expected = compare(&plan, &mut gpu, &y, &weights, Some(metadata)).unwrap();
    let published = gpu.output_device_address().unwrap();
    assert_eq!(gpu.published_metadata(), Some(metadata));

    y[2] = f32::INFINITY;
    weights[257] = -1.;
    assert_eq!(
        compare(&plan, &mut gpu, &y, &weights, None),
        Err(Disposition::InvalidMeasurement)
    );
    weights[2] = f32::NAN;
    assert_eq!(
        compare(&plan, &mut gpu, &y, &weights, None),
        Err(Disposition::InvalidWeight)
    );
    assert_eq!(gpu.output_device_address().unwrap(), published);
    assert_eq!(gpu.published_metadata(), Some(metadata));
    let mut retained = vec![0.; N];
    gpu.download_output(&mut retained).unwrap();
    assert_eq!(retained, expected);

    assert!(gpu.replace_interaction_matrix(&[0.]).is_err());
    let mut replacement = plan.interaction_matrix().to_vec();
    replacement[5] = f32::NAN;
    assert!(gpu.replace_interaction_matrix(&replacement).is_err());
    replacement[5] = 0.25;
    plan = plan.with_interaction_matrix(&replacement).unwrap();
    gpu.replace_interaction_matrix(&replacement).unwrap();
    y[2] = -0.5;
    weights[2] = 1.;
    weights[257] = 0.5;
    gpu.reset();
    assert_ne!(
        compare(&plan, &mut gpu, &y, &weights, None).unwrap(),
        expected
    );
    assert_ne!(gpu.output_device_address().unwrap(), published);

    weights.fill(0.);
    let zeros = compare(&plan, &mut gpu, &y, &weights, None).unwrap();
    assert!(zeros.iter().all(|x| x.to_bits() == 0));
    let zero_penalty = vec![0.; L * N];
    plan = plan.with_regularization_operator(&zero_penalty).unwrap();
    gpu.replace_regularization_operator(&zero_penalty).unwrap();
    assert_eq!(
        compare(&plan, &mut gpu, &y, &weights, None),
        Err(Disposition::SingularSystem)
    );
    gpu.download_output(&mut retained).unwrap();
    assert_eq!(retained, zeros);
}

#[test]
#[ignore = "requires a CUDA device"]
fn bounded_weighted_pcg_handles_iteration_exhaustion_and_float32_range() {
    let plan = Plan::new(
        2,
        2,
        1,
        vec![1., 0.5, 1., 2.],
        vec![1., 0.],
        0.25,
        1,
        1e-8,
        1e-8,
    )
    .unwrap();
    let mut gpu = CudaSccWeightedRegularizedReconstructor::new(0, &plan).unwrap();
    assert_eq!(
        compare(&plan, &mut gpu, &[1., -1.], &[1., 1.], None),
        Err(Disposition::NotConverged)
    );
    assert!(gpu.output_device_address().is_err());

    let plan = Plan::new(1, 1, 1, vec![1.], vec![0.], 0., 2, 1e-6, 1e-8).unwrap();
    let mut gpu = CudaSccWeightedRegularizedReconstructor::new(0, &plan).unwrap();
    for value in [f32::from_bits(1), -f32::from_bits(1), f32::MAX, -f32::MAX] {
        assert_eq!(
            compare(&plan, &mut gpu, &[value], &[1.], None),
            Ok(vec![value])
        );
    }
    assert_eq!(
        compare(&plan, &mut gpu, &[f32::MAX], &[2.], None),
        Err(Disposition::SingularSystem)
    );

    let plan = Plan::new(1, 1, 1, vec![0.5], vec![0.], 0., 2, 1e-6, 1e-8).unwrap();
    let mut gpu = CudaSccWeightedRegularizedReconstructor::new(0, &plan).unwrap();
    assert_eq!(
        compare(&plan, &mut gpu, &[f32::MAX], &[1.], None),
        Err(Disposition::SingularSystem)
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn converged_rescaling_failure_after_the_first_lane_stride_withholds_output() {
    const N: usize = 273;
    let mut interaction = vec![0.; N * N];
    for i in 0..N {
        interaction[i * N + i] = 1.;
    }
    interaction[N * N - 1] = 0.5;
    let plan = Plan::new(N, N, 1, interaction, vec![0.; N], 0., 4, 1e-6, 1e-8).unwrap();
    let mut gpu = CudaSccWeightedRegularizedReconstructor::new(0, &plan).unwrap();
    let mut y = vec![0.; N];
    y[N - 1] = 0.5;
    let weights = vec![1.; N];
    let metadata = SampleMetadata::new(12, 0);
    let expected = compare(&plan, &mut gpu, &y, &weights, Some(metadata)).unwrap();
    let address = gpu.output_device_address().unwrap();
    y[N - 1] = f32::MAX;
    assert_eq!(
        compare(&plan, &mut gpu, &y, &weights, None),
        Err(Disposition::SingularSystem)
    );
    assert_eq!(gpu.output_device_address().unwrap(), address);
    assert_eq!(gpu.published_metadata(), Some(metadata));
    let mut retained = vec![0.; N];
    gpu.download_output(&mut retained).unwrap();
    assert_eq!(retained, expected);
    y.fill(0.);
    assert_eq!(compare(&plan, &mut gpu, &y, &weights, None).unwrap(), y);
}
