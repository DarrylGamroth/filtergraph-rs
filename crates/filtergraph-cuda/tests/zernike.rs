#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, AlgorithmProcessResult, ZernikePupilSignalError as SampleError,
    ZernikePupilSignalF32Configuration, ZernikePupilSignalPlan,
};
use filtergraph_cuda::{CudaZernikePupilSignal, Error};

const SIGNATURE: u64 = 0x6789_abcd_0123_4567;
const NEXT_SIGNATURE: u64 = 0x789a_bcde_0123_4567;

fn fixture() -> ZernikePupilSignalF32Configuration {
    ZernikePupilSignalF32Configuration {
        image_size: (2, 3),
        zernike_pupil_support: Some(vec![true, true, false, true, true, false]),
        initial_reference_pupil_image: Some(vec![0.125, -0.25, 3., 0.5, 0., 4.]),
        normalization_policy: "mean-valid-flux".into(),
        incidence_flux: 4.,
        initial_calibration_signature: SIGNATURE,
    }
}

fn reject<T: std::fmt::Debug>(result: Result<T, Error>, expected: SampleError) {
    assert!(
        matches!(result, Err(Error::ZernikePupilSignal(actual)) if actual == expected),
        "{result:?}"
    );
}

fn addresses(gpu: &CudaZernikePupilSignal) -> (u64, u64) {
    (
        gpu.output_device_address().unwrap(),
        gpu.normalization_divisor_device_address().unwrap(),
    )
}

fn check_output(gpu: &mut CudaZernikePupilSignal, signal: &[f32], divisor: f32) {
    let mut actual = vec![f32::NAN; signal.len()];
    let mut actual_divisor = [f32::NAN];
    gpu.download_output(&mut actual).unwrap();
    gpu.download_normalization_divisor(&mut actual_divisor)
        .unwrap();
    assert_eq!(actual_divisor[0].to_bits(), divisor.to_bits());
    assert_eq!(
        actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        signal.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn mean_preserves_selected_order_and_publishes_each_divisor_with_its_signal() {
    let plan = ZernikePupilSignalPlan::new(fixture()).unwrap();
    let mut gpu = CudaZernikePupilSignal::new(0, &plan).unwrap();
    assert!(gpu.output_device_address().is_err());
    assert!(gpu.normalization_divisor_device_address().is_err());
    assert!(gpu.download_output(&mut [0.; 4]).is_err());
    assert!(gpu.download_normalization_divisor(&mut [0.]).is_err());
    reject(gpu.upload_input(&[0.; 5]), SampleError::Extent);

    // The widened sum retains all three units across cancellation.
    let input = [16_777_216., 1., 2., 1., -16_777_216., 3.];
    let mut workspace = plan.workspace();
    let mut expected = [0.; 4];
    let mut divisor = [0.];
    plan.process(
        (&mut expected, &mut divisor),
        &mut workspace,
        (&input, &[SIGNATURE]),
    )
    .unwrap();
    assert_eq!(divisor, [0.75]);
    gpu.upload_input(&input).unwrap();
    assert_eq!(
        gpu.process(SIGNATURE).unwrap(),
        AlgorithmProcessResult::complete()
    );
    check_output(&mut gpu, &expected, divisor[0]);
    let published = addresses(&gpu);
    assert_ne!(published.0, published.1);
    assert_ne!(published.0, gpu.input_device_address());
    assert_ne!(published.1, gpu.input_device_address());
    reject(gpu.download_output(&mut [0.; 6]), SampleError::Extent);
    reject(
        gpu.download_normalization_divisor(&mut [0.; 4]),
        SampleError::Extent,
    );

    for (frame, signature, expected_error) in [
        (
            [f32::NAN; 6],
            NEXT_SIGNATURE,
            SampleError::CalibrationMismatch,
        ),
        (
            [f32::MAX, f32::NAN, f32::MAX, f32::MAX, f32::MAX, 1.],
            SIGNATURE,
            SampleError::NonFiniteInput,
        ),
    ] {
        gpu.upload_input(&frame).unwrap();
        reject(gpu.process(signature), expected_error);
        assert_eq!(addresses(&gpu), published);
        check_output(&mut gpu, &expected, divisor[0]);
    }

    gpu.reset();
    assert_eq!(addresses(&gpu), published);
    gpu.upload_input(&[-1.; 6]).unwrap();
    gpu.process(SIGNATURE).unwrap();
    let next_publication = addresses(&gpu);
    assert_ne!(next_publication.0, published.0);
    assert_ne!(next_publication.1, published.1);
    check_output(&mut gpu, &[0.; 4], f32::EPSILON);

    // A negative mean is clamped at epsilon.
    gpu.upload_input(&[-f32::MAX; 6]).unwrap();
    gpu.process(SIGNATURE).unwrap();
    assert_eq!(addresses(&gpu), published);
    check_output(&mut gpu, &[0.; 4], f32::EPSILON);

    // The sum exceeds Float32 range but its mean is representable.
    gpu.upload_input(&[f32::MAX; 6]).unwrap();
    gpu.process(SIGNATURE).unwrap();
    check_output(&mut gpu, &[0.875, 1.25, 0.5, 1.], f32::MAX);
}

#[test]
#[ignore = "requires a CUDA device"]
fn replacement_preserves_extents_and_previous_publication_until_success() {
    let mut config = fixture();
    config.normalization_policy = "incidence-flux".into();
    let plan = ZernikePupilSignalPlan::new(config).unwrap();
    let mut gpu = CudaZernikePupilSignal::new(0, &plan).unwrap();
    let image = [8., 12., 16., 20., 24., 28.];
    gpu.upload_input(&image).unwrap();
    gpu.process(SIGNATURE).unwrap();
    let previous = [1.875, 5.25, 5.5, 4.];
    check_output(&mut gpu, &previous, 4.);
    let published = addresses(&gpu);

    let mut support = [false, true, true, true, false, true];
    let mut reference = [1., 2., 3., 4., 5., 6.];
    gpu.replace_support(&support).unwrap();
    gpu.replace_reference(&reference).unwrap();
    gpu.replace_incidence_flux(2.).unwrap();
    gpu.replace_calibration_signature(NEXT_SIGNATURE).unwrap();
    support.fill(false);
    reference.fill(f32::NAN);
    for result in [
        gpu.replace_support(&support),
        gpu.replace_support(&[true; 4]),
        gpu.replace_reference(&reference),
        gpu.replace_reference(&[0.; 4]),
        gpu.replace_incidence_flux(-1.),
        gpu.replace_incidence_flux(f32::INFINITY),
    ] {
        reject(result, SampleError::Configuration);
    }
    reject(gpu.process(SIGNATURE), SampleError::CalibrationMismatch);
    assert_eq!(addresses(&gpu), published);
    check_output(&mut gpu, &previous, 4.);
    gpu.process(NEXT_SIGNATURE).unwrap();
    let replaced = [6., 4., 5., 8.];
    check_output(&mut gpu, &replaced, 2.);

    let original_support = [true, false, true, true, true, false];
    let original_reference = [0.125, 3., 0., -0.25, 0.5, 4.];
    reject(
        gpu.replace_calibration(&original_support, &original_reference, -1., SIGNATURE),
        SampleError::Configuration,
    );
    reject(gpu.process(SIGNATURE), SampleError::CalibrationMismatch);
    gpu.process(NEXT_SIGNATURE).unwrap();
    check_output(&mut gpu, &replaced, 2.);

    gpu.replace_calibration(&original_support, &original_reference, 4., SIGNATURE)
        .unwrap();
    reject(
        gpu.process(NEXT_SIGNATURE),
        SampleError::CalibrationMismatch,
    );
    check_output(&mut gpu, &replaced, 2.);
    gpu.process(SIGNATURE).unwrap();
    check_output(&mut gpu, &previous, 4.);

    for d in [-0., 0., f32::EPSILON, f32::EPSILON.next_up()] {
        gpu.replace_incidence_flux(d).unwrap();
        gpu.process(SIGNATURE).unwrap();
        let expected = if d <= f32::EPSILON {
            [0.; 4]
        } else {
            [8. / d - 0.125, 20. / d + 0.25, 24. / d - 0.5, 16. / d]
        };
        check_output(&mut gpu, &expected, d);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn validates_unsampled_blocks_and_retains_both_outputs_after_signal_overflow() {
    const ROWS: usize = 13;
    const COLUMNS: usize = 47;
    const AREA: usize = ROWS * COLUMNS;
    let plan = ZernikePupilSignalPlan::new(ZernikePupilSignalF32Configuration {
        image_size: (ROWS, COLUMNS),
        zernike_pupil_support: Some((0..AREA).map(|i| i % 7 != 1 && i != AREA - 1).collect()),
        initial_reference_pupil_image: Some((0..AREA).map(|i| (i % 13) as f32 / 16.).collect()),
        normalization_policy: "incidence-flux".into(),
        incidence_flux: 0.5,
        initial_calibration_signature: SIGNATURE,
    })
    .unwrap();
    let mut gpu = CudaZernikePupilSignal::new(0, &plan).unwrap();
    let mut input: Vec<_> = (0..AREA).map(|i| (i % 23) as f32 / 64.).collect();
    input[0] = f32::from_bits(1);
    let mut expected = vec![0.; plan.selected_count()];
    let mut divisor = [0.];
    plan.process(
        (&mut expected, &mut divisor),
        &mut plan.workspace(),
        (&input, &[SIGNATURE]),
    )
    .unwrap();
    gpu.upload_input(&input).unwrap();
    gpu.process(SIGNATURE).unwrap();
    check_output(&mut gpu, &expected, divisor[0]);
    let published = addresses(&gpu);

    input[0] = f32::MAX;
    input[AREA - 1] = f32::INFINITY; // Outside support and in the last block.
    gpu.upload_input(&input).unwrap();
    reject(gpu.process(SIGNATURE), SampleError::NonFiniteInput);
    assert_eq!(addresses(&gpu), published);
    check_output(&mut gpu, &expected, divisor[0]);

    input[AREA - 1] = 0.;
    gpu.upload_input(&input).unwrap();
    reject(gpu.process(SIGNATURE), SampleError::NonFiniteOutput);
    assert_eq!(addresses(&gpu), published);
    check_output(&mut gpu, &expected, divisor[0]);

    input[0] = f32::from_bits(1);
    gpu.upload_input(&input).unwrap();
    gpu.process(SIGNATURE).unwrap();
    check_output(&mut gpu, &expected, divisor[0]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn mean_recovers_the_unit_across_tiles_and_includes_the_tail() {
    let plan = ZernikePupilSignalPlan::new(ZernikePupilSignalF32Configuration {
        image_size: (1, 259),
        zernike_pupil_support: None,
        initial_reference_pupil_image: None,
        ..fixture()
    })
    .unwrap();
    let mut input = [0.; 259];
    input[126..129].copy_from_slice(&[16_777_216., 1., -16_777_216.]);
    input[258] = 2.;
    let mut expected = [0.; 259];
    let mut divisor = [0.];
    plan.process(
        (&mut expected, &mut divisor),
        &mut plan.workspace(),
        (&input, &[SIGNATURE]),
    )
    .unwrap();
    assert_eq!(divisor, [3. / 259.]);
    let mut gpu = CudaZernikePupilSignal::new(0, &plan).unwrap();
    gpu.upload_input(&input).unwrap();
    gpu.process(SIGNATURE).unwrap();
    check_output(&mut gpu, &expected, divisor[0]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn parallel_mean_preserves_support_tree_and_recovers_after_rejection() {
    // The upper half cancels lane zero before combining lanes 1 and 2.
    // A serial Float64 accumulator would lose the unit at this magnitude.
    let mut support = vec![true; 260];
    support[3] = false;
    let plan = ZernikePupilSignalPlan::new(ZernikePupilSignalF32Configuration {
        image_size: (1, 260),
        zernike_pupil_support: Some(support.clone()),
        initial_reference_pupil_image: None,
        ..fixture()
    })
    .unwrap();
    let mut gpu = CudaZernikePupilSignal::new(0, &plan).unwrap();
    let mut image = [0.; 260];
    image[0] = (1_u64 << 60) as f32;
    image[1] = 1.;
    image[129] = -image[0];
    image[259] = 2.;
    let mut expected = [0.; 259];
    let mut divisor = [0.];
    plan.process(
        (&mut expected, &mut divisor),
        &mut plan.workspace(),
        (&image, &[SIGNATURE]),
    )
    .unwrap();
    assert_eq!(divisor, [3. / 259.]);
    gpu.upload_input(&image).unwrap();
    gpu.process(SIGNATURE).unwrap();
    check_output(&mut gpu, &expected, divisor[0]);
    image[3] = f32::NAN;
    gpu.upload_input(&image).unwrap();
    reject(gpu.process(SIGNATURE), SampleError::NonFiniteInput);
    check_output(&mut gpu, &expected, divisor[0]);

    support.swap(3, 259);
    gpu.replace_support(&support).unwrap();
    image[3] = 258.;
    gpu.upload_input(&image).unwrap();
    gpu.process(SIGNATURE).unwrap();
    // Removing the last sample and adding a new one shifts the negative
    // term into lane 129. Use the updated CPU plan for the resulting tree.
    plan.with_support(&support)
        .unwrap()
        .process(
            (&mut expected, &mut divisor),
            &mut plan.workspace(),
            (&image, &[SIGNATURE]),
        )
        .unwrap();
    check_output(&mut gpu, &expected, divisor[0]);
}
