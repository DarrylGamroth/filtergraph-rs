#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, AlgorithmProcessResult, BiOEdgeImageError, BiOEdgeImageF32Configuration,
    BiOEdgeImagePlan, PyramidImageError, PyramidImageF32Configuration, PyramidImagePlan,
};
use filtergraph_cuda::{CudaBiOEdgeImage, CudaPyramidImage, Error};

fn assert_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "element {i}");
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn pyramid_mean_preserves_reduction_and_checks_pixels_outside_support() {
    let origins = [[1, 1], [21, 2], [21, 25], [1, 26]];
    let mut support = vec![true; 19 * 21];
    support[398] = false;
    let plan = PyramidImagePlan::new(PyramidImageF32Configuration {
        image_size: (41, 49),
        pupil_size: (19, 21),
        pupil_origins: origins.to_vec(),
        i4q_support: Some(support),
        initial_reference_signal: None,
        initial_optical_gain: None,
        normalization_policy: "mean-valid-flux".into(),
        incidence_flux: f32::NAN,
    })
    .unwrap();
    let mut gpu = CudaPyramidImage::new(0, &plan).unwrap();
    let input_address = gpu.input_device_address();
    assert!(gpu.output_device_address().is_err());
    assert!(gpu.normalization_divisor_device_address().is_err());

    let mut input = [[1.; 49]; 41];
    input[40][48] = f32::NAN; // Outside every configured pupil.
    for (i, value) in [(0, 16_777_216.), (1, 1.), (256, -16_777_216.)] {
        input[1 + i % 19][1 + i / 19] = value;
    }
    let mut expected = vec![0.; plan.selected_count() * 2];
    let mut expected_divisor = [0.];
    plan.process(
        (&mut expected, &mut expected_divisor),
        &mut plan.workspace(),
        input.as_flattened(),
    )
    .unwrap();
    let mut actual = vec![f32::NAN; expected.len()];
    let mut actual_divisor = [f32::NAN];
    gpu.upload_input(input.as_flattened()).unwrap();
    assert_eq!(gpu.process().unwrap(), AlgorithmProcessResult::complete());
    gpu.download_output(&mut actual).unwrap();
    gpu.download_normalization_divisor(&mut actual_divisor)
        .unwrap();
    assert_bits(&actual, &expected);
    assert_bits(&actual_divisor, &expected_divisor);
    let published = gpu.output_device_address().unwrap();
    let published_divisor = gpu.normalization_divisor_device_address().unwrap();
    assert_ne!(published, published_divisor);
    assert_ne!(published, input_address);

    input[1][1] = f32::MAX;
    input[21][2] = -f32::MAX;
    input[1 + 256 % 19][1 + 256 / 19] = 1.;
    // The FP64 fallback recovers a finite X component from the raw FP32 overflow.
    plan.process(
        (&mut expected, &mut expected_divisor),
        &mut plan.workspace(),
        input.as_flattened(),
    )
    .unwrap();
    assert!(expected[0].is_finite() && expected[0] > f32::MAX / 3.);
    gpu.upload_input(input.as_flattened()).unwrap();
    gpu.process().unwrap();
    gpu.download_output(&mut actual).unwrap();
    gpu.download_normalization_divisor(&mut actual_divisor)
        .unwrap();
    assert_bits(&actual, &expected);
    assert_bits(&actual_divisor, &expected_divisor);
    assert_ne!(gpu.output_device_address().unwrap(), published);
    assert_ne!(
        gpu.normalization_divisor_device_address().unwrap(),
        published_divisor
    );
    let published = gpu.output_device_address().unwrap();
    let published_divisor = gpu.normalization_divisor_device_address().unwrap();

    let mut gain = vec![1.; expected.len()];
    gain[0] = 4.; // The calibrated X component is genuinely out of range.
    gpu.replace_gain(&gain).unwrap();
    input[39][45] = f32::INFINITY; // Unselected coordinate in the second CUDA block.
    gpu.upload_input(input.as_flattened()).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::PyramidImage(PyramidImageError::NonFiniteInput))
    ));
    input[39][45] = 1.;
    gpu.upload_input(input.as_flattened()).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::PyramidImage(PyramidImageError::NonFiniteOutput))
    ));
    input[21][2] = f32::MAX; // The current mean now overflows before signal evaluation.
    gpu.upload_input(input.as_flattened()).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::PyramidImage(PyramidImageError::InvalidNormalization))
    ));
    gpu.reset();
    assert_eq!(gpu.input_device_address(), input_address);
    assert_eq!(gpu.output_device_address().unwrap(), published);
    assert_eq!(
        gpu.normalization_divisor_device_address().unwrap(),
        published_divisor
    );
    gpu.download_output(&mut actual).unwrap();
    gpu.download_normalization_divisor(&mut actual_divisor)
        .unwrap();
    assert_bits(&actual, &expected);
    assert_bits(&actual_divisor, &expected_divisor);
}

#[test]
#[ignore = "requires a CUDA device"]
fn pyramid_incidence_replays_with_adopted_row_major_calibration() {
    let mut plan = PyramidImagePlan::new(PyramidImageF32Configuration {
        image_size: (8, 14),
        pupil_size: (2, 3),
        pupil_origins: vec![[1, 1], [4, 1], [4, 8], [1, 8]],
        i4q_support: Some(vec![true, false, true, true, false, false]),
        initial_reference_signal: Some(vec![0.125, -0.25, 0., 0., -0.5, 0.75]),
        initial_optical_gain: Some(vec![1., -2., 0.5, -0., 1.5, 2.]),
        normalization_policy: "incidence-flux".into(),
        incidence_flux: 13.,
    })
    .unwrap();
    let mut gpu = CudaPyramidImage::new(0, &plan).unwrap();
    let input: Vec<_> = (0..8 * 14).map(|x| ((x * 23 % 41) - 7) as f32).collect();
    assert!(matches!(
        gpu.upload_input(&input[..81]),
        Err(Error::PyramidImage(PyramidImageError::PortExtent))
    ));
    gpu.upload_input(&input).unwrap();
    let mut expected = [0.; 6];
    let mut expected_divisor = [0.];
    let mut actual = [0.; 6];
    let mut actual_divisor = [0.];
    let mut published = None;
    for replace in [false, true] {
        if replace {
            let (old_output, old_divisor) = published.unwrap();
            let mut origins = [0, 0, 2, 1, 3, 9, 3, 9]; // Legal overlapping regions.
            let mut support = [false, true, false, true, false, true];
            let mut reference = [3., -1., 0.5, -0.25, -0., 0.];
            let mut gain = [2., 0.25, -1., -2., -0., 0.];
            plan = plan
                .with_origins(&origins)
                .unwrap()
                .with_support(&support)
                .unwrap()
                .with_reference(&reference)
                .unwrap()
                .with_gain(&gain)
                .unwrap();
            gpu.replace_origins(&origins).unwrap();
            gpu.replace_support(&support).unwrap();
            gpu.replace_reference(&reference).unwrap();
            gpu.replace_gain(&gain).unwrap();
            for error in [
                gpu.replace_origins(&[8, 0, 2, 1, 3, 9, 3, 9]),
                gpu.replace_support(&[true; 6]),
                gpu.replace_reference(&[f32::INFINITY; 6]),
                gpu.replace_gain(&[2.; 5]),
            ] {
                assert!(matches!(
                    error,
                    Err(Error::PyramidImage(PyramidImageError::Configuration))
                ));
            }
            origins.fill(0);
            support.fill(false);
            reference.fill(0.);
            gain.fill(f32::NAN);
            assert_eq!(gpu.output_device_address().unwrap(), old_output);
            assert_eq!(
                gpu.normalization_divisor_device_address().unwrap(),
                old_divisor
            );
            gpu.download_output(&mut actual).unwrap();
            gpu.download_normalization_divisor(&mut actual_divisor)
                .unwrap();
            assert_bits(&actual, &expected);
            assert_bits(&actual_divisor, &[13.]);
        }
        plan.process(
            (&mut expected, &mut expected_divisor),
            &mut plan.workspace(),
            &input,
        )
        .unwrap();
        gpu.process().unwrap();
        gpu.download_output(&mut actual).unwrap();
        gpu.download_normalization_divisor(&mut actual_divisor)
            .unwrap();
        assert_bits(&actual, &expected);
        assert_bits(&actual_divisor, &expected_divisor);
        let addresses = (
            gpu.output_device_address().unwrap(),
            gpu.normalization_divisor_device_address().unwrap(),
        );
        if let Some(previous) = published {
            assert_ne!(previous.0, addresses.0);
            assert_ne!(previous.1, addresses.1);
        }
        published = Some(addresses);
    }
    assert!(matches!(
        gpu.download_output(&mut [0.; 7]),
        Err(Error::PyramidImage(PyramidImageError::PortExtent))
    ));
    assert!(matches!(
        gpu.download_normalization_divisor(&mut [0.; 2]),
        Err(Error::PyramidImage(PyramidImageError::PortExtent))
    ));
}

#[test]
#[ignore = "requires a CUDA device"]
fn bi_o_edge_prioritizes_signature_and_requires_more_than_epsilon() {
    const SIGNATURE: u64 = 0x4567_89ab_cdef_0123;
    const NEXT_SIGNATURE: u64 = 0x5678_9abc_def0_1234;
    let plan = BiOEdgeImagePlan::new(BiOEdgeImageF32Configuration {
        image_size: (2, 2),
        pupil_size: (1, 1),
        pupil_origins: vec![[0, 0], [1, 0], [1, 1], [0, 1]],
        bi_o_edge_support: None,
        initial_reference_signal: None,
        initial_optical_gain: None,
        normalization_policy: "mean-valid-flux".into(),
        incidence_flux: 0.,
        initial_calibration_signature: SIGNATURE,
    })
    .unwrap();
    let mut gpu = CudaBiOEdgeImage::new(0, &plan).unwrap();
    assert!(matches!(
        gpu.upload_input(&[1.]),
        Err(Error::BiOEdgeImage(BiOEdgeImageError::PortExtent))
    ));
    gpu.upload_input(&[f32::EPSILON.next_up(), 0., 0., 0.])
        .unwrap();
    gpu.process(SIGNATURE).unwrap();
    let published = gpu.output_device_address().unwrap();
    let divisor_address = gpu.normalization_divisor_device_address().unwrap();
    gpu.replace_calibration_signature(NEXT_SIGNATURE).unwrap();
    gpu.upload_input(&[f32::EPSILON, 0., f32::NAN, 0.]).unwrap();
    assert!(matches!(
        gpu.process(SIGNATURE),
        Err(Error::BiOEdgeImage(BiOEdgeImageError::CalibrationMismatch))
    ));
    assert!(matches!(
        gpu.process(NEXT_SIGNATURE),
        Err(Error::BiOEdgeImage(BiOEdgeImageError::NonFiniteInput))
    ));
    gpu.upload_input(&[f32::EPSILON, 0., 0., 0.]).unwrap();
    assert!(matches!(
        gpu.process(NEXT_SIGNATURE),
        Err(Error::BiOEdgeImage(BiOEdgeImageError::InvalidNormalization))
    ));
    gpu.reset();
    let (mut signal, mut divisor) = ([0.; 2], [0.]);
    assert_eq!(gpu.output_device_address().unwrap(), published);
    assert_eq!(
        gpu.normalization_divisor_device_address().unwrap(),
        divisor_address
    );
    gpu.download_output(&mut signal).unwrap();
    gpu.download_normalization_divisor(&mut divisor).unwrap();
    assert_bits(&signal, &[1., 1.]);
    assert_bits(&divisor, &[f32::EPSILON.next_up()]);

    gpu.replace_origins(&[0, 1, 1, 0, 1, 1, 0, 0]).unwrap();
    gpu.replace_support(&[true]).unwrap();
    gpu.replace_reference(&[0.25, -0.5]).unwrap();
    gpu.replace_gain(&[-2., 3.]).unwrap();
    gpu.upload_input(&[4., 2., 1., 0.]).unwrap();
    gpu.process(NEXT_SIGNATURE).unwrap();
    gpu.download_output(&mut signal).unwrap();
    gpu.download_normalization_divisor(&mut divisor).unwrap();
    assert_bits(&signal, &[-2. * (5. / 7. - 0.25), 3. * (-1. / 7. + 0.5)]);
    assert_bits(&divisor, &[7.]);
}
