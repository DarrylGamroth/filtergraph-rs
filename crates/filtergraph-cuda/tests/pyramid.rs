#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    DenseVectorReconstructorF32, DenseVectorReconstructorF32Configuration, PreparedGemv,
    PyramidPixelImagePlan, PyramidPupilImageF32, PyramidPupilImageF32Configuration,
    schemas::CONTROLLER_RESIDUAL_ERROR_V1,
};
use filtergraph_cuda::PyramidPupilReconstruction;

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn masked_nonsquare_pupils_match_cpu_declarations() {
    let mut normalizer = PyramidPupilImageF32::prepare(PyramidPupilImageF32Configuration {
        ordered_sum: false,
        parallel_sum: false,
        minimum_mean_pupil_intensity: None,
        image_size: (6, 8),
        pupil_size: (2, 3),
        pupil_origins: vec![[4, 4], [0, 0], [3, 0], [0, 5]],
        pupil_mask: Some(vec![true, false, true, false, true, false]),
    })
    .unwrap();
    let coefficients: Vec<_> = (0..36)
        .map(|index| ((index * 11 % 19) as f32 - 9.0) / 16.0)
        .collect();
    let reconstructor = PreparedGemv::new(3, 12, coefficients.clone().into()).unwrap();
    let mut gpu = PyramidPupilReconstruction::new(0, normalizer.plan(), &reconstructor).unwrap();
    let mut cpu_reconstructor =
        DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
            output_count: reconstructor.rows(),
            input_count: reconstructor.columns(),
            input_schema: filtergraph_algorithms::schemas::PYRAMID_RECONSTRUCTION_PIXELS_V1.into(),
            reconstructor_schema: filtergraph_algorithms::schemas::PWFS_RECONSTRUCTOR_V1.into(),
            initial_reconstructor: Some(coefficients),
            output_schema: CONTROLLER_RESIDUAL_ERROR_V1.into(),
            coefficient_storage: "fp32".into(),
        })
        .unwrap();

    let mut image = [0.0; 48];
    let mut pixels = [-999.0; 12];
    let mut mean = -999.0;
    let mut reconstructed = [-999.0; 3];
    for frame in 0..30 {
        for (index, pixel) in image.iter_mut().enumerate() {
            *pixel = (((index + 1) * (frame + 17) + index * index) % 69) as f32 + 1.0;
        }
        if frame == 21 {
            gpu.reset().unwrap();
            PyramidPupilImageF32::reset(&mut normalizer);
            DenseVectorReconstructorF32::reset(&mut cpu_reconstructor);
        }
        if frame == 2 {
            // A detector pixel outside all pupils is never read.
            image[2 * 8 + 3] = f32::NAN;
        }
        if frame == 4 {
            // A masked-out pupil pixel is still part of the full-pupil mean.
            image[1] = f32::NAN;
        }
        if frame == 6 {
            // Valid nonpositive brightness clears the gain for the next frame.
            image.fill(-3.0);
        }
        if frame == 8 {
            // Invalid buffer extents must neither expose a result nor advance state.
            let before = (pixels, mean, reconstructed);
            assert!(
                gpu.process(&image[..47], &mut pixels, &mut mean, &mut reconstructed)
                    .is_err()
            );
            assert!(
                gpu.process(&image, &mut pixels[..11], &mut mean, &mut reconstructed)
                    .is_err()
            );
            assert!(
                gpu.process(&image, &mut pixels, &mut mean, &mut reconstructed[..2])
                    .is_err()
            );
            assert_eq!((pixels, mean, reconstructed), before);
        }

        let mut expected_pixels = [f32::NAN; 12];
        let mut expected_mean = [f32::NAN];
        let cpu_result = PyramidPupilImageF32::process(
            &mut normalizer,
            &image,
            &mut expected_pixels,
            &mut expected_mean,
        );
        let before = (pixels, mean, reconstructed);
        let gpu_result = gpu.process(&image, &mut pixels, &mut mean, &mut reconstructed);
        if frame == 4 {
            assert!(cpu_result.is_err());
            assert!(gpu_result.is_err());
            assert_eq!((pixels, mean, reconstructed), before);
            continue;
        }

        cpu_result.unwrap();
        gpu_result.unwrap();
        let mut expected_reconstructed = [f32::NAN; 3];
        DenseVectorReconstructorF32::process(
            &mut cpu_reconstructor,
            &expected_pixels,
            &mut expected_reconstructed,
        )
        .unwrap();
        compare(frame, "mean", &[mean], &expected_mean);
        compare(frame, "pixels", &pixels, &expected_pixels);
        compare(
            frame,
            "reconstructed",
            &reconstructed,
            &expected_reconstructed,
        );
        if matches!(frame, 0 | 7 | 21) {
            assert_eq!(pixels, [0.0; 12]);
            assert_eq!(reconstructed, [0.0; 3]);
        }
    }
}

fn compare(frame: usize, output: &str, actual: &[f32], expected: &[f32]) {
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let tolerance = 16.0 * f32::EPSILON * expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance,
            "frame {frame}, {output}[{index}]: {actual} differs from CPU {expected}"
        );
    }
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn normalization_history_survives_reconstruction_failure() {
    let pyramid = PyramidPixelImagePlan::from_detector_pupils(
        (2, 2),
        (1, 1),
        &[(0, 0), (0, 1), (1, 0), (1, 1)],
        vec![true],
    )
    .unwrap();
    let reconstructor = PreparedGemv::new(1, 4, [3.0e38, 0.0, 0.0, 0.0].into()).unwrap();
    let mut gpu = PyramidPupilReconstruction::new(0, &pyramid, &reconstructor).unwrap();
    let (mut pixels, mut mean, mut reconstructed) = ([0.0; 4], 0.0, [0.0]);

    // Ordered Float32 sums cancel here. A wider or reordered sum would retain 1.
    gpu.process(
        &[16_777_216.0, 1.0, -16_777_216.0, 0.0],
        &mut pixels,
        &mut mean,
        &mut reconstructed,
    )
    .unwrap();
    assert_eq!(mean, 0.0);
    gpu.process(&[1.0; 4], &mut pixels, &mut mean, &mut reconstructed)
        .unwrap();
    assert_eq!((pixels, mean, reconstructed), ([0.0; 4], 1.0, [0.0]));

    // Overflow in reconstruction suppresses publication while normalization retains its new gain.
    assert!(
        gpu.process(&[2.0; 4], &mut pixels, &mut mean, &mut reconstructed)
            .is_err()
    );
    assert_eq!((pixels, mean, reconstructed), ([0.0; 4], 1.0, [0.0]));
    gpu.process(&[0.5; 4], &mut pixels, &mut mean, &mut reconstructed)
        .unwrap();
    assert_eq!((pixels, mean, reconstructed), ([0.25; 4], 0.5, [7.5e37]));

    // A positive subnormal mean can fail at the reciprocal before it can update the gain.
    assert!(
        gpu.process(
            &[1.0, f32::EPSILON / 2.0, -1.0, 1.0e-39],
            &mut pixels,
            &mut mean,
            &mut reconstructed,
        )
        .is_err()
    );
    assert_eq!((pixels, mean, reconstructed), ([0.25; 4], 0.5, [7.5e37]));
    gpu.process(&[0.125; 4], &mut pixels, &mut mean, &mut reconstructed)
        .unwrap();
    assert_eq!((pixels, mean, reconstructed), ([0.25; 4], 0.125, [7.5e37]));
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn full_pupil_mean_preserves_order_above_one_block() {
    let mut mask = vec![false; 128];
    mask[0] = true;
    let pyramid = PyramidPixelImagePlan::from_detector_pupils(
        (2, 256),
        (1, 128),
        &[(0, 0), (0, 128), (1, 0), (1, 128)],
        mask,
    )
    .unwrap();
    let reconstructor = PreparedGemv::new(1, 4, [1.0, 0.0, 0.0, 0.0].into()).unwrap();
    let mut gpu = PyramidPupilReconstruction::new(0, &pyramid, &reconstructor).unwrap();
    let (mut pixels, mut mean, mut reconstructed) = ([0.0; 4], 0.0, [0.0]);

    // Each addition of 1 rounds away when added to 2²⁴ in pupil order.
    let mut image = [1.0; 512];
    image[0] = 16_777_216.0;
    gpu.process(&image, &mut pixels, &mut mean, &mut reconstructed)
        .unwrap();
    assert_eq!(mean, 32_768.0);

    image.fill(32_768.0);
    gpu.process(&image, &mut pixels, &mut mean, &mut reconstructed)
        .unwrap();
    assert_eq!(pixels, [1.0; 4]);
    assert_eq!(reconstructed, [1.0]);
}

#[test]
fn incompatible_reconstructor_is_rejected_before_device_selection() {
    let pupil = PyramidPixelImagePlan::from_detector_pupils(
        (2, 2),
        (1, 1),
        &[(0, 0), (0, 1), (1, 0), (1, 1)],
        vec![true],
    )
    .unwrap();
    let reconstructor = PreparedGemv::new(1, 3, vec![1.0; 3].into()).unwrap();
    assert!(matches!(
        PyramidPupilReconstruction::new(usize::MAX, &pupil, &reconstructor),
        Err(filtergraph_cuda::Error::Invalid(
            "reconstructor columns must match selected pupil pixels"
        ))
    ));
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn padded_image_uses_the_cpu_plans_physical_layout() {
    use filtergraph_algorithms::{PyramidPixelPlan, RegionExtractionPlan};
    let regions =
        RegionExtractionPlan::with_layout((2, 2), &[(0, 0), (0, 1), (1, 0), (1, 1)], (1, 1), 4, 1)
            .unwrap();
    let pupil =
        PyramidPixelImagePlan::new(regions, PyramidPixelPlan::new(vec![true]).unwrap()).unwrap();
    let reconstructor = PreparedGemv::new(1, 4, vec![1.0; 4].into()).unwrap();
    let mut gpu = PyramidPupilReconstruction::new(0, &pupil, &reconstructor).unwrap();
    let mut image = [f32::NAN; 9];
    for (index, value) in [(1, 1.0), (2, 2.0), (5, 5.0), (6, 8.0)] {
        image[index] = value;
    }
    let (mut pixels, mut mean, mut result) = ([0.0; 4], 0.0, [0.0]);
    for _ in 0..2 {
        gpu.process(&image, &mut pixels, &mut mean, &mut result)
            .unwrap();
    }
    assert_eq!((pixels, mean, result), ([0.25, 0.5, 1.25, 2.0], 4.0, [4.0]));
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn flux_floor_withholds_replay_outputs_and_preserves_the_previous_gain() {
    use filtergraph_algorithms::PyramidPixelError;
    use filtergraph_cuda::Error;

    for parallel_sum in [false, true] {
        let pupil = PyramidPupilImageF32::prepare(PyramidPupilImageF32Configuration {
            image_size: (2, 2),
            pupil_size: (1, 1),
            pupil_origins: vec![[0, 0], [0, 1], [1, 0], [1, 1]],
            pupil_mask: None,
            ordered_sum: !parallel_sum,
            parallel_sum,
            minimum_mean_pupil_intensity: Some(0.5),
        })
        .unwrap();
        let matrix = PreparedGemv::new(1, 4, [1., 0., 0., 0.].into()).unwrap();
        let mut gpu = PyramidPupilReconstruction::new(0, pupil.plan(), &matrix).unwrap();
        let (mut pixels, mut mean, mut reconstructed) = ([0.; 4], 0., [0.]);
        gpu.process(&[0.75; 4], &mut pixels, &mut mean, &mut reconstructed)
            .unwrap();
        for (image, expected) in [
            ([0.5; 4], PyramidPixelError::InsufficientFlux),
            (
                [f32::MAX, -f32::MAX, 0., 0.],
                PyramidPixelError::InsufficientFlux,
            ),
            (
                [f32::MAX, f32::MAX, f32::NAN, 0.],
                PyramidPixelError::NonFiniteMean,
            ),
            (
                [0., f32::NAN, f32::MAX, f32::MAX],
                PyramidPixelError::NonFiniteInput { pupil: 1, pixel: 0 },
            ),
        ] {
            match gpu.process(&image, &mut pixels, &mut mean, &mut reconstructed) {
                Err(Error::PyramidPixels(error)) => assert_eq!(error, expected),
                other => panic!("unexpected rejected-frame result: {other:?}"),
            }
            assert_eq!((pixels, mean, reconstructed), ([0.; 4], 0.75, [0.]));
        }
        if parallel_sum {
            // A valid ordered prefix loses the four, but the tree has mean
            // one. This frame fails on the first scaled pixel.
            let image = [f32::MAX, 4., -f32::MAX, 0.];
            assert!(matches!(
                gpu.process(&image, &mut pixels, &mut mean, &mut reconstructed),
                Err(Error::PyramidPixels(PyramidPixelError::NonFiniteOutput {
                    index: 0
                }))
            ));
            assert_eq!((pixels, mean, reconstructed), ([0.; 4], 0.75, [0.]));
        }
        gpu.process(&[1.5; 4], &mut pixels, &mut mean, &mut reconstructed)
            .unwrap();
        assert_eq!((pixels, mean, reconstructed), ([2.; 4], 1.5, [2.]));
        gpu.reset().unwrap();
        gpu.process(&[0.75; 4], &mut pixels, &mut mean, &mut reconstructed)
            .unwrap();
        assert_eq!((pixels, mean, reconstructed), ([0.; 4], 0.75, [0.]));
    }
}
