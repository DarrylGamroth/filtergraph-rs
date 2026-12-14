//! Hardware equivalence for resident pyramid image and detector-block processing.
#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmInput, PyramidMeasurementBlockF32, PyramidMeasurementBlockF32Configuration,
    PyramidPixelError, PyramidPupilImageF32, PyramidPupilImageF32Configuration,
    PyramidReadoutMeasurementBlockF32, PyramidReadoutMeasurementBlockF32Configuration,
    PyramidReadoutReconstructorF32, PyramidReadoutReconstructorF32Configuration,
    PyramidRowReconstructorF32, PyramidRowReconstructorF32Configuration, SampleMetadata,
    schemas::CONTROLLER_RESIDUAL_ERROR_V1,
};
use filtergraph_cuda::{CudaPyramidPupils, Error};

const ORIGINS: [[usize; 2]; 4] = [[4, 2], [2, 0], [4, 0], [2, 2]];
const MASK: [bool; 4] = [true, false, true, true];
const SHAPE: (usize, usize) = (6, 4);
const DETECTOR_ORIGINS: [[usize; 2]; 2] = [[0, 0], [5, 3]];
const LINE_STEPS: [[i32; 2]; 2] = [[1, 0], [-1, 0]];
const SAMPLE_STEPS: [[i32; 2]; 2] = [[0, 1], [0, -1]];

fn matrix() -> Vec<f32> {
    (0..24).map(|i| (i % 9 - 4) as f32 * 0.0625).collect()
}

fn input(sequence: u64) -> [f32; 24] {
    core::array::from_fn(|i| (i as f32 + 1.) * sequence as f32)
}

fn sample(sequence: u64, offset: usize, last: bool) -> SampleMetadata {
    SampleMetadata::new(sequence, offset as u32)
        .with_terminal(last)
        .with_timestamp_nanoseconds(Some(1234 + sequence as i64))
        .with_exposure_duration_nanoseconds(std::num::NonZeroU64::new(47))
}

#[test]
#[ignore = "requires a CUDA device"]
fn image_replay_preserves_calibration_history_and_both_outputs() {
    let mut cpu = PyramidPupilImageF32::prepare(PyramidPupilImageF32Configuration {
        ordered_sum: false,
        parallel_sum: false,
        minimum_mean_pupil_intensity: None,
        image_size: SHAPE,
        pupil_size: (2, 2),
        pupil_origins: ORIGINS.to_vec(),
        pupil_mask: Some(MASK.to_vec()),
    })
    .unwrap();
    let mut gpu = CudaPyramidPupils::image(0, cpu.plan()).unwrap();
    let (mut actual, mut actual_mean) = ([0.; 12], [0.]);
    let (mut expected, mut expected_mean) = ([0.; 12], [0.]);
    for sequence in 1..=5 {
        let mut image = input(sequence);
        image[0] = f32::NAN; // Outside the configured pupil rectangles.
        if sequence == 3 {
            image[9] = f32::NAN; // Masked pupil input remains part of the mean.
            let (pixels, mean) = (
                gpu.pixels_device_address().unwrap(),
                gpu.mean_device_address().unwrap(),
            );
            assert!(
                PyramidPupilImageF32::process(&mut cpu, &image, &mut expected, &mut expected_mean)
                    .is_err()
            );
            assert!(matches!(
                gpu.process_host(&image, None),
                Err(Error::PyramidPixels(
                    PyramidPixelError::NonFiniteInput { .. }
                ))
            ));
            assert_eq!(gpu.pixels_device_address().unwrap(), pixels);
            assert_eq!(gpu.mean_device_address().unwrap(), mean);
            continue;
        }
        if sequence == 4 {
            let origins = [4u32, 0, 2, 2, 4, 2, 2, 0];
            cpu.replace_parameter(3, AlgorithmInput::from(origins.as_slice()))
                .unwrap()
                .unwrap();
            gpu.replace_origins(&origins).unwrap();
        }
        if sequence == 5 {
            let mask = [false, true, true, true];
            cpu.replace_parameter(4, AlgorithmInput::from(mask.as_slice()))
                .unwrap()
                .unwrap();
            gpu.replace_mask(&mask).unwrap();
            cpu.reset();
            gpu.reset();
        }
        PyramidPupilImageF32::process(&mut cpu, &image, &mut expected, &mut expected_mean).unwrap();
        assert!(gpu.process_host(&image, None).unwrap().is_complete());
        gpu.download_pupils(&mut actual, &mut actual_mean).unwrap();
        assert_eq!((actual, actual_mean), (expected, expected_mean));
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn image_mean_preserves_order_across_prefetch_boundaries_and_rejected_frames() {
    // A full image spans multiple prefetch tiles and ends in a scalar tail.
    // The masked positions still contribute to the mean and can cause rejection.
    const PUPIL: usize = 1027;
    const FULL: usize = 4 * PUPIL;
    const SELECTED: usize = 4 * (PUPIL - 1);
    let mut mask = vec![true; PUPIL];
    mask[PUPIL - 1] = false;
    let mut cpu = PyramidPupilImageF32::prepare(PyramidPupilImageF32Configuration {
        ordered_sum: false,
        parallel_sum: false,
        minimum_mean_pupil_intensity: None,
        image_size: (FULL, 1),
        pupil_size: (PUPIL, 1),
        pupil_origins: vec![[0, 0], [PUPIL, 0], [2 * PUPIL, 0], [3 * PUPIL, 0]],
        pupil_mask: Some(mask),
    })
    .unwrap();
    let mut gpu = CudaPyramidPupils::image(0, cpu.plan()).unwrap();
    let (mut actual, mut actual_mean) = ([0.; SELECTED], [0.]);
    let (mut expected, mut expected_mean) = ([0.; SELECTED], [0.]);
    let image: [f32; FULL] = core::array::from_fn(|i| match i % 4 {
        0 => 16_777_216.,
        1 => 1.,
        2 => -16_777_216.,
        _ => 3.,
    });
    for _ in 0..2 {
        PyramidPupilImageF32::process(&mut cpu, &image, &mut expected, &mut expected_mean).unwrap();
        gpu.process_host(&image, None).unwrap();
        gpu.download_pupils(&mut actual, &mut actual_mean).unwrap();
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        assert_eq!(
            actual_mean.map(f32::to_bits),
            expected_mean.map(f32::to_bits)
        );
    }

    let published = (
        gpu.pixels_device_address().unwrap(),
        gpu.mean_device_address().unwrap(),
    );
    let mut rejected = Vec::new();
    for index in [0, 62, 63, 64, PUPIL - 1, 2047, 2048, 4095, 4096, FULL - 1] {
        let mut bad = [1.; FULL];
        bad[index] = f32::NAN;
        rejected.push((
            bad,
            PyramidPixelError::NonFiniteInput {
                pupil: index / PUPIL,
                pixel: index % PUPIL,
            },
        ));
    }
    for index in [0, 63, 64, 2047, 2048, 4095, 4096] {
        let mut bad = [0.; FULL];
        bad[index..index + 2].fill(f32::MAX);
        bad[index + 2] = f32::NAN; // The earlier sum overflow must win.
        rejected.push((bad, PyramidPixelError::NonFiniteMean));
    }
    rejected.push((
        [f32::MIN_POSITIVE / 64.; FULL],
        PyramidPixelError::NonFiniteNormalizationGain,
    ));
    for (bad, expected_error) in rejected {
        assert!(
            PyramidPupilImageF32::process(&mut cpu, &bad, &mut expected, &mut expected_mean)
                .is_err()
        );
        match gpu.process_host(&bad, None) {
            Err(Error::PyramidPixels(error)) => assert_eq!(error, expected_error),
            other => panic!("unexpected rejected-frame result: {other:?}"),
        }
        assert_eq!(
            (
                gpu.pixels_device_address().unwrap(),
                gpu.mean_device_address().unwrap(),
            ),
            published
        );
    }
    // Rejected candidates must not replace the prior frame's gain.
    let image = [2.; FULL];
    PyramidPupilImageF32::process(&mut cpu, &image, &mut expected, &mut expected_mean).unwrap();
    gpu.process_host(&image, None).unwrap();
    gpu.download_pupils(&mut actual, &mut actual_mean).unwrap();
    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    assert_eq!(
        actual_mean.map(f32::to_bits),
        expected_mean.map(f32::to_bits)
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn parallel_image_mean_preserves_tree_precedence_and_rebinding() {
    const PUPIL: usize = 65;
    const FULL: usize = 4 * PUPIL;
    const SELECTED: usize = FULL - 4;
    let mut mask = vec![true; PUPIL];
    mask[PUPIL - 1] = false;
    let mut cpu = PyramidPupilImageF32::prepare(PyramidPupilImageF32Configuration {
        ordered_sum: false,
        parallel_sum: true,
        minimum_mean_pupil_intensity: Some(0.5),
        image_size: (4, PUPIL),
        pupil_size: (1, PUPIL),
        pupil_origins: vec![[0, 0], [1, 0], [2, 0], [3, 0]],
        pupil_mask: Some(mask.clone()),
    })
    .unwrap();
    let mut gpu = CudaPyramidPupils::image(0, cpu.plan()).unwrap();
    let (mut actual, mut mean) = ([0.; SELECTED], [0.]);

    for (exponent, expected) in [(65, 1.), (30, (261.0_f64 / 260.) as f32)] {
        let mut image = [0.; FULL];
        // Lane zero visits 0 and 256, cancels against 128, then adds 64.
        // Pixel 64 is masked and still participates in the mean.
        image[0] = 2.0_f32.powi(exponent);
        image[256] = 1.;
        image[128] = -image[0];
        image[64] = 260.;
        gpu.process_host(&image, None).unwrap();
        gpu.download_pupils(&mut actual, &mut mean).unwrap();
        assert_eq!(mean[0].to_bits(), expected.to_bits());
        let (mut cpu_pixels, mut cpu_mean) = ([0.; SELECTED], [0.]);
        PyramidPupilImageF32::process(&mut cpu, &image, &mut cpu_pixels, &mut cpu_mean).unwrap();
        assert_eq!(actual.map(f32::to_bits), cpu_pixels.map(f32::to_bits));
    }

    gpu.process_host(&[0.75; FULL], None).unwrap();
    gpu.download_pupils(&mut actual, &mut mean).unwrap();
    let published = (actual, mean);
    for (prefix, expected) in [
        (
            [f32::MAX, f32::MAX, f32::NAN],
            PyramidPixelError::NonFiniteMean,
        ),
        (
            [f32::NAN, f32::MAX, f32::MAX],
            PyramidPixelError::NonFiniteInput { pupil: 0, pixel: 0 },
        ),
        // The ordered prefix stays finite and the previous gain would
        // overflow the selected outputs. The flux floor wins.
        (
            [f32::MAX, -f32::MAX, 0.],
            PyramidPixelError::InsufficientFlux,
        ),
        ([0.; 3], PyramidPixelError::InsufficientFlux),
    ] {
        let mut image = [0.; FULL];
        image[..3].copy_from_slice(&prefix);
        match gpu.process_host(&image, None) {
            Err(Error::PyramidPixels(error)) => assert_eq!(error, expected),
            other => panic!("unexpected rejected-frame result: {other:?}"),
        }
        gpu.download_pupils(&mut actual, &mut mean).unwrap();
        assert_eq!((actual, mean), published);
    }
    for intensity in [f32::from_bits(1), 0.5_f32.next_down(), 0.5] {
        assert!(matches!(
            gpu.process_host(&[intensity; FULL], None),
            Err(Error::PyramidPixels(PyramidPixelError::InsufficientFlux))
        ));
    }
    let mut image = [0.; FULL];
    // The exceptional validation pass succeeds with a zero prefix total.
    // The fixed tree still supplies a mean of one, so pixel overflow wins.
    image[0] = f32::MAX;
    image[64] = 260.;
    image[128] = -f32::MAX;
    assert!(matches!(
        gpu.process_host(&image, None),
        Err(Error::PyramidPixels(PyramidPixelError::NonFiniteOutput {
            index: 0
        }))
    ));
    image[64] = f32::NAN;
    assert!(matches!(
        gpu.process_host(&image, None),
        Err(Error::PyramidPixels(PyramidPixelError::NonFiniteInput {
            pupil: 0,
            pixel: 64
        }))
    ));

    gpu.replace_origins(&[2, 0, 1, 0, 1, 0, 0, 0]).unwrap();
    mask.swap(0, PUPIL - 1);
    gpu.replace_mask(&mask).unwrap();
    for (row, intensity) in image.chunks_exact_mut(PUPIL).zip([2., 3., 4., f32::NAN]) {
        row.fill(intensity);
    }
    gpu.process_host(&image, None).unwrap();
    gpu.download_pupils(&mut actual, &mut mean).unwrap();
    assert_eq!(mean, [3.]);
    let committed_gain = 1.0_f32 / 0.75_f32;
    for (pupil, intensity) in actual.chunks_exact(PUPIL - 1).zip([4., 3., 3., 2.]) {
        assert_eq!(pupil, [committed_gain * intensity; PUPIL - 1]);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn ordered_mean_preserves_overflow_at_the_next_exposure() {
    let prepared = PyramidPupilImageF32::prepare(PyramidPupilImageF32Configuration {
        ordered_sum: true,
        parallel_sum: false,
        minimum_mean_pupil_intensity: None,
        image_size: (1024, 1),
        pupil_size: (256, 1),
        pupil_origins: vec![[0, 0], [256, 0], [512, 0], [768, 0]],
        pupil_mask: None,
    })
    .unwrap();
    let mut gpu = CudaPyramidPupils::image(0, prepared.plan()).unwrap();
    let mut image = [2.0_f32.powi(-17); 1024];
    image[0] = 512.;
    gpu.process_host(&image, None).unwrap();
    let (mut pixels, mut mean) = ([f32::NAN; 1024], [f32::NAN]);
    gpu.download_pupils(&mut pixels, &mut mean).unwrap();
    // Each small value rounds away after adding it to 512 in declaration order.
    assert_eq!(mean, [0.5]);
    assert_eq!(pixels, [0.; 1024]);
    let published = (
        gpu.pixels_device_address().unwrap(),
        gpu.mean_device_address().unwrap(),
    );

    image.fill(0.);
    image[0] = 2.0_f32.powi(127);
    assert!(matches!(
        gpu.process_host(&image, None),
        Err(Error::PyramidPixels(PyramidPixelError::NonFiniteOutput {
            index: 0
        }))
    ));
    assert_eq!(
        (
            gpu.pixels_device_address().unwrap(),
            gpu.mean_device_address().unwrap(),
        ),
        published
    );
    gpu.download_pupils(&mut pixels, &mut mean).unwrap();
    assert_eq!(mean, [0.5]);
    assert_eq!(pixels, [0.; 1024]);

    image.fill(1.);
    gpu.process_host(&image, None).unwrap();
    gpu.download_pupils(&mut pixels, &mut mean).unwrap();
    assert_eq!(mean, [1.]);
    assert_eq!(pixels, [2.; 1024]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn replacement_image_inherits_gain_across_calibration_and_reset() {
    let mut cpu = PyramidPupilImageF32::prepare(PyramidPupilImageF32Configuration {
        ordered_sum: false,
        parallel_sum: false,
        minimum_mean_pupil_intensity: None,
        image_size: SHAPE,
        pupil_size: (2, 2),
        pupil_origins: ORIGINS.to_vec(),
        pupil_mask: Some(MASK.to_vec()),
    })
    .unwrap();
    let mut gpu = CudaPyramidPupils::image(0, cpu.plan()).unwrap();
    let (mut actual, mut actual_mean) = ([0.; 12], [0.]);
    let (mut expected, mut expected_mean) = ([0.; 12], [0.]);
    let first = input(1);
    PyramidPupilImageF32::process(&mut cpu, &first, &mut expected, &mut expected_mean).unwrap();
    gpu.process_host(&first, None).unwrap();
    cpu.replace_parameter(3, AlgorithmInput::from(&[4u32, 0, 2, 2, 4, 2, 2, 0][..]))
        .unwrap()
        .unwrap();
    cpu.replace_parameter(4, AlgorithmInput::from(&[false, true, true, true][..]))
        .unwrap()
        .unwrap();

    for sequence in 2..=3 {
        if sequence == 3 {
            gpu.reset();
            cpu.reset();
        }
        let mut replacement = CudaPyramidPupils::image(0, cpu.plan()).unwrap();
        replacement.inherit_history(&gpu).unwrap();
        drop(gpu);
        assert!(replacement.pixels_device_address().is_err());
        let mut rejected = input(sequence);
        rejected[9] = f32::NAN;
        assert!(replacement.process_host(&rejected, None).is_err());
        assert!(replacement.mean_device_address().is_err());

        let image = input(sequence);
        PyramidPupilImageF32::process(&mut cpu, &image, &mut expected, &mut expected_mean).unwrap();
        assert!(
            replacement
                .process_host(&image, None)
                .unwrap()
                .is_complete()
        );
        replacement
            .download_pupils(&mut actual, &mut actual_mean)
            .unwrap();
        assert_eq!((actual, actual_mean), (expected, expected_mean));
        gpu = replacement;
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn row_replays_match_sparse_batches_and_terminal_reconstruction() {
    let mut cpu = PyramidRowReconstructorF32::prepare(PyramidRowReconstructorF32Configuration {
        image_size: SHAPE,
        row_block_rows: 1,
        pupil_size: (2, 2),
        pupil_origins: ORIGINS.to_vec(),
        pupil_mask: Some(MASK.to_vec()),
        reconstructed_count: 2,
        initial_reconstructor: Some(matrix()),
        reconstructed_schema: CONTROLLER_RESIDUAL_ERROR_V1.into(),
    })
    .unwrap();
    let mut sparse_cpu =
        PyramidMeasurementBlockF32::prepare(PyramidMeasurementBlockF32Configuration {
            image_size: SHAPE,
            row_block_rows: 1,
            pupil_size: (2, 2),
            pupil_origins: ORIGINS.to_vec(),
            pupil_mask: Some(MASK.to_vec()),
            measurements_schema: "test.pyramid/measurements/1".into(),
            column_indices_schema: "test.pyramid/columns/1".into(),
            measurement_count_schema: "test.pyramid/count/1".into(),
        })
        .unwrap();
    let mut gpu = CudaPyramidPupils::row_reconstruction(0, cpu.plan()).unwrap();
    let mut rows = CudaPyramidPupils::rows(0, cpu.plan().pixels()).unwrap();
    let mut sparse = CudaPyramidPupils::row_measurements(0, sparse_cpu.plan()).unwrap();
    let mut published = None;
    for sequence in 1..=5 {
        let image = input(sequence);
        if sequence == 3 {
            let mut pixels = [-1.; 12];
            let mut mean = [-1.];
            let mut output = [-1.; 2];
            PyramidRowReconstructorF32::process_with_metadata(
                &mut cpu,
                &[Some(sample(sequence, 0, false))],
                &image[..4],
                &mut pixels,
                &mut mean,
                &mut output,
            )
            .unwrap();
            gpu.process_host(&image[..4], Some(sample(sequence, 0, false)))
                .unwrap();
            rows.process_host(&image[..4], Some(sample(sequence, 0, false)))
                .unwrap();
            let origins = [2u32, 0, 2, 0, 2, 0, 2, 0];
            cpu.replace_parameter(4, AlgorithmInput::from(origins.as_slice()))
                .unwrap()
                .unwrap();
            sparse_cpu
                .replace_parameter(4, AlgorithmInput::from(origins.as_slice()))
                .unwrap()
                .unwrap();
            gpu.replace_origins(&origins).unwrap();
            rows.replace_origins(&origins).unwrap();
            sparse.replace_origins(&origins).unwrap();
            assert_eq!(gpu.pixels_device_address().unwrap(), published.unwrap());
            assert!(
                !gpu.process_host(&image[4..8], Some(sample(sequence, 1, false)))
                    .unwrap()
                    .is_complete()
            );
            continue;
        }
        if sequence == 5 {
            let mut matrix = matrix();
            matrix.reverse();
            cpu.replace_parameter(6, AlgorithmInput::from(matrix.as_slice()))
                .unwrap()
                .unwrap();
            gpu.replace_reconstructor(&matrix).unwrap();
            cpu.reset();
            sparse_cpu.reset();
            gpu.reset();
            rows.reset();
            sparse.reset();
        }
        for row in 0..6 {
            let metadata = Some(sample(sequence, row, row == 5));
            let block = &image[row * 4..row * 4 + 4];
            let (mut pixels, mut mean, mut reconstructed) = ([-1.; 12], [-1.], [-1.; 2]);
            let result = PyramidRowReconstructorF32::process_with_metadata(
                &mut cpu,
                &[metadata],
                block,
                &mut pixels,
                &mut mean,
                &mut reconstructed,
            )
            .unwrap();
            assert_eq!(gpu.process_host(block, metadata).unwrap(), result);
            assert_eq!(rows.process_host(block, metadata).unwrap(), result);
            if result.is_complete() {
                check_frame(&mut gpu, pixels, mean, reconstructed);
                let (mut actual, mut actual_mean) = ([0.; 12], [0.]);
                rows.download_pupils(&mut actual, &mut actual_mean).unwrap();
                assert_eq!((actual, actual_mean), (pixels, mean));
                published = Some(gpu.pixels_device_address().unwrap());
            } else if let Some(published) = published {
                assert_eq!(gpu.pixels_device_address().unwrap(), published);
            } else {
                assert!(gpu.pixels_device_address().is_err());
            }

            let (mut values, mut columns, mut count) = ([-1.; 12], [99; 12], [99]);
            let result = PyramidMeasurementBlockF32::process_with_metadata(
                &mut sparse_cpu,
                &[metadata],
                block,
                &mut values,
                &mut columns,
                &mut count,
            )
            .unwrap();
            assert_eq!(sparse.process_host(block, metadata).unwrap(), result);
            check_batch(&mut sparse, values, columns, count[0]);
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn reversed_readout_preserves_arrival_order_and_recovers_after_rejection() {
    let mut cpu =
        PyramidReadoutReconstructorF32::prepare(PyramidReadoutReconstructorF32Configuration {
            detector_size: SHAPE,
            region_lines: 3,
            block_lines: 1,
            region_samples: 4,
            detector_origins: DETECTOR_ORIGINS.to_vec(),
            detector_line_steps: LINE_STEPS.to_vec(),
            detector_sample_steps: SAMPLE_STEPS.to_vec(),
            pupil_size: (2, 2),
            pupil_origins: ORIGINS.to_vec(),
            pupil_mask: Some(MASK.to_vec()),
            reconstructed_count: 2,
            initial_reconstructor: Some(matrix()),
            reconstructed_schema: CONTROLLER_RESIDUAL_ERROR_V1.into(),
        })
        .unwrap();
    let mut sparse_cpu = PyramidReadoutMeasurementBlockF32::prepare(
        PyramidReadoutMeasurementBlockF32Configuration {
            detector_size: SHAPE,
            region_lines: 3,
            block_lines: 1,
            region_samples: 4,
            detector_origins: DETECTOR_ORIGINS.to_vec(),
            detector_line_steps: LINE_STEPS.to_vec(),
            detector_sample_steps: SAMPLE_STEPS.to_vec(),
            pupil_size: (2, 2),
            pupil_origins: ORIGINS.to_vec(),
            pupil_mask: Some(MASK.to_vec()),
            measurements_schema: "test.pyramid/measurements/1".into(),
            column_indices_schema: "test.pyramid/columns/1".into(),
            measurement_count_schema: "test.pyramid/count/1".into(),
        },
    )
    .unwrap();
    let mut pipeline =
        filtergraph_cuda::CudaProgressiveReadout::pyramid_readout(0, cpu.plan()).unwrap();
    let mut gpu = CudaPyramidPupils::readout_reconstruction(0, cpu.plan()).unwrap();
    let mut sparse = CudaPyramidPupils::readout_measurements(0, sparse_cpu.plan()).unwrap();
    for sequence in 1..=4 {
        let mut image = input(sequence);
        if sequence == 3 {
            image[9] = f32::NAN; // Unselected, so the readout mean rejects only on the terminal block.
        }
        for ordinal in 0..3 {
            let terminal = ordinal == 2;
            let sample =
                sample(sequence, ordinal, terminal).with_corrupted(sequence == 2 && ordinal == 1);
            let metadata = Some(sample);
            let block: Vec<_> = cpu
                .plan()
                .readout()
                .block_detector_indices(ordinal)
                .unwrap()
                .iter()
                .map(|&i| image[i])
                .collect();
            let (mut pixels, mut mean, mut reconstructed) = ([-1.; 12], [-1.], [-1.; 2]);
            let expected = PyramidReadoutReconstructorF32::process_with_metadata(
                &mut cpu,
                &[metadata],
                &block,
                &mut pixels,
                &mut mean,
                &mut reconstructed,
            );
            let (mut pp, mut pm, mut pr) = ([-1.; 12], [-1.], [-1.; 2]);
            let queued = pipeline.process_pyramid(&block, metadata, &mut pp, &mut pm, &mut pr);
            assert_eq!(queued.as_ref().ok(), expected.as_ref().ok());
            if queued.as_ref().is_ok_and(|s| s.is_complete()) {
                assert_eq!((pp, pm), (pixels, mean));
                // The CPU folds columns serially. Check the GPU result against
                // the independent 128-lane CUDA readout order, bit for bit.
                let groups = cpu.plan().pixel_completion_ordinals();
                for (row, &value) in pr.iter().enumerate() {
                    let mut expected = 0f32;
                    for ordinal in 0..3 {
                        let mut lanes = [0f32; 128];
                        for (i, col) in (0..12).filter(|&col| groups[col] == ordinal).enumerate() {
                            lanes[i] = matrix()[row * 12 + col].mul_add(pp[col], 0.);
                        }
                        for stride in [64, 32, 16, 8, 4, 2, 1] {
                            for i in 0..stride {
                                lanes[i] += lanes[i + stride];
                            }
                        }
                        expected += lanes[0];
                    }
                    assert_eq!(value.to_bits(), expected.to_bits());
                    assert!((value - reconstructed[row]).abs() <= 2e-6);
                }
            } else {
                assert_eq!((pp, pm, pr), ([-1.; 12], [-1.], [-1.; 2]));
            }
            let actual = gpu.process_host(&block, metadata);
            let (mut values, mut columns, mut count) = ([-1.; 12], [99; 12], [99]);
            let expected_sparse = PyramidReadoutMeasurementBlockF32::process_with_metadata(
                &mut sparse_cpu,
                &[metadata],
                &block,
                &mut values,
                &mut columns,
                &mut count,
            );
            let actual_sparse = sparse.process_host(&block, metadata);
            if sequence == 3 && terminal {
                assert!(expected.is_err() && expected_sparse.is_err());
                assert!(matches!(
                    actual,
                    Err(Error::PyramidPixels(
                        PyramidPixelError::NonFiniteInput { .. }
                    ))
                ));
                assert!(matches!(
                    actual_sparse,
                    Err(Error::PyramidPixels(
                        PyramidPixelError::NonFiniteInput { .. }
                    ))
                ));
                continue;
            }
            let expected = expected.unwrap();
            let expected_sparse = expected_sparse.unwrap();
            assert_eq!(actual.unwrap(), expected);
            assert_eq!(actual_sparse.unwrap(), expected_sparse);
            if expected.is_complete() {
                check_frame(&mut gpu, pixels, mean, reconstructed);
            }
            if expected_sparse.is_complete() {
                check_batch(&mut sparse, values, columns, count[0]);
            }
        }
    }
}

fn check_frame(
    gpu: &mut CudaPyramidPupils,
    pixels: [f32; 12],
    mean: [f32; 1],
    reconstruction: [f32; 2],
) {
    let (mut actual, mut actual_mean, mut reconstructed) = ([-1.; 12], [-1.], [-1.; 2]);
    gpu.download_pupils(&mut actual, &mut actual_mean).unwrap();
    gpu.download_reconstructed(&mut reconstructed).unwrap();
    assert_eq!(
        (actual, actual_mean, reconstructed),
        (pixels, mean, reconstruction)
    );
}

fn check_batch(gpu: &mut CudaPyramidPupils, values: [f32; 12], columns: [u32; 12], count: u32) {
    let (mut actual, mut actual_columns) = ([-1.; 12], [99; 12]);
    assert_eq!(
        gpu.download_measurements(&mut actual, &mut actual_columns)
            .unwrap(),
        count as usize
    );
    assert_eq!((actual, actual_columns), (values, columns));
}

#[test]
#[ignore = "requires a CUDA device"]
fn progressive_rows_own_borrowed_inputs_and_reject_incomplete_exposures() {
    use filtergraph_algorithms::SampleAcquisitionIdentity;
    let cpu = PyramidRowReconstructorF32::prepare(PyramidRowReconstructorF32Configuration {
        image_size: SHAPE,
        row_block_rows: 3,
        pupil_size: (2, 2),
        pupil_origins: ORIGINS.to_vec(),
        pupil_mask: Some(MASK.to_vec()),
        reconstructed_count: 2,
        initial_reconstructor: Some(matrix()),
        reconstructed_schema: CONTROLLER_RESIDUAL_ERROR_V1.into(),
    })
    .unwrap();
    let mut pipeline =
        filtergraph_cuda::CudaProgressiveReadout::pyramid_rows(0, cpu.plan()).unwrap();
    let mut out = [-1.; 2];
    let piece = |frame, last| {
        Some(
            sample(2 * frame + u64::from(last), if last { 3 } else { 0 }, last)
                .with_acquisition_identity(Some(
                    SampleAcquisitionIdentity::new([1; 16], 1, frame).unwrap(),
                )),
        )
    };
    let mut block = [1.; 12];
    assert!(
        !pipeline
            .process(&block, piece(1, false), &mut out)
            .unwrap()
            .is_complete()
    );
    block.fill(f32::NAN);
    assert!(
        pipeline
            .process(&[1.; 12], piece(1, true), &mut out)
            .unwrap()
            .is_complete()
    );
    assert_eq!(out, [0.; 2]);
    let mut invalid = [2.; 12];
    invalid[8] = f32::NAN;
    assert!(
        !pipeline
            .process(&invalid, piece(2, false), &mut out)
            .unwrap()
            .is_complete()
    );
    assert!(matches!(
        pipeline.process(&[2.; 12], piece(2, true), &mut out),
        Err(Error::PyramidPixels(_))
    ));
    assert_eq!(out, [0.; 2]);
    pipeline
        .process(&[1.; 12], piece(3, false), &mut out)
        .unwrap();
    let changed =
        piece(3, true).map(|m| m.with_exposure_duration_nanoseconds(std::num::NonZeroU64::new(99)));
    assert!(
        !pipeline
            .process(&[1.; 12], changed, &mut out)
            .unwrap()
            .is_complete()
    );
    pipeline
        .process(&[1.; 12], piece(4, false), &mut out)
        .unwrap();
    let recovered = pipeline
        .process(&[1.; 12], piece(4, true), &mut out)
        .unwrap();
    assert!(recovered.metadata().unwrap().is_discontinuous());
    assert_eq!(
        out,
        matrix()
            .chunks_exact(12)
            .map(|row| row.iter().sum::<f32>())
            .collect::<Vec<_>>()
            .as_slice()
    );
    pipeline
        .process(&[1.; 12], piece(5, false), &mut out)
        .unwrap();
    pipeline.reset().unwrap();
    assert!(
        !pipeline
            .process(&[1.; 12], piece(5, true), &mut out)
            .unwrap()
            .is_complete()
    );
    pipeline
        .process(&[1.; 12], piece(6, false), &mut out)
        .unwrap();
    // Drop with a live transfer also has to drain the ordered pipeline.
}

#[test]
#[ignore = "requires a CUDA device"]
fn replacement_inherits_only_the_committed_pyramid_gain() {
    let prepare = |scale| {
        PyramidRowReconstructorF32::prepare(PyramidRowReconstructorF32Configuration {
            image_size: (2, 2),
            row_block_rows: 1,
            pupil_size: (1, 1),
            pupil_origins: vec![[0, 0], [0, 1], [1, 0], [1, 1]],
            pupil_mask: None,
            reconstructed_count: 1,
            initial_reconstructor: Some(vec![scale; 4]),
            reconstructed_schema: CONTROLLER_RESIDUAL_ERROR_V1.into(),
        })
        .unwrap()
    };
    let mut old =
        filtergraph_cuda::CudaProgressiveReadout::pyramid_rows(0, prepare(1.).plan()).unwrap();
    let mut next =
        filtergraph_cuda::CudaProgressiveReadout::pyramid_rows(0, prepare(2.).plan()).unwrap();
    let mut out = [99.];
    let first = |seq| Some(sample(seq, 0, false));
    let last = |seq| Some(sample(seq, 1, true));
    old.process(&[2.; 2], first(1), &mut out).unwrap();
    old.process(&[2.; 2], last(1), &mut out).unwrap();
    old.process(&[9.; 2], first(2), &mut out).unwrap();
    next.inherit_history(&old).unwrap();
    assert!(
        !next
            .process(&[9.; 2], last(2), &mut out)
            .unwrap()
            .is_complete()
    );
    next.process(&[3.; 2], first(3), &mut out).unwrap();
    let published = next.process(&[3.; 2], last(3), &mut out).unwrap();
    assert!(published.metadata().unwrap().is_discontinuous());
    assert_eq!(out, [12.]);
}
