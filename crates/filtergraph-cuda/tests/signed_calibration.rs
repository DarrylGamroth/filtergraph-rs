#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmInput, AlgorithmProcessResult, DeclarationProcessError, PixelCalibrationF32,
    PixelCalibrationF32Configuration, PixelCalibrationF32Error, PortError, PreparedAlgorithm,
    SampleMetadata,
};
use filtergraph_cuda::{CudaPixelCalibrationF32, Error};

fn configuration(image_size: (usize, usize)) -> PixelCalibrationF32Configuration {
    PixelCalibrationF32Configuration {
        image_size,
        input_schema: "org.example.detector-signed/1".into(),
        initial_flat: None,
        initial_background: None,
    }
}

fn assert_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(actual.to_bits(), expected.to_bits(), "pixel {index}");
    }
}

fn compare_frames(
    cpu: &mut PreparedAlgorithm<PixelCalibrationF32>,
    gpu: &mut CudaPixelCalibrationF32,
    raw: &[f32],
) {
    let mut expected = vec![71.0; raw.len()];
    let mut actual = vec![39.0; raw.len()];
    let metadata = SampleMetadata::new(73, 9)
        .with_timestamp_nanoseconds(Some(12_345))
        .with_discontinuity(true)
        .with_corrupted(true);
    let reference =
        PixelCalibrationF32::process_with_metadata(cpu, &[Some(metadata)], raw, &mut expected)
            .unwrap();
    assert_eq!(reference, AlgorithmProcessResult::complete());
    assert_eq!(gpu.process(raw, &mut actual).unwrap(), reference);
    assert_bits(&actual, &expected);
}

fn compare_rejection(
    cpu: &mut PreparedAlgorithm<PixelCalibrationF32>,
    gpu: &mut CudaPixelCalibrationF32,
    raw: &[f32],
    output_len: usize,
    error: DeclarationProcessError<PixelCalibrationF32Error>,
) {
    let previous: Vec<_> = (0..output_len)
        .map(|i| {
            if i % 2 == 0 {
                -0.0
            } else {
                f32::from_bits(0x7fc0_0123)
            }
        })
        .collect();
    let mut expected = previous.clone();
    let mut actual = previous.clone();
    assert_eq!(
        PixelCalibrationF32::process(cpu, raw, &mut expected),
        Err(error.clone())
    );
    assert!(
        matches!(gpu.process(raw, &mut actual), Err(Error::SignedCalibrationSample(cause)) if cause == error)
    );
    assert_bits(&expected, &previous);
    assert_bits(&actual, &previous);
}

#[test]
fn invalid_declarations_fail_before_device_selection() {
    let valid = configuration((3, 7));
    for invalid in [
        configuration((0, 7)),
        configuration((3, 0)),
        configuration((usize::MAX, 2)),
        configuration((u32::MAX as usize / size_of::<f32>() + 1, 1)),
        PixelCalibrationF32Configuration {
            input_schema: "  ".into(),
            ..valid.clone()
        },
        PixelCalibrationF32Configuration {
            input_schema: "invalid-schema".into(),
            ..valid.clone()
        },
        PixelCalibrationF32Configuration {
            initial_flat: Some(vec![1.0; 20]),
            ..valid.clone()
        },
        PixelCalibrationF32Configuration {
            initial_background: Some(vec![f32::INFINITY; 21]),
            ..valid
        },
    ] {
        let error = PixelCalibrationF32::prepare(invalid.clone()).err().unwrap();
        assert!(matches!(
            CudaPixelCalibrationF32::new(usize::MAX, invalid),
            Err(Error::SignedCalibrationPreparation(cause)) if cause == error
        ));
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn signed_frames_match_cpu_across_non_square_extents_and_parameter_updates() {
    for image_size in [(3, 137), (1, 259), (259, 1)] {
        let config = configuration(image_size);
        let len = image_size.0 * image_size.1;
        let mut cpu = PixelCalibrationF32::prepare(config.clone()).unwrap();
        let mut gpu = CudaPixelCalibrationF32::new(0, config).unwrap();
        let mut raw: Vec<_> = (0..len).map(|i| (i % 47) as f32 / 3.0 - 8.0).collect();
        raw[0] = -0.0;
        raw[1] = f32::from_bits(1);
        raw[len - 1] = -f32::MIN_POSITIVE;
        compare_frames(&mut cpu, &mut gpu, &raw);

        let mut flat: Vec<_> = (0..len).map(|i| (i % 9) as f32 / 7.0 - 0.5).collect();
        flat[0] = -1.0;
        flat[1] = 2.0;
        flat[len - 1] = 0.5;
        cpu.replace_parameter(2, AlgorithmInput::from(&flat[..]))
            .unwrap()
            .unwrap();
        gpu.replace_flat(&flat).unwrap();
        flat.fill(88.0);
        compare_frames(&mut cpu, &mut gpu, &raw);

        let mut background: Vec<_> = (0..len).map(|i| (i % 13) as f32 / 11.0 - 0.25).collect();
        background[1] = -f32::from_bits(1);
        background[len - 1] = f32::MIN_POSITIVE;
        cpu.replace_parameter(3, AlgorithmInput::from(&background[..]))
            .unwrap()
            .unwrap();
        gpu.replace_background(&background).unwrap();
        compare_frames(&mut cpu, &mut gpu, &raw);

        let invalid_background = vec![f32::NAN; len];
        let invalid = [
            (2, AlgorithmInput::from(&flat[..])),
            (3, AlgorithmInput::from(&invalid_background[..])),
        ];
        let error = cpu.replace_parameters(&invalid).unwrap_err();
        assert!(
            matches!(gpu.replace_calibration(&flat, &invalid_background), Err(Error::SignedCalibrationParameter(cause)) if cause == error)
        );
        assert!(gpu.replace_background(&background[..len - 1]).is_err());
        flat[0] = f32::NEG_INFINITY;
        assert!(gpu.replace_flat(&flat).is_err());
        cpu.reset();
        gpu.reset();
        compare_frames(&mut cpu, &mut gpu, &raw);

        flat[0] = -0.25;
        flat[len - 1] = -3.0;
        background.fill(0.25);
        cpu.replace_parameters(&[
            (2, AlgorithmInput::from(&flat[..])),
            (3, AlgorithmInput::from(&background[..])),
        ])
        .unwrap();
        gpu.replace_calibration(&flat, &background).unwrap();
        compare_frames(&mut cpu, &mut gpu, &raw);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn rejects_the_first_column_major_failure_and_publishes_the_next_valid_frame() {
    const COLUMNS: usize = 137;
    const LEN: usize = 3 * COLUMNS;
    let row_major_first = COLUMNS - 1;
    let column_major_first = 2 * COLUMNS;
    let mut flat = vec![0.5; LEN];
    flat[row_major_first] = f32::MAX;
    flat[column_major_first] = f32::MAX;
    let mut background = vec![0.0; LEN];
    background[LEN - 1] = -f32::MAX;
    let config = PixelCalibrationF32Configuration {
        initial_flat: Some(flat),
        initial_background: Some(background),
        ..configuration((3, COLUMNS))
    };
    let mut cpu = PixelCalibrationF32::prepare(config.clone()).unwrap();
    let mut gpu = CudaPixelCalibrationF32::new(0, config).unwrap();
    let valid = vec![-0.5; LEN];
    compare_frames(&mut cpu, &mut gpu, &valid);

    let input = PixelCalibrationF32Error::NonFiniteInput;
    let output = PixelCalibrationF32Error::NonFiniteOutput;
    for (first_in_rows, first_in_columns, error) in [
        (f32::NAN, 2.0, output),
        (-2.0, f32::from_bits(0x7f80_0001), input),
        (0.5, f32::INFINITY, input),
        (f32::NEG_INFINITY, 0.5, input),
    ] {
        let mut raw = valid.clone();
        raw[row_major_first] = first_in_rows;
        raw[column_major_first] = first_in_columns;
        compare_rejection(
            &mut cpu,
            &mut gpu,
            &raw,
            LEN,
            DeclarationProcessError::Algorithm(error),
        );
        compare_frames(&mut cpu, &mut gpu, &valid);
    }

    let mut raw = valid.clone();
    raw[LEN - 1] = f32::MAX;
    compare_rejection(
        &mut cpu,
        &mut gpu,
        &raw,
        LEN,
        DeclarationProcessError::Algorithm(output),
    );

    raw[0] = f32::NAN;
    compare_rejection(
        &mut cpu,
        &mut gpu,
        &raw[..LEN - 1],
        LEN + 1,
        DeclarationProcessError::Port(PortError::Extent {
            expected: LEN,
            actual: LEN - 1,
        }),
    );
    compare_rejection(
        &mut cpu,
        &mut gpu,
        &raw,
        LEN + 1,
        DeclarationProcessError::Port(PortError::Extent {
            expected: LEN,
            actual: LEN + 1,
        }),
    );
    gpu.reset();
    cpu.reset();
    compare_frames(&mut cpu, &mut gpu, &valid);
}
