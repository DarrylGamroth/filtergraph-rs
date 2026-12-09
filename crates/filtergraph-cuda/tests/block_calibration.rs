#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmInput, AlgorithmProcessResult, PixelCalibrationReadoutU16F32,
    PixelCalibrationReadoutU16F32Configuration, PixelCalibrationRowU16F32,
    PixelCalibrationRowU16F32Configuration, SampleMetadata,
};
use filtergraph_cuda::CudaBlockCalibration;

#[test]
#[ignore = "requires a CUDA device"]
fn row_offsets_select_full_detector_planes_across_replays() {
    // Each two-row block crosses a 256-thread launch boundary.
    const COLUMNS: usize = 137;
    const BLOCK: usize = 2 * COLUMNS;
    let extent = 6 * COLUMNS;
    let mut flat: Vec<_> = (0..extent).map(|i| 0.25 * (i % 11) as f32).collect();
    flat[extent - 1] = -f32::MAX;
    let config = PixelCalibrationRowU16F32Configuration {
        image_size: (6, COLUMNS),
        row_block_rows: 2,
        initial_flat: Some(flat),
        initial_background: Some((0..extent).map(|i| (i % 17) as f32 - 0.75).collect()),
    };
    let mut cpu = PixelCalibrationRowU16F32::prepare(config.clone()).unwrap();
    let mut gpu = CudaBlockCalibration::row(0, config).unwrap();
    assert_eq!(gpu.block_elements(), BLOCK);
    let mut actual = [0.0; BLOCK];
    let mut expected = [0.0; BLOCK];
    let raw = std::array::from_fn::<_, BLOCK, _>(|i| (i * 71 + 19) as u16);
    let first = SampleMetadata::new(77, 0).with_timestamp_nanoseconds(Some(123_456));

    let terminal = SampleMetadata::new(76, 4).with_terminal(true);
    for (step, sample) in [terminal, first, first, first, first]
        .into_iter()
        .enumerate()
    {
        match step {
            1 => {
                PixelCalibrationRowU16F32::reset(&mut cpu);
                gpu.reset();
                for invalid in [
                    None,
                    Some(SampleMetadata::new(77, 1)),
                    Some(SampleMetadata::new(77, 6)),
                    Some(first.with_terminal(true)),
                    Some(terminal.with_terminal(false)),
                ] {
                    let previous = actual;
                    assert!(gpu.process(&raw, &mut actual, invalid).is_err());
                    assert_eq!(actual.map(f32::to_bits), previous.map(f32::to_bits));
                }
            }
            2 => {
                let flat = vec![-0.0; extent];
                cpu.replace_parameter(2, AlgorithmInput::from(&flat[..]))
                    .unwrap()
                    .unwrap();
                gpu.replace_flat(&flat).unwrap();
            }
            3 => {
                let background = vec![65536.0; extent];
                cpu.replace_parameter(3, AlgorithmInput::from(&background[..]))
                    .unwrap()
                    .unwrap();
                gpu.replace_background(&background).unwrap();
            }
            4 => {
                assert!(gpu.replace_flat(&[1.0]).is_err());
                assert!(
                    gpu.replace_background(&vec![f32::INFINITY; extent])
                        .is_err()
                );
            }
            _ => {}
        }
        let reference = PixelCalibrationRowU16F32::process_with_metadata(
            &mut cpu,
            &[Some(sample)],
            &raw,
            &mut expected,
        )
        .unwrap();
        let result = gpu.process(&raw, &mut actual, Some(sample)).unwrap();
        assert_eq!(result, reference);
        assert_eq!(
            result,
            AlgorithmProcessResult::complete_with_metadata(
                sample.with_discontinuity(matches!(step, 1..=3)),
            )
        );
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        if step == 0 {
            assert_eq!(actual[BLOCK - 1], f32::NEG_INFINITY);
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn readout_reorders_detector_calibration_and_preserves_failed_block() {
    // Two rotated, oppositely directed regions cover a 4 by 8 detector.
    let config = PixelCalibrationReadoutU16F32Configuration {
        detector_size: (4, 8),
        region_lines: 4,
        block_lines: 2,
        region_samples: 4,
        detector_origins: vec![[3, 0], [3, 7]],
        detector_line_steps: vec![[0, 1], [0, -1]],
        detector_sample_steps: vec![[-1, 0], [-1, 0]],
        initial_flat: None,
        initial_background: Some((0..32).map(|i| i as f32 + 0.5).collect()),
    };
    let mut cpu = PixelCalibrationReadoutU16F32::prepare(config.clone()).unwrap();
    let mut gpu = CudaBlockCalibration::readout(0, config).unwrap();
    assert_eq!(gpu.block_elements(), 16);
    let raw = std::array::from_fn::<_, 16, _>(|i| (i * 4099) as u16);
    let mut actual = [91.0; 16];
    let mut expected = actual;
    // Acquisition offsets are ordinals even when a block contains two lines.
    for (step, ordinal) in [0, 1, 0, 1, 1].into_iter().enumerate() {
        let sample = SampleMetadata::new(300 + step as u64, ordinal)
            .with_terminal(ordinal == 1)
            .with_corrupted(step == 3)
            .with_discontinuity(step == 4);
        if step == 1 {
            let flat: Vec<_> = (0..32).map(|i| -0.125 * i as f32).collect();
            cpu.replace_parameter(2, AlgorithmInput::from(&flat[..]))
                .unwrap()
                .unwrap();
            gpu.replace_flat(&flat).unwrap();
            let previous = actual;
            assert!(
                gpu.process(&raw, &mut actual, Some(SampleMetadata::new(300, 2)))
                    .is_err()
            );
            assert!(
                gpu.process(&raw, &mut actual, Some(sample.with_terminal(false)))
                    .is_err()
            );
            assert!(gpu.process(&raw[..15], &mut actual, Some(sample)).is_err());
            assert!(gpu.process(&raw, &mut actual[..15], Some(sample)).is_err());
            assert_eq!(actual, previous);
        } else if step == 2 {
            let background: Vec<_> = (0..32).map(|i| 2048.25 - i as f32).collect();
            cpu.replace_parameter(3, AlgorithmInput::from(&background[..]))
                .unwrap()
                .unwrap();
            gpu.replace_background(&background).unwrap();
        }
        let reference = PixelCalibrationReadoutU16F32::process_with_metadata(
            &mut cpu,
            &[Some(sample)],
            &raw,
            &mut expected,
        )
        .unwrap();
        assert_eq!(
            gpu.process(&raw, &mut actual, Some(sample)).unwrap(),
            reference
        );
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    }
}

#[test]
fn unrepresentable_detector_planes_fail_before_allocation_or_device_selection() {
    use filtergraph_algorithms::{
        DetectorFrameAssemblerF32, DetectorFrameAssemblerF32Configuration,
    };
    use filtergraph_cuda::{CudaDetectorFrameAssembler, Error};

    let row = PixelCalibrationRowU16F32Configuration {
        image_size: (usize::MAX - 1, 1),
        row_block_rows: 2,
        initial_flat: None,
        initial_background: None,
    };
    let readout = PixelCalibrationReadoutU16F32Configuration {
        detector_size: (usize::MAX, 1),
        region_lines: usize::MAX,
        block_lines: 1,
        region_samples: 1,
        detector_origins: vec![[0, 0]],
        detector_line_steps: vec![[1, 0]],
        detector_sample_steps: vec![[0, 1]],
        initial_flat: None,
        initial_background: None,
    };
    let assembler = DetectorFrameAssemblerF32Configuration {
        detector_size: readout.detector_size,
        region_lines: readout.region_lines,
        block_lines: readout.block_lines,
        region_samples: readout.region_samples,
        detector_origins: readout.detector_origins.clone(),
        detector_line_steps: readout.detector_line_steps.clone(),
        detector_sample_steps: readout.detector_sample_steps.clone(),
    };
    assert!(PixelCalibrationRowU16F32::prepare(row.clone()).is_err());
    assert!(PixelCalibrationReadoutU16F32::prepare(readout.clone()).is_err());
    assert!(DetectorFrameAssemblerF32::prepare(assembler.clone()).is_err());
    assert!(matches!(
        CudaBlockCalibration::row(usize::MAX, row),
        Err(Error::RowCalibrationPreparation(_))
    ));
    assert!(matches!(
        CudaBlockCalibration::readout(usize::MAX, readout),
        Err(Error::ReadoutCalibrationPreparation(_))
    ));
    assert!(matches!(
        CudaDetectorFrameAssembler::new(usize::MAX, assembler),
        Err(Error::DetectorFrameAssemblerPreparation(_))
    ));
}
