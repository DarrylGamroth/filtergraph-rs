#![cfg(feature = "cuda")]

use std::num::NonZeroU64;

use filtergraph_algorithms::{
    AlgorithmInput, AlgorithmProcessResult, ChoppedImageKind, DeclarationPreparationError,
    DeclarationProcessError, DetectorFrameAssemblerError, DetectorFrameAssemblerF32,
    DetectorFrameAssemblerF32Configuration, DetectorFrameAssemblerProcessError,
    DetectorReadoutProfileError, NativeProcessError, PixelCalibrationReadoutU16F32,
    PixelCalibrationReadoutU16F32Configuration, PortError, SampleAcquisitionIdentity, SampleClock,
    SampleExposureStart, SampleMetadata, SampleReferenceTimestamp, SampleTriggerState,
};
use filtergraph_cuda::{CudaCalibratedFrameAssembler, CudaDetectorFrameAssembler, Error};

const COLUMNS: usize = 131;
const BLOCK: usize = 2 * COLUMNS;
const FRAME: usize = 6 * COLUMNS;

fn configuration() -> DetectorFrameAssemblerF32Configuration {
    DetectorFrameAssemblerF32Configuration {
        detector_size: (6, COLUMNS),
        region_lines: 3,
        block_lines: 1,
        region_samples: COLUMNS,
        detector_origins: vec![[0, 0], [5, COLUMNS - 1]],
        detector_line_steps: vec![[1, 0], [-1, 0]],
        detector_sample_steps: vec![[0, 1], [0, -1]],
    }
}

fn sample(sequence: u64, ordinal: u32) -> SampleMetadata {
    SampleMetadata::new(sequence, ordinal).with_terminal(ordinal == 2)
}

fn sample_with_identity(sequence: u64, ordinal: u32) -> SampleMetadata {
    sample(sequence, ordinal)
        .with_timestamp_nanoseconds(Some(-42 - i64::from(ordinal)))
        .with_acquisition_identity(Some(
            SampleAcquisitionIdentity::new([12; 16], 30, 4_096).unwrap(),
        ))
        .with_exposure_duration_nanoseconds(NonZeroU64::new(800))
        .with_exposure_start(Some(SampleExposureStart::new(-800, SampleClock::Model)))
        .with_reference_timestamp(Some(
            SampleReferenceTimestamp::new(u64::MAX - 9, Some(800), SampleClock::Tai).unwrap(),
        ))
        .with_chopped_image_kind(Some(ChoppedImageKind::Fringed))
        .with_trigger_state(Some(SampleTriggerState::Mixed))
}

fn block(step: usize) -> [f32; BLOCK] {
    // Include quiet and signaling NaNs, signed zeros, subnormals, and infinities.
    const BITS: [u32; 8] = [
        0x7fc0_beef,
        0xff80_0071,
        0,
        0x8000_0000,
        1,
        0x8000_0001,
        0x7f80_0000,
        0xff80_0000,
    ];
    std::array::from_fn(|index| {
        if index % 17 < BITS.len() {
            f32::from_bits(BITS[(index + step) % BITS.len()])
        } else {
            (step * BLOCK + index) as f32
        }
    })
}

#[test]
fn invalid_mapping_is_rejected_before_cuda_initialization() {
    let mut invalid = configuration();
    invalid.detector_sample_steps.pop();
    assert!(matches!(
        CudaDetectorFrameAssembler::new(usize::MAX, invalid),
        Err(Error::DetectorFrameAssemblerPreparation(
            DeclarationPreparationError::Algorithm(
                DetectorReadoutProfileError::RegionExtent { .. }
            )
        ))
    ));
}

#[test]
#[ignore = "requires a CUDA device"]
fn frame_assembler_matches_cpu_declaration_across_terminal_publication_and_loss() {
    use Step::{Complete, Deferred, Malformed, MissingMetadata, Reset};

    enum Step {
        Complete(SampleMetadata, bool),
        Deferred(SampleMetadata),
        Malformed,
        MissingMetadata,
        Reset,
    }

    let mut cpu = DetectorFrameAssemblerF32::prepare(configuration()).unwrap();
    let mut gpu = CudaDetectorFrameAssembler::new(0, configuration()).unwrap();
    let mut expected = [f32::from_bits(0x7fc0_1234); FRAME];
    let mut actual = expected;
    let steps = [
        Deferred(sample(1, 0)),
        Malformed,
        Deferred(sample(1, 1)),
        Complete(sample(1, 2), false),
        Deferred(sample(2, 0)),
        Deferred(sample(2, 2)), // Gap.
        Deferred(sample(3, 0)),
        Deferred(sample(4, 0)), // A new start supersedes the active frame.
        Deferred(sample(4, 1)),
        Complete(sample(4, 2), true),
        Deferred(sample(5, 0)),
        Deferred(sample(5, 1).with_corrupted(true)),
        Deferred(sample(5, 2)),
        Deferred(sample(6, 0)),
        Deferred(sample(6, 1)),
        Complete(sample(6, 2), true),
        Deferred(sample(7, 0)),
        Deferred(sample(7, 1).with_terminal(true)),
        Deferred(sample(8, 0)),
        Deferred(sample(8, 1).with_discontinuity(true)),
        Deferred(sample(9, 0)),
        Deferred(sample(10, 1)), // Different sequence within a frame.
        Deferred(sample(10, u32::MAX)),
        Deferred(sample(11, 0)),
        Reset,
        Deferred(sample(11, 1)),
        Deferred(sample(12, 0)),
        Deferred(sample(12, 1)),
        Complete(sample(12, 2), true),
        Deferred(sample(13, 0)),
        MissingMetadata,
        Deferred(sample(13, 1)),
        Deferred(sample(14, 0)),
        Deferred(sample(14, 1)),
        Complete(sample(14, 2), true),
        Deferred(sample(15, 0).with_discontinuity(true)),
        Deferred(sample(15, 1)),
        Complete(sample(15, 2), true),
        Deferred(sample_with_identity(20, 0)),
        Deferred(sample_with_identity(21, 1)),
        Complete(sample_with_identity(22, 2), false),
        Deferred(sample_with_identity(23, 0)),
        Deferred(sample_with_identity(23, 1)),
        Deferred(sample_with_identity(23, 2).with_acquisition_identity(Some(
            SampleAcquisitionIdentity::new([12; 16], 30, 4_097).unwrap(),
        ))),
        Deferred(sample_with_identity(24, 0)),
        Deferred(sample_with_identity(24, 1)),
        Deferred(
            sample_with_identity(24, 2).with_exposure_duration_nanoseconds(NonZeroU64::new(801)),
        ),
        Deferred(sample_with_identity(25, 0)),
        Deferred(sample_with_identity(25, 1)),
        Deferred(sample_with_identity(25, 2).with_acquisition_identity(None)),
        Deferred(sample_with_identity(26, 0).with_acquisition_identity(None)),
        Deferred(sample_with_identity(26, 1).with_acquisition_identity(None)),
        Deferred(sample_with_identity(26, 2)),
        Deferred(sample_with_identity(27, 0).with_acquisition_identity(None)),
        Deferred(sample_with_identity(27, 1).with_acquisition_identity(None)),
        Deferred(
            sample_with_identity(27, 2)
                .with_acquisition_identity(None)
                .with_trigger_state(None),
        ),
        Deferred(sample_with_identity(28, 0)),
        Deferred(sample_with_identity(29, 1)),
        Complete(sample_with_identity(30, 2), true),
    ];
    for (index, step) in steps.into_iter().enumerate() {
        let block = block(index);
        let previous = actual.map(f32::to_bits);
        let (metadata, publication) = match step {
            Complete(sample, discontinuity) => (
                sample,
                AlgorithmProcessResult::complete_with_metadata(
                    sample.with_offset(0).with_discontinuity(discontinuity),
                ),
            ),
            Deferred(sample) => (sample, AlgorithmProcessResult::deferred()),
            Reset => {
                DetectorFrameAssemblerF32::reset(&mut cpu);
                gpu.reset();
                continue;
            }
            MissingMetadata => {
                assert_eq!(
                    DetectorFrameAssemblerF32::process_with_metadata(
                        &mut cpu,
                        &[None],
                        &block,
                        &mut expected,
                    ),
                    Err(NativeProcessError::Process(
                        DeclarationProcessError::Algorithm(
                            DetectorFrameAssemblerProcessError::MissingSampleMetadata,
                        )
                    ))
                );
                assert!(matches!(
                    gpu.process(&block, &mut actual, None),
                    Err(Error::DetectorFrameAssembler(
                        DetectorFrameAssemblerProcessError::MissingSampleMetadata
                    ))
                ));
                assert_eq!(actual.map(f32::to_bits), previous);
                continue;
            }
            Malformed => {
                // A port error takes precedence over missing metadata and leaves the frame active.
                for (input, output) in [
                    (BLOCK - 1, FRAME),
                    (BLOCK, FRAME - 1),
                    (BLOCK - 1, FRAME - 1),
                ] {
                    let (expected_extent, actual_extent) = if input < BLOCK {
                        (BLOCK, input)
                    } else {
                        (FRAME, output)
                    };
                    assert!(matches!(
                        DetectorFrameAssemblerF32::process_with_metadata(
                            &mut cpu,
                            &[None],
                            &block[..input],
                            &mut expected[..output],
                        ),
                        Err(NativeProcessError::Process(DeclarationProcessError::Port(
                            PortError::Extent { expected, actual }
                        ))) if expected == expected_extent && actual == actual_extent
                    ));
                    let extent = if input < BLOCK {
                        DetectorFrameAssemblerError::InputExtent {
                            expected: BLOCK,
                            actual: input,
                        }
                    } else {
                        DetectorFrameAssemblerError::OutputExtent {
                            expected: FRAME,
                            actual: output,
                        }
                    };
                    assert!(matches!(
                        gpu.process(&block[..input], &mut actual[..output], None),
                        Err(Error::DetectorFrameAssembler(
                            DetectorFrameAssemblerProcessError::Assembly(error)
                        )) if error == extent
                    ));
                    assert_eq!(actual.map(f32::to_bits), previous);
                }
                continue;
            }
        };
        let cpu_publication = DetectorFrameAssemblerF32::process_with_metadata(
            &mut cpu,
            &[Some(metadata)],
            &block,
            &mut expected,
        )
        .unwrap();
        let gpu_publication = gpu.process(&block, &mut actual, Some(metadata)).unwrap();
        assert_eq!(cpu_publication, publication, "step {index}");
        assert_eq!(gpu_publication, publication, "step {index}");
        assert_eq!(
            actual.map(f32::to_bits),
            expected.map(f32::to_bits),
            "step {index}"
        );
        if publication == AlgorithmProcessResult::Deferred {
            assert_eq!(actual.map(f32::to_bits), previous, "step {index}");
        }
    }
}

fn calibration_configuration() -> PixelCalibrationReadoutU16F32Configuration {
    let geometry = configuration();
    PixelCalibrationReadoutU16F32Configuration {
        detector_size: geometry.detector_size,
        region_lines: geometry.region_lines,
        block_lines: geometry.block_lines,
        region_samples: geometry.region_samples,
        detector_origins: geometry.detector_origins,
        detector_line_steps: geometry.detector_line_steps,
        detector_sample_steps: geometry.detector_sample_steps,
        initial_flat: Some(
            (0..FRAME)
                .map(|i| if i % 13 == 0 { -0.0 } else { 0.125 * i as f32 })
                .collect(),
        ),
        initial_background: Some((0..FRAME).map(|i| 123.75 - i as f32).collect()),
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn raw_readout_assembly_matches_the_composed_declarations() {
    let config = calibration_configuration();
    let mut calibration = PixelCalibrationReadoutU16F32::prepare(config.clone()).unwrap();
    let mut assembler = DetectorFrameAssemblerF32::prepare(configuration()).unwrap();
    let mut gpu = CudaCalibratedFrameAssembler::new(0, config).unwrap();
    let mut actual = [f32::from_bits(0x7fc0_5678); FRAME];
    let mut expected = actual;
    let mut calibrated = [0.; BLOCK];

    for step in 0..18 {
        let ordinal = (step % 3) as u32;
        // Publication sequence changes on every block within a physical acquisition.
        let sample = sample_with_identity(42 + step as u64, ordinal).with_corrupted(step == 4);
        let raw = std::array::from_fn::<_, BLOCK, _>(|i| ((step * 1787 + i * 709) % 65536) as u16);
        if step == 1 {
            assert!(gpu.process(&raw, &mut actual, None).is_err());
            assert!(
                gpu.process(&raw, &mut actual, Some(sample.with_terminal(true)))
                    .is_err()
            );
            assert!(
                gpu.process(&raw[..BLOCK - 1], &mut actual, Some(sample))
                    .is_err()
            );
        }
        match step {
            7 => {
                let flat = [f32::MAX; FRAME];
                calibration
                    .replace_parameter(2, AlgorithmInput::from(&flat[..]))
                    .unwrap()
                    .unwrap();
                gpu.replace_flat(&flat).unwrap();
            }
            12 => {
                let background = [65536.; FRAME];
                calibration
                    .replace_parameter(3, AlgorithmInput::from(&background[..]))
                    .unwrap()
                    .unwrap();
                gpu.replace_background(&background).unwrap();
                assert!(gpu.replace_background(&[f32::NAN; FRAME]).is_err());
            }
            15 => {
                PixelCalibrationReadoutU16F32::reset(&mut calibration);
                DetectorFrameAssemblerF32::reset(&mut assembler);
                gpu.reset();
            }
            _ => {}
        }
        let publication = PixelCalibrationReadoutU16F32::process_with_metadata(
            &mut calibration,
            &[Some(sample)],
            &raw,
            &mut calibrated,
        )
        .unwrap();
        let AlgorithmProcessResult::Complete { metadata } = publication else {
            panic!("calibration must publish its block");
        };
        let reference = DetectorFrameAssemblerF32::process_with_metadata(
            &mut assembler,
            &[metadata],
            &calibrated,
            &mut expected,
        )
        .unwrap();
        assert_eq!(
            gpu.process(&raw, &mut actual, Some(sample)).unwrap(),
            reference
        );
        assert_eq!(reference.is_complete(), matches!(step, 2 | 11 | 14 | 17));
        assert_eq!(
            actual.map(f32::to_bits),
            expected.map(f32::to_bits),
            "step {step}"
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn malformed_frame_buffer_preserves_parameter_discontinuity_for_retry() {
    let mut graph = CudaCalibratedFrameAssembler::new(0, calibration_configuration()).unwrap();
    let raw = [10; BLOCK];
    let mut frame = [91.0; FRAME];

    assert_eq!(
        graph.process(&raw, &mut frame, Some(sample(1, 0))).unwrap(),
        AlgorithmProcessResult::Deferred
    );
    graph.replace_flat(&[0.; FRAME]).unwrap();
    assert!(
        graph
            .process(&raw, &mut frame[..FRAME - 1], Some(sample(1, 1)))
            .is_err()
    );
    for ordinal in [1, 2] {
        assert_eq!(
            graph
                .process(&raw, &mut frame, Some(sample(1, ordinal)))
                .unwrap(),
            AlgorithmProcessResult::Deferred
        );
    }
    assert_eq!(frame, [91.; FRAME]);
    for ordinal in [0, 1, 2] {
        let result = graph
            .process(&raw, &mut frame, Some(sample(2, ordinal)))
            .unwrap();
        if ordinal == 2 {
            assert_eq!(
                result,
                AlgorithmProcessResult::complete_with_metadata(
                    sample(2, 2).with_offset(0).with_discontinuity(true)
                )
            );
        }
    }
    assert!(frame.iter().all(|&pixel| pixel == 0.0));
}
