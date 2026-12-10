#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, AlgorithmProperties, ChoppedImageKind as Kind, PropertyAssignment,
    PropertyValue, SampleAcquisitionIdentity, SampleMetadata, SampleTriggerState, ScalarOrVector,
    SccCorrectionError as SampleError, SccCorrectionF32, SccCorrectionF32Configuration,
};
use filtergraph_cuda::{CudaSccCorrection, Error};
use std::num::NonZeroU64;

fn configuration(sign: &str) -> SccCorrectionF32Configuration {
    SccCorrectionF32Configuration {
        frame_size: (2, 3),
        controller_coordinate_count: 2,
        image_schema: "test/scc-image-f32/1".into(),
        exposure_duration_nanoseconds: 500,
        coordinate_order: vec![1, 2],
        command_unit: "controller-unit".into(),
        reconstructor_sign: sign.into(),
        reference_difference: vec![0.25, 0., 0., -0.25, 0., 1.],
        correction_mask: vec![true, false, false, true, false, true],
        reconstructor: vec![1., 0., 0., 1., 0.5, -0.25],
        fringed_response: vec![0.125, -0.75, 0.5, 0.25],
        unfringed_response: vec![0.25, 0.125, -0.5, 0.75],
        bias_command: vec![0.25, -0.5],
        command_limits: (ScalarOrVector::Scalar(-4.), ScalarOrVector::Scalar(4.)),
        gain: 0.5,
        pole: 0.75,
    }
}

fn sample(sequence: u64, generation: u64, kind: Kind) -> SampleMetadata {
    SampleMetadata::new(sequence + 100, 0)
        .with_acquisition_identity(Some(
            SampleAcquisitionIdentity::new([11; 16], generation, sequence).unwrap(),
        ))
        .with_exposure_duration_nanoseconds(NonZeroU64::new(500))
        .with_chopped_image_kind(Some(kind))
        .with_trigger_state(Some(SampleTriggerState::Low))
}

fn assert_command(gpu: &mut CudaSccCorrection, output: [f32; 2]) -> [f32; 2] {
    let mut actual = [f32::NAN; 2];
    gpu.download_command(&mut actual).unwrap();
    assert_eq!(actual.map(f32::to_bits), output.map(f32::to_bits));
    actual
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn rolls_opposite_role_exposures_and_commits_only_the_matching_metadata() {
    let unfringed = [2., 10., 15., 17., 4., 5.];
    let fringed = [3., 11., 15., 18., 4.5, 6.];
    let exposures = [
        (unfringed, sample(1, 2, Kind::Unfringed)),
        (fringed, sample(2, 2, Kind::Fringed)),
        (unfringed, sample(2, 2, Kind::Unfringed)),
        (
            unfringed,
            sample(3, 2, Kind::Unfringed).with_exposure_duration_nanoseconds(NonZeroU64::new(7)),
        ),
        (
            unfringed,
            sample(3, 2, Kind::Unfringed).with_corrupted(true),
        ),
        (unfringed, sample(3, 2, Kind::Unfringed)),
        (fringed, sample(5, 2, Kind::Fringed)),
        (
            unfringed,
            sample(6, 2, Kind::Unfringed).with_discontinuity(true),
        ),
        (fringed, sample(7, 2, Kind::Mixed)),
        (unfringed, sample(8, 2, Kind::Unfringed)),
        (fringed, sample(9, 1, Kind::Fringed)),
        (fringed, sample(9, 2, Kind::Fringed)),
        (
            unfringed,
            sample(1, 3, Kind::Unfringed).with_acquisition_identity(None),
        ),
        (unfringed, sample(1, 3, Kind::Unfringed)),
        (fringed, sample(2, 3, Kind::Fringed)),
    ];
    for sign in ["command_error", "correction"] {
        let prepared = SccCorrectionF32::prepare(configuration(sign)).unwrap();
        let mut plan = prepared.plan().clone();
        let mut workspace = prepared.workspace().clone();
        let mut gpu = CudaSccCorrection::new(0, &plan).unwrap();
        assert!(gpu.command_device_address().is_err());
        let mut expected = [f32::NAN; 2];
        let mut last_metadata = None;
        for (i, (frame, metadata)) in exposures.into_iter().enumerate() {
            if i == 6 {
                assert!(matches!(
                    gpu.replace_properties(&[PropertyAssignment {
                        id: 1,
                        value: PropertyValue::Float(1.25),
                    }]),
                    Err(Error::SccCorrectionProperty(_))
                ));
                let assignments = [
                    PropertyAssignment {
                        id: 0,
                        value: PropertyValue::Float(0.25),
                    },
                    PropertyAssignment {
                        id: 1,
                        value: PropertyValue::Float(0.5),
                    },
                ];
                plan = plan.prepare_properties(&assignments).unwrap();
                gpu.replace_properties(&assignments).unwrap();
            }
            let previous = gpu.command_device_address().ok();
            gpu.upload_input(&frame).unwrap();
            let result = gpu.process(metadata);
            let reason = match plan.process(&mut expected, &mut workspace, (&frame, Some(metadata)))
            {
                Ok(()) => {
                    assert_eq!(result.unwrap().metadata(), Some(metadata));
                    assert_ne!(gpu.command_device_address().ok(), previous);
                    last_metadata = Some(metadata);
                    "complete".to_owned()
                }
                Err(error) => {
                    assert!(
                        matches!(result, Err(Error::SccCorrection(actual)) if actual == error),
                        "{sign} exposure {i}: {result:?} vs {error:?}"
                    );
                    assert_eq!(gpu.command_device_address().ok(), previous);
                    format!("{error:?}")
                }
            };
            assert_eq!(gpu.published_metadata(), last_metadata);
            let actual = assert_command(&mut gpu, expected);
            println!(
                "ORACLE {sign},{i},{reason},{:08x};{:08x},{:08x};{:08x}",
                expected[0].to_bits(),
                expected[1].to_bits(),
                actual[0].to_bits(),
                actual[1].to_bits()
            );
        }
        gpu.reset();
        assert_eq!(gpu.published_metadata(), last_metadata);
        assert_command(&mut gpu, expected);
        let metadata = sample(1, 1, Kind::Fringed);
        gpu.upload_input(&fringed).unwrap();
        gpu.process(metadata).unwrap();
        assert_command(&mut gpu, [0.25, -0.5]);
    }
}

#[test]
#[ignore = "requires a CUDA device and cuBLAS 13"]
fn rejects_full_plane_overflow_and_command_limits_before_adopting_an_exposure() {
    let prepared = SccCorrectionF32::prepare(configuration("correction")).unwrap();
    let mut gpu = CudaSccCorrection::new(0, prepared.plan()).unwrap();
    let prime = sample(1, 1, Kind::Unfringed);
    gpu.upload_input(&[2., f32::MAX, 2., 2., 2., 2.]).unwrap();
    gpu.process(prime).unwrap();
    let address = gpu.command_device_address().unwrap();
    let next = sample(2, 1, Kind::Fringed);

    // Column two, row one is outside the correction mask. The paired image
    // must still reject overflow at that detector coordinate.
    gpu.upload_input(&[2., -f32::MAX, 2., 2., 2., 2.]).unwrap();
    assert!(matches!(
        gpu.process(next),
        Err(Error::SccCorrection(SampleError::NonFiniteInput))
    ));
    gpu.upload_input(&[100., f32::MAX, 2., 2., 2., 2.]).unwrap();
    assert!(matches!(
        gpu.process(next),
        Err(Error::SccCorrection(SampleError::CommandOutOfBounds))
    ));
    assert_eq!(gpu.published_metadata(), Some(prime));
    assert_eq!(gpu.command_device_address().unwrap(), address);
    assert_command(&mut gpu, [0.25, -0.5]);

    gpu.upload_input(&[2.25, f32::MAX, 2., 2., 1.75, 3.])
        .unwrap();
    gpu.process(next).unwrap();
    assert_eq!(gpu.published_metadata(), Some(next));
    assert_command(&mut gpu, [0.25, -0.5]);
}
