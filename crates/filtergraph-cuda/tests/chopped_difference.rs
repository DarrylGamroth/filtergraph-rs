#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    ChoppedDetectorDifferenceF32, ChoppedDetectorDifferenceF32Configuration,
    ChoppedImageDifferenceError as Disposition, ChoppedImageDifferenceF32,
    ChoppedImageDifferenceF32Configuration, ChoppedImageKind as Kind, SampleAcquisitionIdentity,
    SampleMetadata, SampleTriggerState,
};
use filtergraph_cuda::{CudaChoppedImageDifference, Error};
use std::num::NonZeroU64;

fn optical(seq: u64, generation: u64, kind: Kind) -> SampleMetadata {
    SampleMetadata::new(seq + 100, 0)
        .with_acquisition_identity(Some(
            SampleAcquisitionIdentity::new([7; 16], generation, seq).unwrap(),
        ))
        .with_exposure_duration_nanoseconds(NonZeroU64::new(100))
        .with_chopped_image_kind(Some(kind))
        .with_trigger_state(Some(SampleTriggerState::High))
}

#[test]
#[ignore = "requires a CUDA device"]
fn labeled_images_preserve_the_configured_trigger_sign_and_pixel_validity() {
    const N: usize = 517;
    let mut cpu = ChoppedImageDifferenceF32::prepare(ChoppedImageDifferenceF32Configuration {
        pixel_count: N,
        trigger_high_is_fringed: false,
        input_schema: "test/image-f32/1".into(),
        require_acquisition_identity: false,
    })
    .unwrap();
    let mut gpu = CudaChoppedImageDifference::new(0, cpu.plan()).unwrap();
    assert!(gpu.input_validity_device_address().is_some());
    let mut unfringed = [4.; N];
    unfringed[0] = -0.0;
    unfringed[31] = -f32::MAX;
    unfringed[255] = f32::INFINITY;
    let mut fringed = [6.; N];
    fringed[0] = 0.0;
    fringed[31] = f32::MAX;
    let mut valid = [true; N];
    valid[511] = false;
    let full = [true; N];
    let mut expected = [0.; N];
    let mut expected_mask = [false; N];
    let mut expected_status = [0];
    let mut actual = expected;
    let mut actual_mask = [0; N];
    let mut actual_status = [0];
    let trigger_high = SampleMetadata::new(1, 0).with_trigger_state(Some(SampleTriggerState::High));
    let trigger_low = SampleMetadata::new(2, 0).with_trigger_state(Some(SampleTriggerState::Low));
    let events = [
        (unfringed, full, Some(trigger_high), Some(0)),
        (fringed, valid, Some(trigger_low), Some(1)),
        (unfringed, full, Some(optical(3, 1, Kind::Mixed)), None),
        (
            unfringed,
            full,
            Some(optical(4, 1, Kind::Unfringed)),
            Some(1),
        ),
        (
            unfringed,
            full,
            Some(optical(5, 1, Kind::Unfringed)),
            Some(0),
        ),
        (fringed, valid, None, None),
        (fringed, valid, Some(optical(6, 1, Kind::Fringed)), Some(1)),
    ];
    for (image, input_validity, sample, pair) in events {
        let published = gpu.output_device_address().ok();
        gpu.upload_inputs(&image, &input_validity).unwrap();
        let expected_result = ChoppedImageDifferenceF32::process_with_metadata(
            &mut cpu,
            &[sample, None],
            &image,
            &input_validity,
            &mut expected,
            &mut expected_mask,
            &mut expected_status,
        );
        let result = gpu.process(sample);
        if let Some(pair) = pair {
            assert!(expected_result.unwrap().is_complete());
            assert_eq!(result.unwrap().metadata(), sample);
            assert_eq!(gpu.published_metadata(), sample);
            assert_ne!(gpu.output_device_address().ok(), published);
            gpu.download_output(&mut actual).unwrap();
            gpu.download_validity(&mut actual_mask).unwrap();
            gpu.download_pair_status(&mut actual_status).unwrap();
            assert!(gpu.output_validity_device_address().unwrap().is_some());
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
            assert_eq!(actual_mask, expected_mask.map(u8::from));
            assert_eq!(actual_status, expected_status);
            assert_eq!(actual_status, [pair]);
        } else {
            assert!(expected_result.is_err());
            let expected_error = if sample.is_none() {
                Disposition::MetadataMissing
            } else {
                Disposition::TriggerMissing
            };
            assert!(matches!(result, Err(Error::ChoppedImageDifference(e)) if e == expected_error));
            assert_eq!(gpu.output_device_address().ok(), published);
        }
    }
    gpu.reset();
    gpu.process(Some(trigger_high)).unwrap();
    gpu.download_pair_status(&mut actual_status).unwrap();
    assert_eq!(actual_status, [0]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn detector_pairs_physical_exposures_and_derives_coherent_output_metadata() {
    const N: usize = 7 * 37;
    let mut cpu =
        ChoppedDetectorDifferenceF32::prepare(ChoppedDetectorDifferenceF32Configuration {
            image_size: (7, 37),
            input_schema: "test/detector-f32/1".into(),
        })
        .unwrap();
    let mut gpu = CudaChoppedImageDifference::detector(0, cpu.plan()).unwrap();
    assert!(gpu.input_validity_device_address().is_none());
    let mut u = [10.; N];
    let mut f = [11.; N];
    u[0] = f32::NAN;
    f[N - 1] = f32::INFINITY;
    let events = [
        (u, optical(1, 2, Kind::Unfringed), Ok(0)),
        (f, optical(2, 2, Kind::Fringed), Ok(1)),
        (
            u,
            optical(2, 2, Kind::Unfringed),
            Err(Disposition::SequenceInvalid),
        ),
        (
            u,
            optical(3, 2, Kind::Unfringed).with_exposure_duration_nanoseconds(NonZeroU64::new(99)),
            Err(Disposition::ExposureMismatch),
        ),
        (
            u,
            optical(3, 2, Kind::Unfringed).with_chopped_image_kind(None),
            Err(Disposition::TriggerMissing),
        ),
        (
            u,
            optical(3, 2, Kind::Unfringed).with_acquisition_identity(None),
            Err(Disposition::MetadataMissing),
        ),
        (u, optical(3, 2, Kind::Unfringed), Ok(1)),
        (f, optical(5, 2, Kind::Fringed), Ok(0)),
        (
            u,
            optical(6, 2, Kind::Unfringed).with_discontinuity(true),
            Ok(0),
        ),
        (f, optical(7, 2, Kind::Mixed), Ok(0)),
        (u, optical(8, 2, Kind::Unfringed), Ok(0)),
        (f, optical(9, 2, Kind::Fringed).with_corrupted(true), Ok(0)),
        (u, optical(10, 2, Kind::Unfringed), Ok(0)),
        (
            f,
            optical(11, 1, Kind::Fringed),
            Err(Disposition::SequenceInvalid),
        ),
        (f, optical(1, 3, Kind::Fringed), Ok(0)),
        (u, optical(2, 3, Kind::Unfringed), Ok(1)),
    ];
    let mut actual = [0.; N];
    let mut expected = [0.; N];
    let mut actual_status = [0];
    let mut expected_status = [0];
    for (image, sample, pair) in events {
        let published = gpu.output_device_address().ok();
        let metadata = gpu.published_metadata();
        gpu.upload_input(&image).unwrap();
        let expected_result = ChoppedDetectorDifferenceF32::process_with_metadata(
            &mut cpu,
            &[Some(sample)],
            &image,
            &mut expected,
            &mut expected_status,
        );
        let result = gpu.process(Some(sample));
        match pair {
            Ok(pair) => {
                assert_eq!(
                    expected_result.unwrap().metadata(),
                    result.unwrap().metadata()
                );
                assert_ne!(gpu.output_device_address().ok(), published);
                assert_eq!(gpu.published_metadata().unwrap().trigger_state(), None);
                assert_eq!(gpu.published_metadata().unwrap().chopped_image_kind(), None);
                assert!(gpu.output_validity_device_address().unwrap().is_none());
                gpu.download_output(&mut actual).unwrap();
                gpu.download_pair_status(&mut actual_status).unwrap();
                assert_eq!(actual_status, expected_status);
                assert_eq!(actual_status, [pair]);
                assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
            }
            Err(expected_error) => {
                assert!(expected_result.is_err());
                assert!(
                    matches!(result, Err(Error::ChoppedImageDifference(e)) if e == expected_error)
                );
                assert_eq!(gpu.output_device_address().ok(), published);
                assert_eq!(gpu.published_metadata(), metadata);
            }
        }
    }
    gpu.recover();
    assert!(matches!(
        gpu.process(Some(optical(2, 3, Kind::Fringed))),
        Err(Error::ChoppedImageDifference(Disposition::SequenceInvalid))
    ));
    gpu.process(Some(optical(3, 3, Kind::Fringed))).unwrap();
    gpu.download_pair_status(&mut actual_status).unwrap();
    assert_eq!(actual_status, [0]);
    gpu.reset();
    gpu.process(Some(optical(1, 1, Kind::Fringed))).unwrap();
    gpu.download_pair_status(&mut actual_status).unwrap();
    assert_eq!(actual_status, [0]);
}
