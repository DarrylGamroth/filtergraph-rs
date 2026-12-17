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

#[test]
#[ignore = "requires a CUDA device"]
fn fused_residual_commits_history_independently_of_publication() {
    use filtergraph_algorithms::{
        PixelSelectionPlan, SccChoppedResidualError as Reject, SccChoppedResidualPlan,
        SccPixelResidualPlan,
    };
    use filtergraph_cuda::CudaSccChoppedResidual;
    const N: usize = 517;
    let chop = ChoppedImageDifferenceF32::prepare(ChoppedImageDifferenceF32Configuration {
        pixel_count: N,
        trigger_high_is_fringed: true,
        input_schema: "test/image-f32/1".into(),
        require_acquisition_identity: true,
    })
    .unwrap();
    for stride in [1, 2] {
        let selection = PixelSelectionPlan::new(
            (1, stride * N),
            (0..stride * N).map(|i| i % stride == 0).collect::<Vec<_>>(),
        )
        .unwrap();
        let mut reference = [0.5; N];
        reference[1] = -f32::MAX;
        let residual = SccPixelResidualPlan::new(reference, [true; N], 0.9).unwrap();
        let plan = SccChoppedResidualPlan::new(selection, *chop.plan(), residual).unwrap();
        let mut gpu = CudaSccChoppedResidual::new(0, &plan).unwrap();
        let mut cpu = plan.prepare();
        assert!(gpu.upload_input(&[1.]).is_err());
        assert!(gpu.process(None).is_err());
        let mut accepted = 0;
        for (seq, level) in [
            (1, 1.),
            (2, 4.),
            (2, 999.),
            (3, f32::NAN),
            (4, 1.),
            (5, 3.),
            (7, f32::MAX),
            (8, -f32::MAX),
            (9, 2.),
            (10, 4.),
            (11, 2.),
        ] {
            if seq == 11 {
                gpu.reset();
                cpu.reset();
            }
            let sample = optical(
                seq,
                1,
                if seq % 2 == 0 {
                    Kind::Fringed
                } else {
                    Kind::Unfringed
                },
            );
            let mut image = vec![level; stride * N];
            if seq == 5 {
                image[256 * stride] = f32::INFINITY;
            }
            let prior = (gpu.output_device_address().ok(), gpu.published_metadata());
            gpu.upload_input(&image).unwrap();
            let actual = gpu.process(Some(sample));
            match cpu.process(&image, sample) {
                Ok((values, mask, fraction)) => {
                    assert_eq!(actual.unwrap().metadata(), Some(sample));
                    let (mut x, mut v, mut f) = ([0.; N], [0; N], [0.]);
                    gpu.download_output(&mut x).unwrap();
                    gpu.download_validity(&mut v).unwrap();
                    gpu.download_fraction(&mut f).unwrap();
                    assert_eq!(
                        x.map(f32::to_bits),
                        values
                            .iter()
                            .map(|x| x.to_bits())
                            .collect::<Vec<_>>()
                            .as_slice()
                    );
                    assert_eq!(
                        v,
                        mask.iter()
                            .copied()
                            .map(u8::from)
                            .collect::<Vec<_>>()
                            .as_slice()
                    );
                    assert_eq!(f, [fraction]);
                    accepted += 1;
                }
                Err(failure) => {
                    match (failure, actual.unwrap_err()) {
                        (Reject::Admission(a), Error::ChoppedImageDifference(b)) => {
                            assert_eq!(a, b)
                        }
                        (Reject::Residual(a), Error::SccPixelResidual(b)) => assert_eq!(a, b),
                        pair => panic!("wrong rejection {pair:?}"),
                    }
                    assert_eq!(
                        (gpu.output_device_address().ok(), gpu.published_metadata()),
                        prior
                    );
                }
            }
        }
        assert!(accepted >= 3);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn captured_chop_rejects_without_advancing_the_controller() {
    use filtergraph_algorithms::{ExecutionStrategy, IntermediateStorage};
    for (strategy, storage) in [
        (ExecutionStrategy::Auto, IntermediateStorage::Direct),
        (
            ExecutionStrategy::Materialized,
            IntermediateStorage::Materialized,
        ),
    ] {
        // Both masks produce two samples. Only the second can elide the
        // index table, and neither is a physical identity.
        check_chop(strategy, storage, [true, false, true]);
        check_chop(strategy, storage, [true, true, false]);
    }
}

fn check_chop(
    strategy: filtergraph_algorithms::ExecutionStrategy,
    storage: filtergraph_algorithms::IntermediateStorage,
    mask: [bool; 3],
) {
    use filtergraph_algorithms::{
        LeakyIntegratorPlan, PixelSelectionPlan, SccChoppedResidualPlan,
        SccPixelResidualError as Reject, SccPixelResidualPlan,
    };
    use filtergraph_cuda::{
        CudaExecutionGroup,
        CudaGroupInput::{External, Link},
        CudaGroupNode, CudaGroupStage as Stage, CudaLeakyIntegrator, CudaSccChoppedResidual,
    };
    let chop = ChoppedImageDifferenceF32::prepare(ChoppedImageDifferenceF32Configuration {
        pixel_count: 2,
        trigger_high_is_fringed: true,
        input_schema: "test/image-f32/1".into(),
        require_acquisition_identity: true,
    })
    .unwrap();
    let plan = SccChoppedResidualPlan::new(
        PixelSelectionPlan::new((1, 3), mask).unwrap(),
        *chop.plan(),
        SccPixelResidualPlan::new([0.; 2], [true; 2], 1.).unwrap(),
    )
    .unwrap();
    let frame = |value| {
        if mask[1] {
            [value, 0., f32::NAN]
        } else {
            [value, f32::NAN, 0.]
        }
    };
    let controller = LeakyIntegratorPlan::new(2., 1.).unwrap();
    let mut group = CudaExecutionGroup::with_options(
        0,
        vec![
            CudaGroupNode {
                stage: Stage::Chopped(Box::new(CudaSccChoppedResidual::new(0, &plan).unwrap())),
                inputs: vec![External],
                outputs: vec![false],
            },
            CudaGroupNode {
                stage: Stage::Leaky(Box::new(
                    CudaLeakyIntegrator::new(0, &controller, 2, 0.).unwrap(),
                )),
                inputs: vec![Link { node: 0, port: 0 }],
                outputs: vec![true],
            },
        ],
        filtergraph_cuda::CudaGroupOptions {
            strategy,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(group.detector_storage(), Some(storage));
    // The invalid exposure poisons its own and the following pair. Their
    // raw optical history advances independently of the accepted integral.
    for (seq, value, expected) in [
        (1, 3., None),
        (2, 1., Some(2.)),
        (3, f32::NAN, None),
        (4, 1., None),
        (5, 4., Some(5.)),
    ] {
        let kind = if seq % 2 == 1 {
            Kind::Fringed
        } else {
            Kind::Unfringed
        };
        let sample = optical(seq, 1, kind);
        group.stage_chopped(&frame(value)).unwrap();
        let result = group.commit_chopped(Some(sample));
        if let Some(expected) = expected {
            result.unwrap();
            assert_eq!(group.output(1, 0), Some(&[2. * expected, 0.][..]));
            group.stage_chopped(&[99.; 3]).unwrap();
            assert!(matches!(
                group.commit_chopped(Some(sample)),
                Err(Error::ChoppedImageDifference(Disposition::SequenceInvalid))
            ));
        } else {
            let rejection = if seq == 1 {
                Reject::IncompletePair
            } else {
                Reject::InsufficientValidPixels
            };
            assert!(matches!(result,Err(Error::SccPixelResidual(r)) if r==rejection));
        }
        assert!(group.output(1, 0).is_none());
        assert!(group.commit_chopped(Some(sample)).is_err());
    }
    // A finite residual can still overflow the downstream integrator.
    // Keep the admitted pair and retry only the suffix in member order.
    group.stage_chopped(&frame(-f32::MAX)).unwrap();
    group
        .commit_chopped(Some(optical(6, 1, Kind::Unfringed)))
        .unwrap();
    assert!(group.uses_standalone());
    let mut residual = [0.; 2];
    group.download_detector(&mut residual).unwrap();
    assert_eq!(residual, [f32::MAX, 0.]);
    group.stage_chopped(&frame(-f32::MAX)).unwrap();
    assert!(
        !group
            .commit_chopped(Some(optical(7, 1, Kind::Fringed)))
            .unwrap()
    );
    group.download_detector(&mut residual).unwrap();
    assert_eq!(residual, [0.; 2]);
    group.reset();
    group.stage_chopped(&[1.; 3]).unwrap();
    assert!(matches!(
        group.commit_chopped(Some(optical(1, 1, Kind::Fringed))),
        Err(Error::SccPixelResidual(Reject::IncompletePair))
    ));
}
