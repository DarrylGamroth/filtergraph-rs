use filtergraph_algorithms::*;
use std::num::NonZeroU64;

fn matrix(values: [f32; 4]) -> DenseVectorReconstructorPlan {
    DenseVectorReconstructorF32::prepare(DenseVectorReconstructorF32Configuration {
        input_count: 2,
        output_count: 2,
        initial_reconstructor: Some(values.into()),
        input_schema: schemas::CONTROLLER_RESIDUAL_ERROR_V1.into(),
        output_schema: schemas::CONTROLLER_COMMAND_V1.into(),
        reconstructor_schema: schemas::SCC_RECONSTRUCTOR_V1.into(),
        coefficient_storage: "fp32".into(),
    })
    .unwrap()
    .into_parts()
    .0
}

/// One modal coordinate per camera, with independent saturation feedback.
pub fn fixture(check: impl FnOnce(DualControlPlan<'_>)) {
    let eye = [1., 0., 0., 1.];
    let identity = matrix(eye);
    let scc_modes = matrix([1., 0., 0., 0.]);
    let low_modes = matrix([0., 0., 0., 1.]);
    let chop = ChoppedImageDifferenceF32::prepare(ChoppedImageDifferenceF32Configuration {
        pixel_count: 2,
        trigger_high_is_fringed: true,
        input_schema: "test/image-f32/1".into(),
        require_acquisition_identity: true,
    })
    .unwrap();
    let selection = PixelSelectionPlan::new((1, 2), [true; 2]).unwrap();
    let residual = SccPixelResidualPlan::new([0.; 2], [true; 2], 1.).unwrap();
    let scc = SccChoppedResidualPlan::new(selection.clone(), *chop.plan(), residual).unwrap();
    let centroid = CenterOfGravityPlan::new([0.; 2], [0., 1.], [0.; 2], None, 0.).unwrap();
    let controller = ClosedLoopCorrectionPlan::new(1., 1., 1., 2).unwrap();
    let reference = VectorOffsetPlan::new(2).unwrap();
    let shape = VdmShapeOffsetPlan::neutral(2, 2, 2).unwrap();
    let completion = VdmToPdmPlan::from_vdm_to_pdm_projections(
        2,
        2,
        eye.into(),
        [VdmToPdmProjection::new(2, eye.into()).unwrap()].into(),
    )
    .unwrap();
    let command = PdmCommandF32Configuration {
        actuator_count: 2,
        command_limits: (ScalarOrVector::Scalar(-0.5), ScalarOrVector::Scalar(0.5)),
        slew_limit: None,
        initial_current: None,
        quantization_origin: None,
        quantization_step: None,
        dither_seed: None,
        demanded_schema: schemas::DEMANDED_PDM_COMMAND_V1.into(),
    };
    check(DualControlPlan {
        scc: &scc,
        low_order_pixels: &selection,
        centroid: &centroid,
        cameras: [&scc_modes, &low_modes].map(|projection| CameraControl {
            reconstruction: &identity,
            reference: &reference,
            controller: &controller,
            projection,
        }),
        shape: &shape,
        completion: &completion,
        command,
        feedback: &identity,
        selectors: [&scc_modes, &low_modes],
    });
}

pub fn frame(domain: u8, seq: u64, pixels: &[f32]) -> CameraFrame<'_> {
    let kind = if seq % 2 == 1 {
        ChoppedImageKind::Fringed
    } else {
        ChoppedImageKind::Unfringed
    };
    let metadata = SampleMetadata::new(seq, 0)
        .with_acquisition_identity(Some(
            SampleAcquisitionIdentity::new([domain; 16], 1, seq).unwrap(),
        ))
        .with_exposure_duration_nanoseconds(NonZeroU64::new(100))
        .with_chopped_image_kind((domain == 1).then_some(kind))
        .with_terminal(true);
    CameraFrame { pixels, metadata }
}

pub fn exercise<S: DualStages>(stages: S)
where
    S::Error: std::fmt::Debug,
{
    let mut c = DualController::new(stages, [3; 16]).unwrap();
    let first = frame(1, 1, &[2., 0.]);
    let low = frame(2, 1, &[3., 1.]);
    assert!(matches!(
        c.process(Some(first), Some(frame(2, 1, &[]))),
        Err(DualControlError::ImageExtent)
    ));
    let cmd = c.process(Some(first), Some(low)).unwrap().unwrap();
    assert_eq!(cmd.updated, [false, true]);
    assert_eq!(cmd.demanded, [0., 0.25]);
    assert_eq!(cmd.contributors, [None, Some(low.metadata)]);
    assert_eq!(cmd.metadata.sequence(), 1);
    assert!(c.process(Some(first), Some(low)).unwrap().is_none());
    assert!(
        c.process(None, Some(frame(4, 2, &[0., 1.])))
            .unwrap()
            .is_none()
    );
    let mut corrupt = frame(2, 2, &[0., 1.]);
    corrupt.metadata = corrupt.metadata.with_corrupted(true);
    assert!(c.process(None, Some(corrupt)).unwrap().is_none());

    // The first SCC correction clips. Its next residual is zero, so removing
    // the excess once leaves 0.5, then a residual of -0.25 must produce 0.25.
    let cmd = c
        .process(Some(frame(1, 2, &[1., 0.])), None)
        .unwrap()
        .unwrap();
    assert_eq!(cmd.demanded, [0.5, 0.25]);
    assert_eq!(cmd.updated, [true, false]);
    assert_eq!(cmd.contributors[1], Some(low.metadata));
    let cmd = c
        .process(Some(frame(1, 3, &[1., 0.])), Some(frame(2, 2, &[0., 0.])))
        .unwrap()
        .unwrap();
    assert_eq!(cmd.updated, [true, true]);
    assert_eq!(cmd.demanded, [0.5, 0.25]);
    assert_eq!(cmd.metadata.sequence(), 3);
    let cmd = c
        .process(Some(frame(1, 4, &[1.25, 0.])), None)
        .unwrap()
        .unwrap();
    assert_eq!(cmd.demanded, [0.25, 0.25]);

    // A sequence gap primes SCC again. A simultaneous low-order update
    // must still see the previously committed SCC correction.
    let cmd = c
        .process(Some(frame(1, 7, &[1., 0.])), Some(frame(2, 3, &[3., 1.])))
        .unwrap()
        .unwrap();
    assert_eq!(cmd.updated, [false, true]);
    assert_eq!(cmd.demanded, [0.25, 0.5]);
    assert!(matches!(
        c.process(Some(frame(1, 8, &[f32::NAN, 0.])), Some(low)),
        Err(DualControlError::Stage(_))
    ));
    assert!(matches!(
        c.process(None, Some(low)),
        Err(DualControlError::RequiresReset)
    ));
    c.reset().unwrap();
    assert!(c.process(Some(first), None).unwrap().is_none());
    let cmd = c.process(None, Some(low)).unwrap().unwrap();
    assert_eq!(cmd.demanded, [0., 0.25]);
    assert_eq!(cmd.metadata.acquisition_identity().unwrap().generation(), 2);
    assert_eq!(cmd.metadata.sequence(), 1);
}
