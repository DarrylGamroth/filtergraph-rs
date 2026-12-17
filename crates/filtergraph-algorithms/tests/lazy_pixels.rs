//! Parity against the corresponding materialized algorithm chains.
use filtergraph_algorithms::{
    AlgorithmPlan, ChoppedImageDifferenceF32, ChoppedImageDifferenceF32Configuration,
    ChoppedImageKind as Kind, PixelCalibrationPlan, PixelSelectionPlan, SampleMetadata,
    SccChoppedResidualError, SccChoppedResidualPlan, SccPixelResidualPlan, ShackHartmannImagePlan,
    ShackHartmannOutput,
};

#[test]
fn window_calibration_preserves_flux_validity_and_hidden_pixels() {
    let regions = ShackHartmannImagePlan::from_detector_regions(
        (4, 6),
        (2, 2),
        &[(0, 0), (0, 4), (2, 0), (2, 4)],
        1.,
        1.,
        8.,
        None,
        Some(vec![true, false, true, true]),
    )
    .unwrap();
    let mut flat = [0.75; 24];
    flat[2] = f32::MAX; // outside the windows
    flat[23] = f32::MAX; // inside the final window
    for cal in [
        PixelCalibrationPlan::new([1.; 24], [0.; 24]).unwrap(),
        PixelCalibrationPlan::new(flat, core::array::from_fn::<_, 24, _>(|i| i as f32)).unwrap(),
    ] {
        for raw in [
            [0u16; 24],
            [2; 24],
            [u16::MAX; 24],
            core::array::from_fn(|i| (i * 3) as u16),
        ] {
            let mut image = [0.; 24];
            cal.process(&mut image, &mut cal.workspace(), &raw).unwrap();
            let (mut slopes, mut flux, mut valid) = ([0.; 8], [0.; 4], [false; 4]);
            regions
                .process(
                    ShackHartmannOutput::new(&mut slopes, &mut flux, &mut valid).unwrap(),
                    &mut regions.workspace(),
                    &image,
                )
                .unwrap();
            let (mut x, mut y, mut v) = ([0.; 8], [0.; 4], [false; 4]);
            regions
                .process_calibrated(
                    ShackHartmannOutput::new(&mut x, &mut y, &mut v).unwrap(),
                    &cal,
                    &raw,
                )
                .unwrap();
            assert_eq!(x.map(f32::to_bits), slopes.map(f32::to_bits));
            assert_eq!(y.map(f32::to_bits), flux.map(f32::to_bits));
            assert_eq!(v, valid);
        }
    }
}

#[test]
fn rolling_residual_matches_separate_chop_and_reference_through_rejection() {
    let selection =
        PixelSelectionPlan::new((2, 3), [true, false, true, true, false, true]).unwrap();
    let mut chop = ChoppedImageDifferenceF32::prepare(ChoppedImageDifferenceF32Configuration {
        pixel_count: 4,
        trigger_high_is_fringed: true,
        input_schema: "test/image-f32/1".into(),
        require_acquisition_identity: false,
    })
    .unwrap();
    let residual = SccPixelResidualPlan::new([1., 2., 3., -f32::MAX], [true; 4], 0.75).unwrap();
    assert!(
        SccChoppedResidualPlan::new(
            selection.clone(),
            *chop.plan(),
            SccPixelResidualPlan::new([0.; 4], [true, false, true, true], 0.5).unwrap()
        )
        .is_none()
    );
    let plan =
        SccChoppedResidualPlan::new(selection.clone(), *chop.plan(), residual.clone()).unwrap();
    let mut fused = plan.clone().prepare();
    let mut packed =
        plan.prepare_with_strategy(filtergraph_algorithms::ExecutionStrategy::Materialized);
    for (i, level) in [1., 4., f32::NAN, 1., 2., f32::MAX, -f32::MAX, 3., 5.]
        .into_iter()
        .enumerate()
    {
        let kind = if i % 2 == 0 {
            Kind::Fringed
        } else {
            Kind::Unfringed
        };
        let sample = SampleMetadata::new(i as u64 + 1, 0).with_chopped_image_kind(Some(kind));
        let image = [
            level,
            f32::NAN,
            if i == 1 { f32::INFINITY } else { level },
            level,
            0.,
            level,
        ];
        let mut selected = [0.; 4];
        selection
            .process(&mut selected, &mut selection.workspace(), &image)
            .unwrap();
        let (mut diff, mut valid, mut pair) = ([0.; 4], [false; 4], [0]);
        ChoppedImageDifferenceF32::process_with_metadata(
            &mut chop,
            &[Some(sample), None],
            &selected,
            &selected.map(f32::is_finite),
            &mut diff,
            &mut valid,
            &mut pair,
        )
        .unwrap();
        let (mut expected, mut mask, mut fraction) = ([0.; 4], [false; 4], 0.);
        let status = residual.process(
            (&mut expected, &mut mask, &mut fraction),
            &mut residual.workspace(),
            (&diff, &valid, pair[0]),
        );
        let result = fused.process(&image, sample);
        assert_eq!(result, packed.process(&image, sample));
        match status {
            Err(e) => assert_eq!(result.unwrap_err(), SccChoppedResidualError::Residual(e)),
            Ok(()) => assert_eq!(
                result.unwrap(),
                (expected.as_slice(), mask.as_slice(), fraction)
            ),
        }
    }
}
