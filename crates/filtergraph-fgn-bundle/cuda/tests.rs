use super::*;

#[test]
fn rejects_bad_configuration_without_opening_cuda() {
    assert!(
        Cuda::<PixelValidityF32>::prepare(PixelValidityF32Configuration {
            extent: 0,
            input_schema: "test.pixels/1".into(),
        })
        .is_err()
    );
}

#[test]
#[ignore = "requires CUDA"]
fn successive_integrator_updates_preserve_committed_state_and_reset() {
    let config = LeakyIntegratorF32Configuration {
        extent: 1,
        initial_state: 2.0,
        input_schema: "test.residual/1".into(),
        output_schema: "test.control/1".into(),
    };
    let mut cpu = LeakyIntegratorF32::prepare(config.clone()).unwrap();
    let mut gpu = Cuda::<LeakyIntegratorF32>::prepare(config).unwrap();
    assert_eq!(cpu.formats(), gpu.formats());
    for (i, gain) in [1.0, -0.5, 0.25, 0.5].into_iter().enumerate() {
        let properties = [
            PropertyAssignment {
                id: 0,
                value: PropertyValue::Float(gain),
            },
            PropertyAssignment {
                id: 1,
                value: PropertyValue::Float(0.5),
            },
            PropertyAssignment {
                id: 2,
                value: PropertyValue::Bool(true),
            },
        ];
        if i == 2 {
            gpu.reset();
            cpu.reset();
        }
        cpu.replace_properties(&properties).unwrap();
        gpu.replace_properties(&properties).unwrap();
        for sample in [1.0, -2.0] {
            let value = [sample];
            let input = [AlgorithmInput::F32(&value)];
            let mut expected = [0.0];
            let mut actual = [f32::NAN];
            cpu.process(&input, &mut [AlgorithmOutput::F32(Some(&mut expected))])
                .unwrap();
            gpu.process(&input, &mut [AlgorithmOutput::F32(Some(&mut actual))])
                .unwrap();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
#[ignore = "requires CUDA"]
fn replacing_selection_preserves_formats_and_rejects_a_changed_extent() {
    let mut gpu = Cuda::<PixelSelectionF32>::prepare(PixelSelectionF32Configuration {
        image_size: (1, 3),
        mask: vec![true, false, true],
        input_schema: "test.image/1".into(),
        output_schema: "test.selected/1".into(),
    })
    .unwrap();
    let inputs = [AlgorithmInput::F32(&[4.0, 5.0, 6.0])];
    for (mask, expected) in [
        ([false, true, true], [5.0, 6.0]),
        ([true, true, false], [4.0, 5.0]),
    ] {
        gpu.replace_parameters(&[(2, AlgorithmInput::Bool8(&mask))])
            .unwrap();
        assert!(
            gpu.replace_parameters(&[(2, AlgorithmInput::Bool8(&[true; 3]))])
                .is_err()
        );
        let mut actual = [f32::NAN; 2];
        gpu.process(&inputs, &mut [AlgorithmOutput::F32(Some(&mut actual))])
            .unwrap();
        assert_eq!(actual, expected);
    }
    let mut validity = Cuda::<PixelValidityF32>::prepare(PixelValidityF32Configuration {
        extent: 3,
        input_schema: "test.pixels/1".into(),
    })
    .unwrap();
    let mut flags = [false; 3];
    validity
        .process(
            &[AlgorithmInput::F32(&[1.0, f32::NAN, f32::INFINITY])],
            &mut [AlgorithmOutput::Bool8(Some(&mut flags))],
        )
        .unwrap();
    assert_eq!(flags, [true, false, false]);
}

#[test]
#[ignore = "requires CUDA"]
fn progressive_fgn_defers_rejects_and_recovers() {
    type Rows = Cuda<PyramidRowReconstructorF32>;
    let mut gpu = Rows::prepare(PyramidRowReconstructorF32Configuration {
        image_size: (2, 2),
        row_block_rows: 1,
        pupil_size: (1, 1),
        pupil_origins: vec![[0, 0], [0, 1], [1, 0], [1, 1]],
        pupil_mask: None,
        reconstructed_count: 1,
        initial_reconstructor: Some(vec![1.; 4]),
        reconstructed_schema: schemas::CONTROLLER_RESIDUAL_ERROR_V1.into(),
    })
    .unwrap();
    let mut pixels = [99.; 4];
    let mut mean = [99.];
    let mut result = [99.];
    let mut send = |frame, offset, block: &[f32]| {
        let sample = SampleMetadata::new(frame, offset).with_terminal(offset == 1);
        let outcome = gpu.process_with_metadata(
            &[AlgorithmInput::F32(block)],
            &[Some(sample)],
            &mut [
                AlgorithmOutput::F32(Some(&mut pixels)),
                AlgorithmOutput::F32(Some(&mut mean)),
                AlgorithmOutput::F32(Some(&mut result)),
            ],
        );
        (outcome, pixels, mean, result)
    };
    let (first, p, m, r) = send(1, 0, &[f32::NAN, 1.]);
    assert!(!first.unwrap().is_complete());
    assert_eq!((p, m, r), ([99.; 4], [99.], [99.]));
    let (rejected, p, m, r) = send(1, 1, &[1.; 2]);
    let Err(NativeProcessError::Process(failure)) = rejected else {
        panic!("expected numerical rejection")
    };
    assert!(Rows::SAMPLE_REJECTION.unwrap()(&failure));
    assert_eq!((p, m, r), ([99.; 4], [99.], [99.]));
    assert!(!send(2, 0, &[1.; 2]).0.unwrap().is_complete());
    let (ok, p, m, r) = send(2, 1, &[1.; 2]);
    assert!(ok.unwrap().metadata().unwrap().is_discontinuous());
    assert_eq!((p, m, r), ([0.; 4], [1.], [0.]));
    assert!(!send(3, 0, &[2.; 2]).0.unwrap().is_complete());
    let (ok, p, m, r) = send(3, 1, &[2.; 2]);
    assert!(ok.unwrap().is_complete());
    assert_eq!((p, m, r), ([2.; 4], [2.], [8.]));
}

#[test]
fn shape_rejection_is_limited_to_the_requested_sample() {
    type D = Cuda<VdmShapeOffsetF32>;
    let cpu = VdmShapeOffsetF32::SAMPLE_REJECTION.unwrap();
    let gpu = D::SAMPLE_REJECTION.unwrap();
    for (reason, reject) in [
        (VectorLinearCombinationError::NonFiniteInput, true),
        (VectorLinearCombinationError::NonFiniteOutput, false),
        (VectorLinearCombinationError::DimensionMismatch, false),
    ] {
        assert_eq!(cpu(&DeclarationProcessError::Algorithm(reason)), reject);
        assert_eq!(gpu(&Failure::from(Error::Vector(reason))), reject);
    }
}

#[test]
#[ignore = "requires CUDA"]
fn correction_nodes_rebind_complete_calibration_and_keep_rejected_output() {
    let mut guard =
        Cuda::<NeighbourRegularizationF32>::prepare(NeighbourRegularizationF32Configuration {
            widths: vec![1, 1],
            indices: vec![1, 0],
            increment_schema: "test.increment/1".into(),
            adopted_schema: "test.adopted/1".into(),
            calibration_schema: "test.prior/1".into(),
            initial_calibration: vec![1., 1., 2., 2.],
        })
        .unwrap();
    let mut mode = Cuda::<DifferentialPistonF32>::prepare(DifferentialPistonF32Configuration {
        actuators: 2,
        measurements: 1,
        modes: 1,
        increment_schema: "test.increment/1".into(),
        measurement_schema: "test.signal/1".into(),
        calibration_schema: "test.modes/1".into(),
        initial_calibration: vec![1., 0.5, -0.5, 1., -1.],
    })
    .unwrap();
    let input = [
        AlgorithmInput::F32(&[1., -1.]),
        AlgorithmInput::F32(&[1., -1.]),
    ];
    let mut y = [0.; 2];
    let mut out = [0.; 2];
    for gain in [1., 2.] {
        guard
            .replace_parameters(&[(3, AlgorithmInput::F32(&[1., 1., gain, gain]))])
            .unwrap();
        assert!(
            guard
                .replace_parameters(&[(3, AlgorithmInput::F32(&[0.; 4]))])
                .is_err()
        );
        guard
            .process(&input, &mut [AlgorithmOutput::F32(Some(&mut y))])
            .unwrap();
        assert_eq!(y, [gain - 3., 3. - gain]);
        mode.replace_parameters(&[(3, AlgorithmInput::F32(&[gain, 0.5, -0.5, 1., -1.]))])
            .unwrap();
        let sensors = [AlgorithmInput::F32(&y), AlgorithmInput::F32(&[3.])];
        mode.process(&sensors, &mut [AlgorithmOutput::F32(Some(&mut out))])
            .unwrap();
        assert_eq!(out, [3. * gain, -3. * gain]);
        let bad = [AlgorithmInput::F32(&y), AlgorithmInput::F32(&[f32::NAN])];
        assert!(
            mode.process(&bad, &mut [AlgorithmOutput::F32(Some(&mut out))])
                .is_err()
        );
        assert_eq!(out, [3. * gain, -3. * gain]);
    }
}
