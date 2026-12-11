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
