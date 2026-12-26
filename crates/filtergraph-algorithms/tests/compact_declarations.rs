//! Shared fixtures for the compact graph boundary and packed fit lifecycle.
use filtergraph_algorithms::*;

#[test]
fn whitened_windows_keep_column_order_and_the_last_valid_calibration() {
    let mut p = PyramidWhiteningU16F32::prepare(PyramidWhiteningU16F32Configuration {
        image_size: (4, 4),
        pupil_size: (2, 2),
        pupil_origins: vec![[0, 0], [0, 2], [2, 0], [2, 2]],
        output_schema: "org.example.signal/1".into(),
        calibration_schema: "org.example.calibration/1".into(),
    })
    .unwrap();
    let raw = [1, 2, 0, 0, 3, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let mut out = [0.; 8];
    let mut fit = [0.; 25];
    fit[1] = 1.;
    fit[16..20].fill(1.);
    fit[24] = 2.;
    p.replace_parameter(2, AlgorithmInput::from(&fit[..]))
        .unwrap()
        .unwrap();
    for invalid in [false, true] {
        if invalid {
            fit[1] = f32::NAN;
            assert!(
                p.replace_parameter(2, AlgorithmInput::from(&fit[..]))
                    .unwrap()
                    .is_err()
            );
            assert!(
                p.replace_parameter(2, AlgorithmInput::from(&fit[..24]))
                    .unwrap()
                    .is_err()
            );
        }
        PyramidWhiteningU16F32::process(&mut p, &raw, &mut out).unwrap();
        assert_eq!(out, [2., 6., 2., 8., 2., 6., 2., 8.]);
    }
}

#[test]
fn fixed_sites_are_one_based_and_preserve_physical_order() {
    let make = |fixed_sites| {
        FixedZeroVdmToPdmF32::prepare(FixedZeroVdmToPdmF32Configuration {
            physical_count: 5,
            fixed_sites,
            input_schema: "org.example.active/1".into(),
            output_schema: "org.example.physical/1".into(),
        })
    };
    let mut p = make(vec![4, 2]).unwrap();
    let mut out = [f32::NAN; 5];
    FixedZeroVdmToPdmF32::process(&mut p, &[1., -2., 3.], &mut out).unwrap();
    assert_eq!(out, [1., 0., -2., 0., 3.]);
    for sites in [vec![1, 1], vec![0, 4], vec![6], vec![1, 2, 3, 4, 5]] {
        assert!(make(sites).is_err());
    }
}

#[test]
fn packed_shape_and_protected_basis_survive_parameter_rejection() {
    let make = |stencil_groups, protected_modes, initial_reconstructor| {
        CompactReconstructorF32::prepare(CompactReconstructorF32Configuration {
            channels: 2,
            side: 16,
            grid: 1,
            rank: 1,
            sparse: 64,
            modes: 2,
            outputs: 1,
            input_schema: "org.example.input/1".into(),
            output_schema: "org.example.output/1".into(),
            reconstructor_schema: "org.example.fit/1".into(),
            stencil_groups,
            protected_modes,
            initial_reconstructor,
        })
    };
    let mut p = make(1, 1, None).unwrap();
    let mut input = [0.; 512];
    input[0] = 3.;
    let mut out = [-1.];
    CompactReconstructorF32::process(&mut p, &input, &mut out).unwrap();
    assert_eq!(out, [0.]);
    let mut fit = vec![0.; 1219 + 512 + 2 + 2];
    fit[192] = 1.;
    fit[194] = 1.;
    fit[1733..].copy_from_slice(&[-1., 1.]);
    assert!(make(1, 1, Some(fit.clone())).is_ok());
    assert!(make(0, 1, None).is_err());
    assert!(make(1, 2, None).is_err());
    assert!(make(2, 1, Some(fit.clone())).is_err());
    assert!(make(0, 0, Some(fit.clone())).is_err());
    p.replace_parameter(2, AlgorithmInput::from(&fit[..]))
        .unwrap()
        .unwrap();
    fit[1734] = 0.;
    assert!(
        p.replace_parameter(2, AlgorithmInput::from(&fit[..]))
            .unwrap()
            .is_err()
    );
    assert!(
        p.replace_parameter(2, AlgorithmInput::from(&fit[..1733]))
            .unwrap()
            .is_err()
    );
    CompactReconstructorF32::process(&mut p, &input, &mut out).unwrap();
    assert_eq!(out, [3.]);
}
