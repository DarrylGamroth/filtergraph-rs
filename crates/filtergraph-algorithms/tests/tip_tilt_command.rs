//! Portable normalized-pupil tip/tilt command contract.

use filtergraph_algorithms::{
    AlgorithmDeclaration, ConfigurationUpdate, DeclarationProcessError, ElementType,
    PdmCommandError, PortDirection, PortRole, PropertyPolicy, ScalarOrVector, TipTiltCommandF32,
    TipTiltCommandF32Configuration,
};
use serde_json::json;

#[test]
fn declaration_matches_julia_tip_tilt_command() {
    assert_eq!(TipTiltCommandF32::NAME, "tip-tilt-command-f32");
    assert_eq!(TipTiltCommandF32::PROPERTIES, PropertyPolicy::None);
    assert_eq!(
        TipTiltCommandF32::CONFIGURATION
            .iter()
            .map(|field| (field.name(), field.update(), field.required()))
            .collect::<Vec<_>>(),
        ["command_limits", "slew_limit", "initial_current"].map(|name| (
            name,
            ConfigurationUpdate::Construction,
            true
        )),
    );
    let configuration = serde_json::from_value(json!({
        "command_limits": [-1.0e-6, 1.0e-6],
        "slew_limit": null,
        "initial_current": null,
    }))
    .unwrap();
    let prepared = TipTiltCommandF32::prepare(configuration).unwrap();
    let directions = [
        ("requested", PortDirection::Input, None),
        ("demanded", PortDirection::Output, Some("requested")),
        (
            "constraint-feedback",
            PortDirection::Output,
            Some("requested"),
        ),
    ];
    assert_eq!(TipTiltCommandF32::PORTS.len(), directions.len());
    for ((port, format), (name, direction, source)) in TipTiltCommandF32::PORTS
        .iter()
        .zip(prepared.formats())
        .zip(directions)
    {
        assert_eq!(port.name(), name);
        assert_eq!(port.direction(), direction);
        assert_eq!(port.role(), PortRole::Data);
        assert_eq!(port.metadata_source(), source);
        assert!(port.required_sample_metadata().is_empty());
        assert!(port.optional_sample_metadata().is_empty());
        assert_eq!(format.shape(), [2]);
        assert_eq!(format.element_type(), ElementType::F32);
        assert_eq!(
            format.schema(),
            "pipewireao/tip-tilt-opd-coefficients-m-f32/1"
        );
    }
}

#[test]
fn construction_rejects_invalid_bounds_slew_and_initial_coefficients() {
    let valid_configuration = || {
        json!({
            "command_limits": [-1.0e-6, 1.0e-6],
            "slew_limit": null,
            "initial_current": null,
        })
    };
    for (field, value) in [
        ("command_limits", json!([[-1.0e-6], 1.0e-6])),
        ("command_limits", json!([[1.0e-6, -1.0e-6], [0.0, 0.0]])),
        ("slew_limit", json!([1.0e-6])),
        ("slew_limit", json!([0.0, -1.0e-6])),
        ("initial_current", json!([0.0])),
        ("initial_current", json!([0.0, 2.0e-6])),
        ("command_limits", json!([0.5e-6, 1.0e-6])),
    ] {
        let mut configuration = valid_configuration();
        configuration[field] = value;
        let configuration = serde_json::from_value(configuration).unwrap();
        assert!(
            TipTiltCommandF32::prepare(configuration).is_err(),
            "{field}"
        );
    }
    for field in ["command_limits", "slew_limit", "initial_current"] {
        let mut configuration = valid_configuration();
        configuration.as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<TipTiltCommandF32Configuration>(configuration).is_err());
    }
    let mut configuration = valid_configuration();
    configuration["quantization_step"] = json!(1.0e-6);
    assert!(serde_json::from_value::<TipTiltCommandF32Configuration>(configuration).is_err());
}

#[test]
fn julia_tip_tilt_trajectory_matches_in_metres() {
    let configuration = TipTiltCommandF32Configuration {
        command_limits: (
            ScalarOrVector::Scalar(-1.0e-6),
            ScalarOrVector::Scalar(1.0e-6),
        ),
        slew_limit: Some(ScalarOrVector::Scalar(0.5e-6)),
        initial_current: Some(vec![0.0, 0.0]),
    };
    let mut prepared = TipTiltCommandF32::prepare(configuration).unwrap();
    let requested = [2.0e-6, -0.75e-6];
    let mut demanded = [0.0; 2];
    let mut feedback = [0.0; 2];
    for expected in [[0.5e-6, -0.5e-6], [1.0e-6, -0.75e-6]] {
        TipTiltCommandF32::process(&mut prepared, &requested, &mut demanded, &mut feedback)
            .unwrap();
        assert_eq!(demanded, expected);
        assert_eq!(
            feedback,
            [requested[0] - expected[0], requested[1] - expected[1]]
        );
    }
    let previous = (demanded, feedback);
    assert_eq!(
        TipTiltCommandF32::process(
            &mut prepared,
            &[-1e-6, f32::NAN],
            &mut demanded,
            &mut feedback
        ),
        Err(DeclarationProcessError::Algorithm(
            PdmCommandError::NonFiniteInput
        ))
    );
    assert_eq!((demanded, feedback), previous);
    TipTiltCommandF32::process(&mut prepared, &[0.0; 2], &mut demanded, &mut feedback).unwrap();
    assert_eq!(demanded, [1e-6 - 0.5e-6, requested[1] + 0.5e-6]);
    prepared.reset();
    TipTiltCommandF32::process(&mut prepared, &[0.0; 2], &mut demanded, &mut feedback).unwrap();
    assert_eq!((demanded, feedback), ([0.0; 2], [0.0; 2]));
}

#[test]
fn feedback_overflow_preserves_outputs_and_slew_history() {
    let configuration = TipTiltCommandF32Configuration {
        command_limits: (
            ScalarOrVector::Scalar(-f32::MAX),
            ScalarOrVector::Scalar(f32::MAX),
        ),
        slew_limit: Some(ScalarOrVector::Vector(vec![1.0, 0.0])),
        initial_current: Some(vec![0.0, -f32::MAX]),
    };
    let mut prepared = TipTiltCommandF32::prepare(configuration).unwrap();
    let mut demanded = [7.0; 2];
    let mut feedback = [-17.0; 2];
    assert_eq!(
        TipTiltCommandF32::process(
            &mut prepared,
            &[3.0, f32::MAX],
            &mut demanded,
            &mut feedback,
        ),
        Err(DeclarationProcessError::Algorithm(
            PdmCommandError::NonFiniteOutput
        )),
    );
    assert_eq!(demanded, [7.0; 2]);
    assert_eq!(feedback, [-17.0; 2]);
    TipTiltCommandF32::process(
        &mut prepared,
        &[3.0, -f32::MAX],
        &mut demanded,
        &mut feedback,
    )
    .unwrap();
    assert_eq!(demanded, [1.0, -f32::MAX]);
    assert_eq!(feedback, [2.0, 0.0]);
}
