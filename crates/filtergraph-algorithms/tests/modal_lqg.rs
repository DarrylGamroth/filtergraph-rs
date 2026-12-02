//! Modal LQG equations, frame atomicity, and the declaration's coefficient layout.

use filtergraph_algorithms::{
    AlgorithmDeclaration, AlgorithmInput, AlgorithmPlan, ArrayLayout, ConfigurationUpdate,
    DeclarationParameterError, ElementType, ModalLqgError, ModalLqgF32, ModalLqgF32Configuration,
    ModalLqgInput, ModalLqgPlan, ModalLqgPlanError, PortRole, ProcessError,
};

const COEFFICIENTS: [f32; 22] = [
    0.5, 0.25, 0.25, -0.5, -0.25, 0.5, 0.5, 0.25, 0.5, -0.25, -0.25, 0.5, 0.5, 0.25, 0.25, -0.5,
    -1.0, 0.5, 0.5, 1.0, 0.5, -0.5,
];

fn measurement<'a>(residual: &'a [f32], applied_command: &'a [f32]) -> ModalLqgInput<'a> {
    ModalLqgInput {
        residual,
        applied_command,
        measurement_valid: true,
    }
}

#[test]
fn updates_use_exposure_command_and_predict_without_the_measurement() {
    let plan = ModalLqgPlan::new(COEFFICIENTS, 2).unwrap();
    let mut workspace = plan.workspace();
    let mut command = [0.0; 2];

    plan.process(
        &mut command,
        &mut workspace,
        measurement(&[2.0, -3.0], &[1.0, 2.0]),
    )
    .unwrap();
    assert_eq!(workspace.state(), &[0.75, -0.5, 0.375, 1.0]);
    assert_eq!(command, [-0.5625, 0.75]);

    plan.process(
        &mut command,
        &mut workspace,
        measurement(&[1.0, 2.0], &[-2.0, -1.0]),
    )
    .unwrap();
    assert_eq!(
        workspace.state(),
        &[1.3515625, -0.2890625, 0.44140625, -0.671875]
    );
    assert_eq!(command, [-1.130859375, -0.81640625]);

    let missing = ModalLqgInput {
        measurement_valid: false,
        ..measurement(&[f32::NAN; 2], &[f32::INFINITY; 2])
    };
    plan.process(&mut command, &mut workspace, missing).unwrap();
    assert_eq!(
        workspace.state(),
        &[0.7861328125, 0.263671875, -0.1171875, -0.3125]
    );
    assert_eq!(command, [-0.8447265625, -0.1806640625]);

    workspace.reset();
    plan.process(&mut command, &mut workspace, missing).unwrap();
    assert_eq!(workspace.state(), &[0.0; 4]);
    assert_eq!(command, [0.0; 2]);
}

#[test]
fn failures_in_the_last_mode_leave_every_output_and_state_unchanged() {
    let plan = ModalLqgPlan::new(COEFFICIENTS, 2).unwrap();
    let mut workspace = plan.workspace();
    let mut command = [0.0; 2];
    plan.process(
        &mut command,
        &mut workspace,
        measurement(&[2.0, -3.0], &[1.0, 2.0]),
    )
    .unwrap();
    let previous_state = workspace.state().to_vec();
    let previous_command = command;

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for input in [
            measurement(&[9.0, bad], &[0.0; 2]),
            measurement(&[9.0, 7.0], &[0.0, bad]),
        ] {
            assert_eq!(
                plan.process(&mut command, &mut workspace, input),
                Err(ModalLqgError::NonFiniteInput)
            );
            assert_eq!(workspace.state(), previous_state);
            assert_eq!(command, previous_command);
        }
    }

    // Overflow in turn: the prior, the innovation, the posterior, and only
    // the command. This also exercises rejection when prediction is the only step.
    for (index, predict_only) in [(3, true), (21, false), (15, false), (19, false)] {
        let mut coefficients = COEFFICIENTS;
        coefficients[index] = f32::MAX;
        let overflow = ModalLqgPlan::new(coefficients, 2).unwrap();
        let mut candidate = workspace.clone();
        let input = ModalLqgInput {
            measurement_valid: !predict_only,
            ..measurement(&[9.0, -20.0], &[0.25, 2.0])
        };
        if predict_only {
            // Grow the prior normally so that MAX times this state overflows.
            plan.process(
                &mut command,
                &mut candidate,
                measurement(&[2.0, -20.0], &[1.0, 0.0]),
            )
            .unwrap();
        }
        let before = candidate.state().to_vec();
        command = previous_command;
        assert_eq!(
            overflow.process(&mut command, &mut candidate, input),
            Err(ModalLqgError::NonFiniteOutput),
            "coefficient index {index}"
        );
        assert_eq!(candidate.state(), before);
        assert_eq!(command, previous_command);
    }

    plan.process(
        &mut command,
        &mut workspace,
        measurement(&[1.0, 2.0], &[-2.0, -1.0]),
    )
    .unwrap();
    assert_eq!(command, [-1.130859375, -0.81640625]);
}

#[test]
fn configuration_and_process_reject_incorrect_extents() {
    for (n, expected) in [
        (0, ModalLqgPlanError::EmptyExtent),
        (1, ModalLqgPlanError::CoefficientExtent),
        (usize::MAX, ModalLqgPlanError::ExtentOverflow),
        (
            u32::MAX as usize / 44 + 1,
            ModalLqgPlanError::ExtentOverflow,
        ),
    ] {
        assert_eq!(ModalLqgPlan::new([], n).unwrap_err(), expected);
    }
    assert_eq!(
        ModalLqgPlan::new([f32::NAN; 11], 1).unwrap_err(),
        ModalLqgPlanError::NonFiniteCoefficient
    );
    let plan = ModalLqgPlan::new(COEFFICIENTS, 2).unwrap();
    let mut workspace = plan.workspace();
    let mut command = [71.0; 2];
    for input in [
        measurement(&[0.0], &[0.0; 2]),
        measurement(&[0.0; 2], &[0.0]),
    ] {
        assert_eq!(
            plan.process(&mut command, &mut workspace, input),
            Err(ModalLqgError::Process(ProcessError::InputExtent {
                expected: 2,
                actual: 1,
            }))
        );
    }
    let input = measurement(&[0.0; 2], &[0.0; 2]);
    assert_eq!(
        plan.process(&mut command[..1], &mut workspace, input),
        Err(ModalLqgError::Process(ProcessError::OutputExtent {
            expected: 2,
            actual: 1,
        }))
    );
    let mut incompatible = ModalLqgPlan::new([0.0; 11], 1).unwrap().workspace();
    assert_eq!(
        plan.process(&mut command, &mut incompatible, input),
        Err(ModalLqgError::WorkspaceExtent)
    );
    assert_eq!(command, [71.0; 2]);
    assert_eq!(workspace.state(), &[0.0; 4]);
}

#[test]
fn omitted_initial_coefficients_prepare_the_same_zero_controller_as_null() {
    let field = &ModalLqgF32::CONFIGURATION[1];
    assert!(!field.required());
    assert_eq!(
        field.default_value(),
        Some(filtergraph_algorithms::ConfigurationValue::None)
    );
    for json in [
        r#"{"mode_count":2}"#,
        r#"{"mode_count":2,"initial_coefficients":null}"#,
    ] {
        let config: ModalLqgF32Configuration = serde_json::from_str(json).unwrap();
        let mut prepared = ModalLqgF32::prepare(config).unwrap();
        let mut command = [71.0; 2];
        ModalLqgF32::process(
            &mut prepared,
            &[1.0, -2.0],
            &[3.0, -4.0],
            &[true],
            &mut command,
        )
        .unwrap();
        assert_eq!(command, [0.0; 2]);
    }
}

#[test]
fn declaration_rebinds_row_major_coefficients_and_resets_only_on_adoption() {
    assert_eq!(ModalLqgF32::NAME, "modal-lqg-f32");
    assert_eq!(ModalLqgF32::CONFIGURATION[0].name(), "mode_count");
    assert_eq!(
        ModalLqgF32::CONFIGURATION[0].update(),
        ConfigurationUpdate::GraphRebuild
    );
    assert_eq!(ModalLqgF32::CONFIGURATION[1].name(), "initial_coefficients");
    assert_eq!(
        ModalLqgF32::CONFIGURATION[1].update(),
        ConfigurationUpdate::Construction
    );
    let ports = ModalLqgF32::PORTS;
    assert_eq!(
        ports.iter().map(|port| port.name()).collect::<Vec<_>>(),
        [
            "residual",
            "applied-command",
            "measurement-valid",
            "command",
            "coefficients"
        ]
    );
    assert_eq!(ports[2].element_type(), ElementType::Bool8);
    assert_eq!(ports[3].metadata_source(), Some("residual"));
    assert_eq!(ports[4].role(), PortRole::Parameter);
    let mut prepared = ModalLqgF32::prepare(ModalLqgF32Configuration {
        mode_count: 2,
        initial_coefficients: Some(COEFFICIENTS.to_vec()),
    })
    .unwrap();
    let formats = prepared.formats();
    assert_eq!(formats[2].shape(), &[1]);
    assert_eq!(formats[4].shape(), &[2, 11]);
    assert_eq!(formats[4].layout(), ArrayLayout::RowMajor);
    assert_eq!(
        formats[0].schema(),
        "pipewireao/controller-residual-error-f32/1"
    );
    assert_eq!(
        formats[1].schema(),
        "pipewireao/applied-modal-command-f32/1"
    );
    assert_eq!(
        formats[2].schema(),
        "pipewireao/modal-measurement-valid-bool/1"
    );
    assert_eq!(formats[3].schema(), "pipewireao/controller-command-f32/1");
    assert_eq!(
        formats[4].schema(),
        "pipewireao/modal-lqg-coefficients-f32/1"
    );

    let mut command = [0.0; 2];
    assert!(ModalLqgF32::process(&mut prepared, &[0.0; 2], &[0.0; 2], &[], &mut command).is_err());
    ModalLqgF32::process(
        &mut prepared,
        &[2.0, -3.0],
        &[1.0, 2.0],
        &[true],
        &mut command,
    )
    .unwrap();
    assert_eq!(command, [-0.5625, 0.75]);
    ModalLqgF32::process(
        &mut prepared,
        &[f32::NAN; 2],
        &[f32::NAN; 2],
        &[false],
        &mut command,
    )
    .unwrap();
    let previous = prepared.workspace().state().to_vec();
    let previous_command = command;
    let invalid = [f32::NAN; 22];
    assert_eq!(
        prepared
            .replace_parameter(4, AlgorithmInput::from(invalid.as_slice()))
            .unwrap(),
        Err(DeclarationParameterError::Algorithm(
            ModalLqgPlanError::NonFiniteCoefficient
        ))
    );
    assert_eq!(prepared.workspace().state(), previous);
    assert_eq!(prepared.plan().coefficients(), COEFFICIENTS);
    assert_eq!(command, previous_command);
    ModalLqgF32::process(
        &mut prepared,
        &[2.0, -3.0],
        &[1.0, 2.0],
        &[true],
        &mut command,
    )
    .unwrap();
    assert_eq!(command, [-0.5625, 0.75]);

    let row_major: [f32; 22] = [
        0.5, 0.25, -0.25, 0.5, 0.5, -0.25, 0.5, 0.25, 2.0, 0.5, 0.5, 0.25, -0.5, 0.5, 0.25, -0.25,
        0.5, 0.25, -0.5, 4.0, 1.0, -0.5,
    ];
    prepared
        .replace_parameter(4, AlgorithmInput::from(row_major.as_slice()))
        .unwrap()
        .unwrap();
    assert_eq!(prepared.workspace().state(), &[0.0; 4]);
    assert_eq!(&prepared.plan().coefficients()[16..18], &[2.0, 4.0]);
    ModalLqgF32::process(
        &mut prepared,
        &[2.0, -3.0],
        &[1.0, 2.0],
        &[true],
        &mut command,
    )
    .unwrap();
    assert_eq!(command, [1.6875, -1.0]);
}

#[test]
fn periodic_measurement_loss_clears_the_prior_on_successful_reacquisition() {
    const MODES: usize = 17;
    // Both A and (I-KH)A are Schur stable, but (I-KH)A^4 has a real
    // eigenvalue near -1.2624. Without reacquisition, this schedule diverges.
    let coefficients = [
        1.625_f32, -0.984375, 1.0, 0.0, 1.0, 0.0, 0.8125, 0.1875, -1.625, 0.9765625, 1.0,
    ];
    let bank: Vec<_> = coefficients
        .into_iter()
        .flat_map(|value| [value; MODES])
        .collect();
    let plan = ModalLqgPlan::new(bank, MODES).unwrap();
    let mut workspace = plan.workspace();
    let mut command = [71.0; MODES];
    let applied = [0.0; MODES];
    let missing = ModalLqgInput {
        measurement_valid: false,
        ..measurement(&[f32::NAN; MODES], &[f32::NAN; MODES])
    };

    plan.process(
        &mut command,
        &mut workspace,
        measurement(&[1.0; MODES], &applied),
    )
    .unwrap();
    for tick in 0..3 {
        plan.process(&mut command, &mut workspace, missing).unwrap();
        assert_ne!(command[0], 0.0, "prediction at tick {tick}");
    }
    let before = workspace.state().to_vec();
    let previous_command = command;
    let mut invalid = [0.0; MODES];
    invalid[MODES - 1] = f32::NAN;
    assert_eq!(
        plan.process(
            &mut command,
            &mut workspace,
            measurement(&invalid, &applied),
        ),
        Err(ModalLqgError::NonFiniteInput)
    );
    assert_eq!(workspace.state(), before);
    assert_eq!(command, previous_command);

    for _ in 0..100 {
        plan.process(
            &mut command,
            &mut workspace,
            measurement(&[0.0; MODES], &applied),
        )
        .unwrap();
        assert_eq!(command, [0.0; MODES]);
        assert_eq!(workspace.state(), &[0.0; 2 * MODES]);
        for _ in 0..3 {
            plan.process(&mut command, &mut workspace, missing).unwrap();
        }
    }
}
