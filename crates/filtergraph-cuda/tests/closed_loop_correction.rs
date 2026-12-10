#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, AlgorithmProcessResult, AlgorithmProperties, ClosedLoopCorrectionError,
    ClosedLoopCorrectionInput, ClosedLoopCorrectionPlan, PropertyAssignment, PropertyValue,
};
use filtergraph_cuda::{CudaClosedLoopIntegrator, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn removes_hidden_modes_from_the_realized_correction_and_preserves_history() {
    let shape_to_hidden = [1.0, 0.0, -0.5, 0.5, 0.25, 0.125];
    let hidden_to_shape = [0.5, 0.25, 0.0, -0.5, 1.0, 0.125];
    let mut plan = ClosedLoopCorrectionPlan::with_hidden_modes(
        0.5,
        0.75,
        0.25,
        3,
        2,
        0.5,
        shape_to_hidden.into(),
        hidden_to_shape.into(),
    )
    .unwrap();
    let mut workspace = plan.workspace();
    let mut gpu = CudaClosedLoopIntegrator::with_hidden_modes(0, &plan).unwrap();
    let mut expected = [0.0; 3];

    for (label, residual, feedback, failure) in [
        ("startup", [3.0, 4.0, 5.0], [f32::NAN; 3], None),
        ("remove-hidden", [1.0, -1.0, 0.0], [0.5, 0.25, 0.0], None),
        (
            "feedback-invalid",
            [1.0, -1.0, 0.0],
            [0.0, f32::NAN, 0.25],
            Some(ClosedLoopCorrectionError::NonFiniteFeedback),
        ),
        (
            "projection-overflow",
            [1.0, -1.0, 0.0],
            [-f32::MAX, 0.0, 0.0],
            Some(ClosedLoopCorrectionError::NonFiniteOutput),
        ),
        (
            "residual-before-overflow",
            [1.0, -1.0, f32::NAN],
            [-f32::MAX, 0.0, 0.0],
            Some(ClosedLoopCorrectionError::NonFiniteInput),
        ),
        ("replace-both", [1.0, -1.0, 0.0], [0.5, 0.25, 0.0], None),
        ("open-hold", [1.0, -1.0, 0.0], [0.5, 0.25, 0.0], None),
        ("reclose", [1.0, -1.0, 0.0], [0.5, 0.25, 0.0], None),
        ("reset", [1.0, -1.0, 0.0], [f32::NAN; 3], None),
    ] {
        let published = gpu.correction_device_address().ok();
        let published_state = gpu.controller_state_device_address().ok();
        if label == "projection-overflow" {
            let mut values = shape_to_hidden;
            values[0] = f32::MAX;
            gpu.replace_shape_to_hidden(&values).unwrap();
            plan = plan.with_shape_to_hidden(values.into()).unwrap();
        } else if label == "replace-both" {
            assert!(gpu.replace_shape_to_hidden(&[f32::NAN; 6]).is_err());
            assert_eq!(gpu.plan().shape_to_hidden()[0], f32::MAX);
            let mut values = hidden_to_shape;
            values[0] = 0.125;
            gpu.replace_shape_to_hidden(&shape_to_hidden).unwrap();
            gpu.replace_hidden_to_shape(&values).unwrap();
            assert_eq!(
                gpu.published_plan().unwrap().hidden_to_shape(),
                hidden_to_shape
            );
            plan = plan
                .with_shape_to_hidden(shape_to_hidden.into())
                .unwrap()
                .with_hidden_to_shape(values.into())
                .unwrap();
        } else if label == "open-hold" || label == "reclose" {
            let assignments = [PropertyAssignment {
                id: 4,
                value: PropertyValue::Bool(label == "reclose"),
            }];
            plan = plan.prepare_properties(&assignments).unwrap();
            gpu.replace_properties(&assignments).unwrap();
        } else if label == "reset" {
            workspace.reset();
            gpu.reset();
            assert_eq!(gpu.correction_device_address().ok(), published);
            assert_eq!(gpu.controller_state_device_address().ok(), published_state);
        }

        let reference = plan.process(
            &mut expected,
            &mut workspace,
            ClosedLoopCorrectionInput {
                x: &residual,
                constraint_feedback: (label != "startup" && label != "reset").then_some(&feedback),
            },
        );
        gpu.upload_residual_error(&residual).unwrap();
        gpu.upload_constraint_feedback(&feedback).unwrap();
        let actual = gpu.process();
        if let Some(rejection) = failure {
            assert_eq!(reference, Err(rejection), "{label}");
            assert!(
                matches!(actual, Err(Error::ClosedLoopIntegrator(reported)) if reported == rejection),
                "{label}"
            );
            assert_eq!(gpu.correction_device_address().ok(), published);
            assert_eq!(gpu.controller_state_device_address().ok(), published_state);
        } else {
            assert_eq!(reference, Ok(()), "{label}");
            assert_eq!(actual.unwrap(), AlgorithmProcessResult::complete());
        }
        let mut correction = [0.0; 3];
        let mut state = [0.0; 3];
        gpu.download_correction(&mut correction).unwrap();
        gpu.download_controller_state(&mut state).unwrap();
        assert_eq!(
            correction.map(f32::to_bits),
            expected.map(f32::to_bits),
            "{label}"
        );
        assert_eq!(
            &state.map(f32::to_bits)[..],
            workspace
                .state()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "{label}"
        );
        println!(
            "ORACLE {label} {failure:?} {:x?} {:x?}",
            correction.map(f32::to_bits),
            state.map(f32::to_bits)
        );
    }
}
