#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, CorrectorAllocationError, CorrectorAllocationF32,
    CorrectorAllocationF32Configuration, CorrectorAllocationOutput,
};
use filtergraph_cuda::{CudaCorrectorAllocation, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn ordered_multirate_allocation_retains_both_ports_on_late_failure_and_state_changes() {
    let configuration = CorrectorAllocationF32Configuration {
        controller_command_count: 2,
        stage_command_counts: vec![2, 1],
        update_periods: vec![2, 3],
        command_projection: vec![1.0, 0.0, 0.0, 1.0, 0.25, f32::MAX],
        realization_projection: vec![1.0, 0.0, 0.25, 0.0, 1.0, 0.0],
        section_count: 2,
        initial_coefficients: Some(vec![
            0.5, 0.25, 0.0, 0.0, 0.0, 1.0, 0.125, 0.0, 0.0, 0.0, 0.25, 0.0, 0.125, 0.0, 0.0, 1.0,
            0.0, 0.0, 0.25, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        ]),
        command_limits: (vec![-1.0, -1.0, -2.0], vec![1.0, 1.0, 2.0]),
        slew_limits: Some(vec![0.125, 0.25, 0.5]),
        command_schema: "org.example.corrector.commands/1".into(),
    };
    let mut gpu = CudaCorrectorAllocation::new(0, configuration.clone()).unwrap();
    let (plan, mut workspace, _) = CorrectorAllocationF32::prepare(configuration)
        .unwrap()
        .into_parts();
    let input_address = gpu.input_device_address();
    let mut commands = [71.0; 3];
    let mut feedback = [73.0; 2];
    let mut expected_commands = commands;
    let mut expected_feedback = feedback;
    assert!(gpu.output_device_addresses().is_err());
    assert!(gpu.download_commands(&mut commands).is_err());
    assert!(gpu.download_constraint_feedback(&mut feedback).is_err());

    let error = Some(CorrectorAllocationError::NonFiniteOutput);
    let input_error = Some(CorrectorAllocationError::NonFiniteInput);
    for (index, (input, failure)) in [
        ([0.5, 0.25], None),
        ([0.5, 4.0], error),
        ([f32::NAN, 4.0], input_error),
        ([0.25, -0.5], None),
        ([1.0, 0.25], None),
        ([0.75, 0.0], None),
        ([0.0, -0.25], None),
        ([0.0, 0.0], None),
    ]
    .into_iter()
    .enumerate()
    {
        let previous = gpu.output_device_addresses().ok();
        if index == 4 {
            workspace.recover();
            gpu.recover().unwrap();
        }
        if index == 6 {
            workspace.reset();
            gpu.reset().unwrap();
        }
        assert_eq!(gpu.output_device_addresses().ok(), previous);
        gpu.upload_input(&input).unwrap();
        let cpu = plan.process(
            CorrectorAllocationOutput {
                commands: &mut expected_commands,
                constraint_feedback: &mut expected_feedback,
            },
            &mut workspace,
            &input,
        );
        let gpu_result = gpu.process();
        if let Some(error) = failure {
            assert!(cpu.is_err());
            assert!(matches!(gpu_result, Err(Error::CorrectorAllocation(e)) if e == error));
            assert_eq!(gpu.output_device_addresses().ok(), previous);
        } else {
            cpu.unwrap();
            gpu_result.unwrap();
            assert_ne!(gpu.output_device_addresses().ok(), previous);
        }
        gpu.download_commands(&mut commands).unwrap();
        gpu.download_constraint_feedback(&mut feedback).unwrap();
        assert_eq!(
            commands.map(f32::to_bits),
            expected_commands.map(f32::to_bits)
        );
        assert_eq!(
            feedback.map(f32::to_bits),
            expected_feedback.map(f32::to_bits)
        );
    }
    assert_eq!(gpu.input_device_address(), input_address);
    assert!(matches!(
        gpu.upload_input(&[0.0]),
        Err(Error::CorrectorAllocation(
            CorrectorAllocationError::InputExtent
        ))
    ));
    assert!(matches!(
        gpu.download_commands(&mut [0.0]),
        Err(Error::CorrectorAllocation(
            CorrectorAllocationError::OutputExtent
        ))
    ));
}

#[test]
#[ignore = "requires a CUDA device"]
fn residual_rejects_after_filtering_and_keeps_replay_recoverable() {
    let dimension = 257;
    let mut projection = vec![0.0; dimension];
    projection[0] = 1.0;
    let mut realization = vec![0.0; dimension];
    realization[dimension - 1] = f32::MAX;
    let mut gpu = CudaCorrectorAllocation::new(
        0,
        CorrectorAllocationF32Configuration {
            controller_command_count: dimension,
            stage_command_counts: vec![1],
            update_periods: vec![1],
            command_projection: projection,
            realization_projection: realization,
            section_count: 1,
            initial_coefficients: Some(vec![0.5, 0.25, 0.0, 0.0, 0.0]),
            command_limits: (vec![-f32::MAX], vec![f32::MAX]),
            slew_limits: None,
            command_schema: "org.example.corrector.commands/1".into(),
        },
    )
    .unwrap();
    let mut input = vec![0.0; dimension];
    input[0] = 4.0;
    gpu.upload_input(&input).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::CorrectorAllocation(
            CorrectorAllocationError::NonFiniteOutput
        ))
    ));
    assert!(gpu.output_device_addresses().is_err());
    input[0] = 0.0;
    input[dimension - 1] = -0.0;
    gpu.upload_input(&input).unwrap();
    gpu.process().unwrap();
    let mut commands = [73.; 1];
    gpu.download_commands(&mut commands).unwrap();
    assert_eq!(commands, [0.0]);
    let mut residual = vec![71.0; dimension];
    gpu.download_constraint_feedback(&mut residual).unwrap();
    assert_eq!(residual[dimension - 1].to_bits(), (-0.0f32).to_bits());
}

#[test]
#[ignore = "requires a CUDA device"]
fn first_stage_input_precedence_covers_demand_in_later_blocks() {
    let dimension = 257;
    let mut projection = vec![0.0; dimension];
    projection[0] = f32::MAX;
    let config = CorrectorAllocationF32Configuration {
        controller_command_count: dimension,
        stage_command_counts: vec![1],
        update_periods: vec![1],
        command_projection: projection,
        realization_projection: vec![0.0; dimension],
        section_count: 1,
        initial_coefficients: None,
        command_limits: (vec![-f32::MAX], vec![f32::MAX]),
        slew_limits: None,
        command_schema: "org.example.corrector.commands/1".into(),
    };
    let mut gpu = CudaCorrectorAllocation::new(0, config.clone()).unwrap();
    let (plan, mut workspace, _) = CorrectorAllocationF32::prepare(config)
        .unwrap()
        .into_parts();
    let mut input = vec![0.0; dimension];
    gpu.upload_input(&input).unwrap();
    gpu.process().unwrap();
    let published = gpu.output_device_addresses().unwrap();
    let mut command = [71.0];
    let mut residual = vec![73.0; dimension];

    for (last, failure) in [
        (0.0, CorrectorAllocationError::NonFiniteOutput),
        (f32::NAN, CorrectorAllocationError::NonFiniteInput),
    ] {
        input[0] = 2.0;
        input[dimension - 1] = last;
        assert_eq!(
            plan.process(
                CorrectorAllocationOutput {
                    commands: &mut command,
                    constraint_feedback: &mut residual,
                },
                &mut workspace,
                &input,
            ),
            Err(failure),
        );
        gpu.upload_input(&input).unwrap();
        assert!(
            matches!(gpu.process(), Err(Error::CorrectorAllocation(error)) if error == failure)
        );
        assert_eq!(gpu.output_device_addresses().unwrap(), published);
        gpu.download_commands(&mut command).unwrap();
        gpu.download_constraint_feedback(&mut residual).unwrap();
        assert_eq!(command, [0.0]);
        assert!(residual.iter().all(|&value| value == 0.0));
    }

    input[0] = 0.5;
    input[dimension - 1] = -0.0;
    gpu.upload_input(&input).unwrap();
    gpu.process().unwrap();
    gpu.download_commands(&mut command).unwrap();
    gpu.download_constraint_feedback(&mut residual).unwrap();
    assert_eq!(command, [f32::MAX * 0.5]);
    assert!(
        residual
            .iter()
            .zip(&input)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn single_product_rows_keep_signed_zero_and_validate_unused_inputs() {
    let config = CorrectorAllocationF32Configuration {
        controller_command_count: 3,
        stage_command_counts: vec![3],
        update_periods: vec![1],
        command_projection: vec![0., 0.5, 0., 0., -1., 0., -0., 0., 0.],
        realization_projection: vec![1., 0., 0., 0., -0.25, 0., 0., 0., -0.],
        section_count: 1,
        initial_coefficients: None,
        command_limits: (vec![-2.; 3], vec![2.; 3]),
        slew_limits: None,
        command_schema: "test.corrector/1".into(),
    };
    let mut gpu = CudaCorrectorAllocation::new(0, config.clone()).unwrap();
    let (plan, mut workspace, _) = CorrectorAllocationF32::prepare(config)
        .unwrap()
        .into_parts();
    for input in [
        [-0., 1., -0.],
        [-0., -1., 0.],
        [-0., 0., -0.],
        [0., -0., -0.],
    ] {
        let mut commands = [0.; 3];
        let mut residual = [0.; 3];
        plan.process(
            CorrectorAllocationOutput {
                commands: &mut commands,
                constraint_feedback: &mut residual,
            },
            &mut workspace,
            &input,
        )
        .unwrap();
        gpu.upload_input(&input).unwrap();
        gpu.process().unwrap();
        let mut actual = [0.; 3];
        gpu.download_commands(&mut actual).unwrap();
        assert_eq!(actual.map(f32::to_bits), commands.map(f32::to_bits));
        gpu.download_constraint_feedback(&mut actual).unwrap();
        assert_eq!(actual.map(f32::to_bits), residual.map(f32::to_bits));
    }
    let published = gpu.output_device_addresses().unwrap();
    gpu.upload_input(&[0., 1., f32::INFINITY]).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::CorrectorAllocation(
            CorrectorAllocationError::NonFiniteInput
        ))
    ));
    assert_eq!(gpu.output_device_addresses().unwrap(), published);
}

#[test]
#[ignore = "requires a CUDA device"]
fn dense_projections_publish_across_warps_and_reject_a_late_invalid_input() {
    let n = 41;
    let mut gpu = CudaCorrectorAllocation::new(
        0,
        CorrectorAllocationF32Configuration {
            controller_command_count: n,
            stage_command_counts: vec![n],
            update_periods: vec![1],
            command_projection: vec![1.0; n * n],
            realization_projection: vec![0.5; n * n],
            section_count: 1,
            initial_coefficients: None,
            command_limits: (vec![-4.0; n], vec![4.0; n]),
            slew_limits: None,
            command_schema: "test.allocated-command/1".into(),
        },
    )
    .unwrap();
    let mut input = vec![0.0; n];
    input[30..33].copy_from_slice(&[16777216.0, 1.0, -16777216.0]);
    input[39..].copy_from_slice(&[1.0, 2.0]);
    let mut commands = vec![0.0; n];
    let mut feedback = vec![0.0; n];
    for last in [2.0, f32::NAN, -1.0] {
        input[n - 1] = last;
        gpu.upload_input(&input).unwrap();
        let result = gpu.process();
        if last.is_nan() {
            assert!(matches!(
                result,
                Err(Error::CorrectorAllocation(
                    CorrectorAllocationError::NonFiniteInput
                ))
            ));
        } else {
            assert!(result.unwrap().is_complete());
        }
        gpu.download_commands(&mut commands).unwrap();
        gpu.download_constraint_feedback(&mut feedback).unwrap();
        if last == -1.0 {
            assert_eq!(commands, vec![0.0; n]);
            assert_eq!(feedback, input);
        } else {
            assert_eq!(commands, vec![3.0; n]);
            assert_eq!(feedback[0], -61.5);
        }
    }
}
