#![cfg(feature = "cuda")]

use cuda_core::{Context, IntoResult, PinnedHostBuffer};
use filtergraph_algorithms::{
    AlgorithmPlan, AlgorithmProcessResult, AlgorithmProperties, ClosedLoopCorrectionError,
    ClosedLoopCorrectionInput, ClosedLoopCorrectionPlan, DeclarationPreparationError, FormatError,
    FrameDelayError, FrameDelayF32, FrameDelayF32Configuration, FrameDelayPreparationError,
    LeakyIntegratorError, LeakyIntegratorPlan, LeakyIntegratorWorkspace, PropertyAssignment,
    PropertyValue,
};
use filtergraph_cuda::{CudaClosedLoopIntegrator, CudaFrameDelay, CudaLeakyIntegrator, Error};

fn assert_bits(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{actual} vs {expected}"
        );
    }
}

fn record(label: &str, outputs: &[&[f32]]) {
    let bits = outputs
        .iter()
        .flat_map(|port| port.iter().map(|value| format!("{:08x}", value.to_bits())))
        .collect::<Vec<_>>()
        .join(",");
    println!("ORACLE {label} {bits}");
}

fn delay_configuration(extent: usize, delay_frames: usize) -> FrameDelayF32Configuration {
    FrameDelayF32Configuration {
        extent,
        delay_frames,
        initial_value: -0.0,
        input_schema: "temporal/vector-f32/1".into(),
        output_schema: "temporal/vector-f32/1".into(),
    }
}

#[test]
fn frame_delay_rejects_invalid_history_extent_before_opening_cuda() {
    let configuration = delay_configuration(1, (u32::MAX as usize / 4) + 1);
    assert!(matches!(
        CudaFrameDelay::new(usize::MAX, &configuration),
        Err(Error::FrameDelayPreparation(
            DeclarationPreparationError::Algorithm(FrameDelayPreparationError::HistoryExtent)
        ))
    ));
    let mut configuration = delay_configuration(1, 2);
    configuration.initial_value = f32::INFINITY;
    assert!(matches!(
        CudaFrameDelay::new(usize::MAX, &configuration),
        Err(Error::FrameDelayPreparation(
            DeclarationPreparationError::Algorithm(
                FrameDelayPreparationError::NonFiniteInitialState
            )
        ))
    ));
    let mut configuration = delay_configuration(1, 2);
    configuration.input_schema.clear();
    assert!(matches!(
        CudaFrameDelay::new(usize::MAX, &configuration),
        Err(Error::FrameDelayPreparation(
            DeclarationPreparationError::Format(FormatError::Schema)
        ))
    ));
}

#[test]
#[ignore = "requires a CUDA device"]
fn frame_delay_wraps_only_after_successful_adoptions() {
    const N: usize = 259;
    for delay_frames in [0, 2] {
        let configuration = delay_configuration(N, delay_frames);
        let mut rust = FrameDelayF32::prepare(configuration.clone()).unwrap();
        let mut gpu = CudaFrameDelay::new(0, &configuration).unwrap();
        let input_address = gpu.input_device_address();
        assert!(gpu.output_device_address().is_err());
        assert!(gpu.upload_input(&[0.0]).is_err());
        let mut expected = [71.0; N];
        let mut output = [0.0; N];
        for tick in 0..12 {
            if tick == 8 {
                let published = gpu.output_device_address().unwrap();
                FrameDelayF32::reset(&mut rust);
                gpu.reset().unwrap();
                assert_eq!(gpu.output_device_address().unwrap(), published);
            }
            let mut input = [tick as f32; N];
            input[0] = -0.0;
            input[1] = f32::from_bits(1);
            let available = gpu.output_device_address().ok();
            if [2, 5, 8].contains(&tick) {
                // The last lane is in a different workgroup from the first output.
                input[N - 1] = f32::NAN;
                let mut rejected = [81.0; N];
                assert!(FrameDelayF32::process(&mut rust, &input, &mut rejected).is_err());
                assert_eq!(rejected, [81.0; N]);
                gpu.upload_input(&input).unwrap();
                let result = gpu.process();
                assert!(
                    matches!(
                        result,
                        Err(Error::FrameDelay(FrameDelayError::NonFiniteInput))
                    ),
                    "delay {delay_frames}, tick {tick}: {result:?}"
                );

                assert_eq!(gpu.output_device_address().ok(), available);
                gpu.download_output(&mut output).unwrap();
                assert_bits(&output, &expected);
                record(
                    &format!("delay-{delay_frames}-{tick}"),
                    &[&output[..3], &output[N - 1..]],
                );
                continue;
            }
            FrameDelayF32::process(&mut rust, &input, &mut expected).unwrap();
            gpu.upload_input(&input).unwrap();
            assert_eq!(gpu.process().unwrap(), AlgorithmProcessResult::complete());
            assert_eq!(gpu.input_device_address(), input_address);
            assert_ne!(gpu.output_device_address().ok(), available);
            gpu.download_output(&mut output).unwrap();
            assert_bits(&output, &expected);
            record(
                &format!("delay-{delay_frames}-{tick}"),
                &[&output[..3], &output[N - 1..]],
            );
        }
    }
}

fn float(id: u32, value: f32) -> PropertyAssignment<'static> {
    PropertyAssignment {
        id,
        value: PropertyValue::Float(value),
    }
}

fn boolean(id: u32, value: bool) -> PropertyAssignment<'static> {
    PropertyAssignment {
        id,
        value: PropertyValue::Bool(value),
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn leaky_integrator_rejects_before_adoption_and_holds_while_open() {
    const N: usize = 257;
    let initial = -16_785_408.0;
    let mut plan = LeakyIntegratorPlan::new(4097.0, 1.0).unwrap();
    let mut workspace = LeakyIntegratorWorkspace::filled(N, initial).unwrap();
    let mut gpu = CudaLeakyIntegrator::new(0, &plan, N, initial).unwrap();
    assert!(gpu.published_plan().is_none());

    let mut input = [4097.0; N];
    let mut expected = [0.0; N];
    let mut output = [0.0; N];
    plan.process(&mut expected, &mut workspace, &input).unwrap();
    gpu.upload_input(&input).unwrap();
    gpu.process().unwrap();
    gpu.download_output(&mut output).unwrap();
    assert_bits(&output, &expected);
    record("leaky-initial", &[&output[..3], &output[N - 1..]]);
    assert_eq!(output[0], 1.0);
    let address = gpu.output_device_address().unwrap();

    input[0] = f32::MAX;
    input[N - 1] = f32::INFINITY;
    for (label, expected_error) in [
        ("leaky-reject-input", LeakyIntegratorError::NonFiniteInput),
        ("leaky-reject-output", LeakyIntegratorError::NonFiniteOutput),
    ] {
        assert_eq!(
            plan.process(&mut expected, &mut workspace, &input),
            Err(expected_error)
        );
        gpu.upload_input(&input).unwrap();
        assert!(
            matches!(gpu.process(), Err(Error::LeakyIntegrator(actual)) if actual == expected_error)
        );
        assert_eq!(gpu.output_device_address().unwrap(), address);
        gpu.download_output(&mut output).unwrap();
        assert_bits(&output, &expected);
        record(label, &[&output[..3], &output[N - 1..]]);
        input[N - 1] = 0.0;
    }

    assert!(
        gpu.replace_properties(&[float(0, -2.0), float(1, 1.5)])
            .is_err()
    );
    assert_eq!(gpu.plan().gain(), 4097.0);
    let open = [float(0, -2.0), float(1, 0.5), boolean(2, false)];
    plan = plan.prepare_properties(&open).unwrap();
    gpu.replace_properties(&open).unwrap();
    assert!(gpu.published_plan().unwrap().closed());
    plan.process(&mut expected, &mut workspace, &input).unwrap();
    gpu.upload_input(&input).unwrap();
    gpu.process().unwrap();
    gpu.download_output(&mut output).unwrap();
    assert_bits(&output, &expected);
    assert_eq!(output[0], 1.0);
    record("leaky-open", &[&output[..3], &output[N - 1..]]);
    assert!(!gpu.published_plan().unwrap().closed());

    let closed = [boolean(2, true)];
    plan = plan.prepare_properties(&closed).unwrap();
    gpu.replace_properties(&closed).unwrap();
    workspace.reset();
    gpu.reset();
    let reset_address = gpu.output_device_address().unwrap();
    input.fill(5.0);
    input[N - 1] = f32::NAN;
    gpu.upload_input(&input).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::LeakyIntegrator(LeakyIntegratorError::NonFiniteInput))
    ));
    assert_eq!(gpu.output_device_address().unwrap(), reset_address);
    input[N - 1] = 0.0;
    plan.process(&mut expected, &mut workspace, &input).unwrap();
    gpu.upload_input(&input).unwrap();
    gpu.process().unwrap();
    gpu.download_output(&mut output).unwrap();
    assert_bits(&output, &expected);
    record("leaky-reset", &[&output[..3], &output[N - 1..]]);
}

#[test]
#[ignore = "requires a CUDA device"]
fn replacement_leaky_integrator_inherits_history_on_another_thread() {
    let plan = LeakyIntegratorPlan::new(0.5, 0.75).unwrap();
    let mut previous = CudaLeakyIntegrator::new(0, &plan, 2, 2.0).unwrap();
    previous.upload_input(&[4.0, -4.0]).unwrap();
    previous.process().unwrap();

    let new_plan = LeakyIntegratorPlan::new(0.25, 0.5).unwrap();
    let mut next = CudaLeakyIntegrator::new(0, &new_plan, 2, 2.0).unwrap();
    std::thread::spawn(move || {
        next.inherit_history(&previous).unwrap();
        drop(previous);
        assert!(next.output_device_address().is_err());
        assert!(next.published_plan().is_none());

        next.upload_input(&[4.0, f32::NAN]).unwrap();
        assert!(matches!(
            next.process(),
            Err(Error::LeakyIntegrator(LeakyIntegratorError::NonFiniteInput))
        ));
        assert!(next.output_device_address().is_err());
        next.upload_input(&[4.0, -2.0]).unwrap();
        assert!(next.process().unwrap().is_complete());
        let mut output = [0.0; 2];
        next.download_output(&mut output).unwrap();
        assert_eq!(output, [2.75, -0.75]);

        next.reset();
        let mut reset = CudaLeakyIntegrator::new(0, &new_plan, 2, 2.0).unwrap();
        reset.inherit_history(&next).unwrap();
        reset.upload_input(&[4.0, -2.0]).unwrap();
        assert!(reset.process().unwrap().is_complete());
        reset.download_output(&mut output).unwrap();
        assert_eq!(output, [2.0, 0.5]);
    })
    .join()
    .unwrap();
}

#[test]
#[ignore = "requires a CUDA device"]
fn closed_loop_integrator_adopts_feedback_and_state_together() {
    let mut plan = ClosedLoopCorrectionPlan::new(0.5, 0.75, 0.5, 3).unwrap();
    let mut workspace = plan.workspace();
    let mut gpu = CudaClosedLoopIntegrator::new(0, &plan).unwrap();
    assert!(gpu.correction_device_address().is_err());
    assert!(gpu.controller_state_device_address().is_err());
    let mut expected = [0.0; 3];
    let mut correction = [0.0; 3];
    let mut state = [0.0; 3];
    let context = Context::new(0).unwrap();
    let external = context.new_stream().unwrap();
    let mut residual_host = PinnedHostBuffer::<f32>::zeroed(&context, 3).unwrap();
    let mut feedback_host = PinnedHostBuffer::<f32>::zeroed(&context, 3).unwrap();

    for (label, residual, feedback) in [
        ("closed-initial", [2.0, -4.0, 1.0], [f32::NAN; 3]),
        ("closed-feedback", [-1.0, 3.0, -2.0], [0.5, -0.25, 1.0]),
    ] {
        let feedback_to_apply = workspace
            .last_output()
            .is_some()
            .then_some(feedback.as_slice());
        plan.process(
            &mut expected,
            &mut workspace,
            ClosedLoopCorrectionInput {
                x: &residual,
                constraint_feedback: feedback_to_apply,
            },
        )
        .unwrap();
        residual_host.copy_from_slice(&residual);
        feedback_host.copy_from_slice(&feedback);
        // SAFETY: Preparation has completed. Both input ports cover three
        // writable floats. The pinned arrays outlive the external stream fence.
        unsafe {
            for (address, host) in [
                (gpu.residual_error_device_address(), &residual_host),
                (gpu.constraint_feedback_device_address(), &feedback_host),
            ] {
                cuda_bindings::cuMemcpyHtoDAsync_v2(
                    address,
                    host.as_ptr().cast(),
                    size_of_val(host.as_slice()),
                    external.cu_stream(),
                )
                .result()
                .unwrap();
            }
        }
        external.synchronize().unwrap();
        gpu.process().unwrap();
        // SAFETY: Replay has completed. The graph keeps both outputs live
        // until the external reads complete, and each destination is pinned.
        unsafe {
            for (host, address) in [
                (&mut residual_host, gpu.correction_device_address().unwrap()),
                (
                    &mut feedback_host,
                    gpu.controller_state_device_address().unwrap(),
                ),
            ] {
                cuda_bindings::cuMemcpyDtoHAsync_v2(
                    host.as_mut_ptr().cast(),
                    address,
                    size_of_val(host.as_slice()),
                    external.cu_stream(),
                )
                .result()
                .unwrap();
            }
        }
        external.synchronize().unwrap();
        assert_bits(&residual_host, &expected);
        assert_bits(&feedback_host, workspace.state());
        record(label, &[&residual_host, &feedback_host]);
    }

    let correction_address = gpu.correction_device_address().unwrap();
    let state_address = gpu.controller_state_device_address().unwrap();
    assert_ne!(correction_address, state_address);
    let replacement = [float(0, f32::MAX), float(2, f32::MAX)];
    plan = plan.prepare_properties(&replacement).unwrap();
    gpu.replace_properties(&replacement).unwrap();
    assert_eq!(gpu.published_plan().unwrap().gain(), 0.5);
    for (label, residual, feedback, error) in [
        (
            "closed-reject-input",
            [2.0, 1.0, f32::NAN],
            [0.5, f32::NAN, 1.0],
            ClosedLoopCorrectionError::NonFiniteInput,
        ),
        (
            "closed-reject-feedback",
            [2.0, 1.0, 1.0],
            [0.5, f32::NAN, 1.0],
            ClosedLoopCorrectionError::NonFiniteFeedback,
        ),
        (
            "closed-reject-output",
            [0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0],
            ClosedLoopCorrectionError::NonFiniteOutput,
        ),
    ] {
        assert_eq!(
            plan.process(
                &mut expected,
                &mut workspace,
                ClosedLoopCorrectionInput {
                    x: &residual,
                    constraint_feedback: Some(&feedback)
                },
            ),
            Err(error)
        );
        gpu.upload_residual_error(&residual).unwrap();
        gpu.upload_constraint_feedback(&feedback).unwrap();
        assert!(
            matches!(gpu.process(), Err(Error::ClosedLoopIntegrator(actual)) if actual == error)
        );
        assert_eq!(gpu.correction_device_address().unwrap(), correction_address);
        assert_eq!(
            gpu.controller_state_device_address().unwrap(),
            state_address
        );
        gpu.download_correction(&mut correction).unwrap();
        gpu.download_controller_state(&mut state).unwrap();
        assert_bits(&correction, &expected);
        assert_bits(&state, workspace.state());
        record(label, &[&correction, &state]);
    }

    let open = [boolean(4, false)];
    plan = plan.prepare_properties(&open).unwrap();
    gpu.replace_properties(&open).unwrap();
    let residual = [9.0, 10.0, -2.0];
    let feedback = [1.5, -4.5, -20.0];
    plan.process(
        &mut expected,
        &mut workspace,
        ClosedLoopCorrectionInput {
            x: &residual,
            constraint_feedback: Some(&feedback),
        },
    )
    .unwrap();
    gpu.upload_residual_error(&residual).unwrap();
    gpu.upload_constraint_feedback(&feedback).unwrap();
    gpu.process().unwrap();
    gpu.download_correction(&mut correction).unwrap();
    gpu.download_controller_state(&mut state).unwrap();
    assert_bits(&correction, &expected);
    assert_bits(&state, workspace.state());
    record("closed-open", &[&correction, &state]);

    let closed = [float(0, 0.5), float(2, 0.5), boolean(4, true)];
    plan = plan.prepare_properties(&closed).unwrap();
    gpu.replace_properties(&closed).unwrap();
    workspace.reset();
    gpu.reset();
    let address = gpu.correction_device_address().unwrap();
    gpu.upload_residual_error(&[f32::NAN, 0.0, 0.0]).unwrap();
    gpu.upload_constraint_feedback(&[f32::NAN; 3]).unwrap();
    assert!(matches!(
        gpu.process(),
        Err(Error::ClosedLoopIntegrator(
            ClosedLoopCorrectionError::NonFiniteInput
        ))
    ));
    assert_eq!(gpu.correction_device_address().unwrap(), address);
    plan.process(
        &mut expected,
        &mut workspace,
        ClosedLoopCorrectionInput {
            x: &residual,
            constraint_feedback: None,
        },
    )
    .unwrap();
    gpu.upload_residual_error(&residual).unwrap();
    gpu.process().unwrap();
    gpu.download_correction(&mut correction).unwrap();
    gpu.download_controller_state(&mut state).unwrap();
    assert_bits(&correction, &expected);
    assert_bits(&state, workspace.state());
    record("closed-reset", &[&correction, &state]);
}
