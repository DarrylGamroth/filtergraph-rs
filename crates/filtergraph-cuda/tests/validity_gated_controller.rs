#![cfg(feature = "cuda")]

use cuda_core::{Context, IntoResult, PinnedHostBuffer};
use filtergraph_algorithms::{
    AlgorithmProcessResult, ClosedLoopCorrectionError, ClosedLoopCorrectionPlan,
    PropertyAssignment, PropertyValue, ValidityGatedClosedLoopIntegratorF32,
    ValidityGatedClosedLoopIntegratorF32Configuration,
};
use filtergraph_cuda::{CudaClosedLoopIntegrator, Error};

fn record(label: &str, correction: [f32; 2], state: [f32; 2]) {
    println!(
        "ORACLE {label} {:08x},{:08x},{:08x},{:08x}",
        correction[0].to_bits(),
        correction[1].to_bits(),
        state[0].to_bits(),
        state[1].to_bits(),
    );
}

#[test]
fn invalid_validity_extent_fails_before_device_selection() {
    let plan = ClosedLoopCorrectionPlan::new(0.5, 0.75, 0.5, 2).unwrap();
    assert!(matches!(
        CudaClosedLoopIntegrator::with_measurement_validity(usize::MAX, &plan, 0),
        Err(Error::Invalid(_))
    ));
}

#[test]
#[ignore = "requires a CUDA device"]
fn replacement_integrator_inherits_held_correction_state_and_pending_reset() {
    let plan = ClosedLoopCorrectionPlan::new(0.5, 0.75, 0.5, 2).unwrap();
    let mut previous = CudaClosedLoopIntegrator::with_measurement_validity(0, &plan, 1).unwrap();
    previous.upload_measurement_validity(&[true]).unwrap();
    previous.upload_residual_error(&[4.0, -4.0]).unwrap();
    previous.process().unwrap();
    previous.upload_residual_error(&[1.0, -2.0]).unwrap();
    previous.upload_constraint_feedback(&[1.0, -0.5]).unwrap();
    previous.process().unwrap();
    previous.upload_measurement_validity(&[false]).unwrap();
    previous.process().unwrap();

    let new_plan = ClosedLoopCorrectionPlan::new(0.25, 0.5, 0.25, 2).unwrap();
    let mut incompatible =
        CudaClosedLoopIntegrator::with_measurement_validity(0, &new_plan, 2).unwrap();
    assert!(matches!(
        incompatible.inherit_history(&previous),
        Err(Error::Invalid(_))
    ));
    let mut next = CudaClosedLoopIntegrator::with_measurement_validity(0, &new_plan, 1).unwrap();
    next.inherit_history(&previous).unwrap();
    drop(previous);
    assert!(next.correction_device_address().is_err());
    assert!(next.controller_state_device_address().is_err());
    assert!(next.published_plan().is_none());

    next.upload_residual_error(&[f32::NAN; 2]).unwrap();
    next.upload_constraint_feedback(&[f32::NAN; 2]).unwrap();
    next.upload_measurement_validity(&[true]).unwrap();
    assert!(matches!(
        next.process(),
        Err(Error::ClosedLoopIntegrator(
            ClosedLoopCorrectionError::NonFiniteInput
        ))
    ));
    assert!(next.correction_device_address().is_err());

    let read_pair = |integrator: &mut CudaClosedLoopIntegrator| {
        let (mut correction, mut state) = ([0.0; 2], [0.0; 2]);
        integrator.download_correction(&mut correction).unwrap();
        integrator.download_controller_state(&mut state).unwrap();
        (correction, state)
    };
    next.upload_measurement_validity(&[false]).unwrap();
    assert!(next.process().unwrap().is_complete());
    assert_eq!(read_pair(&mut next), ([1.625, -2.3125], [1.5, -1.75]));
    assert_eq!(next.published_plan().unwrap().gain(), 0.25);

    next.upload_residual_error(&[4.0, -2.0]).unwrap();
    next.upload_constraint_feedback(&[0.5, -1.0]).unwrap();
    next.upload_measurement_validity(&[true]).unwrap();
    assert!(next.process().unwrap().is_complete());
    assert_eq!(read_pair(&mut next), ([1.75, -1.53125], [1.5, -2.0625]));

    next.reset();
    let mut reset = CudaClosedLoopIntegrator::with_measurement_validity(0, &new_plan, 1).unwrap();
    reset.inherit_history(&next).unwrap();
    reset.upload_residual_error(&[4.0, -2.0]).unwrap();
    reset.upload_constraint_feedback(&[f32::NAN; 2]).unwrap();
    reset.upload_measurement_validity(&[true]).unwrap();
    assert!(reset.process().unwrap().is_complete());
    assert_eq!(read_pair(&mut reset), ([1.0, -0.5], [0.0; 2]));
}

#[test]
#[ignore = "requires a CUDA device"]
fn held_frames_publish_state_and_bypass_input_validation() {
    const VALIDITY: usize = 513;
    let configuration = ValidityGatedClosedLoopIntegratorF32Configuration {
        state_length: 2,
        validity_length: VALIDITY,
        validity_schema: "temporal/measurement-validity/1".into(),
    };
    let mut rust = ValidityGatedClosedLoopIntegratorF32::prepare(configuration).unwrap();
    rust.replace_properties(&[
        PropertyAssignment {
            id: 0,
            value: PropertyValue::Float(0.5),
        },
        PropertyAssignment {
            id: 1,
            value: PropertyValue::Float(0.75),
        },
        PropertyAssignment {
            id: 2,
            value: PropertyValue::Float(0.5),
        },
    ])
    .unwrap();
    let plan = ClosedLoopCorrectionPlan::new(0.5, 0.75, 0.5, 2).unwrap();
    let mut gpu = CudaClosedLoopIntegrator::with_measurement_validity(0, &plan, VALIDITY).unwrap();
    let validity_address = gpu.measurement_validity_device_address().unwrap();
    assert!(gpu.upload_measurement_validity(&[true]).is_err());

    let context = Context::new(0).unwrap();
    let external = context.new_stream().unwrap();
    let mut validity_host = PinnedHostBuffer::<u8>::zeroed(&context, VALIDITY).unwrap();
    let mut expected_correction = [0.0; 2];
    let mut expected_state = [0.0; 2];

    for (step, (label, invalid_index, residual, feedback, failure)) in [
        (
            "held-start",
            Some(512),
            [f32::NAN; 2],
            [f32::INFINITY; 2],
            None,
        ),
        (
            "invalid-feedback-after-hold",
            None,
            [4.0, -3.0],
            [f32::NAN; 2],
            Some(ClosedLoopCorrectionError::NonFiniteFeedback),
        ),
        ("feedback-after-hold", None, [4.0, -3.0], [2.0, -2.0], None),
        ("held-active", Some(0), [f32::NAN; 2], [f32::NAN; 2], None),
        (
            "input-before-feedback",
            None,
            [1.0, f32::NAN],
            [f32::NAN; 2],
            Some(ClosedLoopCorrectionError::NonFiniteInput),
        ),
        ("following-hold", None, [2.0, -4.0], [1.0, 2.0], None),
        ("first-after-reset", None, [2.0, -4.0], [f32::NAN; 2], None),
        (
            "held-after-reset-frame",
            Some(255),
            [f32::INFINITY; 2],
            [f32::INFINITY; 2],
            None,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        if label == "first-after-reset" {
            let published = gpu.correction_device_address().unwrap();
            rust.reset();
            gpu.reset();
            assert_eq!(gpu.correction_device_address().unwrap(), published);
        }
        let mut validity = [true; VALIDITY];
        if let Some(index) = invalid_index {
            validity[index] = false;
        }
        let cpu = ValidityGatedClosedLoopIntegratorF32::process_with_metadata(
            &mut rust,
            &[None; 3],
            &residual,
            &feedback,
            &validity,
            &mut expected_correction,
            &mut expected_state,
        );
        gpu.upload_residual_error(&residual).unwrap();
        gpu.upload_constraint_feedback(&feedback).unwrap();
        if step == 0 {
            for (host, &valid) in validity_host.iter_mut().zip(&validity) {
                *host = u8::from(valid);
            }
            // SAFETY: The prepared port owns VALIDITY writable bytes. The
            // pinned source stays live until the external stream completes.
            unsafe {
                cuda_bindings::cuMemcpyHtoDAsync_v2(
                    validity_address,
                    validity_host.as_ptr().cast(),
                    VALIDITY,
                    external.cu_stream(),
                )
                .result()
                .unwrap();
            }
            external.synchronize().unwrap();
        } else {
            gpu.upload_measurement_validity(&validity).unwrap();
        }
        let published = gpu.correction_device_address().ok();
        let published_state = gpu.controller_state_device_address().ok();
        let actual = gpu.process();
        if let Some(expected) = failure {
            let cpu_message = cpu.unwrap_err().to_string();
            assert_eq!(cpu_message, expected.to_string());
            assert!(matches!(actual, Err(Error::ClosedLoopIntegrator(error)) if error == expected));
            assert_eq!(gpu.correction_device_address().ok(), published);
            assert_eq!(gpu.controller_state_device_address().ok(), published_state);
        } else {
            assert_eq!(cpu.unwrap(), AlgorithmProcessResult::complete());
            assert_eq!(actual.unwrap(), AlgorithmProcessResult::complete());
            assert_ne!(gpu.correction_device_address().ok(), published);
        }
        let mut actual_correction = [0.0; 2];
        let mut actual_state = [0.0; 2];
        gpu.download_correction(&mut actual_correction).unwrap();
        gpu.download_controller_state(&mut actual_state).unwrap();
        assert_eq!(
            actual_correction.map(f32::to_bits),
            expected_correction.map(f32::to_bits)
        );
        assert_eq!(
            actual_state.map(f32::to_bits),
            expected_state.map(f32::to_bits)
        );
        assert_eq!(
            gpu.measurement_validity_device_address().unwrap(),
            validity_address
        );
        record(label, actual_correction, actual_state);
    }
}
