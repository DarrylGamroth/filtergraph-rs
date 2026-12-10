#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, AlgorithmProcessResult, ModalLqgError, ModalLqgInput, ModalLqgPlan,
    ModalLqgPlanError,
};
use filtergraph_cuda::{CudaModalLqg, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn modal_lqg_prediction_reacquisition_and_calibration_match_cpu() {
    const MODES: usize = 257;
    let coefficients = [
        0.5, 0.125, -0.25, 0.25, 1.0, 0.125, 0.75, -0.25, -1.0, 0.5, 0.25,
    ];
    let mut packed: Vec<_> = coefficients
        .into_iter()
        .flat_map(|value| [value; MODES])
        .collect();
    packed[8 * MODES + MODES - 1] = f32::MAX;
    let mut plan = ModalLqgPlan::new(packed, MODES).unwrap();
    let mut cpu = plan.workspace();
    let mut gpu = CudaModalLqg::new(0, &plan).unwrap();
    let mut expected = [0.0; MODES];
    let mut output = [0.0; MODES];
    assert!(gpu.output_device_address().is_err());
    assert!(gpu.upload_residual(&[0.0]).is_err());
    assert!(gpu.upload_applied_command(&[0.0]).is_err());

    for (label, valid, residual, applied, last_residual, failure) in [
        ("first", true, 0.25, 0.0625, 0.125, None),
        ("second", true, 0.125, 0.0625, 0.0625, None),
        (
            "overflow",
            true,
            0.25,
            0.0,
            8.0,
            Some(ModalLqgError::NonFiniteOutput),
        ),
        (
            "input-precedes-overflow",
            true,
            f32::NAN,
            0.0,
            8.0,
            Some(ModalLqgError::NonFiniteInput),
        ),
        ("predict", false, f32::NAN, f32::INFINITY, f32::NAN, None),
        (
            "failed-reacquisition",
            true,
            0.25,
            f32::INFINITY,
            0.125,
            Some(ModalLqgError::NonFiniteInput),
        ),
        ("reacquire", true, 0.125, 0.0, 0.125, None),
        ("predict-again", false, f32::NAN, f32::NAN, f32::NAN, None),
        ("reset", false, f32::NAN, f32::NAN, f32::NAN, None),
        ("replace", true, 0.25, 0.0625, 2.0, None),
    ] {
        let published = gpu.output_device_address().ok();
        if label == "reset" {
            cpu.reset();
            gpu.reset();
            assert_eq!(gpu.output_device_address().ok(), published);
        } else if label == "replace" {
            let mut row_major = coefficients.repeat(MODES);
            row_major[(MODES - 1) * 11 + 8] = -0.25;
            row_major[(MODES - 1) * 11 + 10] = f32::INFINITY;
            assert!(matches!(
                gpu.replace_coefficients(&row_major),
                Err(Error::ModalLqgPlan(ModalLqgPlanError::NonFiniteCoefficient))
            ));
            assert_eq!(gpu.plan().coefficients()[8 * MODES + MODES - 1], f32::MAX);
            row_major[(MODES - 1) * 11 + 10] = 0.25;
            plan = plan.with_row_major_coefficients(&row_major).unwrap();
            gpu.replace_coefficients(&row_major).unwrap();
            assert_eq!(gpu.output_device_address().ok(), published);
            assert_eq!(
                gpu.published_plan().unwrap().coefficients()[8 * MODES + MODES - 1],
                f32::MAX
            );
            cpu.reset();
        }

        let mut residual = [residual; MODES];
        residual[MODES - 1] = last_residual;
        let applied_command = [applied; MODES];
        let expected_result = plan.process(
            &mut expected,
            &mut cpu,
            ModalLqgInput {
                residual: &residual,
                applied_command: &applied_command,
                measurement_valid: valid,
            },
        );
        gpu.upload_residual(&residual).unwrap();
        gpu.upload_applied_command(&applied_command).unwrap();
        gpu.upload_measurement_valid(valid).unwrap();
        let actual = gpu.process();

        if let Some(error) = failure {
            assert_eq!(expected_result, Err(error), "{label}");
            assert!(
                matches!(actual, Err(Error::ModalLqg(actual)) if actual == error),
                "{label}"
            );
            assert_eq!(gpu.output_device_address().ok(), published, "{label}");
        } else {
            assert_eq!(expected_result, Ok(()), "{label}");
            assert_eq!(
                actual.unwrap(),
                AlgorithmProcessResult::complete(),
                "{label}"
            );
        }
        gpu.download_output(&mut output).unwrap();
        assert_eq!(
            output.map(f32::to_bits),
            expected.map(f32::to_bits),
            "{label}"
        );
        println!(
            "ORACLE {label} {failure:?} {:08x},{:08x}",
            output[0].to_bits(),
            output[MODES - 1].to_bits()
        );
    }

    assert_eq!(
        gpu.published_plan().unwrap().coefficients(),
        plan.coefficients()
    );
    assert!(gpu.download_output(&mut [0.0]).is_err());
}
