#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmProcessResult, OpticalGainDitherF32, OpticalGainDitherF32Configuration,
    OpticalGainDitherMode, OpticalGainDitherPlan, OpticalGainDitherSchedule,
};
use filtergraph_cuda::CudaOpticalGainDither;

#[test]
#[ignore = "requires a CUDA device"]
fn dither_publishes_synchronized_phase_and_wraps_and_resets_the_window() {
    const MODES: usize = 257;
    let mut modes = [OpticalGainDitherMode::new(0.5, 4, 2); MODES];
    modes[MODES - 1] = OpticalGainDitherMode::new(0.25, 8, 1);
    let plan = OpticalGainDitherPlan::new(OpticalGainDitherSchedule::new(modes).unwrap());
    let mut cpu = OpticalGainDitherF32::prepare(OpticalGainDitherF32Configuration {
        modes: modes.into(),
    })
    .unwrap();
    let mut gpu = CudaOpticalGainDither::new(0, &plan).unwrap();
    let mut command = [0.0; MODES];
    let mut phase = [0; MODES];
    let mut frame = [0];
    let mut complete = [false];
    assert!(gpu.output_device_addresses().is_err());
    for tick in 0..13 {
        if tick == 11 {
            let previous = gpu.output_device_addresses().unwrap();
            OpticalGainDitherF32::reset(&mut cpu);
            gpu.reset();
            assert_eq!(gpu.output_device_addresses().unwrap(), previous);
        }
        OpticalGainDitherF32::process(
            &mut cpu,
            &mut command,
            &mut frame,
            &mut phase,
            &mut complete,
        )
        .unwrap();
        assert_eq!(gpu.process().unwrap(), AlgorithmProcessResult::complete());
        let mut observed_command = [0.0; MODES];
        let mut observed_phase = [0; MODES];
        gpu.download_command(&mut observed_command).unwrap();
        let observed = gpu.download_window_state(&mut observed_phase).unwrap();
        assert_eq!(observed, (frame[0], complete[0]));
        assert_eq!(observed_phase, phase);
        assert_eq!(
            observed_command.map(f32::to_bits),
            command.map(f32::to_bits)
        );
        println!(
            "ORACLE {tick} {:08x},{:08x} {} {},{} {}",
            command[0].to_bits(),
            command[MODES - 1].to_bits(),
            frame[0],
            phase[0],
            phase[MODES - 1],
            u8::from(complete[0])
        );
    }
    assert!(gpu.download_command(&mut [0.0]).is_err());
    assert!(gpu.download_window_state(&mut [0]).is_err());
}

#[test]
#[ignore = "requires a CUDA device"]
fn update_checks_complete_estimates_and_commits_gains_and_masks_together() {
    use filtergraph_algorithms::{
        AlgorithmPlan, OpticalGainAssignment, OpticalGainUpdateCriteria, OpticalGainUpdateError,
        OpticalGainUpdateInput, OpticalGainUpdateOutput, OpticalGainUpdatePlan,
    };
    use filtergraph_cuda::{CudaOpticalGainUpdate, Error};

    const DITHERS: usize = 513;
    let plan = OpticalGainUpdatePlan::new(
        [OpticalGainUpdateCriteria::new(0.25, 0.125, 0.25, 4.0, 0.25); DITHERS],
        [
            OpticalGainAssignment::Hold,
            OpticalGainAssignment::DitherMode {
                dither_mode: 0,
                update_fraction: 0.5,
            },
            OpticalGainAssignment::DitherMode {
                dither_mode: DITHERS - 1,
                update_fraction: 1.0,
            },
        ],
    )
    .unwrap();
    let initial = [1.0, 1.0, 0.5];
    let mut cpu = plan.workspace(&initial).unwrap();
    let mut gpu = CudaOpticalGainUpdate::new(0, &plan, &initial).unwrap();
    let mut expected_gains = [0.0; 3];
    let mut expected_accepted = [false; DITHERS];
    let mut expected_updated = [false; 3];
    let response = [0.25; DITHERS];
    let mut valid = [false; DITHERS];
    valid[0] = true;
    valid[DITHERS - 1] = true;
    assert!(gpu.output_device_addresses().is_err());
    assert!(gpu.upload_estimate([&[]; 4], &valid, true).is_err());

    for (label, complete, command_value, lag, rejection) in [
        ("incomplete", false, f32::NAN, f32::NAN, None),
        ("accept", true, 0.5, 0.125, None),
        ("reject-lag", true, 0.5, -0.5, None),
        (
            "invalid-input",
            true,
            f32::NAN,
            0.0,
            Some(OpticalGainUpdateError::NonFiniteInput {
                dither_mode: DITHERS - 1,
            }),
        ),
        ("reset", false, f32::NAN, f32::NAN, None),
    ] {
        let published = gpu.output_device_addresses().ok();
        if label == "reset" {
            cpu = plan.workspace(&initial).unwrap();
            gpu.reset();
            assert_eq!(gpu.output_device_addresses().ok(), published);
        }
        let mut command = [0.5; DITHERS];
        command[DITHERS - 1] = command_value;
        let mut estimate = [2.0; DITHERS];
        estimate[DITHERS - 1] = 1.25;
        let lags = [lag; DITHERS];
        let reference = plan.process(
            OpticalGainUpdateOutput::new(
                &mut expected_gains,
                &mut expected_accepted,
                &mut expected_updated,
            ),
            &mut cpu,
            OpticalGainUpdateInput::new(&command, &response, &estimate, &lags, &valid, complete),
        );
        gpu.upload_estimate([&command, &response, &estimate, &lags], &valid, complete)
            .unwrap();
        let result = gpu.process(None);
        if let Some(rejection) = rejection {
            assert_eq!(reference, Err(rejection));
            assert!(matches!(result, Err(Error::OpticalGainUpdate(error)) if error == rejection));
            assert_eq!(gpu.output_device_addresses().ok(), published);
        } else {
            assert_eq!(reference, Ok(()));
            assert_eq!(result.unwrap(), AlgorithmProcessResult::complete());
        }
        let mut gains = [0.0; 3];
        let mut accepted = [0; DITHERS];
        let mut updated = [0; 3];
        gpu.download_optical_gains(&mut gains).unwrap();
        gpu.download_masks(&mut accepted, &mut updated).unwrap();
        assert_eq!(gains.map(f32::to_bits), expected_gains.map(f32::to_bits));
        assert_eq!(accepted, expected_accepted.map(u8::from));
        assert_eq!(updated, expected_updated.map(u8::from));
        println!(
            "UPDATE {label} {:08x?} {} {} {updated:?}",
            gains.map(f32::to_bits),
            accepted[0],
            accepted[DITHERS - 1]
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn estimator_rejects_wrong_phase_and_preserves_partial_and_completed_windows() {
    use filtergraph_algorithms::{
        AlgorithmPlan, OpticalGainEstimateOutput, OpticalGainEstimatorError as E,
        OpticalGainEstimatorInput, OpticalGainEstimatorInputKind, OpticalGainEstimatorPlan,
    };
    use filtergraph_cuda::{CudaOpticalGainEstimator, Error};

    let modes = [
        OpticalGainDitherMode::new(0.5, 4, 2),
        OpticalGainDitherMode::new(0.25, 8, 1),
    ];
    let schedule = OpticalGainDitherSchedule::new(modes).unwrap();
    let mut plan = OpticalGainEstimatorPlan::new(schedule, [1.0, 2.0]).unwrap();
    let mut cpu = plan.workspace();
    let mut gpu = CudaOpticalGainEstimator::new(0, &plan).unwrap();
    let mut expected = [[0.0; 2]; 4];
    let mut expected_valid = [false; 2];
    let mut expected_complete = false;
    let mut accepted = 0usize;
    assert!(
        gpu.upload_sample(&[0.0], &[0.0; 2], 0, &[0; 2], false)
            .is_err()
    );

    for (index, label) in [
        "valid",
        "frame-out-of-range",
        "wrong-frame",
        "wrong-phase",
        "wrong-completion",
        "bad-response",
        "valid",
        "valid",
        "calibration",
        "valid",
        "valid",
        "valid",
        "valid",
        "valid",
        "reset",
        "valid",
    ]
    .into_iter()
    .enumerate()
    {
        if label == "reset" {
            gpu.reset();
            cpu.reset();
            accepted = 0;
        } else if label == "calibration" {
            assert!(gpu.replace_calibration_responses(&[1.0, f32::NAN]).is_err());
            gpu.replace_calibration_responses(&[2.0, 0.5]).unwrap();
            plan = OpticalGainEstimatorPlan::new(plan.shared_schedule(), [2.0, 0.5]).unwrap();
        }
        let t = accepted % 8;
        let mut frame = t as u64;
        let mut phases = [(t % 4) as u64, t as u64];
        let mut completes = t == 7;
        let table = plan.shared_schedule();
        let command = [
            table.cosines(0).unwrap()[t % 4],
            table.cosines(1).unwrap()[t],
        ];
        let mut response = [command[0] * 0.5, table.sines(1).unwrap()[t] * 0.25];
        let rejection = match label {
            "frame-out-of-range" => {
                frame = u64::MAX;
                Some(E::WindowFrameOutOfRange)
            }
            "wrong-frame" => {
                frame = 8;
                Some(E::WindowFrameMismatch {
                    expected: t,
                    actual: 8,
                })
            }
            "wrong-phase" => {
                phases[1] = u64::MAX;
                Some(E::PhaseIndexMismatch {
                    mode: 1,
                    expected: t as u64,
                    actual: u64::MAX,
                })
            }
            "wrong-completion" => {
                completes = !completes;
                Some(E::WindowCompletionMismatch {
                    expected: !completes,
                    actual: completes,
                })
            }
            "bad-response" => {
                response[1] = f32::NAN;
                Some(E::NonFiniteInput {
                    input: OpticalGainEstimatorInputKind::ReconstructedResponse,
                    mode: 1,
                })
            }
            _ => None,
        };

        let [command_amp, response_amp, gain, lag] = &mut expected;
        let expected_before = expected_complete;
        let reference = plan.process(
            OpticalGainEstimateOutput::new(
                command_amp,
                response_amp,
                gain,
                lag,
                &mut expected_valid,
                &mut expected_complete,
            ),
            &mut cpu,
            OpticalGainEstimatorInput::new(&command, &response).with_window_state(
                frame as usize,
                &phases,
                completes,
            ),
        );
        let published = gpu.output_device_addresses().unwrap();
        gpu.upload_sample(&command, &response, frame, &phases, completes)
            .unwrap();
        let result = gpu.process(None);
        if let Some(rejection) = rejection {
            assert_eq!(reference, Err(rejection));
            assert!(
                matches!(result, Err(Error::OpticalGainEstimator(error)) if error == rejection),
                "{label}"
            );
            assert_eq!(gpu.output_device_addresses().unwrap(), published);
            assert_eq!(expected_complete, expected_before);
        } else {
            assert_eq!(reference, Ok(()));
            assert_eq!(result.unwrap(), AlgorithmProcessResult::complete());
            if !completes {
                assert_eq!(gpu.output_device_addresses().unwrap(), published);
            }
            accepted += 1;
        }
        assert_eq!(gpu.window_frame(), accepted % 8);
        let mut actual = [[0.0; 2]; 4];
        let [command_amp, response_amp, gain, lag] = &mut actual;
        let mut valid = [0; 2];
        let complete = gpu
            .download_estimate([command_amp, response_amp, gain, lag], &mut valid)
            .unwrap();
        assert_eq!(complete, expected_complete, "{label}");
        assert_eq!(valid, expected_valid.map(u8::from), "{label}");
        assert_eq!(
            actual.map(|v| v.map(f32::to_bits)),
            expected.map(|v| v.map(f32::to_bits)),
            "{label}"
        );
        println!(
            "ESTIMATE {index} {label} {complete} {:08x?}",
            actual.map(|v| v.map(f32::to_bits))
        );
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn estimator_keeps_signed_phase_across_quadrants_and_amplitude_scales() {
    use filtergraph_algorithms::{
        AlgorithmPlan, OpticalGainEstimateOutput, OpticalGainEstimatorInput,
        OpticalGainEstimatorPlan,
    };
    use filtergraph_cuda::CudaOpticalGainEstimator;

    const MODES: usize = 257;
    let schedule =
        OpticalGainDitherSchedule::new([OpticalGainDitherMode::new(1.0, 4, 1); MODES]).unwrap();
    let plan = OpticalGainEstimatorPlan::new(schedule, [1.0; MODES]).unwrap();
    let mut cpu = plan.workspace();
    let mut gpu = CudaOpticalGainEstimator::new(0, &plan).unwrap();
    let mut expected = [[0.0; MODES]; 4];
    let mut validity = [false; MODES];
    let mut complete = false;
    let schedule = plan.shared_schedule();
    for frame in 0..4 {
        let cosine = schedule.cosines(0).unwrap()[frame];
        let sine = schedule.sines(0).unwrap()[frame];
        let command: [f32; MODES] = core::array::from_fn(|mode| {
            let amplitude = [1.0e-30, 1.0, 1.0e20][mode % 3];
            amplitude * cosine
        });
        let response: [f32; MODES] = core::array::from_fn(|mode| {
            let angle = -core::f32::consts::PI + mode as f32 * (core::f32::consts::TAU / 256.0);
            let amplitude = [1.0e-30, 1.0, 1.0e20][mode % 3];
            amplitude * (cosine * angle.cos() + sine * angle.sin())
        });
        let [command_amp, response_amp, gain, lag] = &mut expected;
        plan.process(
            OpticalGainEstimateOutput::new(
                command_amp,
                response_amp,
                gain,
                lag,
                &mut validity,
                &mut complete,
            ),
            &mut cpu,
            OpticalGainEstimatorInput::new(&command, &response),
        )
        .unwrap();
        gpu.upload_sample(
            &command,
            &response,
            frame as u64,
            &[frame as u64; MODES],
            frame == 3,
        )
        .unwrap();
        gpu.process(None).unwrap();
    }
    let mut actual = [[0.0; MODES]; 4];
    let [command_amp, response_amp, gain, lag] = &mut actual;
    let mut valid = [0; MODES];
    assert!(
        gpu.download_estimate([command_amp, response_amp, gain, lag], &mut valid)
            .unwrap()
    );
    assert!(complete);
    assert_eq!(valid, validity.map(u8::from));
    assert_eq!(valid, [1; MODES]);
    let tolerance = 4.0 * f32::EPSILON;
    for mode in 0..MODES {
        for field in 0..3 {
            let reference = expected[field][mode];
            assert!((actual[field][mode] / reference - 1.0).abs() <= tolerance);
        }
        let difference = (actual[3][mode] - expected[3][mode]).abs();
        assert!(difference.min((difference - core::f32::consts::TAU).abs()) <= tolerance);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn estimator_restarts_at_zero_without_publishing_a_mixed_window() {
    use filtergraph_algorithms::{OpticalGainEstimatorError, OpticalGainEstimatorPlan};
    use filtergraph_cuda::{CudaOpticalGainEstimator, Error};

    let schedule =
        OpticalGainDitherSchedule::new([OpticalGainDitherMode::new(1.0_f32, 4, 1)]).unwrap();
    let plan = OpticalGainEstimatorPlan::new(schedule, [1.0]).unwrap();
    let mut estimator = CudaOpticalGainEstimator::new(0, &plan).unwrap();
    let mut output = [[0.0]; 4];
    let mut valid = [0];
    let mut prior_addresses = estimator.output_device_addresses().unwrap();
    for (cycle, frame, response, rejection, published) in [
        (0, 0, 1.0, None, false),
        (0, 1, 0.0, None, false),
        (0, 2, -1.0, None, false),
        (0, 3, 0.0, None, true),
        (1, 0, 1.0, None, false),
        (1, 1, 0.0, None, false),
        (1, 2, -1.0, None, false),
        (1, 1, 0.0, Some(3), false),
        (1, 3, 0.0, Some(0), false),
        (2, 0, 3.0, None, false),
        (2, 1, 0.0, None, false),
        (2, 2, -3.0, None, false),
        (2, 3, 0.0, None, true),
    ] {
        let command = [1.0, 0.0, -1.0, 0.0][frame as usize];
        estimator
            .upload_sample(&[command], &[response], frame, &[frame], frame == 3)
            .unwrap();
        let result = estimator.process(None);
        if let Some(expected) = rejection {
            assert!(matches!(
                result,
                Err(Error::OpticalGainEstimator(OpticalGainEstimatorError::WindowFrameMismatch {
                    expected: observed_expected,
                    actual
                })) if observed_expected == expected && actual == frame as usize
            ));
            assert_eq!(estimator.window_frame(), 0);
        } else {
            assert_eq!(result.unwrap(), AlgorithmProcessResult::complete());
        }
        let [c, r, g, p] = &mut output;
        let complete = estimator
            .download_estimate([c, r, g, p], &mut valid)
            .unwrap();
        let addresses = estimator.output_device_addresses().unwrap();
        assert_eq!(complete, published);
        if published {
            assert_ne!(addresses[0], prior_addresses[0]);
            assert_eq!(output[2], if cycle == 2 { [3.0] } else { [1.0] });
            prior_addresses = addresses;
        } else {
            assert_eq!(addresses, prior_addresses);
            if cycle != 0 {
                assert_eq!(output[2], [1.0]);
            }
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn estimator_normalizes_extreme_gains_and_preserves_signed_phase_at_negative_axis() {
    use filtergraph_algorithms::OpticalGainEstimatorPlan;
    use filtergraph_cuda::CudaOpticalGainEstimator;

    let tiny = f32::from_bits(1);
    let mut modes = [OpticalGainDitherMode::new(1.0_f32, 4, 2); 6];
    modes[..2].fill(OpticalGainDitherMode::new(1.0_f32, 8, 1));
    let schedule = OpticalGainDitherSchedule::new(modes).unwrap();
    let plan =
        OpticalGainEstimatorPlan::new(schedule, [f32::MAX, tiny, 1.0, 1.0, 1.0, 1.0]).unwrap();
    let mut gpu = CudaOpticalGainEstimator::new(0, &plan).unwrap();
    for frame in 0..8 {
        let mut command = [0.0; 6];
        let mut response = [0.0; 6];
        if frame == 0 {
            command = [8.0, 2.0, 1.0, 1.0, 1.0, 1.0];
            response = [8.0, tiny * 4.0, -1.0, -1.0, -1.0, -1.0];
        } else if frame == 1 {
            response[2..].copy_from_slice(&[tiny, -tiny, tiny * 8.0, -tiny * 8.0]);
        }
        gpu.upload_sample(
            &command,
            &response,
            frame,
            &[frame, frame, frame % 4, frame % 4, frame % 4, frame % 4],
            frame == 7,
        )
        .unwrap();
        gpu.process(None).unwrap();
    }
    let mut result = [[0.0; 6]; 4];
    let [c, r, g, p] = &mut result;
    let mut valid = [0; 6];
    assert!(gpu.download_estimate([c, r, g, p], &mut valid).unwrap());
    assert_eq!(valid, [1; 6]);
    assert_eq!(result[2][..2], [1.0 / f32::MAX, 2.0]);
    let pi = core::f32::consts::PI;
    assert_eq!(result[3][2..], [pi, -pi, pi, -pi]);
}
