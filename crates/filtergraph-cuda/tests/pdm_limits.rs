#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, AlgorithmProcessResult, InterActuatorStrokeLimitError,
    InterActuatorStrokeLimitPlan, NoWorkspace, PdmCommandPowerLimitError, PdmCommandPowerLimitPlan,
};
use filtergraph_cuda::{CudaPdmLimit, Error};

#[test]
#[ignore = "requires a CUDA device"]
fn power_limit_checks_the_rounded_command_and_retains_the_last_success() {
    let tiny = f32::from_bits(1);
    for (max_power, commands) in [
        (0.125, [[1.0, 3.0, -0.0], [0.125, 0.25, -0.0]]),
        (1.0, [[1.0, tiny, -0.0], [1.0, -tiny, -0.0]]),
        (
            tiny,
            [[f32::MAX, f32::MAX / 2.0, -0.0], [tiny, -tiny, -0.0]],
        ),
    ] {
        let plan = PdmCommandPowerLimitPlan::new(3, max_power).unwrap();
        let mut graph = CudaPdmLimit::command_power(0, &plan).unwrap();
        let input_address = graph.input_device_address();
        let mut actual = [71.0; 3];
        let mut expected = actual;
        assert!(graph.download_output(&mut actual).is_err());
        assert_eq!(actual, expected);
        for command in commands {
            plan.process(&mut expected, &mut NoWorkspace, &command)
                .unwrap();
            graph.upload_input(&command).unwrap();
            assert_eq!(graph.process().unwrap(), AlgorithmProcessResult::complete());
            graph.download_output(&mut actual).unwrap();
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
            let power = actual
                .iter()
                .map(|&value| f64::from(value).powi(2))
                .sum::<f64>();
            assert!(power <= f64::from(max_power));
        }

        let previous = graph.output_device_address().unwrap();
        graph.upload_input(&[0.0, f32::NAN, 0.0]).unwrap();
        assert!(matches!(
            graph.process(),
            Err(Error::PdmCommandPowerLimit(
                PdmCommandPowerLimitError::NonFiniteInput
            ))
        ));
        graph.reset();
        assert_eq!(graph.input_device_address(), input_address);
        assert_eq!(graph.output_device_address().unwrap(), previous);
        graph.download_output(&mut actual).unwrap();
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn stroke_limit_bounds_rounded_endpoints_and_replaces_adjacency_limits() {
    let tiny = f32::from_bits(1);
    let edges = [(0, 1), (1, 2)];
    let limits = [0.8027746, f32::MAX];
    let mut plan = InterActuatorStrokeLimitPlan::from_edges_and_limits(3, &edges, &limits).unwrap();
    let mut graph = CudaPdmLimit::inter_actuator_stroke(0, &plan).unwrap();
    let first = [-9.891732, -9.086007, -0.0];
    let mut actual = [71.0; 3];
    let mut expected = actual;
    plan.process(&mut expected, &mut NoWorkspace, &first)
        .unwrap();
    graph.upload_input(&first).unwrap();
    graph.process().unwrap();
    graph.download_output(&mut actual).unwrap();
    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    assert!((f64::from(actual[0]) - f64::from(actual[1])).abs() <= f64::from(limits[0]));
    let previous = graph.output_device_address().unwrap();

    assert!(graph.replace_max_differences(&[f32::NAN, tiny]).is_err());
    graph.replace_max_differences(&[tiny, tiny]).unwrap();
    plan = plan.with_max_differences(&[tiny, tiny]).unwrap();
    graph.upload_input(&[0.0, f32::INFINITY, 0.0]).unwrap();
    assert!(matches!(
        graph.process(),
        Err(Error::InterActuatorStrokeLimit(
            InterActuatorStrokeLimitError::NonFiniteInput
        ))
    ));
    assert_eq!(graph.output_device_address().unwrap(), previous);
    graph.download_output(&mut actual).unwrap();
    assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));

    for command in [[f32::MAX, -f32::MAX / 2.0, -0.0], [tiny, 0.0, -tiny]] {
        plan.process(&mut expected, &mut NoWorkspace, &command)
            .unwrap();
        graph.upload_input(&command).unwrap();
        assert_eq!(graph.process().unwrap(), AlgorithmProcessResult::complete());
        graph.download_output(&mut actual).unwrap();
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        for (a, b) in edges {
            assert!((f64::from(actual[a]) - f64::from(actual[b])).abs() <= f64::from(tiny));
        }
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn power_limit_matches_ordered_rounding_across_tiles_and_recovers() {
    for count in [256, 257, 2304] {
        let plan = PdmCommandPowerLimitPlan::new(count, 1.0_f32).unwrap();
        let mut graph = CudaPdmLimit::command_power(0, &plan).unwrap();
        let mut expected = vec![0.0; count];
        let mut actual = expected.clone();
        let mut command = (0..count)
            .map(|i| ((7 * i % 29) as f32 - 13.0) / 8.0)
            .collect::<Vec<_>>();
        for step in 0..10 {
            match step {
                0 => command[0] = -0.0,
                1 => command[count - 1] = f32::NAN,
                2 => {
                    command.fill(0.0);
                    command[0] = 1.0;
                    command[count - 1] = f32::from_bits(1);
                }
                3 => command[count - 1] = 0.0,
                4 => command[0] = 1.0_f32.next_down(),
                5 => command[0] = 1.0_f32.next_up(),
                6 => command.fill(f32::MAX),
                7 => command.fill(-0.0),
                _ => {
                    // 3 Σ 4^-j = 1 - 2^-48. Two or five quarter units
                    // straddle the limit and force exact comparison.
                    command.fill(0.0);
                    for j in 1..=24 {
                        command[3 * j - 3..3 * j].fill(2.0_f32.powi(-(j as i32)));
                    }
                    let tails = if step == 8 { 2 } else { 5 };
                    command[count - tails..].fill(2.0_f32.powi(-25));
                }
            }
            graph.upload_input(&command).unwrap();
            if step == 1 {
                assert!(matches!(
                    graph.process(),
                    Err(Error::PdmCommandPowerLimit(
                        PdmCommandPowerLimitError::NonFiniteInput
                    ))
                ));
            } else {
                plan.process(&mut expected, &mut NoWorkspace, &command)
                    .unwrap();
                graph.process().unwrap();
            }
            graph.download_output(&mut actual).unwrap();
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "count={count} step={step}"
            );
        }
    }
}
