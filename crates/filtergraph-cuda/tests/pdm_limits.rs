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
fn stroke_checks_full_warps_and_tail_in_edge_order() {
    let edges: Vec<_> = (0..65).map(|i| (2 * i, 2 * i + 1)).collect();
    let limits = [0.8027746_f32; 65];
    let plan = InterActuatorStrokeLimitPlan::from_edges_and_limits(130, &edges, &limits).unwrap();
    let mut graph = CudaPdmLimit::inter_actuator_stroke(0, &plan).unwrap();
    let mut expected = [0.0; 130];
    let mut actual = expected;
    for index in [0, 31, 32, 63, 64] {
        let mut command = [0.0; 130];
        command[2 * index] = -9.891732;
        command[2 * index + 1] = -9.086007;
        plan.process(&mut expected, &mut NoWorkspace, &command)
            .unwrap();
        graph.upload_input(&command).unwrap();
        graph.process().unwrap();
        graph.download_output(&mut actual).unwrap();
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        assert!(
            (f64::from(actual[2 * index]) - f64::from(actual[2 * index + 1])).abs()
                <= f64::from(limits[index])
        );
        command[129] = f32::INFINITY;
        graph.upload_input(&command).unwrap();
        assert!(matches!(
            graph.process(),
            Err(Error::InterActuatorStrokeLimit(
                InterActuatorStrokeLimitError::NonFiniteInput
            ))
        ));
        graph.download_output(&mut actual).unwrap();
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn stroke_votes_preserve_order_across_warps_and_blocks() {
    // Actuator 515 is not connected but must still be validated.
    let edges: Vec<_> = (0..257).map(|i| (2 * i, 2 * i + 1)).collect();
    let mut limits = vec![1.0; edges.len()];
    let mut plan =
        InterActuatorStrokeLimitPlan::from_edges_and_limits(516, &edges, &limits).unwrap();
    let mut graph = CudaPdmLimit::inter_actuator_stroke(0, &plan).unwrap();
    let mut actual = [0.0; 516];
    let mut expected = actual;
    let mut input = [0.0; 516];
    for step in 0..6 {
        limits.fill(1.0);
        input.fill(0.0);
        for (i, &(a, b)) in edges.iter().enumerate() {
            input[a] = 1.0;
            if step == 0 {
                limits[i] = 1.0 - (i + 1) as f32 / 512.0;
            } else if [31, 32, 223, 255, 256][step - 1] == i {
                input[a] = -9.891732;
                input[b] = -9.086007;
                limits[i] = 0.8027746;
            }
        }
        plan = plan.with_max_differences(&limits).unwrap();
        graph.replace_max_differences(&limits).unwrap();
        plan.process(&mut expected, &mut NoWorkspace, &input)
            .unwrap();
        graph.upload_input(&input).unwrap();
        graph.process().unwrap();
        graph.download_output(&mut actual).unwrap();
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        for (&(a, b), &limit) in edges.iter().zip(&limits) {
            assert!((f64::from(actual[a]) - f64::from(actual[b])).abs() <= f64::from(limit));
        }
        input[515] = f32::NAN;
        graph.upload_input(&input).unwrap();
        assert!(matches!(
            graph.process(),
            Err(Error::InterActuatorStrokeLimit(
                InterActuatorStrokeLimitError::NonFiniteInput
            ))
        ));
        graph.download_output(&mut actual).unwrap();
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn stroke_limit_preserves_the_ordered_gain_at_adjacent_ratios() {
    // At the larger ratio the product with a rounds back to the bound.
    // The unconnected actuator exposes the one-bit change in gain because
    // three times the bound is exactly halfway between two Float32 values.
    let a = 1.6559954_f32;
    let epsilon = f64::EPSILON as f32;
    let bound = 0.30083629_f32;
    let lo = f64::from(bound) / f64::from(a);
    let hi = f64::from(bound) / (f64::from(a) - f64::from(epsilon));
    assert_eq!(hi, lo.next_up());
    assert_eq!(hi * f64::from(a), f64::from(bound));
    let lower = 3.0 * bound;
    let upper = lower.next_up();
    assert_eq!(6.0 * f64::from(bound), f64::from(lower) + f64::from(upper));
    for (edges, last) in [([(0, 1), (0, 2)], upper), ([(0, 2), (0, 1)], lower)] {
        let plan =
            InterActuatorStrokeLimitPlan::from_edges_and_limits(4, &edges, &[bound; 2]).unwrap();
        let mut graph = CudaPdmLimit::inter_actuator_stroke(0, &plan).unwrap();
        let input = [a, epsilon, 0.0, 3.0 * a];
        let mut expected = [0.0; 4];
        let mut actual = expected;
        plan.process(&mut expected, &mut NoWorkspace, &input)
            .unwrap();
        assert_eq!(expected[3], last);
        graph.upload_input(&input).unwrap();
        graph.process().unwrap();
        graph.download_output(&mut actual).unwrap();
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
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

#[test]
#[ignore = "requires a CUDA device"]
fn stroke_checks_coupled_edges_at_zero_and_subnormal_limits() {
    let small = f32::from_bits(1);
    let edges = [(0, 1), (1, 2), (2, 3)];
    for (input, limits) in [
        ([1.0, -2.0, 1.0, 0.0], [1.0, 0.0, 1.0]),
        ([small, -small, small, 0.0], [small; 3]),
        ([1.0, -0.8, 0.4, -0.3], [0.8, 0.2, 0.1]),
    ] {
        let plan = InterActuatorStrokeLimitPlan::from_edges_and_limits(4, &edges, &limits).unwrap();
        let mut graph = CudaPdmLimit::inter_actuator_stroke(0, &plan).unwrap();
        let mut expected = [0.0; 4];
        let mut actual = expected;
        plan.process(&mut expected, &mut NoWorkspace, &input)
            .unwrap();
        graph.upload_input(&input).unwrap();
        graph.process().unwrap();
        graph.download_output(&mut actual).unwrap();
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    }
}
