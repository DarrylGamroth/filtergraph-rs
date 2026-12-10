//! Regression tests for limits on the stored Float32 actuator command.

use filtergraph_algorithms::{
    AlgorithmPlan, InterActuatorStrokeLimitPlan, NoWorkspace, PdmCommandPowerLimitPlan,
};

#[test]
fn command_power_is_bounded_after_rounding_the_actuator_values() {
    let limit = 0.125f32;
    let plan = PdmCommandPowerLimitPlan::new(2, limit).unwrap();
    let mut output = [0.; 2];
    plan.process(&mut output, &mut NoWorkspace, &[1., 3.])
        .unwrap();
    let power = output
        .into_iter()
        .map(|value| f64::from(value).powi(2))
        .sum::<f64>();
    assert!(
        power <= f64::from(limit),
        "command power {power} exceeds {limit}"
    );
    assert!(power > 0.12499);
}

#[test]
fn inter_actuator_difference_is_bounded_after_rounding_both_endpoints() {
    let input = [-9.891732f32, -9.086007f32];
    let limit = 0.8027746f32;
    let plan = InterActuatorStrokeLimitPlan::from_edges_and_limits(2, &[(0, 1)], &[limit]).unwrap();
    let mut output = [0.; 2];
    plan.process(&mut output, &mut NoWorkspace, &input).unwrap();
    let stroke = (f64::from(output[0]) - f64::from(output[1])).abs();
    assert!(
        stroke <= f64::from(limit),
        "stored stroke {stroke} exceeds {limit}"
    );
    assert!(stroke > 0.80277);
}
