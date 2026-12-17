//! Shared-mirror publication across independent camera arrivals.
#[path = "common/dual.rs"]
mod dual;

use filtergraph_algorithms::{
    CenterOfGravityPlan, CpuDualStages, DualStageError, LowOrderCentroid, PixelSelectionPlan,
};

#[test]
fn independent_arrivals_and_shared_feedback() {
    dual::fixture(|plan| dual::exercise(CpuDualStages::new(plan).unwrap()));
}
#[test]
fn incompatible_mirror_rejected_before_admission() {
    dual::fixture(|mut plan| {
        plan.command.actuator_count = 3;
        assert!(matches!(
            CpuDualStages::new(plan),
            Err(DualStageError::Dimensions)
        ));
    });
}

#[test]
fn low_order_window_requires_exact_frame_and_recovers_after_invalid_flux() {
    let selection =
        PixelSelectionPlan::with_layout((2, 3), [false, true, true, false, true, true], 4, 1)
            .unwrap();
    let centroid =
        CenterOfGravityPlan::new([0., 1., 0., 1.], [0., 0., 1., 1.], [0.; 2], None, 0.).unwrap();
    let mut measurement = LowOrderCentroid::new(&selection, &centroid).unwrap();
    let mut frame = [f32::NAN, f32::NAN, 0., 1., f32::NAN, f32::NAN, 2., 1., 0.];
    for len in [7, 9] {
        assert!(matches!(
            measurement.measure(&frame[..len]),
            Err(DualStageError::Dimensions)
        ));
    }
    assert_eq!(
        measurement.measure(&frame[..8]).unwrap(),
        ([0.5, 0.75], true)
    );
    frame[2] = f32::NAN;
    assert!(!measurement.measure(&frame[..8]).unwrap().1);
    frame[2] = 4.;
    assert_eq!(
        measurement.measure(&frame[..8]).unwrap(),
        ([0.25, 0.375], true)
    );
}
