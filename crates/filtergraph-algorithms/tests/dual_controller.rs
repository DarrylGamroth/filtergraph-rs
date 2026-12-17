//! Shared-mirror publication across independent camera arrivals.
#[path = "common/dual.rs"]
mod dual;

use filtergraph_algorithms::{
    CenterOfGravityPlan, CpuDualStages, DualStageError, ExecutionStrategy, IntermediateStorage,
    LowOrderCentroid, PixelSelectionPlan,
};

#[test]
fn independent_arrivals_and_shared_feedback() {
    for (strategy, storage) in [
        (ExecutionStrategy::Auto, IntermediateStorage::Direct),
        (
            ExecutionStrategy::Materialized,
            IntermediateStorage::Materialized,
        ),
    ] {
        dual::fixture(|plan| {
            let stages = CpuDualStages::with_strategy(plan, strategy).unwrap();
            assert_eq!(stages.selection_storage(), [storage; 2]);
            dual::exercise(stages);
        });
    }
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

#[test]
fn irregular_centroid_keeps_calibration_order_and_inclusive_thresholds() {
    let selection =
        PixelSelectionPlan::new((2, 3), [true, false, true, false, true, false]).unwrap();
    let centroid =
        CenterOfGravityPlan::new([0., 2., 1.], [0., 0., 1.], [0.5, 0.25], Some(1.), 4.).unwrap();
    let mut direct = LowOrderCentroid::new(&selection, &centroid).unwrap();
    let mut packed =
        LowOrderCentroid::with_strategy(&selection, &centroid, ExecutionStrategy::Materialized)
            .unwrap();
    let mut frame = [1., f32::NAN, 0.5, 0., 3., 0.];
    for invalid in [f32::NEG_INFINITY, f32::MAX] {
        frame[2] = invalid;
        assert_eq!(direct.measure(&frame).unwrap(), ([0.; 2], false));
        assert_eq!(packed.measure(&frame).unwrap(), ([0.; 2], false));
    }
    frame[2] = 0.5;
    for stage in [&mut direct, &mut packed] {
        assert_eq!(stage.measure(&frame).unwrap(), ([0.25, 0.5], true));
    }
}

#[test]
fn external_publication_failure_requires_reset_before_reusing_feedback() {
    use filtergraph_algorithms::{DualControlError, DualController, DualStages};

    dual::fixture(|plan| {
        let mut controller =
            DualController::new(CpuDualStages::new(plan).unwrap(), [3; 16]).unwrap();
        let low = dual::frame(2, 1, &[3., 1.]);
        let result = controller.process_with(
            [None, Some((low.metadata, low.pixels.len()))],
            |stages, index, _| {
                assert_eq!(index, 1);
                stages.low_order(low).map(|()| true)
            },
            |stages| {
                assert_eq!(stages.demanded().unwrap(), [0., 0.25]);
                Err::<(), _>(DualControlError::MissingCommand)
            },
        );
        assert!(matches!(result, Err(DualControlError::MissingCommand)));
        assert!(matches!(
            controller.process(None, Some(low)),
            Err(DualControlError::RequiresReset)
        ));
        controller.reset().unwrap();
        assert!(matches!(
            controller.prepare_storage(|_| Ok(())),
            Err(DualControlError::RequiresReset)
        ));
        let recovered = controller.process(None, Some(low)).unwrap().unwrap();
        assert_eq!(recovered.demanded, [0., 0.25]);
    });
}
