//! Shared-mirror publication across independent camera arrivals.
#![cfg(feature = "cuda")]
#[path = "../../filtergraph-algorithms/tests/common/dual.rs"]
mod dual;

#[test]
#[ignore = "requires a CUDA device"]
fn captured_cameras_retain_independent_corrections_and_feedback() {
    use filtergraph_algorithms::{
        ExecutionStrategy,
        IntermediateStorage::{Direct, Materialized},
    };
    use filtergraph_cuda::{CentroidExecution, CudaDualStages, CudaGroupOptions};
    // This fixture uses the entire image on both cameras. Only the CPU
    // centroid can bypass a complete selected port here.
    for (centroid, strategy, low) in [
        (CentroidExecution::Host, ExecutionStrategy::Auto, Direct),
        (
            CentroidExecution::Host,
            ExecutionStrategy::Materialized,
            Materialized,
        ),
        (
            CentroidExecution::Ordered,
            ExecutionStrategy::Auto,
            Materialized,
        ),
        (
            CentroidExecution::Ordered,
            ExecutionStrategy::Materialized,
            Materialized,
        ),
    ] {
        dual::fixture(|plan| {
            let options = CudaGroupOptions {
                strategy,
                ..Default::default()
            };
            let stages = CudaDualStages::with_options(0, plan, centroid, options).unwrap();
            assert_eq!(stages.selection_storage(), [Materialized, low]);
            dual::exercise(stages);
        });
    }
}
