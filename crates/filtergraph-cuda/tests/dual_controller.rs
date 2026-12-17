//! Shared-mirror publication across independent camera arrivals.
#![cfg(feature = "cuda")]
#[path = "../../filtergraph-algorithms/tests/common/dual.rs"]
mod dual;

#[test]
#[ignore = "requires a CUDA device"]
fn captured_cameras_retain_independent_corrections_and_feedback() {
    dual::fixture(|plan| {
        dual::exercise(filtergraph_cuda::CudaDualStages::with_host_centroid(0, plan).unwrap())
    });
    dual::fixture(|plan| dual::exercise(filtergraph_cuda::CudaDualStages::new(0, plan).unwrap()));
}
