use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

// Float32 byte extents bound the two input indices to 30 bits.
const SHAPE_INPUT: u32 = 1 << 30;
const CALCULATION: u32 = 2 << 30;

#[inline(always)]
pub(super) fn project(matrix: &[f32], input: &[f32], rows: usize, row: usize) -> f32 {
    // This intermediate enters another projection or a state update.
    // Preserve its separate rounding and the downstream rejection boundary.
    let mut result = 0.0;
    for (column, &value) in input.iter().enumerate() {
        result = add_rn_f32(result, mul_rn_f32(matrix[column * rows + row], value));
    }
    result
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn pseudo_open_loop_measurements_f32(
    residual: &[f32],
    shape: &[f32],
    interaction: &[f32],
    mut measurements: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let lane = index.get();
    if let Some(value) = shape.get(lane)
        && !value.is_finite()
    {
        status[0].fetch_min(SHAPE_INPUT | lane as u32, Relaxed);
    }
    let rows = measurements.len();
    let Some(output) = measurements.get_mut(index) else {
        return;
    };
    if !residual[lane].is_finite() {
        status[0].fetch_min(lane as u32, Relaxed);
        return;
    }
    let predicted = project(interaction, shape, rows, lane);
    if !predicted.is_finite() {
        status[0].fetch_min(CALCULATION, Relaxed);
        return;
    }
    let value = add_rn_f32(residual[lane], predicted);
    if !value.is_finite() {
        status[0].fetch_min(CALCULATION + 1, Relaxed);
        return;
    }
    *output = value;
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn pseudo_open_loop_residual_f32(
    measurements: &[f32],
    shape: &[f32],
    reconstructor: &[f32],
    corrector_to_error: &[f32],
    mut residual_error: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    if status[0].load(Relaxed) < CALCULATION + 2 {
        return;
    }
    let index = thread::index_1d();
    let lane = index.get();
    let rows = residual_error.len();
    let Some(output) = residual_error.get_mut(index) else {
        return;
    };
    let estimate = project(reconstructor, measurements, rows, lane);
    if !estimate.is_finite() {
        status[0].fetch_min(CALCULATION + 2, Relaxed);
        return;
    }
    let corrector = project(corrector_to_error, shape, rows, lane);
    if !corrector.is_finite() {
        status[0].fetch_min(CALCULATION + 3, Relaxed);
        return;
    }
    let value = estimate - corrector;
    if !value.is_finite() {
        status[0].fetch_min(CALCULATION + 4, Relaxed);
        return;
    }
    *output = value;
}
