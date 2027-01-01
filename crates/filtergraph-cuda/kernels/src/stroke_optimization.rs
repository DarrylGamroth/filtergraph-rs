use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn pdm_stroke_null_modes_f32(
    requested: &[f32],
    preferred: &[f32],
    command_to_null_modes: &[f32],
    mut modes: DisjointSlice<f32, thread::WarpIndex>,
    status: &[DeviceAtomicU32],
) {
    let i = thread::index_1d().get();
    let status = &status[0];
    // Validate every actuator, including those covered by extra warps.
    // A failing lane must still participate in the warp reduction.
    if let Some(&value) = requested.get(i) {
        if !value.is_finite() {
            status.fetch_min(1, Relaxed);
        } else if !(value - preferred[i]).is_finite() {
            status.fetch_min(2, Relaxed);
        }
    }
    let row = i / 32;
    if row >= modes.len() {
        return;
    }
    let result = super::pyramid_reconstruction::warp_dot(i % 32, requested.len(), |j| {
        (
            command_to_null_modes[row * requested.len() + j],
            requested[j] - preferred[j],
        )
    });
    if let Some(index) = thread::warp_index() {
        if result.is_finite() {
            *modes.get_mut(index).unwrap() = result;
        } else {
            status.fetch_min(2, Relaxed);
        }
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn pdm_stroke_optimized_f32(
    requested: &[f32],
    modes: &[f32],
    null_modes_to_command: &[f32],
    mut optimized: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let status = &status[0];
    if status.load(Relaxed) != u32::MAX {
        return;
    }
    let index = thread::index_1d();
    let i = index.get();
    let Some(optimized) = optimized.get_mut(index) else {
        return;
    };
    let mut sum = 0.0;
    for (column, &mode) in modes.iter().enumerate() {
        let coefficient = null_modes_to_command[column * requested.len() + i];
        sum = add_rn_f32(sum, mul_rn_f32(coefficient, mode));
    }
    let value = requested[i] - sum;
    if value.is_finite() {
        *optimized = value;
    } else {
        status.fetch_min(2, Relaxed);
    }
}
