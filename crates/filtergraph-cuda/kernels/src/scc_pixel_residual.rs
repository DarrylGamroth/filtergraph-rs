use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::float::div_rn_f32;
use cuda_device::{DisjointSlice, kernel, launch_contract, thread, warp};

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn scc_pixel_residual_f32(
    difference: &[f32],
    difference_validity: &[u8],
    selected: &[u32],
    reference: &[f32],
    mut residual: DisjointSlice<f32>,
    mut validity: DisjointSlice<u8>,
) {
    let lane = thread::index_1d();
    let i = lane.get();
    let Some(residual) = residual.get_mut(lane) else {
        return;
    };
    let Some(validity) = validity.get_mut(thread::index_1d()) else {
        return;
    };
    let pixel = selected[i] as usize;
    let value = difference[pixel] - reference[pixel];
    let valid = difference_validity[pixel] != 0 && value.is_finite();
    *residual = if valid { value } else { 0.0 };
    *validity = u8::from(valid);
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn scc_valid_fraction_f32(
    selected_validity: &[u8],
    mut fraction: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    minimum_valid_count: u32,
) {
    let index = thread::index_1d();
    let lane = index.get();
    // One warp participates in every shuffle. Integer counting is exact across
    // the complete selected support, independent of the warp's traversal order.
    if lane >= 32 {
        return;
    }
    let mut count = 0;
    for i in (lane..selected_validity.len()).step_by(32) {
        count += u32::from(selected_validity[i] != 0);
    }
    for stride in [16, 8, 4, 2, 1] {
        count += warp::shuffle_down(count, stride);
    }
    if let Some(fraction) = fraction.get_mut(index) {
        *fraction = div_rn_f32(count as f32, selected_validity.len() as f32);
        if count < minimum_valid_count {
            status[0].store(1, AtomicOrdering::Relaxed);
        }
    }
}
