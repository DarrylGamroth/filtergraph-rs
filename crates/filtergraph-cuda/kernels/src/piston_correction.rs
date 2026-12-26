//! Actuator-wise target guard and two independently reduced modal projections.
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, fma_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread, warp};

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn neighbour_regularization_f32(
    y: &[f32],
    adopted: &[f32],
    offsets: &[u32],
    indices: &[u32],
    weights: &[f32],
    limits: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let i = index.get();
    if let Some(out) = output.get_mut(index) {
        let mut mean = 0.0;
        let mut j = offsets[i] as usize;
        while j < offsets[i + 1] as usize {
            let k = indices[j] as usize;
            mean = fma_rn_f32(weights[j], add_rn_f32(adopted[k], y[k]), mean);
            j += 1;
        }
        let d = add_rn_f32(add_rn_f32(adopted[i], y[i]), -mean);
        let bound = limits[i];
        let limited = if d > bound {
            bound
        } else if d < -bound {
            -bound
        } else {
            d
        };
        let value = add_rn_f32(y[i], -add_rn_f32(d, -limited));
        if !value.is_finite() {
            status[0].fetch_min(2, AtomicOrdering::Relaxed);
        }
        *out = value;
    }
}

// The compact_project kernel supplies 32 independent chunks per mode.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn piston_delta_f32(
    target: &[f32],
    measured: &[f32],
    mut delta: DisjointSlice<f32, thread::WarpIndex>,
) {
    let i = thread::index_1d().get();
    if i >= target.len() {
        return;
    }
    let mut a = target[i];
    let mut b = measured[i];
    for stride in [16, 8, 4, 2, 1] {
        a = add_rn_f32(a, warp::shuffle_down_f32(a, stride));
        b = add_rn_f32(b, warp::shuffle_down_f32(b, stride));
    }
    if let Some(row) = thread::warp_index() {
        *delta.get_mut(row).unwrap() = add_rn_f32(a, -b);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn piston_lift_f32(
    y: &[f32],
    lift: &[f32],
    delta: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let i = index.get();
    if let Some(out) = output.get_mut(index) {
        let mut v = y[i];
        let mut j = 0;
        while j < delta.len() {
            v = fma_rn_f32(lift[j * y.len() + i], delta[j], v);
            j += 1;
        }
        if !v.is_finite() {
            status[0].fetch_min(2, AtomicOrdering::Relaxed);
        }
        *out = v;
    }
}
