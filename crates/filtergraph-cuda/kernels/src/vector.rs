use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::float::fma_rn_f32;
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

const NONFINITE_INPUT: u32 = 1;
const NONFINITE_OUTPUT: u32 = 2;

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn vector_linear_combination_f32(
    left: &[f32],
    right: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    left_scale: f32,
    right_scale: f32,
) {
    let index = thread::index_1d();
    let i = index.get();
    if i >= left.len() || i >= right.len() || status.is_empty() {
        return;
    }
    if let Some(out) = output.get_mut(index) {
        let l = left[i];
        let r = right[i];
        let value = fma_rn_f32(left_scale, l, right_scale * r);
        store(out, value, l, r, status);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn vector_offset_f32(
    requested: &[f32],
    offset: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let i = index.get();
    if i >= requested.len() || i >= offset.len() || status.is_empty() {
        return;
    }
    if let Some(out) = output.get_mut(index) {
        let request = requested[i];
        let bias = offset[i];
        store(out, request + bias, request, bias, status);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn vector_linear_combination_offset_f32(
    left: &[f32],
    right: &[f32],
    offset: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    left_scale: f32,
    right_scale: f32,
) {
    let index = thread::index_1d();
    let i = index.get();
    if i >= left.len() || i >= right.len() || i >= offset.len() || status.is_empty() {
        return;
    }
    if let Some(out) = output.get_mut(index) {
        let l = left[i];
        let r = right[i];
        // Round the right product, then the FMA, then the offset addition.
        let sum = fma_rn_f32(left_scale, l, right_scale * r);
        store(out, sum + offset[i], l, r, status);
    }
}

#[inline(always)]
fn store(out: &mut f32, value: f32, left: f32, right: f32, status: &[DeviceAtomicU32]) {
    *out = value;
    if !value.is_finite() {
        let failure = if left.is_finite() && right.is_finite() {
            NONFINITE_OUTPUT
        } else {
            NONFINITE_INPUT
        };
        status[0].fetch_min(failure, AtomicOrdering::Relaxed);
    }
}
