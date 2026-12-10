use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, div_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

const NONFINITE_INPUT: u32 = 1;
const INVALID_NORMALIZATION: u32 = 2;
const NONFINITE_OUTPUT: u32 = 3;

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn zernike_pupil_signal_divisor_f32(
    input: &[f32],
    indices: &[u32],
    mut normalization_divisor: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let Some(divisor) = normalization_divisor.get_mut(thread::index_1d()) else {
        return;
    };
    // The CPU plans sum in column-major support order. Reordering changes
    // Float32 cancellation and overflow, including the rejection decision.
    let mut total = 0.0;
    for &index in indices {
        total = add_rn_f32(total, input[index as usize]);
    }
    let mean = div_rn_f32(total, indices.len() as f32);
    let d = if mean.is_nan() {
        mean
    } else {
        mean.max(f32::EPSILON)
    };
    *divisor = d;
    if !d.is_finite() {
        status[0].fetch_min(INVALID_NORMALIZATION, AtomicOrdering::Relaxed);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn zernike_pupil_signal_f32(
    input: &[f32],
    indices: &[u32],
    reference: &[f32],
    normalization_divisor: &[f32],
    output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    signal(
        thread::index_1d(),
        input,
        indices,
        reference,
        normalization_divisor[0],
        output,
        &status[0],
    );
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn zernike_pupil_signal_incidence_flux_f32(
    input: &[f32],
    indices: &[u32],
    reference: &[f32],
    incidence_flux: &[f32],
    output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    mut normalization_divisor: DisjointSlice<f32>,
) {
    let d = incidence_flux[0];
    if let Some(divisor) = normalization_divisor.get_mut(thread::index_1d()) {
        *divisor = d;
    }
    signal(
        thread::index_1d(),
        input,
        indices,
        reference,
        d,
        output,
        &status[0],
    );
}

#[inline(always)]
fn signal(
    lane: thread::ThreadIndex<'_>,
    input: &[f32],
    indices: &[u32],
    reference: &[f32],
    d: f32,
    mut output: DisjointSlice<f32>,
    status: &DeviceAtomicU32,
) {
    let i = lane.get();
    // Every acquired coordinate participates in validation, including those
    // outside support. Input rejection takes priority over both other errors.
    if input.get(i).is_some_and(|pixel| !pixel.is_finite()) {
        status.fetch_min(NONFINITE_INPUT, AtomicOrdering::Relaxed);
        return;
    }
    let Some(signal) = output.get_mut(lane) else {
        return;
    };
    if !d.is_finite() {
        return;
    }
    if d <= f32::EPSILON {
        *signal = 0.0;
        return;
    }
    let index = indices[i] as usize;
    let value = div_rn_f32(input[index], d) - reference[index];
    if value.is_finite() {
        *signal = value;
    } else {
        status.fetch_min(NONFINITE_OUTPUT, AtomicOrdering::Relaxed);
    }
}
