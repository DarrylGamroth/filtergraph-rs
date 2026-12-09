use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

const REFERENCE_NONFINITE_INPUT: u32 = 0;
const REFERENCE_NONFINITE_OUTPUT: u32 = 1;
const FUSED_REFERENCE_NONFINITE_OUTPUT: u32 = 0x8000_0000;

// The host caps the mode count so both optical errors for every mode rank below
// the fused reference error. The atomic minimum reproduces CPU mode order.
#[inline(always)]
fn apply_optical_gain(residual: f32, reciprocal: f32, mode: usize) -> Result<f32, u32> {
    let rank = 2 * mode as u32;
    if !residual.is_finite() {
        return Err(rank);
    }
    let corrected = mul_rn_f32(residual, reciprocal);
    if !corrected.is_finite() {
        return Err(rank + 1);
    }
    Ok(corrected)
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn optical_gain_correction_f32(
    residual: &[f32],
    reciprocal: &[f32],
    mut corrected: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let mode = index.get();
    let Some(corrected) = corrected.get_mut(index) else {
        return;
    };
    if mode >= residual.len() || mode >= reciprocal.len() || status.is_empty() {
        return;
    }
    match apply_optical_gain(residual[mode], reciprocal[mode], mode) {
        Ok(value) => *corrected = value,
        Err(rank) => {
            status[0].fetch_min(rank, AtomicOrdering::Relaxed);
        }
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn physical_offset_reference_f32(
    residual: &[f32],
    correction: &[f32],
    mut compensated: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let mode = index.get();
    let Some(compensated) = compensated.get_mut(index) else {
        return;
    };
    if mode >= residual.len() || mode >= correction.len() || status.is_empty() {
        return;
    }
    let residual = residual[mode];
    if !residual.is_finite() {
        status[0].fetch_min(REFERENCE_NONFINITE_INPUT, AtomicOrdering::Relaxed);
        return;
    }
    let value = add_rn_f32(residual, correction[mode]);
    if value.is_finite() {
        *compensated = value;
    } else {
        status[0].fetch_min(REFERENCE_NONFINITE_OUTPUT, AtomicOrdering::Relaxed);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn optical_gain_physical_offset_reference_f32(
    residual: &[f32],
    reciprocal: &[f32],
    correction: &[f32],
    mut compensated: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let mode = index.get();
    let Some(compensated) = compensated.get_mut(index) else {
        return;
    };
    if mode >= residual.len()
        || mode >= reciprocal.len()
        || mode >= correction.len()
        || status.is_empty()
    {
        return;
    }
    let corrected = match apply_optical_gain(residual[mode], reciprocal[mode], mode) {
        Ok(value) => value,
        Err(rank) => {
            status[0].fetch_min(rank, AtomicOrdering::Relaxed);
            return;
        }
    };
    let value = add_rn_f32(corrected, correction[mode]);
    if value.is_finite() {
        *compensated = value;
    } else {
        status[0].fetch_min(FUSED_REFERENCE_NONFINITE_OUTPUT, AtomicOrdering::Relaxed);
    }
}
