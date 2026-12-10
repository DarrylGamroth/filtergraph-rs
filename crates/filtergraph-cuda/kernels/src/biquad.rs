use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32, DeviceAtomicU64};
use cuda_device::float::{add_rn_f32, fma_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

const NONFINITE_INPUT: u32 = 1;
const NONFINITE_OUTPUT: u32 = 2;

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn biquad_cascade_f32(
    input: &[f32],
    coefficients: &[f32],
    previous: &[u64],
    state: &[DeviceAtomicU64],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    section_count: u32,
    coefficient_sets: u32,
) {
    let lane = thread::index_1d();
    let mode = lane.get();
    let Some(output) = output.get_mut(lane) else {
        return;
    };
    let mut value = input[mode];
    if !value.is_finite() {
        status[0].fetch_min(NONFINITE_INPUT, Relaxed);
        return;
    }

    let sets = coefficient_sets as usize;
    let set = if sets == 1 { 0 } else { mode };
    for section in 0..section_count as usize {
        let i = section * input.len() + mode;
        let previous = if previous.is_empty() { 0 } else { previous[i] };
        let s1 = f32::from_bits(previous as u32);
        let s2 = f32::from_bits((previous >> 32) as u32);
        let start = (section * 5 * sets) + set;
        let b0 = coefficients[start];
        let b1 = coefficients[start + sets];
        let b2 = coefficients[start + 2 * sets];
        let a1 = coefficients[start + 3 * sets];
        let a2 = coefficients[start + 4 * sets];

        let y = fma_rn_f32(b0, value, s1);
        let next_s1 = add_rn_f32(fma_rn_f32(-a1, y, mul_rn_f32(b1, value)), s2);
        let next_s2 = fma_rn_f32(-a2, y, mul_rn_f32(b2, value));
        if !(y.is_finite() && next_s1.is_finite() && next_s2.is_finite()) {
            status[0].fetch_min(NONFINITE_OUTPUT, Relaxed);
            return;
        }
        // Each mode owns one pair of state coordinates in every section.
        let pair = u64::from(next_s1.to_bits()) | (u64::from(next_s2.to_bits()) << 32);
        state[i].store(pair, Relaxed);
        value = y;
    }
    *output = value;
}
