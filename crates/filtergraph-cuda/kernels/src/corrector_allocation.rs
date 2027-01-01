use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32, DeviceAtomicU64};
use cuda_device::float::{add_rn_f32, fma_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

use crate::command_conditioning::{clamp, move_toward};

const NONFINITE_INPUT: u32 = 1;
const NONFINITE_OUTPUT: u32 = 2;

#[inline(always)]
fn project(
    input: &[f32],
    matrix: &[f32],
    columns: &[u32],
    extent: usize,
    row: usize,
    seed: f32,
    subtract: bool,
) -> f32 {
    let combine = |x, w: f32, sum| fma_rn_f32(if subtract { -w } else { w }, x, sum);
    if let Some(&column) = columns.get(row) {
        let j = column as usize;
        let value = combine(input[j], matrix[j * extent + row], seed);
        // An omitted zero term can change -0 into +0. Empty rows keep
        // the first coefficient and all demand entries are validated.
        if value.to_bits() != (-0.0_f32).to_bits() {
            return value;
        }
    }
    let mut sum = seed;
    for (column, &value) in input.iter().enumerate() {
        sum = combine(value, matrix[column * extent + row], sum);
    }
    sum
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn corrector_allocation_stage_f32(
    input: &[f32],
    projection: &[f32],
    columns: &[u32],
    coefficients: &[[f32; 5]],
    limits: &[[f32; 3]],
    previous_filter: &[u64],
    next_filter: &[DeviceAtomicU64],
    previous_current: &[f32],
    mut next_current: DisjointSlice<f32>,
    mut command: DisjointSlice<f32>,
    previous_counter: &[u64],
    mut next_counter: DisjointSlice<u64>,
    status: &[DeviceAtomicU32],
    period_lo: u32,
    period_hi: u32,
    validate_demand: u32,
) {
    let status = &status[0];
    let i = thread::index_1d().get();
    // The first launch covers the demand even when it is longer than the
    // corrector command. All input checks run before consulting frame status
    // so a later block can outrank a previously reported output overflow.
    if validate_demand != 0 && input.get(i).is_some_and(|value| !value.is_finite()) {
        status.fetch_min(NONFINITE_INPUT, Relaxed);
        return;
    }
    if status.load(Relaxed) != u32::MAX {
        return;
    }
    let Some(output) = command.get_mut(thread::index_1d()) else {
        return;
    };
    let extent = limits.len();
    let mut filtered = project(input, projection, columns, extent, i, 0.0, false);
    if !filtered.is_finite() {
        status.fetch_min(NONFINITE_OUTPUT, Relaxed);
        return;
    }

    // Each lane owns its filter section states in the unpublished buffer.
    for offset in (i..coefficients.len()).step_by(extent) {
        let [b0, b1, b2, a1, a2] = coefficients[offset];
        let previous = previous_filter[offset];
        let s1 = f32::from_bits(previous as u32);
        let s2 = f32::from_bits((previous >> 32) as u32);
        let value = fma_rn_f32(b0, filtered, s1);
        let next_s1 = add_rn_f32(fma_rn_f32(-a1, value, mul_rn_f32(b1, filtered)), s2);
        let next_s2 = fma_rn_f32(-a2, value, mul_rn_f32(b2, filtered));
        if !(value.is_finite() && next_s1.is_finite() && next_s2.is_finite()) {
            status.fetch_min(NONFINITE_OUTPUT, Relaxed);
            return;
        }
        let state = u64::from(next_s1.to_bits()) | (u64::from(next_s2.to_bits()) << 32);
        next_filter[offset].store(state, Relaxed);
        filtered = value;
    }

    let [lower, upper, slew] = limits[i];
    let previous = previous_current[i];
    let counter = previous_counter[0];
    let current = if counter == 0 {
        let target = clamp(filtered, lower, upper);
        let current = if slew >= 0.0 {
            move_toward(previous, target, slew)
        } else {
            target
        };
        if !(current.is_finite() && (filtered - current).is_finite()) {
            status.fetch_min(NONFINITE_OUTPUT, Relaxed);
            return;
        }
        current
    } else {
        previous
    };
    *output = current;
    if let Some(next) = next_current.get_mut(thread::index_1d()) {
        *next = current;
    }
    if let Some(next) = next_counter.get_mut(thread::index_1d()) {
        let period = u64::from(period_lo) | (u64::from(period_hi) << 32);
        *next = if counter == period - 1 {
            0
        } else {
            counter + 1
        };
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn corrector_allocation_residual_f32(
    initial_demand: &[f32],
    command: &[f32],
    realization: &[f32],
    columns: &[u32],
    mut residual: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let status = &status[0];
    if status.load(Relaxed) != u32::MAX {
        return;
    }
    let lane = thread::index_1d();
    let i = lane.get();
    let extent = residual.len();
    let Some(output) = residual.get_mut(lane) else {
        return;
    };
    let initial = initial_demand.get(i).copied().unwrap_or_else(|| *output);
    let value = project(command, realization, columns, extent, i, initial, true);
    if value.is_finite() {
        *output = value;
    } else {
        status.fetch_min(NONFINITE_OUTPUT, Relaxed);
    }
}
