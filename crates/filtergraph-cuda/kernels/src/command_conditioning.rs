use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::float::{add_rm_f32, add_rp_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

const NONFINITE_INPUT: u32 = 1;
const NONFINITE_OUTPUT: u32 = 2;

// The host supplies ordered finite bounds and, when enabled, nonnegative finite
// slew limits and finite previous commands within bounds. Empty slew and
// previous slices disable slew. Status starts at u32::MAX and gates output
// publication and slew state commit.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn command_conditioning_f32(
    requested: &[f32],
    lower: &[f32],
    upper: &[f32],
    slew: &[f32],
    previous: &[f32],
    mut demanded: DisjointSlice<f32>,
    mut feedback: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let i = index.get();
    let Some(demanded) = demanded.get_mut(index) else {
        return;
    };
    let Some(feedback) = feedback.get_mut(thread::index_1d()) else {
        return;
    };
    if i >= requested.len() || i >= lower.len() || i >= upper.len() || status.is_empty() {
        return;
    }
    let request = requested[i];
    if !request.is_finite() {
        status[0].fetch_min(NONFINITE_INPUT, AtomicOrdering::Relaxed);
        return;
    }
    let lower = lower[i];
    let upper = upper[i];
    let target = clamp(request, lower, upper);
    let current = if !slew.is_empty() && !previous.is_empty() {
        if i >= slew.len() || i >= previous.len() {
            return;
        }
        move_toward(previous[i], target, slew[i])
    } else {
        target
    };
    let demand = clamp(current, lower, upper);
    let correction = request - demand;
    if current.is_finite() && correction.is_finite() {
        *demanded = demand;
        *feedback = correction;
    } else {
        status[0].fetch_min(NONFINITE_OUTPUT, AtomicOrdering::Relaxed);
    }
}

#[inline(always)]
pub(crate) fn clamp(value: f32, lower: f32, upper: f32) -> f32 {
    // Ordered comparisons preserve the value's sign when it equals a zero bound.
    if value < lower {
        lower
    } else if value > upper {
        upper
    } else {
        value
    }
}

#[inline(always)]
pub(crate) fn move_toward(current: f32, target: f32, limit: f32) -> f32 {
    if limit == 0.0 {
        return current;
    }
    // Round toward the previous command so the exact step never exceeds limit.
    if target > current {
        let limited = add_rm_f32(current, limit);
        if limited >= target {
            target
        } else if limited == 0.0 {
            // Round-down cancellation gives -0.0. The CPU's exact sum is +0.0.
            0.0
        } else {
            limited
        }
    } else if target < current {
        let limited = add_rp_f32(current, -limit);
        if limited <= target { target } else { limited }
    } else {
        current
    }
}
