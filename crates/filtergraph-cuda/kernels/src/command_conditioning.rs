use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::float::{add_rm_f32, add_rp_f32};
use cuda_device::kernel;
use cuda_device::thread::{blockDim_x, blockIdx_x, gridDim_x, threadIdx_x};

const NONFINITE_INPUT: u32 = 1;
const NONFINITE_OUTPUT: u32 = 2;

// The host supplies aligned vectors of `extent` elements, ordered finite
// bounds and, when enabled, nonnegative finite slew limits and finite previous
// commands within bounds. A zero slew or previous address disables slew.
// Candidate outputs and status are disjoint from the inputs and each other.
// Status starts at u32::MAX and gates output publication and slew state commit.
#[kernel]
pub unsafe fn command_conditioning_f32(
    requested: u64,
    lower: u64,
    upper: u64,
    slew: u64,
    previous: u64,
    demanded: u64,
    feedback: u64,
    status: u64,
    extent: u32,
) {
    let apply_slew = slew != 0 && previous != 0;
    let requested = requested as *const f32;
    let lower = lower as *const f32;
    let upper = upper as *const f32;
    let slew = slew as *const f32;
    let previous = previous as *const f32;
    let demanded = demanded as *mut f32;
    let feedback = feedback as *mut f32;
    let mut index = u64::from(blockIdx_x()) * u64::from(blockDim_x()) + u64::from(threadIdx_x());
    let stride = u64::from(gridDim_x()) * u64::from(blockDim_x());
    let mut failure = u32::MAX;
    while index < u64::from(extent) {
        let i = index as usize;
        let request = unsafe { requested.add(i).read() };
        if request.is_finite() {
            let lower = unsafe { lower.add(i).read() };
            let upper = unsafe { upper.add(i).read() };
            let target = clamp(request, lower, upper);
            let current = if apply_slew {
                let previous = unsafe { previous.add(i).read() };
                let limit = unsafe { slew.add(i).read() };
                move_toward(previous, target, limit)
            } else {
                target
            };
            let demand = clamp(current, lower, upper);
            let correction = request - demand;
            if current.is_finite() && correction.is_finite() {
                unsafe {
                    demanded.add(i).write(demand);
                    feedback.add(i).write(correction);
                }
            } else {
                failure = failure.min(NONFINITE_OUTPUT);
            }
        } else {
            failure = NONFINITE_INPUT;
        }
        index += stride;
    }
    if failure != u32::MAX {
        let status = unsafe { DeviceAtomicU32::from_ptr(status as *mut u32) };
        status.fetch_min(failure, AtomicOrdering::Relaxed);
    }
}

#[inline(always)]
fn clamp(value: f32, lower: f32, upper: f32) -> f32 {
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
fn move_toward(current: f32, target: f32, limit: f32) -> f32 {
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
