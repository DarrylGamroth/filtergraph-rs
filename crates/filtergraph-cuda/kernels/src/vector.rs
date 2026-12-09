use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::float::fma_rn_f32;
use cuda_device::kernel;
use cuda_device::thread::{blockDim_x, blockIdx_x, gridDim_x, threadIdx_x};

const NONFINITE_INPUT: u32 = 1;
const NONFINITE_OUTPUT: u32 = 2;

// The host supplies live, aligned vector allocations of `extent` elements,
// checked one-dimensional launch geometry, and finite scales and offsets.
// The candidate output and status are disjoint from the inputs and each other.
// Status starts at u32::MAX. Input failures take precedence across all threads.

#[kernel]
pub unsafe fn vector_linear_combination_f32(
    left: u64,
    right: u64,
    candidate_output: u64,
    status: u64,
    extent: u32,
    left_scale: f32,
    right_scale: f32,
) {
    unsafe {
        combine(
            left,
            right,
            None,
            candidate_output,
            status,
            extent,
            left_scale,
            right_scale,
        );
    }
}

#[kernel]
pub unsafe fn vector_offset_f32(
    requested: u64,
    offset: u64,
    candidate_output: u64,
    status: u64,
    extent: u32,
) {
    let requested = requested as *const f32;
    let offset = offset as *const f32;
    let candidate_output = candidate_output as *mut f32;
    let mut index = blockIdx_x() * blockDim_x() + threadIdx_x();
    let stride = gridDim_x() * blockDim_x();
    let mut failure = u32::MAX;
    while index < extent {
        let i = index as usize;
        let requested = unsafe { requested.add(i).read() };
        let result = requested + unsafe { offset.add(i).read() };
        unsafe { candidate_output.add(i).write(result) };
        if !result.is_finite() {
            failure = failure.min(if requested.is_finite() {
                NONFINITE_OUTPUT
            } else {
                NONFINITE_INPUT
            });
        }
        index += stride;
    }
    unsafe { report_failure(status, failure) };
}

#[kernel]
pub unsafe fn vector_linear_combination_offset_f32(
    left: u64,
    right: u64,
    offset: u64,
    candidate_output: u64,
    status: u64,
    extent: u32,
    left_scale: f32,
    right_scale: f32,
) {
    unsafe {
        combine(
            left,
            right,
            Some(offset as *const f32),
            candidate_output,
            status,
            extent,
            left_scale,
            right_scale,
        );
    }
}

#[inline(always)]
unsafe fn combine(
    left: u64,
    right: u64,
    offset: Option<*const f32>,
    candidate_output: u64,
    status: u64,
    extent: u32,
    left_scale: f32,
    right_scale: f32,
) {
    let left = left as *const f32;
    let right = right as *const f32;
    let candidate_output = candidate_output as *mut f32;
    let mut index = blockIdx_x() * blockDim_x() + threadIdx_x();
    let stride = gridDim_x() * blockDim_x();
    let mut failure = u32::MAX;
    while index < extent {
        let i = index as usize;
        let left = unsafe { left.add(i).read() };
        let right = unsafe { right.add(i).read() };
        // Round the right product, then the FMA, then the optional offset add.
        let combination = fma_rn_f32(left_scale, left, right_scale * right);
        let result = match offset {
            Some(offset) => combination + unsafe { offset.add(i).read() },
            None => combination,
        };
        unsafe { candidate_output.add(i).write(result) };
        // Nonfinite operands remain nonfinite even with a zero scale. A finite
        // offset also cannot turn a nonfinite combination into a finite result.
        if !result.is_finite() {
            failure = failure.min(if left.is_finite() && right.is_finite() {
                NONFINITE_OUTPUT
            } else {
                NONFINITE_INPUT
            });
        }
        index += stride;
    }
    unsafe { report_failure(status, failure) };
}

#[inline(always)]
unsafe fn report_failure(status: u64, failure: u32) {
    if failure != u32::MAX {
        let status = unsafe { DeviceAtomicU32::from_ptr(status as *mut u32) };
        status.fetch_min(failure, AtomicOrdering::Relaxed);
    }
}
