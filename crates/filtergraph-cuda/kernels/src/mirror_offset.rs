use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::kernel;
use cuda_device::thread::{blockDim_x, blockIdx_x, gridDim_x, threadIdx_x};

const SECOND_STAGE: u32 = 1 << 31;

// The host supplies live, aligned vectors of at most 2^30 - 1 elements, with
// finite prepared offsets. The candidate output and status are disjoint from
// the inputs and each other. Status starts at u32::MAX. The lowest failure rank
// wins, ordered by stage, then actuator, then input before output.

#[kernel]
pub unsafe fn pdm_system_flat_f32(
    requested: u64,
    system_flat: u64,
    candidate_output: u64,
    status: u64,
    extent: u32,
) {
    unsafe {
        apply_offsets(
            requested,
            Some(system_flat as *const f32),
            None,
            candidate_output,
            status,
            extent,
        );
    }
}

#[kernel]
pub unsafe fn pdm_engineering_offset_f32(
    requested: u64,
    engineering_offset: u64,
    candidate_output: u64,
    status: u64,
    extent: u32,
) {
    unsafe {
        apply_offsets(
            requested,
            None,
            Some(engineering_offset as *const f32),
            candidate_output,
            status,
            extent,
        );
    }
}

#[kernel]
pub unsafe fn pdm_system_flat_engineering_offset_f32(
    requested: u64,
    system_flat: u64,
    engineering_offset: u64,
    candidate_output: u64,
    status: u64,
    extent: u32,
) {
    unsafe {
        apply_offsets(
            requested,
            Some(system_flat as *const f32),
            Some(engineering_offset as *const f32),
            candidate_output,
            status,
            extent,
        );
    }
}

#[inline(always)]
unsafe fn apply_offsets(
    requested: u64,
    system_flat: Option<*const f32>,
    engineering_offset: Option<*const f32>,
    candidate_output: u64,
    status: u64,
    extent: u32,
) {
    let requested = requested as *const f32;
    let candidate_output = candidate_output as *mut f32;
    let engineering_stage = if system_flat.is_some() {
        SECOND_STAGE
    } else {
        0
    };
    let mut index = u64::from(blockIdx_x()) * u64::from(blockDim_x()) + u64::from(threadIdx_x());
    let stride = u64::from(gridDim_x()) * u64::from(blockDim_x());
    let mut failure = u32::MAX;
    while index < u64::from(extent) {
        let i = index as usize;
        let actuator_rank = 2 * index as u32;
        let requested = unsafe { requested.add(i).read() };
        let with_system_flat = match system_flat {
            Some(system_flat) => requested + unsafe { system_flat.add(i).read() },
            None => requested,
        };
        if !with_system_flat.is_finite() {
            failure = failure.min(actuator_rank + u32::from(requested.is_finite()));
        } else {
            let result = match engineering_offset {
                Some(engineering_offset) => {
                    let offset = unsafe { engineering_offset.add(i).read() };
                    // Preserve the request's sign for either encoding of zero.
                    if offset == 0.0 {
                        with_system_flat
                    } else {
                        with_system_flat + offset
                    }
                }
                None => with_system_flat,
            };
            if result.is_finite() {
                unsafe { candidate_output.add(i).write(result) };
            } else {
                failure = failure.min(engineering_stage | (actuator_rank + 1));
            }
        }
        index += stride;
    }
    if failure != u32::MAX {
        let status = unsafe { DeviceAtomicU32::from_ptr(status as *mut u32) };
        status.fetch_min(failure, AtomicOrdering::Relaxed);
    }
}
