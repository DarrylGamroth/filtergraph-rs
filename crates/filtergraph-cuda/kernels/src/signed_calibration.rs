use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::kernel;
use cuda_device::thread::{blockDim_x, blockIdx_x, gridDim_x, threadIdx_x};

#[kernel]
pub unsafe fn calibrate_signed_pixels(
    raw: u64,
    flat: u64,
    background: u64,
    calibrated: u64,
    len: u32,
    rows: u32,
    columns: u32,
) {
    let raw = raw as *const f32;
    let flat = flat as *const f32;
    let background = background as *const f32;
    let calibrated = calibrated as *mut f32;
    // The host supplies four disjoint allocations for len pixels. The last
    // word of the output allocation holds a status initialized to u32::MAX.
    let status = unsafe { calibrated.add(len as usize).cast::<u32>() };
    let mut index = blockIdx_x() * blockDim_x() + threadIdx_x();
    let stride = gridDim_x() * blockDim_x();
    let mut failure = u32::MAX;
    while index < len {
        let i = index as usize;
        let value = unsafe { raw.add(i).read() };
        let offset = unsafe { background.add(i).read() };
        let gain = unsafe { flat.add(i).read() };
        let result = gain * (value - offset);
        unsafe { calibrated.add(i).write(result) };
        let finite_input = value.is_finite();
        if !finite_input || !result.is_finite() {
            // Storage is row-major. Error precedence follows the logical
            // column-major order, with an input failure first at each pixel.
            // The maximum Float32 byte extent leaves room for the low bit.
            let column_major = index % columns * rows + index / columns;
            failure = failure.min(2 * column_major + u32::from(finite_input));
        }
        index += stride;
    }
    if failure != u32::MAX {
        let status = unsafe { DeviceAtomicU32::from_ptr(status) };
        status.fetch_min(failure, AtomicOrdering::Relaxed);
    }
}
