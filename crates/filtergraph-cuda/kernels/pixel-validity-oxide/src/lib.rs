#![no_std]

use cuda_device::kernel;
use cuda_device::thread::{blockDim_x, blockIdx_x, gridDim_x, threadIdx_x};

/// Classify each input pixel by whether its value is finite.
///
/// # Safety
///
/// Launch with a one-dimensional grid and blocks of 256 threads. The input
/// address must cover `len` initialized `f32` pixels and be aligned for `f32`.
/// The output address must cover `len` writable bytes. Both device ranges must
/// be disjoint, remain valid until completion, and have no concurrent writes
/// or reads that conflict with this launch. Both sizes must fit in `isize`.
#[kernel]
pub unsafe fn detector_pixel_validity_oxide(input: u64, validity: u64, len: u64) {
    let input = input as *const f32;
    let validity = validity as *mut u8;
    let block_width = u64::from(blockDim_x());
    let mut i = u64::from(blockIdx_x()) * block_width + u64::from(threadIdx_x());
    let stride = u64::from(gridDim_x()) * block_width;

    while i < len {
        // The caller supplies storage for len elements. Each thread owns one
        // residue class modulo stride, so output bytes are written once.
        unsafe {
            let pixel = input.add(i as usize).read();
            validity.add(i as usize).write(u8::from(pixel.is_finite()));
        }
        i += stride;
    }
}
