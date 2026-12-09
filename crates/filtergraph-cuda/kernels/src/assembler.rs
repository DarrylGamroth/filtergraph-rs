use cuda_device::kernel;
use cuda_device::thread::{blockDim_x, blockIdx_x, gridDim_x, threadIdx_x};

#[kernel]
pub unsafe fn assemble_detector_frame_block(
    block: u64,
    detector_indices: u64,
    frame: u64,
    block_elements: u64,
    block_start: u64,
) {
    // Treat detector values as binary32 encodings so all bits survive assembly.
    let block = block as *const u32;
    let detector_indices = detector_indices as *const u64;
    let frame = frame as *mut u32;
    let start = unsafe { (block_start as *const u64).read() };
    let mut index = u64::from(blockIdx_x()) * u64::from(blockDim_x()) + u64::from(threadIdx_x());
    let stride = u64::from(gridDim_x()) * u64::from(blockDim_x());
    while index < block_elements {
        // The admitted ordinal selects one complete block of the validated
        // mapping. Each sample maps to a distinct in-bounds detector element.
        unsafe {
            let destination = detector_indices.add((start + index) as usize).read();
            frame
                .add(destination as usize)
                .write(block.add(index as usize).read());
        }
        index += stride;
    }
}
