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
    let detector_indices = detector_indices as *const u32;
    let frame = frame as *mut u32;
    unsafe {
        scatter_block(
            detector_indices,
            block_elements,
            block_start,
            |index, _, destination| {
                frame.add(destination).write(block.add(index).read());
            },
        );
    }
}

#[kernel]
pub unsafe fn calibrate_and_assemble_detector_block(
    raw: u64,
    detector_indices: u64,
    frame: u64,
    block_elements: u64,
    block_start: u64,
    flat: u64,
    background: u64,
) {
    let raw = raw as *const u16;
    let frame = frame as *mut f32;
    let flat = flat as *const f32;
    let background = background as *const f32;
    unsafe {
        scatter_block(
            detector_indices as *const u32,
            block_elements,
            block_start,
            |index, packed, destination| {
                let value = super::detector::calibrate_pixel(
                    raw.add(index).read(),
                    flat.add(packed).read(),
                    background.add(packed).read(),
                );
                frame.add(destination).write(value);
            },
        );
    }
}

#[inline(always)]
unsafe fn scatter_block(
    detector_indices: *const u32,
    block_elements: u64,
    block_start: u64,
    store: impl Fn(usize, usize, usize),
) {
    let start = unsafe { (block_start as *const u64).read() };
    let mut index = u64::from(blockIdx_x()) * u64::from(blockDim_x()) + u64::from(threadIdx_x());
    let stride = u64::from(gridDim_x()) * u64::from(blockDim_x());
    while index < block_elements {
        // The admitted ordinal selects one complete block of the validated
        // mapping. Each sample maps to a distinct in-bounds detector element.
        unsafe {
            let packed = (start + index) as usize;
            let destination = detector_indices.add(packed).read() as usize;
            store(index as usize, packed, destination);
        }
        index += stride;
    }
}
