use cuda_device::atomic::{AtomicOrdering, DeviceAtomicF64};
use cuda_device::thread::{
    blockDim_x, blockIdx_x, blockIdx_y, gridDim_x, sync_threads, threadIdx_x,
};
use cuda_device::{DynamicSharedArray, kernel};

#[inline(always)]
fn first_index() -> u64 {
    u64::from(blockIdx_x()) * u64::from(blockDim_x()) + u64::from(threadIdx_x())
}

#[inline(always)]
fn grid_stride() -> u64 {
    u64::from(gridDim_x()) * u64::from(blockDim_x())
}

// Device addresses in kernel arguments are scalar CUDA Driver API slots. All
// referenced allocations must be live, aligned, and valid through completion.
// Each grid-stride thread owns its output indices. The host supplies disjoint
// inputs and outputs, allocation sizes that fit in isize, and checked geometry.

#[kernel]
pub unsafe fn calibrate_detector_pixels(
    raw: u64,
    flat: u64,
    background: u64,
    calibrated: u64,
    len: u64,
) {
    unsafe { calibrate_pixels(raw, flat, background, calibrated, len, 0) };
}

#[kernel]
pub unsafe fn calibrate_detector_block(
    raw: u64,
    flat: u64,
    background: u64,
    calibrated: u64,
    len: u64,
    offset: u64,
) {
    // The capture stream uploads one validated element offset before the kernel.
    let offset = unsafe { (offset as *const u64).read() } as usize;
    unsafe { calibrate_pixels(raw, flat, background, calibrated, len, offset) };
}

#[inline(always)]
unsafe fn calibrate_pixels(
    raw: u64,
    flat: u64,
    background: u64,
    calibrated: u64,
    len: u64,
    offset: usize,
) {
    let raw = raw as *const u16;
    let flat = flat as *const f32;
    let background = background as *const f32;
    let calibrated = calibrated as *mut f32;
    let mut i = first_index();
    let stride = grid_stride();
    while i < len {
        let index = i as usize;
        let detector = offset + index;
        // The host bounds the calibration window and the two block buffers.
        unsafe {
            let value = calibrate_pixel(
                raw.add(index).read(),
                flat.add(detector).read(),
                background.add(detector).read(),
            );
            calibrated.add(index).write(value);
        }
        i += stride;
    }
}

#[inline(always)]
pub(super) fn calibrate_pixel(raw: u16, flat: f32, background: f32) -> f32 {
    flat * (f32::from(raw) - background)
}

#[kernel]
pub unsafe fn detector_pixel_validity(input: u64, validity: u64, len: u64) {
    let input = input as *const f32;
    let validity = validity as *mut u8;
    let mut i = first_index();
    let stride = grid_stride();
    while i < len {
        // The input and output cover len pixels and len bytes, respectively.
        unsafe {
            let pixel = input.add(i as usize).read();
            validity.add(i as usize).write(u8::from(pixel.is_finite()));
        }
        i += stride;
    }
}

#[kernel]
pub unsafe fn select_detector_pixels(
    image: u64,
    selected_indices: u64,
    selected_pixels: u64,
    len: u64,
) {
    let image = image as *const f32;
    let selected_indices = selected_indices as *const u64;
    let selected_pixels = selected_pixels as *mut f32;
    let mut i = first_index();
    let stride = grid_stride();
    while i < len {
        // The plan supplies len checked image indices and len output pixels.
        unsafe {
            let index = selected_indices.add(i as usize).read();
            selected_pixels
                .add(i as usize)
                .write(image.add(index as usize).read());
        }
        i += stride;
    }
}

#[kernel]
pub unsafe fn extract_detector_regions(
    image: u64,
    origins: u64,
    regions: u64,
    len: u64,
    row_stride: u64,
    region_columns: u64,
    pixels_per_region: u64,
) {
    let image = image as *const f32;
    let origins = origins as *const u64;
    let regions = regions as *mut f32;
    let mut i = first_index();
    let stride = grid_stride();
    while i < len {
        let region = i / pixels_per_region;
        let pixel = i % pixels_per_region;
        let row = pixel / region_columns;
        let column = pixel % region_columns;
        // The plan validates each region and bounds its last image index.
        unsafe {
            let index = origins.add(region as usize).read() + row * row_stride + column;
            regions
                .add(i as usize)
                .write(image.add(index as usize).read());
        }
        i += stride;
    }
}

#[kernel]
pub unsafe fn pyramid_pupil_flux(
    raw: u64,
    flux: u64,
    origin_0: u64,
    origin_1: u64,
    origin_2: u64,
    origin_3: u64,
    image_columns: u64,
    pupil_columns: u64,
    pupil_pixels: u64,
) {
    let raw = raw as *const u16;
    let flux = flux as *mut f64;
    let pupil = blockIdx_y();
    let lane = threadIdx_x() as usize;
    let origin = match pupil {
        0 => origin_0,
        1 => origin_1,
        2 => origin_2,
        _ => origin_3,
    };
    let mut sum = 0_u64;
    let mut i = first_index();
    let stride = grid_stride();
    while i < pupil_pixels {
        let index = origin + (i / pupil_columns) * image_columns + i % pupil_columns;
        // The plan validates all four pupil regions within the raw image.
        sum += u64::from(unsafe { raw.add(index as usize).read() });
        i += stride;
    }

    // The host launches 256 lanes with 256 u64s of dynamic shared memory.
    // Each stage writes distinct lanes, then all lanes rendezvous before reuse.
    let partial = DynamicSharedArray::<u64>::get();
    unsafe { partial.add(lane).write(sum) };
    sync_threads();
    let mut width = blockDim_x() as usize / 2;
    while width > 0 {
        if lane < width {
            unsafe {
                let left = partial.add(lane);
                let right = partial.add(lane + width);
                left.write(left.read() + right.read());
            }
        }
        sync_threads();
        width /= 2;
    }
    if lane == 0 {
        // The plan bounds each total by 2^53. All partial sums are exact in
        // f64, including when different blocks add them in different orders.
        unsafe {
            let output = DeviceAtomicF64::from_ptr(flux.add(pupil as usize));
            output.fetch_add(partial.read() as f64, AtomicOrdering::Relaxed);
        }
    }
}
