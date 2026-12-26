use cuda_device::atomic::{AtomicOrdering, DeviceAtomicF64};
use cuda_device::cooperative_groups::{block_reduce, ops::Sum, this_thread_block};
use cuda_device::kernel;
use cuda_device::thread::{blockDim_x, blockIdx_x, blockIdx_y, gridDim_x, threadIdx_x};
use cuda_device::{DisjointSlice, SharedArray, launch_contract, thread};

#[inline(always)]
fn first_index() -> u64 {
    u64::from(blockIdx_x()) * u64::from(blockDim_x()) + u64::from(threadIdx_x())
}

#[inline(always)]
fn grid_stride() -> u64 {
    u64::from(gridDim_x()) * u64::from(blockDim_x())
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn calibrate_detector_pixels(
    raw: &[u16],
    flat: &[f32],
    background: &[f32],
    mut calibrated: DisjointSlice<f32>,
) {
    let index = thread::index_1d();
    let i = index.get();
    if let Some(output) = calibrated.get_mut(index)
        && i < raw.len()
        && i < flat.len()
        && i < background.len()
    {
        *output = calibrate_pixel(raw[i], flat[i], background[i]);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn calibrate_detector_block(
    raw: &[u16],
    flat: &[f32],
    background: &[f32],
    mut calibrated: DisjointSlice<f32>,
    offset: &[u64],
) {
    let index = thread::index_1d();
    let i = index.get();
    if let Some(output) = calibrated.get_mut(index)
        && i < raw.len()
        && !offset.is_empty()
        && let Some(detector) = i.checked_add(offset[0] as usize)
        && detector < flat.len()
        && detector < background.len()
    {
        *output = calibrate_pixel(raw[i], flat[detector], background[detector]);
    }
}

#[inline(always)]
pub(super) fn calibrate_pixel(raw: u16, flat: f32, background: f32) -> f32 {
    flat * (f32::from(raw) - background)
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn detector_pixel_validity(input: &[f32], mut validity: DisjointSlice<u8>) {
    let index = thread::index_1d();
    let i = index.get();
    if let Some(output) = validity.get_mut(index)
        && i < input.len()
    {
        *output = u8::from(input[i].is_finite());
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn select_detector_pixels(
    image: &[f32],
    selected_indices: &[u64],
    mut selected_pixels: DisjointSlice<f32>,
) {
    let index = thread::index_1d();
    let i = index.get();
    if let Some(output) = selected_pixels.get_mut(index)
        && i < selected_indices.len()
    {
        let source = selected_indices[i] as usize;
        if source < image.len() {
            *output = image[source];
        }
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn extract_detector_regions(
    image: &[f32],
    origins: &[u64],
    mut regions: DisjointSlice<f32>,
    row_stride: u64,
    region_columns: u64,
    pixels_per_region: u64,
) {
    let index = thread::index_1d();
    let i = index.get() as u64;
    let Some(output) = regions.get_mut(index) else {
        return;
    };
    if pixels_per_region == 0 || region_columns == 0 {
        return;
    }
    let region = (i / pixels_per_region) as usize;
    let pixel = i % pixels_per_region;
    let row = pixel / region_columns;
    let column = pixel % region_columns;
    if region < origins.len() {
        // The prepared plan ensures these offsets fit and each region lies in the image.
        let source = (origins[region] + row * row_stride + column) as usize;
        if source < image.len() {
            *output = image[source];
        }
    }
}

#[launch_contract(domain = 2, block = (256, 1, 1))]
#[kernel]
pub fn pyramid_pupil_flux(
    raw: &[u16],
    flux: &[DeviceAtomicF64],
    origin_0: u64,
    origin_1: u64,
    origin_2: u64,
    origin_3: u64,
    image_columns: u64,
    pupil_columns: u64,
    pupil_pixels: u64,
) {
    let pupil = blockIdx_y() as usize;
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
        sum += u64::from(raw[index as usize]);
        i += stride;
    }

    static mut WARP_TOTALS: SharedArray<u64, 8> = SharedArray::UNINIT;
    // All 256 lanes enter the reduction, with one scratch slot per warp.
    // The cooperative group is the only accessor of this block-local array.
    let block = this_thread_block();
    #[expect(
        unsafe_code,
        reason = "all lanes enter block_reduce with one exclusive shared slot per warp"
    )]
    let total = unsafe { block_reduce::<u64, Sum, 8>(&block, sum, &raw mut WARP_TOTALS) };
    if threadIdx_x() == 0 {
        // The plan bounds the total by 2^53. Every partial and the final sum
        // are exact in f64, regardless of inter-block atomic addition order.
        flux[pupil].fetch_add(total as f64, AtomicOrdering::Relaxed);
    }
}

// Output planes use column-major order. The detector reference and both
// weight maps use the same row-major convention as the CPU declaration.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn whiten_pyramid(
    raw: &[u16],
    calibration: &[f32],
    origins: &[u32],
    mut differences: DisjointSlice<f32>,
    width: u32,
    rows: u32,
    cols: u32,
) {
    let index = thread::index_1d();
    let i = index.get();
    let Some(output) = differences.get_mut(index) else {
        return;
    };
    let rows = rows as usize;
    let cols = cols as usize;
    let n = rows * cols;
    if n == 0 || origins.len() != 4 || calibration.len() != raw.len() + 2 * n + 1 {
        return;
    }
    let r = i % rows;
    let c = (i % n) / rows;
    let scale = calibration[raw.len() + 2 * n];
    let offset = r * width as usize + c;
    let mut pixels = [0.0f32; 4];
    for k in 0..4 {
        let p = origins[k] as usize + offset;
        if p >= raw.len() {
            return;
        }
        pixels[k] = (raw[p] as f32 - calibration[p]) * scale;
    }
    let [w, x, y, z] = pixels;
    let dx = w - y + x - z;
    let dy = w - x + y - z;
    let j = raw.len() + r * cols + c;
    let a = calibration[j];
    let b = calibration[j + n];
    *output = if i < n {
        a * dx + b * dy
    } else {
        b * dx + a * dy
    };
}
