use cuda_device::atomic::{AtomicOrdering, DeviceAtomicF32, DeviceAtomicI32};
use cuda_device::float::div_rn_f32;
use cuda_device::thread::{blockDim_x, blockIdx_x, sync_threads, threadIdx_x};
use cuda_device::{kernel, launch_contract, ptx_asm};

#[expect(
    unsafe_code,
    reason = "the pinned API exposes the CTA-wide barrier vote through PTX"
)]
#[inline(always)]
fn sync_threads_or(value: bool) -> bool {
    let result: u32;
    // The pinned backend exposes warp-wide voting but has no block-wide OR.
    // All lanes in the one-block launch reach this barrier.
    unsafe {
        ptx_asm!(
            "{ .reg .pred p; setp.ne.u32 p, %1, 0; bar.red.or.pred p, 0, p; selp.u32 %0, 1, 0, p; }",
            out("=r") result,
            in("r") u32::from(value),
            clobber("memory"),
        );
    }
    result != 0
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn normalize_pyramid_pupils(
    image: &[f32],
    full: &[u32],
    selected: &[u32],
    mean_scale: f32,
    previous_gain: &[DeviceAtomicF32],
    pixels: &[DeviceAtomicF32],
    mean_output: &[DeviceAtomicF32],
    status: &[DeviceAtomicI32],
) {
    if blockIdx_x() != 0 {
        return;
    }
    normalize(
        image,
        full,
        selected,
        mean_scale,
        previous_gain,
        pixels,
        mean_output,
        status,
    );
}

/// Normalize the image named by the replay descriptor.
/// # Safety
/// The first port must cover a live, aligned image of `image_len` initialized
/// elements disjoint from the replay state and outputs. Launch exactly one block.
#[expect(
    unsafe_code,
    reason = "the caller owns the readable image named by the replay descriptor"
)]
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub unsafe fn normalize_device_pyramid_pupils(
    image_len: usize,
    ports: &[u64],
    full: &[u32],
    selected: &[u32],
    mean_scale: f32,
    previous_gain: &[DeviceAtomicF32],
    pixels: &[DeviceAtomicF32],
    mean_output: &[DeviceAtomicF32],
    status: &[DeviceAtomicI32],
) {
    if blockIdx_x() != 0 {
        return;
    }
    // The retained replay descriptor supplies an aligned readable image of
    // image_len elements, disjoint from the prepared outputs and state.
    let image = unsafe { core::slice::from_raw_parts(ports[0] as *const f32, image_len) };
    normalize(
        image,
        full,
        selected,
        mean_scale,
        previous_gain,
        pixels,
        mean_output,
        status,
    );
}

#[inline(always)]
fn normalize(
    image: &[f32],
    full: &[u32],
    selected: &[u32],
    mean_scale: f32,
    previous_gain: &[DeviceAtomicF32],
    pixels: &[DeviceAtomicF32],
    mean_output: &[DeviceAtomicF32],
    status: &[DeviceAtomicI32],
) {
    let lane = threadIdx_x() as usize;
    let stride = blockDim_x() as usize;
    let gain = previous_gain[0].load(AtomicOrdering::Relaxed);
    let mut invalid_pixel = false;
    let mut i = lane;
    while i < selected.len() {
        invalid_pixel |= !(gain * image[selected[i] as usize]).is_finite();
        i += stride;
    }

    let mut mean = 0.0;
    let mut candidate = 0.0;
    if lane == 0 {
        // Follow the CPU's pupil-major accumulation order and reject any
        // intermediate overflow.
        let mut sum = 0.0;
        for &index in full {
            sum += image[index as usize];
            if !sum.is_finite() {
                break;
            }
        }
        mean = sum * mean_scale;
        if mean > 0.0 {
            candidate = div_rn_f32(1.0, mean);
        }
    }

    let invalid_selection = sync_threads_or(invalid_pixel);
    if lane == 0 {
        // All lanes have finished reading the previous gain.
        if !mean.is_finite() || !candidate.is_finite() || invalid_selection {
            status[0].store(1, AtomicOrdering::Relaxed);
        } else {
            status[0].store(0, AtomicOrdering::Relaxed);
            mean_output[0].store(mean, AtomicOrdering::Relaxed);
            previous_gain[0].store(candidate, AtomicOrdering::Relaxed);
        }
    }
    sync_threads();

    if status[0].load(AtomicOrdering::Relaxed) == 0 {
        let mut i = lane;
        while i < selected.len() && i < pixels.len() {
            pixels[i].store(gain * image[selected[i] as usize], AtomicOrdering::Relaxed);
            i += stride;
        }
    }
}

/// Publish the validated scratch vectors through the replay descriptor.
/// # Safety
/// Ports 1 to 3 must cover live, aligned destinations for the pixel, mean and
/// reconstructed slices. Each destination must be exclusive and disjoint
/// from the source slices and other destinations, or exactly its own source
/// address for warm-up. Launch exactly one block.
#[expect(
    unsafe_code,
    reason = "the caller owns the writable destinations named by the replay descriptor"
)]
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub unsafe fn publish_pyramid_outputs(
    ports: &[u64],
    pixels: &[f32],
    mean: &[f32],
    reconstructed: &[f32],
    status: &[DeviceAtomicI32],
) {
    if blockIdx_x() != 0 {
        return;
    }
    // Normalization initializes the status before publication starts.
    if status[0].load(AtomicOrdering::Relaxed) != 0 {
        return;
    }
    let lane = threadIdx_x() as usize;
    let stride = blockDim_x() as usize;
    let mut invalid = false;
    let mut i = lane;
    while i < reconstructed.len() {
        invalid |= !reconstructed[i].is_finite();
        i += stride;
    }
    if sync_threads_or(invalid) {
        if lane == 0 {
            status[0].store(2, AtomicOrdering::Relaxed);
        }
        return;
    }

    // External outputs are disjoint from all sources and may be uninitialized.
    // Warm-up points each destination at its corresponding already-filled source.
    unsafe {
        publish(pixels, ports[1], lane, stride);
        publish(mean, ports[2], lane, stride);
        publish(reconstructed, ports[3], lane, stride);
    }
}

#[expect(
    unsafe_code,
    reason = "each lane initializes its disjoint elements of the external destination"
)]
#[inline(always)]
unsafe fn publish(source: &[f32], address: u64, lane: usize, stride: usize) {
    let destination = address as *mut f32;
    if core::ptr::eq(source.as_ptr(), destination) {
        return;
    }
    let mut i = lane;
    while i < source.len() {
        // The replay contract supplies exclusive destination storage, which
        // may be uninitialized. Each element belongs to i modulo stride.
        unsafe { destination.add(i).write(source[i]) };
        i += stride;
    }
}
