use cuda_device::float::div_rn_f32;
use cuda_device::thread::{blockDim_x, sync_threads, threadIdx_x};
use cuda_device::{kernel, ptx_asm};

#[inline(always)]
fn sync_threads_or(value: bool) -> bool {
    let result: u32;
    // The pinned backend has no block-wide OR intrinsic. Both call sites
    // bring the entire block to this barrier with their per-thread predicate.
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

#[kernel]
pub unsafe fn normalize_pyramid_pupils(
    input: u64,
    indirect: i32,
    full: u64,
    full_len: u32,
    selected: u64,
    selected_len: u32,
    mean_scale: f32,
    previous_gain: u64,
    pixels: u64,
    mean_output: u64,
    status: u64,
) {
    // The launch supplies either an image address or the device port table.
    let image = if indirect != 0 {
        unsafe { (input as *const u64).read() as *const f32 }
    } else {
        input as *const f32
    };
    let full = full as *const u32;
    let selected = selected as *const u32;
    let previous_gain = previous_gain as *mut f32;
    let pixels = pixels as *mut f32;
    let mean_output = mean_output as *mut f32;
    let status = status as *mut i32;
    let lane = threadIdx_x();
    let stride = blockDim_x();
    let gain = unsafe { previous_gain.read() };
    let mut invalid_pixel = false;
    let mut i = lane;
    while i < selected_len {
        // The plan validates the index list and every indexed image pixel.
        let pixel = unsafe { image.add(selected.add(i as usize).read() as usize).read() };
        invalid_pixel |= !(gain * pixel).is_finite();
        i += stride;
    }

    let mut mean = 0.0;
    let mut candidate = 0.0;
    if lane == 0 {
        // Match the CPU's pupil-major accumulation order. An intermediate
        // overflow rejects the frame even if later values could cancel it.
        let mut sum = 0.0;
        let mut i = 0;
        while i < full_len {
            sum += unsafe { image.add(full.add(i as usize).read() as usize).read() };
            if !sum.is_finite() {
                break;
            }
            i += 1;
        }
        mean = sum * mean_scale;
        if mean > 0.0 {
            candidate = div_rn_f32(1.0, mean);
        }
    }

    let invalid_selection = sync_threads_or(invalid_pixel);
    if lane == 0 {
        // Lane zero commits the status and valid next state after every lane
        // has read the previous gain and finished checking the selection.
        unsafe {
            if !mean.is_finite() || !candidate.is_finite() || invalid_selection {
                status.write(1);
            } else {
                status.write(0);
                mean_output.write(mean);
                previous_gain.write(candidate);
            }
        }
    }
    sync_threads();

    if unsafe { status.read() } == 0 {
        let mut i = lane;
        while i < selected_len {
            // Each lane writes distinct checked pixels using the old gain.
            unsafe {
                let pixel = image.add(selected.add(i as usize).read() as usize).read();
                pixels.add(i as usize).write(gain * pixel);
            }
            i += stride;
        }
    }
}

#[kernel]
pub unsafe fn publish_pyramid_outputs(
    ports: u64,
    pixels: u64,
    pixels_len: u32,
    mean: u64,
    reconstructed: u64,
    reconstructed_len: u32,
    status: u64,
) {
    let ports = ports as *const u64;
    let pixels = pixels as *const f32;
    let mean = mean as *const f32;
    let reconstructed = reconstructed as *const f32;
    let status = status as *mut i32;
    // The previous kernel initializes the status before publication starts.
    if unsafe { status.read() } != 0 {
        return;
    }
    let lane = threadIdx_x();
    let stride = blockDim_x();
    let mut invalid = false;
    let mut i = lane;
    while i < reconstructed_len {
        invalid |= !unsafe { reconstructed.add(i as usize).read() }.is_finite();
        i += stride;
    }
    if sync_threads_or(invalid) {
        if lane == 0 {
            unsafe { status.write(2) };
        }
        return;
    }

    // The four-entry table is [image, pixels, mean, reconstructed]. The
    // corresponding internal sources may alias these destinations exactly
    // during warm-up, and there is one writer for each element.
    unsafe {
        let pixels_output = ports.add(1).read() as *mut f32;
        let mean_output = ports.add(2).read() as *mut f32;
        let reconstructed_output = ports.add(3).read() as *mut f32;
        let mut i = lane;
        while i < pixels_len {
            pixels_output
                .add(i as usize)
                .write(pixels.add(i as usize).read());
            i += stride;
        }
        let mut i = lane;
        while i < reconstructed_len {
            reconstructed_output
                .add(i as usize)
                .write(reconstructed.add(i as usize).read());
            i += stride;
        }
        if lane == 0 {
            mean_output.write(mean.read());
        }
    }
}
