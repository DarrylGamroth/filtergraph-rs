use cuda_device::atomic::{AtomicOrdering, DeviceAtomicF32, DeviceAtomicI32};
use cuda_device::float::{add_rn_f32, add_rn_f64, div_rn_f32, div_rn_f64, mul_rn_f32};
use cuda_device::thread::{blockDim_x, blockIdx_x, sync_threads, threadIdx_x};
use cuda_device::{SharedArray, kernel, launch_contract, ptx_asm, warp};

const LANES: usize = 256;
const INVALID_PUPIL: i32 = 1;
// Status 2 is used by reconstruction. Negative values encode output indices.
const INSUFFICIENT_FLUX: i32 = 3;
const NONFINITE_MEAN: i32 = 4;
const NONFINITE_GAIN: i32 = 5;
const NONFINITE_INPUT_BASE: i32 = 6;

#[expect(
    unsafe_code,
    reason = "the pinned API exposes the CTA-wide barrier vote through PTX"
)]
#[inline(always)]
fn sync_threads_or(value: bool) -> bool {
    let result: u32;
    // The pinned backend exposes warp-wide voting but has no block-wide OR.
    // All lanes of the participating block reach this barrier.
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

pub(crate) struct ParallelPupilMean {
    pub(crate) value: f32,
    pub(crate) check_ordered: bool,
}

#[inline(always)]
pub(crate) fn parallel_pupil_mean(
    count: usize,
    mean_scale: f32,
    sample: impl Fn(usize) -> f32,
) -> ParallelPupilMean {
    let lane = threadIdx_x() as usize;
    // A conservative magnitude bound selects frames that need the ordered
    // FP32 prefix checks. Cancellation alone never requests that pass.
    let bound = mul_rn_f32(mul_rn_f32(f32::MAX, mean_scale), 0.5);
    let mut partial = 0.0;
    let mut check_ordered = false;
    let mut i = lane;
    while i < count {
        let value = sample(i);
        check_ordered |= !value.is_finite() || value.abs() >= bound;
        partial = add_rn_f64(partial, f64::from(value));
        i += LANES;
    }

    reduce_pupil_mean(partial, count, check_ordered)
}

// All 256 threads take part. Lane zero receives the rounded mean.
#[expect(
    unsafe_code,
    reason = "cross-warp reduction requires block-local shared memory"
)]
#[inline(always)]
pub(crate) fn reduce_pupil_mean(
    mut partial: f64,
    count: usize,
    check_ordered: bool,
) -> ParallelPupilMean {
    let lane = threadIdx_x() as usize;
    static mut PARTIALS: SharedArray<f64, LANES> = SharedArray::UNINIT;
    // Every lane initializes its own slot before the CTA-wide vote, which
    // is also the barrier before reading the other lanes' slots.
    let values = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PARTIALS) };
    unsafe { values.add(lane).write(partial) };
    let check_ordered = sync_threads_or(check_ordered);

    for stride in [128, 64] {
        if lane < stride {
            // The preceding barrier makes the upper half visible. Each lane
            // owns one destination and no lane writes the upper half.
            partial = add_rn_f64(partial, unsafe { values.add(lane + stride).read() });
            unsafe { values.add(lane).write(partial) };
        }
        sync_threads();
    }
    let mut value = 0.0;
    if lane < 32 {
        // The last cross-warp read follows the barrier. The entire first
        // warp performs each remaining stage using the same halving tree.
        partial = add_rn_f64(partial, unsafe { values.add(lane + 32).read() });
        for stride in [16, 8, 4, 2, 1] {
            partial = add_rn_f64(partial, warp::shuffle_down_f64(partial, stride));
        }
        if lane == 0 {
            value = div_rn_f64(partial, count as f64) as f32;
        }
    }
    ParallelPupilMean {
        value,
        check_ordered,
    }
}

pub(crate) enum OrderedPupilSumError {
    NonFiniteInput(usize),
    NonFiniteMean,
}

#[inline(always)]
pub(crate) fn ordered_pupil_sum(
    range: core::ops::Range<usize>,
    mut sum: f32,
    sample: impl Fn(usize) -> f32,
) -> Result<f32, OrderedPupilSumError> {
    for i in range {
        let value = sample(i);
        if !value.is_finite() {
            return Err(OrderedPupilSumError::NonFiniteInput(i));
        }
        sum = add_rn_f32(sum, value);
        if !sum.is_finite() {
            return Err(OrderedPupilSumError::NonFiniteMean);
        }
    }
    Ok(sum)
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn normalize_pyramid_pupils(
    image: &[f32],
    full: &[u32],
    selected: &[u32],
    mean_scale: f32,
    parallel_sum: u32,
    minimum_mean: f32,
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
        parallel_sum,
        minimum_mean,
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
    parallel_sum: u32,
    minimum_mean: f32,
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
        parallel_sum,
        minimum_mean,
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
    parallel_sum: u32,
    minimum_mean: f32,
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

    let sample = |i: usize| image[full[i] as usize];
    let parallel = (parallel_sum != 0).then(|| parallel_pupil_mean(full.len(), mean_scale, sample));
    let mean_and_gain = if lane == 0 {
        pupil_mean_and_gain(full.len(), mean_scale, minimum_mean, parallel, sample)
    } else {
        Ok((0.0, 0.0))
    };
    let invalid_selection = sync_threads_or(invalid_pixel);
    if lane == 0 {
        // All lanes have finished reading the previous gain. Classify errors
        // in the same order as image normalization before committing history.
        let classify = parallel_sum != 0 || minimum_mean != f32::NEG_INFINITY;
        let result = mean_and_gain.and_then(|result| {
            if invalid_selection && classify {
                let index = selected
                    .iter()
                    .position(|&i| !(gain * image[i as usize]).is_finite())
                    .unwrap_or(0);
                Err(-(index as i32) - 1)
            } else if invalid_selection {
                Err(INVALID_PUPIL)
            } else {
                Ok(result)
            }
        });
        match result {
            Ok((mean, candidate)) => {
                status[0].store(0, AtomicOrdering::Relaxed);
                mean_output[0].store(mean, AtomicOrdering::Relaxed);
                previous_gain[0].store(candidate, AtomicOrdering::Relaxed);
            }
            Err(code) => {
                status[0].store(
                    if classify { code } else { INVALID_PUPIL },
                    AtomicOrdering::Relaxed,
                );
            }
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

#[inline(always)]
fn pupil_mean_and_gain(
    count: usize,
    mean_scale: f32,
    minimum_mean: f32,
    parallel: Option<ParallelPupilMean>,
    sample: impl Fn(usize) -> f32,
) -> Result<(f32, f32), i32> {
    let sum = if parallel.as_ref().is_none_or(|mean| mean.check_ordered) {
        ordered_pupil_sum(0..count, 0.0, sample).map_err(|error| match error {
            OrderedPupilSumError::NonFiniteInput(i) => NONFINITE_INPUT_BASE + i as i32,
            OrderedPupilSumError::NonFiniteMean => NONFINITE_MEAN,
        })?
    } else {
        0.0
    };
    let mean = parallel.map_or_else(|| mul_rn_f32(sum, mean_scale), |mean| mean.value);
    if mean <= minimum_mean {
        return Err(INSUFFICIENT_FLUX);
    }
    let candidate = if mean > 0.0 {
        div_rn_f32(1.0, mean)
    } else {
        0.0
    };
    if !candidate.is_finite() {
        return Err(NONFINITE_GAIN);
    }
    Ok((mean, candidate))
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
