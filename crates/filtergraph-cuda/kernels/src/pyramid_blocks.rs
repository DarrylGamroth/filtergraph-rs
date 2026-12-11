use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicF32, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, div_rn_f32, fma_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_contract, thread, warp};

const IMAGE: u32 = 0;
const READOUT: u32 = 2;
const UNSELECTED: u32 = u32::MAX;
const MEAN_LANES: usize = 256;

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn normalize_pyramid_block_f32(
    input: &[f32],
    coordinates: &[[u32; 4]],
    blocks: &[[u32; 6]],
    execution: &[u32],
    gain: &[DeviceAtomicF32],
    pixels: &[DeviceAtomicF32],
    measurements: &[DeviceAtomicF32],
    columns: &[DeviceAtomicU32],
    count: &[DeviceAtomicU32],
    status: &[DeviceAtomicU32],
    mut ordered_image: DisjointSlice<f32>,
    full_count: u32,
    mode: u32,
) {
    let index = thread::index_1d();
    let i = index.get();
    let [first, end, _, _, first_selected, end_selected] = blocks[execution[0] as usize];
    if i == 0
        && let Some(count) = count.first()
    {
        count.store(end_selected - first_selected, Relaxed);
    }
    if i >= (end - first) as usize {
        return;
    }
    let [source, full, selected, packed] = coordinates[first as usize + i];
    let value = input[source as usize];
    if let Some(sample) = ordered_image.get_mut(index) {
        // Whole images list every pupil coordinate in declaration order.
        // Each lane writes one distinct element, even for masked or invalid pixels.
        *sample = value;
    }
    // The CPU row/readout paths report the first error in this block's
    // scientific order. The image path first checks the ordered full sum.
    if !value.is_finite() {
        if mode != IMAGE {
            status[0].fetch_min(2 * full, Relaxed);
        }
        return;
    }
    if selected == UNSELECTED {
        return;
    }
    let gain = gain
        .get(execution[1] as usize)
        .map_or(0.0, |g| g.load(Relaxed));
    let value = mul_rn_f32(gain, value);
    if !value.is_finite() {
        let rank = if mode == IMAGE {
            2 * full_count + 4 + full
        } else {
            2 * full + 1
        };
        status[0].fetch_min(rank, Relaxed);
        return;
    }
    if measurements.is_empty() {
        pixels[selected as usize].store(value, Relaxed);
    } else {
        let i = (packed - first_selected) as usize;
        measurements[i].store(value, Relaxed);
        columns[i].store(selected, Relaxed);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn complete_pyramid_block_f32(
    input: &[f32],
    full: &[u32],
    selected: &[u32],
    blocks: &[[u32; 6]],
    execution: &[u32],
    gain: &[DeviceAtomicF32],
    pixels: &[DeviceAtomicF32],
    partial_sum: &[DeviceAtomicF32],
    mean: &[DeviceAtomicF32],
    reconstructor: &[f32],
    reconstructed: &[DeviceAtomicF32],
    status: &[DeviceAtomicU32],
    ordered_image: &[f32],
    mean_scale: f32,
    mode: u32,
) {
    let ordinal = execution[0] as usize;
    let [_, _, mean_start, mean_end, first_selected, end_selected] = blocks[ordinal];
    let status = &status[0];
    let last = ordinal + 1 == blocks.len();
    let base = 2 * full.len() as u32;
    if mode != IMAGE && status.load(Relaxed) < base {
        return;
    }
    let i = thread::index_1d().get();
    // The image mean uses exactly one complete block. All its lanes must
    // participate in the shared-memory reduction, including unselected ones.
    let image_sum = if mode == IMAGE && thread::blockIdx_x() == 0 {
        bounded_image_sum(
            &ordered_image[mean_start as usize..mean_end as usize],
            mean_scale,
        )
    } else {
        None
    };
    if i == 0 && (mode != READOUT || last) {
        complete_mean(
            input,
            full,
            ordered_image,
            mean_start..mean_end,
            &partial_sum[0],
            &mean[0],
            &gain[execution[2] as usize],
            status,
            mean_scale,
            mode,
            ordinal == 0,
            last,
            image_sum,
        );
    }
    if let Some(output) = reconstructed.get(i) {
        let mut sum = if ordinal == 0 {
            0.0
        } else {
            output.load(Relaxed)
        };
        let rows = reconstructed.len();
        for packed in first_selected..end_selected {
            let column = selected[packed as usize] as usize;
            let measurement = pixels[column].load(Relaxed);
            sum = fma_rn_f32(measurement, reconstructor[packed as usize * rows + i], sum);
        }
        if sum.is_finite() {
            output.store(sum, Relaxed);
        } else {
            status.fetch_min(base + 2, Relaxed);
        }
    }
}

#[inline(always)]
fn complete_mean(
    input: &[f32],
    full: &[u32],
    ordered_image: &[f32],
    ready: core::ops::Range<u32>,
    partial_sum: &DeviceAtomicF32,
    mean: &DeviceAtomicF32,
    candidate_gain: &DeviceAtomicF32,
    status: &DeviceAtomicU32,
    mean_scale: f32,
    mode: u32,
    first: bool,
    last: bool,
    image_sum: Option<f32>,
) {
    let base = 2 * full.len() as u32;
    let mut sum = if first || mode == READOUT {
        0.0
    } else {
        partial_sum.load(Relaxed)
    };
    if let Some(value) = image_sum {
        sum = value;
    } else {
        // Extend the declaration-order mean prefix. Readout plans make their
        // first mean pass at terminal completion.
        for full_index in ready {
            let value = if mode == IMAGE {
                ordered_image[full_index as usize]
            } else {
                input[full[full_index as usize] as usize]
            };
            if !value.is_finite() {
                let rank = if mode == READOUT {
                    base + 4 + full_index
                } else {
                    2 * full_index
                };
                status.fetch_min(rank, Relaxed);
                return;
            }
            sum = add_rn_f32(sum, value);
            if !sum.is_finite() {
                let rank = if mode == READOUT {
                    base + 4 + full.len() as u32
                } else {
                    base + 1
                };
                status.fetch_min(rank, Relaxed);
                return;
            }
        }
    }
    if last {
        let value = mul_rn_f32(sum, mean_scale);
        let next_gain = if value > 0.0 {
            div_rn_f32(1.0, value)
        } else {
            0.0
        };
        if !next_gain.is_finite() {
            let rank = if mode == READOUT {
                base + 5 + full.len() as u32
            } else {
                base + 3
            };
            status.fetch_min(rank, Relaxed);
        } else {
            mean.store(value, Relaxed);
            candidate_gain.store(next_gain, Relaxed);
        }
    } else {
        partial_sum.store(sum, Relaxed);
    }
}

#[inline(always)]
#[expect(
    unsafe_code,
    reason = "the cross-warp mean stages require block-local shared memory"
)]
fn bounded_image_sum(values: &[f32], mean_scale: f32) -> Option<f32> {
    let lane = thread::threadIdx_x() as usize;
    let limit = mul_rn_f32(mul_rn_f32(f32::MAX, mean_scale), 0.5);
    let mut sum = 0.0;
    let mut magnitude = 0.0;
    let mut i = lane;
    while i < values.len() {
        let value = values[i];
        sum = add_rn_f32(sum, value);
        // Infinity also carries the serial-prefix overflow guard through
        // the tree. Nonfinite values and partial sums force an ordered scan.
        magnitude = if value.abs() >= limit {
            f32::INFINITY
        } else {
            add_rn_f32(magnitude, value.abs())
        };
        i += MEAN_LANES;
    }

    static mut PARTIALS: SharedArray<[f32; 2], MEAN_LANES> = SharedArray::UNINIT;
    // Every lane initializes its exclusive slot. Every cross-warp stage
    // follows a barrier; upper slots are read-only during that stage.
    let partials = unsafe { SharedArray::as_raw_mut_ptr(&raw mut PARTIALS) };
    unsafe { partials.add(lane).write([sum, magnitude]) };
    thread::sync_threads();
    for stride in [128, 64] {
        if lane < stride {
            let [other_sum, other_magnitude] = unsafe { partials.add(lane + stride).read() };
            sum = add_rn_f32(sum, other_sum);
            magnitude = add_rn_f32(magnitude, other_magnitude);
            unsafe { partials.add(lane).write([sum, magnitude]) };
        }
        thread::sync_threads();
    }
    if lane < 32 {
        // The first warp participates in every shuffle, matching JFG's
        // stride-halving Float32 sum after the last cross-warp barrier.
        let [other_sum, other_magnitude] = unsafe { partials.add(lane + 32).read() };
        sum = add_rn_f32(sum, other_sum);
        magnitude = add_rn_f32(magnitude, other_magnitude);
        for stride in [16, 8, 4, 2, 1] {
            sum = add_rn_f32(sum, warp::shuffle_down_f32(sum, stride));
            magnitude = add_rn_f32(magnitude, warp::shuffle_down_f32(magnitude, stride));
        }
    }
    let cancellation = (2.0 * f32::EPSILON * values.len() as f32).max(0.01);
    // Only lane zero consumes this result. Preserve declaration-order first
    // failure and gain decisions for sensitive frames, including signed zero.
    if lane == 0
        && sum.is_finite()
        && magnitude.is_finite()
        && sum.abs() > mul_rn_f32(cancellation, magnitude)
        && mul_rn_f32(sum.abs(), mean_scale) >= f32::MIN_POSITIVE
    {
        Some(sum)
    } else {
        None
    }
}
