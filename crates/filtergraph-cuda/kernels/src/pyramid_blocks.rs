use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicF32, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, div_rn_f32, fma_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_contract, thread};

use crate::pyramid::{
    OrderedPupilSumError, ParallelPupilMean, ordered_pupil_sum, parallel_pupil_mean,
};

const IMAGE: u32 = 0;
const READOUT: u32 = 2;
const PIPELINED: u32 = 3;
const UNSELECTED: u32 = u32::MAX;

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
        // Masked samples participate only in terminal mean validation.
        if mode != IMAGE && (mode != PIPELINED || selected != UNSELECTED) {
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

enum ImageMean {
    Partial,
    OrderedSum(f32),
    Parallel(ParallelPupilMean),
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
    parallel_sum: u32,
    minimum_mean: f32,
) {
    let ordinal = execution[0] as usize;
    let [_, _, mean_start, mean_end, first_selected, end_selected] = blocks[ordinal];
    let status = &status[0];
    let last = ordinal + 1 == blocks.len();
    let base = 2 * full.len() as u32;
    if mode == PIPELINED {
        // One block per coordinate. The final block reduces the mean
        // independently. Both write only candidates until host admission.
        let row = thread::blockIdx_x() as usize;
        let leader = thread::threadIdx_x() == 0;
        if row == reconstructed.len() {
            let total = crate::progressive::sum(full.len(), |i| {
                let sample = input[full[i] as usize];
                if !sample.is_finite() {
                    status.fetch_min(base + 4 + i as u32, Relaxed);
                }
                sample
            });
            if leader {
                let value = mul_rn_f32(total, mean_scale);
                let next = if value > 0.0 {
                    div_rn_f32(1.0, value)
                } else {
                    0.0
                };
                if !value.is_finite() {
                    status.fetch_min(base + 4 + full.len() as u32, Relaxed);
                } else if !next.is_finite() {
                    status.fetch_min(base + 5 + full.len() as u32, Relaxed);
                } else {
                    mean[0].store(value, Relaxed);
                    gain[execution[2] as usize].store(next, Relaxed);
                }
            }
        } else {
            let partial =
                crate::progressive::dot((end_selected - first_selected) as usize, |entry| {
                    let column = selected[first_selected as usize + entry] as usize;
                    (
                        reconstructor[row * selected.len() + column],
                        pixels[column].load(Relaxed),
                    )
                });
            if leader {
                let output = &reconstructed[row];
                let value = if ordinal == 0 {
                    partial
                } else {
                    add_rn_f32(output.load(Relaxed), partial)
                };
                if value.is_finite() {
                    output.store(value, Relaxed);
                } else {
                    // WFS and mean failures precede reconstruction failure.
                    status.fetch_min(u32::MAX - 1, Relaxed);
                }
            }
        }
        return;
    }
    if mode != IMAGE && status.load(Relaxed) < base {
        return;
    }
    let i = thread::index_1d().get();
    // Only block zero computes the image mean. Its lanes enter the same
    // block-wide reduction or ordered sum before lane zero validates it.
    let image_mean = if mode == IMAGE && thread::blockIdx_x() == 0 {
        let values = &ordered_image[mean_start as usize..mean_end as usize];
        if parallel_sum != 0 {
            ImageMean::Parallel(parallel_pupil_mean(values.len(), mean_scale, |i| values[i]))
        } else {
            ImageMean::OrderedSum(sum_image(values, i))
        }
    } else {
        ImageMean::Partial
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
            minimum_mean,
            image_mean,
            ordinal == 0,
            last,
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
    minimum_mean: f32,
    image_mean: ImageMean,
    first: bool,
    last: bool,
) {
    let base = 2 * full.len() as u32;
    let sum = match image_mean {
        ImageMean::OrderedSum(sum) if sum.is_finite() => sum,
        ImageMean::Parallel(ParallelPupilMean {
            check_ordered: false,
            ..
        }) => 0.0,
        _ => {
            // Preserve ordered error precedence for exceptional whole images.
            // Rows extend the ordered prefix, and readout computes it at terminal completion.
            let initial = if first || mode == READOUT {
                0.0
            } else {
                partial_sum.load(Relaxed)
            };
            let sum = ordered_pupil_sum(ready.start as usize..ready.end as usize, initial, |i| {
                if mode == IMAGE {
                    ordered_image[i]
                } else {
                    input[full[i] as usize]
                }
            });
            match sum {
                Ok(sum) => sum,
                Err(error) => {
                    let rank = match error {
                        OrderedPupilSumError::NonFiniteInput(i) if mode == READOUT => {
                            base + 4 + i as u32
                        }
                        OrderedPupilSumError::NonFiniteInput(i) => 2 * i as u32,
                        OrderedPupilSumError::NonFiniteMean if mode == READOUT => {
                            base + 4 + full.len() as u32
                        }
                        OrderedPupilSumError::NonFiniteMean => base + 1,
                    };
                    status.fetch_min(rank, Relaxed);
                    return;
                }
            }
        }
    };
    if last {
        let value = match image_mean {
            ImageMean::Parallel(mean) => mean.value,
            _ => mul_rn_f32(sum, mean_scale),
        };
        if mode == IMAGE && value <= minimum_mean {
            // The full-image input scan has succeeded, and this rank wins
            // over any tentative normalization or reconstruction error.
            status.fetch_min(base, Relaxed);
            return;
        }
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

// Preload each group into registers so shared-memory loads can overlap with
// the single chain of round-to-nearest additions.
macro_rules! add_samples {
    ($sum:ident, $chunk:ident, $($sample:ident),+) => {{
        let &[$($sample),+] = $chunk;
        $($sum = add_rn_f32($sum, $sample);)+
    }};
}

#[inline(always)]
fn sum_samples(values: &[f32], mut sum: f32) -> f32 {
    let (chunks, tail) = values.as_chunks::<64>();
    for chunk in chunks {
        add_samples!(
            sum, chunk, a00, a01, a02, a03, a04, a05, a06, a07, a08, a09, a10, a11, a12, a13, a14,
            a15, a16, a17, a18, a19, a20, a21, a22, a23, a24, a25, a26, a27, a28, a29, a30, a31,
            a32, a33, a34, a35, a36, a37, a38, a39, a40, a41, a42, a43, a44, a45, a46, a47, a48,
            a49, a50, a51, a52, a53, a54, a55, a56, a57, a58, a59, a60, a61, a62, a63
        );
    }
    for &value in tail {
        sum = add_rn_f32(sum, value);
    }
    sum
}

#[expect(
    unsafe_code,
    reason = "handoff between coalesced loads and the ordered sum uses block-local shared memory"
)]
#[inline(always)]
fn sum_image(values: &[f32], lane: usize) -> f32 {
    const LANES: usize = 256;
    const CAPACITY: usize = 2048;
    static mut SAMPLES: SharedArray<f32, CAPACITY> = SharedArray::UNINIT;
    // All lanes in block zero enter together. Each writes only the slots
    // congruent to its thread ID, then waits before lane zero reads.
    let shared = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SAMPLES) };
    let mut sum = 0.0;
    for tile in values.chunks(CAPACITY) {
        let mut i = lane;
        while i < tile.len() {
            unsafe { shared.add(i).write(tile[i]) };
            i += LANES;
        }
        thread::sync_threads();
        if lane == 0 {
            // The first barrier makes all tile elements visible to this lane.
            // Carry the exact rounded prefix into the next tile.
            sum = sum_samples(
                unsafe { core::slice::from_raw_parts(shared, tile.len()) },
                sum,
            );
        }
        // Finish reading before any lane replaces a shared sample.
        thread::sync_threads();
    }
    sum
}
