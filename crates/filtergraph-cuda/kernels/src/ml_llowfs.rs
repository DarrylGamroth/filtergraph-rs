use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::float::{
    div_rn_f32, fma_rn_f32, fma_rn_f64, sqrt_rn_f32, sqrt_rn_f64, tanh_approx_f32,
};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread, warp};

const NONFINITE_INPUT: u32 = 1;
const INVALID_FLUX: u32 = 2;
const INVALID_DEVIATION: u32 = 3;
const NONFINITE_OUTPUT: u32 = 4;
const READY: u32 = u32::MAX;

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn ml_llowfs_statistics_f32(
    image: &[f32],
    mut statistics: DisjointSlice<[f64; 3]>,
    status: &[DeviceAtomicU32],
    rows: u32,
    columns: u32,
    legacy: u32,
) {
    let index = thread::index_1d();
    let lane = index.get();
    if lane >= 32 {
        return;
    }
    let rows = rows as usize;
    let columns = columns as usize;
    let pixel = |i| image[(i % rows) * columns + i / rows];
    let result = if legacy != 0 {
        legacy_statistics(lane, pixel)
    } else {
        statistics_f64(lane, image, pixel)
    };
    if let Some(output) = statistics.get_mut(index) {
        match result {
            Ok(values) => *output = values,
            Err(reason) => status[0].store(reason, AtomicOrdering::Relaxed),
        }
    }
}

// In the common case a warp can read the detector in contiguous order. Use
// column order only for the reference fallbacks, where ordering matters.
#[inline(always)]
fn crop_sum(
    lane: usize,
    image: &[f32],
    pixel: &impl Fn(usize) -> f32,
    transform: impl Fn(f32) -> f32,
    nonfinite: u32,
) -> Result<f64, u32> {
    let mut total = 0.0;
    let mut smallest = f32::INFINITY;
    let mut largest = 0.0_f32;
    for i in (lane..image.len()).step_by(32) {
        let value = transform(image[i]);
        total += f64::from(value);
        let magnitude = value.abs();
        if magnitude != 0.0 {
            smallest = smallest.min(magnitude);
        }
        largest = largest.max(magnitude);
    }
    let total = warp::reduce_sum_f64(total);
    if !total.is_finite() {
        return Err(nonfinite);
    }
    let smallest = warp::reduce_min_f32(smallest);
    let largest = warp::reduce_max_f32(largest);
    // Each nonzero FP32 term is a multiple of a common binary unit at
    // least smallest / 2^24. FP64 has 53 bits, so this bound guarantees
    // that every partial sum is exact, including for signed crops.
    if image.len() as f64 * f64::from(largest) < f64::from(smallest) * (1 << 29) as f64 {
        return Ok(total);
    }
    let ordered = if lane == 0 {
        compensated_sum(image.len(), |i| f64::from(transform(pixel(i))))
    } else {
        0.0
    };
    Ok(warp::shuffle_f64(ordered, 0))
}

#[inline(always)]
fn statistics_f64(
    lane: usize,
    image: &[f32],
    pixel: impl Fn(usize) -> f32,
) -> Result<[f64; 3], u32> {
    let flux = crop_sum(lane, image, &pixel, |x| x, NONFINITE_INPUT)? as f32;
    if !(flux.is_finite() && flux > 0.0) {
        return Err(INVALID_FLUX);
    }
    let normalized = |x| div_rn_f32(x, flux);
    let mean = crop_sum(lane, image, &pixel, normalized, INVALID_DEVIATION)? / image.len() as f64;
    let delta = |x| f64::from(normalized(x)) - mean;
    let mut squares = 0.0;
    for i in (lane..image.len()).step_by(32) {
        let d = delta(image[i]);
        squares = fma_rn_f64(d, d, squares);
    }
    let squares = warp::reduce_sum_f64(squares);
    // Both sums of nonnegative terms take at most n roundings along any
    // path. Only use the parallel result if the enclosure rounds to one
    // FP32 sample deviation. Otherwise replay the ordered FMA chain.
    let margin = 8.0 * f64::EPSILON * image.len() as f64;
    let deviation = |s| sqrt_rn_f64(s / (image.len() - 1) as f64) as f32;
    let lower = deviation(squares * (1.0 - margin));
    let upper = deviation(squares * (1.0 + margin));
    let stddev = if lower == upper {
        lower
    } else {
        let mut ordered = 0.0;
        if lane == 0 {
            for i in 0..image.len() {
                let d = delta(pixel(i));
                ordered = fma_rn_f64(d, d, ordered);
            }
        }
        deviation(warp::shuffle_f64(ordered, 0))
    };
    statistics_result(flux, mean, stddev)
}

#[inline(always)]
fn statistics_result(flux: f32, mean: f64, deviation: f32) -> Result<[f64; 3], u32> {
    if !(deviation.is_finite() && deviation > 0.0) {
        return Err(INVALID_DEVIATION);
    }
    Ok([f64::from(flux), mean, f64::from(deviation)])
}

#[inline(always)]
fn legacy_statistics(lane: usize, pixel: impl Fn(usize) -> f32) -> Result<[f64; 3], u32> {
    let invalid = (lane..400).step_by(32).any(|i| !pixel(i).is_finite());
    if warp::any(invalid) {
        return Err(NONFINITE_INPUT);
    }
    let flux = legacy_sum(lane, &pixel);
    if !(flux.is_finite() && flux > 0.0) {
        return Err(INVALID_FLUX);
    }
    let normalized = |i| div_rn_f32(pixel(i), flux);
    let mean = div_rn_f32(legacy_sum(lane, &normalized), 400.0);
    let centered = |i| normalized(i) - mean;
    let centered_mean = div_rn_f32(legacy_sum(lane, &centered), 400.0);
    let variance = div_rn_f32(
        legacy_sum(lane, |i| {
            let d = centered(i) - centered_mean;
            d * d
        }),
        399.0,
    );
    statistics_result(flux, f64::from(mean), sqrt_rn_f32(variance))
}

// One warp reproduces the four eight-lane accumulators in the SimpleChains
// 400-pixel reduction. All lanes participate in every shuffle. Lane zero
// broadcasts each result before the next dependent reduction starts.
#[inline(always)]
fn legacy_sum(lane: usize, value: impl Fn(usize) -> f32) -> f32 {
    let mut sum = if lane == 0 { value(0) + value(1) } else { -0.0 };
    for start in (2..386).step_by(32) {
        sum += value(start + lane);
    }
    let mut combined = ((warp::shuffle_down_f32(sum, 8) + sum) + warp::shuffle_down_f32(sum, 16))
        + warp::shuffle_down_f32(sum, 24);
    combined += warp::shuffle_down_f32(combined, 4);
    combined += warp::shuffle_down_f32(combined, 2);
    combined += warp::shuffle_down_f32(combined, 1);
    let mut tail = if lane == 0 { combined } else { -0.0 };
    if lane < 4 {
        for start in (386..398).step_by(4) {
            tail += value(start + lane);
        }
    }
    tail += warp::shuffle_down_f32(tail, 2);
    tail += warp::shuffle_down_f32(tail, 1);
    warp::shuffle_f32((tail + value(398)) + value(399), 0)
}

#[inline(always)]
fn compensated_sum(len: usize, value: impl Fn(usize) -> f64) -> f64 {
    let mut total = 0.0_f64;
    let mut correction = 0.0_f64;
    for i in 0..len {
        let x = value(i);
        let next = total + x;
        correction += if total.abs() >= x.abs() {
            (total - next) + x
        } else {
            (x - next) + total
        };
        total = next;
    }
    total + correction
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn ml_llowfs_normalize_f32(
    image: &[f32],
    statistics: &[[f64; 3]],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    rows: u32,
    columns: u32,
    legacy: u32,
) {
    if status[0].load(AtomicOrdering::Relaxed) != READY {
        return;
    }
    let index = thread::index_1d();
    let i = index.get();
    let Some(output) = output.get_mut(index) else {
        return;
    };
    let rows = rows as usize;
    let [flux, mean, deviation] = statistics[0];
    let x = div_rn_f32(image[(i % rows) * columns as usize + i / rows], flux as f32);
    let centered = if legacy != 0 {
        x - mean as f32
    } else {
        (f64::from(x) - mean) as f32
    };
    *output = div_rn_f32(centered, deviation as f32);
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn ml_llowfs_convolution_f32(
    input: &[f32],
    parameters: &[f32],
    taps: &[u32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    input_rows: u32,
    output_rows: u32,
    output_columns: u32,
    output_channels: u32,
    activation: u32,
    legacy: u32,
    final_layer: u32,
) {
    if status[0].load(AtomicOrdering::Relaxed) != READY {
        return;
    }
    let index = thread::index_1d();
    let i = index.get() as u32;
    let Some(output) = output.get_mut(index) else {
        return;
    };
    let row = i % output_rows;
    let column = i / output_rows % output_columns;
    let channel = (i / output_rows / output_columns) as usize;
    let origin = (row + input_rows * column) as usize;
    let tap_count = taps.len();
    let mut sum = 0.0;
    for (i, &tap) in taps.iter().enumerate() {
        sum = fma_rn_f32(
            input[origin + tap as usize],
            parameters[channel * tap_count + i],
            sum,
        );
    }
    let bias = parameters[output_channels as usize * tap_count + channel];
    store(
        activate(sum + bias, activation, legacy),
        output,
        final_layer,
        status,
    );
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn ml_llowfs_max_pool_f32(
    input: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    input_rows: u32,
    input_columns: u32,
    output_rows: u32,
    output_columns: u32,
    window_rows: u32,
    window_columns: u32,
    legacy: u32,
    final_layer: u32,
) {
    if status[0].load(AtomicOrdering::Relaxed) != READY {
        return;
    }
    let index = thread::index_1d();
    let i = index.get() as u32;
    let Some(output) = output.get_mut(index) else {
        return;
    };
    let row = i % output_rows;
    let column = i / output_rows % output_columns;
    let channel = i / output_rows / output_columns;
    let start =
        row * window_rows + input_rows * (column * window_columns + input_columns * channel);
    let mut value = input[start as usize];
    for column in 0..window_columns {
        for row in 0..window_rows {
            let pixel = input[(start + row + input_rows * column) as usize];
            value = if legacy != 0 {
                value.max(pixel)
            } else if value > pixel {
                value
            } else {
                pixel
            };
        }
    }
    store(value, output, final_layer, status);
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn ml_llowfs_dense_f32(
    input: &[f32],
    parameters: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    activation: u32,
    legacy: u32,
    final_layer: u32,
) {
    if status[0].load(AtomicOrdering::Relaxed) != READY {
        return;
    }
    let extent = output.len();
    let index = thread::index_1d();
    let neuron = index.get();
    let Some(output) = output.get_mut(index) else {
        return;
    };
    let mut sum = 0.0;
    // Load independent weights before the ordered FMA chain. Explicit
    // indices keep these values in registers with the pinned Oxide backend.
    // An extra accumulator would change rounding on cancellation.
    let mut chunks = input.chunks_exact(16);
    for (chunk, values) in chunks.by_ref().enumerate() {
        let weight = |j: usize| parameters[neuron + extent * (chunk * 16 + j)];
        let weights = [
            weight(0),
            weight(1),
            weight(2),
            weight(3),
            weight(4),
            weight(5),
            weight(6),
            weight(7),
            weight(8),
            weight(9),
            weight(10),
            weight(11),
            weight(12),
            weight(13),
            weight(14),
            weight(15),
        ];
        for j in 0..16 {
            sum = fma_rn_f32(values[j], weights[j], sum);
        }
    }
    let start = input.len() - chunks.remainder().len();
    for (i, &x) in chunks.remainder().iter().enumerate() {
        sum = fma_rn_f32(x, parameters[neuron + extent * (start + i)], sum);
    }
    let bias = parameters[input.len() * extent + neuron];
    store(
        activate(sum + bias, activation, legacy),
        output,
        final_layer,
        status,
    );
}

#[inline(always)]
fn activate(value: f32, activation: u32, legacy: u32) -> f32 {
    match activation {
        // These magnitudes round back to the same Float32 under tanh, including
        // subnormals that the CUDA tanh instruction would flush to zero.
        1 if value.abs() >= f32::EPSILON => tanh_approx_f32(value),
        2 if legacy != 0 => value.max(0.0),
        2 if value < 0.0 => 0.0,
        _ => value,
    }
}

// Only inferred modes must be finite. Later layers can map an infinite
// intermediate to a finite value, for example through a saturating activation.
#[inline(always)]
fn store(value: f32, output: &mut f32, final_layer: u32, status: &[DeviceAtomicU32]) {
    *output = value;
    if final_layer != 0 && !value.is_finite() {
        status[0].fetch_min(NONFINITE_OUTPUT, AtomicOrdering::Relaxed);
    }
}
