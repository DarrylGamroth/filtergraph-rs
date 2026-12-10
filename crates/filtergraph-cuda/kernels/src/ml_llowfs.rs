use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::float::{
    div_rn_f32, fma_rn_f32, fma_rn_f64, sqrt_rn_f32, sqrt_rn_f64, tanh_approx_f32,
};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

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
    let Some(statistics) = statistics.get_mut(thread::index_1d()) else {
        return;
    };
    let status = &status[0];
    if image.iter().any(|value| !value.is_finite()) {
        status.store(NONFINITE_INPUT, AtomicOrdering::Relaxed);
        return;
    }
    let rows = rows as usize;
    let columns = columns as usize;
    let pixel = |i| image[(i % rows) * columns + i / rows];
    let flux = if legacy != 0 {
        legacy_sum(pixel)
    } else {
        compensated_sum(image.len(), |i| f64::from(pixel(i))) as f32
    };
    if !(flux.is_finite() && flux > 0.0) {
        status.store(INVALID_FLUX, AtomicOrdering::Relaxed);
        return;
    }
    let normalized = |i| div_rn_f32(pixel(i), flux);
    let (mean, deviation) = if legacy != 0 {
        let mean = div_rn_f32(legacy_sum(normalized), 400.0);
        let centered = |i| normalized(i) - mean;
        let centered_mean = div_rn_f32(legacy_sum(centered), 400.0);
        let variance = div_rn_f32(
            legacy_sum(|i| {
                let d = centered(i) - centered_mean;
                d * d
            }),
            399.0,
        );
        (f64::from(mean), sqrt_rn_f32(variance))
    } else {
        let mean = compensated_sum(image.len(), |i| f64::from(normalized(i))) / image.len() as f64;
        let mut squares = 0.0;
        for i in 0..image.len() {
            let d = f64::from(normalized(i)) - mean;
            squares = fma_rn_f64(d, d, squares);
        }
        (mean, sqrt_rn_f64(squares / (image.len() - 1) as f64) as f32)
    };
    if !(deviation.is_finite() && deviation > 0.0) {
        status.store(INVALID_DEVIATION, AtomicOrdering::Relaxed);
        return;
    }
    *statistics = [f64::from(flux), mean, f64::from(deviation)];
}

// Preserve the 400-element legacy SimpleChains preset's qualified CPU reduction order.
#[inline(always)]
fn legacy_sum(value: impl Fn(usize) -> f32) -> f32 {
    let mut lanes = [[-0.0_f32; 8]; 4];
    lanes[0][0] = value(0) + value(1);
    for start in (2..386).step_by(32) {
        for (group, lanes) in lanes.iter_mut().enumerate() {
            for (lane, sum) in lanes.iter_mut().enumerate() {
                *sum += value(start + group * 8 + lane);
            }
        }
    }
    let combined: [f32; 8] =
        core::array::from_fn(|i| ((lanes[1][i] + lanes[0][i]) + lanes[2][i]) + lanes[3][i]);
    let reduce4 = |v: [f32; 4]| (v[0] + v[2]) + (v[1] + v[3]);
    let mut tail = [
        reduce4(core::array::from_fn(|i| combined[i] + combined[i + 4])),
        -0.0,
        -0.0,
        -0.0,
    ];
    for start in (386..398).step_by(4) {
        for (lane, sum) in tail.iter_mut().enumerate() {
            *sum += value(start + lane);
        }
    }
    (reduce4(tail) + value(398)) + value(399)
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
    for (i, &x) in input.iter().enumerate() {
        sum = fma_rn_f32(x, parameters[neuron + extent * i], sum);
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
