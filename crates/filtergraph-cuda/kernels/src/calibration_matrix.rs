use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicF32, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, div_rn_f32, mul_rn_f32, sqrt_rn_f32};
use cuda_device::thread::{blockDim_x, sync_threads};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

// Host byte-extent checks leave room above both input arrays for arithmetic errors.
const NONFINITE_CALCULATION: u32 = u32::MAX - 1;

#[inline(always)]
fn validate(value: f32, rank: usize, status: &DeviceAtomicU32) {
    if !value.is_finite() {
        status.fetch_min(rank as u32, Relaxed);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn structured_interaction_matrix_f32(
    responses: &[f32],
    scales: &[f32],
    mut matrix: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    measurements: u32,
    order: u32,
) {
    let index = thread::index_1d();
    let i = index.get();
    let Some(coefficient) = matrix.get_mut(index) else {
        return;
    };
    let measurements = measurements as usize;
    let row = i / scales.len();
    let column = i % scales.len();
    let mut sum = 0.0;
    // Zonal decoding uses just the corresponding pair, including its signed zero.
    // Hadamard decoding traverses every pair in acquisition order.
    let zonal = order == 0;
    let pairs = if zonal {
        column..column + 1
    } else {
        0..order as usize
    };
    for pair in pairs {
        let positive = 2 * pair * measurements + row;
        let negative = positive + measurements;
        let (push, pull) = (responses[positive], responses[negative]);
        if zonal || column == 0 {
            validate(push, positive, &status[0]);
            validate(pull, negative, &status[0]);
        }
        let difference = push - pull;
        if zonal {
            sum = difference;
        } else if (pair & (column + 1)).count_ones() % 2 == 0 {
            sum += difference;
        } else {
            sum -= difference;
        }
    }
    *coefficient = mul_rn_f32(sum, scales[column]);
    // No subsequent addition or finite positive scale can recover a nonfinite sum.
    validate(*coefficient, NONFINITE_CALCULATION as usize, &status[0]);
}

#[inline(always)]
fn difference(
    current: f32,
    previous: f32,
    primed: bool,
    rank: usize,
    status: &DeviceAtomicU32,
) -> f32 {
    validate(current, rank, status);
    let value = if primed { current - previous } else { 0.0 };
    validate(value, NONFINITE_CALCULATION as usize, status);
    value
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn matched_calibration_differencing_f32(
    measurements: &[f32],
    sample: &[f32],
    previous_measurements: &[f32],
    previous_sample: &[f32],
    mut filtered_measurements: DisjointSlice<f32>,
    mut filtered_sample: DisjointSlice<f32>,
    mut filtered: DisjointSlice<u8>,
    status: &[DeviceAtomicU32],
    primed: u32,
) {
    let i = thread::index_1d().get();
    let primed = primed != 0;
    if let Some(out) = filtered_measurements.get_mut(thread::index_1d()) {
        *out = difference(
            measurements[i],
            previous_measurements[i],
            primed,
            i,
            &status[0],
        );
    }
    if let Some(out) = filtered_sample.get_mut(thread::index_1d()) {
        *out = difference(
            sample[i],
            previous_sample[i],
            primed,
            measurements.len() + i,
            &status[0],
        );
    }
    if let Some(out) = filtered.get_mut(thread::index_1d()) {
        *out = u8::from(primed);
    }
}

#[inline(always)]
fn relative_difference(first: f32, second: f32, difference_squares: f32) -> f32 {
    div_rn_f32(2.0 * sqrt_rn_f32(difference_squares), first + second)
}

// One workgroup computes independent columns. Lane zero then folds the
// partials in coordinate order, preserving threshold decisions and first ties.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn interaction_matrix_stability_f32(
    first: &[f32],
    second: &[f32],
    criteria: &[f32],
    squares: &[DeviceAtomicF32],
    mut values: DisjointSlice<[f32; 4]>,
    mut indices: DisjointSlice<[u64; 3]>,
    status: &[DeviceAtomicU32],
) {
    let lane = thread::index_1d().get();
    let columns = squares.len() / 3;
    for column in (lane..columns).step_by(blockDim_x() as usize) {
        let mut sums = [0.0; 3];
        for i in (column..first.len()).step_by(columns) {
            let (a, b) = (first[i], second[i]);
            validate(a, i, &status[0]);
            validate(b, first.len() + i, &status[0]);
            for (sum, x) in sums.iter_mut().zip([a, b, a - b]) {
                *sum = add_rn_f32(*sum, mul_rn_f32(x, x));
            }
        }
        for (j, sum) in sums.iter().enumerate() {
            squares[3 * column + j].store(*sum, Relaxed);
        }
    }
    sync_threads();
    let Some(values) = values.get_mut(thread::index_1d()) else {
        return;
    };
    let Some(indices) = indices.get_mut(thread::index_1d()) else {
        return;
    };
    if status[0].load(Relaxed) != u32::MAX {
        return;
    }
    let mut minimum_first = f32::INFINITY;
    let mut minimum_second = f32::INFINITY;
    let mut maximum = 0.0;
    let mut peak = 0;
    let mut insufficient = None;
    let mut totals = [0.0; 3];
    for column in 0..columns {
        let sums = [0, 1, 2].map(|i| squares[3 * column + i].load(Relaxed));
        for (total, sum) in totals.iter_mut().zip(sums) {
            *total += sum;
        }
        let a = sqrt_rn_f32(sums[0]);
        let b = sqrt_rn_f32(sums[1]);
        minimum_first = minimum_first.min(a);
        minimum_second = minimum_second.min(b);
        if a < criteria[0] || b < criteria[0] {
            insufficient.get_or_insert(column);
            continue;
        }
        let relative = relative_difference(a, b, sums[2]);
        if relative > maximum {
            maximum = relative;
            peak = column;
        }
    }
    if totals.iter().any(|v| !v.is_finite()) {
        status[0].store(NONFINITE_CALCULATION, Relaxed);
        return;
    }
    let a = sqrt_rn_f32(totals[0]);
    let b = sqrt_rn_f32(totals[1]);
    let frobenius = if a + b > 0.0 {
        relative_difference(a, b, totals[2])
    } else {
        0.0
    };
    let (code, coordinate) = if let Some(column) = insufficient {
        (1, column)
    } else if maximum > criteria[1] {
        (2, peak)
    } else if frobenius > criteria[2] {
        (3, 0)
    } else {
        (0, 0)
    };
    *values = [minimum_first, minimum_second, maximum, frobenius];
    *indices = [code, coordinate as u64, peak as u64];
}
