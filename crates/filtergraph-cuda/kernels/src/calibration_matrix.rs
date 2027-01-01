use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicF32, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, div_rn_f32, mul_rn_f32, sqrt_rn_f32};
use cuda_device::thread::{blockDim_x, sync_threads};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_contract, thread};

// Host byte-extent checks leave room above both input arrays for arithmetic errors.
const NONFINITE_CALCULATION: u32 = u32::MAX - 1;

#[inline(always)]
fn validate(value: f32, rank: usize, status: &DeviceAtomicU32) {
    if !value.is_finite() {
        status.fetch_min(rank as u32, Relaxed);
    }
}

#[expect(
    unsafe_code,
    reason = "CUDA Oxide exposes shared storage through raw pointers"
)]
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn structured_interaction_matrix_f32(
    responses: &[f32],
    scales: &[f32],
    butterflies: &[DeviceAtomicF32],
    matrix: &[DeviceAtomicF32],
    status: &[DeviceAtomicU32],
    measurements: u32,
    order: u32,
) {
    let measurements = measurements as usize;
    let order = order as usize;
    let status = &status[0];
    let lane = thread::threadIdx_x() as usize;
    let lanes = blockDim_x() as usize;
    let block = thread::blockIdx_x() as usize;
    let blocks = thread::gridDim_x() as usize;
    if order == 0 {
        // Read consecutive measurements, then publish consecutive correctors.
        // Pad the transpose by one word to avoid bank conflicts.
        static mut TILE: SharedArray<f32, 272> = SharedArray::UNINIT;
        // SAFETY: The block has 16 × 16 lanes. Each writes a unique
        // in-bounds element before any transposed read. The second barrier
        // protects reuse when the last partial tiles require a second pass.
        let tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TILE) };
        let x = lane % 16;
        let y = lane / 16;
        let width = measurements.div_ceil(16);
        for index in (block..width * scales.len().div_ceil(16)).step_by(blocks) {
            let row = index % width * 16;
            let column = index / width * 16;
            if row + x < measurements && column + y < scales.len() {
                let push = 2 * (column + y) * measurements + row + x;
                let pull = push + measurements;
                validate(responses[push], push, status);
                validate(responses[pull], pull, status);
                let value = mul_rn_f32(responses[push] - responses[pull], scales[column + y]);
                validate(value, NONFINITE_CALCULATION as usize, status);
                unsafe { tile.add(17 * y + x).write(value) };
            }
            sync_threads();
            if row + y < measurements && column + x < scales.len() {
                let value = unsafe { tile.add(17 * x + y).read() };
                matrix[(row + y) * scales.len() + column + x].store(value, Relaxed);
            }
            sync_threads();
        }
        return;
    }
    if order <= 256 {
        // Each pair of adjacent lanes handles the same pattern for two
        // measurements. A row owns the even or odd entries throughout.
        static mut VALUES: SharedArray<f32, 512> = SharedArray::UNINIT;
        // SAFETY: Each active lane initializes disjoint entries below
        // 2 * order. The power-of-two stride partitions each row into
        // disjoint pairs. All lanes, including a partial row, synchronize
        // between stages and before reusing the block's storage.
        let values = unsafe { SharedArray::as_raw_mut_ptr(&raw mut VALUES) };
        let parity = lane % 2;
        let pair = lane / 2;
        for first in (2 * block..measurements).step_by(2 * blocks) {
            let row = first + parity;
            if row < measurements {
                for pattern in (pair..order).step_by(128) {
                    let push = 2 * pattern * measurements + row;
                    let pull = push + measurements;
                    validate(responses[push], push, status);
                    validate(responses[pull], pull, status);
                    let value = responses[push] - responses[pull];
                    unsafe { values.add(2 * pattern + parity).write(value) };
                }
            }
            sync_threads();
            let mut stride = 1;
            while stride < order {
                if pair < order / 2 && row < measurements {
                    let low = 2 * (pair + (pair & !(stride - 1))) + parity;
                    let high = low + 2 * stride;
                    unsafe {
                        let a = values.add(low).read();
                        let b = values.add(high).read();
                        values.add(low).write(add_rn_f32(a, b));
                        values.add(high).write(add_rn_f32(a, -b));
                    }
                }
                sync_threads();
                stride *= 2;
            }
            if row < measurements {
                for column in (pair..scales.len()).step_by(128) {
                    let decoded = unsafe { values.add(2 * (column + 1) + parity).read() };
                    let value = mul_rn_f32(decoded, scales[column]);
                    validate(value, NONFINITE_CALCULATION as usize, status);
                    matrix[row * scales.len() + column].store(value, Relaxed);
                }
            }
            sync_threads();
        }
        return;
    }
    for row in (block..measurements).step_by(thread::gridDim_x() as usize) {
        let values = &butterflies[row * order..(row + 1) * order];
        for pattern in (lane..order).step_by(lanes) {
            let push = 2 * pattern * measurements + row;
            let pull = push + measurements;
            validate(responses[push], push, status);
            validate(responses[pull], pull, status);
            values[pattern].store(responses[push] - responses[pull], Relaxed);
        }
        sync_threads();
        // Each pair has a single writer at each stage. Every lane waits
        // before the next stage can change the pairing.
        let mut stride = 1;
        while stride < order {
            for pair in (lane..order / 2).step_by(lanes) {
                let low = pair + (pair & !(stride - 1));
                let high = low + stride;
                let a = values[low].load(Relaxed);
                let b = values[high].load(Relaxed);
                values[low].store(add_rn_f32(a, b), Relaxed);
                values[high].store(add_rn_f32(a, -b), Relaxed);
            }
            sync_threads();
            stride *= 2;
        }
        for column in (lane..scales.len()).step_by(lanes) {
            let value = mul_rn_f32(values[column + 1].load(Relaxed), scales[column]);
            validate(value, NONFINITE_CALCULATION as usize, status);
            matrix[row * scales.len() + column].store(value, Relaxed);
        }
    }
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

// Compute independent columns, then normalize a warp of columns at once.
// Broadcast in coordinate order to preserve thresholds and first ties.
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
        let mut aa = 0.0;
        let mut bb = 0.0;
        let mut dd = 0.0;
        let mut accumulate = |(i, a, b): (usize, f32, f32)| {
            validate(a, i, &status[0]);
            validate(b, first.len() + i, &status[0]);
            aa = add_rn_f32(aa, mul_rn_f32(a, a));
            bb = add_rn_f32(bb, mul_rn_f32(b, b));
            dd = add_rn_f32(dd, mul_rn_f32(a - b, a - b));
        };
        let mut i = column;
        while i + 7 * columns < first.len() {
            super::ordered_eight(
                |j| {
                    let k = i + j * columns;
                    (k, first[k], second[k])
                },
                &mut accumulate,
            );
            i += 8 * columns;
        }
        while i < first.len() {
            accumulate((i, first[i], second[i]));
            i += columns;
        }
        squares[3 * column].store(aa, Relaxed);
        squares[3 * column + 1].store(bb, Relaxed);
        squares[3 * column + 2].store(dd, Relaxed);
    }
    sync_threads();
    if lane >= 32 || status[0].load(Relaxed) != u32::MAX {
        return;
    }
    let mut minimum_first = f32::INFINITY;
    let mut minimum_second = f32::INFINITY;
    let mut maximum = 0.0;
    let mut peak = 0;
    let mut insufficient = None;
    let mut totals = [0.0; 3];
    for base in (0..columns).step_by(32) {
        let count = (columns - base).min(32);
        let column = base + lane.min(count - 1);
        let sums = [0, 1, 2].map(|i| squares[3 * column + i].load(Relaxed));
        let a = sqrt_rn_f32(sums[0]);
        let b = sqrt_rn_f32(sums[1]);
        let relative = if a < criteria[0] || b < criteria[0] {
            -1.0
        } else {
            relative_difference(a, b, sums[2])
        };
        for src in 0..count {
            let broadcast = |x| cuda_device::warp::shuffle_f32(x, src as u32);
            for (total, sum) in totals.iter_mut().zip(sums) {
                *total = add_rn_f32(*total, broadcast(sum));
            }
            minimum_first = minimum_first.min(broadcast(a));
            minimum_second = minimum_second.min(broadcast(b));
            let difference = broadcast(relative);
            if difference < 0.0 {
                insufficient.get_or_insert(base + src);
            } else if difference > maximum {
                maximum = difference;
                peak = base + src;
            }
        }
    }
    let Some(values) = values.get_mut(thread::index_1d()) else {
        return;
    };
    let Some(indices) = indices.get_mut(thread::index_1d()) else {
        return;
    };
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
