use cuda_device::atomic::{
    AtomicOrdering::Relaxed, DeviceAtomicF32, DeviceAtomicU32, DeviceAtomicU64,
};
use cuda_device::float::{add_rn_f32, div_rn_f32, fma_rn_f32, mul_rn_f32, sqrt_rn_f32};
use cuda_device::thread::{blockDim_x, sync_threads};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

const COUNT_NOT_REPRESENTABLE: u32 = u32::MAX - 5;
const NONFINITE_COVARIANCE: u32 = u32::MAX - 4;
const NONFINITE_CORRELATION: u32 = u32::MAX - 3;
const NONFINITE_FACTOR: u32 = u32::MAX - 2;
const NONFINITE_SOLVE: u32 = u32::MAX - 1;

#[inline(always)]
fn admit(value: f32, rank: u32, status: &DeviceAtomicU32) {
    if !value.is_finite() {
        status.fetch_min(rank, Relaxed);
    }
}

// Each lane derives its deltas from the last published means. Recomputing
// subtractions lets the two outer products and both means share one grid.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn docrime_covariance_f32(
    measurements: &[f32],
    corrector: &[f32],
    previous_means: &[f32],
    previous_cross: &[f32],
    previous_covariance: &[f32],
    previous_count: &[u64],
    limit: &[u64],
    mut means: DisjointSlice<f32>,
    mut cross: DisjointSlice<f32>,
    mut covariance: DisjointSlice<f32>,
    mut record: DisjointSlice<[u64; 2]>,
    status: &[DeviceAtomicU32],
) {
    let i = thread::index_1d().get();
    let m = measurements.len();
    let n = corrector.len();
    let first = previous_means.is_empty();
    let count = if first { 1 } else { previous_count[0] + 1 };
    let status = &status[0];
    if limit[0] != 0 && count > limit[0] {
        if i == 0 {
            status.store(0, Relaxed);
        }
        return;
    }
    if let Some(out) = record.get_mut(thread::index_1d()) {
        *out = [count, u64::from(count == limit[0])];
        // A unit-step counter cannot pass the first inexact Float32 integer.
        if count > 1 << 24 {
            status.fetch_min(COUNT_NOT_REPRESENTABLE, Relaxed);
        }
    }
    let count = count as f32;
    let mean = |index: usize| if first { 0.0 } else { previous_means[index] };
    if let Some(out) = means.get_mut(thread::index_1d()) {
        let x = if i < m {
            measurements[i]
        } else {
            corrector[i - m]
        };
        admit(x, i as u32 + 1, status);
        let old = mean(i);
        *out = add_rn_f32(old, div_rn_f32(x - old, count));
        admit(*out, NONFINITE_COVARIANCE, status);
    }
    let weight = div_rn_f32(count - 1.0, count);
    let (row, column) = (i / n, i % n);
    if let Some(out) = cross.get_mut(thread::index_1d()) {
        let a = measurements[row] - mean(row);
        let b = corrector[column] - mean(m + column);
        let old = if first { 0.0 } else { previous_cross[i] };
        *out = fma_rn_f32(mul_rn_f32(weight, a), b, old);
        admit(*out, NONFINITE_COVARIANCE, status);
    }
    if let Some(out) = covariance.get_mut(thread::index_1d()) {
        // Both triangles use the upper triangle's multiplication order.
        let (r, c) = (row.min(column), row.max(column));
        let a = corrector[r] - mean(m + r);
        let b = corrector[c] - mean(m + c);
        let old = if first { 0.0 } else { previous_covariance[i] };
        *out = fma_rn_f32(mul_rn_f32(weight, a), b, old);
        admit(*out, NONFINITE_COVARIANCE, status);
    }
}

struct Factor<'a> {
    data: &'a [DeviceAtomicF32],
    order: usize,
}

impl Factor<'_> {
    #[inline(always)]
    fn get(&self, row: usize, column: usize) -> f32 {
        self.data[row * self.order + column].load(Relaxed)
    }

    #[inline(always)]
    fn coefficient(&self, row: usize, column: usize) -> f32 {
        let mut sum = 0.0;
        for k in 0..column {
            sum = add_rn_f32(sum, mul_rn_f32(self.get(row, k), self.get(column, k)));
        }
        self.get(row, column) - sum
    }

    #[inline(always)]
    fn solve(
        &self,
        row: &[DeviceAtomicF32],
        cross: &[f32],
        normalization: f32,
        gain: f32,
        status: &DeviceAtomicU32,
    ) {
        for i in 0..self.order {
            let mut value = mul_rn_f32(mul_rn_f32(cross[i], normalization), gain);
            for (j, previous) in row[..i].iter().enumerate() {
                value -= mul_rn_f32(self.get(i, j), previous.load(Relaxed));
            }
            row[i].store(div_rn_f32(value, self.get(i, i)), Relaxed);
        }
        for i in (0..self.order).rev() {
            let mut value = row[i].load(Relaxed);
            for j in i + 1..self.order {
                value -= mul_rn_f32(self.get(j, i), row[j].load(Relaxed));
            }
            let coefficient = div_rn_f32(value, self.get(i, i));
            admit(coefficient, NONFINITE_SOLVE, status);
            row[i].store(coefficient, Relaxed);
        }
    }
}

#[inline(always)]
fn disposition(record: &[DeviceAtomicU64], code: u64, first: usize, second: usize) {
    record[0].store(code, Relaxed);
    record[1].store(first as u64, Relaxed);
    record[2].store(second as u64, Relaxed);
}

// Lane zero scans in the same order as the CPU so the first insufficient
// variance and the first pair attaining the largest correlation are stable.
#[inline(always)]
fn condition(
    factor: &Factor<'_>,
    properties: &[f32],
    record: &[DeviceAtomicU64],
    metrics: &[DeviceAtomicF32],
    status: &DeviceAtomicU32,
) {
    let mut minimum = factor.get(0, 0);
    let mut maximum = minimum;
    let mut insufficient = None;
    for i in 0..factor.order {
        let variance = factor.get(i, i);
        minimum = minimum.min(variance);
        maximum = maximum.max(variance);
        if variance < properties[0] {
            insufficient.get_or_insert(i);
        }
    }
    metrics[0].store(minimum, Relaxed);
    metrics[1].store(maximum, Relaxed);
    if let Some(i) = insufficient {
        disposition(record, 2, i, i);
        return;
    }
    let mut largest = 0.0;
    let mut pair = (0, 0);
    for row in 0..factor.order {
        let deviation = sqrt_rn_f32(factor.get(row, row));
        for col in row + 1..factor.order {
            let covariance = factor.get(row, col);
            let correlation = div_rn_f32(
                div_rn_f32(covariance.abs(), deviation),
                sqrt_rn_f32(factor.get(col, col)),
            );
            if !correlation.is_finite() {
                status.store(NONFINITE_CORRELATION, Relaxed);
                return;
            }
            if correlation > largest {
                largest = correlation;
                pair = (row, col);
            }
        }
    }
    metrics[2].store(largest, Relaxed);
    if largest > properties[1] {
        disposition(record, 3, pair.0, pair.1);
    }
}

#[inline(always)]
fn pivot(
    factor: &Factor<'_>,
    i: usize,
    minimum_ratio: f32,
    record: &[DeviceAtomicU64],
    metrics: &[DeviceAtomicF32],
    status: &DeviceAtomicU32,
) {
    let coefficient = factor.coefficient(i, i);
    if !coefficient.is_finite() {
        status.store(NONFINITE_FACTOR, Relaxed);
    } else if coefficient <= 0.0 {
        metrics[3].store(0.0, Relaxed);
        disposition(record, 4, i, i);
    } else {
        let ratio = div_rn_f32(coefficient, metrics[1].load(Relaxed));
        let previous = if i == 0 {
            1.0
        } else {
            metrics[3].load(Relaxed)
        };
        metrics[3].store(ratio.min(previous), Relaxed);
        if !ratio.is_finite() {
            status.store(NONFINITE_FACTOR, Relaxed);
        } else if ratio < minimum_ratio {
            disposition(record, 5, i, i);
        } else {
            factor.data[i * factor.order + i].store(sqrt_rn_f32(coefficient), Relaxed);
        }
    }
}

// A single workgroup factors one column at a time in place, then solves
// independent measurement rows directly in the candidate publication slot.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn docrime_interaction_matrix_f32(
    properties: &[f32],
    scratch: &[DeviceAtomicF32],
    matrix: &[DeviceAtomicF32],
    record: &[DeviceAtomicU64],
    metrics: &[DeviceAtomicF32],
    status: &[DeviceAtomicU32],
    cross: &[f32],
    covariance: &[f32],
    count: &[u64],
    order: u32,
) {
    let lane = thread::index_1d().get();
    let stride = blockDim_x() as usize;
    let status = &status[0];
    let n = order as usize;
    let samples = count[0];
    let divisor = samples.saturating_sub(1);
    let normalization = div_rn_f32(1.0, divisor.max(1) as f32);
    let factor = Factor {
        data: scratch,
        order: n,
    };
    if lane == 0 {
        disposition(record, u64::from(samples < 2), 0, 0);
        record[3].store(samples, Relaxed);
        for metric in metrics {
            metric.store(0.0, Relaxed);
        }
        if divisor as f32 as u64 != divisor {
            status.fetch_min(COUNT_NOT_REPRESENTABLE, Relaxed);
        }
    }
    for i in (lane..cross.len()).step_by(stride) {
        admit(cross[i], i as u32, status);
    }
    for i in (lane..covariance.len()).step_by(stride) {
        let x = covariance[i];
        admit(x, (cross.len() + i) as u32, status);
        let (row, col) = (i / n, i % n);
        if col > row && x != covariance[col * n + row] {
            status.fetch_min((cross.len() + covariance.len() + i) as u32, Relaxed);
        }
        scratch[i].store(mul_rn_f32(x, normalization), Relaxed);
    }
    sync_threads();
    if status.load(Relaxed) != u32::MAX {
        return;
    }
    sync_threads();
    if lane == 0 && samples >= 2 {
        condition(&factor, properties, record, metrics, status);
    }
    sync_threads();
    if status.load(Relaxed) != u32::MAX {
        return;
    }
    let valid = record[0].load(Relaxed) == 0;
    sync_threads();
    if valid {
        for column in 0..n {
            if lane == 0 {
                pivot(&factor, column, properties[2], record, metrics, status);
            }
            sync_threads();
            if status.load(Relaxed) != u32::MAX || record[0].load(Relaxed) != 0 {
                break;
            }
            for row in (column + 1 + lane..n).step_by(stride) {
                let coefficient = factor.coefficient(row, column);
                let value = div_rn_f32(coefficient, factor.get(column, column));
                // A nonfinite off-diagonal necessarily fails its row's diagonal
                // dot product. Deferring that check preserves first-row priority.
                scratch[row * n + column].store(value, Relaxed);
            }
            sync_threads();
        }
    }
    if status.load(Relaxed) != u32::MAX {
        return;
    }
    if record[0].load(Relaxed) != 0 {
        for i in (lane..matrix.len()).step_by(stride) {
            matrix[i].store(0.0, Relaxed);
        }
        return;
    }
    for row in (lane..cross.len() / n).step_by(stride) {
        let range = row * n..(row + 1) * n;
        factor.solve(
            &matrix[range.clone()],
            &cross[range],
            normalization,
            properties[3],
            status,
        );
    }
}
