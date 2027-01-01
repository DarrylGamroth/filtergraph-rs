use cuda_device::atomic::{
    AtomicOrdering::Relaxed, BlockAtomicF32, DeviceAtomicF32, DeviceAtomicU32, DeviceAtomicU64,
};
use cuda_device::float::{add_rn_f32, div_rn_f32, fma_rn_f32, mul_rn_f32, sqrt_rn_f32};
use cuda_device::thread::{blockDim_x, sync_threads};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_contract, thread};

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

// Same panel width as the host capture and Julia CUDA. Each update reads
// two ordered groups of eight products from the completed panel.
const PANEL: usize = 16;
const THREADS: usize = 256;

struct Factor<'a> {
    data: &'a [BlockAtomicF32],
    order: usize,
}

impl Factor<'_> {
    #[inline(always)]
    fn get(&self, row: usize, column: usize) -> f32 {
        self.data[column * self.order + row].load(Relaxed)
    }
}

#[inline(always)]
fn disposition(record: &[DeviceAtomicU64], code: u64, first: usize, second: usize) {
    record[0].store(code, Relaxed);
    record[1].store(first as u64, Relaxed);
    record[2].store(second as u64, Relaxed);
}

// A warp checks variances and correlations in parallel. Ties select the
// first row, and a variance failure still precedes every correlation error.
#[inline(always)]
fn condition(
    covariance: &[f32],
    scale: f32,
    maxima: &[f32],
    n: usize,
    properties: &[f32],
    record: &[DeviceAtomicU64],
    metrics: &[DeviceAtomicF32],
    scratch: &[BlockAtomicF32],
    status: &DeviceAtomicU32,
    lane: usize,
) {
    let mut minimum = f32::INFINITY;
    let mut maximum = f32::NEG_INFINITY;
    let mut insufficient = u32::MAX;
    let mut largest = 0.0;
    let mut row = 0u32;
    for i in (lane..n).step_by(32) {
        let variance = mul_rn_f32(covariance[i * n + i], scale);
        minimum = minimum.min(variance);
        maximum = maximum.max(variance);
        if variance < properties[0] {
            insufficient = insufficient.min(i as u32);
        }
        if maxima[i] > largest {
            largest = maxima[i];
            row = i as u32;
        }
    }
    for offset in [16, 8, 4, 2, 1] {
        use cuda_device::warp::{shuffle_down, shuffle_down_f32};
        minimum = minimum.min(shuffle_down_f32(minimum, offset));
        maximum = maximum.max(shuffle_down_f32(maximum, offset));
        insufficient = insufficient.min(shuffle_down(insufficient, offset));
        let other = shuffle_down_f32(largest, offset);
        let partner = shuffle_down(row, offset);
        if other > largest || (other == largest && partner < row) {
            row = partner;
            largest = other;
        }
    }
    if lane == 0 {
        metrics[0].store(minimum, Relaxed);
        metrics[1].store(maximum, Relaxed);
        if insufficient != u32::MAX {
            disposition(record, 2, insufficient as usize, 0);
        } else {
            metrics[2].store(largest, Relaxed);
            if !largest.is_finite() {
                status.store(NONFINITE_CORRELATION, Relaxed);
            } else if largest > properties[1] {
                disposition(
                    record,
                    3,
                    row as usize,
                    scratch[row as usize].load(Relaxed) as usize,
                );
            }
        }
    }
}

// One warp per corrector coordinate. Validate the original sums before
// rounding and retain the first largest correlation in each row. The solve
// has not started, so the factor and output each have n spare elements.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn docrime_pairs_f32(
    partners: &[DeviceAtomicF32],
    maxima: &[DeviceAtomicF32],
    status: &[DeviceAtomicU32],
    cross: &[f32],
    covariance: &[f32],
    count: &[u64],
    order: u32,
) {
    let index = thread::index_1d().get();
    let n = order as usize;
    let row = index / 32;
    let lane = index % 32;
    if row >= n {
        return;
    }
    let status = &status[0];
    let divisor = count[0].saturating_sub(1);
    if index == 0 && divisor as f32 as u64 != divisor {
        status.fetch_min(COUNT_NOT_REPRESENTABLE, Relaxed);
    }
    for i in (index..cross.len()).step_by(n * 32) {
        admit(cross[i], i as u32, status);
    }
    let scale = div_rn_f32(1.0, divisor.max(1) as f32);
    let variance = |i: usize| mul_rn_f32(covariance[i * n + i], scale);
    let deviation = sqrt_rn_f32(variance(row));
    let mut largest = 0.0;
    let mut partner = 0;
    for col in (lane..n).step_by(32) {
        let i = row * n + col;
        let x = covariance[i];
        admit(x, (cross.len() + i) as u32, status);
        if col > row {
            if x != covariance[col * n + row] {
                status.fetch_min((cross.len() + covariance.len() + i) as u32, Relaxed);
            }
            let value = div_rn_f32(
                div_rn_f32(mul_rn_f32(x, scale).abs(), deviation),
                sqrt_rn_f32(variance(col)),
            );
            // Defer errors until after the sample count and variance checks.
            let value = if value.is_finite() {
                value
            } else {
                f32::INFINITY
            };
            if value > largest {
                largest = value;
                partner = col as u32;
            }
        }
    }
    for offset in [16, 8, 4, 2, 1] {
        let value = cuda_device::warp::shuffle_down_f32(largest, offset);
        let column = cuda_device::warp::shuffle_down(partner, offset);
        if value > largest || (value == largest && column < partner) {
            largest = value;
            partner = column;
        }
    }
    if lane == 0 {
        maxima[row].store(largest, Relaxed);
        // The square Float32 byte extent fits u32, so this index is exact.
        partners[row].store(partner as f32, Relaxed);
    }
}

#[inline(always)]
fn pivot(
    i: usize,
    coefficient: f32,
    minimum_ratio: f32,
    record: &[DeviceAtomicU64],
    maximum_variance: f32,
    minimum_pivot: &mut f32,
    status: &DeviceAtomicU32,
) -> f32 {
    if !coefficient.is_finite() {
        status.store(NONFINITE_FACTOR, Relaxed);
    } else if coefficient <= 0.0 {
        *minimum_pivot = 0.0;
        disposition(record, 4, i, i);
    } else {
        let ratio = div_rn_f32(coefficient, maximum_variance);
        *minimum_pivot = ratio.min(*minimum_pivot);
        if !ratio.is_finite() {
            status.store(NONFINITE_FACTOR, Relaxed);
        } else if ratio < minimum_ratio {
            disposition(record, 5, i, i);
        } else {
            return sqrt_rn_f32(coefficient);
        }
    }
    // Zero cannot be a valid Cholesky diagonal. It broadcasts rejection
    // to the other lanes without a second round of status loads.
    0.0
}

// Independent partial dot products run across the grid before the panel's
// dependent pivots. The unfinished lower triangle holds their ordered sums.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn docrime_update_f32(
    scratch: &[BlockAtomicF32],
    record: &[u64],
    status: &[DeviceAtomicU32],
    order: u32,
    start: u32,
) {
    if status[0].load(Relaxed) != u32::MAX || record[0] != 0 {
        return;
    }
    let n = order as usize;
    let base = start as usize;
    let index = thread::index_1d().get();
    let i = base + index % (n - base);
    let j = base + index / (n - base);
    // The final partial block can extend beyond the square. In that
    // case j >= n and the triangular test also excludes the padded lane.
    if i < j {
        return;
    }
    let factor = Factor {
        data: scratch,
        order: n,
    };
    let mut sum = if base == PANEL { 0.0 } else { factor.get(i, j) };
    for k in [base - PANEL, base - 8] {
        super::ordered_eight(
            |l| mul_rn_f32(factor.get(i, k + l), factor.get(j, k + l)),
            |term| sum = add_rn_f32(sum, term),
        );
    }
    scratch[j * n + i].store(sum, Relaxed);
}

// Keep the current panel's ordered dot products and coefficients on chip.
// Lane zero always owns the pivot. The whole block advances one pivot at a time.
#[inline(always)]
#[expect(
    unsafe_code,
    reason = "CUDA Oxide exposes shared storage through raw pointers"
)]
fn factor_panel(
    factor: &Factor<'_>,
    covariance: &[f32],
    base: usize,
    lane: usize,
    normalization: f32,
    minimum_ratio: f32,
    record: &[DeviceAtomicU64],
    maximum_variance: f32,
    minimum_pivot: &mut f32,
    status: &DeviceAtomicU32,
) {
    static mut TILE: SharedArray<f32, { THREADS * PANEL }> = SharedArray::UNINIT;
    static mut MATRIX: SharedArray<f32, { THREADS * PANEL }> = SharedArray::UNINIT;
    let n = factor.order;
    let width = (n - base).min(PANEL);
    let row = base + lane;
    // SAFETY: up to 16 columns, leading dimension 256. Only the lower
    // triangle of live rows is read. A barrier orders initialization,
    // each pivot broadcast and the solved column before its next use.
    let tile = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TILE) };
    let values = unsafe { SharedArray::as_raw_mut_ptr(&raw mut MATRIX) };
    for j in 0..width {
        if row < n && lane >= j {
            let x = mul_rn_f32(covariance[row * n + base + j], normalization);
            let sum = if base == 0 {
                0.0
            } else {
                factor.get(row, base + j)
            };
            unsafe {
                values.add(THREADS * j + lane).write(x);
                tile.add(THREADS * j + lane).write(sum);
            }
        }
    }
    sync_threads();
    for j in 0..width {
        let offset = lane + j;
        let row = base + offset;
        let mut coefficient = 0.0;
        if row < n {
            let index = THREADS * j + offset;
            let mut sum = unsafe { tile.add(index).read() };
            for k in 0..j {
                let a = unsafe { tile.add(THREADS * k + offset).read() };
                let b = unsafe { tile.add(THREADS * k + j).read() };
                sum = add_rn_f32(sum, mul_rn_f32(a, b));
            }
            coefficient = unsafe { values.add(index).read() } - sum;
            if lane == 0 {
                coefficient = pivot(
                    row,
                    coefficient,
                    minimum_ratio,
                    record,
                    maximum_variance,
                    minimum_pivot,
                    status,
                );
                unsafe { tile.add(index).write(coefficient) };
            }
        }
        sync_threads();
        let diagonal = unsafe { tile.add(THREADS * j + j).read() };
        if diagonal == 0.0 {
            break;
        }
        if row < n {
            if lane > 0 {
                coefficient = div_rn_f32(coefficient, diagonal);
                unsafe { tile.add(THREADS * j + offset).write(coefficient) };
            }
            factor.data[(base + j) * n + row].store(coefficient, Relaxed);
        }
        sync_threads();
    }
}

// Factorization has column dependencies within a single block.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn docrime_factor_f32(
    properties: &[f32],
    scratch: &[BlockAtomicF32],
    maxima: &[f32],
    record: &[DeviceAtomicU64],
    metrics: &[DeviceAtomicF32],
    status: &[DeviceAtomicU32],
    covariance: &[f32],
    count: &[u64],
    order: u32,
    start: u32,
) {
    let lane = thread::index_1d().get();
    let stride = blockDim_x() as usize;
    let status = &status[0];
    let n = order as usize;
    let base = start as usize;
    let samples = count[0];
    let divisor = samples.saturating_sub(1);
    let normalization = div_rn_f32(1.0, divisor.max(1) as f32);
    let factor = Factor {
        data: scratch,
        order: n,
    };
    if status.load(Relaxed) != u32::MAX {
        return;
    }
    sync_threads();
    if base == 0 && lane == 0 {
        disposition(record, u64::from(samples < 2), 0, 0);
        record[3].store(samples, Relaxed);
        for metric in metrics {
            metric.store(0.0, Relaxed);
        }
    }
    if base == 0 && lane < 32 && samples >= 2 {
        condition(
            covariance,
            normalization,
            maxima,
            n,
            properties,
            record,
            metrics,
            scratch,
            status,
            lane,
        );
    }
    sync_threads();
    if status.load(Relaxed) != u32::MAX {
        return;
    }
    let eligible = record[0].load(Relaxed) == 0;
    sync_threads();
    if eligible {
        // Carry the minimum across captured launches. The first pivot
        // failure stops all subsequent panels through the disposition.
        // Tall panels use strided rows until the remainder fits on chip.
        let maximum_variance = metrics[1].load(Relaxed);
        let mut minimum_pivot = if base == 0 {
            1.0
        } else {
            metrics[3].load(Relaxed)
        };
        if n - base <= THREADS {
            factor_panel(
                &factor,
                covariance,
                base,
                lane,
                normalization,
                properties[2],
                record,
                maximum_variance,
                &mut minimum_pivot,
                status,
            );
        } else {
            for column in base..n.min(base + PANEL) {
                for row in (column + lane..n).step_by(stride) {
                    let mut sum = if base == 0 {
                        0.0
                    } else {
                        factor.get(row, column)
                    };
                    for j in base..column {
                        sum =
                            add_rn_f32(sum, mul_rn_f32(factor.get(row, j), factor.get(column, j)));
                    }
                    let x = mul_rn_f32(covariance[row * n + column], normalization);
                    let coefficient = if row == column {
                        pivot(
                            column,
                            x - sum,
                            properties[2],
                            record,
                            maximum_variance,
                            &mut minimum_pivot,
                            status,
                        )
                    } else {
                        x - sum
                    };
                    scratch[column * n + row].store(coefficient, Relaxed);
                }
                sync_threads();
                let diagonal = factor.get(column, column);
                if diagonal == 0.0 {
                    break;
                }
                for row in (column + 1 + lane..n).step_by(stride) {
                    scratch[column * n + row]
                        .store(div_rn_f32(factor.get(row, column), diagonal), Relaxed);
                }
                sync_threads();
            }
        }
        if lane == 0 {
            metrics[3].store(minimum_pivot, Relaxed);
        }
    }
}

// Each lane advances one coordinate. Earlier panels are already solved.
// Within a panel broadcast each new quotient to its dependent lanes.
#[inline(always)]
fn forward_substitution(
    factor: &[f32],
    row: &[BlockAtomicF32],
    cross: &[f32],
    normalization: f32,
    scale: f32,
) {
    let lane = thread::threadIdx_x() as usize;
    let n = row.len();
    for base in (0..n).step_by(32) {
        let i = base + lane;
        let mut value = 0.0;
        if i < n {
            value = mul_rn_f32(mul_rn_f32(cross[i], normalization), scale);
            for block in (0..base).step_by(32) {
                // Expose independent loads without changing subtraction order.
                for k in [0, 8, 16, 24] {
                    super::ordered_eight(
                        |l| {
                            let j = block + k + l;
                            mul_rn_f32(factor[j * n + i], row[j].load(Relaxed))
                        },
                        |v| value -= v,
                    );
                }
            }
        }
        let diagonal = if i < n { factor[i * n + i] } else { 1.0 };
        for source in 0..(n - base).min(32) {
            let dependent = i < n && lane > source;
            let coefficient = if dependent {
                factor[(base + source) * n + i]
            } else {
                0.0
            };
            if lane == source {
                value = div_rn_f32(value, diagonal);
            }
            let x = cuda_device::warp::shuffle_f32(value, source as u32);
            if dependent {
                value -= mul_rn_f32(coefficient, x);
            }
        }
        if i < n {
            row[i].store(value, Relaxed);
        }
        sync_threads();
    }
}

// Upper-triangular rows depend on their immediate successor. Read the
// products in parallel and subtract in increasing coordinate order.
#[inline(always)]
fn back_substitution(factor: &[f32], row: &[BlockAtomicF32], i: usize, mut value: f32) -> f32 {
    let n = row.len();
    let lane = thread::threadIdx_x() as usize;
    let diagonal = factor[i * n + i];
    for base in (i + 1..n).step_by(64) {
        let j = base + lane;
        let product = |k: usize| {
            if k < n {
                mul_rn_f32(factor[i * n + k], row[k].load(Relaxed))
            } else {
                0.0
            }
        };
        let first = product(j);
        let second = product(j + 32);
        for k in 0..32 {
            value -= cuda_device::warp::shuffle_f32(first, k);
        }
        if base + 32 < n {
            for k in 0..32 {
                value -= cuda_device::warp::shuffle_f32(second, k);
            }
        }
    }
    div_rn_f32(value, diagonal)
}

#[launch_contract(domain = 1, block = (32, 1, 1))]
#[kernel]
pub fn docrime_interaction_matrix_f32(
    properties: &[f32],
    factor: &[f32],
    matrix: &[BlockAtomicF32],
    record: &[u64],
    status: &[DeviceAtomicU32],
    cross: &[f32],
    order: u32,
) {
    let lane = thread::threadIdx_x() as usize;
    let n = order as usize;
    let measurements = cross.len() / n;
    let status = &status[0];
    if cuda_device::warp::shuffle(status.load(Relaxed), 0) != u32::MAX {
        return;
    }
    let start = thread::blockIdx_x() as usize;
    let stride = thread::gridDim_x() as usize;
    for measurement in (start..measurements).step_by(stride) {
        let offset = measurement * n;
        let row = &matrix[offset..offset + n];
        if record[0] != 0 {
            for i in (lane..n).step_by(32) {
                row[i].store(0.0, Relaxed);
            }
            continue;
        }
        let normalization = div_rn_f32(1.0, (record[3] - 1) as f32);
        forward_substitution(
            factor,
            row,
            &cross[offset..offset + n],
            normalization,
            properties[3],
        );
        for i in (0..n).rev() {
            let initial = if lane == 0 { row[i].load(Relaxed) } else { 0.0 };
            let x = back_substitution(factor, row, i, initial);
            if lane == 0 {
                admit(x, NONFINITE_SOLVE, status);
                row[i].store(x, Relaxed);
            }
            sync_threads();
        }
    }
}
