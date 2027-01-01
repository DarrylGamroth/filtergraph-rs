use super::reconstruction::ProjectionSum;
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::convert::cvt_f32_f16x2_lo;
use cuda_device::float::{add_rn_f64, fma_rn_f32, fma_rn_f64, mul_rn_f32, mul_rn_f64};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread, warp};

const NONFINITE_INPUT: u32 = 1;
const NONFINITE_OUTPUT: u32 = 2;

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn pyramid_reconstruction_f32(
    signal: &[[f32; 2]],
    matrix: &[f32],
    mut reconstructed: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    rows: u32,
) {
    let index = thread::index_1d();
    let row = index.get();
    let status = &status[0];
    if signal
        .get(row)
        .is_some_and(|&[x, y]| !(x.is_finite() & y.is_finite()))
    {
        status.fetch_min(NONFINITE_INPUT, AtomicOrdering::Relaxed);
        return;
    }
    let Some(reconstructed) = reconstructed.get_mut(index) else {
        return;
    };
    let rows = rows as usize;
    let mut sum = ProjectionSum::default();
    // Matrix columns are all X coordinates followed by all Y coordinates.
    // Read pairs in-place from the upstream signal without repacking a frame.
    for (i, &[x, _]) in signal.iter().enumerate() {
        sum.accumulate(matrix[i * rows + row], x);
    }
    for (i, &[_, y]) in signal.iter().enumerate() {
        sum.accumulate(matrix[(i + signal.len()) * rows + row], y);
    }
    finish(reconstructed, sum.finish(), status);
}

/// Every lane in the warp must participate. Lane zero owns the rounded result.
#[inline(always)]
pub(super) fn warp_dot(lane: usize, columns: usize, pair: impl Fn(usize) -> (f32, f32)) -> f32 {
    let mut column = lane;
    let mut sum = 0.0;
    // Issue four independent load pairs before the dependent FMAs. The
    // fixed-size loop over these pairs was not unrolled by CUDA Oxide.
    let accumulate = |sum, (a, x): (f32, f32)| fma_rn_f64(f64::from(a), f64::from(x), sum);
    while column + 3 * 32 < columns {
        let a = pair(column);
        let b = pair(column + 32);
        let c = pair(column + 64);
        let d = pair(column + 96);
        sum = accumulate(sum, a);
        sum = accumulate(sum, b);
        sum = accumulate(sum, c);
        sum = accumulate(sum, d);
        column += 4 * 32;
    }
    while column < columns {
        sum = accumulate(sum, pair(column));
        column += 32;
    }
    for stride in [16, 8, 4, 2, 1] {
        sum = add_rn_f64(sum, warp::shuffle_down_f64(sum, stride));
    }
    sum as f32
}

/// One block per row, matching the 32 partial sums in the CPU plan.
#[launch_contract(domain = 1, block = (32, 1, 1))]
#[kernel]
pub fn controller_feedback_f32(
    input: &[f32],
    matrix: &[f32],
    mut output: DisjointSlice<f32, thread::WarpIndex>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d().get();
    let status = &status[0];
    // Even lanes outside the projection validate their input. No individual
    // lane can exit early before the full-warp reduction.
    reject_input(input, index, status);
    let row = index / 32;
    if row >= output.len() {
        return;
    }
    let sum = warp_dot(index % 32, input.len(), |i| {
        (matrix[row * input.len() + i], input[i])
    });
    if let Some(index) = thread::warp_index() {
        finish(output.get_mut(index).unwrap(), sum, status);
    }
}

/// Two-axis FP32 command or centroid calibration, rounded once at the output.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn tip_tilt_to_actuators_f32(
    input: &[f32],
    matrix: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let row = index.get();
    let status = &status[0];
    if reject_input(input, row, status) {
        return;
    }
    if let Some(output) = output.get_mut(index) {
        let x = mul_rn_f64(f64::from(matrix[2 * row]), f64::from(input[0]));
        let value = fma_rn_f64(f64::from(matrix[2 * row + 1]), f64::from(input[1]), x);
        finish(output, value as f32, status);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn pyramid_pupil_reconstruction_f32(
    pixels: &[f32],
    matrix: &[f32],
    mut reconstructed: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    rows: u32,
) {
    let index = thread::index_1d();
    let row = index.get();
    let status = &status[0];
    if reject_input(pixels, row, status) {
        return;
    }
    let Some(reconstructed) = reconstructed.get_mut(index) else {
        return;
    };
    let rows = rows as usize;
    let mut sum = ProjectionSum::default();
    for (column, &value) in pixels.iter().enumerate() {
        sum.accumulate(matrix[column * rows + row], value);
    }
    finish(reconstructed, sum.finish(), status);
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn dense_reconstruction_scaled_f16(
    pixels: &[f32],
    matrix: &[u16],
    scales: &[f32],
    mut reconstructed: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let row = index.get();
    let status = &status[0];
    if reject_input(pixels, row, status) {
        return;
    }
    let Some(reconstructed) = reconstructed.get_mut(index) else {
        return;
    };
    let rows = scales.len();
    let scale = scales[row];
    let mut sum = 0.0;
    for (column, &value) in pixels.iter().enumerate() {
        let coefficient = cvt_f32_f16x2_lo(matrix[column * rows + row] as u32);
        sum = fma_rn_f32(mul_rn_f32(coefficient, scale), value, sum);
    }
    finish(reconstructed, sum, status);
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn structured_reconstruction_f32(
    input: &[f32],
    columns: &[u32],
    scales: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let row = index.get();
    let status = &status[0];
    if reject_input(input, row, status) {
        return;
    }
    if let Some(output) = output.get_mut(index) {
        let value = if let Some(&column) = columns.get(row) {
            input[column as usize]
        } else {
            let scale = scales[if scales.len() == 1 { 0 } else { row }];
            mul_rn_f32(scale, input[row])
        };
        finish(output, value, status);
    }
}

#[inline(always)]
fn reject_input(input: &[f32], index: usize, status: &DeviceAtomicU32) -> bool {
    if input.get(index).is_some_and(|value| !value.is_finite()) {
        status.fetch_min(NONFINITE_INPUT, AtomicOrdering::Relaxed);
        return true;
    }
    false
}

#[inline(always)]
fn finish(output: &mut f32, value: f32, status: &DeviceAtomicU32) {
    if value.is_finite() {
        *output = value;
    } else {
        status.fetch_min(NONFINITE_OUTPUT, AtomicOrdering::Relaxed);
    }
}

/// Verify grouped GEMV stayed in the range for which both sum orders are finite.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn validate_group_pupil_gemv_f32(
    input: &[f32],
    output: &[f32],
    status: &[DeviceAtomicU32],
    bound: f32,
) {
    let index = thread::index_1d().get();
    if input
        .get(index)
        .is_some_and(|x| !x.is_finite() || x.abs() > bound)
    {
        status[0].fetch_min(NONFINITE_INPUT, AtomicOrdering::Relaxed);
    } else if output.get(index).is_some_and(|x| !x.is_finite()) {
        status[0].fetch_min(NONFINITE_OUTPUT, AtomicOrdering::Relaxed);
    }
}
