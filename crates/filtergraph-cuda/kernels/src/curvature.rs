use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, div_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

const NONFINITE_INPUT: u32 = 1;
const NONFINITE_OUTPUT: u32 = 2;

// The host admits the signature and validates the geometry and calibration.
// Launch over max(input.len(), output.len()) so unused samples are checked.
// The atomic minimum makes input rejection take priority across all blocks.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn curvature_paired_channel_f32(
    input: &[f32],
    support: &[u8],
    reference: &[f32],
    scales: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    offsets: &[u32],
    rows: u32,
    columns: u32,
    plus_origin: u32,
    minus_origin: u32,
) {
    let Some(status) = status.first() else {
        return;
    };
    let index = thread::index_1d();
    let i = index.get();
    if reject_nonfinite_input(input, i, status) {
        return;
    }
    let Some(signal) = output.get_mut(index) else {
        return;
    };

    // The host caps the signal grid and input area below u32::MAX.
    let row = i as u32 % rows;
    let column = i as u32 / rows;
    let calibration_index = (row * columns + column) as usize;
    if support[calibration_index] == 0 {
        *signal = 0.0;
        return;
    }
    let channel = offsets[i];
    store_signal(
        signal,
        input[(plus_origin + channel) as usize],
        input[(minus_origin + channel) as usize],
        scales,
        reference[calibration_index],
        status,
    );
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn curvature_paired_image_f32(
    input: &[f32],
    support: &[u8],
    reference: &[f32],
    scales: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    rows: u32,
    columns: u32,
    plus_origin: u32,
    minus_origin: u32,
    tile_rows: u32,
    tile_columns: u32,
    input_columns: u32,
) {
    let Some(status) = status.first() else {
        return;
    };
    let index = thread::index_1d();
    let i = index.get();
    if reject_nonfinite_input(input, i, status) {
        return;
    }
    let Some(signal) = output.get_mut(index) else {
        return;
    };

    let row = i as u32 % rows;
    let column = i as u32 / rows;
    let calibration_index = (row * columns + column) as usize;
    if support[calibration_index] == 0 {
        *signal = 0.0;
        return;
    }
    let mut plus = 0.0;
    let mut minus = 0.0;
    // Preserve the CPU's column-then-row tile summation order.
    for local_column in 0..tile_columns {
        for local_row in 0..tile_rows {
            let r = row * tile_rows + local_row;
            let c = column * tile_columns + local_column;
            let offset = r * input_columns + c;
            plus = add_rn_f32(plus, input[(plus_origin + offset) as usize]);
            minus = add_rn_f32(minus, input[(minus_origin + offset) as usize]);
        }
    }
    store_signal(
        signal,
        plus,
        minus,
        scales,
        reference[calibration_index],
        status,
    );
}

#[inline(always)]
fn reject_nonfinite_input(input: &[f32], i: usize, status: &DeviceAtomicU32) -> bool {
    if input.get(i).is_some_and(|value| !value.is_finite()) {
        status.fetch_min(NONFINITE_INPUT, AtomicOrdering::Relaxed);
        return true;
    }
    false
}

#[inline(always)]
fn store_signal(
    signal: &mut f32,
    plus: f32,
    minus: f32,
    scales: &[f32],
    reference: f32,
    status: &DeviceAtomicU32,
) {
    let value = paired_value(
        mul_rn_f32(scales[0], plus),
        mul_rn_f32(scales[1], minus),
        reference,
    );
    if value.is_finite() {
        *signal = value;
    } else {
        status.fetch_min(NONFINITE_OUTPUT, AtomicOrdering::Relaxed);
    }
}

#[inline(always)]
fn paired_value(plus: f32, minus: f32, reference: f32) -> f32 {
    if !(plus.is_finite() && minus.is_finite()) {
        return f32::NAN;
    }
    let total = add_rn_f32(plus, minus);
    if total <= f32::EPSILON {
        return 0.0;
    }
    let difference = plus - minus;
    if total.is_finite() && difference.is_finite() {
        return div_rn_f32(difference, add_rn_f32(total, f32::EPSILON)) - reference;
    }
    let scale = plus.abs().max(minus.abs());
    let a = div_rn_f32(plus, scale);
    let b = div_rn_f32(minus, scale);
    let denominator = add_rn_f32(add_rn_f32(a, b), div_rn_f32(f32::EPSILON, scale));
    div_rn_f32(a - b, denominator) - reference
}
