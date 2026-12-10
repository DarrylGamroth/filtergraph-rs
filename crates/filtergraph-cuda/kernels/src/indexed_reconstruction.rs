use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::convert::cvt_f32_f16x2_lo;
use cuda_device::float::{fma_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

const OVERFLOW: u32 = 5;
const INCOMPLETE: u32 = 6;

// The admission lane consumes entries in packet order. This preserves CPU error
// precedence even when a single packet contains several distinct violations.
#[inline(always)]
fn validate(
    measurements: &[f32],
    columns: &[u32],
    count: u32,
    seen: &[DeviceAtomicU32],
    seen_count: &[DeviceAtomicU32],
    terminal: u32,
) -> u32 {
    if count as usize > measurements.len() {
        return 1;
    }
    let mut total = seen_count[0].load(Relaxed);
    for i in 0..count as usize {
        let Some(mark) = seen.get(columns[i] as usize) else {
            return 2;
        };
        if mark.load(Relaxed) != 0 {
            return 3;
        }
        if !measurements[i].is_finite() {
            return 4;
        }
        mark.store(1, Relaxed);
        total += 1;
    }
    seen_count[0].store(total, Relaxed);
    if terminal != 0 && total as usize != seen.len() {
        INCOMPLETE
    } else {
        0
    }
}

#[inline(always)]
#[cuda_device::device]
fn accumulate(
    measurements: &[f32],
    columns: &[u32],
    count: u32,
    matrix: &[f32],
    half: &[u16],
    scales: &[f32],
    mut candidate: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    first: u32,
) {
    // Terminal coverage is checked after arithmetic in the CPU declaration.
    let reason = status[0].load(Relaxed);
    if reason != 0 && reason != INCOMPLETE {
        return;
    }
    let index = thread::index_1d();
    let row = index.get();
    let rows = candidate.len();
    let Some(output) = candidate.get_mut(index) else {
        return;
    };
    let mut sum = if first != 0 { 0.0 } else { *output };
    for i in 0..count as usize {
        let element = columns[i] as usize * rows + row;
        let coefficient = if half.is_empty() {
            matrix[element]
        } else {
            mul_rn_f32(cvt_f32_f16x2_lo(half[element] as u32), scales[row])
        };
        sum = fma_rn_f32(coefficient, measurements[i], sum);
    }
    if sum.is_finite() {
        *output = sum
    } else {
        status[0].store(OVERFLOW, Relaxed);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn indexed_validate_f32(
    measurements: &[f32],
    columns: &[u32],
    count: &[u32],
    seen: &[DeviceAtomicU32],
    seen_count: &[DeviceAtomicU32],
    status: &[DeviceAtomicU32],
    terminal: u32,
) {
    if thread::index_1d().get() == 0 {
        status[0].store(
            validate(measurements, columns, count[0], seen, seen_count, terminal),
            Relaxed,
        );
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn indexed_accumulate_f32(
    measurements: &[f32],
    columns: &[u32],
    count: &[u32],
    matrix: &[f32],
    half: &[u16],
    scales: &[f32],
    candidate: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    first: u32,
) {
    accumulate(
        measurements,
        columns,
        count[0],
        matrix,
        half,
        scales,
        candidate,
        status,
        first,
    );
}

/// Single-workgroup route. All output coordinates share the admission barrier.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn indexed_reconstruct_f32(
    measurements: &[f32],
    columns: &[u32],
    count: &[u32],
    seen: &[DeviceAtomicU32],
    seen_count: &[DeviceAtomicU32],
    status: &[DeviceAtomicU32],
    matrix: &[f32],
    half: &[u16],
    scales: &[f32],
    candidate: DisjointSlice<f32>,
    first: u32,
    terminal: u32,
) {
    if thread::index_1d().get() == 0 {
        status[0].store(
            validate(measurements, columns, count[0], seen, seen_count, terminal),
            Relaxed,
        );
    }
    thread::sync_threads();
    accumulate(
        measurements,
        columns,
        count[0],
        matrix,
        half,
        scales,
        candidate,
        status,
        first,
    );
}
