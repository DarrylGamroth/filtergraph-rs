use cuda_device::atomic::{AtomicOrdering, DeviceAtomicF32, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, fma_rn_f32};
use cuda_device::{DisjointSlice, SharedArray, kernel, launch_contract, thread, warp};

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn compact_narrow(input: &[f32], mut dest: DisjointSlice<u16>, status: &[DeviceAtomicU32]) {
    let index = thread::index_1d();
    let i = index.get();
    if let Some(slot) = dest.get_mut(index) {
        let x = input[i];
        if !x.is_finite() || x.abs() >= 65520.0 {
            status[0].fetch_min(1, AtomicOrdering::Relaxed);
        }
        *slot = (x as f16).to_bits();
    }
}

#[inline(always)]
fn warp_sum(mut x: f32) -> f32 {
    for d in [16, 8, 4, 2, 1] {
        x = add_rn_f32(x, warp::shuffle_down_f32(x, d));
    }
    x
}

// All threads in the block follow one FP32 tree, including zero-padded
// tails. Only lane zero consumes the result.
#[inline(always)]
#[expect(unsafe_code, reason = "block-local warp sums")]
fn block_sum(value: f32) -> f32 {
    let t = thread::threadIdx_x() as usize;
    let v = warp_sum(value);
    static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
    // SAFETY: eight warp leaders write distinct slots before the barrier.
    let s = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS) };
    if t % 32 == 0 {
        unsafe { s.add(t / 32).write(v) };
    }
    thread::sync_threads();
    if t < 32 {
        warp_sum(if t < 8 {
            unsafe { s.add(t).read() }
        } else {
            0.
        })
    } else {
        0.
    }
}

#[inline(always)]
fn project_chunk(q: &[f32], y: &[f32], partial: &[DeviceAtomicF32], b: usize) {
    let t = thread::threadIdx_x() as usize;
    let mut i = (b % 32) * 256 + t;
    let mut v = 0.0;
    while i < y.len() {
        v = fma_rn_f32(q[b / 32 * y.len() + i], y[i], v);
        i += 8192;
    }
    let a = block_sum(v);
    if t == 0 {
        partial[b].store(a, AtomicOrdering::Relaxed);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn compact_project(q: &[f32], y: &[f32], partial: &[DeviceAtomicF32]) {
    project_chunk(q, y, partial, thread::blockIdx_x() as usize);
}

// E*x and L*y share a grid but retain the same chunk boundaries and FMAs.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn piston_project_pair(
    e: &[f32],
    x: &[f32],
    target: &[DeviceAtomicF32],
    l: &[f32],
    y: &[f32],
    measured: &[DeviceAtomicF32],
) {
    let b = thread::blockIdx_x() as usize;
    if b < target.len() {
        project_chunk(e, x, target, b);
    } else {
        project_chunk(l, y, measured, b - target.len());
    }
}

// Tracking uses two levels of 256-way pairwise reduction. It has a
// different rounding contract from the 32-chunk differential piston step.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn tracking_parts(
    e: &[f32],
    l: &[f32],
    x: &[f32],
    y: &[f32],
    u: &[f32],
    partial: &[DeviceAtomicF32],
    status: &[DeviceAtomicU32],
    nx: u32,
    ny: u32,
) {
    let b = thread::blockIdx_x() as usize;
    let (nx, ny) = (nx as usize, ny as usize);
    let m = b / (nx + 2 * ny);
    let chunk = b % (nx + 2 * ny);
    let (matrix, source, index) = if chunk < nx {
        (e, x, chunk)
    } else if chunk < nx + ny {
        (l, y, chunk - nx)
    } else {
        (l, u, chunk - nx - ny)
    };
    let i = index * 256 + thread::threadIdx_x() as usize;
    let term = if i < source.len() {
        let v = source[i];
        if !v.is_finite() {
            status[0].fetch_min(1, AtomicOrdering::Relaxed);
        }
        matrix[m * source.len() + i] * v
    } else {
        0.
    };
    let sum = block_sum(term);
    if thread::threadIdx_x() == 0 {
        partial[b].store(sum, AtomicOrdering::Relaxed);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn tracking_finish(
    partial: &[f32],
    output: &[DeviceAtomicF32],
    status: &[DeviceAtomicU32],
    nx: u32,
    ny: u32,
) {
    let b = thread::blockIdx_x() as usize;
    let t = thread::threadIdx_x() as usize;
    let (nx, ny) = (nx as usize, ny as usize);
    let modes = output.len() / 3;
    let (offset, count) = match b / modes {
        0 => (0, nx),
        1 => (nx, ny),
        _ => (nx + ny, ny),
    };
    let start = (b % modes) * (nx + 2 * ny) + offset;
    let sum = block_sum(if t < count { partial[start + t] } else { 0. });
    if t == 0 {
        if !sum.is_finite() {
            status[0].fetch_min(2, AtomicOrdering::Relaxed);
        }
        output[b].store(sum, AtomicOrdering::Relaxed);
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
#[expect(unsafe_code, reason = "block-local protected coordinates")]
pub fn compact_restore(
    q: &[f32],
    target: &[f32],
    partial: &[f32],
    mut y: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let t = thread::threadIdx_x() as usize;
    static mut COEFF: SharedArray<f32, 32> = SharedArray::UNINIT;
    // SAFETY: at most 32 modes. Each warp leader owns four distinct slots.
    // All threads, including the last partial block, reach the barrier.
    let s = unsafe { SharedArray::as_raw_mut_ptr(&raw mut COEFF) };
    // Eight warps cover up to four modes each. Fetch all four partials
    // and targets before the reductions to avoid serial load dependencies.
    let modes = target.len();
    let warp = t / 32;
    let lane = t % 32;
    let load = |m: usize| {
        if m < modes {
            (partial[m * 32 + lane], target[m])
        } else {
            (0.0, 0.0)
        }
    };
    let a = load(warp);
    let b = load(warp + 8);
    let c = load(warp + 16);
    let d = load(warp + 24);
    let coeff = |(x, y)| add_rn_f32(y, -warp_sum(x));
    let values = [coeff(a), coeff(b), coeff(c), coeff(d)];
    if lane == 0 {
        for k in 0..4 {
            unsafe { s.add(warp + 8 * k).write(values[k]) };
        }
    }
    thread::sync_threads();
    let index = thread::index_1d();
    let i = index.get();
    let n = y.len();
    if let Some(slot) = y.get_mut(index) {
        let mut v = 0.0;
        // Unroll complete groups so the compiler can issue independent
        // column reads. Keep the ordered FMA chain for every mode count.
        macro_rules! group {
            ($($k:literal),*) => {
                $(if modes >= $k + 4 {
                    for j in $k..($k + 4) {
                        v = fma_rn_f32(q[j * n + i], unsafe { s.add(j).read() }, v);
                    }
                })*
            }
        }
        group!(0, 4, 8, 12, 16, 20, 24, 28);
        let mut j = modes / 4 * 4;
        while j < target.len() {
            v = fma_rn_f32(q[j * n + i], unsafe { s.add(j).read() }, v);
            j += 1;
        }
        *slot = add_rn_f32(*slot, v);
        if !slot.is_finite() {
            status[0].fetch_min(2, AtomicOrdering::Relaxed);
        }
    }
}

// One warp owns one (mode, plane row). The host passes contiguous complete
// rows of one plane and the corresponding global offset into the exposure.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn compact_row_partials(
    input: &[f32],
    right: &[f32],
    partials: &[DeviceAtomicF32],
    side: u32,
    start: u32,
    count: u32,
) {
    let tid = thread::index_1d().get();
    let lane = tid % 32;
    let row = start as usize + (tid / 32) % count as usize;
    let mode = tid / 32 / count as usize;
    let rows = input.len() / side as usize;
    let index = mode * rows + row;
    if index < partials.len() {
        let mut sum = 0.;
        let mut col = lane;
        while col < side as usize {
            sum = fma_rn_f32(
                right[index * side as usize + col],
                input[row * side as usize + col],
                sum,
            );
            col += 32;
        }
        let total = warp_sum(sum);
        if lane == 0 {
            partials[index].store(total, AtomicOrdering::Relaxed);
        }
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn compact_row_reduce(partials: &[f32], low: &[DeviceAtomicF32]) {
    let tid = thread::index_1d().get();
    let lane = tid % 32;
    let mode = tid / 32;
    if mode < low.len() {
        let rows = partials.len() / low.len();
        let mut i = lane;
        let mut sum = 0.;
        while i < rows {
            sum = add_rn_f32(sum, partials[mode * rows + i]);
            i += 32;
        }
        let total = warp_sum(sum);
        if lane == 0 {
            low[mode].store(total, AtomicOrdering::Relaxed);
        }
    }
}
