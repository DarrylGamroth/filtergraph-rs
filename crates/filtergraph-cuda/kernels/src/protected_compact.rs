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

// One block per (mode, chunk), in mode-major order. Do not use atomic adds:
// the fixed reduction tree is part of the precision contract.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
#[expect(unsafe_code, reason = "block-local warp sums")]
pub fn compact_project(q: &[f32], y: &[f32], partial: &[DeviceAtomicF32]) {
    let t = thread::threadIdx_x() as usize;
    let b = thread::blockIdx_x() as usize;
    let mut i = (b % 32) * 256 + t;
    let mut v = 0.0;
    while i < y.len() {
        v = fma_rn_f32(q[b / 32 * y.len() + i], y[i], v);
        i += 8192;
    }
    v = warp_sum(v);
    static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
    // SAFETY: warp leaders write distinct slots, all reads follow the barrier.
    let s = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SUMS) };
    if t % 32 == 0 {
        unsafe { s.add(t / 32).write(v) };
    }
    thread::sync_threads();
    if t < 32 {
        let a = warp_sum(if t < 8 {
            unsafe { s.add(t).read() }
        } else {
            0.0
        });
        if t == 0 {
            partial[b].store(a, AtomicOrdering::Relaxed);
        }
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
