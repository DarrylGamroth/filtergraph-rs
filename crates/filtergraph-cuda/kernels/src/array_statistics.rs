use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicF32, DeviceAtomicU32};
use cuda_device::float::{div_rn_f64, fma_rn_f64, sqrt_rn_f64};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread};

const FINITE: u32 = 0;
const SLIDING: u32 = 1;
const EXPONENTIAL: u32 = 2;

const NONFINITE_INPUT: u32 = 1;
const COUNT_OVERFLOW: u32 = 2;
const NONFINITE_OUTPUT: u32 = 3;

#[inline(always)]
fn compensated_add(total: f64, correction: f64, x: f64) -> (f64, f64) {
    let next = total + x;
    let error = if total.abs() >= x.abs() {
        (total - next) + x
    } else {
        (x - next) + total
    };
    (next, correction + error)
}

#[inline(always)]
fn finite(previous: [f64; 3], x: f64, count: u64) -> [f64; 3] {
    let [sum, correction, m2] = previous;
    let (total, compensated) = compensated_add(sum, correction, x);
    let n = count as f64;
    let old = (count - 1) as f64;
    let next_mean = div_rn_f64(total, n) + div_rn_f64(compensated, n);
    let old_mean = div_rn_f64(sum, old) + div_rn_f64(correction, old);
    [
        total,
        compensated,
        fma_rn_f64(x - old_mean, x - next_mean, m2),
    ]
}

#[inline(always)]
fn exponential(previous: [f64; 3], x: f64, alpha: f64) -> [f64; 3] {
    let [sum, correction, m2] = previous;
    let beta = 1.0 - alpha;
    let scaled = beta * sum;
    let mut correction = fma_rn_f64(beta, correction, fma_rn_f64(beta, sum, -scaled));
    let term = alpha * x;
    correction += fma_rn_f64(alpha, x, -term);
    let (total, correction) = compensated_add(scaled, correction, term);
    let delta = x - (sum + previous[1]);
    [
        total,
        correction,
        beta * fma_rn_f64(alpha * delta, delta, m2),
    ]
}

#[inline(always)]
fn sliding(
    history: &[f32],
    x: f64,
    index: usize,
    stride: usize,
    previous_count: u64,
    window: u64,
) -> [f64; 3] {
    let retained = previous_count.min(window) as usize;
    let overwrite = if previous_count >= window {
        (previous_count % window) as usize
    } else {
        retained
    };
    let n = (previous_count + 1).min(window) as f64;
    let (mut total, mut correction) = (0.0, 0.0);
    // Preserve physical ring-slot order and add the incoming sample last.
    for slot in 0..retained {
        if slot != overwrite {
            (total, correction) =
                compensated_add(total, correction, history[slot * stride + index] as f64);
        }
    }
    (total, correction) = compensated_add(total, correction, x);
    let mean = div_rn_f64(total, n) + div_rn_f64(correction, n);
    let (mut squares, mut compensation) = (0.0, 0.0);
    for slot in 0..retained {
        if slot != overwrite {
            let delta = history[slot * stride + index] as f64 - mean;
            (squares, compensation) = compensated_add(squares, compensation, delta * delta);
        }
    }
    let delta = x - mean;
    (squares, compensation) = compensated_add(squares, compensation, delta * delta);
    [total, correction, squares + compensation]
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn array_statistics_f32(
    samples: &[f32],
    history: &[f32],
    previous: &[[f64; 3]],
    previous_count: &[u64],
    alpha: &[f64],
    window: &[u64],
    mut candidate: DisjointSlice<[f64; 3]>,
    mut mean: DisjointSlice<f32>,
    mut variance: DisjointSlice<f32>,
    mut stddev: DisjointSlice<f32>,
    mut sample_count: DisjointSlice<u64>,
    mut flags: DisjointSlice<[u8; 2]>,
    status: &[DeviceAtomicU32],
    mode: u32,
    primed: u32,
) {
    let index = thread::index_1d();
    let i = index.get();
    let Some(mean) = mean.get_mut(index) else {
        return;
    };
    let count_before = if primed == 0 { 0 } else { previous_count[0] };
    let frozen = mode == FINITE && count_before == window[0];
    if !frozen && !samples[i].is_finite() {
        status[0].fetch_min(NONFINITE_INPUT, Relaxed);
        return;
    }
    let count = if frozen {
        count_before
    } else if let Some(count) = count_before.checked_add(1) {
        count
    } else {
        status[0].fetch_min(COUNT_OVERFLOW, Relaxed);
        return;
    };
    let [sum, correction, m2] = if frozen {
        previous[i]
    } else {
        let x = samples[i] as f64;
        if count == 1 {
            [x, 0.0, 0.0]
        } else if mode == FINITE {
            finite(previous[i], x, count)
        } else if mode == SLIDING {
            sliding(history, x, i, samples.len(), count_before, window[0])
        } else {
            exponential(previous[i], x, alpha[0])
        }
    };
    let n = if mode == SLIDING {
        count.min(window[0])
    } else {
        count
    };
    let exponential = mode == EXPONENTIAL;
    let valid = exponential || n >= 2;
    let mean_divisor = if exponential { 1.0 } else { n as f64 };
    let variance_divisor = if exponential {
        1.0
    } else {
        (n.max(2) - 1) as f64
    };
    let mu = (div_rn_f64(sum, mean_divisor) + div_rn_f64(correction, mean_divisor)) as f32;
    let v = if valid {
        div_rn_f64(m2, variance_divisor)
    } else {
        0.0
    };
    if !mu.is_finite() || !(v as f32).is_finite() || v < 0.0 {
        status[0].fetch_min(NONFINITE_OUTPUT, Relaxed);
        return;
    }
    *mean = mu;
    if let Some(variance) = variance.get_mut(thread::index_1d()) {
        *variance = v as f32;
    }
    if let Some(stddev) = stddev.get_mut(thread::index_1d()) {
        *stddev = sqrt_rn_f64(v) as f32;
    }
    if let Some(candidate) = candidate.get_mut(thread::index_1d()) {
        *candidate = [sum, correction, m2];
    }
    if let Some(sample_count) = sample_count.get_mut(thread::index_1d()) {
        *sample_count = count;
    }
    if let Some(flags) = flags.get_mut(thread::index_1d()) {
        *flags = [
            u8::from(mode == FINITE && count == window[0]),
            u8::from(valid),
        ];
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn commit_array_statistics_sample_f32(
    sample: &[f32],
    history: &[DeviceAtomicF32],
    sample_count: &[u64],
    window: &[u64],
    status: &[DeviceAtomicU32],
) {
    if status[0].load(Relaxed) != u32::MAX {
        return;
    }
    let i = thread::index_1d().get();
    if let Some(&value) = sample.get(i) {
        let slot = ((sample_count[0] - 1) % window[0]) as usize;
        history[slot * sample.len() + i].store(value, Relaxed);
    }
}
