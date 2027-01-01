use cuda_device::atomic::{AtomicOrdering::Relaxed, DeviceAtomicU32};
use cuda_device::float::{fma_rn_f64, sqrt_rn_f64};
use cuda_device::{DisjointSlice, device, kernel, launch_contract, thread, warp};

#[path = "../../../filtergraph-algorithms/src/algorithms/deformable_mirror/rounded_limits.rs"]
mod rounded_limits;

#[device]
fn fused_multiply_add(a: f64, b: f64, c: f64) -> f64 {
    fma_rn_f64(a, b, c)
}

#[device]
fn square_root(value: f64) -> f64 {
    sqrt_rn_f64(value)
}

const POWER_LANES: usize = 256;

#[expect(
    unsafe_code,
    reason = "CUDA Oxide exposes shared storage through raw pointers"
)]
#[inline(always)]
fn power_sum(lane: usize, mut partial: f64) -> f64 {
    static mut SUMS: cuda_device::SharedArray<f64, 8> = cuda_device::SharedArray::UNINIT;
    for delta in [16, 8, 4, 2, 1] {
        partial += warp::shuffle_down_f64(partial, delta);
    }
    // SAFETY: the 256-thread block has eight warp leaders. Each writes
    // one disjoint entry. Both barriers are reached by the whole block,
    // separating reads from writes even across successive reductions.
    let sums = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut SUMS) };
    if lane % 32 == 0 {
        unsafe { sums.add(lane / 32).write(partial) };
    }
    thread::sync_threads();
    let mut total = 0.0;
    for i in 0..8 {
        total += unsafe { sums.add(i).read() };
    }
    thread::sync_threads();
    total
}

// Near the bound, count whole units of 2^(floor(log2(power)) - 48).
// The bound is integral in these units (Float32) and the nearby sum
// stays below 2^50, so both reductions are exact in Float64. Each
// discarded positive fraction contributes strictly less than one unit.
#[inline(always)]
fn near_power_fits(lane: usize, input: &[f32], gain: f64, power: f64) -> Option<bool> {
    let unit = f64::from_bits((power.to_bits() & (2047_u64 << 52)) - (48_u64 << 52));
    let limit = power / unit;
    let mut whole = 0.0;
    let mut tails = 0.0;
    let mut i = lane;
    while i < input.len() {
        let value = f64::from((f64::from(input[i]) * gain) as f32);
        let units = value * value / unit;
        let floor = (units as u64) as f64;
        whole += floor;
        if floor < units {
            tails += 1.0;
        }
        i += POWER_LANES;
    }
    let lower = power_sum(lane, whole);
    let upper = lower + power_sum(lane, tails);
    if upper <= limit {
        Some(true)
    } else if lower >= limit {
        Some(false)
    } else {
        None
    }
}

// Reproduce the reference seed only when an actuator straddles a
// rounding midpoint. Each warp loads 32 terms at once and adds them
// in command order. All warps obtain the same sum without atomics.
#[inline(always)]
fn ordered_power(lane: usize, input: &[f32]) -> f64 {
    let mut total = 0.0;
    for tile in input.chunks(32) {
        let value = f64::from(tile.get(lane % 32).copied().unwrap_or(0.0));
        let term = value * value;
        for source in 0..32 {
            total += warp::shuffle_f64(term, source);
        }
    }
    total
}

// Some(NaN) rejects nonfinite input. None requests the ordered algorithm.
#[inline(always)]
fn parallel_power_gain(lane: usize, input: &[f32], power: f64) -> Option<f64> {
    let guard = 2.0 * f64::EPSILON * input.len() as f64;
    let mut partial = 0.0;
    let mut i = lane;
    while i < input.len() {
        let value = f64::from(input[i]);
        partial += value * value;
        i += POWER_LANES;
    }
    let total = power_sum(lane, partial);
    if !total.is_finite() {
        return Some(f64::NAN);
    }
    if guard >= 0.001 {
        return None;
    }
    if total == 0.0 || total < power * (1.0 - guard) {
        return Some(1.0);
    }
    if power == 0.0 {
        return Some(0.0);
    }
    if total <= power * (1.0 + guard) && near_power_fits(lane, input, 1.0, power)? {
        return Some(1.0);
    }

    // For u = eps/2 and n*u < 0.00025, each nonnegative sum has
    // relative error <= n*u/(1-n*u). Taking the square root bounds
    // the relative gain difference by 1.01*n*u plus <16*u for division,
    // sqrt, both corrections and endpoint rounding. Enclose both paths.
    let mut radius = f64::EPSILON * input.len().max(32) as f64;
    let mut gain = sqrt_rn_f64(power / total).min(1.0);
    let mut attempt = 0;
    while attempt < 3 {
        gain *= match attempt {
            0 => 1.0,
            1 => 1.0 - f64::from(f32::EPSILON) / 2.0,
            _ => 1.0 - f64::from(f32::EPSILON),
        };
        attempt += 1;
        let lo = gain * (1.0 - radius);
        let hi = gain * (1.0 + radius);
        let mut energy = 0.0;
        let mut i = lane;
        while i < input.len() {
            // CUDA converts with round-to-nearest and gradual underflow.
            let value = f64::from(input[i]);
            let low = (value * lo) as f32;
            let high = (value * hi) as f32;
            if low.to_bits() != high.to_bits() {
                // A finite Float32 vector cannot overflow the Float64 sum.
                energy = f64::INFINITY;
                break;
            }
            let rounded = f64::from(low);
            energy += rounded * rounded;
            i += POWER_LANES;
        }
        let projected = power_sum(lane, energy);
        if projected < power * (1.0 - guard) {
            return Some(gain);
        }
        if !projected.is_finite() {
            // With identical endpoints the second pass cannot straddle.
            gain = sqrt_rn_f64(power / ordered_power(lane, input)).min(1.0);
            radius = 0.0;
            attempt = 0;
            continue;
        }
        if projected <= power * (1.0 + guard) && near_power_fits(lane, input, gain, power)? {
            return Some(gain);
        }
    }
    None
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn pdm_power_gain_f32(
    input: &[f32],
    mut gain: DisjointSlice<f64>,
    status: &[DeviceAtomicU32],
    max_power: f32,
) {
    let index = thread::index_1d();
    let candidate = parallel_power_gain(index.get(), input, f64::from(max_power));
    if let Some(out) = gain.get_mut(index) {
        match candidate {
            Some(value) if !value.is_finite() => status[0].store(1, Relaxed),
            Some(value) => *out = value,
            None => {
                *out = rounded_limits::power_gain(
                    input.len(),
                    |i| input[i],
                    max_power,
                    square_root,
                    |scale| {
                        input
                            .iter()
                            .fold(0.0, |total, &v| total + rounded_limits::square(v, scale))
                    },
                )
            }
        }
    }
}

// All eight warps need the same gain and the same candidate before the
// next ordered correction. Only the warp minima cross shared memory.
#[expect(
    unsafe_code,
    reason = "CUDA Oxide exposes shared storage through raw pointers"
)]
#[inline(always)]
fn reduce_warp_minima(lane: usize, value: f64) -> f64 {
    static mut MINIMA: cuda_device::SharedArray<f64, 8> = cuda_device::SharedArray::UNINIT;
    // SAFETY: exactly eight warps participate. Each leader owns one entry.
    // The barriers separate writes from reads, including across reductions.
    let values = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut MINIMA) };
    if lane % 32 == 0 {
        unsafe { values.add(lane / 32).write(value) };
    }
    thread::sync_threads();
    let mut result = f64::MAX;
    for warp in 0..8 {
        result = result.min(unsafe { values.add(warp).read() });
    }
    thread::sync_threads();
    result
}

#[inline(always)]
fn block_min(lane: usize, value: f64) -> f64 {
    reduce_warp_minima(lane, warp::reduce_min_f64(value))
}

// Keep the first violating edge in scan order. A warp with no
// violation contributes the sentinel 256. No floating-point arithmetic
// is needed in the common case of a whole tile of feasible edges.
#[expect(
    unsafe_code,
    reason = "CUDA Oxide exposes shared storage through raw pointers"
)]
#[inline(always)]
fn first_candidate(lane: usize, binds: bool) -> usize {
    static mut FIRST: cuda_device::SharedArray<u32, 8> = cuda_device::SharedArray::UNINIT;
    let mask = warp::ballot(binds);
    // SAFETY: one writer per warp. All lanes reach both barriers, so
    // each tile finishes reading shared indices before the next write.
    let indices = unsafe { cuda_device::SharedArray::as_raw_mut_ptr(&raw mut FIRST) };
    if lane % 32 == 0 {
        let index = if mask == 0 {
            256
        } else {
            lane as u32 + mask.trailing_zeros()
        };
        unsafe { indices.add(lane / 32).write(index) };
    }
    thread::sync_threads();
    let mut first = 256;
    for i in 0..8 {
        first = first.min(unsafe { indices.add(i).read() });
    }
    thread::sync_threads();
    first as usize
}

// Every ordered update picks a rounded ratio no greater than
// the incoming gain. Keep the two smallest distinct ratios and one edge
// attaining the minimum, to check whether its update is inevitable.
#[inline(always)]
fn initial_gain(
    lane: usize,
    len: usize,
    edge: impl Fn(usize) -> (f32, f32, f32) + Copy,
) -> (f64, bool) {
    use rounded_limits::{stroke_exceeds, widen};
    let mut ratio = 1.0;
    let mut next = 1.0;
    let mut limiting_difference = 0.0;
    let mut limiting_bound = 0.0;
    let mut needs_correction = false;
    let mut i = lane;
    while i < len {
        let (a, b, limit) = edge(i);
        let (a, b, limit) = (widen(a), widen(b), widen(limit));
        let difference = (a - b).abs();
        if difference > limit {
            let candidate = if limit == 0.0 {
                0.0
            } else {
                limit / difference
            };
            if candidate < ratio {
                next = ratio;
                ratio = candidate;
                limiting_difference = difference;
                limiting_bound = limit;
            } else if candidate > ratio {
                next = f64::min(next, candidate);
            }
        } else if difference == limit {
            needs_correction |= stroke_exceeds(a, b, limit);
        }
        i += 256;
    }
    let gain = block_min(lane, ratio);
    if gain == 1.0 {
        return (gain, first_candidate(lane, needs_correction) < 256);
    }
    if gain == 0.0 {
        return (0.0, false);
    }
    // The smallest possible incoming gain above the minimum is either
    // the next distinct ratio or one. If even that gain binds, every
    // larger gain binds too. Otherwise respect the ordered product test.
    let higher = block_min(lane, if ratio == gain { next } else { ratio });
    let binds = ratio == gain && limiting_difference * higher > limiting_bound;
    if first_candidate(lane, binds) < 256 {
        return (gain, false);
    }
    rounded_limits::initial_stroke_gain(len, edge)
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn pdm_stroke_gain_f32(
    input: &[f32],
    edges: &[[u32; 2]],
    limits: &[f32],
    mut gain: DisjointSlice<f64>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let lane = thread::threadIdx_x() as usize;
    // Validate all commands, including actuators outside the edge list.
    let mut invalid = false;
    for tile in input.chunks(256) {
        invalid |= tile.get(lane).is_some_and(|x| !x.is_finite());
    }
    if invalid {
        status[0].store(1, Relaxed);
    }
    thread::sync_threads();
    if status[0].load(Relaxed) != u32::MAX {
        return;
    }
    let edge = |i: usize| {
        let [first, second] = edges[i];
        (input[first as usize], input[second as usize], limits[i])
    };
    // After an ordered update later edges must be retested at the new gain.
    // A nonbinding block advances the scan with an empty range.
    let value = rounded_limits::stroke_gain(
        edges.len(),
        |len, edge| initial_gain(lane, len, edge),
        |base, gain| {
            let i = base + lane;
            let binds = i < edges.len() && {
                use rounded_limits::{stroke_exceeds, stroke_product, widen};
                let (a, b, bound) = edge(i);
                let rounded = |v| widen(stroke_product(v, gain, fused_multiply_add));
                stroke_exceeds(rounded(a), rounded(b), widen(bound))
            };
            let index = first_candidate(lane, binds);
            let start = (base + index).min(edges.len());
            let end = start + usize::from(index < 256);
            start..end
        },
        edge,
        fused_multiply_add,
    );
    if let Some(out) = gain.get_mut(index) {
        *out = value;
    }
}

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn apply_pdm_limit_f32(
    input: &[f32],
    gain: &[f64],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
    stroke: u32,
) {
    if status[0].load(Relaxed) != u32::MAX {
        return;
    }
    let index = thread::index_1d();
    let i = index.get();
    let Some(output) = output.get_mut(index) else {
        return;
    };
    let value = input[i];
    *output = if stroke == 0 {
        rounded_limits::power_product(value, gain[0])
    } else {
        rounded_limits::stroke_product(value, gain[0], fused_multiply_add)
    };
}
