//! Float32 physical command limits evaluated after rounding the stored actuator values.
//!
//! The power and stroke feasibility algorithms follow JuliaFilterGraph
//! 2242406a68ec5bb23e00cb4ef267bf71b4ac6841, in the corresponding
//! FilterGraphAlgorithms deformable-mirror implementations (MIT).

const LEAST_SUBNORMAL: f64 = f64::from_bits((1023_u64 - 149) << 52);
const SUBNORMAL_UNITS: f64 = f64::from_bits((1023_u64 + 149) << 52);

#[inline]
pub(super) fn widen(value: f32) -> f64 {
    let bits = value.to_bits();
    if bits & 0x7f80_0000 == 0 {
        let magnitude = f64::from(bits & 0x007f_ffff) * LEAST_SUBNORMAL;
        f64::from_bits(magnitude.to_bits() | (u64::from(bits & 0x8000_0000) << 32))
    } else {
        f64::from(value)
    }
}

#[inline]
fn narrow(value: f64) -> f32 {
    // Convert subnormals in exact integer units, so the caller's denormal
    // mode cannot flush a physical command that rounded to a nonzero value.
    if value.abs() >= f64::from(f32::MIN_POSITIVE) {
        return value as f32;
    }
    let units = value.abs() * SUBNORMAL_UNITS;
    let lower = units as u32;
    let tail = units - f64::from(lower);
    let round_up = tail > 0.5 || (tail == 0.5 && lower & 1 == 1);
    let sign = (value.to_bits() >> 32) as u32 & 0x8000_0000;
    f32::from_bits(sign | (lower + u32::from(round_up)))
}

#[inline]
pub fn power_product(value: f32, gain: f64) -> f32 {
    if gain == 1.0 {
        value
    } else {
        narrow(widen(value) * gain)
    }
}

#[inline]
fn square(value: f32, gain: f64) -> f64 {
    let projected = widen(power_product(value, gain));
    projected * projected
}

// Every squared FP32 actuator value is a multiple of 2^-298. Seven UInt64
// digits cover any finite FP32 bound in these units.
fn power_words(value: f64) -> (usize, u128) {
    let bits = value.to_bits();
    let mut significand = (bits & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000;
    let mut offset = (bits >> 52) as i32 - 1023 - 52 + 298;
    if offset < 0 {
        significand >>= -offset;
        offset = 0;
    }
    let offset = offset as usize;
    (offset / 64, u128::from(significand) << (offset % 64))
}

fn power_fits_words(
    len: usize,
    value: impl Fn(usize) -> f32,
    start: usize,
    gain: f64,
    power: f64,
) -> bool {
    if power == 0.0 {
        return (start..len).all(|i| square(value(i), gain) == 0.0);
    }
    let (word, bound) = power_words(power);
    let mut remaining = [0_u64; 7];
    remaining[word] = bound as u64;
    remaining[word + 1] = (bound >> 64) as u64;
    for i in start..len {
        let square = square(value(i), gain);
        if square == 0.0 {
            continue;
        }
        let (mut word, mut digits) = power_words(square);
        while digits != 0 {
            let Some(available) = remaining.get_mut(word) else {
                return false;
            };
            let (difference, borrow) = available.overflowing_sub(digits as u64);
            *available = difference;
            digits = (digits >> 64) + u128::from(borrow);
            word += 1;
        }
    }
    true
}

fn power_fits(
    len: usize,
    value: impl Fn(usize) -> f32,
    gain: f64,
    total: f64,
    power: f64,
    guard: f64,
) -> bool {
    // The double products are exact. The guard bounds the accumulated
    // rounding error, with exact subtraction for ambiguous comparisons.
    if guard < 0.5 {
        if total < power * (1.0 - guard) {
            return true;
        }
        if total > power * (1.0 + guard) {
            return false;
        }
    }
    let mut remaining = power;
    for i in 0..len {
        let term = square(value(i), gain);
        if term > remaining {
            return false;
        }
        let updated = remaining - term;
        if remaining - updated != term {
            return power_fits_words(len, value, i, gain, remaining);
        }
        remaining = updated;
    }
    true
}

/// Find the power-limiting gain of a finite Float32 command.
pub fn power_gain(
    len: usize,
    value: impl Fn(usize) -> f32 + Copy,
    max_power: f32,
    sqrt: impl Fn(f64) -> f64,
) -> f64 {
    let power = widen(max_power);
    let mut total = 0.0;
    for i in 0..len {
        total += square(value(i), 1.0);
    }
    let guard = 2.0 * f64::EPSILON * len as f64;
    if total == 0.0 || (power != 0.0 && power_fits(len, value, 1.0, total, power, guard)) {
        return 1.0;
    }
    if power == 0.0 {
        return 0.0;
    }
    let fits = |gain| {
        let mut rounded_power = 0.0;
        for i in 0..len {
            rounded_power += square(value(i), gain);
        }
        power_fits(len, value, gain, rounded_power, power, guard)
    };
    let mut gain = sqrt(power / total).min(1.0);
    for correction in [
        1.0,
        1.0 - f64::from(f32::EPSILON) / 2.0,
        1.0 - f64::from(f32::EPSILON),
    ] {
        gain *= correction;
        if fits(gain) {
            return gain;
        }
    }
    // Rounded actuator magnitudes are monotone in the nonnegative gain.
    let mut low = 0;
    let mut high = gain.to_bits();
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if fits(f64::from_bits(middle)) {
            low = middle;
        } else {
            high = middle;
        }
    }
    f64::from_bits(low)
}

pub fn stroke_product(value: f32, gain: f64, fused: impl Fn(f64, f64, f64) -> f64) -> f32 {
    if gain == 1.0 {
        return value;
    }
    let value = widen(value);
    let product = value * gain;
    let rounded = narrow(product);
    let low = product.to_bits() & 0x1fff_ffff;
    if low != 0x1000_0000
        && (low != 0 || product == 0.0 || product.abs() >= f64::from(f32::MIN_POSITIVE))
    {
        return rounded;
    }
    let wide = widen(rounded);
    if product == wide {
        return rounded;
    }
    // Check double rounding only at a Float32 midpoint.
    let increase = product > wide;
    let neighbor = if increase {
        rounded.next_up()
    } else {
        rounded.next_down()
    };
    if product == (wide + widen(neighbor)) * 0.5 {
        let residual = fused(value, gain, -product);
        if if increase {
            residual > 0.0
        } else {
            residual < 0.0
        } {
            return neighbor;
        }
    }
    rounded
}

pub(super) fn stroke_exceeds(first: f64, second: f64, limit: f64) -> bool {
    let difference = (first - second).abs();
    if difference != limit {
        return difference > limit;
    }
    let first_abs = first.abs();
    let second_abs = second.abs();
    let larger = first_abs.max(second_abs);
    let smaller = first_abs.min(second_abs);
    let term = if first.is_sign_negative() == second.is_sign_negative() {
        -smaller
    } else {
        smaller
    };
    // FastTwoSum recovers the sign of the residual at an exact bound.
    term > difference - larger
}

fn rounding_gain(requested: f64, rounded: f32, fused: impl Fn(f64, f64, f64) -> f64) -> f64 {
    let magnitude = widen(rounded.abs());
    if magnitude == 0.0 {
        return 0.0;
    }
    let midpoint = (magnitude + widen(rounded.abs().next_down())) * 0.5;
    let gain = midpoint / requested.abs();
    let error = fused(requested.abs(), gain, -midpoint);
    if error < 0.0 || (error == 0.0 && rounded.to_bits() & 1 == 1) {
        gain
    } else {
        gain.next_down()
    }
}

type Edge = (f32, f32, f32);

fn rounded_edge(edge: Edge, gain: f64, fused: impl Fn(f64, f64, f64) -> f64 + Copy) -> (f32, f32) {
    (
        stroke_product(edge.0, gain, fused),
        stroke_product(edge.1, gain, fused),
    )
}

fn opposite_sign_gain(
    edge: Edge,
    first: f32,
    second: f32,
    fused: impl Fn(f64, f64, f64) -> f64 + Copy,
) -> f64 {
    let gain =
        rounding_gain(widen(edge.0), first, fused).max(rounding_gain(widen(edge.1), second, fused));
    let fits = |gain| {
        let (first, second) = rounded_edge(edge, gain, fused);
        !stroke_exceeds(widen(first), widen(second), widen(edge.2))
    };
    if fits(gain) {
        return gain;
    }
    // Opposite-sign differences are monotone in the common gain.
    let mut low = 0;
    let mut high = gain.to_bits();
    while high - low > 1 {
        let middle = low + (high - low) / 2;
        if fits(f64::from_bits(middle)) {
            low = middle;
        } else {
            high = middle;
        }
    }
    f64::from_bits(low)
}

fn refine_stroke(
    len: usize,
    candidates: impl Fn(usize, f64) -> core::ops::Range<usize> + Copy,
    edge: impl Fn(usize) -> Edge,
    mut gain: f64,
    passes: usize,
    fused: impl Fn(f64, f64, f64) -> f64 + Copy,
) -> (f64, bool) {
    for _ in 0..passes {
        let previous = gain;
        let mut end = 0;
        while end < len {
            let range = candidates(end, gain);
            end = range.end;
            for i in range {
                let values = edge(i);
                let (first, second, limit) = (widen(values.0), widen(values.1), widen(values.2));
                let margin = (first.abs() + second.abs()) * f64::from(f32::EPSILON);
                if gain * ((first - second).abs() + margin) + 2.0 * LEAST_SUBNORMAL <= limit {
                    continue;
                }
                let (first_output, second_output) = rounded_edge(values, gain, fused);
                if !stroke_exceeds(widen(first_output), widen(second_output), limit) {
                    continue;
                }
                gain = if first.is_sign_negative() != second.is_sign_negative() {
                    opposite_sign_gain(values, first_output, second_output, fused)
                } else if first.abs() > second.abs() {
                    rounding_gain(first, first_output, fused)
                } else {
                    rounding_gain(second, second_output, fused)
                };
            }
        }
        if gain == previous {
            return (gain, true);
        }
    }
    (gain, false)
}

/// Evaluate the initial ratios in edge order, including ties at unit gain.
pub(super) fn initial_stroke_gain(len: usize, edge: impl Fn(usize) -> Edge) -> (f64, bool) {
    let mut gain = 1.0;
    let mut needs_correction = false;
    for i in 0..len {
        let (first, second, limit) = edge(i);
        let (first, second, limit) = (widen(first), widen(second), widen(limit));
        let difference = (first - second).abs();
        if difference * gain > limit {
            if limit == 0.0 {
                return (0.0, false);
            }
            gain = limit / difference;
        } else if gain == 1.0 && difference == limit {
            needs_correction |= stroke_exceeds(first, second, limit);
        }
    }
    (gain, needs_correction)
}

/// Refine the gain against the stored Float32 endpoints. A candidate range
/// can skip a prefix only if no skipped edge would change the current gain.
pub fn stroke_gain<E: Fn(usize) -> Edge + Copy>(
    len: usize,
    initial: impl FnOnce(usize, E) -> (f64, bool),
    candidates: impl Fn(usize, f64) -> core::ops::Range<usize> + Copy,
    edge: E,
    fused: impl Fn(f64, f64, f64) -> f64 + Copy,
) -> f64 {
    let (gain, needs_correction) = initial(len, edge);
    if gain == 0.0 {
        return 0.0;
    }
    if gain == 1.0 && !needs_correction {
        return gain;
    }
    let (gain, feasible) = refine_stroke(len, candidates, edge, gain, 8, fused);
    if feasible {
        return gain;
    }

    // A power-of-two gain below the candidate keeps every normal product
    // exact. A separate conservative bound permits larger gains where the
    // same-sign endpoint rounding error is small.
    let exact_scale = f64::from_bits(gain.to_bits() & 0x7ff0_0000_0000_0000);
    let mut envelope_gain = gain;
    for i in 0..len {
        let (first, second, limit) = edge(i);
        let (first, second, limit) = (widen(first), widen(second), widen(limit));
        if first == second || first.is_sign_negative() != second.is_sign_negative() {
            continue;
        }
        let available = (limit - LEAST_SUBNORMAL).max(0.0);
        let error = (first.abs() + second.abs()) * (0.5 * f64::from(f32::EPSILON));
        let envelope = ((first - second).abs() + error) * (1.0 + 4.0 * f64::EPSILON);
        envelope_gain = envelope_gain.min(available / envelope);
    }
    let safe_gain = exact_scale.max(envelope_gain);
    if safe_gain < 0.99 * gain {
        let mut upper = gain;
        for fraction in [1.0 / 64.0, 1.0 / 16.0, 0.25, 0.5, 0.75] {
            let candidate = upper.min(gain - fraction * (gain - safe_gain));
            let (refined, feasible) = refine_stroke(len, candidates, edge, candidate, 4, fused);
            if feasible {
                return safe_gain.max(refined);
            }
            upper = refined;
        }
    }
    safe_gain
}
