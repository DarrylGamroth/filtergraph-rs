use crate::MatrixElement;

// Order finite stored commands directly, including subnormals and both zeros.
pub(super) fn order<T: MatrixElement>(value: T) -> i64 {
    let bits = value.to_bits();
    let magnitude = (bits & !T::SIGN_MASK) as i64;
    if bits & T::SIGN_MASK == 0 {
        magnitude
    } else {
        -magnitude
    }
}

pub(super) fn clamp<T: MatrixElement>(value: T, lower: T, upper: T) -> T {
    let key = order(value);
    if key < order(lower) {
        lower
    } else if key > order(upper) {
        upper
    } else {
        value
    }
}

#[inline(always)]
pub(in crate::algorithms::deformable_mirror) fn move_toward<T: MatrixElement>(
    current: T,
    target: T,
    limit: T,
) -> T {
    let current_key = order(current);
    let target_key = order(target);
    let limit_key = order(limit);
    if limit_key == 0 || current_key == target_key {
        return current;
    }
    let increasing = target_key > current_key;
    let step = if increasing { limit } else { -limit };
    // At this exponent the ULP is MIN_POSITIVE. If both nonzero operands
    // reach it, their sum and the FastTwoSum recovery cannot be subnormal.
    let min_exact = i64::from(T::FRACTION_BITS + 1) << T::FRACTION_BITS;
    if current_key.abs() < min_exact || limit_key < min_exact {
        let bound = if current_key == 0 {
            step
        } else {
            exact_slew_bound(current, step, increasing)
        };
        let bound_key = order(bound);
        return if (increasing && bound_key >= target_key)
            || (!increasing && bound_key <= target_key)
        {
            target
        } else {
            bound
        };
    }

    let bound = current + step;
    let bound_key = order(bound);
    if (increasing && bound_key > target_key) || (!increasing && bound_key < target_key) {
        return target;
    }
    // FastTwoSum subtracts the larger addend exactly and recovers the
    // direction of any rounding. Move inward if the rounded bound overshoots.
    let (larger, smaller) = if current_key.abs() >= limit_key {
        (current, step)
    } else {
        (step, current)
    };
    let recovered = bound - larger;
    if increasing && recovered > smaller {
        return bound.next_down();
    }
    if !increasing && recovered < smaller {
        return bound.next_up();
    }
    if bound_key == target_key {
        target
    } else {
        bound
    }
}

// As in JFG's flushed slew path, align comparable exponents and round the
// exact signed significand without evaluating any subnormal arithmetic.
#[cold]
fn exact_slew_bound<T: MatrixElement>(current: T, step: T, increasing: bool) -> T {
    let fraction_bits = T::FRACTION_BITS;
    let hidden_bit = 1_u64 << fraction_bits;
    let decode = |value: T| {
        let bits = value.to_bits();
        let exponent = ((bits & !T::SIGN_MASK) >> fraction_bits) as u32;
        let fraction = bits & (hidden_bit - 1);
        let significand = if exponent == 0 {
            fraction
        } else {
            fraction | hidden_bit
        };
        let significand = i128::from(significand);
        let signed = if bits & T::SIGN_MASK == 0 {
            significand
        } else {
            -significand
        };
        (signed, exponent.max(1))
    };
    let (current_significand, current_exponent) = decode(current);
    let (step_significand, step_exponent) = decode(step);
    if current_exponent.abs_diff(step_exponent) > fraction_bits + 1 {
        // The smaller addend is less than the spacing on either side of the larger.
        let (larger, smaller) = if current_exponent > step_exponent {
            (current, step_significand)
        } else {
            (step, current_significand)
        };
        return if increasing && smaller < 0 {
            larger.next_down()
        } else if !increasing && smaller > 0 {
            larger.next_up()
        } else {
            larger
        };
    }

    // At most 107 bits suffice for the aligned sum, including for Float64.
    // One exponent is near underflow and the other is within one precision's
    // width, so this sum cannot overflow the floating-point format either.
    let mut exponent = current_exponent.min(step_exponent);
    let sum = (current_significand << (current_exponent - exponent))
        + (step_significand << (step_exponent - exponent));
    if sum == 0 {
        return T::zero();
    }
    let negative = sum < 0;
    let magnitude = sum.unsigned_abs();
    let discarded = magnitude.ilog2().saturating_sub(fraction_bits);
    let mut significand = (magnitude >> discarded) as u64;
    if negative == increasing && (u128::from(significand) << discarded) != magnitude {
        significand += 1;
    }
    exponent += discarded;
    // A carry can add a bit. Cancellation can remove bits down to the
    // minimum exponent, where a missing leading bit denotes a subnormal.
    if significand >= 2 * hidden_bit {
        significand >>= 1;
        exponent += 1;
    }
    let normalize = fraction_bits
        .saturating_sub(significand.ilog2())
        .min(exponent - 1);
    significand <<= normalize;
    exponent -= normalize;
    if significand < hidden_bit {
        exponent = 0;
    }
    let sign = if negative { T::SIGN_MASK } else { 0 };
    T::from_bits(sign | (u64::from(exponent) << fraction_bits) | (significand & (hidden_bit - 1)))
}
