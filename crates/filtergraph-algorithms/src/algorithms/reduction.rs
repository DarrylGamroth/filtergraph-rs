//! Fixed-order sums. Lane count, accumulator type and tail policy are numerical choices.

use num_traits::Float;

/// Combine opposite halves. Leaves the sum in lane zero and consumes the scratch.
#[inline]
pub(super) fn sum_lanes<T: Float>(lanes: &mut [T]) -> T {
    assert!(lanes.len().is_power_of_two());
    let mut width = lanes.len() / 2;
    while width > 0 {
        let (low, high) = lanes.split_at_mut(width);
        for (a, &b) in low.iter_mut().zip(high.iter()) {
            *a = *a + b;
        }
        width /= 2;
    }
    lanes[0]
}

/// Map on demand, visiting adjacent samples together. An incomplete final
/// tile contributes to its original lanes before the tree is reduced.
#[inline]
pub(super) fn map_sum<T, A: Float, const N: usize>(
    samples: &[T],
    lanes: &mut [A; N],
    map: impl Fn(&T) -> A,
) -> A {
    lanes.fill(A::zero());
    for tile in samples.chunks(N) {
        for (sum, value) in lanes.iter_mut().zip(tile.iter().map(&map)) {
            *sum = *sum + value;
        }
    }
    sum_lanes(lanes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping_preserves_lane_order_and_clears_unused_scratch() {
        let mut lanes = [f64::NAN; 4];
        let big = (1_u64 << 54) as f64;
        let x = [big, 1., -big, 0., 1.];
        // The tail is absorbed in lane zero. Pairing lanes 0 and 2 first
        // preserves lane 1, unlike a serial fold or a post-tree tail.
        assert_eq!(map_sum(&x, &mut lanes, |&x| x), 1.);
        assert_eq!(map_sum(&[2, 3], &mut lanes, |x| f64::from(x * x)), 13.);
        assert_eq!(
            map_sum::<i32, _, 4>(&[], &mut lanes, |_| unreachable!()),
            0.
        );
    }
}
