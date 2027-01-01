//! Row projections with explicit rounding policies.
use cuda_device::float::{add_rn_f32, fma_rn_f32, fma_rn_f64, mul_rn_f32};

// These unbounded projections used separate rounding to decide whether
// to publish. FMA can move a sum across the overflow midpoint in either
// direction, including when several finite projections are added together.
// Keep both totals in registers through the last observable addition.
#[derive(Default)]
pub(super) struct ProjectionSum {
    rounded: f32,
    fused: f32,
}

impl ProjectionSum {
    #[inline(always)]
    pub(super) fn copy(value: f32) -> Self {
        Self {
            rounded: value,
            fused: value,
        }
    }

    #[inline(always)]
    pub(super) fn accumulate(&mut self, coefficient: f32, value: f32) {
        self.rounded = add_rn_f32(self.rounded, mul_rn_f32(coefficient, value));
        self.fused = fma_rn_f32(coefficient, value, self.fused);
    }

    #[inline(always)]
    pub(super) fn add(&mut self, other: Self) {
        self.rounded = add_rn_f32(self.rounded, other.rounded);
        self.fused = add_rn_f32(self.fused, other.fused);
    }

    #[inline(always)]
    pub(super) fn finish(self) -> f32 {
        if self.rounded.is_finite() && self.fused.is_finite() {
            self.fused
        } else {
            self.rounded
        }
    }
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
    super::reduction::warp_sum_f64(sum) as f32
}

/// Accumulate a column-major matrix row in input order, with the input
/// as the first argument to the caller's multiply-add.
#[inline(always)]
pub(super) fn ordered_projection(
    input: &[f32],
    parameters: &[f32],
    extent: usize,
    row: usize,
    mut sum: f32,
    combine: impl Fn(f32, f32, f32) -> f32,
) -> f32 {
    // With the prepared 32-bit stride, the last weight bounds the
    // entire tile on the 64-bit device. Issue independent loads ahead
    // of the single FMA chain so cancellation keeps its rounding.
    assert!(extent <= u32::MAX as usize);
    let (tiles, tail) = input.as_chunks::<32>();
    for (i, x) in tiles.iter().enumerate() {
        let w = &parameters[row + i * 32 * extent..];
        assert!(31 * extent < w.len());
        let pair = |j: usize| (x[j], w[j * extent]);
        crate::ordered_eight(
            |j| {
                (
                    pair(j * 4),
                    pair(j * 4 + 1),
                    pair(j * 4 + 2),
                    pair(j * 4 + 3),
                )
            },
            |((a, b), (c, d), (e, f), (g, h))| {
                sum = combine(a, b, sum);
                sum = combine(c, d, sum);
                sum = combine(e, f, sum);
                sum = combine(g, h, sum);
            },
        );
    }
    let mut start = tiles.len() * 32;
    let (groups, tail) = tail.as_chunks::<8>();
    for x in groups {
        let w = &parameters[row + start * extent..];
        assert!(7 * extent < w.len());
        crate::ordered_eight(|j| (x[j], w[j * extent]), |(v, w)| sum = combine(v, w, sum));
        start += 8;
    }
    for (i, &x) in tail.iter().enumerate() {
        sum = combine(x, parameters[row + extent * (start + i)], sum);
    }
    sum
}

#[inline(always)]
pub(super) fn rounded_projection(matrix: &[f32], input: &[f32], rows: usize, row: usize) -> f32 {
    // This intermediate enters another projection or a state update.
    // Preserve its separate rounding and the downstream rejection boundary.
    ordered_projection(input, matrix, rows, row, 0.0, |x, weight, sum| {
        add_rn_f32(sum, mul_rn_f32(weight, x))
    })
}
