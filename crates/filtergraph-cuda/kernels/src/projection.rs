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
