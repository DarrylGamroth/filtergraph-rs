//! CUDA lane folds and full-warp reductions. Only lane zero owns the total.
use cuda_device::float::{add_rn_f32, add_rn_f64};
use cuda_device::warp;

/// Evaluate contributions lazily. A short tail leaves inactive lanes at zero.
#[inline(always)]
pub(super) fn lane_sum_f64(
    mut index: usize,
    step: usize,
    count: usize,
    mut sample: impl FnMut(usize) -> f64,
) -> f64 {
    let mut value = 0.0;
    while index < count {
        value = add_rn_f64(value, sample(index));
        index += step;
    }
    value
}

/// All 32 lanes must participate. Interleave independent moment sums.
#[inline(always)]
pub(super) fn warp_sums<const N: usize>(mut sums: [f32; N]) -> [f32; N] {
    for stride in [16, 8, 4, 2, 1] {
        for value in &mut sums {
            *value = add_rn_f32(*value, warp::shuffle_down_f32(*value, stride));
        }
    }
    sums
}

#[inline(always)]
pub(super) fn warp_sum(value: f32) -> f32 {
    warp_sums([value])[0]
}

#[inline(always)]
pub(super) fn warp_sum_f64(mut value: f64) -> f64 {
    for stride in [16, 8, 4, 2, 1] {
        value = add_rn_f64(value, warp::shuffle_down_f64(value, stride));
    }
    value
}
