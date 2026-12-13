use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, fma_rn_f32, mul_rn_f32};
use cuda_device::{kernel, launch_contract, thread};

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

#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn validate_dense_reconstruction_f32(
    input: &[f32],
    output: &[f32],
    status: &[DeviceAtomicU32],
) {
    let i = thread::index_1d().get();
    let status = &status[0];
    if input.get(i).is_some_and(|value| !value.is_finite()) {
        status.fetch_min(1, AtomicOrdering::Relaxed);
    } else if output.get(i).is_some_and(|value| !value.is_finite()) {
        status.fetch_min(2, AtomicOrdering::Relaxed);
    }
}
