use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::float::{add_rn_f32, fma_rn_f32, mul_rn_f32};
use cuda_device::{DisjointSlice, kernel, launch_contract, thread, warp};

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

/// Check every coordinate, including those omitted by the sparse fit.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn compact_validate_f32(input: &[f32], status: &[DeviceAtomicU32]) {
    let index = thread::index_1d().get();
    if input.get(index).is_some_and(|x| !x.is_finite()) {
        status[0].fetch_min(1, AtomicOrdering::Relaxed);
    }
}

/// One warp per selected grid element. Keep all lanes active through the sum.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn compact_reconstruction_f32(
    input: &[f32],
    weights: &[f32],
    indices: &[u16],
    left: &[f32],
    low: &[f32],
    mut output: DisjointSlice<f32, thread::WarpIndex>,
    sparse: u32,
) {
    let index = thread::index_1d().get();
    let row = index / 32;
    if row >= output.len() {
        return;
    }
    let mut sum = 0.0;
    let mut j = index % 32;
    if sparse == 256 {
        // Issue all eight independent gathers before the ordered FMA chain.
        let t = row * 256 + j;
        // SAFETY: CompactPlan validates both row extents and every column
        // before immutable upload. j <= 31, so j + 224 stays within this row.
        #[expect(unsafe_code, reason = "validated sparse row and input offsets")]
        unsafe {
            let i0 = *indices.get_unchecked(t) as usize;
            let i1 = *indices.get_unchecked(t + 32) as usize;
            let i2 = *indices.get_unchecked(t + 64) as usize;
            let i3 = *indices.get_unchecked(t + 96) as usize;
            let i4 = *indices.get_unchecked(t + 128) as usize;
            let i5 = *indices.get_unchecked(t + 160) as usize;
            let i6 = *indices.get_unchecked(t + 192) as usize;
            let i7 = *indices.get_unchecked(t + 224) as usize;
            let v0 = *input.get_unchecked(i0);
            let v1 = *input.get_unchecked(i1);
            let v2 = *input.get_unchecked(i2);
            let v3 = *input.get_unchecked(i3);
            let v4 = *input.get_unchecked(i4);
            let v5 = *input.get_unchecked(i5);
            let v6 = *input.get_unchecked(i6);
            let v7 = *input.get_unchecked(i7);
            sum = fma_rn_f32(*weights.get_unchecked(t), v0, sum);
            sum = fma_rn_f32(*weights.get_unchecked(t + 32), v1, sum);
            sum = fma_rn_f32(*weights.get_unchecked(t + 64), v2, sum);
            sum = fma_rn_f32(*weights.get_unchecked(t + 96), v3, sum);
            sum = fma_rn_f32(*weights.get_unchecked(t + 128), v4, sum);
            sum = fma_rn_f32(*weights.get_unchecked(t + 160), v5, sum);
            sum = fma_rn_f32(*weights.get_unchecked(t + 192), v6, sum);
            sum = fma_rn_f32(*weights.get_unchecked(t + 224), v7, sum);
        }
        j = 256;
    }
    while j < sparse as usize {
        let t = row * sparse as usize + j;
        // SAFETY: CompactPlan validates both arrays at output.len() * sparse
        // and every index against the full input extent before immutable upload.
        // This warp owns row < output.len() and j < sparse.
        #[expect(
            unsafe_code,
            reason = "avoid dependent bounds traps in the sparse gather"
        )]
        let (weight, value) = unsafe {
            let column = *indices.get_unchecked(t) as usize;
            (*weights.get_unchecked(t), *input.get_unchecked(column))
        };
        sum = fma_rn_f32(weight, value, sum);
        j += 32;
    }
    j = index % 32;
    while j < low.len() {
        sum = fma_rn_f32(left[row * low.len() + j], low[j], sum);
        j += 32;
    }
    for stride in [16, 8, 4, 2, 1] {
        sum = add_rn_f32(sum, warp::shuffle_down_f32(sum, stride));
    }
    if let Some(i) = thread::warp_index() {
        *output.get_mut(i).unwrap() = sum;
    }
}

/// One warp per selected grid element. Keep all lanes active through the sum.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn compact_stencil_f32(
    input: &[f32],
    weights: &[f32],
    indices: &[u16],
    left: &[f32],
    low: &[f32],
    mut output: DisjointSlice<f32, thread::WarpIndex>,
    bank: &[f32],
    bases: &[u32],
    groups: &[u32],
    side: u32,
) {
    let index = thread::index_1d().get();
    let row = index / 32;
    if row >= output.len() {
        return;
    }
    let sum = stencil_lane(input, weights, indices, bank, bases, groups, side, index);
    let sum = finish_stencil(sum, left, low, row, index % 32);
    if let Some(i) = thread::warp_index() {
        *output.get_mut(i).unwrap() = sum;
    }
}

/// Preserve the ordered stencil and exception FMAs before R*x is available.
/// Each thread writes one unreduced FP32 value. No warp can publish here.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn compact_stencil_lanes_f32(
    input: &[f32],
    weights: &[f32],
    indices: &[u16],
    bank: &[f32],
    bases: &[u32],
    groups: &[u32],
    mut lanes: DisjointSlice<f32>,
    side: u32,
) {
    let i = thread::index_1d();
    let index = i.get();
    if let Some(value) = lanes.get_mut(i) {
        *value = stencil_lane(input, weights, indices, bank, bases, groups, side, index);
    }
}

/// One release per eight-output group. Inactive blocks exit before
/// touching unreleased input. The original lane index stays disjoint.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn compact_ready_lanes_f32(
    input: &[f32],
    weights: &[f32],
    indices: &[u16],
    bank: &[f32],
    bases: &[u32],
    groups: &[u32],
    mut lanes: DisjointSlice<f32>,
    releases: &[u32],
    side: u32,
    slot: u32,
) {
    let i = thread::index_1d();
    let index = i.get();
    if releases[index / 256] != slot {
        return;
    }
    if let Some(value) = lanes.get_mut(i) {
        *value = stencil_lane(input, weights, indices, bank, bases, groups, side, index);
    }
}

/// Resume the original FMA chain before the only warp reduction.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn compact_finish_stencil_f32(
    lanes: &[f32],
    left: &[f32],
    low: &[f32],
    mut output: DisjointSlice<f32, thread::WarpIndex>,
) {
    let index = thread::index_1d().get();
    let row = index / 32;
    if row >= output.len() {
        return;
    }
    let sum = finish_stencil(lanes[index], left, low, row, index % 32);
    if let Some(i) = thread::warp_index() {
        *output.get_mut(i).unwrap() = sum;
    }
}

#[inline(always)]
fn stencil_lane(
    input: &[f32],
    weights: &[f32],
    indices: &[u16],
    bank: &[f32],
    bases: &[u32],
    groups: &[u32],
    side: u32,
    index: usize,
) -> f32 {
    let row = index / 32;
    let lane = index % 32;
    let side = side as usize;
    let origin = bases[row] as usize + lane / 16 * side + lane % 16;
    let group = groups[row] as usize * 512 + lane;
    let t = row * 64 + lane;
    let mut sum = 0.0;

    // Two rows per warp per step. Spell out the fixed offsets so the
    // scheduler can overlap independent reads across the ordered FMA chain.
    macro_rules! plane {
        ($base:expr, $weights:expr) => {{
            let b = $base;
            let w = $weights;
            macro_rules! pair {
                ($i:expr) => {
                    sum = fma_rn_f32(
                        *bank.get_unchecked(w + 32 * $i),
                        *input.get_unchecked(b + 2 * $i * side),
                        sum,
                    );
                };
            }
            pair!(0);
            pair!(1);
            pair!(2);
            pair!(3);
            pair!(4);
            pair!(5);
            pair!(6);
            pair!(7);
        }};
    }
    // SAFETY: CompactPlan validates each immutable 16×16 window in both
    // planes and each 512-weight group. Lane 31 in the last pair reads
    // (15,15), and the last coefficient is group start + 511. Each row
    // has 64 validated exceptions and both t and t+32 stay in this row.
    #[expect(unsafe_code, reason = "avoid serialized traps between stencil reads")]
    unsafe {
        plane!(origin, group);
        plane!(origin + side * side, group + 256);
        let x0 = *input.get_unchecked(*indices.get_unchecked(t) as usize);
        let x1 = *input.get_unchecked(*indices.get_unchecked(t + 32) as usize);
        sum = fma_rn_f32(*weights.get_unchecked(t), x0, sum);
        sum = fma_rn_f32(*weights.get_unchecked(t + 32), x1, sum);
    }
    sum
}

#[inline(always)]
fn finish_stencil(mut sum: f32, left: &[f32], low: &[f32], row: usize, lane: usize) -> f32 {
    let mut j = lane;
    while j < low.len() {
        sum = fma_rn_f32(left[row * low.len() + j], low[j], sum);
        j += 32;
    }
    for stride in [16, 8, 4, 2, 1] {
        sum = add_rn_f32(sum, warp::shuffle_down_f32(sum, stride));
    }
    sum
}

/// Finish the projection after the grid and correction branches join.
#[launch_contract(domain = 1, block = (256, 1, 1))]
#[kernel]
pub fn compact_combine_f32(
    grid: &[f32],
    rows: &[u32],
    correction: &[f32],
    mut output: DisjointSlice<f32>,
    status: &[DeviceAtomicU32],
) {
    let index = thread::index_1d();
    let row = index.get();
    if let Some(out) = output.get_mut(index) {
        let value = add_rn_f32(grid[rows[row] as usize], correction[row]);
        if !value.is_finite() {
            status[0].fetch_min(2, AtomicOrdering::Relaxed);
        }
        *out = value;
    }
}
