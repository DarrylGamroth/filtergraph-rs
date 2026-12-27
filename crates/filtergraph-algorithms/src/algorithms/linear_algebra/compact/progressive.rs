//! Ordered strip execution of the FP32 compact operator.
use super::{CompactPlan, CompactWorkspace, GemvError, Prepare};
use crate::SampleMetadata;
use alloc::{vec, vec::Vec};
use num_traits::Float;

/// A failed exposure must be discarded before restarting on a newer ID.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CompactBlockError {
    /// Wrong ID, row or terminal marker.
    Sequence,
    /// Invalid vector or arithmetic failure.
    Projection(GemvError),
}

impl core::fmt::Display for CompactBlockError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Sequence => f.write_str("invalid compact exposure, row order or terminal marker"),
            Self::Projection(error) => core::fmt::Display::fmt(error, f),
        }
    }
}

impl core::error::Error for CompactBlockError {}

/// Ordered zero-based row offsets shared by host and device implementations.
pub struct CompactReadout {
    rows: usize,
    order: Vec<usize>,
    next: usize,
    exposure: Option<SampleMetadata>,
}

impl CompactReadout {
    /// Require a permutation of equal-height strips covering every row once.
    pub fn new(side: usize, rows: usize, order: &[usize]) -> Result<Self, Prepare> {
        if side == 0 || rows == 0 || !side.is_multiple_of(rows) || order.len() != side / rows {
            return Err(Prepare::CoordinateMismatch);
        }
        let mut sorted = order.to_vec();
        sorted.sort_unstable();
        if sorted.into_iter().ne((0..side).step_by(rows)) {
            return Err(Prepare::CoordinateMismatch);
        }
        Ok(Self {
            rows,
            order: order.to_vec(),
            next: 0,
            exposure: None,
        })
    }

    /// Group horizontal products by arrival order. Only the final member of a
    /// batch owns work, indexed by its strip number. Never reorder plane storage.
    pub fn horizontal_batches(&self, batch_size: usize) -> Result<Vec<Vec<usize>>, Prepare> {
        if batch_size == 0 || !self.order.len().is_multiple_of(batch_size) {
            return Err(Prepare::CoordinateMismatch);
        }
        let mut batches = vec![Vec::new(); self.order.len()];
        for strips in self.order.chunks_exact(batch_size) {
            let slot = strips[batch_size - 1] / self.rows;
            batches[slot] = strips.to_vec();
            batches[slot].sort_unstable();
        }
        Ok(batches)
    }

    /// Assign each eight-output block to the strip slot closing its last
    /// required release. Include every fetched stencil and exception index.
    pub fn stencil_slots(&self, plan: &CompactPlan, interval: usize) -> Result<Vec<u32>, Prepare> {
        let d = plan.shape();
        let n = self.order.len();
        if interval == 0 || !n.is_multiple_of(interval) || self.rows * n != d.side {
            return Err(Prepare::CoordinateMismatch);
        }
        let (_, bases, _) = plan.stencil().ok_or(Prepare::CoordinateMismatch)?;
        let mut arrival = vec![0; n];
        for (i, &offset) in self.order.iter().enumerate() {
            arrival[offset / self.rows] = i;
        }
        let mut slots = vec![0; d.outputs.div_ceil(8)];
        for (group, slot) in slots.iter_mut().enumerate() {
            let mut last = 0;
            let start = group * 8;
            for (j, &base) in bases[start..(start + 8).min(d.outputs)].iter().enumerate() {
                let y = base as usize / d.side;
                for line in y..y + 16 {
                    last = last.max(arrival[line / self.rows]);
                }
                let at = (start + j) * d.sparse;
                for &pixel in &plan.coefficients().indices[at..at + d.sparse] {
                    let line = pixel as usize / d.side % d.side;
                    last = last.max(arrival[line / self.rows]);
                }
            }
            *slot = (self.order[(last / interval + 1) * interval - 1] / self.rows) as u32;
        }
        Ok(slots)
    }

    /// Forget the exposure ID on an explicit acquisition restart.
    pub fn reset(&mut self) {
        self.abort();
        self.exposure = None;
    }

    /// Discard a partial exposure while retaining the last accepted ID.
    pub fn abort(&mut self) {
        self.next = 0;
    }

    /// Check an extended monotonic ID and release marker before processing.
    pub fn accept(&mut self, metadata: SampleMetadata) -> Result<bool, CompactBlockError> {
        let terminal = metadata.is_terminal();
        let valid = self.exposure.is_none_or(|last| {
            if self.next != 0 {
                return last.same_acquisition(metadata);
            }
            match (last.acquisition_identity(), metadata.acquisition_identity()) {
                (Some(a), Some(b)) => {
                    a.domain() == b.domain()
                        && a.generation() == b.generation()
                        && b.sequence() > a.sequence()
                }
                (None, None) => metadata.sequence() > last.sequence(),
                _ => false,
            }
        });
        if !valid
            || metadata.is_corrupted()
            || metadata.is_discontinuous()
            || metadata.offset() as usize != self.order[self.next]
            || terminal != (self.next + 1 == self.order.len())
        {
            self.abort();
            return Err(CompactBlockError::Sequence);
        }
        self.exposure = Some(metadata);
        self.next = if terminal { 0 } else { self.next + 1 };
        Ok(terminal)
    }
}

/// Prepared FP32 projection with private, reusable exposure scratch.
pub struct ProgressiveCompact {
    batches: Vec<Vec<usize>>,
    plan: CompactPlan,
    workspace: CompactWorkspace,
    readout: CompactReadout,
    rows: usize,
    input: Vec<f32>,
    partials: Option<Vec<f32>>,
    prefix: Option<Vec<[f32; 32]>>,
    slots: Option<Vec<u32>>,
}

impl ProgressiveCompact {
    /// Snapshot a calibration. Enable row partials only when the alternative
    /// two-level FP32 reduction has been qualified for the application.
    pub fn new(
        plan: &CompactPlan,
        rows: usize,
        order: &[usize],
        row_partials: bool,
    ) -> Result<Self, Prepare> {
        Self::with_batch_size(plan, rows, order, row_partials, 1)
    }

    /// Defer horizontal products until a group of strips is ready.
    /// The CPU evaluates each group serially in canonical coordinates.
    pub fn with_batch_size(
        plan: &CompactPlan,
        rows: usize,
        order: &[usize],
        row_partials: bool,
        batch_size: usize,
    ) -> Result<Self, Prepare> {
        let d = plan.shape();
        if plan.protected_modes() != 0 {
            return Err(Prepare::CoordinateMismatch);
        }
        let readout = CompactReadout::new(d.side, rows, order)?;
        Ok(Self {
            batches: readout.horizontal_batches(batch_size)?,
            plan: plan.clone(),
            workspace: plan.workspace(),
            readout,
            rows,
            input: vec![0.; d.channels * d.side * d.side],
            prefix: None,
            slots: None,
            partials: row_partials.then(|| vec![0.; d.channels * d.side * d.modes]),
        })
    }

    /// Stage shared stencil and sparse exceptions before R*x, serially on CPU.
    /// The 32 ordered FP32 lanes per output are overwritten on every complete input.
    pub fn with_split_stencil(
        plan: &CompactPlan,
        rows: usize,
        order: &[usize],
        batch_size: usize,
    ) -> Result<Self, Prepare> {
        if plan.stencil().is_none() {
            return Err(Prepare::CoordinateMismatch);
        }
        let mut state = Self::with_batch_size(plan, rows, order, false, batch_size)?;
        state.prefix = Some(vec![[0.; 32]; plan.shape().outputs]);
        Ok(state)
    }

    /// Stage ready stencil groups at multiples of a positive strip interval.
    /// Recompute every lane on the next exposure, including after discard.
    pub fn with_early_stencil(
        plan: &CompactPlan,
        rows: usize,
        order: &[usize],
        batch_size: usize,
        interval: usize,
    ) -> Result<Self, Prepare> {
        let mut state = Self::with_split_stencil(plan, rows, order, batch_size)?;
        state.slots = Some(state.readout.stencil_slots(plan, interval)?);
        Ok(state)
    }

    /// Discard an incomplete exposure and retain its ID.
    pub fn discard(&mut self) {
        self.readout.abort();
    }

    /// Start a new acquisition epoch.
    pub fn reset(&mut self) {
        self.readout.reset();
    }

    /// Submit a packed [channel, row, column] strip. Only Ok(true) writes out.
    pub fn process_block(
        &mut self,
        out: &mut [f32],
        block: &[f32],
        metadata: SampleMetadata,
    ) -> Result<bool, CompactBlockError> {
        let terminal = self.readout.accept(metadata)?;
        let offset = metadata.offset() as usize;
        let d = self.plan.shape;
        let size = self.rows * d.side;
        if let Err(e) = super::validate_vectors(d.outputs, d.channels * size, out, block) {
            self.readout.abort();
            return Err(CompactBlockError::Projection(e));
        }
        let width = d.rank * d.grid;
        let stride = width * d.side;
        let product = self.workspace.product();
        let total = d.channels * d.side;
        for (c, plane) in block.chunks_exact(size).enumerate() {
            let start = c * d.side + offset;
            let at = start * d.side;
            self.input[at..at + size].copy_from_slice(plane);
            for &row in &self.batches[offset / self.rows] {
                let first = c * d.side + row;
                let base = first * d.side;
                product(
                    &self.input[base..base + size],
                    &self.plan.transposed[c * stride..(c + 1) * stride],
                    &mut self.workspace.mid[first * width..(first + self.rows) * width],
                    width,
                );
            }
            if let Some(partials) = &mut self.partials {
                for (m, right) in self
                    .plan
                    .coefficients()
                    .right
                    .chunks_exact(self.input.len())
                    .enumerate()
                {
                    for (r, row) in plane.chunks_exact(d.side).enumerate() {
                        let base = (start + r) * d.side;
                        let mut lanes = [0f32; 32];
                        for (k, &x) in row.iter().enumerate() {
                            lanes[k % 32] = Float::mul_add(right[base + k], x, lanes[k % 32]);
                        }
                        partials[m * total + start + r] = super::lane_sum(lanes);
                    }
                }
            }
        }
        if let Some(prefix) = &mut self.prefix
            && (terminal || self.slots.is_some())
        {
            for (group, chunk) in prefix.chunks_mut(8).enumerate() {
                let ready = self
                    .slots
                    .as_ref()
                    .map_or(terminal, |s| s[group] as usize == offset / self.rows);
                if ready {
                    for (j, lanes) in chunk.iter_mut().enumerate() {
                        *lanes = self.plan.sparse_lanes(&self.input, group * 8 + j);
                    }
                }
            }
        }
        if terminal {
            self.workspace
                .finish(
                    &self.plan,
                    out,
                    &self.input,
                    self.partials.as_deref(),
                    self.prefix.as_deref(),
                )
                .map_err(CompactBlockError::Projection)?;
        }
        Ok(terminal)
    }
}

pub(super) fn reduce(partials: &[f32], low: &mut [f32]) {
    let total = partials.len() / low.len();
    for (y, rows) in low.iter_mut().zip(partials.chunks_exact(total)) {
        let mut lanes = [0f32; 32];
        for (r, &x) in rows.iter().enumerate() {
            lanes[r % 32] += x;
        }
        *y = super::lane_sum(lanes);
    }
}
