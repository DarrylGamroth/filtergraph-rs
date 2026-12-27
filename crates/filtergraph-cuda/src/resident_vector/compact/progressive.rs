//! Fixed-address strips, one exposure in flight, one terminal publication.
use super::{Arguments, Buffers, CudaCompactReconstructor, slice};
use crate::{
    Error,
    cublas::RowBatch,
    gpu::{GraphResources, lock_lifecycle},
    resident_vector::ResidentStrip,
};
use filtergraph_algorithms::{CompactPlan, CompactReadout, GemvError, SampleMetadata};

enum Fork {
    Residual,
    ResidualAndStencil,
    EarlyStencil(usize),
}

pub(super) struct Schedule {
    pub(super) partials: bool,
    pub(super) split_stencil: bool,
    pub(super) slots: Option<Vec<u32>>,
    rows: usize,
    pub(super) batches: Vec<Vec<usize>>,
    final_slot: Option<usize>,
}

pub(super) enum Product {
    Contiguous(std::ops::Range<usize>),
    Disjoint(RowBatch),
}

impl Buffers {
    pub(super) fn prepare_products(&mut self, schedule: Schedule) -> Result<(), Error> {
        let d = self.shape;
        let width = d.rank * d.grid;
        let f = self
            .full
            .as_ref()
            .ok_or(Error::Invalid("expected FP32 compact fit"))?;
        self.final_slot = schedule.final_slot;
        let rows = schedule.rows;
        for offsets in schedule.batches {
            let Some(&first) = offsets.first() else {
                self.products.push(None);
                continue;
            };
            if offsets[offsets.len() - 1] - first == rows * (offsets.len() - 1) {
                self.products.push(Some(Product::Contiguous(
                    first..first + rows * offsets.len(),
                )));
                continue;
            }
            // Preserve the wider disjoint product when smaller releases
            // form equally sized contiguous runs.
            let mut offsets = offsets;
            let mut rows = rows;
            if schedule.slots.is_some() {
                let run = offsets
                    .windows(2)
                    .take_while(|w| w[1] == w[0] + rows)
                    .count()
                    + 1;
                if run > 1
                    && offsets.len().is_multiple_of(run)
                    && offsets
                        .windows(2)
                        .enumerate()
                        .all(|(i, w)| (i + 1).is_multiple_of(run) == (w[1] != w[0] + rows))
                {
                    offsets = offsets.into_iter().step_by(run).collect();
                    rows *= run;
                }
            }
            let batch = self.blas.prepare_row_batch(
                [d.channels, d.side, width, d.side],
                [&self.input, &f.u, &f.mid],
                rows,
                &offsets,
            )?;
            self.products.push(Some(Product::Disjoint(batch)));
        }
        Ok(())
    }

    pub(super) fn horizontal_batch(&self, slot: usize) -> Result<(), Error> {
        let d = self.shape;
        let width = d.rank * d.grid;
        let f = self
            .full
            .as_ref()
            .ok_or(Error::Invalid("expected FP32 compact fit"))?;
        match &self.products[slot] {
            None => Ok(()),
            Some(Product::Contiguous(range)) => self.blas.product_rows(
                [d.channels, d.side, width, d.side],
                true,
                &self.input,
                &f.u,
                &f.mid,
                range.clone(),
            ),
            Some(Product::Disjoint(batch)) => {
                self.blas.product_table(batch, [&self.input, &f.u, &f.mid])
            }
        }
    }

    fn capture_rows(&self, offset: usize, rows: usize) -> Result<(), Error> {
        let d = self.shape;
        let slot = offset / rows;
        if self.final_slot != Some(slot) {
            if let Some(split) = &self.split
                && split.active(slot)
            {
                if self.residual_blas.is_some() && self.products[slot].is_some() {
                    crate::group::capture_independent(
                        self.blas.stream(),
                        || self.horizontal_batch(slot),
                        || self.gather_lanes(slot, split),
                    )?;
                } else {
                    self.horizontal_batch(slot)?;
                    self.gather_lanes(slot, split)?;
                }
            } else {
                self.horizontal_batch(slot)?;
            }
        }
        if let Some(partials) = &self.partials {
            for c in 0..d.channels {
                Arguments {
                    slices: vec![
                        slice(&self.input),
                        slice(self.right.buffer()),
                        slice(&partials.values),
                    ],
                    scalars: vec![d.side as u32, (c * d.side + offset) as u32, rows as u32],
                }
                .launch(
                    &partials.rows,
                    (d.modes * rows).div_ceil(8) as u32,
                    self.blas.stream(),
                )?;
            }
        }
        Ok(())
    }
}

/// One ordered FP32 compact exposure. Only the final release publishes.
/// Keep the owner and all prepared input rows alive through completion.
pub struct CudaProgressiveCompact {
    strips: GraphResources<Vec<ResidentStrip>>,
    inner: CudaCompactReconstructor,
    readout: CompactReadout,
    rows: usize,
}

impl CudaProgressiveCompact {
    /// Prepare captured strips with full R*x or opt-in two-level row sums.
    pub fn new(
        device: usize,
        plan: &CompactPlan,
        rows: usize,
        order: &[usize],
        row_partials: bool,
    ) -> Result<Self, Error> {
        Self::with_batch_size(device, plan, rows, order, row_partials, 1, false)
    }

    /// Batch ready strips and optionally fork the full residual alongside
    /// the final horizontal product on drivers with graph dependency support.
    /// Requalify FP32 rounding when changing the product shape.
    pub fn with_batch_size(
        device: usize,
        plan: &CompactPlan,
        rows: usize,
        order: &[usize],
        row_partials: bool,
        batch_size: usize,
        overlap_residual: bool,
    ) -> Result<Self, Error> {
        Self::prepare(
            device,
            plan,
            rows,
            order,
            batch_size,
            row_partials,
            overlap_residual.then_some(Fork::Residual),
        )
    }

    /// Fork the terminal grid products, original residual and shared stencil.
    /// Store 32 unreduced FP32 lanes per output. Capture serially if the
    /// driver does not support graph dependency updates.
    pub fn with_split_stencil(
        device: usize,
        plan: &CompactPlan,
        rows: usize,
        order: &[usize],
        batch_size: usize,
    ) -> Result<Self, Error> {
        if plan.stencil().is_none() {
            return Err(Error::Invalid("split requires a shared stencil"));
        }
        Self::prepare(
            device,
            plan,
            rows,
            order,
            batch_size,
            false,
            Some(Fork::ResidualAndStencil),
        )
    }

    /// Stage ready shared stencil groups every `interval` strips. For
    /// disjoint products, coalesce adjacent runs of equal height. Qualify
    /// the resulting FP32 GEMM shape against the complete input.
    pub fn with_early_stencil(
        device: usize,
        plan: &CompactPlan,
        rows: usize,
        order: &[usize],
        batch_size: usize,
        interval: usize,
    ) -> Result<Self, Error> {
        Self::prepare(
            device,
            plan,
            rows,
            order,
            batch_size,
            false,
            Some(Fork::EarlyStencil(interval)),
        )
    }

    fn prepare(
        device: usize,
        plan: &CompactPlan,
        rows: usize,
        order: &[usize],
        batch_size: usize,
        row_partials: bool,
        fork: Option<Fork>,
    ) -> Result<Self, Error> {
        if row_partials && fork.is_some() {
            return Err(Error::Invalid("overlap requires the original residual"));
        }
        let d = plan.shape();
        let readout = CompactReadout::new(d.side, rows, order)
            .map_err(|_| Error::Invalid("invalid compact strip geometry"))?;
        if plan.protected_modes() != 0 {
            return Err(Error::Invalid("progressive compact requires FP32"));
        }
        // One u32 linear thread ID per lane, including the padded warp tail.
        if row_partials && (d.modes * rows).div_ceil(8) > (u32::MAX as usize) / 256 {
            return Err(Error::Invalid("compact row launch overflow"));
        }
        let schedule = Schedule {
            partials: row_partials,
            split_stencil: matches!(fork, Some(Fork::ResidualAndStencil | Fork::EarlyStencil(_))),
            slots: if let Some(Fork::EarlyStencil(interval)) = fork {
                Some(
                    readout
                        .stencil_slots(plan, interval)
                        .map_err(|_| Error::Invalid("invalid early stencil"))?,
                )
            } else {
                None
            },
            rows,
            batches: readout
                .horizontal_batches(batch_size)
                .map_err(|_| Error::Invalid("invalid compact batch size"))?,
            final_slot: fork.map(|_| order[order.len() - 1] / rows),
        };
        let inner = CudaCompactReconstructor::prepare(device, plan, Some(schedule))?;
        let p = &inner.replay.prepared;
        let lifecycle = lock_lifecycle();
        let mut strips = Vec::with_capacity(order.len());
        let size = d.side * rows;
        for offset in (0..d.side).step_by(rows) {
            // An early upload may only stage rows. Do not instantiate an
            // empty graph when the product is deferred to a later release.
            let slot = offset / rows;
            let launch = row_partials
                || (p.buffers.final_slot != Some(slot)
                    && (p.buffers.products[slot].is_some()
                        || p.buffers.split.as_ref().is_some_and(|s| s.active(slot))));
            strips.push(ResidentStrip::capture(
                &p.buffers.input,
                d.side * d.side,
                offset * d.side,
                size,
                launch.then_some(|| p.buffers.capture_rows(offset, rows)),
            )?);
        }
        let strips = GraphResources::new(p.stream.clone(), strips);
        // GraphResources drains even if an upload fails. Release the
        // lifecycle mutex first so its destructor can acquire it.
        drop(lifecycle);
        for strip in strips.iter() {
            strip.upload.upload()?;
            if let Some(graph) = &strip.device {
                graph.upload()?;
            }
        }
        p.stream.synchronize()?;
        Ok(Self {
            strips,
            inner,
            readout,
            rows,
        })
    }

    /// Writable [channel, row, column] FP32 allocation. Order writes on the
    /// borrowed stream. Keep released rows unchanged until completion or reset.
    pub fn input_device_address(&self) -> u64 {
        self.inner.input_device_address()
    }

    /// Borrowed stream. Finish all external use before destruction.
    pub fn stream_handle(&self) -> *mut std::ffi::c_void {
        self.inner.stream_handle()
    }

    /// Supply a packed host [channel, row, column] strip. Only Ok(true)
    /// represents a successful, synchronized publication.
    pub fn process_block(
        &mut self,
        block: &[f32],
        metadata: SampleMetadata,
    ) -> Result<bool, Error> {
        self.submit(Some(block), metadata)
    }

    /// Consume rows already delivered to input_device_address() on this stream.
    pub fn process_device_block(&mut self, metadata: SampleMetadata) -> Result<bool, Error> {
        self.submit(None, metadata)
    }

    fn submit(&mut self, host: Option<&[f32]>, metadata: SampleMetadata) -> Result<bool, Error> {
        let replay = &mut self.inner.replay;
        replay.ensure_healthy()?;
        if self.readout.accept(metadata).is_err() {
            replay.finish(Ok(()))?;
            return Err(Error::Invalid("invalid compact release sequence"));
        }
        let terminal = metadata.is_terminal();
        let strip = &mut self.strips[metadata.offset() as usize / self.rows];
        if let Some(block) = host {
            if strip.staging.len() != block.len() {
                self.readout.abort();
                replay.finish(Ok(()))?;
                return Err(GemvError::InputExtent.into());
            }
            strip.staging.copy_from_slice(block);
        }
        let result = strip.launch(host.is_some());
        if result.is_err() {
            self.readout.abort();
            replay.finish(result)?;
        }
        if terminal {
            self.inner.process()?;
        }
        Ok(terminal)
    }

    /// Drain a partial exposure after a timeout and retain its ID.
    pub fn discard(&mut self) -> Result<(), Error> {
        self.inner.replay.ensure_healthy()?;
        self.inner.replay.finish(Ok(()))?;
        self.readout.abort();
        Ok(())
    }

    /// Drain a partial exposure before restarting acquisition.
    pub fn reset(&mut self) -> Result<(), Error> {
        self.discard()?;
        self.readout.reset();
        Ok(())
    }

    /// Last successful publication. Finish external reads before reuse.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.inner.output_device_address()
    }

    /// Copy the last successful publication.
    pub fn download_output(&mut self, out: &mut [f32]) -> Result<(), Error> {
        self.inner.download_output(out)
    }
}
