//! Fixed-address compact projection with graph-owned contraction scratch.
use super::{Arguments, Bindings, ResidentVector, slice};
use crate::{
    Error,
    cublas::{Blas, MixedOutput},
    driver::{DeviceBuffer, Function, Stream, parameter_buffer},
    gpu::DeviceMatrix,
    graph::operations::THREADS,
};
use filtergraph_algorithms::{AlgorithmProcessResult, CompactPlan, CompactShape, GemvError};

struct Stencil {
    bank: DeviceBuffer<f32>,
    bases: DeviceBuffer<u32>,
    groups: DeviceBuffer<u32>,
}

struct Protected {
    modes: usize,
    q: DeviceBuffer<f32>,
    partial: DeviceBuffer<f32>,
    project: Function,
    restore: Function,
    x: DeviceBuffer<u16>,
    u: DeviceBuffer<u16>,
    v: DeviceBuffer<u16>,
    mid: DeviceBuffer<u16>,
}

struct Full {
    u: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    mid: DeviceBuffer<f32>,
}

mod progressive;
pub use progressive::CudaProgressiveCompact;

struct PartialProducts {
    values: DeviceBuffer<f32>,
    rows: Function,
    reduce: Function,
}

struct StencilSlots {
    slots: DeviceBuffer<u32>,
    active: Vec<bool>,
}

impl SplitStencil {
    fn active(&self, slot: usize) -> bool {
        self.early.as_ref().is_some_and(|s| s.active[slot])
    }
}

struct SplitStencil {
    early: Option<StencilSlots>,
    lanes: DeviceBuffer<f32>,
    gather: Function,
    finish: Function,
}

struct Buffers {
    split: Option<SplitStencil>,
    products: Vec<Option<progressive::Product>>,
    final_slot: Option<usize>,
    partials: Option<PartialProducts>,
    full: Option<Full>,
    mixed: Option<Protected>,
    stencil: Option<Stencil>,
    correction: DeviceBuffer<f32>,
    validate: Function,
    gather: Function,
    gather_blocks: u32,
    shape: CompactShape,
    blas: Blas,
    residual_blas: Option<Blas>,
    input: DeviceBuffer<f32>,

    weights: DeviceBuffer<f32>,
    indices: DeviceBuffer<u16>,
    left: DeviceBuffer<f32>,
    right: DeviceMatrix,
    rows: DeviceBuffer<u32>,

    grid: DeviceBuffer<f32>,
    low: DeviceBuffer<f32>,
}

impl Buffers {
    fn horizontal(&self) -> Result<(), Error> {
        let d = self.shape;
        let width = d.rank * d.grid;
        if let Some(h) = &self.mixed {
            return self.blas.mixed_product(
                [d.channels, d.side, width, d.side],
                &h.x,
                &h.u,
                MixedOutput::Intermediate(&h.mid),
            );
        }
        let f = self
            .full
            .as_ref()
            .ok_or(Error::Invalid("missing compact factors"))?;
        self.blas.product(
            [d.channels, d.side, width, d.side],
            true,
            &self.input,
            &f.u,
            &f.mid,
        )
    }

    fn vertical(&self) -> Result<(), Error> {
        let d = self.shape;
        if let Some(h) = &self.mixed {
            return self.blas.mixed_product(
                [1, d.grid, d.grid, d.channels * d.side * d.rank],
                &h.v,
                &h.mid,
                MixedOutput::Grid(&self.grid),
            );
        }
        let f = self
            .full
            .as_ref()
            .ok_or(Error::Invalid("missing compact factors"))?;
        self.blas.product(
            [1, d.grid, d.grid, d.channels * d.side * d.rank],
            false,
            &f.v,
            &f.mid,
            &self.grid,
        )
    }

    fn residual(&self) -> Result<(), Error> {
        self.right.multiply(
            self.residual_blas.as_ref().unwrap_or(&self.blas),
            &self.input,
            &self.low,
        )
    }

    fn correct(&self) -> Result<(), Error> {
        let mut args = Arguments {
            slices: vec![
                slice(&self.input),
                slice(&self.weights),
                slice(&self.indices),
                slice(&self.left),
                slice(&self.low),
                slice(&self.correction),
            ],
            scalars: vec![self.shape.sparse as u32],
        };
        if let Some(h) = &self.mixed {
            // The first P values are Hx. Only the residual tail belongs to the gather.
            args.slices[4] = [
                self.low.cu_deviceptr() + 4 * h.modes as u64,
                (self.shape.modes - h.modes) as u64,
            ];
        }
        if let Some(st) = &self.stencil {
            args.slices
                .extend([slice(&st.bank), slice(&st.bases), slice(&st.groups)]);
            args.scalars[0] = self.shape.side as u32;
        }
        args.launch(&self.gather, self.gather_blocks, self.blas.stream())
    }

    fn gather_lanes(&self, slot: usize, split: &SplitStencil) -> Result<(), Error> {
        let st = self
            .stencil
            .as_ref()
            .ok_or(Error::Invalid("missing stencil"))?;
        let mut args = Arguments {
            slices: vec![
                slice(&self.input),
                slice(&self.weights),
                slice(&self.indices),
                slice(&st.bank),
                slice(&st.bases),
                slice(&st.groups),
                slice(&split.lanes),
            ],
            scalars: vec![self.shape.side as u32],
        };
        if let Some(early) = &split.early {
            args.slices.push(slice(&early.slots));
            args.scalars.push(slot as u32);
        }
        args.launch(&split.gather, self.gather_blocks, self.blas.stream())
    }

    fn split_stencil(&self, slot: usize, split: &SplitStencil) -> Result<(), Error> {
        let stream = self.blas.stream();
        let grid = || {
            self.horizontal_batch(slot)?;
            self.vertical()
        };
        let gather = || self.gather_lanes(slot, split);
        let correction = || {
            if split.early.is_some() && !split.active(slot) {
                self.residual()?;
            } else if self.residual_blas.is_some() {
                crate::group::capture_independent(stream, || self.residual(), gather)?;
            } else {
                self.residual()?;
                gather()?;
            }
            Arguments {
                slices: vec![
                    slice(&split.lanes),
                    slice(&self.left),
                    slice(&self.low),
                    slice(&self.correction),
                ],
                scalars: vec![],
            }
            .launch(&split.finish, self.gather_blocks, stream)
        };
        // Only the final grid selection needs both completed chains.
        if self.residual_blas.is_some() {
            crate::group::capture_independent(stream, grid, correction)
        } else {
            grid()?;
            correction()
        }
    }

    fn capture(&self, status: &DeviceBuffer<u32>) -> Result<(), Error> {
        Arguments {
            slices: if let Some(h) = &self.mixed {
                vec![slice(&self.input), slice(&h.x), slice(status)]
            } else {
                vec![slice(&self.input), slice(status)]
            },
            scalars: vec![],
        }
        .launch(
            &self.validate,
            self.input.len().div_ceil(THREADS as usize) as u32,
            self.blas.stream(),
        )?;
        // One validation root also keeps the same launch order when captured
        // without an upstream measurement. Neither product modifies the input.
        if !self.products.is_empty() {
            if let Some(partials) = &self.partials {
                Arguments {
                    slices: vec![slice(&partials.values), slice(&self.low)],
                    scalars: vec![],
                }
                .launch(
                    &partials.reduce,
                    self.shape.modes.div_ceil(8) as u32,
                    self.blas.stream(),
                )?;
            } else if let Some(slot) = self.final_slot {
                if let Some(split) = &self.split {
                    return self.split_stencil(slot, split);
                }
                if self.residual_blas.is_some() {
                    crate::group::capture_independent(
                        self.blas.stream(),
                        || self.horizontal_batch(slot),
                        || self.residual(),
                    )?;
                } else {
                    self.horizontal_batch(slot)?;
                    self.residual()?;
                }
            } else {
                self.residual()?;
            }
            if self.residual_blas.is_some() {
                return crate::group::capture_independent(
                    self.blas.stream(),
                    || self.vertical(),
                    || self.correct(),
                );
            }
            self.vertical()?;
            return self.correct();
        }
        if self.residual_blas.is_none() {
            self.horizontal()?;
            self.vertical()?;
            self.residual()?;
            return self.correct();
        }
        if self.mixed.is_some() {
            // Only the final grid selection depends on both branches.
            return crate::group::capture_independent(
                self.blas.stream(),
                || {
                    self.horizontal()?;
                    self.vertical()
                },
                || {
                    self.residual()?;
                    self.correct()
                },
            );
        }
        crate::group::capture_independent(
            self.blas.stream(),
            || self.horizontal(),
            || self.residual(),
        )?;
        // The sparse and low-rank terms need R x, but not the grid. Submit
        // the smaller vertical contraction first so it runs alongside the
        // gather. The final grid selection is downstream of both branches.
        crate::group::capture_independent(self.blas.stream(), || self.vertical(), || self.correct())
    }
}

impl Bindings for Buffers {
    fn staging_bytes(&self) -> usize {
        self.input.len() * size_of::<f32>()
    }

    fn warmup(&self, _: &DeviceBuffer<f32>) -> Result<(), Error> {
        self.horizontal()?;
        for slot in 0..self.products.len() {
            self.horizontal_batch(slot)?;
        }
        self.vertical()?;
        self.residual()
    }

    fn enqueue_before(
        &self,
        _: Option<u32>,
        _: usize,
        _: &Stream,
        _: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Result<(), Error> {
        self.capture(status)
    }

    fn enqueue_after(
        &self,
        stream: &Stream,
        out: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Result<(), Error> {
        if let Some(h) = &self.mixed {
            Arguments {
                slices: vec![slice(&h.q), slice(out), slice(&h.partial)],
                scalars: vec![],
            }
            .launch(&h.project, (32 * h.modes) as u32, stream)?;
            Arguments {
                slices: vec![
                    slice(&h.q),
                    [self.low.cu_deviceptr(), h.modes as u64],
                    slice(&h.partial),
                    slice(out),
                    slice(status),
                ],
                scalars: vec![],
            }
            .launch(
                &h.restore,
                out.len().div_ceil(THREADS as usize) as u32,
                stream,
            )?;
        }
        Ok(())
    }

    fn arguments(
        &self,
        _: usize,
        _: Option<&DeviceBuffer<f32>>,
        out: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.grid),
                slice(&self.rows),
                slice(&self.correction),
                slice(out),
                slice(status),
            ],
            scalars: vec![],
        }
    }
}

/// Resident separable projection with sparse and low-rank corrections.
pub struct CudaCompactReconstructor {
    replay: ResidentVector<Buffers>,
}

impl CudaCompactReconstructor {
    /// Upload a validated fit once and capture every intermediate on the same stream.
    pub fn new(device: usize, plan: &CompactPlan) -> Result<Self, Error> {
        Self::prepare(device, plan, None)
    }

    fn prepare(
        device: usize,
        plan: &CompactPlan,
        progressive: Option<progressive::Schedule>,
    ) -> Result<Self, Error> {
        let d = plan.shape();
        let f = plan.coefficients();
        let columns = d.channels * d.side * d.side;
        let gather_blocks = u32::try_from(d.outputs.div_ceil((THREADS / 32) as usize))
            .map_err(|_| Error::Invalid("compact launch overflow"))?;
        let replay = ResidentVector::capture(
            device,
            d.outputs,
            d.outputs,
            ("compact_combine_f32", THREADS),
            None,
            None,
            |stream, module| {
                let stencil = match plan.stencil() {
                    Some((bank, bases, groups)) => Some(Stencil {
                        bank: parameter_buffer(stream, bank)?,
                        bases: parameter_buffer(stream, bases)?,
                        groups: parameter_buffer(stream, groups)?,
                    }),
                    None => None,
                };
                let name = if stencil.is_some() {
                    "compact_stencil_f32"
                } else {
                    "compact_reconstruction_f32"
                };
                let modes = plan.protected_modes();
                let (mixed, left, validate) = if let Some((u, v)) = plan.half_factors() {
                    let mut q = vec![0.; d.outputs * modes];
                    let mut tail = Vec::with_capacity(d.outputs * (d.modes - modes));
                    for (i, row) in f.left.chunks_exact(d.modes).enumerate() {
                        for j in 0..modes {
                            q[j * d.outputs + i] = row[j];
                        }
                        tail.extend_from_slice(&row[modes..]);
                    }
                    (
                        Some(Protected {
                            modes,
                            q: parameter_buffer(stream, &q)?,
                            partial: DeviceBuffer::zeroed(stream, modes * 32)?,
                            project: module.load_function("compact_project")?,
                            restore: module.load_function("compact_restore")?,
                            x: DeviceBuffer::zeroed(stream, columns)?,
                            u: parameter_buffer(stream, &u)?,
                            v: parameter_buffer(stream, &v)?,
                            mid: DeviceBuffer::zeroed(stream, u.len())?,
                        }),
                        parameter_buffer(stream, &tail)?,
                        "compact_narrow",
                    )
                } else {
                    (
                        None,
                        parameter_buffer(stream, &f.left)?,
                        "compact_validate_f32",
                    )
                };
                let mut buffers = Buffers {
                    split: if progressive.as_ref().is_some_and(|s| s.split_stencil) {
                        if gather_blocks > u32::MAX / THREADS {
                            return Err(Error::Invalid("compact stencil launch overflow"));
                        }
                        let early = if let Some(schedule) = &progressive
                            && let Some(slots) = &schedule.slots
                        {
                            let mut active = vec![false; schedule.batches.len()];
                            for &slot in slots {
                                active[slot as usize] = true;
                            }
                            Some(StencilSlots {
                                slots: parameter_buffer(stream, slots)?,
                                active,
                            })
                        } else {
                            None
                        };
                        let kernel = if early.is_some() {
                            "compact_ready_lanes_f32"
                        } else {
                            "compact_stencil_lanes_f32"
                        };
                        Some(SplitStencil {
                            early,
                            lanes: DeviceBuffer::zeroed(stream, d.outputs * 32)?,
                            gather: module.load_function(kernel)?,
                            finish: module.load_function("compact_finish_stencil_f32")?,
                        })
                    } else {
                        None
                    },
                    products: Vec::new(),
                    final_slot: None,
                    partials: if progressive.as_ref().is_some_and(|s| s.partials) {
                        Some(PartialProducts {
                            values: DeviceBuffer::zeroed(stream, d.modes * d.channels * d.side)?,
                            rows: module.load_function("compact_row_partials")?,
                            reduce: module.load_function("compact_row_reduce")?,
                        })
                    } else {
                        None
                    },
                    mixed,
                    stencil,
                    validate: module.load_function(validate)?,
                    gather: module.load_function(name)?,
                    gather_blocks,
                    correction: DeviceBuffer::zeroed(stream, d.outputs)?,
                    shape: d,
                    blas: if modes > 0 {
                        Blas::mixed(stream)?
                    } else {
                        Blas::new(stream)?
                    },
                    // A concurrent split reduction cannot share cuBLAS scratch.
                    residual_blas: crate::driver::supports_driver_api(12030)
                        .then(|| Blas::new(stream))
                        .transpose()?,
                    input: DeviceBuffer::zeroed(stream, columns)?,
                    full: if modes == 0 {
                        Some(Full {
                            u: parameter_buffer(stream, &f.horizontal)?,
                            v: parameter_buffer(stream, &f.vertical)?,
                            mid: DeviceBuffer::zeroed(stream, f.horizontal.len())?,
                        })
                    } else {
                        None
                    },
                    weights: parameter_buffer(stream, &f.weights)?,
                    indices: parameter_buffer(stream, &f.indices)?,
                    left,
                    right: DeviceMatrix::from_row_major(stream, d.modes, columns, &f.right)?,
                    rows: parameter_buffer(stream, &f.rows)?,

                    grid: DeviceBuffer::zeroed(stream, d.grid * d.grid)?,
                    low: DeviceBuffer::zeroed(stream, d.modes)?,
                };
                if let Some(schedule) = progressive {
                    buffers.prepare_products(schedule)?;
                }
                Ok(buffers)
            },
        )?;
        Ok(Self { replay })
    }
    /// Upload all input planes in calibration order.
    pub fn upload_input(&mut self, input: &[f32]) -> Result<(), Error> {
        self.replay
            .upload_operand(|b| &b.input, input, GemvError::InputExtent.into())
    }
    /// Writable resident vector. Finish external writes before replay or destruction.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.input.cu_deviceptr()
    }
    /// Borrowed CUDA stream handle for same-context graph capture.
    pub fn stream_handle(&self) -> *mut std::ffi::c_void {
        self.replay.prepared.stream.cu_stream().cast()
    }

    /// Append the projection to a caller-owned capture on this stream.
    /// Returns device addresses of the scratch output and sticky u32 error word.
    /// This operation never publishes a standalone result.
    ///
    /// # External graph ownership
    /// Capture and replay exclusively on this stream with the owning context current.
    /// Before replay initialize the error word to u32::MAX and provide a complete
    /// input. Discard all results since initialization if the word changes.
    /// Finish all work and destroy derived graphs before other use or drop of self.
    /// On error abort capture and discard the graph.
    pub fn capture_projection(&mut self) -> Result<(u64, u64), Error> {
        self.replay.ensure_healthy()?;
        let p = &self.replay.prepared;
        crate::driver::require_capture(&p.stream)?;
        let slot = self.replay.published.map_or(0, |i| 1 - i);
        let out = &p.outputs[slot];
        p.buffers.capture(&p.status)?;
        p.buffers
            .arguments(slot, None, out, &p.status)
            .launch_grid(&p.function, p.grid, &p.stream)?;
        p.buffers.enqueue_after(&p.stream, out, &p.status)?;
        Ok((out.cu_deviceptr(), p.status.cu_deviceptr()))
    }

    /// Validate all input coordinates and publish only a finite complete projection.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.replay.process(|rank| match rank {
            1 => Some(GemvError::NonFiniteInput.into()),
            2 => Some(GemvError::NonFiniteOutput.into()),
            _ => None,
        })
    }
    /// Read-only last publication. Finish external reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }
    /// Copy the most recent successful result to the caller.
    pub fn download_output(&mut self, out: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(out, GemvError::OutputExtent.into())
    }
    /// Stateless projection, with no history to clear.
    pub fn reset(&mut self) {}
}
