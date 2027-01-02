//! Captured CUDA replay with failure-atomic vector publication.
#[forbid(unsafe_code)]
pub(crate) mod array_statistics;
#[forbid(unsafe_code)]
pub(crate) mod biquad;
#[forbid(unsafe_code)]
pub(crate) mod calibration_matrix;
#[forbid(unsafe_code)]
pub(crate) mod calibration_probe;
#[forbid(unsafe_code)]
pub(crate) mod centroid;
#[forbid(unsafe_code)]
pub(crate) mod chopped_difference;
#[forbid(unsafe_code)]
pub(crate) mod compact;
#[forbid(unsafe_code)]
pub(crate) mod corrector_allocation;
#[forbid(unsafe_code)]
pub(crate) mod curvature;
#[forbid(unsafe_code)]
pub(crate) mod differential_pupils;
#[forbid(unsafe_code)]
pub(crate) mod docrime;
#[forbid(unsafe_code)]
pub(crate) mod exposure_mean;
#[cfg(feature = "cutile")]
mod feedback_tile;
pub(crate) mod indexed_reconstruction;
#[forbid(unsafe_code)]
pub(crate) mod mirror_projection;
#[forbid(unsafe_code)]
pub(crate) mod ml_llowfs;
#[forbid(unsafe_code)]
pub(crate) mod modal_lqg;
#[forbid(unsafe_code)]
pub(crate) mod optical_gain;
#[forbid(unsafe_code)]
pub(crate) mod pdm_limits;
#[forbid(unsafe_code)]
pub(crate) mod piston_correction;
#[forbid(unsafe_code)]
pub(crate) mod pseudo_open_loop;
#[forbid(unsafe_code)]
pub(crate) mod pyramid_reconstruction;
#[forbid(unsafe_code)]
pub(crate) mod reconstruction;
#[forbid(unsafe_code)]
pub(crate) mod scc_correction;
#[forbid(unsafe_code)]
pub(crate) mod scc_pixel_residual;
#[forbid(unsafe_code)]
pub(crate) mod scc_push_pull;
#[forbid(unsafe_code)]
pub(crate) mod scc_spatial_carrier;
#[forbid(unsafe_code)]
pub(crate) mod scc_weighted_reconstruction;
pub(crate) mod shack_hartmann_block;
#[forbid(unsafe_code)]
pub(crate) mod shack_hartmann_summary;
#[forbid(unsafe_code)]
pub(crate) mod stroke_optimization;
#[forbid(unsafe_code)]
pub(crate) mod temporal;
#[forbid(unsafe_code)]
pub(crate) mod zernike;

use std::sync::Arc;

use cuda_core::{DriverError, launch_kernel_on_stream};
use filtergraph_algorithms::{AlgorithmProcessResult, PdmCommandPlan};

use crate::{
    Error,
    driver::{
        DeviceBuffer, Function, Graph, Module, PinnedHostBuffer, Stream, capture, kernel_arg,
        kernel_slice, kernel_stream, load_kernels, memcpy_dtoh_async, memcpy_htod_async,
        memset_d8_async, parameter_buffer, pinned,
    },
    gpu::{GraphResources, lock_lifecycle},
    graph::{byte_extent, operations::THREADS},
};

// A strip owns its staging area until the resident stream drains. The
// sequence guard prevents reuse during an exposure.
struct ResidentStrip {
    device: Option<Graph>,
    upload: Graph,
    staging: PinnedHostBuffer<f32>,
}

impl ResidentStrip {
    fn capture(
        input: &DeviceBuffer<f32>,
        plane: usize,
        start: usize,
        size: usize,
        enqueue: Option<impl FnOnce() -> Result<(), Error>>,
    ) -> Result<Self, Error> {
        if plane == 0
            || !input.len().is_multiple_of(plane)
            || start >= plane
            || size == 0
            || size > plane - start
        {
            return Err(Error::Invalid("invalid resident input strip"));
        }
        let stream = input.stream();
        let channels = input.len() / plane;
        let staging = pinned::<f32>(stream.context(), size * channels)?;
        let upload = capture(stream, || {
            for c in 0..channels {
                let at = c * plane + start;
                // SAFETY: checked disjoint plane ranges. Transfer lengths are
                // in f32 elements, device addresses in bytes.
                unsafe {
                    memcpy_htod_async(
                        input.cu_deviceptr() + (at * size_of::<f32>()) as u64,
                        staging.as_ptr().add(c * size),
                        size,
                        stream,
                    )?;
                }
            }
            Ok(())
        })?;
        let device = enqueue.map(|submit| capture(stream, submit)).transpose()?;
        Ok(Self {
            device,
            upload,
            staging,
        })
    }

    fn launch(&self, upload: bool) -> Result<(), DriverError> {
        // SAFETY: the private resident owner retains both graphs, pinned
        // source and device buffers and drains on abort, completion or drop.
        unsafe {
            if upload {
                self.upload.launch()?;
            }
            if let Some(graph) = &self.device {
                graph.launch()?;
            }
            Ok(())
        }
    }
}

pub(crate) struct PublishedParameter<T> {
    adopted: T,
    previous: Option<T>,
    adopted_is_published: bool,
}

impl<T> PublishedParameter<T> {
    pub(crate) fn new(adopted: T) -> Self {
        Self {
            adopted,
            previous: None,
            adopted_is_published: false,
        }
    }
    pub(crate) fn adopted(&self) -> &T {
        &self.adopted
    }
    pub(crate) fn adopted_mut(&mut self) -> &mut T {
        &mut self.adopted
    }
    pub(crate) fn adopt(&mut self, next: T) {
        let old = std::mem::replace(&mut self.adopted, next);
        if self.adopted_is_published {
            self.previous = Some(old);
            self.adopted_is_published = false;
        }
    }
    // Reclamation stays on the parameter adoption path.
    pub(crate) fn publish(&mut self) {
        self.adopted_is_published = true;
    }
    pub(crate) fn published(&self) -> Option<&T> {
        if self.adopted_is_published {
            Some(&self.adopted)
        } else {
            self.previous.as_ref()
        }
    }
    pub(crate) fn published_mut(&mut self) -> Option<&mut T> {
        if self.adopted_is_published {
            Some(&mut self.adopted)
        } else {
            self.previous.as_mut()
        }
    }
}

pub(crate) enum VectorOperation<'a> {
    LinearCombination((f32, f32)),
    Offset(&'a [f32]),
    LinearCombinationWithOffset((f32, f32), &'a [f32]),
    SystemFlat(&'a [f32]),
    EngineeringOffset(&'a [f32]),
    SystemFlatWithEngineeringOffset(&'a [f32], &'a [f32]),
    CommandConditioning(&'a PdmCommandPlan<f32>, &'a [f32]),
    OpticalGainCorrection(&'a [f32]),
    PhysicalOffsetReference(&'a [f32]),
    OpticalGainWithPhysicalOffsetReference(&'a [f32], &'a [f32]),
}

struct Slew {
    limits: DeviceBuffer<f32>,
    initial: DeviceBuffer<f32>,
}

struct CommandBuffers {
    feedback: [DeviceBuffer<f32>; 2],
    slew: Option<Slew>,
}

pub(crate) struct VectorBuffers {
    operands: Vec<DeviceBuffer<f32>>,
    command: Option<CommandBuffers>,
    scales: Option<(f32, f32)>,
}

// Keep the block size paired with the grid it was computed for. Standalone
// capture and execution groups must honor the same kernel launch contract.
#[derive(Clone, Copy)]
pub(crate) struct Grid {
    blocks: u32,
    threads: u32,
}

impl Grid {
    pub(crate) fn standard(blocks: u32) -> Self {
        Self {
            blocks,
            threads: THREADS,
        }
    }
}

// Every implementation pairs its argument order with one of the embedded kernel entries.
// Slice packets precede the 32-bit scalar arguments. FP32 scalars retain their exact bits.
pub(crate) struct Arguments {
    pub(crate) slices: Vec<[u64; 2]>,
    pub(crate) scalars: Vec<u32>,
}

impl Arguments {
    pub(crate) fn launch(
        &self,
        kernel: &Function,
        blocks: u32,
        stream: &Stream,
    ) -> Result<(), Error> {
        self.launch_grid(kernel, Grid::standard(blocks), stream)
    }

    pub(crate) fn launch_grid(
        &self,
        kernel: &Function,
        grid: Grid,
        stream: &Stream,
    ) -> Result<(), Error> {
        let mut args: Vec<_> = self
            .slices
            .iter()
            .flatten()
            .map(kernel_arg)
            .chain(self.scalars.iter().map(kernel_arg))
            .collect();
        // SAFETY: Each binding matches the selected PTX ABI and launch contract.
        // Prepared retains the allocations and every writable view is disjoint
        // from the other views of its kernel. Capture copies the argument values.
        unsafe {
            launch_kernel_on_stream(
                kernel,
                (grid.blocks, 1, 1),
                (grid.threads, 1, 1),
                0,
                stream,
                &mut args,
            )?;
        }
        Ok(())
    }
}

fn slice<T>(buffer: &DeviceBuffer<T>) -> [u64; 2] {
    kernel_slice::<T>(buffer.cu_deviceptr(), buffer.len() as u64)
}

// A companion validates or transforms the input, or consumes the main kernel results.
enum Companion<T> {
    Before(T),
    After(T),
}

// Both products use the same prepared handle. The intermediate is an
// explicit FP32 vector, also consumed by the ordered validation kernels.
pub(crate) struct ProjectionPair<'a> {
    blas: &'a crate::cublas::Blas,
    input: &'a DeviceBuffer<f32>,
    completion: &'a DeviceBuffer<f32>,
    full: &'a DeviceBuffer<f32>,
    projection: &'a DeviceBuffer<f32>,
}

pub(crate) trait Bindings {
    fn warmup(&self, _output: &DeviceBuffer<f32>) -> Result<(), Error> {
        Ok(())
    }

    fn projection_pair(&self) -> Option<ProjectionPair<'_>> {
        None
    }

    fn enqueue_before(
        &self,
        _mode: Option<u32>,
        _slot: usize,
        _stream: &Stream,
        _output: &DeviceBuffer<f32>,
        _status: &DeviceBuffer<u32>,
    ) -> Result<(), Error> {
        Ok(())
    }

    fn enqueue_after(
        &self,
        _stream: &Stream,
        _output: &DeviceBuffer<f32>,
        _status: &DeviceBuffer<u32>,
    ) -> Result<(), Error> {
        Ok(())
    }

    const CHECK_STATUS: bool = true;
    /// The operation retains recurrence in a port other than its primary Float32 output.
    const TRACK_PUBLICATION: bool = false;
    const STATUS_WORDS: usize = 1;
    /// For short projections a final store avoids a separate four-byte DMA transfer.
    const MAP_STATUS: bool = false;
    // Each entry selects a set of captured operands. The first mode also
    // supplies the initial-state graphs for a recurrent operation.
    fn capture_modes(&self) -> &'static [Option<u32>] {
        &[None]
    }

    fn bind_mode(&self, mode: u32, args: &mut Arguments) {
        args.scalars.push(mode);
    }

    fn launch_lanes(&self) -> Option<usize> {
        None
    }

    fn companion_blocks(&self) -> u32 {
        1
    }

    fn staging_bytes(&self) -> usize {
        0
    }

    fn successful_status(&self, status: u32) -> bool {
        status == u32::MAX
    }

    fn companion_arguments(
        &self,
        _slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        _output: &DeviceBuffer<f32>,
        _status: &DeviceBuffer<u32>,
    ) -> Arguments {
        unreachable!("companion kernel selected without a corresponding ABI")
    }

    fn arguments(
        &self,
        slot: usize,
        previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments;
    fn initial_current(&self) -> Option<&DeviceBuffer<f32>> {
        None
    }
}

impl Bindings for VectorBuffers {
    fn arguments(
        &self,
        slot: usize,
        previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let mut slices: Vec<_> = self.operands.iter().map(slice).collect();
        if let Some(command) = &self.command {
            let empty = kernel_slice::<f32>(0, 0);
            slices.push(
                command
                    .slew
                    .as_ref()
                    .map_or(empty, |slew| slice(&slew.limits)),
            );
            slices.push(previous.map_or(empty, slice));
        }
        slices.push(slice(output));
        if let Some(command) = &self.command {
            slices.push(slice(&command.feedback[slot]));
        }
        slices.push(slice(status));
        let scalars = self
            .scales
            .map_or_else(Vec::new, |(a, b)| vec![a.to_bits(), b.to_bits()]);
        Arguments { slices, scalars }
    }

    fn initial_current(&self) -> Option<&DeviceBuffer<f32>> {
        Some(&self.command.as_ref()?.slew.as_ref()?.initial)
    }
}

struct Prepared<B> {
    // Destroy graph executables before buffers referenced by their nodes.
    graphs: Vec<[Graph; 2]>,
    initial_graphs: Option<[Graph; 2]>,
    function: Function,
    grid: Grid,
    companion: Option<Companion<Function>>,
    stream: Arc<Stream>,
    buffers: B,
    outputs: [DeviceBuffer<f32>; 2],
    status: DeviceBuffer<u32>,
    host_status: PinnedHostBuffer<u32>,
    staging: PinnedHostBuffer<f32>,
}

// Without a publication, replay writes slot zero and recurrent graphs read slot one.
const UNPUBLISHED_HISTORY: usize = 1;

pub(crate) struct ResidentVector<B = VectorBuffers> {
    prepared: GraphResources<Prepared<B>>,
    published: Option<usize>,
    use_initial_current: bool,
    faulted: bool,
}

impl ResidentVector {
    // Each slice lowers to a 64-bit device address and element count in PTX.
    pub(crate) fn new(
        device: usize,
        extent: usize,
        operation: VectorOperation<'_>,
    ) -> Result<Self, Error> {
        // Select the entry point and its complete ABI together before capture.
        use VectorOperation::*;
        let (kernel, scales, parameters): (_, _, &[&[f32]]) = match operation {
            OpticalGainCorrection(gains) => ("optical_gain_correction_f32", None, &[gains]),
            PhysicalOffsetReference(correction) => {
                ("physical_offset_reference_f32", None, &[correction])
            }
            OpticalGainWithPhysicalOffsetReference(gains, correction) => (
                "optical_gain_physical_offset_reference_f32",
                None,
                &[gains, correction],
            ),
            CommandConditioning(plan, _) => (
                "command_conditioning_f32",
                None,
                &[plan.lower_limits(), plan.upper_limits()],
            ),
            LinearCombination(scales) => ("vector_linear_combination_f32", Some(scales), &[]),
            Offset(offset) => ("vector_offset_f32", None, &[offset]),
            LinearCombinationWithOffset(scales, offset) => (
                "vector_linear_combination_offset_f32",
                Some(scales),
                &[offset],
            ),
            SystemFlat(flat) => ("pdm_system_flat_f32", None, &[flat]),
            EngineeringOffset(offset) => ("pdm_engineering_offset_f32", None, &[offset]),
            SystemFlatWithEngineeringOffset(flat, offset) => (
                "pdm_system_flat_engineering_offset_f32",
                None,
                &[flat, offset],
            ),
        };
        if parameters.iter().any(|p| p.len() != extent) {
            return Err(Error::Invalid("vector parameter extent differs from input"));
        }
        Self::prepare(device, extent, extent, kernel, |stream, _| {
            let mut operands = vec![DeviceBuffer::<f32>::zeroed(stream, extent)?];
            if scales.is_some() {
                operands.push(DeviceBuffer::zeroed(stream, extent)?);
            }
            for parameter in parameters {
                operands.push(parameter_buffer(stream, parameter)?);
            }
            let command = if let CommandConditioning(plan, initial) = operation {
                if initial.len() != extent {
                    return Err(Error::Invalid(
                        "initial command extent differs from request",
                    ));
                }
                let slew = plan
                    .slew_limits()
                    .map(|limits| -> Result<_, Error> {
                        Ok(Slew {
                            limits: parameter_buffer(stream, limits)?,
                            initial: parameter_buffer(stream, initial)?,
                        })
                    })
                    .transpose()?;
                Some(CommandBuffers {
                    feedback: [
                        DeviceBuffer::zeroed(stream, extent)?,
                        DeviceBuffer::zeroed(stream, extent)?,
                    ],
                    slew,
                })
            } else {
                None
            };
            Ok(VectorBuffers {
                operands,
                command,
                scales,
            })
        })
    }

    pub(crate) fn address(&self, index: usize) -> u64 {
        self.prepared.buffers.operands[index].cu_deviceptr()
    }

    pub(crate) fn upload(
        &mut self,
        index: usize,
        values: &[f32],
        extent_error: Error,
    ) -> Result<(), Error> {
        self.upload_operand(|b| &b.operands[index], values, extent_error)
    }

    pub(crate) fn feedback_device_address(&self) -> Result<u64, Error> {
        let slot = self.published_slot()?;
        let command = self
            .prepared
            .buffers
            .command
            .as_ref()
            .ok_or(Error::Invalid("vector has no constraint feedback"))?;
        Ok(command.feedback[slot].cu_deviceptr())
    }

    pub(crate) fn download_feedback(
        &mut self,
        output: &mut [f32],
        extent_error: Error,
    ) -> Result<(), Error> {
        let address = self.feedback_device_address()?;
        self.download(address, self.extent(), output, extent_error)
    }
}

impl<B> ResidentVector<B> {
    fn prepare(
        device: usize,
        input_len: usize,
        output_len: usize,
        kernel: &str,
        prepare_buffers: impl FnOnce(&Arc<Stream>, &Arc<Module>) -> Result<B, Error>,
    ) -> Result<Self, Error>
    where
        B: Bindings,
    {
        Self::prepare_with_companion(device, input_len, output_len, kernel, None, prepare_buffers)
    }

    fn prepare_with_companion(
        device: usize,
        input_len: usize,
        output_len: usize,
        kernel: &str,
        companion: Option<Companion<&str>>,
        prepare_buffers: impl FnOnce(&Arc<Stream>, &Arc<Module>) -> Result<B, Error>,
    ) -> Result<Self, Error>
    where
        B: Bindings,
    {
        Self::capture(
            device,
            input_len,
            output_len,
            (kernel, THREADS),
            companion,
            None,
            prepare_buffers,
        )
    }

    fn capture(
        device: usize,
        input_len: usize,
        output_len: usize,
        (kernel, threads): (&str, u32),
        companion: Option<Companion<&str>>,
        stream: Option<Arc<Stream>>,
        prepare_buffers: impl FnOnce(&Arc<Stream>, &Arc<Module>) -> Result<B, Error>,
    ) -> Result<Self, Error>
    where
        B: Bindings,
    {
        let lanes = input_len.max(output_len);
        byte_extent::<f32>(lanes)?;
        let lifecycle = lock_lifecycle();
        let stream = stream.map_or_else(|| kernel_stream(device), Ok)?;
        let module = load_kernels(&stream)?;
        let function = module.load_function(kernel)?;
        let companion = match companion {
            Some(Companion::Before(entry)) => Some(Companion::Before(module.load_function(entry)?)),
            Some(Companion::After(entry)) => Some(Companion::After(module.load_function(entry)?)),
            None => None,
        };
        let buffers = prepare_buffers(&stream, &module)?;
        let outputs = [
            DeviceBuffer::zeroed(&stream, output_len)?,
            DeviceBuffer::zeroed(&stream, output_len)?,
        ];
        let status = DeviceBuffer::<u32>::zeroed(&stream, B::STATUS_WORDS)?;
        let mut host_status = pinned::<u32>(stream.context(), B::STATUS_WORDS)?;
        host_status.fill(u32::MAX);
        let publish = if B::CHECK_STATUS && B::MAP_STATUS && B::STATUS_WORDS == 1 {
            match crate::driver::mapped_status(&mut host_status)? {
                Some(address) => Some((module.load_function("publish_frame_status")?, address)),
                None => None,
            }
        } else {
            None
        };
        let staging_len = lanes.max(buffers.staging_bytes().div_ceil(size_of::<f32>()));
        let staging = pinned::<f32>(stream.context(), staging_len)?;
        let pair = buffers.projection_pair();
        // Restrict submissions to operands borrowed from these bindings and
        // the two owned candidate slots, including across parameter adoption.
        let project = |pair: &ProjectionPair<'_>, slot: Option<usize>| {
            let (matrix, input, output) = match slot {
                None => (pair.completion, pair.input, pair.full),
                Some(i) => (pair.projection, pair.full, &outputs[i]),
            };
            let rows = i32::try_from(output.len())
                .map_err(|_| Error::Invalid("physical projection rows"))?;
            let columns = i32::try_from(input.len())
                .map_err(|_| Error::Invalid("physical projection columns"))?;
            if !Arc::ptr_eq(pair.blas.stream(), &stream)
                || rows == 0
                || columns == 0
                || output.len().checked_mul(input.len()) != Some(matrix.len())
                || [input, matrix, output]
                    .iter()
                    .any(|b| b.stream().context().cu_ctx() != pair.blas.stream().context().cu_ctx())
                || output.cu_deviceptr() == input.cu_deviceptr()
                || output.cu_deviceptr() == matrix.cu_deviceptr()
            {
                return Err(Error::Invalid("incompatible physical projection operands"));
            }
            // SAFETY: The disjoint output, matrix and input have the checked extents
            // and context. ResidentVector keeps these whole allocations alive through
            // stream completion and serializes both products on the handle's stream.
            unsafe {
                pair.blas.gemv_column_major(
                    rows,
                    columns,
                    matrix.cu_deviceptr(),
                    input.cu_deviceptr(),
                    output.cu_deviceptr(),
                )
            }
        };
        let warmup = if let Some(pair) = &pair {
            project(pair, None).and_then(|()| project(pair, Some(0)))
        } else {
            buffers.warmup(&outputs[0])
        };
        if let Err(error) = stream.synchronize() {
            // The warmup may still reference the operation's device allocations.
            std::mem::forget((buffers, outputs));
            return Err(error.into());
        }
        warmup?;

        let launch_lanes = buffers.launch_lanes().unwrap_or(lanes);
        if launch_lanes == 0 || launch_lanes > lanes {
            return Err(Error::Invalid(
                "kernel launch extent exceeds prepared geometry",
            ));
        }
        let grid = Grid {
            blocks: (launch_lanes as u32).div_ceil(threads),
            threads,
        };
        let mut capture_output = |mode, slot: usize, previous: Option<&DeviceBuffer<f32>>| {
            let mut args = buffers.arguments(slot, previous, &outputs[slot], &status);
            if let Some(mode) = mode {
                buffers.bind_mode(mode, &mut args);
            }
            capture(&stream, || {
                if B::CHECK_STATUS {
                    // SAFETY: status owns this many writable words on the stream.
                    unsafe {
                        memset_d8_async(
                            status.cu_deviceptr(),
                            0xff,
                            status.len() * size_of::<u32>(),
                            &stream,
                        )?;
                    }
                }
                if let Some(Companion::Before(prepass)) = &companion {
                    let mut args =
                        buffers.companion_arguments(slot, previous, &outputs[slot], &status);
                    if let (Some(bound), Some(pair)) = (mode, &pair) {
                        project(pair, None)?;
                        buffers.bind_mode(bound, &mut args);
                    }
                    args.launch(prepass, buffers.companion_blocks(), &stream)?;
                }
                if let (Some(_), Some(pair)) = (mode, &pair) {
                    project(pair, Some(slot))?;
                } else {
                    buffers.enqueue_before(mode, slot, &stream, &outputs[slot], &status)?;
                }
                args.launch_grid(&function, grid, &stream)?;
                buffers.enqueue_after(&stream, &outputs[slot], &status)?;
                if let Some(Companion::After(reduction)) = &companion {
                    buffers
                        .companion_arguments(slot, previous, &outputs[slot], &status)
                        .launch(reduction, buffers.companion_blocks(), &stream)?;
                }
                if let Some((kernel, address)) = &publish {
                    // Prepared owns the mapped destination. finish() waits for
                    // this stream before the host observes either candidate.
                    Arguments {
                        slices: vec![
                            slice(&status),
                            crate::driver::kernel_slice::<u32>(*address, 1),
                        ],
                        scalars: vec![],
                    }
                    .launch_grid(
                        kernel,
                        Grid {
                            blocks: 1,
                            threads: 1,
                        },
                        &stream,
                    )?;
                } else if B::CHECK_STATUS {
                    // SAFETY: Both status buffers have the same extent and outlive capture and replay.
                    unsafe {
                        memcpy_dtoh_async(
                            host_status.as_mut_ptr(),
                            status.cu_deviceptr(),
                            status.len(),
                            &stream,
                        )?;
                    }
                }
                Ok(())
            })
        };
        // Each candidate reads the last publication in the opposite slot. A reset
        // instead selects the immutable initial state until the next successful frame.
        let initial = buffers.initial_current();
        let recurrent = initial.is_some() || B::TRACK_PUBLICATION;
        let modes = buffers.capture_modes();
        let mut graphs = Vec::with_capacity(modes.len());
        for &mode in modes {
            graphs.push([
                capture_output(mode, 0, recurrent.then_some(&outputs[1]))?,
                capture_output(mode, 1, recurrent.then_some(&outputs[0]))?,
            ]);
        }
        let initial_graphs = if recurrent {
            Some([
                capture_output(modes[0], 0, initial)?,
                capture_output(modes[0], 1, initial)?,
            ])
        } else {
            None
        };
        drop(lifecycle);
        let graph = Self {
            prepared: GraphResources::new(
                stream.clone(),
                Prepared {
                    graphs,
                    initial_graphs,
                    function,
                    grid,
                    companion,
                    stream,
                    buffers,
                    outputs,
                    status,
                    host_status,
                    staging,
                },
            ),
            published: None,
            use_initial_current: true,
            faulted: false,
        };
        for executable in graph
            .prepared
            .graphs
            .iter()
            .flatten()
            .chain(graph.prepared.initial_graphs.iter().flatten())
        {
            executable.upload()?;
        }
        graph.prepared.stream.synchronize()?;
        Ok(graph)
    }

    pub(crate) fn extent(&self) -> usize {
        self.prepared.outputs[0].len()
    }

    pub(crate) fn ensure_healthy(&self) -> Result<(), Error> {
        if self.faulted {
            Err(Error::Faulted)
        } else {
            Ok(())
        }
    }

    fn upload_operand<T: cuda_core::bytemuck::Pod>(
        &mut self,
        operand: impl FnOnce(&B) -> &DeviceBuffer<T>,
        values: &[T],
        extent_error: Error,
    ) -> Result<(), Error> {
        self.ensure_healthy()?;
        let prepared = &mut *self.prepared;
        let buffer = operand(&prepared.buffers);
        let bytes: &[u8] = cuda_core::bytemuck::cast_slice(values);
        let staging: &mut [u8] = cuda_core::bytemuck::cast_slice_mut(&mut prepared.staging);
        if values.len() != buffer.len() || bytes.len() > staging.len() {
            return Err(extent_error);
        }
        staging[..bytes.len()].copy_from_slice(bytes);
        // SAFETY: The typed device allocation fits exactly these bytes.
        // finish synchronizes the stream before staging can be reused.
        let transfer = unsafe {
            memcpy_htod_async(
                buffer.cu_deviceptr(),
                staging.as_ptr(),
                bytes.len(),
                &prepared.stream,
            )
        };
        self.finish(transfer)
    }

    // Always attempt synchronization, including after a submission error. A
    // driver failure prevents further use of the graph or its pinned staging.
    fn finish(&mut self, submission: Result<(), DriverError>) -> Result<(), Error> {
        let completion = self.prepared.stream.synchronize();
        self.faulted = submission.is_err() || completion.is_err();
        completion?;
        Ok(submission?)
    }

    pub(crate) fn process(
        &mut self,
        decode_failure: impl FnOnce(u32) -> Option<Error>,
    ) -> Result<AlgorithmProcessResult, Error>
    where
        B: Bindings,
    {
        self.process_rank(|rank| u32::try_from(rank).ok().and_then(decode_failure))
    }

    fn process_rank(
        &mut self,
        decode_failure: impl FnOnce(u64) -> Option<Error>,
    ) -> Result<AlgorithmProcessResult, Error>
    where
        B: Bindings,
    {
        self.process_frame(AlgorithmProcessResult::complete(), decode_failure)
    }

    fn process_frame(
        &mut self,
        result: AlgorithmProcessResult,
        decode_failure: impl FnOnce(u64) -> Option<Error>,
    ) -> Result<AlgorithmProcessResult, Error>
    where
        B: Bindings,
    {
        self.process_mode(0, result, decode_failure)
    }

    fn process_mode(
        &mut self,
        mode: usize,
        result: AlgorithmProcessResult,
        decode_failure: impl FnOnce(u64) -> Option<Error>,
    ) -> Result<AlgorithmProcessResult, Error>
    where
        B: Bindings,
    {
        self.process_frame_with(mode, |_| result, decode_failure)
    }

    fn process_frame_with(
        &mut self,
        mode: usize,
        publication: impl FnOnce(u64) -> AlgorithmProcessResult,
        decode_failure: impl FnOnce(u64) -> Option<Error>,
    ) -> Result<AlgorithmProcessResult, Error>
    where
        B: Bindings,
    {
        self.ensure_healthy()?;
        let candidate = 1 - self.published.unwrap_or(UNPUBLISHED_HISTORY);
        let prepared = &*self.prepared;
        let graphs = if self.use_initial_current
            && let Some(initial) = &prepared.initial_graphs
        {
            debug_assert_eq!(mode, 0);
            initial
        } else {
            &prepared.graphs[mode]
        };
        // SAFETY: Prepared retains the buffers captured for this candidate and its status.
        let launch = unsafe { graphs[candidate].launch() };
        self.finish(launch)?;
        let status = &self.prepared.host_status[..];
        let success = if B::STATUS_WORDS == 1 {
            self.prepared.buffers.successful_status(status[0])
        } else {
            status.iter().all(|&word| word == u32::MAX)
        };
        let rank = u64::from(status[0]) | (u64::from(*status.get(1).unwrap_or(&0)) << 32);
        if !success {
            if let Some(error) = decode_failure(rank) {
                return Err(error);
            }
            self.faulted = true;
            return Err(Error::Invalid("unexpected CUDA vector status"));
        }
        let result = publication(rank);
        if result.is_complete() {
            self.published = Some(candidate);
        }
        self.use_initial_current = false;
        Ok(result)
    }
    pub(crate) fn reset_current(&mut self) {
        self.use_initial_current = true;
    }

    fn published_slot(&self) -> Result<usize, Error> {
        self.ensure_healthy()?;
        self.published
            .ok_or(Error::Invalid("no vector has been published"))
    }

    pub(crate) fn output_device_address(&self) -> Result<u64, Error> {
        Ok(self.prepared.outputs[self.published_slot()?].cu_deviceptr())
    }

    /// Copy the last published vector to the host on request.
    pub(crate) fn download_output(
        &mut self,
        output: &mut [f32],
        extent_error: Error,
    ) -> Result<(), Error> {
        self.download(
            self.output_device_address()?,
            self.extent(),
            output,
            extent_error,
        )
    }

    fn download_port<T: cuda_core::bytemuck::Pod>(
        &mut self,
        port: impl FnOnce(&B, usize) -> &DeviceBuffer<T>,
        output: &mut [T],
        extent_error: Error,
    ) -> Result<(), Error> {
        let slot = self.published_slot()?;
        let buffer = port(&self.prepared.buffers, slot);
        self.download(buffer.cu_deviceptr(), buffer.len(), output, extent_error)
    }

    fn download<T: cuda_core::bytemuck::Pod>(
        &mut self,
        address: u64,
        elements: usize,
        output: &mut [T],
        extent_error: Error,
    ) -> Result<(), Error> {
        let prepared = &mut *self.prepared;
        let bytes = size_of_val(output);
        let staging: &mut [u8] = cuda_core::bytemuck::cast_slice_mut(&mut prepared.staging);
        if output.len() != elements || bytes > staging.len() {
            return Err(extent_error);
        }
        // SAFETY: The selected published port contains exactly these elements.
        // The graph retains both allocations through finish.
        let transfer =
            unsafe { memcpy_dtoh_async(staging.as_mut_ptr(), address, bytes, &prepared.stream) };
        self.finish(transfer)?;
        let staging: &[u8] = cuda_core::bytemuck::cast_slice(&self.prepared.staging);
        cuda_core::bytemuck::cast_slice_mut(output).copy_from_slice(&staging[..bytes]);
        Ok(())
    }
}

// Only the single-mode, one-status-word bindings below are admitted. They have
// no host decisions or extra stream work between the companion and main launch.
impl<B: Bindings> ResidentVector<B> {
    fn group_step(
        &self,
        phase: crate::group::Phase,
        input: &DeviceBuffer<f32>,
    ) -> Result<crate::group::Step<'_>, Error> {
        self.ensure_healthy()?;
        let p = &*self.prepared;
        let b = &p.buffers;
        if B::STATUS_WORDS != 1
            || !B::CHECK_STATUS
            || (b.capture_modes() != [None] && b.projection_pair().is_none())
        {
            return Err(Error::Invalid("unsupported vector replay mode"));
        }
        let slot = phase.slot;
        let output = &p.outputs[slot];
        let previous = b.initial_current().map(|initial| {
            if phase.initial {
                initial
            } else {
                &p.outputs[1 - slot]
            }
        });
        let mut step = crate::group::Step::new(&p.stream, slice(input), slice(output));
        step.status = Some(slice(&p.status));
        if let Some(companion) = &p.companion {
            let Companion::Before(function) = companion else {
                return Err(Error::Invalid("unsupported vector postpass"));
            };
            step.kernels.push((
                function,
                Grid::standard(b.companion_blocks()),
                b.companion_arguments(slot, previous, output, &p.status),
            ));
        }
        step.kernels.push((
            &p.function,
            p.grid,
            b.arguments(slot, previous, output, &p.status),
        ));
        Ok(step)
    }

    pub(crate) fn group_publication_slot(&mut self) -> Option<&mut usize> {
        self.published.as_mut()
    }

    pub(crate) fn accept_group_slot(&mut self, slot: usize) {
        self.published = Some(slot);
        self.use_initial_current = false;
    }
}

impl ResidentVector<VectorBuffers> {
    pub(crate) fn command_step(
        &self,
        phase: crate::group::Phase,
    ) -> Result<crate::group::Step<'_>, Error> {
        let buffers = &self.prepared.buffers;
        let mut step = self.group_step(phase, &buffers.operands[0])?;
        if let Some(command) = &buffers.command {
            step.outputs.push(slice(&command.feedback[phase.slot]));
        }
        Ok(step)
    }

    pub(crate) fn vector_step(
        &self,
        phase: crate::group::Phase,
        right: bool,
    ) -> Result<crate::group::Step<'_>, Error> {
        let buffers = &self.prepared.buffers;
        let mut step = self.group_step(phase, &buffers.operands[0])?;
        if right {
            step.second_input = Some(slice(&buffers.operands[1]));
        }
        Ok(step)
    }
}
