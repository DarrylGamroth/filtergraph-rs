//! Captured single-kernel replay with failure-atomic vector publication.
#[forbid(unsafe_code)]
pub(crate) mod curvature;
#[forbid(unsafe_code)]
pub(crate) mod ml_llowfs;
#[forbid(unsafe_code)]
pub(crate) mod reconstruction;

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

// Every implementation pairs its argument order with one of the embedded kernel entries.
// Slice packets precede the 32-bit scalar arguments. FP32 scalars retain their exact bits.
struct Arguments {
    slices: Vec<[u64; 2]>,
    scalars: Vec<u32>,
}

impl Arguments {
    fn launch(&self, kernel: &Function, blocks: u32, stream: &Stream) -> Result<(), Error> {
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
                (blocks, 1, 1),
                (THREADS, 1, 1),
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

trait Bindings {
    fn warmup(&self, _output: &DeviceBuffer<f32>) -> Result<(), Error> {
        Ok(())
    }

    fn enqueue_before(
        &self,
        _stream: &Stream,
        _output: &DeviceBuffer<f32>,
        _status: &DeviceBuffer<u32>,
    ) -> Result<(), Error> {
        Ok(())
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
    graphs: [Graph; 2],
    initial_graphs: Option<[Graph; 2]>,
    _function: Function,
    stream: Arc<Stream>,
    buffers: B,
    outputs: [DeviceBuffer<f32>; 2],
    _status: DeviceBuffer<u32>,
    host_status: PinnedHostBuffer<u32>,
    staging: PinnedHostBuffer<f32>,
}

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
        Self::prepare(device, extent, extent, kernel, |stream| {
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
        self.download(self.feedback_device_address()?, output, extent_error)
    }
}

impl<B> ResidentVector<B> {
    fn prepare(
        device: usize,
        input_len: usize,
        output_len: usize,
        kernel: &str,
        prepare_buffers: impl FnOnce(&Arc<Stream>) -> Result<B, Error>,
    ) -> Result<Self, Error>
    where
        B: Bindings,
    {
        Self::prepare_with_module(device, input_len, output_len, kernel, |stream, _| {
            prepare_buffers(stream)
        })
    }

    fn prepare_with_module(
        device: usize,
        input_len: usize,
        output_len: usize,
        kernel: &str,
        prepare_buffers: impl FnOnce(&Arc<Stream>, &Arc<Module>) -> Result<B, Error>,
    ) -> Result<Self, Error>
    where
        B: Bindings,
    {
        let lanes = input_len.max(output_len);
        byte_extent::<f32>(lanes)?;
        let lifecycle = lock_lifecycle();
        let stream = kernel_stream(device)?;
        let module = load_kernels(&stream)?;
        let function = module.load_function(kernel)?;
        let buffers = prepare_buffers(&stream, &module)?;
        let outputs = [
            DeviceBuffer::zeroed(&stream, output_len)?,
            DeviceBuffer::zeroed(&stream, output_len)?,
        ];
        let status = DeviceBuffer::<u32>::zeroed(&stream, 1)?;
        let mut host_status = pinned::<u32>(stream.context(), 1)?;
        let staging = pinned::<f32>(stream.context(), lanes)?;
        let warmup = buffers.warmup(&outputs[0]);
        if let Err(error) = stream.synchronize() {
            // The warmup may still reference the operation's device allocations.
            std::mem::forget((buffers, outputs));
            return Err(error.into());
        }
        warmup?;

        let blocks = (lanes as u32).div_ceil(THREADS);
        let mut capture_output = |slot: usize, previous: Option<&DeviceBuffer<f32>>| {
            let args = buffers.arguments(slot, previous, &outputs[slot], &status);
            capture(&stream, || {
                // SAFETY: status owns one writable u32 on this stream.
                unsafe {
                    memset_d8_async(status.cu_deviceptr(), 0xff, size_of::<u32>(), &stream)?;
                }
                buffers.enqueue_before(&stream, &outputs[slot], &status)?;
                args.launch(&function, blocks, &stream)?;
                // SAFETY: Each status buffer holds one u32 and outlives replay.
                unsafe {
                    memcpy_dtoh_async(host_status.as_mut_ptr(), status.cu_deviceptr(), 1, &stream)?;
                }
                Ok(())
            })
        };
        // Each candidate reads the last publication in the opposite slot. A reset
        // instead selects the immutable initial state until the next successful frame.
        let initial = buffers.initial_current();
        let graphs = [
            capture_output(0, initial.map(|_| &outputs[1]))?,
            capture_output(1, initial.map(|_| &outputs[0]))?,
        ];
        let initial_graphs = if let Some(initial) = initial {
            Some([
                capture_output(0, Some(initial))?,
                capture_output(1, Some(initial))?,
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
                    _function: function,
                    stream,
                    buffers,
                    outputs,
                    _status: status,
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

    fn upload_operand(
        &mut self,
        operand: impl FnOnce(&B) -> &DeviceBuffer<f32>,
        values: &[f32],
        extent_error: Error,
    ) -> Result<(), Error> {
        self.ensure_healthy()?;
        let prepared = &mut *self.prepared;
        let buffer = operand(&prepared.buffers);
        if values.len() != buffer.len() {
            return Err(extent_error);
        }
        let address = buffer.cu_deviceptr();
        prepared.staging[..values.len()].copy_from_slice(values);
        // The full-sized destination is an input or adopted parameter of this graph.
        // Wait for a submitted DMA before making staging available for another call.
        let transfer = unsafe {
            memcpy_htod_async(
                address,
                prepared.staging.as_ptr(),
                values.len(),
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
    ) -> Result<AlgorithmProcessResult, Error> {
        self.ensure_healthy()?;
        let candidate = self.published.map_or(0, |slot| 1 - slot);
        let prepared = &*self.prepared;
        let graphs = if self.use_initial_current {
            prepared.initial_graphs.as_ref().unwrap_or(&prepared.graphs)
        } else {
            &prepared.graphs
        };
        // SAFETY: Prepared retains the buffers captured for this candidate and its status.
        let launch = unsafe { graphs[candidate].launch() };
        self.finish(launch)?;
        let status = self.prepared.host_status[0];
        if status != u32::MAX {
            if let Some(error) = decode_failure(status) {
                return Err(error);
            }
            self.faulted = true;
            return Err(Error::Invalid("unexpected CUDA vector status"));
        }
        self.published = Some(candidate);
        self.use_initial_current = false;
        Ok(AlgorithmProcessResult::complete())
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
        self.download(self.output_device_address()?, output, extent_error)
    }

    fn download(
        &mut self,
        address: u64,
        output: &mut [f32],
        extent_error: Error,
    ) -> Result<(), Error> {
        let prepared = &mut *self.prepared;
        if output.len() != prepared.outputs[0].len() {
            return Err(extent_error);
        }
        // Staging covers the full published output. It remains owned
        // through DMA completion and the caller sees only a completed download.
        let transfer = unsafe {
            memcpy_dtoh_async(
                prepared.staging.as_mut_ptr(),
                address,
                output.len(),
                &prepared.stream,
            )
        };
        self.finish(transfer)?;
        output.copy_from_slice(&self.prepared.staging[..output.len()]);
        Ok(())
    }
}
