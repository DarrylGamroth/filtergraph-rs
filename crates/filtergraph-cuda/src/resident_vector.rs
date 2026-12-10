//! Captured single-kernel replay with failure-atomic vector publication.
use std::sync::Arc;

use cuda_core::{DriverError, launch_kernel_on_stream};
use filtergraph_algorithms::{AlgorithmProcessResult, PdmCommandPlan};

use crate::{
    Error,
    driver::{
        DeviceBuffer, Function, Graph, PinnedHostBuffer, Stream, capture, kernel_arg, kernel_slice,
        kernel_stream, load_kernels, memcpy_dtoh_async, memcpy_htod_async, memset_d8_async,
        parameter_buffer, pinned,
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

struct Prepared {
    // Destroy graph executables before buffers referenced by their nodes.
    graphs: [Graph; 2],
    initial_graphs: Option<[Graph; 2]>,
    _function: Function,
    stream: Arc<Stream>,
    operands: Vec<DeviceBuffer<f32>>,
    outputs: [DeviceBuffer<f32>; 2],
    command: Option<CommandBuffers>,
    _status: DeviceBuffer<u32>,
    host_status: PinnedHostBuffer<u32>,
    staging: PinnedHostBuffer<f32>,
}

pub(crate) struct ResidentVector {
    prepared: GraphResources<Prepared>,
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
        byte_extent::<f32>(extent)?;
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
        let lifecycle = lock_lifecycle();
        let stream = kernel_stream(device)?;
        let function = load_kernels(&stream)?.load_function(kernel)?;
        let mut operands = vec![DeviceBuffer::<f32>::zeroed(&stream, extent)?];
        if scales.is_some() {
            operands.push(DeviceBuffer::zeroed(&stream, extent)?);
        }
        for parameter in parameters {
            operands.push(parameter_buffer(&stream, parameter)?);
        }
        let outputs = [
            DeviceBuffer::zeroed(&stream, extent)?,
            DeviceBuffer::zeroed(&stream, extent)?,
        ];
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
                        limits: parameter_buffer(&stream, limits)?,
                        initial: parameter_buffer(&stream, initial)?,
                    })
                })
                .transpose()?;
            Some(CommandBuffers {
                feedback: [
                    DeviceBuffer::zeroed(&stream, extent)?,
                    DeviceBuffer::zeroed(&stream, extent)?,
                ],
                slew,
            })
        } else {
            None
        };
        let status = DeviceBuffer::<u32>::zeroed(&stream, 1)?;
        let mut host_status = pinned::<u32>(stream.context(), 1)?;
        let staging = pinned::<f32>(stream.context(), extent)?;
        stream.synchronize()?;

        let blocks = (extent as u32).div_ceil(THREADS);
        let mut capture_output = |slot: usize, previous: u64| {
            let len = extent as u64;
            let mut slices: Vec<_> = operands
                .iter()
                .map(|buffer| kernel_slice::<f32>(buffer.cu_deviceptr(), buffer.len() as u64))
                .collect();
            if let Some(command) = &command {
                if let Some(slew) = &command.slew {
                    slices.extend([
                        kernel_slice::<f32>(slew.limits.cu_deviceptr(), slew.limits.len() as u64),
                        kernel_slice::<f32>(previous, len),
                    ]);
                } else {
                    // Rust requires a non-null aligned pointer even for an empty slice.
                    let empty = kernel_slice::<f32>(0, 0);
                    slices.extend([empty, empty]);
                }
            }
            slices.push(kernel_slice::<f32>(outputs[slot].cu_deviceptr(), len));
            if let Some(command) = &command {
                slices.push(kernel_slice::<f32>(
                    command.feedback[slot].cu_deviceptr(),
                    len,
                ));
            }
            slices.push(kernel_slice::<u32>(status.cu_deviceptr(), 1));
            capture(&stream, || {
                let mut args: Vec<_> = slices.iter().flatten().map(kernel_arg).collect();
                if let Some((a, b)) = &scales {
                    args.extend([kernel_arg(a), kernel_arg(b)]);
                }
                // SAFETY: The selected entry and slice order match the embedded PTX.
                // Launch one 256-thread block per chunk, satisfying its 1D contract.
                // The candidate and atomic status are disjoint from every input.
                // Capture copies the arguments, and Prepared retains every buffer
                // (including pinned status) until all graph work completes.
                unsafe {
                    memset_d8_async(status.cu_deviceptr(), 0xff, size_of::<u32>(), &stream)?;
                    launch_kernel_on_stream(
                        &function,
                        (blocks, 1, 1),
                        (THREADS, 1, 1),
                        0,
                        &stream,
                        &mut args,
                    )?;
                    memcpy_dtoh_async(host_status.as_mut_ptr(), status.cu_deviceptr(), 1, &stream)?;
                }
                Ok(())
            })
        };
        // Each candidate reads the last publication in the opposite slot. A reset
        // instead selects the immutable initial state until the next successful frame.
        let slew = command.as_ref().and_then(|c| c.slew.as_ref());
        let graphs = [
            capture_output(0, slew.map_or(0, |_| outputs[1].cu_deviceptr()))?,
            capture_output(1, slew.map_or(0, |_| outputs[0].cu_deviceptr()))?,
        ];
        let initial_graphs = if let Some(slew) = slew {
            let initial = slew.initial.cu_deviceptr();
            Some([capture_output(0, initial)?, capture_output(1, initial)?])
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
                    operands,
                    outputs,
                    command,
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
        self.prepared.staging.len()
    }

    pub(crate) fn address(&self, index: usize) -> u64 {
        self.prepared.operands[index].cu_deviceptr()
    }

    pub(crate) fn ensure_healthy(&self) -> Result<(), Error> {
        if self.faulted {
            Err(Error::Faulted)
        } else {
            Ok(())
        }
    }

    pub(crate) fn upload(
        &mut self,
        index: usize,
        values: &[f32],
        extent_error: Error,
    ) -> Result<(), Error> {
        self.ensure_healthy()?;
        let address = self.address(index);
        let prepared = &mut *self.prepared;
        if values.len() != prepared.staging.len() {
            return Err(extent_error);
        }
        prepared.staging.copy_from_slice(values);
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

    pub(crate) fn feedback_device_address(&self) -> Result<u64, Error> {
        let slot = self.published_slot()?;
        let command = self
            .prepared
            .command
            .as_ref()
            .ok_or(Error::Invalid("vector has no constraint feedback"))?;
        Ok(command.feedback[slot].cu_deviceptr())
    }

    /// Copy the last published vector to the host on request.
    pub(crate) fn download_output(
        &mut self,
        output: &mut [f32],
        extent_error: Error,
    ) -> Result<(), Error> {
        self.download(self.output_device_address()?, output, extent_error)
    }

    pub(crate) fn download_feedback(
        &mut self,
        output: &mut [f32],
        extent_error: Error,
    ) -> Result<(), Error> {
        self.download(self.feedback_device_address()?, output, extent_error)
    }

    fn download(
        &mut self,
        address: u64,
        output: &mut [f32],
        extent_error: Error,
    ) -> Result<(), Error> {
        let prepared = &mut *self.prepared;
        if output.len() != prepared.staging.len() {
            return Err(extent_error);
        }
        // Output and staging cover the same full vector. Staging remains owned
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
        output.copy_from_slice(&self.prepared.staging);
        Ok(())
    }
}
