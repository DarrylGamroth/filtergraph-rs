//! Device-resident, failure-atomic FP32 vector operations.
use std::{mem::ManuallyDrop, sync::Arc};

use cuda_core::{DriverError, launch_kernel_on_stream};
use filtergraph_algorithms::{
    AlgorithmProcessResult, VectorLinearCombinationError, VectorLinearCombinationPlan,
    VectorOffsetPlan,
};

use crate::{
    Error,
    driver::{
        DeviceBuffer, Function, Graph, PinnedHostBuffer, Stream, capture, kernel_arg,
        kernel_stream, load_kernels, memcpy_dtoh_async, memcpy_htod_async, memset_d8_async,
        parameter_buffer, pinned,
    },
    gpu::lock_lifecycle,
    graph::{
        byte_extent,
        operations::{THREADS, grid},
    },
};

struct Offset {
    device: DeviceBuffer<f32>,
    adopted: VectorOffsetPlan,
    // Keep the previous publication through any number of unconsumed replacements.
    // Owning and dropping snapshots during adoption keeps replay allocation-free.
    previous: Option<VectorOffsetPlan>,
    adopted_is_published: bool,
}

struct Prepared {
    // Both graphs must be destroyed before the buffers referenced by their nodes.
    graphs: [Graph; 2],
    _function: Function,
    stream: Arc<Stream>,
    left: DeviceBuffer<f32>,
    right: Option<DeviceBuffer<f32>>,
    offset: Option<Offset>,
    outputs: [DeviceBuffer<f32>; 2],
    _status: DeviceBuffer<u32>,
    host_status: PinnedHostBuffer<u32>,
    staging: PinnedHostBuffer<f32>,
}

enum Operation<'a> {
    Combination(&'a VectorLinearCombinationPlan),
    Offset(&'a VectorOffsetPlan),
    CombinationWithOffset(&'a VectorLinearCombinationPlan, &'a VectorOffsetPlan),
}

/// Prepared vector arithmetic with GPU-resident operands and published output.
///
/// Upload inputs when they change. Each synchronous replay reads back a four-byte
/// status. Successful replays publish a device buffer by switching slots. A rejection
/// leaves the previous output and current-offset publication available to the caller.
/// The caller associates input and output vectors with their scientific schema and
/// metadata. External producers and consumers must use the selected device's primary
/// CUDA context. Coordinate device-wide synchronization with capture. After a driver
/// failure, establish device quiescence before reusing any previously obtained address.
pub struct CudaVectorGraph {
    prepared: ManuallyDrop<Prepared>,
    published: Option<usize>,
    faulted: bool,
}

impl CudaVectorGraph {
    /// Evaluate `fma(left_scale, left, right_scale * right)` in FP32.
    pub fn linear_combination(
        device: usize,
        plan: &VectorLinearCombinationPlan,
    ) -> Result<Self, Error> {
        Self::new(device, Operation::Combination(plan))
    }

    /// Add the plan's adopted offset to the requested vector (the left input).
    pub fn offset(device: usize, plan: &VectorOffsetPlan) -> Result<Self, Error> {
        Self::new(device, Operation::Offset(plan))
    }

    /// Apply both declarations in one kernel. The intermediate combination is rounded
    /// and checked at the same FP32 boundary as a separate combination declaration.
    pub fn linear_combination_with_offset(
        device: usize,
        combination: &VectorLinearCombinationPlan,
        offset: &VectorOffsetPlan,
    ) -> Result<Self, Error> {
        if combination.extent() != offset.offset().len() {
            return Err(VectorLinearCombinationError::DimensionMismatch.into());
        }
        Self::new(
            device,
            Operation::CombinationWithOffset(combination, offset),
        )
    }

    fn new(device: usize, operation: Operation<'_>) -> Result<Self, Error> {
        let (kernel, extent, scales, offset) = match operation {
            Operation::Combination(plan) => (
                "vector_linear_combination_f32",
                plan.extent(),
                Some(plan.scales()),
                None,
            ),
            Operation::Offset(plan) => ("vector_offset_f32", plan.offset().len(), None, Some(plan)),
            Operation::CombinationWithOffset(plan, offset) => (
                "vector_linear_combination_offset_f32",
                plan.extent(),
                Some(plan.scales()),
                Some(offset),
            ),
        };
        byte_extent::<f32>(extent)?;
        let lifecycle = lock_lifecycle();
        let stream = kernel_stream(device)?;
        let function = load_kernels(&stream)?.load_function(kernel)?;
        let left = DeviceBuffer::<f32>::zeroed(&stream, extent)?;
        let right = scales
            .map(|_| DeviceBuffer::<f32>::zeroed(&stream, extent))
            .transpose()?;
        let offset = offset
            .map(|plan| -> Result<_, Error> {
                Ok(Offset {
                    device: parameter_buffer(&stream, plan.offset())?,
                    adopted: plan.clone(),
                    previous: None,
                    adopted_is_published: false,
                })
            })
            .transpose()?;
        let outputs = [
            DeviceBuffer::zeroed(&stream, extent)?,
            DeviceBuffer::zeroed(&stream, extent)?,
        ];
        let status = DeviceBuffer::<u32>::zeroed(&stream, 1)?;
        let mut host_status = pinned::<u32>(stream.context(), 1)?;
        let staging = pinned::<f32>(stream.context(), extent)?;
        stream.synchronize()?;

        let len = extent as u32;
        let mut capture_output = |output: &DeviceBuffer<f32>| {
            capture(&stream, || {
                // All pointer slots have CUDA device-address width. The selected
                // kernel takes left, optional right, optional offset, output, status,
                // extent, then the two scales for a combination.
                let addresses = [
                    Some(left.cu_deviceptr()),
                    right.as_ref().map(DeviceBuffer::cu_deviceptr),
                    offset.as_ref().map(|p| p.device.cu_deviceptr()),
                    Some(output.cu_deviceptr()),
                    Some(status.cu_deviceptr()),
                ];
                let mut args = Vec::with_capacity(8);
                args.extend(addresses.iter().flatten().map(kernel_arg));
                args.push(kernel_arg(&len));
                if let Some((a, b)) = &scales {
                    args.extend([kernel_arg(a), kernel_arg(b)]);
                }
                // Capture copies the launch arguments. Both graphs retain the same
                // stream and status storage; each selects a different output slot.
                unsafe {
                    memset_d8_async(status.cu_deviceptr(), 0xff, size_of::<u32>(), &stream)?;
                    launch_kernel_on_stream(
                        &function,
                        grid(u64::from(len)),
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
        let graphs = [capture_output(&outputs[0])?, capture_output(&outputs[1])?];
        drop(lifecycle);
        let graph = Self {
            prepared: ManuallyDrop::new(Prepared {
                graphs,
                _function: function,
                stream,
                left,
                right,
                offset,
                outputs,
                _status: status,
                host_status,
                staging,
            }),
            published: None,
            faulted: false,
        };
        for executable in &graph.prepared.graphs {
            executable.upload()?;
        }
        graph.prepared.stream.synchronize()?;
        Ok(graph)
    }

    /// Fixed CUDA address of the left (or requested) input, for an external GPU producer.
    /// The graph owns the allocation of FP32 values covering the prepared plan's
    /// extent in the selected primary context.
    /// Finish external writes before replaying, uploading to, or dropping this graph.
    pub fn left_device_address(&self) -> u64 {
        self.prepared.left.cu_deviceptr()
    }

    /// Fixed CUDA address of the right FP32 input, when present. It has the same
    /// extent, device and synchronization requirements as the left input.
    pub fn right_device_address(&self) -> Option<u64> {
        self.prepared.right.as_ref().map(DeviceBuffer::cu_deviceptr)
    }

    /// Upload the left operand or, for offset alone, the requested vector.
    pub fn upload_left(&mut self, values: &[f32]) -> Result<(), Error> {
        self.upload(self.prepared.left.cu_deviceptr(), values)
    }

    /// Upload the right operand of a linear combination.
    pub fn upload_right(&mut self, values: &[f32]) -> Result<(), Error> {
        let right = self
            .prepared
            .right
            .as_ref()
            .ok_or(Error::Invalid("offset has no right input"))?;
        self.upload(right.cu_deviceptr(), values)
    }

    fn upload(&mut self, address: u64, values: &[f32]) -> Result<(), Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        let prepared = &mut *self.prepared;
        if values.len() != prepared.staging.len() {
            return Err(VectorLinearCombinationError::DimensionMismatch.into());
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

    /// Replace the offset used by subsequent replays. The published current offset
    /// changes only after a frame using this replacement succeeds.
    pub fn replace_offset(&mut self, values: &[f32]) -> Result<(), Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        let offset = self
            .prepared
            .offset
            .as_ref()
            .ok_or(Error::Invalid("combination has no offset"))?;
        let next = offset.adopted.with_offset(values)?;
        self.upload(offset.device.cu_deviceptr(), next.offset())?;
        let offset = self
            .prepared
            .offset
            .as_mut()
            .expect("offset checked before upload");
        let old = std::mem::replace(&mut offset.adopted, next);
        if offset.adopted_is_published {
            offset.previous = Some(old);
            offset.adopted_is_published = false;
        }
        Ok(())
    }

    /// Run one frame with the current operands. Each success publishes both
    /// the output and (when applicable) the offset used for this frame.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        let candidate = self.published.map_or(0, |slot| 1 - slot);
        let launch = self.prepared.graphs[candidate].launch();
        self.finish(launch)?;
        match self.prepared.host_status[0] {
            1 => return Err(VectorLinearCombinationError::NonFiniteInput.into()),
            2 => return Err(VectorLinearCombinationError::NonFiniteOutput.into()),
            u32::MAX => {}
            _ => {
                self.faulted = true;
                return Err(Error::Invalid("unexpected CUDA vector status"));
            }
        }
        self.published = Some(candidate);
        if let Some(offset) = &mut self.prepared.offset {
            offset.adopted_is_published = true;
        }
        Ok(AlgorithmProcessResult::complete())
    }

    /// Return the CUDA device address of the last successfully published vector.
    /// External consumers must treat it as read-only, use the selected primary context,
    /// and finish consuming it before the next replay or destruction of this graph.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        let slot = self
            .published
            .ok_or(Error::Invalid("no vector has been published"))?;
        Ok(self.prepared.outputs[slot].cu_deviceptr())
    }

    /// Copy the last published vector to the host on request.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        let address = self.output_device_address()?;
        let prepared = &mut *self.prepared;
        if output.len() != prepared.staging.len() {
            return Err(VectorLinearCombinationError::DimensionMismatch.into());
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

    /// Copy the exact offset associated with the last successful frame. The
    /// immutable host snapshot makes a device-to-host transfer unnecessary.
    pub fn download_current_offset(&self, output: &mut [f32]) -> Result<(), Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        let offset = self
            .prepared
            .offset
            .as_ref()
            .ok_or(Error::Invalid("combination has no offset"))?;
        let published = if offset.adopted_is_published {
            Some(&offset.adopted)
        } else {
            offset.previous.as_ref()
        }
        .ok_or(Error::Invalid("no vector has been published"))?;
        if output.len() != published.offset().len() {
            return Err(VectorLinearCombinationError::DimensionMismatch.into());
        }
        output.copy_from_slice(published.offset());
        Ok(())
    }

    /// Reset disposable computation state. Operands, adopted offset and the last
    /// publication are retained. Each kernel overwrites its entire candidate.
    pub fn reset(&mut self) {}
}

impl Drop for CudaVectorGraph {
    fn drop(&mut self) {
        let _lifecycle = lock_lifecycle();
        if self.prepared.stream.synchronize().is_ok() {
            // Keep resources live if the device cannot confirm that DMA is idle.
            unsafe { ManuallyDrop::drop(&mut self.prepared) };
        }
    }
}
