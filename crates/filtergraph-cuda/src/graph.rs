//! Fixed-address CUDA graphs assembled from complete-frame FilterGraph operations.

mod block_calibration;
mod detector;
pub(crate) mod operations;

pub use block_calibration::CudaBlockCalibration;
pub(crate) use block_calibration::{CalibrationPlane, readout_window};

use crate::{
    Error,
    driver::{
        DeviceBuffer, Graph as NativeGraph, Module, PinnedHostBuffer, Stream, capture,
        kernel_stream, load_kernels, memcpy_dtoh_async, memcpy_htod_async, pinned,
    },
    gpu::{GraphResources, lock_lifecycle},
};
use cuda_core::bytemuck::{CheckedBitPattern, NoUninit, checked};
use operations::Operation;
use std::sync::Arc;

/// A typed input or result of one detector graph. Its allocation belongs to the graph.
#[derive(Clone, Debug)]
pub struct CudaPort<T> {
    owner: Arc<()>,
    address: u64,
    len: usize,
    producer: Option<usize>,
    // Set by the typed constructor. Validate device-written bytes before exposing a bool.
    staging_elements: fn(&mut [u8]) -> Result<&mut [T], Error>,
}

impl<T> CudaPort<T> {
    /// Number of elements in this port.
    pub fn extent(&self) -> usize {
        self.len
    }

    fn check_owner(&self, owner: &Arc<()>) -> Result<(), Error> {
        if !Arc::ptr_eq(&self.owner, owner) {
            return Err(Error::Invalid(
                "port belongs to another CUDA detector graph",
            ));
        }
        Ok(())
    }
}

pub(crate) fn byte_extent<T>(len: usize) -> Result<usize, Error> {
    let bytes = len.checked_mul(size_of::<T>());
    bytes
        .filter(|&n| n > 0 && n <= u32::MAX as usize && n <= isize::MAX as usize)
        .ok_or(Error::Invalid(
            "detector port must have a positive byte extent fitting UInt32",
        ))
}

/// Connect complete-frame operations in producer order. Ports can feed multiple consumers.
pub struct CudaGraphBuilder {
    owner: Arc<()>,
    stream: Arc<Stream>,
    module: Arc<Module>,
    buffers: Vec<DeviceBuffer<u8>>,
    operations: Vec<Operation>,
}

impl CudaGraphBuilder {
    /// Create an empty graph on the specified CUDA device.
    pub fn new(device: usize) -> Result<Self, Error> {
        let stream = kernel_stream(device)?;
        let module = load_kernels(&stream)?;
        Ok(Self {
            owner: Arc::new(()),
            stream,
            module,
            buffers: Vec::new(),
            operations: Vec::new(),
        })
    }

    fn allocate<T: CheckedBitPattern + NoUninit>(
        &self,
        len: usize,
        producer: Option<usize>,
    ) -> Result<(CudaPort<T>, DeviceBuffer<u8>), Error> {
        // Device allocations are suitably aligned for each supported element type.
        let buffer = DeviceBuffer::zeroed(&self.stream, byte_extent::<T>(len)?)?;
        let address = buffer.cu_deviceptr();
        let port = CudaPort {
            owner: self.owner.clone(),
            address,
            len,
            producer,
            staging_elements: |bytes| {
                checked::try_cast_slice_mut(bytes)
                    .map_err(|_| Error::Invalid("invalid CUDA detector port representation"))
            },
        };
        Ok((port, buffer))
    }

    fn input<T: CheckedBitPattern + NoUninit>(&mut self, len: usize) -> Result<CudaPort<T>, Error> {
        let (port, buffer) = self.allocate(len, None)?;
        self.buffers.push(buffer);
        Ok(port)
    }

    /// Allocate a zero-initialized UInt16 input in Rust's physical detector order.
    pub fn input_u16(&mut self, len: usize) -> Result<CudaPort<u16>, Error> {
        self.input(len)
    }

    /// Allocate a zero-initialized FP32 input.
    pub fn input_f32(&mut self, len: usize) -> Result<CudaPort<f32>, Error> {
        self.input(len)
    }

    fn node<I, O: CheckedBitPattern + NoUninit>(
        &mut self,
        input: &CudaPort<I>,
        output_len: usize,
        prepare: impl FnOnce(&Self, u64, u64) -> Result<Operation, Error>,
    ) -> Result<CudaPort<O>, Error> {
        input.check_owner(&self.owner)?;
        let (output, buffer) = self.allocate(output_len, Some(self.operations.len()))?;
        let operation = prepare(self, input.address, output.address)?;
        self.operations.push(operation);
        self.buffers.push(buffer);
        Ok(output)
    }

    /// Capture one replay. Inputs retain their last uploaded values between calls.
    /// Other CUDA users sharing the primary context must coordinate device-wide
    /// synchronization with graph capture.
    pub fn build(self) -> Result<CudaGraph, Error> {
        self.capture_graph(None)
    }

    /// Capture an upload, all connected detector operations and a download
    /// together. The graph must have exactly one input and the selected
    /// output must be an operation result from this builder. As with
    /// [`Self::build`], coordinate capture with other CUDA users.
    pub fn build_host<I: Copy, O: Copy>(
        self,
        input: CudaPort<I>,
        output: CudaPort<O>,
    ) -> Result<CudaHostGraph<I, O>, Error> {
        input.check_owner(&self.owner)?;
        output.check_owner(&self.owner)?;
        // Each operation owns one result buffer. All other buffers are inputs.
        if self.buffers.len() != self.operations.len() + 1
            || input.producer.is_some()
            || output.producer.is_none()
        {
            return Err(Error::Invalid(
                "expected one detector input and a produced output",
            ));
        }
        let io = HostTransfers {
            input: input.address,
            input_bytes: byte_extent::<I>(input.len)?,
            output: output.address,
            output_bytes: byte_extent::<O>(output.len)?,
        };
        Ok(CudaHostGraph {
            graph: self.capture_graph(Some(io))?,
            input,
            output,
        })
    }

    fn capture_graph(self, io: Option<HostTransfers>) -> Result<CudaGraph, Error> {
        let lifecycle = lock_lifecycle();
        if self.operations.is_empty() {
            return Err(Error::Invalid("detector graph has no operations"));
        }
        let stream = &self.stream;
        let max_bytes = match &io {
            Some(io) => io.input_bytes.max(io.output_bytes),
            None => self.buffers.iter().map(DeviceBuffer::len).max().unwrap(),
        };
        let mut staging = pinned::<u8>(stream.context(), max_bytes)?;
        stream.synchronize()?;
        let graph = capture(stream, || {
            // One stream orders both transfers around every operation. The
            // download can reuse staging once the upload has consumed it.
            if let Some(io) = &io {
                // SAFETY: The checked input span and graph-owned pinned buffer
                // remain allocated through replay and share no concurrent user.
                unsafe { memcpy_htod_async(io.input, staging.as_ptr(), io.input_bytes, stream)? };
            }
            for op in &self.operations {
                // SAFETY: The builder retains all connected buffers in producer order.
                unsafe { op.enqueue(stream)? };
            }
            if let Some(io) = &io {
                // SAFETY: Both persistent allocations cover the checked output
                // byte count. The host reads staging only after synchronization.
                unsafe {
                    memcpy_dtoh_async(staging.as_mut_ptr(), io.output, io.output_bytes, stream)?
                };
            }
            Ok(())
        })?;
        drop(lifecycle);
        let mut detector = CudaGraph {
            prepared: GraphResources::new(
                self.stream.clone(),
                Prepared {
                    graph,
                    builder: self,
                    staging,
                },
            ),
            faulted: false,
        };
        detector.run(|p| {
            p.graph.upload()?;
            Ok(p.builder.stream.synchronize()?)
        })?;
        Ok(detector)
    }
}

struct HostTransfers {
    input: u64,
    input_bytes: usize,
    output: u64,
    output_bytes: usize,
}

/// A single-input detector chain with both host transfers in the CUDA Graph.
/// The caller may use different host slices on each replay.
pub struct CudaHostGraph<I, O> {
    graph: CudaGraph,
    input: CudaPort<I>,
    output: CudaPort<O>,
}

impl<I: Copy, O: Copy> CudaHostGraph<I, O> {
    /// Stage a complete input and publish the result only after successful
    /// completion. Intermediate results stay on the device.
    pub fn process(&mut self, input: &[I], output: &mut [O]) -> Result<(), Error> {
        self.graph.run(|p| {
            if input.len() != self.input.len || output.len() != self.output.len {
                return Err(Error::Invalid("detector graph host extent mismatch"));
            }
            let staging = &mut p.staging.as_mut_slice()[..size_of_val(input)];
            (self.input.staging_elements)(staging)?.copy_from_slice(input);
            p.replay()?;
            let staging = &mut p.staging.as_mut_slice()[..size_of_val(output)];
            output.copy_from_slice((self.output.staging_elements)(staging)?);
            Ok(())
        })
    }
}

struct Prepared {
    // Destroy the graph before its module, device allocations and launch parameters.
    graph: NativeGraph,
    builder: CudaGraphBuilder,
    staging: PinnedHostBuffer<u8>,
}

impl Prepared {
    fn replay(&mut self) -> Result<(), Error> {
        // SAFETY: Prepared retains all captured buffers, including pinned
        // staging, and the caller has exclusive access until completion.
        unsafe { self.graph.launch() }?;
        Ok(self.builder.stream.synchronize()?)
    }
}

/// A prepared detector graph with one frame in flight and device-resident intermediates.
pub struct CudaGraph {
    prepared: GraphResources<Prepared>,
    faulted: bool,
}

impl CudaGraph {
    fn run(
        &mut self,
        operation: impl FnOnce(&mut Prepared) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        let result = operation(&mut self.prepared);
        self.faulted = matches!(result, Err(Error::Driver(_)));
        result
    }

    /// Upload a complete external input. Size and ownership errors leave the input unchanged.
    pub fn upload<T: Copy>(&mut self, input: &CudaPort<T>, values: &[T]) -> Result<(), Error> {
        self.run(|p| {
            input.check_owner(&p.builder.owner)?;
            if input.producer.is_some() || input.len != values.len() {
                return Err(Error::Invalid(
                    "upload needs an input port and its exact extent",
                ));
            }
            let stream = &p.builder.stream;
            stream.context().bind_to_thread()?;
            let staging = &mut p.staging.as_mut_slice()[..size_of_val(values)];
            (input.staging_elements)(staging)?.copy_from_slice(values);
            // SAFETY: The port owns this exact byte span, and pinned staging stays
            // unchanged until stream completion, including after a driver failure.
            unsafe {
                memcpy_htod_async(input.address, staging.as_ptr(), staging.len(), stream)?;
            }
            Ok(stream.synchronize()?)
        })
    }

    /// Execute all the connected operations once and wait for GPU completion.
    pub fn process(&mut self) -> Result<(), Error> {
        self.run(Prepared::replay)
    }

    /// Read a complete input or result. The caller's slice is updated only after completion.
    pub fn download<T: Copy>(&mut self, port: &CudaPort<T>, output: &mut [T]) -> Result<(), Error> {
        self.run(|p| {
            port.check_owner(&p.builder.owner)?;
            if port.len != output.len() {
                return Err(Error::Invalid(
                    "download extent differs from the detector port",
                ));
            }
            let stream = &p.builder.stream;
            stream.context().bind_to_thread()?;
            let staging = &mut p.staging.as_mut_slice()[..size_of_val(output)];
            // SAFETY: Both ranges cover the exact port size. The graph retains
            // exclusive access to pinned staging through completion.
            unsafe {
                memcpy_dtoh_async(staging.as_mut_ptr(), port.address, staging.len(), stream)?
            };
            stream.synchronize()?;
            output.copy_from_slice((port.staging_elements)(staging)?);
            Ok(())
        })
    }

    fn replace<T>(
        &mut self,
        port: &CudaPort<f32>,
        values: &[T],
        replace: fn(&mut Operation, &[T]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        self.run(|p| {
            port.check_owner(&p.builder.owner)?;
            let node = port
                .producer
                .ok_or(Error::Invalid("input port has no parameters"))?;
            replace(&mut p.builder.operations[node], values)
        })
    }
}

impl<I> CudaHostGraph<I, f32> {
    pub(crate) fn group_step(&self, calibration: bool) -> Result<crate::group::Step<'_>, Error> {
        let builder = &self.graph.prepared.builder;
        if self.graph.faulted {
            return Err(Error::Faulted);
        }
        match (calibration, builder.operations.as_slice()) {
            (true, [Operation::Calibrate { .. }]) | (false, [Operation::Copy { .. }]) => {}
            _ => return Err(Error::Invalid("expected one calibration or array copy")),
        }
        Ok(crate::group::Step::new(
            &builder.stream,
            [self.input.address, self.input.len as u64],
            [self.output.address, self.output.len as u64],
        ))
    }
}

impl CudaHostGraph<f32, f32> {
    pub(crate) fn selection_step(&self) -> Result<crate::group::Step<'_>, Error> {
        use crate::resident_vector::{Arguments, Grid};

        if self.graph.faulted {
            return Err(Error::Faulted);
        }
        let builder = &self.graph.prepared.builder;
        let [
            Operation::Select {
                function,
                plan,
                indices,
                len,
                ..
            },
        ] = builder.operations.as_slice()
        else {
            return Err(Error::Invalid("expected one pixel selection"));
        };
        let input = [self.input.address, self.input.len as u64];
        let output = [self.output.address, *len];
        let mut step = crate::group::Step::new(&builder.stream, input, output);
        // A full logical mask can still skip a prefix or row padding.
        if !plan
            .selected_indices()
            .iter()
            .copied()
            .eq(0..self.input.len)
        {
            step.kernels.push((
                function,
                Grid::standard(operations::grid(*len).0),
                Arguments {
                    slices: vec![input, [indices.cu_deviceptr(), *len], output],
                    scalars: Vec::new(),
                },
            ));
        }
        Ok(step)
    }
}

pub(crate) struct CompactCalibration {
    operation: Operation,
    pub(crate) input: DeviceBuffer<u16>,
    pub(crate) output: DeviceBuffer<f32>,
}

impl CompactCalibration {
    pub(crate) fn enqueue(&self, stream: &Arc<Stream>) -> Result<(), Error> {
        // SAFETY: The group owns the operation and both allocations. The
        // capture stream is the same stream used to prepare them.
        unsafe { self.operation.enqueue(stream) }
    }
}

impl CudaHostGraph<u16, f32> {
    pub(crate) fn group_calibration_extent(&self) -> usize {
        self.input.len
    }

    pub(crate) fn group_calibration_plan(
        &self,
    ) -> Option<&filtergraph_algorithms::PixelCalibrationPlan<f32, u16>> {
        let [Operation::Calibrate { plan, .. }] = self.graph.prepared.builder.operations.as_slice()
        else {
            return None;
        };
        Some(plan)
    }

    pub(crate) fn prepare_compact(
        &self,
        stream: &Arc<Stream>,
        indices: &[u32],
    ) -> Result<CompactCalibration, Error> {
        let builder = &self.graph.prepared.builder;
        if builder.stream.context().cu_ctx() != stream.context().cu_ctx() {
            return Err(Error::Invalid(
                "compact calibration uses a different CUDA context",
            ));
        }
        let plan = self
            .group_calibration_plan()
            .ok_or(Error::Invalid("expected a detector calibration"))?;
        let gather = |source: &[f32]| {
            indices
                .iter()
                .map(|&i| source[i as usize])
                .collect::<Vec<_>>()
        };
        let packed = filtergraph_algorithms::PixelCalibrationPlan::new(
            gather(plan.flat()),
            gather(plan.background()),
        )?;
        let input = DeviceBuffer::zeroed(stream, packed.len())?;
        let output = DeviceBuffer::zeroed(stream, packed.len())?;
        let operation = Operation::calibrate(
            stream,
            &builder.module,
            &packed,
            input.cu_deviceptr(),
            output.cu_deviceptr(),
        )?;
        Ok(CompactCalibration {
            operation,
            input,
            output,
        })
    }

    pub(crate) fn enqueue_calibration(&self, stream: &Arc<Stream>) -> Result<(), Error> {
        let builder = &self.graph.prepared.builder;
        // SAFETY: Group admission checks for a single calibration in the same
        // context. The group owns the builder until the capture stream is idle.
        unsafe { builder.operations[0].enqueue(stream) }
    }
}
