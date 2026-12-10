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
        let lifecycle = lock_lifecycle();
        if self.operations.is_empty() {
            return Err(Error::Invalid("detector graph has no operations"));
        }
        let stream = &self.stream;
        let max_bytes = self.buffers.iter().map(DeviceBuffer::len).max().unwrap();
        let staging = pinned(stream.context(), max_bytes)?;
        stream.synchronize()?;
        let graph = capture(stream, || {
            // Each operation's inputs precede its output on the same capture stream.
            self.operations
                .iter()
                .try_for_each(|op| unsafe { op.enqueue(stream) })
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

struct Prepared {
    // Destroy the graph before its module, device allocations and launch parameters.
    graph: NativeGraph,
    builder: CudaGraphBuilder,
    staging: PinnedHostBuffer<u8>,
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
        self.run(|p| {
            // SAFETY: The retained builder owns every operation and connected port.
            unsafe { p.graph.launch() }?;
            Ok(p.builder.stream.synchronize()?)
        })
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
