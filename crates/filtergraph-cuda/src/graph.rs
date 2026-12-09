//! Fixed-address CUDA graphs assembled from complete-frame FilterGraph operations.

mod detector;
mod operations;

use crate::{
    Error,
    gpu::{compile_module, kernel_stream, lock_lifecycle, pinned},
};
use cudarc::driver::{
    CudaFunction, CudaGraph as NativeGraph, CudaModule, CudaSlice, CudaStream, DevicePtrMut,
    PinnedHostSlice, result, sys,
};
use operations::Operation;
use std::{marker::PhantomData, mem::ManuallyDrop, sync::Arc};

/// A typed input or result of one detector graph. Its allocation belongs to the graph.
#[derive(Clone, Debug)]
pub struct CudaPort<T> {
    owner: Arc<()>,
    address: u64,
    len: usize,
    producer: Option<usize>,
    element: PhantomData<T>,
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

fn byte_extent<T>(len: usize) -> Result<usize, Error> {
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
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    validity: CudaFunction,
    buffers: Vec<CudaSlice<u8>>,
    operations: Vec<Operation>,
}

impl CudaGraphBuilder {
    /// Create an empty graph on the specified CUDA device.
    pub fn new(device: usize) -> Result<Self, Error> {
        let stream = kernel_stream(device)?;
        let module = compile_module(&stream, include_str!("graph/detector.cu"))?;
        let validity = module.load_function("detector_pixel_validity")?;
        Ok(Self {
            owner: Arc::new(()),
            validity,
            stream,
            module,
            buffers: Vec::new(),
            operations: Vec::new(),
        })
    }

    /// Prepare the same graph with the Rust-compiled FP32 validity kernel.
    /// All other detector functions still use the NVRTC module.
    #[cfg(feature = "cuda-oxide")]
    pub fn new_with_oxide_pixel_validity(device: usize) -> Result<Self, Error> {
        let mut builder = Self::new(device)?;
        let ptx = cudarc::nvrtc::Ptx::from_src(include_str!(
            "../kernels/pixel-validity-oxide/pixel-validity.ptx"
        ));
        let module = builder.stream.context().load_module(ptx)?;
        // CudaFunction retains the module through capture, replay and teardown.
        builder.validity = module.load_function("detector_pixel_validity_oxide")?;
        Ok(builder)
    }

    fn allocate<T>(
        &self,
        len: usize,
        producer: Option<usize>,
    ) -> Result<(CudaPort<T>, CudaSlice<u8>), Error> {
        // Device allocations are suitably aligned for each supported element type.
        let mut buffer = self.stream.alloc_zeros(byte_extent::<T>(len)?)?;
        let address = buffer.device_ptr_mut(&self.stream).0;
        let port = CudaPort {
            owner: self.owner.clone(),
            address,
            len,
            producer,
            element: PhantomData,
        };
        Ok((port, buffer))
    }

    fn input<T>(&mut self, len: usize) -> Result<CudaPort<T>, Error> {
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

    fn node<I, O>(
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
        let max_bytes = self.buffers.iter().map(CudaSlice::len).max().unwrap();
        let staging = pinned(stream.context(), max_bytes)?;
        stream.synchronize()?;
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        // Each node uses separate graph-owned allocations on this stream. Its inputs
        // come from this builder and precede its output in capture order.
        let captured = self
            .operations
            .iter()
            .try_for_each(|op| unsafe { op.enqueue(stream) });
        let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
        captured?;
        let graph = graph?.ok_or(Error::Invalid("empty CUDA detector capture"))?;
        drop(lifecycle);
        let mut detector = CudaGraph {
            prepared: ManuallyDrop::new(Prepared {
                graph,
                builder: self,
                staging,
            }),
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
    staging: PinnedHostSlice<u8>,
}

/// A prepared detector graph with one frame in flight and device-resident intermediates.
pub struct CudaGraph {
    prepared: ManuallyDrop<Prepared>,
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
            let staging = &mut p.staging.as_mut_slice()?[..size_of_val(values)];
            // Only f32/u16 input ports can be constructed. The staging buffer is private
            // and retained until the stream is quiescent, including on transfer failure.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    values.as_ptr().cast::<u8>(),
                    staging.as_mut_ptr(),
                    staging.len(),
                );
                result::memcpy_htod_async(input.address, staging, stream.cu_stream())?;
            }
            Ok(stream.synchronize()?)
        })
    }

    /// Execute all the connected operations once and wait for GPU completion.
    pub fn process(&mut self) -> Result<(), Error> {
        self.run(|p| {
            p.graph.launch()?;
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
            let staging = &mut p.staging.as_mut_slice()?[..size_of_val(output)];
            unsafe { result::memcpy_dtoh_async(staging, port.address, stream.cu_stream())? };
            stream.synchronize()?;
            // The port fixes T to the allocation's element type. The only bool writer
            // stores 0 or 1. All numeric port types admit every bit pattern.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    staging.as_ptr(),
                    output.as_mut_ptr().cast::<u8>(),
                    staging.len(),
                );
            }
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

impl Drop for CudaGraph {
    fn drop(&mut self) {
        let _lifecycle = lock_lifecycle();
        if self.prepared.builder.stream.synchronize().is_ok() {
            // All CUDA references to these allocations, including host staging, are idle.
            unsafe { ManuallyDrop::drop(&mut self.prepared) };
        }
    }
}
