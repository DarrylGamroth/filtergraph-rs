use crate::Error;
use cuda_bindings as cuda;
use cuda_core::{Context, DeviceCopy, DriverError, IntoResult};
pub(crate) use cuda_core::{Function, Module, PinnedHostBuffer, Stream};
use std::{ffi::c_void, marker::PhantomData, ops::Range, ptr, sync::Arc};

pub(crate) fn supports_driver_api(minimum: i32) -> bool {
    let mut version = 0;
    // SAFETY: the driver writes its integer API version to this local value.
    unsafe { cuda::cuDriverGetVersion(&mut version) }
        .result()
        .is_ok()
        && version >= minimum
}

pub(crate) fn kernel_stream(device: usize) -> Result<Arc<Stream>, Error> {
    match cuda::cuda_driver_load_error() {
        Some(cuda::DynLoadError::LoadFailed { .. }) => {
            return Err(Error::MissingLibrary("CUDA driver"));
        }
        Some(cuda::DynLoadError::RuntimeTooOld { .. }) => return Err(Error::IncompatibleRuntime),
        None => {}
    }
    i32::try_from(device).map_err(|_| Error::Invalid("invalid CUDA device ordinal"))?;
    let primary = Context::new(device)?;
    // cuda-core explicitly destroys streams created from borrowed contexts.
    // The ownership token retains the primary context through that teardown.
    let context = unsafe {
        Context::borrow_with_owner(
            primary.cu_ctx().cast(),
            primary.cu_device(),
            device,
            primary,
        )
    };
    Ok(context.new_stream()?)
}

pub(crate) fn load_kernels(stream: &Stream) -> Result<Arc<Module>, Error> {
    let ptx = include_bytes!(concat!(env!("OUT_DIR"), "/filtergraph.ptx"));
    Ok(stream.context().load_module_from_image(ptx)?)
}

/// Query the device alias in the allocating context. Keep the pinned buffer
/// alive and do not access its contents from the host until the stream drains.
pub(crate) fn mapped_status(
    buffer: &mut PinnedHostBuffer<u32>,
) -> Result<Option<u64>, DriverError> {
    buffer.context().bind_to_thread()?;
    let mut device: cuda::CUdeviceptr = 0;
    let mut attribute = cuda::CUpointer_attribute_enum_CU_POINTER_ATTRIBUTE_DEVICE_POINTER;
    let mut output = ptr::from_mut(&mut device).cast();
    // SAFETY: the pinned word belongs to this context and the driver writes
    // a CUdeviceptr to the local output. An unavailable mapping returns zero.
    unsafe {
        cuda::cuPointerGetAttributes(1, &mut attribute, &mut output, buffer.as_mut_ptr() as u64)
    }
    .result()?;
    Ok((device != 0).then_some(device))
}

pub(crate) fn pinned<T: DeviceCopy>(
    ctx: &Arc<Context>,
    len: usize,
) -> Result<PinnedHostBuffer<T>, Error> {
    Ok(PinnedHostBuffer::zeroed(ctx, len)?)
}

/// Fixed-address memory owned by a stream.
/// Prepared graphs retain it until the stream completes its accesses.
pub(crate) struct DeviceBuffer<T> {
    address: cuda::CUdeviceptr,
    len: usize,
    stream: Arc<Stream>,
    stream_ordered: bool,
    element: PhantomData<T>,
}

impl<T: DeviceCopy> DeviceBuffer<T> {
    pub(crate) fn zeroed(stream: &Arc<Stream>, len: usize) -> Result<Self, Error> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or(Error::Invalid("CUDA buffer byte extent overflow"))?;
        let mut buffer = Self {
            address: 0,
            len,
            stream: stream.clone(),
            stream_ordered: false,
            element: PhantomData,
        };
        if bytes != 0 {
            stream.context().bind_to_thread()?;
            let mut memory_pools = 0;
            let mut address = 0;
            // The driver writes to local integers and allocates in the current context.
            unsafe {
                cuda::cuDeviceGetAttribute(
                    &mut memory_pools,
                    cuda::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED,
                    stream.context().cu_device(),
                )
                .result()?;
                buffer.stream_ordered = memory_pools > 0;
                if buffer.stream_ordered {
                    cuda::cuMemAllocAsync(&mut address, bytes, stream.cu_stream()).result()?;
                } else {
                    cuda::cuMemAlloc_v2(&mut address, bytes).result()?;
                }
            }
            buffer.address = address;
            buffer.zero_async()?;
        }
        Ok(buffer)
    }

    pub(crate) fn zero_async(&self) -> Result<(), Error> {
        if self.address != 0 {
            // The whole allocation belongs to this stream, including during replay.
            unsafe { memset_d8_async(self.address, 0, self.len * size_of::<T>(), &self.stream) }?;
        }
        Ok(())
    }
}

impl<T> DeviceBuffer<T> {
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn cu_deviceptr(&self) -> cuda::CUdeviceptr {
        self.address
    }

    pub(crate) fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    fn leak(&mut self) {
        let empty = Self {
            address: 0,
            len: 0,
            stream: self.stream.clone(),
            stream_ordered: false,
            element: PhantomData,
        };
        // Retain the allocation and its context when a cross-stream copy may
        // still be writing it after an unsuccessful synchronization.
        std::mem::forget(std::mem::replace(self, empty));
    }
}

impl<T> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        if self.address == 0 {
            return;
        }
        let context = self.stream.context();
        let result = if self.stream_ordered {
            context.bind_to_thread().and_then(|()| {
                // Free follows all accesses on the same stream.
                unsafe { cuda::cuMemFreeAsync(self.address, self.stream.cu_stream()) }.result()
            })
        } else {
            self.stream.synchronize().and_then(|()| {
                // All accesses have completed and synchronize bound the owning context.
                unsafe { cuda::cuMemFree_v2(self.address) }.result()
            })
        };
        context.record_err(result);
    }
}

pub(crate) fn write_parameter<T: DeviceCopy>(
    dst: &DeviceBuffer<T>,
    values: &[T],
) -> Result<(), Error> {
    if values.len() != dst.len() {
        return Err(Error::Invalid(
            "parameter extent differs from its device allocation",
        ));
    }
    if size_of_val(values) == 0 {
        return Ok(());
    }
    let staging = PinnedHostBuffer::from_slice(dst.stream.context(), values)?;
    // The source and destination have the same extent and remain alive through synchronization.
    let copy =
        unsafe { memcpy_htod_async(dst.address, staging.as_ptr(), staging.len(), &dst.stream) };
    if let Err(error) = dst.stream.synchronize() {
        // The driver may still be reading staging memory.
        std::mem::forget(staging);
        return Err(error.into());
    }
    Ok(copy?)
}

pub(crate) fn parameter_buffer<T: DeviceCopy>(
    stream: &Arc<Stream>,
    values: &[T],
) -> Result<DeviceBuffer<T>, Error> {
    let dst = DeviceBuffer::zeroed(stream, values.len())?;
    if let Err(error) = write_parameter(&dst, values) {
        if stream.synchronize().is_err() {
            std::mem::forget(dst);
        }
        return Err(error);
    }
    Ok(dst)
}

/// Transfer equal-offset history ranges between two prepared owners. A driver
/// failure during transfer requires the caller to fault the destination owner.
pub(crate) fn copy_device_history<T: DeviceCopy>(
    destination: &Arc<Stream>,
    source: &Arc<Stream>,
    copies: &mut [(&mut DeviceBuffer<T>, &DeviceBuffer<T>, Range<usize>)],
) -> Result<(), Error> {
    if destination.context().cu_ctx() != source.context().cu_ctx() {
        return Err(Error::Invalid(
            "history belongs to a different CUDA context",
        ));
    }
    for (dst, src, range) in &*copies {
        if !Arc::ptr_eq(dst.stream(), destination)
            || !Arc::ptr_eq(src.stream(), source)
            || range.start > range.end
            || range.end > dst.len().min(src.len())
        {
            return Err(Error::Invalid("history range differs from preparation"));
        }
    }
    if size_of::<T>() == 0 || copies.iter().all(|(_, _, range)| range.is_empty()) {
        return Ok(());
    }

    // Complete earlier uses and any stream-ordered allocations on the destination.
    // Submitting on the source stream orders the copy after earlier writes and
    // before later reuse or stream-ordered frees of the source allocation.
    destination.synchronize()?;
    let submission = copies.iter().try_for_each(|(dst, src, range)| {
        if range.is_empty() {
            return Ok(());
        }
        let offset = (range.start * size_of::<T>()) as cuda::CUdeviceptr;
        // SAFETY: The borrows refer to distinct owned allocations in the same
        // context. The checked range fits both. Source stream order preserves
        // its allocation, and the destination remains live through completion.
        unsafe {
            memcpy_dtod_async(
                dst.address + offset,
                src.address + offset,
                range.len() * size_of::<T>(),
                source,
            )
        }
    });
    if let Err(error) = source.synchronize() {
        // An earlier copy may have been queued even if a later submission failed.
        for (dst, _, range) in copies {
            if !Range::is_empty(range) {
                dst.leak();
            }
        }
        return Err(error.into());
    }
    Ok(submission?)
}

/// Check one registration covering the entire input. Probing both endpoints
/// alone also accepts two separately pinned regions with a pageable gap.
pub(crate) fn pinned_input(stream: &Stream, input: &[u8]) -> Result<bool, DriverError> {
    stream.context().bind_to_thread()?;
    let address = input.as_ptr() as cuda::CUdeviceptr;
    let mut kind: cuda::CUmemorytype = 0;
    let mut base: cuda::CUdeviceptr = 0;
    let mut size: usize = 0;
    let mut attributes = [
        cuda::CUpointer_attribute_enum_CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
        cuda::CUpointer_attribute_enum_CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
        cuda::CUpointer_attribute_enum_CU_POINTER_ATTRIBUTE_RANGE_SIZE,
    ];
    let mut outputs = [
        ptr::from_mut(&mut kind).cast(),
        ptr::from_mut(&mut base).cast(),
        ptr::from_mut(&mut size).cast(),
    ];
    // SAFETY: Each attribute has the corresponding driver output type.
    // CUDA writes these local variables during the call. Unregistered
    // host addresses return default attributes in the plural query.
    unsafe {
        cuda::cuPointerGetAttributes(
            attributes.len() as u32,
            attributes.as_mut_ptr(),
            outputs.as_mut_ptr(),
            address,
        )
    }
    .result()?;
    Ok(kind == cuda::CUmemorytype_enum_CU_MEMORYTYPE_HOST
        && !input.is_empty()
        && address >= base
        && input.len() <= size
        && address - base <= (size - input.len()) as u64)
}

/// # Safety
/// The device destination must be idle and cover this page-locked input.
/// No reference to the borrowed source may survive the synchronous copy.
pub(crate) unsafe fn upload_registered(
    dst: cuda::CUdeviceptr,
    input: &[u8],
    stream: &Stream,
) -> Result<(), DriverError> {
    stream.context().bind_to_thread()?;
    // SAFETY: The caller validated both extents and the complete registration.
    unsafe { cuda::cuMemcpyHtoD_v2(dst, input.as_ptr().cast(), input.len()) }.result()
}

/// # Safety
/// `src` and `dst` must cover `len` elements and remain alive until completion.
/// The pinned host source must stay unchanged, and the device destination is exclusively
/// available to the copy while it executes.
pub(crate) unsafe fn memcpy_htod_async<T>(
    dst: cuda::CUdeviceptr,
    src: *const T,
    len: usize,
    stream: &Stream,
) -> Result<(), DriverError> {
    stream.context().bind_to_thread()?;
    let bytes = len * size_of::<T>();
    unsafe { cuda::cuMemcpyHtoDAsync_v2(dst, src.cast(), bytes, stream.cu_stream()) }.result()
}

/// # Safety
/// `dst` and `src` must cover `len` elements and remain alive until completion.
/// The device source must stay unchanged, and the pinned host destination is exclusively
/// available to the copy while it executes.
pub(crate) unsafe fn memcpy_dtoh_async<T>(
    dst: *mut T,
    src: cuda::CUdeviceptr,
    len: usize,
    stream: &Stream,
) -> Result<(), DriverError> {
    stream.context().bind_to_thread()?;
    let bytes = len * size_of::<T>();
    unsafe { cuda::cuMemcpyDtoHAsync_v2(dst.cast(), src, bytes, stream.cu_stream()) }.result()
}

/// # Safety
/// The two device ranges must cover `bytes`, must not overlap, and must remain alive until completion.
/// The source contents must remain unchanged and the destination must be exclusively available.
pub(crate) unsafe fn memcpy_dtod_async(
    dst: cuda::CUdeviceptr,
    src: cuda::CUdeviceptr,
    bytes: usize,
    stream: &Stream,
) -> Result<(), DriverError> {
    stream.context().bind_to_thread()?;
    unsafe { cuda::cuMemcpyDtoDAsync_v2(dst, src, bytes, stream.cu_stream()) }.result()
}

/// # Safety
/// The device allocation must cover `bytes` and remain writable until completion.
pub(crate) unsafe fn memset_d8_async(
    dst: cuda::CUdeviceptr,
    value: u8,
    bytes: usize,
    stream: &Stream,
) -> Result<(), DriverError> {
    stream.context().bind_to_thread()?;
    unsafe { cuda::cuMemsetD8Async(dst, value, bytes, stream.cu_stream()) }.result()
}

/// CUDA reads each argument synchronously during launch or capture.
pub(crate) fn kernel_arg<T>(value: &T) -> *mut c_void {
    ptr::from_ref(value).cast_mut().cast()
}

/// Flatten a typed CUDA Oxide slice into its address and element count.
pub(crate) fn kernel_slice<T>(address: u64, len: u64) -> [u64; 2] {
    let address = if len == 0 || size_of::<T>() == 0 {
        align_of::<T>() as u64
    } else {
        address
    };
    [address, len]
}

pub(crate) struct Graph {
    sampled: Option<Box<Graph>>,
    timing: Option<Arc<crate::timing::Events>>,
    source: cuda::CUgraph,
    executable: cuda::CUgraphExec,
    stream: Arc<Stream>,
}

// SAFETY: Graph owns its handles exclusively. The driver requires serialized
// access, and this type remains !Sync. Each operation binds the retained CUDA
// context before touching either handle, including destruction on a new thread.
unsafe impl Send for Graph {}

impl Graph {
    pub(crate) fn instrument(&mut self, sampled: Graph, events: Arc<crate::timing::Events>) {
        self.sampled = Some(Box::new(sampled));
        self.timing = Some(events);
    }
    pub(crate) fn upload(&self) -> Result<(), DriverError> {
        self.stream.context().bind_to_thread()?;
        if let Some(sampled) = &self.sampled {
            sampled.upload()?;
        }
        // SAFETY: Capture instantiated this executable in the retained stream context.
        unsafe { cuda::cuGraphUpload(self.executable, self.stream.cu_stream()) }.result()
    }

    /// # Safety
    /// Every resource named by a node (including pinned host memory and external
    /// device buffers) must remain valid and correctly ordered until completion.
    /// A graph executable retains addresses without owning their allocations.
    pub(crate) unsafe fn launch(&self) -> Result<(), DriverError> {
        self.stream.context().bind_to_thread()?;
        let timing = self.timing.as_ref().filter(|pair| pair.start(&self.stream));
        let graph = if let Some(pair) = timing {
            pair.stamp(0);
            self.sampled.as_deref().unwrap_or(self)
        } else {
            self
        };
        // SAFETY: The caller retains the captured resources and the context is current.
        unsafe { graph.launch_on(self.stream.cu_stream()) }?;
        if let Some(pair) = timing {
            pair.stamp(1);
            pair.stop(&self.stream);
        }
        Ok(())
    }

    /// # Safety
    /// Same lifetime requirements as launch. The borrowed stream must belong
    /// to this graph's current context and the owner must drain it before reuse.
    pub(crate) unsafe fn launch_on(&self, stream: cuda::CUstream) -> Result<(), DriverError> {
        // SAFETY: The caller owns both handles until stream completion.
        unsafe { cuda::cuGraphLaunch(self.executable, stream) }.result()
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        if self.executable.is_null() && self.source.is_null() {
            return;
        }
        let ctx = self.stream.context();
        if let Err(error) = ctx.bind_to_thread() {
            ctx.record_err(Err::<(), _>(error));
            return;
        }
        // Each successfully created handle belongs to this graph and is destroyed once.
        if !self.executable.is_null() {
            ctx.record_err(unsafe { cuda::cuGraphExecDestroy(self.executable) }.result());
        }
        if !self.source.is_null() {
            ctx.record_err(unsafe { cuda::cuGraphDestroy(self.source) }.result());
        }
    }
}

struct ActiveCapture<'a> {
    stream: &'a Stream,
    active: bool,
}

impl ActiveCapture<'_> {
    fn end(&mut self) -> Result<cuda::CUgraph, DriverError> {
        self.active = false;
        // Capture started on this thread and all enqueues use the same current context.
        unsafe { self.stream.end_capture() }
    }
}

impl Drop for ActiveCapture<'_> {
    fn drop(&mut self) {
        // End capture when unwinding as well as when an enqueue returns an error.
        if self.active {
            match self.end() {
                Ok(source) if !source.is_null() => {
                    self.stream
                        .context()
                        .record_err(unsafe { cuda::cuGraphDestroy(source) }.result());
                }
                result => self.stream.context().record_err(result),
            }
        }
    }
}

pub(crate) fn capture(
    stream: &Arc<Stream>,
    enqueue: impl FnOnce() -> Result<(), Error>,
) -> Result<Graph, Error> {
    stream.context().bind_to_thread()?;
    // Each prepared owner uses a private non-blocking stream for its capture.
    unsafe {
        stream.begin_capture(cuda::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
    }?;
    let mut capture = ActiveCapture {
        stream,
        active: true,
    };
    let captured = enqueue();
    let source = capture.end();
    let mut graph = Graph {
        sampled: None,
        timing: None,
        source: source.unwrap_or(ptr::null_mut()),
        executable: ptr::null_mut(),
        stream: stream.clone(),
    };
    captured?;
    source?;
    if graph.source.is_null() {
        return Err(Error::Invalid("empty CUDA graph"));
    }
    // The executable owns no buffers. The prepared owner retains all node resources.
    let mut executable = ptr::null_mut();
    unsafe { cuda::cuGraphInstantiateWithFlags(&mut executable, graph.source, 0) }.result()?;
    graph.executable = executable;
    graph.timing = crate::timing::Events::prepare(stream.context());
    Ok(graph)
}

/// Reject accidental eager execution of an externally composed stage.
pub(crate) fn require_capture(stream: &Stream) -> Result<(), Error> {
    stream.context().bind_to_thread()?;
    let mut status = cuda::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_NONE;
    // SAFETY: The borrowed stream is alive and status is a writable driver enum.
    unsafe { cuda::cuStreamIsCapturing(stream.cu_stream(), &mut status) }.result()?;
    if status != cuda::CUstreamCaptureStatus_enum_CU_STREAM_CAPTURE_STATUS_ACTIVE {
        return Err(Error::Invalid("expected active CUDA stream capture"));
    }
    Ok(())
}
