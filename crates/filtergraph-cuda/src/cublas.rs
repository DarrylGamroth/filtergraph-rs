use crate::{
    Error,
    driver::{DeviceBuffer, Stream},
};
use libloading::Library;
use std::{
    ffi::{c_int, c_void},
    ptr,
    sync::Arc,
};

const BLAS_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;
const CUBLAS_STATUS_SUCCESS: c_int = 0;
const MAJOR_VERSION: c_int = 0;
const CUBLAS_POINTER_MODE_HOST: c_int = 0;
const CUBLAS_PEDANTIC_MATH: c_int = 2;
const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;

type Handle = *mut c_void;
type Destroy = unsafe extern "system" fn(Handle) -> c_int;
type Gemv = unsafe extern "system" fn(
    Handle,
    c_int,
    c_int,
    c_int,
    *const f32,
    *const f32,
    c_int,
    *const f32,
    c_int,
    *const f32,
    *mut f32,
    c_int,
) -> c_int;

pub(crate) struct Blas {
    handle: Handle,
    destroy: Destroy,
    gemv: Gemv,
    stream: Arc<Stream>,
    _workspace: DeviceBuffer<u8>,
    _library: Library,
}

// SAFETY: The handle is bound to the retained CUDA context and stream, not to
// the creating thread. Both GEMV and destruction bind that context on the
// calling thread. Moving this sole owner does not allow concurrent submission
// or concurrent access to the fixed cuBLAS workspace. Blas remains !Sync.
unsafe impl Send for Blas {}

impl Blas {
    pub(crate) fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    pub(crate) fn new(stream: &Arc<Stream>) -> Result<Self, Error> {
        #[cfg(windows)]
        let libraries = ["cublas64_13.dll"];
        #[cfg(not(windows))]
        let libraries = ["libcublas.so.13", "libcublas.so"];

        // Load only the named cuBLAS libraries. Validate the major ABI before
        // resolving the routines used for capture.
        let library = libraries
            .into_iter()
            .find_map(|name| unsafe { Library::new(name).ok() })
            .ok_or(Error::MissingLibrary("cuBLAS"))?;
        let mut major = 0;
        // The function declarations mirror the CUDA 13 cuBLAS C headers.
        unsafe {
            let get_property: unsafe extern "system" fn(c_int, *mut c_int) -> c_int =
                symbol(&library, b"cublasGetProperty")?;
            check(get_property(MAJOR_VERSION, &mut major))?;
        }
        if major != 13 {
            return Err(Error::IncompatibleRuntime);
        }

        let workspace = DeviceBuffer::zeroed(stream, BLAS_WORKSPACE_BYTES)?;
        let workspace_ptr = workspace.cu_deviceptr() as *mut c_void;
        stream.context().bind_to_thread()?;
        // The workspace allocation and stream remain live through handle destruction.
        unsafe {
            let create: unsafe extern "system" fn(*mut Handle) -> c_int =
                symbol(&library, b"cublasCreate_v2")?;
            let destroy = symbol(&library, b"cublasDestroy_v2")?;
            let gemv = symbol(&library, b"cublasSgemv_v2")?;
            let set_stream: unsafe extern "system" fn(Handle, *mut c_void) -> c_int =
                symbol(&library, b"cublasSetStream_v2")?;
            let set_workspace: unsafe extern "system" fn(Handle, *mut c_void, usize) -> c_int =
                symbol(&library, b"cublasSetWorkspace_v2")?;
            let set_pointer_mode: unsafe extern "system" fn(Handle, c_int) -> c_int =
                symbol(&library, b"cublasSetPointerMode_v2")?;
            let set_math_mode: unsafe extern "system" fn(Handle, c_int) -> c_int =
                symbol(&library, b"cublasSetMathMode")?;
            let mut handle = ptr::null_mut();
            check(create(&mut handle))?;
            let blas = Self {
                handle,
                destroy,
                gemv,
                stream: stream.clone(),
                _workspace: workspace,
                _library: library,
            };
            check(set_stream(handle, stream.cu_stream().cast()))?;
            // Setting the stream resets the workspace. Install fixed storage
            // afterward to avoid cuBLAS allocation nodes during capture.
            check(set_workspace(handle, workspace_ptr, BLAS_WORKSPACE_BYTES))?;
            check(set_pointer_mode(handle, CUBLAS_POINTER_MODE_HOST))?;
            check(set_math_mode(handle, CUBLAS_PEDANTIC_MATH))?;
            Ok(blas)
        }
    }

    /// Enqueue row-major FP32 matrix-vector multiplication.
    ///
    /// # Safety
    /// The device addresses must cover a rows-by-columns matrix, a columns-long
    /// input, and a disjoint rows-long output in the stream's CUDA context.
    /// All three allocations must outlive queued and captured use. Submissions
    /// on this handle must be serialized to protect its workspace.
    pub(crate) unsafe fn gemv(
        &self,
        rows: c_int,
        columns: c_int,
        matrix: u64,
        input: u64,
        output: u64,
    ) -> Result<(), Error> {
        // SAFETY: The caller established context, sizes, lifetime and ordering.
        unsafe { self.gemv_layout(CUBLAS_OP_T, columns, rows, matrix, input, output) }
    }

    /// Enqueue column-major FP32 matrix-vector multiplication.
    ///
    /// # Safety
    /// As for `gemv`, with the matrix already in column-major order.
    pub(crate) unsafe fn gemv_column_major(
        &self,
        rows: c_int,
        columns: c_int,
        matrix: u64,
        input: u64,
        output: u64,
    ) -> Result<(), Error> {
        // SAFETY: The caller established context, sizes, lifetime and ordering.
        unsafe { self.gemv_layout(CUBLAS_OP_N, rows, columns, matrix, input, output) }
    }

    unsafe fn gemv_layout(
        &self,
        operation: c_int,
        rows: c_int,
        columns: c_int,
        matrix: u64,
        input: u64,
        output: u64,
    ) -> Result<(), Error> {
        self.stream.context().bind_to_thread()?;
        // In host pointer mode cuBLAS reads alpha and beta during submission or capture.
        unsafe {
            check((self.gemv)(
                self.handle,
                operation,
                rows,
                columns,
                &1.0,
                matrix as *const f32,
                rows,
                input as *const f32,
                1,
                &0.0,
                output as *mut f32,
                1,
            ))
        }
    }
}

impl Drop for Blas {
    fn drop(&mut self) {
        if self.stream.context().bind_to_thread().is_ok() {
            // The owner holds the lifecycle lock during construction and teardown.
            unsafe { (self.destroy)(self.handle) };
        }
    }
}

// T must be the symbol's C ABI function pointer type. The caller retains
// the library for as long as the pointer can be called.
unsafe fn symbol<T: Copy>(library: &Library, name: &[u8]) -> Result<T, Error> {
    unsafe { library.get::<T>(name) }
        .map(|symbol| *symbol)
        .map_err(|_| Error::IncompatibleRuntime)
}

fn check(status: c_int) -> Result<(), Error> {
    if status == CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(Error::Blas(status))
    }
}
