use crate::{
    Error,
    driver::{DeviceBuffer, Stream, parameter_buffer},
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

type StridedGemm = unsafe extern "system" fn(
    Handle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f32,
    *const f32,
    c_int,
    i64,
    *const f32,
    c_int,
    i64,
    *const f32,
    *mut f32,
    c_int,
    i64,
    c_int,
) -> c_int;

type BatchedGemm = unsafe extern "system" fn(
    Handle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f32,
    *const *const f32,
    c_int,
    *const *const f32,
    c_int,
    *const f32,
    *const *mut f32,
    c_int,
    c_int,
) -> c_int;

/// Private, immutable address tables for disjoint strips of a fixed product.
/// Revalidate the live operands before each submission or capture.
pub(crate) struct RowBatch {
    dims: [usize; 4],
    rows: usize,
    bases: [u64; 3],
    weights: DeviceBuffer<u64>,
    input: DeviceBuffer<u64>,
    output: DeviceBuffer<u64>,
}

pub(crate) struct Blas {
    batched: BatchedGemm,
    gemm: StridedGemm,
    handle: Handle,
    destroy: Destroy,
    gemv: Gemv,
    stream: Arc<Stream>,
    _workspace: DeviceBuffer<u8>,
    _library: Library,
}

// SAFETY: The handle is bound to the retained CUDA context and stream, not to
// the creating thread. BLAS submissions and destruction bind that context on the
// calling thread. Moving this sole owner does not allow concurrent submission
// or concurrent access to the fixed cuBLAS workspace. Blas remains !Sync.
unsafe impl Send for Blas {}

impl Blas {
    pub(crate) fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    pub(crate) fn new(stream: &Arc<Stream>) -> Result<Self, Error> {
        Self::with_math(stream, CUBLAS_PEDANTIC_MATH)
    }

    pub(crate) fn mixed(stream: &Arc<Stream>) -> Result<Self, Error> {
        // Allow Tensor Core FP16 operands, retain FP32 reductions.
        const DISALLOW_REDUCED_PRECISION_REDUCTION: c_int = 16;
        Self::with_math(stream, DISALLOW_REDUCED_PRECISION_REDUCTION)
    }

    fn with_math(stream: &Arc<Stream>, math: c_int) -> Result<Self, Error> {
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
            let gemm = symbol(&library, b"cublasSgemmStridedBatched")?;
            let batched = symbol(&library, b"cublasSgemmBatched")?;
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
                gemm,
                batched,
                stream: stream.clone(),
                _workspace: workspace,
                _library: library,
            };
            check(set_stream(handle, stream.cu_stream().cast()))?;
            // Setting the stream resets the workspace. Install fixed storage
            // afterward to avoid cuBLAS allocation nodes during capture.
            check(set_workspace(handle, workspace_ptr, BLAS_WORKSPACE_BYTES))?;
            check(set_pointer_mode(handle, CUBLAS_POINTER_MODE_HOST))?;
            check(set_math_mode(handle, math))?;
            Ok(blas)
        }
    }

    /// Row-major batched C = A B or A Bᵀ. All matrices are tightly packed.
    pub(crate) fn product(
        &self,
        dims: [usize; 4],
        transpose_b: bool,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
    ) -> Result<(), Error> {
        self.product_rows(dims, transpose_b, a, b, out, 0..dims[1])
    }

    fn validate_product(
        &self,
        [batch, m, n, k]: [usize; 4],
        [a, b, out]: [&DeviceBuffer<f32>; 3],
    ) -> Result<(), Error> {
        for (buffer, rows, cols) in [(a, m, k), (b, k, n), (out, m, n)] {
            if !Arc::ptr_eq(buffer.stream(), &self.stream)
                || buffer.len() == 0
                || buffer.len() > i32::MAX as usize
                || batch.checked_mul(rows).and_then(|v| v.checked_mul(cols)) != Some(buffer.len())
            {
                return Err(Error::Invalid("invalid batched product"));
            }
        }
        assert_ne!(out.cu_deviceptr(), a.cu_deviceptr());
        assert_ne!(out.cu_deviceptr(), b.cu_deviceptr());
        Ok(())
    }

    // Keep the full plane strides while selecting the same rows in each batch.
    pub(crate) fn product_rows(
        &self,
        [batch, m, n, k]: [usize; 4],
        transpose_b: bool,
        a: &DeviceBuffer<f32>,
        b: &DeviceBuffer<f32>,
        out: &DeviceBuffer<f32>,
        strip: std::ops::Range<usize>,
    ) -> Result<(), Error> {
        if strip.is_empty() || strip.end > m {
            return Err(Error::Invalid("invalid product rows"));
        }
        self.validate_product([batch, m, n, k], [a, b, out])?;
        self.stream.context().bind_to_thread()?;
        // SAFETY: the complete, disjoint output and both operands have validated
        // strides and share the retained graph stream. Host scalars are consumed
        // at submission. Reverse operands to compute Cᵀ in column-major order.
        unsafe {
            check((self.gemm)(
                self.handle,
                if transpose_b {
                    CUBLAS_OP_T
                } else {
                    CUBLAS_OP_N
                },
                CUBLAS_OP_N,
                n as i32,
                strip.len() as i32,
                k as i32,
                &1.,
                b.cu_deviceptr() as *const f32,
                if transpose_b { k } else { n } as i32,
                (k * n) as i64,
                (a.cu_deviceptr() as *const f32).wrapping_add(strip.start * k),
                k as i32,
                (m * k) as i64,
                &0.,
                (out.cu_deviceptr() as *mut f32).wrapping_add(strip.start * n),
                n as i32,
                (m * n) as i64,
                batch as i32,
            ))
        }
    }

    /// Build tables for row-major X Uᵀ. Sorted offsets must denote complete
    /// nonoverlapping strips in every plane.
    pub(crate) fn prepare_row_batch(
        &self,
        dims: [usize; 4],
        operands: [&DeviceBuffer<f32>; 3],
        rows: usize,
        offsets: &[usize],
    ) -> Result<RowBatch, Error> {
        self.validate_product(dims, operands)?;
        let [channels, height, width, side] = dims;
        let [x, u, y] = operands;
        if rows == 0
            || rows > height
            || offsets.is_empty()
            || offsets.iter().any(|&offset| offset > height - rows)
            || offsets.windows(2).any(|pair| pair[0] + rows > pair[1])
        {
            return Err(Error::Invalid("invalid GEMM strip batch"));
        }
        let table = |buffer: &DeviceBuffer<f32>, stride: usize, step: usize| {
            let mut addresses = Vec::with_capacity(offsets.len() * channels);
            for c in 0..channels {
                for &offset in offsets {
                    let start = c * stride + offset * step;
                    addresses.push(buffer.cu_deviceptr() + (start * size_of::<f32>()) as u64);
                }
            }
            parameter_buffer(&self.stream, &addresses)
        };
        Ok(RowBatch {
            dims,
            rows,
            bases: operands.map(DeviceBuffer::cu_deviceptr),
            weights: table(u, side * width, 0)?,
            input: table(x, height * side, side)?,
            output: table(y, height * width, width)?,
        })
    }

    pub(crate) fn product_table(
        &self,
        batch: &RowBatch,
        operands: [&DeviceBuffer<f32>; 3],
    ) -> Result<(), Error> {
        self.validate_product(batch.dims, operands)?;
        if operands.map(DeviceBuffer::cu_deviceptr) != batch.bases
            || !Arc::ptr_eq(batch.weights.stream(), &self.stream)
        {
            return Err(Error::Invalid("GEMM batch operands changed"));
        }
        let [_, _, width, side] = batch.dims;
        let rows = batch.rows;
        let count = batch.weights.len();
        self.stream.context().bind_to_thread()?;
        // SAFETY: each immutable table was prepared with in-bounds rows,
        // disjoint output and positive i32 matrix extents. Its length is
        // bounded by the input length. Operand addresses, extents and stream
        // still match. The graph owner retains the tables and all buffers.
        unsafe {
            check((self.batched)(
                self.handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                width as i32,
                rows as i32,
                side as i32,
                &1.,
                batch.weights.cu_deviceptr() as *const *const f32,
                side as i32,
                batch.input.cu_deviceptr() as *const *const f32,
                side as i32,
                &0.,
                batch.output.cu_deviceptr() as *const *mut f32,
                width as i32,
                count as i32,
            ))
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

// cuBLAS Ex uses element strides and separate operand and accumulator types.
type StridedEx = unsafe extern "system" fn(
    Handle,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    *const f32,
    *const u16,
    c_int,
    c_int,
    i64,
    *const u16,
    c_int,
    c_int,
    i64,
    *const f32,
    *mut c_void,
    c_int,
    c_int,
    i64,
    c_int,
    c_int,
    c_int,
) -> c_int;

pub(crate) enum MixedOutput<'a> {
    Intermediate(&'a DeviceBuffer<u16>),
    Grid(&'a DeviceBuffer<f32>),
}

impl Blas {
    pub(crate) fn mixed_product(
        &self,
        [batch, m, n, k]: [usize; 4],
        a: &DeviceBuffer<u16>,
        b: &DeviceBuffer<u16>,
        output: MixedOutput<'_>,
    ) -> Result<(), Error> {
        self.stream.context().bind_to_thread()?;
        const HALF: c_int = 2;
        const FLOAT: c_int = 0;
        const COMPUTE_32F: c_int = 68;
        let (address, len, stream, ty, op, ld) = match output {
            MixedOutput::Intermediate(c) => {
                (c.cu_deviceptr(), c.len(), c.stream(), HALF, CUBLAS_OP_T, k)
            }
            MixedOutput::Grid(c) => (c.cu_deviceptr(), c.len(), c.stream(), FLOAT, CUBLAS_OP_N, n),
        };
        for (size, owner, r, s) in [
            (a.len(), a.stream(), m, k),
            (b.len(), b.stream(), k, n),
            (len, stream, m, n),
        ] {
            if size == 0
                || size > i32::MAX as usize
                || !Arc::ptr_eq(owner, &self.stream)
                || batch.checked_mul(r).and_then(|x| x.checked_mul(s)) != Some(size)
            {
                return Err(Error::Invalid("mixed contraction extent"));
            }
        }
        if address == a.cu_deviceptr() || address == b.cu_deviceptr() {
            return Err(Error::Invalid("aliased mixed contraction"));
        }
        // SAFETY: the library outlives the call. Types match the cuBLAS Ex ABI.
        // Checked disjoint destination and complete contiguous operands above.
        // The graph retains all allocations. Host scalars are read at submission.
        unsafe {
            let product: StridedEx = symbol(&self._library, b"cublasGemmStridedBatchedEx")?;
            check(product(
                self.handle,
                op,
                CUBLAS_OP_N,
                n as i32,
                m as i32,
                k as i32,
                &1.,
                b.cu_deviceptr() as *const u16,
                HALF,
                ld as i32,
                (k * n) as i64,
                a.cu_deviceptr() as *const u16,
                HALF,
                k as i32,
                (m * k) as i64,
                &0.,
                address as *mut c_void,
                ty,
                n as i32,
                (m * n) as i64,
                batch as i32,
                COMPUTE_32F,
                -1,
            ))
        }
    }
}
