use cudarc::driver::PinnedHostSlice;
use cudarc::{
    cublas::{self, CudaBlas, Gemv, GemvConfig, result::CublasError},
    driver::{
        self, CudaContext, CudaModule, CudaSlice, CudaStream, DevicePtrMut, DeviceRepr,
        DriverError, ValidAsZeroBits,
    },
    nvrtc::{self, CompileError, CompileOptions},
};
use filtergraph_algorithms::PreparedGemv;
use std::sync::{Arc, Mutex, MutexGuard};

const BLAS_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;

/// Preparation, execution and sample errors.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(&'static str),
    #[error("missing CUDA library: {0}")]
    MissingLibrary(&'static str),
    #[error("incompatible CUDA driver or CUDA 13 library")]
    IncompatibleRuntime,
    #[error("pyramid normalization rejected the sample")]
    InvalidPupil,
    #[error("dense reconstruction produced a nonfinite output")]
    NonFiniteReconstruction,
    #[error("CUDA execution failed previously; prepare a new chain")]
    Faulted,
    #[error("CUDA driver: {0}")]
    Driver(#[from] DriverError),
    #[error("cuBLAS: {0}")]
    Blas(#[from] CublasError),
    #[error("CUDA compilation: {0}")]
    Compile(#[from] CompileError),
}

// Owners share CUDA's primary context. cuBLAS destruction synchronizes the
// device and can invalidate another owner's capture, even in thread-local mode.
static CUDA_LIFECYCLE: Mutex<()> = Mutex::new(());

pub(crate) fn lock_lifecycle() -> MutexGuard<'static, ()> {
    CUDA_LIFECYCLE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub(crate) fn pinned<T: DeviceRepr + ValidAsZeroBits>(
    ctx: &Arc<CudaContext>,
    count: usize,
) -> Result<PinnedHostSlice<T>, Error> {
    // Zero-initialize the allocation before forming any host slice.
    unsafe {
        let mut buffer = ctx.alloc_pinned_with_flags::<T>(count, 0)?;
        buffer.as_mut_ptr()?.write_bytes(0, count);
        Ok(buffer)
    }
}

pub(crate) fn kernel_stream(device: usize) -> Result<Arc<CudaStream>, Error> {
    // cudarc also searches older sonames. Check the loaded ABI before using
    // version-specific entry points. All output pointers refer to local integers.
    unsafe {
        if !driver::sys::is_culib_present() {
            return Err(Error::MissingLibrary("CUDA driver"));
        }
        if !nvrtc::sys::is_culib_present() {
            return Err(Error::MissingLibrary("NVRTC"));
        }
        let mut driver_version = 0;
        let (mut nvrtc_major, mut nvrtc_minor) = (0, 0);
        driver::sys::cuDriverGetVersion(&mut driver_version).result()?;
        nvrtc::sys::nvrtcVersion(&mut nvrtc_major, &mut nvrtc_minor)
            .result()
            .map_err(|_| Error::IncompatibleRuntime)?;
        if driver_version < 13000 || nvrtc_major != 13 {
            return Err(Error::IncompatibleRuntime);
        }
    }
    i32::try_from(device).map_err(|_| Error::Invalid("invalid CUDA device ordinal"))?;
    let ctx = CudaContext::new(device)?;
    // The graph owner retains every allocation and uses only its private stream.
    unsafe { ctx.disable_event_tracking() };
    Ok(ctx.new_stream()?)
}

pub(crate) fn compile_module(stream: &CudaStream, source: &str) -> Result<Arc<CudaModule>, Error> {
    let ctx = stream.context();
    let (major, minor) = ctx.compute_capability()?;
    let ptx = nvrtc::compile_ptx_with_opts(
        source,
        CompileOptions {
            options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
            fmad: Some(false),
            ..Default::default()
        },
    )?;
    Ok(ctx.load_module(ptx)?)
}

// Parameter uploads happen outside capture. CUDA may still be reading an
// asynchronous H2D source when the enqueue returns, even for pageable memory.
pub(crate) fn write_parameter<T: DeviceRepr + ValidAsZeroBits + Copy>(
    dst: &mut CudaSlice<T>,
    values: &[T],
) -> Result<(), Error> {
    if values.len() != dst.len() {
        return Err(Error::Invalid(
            "parameter extent differs from its device allocation",
        ));
    }
    let stream = dst.stream().clone();
    let mut staging = pinned(stream.context(), values.len())?;
    staging.as_mut_slice()?.copy_from_slice(values);
    let copy = stream.memcpy_htod(&staging, dst);
    if let Err(error) = stream.synchronize() {
        // An unconfirmed transfer can still reference this allocation.
        std::mem::forget(staging);
        return Err(error.into());
    }
    Ok(copy?)
}

pub(crate) fn parameter_buffer<T: DeviceRepr + ValidAsZeroBits + Copy>(
    stream: &Arc<CudaStream>,
    values: &[T],
) -> Result<CudaSlice<T>, Error> {
    let mut dst = stream.alloc_zeros(values.len())?;
    if let Err(error) = write_parameter(&mut dst, values) {
        if stream.synchronize().is_err() {
            std::mem::forget(dst);
        }
        return Err(error);
    }
    Ok(dst)
}

pub(crate) struct Gpu {
    blas: CudaBlas,
    // The handle and captured operations reference this storage.
    _blas_workspace: CudaSlice<u8>,
    pub(crate) stream: Arc<CudaStream>,
    pub(crate) module: Arc<CudaModule>,
}

impl Gpu {
    pub(crate) fn new(device: usize) -> Result<Self, Error> {
        let stream = kernel_stream(device)?;
        // cudarc can also load an older soname. Check the cuBLAS ABI before use.
        unsafe {
            if !cublas::sys::is_culib_present() {
                return Err(Error::MissingLibrary("cuBLAS"));
            }
            let mut major = 0;
            cublas::sys::cublasGetProperty(
                cublas::sys::libraryPropertyType::MAJOR_VERSION,
                &mut major,
            )
            .result()?;
            if major != 13 {
                return Err(Error::IncompatibleRuntime);
            }
        }
        let module = compile_module(&stream, include_str!("pyramid.cu"))?;
        let blas = CudaBlas::new(stream.clone())?;
        let mut workspace = stream.alloc_zeros::<u8>(BLAS_WORKSPACE_BYTES)?;
        let (ptr, guard) = workspace.device_ptr_mut(&stream);
        // Set a fixed workspace before capture to avoid cuBLAS graph memory nodes.
        unsafe {
            cublas::sys::cublasSetWorkspace_v2(*blas.handle(), ptr as _, BLAS_WORKSPACE_BYTES)
                .result()?;
            cublas::sys::cublasSetMathMode(
                *blas.handle(),
                cublas::sys::cublasMath_t::CUBLAS_PEDANTIC_MATH,
            )
            .result()?;
        }
        drop(guard);
        Ok(Self {
            stream,
            module,
            blas,
            _blas_workspace: workspace,
        })
    }
}

pub(crate) struct DeviceMatrix {
    values: CudaSlice<f32>,
    rows: i32,
    columns: i32,
}

impl DeviceMatrix {
    pub(crate) fn new(gpu: &Gpu, matrix: &PreparedGemv<f32>) -> Result<Self, Error> {
        Ok(Self {
            values: parameter_buffer(&gpu.stream, matrix.matrix())?,
            rows: i32::try_from(matrix.rows())
                .map_err(|_| Error::Invalid("too many reconstruction outputs"))?,
            columns: i32::try_from(matrix.columns())
                .map_err(|_| Error::Invalid("too many reconstruction pixels"))?,
        })
    }

    pub(crate) fn multiply(
        &self,
        gpu: &Gpu,
        input: &CudaSlice<f32>,
        output: &mut CudaSlice<f32>,
    ) -> Result<(), Error> {
        // cuBLAS sees a column-major transpose of the row-major calibration.
        // The checked dimensions and unit strides cover exactly these slices.
        assert_eq!(input.len(), self.columns as usize);
        assert_eq!(output.len(), self.rows as usize);
        let cfg = GemvConfig {
            trans: cublas::sys::cublasOperation_t::CUBLAS_OP_T,
            m: self.columns,
            n: self.rows,
            lda: self.columns,
            incx: 1,
            incy: 1,
            alpha: 1.0,
            beta: 0.0,
        };
        unsafe { gpu.blas.gemv(cfg, &self.values, input, output) }?;
        Ok(())
    }
}
