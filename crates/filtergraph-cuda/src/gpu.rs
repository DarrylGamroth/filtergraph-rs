use cudarc::{
    cublas::{self, CudaBlas, Gemv, GemvConfig, result::CublasError},
    driver::{self, CudaContext, CudaModule, CudaSlice, CudaStream, DevicePtrMut, DriverError},
    nvrtc::{self, CompileError, CompileOptions},
};
use filtergraph_algorithms::PreparedGemv;
use std::sync::Arc;

const BLAS_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;

/// Preparation, execution and sample errors.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(&'static str),
    #[error("missing CUDA library: {0}")]
    MissingLibrary(&'static str),
    #[error("CUDA 13 requires a compatible driver and version 13 of cuBLAS and NVRTC")]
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

fn check_libraries() -> Result<(), Error> {
    // cudarc also searches older sonames. Check the loaded ABI before using
    // version-specific entry points. All output pointers refer to local integers.
    unsafe {
        if !driver::sys::is_culib_present() {
            return Err(Error::MissingLibrary("CUDA driver"));
        }
        if !nvrtc::sys::is_culib_present() {
            return Err(Error::MissingLibrary("NVRTC"));
        }
        if !cublas::sys::is_culib_present() {
            return Err(Error::MissingLibrary("cuBLAS"));
        }
        let mut driver_version = 0;
        let (mut nvrtc_major, mut nvrtc_minor) = (0, 0);
        let mut blas_major = 0;
        driver::sys::cuDriverGetVersion(&mut driver_version).result()?;
        cublas::sys::cublasGetProperty(
            cublas::sys::libraryPropertyType::MAJOR_VERSION,
            &mut blas_major,
        )
        .result()?;
        nvrtc::sys::nvrtcVersion(&mut nvrtc_major, &mut nvrtc_minor)
            .result()
            .map_err(|_| Error::IncompatibleRuntime)?;
        if driver_version < 13000 || blas_major != 13 || nvrtc_major != 13 {
            return Err(Error::IncompatibleRuntime);
        }
    }
    Ok(())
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
        check_libraries()?;
        i32::try_from(device).map_err(|_| Error::Invalid("invalid CUDA device ordinal"))?;
        let ctx = CudaContext::new(device)?;
        // Every allocation, copy, GEMV and graph launch uses this owner's one stream.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let (major, minor) = ctx.compute_capability()?;
        let ptx = nvrtc::compile_ptx_with_opts(
            include_str!("pyramid.cu"),
            CompileOptions {
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                fmad: Some(false),
                ..Default::default()
            },
        )?;
        let module = ctx.load_module(ptx)?;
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
            values: gpu.stream.clone_htod(matrix.matrix())?,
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
