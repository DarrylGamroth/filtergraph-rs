use crate::{
    Error,
    cublas::Blas,
    driver::{
        DeviceBuffer, Module, Stream, kernel_stream, load_kernels, parameter_buffer,
        write_parameter,
    },
};
use filtergraph_algorithms::{PreparedGemv, PreparedGemvError};
use std::{
    ops::{Deref, DerefMut},
    sync::{Arc, Mutex, MutexGuard},
};

// Owners share CUDA's primary context. cuBLAS destruction synchronizes the
// device and can invalidate another owner's capture, even in thread-local mode.
static CUDA_LIFECYCLE: Mutex<()> = Mutex::new(());

pub(crate) fn lock_lifecycle() -> MutexGuard<'static, ()> {
    CUDA_LIFECYCLE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Own the allocations and handles referenced by a captured graph until its stream is idle.
pub(crate) struct GraphResources<T> {
    stream: Arc<Stream>,
    resources: Option<T>,
}

impl<T> GraphResources<T> {
    pub(crate) fn new(stream: Arc<Stream>, resources: T) -> Self {
        Self {
            stream,
            resources: Some(resources),
        }
    }
}

impl<T> Deref for GraphResources<T> {
    type Target = T;

    fn deref(&self) -> &T {
        self.resources
            .as_ref()
            .expect("resources are present until drop")
    }
}

impl<T> DerefMut for GraphResources<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.resources
            .as_mut()
            .expect("resources are present until drop")
    }
}

impl<T> Drop for GraphResources<T> {
    fn drop(&mut self) {
        let _lifecycle = lock_lifecycle();
        let resources = self.resources.take();
        if self.stream.synchronize().is_ok() {
            drop(resources);
        } else {
            // A submitted kernel or DMA may still reference the allocations.
            std::mem::forget(resources);
        }
    }
}

pub(crate) struct Gpu {
    pub(crate) blas: Blas,
    pub(crate) stream: Arc<Stream>,
    pub(crate) module: Arc<Module>,
}

impl Gpu {
    pub(crate) fn new(device: usize) -> Result<Self, Error> {
        let stream = kernel_stream(device)?;
        let module = load_kernels(&stream)?;
        let blas = Blas::new(&stream)?;
        Ok(Self {
            blas,
            stream,
            module,
        })
    }
}

pub(crate) struct DeviceMatrix {
    values: DeviceBuffer<f32>,
    rows: i32,
    columns: i32,
}

impl DeviceMatrix {
    pub(crate) fn new(stream: &Arc<Stream>, matrix: &PreparedGemv<f32>) -> Result<Self, Error> {
        Self::from_row_major(stream, matrix.rows(), matrix.columns(), matrix.matrix())
    }

    // The caller supplies a validated row-major calibration.
    pub(crate) fn from_row_major(
        stream: &Arc<Stream>,
        rows: usize,
        columns: usize,
        matrix: &[f32],
    ) -> Result<Self, Error> {
        Ok(Self {
            values: parameter_buffer(stream, matrix)?,
            rows: i32::try_from(rows)
                .map_err(|_| Error::Invalid("too many reconstruction outputs"))?,
            columns: i32::try_from(columns)
                .map_err(|_| Error::Invalid("too many reconstruction pixels"))?,
        })
    }

    pub(crate) fn multiply(
        &self,
        blas: &Blas,
        input: &DeviceBuffer<f32>,
        output: &DeviceBuffer<f32>,
    ) -> Result<(), Error> {
        assert_eq!(input.len(), self.columns as usize);
        assert_eq!(output.len(), self.rows as usize);
        assert_ne!(input.cu_deviceptr(), output.cu_deviceptr());
        assert!(Arc::ptr_eq(blas.stream(), self.values.stream()));
        assert!(Arc::ptr_eq(blas.stream(), input.stream()));
        assert!(Arc::ptr_eq(blas.stream(), output.stream()));
        // DeviceBuffer owns a complete allocation, so distinct bases establish
        // disjointness. These buffers belong to the GPU stream, and replay retains
        // them until every launch using them completes.
        unsafe {
            blas.gemv(
                self.rows,
                self.columns,
                self.values.cu_deviceptr(),
                input.cu_deviceptr(),
                output.cu_deviceptr(),
            )
        }
    }

    pub(crate) fn multiply_group(
        &self,
        blas: &Blas,
        [input, columns]: [u64; 2],
        [output, rows]: [u64; 2],
    ) -> Result<(), Error> {
        if columns != self.columns as u64
            || rows != self.rows as u64
            || input == output
            || self.values.stream().context().cu_ctx() != blas.stream().context().cu_ctx()
        {
            return Err(Error::Invalid("incompatible grouped GEMV operands"));
        }
        // SAFETY: Group capture binds only whole, fixed-sized FP32 ports
        // retained in the checked CUDA context. The group owns the handle and
        // serializes submissions through completion.
        unsafe {
            blas.gemv(
                self.rows,
                self.columns,
                self.values.cu_deviceptr(),
                input,
                output,
            )
        }
    }

    pub(crate) fn replace(&self, values: &[f32]) -> Result<(), Error> {
        if values.len() != self.values.len() {
            return Err(PreparedGemvError::MatrixExtent.into());
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(PreparedGemvError::NonFiniteMatrix.into());
        }
        write_parameter(&self.values, values)
    }
}
