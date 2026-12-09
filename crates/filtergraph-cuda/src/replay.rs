use crate::{DeviceMatrix, Error, Gpu, pyramid::Pyramid};
use cudarc::driver::{
    CudaContext, CudaGraph, CudaSlice, DevicePtr, DevicePtrMut, DeviceRepr, PinnedHostSlice,
    ValidAsZeroBits, result, sys,
};
use filtergraph_algorithms::{PYRAMID_PUPIL_COUNT, PreparedGemv, PyramidPixelImagePlan};
use std::{
    mem::ManuallyDrop,
    sync::{Arc, Mutex, MutexGuard},
};

#[cfg(feature = "device-buffers")]
pub mod device;

// Owners share CUDA's primary context. cuBLAS destruction synchronizes the
// device and can invalidate another owner's capture, even in thread-local mode.
static CUDA_LIFECYCLE: Mutex<()> = Mutex::new(());

fn lock_lifecycle() -> MutexGuard<'static, ()> {
    CUDA_LIFECYCLE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn pinned<T: DeviceRepr + ValidAsZeroBits>(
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

struct Staging {
    image: PinnedHostSlice<f32>,
    pixels: PinnedHostSlice<f32>,
    mean: PinnedHostSlice<f32>,
    reconstructed: PinnedHostSlice<f32>,
    status: PinnedHostSlice<i32>,
}

struct Pipeline {
    gpu: Gpu,
    pyramid: Pyramid,
    reconstructor: DeviceMatrix,
    image: CudaSlice<f32>,
    reconstructed: CudaSlice<f32>,
    status: CudaSlice<i32>,
}

impl Pipeline {
    fn new(
        device: usize,
        pupil: &PyramidPixelImagePlan<f32>,
        reconstructor: &PreparedGemv<f32>,
    ) -> Result<Self, Error> {
        let image_len = pupil.pupil_regions().image_extent();
        // Device gather indices and vector extents use 32 bits. Reserve room for
        // the final stride of the kernel loop, and match the F32 ndarray byte limit.
        let max_elements = u32::MAX as usize / size_of::<f32>();
        if image_len > max_elements
            || pupil.normalization().pupil_pixel_count() > max_elements / PYRAMID_PUPIL_COUNT
            || reconstructor.matrix().len() > max_elements
        {
            return Err(Error::Invalid(
                "prepared extent exceeds the FP32 ndarray limit",
            ));
        }
        if reconstructor.columns() != pupil.normalization().output_pixel_count() {
            return Err(Error::Invalid(
                "reconstructor columns must match selected pupil pixels",
            ));
        }
        let gpu = Gpu::new(device)?;
        let mut pipeline = Self {
            image: gpu.stream.alloc_zeros(image_len)?,
            status: gpu.stream.alloc_zeros(1)?,
            reconstructed: gpu.stream.alloc_zeros(reconstructor.rows())?,
            pyramid: Pyramid::new(&gpu, pupil)?,
            reconstructor: DeviceMatrix::new(&gpu, reconstructor)?,
            gpu,
        };
        pipeline.enqueue()?;
        pipeline.gpu.stream.synchronize()?;
        Ok(pipeline)
    }

    fn enqueue(&mut self) -> Result<(), Error> {
        self.pyramid
            .enqueue(&self.gpu, &self.image, &mut self.status)?;
        self.reconstructor
            .multiply(&self.gpu, &self.pyramid.pixels, &mut self.reconstructed)
    }

    fn capture(&mut self, staging: &mut Staging) -> Result<CudaGraph, Error> {
        // Pinning and host access synchronization are complete before capture.
        let image = staging.image.as_slice()?;
        let pixels = staging.pixels.as_mut_slice()?;
        let mean = staging.mean.as_mut_slice()?;
        let reconstructed = staging.reconstructed.as_mut_slice()?;
        let status = staging.status.as_mut_slice()?;
        let stream = Arc::clone(&self.gpu.stream);
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let captured = (|| -> Result<(), Error> {
            let raw = stream.cu_stream();
            // All pointers reference private, fixed-size storage that outlives the graph.
            // Replay synchronizes the stream before permitting host access.
            unsafe {
                result::memcpy_htod_async(self.image.device_ptr_mut(&stream).0, image, raw)?;
                self.enqueue()?;
                result::memcpy_dtoh_async(pixels, self.pyramid.pixels.device_ptr(&stream).0, raw)?;
                result::memcpy_dtoh_async(mean, self.pyramid.mean.device_ptr(&stream).0, raw)?;
                result::memcpy_dtoh_async(
                    reconstructed,
                    self.reconstructed.device_ptr(&stream).0,
                    raw,
                )?;
                result::memcpy_dtoh_async(status, self.status.device_ptr(&stream).0, raw)?;
            }
            Ok(())
        })();
        // CUDA requires end_capture even when one of the captured operations failed.
        let graph = stream.end_capture(sys::CUgraphInstantiate_flags(0));
        captured?;
        graph?.ok_or(Error::Invalid("empty CUDA graph"))
    }
}

struct Prepared {
    // Drop the executable before its module, BLAS handle, and referenced allocations.
    graph: CudaGraph,
    pipeline: Pipeline,
    staging: Staging,
}

impl Prepared {
    fn launch(&self) -> Result<(), Error> {
        self.graph.launch()?;
        self.pipeline.gpu.stream.synchronize()?;
        Ok(())
    }

    fn process(
        &mut self,
        image: &[f32],
        pixels: &mut [f32],
        mean: &mut f32,
        reconstructed: &mut [f32],
    ) -> Result<(), Error> {
        let image_extent = self.staging.image.len();
        if image.len() < image_extent
            || pixels.len() != self.staging.pixels.len()
            || reconstructed.len() != self.staging.reconstructed.len()
        {
            return Err(Error::Invalid(
                "frame buffer extent differs from the prepared chain",
            ));
        }
        self.staging
            .image
            .as_mut_slice()?
            .copy_from_slice(&image[..image_extent]);
        self.launch()?;
        if self.staging.status.as_slice()?[0] != 0 {
            return Err(Error::InvalidPupil);
        }
        let output = self.staging.reconstructed.as_slice()?;
        if output.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFiniteReconstruction);
        }
        let selected = self.staging.pixels.as_slice()?;
        let intensity = self.staging.mean.as_slice()?[0];
        pixels.copy_from_slice(selected);
        *mean = intensity;
        reconstructed.copy_from_slice(output);
        Ok(())
    }
}

/// Prepared FP32 pyramid pupil image and dense pupil reconstructor, with one frame in flight.
///
/// Geometry and row-major calibration are fixed at preparation. Processing waits for
/// GPU completion and publishes the three caller outputs together on success.
pub struct PyramidPupilReconstruction {
    prepared: ManuallyDrop<Prepared>,
    faulted: bool,
}

impl PyramidPupilReconstruction {
    /// Compile kernels and prepare a CUDA Graph on the given device ordinal.
    /// The reconstructor has one column per selected pixel across all four pupils.
    /// Other CUDA libraries sharing the primary context must coordinate device-wide
    /// synchronization with graph preparation.
    pub fn new(
        device: usize,
        pupil: &PyramidPixelImagePlan<f32>,
        reconstructor: &PreparedGemv<f32>,
    ) -> Result<Self, Error> {
        let lifecycle = lock_lifecycle();
        let mut pipeline = Pipeline::new(device, pupil, reconstructor)?;
        let ctx = pipeline.gpu.stream.context();
        let mut staging = Staging {
            image: pinned(ctx, pipeline.image.len())?,
            pixels: pinned(ctx, pipeline.pyramid.pixels.len())?,
            mean: pinned(ctx, 1)?,
            reconstructed: pinned(ctx, reconstructor.rows())?,
            status: pinned(ctx, 1)?,
        };
        let graph = pipeline.capture(&mut staging)?;
        drop(lifecycle);
        let mut chain = Self {
            prepared: ManuallyDrop::new(Prepared {
                graph,
                pipeline,
                staging,
            }),
            faulted: false,
        };
        chain.prepared.graph.upload()?;
        chain.prepared.launch()?;
        chain.reset()?;
        Ok(chain)
    }

    /// Process a row-major calibrated image. Selected pixels are pupil-major,
    /// ordered by row and then column within each pupil. The mean includes all
    /// four pupil regions, including masked pixels.
    ///
    /// A successful normalization commits its gain even if the subsequent
    /// reconstruction overflows. On any error, all caller outputs hold their values.
    pub fn process(
        &mut self,
        image: &[f32],
        pixels: &mut [f32],
        mean: &mut f32,
        reconstructed: &mut [f32],
    ) -> Result<(), Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        let result = self.prepared.process(image, pixels, mean, reconstructed);
        self.faulted = matches!(result, Err(Error::Driver(_)));
        result
    }

    /// Restore the zero previous-frame gain. Driver faults require a fresh instance.
    pub fn reset(&mut self) -> Result<(), Error> {
        if self.faulted {
            return Err(Error::Faulted);
        }
        self.faulted = true;
        let pipeline = &mut self.prepared.pipeline;
        pipeline.pyramid.reset(&pipeline.gpu)?;
        pipeline.gpu.stream.synchronize()?;
        self.faulted = false;
        Ok(())
    }
}

impl Drop for PyramidPupilReconstruction {
    fn drop(&mut self) {
        let _lifecycle = lock_lifecycle();
        // A graph can still reference pinned memory after a launch error. If CUDA
        // cannot establish quiescence, retain the allocations for the process lifetime.
        if self.prepared.pipeline.gpu.stream.synchronize().is_ok() {
            // This is the sole drop of the retained resources, after all DMA is complete.
            unsafe { ManuallyDrop::drop(&mut self.prepared) };
        }
    }
}
