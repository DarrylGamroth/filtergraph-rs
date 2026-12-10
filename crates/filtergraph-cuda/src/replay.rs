use crate::{
    DeviceMatrix, Error, Gpu,
    driver::{
        DeviceBuffer, Graph, PinnedHostBuffer, capture, memcpy_dtoh_async, memcpy_htod_async,
        pinned,
    },
    gpu::{GraphResources, lock_lifecycle},
    pyramid::Pyramid,
};
use filtergraph_algorithms::{PYRAMID_PUPIL_COUNT, PreparedGemv, PyramidPixelImagePlan};
use std::sync::Arc;

#[cfg(feature = "device-buffers")]
pub mod device;

struct Staging {
    image: PinnedHostBuffer<f32>,
    pixels: PinnedHostBuffer<f32>,
    mean: PinnedHostBuffer<f32>,
    reconstructed: PinnedHostBuffer<f32>,
    status: PinnedHostBuffer<i32>,
}

struct Pipeline {
    gpu: Gpu,
    pyramid: Pyramid,
    reconstructor: DeviceMatrix,
    image: DeviceBuffer<f32>,
    reconstructed: DeviceBuffer<f32>,
    status: DeviceBuffer<i32>,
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
            image: DeviceBuffer::zeroed(&gpu.stream, image_len)?,
            status: DeviceBuffer::zeroed(&gpu.stream, 1)?,
            reconstructed: DeviceBuffer::zeroed(&gpu.stream, reconstructor.rows())?,
            pyramid: Pyramid::new(&gpu, pupil)?,
            reconstructor: DeviceMatrix::new(&gpu.stream, reconstructor)?,
            gpu,
        };
        let warmup = pipeline.enqueue();
        if let Err(error) = pipeline.gpu.stream.synchronize() {
            // Even a partial enqueue can reference the module, cuBLAS workspace and buffers.
            // Keep them alive if the driver cannot establish completion during preparation.
            std::mem::forget(pipeline);
            return Err(error.into());
        }
        warmup?;
        Ok(pipeline)
    }

    fn enqueue(&mut self) -> Result<(), Error> {
        self.pyramid
            .enqueue(&self.gpu, &self.image, &mut self.status)?;
        self.reconstructor
            .multiply(&self.gpu.blas, &self.pyramid.pixels, &self.reconstructed)
    }

    fn capture(&mut self, staging: &mut Staging) -> Result<Graph, Error> {
        let stream = Arc::clone(&self.gpu.stream);
        capture(&stream, || {
            // All pointers reference private, fixed-size storage that outlives the graph.
            // Replay synchronizes the stream before permitting host access.
            unsafe {
                memcpy_htod_async(
                    self.image.cu_deviceptr(),
                    staging.image.as_ptr(),
                    staging.image.len(),
                    &stream,
                )?;
                self.enqueue()?;
                memcpy_dtoh_async(
                    staging.pixels.as_mut_ptr(),
                    self.pyramid.pixels.cu_deviceptr(),
                    staging.pixels.len(),
                    &stream,
                )?;
                memcpy_dtoh_async(
                    staging.mean.as_mut_ptr(),
                    self.pyramid.mean.cu_deviceptr(),
                    staging.mean.len(),
                    &stream,
                )?;
                memcpy_dtoh_async(
                    staging.reconstructed.as_mut_ptr(),
                    self.reconstructed.cu_deviceptr(),
                    staging.reconstructed.len(),
                    &stream,
                )?;
                memcpy_dtoh_async(
                    staging.status.as_mut_ptr(),
                    self.status.cu_deviceptr(),
                    staging.status.len(),
                    &stream,
                )?;
            }
            Ok(())
        })
    }
}

struct Prepared {
    // Drop the executable before its module, BLAS handle, and referenced allocations.
    graph: Graph,
    pipeline: Pipeline,
    staging: Staging,
}

impl Prepared {
    fn launch(&self) -> Result<(), Error> {
        // SAFETY: The pipeline and pinned staging referenced by the graph belong to Prepared.
        unsafe { self.graph.launch() }?;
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
            .as_mut_slice()
            .copy_from_slice(&image[..image_extent]);
        self.launch()?;
        if self.staging.status.as_slice()[0] != 0 {
            return Err(Error::InvalidPupil);
        }
        let output = self.staging.reconstructed.as_slice();
        if output.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFiniteReconstruction);
        }
        let selected = self.staging.pixels.as_slice();
        let intensity = self.staging.mean.as_slice()[0];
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
    prepared: GraphResources<Prepared>,
    faulted: bool,
}

impl PyramidPupilReconstruction {
    /// Load kernels and prepare a CUDA Graph on the given device ordinal.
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
            prepared: GraphResources::new(
                pipeline.gpu.stream.clone(),
                Prepared {
                    graph,
                    pipeline,
                    staging,
                },
            ),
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
        pipeline.pyramid.reset()?;
        pipeline.gpu.stream.synchronize()?;
        self.faulted = false;
        Ok(())
    }
}
