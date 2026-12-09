use cudarc::driver::{CudaFunction, CudaSlice, DeviceRepr, LaunchConfig, PushKernelArg};

use crate::{Error, Gpu};

use filtergraph_algorithms::{PYRAMID_PUPIL_COUNT, PyramidPixelImagePlan};

const THREADS: u32 = 256;

fn pupil_indices(plan: &PyramidPixelImagePlan<f32>) -> (Vec<u32>, Vec<u32>) {
    let regions = plan.pupil_regions();
    let mask = plan.normalization().mask();
    let (_, columns) = regions.region_size();
    let mut full = Vec::with_capacity(PYRAMID_PUPIL_COUNT * mask.len());
    let mut selected = Vec::with_capacity(plan.normalization().output_pixel_count());
    for &(row, column) in regions.origins() {
        let start = regions.first_pixel() + row * regions.row_stride() + column;
        for (offset, &include) in mask.iter().enumerate() {
            let index = start + (offset / columns) * regions.row_stride() + offset % columns;
            full.push(index as u32);
            if include {
                selected.push(index as u32);
            }
        }
    }
    (full, selected)
}

pub(crate) struct Pyramid {
    normalize: CudaFunction,
    image_len: usize,
    mean_scale: f32,
    full: CudaSlice<u32>,
    selected: CudaSlice<u32>,
    previous_gain: CudaSlice<f32>,
    pub(crate) pixels: CudaSlice<f32>,
    pub(crate) mean: CudaSlice<f32>,
}

impl Pyramid {
    pub(crate) fn new(gpu: &Gpu, plan: &PyramidPixelImagePlan<f32>) -> Result<Self, Error> {
        let image_len = plan.pupil_regions().image_extent();
        let (full, selected) = pupil_indices(plan);
        let pyramid = Self {
            normalize: gpu.module.load_function("normalize_pyramid_pupils")?,
            image_len,
            mean_scale: plan.normalization().mean_pupil_intensity_scale(),
            full: crate::gpu::parameter_buffer(&gpu.stream, &full)?,
            selected: crate::gpu::parameter_buffer(&gpu.stream, &selected)?,
            previous_gain: gpu.stream.alloc_zeros(1)?,
            pixels: gpu.stream.alloc_zeros(selected.len())?,
            mean: gpu.stream.alloc_zeros(1)?,
        };
        gpu.stream.synchronize()?;
        Ok(pyramid)
    }

    pub(crate) fn enqueue(
        &mut self,
        gpu: &Gpu,
        image: &CudaSlice<f32>,
        status: &mut CudaSlice<i32>,
    ) -> Result<(), Error> {
        if image.len() != self.image_len || status.len() != 1 {
            return Err(Error::Invalid(
                "pupil kernel input or status extent differs from preparation",
            ));
        }
        self.enqueue_image(gpu, image, 0, status)
    }

    #[cfg(feature = "device-buffers")]
    pub(crate) fn enqueue_device(
        &mut self,
        gpu: &Gpu,
        ports: &CudaSlice<u64>,
        status: &mut CudaSlice<i32>,
    ) -> Result<(), Error> {
        self.enqueue_image(gpu, ports, 1, status)
    }

    fn enqueue_image<T: DeviceRepr>(
        &mut self,
        gpu: &Gpu,
        image: &CudaSlice<T>,
        indirect: i32,
        status: &mut CudaSlice<i32>,
    ) -> Result<(), Error> {
        let full_len = self.full.len() as u32;
        let selected_len = self.selected.len() as u32;
        // The indices are within the validated image extent. Each output matches the
        // kernel's indexing, and the buffers belong to the same retained stream.
        unsafe {
            gpu.stream
                .launch_builder(&self.normalize)
                .arg(image)
                .arg(&indirect)
                .arg(&self.full)
                .arg(&full_len)
                .arg(&self.selected)
                .arg(&selected_len)
                .arg(&self.mean_scale)
                .arg(&mut self.previous_gain)
                .arg(&mut self.pixels)
                .arg(&mut self.mean)
                .arg(status)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    pub(crate) fn reset(&mut self, gpu: &Gpu) -> Result<(), Error> {
        gpu.stream.memset_zeros(&mut self.previous_gain)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use filtergraph_algorithms::{PyramidPixelPlan, RegionExtractionPlan};

    #[test]
    fn pupil_indices_respect_detector_stride_and_first_pixel() {
        let regions = RegionExtractionPlan::with_layout(
            (2, 5),
            &[(1, 3), (0, 2), (1, 0), (0, 0)],
            (1, 2),
            7,
            1,
        )
        .unwrap();
        let plan =
            PyramidPixelImagePlan::new(regions, PyramidPixelPlan::new(vec![false, true]).unwrap())
                .unwrap();
        let (full, selected) = pupil_indices(&plan);
        assert_eq!(full, [11, 12, 3, 4, 8, 9, 1, 2]);
        assert_eq!(selected, [12, 4, 9, 2]);
    }
}
