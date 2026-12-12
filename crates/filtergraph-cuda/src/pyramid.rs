use crate::{
    Error, Gpu,
    driver::{DeviceBuffer, Function, kernel_arg, kernel_slice, parameter_buffer},
};
use cuda_core::launch_kernel_on_stream;
use filtergraph_algorithms::{PYRAMID_PUPIL_COUNT, PyramidPixelError, PyramidPixelImagePlan};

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
    normalize: Function,
    #[cfg(feature = "device-buffers")]
    normalize_device: Function,
    image_len: usize,
    mean_scale: f32,
    parallel_sum: u32,
    minimum_mean: f32,
    full: DeviceBuffer<u32>,
    selected: DeviceBuffer<u32>,
    previous_gain: DeviceBuffer<f32>,
    pub(crate) pixels: DeviceBuffer<f32>,
    pub(crate) mean: DeviceBuffer<f32>,
}

impl Pyramid {
    pub(crate) fn new(gpu: &Gpu, plan: &PyramidPixelImagePlan<f32>) -> Result<Self, Error> {
        let image_len = plan.pupil_regions().image_extent();
        let (full, selected) = pupil_indices(plan);
        let pyramid = Self {
            normalize: gpu.module.load_function("normalize_pyramid_pupils")?,
            #[cfg(feature = "device-buffers")]
            normalize_device: gpu
                .module
                .load_function("normalize_device_pyramid_pupils")?,
            image_len,
            mean_scale: plan.normalization().mean_pupil_intensity_scale(),
            parallel_sum: u32::from(plan.parallel_sum()),
            minimum_mean: plan
                .minimum_mean_pupil_intensity()
                .unwrap_or(f32::NEG_INFINITY),
            full: parameter_buffer(&gpu.stream, &full)?,
            selected: parameter_buffer(&gpu.stream, &selected)?,
            previous_gain: DeviceBuffer::zeroed(&gpu.stream, 1)?,
            pixels: DeviceBuffer::zeroed(&gpu.stream, selected.len())?,
            mean: DeviceBuffer::zeroed(&gpu.stream, 1)?,
        };
        gpu.stream.synchronize()?;
        Ok(pyramid)
    }

    pub(crate) fn enqueue(
        &mut self,
        gpu: &Gpu,
        image: &DeviceBuffer<f32>,
        status: &mut DeviceBuffer<i32>,
    ) -> Result<(), Error> {
        if image.len() != self.image_len || status.len() != 1 {
            return Err(Error::Invalid(
                "pupil kernel input or status extent differs from preparation",
            ));
        }
        self.enqueue_image(gpu, &self.normalize, image, false, status)
    }

    #[cfg(feature = "device-buffers")]
    pub(crate) fn enqueue_device(
        &mut self,
        gpu: &Gpu,
        ports: &DeviceBuffer<u64>,
        status: &mut DeviceBuffer<i32>,
    ) -> Result<(), Error> {
        self.enqueue_image(gpu, &self.normalize_device, ports, true, status)
    }

    fn enqueue_image<T: Copy>(
        &self,
        gpu: &Gpu,
        function: &Function,
        input: &DeviceBuffer<T>,
        indirect: bool,
        status: &mut DeviceBuffer<i32>,
    ) -> Result<(), Error> {
        let input = kernel_slice::<T>(input.cu_deviceptr(), input.len() as u64);
        let full = kernel_slice::<u32>(self.full.cu_deviceptr(), self.full.len() as u64);
        let selected =
            kernel_slice::<u32>(self.selected.cu_deviceptr(), self.selected.len() as u64);
        let gain = kernel_slice::<f32>(self.previous_gain.cu_deviceptr(), 1);
        let pixels = kernel_slice::<f32>(self.pixels.cu_deviceptr(), self.pixels.len() as u64);
        let mean = kernel_slice::<f32>(self.mean.cu_deviceptr(), 1);
        let status = kernel_slice::<i32>(status.cu_deviceptr(), 1);
        // Only the indirect kernel needs the separately prepared image extent.
        let image_len = self.image_len as u64;
        let mut arguments = [
            kernel_arg(&image_len),
            kernel_arg(&input[0]),
            kernel_arg(&input[1]),
            kernel_arg(&full[0]),
            kernel_arg(&full[1]),
            kernel_arg(&selected[0]),
            kernel_arg(&selected[1]),
            kernel_arg(&self.mean_scale),
            kernel_arg(&self.parallel_sum),
            kernel_arg(&self.minimum_mean),
            kernel_arg(&gain[0]),
            kernel_arg(&gain[1]),
            kernel_arg(&pixels[0]),
            kernel_arg(&pixels[1]),
            kernel_arg(&mean[0]),
            kernel_arg(&mean[1]),
            kernel_arg(&status[0]),
            kernel_arg(&status[1]),
        ];
        // One block preserves the reduction and strided output ownership.
        // Each ABI slice covers retained storage in the capture stream's context.
        unsafe {
            launch_kernel_on_stream(
                function,
                (1, 1, 1),
                (THREADS, 1, 1),
                0,
                &gpu.stream,
                &mut arguments[usize::from(!indirect)..],
            )?;
        }
        Ok(())
    }

    pub(crate) fn check_status(&self, status: i32) -> Result<(), Error> {
        // The normalization kernels encode the full pupil index as 6 + index
        // and the selected output index as -1 - index.
        match status {
            0 => Ok(()),
            1 => Err(Error::InvalidPupil),
            2 => Err(Error::NonFiniteReconstruction),
            3 => Err(PyramidPixelError::InsufficientFlux.into()),
            4 => Err(PyramidPixelError::NonFiniteMean.into()),
            5 => Err(PyramidPixelError::NonFiniteNormalizationGain.into()),
            6.. => {
                let index = (status - 6) as usize;
                let pupil_pixels = self.full.len() / PYRAMID_PUPIL_COUNT;
                Err(PyramidPixelError::NonFiniteInput {
                    pupil: index / pupil_pixels,
                    pixel: index % pupil_pixels,
                }
                .into())
            }
            ..=-1 => Err(PyramidPixelError::NonFiniteOutput {
                index: (-1 - status) as usize,
            }
            .into()),
        }
    }

    pub(crate) fn reset(&mut self) -> Result<(), Error> {
        self.previous_gain.zero_async()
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
