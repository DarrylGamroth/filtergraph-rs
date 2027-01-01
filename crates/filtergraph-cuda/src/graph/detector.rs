use super::{CudaGraph, CudaGraphBuilder, CudaPort, byte_extent, operations::Operation};
use crate::Error;
use filtergraph_algorithms::{
    PYRAMID_PUPIL_COUNT, PixelCalibrationPlan, PixelSelectionPlan, PyramidPupilFluxPlan,
    PyramidWhiteningPlan, RegionExtractionPlan, WindowedPhotometry,
};

impl CudaGraphBuilder {
    /// Measure calibrated pixels on device. The captured windows reflect the
    /// active transform at construction. Rebuild after changing the transform.
    pub fn aperture_photometry_f32(
        &mut self,
        image: &CudaPort<f32>,
        plan: &WindowedPhotometry<f32>,
    ) -> Result<CudaPort<f64>, Error> {
        self.photometry(image, plan, "aperture_photometry_f32")
    }

    /// Measure raw camera pixels with the plan's ADC saturation threshold.
    /// Rebuild after changing the window transform.
    pub fn aperture_photometry_u16(
        &mut self,
        image: &CudaPort<u16>,
        plan: &WindowedPhotometry<u16>,
    ) -> Result<CudaPort<f64>, Error> {
        self.photometry(image, plan, "aperture_photometry_u16")
    }

    fn photometry<P>(
        &mut self,
        image: &CudaPort<P>,
        plan: &WindowedPhotometry<P>,
        kernel: &str,
    ) -> Result<CudaPort<f64>, Error> {
        let p = plan.active();
        if p.shape.0.checked_mul(p.shape.1) != Some(image.len) {
            return Err(Error::Invalid(
                "detector extent differs from aperture geometry",
            ));
        }
        self.node(
            image,
            7 * (p.predictions.len() / 2),
            |builder, input, output| {
                Operation::photometry(&builder.stream, &builder.module, kernel, p, input, output)
            },
        )
    }

    /// Calibrate raw pixels as flat × (raw − background), including IEEE overflow.
    pub fn pixel_calibration_u16_f32(
        &mut self,
        raw: &CudaPort<u16>,
        plan: &PixelCalibrationPlan<f32, u16>,
    ) -> Result<CudaPort<f32>, Error> {
        if raw.len != plan.len() {
            return Err(Error::Invalid(
                "raw detector extent differs from calibration",
            ));
        }
        self.node(raw, plan.len(), |builder, input, output| {
            Operation::calibrate(&builder.stream, &builder.module, plan, input, output)
        })
    }

    /// Subtract the reference and whiten both pyramid difference planes.
    pub fn pyramid_whitening_u16_f32(
        &mut self,
        raw: &CudaPort<u16>,
        plan: &PyramidWhiteningPlan,
    ) -> Result<CudaPort<f32>, Error> {
        let (height, width) = plan.geometry().image_size();
        let (rows, cols) = plan.geometry().pupil_size();
        if raw.len != height * width {
            return Err(Error::Invalid(
                "raw image extent differs from whitening geometry",
            ));
        }
        self.node(raw, 2 * rows * cols, |builder, input, output| {
            Operation::whiten(&builder.stream, &builder.module, plan, input, output)
        })
    }

    /// Sum raw UInt16 ADU over each of the four pupil rectangles in configured order.
    pub fn pyramid_pupil_flux_u16_f64(
        &mut self,
        raw: &CudaPort<u16>,
        plan: &PyramidPupilFluxPlan,
    ) -> Result<CudaPort<f64>, Error> {
        let (rows, columns) = plan.image_size();
        if raw.len != rows * columns {
            return Err(Error::Invalid(
                "raw detector extent differs from pupil flux geometry",
            ));
        }
        self.node(raw, PYRAMID_PUPIL_COUNT, |builder, input, output| {
            Operation::pupil_flux(&builder.module, plan, input, output)
        })
    }

    /// Classify each input pixel by FP32 finiteness.
    pub fn pixel_validity_f32(&mut self, input: &CudaPort<f32>) -> Result<CudaPort<bool>, Error> {
        self.node(input, input.len, |builder, address, output| {
            Operation::validity(&builder.module, input.len, address, output)
        })
    }

    /// Gather selected pixels in the plan's row-major mask order.
    pub fn pixel_selection_f32(
        &mut self,
        image: &CudaPort<f32>,
        plan: &PixelSelectionPlan<f32>,
    ) -> Result<CudaPort<f32>, Error> {
        if image.len < plan.image_extent() {
            return Err(Error::Invalid(
                "image does not cover the pixel selection layout",
            ));
        }
        self.node(image, plan.len(), |builder, input, output| {
            // A full logical mask can still skip a prefix, padding or a trailing
            // part of the input port. Only a complete physical identity can alias.
            if plan.selected_indices().iter().copied().eq(0..image.len) {
                return Ok(Operation::SelectAll {
                    input,
                    output,
                    len: byte_extent::<f32>(image.len)?,
                });
            }
            Operation::select(&builder.stream, &builder.module, plan, input, output)
        })
    }

    /// Extract packed regions in the supplied origin order, preserving overlap and row stride.
    pub fn region_extraction_f32(
        &mut self,
        calibrated: &CudaPort<f32>,
        plan: &RegionExtractionPlan<f32>,
    ) -> Result<CudaPort<f32>, Error> {
        if calibrated.len < plan.image_extent() {
            return Err(Error::Invalid(
                "image does not cover the region extraction layout",
            ));
        }
        let len = plan
            .len()
            .checked_mul(plan.pixels_per_region())
            .ok_or(Error::Invalid("region pixel count overflows"))?;
        self.node(calibrated, len, |builder, input, output| {
            Operation::extract(&builder.stream, &builder.module, plan, input, output)
        })
    }

    /// Copy every FP32 bit, including NaN payloads and signed zeros, into a distinct port.
    pub fn ndarray_copy_f32(&mut self, input: &CudaPort<f32>) -> Result<CudaPort<f32>, Error> {
        let bytes = byte_extent::<f32>(input.len)?;
        self.node(input, input.len, |_, input, output| {
            Ok(Operation::Copy {
                input,
                output,
                len: bytes,
            })
        })
    }
}

impl CudaGraph {
    /// Adopt a finite flat of the same extent for a calibration output.
    pub fn replace_flat(&mut self, calibrated: &CudaPort<f32>, flat: &[f32]) -> Result<(), Error> {
        self.replace(calibrated, flat, Operation::replace_flat)
    }

    /// Adopt a finite background of the same extent for a calibration output.
    pub fn replace_background(
        &mut self,
        calibrated: &CudaPort<f32>,
        background: &[f32],
    ) -> Result<(), Error> {
        self.replace(calibrated, background, Operation::replace_background)
    }

    /// Adopt a mask with the same selected pixel count, retaining the physical image layout.
    pub fn replace_mask(
        &mut self,
        selected_pixels: &CudaPort<f32>,
        mask: &[bool],
    ) -> Result<(), Error> {
        self.replace(selected_pixels, mask, Operation::replace_mask)
    }

    /// Adopt row/column origin pairs with the same region count and region size.
    pub fn replace_origins(
        &mut self,
        regions: &CudaPort<f32>,
        origins: &[u32],
    ) -> Result<(), Error> {
        self.replace(regions, origins, Operation::replace_origins)
    }
}
