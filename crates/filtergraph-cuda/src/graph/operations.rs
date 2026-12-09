use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, result,
};
use filtergraph_algorithms::{
    PYRAMID_PUPIL_COUNT, PixelCalibrationPlan, PixelSelectionPlan, PyramidPupilFluxPlan,
    RegionExtractionPlan,
};

use crate::{
    Error,
    gpu::{parameter_buffer, write_parameter},
};

pub(super) enum Operation {
    Copy {
        input: u64,
        output: u64,
        len: usize, // Bytes.
    },
    Calibrate {
        function: CudaFunction,
        plan: PixelCalibrationPlan<f32, u16>,
        flat: CudaSlice<f32>,
        background: CudaSlice<f32>,
        input: u64,
        output: u64,
        len: u64,
    },
    PupilFlux {
        function: CudaFunction,
        input: u64,
        output: u64,
        origins: [u64; PYRAMID_PUPIL_COUNT],
        image_columns: u64,
        pupil_columns: u64,
        pupil_pixels: u64,
    },
    Validity {
        function: CudaFunction,
        input: u64,
        output: u64,
        len: u64,
    },
    Select {
        function: CudaFunction,
        plan: PixelSelectionPlan<f32>,
        indices: CudaSlice<u64>,
        input: u64,
        output: u64,
        len: u64,
    },
    Extract {
        function: CudaFunction,
        plan: RegionExtractionPlan<f32>,
        origins: CudaSlice<u64>,
        input: u64,
        output: u64,
        len: u64,
        row_stride: u64,
        region_columns: u64,
        pixels_per_region: u64,
    },
}

fn checked_extent<T>(len: usize) -> Result<u64, Error> {
    if len == 0 || len > isize::MAX as usize / size_of::<T>() {
        return Err(Error::Invalid("invalid CUDA detector buffer extent"));
    }
    Ok(len as u64)
}

fn launch_config(len: u64) -> LaunchConfig {
    const THREADS: u32 = 256;
    let blocks = len.div_ceil(u64::from(THREADS)).min(65_535) as u32;
    LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (THREADS, 1, 1),
        shared_mem_bytes: 0,
    }
}

fn selection_indices(plan: &PixelSelectionPlan<f32>) -> Vec<u64> {
    plan.selected_indices()
        .iter()
        .map(|&index| index as u64)
        .collect()
}

fn region_origins(plan: &RegionExtractionPlan<f32>) -> Vec<u64> {
    // The plan bounds each origin and its region by the physical image extent.
    plan.origins()
        .iter()
        .map(|&(row, column)| (plan.first_pixel() + row * plan.row_stride() + column) as u64)
        .collect()
}

impl Operation {
    pub(super) fn calibrate(
        stream: &Arc<CudaStream>,
        module: &Arc<CudaModule>,
        plan: &PixelCalibrationPlan<f32, u16>,
        input: u64,
        output: u64,
    ) -> Result<Self, Error> {
        let len = checked_extent::<f32>(plan.len())?;
        Ok(Self::Calibrate {
            function: module.load_function("calibrate_detector_pixels")?,
            plan: plan.clone(),
            flat: parameter_buffer(stream, plan.flat())?,
            background: parameter_buffer(stream, plan.background())?,
            input,
            output,
            len,
        })
    }

    pub(super) fn pupil_flux(
        module: &Arc<CudaModule>,
        plan: &PyramidPupilFluxPlan,
        input: u64,
        output: u64,
    ) -> Result<Self, Error> {
        let (_, image_columns) = plan.image_size();
        let (pupil_rows, pupil_columns) = plan.pupil_size();
        let origins = plan
            .pupil_origins()
            .map(|[row, col]| (row * image_columns + col) as u64);
        Ok(Self::PupilFlux {
            function: module.load_function("pyramid_pupil_flux")?,
            input,
            output,
            origins,
            image_columns: image_columns as u64,
            pupil_columns: pupil_columns as u64,
            pupil_pixels: (pupil_rows * pupil_columns) as u64,
        })
    }

    pub(super) fn validity(
        module: &Arc<CudaModule>,
        len: usize,
        input: u64,
        output: u64,
    ) -> Result<Self, Error> {
        let len = checked_extent::<f32>(len)?;
        Ok(Self::Validity {
            function: module.load_function("detector_pixel_validity")?,
            input,
            output,
            len,
        })
    }

    pub(super) fn select(
        stream: &Arc<CudaStream>,
        module: &Arc<CudaModule>,
        plan: &PixelSelectionPlan<f32>,
        input: u64,
        output: u64,
    ) -> Result<Self, Error> {
        checked_extent::<f32>(plan.image_extent())?;
        let len = checked_extent::<u64>(plan.len())?;
        Ok(Self::Select {
            function: module.load_function("select_detector_pixels")?,
            plan: plan.clone(),
            indices: parameter_buffer(stream, &selection_indices(plan))?,
            input,
            output,
            len,
        })
    }

    pub(super) fn extract(
        stream: &Arc<CudaStream>,
        module: &Arc<CudaModule>,
        plan: &RegionExtractionPlan<f32>,
        input: u64,
        output: u64,
    ) -> Result<Self, Error> {
        checked_extent::<f32>(plan.image_extent())?;
        checked_extent::<u64>(plan.len())?;
        let pixels_per_region = plan.pixels_per_region();
        let output_len = plan
            .len()
            .checked_mul(pixels_per_region)
            .ok_or(Error::Invalid(
                "CUDA region extraction output extent overflows",
            ))?;
        let len = checked_extent::<f32>(output_len)?;
        Ok(Self::Extract {
            function: module.load_function("extract_detector_regions")?,
            plan: plan.clone(),
            origins: parameter_buffer(stream, &region_origins(plan))?,
            input,
            output,
            len,
            row_stride: plan.row_stride() as u64,
            region_columns: plan.region_size().1 as u64,
            pixels_per_region: pixels_per_region as u64,
        })
    }

    pub(super) fn replace_flat(&mut self, values: &[f32]) -> Result<(), Error> {
        let Self::Calibrate { plan, flat, .. } = self else {
            return Err(Error::Invalid("CUDA operation has no flat calibration"));
        };
        let replacement = plan
            .with_flat(values)
            .map_err(|_| Error::Invalid("invalid CUDA flat calibration"))?;
        write_parameter(flat, replacement.flat())?;
        *plan = replacement;
        Ok(())
    }

    pub(super) fn replace_background(&mut self, values: &[f32]) -> Result<(), Error> {
        let Self::Calibrate {
            plan, background, ..
        } = self
        else {
            return Err(Error::Invalid(
                "CUDA operation has no background calibration",
            ));
        };
        let replacement = plan
            .with_background(values)
            .map_err(|_| Error::Invalid("invalid CUDA background calibration"))?;
        write_parameter(background, replacement.background())?;
        *plan = replacement;
        Ok(())
    }

    pub(super) fn replace_mask(&mut self, values: &[bool]) -> Result<(), Error> {
        let Self::Select { plan, indices, .. } = self else {
            return Err(Error::Invalid("CUDA operation has no pixel selection mask"));
        };
        let replacement = PixelSelectionPlan::with_layout(
            plan.image_size(),
            Arc::<[bool]>::from(values),
            plan.row_stride(),
            plan.first_pixel(),
        )
        .map_err(|_| Error::Invalid("invalid CUDA pixel selection mask"))?;
        if replacement.len() != plan.len() {
            return Err(Error::Invalid(
                "CUDA pixel selection mask changes the output extent",
            ));
        }
        let replacement_indices = selection_indices(&replacement);
        write_parameter(indices, &replacement_indices)?;
        *plan = replacement;
        Ok(())
    }

    pub(super) fn replace_origins(&mut self, values: &[u32]) -> Result<(), Error> {
        let Self::Extract { plan, origins, .. } = self else {
            return Err(Error::Invalid("CUDA operation has no region origins"));
        };
        let (coordinates, tail) = values.as_chunks::<2>();
        if !tail.is_empty() || coordinates.len() != plan.len() {
            return Err(Error::Invalid(
                "CUDA region origins change the output extent",
            ));
        }
        let coordinates: Vec<_> = coordinates
            .iter()
            .map(|&[row, column]| (row as usize, column as usize))
            .collect();
        let replacement = RegionExtractionPlan::with_layout(
            plan.image_size(),
            &coordinates,
            plan.region_size(),
            plan.row_stride(),
            plan.first_pixel(),
        )
        .map_err(|_| Error::Invalid("invalid CUDA region origins"))?;
        let replacement_origins = region_origins(&replacement);
        write_parameter(origins, &replacement_origins)?;
        *plan = replacement;
        Ok(())
    }

    /// Enqueue this prepared operation on the graph's capture stream.
    ///
    /// # Safety
    ///
    /// The stream must own the retained allocations and share the context of
    /// every function and address. The raw addresses must refer to aligned,
    /// disjoint device storage covering the prepared input and output extents.
    /// The graph must order all dependencies and retain the storage, functions,
    /// and operation allocations through graph destruction and completion.
    pub(super) unsafe fn enqueue(&self, stream: &Arc<CudaStream>) -> Result<(), Error> {
        // Constructors pair each function with its typed constants and checked
        // geometry. The caller supplies the corresponding raw device buffers.
        unsafe {
            match self {
                Self::Copy { input, output, len } => {
                    stream.context().bind_to_thread()?;
                    result::memcpy_dtod_async(*output, *input, *len, stream.cu_stream())?;
                }
                Self::Calibrate {
                    function,
                    flat,
                    background,
                    input,
                    output,
                    len,
                    ..
                } => {
                    stream
                        .launch_builder(function)
                        .arg(input)
                        .arg(flat)
                        .arg(background)
                        .arg(output)
                        .arg(len)
                        .launch(launch_config(*len))?;
                }
                Self::PupilFlux {
                    function,
                    input,
                    output,
                    origins,
                    image_columns,
                    pupil_columns,
                    pupil_pixels,
                } => {
                    const THREADS: u32 = 256;
                    let blocks = pupil_pixels.div_ceil(u64::from(THREADS)).min(256) as u32;
                    let config = LaunchConfig {
                        grid_dim: (blocks, PYRAMID_PUPIL_COUNT as u32, 1),
                        block_dim: (THREADS, 1, 1),
                        shared_mem_bytes: THREADS * size_of::<u64>() as u32,
                    };
                    stream.context().bind_to_thread()?;
                    result::memset_d8_async(
                        *output,
                        0,
                        PYRAMID_PUPIL_COUNT * size_of::<f64>(),
                        stream.cu_stream(),
                    )?;
                    stream
                        .launch_builder(function)
                        .arg(input)
                        .arg(output)
                        .arg(origins)
                        .arg(image_columns)
                        .arg(pupil_columns)
                        .arg(pupil_pixels)
                        .launch(config)?;
                }
                Self::Validity {
                    function,
                    input,
                    output,
                    len,
                } => {
                    stream
                        .launch_builder(function)
                        .arg(input)
                        .arg(output)
                        .arg(len)
                        .launch(launch_config(*len))?;
                }
                Self::Select {
                    function,
                    indices,
                    input,
                    output,
                    len,
                    ..
                } => {
                    stream
                        .launch_builder(function)
                        .arg(input)
                        .arg(indices)
                        .arg(output)
                        .arg(len)
                        .launch(launch_config(*len))?;
                }
                Self::Extract {
                    function,
                    origins,
                    input,
                    output,
                    len,
                    row_stride,
                    region_columns,
                    pixels_per_region,
                    ..
                } => {
                    stream
                        .launch_builder(function)
                        .arg(input)
                        .arg(origins)
                        .arg(output)
                        .arg(len)
                        .arg(row_stride)
                        .arg(region_columns)
                        .arg(pixels_per_region)
                        .launch(launch_config(*len))?;
                }
            }
        }
        Ok(())
    }
}
