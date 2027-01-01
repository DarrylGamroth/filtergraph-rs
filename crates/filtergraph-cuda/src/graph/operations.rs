use std::sync::Arc;

use cuda_core::launch_kernel_on_stream;
use filtergraph_algorithms::{
    PYRAMID_PUPIL_COUNT, PixelCalibrationPlan, PixelSelectionPlan, PyramidPupilFluxPlan,
    PyramidWhiteningPlan, RegionExtractionPlan,
};

use crate::{
    Error,
    driver::{
        DeviceBuffer, Function, Module, Stream, kernel_arg, kernel_slice, memcpy_dtod_async,
        memset_d8_async, parameter_buffer, write_parameter,
    },
};

pub(super) enum Operation {
    Photometry {
        function: Function,
        settings: DeviceBuffer<f64>,
        columns: u64,
        input: u64,
        input_len: u64,
        output: u64,
        count: u32,
    },
    Copy {
        input: u64,
        output: u64,
        len: usize, // Bytes.
    },
    Calibrate {
        function: Function,
        plan: PixelCalibrationPlan<f32, u16>,
        flat: DeviceBuffer<f32>,
        background: DeviceBuffer<f32>,
        input: u64,
        output: u64,
        len: u64,
    },
    Whiten {
        function: Function,
        input: u64,
        input_len: u64,
        output: u64,
        calibration: DeviceBuffer<f32>,
        origins: DeviceBuffer<u32>,
        width: u32,
        rows: u32,
        cols: u32,
    },
    PupilFlux {
        function: Function,
        input: u64,
        input_len: u64,
        output: u64,
        origins: [u64; PYRAMID_PUPIL_COUNT],
        image_columns: u64,
        pupil_columns: u64,
        pupil_pixels: u64,
    },
    Validity {
        function: Function,
        input: u64,
        output: u64,
        len: u64,
    },
    // Standalone ports own distinct storage. A group can forward the input.
    SelectAll {
        input: u64,
        output: u64,
        len: usize, // Bytes.
    },
    Select {
        function: Function,
        plan: PixelSelectionPlan<f32>,
        indices: DeviceBuffer<u64>,
        input: u64,
        output: u64,
        len: u64,
    },
    Extract {
        function: Function,
        plan: RegionExtractionPlan<f32>,
        origins: DeviceBuffer<u64>,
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

pub(crate) const THREADS: u32 = 256;

pub(crate) fn grid(len: u64) -> (u32, u32, u32) {
    // The host bounds every port's byte extent to UInt32 before capture.
    (len.div_ceil(u64::from(THREADS)) as u32, 1, 1)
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
    pub(super) fn photometry(
        stream: &Arc<Stream>,
        module: &Arc<Module>,
        kernel: &str,
        plan: &filtergraph_algorithms::AperturePhotometry,
        input: u64,
        output: u64,
    ) -> Result<Self, Error> {
        // Upload the six scalar settings once, followed by one x,y pair per aperture.
        let mut values = vec![
            plan.search,
            plan.aperture,
            plan.background,
            plan.snr,
            plan.minor,
            plan.saturation,
        ];
        values.extend_from_slice(&plan.predictions);
        let count = plan.predictions.len() / 2;
        Ok(Self::Photometry {
            function: module.load_function(kernel)?,
            settings: parameter_buffer(stream, &values)?,
            columns: plan.shape.1 as u64,
            input,
            input_len: (plan.shape.0 * plan.shape.1) as u64,
            output,
            count: u32::try_from(count).map_err(|_| Error::Invalid("too many apertures"))?,
        })
    }

    pub(super) fn calibrate(
        stream: &Arc<Stream>,
        module: &Arc<Module>,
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

    pub(super) fn whiten(
        stream: &Arc<Stream>,
        module: &Arc<Module>,
        plan: &PyramidWhiteningPlan,
        input: u64,
        output: u64,
    ) -> Result<Self, Error> {
        let (height, width) = plan.geometry().image_size();
        let (rows, cols) = plan.geometry().pupil_size();
        // The packed calibration (including the reference) fits in u32 bytes.
        let origins = plan
            .geometry()
            .pupil_origins()
            .map(|[r, c]| (r * width + c) as u32);
        Ok(Self::Whiten {
            function: module.load_function("whiten_pyramid")?,
            input,
            input_len: (height * width) as u64,
            output,
            calibration: parameter_buffer(stream, plan.calibration())?,
            origins: parameter_buffer(stream, &origins)?,
            width: width as u32,
            rows: rows as u32,
            cols: cols as u32,
        })
    }

    pub(super) fn pupil_flux(
        module: &Arc<Module>,
        plan: &PyramidPupilFluxPlan,
        input: u64,
        output: u64,
    ) -> Result<Self, Error> {
        let (image_rows, image_columns) = plan.image_size();
        let (pupil_rows, pupil_columns) = plan.pupil_size();
        let origins = plan
            .pupil_origins()
            .map(|[row, col]| (row * image_columns + col) as u64);
        Ok(Self::PupilFlux {
            function: module.load_function("pyramid_pupil_flux")?,
            input,
            input_len: (image_rows * image_columns) as u64,
            output,
            origins,
            image_columns: image_columns as u64,
            pupil_columns: pupil_columns as u64,
            pupil_pixels: (pupil_rows * pupil_columns) as u64,
        })
    }

    pub(super) fn validity(
        module: &Arc<Module>,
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
        stream: &Arc<Stream>,
        module: &Arc<Module>,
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
        stream: &Arc<Stream>,
        module: &Arc<Module>,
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
        if let Self::SelectAll { len, .. } = self {
            // At fixed output extent, only the original full mask is valid.
            if values.len() != *len / size_of::<f32>() || !values.iter().any(|&v| v) {
                return Err(Error::Invalid("invalid CUDA pixel selection mask"));
            }
            if !values.iter().all(|&v| v) {
                return Err(Error::Invalid(
                    "CUDA pixel selection mask changes the output extent",
                ));
            }
            return Ok(());
        }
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
    pub(super) unsafe fn enqueue(&self, stream: &Arc<Stream>) -> Result<(), Error> {
        // Constructors pair each function with its typed constants and checked
        // geometry. The caller supplies the corresponding raw device buffers.
        unsafe {
            match self {
                Self::Photometry {
                    function,
                    settings,
                    columns,
                    input,
                    input_len,
                    output,
                    count,
                } => {
                    let n = u64::from(*count);
                    let settings = kernel_slice::<f64>(settings.cu_deviceptr(), 6 + 2 * n);
                    let output = kernel_slice::<[f64; 7]>(*output, n);
                    launch_kernel_on_stream(
                        function,
                        (*count, 1, 1),
                        (32, 1, 1),
                        0,
                        stream,
                        &mut [
                            kernel_arg(input),
                            kernel_arg(input_len),
                            kernel_arg(&settings[0]),
                            kernel_arg(&settings[1]),
                            kernel_arg(columns),
                            kernel_arg(&output[0]),
                            kernel_arg(&output[1]),
                        ],
                    )?;
                }
                Self::Copy { input, output, len } | Self::SelectAll { input, output, len } => {
                    memcpy_dtod_async(*output, *input, *len, stream)?;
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
                    let slices = [
                        kernel_slice::<u16>(*input, *len),
                        kernel_slice::<f32>(flat.cu_deviceptr(), *len),
                        kernel_slice::<f32>(background.cu_deviceptr(), *len),
                        kernel_slice::<f32>(*output, *len),
                    ];
                    let mut args = slices
                        .each_ref()
                        .map(|pair| pair.each_ref().map(kernel_arg));
                    launch_kernel_on_stream(
                        function,
                        grid(*len),
                        (THREADS, 1, 1),
                        0,
                        stream,
                        args.as_flattened_mut(),
                    )?;
                }
                Self::Whiten {
                    function,
                    input,
                    input_len,
                    output,
                    calibration,
                    origins,
                    width,
                    rows,
                    cols,
                } => {
                    let n = 2 * u64::from(*rows) * u64::from(*cols);
                    let slices = [
                        kernel_slice::<u16>(*input, *input_len),
                        kernel_slice::<f32>(calibration.cu_deviceptr(), *input_len + n + 1),
                        kernel_slice::<u32>(origins.cu_deviceptr(), 4),
                        kernel_slice::<f32>(*output, n),
                    ];
                    let mut args: Vec<_> = slices
                        .iter()
                        .flatten()
                        .map(kernel_arg)
                        .chain([kernel_arg(width), kernel_arg(rows), kernel_arg(cols)])
                        .collect();
                    launch_kernel_on_stream(
                        function,
                        grid(n),
                        (THREADS, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
                Self::PupilFlux {
                    function,
                    input,
                    input_len,
                    output,
                    origins,
                    image_columns,
                    pupil_columns,
                    pupil_pixels,
                } => {
                    let blocks = pupil_pixels.div_ceil(u64::from(THREADS)).min(256) as u32;
                    memset_d8_async(*output, 0, PYRAMID_PUPIL_COUNT * size_of::<f64>(), stream)?;
                    let input = kernel_slice::<u16>(*input, *input_len);
                    let output = kernel_slice::<f64>(*output, PYRAMID_PUPIL_COUNT as u64);
                    launch_kernel_on_stream(
                        function,
                        (blocks, PYRAMID_PUPIL_COUNT as u32, 1),
                        (THREADS, 1, 1),
                        0,
                        stream,
                        &mut [
                            kernel_arg(&input[0]),
                            kernel_arg(&input[1]),
                            kernel_arg(&output[0]),
                            kernel_arg(&output[1]),
                            kernel_arg(&origins[0]),
                            kernel_arg(&origins[1]),
                            kernel_arg(&origins[2]),
                            kernel_arg(&origins[3]),
                            kernel_arg(image_columns),
                            kernel_arg(pupil_columns),
                            kernel_arg(pupil_pixels),
                        ],
                    )?;
                }
                Self::Validity {
                    function,
                    input,
                    output,
                    len,
                } => {
                    let slices = [
                        kernel_slice::<f32>(*input, *len),
                        kernel_slice::<u8>(*output, *len),
                    ];
                    let mut args = slices
                        .each_ref()
                        .map(|pair| pair.each_ref().map(kernel_arg));
                    launch_kernel_on_stream(
                        function,
                        grid(*len),
                        (THREADS, 1, 1),
                        0,
                        stream,
                        args.as_flattened_mut(),
                    )?;
                }
                Self::Select {
                    function,
                    plan,
                    indices,
                    input,
                    output,
                    len,
                } => {
                    let slices = [
                        kernel_slice::<f32>(*input, plan.image_extent() as u64),
                        kernel_slice::<u64>(indices.cu_deviceptr(), *len),
                        kernel_slice::<f32>(*output, *len),
                    ];
                    let mut args = slices
                        .each_ref()
                        .map(|pair| pair.each_ref().map(kernel_arg));
                    launch_kernel_on_stream(
                        function,
                        grid(*len),
                        (THREADS, 1, 1),
                        0,
                        stream,
                        args.as_flattened_mut(),
                    )?;
                }
                Self::Extract {
                    function,
                    plan,
                    origins,
                    input,
                    output,
                    len,
                    row_stride,
                    region_columns,
                    pixels_per_region,
                } => {
                    let slices = [
                        kernel_slice::<f32>(*input, plan.image_extent() as u64),
                        kernel_slice::<u64>(origins.cu_deviceptr(), origins.len() as u64),
                        kernel_slice::<f32>(*output, *len),
                    ];
                    let mut args: Vec<_> = slices
                        .iter()
                        .flatten()
                        .map(kernel_arg)
                        .chain([
                            kernel_arg(row_stride),
                            kernel_arg(region_columns),
                            kernel_arg(pixels_per_region),
                        ])
                        .collect();
                    launch_kernel_on_stream(
                        function,
                        grid(*len),
                        (THREADS, 1, 1),
                        0,
                        stream,
                        &mut args,
                    )?;
                }
            }
        }
        Ok(())
    }
}
