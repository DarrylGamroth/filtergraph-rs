//! Resident current-frame pyramid and Bi-O-edge image signals.
use super::{Arguments, Bindings, ResidentVector, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, kernel_slice, parameter_buffer, write_parameter},
};
use filtergraph_algorithms::{
    AlgorithmProcessResult, BiOEdgeImageError, BiOEdgeImagePlan, PyramidImageError,
    PyramidImagePlan,
};

struct Buffers {
    input: DeviceBuffer<f32>,
    origins: DeviceBuffer<[u32; 4]>,
    selected: DeviceBuffer<u32>,
    reference: DeviceBuffer<f32>,
    gain: DeviceBuffer<f32>,
    divisor: [DeviceBuffer<f32>; 2],
    image_columns: u32,
    pupil_columns: u32,
    pupil_area: u32,
    incidence_flux: f32,
    minimum: f32,
}

fn pairs(buffer: &DeviceBuffer<f32>) -> [u64; 2] {
    // Both layouts have FP32 alignment and the same byte extent.
    kernel_slice::<[f32; 2]>(buffer.cu_deviceptr(), (buffer.len() / 2) as u64)
}

impl Bindings for Buffers {
    fn arguments(
        &self,
        slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.input),
                slice(&self.origins),
                slice(&self.selected),
                pairs(&self.reference),
                pairs(&self.gain),
                pairs(output),
                slice(&self.divisor[slot]),
                slice(status),
            ],
            scalars: vec![
                self.image_columns,
                self.pupil_columns,
                self.pupil_area,
                self.incidence_flux.to_bits(),
                self.minimum.to_bits(),
            ],
        }
    }

    fn companion_arguments(
        &self,
        slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        _output: &DeviceBuffer<f32>,
        _status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.input),
                slice(&self.origins),
                slice(&self.selected),
                slice(&self.divisor[slot]),
            ],
            scalars: Vec::new(),
        }
    }

    fn launch_lanes(&self) -> Option<usize> {
        Some(self.pupil_area as usize)
    }
}

fn origin_offsets(plan: &PyramidImagePlan) -> [[u32; 4]; 1] {
    let image_columns = plan.image_size().1;
    [plan
        .pupil_origins()
        .map(|[row, col]| (row * image_columns + col) as u32)]
}

fn selected_offsets(plan: &PyramidImagePlan) -> Vec<u32> {
    let image_columns = plan.image_size().1;
    let pupil_rows = plan.pupil_size().0;
    plan.selected_offsets()
        .iter()
        .map(|&i| (i % pupil_rows * image_columns + i / pupil_rows) as u32)
        .collect()
}

/// Compute the calibrated pyramid X/Y signal and normalization divisor.
///
/// Inputs and outputs use the prepared plan's row-major port layout. Signal
/// rows contain X/Y pairs in column-major support order.
pub struct CudaPyramidImage {
    replay: ResidentVector<Buffers>,
    plan: PyramidImagePlan,
}

impl CudaPyramidImage {
    /// Prepare resident acquisition, calibration and output buffers.
    pub fn new(device: usize, plan: &PyramidImagePlan) -> Result<Self, Error> {
        Self::prepare(device, plan, 0.0)
    }

    fn prepare(device: usize, plan: &PyramidImagePlan, minimum: f32) -> Result<Self, Error> {
        let (image_rows, image_columns) = plan.image_size();
        let (pupil_rows, pupil_columns) = plan.pupil_size();
        let input_len = image_rows * image_columns;
        let incidence_flux = plan.incidence_flux();
        let prepass = incidence_flux
            .is_none()
            .then_some("pupil_mean_valid_flux_f32");
        // The CPU limits the image and pupil byte extents to u32::MAX,
        // and validates each origin against the full detector shape.
        let replay = ResidentVector::prepare_with_companion(
            device,
            input_len,
            2 * plan.selected_count(),
            "pupil_differential_image_f32",
            prepass.map(super::Companion::Before),
            |stream, _| {
                Ok(Buffers {
                    input: DeviceBuffer::zeroed(stream, input_len)?,
                    origins: parameter_buffer(stream, &origin_offsets(plan))?,
                    selected: parameter_buffer(stream, &selected_offsets(plan))?,
                    reference: parameter_buffer(stream, plan.reference_signal())?,
                    gain: parameter_buffer(stream, plan.optical_gain())?,
                    divisor: [
                        DeviceBuffer::zeroed(stream, 1)?,
                        DeviceBuffer::zeroed(stream, 1)?,
                    ],
                    image_columns: image_columns as u32,
                    pupil_columns: pupil_columns as u32,
                    pupil_area: (pupil_rows * pupil_columns) as u32,
                    incidence_flux: incidence_flux.unwrap_or(0.0),
                    minimum,
                })
            },
        )?;
        Ok(Self {
            replay,
            plan: plan.clone(),
        })
    }

    /// Writable device address of the complete row-major image in the primary context.
    ///
    /// Complete external writes before replay, host upload or destruction.
    /// After a driver error, establish quiescence before reusing a graph address.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.input.cu_deviceptr()
    }

    /// Upload one complete row-major detector image.
    pub fn upload_input(&mut self, image: &[f32]) -> Result<(), Error> {
        self.replay
            .upload_operand(|b| &b.input, image, PyramidImageError::PortExtent.into())
    }

    /// Validate the configured pupils and publish the signal and divisor together.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.replay.process(|rank| match rank {
            1 => Some(PyramidImageError::NonFiniteInput.into()),
            2 => Some(PyramidImageError::InvalidNormalization.into()),
            3 => Some(PyramidImageError::NonFiniteOutput.into()),
            _ => None,
        })
    }

    /// Read-only address of the published X/Y pairs in the primary context.
    ///
    /// Fetch the address after each success and finish reads before the next
    /// replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Read-only address of the published scalar divisor in the primary context.
    ///
    /// Fetch the address after each success and finish reads before the next
    /// replay or destruction.
    pub fn normalization_divisor_device_address(&self) -> Result<u64, Error> {
        let slot = self.replay.published_slot()?;
        Ok(self.replay.prepared.buffers.divisor[slot].cu_deviceptr())
    }

    /// Download the last successful signal as consecutive X/Y pairs.
    pub fn download_output(&mut self, signal: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(signal, PyramidImageError::PortExtent.into())
    }

    /// Download the last successful normalization divisor into a one-element slice.
    pub fn download_normalization_divisor(&mut self, divisor: &mut [f32]) -> Result<(), Error> {
        self.replay.download_port(
            |b, slot| &b.divisor[slot],
            divisor,
            PyramidImageError::PortExtent.into(),
        )
    }

    /// Replace the four zero-based pupil origins in q1, q2, q3, q4 order.
    pub fn replace_origins(&mut self, origins: &[u32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_origins(origins)?;
        let update = write_parameter(
            &self.replay.prepared.buffers.origins,
            &origin_offsets(&next),
        );
        self.adopt(next, update)
    }

    /// Replace row-major pupil support while preserving the selected coordinate count.
    pub fn replace_support(&mut self, support: &[bool]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_support(support)?;
        let update = write_parameter(
            &self.replay.prepared.buffers.selected,
            &selected_offsets(&next),
        );
        self.adopt(next, update)
    }

    /// Replace the finite reference X/Y pairs in selected-coordinate order.
    pub fn replace_reference(&mut self, reference: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_reference(reference)?;
        let update = write_parameter(&self.replay.prepared.buffers.reference, reference);
        self.adopt(next, update)
    }

    /// Replace the finite optical gain X/Y pairs in selected-coordinate order.
    pub fn replace_gain(&mut self, gain: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_gain(gain)?;
        let update = write_parameter(&self.replay.prepared.buffers.gain, gain);
        self.adopt(next, update)
    }

    fn adopt(&mut self, next: PyramidImagePlan, update: Result<(), Error>) -> Result<(), Error> {
        // A failed DMA may have partially overwritten the device calibration.
        self.replay.faulted = matches!(update, Err(Error::Driver(_)));
        update?;
        self.plan = next;
        Ok(())
    }

    /// Stateless reset retains the calibration and the last publication.
    pub fn reset(&mut self) {}
}

/// Compute the calibrated Bi-O-edge X/Y signal and normalization divisor.
///
/// Inputs and outputs use the prepared plan's row-major port layout. Signal
/// rows contain X/Y pairs in column-major support order.
pub struct CudaBiOEdgeImage {
    pupils: CudaPyramidImage,
    calibration_signature: u64,
}

impl CudaBiOEdgeImage {
    /// Prepare resident acquisition, calibration and output buffers.
    pub fn new(device: usize, plan: &BiOEdgeImagePlan) -> Result<Self, Error> {
        Ok(Self {
            pupils: CudaPyramidImage::prepare(device, plan.pupils(), f32::EPSILON)
                .map_err(bi_o_edge_error)?,
            calibration_signature: plan.calibration_signature(),
        })
    }

    /// Writable device address of the complete row-major image in the primary context.
    ///
    /// Complete external writes before replay, host upload or destruction.
    /// After a driver error, establish quiescence before reusing a graph address.
    pub fn input_device_address(&self) -> u64 {
        self.pupils.input_device_address()
    }

    /// Upload one complete row-major detector image.
    pub fn upload_input(&mut self, image: &[f32]) -> Result<(), Error> {
        self.pupils.upload_input(image).map_err(bi_o_edge_error)
    }

    /// Admit the frame signature and publish the validated signal and divisor together.
    pub fn process(
        &mut self,
        frame_calibration_signature: u64,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.pupils.replay.ensure_healthy()?;
        if frame_calibration_signature != self.calibration_signature {
            return Err(BiOEdgeImageError::CalibrationMismatch.into());
        }
        self.pupils.process().map_err(bi_o_edge_error)
    }

    /// Read-only address of the published X/Y pairs in the primary context.
    ///
    /// Fetch the address after each success and finish reads before the next
    /// replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.pupils.output_device_address()
    }

    /// Read-only address of the published scalar divisor in the primary context.
    ///
    /// Fetch the address after each success and finish reads before the next
    /// replay or destruction.
    pub fn normalization_divisor_device_address(&self) -> Result<u64, Error> {
        self.pupils.normalization_divisor_device_address()
    }

    /// Download the last successful signal as consecutive X/Y pairs.
    pub fn download_output(&mut self, signal: &mut [f32]) -> Result<(), Error> {
        self.pupils.download_output(signal).map_err(bi_o_edge_error)
    }

    /// Download the last successful normalization divisor into a one-element slice.
    pub fn download_normalization_divisor(&mut self, divisor: &mut [f32]) -> Result<(), Error> {
        self.pupils
            .download_normalization_divisor(divisor)
            .map_err(bi_o_edge_error)
    }

    /// Replace the four zero-based pupil origins in q1, q2, q3, q4 order.
    pub fn replace_origins(&mut self, origins: &[u32]) -> Result<(), Error> {
        self.pupils
            .replace_origins(origins)
            .map_err(bi_o_edge_error)
    }

    /// Replace row-major pupil support while preserving the selected coordinate count.
    pub fn replace_support(&mut self, support: &[bool]) -> Result<(), Error> {
        self.pupils
            .replace_support(support)
            .map_err(bi_o_edge_error)
    }

    /// Replace the finite reference X/Y pairs in selected-coordinate order.
    pub fn replace_reference(&mut self, reference: &[f32]) -> Result<(), Error> {
        self.pupils
            .replace_reference(reference)
            .map_err(bi_o_edge_error)
    }

    /// Replace the finite optical gain X/Y pairs in selected-coordinate order.
    pub fn replace_gain(&mut self, gain: &[f32]) -> Result<(), Error> {
        self.pupils.replace_gain(gain).map_err(bi_o_edge_error)
    }

    /// Replace the signature used to admit subsequent frames.
    pub fn replace_calibration_signature(&mut self, signature: u64) -> Result<(), Error> {
        self.pupils.replay.ensure_healthy()?;
        self.calibration_signature = signature;
        Ok(())
    }

    /// Stateless reset retains the calibration and the last publication.
    pub fn reset(&mut self) {}
}

fn bi_o_edge_error(error: Error) -> Error {
    match error {
        Error::PyramidImage(error) => BiOEdgeImageError::from(error).into(),
        other => other,
    }
}
