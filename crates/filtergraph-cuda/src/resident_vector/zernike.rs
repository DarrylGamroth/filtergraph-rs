//! Zernike pupil signals with resident acquisition and calibration buffers.
use super::{Arguments, Bindings, Companion, ResidentVector, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, parameter_buffer, write_parameter},
};
use filtergraph_algorithms::{
    AlgorithmProcessResult, ZernikePupilSignalError, ZernikePupilSignalNormalization,
    ZernikePupilSignalPlan,
};

struct Buffers {
    input: DeviceBuffer<f32>,
    indices: DeviceBuffer<u32>,
    reference: DeviceBuffer<f32>,
    incidence_flux: DeviceBuffer<f32>,
    divisor: [DeviceBuffer<f32>; 2],
    mean_valid_flux: bool,
}

impl Bindings for Buffers {
    fn arguments(
        &self,
        slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let divisor_input = if self.mean_valid_flux {
            &self.divisor[slot]
        } else {
            &self.incidence_flux
        };
        let mut slices = vec![
            slice(&self.input),
            slice(&self.indices),
            slice(&self.reference),
            slice(divisor_input),
            slice(output),
            slice(status),
        ];
        if !self.mean_valid_flux {
            slices.push(slice(&self.divisor[slot]));
        }
        Arguments {
            slices,
            scalars: vec![],
        }
    }

    fn companion_arguments(
        &self,
        slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        _output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.input),
                slice(&self.indices),
                slice(&self.divisor[slot]),
                slice(status),
            ],
            scalars: vec![],
        }
    }
}

fn device_indices(plan: &ZernikePupilSignalPlan) -> Vec<u32> {
    // The plan limits the full image byte extent to u32::MAX and every index
    // is within that plane.
    plan.selected_image_indices().map(|i| i as u32).collect()
}

/// Compute the selected Zernike pupil signal and its current-frame divisor.
pub struct CudaZernikePupilSignal {
    replay: ResidentVector<Buffers>,
    plan: ZernikePupilSignalPlan,
}

impl CudaZernikePupilSignal {
    /// Prepare resident storage and capture complete-frame processing.
    pub fn new(device: usize, plan: &ZernikePupilSignalPlan) -> Result<Self, Error> {
        let reference = plan.reference_pupil_image();
        let mean_valid_flux =
            plan.normalization() == ZernikePupilSignalNormalization::MeanValidFlux;
        let kernel = if mean_valid_flux {
            "zernike_pupil_signal_f32"
        } else {
            "zernike_pupil_signal_incidence_flux_f32"
        };
        let companion =
            mean_valid_flux.then_some(Companion::Before("zernike_pupil_signal_divisor_f32"));
        let replay = ResidentVector::prepare_with_companion(
            device,
            reference.len(),
            plan.selected_count(),
            kernel,
            companion,
            |stream, _| {
                Ok(Buffers {
                    input: DeviceBuffer::zeroed(stream, reference.len())?,
                    indices: parameter_buffer(stream, &device_indices(plan))?,
                    reference: parameter_buffer(stream, reference)?,
                    incidence_flux: parameter_buffer(stream, &[plan.incidence_flux()])?,
                    divisor: [
                        DeviceBuffer::zeroed(stream, 1)?,
                        DeviceBuffer::zeroed(stream, 1)?,
                    ],
                    mean_valid_flux,
                })
            },
        )?;
        Ok(Self {
            replay,
            plan: plan.clone(),
        })
    }

    /// Writable device address of the row-major detector image.
    /// Use the prepared device's primary CUDA context. Finish external writes
    /// before replay, host upload or destruction. After a driver error, establish
    /// quiescence before reusing an address from this graph.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.input.cu_deviceptr()
    }

    /// Upload one complete row-major image.
    pub fn upload_input(&mut self, input: &[f32]) -> Result<(), Error> {
        self.replay
            .upload_operand(|b| &b.input, input, ZernikePupilSignalError::Extent.into())
    }

    /// Admit the calibration signature and publish the signal and divisor together.
    pub fn process(
        &mut self,
        frame_calibration_signature: u64,
    ) -> Result<AlgorithmProcessResult, Error> {
        use ZernikePupilSignalError as E;
        self.replay.ensure_healthy()?;
        if frame_calibration_signature != self.plan.calibration_signature() {
            return Err(E::CalibrationMismatch.into());
        }
        self.replay.process(|rank| match rank {
            1 => Some(E::NonFiniteInput.into()),
            2 => Some(E::InvalidNormalization.into()),
            3 => Some(E::NonFiniteOutput.into()),
            _ => None,
        })
    }

    /// Read-only address of the last published signal, in column-major support order.
    /// Fetch after successful processing and finish external reads before the
    /// next replay or destruction. Use the prepared device's primary CUDA context.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Read-only address of the one-element Float32 normalization divisor.
    /// Fetch after successful processing and finish external reads before the
    /// next replay or destruction. Use the prepared device's primary CUDA context.
    pub fn normalization_divisor_device_address(&self) -> Result<u64, Error> {
        let slot = self.replay.published_slot()?;
        Ok(self.replay.prepared.buffers.divisor[slot].cu_deviceptr())
    }

    /// Download the last published signal in column-major support order.
    pub fn download_output(&mut self, signal: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(signal, ZernikePupilSignalError::Extent.into())
    }

    /// Download the last published normalization divisor into a one-element slice.
    pub fn download_normalization_divisor(&mut self, divisor: &mut [f32]) -> Result<(), Error> {
        self.replay.download_port(
            |buffers, slot| &buffers.divisor[slot],
            divisor,
            ZernikePupilSignalError::Extent.into(),
        )
    }

    /// Adopt a row-major support with the same number of selected coordinates.
    pub fn replace_support(&mut self, values: &[bool]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_support(values)?;
        let update = write_parameter(
            &self.replay.prepared.buffers.indices,
            &device_indices(&next),
        );
        self.adopt(next, update)
    }

    /// Adopt a finite complete row-major reference pupil image.
    pub fn replace_reference(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_reference(values)?;
        let update = write_parameter(&self.replay.prepared.buffers.reference, values);
        self.adopt(next, update)
    }

    /// Adopt a finite nonnegative incidence flux.
    pub fn replace_incidence_flux(&mut self, value: f32) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_incidence_flux(&[value])?;
        let update = write_parameter(&self.replay.prepared.buffers.incidence_flux, &[value]);
        self.adopt(next, update)
    }

    /// Validate and adopt the support, reference, incidence flux and signature together.
    pub fn replace_calibration(
        &mut self,
        support: &[bool],
        reference: &[f32],
        incidence_flux: f32,
        signature: u64,
    ) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self
            .plan
            .with_support(support)?
            .with_reference(reference)?
            .with_incidence_flux(&[incidence_flux])?
            .with_calibration_signature(&[signature])?;
        let buffers = &self.replay.prepared.buffers;
        let update = (|| {
            write_parameter(&buffers.indices, &device_indices(&next))?;
            write_parameter(&buffers.reference, reference)?;
            write_parameter(&buffers.incidence_flux, &[incidence_flux])
        })();
        self.adopt(next, update)
    }

    fn adopt(
        &mut self,
        next: ZernikePupilSignalPlan,
        update: Result<(), Error>,
    ) -> Result<(), Error> {
        // A failed DMA may have partially overwritten the device calibration.
        self.replay.faulted = matches!(update, Err(Error::Driver(_)));
        update?;
        self.plan = next;
        Ok(())
    }

    /// Adopt the signature expected on subsequent frames.
    pub fn replace_calibration_signature(&mut self, signature: u64) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        self.plan = self.plan.with_calibration_signature(&[signature])?;
        Ok(())
    }

    /// Retain calibration and the last publication. This declaration is stateless.
    pub fn reset(&mut self) {}
}
