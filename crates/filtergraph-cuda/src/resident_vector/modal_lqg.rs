//! Captured independent-mode LQG control with device-resident state.
use filtergraph_algorithms::{AlgorithmProcessResult, ModalLqgError, ModalLqgPlan, ProcessError};

use super::{Arguments, Bindings, PublishedParameter, ResidentVector, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, kernel_slice, parameter_buffer, write_parameter},
    graph::byte_extent,
};

struct Buffers {
    residual: DeviceBuffer<f32>,
    applied_command: DeviceBuffer<f32>,
    measurement_valid: DeviceBuffer<u8>,
    coefficients: DeviceBuffer<f32>,
    initial: DeviceBuffer<f32>,
    state: [DeviceBuffer<[f32; 2]>; 2],
    reacquire: [DeviceBuffer<u8>; 2],
}

impl Bindings for Buffers {
    fn initial_current(&self) -> Option<&DeviceBuffer<f32>> {
        Some(&self.initial)
    }

    fn arguments(
        &self,
        slot: usize,
        previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let (state, reacquire) = if previous.is_some_and(|previous| previous.len() != 0) {
            (
                slice(&self.state[1 - slot]),
                slice(&self.reacquire[1 - slot]),
            )
        } else {
            (kernel_slice::<[f32; 2]>(0, 0), kernel_slice::<u8>(0, 0))
        };
        Arguments {
            slices: vec![
                slice(&self.residual),
                slice(&self.applied_command),
                slice(&self.measurement_valid),
                slice(&self.coefficients),
                state,
                reacquire,
                slice(&self.state[slot]),
                slice(&self.reacquire[slot]),
                slice(output),
                slice(status),
            ],
            scalars: vec![],
        }
    }
}

/// Float32 two-state modal LQG control with resident state for each mode.
///
/// The caller associates the applied command with the residual's exposure.
/// Successful replay uses the residual's metadata. After a driver failure,
/// establish device quiescence before reusing a device address.
pub struct CudaModalLqg {
    replay: ResidentVector<Buffers>,
    plan: PublishedParameter<ModalLqgPlan>,
}

impl CudaModalLqg {
    /// Prepare the supplied coefficients and zero initial state.
    pub fn new(device: usize, plan: &ModalLqgPlan) -> Result<Self, Error> {
        let modes = plan.mode_count();
        byte_extent::<f32>(plan.coefficients().len())?;
        let replay =
            ResidentVector::prepare(device, modes, modes, "modal_lqg_f32", |stream, _| {
                Ok(Buffers {
                    residual: DeviceBuffer::zeroed(stream, modes)?,
                    applied_command: DeviceBuffer::zeroed(stream, modes)?,
                    measurement_valid: DeviceBuffer::zeroed(stream, 1)?,
                    coefficients: parameter_buffer(stream, plan.coefficients())?,
                    initial: DeviceBuffer::zeroed(stream, 0)?,
                    state: [
                        DeviceBuffer::zeroed(stream, modes)?,
                        DeviceBuffer::zeroed(stream, modes)?,
                    ],
                    reacquire: [
                        DeviceBuffer::zeroed(stream, 1)?,
                        DeviceBuffer::zeroed(stream, 1)?,
                    ],
                })
            })?;
        Ok(Self {
            replay,
            plan: PublishedParameter::new(plan.clone()),
        })
    }

    /// Writable Float32 address for the current residual vector.
    /// Finish external writes in the prepared device's primary context before replay.
    pub fn residual_device_address(&self) -> u64 {
        self.replay.prepared.buffers.residual.cu_deviceptr()
    }

    /// Writable Float32 address for the exposure-associated applied command.
    /// Finish external writes in the prepared device's primary context before replay.
    pub fn applied_command_device_address(&self) -> u64 {
        self.replay.prepared.buffers.applied_command.cu_deviceptr()
    }

    /// Writable address for the one-byte Boolean measurement-valid port (0 or 1).
    /// Finish external writes in the prepared device's primary context before replay.
    pub fn measurement_valid_device_address(&self) -> u64 {
        self.replay
            .prepared
            .buffers
            .measurement_valid
            .cu_deviceptr()
    }

    /// Upload the current residual.
    pub fn upload_residual(&mut self, residual: &[f32]) -> Result<(), Error> {
        self.replay.upload_operand(
            |buffers| &buffers.residual,
            residual,
            ModalLqgError::from(ProcessError::InputExtent {
                expected: self.plan.adopted().mode_count(),
                actual: residual.len(),
            })
            .into(),
        )
    }

    /// Upload the exposure-associated applied command.
    pub fn upload_applied_command(&mut self, applied_command: &[f32]) -> Result<(), Error> {
        self.replay.upload_operand(
            |buffers| &buffers.applied_command,
            applied_command,
            ModalLqgError::from(ProcessError::InputExtent {
                expected: self.plan.adopted().mode_count(),
                actual: applied_command.len(),
            })
            .into(),
        )
    }

    /// Set the Boolean port controlling prediction-only or corrected processing.
    pub fn upload_measurement_valid(&mut self, valid: bool) -> Result<(), Error> {
        self.replay.upload_operand(
            |buffers| &buffers.measurement_valid,
            &[u8::from(valid)],
            Error::Invalid("prepared measurement-valid port must hold one Boolean"),
        )
    }

    /// Replace the complete row-major coefficient parameter and reset controller history.
    pub fn replace_coefficients(&mut self, coefficients: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self
            .plan
            .adopted()
            .with_row_major_coefficients(coefficients)?;
        let transfer = write_parameter(
            &self.replay.prepared.buffers.coefficients,
            next.coefficients(),
        );
        self.replay.faulted = matches!(transfer, Err(Error::Driver(_)));
        transfer?;
        self.plan.adopt(next);
        self.reset();
        Ok(())
    }

    /// Borrow the adopted controller plan.
    pub fn plan(&self) -> &ModalLqgPlan {
        self.plan.adopted()
    }

    /// Borrow the controller plan used for the last published command.
    pub fn published_plan(&self) -> Option<&ModalLqgPlan> {
        self.plan.published()
    }

    /// Step the controller, adopting its state only when the command is ready.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        let result = self.replay.process(|rank| match rank {
            1 => Some(ModalLqgError::NonFiniteInput.into()),
            2 => Some(ModalLqgError::NonFiniteOutput.into()),
            _ => None,
        })?;
        self.plan.publish();
        Ok(result)
    }

    /// Reset the state and pending reacquisition, preserving the last publication.
    pub fn reset(&mut self) {
        self.replay.reset_current();
    }

    /// Read-only address of the last published Float32 modal command.
    /// Finish external reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last published Float32 command.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        let error = ModalLqgError::from(ProcessError::OutputExtent {
            expected: self.plan.adopted().mode_count(),
            actual: output.len(),
        });
        self.replay.download_output(output, error.into())
    }
}
