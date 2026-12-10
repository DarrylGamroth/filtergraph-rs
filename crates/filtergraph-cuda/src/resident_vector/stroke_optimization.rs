//! Resident PDM stroke optimization in calibrated null modes.
use filtergraph_algorithms::{
    AlgorithmProcessResult, PdmStrokeOptimizationError, PdmStrokeOptimizationPlan,
};

use super::{
    Arguments, Bindings, Companion, ResidentVector, pyramid_reconstruction::column_major, slice,
};
use crate::{
    Error,
    driver::{DeviceBuffer, parameter_buffer, write_parameter},
    graph::{byte_extent, operations::THREADS},
};

struct Buffers {
    requested: DeviceBuffer<f32>,
    preferred: DeviceBuffer<f32>,
    command_to_null_modes: DeviceBuffer<f32>,
    null_modes_to_command: DeviceBuffer<f32>,
    modes: DeviceBuffer<f32>,
}

impl Bindings for Buffers {
    fn arguments(
        &self,
        _slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        optimized: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.requested),
                slice(&self.modes),
                slice(&self.null_modes_to_command),
                slice(optimized),
                slice(status),
            ],
            scalars: Vec::new(),
        }
    }

    fn companion_arguments(
        &self,
        _slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        _output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.requested),
                slice(&self.preferred),
                slice(&self.command_to_null_modes),
                slice(&self.modes),
                slice(status),
            ],
            scalars: vec![self.modes.len() as u32],
        }
    }

    fn companion_blocks(&self) -> u32 {
        (self.requested.len().max(self.modes.len()) as u32).div_ceil(THREADS)
    }
}

/// Remove the calibrated physical-command null modes from requested PDM commands.
pub struct CudaPdmStrokeOptimization {
    replay: ResidentVector<Buffers>,
    plan: PdmStrokeOptimizationPlan<f32>,
}

impl CudaPdmStrokeOptimization {
    /// Prepare the two resident calibrated maps and frame buffers.
    pub fn new(device: usize, plan: &PdmStrokeOptimizationPlan<f32>) -> Result<Self, Error> {
        let count = plan.len();
        let modes = plan.null_mode_count();
        byte_extent::<f32>(plan.command_to_null_modes().len())?;
        let replay = ResidentVector::prepare_with_companion(
            device,
            count,
            count,
            "pdm_stroke_optimized_f32",
            Some(Companion::Before("pdm_stroke_null_modes_f32")),
            |stream, _module| {
                Ok(Buffers {
                    requested: DeviceBuffer::zeroed(stream, count)?,
                    preferred: parameter_buffer(stream, plan.preferred_command())?,
                    command_to_null_modes: parameter_buffer(
                        stream,
                        &column_major(plan.command_to_null_modes(), modes, count),
                    )?,
                    null_modes_to_command: parameter_buffer(
                        stream,
                        &column_major(plan.null_modes_to_command(), count, modes),
                    )?,
                    modes: DeviceBuffer::zeroed(stream, modes)?,
                })
            },
        )?;
        Ok(Self {
            replay,
            plan: plan.clone(),
        })
    }

    /// Writable input address in the prepared CUDA primary context.
    ///
    /// Complete external writes before replay, host upload or destruction.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.requested.cu_deviceptr()
    }

    /// Upload one complete requested physical command.
    pub fn upload_input(&mut self, requested: &[f32]) -> Result<(), Error> {
        self.replay.upload_operand(
            |b| &b.requested,
            requested,
            PdmStrokeOptimizationError::InputExtent.into(),
        )
    }

    /// Project the command through the calibrated null modes and publish the residual.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.replay.process(|rank| match rank {
            1 => Some(PdmStrokeOptimizationError::NonFiniteInput.into()),
            2 => Some(PdmStrokeOptimizationError::NonFiniteOutput.into()),
            _ => None,
        })
    }

    /// Read-only address of the last optimized command in the primary context.
    ///
    /// Fetch it after each success and complete reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last successfully optimized command.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(output, PdmStrokeOptimizationError::OutputExtent.into())
    }

    /// Replace the preferred command in the declared actuator order.
    pub fn replace_preferred_command(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_preferred_command(values.into())?;
        let update = write_parameter(&self.replay.prepared.buffers.preferred, values);
        self.adopt(next, update)
    }

    /// Replace the row-major command-to-null-mode coefficients.
    pub fn replace_command_to_null_modes(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_command_to_null_modes(values.into())?;
        let packed = column_major(values, self.plan.null_mode_count(), self.plan.len());
        let update = write_parameter(&self.replay.prepared.buffers.command_to_null_modes, &packed);
        self.adopt(next, update)
    }

    /// Replace the row-major null-mode-to-command coefficients.
    pub fn replace_null_modes_to_command(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_null_modes_to_command(values.into())?;
        let packed = column_major(values, self.plan.len(), self.plan.null_mode_count());
        let update = write_parameter(&self.replay.prepared.buffers.null_modes_to_command, &packed);
        self.adopt(next, update)
    }

    fn adopt(
        &mut self,
        next: PdmStrokeOptimizationPlan<f32>,
        update: Result<(), Error>,
    ) -> Result<(), Error> {
        self.replay.faulted = matches!(update, Err(Error::Driver(_)));
        update?;
        self.plan = next;
        Ok(())
    }

    /// Stateless reset retains calibration and the last publication.
    pub fn reset(&mut self) {}
}
