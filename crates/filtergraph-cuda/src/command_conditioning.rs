//! Range and per-tick slew conditioning for resident FP32 commands.
use filtergraph_algorithms::{
    AlgorithmProcessResult, PdmCommandError, PdmCommandF32, PdmCommandF32Configuration,
    PdmCommandF32Workspace, PdmCommandPlan, TipTiltCommandF32, TipTiltCommandF32Configuration,
    VectorConditioningF32, VectorConditioningF32Configuration,
};

use crate::{
    Error,
    graph::byte_extent,
    resident_vector::{ResidentVector, VectorOperation},
};

/// Condition a command and publish demanded values and requested-minus-demanded feedback.
/// Both outputs and the last accepted slew state stay resident on the device.
/// Callers bind the declaration's units, schema and metadata. Use the selected
/// device's primary CUDA context and coordinate other CUDA work with graph capture.
pub struct CudaCommandConditioning {
    pub(crate) replay: ResidentVector,
}

impl CudaCommandConditioning {
    /// Prepare the physical DM command declaration with its selected command schema.
    pub fn pdm(device: usize, configuration: PdmCommandF32Configuration) -> Result<Self, Error> {
        // Validate the GPU addressable span before expanding scalar parameters.
        if configuration.actuator_count != 0 {
            byte_extent::<f32>(configuration.actuator_count)?;
        }
        let (plan, workspace, _) = PdmCommandF32::prepare(configuration)?.into_parts();
        Self::prepare(device, &plan, &workspace)
    }

    /// Prepare the two normalized-pupil tip/tilt OPD coefficients in metres.
    pub fn tip_tilt(
        device: usize,
        configuration: TipTiltCommandF32Configuration,
    ) -> Result<Self, Error> {
        let (plan, workspace, _) = TipTiltCommandF32::prepare(configuration)?.into_parts();
        Self::prepare(device, &plan, &workspace)
    }

    /// Prepare the generic vector declaration, including its schema and unit checks.
    pub fn vector(
        device: usize,
        configuration: VectorConditioningF32Configuration,
    ) -> Result<Self, Error> {
        let (plan, workspace, _) = VectorConditioningF32::prepare(configuration)?.into_parts();
        Self::prepare(device, &plan, &workspace)
    }

    fn prepare(
        device: usize,
        plan: &PdmCommandPlan<f32>,
        workspace: &PdmCommandF32Workspace,
    ) -> Result<Self, Error> {
        Ok(Self {
            replay: ResidentVector::new(
                device,
                plan.len(),
                VectorOperation::CommandConditioning(plan, workspace.initial_current()),
            )?,
        })
    }

    /// Fixed writable address of the requested vector. Finish external writes before
    /// upload, replay, or destruction. Establish device quiescence after a driver error
    /// before using any address obtained from the graph.
    pub fn requested_device_address(&self) -> u64 {
        self.replay.address(0)
    }

    /// Upload a request for subsequent replays.
    pub fn upload_requested(&mut self, requested: &[f32]) -> Result<(), Error> {
        self.replay
            .upload(0, requested, PdmCommandError::InputExtent.into())
    }

    /// Run one tick. A rejection preserves both outputs and the previous slew state.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.replay.process(|status| match status {
            1 => Some(PdmCommandError::NonFiniteInput.into()),
            2 => Some(PdmCommandError::NonFiniteOutput.into()),
            _ => None,
        })
    }

    /// Restore the cold-start slew state. Prior publications remain readable.
    pub fn reset(&mut self) {
        self.replay.reset_current();
    }

    /// Read-only address of the last accepted command. Complete external reads before
    /// replaying or dropping the graph.
    pub fn demanded_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Read-only address of the corresponding feedback. It has the same extent and
    /// read lifetime as the demanded command.
    pub fn constraint_feedback_device_address(&self) -> Result<u64, Error> {
        self.replay.feedback_device_address()
    }

    /// Copy the last accepted demanded command to the host.
    pub fn download_demanded(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(output, PdmCommandError::OutputExtent.into())
    }

    /// Copy the feedback published with the last accepted command.
    pub fn download_constraint_feedback(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_feedback(output, PdmCommandError::OutputExtent.into())
    }
}
