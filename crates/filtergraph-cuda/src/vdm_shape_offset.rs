//! Device-resident VDM shape offset application.

use filtergraph_algorithms::{
    AlgorithmProcessResult, VdmShapeOffsetPlan, VdmShapeOffsetPlanError,
    VectorLinearCombinationError,
};

use crate::{
    Error,
    resident_vector::{PublishedParameter, ResidentVector, VectorOperation},
};

/// Apply a calibrated physical shape offset in independent VDM coordinates.
///
/// The host plan computes the projection on preparation and parameter replacement.
/// Replay applies the projected offset on the device and publishes the output and
/// associated physical shape together. External producers and consumers use the
/// selected device's primary CUDA context and coordinate synchronization with
/// uploads, capture and replay. After a driver failure, establish device quiescence
/// before reusing any previously obtained address.
pub struct CudaVdmShapeOffset {
    vector: ResidentVector,
    plan: PublishedParameter<VdmShapeOffsetPlan>,
}

impl CudaVdmShapeOffset {
    /// Prepare device buffers and graphs for an existing VDM shape offset plan.
    pub fn new(device: usize, plan: &VdmShapeOffsetPlan) -> Result<Self, Error> {
        let active = plan.active_offset();
        Ok(Self {
            vector: ResidentVector::new(
                device,
                active.len(),
                VectorOperation::EngineeringOffset(active),
            )?,
            plan: PublishedParameter::new(plan.clone()),
        })
    }

    /// Return the CUDA device address of the requested independent VDM command.
    pub fn requested_device_address(&self) -> u64 {
        self.vector.address(0)
    }

    /// Copy a requested independent VDM command to the device.
    pub fn upload_requested(&mut self, requested: &[f32]) -> Result<(), Error> {
        self.vector.upload(
            0,
            requested,
            VectorLinearCombinationError::DimensionMismatch.into(),
        )
    }

    fn failure(extent: usize, rank: u32) -> Option<Error> {
        // The kernel orders failures by coordinate, with input before sum.
        if (rank / 2) as usize >= extent {
            return None;
        }
        let failure = if rank.is_multiple_of(2) {
            VectorLinearCombinationError::NonFiniteInput
        } else {
            VectorLinearCombinationError::NonFiniteOutput
        };
        Some(failure.into())
    }

    pub(crate) fn request_rejection(&self, rank: u32) -> Option<Error> {
        Self::failure(self.plan.adopted().active_offset().len(), rank).filter(|error| {
            matches!(
                error,
                Error::Vector(VectorLinearCombinationError::NonFiniteInput)
            )
        })
    }

    /// Apply the adopted shape and publish both outputs on success.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        let extent = self.plan.adopted().active_offset().len();
        let result = self.vector.process(|rank| Self::failure(extent, rank))?;
        self.plan.publish();
        Ok(result)
    }

    /// Return the read-only address of the last published output. Complete any
    /// external reads before the next replay or graph destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.vector.output_device_address()
    }

    /// Copy the last published independent VDM command to the host.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.vector.download_output(
            output,
            VectorLinearCombinationError::DimensionMismatch.into(),
        )
    }

    /// Copy the physical shape used by the last successful frame.
    pub fn download_current_offset(&self, output: &mut [f32]) -> Result<(), Error> {
        self.vector.ensure_healthy()?;
        let published = self
            .plan
            .published()
            .ok_or(Error::Invalid("no vector has been published"))?;
        if output.len() != published.shape_offset().len() {
            return Err(VectorLinearCombinationError::DimensionMismatch.into());
        }
        output.copy_from_slice(published.shape_offset());
        Ok(())
    }

    /// Adopt a physical shape and upload its projection for subsequent frames.
    pub fn replace_shape_offset(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replace(values, VdmShapeOffsetPlan::with_shape_offset)
    }

    /// Adopt the row-major completion matrix and rebuild the direct selector.
    pub fn replace_completion(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replace(values, VdmShapeOffsetPlan::with_completion)
    }

    /// Adopt the row-major physical-to-full inverse and upload the new projection.
    pub fn replace_inverse(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replace(values, VdmShapeOffsetPlan::with_inverse)
    }

    fn replace(
        &mut self,
        values: &[f32],
        update: fn(
            &VdmShapeOffsetPlan,
            &[f32],
        ) -> Result<VdmShapeOffsetPlan, VdmShapeOffsetPlanError>,
    ) -> Result<(), Error> {
        self.vector.ensure_healthy()?;
        let next = update(self.plan.adopted(), values)?;
        self.vector.upload(
            1,
            next.active_offset(),
            VdmShapeOffsetPlanError::Extent.into(),
        )?;
        self.plan.adopt(next);
        Ok(())
    }

    /// Reset disposable state. Each replay overwrites its candidate output and
    /// status, retaining the request, adopted calibration and last publication.
    pub fn reset(&mut self) {}
}

impl CudaVdmShapeOffset {
    pub(crate) fn group_publication_slot(&mut self) -> Option<&mut usize> {
        self.vector.group_publication_slot()
    }

    pub(crate) fn accept_group_slot(&mut self, slot: usize) {
        self.vector.accept_group_slot(slot);
        self.plan.publish();
    }

    pub(crate) fn group_step(
        &self,
        phase: crate::group::Phase,
    ) -> Result<crate::group::Step<'_>, Error> {
        self.vector.vector_step(phase, false)
    }
}
