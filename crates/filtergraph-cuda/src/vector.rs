//! Device-resident, failure-atomic FP32 vector operations.
use filtergraph_algorithms::{
    AlgorithmProcessResult, VectorLinearCombinationError, VectorLinearCombinationPlan,
    VectorOffsetPlan,
};

use crate::{
    Error,
    resident_vector::{PublishedParameter, ResidentVector, VectorOperation},
};

/// Prepared vector arithmetic with GPU-resident operands and published output.
///
/// Upload inputs when they change. Each synchronous replay reads back a four-byte
/// status. Successful replays publish a device buffer by switching slots. A rejection
/// leaves the previous output and current-offset publication available to the caller.
/// The caller associates input and output vectors with their scientific schema and
/// metadata. External producers and consumers must use the selected device's primary
/// CUDA context. Coordinate device-wide synchronization with capture. After a driver
/// failure, establish device quiescence before reusing any previously obtained address.
pub struct CudaVectorGraph {
    replay: ResidentVector,
    right: bool,
    offset: Option<PublishedParameter<VectorOffsetPlan>>,
}
impl CudaVectorGraph {
    /// Evaluate `fma(left_scale, left, right_scale * right)` in FP32.
    pub fn linear_combination(
        device: usize,
        plan: &VectorLinearCombinationPlan,
    ) -> Result<Self, Error> {
        Ok(Self {
            replay: ResidentVector::new(
                device,
                plan.extent(),
                VectorOperation::LinearCombination(plan.scales()),
            )?,
            right: true,
            offset: None,
        })
    }

    /// Add the plan's adopted offset to the requested vector (the left input).
    pub fn offset(device: usize, plan: &VectorOffsetPlan) -> Result<Self, Error> {
        Ok(Self {
            replay: ResidentVector::new(
                device,
                plan.offset().len(),
                VectorOperation::Offset(plan.offset()),
            )?,
            right: false,
            offset: Some(PublishedParameter::new(plan.clone())),
        })
    }

    /// Apply both declarations in one kernel. The intermediate combination is rounded
    /// and checked at the same FP32 boundary as a separate combination declaration.
    pub fn linear_combination_with_offset(
        device: usize,
        combination: &VectorLinearCombinationPlan,
        offset: &VectorOffsetPlan,
    ) -> Result<Self, Error> {
        if combination.extent() != offset.offset().len() {
            return Err(VectorLinearCombinationError::DimensionMismatch.into());
        }
        Ok(Self {
            replay: ResidentVector::new(
                device,
                combination.extent(),
                VectorOperation::LinearCombinationWithOffset(combination.scales(), offset.offset()),
            )?,
            right: true,
            offset: Some(PublishedParameter::new(offset.clone())),
        })
    }

    /// Fixed CUDA address of the left (or requested) input, for an external GPU producer.
    /// The graph owns the allocation of FP32 values covering the prepared plan's
    /// extent in the selected primary context.
    /// Finish external writes before replaying, uploading to, or dropping this graph.
    pub fn left_device_address(&self) -> u64 {
        self.replay.address(0)
    }

    /// Fixed CUDA address of the right FP32 input, when present. It has the same
    /// extent, device and synchronization requirements as the left input.
    pub fn right_device_address(&self) -> Option<u64> {
        self.right.then(|| self.replay.address(1))
    }

    /// Upload the left operand or, for offset alone, the requested vector.
    pub fn upload_left(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.upload(
            0,
            values,
            VectorLinearCombinationError::DimensionMismatch.into(),
        )
    }

    /// Upload the right operand of a linear combination.
    pub fn upload_right(&mut self, values: &[f32]) -> Result<(), Error> {
        if !self.right {
            return Err(Error::Invalid("offset has no right input"));
        }
        self.replay.upload(
            1,
            values,
            VectorLinearCombinationError::DimensionMismatch.into(),
        )
    }

    /// Replace the offset used by subsequent replays. The published current offset
    /// changes only after a frame using this replacement succeeds.
    pub fn replace_offset(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let offset = self
            .offset
            .as_mut()
            .ok_or(Error::Invalid("combination has no offset"))?;
        let next = offset.adopted().with_offset(values)?;
        self.replay.upload(
            1 + usize::from(self.right),
            next.offset(),
            VectorLinearCombinationError::DimensionMismatch.into(),
        )?;
        offset.adopt(next);
        Ok(())
    }
    /// Run one frame with the current operands. Each success publishes both
    /// the output and (when applicable) the offset used for this frame.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        let result = self.replay.process(|status| match status {
            1 => Some(VectorLinearCombinationError::NonFiniteInput.into()),
            2 => Some(VectorLinearCombinationError::NonFiniteOutput.into()),
            _ => None,
        })?;
        if let Some(offset) = &mut self.offset {
            offset.publish();
        }
        Ok(result)
    }
    /// Return the CUDA device address of the last successfully published vector.
    /// External consumers must treat it as read-only, use the selected primary context,
    /// and finish consuming it before the next replay or destruction of this graph.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }
    /// Copy the last published vector to the host on request.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.replay.download_output(
            output,
            VectorLinearCombinationError::DimensionMismatch.into(),
        )
    }
    /// Copy the immutable host snapshot associated with the last successful frame.
    pub fn download_current_offset(&self, output: &mut [f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let published = self
            .offset
            .as_ref()
            .ok_or(Error::Invalid("combination has no offset"))?
            .published()
            .ok_or(Error::Invalid("no vector has been published"))?;
        if output.len() != published.offset().len() {
            return Err(VectorLinearCombinationError::DimensionMismatch.into());
        }
        output.copy_from_slice(published.offset());
        Ok(())
    }

    /// Retain the adopted parameters and publication. Replay overwrites each candidate.
    pub fn reset(&mut self) {}
}

impl CudaVectorGraph {
    pub(crate) fn group_publication_slot(&mut self) -> Option<&mut usize> {
        self.replay.group_publication_slot()
    }

    pub(crate) fn accept_group_slot(&mut self, slot: usize) {
        self.replay.accept_group_slot(slot);
        if let Some(offset) = &mut self.offset {
            offset.publish();
        }
    }

    pub(crate) fn group_step(
        &self,
        phase: crate::group::Phase,
    ) -> Result<crate::group::Step<'_>, Error> {
        self.replay.vector_step(phase, self.right)
    }
}
