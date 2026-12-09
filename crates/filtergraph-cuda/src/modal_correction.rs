//! Optical gain and calibrated physical-offset compensation of reconstructed modes.
use filtergraph_algorithms::{
    AlgorithmProcessResult, DeclarationParameterError, OpticalGainCorrectionError,
    OpticalGainCorrectionPlan, PhysicalOffsetReferencePlan, PhysicalOffsetReferencePlanError,
    PortError, VectorLinearCombinationError,
};

use crate::{
    Error,
    resident_vector::{PublishedParameter, ResidentVector, VectorOperation},
};

/// Apply reciprocal optical gains, compensate a residual for a physical offset, or do both.
/// Callers bind the vectors to compatible scientific coordinates, schemas and units.
/// Only prepared per-coordinate corrections are uploaded. The physical offset associated
/// with the published frame is available from an immutable host snapshot.
pub struct CudaModalCorrection {
    replay: ResidentVector,
    optical: bool,
    reference: Option<PublishedParameter<PhysicalOffsetReferencePlan>>,
}

impl CudaModalCorrection {
    /// Multiply reconstructed modes by their prepared reciprocal optical gains.
    pub fn optical_gain(
        device: usize,
        plan: &OpticalGainCorrectionPlan<f32>,
    ) -> Result<Self, Error> {
        Ok(Self {
            replay: ResidentVector::new(
                device,
                plan.len(),
                VectorOperation::OpticalGainCorrection(plan.reciprocal_corrections()),
            )?,
            optical: true,
            reference: None,
        })
    }

    /// Add the calibrated reference correction and publish its matched physical offset.
    pub fn physical_offset_reference(
        device: usize,
        plan: &PhysicalOffsetReferencePlan,
    ) -> Result<Self, Error> {
        Ok(Self {
            replay: ResidentVector::new(
                device,
                plan.correction().len(),
                VectorOperation::PhysicalOffsetReference(plan.correction()),
            )?,
            optical: false,
            reference: Some(PublishedParameter::new(plan.clone())),
        })
    }

    /// Apply optical gain then physical-offset reference in one kernel. The reference
    /// plan's residual coordinates must match the reconstructed modes. Each optical
    /// product rounds to FP32 and must be finite before adding the reference correction.
    pub fn optical_gain_with_physical_offset_reference(
        device: usize,
        optical: &OpticalGainCorrectionPlan<f32>,
        reference: &PhysicalOffsetReferencePlan,
    ) -> Result<Self, Error> {
        if optical.len() != reference.correction().len() {
            return Err(VectorLinearCombinationError::DimensionMismatch.into());
        }
        Ok(Self {
            replay: ResidentVector::new(
                device,
                optical.len(),
                VectorOperation::OpticalGainWithPhysicalOffsetReference(
                    optical.reciprocal_corrections(),
                    reference.correction(),
                ),
            )?,
            optical: true,
            reference: Some(PublishedParameter::new(reference.clone())),
        })
    }

    /// Fixed writable device address for an upstream producer. Coordinate capture
    /// with other users of the device's primary context. Complete external writes
    /// before replay, host upload or destruction. After a driver failure, establish
    /// device quiescence before reusing any address obtained from this graph.
    pub fn input_device_address(&self) -> u64 {
        self.replay.address(0)
    }

    /// Upload reconstructed modes or the standalone reference declaration's residual.
    pub fn upload_input(&mut self, values: &[f32]) -> Result<(), Error> {
        let error = if self.optical {
            OpticalGainCorrectionError::InputExtent {
                expected: self.replay.extent(),
                actual: values.len(),
            }
            .into()
        } else {
            VectorLinearCombinationError::DimensionMismatch.into()
        };
        self.replay.upload(0, values, error)
    }

    /// Validate and adopt a complete set of physical optical gains.
    pub fn replace_optical_gains(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        if !self.optical {
            return Err(Error::Invalid("graph has no optical gain correction"));
        }
        let expected = self.replay.extent();
        if values.len() != expected {
            return Err(Error::OpticalGainParameter(
                DeclarationParameterError::Port(PortError::Extent {
                    expected,
                    actual: values.len(),
                }),
            ));
        }
        let next =
            OpticalGainCorrectionPlan::new(values).map_err(DeclarationParameterError::Algorithm)?;
        self.replay.upload(
            1,
            next.reciprocal_corrections(),
            VectorLinearCombinationError::DimensionMismatch.into(),
        )
    }

    /// Adopt a physical offset and its recomputed residual correction.
    pub fn replace_offset(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replace_reference(values, |plan, values| {
            if values.len() != plan.offset().len() {
                return Err(PhysicalOffsetReferencePlanError::Extent);
            }
            plan.with_offset(values)
        })
    }

    /// Replace the row-major physical-to-modal factor Q and recompute the correction.
    pub fn replace_physical_to_modes(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replace_reference(values, PhysicalOffsetReferencePlan::with_physical_to_modes)
    }

    /// Replace the row-major modal-to-reference factor C and recompute the correction.
    pub fn replace_modes_to_reference(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replace_reference(values, PhysicalOffsetReferencePlan::with_modes_to_reference)
    }

    fn replace_reference(
        &mut self,
        values: &[f32],
        update: fn(
            &PhysicalOffsetReferencePlan,
            &[f32],
        )
            -> Result<PhysicalOffsetReferencePlan, PhysicalOffsetReferencePlanError>,
    ) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let reference = self
            .reference
            .as_mut()
            .ok_or(Error::Invalid("graph has no physical offset reference"))?;
        let next = update(reference.adopted(), values)?;
        self.replay.upload(
            1 + usize::from(self.optical),
            next.correction(),
            PhysicalOffsetReferencePlanError::Extent.into(),
        )?;
        reference.adopt(next);
        Ok(())
    }

    /// Publish the output and its associated physical offset after both stages succeed.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        let extent = self.replay.extent();
        let result = self.replay.process(|rank| {
            if self.optical {
                // The high bit sorts every reference-stage reject after all optical modes.
                if rank == 1 << 31 && self.reference.is_some() {
                    return Some(VectorLinearCombinationError::NonFiniteOutput.into());
                }
                let mode = (rank / 2) as usize;
                if mode >= extent {
                    return None;
                }
                Some(
                    if rank & 1 == 0 {
                        OpticalGainCorrectionError::NonFiniteInput { mode }
                    } else {
                        OpticalGainCorrectionError::NonFiniteOutput { mode }
                    }
                    .into(),
                )
            } else {
                match rank {
                    0 => Some(VectorLinearCombinationError::NonFiniteInput.into()),
                    1 => Some(VectorLinearCombinationError::NonFiniteOutput.into()),
                    _ => None,
                }
            }
        })?;
        if let Some(reference) = &mut self.reference {
            reference.publish();
        }
        Ok(result)
    }

    /// Read-only published device address. Finish consuming it before replay or drop.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last published corrected or compensated residual.
    pub fn download_output(&mut self, values: &mut [f32]) -> Result<(), Error> {
        let error = if self.reference.is_some() {
            VectorLinearCombinationError::DimensionMismatch.into()
        } else {
            OpticalGainCorrectionError::OutputExtent {
                expected: self.replay.extent(),
                actual: values.len(),
            }
            .into()
        };
        self.replay.download_output(values, error)
    }

    /// Read the exact physical offset used in the last successful reference operation.
    pub fn download_physical_offset(&self, values: &mut [f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let plan = self
            .reference
            .as_ref()
            .ok_or(Error::Invalid("graph has no physical offset reference"))?
            .published()
            .ok_or(Error::Invalid("no vector has been published"))?;
        if values.len() != plan.offset().len() {
            return Err(VectorLinearCombinationError::DimensionMismatch.into());
        }
        values.copy_from_slice(plan.offset());
        Ok(())
    }

    /// Retain the input, calibration and last publication. Replay overwrites scratch.
    pub fn reset(&mut self) {}
}
