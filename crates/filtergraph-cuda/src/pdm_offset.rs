//! Physical DM command corrections in physical actuator order.
use std::sync::Arc;

use crate::{
    Error,
    resident_vector::{PublishedParameter, ResidentVector, VectorOperation},
};
use filtergraph_algorithms::{
    AlgorithmProcessResult, PdmEngineeringOffsetError, PdmEngineeringOffsetPlan,
    PdmEngineeringOffsetPlanError, PdmSystemFlatError, PdmSystemFlatPlan, PdmSystemFlatPlanError,
};

/// Apply a system flat, an engineering offset, or both to an FP32 physical DM command.
/// Operands remain on the selected device. Callers bind the command schema and units
/// and synchronize external users of the primary context with capture and replay.
pub struct CudaPdmOffsetGraph {
    pub(crate) replay: ResidentVector,
    flat: Option<PdmSystemFlatPlan<f32>>,
    engineering: Option<PublishedParameter<PdmEngineeringOffsetPlan<f32>>>,
}

impl CudaPdmOffsetGraph {
    /// Apply the system flat with ordinary FP32 addition.
    pub fn system_flat(device: usize, plan: &PdmSystemFlatPlan<f32>) -> Result<Self, Error> {
        Ok(Self {
            replay: ResidentVector::new(
                device,
                plan.len(),
                VectorOperation::SystemFlat(plan.system_flat()),
            )?,
            flat: Some(plan.clone()),
            engineering: None,
        })
    }

    /// Apply the engineering offset. A zero offset preserves the sign of the command.
    pub fn engineering_offset(
        device: usize,
        plan: &PdmEngineeringOffsetPlan<f32>,
    ) -> Result<Self, Error> {
        Ok(Self {
            replay: ResidentVector::new(
                device,
                plan.len(),
                VectorOperation::EngineeringOffset(plan.engineering_offset()),
            )?,
            flat: None,
            engineering: Some(PublishedParameter::new(plan.clone())),
        })
    }

    /// Apply the system flat followed by the engineering offset in the same physical
    /// command units. The rounded first-stage result must be finite at every actuator.
    pub fn system_flat_with_engineering_offset(
        device: usize,
        flat: &PdmSystemFlatPlan<f32>,
        engineering: &PdmEngineeringOffsetPlan<f32>,
    ) -> Result<Self, Error> {
        if flat.len() != engineering.len() {
            return Err(PdmEngineeringOffsetPlanError::Extent.into());
        }
        Ok(Self {
            replay: ResidentVector::new(
                device,
                flat.len(),
                VectorOperation::SystemFlatWithEngineeringOffset(
                    flat.system_flat(),
                    engineering.engineering_offset(),
                ),
            )?,
            flat: Some(flat.clone()),
            engineering: Some(PublishedParameter::new(engineering.clone())),
        })
    }

    /// Address of the writable request. Complete external writes before replay,
    /// host upload, or destruction. After a driver error, establish device quiescence
    /// before reusing an address.
    pub fn requested_device_address(&self) -> u64 {
        self.replay.address(0)
    }

    /// Upload a physical actuator command for subsequent replays.
    pub fn upload_requested(&mut self, values: &[f32]) -> Result<(), Error> {
        let error = if self.flat.is_some() {
            PdmSystemFlatError::InputExtent.into()
        } else {
            PdmEngineeringOffsetError::InputExtent.into()
        };
        self.replay.upload(0, values, error)
    }

    /// Adopt a finite system flat for subsequent frames.
    pub fn replace_system_flat(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let flat = self
            .flat
            .as_mut()
            .ok_or(Error::Invalid("graph has no system flat"))?;
        if values.len() != flat.len() {
            return Err(PdmSystemFlatPlanError::Extent.into());
        }
        let next = flat.with_system_flat(Arc::from(values))?;
        self.replay
            .upload(1, next.system_flat(), PdmSystemFlatPlanError::Extent.into())?;
        *flat = next;
        Ok(())
    }

    /// Adopt a finite engineering offset for subsequent frames.
    pub fn replace_engineering_offset(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let engineering = self
            .engineering
            .as_mut()
            .ok_or(Error::Invalid("graph has no engineering offset"))?;
        if values.len() != engineering.adopted().len() {
            return Err(PdmEngineeringOffsetPlanError::Extent.into());
        }
        let next = engineering
            .adopted()
            .with_engineering_offset(Arc::from(values))?;
        self.replay.upload(
            1 + usize::from(self.flat.is_some()),
            next.engineering_offset(),
            PdmEngineeringOffsetPlanError::Extent.into(),
        )?;
        engineering.adopt(next);
        Ok(())
    }

    /// Publish the completed command and its engineering offset together.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        let flat = self.flat.as_ref();
        let engineering = self.engineering.as_ref();
        let extent = self.replay.extent();
        let result = self.replay.process(|rank| {
            let second_stage = rank & (1 << 31) != 0;
            let index = ((rank & 0x7fff_ffff) >> 1) as usize;
            let input = rank & 1 == 0;
            if index >= extent
                || (second_stage && (flat.is_none() || engineering.is_none() || input))
            {
                return None;
            }
            Some(if flat.is_some() && !second_stage {
                if input {
                    PdmSystemFlatError::NonFiniteInput
                } else {
                    PdmSystemFlatError::NonFiniteOutput
                }
                .into()
            } else {
                if input {
                    PdmEngineeringOffsetError::NonFiniteInput
                } else {
                    PdmEngineeringOffsetError::NonFiniteOutput
                }
                .into()
            })
        })?;
        if let Some(engineering) = &mut self.engineering {
            engineering.publish();
        }
        Ok(result)
    }

    /// Read-only address of the last successful command. Finish external reads
    /// before the next replay or graph destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last successfully published command.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        let error = if self.engineering.is_some() {
            PdmEngineeringOffsetError::OutputExtent.into()
        } else {
            PdmSystemFlatError::OutputExtent.into()
        };
        self.replay.download_output(output, error)
    }

    /// Read the engineering offset used by the published command from its host snapshot.
    pub fn download_current_offset(&self, output: &mut [f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let plan = self
            .engineering
            .as_ref()
            .ok_or(Error::Invalid("graph has no engineering offset"))?
            .published()
            .ok_or(Error::Invalid("no vector has been published"))?;
        if output.len() != plan.len() {
            return Err(PdmEngineeringOffsetError::CurrentOffsetExtent.into());
        }
        output.copy_from_slice(plan.engineering_offset());
        Ok(())
    }

    /// Retain the command, adopted calibration and publication across reset.
    pub fn reset(&mut self) {}

    pub(crate) fn group_publication_slot(&mut self) -> Option<&mut usize> {
        self.replay.group_publication_slot()
    }

    pub(crate) fn accept_group_slot(&mut self, slot: usize) {
        self.replay.accept_group_slot(slot);
        if let Some(engineering) = &mut self.engineering {
            engineering.publish();
        }
    }
}
