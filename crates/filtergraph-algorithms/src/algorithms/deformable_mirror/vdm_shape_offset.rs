//! Adopt a physical shape offset in independent VDM coordinates.
use super::{
    declared_f32_matrix_extent, pdm_engineering_offset::offset_sum, vdm_to_pdm::completion_roles,
};
use crate::algorithms::linear_algebra::multiply_row_major;
use crate::{AlgorithmPlan, VectorLinearCombinationError};
use alloc::string::String;
use alloc::{sync::Arc, vec, vec::Vec};
use core::fmt;

/// Invalid shape-calibration dimensions, direct selector, or projected values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VdmShapeOffsetPlanError {
    /// Positive matrix byte extents must fit UInt32, with active count at most full count.
    Dimensions,
    /// Supplied matrix or offset extent differs from the prepared geometry.
    Extent,
    /// Matrices, physical offsets, and projected active offsets must be finite.
    NonFinite,
    /// Each independent coordinate needs a direct unit row in the completion.
    DirectSelector,
}
impl fmt::Display for VdmShapeOffsetPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "VDM shape offset: {self:?}")
    }
}
impl core::error::Error for VdmShapeOffsetPlanError {}

// The completion is used only to find the first direct row per active coordinate.
// A general inverse is still needed when a replacement moves those rows.
#[derive(Clone, Debug)]
enum ShapeProjection {
    Zero,
    Identity,
    Dense {
        inverse: Arc<[f32]>,
        projection: Arc<[f32]>,
    },
}

impl ShapeProjection {
    fn new(full: usize, physical: usize, rows: &[usize], inverse: &[f32]) -> Self {
        if full == physical
            && inverse
                .chunks_exact(physical)
                .enumerate()
                .all(|(row, values)| {
                    values.iter().enumerate().all(|(column, value)| {
                        value.to_bits() == if row == column { 1.0f32.to_bits() } else { 0 }
                    })
                })
        {
            Self::Identity
        } else {
            Self::dense(physical, rows, inverse.into())
        }
    }

    fn dense(physical: usize, rows: &[usize], inverse: Arc<[f32]>) -> Self {
        let mut projection = Vec::with_capacity(rows.len() * physical);
        for &row in rows {
            projection.extend_from_slice(&inverse[row * physical..(row + 1) * physical]);
        }
        Self::Dense {
            inverse,
            projection: projection.into(),
        }
    }

    fn project(&self, rows: &[usize], offset: &[f32]) -> Result<Vec<f32>, VdmShapeOffsetPlanError> {
        let mut active = vec![0.0; rows.len()];
        match self {
            Self::Zero => {}
            Self::Identity => {
                // Shape adoption is a dot product starting at +0, not a bitwise copy.
                for (value, &row) in active.iter_mut().zip(rows) {
                    *value = num_traits::Float::mul_add(1.0, offset[row], 0.0);
                }
            }
            Self::Dense { projection, .. } => {
                multiply_row_major(projection, rows.len(), offset.len(), offset, &mut active);
                if active.iter().any(|v| !v.is_finite()) {
                    return Err(VdmShapeOffsetPlanError::NonFinite);
                }
            }
        }
        Ok(active)
    }
}

fn direct_rows(active: usize, completion: &[f32]) -> Result<Arc<[usize]>, VdmShapeOffsetPlanError> {
    let (selected, _) = completion_roles(active, completion);
    selected
        .into_iter()
        .collect::<Option<_>>()
        .ok_or(VdmShapeOffsetPlanError::DirectSelector)
}

/// Immutable calibrated physical-to-independent offset projection.
#[derive(Clone, Debug)]
pub struct VdmShapeOffsetPlan {
    active: usize,
    full: usize,
    physical: usize,
    rows: Arc<[usize]>,
    projection: ShapeProjection,
    controlled_actuators: Arc<[bool]>,
    shape_offset: Vec<f32>,
    active_offset: Vec<f32>,
}
/// Disposable staged independent-command output.
#[derive(Clone, Debug)]
pub struct VdmShapeOffsetWorkspace {
    candidate: Vec<f32>,
}
impl VdmShapeOffsetWorkspace {
    /// Clear scratch, retaining adopted calibration and shape.
    pub fn reset(&mut self) {
        self.candidate.fill(0.0);
    }
}
impl VdmShapeOffsetPlan {
    /// Prepare row-major completion and inverse matrices and a physical shape.
    pub fn new(
        active: usize,
        full: usize,
        physical: usize,
        completion: &[f32],
        inverse: &[f32],
        offset: &[f32],
    ) -> Result<Self, VdmShapeOffsetPlanError> {
        if active == 0 || full == 0 || physical == 0 || active > full {
            return Err(VdmShapeOffsetPlanError::Dimensions);
        }
        let nc =
            declared_f32_matrix_extent(full, active).ok_or(VdmShapeOffsetPlanError::Dimensions)?;
        let ni = declared_f32_matrix_extent(full, physical)
            .ok_or(VdmShapeOffsetPlanError::Dimensions)?;
        if completion.len() != nc || inverse.len() != ni || offset.len() != physical {
            return Err(VdmShapeOffsetPlanError::Extent);
        }
        if completion
            .iter()
            .chain(inverse)
            .chain(offset)
            .any(|v| !v.is_finite())
        {
            return Err(VdmShapeOffsetPlanError::NonFinite);
        }
        let rows = direct_rows(active, completion)?;
        let projection = ShapeProjection::new(full, physical, &rows, inverse);
        Self::prepare(full, rows, projection, offset)
    }

    fn prepare(
        full: usize,
        rows: Arc<[usize]>,
        projection: ShapeProjection,
        offset: &[f32],
    ) -> Result<Self, VdmShapeOffsetPlanError> {
        let physical = offset.len();
        let active_offset = projection.project(&rows, offset)?;
        let mut controlled = vec![false; physical];
        match &projection {
            ShapeProjection::Zero => {}
            ShapeProjection::Identity => {
                for &row in rows.iter() {
                    controlled[row] = true;
                }
            }
            ShapeProjection::Dense { projection, .. } => {
                for values in projection.chunks_exact(physical) {
                    for (used, &value) in controlled.iter_mut().zip(values) {
                        *used |= value != 0.0;
                    }
                }
            }
        }
        Ok(Self {
            active: rows.len(),
            full,
            physical,
            rows,
            projection,
            controlled_actuators: controlled.into(),
            shape_offset: offset.to_vec(),
            active_offset,
        })
    }
    /// Prepare the neutral declaration builder before calibration adoption.
    pub fn neutral(
        active: usize,
        full: usize,
        physical: usize,
    ) -> Result<Self, VdmShapeOffsetPlanError> {
        if active == 0 || full == 0 || physical == 0 || active > full {
            return Err(VdmShapeOffsetPlanError::Dimensions);
        }
        declared_f32_matrix_extent(full, active).ok_or(VdmShapeOffsetPlanError::Dimensions)?;
        declared_f32_matrix_extent(full, physical).ok_or(VdmShapeOffsetPlanError::Dimensions)?;
        Self::prepare(
            full,
            (0..active).collect(),
            ShapeProjection::Zero,
            &vec![0.0; physical],
        )
    }
    /// Copy a finite physical shape and project it using the retained calibration.
    pub fn with_shape_offset(&self, offset: &[f32]) -> Result<Self, VdmShapeOffsetPlanError> {
        if offset.len() != self.physical {
            return Err(VdmShapeOffsetPlanError::Extent);
        }
        if offset.iter().any(|v| !v.is_finite()) {
            return Err(VdmShapeOffsetPlanError::NonFinite);
        }
        Ok(Self {
            active: self.active,
            full: self.full,
            physical: self.physical,
            rows: Arc::clone(&self.rows),
            projection: self.projection.clone(),
            controlled_actuators: Arc::clone(&self.controlled_actuators),
            shape_offset: offset.to_vec(),
            active_offset: self.projection.project(&self.rows, offset)?,
        })
    }
    /// Replace the completion and rebuild its direct selector.
    pub fn with_completion(&self, completion: &[f32]) -> Result<Self, VdmShapeOffsetPlanError> {
        if completion.len() != self.active * self.full {
            return Err(VdmShapeOffsetPlanError::Extent);
        }
        if completion.iter().any(|v| !v.is_finite()) {
            return Err(VdmShapeOffsetPlanError::NonFinite);
        }
        let rows = direct_rows(self.active, completion)?;
        let projection = match &self.projection {
            ShapeProjection::Dense { inverse, .. } => {
                ShapeProjection::dense(self.physical, &rows, Arc::clone(inverse))
            }
            other => other.clone(),
        };
        Self::prepare(self.full, rows, projection, &self.shape_offset)
    }
    /// Replace the calibrated physical-to-full inverse.
    pub fn with_inverse(&self, inverse: &[f32]) -> Result<Self, VdmShapeOffsetPlanError> {
        if inverse.len() != self.full * self.physical {
            return Err(VdmShapeOffsetPlanError::Extent);
        }
        if inverse.iter().any(|v| !v.is_finite()) {
            return Err(VdmShapeOffsetPlanError::NonFinite);
        }
        let projection = ShapeProjection::new(self.full, self.physical, &self.rows, inverse);
        Self::prepare(
            self.full,
            Arc::clone(&self.rows),
            projection,
            &self.shape_offset,
        )
    }
    /// Adopted physical shape, in requested PDM-command units and order.
    pub fn shape_offset(&self) -> &[f32] {
        &self.shape_offset
    }
    /// Independent-coordinate offset selected from the calibrated inverse.
    pub fn active_offset(&self) -> &[f32] {
        &self.active_offset
    }
    /// Physical actuators that contribute to the selected inverse rows.
    pub fn controlled_actuators(&self) -> &[bool] {
        &self.controlled_actuators
    }
    /// Allocate fixed output staging during preparation.
    pub fn workspace(&self) -> VdmShapeOffsetWorkspace {
        VdmShapeOffsetWorkspace {
            candidate: vec![0.0; self.active],
        }
    }
}
impl AlgorithmPlan for VdmShapeOffsetPlan {
    type Input<'a> = &'a [f32];
    type Output<'a> = (&'a mut [f32], &'a mut [f32]);
    type Workspace = VdmShapeOffsetWorkspace;
    type Error = VectorLinearCombinationError;
    fn process<'input, 'output>(
        &self,
        (output, current): Self::Output<'output>,
        workspace: &mut Self::Workspace,
        requested: Self::Input<'input>,
    ) -> Result<(), Self::Error> {
        if requested.len() != self.active
            || output.len() != self.active
            || current.len() != self.physical
            || workspace.candidate.len() != self.active
        {
            return Err(VectorLinearCombinationError::DimensionMismatch);
        }
        // Input and sum validation is intentionally interleaved in coordinate order.
        for ((candidate, &request), &offset) in workspace
            .candidate
            .iter_mut()
            .zip(requested)
            .zip(&self.active_offset)
        {
            if !request.is_finite() {
                return Err(VectorLinearCombinationError::NonFiniteInput);
            }
            let value = offset_sum(request, offset);
            if !value.is_finite() {
                return Err(VectorLinearCombinationError::NonFiniteOutput);
            }
            *candidate = value;
        }
        output.copy_from_slice(&workspace.candidate);
        current.copy_from_slice(&self.shape_offset);
        Ok(())
    }
}
crate::filtergraph_algorithm! {
    /// Add an adopted physical shape in independent VDM coordinates before completion.
    ///
    /// See [`VdmShapeOffsetF32Configuration`] for preparation and coordinate conventions.
    pub VdmShapeOffsetF32{
        label="vdm-shape-offset-f32";
        /// Prepare [`VdmShapeOffsetF32`]. Match the adopted shape to the active VDM basis.
        /// Preserve the full VDM ordering when mapping to physical actuator coordinates.
        configuration VdmShapeOffsetF32Configuration {
            /// Active coordinates on the virtual mirror.
            active_vdm_count:usize=GraphRebuild;
            /// Virtual mirror coordinates including inactive entries.
            full_vdm_count:usize=GraphRebuild;
            /// Number of physical actuators.
            physical_actuator_count:usize=GraphRebuild;
            /// Scientific schema identifier for requested.
            requested_schema: Option<String> = GraphRebuild, default = None;
        }
        plan=VdmShapeOffsetPlan;properties=none;
        dimensions|plan,_workspace|{active=plan.active;full=plan.full;physical=plan.physical;}
        inputs{requested:f32[active]="requested",schema=crate::schemas::VDM_COMMAND_V1;}
        outputs{
            output:f32[active]="output",schema=crate::schemas::VDM_COMMAND_V1,metadata_from="requested";
            current_offset:f32[physical]="current-offset",schema=crate::schemas::requested_pdm_command_schema(configuration.requested_schema.as_deref())
                    .map_err(crate::DeclarationPreparationError::Format)?,metadata_from="requested";
        }
        parameters{
            shape_offset:f32[physical]="shape-offset",schema=crate::schemas::requested_pdm_command_schema(configuration.requested_schema.as_deref())
                    .map_err(crate::DeclarationPreparationError::Format)?,replace|plan,values|{plan.with_shape_offset(values)};
            active_to_full:f32[full,active]="active-to-full",schema=crate::schemas::ACTIVE_TO_FULL_VDM_PROJECTION_V1,replace|plan,values|{plan.with_completion(values)};
            pdm_to_vdm:f32[full,physical]="pdm-to-vdm",schema=crate::schemas::PDM_TO_VDM_PROJECTION_V1,replace|plan,values|{plan.with_inverse(values)};
        }
        parameter_error=VdmShapeOffsetPlanError;
        prepare|configuration|{let plan=VdmShapeOffsetPlan::neutral(configuration.active_vdm_count,configuration.full_vdm_count,configuration.physical_actuator_count)?;let workspace=plan.workspace();Ok((plan,workspace))}
        prepare_error=VdmShapeOffsetPlanError;
        process|plan,workspace|{plan.process((output,current_offset),workspace,requested)}
        process_error=VectorLinearCombinationError;
        sample_rejection |error| { matches!(error, VectorLinearCombinationError::NonFiniteInput) }
        reset|_plan,workspace|{workspace.reset();}
    }
}
