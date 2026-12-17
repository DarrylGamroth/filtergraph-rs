//! Prepared CPU stages. All scratch storage belongs to the controller.
use super::{CameraControl, CameraFrame, DualControlPlan, DualStages};
use crate::{
    AlgorithmPlan, CenterOfGravityOutput, CenterOfGravityPlan, ClosedLoopCorrectionInput,
    ClosedLoopCorrectionPlan, ClosedLoopCorrectionWorkspace, DenseVectorReconstructorPlan,
    DenseVectorReconstructorWorkspace, ExecutionStrategy, IntermediateStorage, PdmCommandF32,
    PdmCommandInput, PdmCommandOutput, PdmCommandPlan, PdmCommandWorkspace, PixelSelectionPlan,
    SccChoppedResidual, SccChoppedResidualError, SccPixelResidualError, VdmShapeOffsetPlan,
    VdmShapeOffsetWorkspace, VdmToPdmPlan, VdmToPdmWorkspace, VectorLinearCombinationPlan,
    VectorLinearCombinationWorkspace, VectorOffsetPlan,
};
use alloc::{vec, vec::Vec};

/// Stage at which the CPU controller failed.
#[derive(Debug, PartialEq)]
pub enum DualStageError {
    /// Incompatible calibration sizes.
    Dimensions,
    /// Pair admission or residual rejection.
    Scc(SccChoppedResidualError),
    /// Low-order measurement failure.
    Centroid,
    /// Invalid matrix product.
    Product,
    /// Invalid modal reference update.
    Offset,
    /// Controller update or hold failure.
    Control,
    /// Invalid sum or shape offset.
    Shape,
    /// Virtual to physical actuator projection failure.
    Completion,
    /// Invalid command configuration or command rejection.
    Command,
}

struct Product {
    plan: DenseVectorReconstructorPlan,
    workspace: DenseVectorReconstructorWorkspace,
    values: Vec<f32>,
}
impl Product {
    fn new(plan: &DenseVectorReconstructorPlan) -> Self {
        Self {
            plan: plan.clone(),
            workspace: DenseVectorReconstructorWorkspace::new(plan),
            values: vec![0.; plan.rows()],
        }
    }
    fn apply(&mut self, input: &[f32]) -> Result<(), DualStageError> {
        self.workspace
            .multiply(&self.plan, &mut self.values, input)
            .map_err(|_| DualStageError::Product)
    }
}

struct Camera {
    controller: ClosedLoopCorrectionPlan<f32>,
    reference: VectorOffsetPlan,
    reconstructor: Product,
    offset: VectorLinearCombinationWorkspace,
    measured: Vec<f32>,
    telemetry: Vec<f32>,
    integrator: ClosedLoopCorrectionWorkspace<f32>,
    control: Vec<f32>,
    projection: Product,
    feedback: Product,
}

impl Camera {
    fn new(plan: &CameraControl<'_>, feedback: &DenseVectorReconstructorPlan) -> Self {
        let n = plan.controller.state_length();
        Self {
            controller: plan.controller.clone(),
            reference: plan.reference.clone(),
            reconstructor: Product::new(plan.reconstruction),
            offset: plan.reference.workspace(),
            measured: vec![0.; n],
            telemetry: vec![0.; n],
            integrator: plan.controller.workspace(),
            control: vec![0.; n],
            projection: Product::new(plan.projection),
            feedback: Product::new(feedback),
        }
    }
    fn update(&mut self, input: &[f32], valid: bool) -> Result<(), DualStageError> {
        self.reconstructor.apply(input)?;
        self.reference
            .process(
                (&mut self.measured, &mut self.telemetry),
                &mut self.offset,
                &self.reconstructor.values,
            )
            .map_err(|_| DualStageError::Offset)?;
        if valid {
            let feedback = self
                .integrator
                .last_output()
                .map(|_| self.feedback.values.as_slice());
            self.controller.process(
                &mut self.control,
                &mut self.integrator,
                ClosedLoopCorrectionInput {
                    x: &self.measured,
                    constraint_feedback: feedback,
                },
            )
        } else {
            self.integrator.hold(&mut self.control, &mut self.telemetry)
        }
        .map_err(|_| DualStageError::Control)?;
        self.projection.apply(&self.control)
    }
}

/// Selected low-order pixels and ordered centroid shared by the CPU and hybrid controllers.
pub struct LowOrderCentroid {
    selection: PixelSelectionPlan<f32>,
    centroid: CenterOfGravityPlan<f32>,
    packed: Option<alloc::boxed::Box<[f32]>>,
}

impl LowOrderCentroid {
    /// Prepare the detector support once, in calibration order.
    pub fn new(
        selection: &PixelSelectionPlan<f32>,
        centroid: &CenterOfGravityPlan<f32>,
    ) -> Result<Self, DualStageError> {
        Self::with_strategy(selection, centroid, ExecutionStrategy::Auto)
    }

    /// Choose how to feed the ordered centroid. Reserve scratch only for
    /// explicit materialization. Both paths use the same calibrated plan.
    pub fn with_strategy(
        selection: &PixelSelectionPlan<f32>,
        centroid: &CenterOfGravityPlan<f32>,
        strategy: ExecutionStrategy,
    ) -> Result<Self, DualStageError> {
        if selection.len() != centroid.len() {
            return Err(DualStageError::Dimensions);
        }
        Ok(Self {
            selection: selection.clone(),
            centroid: centroid.clone(),
            packed: (strategy == ExecutionStrategy::Materialized)
                .then(|| vec![0.; selection.len()].into_boxed_slice()),
        })
    }

    /// Storage selected for the private pixel vector.
    pub fn selection_storage(&self) -> IntermediateStorage {
        if self.packed.is_some() {
            IntermediateStorage::Materialized
        } else {
            IntermediateStorage::Direct
        }
    }

    /// Return the two offsets and their measurement gate for this exposure.
    pub fn measure(&mut self, frame: &[f32]) -> Result<([f32; 2], bool), DualStageError> {
        if frame.len() != self.selection.image_extent() {
            return Err(DualStageError::Dimensions);
        }
        let (mut xy, mut flux, mut valid) = ([0.; 2], 0., false);
        let output = CenterOfGravityOutput::new(&mut xy, &mut flux, &mut valid);
        if let Some(pixels) = &mut self.packed {
            self.selection
                .process(pixels, &mut self.selection.workspace(), frame)
                .map_err(|_| DualStageError::Dimensions)?;
            self.centroid
                .process(output, &mut self.centroid.workspace(), pixels)
        } else {
            self.centroid
                .process_selected(output, &self.selection, frame)
        }
        .map_err(|_| DualStageError::Centroid)?;
        Ok((xy, valid))
    }
}

/// CPU stages for [super::DualController]. Each camera retains its most recent
/// projected correction across arrivals from the other camera.
pub struct CpuDualStages {
    lengths: [usize; 2],
    shape_plan: VdmShapeOffsetPlan,
    completion_plan: VdmToPdmPlan<f32>,
    residual: SccChoppedResidual,
    measurement: LowOrderCentroid,
    cameras: [Camera; 2],
    sum: VectorLinearCombinationPlan,
    sum_workspace: VectorLinearCombinationWorkspace,
    combined: Vec<f32>,
    shape: VdmShapeOffsetWorkspace,
    shaped: Vec<f32>,
    shape_offset: Vec<f32>,
    completion: VdmToPdmWorkspace<f32>,
    requested: Vec<f32>,
    command: PdmCommandPlan<f32>,
    current: PdmCommandWorkspace<f32>,
    initial: Vec<f32>,
    demanded: Vec<f32>,
    published: bool,
    constraints: Vec<f32>,
    feedback: Product,
}

impl CpuDualStages {
    /// Prepare buffers and validate command limits before accepting frames.
    pub fn new(plan: DualControlPlan<'_>) -> Result<Self, DualStageError> {
        Self::with_strategy(plan, ExecutionStrategy::Auto)
    }

    /// Effective storage of the SCC and low-order selections in camera order.
    pub fn selection_storage(&self) -> [IntermediateStorage; 2] {
        [
            self.residual.selection_storage(),
            self.measurement.selection_storage(),
        ]
    }

    /// Apply one detector storage policy to both camera branches.
    pub fn with_strategy(
        plan: DualControlPlan<'_>,
        strategy: ExecutionStrategy,
    ) -> Result<Self, DualStageError> {
        if !plan.compatible() {
            return Err(DualStageError::Dimensions);
        }
        let n = plan.completion.active_vdm_size();
        let m = plan.completion.physical_actuator_extent();
        let sum =
            VectorLinearCombinationPlan::new(n, 1., 1.).map_err(|_| DualStageError::Dimensions)?;
        let (command, workspace, _) = PdmCommandF32::prepare(plan.command.clone())
            .map_err(|_| DualStageError::Command)?
            .into_parts();
        let initial = workspace.initial_current().to_vec();
        let current = command
            .workspace(&initial)
            .map_err(|_| DualStageError::Command)?;
        Ok(Self {
            cameras: core::array::from_fn(|i| Camera::new(&plan.cameras[i], plan.selectors[i])),
            measurement: LowOrderCentroid::with_strategy(
                plan.low_order_pixels,
                plan.centroid,
                strategy,
            )?,
            residual: plan.scc.clone().prepare_with_strategy(strategy),
            sum_workspace: sum.workspace(),
            sum,
            combined: vec![0.; n],
            shape: plan.shape.workspace(),
            shaped: vec![0.; n],
            shape_offset: vec![0.; m],
            completion: plan.completion.workspace(),
            requested: vec![0.; m],
            command,
            current,
            initial,
            demanded: vec![0.; m],
            published: false,
            constraints: vec![0.; m],
            feedback: Product::new(plan.feedback),
            lengths: [
                plan.scc.selection().image_extent(),
                plan.low_order_pixels.image_extent(),
            ],
            shape_plan: plan.shape.clone(),
            completion_plan: plan.completion.clone(),
        })
    }
}

impl DualStages for CpuDualStages {
    type Error = DualStageError;
    fn image_lengths(&self) -> [usize; 2] {
        self.lengths
    }
    fn scc(&mut self, frame: CameraFrame<'_>) -> Result<bool, Self::Error> {
        let measurement = match self.residual.process(frame.pixels, frame.metadata) {
            Ok((measurement, _, _)) => measurement,
            Err(SccChoppedResidualError::Residual(SccPixelResidualError::IncompletePair)) => {
                return Ok(false);
            }
            Err(e) => return Err(DualStageError::Scc(e)),
        };
        self.cameras[0].update(measurement, true)?;
        Ok(true)
    }
    fn low_order(&mut self, frame: CameraFrame<'_>) -> Result<(), Self::Error> {
        let (xy, valid) = self.measurement.measure(frame.pixels)?;
        self.cameras[1].update(&xy, valid)
    }
    fn mirror(&mut self) -> Result<(), Self::Error> {
        self.published = false;
        self.sum
            .process(
                &mut self.combined,
                &mut self.sum_workspace,
                (
                    &self.cameras[0].projection.values,
                    &self.cameras[1].projection.values,
                ),
            )
            .map_err(|_| DualStageError::Shape)?;
        self.shape_plan
            .process(
                (&mut self.shaped, &mut self.shape_offset),
                &mut self.shape,
                &self.combined,
            )
            .map_err(|_| DualStageError::Shape)?;
        self.completion_plan
            .process(&mut self.requested, &mut self.completion, &self.shaped)
            .map_err(|_| DualStageError::Completion)?;
        self.command
            .process(
                PdmCommandOutput {
                    demanded: &mut self.demanded,
                    constraint_feedback: &mut self.constraints,
                },
                &mut self.current,
                PdmCommandInput {
                    requested: &self.requested,
                },
            )
            .map_err(|_| DualStageError::Command)?;
        self.feedback.apply(&self.constraints)?;
        for camera in &mut self.cameras {
            camera.feedback.apply(&self.feedback.values)?;
        }
        self.published = true;
        Ok(())
    }
    fn demanded(&self) -> Option<&[f32]> {
        self.published.then_some(&self.demanded)
    }
    fn reset(&mut self) -> Result<(), Self::Error> {
        self.residual.reset();
        for camera in &mut self.cameras {
            camera.integrator.reset();
            camera.projection.values.fill(0.);
            camera.feedback.values.fill(0.);
        }
        self.current.restore_prepared(&self.initial);
        self.published = false;
        Ok(())
    }
}
