//! Prepared device-rate physical-DM actuator-value conditioning.

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::{fmt, mem};

use num_traits::NumCast;

use crate::schemas::{
    DEMANDED_PDM_COMMAND_V1, TIP_TILT_OPD_COEFFICIENTS_M_V1, pdm_command_schemas,
    same_pdm_command_units,
};
use crate::{
    AlgorithmPlan, InterActuatorStrokeLimitPlan, MatrixElement, NoWorkspace,
    PdmCommandPowerLimitPlan, PdmStrokeOptimizationError, PdmStrokeOptimizationPlan,
    PdmStrokeOptimizationWorkspace, ScalarOrVector, ScalarOrVectorExtentError,
};

pub(super) mod slew;

/// Invalid prepared PDM command configuration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PdmCommandPlanError {
    /// At least one physical actuator is required.
    Empty,
    /// Prepared arrays do not have the PDM extent.
    Extent,
    /// A prepared value is not finite.
    NonFiniteConfiguration,
    /// A lower actuator limit exceeds its upper limit.
    InvalidActuatorRange,
    /// A per-tick slew limit is negative.
    InvalidSlewLimit,
    /// A selected command-power plan has the wrong PDM extent.
    CommandPowerLimitExtent,
    /// A selected inter-actuator stroke plan has the wrong PDM extent.
    InterActuatorStrokeLimitExtent,
    /// A selected stroke-optimization plan has the wrong PDM extent.
    StrokeOptimizationExtent,
    /// A radial constraint was selected for actuator ranges that exclude zero.
    ConstraintOriginOutsideRange,
}

impl fmt::Display for PdmCommandPlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => formatter.write_str("PDM actuator extent must be nonempty"),
            Self::Extent => formatter.write_str("PDM prepared-array extent is invalid"),
            Self::NonFiniteConfiguration => {
                formatter.write_str("PDM command configuration must be finite")
            }
            Self::InvalidActuatorRange => {
                formatter.write_str("PDM lower actuator limit exceeds upper limit")
            }
            Self::InvalidSlewLimit => {
                formatter.write_str("PDM per-tick slew limits must be nonnegative")
            }
            Self::CommandPowerLimitExtent => {
                formatter.write_str("PDM command-power limit extent is invalid")
            }
            Self::InterActuatorStrokeLimitExtent => {
                formatter.write_str("PDM inter-actuator stroke-limit extent is invalid")
            }
            Self::StrokeOptimizationExtent => {
                formatter.write_str("PDM stroke-optimization extent is invalid")
            }
            Self::ConstraintOriginOutsideRange => {
                formatter.write_str("PDM actuator ranges must contain zero for radial limits")
            }
        }
    }
}

impl core::error::Error for PdmCommandPlanError {}

/// Invalid initial PDM slew state.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PdmCommandWorkspaceError {
    /// The initial command has the wrong PDM extent.
    InitialCurrentExtent,
    /// The initial command contains a non-finite value.
    NonFiniteInitialCurrent,
    /// The initial command violates an actuator-range limit.
    InitialCurrentOutsideRange,
    /// The initial command exceeds the selected command-power limit.
    InitialCurrentExceedsCommandPower,
    /// The initial command exceeds a selected inter-actuator stroke limit.
    InitialCurrentExceedsInterActuatorStroke,
}

impl fmt::Display for PdmCommandWorkspaceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InitialCurrentExtent => {
                formatter.write_str("initial PDM command extent is invalid")
            }
            Self::NonFiniteInitialCurrent => {
                formatter.write_str("initial PDM command must be finite")
            }
            Self::InitialCurrentOutsideRange => {
                formatter.write_str("initial PDM command violates actuator limits")
            }
            Self::InitialCurrentExceedsCommandPower => {
                formatter.write_str("initial PDM command exceeds the command-power limit")
            }
            Self::InitialCurrentExceedsInterActuatorStroke => {
                formatter.write_str("initial PDM command exceeds an inter-actuator stroke limit")
            }
        }
    }
}

impl core::error::Error for PdmCommandWorkspaceError {}

/// Invalid PDM command input, output, or result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PdmCommandError {
    /// An input vector has the wrong PDM extent.
    InputExtent,
    /// An output vector has the wrong PDM extent.
    OutputExtent,
    /// The workspace was prepared for incompatible command dimensions.
    WorkspaceExtent,
    /// An input contains a non-finite value.
    NonFiniteInput,
    /// The calculation produced a non-finite value.
    NonFiniteOutput,
}

impl fmt::Display for PdmCommandError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputExtent => formatter.write_str("PDM command input extent is invalid"),
            Self::OutputExtent => formatter.write_str("PDM command output extent is invalid"),
            Self::WorkspaceExtent => formatter.write_str("PDM command workspace extent is invalid"),
            Self::NonFiniteInput => formatter.write_str("PDM command input must be finite"),
            Self::NonFiniteOutput => {
                formatter.write_str("PDM command calculation produced a non-finite value")
            }
        }
    }
}

impl core::error::Error for PdmCommandError {}

/// Inputs for one physical-DM command tick.
#[derive(Clone, Copy, Debug)]
pub struct PdmCommandInput<'a, T> {
    /// Complete requested command in physical-actuator order.
    pub requested: &'a [T],
}

/// Outputs from one physical-DM command tick.
#[derive(Debug)]
pub struct PdmCommandOutput<'a, T> {
    /// Physical command after selected stroke optimization and actuator,
    /// slew, command-power, and inter-actuator stroke limits.
    pub demanded: &'a mut [T],
    /// Requested-minus-demanded command in physical-actuator order.
    pub constraint_feedback: &'a mut [T],
}

/// Prepared physical-actuator command conditioning.
#[derive(Clone, Debug, PartialEq)]
pub struct PdmCommandPlan<T> {
    pdm_size: usize,
    lower_limits: Arc<[T]>,
    upper_limits: Arc<[T]>,
    slew_limits: Option<Arc<[T]>>,
    stroke_optimization: Option<PdmStrokeOptimizationPlan<T>>,
    command_power_limit: Option<PdmCommandPowerLimitPlan<T>>,
    inter_actuator_stroke_limit: Option<InterActuatorStrokeLimitPlan<T>>,
}

impl<T> PdmCommandPlan<T>
where
    T: MatrixElement + NumCast + 'static,
{
    /// Prepares range and optional per-tick slew operations.
    pub fn new(
        lower_limits: Arc<[T]>,
        upper_limits: Arc<[T]>,
        slew_limits: Option<Arc<[T]>>,
    ) -> Result<Self, PdmCommandPlanError> {
        let pdm_size = lower_limits.len();
        if pdm_size == 0 {
            return Err(PdmCommandPlanError::Empty);
        }
        if upper_limits.len() != pdm_size
            || slew_limits
                .as_ref()
                .is_some_and(|limits| limits.len() != pdm_size)
        {
            return Err(PdmCommandPlanError::Extent);
        }
        if lower_limits
            .iter()
            .chain(upper_limits.iter())
            .chain(slew_limits.iter().flat_map(|limits| limits.iter()))
            .any(|value| !value.is_finite())
        {
            return Err(PdmCommandPlanError::NonFiniteConfiguration);
        }
        if lower_limits
            .iter()
            .zip(upper_limits.iter())
            .any(|(&lower, &upper)| {
                if slew_limits.is_some() {
                    slew::order(lower) > slew::order(upper)
                } else {
                    lower > upper
                }
            })
        {
            return Err(PdmCommandPlanError::InvalidActuatorRange);
        }
        if slew_limits
            .as_ref()
            .is_some_and(|limits| limits.iter().any(|&limit| slew::order(limit) < 0))
        {
            return Err(PdmCommandPlanError::InvalidSlewLimit);
        }
        Ok(Self {
            pdm_size,
            lower_limits,
            upper_limits,
            slew_limits,
            stroke_optimization: None,
            command_power_limit: None,
            inter_actuator_stroke_limit: None,
        })
    }

    /// Returns the physical-actuator extent.
    pub fn len(&self) -> usize {
        self.pdm_size
    }

    /// Returns whether the physical-actuator extent is zero.
    pub fn is_empty(&self) -> bool {
        self.pdm_size == 0
    }

    /// Returns the lower physical-actuator command limits.
    pub fn lower_limits(&self) -> &[T] {
        &self.lower_limits
    }

    /// Returns the upper physical-actuator command limits.
    pub fn upper_limits(&self) -> &[T] {
        &self.upper_limits
    }

    /// Returns the optional per-tick physical-actuator slew limits.
    pub fn slew_limits(&self) -> Option<&[T]> {
        self.slew_limits.as_deref()
    }

    /// Selects a prepared total command-power projection.
    pub fn with_command_power_limit(
        mut self,
        limit: PdmCommandPowerLimitPlan<T>,
    ) -> Result<Self, PdmCommandPlanError> {
        if limit.len() != self.pdm_size {
            return Err(PdmCommandPlanError::CommandPowerLimitExtent);
        }
        self.require_constraint_origin()?;
        self.command_power_limit = Some(limit);
        Ok(self)
    }

    /// Selects a prepared physical inter-actuator stroke projection.
    pub fn with_inter_actuator_stroke_limit(
        mut self,
        limit: InterActuatorStrokeLimitPlan<T>,
    ) -> Result<Self, PdmCommandPlanError> {
        if limit.len() != self.pdm_size {
            return Err(PdmCommandPlanError::InterActuatorStrokeLimitExtent);
        }
        self.require_constraint_origin()?;
        self.inter_actuator_stroke_limit = Some(limit);
        Ok(self)
    }

    /// Selects calibrated physical-command null-mode stroke optimization.
    pub fn with_stroke_optimization(
        mut self,
        optimization: PdmStrokeOptimizationPlan<T>,
    ) -> Result<Self, PdmCommandPlanError> {
        if optimization.len() != self.pdm_size {
            return Err(PdmCommandPlanError::StrokeOptimizationExtent);
        }
        self.stroke_optimization = Some(optimization);
        Ok(self)
    }

    /// Returns the selected total command-power projection, if any.
    pub fn command_power_limit(&self) -> Option<&PdmCommandPowerLimitPlan<T>> {
        self.command_power_limit.as_ref()
    }

    /// Returns the selected inter-actuator stroke projection, if any.
    pub fn inter_actuator_stroke_limit(&self) -> Option<&InterActuatorStrokeLimitPlan<T>> {
        self.inter_actuator_stroke_limit.as_ref()
    }

    /// Returns the selected calibrated stroke optimization, if any.
    pub fn stroke_optimization(&self) -> Option<&PdmStrokeOptimizationPlan<T>> {
        self.stroke_optimization.as_ref()
    }

    fn require_constraint_origin(&self) -> Result<(), PdmCommandPlanError> {
        if self
            .lower_limits
            .iter()
            .zip(self.upper_limits.iter())
            .any(|(lower, upper)| *lower > T::zero() || *upper < T::zero())
        {
            return Err(PdmCommandPlanError::ConstraintOriginOutsideRange);
        }
        Ok(())
    }

    /// Allocates fixed state and installs the cold-start physical command.
    pub fn workspace(
        &self,
        initial_current: &[T],
    ) -> Result<PdmCommandWorkspace<T>, PdmCommandWorkspaceError> {
        if initial_current.len() != self.pdm_size {
            return Err(PdmCommandWorkspaceError::InitialCurrentExtent);
        }
        if initial_current.iter().any(|value| !value.is_finite()) {
            return Err(PdmCommandWorkspaceError::NonFiniteInitialCurrent);
        }
        if initial_current
            .iter()
            .zip(self.lower_limits.iter().zip(self.upper_limits.iter()))
            .any(|(&value, (&lower, &upper))| {
                if self.slew_limits.is_some() {
                    let value = slew::order(value);
                    value < slew::order(lower) || value > slew::order(upper)
                } else {
                    value < lower || value > upper
                }
            })
        {
            return Err(PdmCommandWorkspaceError::InitialCurrentOutsideRange);
        }
        let mut constraint_scratch = vec![T::zero(); self.pdm_size].into_boxed_slice();
        let mut projection_scratch = vec![T::zero(); self.pdm_size].into_boxed_slice();
        if let Some(limit) = &self.inter_actuator_stroke_limit {
            limit
                .process(&mut constraint_scratch, &mut NoWorkspace, initial_current)
                .map_err(|_| PdmCommandWorkspaceError::InitialCurrentExceedsInterActuatorStroke)?;
            if constraint_scratch.as_ref() != initial_current {
                return Err(PdmCommandWorkspaceError::InitialCurrentExceedsInterActuatorStroke);
            }
        }
        if let Some(limit) = &self.command_power_limit {
            limit
                .process(&mut projection_scratch, &mut NoWorkspace, initial_current)
                .map_err(|_| PdmCommandWorkspaceError::InitialCurrentExceedsCommandPower)?;
            if projection_scratch.as_ref() != initial_current {
                return Err(PdmCommandWorkspaceError::InitialCurrentExceedsCommandPower);
            }
        }
        Ok(PdmCommandWorkspace {
            current: initial_current.into(),
            next_current: vec![T::zero(); self.pdm_size].into_boxed_slice(),
            optimized_requested: vec![T::zero(); self.pdm_size].into_boxed_slice(),
            stroke_optimization: self
                .stroke_optimization
                .as_ref()
                .map(PdmStrokeOptimizationPlan::workspace),
            constraint_scratch,
            projection_scratch,
        })
    }

    pub(crate) fn workspace_is_compatible(&self, workspace: &PdmCommandWorkspace<T>) -> bool {
        let extent_matches = workspace.current.len() == self.pdm_size
            && workspace.next_current.len() == self.pdm_size
            && workspace.optimized_requested.len() == self.pdm_size
            && workspace.constraint_scratch.len() == self.pdm_size
            && workspace.projection_scratch.len() == self.pdm_size;
        let optimization_matches = match (&self.stroke_optimization, &workspace.stroke_optimization)
        {
            (Some(plan), Some(optimization_workspace)) => {
                plan.workspace_is_compatible(optimization_workspace)
            }
            (None, None) => true,
            _ => false,
        };
        extent_matches && optimization_matches
    }
}

impl<T> AlgorithmPlan for PdmCommandPlan<T>
where
    T: MatrixElement + NumCast + 'static,
{
    type Input<'a>
        = PdmCommandInput<'a, T>
    where
        Self: 'a;
    type Output<'a>
        = PdmCommandOutput<'a, T>
    where
        Self: 'a;
    type Workspace = PdmCommandWorkspace<T>;
    type Error = PdmCommandError;

    fn process<'input, 'output>(
        &self,
        output: Self::Output<'output>,
        workspace: &mut Self::Workspace,
        input: Self::Input<'input>,
    ) -> Result<(), Self::Error> {
        if let Err(error) = self.stage_process(output, workspace, input) {
            workspace.discard();
            return Err(error);
        }
        workspace.commit();
        Ok(())
    }
}

impl<T: MatrixElement + NumCast + 'static> PdmCommandPlan<T> {
    pub(crate) fn stage_process(
        &self,
        output: PdmCommandOutput<'_, T>,
        workspace: &mut PdmCommandWorkspace<T>,
        input: PdmCommandInput<'_, T>,
    ) -> Result<(), PdmCommandError> {
        if input.requested.len() != self.pdm_size {
            return Err(PdmCommandError::InputExtent);
        }
        if output.demanded.len() != self.pdm_size
            || output.constraint_feedback.len() != self.pdm_size
        {
            return Err(PdmCommandError::OutputExtent);
        }
        if !self.workspace_is_compatible(workspace) {
            return Err(PdmCommandError::WorkspaceExtent);
        }
        if !crate::algorithms::all_finite(input.requested) {
            return Err(PdmCommandError::NonFiniteInput);
        }
        let requested = if let Some(optimization) = &self.stroke_optimization {
            let optimization_workspace = workspace
                .stroke_optimization
                .as_mut()
                .ok_or(PdmCommandError::WorkspaceExtent)?;
            optimization
                .process(
                    &mut workspace.optimized_requested,
                    optimization_workspace,
                    input.requested,
                )
                .map_err(|error| match error {
                    PdmStrokeOptimizationError::WorkspaceExtent => PdmCommandError::WorkspaceExtent,
                    _ => PdmCommandError::NonFiniteOutput,
                })?;
            &workspace.optimized_requested[..]
        } else {
            input.requested
        };
        for (index, &requested) in requested.iter().enumerate() {
            let lower = self.lower_limits[index];
            let upper = self.upper_limits[index];
            let current = if let Some(limits) = &self.slew_limits {
                let target = slew::clamp(requested, lower, upper);
                slew::move_toward(workspace.current[index], target, limits[index])
            } else {
                num_traits::clamp(requested, lower, upper)
            };
            workspace.next_current[index] = current;
        }
        if !crate::algorithms::all_finite(&workspace.next_current) {
            return Err(PdmCommandError::NonFiniteOutput);
        }
        let has_projection =
            self.inter_actuator_stroke_limit.is_some() || self.command_power_limit.is_some();
        if has_projection {
            workspace
                .constraint_scratch
                .copy_from_slice(&workspace.next_current);
            self.apply_stroke_and_power_limits(workspace)?;
            mem::swap(
                &mut workspace.next_current,
                &mut workspace.constraint_scratch,
            );
        }

        // Without slew or a subsequent projection, next_current already
        // holds the clamped demand. Reuse it until feedback is validated.
        let demand = if self.slew_limits.is_none() && !has_projection {
            &workspace.next_current
        } else {
            // Projection may move the current outside the command interval.
            // Clamping a checked current to finite bounds preserves finiteness.
            for (((demanded, &current), &lower), &upper) in workspace
                .constraint_scratch
                .iter_mut()
                .zip(workspace.next_current.iter())
                .zip(self.lower_limits.iter())
                .zip(self.upper_limits.iter())
            {
                *demanded = if self.slew_limits.is_some() {
                    slew::clamp(current, lower, upper)
                } else {
                    num_traits::clamp(current, lower, upper)
                };
            }
            self.apply_stroke_and_power_limits(workspace)?;
            &workspace.constraint_scratch
        };
        for ((feedback, requested), demanded) in workspace
            .projection_scratch
            .iter_mut()
            .zip(input.requested)
            .zip(demand.iter())
        {
            *feedback = *requested - *demanded;
        }
        if !crate::algorithms::all_finite(&workspace.projection_scratch) {
            return Err(PdmCommandError::NonFiniteOutput);
        }
        output.demanded.copy_from_slice(demand);
        output
            .constraint_feedback
            .copy_from_slice(&workspace.projection_scratch);
        Ok(())
    }

    // Keep both projection passes inline on the device-rate path.
    #[inline(always)]
    fn apply_stroke_and_power_limits(
        &self,
        workspace: &mut PdmCommandWorkspace<T>,
    ) -> Result<(), PdmCommandError> {
        if let Some(limit) = &self.inter_actuator_stroke_limit {
            limit
                .process(
                    &mut workspace.projection_scratch,
                    &mut NoWorkspace,
                    &workspace.constraint_scratch,
                )
                .map_err(|_| PdmCommandError::NonFiniteOutput)?;
            mem::swap(
                &mut workspace.constraint_scratch,
                &mut workspace.projection_scratch,
            );
        }
        if let Some(limit) = &self.command_power_limit {
            limit
                .process(
                    &mut workspace.projection_scratch,
                    &mut NoWorkspace,
                    &workspace.constraint_scratch,
                )
                .map_err(|_| PdmCommandError::NonFiniteOutput)?;
            mem::swap(
                &mut workspace.constraint_scratch,
                &mut workspace.projection_scratch,
            );
        }
        Ok(())
    }
}

/// Device-rate PDM slew state and constraint scratch.
#[derive(Debug, PartialEq)]
pub struct PdmCommandWorkspace<T> {
    current: Box<[T]>,
    next_current: Box<[T]>,
    optimized_requested: Box<[T]>,
    stroke_optimization: Option<PdmStrokeOptimizationWorkspace<T>>,
    constraint_scratch: Box<[T]>,
    projection_scratch: Box<[T]>,
}

impl<T> Clone for PdmCommandWorkspace<T>
where
    T: Clone,
{
    fn clone(&self) -> Self {
        Self {
            current: self.current.clone(),
            next_current: self.next_current.clone(),
            optimized_requested: self.optimized_requested.clone(),
            stroke_optimization: self.stroke_optimization.clone(),
            constraint_scratch: self.constraint_scratch.clone(),
            projection_scratch: self.projection_scratch.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        clone_boxed_slice_from(&mut self.current, &source.current);
        clone_boxed_slice_from(&mut self.next_current, &source.next_current);
        clone_boxed_slice_from(&mut self.optimized_requested, &source.optimized_requested);
        self.stroke_optimization
            .clone_from(&source.stroke_optimization);
        clone_boxed_slice_from(&mut self.constraint_scratch, &source.constraint_scratch);
        clone_boxed_slice_from(&mut self.projection_scratch, &source.projection_scratch);
    }
}

impl<T> PdmCommandWorkspace<T> {
    /// Returns the committed physical-actuator slew state.
    pub fn current(&self) -> &[T] {
        &self.current
    }
}

impl<T> PdmCommandWorkspace<T>
where
    T: MatrixElement,
{
    pub(crate) fn commit(&mut self) {
        mem::swap(&mut self.current, &mut self.next_current);
    }
    /// Discard the candidate at a serialized recovery boundary while
    /// retaining the committed physical current.
    pub fn recover(&mut self) {
        self.discard();
    }

    pub(crate) fn discard(&mut self) {
        self.next_current.copy_from_slice(&self.current);
    }

    /// Restore a previously admitted cold-start command without replacing any
    /// prepared storage.
    ///
    /// The caller owns the invariant that `initial_current` was validated for
    /// the unchanged plan when this workspace was prepared. Every processing
    /// scratch array is overwritten before it is read, but clearing it here
    /// also makes lifecycle state deterministic for inspection and tests.
    pub(crate) fn restore_prepared(&mut self, initial_current: &[T]) {
        debug_assert_eq!(initial_current.len(), self.current.len());
        self.current.copy_from_slice(initial_current);
        self.next_current.fill(T::zero());
        self.optimized_requested.fill(T::zero());
        self.constraint_scratch.fill(T::zero());
        self.projection_scratch.fill(T::zero());
    }
}

fn clone_boxed_slice_from<T>(target: &mut Box<[T]>, source: &[T])
where
    T: Clone,
{
    if target.len() == source.len() {
        target.clone_from_slice(source);
    } else {
        *target = source.into();
    }
}

/// Invalid preparation of the portable Float32 PDM command declaration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PdmCommandF32PreparationError {
    /// A scalar-or-vector configuration has the wrong actuator extent.
    ConfigurationExtent(ScalarOrVectorExtentError),
    /// The selected PDM command plan is invalid.
    Plan(PdmCommandPlanError),
    /// The initial physical command cannot prepare compatible state.
    Workspace(PdmCommandWorkspaceError),
    /// The demanded schema is not a supported physical actuator command schema.
    UnsupportedDemandedSchema,
}

impl fmt::Display for PdmCommandF32PreparationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ConfigurationExtent(error) => error.fmt(formatter),
            Self::Plan(error) => error.fmt(formatter),
            Self::Workspace(error) => error.fmt(formatter),
            Self::UnsupportedDemandedSchema => {
                formatter.write_str("unsupported physical actuator command schema")
            }
        }
    }
}

impl core::error::Error for PdmCommandF32PreparationError {}

impl From<ScalarOrVectorExtentError> for PdmCommandF32PreparationError {
    fn from(error: ScalarOrVectorExtentError) -> Self {
        Self::ConfigurationExtent(error)
    }
}

impl From<PdmCommandPlanError> for PdmCommandF32PreparationError {
    fn from(error: PdmCommandPlanError) -> Self {
        Self::Plan(error)
    }
}

impl From<PdmCommandWorkspaceError> for PdmCommandF32PreparationError {
    fn from(error: PdmCommandWorkspaceError) -> Self {
        Self::Workspace(error)
    }
}

/// Prepared state and cold-start command for the portable Float32 PDM command
/// declaration.
pub struct PdmCommandF32Workspace {
    algorithm: PdmCommandWorkspace<f32>,
    initial_current: Box<[f32]>,
}

impl PdmCommandF32Workspace {
    /// Validated cold-start command restored on declaration reset.
    pub fn initial_current(&self) -> &[f32] {
        &self.initial_current
    }

    fn process(
        &mut self,
        plan: &PdmCommandPlan<f32>,
        requested: &[f32],
        demanded: &mut [f32],
        constraint_feedback: &mut [f32],
    ) -> Result<(), PdmCommandError> {
        plan.process(
            PdmCommandOutput {
                demanded,
                constraint_feedback,
            },
            &mut self.algorithm,
            PdmCommandInput { requested },
        )
    }

    fn reset(&mut self) {
        self.algorithm.restore_prepared(&self.initial_current);
    }
}

crate::filtergraph_algorithm! {
    /// Condition a physical-DM command in the units selected by `demanded_schema`.
    /// Requested command, limits, initial current and feedback use those units.
    ///
    /// See [`PdmCommandF32Configuration`] for preparation and coordinate conventions.
    pub PdmCommandF32 {
        label = "pdm-command-f32";
        /// Prepare [`PdmCommandF32`]. Use command units for stroke, slew and initial current.
        /// Constraint feedback is requested minus demanded. It does not measure the command
        /// applied by a device.
        configuration PdmCommandF32Configuration {
            /// Number of actuators.
            actuator_count: usize = GraphRebuild;
            /// Allowed command bounds in command units.
            command_limits: (ScalarOrVector<f32>, ScalarOrVector<f32>) = Construction;
            /// Permitted change in command per update.
            slew_limit: Option<ScalarOrVector<f32>> = Construction;
            /// Starting command used to evaluate the first slew constraint.
            initial_current: Option<Vec<f32>> = Construction;
            /// Scientific schema identifier for demanded.
            demanded_schema: String = GraphRebuild, default = String::from(DEMANDED_PDM_COMMAND_V1);
        }
        plan = PdmCommandPlan<f32>;
        workspace = PdmCommandF32Workspace;
        properties = none;
        dimensions |plan, _workspace| {
            actuator_count = plan.len();
        }
        inputs {
            requested: f32 [actuator_count] = "requested",
                schema = pdm_command_schemas(&configuration.demanded_schema)
                    .map_or("", |schemas| schemas.requested),
                optional_sample_metadata = ["chopped_image_kind", "trigger_state",
                    "acquisition_identity", "exposure_duration_nanoseconds"];
        }
        outputs {
            demanded: f32 [actuator_count] = "demanded",
                schema = configuration.demanded_schema.as_str(),
                metadata_from = "requested";
            constraint_feedback: f32 [actuator_count] = "constraint-feedback",
                schema = pdm_command_schemas(&configuration.demanded_schema)
                    .map_or("", |schemas| schemas.feedback),
                metadata_from = "requested";
        }
        prepare |configuration| {
            if pdm_command_schemas(&configuration.demanded_schema).is_none() {
                return Err(PdmCommandF32PreparationError::UnsupportedDemandedSchema);
            }
            prepare_command_limits(
                configuration.actuator_count, configuration.command_limits,
                configuration.slew_limit, configuration.initial_current,
            )
        }
        prepare_error = PdmCommandF32PreparationError;
        process |plan, workspace| {
            workspace.process(plan, requested, demanded, constraint_feedback)
        }
        process_error = PdmCommandError;
        reset |_plan, workspace| { workspace.reset(); }
    }
}

fn prepare_command_limits(
    count: usize,
    command_limits: (ScalarOrVector<f32>, ScalarOrVector<f32>),
    slew_limit: Option<ScalarOrVector<f32>>,
    initial_current: Option<Vec<f32>>,
) -> Result<(PdmCommandPlan<f32>, PdmCommandF32Workspace), PdmCommandF32PreparationError> {
    let (lower, upper) = command_limits;
    let lower_limits = Arc::from(lower.expand(count)?);
    let upper_limits = Arc::from(upper.expand(count)?);
    let slew_limits = slew_limit
        .map(|limits| limits.expand(count).map(Arc::<[f32]>::from))
        .transpose()?;
    let plan = PdmCommandPlan::new(lower_limits, upper_limits, slew_limits)?;
    let initial_current = initial_current
        .unwrap_or_else(|| vec![0.0; count])
        .into_boxed_slice();
    let algorithm = plan.workspace(&initial_current)?;
    Ok((
        plan,
        PdmCommandF32Workspace {
            algorithm,
            initial_current,
        },
    ))
}

crate::filtergraph_algorithm! {
    /// Condition the normalized-pupil (X, Y) tip/tilt OPD coefficients in metres.
    /// Constraint feedback is requested minus demanded in the same basis.
    ///
    /// See [`TipTiltCommandF32Configuration`] for preparation and coordinate conventions.
    pub TipTiltCommandF32 {
        label = "tip-tilt-command-f32";
        /// Prepare [`TipTiltCommandF32`]. Set initial position and slew in the same two-axis
        /// convention as the stroke bounds. Each accepted command supplies the next slew
        /// reference.
        configuration TipTiltCommandF32Configuration {
            /// Allowed command bounds in command units.
            command_limits: (ScalarOrVector<f32>, ScalarOrVector<f32>) = Construction;
            /// Permitted change in command per update.
            slew_limit: Option<ScalarOrVector<f32>> = Construction;
            /// Starting command used to evaluate the first slew constraint.
            initial_current: Option<Vec<f32>> = Construction;
        }
        plan = PdmCommandPlan<f32>;
        workspace = PdmCommandF32Workspace;
        properties = none;
        dimensions |_plan, _workspace| {}
        inputs {
            requested: f32 [2] = "requested", schema = TIP_TILT_OPD_COEFFICIENTS_M_V1;
        }
        outputs {
            demanded: f32 [2] = "demanded",
                schema = TIP_TILT_OPD_COEFFICIENTS_M_V1,
                metadata_from = "requested";
            constraint_feedback: f32 [2] = "constraint-feedback",
                schema = TIP_TILT_OPD_COEFFICIENTS_M_V1,
                metadata_from = "requested";
        }
        prepare |configuration| {
            prepare_command_limits(
                2,
                configuration.command_limits,
                configuration.slew_limit,
                configuration.initial_current,
            )
        }
        prepare_error = PdmCommandF32PreparationError;
        process |plan, workspace| {
            workspace.process(plan, requested, demanded, constraint_feedback)
        }
        process_error = PdmCommandError;
        reset |_plan, workspace| { workspace.reset(); }
    }
}

/// Invalid generic vector-conditioning construction.
#[derive(Debug)]
pub enum VectorConditioningPreparationError {
    /// A positive Float32 vector byte extent must fit UInt32.
    Extent,
    /// Scientific schemas must contain non-whitespace text.
    Schema,
    /// Known physical-DM port schemas declare different units.
    MirrorCommandUnits,
    /// Numerical command-conditioning configuration is invalid.
    Command(PdmCommandF32PreparationError),
}
impl fmt::Display for VectorConditioningPreparationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Extent => f.write_str("vector byte extent must be positive and fit UInt32"),
            Self::Schema => f.write_str("vector schemas must be nonempty"),
            Self::MirrorCommandUnits => {
                f.write_str("changing mirror-command units requires an explicit conversion")
            }
            Self::Command(e) => e.fmt(f),
        }
    }
}
impl core::error::Error for VectorConditioningPreparationError {}
impl From<PdmCommandF32PreparationError> for VectorConditioningPreparationError {
    fn from(e: PdmCommandF32PreparationError) -> Self {
        Self::Command(e)
    }
}
crate::filtergraph_algorithm! {
    /// Condition an ordered same-unit vector without inferring device semantics.
    ///
    /// See [`VectorConditioningF32Configuration`] for preparation and coordinate conventions.
    pub VectorConditioningF32 {
        label = "vector-conditioning-f32";
        /// Prepare [`VectorConditioningF32`]. Set stroke and slew limits in the
        /// same units as the requested vector. The initial current supplies the starting
        /// point for slew limiting.
        configuration VectorConditioningF32Configuration {
            /// Length of each conditioned command vector.
            count: usize = GraphRebuild;
            /// Scientific schema identifier for requested.
            requested_schema: alloc::string::String = GraphRebuild;
            /// Scientific schema identifier for demanded.
            demanded_schema: alloc::string::String = GraphRebuild;
            /// Scientific schema identifier for feedback.
            feedback_schema: alloc::string::String = GraphRebuild;
            /// Allowed command bounds in command units.
            command_limits: (ScalarOrVector<f32>, ScalarOrVector<f32>) = Construction;
            /// Permitted change in command per update.
            slew_limit: Option<ScalarOrVector<f32>> = Construction;
            /// Starting command used to evaluate the first slew constraint.
            initial_current: Option<Vec<f32>> = Construction;
        }
        plan = PdmCommandPlan<f32>;
        workspace = PdmCommandF32Workspace;
        properties = none;
        dimensions |plan, _workspace| { count = plan.len(); }
        inputs { requested: f32 [count] = "requested", schema = configuration.requested_schema.as_str(); }
        outputs {
            demanded: f32 [count] = "demanded", schema = configuration.demanded_schema.as_str(), metadata_from = "requested";
            constraint_feedback: f32 [count] = "constraint-feedback", schema = configuration.feedback_schema.as_str(), metadata_from = "requested";
        }
        prepare |configuration| {
            if configuration.count == 0 || configuration.count > u32::MAX as usize / 4 { return Err(VectorConditioningPreparationError::Extent); }
            let requested = &configuration.requested_schema;
            let demanded = &configuration.demanded_schema;
            let feedback = &configuration.feedback_schema;
            if [requested, demanded, feedback].iter().any(|schema| schema.trim().is_empty()) {
                return Err(VectorConditioningPreparationError::Schema);
            }
            if !same_pdm_command_units(requested, demanded)
                || !same_pdm_command_units(requested, feedback)
                || !same_pdm_command_units(demanded, feedback)
            {
                return Err(VectorConditioningPreparationError::MirrorCommandUnits);
            }
            Ok(prepare_command_limits(
                configuration.count, configuration.command_limits,
                configuration.slew_limit, configuration.initial_current,
            )?)
        }
        prepare_error = VectorConditioningPreparationError;
        process |plan, workspace| {
            workspace.process(plan, requested, demanded, constraint_feedback)
        }
        process_error = PdmCommandError;
        reset |_plan, workspace| { workspace.reset(); }
    }
}
