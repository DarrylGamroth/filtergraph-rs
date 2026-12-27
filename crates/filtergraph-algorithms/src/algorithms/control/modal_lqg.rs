//! Prepared two-state, independent-mode linear-quadratic-Gaussian control.

use crate::{AlgorithmPlan, ProcessError};
use alloc::{boxed::Box, vec, vec::Vec};
use core::{fmt, mem};

const COEFFICIENT_COUNT: usize = 11;

/// Invalid modal LQG plan dimensions or coefficients.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModalLqgPlanError {
    /// At least one controlled mode is required.
    EmptyExtent,
    /// The coefficient matrix cannot be represented by the prepared format.
    ExtentOverflow,
    /// The coefficient count must match the logical shape `[mode_count, 11]`.
    CoefficientExtent,
    /// Every coefficient must be finite.
    NonFiniteCoefficient,
}

impl fmt::Display for ModalLqgPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::EmptyExtent => "modal LQG requires at least one mode",
            Self::ExtentOverflow => "modal LQG coefficient matrix exceeds the supported extent",
            Self::CoefficientExtent => "modal LQG requires eleven coefficients per mode",
            Self::NonFiniteCoefficient => "modal LQG coefficients must be finite",
        })
    }
}

impl core::error::Error for ModalLqgPlanError {}

/// A rejected modal LQG sample. Committed state and command remain unchanged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ModalLqgError {
    /// An input or output has an incompatible extent.
    Process(ProcessError),
    /// The workspace was prepared for a different mode count.
    WorkspaceExtent,
    /// A used input or the committed state contains a nonfinite value.
    NonFiniteInput,
    /// The next state or command contains a nonfinite value.
    NonFiniteOutput,
}

impl fmt::Display for ModalLqgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Process(error) => error.fmt(f),
            Self::WorkspaceExtent => f.write_str("modal LQG workspace extent is incompatible"),
            Self::NonFiniteInput => f.write_str("modal LQG measurement and state must be finite"),
            Self::NonFiniteOutput => f.write_str("modal LQG next state and command must be finite"),
        }
    }
}

impl core::error::Error for ModalLqgError {}

impl From<ProcessError> for ModalLqgError {
    fn from(error: ProcessError) -> Self {
        Self::Process(error)
    }
}

/// Modal measurements for one controller step.
#[derive(Clone, Copy, Debug)]
pub struct ModalLqgInput<'a> {
    /// Reconstructed residual in controlled-mode order.
    pub residual: &'a [f32],
    /// Signed applied modal command associated with the residual's exposure.
    pub applied_command: &'a [f32],
    /// Frame-wide measurement validity. False advances prediction only.
    /// The next accepted valid measurement corrects from a zero prior.
    pub measurement_valid: bool,
}

/// Immutable prepared coefficients for independent two-state modal estimators.
///
/// The logical coefficient axes are mode and coefficient. The columns are
/// `a11, a12, a21, a22, h1, h2, k1, k2, l1, l2, g`, representing the
/// state transition, observation, Kalman gain, command gain, and applied-command
/// response. Preparation accepts finite coefficients. Model fitting, stability,
/// and associating the applied command with the exposure belong to the caller.
#[derive(Clone, Debug)]
pub struct ModalLqgPlan {
    coefficients: Box<[f32]>,
    mode_count: usize,
}

impl ModalLqgPlan {
    /// Prepare a packed column-major matrix of shape `[mode_count, 11]`.
    pub fn new(
        coefficients: impl Into<Box<[f32]>>,
        mode_count: usize,
    ) -> Result<Self, ModalLqgPlanError> {
        let len = coefficient_extent(mode_count)?;
        let coefficients = coefficients.into();
        if coefficients.len() != len {
            return Err(ModalLqgPlanError::CoefficientExtent);
        }
        if coefficients.iter().any(|value| !value.is_finite()) {
            return Err(ModalLqgPlanError::NonFiniteCoefficient);
        }
        Ok(Self {
            coefficients,
            mode_count,
        })
    }

    /// Return the number of independent controlled modes.
    pub const fn mode_count(&self) -> usize {
        self.mode_count
    }

    /// Borrow the prepared column-major coefficient matrix.
    pub fn coefficients(&self) -> &[f32] {
        &self.coefficients
    }

    /// Allocate zero state and private staging for one controller instance.
    pub fn workspace(&self) -> ModalLqgWorkspace {
        ModalLqgWorkspace {
            state: vec![0.0; 2 * self.mode_count].into_boxed_slice(),
            next_state: vec![0.0; 2 * self.mode_count].into_boxed_slice(),
            next_command: vec![0.0; self.mode_count].into_boxed_slice(),
            reacquire: false,
        }
    }

    /// Prepare a replacement from the declared row-major `[mode_count, 11]` parameter.
    pub fn with_row_major_coefficients(&self, values: &[f32]) -> Result<Self, ModalLqgPlanError> {
        if values.len() != self.coefficients.len() {
            return Err(ModalLqgPlanError::CoefficientExtent);
        }
        // The declaration's packed parameter is row-major [mode, coefficient].
        let mut coefficients = vec![0.0; values.len()];
        let (rows, _) = values.as_chunks::<COEFFICIENT_COUNT>();
        for (mode, row) in rows.iter().enumerate() {
            for (column, &value) in row.iter().enumerate() {
                coefficients[column * self.mode_count + mode] = value;
            }
        }
        Self::new(coefficients, self.mode_count)
    }

    fn stage<const MEASUREMENT_VALID: bool, const REACQUIRE: bool>(
        &self,
        workspace: &mut ModalLqgWorkspace,
        input: ModalLqgInput<'_>,
    ) -> Result<(), ModalLqgError> {
        let n = self.mode_count;
        let [a11, a12, a21, a22, h1, h2, k1, k2, l1, l2, g] =
            core::array::from_fn(|column| &self.coefficients[column * n..(column + 1) * n]);
        let (x1, x2) = workspace.state.split_at(n);
        let (next_x1, next_x2) = workspace.next_state.split_at_mut(n);
        let command = &mut workspace.next_command;
        let mut finite_input = true;
        let mut finite_output = true;
        // Frame-level dispatch selects the prior and measurement paths. The
        // bitwise reductions keep independent modes available to LLVM's SIMD.
        for mode in 0..n {
            let (prior1, prior2) = if REACQUIRE {
                (0.0, 0.0)
            } else {
                (
                    a11[mode] * x1[mode] + a12[mode] * x2[mode],
                    a21[mode] * x1[mode] + a22[mode] * x2[mode],
                )
            };
            finite_input &= x1[mode].is_finite() & x2[mode].is_finite();
            let (posterior1, posterior2) = if MEASUREMENT_VALID {
                let residual = input.residual[mode];
                let applied = input.applied_command[mode];
                finite_input &= residual.is_finite() & applied.is_finite();
                let innovation =
                    residual - g[mode] * applied - (h1[mode] * prior1 + h2[mode] * prior2);
                (
                    prior1 + k1[mode] * innovation,
                    prior2 + k2[mode] * innovation,
                )
            } else {
                (prior1, prior2)
            };
            let next_command = l1[mode] * posterior1 + l2[mode] * posterior2;
            next_x1[mode] = posterior1;
            next_x2[mode] = posterior2;
            command[mode] = next_command;
            finite_output &=
                posterior1.is_finite() & posterior2.is_finite() & next_command.is_finite();
        }
        if !finite_input {
            return Err(ModalLqgError::NonFiniteInput);
        }
        if !finite_output {
            return Err(ModalLqgError::NonFiniteOutput);
        }
        Ok(())
    }
}

fn coefficient_extent(mode_count: usize) -> Result<usize, ModalLqgPlanError> {
    if mode_count == 0 {
        return Err(ModalLqgPlanError::EmptyExtent);
    }
    // Check the ndarray byte cap before allocating default coefficients. The
    // workspace is smaller, at two states per mode plus command staging.
    mode_count
        .checked_mul(COEFFICIENT_COUNT)
        .filter(|&len| len <= (u32::MAX as usize).min(isize::MAX as usize) / mem::size_of::<f32>())
        .ok_or(ModalLqgPlanError::ExtentOverflow)
}

/// Committed state and disposable staging for one modal LQG controller.
#[derive(Clone, Debug)]
pub struct ModalLqgWorkspace {
    state: Box<[f32]>,
    next_state: Box<[f32]>,
    next_command: Box<[f32]>,
    // True after an accepted prediction-only frame, until correction succeeds.
    reacquire: bool,
}

impl ModalLqgWorkspace {
    /// Borrow state in column-major `[mode_count, 2]` order.
    pub fn state(&self) -> &[f32] {
        &self.state
    }

    /// Clear committed state and pending reacquisition.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.reacquire = false;
    }
}

impl AlgorithmPlan for ModalLqgPlan {
    type Input<'a> = ModalLqgInput<'a>;
    type Output<'a> = &'a mut [f32];
    type Workspace = ModalLqgWorkspace;
    type Error = ModalLqgError;

    fn process<'input, 'output>(
        &self,
        output: Self::Output<'output>,
        workspace: &mut Self::Workspace,
        input: Self::Input<'input>,
    ) -> Result<(), Self::Error> {
        let expected = self.mode_count;
        for actual in [input.residual.len(), input.applied_command.len()] {
            if actual != expected {
                return Err(ProcessError::InputExtent { expected, actual }.into());
            }
        }
        if output.len() != expected {
            return Err(ProcessError::OutputExtent {
                expected,
                actual: output.len(),
            }
            .into());
        }
        if workspace.next_command.len() != expected {
            return Err(ModalLqgError::WorkspaceExtent);
        }
        if !input.measurement_valid {
            self.stage::<false, false>(workspace, input)?;
        } else if workspace.reacquire {
            self.stage::<true, true>(workspace, input)?;
        } else {
            self.stage::<true, false>(workspace, input)?;
        }
        output.copy_from_slice(&workspace.next_command);
        mem::swap(&mut workspace.state, &mut workspace.next_state);
        workspace.reacquire = !input.measurement_valid;
        Ok(())
    }
}

crate::filtergraph_algorithm! {
    /// Prepared Float32 modal LQG controller with exposure-associated feedback.
    ///
    /// See [`ModalLqgF32Configuration`] for preparation and coordinate conventions.
    pub ModalLqgF32 {
        label = "modal-lqg-f32";
        /// Prepare [`ModalLqgF32`]. Align coefficient sets with the residual modes and supply
        /// the applied command associated with the exposure. The validity flag covers the
        /// entire frame.
        configuration ModalLqgF32Configuration {
            /// Number of modes.
            mode_count: usize = GraphRebuild;
            /// Coefficients used before the first parameter replacement.
            initial_coefficients: Option<Vec<f32>> = Construction, default = None;
        }
        plan = ModalLqgPlan;
        workspace = ModalLqgWorkspace;
        properties = none;
        dimensions |plan, _workspace| { mode_count = plan.mode_count(); }
        inputs {
            residual: f32 [mode_count] = "residual", schema = crate::schemas::CONTROLLER_RESIDUAL_ERROR_V1,
                optional_sample_metadata = ["acquisition_identity"];
            applied_command: f32 [mode_count] = "applied-command", schema = crate::schemas::APPLIED_MODAL_COMMAND_V1;
            measurement_valid: bool [1] = "measurement-valid", schema = crate::schemas::MODAL_MEASUREMENT_VALID_V1;
        }
        outputs {
            command: f32 [mode_count] = "command", schema = crate::schemas::CONTROLLER_COMMAND_V1, metadata_from = "residual";
        }
        parameters {
            coefficients: f32 [mode_count, COEFFICIENT_COUNT] = "coefficients", schema = crate::schemas::MODAL_LQG_COEFFICIENTS_V1,
                replace |plan, values| { plan.with_row_major_coefficients(values) };
        }
        parameter_error = ModalLqgPlanError;
        prepare |configuration| {
            let len = coefficient_extent(configuration.mode_count)?;
            let coefficients = configuration.initial_coefficients.unwrap_or_else(|| vec![0.0; len]);
            let plan = ModalLqgPlan::new(coefficients, configuration.mode_count)?;
            let workspace = plan.workspace();
            Ok((plan, workspace))
        }
        prepare_error = ModalLqgPlanError;
        process |plan, workspace| {
            if measurement_valid.len() != 1 {
                return Err(ProcessError::InputExtent { expected: 1, actual: measurement_valid.len() }.into());
            }
            plan.process(command, workspace, ModalLqgInput {
                residual, applied_command, measurement_valid: measurement_valid[0],
            })
        }
        process_error = ModalLqgError;
        reset |_plan, workspace| { workspace.reset(); }
        data_loop_reset = true;
        plan_adopted |_plan, workspace| { workspace.reset(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonfinite_committed_state_rejects_even_during_prediction() {
        let plan = ModalLqgPlan::new([0.0; 22], 2).unwrap();
        let mut workspace = plan.workspace();
        workspace.state[3] = f32::INFINITY;
        let mut command = [71.0; 2];
        assert_eq!(
            plan.process(
                &mut command,
                &mut workspace,
                ModalLqgInput {
                    residual: &[0.0; 2],
                    applied_command: &[0.0; 2],
                    measurement_valid: false,
                },
            ),
            Err(ModalLqgError::NonFiniteInput)
        );
        assert_eq!(workspace.state(), &[0.0, 0.0, 0.0, f32::INFINITY]);
        assert_eq!(command, [71.0; 2]);
        assert!(!workspace.reacquire);
        workspace.reacquire = true;
        assert_eq!(
            plan.process(
                &mut command,
                &mut workspace,
                ModalLqgInput {
                    residual: &[0.0; 2],
                    applied_command: &[0.0; 2],
                    measurement_valid: true,
                },
            ),
            Err(ModalLqgError::NonFiniteInput)
        );
        assert!(workspace.reacquire);
        workspace.reset();
        assert!(!workspace.reacquire);
        assert_eq!(workspace.state(), &[0.0; 4]);
    }
}
