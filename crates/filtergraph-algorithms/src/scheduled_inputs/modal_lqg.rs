use super::{
    ArrivalStatus, ScheduleStatus, ScheduledDecision, ScheduledExposure, ScheduledInputError,
    ScheduledInputs, ScheduledOutcome,
};
use crate::{
    AlgorithmInput, AlgorithmOutput, DeclarationProcessError, ElementType, MatchedInputs,
    ModalLqgError, ModalLqgF32, ModalLqgInput, NativeProcessError, PortError, PreparedAlgorithm,
    SampleAcquisitionIdentity, SampleMetadata,
};
use alloc::vec::Vec;
use core::convert::Infallible;
use core::fmt;

/// Controller action when the deadline expires without a timely measurement.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum DeadlinePolicy {
    /// Keep the existing command and leave the controller state untouched.
    #[default]
    HoldLast,
    /// Advance the existing invalid-measurement path once for this exposure.
    PredictOnly,
}

/// The actual controller action taken for one logical exposure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeadlineOutcome {
    /// The controller assimilated a valid measurement from the accepted set.
    Measured,
    /// No command was published and the controller took no step.
    Held,
    /// The controller published its invalid-measurement prediction.
    Predicted,
}

/// One deadline decision from the modal LQG controller.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScheduledModalLqgDecision<const N: usize = 3> {
    /// Plan associated with the result.
    pub exposure: ScheduledExposure<N>,
    /// Monotonic nanosecond time at which the host polled the decision.
    pub decision_ns: u64,
    /// Per-port mask of absent scheduled inputs, before any sensor reduction.
    pub missing_ports: [bool; N],
    /// The action taken when this logical exposure was retired.
    pub outcome: DeadlineOutcome,
    /// Published command metadata carrying the logical identity. A held
    /// decision publishes no command.
    pub metadata: Option<SampleMetadata>,
}

/// Failure to admit or process a scheduled modal LQG decision.
#[derive(Debug)]
pub enum ScheduledModalLqgError {
    /// Clock or typed port validation failed before scientific processing.
    Input(ScheduledInputError),
    /// Scientific processing failed after retiring the exposure.
    Process {
        /// The retired logical identity.
        identity: SampleAcquisitionIdentity,
        /// The declaration's scientific error.
        error: NativeProcessError<DeclarationProcessError<ModalLqgError>>,
    },
}

impl From<ScheduledInputError> for ScheduledModalLqgError {
    fn from(error: ScheduledInputError) -> Self {
        Self::Input(error)
    }
}

impl fmt::Display for ScheduledModalLqgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Input(error) => error.fmt(f),
            Self::Process { error, .. } => error.fmt(f),
        }
    }
}

impl core::error::Error for ScheduledModalLqgError {}

/// Failure while binding or processing a scheduled sensor measurement.
#[derive(Debug)]
pub enum ModalLqgDeadlineError<E> {
    /// The calibrated reduction refused the retired measurement.
    Reduction {
        /// The retired logical identity.
        identity: SampleAcquisitionIdentity,
        /// The caller's reduction error.
        error: E,
    },
    /// Controller input validation or scientific processing failed.
    Controller(ScheduledModalLqgError),
}

impl<E> From<ScheduledModalLqgError> for ModalLqgDeadlineError<E> {
    fn from(error: ScheduledModalLqgError) -> Self {
        Self::Controller(error)
    }
}

impl<E: fmt::Display> fmt::Display for ModalLqgDeadlineError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reduction { error, .. } => error.fmt(f),
            Self::Controller(error) => error.fmt(f),
        }
    }
}

impl<E: core::error::Error + 'static> core::error::Error for ModalLqgDeadlineError<E> {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Reduction { error, .. } => Some(error),
            Self::Controller(error) => Some(error),
        }
    }
}

/// Apply scheduled exposure decisions to a calibrated modal LQG controller.
/// A caller binds its own calibrated reduction of a timely input set. Expired
/// exposures use the configured policy, including during complete input silence.
pub struct ModalLqgDeadline {
    controller: PreparedAlgorithm<ModalLqgF32>,
    policy: DeadlinePolicy,
    placeholders: Vec<f32>,
    discontinuity_pending: bool,
}

impl ModalLqgDeadline {
    /// Bind a prepared controller and reserve any prediction placeholders.
    pub fn new(
        controller: PreparedAlgorithm<ModalLqgF32>,
        policy: DeadlinePolicy,
    ) -> Result<Self, ScheduledInputError> {
        let [residual, applied, validity, output, ..] = controller.formats() else {
            return Err(PortError::Missing.into());
        };
        let modes = controller.plan().mode_count();
        for (format, kind, expected) in [
            (residual, ElementType::F32, modes),
            (applied, ElementType::F32, modes),
            (validity, ElementType::Bool8, 1),
            (output, ElementType::F32, modes),
        ] {
            if format.element_type() != kind {
                return Err(PortError::ElementType.into());
            }
            if format.elements() != expected {
                return Err(PortError::Extent {
                    expected,
                    actual: format.elements(),
                }
                .into());
            }
        }
        let mut placeholders = Vec::new();
        if policy == DeadlinePolicy::PredictOnly {
            placeholders
                .try_reserve_exact(modes)
                .map_err(|_| ScheduledInputError::BufferCapacity)?;
            placeholders.resize(modes, 0.0);
        }
        Ok(Self {
            controller,
            policy,
            placeholders,
            discontinuity_pending: false,
        })
    }

    /// Inspect the prepared controller, including its committed estimate.
    pub const fn controller(&self) -> &PreparedAlgorithm<ModalLqgF32> {
        &self.controller
    }

    /// Reset scientific state and mark the next published command discontinuous.
    pub fn reset(&mut self) {
        self.discontinuity_pending = true;
        self.controller.reset();
    }

    fn validate_extent(&self, values: &[f32]) -> Result<(), ScheduledInputError> {
        let expected = self.controller.plan().mode_count();
        if values.len() != expected {
            return Err(PortError::Extent {
                expected,
                actual: values.len(),
            }
            .into());
        }
        Ok(())
    }

    /// Consume one decision. `measure` runs only for a complete, timely set
    /// and binds the calibrated residual, applied command, validity and their
    /// optional metadata. A false validity flag produces `Predicted` even when
    /// the expiry policy is hold-last. A held decision leaves `command` intact.
    pub fn process<'a, const N: usize>(
        &mut self,
        decision: ScheduledDecision<'a, N>,
        command: &mut [f32],
        measure: impl FnOnce(MatchedInputs<'a, N>) -> (ModalLqgInput<'a>, [Option<SampleMetadata>; 3]),
    ) -> Result<ScheduledModalLqgDecision<N>, ScheduledModalLqgError> {
        match self.try_process(decision, command, |matched| {
            Ok::<_, Infallible>(measure(matched))
        }) {
            Ok(decision) => Ok(decision),
            Err(ModalLqgDeadlineError::Controller(error)) => Err(error),
            Err(ModalLqgDeadlineError::Reduction { error, .. }) => match error {},
        }
    }

    /// Like [`Self::process`], with a fallible calibrated reduction. Refusing
    /// a measurement consumes the decision without publishing or stepping
    /// the controller. A lifecycle reset carried by the decision still applies.
    pub fn try_process<'a, const N: usize, E>(
        &mut self,
        decision: ScheduledDecision<'a, N>,
        command: &mut [f32],
        measure: impl FnOnce(
            MatchedInputs<'a, N>,
        ) -> Result<(ModalLqgInput<'a>, [Option<SampleMetadata>; 3]), E>,
    ) -> Result<ScheduledModalLqgDecision<N>, ModalLqgDeadlineError<E>> {
        if decision.reset_required {
            self.reset();
        }
        let expired = matches!(decision.outcome, ScheduledOutcome::Expired);
        if expired && self.policy == DeadlinePolicy::HoldLast {
            return Ok(ScheduledModalLqgDecision {
                exposure: decision.exposure,
                decision_ns: decision.decision_ns,
                missing_ports: decision.missing_ports,
                outcome: DeadlineOutcome::Held,
                metadata: None,
            });
        }
        self.validate_extent(command)
            .map_err(ScheduledModalLqgError::from)?;

        let identity = decision.exposure.identity;
        let synthetic = SampleMetadata::new(identity.sequence(), 0)
            .with_acquisition_identity(Some(identity))
            .with_terminal(true);
        let (input, metadata) = match decision.outcome {
            ScheduledOutcome::Measured(matched) => {
                let (input, metadata) = measure(matched)
                    .map_err(|error| ModalLqgDeadlineError::Reduction { identity, error })?;
                self.validate_extent(input.residual)
                    .map_err(ScheduledModalLqgError::from)?;
                self.validate_extent(input.applied_command)
                    .map_err(ScheduledModalLqgError::from)?;
                (input, metadata)
            }
            ScheduledOutcome::Expired => (
                ModalLqgInput {
                    residual: &self.placeholders,
                    applied_command: &self.placeholders,
                    measurement_valid: false,
                },
                [Some(synthetic); 3],
            ),
        };
        self.controller
            .process_with_metadata(
                &[
                    AlgorithmInput::F32(input.residual),
                    AlgorithmInput::F32(input.applied_command),
                    AlgorithmInput::Bool8(core::slice::from_ref(&input.measurement_valid)),
                ],
                &metadata,
                &mut [AlgorithmOutput::F32(Some(command))],
            )
            .map_err(|error| ScheduledModalLqgError::Process { identity, error })?;

        let source = metadata[0].unwrap_or(synthetic);
        let metadata = source
            .with_acquisition_identity(Some(identity))
            .with_terminal(true)
            .with_discontinuity(source.is_discontinuous() || self.discontinuity_pending);
        self.discontinuity_pending = false;
        Ok(ScheduledModalLqgDecision {
            exposure: decision.exposure,
            decision_ns: decision.decision_ns,
            missing_ports: decision.missing_ports,
            outcome: if input.measurement_valid {
                DeadlineOutcome::Measured
            } else {
                DeadlineOutcome::Predicted
            },
            metadata: Some(metadata),
        })
    }
}

/// Bounded deadline adapter for the existing three-input modal LQG declaration.
/// The host calls `poll` on arrivals and timer wakes, including during complete
/// input silence. A delayed prediction advances one planned model tick. The
/// host owns actuation timing and the policy for issuing commands after delays.
pub struct ScheduledModalLqg {
    inputs: ScheduledInputs<3>,
    model: ModalLqgDeadline,
}

impl ScheduledModalLqg {
    /// Bind a prepared controller and preallocate every deadline buffer.
    pub fn new(
        controller: PreparedAlgorithm<ModalLqgF32>,
        buffer_depth: usize,
        policy: DeadlinePolicy,
    ) -> Result<Self, ScheduledInputError> {
        let model = ModalLqgDeadline::new(controller, policy)?;
        let formats = model.controller().formats();
        let inputs = ScheduledInputs::new([&formats[0], &formats[1], &formats[2]], buffer_depth)?;
        Ok(Self { inputs, model })
    }

    /// Inspect the prepared controller, including its committed estimate.
    pub const fn controller(&self) -> &PreparedAlgorithm<ModalLqgF32> {
        self.model.controller()
    }

    /// Book a logical exposure with residual, applied-command and validity identities.
    pub fn schedule(
        &mut self,
        now_ns: u64,
        exposure: ScheduledExposure<3>,
    ) -> Result<ScheduleStatus, ScheduledInputError> {
        let previous = self.inputs.last_scheduled;
        let status = self.inputs.schedule(now_ns, exposure)?;
        if status == ScheduleStatus::Scheduled
            && previous.is_some_and(|last| last.generation() < exposure.identity.generation())
        {
            self.model.reset();
        }
        Ok(status)
    }

    /// Stage a sample for port 0 (residual), 1 (applied command), or 2 (validity).
    pub fn push(
        &mut self,
        now_ns: u64,
        logical_identity: SampleAcquisitionIdentity,
        port: usize,
        input: AlgorithmInput<'_>,
        sample: SampleMetadata,
    ) -> Result<ArrivalStatus, ScheduledInputError> {
        self.inputs
            .push(now_ns, logical_identity, port, input, sample)
    }

    /// Return the next timer deadline for the oldest exposure.
    pub fn next_poll_ns(&self) -> Option<u64> {
        self.inputs.next_poll_ns()
    }

    /// Cancel outstanding plans and reset the controller's scientific state.
    pub fn reset(&mut self) {
        self.inputs.reset();
        self.model.reset();
    }

    /// Retire and apply at most one ordered decision. On hold the output array
    /// stays intact. A prediction uses one `measurement-valid = false` call.
    pub fn poll(
        &mut self,
        now_ns: u64,
        command: &mut [f32],
    ) -> Result<Option<ScheduledModalLqgDecision>, ScheduledModalLqgError> {
        self.inputs.observe_time(now_ns)?;
        let Some((expired, missing_ports)) = self.inputs.ready(now_ns) else {
            return Ok(None);
        };
        if !expired || self.model.policy == DeadlinePolicy::PredictOnly {
            self.model.validate_extent(command)?;
        }
        let mut decision = self.inputs.retire(now_ns, expired, missing_ports);
        // This adapter applies lifecycle resets when the schedule is booked.
        decision.reset_required = false;
        self.model
            .process(decision, command, |matched| {
                let [
                    AlgorithmInput::F32(residual),
                    AlgorithmInput::F32(applied_command),
                    AlgorithmInput::Bool8(validity),
                ] = matched.inputs
                else {
                    unreachable!("the adapter prevalidated the controller input formats");
                };
                (
                    ModalLqgInput {
                        residual,
                        applied_command,
                        measurement_valid: validity[0],
                    },
                    matched.metadata,
                )
            })
            .map(Some)
    }
}
