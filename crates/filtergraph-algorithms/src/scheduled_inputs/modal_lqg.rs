use super::{
    ArrivalStatus, ScheduleStatus, ScheduledExposure, ScheduledInputError, ScheduledInputs,
    ScheduledOutcome,
};
use crate::{
    AlgorithmInput, AlgorithmOutput, DeclarationProcessError, ElementType, ModalLqgError,
    ModalLqgF32, NativeProcessError, PortError, PreparedAlgorithm, SampleAcquisitionIdentity,
    SampleMetadata,
};
use alloc::vec::Vec;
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
    /// The controller processed the accepted input set.
    Measured,
    /// No command was published and the controller took no step.
    Held,
    /// The controller published its invalid-measurement prediction.
    Predicted,
}

/// One deadline decision from the scheduled modal LQG adapter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScheduledModalLqgDecision {
    /// Plan associated with the result.
    pub exposure: ScheduledExposure<3>,
    /// Monotonic nanosecond time at which the host polled the decision.
    pub decision_ns: u64,
    /// Per-port mask of absent residual, applied command and validity inputs.
    pub missing_ports: [bool; 3],
    /// The action taken when this logical exposure was retired.
    pub outcome: DeadlineOutcome,
    /// Published command metadata carrying the logical identity. A held
    /// decision publishes no command.
    pub metadata: Option<SampleMetadata>,
}

/// Failure to admit or process a scheduled modal LQG decision.
#[derive(Debug)]
pub enum ScheduledModalLqgError {
    /// Clock or typed output validation failed before retiring an exposure.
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

/// Bounded deadline adapter for the existing three-input modal LQG declaration.
/// The host calls `poll` on arrivals and timer wakes, including during complete
/// input silence. A delayed prediction advances one planned model tick. The
/// host owns actuation timing and the policy for issuing commands after delays.
pub struct ScheduledModalLqg {
    controller: PreparedAlgorithm<ModalLqgF32>,
    inputs: ScheduledInputs<3>,
    policy: DeadlinePolicy,
    placeholders: Vec<f32>,
    discontinuity_pending: bool,
}

impl ScheduledModalLqg {
    /// Bind a prepared controller and preallocate every deadline buffer.
    pub fn new(
        controller: PreparedAlgorithm<ModalLqgF32>,
        buffer_depth: usize,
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
        let inputs = ScheduledInputs::new([residual, applied, validity], buffer_depth)?;
        let mut placeholders = Vec::new();
        if policy == DeadlinePolicy::PredictOnly {
            placeholders
                .try_reserve_exact(modes)
                .map_err(|_| ScheduledInputError::BufferCapacity)?;
            placeholders.resize(modes, 0.0);
        }
        Ok(Self {
            controller,
            inputs,
            policy,
            placeholders,
            discontinuity_pending: false,
        })
    }

    /// Inspect the prepared controller, including its committed estimate.
    pub const fn controller(&self) -> &PreparedAlgorithm<ModalLqgF32> {
        &self.controller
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
            self.controller.reset();
            self.discontinuity_pending = true;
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
        self.controller.reset();
        self.discontinuity_pending = true;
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
        if expired && self.policy == DeadlinePolicy::HoldLast {
            let decision = self.inputs.retire(now_ns, expired, missing_ports);
            return Ok(Some(ScheduledModalLqgDecision {
                exposure: decision.exposure,
                decision_ns: decision.decision_ns,
                missing_ports,
                outcome: DeadlineOutcome::Held,
                metadata: None,
            }));
        }
        let expected = self.controller.plan().mode_count();
        if command.len() != expected {
            return Err(ScheduledInputError::from(PortError::Extent {
                expected,
                actual: command.len(),
            })
            .into());
        }
        let decision = self.inputs.retire(now_ns, expired, missing_ports);
        let identity = decision.exposure.identity;
        let (outcome, inputs, input_metadata, source_metadata) = match decision.outcome {
            ScheduledOutcome::Measured(matched) => {
                let residual = matched.metadata[0].expect("a matched residual has metadata");
                (
                    DeadlineOutcome::Measured,
                    matched.inputs,
                    matched.metadata,
                    residual,
                )
            }
            ScheduledOutcome::Expired => {
                let metadata = SampleMetadata::new(identity.sequence(), 0)
                    .with_acquisition_identity(Some(identity))
                    .with_terminal(true);
                (
                    DeadlineOutcome::Predicted,
                    [
                        AlgorithmInput::F32(&self.placeholders),
                        AlgorithmInput::F32(&self.placeholders),
                        AlgorithmInput::Bool8(&[false]),
                    ],
                    [Some(metadata); 3],
                    metadata,
                )
            }
        };

        self.controller
            .process_with_metadata(
                &inputs,
                &input_metadata,
                &mut [AlgorithmOutput::F32(Some(command))],
            )
            .map_err(|error| ScheduledModalLqgError::Process { identity, error })?;
        let metadata = source_metadata
            .with_acquisition_identity(Some(identity))
            .with_terminal(true)
            .with_discontinuity(source_metadata.is_discontinuous() || self.discontinuity_pending);
        self.discontinuity_pending = false;
        Ok(Some(ScheduledModalLqgDecision {
            exposure: decision.exposure,
            decision_ns: decision.decision_ns,
            missing_ports: decision.missing_ports,
            outcome,
            metadata: Some(metadata),
        }))
    }
}
