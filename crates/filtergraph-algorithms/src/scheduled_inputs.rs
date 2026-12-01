//! Deadline-driven association of planned exposures on a caller-supplied clock.

use crate::declaration::InputStorage;
use crate::{
    AlgorithmFormat, AlgorithmInput, MatchedInputs, PortError, SampleAcquisitionIdentity,
    SampleMetadata,
};
use alloc::collections::VecDeque;
use alloc::vec::Vec;
use core::fmt;

mod modal_lqg;
pub use modal_lqg::{
    DeadlineOutcome, DeadlinePolicy, ModalLqgDeadline, ModalLqgDeadlineError, ScheduledModalLqg,
    ScheduledModalLqgDecision, ScheduledModalLqgError,
};

/// The expected contributors and timing of one logical exposure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScheduledExposure<const N: usize> {
    /// Logical identity assigned by the trusted exposure scheduler.
    pub identity: SampleAcquisitionIdentity,
    /// Expected physical identity for each input port in declaration order.
    pub contributors: [SampleAcquisitionIdentity; N],
    /// Shutter close in the owner's monotonic nanosecond clock.
    pub close_ns: u64,
    /// Exclusive deadline in the same clock.
    pub deadline_ns: u64,
}

impl<const N: usize> ScheduledExposure<N> {
    /// Construct an exposure whose contributors share its logical identity.
    pub const fn shared(
        identity: SampleAcquisitionIdentity,
        close_ns: u64,
        deadline_ns: u64,
    ) -> Self {
        Self {
            identity,
            contributors: [identity; N],
            close_ns,
            deadline_ns,
        }
    }
}

/// Invalid configuration or caller input for a scheduled exposure owner.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScheduledInputError {
    /// At least one input port is required.
    NoInputs,
    /// The schedule must have space for at least one exposure.
    ZeroDepth,
    /// Prepared storage exceeds allocatable capacity.
    BufferCapacity,
    /// The supplied clock moved backwards.
    ClockRewind,
    /// The deadline must be strictly after shutter close.
    InvalidTiming,
    /// A typed payload did not match the prepared port.
    Port(PortError),
}

impl fmt::Display for ScheduledInputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoInputs => f.write_str("a scheduled exposure requires at least one input"),
            Self::ZeroDepth => f.write_str("a schedule requires positive buffer depth"),
            Self::BufferCapacity => {
                f.write_str("scheduled input storage exceeds allocatable capacity")
            }
            Self::ClockRewind => f.write_str("scheduled input clock moved backwards"),
            Self::InvalidTiming => f.write_str("exposure deadline must be after shutter close"),
            Self::Port(error) => error.fmt(f),
        }
    }
}

impl core::error::Error for ScheduledInputError {}

impl From<PortError> for ScheduledInputError {
    fn from(error: PortError) -> Self {
        Self::Port(error)
    }
}

/// Disposition of a plan submitted by the trusted scheduler.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScheduleStatus {
    /// The plan was booked.
    Scheduled,
    /// Every prepared slot is booked. No existing plan was evicted.
    Full,
    /// The logical identity moved backwards or was reused.
    Stale,
    /// The logical source domain differs from its initial binding.
    DomainMismatch,
    /// The requested deadline has already arrived.
    Expired,
}

/// Disposition of one arrival. Only `Accepted` stages data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArrivalStatus {
    /// The first valid sample for this port and plan was retained.
    Accepted,
    /// The deadline arrived or the logical identity has already been retired.
    Late,
    /// This port already has an accepted sample for the plan.
    Duplicate,
    /// The sample has missing or mismatched physical identity.
    WrongIdentity,
    /// The sample is marked corrupt and was left unstaged.
    Corrupted,
    /// No plan was booked for this logical identity.
    Unplanned,
}

/// One ordered decision from a polled exposure.
#[derive(Debug)]
pub struct ScheduledDecision<'a, const N: usize> {
    /// The plan to which this decision belongs.
    pub exposure: ScheduledExposure<N>,
    /// Monotonic nanosecond time at which the host polled the decision.
    pub decision_ns: u64,
    /// Per-port mask identifying participants for which no sample was accepted.
    pub missing_ports: [bool; N],
    /// A lifecycle reset is due before the consumer processes a new decision.
    pub reset_required: bool,
    /// Whether this exposure can still supply a measurement.
    pub outcome: ScheduledOutcome<'a, N>,
}

/// Result of evaluating the plan at the supplied poll time.
#[derive(Debug)]
pub enum ScheduledOutcome<'a, const N: usize> {
    /// Every required input arrived and the processing deadline is still open.
    Measured(MatchedInputs<'a, N>),
    /// The deadline arrived. A hold-last consumer takes no scientific step.
    Expired,
}

#[derive(Debug)]
struct Window<const N: usize> {
    exposure: ScheduledExposure<N>,
    slot: usize,
    metadata: [Option<SampleMetadata>; N],
}

/// One serialized scheduled exposure owner using bounded preallocated storage.
/// The host supplies one nondecreasing monotonic clock to all timed calls and
/// polls the oldest exposure even when every input is silent. An acquisition
/// can be staged before shutter close, and measurement decisions are admitted
/// only in `[close_ns, deadline_ns)`. Beginning a higher logical generation
/// cancels older pending plans. Arrivals cannot book, cancel or rebind plans.
#[derive(Debug)]
pub struct ScheduledInputs<const N: usize> {
    windows: VecDeque<Window<N>>,
    slots: Vec<InputStorage>,
    depth: usize,
    next_slot: usize,
    last_scheduled: Option<SampleAcquisitionIdentity>,
    clock_ns: Option<u64>,
    reset_required: bool,
}

impl<const N: usize> ScheduledInputs<N> {
    /// Allocate payload and metadata capacity for each port at every depth.
    pub fn new(
        formats: [&AlgorithmFormat; N],
        buffer_depth: usize,
    ) -> Result<Self, ScheduledInputError> {
        if N == 0 {
            return Err(ScheduledInputError::NoInputs);
        }
        if buffer_depth == 0 {
            return Err(ScheduledInputError::ZeroDepth);
        }
        let capacity = ScheduledInputError::BufferCapacity;
        let window_bytes = size_of::<Window<N>>()
            .checked_add(size_of::<[InputStorage; N]>())
            .ok_or(capacity)?;
        formats
            .iter()
            .try_fold(window_bytes, |bytes, format| {
                bytes.checked_add(format.elements() * format.element_type().size())
            })
            .and_then(|bytes| bytes.checked_mul(buffer_depth))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(capacity)?;
        let mut windows = VecDeque::new();
        windows
            .try_reserve_exact(buffer_depth)
            .map_err(|_| capacity)?;
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(buffer_depth.checked_mul(N).ok_or(capacity)?)
            .map_err(|_| capacity)?;
        for _ in 0..buffer_depth {
            for format in formats {
                slots.push(InputStorage::try_new(format).map_err(|_| capacity)?);
            }
        }
        Ok(Self {
            windows,
            slots,
            depth: buffer_depth,
            next_slot: 0,
            last_scheduled: None,
            clock_ns: None,
            reset_required: false,
        })
    }

    fn observe_time(&mut self, now_ns: u64) -> Result<(), ScheduledInputError> {
        if self.clock_ns.is_some_and(|last| now_ns < last) {
            return Err(ScheduledInputError::ClockRewind);
        }
        self.clock_ns = Some(now_ns);
        Ok(())
    }

    /// Book one plan before accepting its arrivals. An accepted higher logical
    /// generation cancels all pending plans. Physical identities are explicit
    /// correspondences for each plan, independently of the logical order.
    pub fn schedule(
        &mut self,
        now_ns: u64,
        exposure: ScheduledExposure<N>,
    ) -> Result<ScheduleStatus, ScheduledInputError> {
        if exposure.close_ns >= exposure.deadline_ns {
            return Err(ScheduledInputError::InvalidTiming);
        }
        self.observe_time(now_ns)?;
        if now_ns >= exposure.deadline_ns {
            return Ok(ScheduleStatus::Expired);
        }

        let mut generation_changed = false;
        if let Some(last) = self.last_scheduled {
            if exposure.identity.domain() != last.domain() {
                return Ok(ScheduleStatus::DomainMismatch);
            }
            generation_changed = exposure.identity.generation() > last.generation();
            if !follows(exposure.identity, last) {
                return Ok(ScheduleStatus::Stale);
            }
        }
        if generation_changed {
            self.reset();
        } else if self.windows.len() == self.depth {
            return Ok(ScheduleStatus::Full);
        }
        self.windows.push_back(Window {
            exposure,
            slot: self.next_slot,
            metadata: [None; N],
        });
        self.next_slot = (self.next_slot + 1) % self.depth;
        self.last_scheduled = Some(exposure.identity);
        Ok(ScheduleStatus::Scheduled)
    }

    /// Copy the first valid contribution for this logical and physical identity.
    /// A sample at the deadline is late. Wrong and corrupt samples leave the
    /// slot available for a valid retry while the deadline remains open.
    pub fn push(
        &mut self,
        now_ns: u64,
        logical_identity: SampleAcquisitionIdentity,
        port: usize,
        input: AlgorithmInput<'_>,
        sample: SampleMetadata,
    ) -> Result<ArrivalStatus, ScheduledInputError> {
        if port >= N {
            return Err(PortError::Extra.into());
        }
        self.observe_time(now_ns)?;
        let Some(window) = self
            .windows
            .iter_mut()
            .find(|window| window.exposure.identity == logical_identity)
        else {
            let retired = self.last_scheduled.is_some_and(|last| {
                logical_identity.domain() == last.domain() && !follows(logical_identity, last)
            });
            return Ok(if retired {
                ArrivalStatus::Late
            } else {
                ArrivalStatus::Unplanned
            });
        };
        if now_ns >= window.exposure.deadline_ns {
            return Ok(ArrivalStatus::Late);
        }
        if sample.acquisition_identity() != Some(window.exposure.contributors[port]) {
            return Ok(ArrivalStatus::WrongIdentity);
        }
        if window.metadata[port].is_some() {
            return Ok(ArrivalStatus::Duplicate);
        }
        if sample.is_corrupted() {
            return Ok(ArrivalStatus::Corrupted);
        }
        self.slots[window.slot * N + port].stage(input, true)?;
        window.metadata[port] = Some(sample);
        Ok(ArrivalStatus::Accepted)
    }

    /// Earliest useful timer wake for the oldest known exposure. A timely later
    /// arrival can make the exposure ready earlier, so poll after arrivals too.
    pub fn next_poll_ns(&self) -> Option<u64> {
        self.windows.front().map(|window| {
            if window.metadata.iter().all(Option::is_some) {
                window.exposure.close_ns
            } else {
                window.exposure.deadline_ns
            }
        })
    }

    /// Retire at most one plan in logical order. A delayed poll expires the
    /// oldest plan even if every required sample was previously staged.
    pub fn poll(
        &mut self,
        now_ns: u64,
    ) -> Result<Option<ScheduledDecision<'_, N>>, ScheduledInputError> {
        self.observe_time(now_ns)?;
        Ok(self
            .ready(now_ns)
            .map(|(expired, missing)| self.retire(now_ns, expired, missing)))
    }

    fn ready(&self, now_ns: u64) -> Option<(bool, [bool; N])> {
        let window = self.windows.front()?;
        let missing_ports = window.metadata.map(|sample| sample.is_none());
        let expired = now_ns >= window.exposure.deadline_ns;
        (expired || (now_ns >= window.exposure.close_ns && !missing_ports.contains(&true)))
            .then_some((expired, missing_ports))
    }

    fn retire(
        &mut self,
        now_ns: u64,
        expired: bool,
        missing_ports: [bool; N],
    ) -> ScheduledDecision<'_, N> {
        let window = self
            .windows
            .pop_front()
            .expect("the oldest window was inspected above");
        let outcome = if expired {
            ScheduledOutcome::Expired
        } else {
            ScheduledOutcome::Measured(MatchedInputs {
                inputs: core::array::from_fn(|port| self.slots[window.slot * N + port].as_input()),
                metadata: window.metadata,
            })
        };
        ScheduledDecision {
            exposure: window.exposure,
            decision_ns: now_ns,
            missing_ports,
            reset_required: core::mem::take(&mut self.reset_required),
            outcome,
        }
    }

    /// Cancel all booked exposures and request a downstream lifecycle reset
    /// on the next decision. Identity and clock admission fences are retained.
    pub fn reset(&mut self) {
        self.windows.clear();
        self.next_slot = 0;
        self.reset_required = true;
    }
}

fn follows(next: SampleAcquisitionIdentity, previous: SampleAcquisitionIdentity) -> bool {
    (next.generation(), next.sequence()) > (previous.generation(), previous.sequence())
}
