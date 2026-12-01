//! Associate independently arriving exposures by publication or acquisition identity.

use crate::declaration::InputStorage;
use crate::{
    AlgorithmFormat, AlgorithmInput, PortError, SampleAcquisitionIdentity, SampleMetadata,
};
use alloc::vec::Vec;
use core::fmt;

mod buffered;
use buffered::BufferedWindows;

/// Why an equal-rate exposure matcher could not be prepared.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SynchronizedInputsError {
    /// A match needs at least two participants.
    TooFewInputs,
    /// Every participant must use the same slow exposure cadence.
    RateMismatch,
    /// The buffer depth must be positive and sequence matching uses depth one.
    InvalidBufferDepth,
    /// The prepared storage exceeds allocatable capacity.
    BufferCapacity,
}

impl fmt::Display for SynchronizedInputsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TooFewInputs => "exposure matching requires at least two inputs",
            Self::RateMismatch => "exposure-matched inputs must have equal rates",
            Self::InvalidBufferDepth => "invalid buffer depth for exposure matching mode",
            Self::BufferCapacity => "exposure matching storage exceeds allocatable capacity",
        })
    }
}

impl core::error::Error for SynchronizedInputsError {}

/// Identity used to associate inputs in one exposure window.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SynchronizedInputMatch {
    /// Match the publication sequence.
    #[default]
    Sequence,
    /// Match the physical acquisition domain, generation, and sequence.
    Acquisition,
}

/// Counts from one prepared input matcher, including across lifecycle resets.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SynchronizedInputCounters {
    /// Incomplete windows evicted to make room for a new acquisition.
    pub overflow_windows: u64,
    /// Arrivals that cannot participate because of sequence or generation order.
    pub stale_arrivals: u64,
}

/// One complete exposure in input port order. The data borrows the matcher's
/// prepared storage until the caller has finished this update.
#[derive(Debug)]
pub struct MatchedInputs<'a, const N: usize> {
    /// The first valid arrival from each participant within the matched window.
    pub inputs: [AlgorithmInput<'a>; N],
    /// Per-port metadata for `PreparedAlgorithm::process_with_metadata`.
    /// All entries are present. Each port keeps its publication metadata in
    /// acquisition matching. For a scheduled match, the enclosing decision
    /// supplies the logical identity and each port keeps its physical identity.
    pub metadata: [Option<SampleMetadata>; N],
}

/// A bounded set of equal-rate input windows. A single owner serializes arrivals
/// from independent producers that share a slow exposure counter or physical
/// acquisition identity.
///
/// ```
/// use filtergraph_algorithms::{AlgorithmFormat, AlgorithmInput, SampleMetadata, SynchronizedInputs};
///
/// let mode = AlgorithmFormat::packed::<f32>(&[1], "example/mode/1")?;
/// let mut pair = SynchronizedInputs::new([&mode, &mode])?;
/// let exposure = SampleMetadata::new(42, 0);
/// // The exposure-averaged command arrives before the sensor finishes readout.
/// assert!(pair.push(1, AlgorithmInput::F32(&[3.0]), exposure)?.is_none());
/// let matched = pair.push(0, AlgorithmInput::F32(&[7.0]), exposure)?.unwrap();
/// assert_eq!(matched.metadata, [Some(exposure); 2]);
/// // A prepared consumer can now process matched.inputs and matched.metadata.
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct SynchronizedInputs<const N: usize> {
    slots: Vec<InputStorage>,
    windows: ExposureWindows<N>,
}

#[derive(Debug)]
enum ExposureWindows<const N: usize> {
    Single(ExposureWindow<N>),
    Buffered {
        active: BufferedWindows<N>,
        preview: BufferedWindows<N>,
    },
}

#[derive(Clone, Debug)]
struct ExposureWindow<const N: usize> {
    metadata: [Option<SampleMetadata>; N],
    active: Option<u64>,
    last_closed: Option<u64>,
    discontinuity: bool,
    acquisition: Option<AcquisitionMatch>,
    counters: SynchronizedInputCounters,
}

#[derive(Clone, Copy, Debug, Default)]
struct AcquisitionMatch {
    cohort: Option<([u8; 16], u64)>,
    domain_changed: bool,
}

#[derive(Clone, Copy)]
enum AcquisitionArrival {
    Stale,
    Incoherent,
    DomainChanged,
    Current(u64),
    Adopt(SampleAcquisitionIdentity),
}

impl AcquisitionMatch {
    fn classify(&self, sample: SampleMetadata) -> AcquisitionArrival {
        let Some(identity) = sample.acquisition_identity() else {
            return AcquisitionArrival::Incoherent;
        };
        if self.domain_changed {
            return AcquisitionArrival::Incoherent;
        }
        if let Some((domain, generation)) = self.cohort {
            if identity.domain() != domain {
                return AcquisitionArrival::DomainChanged;
            }
            if identity.generation() < generation {
                return AcquisitionArrival::Stale;
            }
            if identity.generation() == generation {
                return AcquisitionArrival::Current(identity.sequence());
            }
        }
        if sample.is_corrupted() {
            AcquisitionArrival::Incoherent
        } else {
            AcquisitionArrival::Adopt(identity)
        }
    }

    fn adopt(&mut self, identity: SampleAcquisitionIdentity) {
        self.cohort = Some((identity.domain(), identity.generation()));
    }
}

#[derive(Clone, Copy)]
enum Arrival {
    Stale,
    Incoherent,
    DomainChanged,
    Duplicate,
    Open(u64),
    Adopt {
        identity: SampleAcquisitionIdentity,
        newer_generation: bool,
    },
    Continue,
}

impl<const N: usize> ExposureWindow<N> {
    const EMPTY: Self = Self {
        metadata: [None; N],
        active: None,
        last_closed: None,
        discontinuity: false,
        acquisition: None,
        counters: SynchronizedInputCounters {
            overflow_windows: 0,
            stale_arrivals: 0,
        },
    };

    fn classify(&self, port: usize, sample: SampleMetadata) -> Arrival {
        let Some(acquisition) = &self.acquisition else {
            return self.classify_sequence(port, sample.sequence());
        };
        match acquisition.classify(sample) {
            AcquisitionArrival::Stale => Arrival::Stale,
            AcquisitionArrival::Incoherent => Arrival::Incoherent,
            AcquisitionArrival::DomainChanged => Arrival::DomainChanged,
            AcquisitionArrival::Current(sequence) => self.classify_sequence(port, sequence),
            AcquisitionArrival::Adopt(identity) => Arrival::Adopt {
                identity,
                newer_generation: acquisition.cohort.is_some(),
            },
        }
    }

    fn classify_sequence(&self, port: usize, sequence: u64) -> Arrival {
        if self.active == Some(sequence) {
            return if self.metadata[port].is_some() {
                Arrival::Duplicate
            } else {
                Arrival::Continue
            };
        }
        let stale = match self.active {
            Some(active) => sequence < active,
            None => self.last_closed.is_some_and(|closed| sequence <= closed),
        };
        if stale {
            Arrival::Stale
        } else {
            Arrival::Open(sequence)
        }
    }

    fn expire(&mut self) -> bool {
        if let Some(active) = self.active.take() {
            self.last_closed = Some(active);
            return true;
        }
        false
    }

    fn open(&mut self, sequence: u64, generation_changed: bool) {
        self.discontinuity = generation_changed
            || self.active.is_some()
            || self
                .last_closed
                .is_some_and(|closed| closed.checked_add(1) != Some(sequence));
        self.metadata.fill(None);
        self.active = Some(sequence);
    }

    fn record(
        &mut self,
        port: usize,
        sample: SampleMetadata,
        arrival: Arrival,
    ) -> Option<[Option<SampleMetadata>; N]> {
        match arrival {
            Arrival::Stale => {
                self.counters.stale_arrivals = self.counters.stale_arrivals.saturating_add(1);
                return None;
            }
            Arrival::Incoherent => {
                self.expire();
                return None;
            }
            Arrival::DomainChanged => {
                self.acquisition.as_mut().unwrap().domain_changed = true;
                self.expire();
                return None;
            }
            Arrival::Duplicate => {
                self.discontinuity |= sample.is_discontinuous();
                return None;
            }
            Arrival::Open(sequence) => {
                if self.acquisition.is_some() && self.active.is_some() {
                    self.counters.overflow_windows =
                        self.counters.overflow_windows.saturating_add(1);
                }
                self.open(sequence, false);
            }
            Arrival::Adopt {
                identity,
                newer_generation,
            } => {
                let acquisition = self.acquisition.as_mut().unwrap();
                acquisition.adopt(identity);
                self.last_closed = None;
                self.open(identity.sequence(), newer_generation);
            }
            Arrival::Continue => {}
        }
        self.discontinuity |= sample.is_discontinuous();
        self.metadata[port] = Some(sample);
        if self.metadata.iter().any(Option::is_none) {
            return None;
        }

        self.last_closed = self.active.take();
        if self.metadata.iter().flatten().any(|m| m.is_corrupted()) {
            return None;
        }
        Some(
            self.metadata
                .map(|entry| entry.map(|m| m.with_discontinuity(self.discontinuity))),
        )
    }
}

impl<const N: usize> SynchronizedInputs<N> {
    /// Allocate one typed buffer for each participant. Each arrival must use
    /// that port's prepared packed format and element ordering.
    pub fn new(formats: [&AlgorithmFormat; N]) -> Result<Self, SynchronizedInputsError> {
        Self::with_match(formats, SynchronizedInputMatch::Sequence)
    }

    /// Allocate one equal-rate window using the selected match identity.
    /// Acquisition matching pins the first valid source domain for the owner's
    /// lifetime. A different domain closes admission and requires a new owner.
    pub fn with_match(
        formats: [&AlgorithmFormat; N],
        matching: SynchronizedInputMatch,
    ) -> Result<Self, SynchronizedInputsError> {
        Self::with_buffer_depth(formats, matching, 1)
    }

    /// Prepare storage for `buffer_depth` complete sets of input ports. Only
    /// acquisition matching supports more than one slot per port. Preparation
    /// reserves storage proportional to the depth and every port's sample size.
    pub fn with_buffer_depth(
        formats: [&AlgorithmFormat; N],
        matching: SynchronizedInputMatch,
        buffer_depth: usize,
    ) -> Result<Self, SynchronizedInputsError> {
        if N < 2 {
            return Err(SynchronizedInputsError::TooFewInputs);
        }
        if formats
            .iter()
            .any(|f| f.rate_ratio() != formats[0].rate_ratio())
        {
            return Err(SynchronizedInputsError::RateMismatch);
        }
        if buffer_depth == 0 || (buffer_depth != 1 && matching == SynchronizedInputMatch::Sequence)
        {
            return Err(SynchronizedInputsError::InvalidBufferDepth);
        }
        let capacity = SynchronizedInputsError::BufferCapacity;
        let slot_bytes = size_of::<[InputStorage; N]>();
        let window_bytes = if buffer_depth == 1 {
            slot_bytes
        } else {
            BufferedWindows::<N>::METADATA_BYTES_PER_WINDOW
                .checked_mul(2) // Live state and preview scratch.
                .and_then(|metadata_bytes| slot_bytes.checked_add(metadata_bytes))
                .ok_or(capacity)?
        };
        formats
            .iter()
            .try_fold(window_bytes, |bytes, format| {
                bytes.checked_add(format.elements() * format.element_type().size())
            })
            .and_then(|bytes| bytes.checked_mul(buffer_depth))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or(capacity)?;
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(N.checked_mul(buffer_depth).ok_or(capacity)?)
            .map_err(|_| capacity)?;
        let windows = if buffer_depth == 1 {
            ExposureWindows::Single(ExposureWindow {
                acquisition: (matching == SynchronizedInputMatch::Acquisition)
                    .then(AcquisitionMatch::default),
                ..ExposureWindow::EMPTY
            })
        } else {
            ExposureWindows::Buffered {
                active: BufferedWindows::new(buffer_depth).map_err(|_| capacity)?,
                preview: BufferedWindows::new(buffer_depth).map_err(|_| capacity)?,
            }
        };
        for _ in 0..buffer_depth {
            for format in formats {
                slots.push(InputStorage::try_new(format).map_err(|_| capacity)?);
            }
        }
        Ok(Self { slots, windows })
    }

    /// Return the match identity selected during preparation.
    pub fn matching(&self) -> SynchronizedInputMatch {
        match &self.windows {
            ExposureWindows::Single(window) if window.acquisition.is_none() => {
                SynchronizedInputMatch::Sequence
            }
            _ => SynchronizedInputMatch::Acquisition,
        }
    }

    /// Inspect counts without changing the pending windows.
    pub fn counters(&self) -> SynchronizedInputCounters {
        match &self.windows {
            ExposureWindows::Single(window) => window.counters,
            ExposureWindows::Buffered { active, .. } => active.counters(),
        }
    }

    /// Process one arrival. A complete, uncorrupted set is returned once.
    /// Ordinary duplicates retain the first sample, and late arrivals for a
    /// closed window are ignored. With depth one, a newer window displaces any
    /// incomplete window. A discontinuity flag marks the accepted exposure. Reusing a closed
    /// publication number or moving its counter backwards requires an explicit
    /// reset. In acquisition mode, only adopting a strictly newer generation
    /// permits the physical counter to restart. Missing identity and a corrupt
    /// arrival from a prospective generation retire an incomplete window.
    /// Use [`Self::push_with_generation_change`] to reset a downstream
    /// controller when the matcher adopts a newer acquisition generation.
    /// At larger depths, each port advances monotonically within a generation.
    /// An advancing port retires older windows awaiting that port. If viable
    /// windows fill the buffer, the oldest is evicted to open the next window.
    ///
    /// A malformed port, element type or extent leaves the window intact,
    /// even when the arrival would otherwise start a newer window.
    pub fn push(
        &mut self,
        port: usize,
        input: AlgorithmInput<'_>,
        sample: SampleMetadata,
    ) -> Result<Option<MatchedInputs<'_, N>>, PortError> {
        Ok(self.push_with_generation_change(port, input, sample)?.0)
    }

    /// Accept an arrival and report whether it adopted a newer acquisition
    /// generation. Reset the downstream controller if the second result is
    /// true, even when the window is still incomplete. Initial admission
    /// and publication-sequence matching leave the second result false.
    pub fn push_with_generation_change(
        &mut self,
        port: usize,
        input: AlgorithmInput<'_>,
        sample: SampleMetadata,
    ) -> Result<(Option<MatchedInputs<'_, N>>, bool), PortError> {
        if port >= N {
            return Err(PortError::Extra);
        }
        let (slot, metadata, generation_changed) = match &mut self.windows {
            ExposureWindows::Single(window) => {
                let arrival = window.classify(port, sample);
                let retain = matches!(
                    arrival,
                    Arrival::Open(_) | Arrival::Adopt { .. } | Arrival::Continue
                ) && !sample.is_corrupted();
                self.slots[port].stage(input, retain)?;
                let generation_changed = matches!(
                    arrival,
                    Arrival::Adopt {
                        newer_generation: true,
                        ..
                    }
                );
                (0, window.record(port, sample, arrival), generation_changed)
            }
            ExposureWindows::Buffered { active, .. } => {
                self.slots[port].stage(input, false)?;
                let arrival = active.record(port, sample);
                if let Some(slot) = arrival.slot.filter(|_| !sample.is_corrupted()) {
                    // Every slot uses the exact port format validated above.
                    self.slots[slot * N + port].stage(input, true)?;
                }
                (
                    arrival.slot.unwrap_or(0),
                    arrival.matched,
                    arrival.generation_changed,
                )
            }
        };
        Ok((
            metadata.map(|metadata| MatchedInputs {
                inputs: core::array::from_fn(|port| self.slots[slot * N + port].as_input()),
                metadata,
            }),
            generation_changed,
        ))
    }

    /// Predict the first complete metadata set for an ordered batch of arrivals.
    /// Native adapters can validate the output metadata storage before committing
    /// any part of a callback. The preview reads only metadata and leaves the
    /// window unchanged. At depths greater than one the shared-reference
    /// convenience allocates a metadata copy. Use [`Self::preview_batch`] to
    /// reuse prepared scratch during processing.
    pub fn preview(
        &self,
        arrivals: impl IntoIterator<Item = (usize, SampleMetadata)>,
    ) -> Result<Option<[Option<SampleMetadata>; N]>, PortError> {
        let (first, _) = match &self.windows {
            ExposureWindows::Single(window) => {
                let mut window = window.clone();
                preview_arrivals(arrivals, true, |port, sample| {
                    window.record(port, sample, window.classify(port, sample))
                })?
            }
            ExposureWindows::Buffered { active, .. } => {
                let mut preview = active.clone();
                preview_arrivals(arrivals, true, |port, sample| {
                    preview.record(port, sample).matched
                })?
            }
        };
        Ok(first)
    }

    /// Predict the first complete set and count all completions in an ordered
    /// batch. This uses prepared metadata storage and leaves live state intact.
    pub fn preview_batch(
        &mut self,
        arrivals: impl IntoIterator<Item = (usize, SampleMetadata)>,
    ) -> Result<(Option<[Option<SampleMetadata>; N]>, usize), PortError> {
        match &mut self.windows {
            ExposureWindows::Single(window) => {
                let mut window = window.clone();
                preview_arrivals(arrivals, false, |port, sample| {
                    window.record(port, sample, window.classify(port, sample))
                })
            }
            ExposureWindows::Buffered { active, preview } => {
                preview.copy_from(active);
                preview_arrivals(arrivals, false, |port, sample| {
                    preview.record(port, sample).matched
                })
            }
        }
    }

    /// Inspect metadata of the oldest pending exposure. All entries are empty
    /// when no window is pending.
    pub fn pending_metadata(&self) -> [Option<SampleMetadata>; N] {
        match &self.windows {
            ExposureWindows::Single(window) if window.active.is_some() => window.metadata,
            ExposureWindows::Single(_) => [None; N],
            ExposureWindows::Buffered { active, .. } => active.pending_metadata(),
        }
    }

    /// Retire the oldest incomplete exposure at a caller-selected deadline. A delayed
    /// participant cannot reopen it. Returns whether a set was active.
    pub fn expire(&mut self) -> bool {
        match &mut self.windows {
            ExposureWindows::Single(window) => window.expire(),
            ExposureWindows::Buffered { active, .. } => active.expire(),
        }
    }

    /// Discard pending arrivals. Sequence mode accepts a fresh publication
    /// epoch. Acquisition mode preserves the pinned domain and generation and
    /// retires all active sequences. The caller owns the downstream reset.
    pub fn reset(&mut self) {
        match &mut self.windows {
            ExposureWindows::Single(window) if window.acquisition.is_none() => {
                *window = ExposureWindow {
                    counters: window.counters,
                    ..ExposureWindow::EMPTY
                };
            }
            ExposureWindows::Single(window) => {
                window.expire();
            }
            ExposureWindows::Buffered { active, .. } => active.reset(),
        }
    }
}

fn preview_arrivals<const N: usize>(
    arrivals: impl IntoIterator<Item = (usize, SampleMetadata)>,
    first_only: bool,
    mut record: impl FnMut(usize, SampleMetadata) -> Option<[Option<SampleMetadata>; N]>,
) -> Result<(Option<[Option<SampleMetadata>; N]>, usize), PortError> {
    let mut first = None;
    let mut count = 0usize;
    for (port, sample) in arrivals {
        if port >= N {
            return Err(PortError::Extra);
        }
        if let Some(metadata) = record(port, sample) {
            if first_only {
                return Ok((Some(metadata), 1));
            }
            first.get_or_insert(metadata);
            count = count.saturating_add(1);
        }
    }
    Ok((first, count))
}
