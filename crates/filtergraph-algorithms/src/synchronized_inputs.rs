//! Associate independently arriving inputs by slow exposure number.

use crate::declaration::InputStorage;
use crate::{
    AlgorithmFormat, AlgorithmInput, PortError, SampleAcquisitionIdentity, SampleMetadata,
};
use core::fmt;

/// Why an equal-rate exposure matcher could not be prepared.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SynchronizedInputsError {
    /// A match needs at least two participants.
    TooFewInputs,
    /// Every participant must use the same slow exposure cadence.
    RateMismatch,
}

impl fmt::Display for SynchronizedInputsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TooFewInputs => "exposure matching requires at least two inputs",
            Self::RateMismatch => "exposure-matched inputs must have equal rates",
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

/// One complete exposure in input port order. The data borrows the matcher's
/// prepared storage until the caller has finished this update.
#[derive(Debug)]
pub struct MatchedInputs<'a, const N: usize> {
    /// The first valid arrival from each participant within the matched window.
    pub inputs: [AlgorithmInput<'a>; N],
    /// Per-port metadata for `PreparedAlgorithm::process_with_metadata`.
    /// All entries are present and share the selected match identity. Each port
    /// keeps its own publication sequence and timestamp in acquisition mode.
    pub metadata: [Option<SampleMetadata>; N],
}

/// One bounded, equal-rate input window. A single owner serializes arrivals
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
    slots: [InputStorage; N],
    window: ExposureWindow<N>,
}

#[derive(Clone, Debug)]
struct ExposureWindow<const N: usize> {
    metadata: [Option<SampleMetadata>; N],
    active: Option<u64>,
    last_closed: Option<u64>,
    discontinuity: bool,
    acquisition: Option<AcquisitionMatch>,
}

#[derive(Clone, Debug, Default)]
struct AcquisitionMatch {
    cohort: Option<([u8; 16], u64)>,
    domain_changed: bool,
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
    };

    fn classify(&self, port: usize, sample: SampleMetadata) -> Arrival {
        let Some(acquisition) = &self.acquisition else {
            return self.classify_sequence(port, sample.sequence());
        };
        let Some(identity) = sample.acquisition_identity() else {
            return Arrival::Incoherent;
        };
        if acquisition.domain_changed {
            return Arrival::Incoherent;
        }
        if let Some((domain, generation)) = acquisition.cohort {
            if identity.domain() != domain {
                return Arrival::DomainChanged;
            }
            if identity.generation() < generation {
                return Arrival::Stale;
            }
            if identity.generation() == generation {
                return self.classify_sequence(port, identity.sequence());
            }
        }
        if sample.is_corrupted() {
            Arrival::Incoherent
        } else {
            Arrival::Adopt {
                identity,
                newer_generation: acquisition.cohort.is_some(),
            }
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
            Arrival::Stale => return None,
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
            Arrival::Open(sequence) => self.open(sequence, false),
            Arrival::Adopt {
                identity,
                newer_generation,
            } => {
                let acquisition = self.acquisition.as_mut().unwrap();
                acquisition.cohort = Some((identity.domain(), identity.generation()));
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
        if N < 2 {
            return Err(SynchronizedInputsError::TooFewInputs);
        }
        if formats
            .iter()
            .any(|f| f.rate_ratio() != formats[0].rate_ratio())
        {
            return Err(SynchronizedInputsError::RateMismatch);
        }
        Ok(Self {
            slots: formats.map(InputStorage::new),
            window: ExposureWindow {
                acquisition: (matching == SynchronizedInputMatch::Acquisition)
                    .then(AcquisitionMatch::default),
                ..ExposureWindow::EMPTY
            },
        })
    }

    /// Return the match identity selected during preparation.
    pub fn matching(&self) -> SynchronizedInputMatch {
        if self.window.acquisition.is_some() {
            SynchronizedInputMatch::Acquisition
        } else {
            SynchronizedInputMatch::Sequence
        }
    }

    /// Process one arrival. A complete, uncorrupted set is returned once.
    /// Ordinary duplicates retain the first sample, and late arrivals for a
    /// closed window are ignored. Advancing past an incomplete window discards
    /// it. A discontinuity flag marks the accepted exposure. Reusing a closed
    /// publication number or moving its counter backwards requires an explicit
    /// reset. In acquisition mode, only adopting a strictly newer generation
    /// permits the physical counter to restart. Missing identity and a corrupt
    /// arrival from a prospective generation retire an incomplete window.
    /// Use [`Self::push_with_generation_change`] to reset a downstream
    /// controller when the matcher adopts a newer acquisition generation.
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
        let slot = self.slots.get_mut(port).ok_or(PortError::Extra)?;
        let arrival = self.window.classify(port, sample);
        let retain = matches!(
            arrival,
            Arrival::Open(_) | Arrival::Adopt { .. } | Arrival::Continue
        ) && !sample.is_corrupted();
        slot.stage(input, retain)?;
        let generation_changed = matches!(
            arrival,
            Arrival::Adopt {
                newer_generation: true,
                ..
            }
        );
        let matched = self
            .window
            .record(port, sample, arrival)
            .map(|metadata| MatchedInputs {
                inputs: self.slots.each_ref().map(InputStorage::as_input),
                metadata,
            });
        Ok((matched, generation_changed))
    }

    /// Predict the first complete metadata set for an ordered batch of arrivals.
    /// Native adapters can validate the output metadata storage before committing
    /// any part of a callback. The preview reads only metadata and leaves the window unchanged.
    pub fn preview(
        &self,
        arrivals: impl IntoIterator<Item = (usize, SampleMetadata)>,
    ) -> Result<Option<[Option<SampleMetadata>; N]>, PortError> {
        let mut window = self.window.clone();
        for (port, sample) in arrivals {
            if port >= N {
                return Err(PortError::Extra);
            }
            let arrival = window.classify(port, sample);
            if let Some(metadata) = window.record(port, sample, arrival) {
                return Ok(Some(metadata));
            }
        }
        Ok(None)
    }

    /// Inspect the per-port metadata currently waiting for other participants.
    /// After publication or expiry all entries are empty.
    pub fn pending_metadata(&self) -> [Option<SampleMetadata>; N] {
        if self.window.active.is_some() {
            self.window.metadata
        } else {
            [None; N]
        }
    }

    /// Retire an incomplete exposure at a caller-selected deadline. A delayed
    /// participant cannot reopen it. Returns whether a set was active.
    pub fn expire(&mut self) -> bool {
        self.window.expire()
    }

    /// Discard pending arrivals. Sequence mode accepts a fresh publication
    /// epoch. Acquisition mode preserves the pinned domain and generation and
    /// retires any active sequence. The caller owns the downstream reset.
    pub fn reset(&mut self) {
        if self.window.acquisition.is_some() {
            self.window.expire();
        } else {
            self.window = ExposureWindow::EMPTY;
        }
    }
}
