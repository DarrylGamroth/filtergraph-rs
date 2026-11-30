//! Associate independently arriving inputs by slow exposure number.

use crate::declaration::InputStorage;
use crate::{AlgorithmFormat, AlgorithmInput, PortError, SampleMetadata};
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

/// One complete exposure in input port order. The data borrows the matcher's
/// prepared storage until the caller has finished this update.
#[derive(Debug)]
pub struct MatchedInputs<'a, const N: usize> {
    /// The first valid arrival from each participant within the matched window.
    pub inputs: [AlgorithmInput<'a>; N],
    /// Per-port metadata for `PreparedAlgorithm::process_with_metadata`.
    /// All entries are present and share a sequence. Timestamps can differ.
    pub metadata: [Option<SampleMetadata>; N],
}

/// One bounded, equal-rate input window. A single owner serializes arrivals
/// from independent producers that share a slow exposure counter.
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
}

#[derive(Clone, Copy)]
enum Arrival {
    Stale,
    Duplicate,
    Open,
    Continue,
}

impl<const N: usize> ExposureWindow<N> {
    const EMPTY: Self = Self {
        metadata: [None; N],
        active: None,
        last_closed: None,
        discontinuity: false,
    };

    fn classify(&self, port: usize, sequence: u64) -> Arrival {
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
        if stale { Arrival::Stale } else { Arrival::Open }
    }

    fn record(
        &mut self,
        port: usize,
        sample: SampleMetadata,
        arrival: Arrival,
    ) -> Option<[Option<SampleMetadata>; N]> {
        match arrival {
            Arrival::Stale => return None,
            Arrival::Duplicate => {
                self.discontinuity |= sample.is_discontinuous();
                return None;
            }
            Arrival::Open => {
                let sequence = sample.sequence();
                self.discontinuity = self.active.is_some()
                    || self
                        .last_closed
                        .is_some_and(|closed| closed.checked_add(1) != Some(sequence));
                self.metadata.fill(None);
                self.active = Some(sequence);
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
            window: ExposureWindow::EMPTY,
        })
    }

    /// Process one arrival. A complete, uncorrupted set is returned once.
    /// Ordinary duplicates retain the first sample, and late arrivals for a
    /// closed window are ignored. Advancing past an incomplete window discards
    /// it. A discontinuity flag marks the accepted exposure. Reusing a closed
    /// number or moving the counter backwards requires an explicit reset.
    ///
    /// A malformed port, element type or extent leaves the window intact,
    /// even when the arrival would otherwise start a newer window.
    pub fn push(
        &mut self,
        port: usize,
        input: AlgorithmInput<'_>,
        sample: SampleMetadata,
    ) -> Result<Option<MatchedInputs<'_, N>>, PortError> {
        let slot = self.slots.get_mut(port).ok_or(PortError::Extra)?;
        let arrival = self.window.classify(port, sample.sequence());
        let retain = matches!(arrival, Arrival::Open | Arrival::Continue) && !sample.is_corrupted();
        slot.stage(input, retain)?;
        Ok(self
            .window
            .record(port, sample, arrival)
            .map(|metadata| MatchedInputs {
                inputs: self.slots.each_ref().map(InputStorage::as_input),
                metadata,
            }))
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
            let arrival = window.classify(port, sample.sequence());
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
        if let Some(active) = self.window.active.take() {
            self.window.last_closed = Some(active);
            return true;
        }
        false
    }

    /// Discard pending arrivals and accept a fresh sequence epoch. The caller
    /// owns any corresponding reset of the downstream controller.
    pub fn reset(&mut self) {
        self.window = ExposureWindow::EMPTY;
    }
}
