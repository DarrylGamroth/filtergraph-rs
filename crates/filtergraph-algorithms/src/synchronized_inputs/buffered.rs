use super::{AcquisitionArrival, AcquisitionMatch, SampleMetadata, SynchronizedInputCounters};
use alloc::collections::TryReserveError;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug)]
struct Window<const N: usize> {
    sequence: Option<u64>,
    metadata: [Option<SampleMetadata>; N],
    discontinuity: bool,
}

impl<const N: usize> Window<N> {
    const EMPTY: Self = Self {
        sequence: None,
        metadata: [None; N],
        discontinuity: false,
    };
}

#[derive(Clone, Copy, Debug)]
struct Admission<const N: usize> {
    acquisition: AcquisitionMatch,
    watermarks: [Option<u64>; N],
    retired_through: Option<u64>,
    last_terminal: Option<u64>,
    first_loss: Option<u64>,
    generation_changed: bool,
    counters: SynchronizedInputCounters,
}

impl<const N: usize> Default for Admission<N> {
    fn default() -> Self {
        Self {
            acquisition: AcquisitionMatch::default(),
            watermarks: [None; N],
            retired_through: None,
            last_terminal: None,
            first_loss: None,
            generation_changed: false,
            counters: SynchronizedInputCounters::default(),
        }
    }
}

impl<const N: usize> Admission<N> {
    fn record_loss(&mut self, sequence: u64) {
        self.first_loss = Some(self.first_loss.map_or(sequence, |lost| lost.min(sequence)));
    }

    fn terminal(&mut self, sequence: u64) {
        self.retired_through = Some(sequence);
        self.last_terminal = Some(sequence);
        if self.first_loss.is_some_and(|lost| lost < sequence) {
            self.first_loss = None;
        }
    }

    fn discontinuity(&self, sequence: u64) -> bool {
        self.generation_changed
            || self.first_loss.is_some_and(|lost| lost < sequence)
            || self
                .last_terminal
                .is_some_and(|last| last.checked_add(1) != Some(sequence))
    }
}

#[derive(Clone, Debug)]
pub(super) struct BufferedWindows<const N: usize> {
    windows: Vec<Window<N>>,
    admission: Admission<N>,
}

#[derive(Debug)]
pub(super) struct BufferedArrival<const N: usize> {
    pub(super) slot: Option<usize>,
    pub(super) matched: Option<[Option<SampleMetadata>; N]>,
    pub(super) generation_changed: bool,
}

impl<const N: usize> Default for BufferedArrival<N> {
    fn default() -> Self {
        Self {
            slot: None,
            matched: None,
            generation_changed: false,
        }
    }
}

impl<const N: usize> BufferedWindows<N> {
    pub(super) const METADATA_BYTES_PER_WINDOW: usize = size_of::<Window<N>>();

    pub(super) fn new(depth: usize) -> Result<Self, TryReserveError> {
        let mut windows = Vec::new();
        windows.try_reserve_exact(depth)?;
        windows.resize(depth, Window::EMPTY);
        Ok(Self {
            windows,
            admission: Admission::default(),
        })
    }

    pub(super) fn copy_from(&mut self, active: &Self) {
        self.windows.copy_from_slice(&active.windows);
        self.admission = active.admission;
    }

    pub(super) fn counters(&self) -> SynchronizedInputCounters {
        self.admission.counters
    }

    fn oldest(&self) -> Option<(usize, u64)> {
        self.windows
            .iter()
            .enumerate()
            .filter_map(|(slot, window)| window.sequence.map(|sequence| (slot, sequence)))
            .min_by_key(|&(_, sequence)| sequence)
    }

    pub(super) fn pending_metadata(&self) -> [Option<SampleMetadata>; N] {
        self.oldest()
            .map_or([None; N], |(slot, _)| self.windows[slot].metadata)
    }

    pub(super) fn expire(&mut self) -> bool {
        let Some((slot, sequence)) = self.oldest() else {
            return false;
        };
        self.windows[slot] = Window::EMPTY;
        self.admission.retired_through = Some(sequence);
        self.admission.record_loss(sequence);
        true
    }

    fn flush(&mut self) {
        for window in &mut self.windows {
            if let Some(sequence) = window.sequence {
                self.admission.retired_through = Some(
                    self.admission
                        .retired_through
                        .map_or(sequence, |retired| retired.max(sequence)),
                );
                self.admission.record_loss(sequence);
                *window = Window::EMPTY;
            }
        }
    }

    pub(super) fn reset(&mut self) {
        self.flush();
        self.admission.generation_changed = false;
        self.admission.first_loss = None;
        self.admission.last_terminal = self.admission.retired_through;
    }

    fn stale(&mut self) -> BufferedArrival<N> {
        let count = &mut self.admission.counters.stale_arrivals;
        *count = count.saturating_add(1);
        BufferedArrival::default()
    }

    pub(super) fn record(&mut self, port: usize, sample: SampleMetadata) -> BufferedArrival<N> {
        let mut arrival = BufferedArrival::default();
        let sequence = match self.admission.acquisition.classify(sample) {
            AcquisitionArrival::Stale => return self.stale(),
            AcquisitionArrival::DomainChanged => {
                self.admission.acquisition.domain_changed = true;
                self.flush();
                return arrival;
            }
            AcquisitionArrival::Incoherent => {
                self.flush();
                return arrival;
            }
            AcquisitionArrival::Current(sequence) => sequence,
            AcquisitionArrival::Adopt(identity) => {
                arrival.generation_changed = self.admission.acquisition.cohort.is_some();
                self.windows.fill(Window::EMPTY);
                self.admission = Admission {
                    generation_changed: arrival.generation_changed,
                    counters: self.admission.counters,
                    ..Admission::default()
                };
                self.admission.acquisition.adopt(identity);
                identity.sequence()
            }
        };

        if self
            .admission
            .retired_through
            .is_some_and(|retired| sequence <= retired)
            || self.admission.watermarks[port].is_some_and(|latest| sequence < latest)
        {
            return self.stale();
        }
        if self.admission.watermarks[port] == Some(sequence) {
            if let Some(window) = self
                .windows
                .iter_mut()
                .find(|window| window.sequence == Some(sequence))
            {
                window.discontinuity |= sample.is_discontinuous();
                return arrival;
            }
            return self.stale();
        }

        self.admission.watermarks[port] = Some(sequence);
        // A producer advancing past a missing contribution makes that window
        // impossible. Other older windows can still finish with their retained data.
        let mut present = None;
        let mut vacant = None;
        let mut oldest = None;
        for (slot, window) in self.windows.iter_mut().enumerate() {
            if let Some(pending) = window.sequence {
                if pending == sequence {
                    present = Some(slot);
                } else if pending < sequence && window.metadata[port].is_none() {
                    self.admission.record_loss(pending);
                    *window = Window::EMPTY;
                    vacant = Some(slot);
                }
                if window.sequence.is_some() && oldest.is_none_or(|(_, earlier)| pending < earlier)
                {
                    oldest = Some((slot, pending));
                }
            } else {
                vacant = Some(slot);
            }
        }
        let slot = if let Some(present) = present {
            present
        } else {
            // A missing window is already obsolete if any of its participants
            // has advanced past it. This also fences holes without tombstones.
            if self
                .admission
                .watermarks
                .iter()
                .flatten()
                .any(|&latest| latest > sequence)
            {
                return self.stale();
            }
            let slot = vacant.unwrap_or_else(|| {
                let (slot, oldest) = oldest.expect("a full buffer has an oldest pending window");
                self.admission.retired_through = Some(oldest);
                self.admission.record_loss(oldest);
                let count = &mut self.admission.counters.overflow_windows;
                *count = count.saturating_add(1);
                slot
            });
            self.windows[slot] = Window {
                sequence: Some(sequence),
                ..Window::EMPTY
            };
            slot
        };

        let window = &mut self.windows[slot];
        window.metadata[port] = Some(sample);
        window.discontinuity |= sample.is_discontinuous();
        arrival.slot = Some(slot);
        if window.metadata.iter().all(Option::is_some) {
            // If an older window lacked any contribution, that port advancing
            // to this fully received sequence would already have retired it.
            let discontinuity = window.discontinuity || self.admission.discontinuity(sequence);
            let metadata = window.metadata;
            *window = Window::EMPTY;
            self.admission.terminal(sequence);
            if !metadata
                .iter()
                .flatten()
                .any(|sample| sample.is_corrupted())
            {
                arrival.matched =
                    Some(metadata.map(|sample| {
                        sample.map(|sample| sample.with_discontinuity(discontinuity))
                    }));
                self.admission.generation_changed = false;
            }
        }
        arrival
    }
}
