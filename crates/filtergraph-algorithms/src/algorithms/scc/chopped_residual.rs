//! Private image selection, optical differencing and full-support SCC residuals.
use crate::{
    AlgorithmPlan, ChoppedImageDifferenceError, ChoppedImageDifferencePlan, ChoppedImageKind,
    ExecutionStrategy, IntermediateStorage, PixelSelectionPlan, SampleAcquisitionIdentity,
    SampleMetadata, SccPixelResidualError, SccPixelResidualPlan,
};
use alloc::{boxed::Box, vec};

/// Admitted optical history, independent of downstream publication.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChoppedPairHistory {
    previous: Option<(SampleAcquisitionIdentity, u64)>,
    retained: Option<ChoppedImageKind>,
}

impl ChoppedPairHistory {
    /// Admit metadata without changing state on failure. A complete pair
    /// returns the role of the current exposure. None means priming.
    pub fn admit(
        &mut self,
        plan: &ChoppedImageDifferencePlan<f32>,
        sample: SampleMetadata,
    ) -> Result<Option<ChoppedImageKind>, ChoppedImageDifferenceError> {
        let (kind, adjacent, clear) = plan.admit_sample(sample, self.previous)?;
        let paired = adjacent && self.retained.is_some_and(|old| old != kind);
        self.retained = (!clear).then_some(kind);
        self.previous = sample
            .acquisition_identity()
            .zip(sample.exposure_duration_nanoseconds());
        Ok(paired.then_some(kind))
    }

    /// Forget the retained pixels while keeping acquisition ordering.
    pub fn recover(&mut self) {
        self.retained = None;
    }
}

/// Immutable SCC composition. The detector selection may be sparse. The
/// residual must consume the entire chopped vector in its original order.
#[derive(Clone, Debug)]
pub struct SccChoppedResidualPlan {
    selection: PixelSelectionPlan<f32>,
    chop: ChoppedImageDifferencePlan<f32>,
    residual: SccPixelResidualPlan<f32>,
}

impl SccChoppedResidualPlan {
    /// Return None for shapes or masks requiring separate operations.
    pub fn new(
        selection: PixelSelectionPlan<f32>,
        chop: ChoppedImageDifferencePlan<f32>,
        residual: SccPixelResidualPlan<f32>,
    ) -> Option<Self> {
        let n = selection.len();
        (chop.pixel_count() == n && residual.pixel_count() == n && residual.selected_count() == n)
            .then_some(Self {
                selection,
                chop,
                residual,
            })
    }
    /// Detector layout and selected coordinates.
    pub fn selection(&self) -> &PixelSelectionPlan<f32> {
        &self.selection
    }
    /// Exposure admission rules.
    pub fn chop(&self) -> &ChoppedImageDifferencePlan<f32> {
        &self.chop
    }
    /// Reference and acceptance threshold.
    pub fn residual(&self) -> &SccPixelResidualPlan<f32> {
        &self.residual
    }

    /// Prepare private storage once for a stream of detector images.
    pub fn prepare(self) -> SccChoppedResidual {
        self.prepare_with_strategy(ExecutionStrategy::Auto)
    }

    /// Decide whether to pack the selection before differencing. The packed
    /// path reuses the unpublished residual array, including during staging.
    pub fn prepare_with_strategy(self, strategy: ExecutionStrategy) -> SccChoppedResidual {
        let n = self.selection.len();
        SccChoppedResidual {
            plan: self,
            strategy,
            pairs: ChoppedPairHistory::default(),
            fraction: None,
            candidate: None,
            pending: None,
            history: vec![0.0; n].into_boxed_slice(),
            values: vec![0.0; n].into_boxed_slice(),
            validity: vec![false; n].into_boxed_slice(),
        }
    }
}

/// The node responsible for rejecting an SCC exposure.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SccChoppedResidualError {
    /// Exposure metadata failed admission before any state update.
    Admission(ChoppedImageDifferenceError),
    /// Input extent mismatch, priming, or too few valid pixels.
    Residual(SccPixelResidualError),
}

impl core::fmt::Display for SccChoppedResidualError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Admission(error) => error.fmt(f),
            Self::Residual(error) => error.fmt(f),
        }
    }
}

impl core::error::Error for SccChoppedResidualError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Admission(error) => Some(error),
            Self::Residual(error) => Some(error),
        }
    }
}

/// Rolling SCC history and private residual storage.
pub struct SccChoppedResidual {
    plan: SccChoppedResidualPlan,
    strategy: ExecutionStrategy,
    pairs: ChoppedPairHistory,
    fraction: Option<f32>,
    candidate: Option<Box<[f32]>>,
    pending: Option<(
        SampleMetadata,
        ChoppedPairHistory,
        Result<f32, SccPixelResidualError>,
    )>,
    history: Box<[f32]>,
    values: Box<[f32]>,
    validity: Box<[bool]>,
}

impl SccChoppedResidual {
    /// Prepared storage for the selected image, independent of optical history.
    pub fn selection_storage(&self) -> IntermediateStorage {
        match self.strategy {
            ExecutionStrategy::Auto => IntermediateStorage::Direct,
            ExecutionStrategy::Materialized => IntermediateStorage::Materialized,
        }
    }

    /// Forget the retained pixels, preserving acquisition ordering.
    pub fn recover(&mut self) {
        self.pending = None;
        self.fraction = None;
        self.pairs.recover();
    }

    /// Reset acquisition ordering and require a new priming exposure.
    pub fn reset(&mut self) {
        self.pending = None;
        self.fraction = None;
        self.pairs = ChoppedPairHistory::default();
    }

    /// Borrow results only on success. An admitted exposure becomes history
    /// even on priming or insufficient validity, as in the two-stage graph.
    pub fn process(
        &mut self,
        image: &[f32],
        sample: SampleMetadata,
    ) -> Result<(&[f32], &[bool], f32), SccChoppedResidualError> {
        self.measure(image, sample)?;
        self.commit(sample)
    }

    /// Reserve a second selected exposure when selection and acceptance
    /// occur in different callbacks. The ordinary single-call path needs none.
    pub fn with_staging(mut self) -> Self {
        self.candidate = Some(vec![0.; self.history.len()].into_boxed_slice());
        self
    }

    /// Evaluate without advancing history. A later stage supersedes a frame
    /// abandoned upstream. Pair completeness is reported only at commit.
    pub fn stage(
        &mut self,
        image: &[f32],
        sample: SampleMetadata,
    ) -> Result<(), SccChoppedResidualError> {
        if self.candidate.is_none() {
            return Err(SccChoppedResidualError::Admission(
                ChoppedImageDifferenceError::WorkspaceExtent,
            ));
        }
        self.measure(image, sample)
    }

    fn measure(
        &mut self,
        image: &[f32],
        sample: SampleMetadata,
    ) -> Result<(), SccChoppedResidualError> {
        use SccChoppedResidualError::{Admission, Residual};
        use SccPixelResidualError as Error;
        self.pending = None;
        self.fraction = None;
        if image.len() < self.plan.selection.image_extent() {
            return Err(Residual(Error::DimensionMismatch));
        }
        let mut next = self.pairs;
        let pair = next.admit(&self.plan.chop, sample).map_err(Admission)?;
        let mut count = 0;
        let selection = &self.plan.selection;
        let mut update = |i: usize, current: f32| {
            let previous = self.history[i];
            if let Some(candidate) = &mut self.candidate {
                candidate[i] = current;
            } else {
                self.history[i] = current;
            }
            let Some(kind) = pair else { return 0. };
            let delta = if kind == ChoppedImageKind::Fringed {
                current - previous
            } else {
                previous - current
            };
            let value = delta - self.plan.residual.reference_image()[i];
            let valid = value.is_finite();
            self.validity[i] = valid;
            count += usize::from(valid);
            if valid { value } else { 0.0 }
        };
        match self.strategy {
            ExecutionStrategy::Auto => {
                for (i, index) in selection.iter_indices().enumerate() {
                    self.values[i] = update(i, image[index]);
                }
            }
            ExecutionStrategy::Materialized => {
                // measure() withdrew the previous result before reaching here.
                selection
                    .process(&mut self.values, &mut selection.workspace(), image)
                    .map_err(|_| Residual(Error::DimensionMismatch))?;
                for (i, value) in self.values.iter_mut().enumerate() {
                    *value = update(i, *value);
                }
            }
        }
        let result = if pair.is_none() {
            Err(Error::IncompletePair)
        } else if count < self.plan.residual.minimum_valid_count() {
            Err(Error::InsufficientValidPixels)
        } else {
            Ok(count as f32 / self.values.len() as f32)
        };
        self.pending = Some((sample, next, result));
        Ok(())
    }

    /// Accept the staged optical exposure after upstream metadata propagation.
    /// An incomplete pair or insufficient validity still commits the exposure.
    pub fn commit(
        &mut self,
        sample: SampleMetadata,
    ) -> Result<(&[f32], &[bool], f32), SccChoppedResidualError> {
        let (_, next, result) = self
            .pending
            .take()
            .filter(|(original, _, _)| *original == sample)
            .ok_or(SccChoppedResidualError::Admission(
                ChoppedImageDifferenceError::SequenceInvalid,
            ))?;
        if let Some(candidate) = &mut self.candidate {
            core::mem::swap(candidate, &mut self.history);
        }
        self.pairs = next;
        let fraction = result.map_err(SccChoppedResidualError::Residual)?;
        self.fraction = Some(fraction);
        Ok((&self.values, &self.validity, fraction))
    }

    /// Borrow the current accepted frame for a later publication callback.
    /// A rejected attempt, reset or recovery makes the result unavailable.
    pub fn result(&self) -> Option<(&[f32], &[bool], f32)> {
        Some((&self.values, &self.validity, self.fraction?))
    }
}
