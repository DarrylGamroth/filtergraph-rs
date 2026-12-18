//! Exposure-weighted means of held Float32 vectors.

use alloc::{boxed::Box, string::String, vec};
use core::{fmt, mem::size_of, ops::Range};

use crate::{AlgorithmProcessResult, ProcessError, SampleAcquisitionIdentity, SampleMetadata};

/// Tag a completed command mean with the camera identity recorded for its shutter window.
///
/// The shutter owner supplies the schedule window number and physical identity
/// from the same trigger record. Window numbers belong to the exposure-mean
/// time base and can continue across a restart of the camera's own counter.
/// If the fast time base also restarts, drain old means and trigger records
/// before reusing its window numbers.
///
/// A missing match, incomplete or corrupt mean, or conflicting prior identity
/// returns `None`. All publication metadata and the mean values are preserved.
pub fn exposure_mean_metadata(
    mean: SampleMetadata,
    exposure_window: u64,
    camera_identity: SampleAcquisitionIdentity,
) -> Option<SampleMetadata> {
    if mean.sequence() != exposure_window
        || mean.offset() != 0
        || !mean.is_terminal()
        || mean.is_corrupted()
        || mean
            .acquisition_identity()
            .is_some_and(|id| id != camera_identity)
    {
        return None;
    }
    Some(mean.with_acquisition_identity(Some(camera_identity)))
}

/// Invalid construction parameters for an exposure mean.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExposureMeanPreparationError {
    /// The vector extent is zero or exceeds the supported byte extent.
    Extent,
    /// The periods must satisfy `0 < fast_period_ns <= slow_period_ns`.
    Period,
    /// The positive exposure must lie wholly within one slow period.
    Exposure,
    /// A component of the reduced rate ratio does not fit u32.
    Rate,
}

impl fmt::Display for ExposureMeanPreparationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Extent => "exposure-mean vector extent is invalid",
            Self::Period => "exposure-mean periods must satisfy 0 < fast <= slow",
            Self::Exposure => "positive exposure must lie within the slow period",
            Self::Rate => "reduced exposure-mean port rate exceeds u32",
        })
    }
}

impl core::error::Error for ExposureMeanPreparationError {}

/// A rejected exposure mean call, with no state or output change.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExposureMeanError {
    /// An input or output buffer has the wrong extent.
    Process(ProcessError),
    /// The workspace was prepared with different parameters.
    Workspace,
    /// The input has no sample metadata.
    MissingSampleMetadata,
    /// The sample is a piece with nonzero semantic offset.
    Offset,
    /// The fast tick is repeated or goes backward.
    Sequence,
    /// A noncorrupt input overlapping an exposure contains a nonfinite value.
    NonFiniteInput,
}

impl fmt::Display for ExposureMeanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Process(error) => error.fmt(f),
            Self::Workspace => f.write_str("incompatible exposure-mean workspace"),
            Self::MissingSampleMetadata => {
                f.write_str("exposure-mean input sample metadata is required")
            }
            Self::Offset => f.write_str("exposure-mean input offset must be zero"),
            Self::Sequence => f.write_str("exposure-mean input sequence must increase"),
            Self::NonFiniteInput => {
                f.write_str("exposure-mean input overlapping an exposure must be finite")
            }
        }
    }
}

impl core::error::Error for ExposureMeanError {}

/// An exposure mean with fixed fast and slow periods and an offset within the slow period.
///
/// Fast tick `n` holds its input on `[nF, (n+1)F)`. Slow exposure `k` covers
/// `[kS+O, kS+O+E)`. A tick can contribute to two exposures, but can complete
/// at most one because their ends are at least one fast period apart.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExposureMeanPlan {
    extent: usize,
    fast_period_ns: u64,
    slow_period_ns: u64,
    exposure_ns: u64,
    exposure_offset_ns: u64,
    input_rate: (u32, u32),
}

/// Exposure timing carried between successful input ticks.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExposureMeanProgress {
    active_exposure: Option<u64>,
    last_tick: Option<u64>,
    last_output: Option<u64>,
    discontinuity: bool,
}

/// Portion of one exposure covered by a held input vector.
#[derive(Clone, Copy, Debug)]
pub struct ExposureMeanOverlap {
    /// Fast input overlap with the exposure, measured in nanoseconds.
    pub duration_ns: u64,
    /// Clear the sums before accumulating this overlap.
    pub starts_exposure: bool,
    /// Publish the mean after accumulating this overlap.
    pub completes_exposure: bool,
}

/// Prepared exposure timing for one input tick, before numerical admission.
#[derive(Clone, Copy, Debug)]
pub struct ExposureMeanStep {
    progress: ExposureMeanProgress,
    overlaps: [Option<ExposureMeanOverlap>; 2],
    result: AlgorithmProcessResult,
    requires_finite_input: bool,
}

impl ExposureMeanStep {
    /// Return the overlaps in exposure order.
    pub fn overlaps(&self) -> impl Iterator<Item = ExposureMeanOverlap> + '_ {
        self.overlaps.iter().flatten().copied()
    }

    /// Return whether this tick requires finite input before it can be adopted.
    pub const fn requires_finite_input(&self) -> bool {
        self.requires_finite_input
    }

    /// Return the publication result once the tick's numeric work succeeds.
    pub const fn result(&self) -> AlgorithmProcessResult {
        self.result
    }

    /// Return the timing state to adopt after the tick succeeds.
    pub const fn progress(&self) -> ExposureMeanProgress {
        self.progress
    }
}

impl ExposureMeanPlan {
    /// Prepare the exposure and its exact relative input rate.
    pub fn new(
        extent: usize,
        fast_period_ns: u64,
        slow_period_ns: u64,
        exposure_ns: u64,
        exposure_offset_ns: u64,
    ) -> Result<Self, ExposureMeanPreparationError> {
        if extent == 0
            || extent > u32::MAX as usize / size_of::<f32>()
            || extent > isize::MAX as usize / size_of::<f64>()
        {
            return Err(ExposureMeanPreparationError::Extent);
        }
        if fast_period_ns == 0 || fast_period_ns > slow_period_ns {
            return Err(ExposureMeanPreparationError::Period);
        }
        if exposure_ns == 0
            || exposure_offset_ns > slow_period_ns
            || exposure_ns > slow_period_ns - exposure_offset_ns
        {
            return Err(ExposureMeanPreparationError::Exposure);
        }
        let (mut dividend, mut divisor) = (slow_period_ns, fast_period_ns);
        while divisor != 0 {
            (dividend, divisor) = (divisor, dividend % divisor);
        }
        let rate = |period| {
            u32::try_from(period / dividend).map_err(|_| ExposureMeanPreparationError::Rate)
        };
        Ok(Self {
            extent,
            fast_period_ns,
            slow_period_ns,
            exposure_ns,
            exposure_offset_ns,
            input_rate: (rate(slow_period_ns)?, rate(fast_period_ns)?),
        })
    }

    /// Allocate mutable storage for one in-progress exposure.
    pub fn workspace(&self) -> ExposureMeanWorkspace {
        ExposureMeanWorkspace {
            plan: *self,
            sums: vec![0.0; self.extent].into_boxed_slice(),
            progress: ExposureMeanProgress::default(),
        }
    }

    fn exposure(&self, sequence: u64) -> Range<u128> {
        let start = u128::from(sequence) * u128::from(self.slow_period_ns)
            + u128::from(self.exposure_offset_ns);
        start..start + u128::from(self.exposure_ns)
    }

    /// Return the number of independent Float32 coordinates.
    pub const fn extent(&self) -> usize {
        self.extent
    }

    /// Return the duration of each complete exposure in nanoseconds.
    pub const fn exposure_ns(&self) -> u64 {
        self.exposure_ns
    }

    /// Prepare timing for one tick without advancing the admitted exposure.
    /// Adopt the returned progress only after any required finite-input check
    /// and accumulation succeed.
    pub fn prepare_step(
        &self,
        mut progress: ExposureMeanProgress,
        sample: SampleMetadata,
    ) -> Result<ExposureMeanStep, ExposureMeanError> {
        if sample.offset() != 0 {
            return Err(ExposureMeanError::Offset);
        }
        let tick = sample.sequence();
        if progress.last_tick.is_some_and(|last| tick <= last) {
            return Err(ExposureMeanError::Sequence);
        }

        let adjacent = progress.last_tick.is_some_and(|last| tick - last == 1);
        progress.last_tick = Some(tick);
        progress.discontinuity |= sample.is_discontinuous();
        if !adjacent || sample.is_discontinuous() || sample.is_corrupted() {
            progress.active_exposure = None;
        }
        let mut step = ExposureMeanStep {
            progress,
            overlaps: [None; 2],
            result: AlgorithmProcessResult::deferred(),
            requires_finite_input: false,
        };
        if sample.is_corrupted() {
            return Ok(step);
        }

        let fast = u128::from(self.fast_period_ns);
        let slow = u128::from(self.slow_period_ns);
        let start = u128::from(tick) * fast;
        let end = start + fast;
        // F <= S bounds both period indices by the original tick and limits
        // the tick to two overlapping periods.
        let first = (start / slow) as u64;
        let last = ((end - 1) / slow) as u64;
        for (sequence, slot) in (first..=last).zip(&mut step.overlaps) {
            let exposure = self.exposure(sequence);
            let overlap_start = start.max(exposure.start);
            let overlap_end = end.min(exposure.end);
            if overlap_start >= overlap_end {
                continue;
            }
            step.requires_finite_input = true;
            let starts_exposure = step.progress.active_exposure != Some(sequence);
            if starts_exposure {
                if overlap_start != exposure.start {
                    continue;
                }
                step.progress.active_exposure = Some(sequence);
            }
            let completes_exposure = overlap_end == exposure.end;
            *slot = Some(ExposureMeanOverlap {
                duration_ns: (overlap_end - overlap_start) as u64,
                starts_exposure,
                completes_exposure,
            });
            if completes_exposure {
                let discontinuity = step.progress.discontinuity
                    || step
                        .progress
                        .last_output
                        .is_some_and(|last| sequence - last != 1);
                step.progress.active_exposure = None;
                step.progress.last_output = Some(sequence);
                step.progress.discontinuity = false;
                step.result = AlgorithmProcessResult::complete_with_metadata(
                    SampleMetadata::new(sequence, 0)
                        .with_terminal(true)
                        .with_discontinuity(discontinuity),
                );
            }
        }
        Ok(step)
    }

    /// Integrate one held vector, writing `mean` only on complete exposure coverage.
    ///
    /// Gaps, corrupt samples, and explicit discontinuities discard an unfinished
    /// exposure. The current noncorrupt tick can start an exposure whose opening
    /// it covers. Duplicate and backward ticks require an explicit reset.
    pub fn process(
        &self,
        mean: &mut [f32],
        workspace: &mut ExposureMeanWorkspace,
        input: &[f32],
        sample: SampleMetadata,
    ) -> Result<AlgorithmProcessResult, ExposureMeanError> {
        if workspace.plan != *self {
            return Err(ExposureMeanError::Workspace);
        }
        if input.len() != self.extent {
            return Err(ExposureMeanError::Process(ProcessError::InputExtent {
                expected: self.extent,
                actual: input.len(),
            }));
        }
        if mean.len() != self.extent {
            return Err(ExposureMeanError::Process(ProcessError::OutputExtent {
                expected: self.extent,
                actual: mean.len(),
            }));
        }
        let step = self.prepare_step(workspace.progress, sample)?;
        if step.requires_finite_input() && input.iter().any(|value| !value.is_finite()) {
            return Err(ExposureMeanError::NonFiniteInput);
        }
        for overlap in step.overlaps() {
            if overlap.starts_exposure {
                workspace.sums.fill(0.0);
            }
            let duration = overlap.duration_ns as f64;
            for (sum, &value) in workspace.sums.iter_mut().zip(input) {
                *sum += f64::from(value) * duration;
            }
            if overlap.completes_exposure {
                let exposure_ns = self.exposure_ns as f64;
                let limit = f64::from(f32::MAX);
                for (value, &sum) in mean.iter_mut().zip(&workspace.sums) {
                    // The exact mean lies within the finite input range.
                    *value = (sum / exposure_ns).clamp(-limit, limit) as f32;
                }
            }
        }
        workspace.progress = step.progress();
        Ok(step.result())
    }
}

/// Preallocated Float64 sums and exposure lifecycle state for one input stream.
#[derive(Debug)]
pub struct ExposureMeanWorkspace {
    plan: ExposureMeanPlan,
    sums: Box<[f64]>,
    progress: ExposureMeanProgress,
}

impl ExposureMeanWorkspace {
    /// Begin a new stream epoch, discarding the unfinished exposure.
    pub fn reset(&mut self) {
        self.progress = ExposureMeanProgress::default();
    }
}

crate::filtergraph_algorithm! {
    /// Conditionally publish one Float32 vector mean per complete exposure.
    ///
    /// See [`ExposureMeanF32Configuration`] for preparation and coordinate conventions.
    pub ExposureMeanF32 {
        label = "exposure-mean-f32";
        /// Prepare [`ExposureMeanF32`]. Express both periods, exposure duration and offset in
        /// nanoseconds on one time base. A mean requires coverage of the entire exposure by
        /// held input values.
        configuration ExposureMeanF32Configuration {
            /// Number of elements in a complete sample.
            extent: usize = GraphRebuild;
            /// Duration of one held input in nanoseconds.
            fast_period_ns: u64 = GraphRebuild;
            /// Interval between exposure windows in nanoseconds.
            slow_period_ns: u64 = GraphRebuild;
            /// Integration window length in nanoseconds.
            exposure_ns: u64 = Construction;
            /// Window offset in nanoseconds.
            exposure_offset_ns: u64 = Construction, default = 0;
            /// Scientific identifier shared by input and output.
            schema: String = GraphRebuild;
        }
        plan = ExposureMeanPlan;
        workspace = ExposureMeanWorkspace;
        properties = none;
        dimensions |plan, _workspace| {
            extent = plan.extent;
            input_rate = plan.input_rate;
        }
        inputs {
            input: f32 [extent] = "input", schema = configuration.schema.as_str(),
                sample = input_sample, rate = [input_rate.0, input_rate.1];
        }
        outputs {
            mean: f32 [extent] = "mean", schema = configuration.schema.as_str(),
                publication = conditional;
        }
        prepare |configuration| {
            let plan = ExposureMeanPlan::new(
                configuration.extent,
                configuration.fast_period_ns,
                configuration.slow_period_ns,
                configuration.exposure_ns,
                configuration.exposure_offset_ns,
            )?;
            Ok((plan, plan.workspace()))
        }
        prepare_error = ExposureMeanPreparationError;
        process |plan, workspace| {
            let sample = input_sample.ok_or(ExposureMeanError::MissingSampleMetadata)?;
            plan.process(mean, workspace, input, sample)
        }
        process_error = ExposureMeanError;
        reset |_plan, workspace| { workspace.reset(); }
    }
}
