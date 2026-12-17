//! Independently timed SCC and low-order camera branches sharing a mirror.
//! A published DM command is the only transition that returns new feedback.
mod cpu;
pub use cpu::{CpuDualStages, DualStageError, LowOrderCentroid};

use crate::{
    CenterOfGravityPlan, ClosedLoopCorrectionPlan, DenseVectorReconstructorPlan,
    PdmCommandF32Configuration, PixelSelectionPlan, SampleAcquisitionIdentity, SampleMetadata,
    SccChoppedResidualPlan, VdmShapeOffsetPlan, VdmToPdmPlan, VectorOffsetPlan,
};

/// One complete camera exposure in the configured detector layout.
#[derive(Clone, Copy, Debug)]
pub struct CameraFrame<'a> {
    /// One image in detector order.
    pub pixels: &'a [f32],
    /// Exposure and publication information.
    pub metadata: SampleMetadata,
}

/// Stages following a branch's measurement. Projection maps modes to the
/// common virtual actuator basis before summation.
pub struct CameraControl<'a> {
    /// Sensor samples to modal measurements.
    pub reconstruction: &'a DenseVectorReconstructorPlan,
    /// Calibrated modal offset.
    pub reference: &'a VectorOffsetPlan,
    /// Modal integrator with constraint feedback.
    pub controller: &'a ClosedLoopCorrectionPlan<f32>,
    /// Modes to active virtual actuators.
    pub projection: &'a DenseVectorReconstructorPlan,
}

/// Calibrated two-camera controller. The selector matrices route physical
/// constraint feedback, projected to modes, to the corresponding integrators.
pub struct DualControlPlan<'a> {
    /// Selection, chop pairing and reference subtraction.
    pub scc: &'a SccChoppedResidualPlan,
    /// Low-order sensor support.
    pub low_order_pixels: &'a PixelSelectionPlan<f32>,
    /// Centroid calibration in the selected pixel order.
    pub centroid: &'a CenterOfGravityPlan<f32>,
    /// SCC and low-order controls, in that order.
    pub cameras: [CameraControl<'a>; 2],
    /// Shape offset in physical coordinates.
    pub shape: &'a VdmShapeOffsetPlan,
    /// Active virtual to physical actuator projection.
    pub completion: &'a VdmToPdmPlan<f32>,
    /// Limits and initial physical command.
    pub command: PdmCommandF32Configuration,
    /// Physical constraint residuals to modes.
    pub feedback: &'a DenseVectorReconstructorPlan,
    /// Feedback maps in camera order.
    pub selectors: [&'a DenseVectorReconstructorPlan; 2],
}

impl DualControlPlan<'_> {
    /// Verify the dimensions of every cross-stage link before allocating buffers.
    pub fn compatible(&self) -> bool {
        let active = self.completion.active_vdm_size();
        let physical = self.completion.physical_actuator_extent();
        let inputs = [self.scc.selection().len(), 2];
        self.low_order_pixels.len() == self.centroid.len()
            && self.shape.active_offset().len() == active
            && self.shape.shape_offset().len() == physical
            && self.command.actuator_count == physical
            && self.feedback.columns() == physical
            && self.cameras.iter().enumerate().all(|(i, c)| {
                let modes = c.controller.state_length();
                c.reconstruction.columns() == inputs[i]
                    && c.reconstruction.rows() == modes
                    && c.reference.offset().len() == modes
                    && c.projection.columns() == modes
                    && c.projection.rows() == active
                    && self.selectors[i].columns() == self.feedback.rows()
                    && self.selectors[i].rows() == modes
            })
    }
}

/// Stages own retained branch corrections and one-step delayed feedback.
/// A priming SCC image changes only the optical history. An invalid low-order
/// centroid publishes the held correction without consuming feedback.
pub trait DualStages {
    /// Backend preparation or execution error.
    type Error;
    /// Full detector extents in camera order.
    fn image_lengths(&self) -> [usize; 2];
    /// Process one exposure. Return false while priming the pair.
    fn scc(&mut self, frame: CameraFrame<'_>) -> Result<bool, Self::Error>;
    /// Update or hold the low-order correction.
    fn low_order(&mut self, frame: CameraFrame<'_>) -> Result<(), Self::Error>;
    /// Condition the sum and store feedback for subsequent arrivals.
    fn mirror(&mut self) -> Result<(), Self::Error>;
    /// Read the most recent accepted command.
    fn demanded(&self) -> Option<&[f32]>;
    /// Clear branch and mirror histories.
    fn reset(&mut self) -> Result<(), Self::Error>;
}

/// A successful update retains the last contributing exposure of each camera.
#[derive(Debug)]
pub struct CommandPublication<T> {
    /// Conditioned physical command.
    pub demanded: T,
    /// Independent command identity and reference timestamp.
    pub metadata: SampleMetadata,
    /// True for each branch that contributed a new correction.
    pub updated: [bool; 2],
    /// Most recent contributing exposure of each camera.
    pub contributors: [Option<SampleMetadata>; 2],
}

/// Host view of a published mirror command.
pub type MirrorPublication<'a> = CommandPublication<&'a [f32]>;

/// Failure to admit or complete a dual-camera update.
#[derive(Debug, PartialEq)]
pub enum DualControlError<E> {
    /// Command identities require a nonzero domain.
    InvalidDomain,
    /// A supplied frame has the wrong detector extent.
    ImageExtent,
    /// No more generations or sequence numbers remain.
    Exhausted,
    /// A previous stage failed. Reset all stages together.
    RequiresReset,
    /// The shared stage completed without a command.
    MissingCommand,
    /// The backend reported an error.
    Stage(E),
}

/// Coordinator for simultaneous or staggered arrivals. The shared stage runs
/// at most once per call. A failed stage requires a reset before more inputs.
pub struct DualController<S> {
    stages: S,
    domain: [u8; 16],
    generation: u64,
    sequence: u64,
    previous: [Option<SampleMetadata>; 2],
    contributors: [Option<SampleMetadata>; 2],
    failed: bool,
}

fn newer(previous: Option<SampleMetadata>, sample: SampleMetadata) -> bool {
    let Some(last) = previous else { return true };
    match (last.acquisition_identity(), sample.acquisition_identity()) {
        (Some(a), Some(b)) => {
            a.domain() == b.domain()
                && (b.generation(), b.sequence()) > (a.generation(), a.sequence())
        }
        _ => sample.sequence() > last.sequence(),
    }
}

impl<S: DualStages> DualController<S> {
    /// Use a unique publication domain distinct from the two camera domains.
    pub fn new(stages: S, domain: [u8; 16]) -> Result<Self, DualControlError<S::Error>> {
        if domain == [0; 16] {
            return Err(DualControlError::InvalidDomain);
        }
        Ok(Self {
            stages,
            domain,
            generation: 1,
            sequence: 0,
            previous: [None; 2],
            contributors: [None; 2],
            failed: false,
        })
    }

    /// Reset both cameras and mirror state in a new publication generation.
    pub fn reset(&mut self) -> Result<(), DualControlError<S::Error>> {
        self.failed = true;
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or(DualControlError::Exhausted)?;
        self.stages.reset().map_err(DualControlError::Stage)?;
        self.sequence = 0;
        self.previous = [None; 2];
        self.contributors = [None; 2];
        self.failed = false;
        Ok(())
    }

    /// Ignore missing, corrupted, stale or repeated inputs. A priming SCC
    /// exposure does not prevent a simultaneous low-order publication.
    pub fn process(
        &mut self,
        scc: Option<CameraFrame<'_>>,
        low_order: Option<CameraFrame<'_>>,
    ) -> Result<Option<MirrorPublication<'_>>, DualControlError<S::Error>> {
        let frames = [scc, low_order];
        self.process_with(
            frames.map(|frame| frame.map(|f| (f.metadata, f.pixels.len()))),
            |stages, i, _| {
                let frame = frames[i].expect("admitted arrival");
                if i == 0 {
                    stages.scc(frame)
                } else {
                    stages.low_order(frame).map(|()| true)
                }
            },
            |stages| stages.demanded().ok_or(DualControlError::MissingCommand),
        )
    }

    /// Bind transport-specific storage before the first arrival.
    pub fn prepare_storage(
        &mut self,
        prepare: impl FnOnce(&mut S) -> Result<(), S::Error>,
    ) -> Result<(), DualControlError<S::Error>> {
        if self.failed || self.previous != [None; 2] || self.sequence != 0 || self.generation != 1 {
            return Err(DualControlError::RequiresReset);
        }
        self.failed = true;
        prepare(&mut self.stages).map_err(DualControlError::Stage)?;
        self.failed = false;
        Ok(())
    }

    /// Apply the same acquisition and mirror transaction to externally held
    /// frames. The update callback runs only for fresh, usable arrivals. It
    /// returns false for a priming exposure that contributes no correction.
    pub fn process_with<'a, T>(
        &'a mut self,
        arrivals: [Option<(SampleMetadata, usize)>; 2],
        mut update: impl FnMut(&mut S, usize, SampleMetadata) -> Result<bool, S::Error>,
        publish: impl FnOnce(&'a S) -> Result<T, DualControlError<S::Error>>,
    ) -> Result<Option<CommandPublication<T>>, DualControlError<S::Error>> {
        if self.failed {
            return Err(DualControlError::RequiresReset);
        }
        for (frame, n) in arrivals.into_iter().zip(self.stages.image_lengths()) {
            if frame.is_some_and(|(_, len)| len != n) {
                return Err(DualControlError::ImageExtent);
            }
        }
        let mut updated = [false; 2];
        let mut reference = None;
        self.failed = true;
        for (i, frame) in arrivals.into_iter().enumerate() {
            let Some((meta, _)) = frame else { continue };
            if meta.is_corrupted() || !newer(self.previous[i], meta) {
                continue;
            }
            self.previous[i] = Some(meta);
            if !update(&mut self.stages, i, meta).map_err(DualControlError::Stage)? {
                continue;
            }
            self.contributors[i] = Some(meta);
            updated[i] = true;
            reference = meta.reference_timestamp();
        }
        if updated == [false; 2] {
            self.failed = false;
            return Ok(None);
        }
        let sequence = self
            .sequence
            .checked_add(1)
            .ok_or(DualControlError::Exhausted)?;
        let identity = SampleAcquisitionIdentity::new(self.domain, self.generation, sequence)
            .map_err(|_| DualControlError::InvalidDomain)?;
        self.stages.mirror().map_err(DualControlError::Stage)?;
        let demanded = publish(&self.stages)?;
        self.sequence = sequence;
        self.failed = false;
        let metadata = SampleMetadata::new(sequence, 0)
            .with_terminal(true)
            .with_acquisition_identity(Some(identity))
            .with_reference_timestamp(reference);
        Ok(Some(CommandPublication {
            demanded,
            metadata,
            updated,
            contributors: self.contributors,
        }))
    }
}
