//! Rolling fringed-minus-unfringed differencing on complete resident exposures.
use super::{Arguments, Bindings, ResidentVector, kernel_slice, slice};
use crate::{Error, driver::DeviceBuffer};
use filtergraph_algorithms::{
    AlgorithmProcessResult, ChoppedDetectorDifferencePlan,
    ChoppedImageDifferenceError as SampleError, ChoppedImageDifferencePlan, ChoppedImageKind,
    ChoppedPairHistory, ExecutionStrategy, IntermediateStorage, PixelSelectionPlan, SampleMetadata,
    SccChoppedResidualPlan, SccPixelResidualError,
};

#[repr(u32)]
enum Pair {
    Priming = 0,
    CurrentFringed = 1,
    CurrentUnfringed = 2,
}

fn mode(role: Option<ChoppedImageKind>) -> Pair {
    match role {
        Some(ChoppedImageKind::Fringed) => Pair::CurrentFringed,
        Some(ChoppedImageKind::Unfringed) => Pair::CurrentUnfringed,
        _ => Pair::Priming,
    }
}

const MODES: &[Option<u32>] = &[
    Some(Pair::Priming as u32),
    Some(Pair::CurrentFringed as u32),
    Some(Pair::CurrentUnfringed as u32),
];

struct Exposure {
    image: DeviceBuffer<f32>,
    validity: DeviceBuffer<u8>,
}

struct Buffers {
    image: DeviceBuffer<f32>,
    input_validity: Option<DeviceBuffer<u8>>,
    exposure: [Exposure; 2],
    output_validity: Option<[DeviceBuffer<u8>; 2]>,
    pair_status: [DeviceBuffer<u8>; 2],
    invalid: f32,
}

impl Bindings for Buffers {
    const CHECK_STATUS: bool = false;

    fn capture_modes(&self) -> &'static [Option<u32>] {
        MODES
    }

    fn arguments(
        &self,
        slot: usize,
        _: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        _: &DeviceBuffer<u32>,
    ) -> Arguments {
        let empty = kernel_slice::<u8>(0, 0);
        let retained = &self.exposure[1 - slot];
        let candidate = &self.exposure[slot];
        Arguments {
            slices: vec![
                slice(&self.image),
                self.input_validity.as_ref().map_or(empty, slice),
                slice(&retained.image),
                slice(&retained.validity),
                slice(&candidate.image),
                slice(&candidate.validity),
                slice(output),
                self.output_validity
                    .as_ref()
                    .map_or(empty, |ports| slice(&ports[slot])),
                slice(&self.pair_status[slot]),
            ],
            scalars: vec![self.invalid.to_bits()],
        }
    }
}

/// Captured rolling difference for the labeled image or detector declaration.
///
/// The full image remains resident and the host admits one acquisition's
/// metadata. The capture publishes the difference and pair status together.
pub struct CudaChoppedImageDifference {
    replay: ResidentVector<Buffers>,
    plan: ChoppedImageDifferencePlan<f32>,
    detector: bool,
    pairs: ChoppedPairHistory,
    metadata: Option<SampleMetadata>,
}

impl CudaChoppedImageDifference {
    /// Prepare image difference with explicit input and output validity.
    pub fn new(device: usize, plan: &ChoppedImageDifferencePlan<f32>) -> Result<Self, Error> {
        Self::prepare(device, plan, false)
    }

    /// Prepare detector difference, with invalid pixels encoded as NaN.
    pub fn detector(device: usize, plan: &ChoppedDetectorDifferencePlan) -> Result<Self, Error> {
        Self::prepare(device, plan.difference_plan(), true)
    }

    fn prepare(
        device: usize,
        plan: &ChoppedImageDifferencePlan<f32>,
        detector: bool,
    ) -> Result<Self, Error> {
        let n = plan.pixel_count();
        let replay =
            ResidentVector::prepare(device, n, n, "chopped_image_difference_f32", |stream, _| {
                let exposure = || -> Result<Exposure, Error> {
                    Ok(Exposure {
                        image: DeviceBuffer::zeroed(stream, n)?,
                        validity: DeviceBuffer::zeroed(stream, n)?,
                    })
                };
                let (input_validity, output_validity, invalid) = if detector {
                    (None, None, f32::NAN)
                } else {
                    (
                        Some(DeviceBuffer::zeroed(stream, n)?),
                        Some([
                            DeviceBuffer::zeroed(stream, n)?,
                            DeviceBuffer::zeroed(stream, n)?,
                        ]),
                        0.0,
                    )
                };
                Ok(Buffers {
                    image: DeviceBuffer::zeroed(stream, n)?,
                    input_validity,
                    exposure: [exposure()?, exposure()?],
                    output_validity,
                    pair_status: [
                        DeviceBuffer::zeroed(stream, 1)?,
                        DeviceBuffer::zeroed(stream, 1)?,
                    ],
                    invalid,
                })
            })?;
        Ok(Self {
            replay,
            plan: *plan,
            detector,
            pairs: ChoppedPairHistory::default(),
            metadata: None,
        })
    }

    /// Writable primary-context address of the full current FP32 image.
    /// Finish external writes before replay, host upload or destruction. After a
    /// driver error, establish device quiescence before reusing a graph address.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.image.cu_deviceptr()
    }

    /// Writable primary-context address of the complete input validity bytes.
    /// The detector declaration derives validity from the input image.
    pub fn input_validity_device_address(&self) -> Option<u64> {
        self.replay
            .prepared
            .buffers
            .input_validity
            .as_ref()
            .map(DeviceBuffer::cu_deviceptr)
    }

    /// Upload the complete detector image or the image for an already resident validity mask.
    pub fn upload_input(&mut self, image: &[f32]) -> Result<(), Error> {
        self.replay.upload_operand(
            |b| &b.image,
            image,
            SampleError::ImageExtent {
                expected: self.plan.pixel_count(),
                actual: image.len(),
            }
            .into(),
        )
    }

    /// Upload the complete labeled image and per-pixel validity.
    pub fn upload_inputs(&mut self, image: &[f32], validity: &[bool]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        if self.detector {
            return Err(Error::Invalid(
                "detector difference has no input validity port",
            ));
        }
        let expected = self.plan.pixel_count();
        if image.len() != expected {
            return Err(SampleError::ImageExtent {
                expected,
                actual: image.len(),
            }
            .into());
        }
        let error = SampleError::InputValidityExtent {
            expected,
            actual: validity.len(),
        };
        if validity.len() != expected {
            return Err(error.into());
        }
        self.upload_input(image)?;
        self.replay.upload_operand(
            |b| {
                b.input_validity
                    .as_ref()
                    .expect("labeled difference has a validity input")
            },
            cuda_core::bytemuck::cast_slice(validity),
            error.into(),
        )
    }

    /// Admit one exposure and publish its rolling difference or priming result.
    pub fn process(
        &mut self,
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.replay.ensure_healthy()?;
        let sample = sample.ok_or(SampleError::MetadataMissing)?;
        let mut pairs = self.pairs;
        let pair = mode(pairs.admit(&self.plan, sample)?);
        let metadata = if self.detector {
            ChoppedDetectorDifferencePlan::output_metadata(sample)
        } else {
            sample
        };
        let result = self.replay.process_mode(
            pair as usize,
            AlgorithmProcessResult::complete_with_metadata(metadata),
            |_| None,
        )?;
        self.pairs = pairs;
        self.metadata = Some(metadata);
        Ok(result)
    }

    /// Metadata of the most recent complete publication, including priming outputs.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Read-only primary-context address of the last published difference.
    /// Refresh the output addresses after success. Finish reads before replay
    /// or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Address of the last published per-pixel validity bytes for labeled images.
    pub fn output_validity_device_address(&self) -> Result<Option<u64>, Error> {
        let slot = self.replay.published_slot()?;
        Ok(self
            .replay
            .prepared
            .buffers
            .output_validity
            .as_ref()
            .map(|ports| ports[slot].cu_deviceptr()))
    }

    /// Address of the last published one-byte pair status.
    pub fn pair_status_device_address(&self) -> Result<u64, Error> {
        let slot = self.replay.published_slot()?;
        Ok(self.replay.prepared.buffers.pair_status[slot].cu_deviceptr())
    }

    /// Download the last published complete difference image.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.replay.download_output(
            output,
            SampleError::DifferenceExtent {
                expected: self.plan.pixel_count(),
                actual: output.len(),
            }
            .into(),
        )
    }

    /// Download the last labeled-image validity in 0-or-1 bytes.
    pub fn download_validity(&mut self, validity: &mut [u8]) -> Result<(), Error> {
        if self.detector {
            return Err(Error::Invalid(
                "detector difference has no output validity port",
            ));
        }
        self.replay.download_port(
            |b, slot| {
                &b.output_validity
                    .as_ref()
                    .expect("labeled difference has a validity output")[slot]
            },
            validity,
            SampleError::OutputValidityExtent {
                expected: self.plan.pixel_count(),
                actual: validity.len(),
            }
            .into(),
        )
    }

    /// Download the pair-status byte into a one-element destination.
    pub fn download_pair_status(&mut self, pair_status: &mut [u8]) -> Result<(), Error> {
        self.replay.download_port(
            |b, slot| &b.pair_status[slot],
            pair_status,
            SampleError::PairStatusExtent {
                actual: pair_status.len(),
            }
            .into(),
        )
    }

    /// Drop the retained image while keeping the admitted acquisition and duration.
    pub fn recover(&mut self) {
        self.pairs.recover();
    }

    /// Reset the acquisition and retained history for subsequent frames.
    pub fn reset(&mut self) {
        self.pairs = ChoppedPairHistory::default();
    }
}

struct ResidualBuffers {
    image: DeviceBuffer<f32>,
    indices: DeviceBuffer<u32>,
    reference: DeviceBuffer<f32>,
    history: DeviceBuffer<f32>,
    validity: [DeviceBuffer<u8>; 2],
    fraction: [DeviceBuffer<f32>; 2],
    minimum: u32,
}

impl Bindings for ResidualBuffers {
    fn launch_lanes(&self) -> Option<usize> {
        Some(self.history.len())
    }

    fn capture_modes(&self) -> &'static [Option<u32>] {
        MODES
    }
    fn arguments(
        &self,
        slot: usize,
        _: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.image),
                slice(&self.indices),
                slice(&self.reference),
                slice(&self.history),
                slice(output),
                slice(&self.validity[slot]),
                slice(status),
            ],
            scalars: vec![],
        }
    }
    fn companion_arguments(
        &self,
        slot: usize,
        _: Option<&DeviceBuffer<f32>>,
        _: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![slice(&self.fraction[slot]), slice(status)],
            scalars: vec![self.history.len() as u32, self.minimum],
        }
    }
}

/// Private SCC pixel chain with persistent exposure history and transactional
/// publication of residuals, validity and valid fraction.
pub struct CudaSccChoppedResidual {
    selection: PixelSelectionPlan<f32>,
    packed: Option<crate::CudaHostGraph<f32, f32>>,
    replay: ResidentVector<ResidualBuffers>,
    chop: ChoppedImageDifferencePlan<f32>,
    pairs: ChoppedPairHistory,
    metadata: Option<SampleMetadata>,
}

impl CudaSccChoppedResidual {
    pub(crate) fn prepare_group_storage(
        &mut self,
        device: usize,
        stream: &crate::driver::Stream,
        strategy: ExecutionStrategy,
    ) -> Result<(), Error> {
        // A packed step presents the gather's stream to the group. Check the
        // residual's own context before combining kernels from both owners.
        if self.replay.prepared.stream.context().cu_ctx() != stream.context().cu_ctx() {
            return Err(Error::Invalid("SCC residual and group contexts differ"));
        }
        if strategy == ExecutionStrategy::Materialized && !self.identity_selection() {
            let mut builder = crate::CudaGraphBuilder::new(device)?;
            let input = builder.input_f32(self.selection.image_extent())?;
            let output = builder.pixel_selection_f32(&input, &self.selection)?;
            self.packed = Some(builder.build_host(input, output)?);
        }
        Ok(())
    }

    // A contiguous prefix can omit the kernel index table without being
    // the complete image. Only a full physical identity needs no gather.
    fn identity_selection(&self) -> bool {
        self.selection.len() == self.selection.image_extent()
            && self.replay.prepared.buffers.indices.len() == 0
    }

    pub(crate) fn group_storage(&self) -> IntermediateStorage {
        if self.packed.is_some() || self.identity_selection() {
            IntermediateStorage::Materialized
        } else {
            IntermediateStorage::Direct
        }
    }

    pub(crate) fn accept_detector_slot(&mut self, slot: usize, sample: Option<SampleMetadata>) {
        self.replay.accept_group_slot(slot);
        self.metadata = sample;
    }

    pub(crate) fn admit(&mut self, sample: Option<SampleMetadata>) -> Result<usize, Error> {
        let sample = sample.ok_or(SampleError::MetadataMissing)?;
        Ok(mode(self.pairs.admit(&self.chop, sample)?) as usize)
    }

    pub(crate) fn group_step(
        &self,
        phase: crate::group::Phase,
        mode: u32,
    ) -> Result<crate::group::Step<'_>, Error> {
        self.replay.ensure_healthy()?;
        let p = &*self.replay.prepared;
        let Some(super::Companion::After(fraction)) = &p.companion else {
            return Err(Error::Invalid("missing chopped fraction pass"));
        };
        let slot = phase.slot;
        let output = &p.outputs[slot];
        let b = &p.buffers;
        let mut args = b.arguments(slot, None, output, &p.status);
        b.bind_mode(mode, &mut args);
        let mut step = if let Some(selection) = &self.packed {
            // Reuse the ordinary gather in the same captured step. Its output
            // is private and already ordered, so the residual uses identity
            // indexing. The original standalone replay remains untouched.
            let mut step = selection.selection_step()?;
            args.slices[0] = core::mem::replace(&mut step.outputs[0], slice(output));
            args.slices[1] = kernel_slice::<u32>(0, 0);
            step
        } else {
            crate::group::Step::new(&p.stream, slice(&b.image), slice(output))
        };
        step.status = Some(slice(&p.status));
        step.kernels.push((&p.function, p.grid, args));
        step.kernels.push((
            fraction,
            super::Grid::standard(1),
            b.companion_arguments(slot, None, output, &p.status),
        ));
        Ok(step)
    }

    /// Prepare one gather and residual kernel followed by a fraction check.
    pub fn new(device: usize, plan: &SccChoppedResidualPlan) -> Result<Self, Error> {
        use crate::driver::parameter_buffer;
        let selection = plan.selection();
        let n = selection.len();
        let extent = selection.image_extent();
        crate::graph::byte_extent::<f32>(extent)?;
        let indices: Vec<u32> = if selection.selected_indices().iter().copied().eq(0..n) {
            vec![]
        } else {
            selection
                .selected_indices()
                .iter()
                .map(|&i| i as u32)
                .collect()
        };
        let replay = ResidentVector::prepare_with_companion(
            device,
            extent,
            n,
            "chopped_residual_f32",
            Some(super::Companion::After("chopped_fraction_f32")),
            |stream, _| {
                Ok(ResidualBuffers {
                    image: DeviceBuffer::zeroed(stream, extent)?,
                    indices: parameter_buffer(stream, &indices)?,
                    reference: parameter_buffer(stream, plan.residual().reference_image())?,
                    history: DeviceBuffer::zeroed(stream, n)?,
                    validity: [
                        DeviceBuffer::zeroed(stream, n)?,
                        DeviceBuffer::zeroed(stream, n)?,
                    ],
                    fraction: [
                        DeviceBuffer::zeroed(stream, 1)?,
                        DeviceBuffer::zeroed(stream, 1)?,
                    ],
                    minimum: plan.residual().minimum_valid_count() as u32,
                })
            },
        )?;
        Ok(Self {
            replay,
            selection: selection.clone(),
            packed: None,
            chop: *plan.chop(),
            pairs: ChoppedPairHistory::default(),
            metadata: None,
        })
    }

    /// Writable detector address. Finish external writes before replay or destruction.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.image.cu_deviceptr()
    }

    /// Upload an image in the selection plan's layout.
    pub fn upload_input(&mut self, image: &[f32]) -> Result<(), Error> {
        let extent = self.replay.prepared.buffers.image.len();
        self.replay.upload_operand(
            |b| &b.image,
            &image[..image.len().min(extent)],
            SccPixelResidualError::DimensionMismatch.into(),
        )
    }

    /// Reject metadata before launching. Admitted history advances even
    /// when the residual stage rejects, independently of the published slot.
    pub fn process(
        &mut self,
        sample: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        self.replay.ensure_healthy()?;
        let sample = sample.ok_or(SampleError::MetadataMissing)?;
        let pair = self.admit(Some(sample))?;
        let result = self.replay.process_mode(
            pair,
            AlgorithmProcessResult::complete_with_metadata(sample),
            |rank| match rank {
                0 => Some(SccPixelResidualError::IncompletePair.into()),
                1 => Some(SccPixelResidualError::InsufficientValidPixels.into()),
                _ => None,
            },
        )?;
        self.metadata = Some(sample);
        Ok(result)
    }

    /// Forget the retained pixels, preserving acquisition ordering.
    pub fn recover(&mut self) {
        self.pairs.recover();
    }

    /// Require priming on the next admissible frame.
    pub fn reset(&mut self) {
        self.pairs = ChoppedPairHistory::default();
    }

    /// Metadata of the last published products when supplied by the producer.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Address of the published selected residuals in the prepared primary context.
    /// Fetch after each success and finish external reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Address of published selected validity bytes (0 or 1) in the prepared context.
    /// Fetch after each success and finish external reads before replay or destruction.
    pub fn validity_device_address(&self) -> Result<u64, Error> {
        let slot = self.replay.published_slot()?;
        Ok(self.replay.prepared.buffers.validity[slot].cu_deviceptr())
    }

    /// Address of the published one-element FP32 valid fraction in the prepared context.
    /// Fetch after each success and finish external reads before replay or destruction.
    pub fn fraction_device_address(&self) -> Result<u64, Error> {
        let slot = self.replay.published_slot()?;
        Ok(self.replay.prepared.buffers.fraction[slot].cu_deviceptr())
    }

    /// Download the last published selected residuals.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(output, SccPixelResidualError::DimensionMismatch.into())
    }

    /// Download the last published selected validity as 0 or 1 bytes.
    pub fn download_validity(&mut self, validity: &mut [u8]) -> Result<(), Error> {
        self.replay.download_port(
            |b, slot| &b.validity[slot],
            validity,
            SccPixelResidualError::DimensionMismatch.into(),
        )
    }

    /// Download the last published valid fraction into a one-element slice.
    pub fn download_fraction(&mut self, fraction: &mut [f32]) -> Result<(), Error> {
        self.replay.download_port(
            |b, slot| &b.fraction[slot],
            fraction,
            SccPixelResidualError::DimensionMismatch.into(),
        )
    }
}

impl CudaChoppedImageDifference {
    /// Use the normal exposure-pair admission with device-resident image and validity.
    pub(crate) fn process_device(
        &mut self,
        io: &crate::DeviceFrame<'_>,
        sample: Option<SampleMetadata>,
    ) -> Result<(), Error> {
        let p = &self.replay.prepared;
        let n = p.buffers.image.len();
        io.check(&p.stream, &[4 * n, n], &[4 * n, n, 1])?;
        let validity = p
            .buffers
            .input_validity
            .as_ref()
            .ok_or(Error::Invalid("expected labeled chop"))?;
        io.load(0, &p.buffers.image)?;
        io.load(1, validity)?;
        io.wait()?;
        self.process(sample)?;
        io.publish(0, self.output_device_address()?)?;
        io.publish(
            1,
            self.output_validity_device_address()?
                .ok_or(Error::Invalid("missing validity"))?,
        )?;
        io.publish(2, self.pair_status_device_address()?)
    }
}
