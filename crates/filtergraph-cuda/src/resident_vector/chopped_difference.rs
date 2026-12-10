//! Rolling fringed-minus-unfringed differencing on complete resident exposures.
use super::{Arguments, Bindings, ResidentVector, kernel_slice, slice};
use crate::{Error, driver::DeviceBuffer};
use filtergraph_algorithms::{
    AlgorithmProcessResult, ChoppedDetectorDifferencePlan,
    ChoppedImageDifferenceError as SampleError, ChoppedImageDifferencePlan, ChoppedImageKind,
    SampleAcquisitionIdentity, SampleMetadata,
};

#[repr(u32)]
enum Pair {
    Priming = 0,
    CurrentFringed = 1,
    CurrentUnfringed = 2,
}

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
        &[
            Some(Pair::Priming as u32),
            Some(Pair::CurrentFringed as u32),
            Some(Pair::CurrentUnfringed as u32),
        ]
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
    previous: Option<(SampleAcquisitionIdentity, u64)>,
    retained_kind: Option<ChoppedImageKind>,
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
            previous: None,
            retained_kind: None,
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
        let (kind, adjacent, clear_history) = self.plan.admit_sample(sample, self.previous)?;
        let pair = if adjacent && self.retained_kind.is_some_and(|old| old != kind) {
            if kind == ChoppedImageKind::Fringed {
                Pair::CurrentFringed
            } else {
                Pair::CurrentUnfringed
            }
        } else {
            Pair::Priming
        };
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
        self.retained_kind = (!clear_history).then_some(kind);
        self.previous = sample
            .acquisition_identity()
            .zip(sample.exposure_duration_nanoseconds());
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
        self.retained_kind = None;
    }

    /// Reset the acquisition and retained history for subsequent frames.
    pub fn reset(&mut self) {
        self.recover();
        self.previous = None;
    }
}
