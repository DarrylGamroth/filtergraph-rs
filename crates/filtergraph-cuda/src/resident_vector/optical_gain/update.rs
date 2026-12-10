use cuda_core::bytemuck::cast_slice;
use filtergraph_algorithms::{
    AlgorithmProcessResult, OpticalGainAssignment, OpticalGainUpdateError, OpticalGainUpdatePlan,
    SampleMetadata,
};

use crate::{
    Error,
    driver::{DeviceBuffer, parameter_buffer},
    graph::byte_extent,
    resident_vector::{Arguments, Bindings, Companion, ResidentVector, THREADS, slice},
};

struct UpdateBuffers {
    estimate: [DeviceBuffer<f32>; 4],
    valid: DeviceBuffer<u8>,
    complete: DeviceBuffer<u8>,
    criteria: DeviceBuffer<[f32; 5]>,
    dither_modes: DeviceBuffer<u32>,
    fractions: DeviceBuffer<f32>,
    initial: DeviceBuffer<f32>,
    accepted: [DeviceBuffer<u8>; 2],
    updated: [DeviceBuffer<u8>; 2],
}

impl Bindings for UpdateBuffers {
    fn launch_lanes(&self) -> Option<usize> {
        Some(self.initial.len())
    }

    fn companion_blocks(&self) -> u32 {
        (self.valid.len() as u32).div_ceil(THREADS)
    }

    fn initial_current(&self) -> Option<&DeviceBuffer<f32>> {
        Some(&self.initial)
    }

    fn companion_arguments(
        &self,
        slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        _output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let mut slices: Vec<_> = self.estimate.iter().map(slice).collect();
        slices.extend([
            slice(&self.valid),
            slice(&self.complete),
            slice(&self.criteria),
            slice(&self.accepted[slot]),
            slice(status),
        ]);
        Arguments {
            slices,
            scalars: vec![],
        }
    }

    fn arguments(
        &self,
        slot: usize,
        previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.accepted[slot]),
                slice(&self.estimate[2]),
                slice(&self.dither_modes),
                slice(&self.fractions),
                slice(previous.expect("prepared optical-gain history")),
                slice(output),
                slice(&self.updated[slot]),
                slice(status),
            ],
            scalars: vec![],
        }
    }
}

/// Resident acceptance and filtering of Float32 optical-gain estimates.
///
/// Complete estimates are admitted against the prepared per-dither thresholds.
/// Incomplete estimates publish the current gain and clear both masks.
/// After a driver failure, establish device quiescence before reusing an address.
pub struct CudaOpticalGainUpdate {
    replay: ResidentVector<UpdateBuffers>,
}

impl CudaOpticalGainUpdate {
    /// Prepare the estimator criteria, reconstructed-mode assignments and initial gains.
    pub fn new(
        device: usize,
        plan: &OpticalGainUpdatePlan<f32>,
        initial_optical_gains: &[f32],
    ) -> Result<Self, Error> {
        let dither_count = plan.dither_mode_count();
        let reconstructed_count = plan.reconstructed_mode_count();
        byte_extent::<[f32; 5]>(dither_count)?;
        byte_extent::<f32>(reconstructed_count)?;
        plan.workspace(initial_optical_gains)?;

        let criteria: Vec<_> = plan
            .criteria()
            .iter()
            .map(|criterion| {
                [
                    criterion.minimum_command_amplitude(),
                    criterion.minimum_response_amplitude(),
                    criterion.minimum_optical_gain(),
                    criterion.maximum_optical_gain(),
                    criterion.maximum_absolute_phase_lag(),
                ]
            })
            .collect();
        let (dither_modes, fractions): (Vec<_>, Vec<_>) = plan
            .assignments()
            .iter()
            .map(|assignment| match *assignment {
                OpticalGainAssignment::DitherMode {
                    dither_mode,
                    update_fraction,
                } => (dither_mode as u32, update_fraction),
                OpticalGainAssignment::Hold => (u32::MAX, 0.0),
            })
            .unzip();
        let replay = ResidentVector::prepare_with_companion(
            device,
            dither_count,
            reconstructed_count,
            "update_optical_gain_f32",
            Some(Companion::Before("accept_optical_gain_f32")),
            |stream, _| {
                Ok(UpdateBuffers {
                    estimate: [
                        DeviceBuffer::zeroed(stream, dither_count)?,
                        DeviceBuffer::zeroed(stream, dither_count)?,
                        DeviceBuffer::zeroed(stream, dither_count)?,
                        DeviceBuffer::zeroed(stream, dither_count)?,
                    ],
                    valid: DeviceBuffer::zeroed(stream, dither_count)?,
                    complete: DeviceBuffer::zeroed(stream, 1)?,
                    criteria: parameter_buffer(stream, &criteria)?,
                    dither_modes: parameter_buffer(stream, &dither_modes)?,
                    fractions: parameter_buffer(stream, &fractions)?,
                    initial: parameter_buffer(stream, initial_optical_gains)?,
                    accepted: [
                        DeviceBuffer::zeroed(stream, dither_count)?,
                        DeviceBuffer::zeroed(stream, dither_count)?,
                    ],
                    updated: [
                        DeviceBuffer::zeroed(stream, reconstructed_count)?,
                        DeviceBuffer::zeroed(stream, reconstructed_count)?,
                    ],
                })
            },
        )?;
        Ok(Self { replay })
    }

    /// Writable addresses in command-amplitude, response-amplitude, gain,
    /// phase-lag, validity and estimate-complete port order.
    /// Finish writes in the device's primary context before replay or destruction.
    pub fn input_device_addresses(&self) -> [u64; 6] {
        let buffers = &self.replay.prepared.buffers;
        [
            buffers.estimate[0].cu_deviceptr(),
            buffers.estimate[1].cu_deviceptr(),
            buffers.estimate[2].cu_deviceptr(),
            buffers.estimate[3].cu_deviceptr(),
            buffers.valid.cu_deviceptr(),
            buffers.complete.cu_deviceptr(),
        ]
    }

    /// Supply a complete estimate packet with four Float32 vectors in declared port order.
    pub fn upload_estimate(
        &mut self,
        estimate: [&[f32]; 4],
        valid: &[bool],
        complete: bool,
    ) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let dither_modes = self.replay.prepared.buffers.valid.len();
        if valid.len() != dither_modes || estimate.iter().any(|values| values.len() != dither_modes)
        {
            return Err(OpticalGainUpdateError::InputExtent.into());
        }
        for (index, values) in estimate.into_iter().enumerate() {
            self.replay.upload_operand(
                |buffers| &buffers.estimate[index],
                values,
                OpticalGainUpdateError::InputExtent.into(),
            )?;
        }
        self.replay.upload_operand(
            |buffers| &buffers.valid,
            cast_slice(valid),
            OpticalGainUpdateError::InputExtent.into(),
        )?;
        self.replay.upload_operand(
            |buffers| &buffers.complete,
            &[u8::from(complete)],
            OpticalGainUpdateError::InputExtent.into(),
        )
    }

    /// Publish the gains and both masks, retaining the estimate metadata.
    pub fn process(
        &mut self,
        estimate_metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        let modes = self.replay.prepared.buffers.valid.len();
        let extent = self.replay.extent();
        let updated = self.replay.process(|rank| {
            let rank = rank as usize;
            let error = if rank < modes {
                OpticalGainUpdateError::NonFiniteInput { dither_mode: rank }
            } else if rank - modes < extent {
                OpticalGainUpdateError::NonFiniteOutput {
                    reconstructed_mode: rank - modes,
                }
            } else {
                return None;
            };
            Some(error.into())
        })?;
        Ok(estimate_metadata.map_or(updated, AlgorithmProcessResult::complete_with_metadata))
    }

    /// Restore the initial gains for the next replay, preserving the last publication.
    pub fn reset(&mut self) {
        self.replay.reset_current();
    }

    /// Read-only addresses in optical-gain, accepted-dither and updated-mode order.
    /// Finish reads in the primary context before replay or destruction.
    pub fn output_device_addresses(&self) -> Result<[u64; 3], Error> {
        let slot = self.replay.published_slot()?;
        let buffers = &self.replay.prepared.buffers;
        Ok([
            self.replay.output_device_address()?,
            buffers.accepted[slot].cu_deviceptr(),
            buffers.updated[slot].cu_deviceptr(),
        ])
    }

    /// Download the last published Float32 physical gains.
    pub fn download_optical_gains(&mut self, values: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(values, OpticalGainUpdateError::OutputExtent.into())
    }

    /// Download both Boolean masks as bytes.
    pub fn download_masks(&mut self, accepted: &mut [u8], updated: &mut [u8]) -> Result<(), Error> {
        let buffers = &self.replay.prepared.buffers;
        if accepted.len() != buffers.valid.len() || updated.len() != buffers.initial.len() {
            return Err(OpticalGainUpdateError::OutputExtent.into());
        }
        self.replay.download_port(
            |buffers, slot| &buffers.accepted[slot],
            accepted,
            OpticalGainUpdateError::OutputExtent.into(),
        )?;
        self.replay.download_port(
            |buffers, slot| &buffers.updated[slot],
            updated,
            OpticalGainUpdateError::OutputExtent.into(),
        )
    }
}
