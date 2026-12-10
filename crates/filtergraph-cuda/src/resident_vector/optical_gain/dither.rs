use filtergraph_algorithms::{
    AlgorithmProcessResult, OpticalGainDitherError, OpticalGainDitherPlan,
};

use super::mode_quadratures;
use crate::{
    Error,
    driver::{DeviceBuffer, kernel_slice, parameter_buffer},
    graph::byte_extent,
    resident_vector::{Arguments, Bindings, ResidentVector, slice},
};

struct DitherBuffers {
    modes: DeviceBuffer<[u64; 2]>,
    amplitudes: DeviceBuffer<f32>,
    cosines: DeviceBuffer<f32>,
    frames_per_estimate: DeviceBuffer<u64>,
    initial: DeviceBuffer<f32>,
    window_frame: [DeviceBuffer<u64>; 2],
    phase_indices: [DeviceBuffer<u64>; 2],
    completes_window: [DeviceBuffer<u8>; 2],
}

impl Bindings for DitherBuffers {
    const CHECK_STATUS: bool = false;

    fn staging_bytes(&self) -> usize {
        self.modes.len() * size_of::<u64>()
    }

    fn initial_current(&self) -> Option<&DeviceBuffer<f32>> {
        Some(&self.initial)
    }

    fn arguments(
        &self,
        slot: usize,
        previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        _status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let previous_frame = if previous.is_some_and(|value| value.len() != 0) {
            slice(&self.window_frame[1 - slot])
        } else {
            kernel_slice::<u64>(0, 0)
        };
        Arguments {
            slices: vec![
                slice(&self.modes),
                slice(&self.amplitudes),
                slice(&self.cosines),
                slice(&self.frames_per_estimate),
                previous_frame,
                slice(output),
                slice(&self.window_frame[slot]),
                slice(&self.phase_indices[slot]),
                slice(&self.completes_window[slot]),
            ],
            scalars: vec![],
        }
    }
}

/// Resident Float32 modal optical-gain dither source with synchronized window state.
///
/// The command, zero-based window frame, phase indices and Boolean completion
/// flag are published together. The graph requires no frame input transfers.
/// After a driver failure, establish device quiescence before reusing its addresses.
pub struct CudaOpticalGainDither {
    replay: ResidentVector<DitherBuffers>,
}

impl CudaOpticalGainDither {
    /// Prepare the validated modal schedule and its phase-zero construction state.
    pub fn new(device: usize, plan: &OpticalGainDitherPlan<f32>) -> Result<Self, Error> {
        let schedule = plan.shared_schedule();
        let extent = schedule.len();
        byte_extent::<[u64; 2]>(extent)?;
        let (modes, cosines) = mode_quadratures(&schedule);
        byte_extent::<f32>(cosines.len())?;
        let amplitudes: Vec<_> = schedule
            .modes()
            .iter()
            .map(|mode| mode.amplitude())
            .collect();
        let replay = ResidentVector::prepare(
            device,
            extent,
            extent,
            "optical_gain_dither_f32",
            |stream, _| {
                Ok(DitherBuffers {
                    modes: parameter_buffer(stream, &modes)?,
                    amplitudes: parameter_buffer(stream, &amplitudes)?,
                    cosines: parameter_buffer(stream, &cosines)?,
                    frames_per_estimate: parameter_buffer(
                        stream,
                        &[schedule.frames_per_estimate() as u64],
                    )?,
                    initial: DeviceBuffer::zeroed(stream, 0)?,
                    window_frame: [
                        DeviceBuffer::zeroed(stream, 1)?,
                        DeviceBuffer::zeroed(stream, 1)?,
                    ],
                    phase_indices: [
                        DeviceBuffer::zeroed(stream, extent)?,
                        DeviceBuffer::zeroed(stream, extent)?,
                    ],
                    completes_window: [
                        DeviceBuffer::zeroed(stream, 1)?,
                        DeviceBuffer::zeroed(stream, 1)?,
                    ],
                })
            },
        )?;
        Ok(Self { replay })
    }

    /// Emit one complete dither command and advance the phase for the next replay.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.replay.process(|_| None)
    }

    /// Restart from zero phase on the next replay, preserving the last publication.
    pub fn reset(&mut self) {
        self.replay.reset_current();
    }

    /// Read-only command, window frame, phase indices and completion device addresses.
    /// Finish external reads in the primary context before replay or destruction.
    pub fn output_device_addresses(&self) -> Result<[u64; 4], Error> {
        let slot = self.replay.published_slot()?;
        let buffers = &self.replay.prepared.buffers;
        Ok([
            self.replay.output_device_address()?,
            buffers.window_frame[slot].cu_deviceptr(),
            buffers.phase_indices[slot].cu_deviceptr(),
            buffers.completes_window[slot].cu_deviceptr(),
        ])
    }

    /// Download the last published Float32 command.
    pub fn download_command(&mut self, values: &mut [f32]) -> Result<(), Error> {
        let error = OpticalGainDitherError::OutputExtent {
            expected: self.replay.extent(),
            actual: values.len(),
        };
        self.replay.download_output(values, error.into())
    }

    /// Download the phase indices and return the common window frame and completion.
    pub fn download_window_state(
        &mut self,
        phase_indices: &mut [u64],
    ) -> Result<(u64, bool), Error> {
        let error = OpticalGainDitherError::OutputExtent {
            expected: self.replay.extent(),
            actual: phase_indices.len(),
        };
        self.replay.download_port(
            |buffers, slot| &buffers.phase_indices[slot],
            phase_indices,
            error.into(),
        )?;
        let mut frame = [0u64];
        let mut complete = [0u8];
        self.replay.download_port(
            |buffers, slot| &buffers.window_frame[slot],
            &mut frame,
            Error::Invalid("prepared dither window frame must hold one value"),
        )?;
        self.replay.download_port(
            |buffers, slot| &buffers.completes_window[slot],
            &mut complete,
            Error::Invalid("prepared dither window completion must hold one Boolean"),
        )?;
        Ok((frame[0], complete[0] != 0))
    }
}
