use filtergraph_algorithms::{
    AlgorithmProcessResult, OpticalGainEstimateField, OpticalGainEstimatorError,
    OpticalGainEstimatorInputKind, OpticalGainEstimatorPlan, SampleMetadata,
};

use super::mode_quadratures;
use crate::{
    Error,
    driver::{DeviceBuffer, parameter_buffer, write_parameter},
    graph::byte_extent,
    resident_vector::{
        Arguments, Bindings, Companion, PublishedParameter, ResidentVector, THREADS, slice,
    },
};

const WINDOW_INTERRUPTED: u32 = 1 << 31;
const WINDOW_RESTARTED: u32 = u32::MAX - 1;

struct EstimatorBuffers {
    signals: [DeviceBuffer<f32>; 2],
    window_frame: DeviceBuffer<u64>,
    phases: DeviceBuffer<u64>,
    completes_window: DeviceBuffer<u8>,
    expected_frame: DeviceBuffer<u64>,
    interrupted: DeviceBuffer<u32>,
    mode_periods: DeviceBuffer<[u64; 2]>,
    cosines: DeviceBuffer<f32>,
    sines: DeviceBuffer<f32>,
    window: DeviceBuffer<u64>,
    calibration: DeviceBuffer<f32>,
    committed: DeviceBuffer<[f32; 4]>,
    staged: DeviceBuffer<[f32; 4]>,
    initial: DeviceBuffer<f32>,
    estimates: [[DeviceBuffer<f32>; 3]; 2],
    validity: [DeviceBuffer<u8>; 2],
    estimate_complete: DeviceBuffer<u8>,
    scale: f32,
}

impl Bindings for EstimatorBuffers {
    fn successful_status(&self, status: u32) -> bool {
        status == u32::MAX || status == WINDOW_RESTARTED
    }

    fn staging_bytes(&self) -> usize {
        self.phases.len() * size_of::<u64>()
    }

    fn initial_current(&self) -> Option<&DeviceBuffer<f32>> {
        Some(&self.initial)
    }

    fn companion_blocks(&self) -> u32 {
        (self.phases.len() as u32).div_ceil(THREADS)
    }

    fn companion_arguments(
        &self,
        _slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        _output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(status),
                slice(&self.window_frame),
                slice(&self.completes_window),
                slice(&self.staged),
                slice(&self.committed),
                slice(&self.expected_frame),
                slice(&self.interrupted),
                slice(&self.estimate_complete),
            ],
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
        let first = previous.is_some_and(|value| value.len() == 0);
        let estimates = &self.estimates[slot];
        Arguments {
            slices: vec![
                slice(&self.signals[0]),
                slice(&self.signals[1]),
                slice(&self.window_frame),
                slice(&self.phases),
                slice(&self.completes_window),
                slice(&self.expected_frame),
                slice(&self.interrupted),
                slice(&self.mode_periods),
                slice(&self.cosines),
                slice(&self.sines),
                slice(&self.window),
                slice(&self.calibration),
                slice(&self.committed),
                slice(&self.staged),
                slice(output),
                slice(&estimates[0]),
                slice(&estimates[1]),
                slice(&estimates[2]),
                slice(&self.validity[slot]),
                slice(status),
            ],
            scalars: vec![u32::from(first), self.scale.to_bits()],
        }
    }
}

/// Resident synchronous Float32 optical-gain estimation from command and response.
///
/// Successful partial frames advance demodulation and publish a false completion
/// flag. Scientific estimates are published at window completion. Supply the
/// window frame, phase indices and completion flag associated with the input
/// samples. After a driver failure, establish quiescence before reusing addresses.
pub struct CudaOpticalGainEstimator {
    replay: ResidentVector<EstimatorBuffers>,
    plan: PublishedParameter<OpticalGainEstimatorPlan<f32>>,
    frames_per_estimate: usize,
    frame: usize,
    window_interrupted: bool,
}

impl CudaOpticalGainEstimator {
    /// Prepare the synchronized modal schedule and calibrated reference responses.
    pub fn new(device: usize, plan: &OpticalGainEstimatorPlan<f32>) -> Result<Self, Error> {
        let schedule = plan.shared_schedule();
        let extent = schedule.len();
        let frames_per_estimate = schedule.frames_per_estimate();
        // The 16-byte descriptor bounds the mode count below 2^28. The
        // largest error rank, 6 * extent + 3, fits below WINDOW_INTERRUPTED.
        byte_extent::<[u64; 2]>(extent)?;
        let (modes, cosines) = mode_quadratures(&schedule);
        byte_extent::<f32>(cosines.len())?;
        let mut sines = Vec::with_capacity(cosines.len());
        for index in 0..extent {
            sines.extend_from_slice(schedule.sines(index).expect("prepared sine table"));
        }
        let replay = ResidentVector::prepare_with_companion(
            device,
            extent,
            extent,
            "optical_gain_estimate_f32",
            Some(Companion::After("commit_optical_gain_estimate_f32")),
            |stream, _| {
                let estimates = || -> Result<_, Error> {
                    Ok([
                        DeviceBuffer::zeroed(stream, extent)?,
                        DeviceBuffer::zeroed(stream, extent)?,
                        DeviceBuffer::zeroed(stream, extent)?,
                    ])
                };
                Ok(EstimatorBuffers {
                    signals: [
                        DeviceBuffer::zeroed(stream, extent)?,
                        DeviceBuffer::zeroed(stream, extent)?,
                    ],
                    window_frame: DeviceBuffer::zeroed(stream, 1)?,
                    phases: DeviceBuffer::zeroed(stream, extent)?,
                    completes_window: DeviceBuffer::zeroed(stream, 1)?,
                    expected_frame: DeviceBuffer::zeroed(stream, 1)?,
                    interrupted: DeviceBuffer::zeroed(stream, 1)?,
                    mode_periods: parameter_buffer(stream, &modes)?,
                    cosines: parameter_buffer(stream, &cosines)?,
                    sines: parameter_buffer(stream, &sines)?,
                    window: parameter_buffer(stream, &[frames_per_estimate as u64])?,
                    calibration: parameter_buffer(stream, plan.calibration_responses())?,
                    committed: DeviceBuffer::zeroed(stream, extent)?,
                    staged: DeviceBuffer::zeroed(stream, extent)?,
                    initial: DeviceBuffer::zeroed(stream, 0)?,
                    estimates: [estimates()?, estimates()?],
                    validity: [
                        DeviceBuffer::zeroed(stream, extent)?,
                        DeviceBuffer::zeroed(stream, extent)?,
                    ],
                    estimate_complete: DeviceBuffer::zeroed(stream, 1)?,
                    scale: plan.two_over_window(),
                })
            },
        )?;
        Ok(Self {
            replay,
            plan: PublishedParameter::new(plan.clone()),
            frames_per_estimate,
            frame: 0,
            window_interrupted: false,
        })
    }

    /// Writable addresses in realized-command, reconstructed-response, window-frame,
    /// phase-index and window-completion order.
    /// Finish writes in the device's primary context before replay or destruction.
    pub fn input_device_addresses(&self) -> [u64; 5] {
        let b = &self.replay.prepared.buffers;
        [
            b.signals[0].cu_deviceptr(),
            b.signals[1].cu_deviceptr(),
            b.window_frame.cu_deviceptr(),
            b.phases.cu_deviceptr(),
            b.completes_window.cu_deviceptr(),
        ]
    }

    /// Upload one sample and its dither-window state.
    pub fn upload_sample(
        &mut self,
        realized_command: &[f32],
        reconstructed_response: &[f32],
        window_frame: u64,
        phase_indices: &[u64],
        completes_window: bool,
    ) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let expected = self.replay.extent();
        let signals = [realized_command, reconstructed_response];
        let names = [
            OpticalGainEstimatorInputKind::RealizedCommand,
            OpticalGainEstimatorInputKind::ReconstructedResponse,
        ];
        for (input, signal) in names.into_iter().zip(signals) {
            if signal.len() != expected {
                return Err(OpticalGainEstimatorError::InputExtent {
                    input,
                    expected,
                    actual: signal.len(),
                }
                .into());
            }
        }
        let extent_error = OpticalGainEstimatorError::PhaseIndexExtent {
            expected,
            actual: phase_indices.len(),
        };
        if phase_indices.len() != expected {
            return Err(extent_error.into());
        }
        for (index, signal) in signals.into_iter().enumerate() {
            self.replay.upload_operand(
                |b| &b.signals[index],
                signal,
                OpticalGainEstimatorError::WorkspaceExtent.into(),
            )?;
        }
        self.replay.upload_operand(
            |b| &b.window_frame,
            &[window_frame],
            OpticalGainEstimatorError::WorkspaceExtent.into(),
        )?;
        self.replay
            .upload_operand(|b| &b.phases, phase_indices, extent_error.into())?;
        self.replay.upload_operand(
            |b| &b.completes_window,
            &[u8::from(completes_window)],
            OpticalGainEstimatorError::WorkspaceExtent.into(),
        )
    }

    /// Adopt revised per-mode calibration while retaining the accepted quadrature history.
    pub fn replace_calibration_responses(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let plan = OpticalGainEstimatorPlan::new(self.plan.adopted().shared_schedule(), values)?;
        let transfer = write_parameter(
            &self.replay.prepared.buffers.calibration,
            plan.calibration_responses(),
        );
        self.replay.faulted = matches!(transfer, Err(Error::Driver(_)));
        transfer?;
        self.plan.adopt(plan);
        Ok(())
    }

    /// Return the currently expected zero-based frame.
    pub fn window_frame(&self) -> usize {
        if self.window_interrupted {
            0
        } else {
            self.frame
        }
    }

    /// Process one frame using metadata from the reconstructed response port.
    pub fn process(
        &mut self,
        response_metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        use OpticalGainEstimatorError as E;
        let frame = self.frame;
        let expected = self.window_frame();
        let finishes = frame + 1 == self.frames_per_estimate;
        let n = self.replay.extent();
        let response = response_metadata.map_or(
            AlgorithmProcessResult::complete(),
            AlgorithmProcessResult::complete_with_metadata,
        );
        let mut restarted = false;
        let mut interrupted = self.window_interrupted;
        let result = self.replay.process_frame_with(
            0,
            |status| {
                restarted = status == u64::from(WINDOW_RESTARTED);
                if finishes && !restarted {
                    response
                } else {
                    AlgorithmProcessResult::deferred()
                }
            },
            |status| {
                let status = status as u32;
                interrupted = status & WINDOW_INTERRUPTED != 0;
                let rank = (status & !WINDOW_INTERRUPTED) as usize;
                let error = if rank == 0 {
                    E::WindowFrameOutOfRange
                } else if rank == 1 {
                    E::WindowFrameMismatch {
                        expected,
                        actual: 0,
                    }
                } else if rank < 2 + 2 * n {
                    let wrong_phase = rank - 2;
                    let admitted_frame = if wrong_phase < n { frame } else { 0 };
                    E::PhaseIndexMismatch {
                        mode: wrong_phase % n,
                        expected: admitted_frame as u64,
                        actual: 0,
                    }
                } else if rank < 4 + 2 * n {
                    let expected = rank == 3 + 2 * n;
                    E::WindowCompletionMismatch {
                        expected,
                        actual: !expected,
                    }
                } else if rank < 4 + 4 * n {
                    let input = if rank.is_multiple_of(2) {
                        OpticalGainEstimatorInputKind::RealizedCommand
                    } else {
                        OpticalGainEstimatorInputKind::ReconstructedResponse
                    };
                    E::NonFiniteInput {
                        input,
                        mode: (rank - (4 + 2 * n)) / 2,
                    }
                } else if rank < 4 + 5 * n {
                    E::NonFiniteAccumulation {
                        mode: rank - 4 * n - 4,
                    }
                } else if rank < 4 + 6 * n {
                    E::NonFiniteEstimate {
                        mode: rank - 5 * n - 4,
                    }
                } else {
                    return None;
                };
                Some(error.into())
            },
        );
        self.window_interrupted = interrupted;

        match result {
            Err(Error::OpticalGainEstimator(E::WindowFrameMismatch { expected, .. })) => {
                let address = self.replay.prepared.buffers.window_frame.cu_deviceptr();
                let mut value = [0u64];
                self.replay
                    .download(address, 1, &mut value, E::WorkspaceExtent.into())?;
                let actual = usize::try_from(value[0]).map_err(|_| E::WindowFrameOutOfRange)?;
                return Err(E::WindowFrameMismatch { expected, actual }.into());
            }
            Err(Error::OpticalGainEstimator(E::PhaseIndexMismatch { mode, expected, .. })) => {
                let schedule = self.plan.adopted().shared_schedule();
                let expected = expected % schedule.modes()[mode].frames_per_period() as u64;
                let address = self.replay.prepared.buffers.phases.cu_deviceptr()
                    + (mode * size_of::<u64>()) as u64;
                let mut value = [0u64];
                self.replay
                    .download(address, 1, &mut value, E::WorkspaceExtent.into())?;
                return Err(E::PhaseIndexMismatch {
                    mode,
                    expected,
                    actual: value[0],
                }
                .into());
            }
            Err(error) => return Err(error),
            Ok(_) => {}
        }
        self.window_interrupted = false;
        if restarted {
            self.frame = 1;
        } else if finishes {
            self.frame = 0;
            self.plan.publish();
        } else {
            self.frame += 1;
        }
        Ok(response)
    }

    /// Discard the partial window, preserving the last completed estimate.
    pub fn reset(&mut self) {
        self.frame = 0;
        self.window_interrupted = false;
        self.replay.reset_current();
    }

    /// Addresses in command-amplitude, response-amplitude, optical-gain, phase-lag,
    /// validity and estimate-complete order.
    /// Estimate fields are zero until the first complete window.
    /// Finish reads in the prepared device's primary context before replay or destruction.
    pub fn output_device_addresses(&self) -> Result<[u64; 6], Error> {
        self.replay.ensure_healthy()?;
        let slot = self.replay.published.unwrap_or(1);
        let b = &self.replay.prepared.buffers;
        Ok([
            self.replay.prepared.outputs[slot].cu_deviceptr(),
            b.estimates[slot][0].cu_deviceptr(),
            b.estimates[slot][1].cu_deviceptr(),
            b.estimates[slot][2].cu_deviceptr(),
            b.validity[slot].cu_deviceptr(),
            b.estimate_complete.cu_deviceptr(),
        ])
    }

    /// Download the estimate and return the latest completion flag.
    pub fn download_estimate(
        &mut self,
        estimates: [&mut [f32]; 4],
        validity: &mut [u8],
    ) -> Result<bool, Error> {
        use OpticalGainEstimateField::*;
        let addresses = self.output_device_addresses()?;
        let expected = self.replay.extent();
        for (field, actual) in [
            CommandAmplitude,
            ResponseAmplitude,
            OpticalGain,
            PhaseLag,
            Validity,
        ]
        .into_iter()
        .zip(
            estimates
                .iter()
                .map(|value| value.len())
                .chain([validity.len()]),
        ) {
            if actual != expected {
                return Err(OpticalGainEstimatorError::OutputExtent {
                    field,
                    expected,
                    actual,
                }
                .into());
            }
        }
        let error = || OpticalGainEstimatorError::WorkspaceExtent.into();
        for (address, output) in addresses.into_iter().zip(estimates) {
            self.replay.download(address, expected, output, error())?;
        }
        self.replay
            .download(addresses[4], expected, validity, error())?;
        let mut complete = [0u8];
        self.replay
            .download(addresses[5], 1, &mut complete, error())?;
        Ok(complete[0] != 0)
    }
}
