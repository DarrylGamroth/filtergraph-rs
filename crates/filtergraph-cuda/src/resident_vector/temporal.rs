//! Captured frame delays and leaky integration with device-resident history.

use filtergraph_algorithms::{
    AlgorithmFormat, AlgorithmProcessResult, AlgorithmProperties, ClosedLoopCorrectionError,
    ClosedLoopCorrectionPlan, DeclarationPreparationError, FrameDelayError,
    FrameDelayF32Configuration, LeakyIntegratorError, LeakyIntegratorPlan,
    LeakyIntegratorWorkspaceError, ProcessError, PropertyAssignment,
};

use super::{Arguments, Bindings, Companion, PublishedParameter, ResidentVector, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, parameter_buffer, write_parameter},
    graph::byte_extent,
};
use cuda_core::bytemuck::cast_slice;

// Paired with the device validity prepass and accepted only by the gated graph.
const HOLD_CORRECTION: u32 = u32::MAX - 1;

struct DelayBuffers {
    input: DeviceBuffer<f32>,
    history: DeviceBuffer<u32>,
    cursor: DeviceBuffer<u32>,
    delay_frames: u32,
    initial_value: f32,
}

impl Bindings for DelayBuffers {
    fn companion_blocks(&self) -> u32 {
        (self.input.len() as u32).div_ceil(super::THREADS)
    }

    fn companion_arguments(
        &self,
        _slot: usize,
        _output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![slice(&self.input), slice(status)],
            scalars: vec![],
        }
    }

    fn arguments(
        &self,
        _slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.input),
                slice(&self.history),
                slice(&self.cursor),
                slice(output),
                slice(status),
            ],
            scalars: vec![self.delay_frames, self.initial_value.to_bits()],
        }
    }
}

/// Delay finite Float32 vectors by successful local adoptions.
///
/// Successful replay leaves metadata on the current input tick. After a
/// driver failure, establish device quiescence before reusing a device address.
pub struct CudaFrameDelay {
    replay: ResidentVector<DelayBuffers>,
}

impl CudaFrameDelay {
    /// Prepare the declared delay, construction value and fixed extent.
    pub fn new(device: usize, configuration: &FrameDelayF32Configuration) -> Result<Self, Error> {
        configuration
            .validate()
            .map_err(DeclarationPreparationError::Algorithm)?;
        let extent = configuration.extent;
        for schema in [&configuration.input_schema, &configuration.output_schema] {
            AlgorithmFormat::packed::<f32>(&[extent], schema.as_str()).map_err(|error| {
                Error::FrameDelayPreparation(DeclarationPreparationError::Format(error))
            })?;
        }
        let delay_frames = configuration.delay_frames;
        let initial_value = configuration.initial_value;
        let companion =
            (delay_frames != 0).then_some(Companion::Before("validate_temporal_input_f32"));
        let replay = ResidentVector::prepare_with_companion(
            device,
            extent,
            extent,
            "frame_delay_f32",
            companion,
            |stream, _| {
                Ok(DelayBuffers {
                    input: DeviceBuffer::zeroed(stream, extent)?,
                    history: DeviceBuffer::zeroed(stream, extent * delay_frames)?,
                    cursor: DeviceBuffer::zeroed(
                        stream,
                        if delay_frames == 0 { 0 } else { extent },
                    )?,
                    delay_frames: delay_frames as u32,
                    initial_value,
                })
            },
        )?;
        Ok(Self { replay })
    }

    /// Writable Float32 input in the prepared device's primary CUDA context.
    /// Finish external writes before replay, upload, or destruction.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.input.cu_deviceptr()
    }

    /// Upload one complete input vector.
    pub fn upload_input(&mut self, input: &[f32]) -> Result<(), Error> {
        let expected = self.replay.extent();
        self.replay.upload_operand(
            |b| &b.input,
            input,
            FrameDelayError::from(ProcessError::InputExtent {
                expected,
                actual: input.len(),
            })
            .into(),
        )
    }

    /// Publish the delayed output and admit the current input to history.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.replay
            .process(|rank| (rank == 1).then(|| FrameDelayError::NonFiniteInput.into()))
    }

    /// Read-only address of the last published Float32 output.
    /// Fetch this address after each successful replay and finish reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last published output.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        let error = FrameDelayError::from(ProcessError::OutputExtent {
            expected: self.replay.extent(),
            actual: output.len(),
        });
        self.replay.download_output(output, error.into())
    }

    /// Restore the construction history without changing the last publication.
    pub fn reset(&mut self) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let prepared = &*self.replay.prepared;
        if prepared.buffers.delay_frames == 0 {
            return Ok(());
        }
        // Reset logically invalidates old ring slots. New input replaces each
        // slot before the kernel resumes reading history from the ring.
        let submission = prepared.buffers.cursor.zero_async();
        let completion = prepared.stream.synchronize();
        self.replay.faulted = submission.is_err() || completion.is_err();
        completion?;
        submission
    }
}

struct ClosedLoop {
    feedback: DeviceBuffer<f32>,
    state: [DeviceBuffer<f32>; 2],
    validity: Option<DeviceBuffer<u8>>,
}

struct IntegratorBuffers {
    input: DeviceBuffer<f32>,
    properties: DeviceBuffer<f32>,
    initial: DeviceBuffer<f32>,
    closed_loop: Option<ClosedLoop>,
}

impl Bindings for IntegratorBuffers {
    fn staging_bytes(&self) -> usize {
        self.validity().map_or(0, DeviceBuffer::len)
    }

    fn successful_status(&self, status: u32) -> bool {
        status == u32::MAX || status == HOLD_CORRECTION && self.validity().is_some()
    }

    fn companion_blocks(&self) -> u32 {
        let validity = self
            .validity()
            .expect("validity companion requires prepared input");
        (validity.len() as u32).div_ceil(super::THREADS)
    }

    fn companion_arguments(
        &self,
        _slot: usize,
        _output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let validity = self
            .validity()
            .expect("validity companion requires prepared input");
        Arguments {
            slices: vec![slice(validity), slice(status)],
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
        let previous = previous.expect("integrator graph requires prepared history");
        if let Some(closed_loop) = &self.closed_loop {
            let has_output = previous.cu_deviceptr() != self.initial.cu_deviceptr();
            let previous_state = if has_output {
                &closed_loop.state[1 - slot]
            } else {
                &self.initial
            };
            return Arguments {
                slices: vec![
                    slice(&self.input),
                    slice(&closed_loop.feedback),
                    slice(previous),
                    slice(previous_state),
                    slice(&self.properties),
                    slice(output),
                    slice(&closed_loop.state[slot]),
                    slice(status),
                ],
                scalars: vec![
                    u32::from(has_output),
                    u32::from(closed_loop.validity.is_some()),
                ],
            };
        }
        Arguments {
            slices: vec![
                slice(&self.input),
                slice(previous),
                slice(&self.properties),
                slice(output),
                slice(status),
            ],
            scalars: vec![],
        }
    }

    fn initial_current(&self) -> Option<&DeviceBuffer<f32>> {
        Some(&self.initial)
    }
}

impl IntegratorBuffers {
    fn validity(&self) -> Option<&DeviceBuffer<u8>> {
        self.closed_loop.as_ref()?.validity.as_ref()
    }
}

/// Float32 leaky integrator retaining its last published state on the device.
pub type CudaLeakyIntegrator = CudaIntegrator<LeakyIntegratorPlan<f32>>;

/// Feedback-aware Float32 integration with paired correction and controller-state publication.
pub type CudaClosedLoopIntegrator = CudaIntegrator<ClosedLoopCorrectionPlan<f32>>;

/// Resident Float32 integrator, with candidate output storage and runtime properties.
///
/// Successful replay uses the declared input metadata source. After a driver failure,
/// establish device quiescence before reusing a device address.
pub struct CudaIntegrator<P> {
    replay: ResidentVector<IntegratorBuffers>,
    plan: PublishedParameter<P>,
}

impl<P> CudaIntegrator<P> {
    fn prepare(
        device: usize,
        extent: usize,
        initial_state: f32,
        plan: P,
        properties: &[f32],
        closed_loop: bool,
        validity_len: usize,
    ) -> Result<Self, Error> {
        let kernel = if closed_loop {
            "closed_loop_integrator_f32"
        } else {
            "leaky_integrator_f32"
        };
        let companion =
            (validity_len != 0).then_some(Companion::Before("closed_loop_measurement_validity"));
        let replay = ResidentVector::prepare_with_companion(
            device,
            extent,
            extent,
            kernel,
            companion,
            |stream, _| {
                let initial = if initial_state.to_bits() == 0 {
                    DeviceBuffer::zeroed(stream, extent)?
                } else {
                    parameter_buffer(stream, &vec![initial_state; extent])?
                };
                let closed_loop = if closed_loop {
                    Some(ClosedLoop {
                        feedback: DeviceBuffer::zeroed(stream, extent)?,
                        state: [
                            DeviceBuffer::zeroed(stream, extent)?,
                            DeviceBuffer::zeroed(stream, extent)?,
                        ],
                        validity: (validity_len != 0)
                            .then(|| DeviceBuffer::zeroed(stream, validity_len))
                            .transpose()?,
                    })
                } else {
                    None
                };
                Ok(IntegratorBuffers {
                    input: DeviceBuffer::zeroed(stream, extent)?,
                    properties: parameter_buffer(stream, properties)?,
                    initial,
                    closed_loop,
                })
            },
        )?;
        Ok(Self {
            replay,
            plan: PublishedParameter::new(plan),
        })
    }

    /// Borrow the adopted CPU plan and its runtime properties.
    pub fn plan(&self) -> &P {
        self.plan.adopted()
    }

    /// Borrow the CPU plan used for the last successfully published result.
    pub fn published_plan(&self) -> Option<&P> {
        self.plan.published()
    }

    /// Restore construction state for the next successful replay.
    /// The adopted properties and last publication remain available.
    pub fn reset(&mut self) {
        self.replay.reset_current();
    }

    fn adopt(&mut self, next: P, properties: &[f32]) -> Result<(), Error> {
        let transfer = write_parameter(&self.replay.prepared.buffers.properties, properties);
        self.replay.faulted = matches!(transfer, Err(Error::Driver(_)));
        transfer?;
        self.plan.adopt(next);
        Ok(())
    }

    fn replay(
        &mut self,
        decode_failure: impl FnOnce(u32) -> Option<Error>,
    ) -> Result<AlgorithmProcessResult, Error> {
        let result = self.replay.process(decode_failure)?;
        self.plan.publish();
        Ok(result)
    }
}

fn leaky_properties(plan: &LeakyIntegratorPlan<f32>) -> [f32; 3] {
    [plan.gain(), plan.pole(), f32::from(u8::from(plan.closed()))]
}

impl CudaLeakyIntegrator {
    /// Prepare a leaky-integrator plan and its uniform construction state.
    pub fn new(
        device: usize,
        plan: &LeakyIntegratorPlan<f32>,
        extent: usize,
        initial_state: f32,
    ) -> Result<Self, Error> {
        if extent == 0 {
            return Err(LeakyIntegratorWorkspaceError::EmptyState.into());
        }
        Self::prepare(
            device,
            extent,
            initial_state,
            *plan,
            &leaky_properties(plan),
            false,
            0,
        )
    }

    /// Writable Float32 input in the prepared device's primary CUDA context.
    /// Finish external writes before replay, upload, or destruction.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.input.cu_deviceptr()
    }

    /// Upload one complete input vector.
    pub fn upload_input(&mut self, input: &[f32]) -> Result<(), Error> {
        let expected = self.replay.extent();
        self.replay.upload_operand(
            |b| &b.input,
            input,
            LeakyIntegratorError::from(ProcessError::InputExtent {
                expected,
                actual: input.len(),
            })
            .into(),
        )
    }

    /// Adopt a validated runtime transaction at the next replay boundary.
    pub fn replace_properties(
        &mut self,
        assignments: &[PropertyAssignment<'_>],
    ) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan().prepare_properties(assignments)?;
        self.adopt(next, &leaky_properties(&next))
    }

    /// Publish the output and adopt it as the state for the next frame.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.replay(|rank| match rank {
            1 => Some(LeakyIntegratorError::NonFiniteInput.into()),
            3 => Some(LeakyIntegratorError::NonFiniteOutput.into()),
            _ => None,
        })
    }

    /// Read-only last published output in the device's primary CUDA context.
    /// Fetch this address after each successful replay and finish reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last published Float32 output.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        let error = LeakyIntegratorError::from(ProcessError::OutputExtent {
            expected: self.replay.extent(),
            actual: output.len(),
        });
        self.replay.download_output(output, error.into())
    }
}

fn closed_loop_properties(plan: &ClosedLoopCorrectionPlan<f32>) -> [f32; 4] {
    [
        plan.gain(),
        plan.pole(),
        plan.anti_windup_gain(),
        f32::from(u8::from(plan.closed())),
    ]
}

impl CudaClosedLoopIntegrator {
    /// Prepare feedback-aware integration without hidden-mode projections.
    pub fn new(device: usize, plan: &ClosedLoopCorrectionPlan<f32>) -> Result<Self, Error> {
        Self::prepare_closed_loop(device, plan, 0)
    }

    /// Prepare closed-loop integration that holds whenever a measurement is invalid.
    pub fn with_measurement_validity(
        device: usize,
        plan: &ClosedLoopCorrectionPlan<f32>,
        validity_len: usize,
    ) -> Result<Self, Error> {
        byte_extent::<u8>(validity_len)?;
        Self::prepare_closed_loop(device, plan, validity_len)
    }

    fn prepare_closed_loop(
        device: usize,
        plan: &ClosedLoopCorrectionPlan<f32>,
        validity_len: usize,
    ) -> Result<Self, Error> {
        if plan.hidden_mode_count() != 0 {
            return Err(Error::Invalid(
                "closed-loop integrator requires a plan without hidden modes",
            ));
        }
        Self::prepare(
            device,
            plan.state_length(),
            0.0,
            plan.clone(),
            &closed_loop_properties(plan),
            true,
            validity_len,
        )
    }

    fn closed_loop(&self) -> &ClosedLoop {
        self.replay
            .prepared
            .buffers
            .closed_loop
            .as_ref()
            .expect("closed-loop buffers were prepared at construction")
    }

    /// Writable residual-error port in the prepared device's primary CUDA context.
    /// Finish external writes before replay, upload, or destruction.
    pub fn residual_error_device_address(&self) -> u64 {
        self.replay.prepared.buffers.input.cu_deviceptr()
    }

    /// Writable constraint-feedback port, associated with the last successful correction.
    /// Finish external writes before replay, upload, or destruction.
    pub fn constraint_feedback_device_address(&self) -> u64 {
        self.closed_loop().feedback.cu_deviceptr()
    }

    /// Writable measurement-validity port, one canonical Boolean byte per measurement.
    /// Finish external writes before replay, upload, or destruction.
    pub fn measurement_validity_device_address(&self) -> Result<u64, Error> {
        self.replay.ensure_healthy()?;
        Ok(self.measurement_validity()?.cu_deviceptr())
    }

    fn measurement_validity(&self) -> Result<&DeviceBuffer<u8>, Error> {
        self.replay
            .prepared
            .buffers
            .validity()
            .ok_or(Error::Invalid(
                "closed-loop integrator has no measurement validity input",
            ))
    }

    /// Upload the current residual error.
    pub fn upload_residual_error(&mut self, input: &[f32]) -> Result<(), Error> {
        self.replay.upload_operand(
            |b| &b.input,
            input,
            ClosedLoopCorrectionError::InputExtent.into(),
        )
    }

    /// Upload constraint feedback associated with the previous successful correction.
    pub fn upload_constraint_feedback(&mut self, input: &[f32]) -> Result<(), Error> {
        self.replay.upload_operand(
            |b| {
                &b.closed_loop
                    .as_ref()
                    .expect("closed-loop feedback was prepared")
                    .feedback
            },
            input,
            ClosedLoopCorrectionError::FeedbackExtent.into(),
        )
    }

    /// Upload one complete validity vector for the current residual error.
    pub fn upload_measurement_validity(&mut self, input: &[bool]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let expected = self.measurement_validity()?.len();
        let extent_error = ProcessError::InputExtent {
            expected,
            actual: input.len(),
        }
        .into();
        self.replay.upload_operand(
            |b| b.validity().expect("validity input was checked"),
            cast_slice(input),
            extent_error,
        )
    }

    /// Adopt a validated runtime property transaction for subsequent frames.
    pub fn replace_properties(
        &mut self,
        assignments: &[PropertyAssignment<'_>],
    ) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan().prepare_properties(assignments)?;
        let properties = closed_loop_properties(&next);
        self.adopt(next, &properties)
    }

    /// Publish correction and controller state together.
    /// Startup ignores feedback. A held frame publishes the previous values and consumes no feedback.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.replay(|rank| match rank {
            1 => Some(ClosedLoopCorrectionError::NonFiniteInput.into()),
            2 => Some(ClosedLoopCorrectionError::NonFiniteFeedback.into()),
            3 => Some(ClosedLoopCorrectionError::NonFiniteOutput.into()),
            _ => None,
        })
    }

    /// Read-only last published Float32 correction.
    /// Fetch this address after each successful replay and finish reads before replay or destruction.
    pub fn correction_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Read-only last published Float32 controller state.
    /// Fetch this address after each successful replay and finish reads before replay or destruction.
    pub fn controller_state_device_address(&self) -> Result<u64, Error> {
        let slot = self.replay.published_slot()?;
        Ok(self.closed_loop().state[slot].cu_deviceptr())
    }

    /// Download the last published correction.
    pub fn download_correction(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(output, ClosedLoopCorrectionError::OutputExtent.into())
    }

    /// Download the controller state used to calculate the last published correction.
    pub fn download_controller_state(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.replay.download_port(
            |b, slot| {
                &b.closed_loop
                    .as_ref()
                    .expect("closed-loop state was prepared")
                    .state[slot]
            },
            output,
            ClosedLoopCorrectionError::OutputExtent.into(),
        )
    }
}
