//! Captured frame delays and leaky integration with device-resident history.

use filtergraph_algorithms::{
    AlgorithmFormat, AlgorithmProcessResult, AlgorithmProperties, ClosedLoopCorrectionError,
    ClosedLoopCorrectionPlan, DeclarationPreparationError, FrameDelayError,
    FrameDelayF32Configuration, LeakyIntegratorError, LeakyIntegratorPlan,
    LeakyIntegratorWorkspaceError, ProcessError, PropertyAssignment,
};

use super::{
    Arguments, Bindings, Companion, PublishedParameter, ResidentVector, UNPUBLISHED_HISTORY,
    pyramid_reconstruction::column_major, slice,
};
use crate::{
    Error,
    driver::{DeviceBuffer, copy_device_history, kernel_slice, parameter_buffer, write_parameter},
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
        _previous: Option<&DeviceBuffer<f32>>,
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

struct HiddenModes {
    shape_to_hidden: DeviceBuffer<f32>,
    hidden_to_shape: DeviceBuffer<f32>,
    modes: DeviceBuffer<f32>,
}

struct ClosedLoop {
    feedback: DeviceBuffer<f32>,
    state: [DeviceBuffer<f32>; 2],
    validity: Option<DeviceBuffer<u8>>,
    hidden: Option<HiddenModes>,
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
        let closed_loop = self.closed_loop.as_ref().expect("prepared feedback");
        let lanes = if let Some(hidden) = &closed_loop.hidden {
            hidden.modes.len()
        } else {
            closed_loop
                .validity
                .as_ref()
                .expect("prepared validity")
                .len()
        };
        (lanes as u32).div_ceil(super::THREADS)
    }

    fn companion_arguments(
        &self,
        _slot: usize,
        previous: Option<&DeviceBuffer<f32>>,
        _output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let closed_loop = self.closed_loop.as_ref().expect("prepared feedback");
        if let Some(hidden) = &closed_loop.hidden {
            let previous = previous.expect("prepared integrator history");
            return Arguments {
                slices: vec![
                    slice(previous),
                    slice(&closed_loop.feedback),
                    slice(&hidden.shape_to_hidden),
                    slice(&self.properties),
                    slice(&hidden.modes),
                ],
                scalars: vec![u32::from(
                    previous.cu_deviceptr() != self.initial.cu_deviceptr(),
                )],
            };
        }
        Arguments {
            slices: vec![
                slice(closed_loop.validity.as_ref().expect("prepared validity")),
                slice(status),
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
        let previous = previous.expect("integrator graph requires prepared history");
        if let Some(closed_loop) = &self.closed_loop {
            let has_output = previous.cu_deviceptr() != self.initial.cu_deviceptr();
            let previous_state = if has_output {
                &closed_loop.state[1 - slot]
            } else {
                &self.initial
            };
            let empty = kernel_slice::<f32>(0, 0);
            let (modes, hidden_to_shape) = closed_loop
                .hidden
                .as_ref()
                .map_or((empty, empty), |hidden| {
                    (slice(&hidden.modes), slice(&hidden.hidden_to_shape))
                });
            return Arguments {
                slices: vec![
                    slice(&self.input),
                    slice(&closed_loop.feedback),
                    slice(previous),
                    slice(previous_state),
                    modes,
                    hidden_to_shape,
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
        closed_loop: Option<(&ClosedLoopCorrectionPlan<f32>, usize)>,
    ) -> Result<Self, Error> {
        let kernel = if closed_loop.is_some() {
            "closed_loop_integrator_f32"
        } else {
            "leaky_integrator_f32"
        };
        let companion = closed_loop.and_then(|(plan, validity_len)| {
            if plan.hidden_mode_count() != 0 {
                Some(Companion::Before("closed_loop_hidden_modes_f32"))
            } else {
                (validity_len != 0).then_some(Companion::Before("closed_loop_measurement_validity"))
            }
        });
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
                let closed_loop = if let Some((plan, validity_len)) = closed_loop {
                    let modes = plan.hidden_mode_count();
                    let hidden = if modes == 0 {
                        None
                    } else {
                        Some(HiddenModes {
                            shape_to_hidden: parameter_buffer(
                                stream,
                                &column_major(plan.shape_to_hidden(), modes, extent),
                            )?,
                            hidden_to_shape: parameter_buffer(
                                stream,
                                &column_major(plan.hidden_to_shape(), extent, modes),
                            )?,
                            modes: DeviceBuffer::zeroed(stream, modes)?,
                        })
                    };
                    Some(ClosedLoop {
                        feedback: DeviceBuffer::zeroed(stream, extent)?,
                        state: [
                            DeviceBuffer::zeroed(stream, extent)?,
                            DeviceBuffer::zeroed(stream, extent)?,
                        ],
                        validity: (validity_len != 0)
                            .then(|| DeviceBuffer::zeroed(stream, validity_len))
                            .transpose()?,
                        hidden,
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

    /// Seed a fresh integrator with the previous output and any associated controller state.
    /// A previous reset selects this owner's construction state for the next replay. Both owners
    /// must have matching dimensions and use the same CUDA device. Complete all external device
    /// accesses before the transfer. Submit frame inputs normally and access the new owner's
    /// outputs after its first successful replay.
    pub fn inherit_history(&mut self, previous: &Self) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        previous.replay.ensure_healthy()?;
        let extent = self.replay.extent();
        let incompatible =
            Error::Invalid("integrator history requires a fresh owner with matching dimensions");
        if self.replay.published.is_some() || extent != previous.replay.extent() {
            return Err(incompatible);
        }

        let previous_slot = previous.replay.published.unwrap_or(UNPUBLISHED_HISTORY);
        let use_initial = previous.replay.use_initial_current;
        let range = 0..if use_initial { 0 } else { extent };
        let destination = &mut *self.replay.prepared;
        let source = &*previous.replay.prepared;
        let output = (
            &mut destination.outputs[UNPUBLISHED_HISTORY],
            &source.outputs[previous_slot],
            range.clone(),
        );
        let transfer = match (
            &mut destination.buffers.closed_loop,
            &source.buffers.closed_loop,
        ) {
            (Some(next), Some(prior)) => {
                if next.validity.as_ref().map(DeviceBuffer::len)
                    != prior.validity.as_ref().map(DeviceBuffer::len)
                    || next.hidden.as_ref().map(|hidden| hidden.modes.len())
                        != prior.hidden.as_ref().map(|hidden| hidden.modes.len())
                {
                    return Err(incompatible);
                }
                copy_device_history(
                    &destination.stream,
                    &source.stream,
                    &mut [
                        output,
                        (
                            &mut next.state[UNPUBLISHED_HISTORY],
                            &prior.state[previous_slot],
                            range,
                        ),
                    ],
                )
            }
            (None, None) => copy_device_history(&destination.stream, &source.stream, &mut [output]),
            _ => return Err(incompatible),
        };
        self.replay.faulted = matches!(transfer, Err(Error::Driver(_)));
        transfer?;
        self.replay.use_initial_current = use_initial;
        Ok(())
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
            None,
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

fn closed_loop_properties(plan: &ClosedLoopCorrectionPlan<f32>) -> [f32; 5] {
    [
        plan.gain(),
        plan.pole(),
        plan.anti_windup_gain(),
        f32::from(u8::from(plan.closed())),
        plan.hidden_mode_gain(),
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
            Some((plan, validity_len)),
        )
    }

    /// Prepare closed-loop correction with the plan's shape and hidden-mode projections.
    pub fn with_hidden_modes(
        device: usize,
        plan: &ClosedLoopCorrectionPlan<f32>,
    ) -> Result<Self, Error> {
        if plan.hidden_mode_count() != 0 {
            byte_extent::<f32>(plan.shape_to_hidden().len())?;
        }
        Self::prepare(
            device,
            plan.state_length(),
            0.0,
            plan.clone(),
            &closed_loop_properties(plan),
            Some((plan, 0)),
        )
    }

    /// Adopt the declared row-major shape-to-hidden parameter, preserving controller state.
    pub fn replace_shape_to_hidden(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan().with_shape_to_hidden(values.into())?;
        let (rows, columns) = (next.hidden_mode_count(), next.state_length());
        self.replace_projection(next, values, rows, columns, |hidden| {
            &hidden.shape_to_hidden
        })
    }

    /// Adopt the declared row-major hidden-to-shape parameter, preserving controller state.
    pub fn replace_hidden_to_shape(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan().with_hidden_to_shape(values.into())?;
        let (rows, columns) = (next.state_length(), next.hidden_mode_count());
        self.replace_projection(next, values, rows, columns, |hidden| {
            &hidden.hidden_to_shape
        })
    }

    fn replace_projection(
        &mut self,
        next: ClosedLoopCorrectionPlan<f32>,
        values: &[f32],
        rows: usize,
        columns: usize,
        projection: impl FnOnce(&HiddenModes) -> &DeviceBuffer<f32>,
    ) -> Result<(), Error> {
        if let Some(hidden) = &self.closed_loop().hidden {
            let transfer =
                write_parameter(projection(hidden), &column_major(values, rows, columns));
            self.replay.faulted = matches!(transfer, Err(Error::Driver(_)));
            transfer?;
        }
        self.plan.adopt(next);
        Ok(())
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

impl CudaClosedLoopIntegrator {
    pub(crate) fn holds(&self, status: u32) -> bool {
        status == HOLD_CORRECTION && self.replay.prepared.buffers.validity().is_some()
    }

    pub(crate) fn group_step(
        &self,
        phase: crate::group::Phase,
    ) -> Result<crate::group::Step<'_>, Error> {
        let b = &self.replay.prepared.buffers;
        let controller = b
            .closed_loop
            .as_ref()
            .ok_or(Error::Invalid("missing feedback"))?;
        let mut step = self.replay.group_step(phase, &b.input)?;
        step.feedback = Some(slice(&controller.feedback));
        step.validity = controller.validity.as_ref().map(slice);
        step.outputs.push(slice(&controller.state[phase.slot]));
        Ok(step)
    }
}

impl CudaLeakyIntegrator {
    pub(crate) fn group_step(
        &self,
        phase: crate::group::Phase,
    ) -> Result<crate::group::Step<'_>, Error> {
        self.replay
            .group_step(phase, &self.replay.prepared.buffers.input)
    }
}

impl<P> CudaIntegrator<P> {
    pub(crate) fn group_publication_slot(&mut self) -> Option<&mut usize> {
        self.replay.group_publication_slot()
    }

    pub(crate) fn accept_group_slot(&mut self, slot: usize) {
        self.replay.accept_group_slot(slot);
        self.plan.publish();
    }
}
