//! Captured transposed direct form II cascades with device-resident section state.
use filtergraph_algorithms::{
    AlgorithmProcessResult, BiquadCascadeError, BiquadCascadePlan, ProcessError,
};

use super::{Arguments, Bindings, PublishedParameter, ResidentVector, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, kernel_slice, parameter_buffer, write_parameter},
    graph::byte_extent,
};

struct Buffers {
    input: DeviceBuffer<f32>,
    coefficients: DeviceBuffer<f32>,
    initial: DeviceBuffer<f32>,
    state: [DeviceBuffer<u64>; 2],
    sections: u32,
    sets: u32,
}

impl Bindings for Buffers {
    fn initial_current(&self) -> Option<&DeviceBuffer<f32>> {
        // The sidecar interprets the absent section history as zero.
        Some(&self.initial)
    }

    fn arguments(
        &self,
        slot: usize,
        previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let previous = if previous.is_some_and(|previous| previous.len() != 0) {
            slice(&self.state[1 - slot])
        } else {
            kernel_slice::<u64>(0, 0)
        };
        Arguments {
            slices: vec![
                slice(&self.input),
                slice(&self.coefficients),
                previous,
                slice(&self.state[slot]),
                slice(output),
                slice(status),
            ],
            scalars: vec![self.sections, self.sets],
        }
    }
}

/// Float32 biquad cascade with an independent device-resident history per mode.
///
/// Successful replay uses the current input metadata. After a driver failure,
/// establish device quiescence before reusing any device address.
pub struct CudaBiquadCascade {
    replay: ResidentVector<Buffers>,
    plan: PublishedParameter<BiquadCascadePlan<f32>>,
}

impl CudaBiquadCascade {
    /// Prepare a stable coefficient bank and zero initial states.
    pub fn new(device: usize, plan: &BiquadCascadePlan<f32>) -> Result<Self, Error> {
        let extent = plan.extent();
        let sections = plan.section_count();
        let pairs = extent * sections;
        byte_extent::<f32>(plan.coefficients().len())?;
        let replay =
            ResidentVector::prepare(device, extent, extent, "biquad_cascade_f32", |stream, _| {
                Ok(Buffers {
                    input: DeviceBuffer::zeroed(stream, extent)?,
                    coefficients: parameter_buffer(stream, plan.mode_coefficients())?,
                    initial: DeviceBuffer::zeroed(stream, 0)?,
                    state: [
                        DeviceBuffer::zeroed(stream, pairs)?,
                        DeviceBuffer::zeroed(stream, pairs)?,
                    ],
                    sections: sections as u32,
                    sets: plan.coefficient_set_count() as u32,
                })
            })?;
        Ok(Self {
            replay,
            plan: PublishedParameter::new(plan.clone()),
        })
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
            |buffers| &buffers.input,
            input,
            BiquadCascadeError::from(ProcessError::InputExtent {
                expected,
                actual: input.len(),
            })
            .into(),
        )
    }

    /// Install stable coefficients in the row-major port order `[5, sections, sets]` and reset history.
    pub fn replace_coefficients(&mut self, coefficients: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self
            .plan
            .adopted()
            .with_row_major_coefficients(coefficients)?;
        let transfer = write_parameter(
            &self.replay.prepared.buffers.coefficients,
            next.mode_coefficients(),
        );
        self.replay.faulted = matches!(transfer, Err(Error::Driver(_)));
        transfer?;
        self.plan.adopt(next);
        self.reset();
        Ok(())
    }

    /// Borrow the adopted cascade plan.
    pub fn plan(&self) -> &BiquadCascadePlan<f32> {
        self.plan.adopted()
    }

    /// Borrow the cascade plan used for the last published result.
    pub fn published_plan(&self) -> Option<&BiquadCascadePlan<f32>> {
        self.plan.published()
    }

    /// Publish the output and adopt section state for every mode.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        let result = self.replay.process(|rank| match rank {
            1 => Some(BiquadCascadeError::NonFiniteInput.into()),
            2 => Some(BiquadCascadeError::NonFiniteOutput.into()),
            _ => None,
        })?;
        self.plan.publish();
        Ok(result)
    }

    /// Restore zero history on the next replay. The last output remains published.
    pub fn reset(&mut self) {
        self.replay.reset_current();
    }

    /// Read-only last published output. Finish using it before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last published Float32 output.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        let error = BiquadCascadeError::from(ProcessError::OutputExtent {
            expected: self.replay.extent(),
            actual: output.len(),
        });
        self.replay.download_output(output, error.into())
    }
}

impl CudaBiquadCascade {
    pub(crate) fn group_step(
        &self,
        phase: crate::group::Phase,
    ) -> Result<crate::group::Step<'_>, Error> {
        self.replay
            .group_step(phase, &self.replay.prepared.buffers.input)
    }

    pub(crate) fn group_publication_slot(&mut self) -> Option<&mut usize> {
        self.replay.group_publication_slot()
    }

    pub(crate) fn accept_group_slot(&mut self, slot: usize) {
        self.replay.accept_group_slot(slot);
        self.plan.publish();
    }
}
