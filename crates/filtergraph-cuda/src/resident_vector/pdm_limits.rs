//! Resident physical actuator command power and stroke limits.
use filtergraph_algorithms::{
    AlgorithmProcessResult, InterActuatorStrokeLimitError, InterActuatorStrokeLimitPlan,
    PdmCommandPowerLimitError, PdmCommandPowerLimitPlan,
};

use super::{Arguments, Bindings, Companion, ResidentVector, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, parameter_buffer, write_parameter},
    graph::byte_extent,
};

enum Limit {
    Power(f32),
    Stroke {
        edges: DeviceBuffer<[u32; 2]>,
        limits: DeviceBuffer<f32>,
    },
}

struct Buffers {
    input: DeviceBuffer<f32>,
    gain: DeviceBuffer<f64>,
    limit: Limit,
}

impl Bindings for Buffers {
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
                slice(&self.gain),
                slice(output),
                slice(status),
            ],
            scalars: vec![u32::from(matches!(self.limit, Limit::Stroke { .. }))],
        }
    }

    fn companion_arguments(
        &self,
        _slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        _output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        match &self.limit {
            Limit::Power(max_power) => Arguments {
                slices: vec![slice(&self.input), slice(&self.gain), slice(status)],
                scalars: vec![max_power.to_bits()],
            },
            Limit::Stroke { edges, limits } => Arguments {
                slices: vec![
                    slice(&self.input),
                    slice(edges),
                    slice(limits),
                    slice(&self.gain),
                    slice(status),
                ],
                scalars: Vec::new(),
            },
        }
    }
}

/// Captured shape-preserving command power or inter-actuator stroke limit.
pub struct CudaPdmLimit {
    replay: ResidentVector<Buffers>,
    stroke_plan: Option<InterActuatorStrokeLimitPlan<f32>>,
}

impl CudaPdmLimit {
    /// Prepare the fixed sum-of-squares power bound.
    pub fn command_power(
        device: usize,
        plan: &PdmCommandPowerLimitPlan<f32>,
    ) -> Result<Self, Error> {
        let extent = plan.len();
        let replay = ResidentVector::prepare_with_companion(
            device,
            extent,
            extent,
            "apply_pdm_limit_f32",
            Some(Companion::Before("pdm_power_gain_f32")),
            |stream, _module| {
                Ok(Buffers {
                    input: DeviceBuffer::zeroed(stream, extent)?,
                    gain: DeviceBuffer::zeroed(stream, 1)?,
                    limit: Limit::Power(plan.max_command_power()),
                })
            },
        )?;
        Ok(Self {
            replay,
            stroke_plan: None,
        })
    }

    /// Prepare the physical actuator adjacency graph and its replaceable edge bounds.
    pub fn inter_actuator_stroke(
        device: usize,
        plan: &InterActuatorStrokeLimitPlan<f32>,
    ) -> Result<Self, Error> {
        let extent = plan.len();
        byte_extent::<[u32; 2]>(plan.limits().len())?;
        let edges: Vec<_> = plan
            .limits()
            .iter()
            .map(|edge| [edge.first() as u32, edge.second() as u32])
            .collect();
        let limits: Vec<_> = plan
            .limits()
            .iter()
            .map(|edge| edge.max_difference())
            .collect();
        let replay = ResidentVector::prepare_with_companion(
            device,
            extent,
            extent,
            "apply_pdm_limit_f32",
            Some(Companion::Before("pdm_stroke_gain_f32")),
            |stream, _module| {
                Ok(Buffers {
                    input: DeviceBuffer::zeroed(stream, extent)?,
                    gain: DeviceBuffer::zeroed(stream, 1)?,
                    limit: Limit::Stroke {
                        edges: parameter_buffer(stream, &edges)?,
                        limits: parameter_buffer(stream, &limits)?,
                    },
                })
            },
        )?;
        Ok(Self {
            replay,
            stroke_plan: Some(plan.clone()),
        })
    }

    /// Writable command address in the prepared CUDA primary context.
    ///
    /// Finish external writes before replay, host upload or destruction.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.input.cu_deviceptr()
    }

    /// Upload one complete requested physical command.
    pub fn upload_input(&mut self, command: &[f32]) -> Result<(), Error> {
        let extent = if self.stroke_plan.is_some() {
            InterActuatorStrokeLimitError::InputExtent.into()
        } else {
            PdmCommandPowerLimitError::InputExtent.into()
        };
        self.replay.upload_operand(|b| &b.input, command, extent)
    }

    /// Apply the prepared bound and publish the limited command.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.replay.process(|rank| {
            (rank == 1).then(|| {
                if self.stroke_plan.is_some() {
                    InterActuatorStrokeLimitError::NonFiniteInput.into()
                } else {
                    PdmCommandPowerLimitError::NonFiniteInput.into()
                }
            })
        })
    }

    /// Read-only address of the limited command in the prepared CUDA primary context.
    ///
    /// Fetch the address after each success and finish reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last successful limited command.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        let extent = if self.stroke_plan.is_some() {
            InterActuatorStrokeLimitError::OutputExtent.into()
        } else {
            PdmCommandPowerLimitError::OutputExtent.into()
        };
        self.replay.download_output(output, extent)
    }

    /// Replace the stroke bounds in the prepared edge order.
    pub fn replace_max_differences(&mut self, max_differences: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let Some(plan) = self.stroke_plan.as_ref() else {
            return Err(Error::Invalid(
                "maximum differences belong to the inter-actuator stroke limit",
            ));
        };
        let next = plan.with_max_differences(max_differences)?;
        let Limit::Stroke { limits, .. } = &self.replay.prepared.buffers.limit else {
            unreachable!("stroke plan has prepared device bounds");
        };
        let update = write_parameter(limits, max_differences);
        self.replay.faulted = matches!(update, Err(Error::Driver(_)));
        update?;
        self.stroke_plan = Some(next);
        Ok(())
    }

    /// Stateless reset retains the bounds and last publication.
    pub fn reset(&mut self) {}
}
