//! Captured sequential allocation with transaction-wide publication.
use std::sync::Arc;

use filtergraph_algorithms::{
    AlgorithmProcessResult, CorrectorAllocationError, CorrectorAllocationF32,
    CorrectorAllocationF32Configuration, CorrectorAllocationPlan, CorrectorStagePlan,
};

use super::{
    Arguments, Bindings, Grid, ResidentVector, pyramid_reconstruction::column_major, slice,
};
use crate::{
    Error,
    driver::{DeviceBuffer, Function, Stream, kernel_slice, parameter_buffer},
};

// Each warp projects adjacent rows. Spread short dense matrices across SMs.
const PROJECTION_THREADS: u32 = 32;

fn projection_grid(lanes: usize) -> Grid {
    Grid {
        blocks: (lanes as u32).div_ceil(PROJECTION_THREADS),
        threads: PROJECTION_THREADS,
    }
}

struct StageState {
    filter: DeviceBuffer<u64>,
    current: DeviceBuffer<f32>,
    counter: DeviceBuffer<u64>,
}

impl StageState {
    fn zeroed(stream: &Arc<Stream>, count: usize, filter_count: usize) -> Result<Self, Error> {
        Ok(Self {
            filter: DeviceBuffer::zeroed(stream, filter_count)?,
            current: DeviceBuffer::zeroed(stream, count)?,
            counter: DeviceBuffer::zeroed(stream, 1)?,
        })
    }
}

// Keep the dense coefficients for ordered replay when a skipped zero
// product could change the sign of a zero result.
fn single_columns(
    stream: &Arc<Stream>,
    matrix: &[f32],
    columns: usize,
) -> Result<Option<DeviceBuffer<u32>>, Error> {
    if columns < 2 || columns > u32::MAX as usize {
        return Ok(None);
    }
    let mut indices = Vec::with_capacity(matrix.len() / columns);
    for row in matrix.chunks_exact(columns) {
        let mut entries = row
            .iter()
            .enumerate()
            .filter(|(_, value)| value.classify() != std::num::FpCategory::Zero);
        let column = entries.next().map_or(0, |(i, _)| i);
        if entries.next().is_some() {
            return Ok(None);
        }
        indices.push(column as u32);
    }
    parameter_buffer(stream, &indices).map(Some)
}

struct Stage {
    command_columns: Option<DeviceBuffer<u32>>,
    realization_columns: Option<DeviceBuffer<u32>>,
    command_projection: DeviceBuffer<f32>,
    realization_projection: DeviceBuffer<f32>,
    coefficients: DeviceBuffer<[f32; 5]>,
    limits: DeviceBuffer<[f32; 3]>,
    update_period: u64,
    slots: [StageState; 2],
    command_offset: usize,
}

impl Stage {
    fn prepare(
        stream: &Arc<Stream>,
        plan: &CorrectorStagePlan,
        controller_count: usize,
        command_offset: usize,
    ) -> Result<Self, Error> {
        let conditioner = plan.conditioner();
        let count = conditioner.len();
        let limits: Vec<_> = conditioner
            .lower_limits()
            .iter()
            .zip(conditioner.upper_limits())
            .enumerate()
            .map(|(i, (&lower, &upper))| {
                [
                    lower,
                    upper,
                    conditioner.slew_limits().map_or(-1.0, |limits| limits[i]),
                ]
            })
            .collect();

        let filter = plan.filter();
        let sections = filter.section_count();
        let input_coefficients = filter.coefficients().as_chunks::<5>().0;
        let mut coefficients = vec![[0.0; 5]; input_coefficients.len()];
        for section in 0..sections {
            for coordinate in 0..count {
                coefficients[section * count + coordinate] =
                    input_coefficients[coordinate * sections + section];
            }
        }

        Ok(Self {
            command_columns: single_columns(stream, plan.command_projection(), controller_count)?,
            realization_columns: single_columns(stream, plan.realization_projection(), count)?,
            command_projection: parameter_buffer(
                stream,
                &column_major(plan.command_projection(), count, controller_count),
            )?,
            realization_projection: parameter_buffer(
                stream,
                &column_major(plan.realization_projection(), controller_count, count),
            )?,
            coefficients: parameter_buffer(stream, &coefficients)?,
            limits: parameter_buffer(stream, &limits)?,
            update_period: plan.update_period() as u64,
            slots: [
                StageState::zeroed(stream, count, coefficients.len())?,
                StageState::zeroed(stream, count, coefficients.len())?,
            ],
            command_offset,
        })
    }

    fn command_arguments(
        &self,
        slot: usize,
        commands: &DeviceBuffer<f32>,
        input: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
        validate_demand: bool,
    ) -> Arguments {
        let previous = &self.slots[1 - slot];
        let next = &self.slots[slot];
        let command = kernel_slice::<f32>(
            commands.cu_deviceptr() + (self.command_offset * size_of::<f32>()) as u64,
            self.limits.len() as u64,
        );
        Arguments {
            slices: vec![
                slice(input),
                slice(&self.command_projection),
                self.command_columns
                    .as_ref()
                    .map_or_else(|| kernel_slice::<u32>(0, 0), slice),
                slice(&self.coefficients),
                slice(&self.limits),
                slice(&previous.filter),
                slice(&next.filter),
                slice(&previous.current),
                slice(&next.current),
                command,
                slice(&previous.counter),
                slice(&next.counter),
                slice(status),
            ],
            scalars: vec![
                self.update_period as u32,
                (self.update_period >> 32) as u32,
                u32::from(validate_demand),
            ],
        }
    }

    fn residual_arguments(
        &self,
        slot: usize,
        initial_demand: Option<&DeviceBuffer<f32>>,
        residual: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                initial_demand.map_or_else(|| kernel_slice::<f32>(0, 0), slice),
                slice(&self.slots[slot].current),
                slice(&self.realization_projection),
                self.realization_columns
                    .as_ref()
                    .map_or_else(|| kernel_slice::<u32>(0, 0), slice),
                slice(residual),
                slice(status),
            ],
            scalars: vec![],
        }
    }
}

struct Buffers {
    demand: DeviceBuffer<f32>,
    commands: [DeviceBuffer<f32>; 2],
    stages: Vec<Stage>,
    stage_kernel: Function,
    residual_kernel: Function,
}

impl Bindings for Buffers {
    const MAP_STATUS: bool = true;

    fn launch_lanes(&self) -> Option<usize> {
        Some(self.demand.len())
    }

    fn enqueue_before(
        &self,
        _mode: Option<u32>,
        slot: usize,
        stream: &Stream,
        residual: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Result<(), Error> {
        let residual_grid = projection_grid(residual.len());
        for (index, stage) in self.stages.iter().enumerate() {
            let initial_demand = (index == 0).then_some(&self.demand);
            let stage_lanes = stage
                .limits
                .len()
                .max(initial_demand.map_or(0, DeviceBuffer::len));
            stage
                .command_arguments(
                    slot,
                    &self.commands[slot],
                    initial_demand.unwrap_or(residual),
                    status,
                    initial_demand.is_some(),
                )
                .launch_grid(&self.stage_kernel, projection_grid(stage_lanes), stream)?;
            if index + 1 < self.stages.len() {
                stage
                    .residual_arguments(slot, initial_demand, residual, status)
                    .launch_grid(&self.residual_kernel, residual_grid, stream)?;
            }
        }
        Ok(())
    }

    fn arguments(
        &self,
        slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        residual: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        self.stages
            .last()
            .expect("allocation has stages")
            .residual_arguments(
                slot,
                (self.stages.len() == 1).then_some(&self.demand),
                residual,
                status,
            )
    }
}

/// Allocate a controller residual across ordered physical correctors with independent update rates.
///
/// Replay adopts every filter, conditioned command and update phase together. Both output
/// addresses refer to the last successful replay in the preparing CUDA primary context.
pub struct CudaCorrectorAllocation {
    graph: ResidentVector<Buffers>,
}

impl CudaCorrectorAllocation {
    /// Prepare stages with the canonical configuration and schema checks.
    pub fn new(
        device: usize,
        configuration: CorrectorAllocationF32Configuration,
    ) -> Result<Self, Error> {
        let (plan, _, _) = CorrectorAllocationF32::prepare(configuration)?.into_parts();
        Self::prepare(device, &plan)
    }

    /// Prepare stages from an already validated allocation plan.
    pub fn prepare(device: usize, plan: &CorrectorAllocationPlan) -> Result<Self, Error> {
        let demand_count = plan.controller_command_count();
        let command_count = plan.command_count();
        let graph = ResidentVector::capture(
            device,
            demand_count.max(command_count),
            demand_count,
            ("corrector_allocation_residual_f32", PROJECTION_THREADS),
            None,
            None,
            |stream, module| {
                let mut offset = 0;
                let mut stages = Vec::with_capacity(plan.stages().len());
                for stage in plan.stages() {
                    stages.push(Stage::prepare(stream, stage, demand_count, offset)?);
                    offset += stage.conditioner().len();
                }
                Ok(Buffers {
                    demand: DeviceBuffer::zeroed(stream, demand_count)?,
                    commands: [
                        DeviceBuffer::zeroed(stream, command_count)?,
                        DeviceBuffer::zeroed(stream, command_count)?,
                    ],
                    stages,
                    stage_kernel: module.load_function("corrector_allocation_stage_f32")?,
                    residual_kernel: module.load_function("corrector_allocation_residual_f32")?,
                })
            },
        )?;
        Ok(Self { graph })
    }

    /// Fixed writable controller demand address. Complete external writes before replay.
    pub fn input_device_address(&self) -> u64 {
        self.graph.prepared.buffers.demand.cu_deviceptr()
    }

    /// Upload one complete controller demand.
    pub fn upload_input(&mut self, demand: &[f32]) -> Result<(), Error> {
        self.graph.upload_operand(
            |buffers| &buffers.demand,
            demand,
            CorrectorAllocationError::InputExtent.into(),
        )
    }

    /// Run the ordered stages and publish their commands and the remaining controller residual.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.graph.process(|rank| match rank {
            1 => Some(CorrectorAllocationError::NonFiniteInput.into()),
            2 => Some(CorrectorAllocationError::NonFiniteOutput.into()),
            _ => None,
        })
    }

    /// Read-only command and feedback addresses. Complete reads before replay or destruction.
    pub fn output_device_addresses(&self) -> Result<[u64; 2], Error> {
        let slot = self.graph.published_slot()?;
        Ok([
            self.graph.prepared.buffers.commands[slot].cu_deviceptr(),
            self.graph.output_device_address()?,
        ])
    }

    /// Download the concatenated stage commands from the last successful allocation.
    pub fn download_commands(&mut self, commands: &mut [f32]) -> Result<(), Error> {
        self.graph.download_port(
            |buffers, slot| &buffers.commands[slot],
            commands,
            CorrectorAllocationError::OutputExtent.into(),
        )
    }

    /// Download the residual from the last successful allocation.
    pub fn download_constraint_feedback(&mut self, feedback: &mut [f32]) -> Result<(), Error> {
        self.graph
            .download_output(feedback, CorrectorAllocationError::OutputExtent.into())
    }

    /// Cold-start each filter, held command and update phase while retaining published outputs.
    pub fn reset(&mut self) -> Result<(), Error> {
        self.clear_state(true)
    }

    /// Clear filter history while retaining the current commands, update phases and publication.
    pub fn recover(&mut self) -> Result<(), Error> {
        self.clear_state(false)
    }

    fn clear_state(&mut self, reset_command: bool) -> Result<(), Error> {
        self.graph.ensure_healthy()?;
        let submission = (|| {
            for stage in &self.graph.prepared.buffers.stages {
                for state in &stage.slots {
                    state.filter.zero_async()?;
                    if reset_command {
                        state.current.zero_async()?;
                        state.counter.zero_async()?;
                    }
                }
            }
            Ok::<(), Error>(())
        })();
        let synchronization = self.graph.prepared.stream.synchronize();
        self.graph.faulted = submission.is_err() || synchronization.is_err();
        synchronization?;
        submission
    }
}
