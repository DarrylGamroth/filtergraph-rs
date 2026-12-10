//! Captured pseudo-open-loop reconstruction from exposure-associated corrector shape.
use filtergraph_algorithms::{
    AlgorithmProcessResult, PseudoOpenLoopInputKind as Input, PseudoOpenLoopMatrix,
    PseudoOpenLoopOutputKind as Output, PseudoOpenLoopReconstructionError as Process,
    PseudoOpenLoopReconstructionPlan, PseudoOpenLoopStage, SampleMetadata,
};

use super::{
    Arguments, Bindings, Companion, PublishedParameter, ResidentVector,
    pyramid_reconstruction::column_major, slice,
};
use crate::{
    Error,
    driver::{DeviceBuffer, parameter_buffer, write_parameter},
    graph::byte_extent,
};

const SHAPE_INPUT: u32 = 1 << 30;
const CALCULATION: u32 = 2 << 30;

struct Buffers {
    residual: DeviceBuffer<f32>,
    shape: DeviceBuffer<f32>,
    interaction: DeviceBuffer<f32>,
    reconstructor: DeviceBuffer<f32>,
    corrector_to_error: DeviceBuffer<f32>,
    measurements: [DeviceBuffer<f32>; 2],
    residual_error_count: usize,
}

impl Bindings for Buffers {
    fn launch_lanes(&self) -> Option<usize> {
        Some(self.residual_error_count)
    }

    fn companion_blocks(&self) -> u32 {
        (self.residual.len().max(self.shape.len()) as u32).div_ceil(super::THREADS)
    }

    fn companion_arguments(
        &self,
        slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        _output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.residual),
                slice(&self.shape),
                slice(&self.interaction),
                slice(&self.measurements[slot]),
                slice(status),
            ],
            scalars: vec![],
        }
    }

    fn arguments(
        &self,
        slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.measurements[slot]),
                slice(&self.shape),
                slice(&self.reconstructor),
                slice(&self.corrector_to_error),
                slice(output),
                slice(status),
            ],
            scalars: vec![],
        }
    }
}

/// Two-stage Float32 pseudo-open-loop reconstruction with paired resident outputs.
///
/// Supply the corrector shape associated with the residual acquisition. After a
/// driver failure, establish device quiescence before reusing a device address.
pub struct CudaPseudoOpenLoopReconstruction {
    replay: ResidentVector<Buffers>,
    plan: PublishedParameter<PseudoOpenLoopReconstructionPlan<f32>>,
    metadata: Option<SampleMetadata>,
}

impl CudaPseudoOpenLoopReconstruction {
    /// Prepare the three independent calibration matrices and two output ports.
    pub fn new(device: usize, plan: &PseudoOpenLoopReconstructionPlan<f32>) -> Result<Self, Error> {
        let measurements = plan.measurement_count();
        let shape = plan.corrector_shape_count();
        let error = plan.residual_error_count();
        for matrix in [
            plan.interaction_matrix(),
            plan.reconstructor(),
            plan.corrector_to_error(),
        ] {
            byte_extent::<f32>(matrix.len())?;
        }
        let replay = ResidentVector::prepare_with_companion(
            device,
            measurements.max(shape),
            error,
            "pseudo_open_loop_residual_f32",
            Some(Companion::Before("pseudo_open_loop_measurements_f32")),
            |stream, _| {
                Ok(Buffers {
                    residual: DeviceBuffer::zeroed(stream, measurements)?,
                    shape: DeviceBuffer::zeroed(stream, shape)?,
                    interaction: parameter_buffer(
                        stream,
                        &column_major(plan.interaction_matrix(), measurements, shape),
                    )?,
                    reconstructor: parameter_buffer(
                        stream,
                        &column_major(plan.reconstructor(), error, measurements),
                    )?,
                    corrector_to_error: parameter_buffer(
                        stream,
                        &column_major(plan.corrector_to_error(), error, shape),
                    )?,
                    measurements: [
                        DeviceBuffer::zeroed(stream, measurements)?,
                        DeviceBuffer::zeroed(stream, measurements)?,
                    ],
                    residual_error_count: error,
                })
            },
        )?;
        Ok(Self {
            replay,
            plan: PublishedParameter::new(plan.clone()),
            metadata: None,
        })
    }

    /// Writable residual measurement address in the CUDA primary context.
    pub fn residual_measurements_device_address(&self) -> u64 {
        self.replay.prepared.buffers.residual.cu_deviceptr()
    }

    /// Writable exposure-associated shape address in the CUDA primary context.
    pub fn corrector_shape_device_address(&self) -> u64 {
        self.replay.prepared.buffers.shape.cu_deviceptr()
    }

    /// Upload a complete residual measurement vector.
    pub fn upload_residual_measurements(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.upload_operand(
            |buffers| &buffers.residual,
            values,
            Process::InputExtent {
                input: Input::ResidualMeasurements,
                expected: self.plan.adopted().measurement_count(),
                actual: values.len(),
            }
            .into(),
        )
    }

    /// Upload the corrector shape associated with the residual measurement acquisition.
    pub fn upload_corrector_shape(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.upload_operand(
            |buffers| &buffers.shape,
            values,
            Process::InputExtent {
                input: Input::CorrectorShape,
                expected: self.plan.adopted().corrector_shape_count(),
                actual: values.len(),
            }
            .into(),
        )
    }

    /// Replace one row-major calibration matrix after validating the complete plan.
    pub fn replace_matrix(
        &mut self,
        matrix: PseudoOpenLoopMatrix,
        values: &[f32],
    ) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let plan = self.plan.adopted();
        let buffers = &self.replay.prepared.buffers;
        let (next, target, rows, cols) = match matrix {
            PseudoOpenLoopMatrix::Interaction => (
                plan.with_interaction_matrix(values.into())?,
                &buffers.interaction,
                plan.measurement_count(),
                plan.corrector_shape_count(),
            ),
            PseudoOpenLoopMatrix::Reconstructor => (
                plan.with_reconstructor(values.into())?,
                &buffers.reconstructor,
                plan.residual_error_count(),
                plan.measurement_count(),
            ),
            PseudoOpenLoopMatrix::CorrectorToError => (
                plan.with_corrector_to_error(values.into())?,
                &buffers.corrector_to_error,
                plan.residual_error_count(),
                plan.corrector_shape_count(),
            ),
        };
        let transfer = write_parameter(target, &column_major(values, rows, cols));
        self.replay.faulted = matches!(transfer, Err(Error::Driver(_)));
        transfer?;
        self.plan.adopt(next);
        Ok(())
    }

    /// Borrow the adopted calibration.
    pub fn plan(&self) -> &PseudoOpenLoopReconstructionPlan<f32> {
        self.plan.adopted()
    }

    /// Borrow the calibration used for the last published results.
    pub fn published_plan(&self) -> Option<&PseudoOpenLoopReconstructionPlan<f32>> {
        self.plan.published()
    }

    /// Publish both outputs with the residual metadata supplied by the producer.
    /// Finish external writes before replay.
    pub fn process(
        &mut self,
        residual_metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        let result = self.replay.process(|status| {
            let error = match status {
                0..SHAPE_INPUT => Process::NonFiniteInput {
                    input: Input::ResidualMeasurements,
                    index: status as usize,
                },
                SHAPE_INPUT..CALCULATION => Process::NonFiniteInput {
                    input: Input::CorrectorShape,
                    index: (status - SHAPE_INPUT) as usize,
                },
                _ => {
                    let stage = match status - CALCULATION {
                        0 => PseudoOpenLoopStage::PredictedMeasurements,
                        1 => PseudoOpenLoopStage::PseudoOpenLoopMeasurements,
                        2 => PseudoOpenLoopStage::OpenLoopEstimate,
                        3 => PseudoOpenLoopStage::CorrectorInErrorCoordinates,
                        4 => PseudoOpenLoopStage::ResidualError,
                        _ => return None,
                    };
                    Process::NonFiniteCalculation { stage }
                }
            };
            Some(error.into())
        })?;
        self.plan.publish();
        self.metadata = residual_metadata;
        Ok(residual_metadata.map_or(result, AlgorithmProcessResult::complete_with_metadata))
    }

    /// Residual metadata associated with the last paired publication.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Read-only address of the last published pseudo-open-loop measurements.
    /// Finish external reads before replay or destruction.
    pub fn pseudo_open_loop_measurements_device_address(&self) -> Result<u64, Error> {
        let slot = self.replay.published_slot()?;
        Ok(self.replay.prepared.buffers.measurements[slot].cu_deviceptr())
    }

    /// Read-only address of the last published residual error.
    /// Finish external reads before replay or destruction.
    pub fn residual_error_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last published pseudo-open-loop measurements.
    pub fn download_pseudo_open_loop_measurements(
        &mut self,
        values: &mut [f32],
    ) -> Result<(), Error> {
        let error = Process::OutputExtent {
            output: Output::PseudoOpenLoopMeasurements,
            expected: self.plan.adopted().measurement_count(),
            actual: values.len(),
        };
        self.replay.download_port(
            |buffers, slot| &buffers.measurements[slot],
            values,
            error.into(),
        )
    }

    /// Download the last published residual error.
    pub fn download_residual_error(&mut self, values: &mut [f32]) -> Result<(), Error> {
        let error = Process::OutputExtent {
            output: Output::ResidualError,
            expected: self.plan.adopted().residual_error_count(),
            actual: values.len(),
        };
        self.replay.download_output(values, error.into())
    }
}
