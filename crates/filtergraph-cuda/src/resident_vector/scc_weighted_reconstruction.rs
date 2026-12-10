//! Captured matrix-free SCC reconstruction with per-sample measurement weights.
use super::{Arguments, Bindings, Companion, ResidentVector, kernel_slice, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, parameter_buffer, write_parameter},
};
use filtergraph_algorithms::{
    AlgorithmProcessResult, SampleMetadata,
    SccWeightedRegularizedReconstructionError as SampleError,
    SccWeightedRegularizedReconstructionPlan as Plan,
};

struct Buffers {
    measurements: DeviceBuffer<f32>,
    weights: DeviceBuffer<f32>,
    interaction: DeviceBuffer<f32>,
    penalty: DeviceBuffer<f32>,
    iterations: DeviceBuffer<u64>,
    controller: DeviceBuffer<f32>,
    measurement_product: DeviceBuffer<f32>,
    regularization_product: DeviceBuffer<f32>,
    scalars: DeviceBuffer<f32>,
    regularization: f32,
    relative_tolerance: f32,
    minimum_diagonal: f32,
    n: usize,
}

impl Bindings for Buffers {
    fn companion_arguments(
        &self,
        _: usize,
        _: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                slice(&self.measurements),
                slice(&self.weights),
                slice(&self.interaction),
                slice(&self.penalty),
                slice(&self.iterations),
                slice(&self.controller),
                slice(&self.measurement_product),
                slice(&self.regularization_product),
                slice(&self.scalars),
                slice(status),
            ],
            scalars: vec![
                self.regularization.to_bits(),
                self.relative_tolerance.to_bits(),
                self.minimum_diagonal.to_bits(),
            ],
        }
    }

    fn arguments(
        &self,
        _: usize,
        _: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![
                kernel_slice::<f32>(self.controller.cu_deviceptr(), self.n as u64),
                slice(&self.scalars),
                slice(output),
                slice(status),
            ],
            scalars: vec![],
        }
    }
}

/// Resident bounded PCG reconstruction with dynamic measurement weights.
pub struct CudaSccWeightedRegularizedReconstructor {
    replay: ResidentVector<Buffers>,
    plan: Plan,
    metadata: Option<SampleMetadata>,
}

impl CudaSccWeightedRegularizedReconstructor {
    /// Capture the ordered FP32 solve and allocate disposable workspace.
    pub fn new(device: usize, plan: &Plan) -> Result<Self, Error> {
        let m = plan.measurement_count();
        let n = plan.controller_count();
        let l = plan.regularization_count();
        let replay = ResidentVector::prepare_with_companion(
            device,
            m,
            n,
            "scc_publish_weighted_reconstruction_f32",
            Some(Companion::Before("scc_weighted_pcg_f32")),
            |stream, _| {
                Ok(Buffers {
                    measurements: DeviceBuffer::zeroed(stream, m)?,
                    weights: DeviceBuffer::zeroed(stream, m)?,
                    interaction: parameter_buffer(stream, plan.interaction_matrix())?,
                    penalty: parameter_buffer(stream, plan.regularization_operator())?,
                    iterations: parameter_buffer(stream, &[plan.iterations() as u64])?,
                    controller: DeviceBuffer::zeroed(stream, 7 * n)?,
                    measurement_product: DeviceBuffer::zeroed(stream, m)?,
                    regularization_product: DeviceBuffer::zeroed(stream, l)?,
                    scalars: DeviceBuffer::zeroed(stream, 3)?,
                    regularization: plan.regularization(),
                    relative_tolerance: plan.relative_tolerance(),
                    minimum_diagonal: plan.minimum_diagonal(),
                    n,
                })
            },
        )?;
        Ok(Self {
            replay,
            plan: plan.clone(),
            metadata: None,
        })
    }

    /// Writable primary-context address of the FP32 measurements.
    /// Finish device writes before replay, host upload or destruction. Establish
    /// device quiescence after a driver error before reusing any graph address.
    pub fn measurements_device_address(&self) -> u64 {
        self.replay.prepared.buffers.measurements.cu_deviceptr()
    }

    /// Writable primary-context address of the per-measurement FP32 weights.
    pub fn weights_device_address(&self) -> u64 {
        self.replay.prepared.buffers.weights.cu_deviceptr()
    }

    /// Upload complete input vectors. Zero-weight measurements may be nonfinite.
    pub fn upload_inputs(&mut self, measurements: &[f32], weights: &[f32]) -> Result<(), Error> {
        let m = self.plan.measurement_count();
        if measurements.len() != m || weights.len() != m {
            return Err(SampleError::DimensionMismatch.into());
        }
        self.replay.upload_operand(
            |b| &b.measurements,
            measurements,
            SampleError::DimensionMismatch.into(),
        )?;
        self.replay.upload_operand(
            |b| &b.weights,
            weights,
            SampleError::DimensionMismatch.into(),
        )
    }

    /// Publish the controller residual-error vector only on a converged finite solve.
    pub fn process(
        &mut self,
        measurement_metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        let result = self.replay.process(|rank| {
            let error = match rank {
                1 => SampleError::InvalidWeight,
                2 => SampleError::InvalidMeasurement,
                3 => SampleError::SingularSystem,
                4 => SampleError::NotConverged,
                _ => return None,
            };
            Some(error.into())
        })?;
        self.metadata = measurement_metadata;
        Ok(measurement_metadata.map_or(result, AlgorithmProcessResult::complete_with_metadata))
    }

    /// Metadata of the last successful publication when supplied by the producer.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Read-only primary-context address of the last published controller residual error.
    /// Refresh after each success and finish reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last published controller residual-error vector.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(output, SampleError::DimensionMismatch.into())
    }

    /// Adopt finite replacement coefficients at the prepared interaction-matrix extent.
    pub fn replace_interaction_matrix(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_interaction_matrix(values)?;
        let result = write_parameter(
            &self.replay.prepared.buffers.interaction,
            next.interaction_matrix(),
        );
        self.adopt(next, result)
    }

    /// Adopt finite replacement coefficients at the prepared regularization-operator extent.
    pub fn replace_regularization_operator(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let next = self.plan.with_regularization_operator(values)?;
        let result = write_parameter(
            &self.replay.prepared.buffers.penalty,
            next.regularization_operator(),
        );
        self.adopt(next, result)
    }

    fn adopt(&mut self, next: Plan, result: Result<(), Error>) -> Result<(), Error> {
        self.replay.faulted = matches!(result, Err(Error::Driver(_)));
        result?;
        self.plan = next;
        Ok(())
    }

    /// Retain calibration and publication. Each solve initializes its own workspace.
    pub fn reset(&mut self) {}
}
