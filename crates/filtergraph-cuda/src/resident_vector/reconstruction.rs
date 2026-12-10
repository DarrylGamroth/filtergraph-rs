//! FP32 projection from a resident ordered vector and reconstructor.
use super::{Arguments, Bindings, ResidentVector, slice};
use crate::{
    Error,
    cublas::Blas,
    driver::{DeviceBuffer, Stream},
    gpu::DeviceMatrix,
    graph::byte_extent,
};
use filtergraph_algorithms::{
    AlgorithmOperationPlan, AlgorithmProcessResult, DenseVectorReconstructorPlan, GemvError,
    PreparedGemvError, SampleMetadata,
};

struct Buffers {
    blas: Blas,
    matrix: DeviceMatrix,
    input: DeviceBuffer<f32>,
}

impl Bindings for Buffers {
    fn warmup(&self, output: &DeviceBuffer<f32>) -> Result<(), Error> {
        self.matrix.multiply(&self.blas, &self.input, output)
    }

    fn enqueue_before(
        &self,
        _: usize,
        _: &Stream,
        output: &DeviceBuffer<f32>,
        _: &DeviceBuffer<u32>,
    ) -> Result<(), Error> {
        self.warmup(output)
    }

    fn arguments(
        &self,
        _slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        Arguments {
            slices: vec![slice(&self.input), slice(output), slice(status)],
            scalars: vec![],
        }
    }
}

/// Device-resident FP32 dense-vector or SCC selected-pixel reconstruction.
pub struct CudaDenseVectorReconstructor {
    replay: ResidentVector<Buffers>,
    metadata: Option<SampleMetadata>,
}

impl CudaDenseVectorReconstructor {
    /// Capture a prepared, uncompressed FP32 matrix with one column per ordered input.
    pub fn new(device: usize, plan: &DenseVectorReconstructorPlan) -> Result<Self, Error> {
        let AlgorithmOperationPlan::DenseF32(matrix) = plan.into() else {
            return Err(PreparedGemvError::InvalidCoefficientStorage.into());
        };
        byte_extent::<f32>(matrix.matrix().len())?;
        let replay = ResidentVector::prepare(
            device,
            matrix.columns(),
            matrix.rows(),
            "validate_dense_reconstruction_f32",
            |stream, _| {
                Ok(Buffers {
                    blas: Blas::new(stream)?,
                    matrix: DeviceMatrix::new(stream, matrix)?,
                    input: DeviceBuffer::zeroed(stream, matrix.columns())?,
                })
            },
        )?;
        Ok(Self {
            replay,
            metadata: None,
        })
    }

    /// Writable device address of the ordered input, in the prepared primary context.
    /// Finish external writes before replay, host upload or destruction. After a
    /// driver error, establish quiescence before reusing an address from this graph.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.input.cu_deviceptr()
    }

    /// Upload a complete ordered Float32 input vector.
    pub fn upload_input(&mut self, input: &[f32]) -> Result<(), Error> {
        self.replay
            .upload_operand(|b| &b.input, input, GemvError::InputExtent.into())
    }

    /// Validate the input and calculated output before publishing the projection.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.process_with_metadata(None)
    }

    /// Publish the same sample metadata as the ordered input on successful reconstruction.
    pub fn process_with_metadata(
        &mut self,
        metadata: Option<SampleMetadata>,
    ) -> Result<AlgorithmProcessResult, Error> {
        let result = self.replay.process(|rank| match rank {
            1 => Some(GemvError::NonFiniteInput.into()),
            2 => Some(GemvError::NonFiniteOutput.into()),
            _ => None,
        })?;
        self.metadata = metadata;
        Ok(metadata.map_or(result, AlgorithmProcessResult::complete_with_metadata))
    }

    /// Metadata of the currently published reconstruction when supplied by the producer.
    pub fn published_metadata(&self) -> Option<SampleMetadata> {
        self.metadata
    }

    /// Read-only address of the last successful projection, in the primary context.
    /// Fetch after successful replay and finish reads before replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last successful reconstruction in matrix row order.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(output, GemvError::OutputExtent.into())
    }

    /// Adopt one finite, row-major FP32 reconstructor without changing its shape.
    pub fn replace_reconstructor(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let update = self.replay.prepared.buffers.matrix.replace(values);
        self.replay.faulted = matches!(update, Err(Error::Driver(_)));
        update
    }

    /// Retain the adopted matrix and last publication. Reconstruction is stateless.
    pub fn reset(&mut self) {}
}
