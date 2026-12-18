//! Projection from a resident ordered vector and prepared reconstruction coefficients.
use super::{Arguments, Bindings, PublishedParameter, ResidentVector, kernel_slice, slice};
use crate::{
    Error,
    cublas::Blas,
    driver::{DeviceBuffer, Stream, parameter_buffer, write_parameter},
    gpu::DeviceMatrix,
    graph::{byte_extent, operations::THREADS},
};
use filtergraph_algorithms::{
    AlgorithmProcessResult, DenseVectorReconstructorPlan, GemvError, SampleMetadata,
    ScaledHalfCoefficients, StructuredF32Coefficients,
};
use std::sync::Arc;

#[cfg(feature = "cutile")]
mod feedback;

/// The fixed implementation selected during CUDA feedback preparation.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
#[non_exhaustive]
pub enum FeedbackKernel {
    /// Single-warp CUDA Oxide with fused validation.
    Oxide,
    /// cuTile with compiler-selected worker warps and a validation pass.
    #[cfg(feature = "cutile")]
    Tile,
    /// cuTile with a one-worker-warp hint and a validation pass.
    #[cfg(feature = "cutile")]
    TileOneWarp,
}

pub(super) struct ScaledHalfMatrix {
    pub(super) values: DeviceBuffer<u16>,
    pub(super) scales: DeviceBuffer<f32>,
}

fn half_bits(values: &ScaledHalfCoefficients<'_>) -> Vec<u16> {
    values.values.iter().map(|value| value.to_bits()).collect()
}

impl ScaledHalfMatrix {
    pub(super) fn new(
        stream: &Arc<Stream>,
        values: ScaledHalfCoefficients<'_>,
    ) -> Result<Self, Error> {
        Ok(Self {
            values: parameter_buffer(stream, &half_bits(&values))?,
            scales: parameter_buffer(stream, values.row_scales)?,
        })
    }

    pub(super) fn replace(&self, values: ScaledHalfCoefficients<'_>) -> Result<(), Error> {
        write_parameter(&self.scales, values.row_scales)?;
        write_parameter(&self.values, &half_bits(&values))
    }
}

enum StructuredMatrix {
    Uniform(DeviceBuffer<f32>),
    Diagonal(DeviceBuffer<f32>),
    Selection(DeviceBuffer<u32>),
}

fn columns_as_u32(columns: &[usize]) -> Vec<u32> {
    columns.iter().map(|&column| column as u32).collect()
}

impl StructuredMatrix {
    fn new(stream: &Arc<Stream>, values: StructuredF32Coefficients<'_>) -> Result<Self, Error> {
        use StructuredF32Coefficients as C;
        Ok(match values {
            C::Uniform(scale) => Self::Uniform(parameter_buffer(stream, &[scale])?),
            C::Diagonal(scales) => Self::Diagonal(parameter_buffer(stream, scales)?),
            C::Selection(columns) => {
                Self::Selection(parameter_buffer(stream, &columns_as_u32(columns))?)
            }
        })
    }

    fn replace(&self, values: StructuredF32Coefficients<'_>) -> Result<bool, Error> {
        use StructuredF32Coefficients as C;
        match (self, values) {
            (Self::Uniform(buffer), C::Uniform(scale)) => write_parameter(buffer, &[scale])?,
            (Self::Diagonal(buffer), C::Diagonal(scales)) => write_parameter(buffer, scales)?,
            (Self::Selection(buffer), C::Selection(columns)) => {
                write_parameter(buffer, &columns_as_u32(columns))?
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn slices(&self) -> [[u64; 2]; 2] {
        match self {
            Self::Uniform(scales) | Self::Diagonal(scales) => {
                [kernel_slice::<u32>(0, 0), slice(scales)]
            }
            Self::Selection(columns) => [slice(columns), kernel_slice::<f32>(0, 0)],
        }
    }
}

enum Coefficients<'a> {
    F32(&'a [f32]),
    WideF32(&'a [f32]),
    ScaledHalf(ScaledHalfCoefficients<'a>),
    Structured(StructuredF32Coefficients<'a>),
}

impl<'a> From<&'a DenseVectorReconstructorPlan> for Coefficients<'a> {
    fn from(plan: &'a DenseVectorReconstructorPlan) -> Self {
        if let Some(values) = plan.fp64_accumulation_coefficients() {
            Self::WideF32(values)
        } else if let Some(values) = plan.matrix() {
            Self::F32(values)
        } else if let Some(values) = plan.scaled_half_coefficients() {
            Self::ScaledHalf(values)
        } else {
            Self::Structured(
                plan.structured_coefficients()
                    .expect("every prepared matrix exposes its storage"),
            )
        }
    }
}

enum Matrix {
    F32 { blas: Blas, values: DeviceMatrix },
    WideF32(DeviceBuffer<f32>),
    ScaledHalf(ScaledHalfMatrix),
    Structured(StructuredMatrix),
}

impl Matrix {
    fn replace(&self, coefficients: Coefficients<'_>) -> Result<bool, Error> {
        match (self, coefficients) {
            (Self::F32 { values, .. }, Coefficients::F32(next)) => values.replace(next)?,
            (Self::WideF32(values), Coefficients::WideF32(next)) => write_parameter(values, next)?,
            (Self::ScaledHalf(values), Coefficients::ScaledHalf(next)) => values.replace(next)?,
            (Self::Structured(values), Coefficients::Structured(next)) => {
                return values.replace(next);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

struct Buffers {
    kernel: FeedbackKernel,
    matrix: Matrix,
    input: Arc<DeviceBuffer<f32>>,
}

impl Bindings for Buffers {
    fn warmup(&self, output: &DeviceBuffer<f32>) -> Result<(), Error> {
        #[cfg(feature = "cutile")]
        if self.kernel != FeedbackKernel::Oxide {
            return self.tile(self.input.stream(), slice(&self.input), slice(output), true);
        }
        if let Matrix::F32 { blas, values } = &self.matrix {
            values.multiply(blas, &self.input, output)?;
        }
        Ok(())
    }

    fn enqueue_before(
        &self,
        _: Option<u32>,
        _: usize,
        _: &Stream,
        output: &DeviceBuffer<f32>,
        _: &DeviceBuffer<u32>,
    ) -> Result<(), Error> {
        #[cfg(feature = "cutile")]
        if self.kernel != FeedbackKernel::Oxide {
            return self.tile(
                self.input.stream(),
                slice(&self.input),
                slice(output),
                false,
            );
        }
        self.warmup(output)
    }

    fn arguments(
        &self,
        _: usize,
        _: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let mut slices = vec![slice(self.input.as_ref())];
        match &self.matrix {
            Matrix::F32 { .. } => {}
            Matrix::WideF32(values) => {
                if self.kernel == FeedbackKernel::Oxide {
                    slices.push(slice(values));
                }
            }
            Matrix::ScaledHalf(matrix) => {
                slices.extend([slice(&matrix.values), slice(&matrix.scales)]);
            }
            Matrix::Structured(matrix) => {
                slices.extend(matrix.slices());
            }
        }
        slices.extend([slice(output), slice(status)]);
        Arguments {
            slices,
            scalars: vec![],
        }
    }
}

/// Device-resident ordered dense-vector, Shack–Hartmann or SCC reconstruction.
pub struct CudaDenseVectorReconstructor {
    replay: PublishedParameter<ResidentVector<Buffers>>,
    plan: DenseVectorReconstructorPlan,
    device: usize,
    metadata: Option<SampleMetadata>,
}

impl CudaDenseVectorReconstructor {
    /// Capture the CPU plan's validated coefficient storage and ordered input vector.
    pub fn new(device: usize, plan: &DenseVectorReconstructorPlan) -> Result<Self, Error> {
        #[cfg(feature = "cutile")]
        let kernel = feedback::select(device, plan)?;
        #[cfg(not(feature = "cutile"))]
        let kernel = FeedbackKernel::Oxide;
        Self::with_kernel(device, plan, kernel)
    }

    /// Return the chosen implementation for 32-part controller feedback.
    pub fn feedback_kernel(&self) -> Option<FeedbackKernel> {
        (self.plan.columns() != 2 && self.plan.fp64_accumulation_coefficients().is_some())
            .then(|| self.replay.adopted().prepared.buffers.kernel)
    }

    fn with_kernel(
        device: usize,
        plan: &DenseVectorReconstructorPlan,
        kernel: FeedbackKernel,
    ) -> Result<Self, Error> {
        let replay = Self::prepare(device, plan, None, kernel)?;
        Ok(Self {
            replay: PublishedParameter::new(replay),
            plan: plan.clone(),
            device,
            metadata: None,
        })
    }

    fn prepare(
        device: usize,
        plan: &DenseVectorReconstructorPlan,
        previous: Option<&ResidentVector<Buffers>>,
        selected: FeedbackKernel,
    ) -> Result<ResidentVector<Buffers>, Error> {
        if plan.requires_axis_order() {
            return Err(Error::Invalid(
                "interleaved I4Q input requires CudaPyramidReconstructor::differential",
            ));
        }
        let coefficients = Coefficients::from(plan);
        let (rows, columns) = (plan.rows(), plan.columns());
        let mut lanes = columns;
        let mut threads = THREADS;
        let kernel = match coefficients {
            Coefficients::F32(matrix) => {
                byte_extent::<f32>(matrix.len())?;
                "validate_dense_reconstruction_f32"
            }
            Coefficients::WideF32(_) if columns == 2 => "tip_tilt_to_actuators_f32",
            Coefficients::WideF32(_) if selected != FeedbackKernel::Oxide => {
                "validate_dense_reconstruction_f32"
            }
            Coefficients::WideF32(_) => {
                // Cover every input as well as one warp per output. Capture
                // checks the launch extent before any allocation.
                // One warp per block lets the GPU distribute short output
                // vectors across SMs while preserving the 32-lane sum.
                threads = 32;
                lanes = columns.max(rows.saturating_mul(threads as usize));
                "controller_feedback_f32"
            }
            Coefficients::ScaledHalf(_) => "dense_reconstruction_scaled_f16",
            Coefficients::Structured(_) => "structured_reconstruction_f32",
        };
        ResidentVector::capture(
            device,
            lanes,
            rows,
            (kernel, threads),
            None,
            previous.map(|p| Arc::clone(&p.prepared.stream)),
            |stream, _| {
                let matrix = match coefficients {
                    Coefficients::WideF32(values) => {
                        Matrix::WideF32(parameter_buffer(stream, values)?)
                    }
                    Coefficients::F32(values) => Matrix::F32 {
                        blas: Blas::new(stream)?,
                        values: DeviceMatrix::from_row_major(stream, rows, columns, values)?,
                    },
                    Coefficients::ScaledHalf(values) => {
                        Matrix::ScaledHalf(ScaledHalfMatrix::new(stream, values)?)
                    }
                    Coefficients::Structured(values) => {
                        Matrix::Structured(StructuredMatrix::new(stream, values)?)
                    }
                };
                let input = if let Some(previous) = previous {
                    Arc::clone(&previous.prepared.buffers.input)
                } else {
                    Arc::new(DeviceBuffer::zeroed(stream, columns)?)
                };
                Ok(Buffers {
                    matrix,
                    input,
                    kernel: selected,
                })
            },
        )
    }

    /// Writable device address of the ordered input, in the prepared primary context.
    /// Finish external writes before replay, host upload, calibration replacement or
    /// destruction. After a driver error, establish quiescence before reusing an address.
    pub fn input_device_address(&self) -> u64 {
        self.replay.adopted().prepared.buffers.input.cu_deviceptr()
    }

    /// Upload a complete ordered Float32 input vector.
    pub fn upload_input(&mut self, input: &[f32]) -> Result<(), Error> {
        self.replay.adopted_mut().upload_operand(
            |b| b.input.as_ref(),
            input,
            GemvError::InputExtent.into(),
        )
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
        let result = self.replay.adopted_mut().process(|rank| match rank {
            1 => Some(GemvError::NonFiniteInput.into()),
            2 => Some(GemvError::NonFiniteOutput.into()),
            _ => None,
        })?;
        self.replay.publish();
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
        self.replay.adopted().ensure_healthy()?;
        self.replay
            .published()
            .ok_or(Error::Invalid("no vector has been published"))?
            .output_device_address()
    }

    /// Download the last successful reconstruction in matrix row order.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.replay.adopted().ensure_healthy()?;
        self.replay
            .published_mut()
            .ok_or(Error::Invalid("no vector has been published"))?
            .download_output(output, GemvError::OutputExtent.into())
    }

    /// Adopt one finite row-major calibration in the configured coefficient storage.
    /// A storage representation change keeps the input address and last publication live.
    pub fn replace_reconstructor(&mut self, values: &[f32]) -> Result<(), Error> {
        let current = self.replay.adopted_mut();
        current.ensure_healthy()?;
        let next = self.plan.replace(values)?;
        let update = current
            .prepared
            .buffers
            .matrix
            .replace(Coefficients::from(&next));
        current.faulted = matches!(update, Err(Error::Driver(_)));
        if !update? {
            let replay = Self::prepare(
                self.device,
                &next,
                Some(current),
                current.prepared.buffers.kernel,
            );
            current.faulted = matches!(replay, Err(Error::Driver(_)));
            self.replay.adopt(replay?);
        }
        self.plan = next;
        Ok(())
    }

    /// Retain the adopted matrix and last publication. Reconstruction is stateless.
    pub fn reset(&mut self) {}
}

impl CudaDenseVectorReconstructor {
    pub(crate) fn group_publication_slot(&mut self) -> Option<&mut usize> {
        self.replay.adopted_mut().group_publication_slot()
    }

    pub(crate) fn accept_group_slot(&mut self, slot: usize) {
        self.replay.adopted_mut().accept_group_slot(slot);
        self.replay.publish();
        self.metadata = None;
    }

    pub(crate) fn group_matrix(&self) -> Option<&DeviceMatrix> {
        match &self.replay.adopted().prepared.buffers.matrix {
            Matrix::F32 { values, .. } => Some(values),
            _ => None,
        }
    }

    // Only the FP32 GEMV path has a separate validation kernel. Match
    // exact bits so even a subnormal off the diagonal disqualifies the mask.
    pub(crate) fn is_binary_diagonal_gemv(&self) -> bool {
        let n = self.plan.columns();
        self.group_matrix().is_some()
            && self.plan.rows() == n
            && self.plan.matrix().is_some_and(|matrix| {
                matrix.chunks_exact(n).enumerate().all(|(i, row)| {
                    row.iter().enumerate().all(|(j, value)| {
                        value.to_bits() == 0 || (i == j && value.to_bits() == 1f32.to_bits())
                    })
                })
            })
    }

    pub(crate) fn group_step(
        &self,
        phase: crate::group::Phase,
        blas_available: bool,
    ) -> Result<crate::group::Step<'_>, Error> {
        let replay = self.replay.adopted();
        let input = &replay.prepared.buffers.input;
        let mut step = replay.group_step(phase, input)?;
        if let Some(matrix) = self.group_matrix() {
            if !blas_available {
                return Err(Error::Invalid("missing group cuBLAS handle"));
            }
            step.gemv_before(0, matrix.buffer(), slice(input), step.outputs[0], true);
        }
        Ok(step)
    }
}
