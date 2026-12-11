//! Resident complete-frame reconstruction of pyramid image signals.
use std::sync::Arc;

use super::{Arguments, Bindings, ResidentVector, reconstruction::ScaledHalfMatrix, slice};
use crate::{
    Error,
    driver::{DeviceBuffer, Stream, kernel_slice, parameter_buffer, write_parameter},
    graph::byte_extent,
};
use filtergraph_algorithms::{
    AlgorithmProcessResult, DenseVectorReconstructorPlan, GemvError, PYRAMID_PUPIL_COUNT,
    PreparedGemv, PreparedGemvError, ScaledHalfCoefficients,
};

enum Plan {
    Differential(PreparedGemv<f32>),
    Pupil(DenseVectorReconstructorPlan),
}

enum Coefficients<'a> {
    F32(&'a [f32]),
    ScaledHalf(ScaledHalfCoefficients<'a>),
}

impl Plan {
    fn coefficients(&self) -> Result<Coefficients<'_>, Error> {
        match self {
            Self::Differential(plan) => Ok(Coefficients::F32(plan.matrix())),
            Self::Pupil(plan) => {
                if let Some(matrix) = plan.matrix() {
                    Ok(Coefficients::F32(matrix))
                } else if let Some(coefficient) = plan.scaled_half_coefficients() {
                    Ok(Coefficients::ScaledHalf(coefficient))
                } else {
                    Err(PreparedGemvError::InvalidCoefficientStorage.into())
                }
            }
        }
    }
}

enum Matrix {
    F32(DeviceBuffer<f32>),
    ScaledHalf(ScaledHalfMatrix),
}

pub(super) fn column_major(values: &[f32], rows: usize, columns: usize) -> Vec<f32> {
    let mut matrix = vec![0.; values.len()];
    for (i, output) in values.chunks_exact(columns).enumerate() {
        for (j, &value) in output.iter().enumerate() {
            matrix[j * rows + i] = value;
        }
    }
    matrix
}

impl Matrix {
    fn new(
        stream: &Arc<Stream>,
        coefficients: Coefficients<'_>,
        rows: usize,
        columns: usize,
    ) -> Result<Self, Error> {
        match coefficients {
            Coefficients::F32(values) => Ok(Self::F32(parameter_buffer(
                stream,
                &column_major(values, rows, columns),
            )?)),
            Coefficients::ScaledHalf(values) => {
                Ok(Self::ScaledHalf(ScaledHalfMatrix::new(stream, values)?))
            }
        }
    }

    fn replace(
        &self,
        coefficients: Coefficients<'_>,
        rows: usize,
        columns: usize,
    ) -> Result<(), Error> {
        match (self, coefficients) {
            (Self::F32(matrix), Coefficients::F32(values)) => {
                write_parameter(matrix, &column_major(values, rows, columns))
            }
            (Self::ScaledHalf(values), Coefficients::ScaledHalf(matrix)) => values.replace(matrix),
            _ => Err(PreparedGemvError::InvalidCoefficientStorage.into()),
        }
    }
}

struct Buffers {
    input: DeviceBuffer<f32>,
    matrix: Matrix,
    rows: u32,
    differential: bool,
}

impl Bindings for Buffers {
    fn arguments(
        &self,
        _slot: usize,
        _previous: Option<&DeviceBuffer<f32>>,
        output: &DeviceBuffer<f32>,
        status: &DeviceBuffer<u32>,
    ) -> Arguments {
        let input = if self.differential {
            kernel_slice::<[f32; 2]>(self.input.cu_deviceptr(), (self.input.len() / 2) as u64)
        } else {
            slice(&self.input)
        };
        match &self.matrix {
            Matrix::F32(matrix) => Arguments {
                slices: vec![input, slice(matrix), slice(output), slice(status)],
                scalars: vec![self.rows],
            },
            Matrix::ScaledHalf(matrix) => Arguments {
                slices: vec![
                    input,
                    slice(&matrix.values),
                    slice(&matrix.scales),
                    slice(output),
                    slice(status),
                ],
                scalars: Vec::new(),
            },
        }
    }
}

/// Prepared complete-frame pyramid reconstruction with resident calibration.
///
/// Accepted inputs follow either selected-coordinate X/Y pair order or
/// pupil-major selected-pixel order, according to the constructor.
pub struct CudaPyramidReconstructor {
    replay: ResidentVector<Buffers>,
    plan: Plan,
}

impl CudaPyramidReconstructor {
    /// Prepare the canonical X-then-Y coefficients for ordered X/Y signal pairs.
    pub fn differential(device: usize, plan: &PreparedGemv<f32>) -> Result<Self, Error> {
        if !plan.columns().is_multiple_of(2) {
            return Err(PreparedGemvError::MatrixExtent.into());
        }
        Self::prepare(
            device,
            plan.rows(),
            plan.columns(),
            Plan::Differential(plan.clone()),
        )
    }

    /// Prepare a pupil reconstructor with the CPU plan's selected coefficient storage.
    pub fn pupil(device: usize, plan: &DenseVectorReconstructorPlan) -> Result<Self, Error> {
        if !plan.columns().is_multiple_of(PYRAMID_PUPIL_COUNT) {
            return Err(PreparedGemvError::MatrixExtent.into());
        }
        Self::prepare(
            device,
            plan.rows(),
            plan.columns(),
            Plan::Pupil(plan.clone()),
        )
    }

    fn prepare(device: usize, rows: usize, columns: usize, plan: Plan) -> Result<Self, Error> {
        byte_extent::<f32>(
            rows.checked_mul(columns)
                .ok_or(PreparedGemvError::ExtentOverflow)?,
        )?;
        let coefficients = plan.coefficients()?;
        let differential = matches!(plan, Plan::Differential(_));
        let kernel = match (&coefficients, differential) {
            (Coefficients::F32(_), true) => "pyramid_reconstruction_f32",
            (Coefficients::F32(_), false) => "pyramid_pupil_reconstruction_f32",
            (Coefficients::ScaledHalf(_), _) => "dense_reconstruction_scaled_f16",
        };
        let replay = ResidentVector::prepare(device, columns, rows, kernel, |stream, _module| {
            Ok(Buffers {
                input: DeviceBuffer::zeroed(stream, columns)?,
                matrix: Matrix::new(stream, coefficients, rows, columns)?,
                rows: rows as u32,
                differential,
            })
        })?;
        Ok(Self { replay, plan })
    }

    /// Writable input address in the prepared CUDA primary context.
    ///
    /// Finish external writes before replay, host upload or destruction.
    pub fn input_device_address(&self) -> u64 {
        self.replay.prepared.buffers.input.cu_deviceptr()
    }

    /// Upload the complete signal or reconstruction pixels in the declared port order.
    pub fn upload_input(&mut self, input: &[f32]) -> Result<(), Error> {
        self.replay
            .upload_operand(|b| &b.input, input, GemvError::InputExtent.into())
    }

    /// Publish a reconstruction after validation of the input and result.
    pub fn process(&mut self) -> Result<AlgorithmProcessResult, Error> {
        self.replay.process(|rank| match rank {
            1 => Some(GemvError::NonFiniteInput.into()),
            2 => Some(GemvError::NonFiniteOutput.into()),
            _ => None,
        })
    }

    /// Read-only output address in the prepared CUDA primary context.
    ///
    /// Fetch the address after each successful replay and finish external reads
    /// before the next replay or destruction.
    pub fn output_device_address(&self) -> Result<u64, Error> {
        self.replay.output_device_address()
    }

    /// Download the last successful reconstruction.
    pub fn download_output(&mut self, output: &mut [f32]) -> Result<(), Error> {
        self.replay
            .download_output(output, GemvError::OutputExtent.into())
    }

    /// Replace the complete row-major calibration, retaining the storage format.
    pub fn replace_reconstructor(&mut self, values: &[f32]) -> Result<(), Error> {
        self.replay.ensure_healthy()?;
        let rows = self.replay.extent();
        let columns = self.replay.prepared.buffers.input.len();
        let next = match &self.plan {
            Plan::Differential(_) => {
                Plan::Differential(PreparedGemv::new(rows, columns, values.into())?)
            }
            Plan::Pupil(plan) => Plan::Pupil(plan.replace(values)?),
        };
        let update =
            self.replay
                .prepared
                .buffers
                .matrix
                .replace(next.coefficients()?, rows, columns);
        self.replay.faulted = matches!(update, Err(Error::Driver(_)));
        update?;
        self.plan = next;
        Ok(())
    }

    /// Stateless reset retains the calibration and last publication.
    pub fn reset(&mut self) {}
}

impl CudaPyramidReconstructor {
    pub(crate) fn group_publication_slot(&mut self) -> Option<&mut usize> {
        self.replay.group_publication_slot()
    }

    pub(crate) fn accept_group_slot(&mut self, slot: usize) {
        self.replay.accept_group_slot(slot);
    }

    pub(crate) fn group_matrix(&self) -> Option<&DeviceBuffer<f32>> {
        let Plan::Pupil(plan) = &self.plan else {
            return None;
        };
        let Matrix::F32(matrix) = &self.replay.prepared.buffers.matrix else {
            return None;
        };
        // Small products use the existing single kernel. Keep matrices with
        // out-of-range coefficients on the ordinary, ordered implementation.
        (matrix.len() >= 32_768
            && plan
                .matrix()?
                .iter()
                .all(|value| value.abs() <= crate::group::GEMV_OPERAND_BOUND))
        .then_some(matrix)
    }

    pub(crate) fn group_step(
        &self,
        phase: crate::group::Phase,
    ) -> Result<crate::group::Step<'_>, Error> {
        if !matches!(self.plan, Plan::Pupil(_)) {
            return Err(Error::Invalid("expected pupil-major reconstruction"));
        }
        self.replay
            .group_step(phase, &self.replay.prepared.buffers.input)
    }
}
