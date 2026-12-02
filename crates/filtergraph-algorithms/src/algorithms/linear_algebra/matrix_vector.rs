//! Prepared row-major GEMV for Rust callers.

use alloc::sync::Arc;
use core::fmt;

use crate::MatrixElement;

use super::gemv::multiply_row_major;

/// Invalid prepared GEMV operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PreparedGemvError {
    /// Matrix rows and columns must both be nonzero.
    EmptyDimension,
    /// The matrix extent overflowed addressable storage.
    ExtentOverflow,
    /// The matrix does not contain `rows * columns` coefficients.
    MatrixExtent,
    /// The requested coefficient storage is unsupported.
    InvalidCoefficientStorage,
    /// A matrix coefficient is not finite.
    NonFiniteMatrix,
}

impl fmt::Display for PreparedGemvError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyDimension => formatter.write_str("matrix dimensions must be nonzero"),
            Self::ExtentOverflow => formatter.write_str("matrix extent overflow"),
            Self::MatrixExtent => formatter.write_str("matrix extent is invalid"),
            Self::InvalidCoefficientStorage => {
                formatter.write_str("unsupported coefficient storage for this reconstructor")
            }
            Self::NonFiniteMatrix => formatter.write_str("matrix coefficients must be finite"),
        }
    }
}

impl core::error::Error for PreparedGemvError {}

/// Invalid GEMV input, output, or result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GemvError {
    /// The input vector length does not match the matrix columns.
    InputExtent,
    /// The output vector length does not match the matrix rows.
    OutputExtent,
    /// An input value is not finite.
    NonFiniteInput,
    /// The multiplication produced a non-finite result.
    NonFiniteOutput,
}

impl fmt::Display for GemvError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputExtent => formatter.write_str("matrix-vector input extent is invalid"),
            Self::OutputExtent => formatter.write_str("matrix-vector output extent is invalid"),
            Self::NonFiniteInput => formatter.write_str("matrix-vector input must be finite"),
            Self::NonFiniteOutput => {
                formatter.write_str("matrix-vector multiplication produced a non-finite value")
            }
        }
    }
}

impl core::error::Error for GemvError {}

/// Prepared direct operation `y = A*x` for a row-major matrix `A`.
///
/// Rust has no standard matrix-vector multiplication operator or `mul!`
/// equivalent. This value retains the validated matrix and selects the
/// precision-specific execution boundary without turning the primitive into an
/// [`crate::AlgorithmPlan`]. Scientific reconstruction and projection plans
/// call this primitive while retaining their own operation contracts.
#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "experimental-simd-gemv"), derive(PartialEq))]
pub struct PreparedGemv<T> {
    #[cfg(feature = "blas")]
    pupil_rows: Option<PupilRows>,
    #[cfg(feature = "experimental-simd-gemv")]
    pupil_simd_input_limit: Option<f32>,
    rows: usize,
    columns: usize,
    matrix: Arc<[T]>,
}

// Equality follows the released plan, irrespective of an experimental
// kernel being available when the pupil declaration was prepared.
#[cfg(feature = "experimental-simd-gemv")]
impl<T: PartialEq> PartialEq for PreparedGemv<T> {
    fn eq(&self, other: &Self) -> bool {
        self.rows == other.rows
            && self.columns == other.columns
            && self.pupil_rows == other.pupil_rows
            && self.matrix == other.matrix
    }
}

impl<T> PreparedGemv<T>
where
    T: MatrixElement,
{
    /// Validates and retains a prepared row-major matrix.
    pub fn new(rows: usize, columns: usize, matrix: Arc<[T]>) -> Result<Self, PreparedGemvError> {
        if rows == 0 || columns == 0 {
            return Err(PreparedGemvError::EmptyDimension);
        }
        let elements = rows
            .checked_mul(columns)
            .ok_or(PreparedGemvError::ExtentOverflow)?;
        if matrix.len() != elements {
            return Err(PreparedGemvError::MatrixExtent);
        }
        if matrix.iter().any(|value| !value.is_finite()) {
            return Err(PreparedGemvError::NonFiniteMatrix);
        }
        Ok(Self {
            #[cfg(feature = "blas")]
            pupil_rows: None,
            #[cfg(feature = "experimental-simd-gemv")]
            pupil_simd_input_limit: None,
            rows,
            columns,
            matrix,
        })
    }

    /// Returns the matrix row count and output-vector length.
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the matrix column count and input-vector length.
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Returns the prepared row-major matrix coefficients.
    pub fn matrix(&self) -> &[T] {
        &self.matrix
    }

    /// Multiplies the prepared matrix by `input` into caller-owned `output`.
    pub fn multiply(&self, output: &mut [T], input: &[T]) -> Result<(), GemvError> {
        self.multiply_with(output, input, |output, input| {
            multiply_row_major(&self.matrix, self.rows, self.columns, input, output);
        })
    }

    pub(super) fn multiply_with(
        &self,
        output: &mut [T],
        input: &[T],
        multiply: impl FnOnce(&mut [T], &[T]),
    ) -> Result<(), GemvError> {
        validate_vectors(self.rows, self.columns, output, input)?;
        multiply(output, input);
        validate_result(output)
    }
}

pub(super) fn validate_vectors<T: MatrixElement>(
    rows: usize,
    columns: usize,
    output: &[T],
    input: &[T],
) -> Result<(), GemvError> {
    if input.len() != columns {
        return Err(GemvError::InputExtent);
    }
    if output.len() != rows {
        return Err(GemvError::OutputExtent);
    }
    if input.iter().any(|value| !value.is_finite()) {
        return Err(GemvError::NonFiniteInput);
    }
    Ok(())
}

pub(super) fn validate_result<T: MatrixElement>(output: &[T]) -> Result<(), GemvError> {
    if output.iter().any(|value| !value.is_finite()) {
        return Err(GemvError::NonFiniteOutput);
    }
    Ok(())
}

#[cfg(feature = "blas")]
#[derive(Clone, Debug, PartialEq)]
struct PupilRows {
    rows: core::ops::Range<usize>,
    input_limit: f32,
}

#[cfg(feature = "blas")]
pub(super) fn max_abs_row_sum(matrix: &[f32], columns: usize) -> f64 {
    matrix
        .chunks_exact(columns)
        .map(|row| row.iter().map(|value| f64::from(value.abs())).sum::<f64>())
        .fold(0.0, f64::max)
}

/// The canonical matrix already stores each pupil reconstructor row contiguously.
#[derive(Clone, Debug)]
pub(super) struct RowMajorPupil {
    dense: PreparedGemv<f32>,
    #[cfg(feature = "blas")]
    input_limit: Option<f32>,
}

impl RowMajorPupil {
    pub(super) fn new(
        rows: usize,
        columns: usize,
        matrix: Arc<[f32]>,
    ) -> Result<Self, PreparedGemvError> {
        let dense = PreparedGemv::new(rows, columns, matrix)?;
        Ok(Self {
            #[cfg(feature = "blas")]
            input_limit: Self::input_limit(dense.matrix(), columns),
            dense,
        })
    }

    // Bound the sum of the forward errors of the ordinary and blocked FP32 products.
    // Round down to leave room for conversion of the limit to FP32, as in Julia.
    #[cfg(feature = "blas")]
    fn input_limit(matrix: &[f32], columns: usize) -> Option<f32> {
        let rounding = columns as f64 * f64::from(f32::EPSILON);
        if rounding >= 1.0 || !filtergraph_blas::sgemv_default_float_mode() {
            return None;
        }
        let gamma = rounding / (1.0 - rounding);
        let row_bound = max_abs_row_sum(matrix, columns);
        Some(((1.0e-7 / (2.0 * gamma * row_bound)) as f32).next_down())
    }

    pub(super) fn multiply(&self, output: &mut [f32], input: &[f32]) -> Result<(), GemvError> {
        #[cfg(feature = "blas")]
        if let Some(limit) = self.input_limit
            && filtergraph_blas::sgemv_default_float_mode()
            && input.len() == self.dense.columns()
            && output.len() == self.dense.rows()
            && input.iter().all(|x| x.abs() <= limit)
        {
            // The finite limit also excludes NaN and infinity before any output write.
            filtergraph_blas::row_major_sgemv(self.dense.matrix(), input, output);
            return validate_result(output);
        }
        self.dense.multiply(output, input)
    }
}

#[cfg(feature = "experimental-simd-gemv")]
fn pupil_simd_input_limit(matrix: &[f32], columns: usize) -> f32 {
    let row_bound = max_abs_row_sum(matrix, columns);
    if row_bound == 0.0 {
        return f32::MAX;
    }
    // For either reduction, at most 2n rounded Float32 operations bound
    // the absolute forward error by gamma(2n) times the absolute dot
    // product bound, plus an allowance for gradual underflow. Budget half
    // of the 2e-6 absolute pupil parity tolerance for the difference
    // between the two reductions. The remainder covers underflow and
    // rounding of this bound. The same bound keeps all partial sums far
    // inside the finite Float32 range regardless of cancellation.
    let rounding = columns as f64 * f64::from(f32::EPSILON);
    let gamma = rounding / (1.0 - rounding);
    (1.0e-6 / (2.0 * gamma * row_bound)).min(f64::from(f32::MAX)) as f32
}

impl PreparedGemv<f32> {
    pub(crate) fn new_pupil(
        rows: usize,
        columns: usize,
        matrix: Arc<[f32]>,
    ) -> Result<Self, PreparedGemvError> {
        let plan = Self::new(rows, columns, matrix)?;
        #[cfg(feature = "blas")]
        let plan = {
            let mut plan = plan;
            plan.pupil_rows = plan.active_pupil_rows();
            // In particular, widening a subnormal coefficient must preserve it.
            #[cfg(feature = "experimental-simd-gemv")]
            if filtergraph_blas::pupil_sgemv_kernel(rows, columns).is_some()
                && filtergraph_blas::sgemv_default_float_mode()
            {
                plan.pupil_simd_input_limit = Some(pupil_simd_input_limit(&plan.matrix, columns));
            }
            plan
        };
        Ok(plan)
    }

    #[cfg(feature = "blas")]
    fn active_pupil_rows(&self) -> Option<PupilRows> {
        if !(128..=512).contains(&self.rows)
            || self.matrix.len() < 1 << 18
            || !filtergraph_blas::supports_sgemv_dimensions(self.rows, self.columns)
        {
            return None;
        }

        // Leave signed zero coefficients in the evaluated rows.
        let mut active = self
            .matrix
            .chunks_exact(self.columns)
            .enumerate()
            .filter(|(_, row)| row.iter().any(|value| value.to_bits() != 0));
        let (first, _) = active.next()?;
        let last = active.next_back().map_or(first, |(row, _)| row);
        // Keep groups of eight whole so the dispatched kernel need not move
        // active rows from a full group into its scalar tail.
        let rows = (first / 8 * 8)..(last + 1).next_multiple_of(8).min(self.rows);
        if rows.len() > self.rows / 2 {
            return None;
        }

        let row_bound = max_abs_row_sum(
            &self.matrix[rows.start * self.columns..rows.end * self.columns],
            self.columns,
        )
        .max(1.0);
        let rounding = self.columns as f64 * f64::from(f32::EPSILON);
        let input_limit = (f64::from(f32::MAX) / 8.0 / row_bound * (1.0 - rounding)) as f32;
        Some(PupilRows { rows, input_limit })
    }

    pub(crate) fn multiply_pupil(
        &self,
        output: &mut [f32],
        input: &[f32],
    ) -> Result<(), GemvError> {
        self.multiply_with(output, input, |output, input| {
            #[cfg(feature = "experimental-simd-gemv")]
            if let Some(input_limit) = self.pupil_simd_input_limit
                && let Some(kernel) = filtergraph_blas::pupil_sgemv_kernel(self.rows, self.columns)
                && filtergraph_blas::sgemv_default_float_mode()
                && input.iter().all(|value| value.abs() <= input_limit)
            {
                kernel(&self.matrix, input, output);
                return;
            }
            #[cfg(feature = "blas")]
            if let Some(active) = &self.pupil_rows
                && filtergraph_blas::sgemv_default_float_mode()
                && input.iter().all(|value| value.abs() <= active.input_limit)
            {
                let rows = active.rows.clone();
                output[..rows.start].fill(0.0);
                output[rows.end..].fill(0.0);
                let coefficients = &self.matrix[rows.start * self.columns..rows.end * self.columns];
                multiply_row_major(
                    coefficients,
                    rows.len(),
                    self.columns,
                    input,
                    &mut output[rows],
                );
                return;
            }
            multiply_row_major(&self.matrix, self.rows, self.columns, input, output);
        })
    }
}

#[cfg(all(test, feature = "blas"))]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn row_major_pupil_bounds_blocked_rows_and_column_remainders() {
        if !filtergraph_blas::sgemv_default_float_mode() {
            return;
        }
        // The 5 x 20 calibration and pupil-major pixels used in Julia's tail test.
        let (rows, columns) = (5, 20);
        let matrix: Arc<[f32]> = (1..=rows)
            .flat_map(|row| (1..=columns).map(move |col| ((row * 13 + col * 7) % 37) as f32 - 18.0))
            .collect();
        let pupil = RowMajorPupil::new(rows, columns, matrix.clone()).unwrap();
        let limit = pupil.input_limit.unwrap();
        let mut input: alloc::vec::Vec<_> = (0..4)
            .flat_map(|p| (0..5).map(move |pixel| (((4 * pixel + p + 1) % 11) as f32 - 5.0) * 1e-9))
            .collect();
        let mut actual = [f32::NAN; 5];
        let mut expected = actual;
        assert!(input.iter().all(|x| x.abs() < limit));
        pupil.multiply(&mut actual, &input).unwrap();
        for (row, &value) in matrix.chunks_exact(columns).zip(&actual) {
            let exact: f64 = row
                .iter()
                .zip(&input)
                .map(|(&a, &x)| f64::from(a) * f64::from(x))
                .sum();
            assert!((f64::from(value) - exact).abs() < 1e-12);
        }

        input[columns - 1] = limit;
        filtergraph_blas::row_major_sgemv(&matrix, &input, &mut expected);
        pupil.multiply(&mut actual, &input).unwrap();
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        input[columns - 1] = limit.next_up();
        pupil.dense.multiply(&mut expected, &input).unwrap();
        pupil.multiply(&mut actual, &input).unwrap();
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
        input.fill(f32::MAX);
        assert_eq!(
            pupil.multiply(&mut actual, &input),
            Err(GemvError::NonFiniteOutput)
        );
        assert_eq!(RowMajorPupil::input_limit(&[0.0; 4], 4), Some(f32::MAX));
        assert_eq!(RowMajorPupil::input_limit(&[], 1 << 23), None);
    }

    #[test]
    fn pupil_span_reuses_dense_coefficients_and_preserves_rejection() {
        let (rows, columns) = (128, 2048);
        let mut matrix = vec![0.0; rows * columns];
        matrix[3 * columns..32 * columns].fill(2.0);
        let plan = PreparedGemv::new_pupil(rows, columns, Arc::from(matrix.clone())).unwrap();
        assert_eq!(plan.pupil_rows.as_ref().unwrap().rows, 0..32);
        let mut output = vec![f32::NAN; rows];
        let mut input = vec![1.0; columns];
        plan.multiply_pupil(&mut output, &input).unwrap();
        assert!(output[3..32].iter().all(|&value| value == 4096.0));
        assert!(
            output[..3]
                .iter()
                .chain(&output[32..])
                .all(|value| value.to_bits() == 0)
        );
        input[0] = f32::NAN;
        assert_eq!(
            plan.multiply_pupil(&mut output, &input),
            Err(GemvError::NonFiniteInput)
        );
        input[0] = f32::MAX;
        assert_eq!(
            plan.multiply_pupil(&mut output, &input),
            Err(GemvError::NonFiniteOutput)
        );

        matrix[(rows - 1) * columns] = -0.0;
        let replacement = PreparedGemv::new_pupil(rows, columns, Arc::from(matrix)).unwrap();
        assert!(replacement.pupil_rows.is_none());
    }
}
