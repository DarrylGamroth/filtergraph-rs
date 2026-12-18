use super::super::scaled_half::ScaledHalf;
use crate::{MatrixElement, PreparedGemv, PreparedGemvError, accumulate_columns, pack_columns};
use alloc::sync::Arc;

/// Column products used by indexed reconstruction, after bounds and coverage validation.
pub trait ColumnProduct {
    type Element: MatrixElement;
    fn accumulate(
        &self,
        measurements: &[Self::Element],
        columns: &[u32],
        output: &mut [Self::Element],
        first_output: usize,
    );
}

/// Dense native storage retains the canonical matrix for its public accessor.
#[derive(Clone, Debug)]
pub struct DenseColumns<T> {
    pub(super) reconstructor: PreparedGemv<T>,
    by_column: Arc<[T]>,
}
impl<T: MatrixElement> DenseColumns<T> {
    pub(super) fn new(reconstructor: PreparedGemv<T>) -> Self {
        let by_column = pack_columns(&reconstructor, 0..reconstructor.columns());
        Self {
            reconstructor,
            by_column,
        }
    }
}
impl<T: MatrixElement> ColumnProduct for DenseColumns<T> {
    type Element = T;
    fn accumulate(
        &self,
        measurements: &[T],
        columns: &[u32],
        output: &mut [T],
        first_output: usize,
    ) {
        let rows = self.reconstructor.rows();
        let last_output = first_output + output.len();
        accumulate_columns(output, columns.len(), |index| {
            let start = columns[index] as usize * rows;
            (
                measurements[index],
                self.by_column[start + first_output..start + last_output]
                    .iter()
                    .copied(),
            )
        });
    }
}

/// Storage chosen once at graph preparation.
#[derive(Clone, Debug)]
pub enum StoredColumns {
    Dense(DenseColumns<f32>),
    ScaledHalf(ScaledHalf),
}

/// Prepared matrix coefficients in canonical column-major order.
pub enum IndexedCoefficients<'a> {
    /// Full-precision coefficients.
    Fp32(&'a [f32]),
    /// Binary16 coefficients, each multiplied by the corresponding output row's scale.
    ScaledHalf {
        /// Column-major binary16 values.
        values: &'a [half::f16],
        /// One multiplier per reconstructed coordinate.
        row_scales: &'a [f32],
    },
}

impl StoredColumns {
    pub(super) fn view(&self) -> IndexedCoefficients<'_> {
        match self {
            Self::Dense(m) => IndexedCoefficients::Fp32(&m.by_column),
            Self::ScaledHalf(m) => {
                let (values, row_scales) = m.coefficients();
                IndexedCoefficients::ScaledHalf { values, row_scales }
            }
        }
    }
    pub(super) fn dense(
        rows: usize,
        columns: usize,
        matrix: Arc<[f32]>,
    ) -> Result<Self, PreparedGemvError> {
        Ok(Self::Dense(DenseColumns::new(PreparedGemv::new(
            rows, columns, matrix,
        )?)))
    }
    pub(super) fn scaled(
        rows: usize,
        columns: usize,
        matrix: &[f32],
    ) -> Result<Self, PreparedGemvError> {
        Ok(Self::ScaledHalf(ScaledHalf::new(rows, columns, matrix)?))
    }
    pub(super) fn replace(
        &self,
        rows: usize,
        columns: usize,
        matrix: &[f32],
    ) -> Result<Self, PreparedGemvError> {
        match self {
            Self::Dense(_) => Self::dense(rows, columns, matrix.into()),
            Self::ScaledHalf(_) => Self::scaled(rows, columns, matrix),
        }
    }
}

impl ColumnProduct for StoredColumns {
    type Element = f32;
    fn accumulate(
        &self,
        measurements: &[f32],
        columns: &[u32],
        output: &mut [f32],
        first_output: usize,
    ) {
        match self {
            Self::Dense(dense) => dense.accumulate(measurements, columns, output, first_output),
            Self::ScaledHalf(matrix) => {
                for (&measurement, &column) in measurements.iter().zip(columns) {
                    matrix.accumulate_column(column as usize, first_output, measurement, output);
                }
            }
        }
    }
}
