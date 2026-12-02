use alloc::{sync::Arc, vec::Vec};

#[derive(Clone, Debug)]
pub(super) enum Structured {
    Uniform(f32),
    Diagonal(Arc<[f32]>),
    Selection(Arc<[usize]>),
}

impl Structured {
    pub(super) fn prepare(rows: usize, columns: usize, matrix: &[f32]) -> Option<Self> {
        if rows == 0 || columns == 0 || rows.checked_mul(columns) != Some(matrix.len()) {
            return None;
        }
        if rows == columns
            && matrix
                .chunks_exact(columns)
                .enumerate()
                .all(|(row, values)| {
                    values.iter().enumerate().all(|(column, value)| {
                        if row == column {
                            value.is_finite()
                        } else {
                            value.to_bits() == 0
                        }
                    })
                })
        {
            let diagonal = matrix.iter().step_by(columns + 1).copied();
            let first = matrix[0];
            if diagonal
                .clone()
                .all(|value| value.to_bits() == first.to_bits())
            {
                return Some(Self::Uniform(first));
            }
            return Some(Self::Diagonal(diagonal.collect::<Vec<_>>().into()));
        }

        // One exact +1 per output, with arbitrary order and repeated inputs.
        // Inspect bits so negative zero and subnormal values cannot be skipped.
        matrix
            .chunks_exact(columns)
            .map(|values| {
                let mut nonzero = values
                    .iter()
                    .enumerate()
                    .filter(|(_, value)| value.to_bits() != 0);
                let (column, value) = nonzero.next()?;
                (value.to_bits() == 1.0_f32.to_bits() && nonzero.next().is_none()).then_some(column)
            })
            .collect::<Option<Vec<_>>>()
            .map(|indices| Self::Selection(indices.into()))
    }

    pub(super) fn multiply(&self, output: &mut [f32], input: &[f32]) {
        match self {
            Self::Uniform(scale) if *scale == 1.0 => output.copy_from_slice(input),
            Self::Uniform(scale) => {
                for (result, &value) in output.iter_mut().zip(input) {
                    *result = scale * value;
                }
            }
            Self::Diagonal(diagonal) => {
                for ((result, &value), &scale) in output.iter_mut().zip(input).zip(diagonal.iter())
                {
                    *result = scale * value;
                }
            }
            Self::Selection(indices) => {
                for (result, &column) in output.iter_mut().zip(indices.iter()) {
                    *result = input[column];
                }
            }
        }
    }
}
