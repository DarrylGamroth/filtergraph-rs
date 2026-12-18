use super::super::matrix_vector::max_abs_row_sum;
use super::DenseVectorReconstructorWorkspace;
use crate::PreparedGemv;
use alloc::{sync::Arc, vec::Vec};
use core::ops::Range;

/// Exactly positive-zero rows may be skipped. The original matrix remains
/// available for extreme inputs and floating-point environments with flush-to-zero.
#[derive(Clone, Debug)]
pub(super) struct ActiveRows {
    storage: RowStorage,
    input_limit: f32,
}

#[derive(Clone, Debug)]
enum RowStorage {
    Range(Range<usize>),
    Packed {
        indices: Arc<[usize]>,
        coefficients: Arc<[f32]>,
    },
}

impl ActiveRows {
    pub(super) fn prepare(plan: &PreparedGemv<f32>) -> Option<Self> {
        // The extra input scan and possible scatter must save at least 64 KiB per product.
        let columns = plan.columns();
        let min_omitted = (64 * 1024usize / size_of::<f32>()).div_ceil(columns);
        let capacity = plan.rows().checked_sub(min_omitted)?;
        let rounding = columns as f64 * f64::from(f32::EPSILON);
        if capacity == 0 || rounding >= 0.25 || !filtergraph_blas::sgemv_default_float_mode() {
            return None;
        }
        let mut indices = Vec::new();
        for (index, row) in plan.matrix().chunks_exact(columns).enumerate() {
            if let Some(value) = row.iter().find(|value| value.to_bits() != 0) {
                // Keep the original reduction if a zero row contains negative zero.
                if value.to_bits() == (-0.0f32).to_bits()
                    && row.iter().all(|x| x.to_bits() & 0x7fff_ffff == 0)
                {
                    return None;
                }
                if indices.len() == capacity {
                    return None;
                }
                indices.push(index);
            }
        }
        let range = *indices.first()?..indices.last()? + 1;
        // For scattered rows, cap the extra copy at the coefficient bytes
        // skipped per product. A contiguous view has no such storage cost.
        if range.len() != indices.len() && indices.len() > plan.rows() - indices.len() {
            return None;
        }
        let row_bound = max_abs_row_sum(plan.matrix(), columns).max(1.0);
        // Leave room for rounding in partial products and different BLAS reduction orders.
        let input_limit = (f64::from(f32::MAX) / 8.0 / row_bound * (1.0 - rounding)) as f32;
        let storage = if range.len() == indices.len() {
            RowStorage::Range(range)
        } else {
            let mut coefficients = Vec::with_capacity(indices.len() * columns);
            for &index in &indices {
                coefficients
                    .extend_from_slice(&plan.matrix()[index * columns..(index + 1) * columns]);
            }
            RowStorage::Packed {
                indices: indices.into(),
                coefficients: coefficients.into(),
            }
        };
        Some(Self {
            storage,
            input_limit,
        })
    }

    pub(super) fn accepts(&self, input: &[f32]) -> bool {
        // A reduction over independent comparisons also rejects NaNs and infinities.
        filtergraph_blas::sgemv_default_float_mode()
            && input
                .iter()
                .fold(true, |safe, x| safe & (x.abs() <= self.input_limit))
    }

    pub(super) fn multiply(
        &self,
        workspace: &mut DenseVectorReconstructorWorkspace,
        plan: &PreparedGemv<f32>,
        output: &mut [f32],
        input: &[f32],
    ) {
        match &self.storage {
            RowStorage::Range(rows) => {
                let columns = plan.columns();
                output[..rows.start].fill(0.0);
                output[rows.end..].fill(0.0);
                workspace.product(
                    &plan.matrix()[rows.start * columns..rows.end * columns],
                    input,
                    &mut output[rows.clone()],
                );
            }
            RowStorage::Packed {
                indices,
                coefficients,
            } => {
                workspace.product(coefficients, input, &mut output[..indices.len()]);
                // Expand backwards in place. Every destination is at or above its source.
                let mut end = output.len();
                for (source, &destination) in indices.iter().enumerate().rev() {
                    output[destination + 1..end].fill(0.0);
                    output[destination] = output[source];
                    end = destination;
                }
                output[..end].fill(0.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn preserves_zero_sign_and_uses_the_full_product_for_extreme_values() {
        if !filtergraph_blas::sgemv_default_float_mode() {
            return;
        }
        let (rows, columns) = (6, 8192);
        let mut matrix = vec![0.0; rows * columns];
        matrix[columns] = 2.0;
        matrix[3 * columns + 1] = f32::from_bits(1);
        let dense = PreparedGemv::new(rows, columns, matrix.clone().into()).unwrap();
        let active = ActiveRows::prepare(&dense).unwrap();
        let mut input = vec![1.0; columns];
        assert!(active.accepts(&input));
        let mut out = [0.0; 6];
        active.multiply(
            &mut DenseVectorReconstructorWorkspace {
                wide: None,
                axis_order: None,
            },
            &dense,
            &mut out,
            &input,
        );
        assert_eq!(out.map(f32::to_bits), [0, 2.0_f32.to_bits(), 0, 1, 0, 0]);

        input[0] = f32::MAX;
        assert!(!active.accepts(&input));
        let plan =
            super::super::DenseVectorReconstructorPlan::new(rows, columns, "fp32", matrix.clone())
                .unwrap();
        let mut reference = [0.0; 6];
        let expected = dense.multiply(&mut reference, &input);
        assert_eq!(expected, Err(crate::GemvError::NonFiniteOutput));
        let actual =
            DenseVectorReconstructorWorkspace::new(&plan).multiply(&plan, &mut out, &input);
        assert_eq!(actual, expected);
        assert_eq!(out.map(f32::to_bits), reference.map(f32::to_bits));

        let mut near_dense = matrix.clone();
        for row in [0, 5] {
            near_dense[row * columns] = 1.0;
        }
        let near_dense = PreparedGemv::new(rows, columns, near_dense.into()).unwrap();
        assert!(ActiveRows::prepare(&near_dense).is_none());

        matrix[columns - 1] = -0.0;
        let dense = PreparedGemv::new(rows, columns, matrix.into()).unwrap();
        assert!(ActiveRows::prepare(&dense).is_none());
    }
}
