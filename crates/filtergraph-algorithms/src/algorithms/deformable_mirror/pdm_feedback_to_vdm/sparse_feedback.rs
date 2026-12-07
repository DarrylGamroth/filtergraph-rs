//! Project a sparse feedback *vector* through the complete calibration.
//! Preparation and per-frame error bounds follow Julia's Float32 CPU projection.

use crate::MatrixElement;

const MAX_NONZERO: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct SparseFeedback {
    min_input: f32,
    max_input: f32,
}

impl SparseFeedback {
    pub(super) fn prepare<T: MatrixElement>(matrix: &[T], columns: usize) -> Option<Self> {
        if columns <= MAX_NONZERO || matrix.len() < 1 << 18 {
            return None;
        }
        let rounding = (2.0 * columns as f64 + 8.0) * f64::from(f32::EPSILON) / 2.0;
        if rounding >= 0.25 {
            return None;
        }
        let mut min_coefficient = f32::INFINITY;
        let mut row_bound = 1.0_f64;
        for row in matrix.chunks_exact(columns) {
            let mut sum = 0.0;
            for coefficient in row {
                // Only FP32 plans can opt in. Inspect stored bits even when the
                // thread preparing the calibration flushes subnormals to zero.
                let value = coefficient.to_f32()?;
                if value.to_bits() == 0 {
                    continue;
                }
                if !value.is_normal() {
                    return None;
                }
                min_coefficient = min_coefficient.min(value.abs());
                sum += f64::from(value.abs());
            }
            row_bound = row_bound.max(sum);
        }
        if !min_coefficient.is_finite() {
            return None;
        }
        let gamma = rounding / (1.0 - rounding);
        let max_input = (1.0e-8 / (4.0 * gamma * row_bound)) as f32;
        let min_input = ((2.0 * f64::from(f32::MIN_POSITIVE) / f64::from(min_coefficient)) as f32)
            .max(f32::MIN_POSITIVE);
        (min_input <= max_input).then_some(Self {
            min_input,
            max_input,
        })
    }

    /// A declined candidate must be overwritten with the complete dense product.
    pub(super) fn try_multiply<T: MatrixElement>(
        &self,
        matrix: &[T],
        input: &[T],
        output: &mut [T],
    ) -> bool {
        if !filtergraph_blas::sgemv_default_float_mode() {
            return false;
        }
        let mut terms = [(0_usize, 0_f32); MAX_NONZERO];
        let mut count = 0;
        for (column, value) in input.iter().enumerate() {
            let weight = value.to_f32().unwrap();
            if weight.to_bits() == 0 {
                continue;
            }
            if count == MAX_NONZERO || !(self.min_input..=self.max_input).contains(&weight.abs()) {
                return false;
            }
            terms[count] = (column, weight);
            count += 1;
        }

        let rows = matrix.chunks_exact(input.len());
        match &terms[..count] {
            [] => output.fill(T::zero()),
            &[(column, weight)] if weight > 0.0 => {
                // A single normal product or positive zero has no reduction-order error.
                let weight = T::from(weight).unwrap();
                for (row, value) in rows.zip(output) {
                    *value = row[column] * weight;
                }
            }
            terms => {
                // Check cancellation per output row, while its coefficients are in cache.
                let rounding = (2 * count + 8) as f32 * (f32::EPSILON / 2.0);
                let error_scale = 4.0 * rounding / (1.0 - rounding);
                for (row, value) in rows.zip(output) {
                    let mut sum = 0.0_f32;
                    let mut sum_abs = 0.0_f32;
                    for &(column, weight) in terms {
                        let a = row[column].to_f32().unwrap();
                        sum = a.mul_add(weight, sum);
                        sum_abs = a.abs().mul_add(weight.abs(), sum_abs);
                    }
                    let error = error_scale.mul_add(sum_abs, f32::MIN_POSITIVE);
                    let magnitude = sum.abs();
                    if !magnitude.is_finite()
                        || magnitude <= error + f32::MIN_POSITIVE
                        || error > 1.0e-11 + 2.0e-4 * (magnitude - error)
                    {
                        return false;
                    }
                    *value = T::from(sum).unwrap();
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AlgorithmInput;
    use crate::algorithms::deformable_mirror::pdm_feedback_to_vdm::{
        FeedbackExecution, PdmFeedbackToVdmF32, PdmFeedbackToVdmF32Configuration,
        PdmToVdmProjection,
    };
    use alloc::{sync::Arc, vec};

    #[test]
    fn both_calibrations_and_current_feedback_determine_admission() {
        const N: usize = 512;
        let mut identity = vec![0.0_f32; N * N];
        for (i, row) in identity.chunks_exact_mut(N).enumerate() {
            row[i] = 1.0;
        }
        let pdm = PdmToVdmProjection::new(N, identity.clone().into()).unwrap();
        let mut matrix = vec![1.0_f32; N * N];
        matrix[(N - 1) * N] = -1.0;
        let mut declared = PdmFeedbackToVdmF32::prepare(PdmFeedbackToVdmF32Configuration {
            active_vdm_count: N,
            full_vdm_count: N,
            physical_actuator_count: N,
            sparse_feedback: true,
            feedback_schema: None,
        })
        .unwrap();
        declared
            .replace_parameter(2, AlgorithmInput::from(matrix.as_slice()))
            .unwrap()
            .unwrap();
        assert_eq!(declared.plan().execution, FeedbackExecution::DenseFallback);
        declared
            .replace_parameter(3, AlgorithmInput::from(identity.as_slice()))
            .unwrap()
            .unwrap();
        let plan = declared.plan();
        let FeedbackExecution::Sparse(bounds) = plan.execution else {
            panic!("eligible calibration")
        };
        let mut input = vec![0.0_f32; N];
        let mut output = vec![0.0; N];
        if filtergraph_blas::sgemv_default_float_mode() {
            for count in [0, 1, 64, 65] {
                input.fill(0.0);
                input[1..1 + count].fill(1.0e-10);
                assert_eq!(
                    bounds.try_multiply(&matrix, &input, &mut output),
                    count <= 64
                );
            }
            input.fill(0.0);
            for (weight, accepted) in [
                (-0.0, false),
                (f32::from_bits(1), false),
                (bounds.min_input.next_down(), false),
                (bounds.min_input, true),
                (bounds.max_input, true),
                (bounds.max_input.next_up(), false),
                (-1.0e-10, true),
            ] {
                input[0] = weight;
                assert_eq!(bounds.try_multiply(&matrix, &input, &mut output), accepted);
            }
            // The last row cancels after the previous candidate rows have been written.
            input[..2].fill(1e-10);
            assert!(!bounds.try_multiply(&matrix, &input, &mut output));
        }
        for value in [-0.0, f32::from_bits(1)] {
            matrix[1] = value;
            assert_eq!(
                plan.with_full_to_active(matrix.clone().into())
                    .unwrap()
                    .execution,
                FeedbackExecution::DenseFallback
            );
        }
        identity[1] = 0.25;
        let changed = PdmToVdmProjection::new(N, identity.into()).unwrap();
        let rebound = plan
            .with_pdm_to_vdm_projections(Arc::from([changed]))
            .unwrap();
        assert_eq!(rebound.execution, FeedbackExecution::DenseFallback);
        assert_eq!(
            rebound
                .with_pdm_to_vdm_projections(Arc::from([pdm]))
                .unwrap()
                .execution,
            plan.execution
        );
        assert!(SparseFeedback::prepare(&matrix[..N * N - N], N).is_none());
    }
}
