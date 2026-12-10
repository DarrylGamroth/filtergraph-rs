use alloc::{sync::Arc, vec, vec::Vec};
use half::f16;
use num_traits::Float;

use crate::PreparedGemvError;

/// Binary16 coefficients grouped by column with a power-of-two scale per row.
#[derive(Clone, Debug)]
pub struct ScaledHalf {
    coefficients: Arc<[f16]>,
    scales: Arc<[f32]>,
}

impl ScaledHalf {
    pub(super) fn coefficients(&self) -> (&[f16], &[f32]) {
        (&self.coefficients, &self.scales)
    }

    pub(super) fn new(
        rows: usize,
        columns: usize,
        matrix: &[f32],
    ) -> Result<Self, PreparedGemvError> {
        if rows == 0 || columns == 0 {
            return Err(PreparedGemvError::EmptyDimension);
        }
        if rows.checked_mul(columns) != Some(matrix.len()) {
            return Err(PreparedGemvError::MatrixExtent);
        }

        let mut coefficients = vec![f16::ZERO; matrix.len()];
        let mut scales = Vec::with_capacity(rows);
        for (row, values) in matrix.chunks_exact(columns).enumerate() {
            // Positive Float32 encodings sort by magnitude, including subnormals.
            let peak = values
                .iter()
                .map(|value| value.to_bits() & 0x7fff_ffff)
                .max()
                .unwrap_or(0);
            if peak >= f32::INFINITY.to_bits() {
                return Err(PreparedGemvError::NonFiniteMatrix);
            }

            let shift = match peak {
                0 => 0,
                1..0x0080_0000 => peak.ilog2() as i32 - 149,
                _ => (peak >> 23) as i32 - 127,
            };
            let scale = if shift >= -126 {
                f32::from_bits(((shift + 127) as u32) << 23)
            } else {
                f32::from_bits(1 << (shift + 149))
            };
            // Rounding the largest magnitude suffices to check the decoded
            // range of the whole row, since rounding to nearest is monotone.
            let packed_peak = pack_coefficient(peak, shift);
            if packed_peak.to_f64_const() * power_of_two(shift) > f64::from(f32::MAX) {
                return Err(PreparedGemvError::NonFiniteMatrix);
            }
            scales.push(scale);

            for (column, value) in values.iter().enumerate() {
                coefficients[column * rows + row] = pack_coefficient(value.to_bits(), shift);
            }
        }

        Ok(Self {
            coefficients: coefficients.into(),
            scales: scales.into(),
        })
    }

    pub(super) fn multiply(&self, output: &mut [f32], input: &[f32]) {
        output.fill(0.0);
        for (column, &measurement) in input.iter().enumerate() {
            self.accumulate_column(column, 0, measurement, output);
        }
    }

    /// Add one indexed column to a contiguous shard of output rows in Float32.
    pub(super) fn accumulate_column(
        &self,
        column: usize,
        first_row: usize,
        measurement: f32,
        output: &mut [f32],
    ) {
        let start = column * self.scales.len() + first_row;
        let coefficients = &self.coefficients[start..start + output.len()];
        let scales = &self.scales[first_row..first_row + output.len()];
        for ((value, &coefficient), &scale) in output.iter_mut().zip(coefficients).zip(scales) {
            *value = Float::mul_add(coefficient.to_f32() * scale, measurement, *value);
        }
    }
}

fn power_of_two(exponent: i32) -> f64 {
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

fn pack_coefficient(bits: u32, shift: i32) -> f16 {
    // Rebuild the significand from bits so preparation preserves original
    // Float32 subnormals even when native arithmetic flushes them to zero.
    let exponent = ((bits >> 23) & 0xff) as i32;
    let fraction = bits & 0x007f_ffff;
    let (significand, exponent) = if exponent == 0 {
        (fraction, -149)
    } else {
        (fraction | 0x0080_0000, exponent - 150)
    };
    let magnitude = f64::from(significand) * power_of_two(exponent - shift);
    let scaled = if bits >> 31 == 0 {
        magnitude
    } else {
        -magnitude
    };
    // The scale only shifts the exponent. A value close enough to the
    // Binary16 range to round to a nonzero value fits exactly in Float32.
    f16::from_f32_const(scaled as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_rows_with_independent_scales_and_ties_to_even() {
        let scale = 1024.0;
        let min_half_subnormal = 1.0 / 16_777_216.0;
        let prepared = ScaledHalf::new(
            2,
            4,
            &[
                1.0 + 1.0 / 2048.0,
                1.0 + 3.0 / 2048.0,
                -0.0,
                min_half_subnormal,
                scale,
                -2.0,
                -scale * min_half_subnormal / 2.0,
                -scale * min_half_subnormal,
            ],
        )
        .unwrap();
        assert_eq!(&*prepared.scales, &[1.0, scale]);
        assert_eq!(
            prepared
                .coefficients
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            [
                0x3c00, 0x3c00, 0x3c02, 0x9800, 0x8000, 0x8000, 0x0001, 0x8001
            ]
        );
        let mut output = [0.0; 2];
        prepared.multiply(&mut output, &[0.0, 0.0, 0.0, 1.0]);
        assert_eq!(output, [min_half_subnormal, -scale * min_half_subnormal]);
    }

    #[test]
    fn preserves_f32_subnormal_coefficients_and_rejects_decoded_overflow() {
        let tiny = f32::from_bits(1);
        let prepared = ScaledHalf::new(1, 2, &[tiny, -3.0 * tiny]).unwrap();
        assert_eq!(prepared.scales[0].to_bits(), 2);
        assert_eq!(prepared.coefficients[0].to_bits(), 0x3800);
        assert_eq!(prepared.coefficients[1].to_bits(), 0xbe00);
        let mut output = [0.0];
        prepared.multiply(&mut output, &[1.0, 1.0]);
        assert_eq!(output[0].to_bits(), (-2.0 * tiny).to_bits());

        for invalid in [
            f32::MAX,
            -f32::MAX,
            f32::from_bits(0x7f7f_f000),
            f32::INFINITY,
            f32::NAN,
        ] {
            assert!(matches!(
                ScaledHalf::new(1, 1, &[invalid]),
                Err(PreparedGemvError::NonFiniteMatrix)
            ));
        }
        assert!(ScaledHalf::new(1, 1, &[f32::from_bits(0x7f7f_efff)]).is_ok());
    }

    #[test]
    fn adds_fused_in_column_order_from_positive_zero() {
        let prepared =
            ScaledHalf::new(3, 3, &[1.0, 1.0, 1.0, 1.0, 1.5, 0.0, 0.0, -0.0, 0.0]).unwrap();
        let input = [-1.0, f32::from_bits(0x3f80_0001), -f32::EPSILON];
        let mut output = [f32::NAN; 3];
        prepared.multiply(&mut output, &input);
        assert_eq!(output[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(output[1].to_bits(), 0x3f00_0003);
        assert_eq!(output[2].to_bits(), 0.0_f32.to_bits());
    }
}
