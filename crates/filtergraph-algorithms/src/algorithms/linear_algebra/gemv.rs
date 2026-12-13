//! Shared matrix-vector arithmetic and backend boundary.

use num_traits::Float;

mod private {
    use num_traits::Float;

    pub trait FloatEncoding {
        const FRACTION_BITS: u32;
        const SIGN_MASK: u64;
        fn to_bits(self) -> u64;
        fn from_bits(bits: u64) -> Self;
        fn next_up(self) -> Self;
        fn next_down(self) -> Self;
    }

    impl FloatEncoding for f32 {
        const FRACTION_BITS: u32 = f32::MANTISSA_DIGITS - 1;
        const SIGN_MASK: u64 = 1 << 31;
        fn to_bits(self) -> u64 {
            u64::from(f32::to_bits(self))
        }
        fn from_bits(bits: u64) -> Self {
            f32::from_bits(bits as u32)
        }
        fn next_up(self) -> Self {
            f32::next_up(self)
        }
        fn next_down(self) -> Self {
            f32::next_down(self)
        }
    }

    impl FloatEncoding for f64 {
        const FRACTION_BITS: u32 = f64::MANTISSA_DIGITS - 1;
        const SIGN_MASK: u64 = 1 << 63;
        fn to_bits(self) -> u64 {
            f64::to_bits(self)
        }
        fn from_bits(bits: u64) -> Self {
            f64::from_bits(bits)
        }
        fn next_up(self) -> Self {
            f64::next_up(self)
        }
        fn next_down(self) -> Self {
            f64::next_down(self)
        }
    }

    pub trait Gemv: Float {
        fn axpy(alpha: Self, input: &[Self], output: &mut [Self]);
        fn gemv(matrix: &[Self], rows: usize, columns: usize, input: &[Self], output: &mut [Self]);
    }

    fn scalar_axpy<T: Float>(alpha: T, input: &[T], output: &mut [T]) {
        // Match JFG's fused update, preserving column order within each output.
        // Outputs are independent lanes over contiguous prepared coefficients.
        for (&input, output) in input.iter().zip(output) {
            *output = input.mul_add(alpha, *output);
        }
    }

    fn scalar_gemv<T: Float>(matrix: &[T], columns: usize, input: &[T], output: &mut [T]) {
        for (row, value) in matrix.chunks_exact(columns).zip(output) {
            // A finite rounded product can move the final sum across the
            // overflow midpoint in either direction. Keep the original
            // acceptance decision for this unbounded fallback.
            let mut rounded = T::zero();
            let mut fused = T::zero();
            for (&a, &x) in row.iter().zip(input) {
                rounded = rounded + a * x;
                fused = a.mul_add(x, fused);
            }
            *value = if rounded.is_finite() && fused.is_finite() {
                fused
            } else {
                rounded
            };
        }
    }

    impl Gemv for f32 {
        fn axpy(alpha: Self, input: &[Self], output: &mut [Self]) {
            scalar_axpy(alpha, input, output);
        }
        fn gemv(matrix: &[Self], rows: usize, columns: usize, input: &[Self], output: &mut [Self]) {
            #[cfg(feature = "blas")]
            if filtergraph_blas::supports_sgemv_dimensions(rows, columns) {
                filtergraph_blas::sgemv(rows, columns, matrix, input, output);
                return;
            }
            // Retain the no_std/no-backend profile and generic extents beyond LP64.
            let _ = rows;
            scalar_gemv(matrix, columns, input, output);
        }
    }

    impl Gemv for f64 {
        fn axpy(alpha: Self, input: &[Self], output: &mut [Self]) {
            scalar_axpy(alpha, input, output);
        }
        fn gemv(matrix: &[Self], rows: usize, columns: usize, input: &[Self], output: &mut [Self]) {
            #[cfg(feature = "blas")]
            if filtergraph_blas::supports_dimensions(rows, columns) {
                filtergraph_blas::dgemv(rows, columns, matrix, input, output);
                return;
            }
            let _ = rows;
            scalar_gemv(matrix, columns, input, output);
        }
    }

    #[cfg(test)]
    mod tests {
        use super::scalar_gemv;

        #[test]
        fn scalar_projection_rounds_once_and_preserves_product_overflow() {
            let mut y = [0.0_f32];
            let e = f32::EPSILON;
            scalar_gemv(&[-1., 1. + e], 2, &[1., 1. - e], &mut y);
            assert_eq!(y[0], -(e * e));
            scalar_gemv(&[-1., 2.], 2, &[f32::MAX, f32::MAX], &mut y);
            assert!(!y[0].is_finite());

            // A finite product can round a sum onto or off the overflow midpoint.
            let half_ulp = f32::from_bits((127 + 103) << 23);
            scalar_gemv(&[f32::MAX, half_ulp * (1. + e)], 2, &[1., 1. - e], &mut y);
            assert!(!y[0].is_finite());
            let large = f32::from_bits((127 + 127) << 23);
            scalar_gemv(
                &[half_ulp / 2., (1. + 1536. * e) * large],
                2,
                &[1., 2. - 3072. * e],
                &mut y,
            );
            assert_eq!(y, [f32::MAX]);
        }
    }
}

/// Floating-point element supported by prepared matrix operations.
///
/// This sealed trait is implemented for `f32` and `f64` only.
pub trait MatrixElement: Float + private::Gemv + private::FloatEncoding {}

impl MatrixElement for f32 {}
impl MatrixElement for f64 {}

pub(crate) fn multiply_row_major<T>(
    matrix: &[T],
    rows: usize,
    columns: usize,
    input: &[T],
    output: &mut [T],
) where
    T: MatrixElement,
{
    assert_eq!(matrix.len(), rows * columns);
    assert_eq!(input.len(), columns);
    assert_eq!(output.len(), rows);
    <T as private::Gemv>::gemv(matrix, rows, columns, input, output);
}

pub(crate) fn multiply_add<T>(alpha: T, input: &[T], output: &mut [T])
where
    T: MatrixElement,
{
    assert_eq!(input.len(), output.len());
    <T as private::Gemv>::axpy(alpha, input, output);
}
