//! Shared matrix-vector arithmetic and backend boundary.

use num_traits::Float;

/// Project row-major Float32 weights with Float64 products and one rounding
/// per row. Callers validate the prepared dimensions and check publication.
pub(super) fn wide_projection(matrix: &[f32], input: &[f32], output: &mut [f32]) {
    let rows = matrix
        .chunks_exact(input.len())
        .map(|row| wide_dot(row, input));
    for (value, dot) in output.iter_mut().zip(rows) {
        *value = dot;
    }
}

#[inline]
fn wide_dot(row: &[f32], input: &[f32]) -> f32 {
    if input.len() == 2 {
        let first = f64::from(row[0]) * f64::from(input[0]);
        return num_traits::Float::mul_add(f64::from(row[1]), f64::from(input[1]), first) as f32;
    }

    // Preserve the GPU's lane order and binary reduction on every CPU.
    let mut partials = [0.0_f64; 32];
    for (weights, values) in row.chunks(32).zip(input.chunks(32)) {
        for ((sum, &a), &x) in partials.iter_mut().zip(weights).zip(values) {
            *sum = num_traits::Float::mul_add(f64::from(a), f64::from(x), *sum);
        }
    }
    crate::algorithms::reduction::sum_lanes(&mut partials) as f32
}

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
        /// Project prepared rows with Float64 accumulation.
        fn wide_gemv(matrix: &[Self], input: &[Self], output: &mut [Self]) {
            Self::gemv(matrix, output.len(), input.len(), input, output);
        }

        fn gemv(matrix: &[Self], rows: usize, columns: usize, input: &[Self], output: &mut [Self]);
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
        fn wide_gemv(matrix: &[Self], input: &[Self], output: &mut [Self]) {
            super::wide_projection(matrix, input, output);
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

/// One weighted input per destination, including disconnected zero rows.
/// The original calibration remains authoritative for readback and replacement.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SingleProductRows<T>(alloc::sync::Arc<[(usize, T)]>);

impl<T: MatrixElement> SingleProductRows<T> {
    pub(crate) fn prepare(matrix: &[T], columns: usize) -> Option<Self> {
        if columns < 2 {
            return None;
        }
        let mut terms = alloc::vec::Vec::with_capacity(matrix.len() / columns);
        for row in matrix.chunks_exact(columns) {
            let mut entries = row
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, w)| w.classify() != core::num::FpCategory::Zero);
            terms.push(entries.next().unwrap_or((0, row[0])));
            if entries.next().is_some() {
                return None;
            }
        }
        Some(Self(terms.into()))
    }

    pub(crate) fn terms(&self) -> &[(usize, T)] {
        &self.0
    }

    // Callers check every input for finiteness, including unused coordinates.
    pub(crate) fn apply(&self, matrix: &[T], input: &[T], output: &mut [T], subtract: bool) {
        assert_eq!(self.0.len(), output.len());
        for (i, (&(column, weight), value)) in self.0.iter().zip(output).enumerate() {
            let seed = if subtract { *value } else { T::zero() };
            let product = |w: T, x, sum| (if subtract { -w } else { w }).mul_add(x, sum);
            let result = product(weight, input[column], seed);
            // Skipped zero products can change -0 to +0 after underflow.
            // Empty rows retain the first coefficient so +0 is conclusive.
            *value =
                if result.is_sign_negative() && result.classify() == core::num::FpCategory::Zero {
                    let row = &matrix[i * input.len()..][..input.len()];
                    row.iter()
                        .zip(input)
                        .fold(seed, |sum, (&w, &x)| product(w, x, sum))
                } else {
                    result
                };
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum ProjectionUpdate {
    Assign,
    Subtract,
}

#[derive(Clone, Debug)]
enum ProjectionStorage {
    Single(SingleProductRows<f32>),
    Columns(alloc::sync::Arc<[f32]>),
}

/// Preserve the row-major calibration for readback and device preparation.
/// Pack dense weights once so independent output rows can use SIMD.
#[derive(Clone, Debug)]
pub(crate) struct OrderedProjection {
    matrix: alloc::boxed::Box<[f32]>,
    storage: ProjectionStorage,
}

impl OrderedProjection {
    pub(crate) fn new(matrix: alloc::boxed::Box<[f32]>, columns: usize) -> Self {
        let storage = match SingleProductRows::prepare(&matrix, columns) {
            Some(rows) => ProjectionStorage::Single(rows),
            None => ProjectionStorage::Columns(pack_matrix_columns(&matrix, columns, 0..columns)),
        };
        Self { matrix, storage }
    }

    pub(crate) fn matrix(&self) -> &[f32] {
        &self.matrix
    }

    /// Inputs must be finite. Seed residuals with the old output so every
    /// column rounds in order, including cancellation and signed zero.
    pub(crate) fn apply(&self, input: &[f32], output: &mut [f32], update: ProjectionUpdate) {
        debug_assert_eq!(self.matrix.len(), input.len() * output.len());
        let subtract = matches!(update, ProjectionUpdate::Subtract);
        match &self.storage {
            ProjectionStorage::Single(rows) => rows.apply(&self.matrix, input, output, subtract),
            ProjectionStorage::Columns(weights) => {
                if !subtract {
                    output.fill(0.0);
                }
                let rows = output.len();
                accumulate_columns(output, input.len(), |j| {
                    let column = &weights[j * rows..][..rows];
                    let x = if subtract { -input[j] } else { input[j] };
                    (x, column.iter().copied())
                });
            }
        }
    }
}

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

// A complete column permutation is established by the plan before packing.
pub(crate) fn pack_columns<T: MatrixElement>(
    plan: &crate::PreparedGemv<T>,
    columns: impl Iterator<Item = usize>,
) -> alloc::sync::Arc<[T]> {
    pack_matrix_columns(plan.matrix(), plan.columns(), columns)
}

fn pack_matrix_columns<T: MatrixElement>(
    matrix: &[T],
    stride: usize,
    columns: impl Iterator<Item = usize>,
) -> alloc::sync::Arc<[T]> {
    let mut packed = alloc::vec::Vec::with_capacity(matrix.len());
    for column in columns {
        packed.extend(matrix.chunks_exact(stride).map(|row| row[column]));
    }
    packed.into()
}

// Each logical column supplies a measurement and one coefficient per output.
// Grouping four columns keeps the accumulator local without reordering FMAs.
// Callers own block validation, rejection boundaries and state transitions.
#[inline]
pub(crate) fn accumulate_columns<T: MatrixElement, I: ExactSizeIterator<Item = T>>(
    output: &mut [T],
    count: usize,
    column: impl Fn(usize) -> (T, I),
) {
    let mut first = 0;
    while count - first >= 4 {
        let (wa, a) = column(first);
        let (wb, b) = column(first + 1);
        let (wc, c) = column(first + 2);
        let (wd, d) = column(first + 3);
        debug_assert_eq!([a.len(), b.len(), c.len(), d.len()], [output.len(); 4]);
        for ((((out, a), b), c), d) in output.iter_mut().zip(a).zip(b).zip(c).zip(d) {
            let z = a.mul_add(wa, *out);
            let z = b.mul_add(wb, z);
            let z = c.mul_add(wc, z);
            *out = d.mul_add(wd, z);
        }
        first += 4;
    }
    for i in first..count {
        let (value, coefficients) = column(i);
        debug_assert_eq!(coefficients.len(), output.len());
        for (out, coefficient) in output.iter_mut().zip(coefficients) {
            *out = coefficient.mul_add(value, *out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{OrderedProjection, ProjectionUpdate, wide_projection};
    use alloc::vec::Vec;

    #[test]
    fn projection_preserves_seed_rounding_and_the_sign_of_zero() {
        for last_row in [[0., 1.], [1., 1.]] {
            let matrix = [f32::from_bits(1), 0., last_row[0], last_row[1]];
            let plan = OrderedProjection::new(matrix.into(), 2);
            let mut out = [f32::NAN; 2];
            // A negative product underflows to -0. Adding +0 must produce +0.
            plan.apply(&[-0.25, 2.], &mut out, ProjectionUpdate::Assign);
            assert_eq!(out[0].to_bits(), 0);
            assert_eq!(out[1], 2. - 0.25 * last_row[0]);
        }
        // Materializing A*x first would lose the unit term.
        let mut residual = [16777216.0_f32];
        let plan = OrderedProjection::new([16777216., 1.].into(), 2);
        plan.apply(&[1., 1.], &mut residual, ProjectionUpdate::Subtract);
        assert_eq!(residual, [-1.]);
    }

    #[test]
    fn wide_rows_match_exact_integer_dots_across_lane_boundaries() {
        for n in [1, 2, 31, 32, 33, 256, 257] {
            let x: Vec<_> = (0..n).map(|i| (i % 13) as f32 - 6.).collect();
            let matrix: Vec<_> = (0..3 * n).map(|i| (i % 17) as f32 - 8.).collect();
            let mut output = [f32::NAN; 3];
            wide_projection(&matrix, &x, &mut output);
            for (row, actual) in output.into_iter().enumerate() {
                let expected: i32 = (0..n)
                    .map(|i| matrix[row * n + i] as i32 * x[i] as i32)
                    .sum();
                assert_eq!(actual, expected as f32);
            }
        }
    }
}
