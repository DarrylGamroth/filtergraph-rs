//! FP32 reduction over contiguous coefficient rows.
#![forbid(unsafe_code)]

// Two groups of eight partial sums can be combined into wider vectors by LLVM.
const HALF_BLOCK: usize = 8;
const ROW_BLOCK: usize = 4;

/// Multiply contiguous FP32 rows with a blocked reduction.
/// The caller selects this reduction only within its numerical error budget.
pub fn row_major_sgemv(matrix: &[f32], input: &[f32], output: &mut [f32]) {
    let columns = input.len();
    assert!(columns > 0);
    assert_eq!(columns.checked_mul(output.len()), Some(matrix.len()));
    let mut rows = matrix.chunks_exact(columns);
    let (groups, tail) = output.as_chunks_mut::<ROW_BLOCK>();
    for group in groups {
        let coefficients = core::array::from_fn(|_| rows.next().unwrap());
        dot_rows(coefficients, input, group);
    }
    for value in tail {
        dot_rows([rows.next().unwrap()], input, core::array::from_mut(value));
    }
}

// Keep the portable loop vectorizable without calling a scalar FMA library
// routine for each lane. The pupil error bound covers both rounding orders.
#[inline(always)]
fn add_product(coefficient: f32, input: f32, sum: f32) -> f32 {
    if cfg!(any(target_feature = "fma", target_feature = "avx512f")) {
        coefficient.mul_add(input, sum)
    } else {
        coefficient * input + sum
    }
}

#[inline(always)]
fn dot_rows<const ROWS: usize>(
    matrix_rows: [&[f32]; ROWS],
    input: &[f32],
    output: &mut [f32; ROWS],
) {
    let row_blocks = matrix_rows.map(|row| row.as_chunks::<{ 2 * HALF_BLOCK }>().0);
    let (input_blocks, remaining_input) = input.as_chunks::<{ 2 * HALF_BLOCK }>();
    let mut even = [[0.0f32; HALF_BLOCK]; ROWS];
    let mut odd = [[0.0f32; HALF_BLOCK]; ROWS];
    for (column, x) in input_blocks.iter().enumerate() {
        for row in 0..ROWS {
            let coefficients = &row_blocks[row][column];
            for lane in 0..HALF_BLOCK {
                even[row][lane] = add_product(coefficients[lane], x[lane], even[row][lane]);
                odd[row][lane] = add_product(
                    coefficients[HALF_BLOCK + lane],
                    x[HALF_BLOCK + lane],
                    odd[row][lane],
                );
            }
        }
    }
    let block_end = input_blocks.len() * 2 * HALF_BLOCK;
    let (last_half_block, tail) = remaining_input.as_chunks::<HALF_BLOCK>();
    for (row, output) in output.iter_mut().enumerate() {
        if let Some(x) = last_half_block.first() {
            let coefficients = &matrix_rows[row][block_end..block_end + HALF_BLOCK];
            for lane in 0..HALF_BLOCK {
                even[row][lane] = add_product(coefficients[lane], x[lane], even[row][lane]);
            }
        }
        // Preserve the reduction tree across compilation targets.
        let a: [f32; HALF_BLOCK] = core::array::from_fn(|i| even[row][i] + odd[row][i]);
        let mut dot = ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7]));
        for (&coefficient, &x) in matrix_rows[row][input.len() - tail.len()..]
            .iter()
            .zip(tail)
        {
            dot = add_product(coefficient, x, dot);
        }
        *output = dot;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_blocks_and_column_tails() {
        for (rows, columns) in [
            (1, HALF_BLOCK - 1),
            (3, HALF_BLOCK),
            (4, 2 * HALF_BLOCK),
            (5, 3 * HALF_BLOCK + 1),
            (9, 2 * HALF_BLOCK + 3),
        ] {
            let input: Vec<_> = (0..columns).map(|j| (j % 17) as f32 - 8.0).collect();
            let matrix: Vec<_> = (0..rows * columns)
                .map(|i| (i % 37) as f32 - 18.0)
                .collect();
            let mut output = vec![f32::NAN; rows];
            row_major_sgemv(&matrix, &input, &mut output);
            for (row, &actual) in matrix.chunks_exact(columns).zip(&output) {
                // Small integer products and sums are exact in Float32.
                let expected = row.iter().zip(&input).map(|(a, x)| a * x).sum::<f32>();
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn reduction_preserves_small_term_during_cancellation() {
        let mut matrix = [0.0; 33];
        matrix[0] = 16_777_216.0;
        matrix[2] = 1.0;
        matrix[4] = -16_777_216.0;
        let mut output = [f32::NAN];
        row_major_sgemv(&matrix, &[1.0; 33], &mut output);
        assert_eq!(output, [1.0]);
    }
}
