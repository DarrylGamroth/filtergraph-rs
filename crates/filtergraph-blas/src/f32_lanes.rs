//! Packed Float32 operations whose floating-point status must remain observable.

use core::{
    any::{Any, TypeId},
    arch::{asm, x86_64::*},
};

/// Float32 lanes in the native packed subtraction.
pub const LANES: usize = if cfg!(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
)) {
    16
} else {
    8
};

/// Whether the current thread masks every SIMD floating-point exception.
#[inline]
fn exceptions_masked() -> bool {
    const EXCEPTION_MASKS: u32 = 0x1f80;
    let mut mxcsr = 0_u32;
    // SAFETY: The enabled SIMD target supports STMXCSR, which writes one u32.
    unsafe { asm!("stmxcsr [{0}]", in(reg) &mut mxcsr, options(nostack)) };
    mxcsr & EXCEPTION_MASKS == EXCEPTION_MASKS
}

/// A prepared selection of the packed Float32 kernels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PackedF32(());

impl PackedF32 {
    /// Select the supported kernel, including operating-system AVX state support.
    pub fn detect() -> Option<Self> {
        std::is_x86_feature_detected!("avx2").then_some(Self(()))
    }

    /// Write the packed prefix and return (valid count, processed count).
    pub fn subtract_finite<T: 'static>(
        self,
        output: (&mut [T], &mut [bool]),
        input: (&[T], &[bool]),
        reference: &[T],
    ) -> (usize, usize) {
        // Preserve scalar store order when an active subtraction can trap.
        if TypeId::of::<T>() != TypeId::of::<f32>() || !exceptions_masked() {
            return (0, 0);
        }
        // SAFETY: Only detect constructs this token. T is f32, and slices
        // are zipped in complete, bounded chunks.
        unsafe { subtract_finite_prefix(output, input, reference) }
    }

    /// Stage and subtract the packed prefix, returning the processed count.
    pub fn subtract_chopped<T: 'static, const CURRENT_FRINGED: bool>(
        self,
        output: (&mut [T], &mut [bool]),
        candidate: (&mut [T], &mut [bool]),
        current: (&[T], &[bool]),
        retained: (&[T], &[bool]),
    ) -> usize {
        if TypeId::of::<T>() != TypeId::of::<f32>() || !exceptions_masked() {
            return 0;
        }
        // SAFETY: Only detect constructs this token. T is f32, and slices
        // are zipped in complete, bounded chunks.
        unsafe {
            subtract_chopped_prefix::<T, CURRENT_FRINGED>(output, candidate, current, retained)
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn subtract_finite_prefix<T: 'static>(
    (output, output_validity): (&mut [T], &mut [bool]),
    (difference, validity): (&[T], &[bool]),
    reference: &[T],
) -> (usize, usize) {
    let chunks = output
        .as_chunks_mut::<LANES>()
        .0
        .iter_mut()
        .zip(output_validity.as_chunks_mut::<LANES>().0)
        .zip(difference.as_chunks::<LANES>().0)
        .zip(validity.as_chunks::<LANES>().0)
        .zip(reference.as_chunks::<LANES>().0);
    let processed = chunks.len() * LANES;
    let mut count = 0;
    for ((((output, output_validity), difference), validity), reference) in chunks {
        let output = (output as &mut dyn Any).downcast_mut().unwrap();
        let difference = (difference as &dyn Any).downcast_ref().unwrap();
        let reference = (reference as &dyn Any).downcast_ref().unwrap();
        count += subtract_finite(output, output_validity, difference, validity, reference);
    }
    (count, processed)
}

#[target_feature(enable = "avx2")]
unsafe fn subtract_chopped_prefix<T: 'static, const CURRENT_FRINGED: bool>(
    (output, output_validity): (&mut [T], &mut [bool]),
    (candidate, candidate_validity): (&mut [T], &mut [bool]),
    (current, current_validity): (&[T], &[bool]),
    (retained, retained_validity): (&[T], &[bool]),
) -> usize {
    let outputs = output
        .as_chunks_mut::<LANES>()
        .0
        .iter_mut()
        .zip(output_validity.as_chunks_mut::<LANES>().0);
    let candidates = candidate
        .as_chunks_mut::<LANES>()
        .0
        .iter_mut()
        .zip(candidate_validity.as_chunks_mut::<LANES>().0);
    let currents = current
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(current_validity.as_chunks::<LANES>().0);
    let retained = retained
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(retained_validity.as_chunks::<LANES>().0);
    let chunks = outputs.zip(candidates).zip(currents).zip(retained);
    let processed = chunks.len() * LANES;
    for (
        (((output, output_validity), (candidate, candidate_validity)), (current, current_validity)),
        (retained, retained_validity),
    ) in chunks
    {
        let output = (output as &mut dyn Any).downcast_mut().unwrap();
        let candidate = (candidate as &mut dyn Any).downcast_mut().unwrap();
        let current = (current as &dyn Any).downcast_ref().unwrap();
        let retained = (retained as &dyn Any).downcast_ref().unwrap();
        subtract_chopped::<CURRENT_FRINGED>(
            (output, output_validity),
            (candidate, candidate_validity),
            (current, current_validity),
            (retained, retained_validity),
        );
    }
    processed
}

/// Subtract the reference from each finite, valid sample. Write positive zero
/// and false for inactive, nonfinite or overflowing lanes. Return the valid count.
/// Callers with unmasked exceptions must use scalar operations if store order
/// before a trap is observable.
#[cfg(not(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
)))]
#[inline]
#[target_feature(enable = "avx2")]
fn subtract_finite(
    output: &mut [f32; LANES],
    output_validity: &mut [bool; LANES],
    difference: &[f32; LANES],
    validity: &[bool; LANES],
    reference: &[f32; LANES],
) -> usize {
    // SAFETY: AVX2 is enabled. Unaligned loads/stores stay within the arrays.
    // The flag store writes exactly eight one-byte Bool representations (0/1).
    unsafe {
        let samples = _mm256_loadu_ps(difference.as_ptr());
        let reference = _mm256_loadu_ps(reference.as_ptr());
        let input_flags = _mm256_cvtepu8_epi32(_mm_loadl_epi64(validity.as_ptr().cast()));
        let masked = _mm256_cmpeq_epi32(input_flags, _mm256_setzero_si256());
        let inactive = _mm256_or_si256(masked, nonfinite_lanes(samples));
        let values = subtract_active(samples, reference, inactive);
        let invalid = _mm256_or_si256(inactive, nonfinite_lanes(values));
        _mm256_storeu_ps(
            output.as_mut_ptr(),
            _mm256_andnot_ps(_mm256_castsi256_ps(invalid), values),
        );
        write_validity(output_validity, invalid);
        LANES - (_mm256_movemask_ps(_mm256_castsi256_ps(invalid)) as u32).count_ones() as usize
    }
}

/// Stage the current chopped pixels and write the rolling signed difference.
///
/// The retained validity must already exclude non-finite values. Callers
/// must use scalar processing when floating-point exceptions are unmasked.
#[cfg(not(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
)))]
#[inline]
#[target_feature(enable = "avx2")]
fn subtract_chopped<const CURRENT_FRINGED: bool>(
    (output, output_validity): (&mut [f32; LANES], &mut [bool; LANES]),
    (candidate, candidate_validity): (&mut [f32; LANES], &mut [bool; LANES]),
    (current, current_validity): (&[f32; LANES], &[bool; LANES]),
    (retained, retained_validity): (&[f32; LANES], &[bool; LANES]),
) {
    // SAFETY: The enabled target supports all intrinsics and unaligned
    // accesses stay within the arrays.
    unsafe {
        let current = _mm256_loadu_ps(current.as_ptr());
        let retained = _mm256_loadu_ps(retained.as_ptr());
        let current_flags = _mm_loadl_epi64(current_validity.as_ptr().cast());
        let retained_flags = _mm_loadl_epi64(retained_validity.as_ptr().cast());
        let zero = _mm256_setzero_si256();
        let current_invalid = _mm256_or_si256(
            _mm256_cmpeq_epi32(_mm256_cvtepu8_epi32(current_flags), zero),
            nonfinite_lanes(current),
        );
        let inactive = _mm256_or_si256(
            current_invalid,
            _mm256_cmpeq_epi32(_mm256_cvtepu8_epi32(retained_flags), zero),
        );
        let (fringed, unfringed) = if CURRENT_FRINGED {
            (current, retained)
        } else {
            (retained, current)
        };
        let values = subtract_active(fringed, unfringed, inactive);
        let invalid = _mm256_or_si256(inactive, nonfinite_lanes(values));
        _mm256_storeu_ps(
            output.as_mut_ptr(),
            _mm256_andnot_ps(_mm256_castsi256_ps(invalid), values),
        );
        write_validity(output_validity, invalid);
        _mm256_storeu_ps(candidate.as_mut_ptr(), current);
        write_validity(candidate_validity, current_invalid);
    }
}

#[cfg(not(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
)))]
#[inline]
#[target_feature(enable = "avx2")]
fn subtract_active(samples: __m256, reference: __m256, inactive: __m256i) -> __m256 {
    // SAFETY: AVX2 is enabled.
    unsafe {
        let samples = _mm256_andnot_ps(_mm256_castsi256_ps(inactive), samples);
        let reference = _mm256_andnot_ps(_mm256_castsi256_ps(inactive), reference);
        // An opaque subtraction prevents LLVM from moving it before sanitization.
        let values: __m256;
        asm!(
            "vsubps {values}, {samples}, {reference}",
            samples = in(ymm_reg) samples,
            reference = in(ymm_reg) reference,
            values = lateout(ymm_reg) values,
            options(nostack, nomem),
        );
        values
    }
}

#[cfg(not(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
)))]
#[inline]
#[target_feature(enable = "avx2")]
fn write_validity(output_validity: &mut [bool; LANES], invalid: __m256i) {
    // SAFETY: AVX2 is enabled. The store writes eight valid Bool bytes (0/1).
    unsafe {
        let flags = _mm256_andnot_si256(invalid, _mm256_set1_epi32(1));
        let flags = _mm_packus_epi32(
            _mm256_castsi256_si128(flags),
            _mm256_extracti128_si256::<1>(flags),
        );
        _mm_storel_epi64(
            output_validity.as_mut_ptr().cast(),
            _mm_packus_epi16(flags, flags),
        );
    }
}

#[cfg(not(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
)))]
#[inline]
#[target_feature(enable = "avx2")]
fn nonfinite_lanes(values: __m256) -> __m256i {
    let mask: __m256i;
    // SAFETY: AVX2 is enabled. Comparing only integer exponent bits keeps
    // signaling NaNs and subnormals from affecting floating-point status.
    unsafe {
        let exponent = _mm256_set1_epi32(f32::INFINITY.to_bits() as i32);
        asm!(
            "vpand {mask}, {values}, {exponent}",
            "vpcmpeqd {mask}, {mask}, {exponent}",
            values = in(ymm_reg) values,
            exponent = in(ymm_reg) exponent,
            mask = out(ymm_reg) mask,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    mask
}

/// Subtract the reference from each finite, valid sample. Write positive zero
/// and false for inactive, nonfinite or overflowing lanes. Return the valid count.
/// Callers with unmasked exceptions must use scalar operations if store order
/// before a trap is observable.
#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline]
fn subtract_finite(
    output: &mut [f32; LANES],
    output_validity: &mut [bool; LANES],
    difference: &[f32; LANES],
    validity: &[bool; LANES],
    reference: &[f32; LANES],
) -> usize {
    // SAFETY: The required AVX-512 features are enabled. Unaligned loads/stores
    // stay within the arrays, with 0/1 in every output Bool byte.
    unsafe {
        let samples = _mm512_loadu_ps(difference.as_ptr());
        let reference = _mm512_loadu_ps(reference.as_ptr());
        let input_flags = _mm_loadu_si128(validity.as_ptr().cast());
        let active =
            _mm_cmpneq_epi8_mask(input_flags, _mm_setzero_si128()) & !nonfinite_mask(samples);
        let values = subtract_active(samples, reference, active);
        let valid = active & !nonfinite_mask(values);
        _mm512_storeu_ps(output.as_mut_ptr(), _mm512_maskz_mov_ps(valid, values));
        write_validity(output_validity, valid);
        valid.count_ones() as usize
    }
}

/// Stage the current chopped pixels and write the rolling signed difference.
///
/// The retained validity must already exclude non-finite values. Callers
/// must use scalar processing when floating-point exceptions are unmasked.
#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline]
fn subtract_chopped<const CURRENT_FRINGED: bool>(
    (output, output_validity): (&mut [f32; LANES], &mut [bool; LANES]),
    (candidate, candidate_validity): (&mut [f32; LANES], &mut [bool; LANES]),
    (current, current_validity): (&[f32; LANES], &[bool; LANES]),
    (retained, retained_validity): (&[f32; LANES], &[bool; LANES]),
) {
    // SAFETY: The enabled target supports all intrinsics and unaligned
    // accesses stay within the arrays.
    unsafe {
        let current = _mm512_loadu_ps(current.as_ptr());
        let retained = _mm512_loadu_ps(retained.as_ptr());
        let current_flags = _mm_loadu_si128(current_validity.as_ptr().cast());
        let retained_flags = _mm_loadu_si128(retained_validity.as_ptr().cast());
        let zero = _mm_setzero_si128();
        let current_valid = _mm_cmpneq_epi8_mask(current_flags, zero) & !nonfinite_mask(current);
        let active = current_valid & _mm_cmpneq_epi8_mask(retained_flags, zero);
        let (fringed, unfringed) = if CURRENT_FRINGED {
            (current, retained)
        } else {
            (retained, current)
        };
        let values = subtract_active(fringed, unfringed, active);
        let valid = active & !nonfinite_mask(values);
        _mm512_storeu_ps(output.as_mut_ptr(), _mm512_maskz_mov_ps(valid, values));
        write_validity(output_validity, valid);
        _mm512_storeu_ps(candidate.as_mut_ptr(), current);
        write_validity(candidate_validity, current_valid);
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline]
fn subtract_active(samples: __m512, reference: __m512, active: u16) -> __m512 {
    // SAFETY: AVX-512F is enabled.
    unsafe {
        // Inactive lanes have no arithmetic or floating-point exceptions.
        let values: __m512;
        asm!(
            "vsubps {values}{{{active}}}{{z}}, {samples}, {reference}",
            samples = in(zmm_reg) samples,
            reference = in(zmm_reg) reference,
            active = in(kreg) active,
            values = lateout(zmm_reg) values,
            options(nostack, nomem),
        );
        values
    }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline]
fn write_validity(output: &mut [bool; LANES], valid: u16) {
    // SAFETY: The required features are enabled. The store writes sixteen
    // valid Bool bytes (0/1).
    unsafe { _mm_storeu_si128(output.as_mut_ptr().cast(), _mm_maskz_set1_epi8(valid, 1)) }
}

#[cfg(all(
    target_feature = "avx512f",
    target_feature = "avx512bw",
    target_feature = "avx512vl"
))]
#[inline]
fn nonfinite_mask(values: __m512) -> u16 {
    let mask: u16;
    // SAFETY: AVX-512F is enabled. Compare integer exponent bits without
    // raising floating-point exceptions.
    unsafe {
        let exponent = _mm512_set1_epi32(f32::INFINITY.to_bits() as i32);
        asm!(
            "vpandd {scratch}, {values}, {exponent}",
            "vpcmpeqd {mask}, {scratch}, {exponent}",
            values = in(zmm_reg) values,
            exponent = in(zmm_reg) exponent,
            scratch = out(zmm_reg) _,
            mask = lateout(kreg) mask,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    mask
}

/// Runtime-checked FP32 row operations. Each lane accumulates a separate column
/// in increasing inner-coordinate order, just like the scalar implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Avx512Rows(());

impl Avx512Rows {
    /// Require both processor and OS support for ZMM registers.
    pub fn detect() -> Option<Self> {
        std::is_x86_feature_detected!("avx512f").then_some(Self(()))
    }

    /// Add one history row to independent compensated Float64 sums. With a
    /// mean row, accumulate squared residuals instead. Return the processed
    /// prefix length so the caller can finish any tail with the same recurrence.
    pub fn add_compensated(
        self,
        values: &[f32],
        means: Option<&[f64]>,
        totals: &mut [f64],
        errors: &mut [f64],
    ) -> usize {
        let n = values.len();
        if n < 8
            || totals.len() != n
            || errors.len() != n
            || means.is_some_and(|m| m.len() != n)
            || !exceptions_masked()
        {
            return 0;
        }
        // SAFETY: detect checks AVX-512F and the rows have equal lengths.
        unsafe { Self::add_row(values, means, totals, errors) }
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn add_row(
        values: &[f32],
        means: Option<&[f64]>,
        totals: &mut [f64],
        errors: &mut [f64],
    ) -> usize {
        let mut i = 0;
        let sign_mask = _mm512_set1_epi64(i64::MAX);
        while i + 8 <= values.len() {
            // SAFETY: each row has at least eight elements at i. All
            // loads and stores allow unaligned addresses. Rows are disjoint.
            unsafe {
                let v = _mm512_cvtps_pd(_mm256_loadu_ps(values.as_ptr().add(i)));
                let x = match means {
                    Some(m) => {
                        let d = _mm512_sub_pd(v, _mm512_loadu_pd(m.as_ptr().add(i)));
                        _mm512_mul_pd(d, d)
                    }
                    None => v,
                };
                let sum = _mm512_loadu_pd(totals.as_ptr().add(i));
                let next = _mm512_add_pd(sum, x);
                // Neumaier compensation, preserving the scalar tie rule.
                let abs =
                    |v| _mm512_castsi512_pd(_mm512_and_si512(sign_mask, _mm512_castpd_si512(v)));
                let larger = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(abs(sum), abs(x));
                let a = _mm512_sub_pd(sum, next);
                let b = _mm512_sub_pd(x, next);
                let error = _mm512_mask_add_pd(_mm512_add_pd(b, sum), larger, a, x);
                let corrected = _mm512_add_pd(_mm512_loadu_pd(errors.as_ptr().add(i)), error);
                _mm512_storeu_pd(totals.as_mut_ptr().add(i), next);
                _mm512_storeu_pd(errors.as_mut_ptr().add(i), corrected);
            }
            i += 8;
        }
        i
    }

    /// Multiply two row-major matrices without scratch. Return false if the
    /// scalar implementation should be used instead.
    pub fn multiply(self, a: &[f32], b: &[f32], out: &mut [f32], width: usize) -> bool {
        if width < 16 || !exceptions_masked() || !b.len().is_multiple_of(width) {
            return false;
        }
        let inner = b.len() / width;
        if inner == 0
            || !a.len().is_multiple_of(inner)
            || (a.len() / inner).checked_mul(width) != Some(out.len())
        {
            return false;
        }
        // SAFETY: detect checks AVX-512F. The products above establish complete rows.
        unsafe { Self::rows(a, b, out, width, inner) };
        true
    }

    #[target_feature(enable = "avx512f")]
    unsafe fn rows(a: &[f32], b: &[f32], out: &mut [f32], width: usize, inner: usize) {
        for (row, dst) in a.chunks_exact(inner).zip(out.chunks_exact_mut(width)) {
            let mut j = 0;
            while j + 16 <= width {
                let mut acc = _mm512_setzero_ps();
                for (&x, y) in row.iter().zip(b.chunks_exact(width)) {
                    // SAFETY: j..j+16 fits in this complete row. No alignment required.
                    let v = unsafe { _mm512_loadu_ps(y.as_ptr().add(j)) };
                    acc = _mm512_fmadd_ps(_mm512_set1_ps(x), v, acc);
                }
                // SAFETY: dst is exclusive and contains width elements.
                unsafe { _mm512_storeu_ps(dst.as_mut_ptr().add(j), acc) };
                j += 16;
            }
            for col in j..width {
                dst[col] = row
                    .iter()
                    .zip(b.chunks_exact(width))
                    .fold(0.0, |s, (&x, y)| x.mul_add(y[col], s));
            }
        }
    }
}
