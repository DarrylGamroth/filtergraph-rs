#![feature(f16)]
#![no_std]
#![deny(unsafe_code, unsafe_op_in_unsafe_fn, unfulfilled_lint_expectations)]

mod aperture_photometry;
mod array_statistics;
mod assembler;
mod biquad;
mod calibration_matrix;
mod calibration_probe;
mod centroid;
mod chopped_difference;
mod command_conditioning;
mod corrector_allocation;
mod coupled_surface;
mod curvature;
mod detector;
mod differential_pupils;
mod docrime;
mod exposure_mean;
mod group;
mod indexed_reconstruction;
mod mirror_offset;
mod mirror_projection;
mod ml_llowfs;
mod modal_correction;
mod modal_lqg;
mod optical_gain;
mod pdm_limits;
mod piston_correction;
mod progressive;
mod pseudo_open_loop;
mod pyramid;
mod pyramid_blocks;
mod pyramid_reconstruction;
mod projection;
mod reconstruction;
mod reduction;
mod protected_compact;
mod scc_correction;
mod scc_pixel_residual;
mod scc_push_pull;
mod scc_spatial_carrier;
mod scc_weighted_reconstruction;
mod shack_hartmann_summary;
mod signed_calibration;
mod stroke_optimization;
mod temporal;
mod vector;
mod zernike;

// Keep independent loads visible to the PTX compiler. An indexed temporary
// array can spill to local memory. Apply the terms in the original order.
#[inline(always)]
fn ordered_eight<T>(load: impl Fn(usize) -> T, mut apply: impl FnMut(T)) {
    let a = load(0);
    let b = load(1);
    let c = load(2);
    let d = load(3);
    let e = load(4);
    let f = load(5);
    let g = load(6);
    let h = load(7);
    apply(a);
    apply(b);
    apply(c);
    apply(d);
    apply(e);
    apply(f);
    apply(g);
    apply(h);
}

/// Accumulate a column-major matrix row in input order, with the input
/// as the first argument to the caller's multiply-add.
#[inline(always)]
fn ordered_projection(
    input: &[f32],
    parameters: &[f32],
    extent: usize,
    row: usize,
    mut sum: f32,
    combine: impl Fn(f32, f32, f32) -> f32,
) -> f32 {
    // With the prepared 32-bit stride, the last weight bounds the
    // entire tile on the 64-bit device. Issue independent loads ahead
    // of the single FMA chain so cancellation keeps its rounding.
    assert!(extent <= u32::MAX as usize);
    let (tiles, tail) = input.as_chunks::<32>();
    for (i, x) in tiles.iter().enumerate() {
        let w = &parameters[row + i * 32 * extent..];
        assert!(31 * extent < w.len());
        let pair = |j: usize| (x[j], w[j * extent]);
        crate::ordered_eight(
            |j| {
                (
                    pair(j * 4),
                    pair(j * 4 + 1),
                    pair(j * 4 + 2),
                    pair(j * 4 + 3),
                )
            },
            |((a, b), (c, d), (e, f), (g, h))| {
                sum = combine(a, b, sum);
                sum = combine(c, d, sum);
                sum = combine(e, f, sum);
                sum = combine(g, h, sum);
            },
        );
    }
    let mut start = tiles.len() * 32;
    let (groups, tail) = tail.as_chunks::<8>();
    for x in groups {
        let w = &parameters[row + start * extent..];
        assert!(7 * extent < w.len());
        crate::ordered_eight(|j| (x[j], w[j * extent]), |(v, w)| sum = combine(v, w, sum));
        start += 8;
    }
    for (i, &x) in tail.iter().enumerate() {
        sum = combine(x, parameters[row + extent * (start + i)], sum);
    }
    sum
}
