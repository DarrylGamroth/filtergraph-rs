# Shared arithmetic in the algorithm catalog

Reviewed on 2027-01-01 against the 98 benchmark cases. The ranges refer to
the benchmark IDs. They group several input formats and streaming variants
of the same equation. The decision applies to CPU and CUDA where available.

## Choosing a primitive

* Use a finite-value reduction when every sample must be finite and a
  single Boolean is enough. Rust locates the first offending coordinate
  on failure when the caller needs it. Julia keeps short-circuit traversal
  for general array wrappers. Leave combined validation and computation
  together when they already share a pass.
* Use the fixed reduction tree only for compatible precision, lane order
  and overflow handling. Keep masks, denominators and rejection rules
  in the algorithm.
* For an ordered projection, preserve the accumulator seed and column
  order. In particular, stage feedback starts with the previous residual
  and subtracts each product with an FMA. Computing a complete dot first
  can lose a small term during cancellation. Keep separate rounding where
  the algorithm calls for it. Vectorize across independent rows.
* Leave state transitions, partial-frame completion and publication with
  the caller. On GPU, keep validation fused with an existing kernel when
  a separate reduction would add a launch or synchronization.

## Disposition

| IDs | Family | Decision |
|---|---|---|
| 1–8 | Pixel calibration, assembly, extraction, selection and validity | Keep the existing maps and gathers. Region boundaries, ordering and output masks differ. |
| 9–12 | Centroids and pyramid signals | Retain the existing moment and pupil reductions. Reuse the final tree after the pyramid overflow check. |
| 13–14 | Pupil flux and whitening | Keep integer accumulation and normalization precision specific to the sensor. |
| 15–19 | Progressive pyramid processing | Keep the column accumulator and shared validation. Only complete rows advance the measurement count. |
| 20–27 | Shack–Hartmann | Share the centroid and column operations. Keep subaperture masks, summaries and readout ordering local. |
| 28–31 | Bi-O-edge, curvature and Zernike | Reuse compatible finite scans and pupil reductions. Keep sensor normalization local. |
| 32 | ML-LLOWFS | Excluded from comparison. |
| 33–39 | Dense, local, regularized, piston, compact, incremental and pseudo-open-loop reconstruction | Share finite scans and compatible row projections. Keep BLAS, stencils, packed weights and intermediate rounding where required. |
| 40–46 | Chopped differences and SCC | Reuse frame checks. Preserve differencing order, FFTs, weighted solves and prepared correction. |
| 47–54 | Delay, exposure, filters and feedback | Share finite checks and ordered products where applicable. Keep recurrence, gating, reset and commit local. |
| 55 | Corrector allocation | Share ordered command and residual projections. Preserve sparse signed-zero fallback and previous stage feedback. |
| 56–60 | Mirror projections | Keep prepared sparse, wide and dense products. Share finite checks without changing coordinate maps. |
| 61–67 | Offsets, commands and conditioning | Share frame checks. Reuse the clamped demand if no slew or projection can move it. Keep feedback validation before publication. |
| 68–70 | Power, null modes and stroke limits | Keep deterministic wide sums for power and null modes. Validate stroke inputs independently of the constraint iteration. |
| 71–77 | Push-pull and interaction matrices | Share finite scans. Preserve pattern generation, transform order and differencing boundaries. |
| 78–82 | DO-CRIME | Share sample checks. Preserve generator state, covariance updates, conditioning, factorization and solves. |
| 83–86 | Optical gain | Keep the phase and estimator recurrences and guarded updates. |
| 87–89 | Array statistics, Welch PSD, copy | Preserve stable variance updates, window overlap, FFTs and direct copies. |
| 90–93 | Vector maps and aperture photometry | Keep direct vector operations and the combined aperture and background scan. |
| 94–98 | Registration and satellite spots | Keep spatial search, ordered candidate selection and small geometric fits. |

The standard allocation case has one nonzero entry per row. Also test
two dense 212 × 212 maps to exercise full accumulation. Small unit cases cover partial tiles.
Rust retains row-major calibration readback and packs dense columns once.
This costs an additional 4 bytes per dense coefficient, or 359,552 bytes
for both example maps. Sparse maps use the existing single-product storage.
Julia already stores dense columns contiguously.

## Measured checks

The rtc run compared Rust dc091e2 and Julia b260ac6 with the updated
implementations on CPUs 1–7 and an RTX 3080. Each case used one pinned
host thread. Times are median microseconds per warmed call over three
blocks of 128 samples, including completion on CUDA.

| Example | Rust CPU | Julia CPU | Rust CUDA | Julia CUDA |
|---|---:|---:|---:|---:|
| Frame delay | 0.73 → 0.18 | 0.39 → 0.13 | 13.42 → 13.44 | 13.09 → 13.16 |
| Corrector, sparse | 0.67 → 0.5 | 0.93 → 0.75 | 13.76 → 13.71 | 13.04 → 13.0 |
| Corrector, dense | 53.751 → 3.49 | 4.52 → 4.32 | 87.45 → 21.92 | 26.24 → 27.78 |

The 81 cases newly compared and 16 retests passed all 369 available
checks. 94 cases had both CPU implementations and 88 had both CUDA
implementations. Vector conditioning and array copy were Rust-only.
Welch was Julia-only. These synthetic runs test the selected dimensions
and values. They do not measure instrument latency. Repeat outliers
before using small timing differences to select algorithms.

The 2027-01-01 comparison used Rust 74ee9a5 and Julia 24b19da.
The typical case changed by less than 1% on each backend. The dense
CUDA case warrants a follow-up in Julia. Sharing the row loop removed a
manual eight-column unroll, and this case measured about 6% slower.
The measurement alone does not establish the cause.
