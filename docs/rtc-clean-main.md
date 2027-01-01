# Clean checkout comparison on rtc

1 January 2027. All 17 CPU and nine CUDA case IDs from the prior screen were investigated. The tables show clean local main → clean candidate medians. The slower column flags a difference above both 20% of the faster median and 0.5 µs for CPU, 8 µs for completed CUDA or 1 µs for kernels. The candidate still crosses these thresholds in 15 CPU cases, 6 completed CUDA calls and 8 kernel measurements. A flag can change direction after the slower side improves. Unchanged paths also vary across runs.

| Component | Local main | Candidate on profile-main |
|---|---|---|
| filtergraph-rs | 9783937 | bcdcfdd |
| JuliaFilterGraph | 833cdef | 677ccc2 |
| AdaptiveOpticsCalibration | 0b501c0 | fb6a70d |
| adaptive-optics-simulations | 2a8225d | unchanged |

The clean baseline lacked both device photometry entry points in Rust and both capture methods in Julia. A dash before the arrow marks those missing results. Earlier working directories contained unpublished changes. Their timings cannot stand in for main. The candidates include selected implementations from those directories, checked against clean source and the archived fixtures.

## Measurements

- Ryzen 9 9950X3D, RTX 3080, driver 620.70.10. Each run verified the rtc-run CPU mask 1–7 and pinned the calling thread to 1 + ((case ID − 1) mod 7). Single Julia and BLAS threads. No governor changes.
- Rust 1.101.0 release with target FMA. Julia 1.13.5 with CUDA pedantic math. Juliaup listed release 1.13.6 and LTS 1.10.14. The package requires Julia 1.13. Only the installed 1.13.5 was tested.
- The fixtures use instrument dimensions and synthetic calibration and input values. Each timed result pools three warmed blocks of 128 calls. Completed CUDA timing includes launch, status handling and synchronization with resident inputs. Separate CUPTI traces measure the union of kernel intervals per call over 32 calls. Do not subtract these independent medians to estimate host time.
- Completion status and nonfloating outputs must agree. Floating tolerances are 1e−6 + 8e−6 × |reference| for Float32 and 1e−12 + 1e−10 × |reference| for Float64. CPU fixtures were checked after reset against archived data. Device tests include rejected samples, recovery and reset. These checks cover algorithm calls, not instrument replay or hardware qualification.
- CPU profiles localize work in the first candidate. Rust samples include fixture setup. Julia samples cover the process loop. No causal attribution follows from sample shares alone.

## CPU

| ID | Operation | Rust µs | Julia µs | Slower | Profile and decision |
|---:|---|---:|---:|---|---|
| 3 | pixel-calibration-row-u16-f32 | 5.83 → 5.45 | 6.41 → 7.23 | Julia | Row calibration dominates the Rust profile. Julia also spends time loading, applying gain and storing pixels. Preserve row visibility and separate rounding. |
| 6 | region-extraction-f32 | 11.90 → 10.81 | 416.38 → 21.65 | Julia | Julia batches eight editable region origins after a bounds pass. Rust still copies contiguous rows while Julia interleaves the region dimension. |
| 7 | pixel-selection-f32 | 4.98 → 4.99 | 9.22 → 10.04 | Julia | Julia validates editable indices then gathers from a column-major detector in logical row order. The gather accounts for 608 of 756 samples in that path. |
| 8 | pixel-validity-f32 | 2.91 → 2.94 | 1.94 → 2.36 | Rust | The Rust mask loop accounts for 95% of samples. Explicit exponent tests tied is_finite in two paired trials. Retain the readable predicate. |
| 11 | pyramid-image-f32 | 5.69 → 3.30 | 4.78 → 4.82 | Julia | The four-origin map accounted for 26% of Rust samples in the first candidate. Compute bases once per frame, including after origin updates. |
| 12 | pyramid-pupil-image-f32 | 1.28 → 1.25 | 1.95 → 2.01 | Julia | Rust spends 63% of samples in bounded_image_sum. Julia materializes the normalized pupil image. Keep the bounded sum and published mean. |
| 14 | pyramid-whitening-u16-f32 | 3.56 → 1.69 | 4.50 → 4.41 | Julia | The four-origin map accounted for 47% of Rust samples in the first candidate. Compute bases once per frame, including after origin updates. |
| 15 | pyramid-pixel-row-f32 | 1.18 → 2.26 | 2.13 → 2.19 | — | Row readiness and normalization dominate these short calls. Avoid combining rows across a publication boundary. |
| 17 | pyramid-readout-measurement-block-f32 | 5.30 → 5.27 | 8.74 → 8.43 | Julia | Julia samples localize to readout accumulation and finalization. Indexed loads include bounds checks. No evidence supports removing readiness checks. |
| 28 | bi-o-edge-image-f32 | 5.52 → 3.36 | 4.97 → 4.82 | Julia | The Rust four-origin traversal is shared with pyramid imaging. It accounted for 28% of Rust samples. Compute bases once per frame, including after origin updates. |
| 40 | chopped-image-difference-f32 | 12.64 → 12.31 | 16.22 → 18.01 | Julia | Rust stages pixels and subtracts paired frames. Julia stages and validates the chopped pair. Keep the atomic pair transition. |
| 42 | scc-pixel-residual-f32 | 11.25 → 9.11 | 13.95 → 14.34 | Julia | Rust spends 90% of samples in a vectorized finite subtraction. Julia also validates editable selection indices. No unchecked gather. |
| 63 | pdm-command-f32 | 8.37 → 7.24 | 4.91 → 5.73 | Rust | Rust staging and slew accounted for 66% and 31% of samples. Inlining slew reduced both paired medians while preserving subnormal handling. |
| 68 | pdm-command-power-limit-f32 | 1.80 → 1.73 | 0.50 → 0.56 | Rust | Eight initial Float64 lanes took 0.91 instead of 1.72 µs, but changed a boundary output by one ULP. Reject the change. Keep ordered initial gain and parallel feasibility checks. |
| 74 | zonal-interaction-matrix-f32 | 41.83 → 33.95 | 76.62 → 29.91 | — | Julia scans contiguous response pairs. Rust splits four pairs into bounded slices before transposing. Paired trials reduced Rust from 41 to 34 µs. |
| 77 | interaction-matrix-stability-f32 | 69.70 → 18.60 | 124.34 → 29.40 | Julia | Batch independent columns while retaining each norm’s summation order, first-tie selection and failure checks. Rust traverses row-major tiles and Julia uses four column streams. |
| 87 | array-statistics-f32 | 16.42 → 4.09 | 5.12 → 5.17 | Julia | Rust uses compensated Float64 AVX-512 lanes when supported, with a scalar fallback. The history eviction test compares independent windows. |

## Completed CUDA calls

| ID | Operation | Rust µs | Julia µs | Slower |
|---:|---|---:|---:|---|
| 13 | pyramid-pupil-flux-u16-f64 | 5.02 → 5.36 | 12.44 → 11.83 | — |
| 28 | bi-o-edge-image-f32 | 13.73 → 13.90 | 20.92 → 21.00 | — |
| 39 | pseudo-open-loop-reconstruction-f32 | 29.88 → 30.36 | 36.09 → 39.53 | Julia |
| 70 | inter-actuator-stroke-limit-f32 | 46.62 → 54.80 | 827.58 → 39.88 | Rust |
| 75 | hadamard-interaction-matrix-f32 | 169.84 → 13.93 | 395.68 → 30.58 | Julia |
| 78 | docrime-excitation-f32 | 4.16 → 4.09 | 11.15 → 10.00 | — |
| 87 | array-statistics-f32 | 21.55 → 14.32 | 24.86 → 22.79 | Julia |
| 92 | aperture-photometry-f32 | — → 50.52 | — → 62.19 | Julia |
| 93 | aperture-photometry-u16 | — → 39.83 | — → 50.24 | Julia |

## CUDA kernel intervals

| ID | Operation | Rust µs | Julia µs | Slower | Profile and decision |
|---:|---|---:|---:|---|---|
| 13 | pyramid-pupil-flux-u16-f64 | 1.63 → 1.63 | 3.94 → 3.30 | Julia | One warp per pupil regressed to 10.46 µs. Use a 256-thread block with eight warp totals and exact integer accumulation. |
| 28 | bi-o-edge-image-f32 | 5.66 → 5.66 | 12.13 → 12.16 | Julia | Julia records five kernels including separate input validation, output validation and adoption. Rust records two. Preserve stale-calibration priority and failure isolation. |
| 39 | pseudo-open-loop-reconstruction-f32 | 21.25 → 21.34 | 32.19 → 31.07 | Julia | Julia publishes both validated outputs together. Ordered projections and staged validation still cost more than Rust’s two kernels. |
| 70 | inter-actuator-stroke-limit-f32 | 37.95 → 38.85 | 932.19 → 31.04 | Rust | Julia screens edges in a block and retains ordered gain correction. Rust’s gain kernel dominates its two launches. |
| 75 | hadamard-interaction-matrix-f32 | 142.53 → 4.38 | 386.85 → 10.85 | Julia | Use the fast Walsh–Hadamard transform with staged publication. Rust records one kernel. Julia records three including validation and publication. |
| 78 | docrime-excitation-f32 | 1.31 → 1.31 | 2.59 → 1.50 | — | Julia replaces a shared-memory reduction with a block vote before advancing the seed. Both run a single kernel. |
| 87 | array-statistics-f32 | 13.95 → 7.58 | 16.03 → 13.92 | Julia | Smaller workgroups spread the history scan across more SMs. Julia retains separate status, publication and count updates. |
| 92 | aperture-photometry-f32 | — → 33.73 | — → 42.37 | Julia | Added resident Float32 photometry. Both run one warp kernel. The measured gap occurs on device before Julia’s four-byte status copy. |
| 93 | aperture-photometry-u16 | — → 32.58 | — → 41.98 | Julia | Added resident UInt16 photometry. Both preserve first-failure scan order. The single Julia kernel still takes longer. |

## Numerical decisions

The two matrix decoders exclude the DC column and scale only requested coefficients. The butterfly tree changes rounding and intermediate overflow compared with a serial dot product. Tests cover exact Sylvester signs, tile edges, failure without publication and recovery. The calibration package retains its direct decoder. Julia graph execution opts into the existing fast workspace.

Reordering the initial command-power sum reduced the Rust median but changed the last actuator from Float32 bits 8388608 to 8388607 for a 128-element command with a power bound of 0.25. The regression test fails on that trial and passes with the retained ordered gain. The existing guarded parallel check for rounded feasibility remains enabled.

Paired Rust trials measured pyramid imaging at 6.46–6.47 → 3.24 µs, whitening at 3.49–3.50 → 1.79–1.80 µs and Bi-O-edge imaging at 6.27–6.30 → 3.27 µs. These changes share the same four pupil offsets throughout a frame without caching them across frames.

## Repeat checks and limits

- Repeating the Rust binaries in candidate, main, main, candidate order gave 1.19 µs for pyramid row processing in every run. Its full-sweep median straddles two different row costs. The apparent slowdown in that sweep did not reproduce, so the unflagged row does not establish parity.
- In those same runs the completed Rust stroke call took 54.78–54.86 µs and the completed pseudo-open-loop call took 30.31–30.38 µs across both builds. The original 46.62 µs stroke baseline was not repeatable. No new Rust stroke kernel is claimed.
- Julia pseudo-open-loop publication now uses one launch for both outputs. Device time improved slightly. Completed calls were slower in the final sweep than in the original baseline. The preceding eight-launch candidate took 40.49 µs, and the seven-launch trial and final build took 39.54 and 39.53 µs. Dispatch and wait costs have not been isolated further.
- The two photometry types still need instruction-level comparison. Timing does not identify an explanation for every cross-language difference. No attempt was made to slow the faster side to equalize results.

## Verification

Rust workspace tests, no-default-feature algorithm tests, formatting and reference checks passed. Fifteen Rust CUDA tests passed across detector graphs, calibration matrices and array statistics. Compute Sanitizer reported zero errors in memcheck and synccheck, and zero hazards in racecheck on those suites. Julia passed focused CPU tests, 917 portable KernelAbstractions assertions and 1,983 CUDA assertions. AdaptiveOpticsCalibration passed its package tests and documentation build. No AMD device was tested.
