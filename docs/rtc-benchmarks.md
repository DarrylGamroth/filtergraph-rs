# Instrument-sized algorithm comparisons on rtc

See the [clean checkout comparison](rtc-clean-main.md) for the 17 CPU and nine CUDA follow-ups. The earlier measurements below included working-directory changes.

1 January 2027. Median µs before → after. Each CPU and completed CUDA result pools 384 calls in three warmed blocks. Kernel time is the union of device kernel intervals per call in a separate 32-call CUPTI pass. Completed calls include dispatch, synchronization and any status transfer. Do not subtract timings from different passes to infer host cost.

The slower column flags a difference greater than 20% of the faster implementation and greater than 0.5 µs on CPU, 8 µs per completed CUDA call or 1 µs of kernels. A dash means the comparison fell below that screen. A profile localizes work. It does not by itself explain the difference between two implementations. The same shapes and numerical acceptance tests ran on both sides. These are individual operations, with ML-LLOWFS excluded.

## CPU

| ID | Operation | Rust | Julia | Slower | Evidence and decision |
|---:|---|---:|---:|---|---|
| 3 | pixel-calibration-row-u16-f32 | 5.66 → 5.65 | 7.12 → 6.98 | Julia | Pixel loads, calibration and stores dominate the Julia profile. An explicit inner SIMD loop took 7.23 µs against 7.12. Kept the original. |
| 6 | region-extraction-f32 | 10.26 → 10.28 | 18.32 → 18.52 | Julia | Rust copies contiguous rows. Julia interleaves the region dimension. Four and sixteen lanes both trailed eight. Kept the public layout. |
| 7 | pixel-selection-f32 | 4.93 → 4.99 | 9.73 → 9.59 | Julia | Coordinate lookup and gather dominate. Replacing grouped selection with scalar gathers lost time. Mutable coordinates still require validation. |
| 8 | pixel-validity-f32 | 2.88 → 2.92 | 2.20 → 2.09 | Rust | Finite-value and mask checks share the streaming loop. 95% of Rust samples were in process. No independent evidence for skipping checks. |
| 11 | pyramid-image-f32 | 7.54 → 6.43 | 4.68 → 4.86 | Rust | Prepared relative pupil offsets remove index work from the Rust detector loop. The shared traversal also serves 28. |
| 12 | pyramid-pupil-image-f32 | 1.25 → 1.25 | 2.01 → 1.97 | Julia | Rust spent 61% in bounded_image_sum. Julia stages a pupil image and computes its normalization. No reduction reordering. |
| 13 | pyramid-pupil-flux-u16-f64 | 1.78 → 0.58 | 0.95 → 0.94 | — | Rust replaced serial floating addition with exact UInt64 row sums, then converts once. Preparation limits the sum to 2⁵³. |
| 14 | pyramid-whitening-u16-f32 | 3.54 → 3.56 | 4.37 → 4.40 | Julia | Pupil loads, centering and scaling dominate. A separate layout conversion would add another full pass. Kept pupil order. |
| 15 | pyramid-pixel-row-f32 | 1.14 → 1.17 | 2.17 → 2.10 | Julia | Row readiness and normalization appear in the Julia profile. Preserved current-row visibility and the ordered mean. |
| 17 | pyramid-readout-measurement-block-f32 | 4.90 → 4.75 | 8.53 → 8.47 | Julia | Julia readout accumulation and finishing accounted for 435 and 213 of 879 samples. Kept the per-pixel readiness checks. |
| 18 | pwfs-row-reconstructor-f32 | 19.27 → 19.80 | 30.70 → 21.96 | — | Rust spent 81% in partition accumulation. Julia now applies the shared four-column ordered update. |
| 19 | pwfs-readout-reconstructor-f32 | 39.85 → 43.65 | 55.70 → 45.78 | — | The grouped matrix update dominated both profiles. Julia now shares 18's update without changing completion order. |
| 28 | bi-o-edge-image-f32 | 7.71 → 6.60 | 4.89 → 4.96 | Rust | Shares Rust's prepared offsets with 11. Normalization and output staging remain. |
| 29 | curvature-paired-channel-f32 | 2.32 → 1.93 | 1.59 → 1.58 | — | Paired Rust traversal now visits adjacent detector channels by column. Per-pair validity and zero handling remain. |
| 33 | dense-vector-reconstructor-f32 | 567.76 → 540.36 | 557.87 → 604.31 | — | Julia sampled OpenBLAS in 842 frames. Rust uses its wide matrix-vector path. The old 20% gap did not repeat. |
| 34 | local-filter-bank-f32 | 1.65 → 1.66 | 2.15 → 2.15 | — | Rank-one gather and local update dominate. The gap is sensitive to the absolute 0.5 µs threshold. |
| 40 | chopped-image-difference-f32 | 11.94 → 12.38 | 17.94 → 15.50 | Julia | Frame copy and validation dominate. A larger validation block did not reliably help. Retained the adjacent frame checks. |
| 42 | scc-pixel-residual-f32 | 9.74 → 9.53 | 14.57 → 14.17 | Julia | Julia scans mutable selection indices before the residual pass. Combining validation flags regressed. Kept separate checks. |
| 43 | scc-spatial-carrier-demodulation-f32 | 116.38 → 32.43 | 95.76 → 30.76 | — | Both implementations skip per-pixel support writes for complete single-tap frames. Partial frames pay a retry. Rejection and recovery tested. |
| 57 | vdm-to-pdm-f32 | 0.49 → 0.50 | 1.32 → 0.95 | — | Julia checks the safe input range with a SIMD reduction. Nonfinite or excessive inputs still use the full projection. |
| 58 | fixed-zero-vdm-to-pdm-f32 | 1.38 → 0.15 | 0.57 → 0.57 | — | Rust detects a contiguous run of fixed sites and performs two copies and a zero fill. Scattered sites retain the general traversal. |
| 63 | pdm-command-f32 | 8.84 → 8.13 | 4.81 → 4.87 | Rust | Rust sampled staging at 65% and slew at 31%. Skip the scratch copy and swap when both radial limits are absent. |
| 68 | pdm-command-power-limit-f32 | 3.51 → 1.77 | 0.49 → 0.49 | Rust | Rust retains ordered initial gain. Eight Float64 lanes check rounded feasibility with a conservative fallback near the limit. 60 bitwise comparisons. |
| 74 | zonal-interaction-matrix-f32 | 42.65 → 41.81 | 30.11 → 29.65 | Rust | Rust decodes four adjacent response pairs together. Eight pairs were slower. Remaining cost includes strided access and staged publication. |
| 75 | hadamard-interaction-matrix-f32 | 55.86 → 55.48 | 69.29 → 57.50 | — | Julia tiles independent measurements. Widths 16, 32 and 64 took 69.29, 56.62 and 63.89 µs. Selected 32. Same butterfly order. |
| 77 | interaction-matrix-stability-f32 | 18.06 → 18.15 | 29.40 → 29.20 | Julia | Julia spent 619 of 892 process samples in ordered column norms. Eight and sixteen columns took 38.81 and 43.15 µs. Kept four. Rust reads adjacent columns. |
| 85 | optical-gain-update-f32 | 1.63 → 1.63 | 1.18 → 1.19 | — | Normalization and gain update dominate. Small absolute gap. Kept the filter and thresholds. |
| 87 | array-statistics-f32 | 4.00 → 4.07 | 6.61 → 5.19 | Julia | Julia reuses the compensated sliding mean computed for the second moment. Cold, finite and exponential paths keep their calculation. |
| 96 | satellite-orders-u16 | 6.15 → 6.33 | 7.77 → 6.83 | — | Satellite extraction, copying and aperture arithmetic dominate. The baseline difference varied near the threshold. No change to aperture order. |

## CUDA including completion

| ID | Operation | Rust | Julia | Slower |
|---:|---|---:|---:|---|
| 13 | pyramid-pupil-flux-u16-f64 | 5.25 → 5.12 | 13.27 → 12.37 | — |
| 28 | bi-o-edge-image-f32 | 13.72 → 13.69 | 22.03 → 20.79 | — |
| 39 | pseudo-open-loop-reconstruction-f32 | 54.83 → 30.33 | 44.13 → 40.66 | Julia |
| 70 | inter-actuator-stroke-limit-f32 | 63.09 → 54.84 | 39.75 → 39.87 | Rust |
| 75 | hadamard-interaction-matrix-f32 | 14.09 → 14.11 | 19.49 → 30.94 | Julia |
| 78 | docrime-excitation-f32 | 4.38 → 4.35 | 14.40 → 11.08 | — |
| 87 | array-statistics-f32 | 14.41 → 14.34 | 23.58 → 22.87 | Julia |
| 92 | aperture-photometry-f32 | 50.54 → 50.52 | 62.28 → 62.42 | Julia |
| 93 | aperture-photometry-u16 | 39.93 → 39.84 | 50.15 → 50.26 | Julia |

## CUDA kernels

| ID | Operation | Rust | Julia | Slower | Evidence and decision |
|---:|---|---:|---:|---|---|
| 13 | pyramid-pupil-flux-u16-f64 | 1.63 → 1.63 | 4.90 → 3.94 | Julia | One kernel each. Julia reduces bounded integer partials for short pupils. Rust still spends less time in the reduction. |
| 28 | bi-o-edge-image-f32 | 5.73 → 5.66 | 13.50 → 12.32 | Julia | Julia checks calibration and input together in one workgroup. Six launches became five. Normalization, output validation and adoption remain separate. |
| 39 | pseudo-open-loop-reconstruction-f32 | 44.55 → 21.50 | 36.03 → 32.32 | Julia | Rust issues tiled loads before ordered arithmetic. Julia combines the three projections and two arithmetic operations into two kernels, retaining separate validation and publication. |
| 70 | inter-actuator-stroke-limit-f32 | 49.22 → 39.52 | 31.07 → 31.04 | Rust | Rust finds candidate stroke edges with ballots and integer minima. The gain kernel fell from 46.66 to 37.02 µs. Julia measured 28.02 µs. |
| 75 | hadamard-interaction-matrix-f32 | 4.80 → 4.48 | 10.82 → 10.85 | Julia | Rust records one kernel. Julia records transform, validation and publication. Device time stayed near 10.8 µs. Completed-call variability is discussed below. |
| 78 | docrime-excitation-f32 | 1.41 → 1.34 | 5.79 → 2.56 | Julia | Julia combines validation, generation and advance for small excitations. Four kernels became one. Both sides retain sequence state. |
| 87 | array-statistics-f32 | 8.13 → 7.87 | 14.98 → 14.05 | Julia | Julia clears the flag at consumption. Five launches became four. Rust has two. History traffic remains in the device path. |
| 92 | aperture-photometry-f32 | 37.19 → 34.82 | 42.47 → 42.46 | Julia | Both use one warp photometry kernel. Float32 Julia device time exceeds Rust even before Julia reads the four-byte status. Copy time alone cannot explain it. |
| 93 | aperture-photometry-u16 | 34.69 → 33.60 | 41.98 → 41.95 | Julia | UInt16 also uses a single warp kernel. The difference persists on device. Kept the reduction and background order. No demonstrated instruction-level cause. |

## Measurement boundaries

- The 29 CPU and nine CUDA cases came from an earlier sweep. Some baseline gaps did not repeat. Differences after a change can also reflect run variability. Timings were collected serially with rtc-run on CPUs 1–7, one caller and one BLAS thread on a Ryzen 9 9950X3D with RTX 3080. Rust 1.101.0 with FMA and Julia 1.13.5 with pedantic CUDA math. No frequency or priority changes.
- Rust timed its instrument-size benchmark with Julia reference fixtures. Captured Julia runs checked outputs against its reset CPU sequence. Matching the reference tests gives regression evidence at these sizes. It is not independent proof of the physical model.
- These are engineering checkout measurements. Both source trees and AdaptiveOpticsCalibration already contained unpublished changes. Timings include that work, including prepared layouts and CUDA paths. Clean staged source was tested separately. The numbers do not describe a checkout of main alone.
- Rust started at 42b3365 and finished at a9101a2. JuliaFilterGraph started at 67e02e6 and finished at 680f80a. AdaptiveOpticsCalibration started at ebbf3f2 and finished at 0b501c0. Each used catalog-throughput in worktrees/rtc-main. The Julia pseudo-open-loop row uses the final focused run.

Total time in the Julia Hadamard kernels stayed within 0.04 µs of baseline. The first-to-last kernel span was 11.01 µs in both traced runs. The slower untraced completion reproduced in reverse order (31.03 µs). The trace itself changes synchronization timing.

In a separate Julia timing pass the median Hadamard launch took 1.84 µs, the four-byte status read including GPU wait took 28.74 µs and final completion and synchronization took 0.40 µs in the last block. That wait includes the graph. It is not the time to transfer four bytes. Alternating the CPU tile width 16, 32, 32, 16 in separate processes gave completed CUDA medians of 19.49, 30.65, 30.93 and 30.68 µs. The longer time also appeared at width 16. The cause of the completion variability remains unresolved. In comparison, fusion on the Julia pseudo-open-loop path reduced launches from 11 to eight and kernel time from 36.03 to 32.32 µs.

[Per-backend counts, medians, p99 and maxima](rtc-timings.csv)

## Workloads and checks

The detector cases use a 352 × 352 image for calibration and extraction (256 regions of 22 × 22), a 224 × 224 alternating selection mask and a 64 × 64 pupil image with four 30 × 30 pupils. Dense reconstruction uses 11,104 inputs and 1,509 outputs. The interaction-matrix workloads have 376 measurements and 212 coordinates. The stroke and power workloads have 2,304 actuators. Photometry uses four spots on a 481 × 481 image. Statistics uses 1,509 elements and a 64-sample sliding window. The timed sequence resets every four frames, so row 87 measures startup. Functional tests also exercise wraparound.

- CPU sampling used Julia Profile and Rust user-space cycle sampling. Rust profiles include process startup. Sample counts identify hot functions, not per-call cost.
- The warmed runs use synthetic signals at instrument dimensions. The GPU comparison uses resident data with status readback where implemented. Upload, controller I/O and simulation are outside the timed call. Captured graph setup and Julia compilation are excluded.
- All 34 unique fixture digests matched the previous sweep across the 38 comparisons. Float32 CUDA checks in the Julia harness allow absolute error 10⁻⁶ plus relative error 8 × 10⁻⁶. Integer and Boolean comparisons are exact. The Rust runner enforces its existing per-case reference tests.
- The isolated Rust workspace and no-default-features suites passed. Device tests covered stroke limiting, temporal control, pseudo-open-loop reconstruction and closed-loop correction. Compute Sanitizer reported no memory, race or synchronization errors in those tests. The Julia device rerun passed detector, statistics, calibration and control checks. The staged AdaptiveOpticsCalibration package passed Pkg.test, including 40 Hadamard tile and tail assertions. Both languages exercise recovery after invalid single-tap SCC frames.
- Juliaup identified 1.13.6 as release and 1.10.14 as LTS. The installed default used for these comparisons was 1.13.5. FilterGraphAlgorithms requires Julia 1.13. LTS compatibility and exact timings on 1.13.6 were not tested.
