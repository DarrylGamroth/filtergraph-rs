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
The typical case changed by less than 1% on each backend.

## Reuse by computation

| Pattern | Reused code and limits |
|---|---|
| Map | The system flat and engineering offset use the same checked addition loop in each language. Each supplies its signed-zero rule. |
| Reduce | A finite scan can return a Boolean. On failure, the offset routines revisit the input in order to diagnose the first error before publishing anything. |
| Map-reduce | Power and pupil sums reuse fixed reduction trees when the accumulator precision and order match. |
| Segmented reduction | The Rust pyramid readout reuses the ordered pupil sum. Centroid moments and aperture background estimates retain their own masks and boundaries. |
| Projection | Corrector allocation and pseudo-open-loop reconstruction share ordered row arithmetic. Sparse, BLAS and wide accumulation paths have different contracts. |
| Gather/scatter | Detector readout shares its coordinate mapping within the family. A frame assembler still owns its coverage and ordering checks. |
| State transition | Staging, commit and discard follow a common protocol. Each filter owns its recurrence and reset. |

## Dense projection follow-up on rtc

From Rust 6b50736 and Julia bcf5058 to Rust 0f2b501 and Julia ff4ca65,
using the same host and timing method as above. For a 212 × 212 dense
projection, each CUDA lane loads 32 independent input and weight pairs
before consuming them in the original FMA order. The remainder uses
groups of eight and a scalar tail. In a separate Julia trial, a plain
32-column loop took 17.41 µs of kernel time and preloading took 14.32 µs.
Both retained a single accumulator per row.

| CUDA median µs | Rust | Julia before | Julia after |
|---|---:|---:|---:|
| Dense corrector, all kernels | 16.32 | 19.33 | 14.59 |
| Dense corrector, completed | 21.93 | 27.70 | 22.93 |
| Sparse corrector, completed | 13.72 | 13.01 | 13.00 |
| Pseudo-open-loop, completed | 30.39 | 38.07 | 30.58 |

Kernel times came from separate CUPTI runs. A four-frame integer
reference verified 1,696 dense command and feedback values. The Julia
GPU test also covers cancellation across tile boundaries, rejection of
a nonfinite input and recovery on the following frame.

Longer Rust CPU repeats compared dc091e2, 6b50736 and 0f2b501.
Pyramid readout took 5.33 → 5.55 → 5.18 µs and system flat took
0.85 → 0.91 → 0.13 µs. Leaky integration took 0.14 µs on all three.
Vector offset retained a small difference (0.185 → 0.20 → 0.20 µs)
with unchanged instruction mnemonics. The cause remains unresolved.

## Corrector launch and completion on rtc

Measured Rust 6826a09 → bbdf806 and Julia 635e43a → 82a3307 on the
RTX 3080 with rtc-run on CPUs 1–7. The earlier kernel times summed all
kernels per call. At 212 × 212 Rust launched a command kernel and a
feedback kernel. Julia initially fused the work into one block.

With 32 threads per block, Rust spread each product over seven blocks.
Total projection time fell from 16.30 to 13.22 µs. Completion stayed
near 21.9 µs until we changed status publication. Julia's existing
multi-block path at 32 lanes took 13.22 µs including validation and
commit, compared with 14.58 µs fused. The fused path won at 64–160
rows and the timings were close at 192. Julia now distributes CUDA
projections when both matrices are dense and both dimensions exceed
192. This crossover was measured on square matrices on one GPU.

Both implementations keep atomic failure updates in device memory. An
ordered final kernel writes the status to a mapped host word. The host
waits for stream completion before reading it. Rust captures this store
for corrector allocation. Julia submits it for device consumers and
retains batched copies for host outputs.

| Completed call, µs | Median before → after | p99 before → after |
|---|---:|---:|
| Dense Rust | 21.93 → 18.60 | 23.11 → 19.16 |
| Dense Julia | 22.40 → 20.06 | 23.22 → 21.06 |
| Sparse Rust | 13.73 → 9.98 | 14.64 → 10.47 |
| Sparse Julia | 13.95 → 11.14 | 14.86 → 15.01 |

The timer covers replay through status validation with resident inputs
and outputs. It excludes transfers of the input vector and both result
vectors. Julia uses the captured graph owner here. The earlier catalog
harness used a separate synchronous copy and an additional stream wait.
Each value pools two warmed runs, 768 calls for Rust and 3,072 for Julia.
The Rust dense run medians were 16.82 and 18.71 µs after the change.
Kernel times come from separate 32-call CUPTI runs. The results do
not isolate the remaining difference in host cost.

The final Julia layout measured 13.15 µs in aggregate in the standalone
kernel trace. The public Julia device callback, including input transfer
and a no-op consumer, fell from 23.53 to 21.06 µs median with zero host
allocation after warmup. These are synthetic corrector measurements.
Both implementations matched the reference commands and feedback on
all four dense inputs. GPU tests also covered rejection and recovery.

## Captured CUDA status on rtc

A device callback can read a single mapped word once the stream completes.
FilterGraphs 0.12.4 prepares a second executable for this path. One store
depends on every terminal node, including both sides of a fork. An
instrumented graph also gets its own device variant when sampling is
enabled. Preparation and GPU graph storage increase. The host executable
keeps the original topology and batched transfers. CUDA.jl versions without
dependency capture, and drivers before 12.3, retain a separate launch.
Borrowed PipeWire streams still use their own copy and completion protocol.

On the same 212 × 212 fixture (rtc, RTX 3080, CPUs 1–7), Julia 1.13.5
with CUDA.jl 6.6.0 alternated the old and new status paths on the same
prepared data. Medians and nearest-rank p99 include acceptance. Each
Julia row contains 6,144 calls per path across two warmed runs.

| Layout | Median µs, separate → captured | p99 µs, separate → captured |
|---|---:|---:|
| Dense | 20.05 → 19.17 | 20.89 → 19.81 |
| Sparse | 11.09 → 10.45 | 14.86 → 11.10 |

Capture won all 48 dense block comparisons. CUPTI showed 1.21 → 0.42 µs
between kernels in total. The public device callback took 20.25 µs median
with zero warm host allocations. Rust 0.4.2 dense run medians were 18.73
and 16.88 µs (384 calls each). Its traced GPU kernel totals also varied
from 14.82 to 13.09 µs. The original 1.46 µs difference may include variation
in device execution. It cannot all be attributed to host overhead.
