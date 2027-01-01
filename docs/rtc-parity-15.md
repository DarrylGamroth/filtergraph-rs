# CPU and CUDA follow-up on rtc

1 January 2027. The prior [clean checkout study](rtc-clean-main.md) was fast-forwarded into local main. This comparison covers the 15 CPU cases and eight CUDA cases flagged in that study. Cases 28 and 87 appear in both sets.

| Repository | Merged main | Measured on parity-15 |
|---|---|---|
| filtergraph-rs | 00fe73d | 4022f78 |
| JuliaFilterGraph | ac4e0ae | 91c0399 |
| AdaptiveOpticsCalibration | fb6a70d | fb6a70d |

The source worktrees in `worktrees/catalog-main` began clean. The separate calibration checkout with local edits stayed at 0b501c0 on `preserve-calibration-edits`. No uncommitted instrument code entered the benchmarks. The harness loaded instrument metadata from adaptive-optics-simulations 2a8225d.

## How to read the results

Each timing is a median in µs. Arrows compare the merged baseline with the candidate. A faster side is named only when the difference exceeds both 20% of the faster median and the absolute threshold. The thresholds are 0.5 µs on CPU, 8 µs per completed CUDA call and 1 µs for device kernels. The screen measures distance between implementations. Making one faster can increase that distance.

The benchmark uses synthetic inputs with instrument dimensions on a Ryzen 9 9950X3D and RTX 3080. The launcher checked the rtc-run worker mask of 1–7 and pinned the calling thread to 1 + ((ID − 1) mod 7). Runs were sequential with single-threaded BLAS, Rust 1.101.0 release with FMA, and Julia 1.13.5 with pedantic CUDA math. Juliaup offered 1.13.6 and the package excludes the 1.10 LTS line. Only the installed 1.13.5 was used. Other users ran jobs on housekeeping CPUs. No frequency or governor changes were made.

Each call median pools three warmed blocks of 128 calls. Separate profiling used rtc-perf for Rust, Julia Profile and 32-call CUPTI captures. Device time is the union of kernel intervals per call. Completed CUDA calls include dispatch, status handling and synchronization on resident data. Independent medians cannot isolate host overhead by subtraction.

## CPU

| ID | Algorithm | Rust | Julia | Faster | Evidence and decision |
|---:|---|---:|---:|---|---|
| 3 | pixel-calibration-row-u16-f32 | 5.49 → 5.34 | 7.41 → 7.47 | Rust | The 176 × 352 row block reads two calibration planes. A SIMD annotation measured 7.51 µs. Keep the existing loop and separate subtraction and multiplication. |
| 6 | region-extraction-f32 | 11.59 → 11.94 | 21.76 → 21.57 | Rust | Eight-region batches cost 20.58 µs with origins first and 21.58 µs at width 16. A 4 × 8 transpose tile cost 53.58 µs. Retain the existing traversal. Julia interleaves the region dimension while Rust copies contiguous rows. |
| 7 | pixel-selection-f32 | 5.14 → 4.96 | 9.99 → 9.48 | Rust | Validate and gather 1,024 coordinates at a time to reuse both index vectors. Blocks of 256 took 9.66 µs. The image gather remains the largest sampled cost. |
| 8 | pixel-validity-f32 | 2.87 → 2.95 | 2.35 → 2.22 | Julia | Grouping Rust mask stores into 64 elements took 2.98 µs. Retain the direct finite predicate. |
| 11 | pyramid-image-f32 | 3.29 → 3.28 | 4.67 → 1.70 | Julia | Julia now traverses dense columns. It verifies editable offsets and retains the 256-lane reduction and wide fallback. The faster side changed. |
| 12 | pyramid-pupil-image-f32 | 1.25 → 1.24 | 2.02 → 2.00 | Rust | Flattening Julia’s indexed staging loop cost 5.13 µs. Retain the per-pupil gather and bounded sum. |
| 14 | pyramid-whitening-u16-f32 | 1.70 → 1.71 | 4.37 → 3.73 | Rust | Check the four editable origins and coefficient length once, then traverse raw columns. Row traversal took 4.38 µs with the same guards. |
| 17 | pyramid-readout-measurement-block-f32 | 5.27 → 5.29 | 8.60 → 8.58 | Rust | A single exceptional-result branch took 8.33 µs. Keep the explicit input and output checks, indexed gathers and block readiness decisions. |
| 28 | bi-o-edge-image-f32 | 3.37 → 3.35 | 4.84 → 1.75 | Julia | Share the Julia dense and masked traversals with pyramid imaging. Stale signatures still take precedence. The faster side changed. |
| 40 | chopped-image-difference-f32 | 11.76 → 12.13 | 17.98 → 16.47 | Rust | Vectorize eligible Julia pairs only after the storage disjointness and finite-operand checks. Preserve the fallback and pair transition. |
| 42 | scc-pixel-residual-f32 | 10.24 → 10.23 | 14.47 → 14.39 | Rust | A separate validity fill measured 14.56 µs after subtraction and 14.42 µs before it. Keep the combined stores and editable-index checks. |
| 63 | pdm-command-f32 | 7.27 → 6.63 | 4.80 → 4.80 | Julia | Select the Rust request slice once. Clamp validated currents in one pass. Bounds are finite at plan construction and both limiters validate their results. |
| 68 | pdm-command-power-limit-f32 | 1.76 → 1.74 | 0.52 → 0.49 | Julia | The [follow-up](#follow-up-on-deterministic-float64-reductions) supersedes the original decision to keep actuator order. |
| 77 | interaction-matrix-stability-f32 | 21.99 → 21.15 | 29.30 → 29.45 | Rust | Julia and the calibration package each check finite windows. A valid-input probe omitting the outer check took 25.55 µs. Direct delegation would throw and allocate on rejection. Eight concurrent columns took 38.64 µs. Keep four. |
| 87 | array-statistics-f32 | 4.07 → 4.12 | 5.18 → 5.15 | Rust | Combining Julia staging with the input scan took 5.17 µs. Retain the compensated moments and publication checks. The short sequence exercises sliding warmup. |

## CUDA

The last two timing columns give Rust / Julia. The repeat used the same implementations with Julia timed first.

| ID | Algorithm | Rust call | Julia call | Repeat calls | Final kernels | Evidence and decision |
|---:|---|---:|---:|---:|---:|---|
| 13 | pyramid-pupil-flux-u16-f64 | 5.10 → 5.32 | 11.74 → 11.75 | 5.17 / 11.87 | 1.60 / 3.30 | A 128-thread Julia reduction took 3.52 µs on device. Keep the 256-thread integer reduction. Julia copies a status word after execution. |
| 28 | bi-o-edge-image-f32 | 13.62 → 13.84 | 20.95 → 20.46 | 13.98 / 20.65 | 5.63 / 11.90 | Use a CUDA block vote for input validation. Julia still stages, validates and adopts across five launches. Rust uses two. |
| 39 | pseudo-open-loop-reconstruction-f32 | 30.40 → 30.37 | 39.41 → 38.05 | 30.32 / 38.13 | 21.28 / 29.57 | Julia completed in 39.63, 39.57, 37.98 and 38.08 µs with 256, 128, 64 and 32 lanes. Use 64 for short projections. Folding validation into producers cost 41.40 µs and unrolling four ordered FMAs cost 49.03 µs. |
| 70 | inter-actuator-stroke-limit-f32 | 54.86 → 54.83 | 39.74 → 39.84 | 54.82 / 39.90 | 37.95 / 31.04 | Rust’s gain search dominates. Both use parallel edge screening with ordered correction. Earlier trials show multiple timing bands. Preserve the first binding edge and stored-command constraints. The cause of the remaining difference is open. |
| 75 | hadamard-interaction-matrix-f32 | 13.86 → 13.98 | 30.61 → 19.44 | 14.12 / 19.66 | 4.29 / 10.85 | Julia spends most device time on the paired Walsh–Hadamard transform. Specializing shared-memory orders saved only 0.10 µs on device. Keep the generic transform and separate validation and publication. |
| 87 | array-statistics-f32 | 14.37 → 14.42 | 22.78 → 22.13 | 14.27 / 22.24 | 7.55 / 13.35 | Use the same 32-thread CUDA geometry for sliding publication as for staging. Separate failure status and count commit preserve state on rejection. |
| 92 | aperture-photometry-f32 | 50.53 → 50.54 | 62.13 → 66.92 | 50.53 / 62.53 | 33.47 / 46.21 | The Float32 gap is in the single warp kernel. Shuffle-XOR and cached disk bounds took 47.20 and 46.66 µs on device. Retain the existing scan and reduction order. |
| 93 | aperture-photometry-u16 | 39.80 → 39.83 | 50.20 → 50.74 | 39.96 / 50.32 | 32.32 / 41.95 | UInt16 photometry uses the same kernel. Shuffle-XOR took 42.94 µs and cached bounds took 41.95 µs on device. Keep the existing code. |

All 15 CPU pairs and eight kernel pairs still cross the screen. The final completed-call gaps crossed it for stroke limiting and both photometry types. Reversing the order of the CUDA runs reproduced the same three flags. Hadamard’s completed-call median moved despite unchanged source and nearly identical kernel time. No speedup is attributed to that change. The Rust stroke gain kernel took 35.55 µs compared with 28.00 µs for Julia’s gain kernel, which follows a separate 1.15 µs validation pass. The captures locate the difference without establishing an instruction-level cause.

## Power limiter

Rust initially preserved actuator order for the Float64 estimate. The faster eight-lane experiment changes the estimate and can move the common gain across a Float32 rounding boundary. Julia’s current CPU implementation matched the parallel variant on both cases below. Exact rational sums of the stored squares satisfy each bound.

| Synthetic input | Bound | Ordered result | Eight lanes | Absolute change |
|---|---:|---:|---:|---:|
| 128 commands, last actuator | 0.25 | 0x00800000 | 0x007fffff | 1.40 × 10⁻⁴⁵ |
| 2,304 commands, first actuator | 0.5625 | 0x3ebfffff | 0x3ebffffe | 2.98 × 10⁻⁸ |

The first command vector starts with one, then 126 copies of 2⁻²⁷ and a final 2⁻¹²⁵. The second starts with Float32 values 0.49999997, 0.005, 0.86601096 and 0.00020044793 followed by 2,300 copies of 2⁻²⁷. The second power margins were 6.37 × 10⁻⁸ and 8.60 × 10⁻⁸. Neither example establishes a general one-ULP bound. The earlier 0.81 µs saving is 0.041% of a 2 ms period per invocation. The follow-up retains the regression cases and the hard power constraint.

### Follow-up on deterministic Float64 reductions

The [shared numerical contract](algorithm-declaration-contract.md#deterministic-float64-reductions-for-physical-dm-command-power) now permits a fixed Float64 reduction tree for
`pdm-command-power-limit-f32`. This supersedes the decision above to retain
actuator order. Rust uses eight partial sums for complete groups of eight,
combines them in lane order, then adds the tail in input order. The same
tree checks projected values after Float32 storage rounding. Ambiguous
comparisons still use exact arithmetic. Julia already used a parallel
reduction. The Float64 command plan and CUDA kernels are unchanged.

We repeated case 68 on `rtc` (Ryzen 9 9950X3D, boost enabled) with Rust
1.101.0 release and FMA, and Julia 1.13.5. Each implementation ran on one
worker at a time under `rtc-run` on cores 1–7. Each core supplied three
blocks of 512 cycles through four 2,304-actuator vectors after warmup.
The table pools 43,008 checked calls per implementation. Times include
validation and writing outputs. Setup and reset are outside the timer.

| CPU implementation | Median (µs) | p99 (µs) | Maximum (µs) |
|---|---:|---:|---:|
| Rust, ordered | 1.730 | 1.780 | 10.570 |
| Rust, eight lanes | 0.910 | 0.940 | 6.551 |
| Julia | 0.480 | 0.560 | 17.600 |

Rust’s median fell by 47% (0.82 µs per invocation). Per-core medians
fell from 1.72–1.74 to 0.91–0.92 µs. The new Rust p99 was 1.39 µs on
core 2 and 0.93–0.94 µs elsewhere. Julia remained faster at the median.
These measurements compare Rust `58af7d9` and `44b5a44` against the
unchanged Julia implementation from `2c82bf5`.

For comparison, the separate RTX 3080 run used 384 completed resident
calls per implementation. Median latency including synchronization was
38.38 µs for Rust and 32.50 µs for Julia. Median kernel activity in a
separate 32-call CUPTI run was 27.072 and 23.744 µs, respectively.

The CPU check covered 741 vectors (300,016 actuator values), including
the four benchmark frames, adjacent Float32 limits, partial groups,
subnormals and extreme magnitudes. An independent integer sum of squares
in units of 2⁻²⁹⁸ verified the stored power bound with no tolerance.
All 177 feasible inputs were unchanged. All 564 projections passed.
Each plan reproduced its output after rejecting a NaN without writing.
Rust and Julia agreed bit for bit on these inputs. Only the two boundary
vectors above differed from the previous Rust plan.

A synthetic feedback check used each boundary vector as the initial request
and target. Each next request was the stored command plus one quarter of
the error to the target, rounded to Float32. Target multipliers were 1,
0.5 and 1.125 for 32 steps each. The old and new Rust plans differed by at
most 2⁻¹⁴⁹ and 2⁻²⁴ in the two runs. The subnormal difference persisted.
The 2,304-element runs ended with identical commands. Julia matched the
new Rust outputs at every step. These are software checks. Instrument
stability and physical mirror response were not measured.

## Verification

CPU fixtures matched the archived reference files byte for byte when regenerated in Julia. Rust checked the shared frames. CUDA outputs were checked against CPU references, including completion and exact integer outputs. Floating tolerances were 1e−6 + 8e−6 × |reference| for Float32 and 1e−12 + 1e−10 × |reference| for Float64. The additional power checks used the production Rust gain and rounding functions and the Julia plan.

Rust algorithm tests passed with default features (773) and without them (761). Julia passed 6,950 focused CPU assertions, 7,217 portable KernelAbstractions assertions and 1,200 CUDA assertions. A separate 60-assertion pixel selection run includes five new checks crossing 1,024-element block boundaries. The portable run preceded the final workgroup-size change, which applies only on CUDA. This study covers software on rtc. It does not qualify a live instrument, a closed loop or an AMD GPU.

## Why Rust spent longer in the CPU power limiter

The previous 1.9× comparison used Rust with `-C target-feature=+fma` and
Julia with host code generation. The Rust loop processed four Float64
values per vector on rtc. Julia processed eight. CPU targeting also changes
scheduling and instruction selection, so the timings cannot isolate the
effect of vector width alone.

In the old Rust release build, 73.5% of sampled user cycles landed in the
power sums. All four fixtures needed a second projection after the initial
rounded vector exceeded the limit. A separate finite-input scan cost about
0.07 µs in an isolated 2,304-element loop. The scan explains only part of
the original gap.

The revised Float32 plan computes 32 independent Float64 partial sums.
It merges halves at strides 16, 8, 4, 2 and 1, then adds leftover elements
in order. A widened Float32 square is exact in Float64, so hardware FMA
can accumulate it with a single rounding. The reduction order can still
change actuator bits. The ordinary x86 path checks finiteness on the
first sum before writing anything. Nonstandard floating-point modes and
the portable fallback retain the preliminary check. A unit gain copies
the original bits. Exact feasibility and the correction rules are unchanged.

1 January 2027. Rust 1.101.0 at `1e9d789` and `bf432e8`, Julia 1.13.5 at
`3e78c22`. All times in µs.

| CPU build | Median | p99 | Max | Reverse median | Reverse p99 | Reverse max |
|---|---:|---:|---:|---:|---:|---:|
| Rust previous, +fma | 0.910 | 0.940 | 6.110 | 0.920 | 0.940 | 6.830 |
| Rust revised, +fma | 0.680 | 0.690 | 4.520 | 0.680 | 0.700 | 5.130 |
| Rust previous, native | 0.630 | 0.660 | 31.550 | 0.630 | 0.690 | 21.190 |
| Rust revised, native | 0.490 | 0.570 | 2.600 | 0.490 | 0.590 | 2.620 |
| Julia | 0.480 | 0.570 | 3.510 | 0.480 | 0.570 | 3.310 |

Each pass pools 43,008 warmed checked calls on a Ryzen 9 9950X3D under
`rtc-run`, one worker at a time on each of cores 1–7. We used catalog case
68, four 2,304-element synthetic frames, three blocks of 512 cycles per
core. Reset and setup were outside timing. Rust order alternated across
cores. Julia ran separately with one thread. The second pass reversed both
the language order and the core sweep. Times are nearest-rank
percentiles. Maxima are observations from this run, not deadline bounds.

For local builds on rtc use `RUSTFLAGS="-C target-cpu=native"` with the
release build. A native build requires a compatible host. The repository
does not impose native instructions on portable builds.

The median fell by 25% for the +fma build and 22% for the native build.
On core 5, an already feasible command took 0.13 µs in both native Rust
and Julia. The exact-bound case (one unit actuator and 2,303 zeros at a
limit of one) took 2.40 µs in native Rust and 1.76 µs in Julia. This case
uses exact feasibility checks. These separate runs used 6,144 calls each.

Independent integer arithmetic in units of 2⁻²⁹⁸ verified all 744 commands
(300,400 actuator values). All 177 feasible commands retained their input
bits and all 567 projected commands met the hard bound. Rust and Julia
matched bit for bit on these cases. Two sparse inputs with tiny values at
strides 8 and 16 changed by one subnormal step from the prior Rust build.
There is no general one-ULP guarantee. Rejection left outputs intact, and
the next valid call reproduced the original output. Two synthetic 96-step
feedback sequences matched at every step. No instrument or CUDA timings
are inferred from the CPU measurements.

### Where exact agreement matters

* Hadamard decoding already accepts the deterministic butterfly tree.
  A Float64 reference and a magnitude-dependent bound cover differences
  from serial sums. Preserving the old sum would rule out that algorithm.
* The [null-mode study](#pdm-stroke-optimization-on-rtc) replaced the
  serial forward projection with a common tree on CPU and CUDA.
* The CUDA [power limiter](../crates/filtergraph-cuda/kernels/src/pdm_limits.rs)
  replays actuator order near a rounding midpoint. The shared contract
  allows a deterministic seed instead. Measure how often replay occurs
  before changing it. The exact bound check is still required.
* Preserve [explicit serial and progressive contracts](algorithm-declaration-contract.md),
  branch decisions, and hard physical limits. A different flux sum can
  change a validity flag. A different binding stroke constraint can change
  the common gain. Neither case can be judged from a per-value tolerance alone.

### PDM stroke optimization on rtc

Catalog case 69 uses four synthetic commands, 2,304 actuators and one
calibrated piston mode. Rust `37bb777` and Julia `3e78c22` are the baselines.
Both implementations now use the same 32-lane Float64 forward projection.
CPU loops visit adjacent columns together. CUDA assigns one warp per mode.
Rust keeps the forward map row-major on upload and replacement. Julia
transposes it once during capture preparation and checks the rounded
coefficients before running the return projection.

| Path | Rust median µs | Julia median µs | Rust p99 µs | Julia p99 µs |
|---|---:|---:|---:|---:|
| CPU | 1.79 → 0.66 | 2.27 → 1.28 | 1.82 → 0.71 | 2.66 → 1.33 |
| Resident CUDA through synchronization | 161.33 → 22.09 | 71.00 → 25.80 | 162.55 → 26.23 | 74.79 → 29.79 |
| CUDA kernel activity | 149.44 → 12.00 | 62.43 → 17.34 | — | — |

The Ryzen 9 9950X3D and RTX 3080 ran under `rtc-run` on CPUs 1–7.
The catalog pins case 69 to CPU 6. Each host measurement covers three
blocks of 128 warmed calls. Input upload and output download are outside
the timed interval. CUPTI recorded 32 separate calls. The Rust forward
kernel alone fell from 147.84 to 10.40 µs. Julia added a validation kernel
and used nine launches per call. A separate CPU sweep ran 6,144 calls per
core per language, one core at a time. Pooled median and p99 were 0.64
and 0.71 µs in Rust and 1.22 and 1.31 µs in Julia.

On the catalog fixture all four paths matched the 9,216 Float32 actuator
values computed with rational dot products and explicit rounding at the
declared boundaries. Additional checks exercised partial warps, up to 33
dense modes with independent coordinate readout, cancellation of products
beyond Float32 range and 96 synthetic feedback steps. Regression tests
cover mode overflow, unchanged output on rejection and recovery. The
checks do not establish a general error bound for arbitrary calibrations
or qualify a live instrument.

### Shared reductions and projections on rtc

The CPU helpers in `algorithms/reduction.rs` map samples lazily into
caller-owned lanes and fold opposite halves. Pyramid and Zernike means use
this complete tree. Compact reconstruction and differential piston reuse
the fold. The power limiter folds full tiles first and adds its remaining
actuators serially, retaining the exact check near the power boundary.
`linear_algebra/gemv.rs` owns the wide row projection used by dense and
mirror paths. It widens both Float32 operands, accumulates with Float64 FMA
and rounds once per output. Its two-input specialization remains in place.

CUDA separates lane accumulation, warp sums and projections. The caller
chooses the layout, accumulator and validation policy. A full warp must
participate and only lane zero consumes the total. Independent moments can
share a shuffle step. The rounded and fused paths still track nonfinite
intermediates separately. These are internal functions. They create no
worker pool, intermediate mapped vector or new graph nodes.

On 2027-01-01 the 16-case catalog comparison against 6ff8bf5 used `rtc-run`
on CPUs 1–7 of a Ryzen 9 9950X3D with an RTX 3080. Each case ran pinned to
one core with native release code, one BLAS thread, 384 warmed calls per
backend and a separate 32-call CUPTI capture. CUDA times include dispatch
and completion. The median of per-case median ratios was 1.012 on CPU and
1.000 on CUDA. Dense reconstruction went from 623.41 to 614.41 µs on CPU
and 105.22 to 105.26 µs on CUDA. The null-mode case went from 0.65 to
0.66 µs and 21.90 to 21.81 µs respectively. The original CPU binary
itself reproduced both timing bands for centroid and piston in repeated
runs. These sub-microsecond differences cannot establish a speedup.

All 16 Rust cases reported zero maximum error against the Julia fixture
outputs on both backends. Tests covered cancellation, incomplete tiles,
multiple rows and exact integer dot products. Both workspace and
no-default-features tests passed, along with 70 selected CUDA tests.
These are synthetic algorithm measurements, with no live instrument I/O.
