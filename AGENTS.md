# Contributor guidance

Keep numerical plans and workspaces transport-independent. The FGN adapter
maps them to PipeWireAO 5.x FGN ABI 9. The native host owns graph execution. Keep
instrument configurations, calibrations, and hardware qualification in the
downstream deployment that owns them.

Use safe Rust. Use `unsafe` only when strictly necessary. Keep each unsafe
operation as narrow as possible and document why it is needed and how its
safety requirements are met. This rule applies to host and device code.

Preserve scientific names, units, signs, operation ordering, and schema IDs.
Use the [declaration contract](docs/algorithm-declaration-contract.md) and
[scalar property contract](docs/scalar-property-contract.md) when changing
configuration, ports, properties, or runtime state.

Keep the algorithms crate compatible with `no_std` plus `alloc`, and keep
OpenBLAS as the default backend. The workspace Cargo configuration fixes LP64,
one BLAS thread, native scratch locking, and CPU dispatch. See
[BLAS and SIMD integration](docs/blas-simd.md) before changing that boundary.

Run `cargo test --workspace --locked`, `cargo fmt --all --check`, and
`cargo test --locked -p filtergraph-algorithms --no-default-features` for
Rust changes. Use the [FGN guide](docs/fgn-plugin.md) for the native declaration
and shared-library tests. Software tests and native host tests provide separate
evidence from instrument and timing qualification.

## Floating-point arithmetic and kernel fusion

- Use explicit fused multiply-add for floating-point dot products and updates
  that require one rounding. Use Rust `mul_add` (or `Float::mul_add` in
  generic code), CUDA Oxide `fma_rn_f32` for FP32, Julia `fma` and cuTile's
  explicit FMA with nearest-even rounding and gradual underflow. Julia
  `muladd` permits contraction and does not guarantee it.
- Preserve precision, operand order, the reduction tree and documented
  intermediate rounding or rejection points. Keep separately rounded
  operations where required. Do not enable implicit contraction or fast
  math globally. Treat BLAS and other library reductions as distinct
  numerical implementations and validate their results.
- Preserve rounding boundaries through fusion. For the two-axis
  `TIP_TILT_TO_ACTUATORS_V1` projection with FP32 storage, widen both
  operands before multiplication, sum in FP64 and round the projection
  to FP32 before actuator subtraction. Test both sides of the overflow
  midpoint, including the sum of independently finite branches.
- Check the rounding decision against exact arithmetic or an independently
  validated high-precision reference. Round at each specified graph port.
  Report disagreements with the existing backend separately from mathematical
  error. Agreement between two backends alone cannot establish correctness.
- Fuse compatible producer and consumer operations only when all observed
  outputs, input checks, failure precedence, state commits and supervision
  are preserved. Check structural assumptions on every calibration change.
  Prepare and warm GPU specializations before entering the control loop.
- Test cancellation, finite overflow, nonfinite data, threshold boundaries,
  rejection without partial publication and the next valid frame. Compare
  identical inputs against a reference before timing warmed graph replays.
  Use end-to-end latency and deadline evidence for deployment decisions.

## Composable algorithms and execution strategies

* Give each algorithm one scientific contract and a readable reference.
  Share equations, calibration, units, state transitions, rounding boundaries
  and rejection semantics across backends. Parameterize scalar types, shapes,
  strides and storage where the contract allows it. Keep instrument names,
  fixed camera sizes and transport details out of numerical implementations.
* Separate what a graph computes from how it runs. Choose traversal, placement,
  scratch storage and reduction strategy at preparation. Prefer reusable
  operations and existing plan and workspace types. Add a backend specialization
  only for a demonstrated constraint or measured benefit.
* For a private producer and consumer, consider a lazy view, deriving indices
  from geometry, or recomputing cheap values at the point of use. Keep a
  materialized output where observable, shared, needed across transitions,
  or faster because it improves locality. Prove lifetimes and alias safety
  before reusing storage. Keep a general path for unsupported layouts.
* Test each strategy against the same reference and edge cases, including
  parameter replacement, invalid input and recovery. Make numerical changes
  explicit and opt-in. Compare memory footprint, logical traffic, transfers,
  launches and tail latency on the intended backend. Fewer launches or bytes
  alone do not establish that a strategy is faster.

## Profiling and strategy selection

1. State the hypothesis, workload, comparison bound and timed endpoints.
   Warm each strategy first. Include realistic layouts, rates, replacements,
   rejection and recovery. Compare intermediate ports and command histories.
   A reduction can preserve the validity bit and still shift a calibrated
   reference. Never change calibration or relax an error bound to pass a run.
2. Profile an optimized build. Separate acquisition, CPU wakeup, submission,
   transfers, device execution, synchronization, publication and sink acceptance.
   Trace before collecting counters. Restore state for counter replays.
   Use uninstrumented repetitions for latency claims and include every
   scheduled release in deadline and drop accounting.
3. Choose strategies offline or at preparation. Key measured choices by
   architecture, software versions, precision, layout, shape and numerical
   policy. Invalidate a choice when its assumptions change. Keep a tested
   default and keep training, tuning and JIT compilation off the control path.

Aim for comparable Julia and Rust timings for equivalent work. Match the
backend, precision, layout, inputs, outputs, thread budgets, warmup and
timing boundaries. Compare medians, tails, misses and drops over repeated
runs. Investigate gaps larger than run-to-run variation in either direction.
Record the cause or open question before accepting a persistent gap.

### CPU

Prefer immutable plans and borrowed slices. Keep changing state and reusable
scratch explicit. Use contiguous iterators, zipped slices or exact chunks
when appropriate for SIMD. Check extents before zipping and handle tails.
Preserve ordered reductions and rejection rules. Inspect generated code
before claiming vectorization.

Measure allocations, locks, page faults and scheduling before attributing
tails to arithmetic. Use sampling profiles to find the hot loop, then test
stride, locality, vectorization and cache hypotheses with focused counters
where available. Record affinity, SMT placement, frequency policy and BLAS
threads. Compare direct traversal and tiling in the actual storage order.
On Linux, use `perf record` on a representative replay, then `perf stat`
with a small event set for one hypothesis at a time. For wakeup outliers,
correlate scheduling events with the affected frame before tuning a loop.

For host [compiler PGO](https://doc.rust-lang.org/rustc/profile-guided-optimization.html),
first demonstrate a CPU bottleneck. Build with `-Cprofile-generate`, train on
representative replays, merge with the toolchain's `llvm-profdata` and rebuild
with `-Cprofile-use`. Keep all other flags and dependencies fixed. Compare the
uninstrumented baseline and optimized build on held-out inputs and fault cases.
Check stale-profile warnings and revalidate tails. Do not apply host results
to CUDA Oxide device code.

### CUDA

CUDA builds download and verify the pinned public PTX automatically.
For offline builds or unpublished kernels, follow the
[kernel guide](crates/filtergraph-cuda/kernels/README.md).
Review kernel source and checksum changes together. Keep generated PTX
out of Git. CPU-only builds require no artifact.

Use device events around warmed work and Nsight Systems or CUPTI to locate
copies, idle gaps, submission delays and hidden waits. Synchronize at the
measurement boundary. Use Nsight Compute on a specific hot kernel when
available. Check coalescing, memory throughput, register pressure and
occupancy. Prefer device-resident intermediates between dependent stages.
Study branch overlap only for independent work, including the cost of joins.
Compare complete graph replay with and without fusion. A separate parallel
gather can outperform a strided read inside a serial reduction.

### Cross-backend comparisons

AMDGPU comparisons currently use Julia. Record the exact architecture and
ROCm stack. Verify wavefront and library support separately and use a HIP
timeline where available. On integrated devices check concurrent CPU and GPU
traffic before attributing a regression to a kernel.

## Algorithm documentation

- Give each scientific declaration a concise operation summary. Describe the
  equation, coordinate order, units, sign, precision and rounding boundaries
  where they affect results. Link to the plan, workspace and failure details
  for checked execution. Keep configuration help specific to the choices a
  caller makes, including calibration ordering and coupled constraints.
- Generate the reference from the public catalog. Preserve exact labels,
  field and port order, defaults, update classes, element types, parameter
  roles, metadata sources and conditional publication. Explain required
  sample facts and shape-dependent schemas alongside the algorithm.
- Distinguish a write to caller storage from graph publication. Document
  when a step holds, defers, rejects or commits state and what reset does.
  Test a short valid, rejected or deferred, then recovered sequence for
  stateful families. Check status at rounding and threshold boundaries.
- Review corresponding Rust and Julia contracts together. Identify intentional
  differences and qualify backend availability separately. Regenerate the
  package reference and run its drift check whenever declarations change.

Run `python3 scripts/generate_algorithm_reference.py` and repeat with
`--check`. Document configuration types and fields inside the declaration
macro so the same help is available in rustdoc.

List each declaration once in `docs/algorithm-families.toml`.
Keep the family and selection guidance aligned across the two packages for
shared operations. Group related implementations behind common numerical
primitives. Preserve declarations with distinct units, schemas, state or
publication semantics. Verify consumers and a migration path before retiring
a label. Family order is for navigation only and must not alter execution.
