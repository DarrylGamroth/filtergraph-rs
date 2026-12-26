# BLAS and SIMD integration

Default builds use OpenBLAS for supported dense matrix–vector multiplication
and use the full feedback matrix. The experimental compact projection feature
can pack feedback coefficients based on their sparsity.

The `blas` feature selects statically linked OpenBLAS 0.3.32 using the CBLAS
API and `cblas` 0.5.0 types for prepared Float32 and Float64 matrix/vector multiplication. It is the
default for the algorithms and production bundle packages; `oxiblas` remains a
compatibility feature alias. There is no production dependency on Julia.
Disabling default features retains ordered scalar GEMV and the algorithms
crate's `no_std` profile. Scientific source still forbids unsafe code.

## Build for AVX2 and FMA

ML LLOWFS inference, SCC pixel residual and chopped-image difference,
Shack–Hartmann centroiding, and pyramid image normalization run in Rust.
To select the tested AVX2/FMA paths in the FGN bundle on an x86-64 host that
supports both features, build with the default Cargo features and these
compiler flags.

```sh
RUSTFLAGS="-C target-feature=+avx2,+fma" \
    cargo build --locked --release -p filtergraph-fgn-bundle
```

Every machine loading that bundle must support AVX2 and FMA. A generic build
without these flags keeps the portable Rust paths available. OpenBLAS
selects its own CPU kernel at runtime independently of the Rust build flags.

## Boundary and build policy

`filtergraph-blas` contains the native backend and its checked CBLAS calls. This name describes the established backend, without introducing
new scientific terminology or changing schemas. Dimensions, compact matrix
extent, input/output lengths, signed integer products, and scratch-size sums
are checked before FFI. Safe borrowed slices provide initialization, lifetime
and output exclusivity. Matrices outside backend integer or stack-scratch bounds use the
scientific scalar fallback. Row-major layout, unit strides, alpha=1 and beta=0
preserve the prepared operation's coordinates and overwrite semantics.

The locked `openblas-src` 0.10.16 dependency builds OpenBLAS from source using
Make, a C compiler and a Fortran compiler; the archive is cached in the user's
OpenBLAS build directory. Workspace Cargo configuration fixes LP64 integers,
one thread, CPU dispatch, and scratch-pool locking. The native crate's build
script rejects missing policy at an external build entry point. In particular,
a single-thread OpenBLAS build still needs locking for concurrent independent
callers. Native source and licenses remain in the dependency cache; dependency
versions and artifact identity accompany validation evidence.

The original OpenBLAS GEMV interface borrows a globally locked scratch pool for
larger matrices, conflicting with CAL-DECL-007. The boundary therefore compiles
the exact pinned vendor `interface/gemv.c` twice with unique private C names
and a 64 KiB stack-scratch cap. The scientific equations and dispatched kernels
are unchanged. It uses CBLAS's enum/LP64 ABI and matches the archive's four
precision build definitions and dispatch configuration; ordinary CBLAS symbols
are neither replaced nor interposed. The vendor source and license stay intact.

Rust admission and both C wrapper builds use `GEMV_STACK_BYTES` from
`crates/filtergraph-blas/src/scratch_limit.rs`. Reserving 128 elements gives
a checked `rows + columns` limit of 16,256 for Float32 and 8,064 for
Float64. Both limits keep scratch, including platform padding and alignment,
below 64 KiB. Admitted calls
cannot enter the native scratch-pool branch. Larger dimensions retain the
ordered scalar path unless the prepared Float32 dense reconstructor owns
workspace for them. Calling threads must provide at least the 64 KiB native
scratch budget plus caller frames, and warm stack pages and BLAS initialization
off the repeated path. This is a bounded stack cost, not a new heap workspace.
The C build enables stack-clash protection where supported.

A prepared Float32 dense reconstructor with a wide LP64 matrix allocates one
aligned workspace per execution owner. Its private C entry calls the same
dispatched OpenBLAS kernel used by the row-major stack interface. The workspace
is sized before replay from the matrix dimensions, with padding for the pinned
kernel interface. Replacing coefficients preserves the shape and reuses the
workspace. Other operation types continue to use their existing scratch policy.

The wrapper allocates no Rust storage and transfers no buffer ownership.
Rust allocator counters alone cannot establish native allocation or syscall
behavior; independent native instrumentation and source review qualify the
private interface. These checks do not establish physical timing or arbitrary
application thread-stack suitability.

## Sparse actuator feedback

`pdm-feedback-to-vdm-f32` can select the bounded sparse-input product with
`sparse_feedback = true`. Feedback and matrix coefficients stay in FP32.
The active calibration sets the input bounds using its smallest nonzero
coefficient and its largest absolute row sum. For a multi-term sum, the
allowed difference from dense FP32 is 1e-11 µm of wavefront plus 2e-4
times the absolute dense coordinate. The reduction checks its error bound
against this tolerance for every output and falls back near cancellation.
Rust reads the original row-major matrix and keeps up to 64 column indices
and weights on the stack. When it declines a frame, the dense operation overwrites every
candidate coordinate. The separate `experimental-compact-projection`
feature skips unused calibration columns and can run under the default
`sparse_feedback = false` setting. Native Rust configuration literals
must supply the Boolean field.

## Dense vector coefficient storage

The `dense-vector-reconstructor-f32` configuration accepts
`coefficient_storage = "fp32"` (default) or `"fp16"`. Ordered vectors and
selected SCC residuals also accept `"structured-fp32"`. Four-pupil inputs
also accept `"fp32-row-major"`. The input and reconstructor schemas determine
the coordinate order before storage is selected. Existing graph configurations
may omit the field. Native Rust configuration literals must
supply it. The declaration's associated plan is now
`DenseVectorReconstructorPlan`. Native callers can use the declaration's
`process` method for any storage mode. Callers requiring direct access
to row-major FP32 coefficients can match `AlgorithmOperationPlan::DenseF32`
or construct a standalone `PreparedGemv<f32>`. Incoming matrix parameters, measurement and output ports use FP32
in every mode. Replacing a parameter prepares a new representation off the
processing path.

A two-column matrix with reconstructor schema
`pipewireao/tip-tilt-to-actuators-f32/1` and `coefficient_storage = "fp32"`
maps the X and Y ramps to actuator coordinates. Both CPU and CUDA widen the
coefficients and inputs before multiplication, accumulate in FP64, then
round once to FP32 at the projection output. A following subtraction uses
that rounded FP32 vector. Replacing the calibration preserves this policy.

The same FP32 storage policy widens a two-coordinate
`CENTER_OF_GRAVITY_OFFSET_V1` to `CONTROLLER_RESIDUAL_ERROR_V1` reconstruction
and a `NATIVE_PDM_CONSTRAINT_FEEDBACK_V1` to `CONTROLLER_CONSTRAINT_FEEDBACK_V1`
projection. Both ports must match. With two inputs the first product is
added to the second using an FP64 FMA. Other feedback rows use 32 FP64
partial sums. Each starts at zero, visits every 32nd column in order with
FMA and then joins its partner at offsets 16, 8, 4, 2 and 1. Output is
checked after conversion to FP32. A product that would overflow FP32 can
cancel safely before that conversion. The subsequent controller masks
operate on the published FP32 values.

For the 32-part feedback sum, CUDA Oxide assigns one warp per block and one
block per output row. Additional blocks cover input validation when the
input has more elements than the row warps have lanes. Each lane loads
up to four coefficient and input pairs together, then accumulates them
in their original order. Standalone and grouped capture use the same
prepared launch dimensions and the same single kernel.

The plan exposes `fp64_accumulation_coefficients()` and reports
`AlgorithmOperationPlan::StoredDenseF32` so an external single-precision
GEMV cannot bypass the rounding contract. Other dense schemas retain their
existing arithmetic.

The FP32 BLAS plan can omit rows containing only positive zero when that
saves at least 64 KiB of coefficient reads per call. Consecutive retained
rows borrow a slice of the original matrix. Other row selections use a
compact matrix and expand the results back into coordinate order when the
extra coefficient storage is no larger than the bytes skipped per product.
Near-dense scattered matrices retain the full product. The
ordinary full product handles extreme inputs, negative-zero-only rows,
nondefault floating-point modes, and matrices without sufficient zero rows.
Changing the product shape can change rounding on retained rows.

The SCC and Shack–Hartmann forms of `dense-vector-reconstructor-f32` support
`coefficient_storage = "fp16"`. Their default `"fp32"` path retains the
original direct GEMV. Native Rust callers constructing their configuration
structs must supply the storage field. Their prepared plan exposes the same
dense operation query for the default coefficient storage.

The pupil form of `dense-vector-reconstructor-f32` defaults to the FP32 pupil product.
`"fp16"` uses the same row-scaled format as the other reconstructors.
`"fp32-row-major"` evaluates four contiguous coefficient rows at a time and
uses the same allocation for the ordinary FP32 fallback. The plan bounds the
difference in summation order to 1e-7 per output coordinate using the
largest absolute row sum and the maximum input magnitude. The bound is
recomputed when the calibration changes. Inputs outside that bound, an
unverified floating-point mode, and builds without BLAS use the ordinary
FP32 product. Both explicit modes execute within the declaration at any
worker count. Native Rust configuration literals must supply the storage
field. Use the declaration's `process` method for all three modes.

`incremental-dense-reconstructor-f32` accepts the same `"fp32"` default and
`"fp16"` option. It reads packed columns in received measurement order,
including on native helper lanes. The FP16 plan owns the packed matrix and
one scale per output row. Its Float32 parameter port retains the original
matrix shape. Native Rust configuration struct literals must supply
`coefficient_storage`. Use `plan.rows()` and `plan.columns()` for graph
dimensions. The direct `IncrementalDenseReconstructionPlan<T>` constructor
and its canonical matrix accessor remain available for native dense callers.

FP16 stores two bytes per coefficient and one FP32 power-of-two scale per row.
The declaration widens and scales each coefficient before ordered FP32 fused
multiply-add, including in host deployments. Half storage changes the fitted
matrix through rounding and can cost more CPU time. Qualify it against the
original calibration before deployment. All repeated paths use caller-owned
output and prepared storage.

`"structured-fp32"` recognizes exact structure in the row-major Float32
matrix at construction and on every rebind. A square diagonal stores one
coefficient per output, or a single coefficient when all diagonal entries
are bitwise equal. An identity copies the input directly and other diagonals
use scalar Float32 products. A selection stores one index per output when
each row contains exactly one `+1` and all remaining coefficients are
positive zero. Selection copies values in declared output order, including
repeated input indices. Both forms preserve the signed zeros produced by
scalar multiplication or copy. A negative-zero diagonal coefficient
participates in the scalar product. A negative zero in a position that
would be omitted prevents compaction. Other patterns use the ordinary FP32
representation and dispatch.
Every input is checked for finiteness, including inputs unreferenced by a
selection. The parameter port still requires the complete matrix with its
original dimensions and schema. A structured plan retains no dense
coefficient copy. Wide plans still reserve shape-compatible dense execution
scratch so an ordinary FP32 matrix can be rebound.

### Optional CUDA feedback tuning

Build `filtergraph-cuda` or the [FGN CUDA plugin](fgn-plugin.md) with the
`cutile` feature. The host needs the cuTile compiler `tileiras` for tile
candidates. Set `CUTILE_TILEIRAS_PATH` to its executable if needed. The
ordinary `cuda` build retains the CUDA Oxide kernel alone.

When preparing a controller feedback projection, the tuner compares the
CUDA Oxide kernel with two cuTile implementations on the selected device
at the actual matrix dimensions. Both tile kernels read 128 elements at
a time and keep 32 ordered FP64 partial sums. One lets the compiler
choose the physical worker count and the other requests a single warp.
The existing dense validator follows each tile kernel on the same stream.
Two-column projections and other reconstruction schemas bypass tuning.

Each trial uses private input, calibration, output and status buffers.
Candidates must reproduce the CUDA Oxide result on a bounded input and
pass checks for overflow, nonfinite input priority, retained publication,
cancellation where applicable and recovery. An unsupported compiler option
or numerical mismatch excludes that candidate. Driver and capture errors
propagate. After 16 warmups, the tuner compares median wall time over 41
synchronous single-frame replays per eligible candidate. This includes
standalone status readback. Contention can affect the choice. Grouped
execution uses the same decision and reads the group's actual input link.

Inspect `CudaDenseVectorReconstructor::feedback_kernel()` after preparation.
The choice is local to that prepared node. Calibration updates of the same
shape retain it. Replay never compiles, times candidates or selects kernels.
Rebuilding the node measures again. Check end-to-end deadlines separately.

To test every candidate, including group rebinding, on a CUDA host with
one-warp compiler support, run

```sh
cargo test --locked -p filtergraph-cuda --features cutile --lib \
    --test reconstruction --test execution_group -- --include-ignored --test-threads=1
```

## Execution and numerical behavior

In the FP32 profile, BLAS owns the complete DenseF32 operation at every PipeWire worker count.
The host's existing scalar dense callback otherwise bypasses the backend even
with one lane. Selecting BLAS consistently also preserves the declaration
contract's worker-count invariance; dense helper parallelism is unavailable in
this profile. The no-BLAS profile retains the existing host callback for row-major FP32 storage. Other
specialized host lane routes retain their established dispatch.

Full GEMV may group or fuse reductions differently from scalar code. JFG is
the scientific authority; accepted output tolerances, whole-call rejection,
recovery, state and publication remain qualification gates. Progressive AXPY
retains separate multiply/add SIMD because fusing an overflowing product can
change JFG's accepted/rejected outcome. No gains or coefficients change.

Vector linear combination now computes into its existing disposable scratch
before checking for nonfinite results and copying to output. It retains input
validation and separate arithmetic operations. Rejected output remains
unpublished; scratch contents have no mathematical history. Leaky integration,
UInt16 pixel calibration and AXPY already emit packed SIMD. Float32 image
calibration retains its logical-coordinate rejection precedence.

## Compact reconstruction

The native CPU plan checks AVX-512F and OS support at workspace preparation.
On x86-64 with the default BLAS feature, the two row-major contractions use
16-column FP32 FMA groups when supported and floating-point exceptions are
masked. Each output follows the scalar inner-coordinate order. Short rows,
tails and other targets use scalar FMA. No global target flag is required.
Use `CompactWorkspace::use_scalar` for an independent dispatch check.
The CUDA plan uses cuBLAS in pedantic mode for the two contractions and
residual projection. Its reductions can round differently from CPU execution.

For a larger resident CUDA graph, begin capture on the stream borrowed from
`CudaCompactReconstructor::stream_handle` with its CUDA context current.
Write the entire input at `input_device_address` in stream order, call
`capture_projection` once during capture and consume its scratch output
in the same graph. Keep the owner exclusively available until replay has
synchronized and every derived graph has been destroyed.

Initialize the returned device status word to `u32::MAX` before the first
launch in each batch. A nonfinite input lowers it to 1 and a nonfinite
output lowers it to 2. Check after synchronization and reject the whole
batch on failure. Downstream scratch state must be disposable until that
check. This path leaves the standalone publication unchanged. Use `process`
when a caller needs validation and publication on every frame.
