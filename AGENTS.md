# Contributor guidance

Keep numerical plans and workspaces transport-independent. The FGN adapter
maps them to PipeWireAO ABI 8. The native host owns graph execution. Keep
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
