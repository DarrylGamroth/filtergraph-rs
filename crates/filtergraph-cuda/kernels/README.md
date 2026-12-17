# FilterGraph CUDA kernels

This standalone Rust crate builds the FilterGraph device kernels with the
native CUDA Oxide codegen backend from [NVIDIA/cuda-rust] at revision
`acce4737795773a89c2fb8d6e737566f4bfcdede`. The recipe uses Rust 1.99.1 and
its LLVM tools to emit PTX ISA 7.0 for `sm_75`. The pinned backend requires
`sm_75` for the normalization kernel's explicit round-to-nearest division.

## Build with the public PTX

From the repository root, run

```sh
cargo build --locked --release -p filtergraph-cuda --features cuda
```

The CUDA build script reads the [reviewed SHA-256](filtergraph.ptx.sha256).
On a cache miss it downloads `filtergraph.ptx` from the public GitHub release
`ptx-<SHA-256>` over HTTPS. No GitHub login or CLI is required. It checks the
bytes before caching them and verifies cached files before embedding them.
The trust anchor is the checksum in this checkout. The release also includes
a checksum file for manual downloads.

The cache defaults to `$CARGO_HOME/filtergraph-rs/ptx/<SHA-256>.ptx`
(under `~/.cargo` when `CARGO_HOME` is unset). Set `FILTERGRAPH_PTX_CACHE` to an absolute
directory to relocate it. A corrupt entry fails the build. Remove that
entry and rebuild online to replace it. CPU-only builds skip PTX. The
compiled plugin needs no network access or separate PTX at runtime.

### Offline builds

Run the CUDA build once online to populate the cache. `cargo fetch` alone
only fetches Cargo dependencies. The PTX cache survives `cargo clean`.
With dependencies available locally, run

```sh
CARGO_NET_OFFLINE=true cargo build --locked --offline --release -p filtergraph-cuda --features cuda
```

Set `CARGO_NET_OFFLINE=true` to prohibit downloads even on a cache miss.
Cargo 1.100 does not pass the `--offline` flag through to build scripts.
To supply a file directly, set `FILTERGRAPH_PTX` to its absolute path.
This bypasses the cache and download. A missing or mismatched file fails
the build even if a valid cache entry exists.

## Rebuild or change kernels

[GitHub Actions](../../../.github/workflows/cuda-kernels.yml) packages the
device code and checksum as `filtergraph-ptx-<SHA-256>`. Each CI run tests
its own output via `FILTERGRAPH_PTX`. After the checks pass on upstream
`main`, [CI](../../../.github/workflows/ci.yml) publishes new digests as
public release assets and verifies both downloads anonymously. It leaves
existing assets and the latest software release in place.

Dispatch **CUDA kernels** to force a fresh compilation. Normal CI can reuse
the PTX for identical device sources, manifests, build recipe and workflow.
The producer uploads the generated checksum before comparing it with the
pin so an intentional change is available for review even when CI fails.

For a kernel change, inspect the output of the matching workflow run.
Verify the new digest and update `filtergraph.ptx.sha256` in the same PR.
Keep the generated PTX out of Git. To rebuild independently on Linux with
Git, Rustup and a native linker, run

```sh
sh crates/filtergraph-cuda/kernels/build-ptx.sh /var/tmp/filtergraph-oxide
(cd crates/filtergraph-cuda/kernels && sha256sum --check filtergraph.ptx.sha256)
export FILTERGRAPH_PTX="$PWD/crates/filtergraph-cuda/kernels/filtergraph.ptx"
```

The optional second argument to `build-ptx.sh` selects a different PTX
output path. The first build downloads the pinned toolchain and locked
dependencies. The build directory holds the compiler checkout, isolated
toolchain and intermediates. Generation requires neither a GPU nor CUDA
development headers.

## ML-LLOWFS inference

The 20 × 20 SimpleChains preset uses the first warp for statistics. It
preserves the historical order of each of the four FP32 reductions, including
the two initial pixels, four groups of eight accumulators and the scalar tail.
All 32 lanes vote on input validity before any flux check. Lane zero publishes
the result.

Structured models use a full warp for FP64 statistics, including on 20 × 20
crops. The warp first sums the pixels, then the FP32 flux fractions. Each
pass may use contiguous detector order when the FP32 magnitudes prove that
every FP64 partial sum is exact. Otherwise lane zero replays the compensated
sum in column order. The sample deviation uses explicit FP64 FMA. If its
rounding bounds disagree in FP32, lane zero replays the ordered FMA chain.
The separate normalization kernel keeps the original FP32 centering and
division boundaries. Both kernels use the existing statistics and status
buffers.

Dense layers overlap independent weight loads while accumulating each
neuron in the original FMA order. The last incomplete group of weights
uses the same scalar update. No additional device workspace or library is
required.

## Kernel and launch safety

Each entry declares `#[kernel]` and a `#[launch_contract]` with a 256 × 1 × 1
block. Elementwise kernels use a one-dimensional domain. The pupil flux
reduction uses the second grid dimension to select the pupil. The sidecar
compiler emits the block requirement in PTX as `.reqntid`.

Use read-only slices for inputs and `DisjointSlice` with a thread index for
one-writer-per-element outputs. Use typed device atomics for shared status and
scatter destinations. The readout map still determines where each detector
pixel belongs. Its scatter stores the FP32 bit pattern once, including the
sign of zero. Local accumulators and prepared, read-only calibration stay in
ordinary Rust types.

Positive frame delay validates all input workgroups before a second kernel
updates the ring. Each coordinate keeps its own cursor and owns its entries
in the ring. Ring accesses use typed `DeviceAtomicU32` words to preserve the
Float32 bit patterns. Reset clears the cursors to reprime from the construction
value. Integration kernels use separate candidate and committed buffers and
record the highest-priority numerical failure in the shared status word. The
biquad cascade stores pairs of Float32 section states in device words, each
owned by the lane for its mode. Exposure mean validates the whole overlapping
input before a second kernel updates the resident Float64 sums. Each lane
owns its sum and its candidate output coordinate.

The validity-gated integrator records an accepted hold in the status word
when any measurement-validity byte is zero. A second kernel reads that
status after all validity workgroups finish. A hold copies the previous
correction and state to the candidate publication.

The kernel crate denies `unsafe_code` and implicit unsafe operations in
unsafe functions. Each exception has a scoped `#[expect(unsafe_code, reason = ...)]`.
The build rejects an exception once its operation no longer needs it.

| Operation | Requirement |
| --- | --- |
| Pupil flux reduction | All 256 lanes enter CUDA Oxide's cooperative `block_reduce` with the same block-local `SharedArray<u64, 8>`. Each warp contributes one total. |
| Ordered pyramid image mean | All 256 lanes of block zero stage the tile before lane zero reads it. A second block barrier joins reads before any lane reuses shared storage. |
| Parallel pyramid image mean | Each of the 256 lanes owns its Float64 partial. Block barriers separate cross-warp reductions, and every lane of the first warp participates in the final shuffles. |
| Pyramid validity vote | Every participating lane reaches the block-wide OR barrier. The pinned API exposes this instruction through inline PTX. |
| Rotating external buffers | The replay descriptor contains device addresses supplied by the caller. Its input must be initialized and every range must be aligned, live and correctly ordered. Each output lane writes distinct elements. Warm-up skips a destination identical to its source. |
| Packed group readback | Each warp reads one live, aligned device span after its producer. Its destination is disjoint and padded to a whole warp. |

The host loads the separately compiled PTX and captures its fixed-argument
launches. Each typed slice crosses this boundary as a 64-bit address and a
64-bit element count. Empty slices use an aligned dangling address. The
private host implementation supplies the kernel ABI, launch dimensions and
non-overlapping storage. It retains allocations, pinned host buffers, modules
and cuBLAS workspace until stream completion. Quiescence is required before
these resources can be released, including after a partial submission.
Applications that pass their own device addresses also own their lifetime
and ordering across streams.

The sidecar uses type-checked kernels and explicit launch contracts. NVIDIA
also provides a preview Lean verifier for supported kernels. See the
[CUDA Oxide safety model](https://nvidia.github.io/cuda-rust/cuda-oxide/gpu-safety/the-safety-model.html)
and [verification attributes](https://nvidia.github.io/cuda-rust/cuda-oxide/gpu-safety/verified-kernels.html).

[NVIDIA/cuda-rust]: https://github.com/NVIDIA/cuda-rust/tree/acce4737795773a89c2fb8d6e737566f4bfcdede/cuda-oxide
