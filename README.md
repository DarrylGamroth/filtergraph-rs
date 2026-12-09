# filtergraph-rs

[![CI](https://github.com/DarrylGamroth/filtergraph-rs/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DarrylGamroth/filtergraph-rs/actions/workflows/ci.yml)
[![Codecov](https://codecov.io/gh/DarrylGamroth/filtergraph-rs/branch/main/graph/badge.svg)](https://app.codecov.io/gh/DarrylGamroth/filtergraph-rs)

Rust numerical algorithms and Filter-Graph Native (FGN) plugins for adaptive optics.
The workspace contains the numerical library, the OpenBLAS backend, the FGN
adapter, the shared-library bundle, and an opt-in CUDA crate for pyramid pupil reconstruction.

## Build and test

The default build requires Rust, Make, a C compiler, and a Fortran compiler.
OpenBLAS is built from source on the first build. The workspace configuration
selects LP64, one BLAS thread, CPU dispatch, and scratch-pool locking.

```sh
cargo test --workspace --locked
cargo test --locked -p filtergraph-algorithms --no-default-features
cargo build --release --locked -p filtergraph-fgn-bundle
```

`filtergraph-algorithms` uses `no_std` and Rust's `alloc` crate for owned
configuration, prepared plans, and workspaces. The portable build uses ordered
Rust matrix-vector multiplication. See the [BLAS notes](docs/blas-simd.md) for
the default backend and scratch limits.

GitHub CI combines Rust line coverage from the default, portable, and
all-features builds, selected AVX2/FMA tests, and the synthetic native FGN
graph tests. The Codecov project target is above 90%.

## Run the pyramid wavefront sensor chain on CUDA

The standalone Rust example runs the two scientific stages in
`examples/pwfs-filter-chain.conf` on an NVIDIA GPU. It supplies a synthetic
2 × 12 reconstructor and prints the 12 normalized pupil pixels, mean pupil
intensity, and two reconstructed values for each of four frames.
Put CUDA 13 NVRTC and cuBLAS on the dynamic loader path. The graph compiles
its kernels at preparation, so the driver must support the PTX version emitted
by the installed NVRTC. The default CPU build requires none of these libraries.

```sh
cargo run --release --locked -p filtergraph-cuda --features cuda --example pwfs
cargo test --locked -p filtergraph-cuda --features device-buffers -- --include-ignored
```

To use your own calibration, pass a prepared `PyramidPixelImagePlan<f32>` and
a row-major `PreparedGemv<f32>` to `PyramidPupilReconstruction::new`.
The matrix has one column per selected pixel across the four pupils. Each
`process` call copies a calibrated FP32 image into pinned staging, launches
one CUDA Graph and waits for its three outputs. The geometry, coefficients,
intermediate device buffers and previous-frame gain persist between calls.
The first frame after construction or `reset` measures the mean and produces
zero normalized pixels. Pupil normalization uses the scalar CPU plan's
ordered FP32 sum. See the [runnable example](crates/filtergraph-cuda/examples/pwfs.rs).

For a device-resident chain, enable `device-buffers` and prepare a
`DevicePyramidPupilReconstruction`. Its synchronous `process` accepts four
CUDA addresses for the input, normalized pixels, mean, and reconstructed
vector. The addresses can rotate between frames. Each replay uploads a 32-byte
address table and reads back a 4-byte status. The caller owns the buffers and
their synchronization with external producers and consumers.

### CPU and CUDA algorithm coverage

The CUDA coverage target is every scientific declaration in the
[CPU bundle](crates/filtergraph-fgn-bundle/src/lib.rs). This first Rust CUDA
graph covers the fixed-geometry FP32 operations of `pyramid-pupil-image-f32`
and `pwfs-pupil-reconstructor-f32` together with a dense FP32 calibration.
Graph construction fixes the geometry, mask and coefficients for its lifetime.
The remaining declarations, other calibration modes, runtime parameter updates,
and selection of individual CUDA nodes in FGN graphs are still open. The
released FGN bundle currently selects CPU implementations.

For each additional CUDA declaration, use its existing CPU schemas, parameter
semantics, state and rejection behavior. Exercise both backends on the same
fixtures, including reset and recovery, and compare with Julia for shared
scientific declarations. Verify the completed device result and publication
status on hardware before marking that declaration supported. See the
[declaration contract](docs/algorithm-declaration-contract.md).

Dense FP32 reconstruction uses cuBLAS and checks the resulting vector for
nonfinite values before publication. Reduction order can change that decision
near overflow. With unit input, a 64-column row containing
`[-MAX, -MAX, -1, +MAX]` at zero-based columns 0, 16, 32 and 48 and zeros
elsewhere has exact dot product `-MAX - 1`, where `MAX = f32::MAX`. That
rounds to `-MAX` in FP32. Both Rust and Julia CUDA published this value on
the RTX 3080. Both CPU references rejected the frame after an intermediate
sum overflowed. Qualify extreme calibrations on the intended backend.

## Use with PipeWireAO

The [FGN setup guide](docs/fgn-plugin.md) shows how to load the bundle into a
published PipeWireAO 4.x host. Use the [declaration contract](docs/algorithm-declaration-contract.md)
and [scalar property contract](docs/scalar-property-contract.md) when writing
an operation. Applications supply their graph, calibrations, and device plugins
and can pin a FilterGraph release for deployment qualification. The
[modal LQG guide](docs/modal-lqg.md) describes the vibration controller's
coefficients and exposure-associated inputs.
The [multi-rate guide](docs/exposure-mean.md) shows how to average a fast
applied command over each slow sensor exposure and pair it with a delayed
measurement before updating a controller.

## License

FilterGraph source is available under the [MIT license](LICENSE). The
[third-party notices](docs/releases/THIRD_PARTY_NOTICES.md) cover the PipeWireAO
ABI declarations and dependencies used by the FGN bundle.
