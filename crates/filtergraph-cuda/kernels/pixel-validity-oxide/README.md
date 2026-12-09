# Detector pixel validity with CUDA Oxide

This standalone Rust crate builds `sm_86` PTX with the native CUDA Oxide
codegen backend at NVIDIA/cuda-rust revision
`acce4737795773a89c2fb8d6e737566f4bfcdede`. The build uses Rust 1.99.1 and its
LLVM tools. The FilterGraph workspace can load the resulting PTX through the
same CUDA Driver API as its CUDA C detector kernel.

On Linux with Git, Rustup and a native linker, run the build from the
repository root.

```sh
sh crates/filtergraph-cuda/kernels/pixel-validity-oxide/build-ptx.sh \
    /var/tmp/filtergraph-oxide /absolute/path/to/pixel-validity.ptx
```

Create the output file's parent directory first. The build directory holds the
compiler checkout, isolated Rust toolchain and intermediate artifacts. Cargo
uses its usual package cache. The build targets PTX and can run without a GPU
or an installed CUDA toolkit.

The exported entry point `detector_pixel_validity_oxide` takes three 64-bit
arguments in order. Pass the device input address (`f32` pixels), device output
address (one byte per pixel), then the pixel count. Launch with a one-dimensional
grid of 256-thread blocks. Each output is `1` for a finite input and `0` for
either infinity or any NaN.


## Run the comparison

The opt-in `cuda-oxide` feature embeds the checked-in PTX for compute
capability 8.6 or a compatible newer device. `CudaGraphBuilder::new(0)`
selects the CUDA C kernel compiled by NVRTC.
`CudaGraphBuilder::new_with_oxide_pixel_validity(0)` selects the Rust kernel.
Both constructors use cudarc and the same graph capture, grid dimensions,
buffers and completion wait. The remaining detector kernels still use NVRTC.
Building the host or running the example uses the checked-in PTX. To
regenerate it, run the build recipe above, compare the result with
`pixel-validity.ptx`, and rerun the hardware comparison.

With the CUDA driver and CUDA 13 NVRTC available, run these commands from the repository root.

```sh
cargo build --release --locked -p filtergraph-cuda --features cuda-oxide --example compare_pixel_validity
bench="${CARGO_TARGET_DIR:-target}/release/examples/compare_pixel_validity"
"$bench" nvrtc 65536 6000 10000 > nvrtc.ns
"$bench" oxide 65536 6000 10000 > oxide.ns
```

Each line is the elapsed nanoseconds of one synchronous resident-buffer replay.
The example checks both masks against the CPU declaration. The first frame
inverts the expected validity of every pixel so that a missed write on the
second frame is observable.

## RTX 3080 prototype results

The RTX 3080 (driver 620.70.06) ran both kernels through cudarc 0.19.10
with 256 threads per block. Across eight lengths from 1 to 16,776,961 pixels,
each backend matched all 35,784,330 CPU flags. Inputs included both signs of
zero, infinity and NaN, subnormals, finite extrema and pseudorandom FP32 bit
patterns. The largest length exercised a second grid-stride iteration.
The Rust kernel also passed the captured detector chain test with calibration
updates, validity, selection and region extraction.

Six fresh process pairs per size ran on one pinned CPU. Backend order alternated.
Each run warmed up for 6,000 replays and recorded 10,000 individual calls.
The table gives the median of the six run percentiles in microseconds, including
graph launch and the wait for completion. Upload, download and compilation were
outside the timed interval.

| Pixels | NVRTC p50 | Oxide p50 | NVRTC p99 | Oxide p99 |
| ---: | ---: | ---: | ---: | ---: |
| 323 | 7.23 | 7.12 | 8.68 | 8.59 |
| 65,536 | 7.51 | 7.29 | 8.79 | 8.67 |
| 1,048,576 | 13.07 | 12.56 | 14.51 | 14.25 |

The paired Oxide/NVRTC p50 ratios ranged from 0.88 to 1.15 at the largest
size. Across all three sizes the ranking varied by round. Clocks were
unlocked and a separate Julia GPU process registered briefly during sampling.

Separate Nsight Systems node traces recorded **one kernel and zero transfers
per replay** for both backends at each timed size. Per test process, two
uploads of `4 × pixels` bytes and two downloads of `pixels` bytes served the
two checked frames outside capture. Median profiled kernel durations at
323, 65,536 and 1,048,576 pixels respectively were 1.216, 1.504 and
8.000 µs for NVRTC and 1.056, 1.536 and 8.128 µs for Oxide. Those durations
describe individual kernels in separate traced runs.

The embedded PTX uses `sm_86`, PTX ISA 7.1 and SHA-256
`d740df6894350c442ba895ee99516ca94594d28cc7bf26a4ad52e01137a4a529`.
