# filtergraph-rs

[![CI](https://github.com/DarrylGamroth/filtergraph-rs/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DarrylGamroth/filtergraph-rs/actions/workflows/ci.yml)
[![CPU coverage](https://codecov.io/gh/DarrylGamroth/filtergraph-rs/branch/main/graph/badge.svg?flag=cpu)](https://app.codecov.io/gh/DarrylGamroth/filtergraph-rs)

Rust numerical algorithms and Filter-Graph Native (FGN) plugins for adaptive optics.
The workspace contains the numerical library, the OpenBLAS backend, the FGN
adapter, the shared-library bundle, and an opt-in CUDA Oxide backend for
[all 86 scientific declarations](#cpu-and-cuda-algorithm-coverage).

See the [CPU and CUDA benchmark results](docs/rtc-benchmarks.md) for instrument-sized inputs,
validation limits and the cost of individual operations.

For PipeWire deployments, see [FGN buffer selection](docs/fgn-plugin.md#mapped-dma-buf-inputs-and-outputs)
and [direct device processing](docs/fgn-plugin.md#direct-device-processing).
The CUDA examples below can run with ordinary host input and output.
Only applications that coordinate GPUDirect pools need the Linux
`filtergraph-fgn/rdma` feature.

Choose an algorithm by family or label in the [configuration and port reference](docs/algorithm-reference.md).
It lists defaults, update rules, metadata sources and conditional outputs.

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

GitHub CI measures CPU line coverage across the default, portable, and
all-features builds, selected AVX2/FMA tests, and native FGN graph tests.
The CPU threshold is 90.01%. The GPU report covers `filtergraph-cuda` and
`filtergraph-fgn-bundle/cuda`. Hosted CI runs the portable configuration
test for the CUDA plugin in its all-features build.

Install the driver and toolkit described below to collect a separate CUDA
report. `--include-ignored` runs the tests that require a GPU.

```sh
cargo llvm-cov --locked -p filtergraph-cuda -p filtergraph-fgn-bundle \
  --all-features --lcov \
  --output-path cuda.lcov -- --include-ignored
```

Use the `cuda` flag for CUDA uploads and the `cpu` flag for hosted CPU uploads.

## Run the pyramid wavefront sensor chain on CUDA

The standalone Rust example runs the two scientific stages in
`examples/pwfs-filter-chain.conf` on an NVIDIA GPU. It supplies a synthetic
2 × 12 reconstructor and prints the 12 normalized pupil pixels, mean pupil
intensity, and two reconstructed values for each of four frames.
Build the optional CUDA backend with libclang and CUDA 13 development headers
(including cuRAND). Set `CUDA_TOOLKIT_PATH` to the toolkit root if needed.
At runtime, use a CUDA 13 driver, an NVIDIA GPU with compute capability 7.5 or
newer, and cuBLAS 13 on the dynamic loader path for pyramid reconstruction.
CUDA, cuTile and all-features builds automatically download the public PTX,
verify its pinned SHA-256, cache it under Cargo home and embed the verified
bytes. No GitHub login is required. CPU-only builds skip PTX. See the
[kernel guide](crates/filtergraph-cuda/kernels/README.md) for offline builds
and local compilation.

When updating code that matches `filtergraph_cuda::Error`, `Driver` now
contains `cuda_core::DriverError` and `Blas` contains the integer cuBLAS
status. The runtime compilation error variant (`Compile`) was removed.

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

Use `CudaPyramidReconstructor::differential` to reconstruct an I4Q signal
with interleaved X/Y pairs and a matrix whose X columns precede its Y columns.
Use `CudaPyramidReconstructor::pupil` for pupil-major reconstruction pixels.
The pupil entry accepts the prepared `fp32`, `fp32-row-major`, and `fp16`
coefficient storage modes. Both keep the last published output after a
rejected frame or an adopted matrix replacement.

`CudaPyramidPupils` supports complete-image and progressive detector-block
pupil processing. Its constructors select complete-image normalization,
row-block normalization, row or readout measurement blocks, or row or
readout reconstruction. The complete-frame paths publish normalized
pupil pixels and mean intensity together, plus the reconstructed vector
when configured. The measurement paths publish an ordered batch and its
canonical reconstruction columns on each admitted block.

For device acquisition, write each block to `block_device_address(ordinal)`
and finish the producer's writes before calling `process` with its sample
metadata. Use ordinal zero for a complete image. Use `process_host` to
upload a block from a host slice. Reconstruction runs on the same resident
pupil data. Fetch the published addresses after completion and finish
external reads before the next replay or destruction.

## Connect detector operations on CUDA

Enable the `cuda` feature with the build prerequisites above.
`CudaGraphBuilder` connects complete-frame operations through typed ports.
Validity and pixel selection can read the same calibrated device buffer.
Use `ndarray_copy_f32` when a consumer needs an independent copy.

```rust
use filtergraph_algorithms::{PixelCalibrationPlan, PixelSelectionPlan};
use filtergraph_cuda::CudaGraphBuilder;

let plan = PixelCalibrationPlan::new([1.0_f32; 4], [2.0_f32; 4])?;
let selection = PixelSelectionPlan::new((2, 2), [true, false, true, false])?;
let mut builder = CudaGraphBuilder::new(0)?;
let raw = builder.input_u16(4)?;
let calibrated = builder.pixel_calibration_u16_f32(&raw, &plan)?;
let valid = builder.pixel_validity_f32(&calibrated)?;
let selected = builder.pixel_selection_f32(&calibrated, &selection)?;
let mut graph = builder.build()?;

graph.upload(&raw, &[0, 2, 3, 65535])?;
graph.process()?;
let mut flags = [false; 4];
graph.download(&valid, &mut flags)?;
let mut pixels = [0.0; 2];
graph.download(&selected, &mut pixels)?;
assert_eq!(flags, [true; 4]);
assert_eq!(pixels, [-2.0, 1.0]);
```

Build once and replay with `process`, which waits for GPU completion. Inputs
and intermediate arrays stay on the device between replays. Call `upload`
and `download` for host transfers. Selection and region extraction reuse the
CPU plans, including their row stride and first-pixel offset. Replace the flat,
background, mask or region origins between frames without recapturing the graph.
A replacement must preserve the output extent. The
[detector graph tests](crates/filtergraph-cuda/tests/detector_graph.rs) exercise
branching graphs and exact raw-ADU sums for overlapping pyramid pupils.
Use `pyramid_pupil_flux_u16_f64` to sum each raw pupil directly from the same
UInt16 input that feeds calibration. Its four Float64 results follow the
configured pupil order.

For a chain with one host input and one host output, use `build_host`.
This captures the upload, connected operations and download as a single
CUDA Graph. Each `process` uses one launch and waits once for completion.
Only the boundary arrays use pinned host staging. The caller can rotate
host buffers without recapture. Keep `build` for multiple inputs or outputs
and in-place parameter updates.

```rust
use filtergraph_algorithms::{PixelCalibrationPlan, PixelSelectionPlan};
use filtergraph_cuda::CudaGraphBuilder;

let plan = PixelCalibrationPlan::new([1.0_f32; 4], [2.0_f32; 4])?;
let selection = PixelSelectionPlan::new((2, 2), [true, false, true, false])?;
let mut builder = CudaGraphBuilder::new(0)?;
let raw = builder.input_u16(4)?;
let calibrated = builder.pixel_calibration_u16_f32(&raw, &plan)?;
let selected = builder.pixel_selection_f32(&calibrated, &selection)?;
let mut graph = builder.build_host(raw, selected)?;
let mut pixels = [0.0; 2];
graph.process(&[0, 2, 3, 65535], &mut pixels)?;
assert_eq!(pixels, [-2.0, 1.0]);
```

## Private detector intermediates

When the calibrated plane has no other consumer, use
`ShackHartmannImagePlan::process_calibrated` on CPU or
`CudaCalibratedShackHartmannImage::new(device, &image, &calibration)` on CUDA.
The UInt16 detector buffer and both calibration arrays must have the same
physical layout, including row padding. Each window reads its own pixels.
A unit flat and positive-zero background need only a conversion. Inactive
windows still report flux and validity. Prepare a new CUDA capture after
changing the geometry or calibration.

For rolling SCC measurements, `SccChoppedResidualPlan::new(selection, chop,
residual)` checks the selected count and requires a full residual mask.
The detector selection itself may be sparse. Use `plan.prepare()` for CPU
or `CudaSccChoppedResidual::new(device, &plan)` for CUDA. Metadata rejection
leaves the retained exposure unchanged. Priming and insufficient validity
advance exposure history while withholding the residual. A reset requires
a new priming exposure. The CUDA capture uses one kernel for pixel processing
and one for the acceptance decision.

The stock Rust CPU and CUDA plugins recognize these private prefixes when
the PipeWireAO host offers [execution groups](docs/fgn-plugin.md#private-detector-prefixes).
Set `execution-groups = true` inside `filter.graph` and use the existing
declarations and links. Tapped intermediates and partial residual masks
keep their ordinary execution paths.

## Calibrate and assemble detector readout blocks on CUDA

Use `CudaBlockCalibration::row` with `PixelCalibrationRowU16F32Configuration`
for contiguous detector rows. The sample offset is the zero-based first row
of the block. Use `CudaBlockCalibration::readout` with
`PixelCalibrationReadoutU16F32Configuration` for acquisition-ordered blocks
with shape `[region, line, sample]`. Here the offset is the zero-based block
ordinal. Both constructors take flat and background planes in row-major
detector coordinates. The readout constructor packs them into acquisition
order before capture.

Pass the raw block, a mutable output slice, and `Some(sample)` to `process`.
The call validates the offset and terminal flag, waits for GPU completion,
and returns the publication metadata. After `reset`, `replace_flat`, or
`replace_background`, the next successfully calibrated block carries the
discontinuity flag.

`CudaDetectorFrameAssembler` takes calibrated FP32 readout blocks and
places them in detector coordinates. It returns `Deferred` while a frame is
incomplete or a block was dropped. A successful terminal block publishes the
full image with the terminal block's publication sequence and timestamp.
Rust CPU and CUDA group blocks by physical acquisition identity when present,
or by publication sequence otherwise. Exposure and classification facts must
match across the frame.

For raw UInt16 readout blocks, prepare `CudaCalibratedFrameAssembler::new(device,
configuration)` with the same `PixelCalibrationReadoutU16F32Configuration`.
Its `process(raw, frame, sample)` call uploads the raw block and its offset
together. One kernel calibrates each pixel and writes it directly to its
detector position. The partial frame stays on the device. Only an admitted
terminal block downloads the complete frame. After a parameter update, a
wrong-sized host buffer can be corrected and retried without losing the
discontinuity marker.

Use `CudaBlockCalibration` separately when the caller needs a calibrated host
block. Following that call with the standalone FP32 assembler transfers the
calibrated block back to the GPU.

For complete signed FP32 images, prepare `CudaPixelCalibrationF32` with
`PixelCalibrationF32Configuration`. The kernel evaluates flat × (raw −
background) and records the first nonfinite input or output in logical
column-major order. One transfer returns the candidate frame and its status.
The caller's output is published only on success.

## Combine and offset vectors on the GPU

Use `CudaVectorGraph::linear_combination` or `CudaVectorGraph::offset` for
the standalone declarations. When the combination feeds the offset, prepare
`CudaVectorGraph::linear_combination_with_offset` to run both in one kernel.
The kernel rounds the right product, evaluates the left product and sum with
an FP32 fused multiply-add, then adds the adopted offset to the rounded sum.

```rust
use filtergraph_algorithms::{VectorLinearCombinationPlan, VectorOffsetPlan};
use filtergraph_cuda::CudaVectorGraph;

let sum = VectorLinearCombinationPlan::new(3, 2.0, -0.5)?;
let bias = VectorOffsetPlan::new(3)?.with_offset(&[1.0, 0.0, -1.0])?;
let mut graph = CudaVectorGraph::linear_combination_with_offset(0, &sum, &bias)?;
graph.upload_left(&[1.0, 2.0, 3.0])?;
graph.upload_right(&[2.0, 4.0, 6.0])?;
graph.process()?;
let mut output = [0.0; 3];
graph.download_output(&mut output)?;
assert_eq!(output, [2.0, 2.0, 2.0]);
```

Inputs remain resident until updated. A producer such as
`DevicePyramidPupilReconstruction` can write its reconstructed vector
directly to `left_device_address()`. After the producer succeeds, call
`process()`. Each replay reads back four bytes of status and publishes its
result by switching device output buffers. A rejected frame preserves both
the last output and its associated offset, including after an offset
replacement. `download_current_offset` reads the corresponding host snapshot.

A downstream GPU consumer can read `output_device_address()` after a
successful frame. Use the same device primary context, finish input writes
before replay, and finish output reads before the next replay or destruction.
The caller supplies the scientific schema and metadata association.

For a physical mirror command, `CudaPdmOffsetGraph::system_flat_with_engineering_offset`
applies both corrections in one kernel. Bind both plans to the same physical
actuator order and command units. The system-flat addition rounds to FP32
before the engineering offset is applied. A zero engineering offset preserves
the sign of that intermediate command. The intermediate stays in a register.
A successful replay publishes the final command and its engineering offset.

For `CudaVdmShapeOffset`, the host plan projects the physical shape into
independent VDM coordinates at preparation and on calibration changes. Only
the projected offset is uploaded. Each replay applies it in one kernel.
Both mirror APIs keep the request and result resident, read four status bytes
per replay, and serve current-offset telemetry from the published host snapshot.

Use `CudaCommandConditioning::pdm`, `::tip_tilt`, or `::vector` with the
corresponding CPU declaration configuration to prepare range and optional
per-tick slew limits. One kernel validates the request, applies the limits,
and writes both the demanded command and requested-minus-demanded feedback.
A successful replay reads four status bytes and publishes both device
addresses. Its demanded buffer becomes the next tick's slew state. A rejected
frame preserves both outputs and that state. Reset selects the prepared
initial command for the next successful tick without copying it.

At a slew boundary the demanded command rounds toward the previous command,
so one tick cannot move farther than the configured limit. For example, from
`1.0_f32`, a limit of three quarters of the gap to the next float holds the
command at `1.0`. For values near underflow, the CPU uses the stored
significands to preserve the slew bound even when the host flushes subnormals
to zero. Constraint feedback uses the host's floating-point subtraction mode.
The CUDA kernel retains subnormals.

`CudaModalCorrection::optical_gain` multiplies each reconstructed mode by
its prepared reciprocal gain. `::physical_offset_reference` adds the signed
reference correction, which the CPU plan computes when a calibration changes.
When the reference residual uses the same schema, coordinates and units as the
reconstructed modes, `::optical_gain_with_physical_offset_reference` runs
both stages in one kernel. The optical product rounds to FP32 before addition.
A producer can write directly to `input_device_address()`. On success,
`output_device_address()` exposes the result and `download_physical_offset()`
returns the matching calibration from host memory. Rejected frames preserve
both publications. Each fused replay downloads one four-byte status.

`CudaCurvature::image` reduces the positive and negative defocus image tiles.
`CudaCurvature::channel` reads the two branches through a prepared channel
map. Both accept a frame calibration signature at `process`. A mismatch
rejects the frame before GPU submission. One kernel checks every acquired
sample and computes the full curvature signal, including masked coordinates.
The graph retains its last successful signal when a frame is rejected.
Acquisition buffers and calibration stay on the device between replays.
A producer can write to `input_device_address()` and a consumer can read
the column-major signal from `output_device_address()` after completion.

### CPU and CUDA algorithm coverage

The [CPU bundle](crates/filtergraph-fgn-bundle/src/lib.rs) has 86 scientific
declarations. All 86 have CUDA Oxide execution paths through the Rust API.
The default FGN library runs all 86 on CPU. The optional
[CUDA FGN plugin](docs/fgn-plugin.md#cuda-nodes-in-a-pipewire-filter-chain)
exposes 31 scientific declarations plus the native `dual-controller-f32`
adapter to PipeWireAO. Select the library per node.
Hosts with the optional [execution group extension](docs/fgn-plugin.md#connected-cuda-replay)
can replay compatible connected nodes in a single CUDA Graph.

| CUDA API | Scientific operations | Scope |
| --- | --- | --- |
| `CudaGraphBuilder` | `pixel-calibration-u16-f32`, `pixel-validity-f32`, `pixel-selection-f32`, `region-extraction-f32`, `ndarray-copy-f32`, `pyramid-pupil-flux-u16-f64` | Composable complete-frame operations with graph-owned device storage |
| `PyramidPupilReconstruction`, `CudaPyramidPupils`, `CudaPyramidReconstructor` | `pyramid-pupil-image-f32`, `dense-vector-reconstructor-f32` (pupil pixels) | Paired or standalone complete-image normalization and pupil reconstruction, including row-scaled FP16 reconstruction coefficients |
| `CudaPyramidPupils` | `pyramid-pixel-row-f32`, `pyramid-measurement-block-f32`, `pyramid-readout-measurement-block-f32`, `pwfs-row-reconstructor-f32`, `pwfs-readout-reconstructor-f32` | Resident ordered acquisition, conditional publication and previous-frame normalization |
| `CudaPyramidReconstructor` | `dense-vector-reconstructor-f32` (I4Q) | Use `CudaPyramidReconstructor::differential` with the prepared FP32 I4Q plan for interleaved X/Y pairs |
| `CudaBlockCalibration` | `pixel-calibration-row-u16-f32`, `pixel-calibration-readout-u16-f32` | One calibrated block and its metadata per successful replay |
| `CudaPixelCalibrationF32` | `pixel-calibration-f32` | Complete signed FP32 images with failure-atomic host publication |
| `CudaDetectorFrameAssembler` and `CudaCalibratedFrameAssembler` | `detector-frame-assembler-f32` | Ordered readout blocks assembled into a complete detector frame |
| `CudaVectorGraph` | `vector-linear-combination-f32`, `vector-offset-f32` | Resident operands, standalone or fused execution, and conditional publication |
| `CudaPdmOffsetGraph` | `pdm-system-flat-f32`, `pdm-engineering-offset-f32` | Physical actuator commands, standalone or fused in system-flat then engineering-offset order |
| `CudaVdmShapeOffset` | `vdm-shape-offset-f32` | Resident independent VDM commands with a prepared physical shape offset |
| `CudaMirrorProjection` | `controller-to-vdm-f32`, `vdm-feedback-to-controller-f32`, `vdm-to-pdm-f32`, `pdm-feedback-to-vdm-f32` | Resident controller and mirror projections with identity, dense and sparse storage, active actuator roles and grouped extrapolation |
| `CudaPdmLimit` | `pdm-command-power-limit-f32`, `inter-actuator-stroke-limit-f32` | Resident projection with a common gain and bounds enforced on the stored Float32 commands |
| `CudaPdmStrokeOptimization` | `pdm-stroke-optimization-f32` | Affine null-mode removal and replaceable preferred command and projection calibrations |
| `CudaCorrectorAllocation` | `corrector-allocation-f32` | Ordered residual projection, multirate conditioning and atomic publication across all stages |
| `CudaCommandConditioning` | `pdm-command-f32`, `tip-tilt-command-f32`, `vector-conditioning-f32` | Range and optional slew conditioning with resident demanded command, feedback and history |
| `CudaModalCorrection` | `optical-gain-correction-f32`, `physical-offset-reference-f32` | Standalone or fused modal correction with resident operands and matched physical-offset telemetry |
| `CudaCurvature` | `curvature-paired-image-f32`, `curvature-paired-channel-f32` | Signature-admitted, complete-frame curvature signal with resident calibration and direct GPU input and output |
| `CudaCenterOfGravity`, `CudaWeightedCenterOfGravity` and `CudaShackHartmannWeightedCentroid` | `center-of-gravity-f32`, `weighted-center-of-gravity-f32`, `shack-hartmann-weighted-centroid-f32` | One ordered measurement per region with resident offsets or slopes, flux and validity |
| `CudaShackHartmannImage` | `shack-hartmann-image-f32` | Complete unweighted detector image with resident slopes, flux and validity. The optional summary consumes all three device ports directly |
| `CudaShackHartmannMeasurementBlock` | `shack-hartmann-measurement-block-f32`, `shack-hartmann-weighted-measurement-block-f32`, `shwfs-readout-measurement-block-f32` | Progressive measurement, canonical column indices and count in detector row or acquisition order |
| `CudaShackHartmannReconstruction` | `shwfs-row-reconstructor-f32`, `shwfs-readout-reconstructor-f32` | Reconstruct directly from resident slopes at each nonempty acquisition group and publish the complete vector on the terminal block |
| `CudaShackHartmannSummary` | `shack-hartmann-summary-f32` | Eight diagnostic fields from resident slopes, flux and validity. `CudaShackHartmannWeightedCentroid::with_summary` captures both stages in one graph |
| `CudaPyramidImage` and `CudaBiOEdgeImage` | `pyramid-image-f32`, `bi-o-edge-image-f32` | Differential signals and normalization divisor with resident pupil geometry and live calibration |
| `CudaZernikePupilSignal` | `zernike-pupil-signal-f32` | Signature-admitted reference-relative signal and normalization divisor |
| `CudaDenseVectorReconstructor` | `dense-vector-reconstructor-f32` | Resident ordered input and output with FP32 or row-scaled FP16 coefficients. The declaration also supports structured FP32 where the coordinate contract allows it. |
| `CudaCompactReconstructor` | `compact-reconstructor-f32` | Resident separable projection on full square planes with sparse and low-rank corrections. Supply a fitted calibration explicitly. |
| `CudaMlLlowfs` | `ml-llowfs-f32` | Normalization and inference for a prepared SimpleChains topology with resident model parameters |
| `CudaSccCorrection` | `scc-correction-f32` | Rolling correction with explicit exposure metadata, resident exposure history, phase response, integration and command limits |
| `CudaStructuredInteractionMatrix` | `zonal-interaction-matrix-f32`, `hadamard-interaction-matrix-f32` | Complete response cycles in acquisition order with replaceable probe amplitudes |
| `CudaMatchedCalibrationDifferencing` | `matched-calibration-differencing-f32` | Exposure-associated measurement and corrector pairs with resident input history and a priming flag |
| `CudaInteractionMatrixStability` | `interaction-matrix-stability-f32` | Ordered column and Frobenius diagnostics with replaceable relative-difference criteria |
| `CudaCalibrationProbe` | `modal-push-pull-f32`, `zonal-push-pull-f32`, `hadamard-push-pull-f32` | Excitation, zero-based pattern index, polarity and cycle completion share one replay |
| `CudaDocrimeExcitation` | `docrime-excitation-f32`, `docrime-binary-excitation-f32` | Continuous and binary DO-CRIME sources with deterministic resident SplitMix64 state |
| `CudaDocrimeCovariance` | `docrime-covariance-f32` | Centered cross-covariance and corrector covariance sums, sample count and window completion |
| `CudaDocrimeInteractionMatrix` | `docrime-open-loop-interaction-matrix-f32`, `docrime-closed-loop-interaction-matrix-f32` | Conditioned Cholesky solves from independently supplied sums or a shared CUDA accumulator |
| `CudaChoppedImageDifference` | `chopped-image-difference-f32`, `chopped-detector-difference-f32` | Rolling fringed-minus-unfringed difference and pair status from adjacent admitted exposures. Labeled images have explicit validity ports. Detector differences use NaN for invalid pixels. |
| `CudaSccPixelResidual` | `scc-pixel-residual-f32` | Complete-pair reference subtraction with ordered selected residuals, validity and valid fraction |
| `CudaSccSpatialCarrierDemodulation` | `scc-spatial-carrier-demodulation-f32` | Separable FIR on column-major detector images, with selected real/imaginary measurements and support |
| `CudaSccPushPullResponse` | `scc-push-pull-response-f32` | Full four-image double difference with ordered finite-input and arithmetic checks |
| `CudaSccWeightedRegularizedReconstructor` | `scc-weighted-regularized-reconstructor-f32` | Bounded matrix-free FP32 PCG with live calibration and per-measurement weights, solved and published in one workgroup |
| `CudaIncrementalDenseReconstructor` | `incremental-dense-reconstructor-f32` | Indexed measurement packets with resident column coverage and FP32 or row-scaled binary16 calibration. Output rows accumulate in packet order |
| `CudaOpticalGainDither` | `optical-gain-dither-f32` | Modal commands with resident window frame, phase indices and completion |
| `CudaOpticalGainEstimator` | `optical-gain-estimator-f32` | Resident synchronous demodulation with conditional estimate fields and per-frame completion |
| `CudaOpticalGainUpdate` | `optical-gain-update-f32` | Complete-estimate acceptance, filtered physical gains and resident Boolean masks |
| `CudaFrameDelay` | `frame-delay-f32` | Device-resident ring indexed by successful local adoptions |
| `CudaArrayStatistics` | `array-statistics-f32` | Finite, sliding, and exponential per-element statistics with compensated Float64 moments and six coherent resident outputs |
| `CudaBiquadCascade` | `biquad-cascade-f32` | Ordered Float32 sections with resident per-mode history and broadcast or per-mode coefficients |
| `CudaExposureMean` | `exposure-mean-f32` | Resident Float64 accumulation over timestamped fast samples with conditional slow-exposure publication |
| `CudaLeakyIntegrator` | `leaky-integrator-f32` | Runtime properties with committed recurrence state retained on the device |
| `CudaClosedLoopIntegrator` | `closed-loop-integrator-f32`, `validity-gated-closed-loop-integrator-f32` | Paired device correction and controller state with preceding-frame constraint feedback. The gated form also reads device measurement validity |
| `CudaClosedLoopIntegrator::with_hidden_modes` | `closed-loop-correction-f32` | Paired correction and state with resident bidirectional hidden-mode projections |
| `CudaPseudoOpenLoopReconstruction` | `pseudo-open-loop-reconstruction-f32` | Paired pseudo-open-loop measurements and residual error from the exposure-associated corrector shape |
| `CudaModalLqg` | `modal-lqg-f32` | Two-state modal estimation with resident predictor state, measurement validity and reacquisition |

Centroid and summary replays require no transfers once their inputs are on
the device. The combined graph reads the same three centroid output buffers
that external consumers can access. It runs two kernels. Standalone centroid
and summary graphs each run one. Pyramid, Bi-O-edge and Zernike use one
kernel for incidence-flux normalization and two for mean-valid-flux
normalization. They read back a four-byte status for conditional publication
while both scientific outputs stay on the device.

Use [`CudaProgressiveReadout`](crates/filtergraph-cuda/src/progressive.rs)
to pipeline calibrated FP32 pyramid or Shack–Hartmann blocks within
one exposure. Prepare `pyramid_rows`, `pyramid_readout`, `shack_hartmann_rows`
or `shack_hartmann_readout` with the corresponding CPU plan. Call `process`
for a reconstruction alone or `process_pyramid` for all three pyramid ports.
Each input is staged before the call returns. Transfer, sensing and ordered
accumulation run on three event-linked streams. In a complete exposure only
the terminal call waits for results. A reset or restart drains abandoned work.
See [PipeWire configuration](docs/fgn-plugin.md#progressive-detector-blocks).

This path uses the default Julia CUDA readout reduction order. Each packet
uses 128 lanes per output, with FP32 FMA followed by a fixed halving tree.
Pyramid normalization uses 256 lanes. Rounding and finite-overflow boundaries
can differ from the serial CPU and eager CUDA paths described below.
The last accepted gain survives rejected frames and compatible parameter
replacement. An explicit reset clears it.

For progressive Shack–Hartmann sensing, producers can write each detector
block directly to its acquisition slot and call `process_device` with the
sample metadata. Rows publish the longest ready prefix in scientific order.
Readout blocks can complete nonadjacent subapertures. Each nonempty group
uses one centroid kernel. An accepted block with no ready subapertures
publishes a zero count without a launch. Column indices and counts are
prepared once per geometry and remain on the GPU. The host-input API uploads
one block, and an explicit download copies only the published FP32
measurements. Weights, thresholds, coordinates, reference slopes and active
flags can change without recapturing the graph.

Progressive Shack–Hartmann reconstruction captures centroid sensing and
matrix accumulation together. Each output coordinate consumes the group's
slopes with FP32 fused multiply-add in the order specified by its CPU plan.
A nonempty group reads back a four-byte numerical status so an intermediate
overflow abandons the frame. Empty groups need no launch or transfer.
Reconstruction uses two device output slots to keep the last publication
available across a rejected frame. A terminal block publishes by selecting
the completed slot.

Zernike mean normalization adds selected pixels in the order used by the
Rust and Julia CPU references. Julia CUDA at `2242406` uses a reduction tree.
For selected FP32 pixels `[16777216, 1, -16777216, 2]`, the ordered mean
is 0.5 and the tree mean is 0.75. For `[MAX, MAX, -MAX, -MAX]`, ordered
summation rejects the nonfinite normalization. The tree publishes an epsilon
divisor and a zero signal.

Calibration matrix decoding, matched differencing and stability each run one
kernel and read back one four-byte numerical status. Matched differencing
rotates the accepted inputs into history. A producer must refresh both
writable addresses after a successful replay. Stability sums each column
in measurement order and combines the columns in coordinate order. Its
Float32 products and additions round separately, as in the CPU reference.
At an exact acceptance threshold, a one-ULP difference can change the
decision. In the [3 × 3 regression](https://github.com/DarrylGamroth/filtergraph-rs/pull/71),
both Rust backends and Julia CPU accept a maximum relative column difference
of `0x3d47ce07` (Float32 bits). Julia CUDA at `2242406` computes `0x3d47ce08`
and rejects the same pair.

Calibration sources publish with one kernel and zero replay transfers.
Push/pull calibration computes each command coordinate from its calibrated
modal bank, zonal amplitude or Hadamard sign. Its three scalar step ports
share a 16-byte device record. DO-CRIME uses the CPU implementation's
indexed SplitMix64 sequence. Source reset selects an initial graph, while
amplitude or modal-command replacement preserves the next sequence step.

DO-CRIME covariance accumulation and each interaction matrix solve use one
kernel per replay. Construct the solvers with `open_loop_from` and
`closed_loop_from`, then call `process_accumulated` on either solver when
a matrix is needed. Both read the last published covariance sums and sample
count directly from the accumulator. Each replay clears a four-byte device
status and reads it back for publication. The matrices, running means and
factorization workspace stay on the GPU. Conditioning failures publish a
zero matrix with diagnostics. Invalid inputs and nonfinite arithmetic
preserve the previous publication.

Incremental dense reconstruction accepts a packed measurement vector, column
indices and count. A producer can write directly to the three input device
addresses. Up to 256 output coordinates share one workgroup for validation
and reconstruction. Larger outputs use a validation kernel followed by
parallel accumulation. Each admitted packet reads back a four-byte status.
A discarded resident packet reads its four-byte count so count errors retain
precedence over sample loss. Passing host input uploads only the valid
measurement and index prefixes plus the count. Terminal publication selects
the completed device buffer.

Corrector allocation runs two kernels per stage. The first stage reads
and validates controller demand directly. Each stage computes its command
and then updates the residual for the next stage. All commands and the
final residual publish together after a single four-byte status readback.

Finite and exponential array statistics update all six outputs in one
kernel. Sliding statistics use a second kernel to commit the accepted
sample to the ring. Each replay reads back a four-byte status. The ring
and compensated Float64 moments stay on the device.

Temporal replays retain their last published device buffers across numerical
rejections and resets. A positive frame delay validates the complete input
before advancing history. Both integrators adopt state with their output
only after numerical checks pass. The closed-loop integrator ignores the
constraint-feedback port until it publishes the first correction after
preparation or reset. The caller associates later feedback with the previous
successful correction. Each replay reads back a four-byte status.

The gated integrator holds correction and state whenever any current
measurement is invalid. It consumes residual and constraint feedback only
when all measurements are valid. A successful held startup publishes the
construction values and establishes preceding-frame feedback for the next
valid update.

Biquad replay adopts section history with its output after numerical checks.
Accepted coefficient replacements and reset start from zero history. Exposure
mean reads the fast-tick timestamp on the host, supplies up to two overlap
intervals in a 32-byte descriptor and keeps its Float64 sums on the device.
Corrupted or disjoint ticks need no numerical replay. A complete exposure
publishes its own acquisition metadata. Replays read back a four-byte status.

Exposure accumulation uses separate Float64 multiplication and addition in
the same order as Rust and Julia CPU. Pinned Julia eager CUDA fuses these
operations. With fast ticks of 2⁵³ + 3 ns and two symmetric input samples
±(1 + 2⁻²³) spanning one exposure, both CPU paths and Rust CUDA publish
positive zero. Julia CUDA publishes −2⁻⁷⁵.

Hidden-mode closed-loop correction projects the realized preceding shape
into the configured hidden modes and subtracts the back-projection before
integration. Pseudo-open-loop reconstruction publishes both the ordered
measurement-space sum and residualized estimate with the residual metadata.
Modal LQG uses the applied command associated with the residual acquisition.
An invalid measurement advances only the prediction. The next successful
valid measurement corrects from a zero prior. These replays retain candidate
state and results on the device and read back a four-byte status.

Optical-gain dither publishes its command and timing ports with one kernel
and no host transfers. The estimator commits quadrature history after
validation and publishes its scientific estimates at the end of each window.
The estimator and updater use two kernels each and read back four status
bytes. For a rejected frame or phase index, the estimator reads back the
offending UInt64 to report the mismatch. An unexpected in-range frame
interrupts the estimator window. The next synchronized frame zero starts a
new window, and the last completed estimate remains available in the meantime.
The estimator also rescales normalization when the calibration and command
product overflows or is subnormal, preserving valid representable gains.

Metadata follows the declaration on a completed replay. The frame-delay
and leaky-integrator declarations propagate metadata from the current input,
as does the biquad cascade.
Both closed-loop outputs propagate metadata from the current residual error.
Frame delay therefore aligns metadata with the current tick while delaying
the data. After a driver failure, establish device quiescence before reusing
addresses obtained from the affected graph.

`CudaDenseVectorReconstructor` uses cuBLAS for `fp32` and reads the prepared
row-scaled binary16 coefficients for `fp16`. The generic `structured-fp32` policy
stores one scalar, a diagonal, or selection indices when the matrix admits
that structure. Other matrices use the full FP32 product. Calibration rebinds
that change the representation prepare a new graph on the same stream and
retain the input address and the last published output. Storage for a previous
graph is reclaimed on the parameter path or at destruction. ML LLOWFS uses
compensated normalization for the configured topology. Its convolution and dense layers use device FP32 FMA
and the CUDA hyperbolic tangent instruction. ML LLOWFS runs two kernels for
statistics and normalization, then one per computational layer. The final
layer checks the inferred modes for finiteness as it writes them. Flatten
changes the tensor interpretation without a launch or copy.

SCC correction accepts the frame's
acquisition identity, exposure duration and chopped image kind through
`SampleMetadata`. A successful replay commits the command, retained exposure,
and integrator correction together. The three APIs read back a four-byte
status per replay. SCC correction selects a captured route from the admitted
exposure pair. Frames that hold the current command skip the projection.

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
PipeWireAO 5.x host. Use the [declaration contract](docs/algorithm-declaration-contract.md)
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
