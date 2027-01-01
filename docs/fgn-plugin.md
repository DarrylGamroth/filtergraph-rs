# FGN shared-library deployment

The production bundle is a shared library of scientific declarations for the
PipeWireAO 5.x `libpipewire-module-ndarray-filter-chain` host (FGN ABI 9).
Rust supplies prepared numerical operations and the FGN adapter. PipeWire
supplies the graph executor. No Rust graph compiler, scheduler, result
provenance, or configuration provenance layer is required to load this library.

The host and all plugins must use the same PipeWireAO 5.x SDK. ABI 9
uses 64-bit SPA buffer capacities, offsets, chunk lengths and signed strides.
Rebuild ABI 8 plugins before loading them. Dimensions and metadata sizes
remain 32-bit. A host format must fit a Rust slice. Individual algorithms
can impose tighter limits on dimensions, workspace or coefficient storage.
Device operations with 32-bit transfer sizes reject larger payloads before
invoking the driver.

Build with `cargo build --release --locked -p filtergraph-fgn-bundle`.
Use the absolute resulting library path in each filter-chain node:

```text
filter.graph = {
    nodes = [
        {
            type = ndarray
            name = integrate
            plugin = "/absolute/path/libfiltergraph_fgn_bundle.so"
            label = leaky-integrator-f32
            config = {
                extent = 1
                initial_state = 0.0
                input_schema = pipewireao/controller-residual-error-f32/1
                output_schema = pipewireao/requested-pdm-command-f32/1
                rate = [ 1000 1 ]
            }
            props = { gain = 1.0 pole = 0.0 }
        }
    ]
    inputs = [ "integrate:input" ]
    outputs = [ "integrate:output" ]
}
```

This is a node within the host's filter-chain configuration. `type = ndarray`
selects the host's ndarray plugin loader; `plugin` names the shared library;
`label` selects one declaration. Other host loaders use their own types for
LADSPA, LV2, SOFA, FFmpeg, and ONNX. FGN is the Rust library's existing boundary.
The complete [SHWFS example](../examples/shwfs-filter-chain.conf) shows links
and several nodes. Installation can instead stage
`lib/pipewire-ao/filter-graph/libfiltergraph-fgn.so` and render that absolute
path into `@FILTERGRAPH_FGN_PLUGIN@` templates.

Use `python3 scripts/install_fgn_bundle.py --prefix /usr --destdir /path/to/stage`
to build and stage the library with its MIT license and dependency notices.
The installer uses `readelf` to check the library's ELF compiler stamp and
copies the matching Rust standard-library notices from the selected toolchain.
For an existing release build, use `--no-build` with the same Rust toolchain
and `CARGO_TARGET_DIR`. Keep the ELF `.comment` section until staging is
complete.

The host discovers declarations, creates/configures instances on its control
path, prepares and connects buffers, activates processing, schedules calls,
and owns routing and publication. It must quiesce processing before reset,
deactivation, instance destruction, or buffer replacement as required by FGN.
The library requests `PLUGIN_RETAIN_LIBRARY`: retain it for the host process
lifetime. Prepared Plans retain numerical artifacts; Workspaces retain mutable
history and scratch. Property and parameter publication retains its private
revision, token, and retirement checks; those checks protect safe adoption and
are not software identity or scientific result provenance. Metadata, reset,
commit, failure, and numerical behavior continue to follow the existing
[declaration contract](algorithm-declaration-contract.md) and
[property contract](scalar-property-contract.md).

For ungrouped CPU declarations the serial parameter writer prepares a new
plan in the inactive slot. Only that writer takes the storage mutex, for
single updates and batches alike. Processing and adoption use the active
plan and atomic slot states. The writer reclaims retired plans and can
reuse coefficient arrays once no other plan owns them. A pending update
can leave the writer without a free slot, in which case it returns
`-EBUSY`. Preparation can allocate and copy data. Keep it off the data loop.

To carry acquisition identity, exposure timing and reference timestamps through
a chain, build the plugin with `--features filtergraph-fgn/preserve-acquisition-metadata`.
The adapter adds optional layouts to data inputs that supply output metadata.
The host must support those native layouts, and downstream ports must negotiate
storage for preserved records. The detector supplies their values.
Pass `--preserve-acquisition-metadata` to `scripts/test_fgn_declaration.py` to
test the opt-in CPU plugin. Add `--cuda` to run the same native CUDA checks.

## CUDA nodes in a PipeWire filter chain

The experimental CUDA plugin uses the same FGN ABI, `type = ndarray`,
declaration labels, configuration, property names, parameters and ports.
PipeWireAO still owns the graph, feedback delay and publication. Each node
selects its implementation through the absolute `plugin` path. CPU and CUDA
nodes can coexist. A missing CUDA device or unsupported declaration fails
preparation. There is no automatic CPU fallback.

Follow the [CUDA build and runtime prerequisites](../README.md#run-the-pyramid-wavefront-sensor-chain-on-cuda).
Install alongside the CPU plugin and render the existing four-node example
with the CUDA library for every node.

```sh
python3 scripts/install_fgn_bundle.py --cuda --prefix "$HOME/.local"
plugin="$HOME/.local/lib/pipewire-ao/filter-graph/libfiltergraph-fgn-cuda.so"
sed "s|@FILTERGRAPH_FGN_PLUGIN@|$plugin|g" examples/shwfs-filter-chain.conf > shwfs-cuda.conf
```

Use the rendered module arguments with
`libpipewire-module-ndarray-filter-chain`. For the single-node example above,
change only the `plugin` path. To build without installing, use

```sh
cargo build --release --locked -p filtergraph-fgn-bundle \
    --no-default-features --features cuda --example filtergraph_fgn_cuda
```

The artifact is `release/examples/libfiltergraph_fgn_cuda.so` under the Cargo
target directory. The host process must be able to load the CUDA driver and
cuBLAS. Single-algorithm nodes use CUDA ordinal 0. Select the visible device
before starting the host. The dual controller also accepts a device ordinal
at preparation. The default CPU build requires no CUDA dependencies.

Use `--features cutile` in place of `--features cuda` in this command to
enable [feedback autotuning](blas-simd.md#optional-cuda-feedback-tuning)
during preparation. Compile and prepare the graph before starting the
real-time control loop.

| Stage | CUDA FGN labels |
| --- | --- |
| Detector and array operations | `pixel-calibration-u16-f32`, `pixel-selection-f32`, `pixel-validity-f32`, `ndarray-copy-f32` |
| Sensing | `pyramid-pupil-image-f32`, `shack-hartmann-image-f32`, `chopped-image-difference-f32`, `scc-pixel-residual-f32` |
| Reconstruction | `dense-vector-reconstructor-f32` with ordered coordinates selected by the measurement and calibration schemas |
| Compact reconstruction | `compact-reconstructor-f32` for full square planes and a fitted packed parameter |
| Increment corrections | `neighbour-regularization-f32` and `differential-piston-f32` for independently captured, ordered increments |
| Progressive reconstruction | `pwfs-row-reconstructor-f32`, `pwfs-readout-reconstructor-f32`, `shwfs-row-reconstructor-f32`, `shwfs-readout-reconstructor-f32` |
| Independent camera control | [`dual-controller-f32`](#two-cameras-sharing-a-mirror) |
| Control | `leaky-integrator-f32`, `closed-loop-correction-f32`, `closed-loop-integrator-f32`, `biquad-cascade-f32`, `vector-linear-combination-f32`, `vector-offset-f32` |
| Mirror projection and feedback | `controller-to-vdm-f32`, `vdm-shape-offset-f32`, `vdm-to-pdm-f32`, `pdm-feedback-to-vdm-f32`, `vdm-feedback-to-controller-f32` |
| Command | `pdm-system-flat-f32`, `pdm-engineering-offset-f32`, `pdm-command-f32`, `tip-tilt-command-f32`, `vector-conditioning-f32` |

**Default host-buffer execution.** Use host-accessible ndarray buffers,
including mapped MemFd. The plugin completes all device work needed for host
publication before returning success. The host can then read or reuse its
buffers without an additional GPU fence. Device allocations, calibration
and recurrent state persist across frames. PipeWireAO owns DMA-BUF admission and synchronization. For
GPUDirect allocations, select [direct device processing](#direct-device-processing)
when loading the module. In that mode the plugin borrows device addresses
and a CUDA stream from the host.

By default each instance replays its own CUDA Graph. Each data link passes
through host memory. Detector and array operations capture the upload,
device work and download together with `CudaGraphBuilder::build_host`.
Other instances may submit transfers separately.

### Correcting a mirror increment

Feed the raw, unscaled correction y to `neighbour-regularization-f32`
along with u, the realized command active during the sensor exposure.
Both use the same actuator order and units. Form t = u + y, compute
dᵢ = tᵢ − Σⱼ wᵢⱼ tⱼ and return yᵢ − (dᵢ − clamp(dᵢ, −bᵢ, bᵢ)).
Use one positive gather width per site. Concatenate zero-based indices
in actuator order. Exclude self and pack the normalized, nonnegative row
weights followed by all nonnegative bounds b as a single calibration.
A deviation exactly on either bound passes unchanged. All rows use
the unchanged target, so updates never feed subsequent rows.

Pass this guarded vector v and the same exposure's ordered sensor vector
x to `differential-piston-f32`. Pack column-major E (modes × measurements),
L (modes × actuators) and U (actuators × modes) together. E x is a
differential measurement in the units of L v. Ensure L U ≈ I in calibration.
The result v + U(E x − L v) replaces only the measured components when
that condition holds. Apply gain, integration and physical limits downstream.
Both nodes propagate metadata from `increment`. The caller must align
the second input. Neither stage needs a previous sample.

The reference accumulates each row in order with fused multiply-add.
CUDA uses 32 groups of 256 lanes per mode, with a fixed tree for each
projection before subtraction. The lift accumulates in mode order starting
from v. Both stages reject nonfinite inputs and nonfinite results.
Discard all candidate ports on frame failure. Changing either calibration
requires preparing a matching device capture. Fitting and selection of
the feature map, trusted neighbours, thresholds and physical basis
belong to AdaptiveOpticsCalibration and the instrument.

### Preparing a block projection

Author the same `dense-vector-reconstructor-f32` node for full frames and
progressive measurements. Link `measure:measurements` to `project:ordered-input`
and read `project:output`. Use the complete column count and the matched
Shack–Hartmann slope or pyramid pixel and matrix schemas. Use the same
exposure rate on both nodes. Include all external bindings in `inputs`.

The FGN host binds fixed ports. Before loading a composed graph, run
`filtergraph_fgn::reconstruction::prepare_reconstruction` or its CLI on a
strict JSON document containing `nodes`, `links`, `inputs` and `outputs`,
optionally under `filter.graph`. Convert SPA configuration syntax to JSON
before this step. Use native FGN `workers.helpers` for worker scheduling.
When sharing examples with Julia, replace its `execution` settings with the
native deployment settings before loading the graph.

```sh
cargo run --locked -p filtergraph-fgn --bin prepare-reconstruction -- < graph.json > prepared.json
```

The prepared internal endpoint is `project:reconstructed`. The tool preserves
public port names, including implicit names such as `project:output`. It connects the
counted prefix, zero-based columns and count from the same block producer.
It selects a fused row or readout implementation for an eligible adjacent
private pair. Taps, fan-out, replaceable calibrations, weighted sensors and
FP16 storage keep the indexed implementation. Pass `--materialized` for
explicit worker scheduling. An independent pyramid sensor commits gain
before projection. To preserve that commit on failure, fusion requires at
most 2²⁰ columns and a sum of absolute coefficients ≤ 7/8 in every row.

Inspect the prepared labels before choosing the plugin. The CPU plugin
supports both forms. The CUDA plugin exposes the four fused row and
readout declarations listed above. Preparation preserves plugin selection
and leaves ordinary full-frame and explicit indexed links unchanged.

### Progressive detector blocks

Select the CUDA plugin on the reconstruction node. Set the rate of a
complete exposure on each node and enable FIFO delivery on the host.
For example, at 500 exposures per second with two blocks per exposure,
the input carries 1,000 blocks per second.

```text
pipewireao.fifo-inputs = true
graph.rate = "500/1"
```

Inside each node configuration set `rate = [ 500 1 ]`. Use the existing
CPU declaration's geometry, calibration and ports. Send calibrated FP32
blocks with a common acquisition identity and consistent exposure facts.
In the absence of physical identity, keep the same publication sequence
throughout the exposure. Use the first row as offset for row declarations
and the zero-based packet ordinal for readout declarations. Mark only the
final block with the SPA header marker.

The CUDA reconstruction node copies each borrowed input into its own
pinned slot. It defers publication until the last block. Missing, reordered
or corrupt blocks abandon the partial exposure. Numerical rejection
withdraws every output and preserves the previous successful normalization.
Start again at offset zero. The next complete result marks discontinuity.
A device fault requires replacing the owner.

With `execution-groups = true`, a host supporting
`spa_fgn_prepare_progressive_group` can bind the terminal reconstruction
directly to a closed-loop controller. The whole chain must come from the
same CUDA library. A single row or readout reconstructor gates the chain.
Its final vector must feed the controller directly. The remaining nodes
must depend on that controller. A second external data source, another
conditional boundary, an independently rejecting suffix or an unsupported
stage keeps the ordinary callbacks and host links.

The host still runs member callbacks in order. Only a complete, accepted
acquisition launches the controller graph. The controller reads the device
reconstruction after the terminal stream completes. No intermediate vector
returns through host memory. A public reconstruction tap requests a download.
Requesting either pyramid diagnostic downloads both. The block status and
controller status return to the host for validation. A private feedback
binding keeps its payload in alternating device slots. An ordinary feedback
binding also materializes its host payload. Deactivation or input rejection
retires partial work and keeps the accepted gain and feedback. Reset clears
history. A fatal suffix error requires reset before further replay. Whole-graph
asynchronous publication remains limited to complete-frame inputs.

On a host without the progressive entry point the standalone CUDA nodes
return terminal results through host ports, including both pyramid
diagnostics. Each downstream CUDA node uploads its input again.

### Private detector prefixes

The stock CPU and CUDA libraries export `spa_fgn_prepare_group`. Set
`execution-groups = true` inside `filter.graph` to enable preparation at
activation. No new descriptor or instrument-specific plugin is needed.

On CPU, a private `pyramid-image-f32` signal feeding only
the I4Q form of `dense-vector-reconstructor-f32` can occur anywhere in the
group. The reconstructor uses `ordered-input` with
`pipewireao/pyramid-i4q-signal-f32/1` and the calibration schema
`pipewireao/pyramid-i4q-reconstructor-f32/1`. The producer
writes all X values followed by all Y values in reconstruction column order.
This removes the per-frame reorder while retaining transactional publication.
A tap or another reader keeps ordinary interleaved X/Y pairs. Reference
signals and optical gains always use the public ordering. PipeWireAO locks
parameter updates for an admitted group. Set `execution-groups = false`
when live parameter replacement is required.

The following declarations must start the offered group in callback order.

- `pixel-calibration-u16-f32` → `shack-hartmann-image-f32` calibrates each
  requested window while measuring it. Flux and validity still include
  inactive windows. A second consumer or tap on the calibrated image keeps
  ordinary processing.
- `pixel-selection-f32` → `pixel-validity-f32` → `chopped-image-difference-f32`
  → `scc-pixel-residual-f32` combines selection, finite checks, differencing
  and reference subtraction. Connect the selected pixels directly to both
  validity and chop. Connect all three chop outputs to the residual. The
  detector mask can be sparse. The residual mask must select all of that
  vector. Additional readers of selected pixels, either validity vector
  before the residual, or the difference prevent fusion. Pair status can
  remain visible.

These are synchronous member callbacks. PipeWireAO retains scheduling,
metadata propagation and withdrawal. CPU stages the next selected exposure
in a second history buffer. CUDA uploads the input at selection and runs
the fused pixel kernel and acceptance check at chop. Rejection before chop
leaves history unchanged. Priming and too few valid pixels commit the
admitted exposure and withhold the residual at its ordinary callback.
The private host port buffers may remain reserved.

The host only offers a sample-rejecting group when it covers the full graph.
The CUDA plugin captures the detector and supported downstream operations
in one graph when only the primary slopes or residual vector feeds the
suffix and all detector outputs are private. The measurement stays on the
device through reconstruction, control, mirror projection and feedback.
Each exposure needs one replay, one completion wait and readback of the
requested outputs and status. The host selects the prebuilt chop role
after checking exposure metadata. A visible detector output or unsupported
suffix retains the original prefix and its host boundary.

For Classic, a warp loads and calibrates each window in tiles of 32 pixels.
The warp adds rounded terms in detector order, including a partial final
tile. This preserves the flux threshold decision. Weighted centroid updates
retain their fused arithmetic.

Rejected pairs never advance the integrator. A numerical error later in
the chain returns the private measurement to the ordinary member callbacks
so they report the failing operation in order. An already admitted SCC
exposure is never paired twice. A full reset restores captured replay.
The host freezes runtime updates for the admitted group until reconstruction.
Leave grouping off if those updates are needed.

### Two cameras sharing a mirror

Both stock libraries export `dual-controller-f32`. Use one ndarray node
with `independent-inputs = true` on the surrounding FGN graph. Connect
`scc` and `low-order` as independent, packed row-major FP32 images and
`demanded` as a conditional FP32 command. Both cameras supply a Header
and acquisition identity. SCC also supplies exposure duration and
optical chopping. The command has its own nonzero 16-byte `domain`,
generation and sequence. Negotiate reference timestamp storage on the
output when the cameras provide it. An empty output has no command.
The node owns the feedback delay, so no external feedback link is needed.

Set the calibration in the node configuration before activation. The
[small native fixture](../crates/filtergraph-fgn/tests/dual_controller.h)
shows a complete two-mode setup for both libraries.

* Each detector specifies `shape`, `schema`, a row-major selection `mask`
  and an optional `rate`. The command rate is the top-level `rate`.
* `reference_difference` uses the selected SCC pixel order. The low-order
  `x` and `y` arrays use the selected low-order pixel order. Set `origin`,
  `flux_threshold` and optionally `pixel_threshold` in that calibration.
* `controls` lists SCC then low order. Each entry supplies a reconstruction,
  modal reference, gain, pole, anti-windup gain, command projection and
  feedback selector. Matrices use the dense reconstructor configuration
  with initial coefficients. The shared `feedback` maps constraint residuals
  to modes before the two selectors.
* `full_size`, `active_to_full`, `pdm_to_vdm`, `shape_offset` and
  `vdm_to_pdm` define the shared mirror. `command` uses the PDM command
  configuration. Rebuild the instance for a calibration change.

For direct library use, prepare a `DualControlPlan` and pass it to
`CpuDualStages::new` or
`CudaDualStages::new`. Construct a `DualController` with a dedicated
command domain. Pass each newly available exposure to `process` in SCC
and low-order order, using `None` for an absent camera. Each call returns
at most one command, with both contributing exposure records. Do not
unconditionally publish the last command when the result is `None`.

Each branch retains its correction. Duplicate, stale and corrupt arrivals
are ignored. For buffers admitted by the host, the plugin also skips
media gaps and empty or corrupt chunks independently per input. The
PipeWireAO module withdraws zero-length inputs. Its graph validator
can still reject a short nonempty payload or missing required metadata
before the plugin sees the flags. Supply valid layout and metadata even
on flagged buffers, or withdraw the port for that cycle.

SCC priming alone produces no command. A simultaneous
low-order measurement can still drive the mirror. An invalid centroid
holds that branch. Only a successful shared mirror step returns updated
constraint feedback to the two integrators. A stage error stops the
composition until reset. A device fault requires a new controller.

CUDA prepares separate replays for the two independent branches and the
shared mirror. Each camera uploads one admitted image and reads status.
Corrections and delayed feedback stay resident. Only the mirror replay
reads the demanded command. The caller controls camera arrival timing.
For the CUDA library, `device` selects one visible device ordinal (default
zero). `host_centroid = true` selects `CudaDualStages::with_host_centroid`.
It computes the ordered low-order measurement on CPU and uploads two
offsets and the validity flag in three words. The SCC and both control
loops still run on CUDA. The default pure CUDA path computes the two
moments and flux in separate warps, preserving the selected pixel order
and separately rounded products. The CPU library accepts only default
CUDA settings.

Both libraries accept `strategy = "auto"` (default) or
`strategy = "materialized"` in the dual controller configuration. Auto lets
the SCC residual and CPU centroid read private pixels in detector order
directly. Materialized gathers the selected values first. The CUDA centroid
always consumes a complete selected port. A full identity selection on CUDA
can use the original image in either case. This setting keeps the same
arithmetic, camera metadata, command supervision and feedback.

For direct callers use `CpuDualStages::with_strategy` or
`CudaDualStages::with_options` and inspect `selection_storage()` for the SCC and
low-order cameras, respectively. `CudaExecutionGroup::with_options` also accepts a
`CudaGroupOptions` with this strategy. Inspect `detector_storage()` to see
whether a calibrated pyramid input uses compact staging. Publishing or
sharing that intermediate can require a full plane even with Auto.
Select the strategy before starting the processing loop.

Set `parallel_cog = true` to opt into the CUDA parallel centroid for
4,096 through 65,536 selected pixels. Other sizes retain ordered processing.
The device recomputes the sums in detector order when rounding could change
the validity decision. Parallel flux and offsets can differ from the ordered
result. Use a reference centroid and response matrix calibrated for that
reduction. A small zero-point shift can accumulate in the integrator even
when every measurement is valid. Qualify the resulting command history
before enabling this option.
It supports registered input and cannot be combined with `host_centroid`.

### Direct input mapping lifecycle

A single-declaration plugin can use `filtergraph_fgn::export_mapped_plugin!`
to expose the optional `spa_fgn_input_mapping_v1` callback. The host must
support that extension. Stock PipeWireAO 4.0.13 lacks the callback.
The ndarray filter-chain module reports direct external, ungrouped input
planes with their port index, base address, capacity in bytes and add/remove
flag. The callback runs under data-loop exclusion. Only register mappings
on ports the backend actually uses. Release only registrations you own,
before unmap. Never retain frame contents outside the process callback.

For mapped CUDA execution, register at buffer addition, obtain the device
alias and prepare each graph executable then. Reject an unknown address,
including an unexpected chunk offset. Synchronize device reads before
returning the loan. This interface leaves driver selection and pinning
policy with the plugin. It adds no CUDA requirement to PipeWireAO.
A plugin requiring this extension must fail closed if no mapping was
reported. The optional callback is independent of the staging path below.

### Staged CUDA inputs

On hosts with CUDA input registration support, set `pipewireao.cuda-input-device = 0` on the
receiving PipeWireAO filter and `registered_inputs = true` on the CUDA node.
Use the same visible ordinal as `device`. Both options default to off.
Registration is independent of the calibration and camera dimensions.
The plugin checks that the whole payload is inside one pinned range, then
finishes the host-to-device copy before graph launch. This removes a CPU
copy. The synchronous transfer can wait on other CUDA work, so qualify it
on the intended host before relying on a control deadline. Ordinary or
partially registered inputs retain private staging.

The reusable library entry points are `CudaExecutionGroup::with_registered_inputs`
and `CudaDualStages::with_registered_inputs`. Keep each complete source stable
through synchronous processing. The split `stage_chopped` interface, packed
pupil windows and worker handoffs retain owned staging. Use `process_chopped`
to admit and finish a chopped exposure within one borrow.

One dual instance executes synchronously on a single device. To use
several GPUs, place independent instances on different devices. Separate
PipeWire processes can also select different visible devices. Ordinary
FGN links between CPU and GPU instances pass through host buffers. This
does not split one shared feedback loop across devices or arrange peer
copies.

### Connected CUDA replay

On a PipeWireAO host with the experimental `spa_fgn_prepare_group`
extension, add this option **inside** the existing `filter.graph` object.
Keep the nodes, links, startup parameters and feedback connections unchanged.

```text
execution-groups = true
```

Leave the option out on released hosts that lack this extension. The
ordinary ABI 9 entry point still works. The host runs ordinary callbacks
when a plugin declines a candidate or exports no group hook.

At first activation the host adopts startup changes and offers consecutive,
connected nodes from the same library in processing order. The CUDA plugin
accepts a fixed-shape, complete-frame chain with one external data input
on the first node. Other data inputs must be earlier FP32 outputs or a
one-frame controller feedback link from a projection or a vector combination
in the same group. Supported operations are calibration from UInt16, FP32 pixel
selection, leaky integration, pyramid pupil imaging and reconstruction,
dense vector reconstruction, biquad cascades, vector offsets and linear
combinations, closed-loop correction and integration, mirror projection in
either direction, VDM shape offsets, system flat, engineering offsets, PDM
and tip/tilt command conditioning, and FP32 array copy.

A selection that addresses every input element in order shares the input
buffer. Other masks gather directly on the device. The leaky integrator
uses its construction state after reset and its accepted state thereafter.
If a selected value is non-finite, dense reconstruction rejects the frame.
Whole-group publication discards the candidate, including visible taps,
and keeps the last accepted state for the next frame. Member callbacks
can defer rejection to the dense node after a private, stateless selection,
copy or calibration prefix. Other prefixes require ordinary replay.

The plugin can publish fixed correction roles and current offsets from the
adopted science plans. Other input-dependent scheduling, priming, measurement sources
and acquisition-triggered resets require ordinary execution. Sample rejection
requires explicit host and plugin support for grouping, described below.
A mixed CPU/CUDA chain can group a compatible CUDA segment.

The host passes writable execution storage to request whole-graph
publication. This path stages one input and publishes all fixed-width
device results in one callback. The host validates layouts before replay,
preserves the current input metadata and commits output sizes together.

A null execution pointer requests grouped member callbacks, for example
when a fixed correction role is visible. The first member stages the
input, launches one CUDA Graph and synchronizes the stream once. Later
callbacks publish cached outputs with the usual chunk and metadata checks.
The host can also use these callbacks for a frame with incompatible layouts.

A sample-rejecting descriptor can only join a complete graph in either mode.
On rejection the host withdraws all outputs and skips feedback. This rule
also applies to a pupil node with no minimum configured because the flag
describes the descriptor's capabilities.

GPU consumers read producer buffers directly. With a CUDA 12.3 or later
driver, capture permits independent stages to execute concurrently. Each
stage waits for its same-frame producers. Matrix stages can reuse a cuBLAS
workspace along a proven dependency path. Independent branches use separate
workspaces, and delayed feedback never proves same-frame ordering. Readback
waits for all branches. Serial capture on older drivers uses one workspace. An FP32 copy used for
observation can share the source download. Its host port retains separate
storage. On CUDA 13.5 and later, groups capture one stream-ordered batch
for status and distinct visible outputs. Each destination is a separate
pinned allocation. The host checks status after synchronization and before
publication. Earlier drivers retain direct copies for small groups and
pack four or more distinct outputs with status when the layout fits.
The controller reads the previous constraint feedback
on the GPU. Complete-frame groups also materialize the host feedback bridge for
scheduling and sequential recovery.

A private detector calibration used solely by the immediately following
whole-image pupil operation uploads and calibrates the pupil coordinates
in declaration order, including masked coordinates and overlaps. The group
still accepts a full detector frame. A published calibration image or
another consumer of the calibration output keeps full-image calibration.

Complete-image pupil processing gathers detector coordinates in parallel and
uses the configured [pupil mean](algorithm-declaration-contract.md#pyramid-pupil-mean-and-minimum-flux).
With branch capture, readers of normalized pixels can
start while the reduction computes the next gain. These pixels depend on
the previous gain. Mean readers wait for the sum, and every publication waits
for the mean and all status checks. Eligible FP32 pupil reconstruction and mirror projection
matrices use cuBLAS in the group. The cuBLAS and ordered kernels can round
differently. A magnitude guard ensures finite partial sums in either order.
For a direct calibration → pupil → reconstruction path, preparation can
prove this guard from the UInt16 range, the captured flat and background,
a positive minimum mean, and the reconstruction matrix. Cold gain is zero.
Subsequent gains come from accepted means above the minimum. When both
operands are bounded by 2⁴⁰ and the matrix has at most 2²² columns, the
group omits the reconstruction validation kernel. Consumers still wait for
the matrix product. Other cuBLAS paths keep runtime checks. Inputs outside
the guard replay through the ordered operation, which decides whether the
frame succeeds.
Controlled extrapolation preserves directly copied coordinates, including
signed zero. Small and ineligible matrices use the existing CUDA kernels.

Each of two alternating device slots has a cold-start and a steady-state
executable. Reset selects cold start with zero feedback in the next slot
and retains the previous publication. When the first failing node reports
insufficient pupil flux and follows only optional detector calibration,
whole-graph publication discards the candidate without advancing the
device slot or host feedback. Grouped member callbacks also retain capture
when the pupil is first or follows private calibration. They report rejection
at the pupil callback. If calibration itself is visible, member callbacks
replay sequentially to publish the earlier result. After in-place withdrawal
the next exposure reuses the captured graph.
In synchronous mode, other numerical errors discard the candidate and
trigger a retry of the same frame through the ordinary CUDA callbacks.
Whole-group publication returns a retry result before writing any payload.
The host sees the first failing node and keeps earlier successful
publications. Subsequent frames use ordinary callbacks until all members
reset without intervening processing. A host using private feedback must
reset the complete chain and zero its retained feedback before processing
resumes. The next frame uses the prepared cold graph. If ordinary replay
left a member's last paired publication in the cold candidate slot, the
group copies that publication to the other slot before replay. This
preserves it if the first frame after reset also fails. A CUDA driver or
context failure stops the group until reconstruction.

### Deferred publication on Linux

A PipeWireAO build with the optional `spa_fgn_group_enable_async` extension
can delegate a complete direct group to one CUDA worker. Set
`pipewireao.completion-timeout-ns` and `pipewireao.publication-margin-ns`
on the ndarray filter chain. Use the same completion-capable build for the
driver and host. Select latest input, a non-polling data loop and a synchronous
follower. An older host may ignore these properties. Verify worker admission
before operating a controller. Keep synchronous execution by omitting both.

To pin the polling thread at startup, set `FILTERGRAPH_CUDA_WORKER_CPU`
in the FGN host environment to one decimal Linux CPU ID. The host process
and PipeWire loop keep their own placement. The selected CPU must be
available to the service's cgroup. Startup fails if the worker cannot
apply and verify the singleton mask. Omit the variable to inherit affinity.
Direct callers can use `CudaGroupWorker::with_notification_on_cpu`.
Placement does not reserve a core or change the scheduling policy.

The timeout starts when the filter receives the input. Reserve enough margin
for output copies, metadata, queueing and downstream work. The worker takes
a private input copy. The host releases the input loan and retains the output
buffers. The worker signals an eventfd after CUDA completion. The data loop
checks freshness and output ownership before accepting the complete set of
commands and supervision data. Expiry or rejection keeps the previous history.
The slot stays busy until completion drains, so new inputs are dropped while
the worker is busy. Reset requires an idle slot. An incompatible graph or
a worker fault fails closed. The data loop never retries through a synchronous
CUDA call. Control-plane shutdown can still wait for the driver.

The receiver must enforce its own acquisition deadline, coherent command
set and hold limit. Filter ingress excludes upstream delay. The configured
margin is a budget, with no guarantee of driver or operating system progress.

### Direct worker API

The FGN extension uses the Rust library's `CudaGroupWorker`.
A single owner can submit a
borrowed frame, release the loan and poll once per activation. The worker
owns all CUDA calls during replay. A second submission and reset both return
busy until the first result is consumed, including after `expire()`.

Use `CudaGroupWorker::with_notification` to wake a loop independently of the
next input. The worker signals after placing each result in the return slot,
including failures and expirations. Treat notifications as hints. The
callback must never block, panic or publish a frame. Keep the signal target
alive until the worker joins.

Use `try_complete` with a bounded acceptance predicate that checks the
deadline and downstream publication budget after observing completion.
A discarded frame leaves the accepted device history in place.
Direct callers can handle `Retry` on the control plane. Copy
`retry_input()` before extracting the group on the control plane. Compact
ingress retains one full host frame for retry and packs only selected pixels
for upload. Other inputs use the existing pinned buffer. The polling worker
needs CPU capacity. Destruction joins the worker and can block indefinitely
on a stalled driver, so keep it off the data loop.

Grouped startup temporarily holds both standalone and grouped resources.
Accepted groups are fixed until graph reconstruction. Runtime changes to
their properties and parameters return `-EBUSY`. Keep grouping disabled for
graphs that require live tuning.

### Runtime updates and timing

**Ungrouped updates and faults.** The control thread validates replacements using the
same scientific plans as CPU, prepares new device storage, and reclaims the
retired graph before preparing another replacement. Budget for both active
and replacement storage. At adoption, pyramid normalization and integrators
transfer committed history on the device. Biquad coefficient updates reset
history as on CPU. The host reports the new active generation only after the
transfer succeeds. A failed transfer leaves the previous generation active
and inhibits processing until the host recreates the instance. A driver or
cuBLAS execution fault also requires recreation. Preparation reports driver
loading and device setup errors on the control thread.

CUDA calls during preparation, processing, replacement and destruction
restore the calling thread’s CUDA context, including a previously unbound
thread. Other plugins can share the same host thread.

**Timing.** The data loop waits for CUDA, including during history transfer.
This path is experimental and does not meet the nonblocking execution and
adoption requirements in CAL-DECL-007 and CAL-PROP-008. Verify end-to-end
latency under the target load before considering instrument use.

## Sample rejection

For `vdm-shape-offset-f32`, a nonfinite value in the requested vector
withdraws the sample, including command and feedback. CPU and CUDA can
process the next valid request without reset. The first error in coordinate
order governs the result. In particular, a sum that overflows before a
later invalid request remains a process failure. Calibration adoption
errors do not enter this recovery path.

`dense-vector-reconstructor-f32` rejects NaN or infinity in its input
vector on both CPU and CUDA. Pixels excluded by an upstream selection
do not enter that vector. The host withdraws all outputs for that cycle,
including any downstream command and feedback. Processing can resume on
the next valid sample without a reset. Overflow from finite inputs and
invalid layouts remain process errors. Direct Rust callers continue to
receive the original `GemvError`.

With `minimum_mean_pupil_intensity` configured, `pyramid-pupil-image-f32`
rejects a mean at or below the floor. The host can
withdraw every output for that cycle and retain the previous feedback.
The next usable exposure uses the last accepted gain. Non-finite input,
overflow and layout errors retain their process failure behavior. A rejected
sample does not renew the receiver's command lease.

`scc-pixel-residual-f32` rejects the graph sample when `pair-status` is
priming or unrecognized, or when too few selected pixels are valid. The
graph withdraws every output from that cycle and
reports `SPA_FGN_PROCESS_RESULT_SAMPLE_REJECTED`. A later usable
pair can publish normally. Buffer layout and storage failures still return
negative errors. An invalid calibration fails preparation and leaves the
active calibration in place.

The descriptor sets `SPA_FGN_PROCESS_FLAG_SAMPLE_REJECTION` in the optional
ABI 9 `process_flags` field. The callback returns `SPA_FGN_SAMPLE_REJECTED`
(`-ENODATA`) with zero output chunk sizes. Hosts that predate this extension
treat that status as a process failure. Direct Rust calls retain the typed
SCC errors and, for a complete pair with insufficient valid pixels, the
calculated diagnostic values.

## Controller reset and priming

`reset_on_acquisition_generation` names the input that supplies physical
acquisition identity to a node. Nodes that declare a bounded, allocation-free
data-loop reset can enable it. The modal LQG configuration is described in
[Pair a slow exposure with a fast applied command](exposure-mean.md).

Set `prime_on_input = input` for `leaky-integrator-f32`, or
`prime_on_input = residual-error` for `closed-loop-integrator-f32`. The
same residual selection applies to `validity-gated-closed-loop-integrator-f32`
when its Boolean measurement validity accompanies the same acquisition. The
controller publishes `<node>:closed.primed` as a read-only Boolean in native
`PropInfo` and `Props`. The selected input must be a data input with the
`pipewireao/controller-residual-error-f32/1` schema and support acquisition
identity and exposure duration. Constraint feedback remains a separate data
input and cannot supply the priming evidence. The validity-gated controller
also requires every element of its measurement validity to be true. An absent,
corrupted or different acquisition on that port clears priming.
Set `props = { closed = false }` to start this controller open. Initial
activation requires an open plan, and the first cycle verifies the applied
value before executing the integrator. Feed this
input from a measurement path that establishes usable residuals. For a chopped
measurement, that path must establish a valid pair before delivering a residual.
A sensor that emits a finite placeholder during normalization or a dark
exposure needs upstream validity handling before selecting this guard.

The value starts false and follows the latest residual processed with `closed`
false. It requires finite data, a positive acquisition sequence and exposure
duration, and an uncorrupted sample. Rejection, closure, deactivation and reset
clear the observation. Deactivation and reset preserve the applied closure
setting. If an upstream rejection ends the graph cycle before the controller
runs, the controller retains its previous observation until its next process
callback, deactivation or reset.
Changes to the observation trigger native property publication while
leaving the requested and active property generations unchanged. Session
admission and authorization of Close belong to the client that manages the session.


For a pyramid or Shack–Hartmann graph, set `measurement-source` on the
controller node to the upstream sensor node name. Use a native host with
measurement-source support. The sensor and residual must report the same
acquisition identity. The pyramid source requires finite selected pupil pixels
with a positive sum. Shack–Hartmann requires finite slopes and at least one
valid active subaperture. A rejected SCC sample clears downstream priming where
the host supports rejection notifications. It keeps the controller state and
the priming of unrelated branches.

## Software identity

`const char *filtergraph_software_version(void)` returns immutable,
NUL-terminated UTF-8 JSON owned by the loaded library. Do not free or modify it.
It is an optional control-path query, independent of plugin instances and
processing. Example:

```json
{"version":"0.4.0","git_commit":"<40-digit Git commit>","git_dirty":true}
```

`version` is Cargo's package version. `git_commit` and `git_dirty` are captured
by the bundle's Cargo build script from the source checkout at compilation;
`git_dirty` is `true` when `git status --porcelain --untracked-files=normal`
reports changes, otherwise `false`. Ignored build output does not count.
Unavailable Git information is JSON `null`. The source file must be tracked
by the detected repository; a source archive nested in an unrelated Git checkout
does not adopt that checkout’s identity. Querying a copied artifact, changing
the caller's directory, or editing a checkout after compilation cannot change
the returned string. This identifies the built software, not a result, graph
configuration, calibration, or later checkout. It does not claim a content hash
of dirty sources or a reproducible binary. Cargo watches known source files and
Git HEAD/index/ref changes; force a rebuild after adding an otherwise unwatched
untracked file when that file must affect the dirty marker.

For example, Python can query the built library without starting PipeWire:

```python
import ctypes, json
library = ctypes.CDLL("/absolute/path/libfiltergraph_fgn_bundle.so")
library.filtergraph_software_version.restype = ctypes.c_char_p
print(json.loads(library.filtergraph_software_version()))
```

The identity names are external software metadata: Cargo owns `version`, Git
owns `git_commit` and `git_dirty`, and this document owns the single optional
`filtergraph_software_version` C query. Scientific schema names are unchanged.
The native declaration test loads the actual shared library, checks identity
against the build checkout, verifies the exact dynamic exports, and then runs
all declarations through the real C graph host. The C test uses synthetic inputs.

## Verify against the native host

Use matching PipeWireAO 5.x sources and a configured Meson build with SPA
plugins enabled. The test checks the SDK major version, the header ABI and
the shared library entry point. It also exercises wide offsets and lengths
with sparse mappings in the native graph. The graph copies two floats at a
time. Run these checks from the repository root.

```sh
python3 scripts/test_fgn_declaration.py \
    --fgn-source /absolute/path/to/PipeWireAO \
    --fgn-build /absolute/path/to/PipeWireAO/build
python3 scripts/test_fgn_release_panic.py
python3 scripts/test_fgn_release_panic.py --blas
```

Repeat the declaration command with `--no-default-features` to check the
portable CPU backend. The release checks also verify the staged library
and the embedded source identity.

On a GPU host add `--cuda` to the declaration command to exercise the second
shared library against the same C host. A host with
`SPA_FGN_MEASUREMENT_SOURCE_SUPPORTED` also tests active-subaperture priming,
pyramid priming and rejection of incomplete SCC pairs. The workspace
all-features test runs the portable configuration check on hosts without a GPU.

Run the full CUDA adapter suite with

```sh
cargo test --release --locked -p filtergraph-fgn-bundle \
    --no-default-features --features cuda --example filtergraph_fgn_cuda \
    -- --include-ignored
cargo test --release --locked -p filtergraph-cuda --features cuda \
    --test execution_group -- --include-ignored --test-threads=1
```

The tests exercise the public host's ABI, graph preparation, and numerical
callbacks with synthetic data. Device delivery and real-time timing are
qualified by each downstream deployment.

## Mapped DMA-BUF inputs and outputs

On Linux, a PipeWireAO host implementing mapped ndarray DMA-BUFs accepts
`pipewireao.ndarray.mapped-dmabuf = true` in the module arguments. A peer must
provide CPU-mappable linear storage. Check the actual negotiated buffer type.
FGN receives normal host payloads under the existing borrow rules. CUDA
transfers may still be required. Device-only GPUDirect allocations require
a separate device-address interface.

## Device-only RDMA coordinator

On Linux, enable the `filtergraph-fgn` feature `rdma` for
`filtergraph_fgn::rdma::RdmaPool`. The process must expose the five functions
from PipeWireAO's `pipewire/rdma.h` throughout the pool lifetime. Preparation
resolves the API once. Create the pool from the negotiated input and output
formats and a vector of byte capacities, including room for offsets. Slot
indices are zero-based. Give the peer only the owned FDs from `export`.

Call `process` on a dedicated coordinator with exclusive FD-only SPA buffers
in port order after peer completion. Its closure receives a borrowed nonblocking
CUDA stream handle, then input and output device addresses. Submit work on
that stream or join other work to it before returning. For example, a device pyramid graph takes the image address
and three disjoint destinations for normalized pixels, mean and reconstruction.
Validate the graph's port shapes and roles before invoking its device entry point.
Return true only for an accepted frame. A rejection or panic requests discard.
Keep device submission errors distinct from numerical rejection in the caller.
A finish failure requires quarantine and teardown. Explicitly call `close`
after peer deregistration and closing all duplicates.

This API does not route ordinary FGN host slices to the device. The owner must
supply a device executor and handle queueing, frame identity and peer completion.
The native finish waits for the pool stream and may block.

For the stock synchronous FGN module, create 2 to 64 complete slot sets, each
in input then output port order. Export the input slots before attachment.
Call `RdmaPool::with_fgn_context` on the context owner thread and load
`libpipewire-module-ndarray-filter-chain` inside the closure with
`pipewireao.ndarray.staged-rdma = true`. The module allocates the output
buffers. Both peers must complete DMA before queueing or returning buffers.
Destroy the module before closing the pool. Use complete data ports and
fixed calibration, without deferred completion or feedback bridges.

This mode uses pinned staging for the stock plugin ABI. Each valid input
moves D2H and each published output moves H2D, in addition to any plugin
transfers. The data loop waits for both phases. Use the direct executor for
device-only handoff. Neither path performs NIC registration.

The opt-in `rdma` test requires a CPU-only PipeWireAO build with the
`rdma-test-driver.c` stand-in visible in the process. Run
`cargo test -p filtergraph-fgn --features rdma --test rdma -- --ignored` with
that library preloaded. The test checks the stand-in marker before creating a pool.

### Direct device processing

Use the [native device-loan API](https://github.com/DarrylGamroth/PipeWireAO/blob/4b9ab5c85f3146bdafc8f9f10915f89321582cc2/doc/dox/internals/ndarray-rdma.md)
built with `-Dgpudirect=true`. The original 4.0.13 binary predates these
symbols. A compatible host, the device entry point in **each** loaded
plugin and a capable peer are separate requirements. Enabling the Rust
`rdma` feature supplies coordinator bindings. It does not select a transport.

For example, a packed 1024-element Float32 input and 64-element Float32
output with two rotations and zero offsets use capacities
`[4096, 256, 4096, 256]` in bytes. Export slots 0 and 2 to the producer
before attachment. The module supplies slots 1 and 3. Include only active
external data ports, omitting internal edges and fixed parameter inputs.
Load the module inside `RdmaPool::with_fgn_context` as for staged execution,
changing the module setting below. A configuration file alone cannot supply
the process-local pool.

Select `pipewireao.ndarray.device-rdma = true` alone with a scoped pool and
synchronous execution. Build the host and bundle together against the
`spa_fgn_prepare_device_v2` extension. The CPU bundle provides a device copy
through the pool. The CUDA bundle also admits fixed-configuration processing,
including multi-input nodes, progressive reconstructors and the native dual
controller. Device admission takes ownership of the prepared operation.
Rebuild the graph to change parameters or switch execution modes.

| Operation | Per-frame data movement |
| --- | --- |
| Copy and identity selection | One device copy |
| Pixel validity | Direct input and output loans |
| Fixed-address captures | Device copies into capture operands and out to loans, with status readback where required |
| Progressive reconstruction | Device block assembly, control and status transfers, device output on completion only |
| Dual controller | Device camera inputs and command copy, internal device feedback and host supervision |

Internal links use pool device scratch. Ordinary preparation can still reserve
host buffers. Metadata, acceptance decisions and state transitions remain on
the host. This mode avoids host payload staging but still uses device bandwidth.
A rejected sample publishes no command. Incomplete progressive inputs defer
publication. Stopping abandons unfinished assembly.

External Bool8 inputs are unsupported because canonical values cannot be
assumed. Connect a trusted validity producer in the same library. Use GPU
centroid processing for the dual controller. External feedback links, separate
execution groups and runtime property updates are unsupported. An unsupported
binding fails preparation without an implicit host fallback. Verify device
execution and numerical parity on the target hardware before deployment.

### Switching two resident parameter plans

A parameter-only instance using `ParameterRuntime` exposes the runtime Long
property `<node>:switch-parameter-generation`. Its readback counts adopted
plans, independently of Header sequences. Load A and B through the ordinary
ndarray port and confirm each adoption. With B active at generation 2, write
3 to select A and 4 to return to B. Every accepted selection reuses the
entire predecessor plan, including all its parameters. Treat the generation
as local to this instance and discard its history across a restart.

Wait for the expected generation and active parameter sequence before the
next request. A successful Props call queues a request. At the frame boundary
the host commits it, advancing the requested parameter sequence by one.
Successful adoption advances the active sequence and generation. Read the
same snapshot again after a lost acknowledgement. Replaying an old number
cannot toggle the plan again. Check the output separately for delivery.

The ordinary control owner must serialize writes. A fresh parameter
preparation reclaims the predecessor, even if the new coefficients later
fail validation. Finish rollback decisions before starting another upload.
A discarded selection keeps both plans. Busy, stale, startup, overflow and
failed-transition requests cannot replace the active plan. The separate
mixed scalar and parameter runtime does not expose this operation.

### Keeping a rollback plan through another upload

The default is two buffers. Set `parameter_buffers = 3` in the parameter-only
algorithm's FGN `config` to protect the first uploaded plan across further
updates. Direct Rust users can construct `ParameterRuntime::triple_buffered`
and `ParameterStorage::triple_buffered`. Storage-aware algorithms lazily
cache up to three arrays per participating port. Budget separately for
startup data, workspace and derived coefficients.

After uploading A and B, prepare C on the serial owner. Frames continue on B.
A failed or discarded preparation leaves A selectable and does not acknowledge
C. A successful upload commits as usual at the next graph boundary. Wait for
its active sequence. With C active, writing generation 4 to
`switch-parameter-generation` selects A and pins C. Writing 5 switches back.
Later uploads recycle the unprotected slot. This policy preserves the pinned
plan across multiple refreshes. It does not select arbitrary buffer indices.

There is still one outstanding transaction per instance. Wait for a busy
preparation or adoption to finish before requesting rollback. Rejected
workspace transitions still fault the instance. Deactivation and cleanup
remain the recovery boundary. A third slot permits preparation during frame
processing but does not isolate memory bandwidth.

## Live host and CUDA stage timing

Use a PipeWireAO NDArray filter-chain host with `SPA_FGN_STAGE_TRACE_VERSION`
support. Set `PIPEWIREAO_TRACE_STAGES=1` before loading the module. The
matching PipeWireAO profiler carries stage batches together with ordinary
cycle timing on the selected core. Open **CPU/GPU timeline** in the
GUI or TUI workspace and select detailed tracing in Settings.

The host times each plugin dispatch in execution order. It records grouped
execution separately and marks retries, skipped stages, errors and device
submission. A successful dispatch can still produce conditional outputs.
Host times include any synchronous device wait and exclude final output publication. The
scientific plugin ABI is unchanged. The host uses a fixed-size ring and
pauses detailed records when no detailed subscriber is present. Unset the
variable before creating the graph to disable recording.

For the CUDA bundle, also set `PIPEWIREAO_TRACE_GPU=1` before preparing
the graph. The optional `spa_fgn_cuda_timing_v1` extension brackets one
synchronous dispatch on the same thread. The executor calls it with 1 to
arm collection and 0 to read a completed pair. It returns the elapsed
nanoseconds plus one, or zero when unavailable. The CUDA executor allocates
event pairs at graph preparation and records them on the private stream
around the graph launch. The observer receives a duration relative to the
first event. Copies outside the captured graph are excluded. No additional
stream wait is introduced.

Set `PIPEWIREAO_TRACE_GPU=algorithms` to add CUDA event pairs for
input/status setup, each execution step and readback in a captured group.
The sampled graph uses external event nodes and shares the normal graph's
buffers. Unsampled calls use the original executable. Each node in this
group plan contributes one interval. The graph join
precedes readback, so independent branches can overlap. Standalone
replays retain the aggregate pair.

The optional `spa_fgn_cuda_timing_spans_v1` consumes the same token as
`spa_fgn_cuda_timing_read_v1` and returns the same duration encoding.
Its output is an array of 64-bit words. The first word is the step count
(zero for aggregate timing), followed by the step layout, monotonic
nanoseconds at launch entry, launch return and synchronization return,
then pairs of CUDA offsets in nanoseconds for setup, readback and each step.
For a single fused prefix the layout is its width, or 1 for ordinary
steps. For other plans bit 63 is set and bit i joins logical stages i
and i+1 (zero-based). The number of steps plus the number of joins
must fit in 64 stages. The host passes capacity in words and consumes
each token exactly once.

Set `PIPEWIREAO_TRACE_GPU_EVERY=10` to sample invocation 1, 11, 21 and so
on. Use a positive 32-bit interval. The default is 1. The host decides once
per graph call, including any group attempt, retry and individual stages.
Intervening calls run normally without host spans or CUDA event records.
The PipeWire profiler remains independent.

Set `PIPEWIREAO_TRACE_GPU_ASYNC=1` to defer elapsed-time queries and ring
publication to the host's `fgn-gpu-reader` thread. This requires matching
versions of the host and CUDA bundle. After arming, the dispatch thread
calls `spa_fgn_cuda_timing_take_v1` instead of reading the pair. The host
must pass each non-null token exactly once to the same library's
`spa_fgn_cuda_timing_read_v1` and drain the reader before unloading.
A single outstanding batch retains all event pairs. While it is pending,
the host skips scheduled samples and counts them at shutdown. Recording
events and launching the graph still cost time on sampled frames.

A dispatch with multiple replays has no single event pair. Asynchronous
workers and device loans do not report a duration. Timing remains opt-in. Check the added submission and
query overhead against the application's period before deployment.

The trace dictionary names each dispatch with the configured node `name`.
The executor includes the descriptor `label` when both strings fit in the
128-byte slot. Search by either value in the waterfall. A whole-graph
publication lists its members in execution order and has one duration.
