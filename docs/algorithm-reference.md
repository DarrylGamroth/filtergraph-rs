# Algorithm configuration and ports

Every entry describes one declaration. Follow the source link for the scientific
contract and preparation checks. The prepared instance determines dimensions
and schema IDs that depend on geometry, calibration or the model. A catalog
entry alone does not establish backend or transport support.

Fields marked **required** have no default. A construction field is supplied
when creating the node. A rebuild field affects graph construction. Neither
is a streaming update. Parameter inputs carry sparse updates separately from
sample inputs. Runtime properties are listed independently of parameters.

Ports appear in declaration order. Metadata names the source input where one
is declared. Conditional outputs may be absent on a successful step, for
example while assembling a frame. Check processing status and publication
before reading a buffer. A failed call may already have written diagnostics.
A published validity flag can also indicate an unusable measurement.

Regenerate with `python3 scripts/generate_algorithm_reference.py` from the repository root.
Pass `--check` to verify this file.

### Detector calibration and assembly

Use signed calibration for floating samples and unsigned calibration for raw counts. Row offsets locate horizontal strips. Readout ordinals select acquisition blocks. Assemble a frame only for consumers that require one.

- [pixel-calibration-f32](#pixel-calibration-f32)
- [pixel-calibration-u16-f32](#pixel-calibration-u16-f32)
- [pixel-calibration-row-u16-f32](#pixel-calibration-row-u16-f32)
- [pixel-calibration-readout-u16-f32](#pixel-calibration-readout-u16-f32)
- [detector-frame-assembler-f32](#detector-frame-assembler-f32)

### Selection and centroiding

Use extraction for rectangles, selection for an ordered mask and validity for sample quality. Only use weighted centroiding when the calibration supplies pixel weights.

- [region-extraction-f32](#region-extraction-f32)
- [pixel-selection-f32](#pixel-selection-f32)
- [pixel-validity-f32](#pixel-validity-f32)
- [center-of-gravity-f32](#center-of-gravity-f32)
- [weighted-center-of-gravity-f32](#weighted-center-of-gravity-f32)

### Pyramid sensing

Keep I4Q differential signals distinct from normalized pupil pixels. Choose rows for contiguous strips and readout blocks for acquisition order. A partial frame must never replace the committed normalization gain.

- [pyramid-image-f32](#pyramid-image-f32)
- [pyramid-pupil-image-f32](#pyramid-pupil-image-f32)
- [pyramid-pupil-flux-u16-f64](#pyramid-pupil-flux-u16-f64)
- [pyramid-whitening-u16-f32](#pyramid-whitening-u16-f32)
- [pyramid-pixel-row-f32](#pyramid-pixel-row-f32)
- [pyramid-measurement-block-f32](#pyramid-measurement-block-f32)
- [pyramid-readout-measurement-block-f32](#pyramid-readout-measurement-block-f32)
- [pwfs-row-reconstructor-f32](#pwfs-row-reconstructor-f32)
- [pwfs-readout-reconstructor-f32](#pwfs-readout-reconstructor-f32)

### Shack–Hartmann sensing

Use an image centroid for complete frames. For progressive processing, emit completed measurements or reconstruct directly. A summary is a separate diagnostic consumer of slopes, flux and validity.

- [shack-hartmann-image-f32](#shack-hartmann-image-f32)
- [shack-hartmann-weighted-centroid-f32](#shack-hartmann-weighted-centroid-f32)
- [shack-hartmann-summary-f32](#shack-hartmann-summary-f32)
- [shack-hartmann-measurement-block-f32](#shack-hartmann-measurement-block-f32)
- [shack-hartmann-weighted-measurement-block-f32](#shack-hartmann-weighted-measurement-block-f32)
- [shwfs-readout-measurement-block-f32](#shwfs-readout-measurement-block-f32)
- [shwfs-row-reconstructor-f32](#shwfs-row-reconstructor-f32)
- [shwfs-readout-reconstructor-f32](#shwfs-readout-reconstructor-f32)

### Other wavefront sensors

Select by the physical sensing model. For ML-LLOWFS graphs specify the model topology, input schema and output schema explicitly.

- [bi-o-edge-image-f32](#bi-o-edge-image-f32)
- [curvature-paired-channel-f32](#curvature-paired-channel-f32)
- [curvature-paired-image-f32](#curvature-paired-image-f32)
- [zernike-pupil-signal-f32](#zernike-pupil-signal-f32)
- [ml-llowfs-f32](#ml-llowfs-f32)

### Linear reconstruction

After a raw inverse, connect its increment and the command adopted at exposure time to `neighbour-regularization-f32`. Feed the guarded increment and the same ordered measurements to `differential-piston-f32` before the integrator. Replace all coefficients of each stage together. Use `local-filter-bank-f32` for overlapping or variable-rank calibrated gathers before reconstruction. Use `compact-reconstructor-f32` for pre-fitted separable, sparse and low-rank terms on full square signal planes. Use `dense-vector-reconstructor-f32` for a complete measurement. Set `input_count` to the number of matrix columns. Matching input and calibration schemas select N × 2 I4Q (all X then all Y), N × 2 Shack–Hartmann (successive X/Y pairs), 4 × N pupil pixels (one pupil at a time) or selected SCC residuals in controller calibration order. Other vectors follow matrix column order. Connect the measurement to `ordered-input` and read `output`. For progressive input, connect the WFS block’s `measurements` to `ordered-input` with the same full measurement and calibration schemas. Graph preparation binds columns, count and block rate and can fuse a private pair. Use `incremental-dense-reconstructor-f32` directly for external indexed packets. Pseudo-open-loop reconstruction additionally needs the applied mirror shape for the exposure.

- [dense-vector-reconstructor-f32](#dense-vector-reconstructor-f32)
- [local-filter-bank-f32](#local-filter-bank-f32)
- [neighbour-regularization-f32](#neighbour-regularization-f32)
- [differential-piston-f32](#differential-piston-f32)
- [compact-reconstructor-f32](#compact-reconstructor-f32)
- [incremental-dense-reconstructor-f32](#incremental-dense-reconstructor-f32)
- [pseudo-open-loop-reconstruction-f32](#pseudo-open-loop-reconstruction-f32)

### SCC sensing and control

Both chopped differences retain a rolling pair and subtract unfringed from fringed. Use the image ports for explicit validity and pair status, including selected-pixel control. Use detector ports for a complete ROI with acquisition identity and NaNs for priming or invalid pixels. Integrated correction also owns sign, bias and command limits. Weighted regularized reconstruction solves a changing system. Four-image probe subtraction has a separate order.

- [chopped-image-difference-f32](#chopped-image-difference-f32)
- [chopped-detector-difference-f32](#chopped-detector-difference-f32)
- [scc-pixel-residual-f32](#scc-pixel-residual-f32)
- [scc-spatial-carrier-demodulation-f32](#scc-spatial-carrier-demodulation-f32)
- [scc-weighted-regularized-reconstructor-f32](#scc-weighted-regularized-reconstructor-f32)
- [scc-push-pull-response-f32](#scc-push-pull-response-f32)
- [scc-correction-f32](#scc-correction-f32)

### Temporal alignment and filtering

Distinguish delaying a value from averaging an exposure or applying a recursive filter. Preserve the sample identity and reset rules of the selected operation.

- [frame-delay-f32](#frame-delay-f32)
- [exposure-mean-f32](#exposure-mean-f32)
- [biquad-cascade-f32](#biquad-cascade-f32)

### Controllers and allocation

Select the controller by its state equation and validity policy. Allocate a correction to physical coordinates separately from integrating its error.

- [leaky-integrator-f32](#leaky-integrator-f32)
- [closed-loop-integrator-f32](#closed-loop-integrator-f32)
- [validity-gated-closed-loop-integrator-f32](#validity-gated-closed-loop-integrator-f32)
- [closed-loop-correction-f32](#closed-loop-correction-f32)
- [modal-lqg-f32](#modal-lqg-f32)
- [corrector-allocation-f32](#corrector-allocation-f32)

### Mirror coordinates and feedback

Choose a transform by its source and destination coordinates. Forward command projection and reverse applied-command feedback have different calibration matrices.

- [controller-to-vdm-f32](#controller-to-vdm-f32)
- [vdm-to-pdm-f32](#vdm-to-pdm-f32)
- [fixed-zero-vdm-to-pdm-f32](#fixed-zero-vdm-to-pdm-f32)
- [pdm-feedback-to-vdm-f32](#pdm-feedback-to-vdm-f32)
- [vdm-feedback-to-controller-f32](#vdm-feedback-to-controller-f32)
- [vdm-shape-offset-f32](#vdm-shape-offset-f32)
- [physical-offset-reference-f32](#physical-offset-reference-f32)

### Command conditioning

Use the mirror and tip–tilt command declarations for their physical units. Keep power, stroke and neighbour constraints explicit. A change of limiter placement changes the feedback contract. Configure DAC quantization and dither in the device driver. Use vector conditioning only for generic components with caller-defined schemas.

- [pdm-command-f32](#pdm-command-f32)
- [tip-tilt-command-f32](#tip-tilt-command-f32)
- [vector-conditioning-f32](#vector-conditioning-f32)
- [pdm-system-flat-f32](#pdm-system-flat-f32)
- [pdm-engineering-offset-f32](#pdm-engineering-offset-f32)
- [pdm-command-power-limit-f32](#pdm-command-power-limit-f32)
- [pdm-stroke-optimization-f32](#pdm-stroke-optimization-f32)
- [inter-actuator-stroke-limit-f32](#inter-actuator-stroke-limit-f32)

### Interaction matrix calibration

Generate positive and negative probes in the calibrated basis. Use the matching zonal or Hadamard decoder. Matched differencing primes both histories together before producing differences.

- [modal-push-pull-f32](#modal-push-pull-f32)
- [zonal-push-pull-f32](#zonal-push-pull-f32)
- [hadamard-push-pull-f32](#hadamard-push-pull-f32)
- [zonal-interaction-matrix-f32](#zonal-interaction-matrix-f32)
- [hadamard-interaction-matrix-f32](#hadamard-interaction-matrix-f32)
- [matched-calibration-differencing-f32](#matched-calibration-differencing-f32)
- [interaction-matrix-stability-f32](#interaction-matrix-stability-f32)

### DO-CRIME calibration

Distinguish excitation, centered covariance accumulation and the final estimate. Choose open or closed loop according to the acquisition. A rejected sample cannot advance the covariance count.

- [docrime-excitation-f32](#docrime-excitation-f32)
- [docrime-binary-excitation-f32](#docrime-binary-excitation-f32)
- [docrime-covariance-f32](#docrime-covariance-f32)
- [docrime-open-loop-interaction-matrix-f32](#docrime-open-loop-interaction-matrix-f32)
- [docrime-closed-loop-interaction-matrix-f32](#docrime-closed-loop-interaction-matrix-f32)

### Optical gain

Keep injected dither, estimation, accepted gain updates and application separate. They operate at different stages of the measurement and control cycle.

- [optical-gain-dither-f32](#optical-gain-dither-f32)
- [optical-gain-estimator-f32](#optical-gain-estimator-f32)
- [optical-gain-update-f32](#optical-gain-update-f32)
- [optical-gain-correction-f32](#optical-gain-correction-f32)

### Statistics and spectra

Use array statistics for one sample.

- [array-statistics-f32](#array-statistics-f32)

### Vector utilities

Use a linear combination for multiple scaled inputs and an offset for an additive calibration. Connect readers directly unless an independent buffer is required. Use the explicit copy to establish that ownership boundary.

- [ndarray-copy-f32](#ndarray-copy-f32)
- [vector-linear-combination-f32](#vector-linear-combination-f32)
- [vector-offset-f32](#vector-offset-f32)

### Focal plane measurements

Use aperture photometry followed by registration for single exposures. For four orders per square use satellite orders, grid fitting and optional reference monitoring. Predictions use one-based detector coordinates.

- [aperture-photometry-f32](#aperture-photometry-f32)
- [aperture-photometry-u16](#aperture-photometry-u16)
- [focal-plane-registration-f64](#focal-plane-registration-f64)
- [satellite-orders-f32](#satellite-orders-f32)
- [satellite-orders-u16](#satellite-orders-u16)
- [satellite-grid-f64](#satellite-grid-f64)
- [satellite-reference-f64](#satellite-reference-f64)

## aperture-photometry-f32

[`AperturePhotometryF32`](../crates/filtergraph-algorithms/src/algorithms/image/aperture_photometry.rs) · `AperturePhotometryF32Configuration` · Runtime properties — yes

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `input_schema` | **required** | rebuild |
| `predictions_xy` | **required** | rebuild |
| `search_px` | **required** | rebuild |
| `aperture_px` | **required** | rebuild |
| `background_px` | **required** | rebuild |
| `min_snr` | **required** | rebuild |
| `min_minor_px` | **required** | rebuild |
| `saturation` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `image` | input | Float32 | — | no |
| `apertures` | output | Float64 | image | no |

## aperture-photometry-u16

[`AperturePhotometryU16`](../crates/filtergraph-algorithms/src/algorithms/image/aperture_photometry.rs) · `AperturePhotometryU16Configuration` · Runtime properties — yes

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `input_schema` | **required** | rebuild |
| `predictions_xy` | **required** | rebuild |
| `search_px` | **required** | rebuild |
| `aperture_px` | **required** | rebuild |
| `background_px` | **required** | rebuild |
| `min_snr` | **required** | rebuild |
| `min_minor_px` | **required** | rebuild |
| `saturation` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `image` | input | UInt16 | — | no |
| `apertures` | output | Float64 | image | no |

## array-statistics-f32

[`ArrayStatisticsF32`](../crates/filtergraph-algorithms/src/algorithms/array_statistics.rs) · `ArrayStatisticsF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `size` | **required** | rebuild |
| `mode` | **required** | rebuild |
| `window_samples` | `1` | rebuild |
| `time_constant_s` | `1.0` | rebuild |
| `sample_period_s` | `1.0` | rebuild |
| `max_state_bytes` | `268435456` | rebuild |
| `input_schema` | **required** | rebuild |
| `mean_schema` | **required** | rebuild |
| `variance_schema` | **required** | rebuild |
| `stddev_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `sample` | input | Float32 | — | no |
| `mean` | output | Float32 | sample | no |
| `variance` | output | Float32 | sample | no |
| `stddev` | output | Float32 | sample | no |
| `sample-count` | output | UInt64 | sample | no |
| `complete` | output | Bool | sample | no |
| `variance-valid` | output | Bool | sample | no |

## bi-o-edge-image-f32

[`BiOEdgeImageF32`](../crates/filtergraph-algorithms/src/algorithms/wavefront_sensor/bio_edge_image.rs) · `BiOEdgeImageF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `pupil_size` | **required** | rebuild |
| `pupil_origins` | **required** | rebuild |
| `bi_o_edge_support` | **required** | construction |
| `initial_reference_signal` | **required** | construction |
| `initial_optical_gain` | **required** | construction |
| `normalization_policy` | **required** | rebuild |
| `incidence_flux` | **required** | construction |
| `initial_calibration_signature` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `image` | input | Float32 | — | no |
| `frame-calibration-signature` | input | UInt64 | — | no |
| `signal` | output | Float32 | image | no |
| `normalization-divisor` | output | Float32 | image | no |
| `pupil-origins` | parameter input | UInt32 | — | no |
| `bi-o-edge-support` | parameter input | Bool | — | no |
| `reference-signal` | parameter input | Float32 | — | no |
| `optical-gain` | parameter input | Float32 | — | no |
| `calibration-signature` | parameter input | UInt64 | — | no |

## biquad-cascade-f32

[`BiquadCascadeF32`](../crates/filtergraph-algorithms/src/algorithms/control/biquad_cascade.rs) · `BiquadCascadeF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `extent` | **required** | rebuild |
| `section_count` | **required** | rebuild |
| `per_mode` | **required** | rebuild |
| `initial_coefficients` | **required** | construction |
| `input_schema` | **required** | rebuild |
| `output_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `input` | input | Float32 | — | no |
| `output` | output | Float32 | input | no |
| `coefficients` | parameter input | Float32 | — | no |

## center-of-gravity-f32

[`CenterOfGravityF32`](../crates/filtergraph-algorithms/src/algorithms/wavefront_sensor/center_of_gravity.rs) · `CenterOfGravityF32Configuration` · Runtime properties — yes

| Field | Default | Update |
|---|---|---|
| `pixel_count` | **required** | rebuild |
| `initial_coordinates` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `pixels` | input | Float32 | — | no |
| `centroid-offset` | output | Float32 | pixels | no |
| `flux` | output | Float32 | pixels | no |
| `validity` | output | Bool | pixels | no |
| `coordinates` | parameter input | Float32 | — | no |

## chopped-detector-difference-f32

[`ChoppedDetectorDifferenceF32`](../crates/filtergraph-algorithms/src/algorithms/scc/chopped_image_difference/detector.rs) · `ChoppedDetectorDifferenceF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `input_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `image` | input | Float32 | — | no |
| `difference` | output | Float32 | — | no |
| `pair-status` | output | UInt8 | — | no |

## chopped-image-difference-f32

[`ChoppedImageDifferenceF32`](../crates/filtergraph-algorithms/src/algorithms/scc/chopped_image_difference.rs) · `ChoppedImageDifferenceF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `pixel_count` | **required** | rebuild |
| `trigger_high_is_fringed` | **required** | construction |
| `input_schema` | `"pipewireao/calibrated-pixels-f32/1"` | rebuild |
| `require_acquisition_identity` | `false` | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `image` | input | Float32 | — | no |
| `input-validity` | input | Bool | — | no |
| `difference` | output | Float32 | image | no |
| `output-validity` | output | Bool | image | no |
| `pair-status` | output | UInt8 | image | no |

## closed-loop-correction-f32

[`ClosedLoopCorrectionF32`](../crates/filtergraph-algorithms/src/algorithms/control/closed_loop_correction.rs) · `ClosedLoopCorrectionF32Configuration` · Runtime properties — yes

| Field | Default | Update |
|---|---|---|
| `state_length` | **required** | rebuild |
| `hidden_mode_count` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `residual-error` | input | Float32 | — | no |
| `constraint-feedback` | input | Float32 | — | no |
| `correction` | output | Float32 | residual-error | no |
| `controller-state` | output | Float32 | residual-error | no |
| `shape-to-hidden` | parameter input | Float32 | — | no |
| `hidden-to-shape` | parameter input | Float32 | — | no |

## closed-loop-integrator-f32

[`ClosedLoopIntegratorF32`](../crates/filtergraph-algorithms/src/algorithms/control/closed_loop_correction.rs) · `ClosedLoopIntegratorF32Configuration` · Runtime properties — yes

| Field | Default | Update |
|---|---|---|
| `state_length` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `residual-error` | input | Float32 | — | no |
| `constraint-feedback` | input | Float32 | — | no |
| `correction` | output | Float32 | residual-error | no |
| `controller-state` | output | Float32 | residual-error | no |

## compact-reconstructor-f32

[`CompactReconstructorF32`](../crates/filtergraph-algorithms/src/algorithms/linear_algebra/compact.rs) · `CompactReconstructorF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `channels` | **required** | rebuild |
| `side` | **required** | rebuild |
| `grid` | **required** | rebuild |
| `rank` | **required** | rebuild |
| `sparse` | **required** | rebuild |
| `modes` | **required** | rebuild |
| `outputs` | **required** | rebuild |
| `input_schema` | **required** | rebuild |
| `output_schema` | **required** | rebuild |
| `reconstructor_schema` | **required** | rebuild |
| `stencil_groups` | `0` | rebuild |
| `protected_modes` | `0` | rebuild |
| `initial_reconstructor` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `ordered-input` | input | Float32 | — | no |
| `output` | output | Float32 | ordered-input | no |
| `reconstructor` | parameter input | Float32 | — | no |

## controller-to-vdm-f32

[`ControllerToVdmF32`](../crates/filtergraph-algorithms/src/algorithms/deformable_mirror/controller_to_vdm.rs) · `ControllerToVdmF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `controller_command_count` | **required** | rebuild |
| `active_vdm_count` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `controller-command` | input | Float32 | — | no |
| `vdm-command` | output | Float32 | controller-command | no |
| `controller-to-vdm` | parameter input | Float32 | — | no |

## corrector-allocation-f32

[`CorrectorAllocationF32`](../crates/filtergraph-algorithms/src/algorithms/control/corrector_allocation.rs) · `CorrectorAllocationF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `controller_command_count` | **required** | rebuild |
| `stage_command_counts` | **required** | rebuild |
| `update_periods` | **required** | construction |
| `command_projection` | **required** | construction |
| `realization_projection` | **required** | construction |
| `section_count` | **required** | construction |
| `initial_coefficients` | **required** | construction |
| `command_limits` | **required** | construction |
| `slew_limits` | **required** | construction |
| `command_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `controller-command` | input | Float32 | — | no |
| `commands` | output | Float32 | controller-command | no |
| `controller-constraint-feedback` | output | Float32 | controller-command | no |

## curvature-paired-channel-f32

[`CurvaturePairedChannelF32`](../crates/filtergraph-algorithms/src/algorithms/wavefront_sensor/curvature.rs) · `CurvaturePairedChannelF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `input_branch_rows` | **required** | rebuild |
| `input_channels` | **required** | rebuild |
| `signal_size` | **required** | rebuild |
| `positive_branch_row` | **required** | rebuild |
| `negative_branch_row` | **required** | rebuild |
| `channel_offsets` | **required** | rebuild |
| `curvature_support` | **required** | construction |
| `initial_reference_signal` | **required** | construction |
| `initial_branch_scales` | **required** | construction |
| `initial_calibration_signature` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `channels` | input | Float32 | — | no |
| `frame-calibration-signature` | input | UInt64 | — | no |
| `signal` | output | Float32 | channels | no |
| `curvature-support` | parameter input | Bool | — | no |
| `reference-signal` | parameter input | Float32 | — | no |
| `branch-scales` | parameter input | Float32 | — | no |
| `calibration-signature` | parameter input | UInt64 | — | no |

## curvature-paired-image-f32

[`CurvaturePairedImageF32`](../crates/filtergraph-algorithms/src/algorithms/wavefront_sensor/curvature.rs) · `CurvaturePairedImageF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `signal_size` | **required** | rebuild |
| `branch_size` | **required** | rebuild |
| `positive_branch_origin` | **required** | rebuild |
| `negative_branch_origin` | **required** | rebuild |
| `curvature_support` | **required** | construction |
| `initial_reference_signal` | **required** | construction |
| `initial_branch_scales` | **required** | construction |
| `initial_calibration_signature` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `image` | input | Float32 | — | no |
| `frame-calibration-signature` | input | UInt64 | — | no |
| `signal` | output | Float32 | image | no |
| `curvature-support` | parameter input | Bool | — | no |
| `reference-signal` | parameter input | Float32 | — | no |
| `branch-scales` | parameter input | Float32 | — | no |
| `calibration-signature` | parameter input | UInt64 | — | no |

## dense-vector-reconstructor-f32

[`DenseVectorReconstructorF32`](../crates/filtergraph-algorithms/src/algorithms/linear_algebra/dense_vector_reconstruction.rs) · `DenseVectorReconstructorF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `input_count` | **required** | rebuild |
| `output_count` | **required** | rebuild |
| `initial_reconstructor` | **required** | construction |
| `input_schema` | **required** | rebuild |
| `output_schema` | **required** | rebuild |
| `reconstructor_schema` | **required** | rebuild |
| `coefficient_storage` | `"fp32"` | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `ordered-input` | input | Float32 | — | no |
| `output` | output | Float32 | ordered-input | no |
| `reconstructor` | parameter input | Float32 | — | no |

## detector-frame-assembler-f32

[`DetectorFrameAssemblerF32`](../crates/filtergraph-algorithms/src/composites/detector_readout.rs) · `DetectorFrameAssemblerF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `detector_size` | **required** | rebuild |
| `region_lines` | **required** | rebuild |
| `block_lines` | **required** | rebuild |
| `region_samples` | **required** | rebuild |
| `detector_origins` | **required** | rebuild |
| `detector_line_steps` | **required** | rebuild |
| `detector_sample_steps` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `readout-block` | input | Float32 | — | no |
| `detector-frame` | output | Float32 | readout-block | yes |

## differential-piston-f32

[`DifferentialPistonF32`](../crates/filtergraph-algorithms/src/algorithms/linear_algebra/piston_correction.rs) · `DifferentialPistonF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `actuators` | **required** | rebuild |
| `measurements` | **required** | rebuild |
| `modes` | **required** | rebuild |
| `increment_schema` | **required** | rebuild |
| `measurement_schema` | **required** | rebuild |
| `calibration_schema` | **required** | rebuild |
| `initial_calibration` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `increment` | input | Float32 | — | no |
| `measurements` | input | Float32 | — | no |
| `output` | output | Float32 | increment | no |
| `calibration` | parameter input | Float32 | — | no |

## docrime-binary-excitation-f32

[`DocrimeBinaryExcitationF32`](../crates/filtergraph-algorithms/src/algorithms/docrime/excitation.rs) · `DocrimeBinaryExcitationF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `amplitudes` | **required** | rebuild |
| `seed` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `excitation` | output | Float32 | — | no |
| `amplitudes` | parameter input | Float32 | — | no |

## docrime-closed-loop-interaction-matrix-f32

[`DocrimeClosedLoopInteractionMatrixF32`](../crates/filtergraph-algorithms/src/algorithms/docrime/interaction_matrix.rs) · `DocrimeClosedLoopInteractionMatrixF32Configuration` · Runtime properties — yes

| Field | Default | Update |
|---|---|---|
| `measurement_count` | **required** | rebuild |
| `corrector_coordinate_count` | **required** | rebuild |
| `minimum_corrector_variance` | **required** | construction |
| `cross_covariance_schema` | **required** | rebuild |
| `corrector_covariance_schema` | **required** | rebuild |
| `interaction_matrix_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `measurement-corrector-cross-covariance-sum` | input | Float32 | — | no |
| `corrector-covariance-sum` | input | Float32 | — | no |
| `sample-count` | input | UInt64 | — | no |
| `interaction-matrix` | output | Float32 | measurement-corrector-cross-covariance-sum | no |
| `status` | output | UInt8 | measurement-corrector-cross-covariance-sum | no |
| `status-coordinates` | output | UInt64 | measurement-corrector-cross-covariance-sum | no |
| `diagnostic-sample-count` | output | UInt64 | measurement-corrector-cross-covariance-sum | no |
| `corrector-variance-range` | output | Float32 | measurement-corrector-cross-covariance-sum | no |
| `maximum-absolute-corrector-correlation` | output | Float32 | measurement-corrector-cross-covariance-sum | no |
| `minimum-factorization-pivot-ratio` | output | Float32 | measurement-corrector-cross-covariance-sum | no |

## docrime-covariance-f32

[`DocrimeCovarianceF32`](../crates/filtergraph-algorithms/src/algorithms/docrime/covariance.rs) · `DocrimeCovarianceF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `measurement_count` | **required** | rebuild |
| `corrector_coordinate_count` | **required** | rebuild |
| `sample_limit` | **required** | construction |
| `measurements_schema` | **required** | rebuild |
| `corrector_sample_schema` | **required** | rebuild |
| `cross_covariance_schema` | **required** | rebuild |
| `corrector_covariance_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `measurements` | input | Float32 | — | no |
| `corrector-sample` | input | Float32 | — | no |
| `measurement-corrector-cross-covariance-sum` | output | Float32 | measurements | no |
| `corrector-covariance-sum` | output | Float32 | measurements | no |
| `sample-count` | output | UInt64 | measurements | no |
| `complete` | output | Bool | measurements | no |

## docrime-excitation-f32

[`DocrimeExcitationF32`](../crates/filtergraph-algorithms/src/algorithms/docrime/excitation.rs) · `DocrimeExcitationF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `amplitudes` | **required** | rebuild |
| `seed` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `excitation` | output | Float32 | — | no |
| `amplitudes` | parameter input | Float32 | — | no |

## docrime-open-loop-interaction-matrix-f32

[`DocrimeOpenLoopInteractionMatrixF32`](../crates/filtergraph-algorithms/src/algorithms/docrime/interaction_matrix.rs) · `DocrimeOpenLoopInteractionMatrixF32Configuration` · Runtime properties — yes

| Field | Default | Update |
|---|---|---|
| `measurement_count` | **required** | rebuild |
| `corrector_coordinate_count` | **required** | rebuild |
| `minimum_corrector_variance` | **required** | construction |
| `cross_covariance_schema` | **required** | rebuild |
| `corrector_covariance_schema` | **required** | rebuild |
| `interaction_matrix_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `measurement-corrector-cross-covariance-sum` | input | Float32 | — | no |
| `corrector-covariance-sum` | input | Float32 | — | no |
| `sample-count` | input | UInt64 | — | no |
| `interaction-matrix` | output | Float32 | measurement-corrector-cross-covariance-sum | no |
| `status` | output | UInt8 | measurement-corrector-cross-covariance-sum | no |
| `status-coordinates` | output | UInt64 | measurement-corrector-cross-covariance-sum | no |
| `diagnostic-sample-count` | output | UInt64 | measurement-corrector-cross-covariance-sum | no |
| `corrector-variance-range` | output | Float32 | measurement-corrector-cross-covariance-sum | no |
| `maximum-absolute-corrector-correlation` | output | Float32 | measurement-corrector-cross-covariance-sum | no |
| `minimum-factorization-pivot-ratio` | output | Float32 | measurement-corrector-cross-covariance-sum | no |

## exposure-mean-f32

[`ExposureMeanF32`](../crates/filtergraph-algorithms/src/algorithms/exposure_mean.rs) · `ExposureMeanF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `extent` | **required** | rebuild |
| `fast_period_ns` | **required** | rebuild |
| `slow_period_ns` | **required** | rebuild |
| `exposure_ns` | **required** | construction |
| `exposure_offset_ns` | `0` | construction |
| `schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `input` | input | Float32 | — | no |
| `mean` | output | Float32 | — | yes |

## fixed-zero-vdm-to-pdm-f32

[`FixedZeroVdmToPdmF32`](../crates/filtergraph-algorithms/src/algorithms/deformable_mirror/fixed_zero.rs) · `FixedZeroVdmToPdmF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `physical_count` | **required** | rebuild |
| `fixed_sites` | **required** | rebuild |
| `input_schema` | **required** | rebuild |
| `output_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `active` | input | Float32 | — | no |
| `demanded` | output | Float32 | active | no |

## focal-plane-registration-f64

[`FocalPlaneRegistrationF64`](../crates/filtergraph-algorithms/src/algorithms/image/focal_plane_registration.rs) · `FocalPlaneRegistrationF64Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `reference_xy_lod` | **required** | rebuild |
| `max_residual_px` | **required** | rebuild |
| `spot_fraction` | **required** | rebuild |
| `lambda_over_d_mas` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `apertures` | input | Float64 | — | no |
| `registration` | output | Float64 | apertures | no |

## frame-delay-f32

[`FrameDelayF32`](../crates/filtergraph-algorithms/src/algorithms/control/frame_delay.rs) · `FrameDelayF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `extent` | **required** | rebuild |
| `delay_frames` | **required** | rebuild |
| `initial_value` | **required** | construction |
| `input_schema` | **required** | rebuild |
| `output_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `input` | input | Float32 | — | no |
| `output` | output | Float32 | input | no |

## hadamard-interaction-matrix-f32

[`HadamardInteractionMatrixF32`](../crates/filtergraph-algorithms/src/algorithms/calibration/structured_interaction_matrix.rs) · `HadamardInteractionMatrixF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `measurement_count` | **required** | rebuild |
| `amplitudes` | **required** | rebuild |
| `response_schema` | **required** | rebuild |
| `interaction_matrix_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `responses` | input | Float32 | — | no |
| `interaction-matrix` | output | Float32 | responses | no |
| `amplitudes` | parameter input | Float32 | — | no |

## hadamard-push-pull-f32

[`HadamardPushPullF32`](../crates/filtergraph-algorithms/src/algorithms/calibration/calibration_probe.rs) · `HadamardPushPullF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `amplitudes` | **required** | rebuild |
| `excitation_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `excitation` | output | Float32 | — | no |
| `pattern-index` | output | UInt64 | — | no |
| `polarity` | output | UInt8 | — | no |
| `completes-cycle` | output | Bool | — | no |
| `amplitudes` | parameter input | Float32 | — | no |

## incremental-dense-reconstructor-f32

[`IncrementalDenseReconstructorF32`](../crates/filtergraph-algorithms/src/algorithms/linear_algebra/incremental_dense_reconstruction.rs) · `IncrementalDenseReconstructorF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `measurement_count` | **required** | rebuild |
| `measurement_block_capacity` | **required** | rebuild |
| `blocks_per_sample` | **required** | rebuild |
| `reconstructed_count` | **required** | rebuild |
| `initial_reconstructor` | **required** | construction |
| `measurements_schema` | **required** | rebuild |
| `column_indices_schema` | **required** | rebuild |
| `measurement_count_schema` | **required** | rebuild |
| `reconstructed_schema` | **required** | rebuild |
| `reconstructor_schema` | **required** | rebuild |
| `coefficient_storage` | `"fp32"` | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `measurements` | input | Float32 | — | no |
| `columns` | input | UInt32 | — | no |
| `count` | input | UInt32 | — | no |
| `reconstructed` | output | Float32 | measurements | yes |
| `reconstructor` | parameter input | Float32 | — | no |

## inter-actuator-stroke-limit-f32

[`InterActuatorStrokeLimitF32`](../crates/filtergraph-algorithms/src/algorithms/deformable_mirror/inter_actuator_stroke_limit.rs) · `InterActuatorStrokeLimitF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `actuator_count` | **required** | rebuild |
| `edges` | **required** | rebuild |
| `max_differences` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `requested` | input | Float32 | — | no |
| `stroke-limited` | output | Float32 | requested | no |
| `max-differences` | parameter input | Float32 | — | no |

## interaction-matrix-stability-f32

[`InteractionMatrixStabilityF32`](../crates/filtergraph-algorithms/src/algorithms/calibration/interaction_matrix_stability.rs) · `InteractionMatrixStabilityF32Configuration` · Runtime properties — yes

| Field | Default | Update |
|---|---|---|
| `measurement_count` | **required** | rebuild |
| `corrector_coordinate_count` | **required** | rebuild |
| `minimum_column_norm` | **required** | construction |
| `interaction_matrix_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `first-window` | input | Float32 | — | no |
| `second-window` | input | Float32 | — | no |
| `status` | output | UInt8 | second-window | no |
| `status-coordinate` | output | UInt64 | second-window | no |
| `minimum-column-norms` | output | Float32 | second-window | no |
| `maximum-relative-column-difference` | output | Float32 | second-window | no |
| `maximum-relative-column-difference-coordinate` | output | UInt64 | second-window | no |
| `relative-frobenius-difference` | output | Float32 | second-window | no |

## leaky-integrator-f32

[`LeakyIntegratorF32`](../crates/filtergraph-algorithms/src/algorithms/control/leaky_integrator.rs) · `LeakyIntegratorF32Configuration` · Runtime properties — yes

| Field | Default | Update |
|---|---|---|
| `extent` | **required** | rebuild |
| `initial_state` | **required** | construction |
| `input_schema` | **required** | rebuild |
| `output_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `input` | input | Float32 | — | no |
| `output` | output | Float32 | input | no |

## local-filter-bank-f32

[`LocalFilterBankF32`](../crates/filtergraph-algorithms/src/algorithms/linear_algebra/local_filter_bank.rs) · `LocalFilterBankF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `input_count` | **required** | rebuild |
| `widths` | **required** | rebuild |
| `ranks` | **required** | rebuild |
| `indices` | **required** | rebuild |
| `input_schema` | **required** | rebuild |
| `output_schema` | **required** | rebuild |
| `coefficient_schema` | **required** | rebuild |
| `initial_coefficients` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `ordered-input` | input | Float32 | — | no |
| `output` | output | Float32 | ordered-input | no |
| `coefficients` | parameter input | Float32 | — | no |

## matched-calibration-differencing-f32

[`MatchedCalibrationDifferencingF32`](../crates/filtergraph-algorithms/src/algorithms/calibration/matched_calibration_differencing.rs) · `MatchedCalibrationDifferencingF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `measurement_count` | **required** | rebuild |
| `corrector_coordinate_count` | **required** | rebuild |
| `measurements_schema` | **required** | rebuild |
| `corrector_sample_schema` | **required** | rebuild |
| `filtered_measurements_schema` | **required** | rebuild |
| `filtered_corrector_sample_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `measurements` | input | Float32 | — | no |
| `corrector-sample` | input | Float32 | — | no |
| `filtered-measurements` | output | Float32 | measurements | no |
| `filtered-corrector-sample` | output | Float32 | measurements | no |
| `filtered` | output | Bool | measurements | no |

## ml-llowfs-f32

[`MlLlowfsF32`](../crates/filtergraph-algorithms/src/algorithms/wavefront_sensor/ml_llowfs.rs) · `MlLlowfsF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `model` | **required** | rebuild |
| `modes_schema` | **required** | rebuild |
| `parameters_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `region-pixels` | input | Float32 | — | no |
| `modes` | output | Float32 | region-pixels | no |
| `model-parameters` | parameter input | Float32 | — | no |

## modal-lqg-f32

[`ModalLqgF32`](../crates/filtergraph-algorithms/src/algorithms/control/modal_lqg.rs) · `ModalLqgF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `mode_count` | **required** | rebuild |
| `initial_coefficients` | `null` | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `residual` | input | Float32 | — | no |
| `applied-command` | input | Float32 | — | no |
| `measurement-valid` | input | Bool | — | no |
| `command` | output | Float32 | residual | no |
| `coefficients` | parameter input | Float32 | — | no |

## modal-push-pull-f32

[`ModalPushPullF32`](../crates/filtergraph-algorithms/src/algorithms/calibration/calibration_probe.rs) · `ModalPushPullF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `mode_count` | **required** | rebuild |
| `corrector_coordinate_count` | **required** | rebuild |
| `initial_positive_commands` | **required** | construction |
| `excitation_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `excitation` | output | Float32 | — | no |
| `pattern-index` | output | UInt64 | — | no |
| `polarity` | output | UInt8 | — | no |
| `completes-cycle` | output | Bool | — | no |
| `positive-commands` | parameter input | Float32 | — | no |

## ndarray-copy-f32

[`NdarrayCopyF32`](../crates/filtergraph-algorithms/src/algorithms/ndarray_copy.rs) · `NdarrayCopyF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `extent` | **required** | rebuild |
| `schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `input` | input | Float32 | — | no |
| `output` | output | Float32 | input | no |

## neighbour-regularization-f32

[`NeighbourRegularizationF32`](../crates/filtergraph-algorithms/src/algorithms/linear_algebra/piston_correction.rs) · `NeighbourRegularizationF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `widths` | **required** | rebuild |
| `indices` | **required** | rebuild |
| `increment_schema` | **required** | rebuild |
| `adopted_schema` | **required** | rebuild |
| `calibration_schema` | **required** | rebuild |
| `initial_calibration` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `increment` | input | Float32 | — | no |
| `adopted` | input | Float32 | — | no |
| `output` | output | Float32 | increment | no |
| `calibration` | parameter input | Float32 | — | no |

## optical-gain-correction-f32

[`OpticalGainCorrectionF32`](../crates/filtergraph-algorithms/src/algorithms/optical_gain/correction.rs) · `OpticalGainCorrectionF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `optical_gains` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `reconstructed` | input | Float32 | — | no |
| `corrected` | output | Float32 | reconstructed | no |
| `optical-gains` | parameter input | Float32 | — | no |

## optical-gain-dither-f32

[`OpticalGainDitherF32`](../crates/filtergraph-algorithms/src/algorithms/optical_gain/dither.rs) · `OpticalGainDitherF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `modes` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `commanded-modes` | output | Float32 | — | no |
| `window-frame` | output | UInt64 | — | no |
| `phase-indices` | output | UInt64 | — | no |
| `completes-window` | output | Bool | — | no |

## optical-gain-estimator-f32

[`OpticalGainEstimatorF32`](../crates/filtergraph-algorithms/src/algorithms/optical_gain/estimator.rs) · `OpticalGainEstimatorF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `modes` | **required** | rebuild |
| `initial_calibration_responses` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `realized-command-modes` | input | Float32 | — | no |
| `reconstructed-response-modes` | input | Float32 | — | no |
| `window-frame` | input | UInt64 | — | no |
| `phase-indices` | input | UInt64 | — | no |
| `completes-window` | input | Bool | — | no |
| `command-amplitudes` | output | Float32 | reconstructed-response-modes | no |
| `response-amplitudes` | output | Float32 | reconstructed-response-modes | no |
| `optical-gains` | output | Float32 | reconstructed-response-modes | no |
| `phase-lags` | output | Float32 | reconstructed-response-modes | no |
| `valid` | output | Bool | reconstructed-response-modes | no |
| `estimate-complete` | output | Bool | reconstructed-response-modes | no |
| `calibration-responses` | parameter input | Float32 | — | no |

## optical-gain-update-f32

[`OpticalGainUpdateF32`](../crates/filtergraph-algorithms/src/algorithms/optical_gain/update.rs) · `OpticalGainUpdateF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `criteria` | **required** | rebuild |
| `assignments` | **required** | rebuild |
| `initial_optical_gains` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `command-amplitudes` | input | Float32 | — | no |
| `response-amplitudes` | input | Float32 | — | no |
| `optical-gain-estimates` | input | Float32 | — | no |
| `phase-lags` | input | Float32 | — | no |
| `valid` | input | Bool | — | no |
| `estimate-complete` | input | Bool | — | no |
| `optical-gains` | output | Float32 | estimate-complete | no |
| `accepted-dither-modes` | output | Bool | estimate-complete | no |
| `updated-reconstructed-modes` | output | Bool | estimate-complete | no |

## pdm-command-f32

[`PdmCommandF32`](../crates/filtergraph-algorithms/src/algorithms/deformable_mirror/pdm_command.rs) · `PdmCommandF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `actuator_count` | **required** | rebuild |
| `command_limits` | **required** | construction |
| `slew_limit` | **required** | construction |
| `initial_current` | **required** | construction |
| `demanded_schema` | `"pipewireao/dm-command-opd-um-f32/1"` | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `requested` | input | Float32 | — | no |
| `demanded` | output | Float32 | requested | no |
| `constraint-feedback` | output | Float32 | requested | no |

## pdm-command-power-limit-f32

[`PdmCommandPowerLimitF32`](../crates/filtergraph-algorithms/src/algorithms/deformable_mirror/pdm_command_power_limit.rs) · `PdmCommandPowerLimitF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `actuator_count` | **required** | rebuild |
| `max_command_power` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `requested` | input | Float32 | — | no |
| `power-limited` | output | Float32 | requested | no |

## pdm-engineering-offset-f32

[`PdmEngineeringOffsetF32`](../crates/filtergraph-algorithms/src/algorithms/deformable_mirror/pdm_engineering_offset.rs) · `PdmEngineeringOffsetF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `actuator_count` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `requested` | input | Float32 | — | no |
| `requested-with-offset` | output | Float32 | requested | no |
| `current-offset` | output | Float32 | requested | no |
| `engineering-offset` | parameter input | Float32 | — | no |

## pdm-feedback-to-vdm-f32

[`PdmFeedbackToVdmF32`](../crates/filtergraph-algorithms/src/algorithms/deformable_mirror/pdm_feedback_to_vdm.rs) · `PdmFeedbackToVdmF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `active_vdm_count` | **required** | rebuild |
| `full_vdm_count` | **required** | rebuild |
| `physical_actuator_count` | **required** | rebuild |
| `sparse_feedback` | `false` | rebuild |
| `feedback_schema` | `null` | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `pdm-constraint-feedback` | input | Float32 | — | no |
| `vdm-constraint-feedback` | output | Float32 | pdm-constraint-feedback | no |
| `full-to-active` | parameter input | Float32 | — | no |
| `pdm-to-vdm` | parameter input | Float32 | — | no |

## pdm-stroke-optimization-f32

[`PdmStrokeOptimizationF32`](../crates/filtergraph-algorithms/src/algorithms/deformable_mirror/pdm_stroke_optimization.rs) · `PdmStrokeOptimizationF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `actuator_count` | **required** | rebuild |
| `null_mode_count` | **required** | rebuild |
| `preferred_command` | **required** | construction |
| `command_to_null_modes` | **required** | construction |
| `null_modes_to_command` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `requested` | input | Float32 | — | no |
| `optimized` | output | Float32 | requested | no |
| `preferred-command` | parameter input | Float32 | — | no |
| `command-to-null-modes` | parameter input | Float32 | — | no |
| `null-modes-to-command` | parameter input | Float32 | — | no |

## pdm-system-flat-f32

[`PdmSystemFlatF32`](../crates/filtergraph-algorithms/src/algorithms/deformable_mirror/pdm_system_flat.rs) · `PdmSystemFlatF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `actuator_count` | **required** | construction |
| `requested_schema` | `null` | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `requested` | input | Float32 | — | no |
| `requested-with-system-flat` | output | Float32 | requested | no |
| `system-flat` | parameter input | Float32 | — | no |

## physical-offset-reference-f32

[`PhysicalOffsetReferenceF32`](../crates/filtergraph-algorithms/src/algorithms/physical_offset_reference.rs) · `PhysicalOffsetReferenceF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `residual_count` | **required** | rebuild |
| `physical_count` | **required** | rebuild |
| `mode_count` | **required** | rebuild |
| `reference_sign` | **required** | construction |
| `residual_schema` | **required** | rebuild |
| `physical_schema` | **required** | rebuild |
| `physical_to_modes_schema` | **required** | rebuild |
| `modes_to_reference_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `reconstructed-residual` | input | Float32 | — | no |
| `compensated-residual` | output | Float32 | reconstructed-residual | no |
| `physical-offset` | output | Float32 | reconstructed-residual | no |
| `offset` | parameter input | Float32 | — | no |
| `physical-to-modes` | parameter input | Float32 | — | no |
| `modes-to-reference` | parameter input | Float32 | — | no |

## pixel-calibration-f32

[`PixelCalibrationF32`](../crates/filtergraph-algorithms/src/algorithms/image/pixel_calibration_f32.rs) · `PixelCalibrationF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `input_schema` | **required** | rebuild |
| `initial_flat` | **required** | construction |
| `initial_background` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `raw` | input | Float32 | — | no |
| `calibrated` | output | Float32 | raw | no |
| `flat` | parameter input | Float32 | — | no |
| `background` | parameter input | Float32 | — | no |

## pixel-calibration-readout-u16-f32

[`PixelCalibrationReadoutU16F32`](../crates/filtergraph-algorithms/src/algorithms/image/pixel_calibration_readout.rs) · `PixelCalibrationReadoutU16F32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `detector_size` | **required** | rebuild |
| `region_lines` | **required** | rebuild |
| `block_lines` | **required** | rebuild |
| `region_samples` | **required** | rebuild |
| `detector_origins` | **required** | rebuild |
| `detector_line_steps` | **required** | rebuild |
| `detector_sample_steps` | **required** | rebuild |
| `initial_flat` | **required** | construction |
| `initial_background` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `raw` | input | UInt16 | — | no |
| `calibrated` | output | Float32 | raw | no |
| `flat` | parameter input | Float32 | — | no |
| `background` | parameter input | Float32 | — | no |

## pixel-calibration-row-u16-f32

[`PixelCalibrationRowU16F32`](../crates/filtergraph-algorithms/src/algorithms/image/pixel_calibration.rs) · `PixelCalibrationRowU16F32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `row_block_rows` | **required** | rebuild |
| `initial_flat` | **required** | construction |
| `initial_background` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `raw` | input | UInt16 | — | no |
| `calibrated` | output | Float32 | raw | no |
| `flat` | parameter input | Float32 | — | no |
| `background` | parameter input | Float32 | — | no |

## pixel-calibration-u16-f32

[`PixelCalibrationU16F32`](../crates/filtergraph-algorithms/src/algorithms/image/pixel_calibration.rs) · `PixelCalibrationU16F32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `initial_flat` | **required** | construction |
| `initial_background` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `raw` | input | UInt16 | — | no |
| `calibrated` | output | Float32 | raw | no |
| `flat` | parameter input | Float32 | — | no |
| `background` | parameter input | Float32 | — | no |

## pixel-selection-f32

[`PixelSelectionF32`](../crates/filtergraph-algorithms/src/algorithms/image/pixel_selection.rs) · `PixelSelectionF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `mask` | **required** | rebuild |
| `input_schema` | **required** | rebuild |
| `output_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `image` | input | Float32 | — | no |
| `selected-pixels` | output | Float32 | image | no |
| `mask` | parameter input | Bool | — | no |

## pixel-validity-f32

[`PixelValidityF32`](../crates/filtergraph-algorithms/src/algorithms/image/pixel_validity.rs) · `PixelValidityF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `extent` | **required** | rebuild |
| `input_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `input` | input | Float32 | — | no |
| `validity` | output | Bool | input | no |

## pseudo-open-loop-reconstruction-f32

[`PseudoOpenLoopReconstructionF32`](../crates/filtergraph-algorithms/src/algorithms/control/pseudo_open_loop_reconstruction.rs) · `PseudoOpenLoopReconstructionF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `measurement_count` | **required** | rebuild |
| `corrector_shape_count` | **required** | rebuild |
| `residual_error_count` | **required** | rebuild |
| `initial_interaction_matrix` | **required** | construction |
| `initial_reconstructor` | **required** | construction |
| `initial_corrector_to_error` | **required** | construction |
| `residual_measurements_schema` | **required** | rebuild |
| `corrector_shape_schema` | **required** | rebuild |
| `pseudo_open_loop_measurements_schema` | **required** | rebuild |
| `residual_error_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `residual-measurements` | input | Float32 | — | no |
| `corrector-shape` | input | Float32 | — | no |
| `pseudo-open-loop-measurements` | output | Float32 | residual-measurements | no |
| `residual-error` | output | Float32 | residual-measurements | no |
| `interaction-matrix` | parameter input | Float32 | — | no |
| `reconstructor` | parameter input | Float32 | — | no |
| `corrector-to-error` | parameter input | Float32 | — | no |

## pwfs-readout-reconstructor-f32

[`PyramidReadoutReconstructorF32`](../crates/filtergraph-algorithms/src/composites/pyramid_readout_reconstruction.rs) · `PyramidReadoutReconstructorF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `detector_size` | **required** | rebuild |
| `region_lines` | **required** | rebuild |
| `block_lines` | **required** | rebuild |
| `region_samples` | **required** | rebuild |
| `detector_origins` | **required** | rebuild |
| `detector_line_steps` | **required** | rebuild |
| `detector_sample_steps` | **required** | rebuild |
| `pupil_size` | **required** | rebuild |
| `pupil_origins` | **required** | rebuild |
| `pupil_mask` | **required** | construction |
| `reconstructed_count` | **required** | rebuild |
| `initial_reconstructor` | **required** | construction |
| `reconstructed_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `readout-block` | input | Float32 | — | no |
| `reconstruction-pixels` | output | Float32 | readout-block | yes |
| `mean-pupil-intensity` | output | Float32 | readout-block | yes |
| `reconstructed` | output | Float32 | readout-block | yes |

## pwfs-row-reconstructor-f32

[`PyramidRowReconstructorF32`](../crates/filtergraph-algorithms/src/composites/pyramid_row_reconstruction.rs) · `PyramidRowReconstructorF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `row_block_rows` | **required** | rebuild |
| `pupil_size` | **required** | rebuild |
| `pupil_origins` | **required** | rebuild |
| `pupil_mask` | **required** | construction |
| `reconstructed_count` | **required** | rebuild |
| `initial_reconstructor` | **required** | construction |
| `reconstructed_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `row-block` | input | Float32 | — | no |
| `reconstruction-pixels` | output | Float32 | row-block | yes |
| `mean-pupil-intensity` | output | Float32 | row-block | yes |
| `reconstructed` | output | Float32 | row-block | yes |
| `pupil-origins` | parameter input | UInt32 | — | no |
| `pupil-mask` | parameter input | Bool | — | no |
| `reconstructor` | parameter input | Float32 | — | no |

## pyramid-image-f32

[`PyramidImageF32`](../crates/filtergraph-algorithms/src/algorithms/wavefront_sensor/pyramid_image.rs) · `PyramidImageF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `pupil_size` | **required** | rebuild |
| `pupil_origins` | **required** | rebuild |
| `i4q_support` | **required** | construction |
| `initial_reference_signal` | **required** | construction |
| `initial_optical_gain` | **required** | construction |
| `normalization_policy` | **required** | rebuild |
| `incidence_flux` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `image` | input | Float32 | — | no |
| `signal` | output | Float32 | image | no |
| `normalization-divisor` | output | Float32 | image | no |
| `pupil-origins` | parameter input | UInt32 | — | no |
| `i4q-support` | parameter input | Bool | — | no |
| `reference-signal` | parameter input | Float32 | — | no |
| `optical-gain` | parameter input | Float32 | — | no |

## pyramid-measurement-block-f32

[`PyramidMeasurementBlockF32`](../crates/filtergraph-algorithms/src/composites/pyramid_measurement_block.rs) · `PyramidMeasurementBlockF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `row_block_rows` | **required** | rebuild |
| `pupil_size` | **required** | rebuild |
| `pupil_origins` | **required** | rebuild |
| `pupil_mask` | **required** | construction |
| `measurements_schema` | **required** | rebuild |
| `column_indices_schema` | **required** | rebuild |
| `measurement_count_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `row-block` | input | Float32 | — | no |
| `measurements` | output | Float32 | row-block | yes |
| `columns` | output | UInt32 | row-block | yes |
| `count` | output | UInt32 | row-block | yes |
| `pupil-origins` | parameter input | UInt32 | — | no |
| `pupil-mask` | parameter input | Bool | — | no |

## pyramid-pixel-row-f32

[`PyramidPixelRowF32`](../crates/filtergraph-algorithms/src/composites/pyramid_pixel_row.rs) · `PyramidPixelRowF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `row_block_rows` | **required** | rebuild |
| `pupil_size` | **required** | rebuild |
| `pupil_origins` | **required** | rebuild |
| `pupil_mask` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `row-block` | input | Float32 | — | no |
| `reconstruction-pixels` | output | Float32 | row-block | yes |
| `mean-pupil-intensity` | output | Float32 | row-block | yes |
| `pupil-origins` | parameter input | UInt32 | — | no |
| `pupil-mask` | parameter input | Bool | — | no |

## pyramid-pupil-flux-u16-f64

[`PyramidPupilFluxU16F64`](../crates/filtergraph-algorithms/src/algorithms/wavefront_sensor/pyramid_pupil_flux.rs) · `PyramidPupilFluxU16F64Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `pupil_size` | **required** | rebuild |
| `pupil_origins` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `raw` | input | UInt16 | — | no |
| `pupil-flux` | output | Float64 | raw | no |

## pyramid-pupil-image-f32

[`PyramidPupilImageF32`](../crates/filtergraph-algorithms/src/composites/pyramid_pixel_image.rs) · `PyramidPupilImageF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `pupil_size` | **required** | rebuild |
| `pupil_origins` | **required** | rebuild |
| `pupil_mask` | **required** | construction |
| `ordered_sum` | `false` | construction |
| `parallel_sum` | `false` | construction |
| `minimum_mean_pupil_intensity` | `null` | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `image` | input | Float32 | — | no |
| `reconstruction-pixels` | output | Float32 | image | no |
| `mean-pupil-intensity` | output | Float32 | image | no |
| `pupil-origins` | parameter input | UInt32 | — | no |
| `pupil-mask` | parameter input | Bool | — | no |

## pyramid-readout-measurement-block-f32

[`PyramidReadoutMeasurementBlockF32`](../crates/filtergraph-algorithms/src/composites/pyramid_readout_measurement_block.rs) · `PyramidReadoutMeasurementBlockF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `detector_size` | **required** | rebuild |
| `region_lines` | **required** | rebuild |
| `block_lines` | **required** | rebuild |
| `region_samples` | **required** | rebuild |
| `detector_origins` | **required** | rebuild |
| `detector_line_steps` | **required** | rebuild |
| `detector_sample_steps` | **required** | rebuild |
| `pupil_size` | **required** | rebuild |
| `pupil_origins` | **required** | rebuild |
| `pupil_mask` | **required** | construction |
| `measurements_schema` | **required** | rebuild |
| `column_indices_schema` | **required** | rebuild |
| `measurement_count_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `readout-block` | input | Float32 | — | no |
| `measurements` | output | Float32 | readout-block | yes |
| `columns` | output | UInt32 | readout-block | yes |
| `count` | output | UInt32 | readout-block | yes |

## pyramid-whitening-u16-f32

[`PyramidWhiteningU16F32`](../crates/filtergraph-algorithms/src/algorithms/wavefront_sensor/whitening.rs) · `PyramidWhiteningU16F32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `pupil_size` | **required** | rebuild |
| `pupil_origins` | **required** | rebuild |
| `output_schema` | **required** | rebuild |
| `calibration_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `raw` | input | UInt16 | — | no |
| `differences` | output | Float32 | raw | no |
| `whitening` | parameter input | Float32 | — | no |

## region-extraction-f32

[`RegionExtractionF32`](../crates/filtergraph-algorithms/src/algorithms/image/region_extraction.rs) · `RegionExtractionF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `region_size` | **required** | rebuild |
| `origins` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `calibrated` | input | Float32 | — | no |
| `regions` | output | Float32 | calibrated | no |
| `origins` | parameter input | UInt32 | — | no |

## satellite-grid-f64

[`SatelliteGridF64`](../crates/filtergraph-algorithms/src/algorithms/scc/satellite_spots.rs) · `SatelliteGridF64Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `radii_lod` | **required** | rebuild |
| `spot_fractions` | **required** | rebuild |
| `max_residual_px` | **required** | rebuild |
| `lambda_over_d_mas` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `orders` | input | Float64 | — | no |
| `grid` | output | Float64 | orders | no |

## satellite-orders-f32

[`SatelliteOrdersF32`](../crates/filtergraph-algorithms/src/algorithms/scc/satellite_spots.rs) · `SatelliteOrdersF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `input_schema` | **required** | rebuild |
| `predictions_xy` | **required** | rebuild |
| `carrier_xy` | **required** | rebuild |
| `search_px` | **required** | rebuild |
| `aperture_px` | **required** | rebuild |
| `background_px` | **required** | rebuild |
| `min_snr` | **required** | rebuild |
| `min_minor_px` | **required** | rebuild |
| `saturation` | **required** | rebuild |
| `max_interval_ns` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `image` | input | Float32 | — | no |
| `orders` | output | Float64 | image | no |
| `event` | output | UInt8 | image | no |

## satellite-orders-u16

[`SatelliteOrdersU16`](../crates/filtergraph-algorithms/src/algorithms/scc/satellite_spots.rs) · `SatelliteOrdersU16Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `input_schema` | **required** | rebuild |
| `predictions_xy` | **required** | rebuild |
| `carrier_xy` | **required** | rebuild |
| `search_px` | **required** | rebuild |
| `aperture_px` | **required** | rebuild |
| `background_px` | **required** | rebuild |
| `min_snr` | **required** | rebuild |
| `min_minor_px` | **required** | rebuild |
| `saturation` | **required** | rebuild |
| `max_interval_ns` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `image` | input | UInt16 | — | no |
| `orders` | output | Float64 | image | no |
| `event` | output | UInt8 | image | no |

## satellite-reference-f64

[`SatelliteReferenceF64`](../crates/filtergraph-algorithms/src/algorithms/scc/satellite_spots.rs) · `SatelliteReferenceF64Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `families` | **required** | rebuild |
| `cosine` | **required** | rebuild |
| `sine` | **required** | rebuild |
| `intensity` | **required** | rebuild |
| `healthy_excursion` | **required** | rebuild |
| `healthy_residual` | **required** | rebuild |
| `probability` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `orders` | input | Float64 | — | no |
| `grid` | input | Float64 | — | no |
| `health` | output | Float64 | grid | no |

## scc-correction-f32

[`SccCorrectionF32`](../crates/filtergraph-algorithms/src/composites/scc_correction.rs) · `SccCorrectionF32Configuration` · Runtime properties — yes

| Field | Default | Update |
|---|---|---|
| `frame_size` | **required** | rebuild |
| `controller_coordinate_count` | **required** | rebuild |
| `image_schema` | **required** | rebuild |
| `exposure_duration_nanoseconds` | **required** | construction |
| `coordinate_order` | **required** | construction |
| `command_unit` | **required** | construction |
| `reconstructor_sign` | **required** | construction |
| `reference_difference` | **required** | construction |
| `correction_mask` | **required** | construction |
| `reconstructor` | **required** | construction |
| `fringed_response` | **required** | construction |
| `unfringed_response` | **required** | construction |
| `bias_command` | **required** | construction |
| `command_limits` | **required** | construction |
| `gain` | **required** | construction |
| `pole` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `frame` | input | Float32 | — | no |
| `command` | output | Float32 | frame | no |

## scc-pixel-residual-f32

[`SccPixelResidualF32`](../crates/filtergraph-algorithms/src/algorithms/scc/pixel_residual.rs) · `SccPixelResidualF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `pixel_count` | **required** | rebuild |
| `mask` | **required** | rebuild |
| `initial_reference_image` | **required** | construction |
| `minimum_valid_fraction` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `difference` | input | Float32 | — | no |
| `difference-validity` | input | Bool | — | no |
| `pair-status` | input | UInt8 | — | no |
| `selected-residuals` | output | Float32 | difference | no |
| `selected-validity` | output | Bool | difference | no |
| `valid-fraction` | output | Float32 | difference | no |
| `reference-image` | parameter input | Float32 | — | no |
| `mask` | parameter input | Bool | — | no |

## scc-push-pull-response-f32

[`SccPushPullResponseF32`](../crates/filtergraph-algorithms/src/algorithms/scc/push_pull_response.rs) · `SccPushPullResponseF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `pixel_count` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `push-fringed` | input | Float32 | — | no |
| `push-unfringed` | input | Float32 | — | no |
| `pull-fringed` | input | Float32 | — | no |
| `pull-unfringed` | input | Float32 | — | no |
| `response` | output | Float32 | push-fringed | no |

## scc-spatial-carrier-demodulation-f32

[`SccSpatialCarrierDemodulationF32`](../crates/filtergraph-algorithms/src/algorithms/scc/spatial_carrier_demodulation.rs) · `SccSpatialCarrierDemodulationF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `roi` | **required** | rebuild |
| `fir_tap_count` | **required** | rebuild |
| `initial_reference_difference` | **required** | construction |
| `initial_static_validity` | **required** | construction |
| `initial_carrier_phase` | **required** | construction |
| `initial_fir` | **required** | construction |
| `minimum_support` | **required** | construction |
| `minimum_valid_fraction` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `difference` | input | Float32 | — | no |
| `difference-validity` | input | Bool | — | no |
| `pair-status` | input | UInt8 | — | no |
| `measurements` | output | Float32 | difference | no |
| `weights` | output | Float32 | difference | no |
| `measurement-validity` | output | Bool | difference | no |
| `valid-fraction` | output | Float32 | difference | no |
| `reference-difference` | parameter input | Float32 | — | no |
| `static-validity` | parameter input | Bool | — | no |
| `carrier-phase` | parameter input | Float32 | — | no |
| `fir` | parameter input | Float32 | — | no |
| `roi` | parameter input | Bool | — | no |

## scc-weighted-regularized-reconstructor-f32

[`SccWeightedRegularizedReconstructorF32`](../crates/filtergraph-algorithms/src/algorithms/scc/weighted_regularized_reconstructor.rs) · `SccWeightedRegularizedReconstructorF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `measurement_count` | **required** | rebuild |
| `controller_coordinate_count` | **required** | rebuild |
| `regularization_row_count` | **required** | rebuild |
| `measurement_schema` | **required** | rebuild |
| `initial_interaction_matrix` | **required** | construction |
| `initial_regularization_operator` | **required** | construction |
| `regularization` | **required** | construction |
| `iterations` | **required** | construction |
| `relative_tolerance` | **required** | construction |
| `minimum_diagonal` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `measurements` | input | Float32 | — | no |
| `weights` | input | Float32 | — | no |
| `controller-residual-error` | output | Float32 | measurements | no |
| `interaction-matrix` | parameter input | Float32 | — | no |
| `regularization-operator` | parameter input | Float32 | — | no |

## shack-hartmann-image-f32

[`ShackHartmannImageF32`](../crates/filtergraph-algorithms/src/composites/shack_hartmann_image.rs) · `ShackHartmannImageF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `image_schema` | **required** | rebuild |
| `subaperture_size` | **required** | rebuild |
| `subaperture_count` | **required** | rebuild |
| `initial_subaperture_origins` | **required** | construction |
| `coordinate_scale` | **required** | construction |
| `pixel_threshold` | **required** | construction |
| `flux_threshold` | **required** | construction |
| `reference_slopes` | **required** | construction |
| `active` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `image` | input | Float32 | — | no |
| `slopes` | output | Float32 | image | no |
| `flux` | output | Float32 | image | no |
| `validity` | output | Bool | image | no |
| `subaperture-origins` | parameter input | UInt32 | — | no |
| `coordinates` | parameter input | Float32 | — | no |
| `reference-slopes` | parameter input | Float32 | — | no |
| `thresholds` | parameter input | Float32 | — | no |
| `active` | parameter input | Bool | — | no |

## shack-hartmann-measurement-block-f32

[`ShackHartmannMeasurementBlockF32`](../crates/filtergraph-algorithms/src/composites/shack_hartmann_measurement_block.rs) · `ShackHartmannMeasurementBlockF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `row_block_rows` | **required** | rebuild |
| `subaperture_size` | **required** | rebuild |
| `subaperture_count` | **required** | rebuild |
| `initial_subaperture_origins` | **required** | construction |
| `coordinate_scale` | **required** | construction |
| `pixel_threshold` | **required** | construction |
| `flux_threshold` | **required** | construction |
| `reference_slopes` | **required** | construction |
| `active` | **required** | construction |
| `measurements_schema` | **required** | rebuild |
| `column_indices_schema` | **required** | rebuild |
| `measurement_count_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `row-block` | input | Float32 | — | no |
| `measurements` | output | Float32 | row-block | yes |
| `columns` | output | UInt32 | row-block | yes |
| `count` | output | UInt32 | row-block | yes |
| `subaperture-origins` | parameter input | UInt32 | — | no |
| `coordinates` | parameter input | Float32 | — | no |
| `reference-slopes` | parameter input | Float32 | — | no |
| `thresholds` | parameter input | Float32 | — | no |
| `active` | parameter input | Bool | — | no |

## shack-hartmann-summary-f32

[`ShackHartmannSummaryF32`](../crates/filtergraph-algorithms/src/algorithms/wavefront_sensor/shack_hartmann_summary.rs) · `ShackHartmannSummaryF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `subaperture_count` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `slopes` | input | Float32 | — | no |
| `flux` | input | Float32 | — | no |
| `validity` | input | Bool | — | no |
| `summary` | output | Float32 | slopes | no |

## shack-hartmann-weighted-centroid-f32

[`ShackHartmannWeightedCentroidF32`](../crates/filtergraph-algorithms/src/composites/shack_hartmann_weighted.rs) · `ShackHartmannWeightedCentroidF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `image_schema` | **required** | rebuild |
| `subaperture_size` | **required** | rebuild |
| `subaperture_count` | **required** | rebuild |
| `initial_subaperture_origins` | **required** | construction |
| `coordinate_scale` | **required** | construction |
| `pixel_threshold` | **required** | construction |
| `flux_threshold` | **required** | construction |
| `reference_slopes` | **required** | construction |
| `active` | **required** | construction |
| `initial_weights` | **required** | construction |
| `simd_width` | `0` | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `image` | input | Float32 | — | no |
| `slopes` | output | Float32 | image | no |
| `flux` | output | Float32 | image | no |
| `validity` | output | Bool | image | no |
| `subaperture-origins` | parameter input | UInt32 | — | no |
| `coordinates` | parameter input | Float32 | — | no |
| `reference-slopes` | parameter input | Float32 | — | no |
| `thresholds` | parameter input | Float32 | — | no |
| `active` | parameter input | Bool | — | no |
| `weights` | parameter input | Float32 | — | no |

## shack-hartmann-weighted-measurement-block-f32

[`ShackHartmannWeightedMeasurementBlockF32`](../crates/filtergraph-algorithms/src/composites/shack_hartmann_weighted_measurement_block.rs) · `ShackHartmannWeightedMeasurementBlockF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `row_block_rows` | **required** | rebuild |
| `subaperture_size` | **required** | rebuild |
| `subaperture_count` | **required** | rebuild |
| `initial_subaperture_origins` | **required** | construction |
| `coordinate_scale` | **required** | construction |
| `pixel_threshold` | **required** | construction |
| `flux_threshold` | **required** | construction |
| `reference_slopes` | **required** | construction |
| `active` | **required** | construction |
| `initial_weights` | **required** | construction |
| `measurements_schema` | **required** | rebuild |
| `column_indices_schema` | **required** | rebuild |
| `measurement_count_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `row-block` | input | Float32 | — | no |
| `measurements` | output | Float32 | row-block | yes |
| `columns` | output | UInt32 | row-block | yes |
| `count` | output | UInt32 | row-block | yes |
| `subaperture-origins` | parameter input | UInt32 | — | no |
| `coordinates` | parameter input | Float32 | — | no |
| `reference-slopes` | parameter input | Float32 | — | no |
| `thresholds` | parameter input | Float32 | — | no |
| `active` | parameter input | Bool | — | no |
| `weights` | parameter input | Float32 | — | no |

## shwfs-readout-measurement-block-f32

[`ShackHartmannReadoutMeasurementBlockF32`](../crates/filtergraph-algorithms/src/composites/shack_hartmann_readout_measurement_block.rs) · `ShackHartmannReadoutMeasurementBlockF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `detector_size` | **required** | rebuild |
| `region_lines` | **required** | rebuild |
| `block_lines` | **required** | rebuild |
| `region_samples` | **required** | rebuild |
| `detector_origins` | **required** | rebuild |
| `detector_line_steps` | **required** | rebuild |
| `detector_sample_steps` | **required** | rebuild |
| `subaperture_size` | **required** | rebuild |
| `subaperture_count` | **required** | rebuild |
| `initial_subaperture_origins` | **required** | construction |
| `coordinate_scale` | **required** | construction |
| `pixel_threshold` | **required** | construction |
| `flux_threshold` | **required** | construction |
| `reference_slopes` | **required** | construction |
| `active` | **required** | construction |
| `measurements_schema` | **required** | rebuild |
| `column_indices_schema` | **required** | rebuild |
| `measurement_count_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `readout-block` | input | Float32 | — | no |
| `measurements` | output | Float32 | readout-block | yes |
| `columns` | output | UInt32 | readout-block | yes |
| `count` | output | UInt32 | readout-block | yes |
| `subaperture-origins` | parameter input | UInt32 | — | no |
| `coordinates` | parameter input | Float32 | — | no |
| `reference-slopes` | parameter input | Float32 | — | no |
| `thresholds` | parameter input | Float32 | — | no |
| `active` | parameter input | Bool | — | no |

## shwfs-readout-reconstructor-f32

[`ShackHartmannReadoutReconstructorF32`](../crates/filtergraph-algorithms/src/composites/shack_hartmann_readout_reconstruction.rs) · `ShackHartmannReadoutReconstructorF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `detector_size` | **required** | rebuild |
| `region_lines` | **required** | rebuild |
| `block_lines` | **required** | rebuild |
| `region_samples` | **required** | rebuild |
| `detector_origins` | **required** | rebuild |
| `detector_line_steps` | **required** | rebuild |
| `detector_sample_steps` | **required** | rebuild |
| `subaperture_size` | **required** | rebuild |
| `subaperture_count` | **required** | rebuild |
| `reconstructed_count` | **required** | rebuild |
| `initial_subaperture_origins` | **required** | construction |
| `coordinate_scale` | **required** | construction |
| `pixel_threshold` | **required** | construction |
| `flux_threshold` | **required** | construction |
| `reference_slopes` | **required** | construction |
| `active` | **required** | construction |
| `initial_reconstructor` | **required** | construction |
| `reconstructed_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `readout-block` | input | Float32 | — | no |
| `reconstructed` | output | Float32 | readout-block | yes |

## shwfs-row-reconstructor-f32

[`ShackHartmannRowReconstructorF32`](../crates/filtergraph-algorithms/src/composites/shack_hartmann_row_reconstruction.rs) · `ShackHartmannRowReconstructorF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `row_block_rows` | **required** | rebuild |
| `subaperture_size` | **required** | rebuild |
| `subaperture_count` | **required** | rebuild |
| `reconstructed_count` | **required** | rebuild |
| `initial_subaperture_origins` | **required** | construction |
| `coordinate_scale` | **required** | construction |
| `pixel_threshold` | **required** | construction |
| `flux_threshold` | **required** | construction |
| `reference_slopes` | **required** | construction |
| `active` | **required** | construction |
| `initial_reconstructor` | **required** | construction |
| `reconstructed_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `row-block` | input | Float32 | — | no |
| `reconstructed` | output | Float32 | row-block | yes |
| `subaperture-origins` | parameter input | UInt32 | — | no |
| `coordinates` | parameter input | Float32 | — | no |
| `reference-slopes` | parameter input | Float32 | — | no |
| `thresholds` | parameter input | Float32 | — | no |
| `active` | parameter input | Bool | — | no |
| `reconstructor` | parameter input | Float32 | — | no |

## tip-tilt-command-f32

[`TipTiltCommandF32`](../crates/filtergraph-algorithms/src/algorithms/deformable_mirror/pdm_command.rs) · `TipTiltCommandF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `command_limits` | **required** | construction |
| `slew_limit` | **required** | construction |
| `initial_current` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `requested` | input | Float32 | — | no |
| `demanded` | output | Float32 | requested | no |
| `constraint-feedback` | output | Float32 | requested | no |

## validity-gated-closed-loop-integrator-f32

[`ValidityGatedClosedLoopIntegratorF32`](../crates/filtergraph-algorithms/src/algorithms/control/closed_loop_correction.rs) · `ValidityGatedClosedLoopIntegratorF32Configuration` · Runtime properties — yes

| Field | Default | Update |
|---|---|---|
| `state_length` | **required** | rebuild |
| `validity_length` | **required** | rebuild |
| `validity_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `residual-error` | input | Float32 | — | no |
| `constraint-feedback` | input | Float32 | — | no |
| `measurement-validity` | input | Bool | — | no |
| `correction` | output | Float32 | residual-error | no |
| `controller-state` | output | Float32 | residual-error | no |

## vdm-feedback-to-controller-f32

[`VdmFeedbackToControllerF32`](../crates/filtergraph-algorithms/src/algorithms/deformable_mirror/vdm_feedback_to_controller.rs) · `VdmFeedbackToControllerF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `controller_command_count` | **required** | rebuild |
| `active_vdm_count` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `vdm-constraint-feedback` | input | Float32 | — | no |
| `controller-constraint-feedback` | output | Float32 | vdm-constraint-feedback | no |
| `vdm-to-controller` | parameter input | Float32 | — | no |

## vdm-shape-offset-f32

[`VdmShapeOffsetF32`](../crates/filtergraph-algorithms/src/algorithms/deformable_mirror/vdm_shape_offset.rs) · `VdmShapeOffsetF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `active_vdm_count` | **required** | rebuild |
| `full_vdm_count` | **required** | rebuild |
| `physical_actuator_count` | **required** | rebuild |
| `requested_schema` | `null` | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `requested` | input | Float32 | — | no |
| `output` | output | Float32 | requested | no |
| `current-offset` | output | Float32 | requested | no |
| `shape-offset` | parameter input | Float32 | — | no |
| `active-to-full` | parameter input | Float32 | — | no |
| `pdm-to-vdm` | parameter input | Float32 | — | no |

## vdm-to-pdm-f32

[`VdmToPdmF32`](../crates/filtergraph-algorithms/src/algorithms/deformable_mirror/vdm_to_pdm.rs) · `VdmToPdmF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `active_vdm_count` | **required** | rebuild |
| `full_vdm_count` | **required** | rebuild |
| `physical_actuator_count` | **required** | rebuild |
| `requested_schema` | `null` | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `vdm-command` | input | Float32 | — | no |
| `requested-pdm-command` | output | Float32 | vdm-command | no |
| `correction-role` | output | UInt8 | vdm-command | no |
| `active-to-full` | parameter input | Float32 | — | no |
| `vdm-to-pdm` | parameter input | Float32 | — | no |

## vector-conditioning-f32

[`VectorConditioningF32`](../crates/filtergraph-algorithms/src/algorithms/deformable_mirror/pdm_command.rs) · `VectorConditioningF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `count` | **required** | rebuild |
| `requested_schema` | **required** | rebuild |
| `demanded_schema` | **required** | rebuild |
| `feedback_schema` | **required** | rebuild |
| `command_limits` | **required** | construction |
| `slew_limit` | **required** | construction |
| `initial_current` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `requested` | input | Float32 | — | no |
| `demanded` | output | Float32 | requested | no |
| `constraint-feedback` | output | Float32 | requested | no |

## vector-linear-combination-f32

[`VectorLinearCombinationF32`](../crates/filtergraph-algorithms/src/algorithms/vector.rs) · `VectorLinearCombinationF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `extent` | **required** | rebuild |
| `left_scale` | **required** | construction |
| `right_scale` | **required** | construction |
| `schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `left` | input | Float32 | — | no |
| `right` | input | Float32 | — | no |
| `output` | output | Float32 | left | no |

## vector-offset-f32

[`VectorOffsetF32`](../crates/filtergraph-algorithms/src/algorithms/vector.rs) · `VectorOffsetF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `extent` | **required** | rebuild |
| `schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `requested` | input | Float32 | — | no |
| `output` | output | Float32 | requested | no |
| `current-offset` | output | Float32 | requested | no |
| `offset` | parameter input | Float32 | — | no |

## weighted-center-of-gravity-f32

[`WeightedCenterOfGravityF32`](../crates/filtergraph-algorithms/src/algorithms/wavefront_sensor/weighted_center_of_gravity.rs) · `WeightedCenterOfGravityF32Configuration` · Runtime properties — yes

| Field | Default | Update |
|---|---|---|
| `pixel_count` | **required** | rebuild |
| `initial_coordinates` | **required** | construction |
| `initial_weights` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `pixels` | input | Float32 | — | no |
| `centroid-offset` | output | Float32 | pixels | no |
| `flux` | output | Float32 | pixels | no |
| `validity` | output | Bool | pixels | no |
| `coordinates` | parameter input | Float32 | — | no |
| `weights` | parameter input | Float32 | — | no |

## zernike-pupil-signal-f32

[`ZernikePupilSignalF32`](../crates/filtergraph-algorithms/src/algorithms/wavefront_sensor/zernike_pupil_signal.rs) · `ZernikePupilSignalF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `image_size` | **required** | rebuild |
| `zernike_pupil_support` | **required** | construction |
| `initial_reference_pupil_image` | **required** | construction |
| `normalization_policy` | **required** | rebuild |
| `incidence_flux` | **required** | construction |
| `initial_calibration_signature` | **required** | construction |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `image` | input | Float32 | — | no |
| `frame-calibration-signature` | input | UInt64 | — | no |
| `signal` | output | Float32 | image | no |
| `normalization-divisor` | output | Float32 | image | no |
| `zernike-pupil-support` | parameter input | Bool | — | no |
| `reference-pupil-image` | parameter input | Float32 | — | no |
| `incidence-flux` | parameter input | Float32 | — | no |
| `calibration-signature` | parameter input | UInt64 | — | no |

## zonal-interaction-matrix-f32

[`ZonalInteractionMatrixF32`](../crates/filtergraph-algorithms/src/algorithms/calibration/structured_interaction_matrix.rs) · `ZonalInteractionMatrixF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `measurement_count` | **required** | rebuild |
| `amplitudes` | **required** | rebuild |
| `response_schema` | **required** | rebuild |
| `interaction_matrix_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `responses` | input | Float32 | — | no |
| `interaction-matrix` | output | Float32 | responses | no |
| `amplitudes` | parameter input | Float32 | — | no |

## zonal-push-pull-f32

[`ZonalPushPullF32`](../crates/filtergraph-algorithms/src/algorithms/calibration/calibration_probe.rs) · `ZonalPushPullF32Configuration` · Runtime properties — no

| Field | Default | Update |
|---|---|---|
| `amplitudes` | **required** | rebuild |
| `excitation_schema` | **required** | rebuild |

| Port | Role | Element | Metadata | Conditional |
|---|---|---|---|---|
| `excitation` | output | Float32 | — | no |
| `pattern-index` | output | UInt64 | — | no |
| `polarity` | output | UInt8 | — | no |
| `completes-cycle` | output | Bool | — | no |
| `amplitudes` | parameter input | Float32 | — | no |
