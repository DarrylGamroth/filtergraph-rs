# Prepared modal LQG controller

`modal-lqg-f32` executes a two-state, steady-coefficient
linear-quadratic-Gaussian controller independently for each configured mode.
The same operation is available through the Rust `ModalLqgPlan` and
`ModalLqgWorkspace` API and the FGN bundle.

For each mode, given committed state `x`, the controller predicts
`prior = A x`. When the frame has a valid measurement it forms
`innovation = residual - g * applied_command - (H prior)` and updates the
state estimate to `posterior = prior + K * innovation`. Otherwise it uses
the prior as the posterior and ignores the residual and applied-command
values. The first accepted valid measurement after one or more accepted
prediction-only frames starts from a zero prior in the calibrated centered
reference and corrects using the current measurement. Subsequent valid frames
resume the ordinary recurrence. The next command is `L posterior`.

Supply the signed applied modal command that affected the residual's
exposure, in the same basis and mode order as the calibrated response
coefficient `g`. The sign convention is that the applied command contributes
`+g * applied_command` to the measured residual. Deployment owns the
association between the exposure and applied-command history. It also owns
coefficient fitting, update cadence, command limits, and stability validation.

| Port | Role | Logical shape | Schema |
| --- | --- | --- | --- |
| `residual` | Float32 frame input | `[mode_count]` | `pipewireao/controller-residual-error-f32/1` |
| `applied-command` | Float32 frame input | `[mode_count]` | `pipewireao/applied-modal-command-f32/1` |
| `measurement-valid` | Bool frame input | `[1]` | `pipewireao/modal-measurement-valid-bool/1` |
| `command` | Float32 frame output | `[mode_count]` | `pipewireao/controller-command-f32/1` |
| `coefficients` | Float32 sparse parameter | `[mode_count, 11]` | `pipewireao/modal-lqg-coefficients-f32/1` |

The coefficient columns are `a11, a12, a21, a22, h1, h2, k1, k2, l1, l2, g`,
in that order. The direct plan constructor and optional construction field
`initial_coefficients` accept a flat column-major vector with modes
contiguous within each coefficient. Omitting that field initializes all
coefficients to zero. The Rust and FGN sparse parameter format is packed
row-major with the eleven coefficients of each mode contiguous. Changing
`mode_count` requires rebuilding the graph.

Preparation, reset, and successful coefficient adoption zero the estimate and
clear pending reacquisition. A rejected replacement preserves the active
coefficients, estimate, and pending reacquisition. A used nonfinite measurement
or state, or a nonfinite next state or command, rejects the whole frame before
copying any command or changing the estimate or reacquisition status. Accepted commands inherit sample metadata
from `residual`, including for a prediction-only step. The prepared process
allocates no workspace and evaluates Float32 products and sums without
contracting them into fused multiply-adds.

## Replay calibrated frames

The replay example checks commands through the native prepared declaration.

```sh
cargo run --release --locked -p filtergraph-algorithms --example modal_lqg_replay -- BANK.tsv REPLAY.tsv
```

Use headerless tab-separated files. Each bank row contains one mode's eleven
coefficients in the column order above. Each replay row consists of the
frame's validity flag (`0` or `1`), all modal residuals, all exposure-associated
applied modal commands, and all expected commands, in that order. Supply each
vector in bank mode order. The comparison uses an absolute tolerance of
`2e-4` plus a relative tolerance of `2e-5` times the expected command magnitude.
