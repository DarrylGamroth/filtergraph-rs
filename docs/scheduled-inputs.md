# Decide exposures at a deadline

Use `ScheduledInputs<N>` when the shutter scheduler supplies each exposure's
contributors and timing in advance. It works with any nonempty set of required
ports. The host calls `schedule`, `push`, and `poll` from one serialized owner
with times from the same monotonic nanosecond clock. The arrival-driven
`SynchronizedInputs` and its three-input FGN adapter `exposure-match-f32` run
from buffer arrivals. `ScheduledInputs<N>` exposes polling in portable Rust.
The live host supplies the clock, wakeups and actuator publication. A simulator
can supply model time and advance directly to the next event.

1. Book each `ScheduledExposure` before delivering its inputs. Supply its
   logical identity, the expected physical identity for each port, shutter
   close, and absolute deadline. `ScheduledExposure::shared` uses the logical
   identity on every port. For multiple cameras, supply the known physical
   identity of each camera or derived contributor in the relevant slot.
2. On arrival, supply the logical identity and original sample metadata to
   `push`. The owner copies the first valid contribution for that port. The
   physical identity has to match the schedule exactly, independently of the
   sample's Header sequence and presentation timestamp.
3. Poll after arrivals and when the oldest exposure is due, even during complete
   input silence. `next_poll_ns` returns that due time. Use the existing PipeWire
   driver cycle when it continues through silence and meets the control budget.
   Otherwise the host can arrange a one-shot wake and update it as inputs arrive.
   Pass the actual monotonic time to `poll`, since the host can wake late.
   Each poll retires at most one logical exposure. Multiple exposures may
   overlap, and the owner decides them in the order they were booked. A later
   exposure with a shorter deadline can expire while it waits behind the
   oldest exposure, even with every input ready.

A complete exposure can run from shutter close until its exclusive deadline.
At the deadline the oldest exposure expires even if its inputs all arrived
earlier. This keeps a delayed poll from applying an outdated correction.
Each decision carries the scheduled exposure, actual poll time, and a mask of
missing ports. A measured decision borrows every accepted payload together
with its original metadata. Consume the measured data in the same serialized
turn. The default action on expiry is to hold the existing command and leave
scientific state alone.

Buffer depth bounds the number of booked exposures. Preparation reserves typed
payload and metadata storage for every port at every depth. A full schedule
returns `ScheduleStatus::Full` with its existing plans intact, and the host can
retry the booking after draining a decision while the deadline remains open.
Logical sequences must strictly increase within one generation. Only a valid
trusted schedule for a higher logical generation cancels the old pending plans
and allows a logical sequence restart. Explicit reset also cancels pending
plans and keeps the identity and clock admission fences. A generic consumer
uses `reset_required` to reset its scientific state for the new lifecycle.

## Modal LQG

`ScheduledModalLqg` consumes the existing `modal-lqg-f32` residual, applied
command, and validity inputs. With four or more raw sensors, pass each
`ScheduledInputs<N>` decision to `ModalLqgDeadline`. Bind the caller's
calibrated sensor reduction to the residual, applied command and validity.
The binding runs only for a complete, timely input set. `try_process` lets
the reduction refuse a measurement before any controller step or command
publication. A trusted logical generation change resets the controller.
`DeadlinePolicy::HoldLast` is the default policy and
yields a `Held` decision with no publication. `DeadlinePolicy::PredictOnly`
uses the controller's existing `measurement-valid = false` step once for
the expired scheduled exposure. It takes that step even if all required
inputs were silent. Its output uses the scheduled logical identity and
sequence. A measured command retains the residual's Header sequence and
timestamp when supplied and carries the scheduled logical identity. A full,
timely set with false bound validity also yields `Predicted`, including
when the expiry policy is hold-last. The host applies commands
using actual actuation time and owns the policy for commands produced after
a delayed poll. Use prediction only when the calibrated controller expects
one model step per scheduled exposure.

When the host wakes late, poll until the oldest remaining exposure needs more
time or input. Use the current monotonic time on each poll. The controller
still advances each due prediction in order. The host can record every
decision and consider only the latest decision for an actuator write. A
`Held` decision leaves the physical command in place. Apply a published
candidate only if it meets the deployment's actuation timing policy at the
actual send time.

```rust,ignore
let mut latest = None;
while let Some(decision) = controller.poll(clock.monotonic_ns(), &mut command)? {
    record(&decision);
    latest = Some(decision);
}
if let Some(decision) = latest {
    let apply_ns = clock.monotonic_ns();
    if let Some(metadata) = decision.metadata {
        if actuation_policy_allows(&decision, apply_ns) {
            actuator.send(&command, metadata, apply_ns)?;
        }
    }
}
```

Run the four-sensor example in both modes. It uses four independently
identified scalar sensor streams that contribute to one calibrated mode.
The second exposure omits one sensor. The third resumes measurement after
one physical sensor restarts under the same logical generation.

```sh
cargo run --locked -p filtergraph-algorithms --example scheduled_exposure
cargo run --locked -p filtergraph-algorithms --example scheduled_exposure -- --predict-only
```
