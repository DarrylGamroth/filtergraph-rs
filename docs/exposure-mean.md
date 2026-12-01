# Pair a slow exposure with a fast applied command

Use `exposure-mean-f32` when a sensor integrates over several commands.
Feed its `input` port the realized command, after clipping and actuator delay.
The model assumes each command is held for its entire fast interval. The
conditional `mean` output has the same Float32 shape, units and schema.

For example, a 2.5 kHz actuator holds each command for 400 µs. Suppose a
1 kHz sensor opens its shutter 100 µs into each period and closes it at
900 µs. The first exposure sees commands 0, 1 and 2 for 300, 400 and 100 µs.
Its mean is (3u₀ + 4u₁ + u₂) / 8. Command 2 also contributes to exposure 1.

Use the slow rate as the node rate in a native PipeWireAO graph. For a pair
of modal commands the node configuration is

```text
config = {
    extent = 2
    schema = pipewireao/applied-modal-command-f32/1
    rate = [ 1000 1 ]
    fast_period_ns = 400000
    slow_period_ns = 1000000
    exposure_offset_ns = 100000
    exposure_ns = 800000
}
```

Input sequence 0 begins at the shared clock origin. A mean is ready on the
last contributing fast tick if every part of that shutter interval has
a valid command. Its sequence is the slow exposure number. A gap or corrupt
command overlapping an exposure suppresses its mean. A nonfinite overlapping
command rejects the tick and allows a corrected retry. Reset starts a new epoch.

When the camera has its own acquisition counter, retain the shutter scheduler's
record of which physical exposure belongs to each planned slow window. After a
mean publishes, its Header sequence identifies that window. The host can call
`exposure_mean_metadata(mean, window, camera_identity)` with the corresponding
record and forward the returned metadata alongside the unchanged mean. The
function leaves the Header sequence intact. It withholds a tag if the window
differs, the mean is incomplete or corrupt, or an existing tag conflicts.
Withhold the applied-command input until the corresponding shutter record is
available. An actuator tick spanning two exposures can have a different
identity from either camera exposure.

Keep the window counter running across camera restarts. For example, schedule
windows 17 and 18 can belong to camera generation 3 exposure 41 and generation
4 exposure 0. If the fast schedule itself restarts too, drain the old means and
shutter records before reusing its window numbers.

## Match independently arriving slow inputs

Use two graphs when the sensor and actuator arrive independently. Publish
`exposure-mean-f32:mean` from the fast graph and pass that buffer, including
its slow sequence, to a separate slow graph. There, `exposure-match-f32` joins
the measurement, the exposure-averaged applied command and the validity flag.
With the default `match = sequence`, give each input the same slow exposure
number in its Header sequence. Each producer can deliver its buffer as soon
as it is ready. Arrival order and readout timestamps may differ. For a PipeWire
filter chain, enable `pipewireao.fifo-inputs=true` to consume queued buffers
oldest first. The default dequeue policy can skip older queued buffers before
the matcher sees them.

For example, a two-mode modal LQG controller uses this matcher configuration

```text
config = {
    rate = [ 1000 1 ]
    residual_extent = 2
    residual_schema = pipewireao/controller-residual-error-f32/1
    command_extent = 2
    command_schema = pipewireao/applied-modal-command-f32/1
    validity_extent = 1
    validity_schema = pipewireao/modal-measurement-valid-bool/1
}
```

| Matcher input | Source | Matcher output | Controller input |
| --- | --- | --- | --- |
| `residual` | Slow sensor measurement | `matched-residual` | `residual` |
| `applied-command` | `mean` from `exposure-mean-f32` | `matched-applied-command` | `applied-command` |
| `validity` | Measurement validity for that exposure | `matched-validity` | `measurement-valid` |

By default the matcher keeps one exposure in progress, and a newer exposure
supersedes an incomplete one. It retains the first arrival on each port. When
the set is complete all three outputs publish together and the controller
takes one step.
A corrupt participant discards the completed set. A missing participant leaves
the correction held. For a known missing measurement, an explicit residual
placeholder and false validity flag, together with the actual applied command,
give the LQG controller one predict-only step. A host can implement a different
missing-frame policy.

Each matched port keeps its own Header sequence, offset, presentation timestamp
and modeled flags. The native node also preserves supported acquisition identity,
exposure timing, reference timestamp, chopping and trigger records. External
outputs need storage for the facts being published. DTS offsets, other Header
flags and opaque records fall outside this mapping. A downstream processing
error consumes the matched exposure. Resubmitting its data cannot take another
controller step.

The SPA `DISCONT` flag marks a break in continuity on an accepted exposure.
Replaying a retired exposure with this flag leaves the Rust controller
unchanged. In sequence mode, drain old arrivals and reset the graph when a
producer restarts its counter. [PipeWire buffer flags](https://pipewire.pages.freedesktop.org/pipewire/devel/group__spa__buffer.html).

Set `match = acquisition` on `exposure-match-f32` to use a shared camera
domain UUID, generation, and physical exposure sequence. Supply that identity
on all three inputs. Their Header sequences and timestamps can differ. The FGN
adapter declares optional record storage so a delivered sample without an
identity reaches the matcher and retires pending exposures.
One native callback can finish an older exposure and stage part of a newer
one. Within a callback the matcher orders these arrivals by generation and
physical exposure sequence.

Set `buffer_depth = 2` or higher in that matcher configuration to allow more
than one acquisition in progress. The default is `1`. Each port must deliver
physical acquisition sequences in order within the generation. An advancing
port retires older windows awaiting its contribution. If the buffer is still
full when a new window can open, the oldest pending window is evicted.
Completed windows publish in physical sequence order. A retired acquisition
cannot reopen. Size the depth for the maximum expected skew between ports.
Preparation reserves payload storage for every port at every depth, even
when only the applied-command port usually arrives ahead of the others.

The first uncorrupted participant pins the source domain. A different UUID
closes admission until the matcher is reconstructed. Missing identity or a
corrupt arrival from a prospective generation retires all incomplete sets.
Only an uncorrupted arrival from a higher generation permits the physical
counter to restart. Older generations and backward or retired sequences are
discarded. An explicit graph reset also retires all pending acquisitions and
preserves the matcher's admission history.

Set `reset_on_acquisition_generation = residual` in the `modal-lqg-f32`
configuration. The native host delivers only matched sets to the controller.
It resets once immediately before processing the first admitted set it sees
from a higher generation. If the first set expires, is corrupt, or fails
metadata or buffer validation, the reset still occurs before the next
admitted set in that generation. A scientific rejection after reset leaves
the reset in effect. The command inherits the residual's acquisition identity
and needs storage for it even when it is the only exported port. Continuity
flags within a generation leave controller history intact.

Rust callers can use `SynchronizedInputs` directly with two or more equal-rate
ports in declaration order. Feed each arrival to `push` and call
`PreparedAlgorithm::process_with_metadata` on its returned set. A serialized
timer can call `expire` to retire the oldest pending exposure. To prepare an
acquisition buffer, use `SynchronizedInputs::with_buffer_depth(formats,
SynchronizedInputMatch::Acquisition, depth)` and feed it with
`push_with_generation_change`. Reset the prepared controller
when the returned generation-change flag is true, even when the first arrival
of the new generation leaves the window incomplete. `counters()` reports
`overflow_windows` for capacity evictions and `stale_arrivals` for rejected
sequence or generation order. `preview_batch` uses prepared metadata scratch
to count output sets before committing a batch. Set the shared clock origin,
shutter and actuator timing, and allowable readout delay for the deployment.

For deadlines driven by a trusted shutter schedule and an independent timer,
use the portable [scheduled exposure owner](scheduled-inputs.md).
