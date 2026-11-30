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

A downstream node connected to the conditional output runs only when the
mean is ready. When the sensor arrives independently, the application must
match the measurement and its validity flag to the same slow exposure number
before stepping its controller. Hold the latest correction between slow
updates. Set the shared time origin, measured shutter and actuator timing,
readout delay and missing-frame policy for the deployment.
