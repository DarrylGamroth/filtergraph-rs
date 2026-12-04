# Scientific schemas

The [Rust schema definitions](../crates/filtergraph-algorithms/src/schemas.rs)
list the supported identifiers. Shared scientific IDs retain their exact
`pipewireao/<name>-<type>/<version>` spelling. Treat the full identifier as
opaque at a graph connection and validate its structural element type, shape,
layout, and rate separately.

## Mirror-command units

`pdm-command-f32` uses the units selected by `demanded_schema` for the
requested input, demanded output, stroke bounds, per-tick slew, initial
current, and requested-minus-demanded constraint feedback.

| Units | Requested input | Demanded output | Constraint feedback |
| --- | --- | --- | --- |
| µm of wavefront OPD (default) | `REQUESTED_PDM_COMMAND_V1` | `DEMANDED_PDM_COMMAND_V1` | `PDM_CONSTRAINT_FEEDBACK_V1` |
| m of wavefront OPD | `REQUESTED_PDM_COMMAND_OPD_M_V1` | `ACTUATOR_COMMAND_OPD_M_V1` | `PDM_CONSTRAINT_FEEDBACK_OPD_M_V1` |
| Native actuator units | `REQUESTED_NATIVE_PDM_COMMAND_V1` | `NATIVE_PDM_COMMAND_V1` | `NATIVE_PDM_CONSTRAINT_FEEDBACK_V1` |

The graph host rejects links with different schema IDs. To connect the
engineering-offset node's µm request to a limiter in metres, insert
`dense-vector-reconstructor-f32`. Bind the input and output to the request
schemas in the table and use a diagonal calibration with every coefficient
on the diagonal equal to 10⁻⁶. The `structured-fp32` coefficient storage
recognizes this matrix. If the controller expects constraint feedback in µm,
add a feedback conversion with diagonal coefficients of 10⁶. For native
actuator units, supply the mirror's calibration for each direction.

`frame-delay-f32` and `vector-conditioning-f32` preserve units. Their
preparation rejects known mirror-command schemas with conflicting units.
Graphs that already supply metres or native actuator units can declare
those units on the producer and feedback consumer. Update any links using
the legacy µm request or feedback schemas for those quantities.

## Other schemas

[Pixel calibration](pixel-calibration-1.md) documents the calibrated-pixel
quantity. [Extensions](extensions.toml) records Rust-owned additions.
