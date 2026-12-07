function physical_mirror_port_schema_results(fixture)
    dimensions = (; active_vdm_count=2, full_vdm_count=3, physical_actuator_count=3)
    requested, feedback = fixture["requested"], fixture["feedback"]
    command, flat = Float32.(fixture["requested_command"]), Float32.(fixture["system_flat"])
    schemas(prepared) = [format.schema for format in algorithm_formats(prepared)]
    results = Dict{String,Any}()
    for (name, index) in (("omitted", nothing), ("null", nothing), ("legacy", 1),
                          ("metres", 2), ("native", 3))
        selection = isnothing(index) ? nothing : requested[index]
        requested_options = name == "omitted" ? (;) : (; requested_schema=selection)
        selection = isnothing(index) ? nothing : feedback[index]
        feedback_options = name == "omitted" ? (;) : (; feedback_schema=selection)
        projection = prepare_algorithm(VdmToPdmF32, VdmToPdmF32Configuration(;
            dimensions..., requested_options...))
        offset = prepare_algorithm(VdmShapeOffsetF32, VdmShapeOffsetF32Configuration(;
            dimensions..., requested_options...))
        system_flat = prepare_algorithm(PdmSystemFlatF32, PdmSystemFlatF32Configuration(;
            actuator_count=3, requested_options...))
        feedback_projection = prepare_algorithm(PdmFeedbackToVdmF32, PdmFeedbackToVdmF32Configuration(;
            dimensions..., feedback_options...))
        replace_parameter!(system_flat, "system-flat", flat)
        output = similar(command)
        @assert FGA.process!(output, system_flat, command) === nothing
        @assert output == Float32[1.5, -1, 1.5]
        results[name] = Dict(
            "vdm-to-pdm" => schemas(projection),
            "vdm-shape-offset" => schemas(offset),
            "pdm-system-flat" => schemas(system_flat),
            "pdm-feedback-to-vdm" => schemas(feedback_projection),
            "flat-output" => output,
        )
    end
    for (bad_requested, bad_feedback) in (
        (feedback[2], requested[3]),
        ("pipewireao/custom-mirror-command-f32/1", "pipewireao/custom-mirror-feedback-f32/1"),
        ("", ""),
    )
        @test_throws ArgumentError prepare_algorithm(VdmToPdmF32, VdmToPdmF32Configuration(;
            dimensions..., requested_schema=bad_requested))
        @test_throws ArgumentError prepare_algorithm(VdmShapeOffsetF32, VdmShapeOffsetF32Configuration(;
            dimensions..., requested_schema=bad_requested))
        @test_throws ArgumentError prepare_algorithm(PdmSystemFlatF32, PdmSystemFlatF32Configuration(;
            actuator_count=3, requested_schema=bad_requested))
        @test_throws ArgumentError prepare_algorithm(PdmFeedbackToVdmF32, PdmFeedbackToVdmF32Configuration(;
            dimensions..., feedback_schema=bad_feedback))
    end
    return results
end
