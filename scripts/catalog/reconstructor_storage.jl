using Test

function exercise_reconstructor(prepared, without_initial, frame, calibration; small_input_scale=nothing)
    output = fill(71f0, 3)
    invalid_frame = copy(frame)
    invalid_frame[2] = NaN32
    short_frame = selectdim(frame, 1, 2:size(frame, 1))
    @test_throws DimensionMismatch FGA.process!(output, prepared, short_frame)
    @assert FGA.process!(output, prepared, invalid_frame) === DenseReconstructionNonFiniteInput
    @assert all(==(71f0), output)

    @assert FGA.process!(output, without_initial, frame) === nothing
    without_initial_reconstructor = copy(output)
    @assert FGA.process!(output, prepared, frame) === nothing
    outputs = Dict("without-initial-reconstructor" => without_initial_reconstructor,
        "initial" => copy(output))
    if !isnothing(small_input_scale)
        @assert FGA.process!(output, prepared, frame .* small_input_scale) === nothing
        outputs["initial-small"] = copy(output)
    end

    # Reshape the row-major calibration into Julia's logical matrix.
    source = permutedims(reshape(calibration, length(frame), length(output)))
    replace_parameter!(prepared, :reconstructor, source)
    fill!(source, 0f0)
    @assert FGA.process!(output, prepared, frame) === nothing
    outputs["replacement"] = copy(output)
    if !isnothing(small_input_scale)
        @assert FGA.process!(output, prepared, frame .* small_input_scale) === nothing
        outputs["replacement-small"] = copy(output)
    end

    @test_throws DimensionMismatch replace_parameter!(prepared, :reconstructor, source[2:end, :])
    @assert FGA.process!(output, prepared, frame) === nothing
    @assert output == outputs["replacement"]
    source[1, 2] = Inf32
    @test_throws ArgumentError replace_parameter!(prepared, :reconstructor, source)
    @assert FGA.process!(output, prepared, frame) === nothing
    outputs["after-rejected-replacement"] = copy(output)
    @assert FGA.process!(output, prepared, fill(floatmax(Float32), size(frame))) ===
        DenseReconstructionNonFiniteOutput
    return outputs
end

function reconstructor_storage_results(path)
    fixture = TOML.parsefile(path)
    initial = Float32.(fixture["initial"])
    calibration = Float32.(fixture["replacement"])
    residuals = Float32.(fixture["input"])
    # Column one holds X and column two holds Y. The declaration must
    # interleave those columns by subaperture before the multiplication.
    slopes = permutedims(reshape(residuals, 2, 2))
    scc_prepare(values; storage...) = prepare_algorithm(DenseVectorReconstructorF32,
        DenseVectorReconstructorF32Configuration(;
            output_count=3, input_count=4,
            input_schema=SCC_SELECTED_PIXEL_RESIDUALS_V1,
            output_schema=CONTROLLER_RESIDUAL_ERROR_V1,
            reconstructor_schema=SCC_RECONSTRUCTOR_V1,
            initial_reconstructor=values, storage...))
    shwfs_prepare(values; storage...) = prepare_algorithm(DenseVectorReconstructorF32,
        DenseVectorReconstructorF32Configuration(;
            output_count=3, input_count=4,
            input_schema=SHACK_HARTMANN_SLOPES_V1,
            output_schema=CONTROLLER_RESIDUAL_ERROR_V1,
            reconstructor_schema=SHWFS_RECONSTRUCTOR_V1,
            initial_reconstructor=values,
            storage...))

    outputs = Dict{String,Any}()
    for (name, storage) in (("default", (;)), ("fp32", (; coefficient_storage="fp32")),
            ("fp16", (; coefficient_storage="fp16")))
        @test_throws DimensionMismatch scc_prepare(Float32[]; storage...)
        @test_throws DimensionMismatch shwfs_prepare(Float32[]; storage...)
        outputs[name] = Dict(
            "scc" =>
                exercise_reconstructor(scc_prepare(initial; storage...),
                    scc_prepare(nothing; storage...), residuals, calibration),
            "shwfs" =>
                exercise_reconstructor(shwfs_prepare(initial; storage...),
                    shwfs_prepare(nothing; storage...), slopes, calibration),
        )
    end
    scc_prepare(initial; coefficient_storage="structured-fp32")
    @test_throws ArgumentError scc_prepare(initial; coefficient_storage="bf16")
    for storage in ("structured-fp32", "bf16")
        @test_throws ArgumentError shwfs_prepare(initial; coefficient_storage=storage)
        outputs["check-" * storage] = true
    end
    return outputs
end

function pupil_reconstructor_storage_results(fixture)
    initial = Float32.(fixture["initial"])
    calibration = Float32.(fixture["replacement"])
    # The logical input has pupils along its first axis. Keep each pupil's
    # complete local pixel order on that row, distinct from Julia's vec order.
    frame = permutedims(reshape(Float32.(fixture["input"]), 2, 4))
    pupil_prepare(values; storage...) = prepare_algorithm(DenseVectorReconstructorF32,
        DenseVectorReconstructorF32Configuration(;
            output_count=3, input_count=8,
            input_schema=PYRAMID_RECONSTRUCTION_PIXELS_V1,
            output_schema=CONTROLLER_RESIDUAL_ERROR_V1,
            reconstructor_schema=PWFS_RECONSTRUCTOR_V1,
            initial_reconstructor=values, storage...))

    outputs = Dict{String,Any}()
    for (mode, storage) in (("default", (;)), ("fp32", (; coefficient_storage="fp32")),
            ("fp16", (; coefficient_storage="fp16")),
            ("fp32-row-major", (; coefficient_storage="fp32-row-major")))
        @test_throws DimensionMismatch pupil_prepare(Float32[]; storage...)
        outputs[mode] = exercise_reconstructor(pupil_prepare(initial; storage...),
            pupil_prepare(nothing; storage...), frame, calibration;
            small_input_scale=Float32(fixture["small_input_scale"]))
    end
    for storage in ("structured-fp32", "bf16")
        @test_throws ArgumentError pupil_prepare(initial; coefficient_storage=storage)
        outputs["reject-" * storage] = true
    end
    return outputs
end
