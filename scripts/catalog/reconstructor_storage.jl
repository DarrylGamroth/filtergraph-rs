using Test

function exercise_reconstructor(prepared, without_initial, frame, calibration)
    output = fill(71f0, 3)
    invalid_frame = copy(frame)
    invalid_frame[2] = NaN32
    short_frame = frame isa AbstractVector ? frame[3:end] : frame[2:end, :]
    @test_throws DimensionMismatch FGA.process!(output, prepared, short_frame)
    @assert FGA.process!(output, prepared, invalid_frame) === DenseReconstructionNonFiniteInput
    @assert all(==(71f0), output)

    @assert FGA.process!(output, without_initial, frame) === nothing
    without_initial_reconstructor = copy(output)
    @assert FGA.process!(output, prepared, frame) === nothing
    initial = copy(output)

    # Reshape the row-major calibration into Julia's logical matrix.
    source = permutedims(reshape(calibration, 4, 3))
    replace_parameter!(prepared, :reconstructor, source)
    fill!(source, 0f0)
    @assert FGA.process!(output, prepared, frame) === nothing
    replacement = copy(output)

    source[1, 2] = Inf32
    @test_throws DimensionMismatch replace_parameter!(prepared, :reconstructor, source[2:end, :])
    @test_throws ArgumentError replace_parameter!(prepared, :reconstructor, source)
    @assert FGA.process!(output, prepared, frame) === nothing
    after_rejected_replacement = copy(output)
    @assert FGA.process!(output, prepared, fill(floatmax(Float32), size(frame))) ===
        DenseReconstructionNonFiniteOutput
    return Dict("without-initial-reconstructor" => without_initial_reconstructor,
        "initial" => initial, "replacement" => replacement,
        "after-rejected-replacement" => after_rejected_replacement)
end

function reconstructor_storage_results(path)
    fixture = TOML.parsefile(path)
    initial = Float32.(fixture["initial"])
    calibration = Float32.(fixture["replacement"])
    residuals = Float32.(fixture["input"])
    # Column one holds X and column two holds Y. The declaration must
    # interleave those columns by subaperture before the multiplication.
    slopes = permutedims(reshape(residuals, 2, 2))
    scc_prepare(values; storage...) = prepare_algorithm(SccReconstructorF32,
        SccReconstructorF32Configuration(;
            controller_coordinate_count=3, selected_pixel_count=4,
            initial_reconstructor=values, storage...))
    shwfs_prepare(values; storage...) = prepare_algorithm(ShackHartmannReconstructorF32,
        ShackHartmannReconstructorF32Configuration(;
            reconstructed_count=3, subaperture_count=2,
            initial_reconstructor=values, reconstructed_schema=CONTROLLER_RESIDUAL_ERROR_V1,
            storage...))

    outputs = Dict{String,Any}()
    for (name, storage) in (("default", (;)), ("fp32", (; coefficient_storage="fp32")),
            ("fp16", (; coefficient_storage="fp16")))
        @test_throws DimensionMismatch scc_prepare(Float32[]; storage...)
        @test_throws DimensionMismatch shwfs_prepare(Float32[]; storage...)
        outputs[name] = Dict(
            algorithm_label(SccReconstructorF32) =>
                exercise_reconstructor(scc_prepare(initial; storage...),
                    scc_prepare(nothing; storage...), residuals, calibration),
            algorithm_label(ShackHartmannReconstructorF32) =>
                exercise_reconstructor(shwfs_prepare(initial; storage...),
                    shwfs_prepare(nothing; storage...), slopes, calibration),
        )
    end
    for storage in ("structured-fp32", "bf16")
        @test_throws ArgumentError scc_prepare(initial; coefficient_storage=storage)
        @test_throws ArgumentError shwfs_prepare(initial; coefficient_storage=storage)
        outputs["reject-" * storage] = true
    end
    return outputs
end
