function incremental_sample(step)
    haskey(step, "sequence") || return nothing
    identity = haskey(step, "acquisition") ?
        SampleAcquisitionIdentity(ntuple(_ -> 0x01, 16), 7, step["acquisition"]) : nothing
    return SampleMetadata(step["sequence"], get(step, "offset", 0);
        terminal=get(step, "terminal", false), acquisition_identity=identity,
        exposure_duration_nanoseconds=get(step, "exposure", nothing))
end

function incremental_status(result, sample)
    if result isa AlgorithmProcessResult
        result.complete || return "deferred"
        @assert result.has_metadata
        @assert result.metadata == SampleMetadata(sample; offset=0, terminal=true,
            discontinuity=result.metadata.discontinuity, corrupted=false)
        return result.metadata.discontinuity ? "published-discontinuous" : "published"
    end
    result === IncrementalDenseReconstructionMetadataMissing && return "missing-metadata"
    result === IncrementalDenseReconstructionCountOutOfRange && return "count-out-of-range"
    result === IncrementalDenseReconstructionDuplicateColumn && return "duplicate-column"
    result === IncrementalDenseReconstructionIncompleteSample && return "incomplete-sample"
    error("unexpected indexed reconstruction result $result")
end

function incremental_dense_reconstruction_results(trace, dense)
    frame = Float32.(dense["input"])
    # Convert the row-major replacement into Julia's logical matrix.
    replacement = permutedims(reshape(Float32.(dense["replacement"]), 4, 3))
    results = Dict{String,Any}()
    for (mode, storage) in (("default", (;)), ("fp32", (; coefficient_storage="fp32")),
            ("fp16", (; coefficient_storage="fp16")))
        configuration = IncrementalDenseReconstructorF32Configuration(;
            measurement_count=4, measurement_block_capacity=3, blocks_per_sample=3,
            reconstructed_count=3, initial_reconstructor=Float32.(dense["initial"]),
            measurements_schema="ao.measurements/1", column_indices_schema="ao.measurement-columns/1",
            measurement_count_schema="ao.measurement-count/1",
            reconstructed_schema="ao.controller-residual-error/1", reconstructor_schema="ao.reconstructor/1",
            storage...)
        prepared = prepare_algorithm(IncrementalDenseReconstructorF32, configuration)
        output = Float32[71, 72, 73]
        steps = Dict{String,Any}()
        for step in trace["steps"]
            action = get(step, "action", nothing)
            status = if action == "reset"
                FGA.reset!(prepared)
                action
            elseif action == "replace"
                source = copy(replacement)
                replace_parameter!(prepared, :reconstructor, source)
                fill!(source, 0f0)
                action
            elseif action == "reject-replacement"
                invalid = copy(replacement)
                invalid[1] = Inf32
                @test_throws ArgumentError replace_parameter!(prepared, :reconstructor, invalid)
                action
            else
                @assert isnothing(action)
                valid = trace["blocks"][step["block"]]
                measurements = fill(NaN32, 3)
                columns = fill(typemax(UInt32), 3)
                for (index, column) in enumerate(valid)
                    measurements[index] = frame[column + 1]
                    columns[index] = column
                end
                count = UInt32[get(step, "count", length(valid))]
                sample = incremental_sample(step)
                result = FGA.process!(output, prepared, measurements, columns, count,
                    (; measurements=sample, columns=nothing, count=nothing))
                incremental_status(result, sample)
            end
            steps[step["name"]] = Dict("status" => status, "output" => copy(output))
        end
        results[mode] = steps
    end
    return results
end
