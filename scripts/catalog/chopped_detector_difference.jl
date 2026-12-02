function chopped_detector_sample(step)
    get(step, "metadata", true) || return nothing
    kind = get(Dict("fringed" => ChoppedImageFringed, "unfringed" => ChoppedImageUnfringed,
        "mixed" => ChoppedImageMixed, "absent" => ChoppedImageAbsent), get(step, "kind", ""), nothing)
    domain = ntuple(_ -> UInt8(get(step, "domain", 1)), 16)
    identity = haskey(step, "acquisition") ?
        SampleAcquisitionIdentity(domain, get(step, "generation", 1), parse(UInt64, step["acquisition"])) :
        nothing
    duration = get(step, "duration", 17)
    return SampleMetadata(get(step, "publication", 0), 2; timestamp_nanoseconds=823, terminal=false,
        discontinuity=get(step, "discontinuity", false), corrupted=get(step, "corrupted", false),
        acquisition_identity=identity, exposure_duration_nanoseconds=iszero(duration) ? nothing : duration,
        chopped_image_kind=kind, trigger_state=FGA.SAMPLE_TRIGGER_HIGH,
        exposure_start=SampleExposureStart(-40; clock=FGA.SAMPLE_CLOCK_MODEL),
        reference_timestamp=SampleReferenceTimestamp(350; duration_nanoseconds=6))
end

function chopped_detector_results(fixture)
    config = fixture["configuration"]
    shape = Tuple(config["image_size"])
    prepared = prepare_algorithm(ChoppedDetectorDifferenceF32,
        ChoppedDetectorDifferenceF32Configuration(image_size=shape, input_schema=config["input_schema"]))
    formats = [Dict("shape" => collect(f.shape), "schema" => f.schema) for f in algorithm_formats(prepared)]
    requirements = String.(collect(FGA.required_sample_metadata(prepared, :image)))
    difference, pair_status = fill(99f0, shape), UInt8[99]
    failure_names = Dict(FGA.ChoppedImageMetadataMissing => "metadata-missing",
        FGA.ChoppedImageTriggerMissing => "trigger-missing", FGA.ChoppedImageSequenceInvalid => "sequence-invalid",
        FGA.ChoppedImageExposureMismatch => "exposure-mismatch")
    steps = Dict{String,Any}()
    for step in fixture["trace"]["steps"]
        name = step["name"]
        action = get(step, "action", nothing)
        outcome = if action == "reset"
            FGA.reset!(prepared)
            action
        elseif action == "recover"
            FGA.recover!(prepared.workspace)
            action
        else
            @assert isnothing(action)
            image = Float32.(permutedims(hcat(fixture["images"][step["image"]]...)))
            sample = chopped_detector_sample(step)
            result = FGA.process!(difference, pair_status, prepared, image, (; image=sample))
            if result isa AlgorithmProcessResult
                @assert result.complete && result.has_metadata name
                @assert result.metadata == SampleMetadata(sample; trigger_high=nothing,
                    chopped_image_kind=nothing, exposure_start=nothing, reference_timestamp=nothing,
                    corrupted=false) name
                "published"
            else
                failure_names[result]
            end
        end
        pixels = [Any[isnan(value) ? "nan" : Float64(value) for value in row] for row in eachrow(difference)]
        steps[name] = Dict("outcome" => outcome, "pair_status" => only(pair_status), "difference" => pixels)
    end
    return Dict("formats" => formats, "required_metadata" => requirements, "steps" => steps)
end
