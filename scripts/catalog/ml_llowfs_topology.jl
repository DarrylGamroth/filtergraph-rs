using Statistics
import FilterGraphAlgorithms.SimpleChains as SC

function ml_llowfs_topology_results(path)
    config = TOML.parsefile(path)["configuration"]
    prepared = prepare_algorithm(MlLlowfsF32, MlLlowfsF32Configuration(;
        model=convert(MlLlowfsModel, config["model"]),
        modes_schema=config["modes_schema"], parameters_schema=config["parameters_schema"]))
    formats = [Dict("shape" => collect(f.shape), "schema" => f.schema)
        for f in algorithm_formats(prepared)]

    # Construct the reference directly with SimpleChains to check both the
    # topology parser and the declaration's parameter and crop ordering.
    rows, columns = 8, 13
    chain = SC.SimpleChain((rows, columns, 1), SC.Conv(tanh, (2, 3), 2),
        SC.Conv(identity, (3, 2), 3), SC.MaxPool((2, 3)), SC.Flatten(3),
        SC.TurboDense(SC.relu, 4), SC.TurboDense(identity, 3))
    parameter_count = SC.numparam(chain)
    weights(seed) = Float32[((i * i + 7i + seed * (i + 3)) % 67 - 33) / 64
        for i in 0:(parameter_count - 1)]
    crop(seed) = reshape(Float32[1 + (17r + 11c + 7r * c + seed * (r + 2c)) % 79
        for r in 0:(rows - 1), c in 0:(columns - 1)], 1, rows, columns)
    crop_a, crop_b = crop(1), crop(5)
    modes = fill(42f0, 3)
    outputs = Dict{String,Vector{Float32}}()
    parameter_port = Symbol("model-parameters")

    function reject(frame, failure)
        fill!(modes, 42f0)
        @assert FGA.process!(modes, prepared, frame) === failure
        @assert all(==(42f0), modes)
    end

    function record(name, frame, parameters)
        pixels = reshape(Float64.(frame), rows, columns, 1)
        scaled = pixels ./ sum(pixels)
        normalized = Float32.((scaled .- mean(scaled)) ./ std(scaled))
        expected = collect(chain(normalized, parameters))
        @assert FGA.process!(modes, prepared, frame) === nothing
        @assert all(isapprox.(modes, expected; atol=2f-6, rtol=2f-5)) (name, modes, expected)
        outputs[name] = expected
    end

    reject(crop_a, MlLlowfsParametersMissing)
    parameters = weights(2)
    source = copy(parameters)
    replace_parameter!(prepared, parameter_port, source)
    fill!(source, 0f0)
    record("first-crop", crop_a, parameters)
    record("second-crop", crop_b, parameters)

    source[1] = NaN32
    for (bad, failure) in ((source[2:end], DimensionMismatch), (source, ArgumentError))
        err = try
            replace_parameter!(prepared, parameter_port, bad)
        catch error
            error
        end
        @assert err isa failure
    end
    record("after-rejected-parameters", crop_a, parameters)

    parameters = weights(9)
    replace_parameter!(prepared, parameter_port, parameters)
    record("new-parameters", crop_a, parameters)
    reject(fill(NaN32, size(crop_a)), MlLlowfsNonFiniteInput)
    reject(fill(0f0, size(crop_a)), MlLlowfsInvalidFlux)
    reject(fill(1f0, size(crop_a)), MlLlowfsInvalidStandardDeviation)
    record("after-rejected-crops", crop_b, parameters)
    FGA.reset!(prepared)
    record("after-reset", crop_a, parameters)
    return Dict("formats" => formats, "outputs" => outputs)
end
