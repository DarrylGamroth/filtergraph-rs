using LinearAlgebra: I
using Test

function pdm_sparse_feedback_results(fixture)
    extent = fixture["extent"]
    coefficients = Float32.(fixture["coefficients"])
    first_column = Float32.(fixture["first_column"])
    projection = [column == 1 ? first_column[mod1(row, length(first_column))] :
                  coefficients[mod1(row, length(coefficients))]
                  for row in 1:extent, column in 1:extent]
    identity = Matrix{Float32}(I, extent, extent)
    scaled_pdm = Float32(fixture["pdm_scale"]) .* identity
    replacement = Float32(fixture["replacement_scale"]) .* projection
    frames = Dict(case["name"] => begin
        frame = zeros(Float32, extent)
        frame[case["start"] .+ (1:case["count"])] .= Float32(case["weight"])
        frame
    end for case in fixture["frames"])
    one_feedback = frames["one"]
    rounding_case = fixture["rounding"]
    divisors = Float32.(rounding_case["coefficient_divisors"])
    rounding_projection = [Float32(mod1(column, 11)) / divisors[mod1(row, length(divisors))]
                           for row in 1:extent, column in 1:extent]
    support = range(1; step=rounding_case["stride"], length=rounding_case["count"])
    rounding_frame = zeros(Float32, extent)
    rounding_frame[support] .= Float32.(1:length(support)) ./ Float32(rounding_case["weight_divisor"])
    # Sequential, once-rounded products and sums in ascending input-column order.
    oracle = [foldl((sum, column) -> fma(rounding_projection[row, column], rounding_frame[column], sum),
                    support; init=0f0) for row in eachindex(divisors)]
    results = Dict{String,Any}("rounding-oracle" => oracle)
    for (mode, sparsity) in (("default", (;)), ("dense", (; sparse_feedback=false)),
                            ("sparse", (; sparse_feedback=true)))
        configuration = PdmFeedbackToVdmF32Configuration(;
            active_vdm_count=extent, full_vdm_count=extent,
            physical_actuator_count=extent, sparsity...)
        prepared = prepare_algorithm(PdmFeedbackToVdmF32, configuration)
        output = fill(71f0, extent)
        invalid_input = copy(one_feedback)
        invalid_input[end] = NaN32
        @test_throws DimensionMismatch FGA.process!(output, prepared, one_feedback[2:end])
        @assert FGA.process!(output, prepared, invalid_input) === PdmFeedbackToVdmNonFiniteInput
        @assert all(==(71f0), output)
        @assert prepared.plan.sparse_execution === nothing

        @assert FGA.process!(output, prepared, one_feedback) === nothing
        outputs = Dict("without-calibration" => copy(output))
        replace_parameter!(prepared, "full-to-active", projection)
        replace_parameter!(prepared, "pdm-to-vdm", scaled_pdm)
        @assert prepared.plan.sparse_execution === nothing
        @assert FGA.process!(output, prepared, one_feedback) === nothing
        outputs["nonidentity-pdm"] = copy(output)
        replace_parameter!(prepared, "pdm-to-vdm", identity)
        @assert (prepared.plan.sparse_execution !== nothing) == (mode == "sparse")
        for case in fixture["frames"]
            name = case["name"]
            frame = frames[name]
            if mode == "sparse"
                plan = prepared.plan
                @assert FGA._try_sparse_feedback!(
                    output, plan.full_to_active, frame, frame, prepared.workspace.sparse,
                    plan.sparse_execution,
                ) === case["admitted"]
            end
            @assert FGA.process!(output, prepared, frame) === nothing
            outputs[name] = copy(output)
        end
        @assert FGA.process!(output, prepared, fill(floatmax(Float32), extent)) ===
            PdmFeedbackToVdmNonFiniteOutput

        replace_parameter!(prepared, "full-to-active", replacement)
        @assert (prepared.plan.sparse_execution !== nothing) == (mode == "sparse")
        @assert FGA.process!(output, prepared, one_feedback) === nothing
        outputs["replacement"] = copy(output)
        for (port, calibration) in (("full-to-active", replacement), ("pdm-to-vdm", identity))
            @test_throws DimensionMismatch replace_parameter!(prepared, port, calibration[2:end, :])
            @assert FGA.process!(output, prepared, one_feedback) === nothing
            @assert output == outputs["replacement"]
            invalid = copy(calibration)
            invalid[1, 1] = Inf32
            @test_throws ArgumentError replace_parameter!(prepared, port, invalid)
            @assert FGA.process!(output, prepared, one_feedback) === nothing
            @assert output == outputs["replacement"]
        end

        # Every row selects the first full coordinate. Overflow in the last
        # coordinate remains a numerical rejection.
        selector = zeros(Float32, extent, extent)
        selector[:, 1] .= 1f0
        replace_parameter!(prepared, "full-to-active", selector)
        replace_parameter!(prepared, "pdm-to-vdm", scaled_pdm)
        @assert prepared.plan.sparse_execution === nothing
        overflow = copy(one_feedback)
        overflow[end] = floatmax(Float32)
        @assert FGA.process!(output, prepared, overflow) === PdmFeedbackToVdmNonFiniteOutput
        @assert FGA.process!(output, prepared, one_feedback) === nothing
        outputs["row-selection"] = copy(output)
        replace_parameter!(prepared, "pdm-to-vdm", identity)
        replace_parameter!(prepared, "full-to-active", rounding_projection)
        if mode == "sparse"
            plan = prepared.plan
            @assert FGA._try_sparse_feedback!(
                output, plan.full_to_active, rounding_frame, rounding_frame,
                prepared.workspace.sparse, plan.sparse_execution,
            )
        end
        @assert FGA.process!(output, prepared, rounding_frame) === nothing
        outputs["rounding"] = output[eachindex(divisors)]
        results[mode] = outputs
    end
    return results
end
