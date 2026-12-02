using FilterGraphAlgorithms
using TOML

const FGA = FilterGraphAlgorithms
realpath(pkgdir(FGA)) == realpath(only(ARGS)) || error("Julia loaded a different FilterGraphAlgorithms checkout")

# Omit the value for an explicit null default. The required flag distinguishes
# that case from a field which the graph author must supply.
function configuration(field)
    info = Dict{String,Any}("name" => String(field.name),
        "rebuild" => field.update isa FGA.GraphRebuildConfiguration,
        "required" => isnothing(field.default))
    value = isnothing(field.default) ? nothing : something(field.default)
    isnothing(value) || (info["default"] = value)
    return info
end

function describe(entry)
    ports = [Dict("name" => String(p.name), "input" => p.direction isa FGA.InputPort,
        "parameter" => p.role isa FGA.SparseParameter, "type" => string(p.element_type),
        "metadata_from" => string(something(p.metadata_source, "")), "conditional" => p.conditional)
        for p in entry.ports]
    return Dict("ports" => ports, "fields" => map(configuration, collect(entry.configuration)),
        "runtime_properties" => entry.property_policy isa FGA.RuntimeDeclaredProperties)
end

TOML.print(stdout, Dict(entry.label => describe(entry) for entry in FGA.algorithm_catalog()))
