using FilterGraphAlgorithms
using TOML

const FGA = FilterGraphAlgorithms
realpath(pkgdir(FGA)) == realpath(only(ARGS)) || error("Julia loaded a different FilterGraphAlgorithms checkout")

# Validate Rust's compact list against the published Julia schema catalog.
# Use the registered constants so custom identifiers remain opaque.
schemas = TOML.parsefile(joinpath(pkgdir(FGA), "..", "..", "schemas", "catalog.toml"))["schemas"]
non_f32 = sort!([getproperty(FGA, Symbol(s["constant"])) for s in schemas if s["element_type"] != "Float32"])
rust_schema_file = joinpath(@__DIR__, "..", "..", "crates", "filtergraph-algorithms", "src", "schemas", "non_f32.txt")
readlines(rust_schema_file) == non_f32 || error("Update $rust_schema_file to match the shared non-Float32 schema IDs:\n", join(non_f32, '\n'))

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

include("ml_llowfs_topology.jl")
include("reconstructor_storage.jl")
include("incremental_dense_reconstruction.jl")
include("pdm_sparse_feedback.jl")
include("chopped_detector_difference.jl")
include("physical_mirror_port_schemas.jl")
catalog = Dict(entry.label => describe(entry) for entry in FGA.algorithm_catalog())
catalog["ml_llowfs_topology"] = ml_llowfs_topology_results(joinpath(@__DIR__, "ml_llowfs_topology.toml"))
catalog["reconstructor_storage"] = reconstructor_storage_results(joinpath(@__DIR__, "reconstructor_storage.toml"))
catalog["incremental_dense_reconstruction"] = incremental_dense_reconstruction_results(
    TOML.parsefile(joinpath(@__DIR__, "incremental_dense_reconstruction.toml")),
    TOML.parsefile(joinpath(@__DIR__, "reconstructor_storage.toml")))
catalog["reconstructor_storage"]["pupil"] = pupil_reconstructor_storage_results(
    TOML.parsefile(joinpath(@__DIR__, "pupil_reconstructor_storage.toml")))
catalog["pdm_sparse_feedback"] = pdm_sparse_feedback_results(
    TOML.parsefile(joinpath(@__DIR__, "pdm_sparse_feedback.toml")))
catalog["chopped_detector_difference"] = chopped_detector_results(
    TOML.parsefile(joinpath(@__DIR__, "chopped_detector_difference.toml")))
catalog["physical_mirror_port_schemas"] = physical_mirror_port_schema_results(
    TOML.parsefile(joinpath(@__DIR__, "physical_mirror_port_schemas.toml")))
TOML.print(stdout, catalog)
