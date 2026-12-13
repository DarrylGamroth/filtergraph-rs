#!/usr/bin/env python3
"""Compare deployed Rust scientific declarations with a JuliaFilterGraph checkout."""

import argparse
import json
from math import isclose, isnan
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import tomllib

from test_fgn_declaration import production_declarations


# These are different operations or backend capabilities. An entry becoming
# shared must be reviewed just like a newly introduced difference.
RUST_ONLY = {"ndarray-copy-f32", "vector-conditioning-f32"}
JULIA_ONLY = {"welch-psd-f32"}

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def rust_catalog(blas):
    selected = production_declarations(ROOT)
    with tempfile.TemporaryDirectory() as directory:
        project = Path(directory)
        (project / "src").mkdir()
        algorithms = json.dumps(str(ROOT / "crates/filtergraph-algorithms"))
        default_features = "true" if blas else "false"
        blas_path = json.dumps(str(ROOT / "crates/filtergraph-blas"))
        blas_dependency = f"filtergraph-blas = {{path = {blas_path}}}\n" if blas else ""
        (project / "Cargo.toml").write_text(
            '[package]\nname = "catalog-check"\nversion = "0.0.0"\nedition = "2024"\n'
            f'[dependencies]\nfiltergraph-algorithms = {{path = {algorithms}, default-features = {default_features}}}\n'
            'serde_json = "1"\ntoml = "1"\n'
            + blas_dependency
        )
        shutil.copyfile(ROOT / "Cargo.lock", project / "Cargo.lock")
        source = (HERE / "catalog/rust.rs").read_text()
        fixtures = (
            "ml_llowfs_topology", "reconstructor_storage", "incremental_dense_reconstruction",
            "pdm_sparse_feedback", "chopped_detector_difference", "physical_mirror_port_schemas",
        )
        for fixture in fixtures:
            for extension in ("rs", "toml"):
                name = f"{fixture}.{extension}"
                shutil.copyfile(HERE / "catalog" / name, project / "src" / name)
        name = "pupil_reconstructor_storage.toml"
        shutil.copyfile(HERE / "catalog" / name, project / "src" / name)
        # Use the compiler-reported label for every type selected by the bundle.
        calls = [f'({name}::NAME, describe::<{name}>()),' for name in selected]
        float_mode = "filtergraph_blas::sgemv_default_float_mode()" if blas else "false"
        fixture_calls = [
            f"{fixture}::run({float_mode if fixture == 'pdm_sparse_feedback' else ''})"
            for fixture in fixtures
        ]
        source += "\n" + "\n".join(f"mod {fixture};" for fixture in fixtures)
        source += (
            "\nfn main() { let rows = vec![\n"
            + "\n".join(calls)
            + '\n]; println!("{}", json!([rows, '
            + ", ".join(fixture_calls)
            + "])); }\n"
        )
        (project / "src/main.rs").write_text(source)
        rows, *results = json.loads(subprocess.check_output(
            ["cargo", "run", "--quiet", "--manifest-path", str(project / "Cargo.toml")], cwd=ROOT))
    entries = dict(rows)
    if len(rows) != len(entries):
        raise ValueError("duplicate Rust graph label")
    return entries, *results


def compare_ml_llowfs_topology(rust, julia):
    if rust["formats"] != julia["formats"]:
        raise SystemExit(
            f"ML LLOWFS topology formats: {rust['formats']!r} (expected {julia['formats']!r})"
        )
    actual, expected = rust["outputs"], julia["outputs"]
    if actual.keys() != expected.keys():
        raise SystemExit(f"ML LLOWFS topology cases: {sorted(actual)} (expected {sorted(expected)})")
    for case, reference in expected.items():
        modes = actual[case]
        if len(modes) != len(reference) or not all(
            isclose(a, b, rel_tol=2e-5, abs_tol=2e-6) for a, b in zip(modes, reference)
        ):
            raise SystemExit(f"ML LLOWFS topology {case}: {modes!r} (expected {reference!r})")
    print(f"ML LLOWFS asymmetric topology matches SimpleChains for {len(expected)} publications")


def compare_reconstructor_outputs(language, label, mode, outputs, fixture):
    reference = fixture["fp16" if mode == "fp16" else "fp32"]
    expected = {
        **reference,
        "without-initial-reconstructor": [0.0] * len(reference["initial"]),
        "after-rejected-replacement": reference["replacement"],
    }
    if "small_input_scale" in fixture:
        for case, values in reference.items():
            expected[f"{case}-small"] = [value * fixture["small_input_scale"] for value in values]
    if outputs.keys() != expected.keys():
        raise SystemExit(
            f"{language} {label} {mode} cases: {sorted(outputs)!r} (expected {sorted(expected)!r})"
        )
    for case, values in expected.items():
        if outputs[case] != values:
            raise SystemExit(
                f"{language} {label} {mode} {case}: {outputs[case]!r} (expected {values!r})"
            )


def compare_reconstructor_storage(rust, julia):
    fixture = tomllib.loads((HERE / "catalog/reconstructor_storage.toml").read_text())
    pupil = tomllib.loads((HERE / "catalog/pupil_reconstructor_storage.toml").read_text())
    labels = {"scc-reconstructor-f32", "shwfs-reconstructor-f32"}
    for language, results in (("Rust", rust), ("Julia", julia)):
        for mode in ("default", "fp32", "fp16"):
            if results[mode].keys() != labels:
                raise SystemExit(f"{language} {mode} reconstructor labels: {sorted(results[mode])!r}")
            for label, outputs in results[mode].items():
                compare_reconstructor_outputs(language, label, mode, outputs, fixture)
        for mode in ("default", "fp32", "fp16", "fp32-row-major"):
            compare_reconstructor_outputs(
                language, "pwfs-pupil-reconstructor-f32", mode, results["pupil"][mode], pupil
            )
        for storage in ("structured-fp32", "bf16"):
            if results[f"reject-{storage}"] is not True:
                raise SystemExit(f"{language} accepted unsupported reconstructor storage {storage!r}")
            if results["pupil"][f"reject-{storage}"] is not True:
                raise SystemExit(f"{language} accepted unsupported pupil reconstructor storage {storage!r}")
    print("SCC, Shack-Hartmann and pyramid pupil reconstruction match their coefficient storage oracles")


def compare_incremental_dense_reconstruction(rust, julia):
    trace = tomllib.loads((HERE / "catalog/incremental_dense_reconstruction.toml").read_text())
    dense = tomllib.loads((HERE / "catalog/reconstructor_storage.toml").read_text())
    for mode in ("default", "fp32", "fp16"):
        oracle = dense["fp32" if mode == "default" else mode]
        output = [71.0, 72.0, 73.0]
        for step in trace["steps"]:
            status = step.get("action", step.get("failure", "deferred"))
            if "publish" in step:
                output = oracle[step["publish"]]
                status = "published-discontinuous" if step.get("discontinuity") else "published"
            expected = {"status": status, "output": output}
            for language, results in (("Rust", rust), ("Julia", julia)):
                actual = results[mode][step["name"]]
                if actual != expected:
                    raise SystemExit(
                        f"{language} indexed reconstruction {mode} {step['name']}: "
                        f"{actual!r} (expected {expected!r})"
                    )
    print("Indexed dense reconstruction matches the FP32 and scaled FP16 publication traces")


def compare_pdm_feedback_rounding(rust, julia, oracle, rust_float_mode):
    def bits(values):
        return [struct.pack("!f", value) for value in values]

    reference = julia["dense"]["rounding"]
    for language, results in (("Rust", rust), ("Julia", julia)):
        dense = bits(results["dense"]["rounding"])
        sparse = bits(results["sparse"]["rounding"])
        if bits(results["default"]["rounding"]) != dense:
            raise SystemExit(f"{language} omitted sparse feedback differs from explicit dense execution")
        admitted = language == "Julia" or rust_float_mode
        if sparse != (bits(oracle) if admitted else dense):
            expected = "ordered Float32 FMA" if admitted else "dense execution"
            raise SystemExit(f"{language} uneven sparse feedback differs from {expected}")
        for mode in ("dense", "sparse"):
            values = results[mode]["rounding"]
            if len(values) != len(reference) or not all(
                abs(value - expected) <= 1e-11 + 2e-4 * abs(expected)
                for value, expected in zip(values, reference)
            ):
                raise SystemExit(f"{language} uneven {mode} feedback differs from Julia dense execution")
        differences = sum(a != b for a, b in zip(sparse, dense))
        print(f"{language} uneven feedback differs from local dense in {differences}/{len(dense)} sampled rows")


def compare_pdm_sparse_feedback(rust, julia):
    oracle = julia.pop("rounding-oracle")
    rust_float_mode = rust.pop("rounding-float-mode")
    fixture = tomllib.loads((HERE / "catalog/pdm_sparse_feedback.toml").read_text())
    outputs = {}
    for frame in fixture["frames"]:
        includes_first = int(frame["start"] == 0 and frame["count"] > 0)
        outputs[frame["name"]] = [
            frame["weight"] * (first * includes_first + coefficient * (frame["count"] - includes_first))
            for first, coefficient in zip(fixture["first_column"], fixture["coefficients"], strict=True)
        ]
    one_feedback = next(frame["weight"] for frame in fixture["frames"] if frame["name"] == "one")
    outputs.update({
        "without-calibration": [0.0],
        "nonidentity-pdm": [value * fixture["pdm_scale"] for value in outputs["one"]],
        "replacement": [value * fixture["replacement_scale"] for value in outputs["one"]],
        "row-selection": [one_feedback * fixture["pdm_scale"]],
    })
    fallback = {
        frame["name"] for frame in fixture["frames"] if not frame["admitted"]
    } | {"nonidentity-pdm", "row-selection"}
    for language, results in (("Rust", rust), ("Julia", julia)):
        if results.keys() != {"default", "dense", "sparse"}:
            raise SystemExit(f"{language} PDM feedback modes: {sorted(results)}")
        for mode, cases in results.items():
            if cases.keys() != outputs.keys() | {"rounding"}:
                raise SystemExit(f"{language} PDM feedback {mode} cases: {sorted(cases)}")
            for case, pattern in outputs.items():
                values = cases[case]
                if len(values) != fixture["extent"] or not all(
                    isclose(value, pattern[row % len(pattern)], rel_tol=2e-7, abs_tol=0.0)
                    for row, value in enumerate(values)
                ):
                    raise SystemExit(f"{language} PDM feedback {mode} {case} differs from its projection oracle")
                if (mode == "default" or (mode == "sparse" and case in fallback)) and values != results["dense"][case]:
                    raise SystemExit(f"{language} PDM feedback {mode} {case} differs from dense execution")
    compare_pdm_feedback_rounding(rust, julia, oracle, rust_float_mode)
    print("PDM feedback matches its projection oracle through sparse admission, dense fallback, and calibration changes")


def compare_chopped_detector_difference(rust, julia):
    fixture = tomllib.loads((HERE / "catalog/chopped_detector_difference.toml").read_text())
    config = fixture["configuration"]
    formats = [
        {"shape": config["image_size"], "schema": config["input_schema"]},
        {"shape": config["image_size"], "schema": "pipewireao/scc-chopped-image-difference-f32/1"},
        {"shape": [1], "schema": "pipewireao/scc-chopped-difference-status-u8/1"},
    ]
    required = ["acquisition_identity", "exposure_duration_nanoseconds", "chopped_image_kind"]
    rows, columns = config["image_size"]
    pixels, status = [[99] * columns for _ in range(rows)], 99
    expected = {}
    for step in fixture["trace"]["steps"]:
        outcome = step.get("action", step.get("failure", "published"))
        if outcome == "published":
            output = step["output"]
            pixels = [
                ["nan" if isnan(pixel) else struct.unpack("!f", struct.pack("!f", pixel))[0]
                 for pixel in row]
                for row in fixture["outputs"][output]
            ]
            status = int(output != "priming")
        expected[step["name"]] = {"outcome": outcome, "pair_status": status, "difference": pixels}
    for language, results in (("Rust", rust), ("Julia", julia)):
        for field, reference in (("formats", formats), ("required_metadata", required)):
            if results[field] != reference:
                raise SystemExit(
                    f"{language} chopped detector {field}: {results[field]!r} (expected {reference!r})"
                )
        steps = results["steps"]
        if steps.keys() != expected.keys():
            raise SystemExit(f"{language} chopped detector steps: {sorted(steps)} (expected {sorted(expected)})")
        for name, reference in expected.items():
            if steps[name] != reference:
                raise SystemExit(f"{language} chopped detector {name}: {steps[name]!r} (expected {reference!r})")
    print(f"Chopped detector difference matches the full-image oracle through {len(expected)} steps")


def compare(rust, julia):
    problems = []

    def check(context, actual, expected):
        if actual != expected:
            problems.append(f"{context}: {actual!r} (expected {expected!r})")

    check("Rust-only scientific declarations", rust.keys() - julia.keys(), RUST_ONLY)
    check("Julia-only scientific declarations", julia.keys() - rust.keys(), JULIA_ONLY)
    shared = sorted(rust.keys() & julia.keys())
    port_count = 0
    field_count = 0
    for label in shared:
        r, j = rust[label], julia[label]
        check(f"{label} runtime properties", r["runtime_properties"], j["runtime_properties"])
        check(f"{label} ordered ports", r["ports"], j["ports"])
        port_count += len(r["ports"])
        rf = {f["name"]: f for f in r["fields"]}
        jf = {f["name"]: f for f in j["fields"]}
        check(f"{label} Rust-only fields", rf.keys() - jf.keys(), set())
        julia_only = jf.keys() - rf.keys()
        if label == "frame-delay-f32" and "metadata_mode" in julia_only:
            # Omission selects the tick-aligned behavior shared by both backends.
            check(f"{label}.metadata_mode", jf["metadata_mode"], {
                "name": "metadata_mode", "required": False, "rebuild": False, "default": "tick-aligned",
            })
            julia_only.remove("metadata_mode")
        check(f"{label} Julia-only fields", julia_only, set())
        common = rf.keys() & jf.keys()
        check(f"{label} field order", [n for n in rf if n in common], [n for n in jf if n in common])
        field_count += len(common)
        for name in sorted(common):
            a, b = rf[name].copy(), jf[name].copy()
            if label == "ml-llowfs-f32" and name in ("modes_schema", "parameters_schema"):
                # Rust also decodes the original preset with its implicit schemas.
                # A model topology in either language requires both explicit bindings.
                check(f"{label}.{name} preset omission", (a.pop("required"), b.pop("required")), (False, True))
            check(f"{label}.{name}", a, b)
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"{len(shared)} shared labels, {port_count} ordered ports, {field_count} common configuration fields")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("julia_repo", type=Path, help="JuliaFilterGraph checkout")
    parser.add_argument("--project", type=Path, help="instantiated Julia environment that loads this checkout")
    parser.add_argument("--blas", action="store_true", help="run the Rust fixtures with the default OpenBLAS backend")
    args = parser.parse_args()
    package = args.julia_repo.resolve() / "julia/FilterGraphAlgorithms"
    command = ["julia", "--startup-file=no", f"--project={args.project or package}",
               str(HERE / "catalog/julia.jl"), str(package)]
    catalog = tomllib.loads(subprocess.check_output(command, text=True))
    (rust, rust_topology, rust_reconstructors, rust_incremental, rust_feedback,
     rust_chop, rust_mirror_schemas) = rust_catalog(args.blas)
    julia_topology = catalog.pop("ml_llowfs_topology")
    julia_reconstructors = catalog.pop("reconstructor_storage")
    julia_incremental = catalog.pop("incremental_dense_reconstruction")
    julia_feedback = catalog.pop("pdm_sparse_feedback")
    julia_chop = catalog.pop("chopped_detector_difference")
    julia_mirror_schemas = catalog.pop("physical_mirror_port_schemas")
    compare_incremental_dense_reconstruction(rust_incremental, julia_incremental)
    compare_reconstructor_storage(rust_reconstructors, julia_reconstructors)
    compare(rust, catalog)
    compare_ml_llowfs_topology(rust_topology, julia_topology)
    compare_pdm_sparse_feedback(rust_feedback, julia_feedback)
    compare_chopped_detector_difference(rust_chop, julia_chop)
    for name in sorted(rust_mirror_schemas.keys() | julia_mirror_schemas.keys()):
        actual, expected = rust_mirror_schemas.get(name), julia_mirror_schemas.get(name)
        if actual != expected:
            raise SystemExit(f"Physical mirror ports and flat compensation ({name}): {actual!r} (expected {expected!r})")
    print(f"Physical mirror port schemas and flat compensation match for {len(rust_mirror_schemas)} configurations")


if __name__ == "__main__":
    main()
