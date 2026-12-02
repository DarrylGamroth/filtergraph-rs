#!/usr/bin/env python3
"""Compare deployed Rust scientific declarations with a JuliaFilterGraph checkout."""

import argparse
import json
from math import isclose
from pathlib import Path
import shutil
import subprocess
import tempfile
import tomllib

from test_fgn_declaration import production_declarations


# These are different operations or backend capabilities. An entry becoming
# shared must be reviewed just like a newly introduced difference.
RUST_ONLY = {"ndarray-copy-f32", "vector-conditioning-f32"}
JULIA_ONLY = {"chopped-detector-difference-f32"}
JULIA_FIELDS = {
    "pwfs-pupil-reconstructor-f32": {"coefficient_storage"},
    "pdm-feedback-to-vdm-f32": {"sparse_feedback"},
}

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def rust_catalog():
    selected = production_declarations(ROOT)
    with tempfile.TemporaryDirectory() as directory:
        project = Path(directory)
        (project / "src").mkdir()
        algorithms = json.dumps(str(ROOT / "crates/filtergraph-algorithms"))
        (project / "Cargo.toml").write_text(
            '[package]\nname = "catalog-check"\nversion = "0.0.0"\nedition = "2024"\n'
            f'[dependencies]\nfiltergraph-algorithms = {{path = {algorithms}, default-features = false}}\n'
            'serde_json = "1"\ntoml = "1"\n'
        )
        shutil.copyfile(ROOT / "Cargo.lock", project / "Cargo.lock")
        source = (HERE / "catalog/rust.rs").read_text()
        fixtures = ("ml_llowfs_topology", "reconstructor_storage", "incremental_dense_reconstruction")
        for fixture in fixtures:
            for extension in ("rs", "toml"):
                name = f"{fixture}.{extension}"
                shutil.copyfile(HERE / "catalog" / name, project / "src" / name)
        # Use the compiler-reported label for every type selected by the bundle.
        calls = [f'({name}::NAME, describe::<{name}>()),' for name in selected]
        source += "\n" + "\n".join(f"mod {fixture};" for fixture in fixtures)
        source += (
            "\nfn main() { let rows = vec![\n"
            + "\n".join(calls)
            + '\n]; println!("{}", json!([rows, '
            + ", ".join(f"{fixture}::run()" for fixture in fixtures)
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


def compare_reconstructor_storage(rust, julia):
    fixture = tomllib.loads((HERE / "catalog/reconstructor_storage.toml").read_text())
    labels = {"scc-reconstructor-f32", "shwfs-reconstructor-f32"}
    for language, results in (("Rust", rust), ("Julia", julia)):
        for mode in ("default", "fp32", "fp16"):
            if results[mode].keys() != labels:
                raise SystemExit(f"{language} {mode} reconstructor labels: {sorted(results[mode])!r}")
            reference = fixture["fp32" if mode == "default" else mode]
            expected = {
                **reference,
                "without-initial-reconstructor": [0.0] * len(reference["initial"]),
                "after-rejected-replacement": reference["replacement"],
            }
            for label, outputs in results[mode].items():
                for case, values in expected.items():
                    if outputs[case] != values:
                        raise SystemExit(
                            f"{language} {label} {mode} {case}: "
                            f"{outputs[case]!r} (expected {values!r})"
                        )
        for storage in ("structured-fp32", "bf16"):
            if results[f"reject-{storage}"] is not True:
                raise SystemExit(f"{language} accepted unsupported reconstructor storage {storage!r}")
    print("SCC and Shack-Hartmann reconstruction match the FP32 and scaled FP16 oracles")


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


def compare(rust, julia):
    problems = []

    def check(context, actual, expected):
        if actual != expected:
            problems.append(f"{context}: {actual!r} (expected {expected!r})")

    check("Rust-only scientific declarations", rust.keys() - julia.keys(), RUST_ONLY)
    check("Julia-only scientific declarations", julia.keys() - rust.keys(), JULIA_ONLY)
    shared = sorted(rust.keys() & julia.keys())
    check("field exceptions for missing declarations", JULIA_FIELDS.keys() - set(shared), set())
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
        check(f"{label} Julia-only fields", jf.keys() - rf.keys(), JULIA_FIELDS.get(label, set()))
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
    args = parser.parse_args()
    package = args.julia_repo.resolve() / "julia/FilterGraphAlgorithms"
    command = ["julia", "--startup-file=no", f"--project={args.project or package}",
               str(HERE / "catalog/julia.jl"), str(package)]
    catalog = tomllib.loads(subprocess.check_output(command, text=True))
    rust, rust_topology, rust_reconstructors, rust_incremental = rust_catalog()
    julia_topology = catalog.pop("ml_llowfs_topology")
    julia_reconstructors = catalog.pop("reconstructor_storage")
    julia_incremental = catalog.pop("incremental_dense_reconstruction")
    compare_incremental_dense_reconstruction(rust_incremental, julia_incremental)
    compare_reconstructor_storage(rust_reconstructors, julia_reconstructors)
    compare(rust, catalog)
    compare_ml_llowfs_topology(rust_topology, julia_topology)


if __name__ == "__main__":
    main()
