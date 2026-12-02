#!/usr/bin/env python3
"""Compare deployed Rust scientific declarations with a JuliaFilterGraph checkout."""

import argparse
import json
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
    "incremental-dense-reconstructor-f32": {"coefficient_storage"},
    "pwfs-pupil-reconstructor-f32": {"coefficient_storage"},
    "shwfs-reconstructor-f32": {"coefficient_storage"},
    "scc-reconstructor-f32": {"coefficient_storage"},
    "pdm-feedback-to-vdm-f32": {"sparse_feedback"},
    "ml-llowfs-f32": {"modes_schema", "parameters_schema"},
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
            'serde_json = "1"\n'
        )
        shutil.copyfile(ROOT / "Cargo.lock", project / "Cargo.lock")
        source = (HERE / "catalog/rust.rs").read_text()
        # Use the compiler-reported label for every type selected by the bundle.
        calls = [f'({name}::NAME, describe::<{name}>()),' for name in selected]
        source += '\nfn main() { let rows = vec![\n' + '\n'.join(calls) + '\n]; println!("{}", json!(rows)); }\n'
        (project / "src/main.rs").write_text(source)
        rows = json.loads(subprocess.check_output(
            ["cargo", "run", "--quiet", "--manifest-path", str(project / "Cargo.toml")], cwd=ROOT))
    entries = dict(rows)
    if len(rows) != len(entries):
        raise ValueError("duplicate Rust graph label")
    return entries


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
            if (label, name) == ("ml-llowfs-f32", "model"):
                # Fixed preset in Rust; Julia's model topology determines port extents.
                check(f"{label} model lifecycle", (a.pop("rebuild"), b.pop("rebuild")), (False, True))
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
    compare(rust_catalog(), catalog)


if __name__ == "__main__":
    main()
