"""Render the CPU declaration catalog as a checked Markdown reference."""

import argparse
import json
import re
import tomllib

from check_julia_catalog import ROOT, rust_catalog


DESTINATION = ROOT / "docs/algorithm-reference.md"
INTRODUCTION = """\
# Algorithm configuration and ports

Every entry describes one declaration. Follow the source link for the scientific
contract and preparation checks. The prepared instance determines dimensions
and schema IDs that depend on geometry, calibration or the model. A catalog
entry alone does not establish backend or transport support.

Fields marked **required** have no default. A construction field is supplied
when creating the node. A rebuild field affects graph construction. Neither
is a streaming update. Parameter inputs carry sparse updates separately from
sample inputs. Runtime properties are listed independently of parameters.

Ports appear in declaration order. Metadata names the source input where one
is declared. Conditional outputs may be absent on a successful step, for
example while assembling a frame. Check processing status and publication
before reading a buffer. A failed call may already have written diagnostics.
A published validity flag can also indicate an unusable measurement.

Regenerate with `python3 scripts/generate_algorithm_reference.py` from the repository root.
Pass `--check` to verify this file.

"""


def sources():
    paths = {}
    pattern = re.compile(
        r'pub (\w+)\s*\{\s*label\s*=\s*"([^"]+)";\s*'
        r'(?:///[^\n]*\n\s*)+configuration\s+(\w+)'
    )
    for path in (ROOT / "crates/filtergraph-algorithms/src").rglob("*.rs"):
        for name, label, config in pattern.findall(path.read_text()):
            paths[label] = (name, config, path.relative_to(ROOT).as_posix())
    return paths


def render(catalog):
    paths = sources()
    lines = [INTRODUCTION.rstrip(), ""]
    families = tomllib.loads(DESTINATION.with_name("algorithm-families.toml").read_text())["family"]
    labels = [label for family in families for label in family["labels"]]
    if sorted(labels) != sorted(catalog):
        raise ValueError("Each catalog label must appear in exactly one algorithm family")
    for family in families:
        lines.extend([f"### {family['name']}", "", family["guide"], ""])
        lines.extend(f"- [{label}](#{label})" for label in family["labels"])
        lines.append("")
    lines.pop()
    for label, entry in sorted(catalog.items()):
        if label not in paths:
            raise ValueError(f"Missing documented configuration for {label}")
        name, config, path = paths[label]
        properties = "yes" if entry["runtime_properties"] else "no"
        lines.extend([
            "", f"## {label}", "",
            f"[`{name}`](../{path}) · `{config}` · Runtime properties — {properties}",
            "", "| Field | Default | Update |", "|---|---|---|",
        ])
        for field in entry["fields"]:
            policy = "rebuild" if field["rebuild"] else "construction"
            value = "**required**"
            if not field["required"]:
                value = f"`{json.dumps(field.get('default'))}`"
            lines.append(f"| `{field['name']}` | {value} | {policy} |")
        lines.extend(["", "| Port | Role | Element | Metadata | Conditional |", "|---|---|---|---|---|"])
        for port in entry["ports"]:
            role = "input" if port["input"] else "output"
            if port["parameter"]:
                role = "parameter " + role
            source = port["metadata_from"] or "—"
            conditional = "yes" if port["conditional"] else "no"
            lines.append(f"| `{port['name']}` | {role} | {port['type']} | {source} | {conditional} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    reference = render(rust_catalog(False)[0])
    if args.check:
        if reference != DESTINATION.read_text():
            raise SystemExit("Regenerate the algorithm reference")
    else:
        DESTINATION.write_text(reference)
