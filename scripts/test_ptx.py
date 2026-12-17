"""Check the CUDA build script using a real PTX file and no network or GPU."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
PIN = ROOT / "crates/filtergraph-cuda/kernels/filtergraph.ptx.sha256"


def check(cache, *, override=None, error=None):
    env = dict(os.environ, CARGO_NET_OFFLINE="true", FILTERGRAPH_PTX_CACHE=str(cache))
    env.pop("FILTERGRAPH_PTX", None)
    if override is not None:
        env["FILTERGRAPH_PTX"] = str(override)
    result = subprocess.run(
        ["cargo", "check", "--locked", "--offline", "-p", "filtergraph-cuda", "--features", "cuda"],
        cwd=ROOT, env=env, capture_output=True, text=True,
    )
    if error is None:
        if result.returncode:
            raise RuntimeError(result.stderr)
    elif result.returncode == 0 or error not in result.stderr:
        raise RuntimeError(f"expected build failure containing {error!r}\n{result.stderr}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ptx", type=Path)
    source = parser.parse_args().ptx.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        cache = Path(tmp)
        entry = cache / (PIN.read_text().split()[0] + ".ptx")
        check(cache, override=source)
        check(cache, error="PTX cache miss in offline mode")
        entry.write_bytes(source.read_bytes())
        check(cache)
        entry.write_bytes(b"corrupt")
        check(cache, error="PTX checksum mismatch")
        entry.write_bytes(source.read_bytes())
        check(cache, override=cache / "missing.ptx", error="cannot read")
        bad = cache / "override.ptx"
        bad.write_bytes(b"corrupt")
        check(cache, override=bad, error="PTX checksum mismatch")
        check(cache)  # A valid cache must work again after a failed build.


if __name__ == "__main__":
    main()
