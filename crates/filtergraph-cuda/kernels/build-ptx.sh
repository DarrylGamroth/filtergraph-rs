#!/bin/sh
set -eu

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: $0 BUILD_DIRECTORY [OUTPUT_PTX]" >&2
    exit 2
fi

kernel_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$1"
build_dir=$(CDPATH='' cd -- "$1" && pwd)
output=${2:-$kernel_dir/filtergraph.ptx}
toolchain=1.99.1
revision=acce4737795773a89c2fb8d6e737566f4bfcdede
checkout=$build_dir/nvidia

export TMPDIR="$build_dir/tmp"
export RUSTUP_HOME="$build_dir/rustup"
export RUSTC_BOOTSTRAP=1
export CARGO_NET_GIT_FETCH_WITH_CLI=true
mkdir -p -- "$TMPDIR"
rustup toolchain install "$toolchain" --profile minimal --component rustc-dev,llvm-tools

if [ ! -e "$checkout" ]; then
    git init -q "$checkout"
    git -C "$checkout" fetch --depth=1 https://github.com/NVIDIA/cuda-rust.git "$revision"
    git -C "$checkout" checkout --detach "$revision"
fi
if [ "$(git -C "$checkout" rev-parse HEAD)" != "$revision" ] ||
   [ -n "$(git -C "$checkout" status --porcelain)" ]; then
    echo "Expected a clean checkout of NVIDIA/cuda-rust at $revision in $checkout" >&2
    exit 1
fi

(
    cd -- "$checkout/cuda-oxide/crates/rustc-codegen-cuda"
    CARGO_TARGET_DIR="$build_dir/compiler-target" cargo +"$toolchain" build --locked
)

export CUDA_OXIDE_DEVICE_BACKEND=native
export CUDA_OXIDE_TARGET=sm_75
export CUDA_OXIDE_NO_FMA=1
# Cargo does not track the PTX side output. Reuse the compiler, but build
# the device crate in fresh storage so this invocation must emit the PTX.
generation=$(mktemp -d "$build_dir/kernel.XXXXXXXX")
trap 'rm -rf -- "$generation"' EXIT
export CUDA_OXIDE_PTX_DIR="$generation/ptx"
mkdir -- "$CUDA_OXIDE_PTX_DIR"
target_libdir=$(rustc +"$toolchain" --print target-libdir)
export CUDA_OXIDE_LLC="$(dirname -- "$target_libdir")/bin/llc"
CARGO_TARGET_DIR="$generation/target" cargo +"$toolchain" rustc \
    --release --locked --manifest-path "$kernel_dir/Cargo.toml" -- \
    "-Zcodegen-backend=$build_dir/compiler-target/debug/librustc_codegen_cuda.so" \
    -Zmir-enable-passes=-JumpThreading -Zalways-encode-mir -Csymbol-mangling-version=v0

cp -- "$CUDA_OXIDE_PTX_DIR/filtergraph_kernels.ptx" "$output"
sha256sum -- "$output"
