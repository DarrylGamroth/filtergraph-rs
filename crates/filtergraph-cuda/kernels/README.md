# FilterGraph CUDA kernels

This standalone Rust crate builds the detector and pyramid kernels with the
native CUDA Oxide codegen backend from [NVIDIA/cuda-rust] at revision
`acce4737795773a89c2fb8d6e737566f4bfcdede`. The recipe uses Rust 1.99.1 and
its LLVM tools to emit PTX ISA 7.0 for `sm_75`. The pinned backend requires
`sm_75` for the normalization kernel's explicit round-to-nearest division.

On Linux with Git, Rustup and a native linker, run this from the repository
root to regenerate the embedded `filtergraph.ptx`.

```sh
sh crates/filtergraph-cuda/kernels/build-ptx.sh /var/tmp/filtergraph-oxide
```

The build needs network access to fetch the locked dependencies and toolchain
on first use. The build directory holds the compiler checkout, isolated Rust
toolchain and intermediate artifacts. Cargo uses its usual package cache. PTX
generation does not require a CUDA toolkit or a GPU.

To verify the embedded artifact without modifying it, build to a separate
path and compare it byte for byte.

```sh
sh crates/filtergraph-cuda/kernels/build-ptx.sh /var/tmp/filtergraph-oxide \
    /var/tmp/filtergraph-oxide/filtergraph.ptx
cmp crates/filtergraph-cuda/kernels/filtergraph.ptx /var/tmp/filtergraph-oxide/filtergraph.ptx
```

Device addresses cross the launch boundary as 64-bit scalars. The
`pyramid_pupil_flux` entry also takes the four pupil origins as separate
64-bit scalars in pupil order. It uses 2,048 bytes of dynamic shared memory
per 256-thread block. The compiler prints a reminder to supply that allocation
when building the kernel.

[NVIDIA/cuda-rust]: https://github.com/NVIDIA/cuda-rust/tree/acce4737795773a89c2fb8d6e737566f4bfcdede/cuda-oxide
