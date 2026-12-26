# Third-party notices for FilterGraph

The FGN adapter represents the PipeWireAO 5.x FGN ABI 9 declarations in
`spa/filter-graph/ndarray-plugin.h` and `spa/filter-graph/ndarray-executor.h`.
Those headers carry Copyright © 2026 PipeWireAO contributors and are
licensed under MIT. The upstream license is included in
[PipeWireAO/COPYING](third-party-licenses/PipeWireAO/COPYING). The Rust adapter
and its C tests use these interfaces. The bundle does not ship the native host.

Earlier published headers for attribution only · [ABI 8 header](https://github.com/DarrylGamroth/PipeWireAO/blob/v4.0.11/spa/include/spa/filter-graph/ndarray-plugin.h) · [Executor header](https://github.com/DarrylGamroth/PipeWireAO/blob/v4.0.11/spa/include/spa/filter-graph/ndarray-executor.h)

The default shared library statically includes OpenBLAS 0.3.32 and Rust
libraries. Keep this file and the accompanying `third-party-licenses/` directory
with a binary distribution. The installer stages them under
`share/doc/filtergraph-rs/` alongside the separately installed library.

OpenBLAS copyright, conditions and disclaimer are reproduced verbatim in
`third-party-licenses/OpenBLAS-0.3.32/LICENSE`; bundled reference BLAS, LAPACK
and related notices are included in the same directory. The binary installer
copies Rust's `COPYRIGHT-library.html` and `licenses/` from the matching
compiler toolchain into `third-party-licenses/rust-<release>/`.

The following resolved normal dependency closure includes procedural macros
used during compilation. Files are copied verbatim from the locked crate
sources. This inventory does not grant a license for filtergraph-rs itself.

| Crate | Version | Declared license | Included notice files |
|---|---|---|---|
| cblas | 0.5.0 | Apache-2.0 OR MIT | LICENSE.md |
| cblas-sys | 0.2.0 | Apache-2.0 OR MIT | LICENSE.md |
| cfg-if | 1.0.5 | MIT OR Apache-2.0 | LICENSE-APACHE,LICENSE-MIT |
| half | 2.7.1 | MIT OR Apache-2.0 | LICENSE-APACHE,LICENSE-MIT |
| itoa | 1.0.18 | MIT OR Apache-2.0 | LICENSE-APACHE,LICENSE-MIT |
| libc | 0.2.191 | MIT OR Apache-2.0 | LICENSE-APACHE,LICENSE-MIT |
| libm | 0.2.16 | MIT | LICENSE.txt |
| memchr | 2.8.3 | Unlicense OR MIT | COPYING,LICENSE-MIT |
| num-complex | 0.4.6 | MIT OR Apache-2.0 | LICENSE-APACHE,LICENSE-MIT |
| num-traits | 0.2.19 | MIT OR Apache-2.0 | LICENSE-APACHE,LICENSE-MIT |
| openblas-src | 0.10.16 | Apache-2.0/MIT | LICENSE.md |
| proc-macro2 | 1.0.107 | MIT OR Apache-2.0 | LICENSE-APACHE,LICENSE-MIT |
| quote | 1.0.47 | MIT OR Apache-2.0 | LICENSE-APACHE,LICENSE-MIT |
| serde | 1.0.229 | MIT OR Apache-2.0 | LICENSE-APACHE,LICENSE-MIT |
| serde_core | 1.0.229 | MIT OR Apache-2.0 | LICENSE-APACHE,LICENSE-MIT |
| serde_derive | 1.0.229 | MIT OR Apache-2.0 | LICENSE-APACHE,LICENSE-MIT |
| serde_json | 1.0.151 | MIT OR Apache-2.0 | LICENSE-APACHE,LICENSE-MIT |
| syn | 2.0.119 | MIT OR Apache-2.0 | LICENSE-APACHE,LICENSE-MIT |
| syn | 3.0.3 | MIT OR Apache-2.0 | LICENSE-APACHE,LICENSE-MIT |
| unicode-ident | 1.0.24 | (MIT OR Apache-2.0) AND Unicode-3.0 | LICENSE-APACHE,LICENSE-MIT,LICENSE-UNICODE |
| zerocopy | 0.8.63 | BSD-2-Clause OR Apache-2.0 OR MIT | LICENSE-APACHE,LICENSE-BSD,LICENSE-MIT |
| zerocopy-derive | 0.8.63 | BSD-2-Clause OR Apache-2.0 OR MIT | LICENSE-APACHE,LICENSE-BSD,LICENSE-MIT |
| zmij | 1.0.23 | MIT | LICENSE-MIT |

The openblas-src crate omits its workspace license from the registry archive;
its notice is copied from [the exact packaged Git revision](https://github.com/blas-lapack-rs/openblas-src/blob/98ff41d8b2dd8f881517a2c25c8db19a0ab0f722/LICENSE.md).

## Optional CUDA plugin

The CUDA plugin also uses the following normal dependencies. The listed MIT
notices cover crates offering MIT as a license choice. The separate CUDA
driver and cuBLAS runtime are supplied by the host.

NVIDIA's `cuda-bindings`, `cuda-core`, `cuda-core-derive` and `cuda-repr` 0.5.0
come from CUDA Rust revision `acce4737795773a89c2fb8d6e737566f4bfcdede`.
The [NVIDIA Apache 2.0 license](third-party-licenses/cuda-rust-0.5.0/LICENSE)
also provides the Apache 2.0 license text for `oxide-artifacts` 0.2.1,
Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

| Crate | Version | Declared license | Included notice files |
|---|---|---|---|
| anyhow | 1.0.104 | MIT OR Apache-2.0 | LICENSE-MIT |
| bytemuck | 1.25.2 | Zlib OR Apache-2.0 OR MIT | LICENSE-MIT |
| bytemuck_derive | 1.12.1 | Zlib OR Apache-2.0 OR MIT | LICENSE-MIT |
| crc32fast | 1.5.3 | MIT OR Apache-2.0 | LICENSE-MIT |
| crossbeam-utils | 0.8.23 | MIT OR Apache-2.0 | LICENSE-MIT |
| equivalent | 1.0.2 | Apache-2.0 OR MIT | LICENSE-MIT |
| foldhash | 0.1.5 | Zlib | LICENSE |
| hashbrown | 0.15.5 | MIT OR Apache-2.0 | LICENSE-MIT |
| hashbrown | 0.17.1 | MIT OR Apache-2.0 | LICENSE-MIT |
| indexmap | 2.14.0 | Apache-2.0 OR MIT | LICENSE-MIT |
| libloading | 0.8.9 | ISC | LICENSE |
| object | 0.36.7 | Apache-2.0 OR MIT | LICENSE-MIT |
| thiserror | 2.0.21 | MIT OR Apache-2.0 | LICENSE-MIT |
| thiserror-impl | 2.0.21 | MIT OR Apache-2.0 | LICENSE-MIT |
