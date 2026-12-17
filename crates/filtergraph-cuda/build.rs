// CPU builds do not need CUDA inputs or the checksum dependency.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "cuda")]
    embed_ptx();
}

#[cfg(feature = "cuda")]
fn embed_ptx() {
    use sha2::{Digest, Sha256};
    use std::{env, fs, path::PathBuf};

    const PIN: &str = include_str!("kernels/filtergraph.ptx.sha256");
    const FETCH: &str = "sh crates/filtergraph-cuda/kernels/fetch-ptx.sh";
    println!("cargo::rerun-if-env-changed=FILTERGRAPH_PTX");
    println!("cargo::rerun-if-changed=kernels/filtergraph.ptx.sha256");
    let path = env::var_os("FILTERGRAPH_PTX")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("kernels/filtergraph.ptx"));
    println!("cargo::rerun-if-changed={}", path.display());

    let ptx = fs::read(&path).unwrap_or_else(|error| {
        panic!(
            "Cannot read {} ({error}). Run `{FETCH}` at the repository root or set FILTERGRAPH_PTX to the verified file.",
            path.display()
        )
    });
    let digest = Sha256::digest(&ptx);
    assert_eq!(
        format!("{digest:x}  filtergraph.ptx"),
        PIN.trim_end(),
        "PTX checksum mismatch for {}. Fetch the matching artifact with `{FETCH}`.",
        path.display()
    );

    // Embed the bytes we verified, even if the source is replaced before rustc runs.
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    fs::write(out.join("filtergraph.ptx"), ptx).expect("write verified PTX");
}
