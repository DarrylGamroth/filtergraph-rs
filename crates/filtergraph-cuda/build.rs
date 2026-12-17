fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    #[cfg(feature = "cuda")]
    if let Err(error) = ptx::embed() {
        panic!("Cannot prepare CUDA kernels: {error}");
    }
}

// Keep PTX retrieval and its build dependencies behind the CUDA feature.
#[cfg(feature = "cuda")]
mod ptx {
    use sha2::{Digest, Sha256};
    use std::{env, fs, io, io::Write, path::PathBuf, time::Duration};

    const PIN: &str = include_str!("kernels/filtergraph.ptx.sha256");
    const RELEASES: &str = "https://github.com/DarrylGamroth/filtergraph-rs/releases/download";
    type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

    fn download(digest: &str) -> Result<Vec<u8>> {
        let url = format!("{RELEASES}/ptx-{digest}/filtergraph.ptx");
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .https_only(true)
            .timeout_global(Some(Duration::from_secs(60)))
            .build()
            .into();
        let mut response = agent.get(&url).call().map_err(|e| {
            format!("PTX download failed ({e}). Set FILTERGRAPH_PTX to a local copy of {url}")
        })?;
        Ok(response.body_mut().read_to_vec()?)
    }

    fn cache_path(digest: &str) -> Result<PathBuf> {
        let dir = match env::var_os("FILTERGRAPH_PTX_CACHE") {
            Some(dir) => PathBuf::from(dir),
            None => env::var_os("CARGO_HOME")
                .filter(|path| !path.is_empty())
                .map(PathBuf::from)
                .or_else(|| env::home_dir().map(|home| home.join(".cargo")))
                .ok_or("no Cargo home, set FILTERGRAPH_PTX_CACHE to an absolute directory")?
                .join("filtergraph-rs/ptx"),
        };
        if !dir.is_absolute() {
            return Err("use an absolute PTX cache directory".into());
        }
        Ok(dir.join(format!("{digest}.ptx")))
    }

    pub(super) fn embed() -> Result<()> {
        println!("cargo::rerun-if-changed=kernels/filtergraph.ptx.sha256");
        for var in [
            "FILTERGRAPH_PTX",
            "FILTERGRAPH_PTX_CACHE",
            "CARGO_NET_OFFLINE",
            "CARGO_HOME",
            "HOME",
            "USERPROFILE",
        ] {
            println!("cargo::rerun-if-env-changed={var}");
        }
        let digest = PIN
            .trim_end()
            .strip_suffix("  filtergraph.ptx")
            .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or("invalid kernels/filtergraph.ptx.sha256")?;
        let override_path = env::var_os("FILTERGRAPH_PTX");
        let path = match &override_path {
            Some(file) => PathBuf::from(file),
            None => cache_path(digest)?,
        };
        println!("cargo::rerun-if-changed={}", path.display());

        // Never fall back to the network for an explicit file or a damaged cache.
        let (bytes, downloaded) = match fs::read(&path) {
            Ok(bytes) => (bytes, false),
            Err(e) if override_path.is_none() && e.kind() == io::ErrorKind::NotFound => {
                if matches!(env::var("CARGO_NET_OFFLINE").as_deref(), Ok("true" | "1")) {
                    return Err(format!(
                        "PTX cache miss in offline mode at {}. Set FILTERGRAPH_PTX to a verified file.",
                        path.display()
                    ).into());
                }
                (download(digest)?, true)
            }
            Err(e) => return Err(format!("cannot read {} ({e})", path.display()).into()),
        };
        let actual = Sha256::digest(&bytes);
        if format!("{actual:x}") != digest {
            return Err(format!(
                "PTX checksum mismatch for {}. Expected {digest}, got {actual:x}. \
                 Check the override or remove the damaged cache entry.",
                path.display()
            )
            .into());
        }

        if downloaded {
            // Concurrent builds can only publish a complete, verified entry.
            let parent = path.parent().unwrap();
            fs::create_dir_all(parent)?;
            let mut file = tempfile::NamedTempFile::new_in(parent)?;
            file.write_all(&bytes)?;
            file.persist(&path)?;
        }

        // Embed exactly what we verified, even if the file changes before rustc runs.
        let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
        fs::write(out.join("filtergraph.ptx"), bytes)?;
        Ok(())
    }
}
