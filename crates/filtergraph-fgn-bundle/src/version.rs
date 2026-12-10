/// Return immutable, NUL-terminated JSON describing the software at build time.
///
/// The pointer remains valid while the shared library is loaded. This optional
/// cold-path query has no FGN instance, buffer, or process-time dependency.
#[unsafe(no_mangle)]
pub extern "C" fn filtergraph_software_version() -> *const core::ffi::c_char {
    concat!(
        "{\"version\":\"",
        env!("CARGO_PKG_VERSION"),
        "\",\"git_commit\":",
        env!("FILTERGRAPH_GIT_COMMIT"),
        ",\"git_dirty\":",
        env!("FILTERGRAPH_GIT_DIRTY"),
        "}\0"
    )
    .as_ptr()
    .cast()
}
