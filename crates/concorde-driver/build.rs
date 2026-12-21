fn main() {
    // Optional compile-time hint for the toolchain's sysroot (runtime `sysroot.rs` discovers portable / rustup
    // sysroots via pure `stat` without depending on this path).
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    if let Ok(out) = std::process::Command::new(rustc).args(["--print", "sysroot"]).output()
        && out.status.success()
        && let Ok(s) = String::from_utf8(out.stdout)
    {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            println!("cargo:rustc-env=CONCORDE_SYSROOT={trimmed}");
        }
    }
    if std::env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple") {
        println!("cargo:rustc-link-arg-bins=-Wl,-dead_strip_dylibs");
        println!("cargo:rustc-link-arg-bins=-Wl,-fixup_chains");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
