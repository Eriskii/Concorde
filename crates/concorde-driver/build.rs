fn main() {
    // The rust-src of the toolchain the compiler was built with (the std graph is compiled from it on every run).
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc");
    let s = String::from_utf8(out.stdout).unwrap();
    println!("cargo:rustc-env=CONCORDE_SYSROOT={}", s.trim());
    println!("cargo:rustc-link-arg-bins=-Wl,-dead_strip_dylibs");
    println!("cargo:rustc-link-arg-bins=-Wl,-fixup_chains");
    println!("cargo:rerun-if-changed=build.rs");
}
