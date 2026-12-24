//! Compiles the C code, as the `cc` crate does.
use std::path::PathBuf;
use std::process::Command;

fn run(c: &mut Command) {
    let s = c.status().unwrap_or_else(|e| panic!("{c:?}: {e}"));
    assert!(s.success(), "{c:?}: {s}");
}

fn main() {
    println!("cargo::rerun-if-changed=c.c");
    let (out, target) = (PathBuf::from(std::env::var_os("OUT_DIR").unwrap()), std::env::var("TARGET").unwrap());
    let clang = match target.as_str() {
        "aarch64-apple-darwin" => "arm64-apple-macos11",
        "x86_64-apple-darwin" => "x86_64-apple-macos11",
        t => t,
    };
    let (obj, lib) = (out.join("c.o"), out.join("libcdep_c.a"));
    run(Command::new("cc").arg(format!("--target={clang}")).args(["-O1", "-fPIC", "-c", "c.c", "-o"]).arg(&obj));
    // (This Mac's `ar` cannot make an index of Linux objects.)
    run(Command::new("ar").arg(if target.contains("linux") { "crS" } else { "crs" }).arg(&lib).arg(&obj));
    println!("cargo::rustc-link-search=native={}", out.display());
    println!("cargo::rustc-link-lib=static=cdep_c");
}
