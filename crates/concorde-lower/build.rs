fn main() {
    // Panic locations in std print rustc's remapped source paths, `/rustc/<commit>/library/..`: the commit and the
    // rust-src directory of the toolchain whose std is compiled.
    let run = |args: &[&str]| {
        let out = std::process::Command::new("rustc").args(args).output().expect("rustc");
        String::from_utf8(out.stdout).unwrap()
    };
    let vv = run(&["-vV"]);
    let commit = vv.lines().find_map(|l| l.strip_prefix("commit-hash: ")).unwrap_or("unknown").trim().to_string();
    let sysroot = run(&["--print", "sysroot"]);
    println!("cargo:rustc-env=CONCORDE_RUSTC_COMMIT={commit}");
    println!("cargo:rustc-env=CONCORDE_RUST_SRC={}/lib/rustlib/src/rust/", sysroot.trim());
    println!("cargo:rerun-if-changed=build.rs");
}
