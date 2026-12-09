//! `librust_test_helpers.a`: the C helper library many run-pass tests link (`#[link(name = "rust_test_helpers")]`).
//! rust-lang/rust's bootstrap builds it from `tests/auxiliary/rust_test_helpers.c`; we do the same with `cc`/`ar`.

use crate::paths;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

pub fn native_dir() -> PathBuf {
    paths::corpus_dir().join("native")
}

fn build() -> Option<PathBuf> {
    let src = paths::rust_tests_dir().join("tests/auxiliary/rust_test_helpers.c");
    if !src.exists() {
        return None;
    }
    let dir = native_dir();
    std::fs::create_dir_all(&dir).ok()?;
    let lib = dir.join("librust_test_helpers.a");
    if !lib.exists() {
        let obj = dir.join("rust_test_helpers.o");
        let cc = Command::new("cc").args(["-c", "-O2", "-fPIC"]).arg(&src).arg("-o").arg(&obj).status().ok()?;
        if !cc.success() {
            return None;
        }
        let ar = Command::new("ar").arg("crs").arg(&lib).arg(&obj).status().ok()?;
        if !ar.success() {
            return None;
        }
    }
    Some(dir)
}

/// Directory holding `librust_test_helpers.a` (built on first use); None when it cannot be built.
pub fn helpers_dir() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(build).as_ref()
}
