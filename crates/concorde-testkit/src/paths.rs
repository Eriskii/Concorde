//! Locations of the repo, the corpus directory and the toolchain.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

/// The repo root (the directory holding `docs/ARCHITECTURE.md`). `CONCORDE_REPO_ROOT` overrides.
pub fn repo_root() -> PathBuf {
    if let Some(p) = std::env::var_os("CONCORDE_REPO_ROOT") {
        return PathBuf::from(p);
    }
    let compiled = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    if compiled.join("docs/ARCHITECTURE.md").exists() {
        return compiled.canonicalize().unwrap_or(compiled);
    }
    let mut dir = std::env::current_dir().unwrap_or_default();
    loop {
        if dir.join("docs/ARCHITECTURE.md").exists() {
            return dir;
        }
        if !dir.pop() {
            return PathBuf::from(".");
        }
    }
}

pub fn corpus_dir() -> PathBuf {
    repo_root().join("corpus")
}

/// Sparse checkout of rust-lang/rust (`tests/ui`, `tests/auxiliary`).
pub fn rust_tests_dir() -> PathBuf {
    corpus_dir().join("rust-tests")
}

pub fn crates_dir() -> PathBuf {
    corpus_dir().join("crates")
}

pub fn index_path() -> PathBuf {
    corpus_dir().join("index.jsonl")
}

/// Cached oracle results, one JSON file per key.
pub fn oracle_dir() -> PathBuf {
    corpus_dir().join("oracle")
}

/// Scratch space for build outputs; safe to delete.
pub fn work_dir() -> PathBuf {
    corpus_dir().join("work")
}

pub fn results_dir() -> PathBuf {
    corpus_dir().join("results")
}

/// The reference compiler: `CONCORDE_RUSTC`, else `rustup which rustc`, else `rustc` on PATH.
pub fn rustc_path() -> &'static Path {
    static P: OnceLock<PathBuf> = OnceLock::new();
    P.get_or_init(|| {
        if let Some(p) = std::env::var_os("CONCORDE_RUSTC") {
            return PathBuf::from(p);
        }
        if let Ok(out) = Command::new("rustup").args(["which", "rustc"]).output() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if out.status.success() && !s.is_empty() {
                return PathBuf::from(s);
            }
        }
        PathBuf::from("rustc")
    })
}

/// `rustc -vV` output of the reference compiler (part of every cache key).
pub fn rustc_version() -> &'static str {
    static V: OnceLock<String> = OnceLock::new();
    V.get_or_init(|| {
        Command::new(rustc_path())
            .arg("-vV")
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_else(|e| format!("unknown rustc ({e})"))
    })
}

/// `cargo` next to the reference `rustc`.
pub fn cargo_path() -> PathBuf {
    let rustc = rustc_path();
    match rustc.parent() {
        Some(dir) if dir.join("cargo").exists() => dir.join("cargo"),
        _ => PathBuf::from("cargo"),
    }
}

/// LLVM version reported by `rustc -vV`, as (major, minor, patch).
pub fn llvm_version() -> (u32, u32, u32) {
    let v = rustc_version();
    let Some(line) = v.lines().find_map(|l| l.strip_prefix("LLVM version: ")) else { return (23, 1, 1) };
    let mut it = line.trim().split('.').map(|p| p.parse::<u32>().unwrap_or(0));
    (it.next().unwrap_or(0), it.next().unwrap_or(0), it.next().unwrap_or(0))
}
