//! The std crate graph of the toolchain's `rust-src` (aarch64-apple-darwin, std built from source).

use super::CrateSpec;
use std::path::PathBuf;
use std::process::Command;

/// `<sysroot>/lib/rustlib/src/rust/library`.
pub fn library_dir() -> PathBuf {
    let out = Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc --print sysroot");
    PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}

/// `(crate name, root file relative to library/, edition, deps by extern name, features, cfg names)`, as cargo
/// passes them to rustc for `-Zbuild-std` (see the oracle's FORMAT.md).
type Row = (&'static str, &'static str, u32, &'static [&'static str], &'static [&'static str], &'static [&'static str]);
const GRAPH: &[Row] = &[
    ("core", "core/src/lib.rs", 2024, &[], &[], &[]),
    (
        "compiler_builtins",
        "compiler-builtins/compiler-builtins/src/lib.rs",
        2024,
        &["core"],
        &["arch", "compiler-builtins", "default", "unmangled-names"],
        &["intrinsics_enabled", "f16_enabled", "f128_enabled", "mem_unaligned"],
    ),
    ("alloc", "alloc/src/lib.rs", 2024, &["core", "compiler_builtins"], &[], &[]),
    (
        "libc",
        "vendor/libc-0.2.189/src/lib.rs",
        2021,
        &["core"],
        &["align", "rustc-dep-of-std", "rustc-std-workspace-core"],
        &["freebsd12"],
    ),
    ("unwind", "unwind/src/lib.rs", 2024, &["core", "libc"], &[], &[]),
    ("cfg_if", "vendor/cfg-if-1.0.4/src/lib.rs", 2018, &["core"], &["core", "rustc-dep-of-std"], &[]),
    (
        "hashbrown",
        "vendor/hashbrown-0.17.1/src/lib.rs",
        2024,
        &["core", "alloc"],
        &["alloc", "core", "nightly", "rustc-dep-of-std", "rustc-internal-api"],
        &[],
    ),
    ("std_detect", "std_detect/src/lib.rs", 2024, &["core", "alloc", "libc"], &[], &[]),
    ("rustc_demangle", "vendor/rustc-demangle-0.1.28/src/lib.rs", 2015, &["core"], &["core", "rustc-dep-of-std"], &[]),
    ("adler2", "vendor/adler2-2.0.1/src/lib.rs", 2021, &["core"], &["core", "rustc-dep-of-std"], &[]),
    (
        "miniz_oxide",
        "vendor/miniz_oxide-0.9.1/src/lib.rs",
        2021,
        &["core", "alloc", "adler2"],
        &["alloc", "core", "rustc-dep-of-std"],
        &[],
    ),
    ("memchr", "vendor/memchr-2.8.3/src/lib.rs", 2021, &["core"], &["core", "rustc-dep-of-std"], &[]),
    (
        "gimli",
        "vendor/gimli-0.34.0/src/lib.rs",
        2024,
        &["core", "alloc"],
        &["read", "read-core", "rustc-dep-of-std"],
        &[],
    ),
    (
        "object",
        "vendor/object-0.39.1/src/lib.rs",
        2018,
        &["core", "alloc", "memchr"],
        &[
            "alloc",
            "archive",
            "coff",
            "core",
            "elf",
            "macho",
            "pe",
            "read_core",
            "rustc-dep-of-std",
            "unaligned",
            "xcoff",
        ],
        &["core_error"],
    ),
    (
        "addr2line",
        "vendor/addr2line-0.27.1/src/lib.rs",
        2018,
        &["core", "alloc", "gimli", "object"],
        &["alloc", "core", "rustc-dep-of-std"],
        &[],
    ),
    ("panic_abort", "panic_abort/src/lib.rs", 2024, &["core", "alloc", "libc"], &[], &[]),
    ("panic_unwind", "panic_unwind/src/lib.rs", 2024, &["core", "alloc", "unwind", "libc"], &[], &[]),
    (
        "std",
        "std/src/lib.rs",
        2024,
        &[
            "core",
            "alloc",
            "cfg_if",
            "panic_unwind",
            "panic_abort",
            "unwind",
            "hashbrown",
            "std_detect",
            "rustc_demangle",
            "miniz_oxide",
            "addr2line",
            "object",
            "libc",
            "compiler_builtins",
        ],
        &["addr2line", "backtrace", "miniz_oxide", "object", "panic-unwind"],
        &["backtrace_in_libstd"],
    ),
];

fn resolve_vendor_root(lib: &std::path::Path, rel: &str) -> std::path::PathBuf {
    let direct = lib.join(rel);
    if direct.is_file() {
        return direct;
    }
    let Some(rest) = rel.strip_prefix("vendor/") else { return direct };
    let Some((dir, tail)) = rest.split_once('/') else { return direct };
    let pkg = dir
        .as_bytes()
        .iter()
        .enumerate()
        .rev()
        .find(|&(i, &b)| i > 0 && b == b'-' && dir.as_bytes().get(i + 1).is_some_and(u8::is_ascii_digit))
        .map(|(i, _)| dir[..i].replace('-', "_"));
    let Some(pkg) = pkg else { return direct };
    let Ok(rd) = std::fs::read_dir(lib.join("vendor")) else { return direct };
    let mut best: Option<(String, std::path::PathBuf)> = None;
    for e in rd.flatten() {
        let Ok(name) = e.file_name().into_string() else { continue };
        let Some(i) = name
            .as_bytes()
            .iter()
            .enumerate()
            .rev()
            .find(|&(i, &b)| i > 0 && b == b'-' && name.as_bytes().get(i + 1).is_some_and(u8::is_ascii_digit))
            .map(|(i, _)| i)
        else {
            continue;
        };
        if name[..i].replace('-', "_") == pkg {
            let p = lib.join("vendor").join(&name).join(tail);
            if p.is_file() && best.as_ref().is_none_or(|(b, _)| name > *b) {
                best = Some((name, p));
            }
        }
    }
    best.map_or(direct, |(_, p)| p)
}

/// Specs of the named crates (all of them for `None`), keeping dependency indices consistent. Dependencies that
/// are not selected are dropped.
pub fn std_graph(names: Option<&[&str]>) -> Vec<CrateSpec> {
    let lib = library_dir();
    let keep: Vec<&Row> = GRAPH.iter().filter(|c| names.is_none_or(|n| n.contains(&c.0))).collect();
    keep.iter()
        .map(|&&(name, root, edition, deps, features, cfgs)| CrateSpec {
            name: name.to_string(),
            root: resolve_vendor_root(&lib, root),
            edition,
            deps: deps.iter().filter_map(|d| keep.iter().position(|c| c.0 == *d).map(|i| (d.to_string(), i))).collect(),
            features: features.iter().map(|f| f.to_string()).collect(),
            cfgs: cfgs.iter().map(|f| f.to_string()).collect(),
            debug_assertions: true,
            no_core: name == "core",
            // Every crate of the graph is `#![no_std]`, std included (the compiler injects `extern crate core;`).
            no_std: true,
        })
        .collect()
}
