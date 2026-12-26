//! The std crate graph for `aarch64-apple-darwin`, hard-coded.
//!
//! Everything here is what `cargo build -Zbuild-std=std,panic_unwind --target aarch64-apple-darwin -v` passes to
//! rustc for a hello world (release profile, panic=unwind), transcribed by hand and re-derived by
//! `tests/graph_derive.rs` on every run. The four build scripts (std, compiler_builtins, libc, object) only emit
//! the eight `--cfg`s and the one `STD_ENV_ARCH` env var listed below, so nothing is executed at run time.
//!
//! Roots are relative to the toolchain's `lib/rustlib/src/rust/library` directory. Registry crates (hashbrown,
//! libc, ...) are the copies under `library/vendor/`, byte-identical to the ones cargo builds from the registry.

/// Index into [`STD_GRAPH`]; user crates get ids after the std graph.
pub type CrateId = u16;

pub const CORE: CrateId = 0;
pub const ALLOC: CrateId = 1;
pub const STD: CrateId = 2;
pub const COMPILER_BUILTINS: CrateId = 3;
pub const SHIM_CORE: CrateId = 18;
pub const SHIM_ALLOC: CrateId = 19;
pub const PROC_MACRO: CrateId = 20;

/// One crate of the graph, with exactly the rustc flags cargo derived for it.
#[derive(Debug)]
pub struct CrateSpec {
    pub name: &'static str,
    pub edition: u16,
    /// Root file, relative to the library directory.
    pub root: &'static str,
    /// `--cfg 'feature="..."'` flags.
    pub features: &'static [&'static str],
    /// Plain `--cfg name` flags emitted by build scripts (and compiler_builtins' own build script).
    pub cfgs: &'static [&'static str],
    /// `cargo:rustc-env` variables of the build script (read by `env!`).
    pub env: &'static [(&'static str, &'static str)],
    /// `--extern name=crate`: `(name visible in the crate, name of the crate)`.
    pub deps: &'static [(&'static str, &'static str)],
    /// Whether the crate is part of the default link graph (`proc_macro` and its dependency are built by
    /// `-Zbuild-std` but only loaded when asked for).
    pub default: bool,
}

const SW_CORE: (&str, &str) = ("core", "rustc_std_workspace_core");
const SW_ALLOC: (&str, &str) = ("alloc", "rustc_std_workspace_alloc");

macro_rules! krate {
    ($name:expr, $ed:expr, $root:expr, features: $f:expr, cfgs: $c:expr, env: $e:expr, deps: $d:expr, default: $def:expr) => {
        CrateSpec { name: $name, edition: $ed, root: $root, features: $f, cfgs: $c, env: $e, deps: $d, default: $def }
    };
    ($name:expr, $ed:expr, $root:expr, features: $f:expr, deps: $d:expr) => {
        krate!($name, $ed, $root, features: $f, cfgs: &[], env: &[], deps: $d, default: true)
    };
}

/// The graph. Order is the crate id: core, alloc, std first, then the dependencies, the two shims, the two crates
/// only `proc_macro` needs, and the three of libtest (`extern crate test`: `LoadOptions::test`).
pub static STD_GRAPH: [CrateSpec; 25] = [
    krate!("core", 2024, "core/src/lib.rs", features: &[], deps: &[]),
    krate!("alloc", 2024, "alloc/src/lib.rs", features: &[], deps: &[("compiler_builtins", "compiler_builtins"), ("core", "core")]),
    krate!(
        "std",
        2024,
        "std/src/lib.rs",
        features: &["addr2line", "backtrace", "miniz_oxide", "object", "panic-unwind"],
        cfgs: &["backtrace_in_libstd"],
        env: &[("STD_ENV_ARCH", "aarch64")],
        deps: &[
            ("addr2line", "addr2line"),
            ("alloc", "alloc"),
            ("cfg_if", "cfg_if"),
            ("core", "core"),
            ("hashbrown", "hashbrown"),
            ("libc", "libc"),
            ("miniz_oxide", "miniz_oxide"),
            ("object", "object"),
            ("panic_abort", "panic_abort"),
            ("panic_unwind", "panic_unwind"),
            ("rustc_demangle", "rustc_demangle"),
            ("std_detect", "std_detect"),
            ("unwind", "unwind"),
        ],
        default: true
    ),
    krate!(
        "compiler_builtins",
        2024,
        "compiler-builtins/compiler-builtins/src/lib.rs",
        features: &["arch", "compiler-builtins", "default", "unmangled-names"],
        cfgs: &["intrinsics_enabled", "optimizations_enabled", "f16_enabled", "f128_enabled", "mem_unaligned"],
        env: &[],
        deps: &[("core", "core")],
        default: true
    ),
    krate!(
        "hashbrown",
        2024,
        "vendor/hashbrown-0.17.1/src/lib.rs",
        features: &["alloc", "core", "nightly", "rustc-dep-of-std", "rustc-internal-api"],
        deps: &[SW_ALLOC, SW_CORE]
    ),
    krate!("std_detect", 2024, "std_detect/src/lib.rs", features: &[], deps: &[("libc", "libc"), SW_ALLOC, SW_CORE]),
    krate!(
        "rustc_demangle",
        2015,
        "vendor/rustc-demangle-0.1.28/src/lib.rs",
        features: &["core", "rustc-dep-of-std"],
        deps: &[SW_CORE]
    ),
    krate!(
        "addr2line",
        2018,
        "vendor/addr2line-0.27.1/src/lib.rs",
        features: &["alloc", "core", "rustc-dep-of-std"],
        deps: &[("gimli", "gimli"), SW_ALLOC, SW_CORE]
    ),
    krate!(
        "gimli",
        2024,
        "vendor/gimli-0.34.0/src/lib.rs",
        features: &["read", "read-core", "rustc-dep-of-std"],
        deps: &[SW_ALLOC, SW_CORE]
    ),
    krate!(
        "object",
        2018,
        "vendor/object-0.39.1/src/lib.rs",
        features: &[
            "alloc", "archive", "coff", "core", "elf", "macho", "pe", "read_core", "rustc-dep-of-std", "unaligned", "xcoff"
        ],
        cfgs: &["core_error"],
        env: &[],
        deps: &[("memchr", "memchr"), SW_ALLOC, SW_CORE],
        default: true
    ),
    krate!(
        "memchr",
        2021,
        "vendor/memchr-2.8.3/src/lib.rs",
        features: &["core", "rustc-dep-of-std"],
        deps: &[SW_CORE]
    ),
    krate!(
        "miniz_oxide",
        2021,
        "vendor/miniz_oxide-0.9.1/src/lib.rs",
        features: &["alloc", "core", "rustc-dep-of-std"],
        deps: &[("adler2", "adler2"), SW_ALLOC, SW_CORE]
    ),
    krate!(
        "adler2",
        2021,
        "vendor/adler2-2.0.1/src/lib.rs",
        features: &["core", "rustc-dep-of-std"],
        deps: &[SW_CORE]
    ),
    krate!(
        "libc",
        2021,
        "vendor/libc-0.2.189/src/lib.rs",
        features: &["align", "rustc-dep-of-std", "rustc-std-workspace-core"],
        cfgs: &["freebsd12"],
        env: &[],
        deps: &[("rustc_std_workspace_core", "rustc_std_workspace_core")],
        default: true
    ),
    krate!("unwind", 2024, "unwind/src/lib.rs", features: &[], deps: &[("libc", "libc"), SW_CORE]),
    krate!(
        "panic_unwind",
        2024,
        "panic_unwind/src/lib.rs",
        features: &[],
        deps: &[("alloc", "alloc"), ("libc", "libc"), SW_CORE, ("unwind", "unwind")]
    ),
    krate!("panic_abort", 2024, "panic_abort/src/lib.rs", features: &[], deps: &[("alloc", "alloc"), SW_CORE]),
    krate!(
        "cfg_if",
        2018,
        "vendor/cfg-if-1.0.4/src/lib.rs",
        features: &["core", "rustc-dep-of-std"],
        deps: &[SW_CORE]
    ),
    krate!(
        "rustc_std_workspace_core",
        2024,
        "rustc-std-workspace-core/lib.rs",
        features: &[],
        deps: &[("compiler_builtins", "compiler_builtins"), ("core", "core")]
    ),
    krate!("rustc_std_workspace_alloc", 2024, "rustc-std-workspace-alloc/lib.rs", features: &[], deps: &[("alloc", "alloc")]),
    krate!(
        "proc_macro",
        2024,
        "proc_macro/src/lib.rs",
        features: &["default", "rustc-dep-of-std"],
        cfgs: &[],
        env: &[],
        deps: &[("core", "core"), ("rustc_literal_escaper", "rustc_literal_escaper"), ("std", "std")],
        default: false
    ),
    krate!(
        "rustc_literal_escaper",
        2021,
        "vendor/rustc-literal-escaper-0.0.8/src/lib.rs",
        features: &["rustc-dep-of-std"],
        cfgs: &[],
        env: &[],
        deps: &[SW_CORE],
        default: false
    ),
    krate!(
        "test",
        2024,
        "test/src/lib.rs",
        features: &[],
        cfgs: &[],
        env: &[],
        deps: &[("core", "core"), ("getopts", "getopts"), ("libc", "libc"), ("std", "std")],
        default: false
    ),
    krate!(
        "getopts",
        2021,
        "vendor/getopts-0.2.24/src/lib.rs",
        features: &["core", "rustc-dep-of-std", "std"],
        cfgs: &[],
        env: &[],
        deps: &[SW_CORE, ("std", "rustc_std_workspace_std")],
        default: false
    ),
    krate!(
        "rustc_std_workspace_std",
        2024,
        "rustc-std-workspace-std/lib.rs",
        features: &[],
        cfgs: &[],
        env: &[],
        deps: &[("std", "std")],
        default: false
    ),
];

/// The crates loaded only when asked for (`LoadOptions::proc_macro`, `LoadOptions::test`).
pub const PROC_MACRO_CRATES: &[&str] = &["proc_macro", "rustc_literal_escaper"];
pub const TEST_CRATES: &[&str] = &["test", "getopts", "rustc_std_workspace_std"];

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Index of `library/vendor/<pkg>-<ver>` directories built in a single `read_dir` scan (<0.05 ms), so std crate roots
/// resolve across any Rust toolchain version (`1.94`–`1.101+` / nightly) even when vendored crate versions change.
#[derive(Debug, Default)]
pub struct VendorIndex {
    exact: HashMap<String, String>,
    by_pkg: HashMap<String, Vec<String>>,
}

impl VendorIndex {
    /// Scans `library/vendor/` once. Missing or unreadable `vendor/` produces an empty index (exact paths still tried).
    pub fn scan(library: &Path) -> VendorIndex {
        let mut idx = VendorIndex::default();
        let Ok(rd) = std::fs::read_dir(library.join("vendor")) else { return idx };
        for entry in rd.flatten() {
            let Ok(name) = entry.file_name().into_string() else { continue };
            if !entry.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }
            if let Some((pkg, _)) = split_pkg_version(&name) {
                let key = normalize_pkg(pkg);
                idx.by_pkg.entry(key).or_default().push(name.clone());
            }
            idx.exact.insert(name.clone(), name);
        }
        // Highest version first when multiple versions of the same vendored crate coexist.
        for dirs in idx.by_pkg.values_mut() {
            dirs.sort_by(|a, b| {
                let va = split_pkg_version(a).map(|(_, v)| parse_semver(v));
                let vb = split_pkg_version(b).map(|(_, v)| parse_semver(v));
                vb.cmp(&va).then_with(|| b.cmp(a))
            });
        }
        idx
    }

    /// Resolves a `CrateSpec::root` relative path against `library`:
    /// - `vendor/<pkg>-<ver>/<tail>`: exact match first, else highest matching `vendor/<pkg>-*/<tail>`.
    /// - `compiler-builtins/compiler-builtins/src/lib.rs`: falls back to `vendor/compiler_builtins-*/src/lib.rs` on
    ///   older toolchains where `compiler_builtins` lived under `vendor/`.
    pub fn resolve(&self, library: &Path, rel: &str) -> PathBuf {
        if let Some(rest) = rel.strip_prefix("vendor/")
            && let Some((dir, tail)) = rest.split_once('/')
        {
            if self.exact.contains_key(dir) {
                return library.join(rel);
            }
            if let Some((pkg, _)) = split_pkg_version(dir)
                && let Some(cands) = self.by_pkg.get(&normalize_pkg(pkg))
            {
                for cand in cands {
                    let p = library.join("vendor").join(cand).join(tail);
                    if p.is_file() {
                        return p;
                    }
                }
            }
            return library.join(rel);
        }
        let direct = library.join(rel);
        if rel == "compiler-builtins/compiler-builtins/src/lib.rs"
            && !direct.is_file()
            && let Some(cands) = self.by_pkg.get("compiler_builtins")
        {
            for cand in cands {
                let p = library.join("vendor").join(cand).join("src/lib.rs");
                if p.is_file() {
                    return p;
                }
            }
        }
        direct
    }
}

/// Splits `"rustc-literal-escaper-0.0.8"` into `("rustc-literal-escaper", "0.0.8")` at the last `'-'` followed by an
/// ASCII digit.
fn split_pkg_version(dir: &str) -> Option<(&str, &str)> {
    let bytes = dir.as_bytes();
    for i in (1..bytes.len().saturating_sub(1)).rev() {
        if bytes[i] == b'-' && bytes[i + 1].is_ascii_digit() {
            return Some((&dir[..i], &dir[i + 1..]));
        }
    }
    None
}

fn normalize_pkg(pkg: &str) -> String {
    pkg.replace('-', "_")
}

fn parse_semver(ver: &str) -> (u32, u32, u32, String) {
    let (core, rest) = ver.split_once(['-', '+']).map_or((ver, ""), |(c, r)| (c, r));
    let mut it = core.split('.').map(|p| p.parse::<u32>().unwrap_or(0));
    let major = it.next().unwrap_or(0);
    let minor = it.next().unwrap_or(0);
    let patch = it.next().unwrap_or(0);
    (major, minor, patch, rest.to_string())
}

/// Id of the crate called `name` in the std graph.
pub fn crate_id(name: &str) -> Option<CrateId> {
    STD_GRAPH.iter().position(|c| c.name == name).map(|i| i as CrateId)
}

/// `mod` declarations that an item-position macro invocation expands to, for the macros of the std graph that do
/// it: `(crate, macro name, modules)`. libc's `prelude!()` declares `mod types;` at each call site. Only these
/// are known; a `macro_rules!` in a user crate that declares modules is not followed (needs macro expansion).
pub static MACRO_MODULES: &[(CrateId, &str, &[&str])] = &[(13, "prelude", &["types"])];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deps_name_existing_crates_and_ids_match() {
        assert_eq!(STD_GRAPH[CORE as usize].name, "core");
        assert_eq!(STD_GRAPH[STD as usize].name, "std");
        assert_eq!(STD_GRAPH[SHIM_CORE as usize].name, "rustc_std_workspace_core");
        assert_eq!(STD_GRAPH[SHIM_ALLOC as usize].name, "rustc_std_workspace_alloc");
        assert_eq!(STD_GRAPH[PROC_MACRO as usize].name, "proc_macro");
        for c in &STD_GRAPH {
            for (_, target) in c.deps {
                assert!(crate_id(target).is_some(), "{} depends on unknown crate {target}", c.name);
            }
        }
        assert_eq!(STD_GRAPH.iter().filter(|c| c.default).count(), 20);
        for c in STD_GRAPH.iter().filter(|c| !c.default) {
            assert!(PROC_MACRO_CRATES.contains(&c.name) || TEST_CRATES.contains(&c.name), "{}", c.name);
        }
        for (c, _, _) in MACRO_MODULES {
            assert_eq!(STD_GRAPH[*c as usize].name, "libc");
        }
        // Rust 1.101+ `panic_abort` unconditionally imports `alloc::boxed::Box` and `alloc::panicking::PanicPayload`.
        let panic_abort = &STD_GRAPH[crate_id("panic_abort").unwrap() as usize];
        assert!(panic_abort.deps.contains(&("alloc", "alloc")));
        assert!(panic_abort.deps.contains(&SW_CORE));
    }

    #[test]
    fn vendor_index_resolves_across_toolchain_versions() {
        let root = std::env::temp_dir().join(format!("concorde-vendor-idx-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mk = |rel: &str| {
            let p = root.join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, "// lib\n").unwrap();
        };
        // Simulate an older toolchain (e.g. 1.94.0) with different vendored crate versions and multiple libc versions.
        mk("core/src/lib.rs");
        mk("vendor/hashbrown-0.15.2/src/lib.rs");
        mk("vendor/rustc-demangle-0.1.24/src/lib.rs");
        mk("vendor/miniz_oxide-0.8.0/src/lib.rs");
        mk("vendor/cfg-if-1.0.0/src/lib.rs");
        mk("vendor/libc-0.2.99/src/lib.rs");
        mk("vendor/libc-0.2.170/src/lib.rs");
        mk("vendor/rustc-literal-escaper-0.0.5/src/lib.rs");
        mk("vendor/compiler_builtins-0.1.150/src/lib.rs");

        let idx = VendorIndex::scan(&root);
        // Non-vendor path unchanged.
        assert_eq!(idx.resolve(&root, "core/src/lib.rs"), root.join("core/src/lib.rs"));
        // Dynamic version match across hyphenated, underscored, and multi-version crates (0.2.170 > 0.2.99).
        assert_eq!(
            idx.resolve(&root, "vendor/hashbrown-0.17.1/src/lib.rs"),
            root.join("vendor/hashbrown-0.15.2/src/lib.rs")
        );
        assert_eq!(
            idx.resolve(&root, "vendor/rustc-demangle-0.1.28/src/lib.rs"),
            root.join("vendor/rustc-demangle-0.1.24/src/lib.rs")
        );
        assert_eq!(
            idx.resolve(&root, "vendor/miniz_oxide-0.9.1/src/lib.rs"),
            root.join("vendor/miniz_oxide-0.8.0/src/lib.rs")
        );
        assert_eq!(
            idx.resolve(&root, "vendor/cfg-if-1.0.4/src/lib.rs"),
            root.join("vendor/cfg-if-1.0.0/src/lib.rs")
        );
        assert_eq!(
            idx.resolve(&root, "vendor/libc-0.2.189/src/lib.rs"),
            root.join("vendor/libc-0.2.170/src/lib.rs")
        );
        assert_eq!(
            idx.resolve(&root, "vendor/rustc-literal-escaper-0.0.8/src/lib.rs"),
            root.join("vendor/rustc-literal-escaper-0.0.5/src/lib.rs")
        );
        // Older toolchain compiler-builtins fallback to vendor/compiler_builtins-*.
        assert_eq!(
            idx.resolve(&root, "compiler-builtins/compiler-builtins/src/lib.rs"),
            root.join("vendor/compiler_builtins-0.1.150/src/lib.rs")
        );
        // Exact match wins if present alongside another version.
        mk("vendor/libc-0.2.189/src/lib.rs");
        let idx2 = VendorIndex::scan(&root);
        assert_eq!(
            idx2.resolve(&root, "vendor/libc-0.2.189/src/lib.rs"),
            root.join("vendor/libc-0.2.189/src/lib.rs")
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
