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
    krate!("panic_abort", 2024, "panic_abort/src/lib.rs", features: &[], deps: &[SW_CORE]),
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

/// Id of the crate called `name` in the std graph.
pub fn crate_id(name: &str) -> Option<CrateId> {
    STD_GRAPH.iter().position(|c| c.name == name).map(|i| i as CrateId)
}

/// Modules that are recorded but not read until something asks for them: `(crate, module path from the crate
/// root)`. `core::arch` re-exports `core_arch` (stdarch) and `core::simd` re-exports `core_simd` (portable-simd).
pub static LAZY_MODULES: &[(CrateId, &[&str])] = &[(CORE, &["core_arch"]), (CORE, &["core_simd"])];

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
    }
}
