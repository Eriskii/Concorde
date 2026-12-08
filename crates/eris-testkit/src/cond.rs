//! Which `ignore-*` / `only-*` / `needs-*` / `*-llvm-*` directives make a test inapplicable on this machine
//! (macOS aarch64, rustc 1.99.1 stable dist, treated as channel "nightly" because the oracle sets
//! `RUSTC_BOOTSTRAP=1`, like the in-tree compiler the suite is written for).

use crate::directives::Directive;

/// Condition names that are true here (bare names, as written after `ignore-` / `only-`).
const TRUE_CONDS: &[&str] =
    &["test", "auxiliary", "aarch64-apple-darwin", "macos", "apple", "aarch64", "64bit", "unix", "nightly"];

/// `needs-*` capabilities present on this machine.
const NEEDS_TRUE: &[&str] = &[
    "needs-asm-ret",
    "needs-asm-support",
    "needs-sanitizer-support",
    "needs-sanitizer-address",
    "needs-sanitizer-thread",
    "needs-sanitizer-realtime",
    "needs-run-enabled",
    "needs-threads",
    "needs-subprocess",
    "needs-unwind",
    "needs-profiler-runtime",
    "needs-rust-lld",
    "needs-git-hash",
    "needs-dynamic-linking",
    "needs-relocation-model-pic",
    "needs-deterministic-layouts",
    "needs-symlink",
    "needs-llvm-zstd",
    "needs-target-std",
];

const CRATE_TYPES: &[&str] = &["bin", "cdylib", "dylib", "lib", "proc-macro", "rlib", "staticlib"];
const ATOMIC_WIDTHS: &[&str] = &["8", "16", "32", "64", "128", "ptr"];
/// `ignore-*` names handled by other machinery (debuggers, backends, ...), never a platform condition.
const EXTERNAL_IGNORES: &[&str] = &[
    "ignore-backends",
    "ignore-cdb",
    "ignore-gdb",
    "ignore-gdb-version",
    "ignore-lldb",
    "ignore-llvm-version",
    "ignore-parallel-frontend",
];
const EXTERNAL_ONLY: &[&str] = &["only-cdb", "only-gdb", "only-lldb"];

type Version = (u32, u32, u32);

pub fn parse_version(s: &str) -> Version {
    let mut it = s.trim().split('.').map(|p| p.trim().parse::<u32>().unwrap_or(0));
    (it.next().unwrap_or(0), it.next().unwrap_or(0), it.next().unwrap_or(0))
}

/// `Some(reason)` when this directive makes the test inapplicable here; the reason is the directive name.
pub fn skip_reason(d: &Directive, llvm: Version) -> Option<String> {
    let name = d.name.as_str();
    let value = d.value_trimmed();
    let skip = || Some(name.to_string());
    if EXTERNAL_IGNORES.contains(&name) {
        return match name {
            "ignore-llvm-version" => {
                let (lo, hi) = value.split_once('-').map_or((value, value), |(a, b)| (a, b));
                (llvm >= parse_version(lo) && llvm <= parse_version(hi)).then(|| name.to_string())
            }
            // The default backend is LLVM.
            "ignore-backends" => value.split_whitespace().any(|b| b == "llvm").then(|| name.to_string()),
            _ => None,
        };
    }
    if EXTERNAL_ONLY.contains(&name) {
        return None;
    }
    if let Some(cond) = name.strip_prefix("ignore-") {
        return TRUE_CONDS.contains(&cond).then(|| name.to_string());
    }
    if let Some(cond) = name.strip_prefix("only-") {
        return (!TRUE_CONDS.contains(&cond)).then(|| name.to_string());
    }
    match name {
        "min-llvm-version" => return (llvm < parse_version(value)).then(|| name.to_string()),
        "max-llvm-major-version" => return (llvm.0 > parse_version(value).0).then(|| name.to_string()),
        "exact-llvm-major-version" => return (llvm.0 != parse_version(value).0).then(|| name.to_string()),
        // Bundled LLVM, not a system one.
        "min-system-llvm-version" => return None,
        "needs-llvm-components" => return None,
        "needs-backends" => return (!value.split_whitespace().any(|b| b == "llvm")).then(|| name.to_string()),
        "needs-target-has-atomic" => {
            return (!value.split(',').all(|w| ATOMIC_WIDTHS.contains(&w.trim()))).then(|| name.to_string());
        }
        "needs-crate-type" => {
            return (!value.split(',').all(|t| CRATE_TYPES.contains(&t.trim()))).then(|| name.to_string());
        }
        _ => {}
    }
    if name.starts_with("needs-") && !NEEDS_TRUE.contains(&name) {
        return skip();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::directives::scan;

    fn reason(line: &str) -> Option<String> {
        skip_reason(&scan(line)[0], (23, 1, 1))
    }

    #[test]
    fn conditions() {
        assert_eq!(reason("//@ ignore-apple"), Some("ignore-apple".into()));
        assert_eq!(reason("//@ ignore-windows"), None);
        assert_eq!(reason("//@ only-aarch64"), None);
        assert_eq!(reason("//@ only-x86_64"), Some("only-x86_64".into()));
        assert_eq!(reason("//@ needs-sanitizer-cfi"), Some("needs-sanitizer-cfi".into()));
        assert_eq!(reason("//@ needs-unwind"), None);
        assert_eq!(reason("//@ min-llvm-version: 30"), Some("min-llvm-version".into()));
        assert_eq!(reason("//@ min-llvm-version: 19"), None);
        assert_eq!(reason("//@ ignore-llvm-version: 22 - 23.9.9"), Some("ignore-llvm-version".into()));
        assert_eq!(reason("//@ ignore-test"), Some("ignore-test".into()));
        assert_eq!(reason("//@ ignore-backends: gcc"), None);
    }
}
