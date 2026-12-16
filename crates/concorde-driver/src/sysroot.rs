//! Zero-spawn portable sysroot discovery (< 0.01 ms, 0 subprocesses on the normal path).
//!
//! Resolution order (verifying `<sysroot>/lib/rustlib/src/rust/library` exists via `stat`):
//! 1. `--sysroot <dir>` CLI flag
//! 2. `$CONCORDE_SYSROOT` environment variable
//! 3. Standalone release bundle relative to `current_exe()` (`<exe_dir>/../lib/...` or `<exe_dir>/lib/...`)
//! 4. Pure-`stat` read of `$RUSTUP_HOME` (or `$HOME/.rustup`): `$RUSTUP_TOOLCHAIN`, then `default_toolchain = "..."`
//!    parsed from `settings.toml` in plain Rust, then scanning `toolchains/*` if the default lacks `rust-src`
//! 5. Cold fallback (only if all `stat` probes miss): compile-time `CONCORDE_SYSROOT` hint or `rustc --print sysroot`.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const MISSING_RUST_SRC: &str =
    "Rust standard library sources (rust-src) not found; run 'rustup component add rust-src' or pass '--sysroot <path>'";

const LIBRARY_REL: &str = "lib/rustlib/src/rust/library";

/// Whether `root` contains Rust standard library sources (`<root>/lib/rustlib/src/rust/library`).
pub fn has_rust_src(root: &Path) -> bool {
    root.join(LIBRARY_REL).is_dir()
}

/// Parses `default_toolchain = "..."` (or `'...'`) from a rustup `settings.toml` string with zero external crates.
fn parse_default_toolchain(toml: &str) -> Option<String> {
    for raw in toml.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        let Some(rest) = line.strip_prefix("default_toolchain") else { continue };
        let Some(rest) = rest.trim_start().strip_prefix('=') else { continue };
        let val = rest.trim();
        let unquoted = val
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| val.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))?;
        if !unquoted.is_empty() {
            return Some(unquoted.to_string());
        }
    }
    None
}

/// Pure-`stat` discovery over explicit inputs (unit-testable across all 5 tiers without mutating process env).
fn resolve_with(
    cli: Option<&Path>,
    env_sysroot: Option<&Path>,
    exe_dir: Option<&Path>,
    rustup_home: Option<&Path>,
    rustup_toolchain: Option<&str>,
    compile_hint: Option<&Path>,
    rustc_fallback: impl FnOnce() -> Option<PathBuf>,
) -> Result<PathBuf, String> {
    // 1. Explicit `--sysroot <dir>`.
    if let Some(p) = cli {
        return if has_rust_src(p) { Ok(p.to_path_buf()) } else { Err(MISSING_RUST_SRC.into()) };
    }
    // 2. `$CONCORDE_SYSROOT` environment variable.
    if let Some(p) = env_sysroot {
        return if has_rust_src(p) { Ok(p.to_path_buf()) } else { Err(MISSING_RUST_SRC.into()) };
    }
    // 3. Standalone release bundle relative to the executable directory.
    if let Some(dir) = exe_dir {
        if let Some(parent) = dir.parent()
            && has_rust_src(parent)
        {
            return Ok(parent.to_path_buf());
        }
        if has_rust_src(dir) {
            return Ok(dir.to_path_buf());
        }
    }
    // 4. Pure-`stat` rustup directory probe (`$RUSTUP_TOOLCHAIN`, then `settings.toml`, then `toolchains/*`).
    if let Some(rh) = rustup_home {
        let tc_dir = rh.join("toolchains");
        if let Some(tc) = rustup_toolchain.filter(|s| !s.is_empty()) {
            let p = tc_dir.join(tc);
            if has_rust_src(&p) {
                return Ok(p);
            }
        }
        if let Ok(settings) = std::fs::read_to_string(rh.join("settings.toml"))
            && let Some(tc) = parse_default_toolchain(&settings)
        {
            let p = tc_dir.join(&tc);
            if has_rust_src(&p) {
                return Ok(p);
            }
        }
        if let Ok(entries) = std::fs::read_dir(&tc_dir) {
            let mut cands: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| has_rust_src(p))
                .collect();
            cands.sort_by(|a, b| {
                let is_stable = |p: &Path| {
                    p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("stable"))
                };
                is_stable(b).cmp(&is_stable(a)).then_with(|| a.cmp(b))
            });
            if let Some(best) = cands.into_iter().next() {
                return Ok(best);
            }
        }
    }
    // 5. Cold fallback: compile-time hint, then `rustc --print sysroot`.
    if let Some(hint) = compile_hint
        && has_rust_src(hint)
    {
        return Ok(hint.to_path_buf());
    }
    if let Some(p) = rustc_fallback()
        && has_rust_src(&p)
    {
        return Ok(p);
    }
    Err(MISSING_RUST_SRC.into())
}

fn spawn_rustc_sysroot() -> Option<PathBuf> {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    let trimmed = s.trim();
    (!trimmed.is_empty()).then(|| PathBuf::from(trimmed))
}

fn discover_default() -> Result<PathBuf, String> {
    let env_sysroot = std::env::var_os("CONCORDE_SYSROOT").filter(|v| !v.is_empty()).map(PathBuf::from);
    let exe_dir = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf));
    let rustup_home = std::env::var_os("RUSTUP_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|h| PathBuf::from(h).join(".rustup")));
    let rustup_toolchain = std::env::var("RUSTUP_TOOLCHAIN").ok();
    let compile_hint = option_env!("CONCORDE_SYSROOT").map(Path::new);
    resolve_with(
        None,
        env_sysroot.as_deref(),
        exe_dir.as_deref(),
        rustup_home.as_deref(),
        rustup_toolchain.as_deref(),
        compile_hint,
        spawn_rustc_sysroot,
    )
}

/// Resolves the active Rust sysroot (cached in `OnceLock` when `--sysroot` is not passed on the CLI).
pub fn resolve(cli_sysroot: Option<&str>) -> Result<PathBuf, String> {
    if let Some(p) = cli_sysroot {
        return resolve_with(Some(Path::new(p)), None, None, None, None, None, || None);
    }
    static CACHED: OnceLock<Result<PathBuf, String>> = OnceLock::new();
    CACHED.get_or_init(discover_default).clone()
}

/// Returns `<sysroot>/lib/rustlib/src/rust/library` and `<sysroot>/lib/rustlib/src/rust/` strip prefix.
pub fn library_paths(cli_sysroot: Option<&str>) -> Result<(String, String), String> {
    let root = resolve(cli_sysroot)?;
    let root_s = root.to_string_lossy();
    Ok((format!("{root_s}/{LIBRARY_REL}"), format!("{root_s}/lib/rustlib/src/rust/")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_sysroot(base: &Path, name: &str) -> PathBuf {
        let p = base.join(name);
        std::fs::create_dir_all(p.join(LIBRARY_REL)).unwrap();
        p
    }

    #[test]
    fn parses_rustup_settings_toml() {
        let toml = "# rustup\nversion = \"12\"\ndefault_toolchain = \"stable-aarch64-apple-darwin\" # comment\n";
        assert_eq!(parse_default_toolchain(toml).as_deref(), Some("stable-aarch64-apple-darwin"));
        assert_eq!(parse_default_toolchain("default_toolchain='nightly-2026-11-02'\n").as_deref(), Some("nightly-2026-11-02"));
        assert_eq!(parse_default_toolchain("# default_toolchain = \"ignored\"\n"), None);
    }

    #[test]
    fn resolves_all_five_portable_sysroot_tiers_without_spawning() {
        let tmp = std::env::temp_dir().join(format!("concorde-sysroot-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let cli = mk_sysroot(&tmp, "cli");
        let env_sr = mk_sysroot(&tmp, "env");
        let bundle = mk_sysroot(&tmp, "bundle");
        let bundle_bin = bundle.join("bin");
        std::fs::create_dir_all(&bundle_bin).unwrap();
        let rustup = tmp.join("rustup");
        let tc_env = mk_sysroot(&rustup, "toolchains/nightly-custom");
        let tc_def = mk_sysroot(&rustup, "toolchains/stable-aarch64-apple-darwin");
        let tc_scan = mk_sysroot(&rustup, "toolchains/beta-aarch64-apple-darwin");
        std::fs::write(rustup.join("settings.toml"), "default_toolchain = \"stable-aarch64-apple-darwin\"\n").unwrap();
        let hint = mk_sysroot(&tmp, "hint");
        let fallback = mk_sysroot(&tmp, "fallback");

        let never_spawn = || -> Option<PathBuf> { panic!("should not spawn rustc when stat probe succeeds") };

        // Tier 1: `--sysroot` overrides everything.
        assert_eq!(
            resolve_with(Some(&cli), Some(&env_sr), Some(&bundle_bin), Some(&rustup), Some("nightly-custom"), Some(&hint), never_spawn).unwrap(),
            cli
        );
        // Tier 2: `$CONCORDE_SYSROOT` overrides bundle & rustup.
        assert_eq!(
            resolve_with(None, Some(&env_sr), Some(&bundle_bin), Some(&rustup), Some("nightly-custom"), Some(&hint), never_spawn).unwrap(),
            env_sr
        );
        // Tier 3: standalone bundle `<exe_dir>/../lib/rustlib/src/rust/library` (and `<exe_dir>/lib/...`).
        assert_eq!(
            resolve_with(None, None, Some(&bundle_bin), Some(&rustup), Some("nightly-custom"), Some(&hint), never_spawn).unwrap(),
            bundle
        );
        assert_eq!(
            resolve_with(None, None, Some(&bundle), Some(&rustup), Some("nightly-custom"), Some(&hint), never_spawn).unwrap(),
            bundle
        );
        // Tier 4a: `$RUSTUP_TOOLCHAIN`.
        let empty_dir = tmp.join("empty_bin");
        std::fs::create_dir_all(&empty_dir).unwrap();
        assert_eq!(
            resolve_with(None, None, Some(&empty_dir), Some(&rustup), Some("nightly-custom"), Some(&hint), never_spawn).unwrap(),
            tc_env
        );
        // Tier 4b: `settings.toml` `default_toolchain`.
        assert_eq!(
            resolve_with(None, None, Some(&empty_dir), Some(&rustup), None, Some(&hint), never_spawn).unwrap(),
            tc_def
        );
        // Tier 4c: scan `toolchains/*` when `default_toolchain` lacks `rust-src` (prefers `stable*` then sorted).
        std::fs::write(rustup.join("settings.toml"), "default_toolchain = \"missing-toolchain\"\n").unwrap();
        assert_eq!(
            resolve_with(None, None, Some(&empty_dir), Some(&rustup), None, Some(&hint), never_spawn).unwrap(),
            tc_def
        );
        std::fs::remove_dir_all(&tc_def).unwrap();
        std::fs::remove_dir_all(&tc_env).unwrap();
        assert_eq!(
            resolve_with(None, None, Some(&empty_dir), Some(&rustup), None, Some(&hint), never_spawn).unwrap(),
            tc_scan
        );
        // Tier 5a: compile-time hint when rustup has no `rust-src`.
        let empty_rustup = tmp.join("empty_rustup");
        std::fs::create_dir_all(&empty_rustup).unwrap();
        assert_eq!(
            resolve_with(None, None, Some(&empty_dir), Some(&empty_rustup), None, Some(&hint), never_spawn).unwrap(),
            hint
        );
        // Tier 5b: `rustc --print sysroot` fallback only when all `stat` probes miss.
        let mut spawned = false;
        let got = resolve_with(None, None, Some(&empty_dir), Some(&empty_rustup), None, None, || {
            spawned = true;
            Some(fallback.clone())
        })
        .unwrap();
        assert!(spawned);
        assert_eq!(got, fallback);
        // Missing everywhere -> exact helpful error message.
        let err = resolve_with(None, None, Some(&empty_dir), Some(&empty_rustup), None, None, || None).unwrap_err();
        assert_eq!(err, MISSING_RUST_SRC);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
