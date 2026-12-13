//! Concorde as the compiler under test (`concorde-testkit sweep`, M4 in `docs/LOWER.md`).
//!
//! Every selected case is built with `concorde build` (single-file program, std, the case's edition and `--cfg`s),
//! run, and compared with the cached rustc result: exit status (signal included), stdout, and the panic messages on
//! stderr (`thread '..' panicked at ..` and the message line after it). Nondeterministic cases (the oracle saw
//! different output in repeated runs) are held to the exit status only, as `run_differential` does.
//!
//! One `concorde build` runs at a time: each holds the GPU (one process at a time does, through the cross-process
//! lock) and many CPU threads. The worker threads take cases in order; a worker waits for the build lock, builds,
//! releases it, then runs the program and compares while the next worker builds. Reference results come from the
//! oracle cache (computed in the worker when missing, beside the builds).
//!
//! A case's library aux crates (`aux-build`, `aux-crate`) are built as compiletest builds them (`aux.rs`: a library
//! manifest each, compiled from source in the case's own build). What Concorde cannot attempt is skipped and counted
//! by reason, never dropped: proc macros and aux binaries, C libraries other than libSystem and compiletest's
//! `rust_test_helpers` (built with clang as a dylib the driver links: `test_helpers_dir`), and flags that change
//! behavior in ways the driver has no option for. `--test` goes to the driver (libtest's harness); the run gets the
//! case's `run-flags` and one libtest thread, as the reference's does, and is compared the same way (libtest's
//! `finished in` time masked). Optimized builds go to the driver's `-O` / `-C opt-level`, `-C debug-assertions` and
//! `-C overflow-checks`. Unwinding (`needs-unwind`, `catch_unwind`) is attempted since phase 2 (`docs/LOWER.md`,
//! "Panics"). Flags without an effect on a correct program's behavior (MIR optimization levels, codegen units, LTO,
//! debug info, lints, the next solver, ...) are ignored.
//!
//! Before every build the GPU tripwire (`$TMPDIR/concorde-gpu.tripped`, docs/ARCHITECTURE.md "GPU safety") is checked;
//! once it exists no further build starts and the remaining cases are recorded as `not-run`.

use crate::case::TestCase;
use crate::json::Json;
use crate::normalize::normalize;
use crate::options::Options;
use crate::oracle::{self, Expected};
use crate::proc::{self, Captured};
use crate::report::category_of;
use crate::{paths, rustc};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Outcomes, in the order the summary lists them.
pub const OUTCOMES: &[&str] = &[
    "pass",
    "build-error",
    "build-timeout",
    "stub-reached",
    "crash",
    "wrong-exit",
    "wrong-output",
    "wrong-panic",
    "run-timeout",
    "skip",
    "not-run",
    "oracle-fail",
];

#[derive(Clone, Debug)]
pub struct SweepCfg {
    /// The `concorde` binary.
    pub concorde: PathBuf,
    /// Worker threads (builds are serialized; runs and missing oracle results go in parallel).
    pub jobs: usize,
    pub build_timeout: Duration,
    pub run_timeout: Duration,
    /// Each outcome is also appended here as it is decided (a long sweep's progress, readable while it runs).
    pub partial: Option<PathBuf>,
}

impl SweepCfg {
    pub fn new(concorde: PathBuf) -> SweepCfg {
        SweepCfg {
            concorde,
            jobs: 6,
            build_timeout: Duration::from_secs(120),
            run_timeout: rustc::RUN_TIMEOUT,
            partial: None,
        }
    }
}

/// `target/release/concorde` of this repo.
pub fn default_binary() -> PathBuf {
    paths::repo_root().join("target/release/concorde")
}

/// One case's result (a line of `<name>.concorde.jsonl`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Outcome {
    pub id: String,
    /// Directory under `tests/ui`.
    pub category: String,
    /// One of [`OUTCOMES`].
    pub outcome: String,
    /// The group within the outcome: skip reason, build error kind, stub name, signal, ...
    pub sub: String,
    pub detail: String,
    pub build_ms: u64,
    pub run_ms: u64,
    /// Functions reachable from `main` that the build stubbed (its warning), or 0.
    pub reach_stubs: u64,
}

impl Outcome {
    fn new(case: &TestCase, outcome: &str, sub: impl Into<String>, detail: impl Into<String>) -> Outcome {
        Outcome {
            id: case.id(),
            category: category_of(&case.path),
            outcome: outcome.to_string(),
            sub: sub.into(),
            detail: detail.into(),
            ..Default::default()
        }
    }

    pub fn to_json(&self) -> Json {
        Json::obj(vec![
            ("id", Json::str(&self.id)),
            ("category", Json::str(&self.category)),
            ("outcome", Json::str(&self.outcome)),
            ("sub", Json::str(&self.sub)),
            ("detail", Json::str(&self.detail)),
            ("build_ms", Json::Int(self.build_ms as i64)),
            ("run_ms", Json::Int(self.run_ms as i64)),
            ("reach_stubs", Json::Int(self.reach_stubs as i64)),
        ])
    }

    pub fn from_json(j: &Json) -> Option<Outcome> {
        let n = |k: &str| j.get(k).and_then(Json::as_i64).unwrap_or(0) as u64;
        Some(Outcome {
            id: j.str_field("id")?,
            category: j.str_field("category").unwrap_or_default(),
            outcome: j.str_field("outcome")?,
            sub: j.str_field("sub").unwrap_or_default(),
            detail: j.str_field("detail").unwrap_or_default(),
            build_ms: n("build_ms"),
            run_ms: n("run_ms"),
            reach_stubs: n("reach_stubs"),
        })
    }
}

pub fn results_path(name: &str) -> PathBuf {
    paths::results_dir().join(format!("{name}.concorde.jsonl"))
}

pub fn save(path: &Path, outs: &[Outcome]) -> Result<(), String> {
    let mut text = String::new();
    for o in outs {
        o.to_json().write(&mut text);
        text.push('\n');
    }
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    fs::write(path, text).map_err(|e| format!("write {}: {e}", path.display()))
}

pub fn load(path: &Path) -> Result<Vec<Outcome>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| Outcome::from_json(&Json::parse(l)?).ok_or_else(|| "malformed sweep record".to_string()))
        .collect()
}

/// Replace the outcomes of `newer`'s ids in `base` (a rerun of some cases), keeping `base`'s order; ids `base` lacks
/// are appended.
pub fn merge(base: &mut Vec<Outcome>, newer: Vec<Outcome>) {
    let mut at: BTreeMap<String, usize> = base.iter().enumerate().map(|(i, o)| (o.id.clone(), i)).collect();
    for o in newer {
        match at.get(&o.id) {
            Some(&i) => base[i] = o,
            None => {
                at.insert(o.id.clone(), base.len());
                base.push(o);
            }
        }
    }
}

/// Whether the source names `word` as a whole identifier.
fn mentions(src: &str, word: &str) -> bool {
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    src.match_indices(word).any(|(i, _)| {
        !src[..i].chars().next_back().is_some_and(ident) && !src[i + word.len()..].chars().next().is_some_and(ident)
    })
}

/// Cases whose `concorde build` set off the GPU watchdog (`docs/LOWER.md`, M4): never built again by a sweep until the
/// cause is found and fixed, since retrying stacks runaway kernels (`docs/ARCHITECTURE.md`, "GPU safety"). Empty
/// since 2026-12-12: the two cases that tripped the 5 s wait-abort (`pattern/match-struct-var-having-boxed-field.rs`,
/// `binding/pat-ranges.rs`) built alone without a trip (0.39 s and 0.09 s), once every command buffer was bounded.
const GPU_TRIPPED: &[&str] = &[];

/// C libraries every Concorde executable links anyway (libSystem holds them).
const SYSTEM_LIBS: &[&str] = &["c", "System", "m", "dl", "pthread", "util", "resolv"];

/// The C library of compiletest's auxiliary directory (`tests/auxiliary/rust_test_helpers.c`).
const HELPERS: &str = "rust_test_helpers";

/// The directory holding `librust_test_helpers.dylib`, built (once per process, again when the C file is newer) with
/// clang from `tests/auxiliary/rust_test_helpers.c`, as compiletest builds its static library; the driver links it
/// with `-L` (and the case's `#[link(name = "rust_test_helpers")]` or `-l`).
pub fn test_helpers_dir() -> Result<PathBuf, String> {
    static DIR: std::sync::OnceLock<Result<PathBuf, String>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        let dir = paths::work_dir().join("native");
        let lib = dir.join(format!("lib{HELPERS}.dylib"));
        let src = paths::rust_tests_dir().join(format!("tests/auxiliary/{HELPERS}.c"));
        let mtime = |p: &Path| fs::metadata(p).and_then(|m| m.modified()).ok();
        if mtime(&lib).is_none() || mtime(&lib) < mtime(&src) {
            fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            // Built beside the final name and renamed: another sweep may be building it too.
            let tmp = dir.join(format!("lib{HELPERS}.{}.dylib", std::process::id()));
            let out = Command::new("clang")
                .args(["-shared", "-O2", "-o"])
                .arg(&tmp)
                .arg(&src)
                .output()
                .map_err(|e| format!("clang: {e}"))?;
            if !out.status.success() {
                return Err(format!("clang {HELPERS}.c: {}", String::from_utf8_lossy(&out.stderr)));
            }
            fs::rename(&tmp, &lib).map_err(|e| e.to_string())?;
        }
        Ok(dir)
    })
    .clone()
}

/// The first `#[link(name = "..")]` naming a library outside libSystem.
fn foreign_lib(src: &str) -> Option<String> {
    for (i, _) in src.match_indices("#[link(") {
        let rest = &src[i..src.len().min(i + 200)];
        let Some(n) = rest.find("name") else { continue };
        let after = rest[n + 4..].trim_start().strip_prefix('=').map(str::trim_start);
        let Some(q) = after.and_then(|a| a.strip_prefix('"')) else { continue };
        let name = q.split('"').next().unwrap_or("");
        if !SYSTEM_LIBS.contains(&name) {
            return Some(name.to_string());
        }
    }
    None
}

/// Codegen (`-C`) options without an effect on a correct program's behavior here.
const C_IGNORED: &[&str] = &[
    "codegen-units",
    "control-flow-guard",
    "debuginfo",
    "default-linker-libraries",
    "embed-bitcode",
    "force-frame-pointers",
    "force-unwind-tables",
    "incremental",
    "link-dead-code",
    "llvm-args",
    "lto",
    "metadata",
    "no-prepopulate-passes",
    "passes",
    "prefer-dynamic",
    "relocation-model",
    "rpath",
    "split-debuginfo",
    "strip",
    "symbol-mangling-version",
    "target-cpu",
    "target-feature",
    "unsafe-allow-abi-mismatch",
];

/// Unstable (`-Z`) options without an effect on a correct program's behavior here.
const Z_IGNORED: &[&str] = &[
    "contract-checks",
    "cross-crate-inline-threshold",
    "deduplicate-diagnostics",
    "export-executable-symbols",
    "force-unstable-if-unmarked",
    "human-readable-cgu-names",
    "incremental-verify-ich",
    "inline-in-all-cgus",
    "inline-mir",
    "inline-mir-hint-threshold",
    "inline-mir-threshold",
    "layout-seed",
    "link-directives",
    "link-native-libraries",
    "lint-mir",
    "macro-backtrace",
    "maximal-hir-to-mir-coverage",
    "mir-enable-passes",
    "mir-include-spans",
    "mir-opt-level",
    "next-solver",
    "polonius",
    "randomize-layout",
    "share-generics",
    "threads",
    "thinlto",
    "trim-diagnostic-paths",
    "unleash-the-miri-inside-of-you",
    "unstable-options",
    // How proc macros print spans and which file a remapped span names: compile-time output, not the program's.
    "span-debug",
    "translate-remapped-path-to-local-path",
    "validate-mir",
    "verbose-internals",
    "verify-llvm-ir",
];

/// The `concorde build` arguments for a case (edition, `--cfg`s, the native search path `helpers`: the directory of
/// `rust_test_helpers` or why there is none), or why it cannot be attempted.
pub fn plan(case: &TestCase, o: &Options, src: &str, helpers: Result<&Path, &str>) -> Result<Vec<String>, String> {
    if GPU_TRIPPED.contains(&case.path.as_str()) {
        return Err("tripped the GPU watchdog (not built again until fixed)".into());
    }
    // Library and proc-macro aux crates are built (`aux::plan`, `sweep_one`); aux binaries are not yet.
    if !case.aux_bin.is_empty() {
        return Err("aux-bin".into());
    }
    let mut args = vec![];
    // As compiletest, every case gets the directory of `rust_test_helpers` as a native search path (`test_helpers_dir`;
    // without clang, only the cases that name the library are skipped).
    let mut native = vec![];
    match (foreign_lib(src), helpers) {
        (Some(lib), _) if lib != HELPERS => return Err(format!("links a C library ({lib})")),
        (Some(_), Err(e)) => return Err(format!("links a C library ({HELPERS}): {e}")),
        (_, Ok(dir)) => native.extend(["-L".to_string(), dir.to_string_lossy().into_owned()]),
        (None, Err(_)) => {}
    }
    args.push("--edition".to_string());
    args.push(o.edition.clone().unwrap_or_else(|| "2015".to_string()));
    args.append(&mut native);
    if let Some(r) = o.cfg_revision() {
        args.push("--cfg".to_string());
        args.push(r);
    }
    let flags: Vec<String> = case.compile_flags.iter().map(|f| o.substitute(f)).collect();
    translate_flags(&flags, &mut args, false)?;
    Ok(args)
}

/// rustc's `flags` (a test's or an aux crate's `compile-flags`) as `concorde build` arguments appended to `args`, whose
/// second entry is the edition; `Err` names the first flag the driver has no equivalent for.
pub fn translate_flags(flags: &[String], args: &mut Vec<String>, lib: bool) -> Result<(), String> {
    let flags: Vec<String> = flags.to_vec();
    let mut i = 0;
    while i < flags.len() {
        let f = flags[i].as_str();
        // Flags with a separate value: take it.
        let mut value = |prefix: &str| -> Option<String> {
            if f == prefix {
                i += 1;
                flags.get(i).cloned()
            } else {
                f.strip_prefix(prefix).map(|v| v.trim_start_matches('=').to_string())
            }
        };
        if let Some(v) = value("--cfg") {
            args.push("--cfg".to_string());
            args.push(v);
        } else if value("--check-cfg").is_some() || value("--cap-lints").is_some() {
        } else if let Some(v) = value("--edition") {
            args[1] = v;
        } else if f == "-O" {
            // The driver takes rustc's optimization level, debug assertions and overflow checks (and their defaults).
            args.push("-O".to_string());
        } else if f == "-g" || f == "--verbose" {
        } else if f == "--test" {
            args.push("--test".to_string());
        } else if let Some(v) = value("-C") {
            let (name, val) = match v.split_once('=') {
                Some((n, v)) => (n.replace('_', "-"), Some(v.to_string())),
                None => (v.replace('_', "-"), None),
            };
            match name.as_str() {
                "opt-level" | "debug-assertions" | "overflow-checks" => {
                    args.push("-C".to_string());
                    args.push(match val {
                        Some(v) => format!("{name}={v}"),
                        None => name.clone(),
                    });
                }
                // Unwinding is the default; the driver takes `-C panic=abort` as rustc does.
                "panic" if val.as_deref() == Some("unwind") => {}
                "panic" if val.as_deref() == Some("abort") => {
                    args.push("-C".to_string());
                    args.push("panic=abort".to_string());
                }
                n if C_IGNORED.contains(&n) => {}
                n => return Err(format!("flag: -C {n}")),
            }
        } else if let Some(v) = value("-Z") {
            let (name, val) = match v.split_once('=') {
                Some((n, v)) => (n.replace('_', "-"), Some(v.to_string())),
                None => (v.replace('_', "-"), None),
            };
            match name.as_str() {
                n if Z_IGNORED.contains(&n) => {}
                // The driver takes `-Z panic-abort-tests` (with `-C panic=abort`: each test in a child process).
                "panic-abort-tests" => {
                    args.push("-Z".to_string());
                    args.push(name.clone());
                }
                // The driver takes `-Z ub-checks` (the user crate's `ub_checks` cfg).
                "ub-checks" => {
                    args.push("-Z".to_string());
                    args.push(match val {
                        Some(v) => format!("{name}={v}"),
                        None => name.clone(),
                    });
                }
                "crate-attr" if val.as_deref().is_some_and(|a| a.starts_with("feature(")) => {}
                n => return Err(format!("flag: -Z {n}")),
            }
        } else if value("-D").is_some() || value("-A").is_some() || value("-W").is_some() || value("-F").is_some() {
            // Lint levels.
        } else if let Some(v) = value("--crate-type") {
            // An aux crate is always built as a library (`aux::plan`); the test itself only as a program.
            if v != "bin" && !lib {
                return Err(format!("flag: --crate-type {v}"));
            }
        } else if let Some(v) = value("--remap-path-prefix") {
            // What `file!` and panic locations show (compiletest's `{{src-base}}` substituted by `plan`).
            args.extend(["--remap-path-prefix".to_string(), v]);
        } else if let Some(v) = value("--remap-path-scope") {
            args.extend(["--remap-path-scope".to_string(), v]);
        } else if let Some(v) = value("--env-set") {
            // What `env!` and proc macros' `tracked::env_var` read first.
            args.extend(["--env-set".to_string(), v]);
        } else if let Some(v) = value("--crate-name") {
            args.extend(["--crate-name".to_string(), v]);
        } else if let Some(v) = value("--extern") {
            // `--extern name` (found in the aux directory, `-L`) or `--extern name=path`.
            args.extend(["--extern".to_string(), v]);
        } else if let Some(v) = value("-l") {
            if v.rsplit('=').next() != Some(HELPERS) || !args.iter().any(|a| a == "-L") {
                return Err("links a C library (-l)".into());
            }
            args.extend(["-l".to_string(), HELPERS.to_string()]);
        } else {
            let name = f.split('=').next().unwrap_or(f);
            return Err(format!("flag: {name}"));
        }
        i += 1;
    }
    Ok(())
}

/// Why a `concorde build` failed, as a short group name (no instance names or numbers).
pub fn build_error_kind(stderr: &str) -> String {
    let line = stderr
        .lines()
        .find(|l| l.starts_with("concorde: error:") || l.starts_with("concorde: internal error:"))
        .unwrap_or_else(|| stderr.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or(""));
    if let Some(m) = line.strip_prefix("concorde: internal error:") {
        return format!("internal error: {}", group(m));
    }
    let msg = line.strip_prefix("concorde: error:").unwrap_or(line).trim();
    if msg.contains("which libSystem does not define") {
        return "link: symbol libSystem lacks".into();
    }
    if let Some(rest) = msg.strip_prefix("lowering ") {
        // `lowering <instance>: <reason>`; instance names hold `: ` only inside brackets.
        let reason = split_after_instance(rest);
        return format!("lower: {}", group(reason));
    }
    group(msg)
}

/// The text after `<instance>: ` in a lowering error (instance names may contain `::` and `: ` inside `<..>`).
fn split_after_instance(s: &str) -> &str {
    let mut depth = 0i32;
    let b = s.as_bytes();
    for i in 0..b.len() {
        match b[i] {
            b'<' | b'[' | b'(' => depth += 1,
            b'>' | b']' | b')' => depth -= 1,
            b':' if depth <= 0 && b.get(i + 1) == Some(&b' ') => return &s[i + 2..],
            _ => {}
        }
    }
    s
}

/// A message reduced to its kind: cut at the first location (`[in ..`, ` at byte`), at a backquote, a path or a type
/// list, digits masked, at most 70 characters.
fn group(msg: &str) -> String {
    let mut m = msg.trim();
    for cut in [" [in ", " at byte", " (", "`", " <", " for "] {
        if let Some(i) = m.find(cut)
            && i > 8
        {
            m = &m[..i];
        }
    }
    // A repeated instance prefix (`foo::bar: checker: ...`): keep from the checker/solver word.
    for key in ["checker: ", "solver: ", "unsupported", "cannot resolve", "no layout"] {
        if let Some(i) = m.find(key) {
            m = &m[i..];
            break;
        }
    }
    let mut out: String = m.chars().map(|c| if c.is_ascii_digit() { '#' } else { c }).collect();
    // `checker: method not found: .unpark on X` -> `checker: method not found`.
    let parts: Vec<&str> = out.split(": ").collect();
    if parts.len() > 2 {
        out = parts[..2].join(": ");
    }
    out.chars().take(70).collect::<String>().trim().to_string()
}

/// The panic messages of a run's stderr: each `thread '..' panicked at ..` line and the message line after it.
pub fn panic_lines(stderr: &str) -> Vec<String> {
    let lines: Vec<&str> = stderr.lines().collect();
    let mut out = vec![];
    for (i, l) in lines.iter().enumerate() {
        if l.starts_with("thread '") && l.contains(" panicked at ") {
            out.push(l.to_string());
            if let Some(m) = lines.get(i + 1) {
                out.push(m.to_string());
            }
        }
    }
    out
}

/// Replace the oracle's scratch directory in recorded output (it ran under another checkout's `corpus/work`).
fn mask_oracle_dir(s: &str, key: &str) -> String {
    let needle = format!("/corpus/work/{}", &key[..24]);
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find(&needle) {
        let start = rest[..i].rfind(|c: char| c.is_whitespace() || c == '"' || c == '\'').map_or(0, |j| j + 1);
        out.push_str(&rest[..start]);
        out.push_str("$OUT");
        rest = &rest[i + needle.len()..];
    }
    out.push_str(rest);
    out
}

fn short(s: &str, n: usize) -> String {
    let t: String = s.chars().take(n).collect();
    if s.chars().count() > n { format!("{t}...") } else { t }
}

fn signal_name(s: i32) -> String {
    match s {
        4 => "SIGILL".into(),
        5 => "SIGTRAP".into(),
        6 => "SIGABRT".into(),
        8 => "SIGFPE".into(),
        9 => "SIGKILL".into(),
        10 => "SIGBUS".into(),
        11 => "SIGSEGV".into(),
        13 => "SIGPIPE".into(),
        n => format!("signal {n}"),
    }
}

/// Compare a run with the reference: `(outcome, sub, detail)`; `pass` when they agree.
fn judge(exp: &Expected, got: &Captured, out_dir: &Path, root: &Path) -> (String, String, String) {
    let r = |o: &str, s: String, d: String| (o.to_string(), s, d);
    let want = exp.run.clone().unwrap_or_default();
    let tail = |s: &str| {
        let l: Vec<&str> = s.lines().collect();
        l[l.len().saturating_sub(4)..].join(" | ")
    };
    if got.timed_out {
        return r("run-timeout", String::new(), format!("ran over {} ms", got.millis));
    }
    if let Some(stub) = got.stderr.lines().find_map(|l| l.strip_prefix("concorde stub: ")) {
        return r("stub-reached", stub.to_string(), short(&tail(&got.stderr), 400));
    }
    let n_exp = |s: &str| mask_oracle_dir(&normalize(s, &oracle::oracle_out_dir(&exp.key), root), &exp.key);
    let n_got = |s: &str| normalize(s, out_dir, root);
    if (got.status, got.signal) != (want.status, want.signal) {
        if let Some(sig) = got.signal {
            return r("crash", signal_name(sig), short(&tail(&got.stderr), 400));
        }
        let sub = format!("exit {:?} want {:?}", got.status, want.status);
        let why = panic_lines(&n_got(&got.stderr)).get(1).cloned().unwrap_or_else(|| tail(&got.stderr));
        return r("wrong-exit", sub, short(&why, 400));
    }
    if !exp.stable {
        return r("pass", String::new(), String::new());
    }
    let (e, g) = (n_exp(&want.stdout), n_got(&got.stdout));
    if e != g {
        let el: Vec<&str> = e.lines().collect();
        let gl: Vec<&str> = g.lines().collect();
        let k = (0..el.len().max(gl.len())).find(|&k| el.get(k) != gl.get(k)).unwrap_or(0);
        let detail = format!(
            "line {}: got {:?} want {:?}",
            k + 1,
            short(gl.get(k).copied().unwrap_or("<none>"), 160),
            short(el.get(k).copied().unwrap_or("<none>"), 160)
        );
        return r("wrong-output", String::new(), detail);
    }
    let (pe, pg) = (panic_lines(&n_exp(&want.stderr)), panic_lines(&n_got(&got.stderr)));
    if pe != pg {
        return r("wrong-panic", String::new(), short(&format!("got {pg:?} want {pe:?}"), 400));
    }
    r("pass", String::new(), String::new())
}

static TRIPPED: AtomicBool = AtomicBool::new(false);

fn tripwire() -> bool {
    if TRIPPED.load(Ordering::Relaxed) {
        return true;
    }
    let p = std::env::temp_dir().join("concorde-gpu.tripped");
    if p.exists() {
        TRIPPED.store(true, Ordering::Relaxed);
        eprintln!("GPU tripwire {} exists: no further builds", p.display());
        return true;
    }
    false
}

/// The symbol of a build error "<fn> calls `_<sym>`, which libSystem does not define" when `librust_test_helpers`
/// (`tests/auxiliary/rust_test_helpers.c`) defines it.
fn helper_symbol(stderr: &str) -> Option<String> {
    let line = stderr.lines().find(|l| l.contains("which libSystem does not define"))?;
    let sym = line.split('`').nth(1)?.strip_prefix('_')?;
    let c = fs::read_to_string(paths::rust_tests_dir().join("tests/auxiliary/rust_test_helpers.c")).ok()?;
    mentions(&c, sym).then(|| sym.to_string())
}

/// The reachable-stub count of a build's warning (`N functions reachable from main failed to compile ..`).
fn reach_stubs(stderr: &str) -> u64 {
    stderr
        .lines()
        .find_map(|l| l.strip_prefix("concorde: warning: "))
        .and_then(|w| w.split_whitespace().next())
        .and_then(|n| n.parse().ok())
        .unwrap_or(0)
}

fn sweep_one(case: &TestCase, cfg: &SweepCfg, ocfg: &oracle::Config, lock: &Mutex<()>) -> Outcome {
    let expected = oracle::get_or_compute(case, ocfg);
    if !expected.pass {
        return Outcome::new(case, "oracle-fail", "", expected.reason);
    }
    let root = paths::rust_tests_dir();
    let src = fs::read_to_string(root.join(&case.path)).unwrap_or_default();
    // Per process too: two sweeps of the same case at once (other agents') removed each other's directory mid-build.
    let out_dir = paths::work_dir().join(format!("sweep-{}-{}", &expected.key[..24], std::process::id()));
    let o = Options::from_case(case, &root, &out_dir);
    let helpers = test_helpers_dir();
    let mut args = match plan(case, &o, &src, helpers.as_deref().map_err(String::as_str)) {
        Ok(a) => a,
        Err(why) => return Outcome::new(case, "skip", why, ""),
    };
    // Library aux crates: a manifest each (no GPU, no lock), then `-L` / `--extern` for the test's build.
    let aux_dir = out_dir.join("aux");
    let aux = match crate::aux::plan(&o, &aux_dir, helpers.as_deref().ok()) {
        Ok(p) => p,
        Err(why) => return Outcome::new(case, "skip", why, ""),
    };
    let _ = fs::remove_dir_all(&out_dir);
    let _ = fs::create_dir_all(&out_dir);
    let mut aux_ms = 0;
    if !aux.steps.is_empty() {
        let _ = fs::create_dir_all(&aux_dir);
        for st in &aux.steps {
            let mut c = Command::new(&cfg.concorde);
            c.current_dir(&root).arg("build").arg(&st.source).args(&st.args).env("CONCORDE_BOOT", "0");
            let b = proc::run(&mut c, cfg.build_timeout);
            aux_ms += b.millis;
            if !b.success() {
                let mut x = Outcome::new(case, "build-error", "aux crate", short(b.stderr.trim(), 400));
                x.build_ms = aux_ms;
                let _ = fs::remove_dir_all(&out_dir);
                return x;
            }
        }
        args.extend(aux.main_args);
    }
    let stem = Path::new(&case.path).file_stem().map_or("test".into(), |s| s.to_string_lossy().into_owned());
    let exe = out_dir.join(stem);
    let build = {
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        if tripwire() {
            let _ = fs::remove_dir_all(&out_dir);
            return Outcome::new(case, "not-run", "GPU tripwire", "");
        }
        let mut c = Command::new(&cfg.concorde);
        // cwd at the corpus root and the path as given, like the reference: `file!()` and panic locations match.
        c.current_dir(&root).arg("build").arg(&case.path).arg("-o").arg(&exe).args(&args);
        c.env("CONCORDE_STUB_TRACE", "1");
        // The test's `rustc-env` (what `env!` / `option_env!` read at compile time), as the reference got it.
        for (k, v) in &o.rustc_env {
            c.env(k, v);
        }
        for k in &o.unset_rustc_env {
            c.env_remove(k);
        }
        let b = proc::run(&mut c, cfg.build_timeout);
        tripwire();
        b
    };
    let mut out = if build.timed_out {
        Outcome::new(case, "build-timeout", "", format!("over {} ms", build.millis))
    } else if !build.success() || !exe.is_file() {
        let detail = short(
            build
                .stderr
                .lines()
                .find(|l| l.starts_with("concorde: error") || l.starts_with("concorde: internal"))
                .unwrap_or(build.stderr.trim()),
            400,
        );
        match helper_symbol(&build.stderr) {
            // A C function of `librust_test_helpers` declared without a `#[link]` the scan saw.
            Some(sym) => Outcome::new(case, "skip", "links a C library (rust_test_helpers)", sym),
            None => Outcome::new(case, "build-error", build_error_kind(&build.stderr), detail),
        }
    } else {
        let t = Instant::now();
        let got = rustc::run_exe(&exe, &o, None, cfg.run_timeout);
        let run_ms = t.elapsed().as_millis() as u64;
        let (outcome, sub, detail) = judge(&expected, &got, &out_dir, &root);
        let mut x = Outcome::new(case, &outcome, sub, detail);
        x.run_ms = run_ms;
        x
    };
    out.build_ms = build.millis + aux_ms;
    out.reach_stubs = reach_stubs(&build.stderr);
    let _ = fs::remove_dir_all(&out_dir);
    out
}

/// Build, run and compare every case of `cases`.
pub fn sweep(cases: &[&TestCase], cfg: &SweepCfg) -> Vec<Outcome> {
    let ocfg = oracle::Config {
        jobs: cfg.jobs,
        force: false,
        compile_timeout: rustc::COMPILE_TIMEOUT,
        run_timeout: cfg.run_timeout,
    };
    let lock = Mutex::new(());
    let partial = cfg.partial.as_ref().and_then(|p| {
        let _ = fs::create_dir_all(p.parent()?);
        fs::File::create(p).ok().map(Mutex::new)
    });
    proc::par_map(cases, cfg.jobs, "sweep", |c| {
        let o = sweep_one(c, cfg, &ocfg, &lock);
        if let Some(f) = &partial {
            use std::io::Write;
            let _ = writeln!(f.lock().unwrap_or_else(|e| e.into_inner()), "{}", o.to_json().to_line());
        }
        o
    })
}

/// The summary tables: totals, outcomes, skip reasons, build error kinds, stubs reached, other groups, and the test
/// directories with the most failures.
pub fn render(outs: &[Outcome], rows: usize) -> String {
    let count = |o: &str| outs.iter().filter(|x| x.outcome == o).count();
    let counted = outs.len() - count("oracle-fail");
    let pass = count("pass");
    let skipped = count("skip") + count("not-run");
    let attempted = counted - skipped;
    let pct = |a: usize, b: usize| if b == 0 { 0.0 } else { a as f64 * 100.0 / b as f64 };
    let mut s = format!(
        "{} cases; {} excluded (rustc itself failed the header); of the {counted} counted: {pass} pass ({:.2}%), \
         {skipped} skipped, {attempted} attempted ({:.2}% of those pass)\n",
        outs.len(),
        count("oracle-fail"),
        pct(pass, counted),
        pct(pass, attempted),
    );
    s.push_str("\noutcome                 cases\n");
    for o in OUTCOMES {
        let n = count(o);
        if n > 0 {
            s.push_str(&format!("  {o:<20} {n:>6}\n"));
        }
    }
    let groups = |o: &str, title: &str, s: &mut String| {
        let mut by: BTreeMap<&str, usize> = BTreeMap::new();
        for x in outs.iter().filter(|x| x.outcome == o) {
            *by.entry(x.sub.as_str()).or_default() += 1;
        }
        if by.is_empty() {
            return;
        }
        let mut v: Vec<_> = by.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
        s.push_str(&format!("\n{title}\n"));
        for (k, n) in v.iter().take(rows) {
            s.push_str(&format!("  {n:>6}  {}\n", if k.is_empty() { "-" } else { k }));
        }
        if v.len() > rows {
            let rest: usize = v[rows..].iter().map(|x| x.1).sum();
            s.push_str(&format!("  {rest:>6}  ({} more groups)\n", v.len() - rows));
        }
    };
    groups("skip", "skipped, by reason", &mut s);
    groups("build-error", "build errors, by kind", &mut s);
    groups("stub-reached", "stubs reached at run time, by function", &mut s);
    groups("crash", "crashes, by signal", &mut s);
    groups("wrong-exit", "wrong exit status", &mut s);
    let mut dirs: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for x in outs.iter().filter(|x| !matches!(x.outcome.as_str(), "oracle-fail" | "skip" | "not-run")) {
        let d = dirs.entry(x.category.as_str()).or_default();
        d.0 += 1;
        d.1 += (x.outcome == "pass") as usize;
    }
    let mut d: Vec<_> = dirs.into_iter().collect();
    d.sort_by(|a, b| (b.1.0 - b.1.1).cmp(&(a.1.0 - a.1.1)).then(a.0.cmp(b.0)));
    s.push_str(&format!("\n{:<28} {:>9} {:>6} {:>6}\n", "test directory (attempted)", "attempted", "pass", "fail"));
    for (k, (n, p)) in d.iter().take(rows) {
        s.push_str(&format!("  {k:<26} {n:>9} {p:>6} {:>6}\n", n - p));
    }
    let built: Vec<u64> = outs.iter().filter(|x| x.build_ms > 0).map(|x| x.build_ms).collect();
    if !built.is_empty() {
        let mut b = built.clone();
        b.sort_unstable();
        s.push_str(&format!(
            "\nconcorde build wall time: {} builds, median {} ms, max {} ms, {:.0} s summed\n",
            b.len(),
            b[b.len() / 2],
            b[b.len() - 1],
            b.iter().sum::<u64>() as f64 / 1e3
        ));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn case(flags: &[&str], conds: &[&str]) -> TestCase {
        TestCase {
            path: "tests/ui/a/b.rs".into(),
            mode: "run-pass".into(),
            compile_flags: flags.iter().map(|s| s.to_string()).collect(),
            conditions: conds.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        }
    }

    fn plan_of(flags: &[&str], src: &str) -> Result<Vec<String>, String> {
        let c = case(flags, &[]);
        plan(&c, &Options::from_case(&c, Path::new("/r"), Path::new("/o")), src, Err("no clang"))
    }

    #[test]
    fn plans_flags() {
        assert_eq!(plan_of(&[], "fn main() {}").unwrap(), ["--edition", "2015"]);
        assert_eq!(
            plan_of(&["--cfg", "foo", "-Zmir-opt-level=3", "-C", "codegen-units=2", "--edition=2021"], "").unwrap(),
            ["--edition", "2021", "--cfg", "foo"]
        );
        assert_eq!(plan_of(&["-O"], "").unwrap(), ["--edition", "2015", "-O"]);
        assert_eq!(
            plan_of(&["-O", "-C", "debug-assertions=yes"], "").unwrap(),
            ["--edition", "2015", "-O", "-C", "debug-assertions=yes"]
        );
        assert_eq!(
            plan_of(&["-C", "debug_assertions=no"], "").unwrap(),
            ["--edition", "2015", "-C", "debug-assertions=no"]
        );
        assert_eq!(plan_of(&["-Copt-level=0"], "").unwrap(), ["--edition", "2015", "-C", "opt-level=0"]);
        assert_eq!(plan_of(&["--test"], "").unwrap(), ["--edition", "2015", "--test"]);
        assert_eq!(
            plan_of(&["--test", "-Zpanic-abort-tests"], "").unwrap(),
            ["--edition", "2015", "--test", "-Z", "panic-abort-tests"]
        );
        assert_eq!(plan_of(&["-Zfmt-debug=none"], "").unwrap_err(), "flag: -Z fmt-debug");
        assert!(plan_of(&[], "use std::panic::catch_unwind;").is_ok());
        assert!(plan_of(&["-C", "panic=unwind"], "").is_ok());
        assert_eq!(plan_of(&["-C", "panic=abort"], "").unwrap(), ["--edition", "2015", "-C", "panic=abort"]);
        assert!(plan_of(&[], "#[link(name = \"foo\", kind = \"static\")]").is_err());
        assert!(plan_of(&[], "#[link(name = \"rust_test_helpers\", kind = \"static\")]").is_err());
        let c = case(&["-lrust_test_helpers"], &[]);
        let o = Options::from_case(&c, Path::new("/r"), Path::new("/o"));
        assert_eq!(
            plan(&c, &o, "", Ok(Path::new("/n"))).unwrap(),
            ["--edition", "2015", "-L", "/n", "-l", "rust_test_helpers"]
        );
        assert!(plan_of(&[], "#[link(name = \"c\")]").is_ok());
        assert!(
            plan(
                &case(&[], &["needs-unwind"]),
                &Options::from_case(&case(&[], &[]), Path::new("/"), Path::new("/")),
                "",
                Err("no clang")
            )
            .is_ok()
        );
    }

    #[test]
    fn groups_build_errors() {
        assert_eq!(
            build_error_kind(
                "concorde: error: lowering a::{impl#0}::wake: a::{impl#0}::wake: checker: method not found: .unpark on X"
            ),
            "lower: checker: method not found"
        );
        assert_eq!(
            build_error_kind("concorde: error: lowering m::main: fields of ! [in E_MATCH at byte [155159, 155205]]"),
            "lower: fields of !"
        );
        assert_eq!(
            build_error_kind("concorde: error: x::count calls `_rust_dbg_call`, which libSystem does not define"),
            "link: symbol libSystem lacks"
        );
    }

    #[test]
    fn panics_and_paths() {
        let e = "thread 'main' (1) panicked at a.rs:1:1:\nboom\nnote: run with\n";
        assert_eq!(panic_lines(e), ["thread 'main' (1) panicked at a.rs:1:1:", "boom"]);
        let key = "0123456789abcdef0123456789abcdef";
        assert_eq!(mask_oracle_dir("exe /x/y/corpus/work/0123456789abcdef01234567/t ok", key), "exe $OUT/t ok");
    }
}
