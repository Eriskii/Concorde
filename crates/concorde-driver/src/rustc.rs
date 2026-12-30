//! rustc-compatible CLI for Cargo (`RUSTC=path/to/concorde cargo build`; `docs/ARCHITECTURE.md`, "Cargo"):
//! `-V`/`-vV`, `--print ..`, library manifest + `.d` dep-info + `--json=artifacts` pipelining, binary/test builds,
//! `-C metadata` crate disambiguators, `#![feature]` E0554 gate (`RUSTC_BOOTSTRAP`), `--error-format=json`, and
//! `-C strip=symbols|true`.

use crate::libs;
use crate::pipeline::{Cfg, OutputKind};
use concorde_load::TargetSpec;
use std::io::Write;
use std::path::{Path, PathBuf};

/// The toolchain this compiler stands in for.
const VERSION: &str = "rustc 1.99.1 (58cf8f9c3 2026-10-13)";

pub(crate) fn compiler_version_str() -> &'static str {
    VERSION
}
const VERBOSE: &str = "binary: rustc\ncommit-hash: 58cf8f9c35b355199727627d07ae34a4e2846d67\ncommit-date: 2026-10-13\n\
                       host: aarch64-apple-darwin\nrelease: 1.99.1\nLLVM version: 23.1.1";
const HOST: &str = TargetSpec::HOST.triple;

/// rustc's options that take a value (as the next argument, after `=` for the long ones, or glued to the short ones).
const WITH_VALUE: &[&str] = &[
    "-o", "-L", "-l", "-C", "-Z", "-A", "-W", "-D", "-F", "--cfg", "--check-cfg", "--crate-name", "--crate-type",
    "--edition", "--emit", "--print", "--out-dir", "--out", "--extern", "--cap-lints", "--error-format", "--json",
    "--color", "--target", "--remap-path-prefix", "--remap-path-scope", "--env-set", "--diagnostic-width", "--sysroot",
    "--std-pack", "--explain", "--codegen", "--allow", "--warn", "--deny", "--forbid", "--force-warn",
    "--extern-location", "--crate-attr", "--unpretty", "--units", "--threads",
    "--superopt-budget", "--superopt-cache", "--pgo-profile",
];

/// Valid `--crate-type` values accepted by rustc and Concorde.
pub const VALID_CRATE_TYPES: &[&str] = &["bin", "lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"];

/// Validates that every `--crate-type` value is one of [`VALID_CRATE_TYPES`].
pub fn validate_crate_types(types: &[String]) -> Result<(), String> {
    for t in types {
        if !VALID_CRATE_TYPES.contains(&t.as_str()) {
            return Err(format!("unknown crate type: `{t}` (valid: {})", VALID_CRATE_TYPES.join(", ")));
        }
    }
    Ok(())
}

/// Expands `@path` response files (one argument per line, matching rustc) up to depth 8.
pub fn expand_response_files(args: &[String]) -> Result<Vec<String>, String> {
    fn expand_into(args: &[String], out: &mut Vec<String>, depth: usize) -> Result<(), String> {
        if depth > 8 {
            return Err("response file nesting limit exceeded".into());
        }
        for a in args {
            if let Some(path) = a.strip_prefix('@').filter(|p| !p.is_empty()) {
                let text = std::fs::read_to_string(path).map_err(|e| format!("failed to read response file `{path}`: {e}"))?;
                let inner: Vec<String> = text.lines().map(|l| l.trim_end_matches('\r').to_string()).filter(|l| !l.is_empty()).collect();
                expand_into(&inner, out, depth + 1)?;
            } else {
                out.push(a.clone());
            }
        }
        Ok(())
    }
    if !args.iter().skip(1).any(|a| a.starts_with('@') && a.len() > 1) {
        return Ok(args.to_vec());
    }
    let mut out = Vec::with_capacity(args.len() + 8);
    if let Some(first) = args.first() {
        out.push(first.clone());
        expand_into(&args[1..], &mut out, 0)?;
    }
    Ok(out)
}

const KNOWN_CODEGEN_OPTS: &[&str] = &[
    "ar", "code-model", "codegen-units", "collapse-macro-debuginfo", "control-flow-guard", "debug-assertions",
    "debuginfo", "default-linker-libraries", "dlltool", "dwarf-version", "embed-bitcode", "extra-filename",
    "force-frame-pointers", "force-unwind-tables", "incremental", "inline-threshold", "instrument-coverage",
    "jump-tables", "link-arg", "link-args", "link-dead-code", "link-self-contained", "linker", "linker-features",
    "linker-flavor", "linker-plugin-lto", "llvm-args", "lto", "metadata", "no-prepopulate-passes", "no-redzone",
    "no-stack-check", "no-vectorize-loops", "no-vectorize-slp", "opt-level", "overflow-checks", "panic", "passes",
    "prefer-dynamic", "pgo-profile", "profile-generate", "profile-use", "relocation-model", "relro-level", "remark",
    "rpath", "save-temps", "soft-float", "split-debuginfo", "strip", "superopt-budget", "symbol-mangling-version",
    "target-cpu", "target-feature", "unsafe-allow-abi-mismatch", "use-sync-unwind",
];

const KNOWN_UNSTABLE_OPTS: &[&str] = &[
    "allow-features", "binary-dep-depinfo", "build-std", "check-cfg", "crate-attr", "dep-info-omit-d-target",
    "dual-proc-macros",
    "dylib-lto", "emit-stack-sizes", "external-macro-backtrace", "fmt-debug", "force-unstable-if-unmarked",
    "function-sections", "hint-mostly-unused", "inline-mir", "location-detail", "macro-backtrace", "mir-opt-level",
    "next-solver", "no-codegen", "no-parallel-llvm", "osx-rpath-install-name", "packed-bundled-libs",
    "panic-abort-tests", "parse-crate-root-only", "polonius", "proc-macro-backtrace", "randomize-layout", "regparm",
    "relro-level", "remap-cwd-prefix", "sanitizer", "share-generics", "split-dwarf-inlining", "src-hash-algorithm",
    "stack-protector", "strict-init-checks", "teach", "terminal-urls", "threads", "time-passes", "tls-model",
    "track-diagnostics", "treat-err-as-bug", "tune-cpu", "ub-checks", "unpretty", "unstable-options",
    "verbose-internals", "verify-llvm-ir", "wasm-c-abi",
];

/// Validates CLI flags (and `-C`/`-Z` option names), rejecting typos and unknown flags while preserving all valid
/// Cargo/rustc/Concorde options.
pub fn validate_args(args: &[String]) -> Result<(), String> {
    let check_kv = |kind: &str, known: &[&str], raw: &str| -> Result<(), String> {
        let key = raw.split_once('=').map_or(raw, |(k, _)| k).replace('_', "-");
        if key.is_empty() || !known.contains(&key.as_str()) {
            return Err(format!("unknown {kind} option: `{key}`"));
        }
        Ok(())
    };
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            break;
        }
        if a == "-" || !a.starts_with('-') {
            i += 1;
            continue;
        }
        if matches!(
            a,
            "-v" | "-V" | "-vV" | "-Vv" | "-h" | "-g" | "-O" | "--version" | "--verbose" | "--help" | "--test"
                | "--fast" | "--timings" | "--dump-ir" | "--no-borrowck" | "--precompiled-std" | "--incremental"
                | "--no-incremental" | "--inc-opt" | "--no-inc-opt" | "--superopt" | "--no-superopt"
                | "--superopt-stats" | "--no-superopt-cache" | "--superopt-oracle" | "--superopt-progress"
                | "--merge-rodata" | "--compact-eh" | "--in-memory" | "--mem"
        ) {
            i += 1;
            continue;
        }
        if let Some(lvl) = a.strip_prefix("-O").filter(|s| !s.is_empty()) {
            if matches!(lvl, "0" | "1" | "2" | "3" | "s" | "S" | "z" | "Z" | "max" | "MAX" | "fast" | "FAST")
                || lvl.bytes().all(|b| b.is_ascii_digit())
            {
                i += 1;
                continue;
            }
            return Err(format!("unrecognized option: `{a}`"));
        }
        if WITH_VALUE.contains(&a) {
            let Some(val) = args.get(i + 1) else {
                return Err(format!("option `{a}` requires a value"));
            };
            if a == "-C" || a == "--codegen" {
                check_kv("codegen", KNOWN_CODEGEN_OPTS, val)?;
            } else if a == "-Z" {
                check_kv("unstable", KNOWN_UNSTABLE_OPTS, val)?;
            }
            i += 2;
            continue;
        }
        if let Some((flag, val)) = a.split_once('=')
            && flag.starts_with("--")
            && (WITH_VALUE.contains(&flag) || matches!(flag, "--incremental" | "--inc-opt"))
        {
            if flag == "--codegen" {
                check_kv("codegen", KNOWN_CODEGEN_OPTS, val)?;
            }
            i += 1;
            continue;
        }
        if a.len() > 2 && a.starts_with('-') && !a.starts_with("--") {
            let short = &a[..2];
            if WITH_VALUE.contains(&short) {
                let val = &a[2..];
                if short == "-C" {
                    check_kv("codegen", KNOWN_CODEGEN_OPTS, val)?;
                } else if short == "-Z" {
                    check_kv("unstable", KNOWN_UNSTABLE_OPTS, val)?;
                }
                i += 1;
                continue;
            }
        }
        return Err(format!("unrecognized option: `{a}`"));
    }
    Ok(())
}

/// Whether the command line is rustc's: `concorde rustc ..`, or a first argument that is not a concorde command.
pub fn wanted(args: &[String]) -> bool {
    !crate::chip_test::is_requested(args)
        && !matches!(
            args.get(1).map(String::as_str),
            None | Some(
                "build"
                    | "check"
                    | "cargo"
                    | "scoreboard"
                    | "precompile-std"
                    | "precompile"
                    | "run"
                    | "watch"
                    | "store"
                    | "pgo-sample"
                    | "superopt-mine"
            )
        )
}

/// Whether `args` is a check-only invocation (`--emit=metadata` without `link`).
pub fn is_check_only(args: &[String]) -> bool {
    let emit = list(args, "--emit");
    if emit.is_empty() {
        return false;
    }
    let has_link = emit.iter().any(|e| e == "link" || e.starts_with("link="));
    let has_meta = emit.iter().any(|e| e == "metadata" || e.starts_with("metadata="));
    !has_link && has_meta
}

fn is_non_primary_dep_mixed_lib_inner(types: &[String], test: bool, has_pkg: bool, is_primary: bool) -> bool {
    !test
        && has_pkg
        && !is_primary
        && types.iter().any(|t| matches!(t.as_str(), "lib" | "rlib"))
        && types.iter().any(|t| matches!(t.as_str(), "cdylib" | "staticlib"))
}

/// Whether `types` represents a non-primary Cargo dependency declaring both a Rust library (`lib`/`rlib`) and a
/// C-ABI library (`cdylib`/`staticlib`, e.g. `iroh`/`iroh-relay` when linked as deps of a binary): downstream Rust
/// crates only consume its `lib`/`rlib` manifest, so compiling full native `cdylib`/`staticlib` artifacts is skipped.
fn is_non_primary_dep_mixed_lib(types: &[String], test: bool) -> bool {
    is_non_primary_dep_mixed_lib_inner(
        types,
        test,
        std::env::var_os("CARGO_PKG_NAME").is_some(),
        std::env::var_os("CARGO_PRIMARY_PACKAGE").is_some(),
    )
}

/// Whether the rustc command line `args` builds a compiled artifact (`bin`, `cdylib`, `staticlib`, `--test`, or a
/// `cargo check` primary library package): versions, print requests, and dependency library manifests do not (nor use
/// the GPU).
pub fn builds_program(args: &[String]) -> bool {
    let prints = crate::long_values(args, "--print");
    if asks_version(args) || (!prints.is_empty() && (prints_end_run(&prints) || input(args).is_none())) {
        return false;
    }
    if args.iter().any(|a| a == "--test") {
        return true;
    }
    let types = list(args, "--crate-type");
    if is_non_primary_dep_mixed_lib(&types, false) {
        return false;
    }
    if types.is_empty() || types.iter().any(|t| matches!(t.as_str(), "bin" | "cdylib" | "staticlib")) {
        return true;
    }
    is_check_only(args) && std::env::var_os("CARGO_PRIMARY_PACKAGE").is_some()
}

/// Whether the command line asks for rustc's version (`-V`, `--version`, `-vV`).
fn asks_version(args: &[String]) -> bool {
    args.iter().any(|a| matches!(a.as_str(), "-V" | "--version" | "-vV" | "-Vv"))
}

/// Whether the print requests `prints` end the run, as in rustc: printing the link's native libraries or arguments
/// needs a build, every other request does not.
fn prints_end_run(prints: &[String]) -> bool {
    prints.iter().all(|p| !p.starts_with("native-static-libs") && !p.starts_with("link-args"))
}

/// Whether `arg` is a `rustc` wrapper prefix (`"rustc"` or a path whose file name is `"rustc"`, e.g. from
/// `RUSTC_WRAPPER=concorde`). Never matches source files such as `"rustc.rs"`.
fn is_rustc_wrapper_prefix(arg: &str) -> bool {
    arg == "rustc" || Path::new(arg).file_name().is_some_and(|n| n == "rustc")
}

/// The arguments after the program name (and after `rustc` or a `RUSTC_WRAPPER` `.../bin/rustc` path, if given).
pub fn args_of(args: &[String]) -> &[String] {
    let skip = if args.get(1).is_some_and(|a| a == "rustc" || (args.len() > 2 && is_rustc_wrapper_prefix(a))) {
        2
    } else {
        1
    };
    args.get(skip..).unwrap_or(&[])
}

/// The input file: the one argument that is neither an option nor an option's value (`-` is standard input).
pub(crate) fn input(args: &[String]) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-" || !a.starts_with('-') {
            return Some(a.to_string());
        }
        // `--opt value` (not `--opt=value`), `-X value` (not `-Xvalue`).
        if WITH_VALUE.contains(&a) {
            i += 1;
        }
        i += 1;
    }
    None
}

/// The values of a rustc list option (`--crate-type a,b --crate-type c`, `--emit`).
fn list(args: &[String], name: &str) -> Vec<String> {
    crate::long_values(args, name).iter().flat_map(|v| v.split(',')).map(|s| s.trim().to_string()).collect()
}

/// How diagnostics and artifacts are reported (`--error-format`, `--json`).
#[derive(Clone, Copy, Default)]
pub struct Report {
    pub json: bool,
    artifacts: bool,
}

impl Report {
    pub fn of(args: &[String]) -> Report {
        let json = crate::long_values(args, "--error-format").last().is_some_and(|f| f.starts_with("json"));
        let artifacts = json && list(args, "--json").iter().any(|j| j == "artifacts");
        Report { json, artifacts }
    }

    /// Splits a leading `E0554: ...`, `[E0428] ...`, or `error[E0428]: ...` prefix into `(code, body)`.
    pub fn split_code(msg: &str) -> (Option<&str>, &str) {
        let m = msg.strip_prefix("error: ").unwrap_or(msg);
        if let Some(rest) = m.strip_prefix("error[")
            && let Some((code, body)) = rest.split_once("]: ")
        {
            return (Some(code), body);
        }
        if let Some(rest) = m.strip_prefix('[')
            && let Some((code, body)) = rest.split_once("] ")
            && code.starts_with('E')
            && code.len() == 5
            && code[1..].bytes().all(|b| b.is_ascii_digit())
        {
            return (Some(code), body);
        }
        if let Some((code, body)) = m.split_once(": ")
            && code.starts_with('E')
            && code.len() == 5
            && code[1..].bytes().all(|b| b.is_ascii_digit())
        {
            return (Some(code), body);
        }
        (None, m)
    }

    /// An error as rustc reports it: a JSON diagnostic (Cargo prints its `rendered` text), or `error: ..` on stderr.
    pub fn error(&self, msg: &str) {
        let (code, msg) = Self::split_code(msg);
        let head = code.map_or_else(|| "error".to_string(), |c| format!("error[{c}]"));
        if self.json {
            let code = code.map_or_else(|| "null".to_string(), |c| format!("{{\"code\":\"{c}\",\"explanation\":null}}"));
            eprintln!(
                "{{\"$message_type\":\"diagnostic\",\"message\":{},\"code\":{code},\"level\":\"error\",\"spans\":[],\
                 \"children\":[],\"rendered\":{}}}",
                json_str(msg),
                json_str(&format!("{head}: {msg}\n\n"))
            );
        } else {
            eprintln!("{head}: {msg}");
        }
    }

    /// rustc's notice that an output is written (`--json=artifacts`): Cargo starts the crates that need only this
    /// crate's metadata when it reads the `metadata` one, so flush stderr immediately after writing each notice.
    fn artifact(&self, path: &Path, emit: &str) {
        if self.artifacts {
            let p = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
            let mut err = std::io::stderr().lock();
            let _ = writeln!(
                err,
                "{{\"$message_type\":\"artifact\",\"artifact\":{},\"emit\":\"{emit}\"}}",
                json_str(&p.to_string_lossy())
            );
            let _ = err.flush();
        }
    }
}

pub fn json_str(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// What the rustc command line asks for.
pub enum Job {
    /// Done (version, prints, a library's outputs), with this exit code.
    Exit(i32),
    /// A program: the build of `cfg`, then `Outputs::finish` with the files its crate read.
    Build(Box<Cfg>, Outputs),
}

struct DeferredManifest {
    base: libs::Manifest,
    root: PathBuf,
    src: String,
}

/// The outputs of a compiled build besides the executable (dep-info, artifact notices, and any deferred `.rmeta`/`.rlib`
/// manifests).
pub struct Outputs {
    pub report: Report,
    dep_info: Option<PathBuf>,
    exe: PathBuf,
    emit_kind: &'static str,
    deferred_manifest: Option<DeferredManifest>,
    extra_manifests: Vec<(PathBuf, &'static str)>,
}

impl Outputs {
    /// After a successful build: builds and writes any deferred manifests (reusing `files` from the front end without
    /// a redundant pre-build `modwalk`), writes the dep-info naming `files`, and emits the artifact notices.
    pub fn finish(&self, files: &[PathBuf]) -> Result<(), String> {
        if !self.extra_manifests.is_empty()
            && let Some(dm) = &self.deferred_manifest
        {
            let text = libs::finalize_manifest_for_files(&dm.base, &dm.root, &dm.src, files).to_text();
            for (p, kind) in &self.extra_manifests {
                std::fs::write(p, &text).map_err(|e| format!("{}: {e}", p.display()))?;
                self.report.artifact(p, kind);
            }
        }
        if let Some(d) = &self.dep_info {
            let mut targets: Vec<PathBuf> = Vec::with_capacity(self.extra_manifests.len() + 1);
            if self.emit_kind == "link" {
                targets.push(self.exe.clone());
            }
            targets.extend(self.extra_manifests.iter().map(|(p, _)| p.clone()));
            if targets.is_empty() {
                targets.push(self.exe.clone());
            }
            write_dep_info(d, &targets, files, &[])?;
            self.report.artifact(d, "dep-info");
        }
        if self.emit_kind == "link" {
            self.report.artifact(&self.exe, "link");
        }
        Ok(())
    }
}

/// rustc's version lines.
fn version(verbose: bool) -> String {
    if !verbose {
        return format!("{VERSION}\n");
    }
    if let Ok(fixed) = std::env::var("CONCORDE_RUSTC_ID") {
        return format!("{VERSION}\n{VERBOSE}\nconcorde: v2 {fixed}\n");
    }
    // This executable's size and modification time: a rebuilt compiler is a different compiler to Cargo.
    let me = std::env::current_exe().ok().and_then(|p| std::fs::metadata(p).ok());
    let id = me.map_or(0, |m| {
        let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
        t.map_or(0, |t| t.as_nanos() as u64) ^ m.len().rotate_left(40)
    });
    format!("{VERSION}\n{VERBOSE}\nconcorde: v2 {id:016x}\n")
}

/// The output file of crate type `ty` for crate `name` with `-C extra-filename` `extra` on `target`.
pub(crate) fn file_name(ty: &str, name: &str, extra: &str, target: TargetSpec) -> String {
    match ty {
        "bin" => format!("{name}{extra}"),
        "lib" | "rlib" => format!("lib{name}{extra}.rlib"),
        "staticlib" => format!("lib{name}{extra}.a"),
        _ if target.is_elf() => format!("lib{name}{extra}.so"),
        _ => format!("lib{name}{extra}.dylib"),
    }
}

/// The portable sysroot of the toolchain whose `rust-src` is compiled.
fn sysroot(cfg: &Cfg) -> Result<String, String> {
    crate::sysroot::resolve(cfg.sysroot.as_deref()).map(|p| p.to_string_lossy().into_owned())
}

/// One `--print` request's text.
fn print(what: &str, args: &[String], cfg: &Cfg, name: &str, types: &[String], extra: &str) -> Result<String, String> {
    Ok(match what {
        "sysroot" => format!("{}\n", sysroot(cfg)?),
        "target-libdir" => format!("{}/lib/rustlib/{}/lib\n", sysroot(cfg)?, cfg.target.triple),
        "host-tuple" => format!("{HOST}\n"),
        "target-list" => TargetSpec::ALL.iter().map(|t| format!("{}\n", t.triple)).collect(),
        "crate-name" => format!("{name}\n"),
        "split-debuginfo" => "off\npacked\nunpacked\n".into(),
        "deployment-target" => {
            if cfg.target.is_darwin() {
                "MACOSX_DEPLOYMENT_TARGET=11.0\n".into()
            } else {
                String::new()
            }
        }
        "native-static-libs" => {
            let mut flags: Vec<String> = Vec::new();
            for l in &cfg.libs {
                flags.push(format!("-l{l}"));
            }
            for f in &cfg.frameworks {
                flags.push(format!("-framework {f}"));
            }
            if cfg.target.is_darwin() {
                flags.extend(["-lSystem".into(), "-lc".into(), "-lm".into()]);
            } else if cfg.target.os == concorde_load::Os::Android {
                flags.extend(["-llog".into(), "-lm".into(), "-ldl".into(), "-lc".into()]);
            } else if cfg.target.is_elf() && !cfg.target.no_std_only {
                flags.extend(["-lgcc_s".into(), "-lutil".into(), "-lrt".into(), "-lpthread".into(), "-lm".into(), "-ldl".into(), "-lc".into()]);
            }
            format!(
                "note: Link against the following native artifacts when linking against this static library. \
                 The order and any duplication can be significant on some platforms.\n\nnote: native-static-libs: {}\n",
                flags.join(" ")
            )
        }
        "link-args" => {
            let mut parts: Vec<String> = Vec::new();
            for d in &cfg.lib_dirs {
                parts.push(format!("-L{d}"));
            }
            for d in &cfg.framework_dirs {
                parts.push(format!("-F{d}"));
            }
            for l in &cfg.libs {
                parts.push(format!("-l{l}"));
            }
            for f in &cfg.frameworks {
                parts.push(format!("-framework {f}"));
            }
            format!("{}\n", parts.join(" "))
        }
        "target-cpus" => {
            if cfg.target.triple.starts_with("x86_64") {
                "Available CPUs for this target:\n    native\n    x86-64\n    x86-64-v2\n    x86-64-v3\n".into()
            } else {
                "Available CPUs for this target:\n    native\n    generic\n    apple-m1\n    apple-m2\n    apple-m3\n    apple-m4\n".into()
            }
        }
        "target-features" => {
            if cfg.target.triple.starts_with("x86_64") {
                "Features supported by concorde for this target:\n    crt-static\n    sse2\n    sse4.2\n    avx\n    avx2\n".into()
            } else {
                "Features supported by concorde for this target:\n    crt-static\n    neon\n    fp16\n    lse\n    aes\n    sha2\n".into()
            }
        }
        "file-names" => types.iter().map(|t| file_name(t, name, extra, cfg.target) + "\n").collect(),
        "cfg" => {
            let mut v: Vec<String> = cfg.target.print_cfg().iter().map(|s| s.to_string()).collect();
            for feat in &cfg.target_features_off {
                let kv = format!("target_feature=\"{feat}\"");
                v.retain(|x| x != &kv);
            }
            v.push(format!("panic=\"{}\"", if cfg.panic_abort { "abort" } else { "unwind" }));
            if cfg.debug_assertions {
                v.push("debug_assertions".into());
            }
            if cfg.static_pie {
                v.push("target_feature=\"crt-static\"".into());
            }
            for feat in &cfg.target_features_on {
                v.push(format!("target_feature=\"{feat}\""));
            }
            if types.iter().any(|t| t == "proc-macro") {
                v.push("proc_macro".into());
            }
            for c in crate::long_values(args, "--cfg") {
                v.push(match c.split_once('=') {
                    Some((k, val)) if !val.starts_with('"') => format!("{k}=\"{val}\""),
                    _ => c.clone(),
                });
            }
            v.sort();
            v.dedup();
            v.iter().map(|s| s.clone() + "\n").collect()
        }
        _ => return Err(format!("unknown print request: `{what}` (concorde prints {})", PRINTS.join(", "))),
    })
}

const PRINTS: &[&str] = &[
    "cfg", "crate-name", "deployment-target", "file-names", "host-tuple", "link-args", "native-static-libs",
    "split-debuginfo", "sysroot", "target-cpus", "target-features", "target-libdir", "target-list",
];

/// The rustc command line `args` (without the program name): a job to run, or what it printed.
pub fn job(args: &[String]) -> Result<Job, (Report, String)> {
    let report = Report::of(args);
    let fail = |e: String| (report, e);
    if asks_version(args) {
        let verbose = args.iter().any(|a| matches!(a.as_str(), "-v" | "--verbose" | "-vV" | "-Vv"));
        print!("{}", version(verbose));
        return Ok(Job::Exit(0));
    }
    validate_args(args).map_err(fail)?;
    let target = crate::parse_target(args).map_err(fail)?;
    let for_compile = builds_program(args);
    // The same settings `concorde build` reads, with rustc's default edition (2015); skip hardware/thread/superopt
    // discovery on non-compiled `--crate-type=lib` manifests and `--print` probes.
    let mut cfg = crate::cli::cfg_of_with_mode(args, 2015, target, for_compile);
    cfg.json_errors = report.json;
    let input = input(args);
    let codegen = crate::codegen_opts(args);
    let extra = codegen.last("extra-filename").flatten().unwrap_or("").to_string();
    let test = cfg.test.is_some();
    let mut types = list(args, "--crate-type");
    validate_crate_types(&types).map_err(fail)?;
    // The crate's source text (standard input: read once, into a file next to the outputs).
    let out_dir = PathBuf::from(cfg.out_dir.clone().unwrap_or_else(|| ".".into()));
    let src = match input.as_deref() {
        Some("-") if crate::long_values(args, "--print").is_empty() => {
            let mut s = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut s).map_err(|e| fail(format!("stdin: {e}")))?;
            Some(s)
        }
        Some("-") | None => None,
        Some(f) => std::fs::read_to_string(f).ok(),
    };
    if types.is_empty() {
        let inferred = src.as_deref().map_or_else(|| "bin".into(), |s| libs::crate_type(s, None));
        types.push(inferred);
        validate_crate_types(&types).map_err(fail)?;
    }
    let name = match input.as_deref() {
        Some("-") | None => cfg.crate_name.clone().unwrap_or_else(|| "rust_out".into()),
        Some(f) => libs::crate_name(Path::new(f), src.as_deref().unwrap_or(""), cfg.crate_name.as_deref()),
    };
    let prints = crate::long_values(args, "--print");
    if !prints.is_empty() {
        let mut out = String::new();
        for p in &prints {
            // `--print what=PATH` writes it to a file.
            let (what, to) = p.split_once('=').map_or((p.as_str(), None), |(w, t)| (w, Some(t)));
            let text = print(what, args, &cfg, &name, &types, &extra).map_err(fail)?;
            match to {
                Some(t) => std::fs::write(t, text).map_err(|e| fail(format!("{t}: {e}")))?,
                None => out.push_str(&text),
            }
        }
        print!("{out}");
        if prints_end_run(&prints) || input.is_none() {
            return Ok(Job::Exit(0));
        }
    }
    let Some(input) = input else { return Err(fail("no input filename given".into())) };
    let file = if input == "-" {
        let p = out_dir.join(format!("{name}{extra}.stdin.rs"));
        std::fs::create_dir_all(&out_dir).map_err(|e| fail(format!("{}: {e}", out_dir.display())))?;
        std::fs::write(&p, src.as_deref().unwrap_or("")).map_err(|e| fail(format!("{}: {e}", p.display())))?;
        p.to_string_lossy().into_owned()
    } else {
        input
    };
    let src = src.unwrap_or_default();
    cfg.file = file.clone();
    cfg.crate_name = Some(name.clone());
    feature_gate(&src, &name, &cfg).map_err(fail)?;
    // `--emit kind[=PATH]`: rustc's default is `link`.
    let mut emit: Vec<(String, Option<String>)> = list(args, "--emit")
        .iter()
        .map(|e| e.split_once('=').map_or((e.clone(), None), |(k, p)| (k.to_string(), Some(p.to_string()))))
        .collect();
    if emit.is_empty() {
        emit.push(("link".into(), None));
    }
    let explicit = |kind: &str| emit.iter().find(|e| e.0 == kind).and_then(|e| e.1.clone()).map(PathBuf::from);
    let wants = |kind: &str| emit.iter().any(|e| e.0 == kind);
    // `-o PATH` names the main output; the others take its stem, in its directory.
    let out = crate::flag_values(args, "-o").pop().map(PathBuf::from);
    let named = |default: String, ext: &str| -> PathBuf {
        match &out {
            Some(o) if ext.is_empty() => o.clone(),
            Some(o) => o.with_extension(ext),
            None => out_dir.join(default),
        }
    };
    let dep_info =
        wants("dep-info").then(|| explicit("dep-info").unwrap_or_else(|| named(format!("{name}{extra}.d"), "d")));
    let meta_path = || {
        explicit("metadata").unwrap_or_else(|| match &out {
            Some(o) if !wants("link") => o.clone(),
            _ => named(format!("lib{name}{extra}.rmeta"), "rmeta"),
        })
    };
    let check_only = !wants("link") && wants("metadata");
    let compiled_kind = if test || types.iter().any(|t| t == "bin") {
        Some((OutputKind::Bin, "bin"))
    } else if is_non_primary_dep_mixed_lib(&types, test) {
        None
    } else if types.iter().any(|t| t == "cdylib") {
        Some((OutputKind::Cdylib, "cdylib"))
    } else if types.iter().any(|t| t == "staticlib") {
        Some((OutputKind::Staticlib, "staticlib"))
    } else {
        None
    };
    let primary_lib_check = compiled_kind.is_none() && check_only && std::env::var_os("CARGO_PRIMARY_PACKAGE").is_some();
    if compiled_kind.is_none() && !primary_lib_check {
        let ty = types
            .iter()
            .find(|t| matches!(t.as_str(), "lib" | "rlib"))
            .or_else(|| types.first())
            .cloned()
            .unwrap_or_else(|| "lib".into());
        // A library: its manifest under each name asked for, nothing compiled.
        let mut written = vec![];
        if wants("link") {
            if let Some(p) = explicit("link") {
                written.push((p, "link"));
            } else if types.is_empty() {
                written.push((named(file_name(&ty, &name, &extra, cfg.target), ""), "link"));
            } else {
                for t in &types {
                    let p = named(file_name(t, &name, &extra, cfg.target), "");
                    if !written.iter().any(|(ep, _)| *ep == p) {
                        written.push((p, "link"));
                    }
                }
            }
        }
        if wants("metadata") {
            written.push((meta_path(), "metadata"));
        }
        let root = std::fs::canonicalize(&cfg.file).map_err(|e| fail(format!("{}: {e}", cfg.file)))?;
        let include_tests = cfg.cfgs.iter().any(|c| c == "test");
        let (m, files, data) = if dep_info.is_some() {
            libs::manifest_of_src_with_files(&cfg, &ty, &root, &src, include_tests).map_err(fail)?
        } else {
            let m = libs::manifest_of_src(&cfg, &ty, &root, &src).map_err(fail)?;
            (m, Vec::new(), Vec::new())
        };
        let text = m.to_text();
        // The metadata first: what Cargo's pipelining waits for.
        written.sort_by_key(|w| w.1 != "metadata");
        for (p, kind) in &written {
            std::fs::write(p, &text).map_err(|e| fail(format!("{}: {e}", p.display())))?;
            report.artifact(p, kind);
        }
        if let Some(d) = &dep_info {
            let targets: Vec<PathBuf> = written.iter().map(|w| w.0.clone()).collect();
            write_dep_info(d, &targets, &files, &data).map_err(fail)?;
            report.artifact(d, "dep-info");
        }
        return Ok(Job::Exit(0));
    }
    let (output_kind, primary_ty) =
        compiled_kind.unwrap_or((OutputKind::Bin, types.first().map(String::as_str).unwrap_or("lib")));
    cfg.output_kind = output_kind;
    cfg.check_only = check_only;
    let need_manifest = check_only || wants("metadata") || types.iter().any(|t| matches!(t.as_str(), "lib" | "rlib"));
    let deferred_manifest = if need_manifest {
        let root = std::fs::canonicalize(&cfg.file).map_err(|e| fail(format!("{}: {e}", cfg.file)))?;
        let base = libs::manifest_base_of_src(&cfg, primary_ty, &root, &src);
        Some(DeferredManifest { base, root, src: src.clone() })
    } else {
        None
    };
    let mut extra_manifests: Vec<(PathBuf, &'static str)> = Vec::new();
    let (exe, emit_kind) = if check_only {
        // `cargo check` (`--emit=metadata` without `link`): runs front + typeck + NLL borrowck, skips lower + codegen.
        let meta = meta_path();
        if deferred_manifest.is_some() {
            extra_manifests.push((meta.clone(), "metadata"));
        }
        (meta, "metadata")
    } else {
        let exe = explicit("link").unwrap_or_else(|| named(file_name(primary_ty, &name, &extra, cfg.target), ""));
        if deferred_manifest.is_some() {
            if wants("metadata") {
                extra_manifests.push((meta_path(), "metadata"));
            }
            for ty in types.iter().filter(|t| matches!(t.as_str(), "lib" | "rlib")) {
                let p = named(file_name(ty, &name, &extra, cfg.target), "");
                if !extra_manifests.iter().any(|(ep, _)| *ep == p) {
                    extra_manifests.push((p, "link"));
                }
            }
        }
        (exe, "link")
    };
    cfg.out = exe.to_string_lossy().into_owned();
    cfg.user_src = Some(src);
    Ok(Job::Build(Box::new(cfg), Outputs { report, dep_info, exe, emit_kind, deferred_manifest, extra_manifests }))
}

/// rustc's E0554 on a stable toolchain: `#![feature]` (also through a `cfg_attr` that holds) in a crate root, unless
/// `RUSTC_BOOTSTRAP` is `1` or lists the crate (`-1` forbids it everywhere).
pub(crate) fn feature_gate(src: &str, name: &str, cfg: &Cfg) -> Result<(), String> {
    if !src.contains("feature") {
        return Ok(());
    }
    let boot = std::env::var("RUSTC_BOOTSTRAP").unwrap_or_default();
    if boot == "1" || boot.split(',').any(|c| c.trim() == name) {
        return Ok(());
    }
    let cfgs = cfg.user_cfgs();
    for attr in inner_attrs(src) {
        if crate::cfgtext::attr_enables_feature(&attr, &cfgs, cfg.target) {
            return Err("E0554: `#![feature]` may not be used on the stable release channel".into());
        }
    }
    Ok(())
}

/// The inner attributes at the head of a crate root (`#![..]`, comments and doc comments skipped), each as its text
/// inside the brackets.
pub(crate) fn inner_attrs(src: &str) -> Vec<String> {
    let b = src.as_bytes();
    let mut v = vec![];
    let mut i = 0;
    // A shebang line is not an attribute.
    if src.starts_with("#!") && !src[2..].trim_start().starts_with('[') {
        i = src.find('\n').unwrap_or(src.len());
    }
    while i < b.len() {
        match b[i] {
            c if c.is_ascii_whitespace() => i += 1,
            b'/' if b.get(i + 1) == Some(&b'/') => i = src[i..].find('\n').map_or(b.len(), |k| i + k),
            b'/' if b.get(i + 1) == Some(&b'*') => {
                // Nested block comments.
                let (mut depth, mut k) = (0usize, i);
                while k + 1 < b.len() {
                    if b[k] == b'/' && b[k + 1] == b'*' {
                        depth += 1;
                        k += 2;
                    } else if b[k] == b'*' && b[k + 1] == b'/' {
                        depth -= 1;
                        k += 2;
                        if depth == 0 {
                            break;
                        }
                    } else {
                        k += 1;
                    }
                }
                i = k.max(i + 2);
            }
            b'#' if src[i + 1..].trim_start().starts_with('!') => {
                let rest = &src[i + 1..];
                let bang = rest.find('!').unwrap_or(0);
                let after = rest[bang + 1..].trim_start();
                if !after.starts_with('[') {
                    break;
                }
                let open = i + 1 + bang + 1 + (rest[bang + 1..].len() - after.len());
                // The matching `]` (strings skipped).
                let (mut depth, mut k, mut in_str) = (0i32, open, false);
                while k < b.len() {
                    match b[k] {
                        b'\\' if in_str => k += 1,
                        b'"' => in_str = !in_str,
                        b'[' if !in_str => depth += 1,
                        b']' if !in_str => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        _ => {}
                    }
                    k += 1;
                }
                v.push(src[open + 1..k.min(b.len())].to_string());
                i = k + 1;
            }
            _ => break,
        }
    }
    v
}

/// A Makefile-style dep-info file, as rustc writes it: one rule per output naming every source, then an empty rule per
/// source (so that a deleted file does not break `make`).
pub fn write_dep_info(path: &Path, targets: &[PathBuf], files: &[PathBuf], data: &[PathBuf]) -> Result<(), String> {
    use std::borrow::Cow;
    use std::fmt::Write as _;
    fn esc(p: &Path) -> Cow<'_, str> {
        let s = p.to_string_lossy();
        if s.contains(' ') { Cow::Owned(s.replace(' ', "\\ ")) } else { s }
    }
    let mut seen: concorde_cpu::FxSet<&Path> =
        concorde_cpu::FxSet::with_capacity_and_hasher(files.len() + data.len(), Default::default());
    let mut deps: Vec<Cow<'_, str>> = Vec::with_capacity(files.len() + data.len());
    let mut all_len = 0usize;
    for p in files.iter().chain(data) {
        if seen.insert(p.as_path()) {
            let e = esc(p);
            all_len += e.len() + 1;
            deps.push(e);
        }
    }
    let mut all = String::with_capacity(all_len);
    for (i, d) in deps.iter().enumerate() {
        if i > 0 {
            all.push(' ');
        }
        all.push_str(d);
    }
    let mut s = String::with_capacity((targets.len() + 2) * (all.len() + 64));
    for t in std::iter::once(path).chain(targets.iter().map(PathBuf::as_path)) {
        let _ = writeln!(s, "{}: {all}\n", esc(t));
    }
    for d in &deps {
        let _ = writeln!(s, "{d}:");
    }
    std::fs::write(path, s.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn finds_the_input() {
        let a = v(&["--crate-name", "foo", "--edition=2021", "src/lib.rs", "--crate-type", "lib", "-C", "metadata=1"]);
        assert_eq!(input(&a).as_deref(), Some("src/lib.rs"));
        assert_eq!(input(&v(&["-", "--crate-name", "___", "--print=file-names"])).as_deref(), Some("-"));
        assert_eq!(input(&v(&["--cfg", "feature=\"x\"", "-L", "d", "-Cfoo=1", "m.rs"])).as_deref(), Some("m.rs"));
        assert_eq!(list(&v(&["--crate-type", "lib,rlib", "--crate-type=bin"]), "--crate-type"), ["lib", "rlib", "bin"]);
        for flags in [
            &["--fast", "m.rs"][..], &["--fast", "--no-borrowck", "m.rs"], &["-O0", "m.rs"], &["-O", "m.rs"],
            &["-O1", "m.rs"], &["-O2", "m.rs"], &["-O3", "m.rs"], &["-O4", "m.rs"], &["-Os", "m.rs"], &["-Oz", "m.rs"],
            &["-C", "opt-level=5", "m.rs"], &["-C", "opt-level=max", "m.rs"], &["-C", "opt-level=fast", "m.rs"],
            &["-C", "opt-level=s", "m.rs"], &["-C", "opt-level=z", "m.rs"],
        ] {
            assert_eq!(input(&v(flags)).as_deref(), Some("m.rs"), "flags={flags:?}");
        }
    }

    #[test]
    fn programs_use_the_gpu() {
        assert!(builds_program(&v(&["--crate-name", "m", "src/main.rs", "--crate-type", "bin"])));
        assert!(builds_program(&v(&["m.rs"])));
        assert!(builds_program(&v(&["--test", "src/lib.rs", "--crate-type", "lib"])));
        assert!(builds_program(&v(&["--crate-name", "c", "src/lib.rs", "--crate-type", "cdylib"])));
        assert!(builds_program(&v(&["--crate-name", "s", "src/lib.rs", "--crate-type", "staticlib"])));
        assert!(!builds_program(&v(&["--crate-name", "l", "src/lib.rs", "--crate-type", "lib"])));
        assert!(!builds_program(&v(&["-vV"])));
        assert!(!builds_program(&v(&["-", "--crate-name", "___", "--print=file-names", "--crate-type", "bin"])));
        assert!(is_check_only(&v(&["--emit=dep-info,metadata", "src/main.rs"])));
        assert!(!is_check_only(&v(&["--emit=dep-info,metadata,link", "src/main.rs"])));
        assert!(!is_check_only(&v(&["src/main.rs"])));
        assert!(!wanted(&v(&["concorde", "cargo", "build"])));
        assert!(!wanted(&v(&["concorde", "check", "src/main.rs"])));
    }

    #[test]
    fn reads_inner_attributes() {
        let src = "#!/usr/bin/env x\n//! doc\n/* a /* b */ */\n#![no_std]\n#! [cfg_attr(docsrs, feature(doc_cfg))]\n\
                   #![doc = \"]\"]\nfn main() {}\n#![late]";
        assert_eq!(inner_attrs(src), ["no_std", "cfg_attr(docsrs, feature(doc_cfg))", "doc = \"]\""]);
    }

    #[test]
    fn dep_info_lists_every_source() {
        let dir = std::env::temp_dir().join(format!("concorde-depinfo-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let d = dir.join("a b.d");
        write_dep_info(&d, &[dir.join("liba.rlib")], &[PathBuf::from("/x/lib.rs"), PathBuf::from("/x/m.rs")], &[])
            .unwrap();
        let t = std::fs::read_to_string(&d).unwrap();
        assert!(t.contains("a\\ b.d: /x/lib.rs /x/m.rs\n"), "{t}");
        assert!(t.contains("liba.rlib: /x/lib.rs /x/m.rs\n"), "{t}");
        assert!(t.ends_with("/x/lib.rs:\n/x/m.rs:\n"), "{t}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prints_all_targets_and_per_target_cfg() {
        let host = Cfg::default();
        let list = print("target-list", &[], &host, "x", &["bin".into()], "").unwrap();
        for t in TargetSpec::ALL {
            assert!(list.lines().any(|l| l == t.triple), "missing {} in target-list", t.triple);
        }
        let linux_args = v(&["--target", "aarch64-unknown-linux-gnu"]);
        let linux_cfg = crate::cfg_of(&linux_args, 2021, TargetSpec::AARCH64_UNKNOWN_LINUX_GNU);
        let cfgs = print("cfg", &linux_args, &linux_cfg, "x", &["bin".into()], "").unwrap();
        assert!(cfgs.contains("target_arch=\"aarch64\"\n"), "{cfgs}");
        assert!(cfgs.contains("target_feature=\"neon\"\n"), "{cfgs}");
        assert!(cfgs.contains("target_os=\"linux\"\n"), "{cfgs}");
        assert!(cfgs.contains("target_env=\"gnu\"\n"), "{cfgs}");
        assert!(!cfgs.contains("target_os=\"macos\""), "{cfgs}");
        let x64_args = v(&["--target", "x86_64-unknown-linux-gnu", "-C", "target-feature=+avx2,-fxsr"]);
        let x64_cfg = crate::cfg_of(&x64_args, 2021, TargetSpec::X86_64_UNKNOWN_LINUX_GNU);
        let x64_cfgs = print("cfg", &x64_args, &x64_cfg, "x", &["bin".into()], "").unwrap();
        assert!(x64_cfgs.contains("target_feature=\"sse2\"\n"), "{x64_cfgs}");
        assert!(x64_cfgs.contains("target_feature=\"avx2\"\n"), "{x64_cfgs}");
        assert!(!x64_cfgs.contains("target_feature=\"fxsr\"\n"), "{x64_cfgs}");
        let musl_args = v(&["--target", "aarch64-unknown-linux-musl", "-C", "target-feature=-crt-static"]);
        let musl_cfg = crate::cfg_of(&musl_args, 2021, TargetSpec::AARCH64_UNKNOWN_LINUX_MUSL);
        let musl_cfgs = print("cfg", &musl_args, &musl_cfg, "x", &["bin".into()], "").unwrap();
        assert!(musl_cfgs.contains("target_feature=\"neon\"\n"), "{musl_cfgs}");
        assert!(!musl_cfgs.contains("target_feature=\"crt-static\"\n"), "{musl_cfgs}");
        let libdir = print("target-libdir", &linux_args, &linux_cfg, "x", &["bin".into()], "").unwrap();
        assert!(libdir.ends_with("/lib/rustlib/aarch64-unknown-linux-gnu/lib\n"), "{libdir}");
        assert_eq!(file_name("dylib", "foo", "", TargetSpec::AARCH64_UNKNOWN_LINUX_GNU), "libfoo.so");
        assert_eq!(file_name("dylib", "foo", "", TargetSpec::HOST), "libfoo.dylib");
        let nsl = print("native-static-libs", &[], &host, "x", &["staticlib".into()], "").unwrap();
        assert!(nsl.contains("native-static-libs:") && nsl.contains("-lSystem"), "{nsl}");
        let android_args = v(&["--target", "aarch64-linux-android"]);
        let android_cfg = crate::cfg_of(&android_args, 2021, TargetSpec::AARCH64_LINUX_ANDROID);
        let android_cfgs = print("cfg", &android_args, &android_cfg, "x", &["cdylib".into()], "").unwrap();
        assert!(android_cfgs.contains("target_os=\"android\"\n"), "{android_cfgs}");
        assert!(android_cfgs.contains("target_env=\"\"\n"), "{android_cfgs}");
        assert!(android_cfgs.contains("target_family=\"unix\"\n"), "{android_cfgs}");
        assert!(android_cfgs.contains("target_feature=\"neon\"\n"), "{android_cfgs}");
        assert!(!android_cfgs.contains("target_os=\"linux\""), "{android_cfgs}");
        assert_eq!(
            file_name("cdylib", "splat_node_android", "", TargetSpec::AARCH64_LINUX_ANDROID),
            "libsplat_node_android.so"
        );
        let android_libdir = print("target-libdir", &android_args, &android_cfg, "x", &["cdylib".into()], "").unwrap();
        assert!(android_libdir.ends_with("/lib/rustlib/aarch64-linux-android/lib\n"), "{android_libdir}");
        let android_nsl = print("native-static-libs", &android_args, &android_cfg, "x", &["staticlib".into()], "").unwrap();
        assert!(android_nsl.contains("-llog") && android_nsl.contains("-lc") && !android_nsl.contains("-lgcc_s"), "{android_nsl}");
        let cpus = print("target-cpus", &[], &host, "x", &["bin".into()], "").unwrap();
        assert!(cpus.contains("apple-m1"), "{cpus}");
        let feats = print("target-features", &[], &host, "x", &["bin".into()], "").unwrap();
        assert!(feats.contains("crt-static"), "{feats}");
    }

    #[test]
    fn validates_flags_crate_types_response_files_and_error_codes() {
        assert!(validate_args(&v(&["--edition=2024", "-O2", "-C", "opt-level=3", "-C", "dwarf-version=4", "-C", "unsafe-allow-abi-mismatch=fixed-x18", "-Z", "ub-checks=no", "a.rs"])).is_ok());
        assert!(validate_args(&v(&[
            "-Omax", "--superopt", "-C", "superopt-budget=250", "--superopt-stats", "--merge-rodata", "--compact-eh",
            "--precompiled-std", "--std-pack", "/tmp/std.cpack", "--incremental", "--incremental=/tmp/inc",
            "--in-memory", "a.rs",
        ])).is_ok());
        assert!(!wanted(&v(&["concorde", "precompile-std"])));
        assert!(!wanted(&v(&["concorde", "precompile", "lib.rs"])));
        assert!(!wanted(&v(&["concorde", "run", "--in-memory", "main.rs"])));
        assert!(!wanted(&v(&["concorde", "watch", "--in-memory", "main.rs"])));
        assert!(validate_args(&v(&["--threads", "4", "--threads=6", "a.rs"])).is_ok());
        assert!(validate_args(&v(&[
            "--superopt-budget", "6h", "--superopt-budget=inf",
            "--superopt-cache", "/tmp/l.db", "--no-superopt-cache",
            "--superopt-oracle", "--superopt-progress", "a.rs",
        ])).is_ok());
        assert_eq!(
            args_of(&v(&["concorde", "/Users/dev/.rustup/toolchains/stable/bin/rustc", "--crate-name", "coda", "src/lib.rs"])),
            v(&["--crate-name", "coda", "src/lib.rs"])
        );
        assert_eq!(args_of(&v(&["concorde", "rustc.rs"])), v(&["rustc.rs"]));
        assert!(validate_args(&v(&["--typo-flag", "a.rs"])).is_err());
        assert!(validate_args(&v(&["-Z", "bogus", "a.rs"])).is_err());
        assert!(validate_args(&v(&["-C", "bogus=1", "a.rs"])).is_err());
        assert!(validate_crate_types(&v(&["bin", "lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"])).is_ok());
        assert!(validate_crate_types(&v(&["bogus"])).is_err());

        assert_eq!(Report::split_code("[E0428] duplicate"), (Some("E0428"), "duplicate"));
        assert_eq!(Report::split_code("error[E0428]: duplicate"), (Some("E0428"), "duplicate"));
        assert_eq!(Report::split_code("E0554: nightly"), (Some("E0554"), "nightly"));
        assert_eq!(Report::split_code("plain error"), (None, "plain error"));

        let dir = std::env::temp_dir().join(format!("concorde-rsp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rsp = dir.join("args.txt");
        std::fs::write(&rsp, "--edition\n2024\n-O2\nmain.rs\n").unwrap();
        let expanded = expand_response_files(&v(&["concorde", "build", &format!("@{}", rsp.display())])).unwrap();
        assert_eq!(expanded, v(&["concorde", "build", "--edition", "2024", "-O2", "main.rs"]));
        assert!(expand_response_files(&v(&["concorde", "@nonexistent-rsp-file-xyz.txt"])).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn infers_inner_crate_type_when_cli_flag_omitted() {
        let dir = std::env::temp_dir().join(format!("concorde-inner-ct-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src_cdylib = dir.join("test_helpers.rs");
        let out_mod = dir.join("libtest_helpers.module");
        std::fs::write(&src_cdylib, "#![crate_type = \"cdylib\"]\n#[no_mangle]\npub extern \"C\" fn f() -> u32 { 7 }\n")
            .unwrap();
        match job(&v(&[src_cdylib.to_str().unwrap(), "-o", out_mod.to_str().unwrap()])) {
            Ok(Job::Build(cfg, _)) => assert_eq!(cfg.output_kind, OutputKind::Cdylib),
            Ok(Job::Exit(c)) => panic!("expected Build(Cdylib), got Exit({c})"),
            Err((_, e)) => panic!("cdylib inner attr job failed: {e}"),
        }

        let src_bin = dir.join("plain_bin.rs");
        let out_bin = dir.join("plain_bin");
        std::fs::write(&src_bin, "fn main() {}\n").unwrap();
        match job(&v(&[src_bin.to_str().unwrap(), "-o", out_bin.to_str().unwrap()])) {
            Ok(Job::Build(cfg, _)) => assert_eq!(cfg.output_kind, OutputKind::Bin),
            Ok(Job::Exit(c)) => panic!("expected Build(Bin), got Exit({c})"),
            Err((_, e)) => panic!("default bin job failed: {e}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn non_primary_dep_mixed_lib_cdylib_predicate() {
        let mixed = v(&["lib", "cdylib"]);
        let mixed_s = v(&["rlib", "staticlib"]);
        let cdylib_only = v(&["cdylib"]);
        let lib_only = v(&["lib"]);
        assert!(is_non_primary_dep_mixed_lib_inner(&mixed, false, true, false));
        assert!(is_non_primary_dep_mixed_lib_inner(&mixed_s, false, true, false));
        assert!(!is_non_primary_dep_mixed_lib_inner(&mixed, false, true, true));
        assert!(!is_non_primary_dep_mixed_lib_inner(&mixed, false, false, false));
        assert!(!is_non_primary_dep_mixed_lib_inner(&mixed, true, true, false));
        assert!(!is_non_primary_dep_mixed_lib_inner(&cdylib_only, false, true, false));
        assert!(!is_non_primary_dep_mixed_lib_inner(&lib_only, false, true, false));
    }
}
