//! rustc's command line, for Cargo (`RUSTC=path/to/concorde cargo build`; docs/ARCHITECTURE.md, "Cargo"):
//! `concorde rustc ARGS`, or `concorde ARGS` whenever the first argument is not one of concorde's own commands.
//!
//! - `-V` / `-vV`: rustc 1.99.1's version lines (the verbose form adds a `concorde:` line naming this executable, so
//!   that Cargo, which hashes them into its fingerprints and `-C metadata`, never takes rustc's artifacts for ours).
//! - `--print ..`: `cfg`, `sysroot`, `file-names`, `crate-name`, `split-debuginfo`, `target-libdir`, `host-tuple`,
//!   `target-list`, `deployment-target`, as rustc prints them; a print request ends the run, as in rustc.
//! - A library (`--crate-type lib`, `rlib`, ...) compiles nothing and touches no GPU: its manifest (`libs.rs`) is
//!   written under every name its `--emit` asks for (`lib<name><extra>.rlib` for `link`, `.rmeta` for `metadata`), its
//!   `.d` dep-info lists every source file of the crate (the loader's walk of its modules alone, cfgs applied), and
//!   `--json=artifacts` gets rustc's artifact notifications (Cargo's pipelining waits for the `metadata` one).
//! - A binary (`--crate-type bin`, `--test`) is the usual build of the whole graph from source; its dep-info lists its
//!   own crate's files.
//! - `-C metadata` (each crate's own, recorded in its manifest) becomes the crate's disambiguator in symbols, so two
//!   crates of one name (two versions, or a dependency named like a crate of the std graph) never share a symbol.
//! - A stable compiler: `#![feature]` in a crate root is error E0554 unless `RUSTC_BOOTSTRAP` allows it for the crate
//!   (what build scripts' nightly probes test).
//! - `--error-format=json`: the build's error as a JSON diagnostic Cargo renders.
//!
//! Everything else rustc takes (`--check-cfg`, `--cap-lints`, `-C debuginfo`, `-C incremental`, `-C strip`, lints,
//! `--diagnostic-width`, ...) is accepted and changes nothing here.

use crate::libs;
use crate::pipeline::Cfg;
use std::io::Write;
use std::path::{Path, PathBuf};

/// The toolchain this compiler stands in for.
const VERSION: &str = "rustc 1.99.1 (58cf8f9c3 2026-10-13)";
const VERBOSE: &str = "binary: rustc\ncommit-hash: 58cf8f9c35b355199727627d07ae34a4e2846d67\ncommit-date: 2026-10-13\n\
                       host: aarch64-apple-darwin\nrelease: 1.99.1\nLLVM version: 23.1.1";
const HOST: &str = "aarch64-apple-darwin";

/// What `rustc --print cfg` prints for this target besides `debug_assertions`, `panic` and `proc_macro` (rustc
/// 1.99.1's list: the unstable cfgs of `concorde_load::cfgset::TARGET_CFG` are not shown).
const PRINT_CFG: &[&str] = &[
    "target_abi=\"\"",
    "target_arch=\"aarch64\"",
    "target_endian=\"little\"",
    "target_env=\"\"",
    "target_family=\"unix\"",
    "target_feature=\"aes\"",
    "target_feature=\"crc\"",
    "target_feature=\"dit\"",
    "target_feature=\"dotprod\"",
    "target_feature=\"dpb\"",
    "target_feature=\"dpb2\"",
    "target_feature=\"fcma\"",
    "target_feature=\"fhm\"",
    "target_feature=\"flagm\"",
    "target_feature=\"fp16\"",
    "target_feature=\"frintts\"",
    "target_feature=\"jsconv\"",
    "target_feature=\"lor\"",
    "target_feature=\"lse\"",
    "target_feature=\"neon\"",
    "target_feature=\"paca\"",
    "target_feature=\"pacg\"",
    "target_feature=\"pan\"",
    "target_feature=\"pmuv3\"",
    "target_feature=\"ras\"",
    "target_feature=\"rcpc\"",
    "target_feature=\"rcpc2\"",
    "target_feature=\"rdm\"",
    "target_feature=\"sb\"",
    "target_feature=\"sha2\"",
    "target_feature=\"sha3\"",
    "target_feature=\"ssbs\"",
    "target_feature=\"vh\"",
    "target_has_atomic=\"128\"",
    "target_has_atomic=\"16\"",
    "target_has_atomic=\"32\"",
    "target_has_atomic=\"64\"",
    "target_has_atomic=\"8\"",
    "target_has_atomic=\"ptr\"",
    "target_has_atomic_primitive_alignment=\"128\"",
    "target_has_atomic_primitive_alignment=\"16\"",
    "target_has_atomic_primitive_alignment=\"32\"",
    "target_has_atomic_primitive_alignment=\"64\"",
    "target_has_atomic_primitive_alignment=\"8\"",
    "target_has_atomic_primitive_alignment=\"ptr\"",
    "target_os=\"macos\"",
    "target_pointer_width=\"64\"",
    "target_vendor=\"apple\"",
    "unix",
];

/// rustc's options that take a value (as the next argument, after `=` for the long ones, or glued to the short ones).
const WITH_VALUE: &[&str] = &[
    "-o",
    "-L",
    "-l",
    "-C",
    "-Z",
    "-A",
    "-W",
    "-D",
    "-F",
    "--cfg",
    "--check-cfg",
    "--crate-name",
    "--crate-type",
    "--edition",
    "--emit",
    "--print",
    "--out-dir",
    "--extern",
    "--cap-lints",
    "--error-format",
    "--json",
    "--color",
    "--target",
    "--remap-path-prefix",
    "--remap-path-scope",
    "--env-set",
    "--diagnostic-width",
    "--sysroot",
    "--explain",
    "--codegen",
    "--allow",
    "--warn",
    "--deny",
    "--forbid",
    "--force-warn",
    "--extern-location",
    "--crate-attr",
    "--unpretty",
    "--units",
];

/// Whether the command line is rustc's: `concorde rustc ..`, or a first argument that is not a concorde command.
pub fn wanted(args: &[String]) -> bool {
    !matches!(args.get(1).map(String::as_str), None | Some("build" | "scoreboard"))
}

/// Whether the rustc command line `args` builds a program (`--crate-type bin`, the default, or `--test`): versions,
/// print requests and libraries do not (nor use the GPU).
pub fn builds_program(args: &[String]) -> bool {
    let prints = crate::long_values(args, "--print");
    if asks_version(args) || (!prints.is_empty() && prints_end_run(&prints)) {
        return false;
    }
    args.iter().any(|a| a == "--test") || list(args, "--crate-type").iter().all(|t| t == "bin")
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

/// The arguments after the program name (and after `rustc`, if given).
pub fn args_of(args: &[String]) -> Vec<String> {
    let skip = if args.get(1).is_some_and(|a| a == "rustc") { 2 } else { 1 };
    args.iter().skip(skip).cloned().collect()
}

/// The input file: the one argument that is neither an option nor an option's value (`-` is standard input).
fn input(args: &[String]) -> Option<String> {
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
    fn of(args: &[String]) -> Report {
        let json = crate::long_values(args, "--error-format").last().is_some_and(|f| f.starts_with("json"));
        let artifacts = json && list(args, "--json").iter().any(|j| j == "artifacts");
        Report { json, artifacts }
    }

    /// An error as rustc reports it: a JSON diagnostic (Cargo prints its `rendered` text), or `error: ..` on stderr.
    pub fn error(&self, msg: &str) {
        let (code, msg) = match msg.strip_prefix("E0554: ") {
            Some(m) => (Some("E0554"), m),
            None => (None, msg),
        };
        let head = match code {
            Some(c) => format!("error[{c}]"),
            None => "error".to_string(),
        };
        if self.json {
            let code = code.map_or("null".to_string(), |c| format!("{{\"code\":\"{c}\",\"explanation\":null}}"));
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
    /// crate's metadata when it reads the `metadata` one.
    fn artifact(&self, path: &Path, emit: &str) {
        if self.artifacts {
            let p = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
            eprintln!(
                "{{\"$message_type\":\"artifact\",\"artifact\":{},\"emit\":\"{emit}\"}}",
                json_str(&p.to_string_lossy())
            );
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

/// The outputs of a program's build besides the executable.
pub struct Outputs {
    pub report: Report,
    dep_info: Option<PathBuf>,
    exe: PathBuf,
}

impl Outputs {
    /// After a successful build: the dep-info naming `files` (the crate's sources), and the artifact notices.
    pub fn finish(&self, files: &[PathBuf]) -> Result<(), String> {
        if let Some(d) = &self.dep_info {
            write_dep_info(d, std::slice::from_ref(&self.exe), files, &[])?;
            self.report.artifact(d, "dep-info");
        }
        self.report.artifact(&self.exe, "link");
        Ok(())
    }
}

/// rustc's version lines.
fn version(verbose: bool) -> String {
    if !verbose {
        return format!("{VERSION}\n");
    }
    // This executable's size and modification time: a rebuilt compiler is a different compiler to Cargo.
    let me = std::env::current_exe().ok().and_then(|p| std::fs::metadata(p).ok());
    let id = me.map_or(0, |m| {
        let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
        t.map_or(0, |t| t.as_nanos() as u64) ^ m.len().rotate_left(40)
    });
    format!("{VERSION}\n{VERBOSE}\nconcorde: v2 {id:016x}\n")
}

/// The output file of crate type `ty` for crate `name` with `-C extra-filename` `extra`.
fn file_name(ty: &str, name: &str, extra: &str) -> String {
    match ty {
        "bin" => format!("{name}{extra}"),
        "lib" | "rlib" => format!("lib{name}{extra}.rlib"),
        "staticlib" => format!("lib{name}{extra}.a"),
        _ => format!("lib{name}{extra}.dylib"),
    }
}

/// The sysroot of the toolchain whose `rust-src` is compiled.
fn sysroot() -> &'static str {
    env!("CONCORDE_SYSROOT")
}

/// One `--print` request's text.
fn print(what: &str, args: &[String], cfg: &Cfg, name: &str, types: &[String], extra: &str) -> Result<String, String> {
    Ok(match what {
        "sysroot" => format!("{}\n", sysroot()),
        "target-libdir" => format!("{}/lib/rustlib/{HOST}/lib\n", sysroot()),
        "host-tuple" | "target-list" => format!("{HOST}\n"),
        "crate-name" => format!("{name}\n"),
        "split-debuginfo" => "off\npacked\nunpacked\n".into(),
        "deployment-target" => "MACOSX_DEPLOYMENT_TARGET=11.0\n".into(),
        "file-names" => types.iter().map(|t| file_name(t, name, extra) + "\n").collect(),
        "cfg" => {
            let mut v: Vec<String> = PRINT_CFG.iter().map(|s| s.to_string()).collect();
            v.push(format!("panic=\"{}\"", if cfg.panic_abort { "abort" } else { "unwind" }));
            if cfg.debug_assertions {
                v.push("debug_assertions".into());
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
    "cfg",
    "crate-name",
    "deployment-target",
    "file-names",
    "host-tuple",
    "split-debuginfo",
    "sysroot",
    "target-libdir",
    "target-list",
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
    if let Some(t) = crate::long_values(args, "--target").last()
        && t != HOST
    {
        return Err(fail(format!("concorde builds for {HOST} only, not `{t}`")));
    }
    // The same settings `concorde build` reads, with rustc's default edition (2015).
    let mut cfg = crate::cfg_of(args, 2015);
    let input = input(args);
    let codegen = crate::codegen_opts(args);
    let extra = codegen.last("extra-filename").flatten().unwrap_or("").to_string();
    let test = cfg.test.is_some();
    let mut types = list(args, "--crate-type");
    if types.is_empty() {
        types.push("bin".into());
    }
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
        if prints_end_run(&prints) {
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
    let lib_type = types.iter().find(|t| *t != "bin").filter(|_| !test).cloned();
    match lib_type {
        Some(ty) => {
            // A library: its manifest under each name asked for, nothing compiled.
            let mut written = vec![];
            if wants("link") {
                // rustc's file of the type: `.rlib`, or `.dylib` for a proc-macro crate (Cargo's `--extern` names it).
                let p = explicit("link").unwrap_or_else(|| named(file_name(&ty, &name, &extra), ""));
                written.push((p, "link"));
            }
            if wants("metadata") {
                let p = explicit("metadata").unwrap_or_else(|| match &out {
                    Some(o) if !wants("link") => o.clone(),
                    _ => named(format!("lib{name}{extra}.rmeta"), "rmeta"),
                });
                written.push((p, "metadata"));
            }
            let root = std::fs::canonicalize(&cfg.file).map_err(|e| fail(format!("{}: {e}", cfg.file)))?;
            let m = libs::manifest_of_src(&cfg, &ty, &root, &src).map_err(fail)?;
            let text = m.to_text();
            // The metadata first: what Cargo's pipelining waits for.
            written.sort_by_key(|w| w.1 != "metadata");
            for (p, kind) in &written {
                std::fs::write(p, &text).map_err(|e| fail(format!("{}: {e}", p.display())))?;
                report.artifact(p, kind);
            }
            if let Some(d) = &dep_info {
                let files = crate_files(&m, &src).map_err(fail)?;
                let targets: Vec<PathBuf> = written.iter().map(|w| w.0.clone()).collect();
                write_dep_info(d, &targets, &files.0, &files.1).map_err(fail)?;
                report.artifact(d, "dep-info");
            }
            Ok(Job::Exit(0))
        }
        None => {
            // A program (or a test): the whole graph compiled from source. Without `link` (`cargo check`), the build
            // still runs (that is the check) and its executable is the `.rmeta` name rustc would write.
            let exe = if wants("link") {
                explicit("link").unwrap_or_else(|| named(file_name("bin", &name, &extra), ""))
            } else {
                explicit("metadata").unwrap_or_else(|| named(format!("lib{name}{extra}.rmeta"), "rmeta"))
            };
            cfg.out = exe.to_string_lossy().into_owned();
            Ok(Job::Build(Box::new(cfg), Outputs { report, dep_info, exe }))
        }
    }
}

/// rustc's E0554 on a stable toolchain: `#![feature]` (also through a `cfg_attr` that holds) in a crate root, unless
/// `RUSTC_BOOTSTRAP` is `1` or lists the crate (`-1` forbids it everywhere).
fn feature_gate(src: &str, name: &str, cfg: &Cfg) -> Result<(), String> {
    let boot = std::env::var("RUSTC_BOOTSTRAP").unwrap_or_default();
    if boot == "1" || boot.split(',').any(|c| c.trim() == name) {
        return Ok(());
    }
    let cfgs = cfg.user_cfgs();
    for attr in inner_attrs(src) {
        if crate::cfgtext::attr_enables_feature(&attr, &cfgs) {
            return Err("E0554: `#![feature]` may not be used on the stable release channel".into());
        }
    }
    Ok(())
}

/// The inner attributes at the head of a crate root (`#![..]`, comments and doc comments skipped), each as its text
/// inside the brackets.
fn inner_attrs(src: &str) -> Vec<String> {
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

/// The source files of the crate `m` describes, as the loader finds them (its modules with its cfgs, `include!`s
/// with a literal path), and its `include_str!` / `include_bytes!` data, without the std graph.
fn crate_files(m: &libs::Manifest, root_src: &str) -> Result<(Vec<PathBuf>, Vec<PathBuf>), String> {
    // Fast path for single-file crates: without `mod` or `include`, the crate has only its root file.
    if !root_src.contains("mod") && !root_src.contains("include") {
        return Ok((vec![m.root.clone()], vec![]));
    }
    let library = format!("{}/lib/rustlib/src/rust/library", sysroot());
    let mut opts = concorde_load::LoadOptions::new(library);
    opts.std = false;
    opts.user = Some(concorde_load::UserCrate {
        name: m.name.clone(),
        root: m.root.clone(),
        edition: m.edition,
        debug: false,
        features: vec![],
        cfgs: m.cfgs.clone(),
    });
    // Single-threaded loader (0 worker threads spawned): Cargo already parallelizes across crates.
    let loader = concorde_load::Loader::new(1)?;
    match loader.load(opts) {
        Ok(ld) => {
            let files = ld.files.iter().map(|f| f.path.clone()).collect();
            let data = ld.data.iter().map(|d| d.path.clone()).collect();
            Ok((files, data))
        }
        // Missing `#[cfg(test)]` / `#[test]` fixtures (e.g. `ruzstd`'s unshipped test corpus) or cfg-gated modules
        // must never fail `.rlib` manifest creation: fall back to walking existing module files for dep-info.
        Err(_) => {
            let include_tests = m.cfgs.iter().any(|c| c == "test");
            let files = crate::modwalk::crate_files_filtered(&m.root, include_tests)
                .into_iter()
                .map(|(p, _)| p)
                .collect();
            Ok((files, vec![]))
        }
    }
}

/// A Makefile-style dep-info file, as rustc writes it: one rule per output naming every source, then an empty rule per
/// source (so that a deleted file does not break `make`).
pub fn write_dep_info(path: &Path, targets: &[PathBuf], files: &[PathBuf], data: &[PathBuf]) -> Result<(), String> {
    let esc = |p: &Path| p.to_string_lossy().replace(' ', "\\ ");
    let mut deps: Vec<String> = files.iter().chain(data).map(|p| esc(p)).collect();
    let mut seen: concorde_cpu::FxSet<String> = concorde_cpu::FxSet::default();
    deps.retain(|d| seen.insert(d.clone()));
    let all = deps.join(" ");
    let mut s = String::with_capacity((targets.len() + 2) * (all.len() + 64));
    for t in std::iter::once(path).chain(targets.iter().map(PathBuf::as_path)) {
        s.push_str(&esc(t));
        s.push_str(": ");
        s.push_str(&all);
        s.push_str("\n\n");
    }
    for d in &deps {
        s.push_str(d);
        s.push_str(":\n");
    }
    let mut f = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    f.write_all(s.as_bytes()).map_err(|e| format!("{}: {e}", path.display()))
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
    }

    #[test]
    fn programs_use_the_gpu() {
        assert!(builds_program(&v(&["--crate-name", "m", "src/main.rs", "--crate-type", "bin"])));
        assert!(builds_program(&v(&["m.rs"])));
        assert!(builds_program(&v(&["--test", "src/lib.rs", "--crate-type", "lib"])));
        assert!(!builds_program(&v(&["--crate-name", "l", "src/lib.rs", "--crate-type", "lib"])));
        assert!(!builds_program(&v(&["-vV"])));
        assert!(!builds_program(&v(&["-", "--crate-name", "___", "--print=file-names", "--crate-type", "bin"])));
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
}
