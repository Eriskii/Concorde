//! Building and running a case with the reference `rustc`.

use crate::directives;
use crate::options::{AuxKind, AuxSpec, Options, aux_deps_of};
use crate::paths;
use crate::proc::{self, Captured};
use std::collections::HashSet;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::Duration;

pub const COMPILE_TIMEOUT: Duration = Duration::from_secs(180);
pub const RUN_TIMEOUT: Duration = Duration::from_secs(30);

/// Bumped when the way the oracle invokes rustc changes, so cached results are not reused.
pub const HARNESS_VERSION: &str = "rustc-harness-v8";

#[derive(Debug, Default)]
pub struct Build {
    pub compile: Captured,
    /// The produced executable (run modes, successful compile).
    pub exe: Option<PathBuf>,
    /// Directory holding built aux crates (for `DYLD_LIBRARY_PATH` at run time).
    pub aux_dir: Option<PathBuf>,
    /// Set when an auxiliary crate failed to build; `compile` then holds that rustc's output.
    pub aux_failed: bool,
}

/// `rustc` with the oracle environment: `RUSTC_BOOTSTRAP=1` (nightly features and `-Z` flags, as the in-tree
/// compiler the suite targets allows), the test's `rustc-env`, cwd at the corpus root.
pub fn command(o: &Options, rustc: &Path) -> Command {
    let mut c = Command::new(rustc);
    c.current_dir(&o.root).env("RUSTC_BOOTSTRAP", "1");
    for (k, v) in &o.rustc_env {
        c.env(k, v);
    }
    for k in &o.unset_rustc_env {
        c.env_remove(k);
    }
    c
}

fn list(dir: &Path) -> HashSet<PathBuf> {
    fs::read_dir(dir).map(|rd| rd.flatten().map(|e| e.path()).collect()).unwrap_or_default()
}

fn crate_artifact(new: &HashSet<PathBuf>, kind: AuxKind) -> Option<PathBuf> {
    let wanted: &[&str] = if kind == AuxKind::ProcMacro { &["dylib"] } else { &["rlib", "dylib"] };
    let mut found: Vec<&PathBuf> = new
        .iter()
        .filter(|p| {
            let name = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            name.starts_with("lib") && p.extension().is_some_and(|e| wanted.contains(&e.to_str().unwrap_or("")))
        })
        .collect();
    found.sort();
    found.first().map(|p| (*p).clone())
}

/// Build `spec` (and the aux crates it depends on) into `aux_out`; returns the artifact path.
fn build_aux_crate(
    o: &Options,
    spec: &AuxSpec,
    aux_out: &Path,
    rustc: &Path,
    done: &mut Vec<(PathBuf, Option<PathBuf>)>,
) -> Result<Option<PathBuf>, Captured> {
    if let Some((_, art)) = done.iter().find(|(p, _)| p == &spec.source) {
        return Ok(art.clone());
    }
    let src = fs::read_to_string(&spec.source).unwrap_or_default();
    let rev = o.revision.as_deref();
    let (builds, procs, no_prefer_dynamic) = aux_deps_of(&src, rev);
    let dir = spec.source.parent().unwrap_or(Path::new("."));
    let mut args: Vec<String> = vec![];
    for b in &builds {
        let dep = AuxSpec { source: dir.join(b), kind: AuxKind::Lib, extern_name: None, modifiers: None };
        build_aux_crate(o, &dep, aux_out, rustc, done)?;
    }
    for p in &procs {
        let stem = Path::new(p).file_stem().map(|s| s.to_string_lossy().replace('-', "_")).unwrap_or_default();
        let dep =
            AuxSpec { source: dir.join(p), kind: AuxKind::ProcMacro, extern_name: Some(stem.clone()), modifiers: None };
        if let Some(art) = build_aux_crate(o, &dep, aux_out, rustc, done)? {
            args.push("--extern".into());
            args.push(format!("{stem}={}", art.display()));
        }
    }
    // The aux file's own edition, compile-flags and rustc-env (compiletest loads aux props separately).
    let mut flags = vec![];
    let mut env = vec![("RUSTC_ICE".to_string(), "0".to_string()), ("RUST_BACKTRACE".to_string(), "short".to_string())];
    let mut unset = vec![];
    for d in directives::scan(&src).iter().filter(|d| d.applies_to(rev)) {
        match d.name.as_str() {
            "edition" => flags.insert(0, format!("--edition={}", directives::edition_of(d.value_trimmed()))),
            "compile-flags" => flags.extend(directives::split_flags(d.value_trimmed())),
            "rustc-env" => env.push(directives::parse_env(d.value.as_deref().unwrap_or(""))),
            "unset-rustc-env" => unset.push(d.value_trimmed().to_string()),
            _ => {}
        }
    }
    let before = list(aux_out);
    let rel = spec.source.strip_prefix(&o.root).unwrap_or(&spec.source).to_path_buf();
    let mut c = command(&Options { rustc_env: env, unset_rustc_env: unset, ..o.clone() }, rustc);
    c.arg(&rel).arg("--out-dir").arg(aux_out).arg("-L").arg(aux_out);
    if let Some(dir) = crate::native::helpers_dir() {
        c.arg("-L").arg(format!("native={}", dir.display()));
    }
    if let Some(r) = o.cfg_revision() {
        c.args(["--cfg", &r]);
    }
    match spec.kind {
        AuxKind::ProcMacro => {
            c.args(["--crate-type", "proc-macro", "--extern", "proc_macro"]);
        }
        AuxKind::Bin => {
            c.args(["--crate-type", "bin"]);
        }
        // compiletest builds aux libraries as dylibs (and links tests with `-C prefer-dynamic`); we build rlibs,
        // which behave the same for the tests that do not inspect linkage. `no-prefer-dynamic` leaves the type alone.
        AuxKind::Lib if !no_prefer_dynamic => {
            c.args(["--crate-type", "lib"]);
        }
        AuxKind::Lib => {}
    }
    c.args(&args).args(crate::sysroot::extern_args(&src)).args(&flags);
    let out = proc::run(&mut c, COMPILE_TIMEOUT);
    if !out.success() {
        return Err(out);
    }
    let new: HashSet<PathBuf> = list(aux_out).difference(&before).cloned().collect();
    let art = crate_artifact(&new, spec.kind);
    done.push((spec.source.clone(), art.clone()));
    Ok(art)
}

/// Build all aux crates of the test; returns the extra rustc args (`-L`, `--extern`).
pub fn build_aux(o: &Options, rustc: &Path) -> Result<(Vec<String>, Option<PathBuf>), Captured> {
    if o.aux.is_empty() {
        return Ok((vec![], None));
    }
    let aux_out = o.out_dir.join("aux");
    let _ = fs::create_dir_all(&aux_out);
    let mut args = vec!["-L".to_string(), aux_out.display().to_string()];
    let mut done = vec![];
    for spec in &o.aux {
        let art = build_aux_crate(o, spec, &aux_out, rustc, &mut done)?;
        if let (Some(name), Some(art)) = (&spec.extern_name, art) {
            let mods = spec.modifiers.as_ref().map(|m| format!("{m}:")).unwrap_or_default();
            args.push("--extern".into());
            args.push(format!("{mods}{name}={}", art.display()));
        }
    }
    Ok((args, Some(aux_out)))
}

/// Build `tests/auxiliary/minicore.rs` the way compiletest does for `add-minicore` tests.
fn build_minicore(o: &Options, rustc: &Path) -> Result<PathBuf, Captured> {
    let rlib = o.out_dir.join("libminicore.rlib");
    let mut c = command(o, rustc);
    c.arg("tests/auxiliary/minicore.rs").args(o.rustc_args());
    c.args(["--crate-type", "rlib", "-Cpanic=abort"]).args(&o.minicore_flags).arg("-o").arg(&rlib);
    let out = proc::run(&mut c, COMPILE_TIMEOUT);
    if out.success() { Ok(rlib) } else { Err(out) }
}

/// Executable files directly in `dir` (not libraries or metadata).
pub fn find_exe(dir: &Path) -> Option<PathBuf> {
    let skip = ["rlib", "rmeta", "dylib", "so", "a", "d", "o", "ll", "s", "bc", "dll", "lib", "pdb"];
    let mut exes: Vec<PathBuf> = fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter(|e| e.metadata().is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0))
        .map(|e| e.path())
        .filter(|p| !p.extension().is_some_and(|x| skip.contains(&x.to_str().unwrap_or(""))))
        .collect();
    exes.sort();
    exes.into_iter().next()
}

/// Compile the case with `rustc`. Check modes emit metadata only; run modes also locate the executable.
pub fn compile(o: &Options, rustc: &Path, timeout: Duration) -> Build {
    let _ = fs::create_dir_all(&o.out_dir);
    let (aux_args, aux_dir) = match build_aux(o, rustc) {
        Ok(v) => v,
        Err(cap) => return Build { compile: cap, aux_failed: true, ..Default::default() },
    };
    let mut extra: Vec<String> = vec![];
    if o.incremental {
        extra.extend(["-C".into(), format!("incremental={}", o.out_dir.join("inc").display())]);
        extra.extend(["-Z".into(), "incremental-verify-ich".into()]);
    }
    if o.add_minicore {
        match build_minicore(o, rustc) {
            Ok(rlib) => {
                extra.extend(["--extern".into(), format!("minicore={}", rlib.display())]);
                extra.extend(["-Cpanic=abort".into(), "-Cforce-unwind-tables=yes".into()]);
            }
            Err(cap) => return Build { compile: cap, aux_failed: true, ..Default::default() },
        }
    }
    let mut c = command(o, rustc);
    let main_src = fs::read_to_string(o.root.join(&o.rel_path)).unwrap_or_default();
    c.arg(&o.rel_path)
        .args(&aux_args)
        .args(crate::sysroot::extern_args(&main_src))
        .args(&extra)
        .args(o.rustc_args())
        .arg("--out-dir")
        .arg(&o.out_dir);
    if o.mode.starts_with("check-") {
        c.arg("--emit=metadata");
    }
    let compile = proc::run(&mut c, timeout);
    let exe = if o.is_run() && compile.success() { find_exe(&o.out_dir) } else { None };
    Build { compile, exe, aux_dir, aux_failed: false }
}

fn target_libdir() -> &'static str {
    static D: OnceLock<String> = OnceLock::new();
    D.get_or_init(|| {
        Command::new(paths::rustc_path())
            .args(["--print", "target-libdir"])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default()
    })
}

/// Run a built executable with the test's `run-flags` and `exec-env`.
pub fn run_exe(exe: &Path, o: &Options, aux_dir: Option<&Path>, timeout: Duration) -> Captured {
    let mut c = Command::new(exe);
    // One libtest thread keeps `--test` binaries deterministic; a test's own `exec-env` overrides it.
    c.current_dir(&o.out_dir).args(&o.run_flags).env("RUST_TEST_THREADS", "1");
    for (k, v) in &o.exec_env {
        c.env(k, v);
    }
    c.env("RUSTC", paths::rustc_path()).env("RUSTC_BOOTSTRAP", "1");
    let tmp = o.out_dir.join("tmp");
    let _ = fs::create_dir_all(&tmp);
    c.env("RUST_TEST_TMPDIR", &tmp);
    for k in &o.unset_exec_env {
        c.env_remove(k);
    }
    let mut dyld = String::new();
    if let Some(d) = aux_dir {
        dyld.push_str(&format!("{}:", d.display()));
    }
    dyld.push_str(target_libdir());
    c.env("DYLD_LIBRARY_PATH", dyld);
    proc::run(&mut c, timeout)
}

/// A compiler-under-test callback that is just the reference `rustc`: builds `o` and returns the executable
/// (for check/build modes, the output directory). Errors carry rustc's stderr.
pub fn rustc_compile(_src: &Path, o: &Options) -> Result<PathBuf, String> {
    if let Some(why) = &o.unsupported {
        return Err(format!("unsupported: {why}"));
    }
    let b = compile(o, paths::rustc_path(), COMPILE_TIMEOUT);
    if !b.compile.success() {
        let why = if b.compile.timed_out { "timed out" } else { "failed" };
        return Err(format!("rustc {why}: {}", b.compile.stderr));
    }
    if o.is_run() {
        // The aux dir is found again by `run_exe` callers via `out_dir/aux`.
        return b.exe.ok_or_else(|| "rustc produced no executable".to_string());
    }
    Ok(o.out_dir.clone())
}
