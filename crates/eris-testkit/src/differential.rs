//! `run_differential`: run a compiler under test over indexed tests and compare with cached rustc results.

use crate::case::TestCase;
use crate::index;
use crate::normalize::normalize;
use crate::options::Options;
use crate::oracle::{self, Expected};
use crate::proc::{self, Captured};
use crate::report::{Entry, ORACLE_FAIL, PASS, Report, category_of};
use crate::{paths, rustc};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Which indexed cases to run.
#[derive(Clone, Debug)]
pub struct Filter {
    /// Pass/fail modes to include (default: `run-pass`).
    pub modes: Vec<String>,
    /// Keep only paths containing this substring.
    pub path_contains: Option<String>,
    /// Only cases applicable on macOS aarch64 (default true).
    pub applicable_only: bool,
    /// Include cases with aux crates (default false; the callback must build them itself).
    pub allow_aux: bool,
    pub include_known_bug: bool,
    /// Skip cases that use compile flags beyond the edition (the test's `compile-flags` is empty).
    pub plain_flags_only: bool,
    pub limit: Option<usize>,
    /// Concurrent cases (clamped to 8).
    pub jobs: usize,
    pub compile_timeout: Duration,
    pub run_timeout: Duration,
    /// Also compare stderr of the run (panic messages), after normalizing the corpus path.
    pub compare_stderr: bool,
}

impl Default for Filter {
    fn default() -> Self {
        Filter {
            modes: vec!["run-pass".to_string()],
            path_contains: None,
            applicable_only: true,
            allow_aux: false,
            include_known_bug: false,
            plain_flags_only: false,
            limit: None,
            jobs: proc::MAX_JOBS,
            compile_timeout: rustc::COMPILE_TIMEOUT,
            run_timeout: rustc::RUN_TIMEOUT,
            compare_stderr: false,
        }
    }
}

impl Filter {
    pub fn matches(&self, c: &TestCase) -> bool {
        self.modes.iter().any(|m| m == "all" || *m == c.mode)
            && (!self.applicable_only || c.applicable())
            && (self.allow_aux || !c.has_aux())
            && (self.include_known_bug || !c.known_bug)
            && (!self.plain_flags_only || c.compile_flags.is_empty())
            && self.path_contains.as_ref().is_none_or(|s| c.path.contains(s.as_str()))
    }
}

pub fn select<'a>(cases: &'a [TestCase], filter: &Filter) -> Vec<&'a TestCase> {
    let mut v: Vec<&TestCase> = cases.iter().filter(|c| filter.matches(c)).collect();
    if let Some(n) = filter.limit {
        v.truncate(n);
    }
    v
}

fn short(s: &str) -> String {
    let t: String = s.chars().take(400).collect();
    if s.chars().count() > 400 { format!("{t}...") } else { t }
}

fn entry(case: &TestCase, kind: &str, detail: String) -> Entry {
    Entry { id: case.id(), mode: case.mode.clone(), category: category_of(&case.path), kind: kind.to_string(), detail }
}

struct Dirs<'a> {
    root: &'a Path,
    expected_out: PathBuf,
    got_out: &'a Path,
}

fn compare_run(exp: &Captured, got: &Captured, stable: bool, d: &Dirs, stderr: bool) -> Result<(), (String, String)> {
    if got.timed_out {
        return Err(("timeout".into(), format!("run exceeded {}s", got.millis / 1000)));
    }
    if (got.status, got.signal) != (exp.status, exp.signal) {
        return Err((
            "status-mismatch".into(),
            format!(
                "expected status {:?} signal {:?}, got status {:?} signal {:?}",
                exp.status, exp.signal, got.status, got.signal
            ),
        ));
    }
    if !stable {
        // Nondeterministic under rustc itself: the exit status is all we can hold the compiler to.
        return Ok(());
    }
    let n_exp = |s: &str| normalize(s, &d.expected_out, d.root);
    let n_got = |s: &str| normalize(s, d.got_out, d.root);
    if n_got(&got.stdout) != n_exp(&exp.stdout) {
        return Err((
            "stdout-mismatch".into(),
            format!("expected {:?}, got {:?}", short(&n_exp(&exp.stdout)), short(&n_got(&got.stdout))),
        ));
    }
    if stderr && n_got(&got.stderr) != n_exp(&exp.stderr) {
        return Err((
            "stderr-mismatch".into(),
            format!("expected {:?}, got {:?}", short(&n_exp(&exp.stderr)), short(&n_got(&got.stderr))),
        ));
    }
    Ok(())
}

fn check_one(
    compile: &(impl Fn(&Path, &Options) -> Result<PathBuf, String> + Sync),
    case: &TestCase,
    filter: &Filter,
    oracle_cfg: &oracle::Config,
) -> Entry {
    let expected: Expected = oracle::get_or_compute(case, oracle_cfg);
    if !expected.pass {
        return entry(case, ORACLE_FAIL, expected.reason);
    }
    let root = paths::rust_tests_dir();
    let out_dir = paths::work_dir().join(format!("diff-{}", &expected.key[..24]));
    let _ = fs::remove_dir_all(&out_dir);
    let _ = fs::create_dir_all(&out_dir);
    let opts = Options::from_case(case, &root, &out_dir);
    let result = (|| {
        let compiled = compile(&root.join(&case.path), &opts);
        match (case.mode.as_str(), compiled) {
            ("check-fail" | "build-fail", Ok(_)) => {
                Err(("accepted-invalid".to_string(), "compiled a program rustc rejects".to_string()))
            }
            ("check-fail" | "build-fail", Err(_)) => Ok(()),
            (_, Err(e)) => Err(("compile-error".to_string(), short(&e))),
            (_, Ok(exe)) if !opts.is_run() => {
                let _ = exe;
                Ok(())
            }
            (_, Ok(exe)) => {
                if !exe.is_file() {
                    return Err(("no-executable".to_string(), format!("{} is not a file", exe.display())));
                }
                let aux = out_dir.join("aux");
                let aux_dir = aux.is_dir().then_some(aux);
                let got = rustc::run_exe(&exe, &opts, aux_dir.as_deref(), filter.run_timeout);
                let exp = expected.run.as_ref().cloned().unwrap_or_default();
                let dirs = Dirs { root: &root, expected_out: oracle::oracle_out_dir(&expected.key), got_out: &out_dir };
                compare_run(&exp, &got, expected.stable, &dirs, filter.compare_stderr)
            }
        }
    })();
    let _ = fs::remove_dir_all(&out_dir);
    match result {
        Ok(()) => entry(case, PASS, String::new()),
        Err((kind, detail)) => entry(case, &kind, detail),
    }
}

/// Run `compile` over the indexed cases selected by `filter` and compare with the cached rustc results
/// (computed on demand when missing). `compile(source, options)` must produce an executable for run modes;
/// for `*-pass` check/build modes `Ok` means "accepted", for `*-fail` modes `Err` means "rejected".
/// Panics if the index has not been built; see [`try_run_differential`].
pub fn run_differential(
    compile: impl Fn(&Path, &Options) -> Result<PathBuf, String> + Sync,
    filter: &Filter,
) -> Report {
    try_run_differential(compile, filter).expect("run_differential")
}

pub fn try_run_differential(
    compile: impl Fn(&Path, &Options) -> Result<PathBuf, String> + Sync,
    filter: &Filter,
) -> Result<Report, String> {
    let cases = index::load_index()?;
    let selected = select(&cases, filter);
    let cfg = oracle::Config {
        jobs: filter.jobs,
        force: false,
        compile_timeout: filter.compile_timeout,
        run_timeout: filter.run_timeout,
    };
    let start = Instant::now();
    let entries = proc::par_map(&selected, filter.jobs, "differential", |c| check_one(&compile, c, filter, &cfg));
    Ok(Report { entries, wall_secs: start.elapsed().as_secs_f64() })
}

/// A compiler-under-test that is an external command invoked as `<cmd> <source> <rustc-style args> -o <exe>`.
pub fn command_compiler(cmd: PathBuf, timeout: Duration) -> impl Fn(&Path, &Options) -> Result<PathBuf, String> + Sync {
    move |src, o| {
        let stem = src.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "test".into());
        let exe = o.out_dir.join(stem);
        let mut c = std::process::Command::new(&cmd);
        c.current_dir(&o.root).arg(src).args(o.rustc_args()).arg("-o").arg(&exe);
        let out = proc::run(&mut c, timeout);
        if out.success() { Ok(exe) } else { Err(format!("{:?}: {}", out.status, out.stderr)) }
    }
}
