//! `oracle`: compile (and run) cases with the reference rustc and cache the results by content.

use crate::case::TestCase;
use crate::hash::{Sha256, to_hex};
use crate::json::Json;
use crate::normalize::normalize;
use crate::options::Options;
use crate::proc::{self, Captured};
use crate::{paths, rustc};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct Config {
    pub jobs: usize,
    /// Recompute even when cached.
    pub force: bool,
    pub compile_timeout: Duration,
    pub run_timeout: Duration,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            jobs: proc::MAX_JOBS,
            force: false,
            compile_timeout: rustc::COMPILE_TIMEOUT,
            run_timeout: rustc::RUN_TIMEOUT,
        }
    }
}

/// Extra runs used to detect nondeterministic tests, only when the first run took under this long.
const REPEAT_BELOW_MS: u64 = 1000;
const REPEATS: usize = 4;

/// The scratch directory the oracle used for a key (needed to normalize paths in recorded output).
pub fn oracle_out_dir(key: &str) -> PathBuf {
    paths::work_dir().join(&key[..24])
}

/// The recorded behaviour of real rustc on one case.
#[derive(Clone, Debug, Default)]
pub struct Expected {
    pub key: String,
    pub compile: Captured,
    pub run: Option<Captured>,
    /// The run produced identical (normalized) results in repeated runs. When false, only the exit
    /// status is a reliable expectation (thread timing, hash order, addresses).
    pub stable: bool,
    /// Did the case behave as its header says under real rustc?
    pub pass: bool,
    pub reason: String,
}

fn aux_hash(h: &mut Sha256, case: &TestCase, root: &Path) {
    let o = Options::from_case(case, root, Path::new(""));
    let mut seen = vec![];
    let mut stack: Vec<PathBuf> = o.aux.iter().map(|a| a.source.clone()).collect();
    while let Some(p) = stack.pop() {
        if seen.contains(&p) {
            continue;
        }
        let bytes = fs::read(&p).unwrap_or_default();
        h.field(p.strip_prefix(root).unwrap_or(&p).to_string_lossy().as_bytes());
        h.field(&bytes);
        let (b, pm, _) = crate::options::aux_deps_of(&String::from_utf8_lossy(&bytes), case.revision.as_deref());
        let dir = p.parent().unwrap_or(Path::new("."));
        stack.extend(b.iter().chain(pm.iter()).map(|n| dir.join(n)));
        seen.push(p);
    }
    // Shared aux crates outside the test directory are not used by plain tests; minicore is hashed by path only.
}

/// Cache key: (file content hash, edition/revision/flags/env, aux contents, rustc version, harness version).
pub fn cache_key(case: &TestCase, root: &Path) -> String {
    let mut h = Sha256::new();
    h.field(rustc::HARNESS_VERSION.as_bytes());
    h.field(paths::rustc_version().as_bytes());
    h.field(case.sha.as_bytes());
    // The path appears in panic messages (stderr), so it is part of the key.
    h.field(case.path.as_bytes());
    for r in &case.revisions {
        h.field(r.as_bytes());
    }
    h.field(case.mode.as_bytes());
    h.field(case.edition.as_deref().unwrap_or("-").as_bytes());
    h.field(case.revision.as_deref().unwrap_or("-").as_bytes());
    for list in [&case.compile_flags, &case.run_flags, &case.unset_rustc_env, &case.unset_exec_env] {
        h.field(&(list.len() as u64).to_le_bytes());
        for s in list.iter() {
            h.field(s.as_bytes());
        }
    }
    for env in [&case.rustc_env, &case.exec_env] {
        for (k, v) in env.iter() {
            h.field(k.as_bytes());
            h.field(v.as_bytes());
        }
    }
    h.field(&case.failure_status.unwrap_or(-1).to_le_bytes());
    aux_hash(&mut h, case, root);
    to_hex(&h.finish())
}

fn entry_path(key: &str) -> PathBuf {
    paths::oracle_dir().join(&key[..2]).join(format!("{key}.json"))
}

fn cap_json(c: &Captured) -> Json {
    Json::obj(vec![
        ("status", c.status.map_or(Json::Null, |s| Json::Int(s as i64))),
        ("signal", c.signal.map_or(Json::Null, |s| Json::Int(s as i64))),
        ("stdout", Json::str(&c.stdout)),
        ("stderr", Json::str(&c.stderr)),
        ("timed_out", Json::Bool(c.timed_out)),
        ("ms", Json::Int(c.millis as i64)),
    ])
}

fn cap_from(j: &Json) -> Captured {
    Captured {
        status: j.get("status").and_then(Json::as_i64).map(|s| s as i32),
        signal: j.get("signal").and_then(Json::as_i64).map(|s| s as i32),
        stdout: j.str_field("stdout").unwrap_or_default(),
        stderr: j.str_field("stderr").unwrap_or_default(),
        timed_out: j.get("timed_out").and_then(Json::as_bool).unwrap_or(false),
        millis: j.get("ms").and_then(Json::as_i64).unwrap_or(0) as u64,
        spawn_error: None,
    }
}

impl Expected {
    fn to_json(&self, case: &TestCase) -> Json {
        Json::obj(vec![
            ("key", Json::str(&self.key)),
            ("id", Json::str(case.id())),
            ("mode", Json::str(&case.mode)),
            ("rustc", Json::str(paths::rustc_version().lines().next().unwrap_or(""))),
            ("compile", cap_json(&self.compile)),
            ("run", self.run.as_ref().map_or(Json::Null, cap_json)),
            ("stable", Json::Bool(self.stable)),
            ("pass", Json::Bool(self.pass)),
            ("reason", Json::str(&self.reason)),
        ])
    }

    fn from_json(j: &Json) -> Option<Expected> {
        Some(Expected {
            key: j.str_field("key")?,
            compile: cap_from(j.get("compile")?),
            run: j.get("run").filter(|r| **r != Json::Null).map(cap_from),
            stable: j.get("stable").and_then(Json::as_bool).unwrap_or(true),
            pass: j.get("pass")?.as_bool()?,
            reason: j.str_field("reason").unwrap_or_default(),
        })
    }
}

pub fn load_cached(key: &str) -> Option<Expected> {
    let text = fs::read_to_string(entry_path(key)).ok()?;
    Expected::from_json(&Json::parse(&text).ok()?)
}

/// Does the observed behaviour match what the test's header demands? Returns a reason when it does not.
pub fn judge(
    case: &TestCase,
    compile: &Captured,
    run: Option<&Captured>,
    unsupported: Option<&str>,
) -> Result<(), String> {
    if let Some(u) = unsupported {
        return Err(format!("unsupported setup: {u}"));
    }
    if let Some(e) = &compile.spawn_error {
        return Err(format!("cannot spawn rustc: {e}"));
    }
    if compile.timed_out {
        return Err("compile timed out".into());
    }
    let want_fail_status = case.failure_status.unwrap_or(1) as i32;
    if matches!(case.mode.as_str(), "check-fail" | "build-fail") {
        return if compile.status == Some(want_fail_status) {
            Ok(())
        } else {
            Err(format!("expected compile failure ({want_fail_status}), got {:?}", compile.status))
        };
    }
    if !compile.success() {
        return Err(format!("compile failed ({:?})", compile.status));
    }
    let Some(run) = run else { return Ok(()) };
    if run.timed_out {
        return Err("run timed out".into());
    }
    let code = run.status;
    let ok = match case.mode.as_str() {
        "run-pass" => code == Some(0),
        "run-fail" => match case.failure_status {
            Some(s) => code == Some(s as i32),
            None => code.is_some_and(|c| (1..=127).contains(&c)),
        },
        "run-crash" => code.is_none(),
        "run-fail-or-crash" => code != Some(0),
        _ => true,
    };
    if ok { Ok(()) } else { Err(format!("run: status {:?} signal {:?}", run.status, run.signal)) }
}

/// Compute (no cache) the oracle result for a case.
pub fn compute(case: &TestCase, key: &str, cfg: &Config) -> Expected {
    let root = paths::rust_tests_dir();
    let out_dir = oracle_out_dir(key);
    let _ = fs::remove_dir_all(&out_dir);
    let o = Options::from_case(case, &root, &out_dir);
    let build = rustc::compile(&o, paths::rustc_path(), cfg.compile_timeout);
    let run = build.exe.as_ref().map(|exe| rustc::run_exe(exe, &o, build.aux_dir.as_deref(), cfg.run_timeout));
    let mut stable = true;
    if let (Some(first), Some(exe)) = (&run, &build.exe) {
        // Repeat quick runs to find nondeterministic output (hash order, thread timing, addresses).
        let sig = |c: &Captured| {
            (c.status, c.signal, normalize(&c.stdout, &out_dir, &root), normalize(&c.stderr, &out_dir, &root))
        };
        if first.millis < REPEAT_BELOW_MS && !first.timed_out {
            let want = sig(first);
            stable =
                (0..REPEATS).all(|_| sig(&rustc::run_exe(exe, &o, build.aux_dir.as_deref(), cfg.run_timeout)) == want);
        }
    }
    let verdict = judge(case, &build.compile, run.as_ref(), o.unsupported.as_deref());
    let _ = fs::remove_dir_all(&out_dir);
    Expected {
        key: key.to_string(),
        compile: build.compile,
        run,
        stable,
        pass: verdict.is_ok(),
        reason: verdict.err().unwrap_or_default(),
    }
}

/// Cached oracle result, computing and storing it when missing.
pub fn get_or_compute(case: &TestCase, cfg: &Config) -> Expected {
    let key = cache_key(case, &paths::rust_tests_dir());
    if !cfg.force
        && let Some(e) = load_cached(&key)
    {
        return e;
    }
    let e = compute(case, &key, cfg);
    let path = entry_path(&key);
    if let Some(dir) = path.parent() {
        let _ = fs::create_dir_all(dir);
    }
    let tmp = path.with_extension("tmp");
    if fs::write(&tmp, e.to_json(case).to_line()).is_ok() {
        let _ = fs::rename(&tmp, &path);
    }
    e
}

pub struct OracleRun {
    pub total: usize,
    pub cached: usize,
    pub pass: usize,
    pub fail: Vec<(String, String)>,
    pub wall: Duration,
}

/// Compute oracle results for `cases` in parallel (bounded by `cfg.jobs`, at most 8).
pub fn run_set(cases: &[&TestCase], cfg: &Config) -> OracleRun {
    let start = Instant::now();
    let root = paths::rust_tests_dir();
    let results = proc::par_map(cases, cfg.jobs, "oracle", |c| {
        let was_cached = !cfg.force && load_cached(&cache_key(c, &root)).is_some();
        (was_cached, get_or_compute(c, cfg))
    });
    let mut run = OracleRun { total: cases.len(), cached: 0, pass: 0, fail: vec![], wall: start.elapsed() };
    for (c, (was_cached, e)) in cases.iter().zip(results) {
        run.cached += was_cached as usize;
        if e.pass {
            run.pass += 1;
        } else {
            run.fail.push((c.id(), e.reason));
        }
    }
    run
}

pub fn print_run(run: &OracleRun) {
    println!(
        "oracle: {} cases, {} pass under rustc ({} computed this run, {} from cache), wall time {:.1}s",
        run.total,
        run.pass,
        run.total - run.cached,
        run.cached,
        run.wall.as_secs_f64()
    );
    let mut by_reason: BTreeMap<String, usize> = BTreeMap::new();
    for (_, why) in &run.fail {
        *by_reason.entry(why.clone()).or_default() += 1;
    }
    let mut reasons: Vec<_> = by_reason.into_iter().collect();
    reasons.sort_by_key(|r| std::cmp::Reverse(r.1));
    if !reasons.is_empty() {
        println!("{} did not pass under rustc, by reason:", run.fail.len());
        for (why, n) in reasons.iter().take(12) {
            println!("  {n:>5}  {why}");
        }
    }
}
