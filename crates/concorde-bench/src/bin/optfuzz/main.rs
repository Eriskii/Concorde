//! optfuzz: random programs, built by rustc and by Concorde's optimizer: do both behave the same?
//!
//!     cargo run --release -p concorde-bench --bin optfuzz -- [--seeds 0:100] [--modes O1,O2,O3,Os,Oz]
//!         [--targets arm64,x64,linux-arm64,linux-x64] [--functions 30] [--runs 4] [--jobs 3] [--concorde PATH] [--out DIR]
//!         [--no-reduce]
//!     ... --bin optfuzz -- --file F.rs [--modes O3] [--targets arm64] [--runs 30]     (check one program, find the pass)
//!     ... --bin optfuzz -- --passes [--seeds 0:100] [--modes ..]     (every pass on made-up inputs, nothing is run)
//!     ... --bin optfuzz -- --show SEED
//!
//! A seed always gives the same program (`generate.rs`). Every binary runs several times, with other garbage on the
//! stack and in fresh and freed heap memory each time, so a read of memory nobody wrote or of a freed box shows; runs
//! of one binary that differ are a failure too. So is a report of the compiler's own checks (the verifier after every
//! pass, the one of x86-64 machine code), whatever the program prints. A failure is traced to the pass that causes it
//! (the switches of `concorde-opt/src/check.rs`: which function, then which of its passes), and the first of each pass
//! is reduced to a small program. Results are in DIR (target/optfuzz): `<seed>-<target>-<mode>/{p.rs, info.txt,
//! reduced.rs}`. Exits 1 if anything failed.
//!
//! `--passes` asks another question: the compiler runs every function of the program and of std in its own interpreter,
//! before and after each pass, with other inputs for every seed (`concorde-opt/src/runcheck.rs`). That finds bugs in code
//! the programs never reach, names the function and the pass at once, and needs one build per program.
//!
//! Never more than three Concorde processes run at once, and none once the GPU watchdog's file is there.
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;
use std::process::{Command, Stdio, exit};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use concorde_bench::*;

mod generate;
mod prelude;
mod reduce;
mod tree;

/// (Many builds at a time wait for each other: only one uses the GPU.)
const BUILD_TIME: Duration = Duration::from_secs(400);
const RUN_TIME: Duration = Duration::from_secs(20);
/// The same while searching for the pass that makes a program hang: every wrong step waits this long.
const SEARCH_TIME: Duration = Duration::from_secs(4);

/// Where and how a program is built.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Way {
    mode: String,
    target: Target,
}

pub struct Tools {
    concorde: String,
    path: String,
    runs: usize,
    jobs: usize,
    nonnull_trap: bool,
    extra_env: Vec<(String, String)>,
}

/// What went wrong with one build.
#[derive(Clone, Debug)]
pub struct Failure {
    /// `check` (the compiler's own), `build`, `crash`, `timeout`, `wrong` or `differs` (from run to run).
    kind: &'static str,
    what: String,
}

type Env = Vec<(&'static str, String)>;

/// Runs `cmd` with its output in `out`; the exit code, `None` when it ran out of time.
fn timed(cmd: &mut Command, out: &Path, limit: Duration) -> Option<i32> {
    let file = File::create(out).expect("an output file");
    let err = file.try_clone().expect("an output file");
    let mut child = match cmd.stdin(Stdio::null()).stdout(file).stderr(err).spawn() {
        Ok(c) => c,
        Err(e) => {
            let _ = std::fs::write(out, e.to_string());
            return Some(-1);
        }
    };
    let t = Instant::now();
    loop {
        if let Ok(Some(s)) = child.try_wait() {
            return Some(s.code().unwrap_or(-1));
        }
        if t.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        std::thread::sleep(Duration::from_millis(if t.elapsed().as_millis() < 100 { 2 } else { 20 }));
    }
}

fn read(p: &Path) -> String {
    String::from_utf8_lossy(&std::fs::read(p).unwrap_or_default()).into_owned()
}

/// The first line in which `got` differs from `want`, after the call it belongs to.
fn first_difference(got: &str, want: &str) -> String {
    let (mut g, mut w) = (got.lines(), want.lines());
    let mut of = String::new();
    loop {
        let (a, b) = (g.next(), w.next());
        // A call's own line starts with its name (`f3.1 = ..`), what it changed follows indented.
        if let Some(b) = b
            && b.starts_with(|c: char| c.is_ascii_alphabetic())
        {
            of = b.split(' ').next().unwrap_or_default().into();
        }
        if a != b {
            let short = |s: Option<&str>| s.map_or("the end".into(), |s| s.chars().take(200).collect::<String>());
            return format!("{of}: got `{}`, want `{}`", short(a), short(b));
        }
        if a.is_none() {
            return "same".into();
        }
    }
}

/// The first report of the compiler's own checks in what it printed: the pass, the line.
fn report(text: &str) -> Option<(&str, &str)> {
    text.lines().find_map(|l| {
        if l.starts_with("[x64 check] ") {
            return Some(("x64 backend", l));
        }
        let (_, broken) = l.strip_prefix("[opt] fn ")?.split_once(" broken by ")?;
        Some((broken.split(": ").next()?, l))
    })
}

impl Tools {
    /// What the program prints when rustc builds it; `level` 0 is the fastest to build.
    fn rustc(&self, dir: &Path, level: u8) -> Result<String, String> {
        let (exe, out) = (dir.join(format!("ref{level}")), dir.join(format!("ref{level}.txt")));
        let mut c = Command::new("rustc");
        c.current_dir(dir).env("PATH", &self.path).args(["p.rs", "--edition", "2024", "-C", "debug-assertions=off"]);
        c.args(["-C", &format!("opt-level={level}"), "-C", "overflow-checks=off", "-o"]).arg(&exe);
        if timed(&mut c, &out, BUILD_TIME) != Some(0) {
            let text = read(&out);
            return Err(text.lines().find(|l| l.starts_with("error")).unwrap_or("rustc failed").into());
        }
        let rc = timed(Command::new(&exe).current_dir(dir), &out, RUN_TIME);
        let _ = std::fs::remove_file(&exe);
        if rc == Some(0) { Ok(read(&out)) } else { Err(format!("the reference ended with {rc:?}")) }
    }

    /// The compiler on `dir/p.rs`.
    fn concorde(&self, dir: &Path, way: &Way) -> Command {
        let mut c = Command::new(&self.concorde);
        c.current_dir(dir).args(["build", "p.rs", "--edition", "2024", "--target", &way.target.triple]);
        c.arg(format!("-{}", way.mode)).env("CONCORDE_OPT_VERIFY", "1").env("CONCORDE_X64_CHECK", "1");
        if way.mode == "O0" {
            c.args(["-C", "debug-assertions=off", "-C", "overflow-checks=off"]);
        }
        if std::env::var_os("CONCORDE_GPU_MAX_MS").is_none() {
            c.env("CONCORDE_GPU_MAX_MS", "100");
        }
        if self.nonnull_trap {
            c.env("CONCORDE_OPT_NONNULL", "trap");
        }
        for (k, v) in &self.extra_env {
            c.env(k, v);
        }
        concorde_bench::no_gpu_for_superopt(&mut c, &way.mode);
        c
    }

    /// Builds `dir/p.rs` with Concorde and runs it `runs` times.
    fn check(&self, dir: &Path, way: &Way, env: &Env, want: &str, runs: usize) -> Result<(), Failure> {
        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        if gpu_tripped() {
            println!("optfuzz: the GPU watchdog's file is set: stopped");
            exit(1);
        }
        let id = SERIAL.fetch_add(1, Ordering::Relaxed);
        let (exe, out) = (dir.join(format!("mine{id}")), dir.join(format!("mine{id}.txt")));
        let fail = |kind, what: String| Err(Failure { kind, what });
        let mut c = self.concorde(dir, way);
        c.arg("-o").arg(&exe).envs(env.iter().map(|(k, v)| (*k, v)));
        let rc = timed(&mut c, &out, BUILD_TIME);
        let text = read(&out);
        let result = if let Some((_, line)) = report(&text) {
            fail("check", line.chars().take(400).collect())
        } else if rc != Some(0) || !exe.exists() {
            let line = text.lines().find(|l| l.contains("error") || l.contains("panicked"));
            fail("build", format!("status {rc:?}: {}", line.unwrap_or_else(|| text.lines().last().unwrap_or(""))))
        } else {
            let limit = if env.is_empty() { RUN_TIME } else { SEARCH_TIME };
            let mut first: Option<(Option<i32>, String)> = None;
            let mut result = Ok(());
            for k in 0..runs {
                let stack = [0, 165, 255, 1][k % 4].to_string();
                // (macOS's malloc, and glibc's.)
                let heap = [("MallocPreScribble", "1"), ("MallocScribble", "1"), ("MALLOC_PERTURB_", "165")];
                let env = if k % 2 == 1 { &heap[..] } else { &[] };
                let mut c = way.target.command(&exe, dir, &[&stack], env, limit);
                // (On another machine the program is stopped there; this is for ssh.)
                let wait = if way.target.ssh.is_some() { limit + Duration::from_secs(10) } else { limit };
                let mut rc = timed(&mut c, &out, wait);
                if way.target.ssh.is_some() {
                    // -1: ssh itself was killed (a launch crash of this Mac's); 128 + 9: the program's time was up.
                    for _ in 0..4 {
                        if rc == Some(-1) {
                            rc = timed(&mut c, &out, wait);
                        }
                    }
                    rc = rc.filter(|&rc| rc != 128 + 9);
                }
                let got = (rc, read(&out));
                if let Some(first) = &first
                    && *first != got
                {
                    result = fail("differs", format!("run {k}: {}", first_difference(&got.1, want)));
                    break;
                }
                let line = first_difference(&got.1, want);
                result = match got.0 {
                    None => fail("timeout", line),
                    Some(0) if got.1 == want => Ok(()),
                    Some(0) => fail("wrong", line),
                    Some(rc) => fail("crash", format!("status {rc}, {line}")),
                };
                if got.0.is_none() {
                    break;
                }
                first = Some(got);
            }
            result
        };
        let _ = std::fs::remove_file(&exe);
        let _ = std::fs::remove_file(&out);
        result
    }

    /// Finds what makes the program fail: (a short name to group by, the details).
    fn blame(&self, dir: &Path, way: &Way, want: &str, failure: &Failure) -> (String, String) {
        let kind = failure.kind;
        if let Some((pass, _)) = report(&failure.what) {
            return (pass.into(), "found by the compiler's own checks".into());
        }
        let runs = if kind == "differs" { 24 } else { self.runs };
        // The line the program should have printed where it first went wrong. A program may be wrong in two places for
        // two reasons: only the first is looked for.
        let place = |f: &Failure| f.what.split_once(", want `").map(|w| w.1.to_string());
        let same = |f: &Failure| match (kind, f.kind) {
            ("build", _) => true,
            // (A build that fails with a switch set says nothing about the program.)
            (_, "build" | "check") => false,
            ("wrong", "wrong") => place(f) == place(failure),
            _ => true,
        };
        let bad = |env: &Env| self.check(dir, way, env, want, runs).is_err_and(|f| same(&f));
        let one = |k: &'static str, v: String| vec![(k, v)];
        const NONE: &str = "4294967290";
        let arch = if way.target.triple.starts_with("x86") { "x64" } else { "arm64" };
        if !bad(&vec![]) {
            return ("not again".into(), "the failure did not show again".into());
        }
        if way.mode == "O0" {
            return (format!("lowering (-O0, {arch})"), "wrong at -O0".into());
        }
        if way.mode == "O4" {
            let o3 = Way { mode: "O3".into(), target: way.target.clone() };
            if self.check(dir, &o3, &vec![], want, runs).is_ok() {
                let cpu_also = bad(&one("CONCORDE_UNITS", "no-gpu".into()));
                let detail = if cpu_also {
                    "passes at -O3, fails at -O4 (also with CONCORDE_UNITS=no-gpu)"
                } else {
                    "passes at -O3, fails at -O4 only with live GPU"
                };
                return ("superopt (-O4)".into(), detail.into());
            }
        }
        if way.mode == "O3" && !bad(&one("CONCORDE_NO_O3_SUPEROPT", "1".into())) {
            let cpu_also = bad(&one("CONCORDE_UNITS", "no-gpu".into()));
            let detail = if cpu_also {
                "passes with CONCORDE_NO_O3_SUPEROPT=1 (also fails with CONCORDE_UNITS=no-gpu)"
            } else {
                "passes with CONCORDE_NO_O3_SUPEROPT=1 (only fails with live GPU)"
            };
            return ("superopt (-O3)".into(), detail.into());
        }
        if bad(&one("CONCORDE_OPT_FN", NONE.into())) {
            let bare = |v: String| vec![("CONCORDE_OPT_FN", NONE.to_string()), ("CONCORDE_OPT_FID_RANGE", v)];
            if bad(&bare("0..0".into())) {
                let passes = "inline peephole nounwind icf vfe opt sroa cfg tco gvn magic_div select licm bce size";
                let fixed: Vec<String> = passes
                    .split(' ')
                    .map(|p| format!("lower.{p}"))
                    .filter(|p| !bad(&[bare("0..0".into()), one("CONCORDE_OPT_SKIP", p.clone())].concat()))
                    .collect();
                if let Some(name) = fixed.first() {
                    return (name.clone(), format!("before the optimizer; right without any of: {}", fixed.join(", ")));
                }
                let plain = Way { mode: "O0".into(), target: way.target.clone() };
                return match self.check(dir, &plain, &vec![], want, runs) {
                    Err(f) if same(&f) => ("lowering".into(), "wrong at -O0 too".into()),
                    _ => {
                        let how =
                            "right at -O0, wrong without any SSA pass or native code: what lowering does only here";
                        (format!("lowering at -O or the {arch} stencils"), how.into())
                    }
                };
            }
            let n = search(1 << 17, |n| bad(&bare(format!("0..{n}"))));
            let parts: Vec<&str> = ["peep", "sched"]
                .into_iter()
                .filter(|p| !bad(&[bare(format!("0..{n}")), one("CONCORDE_OPT_SKIP", p.to_string())].concat()))
                .collect();
            let name = parts.first().map_or(format!("{arch} backend"), |p| format!("{arch} backend, {p}"));
            return (
                name,
                format!("CONCORDE_OPT_FN={NONE} CONCORDE_OPT_FID_RANGE=0..{n}: the native code of fn {}", n - 1),
            );
        }
        let n = search(1 << 17, |n| bad(&one("CONCORDE_OPT_FN", format!("0..{n}"))));
        let upto = |s: usize| vec![("CONCORDE_OPT_FN", format!("0..{n}")), ("CONCORDE_OPT_STEPS", s.to_string())];
        let s = search(1 << 12, |s| bad(&upto(s)));
        let trace = dir.join("trace.txt");
        let mut c = self.concorde(dir, way);
        c.args(["-o", "traced"]).envs(upto(s)).env("CONCORDE_OPT_TRACE", "1");
        timed(&mut c, &trace, BUILD_TIME);
        let _ = std::fs::remove_file(dir.join("traced"));
        let text = read(&trace);
        let _ = std::fs::remove_file(&trace);
        let step = text.lines().find(|l| l.starts_with(&format!("[opt] fn {} step {s} ", n - 1)));
        let name = step.and_then(|l| l.split(' ').nth(5)).unwrap_or("unknown").to_string();
        let f = step.and_then(|l| l.split(' ').nth(6)).unwrap_or("");
        (name, format!("CONCORDE_OPT_FN=0..{n} CONCORDE_OPT_STEPS={s}: {f}"))
    }
}

/// The least `n` up to `most` for which `bad(n)` holds, if it is bad from there on.
fn search(most: usize, bad: impl Fn(usize) -> bool) -> usize {
    let (mut good, mut n) = (0, 64.min(most));
    while n < most && !bad(n) {
        good = n;
        n *= 4;
    }
    let mut n = n.min(most);
    while n - good > 1 {
        let mid = good.midpoint(n);
        if bad(mid) { n = mid } else { good = mid }
    }
    n
}

fn main() {
    let with_value = "--seeds --modes --targets --functions --runs --jobs --concorde --out --file --show --env";
    only_args(&with_value.split(' ').collect::<Vec<_>>(), &["--no-reduce", "--passes", "--nonnull-trap"]);
    let functions: usize = arg("--functions", "30").parse().expect("--functions N");
    if has("--show") {
        print!("{}", generate::program(arg("--show", "0").parse().expect("--show SEED"), functions).text());
        return;
    }
    let extra_env: Vec<(String, String)> = arg("--env", "")
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|kv| {
            let (k, v) = kv.split_once('=').expect("--env KEY=VAL,...");
            (k.to_string(), v.to_string())
        })
        .collect();
    let root = root();
    let out = std::path::absolute(arg("--out", &root.join("target/optfuzz").display().to_string())).expect("--out DIR");
    let tools = Tools {
        // (Absolute: builds run in the program's directory.)
        concorde: std::path::absolute(arg("--concorde", &root.join("target/release/concorde").display().to_string()))
            .expect("--concorde PATH")
            .display()
            .to_string(),
        path: tool_path(),
        runs: arg("--runs", "4").parse().expect("--runs N"),
        jobs: arg("--jobs", "3").parse::<usize>().expect("--jobs N").clamp(1, 3),
        nonnull_trap: has("--nonnull-trap"),
        extra_env,
    };
    let file = arg("--file", "");
    let modes = arg("--modes", if file.is_empty() { "O1,O2,O3,Os,Oz" } else { "O3" });
    let ways: Vec<Way> = arg("--targets", "arm64")
        .split(',')
        .flat_map(|t| modes.split(',').map(move |m| Way { mode: m.into(), target: Target::new(t) }))
        .collect();
    if !file.is_empty() {
        exit(one_file(&tools, &out, Path::new(&file), &ways) as i32);
    }
    let seeds = arg("--seeds", "0:100");
    let (a, b) = seeds.split_once(':').expect("--seeds A:B");
    let seeds: Vec<u64> = (a.parse().expect("--seeds A:B")..b.parse().expect("--seeds A:B")).collect();
    if has("--passes") {
        exit(passes(&tools, &out, &seeds, functions, &ways) as i32);
    }
    let t = Instant::now();
    let work = out.join("work");
    let found = parallel(tools.jobs, &seeds, |&seed| {
        let dir = work.join(seed.to_string());
        std::fs::create_dir_all(&dir).expect("a work directory");
        let program = generate::program(seed, functions);
        std::fs::write(dir.join("p.rs"), program.text()).expect("a program");
        let mut fails = vec![];
        match tools.rustc(&dir, 0) {
            Err(e) => println!("seed {seed}: not a program: {e}"),
            Ok(want) => {
                for way in &ways {
                    if let Err(f) = tools.check(&dir, way, &vec![], &want, tools.runs) {
                        fails.push((way.clone(), f));
                    }
                }
                if !fails.is_empty() && !matches!(tools.rustc(&dir, 3), Ok(w) if w == want) {
                    println!("seed {seed}: the program has no fixed result (rustc -O0 and -O3 differ)");
                    fails.clear();
                }
                for (way, f) in &fails {
                    let name = format!("{seed}-{}-{}", way.target.name, way.mode);
                    let case = out.join(&name);
                    std::fs::create_dir_all(&case).expect("a case directory");
                    std::fs::write(case.join("p.rs"), program.text()).expect("a case");
                    std::fs::write(case.join("want.txt"), &want).expect("a case");
                    let (pass, how) = tools.blame(&case, way, &want, f);
                    let info = format!("{name}: {} [{pass}] {how}\n  {}\n", f.kind, f.what);
                    print!("{info}");
                    std::fs::write(case.join("info.txt"), info).expect("a case");
                    // (Grouped below by what is to blame.)
                    std::fs::write(case.join("pass.txt"), pass).expect("a case");
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        fails.into_iter().map(|(w, f)| (seed, w, f)).collect::<Vec<_>>()
    });
    let mut groups: BTreeMap<String, Vec<(u64, Way, Failure)>> = BTreeMap::new();
    for (seed, way, f) in found.into_iter().flatten() {
        let case = out.join(format!("{seed}-{}-{}", way.target.name, way.mode));
        groups.entry(read(&case.join("pass.txt"))).or_default().push((seed, way, f));
    }
    let bad: usize = groups.values().map(Vec::len).sum();
    let secs = t.elapsed().as_secs();
    println!("optfuzz: {} programs, {} builds, {bad} failures, {secs} s", seeds.len(), seeds.len() * ways.len());
    for (pass, cases) in &groups {
        println!("  {pass}: {}", cases.len());
        if !has("--no-reduce") {
            let (seed, way, _) = &cases[0];
            let case = out.join(format!("{seed}-{}-{}", way.target.name, way.mode));
            let small = reduce::reduce(&tools, generate::program(*seed, functions), way, &case);
            println!("    {} ({} lines)", case.join("reduced.rs").display(), small.lines().count());
        }
    }
    exit((bad > 0) as i32);
}

/// Has the compiler compare every function before and after each pass; true if one differs.
fn passes(tools: &Tools, out: &Path, seeds: &[u64], functions: usize, ways: &[Way]) -> bool {
    /// Inputs per function and pass. (Every seed has its own: std's functions are in every program.)
    const INPUTS: u64 = 24;
    let t = Instant::now();
    let found = parallel(tools.jobs, seeds, |&seed| {
        let case = out.join(format!("passes-{seed}"));
        std::fs::create_dir_all(&case).expect("a case directory");
        std::fs::write(case.join("p.rs"), generate::program(seed, functions).text()).expect("a program");
        let mut found = vec![];
        for way in ways {
            if gpu_tripped() {
                println!("optfuzz: the GPU watchdog's file is set: stopped");
                exit(1);
            }
            let log = case.join(format!("{}-{}.txt", way.target.name, way.mode));
            let inputs = format!("{}..{}", seed * INPUTS, (seed + 1) * INPUTS);
            let mut c = tools.concorde(&case, way);
            c.args(["-o", "built"]).env("CONCORDE_OPT_RUN", &inputs);
            let rc = timed(&mut c, &log, BUILD_TIME);
            let text = read(&log);
            // `[opt] fn 12 `name` broken by pass: what`
            for l in text.lines().filter(|l| l.starts_with("[opt] fn ")) {
                if let Some((f, (pass, what))) =
                    l.split_once(" broken by ").and_then(|(f, r)| Some((f, r.split_once(": ")?)))
                {
                    let id = f.split(' ').nth(2).unwrap_or("?");
                    let name = f.split('`').nth(1).unwrap_or("?").to_string();
                    found.push((pass.to_string(), name, format!("{what}\n      (seed {seed} -{}, fn {id})", way.mode)));
                }
            }
            if rc != Some(0) && found.is_empty() {
                let last = text.lines().last().unwrap_or("").to_string();
                found.push(("no result".into(), format!("seed {seed} {}", way.mode), format!("status {rc:?}: {last}")));
            }
        }
        let _ = std::fs::remove_file(case.join("built"));
        if found.is_empty() {
            let _ = std::fs::remove_dir_all(&case);
        }
        found
    });
    // Per pass, each function once.
    let mut groups: BTreeMap<String, BTreeMap<String, (usize, String)>> = BTreeMap::new();
    for (pass, name, what) in found.into_iter().flatten() {
        groups.entry(pass).or_default().entry(name).or_insert((0, what)).0 += 1;
    }
    for (pass, functions) in &groups {
        println!("{pass}: {} functions", functions.len());
        for (name, (n, what)) in functions.iter().take(12) {
            println!("  {name} ({n} times): {what}");
        }
    }
    let secs = t.elapsed().as_secs();
    let bad: usize = groups.values().map(BTreeMap::len).sum();
    if bad > 0 {
        println!("programs and full reports: {}/passes-SEED/", out.display());
        println!(
            "one function: CONCORDE_OPT_VERIFY=1 CONCORDE_OPT_RUN={INPUTS}*SEED..{INPUTS}*SEED+{INPUTS} CONCORDE_OPT_FN=FN"
        );
        println!("(CONCORDE_OPT_TRACE=1 names its passes, CONCORDE_OPT_DUMP=1 prints it after each)");
    }
    println!(
        "optfuzz --passes: {} programs, {} builds, {bad} differences, {secs} s",
        seeds.len(),
        seeds.len() * ways.len()
    );
    bad > 0
}

/// Checks one program from a file; true if it fails.
fn one_file(tools: &Tools, out: &Path, file: &Path, ways: &[Way]) -> bool {
    let dir = out.join("file");
    std::fs::create_dir_all(&dir).expect("a work directory");
    std::fs::copy(file, dir.join("p.rs")).expect("--file F.rs");
    let want = match tools.rustc(&dir, 0) {
        Ok(w) => w,
        Err(e) => {
            println!("not a program: {e}");
            return true;
        }
    };
    if tools.rustc(&dir, 3).as_ref() != Ok(&want) {
        println!("rustc -O0 and -O3 differ: the program has no fixed result");
        return true;
    }
    let mut any = false;
    for way in ways {
        match tools.check(&dir, way, &vec![], &want, tools.runs) {
            Ok(()) => println!("ok {} {}", way.target.name, way.mode),
            Err(f) => {
                any = true;
                let (pass, how) = tools.blame(&dir, way, &want, &f);
                println!("{} {}: {} [{pass}] {how}\n  {}", way.target.name, way.mode, f.kind, f.what);
            }
        }
    }
    any
}
