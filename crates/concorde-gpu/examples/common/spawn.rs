//! Fresh-process harness for the boot benchmarks. Runs the example's own executable once per sample with
//! `child <variant> ...` arguments, round-robin across variants (so machine drift hits every variant alike), and
//! times spawn-to-exit with `CLOCK_UPTIME_RAW`: dyld, constructors, `main` and teardown all count. A child reports
//! extra numbers as `val <name> <number>` lines on stdout.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::ffi::CString;
use std::io::Read;
use std::os::fd::FromRawFd;

unsafe extern "C" {
    fn clock_gettime_nsec_np(clk: libc::clockid_t) -> u64;
}

pub fn now_ns() -> u64 {
    unsafe { clock_gettime_nsec_np(libc::CLOCK_UPTIME_RAW) }
}

pub struct Variant {
    /// What the tables call it.
    pub name: String,
    /// What the child is told to run: `exe child <child> <args..>`.
    pub child: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
}

impl Variant {
    pub fn new(name: &str, child: &str, args: &[&str], env: &[(&str, &str)]) -> Self {
        Self {
            name: name.to_string(),
            child: child.to_string(),
            args: args.iter().map(|s| s.to_string()).collect(),
            env: env.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        }
    }
}

pub struct Run {
    pub total_ms: f64,
    pub vals: Vec<(String, f64)>,
    pub status: i32,
}

/// Spawns `exe child <child> <args..>` with `env` added to ours and waits for it.
pub fn spawn_once(exe: &str, v: &Variant) -> Run {
    unsafe {
        let mut fds = [0i32; 2];
        assert_eq!(libc::pipe(fds.as_mut_ptr()), 0);
        let mut fa: libc::posix_spawn_file_actions_t = std::mem::zeroed();
        libc::posix_spawn_file_actions_init(&mut fa);
        libc::posix_spawn_file_actions_adddup2(&mut fa, fds[1], 1);
        libc::posix_spawn_file_actions_addclose(&mut fa, fds[0]);
        libc::posix_spawn_file_actions_addclose(&mut fa, fds[1]);
        let exe_c = CString::new(exe).unwrap();
        let mut argv_c = vec![exe_c.clone(), CString::new("child").unwrap(), CString::new(v.child.clone()).unwrap()];
        argv_c.extend(v.args.iter().map(|a| CString::new(a.clone()).unwrap()));
        let mut argv: Vec<*mut libc::c_char> = argv_c.iter().map(|c| c.as_ptr() as *mut _).collect();
        argv.push(std::ptr::null_mut());
        let mut envs: BTreeMap<String, String> = std::env::vars().collect();
        envs.extend(v.env.iter().cloned());
        let env_c: Vec<CString> = envs.iter().map(|(k, val)| CString::new(format!("{k}={val}")).unwrap()).collect();
        let mut envp: Vec<*mut libc::c_char> = env_c.iter().map(|c| c.as_ptr() as *mut _).collect();
        envp.push(std::ptr::null_mut());

        let mut pid: libc::pid_t = 0;
        let t0 = now_ns();
        let rc = libc::posix_spawn(&mut pid, exe_c.as_ptr(), &fa, std::ptr::null(), argv.as_ptr(), envp.as_ptr());
        assert_eq!(rc, 0, "posix_spawn {exe}");
        libc::close(fds[1]);
        let mut status = 0;
        libc::waitpid(pid, &mut status, 0);
        let t1 = now_ns();
        libc::posix_spawn_file_actions_destroy(&mut fa);
        let mut out = String::new();
        let _ = std::fs::File::from_raw_fd(fds[0]).read_to_string(&mut out);
        let vals = out
            .lines()
            .filter_map(|l| l.strip_prefix("val ")?.rsplit_once(' '))
            .filter_map(|(n, x)| Some((n.to_string(), x.parse().ok()?)))
            .collect();
        Run { total_ms: (t1 - t0) as f64 / 1e6, vals, status: libc::WEXITSTATUS(status) }
    }
}

/// `warmup` unrecorded rounds, then `runs` recorded rounds, each spawning every variant once in order, with
/// `idle_ms` of sleep after every spawn (0: back to back, the machine stays hot; a few hundred: the GPU and CPUs
/// settle to idle clocks, like a user typing the next command).
pub fn interleaved(exe: &str, variants: &[Variant], runs: usize, warmup: usize, idle_ms: u64) -> Vec<Vec<Run>> {
    let nap = || {
        if idle_ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(idle_ms));
        }
    };
    for _ in 0..warmup {
        for v in variants {
            spawn_once(exe, v);
            nap();
        }
    }
    let mut results: Vec<Vec<Run>> = variants.iter().map(|_| Vec::new()).collect();
    for _ in 0..runs {
        for (i, v) in variants.iter().enumerate() {
            results[i].push(spawn_once(exe, v));
            nap();
        }
    }
    results
}

pub fn pct(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() as f64 - 1.0) * p).round() as usize]
}

pub fn sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v
}

/// Median, p90 and minimum of a sample.
pub fn summary(v: Vec<f64>) -> (f64, f64, f64) {
    let s = sorted(v);
    (pct(&s, 0.5), pct(&s, 0.9), s[0])
}

/// Median of the named child-reported value over `runs` (NaN if none reported it).
pub fn val_median(runs: &[Run], name: &str) -> f64 {
    let v: Vec<f64> = runs.iter().filter_map(|r| r.vals.iter().find(|(n, _)| n == name).map(|(_, x)| *x)).collect();
    if v.is_empty() { f64::NAN } else { pct(&sorted(v), 0.5) }
}

/// Fails loudly if any child exited nonzero.
pub fn check(variants: &[Variant], results: &[Vec<Run>]) {
    for (v, rs) in variants.iter().zip(results) {
        let bad = rs.iter().filter(|r| r.status != 0).count();
        assert_eq!(bad, 0, "variant {}: {bad} of {} runs exited nonzero", v.name, rs.len());
    }
}
