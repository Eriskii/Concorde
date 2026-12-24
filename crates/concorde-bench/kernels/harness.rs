//! Shared kernel timer for the artifact-speed suite (the `perf` tool of this crate).
//!
//! stdout: `<kernel> <checksum>` (must equal rustc's build). stderr: `T <kernel> <ns> <cycles> <instructions>`, the
//! best sample per call. Cycles and instructions come from `proc_pid_rusage` on macOS (0 elsewhere): unlike time they
//! stay usable while other jobs run.
#![allow(dead_code)]
use std::time::Instant;

#[cfg(target_os = "macos")]
fn counters() -> (u64, u64) {
    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buf: *mut u64) -> i32;
        fn getpid() -> i32;
    }
    // `rusage_info_v4`: a 16-byte uuid, then 35 `u64`s (`ri_instructions` is the 30th, `ri_cycles` the 31st).
    let mut buf = [0u64; 64];
    unsafe { proc_pid_rusage(getpid(), 4, buf.as_mut_ptr()) };
    (buf[2 + 30], buf[2 + 29])
}

#[cfg(not(target_os = "macos"))]
fn counters() -> (u64, u64) {
    (0, 0)
}

pub struct Suite {
    only: Option<String>,
}

impl Suite {
    pub fn new() -> Self {
        Suite { only: std::env::args().nth(1) }
    }

    /// Checksums one call of `f`, then times it: samples of at least 1.5 ms each, the best of 9 kept.
    pub fn run(&self, name: &str, mut f: impl FnMut() -> u64) {
        if self.only.as_ref().is_some_and(|o| !name.contains(o.as_str())) {
            return;
        }
        let t = Instant::now();
        let sum = f();
        println!("{name} {sum:016x}");
        let once = t.elapsed().as_nanos().max(1) as u64;
        let reps = (1_500_000 / once).clamp(1, 100_000);
        let (mut ns, mut cyc, mut ins) = (u64::MAX, u64::MAX, u64::MAX);
        for _ in 0..9 {
            let (c0, i0) = counters();
            let t = Instant::now();
            for _ in 0..reps {
                std::hint::black_box(f());
            }
            let dt = t.elapsed().as_nanos() as u64;
            let (c1, i1) = counters();
            ns = ns.min(dt / reps);
            cyc = cyc.min((c1 - c0) / reps);
            ins = ins.min((i1 - i0) / reps);
        }
        eprintln!("T {name} {ns} {cyc} {ins}");
    }
}

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}
