//! The process's resource use, and a memory guard: the process aborts when its memory passes `CONCORDE_MAX_RSS_MB`
//! (default 10240), so a stage that blows up can't take the machine down with it. The measure is the larger of the
//! peak resident set and the physical footprint: macOS compresses the pages of a growing process, which keeps its
//! resident set under the limit while its footprint (what it costs the machine) goes on growing.

fn rusage() -> libc::rusage {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `getrusage` fills the struct it is given.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    ru
}

/// Peak resident set size of this process, in bytes.
pub fn max_rss() -> u64 {
    rusage().ru_maxrss as u64
}

/// User and system time of the process so far (ms).
pub fn cpu_ms() -> f64 {
    let ru = rusage();
    let tv = |t: libc::timeval| t.tv_sec as f64 * 1e3 + t.tv_usec as f64 / 1e3;
    tv(ru.ru_utime) + tv(ru.ru_stime)
}

/// Physical footprint of this process (resident plus compressed pages), in bytes; 0 when it can't be read.
pub fn footprint() -> u64 {
    let mut ri: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
    // SAFETY: `proc_pid_rusage` fills a `rusage_info_v2` for the flavor `RUSAGE_INFO_V2`.
    let r = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V2,
            &mut ri as *mut libc::rusage_info_v2 as *mut libc::rusage_info_t,
        )
    };
    if r == 0 { ri.ri_phys_footprint } else { 0 }
}

pub fn watchdog() {
    let limit: u64 = std::env::var("CONCORDE_MAX_RSS_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(10240) << 20;
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(std::time::Duration::from_millis(20));
            let r = max_rss().max(footprint());
            if r > limit {
                eprintln!("concorde: memory {} MiB passed the limit of {} MiB; aborting", r >> 20, limit >> 20);
                std::process::abort();
            }
        }
    });
}
