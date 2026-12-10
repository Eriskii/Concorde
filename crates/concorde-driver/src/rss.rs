//! A memory guard: the process aborts when its resident set passes `CONCORDE_MAX_RSS_MB` (default 10240), so a stage
//! that blows up can't take the machine down with it.

/// Peak resident set size of this process, in bytes.
pub fn max_rss() -> u64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `getrusage` fills the struct it is given.
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    ru.ru_maxrss as u64
}

pub fn watchdog() {
    let limit: u64 = std::env::var("CONCORDE_MAX_RSS_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(10240) << 20;
    std::thread::spawn(move || {
        loop {
            std::thread::sleep(std::time::Duration::from_millis(20));
            let r = max_rss();
            if r > limit {
                eprintln!("concorde: resident set {} MiB passed the limit of {} MiB; aborting", r >> 20, limit >> 20);
                std::process::abort();
            }
        }
    });
}
