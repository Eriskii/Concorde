//! The process's resource use, and a memory guard: the process aborts when its memory passes `CONCORDE_MAX_RSS_MB`
//! (default: 60% of physical RAM, clamped to `10240..=28672` MiB), so a stage that blows up can't take the machine
//! down with it while large whole-program builds (e.g. 380-crate 3D Bevy) work out of the box. The measure is the
//! larger of the peak resident set and the physical footprint: macOS compresses the pages of a growing process, which
//! keeps its resident set under the limit while its footprint (what it costs the machine) goes on growing.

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

/// Physical system RAM in bytes (`hw.memsize` on Apple targets), or `None` if unavailable.
#[cfg(target_vendor = "apple")]
fn physical_ram_bytes() -> Option<u64> {
    let mut bytes: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `sysctlbyname` writes at most `len` bytes into `bytes` for `hw.memsize`.
    let r = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut bytes as *mut u64).cast::<libc::c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (r == 0 && bytes > 0).then_some(bytes)
}

#[cfg(not(target_vendor = "apple"))]
fn physical_ram_bytes() -> Option<u64> {
    None
}

/// Default RSS/footprint ceiling in MiB: 60% of physical RAM clamped to `10240..=28672` MiB (`10..=28 GiB`).
pub fn default_limit_mb() -> u64 {
    const MIN_MB: u64 = 10_240;
    const MAX_MB: u64 = 28_672;
    match physical_ram_bytes() {
        Some(bytes) => ((bytes >> 20) * 60 / 100).clamp(MIN_MB, MAX_MB),
        None => MIN_MB,
    }
}

fn configured_limit_mb(env: Option<&str>) -> u64 {
    env.and_then(|v| v.parse().ok()).unwrap_or_else(default_limit_mb)
}

fn configured_limit_bytes(env: Option<&str>) -> u64 {
    configured_limit_mb(env).saturating_mul(1 << 20)
}

pub fn watchdog() {
    let env = std::env::var("CONCORDE_MAX_RSS_MB").ok();
    let limit: u64 = configured_limit_bytes(env.as_deref());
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watchdog_limit_scales_with_ram_and_honors_env() {
        let def = default_limit_mb();
        assert!((10_240..=28_672).contains(&def), "default limit {def} MiB out of expected 10..=28 GiB range");
        assert_eq!(configured_limit_mb(None), def);
        assert_eq!(configured_limit_mb(Some("4096")), 4096);
        assert_eq!(configured_limit_mb(Some("20480")), 20480);
        assert_eq!(configured_limit_mb(Some("not-a-number")), def);
        assert_eq!(configured_limit_bytes(Some("4096")), 4096u64 << 20);
        assert_eq!(configured_limit_bytes(Some("18446744073709551615")), u64::MAX);
    }
}
