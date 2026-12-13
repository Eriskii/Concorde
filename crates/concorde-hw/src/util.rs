//! Shared pieces of the probes: `sysctl`, QoS, the current core's clock, sample statistics, the std sources.

use std::ffi::CString;
use std::time::Instant;

/// `sysctlbyname` of an integer (0 if absent).
pub fn sysctl_u64(name: &str) -> u64 {
    let c = CString::new(name).unwrap();
    let mut v: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `v` is 8 bytes and `len` says so; a 4-byte value fills the low half (little-endian).
    let r = unsafe { libc::sysctlbyname(c.as_ptr(), (&mut v as *mut u64).cast(), &mut len, std::ptr::null_mut(), 0) };
    if r != 0 { 0 } else { v }
}

/// `sysctlbyname` of a string ("" if absent).
pub fn sysctl_str(name: &str) -> String {
    let c = CString::new(name).unwrap();
    let mut buf = vec![0u8; 256];
    let mut len = buf.len();
    // SAFETY: the buffer is `len` bytes.
    let r = unsafe { libc::sysctlbyname(c.as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0) };
    if r != 0 {
        return String::new();
    }
    buf.truncate(len);
    String::from_utf8_lossy(&buf).trim_end_matches('\0').to_string()
}

/// A thread's QoS class: the scheduler's only handle on which cluster a thread runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qos {
    Interactive,
    Initiated,
    Utility,
    Background,
}

impl Qos {
    pub fn name(self) -> &'static str {
        match self {
            Qos::Interactive => "interactive",
            Qos::Initiated => "initiated",
            Qos::Utility => "utility",
            Qos::Background => "background",
        }
    }

    /// Sets the calling thread's class.
    pub fn set(self) {
        let c = match self {
            Qos::Interactive => libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE,
            Qos::Initiated => libc::qos_class_t::QOS_CLASS_USER_INITIATED,
            Qos::Utility => libc::qos_class_t::QOS_CLASS_UTILITY,
            Qos::Background => libc::qos_class_t::QOS_CLASS_BACKGROUND,
        };
        // SAFETY: plain system call on the current thread.
        unsafe { libc::pthread_set_qos_class_self_np(c, 0) };
    }
}

/// The current core's clock in GHz: a chain of dependent adds (one cycle each) timed. Takes about 0.2 ms; the thread
/// may move between cores, so it is a sample, not a pin.
pub fn clock_ghz() -> f64 {
    const N: u64 = 1 << 20;
    let mut best = f64::MAX;
    for _ in 0..3 {
        let t = Instant::now();
        add_chain(N);
        best = best.min(t.elapsed().as_secs_f64());
    }
    // 16 dependent adds per iteration (plus a loop branch that runs beside them).
    (N * 16) as f64 / best / 1e9
}

#[inline(never)]
fn add_chain(n: u64) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        std::arch::asm!(
            "mov {x}, #0",
            "2:",
            "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1",
            "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1",
            "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1",
            "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1",
            "subs {n}, {n}, #1",
            "b.ne 2b",
            x = out(reg) _,
            n = inout(reg) n => _,
            options(nostack, nomem),
        );
    }
    #[cfg(not(target_arch = "aarch64"))]
    std::hint::black_box(n);
}

/// Which kind of core the calling thread is on now: a dependent random walk over 96 KiB fits the Super cores' 128 KiB
/// L1d (about 1 ns a step) and not the Performance cores' 64 KiB (about 4 ns, from L2). Takes about 10-30 us. The
/// thread may move afterwards; callers sample before and after their work and keep the runs where both agree.
pub fn on_super_core() -> bool {
    ns_per_step_96k() < SUPER_MAX_NS
}

/// The 96 KiB walk's ns per step (`on_super_core`).
pub fn ns_per_step_96k() -> f64 {
    use std::sync::OnceLock;
    static RING: OnceLock<Vec<u32>> = OnceLock::new();
    let ring = RING.get_or_init(|| {
        // A random cycle over the 128-byte lines of 96 KiB (one u32 per line, at the line's start).
        let lines = (96 << 10) / 128;
        let mut order: Vec<usize> = (0..lines).collect();
        let mut rng = Rng(7);
        for i in (1..lines).rev() {
            order.swap(i, rng.below(i as u64 + 1) as usize);
        }
        let mut v = vec![0u32; lines * 32];
        for k in 0..lines {
            v[order[k] * 32] = (order[(k + 1) % lines] * 32) as u32;
        }
        v
    });
    let steps = 4096;
    let mut best = f64::MAX;
    for _ in 0..3 {
        let mut i = 0usize;
        let t = Instant::now();
        for _ in 0..steps {
            // SAFETY: every entry is the index of another line's first word.
            i = unsafe { *ring.get_unchecked(i) } as usize;
        }
        std::hint::black_box(i);
        best = best.min(t.elapsed().as_secs_f64() * 1e9 / steps as f64);
    }
    best
}

/// Steps slower than this (ns) are taken for L2 hits: a Performance core.
pub const SUPER_MAX_NS: f64 = 2.2;

/// Median of the samples (0 for none).
pub fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

/// Minimum and maximum of the samples.
pub fn min_max(v: &[f64]) -> (f64, f64) {
    v.iter().fold((f64::MAX, f64::MIN), |(lo, hi), &x| (lo.min(x), hi.max(x)))
}

/// Runs `f` `runs` times and returns each run's seconds.
pub fn times(runs: usize, mut f: impl FnMut()) -> Vec<f64> {
    (0..runs)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64()
        })
        .collect()
}

/// The rust-src library directory of the toolchain.
pub fn library() -> std::path::PathBuf {
    let out = std::process::Command::new("rustc").args(["--print", "sysroot"]).output().expect("rustc --print sysroot");
    std::path::PathBuf::from(String::from_utf8(out.stdout).unwrap().trim()).join("lib/rustlib/src/rust/library")
}

/// The sources of the std graph's big crates (core with `core_arch` and `core_simd`, alloc, std), back to back, and
/// the start of each file (`file_start`, `n + 1` entries): real compiler input for the probes. Not exactly the build's
/// 1,038 files (no cfg or module walk), about the same bytes.
pub fn std_sources() -> (Vec<u8>, Vec<u32>) {
    let lib = library();
    let dirs =
        ["core/src", "alloc/src", "std/src", "stdarch/crates/core_arch/src", "portable-simd/crates/core_simd/src"];
    let mut files = vec![];
    for d in dirs {
        walk(&lib.join(d), &mut files);
    }
    files.sort();
    let mut src = vec![];
    let mut starts = vec![0u32];
    for f in files {
        if let Ok(b) = std::fs::read(&f) {
            src.extend_from_slice(&b);
            starts.push(src.len() as u32);
        }
    }
    (src, starts)
}

fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name != "tests" && name != "benches" {
                walk(&p, out);
            }
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// The identifiers of `src` (ASCII `[A-Za-z_][A-Za-z0-9_]*`, outside nothing: comments and strings included, which is
/// close enough for hashing rates): `(lo, len)` pairs.
pub fn identifiers(src: &[u8]) -> Vec<(u32, u32)> {
    let mut out = vec![];
    let mut i = 0;
    let n = src.len();
    while i < n {
        let c = src[i];
        if c.is_ascii_alphabetic() || c == b'_' {
            let s = i;
            while i < n && (src[i].is_ascii_alphanumeric() || src[i] == b'_') {
                i += 1;
            }
            out.push((s as u32, (i - s) as u32));
        } else if c.is_ascii_digit() {
            while i < n && (src[i].is_ascii_alphanumeric() || src[i] == b'_') {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    out
}

/// A small deterministic generator (splitmix64) for test data.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n.max(1)
    }
}
