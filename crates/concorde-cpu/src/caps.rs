//! Auto-discovered hardware capabilities and zero-cost pinned overrides (`CONCORDE_UNITS` / `--units`).
//!
//! `Capabilities::global()` packs the active compute units, CPU thread count, and pinned flag into a single
//! `AtomicU64`, so reading it on hot paths costs one relaxed atomic load (~0.3 ns) with no locks or syscalls.
//! Passing `--units <SPEC>` (via [`Capabilities::set_global`]) or setting `CONCORDE_UNITS=<SPEC>` pins the
//! capability set directly from compile-time defaults without running hardware discovery syscalls.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// Threshold (`8 GiB`) below which hosts are treated as low-memory for conservative virtual-arena caps.
pub const LOW_MEMORY_BYTES: u64 = 8u64 << 30;

/// Total physical RAM of the host machine in bytes (queried once and cached; `0` if unavailable).
pub fn host_memory_bytes() -> u64 {
    static MEM: OnceLock<u64> = OnceLock::new();
    *MEM.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            let mut mem: u64 = 0;
            let mut len = std::mem::size_of::<u64>();
            // SAFETY: querying read-only `hw.memsize` scalar into properly sized `u64`.
            let rc = unsafe {
                libc::sysctlbyname(
                    c"hw.memsize".as_ptr(),
                    (&mut mem as *mut u64).cast::<libc::c_void>(),
                    &mut len,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if rc == 0 && mem > 0 {
                return mem;
            }
        }
        // SAFETY: plain POSIX sysconf queries.
        let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if pages > 0 && page > 0 { (pages as u64).saturating_mul(page as u64) } else { 0 }
    })
}

/// True on hosts with `<= 8 GiB` physical RAM (e.g. base 8 GB M1/M2/M3 MacBook Air), so arena reservations stay lean.
#[inline]
pub fn is_low_memory() -> bool {
    let bytes = host_memory_bytes();
    bytes > 0 && bytes <= LOW_MEMORY_BYTES
}

/// Bitset of available / enabled compute units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Units(pub u32);

impl Units {
    pub const CPU: Self = Self(1 << 0);
    pub const METAL_GPU: Self = Self(1 << 1);
    pub const ARM_NEON: Self = Self(1 << 2);
    pub const ARM_CRC32: Self = Self(1 << 3);
    pub const ARM_AES: Self = Self(1 << 4);

    #[inline(always)]
    pub const fn has(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline(always)]
    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline(always)]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

/// Active machine capabilities for this process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub units: Units,
    pub cpu_threads: usize,
    pub pinned: bool,
}

/// Packed global state:
/// - bit 63: initialized
/// - bit 62: pinned
/// - bits 32..62: `cpu_threads` (u32 clamped to 30 bits)
/// - bits 0..32: `units.0`
static GLOBAL: AtomicU64 = AtomicU64::new(0);

const BIT_INIT: u64 = 1 << 63;
const BIT_PINNED: u64 = 1 << 62;
const THREADS_MASK: u64 = (1 << 30) - 1;

#[inline(always)]
const fn pack(caps: Capabilities) -> u64 {
    let threads = (caps.cpu_threads as u64) & THREADS_MASK;
    BIT_INIT | if caps.pinned { BIT_PINNED } else { 0 } | (threads << 32) | (caps.units.0 as u64)
}

#[inline(always)]
const fn unpack(bits: u64) -> Capabilities {
    Capabilities {
        units: Units(bits as u32),
        cpu_threads: ((bits >> 32) & THREADS_MASK) as usize,
        pinned: (bits & BIT_PINNED) != 0,
    }
}

/// Compile-time baseline units (zero syscalls).
const fn compiled_units() -> Units {
    let mut u = Units::CPU;
    if cfg!(target_os = "macos") {
        u = u.with(Units::METAL_GPU);
    }
    if cfg!(all(target_arch = "aarch64", target_feature = "neon")) {
        u = u.with(Units::ARM_NEON);
    }
    if cfg!(all(target_arch = "aarch64", target_feature = "crc")) {
        u = u.with(Units::ARM_CRC32);
    }
    if cfg!(all(target_arch = "aarch64", target_feature = "aes")) {
        u = u.with(Units::ARM_AES);
    }
    u
}

fn default_cpu_threads() -> usize {
    // SAFETY: plain POSIX sysconf query, safe before `main` as well.
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    if n > 0 { n as usize } else { std::thread::available_parallelism().map_or(4, |v| v.get()) }
}

impl Capabilities {
    /// Probes runtime hardware capabilities without hardcoded chip constants.
    pub fn discover() -> Self {
        let cpu_threads = default_cpu_threads();
        #[allow(unused_mut)]
        let mut units = Units::CPU;
        #[cfg(target_os = "macos")]
        {
            units = units.with(Units::METAL_GPU);
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                units = units.with(Units::ARM_NEON);
            }
            if std::arch::is_aarch64_feature_detected!("crc") {
                units = units.with(Units::ARM_CRC32);
            }
            if std::arch::is_aarch64_feature_detected!("aes") {
                units = units.with(Units::ARM_AES);
            }
        }
        Self { units, cpu_threads, pinned: false }
    }

    /// Parses a comma-separated unit spec (`all`, `cpu`, `gpu`/`metal`, `no-gpu`, `neon`, `no-neon`, `crc`, `no-crc`,
    /// `aes`, `no-aes`, `threads=N`), setting `pinned = true` and skipping hardware feature-detection syscalls.
    pub fn from_spec(spec: &str) -> Self {
        let mut units = compiled_units();
        let mut threads: Option<usize> = None;
        for raw in spec.split(',') {
            let tok = raw.trim();
            if tok.is_empty() {
                continue;
            }
            match tok.to_ascii_lowercase().as_str() {
                "all" => units = compiled_units(),
                "cpu" => units = units.without(Units::METAL_GPU),
                "gpu" | "metal" => units = units.with(Units::METAL_GPU),
                "no-gpu" | "no-metal" => units = units.without(Units::METAL_GPU),
                "neon" => units = units.with(Units::ARM_NEON),
                "no-neon" => units = units.without(Units::ARM_NEON),
                "crc" | "crc32" => units = units.with(Units::ARM_CRC32),
                "no-crc" | "no-crc32" => units = units.without(Units::ARM_CRC32),
                "aes" => units = units.with(Units::ARM_AES),
                "no-aes" => units = units.without(Units::ARM_AES),
                other => {
                    if let Some(n) = other.strip_prefix("threads=").or_else(|| other.strip_prefix("threads:"))
                        && let Ok(k) = n.parse::<usize>()
                    {
                        threads = Some(k.max(1));
                    } else if let Some(n) = other.strip_prefix("cpu:")
                        && let Ok(k) = n.parse::<usize>()
                    {
                        units = units.without(Units::METAL_GPU);
                        threads = Some(k.max(1));
                    }
                }
            }
        }
        units = units.with(Units::CPU);
        let cpu_threads = threads.unwrap_or_else(default_cpu_threads);
        Self { units, cpu_threads, pinned: true }
    }

    /// Creates a pinned capability set with zero discovery overhead.
    pub const fn pinned(units: Units, cpu_threads: usize) -> Self {
        Self { units, cpu_threads, pinned: true }
    }

    /// Sets the process-wide capabilities (CLI `--units` / REPL override) so subsequent `global()` calls skip
    /// discovery and return `caps`.
    pub fn set_global(caps: Self) {
        GLOBAL.store(pack(caps), Ordering::Release);
    }

    /// Atomically clears `Units::METAL_GPU` on the process-wide capabilities (used when auto-falling back on a
    /// paravirtualized or headless macOS VM without a physical Apple Silicon GPU).
    pub fn disable_gpu() {
        let mut cur = GLOBAL.load(Ordering::Acquire);
        if cur == 0 {
            let _ = init_global();
            cur = GLOBAL.load(Ordering::Acquire);
        }
        loop {
            let next = cur & !(Units::METAL_GPU.0 as u64);
            if next == cur {
                return;
            }
            match GLOBAL.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Process-wide capabilities. Fast path is a single relaxed atomic load; cold initialization checks
    /// `CONCORDE_UNITS` (calling `from_spec` without discovery if set and non-empty) and otherwise calls `discover()`.
    /// Safe to call before `main` (e.g. from boot constructors).
    #[inline(always)]
    pub fn global() -> Self {
        let bits = GLOBAL.load(Ordering::Relaxed);
        if bits != 0 {
            return unpack(bits);
        }
        init_global()
    }

    #[inline(always)]
    pub fn has_gpu(&self) -> bool {
        self.units.has(Units::METAL_GPU)
    }

    #[inline(always)]
    pub fn has_neon(&self) -> bool {
        self.units.has(Units::ARM_NEON)
    }

    #[inline(always)]
    pub fn has_crc32(&self) -> bool {
        self.units.has(Units::ARM_CRC32)
    }

    #[inline(always)]
    pub fn has_aes(&self) -> bool {
        self.units.has(Units::ARM_AES)
    }

    /// Default number of compiler worker threads: honors `cpu_threads` directly when pinned (`--units=cpu:N` /
    /// `CONCORDE_UNITS`), and otherwise reserves 2 cores of headroom on discovered hosts with no hardcoded ceiling.
    #[inline(always)]
    pub fn default_worker_threads(&self) -> usize {
        if self.pinned {
            self.cpu_threads.max(1)
        } else {
            self.cpu_threads.saturating_sub(2).max(1)
        }
    }
}

#[cold]
fn init_global() -> Capabilities {
    // SAFETY: `getenv` with a NUL-terminated name is safe before `main`.
    let env_val = unsafe {
        let p = libc::getenv(c"CONCORDE_UNITS".as_ptr());
        if p.is_null() { None } else { std::ffi::CStr::from_ptr(p).to_str().ok().filter(|s| !s.trim().is_empty()) }
    };
    let caps = match env_val {
        Some(spec) => Capabilities::from_spec(spec),
        None => Capabilities::discover(),
    };
    let packed = pack(caps);
    match GLOBAL.compare_exchange(0, packed, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => caps,
        Err(existing) => unpack(existing),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn units_bit_ops() {
        let u = Units::CPU.with(Units::METAL_GPU).with(Units::ARM_NEON);
        assert!(u.has(Units::CPU));
        assert!(u.has(Units::METAL_GPU));
        assert!(u.has(Units::ARM_NEON));
        assert!(!u.has(Units::ARM_AES));
        let u2 = u.without(Units::METAL_GPU);
        assert!(!u2.has(Units::METAL_GPU));
        assert!(u2.has(Units::CPU));
        assert!(u2.has(Units::ARM_NEON));
    }

    #[test]
    fn from_spec_parses_tokens_and_pins() {
        let cpu = Capabilities::from_spec("cpu,threads=4");
        assert!(cpu.pinned);
        assert!(!cpu.has_gpu());
        assert_eq!(cpu.cpu_threads, 4);

        let bare = Capabilities::from_spec("cpu,no-neon,no-crc,no-aes,threads=2");
        assert_eq!(bare.units, Units::CPU);
        assert_eq!(bare.cpu_threads, 2);
        assert!(!bare.has_gpu());
        assert!(!bare.has_neon());
        assert!(!bare.has_crc32());
        assert!(!bare.has_aes());

        let gpu = Capabilities::from_spec("cpu,metal,neon,crc,aes,threads=8");
        assert!(gpu.has_gpu());
        assert!(gpu.has_neon());
        assert!(gpu.has_crc32());
        assert!(gpu.has_aes());
        assert_eq!(gpu.cpu_threads, 8);

        let pin = Capabilities::from_spec("cpu:16,gpu,neon,crc32,aes");
        assert!(pin.pinned);
        assert!(pin.has_gpu());
        assert!(pin.has_neon());
        assert!(pin.has_crc32());
        assert!(pin.has_aes());
        assert_eq!(pin.cpu_threads, 16);
    }

    #[test]
    fn pack_unpack_round_trips() {
        let c = Capabilities::pinned(Units::CPU.with(Units::ARM_NEON).with(Units::METAL_GPU), 18);
        assert_eq!(unpack(pack(c)), c);
        let d = Capabilities::discover();
        assert_eq!(unpack(pack(d)), d);
        assert!(d.cpu_threads >= 1);
    }

    #[test]
    fn default_worker_threads_honors_pinned_vs_discovered() {
        let pinned16 = Capabilities::from_spec("cpu:16,gpu");
        assert_eq!(pinned16.default_worker_threads(), 16);

        let pinned32 = Capabilities::pinned(Units::CPU, 32);
        assert_eq!(pinned32.default_worker_threads(), 32);

        let pinned0 = Capabilities::pinned(Units::CPU, 0);
        assert_eq!(pinned0.default_worker_threads(), 1);

        let disc18 = Capabilities { units: Units::CPU, cpu_threads: 18, pinned: false };
        assert_eq!(disc18.default_worker_threads(), 16);

        let disc32 = Capabilities { units: Units::CPU, cpu_threads: 32, pinned: false };
        assert_eq!(disc32.default_worker_threads(), 30);

        let disc2 = Capabilities { units: Units::CPU, cpu_threads: 2, pinned: false };
        assert_eq!(disc2.default_worker_threads(), 1);
    }

    #[test]
    fn host_memory_bytes_is_positive_and_consistent() {
        let a = host_memory_bytes();
        let b = host_memory_bytes();
        assert!(a >= (1u64 << 30), "expected >= 1 GiB host RAM, got {a}");
        assert_eq!(a, b);
        assert_eq!(is_low_memory(), a <= LOW_MEMORY_BYTES);
    }

    #[test]
    fn disable_gpu_clears_metal_bit_preserving_other_fields() {
        let prev = GLOBAL.load(Ordering::Acquire);
        let init = Capabilities { units: Units::CPU.with(Units::METAL_GPU).with(Units::ARM_NEON), cpu_threads: 12, pinned: false };
        Capabilities::set_global(init);
        assert!(Capabilities::global().has_gpu());
        Capabilities::disable_gpu();
        let after = Capabilities::global();
        assert!(!after.has_gpu());
        assert!(after.units.has(Units::CPU));
        assert!(after.units.has(Units::ARM_NEON));
        assert_eq!(after.cpu_threads, 12);
        assert!(!after.pinned);
        // Restore prior state so sibling tests see the original process capabilities.
        GLOBAL.store(prev, Ordering::Release);
    }
}
