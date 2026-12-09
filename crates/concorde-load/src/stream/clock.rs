//! A cheap clock for the per-phase timers: the CPU's virtual counter (about 2 ns to read; `Instant::now` goes through
//! `mach_absolute_time` and costs 25 to 250 ns when many threads read it at once, which is a visible share of a
//! file's work).

/// Ticks of the counter.
#[derive(Clone, Copy)]
pub struct Tick(u64);

#[cfg(target_arch = "aarch64")]
fn read() -> u64 {
    let v: u64;
    // SAFETY: reads the virtual counter, which user space may read.
    unsafe { std::arch::asm!("mrs {}, cntvct_el0", out(reg) v, options(nomem, nostack, preserves_flags)) };
    v
}

#[cfg(target_arch = "aarch64")]
fn frequency() -> f64 {
    let v: u64;
    // SAFETY: reads the counter frequency register, which user space may read.
    unsafe { std::arch::asm!("mrs {}, cntfrq_el0", out(reg) v, options(nomem, nostack, preserves_flags)) };
    v as f64
}

#[cfg(not(target_arch = "aarch64"))]
fn read() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

#[cfg(not(target_arch = "aarch64"))]
fn frequency() -> f64 {
    1e9
}

impl Tick {
    #[inline(always)]
    pub fn now() -> Tick {
        Tick(read())
    }

    /// Ticks since `earlier`.
    #[inline(always)]
    pub fn since(self, earlier: Tick) -> u64 {
        self.0.wrapping_sub(earlier.0)
    }
}

/// Milliseconds in `ticks`.
pub fn ms(ticks: u64) -> f64 {
    ticks as f64 * 1e3 / frequency()
}
