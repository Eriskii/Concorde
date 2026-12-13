//! Time bounds of the probes' kernels, by construction (docs/GPU-SAFETY.md, docs/MEGAKERNEL.md "Safety").
//!
//! Every loop of every probe kernel runs at most a fuel the host sets, and a polling loop's step (one load or atomic
//! of a word another agent writes, plus a few ALU operations) is charged `POLL_STEP_NS`: twice the conservative
//! (branchy) class of `concorde_gpu::safety`, because a poll of a word the CPU writes may go further than the GPU's
//! caches. A probe asserts its command buffer's worst case before the commit (`check`), and a lease (one resident
//! kernel's life) is at most `LEASE_MAX_MS`.

use concorde_gpu::safety::{BRANCHY_DERATE, STEPS_PER_US, TARGET_MS};

/// Nanoseconds charged per step of a polling loop (one thread).
pub const POLL_STEP_NS: f64 = 1000.0;

/// The longest lease a resident probe kernel may hold, by construction: half the target, so two leases queued back to
/// back still fit one target.
pub const LEASE_MAX_MS: f64 = TARGET_MS / 2.0;

/// The fuel (poll steps) of a lease of `ms` milliseconds for one polling thread.
pub fn lease_fuel(ms: f64) -> u32 {
    assert!(ms > 0.0 && ms <= LEASE_MAX_MS, "a lease of {ms} ms is over LEASE_MAX_MS ({LEASE_MAX_MS} ms)");
    (ms * 1e6 / POLL_STEP_NS) as u32
}

/// The worst case (ms) of a dispatch whose `threads` threads each take at most `steps` poll steps: the longest thread
/// at `POLL_STEP_NS`, or all of them at the derated throughput, whichever is longer.
pub fn poll_ms(threads: u64, steps: u64) -> f64 {
    let latency = steps as f64 * POLL_STEP_NS / 1e6;
    let throughput = (threads * steps) as f64 * BRANCHY_DERATE / STEPS_PER_US / 1e3;
    latency.max(throughput)
}

/// Fails unless a command buffer's worst case `ms` is within the target (50 ms).
pub fn check(what: &str, ms: f64) -> Result<(), String> {
    if ms <= TARGET_MS {
        Ok(())
    } else {
        Err(format!("{what}: worst case {ms:.1} ms is over the target {TARGET_MS} ms; refusing to commit"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leases_fit_the_target() {
        assert_eq!(lease_fuel(LEASE_MAX_MS), 25_000);
        assert!(poll_ms(1, lease_fuel(LEASE_MAX_MS) as u64) <= LEASE_MAX_MS);
        assert!(check("x", poll_ms(1, 25_000)).is_ok());
        assert!(check("x", poll_ms(1, 60_000)).is_err());
    }
}
