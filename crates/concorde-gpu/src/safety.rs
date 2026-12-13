//! Fuel in time (docs/GPU-SAFETY.md): the shared shader helper every crate's kernels count their loop steps with
//! (`FUEL_MSL`, prepended to a library's sources), and the cost model the per-crate tables are checked against.
//!
//! A command buffer's worst case, if every thread runs out of fuel, is bounded by two numbers: the steps one thread may
//! take (its cap, at the latency of one step) and the steps all threads may take together (their free steps plus the
//! pool, at the GPU's throughput). `examples/step_cost.rs` measured both on this machine (Apple M5 Pro, 20 GPU cores):
//! a dependent load that misses the caches takes 233 ns, and from about 4k threads on the GPU completes 3,850 such
//! steps per microsecond. A loop step of a kernel reads a few words near each other, which is at most one such load
//! on the throughput side; on the latency side each crate states its own measured cost per step.

/// The shader helper (`GpuFuel`, `fuel_begin`, `fuel_begin_chunk`, `fuel_take`, `fuel_alive`, `fuel_drain`).
pub const FUEL_MSL: &str = include_str!("../shaders/fuel.metal");

/// The largest run of steps a thread prepays from the pool at a time (`GPU_FUEL_CHUNK`; runs double from 1 up to it).
pub const CHUNK: u32 = 256;

/// Pools stay below this (the shader reads a larger old value as a drained pool).
pub const POOL_MAX: u64 = 1 << 31;

/// What a thread that takes `steps` steps beyond its free ones prepays from its pool (`fuel_refill`: runs that double
/// from 1 up to `chunk`, the last one cut to what its cap leaves): fewer than `2 * steps`, and `steps` for 1 or 2.
pub fn prepaid(steps: u64, chunk: u32, cap: u64) -> u64 {
    let steps = steps.min(cap);
    let (mut paid, mut run) = (0u64, 1u64);
    // At most log2(chunk) doubling runs, then one run per `chunk` steps.
    while paid < steps {
        paid += run.min(cap - paid);
        run = (run * 2).min(chunk.max(1) as u64);
    }
    paid
}

/// Nanoseconds of one dependent, cache-missing load (one thread).
pub const STEP_NS: f64 = 233.0;

/// Such loads the whole GPU completes per microsecond once enough threads run.
pub const STEPS_PER_US: f64 = 3850.0;

/// What a command buffer's worst case must stay under (milliseconds of GPU time); 100 ms is the line to stay well
/// under, and the guard's error is at `CONCORDE_GPU_MAX_MS` (1,000 ms).
pub const TARGET_MS: f64 = 50.0;

/// The switch that lets kernels without a time bound run: `CONCORDE_GPU_UNBOUNDED=1`.
pub const UNBOUNDED_ENV: &str = "CONCORDE_GPU_UNBOUNDED";

/// `Ok` only with `CONCORDE_GPU_UNBOUNDED=1`. A GPU path whose kernels are not bounded in time yet (docs/GPU-SAFETY.md,
/// "Unbounded paths") calls this before it builds a context, on top of its own switch, so nothing reaches those kernels
/// without an opt-in that says what it is. `what` names the path in the error.
pub fn unbounded(what: &str) -> Result<(), String> {
    if std::env::var_os(UNBOUNDED_ENV).is_some_and(|v| v == "1") {
        return Ok(());
    }
    Err(format!(
        "{what}: its kernels are not bounded in GPU time (docs/GPU-SAFETY.md); set {UNBOUNDED_ENV}=1 to run them anyway"
    ))
}

/// One dispatch's worst case in milliseconds: `threads` threads, each with `free` steps of its own and a cap of `cap`
/// steps at `step_ns` each, sharing a pool of `pool` steps. The latency side is the longest thread; the throughput side
/// every step the dispatch may take.
pub fn worst_ms(threads: u64, free: u64, cap: u64, pool: u64, step_ns: f64) -> f64 {
    let steps = (threads * free.min(cap) + pool).min(threads * cap);
    let throughput = steps as f64 / STEPS_PER_US / 1e3;
    let latency = cap as f64 * step_ns / 1e6;
    throughput.max(latency)
}

/// A command buffer's worst case in milliseconds when its dispatches run one after another: the longest thread of every
/// dispatch in a row (`caps`: each dispatch's per-thread cap, in steps of `step_ns`), plus every step the buffer may
/// take at the GPU's throughput: the free steps of all its threads together (`free`) and its pool (`pool`). With no free
/// steps (`fuel_begin_chunk(pool, cap, 0, chunk)`), the pool alone bounds the throughput side, however many threads run.
pub fn buffer_ms(caps: &[u64], free: u64, pool: u64, step_ns: f64) -> f64 {
    let latency: f64 = caps.iter().map(|&c| c as f64 * step_ns / 1e6).sum();
    latency + (free + pool) as f64 / STEPS_PER_US / 1e3
}

/// A second cost class, for branchy loops: an interpreter or a rule dispatcher whose threads take different paths
/// through a large switch (`syn_parse`, the checker's rule and drain kernels, `exp_match`). Measured: the parser's
/// critical path on real input costs up to 461 ns per step (the header parse of all of rust-src, one unit scanning a
/// whole file), `examples/branch_cost.rs` 360 ns per step of a switch over a dependent load, the checker's drain lanes
/// 1.5 us per (heavier) step. Its throughput is `BRANCHY_DERATE` times below `STEPS_PER_US`: the parser's body passes
/// over rust-src took 1.2k-1.5k steps per microsecond (2.6-3.2x below), the drain lanes 1.9x.
pub const BRANCHY_STEP_NS: f64 = 500.0;
pub const BRANCHY_DERATE: f64 = 4.0;

/// `buffer_ms` for a command buffer of branchy loops: `BRANCHY_STEP_NS` per step of the longest threads, and the
/// throughput side `BRANCHY_DERATE` times slower.
pub fn branchy_buffer_ms(caps: &[u64], free: u64, pool: u64) -> f64 {
    let latency: f64 = caps.iter().map(|&c| c as f64 * BRANCHY_STEP_NS / 1e6).sum();
    latency + (free + pool) as f64 * BRANCHY_DERATE / STEPS_PER_US / 1e3
}

/// Nanoseconds charged per step of a polling loop or gate dispatch (one thread): twice the branchy step cost.
pub const POLL_STEP_NS: f64 = 1000.0;

/// Longest lease a resident or keep-awake kernel may hold by construction: half the target, so two back to back fit.
pub const LEASE_MAX_MS: f64 = TARGET_MS / 2.0;

/// Fuel (poll steps) of a lease of `ms` milliseconds for one polling thread.
pub fn lease_fuel(ms: f64) -> u32 {
    assert!(ms > 0.0 && ms <= LEASE_MAX_MS, "a lease of {ms} ms is over LEASE_MAX_MS ({LEASE_MAX_MS} ms)");
    (ms * 1e6 / POLL_STEP_NS) as u32
}

/// Worst case (ms) of a dispatch whose `threads` threads each take at most `steps` poll/gate steps.
pub fn poll_ms(threads: u64, steps: u64) -> f64 {
    let latency = steps as f64 * POLL_STEP_NS / 1e6;
    let throughput = (threads * steps) as f64 * BRANCHY_DERATE / STEPS_PER_US / 1e3;
    latency.max(throughput)
}

/// Fails unless a command buffer's worst-case bound `ms` is within [`TARGET_MS`].
pub fn check_budget(what: &str, ms: f64) -> Result<(), String> {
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
        assert!(check_budget("x", poll_ms(1, 25_000)).is_ok());
        assert!(check_budget("x", poll_ms(1, 60_000)).is_err());
    }
}
