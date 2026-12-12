//! Fuel in time on the host (`consts::cap`, `consts::pool`, `docs/GPU-SAFETY.md`): every command buffer the resolver
//! encodes has a worst case by construction, the latency of the longest thread of each of its looping dispatches in a
//! row plus every step its pools allow at the GPU's throughput (`safety::buffer_ms`). It is checked against
//! `safety::TARGET_MS` before the commit, and the pools are read back after completion: an emptied pool means a thread
//! ran out of fuel (or the threads together did), which fails the stage. What each buffer took is kept for measurement
//! and printed with `CONCORDE_RESOLVE_FUEL_STATS=1`. The concorde-gpu primitives encoded in the same buffers (scans,
//! sorts) have no data-dependent loops and are not counted.

use concorde_gpu::safety;

/// The worst case of one command buffer as it is encoded.
#[derive(Clone, Debug, Default)]
pub struct Bound {
    pub name: &'static str,
    /// The per-thread cap of every looping dispatch, in order.
    pub caps: Vec<u64>,
    /// The steps of all its pools together.
    pub pool: u64,
}

impl Bound {
    pub fn new(name: &'static str) -> Bound {
        Bound { name, ..Default::default() }
    }

    /// A looping dispatch whose threads take at most `cap` steps each (0: a kernel without loops).
    pub fn cap(&mut self, cap: u32) {
        if cap != 0 {
            self.caps.push(cap as u64);
        }
    }

    /// A pool of `steps` of this command buffer.
    pub fn pool(&mut self, steps: u64) {
        self.pool += steps;
    }

    /// The worst case in milliseconds of GPU time.
    pub fn ms(&self) -> f64 {
        safety::buffer_ms(&self.caps, 0, self.pool, safety::STEP_NS)
    }

    /// `Err` if the worst case is over `safety::TARGET_MS` (the buffer must not be committed).
    pub fn check(&self) -> Result<(), String> {
        let ms = self.ms();
        if ms > safety::TARGET_MS {
            return Err(format!(
                "resolver, command buffer `{}`: its worst case is {ms:.1} ms of GPU time ({} looping dispatches, caps {} \
                 steps in all, pools {} steps), over safety::TARGET_MS ({} ms)",
                self.name,
                self.caps.len(),
                self.caps.iter().sum::<u64>(),
                self.pool,
                safety::TARGET_MS
            ));
        }
        Ok(())
    }
}

/// A pool of `steps`, at most `max` (`Limits::pool_max`) and below `safety::POOL_MAX`.
pub fn pool_of(steps: u64, max: u64) -> u32 {
    steps.min(max).min(safety::POOL_MAX - 1) as u32
}

/// After the command buffer completed: the steps its threads took from a pool of `pool` that has `left`. An emptied
/// pool fails the stage.
pub fn spent(name: &str, what: &str, pool: u32, left: u32) -> Result<u64, String> {
    if left == 0 {
        return Err(format!(
            "resolver, command buffer `{name}`: the pool `{what}` ({pool} steps) was emptied: a kernel thread ran out of \
             fuel (its cap, consts::cap) or the threads together did (consts::pool)"
        ));
    }
    Ok(pool.saturating_sub(left) as u64)
}

/// Whether to print the steps every command buffer took (`CONCORDE_RESOLVE_FUEL_STATS=1`).
pub fn stats_on() -> bool {
    std::env::var_os("CONCORDE_RESOLVE_FUEL_STATS").is_some_and(|v| v == "1")
}

/// One line per command buffer: its name, the steps taken of its pool, and its worst case.
pub fn print(rows: &[(&'static str, u64, u64, f64)]) {
    for &(name, used, pool, ms) in rows {
        eprintln!("resolver fuel: {name}: {used} of {pool} pool steps, worst case {ms:.1} ms");
    }
}
