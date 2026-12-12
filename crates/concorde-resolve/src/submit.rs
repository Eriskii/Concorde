//! The header resolution's command buffers as they are sent: each one's worst case is checked before its commit
//! (`crate::bound`), and after they completed, what they took of their pools (`pipeline.rs`).

use crate::bound::{self, Bound, pool_of};
use crate::gpu::Gpu;
use crate::tables::Resolved;
use concorde_gpu::PendingBatch;
use std::time::Instant;

/// Where a command buffer's pool lives: a word of `status`, or `res_imp_emit`'s after the overflow word of
/// `explicit_pre`.
#[derive(Clone, Copy)]
pub(crate) enum At {
    Status(usize),
    ImpEmit,
}

/// A committed command buffer: its worst case and its pools.
pub(crate) struct Sent {
    bound: Bound,
    pools: Vec<(At, u32)>,
    pub(crate) batch: PendingBatch,
}

/// Commits `g` with its `pools` (already written), unless its worst case is over the target: then it waits for the
/// buffers sent before it and fails.
pub(crate) fn send(sent: &mut Vec<Sent>, g: Gpu, pools: &[(At, u32)]) -> Result<(), String> {
    let mut bound = g.bound.into_inner();
    for &(_, p) in pools {
        bound.pool(p as u64);
    }
    if let Err(e) = bound.check() {
        for s in sent.drain(..) {
            let _ = s.batch.wait();
        }
        return Err(e);
    }
    sent.push(Sent { bound, pools: pools.to_vec(), batch: g.batch.commit() });
    Ok(())
}

/// Waits for the sent command buffers in order, keeps their times and what they took of their pools, and fails if a
/// pool was emptied (a thread ran out of fuel).
pub(crate) fn wait_all(r: &mut Resolved, sent: Vec<Sent>, t0: Instant) -> Result<(), String> {
    let mut err = None;
    let mut done = Vec::with_capacity(sent.len());
    for s in sent {
        match s.batch.wait() {
            Ok(ms) => {
                r.stats.gpu_ms.push(ms);
                r.stats.wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            Err(e) => err = err.or(Some(e)),
        }
        done.push((s.bound, s.pools));
    }
    if let Some(e) = err {
        return Err(e);
    }
    for (b, pools) in done {
        let mut used = 0;
        for (at, p) in pools {
            let (what, left) = match at {
                At::Status(w) => ("status", r.status.as_slice()[w]),
                At::ImpEmit => ("res_imp_emit", r.explicit_pre.as_slice()[r.n_crates + 1]),
            };
            used += bound::spent(b.name, what, p, left)?;
        }
        r.stats.fuel.push((b.name, used, b.pool, b.ms()));
    }
    Ok(())
}

/// Writes the pool of status word `w` (`st::POOL0..`) for the next command buffer that uses it.
pub(crate) fn put_pool(r: &mut Resolved, w: usize, steps: u64) -> (At, u32) {
    let p = pool_of(steps, r.limits.pool_max);
    r.status.as_mut_slice()[w] = p;
    (At::Status(w), p)
}

/// The pool of status word `w` for a command buffer committed right after another, which arms it (`Gpu::arm`): empty
/// until then.
pub(crate) fn armed_pool(r: &mut Resolved, w: usize, steps: u64) -> (At, u32) {
    r.status.as_mut_slice()[w] = 0;
    (At::Status(w), pool_of(steps, r.limits.pool_max))
}
