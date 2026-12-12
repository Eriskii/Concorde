//! The header resolution's command buffers as they are sent (`crate::gpu::Gpu` commits them): each one's worst case is
//! checked before its commit (`crate::bound`), and after they completed, what they took of their pools.

use crate::bound::{self, Bound};
use crate::tables::Resolved;
use concorde_gpu::PendingBatch;
use std::time::Instant;

/// Where a command buffer's pool lives: a word of `status`, or `res_imp_emit`'s after the overflow word of
/// `explicit_pre`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum At {
    Status(usize),
    ImpEmit,
    /// The pool of the body resolver's counting pass (its `cstat[1]`, armed again by each part).
    Count,
}

/// A committed command buffer: its worst case, its pools, and once it completed its GPU time and what was left of its
/// status-word pools (read then, since a later command buffer of the chain may charge the same word).
pub(crate) struct Sent {
    pub(crate) bound: Bound,
    pub(crate) pools: Vec<(At, u32)>,
    batch: Option<PendingBatch>,
    pub(crate) done: Option<(f64, Vec<u32>)>,
}

impl Sent {
    pub(crate) fn new(bound: Bound, pools: Vec<(At, u32)>, batch: PendingBatch) -> Sent {
        Sent { bound, pools, batch: Some(batch), done: None }
    }

    /// Waits for it and reads what is left of its status-word pools from `status`.
    pub(crate) fn settle(&mut self, status: &[u32]) -> Result<(), String> {
        if let Some(b) = self.batch.take() {
            let ms = b.wait()?;
            let left = self.pools.iter().filter_map(|p| if let At::Status(w) = p.0 { Some(status[w]) } else { None });
            self.done = Some((ms, left.collect()));
        }
        Ok(())
    }

    /// Waits for it, for a caller that fails.
    pub(crate) fn abandon(self) {
        if let Some(b) = self.batch {
            let _ = b.wait();
        }
    }
}

/// Waits for the sent command buffers in order, keeps their times and what they took of their pools, and fails with a
/// fuel error (`bound::FUEL_ERR`) if a pool was emptied (a thread ran out of fuel).
pub(crate) fn wait_all(r: &mut Resolved, sent: Vec<Sent>, t0: Instant) -> Result<(), String> {
    let mut err = None;
    let mut done = Vec::with_capacity(sent.len());
    for mut s in sent {
        match s.settle(r.status.as_slice()) {
            Ok(()) => {
                if let Some((ms, _)) = &s.done {
                    r.stats.gpu_ms.push(*ms);
                    r.stats.wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
            }
            Err(e) => err = err.or(Some(e)),
        }
        done.push(s);
    }
    if let Some(e) = err {
        return Err(e);
    }
    let mut fuel = None;
    for s in done {
        let mut used = 0;
        let mut left = s.done.as_ref().map(|d| d.1.clone()).unwrap_or_default().into_iter();
        for &(at, p) in &s.pools {
            let (what, l) = match at {
                At::Status(_) => ("status", left.next().unwrap_or(0)),
                At::ImpEmit => ("res_imp_emit", r.explicit_pre.as_slice()[r.n_crates + 1]),
                At::Count => unreachable!("the header chain has no counting pass"),
            };
            match bound::spent(s.bound.name, what, p, l) {
                Ok(u) => used += u,
                Err(e) => fuel = fuel.or(Some(e)),
            }
        }
        r.stats.fuel.push((s.bound.name, used, s.bound.pool, s.bound.ms()));
    }
    fuel.map_or(Ok(()), Err)
}
