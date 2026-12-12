//! Paths inside bodies. Give it the arena nodes of parsed body leaves (`FN_BODY`, `CONST_INIT`, ...) and it resolves
//! every path-bearing node inside them: expression and pattern paths, type paths, trait bounds, shorthand field
//! initialisers and patterns, and identifier patterns (a fresh binding, or the constant / unit constructor they
//! name). Locals, block-level items and `use`s and the owner's generics are in scope; the paths in the headers of
//! items declared inside a body are resolved too (by the body's thread, without its locals).
//!
//! The arena must be the one `resolve_headers` ran on, with the bodies already in it (the header tables are keyed by
//! arena node). Items declared inside bodies get DefIds in `resolve_headers` (no name table entries); see `FORMAT.md`.
//!
//! One GPU thread per body (`res_body_count`, a scan, `res_body_paths`), with a CPU twin in kernel shape
//! (`crate::twin`) that gives the same records; every kernel loop has fuel and each body a status word (`consts::bst`).
//! `chained.rs` commits the same passes without waiting, for a caller that queues them behind other work.

use crate::consts::{bst, slot};
use crate::input::{ArenaView, Hygiene};
use crate::rounds::bind_tab;
use crate::tables::Resolved;
use concorde_gpu::{GpuBuffer, MetalContext, scan};
use std::time::Instant;

/// One resolved node: `res` as in `consts::res` (`LOCAL` payload = the binding's node), `flags`/`rest` as `pf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BodyPath {
    pub node: u32,
    pub res: u32,
    pub flags: u32,
}

/// The records of every body, as the kernels wrote them.
#[derive(Clone, Debug, Default)]
pub struct BodyRes {
    /// The body leaves, in the order given.
    pub bodies: Vec<u32>,
    /// `(node, res, flags | rest)` per path node; body `t` has `recs[off[t]..off[t + 1]]`.
    pub recs: Vec<[u32; 3]>,
    pub off: Vec<u32>,
    /// `consts::bst` bits per body.
    pub status: Vec<u32>,
    /// GPU time of each command buffer, and the host time of the whole call.
    pub gpu_ms: Vec<f64>,
    pub wall_ms: f64,
}

impl BodyRes {
    /// Fails if a kernel loop ran out of fuel (`count_fuel`: the counting pass's), wrote more records than it counted
    /// or more locals than it bounded.
    pub(crate) fn check(&self, count_fuel: u32) -> Result<(), String> {
        let fatal = self.count(bst::FUEL | bst::OUT | bst::LOCALS);
        if fatal != 0 || count_fuel != 0 {
            return Err(format!(
                "body resolver: {} bodies ran out of loop fuel (consts::fuel; counting pass: {}), {} wrote more records \
                 than counted, {} more locals than bounded",
                self.count(bst::FUEL),
                count_fuel != 0,
                self.count(bst::OUT),
                self.count(bst::LOCALS)
            ));
        }
        Ok(())
    }

    /// The records of body `t`.
    pub fn of(&self, t: usize) -> &[[u32; 3]] {
        &self.recs[self.off[t] as usize..self.off[t + 1] as usize]
    }

    /// Bodies whose status has any of `bits`.
    pub fn count(&self, bits: u32) -> usize {
        self.status.iter().filter(|&&s| s & bits != 0).count()
    }

    /// The records as `BodyPath`s, body after body.
    pub fn paths(&self) -> Vec<BodyPath> {
        self.recs.iter().map(|r| BodyPath { node: r[0], res: r[1], flags: r[2] }).collect()
    }
}

/// Bodies per pair of command buffers (one thread per body; the longest body of the std graph takes about 23k loop
/// steps, the whole std graph about 10M). `CONCORDE_BODY_CHUNK` sets it (first runs of the kernel on small inputs).
const CHUNK: usize = 1 << 17;

/// The order the bodies run in: SIMD group `r` takes the `r`-th body of every 32nd of the list sorted by size, so
/// each group holds one body of every size class. Each group takes as long as its longest thread, and threads of
/// similar size diverge on every branch: on the std graph this order takes 13.8 ms of GPU time, the arena order 20
/// ms and largest-first 52 ms.
pub(crate) fn chunk() -> usize {
    std::env::var("CONCORDE_BODY_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(CHUNK).max(1)
}

fn dispatch_order(part: &[u32], sizes: &[u32]) -> Vec<u32> {
    // Sizes read once (the comparisons of a sort by a key read the arena column 2 million times: 2 to 3 ms), ties
    // in list order as in a stable sort.
    let mut keyed: Vec<(std::cmp::Reverse<u32>, u32)> =
        part.iter().enumerate().map(|(t, &b)| (std::cmp::Reverse(sizes[b as usize]), t as u32)).collect();
    keyed.sort_unstable();
    let by_size: Vec<u32> = keyed.into_iter().map(|(_, t)| t).collect();
    let n = by_size.len();
    let rows = n.div_ceil(32);
    let mut order = Vec::with_capacity(n);
    for r in 0..rows {
        for lane in 0..32 {
            if let Some(&t) = by_size.get(lane * rows + r) {
                order.push(t);
            }
        }
    }
    order
}

impl Resolved {
    /// Resolves the paths of `bodies` (arena nodes of body leaves, in the arena `resolve_headers` saw). With `merge`,
    /// the records of type paths and trait bounds also go into the header path table (`merge_body_paths`), in the
    /// same command buffer. Fails if a kernel loop ran out of fuel, wrote more records than it counted or more locals
    /// than it bounded.
    pub fn resolve_bodies(
        &self,
        ctx: &MetalContext,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        bodies: &[u32],
        merge: bool,
    ) -> Result<BodyRes, String> {
        let t0 = Instant::now();
        let mut out = BodyRes { bodies: bodies.to_vec(), off: vec![0], ..Default::default() };
        let mut count_fuel = 0;
        for part in bodies.chunks(chunk()) {
            let (recs, off, status, cf) = self.run_bodies(ctx, arena, hyg, part, merge, None, &mut out)?;
            count_fuel |= cf;
            let base = out.recs.len() as u32;
            // One part on the std graph: its records are moved, not copied.
            if out.recs.is_empty() {
                out.recs = recs;
            } else {
                out.recs.extend(recs);
            }
            out.off.extend(off[1..].iter().map(|&o| base + o));
            out.status.extend(status);
        }
        out.wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        out.check(count_fuel)?;
        Ok(out)
    }

    /// The header pass (`res_head_count`, `res_head_paths`, then the merge): for every body in `bodies`, the records of
    /// the type paths and trait bounds outside its item-free subtrees (`flags`, the splice's node flags, bit 0
    /// `NOT_HEADER`): the paths in the headers of items declared inside bodies, merged into the header path table as
    /// `resolve_bodies` with `merge` would, so collect can run before every body's paths are resolved. Those records
    /// are the full pass's for the same nodes (twin `twin::resolve_heads`, `concorde-front/tests/head_pass.rs`).
    pub fn resolve_body_heads(
        &self,
        ctx: &MetalContext,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        flags: &GpuBuffer<u32>,
        bodies: &[u32],
    ) -> Result<BodyRes, String> {
        let t0 = Instant::now();
        let mut out = BodyRes { bodies: bodies.to_vec(), ..Default::default() };
        let (recs, off, status, cf) = self.run_bodies(ctx, arena, hyg, bodies, true, Some(flags), &mut out)?;
        (out.recs, out.off, out.status) = (recs, off, status);
        out.wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let fatal = out.count(bst::FUEL | bst::OUT);
        if fatal != 0 || cf != 0 {
            return Err(format!(
                "body resolver, header pass: {} bodies ran out of loop fuel (counting pass: {}), {} wrote more \
                 records than counted",
                out.count(bst::FUEL),
                cf != 0,
                out.count(bst::OUT)
            ));
        }
        Ok(out)
    }

    /// Two command buffers: count and scan, then resolve (and merge) into buffers of the counted sizes. Returns the
    /// records, their offsets (`n + 1`), the status words (all in the order of `bodies`) and the counting pass's status.
    /// With `heads` (the node flags), the header pass's kernels.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn run_bodies(
        &self,
        ctx: &MetalContext,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        bodies: &[u32],
        merge: bool,
        heads: Option<&GpuBuffer<u32>>,
        out: &mut BodyRes,
    ) -> Result<(Vec<[u32; 3]>, Vec<u32>, Vec<u32>, u32), String> {
        if bodies.is_empty() {
            return Ok((vec![], vec![0], vec![], 0));
        }
        let count = Resolved::count_begin(ctx, arena, bodies, heads)?;
        let paths = self.paths_begin(ctx, arena, hyg, count, merge, heads, None)?;
        let (parts, gpu_ms) = paths.wait()?;
        out.gpu_ms.extend(gpu_ms);
        Ok(parts)
    }

    /// The counting pass of `bodies` (`res_body_count`, or `res_head_count` with `heads`) and the scan of its counts,
    /// committed. It reads the arena only, so it can run before or beside the resolver.
    pub(crate) fn count_begin(
        ctx: &MetalContext,
        arena: &ArenaView,
        bodies: &[u32],
        heads: Option<&GpuBuffer<u32>>,
    ) -> Result<BodyCount, String> {
        let batch = ctx.begin_batch()?;
        let CountBufs { leaves, counts, cstat } = encode_count(ctx, &batch, arena, bodies, heads)?;
        Ok(BodyCount { nb: bodies.len(), leaves, counts, cstat, pending: batch.commit() })
    }

    /// Waits for the counting pass and commits the paths pass (and the merge) into buffers of the counted sizes. With
    /// `after`, the command buffer first reads a word of that buffer (into a scratch word): Metal then starts the pass
    /// after the command buffers committed before it that write `after`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn paths_begin(
        &self,
        ctx: &MetalContext,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        count: BodyCount,
        merge: bool,
        heads: Option<&GpuBuffer<u32>>,
        after: Option<&GpuBuffer<u32>>,
    ) -> Result<PathsBegun, String> {
        let BodyCount { nb, leaves, counts, cstat, pending } = count;
        let gpu_ms = vec![pending.wait()?];
        let c = counts.as_slice();
        let n_recs = c[nb] as usize;
        let n_locals = (c[2 * nb + 1] - c[nb + 1]) as usize;

        // Every record and status word is written by the kernel.
        let bout = ctx.alloc_buffer::<[u32; 4]>(n_recs + nb)?;
        let locals = ctx.alloc_buffer::<[u32; 4]>(n_locals.max(1))?;
        let (tok_ctx, ctx_crate) = match hyg {
            Some(h) => (h.tok_ctx, h.ctx_crate),
            None => (&self.dummy, &self.dummy2),
        };
        let mut params = self.params;
        params.n_defs = self.n(slot::DEFS) as u32;
        params.n_bodies = nb as u32;
        params.out_cap = n_recs as u32;
        params.has_hyg = hyg.is_some() as u32;
        params.n_ctx = hyg.map_or(0, |h| h.n_ctx);
        let batch = ctx.begin_batch()?;
        if let Some(a) = after {
            let word = ctx.alloc_buffer::<u32>(1)?;
            concorde_gpu::ops::encode_copy_u32(ctx, &batch, a, &word, 1usize)?;
        }
        batch.bind_pipeline(ctx.pipeline(if heads.is_some() { "res_head_paths" } else { "res_body_paths" }));
        bind_tab(&batch, self);
        batch.set_buffer(17, arena.head);
        batch.set_buffer(18, arena.parent);
        batch.set_buffer(19, arena.size);
        batch.set_buffer(20, arena.tok_lo);
        batch.set_buffer(21, arena.payload);
        batch.set_buffer(22, &self.d0);
        batch.set_buffer(23, &self.crates);
        batch.set_buffer(24, &leaves);
        batch.set_buffer(25, &counts);
        batch.set_buffer(26, &bout);
        batch.set_buffer(27, tok_ctx);
        batch.set_bytes(28, &params);
        match heads {
            Some(fl) => batch.set_buffer(29, fl),
            None => batch.set_buffer(29, &locals),
        }
        batch.set_buffer(30, ctx_crate);
        batch.dispatch_threads(nb, 32);
        if merge && n_recs > 0 {
            let nr = n_recs as u32;
            self.encode_merge(ctx, &batch, arena, &bout, &nr, n_recs);
        }
        Ok(PathsBegun { nb, n_recs, counts, cstat, bout, gpu_ms, pending: batch.commit() })
    }

    /// `res_body_merge` over the first `n` records of `recs` (`total` holds `n`).
    fn encode_merge(
        &self,
        ctx: &MetalContext,
        batch: &concorde_gpu::CommandBatch,
        arena: &ArenaView,
        recs: &concorde_gpu::GpuBuffer<[u32; 4]>,
        total: &u32,
        n: usize,
    ) {
        self.bind_merge(ctx, batch, arena, recs);
        batch.set_bytes(6, total);
        batch.dispatch_threads(n, 64);
    }

    /// `res_body_merge` and its buffers but the record count (buffer 6).
    pub(crate) fn bind_merge(
        &self,
        ctx: &MetalContext,
        batch: &concorde_gpu::CommandBatch,
        arena: &ArenaView,
        recs: &concorde_gpu::GpuBuffer<[u32; 4]>,
    ) {
        batch.bind_pipeline(ctx.pipeline("res_body_merge"));
        batch.set_buffer(0, arena.head);
        batch.set_buffer(1, recs);
        batch.set_buffer(2, &self.pnode);
        batch.set_buffer(3, &self.pres);
        batch.set_buffer(4, &self.pflags);
        batch.set_buffer(5, &self.counts);
    }

    /// Writes the records of type paths and trait bounds into the header path table (`pres`, `pflags`), in place of
    /// the `IN_BODY` placeholders `resolve_headers` left (`res_body_merge`); `pnode` stays as it is (sorted). Returns
    /// the GPU time. (`resolve_bodies` with `merge` does the same in its own command buffer.)
    pub fn merge_body_paths(&self, ctx: &MetalContext, arena: &ArenaView, b: &BodyRes) -> Result<f64, String> {
        if b.recs.is_empty() {
            return Ok(0.0);
        }
        let n = b.recs.len();
        let recs: Vec<[u32; 4]> = b.recs.iter().map(|r| [r[0], r[1], r[2], 0]).collect();
        let bout = ctx.upload_slice(&recs)?;
        let batch = ctx.begin_batch()?;
        self.encode_merge(ctx, &batch, arena, &bout, &(n as u32), n);
        batch.commit_and_wait()
    }
}

/// The buffers of a counting pass (`encode_count`).
pub(crate) struct CountBufs {
    /// The leaves, then the body each thread takes.
    pub(crate) leaves: GpuBuffer<u32>,
    /// Records per body at `[0, n]`, locals bounds at `[n + 1, 2n + 1]`, scanned in place (the last word of each half
    /// stays 0, so `counts[n]` is the record total).
    pub(crate) counts: GpuBuffer<u32>,
    /// `BST_FUEL` if a walk ran out of fuel.
    pub(crate) cstat: GpuBuffer<u32>,
}

/// Encodes the counting pass of `bodies` (`res_body_count`, or `res_head_count` with the node flags `heads`) and the
/// scan of its counts into `batch`.
pub(crate) fn encode_count(
    ctx: &MetalContext,
    batch: &concorde_gpu::CommandBatch,
    arena: &ArenaView,
    bodies: &[u32],
    heads: Option<&GpuBuffer<u32>>,
) -> Result<CountBufs, String> {
    let nb = bodies.len();
    let mut list = Vec::with_capacity(2 * nb);
    list.extend_from_slice(bodies);
    list.extend(dispatch_order(bodies, arena.size.as_slice()));
    let b = CountBufs {
        leaves: ctx.upload_slice(&list)?,
        counts: ctx.alloc_zeroed::<u32>(2 * nb + 2)?,
        cstat: ctx.alloc_zeroed::<u32>(1)?,
    };
    let total = ctx.alloc_zeroed::<u32>(1)?;
    batch.bind_pipeline(ctx.pipeline(if heads.is_some() { "res_head_count" } else { "res_body_count" }));
    batch.set_buffer(0, arena.head);
    batch.set_buffer(1, arena.parent);
    batch.set_buffer(2, arena.size);
    batch.set_buffer(3, &b.leaves);
    batch.set_buffer(4, &b.counts);
    batch.set_buffer(5, &b.cstat);
    if let Some(fl) = heads {
        batch.set_buffer(6, fl);
    }
    batch.set_bytes(30, &(nb as u32));
    batch.dispatch_threads(nb, 64);
    scan::encode_scan_u32_total(ctx, batch, &b.counts, &b.counts, &total, 2 * nb + 2)?;
    Ok(b)
}

/// A counting pass committed by `Resolved::body_count_begin`.
#[must_use = "a committed counting pass must be used by `body_paths_begin` (or abandoned)"]
pub struct BodyCount {
    pub(crate) nb: usize,
    /// The leaves, then the body each thread takes.
    pub(crate) leaves: GpuBuffer<u32>,
    pub(crate) counts: GpuBuffer<u32>,
    pub(crate) cstat: GpuBuffer<u32>,
    pub(crate) pending: concorde_gpu::PendingBatch,
}

impl BodyCount {
    /// Waits for what was committed, for a caller that drops it.
    pub fn abandon(self) {
        let _ = self.pending.wait();
    }
}

/// A paths pass committed by `paths_begin`.
pub(crate) struct PathsBegun {
    pub(crate) nb: usize,
    n_recs: usize,
    counts: GpuBuffer<u32>,
    cstat: GpuBuffer<u32>,
    bout: GpuBuffer<[u32; 4]>,
    gpu_ms: Vec<f64>,
    pub(crate) pending: concorde_gpu::PendingBatch,
}

impl PathsBegun {
    /// Waits; the records, their offsets, the status words, the counting pass's status, and the GPU times.
    #[allow(clippy::type_complexity)]
    pub(crate) fn wait(self) -> Result<((Vec<[u32; 3]>, Vec<u32>, Vec<u32>, u32), Vec<f64>), String> {
        let mut gpu_ms = self.gpu_ms;
        gpu_ms.push(self.pending.wait()?);
        let (nb, n_recs) = (self.nb, self.n_recs);
        let off: Vec<u32> = self.counts.as_slice()[..nb + 1].to_vec();
        let b = self.bout.as_slice();
        let recs = b[..n_recs].iter().map(|r| [r[0], r[1], r[2]]).collect();
        let status = b[n_recs..n_recs + nb].iter().map(|r| r[0]).collect();
        Ok(((recs, off, status, self.cstat.as_slice()[0]), gpu_ms))
    }
}
