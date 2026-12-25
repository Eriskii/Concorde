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
//! Every command buffer has a worst case by construction in the conservative class (`crate::bound`): the counting pass
//! over all bodies (in parts, each a command buffer, only for inputs several times the std graph), then the paths in as
//! many parts of the dispatch order as their pool share needs (`crate::gpu::Gpu::threads_parts`: two on the std
//! graph, with half the other passes' margin: `PATHS_MARGIN`), each part's pool armed from the one before. A pass whose threads run out of fuel is resolved by the twin
//! instead (`BodyRes::redone`): the same records, or, if a twin loop runs out of its budget too, the fuel error.
//! `chained.rs` commits the same passes without waiting, for a caller that queues them behind other work.

use crate::bound::{self, Bound, FUEL_ERR, is_fuel, pool_of};
use crate::consts::{bst, cap, pool, st};
use crate::gpu::Gpu;
use crate::input::{ArenaView, Hygiene};
use crate::rounds::{bind, bind_tab};
use crate::submit::{At, Sent};
use crate::tables::{Params, Resolved};
use concorde_gpu::{CommandBatch, GpuBuffer, MetalContext, PendingBatch, scan};
use std::time::Instant;

/// One resolved node: `res` as in `consts::res` (`LOCAL` payload = the binding's node), `flags`/`rest` as `pf`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BodyPath {
    pub node: u32,
    pub res: u32,
    pub flags: u32,
}

/// The records of every body, as the kernels (or their twin) wrote them.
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
    /// Per command buffer (`crate::bound`): its name, the steps its threads took, its pool, its worst case in ms.
    pub fuel: Vec<FuelRow>,
    /// The kernels ran out of fuel and the CPU twin made these records (`crate::twin`).
    pub redone: bool,
}

/// A command buffer's fuel (`crate::bound`): its name, the steps its threads took, its pool, its worst case in ms.
pub type FuelRow = (&'static str, u64, u64, f64);

impl BodyRes {
    /// Fails if a kernel loop ran out of fuel (`count_fuel`: the counting pass's), wrote more records than it counted
    /// or more locals than it bounded (a fuel error: the twin redoes it).
    pub(crate) fn check(&self, count_fuel: u32) -> Result<(), String> {
        let fatal = self.count(bst::FUEL | bst::OUT | bst::LOCALS);
        if fatal != 0 || count_fuel != 0 {
            return Err(format!(
                "{FUEL_ERR} body resolver: {} bodies ran out of loop fuel (consts::fuel; counting pass: {}), {} wrote \
                 more records than counted, {} more locals than bounded",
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

/// The order the bodies run in: SIMD group `r` takes the `r`-th body of every 32nd of the list sorted by size, so
/// each group holds one body of every size class. Each group takes as long as its longest thread, and threads of
/// similar size diverge on every branch: on the std graph this order takes 13.8 ms of GPU time, the arena order 20
/// ms and largest-first 52 ms. A part of the paths pass (`part_range`) is a range of this order: every size class.
/// Writes the interleaved dispatch order of `part` directly into `dst` (`dst.len() == part.len()`), avoiding an
/// intermediate `Vec<u32>` when writing straight into a Metal `leaves` buffer.
fn dispatch_order_into(part: &[u32], sizes: &[u32], dst: &mut [u32]) {
    debug_assert_eq!(dst.len(), part.len());
    // Sizes read once (the comparisons of a sort by a key read the arena column 2 million times: 2 to 3 ms), ties
    // in list order as in a stable sort.
    let mut keyed: Vec<(std::cmp::Reverse<u32>, u32)> =
        part.iter().enumerate().map(|(t, &b)| (std::cmp::Reverse(sizes[b as usize]), t as u32)).collect();
    keyed.sort_unstable();
    let n = keyed.len();
    let rows = n.div_ceil(32);
    let mut w = 0usize;
    for r in 0..rows {
        for lane in 0..32 {
            if let Some(&(_, t)) = keyed.get(lane * rows + r) {
                dst[w] = t;
                w += 1;
            }
        }
    }
    debug_assert_eq!(w, n);
}

#[cfg(test)]
fn dispatch_order(part: &[u32], sizes: &[u32]) -> Vec<u32> {
    let mut order = vec![0u32; part.len()];
    dispatch_order_into(part, sizes, &mut order);
    order
}

/// Unpacks GPU `[u32; 4]` body path records into `[u32; 3]`, parallelizing page faults and copies across
/// `shared_pool()` for large corpora (`>= 65_536` records, e.g. `~2–4M` records on `rustc`).
fn unpack_recs(src: &[[u32; 4]]) -> Vec<[u32; 3]> {
    let n = src.len();
    const PAR_MIN: usize = 65_536;
    const CHUNK: usize = 16_384;
    if n < PAR_MIN || concorde_cpu::Capabilities::global().cpu_threads <= 2 {
        return src.iter().map(|r| [r[0], r[1], r[2]]).collect();
    }
    let mut out: Vec<[u32; 3]> = Vec::with_capacity(n);
    let dst = concorde_cpu::RawSlice::new(out.as_mut_ptr(), n);
    concorde_cpu::shared_pool().for_each_claimed(n.div_ceil(CHUNK), 0, |c| {
        let lo = c * CHUNK;
        let hi = (lo + CHUNK).min(n);
        // SAFETY: chunks `lo..hi` are disjoint across workers and within `out`'s reserved capacity `n`.
        unsafe {
            let p = dst.as_ptr().add(lo);
            for (k, r) in src[lo..hi].iter().enumerate() {
                p.add(k).write([r[0], r[1], r[2]]);
            }
        }
    });
    // SAFETY: every index in `0..n` was initialized by exactly one chunk above.
    unsafe { out.set_len(n) };
    out
}

/// Packs `[u32; 3]` body path records directly into `out` (`out.len() == src.len()`, e.g. Metal shared storage),
/// parallelizing large batches across `shared_pool()` with zero intermediate heap `Vec<[u32; 4]>`.
fn pack_recs_into(src: &[[u32; 3]], out: &mut [[u32; 4]]) {
    let n = src.len();
    debug_assert_eq!(out.len(), n);
    const PAR_MIN: usize = 65_536;
    const CHUNK: usize = 16_384;
    if n < PAR_MIN || concorde_cpu::Capabilities::global().cpu_threads <= 2 {
        for (d, r) in out.iter_mut().zip(src) {
            *d = [r[0], r[1], r[2], 0];
        }
        return;
    }
    let dst = concorde_cpu::RawSlice::new(out.as_mut_ptr(), n);
    concorde_cpu::shared_pool().for_each_claimed(n.div_ceil(CHUNK), 0, |c| {
        let lo = c * CHUNK;
        let hi = (lo + CHUNK).min(n);
        // SAFETY: chunks `lo..hi` are disjoint across workers and within `out`.
        unsafe {
            let p = dst.as_ptr().add(lo);
            for (k, r) in src[lo..hi].iter().enumerate() {
                p.add(k).write([r[0], r[1], r[2], 0]);
            }
        }
    });
}

#[cfg(test)]
fn pack_recs(src: &[[u32; 3]]) -> Vec<[u32; 4]> {
    let mut out = vec![[0u32; 4]; src.len()];
    pack_recs_into(src, &mut out);
    out
}

/// The nodes of the bodies `bodies` (the shares of a body pass scale with them).
pub(crate) fn body_nodes(bodies: &[u32], sizes: &[u32]) -> u64 {
    bodies.iter().map(|&b| sizes[b as usize] as u64).sum()
}

/// A body pass's share of a pool: `MARGIN` times what it took on the std graph (`steps`, over `pool::BODY_NODES` body
/// nodes) for `nodes` body nodes.
pub(crate) fn body_share(steps: u64, nodes: u64) -> u64 {
    (pool::MARGIN * steps).saturating_mul(nodes.max(1)).div_ceil(pool::BODY_NODES).max(pool::MIN)
}

/// The margin of the paths pass's pools over what the std graph's bodies took (the other passes: `pool::MARGIN`).
pub(crate) const PATHS_MARGIN: u64 = 2;

/// Threads of the CPU twin.
fn twin_threads() -> usize {
    concorde_cpu::Capabilities::global().default_worker_threads()
}

impl Resolved {
    /// Resolves the paths of `bodies` (arena nodes of body leaves, in the arena `resolve_headers` saw). With `merge`,
    /// the records of type paths and trait bounds also go into the header path table (`merge_body_paths`), after the
    /// records are in. Bodies whose kernels run out of fuel are resolved by the CPU twin (`BodyRes::redone`); fails if
    /// the twin's loops run out of their budgets, or a kernel wrote more records than it counted or more locals than
    /// it bounded and the twin did too.
    pub fn resolve_bodies(
        &self,
        ctx: &MetalContext,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        bodies: &[u32],
        merge: bool,
    ) -> Result<BodyRes, String> {
        self.body_pass(ctx, arena, hyg, bodies, None, merge)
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
        self.body_pass(ctx, arena, hyg, bodies, Some(flags), true)
    }

    /// `resolve_bodies` (`heads: None`) or `resolve_body_heads` (the splice's node flags), waited for.
    fn body_pass(
        &self,
        ctx: &MetalContext,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        bodies: &[u32],
        heads: Option<&GpuBuffer<u32>>,
        merge: bool,
    ) -> Result<BodyRes, String> {
        let t0 = Instant::now();
        let gpu = (|| {
            let count = Resolved::count_begin(ctx, arena, bodies, heads, self.limits.pool_max)?;
            self.paths_begin(ctx, arena, hyg, count, heads, None)?.wait(bodies)
        })();
        let mut out = self.or_twin(gpu, arena, hyg, bodies, heads)?;
        if merge && !out.recs.is_empty() {
            out.gpu_ms.push(self.merge_body_paths(ctx, arena, &out)?);
        }
        out.wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(out)
    }

    /// `gpu`, the result of a body pass on the GPU, or, if its kernels ran out of fuel (and `Limits::redo`), the CPU
    /// twin's records of `bodies` (`heads`: the header pass's, with the splice's node flags).
    pub(crate) fn or_twin(
        &self,
        gpu: Result<BodyRes, String>,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        bodies: &[u32],
        heads: Option<&GpuBuffer<u32>>,
    ) -> Result<BodyRes, String> {
        let e = match gpu {
            Err(e) if is_fuel(&e) && self.limits.redo => e,
            r => return r,
        };
        let ta = crate::twin::arena(arena, hyg);
        let t = match heads {
            Some(fl) => crate::twin::resolve_heads_no_meters(self, &ta, fl.as_slice(), bodies, twin_threads()),
            None => crate::twin::resolve_bodies_no_meters(self, &ta, bodies, twin_threads()),
        };
        let out = BodyRes {
            bodies: bodies.to_vec(),
            recs: t.recs,
            off: t.off,
            status: t.status,
            redone: true,
            ..Default::default()
        };
        out.check(t.count_status).map_err(|twin| format!("{e}; and on the CPU twin: {twin}"))?;
        Ok(out)
    }

    /// The counting pass of `bodies` (`res_body_count`, or `res_head_count` with `heads`) and the scan of its counts,
    /// committed (a command buffer per part: one unless the bodies are several times the std graph's), with pools of at
    /// most `pool_max` (`Limits::pool_max`). It reads the arena only, so it can run before or beside the resolver.
    pub(crate) fn count_begin(
        ctx: &MetalContext,
        arena: &ArenaView,
        bodies: &[u32],
        heads: Option<&GpuBuffer<u32>>,
        pool_max: u64,
    ) -> Result<BodyCount, String> {
        let (b, k, value) = count_bufs(ctx, arena, bodies, heads, pool_max)?;
        let mut parts = Vec::with_capacity(k as usize);
        for j in 0..k {
            let mut bound = Bound::new(if heads.is_some() { "header pass count" } else { "body count" });
            bound.cap(b.cap);
            bound.pool(value as u64);
            if let Err(e) = bound.check() {
                for (_, p) in parts {
                    let _ = PendingBatch::wait(p);
                }
                return Err(e);
            }
            let batch = ctx.begin_batch()?;
            encode_count(ctx, &batch, arena, &b, heads, j, k)?;
            parts.push((bound, batch.commit()));
        }
        Ok(BodyCount { nb: bodies.len(), bufs: b, value, parts })
    }

    /// Waits for the counting pass and commits the paths pass into buffers of the counted sizes: a chain of command
    /// buffers (`crate::gpu::Gpu`) over a copy of the status words, the paths in parts. With `after`, the first command
    /// buffer first reads a word of that buffer (into a scratch word): Metal then starts the pass after the command
    /// buffers committed before it that write `after`. With `heads`, the header pass's kernels. A counting pass that
    /// ran out of fuel is a fuel error here.
    pub(crate) fn paths_begin(
        &self,
        ctx: &MetalContext,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        count: BodyCount,
        heads: Option<&GpuBuffer<u32>>,
        after: Option<&GpuBuffer<u32>>,
    ) -> Result<PathsBegun, String> {
        let BodyCount { nb, bufs, value, parts } = count;
        let mut gpu_ms = Vec::with_capacity(parts.len());
        let mut fuel = Vec::new();
        let k = parts.len();
        for (j, (b1, p)) in parts.into_iter().enumerate() {
            gpu_ms.push(p.wait()?);
            // The parts share one pool word, armed again by each: only the last one's leftover is known.
            let used = if j + 1 == k { bound::spent(b1.name, "cstat", value, bufs.cstat.as_slice()[1])? } else { 0 };
            fuel.push((b1.name, used, b1.pool, b1.ms()));
        }
        if bufs.cstat.as_slice()[0] != 0 {
            return Err(format!("{FUEL_ERR} body resolver: the counting pass ran out of loop fuel (consts::fuel)"));
        }
        let c = bufs.counts.as_slice();
        let n_recs = c[nb] as usize;
        let n_locals = (c[2 * nb + 1] - c[nb + 1]) as usize;
        // Every record and status word is written by the kernel.
        let bout = ctx.alloc_buffer::<[u32; 4]>(n_recs + nb)?;
        let locals = ctx.alloc_buffer::<[u32; 4]>(n_locals.max(1))?;
        let mut params = self.body_params(hyg, nb, n_recs);
        params.n_defs = self.n(crate::consts::slot::DEFS) as u32;
        params.pool = st::POOL0 as u32;
        let (kernel, capv, steps) = match heads {
            Some(_) => ("res_head_paths", cap::HEAD_PATHS, pool::HEAD_PATHS),
            None => ("res_body_paths", cap::BODY_PATHS, pool::BODY_PATHS),
        };
        // Parts of the dispatch order, each a command buffer of its own with its own pool (a copy of the status words).
        // Metal runs them one after the other (they bind the same arena and tables), and each takes about as long as
        // the longest body in it (the dispatch order gives every part a body of every size class), so the paths take
        // half the margin of the other passes (`PATHS_MARGIN`: two parts on the std graph, 14.4 and 7.2 ms; four were
        // 31 ms); a pass that runs out goes to the CPU twin, which resolves the std graph's bodies in 7 ms.
        let share = match heads {
            Some(_) => (body_share(steps, bufs.nodes) * PATHS_MARGIN / pool::MARGIN)
                .max((n_recs as u64).saturating_mul(256)),
            None => body_share(steps, bufs.nodes) * PATHS_MARGIN / pool::MARGIN,
        };
        let parts = Gpu::parts_for(capv, share);
        let value = pool_of(share.div_ceil(parts as u64), self.limits.pool_max).max(1);
        let mut sent: Vec<(Sent, GpuBuffer<u32>)> = Vec::with_capacity(parts as usize);
        for part in 0..parts {
            let mut words = self.status.as_slice().to_vec();
            words[st::POOL0] = value;
            let stat = ctx.upload_slice(&words)?;
            let mut b = Bound::new(kernel);
            b.cap(capv);
            b.pool(value as u64);
            if let Err(e) = b.check() {
                for (x, _) in sent {
                    x.abandon();
                }
                return Err(e);
            }
            let batch = ctx.begin_batch()?;
            if let Some(a) = after {
                let word = ctx.scratch::<u32>(&batch, 1)?;
                concorde_gpu::ops::encode_copy_u32(ctx, &batch, a, &word, 1usize)?;
            }
            let mut p = params;
            (p.part, p.parts) = (part, parts);
            batch.bind_pipeline(ctx.pipeline(kernel));
            self.bind_paths(&batch, hyg, &stat, arena, &bufs, &bout);
            batch.set_bytes(28, &p);
            match heads {
                Some(fl) => batch.set_buffer(29, fl),
                None => batch.set_buffer(29, &locals),
            }
            batch.dispatch_threads(nb.div_ceil(parts as usize).max(1), 32);
            sent.push((Sent::new(b, vec![(At::Status(st::POOL0), value)], batch.commit()), stat));
        }
        Ok(PathsBegun { nb, out_cap: n_recs, bufs, bout, gpu_ms, fuel, sent })
    }

    /// `res_body_merge` and its buffers but the record count (buffer 6), on the pool at word `pool.1` of `pool.0`.
    pub(crate) fn bind_merge(
        &self,
        ctx: &MetalContext,
        batch: &CommandBatch,
        arena: &ArenaView,
        recs: &GpuBuffer<[u32; 4]>,
        pool: (&GpuBuffer<u32>, usize),
    ) {
        batch.bind_pipeline(ctx.pipeline("res_body_merge"));
        bind!(batch; arena.head, recs, &self.pnode, &self.pres, &self.pflags, &self.counts, (at 7, pool.0, pool.1 * 4));
    }

    /// Writes the records of type paths and trait bounds into the header path table (`pres`, `pflags`), in place of
    /// the `IN_BODY` placeholders `resolve_headers` left (`res_body_merge`); `pnode` stays as it is (sorted). Returns
    /// the GPU time. Records the merge does not finish (a pool that runs out) are merged by the twin's (`twin::merge`),
    /// since a merged slot is no placeholder any more.
    pub fn merge_body_paths(&self, ctx: &MetalContext, arena: &ArenaView, b: &BodyRes) -> Result<f64, String> {
        if b.recs.is_empty() {
            return Ok(0.0);
        }
        let n = b.recs.len();
        // Pack directly into Metal shared storage in parallel (eliminates intermediate `Vec<[u32; 4]>` + serial memcpy).
        let mut bout = ctx.alloc_buffer::<[u32; 4]>(n)?;
        pack_recs_into(&b.recs, bout.as_mut_slice());
        // About 2.2 steps a record on the std graph; split into <= TARGET_MS parts on large graphs.
        let share = (pool::MARGIN * pool::MERGE).saturating_mul(n as u64).div_ceil(pool::BODY_RECS).max(pool::MIN);
        let k = Gpu::parts_for(cap::MERGE, share);
        let per = n.div_ceil(k as usize).max(1);
        let p = pool_of(share.div_ceil(k as u64), self.limits.pool_max).max(1);
        let mut bm = Bound::new("merge");
        bm.cap(cap::MERGE);
        bm.pool(p as u64);
        bm.check()?;
        let mut ms = 0.0;
        let mut fuel_err = None;
        for part in 0..k {
            let base = part as usize * per;
            let len = n.saturating_sub(base).min(per);
            if len == 0 {
                break;
            }
            let pw = ctx.upload_slice(&[p])?;
            let batch = ctx.begin_batch()?;
            self.bind_merge(ctx, &batch, arena, &bout, (&pw, 0));
            batch.set_bytes(6, &(n as u32));
            batch.set_bytes(8, &(base as u32));
            batch.dispatch_threads(len, 64);
            ms += batch.commit_and_wait()?;
            if let Err(e) = bound::spent(bm.name, "pool", p, pw.as_slice()[0]) {
                fuel_err = Some(e);
                break;
            }
        }
        if let Some(e) = fuel_err {
            if !(is_fuel(&e) && self.limits.redo) {
                return Err(e);
            }
            // On the host: the slots the kernel merged hold the same values, the others their placeholders.
            self.merge_body_paths_cpu(arena, b);
        }
        Ok(ms)
    }

    /// Merges the type-path and trait-bound records of `b` into the header path table directly on the CPU (shared
    /// storage), replacing `IN_BODY` placeholders identically to `res_body_merge`.
    pub fn merge_body_paths_cpu(&self, arena: &ArenaView, b: &BodyRes) {
        if b.recs.is_empty() {
            return;
        }
        let np = self.n(crate::consts::slot::PATHS);
        let head = arena.head.as_slice();
        let (mut pres, mut pflags) = (self.pres.reinterpret::<u32>(), self.pflags.reinterpret::<u32>());
        crate::twin::merge(head, &b.recs, &self.pnode.as_slice()[..np], pres.as_mut_slice(), pflags.as_mut_slice());
    }
    /// A copy of the status words (the lookup tables read `st::DYN_EXT`, queries count `st::FUEL`) with a pool of
    /// `steps` (at most `Limits::pool_max`) at `st::POOL0`, for a command buffer of the queries.
    pub(crate) fn status_with_pool(&self, ctx: &MetalContext, steps: u64) -> Result<(GpuBuffer<u32>, u32), String> {
        let p = pool_of(steps, self.limits.pool_max);
        let mut s = self.status.as_slice().to_vec();
        s[st::POOL0] = p;
        Ok((ctx.upload_slice(&s)?, p))
    }

    /// The parameters of a body pass over `nb` bodies with room for `out_cap` records.
    pub(crate) fn body_params(&self, hyg: Option<Hygiene>, nb: usize, out_cap: usize) -> Params {
        Params {
            n_bodies: nb as u32,
            out_cap: out_cap as u32,
            has_hyg: hyg.is_some() as u32,
            n_ctx: hyg.map_or(0, |h| h.n_ctx),
            ..self.params
        }
    }

    /// Binds `res_body_paths` or `res_head_paths` but buffers 28 and 29 (the parameters; the locals or the node
    /// flags).
    pub(crate) fn bind_paths(
        &self,
        b: &CommandBatch,
        hyg: Option<Hygiene>,
        stat: &GpuBuffer<u32>,
        arena: &ArenaView,
        bufs: &CountBufs,
        bout: &GpuBuffer<[u32; 4]>,
    ) {
        let (tok_ctx, ctx_crate) = self.hygiene_bufs(hyg);
        bind_tab(b, self);
        bind!(b, 16; stat, arena.head, arena.parent, arena.size, arena.tok_lo, arena.payload,
            &self.d0, &self.crates, &bufs.leaves, &bufs.counts, bout, tok_ctx, (at_buf 30, ctx_crate));
    }
}

/// The buffers of a counting pass (`count_bufs`).
pub(crate) struct CountBufs {
    /// The leaves, then the body each thread takes.
    pub(crate) leaves: GpuBuffer<u32>,
    /// Records per body at `[0, n]`, locals bounds at `[n + 1, 2n + 1]`, scanned in place (the last word of each half
    /// stays 0, so `counts[n]` is the record total).
    pub(crate) counts: GpuBuffer<u32>,
    /// `BST_FUEL` if a walk ran out of fuel, then the pass's pool, then the pool each part arms it with.
    pub(crate) cstat: GpuBuffer<u32>,
    /// The pool value each part arms `cstat[1]` with (passed via `set_bytes` to `res_arm` for 256-byte alignment).
    pub(crate) value: u32,
    /// The bodies' nodes (what the shares scale with) and the kernel's cap.
    pub(crate) nodes: u64,
    pub(crate) cap: u32,
}

/// The buffers of the counting pass of `bodies`, the parts it is cut into and each part's pool.
pub(crate) fn count_bufs(
    ctx: &MetalContext,
    arena: &ArenaView,
    bodies: &[u32],
    heads: Option<&GpuBuffer<u32>>,
    pool_max: u64,
) -> Result<(CountBufs, u32, u32), String> {
    let nb = bodies.len();
    let sizes = arena.size.as_slice();
    // Write `bodies` and `dispatch_order` directly into Metal shared storage (zero intermediate `list` / `order` Vecs).
    let mut leaves = ctx.alloc_buffer::<u32>((2 * nb).max(1))?;
    if nb > 0 {
        let ls = leaves.as_mut_slice();
        ls[..nb].copy_from_slice(bodies);
        dispatch_order_into(bodies, sizes, &mut ls[nb..2 * nb]);
    }
    leaves.truncate(2 * nb);
    let head_nodes = body_nodes(bodies, sizes);
    let nodes = if heads.is_some() {
        // `pool::HEAD_COUNT` / `pool::HEAD_PATHS` are calibrated against `pool::BODY_NODES` (~60% of the arena), so
        // pre-filtering `bodies` to `Merged::head_leaves` must keep the full-arena fuel scale.
        head_nodes.max((arena.head.len() as u64 * 3 / 5).max(1))
    } else {
        head_nodes
    };
    let (capv, share) = if heads.is_some() {
        // Proc-macro crates (`serde_derive` `const _: () = { impl ... }`) can pack dense non-`NOT_HEADER` subtrees
        // into `head_leaves`, exceeding `std`'s `HEAD_COUNT` density; floor by `BODY_COUNT` density over the actual
        // `head_leaves` node count so `res_head_count` never starves its pool.
        (cap::HEAD_COUNT, body_share(pool::HEAD_COUNT, nodes).max(body_share(pool::BODY_COUNT, head_nodes)))
    } else {
        (cap::BODY_COUNT, body_share(pool::BODY_COUNT, nodes))
    };
    let k = Gpu::parts_for(capv, share);
    let value = pool_of(share.div_ceil(k as u64), pool_max).max(1);
    let b = CountBufs {
        leaves,
        counts: ctx.alloc_zeroed::<u32>(2 * nb + 2)?,
        cstat: ctx.upload_slice(&[0u32, value, value])?,
        value,
        nodes,
        cap: capv,
    };
    Ok((b, k, value))
}

/// Encodes part `j` of `k` of the counting pass (`res_body_count`, or `res_head_count` with the node flags `heads`) into
/// `batch`, and after the last part the scan of its counts. A part after the first arms the pass's pool again if it is
/// still alive (`res_arm`: a part after one that ran out stops at once).
pub(crate) fn encode_count(
    ctx: &MetalContext,
    batch: &CommandBatch,
    arena: &ArenaView,
    b: &CountBufs,
    heads: Option<&GpuBuffer<u32>>,
    j: u32,
    k: u32,
) -> Result<(), String> {
    let nb = b.leaves.len() / 2;
    if j > 0 {
        batch.bind_pipeline(ctx.pipeline("res_arm"));
        batch.set_buffer_offset(0, &b.cstat, 4);
        batch.set_buffer_offset(1, &b.cstat, 4);
        batch.set_bytes(2, &b.value);
        batch.dispatch_threads(1, 1);
    }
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
    batch.set_bytes(30, &[nb as u32, j, k, 0]);
    batch.dispatch_threads(nb.div_ceil(k as usize).max(1), 64);
    if j + 1 == k {
        let total = ctx.scratch::<u32>(batch, 1)?;
        scan::encode_scan_u32_total(ctx, batch, &b.counts, &b.counts, &total, 2 * nb + 2)?;
    }
    Ok(())
}

/// A counting pass committed by `Resolved::body_count_begin`.
#[must_use = "a committed counting pass must be used by `body_paths_begin` (or abandoned)"]
pub struct BodyCount {
    pub(crate) nb: usize,
    pub(crate) bufs: CountBufs,
    /// Each part's pool.
    pub(crate) value: u32,
    /// Each part's worst case and command buffer.
    pub(crate) parts: Vec<(Bound, PendingBatch)>,
}

impl BodyCount {
    /// Waits for what was committed, for a caller that drops it.
    pub fn abandon(self) {
        for (_, p) in self.parts {
            let _ = p.wait();
        }
    }
}

/// A paths pass committed by `paths_begin` (or the header pass, `body_heads_begin`).
pub(crate) struct PathsBegun {
    pub(crate) nb: usize,
    /// The room for records before the status words (the record count is the scanned `counts[nb]`).
    pub(crate) out_cap: usize,
    pub(crate) bufs: CountBufs,
    pub(crate) bout: GpuBuffer<[u32; 4]>,
    pub(crate) gpu_ms: Vec<f64>,
    /// The counting pass's fuel rows, then those of the command buffers.
    pub(crate) fuel: Vec<FuelRow>,
    /// The committed command buffers, each with the copy of the status words its pool lives in.
    pub(crate) sent: Vec<(Sent, GpuBuffer<u32>)>,
}

impl PathsBegun {
    /// Waits; the records of `bodies` as the kernels wrote them, or a fuel error if a pool was emptied or a body's
    /// loop ran out (`BodyRes::check`).
    pub(crate) fn wait(self, bodies: &[u32]) -> Result<BodyRes, String> {
        let PathsBegun { nb, out_cap, bufs, bout, mut gpu_ms, mut fuel, sent } = self;
        let mut err = None;
        for (mut s, stat) in sent {
            if let Err(e) = s.settle(stat.as_slice()) {
                err = err.or(Some(e));
                continue;
            }
            let (ms, left) = s.done.clone().unwrap_or_default();
            gpu_ms.push(ms);
            let mut used = 0;
            let mut left = left.into_iter();
            for &(at, p) in &s.pools {
                let l = match at {
                    At::Status(_) => left.next().unwrap_or(0),
                    At::Count => bufs.cstat.as_slice()[1],
                    At::ImpEmit => unreachable!("no import pool in a body pass"),
                };
                match bound::spent(s.bound.name, "status", p, l) {
                    Ok(u) => used += u,
                    Err(e) => err = err.or(Some(e)),
                }
            }
            fuel.push((s.bound.name, used, s.bound.pool, s.bound.ms()));
        }
        if let Some(e) = err {
            return Err(e);
        }
        let n_recs = bufs.counts.as_slice()[nb] as usize;
        let cstat0 = bufs.cstat.as_slice()[0];
        if n_recs > out_cap && cstat0 == 0 {
            return Err(format!(
                "body resolver, header pass: {n_recs} records, more than the bound of {out_cap} it was given"
            ));
        }
        let n_recs = n_recs.min(out_cap);
        let off: Vec<u32> = bufs.counts.as_slice()[..nb + 1].to_vec();
        // Drop counting Metal buffers before `unpack_recs` allocates the output record Vec (cuts transient peak RSS).
        drop(bufs);
        let (recs, status) = {
            let b = bout.as_slice();
            let recs = unpack_recs(&b[..n_recs]);
            let status: Vec<u32> = b[out_cap..out_cap + nb].iter().map(|r| r[0]).collect();
            (recs, status)
        };
        drop(bout);
        let out = BodyRes {
            bodies: bodies.to_vec(),
            recs,
            off,
            status,
            gpu_ms,
            fuel,
            ..Default::default()
        };
        out.check(cstat0)?;
        Ok(out)
    }

    /// Waits for what was committed, for a caller that drops the results.
    pub(crate) fn abandon(self) {
        for (s, _) in self.sent {
            s.abandon();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{dispatch_order, pack_recs, unpack_recs};

    #[test]
    fn unpack_and_pack_recs_match_serial_across_parallel_threshold() {
        for n in [0usize, 17, 65_535, 65_536, 70_123] {
            let src4: Vec<[u32; 4]> = (0..n as u32).map(|i| [i, i.wrapping_mul(3), i ^ 0x55aa, 99]).collect();
            let unpacked = unpack_recs(&src4);
            assert_eq!(unpacked.len(), n);
            for (i, r) in unpacked.iter().enumerate() {
                let k = i as u32;
                assert_eq!(*r, [k, k.wrapping_mul(3), k ^ 0x55aa]);
            }
            let repacked = pack_recs(&unpacked);
            assert_eq!(repacked.len(), n);
            for (i, r) in repacked.iter().enumerate() {
                let k = i as u32;
                assert_eq!(*r, [k, k.wrapping_mul(3), k ^ 0x55aa, 0]);
            }
        }
    }

    #[test]
    fn dispatch_order_interleaves_size_classes_deterministically() {
        let sizes = vec![10, 50, 20, 40, 30, 50];
        let part: Vec<u32> = (0..sizes.len() as u32).collect();
        let order = dispatch_order(&part, &sizes);
        assert_eq!(order.len(), sizes.len());
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, part);
        // Largest size class (50, tie broken by lower index 1 before 5) starts at lane 0.
        assert_eq!(order[0], 1);
        assert_eq!(order[1], 5);
    }
}
