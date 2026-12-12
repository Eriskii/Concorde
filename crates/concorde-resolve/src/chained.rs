//! The body resolver's passes committed without waiting, for `concorde-front`'s chain of command buffers (resolve, the
//! header pass, collect, then every body's paths; `concorde-front/src/chain.rs`): `body_heads_begin` is the header
//! pass as a chain of command buffers (one on the std graph) that reads the resolver's counts on the GPU,
//! `body_count_begin` and `body_paths_begin` split `resolve_bodies` into its counting pass, which reads the arena only
//! and can run beside the resolver, and its paths pass. Each returns a handle to `finish` (wait and check, as the
//! synchronous versions do, with the CPU twin for a pass that runs out of fuel) or `abandon`.

use crate::bodies::{BodyCount, BodyRes, PathsBegun, body_share, count_bufs, encode_count};
use crate::bound;
use crate::consts::{cap, pool, slot, st};
use crate::gpu::Gpu;
use crate::input::{ArenaView, Hygiene};
use crate::rounds::bind_tab;
use crate::submit::At;
use crate::tables::Resolved;
use concorde_gpu::{GpuBuffer, MetalContext};
use std::time::Instant;

impl Resolved {
    /// The header pass (`resolve_body_heads`) as a chain of command buffers (`crate::gpu::Gpu`; one on the std graph),
    /// for a caller that commits it right behind `resolve_headers_begin` without waiting (`concorde-front`): count,
    /// scan, paths (in parts if their share needs them) and merge, with room for `cap` records, the def count copied
    /// from the resolver's counts into the parameters on the GPU, and the merge sized by the scanned record count. The
    /// paths' pool is armed from the counting pass's (they do not run on counts that ran out). `cap` must bound the
    /// records: each is a `TY_PATH` or `TRAIT_BOUND` node inside one of the leaves with bit 0 of `flags` clear
    /// (`concorde-front`'s `Merged::head_cap` counts them). `HeadsBegun::finish` waits and checks; the records, status
    /// words and merge are `resolve_body_heads`'s.
    pub fn body_heads_begin(
        &self,
        ctx: &MetalContext,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        flags: &GpuBuffer<u32>,
        bodies: &[u32],
        cap: usize,
    ) -> Result<HeadsBegun, String> {
        let t0 = Instant::now();
        let nb = bodies.len();
        if nb == 0 {
            return Ok(HeadsBegun { paths: None, bodies: vec![], t0 });
        }
        let bout = ctx.alloc_buffer::<[u32; 4]>(cap + nb)?;
        let (tok_ctx, ctx_crate) = match hyg {
            Some(h) => (h.tok_ctx, h.ctx_crate),
            None => (&self.dummy, &self.dummy2),
        };
        let mut params = self.params;
        params.n_bodies = nb as u32;
        params.out_cap = cap as u32;
        params.has_hyg = hyg.is_some() as u32;
        params.n_ctx = hyg.map_or(0, |h| h.n_ctx);
        let (bufs, k, value) = count_bufs(ctx, arena, bodies, Some(flags), self.limits.pool_max)?;
        // The status words the lookups read (`st::DYN_EXT`) are the resolver's, which its command buffers are still
        // writing: copied on the GPU, after them (a host copy now could hold some of their writes and not others).
        // The pool words (from `st::POOL0`) are this pass's own.
        let stat = ctx.alloc_zeroed::<u32>(st::WORDS)?;
        let g = Gpu::over(ctx, self, stat.reinterpret::<u32>(), bufs.nodes)?;
        concorde_gpu::ops::encode_copy_u32(ctx, &g.batch(), &self.status, &stat, st::POOL0)?;
        for j in 0..k {
            g.need_own("res_head_count", bufs.cap, At::Count, value)?;
            encode_count(ctx, &g.batch(), arena, &bufs, Some(flags), j, k)?;
        }
        // The paths run only if the counting pass did not run out.
        g.arm_from(&bufs.cstat, 1);
        // `Params::n_defs`: the resolver's def count, known on the GPU only; one copy of the parameters per part.
        let share = body_share(pool::HEAD_PATHS, bufs.nodes);
        let parts = Gpu::parts_for(cap::HEAD_PATHS, share);
        let mut pbufs = Vec::with_capacity(parts as usize);
        for _ in 0..parts {
            pbufs.push(ctx.upload_slice(std::slice::from_ref(&params))?);
        }
        g.threads_parts("res_head_paths", nb, 32, cap::HEAD_PATHS, share, |b, part, _| {
            let pb = &pbufs[part as usize];
            {
                let mut p = pb.reinterpret::<crate::tables::Params>();
                let p = &mut p.as_mut_slice()[0];
                (p.pool, p.part, p.parts) = (g.pool_word() as u32, part, parts);
            }
            b.bind_pipeline(ctx.pipeline("ops_copy_u32"));
            b.set_buffer_offset(0, &self.counts, slot::DEFS * 4);
            b.set_buffer_offset(1, pb, std::mem::offset_of!(crate::tables::Params, n_defs));
            b.set_bytes(2, &1u32);
            b.dispatch_threads(1, 1);
            b.bind_pipeline(ctx.pipeline("res_head_paths"));
            bind_tab(b, self);
            b.set_buffer(16, &stat);
            b.set_buffer(17, arena.head);
            b.set_buffer(18, arena.parent);
            b.set_buffer(19, arena.size);
            b.set_buffer(20, arena.tok_lo);
            b.set_buffer(21, arena.payload);
            b.set_buffer(22, &self.d0);
            b.set_buffer(23, &self.crates);
            b.set_buffer(24, &bufs.leaves);
            b.set_buffer(25, &bufs.counts);
            b.set_buffer(26, &bout);
            b.set_buffer(27, tok_ctx);
            b.set_buffer(28, pb);
            b.set_buffer(29, flags);
            b.set_buffer(30, ctx_crate);
        })?;
        // The merge, over the scanned record count at `counts[nb]`: about 2.2 steps a record on the std graph.
        let share = (pool::MARGIN * pool::MERGE).saturating_mul(cap as u64).div_ceil(pool::BODY_RECS).max(pool::MIN);
        g.threads_parts("res_body_merge", cap.max(1), 64, cap::MERGE, share, |b, _, _| {
            self.bind_merge(ctx, b, arena, &bout, (&stat, g.pool_word()));
            b.set_buffer_offset(6, &bufs.counts, nb * 4);
        })?;
        let sent = g.finish()?.into_iter().map(|s| (s, stat.reinterpret::<u32>())).collect();
        let paths = PathsBegun { nb, out_cap: cap, bufs, bout, gpu_ms: vec![], fuel: vec![], sent };
        Ok(HeadsBegun { paths: Some(paths), bodies: bodies.to_vec(), t0 })
    }

    /// Every body's paths (`resolve_bodies` without the merge), for a caller that waits later (`BodiesBegun::finish`):
    /// waits for the counting pass `body_count_begin` committed (earlier, so it ran beside other work) and commits the
    /// paths pass. The resolver's tables must be final (`ResolveBegun::finish`).
    ///
    /// With `after` (a buffer that work committed before writes last, such as collect's status words,
    /// `LowerBegun::status`), the pass starts after that work. Metal runs two command buffers of a queue at once when
    /// neither may write a buffer the other binds (`concorde-gpu/examples/queues.rs`), and beside collect this pass
    /// slowed collect down to about its own length (both 19 ms instead of 8.5 and 15 after each other), while the
    /// stages after the front wait for collect first.
    pub fn body_paths_begin(
        &self,
        ctx: &MetalContext,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        count: BodyCount,
        after: Option<&GpuBuffer<u32>>,
    ) -> Result<BodiesBegun, String> {
        let t0 = Instant::now();
        let paths = self.paths_begin(ctx, arena, hyg, count, None, after);
        Ok(BodiesBegun { paths, t0 })
    }

    /// The counting pass of every body's paths, committed (for `body_paths_begin`); `None` if `bodies` is empty.
    pub fn body_count_begin(
        ctx: &MetalContext,
        arena: &ArenaView,
        bodies: &[u32],
    ) -> Result<Option<BodyCount>, String> {
        if bodies.is_empty() {
            return Ok(None);
        }
        Resolved::count_begin(ctx, arena, bodies, None, u64::MAX).map(Some)
    }
}

/// A header pass committed by `Resolved::body_heads_begin`.
#[must_use = "a begun header pass must be finished (or abandoned) before its results are read"]
pub struct HeadsBegun {
    /// The pass (`None` without bodies): records at `[0, total)`, status words at `[cap, cap + nb)` of its output.
    paths: Option<PathsBegun>,
    bodies: Vec<u32>,
    t0: Instant,
}

impl HeadsBegun {
    /// Waits for the command buffers; the records as `resolve_body_heads` returns them, or its errors. If the kernels
    /// ran out of fuel, the CPU twin's records (`BodyRes::redone`), which nothing merged yet: the caller merges them
    /// (`Resolved::merge_body_paths`) after what read the header path table behind the pass (collect) is abandoned.
    pub fn finish(
        self,
        r: &Resolved,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        flags: &GpuBuffer<u32>,
    ) -> Result<BodyRes, String> {
        let Some(p) = self.paths else { return Ok(BodyRes { off: vec![0], ..Default::default() }) };
        let gpu = p.wait(&self.bodies);
        let mut out = r.or_twin(gpu, arena, hyg, &self.bodies, Some(flags))?;
        out.wall_ms = self.t0.elapsed().as_secs_f64() * 1e3;
        if bound::stats_on() {
            bound::print(&out.fuel);
        }
        Ok(out)
    }

    /// Waits for what was committed, for a caller that fails or drops the results.
    pub fn abandon(self) {
        if let Some(p) = self.paths {
            p.abandon();
        }
    }
}

/// Every body's paths committed by `Resolved::body_paths_begin`.
#[must_use = "begun body paths must be finished (or abandoned) before their records are read"]
pub struct BodiesBegun {
    paths: Result<PathsBegun, String>,
    t0: Instant,
}

impl BodiesBegun {
    /// Waits; the records as `resolve_bodies` (without the merge) returns them for `bodies`, the leaves given to
    /// `body_count_begin`, resolved by the CPU twin if the kernels ran out of fuel (on `r`'s tables, `arena`, `hyg`), or
    /// the errors.
    pub fn finish(
        self,
        r: &Resolved,
        arena: &ArenaView,
        hyg: Option<Hygiene>,
        bodies: &[u32],
    ) -> Result<BodyRes, String> {
        let gpu = self.paths.and_then(|p| {
            assert_eq!(bodies.len(), p.nb, "body_paths_begin: other bodies");
            p.wait(bodies)
        });
        let mut out = r.or_twin(gpu, arena, hyg, bodies, None)?;
        out.wall_ms = self.t0.elapsed().as_secs_f64() * 1e3;
        if bound::stats_on() {
            bound::print(&out.fuel);
            eprintln!("resolver: body paths, GPU ms of each command buffer {:.2?}", out.gpu_ms);
        }
        Ok(out)
    }

    /// Waits for what was committed, for a caller that drops the results.
    pub fn abandon(self) {
        if let Ok(p) = self.paths {
            p.abandon();
        }
    }
}

/// The status words a pass's pools live in start as the resolver's (its lookup tables read `st::DYN_EXT`).
const _: () = assert!(st::ONE < st::POOL0);
