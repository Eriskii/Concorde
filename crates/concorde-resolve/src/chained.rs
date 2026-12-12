//! The body resolver's passes committed without waiting, for `concorde-front`'s chain of command buffers (resolve, the
//! header pass, collect, then every body's paths; `concorde-front/src/chain.rs`): `body_heads_begin` is the header
//! pass in one command buffer that reads the resolver's counts on the GPU, `body_count_begin` and `body_paths_begin`
//! split `resolve_bodies` into its counting pass, which reads the arena only and can run beside the resolver, and its
//! paths pass. Each returns a handle to `finish` (wait and check, as the synchronous versions do) or `abandon`.

use crate::bodies::{BodyCount, BodyRes, PathsBegun, chunk, dispatch_order};
use crate::consts::{bst, slot};
use crate::input::{ArenaView, Hygiene};
use crate::rounds::bind_tab;
use crate::tables::Resolved;
use concorde_gpu::{GpuBuffer, MetalContext, scan};
use std::time::Instant;

impl Resolved {
    /// The header pass (`resolve_body_heads`) in one command buffer, for a caller that commits it right behind
    /// `resolve_headers_begin` without waiting (`concorde-front`): count, scan, paths and merge, with room for `cap`
    /// records, the def count copied from the resolver's counts into the parameters on the GPU, and the merge sized by
    /// the scanned record count. `cap` must bound the records: each is a `TY_PATH` or `TRAIT_BOUND` node inside one of
    /// the leaves with bit 0 of `flags` clear (`concorde-front`'s `Merged::head_cap` counts them). `HeadsBegun::finish`
    /// waits and checks; the records, status words and merge are `resolve_body_heads`'s.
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
        let mut list = Vec::with_capacity(2 * nb);
        list.extend_from_slice(bodies);
        list.extend(dispatch_order(bodies, arena.size.as_slice()));
        let mut hb = HeadsBegun {
            pending: None,
            bodies: bodies.to_vec(),
            counts: ctx.alloc_zeroed::<u32>(2 * nb + 2)?,
            bout: ctx.alloc_buffer::<[u32; 4]>((cap + nb).max(1))?,
            cstat: ctx.alloc_zeroed::<u32>(1)?,
            cap,
            t0,
        };
        if nb == 0 {
            return Ok(hb);
        }
        let leaves = ctx.upload_slice(&list)?;
        let total = ctx.alloc_zeroed::<u32>(1)?;
        let (tok_ctx, ctx_crate) = match hyg {
            Some(h) => (h.tok_ctx, h.ctx_crate),
            None => (&self.dummy, &self.dummy2),
        };
        let mut params = self.params;
        params.n_bodies = nb as u32;
        params.out_cap = cap as u32;
        params.has_hyg = hyg.is_some() as u32;
        params.n_ctx = hyg.map_or(0, |h| h.n_ctx);
        let pbuf = ctx.upload_slice(std::slice::from_ref(&params))?;
        let n = nb as u32;
        let batch = ctx.begin_batch()?;
        batch.bind_pipeline(ctx.pipeline("res_head_count"));
        batch.set_buffer(0, arena.head);
        batch.set_buffer(1, arena.parent);
        batch.set_buffer(2, arena.size);
        batch.set_buffer(3, &leaves);
        batch.set_buffer(4, &hb.counts);
        batch.set_buffer(5, &hb.cstat);
        batch.set_buffer(6, flags);
        batch.set_bytes(30, &n);
        batch.dispatch_threads(nb, 64);
        scan::encode_scan_u32_total(ctx, &batch, &hb.counts, &hb.counts, &total, 2 * nb + 2)?;
        // `Params::n_defs`: the resolver's def count, known on the GPU only.
        batch.bind_pipeline(ctx.pipeline("ops_copy_u32"));
        batch.set_buffer_offset(0, &self.counts, slot::DEFS * 4);
        batch.set_buffer_offset(1, &pbuf, std::mem::offset_of!(crate::tables::Params, n_defs));
        batch.set_bytes(2, &1u32);
        batch.dispatch_threads(1, 1);
        batch.bind_pipeline(ctx.pipeline("res_head_paths"));
        bind_tab(&batch, self);
        batch.set_buffer(17, arena.head);
        batch.set_buffer(18, arena.parent);
        batch.set_buffer(19, arena.size);
        batch.set_buffer(20, arena.tok_lo);
        batch.set_buffer(21, arena.payload);
        batch.set_buffer(22, &self.d0);
        batch.set_buffer(23, &self.crates);
        batch.set_buffer(24, &leaves);
        batch.set_buffer(25, &hb.counts);
        batch.set_buffer(26, &hb.bout);
        batch.set_buffer(27, tok_ctx);
        batch.set_buffer(28, &pbuf);
        batch.set_buffer(29, flags);
        batch.set_buffer(30, ctx_crate);
        batch.dispatch_threads(nb, 32);
        // The record count is the scanned total at `counts[nb]`.
        self.bind_merge(ctx, &batch, arena, &hb.bout);
        batch.set_buffer_offset(6, &hb.counts, nb * 4);
        batch.dispatch_threads(cap, 64);
        hb.pending = Some(batch.commit());
        Ok(hb)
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
        let paths = self.paths_begin(ctx, arena, hyg, count, false, None, after)?;
        Ok(BodiesBegun { paths, t0 })
    }

    /// The counting pass of every body's paths, committed (for `body_paths_begin`); `None` if `bodies` is empty or
    /// more than one command buffer's worth (`CONCORDE_BODY_CHUNK`).
    pub fn body_count_begin(
        ctx: &MetalContext,
        arena: &ArenaView,
        bodies: &[u32],
    ) -> Result<Option<BodyCount>, String> {
        if bodies.is_empty() || bodies.len() > chunk() {
            return Ok(None);
        }
        Resolved::count_begin(ctx, arena, bodies, None).map(Some)
    }
}

/// A header pass committed by `Resolved::body_heads_begin`.
#[must_use = "a begun header pass must be finished (or abandoned) before its results are read"]
pub struct HeadsBegun {
    pending: Option<concorde_gpu::PendingBatch>,
    bodies: Vec<u32>,
    /// Records per body, scanned (`counts[nb]` is the total).
    counts: GpuBuffer<u32>,
    /// Records at `[0, total)`, status words at `[cap, cap + nb)`.
    bout: GpuBuffer<[u32; 4]>,
    cstat: GpuBuffer<u32>,
    cap: usize,
    t0: Instant,
}

impl HeadsBegun {
    /// Waits for the command buffer; the records as `resolve_body_heads` returns them, or its errors.
    pub fn finish(self) -> Result<BodyRes, String> {
        let nb = self.bodies.len();
        let mut out = BodyRes { bodies: self.bodies, off: vec![0], ..Default::default() };
        let Some(p) = self.pending else { return Ok(out) };
        out.gpu_ms.push(p.wait()?);
        let c = self.counts.as_slice();
        let n_recs = c[nb] as usize;
        if n_recs > self.cap {
            return Err(format!(
                "body resolver, header pass: {n_recs} records, more than the bound of {} it was given",
                self.cap
            ));
        }
        let b = self.bout.as_slice();
        out.recs = b[..n_recs].iter().map(|r| [r[0], r[1], r[2]]).collect();
        out.status = b[self.cap..self.cap + nb].iter().map(|r| r[0]).collect();
        out.off = c[..nb + 1].to_vec();
        out.wall_ms = self.t0.elapsed().as_secs_f64() * 1e3;
        let cf = self.cstat.as_slice()[0];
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

    /// Waits for what was committed, for a caller that fails or drops the results.
    pub fn abandon(self) {
        if let Some(p) = self.pending {
            let _ = p.wait();
        }
    }
}

/// Every body's paths committed by `Resolved::body_paths_begin`.
#[must_use = "begun body paths must be finished (or abandoned) before their records are read"]
pub struct BodiesBegun {
    paths: PathsBegun,
    t0: Instant,
}

impl BodiesBegun {
    /// Waits; the records as `resolve_bodies` (without the merge) returns them for `bodies`, the leaves given to
    /// `body_count_begin`, or its errors.
    pub fn finish(self, bodies: &[u32]) -> Result<BodyRes, String> {
        assert_eq!(bodies.len(), self.paths.nb, "body_paths_begin: other bodies");
        let ((recs, off, status, cf), gpu_ms) = self.paths.wait()?;
        let out = BodyRes {
            bodies: bodies.to_vec(),
            recs,
            off,
            status,
            gpu_ms,
            wall_ms: self.t0.elapsed().as_secs_f64() * 1e3,
        };
        out.check(cf)?;
        Ok(out)
    }

    /// Waits for what was committed, for a caller that drops the results.
    pub fn abandon(self) {
        let _ = self.paths.pending.wait();
    }
}
