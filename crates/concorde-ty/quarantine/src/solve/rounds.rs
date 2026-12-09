//! The solver rounds: goal table insertion and one round of steps (see `shaders/solve_table.metal`).

use super::{Solver, consts};
use crate::gpu::{Launch, TG};
use concorde_gpu::{CommandBatch, GpuBuffer, Len, MetalContext, compact, scan};

/// Rounds per command buffer.
pub const ROUNDS: usize = 16;
// Each batch is bounded by the goal capacity (active goals x per-goal budgets) and by ROUNDS; run_to_fixpoint adds a cap.

/// Step kernels, in the order they run within a round. Each handles its own operations and ignores the others.
const STEPS: &[&str] = &["sv_step_fold", "sv_step_trait", "sv_step_proj", "sv_step_cand", "sv_step_eval"];

impl Solver<'_> {
    /// Binds tables (0..13), goals (14..18) and the round arrays (19..27) of a step kernel.
    pub(crate) fn bind_step(&self, b: &CommandBatch, w: &RoundBufs<'_>) {
        let (l, t, ix) = (self.l, &self.t, &self.l.index);
        b.set_buffer(0, &l.interner.ents);
        b.set_buffer(1, &l.interner.pool);
        b.set_buffer(2, &ix.irec0);
        b.set_buffer(3, &ix.irec1);
        b.set_buffer(4, &t.tent);
        b.set_buffer(5, &t.tseg);
        b.set_buffer(6, &ix.spec_parent);
        b.set_buffer(7, &t.d0);
        b.set_buffer(8, &t.dx);
        b.set_buffer(9, &t.dy);
        b.set_buffer(10, &t.aent);
        b.set_buffer(11, &l.prow0);
        b.set_buffer(12, &t.psort);
        b.set_bytes(13, &self.sp);
        b.set_buffer(14, &self.gk);
        b.set_buffer(15, &self.gst);
        b.set_buffer(16, &self.gres);
        b.set_buffer(17, &self.gaux);
        b.set_buffer(18, &self.gtab);
        b.set_buffer(19, &self.gst2);
        b.set_buffer(20, &self.act);
        b.set_buffer(21, &w.rq);
        b.set_buffer(22, &w.nreq);
        b.set_buffer(23, &w.lreq);
        b.set_buffer(24, &w.lsc);
        b.set_buffer(25, &w.treq);
        b.set_buffer(26, &w.mode);
        b.set_buffer(27, &self.ctl);
        b.set_buffer(29, &self.env_idx);
        b.set_buffer(30, &self.env_cl);
    }

    /// The insertion pipeline shared by submissions and child requests: probe / claim, flag owners, scan, assign
    /// goal ids, advance the count. `rslot[i]` receives the table slot of request `i`.
    pub(crate) fn encode_insert(
        &self,
        ctx: &MetalContext,
        b: &CommandBatch,
        dreq: &GpuBuffer<[u32; 4]>,
        n: Len<'_>,
        rslot: &GpuBuffer<u32>,
    ) -> Result<(), String> {
        let cap = n.capacity();
        let launch = Launch::plan(ctx, b, n)?;
        let flags = ctx.scratch::<u32>(b, cap)?;
        let offs = ctx.scratch::<u32>(b, cap)?;
        let total = ctx.scratch::<u32>(b, 1)?;
        launch.run(ctx, b, "sv_ginsert", 7, |bb| {
            bb.set_buffer(0, dreq);
            bb.set_buffer(1, rslot);
            bb.set_buffer(2, &self.gk);
            bb.set_buffer(3, &self.gtab);
            bb.set_buffer(4, &self.gmin);
            bb.set_buffer(5, &self.ctl);
            bb.set_bytes(6, &self.sp);
        });
        launch.run(ctx, b, "sv_gflag", 4, |bb| {
            bb.set_buffer(0, rslot);
            bb.set_buffer(1, &self.gtab);
            bb.set_buffer(2, &self.gmin);
            bb.set_buffer(3, &flags);
        });
        scan::encode_scan_u32_total(ctx, b, &flags, &offs, &total, n)?;
        launch.run(ctx, b, "sv_gassign", 11, |bb| {
            bb.set_buffer(0, dreq);
            bb.set_buffer(1, rslot);
            bb.set_buffer(2, &flags);
            bb.set_buffer(3, &offs);
            bb.set_buffer(4, &self.gtab);
            bb.set_buffer(5, &self.gk);
            bb.set_buffer(6, &self.gst);
            bb.set_buffer(7, &self.gres);
            bb.set_buffer(8, &self.gaux);
            bb.set_buffer(9, &self.ctl);
            bb.set_bytes(10, &self.sp);
        });
        b.bind_pipeline(ctx.pipeline("sv_gcommit"));
        b.set_buffer(0, &self.ctl);
        b.set_buffer(1, &total);
        b.set_bytes(2, &self.sp);
        b.dispatch_threads(1, 1);
        Ok(())
    }

    /// Encodes `rounds` rounds, then one more active-list pass so `nact` says how many goals are left.
    pub fn encode_rounds(&self, ctx: &MetalContext, b: &CommandBatch, rounds: usize) -> Result<(), String> {
        let cap = self.caps.goals;
        let w = RoundBufs::new(ctx, b, cap)?;
        for _ in 0..rounds {
            b.bind_pipeline(ctx.pipeline("sv_ctl_zero"));
            b.set_buffer(0, &self.ctl);
            b.dispatch_threads(1, 1);
            self.encode_active(ctx, b)?;
            let na = Len::device(&self.nact, cap);
            let al = Launch::plan(ctx, b, na)?;
            al.run(ctx, b, "sv_round_init", 8, |bb| {
                bb.set_buffer(0, &self.act);
                bb.set_buffer(1, &self.gst);
                bb.set_buffer(2, &self.gst2);
                bb.set_buffer(3, &w.nreq);
                bb.set_buffer(4, &w.lreq);
                bb.set_buffer(5, &w.treq);
                bb.set_buffer(6, &w.mode);
                bb.set_buffer(7, &self.ctl);
            });
            for k in STEPS {
                al.run(ctx, b, k, 28, |bb| self.bind_step(bb, &w));
            }
            // Child goals.
            let roff = ctx.scratch::<u32>(b, cap)?;
            let treqs = ctx.scratch::<u32>(b, 1)?;
            scan::encode_scan_u32_total(ctx, b, &w.nreq, &roff, &treqs, na)?;
            b.bind_pipeline(ctx.pipeline("sv_count_reqs"));
            b.set_buffer(0, &self.ctl);
            b.set_buffer(1, &treqs);
            b.dispatch_threads(1, 1);
            al.run(ctx, b, "sv_gather", 4, |bb| {
                bb.set_buffer(0, &w.nreq);
                bb.set_buffer(1, &roff);
                bb.set_buffer(2, &w.rq);
                bb.set_buffer(3, &w.dreq);
            });
            let rslot = ctx.scratch::<u32>(b, cap * consts::R)?;
            self.encode_insert(ctx, b, &w.dreq, Len::device(&treqs, cap * consts::R), &rslot)?;
            // Interned lists and types.
            self.l.interner.encode_lists(ctx, b, &w.lsc, &w.lreq, &w.lres, na)?;
            al.run(ctx, b, "sv_mid", 3, |bb| {
                bb.set_buffer(0, &w.mode);
                bb.set_buffer(1, &w.lres);
                bb.set_buffer(2, &w.treq);
            });
            self.l.interner.encode_types(ctx, b, &w.treq, &w.tres, na)?;
            al.run(ctx, b, "sv_fin", 5, |bb| {
                bb.set_buffer(0, &self.act);
                bb.set_buffer(1, &w.mode);
                bb.set_buffer(2, &w.lres);
                bb.set_buffer(3, &w.tres);
                bb.set_buffer(4, &self.gres);
            });
            al.run(ctx, b, "sv_commit", 4, |bb| {
                bb.set_buffer(0, &self.act);
                bb.set_buffer(1, &self.gst);
                bb.set_buffer(2, &self.gst2);
                bb.set_buffer(3, &self.ctl);
            });
        }
        self.encode_active(ctx, b)
    }

    /// `act` = goals that are not done, in id order; `nact` = how many.
    fn encode_active(&self, ctx: &MetalContext, b: &CommandBatch) -> Result<(), String> {
        let cap = self.caps.goals;
        let ng = Len::device(&self.ctl, cap);
        let gl = Launch::plan(ctx, b, ng)?;
        let flags = ctx.scratch::<u32>(b, cap)?;
        gl.run(ctx, b, "sv_active_flag", 2, |bb| {
            bb.set_buffer(0, &self.gst);
            bb.set_buffer(1, &flags);
        });
        compact::encode_select_indices(ctx, b, &flags, &self.act, &self.nact, ng)
    }

    /// Marks every goal still running as a cycle error.
    pub(crate) fn encode_cycles(&self, ctx: &MetalContext, b: &CommandBatch) -> Result<(), String> {
        let ng = Len::device(&self.ctl, self.caps.goals);
        let gl = Launch::plan(ctx, b, ng)?;
        gl.run(ctx, b, "sv_cycle", 2, |bb| {
            bb.set_buffer(0, &self.gst);
            bb.set_buffer(1, &self.gres);
        });
        Ok(())
    }
}

/// The per-round arrays (scratch; every round starts by initialising what it reads).
pub(crate) struct RoundBufs<'b> {
    pub rq: concorde_gpu::Scratch<'b, [u32; 4]>,
    pub nreq: concorde_gpu::Scratch<'b, u32>,
    pub lreq: concorde_gpu::Scratch<'b, [u32; 2]>,
    pub lsc: concorde_gpu::Scratch<'b, u32>,
    pub treq: concorde_gpu::Scratch<'b, [u32; 4]>,
    pub mode: concorde_gpu::Scratch<'b, u32>,
    pub dreq: concorde_gpu::Scratch<'b, [u32; 4]>,
    pub lres: concorde_gpu::Scratch<'b, u32>,
    pub tres: concorde_gpu::Scratch<'b, u32>,
}

impl<'b> RoundBufs<'b> {
    fn new(ctx: &MetalContext, b: &'b CommandBatch, cap: usize) -> Result<Self, String> {
        let _ = TG;
        Ok(RoundBufs {
            rq: ctx.scratch(b, cap * consts::R)?,
            nreq: ctx.scratch(b, cap)?,
            lreq: ctx.scratch(b, cap)?,
            lsc: ctx.scratch(b, cap * 48)?,
            treq: ctx.scratch(b, cap)?,
            mode: ctx.scratch(b, cap)?,
            dreq: ctx.scratch(b, cap * consts::R)?,
            lres: ctx.scratch(b, cap)?,
            tres: ctx.scratch(b, cap)?,
        })
    }
}
