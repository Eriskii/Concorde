//! The predicate stage: one row per clause of every item (`predicates_of`, supertraits, item bounds), built after the
//! lowering rounds in a command buffer of its own. See `shaders/preds.metal` for the row format.

use crate::consts::NONE;
use crate::gpu::{Launch, TG};
use crate::input::TyInput;
use crate::tables::Lowered;
use concorde_gpu::{CommandBatch, Len, MetalContext, compact, ops, scan};

/// Mirrors `struct PrepParams` in `shaders/common.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PrepParams {
    has_dead: u32,
    n_nodes: u32,
    pad: [u32; 2],
}

fn thr(ctx: &MetalContext, b: &CommandBatch, kernel: &str, n: usize, bind: impl FnOnce(&CommandBatch)) {
    b.bind_pipeline(ctx.pipeline(kernel));
    bind(b);
    b.dispatch_threads(n, TG);
}

pub(crate) fn encode_pred_flags(
    ctx: &MetalContext,
    b: &CommandBatch,
    input: &TyInput,
    l: &Lowered,
) -> Result<(), String> {
    let (a, n, ns) = (input.arena, l.n_nodes, l.lim.ns);
    let dummy = ctx.alloc_zeroed::<u32>(4)?;
    let dead = input.dead.unwrap_or(&dummy);
    let pp = PrepParams { has_dead: input.dead.is_some() as u32, n_nodes: n as u32, pad: [0; 2] };
    ops::encode_fill_u32(ctx, b, &l.lang, 3usize, NONE)?;
    let tk = input.tokens;
    thr(ctx, b, "ty_lang_find", n, |bb| {
        bb.set_buffer(0, &l.lang_tok);
        bb.set_buffer(1, tk.lo);
        bb.set_buffer(2, tk.hi);
        bb.set_buffer(3, tk.src);
        bb.set_buffer(4, &l.dof);
        bb.set_buffer(5, &l.lang);
        bb.set_bytes(6, &(n as u32));
    });
    let sflag = ctx.scratch::<u32>(b, n)?;
    thr(ctx, b, "ty_pred_flag", n, |bb| {
        bb.set_buffer(0, a.head);
        bb.set_buffer(1, a.parent);
        bb.set_buffer(2, a.size);
        bb.set_buffer(3, dead);
        bb.set_buffer(4, &sflag);
        bb.set_bytes(5, &pp);
        l.interner.bind_fuel(bb, "ty_pred_flag");
    });
    compact::encode_select_indices(ctx, b, &sflag, &l.slist, &l.cs, n)?;
    thr(ctx, b, "ty_clamp1", 1, |bb| {
        bb.set_buffer(0, &l.cs);
        bb.set_buffer(1, &l.status);
        bb.set_bytes(2, &(ns as u32));
        bb.set_bytes(3, &64u32);
    });
    Ok(())
}

/// The predicates of the flagged sources (`fuel::PREDS`, after `encode_pred_flags`).
pub(crate) fn encode_preds(ctx: &MetalContext, b: &CommandBatch, input: &TyInput, l: &Lowered) -> Result<(), String> {
    let (r, a, lim) = (input.res, input.arena, l.lim);
    let (ns, nr) = (lim.ns, lim.nr);
    let srcs = Len::device(&l.cs, ns);
    let sl = Launch::plan(ctx, b, srcs)?;
    let pcount = ctx.scratch::<u32>(b, ns)?;
    let poff = ctx.scratch::<u32>(b, ns)?;
    let sb = r.params.sym_bits;
    let bind_common = |bb: &CommandBatch| {
        bb.set_buffer(0, a.head);
        bb.set_buffer(1, a.parent);
        bb.set_buffer(2, a.size);
        bb.set_buffer(3, a.payload);
        bb.set_buffer(4, &l.wpos);
        bb.set_buffer(5, &l.ppos);
        bb.set_buffer(6, &r.pres);
        bb.set_buffer(7, &r.pflags);
        bb.set_buffer(8, &r.ekey);
        bb.set_buffer(9, &r.eval);
        bb.set_buffer(10, &r.seg);
        bb.set_buffer(11, &r.d1);
        bb.set_buffer(12, &r.d0);
        bb.set_bytes(13, &[sb, nr as u32]);
        bb.set_buffer(14, &l.out);
        bb.set_buffer(15, &l.interner.pool);
        bb.set_buffer(16, &l.interner.ents);
        bb.set_buffer(17, &l.wk);
        bb.set_buffer(18, &l.lang);
        bb.set_buffer(19, &l.pout);
        bb.set_buffer(20, &l.gident);
        bb.set_buffer(21, &l.dof);
        bb.set_buffer(22, &l.slist);
    };
    sl.run(ctx, b, "ty_pred_count", 24, |bb| {
        bind_common(bb);
        l.interner.bind_fuel(bb, "ty_pred_count");
        bb.set_buffer(23, &pcount);
        bb.set_buffer(25, &l.status);
    });
    scan::encode_scan_u32_total(ctx, b, &pcount, &poff, &l.crows, srcs)?;
    thr(ctx, b, "ty_clamp1", 1, |bb| {
        bb.set_buffer(0, &l.crows);
        bb.set_buffer(1, &l.status);
        bb.set_bytes(2, &(nr as u32));
        bb.set_bytes(3, &128u32);
    });
    let rows = Len::device(&l.crows, nr);
    let lsc = ctx.scratch::<u32>(b, nr * crate::LK)?;
    let lreq = ctx.scratch::<[u32; 2]>(b, nr)?;
    let treq = ctx.scratch::<[u32; 4]>(b, nr)?;
    sl.run(ctx, b, "ty_pred_emit", 29, |bb| {
        bind_common(bb);
        l.interner.bind_fuel(bb, "ty_pred_emit");
        bb.set_buffer(23, &poff);
        bb.set_buffer(24, &l.prow0);
        bb.set_buffer(25, &l.prow1);
        bb.set_buffer(26, &lreq);
        bb.set_buffer(27, &lsc);
        bb.set_buffer(28, &treq);
    });
    let rl = Launch::plan(ctx, b, rows)?;
    let (lres, tres) = (ctx.scratch::<u32>(b, nr)?, ctx.scratch::<u32>(b, nr)?);
    l.interner.encode_lists(ctx, b, &lsc, &lreq, &lres, rows)?;
    rl.run(ctx, b, "ty_pred_patch", 3, |bb| {
        bb.set_buffer(0, &l.prow0);
        bb.set_buffer(1, &lres);
        bb.set_buffer(2, &treq);
    });
    l.interner.encode_types(ctx, b, &treq, &tres, rows)?;
    rl.run(ctx, b, "ty_pred_fin", 4, |bb| {
        bb.set_buffer(0, &l.prow0);
        bb.set_buffer(1, &tres);
        bb.set_buffer(2, &lres);
        bb.set_buffer(3, &lreq);
    });
    Ok(())
}
