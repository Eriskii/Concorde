//! The predicate stage: one row per clause of every item (`predicates_of`, supertraits, item bounds), built after the
//! lowering rounds in a command buffer of its own. See `shaders/preds.metal` for the row format.

use crate::consts::NONE;
use crate::gpu::{Launch, thr};
use crate::input::TyInput;
use crate::tables::Lowered;
use concorde_gpu::{CommandBatch, Len, MetalContext, ops};
use concorde_resolve::consts::slot;

/// The predicates of the flagged sources (`fuel::PREDS`; `l.slist`/`l.cs` are populated during `prep_classify`).
pub(crate) fn encode_preds(ctx: &MetalContext, b: &CommandBatch, input: &TyInput, l: &Lowered) -> Result<(), String> {
    let (r, a, lim) = (input.res, input.arena, l.lim);
    let (ns, nr) = (lim.ns, lim.nr);
    ops::encode_fill_u32(ctx, b, &l.lang, 3usize, NONE)?;
    let defs = Len::device_at(&r.counts_aligned, slot::DEFS * slot::STRIDE, r.limits.defs);
    let dl = Launch::plan(ctx, b, defs)?;
    let tk = input.tokens;
    dl.run(ctx, b, "ty_lang_find", 7, |bb| {
        bb.set_buffer(0, &r.d0);
        bb.set_buffer(1, &l.lang_tok);
        bb.set_buffer(2, tk.lo);
        bb.set_buffer(3, tk.hi);
        bb.set_buffer(4, tk.src);
        bb.set_buffer(5, &l.dof);
        bb.set_buffer(6, &l.lang);
        bb.set_bytes(8, &(l.n_nodes as u32));
    });
    drop(dl);
    let srcs = Len::device(&l.cs, ns);
    let sl = Launch::plan(ctx, b, srcs)?;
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
    let dummies = (0..3)
        .map(|_| ctx.scratch::<u32>(b, 4))
        .collect::<Result<Vec<_>, _>>()?;
    sl.run(ctx, b, "ty_pred_count", 24, |bb| {
        bind_common(bb);
        l.interner.bind_fuel(bb, "ty_pred_count");
        bb.set_buffer(23, &poff);
        bb.set_buffer(25, &l.status);
        // The count pass shares the row helpers; its row buffers are never written (`emit == 0`).
        // Bindings 20/21 are gident/dof (used as unused row placeholders), 26..28 are scratch.
        bb.set_buffer(26, &dummies[0]);
        bb.set_buffer(27, &dummies[1]);
        bb.set_buffer(28, &dummies[2]);
    });
    sl.scan_u32_total(ctx, b, &poff, &poff, &l.crows)?;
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
    drop((poff, sl));
    let rl = Launch::plan(ctx, b, rows)?;
    let lres = ctx.scratch::<u32>(b, nr)?;
    l.interner.encode_lists_with(ctx, b, &lsc, &lreq, &lres, &rl)?;
    drop(lsc);
    rl.run(ctx, b, "ty_pred_patch", 3, |bb| {
        bb.set_buffer(0, &l.prow0);
        bb.set_buffer(1, &lres);
        bb.set_buffer(2, &treq);
    });
    let tres = ctx.scratch::<u32>(b, nr)?;
    l.interner.encode_types_with(ctx, b, &treq, &tres, &rl)?;
    drop(treq);
    rl.run(ctx, b, "ty_pred_fin", 4, |bb| {
        bb.set_buffer(0, &l.prow0);
        bb.set_buffer(1, &tres);
        bb.set_buffer(2, &lres);
        bb.set_buffer(3, &lreq);
    });
    Ok(())
}
