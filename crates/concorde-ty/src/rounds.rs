//! The lowering rounds: `ty_step_a`, the list and type interning rounds, `ty_step_b`, `ty_finish` (see
//! `shaders/lower.metal`), repeated, and a final count of the W nodes still without a result. `pipeline.rs` encodes
//! them `fuel::ROUNDS_PER_GROUP` at a time.

use crate::gpu::Launch;
use crate::gpu::thr;
use crate::input::TyInput;
use crate::tables::Lowered;
use concorde_gpu::{CommandBatch, Len, MetalContext};

/// Encodes `rounds` lowering rounds.
pub(crate) fn encode_rounds(
    ctx: &MetalContext,
    b: &CommandBatch,
    input: &TyInput,
    l: &Lowered,
    rounds: usize,
) -> Result<(), String> {
    let r = input.res;
    let a = input.arena;
    let lim = l.lim;
    let nw = Len::device(&l.cw, lim.nwt());
    let wl = Launch::plan(ctx, b, nw)?;
    let treq = ctx.scratch::<[u32; 4]>(b, lim.nwt())?;
    let tmode = ctx.scratch::<u32>(b, lim.nwt())?;
    let imm = ctx.scratch::<u32>(b, lim.nwt())?;
    for _ in 0..rounds {
        let lsc = ctx.scratch::<u32>(b, lim.kt() + crate::ROW_SLACK * lim.nwt())?;
        let lreq = ctx.scratch::<[u32; 2]>(b, lim.nwt())?;
        wl.run(ctx, b, "ty_step_a", 24, |b| {
            b.set_buffer(0, a.head);
            b.set_buffer(1, a.parent);
            b.set_buffer(2, a.size);
            b.set_buffer(3, a.payload);
            b.set_buffer(4, &l.wrec);
            b.set_buffer(5, &l.winfo);
            b.set_buffer(6, &l.wkids);
            b.set_buffer(7, &l.wleaf);
            b.set_buffer(8, &l.out);
            b.set_buffer(9, &treq);
            b.set_buffer(10, &lreq);
            b.set_buffer(11, &lsc);
            b.set_buffer(12, &tmode);
            b.set_buffer(13, &l.interner.ents);
            b.set_buffer(14, &l.interner.pool);
            b.set_buffer(15, &l.ppos);
            b.set_buffer(16, &r.pres);
            b.set_buffer(17, &r.pflags);
            b.set_buffer(18, &r.d0);
            b.set_buffer(19, &l.ginfo);
            b.set_buffer(20, &l.pout);
            b.set_buffer(21, &l.gident);
            b.set_buffer(22, &l.dof);
            b.set_buffer(23, &l.status);
            b.set_buffer(25, &imm);
            b.set_buffer(26, &l.pidx);
            b.set_buffer(27, &l.wenv);
            b.set_buffer(28, &l.winst);
            b.set_buffer(29, &l.wkaux);
            l.interner.bind_fuel(b, "ty_step_a");
        });
        let lres = ctx.scratch::<u32>(b, lim.nwt())?;
        l.interner.encode_lists_with(ctx, b, &lsc, &lreq, &lres, &wl)?;
        drop((lsc, lreq));
        wl.run(ctx, b, "ty_step_b", 3, |b| {
            b.set_buffer(0, &tmode);
            b.set_buffer(1, &lres);
            b.set_buffer(2, &treq);
        });
        let tres = ctx.scratch::<u32>(b, lim.nwt())?;
        l.interner.encode_types_with(ctx, b, &treq, &tres, &wl)?;
        wl.run(ctx, b, "ty_finish", 4, |b| {
            b.set_buffer(0, &tmode);
            b.set_buffer(1, &tres);
            b.set_buffer(2, &lres);
            b.set_buffer(3, &l.out);
            b.set_buffer(5, &imm);
        });
    }
    Ok(())
}

/// Encodes the count of the W nodes still without a result (`status[1]`).
pub(crate) fn encode_unset(ctx: &MetalContext, b: &CommandBatch, l: &Lowered) -> Result<(), String> {
    let wl = Launch::plan(ctx, b, Len::device(&l.cw, l.lim.nwt()))?;
    thr(ctx, b, "ty_zero1", 1, |b| {
        b.set_buffer(0, &l.status);
        b.set_bytes(1, &1u32);
    });
    wl.run(ctx, b, "ty_unset_count", 2, |b| {
        b.set_buffer(0, &l.out);
        b.set_buffer(1, &l.status);
    });
    Ok(())
}
