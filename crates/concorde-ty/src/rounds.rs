//! The lowering rounds: `ty_step_a`, the list and type interning rounds, `ty_step_b`, `ty_finish` (see
//! `shaders/lower.metal`), repeated, and a final count of the W nodes still without a result. `pipeline.rs` encodes
//! them `fuel::ROUNDS_PER_GROUP` at a time.

use crate::gpu::Launch;
use crate::gpu::thr;
use crate::input::TyInput;
use crate::tables::Lowered;
use concorde_gpu::{CommandBatch, GpuBuffer, Len, MetalContext, compact, ops};

/// Encodes `rounds` lowering rounds starting at `first_round` over the compact active (still-UNSET) W-node list
/// `l.active[0..l.cact]`. Early rounds (0..6) compact after every round to shed ~99.5% of W nodes quickly; later
/// rounds (where the active set is already <= ~1-2 threadgroups) compact only at the end of the group to avoid
/// paying 4 compaction dispatches per nearly-empty round. Always preserves strict ascending W-node order (identical
/// interner IDs).
pub(crate) fn encode_rounds(
    ctx: &MetalContext,
    b: &CommandBatch,
    input: &TyInput,
    l: &Lowered,
    rounds: usize,
    first_round: usize,
) -> Result<(), String> {
    let r = input.res;
    let a = input.arena;
    let lim = l.lim;
    let cap = lim.nwt();
    let treq = ctx.scratch::<[u32; 4]>(b, cap)?;
    let tmode = ctx.scratch::<u32>(b, cap)?;
    let still = ctx.scratch::<u32>(b, cap)?;
    let act_tmp = ctx.scratch::<u32>(b, cap)?;
    let c_tmp = ctx.scratch::<u32>(b, 1)?;
    let lsc = ctx.scratch::<u32>(b, lim.kt() + crate::ROW_SLACK * cap)?;
    let lreq = ctx.scratch::<[u32; 2]>(b, cap)?;
    let lres = ctx.scratch::<u32>(b, cap)?;
    let tres = ctx.scratch::<u32>(b, cap)?;
    let mut in_main = true;
    for round in 0..rounds {
        let global_round = first_round + round;
        let compact_after = global_round < 6 || round + 1 == rounds;
        let (act_in, c_in, act_out, c_out): (&GpuBuffer<u32>, &GpuBuffer<u32>, &GpuBuffer<u32>, &GpuBuffer<u32>) =
            if in_main {
                (&l.active, &l.cact, &act_tmp, &c_tmp)
            } else {
                (&act_tmp, &c_tmp, &l.active, &l.cact)
            };
        let cur = Len::device(c_in, cap);
        let wl = Launch::plan(ctx, b, cur)?;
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
            b.set_buffer(25, act_in);
            b.set_buffer(26, &l.pidx);
            b.set_buffer(27, &l.wenv);
            b.set_buffer(28, &l.winst);
            b.set_buffer(29, &l.wkaux);
            l.interner.bind_fuel(b, "ty_step_a");
        });
        l.interner.encode_lists_with(ctx, b, &lsc, &lreq, &lres, &wl)?;
        wl.run(ctx, b, "ty_step_b", 3, |b| {
            b.set_buffer(0, &tmode);
            b.set_buffer(1, &lres);
            b.set_buffer(2, &treq);
        });
        l.interner.encode_types_with(ctx, b, &treq, &tres, &wl)?;
        wl.run(ctx, b, "ty_finish", 4, |b| {
            b.set_buffer(0, &tmode);
            b.set_buffer(1, &tres);
            b.set_buffer(2, &lres);
            b.set_buffer(3, &l.out);
            b.set_buffer(5, &treq);
            b.set_buffer(6, act_in);
            b.set_buffer(7, &still);
        });
        if compact_after {
            compact::encode_select_u32(ctx, b, &still, act_in, act_out, c_out, cur)?;
            in_main = !in_main;
        }
    }
    if !in_main {
        ops::encode_copy_u32(ctx, b, &act_tmp, &l.active, Len::device(&c_tmp, cap))?;
        ops::encode_copy_u32(ctx, b, &c_tmp, &l.cact, 1usize)?;
    }
    Ok(())
}

/// Records the count of W nodes still without a result (`status[1] = cact[0]`).
pub(crate) fn encode_unset(ctx: &MetalContext, b: &CommandBatch, l: &Lowered) -> Result<(), String> {
    thr(ctx, b, "ty_unset_count", 1, |b| {
        b.set_buffer(0, &l.cact);
        b.set_buffer(1, &l.status);
    });
    Ok(())
}
