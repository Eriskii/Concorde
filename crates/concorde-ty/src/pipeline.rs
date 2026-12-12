//! The T1 pipeline: preparation (W nodes, generics, kids), the generics stage (parameter types and identity argument
//! lists), and the lowering rounds. Everything is encoded into command buffers with GPU-resident counts; the host
//! only decides capacities and whether to run more rounds.
//!
//! The command buffers are cut so that each one's worst case stays within `safety::TARGET_MS` (`fuel.rs`): the
//! preparation; the instances and the generics stage; the lowering rounds, `fuel::rounds_per_buffer()` per buffer;
//! the predicates; the impl index and the count of W nodes without a result. They are committed one behind the other
//! (`submit.rs`); the host waits for all of them only to decide whether the rounds have converged.

use crate::consts::NONE;
use crate::fuel;
use crate::gpu::{Launch, TG};
use crate::input::TyInput;
use crate::interner::Caps;
use crate::reserve::{Reserve, TyAlloc};
use crate::rounds::{encode_rounds, encode_unset};
use crate::submit::Submit;
use crate::tables::{Limits, Lowered};
use concorde_gpu::{CommandBatch, Len, MetalContext, compact, ops, scan};
use concorde_resolve::consts::slot;
use std::time::Instant;

/// Mirrors `struct PrepParams` in `shaders/prep.metal`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PrepParams {
    has_dead: u32,
    n_nodes: u32,
    pad: [u32; 2],
}

/// Rounds of the lowering fixpoint per batch (std's graph needs 14 to 16; a second batch costs ~3 ms), followed by the
/// predicates and the impl index; `CONCORDE_TY_ROUNDS` sets another count, at most `MAX_ROUNDS`.
pub const ROUNDS: usize = 16;
const MAX_ROUNDS: usize = 64;
/// Maximum batches of lowering rounds (each `ROUNDS` long) before giving up.
const MAX_BATCHES: usize = 4;
/// Rounds of alias instantiation (uses of aliases with parameters inside alias bodies nest this deep).
pub const INST_ROUNDS: usize = 3;

/// Lowers every header type of `input`. Repeats with larger capacities if one overflowed.
pub fn lower_headers(ctx: &MetalContext, input: &TyInput) -> Result<Lowered, String> {
    lower(ctx, input, None)
}

/// `lower_headers` with its first run's tables taken from `reserve` (made for at least `input.n_nodes` nodes; the
/// tables it has no room for are allocated as usual).
pub fn lower_headers_reserved(ctx: &MetalContext, input: &TyInput, reserve: Reserve) -> Result<Lowered, String> {
    lower(ctx, input, Some(reserve))
}

fn lower(ctx: &MetalContext, input: &TyInput, mut reserve: Option<Reserve>) -> Result<Lowered, String> {
    let mut lim = Limits::for_nodes(input.n_nodes);
    let mut caps = Caps::for_nodes(input.n_nodes);
    for retry in 0..4 {
        let mut al = match reserve.take() {
            Some(r) => r.into_alloc(ctx),
            None => TyAlloc::Fresh(ctx),
        };
        let mut l = run_in(ctx, input, lim, caps, &mut al)?;
        if let TyAlloc::Reserved { misses, .. } = al {
            l.stats.reserve_misses = misses;
        }
        l.stats.retries = retry;
        // A loop or a command buffer that ran out of fuel is not an overflow: no retry, the stage fails. (A retry's
        // bigger tables change only thread counts, which the per-buffer bounds do not depend on.)
        crate::fuel::check(l.interner.fuel.as_slice())?;
        let st = l.status.as_slice()[0] | l.interner.status();
        if st == 0 {
            return Ok(l);
        }
        if std::env::var_os("CONCORDE_TY_DEBUG").is_some() {
            eprintln!(
                "overflow: status {:?} interner {} lim {:?} counts w {} p {} o {} k {}",
                &l.status.as_slice()[..2],
                l.interner.status(),
                lim,
                l.cw.as_slice()[0],
                l.cp.as_slice()[0],
                l.co.as_slice()[0],
                l.ck.as_slice()[0]
            );
        }
        lim = lim.doubled();
        caps = caps.doubled();
    }
    Err("lowering tables still overflow after 4 retries".into())
}

pub(crate) fn thr(ctx: &MetalContext, b: &CommandBatch, kernel: &str, n: usize, bind: impl FnOnce(&CommandBatch)) {
    b.bind_pipeline(ctx.pipeline(kernel));
    bind(b);
    b.dispatch_threads(n, TG);
}

/// One run with the given capacities (no retry); for diagnostics.
pub fn run(ctx: &MetalContext, input: &TyInput, lim: Limits, caps: Caps) -> Result<Lowered, String> {
    run_in(ctx, input, lim, caps, &mut TyAlloc::Fresh(ctx))
}

fn run_in(
    ctx: &MetalContext,
    input: &TyInput,
    lim: Limits,
    caps: Caps,
    al: &mut TyAlloc<'_>,
) -> Result<Lowered, String> {
    let t_enc = Instant::now();
    let n = input.n_nodes;
    let mut l = crate::reserve::tables(al, n, input.res.limits.defs, lim, caps)?;
    let alloc_ms = t_enc.elapsed().as_secs_f64() * 1e3;
    l.wk.as_mut_slice().copy_from_slice(&input.wk.attrs);
    let r = input.res;
    let a = input.arena;
    let dummy = ctx.alloc_zeroed::<u32>(4)?;
    let dead = input.dead.unwrap_or(&dummy);
    let pp = PrepParams { has_dead: input.dead.is_some() as u32, n_nodes: n as u32, pad: [0; 2] };
    let mut sub = Submit::new(ctx);
    let it = &l.interner;
    // ---- command buffer 1: preparation ----
    let b = sub.begin(it)?;
    {
        l.interner.encode_init(ctx, &b)?;
        ops::encode_fill_u32(ctx, &b, &l.wpos, n, NONE)?;
        ops::encode_fill_u32(ctx, &b, &l.ppos, n, NONE)?;
        ops::encode_fill_u32(ctx, &b, &l.pout, n, NONE)?;
        ops::encode_fill_u32(ctx, &b, &l.gident, n, NONE)?;
        ops::encode_fill_u32(ctx, &b, &l.dof, n, NONE)?;
        ops::encode_fill_u32(ctx, &b, &l.lang_tok, n, NONE)?;
        let paths = Len::device_at(&r.counts, slot::PATHS, r.limits.paths);
        let launch = Launch::plan(ctx, &b, paths)?;
        launch.run(ctx, &b, "ty_pathmap", 2, |b| {
            b.set_buffer(0, &r.pnode);
            b.set_buffer(1, &l.ppos);
        });
        let defs = Len::device_at(&r.counts, slot::DEFS, r.limits.defs);
        let dl = Launch::plan(ctx, &b, defs)?;
        dl.run(ctx, &b, "ty_defmap", 2, |b| {
            b.set_buffer(0, &r.d0);
            b.set_buffer(1, &l.dof);
        });
        thr(ctx, &b, "ty_attrs", n, |b| {
            b.set_buffer(0, a.head);
            b.set_buffer(1, a.parent);
            b.set_buffer(2, a.payload);
            b.set_buffer(3, a.tok_lo);
            b.set_buffer(4, a.tok_hi);
            b.set_buffer(5, input.tokens.kind);
            b.set_buffer(6, &l.wk);
            b.set_buffer(7, &l.abits);
            b.set_buffer(8, &l.lang_tok);
            b.set_bytes(9, &(n as u32));
            it.bind_fuel(b, "ty_attrs");
        });
        thr(ctx, &b, "ty_gen_info", n, |b| {
            b.set_buffer(0, a.head);
            b.set_buffer(1, a.parent);
            b.set_buffer(2, a.size);
            b.set_buffer(3, &l.ginfo);
            b.set_buffer(4, &l.pidx);
            b.set_bytes(5, &pp);
            it.bind_fuel(b, "ty_gen_info");
        });
        // ---- W nodes, parameter nodes, owner nodes ----
        let wflag = ctx.scratch::<u32>(&b, n)?;
        let pflag = ctx.scratch::<u32>(&b, n)?;
        let oflag = ctx.scratch::<u32>(&b, n)?;
        thr(ctx, &b, "ty_classify", n, |b| {
            b.set_buffer(0, a.head);
            b.set_buffer(1, a.parent);
            b.set_buffer(2, a.size);
            b.set_buffer(3, dead);
            b.set_buffer(4, &wflag);
            b.set_buffer(5, &pflag);
            b.set_buffer(6, &oflag);
            b.set_bytes(7, &pp);
            it.bind_fuel(b, "ty_classify");
        });
        compact::encode_select_indices(ctx, &b, &wflag, &l.wlist, &l.cw, n)?;
        compact::encode_select_indices(ctx, &b, &pflag, &l.plist, &l.cp, n)?;
        compact::encode_select_indices(ctx, &b, &oflag, &l.olist, &l.co, n)?;
        thr(ctx, &b, "ty_clamp", 1, |b| {
            b.set_buffer(0, &l.cw);
            b.set_buffer(1, &l.cp);
            b.set_buffer(2, &l.co);
            b.set_buffer(3, &l.status);
            b.set_bytes(4, &[lim.nw as u32, lim.np as u32, lim.no as u32, lim.kids as u32]);
        });
        let nw = Len::device(&l.cw, lim.nw);
        let wl = Launch::plan(ctx, &b, nw)?;
        wl.run(ctx, &b, "ty_wscatter", 6, |b| {
            b.set_buffer(0, &l.wlist);
            b.set_buffer(1, a.head);
            b.set_buffer(2, a.parent);
            b.set_buffer(3, a.size);
            b.set_buffer(4, &l.wpos);
            b.set_buffer(5, &l.wrec);
            it.bind_fuel(b, "ty_wscatter");
        });
        // ---- kids ----
        let (kcount, koff) = (&l.kcount, &l.koff);
        let sb = r.params.sym_bits;
        let bind_kids = |b: &CommandBatch| {
            b.set_buffer(0, a.head);
            b.set_buffer(1, a.parent);
            b.set_buffer(2, a.size);
            b.set_buffer(3, a.payload);
            b.set_buffer(4, &l.wpos);
            b.set_buffer(5, &l.ppos);
            b.set_buffer(6, &r.pres);
            b.set_buffer(7, &r.pflags);
            b.set_buffer(8, &l.ginfo);
            b.set_buffer(9, &r.ekey);
            b.set_buffer(10, &r.eval);
            b.set_buffer(11, &r.seg);
            b.set_buffer(12, &r.d1);
            b.set_buffer(13, &r.d0);
            b.set_bytes(14, &sb);
        };
        wl.run(ctx, &b, "ty_kids_count", 18, |b| {
            bind_kids(b);
            it.bind_fuel(b, "ty_kids_count");
            b.set_buffer(15, &l.wrec);
            b.set_buffer(16, &l.winfo);
            b.set_buffer(17, kcount);
            b.set_bytes(21, &input.wk.attrs[crate::consts::attr::SYM_OUTPUT]);
        });
        scan::encode_scan_u32_total(ctx, &b, kcount, koff, &l.ck, nw)?;
        thr(ctx, &b, "ty_clamp_kids", 1, |b| {
            b.set_buffer(0, &l.ck);
            b.set_buffer(1, &l.status);
            b.set_bytes(2, &(lim.kids as u32));
        });
        wl.run(ctx, &b, "ty_kids_emit", 18, |b| {
            bind_kids(b);
            it.bind_fuel(b, "ty_kids_emit");
            b.set_buffer(15, &l.wrec);
            b.set_buffer(16, koff);
            b.set_buffer(17, &l.wkids);
            b.set_bytes(19, &(lim.kids as u32));
            b.set_buffer(20, &l.wkaux);
            b.set_bytes(21, &input.wk.attrs[crate::consts::attr::SYM_OUTPUT]);
        });
        let tk = input.tokens;
        wl.run(ctx, &b, "ty_leaf_info", 13, |b| {
            b.set_buffer(0, &l.wrec);
            b.set_buffer(1, a.head);
            b.set_buffer(2, a.parent);
            b.set_buffer(3, a.size);
            b.set_buffer(4, a.payload);
            b.set_buffer(5, a.tok_lo);
            b.set_buffer(6, a.tok_hi);
            b.set_buffer(7, tk.kind);
            b.set_buffer(8, tk.aux);
            b.set_buffer(9, tk.lo);
            b.set_buffer(10, tk.hi);
            b.set_buffer(11, tk.src);
            b.set_buffer(12, &l.wleaf);
            b.set_buffer(14, &l.abits);
            it.bind_fuel(b, "ty_leaf_info");
        });
    }
    sub.commit(it, b)?;
    // ---- command buffer 2: instances and the generics stage ----
    let b = sub.begin(it)?;
    {
        // ---- instances: copies of alias bodies and of defaults per use (a few rounds for nested uses) ----
        thr(ctx, &b, "ty_inst_init", 1, |b| {
            b.set_buffer(0, &l.cw);
            b.set_buffer(1, &l.ck);
            b.set_buffer(2, &l.inst_st);
        });
        ops::encode_fill_u32(ctx, &b, &l.wenv, lim.nwt(), 0)?;
        ops::encode_fill_u32(ctx, &b, &l.winst.reinterpret::<u32>(), 2 * lim.nwt(), NONE)?;
        let nwt = lim.nwt();
        for _ in 0..INST_ROUNDS {
            let all = Len::device(&l.cw, nwt);
            let al = Launch::plan(ctx, &b, all)?;
            let (isz, ik) = (ctx.scratch::<u32>(&b, nwt)?, ctx.scratch::<u32>(&b, nwt)?);
            let (ioff_s, ioff_k) = (ctx.scratch::<u32>(&b, nwt)?, ctx.scratch::<u32>(&b, nwt)?);
            let (ts, tk_) = (ctx.scratch::<u32>(&b, 1)?, ctx.scratch::<u32>(&b, 1)?);
            let bind_inst = |b: &CommandBatch| {
                b.set_buffer(0, a.head);
                b.set_buffer(1, a.size);
                b.set_buffer(2, &l.wpos);
                b.set_buffer(3, &l.ppos);
                b.set_buffer(4, &r.pres);
                b.set_buffer(5, &r.d0);
                b.set_buffer(6, &l.wlist);
                b.set_buffer(7, &l.koff);
                b.set_buffer(8, &l.wrec);
                b.set_buffer(9, &l.winfo);
                b.set_buffer(10, &l.inst_st);
                b.set_buffer(25, a.parent);
            };
            al.run(ctx, &b, "ty_inst_size", 14, |b| {
                bind_inst(b);
                it.bind_fuel(b, "ty_inst_size");
                b.set_buffer(11, &isz);
                b.set_buffer(12, &ik);
                b.set_buffer(13, &l.cw);
            });
            scan::encode_scan_u32_total(ctx, &b, &isz, &ioff_s, &ts, all)?;
            scan::encode_scan_u32_total(ctx, &b, &ik, &ioff_k, &tk_, all)?;
            al.run(ctx, &b, "ty_inst_copy", 25, |b| {
                bind_inst(b);
                it.bind_fuel(b, "ty_inst_copy");
                b.set_buffer(11, &ioff_s);
                b.set_buffer(12, &ioff_k);
                b.set_buffer(13, &l.cw);
                b.set_buffer(14, &l.ck);
                b.set_buffer(15, &l.wrec);
                b.set_buffer(16, &l.winfo);
                b.set_buffer(17, &l.wleaf);
                b.set_buffer(18, &l.wkids);
                b.set_buffer(19, &l.wenv);
                b.set_buffer(20, &l.winst);
                b.set_buffer(21, &isz);
                b.set_bytes(22, &[nwt as u32, lim.kt() as u32, 0, 0]);
                b.set_buffer(23, &l.status);
                b.set_buffer(24, &l.wkaux);
            });
            thr(ctx, &b, "ty_inst_commit", 1, |b| {
                b.set_buffer(0, &l.cw);
                b.set_buffer(1, &l.ck);
                b.set_buffer(2, &l.inst_st);
                b.set_buffer(3, &ts);
                b.set_buffer(4, &tk_);
                b.set_bytes(5, &[nwt as u32, lim.kt() as u32, 0, 0]);
            });
        }
        // ---- generics stage: parameter types, then identity argument lists ----
        {
            let np = Len::device(&l.cp, lim.np);
            let pl = Launch::plan(ctx, &b, np)?;
            let lsc = ctx.scratch::<u32>(&b, lim.np * 4)?;
            let treq = ctx.scratch::<[u32; 4]>(&b, lim.np)?;
            let lreq = ctx.scratch::<[u32; 2]>(&b, lim.np)?;
            let tres = ctx.scratch::<u32>(&b, lim.np)?;
            let lres = ctx.scratch::<u32>(&b, lim.np)?;
            pl.run(ctx, &b, "ty_param_req", 7, |b| {
                b.set_buffer(0, &l.plist);
                b.set_buffer(1, a.head);
                b.set_buffer(2, a.payload);
                b.set_buffer(3, &l.pidx);
                b.set_buffer(4, &treq);
                b.set_buffer(5, &lreq);
                b.set_buffer(6, &lsc);
            });
            l.interner.encode_lists(ctx, &b, &lsc, &lreq, &lres, np)?;
            l.interner.encode_types(ctx, &b, &treq, &tres, np)?;
            pl.run(ctx, &b, "ty_param_fin", 5, |b| {
                b.set_buffer(0, &l.plist);
                b.set_buffer(1, a.head);
                b.set_buffer(2, &tres);
                b.set_buffer(3, &lres);
                b.set_buffer(4, &l.pout);
            });
        }
        {
            let no = Len::device(&l.co, lim.no);
            let ol = Launch::plan(ctx, &b, no)?;
            let lsc = ctx.scratch::<u32>(&b, lim.no * crate::LK)?;
            let lreq = ctx.scratch::<[u32; 2]>(&b, lim.no)?;
            let lres = ctx.scratch::<u32>(&b, lim.no)?;
            ol.run(ctx, &b, "ty_ident_req", 9, |b| {
                b.set_buffer(0, &l.olist);
                b.set_buffer(1, a.head);
                b.set_buffer(2, a.parent);
                b.set_buffer(3, a.size);
                b.set_buffer(4, &l.pout);
                b.set_buffer(5, &l.ginfo);
                b.set_buffer(6, &lreq);
                b.set_buffer(7, &lsc);
                b.set_buffer(8, &l.status);
                it.bind_fuel(b, "ty_ident_req");
            });
            l.interner.encode_lists(ctx, &b, &lsc, &lreq, &lres, no)?;
            ol.run(ctx, &b, "ty_ident_fin", 3, |b| {
                b.set_buffer(0, &l.olist);
                b.set_buffer(1, &lres);
                b.set_buffer(2, &l.gident);
            });
        }
        ops::encode_fill_u32(ctx, &b, &l.out, lim.nwt(), NONE)?;
    }
    let encode_ms = t_enc.elapsed().as_secs_f64() * 1e3;
    let t0 = Instant::now();
    sub.commit(it, b)?;
    if std::env::var_os("CONCORDE_TY_DEBUG").is_some() {
        sub.wait(it)?;
        eprintln!(
            "prep done: gpu {:.2?} ms, nw {} np {} no {} kids {}",
            sub.gpu_ms,
            l.cw.as_slice()[0],
            l.cp.as_slice()[0],
            l.co.as_slice()[0],
            l.ck.as_slice()[0]
        );
    }
    // ---- batches of lowering rounds, each followed by the predicates and the impl index, until rounds converge ----
    let rounds =
        std::env::var("CONCORDE_TY_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(ROUNDS).min(MAX_ROUNDS);
    let per = fuel::rounds_per_buffer();
    let (mut batches, mut rounds_encode_ms, mut wall_ms) = (0, vec![], vec![]);
    while batches < MAX_BATCHES {
        batches += 1;
        let mut enc_ms = 0.0;
        for first in (0..rounds).step_by(per) {
            let b = sub.begin(it)?;
            let te = Instant::now();
            encode_rounds(ctx, &b, input, &l, per.min(rounds - first))?;
            enc_ms += te.elapsed().as_secs_f64() * 1e3;
            sub.commit(it, b)?;
        }
        rounds_encode_ms.push(enc_ms);
        let b = sub.begin(it)?;
        crate::preds::encode_preds(ctx, &b, input, &l)?;
        sub.commit(it, b)?;
        let b = sub.begin(it)?;
        crate::index::encode_index(ctx, &b, input, &l)?;
        encode_unset(ctx, &b, &l)?;
        sub.commit(it, b)?;
        sub.wait(it)?;
        wall_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        let st = l.status.as_slice();
        if st[1] == 0 || st[0] != 0 || it.status() != 0 || fuel::check(it.fuel.as_slice()).is_err() {
            break;
        }
    }
    let (gpu_ms, bound_ms) = (std::mem::take(&mut sub.gpu_ms), std::mem::take(&mut sub.bound_ms));
    drop(sub);
    if std::env::var_os("CONCORDE_TY_DEBUG").is_some() {
        eprintln!("command buffers: gpu {gpu_ms:.2?} ms, worst cases {bound_ms:.1?} ms");
        for (k, taken, pool, stopped) in fuel::pools(l.interner.fuel.as_slice()) {
            eprintln!("  buffer {k}: {taken} of its pool of {pool} steps{}", if stopped { " (stopped)" } else { "" });
        }
    }
    let st = &mut l.stats;
    (st.alloc_ms, st.encode_ms, st.rounds, st.rounds_encode_ms) =
        (alloc_ms, encode_ms, rounds * batches, rounds_encode_ms);
    (st.gpu_ms, st.wall_ms, st.bound_ms) = (gpu_ms, wall_ms, bound_ms);
    Ok(l)
}
