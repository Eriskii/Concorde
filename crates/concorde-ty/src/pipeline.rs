//! T1 GPU pipeline: preparation (W nodes, generics, kids), alias instantiation, binders, generics, lowering rounds,
//! predicates, and the impl index. All dispatches use GPU-resident counts; `Submit::fit` splits command buffers to
//! stay within `safety::TARGET_MS`. Tight runs that exhaust fuel retry once with `Limits::widened`.

use crate::consts::NONE;
use crate::fuel;
use crate::gpu::{Launch, PrepParams, thr};
use crate::input::TyInput;
use crate::interner::Caps;
use crate::reserve::{Reserve, TyAlloc};
use crate::rounds::{encode_rounds, encode_unset};
use crate::submit::Submit;
use crate::tables::{Limits, Lowered};
use concorde_gpu::{CommandBatch, GpuBuffer, Len, MetalContext, ops};
use concorde_resolve::consts::slot;
use std::time::Instant;

/// Rounds of the lowering fixpoint per batch (std's graph needs 14 to 16; a second batch costs ~3 ms), followed by the
/// predicates and the impl index.
pub const ROUNDS: usize = 16;
/// Maximum batches of lowering rounds (each `ROUNDS` long) before giving up.
const MAX_BATCHES: usize = 4;

/// The `PREP_CLASSIFY` parts for an arena of `n` nodes: the part count and the per-part group.
fn classify_plan(n: usize, lim: Limits) -> (usize, fuel::Group) {
    let cap = fuel::cap("ty_classify", lim.wide) as u64;
    let room = fuel::room(&[cap]).max(1);
    let share = fuel::PREP_CLASSIFY.share(n as u64, lim.wide);
    let k = share.div_ceil(room).clamp(1, 64) as usize;
    let group = fuel::Group {
        name: fuel::PREP_CLASSIFY.name,
        kernels: fuel::PREP_CLASSIFY.kernels,
        steps: fuel::PREP_CLASSIFY.steps.div_ceil(k as u64),
    };
    (k, group)
}

/// The groups of one lowering batch (rounds, then predicates and the impl index).
fn batch_groups(batches: usize) -> Vec<&'static fuel::Group> {
    let mut v = Vec::with_capacity(6);
    for first in (0..ROUNDS).step_by(fuel::ROUNDS_PER_GROUP) {
        v.push(if first == 0 && batches == 1 { &fuel::ROUND_GROUP } else { &fuel::ROUND_LATER });
    }
    v.push(&fuel::PREDS);
    v.push(&fuel::INDEX);
    v
}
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

fn lower(ctx: &MetalContext, input: &TyInput, reserve: Option<Reserve>) -> Result<Lowered, String> {
    lower_from(ctx, input, reserve, Limits::for_nodes(input.n_nodes), Caps::for_nodes(input.n_nodes), 0)
}

/// The retries of `lower` from `first` on, with capacities `lim` and `caps`.
fn lower_from(
    ctx: &MetalContext,
    input: &TyInput,
    mut reserve: Option<Reserve>,
    mut lim: Limits,
    mut caps: Caps,
    first: usize,
) -> Result<Lowered, String> {
    let mut retry = first;
    while retry < 4 {
        let mut al = match reserve.take() {
            Some(r) => r.into_alloc(ctx),
            None => TyAlloc::Fresh(ctx),
        };
        let l = run_in(ctx, input, lim, caps, &mut al).and_then(|l| verdict(&l).map(|fits| (l, fits)));
        match l {
            Ok((mut l, fits)) => {
                l.stats.retries = retry;
                if fits {
                    return Ok(l);
                }
                lim = lim.doubled();
                caps = caps.doubled();
                retry += 1;
            }
            Err(e) => lim = widen(lim, e)?,
        }
    }
    Err("lowering tables still overflow after 4 retries".into())
}

/// The limits to run again with after the error `e`: the wide caps and pools after a tight run ran out of fuel; else
/// `e`.
fn widen(lim: Limits, e: String) -> Result<Limits, String> {
    if e.starts_with(fuel::FUEL_ERR) && !lim.wide {
        return Ok(lim.widened());
    }
    Err(e)
}

/// Whether a finished run fits its tables (`false`: run again with larger ones); an error if a loop or a command
/// buffer ran out of fuel (not an overflow: no retry, the stage fails; a retry's bigger tables change only thread
/// counts, which the per-buffer bounds do not depend on).
fn verdict(l: &Lowered) -> Result<bool, String> {
    crate::fuel::check(l.interner.fuel.as_slice())?;
    let st = l.status.as_slice()[0] | l.interner.status();
    // Larger tables do not widen a predicate row: fail, never cut the list.
    if st & crate::tables::status::WIDE_PROJ != 0 {
        return Err(format!(
            "header lowering: a projection bound's trait ref has more than {} arguments (wider than a predicate row)",
            crate::LK - 1
        ));
    }
    Ok(st == 0)
}

/// `lower_headers_reserved` with its first batch of command buffers (the preparation, the instances, the first
/// lowering rounds, the predicates and the impl index) committed and not waited for, for a caller that commits more
/// right behind them (`concorde-front`): nothing in them is read back on the host before they run, the resolver's
/// counts are read on the GPU.
#[must_use = "a begun lowering must be finished (or abandoned) before its tables are read"]
pub struct LowerBegun {
    l: Lowered,
    run: Run,
    lim: Limits,
    caps: Caps,
}

/// Allocates the tables from `reserve`, encodes the first batch of command buffers and commits them.
pub fn lower_headers_begin(ctx: &MetalContext, input: &TyInput, reserve: Reserve) -> Result<LowerBegun, String> {
    let (lim, caps) = (Limits::for_nodes(input.n_nodes), Caps::for_nodes(input.n_nodes));
    let (l, run) = begin_run(ctx, input, lim, caps, &mut reserve.into_alloc(ctx))?;
    Ok(LowerBegun { l, run, lim, caps })
}

impl LowerBegun {
    /// Waits for the first batch and does the rest of `lower_headers` (more rounds, a retry with larger tables) on
    /// `input`, which must read the same buffers as the one `lower_headers_begin` was given.
    pub fn finish(self, ctx: &MetalContext, input: &TyInput) -> Result<Lowered, String> {
        let LowerBegun { l, run, lim, caps } = self;
        match finish_run(ctx, input, l, run).and_then(|l| verdict(&l).map(|fits| (l, fits))) {
            Ok((l, true)) => Ok(l),
            Ok((_, false)) => lower_from(ctx, input, None, lim.doubled(), caps.doubled(), 1),
            Err(e) => lower_from(ctx, input, None, widen(lim, e)?, caps, 0),
        }
    }

    /// Waits for what was committed, for a caller that fails or drops the results.
    pub fn abandon(self) {
        drop(self.run);
    }

    /// The status words, which the last dispatch of the batch writes (`ty_unset_count`): a later command buffer that
    /// reads them starts after the batch.
    pub fn status(&self) -> &GpuBuffer<u32> {
        &self.l.status
    }
}

/// Words of the binder signatures' scratch (`Prep::binders`): the holders are few (a fn pointer or trait object type
/// per hundreds of W nodes) and most lists are a few words; a run whose lists do not fit sets status bit 1024 and runs
/// again with doubled limits.
fn binder_words(lim: Limits) -> usize {
    lim.nwt() / 8 + 4096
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
    let (l, run) = begin_run(ctx, input, lim, caps, al)?;
    finish_run(ctx, input, l, run)
}

/// A run's command buffers in flight and what `finish_run` needs to go on.
struct Run {
    sub: Submit,
    t0: Instant,
    alloc_ms: f64,
    encode_ms: f64,
    batches: usize,
    rounds_encode_ms: Vec<f64>,
}

/// The tables, then the first batch of command buffers committed back to back: the preparation, the instances and
/// the generics stage, `rounds` lowering rounds, the predicates and the impl index.
fn begin_run(
    ctx: &MetalContext,
    input: &TyInput,
    lim: Limits,
    caps: Caps,
    al: &mut TyAlloc<'_>,
) -> Result<(Lowered, Run), String> {
    let t_enc = Instant::now();
    let n = input.n_nodes;
    let mut l = {
        let _s = concorde_cpu::trace::span("ty: alloc tables");
        crate::reserve::tables(al, n, input.res.limits.defs, lim, caps)?
    };
    if let TyAlloc::Reserved { misses, .. } = al {
        l.stats.reserve_misses = *misses;
    }
    let alloc_ms = t_enc.elapsed().as_secs_f64() * 1e3;
    let plan_ms = {
        let _s = concorde_cpu::trace::span("ty: plan groups");
        l.wk.as_mut_slice().copy_from_slice(&input.wk.attrs);
        let dead = input.dead.unwrap_or(&l.cw);
        let pp = PrepParams::new(input, n);
        let mut sub = Submit::new();
        let it = &l.interner;
        it.set_run(lim.wide, n);
        {
            let (k, part_group) = classify_plan(n, lim);
            let mut groups: Vec<&fuel::Group> = vec![&fuel::PREP_INIT];
            if k == 1 {
                groups.push(&fuel::PREP_CLASSIFY);
            } else {
                let per = n.div_ceil(k).max(1);
                for part in 0..k {
                    if n.saturating_sub(part * per) == 0 {
                        break;
                    }
                    groups.push(&part_group);
                }
            }
            groups.push(&fuel::PREP_B);
            groups.push(&fuel::INST);
            groups.push(&fuel::INST_LATER);
            groups.push(&fuel::INST_LATER);
            groups.push(&fuel::BINDERS);
            groups.push(&fuel::GENERICS);
            groups.extend(batch_groups(1));
            sub.set_plan(it.plan_groups(&groups));
        }
        let mut b = sub.begin(ctx, it)?;
        let g = Prep { input, l: &l, lim, pp, dead };
        sub.fit(ctx, it, &mut b, &fuel::PREP_INIT)?;
        {
            let _s = concorde_cpu::trace::span("ty: prep_init");
            g.prep_init(ctx, &b)?;
        }
        {
            let _s = concorde_cpu::trace::span("ty: prep_classify");
            g.prep_classify(ctx, &mut sub, &mut b)?;
        }
        sub.fit(ctx, it, &mut b, &fuel::PREP_B)?;
        {
            let _s = concorde_cpu::trace::span("ty: prep_b");
            g.prep_b(ctx, &b)?;
        }
        for round in 0..INST_ROUNDS {
            sub.fit(ctx, it, &mut b, if round == 0 { &fuel::INST } else { &fuel::INST_LATER })?;
            let _s = concorde_cpu::trace::span("ty: inst_round");
            g.inst_round(ctx, &b, round == 0)?;
        }
        sub.fit(ctx, it, &mut b, &fuel::BINDERS)?;
        {
            let _s = concorde_cpu::trace::span("ty: binders");
            g.binders(ctx, &b)?;
        }
        sub.fit(ctx, it, &mut b, &fuel::GENERICS)?;
        {
            let _s = concorde_cpu::trace::span("ty: generics");
            g.generics(ctx, &b)?;
        }
        (sub, b)
    };
    let (sub, b) = plan_ms;
    let encode_ms = t_enc.elapsed().as_secs_f64() * 1e3;
    let t0 = Instant::now();
    // ---- the first batch of lowering rounds, followed by the predicates and the impl index, in the same chain ----
    let mut run = Run { sub, t0, alloc_ms, encode_ms, batches: 0, rounds_encode_ms: vec![] };
    let _s = concorde_cpu::trace::span("ty: encode_batch 1");
    encode_batch(ctx, input, &l, &mut run, Some(b))?;
    Ok((l, run))
}

/// What the preparation, the instances and the generics stage read: the groups of the first command buffers.
struct Prep<'a> {
    input: &'a TyInput<'a>,
    l: &'a Lowered,
    lim: Limits,
    pp: PrepParams,
    dead: &'a GpuBuffer<u32>,
}

impl Prep<'_> {
    /// The preparation init (`fuel::PREP_INIT`): the interner's tables, the maps of paths and defs, and attributes.
    fn prep_init(&self, ctx: &MetalContext, b: &CommandBatch) -> Result<(), String> {
        let (input, l) = (self.input, self.l);
        let (r, a, n, it) = (input.res, input.arena, input.n_nodes, &l.interner);
        l.interner.encode_init(ctx, b)?;
        thr(ctx, b, "ty_fill_nodes", n, |b| {
            b.set_buffer(0, &l.wpos);
            b.set_buffer(1, &l.ppos);
            b.set_buffer(2, &l.dof);
            b.set_buffer(3, &l.lang_tok);
            b.set_bytes(4, &(n as u32));
        });
        let paths = Len::device_at(&r.counts_aligned, slot::PATHS * slot::STRIDE, r.limits.paths);
        let launch = Launch::plan(ctx, b, paths)?;
        launch.run(ctx, b, "ty_pathmap", 2, |b| {
            b.set_buffer(0, &r.pnode);
            b.set_buffer(1, &l.ppos);
        });
        let defs = Len::device_at(&r.counts_aligned, slot::DEFS * slot::STRIDE, r.limits.defs);
        let dl = Launch::plan(ctx, b, defs)?;
        dl.run(ctx, b, "ty_defmap", 2, |b| {
            b.set_buffer(0, &r.d0);
            b.set_buffer(1, &l.dof);
        });
        thr(ctx, b, "ty_attrs", n, |b| {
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
        Ok(())
    }

    /// Node classification (`fuel::PREP_CLASSIFY`): packs W, parameter, owner and predicate-source flags into 1 byte/node
    /// (`mask`) and compacts all four streams in a single 4-lane `uint4` block-count / scan / scatter pass (no 4x
    /// full-arena offset buffers).
    fn prep_classify(&self, ctx: &MetalContext, sub: &mut Submit, b: &mut CommandBatch) -> Result<(), String> {
        let (input, l, lim, pp, dead) = (self.input, self.l, self.lim, self.pp, self.dead);
        let (a, n, it) = (input.arena, input.n_nodes, &l.interner);
        let (k, part_group) = classify_plan(n, lim);
        let dispatch = |b: &CommandBatch, mask: &GpuBuffer<u32>, base: usize, len: usize| {
            thr(ctx, b, "ty_classify", len, |b| {
                b.set_buffer(0, a.head);
                b.set_buffer(1, a.parent);
                b.set_buffer(2, a.size);
                b.set_buffer(3, dead);
                b.set_buffer(4, mask);
                b.set_bytes(5, &pp);
                b.set_bytes(6, &(base as u32));
                it.bind_fuel(b, "ty_classify");
            });
        };
        let pack4_compact = |b: &CommandBatch, mask: &GpuBuffer<u32>| -> Result<(), String> {
            let n_blocks = n.div_ceil(crate::gpu::BLOCK_ITEMS);
            let totals = ctx.scratch::<[u32; 4]>(b, 1)?;
            if n_blocks == 0 {
                ops::encode_fill_u32(ctx, b, &totals.reinterpret::<u32>(), 4usize, 0)?;
            } else {
                let block_tot = ctx.scratch::<[u32; 4]>(b, n_blocks)?;
                b.bind_pipeline(ctx.pipeline("ty_pack4_blocks"));
                b.set_buffer(0, mask);
                b.set_buffer(1, &block_tot);
                b.set_bytes(2, &(n as u32));
                b.dispatch_threadgroups(n_blocks, crate::gpu::TG);
                let scan4 = |buf: &GpuBuffer<[u32; 4]>, tot: &GpuBuffer<[u32; 4]>, len: usize, tgs: usize| {
                    b.bind_pipeline(ctx.pipeline("ty_pack4_scan"));
                    b.set_buffer(0, buf);
                    b.set_buffer(2, tot);
                    b.set_bytes(3, &(len as u32));
                    b.dispatch_threadgroups(tgs, crate::gpu::TG);
                };
                if n_blocks <= crate::gpu::BLOCK_ITEMS {
                    scan4(&block_tot, &totals, n_blocks, 1);
                } else {
                    let nb1 = n_blocks.div_ceil(crate::gpu::BLOCK_ITEMS);
                    assert!(nb1 <= crate::gpu::BLOCK_ITEMS, "arena exceeds 1B nodes");
                    let l1 = ctx.scratch::<[u32; 4]>(b, nb1)?;
                    scan4(&block_tot, &l1, n_blocks, nb1);
                    scan4(&l1, &totals, nb1, 1);
                    b.bind_pipeline(ctx.pipeline("ty_pack4_add"));
                    b.set_buffer(0, &block_tot);
                    b.set_buffer(1, &l1);
                    b.set_bytes(2, &(n_blocks as u32));
                    b.dispatch_threadgroups(nb1, crate::gpu::TG);
                }
                b.bind_pipeline(ctx.pipeline("ty_pack4_scatter"));
                b.set_buffer(0, mask);
                b.set_buffer(1, &block_tot);
                b.set_buffer(2, &l.wlist);
                b.set_buffer(3, &l.plist);
                b.set_buffer(4, &l.olist);
                b.set_buffer(5, &l.slist);
                b.set_bytes(6, &(n as u32));
                b.dispatch_threadgroups(n_blocks, crate::gpu::TG);
            }
            thr(ctx, b, "ty_clamp", 1, |b| {
                b.set_buffer(0, &totals);
                b.set_buffer(1, &l.cw);
                b.set_buffer(2, &l.cp);
                b.set_buffer(3, &l.co);
                b.set_buffer(4, &l.cs);
                b.set_buffer(5, &l.status);
                b.set_bytes(6, &[lim.nw as u32, lim.np as u32, lim.no as u32, lim.ns as u32]);
            });
            Ok(())
        };
        if k == 1 {
            sub.fit(ctx, it, b, &fuel::PREP_CLASSIFY)?;
            let mask = ctx.scratch::<u32>(b, n.max(1))?;
            dispatch(b, &mask, 0, n);
            pack4_compact(b, &mask)?;
        } else {
            let mask = ctx.alloc_buffer::<u32>(n.max(1))?;
            let per = n.div_ceil(k).max(1);
            for part in 0..k {
                let base = part * per;
                let len = n.saturating_sub(base).min(per);
                if len == 0 {
                    break;
                }
                sub.fit(ctx, it, b, &part_group)?;
                dispatch(b, &mask, base, len);
            }
            pack4_compact(b, &mask)?;
        }
        Ok(())
    }

    /// The generics info (over `olist` + `plist`), W nodes and their kids (`fuel::PREP_B`).
    fn prep_b(&self, ctx: &MetalContext, b: &CommandBatch) -> Result<(), String> {
        let (input, l, lim) = (self.input, self.l, self.lim);
        let (r, a, it) = (input.res, input.arena, &l.interner);
        let no = Len::device(&l.co, lim.no);
        let ol = Launch::plan(ctx, b, no)?;
        ol.run(ctx, b, "ty_gen_owners", 5, |b| {
            b.set_buffer(0, &l.olist);
            b.set_buffer(1, a.head);
            b.set_buffer(2, a.parent);
            b.set_buffer(3, a.size);
            b.set_buffer(4, &l.ginfo);
            it.bind_fuel(b, "ty_gen_owners");
        });
        drop(ol);
        let np = Len::device(&l.cp, lim.np);
        let pl = Launch::plan(ctx, b, np)?;
        pl.run(ctx, b, "ty_gen_params", 6, |b| {
            b.set_buffer(0, &l.plist);
            b.set_buffer(1, a.head);
            b.set_buffer(2, a.parent);
            b.set_buffer(3, a.size);
            b.set_buffer(4, &l.ginfo);
            b.set_buffer(5, &l.pidx);
            it.bind_fuel(b, "ty_gen_params");
        });
        drop(pl);
        let nw = Len::device(&l.cw, lim.nw);
        let wl = Launch::plan(ctx, b, nw)?;
        wl.run(ctx, b, "ty_wscatter", 6, |b| {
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
        wl.run(ctx, b, "ty_kids_count", 18, |b| {
            bind_kids(b);
            it.bind_fuel(b, "ty_kids_count");
            b.set_buffer(15, &l.wrec);
            b.set_buffer(16, &l.winfo);
            b.set_buffer(17, kcount);
            b.set_buffer(19, &l.wkaux);
            b.set_buffer(20, &l.wkids);
            b.set_bytes(21, &input.wk.attrs[crate::consts::attr::SYM_OUTPUT]);
        });
        wl.scan_u32_total(ctx, b, kcount, koff, &l.ck)?;
        thr(ctx, b, "ty_clamp_kids", 1, |b| {
            b.set_buffer(0, &l.ck);
            b.set_buffer(1, &l.status);
            b.set_bytes(2, &(lim.kids as u32));
        });
        wl.run(ctx, b, "ty_kids_emit", 18, |b| {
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
        wl.run(ctx, b, "ty_leaf_info", 13, |b| {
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
        Ok(())
    }

    /// One instance round (`fuel::INST`): copies of alias bodies and of defaults per use (a few rounds for nested
    /// uses); the first one starts the instance tables. Only inspects the newly-added slice `[inst_st.z .. cw)`.
    fn inst_round(&self, ctx: &MetalContext, b: &CommandBatch, first: bool) -> Result<(), String> {
        let (input, l, lim) = (self.input, self.l, self.lim);
        let (r, a, it) = (input.res, input.arena, &l.interner);
        if first {
            // ---- instances: copies of alias bodies and of defaults per use (a few rounds for nested uses) ----
            thr(ctx, b, "ty_inst_init", 1, |b| {
                b.set_buffer(0, &l.cw);
                b.set_buffer(1, &l.ck);
                b.set_buffer(2, &l.inst_st);
            });
            // `l.wenv` starts zero-filled from `al.buf` (fresh or untouched `Reserve`).
            ops::encode_fill_u32(ctx, b, &l.winst.reinterpret::<u32>(), 2 * lim.nwt(), NONE)?;
        }
        let nwt = lim.nwt();
        let inst_cnt = ctx.scratch::<u32>(b, 1)?;
        let args = ctx.alloc_buffer::<u32>(128)?;
        thr(ctx, b, "ty_inst_plan", 1, |b| {
            b.set_buffer(0, &l.cw);
            b.set_buffer(1, &l.inst_st);
            b.set_buffer(2, &inst_cnt);
            b.set_buffer(3, &args);
        });
        let al = Launch::from_plan(Len::device(&inst_cnt, nwt), args);
        let (isz, ioff_k) = (ctx.scratch::<u32>(b, nwt)?, ctx.scratch::<u32>(b, nwt)?);
        let ioff_s = ctx.scratch::<u32>(b, nwt)?;
        let (ts, tk_) = (ctx.scratch::<u32>(b, 1)?, ctx.scratch::<u32>(b, 1)?);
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
        al.run(ctx, b, "ty_inst_size", 14, |b| {
            bind_inst(b);
            it.bind_fuel(b, "ty_inst_size");
            b.set_buffer(11, &isz);
            b.set_buffer(12, &ioff_k);
            b.set_buffer(13, &l.cw);
            b.set_buffer(17, &l.wleaf);
        });
        al.scan_u32_total(ctx, b, &isz, &ioff_s, &ts)?;
        al.scan_u32_total(ctx, b, &ioff_k, &ioff_k, &tk_)?;
        al.run(ctx, b, "ty_inst_copy", 26, |b| {
            bind_inst(b);
            it.bind_fuel(b, "ty_inst_copy");
            b.set_buffer(11, &ioff_s);
            b.set_buffer(12, &ioff_k);
            b.set_buffer(13, &l.cw);
            b.set_buffer(14, &l.ck);
            b.set_buffer(17, &l.wleaf);
            b.set_buffer(18, &l.wkids);
            b.set_buffer(19, &l.wenv);
            b.set_buffer(20, &l.winst);
            b.set_buffer(21, &isz);
            b.set_bytes(22, &[nwt as u32, lim.kt() as u32, 0, 0]);
            b.set_buffer(23, &l.status);
            b.set_buffer(24, &l.wkaux);
        });
        thr(ctx, b, "ty_inst_commit", 1, |b| {
            b.set_buffer(0, &l.cw);
            b.set_buffer(1, &l.ck);
            b.set_buffer(2, &l.inst_st);
            b.set_buffer(3, &ts);
            b.set_buffer(4, &tk_);
            b.set_bytes(5, &[nwt as u32, lim.kt() as u32, 0, 0]);
        });
        Ok(())
    }

    /// The binder signatures (`fuel::BINDERS`, `binder.rs`): every holder W node (a fn pointer type, a trait object,
    /// a bare trait object; instances included) counts the words of its signature, a scan places them, the second
    /// pass writes them and their list requests, one interning round makes the lists, and `wleaf[w].w` gets each
    /// holder's list (0: no region bound by its own binder).
    fn binders(&self, ctx: &MetalContext, b: &CommandBatch) -> Result<(), String> {
        let (input, l, lim) = (self.input, self.l, self.lim);
        let (r, a, it) = (input.res, input.arena, &l.interner);
        let nwt = lim.nwt();
        let all = Len::device(&l.cw, nwt);
        let al = Launch::plan(ctx, b, all)?;
        let cap = binder_words(lim);
        let (boff, btot) = (ctx.scratch::<u32>(b, nwt)?, ctx.scratch::<u32>(b, 1)?);
        let bsc = ctx.scratch::<u32>(b, cap)?;
        let lreq = ctx.scratch::<[u32; 2]>(b, nwt)?;
        let syms = &input.wk.attrs;
        let params =
            |mode: u32| [mode, cap as u32, syms[crate::consts::attr::SYM_STATIC], syms[crate::consts::attr::SYM_ANON]];
        let bind = |b: &CommandBatch| {
            b.set_buffer(0, a.head);
            b.set_buffer(1, a.parent);
            b.set_buffer(2, a.size);
            b.set_buffer(3, a.payload);
            b.set_buffer(4, &l.ppos);
            b.set_buffer(5, &r.pres);
            b.set_buffer(6, &r.pflags);
            b.set_buffer(7, &r.d0);
            b.set_buffer(8, &l.ginfo);
            b.set_buffer(9, &l.wpos);
            b.set_buffer(10, &l.wrec);
            b.set_buffer(11, &l.winfo);
            b.set_buffer(12, &l.wkids);
            b.set_buffer(13, &l.wkaux);
            b.set_buffer(14, &boff);
            b.set_buffer(15, &bsc);
            b.set_buffer(16, &lreq);
            b.set_buffer(17, &l.status);
            it.bind_fuel(b, "ty_binder");
        };
        al.run(ctx, b, "ty_binder", 19, |b| {
            bind(b);
            b.set_bytes(18, &params(0));
        });
        al.scan_u32_total(ctx, b, &boff, &boff, &btot)?;
        al.run(ctx, b, "ty_binder", 19, |b| {
            bind(b);
            b.set_bytes(18, &params(1));
        });
        drop((boff, btot));
        let lres = ctx.scratch::<u32>(b, nwt)?;
        l.interner.encode_lists_with(ctx, b, &bsc, &lreq, &lres, &al)?;
        drop(bsc);
        al.run(ctx, b, "ty_binder_fin", 3, |b| {
            b.set_buffer(0, &lreq);
            b.set_buffer(1, &lres);
            b.set_buffer(2, &l.wleaf);
        });
        Ok(())
    }

    /// The generics stage (`fuel::GENERICS`): parameter types, then identity argument lists.
    fn generics(&self, ctx: &MetalContext, b: &CommandBatch) -> Result<(), String> {
        let (input, l, lim) = (self.input, self.l, self.lim);
        let (a, it) = (input.arena, &l.interner);
        // ---- generics stage: parameter types, then identity argument lists ----
        {
            let np = Len::device(&l.cp, lim.np);
            let pl = Launch::plan(ctx, b, np)?;
            let lsc = ctx.scratch::<u32>(b, lim.np * 4)?;
            let treq = ctx.scratch::<[u32; 4]>(b, lim.np)?;
            let lreq = ctx.scratch::<[u32; 2]>(b, lim.np)?;
            let lres = ctx.scratch::<u32>(b, lim.np)?;
            pl.run(ctx, b, "ty_param_req", 7, |b| {
                b.set_buffer(0, &l.plist);
                b.set_buffer(1, a.head);
                b.set_buffer(2, a.payload);
                b.set_buffer(3, &l.pidx);
                b.set_buffer(4, &treq);
                b.set_buffer(5, &lreq);
                b.set_buffer(6, &lsc);
            });
            l.interner.encode_lists_with(ctx, b, &lsc, &lreq, &lres, &pl)?;
            drop((lsc, lreq));
            let tres = ctx.scratch::<u32>(b, lim.np)?;
            l.interner.encode_types_with(ctx, b, &treq, &tres, &pl)?;
            drop(treq);
            pl.run(ctx, b, "ty_param_fin", 5, |b| {
                b.set_buffer(0, &l.plist);
                b.set_buffer(1, a.head);
                b.set_buffer(2, &tres);
                b.set_buffer(3, &lres);
                b.set_buffer(4, &l.pout);
            });
        }
        {
            let no = Len::device(&l.co, lim.no);
            let ol = Launch::plan(ctx, b, no)?;
            // The lists' room: `LK` words per owner on average, so a list may be as long as rustc allows (nom's and
            // winnow's tuple impls have 44 parameters).
            let cap = lim.no * crate::LK;
            let lsc = ctx.scratch::<u32>(b, cap)?;
            let lreq = ctx.scratch::<[u32; 2]>(b, lim.no)?;
            let off = ctx.scratch::<u32>(b, lim.no)?;
            let tot = ctx.scratch::<u32>(b, 1)?;
            ol.run(ctx, b, "ty_ident_len", 3, |b| {
                b.set_buffer(0, &l.olist);
                b.set_buffer(1, &l.ginfo);
                b.set_buffer(2, &off);
            });
            ol.scan_u32_total(ctx, b, &off, &off, &tot)?;
            ol.run(ctx, b, "ty_ident_req", 9, |b| {
                b.set_buffer(0, &l.olist);
                b.set_buffer(1, a.head);
                b.set_buffer(2, a.parent);
                b.set_buffer(3, a.size);
                b.set_buffer(4, &l.pout);
                b.set_buffer(5, &l.ginfo);
                b.set_buffer(6, &lreq);
                b.set_buffer(7, &lsc);
                b.set_buffer(8, &l.status);
                b.set_buffer(10, &off);
                b.set_bytes(11, &(cap as u32));
                it.bind_fuel(b, "ty_ident_req");
            });
            drop((off, tot));
            let lres = ctx.scratch::<u32>(b, lim.no)?;
            l.interner.encode_lists_with(ctx, b, &lsc, &lreq, &lres, &ol)?;
            drop((lsc, lreq));
            ol.run(ctx, b, "ty_ident_fin", 3, |b| {
                b.set_buffer(0, &l.olist);
                b.set_buffer(1, &lres);
                b.set_buffer(2, &l.gident);
            });
        }
        ops::encode_fill_u32(ctx, b, &l.out, lim.nwt(), NONE)?;
        let nw = Len::device(&l.cw, lim.nwt());
        ops::encode_iota_u32(ctx, b, &l.active, nw, 0)?;
        ops::encode_copy_u32(ctx, b, &l.cw, &l.cact, 1usize)?;
        Ok(())
    }
}

/// One batch of command buffers: `ROUNDS` lowering rounds (`fuel::ROUNDS_PER_GROUP` at a time), the predicates, the
/// impl index and the count of W nodes left without a result, packed into command buffers (`Submit::fit`) from `open`
/// (the command buffer the preparation left open) or a new one, and committed back to back.
fn encode_batch(
    ctx: &MetalContext,
    input: &TyInput,
    l: &Lowered,
    run: &mut Run,
    open: Option<CommandBatch>,
) -> Result<(), String> {
    let (it, sub) = (&l.interner, &mut run.sub);
    let per = fuel::ROUNDS_PER_GROUP;
    run.batches += 1;
    let mut enc_ms = 0.0;
    if open.is_none() {
        let groups = batch_groups(run.batches);
        sub.set_plan(it.plan_groups(&groups));
    }
    let mut b = match open {
        Some(b) => b,
        None => sub.begin(ctx, it)?,
    };
    for first in (0..ROUNDS).step_by(per) {
        let g = if first == 0 && run.batches == 1 { &fuel::ROUND_GROUP } else { &fuel::ROUND_LATER };
        sub.fit(ctx, it, &mut b, g)?;
        let te = Instant::now();
        let first_round = (run.batches - 1) * ROUNDS + first;
        encode_rounds(ctx, &b, input, l, per.min(ROUNDS - first), first_round)?;
        enc_ms += te.elapsed().as_secs_f64() * 1e3;
    }
    run.rounds_encode_ms.push(enc_ms);
    sub.fit(ctx, it, &mut b, &fuel::PREDS)?;
    crate::preds::encode_preds(ctx, &b, input, l)?;
    sub.fit(ctx, it, &mut b, &fuel::INDEX)?;
    crate::index::encode_index(ctx, &b, input, l)?;
    encode_unset(ctx, &b, l)?;
    sub.commit(it, b)
}

/// Waits for the committed batch, then runs more batches while W nodes are left without a result and nothing
/// overflowed or ran out of fuel, up to `MAX_BATCHES` in all.
fn finish_run(ctx: &MetalContext, input: &TyInput, mut l: Lowered, mut run: Run) -> Result<Lowered, String> {
    let mut wall_ms = vec![];
    loop {
        {
            let _s = concorde_cpu::trace::span("ty: wait batch");
            run.sub.wait(&l.interner)?;
        }
        wall_ms.push(run.t0.elapsed().as_secs_f64() * 1e3);
        let (st, it) = (l.status.as_slice(), &l.interner);
        if st[1] == 0 || st[0] != 0 || it.status() != 0 || fuel::check(it.fuel.as_slice()).is_err() {
            break;
        }
        if run.batches >= MAX_BATCHES {
            break;
        }
        encode_batch(ctx, input, &l, &mut run, None)?;
    }
    let (gpu_ms, bound_ms) = (std::mem::take(&mut run.sub.gpu_ms), std::mem::take(&mut run.sub.bound_ms));
    let Run { alloc_ms, encode_ms, batches, rounds_encode_ms, .. } = run;
    let st = &mut l.stats;
    (st.alloc_ms, st.encode_ms, st.rounds, st.rounds_encode_ms) =
        (alloc_ms, encode_ms, ROUNDS * batches, rounds_encode_ms);
    (st.gpu_ms, st.wall_ms, st.bound_ms) = (gpu_ms, wall_ms, bound_ms);
    Ok(l)
}
