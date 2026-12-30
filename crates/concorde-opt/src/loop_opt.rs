//! The loop passes in their order ([`run_with_attrs`]): Tail-Recursion-to-Loop Elimination (TCE), rotation
//! (`rotate.rs`), Loop-Invariant Code Motion (LICM), checks that value ranges decide (`ranges.rs`), vectorization
//! (`vectorize`), unrolling (`unroll.rs`), strength reduction. Natural loops and `Block::loop_depth`.

use crate::OptConfig;
use crate::attrs::FnAttrs;
use crate::check;
use crate::ir::{
    AbiReg, Block, BlockId, CallTarget, DomTree, Inst, IntBinOp, Phi, SlotId, SsaFn,
    Terminator, Ty, Val,
};
use crate::mem_opt::{MemBase, PtrTable};
use crate::sccp::apply_val_replacements;
use concorde_cpu::{FxMap, FxSet};

const MAX_LOOP_OPT_INSTS: usize = 32_768;
const MAX_LOOPS: usize = 64;
const MAX_LICM_LOOPS: usize = 128;

#[derive(Clone, Copy, Debug, Default)]
pub struct LoopOptStats {
    pub changed: bool,
    pub vectorized_loops: usize,
    pub bce_removed: usize,
    pub tce_applied: usize,
    pub unrolled: usize,
}

#[derive(Clone, Debug)]
struct NaturalLoop {
    header: BlockId,
    latches: Vec<BlockId>,
    body: FxSet<u32>,
}

/// Shared natural-loop + dominator + predecessor context threaded across `loop_opt` sub-passes so
/// unmodified functions compute `DomTree::compute_with_preds` ONCE instead of 10–15× per round!
struct LoopCtx {
    loops: Vec<NaturalLoop>,
    dom: DomTree,
    preds: Vec<Vec<BlockId>>,
}

impl LoopCtx {
    fn compute(f: &mut SsaFn) -> Self {
        let (loops, dom, preds) = find_loops_with_dom_preds(f);
        Self { loops, dom, preds }
    }

    fn refresh(&mut self, f: &mut SsaFn) {
        let (loops, dom, preds) = find_loops_with_dom_preds(f);
        self.loops = loops;
        self.dom = dom;
        self.preds = preds;
    }
}

/// Discovers all natural loops (merged by header) and updates `Block::loop_depth` for `regalloc`.
fn find_loops(f: &mut SsaFn) -> Vec<NaturalLoop> {
    if !crate::has_possible_cycle(f) {
        for b in &mut f.blocks {
            b.loop_depth = 0;
        }
        return Vec::new();
    }
    find_loops_with_dom_preds(f).0
}

/// Sets [`Block::loop_depth`].
pub fn set_loop_depths(f: &mut SsaFn) {
    find_loops(f);
}

fn find_loops_with_dom_preds(f: &mut SsaFn) -> (Vec<NaturalLoop>, DomTree, Vec<Vec<BlockId>>) {
    let nb = f.blocks.len();
    for b in &mut f.blocks {
        b.loop_depth = 0;
    }
    if nb == 0 {
        return (
            Vec::new(),
            DomTree { rpo: Vec::new(), rpo_idx: Vec::new(), idom: Vec::new(), children: Vec::new() },
            Vec::new(),
        );
    }
    let (dom, preds) = DomTree::compute_with_preds(f);
    let mut by_header: FxMap<u32, NaturalLoop> = FxMap::default();
    let mut wl: Vec<BlockId> = Vec::new();

    for &b in &dom.rpo {
        let b_rpo = dom.rpo_idx[b.index()];
        f.blocks[b.index()].for_each_succ(|h| {
            let hi = h.index();
            if hi >= nb || dom.rpo_idx[hi] > b_rpo || !dom.dominates(h, b) {
                return;
            }
            let entry = by_header.entry(h.0).or_insert_with(|| {
                let mut body = FxSet::default();
                body.insert(h.0);
                NaturalLoop { header: h, latches: Vec::new(), body }
            });
            if !entry.latches.contains(&b) {
                entry.latches.push(b);
            }
            if entry.body.insert(b.0) {
                wl.clear();
                wl.push(b);
                while let Some(cur) = wl.pop() {
                    for &p in &preds[cur.index()] {
                        if dom.is_reachable(p) && entry.body.insert(p.0) {
                            wl.push(p);
                        }
                    }
                }
            }
        });
    }

    let mut loops: Vec<NaturalLoop> = by_header.into_values().collect();
    for lp in &loops {
        for &b in &lp.body {
            f.blocks[b as usize].loop_depth = f.blocks[b as usize].loop_depth.saturating_add(1);
        }
    }
    // Process innermost (smallest) loops first; break ties by header id for determinism.
    loops.sort_by_key(|l| (l.body.len(), l.header.0));
    (loops, dom, preds)
}

/// [`run_with_attrs`] and [`finish`].
pub fn run(f: &mut SsaFn, cfg: &OptConfig) -> LoopOptStats {
    let mut stats = run_with_attrs(f, cfg, None);
    stats.changed |= finish(f, cfg);
    stats
}

/// Runs TCE, loop analysis, attr-aware LICM (`READ_ONLY`/`NO_MEM` calls do not block load hoisting), BCE,
/// NEON auto-vectorization, and loop unrolling on `f`.
pub fn run_with_attrs(f: &mut SsaFn, cfg: &OptConfig, attrs: Option<&[FnAttrs]>) -> LoopOptStats {
    run_with_attrs_and_ro(f, cfg, attrs, None)
}

pub(crate) fn run_with_attrs_and_ro(
    f: &mut SsaFn,
    cfg: &OptConfig,
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData<'_>>,
) -> LoopOptStats {
    crate::check::pass(f, "loop_opt", |f| run_with_attrs_pass(f, cfg, attrs, ro_data))
}

fn run_with_attrs_pass(
    f: &mut SsaFn,
    cfg: &OptConfig,
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData<'_>>,
) -> LoopOptStats {
    let mut stats = LoopOptStats::default();
    if f.blocks.is_empty() || f.inst_count() > MAX_LOOP_OPT_INSTS {
        let _ = find_loops(f);
        return stats;
    }

    // 0. General Tail-Call Promotion (`Call` + `Ret` or `Call` + `Jump(empty Ret)` -> `Terminator::TailCall`).
    //    Runs before TCE so multi-arm match self-recursion also feeds directly into `eliminate_tail_recursion`,
    //    and non-self recursive/wrapper calls (`TypeFoldable`, `TypeVisitable`, `solve`, `eval`, `dealloc`) emit
    //    1-insn `b`/`jmp` + frameless leaf prologues across ARM64 & x86_64!
    if cfg.opt_mode >= 1 && promote_tail_calls(f, attrs) > 0 {
        stats.changed = true;
    }

    // 1. Tail-Recursion-to-Loop Elimination (`TCE`).
    if cfg.opt_mode >= 2 {
        let tce = eliminate_tail_recursion(f);
        if tce > 0 {
            stats.tce_applied += tce;
            stats.changed = true;
        }
    }

    // Wave 126: 0-allocation DAG fast-path — if the CFG has no back-edge `u -> v` with `v <= u`,
    // `states`, `rotate`, and `find_loops` are guaranteed no-ops (skips 3× `DomTree + preds + rpo`
    // on ~75–80% of all `rustc` functions!).
    if !crate::has_possible_cycle(f) {
        for b in &mut f.blocks {
            b.loop_depth = 0;
        }
        return stats;
    }

    // Wave 127: `opt_mode` encodes `0=O0, 1=O1, 2=O2, 3=O3, 4=O4, 5=Os, 6=Oz`!
    // Never let `opt_mode >= 2` / `>= 3` trigger code-duplicating / loop-cloning / unrolling passes at `-Os=5`/`-Oz=6`!
    // Wave 133 + 135 (`P2-1`): Skip aggressive `-O3` loop peeling ONLY on instrumented PGO-cold
    // (`0`-execution) functions; under finite call-stack sampling profiles, an unprofiled function
    // may still be hot on another phase (e.g. Stage-2 `-O0 -C debuginfo=2`) and must NOT lose `-O3`!
    let pgo_cold =
        crate::pgo_profile::active_profile().is_some_and(|p| !p.is_sample_based() && p.is_cold_func(&f.name));
    let speed_o2 = matches!(cfg.opt_mode, 2 | 3 | 4);
    let speed_o3 = matches!(cfg.opt_mode, 3 | 4) && !pgo_cold;

    // 2. One copy of the loop per state, where that leaves ordinary loops: above all, the first iteration on its own.
    if speed_o2 {
        let split = check::pass(f, "loop_opt.states", |f| crate::states::run(f, cfg.opt_mode, true));
        stats.changed |= split > 0;
    }

    //    Rotation: the test of a loop at its bottom. A bottom test knows what the body does, and what the body does is
    //    known to happen, so more of it can move out.
    let rotated = speed_o2 && check::pass(f, "loop_opt.rotate", crate::rotate::run) > 0;
    if rotated {
        stats.changed = true;
        crate::sccp::run(f);
    }

    // 3. Discover natural loops and stamp `loop_depth`; LICM (Loop-Invariant Code Motion).
    //    Compute `(loops, dom, preds)` ONCE and thread `LoopCtx` across all sub-passes, only recomputing
    //    when a pass actually modifies the CFG!
    let mut ctx = LoopCtx::compute(f);
    if ctx.loops.is_empty() {
        return stats;
    }
    if cfg.opt_mode >= 1
        && ctx.loops.len() <= MAX_LICM_LOOPS
        && run_licm_with_ctx(f, &mut ctx, attrs, ro_data)
    {
        stats.changed = true;
        // What moved out may have been loaded in the loop's first test already.
        if rotated {
            let empty_dom = DomTree { rpo: Vec::new(), rpo_idx: Vec::new(), idom: Vec::new(), children: Vec::new() };
            let mut mem_cfg = Some((std::mem::replace(&mut ctx.dom, empty_dom), std::mem::take(&mut ctx.preds)));
            let mch = crate::mem_opt::run_with_attrs_and_ro_cached(f, attrs, ro_data, &mut mem_cfg);
            if let Some((d, p)) = mem_cfg
                && d.idom.len() == f.blocks.len()
                && !mch
            {
                ctx.dom = d;
                ctx.preds = p;
            } else {
                ctx.refresh(f);
            }
        }
    }
    if cfg.opt_mode < 2 {
        return stats;
    }

    // 3b. Wave 106 (`#2453` §2): Loop Unswitching — hoists loop-invariant conditional branches out of hot loops
    //     into a single preheader guard (`if inv { L_true } else { L_false }`), unlocking LICM, BCE, & vectorization!
    if speed_o2 && unswitch_loops_with_ctx(f, &mut ctx) > 0 {
        stats.changed = true;
        crate::sccp::run(f);
        ctx.refresh(f);
        if !ctx.loops.is_empty()
            && ctx.loops.len() <= MAX_LICM_LOOPS
            && run_licm_with_ctx(f, &mut ctx, attrs, ro_data)
        {
            if crate::mem_opt::run_with_attrs_and_ro(f, attrs, ro_data) {
                crate::sccp::run(f);
                ctx.refresh(f);
                if !ctx.loops.is_empty() && ctx.loops.len() <= MAX_LICM_LOOPS {
                    let _ = run_licm_with_ctx(f, &mut ctx, attrs, ro_data);
                }
            } else {
                ctx.refresh(f);
            }
        }
    }

    // 3c. Wave 106/107: First-Iteration Loop Peeling (`-O3`/`-O4` only — NEVER `-Os=5`/`-Oz=6`!) — peels iteration 0
    //     when a header Phi transitions from a first-iter constant (`first = true`, `prev = None`) to a steady-state
    //     constant (`false`) or `NonNull` value tested in the loop body, unlocking LICM/vectorization!
    if speed_o3 && peel_loops_with_ctx(f, &mut ctx) > 0 {
        stats.changed = true;
        crate::sccp::run(f);
        ctx.refresh(f);
        if !ctx.loops.is_empty()
            && ctx.loops.len() <= MAX_LICM_LOOPS
            && run_licm_with_ctx(f, &mut ctx, attrs, ro_data)
        {
            crate::mem_opt::run_with_attrs_and_ro(f, attrs, ro_data);
            ctx.refresh(f);
        }
    }

    // 3e. Wave 110: Loop-Invariant Scalar Register Promotion (`LICM::promoteLoopAccessesToScalars`) — promotes
    //     non-aliasing `&mut T` / uncaptured-slot accumulators (`*acc += x`, `if cond { self.hits += 1; }`) out of
    //     innermost loops into pure register `Phi`s BEFORE `vectorize` & `unroll`, breaking store-to-load stalls
    //     and unlocking NEON/SSE2 auto-vectorization of memory-accumulating reductions!
    if cfg.opt_mode >= 2 && promote_loop_scalars_with_ctx(f, &ctx, attrs, ro_data) > 0 {
        stats.changed = true;
        ctx.refresh(f);
    }

    // 4. Bounds checks, overflow checks and comparisons that value ranges decide.
    if decide_with_cfg(f, &ctx.dom, &ctx.preds, &mut stats) {
        ctx.refresh(f);
        if cfg.opt_mode >= 2
            && !ctx.loops.is_empty()
            && ctx.loops.len() <= MAX_LICM_LOOPS
            && run_licm_with_ctx(f, &mut ctx, attrs, ro_data)
        {
            crate::mem_opt::run_with_attrs_and_ro(f, attrs, ro_data);
            ctx.refresh(f);
        }
    }

    // 4b. Wave 108 + Wave 117 (`#2525` / `#2675` §2): Conditional-Block Invariant Load Hoisting (`&target.b/.c/.d`
    //     including `AddImm(target, 8/16/24)` pointers!) + 100%-Sound Strided-Element Conditional Load Hoisting
    //     (peels the single final iteration of counted 16B/32B scan loops so `[elem_ptr + 8/16/24]` hoists cleanly
    //     into `hdr`, unlocking `gvn::fold_eq_chains_to_xor_or` + `2× V128` NEON/SSE2!). Runs AFTER `decide` so
    //     bounds-check elimination has already removed `panic_bounds_check` and merged `hdr + body`!
    if cfg.opt_mode >= 2 && hoist_cond_inv_loads_with_ctx(f, &mut ctx, attrs, ro_data) > 0 {
        stats.changed = true;
        crate::sccp::run(f);
        ctx.refresh(f);
    }
    if speed_o2 && hoist_cond_strided_elem_loads_with_ctx(f, &mut ctx) > 0 {
        stats.changed = true;
        crate::sccp::run(f);
        decide(f, &mut stats);
        // Wave 120 (#B, `#2852` §3): Immediately fold all 4 fields (`a, b, c, d`) of counted 16B/32B
        // struct-eq loops into `2× V128` (`VecLoad + VecXor + VecOr + VecAnyTrue`) and hoist invariant
        // `VecInsert` target vectors out of the loop BEFORE `vectorize::run` (eliminating 8× `uzp` AoS transpose!).
        if crate::gvn::fold_eq_chains_and_v128(f) {
            ctx.refresh(f);
            if !ctx.loops.is_empty() && ctx.loops.len() <= MAX_LICM_LOOPS {
                run_licm_with_ctx(f, &mut ctx, attrs, ro_data);
            }
        }
        ctx.refresh(f);
    }

    // 4c. Wave 119 (#C): Dominating `i < len` loop bounds-check elimination (also handles large functions with
    //     `> 64` loops where `ranges.rs` skips loop facts, bottom-tested `i + 1 != len` loops, and `min(len, n)`!).
    if cfg.opt_mode >= 2 && !ctx.loops.is_empty() {
        let dom_bce = elim_dom_loop_bounds_checks_with_ctx(f, &ctx);
        if dom_bce > 0 {
            stats.bce_removed += dom_bce;
            stats.changed = true;
            crate::sccp::simplify_cfg(f);
            ctx.refresh(f);
        }
    }

    // 4d. Wave 127 (`#3159` / `#3160`): Masked-index loop BCE multiversion guard (`(x & mask) <= mask < slice_len`).
    //     Hoists loop-invariant `mask < slice_len` guards out of compact hot loops (outermost-first when invariant
    //     across nested loops, e.g. `swisstable_probe` `ctrl[pos]` where `mask = keys.len() - 1` and `ctrl.len()`
    //     is an independent slice param), eliminating inner-loop `panic_bounds_check` on BOTH ARM64 & x86_64!
    if speed_o2 && !ctx.loops.is_empty() {
        let masked_bce = version_masked_loop_bce_with_ctx(f, &mut ctx);
        if masked_bce > 0 {
            stats.bce_removed += masked_bce;
            stats.changed = true;
            ctx.refresh(f);
            if !ctx.loops.is_empty()
                && ctx.loops.len() <= MAX_LICM_LOOPS
                && run_licm_with_ctx(f, &mut ctx, attrs, ro_data)
            {
                crate::mem_opt::run_with_attrs_and_ro(f, attrs, ro_data);
                let _ = find_loops(f);
            }
        }
    }

    // 5. Vectorization (`-O2`/`-O3`/`-O4`), of loops that are innermost once bits are counted without one.
    let mut cfg_dirty_after_loops = false;
    if cfg.vectorize {
        if check::pass(f, "loop_opt.bits", |f| crate::idiom::run(f, cfg.target)) > 0 {
            crate::sccp::simplify_cfg(f);
            stats.changed = true;
            cfg_dirty_after_loops = true;
        }
        let feats = crate::FnFeatures::scan(f);
        let n = crate::vectorize::run_with_features(f, cfg, feats);
        stats.vectorized_loops += n;
        if n > 0 {
            stats.changed = true;
            cfg_dirty_after_loops = true;
        }
    }

    // 6. Loops with a small, known number of iterations, from the inside out (`-O2`/`-O3`/`-O4` only).
    if speed_o2 {
        for _ in 0..3 {
            let feats = crate::FnFeatures::scan(f);
            let n = check::pass(f, "loop_opt.unroll", |f| crate::unroll::full_with_features(f, cfg.opt_mode, feats));
            if n == 0 {
                break;
            }
            stats.unrolled += n;
            stats.changed = true;
            cfg_dirty_after_loops = true;
            crate::sccp::run(f);
        }
    }

    // Recompute final `Block::loop_depth` for `regalloc` only if passes 5–6 altered the CFG.
    if cfg_dirty_after_loops {
        let _ = find_loops(f);
    }
    stats
}

/// What is done to loops once, after the last round of everything else: it makes them hard to read for the passes above.
pub fn finish(f: &mut SsaFn, cfg: &OptConfig) -> bool {
    if cfg.opt_mode < 2 || f.blocks.is_empty() || f.inst_count() > MAX_LOOP_OPT_INSTS {
        return false;
    }
    if !crate::has_possible_cycle(f) {
        return false;
    }
    let mut stats = LoopOptStats::default();
    // 7. Induction-Variable Strength Reduction (`IVSR`, `-O2`/`-O3`/`-O4`):
    //    Replaces `Mul(iv, K)` with shadow induction variable `s = phi(init * K, s +/- step * K)`.
    let (mut loops, mut dom, mut preds) = find_loops_with_dom_preds(f);
    if loops.is_empty() {
        return false;
    }
    if loops.len() <= MAX_LOOPS {
        let done: FxSet<u32> = f.vec_done.iter().map(|v| v.0).collect();
        let is_done = |b: &Block| !done.is_empty() && b.phis.iter().any(|p| done.contains(&p.dst.0));
        let skip = (0..f.blocks.len() as u32).filter(|&b| is_done(&f.blocks[b as usize])).collect();
        let blocks_before = f.blocks.len();
        stats.changed |= run_ivsr_with_dom(f, &mut loops, &skip, &mut dom);
        if f.blocks.len() != blocks_before {
            preds = f.preds();
        }
    }

    // 8. A few iterations in one (`-O2`/`-O3`/`-O4` only — never bloat `-Os=5`/`-Oz=6`!).
    //    Wave 125 (`#3560 #9` `TyCtxt::mk_args` / `mk_type_list`): Do NOT 4x partially unroll read-only non-vector
    //    serial hash-mix loops (`h = (ror(h, k) ^ elem) * K` / `(h ^ elem) * K` where a loop-carried Phi has a
    //    strictly serial `Mul` + `Xor`/`Ror`/`Shift` recurrence!). On Apple Silicon the 4-5 cycle serial `Mul` chain
    //    already hides the single branch for free, while 4x `group()` unrolling adds +15 setup/remainder insns +
    //    callee-saved register spills on short `len = 1..3` slice hashes!
    let pgo_cold =
        crate::pgo_profile::active_profile().is_some_and(|p| !p.is_sample_based() && p.is_cold_func(&f.name));
    let speed_o2 = matches!(cfg.opt_mode, 2 | 3 | 4) && !pgo_cold;
    let mut cfg_dirty = false;
    if speed_o2 {
        let mut done = std::mem::take(&mut f.vec_done);
        mark_serial_hash_loops_done(f, &loops, &mut done);
        let feats = crate::FnFeatures::scan(f);
        if check::pass(f, "loop_opt.unroll", |f| crate::unroll::partial_with_features(f, cfg.opt_mode, &mut done, feats)) > 0 {
            stats.changed = true;
            cfg_dirty = true;
            crate::sccp::run(f);
        }
        f.vec_done = done;
    }
    stats.changed |= check::pass(f, "loop_opt.sums", crate::sums::run) > 0;
    if cfg_dirty {
        if decide(f, &mut stats) {
            cfg_dirty = true;
        }
    } else if decide_with_cfg(f, &dom, &preds, &mut stats) {
        cfg_dirty = true;
    }

    //    Pointers for accesses that move along together.
    let x64 = cfg.target.is_x86_64();
    if cfg_dirty {
        (loops, dom, _) = find_loops_with_dom_preds(f);
    }
    stats.changed |= check::pass(f, "loop_opt.addresses", |f| crate::lsr::addresses(f, x64)) > 0;

    // 8b. Wave 119 (#C): Pointer Induction-Variable Strength Reduction (`i * stride -> ptr += stride`)
    //     Handles remaining `Add(base: Ptr, Shl/Mul(iv + k, stride))`, `PtrIdx(base, iv, scale)`, and strided
    //     shadow-IV pointer adds (including 4×-unrolled loops, `Call(&arr[i])`, `MemCpy`, `Atomic*`, `Prefetch`,
    //     and single-access loops skipped by `lsr::addresses`), also exposing dead `iv` to `lsr::countdown`!
    //     (`lsr::addresses` never mutates CFG blocks/edges, so `loops` and `Block::loop_depth` remain exact!)
    if !loops.is_empty() && loops.len() <= MAX_LOOPS {
        let empty_skip: FxSet<u32> = FxSet::default();
        stats.changed |= run_ptr_ivsr_with_dom(f, &mut loops, &empty_skip, &mut dom);
    }

    // 9. Countdown Trip-Counter Transform (`-O2`/`-O3`/`-O4`):
    //    Rewrites bottom-tested counted loops whose IV is dead in the body (`iv = phi(init, iv +/- 1);
    //    BrICmp(ULt|UGt|Ne, iv_next, limit)`) into `cnt = phi(trips, cnt - 1); BrICmpImm(Ne, cnt_next, 0)`,
    //    eliminating the loop-end compare (`add + cmp + b.lo` -> `sub + cbnz` / `subs + b.ne`).
    //    (Neither `run_ptr_ivsr` nor `lsr::countdown` mutates CFG blocks/edges, so `loop_depth` stays exact!)
    stats.changed |= check::pass(f, "loop_opt.countdown", crate::lsr::countdown) > 0;

    // 10. One copy of the loop per state, whatever the copies look like together (`-O2`/`-O3`/`-O4` only).
    let split = if speed_o2 {
        check::pass(f, "loop_opt.machines", |f| crate::states::run(f, cfg.opt_mode, false))
    } else {
        0
    };
    stats.changed || split > 0
}

/// Wave 125 (`#3560 #9`): Detects compact read-only non-vector loops whose loop-carried `Phi` forms a strictly
/// serial hash-mix recurrence (`Mul` + `Xor`/`Ror`/`Shl`/`LShr`, e.g. `FxHasher::write_usize` in `TyCtxt::mk_args`
/// / `mk_type_list` hashing `len = 1..3` slices) and appends their header Phis to `done` so `unroll::partial` does
/// not bloat them with a 4× `group()` prologue + remainder epilogue.
fn mark_serial_hash_loops_done(f: &SsaFn, loops: &[NaturalLoop], done: &mut Vec<Val>) {
    let nv = f.val_ty.len();
    if nv == 0 {
        return;
    }
    let mut def_inst: Option<Vec<Option<(u32, usize)>>> = None;
    for lp in loops {
        if lp.body.len() > 4 || lp.latches.len() != 1 {
            continue;
        }
        let hdr = lp.header;
        let hdr_phis = &f.blocks[hdr.index()].phis;
        if hdr_phis.is_empty() || hdr_phis.iter().any(|p| done.contains(&p.dst)) {
            continue;
        }
        let mut pure_scalar_ro = true;
        let mut has_mul = false;
        let mut has_mix = false;
        let mut body_insts = 0usize;
        for &bi in &lp.body {
            let b = &f.blocks[bi as usize];
            body_insts += b.insts.len();
            if body_insts > 24 {
                pure_scalar_ro = false;
                break;
            }
            for inst in &b.insts {
                if inst.may_write_mem()
                    || matches!(
                        *inst,
                        Inst::Call(_)
                            | Inst::VecLoad { .. }
                            | Inst::VecStore { .. }
                            | Inst::VecBin { .. }
                            | Inst::VecUn { .. }
                            | Inst::VecBsl { .. }
                            | Inst::VecTbl { .. }
                            | Inst::VecAnyTrue { .. }
                    )
                {
                    pure_scalar_ro = false;
                    break;
                }
                match *inst {
                    Inst::IntBin { op: IntBinOp::Mul, .. } | Inst::IntBinImm { op: IntBinOp::Mul, .. } => {
                        has_mul = true;
                    }
                    Inst::IntBin {
                        op: IntBinOp::Xor | IntBinOp::Ror | IntBinOp::Shl | IntBinOp::LShr,
                        ..
                    }
                    | Inst::IntBinImm {
                        op: IntBinOp::Xor | IntBinOp::Ror | IntBinOp::Shl | IntBinOp::LShr,
                        ..
                    } => {
                        has_mix = true;
                    }
                    _ => {}
                }
            }
            if !pure_scalar_ro {
                break;
            }
        }
        if !pure_scalar_ro || !has_mul || !has_mix {
            continue;
        }
        let defs = def_inst.get_or_insert_with(|| {
            let mut d = vec![None; nv];
            for (bi, blk) in f.blocks.iter().enumerate() {
                for (ii, inst) in blk.insts.iter().enumerate() {
                    if let Some(dst) = inst.dst() {
                        d[dst.index()] = Some((bi as u32, ii));
                    }
                }
            }
            d
        });
        let latch = lp.latches[0];
        let mut is_serial_hash = false;
        for phi in hdr_phis {
            if !matches!(phi.ty, Ty::I32 | Ty::I64 | Ty::I128) {
                continue;
            }
            let Some(&(_, back_v)) = phi.args.iter().find(|&&(p, _)| p == latch) else {
                continue;
            };
            let mut stk: Vec<(Val, bool, bool, u8)> = vec![(back_v, false, false, 0)];
            let mut visited: [Val; 16] = [Val::INVALID; 16];
            let mut n_vis = 0usize;
            while let Some((cur, seen_mul, seen_mix, depth)) = stk.pop() {
                if cur == phi.dst {
                    if seen_mul && seen_mix {
                        is_serial_hash = true;
                        break;
                    }
                    continue;
                }
                if depth >= 8 || visited[..n_vis].contains(&cur) {
                    continue;
                }
                if n_vis < visited.len() {
                    visited[n_vis] = cur;
                    n_vis += 1;
                }
                let Some((db, di)) = defs[cur.index()] else {
                    continue;
                };
                if !lp.body.contains(&db) {
                    continue;
                }
                let inst = &f.blocks[db as usize].insts[di];
                let (m, x) = match *inst {
                    Inst::IntBin { op: IntBinOp::Mul, .. } | Inst::IntBinImm { op: IntBinOp::Mul, .. } => {
                        (true, seen_mix)
                    }
                    Inst::IntBin {
                        op: IntBinOp::Xor | IntBinOp::Ror | IntBinOp::Shl | IntBinOp::LShr,
                        ..
                    }
                    | Inst::IntBinImm {
                        op: IntBinOp::Xor | IntBinOp::Ror | IntBinOp::Shl | IntBinOp::LShr,
                        ..
                    } => (seen_mul, true),
                    Inst::IntBin { op: IntBinOp::Add | IntBinOp::Sub | IntBinOp::Or | IntBinOp::And, .. }
                    | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub | IntBinOp::Or | IntBinOp::And, .. }
                    | Inst::Copy { .. }
                    | Inst::Bitcast { .. }
                    | Inst::ZExt { .. }
                    | Inst::SExt { .. }
                    | Inst::Trunc { .. } => (seen_mul, seen_mix),
                    _ => continue,
                };
                inst.for_each_use(|u| stk.push((u, m, x, depth + 1)));
            }
            if is_serial_hash {
                break;
            }
        }
        if is_serial_hash {
            done.extend(hdr_phis.iter().map(|p| p.dst));
        }
    }
}

/// Moves computations to where they are needed and removes what value ranges decide. Returns whether blocks changed.
fn decide(f: &mut SsaFn, stats: &mut LoopOptStats) -> bool {
    let (dom, preds) = DomTree::compute_with_preds(f);
    decide_with_cfg(f, &dom, &preds, stats)
}

fn decide_with_cfg(f: &mut SsaFn, dom: &DomTree, preds: &[Vec<BlockId>], stats: &mut LoopOptStats) -> bool {
    stats.changed |= check::pass(f, "loop_opt.sink", |f| crate::sink::run(f, dom, preds));
    let s = check::pass(f, "loop_opt.ranges", |f| crate::ranges::run(f, dom, preds));
    stats.bce_removed += s.branches;
    stats.changed |= s != Default::default();
    s.branches > 0 && { crate::sccp::simplify_cfg(f); true }
}

// ── 0. General Tail-Call Promotion ───────────────────────────────────────────────────────────────────────

/// Promotes eligible tail-position calls (`Call` immediately followed by matching `Ret`, or `Call; Jump(ret_bb)`
/// into an empty shared `Ret` merge block) into `Terminator::TailCall`.
///
/// Soundness invariants (enforced across ARM64 Darwin, ARM64 Linux, and x86_64 Linux):
/// - Zero stack arguments in `ci.args` (`!AbiReg::Stack`), and `ci.lpad.is_none()`.
/// - Zero live stack-slot pointers can outlive `f`'s stack frame: either no live slot in `f` is `escaped`, OR
///   every live escaped slot is proven strictly uncaptured (`compute_uncaptured_slots`, `allow_ro_closure_stores = false`)
///   AND no argument (or indirect callee pointer) of `ci` points into any `MemBase::Slot(_)`.
/// - Every returned `(AbiReg, Ty, Val)` in `Ret` matches an identical `(AbiReg, Ty, Val)` in `ci.rets` (after
///   resolving trailing pure `Copy`s and `ret_bb` Phis); extra unused `ci.rets` values may be discarded safely.
fn promote_tail_calls(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> usize {
    crate::check::pass(f, "loop_opt.tail_calls", |f| promote_tail_calls_pass(f, attrs))
}

fn promote_tail_calls_pass(f: &mut SsaFn, attrs: Option<&[FnAttrs]>) -> usize {
    let nb = f.blocks.len();
    if nb == 0 {
        return 0;
    }
    let has_escaped_live = f.slots.iter().any(|s| !s.dead && s.escaped);

    // Fast O(nb) pre-scan: skip allocating `PtrTable`/`pred_cnt` when no block has a candidate tail call.
    let find_tail_call_idx = |insts: &[Inst]| -> Option<usize> {
        let mut k = insts.len();
        while k > 0 && matches!(insts[k - 1], Inst::Copy { .. }) {
            k -= 1;
        }
        if k > 0
            && let Inst::Call(ref ci) = insts[k - 1]
            && ci.lpad.is_none()
            && !ci.args.iter().any(|&(r, _, _)| matches!(r, AbiReg::Stack { .. }))
        {
            Some(k - 1)
        } else {
            None
        }
    };
    let mut any_cand = false;
    for bi in 0..nb {
        let term_ok = match f.blocks[bi].term {
            Terminator::Ret(_) => true,
            Terminator::Jump(t) => {
                t.index() < nb
                    && t.index() != bi
                    && t != BlockId::ENTRY
                    && f.blocks[t.index()].insts.is_empty()
                    && matches!(f.blocks[t.index()].term, Terminator::Ret(_))
            }
            _ => false,
        };
        if term_ok && find_tail_call_idx(&f.blocks[bi].insts).is_some() {
            any_cand = true;
            break;
        }
    }
    if !any_cand {
        return 0;
    }

    // Wave 126: Path-sensitive escaped-slot capture check!
    // Even if a function has a captured stack slot in a cold `panic!`/`bug!`/`unwrap()` block (passing `&fmt_args`
    // to `panic_fmt`) or a disjoint sibling `match` arm, popping `f`'s stack frame at tail-call block `bi` is 100%
    // sound whenever NO instruction that can publish/capture a `!uncap` slot pointer can reach `bi:call_idx` AND
    // `ci` itself passes no stack-slot pointer!
    let (ptrs_opt, has_cap_ptr, cap_reached_in, inst_captures_cap) = if has_escaped_live {
        let ptrs = PtrTable::build(f);
        let uncap = if attrs.is_some() {
            crate::mem_opt::compute_uncaptured_slots(f, &ptrs, attrs)
        } else {
            vec![false; f.slots.len()]
        };
        let cap_slots: Vec<bool> =
            f.slots.iter().enumerate().map(|(si, s)| !s.dead && s.escaped && !uncap[si]).collect();
        let any_cap_slot = cap_slots.iter().any(|&c| c);
        if !any_cap_slot {
            (Some(ptrs), Vec::new(), Vec::new(), false)
        } else {
            let nv = f.val_ty.len();
            let mut seen_slot_addr = vec![false; f.slots.len()];
            let mut cap_ptr = vec![false; nv];
            for b in &f.blocks {
                for inst in &b.insts {
                    if let Inst::StackAddr { dst, slot, .. } = *inst {
                        let si = slot.index();
                        if si < cap_slots.len() && cap_slots[si] {
                            seen_slot_addr[si] = true;
                            cap_ptr[dst.index()] = true;
                        }
                    }
                }
            }
            // Conservatively bail if any captured live slot has no explicit `StackAddr` (e.g. implicit frame object).
            if cap_slots.iter().enumerate().any(|(si, &c)| c && !seen_slot_addr[si]) {
                return 0;
            }
            // Forward fixpoint taint propagation across all value-transforming instructions & Phis.
            loop {
                let mut changed = false;
                for b in &f.blocks {
                    for phi in &b.phis {
                        if !cap_ptr[phi.dst.index()] && phi.args.iter().any(|&(_, u)| cap_ptr[u.index()]) {
                            cap_ptr[phi.dst.index()] = true;
                            changed = true;
                        }
                    }
                    for inst in &b.insts {
                        if matches!(
                            inst,
                            Inst::Load { .. }
                                | Inst::LoadIdx { .. }
                                | Inst::SlotLoad { .. }
                                | Inst::VecLoad { .. }
                                | Inst::ICmp { .. }
                                | Inst::ICmpImm { .. }
                                | Inst::FCmp { .. }
                                | Inst::Call(_)
                                | Inst::AtomicLoad { .. }
                                | Inst::AtomicRmw { .. }
                                | Inst::AtomicCas { .. }
                        ) {
                            continue;
                        }
                        if let Some(dst) = inst.dst()
                            && !cap_ptr[dst.index()]
                        {
                            let mut any = false;
                            inst.for_each_use(|u| {
                                if cap_ptr[u.index()] {
                                    any = true;
                                }
                            });
                            if any {
                                cap_ptr[dst.index()] = true;
                                changed = true;
                            }
                        }
                    }
                }
                if !changed {
                    break;
                }
            }

            let mut block_cap = vec![false; nb];
            for (bi, b) in f.blocks.iter().enumerate() {
                if b.insts.iter().any(|i| inst_may_capture_slot_ptr(i, &cap_ptr)) {
                    block_cap[bi] = true;
                }
            }
            // Forward reachability: `cap_in[s]` is true iff some block `p` that can reach `s` (along normal or lpad
            // edges) executes a capturing instruction before leaving `p`.
            let mut cap_in = vec![false; nb];
            let mut work: Vec<usize> = (0..nb).filter(|&b| block_cap[b]).collect();
            let mut pushed_out = block_cap;
            while let Some(u) = work.pop() {
                let mut mark_succ = |s: BlockId| {
                    let si = s.index();
                    if si < nb && !cap_in[si] {
                        cap_in[si] = true;
                        if !pushed_out[si] {
                            pushed_out[si] = true;
                            work.push(si);
                        }
                    }
                };
                f.blocks[u].term.for_each_succ(&mut mark_succ);
                for inst in &f.blocks[u].insts {
                    if let Inst::Call(ci) = inst
                        && let Some(lp) = ci.lpad
                    {
                        mark_succ(lp);
                    }
                }
            }
            (Some(ptrs), cap_ptr, cap_in, true)
        }
    } else {
        (None, Vec::new(), Vec::new(), false)
    };

    let mut is_lpad = vec![false; nb];
    let mut pred_cnt = vec![0u32; nb];
    for blk in &f.blocks {
        for inst in &blk.insts {
            if let Inst::Call(ref ci) = *inst
                && let Some(lp) = ci.lpad
                && lp.index() < nb
            {
                is_lpad[lp.index()] = true;
            }
        }
        blk.for_each_succ(|s| {
            if s.index() < nb {
                pred_cnt[s.index()] = pred_cnt[s.index()].saturating_add(1);
            }
        });
    }

    let resolve_trailing_copies = |insts: &[Inst], mut v: Val| -> Val {
        for inst in insts.iter().rev() {
            if let Inst::Copy { dst, src, .. } = *inst
                && dst == v
            {
                v = src;
            }
        }
        v
    };

    let mut promoted = 0usize;
    for bi in 0..nb {
        let Some(call_idx) = find_tail_call_idx(&f.blocks[bi].insts) else {
            continue;
        };
        let Inst::Call(ref ci) = f.blocks[bi].insts[call_idx] else {
            continue;
        };
        if inst_captures_cap {
            if cap_reached_in[bi]
                || f.blocks[bi].insts[..call_idx].iter().any(|i| inst_may_capture_slot_ptr(i, &has_cap_ptr))
            {
                continue;
            }
        }
        if let Some(ref ptrs) = ptrs_opt {
            let val_is_slot = |v: Val| {
                matches!(ptrs.loc_of_ptr(v, 0, 1).base, MemBase::Slot(_))
                    || has_cap_ptr.get(v.index()).copied().unwrap_or(false)
            };
            let arg_uses_slot = ci.args.iter().any(|&(_, _, v)| val_is_slot(v));
            let target_uses_slot = match ci.target {
                CallTarget::Indirect(v) => val_is_slot(v),
                _ => false,
            };
            if arg_uses_slot || target_uses_slot {
                continue;
            }
        }

        let trailing = &f.blocks[bi].insts[call_idx + 1..];
        let matched_ret_bb: Option<Option<BlockId>> = match &f.blocks[bi].term {
            Terminator::Ret(ret_vals) => {
                let ok = ret_vals.iter().all(|&(r_reg, r_ty, r_val)| {
                    let eff = resolve_trailing_copies(trailing, r_val);
                    ci.rets.iter().any(|&(cr, ct, cv)| cr == r_reg && ct == r_ty && cv == eff)
                });
                ok.then_some(None)
            }
            Terminator::Jump(ret_bb) => {
                let ri = ret_bb.index();
                if ri < nb
                    && ri != bi
                    && *ret_bb != BlockId::ENTRY
                    && !is_lpad[ri]
                    && f.blocks[ri].insts.is_empty()
                    && let Terminator::Ret(ref ret_vals) = f.blocks[ri].term
                {
                    let b_id = BlockId(bi as u32);
                    let phis = &f.blocks[ri].phis;
                    let ok = ret_vals.iter().all(|&(r_reg, r_ty, r_val)| {
                        let in_v = if let Some(phi) = phis.iter().find(|p| p.dst == r_val) {
                            if phi.ty != r_ty {
                                return false;
                            }
                            let Some(&(_, v)) = phi.args.iter().find(|&&(p, _)| p == b_id) else {
                                return false;
                            };
                            v
                        } else if pred_cnt[ri] == 1 {
                            r_val
                        } else {
                            return false;
                        };
                        let eff = resolve_trailing_copies(trailing, in_v);
                        ci.rets.iter().any(|&(cr, ct, cv)| cr == r_reg && ct == r_ty && cv == eff)
                    });
                    ok.then_some(Some(*ret_bb))
                } else {
                    None
                }
            }
            _ => None,
        };

        let Some(ret_bb_opt) = matched_ret_bb else {
            continue;
        };
        f.blocks[bi].insts.truncate(call_idx + 1);
        let Some(Inst::Call(ci)) = f.blocks[bi].insts.pop() else {
            unreachable!()
        };
        f.blocks[bi].term = Terminator::TailCall { target: ci.target, args: ci.args };
        if let Some(ret_bb) = ret_bb_opt {
            let ri = ret_bb.index();
            let b_id = BlockId(bi as u32);
            pred_cnt[ri] = pred_cnt[ri].saturating_sub(1);
            if pred_cnt[ri] == 0 {
                f.blocks[ri].phis.clear();
                f.blocks[ri].term = Terminator::Unreachable;
            } else {
                for phi in &mut f.blocks[ri].phis {
                    phi.args.retain(|&(p, _)| p != b_id);
                }
            }
        }
        promoted += 1;
    }
    promoted
}

/// Returns `true` if `inst` may publish/capture a value tainted by a possibly-captured stack slot (`cap_ptr`).
fn inst_may_capture_slot_ptr(inst: &Inst, cap_ptr: &[bool]) -> bool {
    match *inst {
        Inst::StackAddr { .. }
        | Inst::Param { .. }
        | Inst::ParamAddr { .. }
        | Inst::Const { .. }
        | Inst::Const128 { .. }
        | Inst::GlobalAddr { .. }
        | Inst::Copy { .. }
        | Inst::Bitcast { .. }
        | Inst::ZExt { .. }
        | Inst::SExt { .. }
        | Inst::Trunc { .. }
        | Inst::PtrIdx { .. }
        | Inst::IntBin { .. }
        | Inst::IntBinImm { .. }
        | Inst::IntUn { .. }
        | Inst::IntOvf { .. }
        | Inst::Select { .. }
        | Inst::ICmp { .. }
        | Inst::ICmpImm { .. }
        | Inst::FCmp { .. }
        | Inst::Load { .. }
        | Inst::LoadIdx { .. }
        | Inst::SlotLoad { .. }
        | Inst::VecLoad { .. }
        | Inst::Prefetch { .. }
        | Inst::VecConst { .. }
        | Inst::VecSplat { .. }
        | Inst::VecInsert { .. }
        | Inst::VecExtract { .. }
        | Inst::VecBin { .. }
        | Inst::VecUn { .. }
        | Inst::VecBsl { .. }
        | Inst::VecTbl { .. }
        | Inst::VecAnyTrue { .. } => false,
        // Writing a non-slot-pointer value INTO a stack slot only initializes the slot; storing a slot pointer
        // into memory/another slot publishes it!
        Inst::Store { val, .. }
        | Inst::StoreIdx { val, .. }
        | Inst::SlotStore { val, .. }
        | Inst::VecStore { val, .. } => cap_ptr[val.index()],
        // Calls, MemCpy, Atomics, and any other side-effecting ops conservatively capture any `cap_ptr` operand.
        _ => {
            let mut any = false;
            inst.for_each_use(|u| {
                if cap_ptr[u.index()] {
                    any = true;
                }
            });
            any
        }
    }
}

// ── 1. Tail-Recursion-to-Loop Elimination (TCE) ──────────────────────────────────────────────────────────

fn eliminate_tail_recursion(f: &mut SsaFn) -> usize {
    crate::check::pass(f, "loop_opt.tail_recursion", eliminate_tail_recursion_pass)
}

fn eliminate_tail_recursion_pass(f: &mut SsaFn) -> usize {
    if f.blocks.is_empty() || !f.blocks[0].phis.is_empty() {
        return 0;
    }
    if f.blocks[0].insts.iter().any(|i| matches!(i, Inst::ParamAddr { .. })) {
        return 0;
    }
    // Wave 126: Already-promoted `Terminator::TailCall`s are proven frame-safe (even when dead or cold-panic
    // escaped slots exist in `f`!); only gate direct `Call + Ret` fallback upgrades on `!has_live_escaped`.
    let has_live_escaped = f.slots.iter().any(|s| !s.dead && s.escaped);

    let fid = f.func_id;
    let params = f.params.clone();
    if params.iter().any(|&(r, _, _)| matches!(r, crate::ir::AbiReg::Stack { .. })) {
        return 0;
    }

    // First upgrade direct self-call immediately followed by matching `Ret` into `Terminator::TailCall`
    // (when `lpad.is_none()` and no stack slots could be live across the tail call).
    let mut tail_blocks: Vec<BlockId> = Vec::new();
    for bi in 0..f.blocks.len() {
        match &f.blocks[bi].term {
            Terminator::TailCall { target: CallTarget::Direct(t), args }
                if *t == fid && args_match_params(args, &params) =>
            {
                tail_blocks.push(BlockId(bi as u32));
            }
            Terminator::Ret(ret_vals) if !has_live_escaped => {
                if let Some(Inst::Call(ci)) = f.blocks[bi].insts.last()
                    && ci.target == CallTarget::Direct(fid)
                    && ci.lpad.is_none()
                    && args_match_params(&ci.args, &params)
                    && ci.rets == *ret_vals
                {
                    let Some(Inst::Call(ci)) = f.blocks[bi].insts.pop() else { unreachable!() };
                    f.blocks[bi].term = Terminator::TailCall { target: ci.target, args: ci.args };
                    tail_blocks.push(BlockId(bi as u32));
                }
            }
            _ => {}
        }
    }

    if tail_blocks.is_empty() {
        return 0;
    }

    // Split entry block `b0` into `prologue` (Params + StackAddr/ParamAddr only) -> `Jump(loop_hdr)`.
    let loop_hdr = f.new_block();
    let old_b0_insts = std::mem::take(&mut f.blocks[0].insts);
    let old_b0_term = std::mem::replace(&mut f.blocks[0].term, Terminator::Jump(loop_hdr));
    let mut prologue = Vec::new();
    let mut body0 = Vec::new();
    for inst in old_b0_insts {
        if matches!(inst, Inst::Param { .. } | Inst::StackAddr { .. } | Inst::ParamAddr { .. }) {
            prologue.push(inst);
        } else {
            body0.push(inst);
        }
    }
    f.blocks[0].insts = prologue;
    f.blocks[loop_hdr.index()].insts = body0;
    f.blocks[loop_hdr.index()].term = old_b0_term;

    // Update any Phi in existing blocks that referenced `b0` as predecessor to now reference `loop_hdr`.
    for bi in 1..f.blocks.len() {
        if bi == loop_hdr.index() {
            continue;
        }
        for phi in &mut f.blocks[bi].phis {
            for (p, _) in &mut phi.args {
                if *p == BlockId::ENTRY {
                    *p = loop_hdr;
                }
            }
        }
    }

    // If `b0` itself was a tail-call block, its tail call moved into `loop_hdr`.
    for tb in &mut tail_blocks {
        if *tb == BlockId::ENTRY {
            *tb = loop_hdr;
        }
    }

    // Create loop-header Phis for each parameter.
    let mut repl: Vec<Val> = (0..f.val_ty.len() as u32).map(Val).collect();
    let mut param_phis: Vec<(Val, Phi)> = Vec::with_capacity(params.len());
    for &(_, pty, pval) in &params {
        let phi_v = f.new_val(pty);
        repl.push(phi_v);
        repl[pval.index()] = phi_v;
        param_phis.push((pval, Phi { dst: phi_v, ty: pty, args: vec![(BlockId::ENTRY, pval)] }));
    }

    // Rewrite every self-tail-call block to jump to `loop_hdr` and feed its args into `param_phis`.
    let count = tail_blocks.len();
    for tb in tail_blocks {
        let Terminator::TailCall { args, .. } =
            std::mem::replace(&mut f.blocks[tb.index()].term, Terminator::Jump(loop_hdr))
        else {
            unreachable!()
        };
        for (pi, &(_, _, arg_v)) in args.iter().enumerate() {
            let mapped = if repl[arg_v.index()] != arg_v { repl[arg_v.index()] } else { arg_v };
            param_phis[pi].1.args.push((tb, mapped));
        }
    }

    // Remap all uses of original param values outside `b0` (i.e. in `1..blocks.len()`) to the Phi values.
    for bi in 1..f.blocks.len() {
        for phi in &mut f.blocks[bi].phis {
            for (_, v) in &mut phi.args {
                let r = repl[v.index()];
                if r != *v {
                    *v = r;
                }
            }
        }
        for inst in &mut f.blocks[bi].insts {
            inst.remap_uses(|v| {
                let r = repl[v.index()];
                if r != *v {
                    *v = r;
                }
            });
        }
        f.blocks[bi].term.remap_uses(|v| {
            let r = repl[v.index()];
            if r != *v {
                *v = r;
            }
        });
    }

    f.blocks[loop_hdr.index()].phis = param_phis.into_iter().map(|(_, p)| p).collect();
    count
}

fn args_match_params(args: &[(crate::ir::AbiReg, Ty, Val)], params: &[(crate::ir::AbiReg, Ty, Val)]) -> bool {
    args.len() == params.len()
        && args.iter().zip(params.iter()).all(|(&(ar, at, _), &(pr, pt, _))| ar == pr && at == pt)
}

// ── 2. LICM (Loop-Invariant Code Motion) ─────────────────────────────────────────────────────────────────

/// Finds or creates a dedicated preheader block for `lp` (single outside predecessor jumping unconditionally
/// to `lp.header`). Returns `None` if `lp.header == ENTRY` or if any outside predecessor reaches `header` via `lpad`.
fn ensure_preheader(f: &mut SsaFn, lp: &NaturalLoop) -> Option<BlockId> {
    if lp.header == BlockId::ENTRY {
        return None;
    }
    let preds = f.preds();
    let outside: Vec<BlockId> = preds[lp.header.index()]
        .iter()
        .copied()
        .filter(|p| !lp.body.contains(&p.0))
        .collect();
    if outside.is_empty() {
        return None;
    }
    // Check if any outside predecessor reaches `header` via a `Call::lpad` edge.
    for &p in &outside {
        for inst in &f.blocks[p.index()].insts {
            if let Inst::Call(ci) = inst
                && ci.lpad == Some(lp.header)
            {
                return None;
            }
        }
    }
    // Reuse existing single outside predecessor if it already ends in `Jump(header)` with no other succs.
    if outside.len() == 1 {
        let p = outside[0];
        if matches!(f.blocks[p.index()].term, Terminator::Jump(t) if t == lp.header) {
            let mut has_lpad = false;
            for inst in &f.blocks[p.index()].insts {
                if let Inst::Call(ci) = inst
                    && ci.lpad.is_some()
                {
                    has_lpad = true;
                }
            }
            if !has_lpad {
                return Some(p);
            }
        }
    }
    // Create a fresh preheader block `pre` and redirect all outside predecessors to `pre`.
    let pre = f.new_block();
    f.blocks[pre.index()].term = Terminator::Jump(lp.header);
    for &p in &outside {
        f.blocks[p.index()].term.remap_succs(|s| {
            if *s == lp.header {
                *s = pre;
            }
        });
    }
    // Split `header`'s Phis: outside incoming edges move to a Phi in `pre` (or single value if identical).
    let old_phis = std::mem::take(&mut f.blocks[lp.header.index()].phis);
    let mut new_hdr_phis = Vec::with_capacity(old_phis.len());
    for phi in old_phis {
        let mut in_args = Vec::new();
        let mut out_args = Vec::new();
        for (p, v) in phi.args {
            if lp.body.contains(&p.0) {
                in_args.push((p, v));
            } else {
                out_args.push((p, v));
            }
        }
        let pre_val = if out_args.is_empty() {
            continue;
        } else if out_args.iter().all(|&(_, v)| v == out_args[0].1) {
            out_args[0].1
        } else {
            let pv = f.new_val(phi.ty);
            f.blocks[pre.index()].phis.push(Phi { dst: pv, ty: phi.ty, args: out_args });
            pv
        };
        in_args.push((pre, pre_val));
        new_hdr_phis.push(Phi { dst: phi.dst, ty: phi.ty, args: in_args });
    }
    f.blocks[lp.header.index()].phis = new_hdr_phis;
    Some(pre)
}

fn is_licm_pure(inst: &Inst) -> bool {
    match *inst {
        Inst::Const { .. }
        | Inst::StackAddr { .. }
        | Inst::GlobalAddr { .. }
        | Inst::ParamAddr { .. }
        | Inst::Copy { .. }
        | Inst::IntUn { .. }
        | Inst::FltBin { .. }
        | Inst::FltUn { .. }
        | Inst::MAdd { .. }
        | Inst::ICmp { .. }
        | Inst::ICmpImm { .. }
        | Inst::FCmp { .. }
        | Inst::Select { .. }
        | Inst::ZExt { .. }
        | Inst::SExt { .. }
        | Inst::Trunc { .. }
        | Inst::IntToFlt { .. }
        | Inst::FltToInt { .. }
        | Inst::FpExt { .. }
        | Inst::FpTrunc { .. }
        | Inst::Bitcast { .. }
        | Inst::PtrIdx { .. }
        | Inst::VecSplat { .. }
        | Inst::VecInsert { .. }
        | Inst::VecLow { .. }
        | Inst::VecConst { .. } => true,
        Inst::IntBin { op, .. } => !matches!(op, IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem),
        Inst::IntBinImm { ty, op, imm, .. } => !op.may_trap_by(ty, imm),
        _ => false,
    }
}

/// Standalone LICM pass for post-SLP (`vectorize::run_straight`) cleanup in `lib.rs` (hoists newly emitted
/// loop-invariant `VecSplat`/`VecConst`/`VecInsert` constants out of SwissTable probe & SIMD loops!).
pub(crate) fn licm_only(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData<'_>>,
) -> bool {
    if f.blocks.len() < 2 || f.inst_count() > MAX_LOOP_OPT_INSTS {
        return false;
    }
    let mut ctx = LoopCtx::compute(f);
    if ctx.loops.is_empty() || ctx.loops.len() > MAX_LICM_LOOPS {
        return false;
    }
    run_licm_with_ctx(f, &mut ctx, attrs, ro_data)
}

#[cfg(test)]
fn run_licm(f: &mut SsaFn, loops: &mut [NaturalLoop], attrs: Option<&[FnAttrs]>) -> bool {
    run_licm_with_ro(f, loops, attrs, None)
}

#[cfg(test)]
fn run_licm_with_ro(
    f: &mut SsaFn,
    _loops: &mut [NaturalLoop],
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData<'_>>,
) -> bool {
    let mut ctx = LoopCtx::compute(f);
    run_licm_with_ctx(f, &mut ctx, attrs, ro_data)
}

#[cfg(test)]
fn unswitch_loops(f: &mut SsaFn, _initial_loops: &[NaturalLoop]) -> usize {
    let mut ctx = LoopCtx::compute(f);
    unswitch_loops_with_ctx(f, &mut ctx)
}

#[cfg(test)]
fn peel_loops(f: &mut SsaFn, _loops: &[NaturalLoop]) -> usize {
    let mut ctx = LoopCtx::compute(f);
    peel_loops_with_ctx(f, &mut ctx)
}

#[cfg(test)]
fn promote_loop_scalars(
    f: &mut SsaFn,
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData<'_>>,
) -> usize {
    let ctx = LoopCtx::compute(f);
    promote_loop_scalars_with_ctx(f, &ctx, attrs, ro_data)
}

#[cfg(test)]
fn elim_dom_loop_bounds_checks(f: &mut SsaFn, _loops: &[NaturalLoop]) -> usize {
    let ctx = LoopCtx::compute(f);
    elim_dom_loop_bounds_checks_with_ctx(f, &ctx)
}

#[cfg(test)]
fn version_masked_loop_bce(f: &mut SsaFn, _initial_loops: &[NaturalLoop]) -> usize {
    let mut ctx = LoopCtx::compute(f);
    version_masked_loop_bce_with_ctx(f, &mut ctx)
}

#[cfg(test)]
fn run_ptr_ivsr(f: &mut SsaFn, loops: &mut [NaturalLoop], skip_headers: &FxSet<u32>) -> bool {
    let mut dom = DomTree::compute(f);
    run_ptr_ivsr_with_dom(f, loops, skip_headers, &mut dom)
}

fn run_licm_with_ctx(
    f: &mut SsaFn,
    ctx: &mut LoopCtx,
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData<'_>>,
) -> bool {
    crate::check::pass(f, "loop_opt.licm", |f| run_licm_pass(f, ctx, attrs, ro_data))
}

/// Wave 106 (`#2453` §2): True Loop Unswitching using `crate::clone::{clone_blocks, edge_removed, definitions, repair}`.
/// Hoists loop-invariant internal branches (`BrIf` / `BrICmpImm` / `BrICmp` whose operands strictly dominate the loop
/// header and whose `then_bb`/`else_bb` both lie in the loop) into a single preheader guard selecting between two
/// specialized dead-branch-folded loop copies (`L_true` and `L_false`).
fn unswitch_loops_with_ctx(f: &mut SsaFn, ctx: &mut LoopCtx) -> usize {
    const MAX_SCAN_UNSWITCH_BLOCKS: usize = 32;
    if ctx.loops.is_empty() || f.blocks.len() > 256 {
        return 0;
    }
    let has_cand = ctx.loops.iter().any(|lp| {
        lp.header != BlockId::ENTRY
            && lp.body.len() <= MAX_SCAN_UNSWITCH_BLOCKS
            && lp.body.iter().any(|&bi| {
                matches!(
                    f.blocks[bi as usize].term,
                    Terminator::BrIf { .. } | Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. }
                )
            })
    });
    if !has_cand {
        return 0;
    }
    crate::check::pass(f, "loop_opt.unswitch", |f| unswitch_loops_pass(f, ctx))
}

fn unswitch_loops_pass(f: &mut SsaFn, ctx: &mut LoopCtx) -> usize {
    const MAX_UNSWITCHES_PER_FN: usize = 4;
    const MAX_UNSWITCH_BLOCKS: usize = 12;
    const MAX_UNSWITCH_INSTS: usize = 56;
    // Wave 123: Exact net-duplicated-cost unswitching!
    // When an invariant branch inside a loop splits into a trivial bypass (`if map.is_empty() { continue; }`) OR
    // two disjoint subgraphs (`if cond { probe_a } else { probe_b }`, as in `hashbrown::lookup_loop`!), `simplify_cfg`
    // immediately deletes each dead half in its clone. Measuring ONLY the net duplicated blocks/insts (blocks
    // reachable from BOTH arms or before `br_bb`) eliminates loop-invariant branches, critical-edge trampolines,
    // and unlocks `run_licm_with_ctx` hoisting with ZERO body bloat!
    const MAX_SCAN_UNSWITCH_BLOCKS: usize = 32;
    const MAX_SCAN_UNSWITCH_INSTS: usize = 240;

    let mut unswitched = 0usize;
    for iter in 0..MAX_UNSWITCHES_PER_FN {
        if f.blocks.len() > 256 {
            break;
        }
        if iter > 0 {
            ctx.refresh(f);
        }
        if ctx.loops.is_empty() {
            break;
        }
        let loops = &ctx.loops;
        let dom = &ctx.dom;
        let preds = &ctx.preds;
        let nv = f.val_ty.len();
        let mut def_block: Vec<Option<BlockId>> = vec![None; nv];
        let mut is_lpad = vec![false; f.blocks.len()];
        for (bi, blk) in f.blocks.iter().enumerate() {
            let bid = BlockId(bi as u32);
            for phi in &blk.phis {
                def_block[phi.dst.index()] = Some(bid);
            }
            for inst in &blk.insts {
                inst.for_each_def(|d| def_block[d.index()] = Some(bid));
                if let Inst::Call(ci) = inst
                    && let Some(lp) = ci.lpad
                {
                    is_lpad[lp.index()] = true;
                }
            }
        }

        let mut cand: Option<(BlockId, Vec<BlockId>, BlockId, Terminator, BlockId, BlockId, Vec<BlockId>)> = None;
        for lp in loops {
            let hdr = lp.header;
            if hdr == BlockId::ENTRY
                || f.blocks[hdr.index()].is_cold
                || is_lpad[hdr.index()]
                || !dom.is_reachable(hdr)
                || lp.body.len() > MAX_SCAN_UNSWITCH_BLOCKS
                || lp.body.len() < 2
            {
                continue;
            }
            let mut total_insts = 0usize;
            let mut bad = false;
            for &bi in &lp.body {
                let b = &f.blocks[bi as usize];
                total_insts += b.insts.len() + b.phis.len();
                if total_insts > MAX_SCAN_UNSWITCH_INSTS || matches!(b.term, Terminator::Switch { .. }) {
                    bad = true;
                    break;
                }
                if b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some())) {
                    bad = true;
                    break;
                }
            }
            if bad {
                continue;
            }
            let needs_net_cost = lp.body.len() > MAX_UNSWITCH_BLOCKS || total_insts > MAX_UNSWITCH_INSTS;
            let pre_preds: Vec<BlockId> = preds[hdr.index()]
                .iter()
                .copied()
                .filter(|p| !lp.body.contains(&p.0) && dom.is_reachable(*p))
                .collect();
            if pre_preds.is_empty() {
                continue;
            }
            let is_inv = |v: Val| -> bool {
                v.is_valid()
                    && def_block[v.index()].is_some_and(|db| {
                        db != hdr && !lp.body.contains(&db.0) && dom.dominates(db, hdr)
                    })
            };
            let mut body_blocks: Vec<BlockId> = lp.body.iter().map(|&b| BlockId(b)).collect();
            body_blocks.sort_unstable_by_key(|b| b.0);
            if let Some(pos) = body_blocks.iter().position(|&b| b == hdr) {
                body_blocks.swap(0, pos);
            }
            // Computes exact net duplicated `(blocks, insts)` after `simplify_cfg` drops each clone's unreachable half:
            //   `reach_mask[idx]` bit 0 = reachable in `then` clone (`br_bb -> then_bb`),
            //   `reach_mask[idx]` bit 1 = reachable in `else` clone (`br_bb -> else_bb`).
            // Only blocks with `reach_mask == 3` survive in BOTH clones (net added code size!).
            let net_dup_cost = |br_bb: BlockId, then_bb: BlockId, else_bb: BlockId| -> (usize, usize) {
                let nb = body_blocks.len();
                let mut mask = [0u8; MAX_SCAN_UNSWITCH_BLOCKS];
                let pos_of = |b: BlockId| -> Option<usize> { body_blocks.iter().position(|&x| x == b) };
                let mut stack = [0usize; MAX_SCAN_UNSWITCH_BLOCKS];
                for (bit, forced_target) in [(1u8, then_bb), (2u8, else_bb)] {
                    mask[0] |= bit;
                    let mut sp = 1usize;
                    stack[0] = 0;
                    while sp > 0 {
                        sp -= 1;
                        let cur_b = body_blocks[stack[sp]];
                        if cur_b == br_bb {
                            if let Some(ni) = pos_of(forced_target)
                                && (mask[ni] & bit) == 0
                            {
                                mask[ni] |= bit;
                                stack[sp] = ni;
                                sp += 1;
                            }
                        } else {
                            f.blocks[cur_b.index()].term.for_each_succ(|s| {
                                if let Some(ni) = pos_of(s)
                                    && (mask[ni] & bit) == 0
                                {
                                    mask[ni] |= bit;
                                    stack[sp] = ni;
                                    sp += 1;
                                }
                            });
                        }
                    }
                }
                let mut dup_blocks = 0usize;
                let mut dup_insts = 0usize;
                for i in 0..nb {
                    if mask[i] == 3 {
                        let b = &f.blocks[body_blocks[i].index()];
                        dup_blocks += 1;
                        dup_insts += b.insts.len() + b.phis.len();
                    }
                }
                (dup_blocks, dup_insts)
            };
            for &bb in &body_blocks {
                let term = f.blocks[bb.index()].term.clone();
                let found = match term {
                    Terminator::BrIf { cond, then_bb, else_bb }
                        if then_bb != else_bb
                            && lp.body.contains(&then_bb.0)
                            && lp.body.contains(&else_bb.0)
                            && is_inv(cond) =>
                    {
                        Some((then_bb, else_bb))
                    }
                    Terminator::BrICmpImm { lhs, then_bb, else_bb, .. }
                        if then_bb != else_bb
                            && lp.body.contains(&then_bb.0)
                            && lp.body.contains(&else_bb.0)
                            && is_inv(lhs) =>
                    {
                        Some((then_bb, else_bb))
                    }
                    Terminator::BrICmp { lhs, rhs, then_bb, else_bb, .. }
                        if then_bb != else_bb
                            && lp.body.contains(&then_bb.0)
                            && lp.body.contains(&else_bb.0)
                            && is_inv(lhs)
                            && is_inv(rhs) =>
                    {
                        Some((then_bb, else_bb))
                    }
                    _ => None,
                };
                if let Some((then_bb, else_bb)) = found {
                    if needs_net_cost {
                        let (dup_b, dup_i) = net_dup_cost(bb, then_bb, else_bb);
                        if dup_b > MAX_UNSWITCH_BLOCKS || dup_i > MAX_UNSWITCH_INSTS {
                            continue;
                        }
                    }
                    cand = Some((hdr, body_blocks, bb, term, then_bb, else_bb, pre_preds));
                    break;
                }
            }
            if cand.is_some() {
                break;
            }
        }

        let Some((hdr, body_blocks, br_bb, inv_term, then_bb, else_bb, pre_preds)) = cand else {
            break;
        };

        let guard_bb = f.new_block();
        f.blocks[guard_bb.index()].loop_depth = f.blocks[hdr.index()].loop_depth.saturating_sub(1);
        f.blocks[guard_bb.index()].is_cold = f.blocks[hdr.index()].is_cold;

        let cl = crate::clone::clone_blocks(f, &body_blocks);
        let hdr_false = cl.block(hdr);

        // Redirect all outside predecessors from `hdr` to `guard_bb`.
        for &p in &pre_preds {
            f.blocks[p.index()].term.remap_succs(|s| {
                if *s == hdr {
                    *s = guard_bb;
                }
            });
        }

        // Thread `hdr`'s outside-loop Phi inputs through `guard_bb` into BOTH `hdr` and `hdr_false`!
        let n_phis = f.blocks[hdr.index()].phis.len();
        for pi in 0..n_phis {
            let ty = f.blocks[hdr.index()].phis[pi].ty;
            let mut outside_args: Vec<(BlockId, Val)> = Vec::new();
            f.blocks[hdr.index()].phis[pi].args.retain(|&(pr, v)| {
                if pre_preds.contains(&pr) {
                    outside_args.push((pr, v));
                    false
                } else {
                    true
                }
            });
            let incoming_v = if outside_args.len() == 1 {
                outside_args[0].1
            } else {
                let gv = f.new_val(ty);
                f.blocks[guard_bb.index()].phis.push(Phi { dst: gv, ty, args: outside_args });
                gv
            };
            f.blocks[hdr.index()].phis[pi].args.push((guard_bb, incoming_v));
            f.blocks[hdr_false.index()].phis[pi].args.push((guard_bb, incoming_v));
        }

        // Install the loop-invariant guard terminator on `guard_bb`.
        f.blocks[guard_bb.index()].term = match inv_term {
            Terminator::BrIf { cond, .. } => Terminator::BrIf { cond, then_bb: hdr, else_bb: hdr_false },
            Terminator::BrICmpImm { ty, op, lhs, imm, .. } => {
                Terminator::BrICmpImm { ty, op, lhs, imm, then_bb: hdr, else_bb: hdr_false }
            }
            Terminator::BrICmp { ty, op, lhs, rhs, .. } => {
                Terminator::BrICmp { ty, op, lhs, rhs, then_bb: hdr, else_bb: hdr_false }
            }
            _ => unreachable!(),
        };

        // Fold the invariant branch in both specialized loops!
        f.blocks[br_bb.index()].term = Terminator::Jump(then_bb);
        crate::clone::edge_removed(f, br_bb, else_bb);
        let br_false = cl.block(br_bb);
        f.blocks[br_false.index()].term = Terminator::Jump(cl.block(else_bb));
        crate::clone::edge_removed(f, br_false, cl.block(then_bb));

        // Repair SSA dominance for all cloned values + drop unreachable dead halves!
        let defs = crate::clone::definitions(&[cl]);
        crate::clone::repair(f, &defs);
        crate::sccp::simplify_cfg(f);
        unswitched += 1;
    }

    unswitched
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum UpperMask {
    Val(Val),
    Imm(u64),
}

/// True if `bb` unconditionally leads (within up to 3 `Jump` hops) to a `Trap` or `Unreachable` terminator
/// (matching every Rust slice `panic_bounds_check` exit while never matching normal `Ret`/loop exits).
fn is_trap_or_unreach_exit(f: &SsaFn, mut bb: BlockId) -> bool {
    for _ in 0..4 {
        match f.blocks[bb.index()].term {
            Terminator::Trap | Terminator::Unreachable => return true,
            Terminator::Jump(next) if next != bb => bb = next,
            _ => return false,
        }
    }
    false
}

/// Collects up to 2 candidate loop-invariant `UpperMask`s from `v` (tracing through `Copy`/`Select`/`Phi` to the
/// first `And` / `AndImm` definition).
fn collect_candidate_masks(
    f: &SsaFn,
    def_loc: &[Option<(BlockId, usize)>],
    phi_loc: &[Option<(BlockId, usize)>],
    ty: Ty,
    v: Val,
    is_inv: &impl Fn(Val) -> bool,
    depth: u8,
    visited: &mut [Val; 8],
    vis_n: &mut usize,
    out: &mut [Option<UpperMask>; 2],
) {
    if !v.is_valid() || depth > 3 || (out[0].is_some() && out[1].is_some()) {
        return;
    }
    if visited[..*vis_n].contains(&v) {
        return;
    }
    if *vis_n < visited.len() {
        visited[*vis_n] = v;
        *vis_n += 1;
    }
    let mut push = |m: UpperMask| {
        if out[0] == Some(m) || out[1] == Some(m) {
            return;
        }
        if out[0].is_none() {
            out[0] = Some(m);
        } else if out[1].is_none() {
            out[1] = Some(m);
        }
    };
    if let Some((b, ii)) = def_loc[v.index()] {
        match f.blocks[b.index()].insts[ii] {
            Inst::IntBin { ty: ity, op: IntBinOp::And, lhs, rhs, .. } if ity == ty => {
                // Prefer `rhs` first (canonical `expr & mask`).
                if is_inv(rhs) {
                    push(UpperMask::Val(rhs));
                }
                if is_inv(lhs) {
                    push(UpperMask::Val(lhs));
                }
            }
            Inst::IntBinImm { ty: ity, op: IntBinOp::And, imm, .. } if ity == ty => {
                push(UpperMask::Imm(imm & ty.mask_u64()));
            }
            Inst::Copy { ty: cty, src, .. } if cty == ty => {
                collect_candidate_masks(f, def_loc, phi_loc, ty, src, is_inv, depth + 1, visited, vis_n, out);
            }
            Inst::Select { ty: sty, tval, fval, .. } if sty == ty => {
                collect_candidate_masks(f, def_loc, phi_loc, ty, tval, is_inv, depth + 1, visited, vis_n, out);
                collect_candidate_masks(f, def_loc, phi_loc, ty, fval, is_inv, depth + 1, visited, vis_n, out);
            }
            _ => {}
        }
    } else if let Some((b, pi)) = phi_loc[v.index()] {
        let phi = &f.blocks[b.index()].phis[pi];
        if phi.ty == ty {
            for &(_, arg) in &phi.args {
                if arg != v {
                    collect_candidate_masks(f, def_loc, phi_loc, ty, arg, is_inv, depth + 1, visited, vis_n, out);
                    if out[0].is_some() && out[1].is_some() {
                        break;
                    }
                }
            }
        }
    }
}

/// Proves universally that `v <=u mask` across all CFG paths reaching `v` (sound for ALL unsigned values, including
/// `mask == u64::MAX`, cyclic Phis whose base & latch edges are masked by `mask`, and `Select`/`Copy` chains).
fn is_bounded_by_mask(
    f: &SsaFn,
    def_loc: &[Option<(BlockId, usize)>],
    phi_loc: &[Option<(BlockId, usize)>],
    ty: Ty,
    v: Val,
    mask: UpperMask,
    depth: u8,
    visited: &mut [Val; 8],
    vis_n: usize,
) -> bool {
    if !v.is_valid() || depth > 3 {
        return false;
    }
    if let Some((b, ii)) = def_loc[v.index()] {
        match f.blocks[b.index()].insts[ii] {
            Inst::IntBin { ty: ity, op: IntBinOp::And, lhs, rhs, .. } if ity == ty => {
                matches!(mask, UpperMask::Val(m) if lhs == m || rhs == m)
            }
            Inst::IntBinImm { ty: ity, op: IntBinOp::And, imm, .. } if ity == ty => {
                matches!(mask, UpperMask::Imm(mi) if (imm & ty.mask_u64()) <= mi)
            }
            Inst::Copy { ty: cty, src, .. } if cty == ty => {
                is_bounded_by_mask(f, def_loc, phi_loc, ty, src, mask, depth + 1, visited, vis_n)
            }
            Inst::Select { ty: sty, tval, fval, .. } if sty == ty => {
                is_bounded_by_mask(f, def_loc, phi_loc, ty, tval, mask, depth + 1, visited, vis_n)
                    && is_bounded_by_mask(f, def_loc, phi_loc, ty, fval, mask, depth + 1, visited, vis_n)
            }
            _ => false,
        }
    } else if let Some((b, pi)) = phi_loc[v.index()] {
        let phi = &f.blocks[b.index()].phis[pi];
        if phi.ty != ty || phi.args.is_empty() {
            return false;
        }
        let next_vis_n = if vis_n < visited.len() {
            visited[vis_n] = v;
            vis_n + 1
        } else {
            return false;
        };
        let mut saw_non_cycle = false;
        for &(_, arg) in &phi.args {
            if visited[..next_vis_n].contains(&arg) {
                continue;
            }
            saw_non_cycle = true;
            if !is_bounded_by_mask(f, def_loc, phi_loc, ty, arg, mask, depth + 1, visited, next_vis_n) {
                return false;
            }
        }
        saw_non_cycle
    } else {
        false
    }
}

/// Wave 127 (`#3159` / `#3160`): Masked-Index Loop BCE Multiversion Guard.
/// Hoists loop-invariant `mask <u slice_len` checks out of compact hot loops (outermost-first when invariant across
/// nested loops!) whenever a loop-body slice bounds check tests `idx <u slice_len` (branching to a `Trap`/`Unreachable`
/// panic exit) and `idx` is universally bounded by `idx <=u mask` (e.g. `pos = Phi(h & mask, (pos + step) & mask)`
/// indexing `ctrl[pos]` in `swisstable_probe` where `mask = keys.len() - 1` and `ctrl.len()` is a separate slice!).
/// Clones the slow path with `is_cold = true` (strictly idempotent; never re-versions cold loops).
fn version_masked_loop_bce_with_ctx(f: &mut SsaFn, ctx: &mut LoopCtx) -> usize {
    const MAX_VERSION_BLOCKS: usize = 24;
    if ctx.loops.is_empty() || f.blocks.len() > 256 {
        return 0;
    }
    let has_cand = ctx.loops.iter().any(|lp| {
        lp.body.len() <= MAX_VERSION_BLOCKS
            && !f.blocks[lp.header.index()].is_cold
            && lp.body.iter().any(|&bi| {
                matches!(
                    f.blocks[bi as usize].term,
                    Terminator::BrICmp { .. } | Terminator::BrIf { .. }
                )
            })
            && lp.body.iter().any(|&bi| {
                f.blocks[bi as usize].insts.iter().any(|i| {
                    matches!(
                        i,
                        Inst::IntBin { op: IntBinOp::And, .. } | Inst::IntBinImm { op: IntBinOp::And, .. }
                    )
                })
            })
    });
    if !has_cand {
        return 0;
    }
    crate::check::pass(f, "loop_opt.masked_bce_version", |f| {
        version_masked_loop_bce_pass(f, ctx)
    })
}

fn version_masked_loop_bce_pass(f: &mut SsaFn, ctx: &mut LoopCtx) -> usize {
    use crate::ir::ICmpOp;
    const MAX_VERSIONS_PER_FN: usize = 4;
    const MAX_VERSION_BLOCKS: usize = 24;
    const MAX_VERSION_INSTS: usize = 128;
    const MAX_GUARDS_PER_LOOP: usize = 4;

    let mut total_folded = 0usize;
    for iter in 0..MAX_VERSIONS_PER_FN {
        if f.blocks.len() > 256 {
            break;
        }
        if iter > 0 {
            ctx.refresh(f);
        }
        if ctx.loops.is_empty() {
            break;
        }
        let loops = &ctx.loops;
        let dom = &ctx.dom;
        let preds = &ctx.preds;
        let nv = f.val_ty.len();
        let mut def_block: Vec<Option<BlockId>> = vec![None; nv];
        let mut def_loc: Vec<Option<(BlockId, usize)>> = vec![None; nv];
        let mut phi_loc: Vec<Option<(BlockId, usize)>> = vec![None; nv];
        let mut is_lpad = vec![false; f.blocks.len()];
        for (bi, blk) in f.blocks.iter().enumerate() {
            let bid = BlockId(bi as u32);
            for (pi, phi) in blk.phis.iter().enumerate() {
                def_block[phi.dst.index()] = Some(bid);
                phi_loc[phi.dst.index()] = Some((bid, pi));
            }
            for (ii, inst) in blk.insts.iter().enumerate() {
                inst.for_each_def(|d| {
                    def_block[d.index()] = Some(bid);
                    def_loc[d.index()] = Some((bid, ii));
                });
                if let Inst::Call(ci) = inst
                    && let Some(lp) = ci.lpad
                {
                    is_lpad[lp.index()] = true;
                }
            }
        }

        // Order loops OUTERMOST-FIRST (ascending `loop_depth`, then descending `body.len()`) so a loop-invariant
        // `mask < ctrl.len()` guard hoists completely outside an enclosing query loop when compact!
        let mut loop_order: Vec<usize> = (0..loops.len()).collect();
        loop_order.sort_by(|&a, &b| {
            let da = f.blocks[loops[a].header.index()].loop_depth;
            let db = f.blocks[loops[b].header.index()].loop_depth;
            da.cmp(&db)
                .then_with(|| loops[b].body.len().cmp(&loops[a].body.len()))
                .then_with(|| loops[a].header.0.cmp(&loops[b].header.0))
        });

        struct MaskBceCand {
            hdr: BlockId,
            body_blocks: Vec<BlockId>,
            pre_preds: Vec<BlockId>,
            guards: Vec<(Ty, UpperMask, Val)>,
            folds: Vec<(BlockId, BlockId, BlockId)>, // (br_bb, ok_bb, oob_bb)
        }

        let mut cand: Option<MaskBceCand> = None;
        for li in loop_order {
            let lp = &loops[li];
            let hdr = lp.header;
            if hdr == BlockId::ENTRY
                || is_lpad[hdr.index()]
                || f.blocks[hdr.index()].is_cold
                || !dom.is_reachable(hdr)
                || lp.body.len() > MAX_VERSION_BLOCKS
                || lp.body.is_empty()
            {
                continue;
            }
            let mut total_insts = 0usize;
            let mut bad = false;
            for &bi in &lp.body {
                let b = &f.blocks[bi as usize];
                total_insts += b.insts.len() + b.phis.len();
                if total_insts > MAX_VERSION_INSTS || matches!(b.term, Terminator::Switch { .. }) {
                    bad = true;
                    break;
                }
                if b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some())) {
                    bad = true;
                    break;
                }
            }
            if bad {
                continue;
            }
            let pre_preds: Vec<BlockId> = preds[hdr.index()]
                .iter()
                .copied()
                .filter(|p| !lp.body.contains(&p.0) && dom.is_reachable(*p))
                .collect();
            if pre_preds.is_empty() {
                continue;
            }
            let is_inv = |v: Val| -> bool {
                v.is_valid()
                    && def_block[v.index()].is_some_and(|db| {
                        db != hdr && !lp.body.contains(&db.0) && dom.dominates(db, hdr)
                    })
            };

            let mut body_blocks: Vec<BlockId> = lp.body.iter().map(|&b| BlockId(b)).collect();
            body_blocks.sort_unstable_by_key(|b| b.0);
            if let Some(pos) = body_blocks.iter().position(|&b| b == hdr) {
                body_blocks.swap(0, pos);
            }

            let mut guards: Vec<(Ty, UpperMask, Val)> = Vec::new();
            let mut folds: Vec<(BlockId, BlockId, BlockId)> = Vec::new();

            for &bb in &body_blocks {
                let cmp = match f.blocks[bb.index()].term {
                    Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } if then_bb != else_bb => {
                        Some((ty, op, lhs, rhs, then_bb, else_bb))
                    }
                    Terminator::BrIf { cond, then_bb, else_bb } if then_bb != else_bb => {
                        def_loc[cond.index()].and_then(|(cb, cii)| match f.blocks[cb.index()].insts[cii] {
                            Inst::ICmp { ty, op, lhs, rhs, .. } => Some((ty, op, lhs, rhs, then_bb, else_bb)),
                            _ => None,
                        })
                    }
                    _ => None,
                };
                let Some((ty, op, lhs, rhs, then_bb, else_bb)) = cmp else { continue };
                if !matches!(ty, Ty::I32 | Ty::I64) {
                    continue;
                }
                let Some((idx, slice_len, ok_bb, oob_bb)) = (match op {
                    ICmpOp::ULt => Some((lhs, rhs, then_bb, else_bb)),
                    ICmpOp::UGe => Some((lhs, rhs, else_bb, then_bb)),
                    ICmpOp::UGt => Some((rhs, lhs, then_bb, else_bb)),
                    ICmpOp::ULe => Some((rhs, lhs, else_bb, then_bb)),
                    _ => None,
                }) else {
                    continue;
                };
                if !lp.body.contains(&ok_bb.0)
                    || lp.body.contains(&oob_bb.0)
                    || !is_inv(slice_len)
                    || !is_trap_or_unreach_exit(f, oob_bb)
                {
                    continue;
                }
                let mut cands = [None; 2];
                let mut vis = [Val::INVALID; 8];
                let mut vis_n = 0usize;
                collect_candidate_masks(f, &def_loc, &phi_loc, ty, idx, &is_inv, 0, &mut vis, &mut vis_n, &mut cands);
                let mut chosen: Option<UpperMask> = None;
                for m_opt in cands {
                    let Some(m) = m_opt else { continue };
                    // Never emit a tautologically-false guard (`x <u x` or `u64::MAX <u x`).
                    if matches!(m, UpperMask::Val(mv) if mv == slice_len) {
                        continue;
                    }
                    if matches!(m, UpperMask::Imm(mi) if mi >= ty.mask_u64()) {
                        continue;
                    }
                    let mut bvis = [Val::INVALID; 8];
                    if is_bounded_by_mask(f, &def_loc, &phi_loc, ty, idx, m, 0, &mut bvis, 0) {
                        chosen = Some(m);
                        break;
                    }
                }
                let Some(mask_bound) = chosen else { continue };
                let g = (ty, mask_bound, slice_len);
                if !guards.contains(&g) {
                    if guards.len() >= MAX_GUARDS_PER_LOOP {
                        continue;
                    }
                    guards.push(g);
                }
                folds.push((bb, ok_bb, oob_bb));
            }

            if !folds.is_empty() {
                cand = Some(MaskBceCand { hdr, body_blocks, pre_preds, guards, folds });
                break;
            }
        }

        let Some(c) = cand else {
            break;
        };

        let guard_bb = f.new_block();
        f.blocks[guard_bb.index()].loop_depth = f.blocks[c.hdr.index()].loop_depth.saturating_sub(1);
        f.blocks[guard_bb.index()].is_cold = f.blocks[c.hdr.index()].is_cold;

        let cl = crate::clone::clone_blocks(f, &c.body_blocks);
        let hdr_slow = cl.block(c.hdr);
        for &(_, sb) in &cl.blocks {
            f.blocks[sb.index()].is_cold = true;
        }

        // Redirect all outside predecessors from `hdr` to `guard_bb`.
        for &p in &c.pre_preds {
            f.blocks[p.index()].term.remap_succs(|s| {
                if *s == c.hdr {
                    *s = guard_bb;
                }
            });
        }

        // Thread `hdr`'s outside-loop Phi inputs through `guard_bb` into BOTH `hdr` (fast) and `hdr_slow` (cold).
        let n_phis = f.blocks[c.hdr.index()].phis.len();
        for pi in 0..n_phis {
            let ty = f.blocks[c.hdr.index()].phis[pi].ty;
            let mut outside_args: Vec<(BlockId, Val)> = Vec::new();
            f.blocks[c.hdr.index()].phis[pi].args.retain(|&(pr, v)| {
                if c.pre_preds.contains(&pr) {
                    outside_args.push((pr, v));
                    false
                } else {
                    true
                }
            });
            let incoming_v = if outside_args.len() == 1 {
                outside_args[0].1
            } else {
                let gv = f.new_val(ty);
                f.blocks[guard_bb.index()].phis.push(Phi { dst: gv, ty, args: outside_args });
                gv
            };
            f.blocks[c.hdr.index()].phis[pi].args.push((guard_bb, incoming_v));
            f.blocks[hdr_slow.index()].phis[pi].args.push((guard_bb, incoming_v));
        }

        // Emit the loop-invariant guard terminator on `guard_bb` (`all(mask_i <u slice_len_i) ? hdr : hdr_slow`).
        if c.guards.len() == 1 {
            let (ty, mask_bound, slice_len) = c.guards[0];
            f.blocks[guard_bb.index()].term = match mask_bound {
                UpperMask::Val(mv) => Terminator::BrICmp {
                    ty,
                    op: ICmpOp::ULt,
                    lhs: mv,
                    rhs: slice_len,
                    then_bb: c.hdr,
                    else_bb: hdr_slow,
                },
                UpperMask::Imm(mi) => Terminator::BrICmpImm {
                    ty,
                    op: ICmpOp::UGt,
                    lhs: slice_len,
                    imm: mi,
                    then_bb: c.hdr,
                    else_bb: hdr_slow,
                },
            };
        } else {
            let mut g_insts = Vec::with_capacity(c.guards.len() * 2);
            let mut acc: Option<Val> = None;
            for &(ty, mask_bound, slice_len) in &c.guards {
                let ok_i = f.new_val(Ty::I8);
                match mask_bound {
                    UpperMask::Val(mv) => {
                        g_insts.push(Inst::ICmp { dst: ok_i, ty, op: ICmpOp::ULt, lhs: mv, rhs: slice_len });
                    }
                    UpperMask::Imm(mi) => {
                        g_insts.push(Inst::ICmpImm { dst: ok_i, ty, op: ICmpOp::UGt, lhs: slice_len, imm: mi });
                    }
                }
                acc = Some(match acc {
                    None => ok_i,
                    Some(prev) => {
                        let both = f.new_val(Ty::I8);
                        g_insts.push(Inst::IntBin { dst: both, ty: Ty::I8, op: IntBinOp::And, lhs: prev, rhs: ok_i });
                        both
                    }
                });
            }
            f.blocks[guard_bb.index()].insts = g_insts;
            f.blocks[guard_bb.index()].term =
                Terminator::BrIf { cond: acc.unwrap(), then_bb: c.hdr, else_bb: hdr_slow };
        }

        // Fold every guarded bounds check in the fast loop!
        let n_folds = c.folds.len();
        for (br_bb, ok_bb, oob_bb) in c.folds {
            f.blocks[br_bb.index()].term = Terminator::Jump(ok_bb);
            crate::clone::edge_removed(f, br_bb, oob_bb);
        }

        let defs = crate::clone::definitions(&[cl]);
        crate::clone::repair(f, &defs);
        crate::sccp::simplify_cfg(f);
        total_folded += n_folds;
    }

    total_folded
}

/// First-Iteration Loop Peeling: peels iteration 0 out of compact single-latch loops whose header Phi
/// transitions from a first-iteration constant (`first = true` / `prev = None`) to a steady-state constant
/// (`false`) or `NonNull` value branched on inside the loop body!
fn peel_loops_with_ctx(f: &mut SsaFn, ctx: &mut LoopCtx) -> usize {
    const MAX_PEEL_BLOCKS: usize = 8;
    if ctx.loops.is_empty() || ctx.loops.len() > MAX_LOOPS || f.blocks.len() > 256 {
        return 0;
    }
    let has_cand = ctx.loops.iter().any(|lp| {
        lp.header != BlockId::ENTRY
            && lp.body.len() <= MAX_PEEL_BLOCKS
            && !f.blocks[lp.header.index()].phis.is_empty()
    });
    if !has_cand {
        return 0;
    }
    crate::check::pass(f, "loop_opt.peel", |f| peel_loops_pass(f, ctx))
}

fn peel_loops_pass(f: &mut SsaFn, ctx: &mut LoopCtx) -> usize {
    const MAX_PEELS_PER_FN: usize = 2;
    const MAX_PEEL_BLOCKS: usize = 8;
    const MAX_PEEL_INSTS: usize = 40;

    let mut peeled = 0usize;
    let mut peeled_hdrs: FxSet<u32> = FxSet::default();

    for iter in 0..MAX_PEELS_PER_FN {
        if f.blocks.len() > 256 {
            break;
        }
        if iter > 0 {
            ctx.refresh(f);
        }
        if ctx.loops.is_empty() {
            break;
        }
        let loops = &ctx.loops;
        let dom = &ctx.dom;
        let preds = &ctx.preds;
        let nv = f.val_ty.len();
        let mut const_val: Vec<Option<u64>> = vec![None; nv];
        let mut is_nonnull_def = vec![false; nv];
        let mut is_lpad = vec![false; f.blocks.len()];
        for (bi, blk) in f.blocks.iter().enumerate() {
            for inst in &blk.insts {
                match *inst {
                    Inst::Const { dst, ty, val } => {
                        let m = val & ty.mask_u64();
                        const_val[dst.index()] = Some(m);
                        if m != 0 {
                            is_nonnull_def[dst.index()] = true;
                        }
                    }
                    Inst::StackAddr { dst, .. }
                    | Inst::ParamAddr { dst, .. }
                    | Inst::GlobalAddr {
                        dst,
                        kind:
                            crate::ir::GlobalKind::Data(_)
                            | crate::ir::GlobalKind::Rodata(_)
                            | crate::ir::GlobalKind::Func(_)
                            | crate::ir::GlobalKind::Tls(_),
                    } => {
                        is_nonnull_def[dst.index()] = true;
                    }
                    Inst::Call(ref ci) => {
                        if let Some(lp) = ci.lpad {
                            is_lpad[lp.index()] = true;
                        }
                    }
                    _ => {}
                }
            }
            let _ = bi;
        }

        let mut cand: Option<(NaturalLoop, BlockId)> = None;
        for lp in loops {
            let hdr = lp.header;
            if hdr == BlockId::ENTRY
                || peeled_hdrs.contains(&hdr.0)
                || is_lpad[hdr.index()]
                || !dom.is_reachable(hdr)
                || lp.latches.len() != 1
                || lp.body.len() > MAX_PEEL_BLOCKS
                || f.blocks[hdr.index()].phis.is_empty()
            {
                continue;
            }
            let latch = lp.latches[0];
            // Require every in-loop predecessor of `hdr` to be the single `latch` (clean single back-edge).
            let in_loop_preds = preds[hdr.index()].iter().filter(|p| lp.body.contains(&p.0)).count();
            if in_loop_preds != 1 {
                continue;
            }
            // Require at least one reachable outside predecessor.
            let has_out = preds[hdr.index()]
                .iter()
                .any(|p| !lp.body.contains(&p.0) && dom.is_reachable(*p));
            if !has_out {
                continue;
            }
            // Size + side-effect / call / switch / lpad guard.
            let mut total_insts = 0usize;
            let mut bad = false;
            for &bi in &lp.body {
                let b = &f.blocks[bi as usize];
                total_insts += b.insts.len() + b.phis.len();
                if total_insts > MAX_PEEL_INSTS || matches!(b.term, Terminator::Switch { .. }) {
                    bad = true;
                    break;
                }
                if b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some() || !b.is_cold)) {
                    bad = true;
                    break;
                }
            }
            if bad {
                continue;
            }

            // Look for a profitable header Phi:
            //   (A) `init = Const(c0)`, `latch = Const(c1)` with `c0 != c1`, tested in loop body, OR
            //   (B) `init = Const(0)`, `latch` proven non-zero (`f.nonnull` or `is_nonnull_def`), tested `== 0`/`!= 0` in body!
            let mut profitable = false;
            for phi in &f.blocks[hdr.index()].phis {
                let mut init_c: Option<Option<u64>> = None;
                let mut latch_v: Option<Val> = None;
                for &(pr, v) in &phi.args {
                    if pr == latch {
                        latch_v = Some(v);
                    } else if !lp.body.contains(&pr.0) && dom.is_reachable(pr) {
                        let c = const_val[v.index()];
                        match init_c {
                            None => init_c = Some(c),
                            Some(prev) if prev == c => {}
                            Some(_) => init_c = Some(None),
                        }
                    }
                }
                let (Some(Some(c0)), Some(lv)) = (init_c, latch_v) else { continue };
                let is_const_flip = const_val[lv.index()].is_some_and(|c1| c1 != c0);
                let is_zero_to_nz = c0 == 0 && (is_nonnull_def[lv.index()] || f.nonnull.contains(lv));
                if !is_const_flip && !is_zero_to_nz {
                    continue;
                }
                // Confirm `phi.dst` actually drives a branch or select inside `lp.body`.
                let pv = phi.dst;
                let tested = lp.body.iter().any(|&bi| {
                    let b = &f.blocks[bi as usize];
                    let term_hit = match b.term {
                        Terminator::BrIf { cond, .. } => cond == pv,
                        Terminator::BrICmpImm { lhs, imm, .. } => {
                            lhs == pv && (is_const_flip || imm == 0)
                        }
                        Terminator::BrICmp { lhs, rhs, .. } => is_const_flip && (lhs == pv || rhs == pv),
                        _ => false,
                    };
                    term_hit
                        || b.insts.iter().any(|i| match *i {
                            Inst::ICmpImm { lhs, imm, .. } => lhs == pv && (is_const_flip || imm == 0),
                            Inst::ICmp { lhs, rhs, .. } => is_const_flip && (lhs == pv || rhs == pv),
                            Inst::Select { cond, .. } => cond == pv,
                            _ => false,
                        })
                });
                if tested {
                    profitable = true;
                    break;
                }
            }
            if profitable {
                cand = Some((lp.clone(), latch));
                break;
            }
        }

        let Some((lp, latch)) = cand else {
            break;
        };
        let hdr = lp.header;
        let Some(pre) = ensure_preheader(f, &lp) else {
            peeled_hdrs.insert(hdr.0);
            continue;
        };

        let mut body_blocks: Vec<BlockId> = lp.body.iter().map(|&b| BlockId(b)).collect();
        body_blocks.sort_unstable_by_key(|b| b.0);
        if let Some(pos) = body_blocks.iter().position(|&b| b == hdr) {
            body_blocks.swap(0, pos);
        }

        let cl = crate::clone::clone_blocks(f, &body_blocks);
        let peel_hdr = cl.block(hdr);
        let peel_latch = cl.block(latch);

        // Decrease `loop_depth` on peeled blocks (they now execute outside the loop!).
        for &(_, pb) in &cl.blocks {
            f.blocks[pb.index()].loop_depth = f.blocks[pb.index()].loop_depth.saturating_sub(1);
        }

        // Redirect `pre -> hdr` to `pre -> peel_hdr`.
        f.blocks[pre.index()].term.remap_succs(|s| {
            if *s == hdr {
                *s = peel_hdr;
            }
        });

        // Redirect `peel_latch`'s back-edge from `peel_hdr` to `hdr`.
        f.blocks[peel_latch.index()].term.remap_succs(|s| {
            if *s == peel_hdr {
                *s = hdr;
            }
        });

        // Rewire `peel_hdr` Phis (now single-pred from `pre`) and `hdr` Phis (now `(peel_latch, cl.val(lv))` + `(latch, lv)`).
        let n_phis = f.blocks[hdr.index()].phis.len();
        for pi in 0..n_phis {
            let init_v = f.blocks[hdr.index()].phis[pi]
                .args
                .iter()
                .find(|&&(pr, _)| pr == pre)
                .map(|&(_, v)| v);
            let latch_v = f.blocks[hdr.index()].phis[pi]
                .args
                .iter()
                .find(|&&(pr, _)| pr == latch)
                .map(|&(_, v)| v);
            let (Some(iv), Some(lv)) = (init_v, latch_v) else {
                continue;
            };
            f.blocks[peel_hdr.index()].phis[pi].args = vec![(pre, iv)];
            let peeled_lv = cl.val(lv);
            for (pr, v) in &mut f.blocks[hdr.index()].phis[pi].args {
                if *pr == pre {
                    *pr = peel_latch;
                    *v = peeled_lv;
                }
            }
        }

        // Repair SSA dominance for all cloned values + fold single-pred Phis & dead branches!
        let defs = crate::clone::definitions(&[cl]);
        crate::clone::repair(f, &defs);
        crate::sccp::simplify_cfg(f);
        peeled_hdrs.insert(hdr.0);
        peeled += 1;
    }

    peeled
}

/// True iff `[off .. off + bytes)` relative to entry parameter `p` is covered by `f.param_word_freeze`
/// (which `concorde-lower` strictly guarantees lies inside the sized prefix `lay.size` of `*p` AND is `Freeze`,
/// making speculative hoisting from conditional loop blocks 100% fault-free and alias-free!).
#[inline]
fn param_word_freeze_covers(f: &SsaFn, p: Val, off: i64, bytes: u32) -> bool {
    if f.param_word_freeze.is_empty() || off < 0 || bytes == 0 {
        return false;
    }
    let Some(hi) = off.checked_add(bytes as i64) else {
        return false;
    };
    if hi > 512 {
        return false;
    }
    let Some(&(_, mask)) = f.param_word_freeze.iter().find(|&&(pv, _)| pv == p) else {
        return false;
    };
    let w_lo = (off as u64) >> 3;
    let w_hi = ((hi - 1) as u64) >> 3;
    let span = w_hi - w_lo + 1;
    let need = if span >= 64 { u64::MAX } else { ((1u64 << span) - 1) << w_lo };
    (mask & need) == need
}

/// Wave 108 (`#2525` / `#2464` §1): Hoists conditional-block loop-invariant field loads (`[p, off]` for
/// `0 < off && off + size <= 64`, e.g., `&target.b/.c/.d` in `struct32_eq_scan`) into a fast preheader
/// when `[p, 0..8)` ALREADY executes unconditionally on every loop entry (`always_runs` in `hdr`), guarded
/// by ONE predicted-taken same-4KiB-page check `((p & 4095) <= (4096 - max_end))` with a cold fallback loop!
fn hoist_cond_inv_loads_with_ctx(
    f: &mut SsaFn,
    ctx: &mut LoopCtx,
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData>,
) -> usize {
    const MAX_VER_BLOCKS: usize = 10;
    if ctx.loops.is_empty() || ctx.loops.len() > MAX_LOOPS || f.blocks.len() > 256 {
        return 0;
    }
    let has_cand = ctx.loops.iter().any(|lp| {
        lp.body.len() >= 2
            && lp.body.len() <= MAX_VER_BLOCKS
            && lp.body.iter().any(|&bi| {
                bi != lp.header.0
                    && f.blocks[bi as usize].insts.iter().any(|i| matches!(i, Inst::Load { .. }))
            })
    });
    if !has_cand {
        return 0;
    }
    crate::check::pass(f, "loop_opt.hoist_cond_loads", |f| {
        hoist_cond_inv_loads_pass(f, ctx, attrs, ro_data)
    })
}

/// Maps each pointer SSA value derived via `Copy`/`Bitcast`/`IntBinImm(Add|Sub)` to `(root_ptr, byte_off)`
/// where `root_ptr` has `Ty::Ptr`.
fn build_ptr_base_off(f: &SsaFn, rpo: &[BlockId]) -> Vec<Option<(Val, i64)>> {
    let mut base_off: Vec<Option<(Val, i64)>> = vec![None; f.val_ty.len()];
    for &bid in rpo {
        for inst in &f.blocks[bid.index()].insts {
            match *inst {
                Inst::Copy { dst, src, .. } | Inst::Bitcast { dst, src, .. }
                    if f.val_ty[dst.index()] == Ty::Ptr && f.val_ty[src.index()] == Ty::Ptr =>
                {
                    base_off[dst.index()] = base_off[src.index()].or(Some((src, 0)));
                }
                Inst::IntBinImm { dst, op: IntBinOp::Add | IntBinOp::Sub, lhs, imm, .. }
                    if f.val_ty[dst.index()] == Ty::Ptr && f.val_ty[lhs.index()] == Ty::Ptr =>
                {
                    let is_sub = matches!(*inst, Inst::IntBinImm { op: IntBinOp::Sub, .. });
                    let raw_d = imm as i64;
                    if let Some(d) = if is_sub { raw_d.checked_neg() } else { Some(raw_d) } {
                        let (bp, bo) = base_off[lhs.index()].unwrap_or((lhs, 0));
                        if let Some(tot) = bo.checked_add(d) {
                            base_off[dst.index()] = Some((bp, tot));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    base_off
}

#[inline]
fn resolve_ptr_off(base_off: &[Option<(Val, i64)>], ptr: Val, off: i32) -> Option<(Val, i64)> {
    let (bp, bo) = base_off.get(ptr.index()).copied().flatten().unwrap_or((ptr, 0));
    Some((bp, bo.checked_add(off as i64)?))
}

fn hoist_cond_inv_loads_pass(
    f: &mut SsaFn,
    ctx: &mut LoopCtx,
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData>,
) -> usize {
    const MAX_VERSIONS_PER_FN: usize = 2;
    const MAX_VER_BLOCKS: usize = 10;
    const MAX_VER_INSTS: usize = 48;
    const MAX_FIELD_END: i64 = 64;

    let mut hoisted_loops = 0usize;
    let mut done_hdrs: FxSet<u32> = FxSet::default();

    for iter in 0..MAX_VERSIONS_PER_FN {
        if f.blocks.len() > 256 {
            break;
        }
        if iter > 0 {
            ctx.refresh(f);
        }
        if ctx.loops.is_empty() {
            break;
        }
        let loops = &ctx.loops;
        let dom = &ctx.dom;
        let preds = &ctx.preds;
        let ptrs = crate::mem_opt::PtrTable::build_with_rpo_and_ro(f, &dom.rpo, ro_data);
        let na_info = crate::mem_opt::NoaliasParamInfo::build(f, &dom.rpo, attrs);
        let slot_min_cap = crate::mem_opt::compute_slot_min_cap_off_with_preds(f, &ptrs, attrs, Some(preds));
        let ptr_base_off = build_ptr_base_off(f, &dom.rpo);

        let nv = f.val_ty.len();
        let mut is_lpad = vec![false; f.blocks.len()];
        let mut def_block: Vec<Option<BlockId>> = vec![None; nv];
        for (bi, blk) in f.blocks.iter().enumerate() {
            let bid = BlockId(bi as u32);
            for phi in &blk.phis {
                def_block[phi.dst.index()] = Some(bid);
            }
            for inst in &blk.insts {
                inst.for_each_def(|d| def_block[d.index()] = Some(bid));
                if let Inst::Call(ci) = inst
                    && let Some(lp) = ci.lpad
                {
                    is_lpad[lp.index()] = true;
                }
            }
        }

        // Candidate: `(lp, ptr_val, max_end, loads: Vec<(BlockId, usize, Val, Ty, i32)>, pre_preds)`.
        let mut cand: Option<(NaturalLoop, Val, i64, Vec<(BlockId, usize, Val, Ty, i32)>, Vec<BlockId>)> = None;

        for lp in loops {
            let hdr = lp.header;
            if hdr == BlockId::ENTRY
                || done_hdrs.contains(&hdr.0)
                || f.blocks[hdr.index()].is_cold
                || is_lpad[hdr.index()]
                || !dom.is_reachable(hdr)
                || lp.body.len() < 2
                || lp.body.len() > MAX_VER_BLOCKS
            {
                continue;
            }
            let pre_preds: Vec<BlockId> = preds[hdr.index()]
                .iter()
                .copied()
                .filter(|p| !lp.body.contains(&p.0) && dom.is_reachable(*p))
                .collect();
            if pre_preds.is_empty() {
                continue;
            }
            let mut total_insts = 0usize;
            let mut bad = false;
            let mut loop_has_write_or_call = false;
            let mut loop_writes: Vec<crate::mem_opt::MemLoc> = Vec::new();
            for &bi in &lp.body {
                let b = &f.blocks[bi as usize];
                total_insts += b.insts.len() + b.phis.len();
                if total_insts > MAX_VER_INSTS || matches!(b.term, Terminator::Switch { .. }) {
                    bad = true;
                    break;
                }
                for inst in &b.insts {
                    match *inst {
                        Inst::Call(ref ci) => {
                            if ci.lpad.is_some() {
                                bad = true;
                                break;
                            }
                            let ro_call = match ci.target {
                                CallTarget::Direct(cid) => attrs
                                    .and_then(|a| a.get(cid as usize))
                                    .is_some_and(|a| a.is_readonly() || a.is_nomem()),
                                _ => false,
                            };
                            if !ro_call {
                                loop_has_write_or_call = true;
                            }
                        }
                        Inst::Store { ty, ptr, off, .. } => {
                            loop_writes.push(ptrs.loc_of_ptr(ptr, off, ty.bytes()));
                        }
                        Inst::VecStore { ptr, off, .. } => {
                            loop_writes.push(ptrs.loc_of_ptr(ptr, off, 16));
                        }
                        Inst::StoreIdx { .. }
                        | Inst::MemCpy { .. }
                        | Inst::AtomicStore { .. }
                        | Inst::AtomicRmw { .. }
                        | Inst::AtomicCas { .. }
                        | Inst::Fence { .. } => {
                            loop_has_write_or_call = true;
                        }
                        _ => {}
                    }
                }
                if bad {
                    break;
                }
            }
            if bad {
                continue;
            }

            // Determine `hdr_sure`: prefix of `hdr.insts` guaranteed to execute on every loop entry.
            let hdr_sure = f.blocks[hdr.index()]
                .insts
                .iter()
                .position(|i| matches!(i, Inst::Call(_) | Inst::IntBin { op: IntBinOp::SDiv | IntBinOp::UDiv | IntBinOp::SRem | IntBinOp::URem, .. }))
                .unwrap_or(f.blocks[hdr.index()].insts.len());

            let is_inv_ptr = |p: Val| -> bool {
                p.is_valid()
                    && f.val_ty[p.index()] == Ty::Ptr
                    && def_block[p.index()].is_some_and(|db| {
                        db != hdr && !lp.body.contains(&db.0) && dom.dominates(db, hdr)
                    })
            };

            // Collect loop-invariant pointers unconditionally dereferenced at `[p, 0..)` in `hdr[..hdr_sure]`
            // OR already LICM-hoisted into a dominating preheader / dominator block (`param_readonly` params
            // cannot be freed/mutated for the duration of `f`; for general pointers check immediate single preheader
            // after its last Call, which is exactly where `run_licm_with_ro` hoists `[target + 0]`).
            let mut hdr_deref_ptrs: Vec<Val> = Vec::new();
            let mut note_deref_load = |ptr: Val, off: i32| {
                if let Some((rp, tot_off)) = resolve_ptr_off(&ptr_base_off, ptr, off)
                    && tot_off == 0
                    && is_inv_ptr(rp)
                    && !hdr_deref_ptrs.contains(&rp)
                {
                    hdr_deref_ptrs.push(rp);
                }
            };
            for inst in &f.blocks[hdr.index()].insts[..hdr_sure] {
                if let Inst::Load { ptr, off, .. } | Inst::VecLoad { ptr, off, .. } = *inst {
                    note_deref_load(ptr, off);
                }
            }
            if pre_preds.len() == 1 {
                let pre = pre_preds[0];
                let after_call = f.blocks[pre.index()]
                    .insts
                    .iter()
                    .rposition(|i| matches!(i, Inst::Call(_)))
                    .map_or(0, |p| p + 1);
                for inst in &f.blocks[pre.index()].insts[after_call..] {
                    if let Inst::Load { ptr, off, .. } | Inst::VecLoad { ptr, off, .. } = *inst {
                        note_deref_load(ptr, off);
                    }
                }
            }
            if !f.param_readonly.is_empty() {
                for &db in &dom.rpo {
                    if db == hdr || lp.body.contains(&db.0) || !dom.dominates(db, hdr) {
                        continue;
                    }
                    for inst in &f.blocks[db.index()].insts {
                        if let Inst::Load { ptr, off, .. } | Inst::VecLoad { ptr, off, .. } = *inst
                            && let Some((rp, tot_off)) = resolve_ptr_off(&ptr_base_off, ptr, off)
                            && tot_off == 0
                            && f.param_readonly.contains(rp)
                            && is_inv_ptr(rp)
                            && !hdr_deref_ptrs.contains(&rp)
                        {
                            hdr_deref_ptrs.push(rp);
                        }
                    }
                }
            }
            if hdr_deref_ptrs.is_empty() {
                continue;
            }

            // Track values used outside `lp.body` so we only hoist loads whose results stay inside `lp.body`.
            let mut used_outside = vec![false; nv];
            for (bi, b) in f.blocks.iter().enumerate() {
                if lp.body.contains(&(bi as u32)) {
                    continue;
                }
                for phi in &b.phis {
                    for &(_, v) in &phi.args {
                        used_outside[v.index()] = true;
                    }
                }
                for inst in &b.insts {
                    inst.for_each_use(|v| used_outside[v.index()] = true);
                }
                b.term.for_each_use(|v| used_outside[v.index()] = true);
            }

            for &cand_ptr in &hdr_deref_ptrs {
                let mut loads: Vec<(BlockId, usize, Val, Ty, i32)> = Vec::new();
                let mut max_end = 0i64;
                for &bi in &lp.body {
                    let b = &f.blocks[bi as usize];
                    for (ii, inst) in b.insts.iter().enumerate() {
                        if bi == hdr.0 && ii < hdr_sure {
                            continue;
                        }
                        let Inst::Load { dst, ty, ptr, off } = *inst else { continue };
                        let Some((rp, tot_off)) = resolve_ptr_off(&ptr_base_off, ptr, off) else { continue };
                        if rp != cand_ptr || tot_off <= 0 || used_outside[dst.index()] {
                            continue;
                        }
                        let Ok(tot_off32) = i32::try_from(tot_off) else { continue };
                        let end = tot_off.saturating_add(ty.bytes() as i64);
                        if end > MAX_FIELD_END {
                            continue;
                        }
                        let loc = ptrs.loc_of_ptr(cand_ptr, tot_off32, ty.bytes());
                        let readonly_or_unmod = ptrs.is_readonly_loc(f, loc)
                            || (!loop_has_write_or_call
                                && !loop_writes
                                    .iter()
                                    .any(|&w| na_info.may_alias_loc(f, loc, w, &slot_min_cap)));
                        if !readonly_or_unmod {
                            continue;
                        }
                        max_end = max_end.max(end);
                        loads.push((BlockId(bi), ii, dst, ty, tot_off32));
                    }
                }
                if !loads.is_empty() && max_end <= MAX_FIELD_END {
                    cand = Some((lp.clone(), cand_ptr, max_end, loads, pre_preds));
                    break;
                }
            }
            if cand.is_some() {
                break;
            }
        }

        let Some((lp, cand_ptr, max_end, loads, pre_preds)) = cand else {
            break;
        };
        let hdr = lp.header;
        let mut body_blocks: Vec<BlockId> = lp.body.iter().map(|&b| BlockId(b)).collect();
        body_blocks.sort_unstable_by_key(|b| b.0);
        if let Some(pos) = body_blocks.iter().position(|&b| b == hdr) {
            body_blocks.swap(0, pos);
        }

        let guard_bb = f.new_block();
        let fast_pre = f.new_block();
        let slow_pre = f.new_block();
        let outer_depth = f.blocks[hdr.index()].loop_depth.saturating_sub(1);
        f.blocks[guard_bb.index()].loop_depth = outer_depth;
        f.blocks[guard_bb.index()].is_cold = f.blocks[hdr.index()].is_cold;
        f.blocks[fast_pre.index()].loop_depth = outer_depth;
        f.blocks[fast_pre.index()].is_cold = f.blocks[hdr.index()].is_cold;
        f.blocks[slow_pre.index()].loop_depth = outer_depth;
        f.blocks[slow_pre.index()].is_cold = true;

        // Clone original loop as the cold 0.8% page-straddling fallback BEFORE modifying the fast loop!
        let cl = crate::clone::clone_blocks(f, &body_blocks);
        let slow_hdr = cl.block(hdr);
        for &(_, sb) in &cl.blocks {
            f.blocks[sb.index()].is_cold = true;
        }

        // Redirect all outside predecessors from `hdr` to `guard_bb`.
        for &p in &pre_preds {
            f.blocks[p.index()].term.remap_succs(|s| {
                if *s == hdr {
                    *s = guard_bb;
                }
            });
        }

        // Thread `hdr`'s outside Phi args through `guard_bb` into BOTH `hdr` (via `fast_pre`) and `slow_hdr` (via `slow_pre`)!
        let n_phis = f.blocks[hdr.index()].phis.len();
        for pi in 0..n_phis {
            let ty = f.blocks[hdr.index()].phis[pi].ty;
            let mut outside_args: Vec<(BlockId, Val)> = Vec::new();
            f.blocks[hdr.index()].phis[pi].args.retain(|&(pr, v)| {
                if pre_preds.contains(&pr) {
                    outside_args.push((pr, v));
                    false
                } else {
                    true
                }
            });
            let incoming_v = if outside_args.len() == 1 {
                outside_args[0].1
            } else {
                let gv = f.new_val(ty);
                f.blocks[guard_bb.index()].phis.push(Phi { dst: gv, ty, args: outside_args });
                gv
            };
            f.blocks[hdr.index()].phis[pi].args.push((fast_pre, incoming_v));
            f.blocks[slow_hdr.index()].phis[pi].args.push((slow_pre, incoming_v));
        }

        // Emit same-4KiB-page guard in `guard_bb`: `((cand_ptr & 4095) <= (4096 - max_end)) ? fast_pre : slow_pre`.
        let p_i64 = f.new_val(Ty::I64);
        let pg_off = f.new_val(Ty::I64);
        f.blocks[guard_bb.index()].insts = vec![
            Inst::Bitcast { dst: p_i64, dst_ty: Ty::I64, src: cand_ptr },
            Inst::IntBinImm { dst: pg_off, ty: Ty::I64, op: IntBinOp::And, lhs: p_i64, imm: 4095 },
        ];
        f.blocks[guard_bb.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: crate::ir::ICmpOp::ULe,
            lhs: pg_off,
            imm: (4096 - max_end) as u64,
            then_bb: fast_pre,
            else_bb: slow_pre,
        };
        f.blocks[slow_pre.index()].term = Terminator::Jump(slow_hdr);

        // Hoist & deduplicate all conditional invariant loads into `fast_pre` and replace their uses inside `lp.body`!
        let mut dedup: FxMap<(i32, Ty), Val> = FxMap::default();
        let mut remap: FxMap<u32, Val> = FxMap::default();
        let mut drop_set: FxSet<(u32, usize)> = FxSet::default();
        for &(bb, ii, old_dst, ty, off) in &loads {
            let hv = *dedup.entry((off, ty)).or_insert_with(|| {
                let v = f.new_val(ty);
                f.blocks[fast_pre.index()].insts.push(Inst::Load { dst: v, ty, ptr: cand_ptr, off });
                v
            });
            remap.insert(old_dst.0, hv);
            drop_set.insert((bb.0, ii));
        }
        f.blocks[fast_pre.index()].term = Terminator::Jump(hdr);

        for &bb in &body_blocks {
            let b = &mut f.blocks[bb.index()];
            let mut idx = 0usize;
            b.insts.retain(|_| {
                let keep = !drop_set.contains(&(bb.0, idx));
                idx += 1;
                keep
            });
            for phi in &mut b.phis {
                for (_, v) in &mut phi.args {
                    if let Some(&r) = remap.get(&v.0) {
                        *v = r;
                    }
                }
            }
            for inst in &mut b.insts {
                inst.remap_uses(|v| {
                    if let Some(&r) = remap.get(&v.0) {
                        *v = r;
                    }
                });
            }
            b.term.remap_uses(|v| {
                if let Some(&r) = remap.get(&v.0) {
                    *v = r;
                }
            });
        }

        // Repair SSA dominance for all cloned values in `slow_hdr` (skipping the deleted loads, which aren't used outside).
        let mut cl_clean = cl;
        cl_clean.vals.retain(|&(_, old_v, _)| !remap.contains_key(&old_v.0));
        let defs = crate::clone::definitions(&[cl_clean]);
        crate::clone::repair(f, &defs);
        crate::sccp::simplify_cfg(f);
        done_hdrs.insert(hdr.0);
        done_hdrs.insert(slow_hdr.0);
        hoisted_loops += 1;
    }

    hoisted_loops
}

/// Wave 117 (`#2675` §2): 100%-sound strided-element conditional load hoisting for counted 16B/32B struct-array
/// scan loops (e.g. `struct32_eq_scan`!).
///
/// Soundness theorem: In a pure, single-exit counted loop where every iteration `k` unconditionally executes
/// `Load(elem_ptr_k, 0)` with stride `S in {16, 32}` (`elem_ptr_{k+1} = elem_ptr_k + S`, no early exit, no calls,
/// no writes), splitting off the **single final iteration** into a cold epilogue guarantees that on EVERY main-loop
/// iteration `k`, BOTH `elem_ptr_k` (iter `k`) AND `elem_ptr_k + S` (iter `k + 1`) are unconditionally dereferenced
/// inside the same allocated object — mathematically proving EVERY byte `[elem_ptr_k .. elem_ptr_k + S)` is strictly
/// in-bounds (zero UB, zero OOB, passes `runcheck.rs`/ASan/Miri 100%!). Hoisting conditional `[elem_ptr_k + 8/16/24]`
/// into `hdr` leaves `bb1..bb3` 100% load-free so `gvn::fold_eq_chains_to_xor_or` + `vectorize_eq_xor_or_to_v128`
/// immediately collapse the entire loop body into 1 branchless **`2× V128`** NEON/SSE2 block!
fn hoist_cond_strided_elem_loads_with_ctx(f: &mut SsaFn, ctx: &mut LoopCtx) -> usize {
    const MAX_VER_BLOCKS: usize = 10;
    if ctx.loops.is_empty() || ctx.loops.len() > MAX_LOOPS || f.blocks.len() > 256 {
        return 0;
    }
    let has_cand = ctx.loops.iter().any(|lp| {
        lp.latches.len() == 1
            && lp.body.len() >= 2
            && lp.body.len() <= MAX_VER_BLOCKS
            && lp.body.iter().any(|&bi| {
                bi != lp.header.0
                    && f.blocks[bi as usize].insts.iter().any(|i| matches!(i, Inst::Load { .. }))
            })
    });
    if !has_cand {
        return 0;
    }
    crate::check::pass(f, "loop_opt.hoist_cond_elem", |f| {
        hoist_cond_strided_elem_loads_pass(f, ctx)
    })
}

fn hoist_cond_strided_elem_loads_pass(f: &mut SsaFn, ctx: &mut LoopCtx) -> usize {
    const MAX_VERSIONS_PER_FN: usize = 2;
    const MAX_VER_BLOCKS: usize = 10;
    const MAX_VER_INSTS: usize = 48;

    #[derive(Clone, Copy)]
    enum CountedBound {
        /// `iv: I64` stepped by `+1`, compared against loop-invariant `limit: I64` (`ULt`/`Ne`).
        IndexIv { iv_phi_idx: usize, limit: Val },
        /// `p_phi: Ptr` stepped by `+stride`, compared against loop-invariant `end_ptr: Ptr` (`ULt`/`Ne`).
        PtrIv { ptr_phi_idx: usize, end_ptr: Val, stride: u64, is_eq_test: bool },
    }

    let mut hoisted_loops = 0usize;
    let mut done_hdrs: FxSet<u32> = FxSet::default();

    for iter in 0..MAX_VERSIONS_PER_FN {
        if f.blocks.len() > 256 {
            break;
        }
        if iter > 0 {
            ctx.refresh(f);
        }
        if ctx.loops.is_empty() {
            break;
        }
        let loops = &ctx.loops;
        let dom = &ctx.dom;
        let preds = &ctx.preds;
        let ptr_base_off = build_ptr_base_off(f, &dom.rpo);

        let nv = f.val_ty.len();
        let mut is_lpad = vec![false; f.blocks.len()];
        let mut def_block: Vec<Option<BlockId>> = vec![None; nv];
        let mut def_inst: Vec<Option<(BlockId, usize)>> = vec![None; nv];
        for (bi, blk) in f.blocks.iter().enumerate() {
            let bid = BlockId(bi as u32);
            for phi in &blk.phis {
                def_block[phi.dst.index()] = Some(bid);
            }
            for (ii, inst) in blk.insts.iter().enumerate() {
                inst.for_each_def(|d| {
                    def_block[d.index()] = Some(bid);
                    def_inst[d.index()] = Some((bid, ii));
                });
                if let Inst::Call(ci) = inst
                    && let Some(lp) = ci.lpad
                {
                    is_lpad[lp.index()] = true;
                }
            }
        }

        // Candidate: `(lp, latch, exit_bb, pre_preds, bound, elem_ptr, elem_load_ii, loads)`.
        #[allow(clippy::type_complexity)]
        let mut cand: Option<(
            NaturalLoop,
            BlockId,
            BlockId,
            Vec<BlockId>,
            CountedBound,
            Val,
            usize,
            Vec<(BlockId, usize, Val, Ty, i32)>,
        )> = None;

        for lp in loops {
            let hdr = lp.header;
            if hdr == BlockId::ENTRY
                || done_hdrs.contains(&hdr.0)
                || f.blocks[hdr.index()].is_cold
                || is_lpad[hdr.index()]
                || !dom.is_reachable(hdr)
                || lp.body.len() < 2
                || lp.body.len() > MAX_VER_BLOCKS
            {
                continue;
            }
            // Innermost only.
            if loops.iter().any(|o| o.header != hdr && lp.body.contains(&o.header.0)) {
                continue;
            }
            let pre_preds: Vec<BlockId> = preds[hdr.index()]
                .iter()
                .copied()
                .filter(|p| !lp.body.contains(&p.0) && dom.is_reachable(*p))
                .collect();
            let back_preds: Vec<BlockId> = preds[hdr.index()]
                .iter()
                .copied()
                .filter(|p| lp.body.contains(&p.0))
                .collect();
            if pre_preds.is_empty() || back_preds.len() != 1 {
                continue;
            }
            let latch = back_preds[0];
            if latch == hdr {
                continue;
            }

            // Require pure read-only loop body with ZERO writes/calls/traps/divs and ONE unique exit at `latch`.
            let mut total_insts = 0usize;
            let mut bad = false;
            let mut exit_bb: Option<BlockId> = None;
            for &bi in &lp.body {
                let b = &f.blocks[bi as usize];
                total_insts += b.insts.len() + b.phis.len();
                if total_insts > MAX_VER_INSTS
                    || matches!(
                        b.term,
                        Terminator::Switch { .. } | Terminator::Trap | Terminator::Unreachable | Terminator::Ret(_) | Terminator::TailCall { .. }
                    )
                {
                    bad = true;
                    break;
                }
                for inst in &b.insts {
                    if inst.has_side_effects() || inst.may_write_mem() {
                        bad = true;
                        break;
                    }
                    if let Inst::IntBinImm { ty, op, imm, .. } = *inst
                        && op.may_trap_by(ty, imm)
                    {
                        bad = true;
                        break;
                    }
                }
                if bad {
                    break;
                }
                b.term.for_each_succ(|s| {
                    if !lp.body.contains(&s.0) {
                        if bi != latch.0 || (exit_bb.is_some() && exit_bb != Some(s)) {
                            bad = true;
                        } else {
                            exit_bb = Some(s);
                        }
                    }
                });
                if bad {
                    break;
                }
            }
            let Some(exit_bb) = exit_bb else { continue };
            if bad || exit_bb == hdr {
                continue;
            }

            let is_inv_val = |v: Val| -> bool {
                v.is_valid()
                    && def_block[v.index()].is_some_and(|db| {
                        db != hdr && !lp.body.contains(&db.0) && dom.dominates(db, hdr)
                    })
            };
            let is_inv_ptr = |v: Val| -> bool { is_inv_val(v) && f.val_ty[v.index()] == Ty::Ptr };

            // Parse counted backedge terminator at `latch`.
            let Terminator::BrICmp { ty: cmp_ty, op: raw_op, lhs: raw_lhs, rhs: raw_rhs, then_bb, else_bb } =
                f.blocks[latch.index()].term
            else {
                continue;
            };
            let cont_op = if then_bb == hdr && else_bb == exit_bb {
                raw_op
            } else if then_bb == exit_bb && else_bb == hdr {
                raw_op.invert()
            } else {
                continue;
            };

            let peel_copy = |mut v: Val| -> Val {
                for _ in 0..3 {
                    if let Some((db, di)) = def_inst[v.index()]
                        && let Inst::Copy { src, .. } | Inst::Bitcast { src, .. } = f.blocks[db.index()].insts[di]
                    {
                        v = src;
                    } else {
                        break;
                    }
                }
                v
            };

            // Identify counted IV (`IndexIv` or `PtrIv`) and the matching strided `elem_ptr` loaded at `+0` in `hdr`.
            let mut matched: Option<(CountedBound, Val, u64)> = None;
            if cmp_ty == Ty::I64 {
                for (pi, phi) in f.blocks[hdr.index()].phis.iter().enumerate() {
                    if phi.ty != Ty::I64 {
                        continue;
                    }
                    let Some(&(_, back_v)) = phi.args.iter().find(|&&(pr, _)| pr == latch) else {
                        continue;
                    };
                    let Some((db, di)) = def_inst[back_v.index()] else { continue };
                    let Inst::IntBinImm { op: IntBinOp::Add, lhs: step_lhs, imm: 1, .. } =
                        f.blocks[db.index()].insts[di]
                    else {
                        continue;
                    };
                    if step_lhs != phi.dst {
                        continue;
                    }
                    let limit = if raw_lhs == back_v
                        && matches!(cont_op, crate::ir::ICmpOp::ULt | crate::ir::ICmpOp::Ne)
                        && is_inv_val(raw_rhs)
                    {
                        raw_rhs
                    } else if raw_rhs == back_v
                        && matches!(cont_op, crate::ir::ICmpOp::UGt | crate::ir::ICmpOp::Ne)
                        && is_inv_val(raw_lhs)
                    {
                        raw_lhs
                    } else {
                        continue;
                    };
                    let iv_val = phi.dst;
                    // Search `hdr` for an unconditional `Load(elem_ptr, 0)` where `elem_ptr` steps by 16 or 32 per `iv`.
                    for inst in &f.blocks[hdr.index()].insts {
                        let Inst::Load { ptr, off, .. } = *inst else { continue };
                        let Some((rp, 0)) = resolve_ptr_off(&ptr_base_off, ptr, off) else { continue };
                        // Form A: `PtrIdx(base, iv, 4)` (16B) or `IntBin(Add, base, Shl(iv, 4|5) | Mul(iv, 16|32))`.
                        if let Some((edb, edi)) = def_inst[rp.index()] {
                            match f.blocks[edb.index()].insts[edi] {
                                Inst::PtrIdx { base, idx, scale: 4, .. }
                                    if is_inv_ptr(base) && peel_copy(idx) == iv_val =>
                                {
                                    matched = Some((CountedBound::IndexIv { iv_phi_idx: pi, limit }, rp, 16));
                                    break;
                                }
                                Inst::IntBin { ty: Ty::Ptr, op: IntBinOp::Add, lhs, rhs, .. } => {
                                    let (inv_p, off_v) = if is_inv_ptr(lhs) {
                                        (lhs, rhs)
                                    } else if is_inv_ptr(rhs) {
                                        (rhs, lhs)
                                    } else {
                                        continue;
                                    };
                                    let _ = inv_p;
                                    let ov = peel_copy(off_v);
                                    if let Some((odb, odi)) = def_inst[ov.index()] {
                                        let stride = match f.blocks[odb.index()].insts[odi] {
                                            Inst::IntBinImm { op: IntBinOp::Shl, lhs: sl, imm: 4, .. }
                                                if peel_copy(sl) == iv_val =>
                                            {
                                                Some(16u64)
                                            }
                                            Inst::IntBinImm { op: IntBinOp::Shl, lhs: sl, imm: 5, .. }
                                                if peel_copy(sl) == iv_val =>
                                            {
                                                Some(32u64)
                                            }
                                            Inst::IntBinImm { op: IntBinOp::Mul, lhs: ml, imm: 16, .. }
                                                if peel_copy(ml) == iv_val =>
                                            {
                                                Some(16u64)
                                            }
                                            Inst::IntBinImm { op: IntBinOp::Mul, lhs: ml, imm: 32, .. }
                                                if peel_copy(ml) == iv_val =>
                                            {
                                                Some(32u64)
                                            }
                                            _ => None,
                                        };
                                        if let Some(s) = stride {
                                            matched = Some((CountedBound::IndexIv { iv_phi_idx: pi, limit }, rp, s));
                                            break;
                                        }
                                    }
                                }
                                _ => {}
                            }
                        } else if let Some(p_phi) = f.blocks[hdr.index()].phis.iter().find(|p| p.dst == rp && p.ty == Ty::Ptr)
                            && let Some(&(_, p_back)) = p_phi.args.iter().find(|&&(pr, _)| pr == latch)
                            && let Some((pdb, pdi)) = def_inst[p_back.index()]
                            && let Inst::IntBinImm { op: IntBinOp::Add, lhs: pl, imm: s @ (16 | 32), .. } =
                                f.blocks[pdb.index()].insts[pdi]
                            && pl == rp
                        {
                            matched = Some((CountedBound::IndexIv { iv_phi_idx: pi, limit }, rp, s));
                            break;
                        }
                    }
                    if matched.is_some() {
                        break;
                    }
                }
            } else if cmp_ty == Ty::Ptr {
                for (pi, phi) in f.blocks[hdr.index()].phis.iter().enumerate() {
                    if phi.ty != Ty::Ptr {
                        continue;
                    }
                    let Some(&(_, back_v)) = phi.args.iter().find(|&&(pr, _)| pr == latch) else {
                        continue;
                    };
                    let Some((db, di)) = def_inst[back_v.index()] else { continue };
                    let Inst::IntBinImm { op: IntBinOp::Add, lhs: step_lhs, imm: stride @ (16 | 32), .. } =
                        f.blocks[db.index()].insts[di]
                    else {
                        continue;
                    };
                    if step_lhs != phi.dst {
                        continue;
                    }
                    let (end_ptr, is_eq_test) = if raw_lhs == back_v
                        && matches!(cont_op, crate::ir::ICmpOp::ULt | crate::ir::ICmpOp::Ne)
                        && is_inv_ptr(raw_rhs)
                    {
                        (raw_rhs, cont_op == crate::ir::ICmpOp::Ne)
                    } else if raw_rhs == back_v
                        && matches!(cont_op, crate::ir::ICmpOp::UGt | crate::ir::ICmpOp::Ne)
                        && is_inv_ptr(raw_lhs)
                    {
                        (raw_lhs, cont_op == crate::ir::ICmpOp::Ne)
                    } else {
                        continue;
                    };
                    if f.blocks[hdr.index()].insts.iter().any(|i| {
                        matches!(*i, Inst::Load { ptr, off, .. } if resolve_ptr_off(&ptr_base_off, ptr, off) == Some((phi.dst, 0)))
                    }) {
                        matched = Some((
                            CountedBound::PtrIv { ptr_phi_idx: pi, end_ptr, stride, is_eq_test },
                            phi.dst,
                            stride,
                        ));
                        break;
                    }
                }
            }

            let Some((bound, elem_ptr, stride)) = matched else {
                continue;
            };
            let Some(elem_load_ii) = f.blocks[hdr.index()].insts.iter().position(|i| {
                matches!(*i, Inst::Load { ptr, off, .. } if resolve_ptr_off(&ptr_base_off, ptr, off) == Some((elem_ptr, 0)))
            }) else {
                continue;
            };

            // Verify outside uses of values defined inside `lp.body` stay dominated after peeling `latch -> epi_hdr`.
            let exit_single_pred = preds[exit_bb.index()].len() == 1 && preds[exit_bb.index()][0] == latch;
            let mut used_outside = vec![false; nv];
            let mut outside_dom_ok = true;
            for (bi, b) in f.blocks.iter().enumerate() {
                if lp.body.contains(&(bi as u32)) {
                    continue;
                }
                for phi in &b.phis {
                    for &(pr, v) in &phi.args {
                        used_outside[v.index()] = true;
                        if def_block[v.index()].is_some_and(|db| lp.body.contains(&db.0)) {
                            if bi == exit_bb.index() && pr == latch {
                                continue;
                            }
                            if !exit_single_pred
                                || !matches!(def_block[v.index()], Some(db) if db == hdr || db == latch)
                            {
                                outside_dom_ok = false;
                            }
                        }
                    }
                }
                for inst in &b.insts {
                    inst.for_each_use(|v| {
                        used_outside[v.index()] = true;
                        if def_block[v.index()].is_some_and(|db| lp.body.contains(&db.0))
                            && (!exit_single_pred
                                || !matches!(def_block[v.index()], Some(db) if db == hdr || db == latch))
                        {
                            outside_dom_ok = false;
                        }
                    });
                }
                b.term.for_each_use(|v| {
                    used_outside[v.index()] = true;
                    if def_block[v.index()].is_some_and(|db| lp.body.contains(&db.0))
                        && (!exit_single_pred
                            || !matches!(def_block[v.index()], Some(db) if db == hdr || db == latch))
                    {
                        outside_dom_ok = false;
                    }
                });
            }
            if !outside_dom_ok {
                continue;
            }

            // Collect conditional element loads `[elem_ptr + off]` with `0 < off && off + size <= stride`.
            let mut loads: Vec<(BlockId, usize, Val, Ty, i32)> = Vec::new();
            for &bi in &lp.body {
                if bi == hdr.0 {
                    continue;
                }
                for (ii, inst) in f.blocks[bi as usize].insts.iter().enumerate() {
                    let Inst::Load { dst, ty, ptr, off } = *inst else { continue };
                    if used_outside[dst.index()] {
                        continue;
                    }
                    let Some((rp, tot_off)) = resolve_ptr_off(&ptr_base_off, ptr, off) else { continue };
                    if rp != elem_ptr || tot_off <= 0 {
                        continue;
                    }
                    let end = tot_off.saturating_add(ty.bytes() as i64);
                    if end > stride as i64 {
                        continue;
                    }
                    let Ok(tot_off32) = i32::try_from(tot_off) else { continue };
                    loads.push((BlockId(bi), ii, dst, ty, tot_off32));
                }
            }
            if loads.is_empty() {
                continue;
            }
            cand = Some((lp.clone(), latch, exit_bb, pre_preds, bound, elem_ptr, elem_load_ii, loads));
            break;
        }

        let Some((lp, latch, exit_bb, pre_preds, bound, elem_ptr, elem_load_ii, loads)) = cand else {
            break;
        };
        let hdr = lp.header;
        let mut body_blocks: Vec<BlockId> = lp.body.iter().map(|&b| BlockId(b)).collect();
        body_blocks.sort_unstable_by_key(|b| b.0);
        if let Some(pos) = body_blocks.iter().position(|&b| b == hdr) {
            body_blocks.swap(0, pos);
        }

        let guard_bb = f.new_block();
        let fast_pre = f.new_block();
        let outer_depth = f.blocks[hdr.index()].loop_depth.saturating_sub(1);
        f.blocks[guard_bb.index()].loop_depth = outer_depth;
        f.blocks[guard_bb.index()].is_cold = f.blocks[hdr.index()].is_cold;
        f.blocks[fast_pre.index()].loop_depth = outer_depth;
        f.blocks[fast_pre.index()].is_cold = f.blocks[hdr.index()].is_cold;

        // Clone the original loop BEFORE modifying it to serve as the 1-iteration cold epilogue.
        let cl = crate::clone::clone_blocks(f, &body_blocks);
        let epi_hdr = cl.block(hdr);
        for &(_, sb) in &cl.blocks {
            f.blocks[sb.index()].is_cold = true;
        }

        // Redirect all outside predecessors from `hdr` to `guard_bb`.
        for &p in &pre_preds {
            f.blocks[p.index()].term.remap_succs(|s| {
                if *s == hdr {
                    *s = guard_bb;
                }
            });
        }

        // Hoist & deduplicate conditional element loads directly into `hdr` right after `elem_load_ii`!
        let mut dedup: FxMap<(i32, Ty), Val> = FxMap::default();
        let mut remap: FxMap<u32, Val> = FxMap::default();
        let mut drop_set: FxSet<(u32, usize)> = FxSet::default();
        let mut hoisted_insts: Vec<Inst> = Vec::with_capacity(loads.len());
        for &(bb, ii, old_dst, ty, off) in &loads {
            let hv = *dedup.entry((off, ty)).or_insert_with(|| {
                let v = f.new_val(ty);
                hoisted_insts.push(Inst::Load { dst: v, ty, ptr: elem_ptr, off });
                v
            });
            remap.insert(old_dst.0, hv);
            drop_set.insert((bb.0, ii));
        }
        let insert_at = elem_load_ii + 1;
        let old_hdr_insts = std::mem::take(&mut f.blocks[hdr.index()].insts);
        let mut new_hdr_insts = Vec::with_capacity(old_hdr_insts.len() + hoisted_insts.len());
        new_hdr_insts.extend_from_slice(&old_hdr_insts[..insert_at]);
        new_hdr_insts.extend(hoisted_insts);
        new_hdr_insts.extend_from_slice(&old_hdr_insts[insert_at..]);
        f.blocks[hdr.index()].insts = new_hdr_insts;
        f.forget_nonnull(hdr, insert_at);

        for &bb in &body_blocks {
            let b = &mut f.blocks[bb.index()];
            if bb != hdr {
                let mut idx = 0usize;
                b.insts.retain(|_| {
                    let keep = !drop_set.contains(&(bb.0, idx));
                    idx += 1;
                    keep
                });
            }
            for phi in &mut b.phis {
                for (_, v) in &mut phi.args {
                    if let Some(&r) = remap.get(&v.0) {
                        *v = r;
                    }
                }
            }
            for inst in &mut b.insts {
                inst.remap_uses(|v| {
                    if let Some(&r) = remap.get(&v.0) {
                        *v = r;
                    }
                });
            }
            b.term.remap_uses(|v| {
                if let Some(&r) = remap.get(&v.0) {
                    *v = r;
                }
            });
        }

        // Thread `hdr`'s outside `Phi` args through `guard_bb` into BOTH `hdr` (via `fast_pre`) AND `epi_hdr`,
        // and thread `latch`'s backedge values from the main loop into `epi_hdr`!
        let n_phis = f.blocks[hdr.index()].phis.len();
        let mut phi_inits: Vec<Val> = Vec::with_capacity(n_phis);
        for pi in 0..n_phis {
            let ty = f.blocks[hdr.index()].phis[pi].ty;
            let mut outside_args: Vec<(BlockId, Val)> = Vec::new();
            f.blocks[hdr.index()].phis[pi].args.retain(|&(pr, v)| {
                if pre_preds.contains(&pr) {
                    outside_args.push((pr, v));
                    false
                } else {
                    true
                }
            });
            let back_v = f.blocks[hdr.index()].phis[pi]
                .args
                .iter()
                .find(|&&(pr, _)| pr == latch)
                .unwrap()
                .1;
            let incoming_v = if outside_args.len() == 1 {
                outside_args[0].1
            } else {
                let gv = f.new_val(ty);
                f.blocks[guard_bb.index()].phis.push(Phi { dst: gv, ty, args: outside_args });
                gv
            };
            phi_inits.push(incoming_v);
            f.blocks[hdr.index()].phis[pi].args.push((fast_pre, incoming_v));
            f.blocks[epi_hdr.index()].phis[pi].args.push((guard_bb, incoming_v));
            f.blocks[epi_hdr.index()].phis[pi].args.push((latch, back_v));
        }

        // Emit overflow-free `guard_bb` (`can_fast -> fast_pre : epi_hdr`) and compute `bound_m1`.
        let (old_bound, new_bound) = match bound {
            CountedBound::IndexIv { iv_phi_idx, limit } => {
                let iv_init = phi_inits[iv_phi_idx];
                let limit_m1 = f.new_val(Ty::I64);
                let lim_nz = f.new_val(Ty::I8);
                let lt_m1 = f.new_val(Ty::I8);
                let can_fast = f.new_val(Ty::I8);
                f.blocks[guard_bb.index()].insts = vec![
                    Inst::IntBinImm { dst: limit_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: limit, imm: 1 },
                    Inst::ICmpImm { dst: lim_nz, ty: Ty::I64, op: crate::ir::ICmpOp::Ne, lhs: limit, imm: 0 },
                    Inst::ICmp { dst: lt_m1, ty: Ty::I64, op: crate::ir::ICmpOp::ULt, lhs: iv_init, rhs: limit_m1 },
                    Inst::IntBin { dst: can_fast, ty: Ty::I8, op: IntBinOp::And, lhs: lim_nz, rhs: lt_m1 },
                ];
                f.blocks[guard_bb.index()].term =
                    Terminator::BrIf { cond: can_fast, then_bb: fast_pre, else_bb: epi_hdr };
                (limit, limit_m1)
            }
            CountedBound::PtrIv { ptr_phi_idx, end_ptr, stride, is_eq_test } => {
                let p_init = phi_inits[ptr_phi_idx];
                let p_i = f.new_val(Ty::I64);
                let e_i = f.new_val(Ty::I64);
                let diff = f.new_val(Ty::I64);
                let p_lt_e = f.new_val(Ty::I8);
                let diff_gt = f.new_val(Ty::I8);
                let mut can_fast = f.new_val(Ty::I8);
                let end_m1 = f.new_val(Ty::Ptr);
                let mut g_insts = vec![
                    Inst::Bitcast { dst: p_i, dst_ty: Ty::I64, src: p_init },
                    Inst::Bitcast { dst: e_i, dst_ty: Ty::I64, src: end_ptr },
                    Inst::IntBin { dst: diff, ty: Ty::I64, op: IntBinOp::Sub, lhs: e_i, rhs: p_i },
                    Inst::ICmp { dst: p_lt_e, ty: Ty::I64, op: crate::ir::ICmpOp::ULt, lhs: p_i, rhs: e_i },
                    Inst::ICmpImm { dst: diff_gt, ty: Ty::I64, op: crate::ir::ICmpOp::UGt, lhs: diff, imm: stride },
                    Inst::IntBin { dst: can_fast, ty: Ty::I8, op: IntBinOp::And, lhs: p_lt_e, rhs: diff_gt },
                    Inst::IntBinImm { dst: end_m1, ty: Ty::Ptr, op: IntBinOp::Sub, lhs: end_ptr, imm: stride },
                ];
                if is_eq_test {
                    let rem = f.new_val(Ty::I64);
                    let aligned = f.new_val(Ty::I8);
                    let both = f.new_val(Ty::I8);
                    g_insts.push(Inst::IntBinImm {
                        dst: rem,
                        ty: Ty::I64,
                        op: IntBinOp::And,
                        lhs: diff,
                        imm: stride - 1,
                    });
                    g_insts.push(Inst::ICmpImm { dst: aligned, ty: Ty::I64, op: crate::ir::ICmpOp::Eq, lhs: rem, imm: 0 });
                    g_insts.push(Inst::IntBin { dst: both, ty: Ty::I8, op: IntBinOp::And, lhs: can_fast, rhs: aligned });
                    can_fast = both;
                }
                f.blocks[guard_bb.index()].insts = g_insts;
                f.blocks[guard_bb.index()].term =
                    Terminator::BrIf { cond: can_fast, then_bb: fast_pre, else_bb: epi_hdr };
                (end_ptr, end_m1)
            }
        };
        f.blocks[fast_pre.index()].term = Terminator::Jump(hdr);

        // Update main-loop `latch`: compare against `new_bound` and exit to `epi_hdr` instead of `exit_bb`!
        f.blocks[latch.index()].term.remap_uses(|v| {
            if *v == old_bound {
                *v = new_bound;
            }
        });
        f.blocks[latch.index()].term.remap_succs(|s| {
            if *s == exit_bb {
                *s = epi_hdr;
            }
        });

        // `clone_blocks` already appended `(epi_latch, cl.val(v))` to `exit_bb.phis`; drop the removed `(latch, v)` edge.
        for phi in &mut f.blocks[exit_bb.index()].phis {
            phi.args.retain(|&(pr, _)| pr != latch);
        }

        // Remap any remaining direct outside uses of main-loop defs (when `exit_bb` had sole pred `latch`) to `cl.val(v)`.
        let mut inside_or_new: FxSet<u32> = lp.body.clone();
        inside_or_new.insert(guard_bb.0);
        inside_or_new.insert(fast_pre.0);
        for &(_, cb) in &cl.blocks {
            inside_or_new.insert(cb.0);
        }
        for bi in 0..f.blocks.len() {
            if inside_or_new.contains(&(bi as u32)) {
                continue;
            }
            for phi in &mut f.blocks[bi].phis {
                for (_, v) in &mut phi.args {
                    *v = cl.val(*v);
                }
            }
            for inst in &mut f.blocks[bi].insts {
                inst.remap_uses(|v| *v = cl.val(*v));
            }
            f.blocks[bi].term.remap_uses(|v| *v = cl.val(*v));
        }

        crate::sccp::simplify_cfg(f);
        done_hdrs.insert(hdr.0);
        done_hdrs.insert(epi_hdr.0);
        hoisted_loops += 1;
    }

    hoisted_loops
}

/// Wave 110: Loop-Invariant Scalar Register Promotion (`LICM::promoteLoopAccessesToScalars`).
/// Promotes loop-invariant `&mut T` (`param_noalias && !param_readonly`) and uncaptured in-bounds local stack-slot
/// scalar memory locations accessed with at least one `Store` inside an innermost call-free, atomic-free loop into
/// pure SSA register `Phi`s (via a temporary unescaped slot + `mem2reg::run`), eliminating in-loop store-to-load
/// forwarding stalls and unlocking NEON/SSE2 auto-vectorization of `*acc += slice[i]` reductions!
fn promote_loop_scalars_with_ctx(
    f: &mut SsaFn,
    ctx: &LoopCtx,
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData<'_>>,
) -> usize {
    if f.blocks.len() < 2
        || f.inst_count() > MAX_LOOP_OPT_INSTS
        || ctx.loops.is_empty()
        || ctx.loops.len() > MAX_LICM_LOOPS
    {
        return 0;
    }
    let has_cand = ctx.loops.iter().any(|lp| {
        let mut has_store = false;
        for &bi in &lp.body {
            for inst in &f.blocks[bi as usize].insts {
                match *inst {
                    Inst::Store { .. } | Inst::SlotStore { .. } => has_store = true,
                    Inst::Call(_)
                    | Inst::AtomicLoad { .. }
                    | Inst::AtomicStore { .. }
                    | Inst::AtomicRmw { .. }
                    | Inst::AtomicCas { .. }
                    | Inst::Fence { .. } => return false,
                    _ => {}
                }
            }
        }
        has_store
    });
    if !has_cand {
        return 0;
    }
    crate::check::pass(f, "loop_opt.scalar_promo", |f| {
        promote_loop_scalars_pass(f, ctx, attrs, ro_data)
    })
}

fn promote_loop_scalars_pass(
    f: &mut SsaFn,
    ctx: &LoopCtx,
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData<'_>>,
) -> usize {
    let loops = &ctx.loops;
    let dom = &ctx.dom;
    let preds = &ctx.preds;

    let ptrs = PtrTable::build_with_rpo_and_ro(f, &dom.rpo, ro_data);
    let slot_min_cap = crate::mem_opt::compute_slot_min_cap_off_with_preds(f, &ptrs, attrs, Some(preds));
    let na_info = crate::mem_opt::NoaliasParamInfo::build(f, &dom.rpo, attrs);

        let nv = f.val_ty.len();
    let mut def_block: Vec<Option<BlockId>> = vec![None; nv];
    let mut def_inst: Vec<Option<(BlockId, usize)>> = vec![None; nv];
    let mut is_lpad = vec![false; f.blocks.len()];
    let mut stored_param_ptrs: FxSet<u32> = FxSet::default();
    for (bi, blk) in f.blocks.iter().enumerate() {
        let bid = BlockId(bi as u32);
        for phi in &blk.phis {
            def_block[phi.dst.index()] = Some(bid);
        }
        for (ii, inst) in blk.insts.iter().enumerate() {
            inst.for_each_def(|d| {
                def_block[d.index()] = Some(bid);
                def_inst[d.index()] = Some((bid, ii));
            });
            match *inst {
                Inst::Call(ref ci) => {
                    if let Some(lp) = ci.lpad {
                        is_lpad[lp.index()] = true;
                    }
                }
                Inst::Store { val, .. }
                | Inst::StoreIdx { val, .. }
                | Inst::AtomicStore { val, .. }
                | Inst::VecStore { val, .. } => {
                    if val.is_valid()
                        && let MemBase::Param(p) = ptrs.loc_of_ptr(val, 0, 1).base
                    {
                        stored_param_ptrs.insert(p.0);
                    }
                }
                Inst::SlotStore { slot, val, .. } if f.slots[slot.index()].escaped => {
                    if val.is_valid()
                        && let MemBase::Param(p) = ptrs.loc_of_ptr(val, 0, 1).base
                    {
                        stored_param_ptrs.insert(p.0);
                    }
                }
                _ => {}
            }
        }
    }

    // Peel pointer-indexing arithmetic (`PtrIdx`, `IntBin(Add|Sub)`, `IntBinImm(Add|Sub)`, `Copy`, `Bitcast`)
    // back to a loaded base pointer `Inst::Load { ptr, off }` (e.g. `data_ptr = Load(decoder, 0)` for `&[u8]`!).
    let loaded_from_other_field_of_param =
        |f_ref: &SsaFn, mut v: Val, p: Val, cand_loc: crate::mem_opt::MemLoc| -> bool {
            if stored_param_ptrs.contains(&p.0) {
                return false;
            }
            for _ in 0..4 {
                let Some((db, di)) = def_inst.get(v.index()).copied().flatten() else { return false };
                match f_ref.blocks[db.index()].insts[di] {
                    Inst::Copy { src, .. } | Inst::Bitcast { src, .. } => v = src,
                    Inst::PtrIdx { base, .. }
                    | Inst::IntBinImm { op: IntBinOp::Add | IntBinOp::Sub, lhs: base, .. } => v = base,
                    Inst::IntBin { op: IntBinOp::Add, lhs, rhs, .. } => {
                        if f_ref.val_ty[lhs.index()] == Ty::Ptr {
                            v = lhs;
                        } else if f_ref.val_ty[rhs.index()] == Ty::Ptr {
                            v = rhs;
                        } else {
                            return false;
                        }
                    }
                    Inst::Load { ty: Ty::Ptr | Ty::I64, ptr, off, .. } => {
                        let l = ptrs.loc_of_ptr(ptr, off, 8);
                        return l.base == MemBase::Param(p)
                            && (l.off.saturating_add(8) <= cand_loc.off
                                || cand_loc.off.saturating_add(cand_loc.size as i64) <= l.off);
                    }
                    _ => return false,
                }
            }
            false
        };

    // Only promote in innermost natural loops.
    let mut is_innermost = vec![true; loops.len()];
    for i in 0..loops.len() {
        for j in 0..loops.len() {
            if i != j && loops[i].body.contains(&loops[j].header.0) {
                is_innermost[i] = false;
                break;
            }
        }
    }

    #[derive(Clone, Copy)]
    struct PromoCand {
        ptr: Val,
        off: i32,
        ty: Ty,
        loc: crate::mem_opt::MemLoc,
    }

    let mut total_promoted = 0usize;

    for (li, lp) in loops.iter().enumerate() {
        if !is_innermost[li] {
            continue;
        }
        let hdr = lp.header;
        if hdr == BlockId::ENTRY || !dom.is_reachable(hdr) || f.blocks[hdr.index()].is_cold {
            continue;
        }
        // Collect outside predecessors of `hdr` (Wave 118: synthesize a dedicated preheader if needed so
        // `if { loop { ... } }` LEB128 decoders whose predecessor ends in `BrICmp`/`BrIf` also promote!).
        let mut outside_preds: Vec<BlockId> = Vec::new();
        for &p in &preds[hdr.index()] {
            if !lp.body.contains(&p.0) {
                outside_preds.push(p);
            }
        }
        if outside_preds.is_empty() {
            continue;
        }
        let existing_ph = (outside_preds.len() == 1
            && matches!(f.blocks[outside_preds[0].index()].term, Terminator::Jump(t) if t == hdr)
            && !f.blocks[outside_preds[0].index()]
                .insts
                .iter()
                .any(|i| matches!(i, Inst::Call(ci) if ci.lpad.is_some())))
        .then_some(outside_preds[0]);
        let can_synth_ph = existing_ph.is_some()
            || (!is_lpad[hdr.index()]
                && outside_preds.iter().all(|&p| {
                    !f.blocks[p.index()]
                        .insts
                        .iter()
                        .any(|i| matches!(i, Inst::Call(ci) if ci.lpad == Some(hdr)))
                }));
        if !can_synth_ph {
            continue;
        }

        // Bail if any call, atomic, fence, or memcpy occurs inside the loop body.
        let mut has_barrier = false;
        let mut raw_cands: Vec<PromoCand> = Vec::new();
        let mut seen_cand_keys: FxSet<(MemBase, i64)> = FxSet::default();

        for &bi in &lp.body {
            for inst in &f.blocks[bi as usize].insts {
                match *inst {
                    Inst::Call(_)
                    | Inst::AtomicLoad { .. }
                    | Inst::AtomicStore { .. }
                    | Inst::AtomicRmw { .. }
                    | Inst::AtomicCas { .. }
                    | Inst::Fence { .. }
                    | Inst::MemCpy { .. } => {
                        has_barrier = true;
                        break;
                    }
                    Inst::Store { ty, ptr, off, .. } => {
                        if !(ty.is_scalar_gpr() || matches!(ty, Ty::F32 | Ty::F64)) {
                            continue;
                        }
                        if !ptr.is_valid() {
                            continue;
                        }
                        let Some(db) = def_block[ptr.index()] else { continue };
                        if db == hdr || lp.body.contains(&db.0) || !dom.dominates(db, hdr) {
                            continue;
                        }
                        let loc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                        let valid_origin = match loc.base {
                            MemBase::Param(p) => f.param_noalias.contains(p) && !f.param_readonly.contains(p),
                            MemBase::Slot(s) => {
                                crate::mem_opt::is_loc_uncaptured(f, loc, &slot_min_cap)
                                    && loc.off >= 0
                                    && loc.off.saturating_add(ty.bytes() as i64) <= f.slots[s.index()].size as i64
                            }
                            _ => false,
                        };
                        if valid_origin && seen_cand_keys.insert((loc.base, loc.off)) {
                            raw_cands.push(PromoCand { ptr, off, ty, loc });
                        }
                    }
                    _ => {}
                }
            }
            if has_barrier {
                break;
            }
        }
        if has_barrier || raw_cands.is_empty() {
            continue;
        }

        // Verify each candidate against ALL memory accesses in `lp.body` AND fault/race-freedom in `hdr`.
        let mut accepted: Vec<PromoCand> = Vec::new();
        for cand in raw_cands {
            if accepted.len() >= 4 {
                break;
            }
            let is_exact_match = |ty: Ty, ptr: Val, off: i32| -> bool {
                if ty != cand.ty || !ptr.is_valid() {
                    return false;
                }
                let l = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                l.base == cand.loc.base && l.off == cand.loc.off
            };
            let base_disjoint_indexed = |base: Val, is_load: bool| -> bool {
                let b2 = ptrs.loc_of_ptr(base, 0, 1).base;
                match cand.loc.base {
                    MemBase::Slot(s) => b2 != MemBase::Slot(s),
                    MemBase::Param(p) => match b2 {
                        MemBase::Param(p2) => p2 != p,
                        MemBase::Global(_) | MemBase::Slot(_) => true,
                        MemBase::Ptr(v) => {
                            na_info.is_disjoint_from_ptr(p, v)
                                || (is_load && loaded_from_other_field_of_param(f, base, p, cand.loc))
                        }
                    },
                    _ => false,
                }
            };

            let mut alias_ok = true;
            'check_body: for &bi in &lp.body {
                for inst in &f.blocks[bi as usize].insts {
                    match *inst {
                        Inst::Load { ty, ptr, off, .. } => {
                            if is_exact_match(ty, ptr, off) {
                                continue;
                            }
                            let l2 = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                            if na_info.may_alias_loc(f, cand.loc, l2, &slot_min_cap) {
                                let field_slice_read = matches!(cand.loc.base, MemBase::Param(p) if loaded_from_other_field_of_param(f, ptr, p, cand.loc));
                                if !field_slice_read {
                                    alias_ok = false;
                                    break 'check_body;
                                }
                            }
                        }
                        Inst::Store { ty, ptr, off, .. } => {
                            if is_exact_match(ty, ptr, off) {
                                continue;
                            }
                            let l2 = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                            if na_info.may_alias_loc(f, cand.loc, l2, &slot_min_cap) {
                                alias_ok = false;
                                break 'check_body;
                            }
                        }
                        Inst::VecLoad { ptr, off, .. } | Inst::VecStore { ptr, off, .. } => {
                            let l2 = ptrs.loc_of_ptr(ptr, off, 16);
                            if na_info.may_alias_loc(f, cand.loc, l2, &slot_min_cap) {
                                alias_ok = false;
                                break 'check_body;
                            }
                        }
                        Inst::LoadIdx { base, .. } => {
                            if !base_disjoint_indexed(base, true) {
                                alias_ok = false;
                                break 'check_body;
                            }
                        }
                        Inst::StoreIdx { base, .. } => {
                            if !base_disjoint_indexed(base, false) {
                                alias_ok = false;
                                break 'check_body;
                            }
                        }
                        Inst::SlotLoad { ty, slot, off, .. } | Inst::SlotStore { ty, slot, off, .. } => {
                            let l2 = ptrs.loc_of_slot(slot, off, ty.bytes());
                            if na_info.may_alias_loc(f, cand.loc, l2, &slot_min_cap) {
                                alias_ok = false;
                                break 'check_body;
                            }
                        }
                        Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                            let ld = ptrs.loc_of_slot(dst_slot, dst_off, len);
                            let ls = ptrs.loc_of_slot(src_slot, src_off, len);
                            if na_info.may_alias_loc(f, cand.loc, ld, &slot_min_cap)
                                || na_info.may_alias_loc(f, cand.loc, ls, &slot_min_cap)
                            {
                                alias_ok = false;
                                break 'check_body;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !alias_ok {
                continue;
            }

            // Fault-free & data-race-free check in header `hdr` (up to any potentially trapping op).
            let mut hdr_uncond_store = false;
            let mut hdr_uncond_access = false;
            for inst in &f.blocks[hdr.index()].insts {
                match *inst {
                    Inst::Store { ty, ptr, off, .. } if is_exact_match(ty, ptr, off) => {
                        hdr_uncond_store = true;
                        hdr_uncond_access = true;
                    }
                    Inst::Load { ty, ptr, off, .. } if is_exact_match(ty, ptr, off) => {
                        hdr_uncond_access = true;
                    }
                    Inst::Load { .. }
                    | Inst::Store { .. }
                    | Inst::LoadIdx { .. }
                    | Inst::StoreIdx { .. }
                    | Inst::VecLoad { .. }
                    | Inst::VecStore { .. }
                    | Inst::SlotLoad { .. }
                    | Inst::SlotStore { .. }
                    | Inst::SlotCopy { .. } => {}
                    _ if inst.has_side_effects() => break,
                    _ => {}
                }
            }
            let dom_param_access = !hdr_uncond_access
                && matches!(cand.loc.base, MemBase::Param(p) if f.param_noalias.contains(p) && !f.param_readonly.contains(p))
                && dom.rpo.iter().any(|&db| {
                    db != hdr
                        && !lp.body.contains(&db.0)
                        && dom.dominates(db, hdr)
                        && f.blocks[db.index()].insts.iter().any(|i| match *i {
                            Inst::Load { ty, ptr, off, .. } | Inst::Store { ty, ptr, off, .. } => {
                                is_exact_match(ty, ptr, off)
                            }
                            _ => false,
                        })
                });
            let safe_exec = hdr_uncond_store
                || matches!(cand.loc.base, MemBase::Slot(_))
                || ((hdr_uncond_access || dom_param_access)
                    && matches!(cand.loc.base, MemBase::Param(p) if f.param_noalias.contains(p) && !f.param_readonly.contains(p)));
            if !safe_exec {
                continue;
            }
            accepted.push(cand);
        }

        if accepted.is_empty() {
            continue;
        }

        // Reuse an existing dedicated preheader or synthesize a clean 1-block preheader `new_ph -> hdr`.
        let ph = if let Some(p) = existing_ph {
            p
        } else {
            let new_ph = f.new_block();
            f.blocks[new_ph.index()].loop_depth = f.blocks[hdr.index()].loop_depth.saturating_sub(1);
            f.blocks[new_ph.index()].is_cold = f.blocks[hdr.index()].is_cold;
            for &p in &outside_preds {
                f.blocks[p.index()].term.remap_succs(|s| {
                    if *s == hdr {
                        *s = new_ph;
                    }
                });
            }
            let n_phis = f.blocks[hdr.index()].phis.len();
            for pi in 0..n_phis {
                let ty = f.blocks[hdr.index()].phis[pi].ty;
                let mut out_args: Vec<(BlockId, Val)> = Vec::new();
                f.blocks[hdr.index()].phis[pi].args.retain(|&(pr, v)| {
                    if outside_preds.contains(&pr) {
                        out_args.push((pr, v));
                        false
                    } else {
                        true
                    }
                });
                let incoming_v = if out_args.len() == 1 {
                    out_args[0].1
                } else {
                    let pv = f.new_val(ty);
                    f.blocks[new_ph.index()].phis.push(Phi { dst: pv, ty, args: out_args });
                    pv
                };
                f.blocks[hdr.index()].phis[pi].args.push((new_ph, incoming_v));
            }
            f.blocks[new_ph.index()].term = Terminator::Jump(hdr);
            new_ph
        };

        // Collect all loop exit write-back points ONCE for `lp` so all promoted candidates share clean exit blocks!
        let mut dedicated_exits: Vec<BlockId> = Vec::new();
        let mut shared_exit_edges: Vec<(BlockId, BlockId)> = Vec::new();
        let mut ret_blocks: Vec<BlockId> = Vec::new();
        let mut seen_ded: FxSet<u32> = FxSet::default();
        let mut seen_shared: FxSet<(u32, u32)> = FxSet::default();

        let mut body_sorted: Vec<u32> = lp.body.iter().copied().collect();
        body_sorted.sort_unstable();
        for &bi in &body_sorted {
            let src_bb = BlockId(bi);
            if matches!(f.blocks[bi as usize].term, Terminator::Ret(_) | Terminator::TailCall { .. }) {
                ret_blocks.push(src_bb);
                continue;
            }
            f.blocks[bi as usize].term.for_each_succ(|dst_bb| {
                if lp.body.contains(&dst_bb.0) {
                    return;
                }
                let di = dst_bb.index();
                let is_ded = di < is_lpad.len()
                    && !is_lpad[di]
                    && !preds[di].is_empty()
                    && preds[di].iter().all(|p| lp.body.contains(&p.0));
                if is_ded {
                    if seen_ded.insert(dst_bb.0) {
                        dedicated_exits.push(dst_bb);
                    }
                } else if seen_shared.insert((src_bb.0, dst_bb.0)) {
                    shared_exit_edges.push((src_bb, dst_bb));
                }
            });
        }

        // Split any shared exit edges (`src_bb -> pad -> dst_bb`) so write-back stores execute ONLY on loop exit!
        let mut exit_top_blocks: Vec<BlockId> = dedicated_exits;
        for (src_bb, dst_bb) in shared_exit_edges {
            let pad = f.new_block();
            f.blocks[pad.index()].term = Terminator::Jump(dst_bb);
            f.blocks[src_bb.index()].term.remap_succs(|s| {
                if *s == dst_bb {
                    *s = pad;
                }
            });
            for phi in &mut f.blocks[dst_bb.index()].phis {
                for (p, _) in &mut phi.args {
                    if *p == src_bb {
                        *p = pad;
                    }
                }
            }
            exit_top_blocks.push(pad);
        }

        // Promote each accepted candidate via an unescaped temporary slot (dissolved to pure register Phis by `mem2reg`).
        for cand in accepted {
            let tmp_slot = f.new_slot(cand.ty.bytes(), cand.ty.bytes(), 0);
            let init_v = f.new_val(cand.ty);
            f.blocks[ph.index()].insts.push(Inst::Load {
                dst: init_v,
                ty: cand.ty,
                ptr: cand.ptr,
                off: cand.off,
            });
            f.blocks[ph.index()].insts.push(Inst::SlotStore {
                ty: cand.ty,
                slot: tmp_slot,
                off: 0,
                val: init_v,
            });

            for &bi in &body_sorted {
                for inst in &mut f.blocks[bi as usize].insts {
                    match *inst {
                        Inst::Load { dst, ty, ptr, off } if ty == cand.ty && ptr.is_valid() => {
                            let l = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                            if l.base == cand.loc.base && l.off == cand.loc.off {
                                *inst = Inst::SlotLoad { dst, ty, slot: tmp_slot, off: 0 };
                            }
                        }
                        Inst::Store { ty, ptr, off, val } if ty == cand.ty && ptr.is_valid() => {
                            let l = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                            if l.base == cand.loc.base && l.off == cand.loc.off {
                                *inst = Inst::SlotStore { ty, slot: tmp_slot, off: 0, val };
                            }
                        }
                        _ => {}
                    }
                }
            }

            for &eb in &exit_top_blocks {
                let fv = f.new_val(cand.ty);
                let mut wb = vec![
                    Inst::SlotLoad { dst: fv, ty: cand.ty, slot: tmp_slot, off: 0 },
                    Inst::Store { ty: cand.ty, ptr: cand.ptr, off: cand.off, val: fv },
                ];
                let old = std::mem::take(&mut f.blocks[eb.index()].insts);
                wb.extend(old);
                f.blocks[eb.index()].insts = wb;
            }
            for &rb in &ret_blocks {
                let fv = f.new_val(cand.ty);
                f.blocks[rb.index()].insts.push(Inst::SlotLoad {
                    dst: fv,
                    ty: cand.ty,
                    slot: tmp_slot,
                    off: 0,
                });
                f.blocks[rb.index()].insts.push(Inst::Store {
                    ty: cand.ty,
                    ptr: cand.ptr,
                    off: cand.off,
                    val: fv,
                });
            }
            total_promoted += 1;
        }
    }

    if total_promoted > 0 {
        crate::mem2reg::run(f);
        crate::sccp::run(f);
    }
    total_promoted
}

/// The blocks whose accesses tell what can be read when the loop of header `hdr` is entered: `hdr` and those above it, each
/// with the index of the first instruction that counts. An access does not count if something may give the memory back,
/// or tell another thread that it can, on the way from there to `hdr`. (What the loop itself, `body`, does comes after that.)
fn accesses_still_there(
    f: &SsaFn,
    dom: &DomTree,
    preds: &[Vec<BlockId>],
    attrs: Option<&[FnAttrs]>,
    (hdr, body): (BlockId, &FxSet<u32>),
) -> Vec<(BlockId, usize)> {
    let ends_it = |i: &Inst| match *i {
        Inst::Call(ref ci) => match ci.target {
            CallTarget::Direct(id) => {
                attrs.and_then(|a| a.get(id as usize)).is_none_or(|a| !a.is_readonly() && !a.is_nomem())
            }
            _ => true,
        },
        Inst::AtomicStore { .. } | Inst::AtomicRmw { .. } | Inst::AtomicCas { .. } | Inst::Fence { .. } => true,
        _ => false,
    };
    let mut out = vec![(hdr, 0)];
    let mut seen = vec![false; f.blocks.len()];
    let mut todo: Vec<BlockId> = Vec::new();
    let mut at = hdr;
    while at != BlockId::ENTRY {
        let above = BlockId(dom.idom[at.index()]);
        // Everything that can run between `above` and `at`.
        todo.extend(preds[at.index()].iter().filter(|p| at != hdr || !body.contains(&p.0)));
        while let Some(b) = todo.pop() {
            if b == above || !dom.is_reachable(b) || std::mem::replace(&mut seen[b.index()], true) {
                continue;
            }
            if f.blocks[b.index()].insts.iter().any(ends_it) {
                return out;
            }
            todo.extend(&preds[b.index()]);
        }
        let from = f.blocks[above.index()].insts.iter().rposition(ends_it).map_or(0, |i| i + 1);
        out.push((above, from));
        if from > 0 {
            break;
        }
        at = above;
    }
    out
}

fn run_licm_pass(
    f: &mut SsaFn,
    ctx: &mut LoopCtx,
    attrs: Option<&[FnAttrs]>,
    ro_data: Option<&crate::sccp::ReadOnlyData<'_>>,
) -> bool {
    if ctx.loops.is_empty() {
        return false;
    }
    let loops = &mut ctx.loops;
    let dom = &mut ctx.dom;
    let preds = &mut ctx.preds;
    let ptrs = PtrTable::build_with_rpo_and_ro(f, &dom.rpo, ro_data);
    let slot_min_cap = crate::mem_opt::compute_slot_min_cap_off_with_preds(f, &ptrs, attrs, Some(preds));
    let na_info = crate::mem_opt::NoaliasParamInfo::build(f, &dom.rpo, attrs);
    let mut dom_dirty = false;
    let mut defs_dirty = true;
    let mut def_block: Vec<Option<BlockId>> = Vec::new();
    let mut any_changed = false;
    for idx in 0..loops.len() {
        if dom_dirty {
            let (d, p) = DomTree::compute_with_preds(f);
            *dom = d;
            *preds = p;
            dom_dirty = false;
            defs_dirty = true;
        }
        let hdr = loops[idx].header;
        if !dom.is_reachable(hdr) {
            continue;
        }
        // Compute defining block of every value in `f` (hoisted across loops unless a previous loop hoisted!).
        let nv = f.val_ty.len();
        if defs_dirty || def_block.len() != nv {
            def_block.clear();
            def_block.resize(nv, None);
            for (bi, blk) in f.blocks.iter().enumerate() {
                let bid = BlockId(bi as u32);
                for phi in &blk.phis {
                    def_block[phi.dst.index()] = Some(bid);
                }
                for inst in &blk.insts {
                    inst.for_each_def(|d| def_block[d.index()] = Some(bid));
                }
            }
            defs_dirty = false;
        }
        let mut def_in_loop = vec![false; nv];
        let mut loop_has_real_call = false;
        let mut loop_has_writing_call_or_atomic = false;
        let mut loop_writes: Vec<crate::mem_opt::MemLoc> = Vec::new();
        let mut loop_has_unknown_write = false;
        let mut loop_clobbers_noalias_mask: u16 = 0;
        let mut loop_clobbers_param_all: Vec<Val> = Vec::new();
        let mut loop_mutates_slot_all = vec![false; f.slots.len()];
        let mut loop_slot_write_ranges: Vec<(SlotId, i64, i64)> = Vec::new();

        // Collect dereferenced `(lo, hi)` byte intervals per `MemBase` in blocks dominating `hdr` (or in `hdr`
        // itself) so non-header loop-body `Load`s to proven-dereferenceable fields & sub-fields (e.g. `slice.len`,
        // `tcx.sess`, `table.bucket_mask`, sub-fields of an already-loaded/copied struct) can hoist soundly!
        // (Not where the memory may have been given back since then: the loop may know that it must not read it.)
        let mut deref_ranges: FxMap<crate::mem_opt::MemBase, Vec<(i64, i64)>> = FxMap::default();
        let mut record_deref = |loc: crate::mem_opt::MemLoc| {
            if loc.size == 0 {
                return;
            }
            let lo = loc.off;
            let hi = loc.off.saturating_add(loc.size as i64);
            let v = deref_ranges.entry(loc.base).or_default();
            for &mut (ref mut elo, ref mut ehi) in v.iter_mut() {
                if lo <= *ehi && *elo <= hi {
                    *elo = (*elo).min(lo);
                    *ehi = (*ehi).max(hi);
                    return;
                }
            }
            if v.len() < 16 {
                v.push((lo, hi));
            }
        };
        let still_there = accesses_still_there(f, &dom, &preds, attrs, (hdr, &loops[idx].body));
        // What the header (and any unconditional `Jump` chain inside `lp.body` directly following it) does in
        // every iteration before the first `Call` (which may unwind or not return).
        let mut hdr_chain_sure: Vec<(u32, usize)> = Vec::with_capacity(4);
        {
            let mut cur = hdr;
            for _ in 0..4 {
                let c_insts = &f.blocks[cur.index()].insts;
                let sure = c_insts.iter().position(|i| matches!(i, Inst::Call(_))).unwrap_or(c_insts.len());
                hdr_chain_sure.push((cur.0, sure));
                if sure < c_insts.len() {
                    break;
                }
                if let Terminator::Jump(nxt) = f.blocks[cur.index()].term
                    && loops[idx].body.contains(&nxt.0)
                    && !hdr_chain_sure.iter().any(|&(b, _)| b == nxt.0)
                {
                    cur = nxt;
                } else {
                    break;
                }
            }
        }
        let mut read_elems: FxSet<(Val, Val, u8, Ty)> = FxSet::default();
        for (bi, blk) in f.blocks.iter().enumerate() {
            let b_id = BlockId(bi as u32);
            let range = if let Some(&(_, from)) = still_there.iter().find(|b| b.0 == b_id) {
                let to = hdr_chain_sure
                    .iter()
                    .find(|&&(hb, _)| hb == b_id.0)
                    .map_or(blk.insts.len(), |&(_, s)| s);
                Some((from, to))
            } else {
                hdr_chain_sure.iter().find(|&&(hb, _)| hb == b_id.0).map(|&(_, s)| (0, s))
            };
            if let Some((from, to)) = range
                && from < to
            {
                for inst in &blk.insts[from..to] {
                    match *inst {
                        Inst::LoadIdx { ty, base, idx, scale, .. } => {
                            read_elems.insert((base, idx, scale, ty));
                        }
                        Inst::Load { ty, ptr, off, .. } | Inst::Store { ty, ptr, off, .. } => {
                            record_deref(ptrs.loc_of_ptr(ptr, off, ty.bytes()));
                        }
                        Inst::VecLoad { ptr, off, .. } | Inst::VecStore { ptr, off, .. } => {
                            record_deref(ptrs.loc_of_ptr(ptr, off, 16));
                        }
                        Inst::MemCpy { dst, src, len } if len > 0 => {
                            record_deref(ptrs.loc_of_ptr(dst, 0, len));
                            record_deref(ptrs.loc_of_ptr(src, 0, len));
                        }
                        Inst::AtomicLoad { ty, ptr, .. }
                        | Inst::AtomicStore { ty, ptr, .. }
                        | Inst::AtomicRmw { ty, ptr, .. }
                        | Inst::AtomicCas { ty, ptr, .. } => {
                            record_deref(ptrs.loc_of_ptr(ptr, 0, ty.bytes()));
                        }
                        _ => {}
                    }
                }
            }
        }

        for &bi in &loops[idx].body {
            let b = &f.blocks[bi as usize];
            for phi in &b.phis {
                def_in_loop[phi.dst.index()] = true;
            }
            for inst in &b.insts {
                inst.for_each_def(|d| def_in_loop[d.index()] = true);
                match *inst {
                    Inst::Store { ty, ptr, off, .. } => {
                        let wloc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                        if let crate::mem_opt::MemBase::Slot(s) = wloc.base {
                            if wloc.off >= 0 {
                                loop_slot_write_ranges.push((s, wloc.off, wloc.off.saturating_add(ty.bytes() as i64)));
                            } else {
                                loop_mutates_slot_all[s.index()] = true;
                            }
                        }
                        loop_writes.push(wloc);
                    }
                    Inst::SlotStore { ty, slot, off, .. } => {
                        let lo = off as i64;
                        loop_slot_write_ranges.push((slot, lo, lo.saturating_add(ty.bytes() as i64)));
                        loop_writes.push(ptrs.loc_of_slot(slot, off, ty.bytes()));
                    }
                    Inst::SlotCopy { dst_slot, dst_off, len, .. } => {
                        let lo = dst_off as i64;
                        loop_slot_write_ranges.push((dst_slot, lo, lo.saturating_add(len as i64)));
                        loop_writes.push(ptrs.loc_of_slot(dst_slot, dst_off, len));
                    }
                    Inst::MemCpy { dst, len, .. } => {
                        let wloc = ptrs.loc_of_ptr(dst, 0, len);
                        if let crate::mem_opt::MemBase::Slot(s) = wloc.base {
                            if wloc.off >= 0 {
                                loop_slot_write_ranges.push((s, wloc.off, wloc.off.saturating_add(len as i64)));
                            } else {
                                loop_mutates_slot_all[s.index()] = true;
                            }
                        }
                        loop_writes.push(wloc);
                    }
                    Inst::StoreIdx { base, .. } => {
                        let wbase = ptrs.loc_of_ptr(base, 0, 1).base;
                        if let crate::mem_opt::MemBase::Slot(s) = wbase {
                            loop_mutates_slot_all[s.index()] = true;
                            loop_writes.push(ptrs.loc_of_slot(s, 0, f.slots[s.index()].size.max(1)));
                        } else {
                            loop_has_unknown_write = true;
                            for (p, bit) in na_info.iter_params() {
                                let clobbers = match wbase {
                                    crate::mem_opt::MemBase::Param(p2) => p2 == p,
                                    crate::mem_opt::MemBase::Global(_) | crate::mem_opt::MemBase::Slot(_) => false,
                                    crate::mem_opt::MemBase::Ptr(v) => !na_info.is_disjoint_from_ptr(p, v),
                                };
                                if clobbers {
                                    loop_clobbers_noalias_mask |= bit;
                                }
                            }
                        }
                    }
                    Inst::VecStore { ptr, off, .. } => {
                        let wloc = ptrs.loc_of_ptr(ptr, off, 16);
                        if let crate::mem_opt::MemBase::Slot(s) = wloc.base {
                            if wloc.off >= 0 {
                                loop_slot_write_ranges.push((s, wloc.off, wloc.off.saturating_add(16)));
                            } else {
                                loop_mutates_slot_all[s.index()] = true;
                            }
                        }
                        loop_writes.push(wloc);
                    }
                    Inst::Call(ref ci) => {
                        loop_has_real_call = true;
                        let writes = match ci.target {
                            CallTarget::Direct(cid) => attrs
                                .and_then(|a| a.get(cid as usize))
                                .is_none_or(|a| !a.is_readonly() && !a.is_nomem()),
                            _ => true,
                        };
                        if writes {
                            if let Some((nw, wlocs)) =
                                crate::mem_opt::call_bounded_write_locs(f, ci, &ptrs, attrs, &slot_min_cap)
                                && wlocs[..nw].iter().all(|&(wb, wlo, _)| {
                                    !matches!(
                                        wb,
                                        crate::mem_opt::MemBase::Param(wp)
                                            if wlo == i64::MIN && !f.param_noalias.contains(wp)
                                    )
                                })
                            {
                                for &(wb, wlo, whi) in &wlocs[..nw] {
                                    match wb {
                                        crate::mem_opt::MemBase::Slot(ws) => {
                                            if wlo == i64::MIN && whi == i64::MAX {
                                                loop_mutates_slot_all[ws.index()] = true;
                                                loop_writes
                                                    .push(ptrs.loc_of_slot(ws, 0, f.slots[ws.index()].size.max(1)));
                                            } else {
                                                loop_slot_write_ranges.push((ws, wlo, whi));
                                                loop_writes.push(crate::mem_opt::MemLoc {
                                                    base: crate::mem_opt::MemBase::Slot(ws),
                                                    off: wlo,
                                                    size: whi.saturating_sub(wlo).min(u32::MAX as i64) as u32,
                                                });
                                            }
                                        }
                                        crate::mem_opt::MemBase::Param(wp) => {
                                            if wlo == i64::MIN && whi == i64::MAX {
                                                loop_clobbers_noalias_mask |= na_info.param_bit(wp);
                                                if !loop_clobbers_param_all.contains(&wp) {
                                                    loop_clobbers_param_all.push(wp);
                                                }
                                            } else {
                                                loop_writes.push(crate::mem_opt::MemLoc {
                                                    base: crate::mem_opt::MemBase::Param(wp),
                                                    off: wlo,
                                                    size: whi.saturating_sub(wlo).min(u32::MAX as i64) as u32,
                                                });
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            } else {
                                loop_has_writing_call_or_atomic = true;
                                for (p, bit) in na_info.iter_params() {
                                    if na_info.call_may_write_param(ci, p, attrs) {
                                        loop_clobbers_noalias_mask |= bit;
                                    }
                                }
                                let callee_a = match ci.target {
                                    CallTarget::Direct(cid) => attrs.and_then(|a| a.get(cid as usize)).copied(),
                                    _ => None,
                                };
                                for &(reg, _, v) in &ci.args {
                                    let aloc = ptrs.loc_of_ptr(v, 0, 1);
                                    if let crate::mem_opt::MemBase::Slot(s) = aloc.base
                                        && !matches!((callee_a, reg), (Some(ca), crate::ir::AbiReg::Gpr(r)) if ca.arg_readonly(r))
                                    {
                                        if let (Some(ca), crate::ir::AbiReg::Gpr(r)) = (callee_a, reg)
                                            && let Some(max_b) = ca.arg_write_max_bytes(r)
                                            && aloc.off >= 0
                                        {
                                            if max_b > 0 {
                                                loop_slot_write_ranges
                                                    .push((s, aloc.off, aloc.off.saturating_add(max_b as i64)));
                                            }
                                        } else {
                                            let orig = ptrs.slot_origin_off(v);
                                            if orig > 0 {
                                                loop_slot_write_ranges.push((s, orig, i64::MAX));
                                            } else {
                                                loop_mutates_slot_all[s.index()] = true;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Inst::AtomicLoad { .. } => {
                        // Acquire synchronization in a spin-loop prevents hoisting non-atomic shared loads
                        // (rodata, `PARAM_READONLY`, and uncaptured local stack slots still hoist).
                        loop_has_writing_call_or_atomic = true;
                        loop_clobbers_noalias_mask = u16::MAX;
                    }
                    Inst::AtomicStore { ptr, .. } | Inst::AtomicRmw { ptr, .. } | Inst::AtomicCas { ptr, .. } => {
                        if let crate::mem_opt::MemBase::Slot(s) = ptrs.loc_of_ptr(ptr, 0, 1).base {
                            loop_mutates_slot_all[s.index()] = true;
                        }
                        loop_has_writing_call_or_atomic = true;
                        loop_clobbers_noalias_mask = u16::MAX;
                    }
                    Inst::Fence { .. } => {
                        loop_has_writing_call_or_atomic = true;
                        loop_clobbers_noalias_mask = u16::MAX;
                    }
                    _ => {}
                }
            }
        }

        // Hard dominance guard: a value is loop-invariant ONLY if it is NOT defined in `loops[idx].body`
        // AND its defining block strictly dominates `hdr` (making use-before-def hoisting impossible!).
        let mut inv = vec![false; nv];
        for v in 0..nv {
            if !def_in_loop[v]
                && let Some(db) = def_block[v]
                && db != hdr
                && dom.dominates(db, hdr)
            {
                inv[v] = true;
            }
        }

        // Order loop blocks deterministically (header first, then ascending id) to preserve topological def order.
        let mut ordered_blocks: Vec<u32> = loops[idx].body.iter().copied().collect();
        ordered_blocks.sort_unstable();
        if let Some(pos) = ordered_blocks.iter().position(|&b| b == hdr.0) {
            ordered_blocks.swap(0, pos);
        }

        let mut to_hoist: Vec<(u32, usize)> = Vec::new();
        let mut hoisted_set: FxSet<(u32, usize)> = FxSet::default();

        let hdr_is_cold = f.blocks[hdr.index()].is_cold;
        let hdr_depth = f.blocks[hdr.index()].loop_depth;
        let loop_total_insts: usize = ordered_blocks.iter().map(|&bi| f.blocks[bi as usize].insts.len()).sum();

        // Fixed-point loop to find all invariant instructions (bounded to 6 passes).
        for _ in 0..6 {
            let mut progress = false;
            for &bi in &ordered_blocks {
                // Wave 125: Never hoist panic descriptors / cold-arm ops out of `is_cold` blocks into hot preheaders.
                if !hdr_is_cold && f.blocks[bi as usize].is_cold {
                    continue;
                }
                let sure_limit = hdr_chain_sure.iter().find(|&&(hb, _)| hb == bi).map_or(0, |&(_, s)| s);
                for (ii, inst) in f.blocks[bi as usize].insts.iter().enumerate() {
                    let always_runs = ii < sure_limit;
                    if hoisted_set.contains(&(bi, ii)) {
                        continue;
                    }
                    let Some(dst) = inst.dst() else { continue };
                    // Never hoist 128-bit NEON vector defs (`VecSplat`/`Const128`) out of a loop containing
                    // a `Call` (AAPCS64 has zero callee-saved 128-bit `Q` registers, so hoisting forces spills).
                    if loop_has_real_call && f.val_ty[dst.index()] == Ty::V128 {
                        continue;
                    }
                    let mut all_inv = true;
                    inst.for_each_use(|u| {
                        if !inv[u.index()] {
                            all_inv = false;
                        }
                    });
                    if !all_inv {
                        continue;
                    }
                    let can_hoist = if is_licm_pure(inst) {
                        true
                    } else {
                        match *inst {
                            // Stack slots are always valid/mapped even on 0-iteration loops: hoist from ANY loop block
                            // whenever no aliasing write exists in `lp.body` (including disjoint uncaptured `Vec`
                            // subranges inside a shared `lift.rs` frame slot!).
                            Inst::SlotLoad { ty, slot, off, .. } => {
                                let loc = ptrs.loc_of_slot(slot, off, ty.bytes());
                                let uncap_unmod = crate::mem_opt::is_loc_uncaptured(f, loc, &slot_min_cap)
                                    && !loop_mutates_slot_all[slot.index()]
                                    && !loop_slot_write_ranges.iter().any(|&(ws, wlo, whi)| {
                                        ws == slot
                                            && loc.off < whi
                                            && wlo < loc.off.saturating_add(loc.size as i64)
                                    });
                                uncap_unmod
                                    || (!loop_mutates_slot_all[slot.index()]
                                        && (loc.is_unescaped_slot(f)
                                            || (!loop_has_writing_call_or_atomic && !loop_has_unknown_write))
                                        && !loop_writes
                                            .iter()
                                            .any(|&w| crate::mem_opt::may_alias_with_cap(f, loc, w, &slot_min_cap)))
                            }
                            Inst::Load { ty, ptr, off, .. } => {
                                let loc = ptrs.loc_of_ptr(ptr, off, ty.bytes());
                                let uncap_unmodified_slot = matches!(
                                    loc.base,
                                    crate::mem_opt::MemBase::Slot(s)
                                        if crate::mem_opt::is_loc_uncaptured(f, loc, &slot_min_cap)
                                            && !loop_mutates_slot_all[s.index()]
                                            && !loop_slot_write_ranges.iter().any(|&(ws, wlo, whi)| {
                                                ws == s
                                                    && loc.off < whi
                                                    && wlo < loc.off.saturating_add(loc.size as i64)
                                            })
                                );
                                let slot_all_mut = matches!(
                                    loc.base,
                                    crate::mem_opt::MemBase::Slot(s) if loop_mutates_slot_all[s.index()]
                                );
                                let ro_field_immut = matches!(
                                    loc.base,
                                    crate::mem_opt::MemBase::Global(crate::ir::GlobalKind::Data(g_off))
                                        if ro_data.is_some_and(|ro| ro.never_written(g_off, loc.off, ty.bytes() as i64))
                                );
                                let safe_to_speculate = always_runs
                                    || (loc.is_rodata() && off == 0)
                                    || ro_field_immut
                                    || matches!(
                                        loc.base,
                                        crate::mem_opt::MemBase::Slot(s)
                                            if loc.off >= 0
                                                && (loc.off as u64).saturating_add(ty.bytes() as u64)
                                                    <= f.slots[s.index()].size as u64
                                    )
                                    || matches!(
                                        loc.base,
                                        crate::mem_opt::MemBase::Param(p)
                                            if param_word_freeze_covers(f, p, loc.off, ty.bytes())
                                    )
                                    || deref_ranges.get(&loc.base).is_some_and(|rs| {
                                        let hi = loc.off.saturating_add(ty.bytes() as i64);
                                        rs.iter().any(|&(dlo, dhi)| dlo <= loc.off && hi <= dhi)
                                    });
                                let noalias_param_unmodified = matches!(
                                    loc.base,
                                    crate::mem_opt::MemBase::Param(p)
                                        if f.param_noalias.contains(p)
                                            && (loop_clobbers_noalias_mask & na_info.param_bit(p)) == 0
                                            && !loop_writes
                                                .iter()
                                                .any(|&w| na_info.may_alias_loc(f, loc, w, &slot_min_cap))
                                );
                                safe_to_speculate
                                    && (ptrs.is_readonly_loc(f, loc)
                                        || ro_field_immut
                                        || uncap_unmodified_slot
                                        || noalias_param_unmodified
                                        || (!slot_all_mut
                                            && loc.is_unescaped_slot(f)
                                            && !loop_writes
                                                .iter()
                                                .any(|&w| na_info.may_alias_loc(f, loc, w, &slot_min_cap)))
                                        || (!slot_all_mut
                                            && !loop_has_writing_call_or_atomic
                                            && !loop_has_unknown_write
                                            && !loop_clobbers_param_all.iter().any(|&wp| match loc.base {
                                                crate::mem_opt::MemBase::Param(p) => p == wp,
                                                crate::mem_opt::MemBase::Ptr(v) => !na_info.is_disjoint_from_ptr(wp, v),
                                                _ => false,
                                            })
                                            && !loop_writes
                                                .iter()
                                                .any(|&w| na_info.may_alias_loc(f, loc, w, &slot_min_cap))))
                            }
                            Inst::VecLoad { ptr, off, .. } if !loop_has_real_call => {
                                let loc = ptrs.loc_of_ptr(ptr, off, 16);
                                let ro_field_immut = matches!(
                                    loc.base,
                                    crate::mem_opt::MemBase::Global(crate::ir::GlobalKind::Data(g_off))
                                        if ro_data.is_some_and(|ro| ro.never_written(g_off, loc.off, 16))
                                );
                                let uncap_unmodified_slot = matches!(
                                    loc.base,
                                    crate::mem_opt::MemBase::Slot(s)
                                        if crate::mem_opt::is_loc_uncaptured(f, loc, &slot_min_cap)
                                            && !loop_mutates_slot_all[s.index()]
                                            && !loop_slot_write_ranges.iter().any(|&(ws, wlo, whi)| {
                                                ws == s
                                                    && loc.off < whi
                                                    && wlo < loc.off.saturating_add(16)
                                            })
                                );
                                let noalias_param_unmodified = matches!(
                                    loc.base,
                                    crate::mem_opt::MemBase::Param(p)
                                        if f.param_noalias.contains(p)
                                            && (loop_clobbers_noalias_mask & na_info.param_bit(p)) == 0
                                            && !loop_writes
                                                .iter()
                                                .any(|&w| na_info.may_alias_loc(f, loc, w, &slot_min_cap))
                                );
                                let safe_to_speculate = always_runs
                                    || (loc.is_rodata() && off == 0)
                                    || ro_field_immut
                                    || matches!(
                                        loc.base,
                                        crate::mem_opt::MemBase::Slot(s)
                                            if loc.off >= 0
                                                && (loc.off as u64).saturating_add(16)
                                                    <= f.slots[s.index()].size as u64
                                    )
                                    || matches!(
                                        loc.base,
                                        crate::mem_opt::MemBase::Param(p)
                                            if param_word_freeze_covers(f, p, loc.off, 16)
                                    )
                                    || deref_ranges.get(&loc.base).is_some_and(|rs| {
                                        let hi = loc.off.saturating_add(16);
                                        rs.iter().any(|&(dlo, dhi)| dlo <= loc.off && hi <= dhi)
                                    });
                                let slot_all_mut = matches!(
                                    loc.base,
                                    crate::mem_opt::MemBase::Slot(s) if loop_mutates_slot_all[s.index()]
                                );
                                safe_to_speculate
                                    && (ptrs.is_readonly_loc(f, loc)
                                        || ro_field_immut
                                        || uncap_unmodified_slot
                                        || noalias_param_unmodified
                                        || (!slot_all_mut
                                            && loc.is_unescaped_slot(f)
                                            && !loop_writes
                                                .iter()
                                                .any(|&w| na_info.may_alias_loc(f, loc, w, &slot_min_cap)))
                                        || (!slot_all_mut
                                            && !loop_has_writing_call_or_atomic
                                            && !loop_has_unknown_write
                                            && loop_clobbers_param_all.is_empty()
                                            && !loop_writes
                                                .iter()
                                                .any(|&w| na_info.may_alias_loc(f, loc, w, &slot_min_cap))))
                            }
                            Inst::LoadIdx { ty, base, idx, scale, .. }
                                if always_runs || read_elems.contains(&(base, idx, scale, ty)) =>
                            {
                                let lbase = ptrs.loc_of_ptr(base, 0, 1).base;
                                let ro_or_unmod_uncap_slot = ptrs.is_readonly_ptr(base)
                                    || matches!(
                                        lbase,
                                        crate::mem_opt::MemBase::Slot(ls)
                                            if (!f.slots[ls.index()].escaped || slot_min_cap[ls.index()] == u32::MAX)
                                                && !loop_mutates_slot_all[ls.index()]
                                                && !loop_slot_write_ranges.iter().any(|&(ws, _, _)| ws == ls)
                                    );
                                let noalias_param_unmodified = matches!(
                                    lbase,
                                    crate::mem_opt::MemBase::Param(p)
                                        if f.param_noalias.contains(p)
                                            && (loop_clobbers_noalias_mask & na_info.param_bit(p)) == 0
                                            && loop_writes.iter().all(|&w| match w.base {
                                                crate::mem_opt::MemBase::Param(p2) => p2 != p,
                                                crate::mem_opt::MemBase::Global(_)
                                                | crate::mem_opt::MemBase::Slot(_) => true,
                                                crate::mem_opt::MemBase::Ptr(v) => na_info.is_disjoint_from_ptr(p, v),
                                            })
                                );
                                ro_or_unmod_uncap_slot
                                    || noalias_param_unmodified
                                    || (!loop_has_writing_call_or_atomic
                                        && !loop_has_unknown_write
                                        && loop_clobbers_param_all.is_empty()
                                        && loop_writes.iter().all(|&w| match w.base {
                                            crate::mem_opt::MemBase::Slot(ws) => {
                                                lbase != crate::mem_opt::MemBase::Slot(ws)
                                                    && crate::mem_opt::is_loc_uncaptured(f, w, &slot_min_cap)
                                            }
                                            _ => false,
                                        }))
                            }
                            _ => false,
                        }
                    };
                    if can_hoist {
                        inv[dst.index()] = true;
                        hoisted_set.insert((bi, ii));
                        to_hoist.push((bi, ii));
                        progress = true;
                    }
                }
            }
            if !progress {
                break;
            }
        }

        // Wave 125: Register-pressure-aware LICM pruning for large loops (`>= 80` body insts, e.g. `miniz_oxide`
        // `decompress_fast`/`compress_normal` and large `rustc` loops): do NOT hoist single-use 1-cycle cheap GPR
        // ops (`Const`/`Copy`/`Bitcast`/`*Addr`/`IntBinImm`/`ICmp*`/`ZExt`/`SExt`/`Trunc`) out of non-header
        // conditional same-depth blocks unless consumed by another hoisted instruction (keeps live-across-loop GPR
        // pressure below 26 regs and prevents stack spills on hot pointers like `look_up`!).
        if loop_total_insts >= 80 && !to_hoist.is_empty() {
            let mut in_loop_uses = vec![0u32; nv];
            for &bi in &ordered_blocks {
                let b = &f.blocks[bi as usize];
                for phi in &b.phis {
                    for &(_, v) in &phi.args {
                        in_loop_uses[v.index()] = in_loop_uses[v.index()].saturating_add(1);
                    }
                }
                for inst in &b.insts {
                    inst.for_each_use(|v| {
                        in_loop_uses[v.index()] = in_loop_uses[v.index()].saturating_add(1);
                    });
                }
                b.term.for_each_use(|v| {
                    in_loop_uses[v.index()] = in_loop_uses[v.index()].saturating_add(1);
                });
            }
            let mut keep_hoist = vec![true; to_hoist.len()];
            let mut hoisted_uses = vec![0u32; nv];
            for &(bi, ii) in &to_hoist {
                f.blocks[bi as usize].insts[ii].for_each_use(|v| {
                    hoisted_uses[v.index()] = hoisted_uses[v.index()].saturating_add(1);
                });
            }
            for hi in (0..to_hoist.len()).rev() {
                let (bi, ii) = to_hoist[hi];
                let sure_limit = hdr_chain_sure.iter().find(|&&(hb, _)| hb == bi).map_or(0, |&(_, s)| s);
                if ii < sure_limit || f.blocks[bi as usize].loop_depth > hdr_depth {
                    continue;
                }
                let inst = &f.blocks[bi as usize].insts[ii];
                let is_cheap_1c = matches!(
                    *inst,
                    Inst::Const { .. }
                        | Inst::Copy { .. }
                        | Inst::Bitcast { .. }
                        | Inst::StackAddr { .. }
                        | Inst::GlobalAddr { .. }
                        | Inst::ParamAddr { .. }
                        | Inst::IntBinImm { .. }
                        | Inst::ICmp { .. }
                        | Inst::ICmpImm { .. }
                        | Inst::ZExt { .. }
                        | Inst::SExt { .. }
                        | Inst::Trunc { .. }
                );
                if !is_cheap_1c {
                    continue;
                }
                let Some(dst) = inst.dst() else { continue };
                if f.val_ty[dst.index()] == Ty::V128 {
                    continue;
                }
                if in_loop_uses[dst.index()] <= 1 && hoisted_uses[dst.index()] == 0 {
                    keep_hoist[hi] = false;
                    hoisted_set.remove(&(bi, ii));
                    inst.for_each_use(|v| {
                        hoisted_uses[v.index()] = hoisted_uses[v.index()].saturating_sub(1);
                    });
                }
            }
            let mut ki = 0usize;
            to_hoist.retain(|_| {
                let k = keep_hoist[ki];
                ki += 1;
                k
            });
        }

        // Also check for expensive multi-instruction immediates baked into `IntBinImm` / `ICmpImm` inside the loop
        // (e.g. 64-bit `Mul` constants like `0x517cc1b727220a95`) so we can split them into a preheader `Inst::Const`!
        let mut has_expensive_imm = false;
        for &bi in &ordered_blocks {
            if !hdr_is_cold && f.blocks[bi as usize].is_cold {
                continue;
            }
            for inst in &f.blocks[bi as usize].insts {
                match *inst {
                    Inst::IntBinImm { ty, op, imm, .. } if !crate::gvn::is_cheap_a64_imm(ty, op, imm) => {
                        has_expensive_imm = true;
                    }
                    Inst::ICmpImm { ty, imm, .. } => {
                        let mask = ty.mask_u64();
                        let cm = imm & mask;
                        let neg = cm.wrapping_neg() & mask;
                        if cm > 4095 && (cm & !0xFF_F000) != 0 && neg > 4095 && (neg & !0xFF_F000) != 0 {
                            has_expensive_imm = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        if to_hoist.is_empty() && !has_expensive_imm {
            continue;
        }
        let before_blocks = f.blocks.len();
        let Some(pre) = ensure_preheader(f, &loops[idx]) else { continue };
        // If `ensure_preheader` allocated a fresh block `pre` inside any enclosing outer loop, add `pre`
        // to every enclosing loop's `body` so outer LICM knows `pre`'s definitions are inside the outer loop!
        if f.blocks.len() > before_blocks {
            dom_dirty = true;
            for other in &mut loops[idx + 1..] {
                if other.body.contains(&hdr.0) {
                    other.body.insert(pre.0);
                }
            }
        }

        // Extract hoisted instructions in topological discovery order, deduplicating identical hoisted
        // invariant `SlotLoad`/`Load`s (unifying duplicate `Vec::len`/`Slice::len` loads right before `ranges`!).
        let mut hoisted_insts = Vec::with_capacity(to_hoist.len());
        let mut load_dedup: FxMap<(crate::mem_opt::MemLoc, Ty), Val> = FxMap::default();
        let mut load_remap: FxMap<u32, Val> = FxMap::default();
        for &(bi, ii) in &to_hoist {
            let mut inst = f.blocks[bi as usize].insts[ii].clone();
            if !load_remap.is_empty() {
                inst.remap_uses(|v| {
                    if let Some(&r) = load_remap.get(&v.0) {
                        *v = r;
                    }
                });
            }
            let dedup_key = match inst {
                Inst::SlotLoad { dst, ty, slot, off } => Some(((ptrs.loc_of_slot(slot, off, ty.bytes()), ty), dst)),
                Inst::Load { dst, ty, ptr, off } => Some(((ptrs.loc_of_ptr(ptr, off, ty.bytes()), ty), dst)),
                _ => None,
            };
            if let Some((key, dst)) = dedup_key {
                if let Some(&prev) = load_dedup.get(&key) {
                    load_remap.insert(dst.0, prev);
                    continue;
                }
                load_dedup.insert(key, dst);
            }
            hoisted_insts.push(inst);
        }
        if !to_hoist.is_empty() {
            for &bi in &ordered_blocks {
                let mut idx = 0usize;
                f.blocks[bi as usize].insts.retain(|_| {
                    let keep = !hoisted_set.contains(&(bi, idx));
                    idx += 1;
                    keep
                });
            }
            let from = f.blocks[pre.index()].insts.len();
            f.blocks[pre.index()].insts.extend(hoisted_insts);
            f.forget_nonnull(pre, from);
            if !load_remap.is_empty() {
                for b in &mut f.blocks {
                    for phi in &mut b.phis {
                        for (_, v) in &mut phi.args {
                            if let Some(&r) = load_remap.get(&v.0) {
                                *v = r;
                            }
                        }
                    }
                    for inst in &mut b.insts {
                        inst.remap_uses(|v| {
                            if let Some(&r) = load_remap.get(&v.0) {
                                *v = r;
                            }
                        });
                    }
                    b.term.remap_uses(|v| {
                        if let Some(&r) = load_remap.get(&v.0) {
                            *v = r;
                        }
                    });
                }
            }
            any_changed = true;
            defs_dirty = true;
        }

        // Split expensive immediates inside the loop body into deduplicated preheader `Inst::Const`s.
        if has_expensive_imm {
            let mut hoisted_consts: FxMap<(Ty, u64), Val> = FxMap::default();
            for inst in &f.blocks[pre.index()].insts {
                if let Inst::Const { dst, ty, val } = *inst {
                    hoisted_consts.insert((ty, val & ty.mask_u64()), dst);
                }
            }
            for &bi in &ordered_blocks {
                if !hdr_is_cold && f.blocks[bi as usize].is_cold {
                    continue;
                }
                let n = f.blocks[bi as usize].insts.len();
                for ii in 0..n {
                    let inst = f.blocks[bi as usize].insts[ii].clone();
                    match inst {
                        Inst::IntBinImm { dst, ty, op, lhs, imm } if !crate::gvn::is_cheap_a64_imm(ty, op, imm) => {
                            let cm = imm & ty.mask_u64();
                            let cv = *hoisted_consts.entry((ty, cm)).or_insert_with(|| {
                                let v = f.new_val(ty);
                                f.blocks[pre.index()].insts.push(Inst::Const { dst: v, ty, val: cm });
                                v
                            });
                            f.blocks[bi as usize].insts[ii] = Inst::IntBin { dst, ty, op, lhs, rhs: cv };
                            any_changed = true;
                        }
                        Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                            let mask = ty.mask_u64();
                            let cm = imm & mask;
                            let neg = cm.wrapping_neg() & mask;
                            if cm > 4095 && (cm & !0xFF_F000) != 0 && neg > 4095 && (neg & !0xFF_F000) != 0 {
                                let cv = *hoisted_consts.entry((ty, cm)).or_insert_with(|| {
                                    let v = f.new_val(ty);
                                    f.blocks[pre.index()].insts.push(Inst::Const { dst: v, ty, val: cm });
                                    v
                                });
                                f.blocks[bi as usize].insts[ii] = Inst::ICmp { dst, ty, op, lhs, rhs: cv };
                                any_changed = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    if dom_dirty {
        let (d, p) = DomTree::compute_with_preds(f);
        *dom = d;
        *preds = p;
    }
    any_changed
}

/// Returns `Some(c)` if `v` is defined by an `Inst::Const` anywhere in `f`.
fn find_const_val(f: &SsaFn, v: Val) -> Option<u64> {
    for b in &f.blocks {
        for inst in &b.insts {
            if let Inst::Const { dst, val, .. } = *inst
                && dst == v
            {
                return Some(val);
            }
        }
    }
    None
}

// ── 5. Induction-Variable Strength Reduction (IVSR) ──────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum InvFactor {
    Val(Val),
    Imm(u64),
}

/// Replaces `Mul(iv, K)` (and `Mul(iv_next, K)`) inside counted loops (`iv = phi(init, iv +/- step)`)
/// with a shadow induction variable `s = phi(init * K, s +/- step * K)`, turning 3-cycle `mul` into 1-cycle `add`/`sub`.
fn run_ivsr_with_dom(
    f: &mut SsaFn,
    loops: &mut [NaturalLoop],
    skip_headers: &FxSet<u32>,
    dom: &mut DomTree,
) -> bool {
    let has_mul = loops.iter().any(|lp| {
        !skip_headers.contains(&lp.header.0)
            && lp.latches.len() == 1
            && lp.body.iter().any(|&bi| {
                f.blocks[bi as usize].insts.iter().any(|i| {
                    matches!(
                        i,
                        Inst::IntBin { op: IntBinOp::Mul, .. } | Inst::IntBinImm { op: IntBinOp::Mul, .. }
                    )
                })
            })
    });
    if !has_mul {
        return false;
    }
    crate::check::pass(f, "loop_opt.ivsr", |f| run_ivsr_pass(f, loops, skip_headers, dom))
}

fn run_ivsr_pass(
    f: &mut SsaFn,
    loops: &mut [NaturalLoop],
    skip_headers: &FxSet<u32>,
    dom: &mut DomTree,
) -> bool {
    const MAX_SHADOW_IVS_PER_LOOP: usize = 4;
    let mut any_changed = false;
    let mut dom_dirty = false;

    for idx in 0..loops.len() {
        let hdr = loops[idx].header;
        if skip_headers.contains(&hdr.0) || loops[idx].latches.len() != 1 {
            continue;
        }
        let body_has_mul = loops[idx].body.iter().any(|&bi| {
            f.blocks[bi as usize].insts.iter().any(|i| {
                matches!(
                    i,
                    Inst::IntBin { op: IntBinOp::Mul, .. } | Inst::IntBinImm { op: IntBinOp::Mul, .. }
                )
            })
        });
        if !body_has_mul {
            continue;
        }
        let latch = loops[idx].latches[0];
        if dom_dirty {
            *dom = DomTree::compute(f);
            dom_dirty = false;
        }
        if !dom.is_reachable(hdr) {
            continue;
        }

        let nv = f.val_ty.len();
        let mut def_block: Vec<Option<BlockId>> = vec![None; nv];
        for (bi, blk) in f.blocks.iter().enumerate() {
            let bid = BlockId(bi as u32);
            for phi in &blk.phis {
                def_block[phi.dst.index()] = Some(bid);
            }
            for inst in &blk.insts {
                inst.for_each_def(|d| def_block[d.index()] = Some(bid));
            }
        }

        let mut def_in_loop = vec![false; nv];
        for &bi in &loops[idx].body {
            let b = &f.blocks[bi as usize];
            for phi in &b.phis {
                def_in_loop[phi.dst.index()] = true;
            }
            for inst in &b.insts {
                inst.for_each_def(|d| def_in_loop[d.index()] = true);
            }
        }

        let is_inv_val = |v: Val| -> bool {
            !def_in_loop[v.index()]
                && def_block[v.index()].is_some_and(|db| db != hdr && dom.dominates(db, hdr))
        };

        // Discover basic affine induction variables: `iv = phi(outside: init, latch: next)` with
        // `next = iv +/- step` (`IntBinImm` Add or Sub, constant `step != 0`).
        #[derive(Clone, Copy)]
        struct BasicIv {
            iv: Val,
            ty: Ty,
            next: Val,
            next_blk: BlockId,
            is_sub: bool,
            step: u64,
        }

        let mut basic_ivs: Vec<BasicIv> = Vec::new();
        let body_blocks: Vec<u32> = {
            let mut v: Vec<u32> = loops[idx].body.iter().copied().collect();
            v.sort_unstable();
            v
        };

        for phi in &f.blocks[hdr.index()].phis {
            // (Nobody multiplies an address, and its multiples are none: `Inst::address_step`.)
            if !matches!(phi.ty, Ty::I32 | Ty::I64) || phi.args.len() < 2 {
                continue;
            }
            // Must have exactly one latch incoming edge and at least one outside incoming edge.
            let mut latch_val = None;
            let mut has_outside = false;
            let mut bad_in = false;
            for &(p, v) in &phi.args {
                if p == latch {
                    if latch_val.is_some() {
                        bad_in = true;
                    }
                    latch_val = Some(v);
                } else if loops[idx].body.contains(&p.0) {
                    bad_in = true;
                } else {
                    has_outside = true;
                }
            }
            let (Some(next), true, false) = (latch_val, has_outside, bad_in) else { continue };
            let Some(nb) = def_block[next.index()] else { continue };
            if !loops[idx].body.contains(&nb.0) || !dom.dominates(nb, latch) {
                continue;
            }
            let mask = phi.ty.mask_u64();
            let mut found = None;
            for inst in &f.blocks[nb.index()].insts {
                if let Inst::IntBinImm { dst, ty, op, lhs, imm } = *inst
                    && dst == next
                    && ty == phi.ty
                    && lhs == phi.dst
                {
                    let m = imm & mask;
                    if m == 0 {
                        continue;
                    }
                    match op {
                        IntBinOp::Add => {
                            let neg = m.wrapping_neg() & mask;
                            if neg > 0 && neg <= 64 {
                                found = Some((true, neg));
                            } else {
                                found = Some((false, m));
                            }
                        }
                        IntBinOp::Sub => {
                            found = Some((true, m));
                        }
                        _ => {}
                    }
                }
            }
            if let Some((is_sub, step)) = found {
                basic_ivs.push(BasicIv { iv: phi.dst, ty: phi.ty, next, next_blk: nb, is_sub, step });
            }
        }

        if basic_ivs.is_empty() {
            continue;
        }

        // Scan loop body for `Mul(iv, K)` or `Mul(iv_next, K)` candidates.
        // Group by `(basic_iv_index, InvFactor)` so duplicate muls share one shadow IV!
        let mut cand_order: Vec<(usize, InvFactor)> = Vec::new();
        let mut cand_uses: FxMap<(usize, InvFactor), Vec<(Val, bool)>> = FxMap::default();
        for &bi in &body_blocks {
            for inst in &f.blocks[bi as usize].insts {
                match *inst {
                    Inst::IntBin { dst, ty, op: IntBinOp::Mul, lhs, rhs } => {
                        for (biv_i, biv) in basic_ivs.iter().enumerate() {
                            if ty != biv.ty {
                                continue;
                            }
                            let matched = if lhs == biv.iv && is_inv_val(rhs) {
                                Some((InvFactor::Val(rhs), false))
                            } else if rhs == biv.iv && is_inv_val(lhs) {
                                Some((InvFactor::Val(lhs), false))
                            } else if lhs == biv.next && is_inv_val(rhs) {
                                Some((InvFactor::Val(rhs), true))
                            } else if rhs == biv.next && is_inv_val(lhs) {
                                Some((InvFactor::Val(lhs), true))
                            } else {
                                None
                            };
                            if let Some((fac, uses_next)) = matched {
                                let key = (biv_i, fac);
                                if !cand_uses.contains_key(&key) {
                                    if cand_order.len() >= MAX_SHADOW_IVS_PER_LOOP {
                                        break;
                                    }
                                    cand_order.push(key);
                                }
                                cand_uses.entry(key).or_default().push((dst, uses_next));
                                break;
                            }
                        }
                    }
                    Inst::IntBinImm { dst, ty, op: IntBinOp::Mul, lhs, imm } => {
                        let m = imm & ty.mask_u64();
                        // Power-of-2 / 0 multiplies are already 1-cycle shifts/zeros.
                        if m == 0 || m.is_power_of_two() {
                            continue;
                        }
                        for (biv_i, biv) in basic_ivs.iter().enumerate() {
                            if ty != biv.ty {
                                continue;
                            }
                            let matched = if lhs == biv.iv {
                                Some(false)
                            } else if lhs == biv.next {
                                Some(true)
                            } else {
                                None
                            };
                            if let Some(uses_next) = matched {
                                let key = (biv_i, InvFactor::Imm(m));
                                if !cand_uses.contains_key(&key) {
                                    if cand_order.len() >= MAX_SHADOW_IVS_PER_LOOP {
                                        break;
                                    }
                                    cand_order.push(key);
                                }
                                cand_uses.entry(key).or_default().push((dst, uses_next));
                                break;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        if cand_order.is_empty() {
            continue;
        }

        let before_blocks = f.blocks.len();
        let Some(pre) = ensure_preheader(f, &loops[idx]) else { continue };
        if f.blocks.len() > before_blocks {
            dom_dirty = true;
            for other in &mut loops[idx + 1..] {
                if other.body.contains(&hdr.0) {
                    other.body.insert(pre.0);
                }
            }
        }

        let mut repl: Vec<Val> = (0..f.val_ty.len() as u32).map(Val).collect();
        let mut dead_mul_dsts: FxSet<u32> = FxSet::default();

        for (biv_i, fac) in cand_order {
            let biv = basic_ivs[biv_i];
            // After `ensure_preheader`, find the single `(pre, init_v)` arg of `biv.iv`'s header Phi.
            let Some(init_v) = f.blocks[hdr.index()]
                .phis
                .iter()
                .find(|p| p.dst == biv.iv)
                .and_then(|p| p.args.iter().find(|&&(pred, _)| pred == pre).map(|&(_, v)| v))
            else {
                continue;
            };
            let mask = biv.ty.mask_u64();

            // Emit `s_init = init * K` in `pre` (folding `0` and constant `init`!).
            let init_const = find_const_val(f, init_v);
            let s_init = if init_const == Some(0) {
                let v = f.new_val(biv.ty);
                repl.push(v);
                f.blocks[pre.index()].insts.push(Inst::Const { dst: v, ty: biv.ty, val: 0 });
                v
            } else {
                match (init_const, fac) {
                    (Some(c0), InvFactor::Imm(c1)) => {
                        let v = f.new_val(biv.ty);
                        repl.push(v);
                        f.blocks[pre.index()].insts.push(Inst::Const {
                            dst: v,
                            ty: biv.ty,
                            val: c0.wrapping_mul(c1) & mask,
                        });
                        v
                    }
                    (None, InvFactor::Imm(c1)) => {
                        let v = f.new_val(biv.ty);
                        repl.push(v);
                        f.blocks[pre.index()].insts.push(Inst::IntBinImm {
                            dst: v,
                            ty: biv.ty,
                            op: IntBinOp::Mul,
                            lhs: init_v,
                            imm: c1,
                        });
                        v
                    }
                    (_, InvFactor::Val(kv)) => {
                        let v = f.new_val(biv.ty);
                        repl.push(v);
                        f.blocks[pre.index()].insts.push(Inst::IntBin {
                            dst: v,
                            ty: biv.ty,
                            op: IntBinOp::Mul,
                            lhs: init_v,
                            rhs: kv,
                        });
                        v
                    }
                }
            };

            // Allocate shadow IV Phi `s_phi` and step `s_next = s_phi +/- step * K`.
            let s_phi = f.new_val(biv.ty);
            repl.push(s_phi);
            let s_next = f.new_val(biv.ty);
            repl.push(s_next);
            let step_op = if biv.is_sub { IntBinOp::Sub } else { IntBinOp::Add };

            let step_inst = match fac {
                InvFactor::Imm(c1) => {
                    let stride = biv.step.wrapping_mul(c1) & mask;
                    Inst::IntBinImm { dst: s_next, ty: biv.ty, op: step_op, lhs: s_phi, imm: stride }
                }
                InvFactor::Val(kv) => {
                    let stride_v = if biv.step == 1 {
                        kv
                    } else {
                        let sv = f.new_val(biv.ty);
                        repl.push(sv);
                        f.blocks[pre.index()].insts.push(Inst::IntBinImm {
                            dst: sv,
                            ty: biv.ty,
                            op: IntBinOp::Mul,
                            lhs: kv,
                            imm: biv.step,
                        });
                        sv
                    };
                    Inst::IntBin { dst: s_next, ty: biv.ty, op: step_op, lhs: s_phi, rhs: stride_v }
                }
            };

            f.blocks[hdr.index()].phis.push(Phi {
                dst: s_phi,
                ty: biv.ty,
                args: vec![(pre, s_init), (latch, s_next)],
            });

            // Insert `s_next` immediately after `biv.next`'s definition so it dominates all `Mul(iv_next, K)` uses and `latch`!
            let insert_pos = f.blocks[biv.next_blk.index()]
                .insts
                .iter()
                .position(|i| i.dst() == Some(biv.next))
                .map_or(f.blocks[biv.next_blk.index()].insts.len(), |p| p + 1);
            f.blocks[biv.next_blk.index()].insts.insert(insert_pos, step_inst);

            for &(mul_dst, uses_next) in &cand_uses[&(biv_i, fac)] {
                repl[mul_dst.index()] = if uses_next { s_next } else { s_phi };
                dead_mul_dsts.insert(mul_dst.0);
            }
            any_changed = true;
        }

        if !dead_mul_dsts.is_empty() {
            for &bi in &body_blocks {
                f.blocks[bi as usize]
                    .insts
                    .retain(|i| !i.dst().is_some_and(|d| dead_mul_dsts.contains(&d.0)));
            }
            apply_val_replacements(f, &mut repl);
        }
    }

    if dom_dirty {
        *dom = DomTree::compute(f);
    }
    any_changed
}

/// Wave 119 (#C): Dominating `i < len` loop bounds-check elimination.
/// Eliminates redundant `ICmp`/`BrICmp` unsigned bounds checks inside loops from:
/// - Dominating guard edges `iv <u limit` / `limit >u iv` / `!(iv >=u limit)` inside or above the loop,
/// - Bottom-tested counted loops `iv = phi(init, iv + 1); BrICmp(ULt | Ne, iv_next, limit, hdr, exit)`
///   whose entry proves `init <u limit` (including `init == 0 && limit != 0`),
/// - Transitive `limit <=u outer_limit` via `min(a, b)` (`Select(ULt/ULe, a, b)`), non-underflowing
///   `SubImm(outer, k)`, or dominating `limit <=u outer` guards.
/// Runs even in large functions with `> 64` loops (where `ranges.rs` skips loop facts!).
fn elim_dom_loop_bounds_checks_with_ctx(f: &mut SsaFn, ctx: &LoopCtx) -> usize {
    if f.blocks.is_empty() || f.val_ty.is_empty() || ctx.loops.is_empty() {
        return 0;
    }
    crate::check::pass(f, "loop_opt.dom_bce", |f| elim_dom_loop_bounds_checks_pass(f, ctx))
}

fn elim_dom_loop_bounds_checks_pass(f: &mut SsaFn, ctx: &LoopCtx) -> usize {
    use crate::ir::ICmpOp;
    let nb = f.blocks.len();
    let nv = f.val_ty.len();
    let loops = &ctx.loops;
    let dom = &ctx.dom;
    let preds = &ctx.preds;
    let _ = nb;
    let mut def_loc: Vec<Option<(BlockId, usize)>> = vec![None; nv];
    let mut phi_loc: Vec<Option<(BlockId, usize)>> = vec![None; nv];
    let mut def_blk: Vec<Option<BlockId>> = vec![None; nv];
    for (bi, blk) in f.blocks.iter().enumerate() {
        let bid = BlockId(bi as u32);
        for (pi, phi) in blk.phis.iter().enumerate() {
            def_blk[phi.dst.index()] = Some(bid);
            phi_loc[phi.dst.index()] = Some((bid, pi));
        }
        for (ii, inst) in blk.insts.iter().enumerate() {
            inst.for_each_def(|d| {
                def_blk[d.index()] = Some(bid);
                def_loc[d.index()] = Some((bid, ii));
            });
        }
    }

    let get_inst = |v: Val| -> Option<&Inst> {
        let (b, ii) = def_loc[v.index()]?;
        f.blocks[b.index()].insts.get(ii)
    };

    // Extracts `(ty, op, lhs, rhs, then_bb, else_bb)` from `BrICmp` or `BrIf(ICmp)`.
    let term_cmp = |b: BlockId| -> Option<(Ty, ICmpOp, Val, Val, BlockId, BlockId)> {
        match f.blocks[b.index()].term {
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } if then_bb != else_bb => {
                Some((ty, op, lhs, rhs, then_bb, else_bb))
            }
            Terminator::BrIf { cond, then_bb, else_bb } if then_bb != else_bb => {
                if let Some(&Inst::ICmp { ty, op, lhs, rhs, .. }) = get_inst(cond) {
                    Some((ty, op, lhs, rhs, then_bb, else_bb))
                } else {
                    None
                }
            }
            _ => None,
        }
    };

    // Extracts `(ty, lo, hi)` if edge `p -> child` proves `lo <u hi` (`strict = true`) or `lo <=u hi` (`strict = false`).
    let edge_uord = |p: BlockId, child: BlockId, strict: bool| -> Option<(Ty, Val, Val)> {
        let (ty, op, lhs, rhs, then_bb, else_bb) = term_cmp(p)?;
        let eff_op = if then_bb == child {
            op
        } else if else_bb == child {
            op.invert()
        } else {
            return None;
        };
        match eff_op {
            ICmpOp::ULt => Some((ty, lhs, rhs)),
            ICmpOp::UGt => Some((ty, rhs, lhs)),
            ICmpOp::ULe if !strict => Some((ty, lhs, rhs)),
            ICmpOp::UGe if !strict => Some((ty, rhs, lhs)),
            _ => None,
        }
    };

    // Returns true if edge `p -> child` proves `v >=u min_val` (e.g. `v != 0` for `min_val == 1`).
    let edge_proves_uge = |p: BlockId, child: BlockId, ty: Ty, v: Val, min_val: u64| -> bool {
        if min_val == 0 {
            return true;
        }
        let check_imm = |cty: Ty, op: ICmpOp, lhs: Val, imm: u64, then_bb: BlockId, else_bb: BlockId| -> bool {
            if then_bb == else_bb || lhs != v || cty.bytes() != ty.bytes() {
                return false;
            }
            let eff_op = if then_bb == child {
                op
            } else if else_bb == child {
                op.invert()
            } else {
                return false;
            };
            let k = imm & cty.mask_u64();
            match eff_op {
                ICmpOp::Eq => k >= min_val,
                ICmpOp::Ne => min_val == 1 && k == 0,
                ICmpOp::UGt => k.saturating_add(1) >= min_val,
                ICmpOp::UGe => k >= min_val,
                _ => false,
            }
        };
        match f.blocks[p.index()].term {
            Terminator::BrICmpImm { ty: cty, op, lhs, imm, then_bb, else_bb } => {
                check_imm(cty, op, lhs, imm, then_bb, else_bb)
            }
            Terminator::BrIf { cond, then_bb, else_bb } => {
                if let Some(&Inst::ICmpImm { ty: cty, op, lhs, imm, .. }) = get_inst(cond) {
                    check_imm(cty, op, lhs, imm, then_bb, else_bb)
                } else {
                    false
                }
            }
            _ => false,
        }
    };

    // Walks single-pred dominator chain upward from `start` (up to 6 steps) to check if `check(p, child)` holds.
    fn dom_chain_proves(
        dom: &DomTree,
        preds: &[Vec<BlockId>],
        start: BlockId,
        mut check: impl FnMut(BlockId, BlockId) -> bool,
    ) -> bool {
        let mut cur = start;
        for _ in 0..6 {
            if preds[cur.index()].len() != 1 {
                let raw_id = dom.idom[cur.index()];
                if raw_id == u32::MAX || raw_id == cur.0 {
                    break;
                }
                cur = BlockId(raw_id);
                continue;
            }
            let p = preds[cur.index()][0];
            if check(p, cur) {
                return true;
            }
            if p == cur {
                break;
            }
            cur = p;
        }
        false
    }

    // Collects transitive upper bounds `outer` such that `limit <=u outer` dominates `at_blk`.
    let collect_upper_bounds = |ty: Ty, limit: Val, at_blk: BlockId| -> [Val; 4] {
        let mut out = [limit; 4];
        let mut n = 1usize;
        let mut push_u = |v: Val| {
            if n < out.len() && !out[..n].contains(&v) {
                out[n] = v;
                n += 1;
            }
        };
        // 1. `min(a, b)` via `Select(ICmp(ULt/ULe, a, b), a, b)` or `Select(ICmp(UGt/UGe, a, b), b, a)`.
        if let Some(&Inst::Select { ty: sty, cond, tval, fval, .. }) = get_inst(limit)
            && sty == ty
            && let Some(&Inst::ICmp { ty: cty, op, lhs, rhs, .. }) = get_inst(cond)
            && cty == ty
        {
            let is_min = match op {
                ICmpOp::ULt | ICmpOp::ULe => lhs == tval && rhs == fval,
                ICmpOp::UGt | ICmpOp::UGe => lhs == fval && rhs == tval,
                _ => false,
            };
            if is_min {
                push_u(tval);
                push_u(fval);
            }
        }
        // 2. Non-underflowing `SubImm(outer, k)` (`k >= 1` and `outer >=u k` dominates `at_blk`).
        if let Some(&Inst::IntBinImm { ty: sty, op: IntBinOp::Sub, lhs: outer, imm, .. }) = get_inst(limit)
            && sty == ty
        {
            let k = imm & ty.mask_u64();
            if k >= 1 && dom_chain_proves(&dom, &preds, at_blk, |p, c| edge_proves_uge(p, c, ty, outer, k)) {
                push_u(outer);
            }
        }
        // 2b. Unconditional unsigned-shrinking upper bounds:
        //     `(outer >> k) <=u outer`, `(outer & mask) <=u outer`, `(a & b) <=u a, b`,
        //     and `(outer / k) <=u outer` for `k >= 1`!
        match get_inst(limit) {
            Some(&Inst::IntBinImm { ty: sty, op: IntBinOp::LShr | IntBinOp::And, lhs: outer, .. })
                if sty == ty =>
            {
                push_u(outer);
            }
            Some(&Inst::IntBinImm { ty: sty, op: IntBinOp::UDiv, lhs: outer, imm, .. })
                if sty == ty && (imm & ty.mask_u64()) >= 1 =>
            {
                push_u(outer);
            }
            Some(&Inst::IntBin { ty: sty, op: IntBinOp::And, lhs, rhs, .. }) if sty == ty => {
                push_u(lhs);
                push_u(rhs);
            }
            _ => {}
        }
        // 3. Dominating `limit <=u outer` / `limit <u outer` guard on dominator chain.
        let mut cur = at_blk;
        for _ in 0..6 {
            if preds[cur.index()].len() == 1 {
                let p = preds[cur.index()][0];
                if let Some((cty, lo, hi)) = edge_uord(p, cur, false)
                    && cty == ty
                    && lo == limit
                {
                    push_u(hi);
                }
                if p == cur {
                    break;
                }
                cur = p;
            } else {
                let raw_id = dom.idom[cur.index()];
                if raw_id == u32::MAX || raw_id == cur.0 {
                    break;
                }
                cur = BlockId(raw_id);
            }
        }
        // Fill remaining slots with `limit` (caller checks `out.iter().copied()`).
        out
    };

    // Collected facts: `(dom_bb, ty, lhs, rhs)` meaning `lhs <u rhs` at every block dominated by `dom_bb`
    // (excluding the terminator of `guard_bb` when `dom_bb == guard_bb`, which never happens for single-pred edges).
    let mut inst_repls: Vec<(usize, usize, Val, u64)> = Vec::new();
    let mut term_rewrites: Vec<(usize, BlockId)> = Vec::new();
    let mut rewritten_terms: FxSet<usize> = FxSet::default();
    let mut rewritten_insts: FxSet<(usize, usize)> = FxSet::default();

    for lp in loops {
        let hdr = lp.header;
        if !dom.is_reachable(hdr) {
            continue;
        }
        let mut body_blocks: Vec<u32> = lp.body.iter().copied().collect();
        body_blocks.sort_unstable();

        // `(dom_bb, ty, lo, hi)` facts valid across blocks in `lp.body` dominated by `dom_bb`.
        let mut facts: Vec<(BlockId, Ty, Val, Val)> = Vec::new();

        // Source A: Single-predecessor guard edges inside `lp.body` (`BrICmp`/`BrIf(ICmp)` proving `lo <u hi`).
        for &bi in &body_blocks {
            let b = BlockId(bi);
            if preds[bi as usize].len() == 1 {
                let p = preds[bi as usize][0];
                if let Some((ty, lo, hi)) = edge_uord(p, b, true) {
                    for outer in collect_upper_bounds(ty, hi, b) {
                        let fact = (b, ty, lo, outer);
                        if !facts.contains(&fact) {
                            facts.push(fact);
                        }
                    }
                }
            }
        }

        // Source B: Bottom-tested counted loop `iv = phi[(pre, init), (latch, iv + 1)]` with
        // `BrICmp(ULt | Ne, iv_next, limit, hdr, exit)` and entry guard proving `init <u limit`.
        if lp.latches.len() == 1 {
            let latch = lp.latches[0];
            for phi in &f.blocks[hdr.index()].phis {
                if !matches!(phi.ty, Ty::I32 | Ty::I64) || phi.args.len() != 2 {
                    continue;
                }
                let (pre, init_v, next_v) = if phi.args[0].0 == latch && !lp.body.contains(&phi.args[1].0.0) {
                    (phi.args[1].0, phi.args[1].1, phi.args[0].1)
                } else if phi.args[1].0 == latch && !lp.body.contains(&phi.args[0].0.0) {
                    (phi.args[0].0, phi.args[0].1, phi.args[1].1)
                } else {
                    continue;
                };
                // Verify `next_v = AddImm(phi.dst, 1)` (unit step, no wraparound when `phi.dst <u limit`).
                let is_unit_add = matches!(
                    get_inst(next_v),
                    Some(&Inst::IntBinImm { ty, op: IntBinOp::Add, lhs, imm: 1, .. })
                        if ty == phi.ty && lhs == phi.dst
                );
                if !is_unit_add {
                    continue;
                }
                // Check latch terminator continues to `hdr` iff `next_v <u limit` or `next_v != limit`.
                let Some((cty, cop, clhs, crhs, tbb, ebb)) = term_cmp(latch) else { continue };
                if cty != phi.ty {
                    continue;
                }
                let eff_op = if tbb == hdr {
                    cop
                } else if ebb == hdr {
                    cop.invert()
                } else {
                    continue;
                };
                let limit_opt = match eff_op {
                    ICmpOp::ULt | ICmpOp::Ne if clhs == next_v => Some(crhs),
                    ICmpOp::UGt | ICmpOp::Ne if crhs == next_v => Some(clhs),
                    _ => None,
                };
                let Some(limit) = limit_opt else { continue };
                // `limit` must be loop-invariant (defined outside `lp.body` and dominating `hdr`).
                let limit_inv = def_blk[limit.index()]
                    .is_some_and(|db| !lp.body.contains(&db.0) && dom.dominates(db, hdr));
                if !limit_inv {
                    continue;
                }
                // Entry condition: either `init == 0` with `limit >=u 1`, OR `init <u limit` on `pre -> hdr` / dom chain!
                let init_is_zero = find_const_val(f, init_v) == Some(0);
                let entry_ok = if init_is_zero {
                    edge_proves_uge(pre, hdr, phi.ty, limit, 1)
                        || edge_uord(pre, hdr, true) == Some((phi.ty, init_v, limit))
                        || dom_chain_proves(&dom, &preds, pre, |p, c| {
                            edge_proves_uge(p, c, phi.ty, limit, 1)
                                || edge_uord(p, c, true) == Some((phi.ty, init_v, limit))
                        })
                } else {
                    edge_uord(pre, hdr, true) == Some((phi.ty, init_v, limit))
                        || dom_chain_proves(&dom, &preds, pre, |p, c| {
                            edge_uord(p, c, true) == Some((phi.ty, init_v, limit))
                        })
                };
                if entry_ok {
                    for outer in collect_upper_bounds(phi.ty, limit, pre) {
                        let fact = (hdr, phi.ty, phi.dst, outer);
                        if !facts.contains(&fact) {
                            facts.push(fact);
                        }
                    }
                }
            }
        }

        // Source C: Dominating pre-loop strict upper-bound guards (`mask <u slice_len` on dominator chain above `hdr`)
        // so masked indices (`(x & mask) <=u mask <u slice_len`) fold statically with zero loop cloning!
        {
            let mut cur = hdr;
            for _ in 0..6 {
                let raw_id = dom.idom[cur.index()];
                if raw_id == u32::MAX || raw_id == cur.0 {
                    break;
                }
                let p = BlockId(raw_id);
                if preds[cur.index()].len() == 1
                    && preds[cur.index()][0] == p
                    && let Some((ty, lo, hi)) = edge_uord(p, cur, true)
                {
                    for outer in collect_upper_bounds(ty, hi, cur) {
                        let fact = (hdr, ty, lo, outer);
                        if !facts.contains(&fact) {
                            facts.push(fact);
                        }
                    }
                }
                cur = p;
            }
        }

        if facts.is_empty() {
            continue;
        }

        // Check every block in `lp.body` against collected dominating facts!
        for &bi in &body_blocks {
            let b = BlockId(bi);
            let bi_u = bi as usize;
            let proved_ult = |ty: Ty, a: Val, c: Val| -> bool {
                // Direct match or `is_bounded_by_mask` match at the same type `ty`.
                let direct_hit = |cand_a: Val| -> bool {
                    facts.iter().any(|&(dbb, fty, flo, fhi)| {
                        if fty != ty || fhi != c || !dom.dominates(dbb, b) {
                            return false;
                        }
                        if flo == cand_a {
                            return true;
                        }
                        let mut bvis = [Val::INVALID; 8];
                        is_bounded_by_mask(f, &def_loc, &phi_loc, ty, cand_a, UpperMask::Val(flo), 0, &mut bvis, 0)
                    })
                };
                if direct_hit(a) {
                    return true;
                }
                // Wave 136: Unsigned-shrinking `LShr`: `(x >> k) <=u x <u c => (x >> k) <u c`.
                if let Some(&Inst::IntBinImm { ty: sty, op: IntBinOp::LShr, lhs: x, .. }) = get_inst(a)
                    && sty == ty
                    && direct_hit(x)
                {
                    return true;
                }
                // Wave 136: `ZExt` `newtype_index!` (`u32 -> usize`): if `a = ZExt(ty, a_narrow)`
                // and dominating `a_narrow <u lim_narrow` where `c = ZExt(ty, lim_narrow)` OR
                // `lim_narrow = Trunc(src_ty, c)` (always `<=u c` since `c mod 2^W <= c`!), then `a <u c`!
                if let Some(&Inst::ZExt { dst_ty, src_ty, src: a_narrow, .. }) = get_inst(a)
                    && dst_ty == ty
                {
                    let c_narrow = match get_inst(c) {
                        Some(&Inst::ZExt { dst_ty: cd, src_ty: cs, src, .. })
                            if cd == ty && cs == src_ty =>
                        {
                            Some(src)
                        }
                        _ => None,
                    };
                    if facts.iter().any(|&(dbb, fty, flo, fhi)| {
                        if fty != src_ty || !dom.dominates(dbb, b) {
                            return false;
                        }
                        let hi_ok = c_narrow == Some(fhi)
                            || matches!(
                                get_inst(fhi),
                                Some(&Inst::Trunc { dst_ty: td, src_ty: ts, src, .. })
                                    if td == src_ty && ts == ty && src == c
                            );
                        if !hi_ok {
                            return false;
                        }
                        if flo == a_narrow {
                            return true;
                        }
                        let mut bvis = [Val::INVALID; 8];
                        is_bounded_by_mask(
                            f,
                            &def_loc,
                            &phi_loc,
                            src_ty,
                            a_narrow,
                            UpperMask::Val(flo),
                            0,
                            &mut bvis,
                            0,
                        )
                    }) {
                        return true;
                    }
                }
                false
            };
            for (ii, inst) in f.blocks[bi_u].insts.iter().enumerate() {
                if rewritten_insts.contains(&(bi_u, ii)) {
                    continue;
                }
                if let Inst::ICmp { dst, ty, op, lhs, rhs } = *inst {
                    let folded = if proved_ult(ty, lhs, rhs) {
                        match op {
                            ICmpOp::ULt | ICmpOp::Ne => Some(1u64),
                            ICmpOp::UGe | ICmpOp::Eq => Some(0u64),
                            _ => None,
                        }
                    } else if proved_ult(ty, rhs, lhs) {
                        match op {
                            ICmpOp::UGt | ICmpOp::Ne => Some(1u64),
                            ICmpOp::ULe | ICmpOp::Eq => Some(0u64),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if let Some(cval) = folded {
                        rewritten_insts.insert((bi_u, ii));
                        inst_repls.push((bi_u, ii, dst, cval));
                    }
                }
            }
            if !rewritten_terms.contains(&bi_u)
                && let Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } = f.blocks[bi_u].term
                && then_bb != else_bb
            {
                let folded_tgt = if proved_ult(ty, lhs, rhs) {
                    match op {
                        ICmpOp::ULt | ICmpOp::Ne => Some(then_bb),
                        ICmpOp::UGe | ICmpOp::Eq => Some(else_bb),
                        _ => None,
                    }
                } else if proved_ult(ty, rhs, lhs) {
                    match op {
                        ICmpOp::UGt | ICmpOp::Ne => Some(then_bb),
                        ICmpOp::ULe | ICmpOp::Eq => Some(else_bb),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(tgt) = folded_tgt {
                    rewritten_terms.insert(bi_u);
                    term_rewrites.push((bi_u, tgt));
                }
            }
        }
    }

    let mut removed = 0usize;
    for (bi, ii, dst, cval) in inst_repls {
        f.blocks[bi].insts[ii] = Inst::Const { dst, ty: Ty::I8, val: cval };
        removed += 1;
    }
    for (bi, tgt) in term_rewrites {
        f.blocks[bi].term = Terminator::Jump(tgt);
        removed += 1;
    }
    removed
}

/// Wave 119 (#C): Pointer Induction-Variable Strength Reduction (`i * stride -> ptr += stride`).
/// Replaces loop-body pointer indexing `Add(base: Ptr, Shl/Mul(iv, stride))`, `PtrIdx(base, iv, scale)`,
/// and strided shadow-IV pointer adds (`Add(base: Ptr, s)` where `s = phi(0, s + stride)`) with a direct
/// `Ty::Ptr` shadow IV `ptr = phi(base + init * stride, ptr +/- step * stride)`.
/// Runs right after `lsr::addresses` and before `lsr::countdown` so remaining strided pointer loops
/// (`Call(&arr[i])`, `MemCpy`, `Atomic*`, `Prefetch`, single-access strided loops) lose both shift/mul + add
/// AND expose dead `iv` for `lsr::countdown`!
fn run_ptr_ivsr_with_dom(
    f: &mut SsaFn,
    loops: &mut [NaturalLoop],
    skip_headers: &FxSet<u32>,
    dom: &mut DomTree,
) -> bool {
    let has_cand = loops.iter().any(|lp| {
        !skip_headers.contains(&lp.header.0)
            && lp.latches.len() == 1
            && !f.blocks[lp.header.index()].phis.is_empty()
            && lp.body.iter().any(|&bi| {
                f.blocks[bi as usize].insts.iter().any(|i| {
                    matches!(
                        i,
                        Inst::PtrIdx { .. } | Inst::IntBin { ty: Ty::Ptr, op: IntBinOp::Add, .. }
                    )
                })
            })
    });
    if !has_cand {
        return false;
    }
    crate::check::pass(f, "loop_opt.ptr_ivsr", |f| run_ptr_ivsr_pass(f, loops, skip_headers, dom))
}

fn run_ptr_ivsr_pass(
    f: &mut SsaFn,
    loops: &mut [NaturalLoop],
    skip_headers: &FxSet<u32>,
    dom: &mut DomTree,
) -> bool {
    const MAX_PTR_SHADOW_IVS_PER_LOOP: usize = 4;
    let mut any_changed = false;
    let mut dom_dirty = false;

    for idx in 0..loops.len() {
        let hdr = loops[idx].header;
        if skip_headers.contains(&hdr.0) || loops[idx].latches.len() != 1 {
            continue;
        }
        if f.blocks[hdr.index()].phis.is_empty() {
            continue;
        }
        let body_has_ptr = loops[idx].body.iter().any(|&bi| {
            f.blocks[bi as usize].insts.iter().any(|i| {
                matches!(
                    i,
                    Inst::PtrIdx { .. } | Inst::IntBin { ty: Ty::Ptr, op: IntBinOp::Add, .. }
                )
            })
        });
        if !body_has_ptr {
            continue;
        }
        let latch = loops[idx].latches[0];
        if dom_dirty {
            *dom = DomTree::compute(f);
            dom_dirty = false;
        }
        if !dom.is_reachable(hdr) {
            continue;
        }

        let nv = f.val_ty.len();
        let mut def_block: Vec<Option<BlockId>> = vec![None; nv];
        let mut def_inst: Vec<Option<(BlockId, usize)>> = vec![None; nv];
        let mut use_cnt: Vec<u32> = vec![0; nv];
        for (bi, blk) in f.blocks.iter().enumerate() {
            let bid = BlockId(bi as u32);
            for phi in &blk.phis {
                def_block[phi.dst.index()] = Some(bid);
                for &(_, v) in &phi.args {
                    use_cnt[v.index()] = use_cnt[v.index()].saturating_add(1);
                }
            }
            for (ii, inst) in blk.insts.iter().enumerate() {
                inst.for_each_def(|d| {
                    def_block[d.index()] = Some(bid);
                    def_inst[d.index()] = Some((bid, ii));
                });
                inst.for_each_use(|u| use_cnt[u.index()] = use_cnt[u.index()].saturating_add(1));
            }
            blk.term.for_each_use(|u| use_cnt[u.index()] = use_cnt[u.index()].saturating_add(1));
        }

        let mut def_in_loop = vec![false; nv];
        for &bi in &loops[idx].body {
            let b = &f.blocks[bi as usize];
            for phi in &b.phis {
                def_in_loop[phi.dst.index()] = true;
            }
            for inst in &b.insts {
                inst.for_each_def(|d| def_in_loop[d.index()] = true);
            }
        }

        let is_inv_ptr = |v: Val| -> bool {
            f.val_ty[v.index()] == Ty::Ptr
                && !def_in_loop[v.index()]
                && def_block[v.index()].is_some_and(|db| db != hdr && dom.dominates(db, hdr))
        };

        #[derive(Clone, Copy)]
        struct PtrBasicIv {
            iv: Val,
            next: Val,
            next_blk: BlockId,
            is_sub: bool,
            step: u64,
        }

        let mut basic_ivs: Vec<PtrBasicIv> = Vec::new();
        // Maps any `Val` in an `AddImm`/`SubImm` chain from `biv.iv` (including 2×/4×/8× unrolled chains
        // `iv -> iv+1 -> iv+2 -> iv+3 -> iv+4`!) to `(biv_index, signed_step_delta_from_iv)`.
        let mut iv_chain: FxMap<u32, (usize, i64)> = FxMap::default();
        let body_blocks: Vec<u32> = {
            let mut v: Vec<u32> = loops[idx].body.iter().copied().collect();
            v.sort_unstable();
            v
        };

        for phi in &f.blocks[hdr.index()].phis {
            if phi.ty != Ty::I64 || phi.args.len() < 2 {
                continue;
            }
            let mut latch_val = None;
            let mut has_outside = false;
            let mut bad_in = false;
            for &(p, v) in &phi.args {
                if p == latch {
                    if latch_val.is_some() {
                        bad_in = true;
                    }
                    latch_val = Some(v);
                } else if loops[idx].body.contains(&p.0) {
                    bad_in = true;
                } else {
                    has_outside = true;
                }
            }
            let (Some(next), true, false) = (latch_val, has_outside, bad_in) else { continue };
            let Some(nb) = def_block[next.index()] else { continue };
            if !loops[idx].body.contains(&nb.0) || !dom.dominates(nb, latch) {
                continue;
            }
            // Walk up to 8 `AddImm`/`SubImm` steps from `next` back to `phi.dst` to support both
            // rolled (`next = iv + step`) and unrolled (`iv -> iv+1 -> ... -> iv+4`) induction chains!
            let mut chain_nodes: [(Val, i64); 9] = [(Val(0), 0); 9];
            let mut n_chain = 0usize;
            let mut cur = next;
            let mut reached = false;
            let mut rev_deltas: [i64; 8] = [0; 8];
            for step_i in 0..8 {
                let Some((ib, ii)) = def_inst[cur.index()] else { break };
                if !loops[idx].body.contains(&ib.0) {
                    break;
                }
                let Inst::IntBinImm { dst, ty: Ty::I64, op, lhs, imm } = f.blocks[ib.index()].insts[ii] else {
                    break;
                };
                if dst != cur || imm == 0 {
                    break;
                }
                let delta: i64 = match op {
                    IntBinOp::Add => {
                        let neg = imm.wrapping_neg();
                        if neg > 0 && neg <= 64 { -(neg as i64) } else if imm <= 4096 { imm as i64 } else { break }
                    }
                    IntBinOp::Sub if imm <= 4096 => -(imm as i64),
                    _ => break,
                };
                chain_nodes[n_chain] = (cur, 0);
                rev_deltas[step_i] = delta;
                n_chain += 1;
                cur = lhs;
                if cur == phi.dst {
                    reached = true;
                    break;
                }
            }
            if !reached || n_chain == 0 {
                continue;
            }
            let total_delta: i64 = rev_deltas[..n_chain].iter().sum();
            if total_delta == 0 {
                continue;
            }
            let (is_sub, step) = if total_delta < 0 { (true, total_delta.unsigned_abs()) } else { (false, total_delta as u64) };
            let biv_i = basic_ivs.len();
            basic_ivs.push(PtrBasicIv { iv: phi.dst, next, next_blk: nb, is_sub, step });
            iv_chain.insert(phi.dst.0, (biv_i, 0));
            // `chain_nodes[n_chain - 1]` is closest to `phi.dst`, `chain_nodes[0]` is `next`.
            let mut acc_delta: i64 = 0;
            for k in (0..n_chain).rev() {
                acc_delta = acc_delta.saturating_add(rev_deltas[k]);
                iv_chain.insert(chain_nodes[k].0.0, (biv_i, acc_delta));
            }
        }

        if basic_ivs.is_empty() {
            continue;
        }

        // Match `off_v` to `(biv_i, stride, iv_delta, optional_off_val_to_prune)`.
        let match_scaled_iv = |off_v: Val| -> Option<(usize, u64, i64, Option<Val>)> {
            // Direct shadow IV `Add(base, iv + delta)` (e.g. `s = phi(0, s + 24)` from `run_ivsr`!)
            if let Some(&(biv_i, delta)) = iv_chain.get(&off_v.0) {
                let biv = basic_ivs[biv_i];
                if biv.step >= 2 || use_cnt[off_v.index()] <= 2 {
                    return Some((biv_i, 1, delta, None));
                }
            }
            let (ob, oii) = def_inst[off_v.index()]?;
            if !loops[idx].body.contains(&ob.0) {
                return None;
            }
            let (inner_v, stride) = match f.blocks[ob.index()].insts[oii] {
                Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::Shl, lhs, imm, .. } if (1..=12).contains(&imm) => {
                    (lhs, 1u64 << imm)
                }
                Inst::IntBinImm { ty: Ty::I64, op: IntBinOp::Mul, lhs, imm, .. } if (2..=4096).contains(&imm) => {
                    (lhs, imm)
                }
                _ => return None,
            };
            let &(biv_i, delta) = iv_chain.get(&inner_v.0)?;
            Some((biv_i, stride, delta, Some(off_v)))
        };

        // Key: `(biv_i, base, stride)` -> list of `(elem_ptr_dst, elem_blk, iv_delta, opt_off_v)`.
        let mut cand_order: Vec<(usize, Val, u64)> = Vec::new();
        let mut cand_uses: FxMap<(usize, Val, u64), Vec<(Val, BlockId, i64, Option<Val>)>> = FxMap::default();
        for &bi in &body_blocks {
            let bid = BlockId(bi);
            for inst in &f.blocks[bi as usize].insts {
                match *inst {
                    Inst::IntBin { dst, ty: Ty::Ptr, op: IntBinOp::Add, lhs, rhs } => {
                        let (base, off_v) = if is_inv_ptr(lhs) && f.val_ty[rhs.index()] == Ty::I64 {
                            (lhs, rhs)
                        } else if is_inv_ptr(rhs) && f.val_ty[lhs.index()] == Ty::I64 {
                            (rhs, lhs)
                        } else {
                            continue;
                        };
                        let Some((biv_i, stride, delta, opt_off)) = match_scaled_iv(off_v) else { continue };
                        let Some(byte_step) = basic_ivs[biv_i].step.checked_mul(stride) else { continue };
                        if byte_step == 0 || byte_step > 4096 {
                            continue;
                        }
                        if delta != 0 && (delta.unsigned_abs().saturating_mul(stride)) > 4096 {
                            continue;
                        }
                        let key = (biv_i, base, stride);
                        if !cand_uses.contains_key(&key) {
                            if cand_order.len() >= MAX_PTR_SHADOW_IVS_PER_LOOP {
                                continue;
                            }
                            cand_order.push(key);
                        }
                        cand_uses.entry(key).or_default().push((dst, bid, delta, opt_off));
                    }
                    Inst::PtrIdx { dst, base, idx: idx_v, scale } if (1..=4).contains(&scale) && is_inv_ptr(base) => {
                        // `PtrIdx::scale` is a shift count in `0..=4` (`base + (idx << scale)`), NOT bytes!
                        let stride = 1u64 << scale;
                        let Some(&(biv_i, delta)) = iv_chain.get(&idx_v.0) else { continue };
                        let Some(byte_step) = basic_ivs[biv_i].step.checked_mul(stride) else { continue };
                        if byte_step == 0 || byte_step > 4096 {
                            continue;
                        }
                        if delta != 0 && (delta.unsigned_abs().saturating_mul(stride)) > 4096 {
                            continue;
                        }
                        let key = (biv_i, base, stride);
                        if !cand_uses.contains_key(&key) {
                            if cand_order.len() >= MAX_PTR_SHADOW_IVS_PER_LOOP {
                                continue;
                            }
                            cand_order.push(key);
                        }
                        cand_uses.entry(key).or_default().push((dst, bid, delta, None));
                    }
                    _ => {}
                }
            }
        }

        if cand_order.is_empty() {
            continue;
        }

        let before_blocks = f.blocks.len();
        let Some(pre) = ensure_preheader(f, &loops[idx]) else { continue };
        if f.blocks.len() > before_blocks {
            dom_dirty = true;
            for other in &mut loops[idx + 1..] {
                if other.body.contains(&hdr.0) {
                    other.body.insert(pre.0);
                }
            }
        }
        let pre_unwinds = matches!(f.blocks[pre.index()].insts.last(), Some(Inst::Call(c)) if c.lpad.is_some());

        let mut repl: Vec<Val> = (0..f.val_ty.len() as u32).map(Val).collect();
        let mut dead_dsts: FxSet<u32> = FxSet::default();
        let mut off_replaced_uses: FxMap<u32, u32> = FxMap::default();

        for (biv_i, base, stride) in cand_order {
            let biv = basic_ivs[biv_i];
            let Some(init_v) = f.blocks[hdr.index()]
                .phis
                .iter()
                .find(|p| p.dst == biv.iv)
                .and_then(|p| p.args.iter().find(|&&(pred, _)| pred == pre).map(|&(_, v)| v))
            else {
                continue;
            };
            let init_const = find_const_val(f, init_v);
            if init_const != Some(0) && pre_unwinds {
                continue;
            }
            let ptr_init = if init_const == Some(0) {
                base
            } else if let Some(c0) = init_const {
                let byte_off = c0.wrapping_mul(stride);
                if byte_off == 0 {
                    base
                } else {
                    let v = f.new_val(Ty::Ptr);
                    repl.push(v);
                    f.blocks[pre.index()].insts.push(Inst::IntBinImm {
                        dst: v,
                        ty: Ty::Ptr,
                        op: IntBinOp::Add,
                        lhs: base,
                        imm: byte_off,
                    });
                    v
                }
            } else {
                let off0 = if stride == 1 {
                    init_v
                } else if stride.is_power_of_two() {
                    let v = f.new_val(Ty::I64);
                    repl.push(v);
                    f.blocks[pre.index()].insts.push(Inst::IntBinImm {
                        dst: v,
                        ty: Ty::I64,
                        op: IntBinOp::Shl,
                        lhs: init_v,
                        imm: stride.trailing_zeros() as u64,
                    });
                    v
                } else {
                    let v = f.new_val(Ty::I64);
                    repl.push(v);
                    f.blocks[pre.index()].insts.push(Inst::IntBinImm {
                        dst: v,
                        ty: Ty::I64,
                        op: IntBinOp::Mul,
                        lhs: init_v,
                        imm: stride,
                    });
                    v
                };
                let p0 = f.new_val(Ty::Ptr);
                repl.push(p0);
                f.blocks[pre.index()].insts.push(Inst::IntBin {
                    dst: p0,
                    ty: Ty::Ptr,
                    op: IntBinOp::Add,
                    lhs: base,
                    rhs: off0,
                });
                p0
            };

            let byte_step = biv.step.wrapping_mul(stride);
            let step_op = if biv.is_sub { IntBinOp::Sub } else { IntBinOp::Add };
            let ptr_phi = f.new_val(Ty::Ptr);
            repl.push(ptr_phi);
            let ptr_next = f.new_val(Ty::Ptr);
            repl.push(ptr_next);

            f.blocks[hdr.index()].phis.push(Phi {
                dst: ptr_phi,
                ty: Ty::Ptr,
                args: vec![(pre, ptr_init), (latch, ptr_next)],
            });

            let insert_pos = f.blocks[biv.next_blk.index()]
                .insts
                .iter()
                .position(|i| i.dst() == Some(biv.next))
                .map_or(f.blocks[biv.next_blk.index()].insts.len(), |p| p + 1);
            f.blocks[biv.next_blk.index()].insts.insert(
                insert_pos,
                Inst::IntBinImm { dst: ptr_next, ty: Ty::Ptr, op: step_op, lhs: ptr_phi, imm: byte_step },
            );

            let next_signed: i64 = if biv.is_sub { -(biv.step as i64) } else { biv.step as i64 };
            for &(elem_dst, elem_blk, delta, opt_off) in &cand_uses[&(biv_i, base, stride)] {
                if delta == 0 {
                    repl[elem_dst.index()] = ptr_phi;
                    dead_dsts.insert(elem_dst.0);
                } else if delta == next_signed && dom.dominates(biv.next_blk, elem_blk) {
                    repl[elem_dst.index()] = ptr_next;
                    dead_dsts.insert(elem_dst.0);
                } else {
                    // Rewrite `elem_dst = Add(base, Shl/Mul(iv + delta, stride))` in-place to
                    // `elem_dst = IntBinImm(Add/Sub, ptr_phi, |delta| * stride)` (zero shift/mul)!
                    let byte_off = delta.unsigned_abs().wrapping_mul(stride);
                    let off_op = if delta < 0 { IntBinOp::Sub } else { IntBinOp::Add };
                    if let Some(pos) = f.blocks[elem_blk.index()].insts.iter().position(|i| i.dst() == Some(elem_dst)) {
                        f.blocks[elem_blk.index()].insts[pos] = Inst::IntBinImm {
                            dst: elem_dst,
                            ty: Ty::Ptr,
                            op: off_op,
                            lhs: ptr_phi,
                            imm: byte_off,
                        };
                    }
                }
                if let Some(ov) = opt_off {
                    *off_replaced_uses.entry(ov.0).or_insert(0) += 1;
                }
            }
            any_changed = true;
        }

        // Also prune any intermediate `Shl`/`Mul` offset instruction whose uses were ALL replaced!
        for (ov, rcnt) in off_replaced_uses {
            if use_cnt[ov as usize] == rcnt {
                dead_dsts.insert(ov);
            }
        }

        if !dead_dsts.is_empty() {
            for &bi in &body_blocks {
                f.blocks[bi as usize]
                    .insts
                    .retain(|i| !i.dst().is_some_and(|d| dead_dsts.contains(&d.0)));
            }
            apply_val_replacements(f, &mut repl);
        }
    }

    any_changed
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ICmpOp;
    use crate::ir::{VecBinOp, VecElem};
    use crate::ir::AbiReg;

    /// Whether no loop computes `v`.
    fn moved_out(f: &SsaFn, v: Val) -> bool {
        f.blocks.iter().all(|b| b.loop_depth == 0 || b.insts.iter().all(|i| i.dst() != Some(v)))
    }

    #[test]
    fn tce_rewrites_self_tail_recursion_into_loop() {
        let mut f = SsaFn::new(7, "gcd".into());
        let b0 = f.new_block();
        let b_done = f.new_block();
        let b_rec = f.new_block();
        let a = f.new_val(Ty::I64);
        let b = f.new_val(Ty::I64);
        let rem = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: b,
            imm: 0,
            then_bb: b_done,
            else_bb: b_rec,
        };
        f.blocks[b_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, a)]);
        f.blocks[b_rec.index()].insts = vec![Inst::IntBin { dst: rem, ty: Ty::I64, op: IntBinOp::URem, lhs: a, rhs: b }];
        f.blocks[b_rec.index()].term = Terminator::TailCall {
            target: CallTarget::Direct(7),
            args: vec![(AbiReg::Gpr(0), Ty::I64, b), (AbiReg::Gpr(1), Ty::I64, rem)],
        };

        let st = run(&mut f, &OptConfig::for_mode(2));
        assert_eq!(st.tce_applied, 1);
        assert!(f.verify().is_ok());
        assert!(!f.blocks.iter().any(|blk| matches!(blk.term, Terminator::TailCall { .. })));
        assert!(f.blocks.iter().any(|blk| blk.loop_depth >= 1));
    }

    #[test]
    fn bce_and_licm_optimize_counted_array_loop() {
        let mut f = SsaFn::new(0, "sum_slice_i32".into());
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_chk = f.new_block();
        let b_oob = f.new_block();
        let b_body = f.new_block();
        let b_exit = f.new_block();
        let ptr = f.new_val(Ty::Ptr);
        let len = f.new_val(Ty::I64);
        let scale_k = f.new_val(Ty::I32);
        let zero64 = f.new_val(Ty::I64);
        let zero32 = f.new_val(Ty::I32);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I32);
        let inv_mul = f.new_val(Ty::I32);
        let elem = f.new_val(Ty::I32);
        let prod = f.new_val(Ty::I32);
        let acc_next = f.new_val(Ty::I32);
        let iv_next = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, ptr),
            (AbiReg::Gpr(1), Ty::I64, len),
            (AbiReg::Gpr(2), Ty::I32, scale_k),
        ];
        f.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: scale_k, ty: Ty::I32, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: zero64, ty: Ty::I64, val: 0 },
            Inst::Const { dst: zero32, ty: Ty::I32, val: 0 },
        ];
        f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, zero64), (b_body, iv_next)] },
            Phi { dst: acc, ty: Ty::I32, args: vec![(b_pre, zero32), (b_body, acc_next)] },
        ];
        f.blocks[b_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv,
            rhs: len,
            then_bb: b_chk,
            else_bb: b_exit,
        };
        f.blocks[b_chk.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv,
            rhs: len,
            then_bb: b_body,
            else_bb: b_oob,
        };
        f.blocks[b_oob.index()].term = Terminator::Trap;
        f.blocks[b_body.index()].insts = vec![
            Inst::IntBinImm { dst: inv_mul, ty: Ty::I32, op: IntBinOp::Add, lhs: scale_k, imm: 3 },
            Inst::LoadIdx { dst: elem, ty: Ty::I32, base: ptr, idx: iv, scale: 2 },
            Inst::IntBin { dst: prod, ty: Ty::I32, op: IntBinOp::Mul, lhs: elem, rhs: inv_mul },
            Inst::IntBin { dst: acc_next, ty: Ty::I32, op: IntBinOp::Add, lhs: acc, rhs: prod },
            Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, acc)]);

        let st = run(&mut f, &OptConfig::for_mode(3));
        assert!(f.verify().is_ok());
        assert_eq!(st.bce_removed, 1, "bounds check must be eliminated");
        assert_eq!(st.vectorized_loops, 1, "i32 sum loop must NEON-vectorize at -O3 after BCE!");
        assert!(f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::VecReduceAdd { elem: VecElem::I32, .. }))));
        assert!(
            moved_out(&f, inv_mul),
            "loop-invariant `scale_k + 3` must be hoisted into preheader"
        );
    }

    #[test]
    fn neon_vectorizes_i32_clamp_into_native_smin_smax_with_alias_guard_and_2round_idempotence() {
        let mut f = SsaFn::new(0, "clamp_i32_out".into());
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_exit = f.new_block();
        let src = f.new_val(Ty::Ptr);
        let dst = f.new_val(Ty::Ptr);
        let len = f.new_val(Ty::I64);
        let lo = f.new_val(Ty::I32);
        let hi = f.new_val(Ty::I32);
        let zero = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let v = f.new_val(Ty::I32);
        let c_lo = f.new_val(Ty::I8);
        let s1 = f.new_val(Ty::I32);
        let c_hi = f.new_val(Ty::I8);
        let s2 = f.new_val(Ty::I32);
        let iv_next = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, src),
            (AbiReg::Gpr(1), Ty::Ptr, dst),
            (AbiReg::Gpr(2), Ty::I64, len),
            (AbiReg::Gpr(3), Ty::I32, lo),
            (AbiReg::Gpr(4), Ty::I32, hi),
        ];
        f.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: src, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: dst, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: lo, ty: Ty::I32, reg: AbiReg::Gpr(3) },
            Inst::Param { dst: hi, ty: Ty::I32, reg: AbiReg::Gpr(4) },
            Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_hdr.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, zero), (b_body, iv_next)] }];
        f.blocks[b_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv,
            rhs: len,
            then_bb: b_body,
            else_bb: b_exit,
        };
        f.blocks[b_body.index()].insts = vec![
            Inst::LoadIdx { dst: v, ty: Ty::I32, base: src, idx: iv, scale: 2 },
            Inst::ICmp { dst: c_lo, ty: Ty::I32, op: ICmpOp::SLt, lhs: v, rhs: lo },
            Inst::Select { dst: s1, ty: Ty::I32, cond: c_lo, tval: lo, fval: v },
            Inst::ICmp { dst: c_hi, ty: Ty::I32, op: ICmpOp::SGt, lhs: s1, rhs: hi },
            Inst::Select { dst: s2, ty: Ty::I32, cond: c_hi, tval: hi, fval: s1 },
            Inst::StoreIdx { ty: Ty::I32, base: dst, idx: iv, scale: 2, val: s2 },
            Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![]);

        let cfg = OptConfig::for_mode(3);
        let mut total_vec = 0usize;
        for _ in 0..2 {
            crate::sccp::run(&mut f);
            crate::gvn::run(&mut f, cfg.opt_mode);
            crate::mem_opt::run(&mut f);
            let st = run(&mut f, &cfg);
            total_vec += st.vectorized_loops;
            assert!(f.verify().is_ok());
        }
        crate::sccp::run(&mut f);
        crate::gvn::run(&mut f, cfg.opt_mode);
        assert!(f.verify().is_ok());
        assert_eq!(total_vec, 1, "must vectorize exactly once across 2 rounds");
        assert!(f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(
            i,
            Inst::VecBin { elem: VecElem::I32, op: VecBinOp::MaxS, .. }
        ))));
        assert!(f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(
            i,
            Inst::VecBin { elem: VecElem::I32, op: VecBinOp::MinS, .. }
        ))));
    }

    #[test]
    fn i64_mul_dot_product_unrolls_instead_of_illegal_neon_mul2d() {
        let mut f = SsaFn::new(0, "dot_i64".into());
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_exit = f.new_block();
        let a = f.new_val(Ty::Ptr);
        let b = f.new_val(Ty::Ptr);
        let len = f.new_val(Ty::I64);
        let zero = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let ea = f.new_val(Ty::I64);
        let eb = f.new_val(Ty::I64);
        let prod = f.new_val(Ty::I64);
        let acc_next = f.new_val(Ty::I64);
        let iv_next = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, a),
            (AbiReg::Gpr(1), Ty::Ptr, b),
            (AbiReg::Gpr(2), Ty::I64, len),
        ];
        f.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: a, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, zero), (b_body, iv_next)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b_pre, zero), (b_body, acc_next)] },
        ];
        f.blocks[b_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv,
            rhs: len,
            then_bb: b_body,
            else_bb: b_exit,
        };
        f.blocks[b_body.index()].insts = vec![
            Inst::LoadIdx { dst: ea, ty: Ty::I64, base: a, idx: iv, scale: 3 },
            Inst::LoadIdx { dst: eb, ty: Ty::I64, base: b, idx: iv, scale: 3 },
            Inst::IntBin { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: ea, rhs: eb },
            Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: prod },
            Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let st = run(&mut f, &OptConfig::for_mode(3));
        assert!(f.verify().is_ok());
        assert_eq!(st.vectorized_loops, 0, "must NOT emit illegal ARM64 NEON mul.2d!");
        assert!(st.changed, "must fall back cleanly to 4x scalar loop unrolling");
        assert!(f.blocks.iter().any(|blk| {
            blk.insts.iter().filter(|i| matches!(i, Inst::IntBin { op: IntBinOp::Mul, .. })).count() == 4
        }));
    }

    /// `loop { check(p); x += *p; if i >= from { x ^= *p } }`: `check` may not come back, so no read of `p` goes in front of
    /// the loop. Without the call, or with the call behind the first read, both do.
    #[test]
    fn licm_leaves_a_load_behind_a_call_that_may_not_come_back() {
        use crate::testgen::Build;
        for (place, moves) in [(0, true), (1, false), (2, true)] {
            let (mut b, p) = Build::new(3, 5);
            let check = |b: &mut Build| {
                b.push(Inst::Call(Box::new(crate::ir::CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, p[0])],
                    rets: Vec::new(),
                    lpad: None,
                    lpad_catch: false,
                })))
            };
            let zero = b.konst(0);
            b.jump(1);
            b.to(1);
            let (i, x) = (b.phi(&[(0, zero)]), b.phi(&[(0, zero)]));
            if place == 1 {
                check(&mut b);
            }
            let first = b.def(Ty::I64, |dst| Inst::Load { dst, ty: Ty::I64, ptr: p[0], off: 8 });
            if place == 2 {
                check(&mut b);
            }
            let y = b.bin(IntBinOp::Add, x, first);
            b.br(ICmpOp::UGe, i, p[1], 2, 3);
            b.to(2);
            let again = b.def(Ty::I64, |dst| Inst::Load { dst, ty: Ty::I64, ptr: p[0], off: 8 });
            let z = b.bin(IntBinOp::Xor, y, again);
            b.jump(3);
            b.to(3);
            let w = b.phi(&[(1, y), (2, z)]);
            let next = b.imm(IntBinOp::Add, i, 1);
            (b.arg(i, 3, next), b.arg(x, 3, w));
            b.br(ICmpOp::ULt, next, p[2], 1, 4);
            b.to(4);
            b.ret(&[w]);
            let mut f = b.f;
            f.verify().unwrap();
            // (It only reads if it comes back, so the loop does not write.)
            let attrs = [FnAttrs::from_bits(0), FnAttrs::from_bits(FnAttrs::NO_UNWIND | FnAttrs::READ_ONLY)];
            let mut loops = find_loops(&mut f);
            run_licm(&mut f, &mut loops, Some(&attrs));
            f.verify().unwrap();
            let stays = |b: usize, v: Val| f.blocks[b].insts.iter().any(|i| i.dst() == Some(v));
            assert_eq!((stays(1, first), stays(2, again)), (!moves, !moves), "the call at {place}");
        }
    }

    /// `x = *p; if drop { free(p) } for i in 0..n { if i >= from { x += *p } }`: `from` may say that `p` is gone.
    #[test]
    fn licm_leaves_a_load_in_the_loop_when_the_memory_may_be_gone() {
        use crate::testgen::Build;
        // Where the call is: nowhere, above the first load, on one way to the loop, behind the loop inside another one.
        for (place, moves) in [(0, true), (1, true), (2, false), (3, false)] {
            let (mut b, p) = Build::new(3, 9);
            let call = |b: &mut Build| {
                b.push(Inst::Call(Box::new(crate::ir::CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, p[0])],
                    rets: Vec::new(),
                    lpad: None,
                    lpad_catch: false,
                })))
            };
            let zero = b.konst(0);
            if place == 1 {
                call(&mut b);
            }
            let first = b.def(Ty::I64, |dst| Inst::Load { dst, ty: Ty::I64, ptr: p[0], off: 8 });
            b.br_imm(ICmpOp::Eq, p[1], 3, 1, 2);
            b.to(1);
            if place == 2 {
                call(&mut b);
            }
            b.jump(2);
            b.to(2);
            b.jump(3);
            // The outer loop.
            b.to(3);
            let j = b.phi(&[(2, zero)]);
            b.jump(4);
            b.to(4);
            let (i, x) = (b.phi(&[(3, zero)]), b.phi(&[(3, first)]));
            b.br(ICmpOp::UGe, i, p[1], 5, 6);
            b.to(5);
            let again = b.def(Ty::I64, |dst| Inst::Load { dst, ty: Ty::I64, ptr: p[0], off: 8 });
            let sum = b.bin(IntBinOp::Add, x, again);
            b.jump(6);
            b.to(6);
            let y = b.phi(&[(4, x), (5, sum)]);
            let next = b.imm(IntBinOp::Add, i, 1);
            (b.arg(i, 6, next), b.arg(x, 6, y));
            b.br(ICmpOp::ULt, next, p[2], 4, 7);
            b.to(7);
            if place == 3 {
                call(&mut b);
            }
            let next = b.imm(IntBinOp::Add, j, 1);
            b.arg(j, 7, next);
            b.br_imm(ICmpOp::ULt, next, 5, 3, 8);
            b.to(8);
            b.ret(&[y]);
            let mut f = b.f;
            f.verify().unwrap();
            let mut loops = find_loops(&mut f);
            run_licm(&mut f, &mut loops, None);
            f.verify().unwrap();
            let inner = |i: &Inst| i.dst() == Some(again);
            let stays = f.blocks[5].insts.iter().any(inner);
            assert_eq!(stays, !moves, "the call at {place}");
        }
    }

    #[test]
    fn licm_does_not_hoist_v128_across_loop_with_call() {
        let mut f = SsaFn::new(0, "licm_v128_call".into());
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_exit = f.new_block();

        let n = f.new_val(Ty::I64);
        let x = f.new_val(Ty::I64);
        let z = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let splat = f.new_val(Ty::V128);
        let scalar_inv = f.new_val(Ty::I64);
        let ext = f.new_val(Ty::I64);
        let call_ret = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        let acc_n = f.new_val(Ty::I64);
        let iv_n = f.new_val(Ty::I64);
        let slot = f.new_slot(16, 16, 0);
        let slot_p = f.new_val(Ty::Ptr);

        f.params = vec![(AbiReg::Gpr(0), Ty::I64, n), (AbiReg::Gpr(1), Ty::I64, x)];
        f.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            Inst::StackAddr { dst: slot_p, slot, off: 0 },
        ];
        f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, z), (b_body, iv_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b_pre, z), (b_body, acc_n)] },
        ];
        f.blocks[b_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv,
            rhs: n,
            then_bb: b_body,
            else_bb: b_exit,
        };
        f.blocks[b_body.index()].insts = vec![
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(42),
                args: vec![(AbiReg::Gpr(0), Ty::I64, acc)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, call_ret)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::VecSplat { dst: splat, elem: VecElem::I64, src: x },
            Inst::VecStore { ptr: slot_p, off: 0, val: splat },
            Inst::Load { dst: ext, ty: Ty::I64, ptr: slot_p, off: 0 },
            Inst::IntBinImm { dst: scalar_inv, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 7 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: call_ret, rhs: ext },
            Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: scalar_inv },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let st = run(&mut f, &OptConfig::for_mode(2));
        assert!(st.changed);
        assert!(f.verify().is_ok());
        assert!(
            moved_out(&f, scalar_inv),
            "scalar invariant op must still hoist to preheader"
        );
        assert!(
            !moved_out(&f, splat),
            "V128 VecSplat must NOT hoist above a Call in the loop (zero callee-saved Q regs on ARM64!)"
        );
    }

    #[test]
    fn loop_rotation_skips_when_header_inst_feeds_back_into_header_phi() {
        // Models if-converted `Range::<usize>::fold` (`#1897`):
        // `b_hdr.insts` computes `v_next = iv + 1` and feeds `v_next` directly back into `b_hdr.phis`
        // `(b_body, v_next)` without using `v_next` inside `b_body`!
        // `run_loop_rotation` MUST detect `v_next` escapes into `b_hdr.phis` and NOT delete `v_next`!
        let mut f = SsaFn::new(0, "range_fold_hdr_backedge".into());
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_exit = f.new_block();
        let n = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let v_next = f.new_val(Ty::I64);
        let acc_next = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, n)];
        f.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, c0), (b_body, v_next)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b_pre, c0), (b_body, acc_next)] },
        ];
        // `v_next` defined in `b_hdr.insts` and fed back ONLY to `b_hdr.phis`!
        f.blocks[b_hdr.index()].insts = vec![Inst::IntBinImm {
            dst: v_next,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: iv,
            imm: 1,
        }];
        f.blocks[b_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv,
            rhs: n,
            then_bb: b_body,
            else_bb: b_exit,
        };
        f.blocks[b_body.index()].insts = vec![Inst::IntBin {
            dst: acc_next,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: acc,
            rhs: iv,
        }];
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let _ = run(&mut f, &OptConfig::for_mode(3));
        f.verify().expect("SSA verify failed");

        // Verify EVERY reachable Phi/inst/term operand is actually defined in a dominating block (no orphaned `v_next`!).
        let dom = DomTree::compute(&f);
        let mut def_blk: Vec<Option<BlockId>> = vec![None; f.val_ty.len()];
        for (bi, b) in f.blocks.iter().enumerate() {
            let bid = BlockId(bi as u32);
            for phi in &b.phis {
                def_blk[phi.dst.index()] = Some(bid);
            }
            for inst in &b.insts {
                inst.for_each_def(|d| def_blk[d.index()] = Some(bid));
            }
        }
        assert!(
            def_blk[v_next.index()].is_some(),
            "v_next defined in hdr.insts must NEVER be orphaned by loop rotation!"
        );
        for (bi, b) in f.blocks.iter().enumerate() {
            let bid = BlockId(bi as u32);
            if !dom.is_reachable(bid) {
                continue;
            }
            for phi in &b.phis {
                for &(pred, v) in &phi.args {
                    if !dom.is_reachable(pred) {
                        continue;
                    }
                    let db = def_blk[v.index()].expect("phi arg must be defined");
                    assert!(dom.dominates(db, pred));
                }
            }
            for inst in &b.insts {
                inst.for_each_use(|u| {
                    let db = def_blk[u.index()].expect("inst operand must be defined");
                    assert!(dom.dominates(db, bid));
                });
            }
            b.term.for_each_use(|u| {
                let db = def_blk[u.index()].expect("term operand must be defined");
                assert!(dom.dominates(db, bid));
            });
        }
    }

    #[test]
    fn wave91_licm_hoists_rodata_loadidx_and_subfield_deref_load_and_respects_atomic_load() {
        // 1. Positive: `LoadIdx` from `Rodata` hoists even across a writing `Store(out, 0, ...)`,
        //    AND a 4-byte sub-field `Load(p, 4, I32)` inside the loop body hoists because preheader did
        //    8-byte `Load(p, 0, I64)` (`[0..8)` covers `[4..8)`!) while loop only writes disjoint `p+16` (`VecStore`).
        let mut f = SsaFn::new(0, "_w91_licm_rodata_subfield".into());
        let pre = f.new_block();
        let hdr = f.new_block();
        let body = f.new_block();
        let exit = f.new_block();
        let p = f.new_val(Ty::Ptr);
        let idx = f.new_val(Ty::I64);
        let n = f.new_val(Ty::I64);
        let ro = f.new_val(Ty::Ptr);
        let pre_w = f.new_val(Ty::I64);
        let v0 = f.new_val(Ty::V128);
        let c0 = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let ro_elem = f.new_val(Ty::I64);
        let sub_i32 = f.new_val(Ty::I32);
        let sub_i64 = f.new_val(Ty::I64);
        let tmp = f.new_val(Ty::I64);
        let acc1 = f.new_val(Ty::I64);
        let iv1 = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p),
            (AbiReg::Gpr(1), Ty::I64, idx),
            (AbiReg::Gpr(2), Ty::I64, n),
        ];
        f.blocks[pre.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::GlobalAddr { dst: ro, kind: crate::ir::GlobalKind::Rodata(0) },
            Inst::Load { dst: pre_w, ty: Ty::I64, ptr: p, off: 0 }, // proves [p+0..p+8) dereferenceable!
            Inst::Const128 { dst: v0, lo: 0, hi: 0 },
        ];
        f.blocks[pre.index()].term = Terminator::Jump(hdr);
        f.blocks[hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(pre, c0), (body, iv1)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(pre, pre_w), (body, acc1)] },
        ];
        f.blocks[hdr.index()].insts = vec![Inst::LoadIdx { dst: ro_elem, ty: Ty::I64, base: ro, idx, scale: 3 }];
        f.blocks[hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: body, else_bb: exit };
        f.blocks[body.index()].insts = vec![
            Inst::VecStore { ptr: p, off: 16, val: v0 }, // disjoint [p+16..p+32)
            Inst::Load { dst: sub_i32, ty: Ty::I32, ptr: p, off: 4 }, // sub-field inside [p+0..p+8)!
            Inst::ZExt { dst: sub_i64, dst_ty: Ty::I64, src_ty: Ty::I32, src: sub_i32 },
            Inst::IntBin { dst: tmp, ty: Ty::I64, op: IntBinOp::Add, lhs: ro_elem, rhs: sub_i64 },
            Inst::IntBin { dst: acc1, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: tmp },
            Inst::IntBinImm { dst: iv1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[body.index()].term = Terminator::Jump(hdr);
        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let cfg = OptConfig::for_mode(2);
        run(&mut f, &cfg);
        f.verify().expect("valid SSA");
        assert!(
            !f.blocks[hdr.index()].insts.iter().any(|i| matches!(*i, Inst::LoadIdx { dst, .. } if dst == ro_elem)),
            "Rodata LoadIdx must hoist out of loop with VecStore!"
        );
        assert!(
            !f.blocks[body.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == sub_i32)),
            "sub-field Load(p, 4, I32) covered by preheader Load(p, 0, I64) must hoist across disjoint VecStore(p, 16)!"
        );
    }

    #[test]
    fn wave99_licm_hoists_word_freeze_fields_and_keeps_refcell_in_loop() {
        // `!Freeze` `&Ctx` (`param_word_freeze = 0b01`: word 0 `sess` frozen, word 1 `lock: RefCell<u64>` mutable!)
        // in a loop with an opaque writing `Call`: word 0 MUST hoist out, word 1 MUST stay in the loop!
        let mut f = SsaFn::new(0, "_w99_licm_wf".into());
        let entry = f.new_block();
        let hdr = f.new_block();
        let body = f.new_block();
        let exit = f.new_block();
        let ctx = f.new_val(Ty::Ptr);
        let n = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let sess = f.new_val(Ty::I64);
        let lock_v = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        let acc1 = f.new_val(Ty::I64);
        let iv1 = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ctx), (AbiReg::Gpr(1), Ty::I64, n)];
        f.param_word_freeze.push((ctx, 0b01));
        f.blocks[entry.index()].insts = vec![
            Inst::Param { dst: ctx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[entry.index()].term = Terminator::Jump(hdr);
        f.blocks[hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(entry, c0), (body, iv1)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(entry, c0), (body, acc1)] },
        ];
        f.blocks[hdr.index()].insts = vec![
            Inst::Load { dst: sess, ty: Ty::I64, ptr: ctx, off: 0 },
            Inst::Load { dst: lock_v, ty: Ty::I64, ptr: ctx, off: 8 },
        ];
        f.blocks[hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: body, else_bb: exit };
        f.blocks[body.index()].insts = vec![
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Ext(0),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, ctx)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: sess, rhs: lock_v },
            Inst::IntBin { dst: acc1, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: s1 },
            Inst::IntBinImm { dst: iv1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[body.index()].term = Terminator::Jump(hdr);
        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f.verify().unwrap();

        let mut loops = find_loops(&mut f);
        assert!(run_licm(&mut f, &mut loops, None));
        f.verify().unwrap();
        assert!(
            !f.blocks[hdr.index()].insts.iter().any(|i| matches!(*i, Inst::Load { off: 0, .. })),
            "frozen word 0 (sess) must hoist out of loop header: {:?}",
            f.blocks[hdr.index()].insts
        );
        assert!(
            f.blocks[hdr.index()].insts.iter().any(|i| matches!(*i, Inst::Load { off: 8, .. })),
            "RefCell word 1 (lock) MUST remain in loop header: {:?}",
            f.blocks[hdr.index()].insts
        );
    }

    #[test]
    fn wave106_loop_unswitching_hoists_invariant_branch_out_of_loop() {
        // Loop: `for i in 0..n { if flag != 0 { acc += 3 } else { acc += 7 } }`
        // Loop unswitching must hoist `flag != 0` out of the loop into a preheader guard selecting
        // between two branch-free specialized loops!
        let mut f = SsaFn::new(0, "_w106_unswitch".into());
        let entry = f.new_block();
        let hdr = f.new_block();
        let body = f.new_block();
        let b_t = f.new_block();
        let b_f = f.new_block();
        let latch = f.new_block();
        let exit = f.new_block();
        let n = f.new_val(Ty::I64);
        let flag = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let a_t = f.new_val(Ty::I64);
        let a_f = f.new_val(Ty::I64);
        let acc_m = f.new_val(Ty::I64);
        let iv1 = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, n), (AbiReg::Gpr(1), Ty::I64, flag)];
        f.blocks[entry.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: flag, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[entry.index()].term = Terminator::Jump(hdr);
        f.blocks[hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(entry, c0), (latch, iv1)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(entry, c0), (latch, acc_m)] },
        ];
        f.blocks[hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: body, else_bb: exit };
        f.blocks[body.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: flag, imm: 0, then_bb: b_t, else_bb: b_f };
        f.blocks[b_t.index()].insts = vec![Inst::IntBinImm { dst: a_t, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, imm: 3 }];
        f.blocks[b_t.index()].term = Terminator::Jump(latch);
        f.blocks[b_f.index()].insts = vec![Inst::IntBinImm { dst: a_f, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, imm: 7 }];
        f.blocks[b_f.index()].term = Terminator::Jump(latch);
        f.blocks[latch.index()].phis = vec![Phi { dst: acc_m, ty: Ty::I64, args: vec![(b_t, a_t), (b_f, a_f)] }];
        f.blocks[latch.index()].insts = vec![Inst::IntBinImm { dst: iv1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
        f.blocks[latch.index()].term = Terminator::Jump(hdr);
        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f.verify().unwrap();

        let loops = find_loops(&mut f);
        assert_eq!(unswitch_loops(&mut f, &loops), 1, "invariant flag branch must unswitch!");
        f.verify().unwrap();
        let after_loops = find_loops(&mut f);
        assert_eq!(after_loops.len(), 2, "must produce 2 specialized loops: {}", crate::dump::text(&f));
        for lp in &after_loops {
            for &bi in &lp.body {
                assert!(
                    !matches!(f.blocks[bi as usize].term, Terminator::BrICmpImm { lhs, .. } if lhs == flag),
                    "invariant flag branch must NOT remain inside either specialized loop: {}",
                    crate::dump::text(&f)
                );
            }
        }
    }

    #[test]
    fn wave106_loop_peeling_eliminates_first_iter_branch() {
        // Classic `first = true; for i in 0..n { if first { first = false; acc += 100 } else { acc += 1 } }`:
        // Peeling iteration 0 must collapse `first` to constant `0` inside the remaining loop!
        let mut f = SsaFn::new(0, "_w106_peel_first".into());
        let entry = f.new_block();
        let hdr = f.new_block();
        let body = f.new_block();
        let b_first = f.new_block();
        let b_rest = f.new_block();
        let latch = f.new_block();
        let exit = f.new_block();
        let n = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let c1_b = f.new_val(Ty::I8);
        let c0_b = f.new_val(Ty::I8);
        let iv = f.new_val(Ty::I64);
        let first = f.new_val(Ty::I8);
        let acc = f.new_val(Ty::I64);
        let a_f = f.new_val(Ty::I64);
        let a_r = f.new_val(Ty::I64);
        let acc_m = f.new_val(Ty::I64);
        let iv1 = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, n)];
        f.blocks[entry.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: c1_b, ty: Ty::I8, val: 1 },
            Inst::Const { dst: c0_b, ty: Ty::I8, val: 0 },
        ];
        f.blocks[entry.index()].term = Terminator::Jump(hdr);
        f.blocks[hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(entry, c0), (latch, iv1)] },
            Phi { dst: first, ty: Ty::I8, args: vec![(entry, c1_b), (latch, c0_b)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(entry, c0), (latch, acc_m)] },
        ];
        f.blocks[hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: body, else_bb: exit };
        f.blocks[body.index()].term = Terminator::BrIf { cond: first, then_bb: b_first, else_bb: b_rest };
        f.blocks[b_first.index()].insts =
            vec![Inst::IntBinImm { dst: a_f, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, imm: 100 }];
        f.blocks[b_first.index()].term = Terminator::Jump(latch);
        f.blocks[b_rest.index()].insts =
            vec![Inst::IntBinImm { dst: a_r, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, imm: 1 }];
        f.blocks[b_rest.index()].term = Terminator::Jump(latch);
        f.blocks[latch.index()].phis = vec![Phi { dst: acc_m, ty: Ty::I64, args: vec![(b_first, a_f), (b_rest, a_r)] }];
        f.blocks[latch.index()].insts = vec![Inst::IntBinImm { dst: iv1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
        f.blocks[latch.index()].term = Terminator::Jump(hdr);
        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f.verify().unwrap();

        let loops = find_loops(&mut f);
        assert_eq!(peel_loops(&mut f, &loops), 1, "first-iter flag loop must peel!");
        crate::sccp::run(&mut f);
        f.verify().unwrap();
        let after_loops = find_loops(&mut f);
        assert_eq!(after_loops.len(), 1, "expected 1 remaining hot loop: {}", crate::dump::text(&f));
        assert!(
            after_loops[0].body.len() <= 2,
            "if-first branch must be folded completely out of the remaining hot loop: {}",
            crate::dump::text(&f)
        );
    }

    #[test]
    fn wave110_promote_loop_scalars_unlocks_neon_vectorization_conditional_accum_and_alias_safety_live_jit() {
        use crate::ir::ICmpOp;

        // Helper: builds `fn sum_into(acc: &mut u64, xs: *const u64, n: usize)` with `*acc += xs[i]` in loop.
        let build_accum = |name: &str, noalias_acc: bool, conditional: bool| -> SsaFn {
            let mut f = SsaFn::new(0, name.into());
            let entry = f.new_block();
            let ph = f.new_block();
            let hdr = f.new_block();
            let b_then = if conditional { Some(f.new_block()) } else { None };
            let b_latch = if conditional { Some(f.new_block()) } else { None };
            let exit = f.new_block();
            let acc = f.new_val(Ty::Ptr);
            let xs = f.new_val(Ty::Ptr);
            let n = f.new_val(Ty::I64);
            let z0 = f.new_val(Ty::I64);
            let iv = f.new_val(Ty::I64);
            let iv1 = f.new_val(Ty::I64);
            let x = f.new_val(Ty::I64);
            let cur = f.new_val(Ty::I64);
            let sum = f.new_val(Ty::I64);
            f.params = vec![
                (AbiReg::Gpr(0), Ty::Ptr, acc),
                (AbiReg::Gpr(1), Ty::Ptr, xs),
                (AbiReg::Gpr(2), Ty::I64, n),
            ];
            if noalias_acc {
                f.param_noalias.insert(acc);
            }
            f.blocks[entry.index()].insts = vec![
                Inst::Param { dst: acc, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: xs, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
            ];
            f.blocks[entry.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64, op: ICmpOp::Eq, lhs: n, imm: 0, then_bb: exit, else_bb: ph,
            };
            f.blocks[ph.index()].term = Terminator::Jump(hdr);
            if !conditional {
                f.blocks[hdr.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(ph, z0), (hdr, iv1)] }];
                f.blocks[hdr.index()].insts = vec![
                    Inst::Load { dst: cur, ty: Ty::I64, ptr: acc, off: 0 },
                    Inst::LoadIdx { dst: x, ty: Ty::I64, base: xs, idx: iv, scale: 3 },
                    Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, rhs: x },
                    Inst::Store { ty: Ty::I64, ptr: acc, off: 0, val: sum },
                    Inst::IntBinImm { dst: iv1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
                ];
                f.blocks[hdr.index()].term = Terminator::BrICmp {
                    ty: Ty::I64, op: ICmpOp::ULt, lhs: iv1, rhs: n, then_bb: hdr, else_bb: exit,
                };
            } else {
                let bt = b_then.unwrap();
                let bl = b_latch.unwrap();
                f.blocks[hdr.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(ph, z0), (bl, iv1)] }];
                f.blocks[hdr.index()].insts = vec![
                    Inst::Load { dst: cur, ty: Ty::I64, ptr: acc, off: 0 },
                    Inst::LoadIdx { dst: x, ty: Ty::I64, base: xs, idx: iv, scale: 3 },
                ];
                f.blocks[hdr.index()].term = Terminator::BrICmpImm {
                    ty: Ty::I64, op: ICmpOp::UGt, lhs: x, imm: 10, then_bb: bt, else_bb: bl,
                };
                f.blocks[bt.index()].insts = vec![
                    Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, rhs: x },
                    Inst::Store { ty: Ty::I64, ptr: acc, off: 0, val: sum },
                ];
                f.blocks[bt.index()].term = Terminator::Jump(bl);
                f.blocks[bl.index()].insts = vec![
                    Inst::IntBinImm { dst: iv1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
                ];
                f.blocks[bl.index()].term = Terminator::BrICmp {
                    ty: Ty::I64, op: ICmpOp::ULt, lhs: iv1, rhs: n, then_bb: hdr, else_bb: exit,
                };
            }
            f.blocks[exit.index()].term = Terminator::Ret(vec![]);
            f.verify().unwrap();
            f
        };

        // 1. Direct `&mut u64` accumulator: promotes out of loop AND unlocks NEON auto-vectorization!
        let mut f_vec = build_accum("_w110_accum_vec", true, false);
        let cfg = OptConfig::for_mode(3);
        let st = run_with_attrs_and_ro(&mut f_vec, &cfg, None, None);
        f_vec.verify().unwrap();
        assert!(
            st.vectorized_loops >= 1,
            "promoting `*acc += xs[i]` must unlock NEON auto-vectorization!:\n{}",
            crate::dump::text(&f_vec)
        );
        let lps = find_loops(&mut f_vec);
        for lp in &lps {
            let has_store = lp.body.iter().any(|&bi| {
                f_vec.blocks[bi as usize].insts.iter().any(|i| matches!(i, Inst::Store { .. }))
            });
            assert!(!has_store, "promoted loop must have ZERO in-loop Stores!:\n{}", crate::dump::text(&f_vec));
        }

        // 2. Conditional `&mut u64` accumulator (`if x > 10 { *acc += x; }`): promotes to pure register Phi!
        let mut f_cond = build_accum("_w110_accum_cond", true, true);
        assert_eq!(promote_loop_scalars(&mut f_cond, None, None), 1, "conditional `&mut u64` accum must promote!");
        f_cond.verify().unwrap();
        let clps = find_loops(&mut f_cond);
        assert_eq!(clps.len(), 1);
        for &bi in &clps[0].body {
            assert!(
                !f_cond.blocks[bi as usize].insts.iter().any(|i| matches!(i, Inst::Store { .. } | Inst::Load { .. })),
                "conditional accum loop must have ZERO scalar Load/Store on `acc` inside loop!:\n{}",
                crate::dump::text(&f_cond)
            );
        }

        // 3. Negative soundness check: WITHOUT `param_noalias`, `*mut u64` could alias `xs` -> MUST NOT promote!
        let mut f_alias = build_accum("_w110_accum_alias", false, false);
        assert_eq!(promote_loop_scalars(&mut f_alias, None, None), 0, "possibly-aliasing raw `*mut u64` MUST NOT promote!");

        // 4. Live Apple Silicon `MAP_JIT` execution of BOTH promoted+vectorized `f_vec` AND promoted `f_cond`!
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 2, blocks: 8 }).unwrap();
            m.n_funcs = 2;
            m.names = vec!["_w110_accum_vec".into(), "_w110_accum_cond".into()];
            let nf0 = crate::emit_a64::compile_fn(&f_vec).expect("compile f_vec");
            let nf1 = crate::emit_a64::compile_fn(&f_cond).expect("compile f_cond");
            m.native_fns = vec![Some(nf0), Some(nf1)];
            let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let fn_vec: extern "C" fn(*mut u64, *const u64, usize) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w110_accum_vec")).unwrap() as usize) };
            let fn_cond: extern "C" fn(*mut u64, *const u64, usize) =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w110_accum_cond")).unwrap() as usize) };

            let data: Vec<u64> = (0u64..100).map(|i| (i * 7) % 23).collect();
            for &len in &[0usize, 1, 2, 3, 7, 16, 17, 100] {
                let mut a_vec = 42u64;
                fn_vec(&mut a_vec, data.as_ptr(), len);
                let exp_vec: u64 = 42 + data[..len].iter().sum::<u64>();
                assert_eq!(a_vec, exp_vec, "f_vec mismatch at len={len}");

                let mut a_cond = 100u64;
                fn_cond(&mut a_cond, data.as_ptr(), len);
                let exp_cond: u64 = 100 + data[..len].iter().filter(|&&x| x > 10).sum::<u64>();
                assert_eq!(a_cond, exp_cond, "f_cond mismatch at len={len}");
            }
        }
    }

    /// Wave 119 (#C): Pointer IV strength reduction (`i * stride -> ptr += stride`, incl. loops with `AtomicLoad`
    /// skipped by `lsr::addresses` + unlocking `lsr::countdown`) AND dominating `i < len` loop bounds-check
    /// elimination (`min(len_a, len_b)` + bottom-tested `i + 1 != n`), verified live on Apple Silicon `MAP_JIT`!
    #[test]
    fn wave119_ptr_ivsr_strided_struct_and_dom_loop_bce_live_jit() {
        use crate::ir::AtomicOrd;

        // Part 1: Strided 32-byte `AtomicLoad` scan loop (`base + (iv << 5)` + bottom-tested `iv + 1 != n` with
        // redundant `iv < len_a` & `iv < len_b` bounds checks where `n = min(len_a, len_b)`).
        let mut f = SsaFn::new(0, "_w119_ptr_ivsr_bce".into());
        let b_entry = f.new_block();
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_ok1 = f.new_block();
        let b_ok2 = f.new_block();
        let b_exit = f.new_block();
        let b_trap = f.new_block();

        let base = f.new_val(Ty::Ptr);
        let len_a = f.new_val(Ty::I64);
        let len_b = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, base),
            (AbiReg::Gpr(1), Ty::I64, len_a),
            (AbiReg::Gpr(2), Ty::I64, len_b),
        ];
        let cmp_min = f.new_val(Ty::I8);
        let n_min = f.new_val(Ty::I64);
        let zero = f.new_val(Ty::I64);
        f.blocks[b_entry.index()].insts = vec![
            Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len_a, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: len_b, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::ICmp { dst: cmp_min, ty: Ty::I64, op: ICmpOp::ULt, lhs: len_a, rhs: len_b },
            Inst::Select { dst: n_min, ty: Ty::I64, cond: cmp_min, tval: len_a, fval: len_b },
            Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b_entry.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: n_min, imm: 0, then_bb: b_exit, else_bb: b_pre };
        f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);

        let iv = f.new_val(Ty::I64);
        let iv_next = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let acc_next = f.new_val(Ty::I64);
        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, zero), (b_ok2, iv_next)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b_pre, zero), (b_ok2, acc_next)] },
        ];
        // Redundant bounds check 1: `iv < len_a`
        f.blocks[b_hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len_a, then_bb: b_ok1, else_bb: b_trap };
        // Redundant bounds check 2: `iv < len_b`
        f.blocks[b_ok1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len_b, then_bb: b_ok2, else_bb: b_trap };

        let off = f.new_val(Ty::I64);
        let elem = f.new_val(Ty::Ptr);
        let loaded = f.new_val(Ty::I64);
        f.blocks[b_ok2.index()].insts = vec![
            Inst::IntBinImm { dst: off, ty: Ty::I64, op: IntBinOp::Shl, lhs: iv, imm: 5 },
            Inst::IntBin { dst: elem, ty: Ty::Ptr, op: IntBinOp::Add, lhs: base, rhs: off },
            Inst::AtomicLoad { dst: loaded, ty: Ty::I64, ptr: elem, ord: AtomicOrd::Relaxed },
            Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: loaded },
            Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[b_ok2.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Ne, lhs: iv_next, rhs: n_min, then_bb: b_hdr, else_bb: b_exit };

        let res_phi = f.new_val(Ty::I64);
        f.blocks[b_exit.index()].phis = vec![Phi {
            dst: res_phi,
            ty: Ty::I64,
            args: vec![(b_entry, zero), (b_ok2, acc_next)],
        }];
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res_phi)]);
        f.blocks[b_trap.index()].term = Terminator::Trap;

        f.verify().unwrap();
        // Verify our direct `elim_dom_loop_bounds_checks` pass removes BOTH bounds checks on its own!
        let loops0 = find_loops(&mut f);
        let dom_bce_removed = elim_dom_loop_bounds_checks(&mut f, &loops0);
        assert_eq!(
            dom_bce_removed, 2,
            "elim_dom_loop_bounds_checks must remove both iv < len_a and iv < len_b checks:\n{}",
            crate::dump::text(&f)
        );
        crate::sccp::simplify_cfg(&mut f);
        f.verify().unwrap();
        assert!(
            !f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "both bounds-check Trap blocks must be gone:\n{}",
            crate::dump::text(&f)
        );

        // Now run `finish()` (includes `lsr::addresses` -> `run_ptr_ivsr` -> `lsr::countdown`)!
        let cfg = crate::OptConfig::for_mode(3);
        assert!(finish(&mut f, &cfg));
        f.verify().unwrap();

        let has_loop_shl = f
            .blocks
            .iter()
            .filter(|b| b.loop_depth > 0)
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::Shl, .. }));
        assert!(
            !has_loop_shl,
            "run_ptr_ivsr must replace `base + (iv << 5)` with `ptr_phi += 32` inside the AtomicLoad loop:\n{}",
            crate::dump::text(&f)
        );
        let has_ptr_step_32 = f
            .blocks
            .iter()
            .filter(|b| b.loop_depth > 0)
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i, Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, imm: 32, .. }));
        assert!(
            has_ptr_step_32,
            "loop must step pointer directly by `imm: 32`:\n{}",
            crate::dump::text(&f)
        );

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 1, blocks: 8 }).unwrap();
            m.n_funcs = 1;
            m.names = vec!["_w119_ptr_ivsr_bce".into()];
            m.native_fns = vec![Some(crate::emit_a64::compile_fn(&f).expect("compile _w119_ptr_ivsr_bce"))];
            let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let f_jit: extern "C" fn(*const [u64; 4], u64, u64) -> u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w119_ptr_ivsr_bce")).unwrap() as usize) };
            let arr: [[u64; 4]; 5] = [
                [10, 1, 2, 3],
                [20, 4, 5, 6],
                [30, 7, 8, 9],
                [40, 10, 11, 12],
                [50, 13, 14, 15],
            ];
            assert_eq!(f_jit(arr.as_ptr(), 0, 5), 0);
            assert_eq!(f_jit(arr.as_ptr(), 5, 0), 0);
            assert_eq!(f_jit(arr.as_ptr(), 3, 5), 60);
            assert_eq!(f_jit(arr.as_ptr(), 5, 4), 100);
            assert_eq!(f_jit(arr.as_ptr(), 5, 5), 150);
        }

        // Part 2 (Regression guard for `#2908`): `PtrIdx { base, idx, scale: 4 }` (`base + (idx << 4)` = 16B stride!)
        // MUST step by `1u64 << 4 == 16` bytes (NOT `4` bytes!) and execute bit-exact on Apple Silicon `MAP_JIT`!
        let mut f2 = SsaFn::new(1, "_w119_ptridx_scale4".into());
        let p_e = f2.new_block();
        let p_h = f2.new_block();
        let p_x = f2.new_block();
        let b2 = f2.new_val(Ty::Ptr);
        let n2 = f2.new_val(Ty::I64);
        let z2 = f2.new_val(Ty::I64);
        f2.params = vec![(AbiReg::Gpr(0), Ty::Ptr, b2), (AbiReg::Gpr(1), Ty::I64, n2)];
        f2.blocks[p_e.index()].insts = vec![
            Inst::Param { dst: b2, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n2, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z2, ty: Ty::I64, val: 0 },
        ];
        f2.blocks[p_e.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: n2, imm: 0, then_bb: p_x, else_bb: p_h };
        let i2 = f2.new_val(Ty::I64);
        let i2_n = f2.new_val(Ty::I64);
        let a2 = f2.new_val(Ty::I64);
        let a2_n = f2.new_val(Ty::I64);
        let ep2 = f2.new_val(Ty::Ptr);
        let v2 = f2.new_val(Ty::I64);
        f2.blocks[p_h.index()].phis = vec![
            Phi { dst: i2, ty: Ty::I64, args: vec![(p_e, z2), (p_h, i2_n)] },
            Phi { dst: a2, ty: Ty::I64, args: vec![(p_e, z2), (p_h, a2_n)] },
        ];
        f2.blocks[p_h.index()].insts = vec![
            Inst::PtrIdx { dst: ep2, base: b2, idx: i2, scale: 4 },
            Inst::AtomicLoad { dst: v2, ty: Ty::I64, ptr: ep2, ord: AtomicOrd::Relaxed },
            Inst::IntBin { dst: a2_n, ty: Ty::I64, op: IntBinOp::Add, lhs: a2, rhs: v2 },
            Inst::IntBinImm { dst: i2_n, ty: Ty::I64, op: IntBinOp::Add, lhs: i2, imm: 1 },
        ];
        f2.blocks[p_h.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: i2_n, rhs: n2, then_bb: p_h, else_bb: p_x };
        let r2 = f2.new_val(Ty::I64);
        f2.blocks[p_x.index()].phis = vec![Phi { dst: r2, ty: Ty::I64, args: vec![(p_e, z2), (p_h, a2_n)] }];
        f2.blocks[p_x.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2)]);

        let mut lps2 = find_loops(&mut f2);
        let empty_skip: FxSet<u32> = FxSet::default();
        assert!(run_ptr_ivsr(&mut f2, &mut lps2, &empty_skip));
        f2.verify().unwrap();
        assert!(
            f2.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(
                i,
                Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, imm: 16, .. }
            )),
            "PtrIdx scale=4 MUST step pointer by 16 bytes (1<<4), NOT 4 bytes:\n{}",
            crate::dump::text(&f2)
        );
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 1, blocks: 8 }).unwrap();
            m.n_funcs = 1;
            m.names = vec!["_w119_ptridx_scale4".into()];
            m.native_fns = vec![Some(crate::emit_a64::compile_fn(&f2).expect("compile _w119_ptridx_scale4"))];
            let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let f_jit: extern "C" fn(*const [u64; 2], u64) -> u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w119_ptridx_scale4")).unwrap() as usize) };
            let arr2: [[u64; 2]; 4] = [[100, 999], [200, 999], [300, 999], [400, 999]];
            assert_eq!(f_jit(arr2.as_ptr(), 4), 1000, "PtrIdx scale=4 must read [0], [16], [32], [48]!");
        }
    }

    /// Wave 127 (`#3159` / `#3160`): Masked-index BCE multiversion guard hoists `mask < ctrl.len()` COMPLETELY
    /// outside a nested `swisstable_probe`-shaped loop (where `mask = keys.len() - 1` and `ctrl.len()` is an
    /// independent slice param), removing `ctrl[pos]`'s inner-loop bounds check on BOTH ARM64 & x86_64 while
    /// preserving exact slow-path semantics when `mask >= ctrl.len()`!
    #[test]
    fn wave127_swisstable_masked_bce_multiversion_hoists_ctrl_check_out_of_nested_loop_live_jit() {
        let mut f = SsaFn::new(0, "_w127_swisstable_ctrl_bce".into());
        let b_ent = f.new_block();
        let b_out_hdr = f.new_block();
        let b_in_hdr = f.new_block();
        let b_in_ok = f.new_block();
        let b_in_hit = f.new_block();
        let b_in_step = f.new_block();
        let b_out_latch = f.new_block();
        let b_oob = f.new_block();
        let b_exit = f.new_block();

        let p_ctrl = f.new_val(Ty::Ptr);
        let ctrl_len = f.new_val(Ty::I64);
        let p_keys = f.new_val(Ty::Ptr);
        let keys_len = f.new_val(Ty::I64);
        let p_q = f.new_val(Ty::Ptr);
        let n_q = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p_ctrl),
            (AbiReg::Gpr(1), Ty::I64, ctrl_len),
            (AbiReg::Gpr(2), Ty::Ptr, p_keys),
            (AbiReg::Gpr(3), Ty::I64, keys_len),
            (AbiReg::Gpr(4), Ty::Ptr, p_q),
            (AbiReg::Gpr(5), Ty::I64, n_q),
        ];

        let zero = f.new_val(Ty::I64);
        let mask = f.new_val(Ty::I64);
        f.blocks[b_ent.index()].insts = vec![
            Inst::Param { dst: p_ctrl, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: ctrl_len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_keys, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: keys_len, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Param { dst: p_q, ty: Ty::Ptr, reg: AbiReg::Gpr(4) },
            Inst::Param { dst: n_q, ty: Ty::I64, reg: AbiReg::Gpr(5) },
            Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
            Inst::IntBinImm { dst: mask, ty: Ty::I64, op: IntBinOp::Sub, lhs: keys_len, imm: 1 },
        ];
        f.blocks[b_ent.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: n_q, imm: 0, then_bb: b_out_hdr, else_bb: b_exit };

        // Outer query loop: `qi in 0..n_q`, accumulates found hits.
        let qi = f.new_val(Ty::I64);
        let hits = f.new_val(Ty::I64);
        let qk = f.new_val(Ty::I64);
        let pos0 = f.new_val(Ty::I64);
        let hits_next = f.new_val(Ty::I64);
        let qi_next = f.new_val(Ty::I64);
        f.blocks[b_out_hdr.index()].phis = vec![
            Phi { dst: qi, ty: Ty::I64, args: vec![(b_ent, zero), (b_out_latch, qi_next)] },
            Phi { dst: hits, ty: Ty::I64, args: vec![(b_ent, zero), (b_out_latch, hits_next)] },
        ];
        f.blocks[b_out_hdr.index()].insts = vec![
            Inst::LoadIdx { dst: qk, ty: Ty::I64, base: p_q, idx: qi, scale: 3 },
            Inst::IntBin { dst: pos0, ty: Ty::I64, op: IntBinOp::And, lhs: qk, rhs: mask },
        ];
        f.blocks[b_out_hdr.index()].term = Terminator::Jump(b_in_hdr);

        // Inner probe loop: `pos = Phi(pos0, (pos + 1) & mask)`, checks `pos <u ctrl_len` (`ctrl[pos]`)!
        let pos = f.new_val(Ty::I64);
        let pos_next = f.new_val(Ty::I64);
        f.blocks[b_in_hdr.index()].phis = vec![
            Phi { dst: pos, ty: Ty::I64, args: vec![(b_out_hdr, pos0), (b_in_step, pos_next)] },
        ];
        f.blocks[b_in_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: pos,
            rhs: ctrl_len,
            then_bb: b_in_ok,
            else_bb: b_oob,
        };

        let c_byte = f.new_val(Ty::I8);
        f.blocks[b_in_ok.index()].insts = vec![
            Inst::LoadIdx { dst: c_byte, ty: Ty::I8, base: p_ctrl, idx: pos, scale: 0 },
        ];
        f.blocks[b_in_ok.index()].term = Terminator::BrICmpImm {
            ty: Ty::I8,
            op: ICmpOp::Eq,
            lhs: c_byte,
            imm: 0xFF,
            then_bb: b_out_latch,
            else_bb: b_in_hit,
        };

        let k_val = f.new_val(Ty::I64);
        let hits_inc = f.new_val(Ty::I64);
        f.blocks[b_in_hit.index()].insts = vec![
            Inst::LoadIdx { dst: k_val, ty: Ty::I64, base: p_keys, idx: pos, scale: 3 },
            Inst::IntBinImm { dst: hits_inc, ty: Ty::I64, op: IntBinOp::Add, lhs: hits, imm: 1 },
        ];
        f.blocks[b_in_hit.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: k_val,
            rhs: qk,
            then_bb: b_out_latch,
            else_bb: b_in_step,
        };

        let pos_inc = f.new_val(Ty::I64);
        f.blocks[b_in_step.index()].insts = vec![
            Inst::IntBinImm { dst: pos_inc, ty: Ty::I64, op: IntBinOp::Add, lhs: pos, imm: 1 },
            Inst::IntBin { dst: pos_next, ty: Ty::I64, op: IntBinOp::And, lhs: pos_inc, rhs: mask },
        ];
        f.blocks[b_in_step.index()].term = Terminator::Jump(b_in_hdr);

        f.blocks[b_out_latch.index()].phis = vec![
            Phi { dst: hits_next, ty: Ty::I64, args: vec![(b_in_ok, hits), (b_in_hit, hits_inc)] },
        ];
        f.blocks[b_out_latch.index()].insts = vec![
            Inst::IntBinImm { dst: qi_next, ty: Ty::I64, op: IntBinOp::Add, lhs: qi, imm: 1 },
        ];
        f.blocks[b_out_latch.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: qi_next,
            rhs: n_q,
            then_bb: b_out_hdr,
            else_bb: b_exit,
        };

        f.blocks[b_oob.index()].term = Terminator::Trap;

        let ret_v = f.new_val(Ty::I64);
        f.blocks[b_exit.index()].phis = vec![
            Phi { dst: ret_v, ty: Ty::I64, args: vec![(b_ent, zero), (b_out_latch, hits_next)] },
        ];
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_v)]);
        f.verify().unwrap();

        let loops = find_loops(&mut f);
        let folded = version_masked_loop_bce(&mut f, &loops);
        assert_eq!(folded, 1, "expected `ctrl[pos]` masked BCE guard hoisted once:\n{}", crate::dump::text(&f));
        f.verify().unwrap();

        // Fast hot loop (every non-cold block with `loop_depth > 0`) MUST have ZERO branches to `Trap`!
        let loops_after = find_loops(&mut f);
        let hot_trap_edges = f
            .blocks
            .iter()
            .filter(|b| !b.is_cold && b.loop_depth > 0)
            .filter(|b| {
                let mut hits_trap = false;
                b.term.for_each_succ(|s| {
                    if matches!(f.blocks[s.index()].term, Terminator::Trap) {
                        hits_trap = true;
                    }
                });
                hits_trap
            })
            .count();
        assert_eq!(
            hot_trap_edges, 0,
            "hot fast loop MUST have ZERO bounds-check Trap edges after masked BCE versioning:\n{}",
            crate::dump::text(&f)
        );
        // Must hoist ALL THE WAY outside the outer loop (`guard_bb` has `loop_depth == 0`)!
        let has_outer_guard = f.blocks.iter().any(|b| {
            b.loop_depth == 0
                && matches!(b.term, Terminator::BrICmp { op: ICmpOp::ULt, lhs, rhs, .. } if lhs == mask && rhs == ctrl_len)
        });
        assert!(
            has_outer_guard,
            "expected `mask <u ctrl_len` guard hoisted outside outer query loop (`loop_depth == 0`):\n{}",
            crate::dump::text(&f)
        );

        // Strictly idempotent: running again must NOT re-version the cold slow loop!
        assert_eq!(
            version_masked_loop_bce(&mut f, &loops_after),
            0,
            "version_masked_loop_bce must be strictly idempotent (skip cold slow loop)"
        );

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 1, blocks: 8 }).unwrap();
            m.n_funcs = 1;
            m.names = vec!["_w127_swisstable_ctrl_bce".into()];
            m.native_fns = vec![Some(crate::emit_a64::compile_fn(&f).expect("compile _w127_swisstable_ctrl_bce"))];
            let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let f_jit: extern "C" fn(*const u8, u64, *const u64, u64, *const u64, u64) -> u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w127_swisstable_ctrl_bce")).unwrap() as usize) };
            // Table of 8 slots: slots 1, 2, 5 occupied with keys 1, 9 (collides at 1 -> probes to 2), 5.
            let ctrl: [u8; 8] = [0xFF, 1, 1, 0xFF, 0xFF, 1, 0xFF, 0xFF];
            let keys: [u64; 8] = [0, 1, 9, 0, 0, 5, 0, 0];
            let queries: [u64; 5] = [1, 9, 5, 17, 4];
            // Fast path (`ctrl.len() == keys.len() == 8`, `mask == 7 < 8`): 3 hits (`1, 9, 5`), 2 misses (`17, 4`).
            assert_eq!(f_jit(ctrl.as_ptr(), 8, keys.as_ptr(), 8, queries.as_ptr(), 5), 3);
            // Slow path (`ctrl.len() == 4 < keys.len() == 8`, `mask == 7 >= 4`): safe queries `[1, 9]` stay `< 4` -> 2 hits!
            let safe_q: [u64; 2] = [1, 9];
            assert_eq!(f_jit(ctrl.as_ptr(), 4, keys.as_ptr(), 8, safe_q.as_ptr(), 2), 2);
            // Empty queries -> 0 hits even with `ctrl.len() == 0`.
            assert_eq!(f_jit(ctrl.as_ptr(), 0, keys.as_ptr(), 8, safe_q.as_ptr(), 0), 0);
        }
    }

    #[test]
    fn wave123_disjoint_subgraph_net_cost_unswitch_eliminates_hashbrown_fn_cmp_live_jit() {
        // Exact `hashbrown-0.17.2` `lookup_loop` disjoint-subgraph invariant branch (> 56 total insts,
        // > 12 total blocks, but ONLY ~12 shared insts duplicated because `probe_a` and `probe_b` are disjoint!):
        //   bb_hdr: load k; if flag == 0 -> bb_probe_a (35 insts) else bb_probe_b (35 insts) -> bb_latch
        // Net-duplicated-cost unswitching MUST hoist `flag == 0` out of the loop, leaving ZERO in-loop `flag`
        // branches, ZERO critical-edge trampolines, and bit-exact live ARM64 M5 `JitImage` results!
        let mut f = SsaFn::new(0, "_w123_disjoint_unswitch".into());
        let b0 = f.new_block();
        let b_hdr = f.new_block();
        let b_a0 = f.new_block();
        let b_a1 = f.new_block();
        let b_b0 = f.new_block();
        let b_b1 = f.new_block();
        let b_latch = f.new_block();
        let b_exit = f.new_block();

        let p_arr = f.new_val(Ty::Ptr);
        let p_n = f.new_val(Ty::I64);
        let p_flag = f.new_val(Ty::I64);
        let z0 = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let elem = f.new_val(Ty::I64);
        let acc_a = f.new_val(Ty::I64);
        let acc_b = f.new_val(Ty::I64);
        let acc_next = f.new_val(Ty::I64);
        let iv_next = f.new_val(Ty::I64);
        let ret_v = f.new_val(Ty::I64);

        f.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, p_arr),
            (AbiReg::Gpr(1), Ty::I64, p_n),
            (AbiReg::Gpr(2), Ty::I64, p_flag),
        ]);
        f.blocks[b0.index()].insts.extend([
            Inst::Param { dst: p_arr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_flag, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ]);
        f.blocks[b0.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: p_n, imm: 0, then_bb: b_exit, else_bb: b_hdr };

        f.blocks[b_hdr.index()].phis.extend([
            Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z0), (b_latch, iv_next)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z0), (b_latch, acc_next)] },
        ]);
        f.blocks[b_hdr.index()].insts.push(Inst::LoadIdx { dst: elem, ty: Ty::I64, base: p_arr, idx: iv, scale: 3 });
        f.blocks[b_hdr.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: p_flag, imm: 0, then_bb: b_a0, else_bb: b_b0 };

        // Disjoint heavy branch A (36 insts) and branch B (36 insts) -> total > 76 > MAX_UNSWITCH_INSTS(56),
        // yet net duplicated cost is only `b_hdr + b_latch` (~6 insts)!
        let mut va = elem;
        for s in 0..34u64 {
            let nxt = f.new_val(Ty::I64);
            let op = if s % 2 == 0 { IntBinOp::Add } else { IntBinOp::Xor };
            f.blocks[b_a0.index()].insts.push(Inst::IntBinImm { dst: nxt, ty: Ty::I64, op, lhs: va, imm: s + 3 });
            va = nxt;
        }
        f.blocks[b_a0.index()].term = Terminator::Jump(b_a1);
        f.blocks[b_a1.index()].insts.push(Inst::IntBin { dst: acc_a, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: va });
        f.blocks[b_a1.index()].term = Terminator::Jump(b_latch);

        let mut vb = elem;
        for s in 0..34u64 {
            let nxt = f.new_val(Ty::I64);
            let op = if s % 2 == 0 { IntBinOp::Xor } else { IntBinOp::Add };
            f.blocks[b_b0.index()].insts.push(Inst::IntBinImm { dst: nxt, ty: Ty::I64, op, lhs: vb, imm: s + 7 });
            vb = nxt;
        }
        f.blocks[b_b0.index()].term = Terminator::Jump(b_b1);
        f.blocks[b_b1.index()].insts.push(Inst::IntBin { dst: acc_b, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: vb });
        f.blocks[b_b1.index()].term = Terminator::Jump(b_latch);

        f.blocks[b_latch.index()].phis.push(Phi { dst: acc_next, ty: Ty::I64, args: vec![(b_a1, acc_a), (b_b1, acc_b)] });
        f.blocks[b_latch.index()].insts.push(Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 });
        f.blocks[b_latch.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv_next, rhs: p_n, then_bb: b_hdr, else_bb: b_exit };

        f.blocks[b_exit.index()].phis.push(Phi { dst: ret_v, ty: Ty::I64, args: vec![(b0, z0), (b_latch, acc_next)] });
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_v)]);
        f.verify().expect("valid SSA before disjoint unswitch");

        let cfg = OptConfig::for_mode(3);
        let st = run_with_attrs_and_ro(&mut f, &cfg, None, None);
        assert!(st.changed);
        f.verify().expect("valid SSA after disjoint unswitch");

        let in_loop_flag_br = f
            .blocks
            .iter()
            .filter(|b| b.loop_depth > 0)
            .filter(|b| matches!(b.term, Terminator::BrICmpImm { lhs, .. } if lhs == p_flag))
            .count();
        assert_eq!(
            in_loop_flag_br, 0,
            "disjoint-subgraph unswitching MUST hoist `p_flag == 0` completely out of the loop:\n{}",
            crate::dump::text(&f)
        );

        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::{Caps, ModuleBuf};
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 1, blocks: 8 }).unwrap();
            m.n_funcs = 1;
            m.names = vec!["_w123_disjoint_unswitch".into()];
            m.native_fns = vec![Some(crate::emit_a64::compile_fn(&f).expect("compile"))];
            let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let f_jit: extern "C" fn(*const u64, u64, u64) -> u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w123_disjoint_unswitch")).unwrap() as usize) };
            let arr: [u64; 5] = [10, 20, 30, 40, 50];
            let mut exp_a = 0u64;
            let mut exp_b = 0u64;
            for &x in &arr {
                let mut a = x;
                let mut b = x;
                for s in 0..34u64 {
                    a = if s % 2 == 0 { a.wrapping_add(s + 3) } else { a ^ (s + 3) };
                    b = if s % 2 == 0 { b ^ (s + 7) } else { b.wrapping_add(s + 7) };
                }
                exp_a = exp_a.wrapping_add(a);
                exp_b = exp_b.wrapping_add(b);
            }
            assert_eq!(f_jit(arr.as_ptr(), 5, 0), exp_a, "flag==0 branch must match bit-exact");
            assert_eq!(f_jit(arr.as_ptr(), 5, 1), exp_b, "flag!=0 branch must match bit-exact");
            assert_eq!(f_jit(arr.as_ptr(), 0, 0), 0, "n==0 must return 0");
        }
    }

    #[test]
    fn wave123_unswitch_random_functions_do_the_same() {
        let mut unswitched_count = 0usize;
        for seed in 0..5000u64 {
            let before = crate::exec::random(seed);
            let mut f = before.clone();
            let mut ctx = LoopCtx::compute(&mut f);
            let n = unswitch_loops_with_ctx(&mut f, &mut ctx);
            if n > 0 {
                unswitched_count += n;
                f.verify().unwrap_or_else(|e| {
                    panic!("seed {seed} verify failed after unswitch: {e}\nBEFORE:\n{}\nAFTER:\n{}", crate::dump::text(&before), crate::dump::text(&f))
                });
                crate::exec::same(&before, &f);
            }
        }
        assert!(unswitched_count > 50, "expected >= 50 unswitches across 5000 random fns, got {unswitched_count}");
    }

    /// Wave 125: LICM must NEVER hoist panic/cold-block ops (`GlobalAddr`/`Const`) out of `is_cold` blocks into
    /// hot loop preheaders, AND in large high-pressure loops (`>= 80` body insts) must NOT hoist single-use 1-cycle
    /// cheap GPR ops (`IntBinImm`/`ICmpImm`) from non-header conditional blocks while STILL hoisting `always_runs`
    /// header ops and invariant `Load` chains!
    #[test]
    fn wave125_licm_skips_cold_blocks_and_prunes_large_loop_single_use_cheap_ops() {
        let mut f = SsaFn::new(0, "_w125_licm_regpressure_cold".into());
        let p_ctx = f.new_val(Ty::Ptr);
        let p_n = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_ctx), (AbiReg::Gpr(1), Ty::I64, p_n)];
        f.param_readonly.insert(p_ctx);
        f.param_word_freeze.push((p_ctx, u64::MAX));

        let b0 = f.new_block();
        let b_hdr = f.new_block();
        let b_cond = f.new_block();
        let b_cold = f.new_block();
        let b_latch = f.new_block();
        let b_exit = f.new_block();
        f.blocks[b_cold.index()].is_cold = true;

        let z0 = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_ctx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b_hdr);

        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let iv_next = f.new_val(Ty::I64);
        let acc_next = f.new_val(Ty::I64);
        let hot_ptr = f.new_val(Ty::Ptr);
        let hot_val = f.new_val(Ty::I64);
        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z0), (b_latch, iv_next)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z0), (b_latch, acc_next)] },
        ];
        // Header (`always_runs`): invariant `AddImm` + `Load` MUST hoist even in a large loop!
        f.blocks[b_hdr.index()].insts = vec![
            Inst::IntBinImm { dst: hot_ptr, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p_ctx, imm: 72 },
            Inst::Load { dst: hot_val, ty: Ty::I64, ptr: hot_ptr, off: 0 },
        ];
        f.blocks[b_hdr.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: iv,
            imm: 999999,
            then_bb: b_cold,
            else_bb: b_cond,
        };

        // Cold block inside loop: `GlobalAddr` must NEVER hoist into the hot preheader!
        let cold_ga = f.new_val(Ty::Ptr);
        let cold_i = f.new_val(Ty::I64);
        f.blocks[b_cold.index()].insts = vec![
            Inst::GlobalAddr { dst: cold_ga, kind: crate::ir::GlobalKind::Rodata(42) },
            Inst::Bitcast { dst: cold_i, dst_ty: Ty::I64, src: cold_ga },
        ];
        f.blocks[b_cold.index()].term = Terminator::Jump(b_latch);

        // Conditional non-header block padded to `>= 80` total loop insts with a single-use cheap `IntBinImm(Add, p_ctx, 3272)`
        // feeding a variant `LoadIdx` (must NOT hoist!), PLUS an invariant `IntBinImm(Add, p_ctx, 128)` feeding an invariant
        // `Load` (MUST stay hoisted because its hoisted `Load` consumer depends on it!).
        let cond_ptr = f.new_val(Ty::Ptr);
        let cond_v = f.new_val(Ty::I64);
        let inv_lptr = f.new_val(Ty::Ptr);
        let inv_lv = f.new_val(Ty::I64);
        let mut cond_insts = vec![
            Inst::IntBinImm { dst: cond_ptr, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p_ctx, imm: 3272 },
            Inst::LoadIdx { dst: cond_v, ty: Ty::I64, base: cond_ptr, idx: iv, scale: 3 },
            Inst::IntBinImm { dst: inv_lptr, ty: Ty::Ptr, op: IntBinOp::Add, lhs: p_ctx, imm: 128 },
            Inst::Load { dst: inv_lv, ty: Ty::I64, ptr: inv_lptr, off: 0 },
        ];
        let mut cur = f.new_val(Ty::I64);
        cond_insts.push(Inst::IntBin { dst: cur, ty: Ty::I64, op: IntBinOp::Add, lhs: cond_v, rhs: inv_lv });
        for k in 0..80u64 {
            let nxt = f.new_val(Ty::I64);
            cond_insts.push(Inst::IntBinImm { dst: nxt, ty: Ty::I64, op: IntBinOp::Xor, lhs: cur, imm: k + 1 });
            cur = nxt;
        }
        f.blocks[b_cond.index()].insts = cond_insts;
        f.blocks[b_cond.index()].term = Terminator::Jump(b_latch);

        let step_v = f.new_val(Ty::I64);
        f.blocks[b_latch.index()].phis = vec![Phi { dst: step_v, ty: Ty::I64, args: vec![(b_cold, cold_i), (b_cond, cur)] }];
        let s1 = f.new_val(Ty::I64);
        f.blocks[b_latch.index()].insts = vec![
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: step_v, rhs: hot_val },
            Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: s1 },
            Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[b_latch.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv_next,
            rhs: p_n,
            then_bb: b_hdr,
            else_bb: b_exit,
        };
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc_next)]);
        f.verify().expect("valid SSA before");

        let mut ctx = LoopCtx::compute(&mut f);
        assert!(run_licm_with_ctx(&mut f, &mut ctx, None, None));
        f.verify().expect("valid SSA after");

        // Preheader (`b0`) must contain `hot_ptr`/`hot_val` and `inv_lptr`/`inv_lv`, but MUST NOT contain `cold_ga`
        // (from `is_cold` block) or `cond_ptr` (single-use cheap `AddImm` in conditional block of large loop)!
        let pre_defs: Vec<Val> = f.blocks[b0.index()].insts.iter().filter_map(|i| i.dst()).collect();
        assert!(pre_defs.contains(&hot_ptr), "always_runs header AddImm must hoist");
        assert!(pre_defs.contains(&hot_val), "always_runs header Load must hoist");
        assert!(pre_defs.contains(&inv_lptr), "AddImm feeding a hoisted Load must stay hoisted");
        assert!(pre_defs.contains(&inv_lv), "invariant readonly Load must hoist");
        assert!(!pre_defs.contains(&cold_ga), "cold-block GlobalAddr must NOT hoist into hot preheader");
        assert!(!pre_defs.contains(&cond_ptr), "single-use cheap AddImm in conditional block of >=80-insn loop must NOT hoist");
    }

    /// Wave 125 (`#3560 #9` `TyCtxt::mk_args` / `mk_type_list`): A read-only slice `FxHasher` loop
    /// (`h = (ror(h, 59) ^ *p) * K`) has a strictly serial 5-cycle `Mul`+`Xor`/`Ror` recurrence and MUST NOT
    /// be bloated with 4× `group()` partial unrolling!
    #[test]
    fn wave125_serial_slice_hash_loop_skips_4x_partial_unroll_for_mk_args() {
        let mut f = SsaFn::new(0, "_w125_fxhash_slice_mk_args".into());
        let p_ptr = f.new_val(Ty::Ptr);
        let p_n = f.new_val(Ty::I64);
        let p_seed = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, p_ptr),
            (AbiReg::Gpr(1), Ty::I64, p_n),
            (AbiReg::Gpr(2), Ty::I64, p_seed),
        ];

        let b0 = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_exit = f.new_block();

        let z0 = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_seed, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b_hdr);

        let iv = f.new_val(Ty::I64);
        let h = f.new_val(Ty::I64);
        let iv_next = f.new_val(Ty::I64);
        let h_next = f.new_val(Ty::I64);
        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z0), (b_body, iv_next)] },
            Phi { dst: h, ty: Ty::I64, args: vec![(b0, p_seed), (b_body, h_next)] },
        ];
        f.blocks[b_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv,
            rhs: p_n,
            then_bb: b_body,
            else_bb: b_exit,
        };

        let elem = f.new_val(Ty::I64);
        let rot = f.new_val(Ty::I64);
        let xr = f.new_val(Ty::I64);
        f.blocks[b_body.index()].insts = vec![
            Inst::LoadIdx { dst: elem, ty: Ty::I64, base: p_ptr, idx: iv, scale: 3 },
            Inst::IntBinImm { dst: rot, ty: Ty::I64, op: IntBinOp::Ror, lhs: h, imm: 59 },
            Inst::IntBin { dst: xr, ty: Ty::I64, op: IntBinOp::Xor, lhs: rot, rhs: elem },
            Inst::IntBinImm { dst: h_next, ty: Ty::I64, op: IntBinOp::Mul, lhs: xr, imm: 0x517c_c1b7_2722_0a95 },
            Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, h)]);
        f.verify().expect("valid SSA before");

        let cfg = OptConfig::for_mode(3);
        let _ = run(&mut f, &cfg);
        let _ = finish(&mut f, &cfg);
        f.verify().expect("valid SSA after");

        // Must stay 1x (single Mul in loop, NO 4x unroll prologue/epilogue bloat!).
        let muls_in_loop = f
            .blocks
            .iter()
            .filter(|b| b.loop_depth > 0)
            .flat_map(|b| b.insts.iter())
            .filter(|i| matches!(i, Inst::IntBin { op: IntBinOp::Mul, .. } | Inst::IntBinImm { op: IntBinOp::Mul, .. }))
            .count();
        assert_eq!(
            muls_in_loop, 1,
            "serial FxHasher slice loop must stay 1x (not 4x unrolled!), got {muls_in_loop} Muls:\n{}",
            crate::dump::text(&f)
        );
    }

    /// Wave 126: Path-sensitive escaped-slot tail-call promotion + TCE!
    /// 1) A cold `panic_fmt(&fmt_slot)` block (or disjoint sibling match arm) that captures a local stack slot must
    ///    NOT block `TailCall` promotion OR self-tail-recursion-to-loop elimination on the hot path!
    /// 2) When a capturing call/store of `&slot` DOES lie on a path reaching the tail call (or the call itself takes
    ///    `&slot`), `promote_tail_calls` MUST soundly reject promotion (`0` promoted)!
    #[test]
    fn wave126_path_sensitive_tail_call_and_tce_with_cold_panic_slot_and_capture_soundness() {
        use crate::ir::CallInfo;
        // Case A: Self-recursive function with a cold panic branch that takes `StackAddr(slot)` (hoisted to `bb0`!)
        // and passes it to an external `panic_fmt` call (`Trap`), while the hot branch self-tail-calls `fid = 0`!
        let mut f_ok = SsaFn::new(0, "_self_rec_with_cold_panic".into());
        let slot = f_ok.new_slot(32, 8, 0);
        f_ok.slots[slot.index()].escaped = true;
        let p_n = f_ok.new_val(Ty::I64);
        let p_acc = f_ok.new_val(Ty::I64);
        f_ok.params.push((AbiReg::Gpr(0), Ty::I64, p_n));
        f_ok.params.push((AbiReg::Gpr(1), Ty::I64, p_acc));

        let b0 = f_ok.new_block();
        let b_panic = f_ok.new_block();
        let b_check = f_ok.new_block();
        let b_done = f_ok.new_block();
        let b_rec = f_ok.new_block();

        let s_addr = f_ok.new_val(Ty::Ptr);
        f_ok.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_acc, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: s_addr, slot, off: 0 },
        ];
        f_ok.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::SLt,
            lhs: p_n,
            imm: 0,
            then_bb: b_panic,
            else_bb: b_check,
        };
        // Cold panic branch captures `s_addr` and traps (cannot reach `b_rec`!).
        f_ok.blocks[b_panic.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Ext(0),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, s_addr)],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        }))];
        f_ok.blocks[b_panic.index()].term = Terminator::Trap;

        f_ok.blocks[b_check.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: p_n,
            imm: 0,
            then_bb: b_done,
            else_bb: b_rec,
        };
        f_ok.blocks[b_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, p_acc)]);

        let n_m1 = f_ok.new_val(Ty::I64);
        let acc_p = f_ok.new_val(Ty::I64);
        let r_rec = f_ok.new_val(Ty::I64);
        f_ok.blocks[b_rec.index()].insts = vec![
            Inst::IntBinImm { dst: n_m1, ty: Ty::I64, op: IntBinOp::Sub, lhs: p_n, imm: 1 },
            Inst::IntBin { dst: acc_p, ty: Ty::I64, op: IntBinOp::Add, lhs: p_acc, rhs: p_n },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![(AbiReg::Gpr(0), Ty::I64, n_m1), (AbiReg::Gpr(1), Ty::I64, acc_p)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r_rec)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_ok.blocks[b_rec.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_rec)]);
        f_ok.verify().expect("valid SSA before");

        let n_tc = promote_tail_calls(&mut f_ok, None);
        assert_eq!(n_tc, 1, "cold panic slot must NOT block hot-path TailCall promotion!");
        f_ok.verify().expect("valid SSA after tail-call promotion");

        let n_tce = eliminate_tail_recursion(&mut f_ok);
        assert_eq!(n_tce, 1, "promoted self-TailCall with cold panic slot must convert to zero-frame loop!");
        f_ok.verify().expect("valid SSA after TCE");
        assert!(
            !f_ok.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if ci.target == CallTarget::Direct(0)))),
            "self-recursive call must be eliminated into a loop"
        );

        // Case B (Soundness negative test): `s_addr` IS passed to an unknown external call in `bb0` BEFORE jumping
        // to `b_tail` -> external call could stash `&slot` in a global, so `b_tail` MUST NOT become a `TailCall`!
        let mut f_bad = SsaFn::new(1, "_captured_before_tail".into());
        let s2 = f_bad.new_slot(16, 8, 0);
        f_bad.slots[s2.index()].escaped = true;
        let x0 = f_bad.new_val(Ty::I64);
        f_bad.params.push((AbiReg::Gpr(0), Ty::I64, x0));
        let bb0 = f_bad.new_block();
        let bb1 = f_bad.new_block();
        let sa2 = f_bad.new_val(Ty::Ptr);
        f_bad.blocks[bb0.index()].insts = vec![
            Inst::Param { dst: x0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::StackAddr { dst: sa2, slot: s2, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Ext(1),
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, sa2)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_bad.blocks[bb0.index()].term = Terminator::Jump(bb1);
        let r2 = f_bad.new_val(Ty::I64);
        f_bad.blocks[bb1.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(2),
            args: vec![(AbiReg::Gpr(0), Ty::I64, x0)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
            lpad: None,
            lpad_catch: false,
        }))];
        f_bad.blocks[bb1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r2)]);
        f_bad.verify().expect("valid SSA before");

        assert_eq!(
            promote_tail_calls(&mut f_bad, None),
            0,
            "capturing call reaching tail-call block MUST soundly reject TailCall promotion!"
        );
    }

    /// Wave 127: Verify `-Os` (`opt_mode = 5`) and `-Oz` (`opt_mode = 6`) are NOT treated as `-O2`/`-O3`+ for
    /// code-duplicating passes (`unswitch`, `peel`, `rotate`, `unroll::full`, `unroll::partial`), while still
    /// running size-neutral/shrinking `LICM` + `BCE` cleanly!
    #[test]
    fn wave127_size_modes_os_oz_skip_loop_duplication_and_peeling() {
        // Loop with a first-iter constant Phi (`first = phi(1, 0)`) and an invariant branch (`cond != 0`)
        // that `-O3` peels/unswitches, while `-Os=5` and `-Oz=6` must keep compact (zero loop cloning!).
        let make_fn = || {
            let mut f = SsaFn::new(0, "_os_oz_loop".into());
            let p_n = f.new_val(Ty::I64);
            let p_flag = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::I64, p_n));
            f.params.push((AbiReg::Gpr(1), Ty::I64, p_flag));
            let z0 = f.new_val(Ty::I64);
            let c1 = f.new_val(Ty::I64);

            let b0 = f.new_block();
            let b_hdr = f.new_block();
            let b_body = f.new_block();
            let b_t = f.new_block();
            let b_e = f.new_block();
            let b_latch = f.new_block();
            let b_exit = f.new_block();

            f.blocks[b0.index()].insts = vec![
                Inst::Param { dst: p_n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p_flag, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
                Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            ];
            f.blocks[b0.index()].term = Terminator::Jump(b_hdr);

            let iv = f.new_val(Ty::I64);
            let acc = f.new_val(Ty::I64);
            let first = f.new_val(Ty::I64);
            let iv_next = f.new_val(Ty::I64);
            let acc_m = f.new_val(Ty::I64);
            let acc_t = f.new_val(Ty::I64);
            let acc_e = f.new_val(Ty::I64);
            f.blocks[b_hdr.index()].phis = vec![
                Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z0), (b_latch, iv_next)] },
                Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z0), (b_latch, acc_m)] },
                Phi { dst: first, ty: Ty::I64, args: vec![(b0, c1), (b_latch, z0)] },
            ];
            f.blocks[b_hdr.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: iv,
                rhs: p_n,
                then_bb: b_body,
                else_bb: b_exit,
            };
            let inv_val = f.new_val(Ty::I64);
            f.blocks[b_body.index()].insts =
                vec![Inst::IntBinImm { dst: inv_val, ty: Ty::I64, op: IntBinOp::Add, lhs: p_flag, imm: 7 }];
            f.blocks[b_body.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Ne,
                lhs: p_flag,
                imm: 0,
                then_bb: b_t,
                else_bb: b_e,
            };
            f.blocks[b_t.index()].insts =
                vec![Inst::IntBin { dst: acc_t, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: inv_val }];
            f.blocks[b_t.index()].term = Terminator::Jump(b_latch);
            f.blocks[b_e.index()].insts =
                vec![Inst::IntBin { dst: acc_e, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: first }];
            f.blocks[b_e.index()].term = Terminator::Jump(b_latch);

            f.blocks[b_latch.index()].phis =
                vec![Phi { dst: acc_m, ty: Ty::I64, args: vec![(b_t, acc_t), (b_e, acc_e)] }];
            f.blocks[b_latch.index()].insts =
                vec![Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
            f.blocks[b_latch.index()].term = Terminator::Jump(b_hdr);
            f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f.verify().expect("valid SSA before");
            f
        };

        let mut f_o3 = make_fn();
        let cfg_o3 = OptConfig::for_mode(3);
        let _ = run(&mut f_o3, &cfg_o3);
        let _ = finish(&mut f_o3, &cfg_o3);
        f_o3.verify().expect("valid SSA -O3");

        for mode in [5u8, 6u8] {
            let mut f_sz = make_fn();
            let orig_blocks = f_sz.blocks.len();
            let cfg_sz = OptConfig::for_mode(mode);
            let _ = run(&mut f_sz, &cfg_sz);
            let _ = finish(&mut f_sz, &cfg_sz);
            f_sz.verify().expect("valid SSA -Os/-Oz");
            // At -Os=5/-Oz=6: LICM still hoists `p_flag + 7` out of the loop, while unswitch/peel/rotate/unroll
            // do NOT duplicate loop bodies!
            assert!(
                f_sz.blocks.len() <= orig_blocks + 1,
                "opt_mode={mode} must not duplicate/unswitch/peel/unroll loops (orig={orig_blocks}, got={})",
                f_sz.blocks.len()
            );
            assert!(
                f_sz.blocks.len() < f_o3.blocks.len(),
                "opt_mode={mode} ({} blocks) should stay strictly smaller than -O3 ({} blocks)",
                f_sz.blocks.len(),
                f_o3.blocks.len()
            );
        }
    }

    #[test]
    fn wave136_dom_loop_bce_zext_trunc_lshr_and_upper_bounds_live_jit() {
        use crate::ir::{AbiReg, ICmpOp, IntBinOp, Phi};

        // 1. Positive `newtype_index!` (`u32` IV bounded by `Trunc(I32, len)`) + `ZExt(I64, iv) <u len`
        //    AND `LShr(ZExt(I64, iv), 1) <u len`: BOTH bounds checks must fold away completely!
        let mut f = SsaFn::new(0, "_w136_bce_zext_lshr".into());
        let b0 = f.new_block();
        let hdr = f.new_block();
        let body1 = f.new_block();
        let body2 = f.new_block();
        let trap = f.new_block();
        let exit = f.new_block();

        let p_ptr = f.new_val(Ty::Ptr);
        let p_len = f.new_val(Ty::I64);
        let lim32 = f.new_val(Ty::I32);
        let z32 = f.new_val(Ty::I32);
        let z64 = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I32);
        let acc = f.new_val(Ty::I64);
        let iv64 = f.new_val(Ty::I64);
        let half = f.new_val(Ty::I64);
        let v1 = f.new_val(Ty::I64);
        let v2 = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        let acc_next = f.new_val(Ty::I64);
        let iv_next = f.new_val(Ty::I32);

        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_ptr), (AbiReg::Gpr(1), Ty::I64, p_len)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Trunc { dst: lim32, src_ty: Ty::I64, dst_ty: Ty::I32, src: p_len },
            Inst::Const { dst: z32, ty: Ty::I32, val: 0 },
            Inst::Const { dst: z64, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I32,
            op: ICmpOp::Ne,
            lhs: lim32,
            imm: 0,
            then_bb: hdr,
            else_bb: exit,
        };
        f.blocks[hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I32, args: vec![(b0, z32), (body2, iv_next)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b0, z64), (body2, acc_next)] },
        ];
        f.blocks[hdr.index()].insts = vec![
            Inst::ZExt { dst: iv64, src_ty: Ty::I32, dst_ty: Ty::I64, src: iv },
            Inst::IntBinImm { dst: half, ty: Ty::I64, op: IntBinOp::LShr, lhs: iv64, imm: 1 },
        ];
        f.blocks[hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv64,
            rhs: p_len,
            then_bb: body1,
            else_bb: trap,
        };
        f.blocks[body1.index()].insts = vec![Inst::LoadIdx { dst: v1, ty: Ty::I64, base: p_ptr, idx: iv64, scale: 3 }];
        f.blocks[body1.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: half,
            rhs: p_len,
            then_bb: body2,
            else_bb: trap,
        };
        f.blocks[body2.index()].insts = vec![
            Inst::LoadIdx { dst: v2, ty: Ty::I64, base: p_ptr, idx: half, scale: 3 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v1 },
            Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: v2 },
            Inst::IntBinImm { dst: iv_next, ty: Ty::I32, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[body2.index()].term = Terminator::BrICmp {
            ty: Ty::I32,
            op: ICmpOp::ULt,
            lhs: iv_next,
            rhs: lim32,
            then_bb: hdr,
            else_bb: exit,
        };
        f.blocks[trap.index()].is_cold = true;
        f.blocks[trap.index()].term = Terminator::Trap;
        let ret_phi = f.new_val(Ty::I64);
        f.blocks[exit.index()].phis = vec![Phi { dst: ret_phi, ty: Ty::I64, args: vec![(b0, z64), (body2, acc_next)] }];
        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_phi)]);
        f.verify().unwrap();

        let ctx = LoopCtx::compute(&mut f);
        let removed = elim_dom_loop_bounds_checks_with_ctx(&mut f, &ctx);
        assert_eq!(removed, 2, "must eliminate BOTH ZExt(u32)<u len AND LShr(ZExt(u32),1)<u len checks");
        crate::sccp::simplify_cfg(&mut f);
        f.verify().unwrap();
        assert!(!f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)));

        // Live ARM64 MAP_JIT verification!
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::patch::sym_hash;
            let nf = crate::emit_a64::compile_fn(&f).expect("compile_fn");
            let jit = crate::emit_a64::tests::load_native_jit(vec![("_w136_bce_zext_lshr".into(), nf)]);
            let fptr: extern "C" fn(*const u64, u64) -> u64 = unsafe {
                std::mem::transmute(jit.fn_addr(sym_hash("_w136_bce_zext_lshr")).unwrap() as usize)
            };
            let data = [10u64, 20, 30, 40, 50, 60];
            // sum(data[i] + data[i>>1]) = (10+10)+(20+10)+(30+20)+(40+20)+(50+30)+(60+30) = 330
            assert_eq!(fptr(data.as_ptr(), data.len() as u64), 330);
            assert_eq!(fptr(data.as_ptr(), 0), 0);
        }

        // 2. Positive upper-bound shrinking (`n = len & !3; for i in 0..n { check i <u len }`) +
        //    Hostile negative guard (`SExt(I64, iv)` and `AShr` MUST NOT fold!).
        let mut f_neg = SsaFn::new(0, "_w136_bce_neg_sext".into());
        let nb0 = f_neg.new_block();
        let nhdr = f_neg.new_block();
        let nbody = f_neg.new_block();
        let ntrap = f_neg.new_block();
        let nexit = f_neg.new_block();
        let n_len = f_neg.new_val(Ty::I64);
        let n_lim32 = f_neg.new_val(Ty::I32);
        let n_z32 = f_neg.new_val(Ty::I32);
        let n_iv = f_neg.new_val(Ty::I32);
        let n_sext = f_neg.new_val(Ty::I64);
        let n_next = f_neg.new_val(Ty::I32);
        f_neg.params = vec![(AbiReg::Gpr(0), Ty::I64, n_len)];
        f_neg.blocks[nb0.index()].insts = vec![
            Inst::Param { dst: n_len, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Trunc { dst: n_lim32, src_ty: Ty::I64, dst_ty: Ty::I32, src: n_len },
            Inst::Const { dst: n_z32, ty: Ty::I32, val: 0 },
        ];
        f_neg.blocks[nb0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I32,
            op: ICmpOp::Ne,
            lhs: n_lim32,
            imm: 0,
            then_bb: nhdr,
            else_bb: nexit,
        };
        f_neg.blocks[nhdr.index()].phis =
            vec![Phi { dst: n_iv, ty: Ty::I32, args: vec![(nb0, n_z32), (nbody, n_next)] }];
        f_neg.blocks[nhdr.index()].insts =
            vec![Inst::SExt { dst: n_sext, src_ty: Ty::I32, dst_ty: Ty::I64, src: n_iv }];
        f_neg.blocks[nhdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: n_sext,
            rhs: n_len,
            then_bb: nbody,
            else_bb: ntrap,
        };
        f_neg.blocks[nbody.index()].insts =
            vec![Inst::IntBinImm { dst: n_next, ty: Ty::I32, op: IntBinOp::Add, lhs: n_iv, imm: 1 }];
        f_neg.blocks[nbody.index()].term = Terminator::BrICmp {
            ty: Ty::I32,
            op: ICmpOp::ULt,
            lhs: n_next,
            rhs: n_lim32,
            then_bb: nhdr,
            else_bb: nexit,
        };
        f_neg.blocks[ntrap.index()].term = Terminator::Trap;
        f_neg.blocks[nexit.index()].term = Terminator::Ret(Vec::new());
        f_neg.verify().unwrap();

        let nctx = LoopCtx::compute(&mut f_neg);
        assert_eq!(
            elim_dom_loop_bounds_checks_with_ctx(&mut f_neg, &nctx),
            0,
            "hostile SExt(i32 -> i64) can sign-extend >=0x80000000 to u64::MAX and MUST NEVER fold!"
        );
    }
}
