//! Natural loop analysis (`LoopInfo` + `Block::loop_depth`), Tail-Recursion-to-Loop Elimination (TCE),
//! Loop-Invariant Code Motion (LICM), Induction-Variable Bounds-Check Elimination (BCE),
//! 128-bit ARM64 NEON Auto-Vectorization (`-O3`), and Scalar Loop Unrolling (`2x`/`4x` at `-O3`).

use crate::OptConfig;
use crate::attrs::FnAttrs;
use crate::ir::{
    AbiReg, Block, BlockId, CallTarget, DomTree, ICmpOp, Inst, IntBinOp, IntUnOp, OvfOp, Phi, SlotId, SsaFn,
    Terminator, Ty, Val, VecBinOp, VecElem, VecUnOp,
};
use crate::mem_opt::{MemBase, PtrTable};
use crate::sccp::apply_val_replacements;
use concorde_cpu::{FxMap, FxSet};

const MAX_LOOP_OPT_INSTS: usize = 32_768;
const MAX_LOOPS: usize = 64;
const MAX_LICM_LOOPS: usize = 128;
const MAX_BCE_LOOPS: usize = 256;

#[derive(Clone, Copy, Debug, Default)]
pub struct LoopOptStats {
    pub changed: bool,
    pub vectorized_loops: usize,
    pub bce_removed: usize,
    pub tce_applied: usize,
}

#[derive(Clone, Debug)]
struct NaturalLoop {
    header: BlockId,
    latches: Vec<BlockId>,
    body: FxSet<u32>,
}

/// Discovers all natural loops (merged by header) and updates `Block::loop_depth` for `regalloc`.
fn find_loops(f: &mut SsaFn) -> Vec<NaturalLoop> {
    find_loops_with_dom_preds(f).0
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

/// Runs TCE, loop analysis (`loop_depth`), LICM, BCE, NEON auto-vectorization (`-O3`), and loop unrolling (`-O3`).
pub fn run(f: &mut SsaFn, cfg: &OptConfig) -> LoopOptStats {
    run_with_attrs(f, cfg, None)
}

/// Runs TCE, loop analysis, attr-aware LICM (`READ_ONLY`/`NO_MEM` calls do not block load hoisting), BCE,
/// NEON auto-vectorization, and loop unrolling on `f`.
pub fn run_with_attrs(f: &mut SsaFn, cfg: &OptConfig, attrs: Option<&[FnAttrs]>) -> LoopOptStats {
    crate::check::pass(f, "loop_opt", |f| run_with_attrs_pass(f, cfg, attrs))
}

fn run_with_attrs_pass(f: &mut SsaFn, cfg: &OptConfig, attrs: Option<&[FnAttrs]>) -> LoopOptStats {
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

    // 2. Discover natural loops and stamp `loop_depth`.
    let mut loops = find_loops(f);
    if loops.is_empty() {
        return stats;
    }
    let mut loops_dirty = false;

    // 3. LICM (Loop-Invariant Code Motion).
    if cfg.opt_mode >= 1 && loops.len() <= MAX_LICM_LOOPS {
        let nb0 = f.blocks.len();
        if run_licm(f, &mut loops, attrs) {
            stats.changed = true;
            loops_dirty = true;
        } else if f.blocks.len() != nb0 {
            loops_dirty = true;
        }
    }

    // 4. Induction-Variable Bounds-Check Elimination (`BCE`).
    if cfg.opt_mode >= 2 {
        if loops_dirty {
            loops = find_loops(f);
            loops_dirty = false;
        }
        if loops.len() <= MAX_BCE_LOOPS {
            let removed = run_bce(f, &loops);
            if removed > 0 {
                stats.bce_removed += removed;
                stats.changed = true;
                crate::sccp::simplify_cfg(f);
                loops_dirty = true;
            }
        }
    }

    // 5. 128-bit ARM64 NEON Auto-Vectorization (`-O3`/`-O4`, `cfg.vectorize`).
    let mut vectorized_headers: FxSet<u32> = FxSet::default();
    if cfg.vectorize {
        if loops_dirty {
            loops = find_loops(f);
            loops_dirty = false;
        }
        if loops.len() <= MAX_LOOPS {
            for lp in &loops {
                let nb0 = f.blocks.len();
                if try_vectorize_loop(f, lp) {
                    vectorized_headers.insert(lp.header.0);
                    stats.vectorized_loops += 1;
                    stats.changed = true;
                    loops_dirty = true;
                } else if f.blocks.len() != nb0 {
                    loops_dirty = true;
                }
            }
        }
    }

    // 6. Induction-Variable Strength Reduction (`IVSR`, `-O2`/`-O3`/`-O4`):
    //    Replaces `Mul(iv, K)` with shadow induction variable `s = phi(init * K, s +/- step * K)`.
    if cfg.opt_mode >= 2 {
        if loops_dirty {
            loops = find_loops(f);
            loops_dirty = false;
        }
        if loops.len() <= MAX_LOOPS {
            let nb0 = f.blocks.len();
            if run_ivsr(f, &mut loops, &vectorized_headers) {
                stats.changed = true;
                loops_dirty = true;
            } else if f.blocks.len() != nb0 {
                loops_dirty = true;
            }
        }
    }

    // 7. Scalar Loop Unrolling (`2x`/`4x` at `-O3`/`-O4`) for tight non-vectorized counted loops,
    //    supporting both count-up and count-down IVs + associative reduction accumulator splitting.
    if cfg.vectorize {
        if loops_dirty {
            loops = find_loops(f);
            loops_dirty = false;
        }
        if loops.len() <= MAX_LOOPS {
            for lp in &loops {
                if vectorized_headers.contains(&lp.header.0) {
                    continue;
                }
                let nb0 = f.blocks.len();
                if try_unroll_loop(f, lp) {
                    stats.changed = true;
                    loops_dirty = true;
                } else if f.blocks.len() != nb0 {
                    loops_dirty = true;
                }
            }
        }
    }

    // 8. Loop Rotation (`-O2`/`-O3`/`-O4`):
    //    Rotates remaining top-tested single-latch loops (`header -> body -> header`) into
    //    bottom-tested loops (`guard -> body -> body / exit`), cutting 2 branches/iter -> 1!
    if cfg.opt_mode >= 2 {
        let nb0 = f.blocks.len();
        if run_loop_rotation(f) {
            stats.changed = true;
            loops_dirty = true;
        } else if f.blocks.len() != nb0 {
            loops_dirty = true;
        }
    }

    // 9. Countdown Trip-Counter Transform (`-O2`/`-O3`/`-O4`):
    //    Rewrites bottom-tested counted loops whose IV is dead in the body (`iv = phi(init, iv +/- 1);
    //    BrICmp(ULt|UGt|Ne, iv_next, limit)`) into `cnt = phi(trips, cnt - 1); BrICmpImm(Ne, cnt_next, 0)`,
    //    eliminating the loop-end compare (`add + cmp + b.lo` -> `sub + cbnz` / `subs + b.ne`).
    if cfg.opt_mode >= 2 {
        let nb0 = f.blocks.len();
        if run_countdown_loops(f) {
            stats.changed = true;
            loops_dirty = true;
        } else if f.blocks.len() != nb0 {
            loops_dirty = true;
        }
    }

    // Recompute final `Block::loop_depth` for `regalloc` only if any CFG transformation occurred!
    if loops_dirty {
        let _ = find_loops(f);
    }
    stats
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
    if has_escaped_live && attrs.is_none() {
        return 0;
    }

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

    // If any live slot has its address taken, prove EVERY live escaped slot is strictly uncaptured (never stored
    // in memory/globals/closures or passed to a non-`no_capture` callee) so popping `f`'s frame is 100% sound.
    let ptrs_opt = if has_escaped_live {
        let ptrs = PtrTable::build(f);
        let uncap = crate::mem_opt::compute_uncaptured_slots(f, &ptrs, attrs);
        if f.slots.iter().enumerate().any(|(si, s)| !s.dead && s.escaped && !uncap[si]) {
            return 0;
        }
        Some(ptrs)
    } else {
        None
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
        if let Some(ref ptrs) = ptrs_opt {
            let arg_uses_slot = ci.args.iter().any(|&(_, _, v)| matches!(ptrs.loc_of_ptr(v, 0, 1).base, MemBase::Slot(_)));
            let target_uses_slot = match ci.target {
                CallTarget::Indirect(v) => matches!(ptrs.loc_of_ptr(v, 0, 1).base, MemBase::Slot(_)),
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

// ── 1. Tail-Recursion-to-Loop Elimination (TCE) ──────────────────────────────────────────────────────────

fn eliminate_tail_recursion(f: &mut SsaFn) -> usize {
    crate::check::pass(f, "loop_opt.tail_recursion", eliminate_tail_recursion_pass)
}

fn eliminate_tail_recursion_pass(f: &mut SsaFn) -> usize {
    if f.blocks.is_empty() || !f.blocks[0].phis.is_empty() {
        return 0;
    }
    // Don't apply TCE if any stack slot address escapes (could be passed into self-call).
    if f.slots.iter().any(|s| s.escaped) {
        return 0;
    }

    let fid = f.func_id;
    let params = f.params.clone();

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
            Terminator::Ret(ret_vals) => {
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
        | Inst::VecSplat { .. } => true,
        Inst::IntBin { op, .. } => !matches!(op, IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem),
        Inst::IntBinImm { op, imm, .. } => {
            !matches!(op, IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem) || imm != 0
        }
        _ => false,
    }
}

fn run_licm(f: &mut SsaFn, loops: &mut [NaturalLoop], attrs: Option<&[FnAttrs]>) -> bool {
    crate::check::pass(f, "loop_opt.licm", |f| run_licm_pass(f, loops, attrs))
}

fn run_licm_pass(f: &mut SsaFn, loops: &mut [NaturalLoop], attrs: Option<&[FnAttrs]>) -> bool {
    if loops.is_empty() {
        return false;
    }
    let ptrs = PtrTable::build(f);
    let slot_min_cap = crate::mem_opt::compute_slot_min_cap_off(f, &ptrs, attrs);
    let mut dom = DomTree::compute(f);
    let mut dom_dirty = false;
    let mut any_changed = false;
    for idx in 0..loops.len() {
        if dom_dirty {
            dom = DomTree::compute(f);
            dom_dirty = false;
        }
        let hdr = loops[idx].header;
        if !dom.is_reachable(hdr) {
            continue;
        }
        // Compute defining block of every value in `f` and values defined inside `loops[idx]`.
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
        let mut loop_has_any_call = false;
        let mut loop_has_writing_call_or_atomic = false;
        let mut loop_writes: Vec<crate::mem_opt::MemLoc> = Vec::new();
        let mut loop_has_unknown_write = false;
        let mut loop_mutates_slot_all = vec![false; f.slots.len()];
        let mut loop_slot_write_ranges: Vec<(SlotId, i64, i64)> = Vec::new();

        // Collect dereferenced `(lo, hi)` byte intervals per `MemBase` in blocks dominating `hdr` (or in `hdr`
        // itself) so non-header loop-body `Load`s to proven-dereferenceable fields & sub-fields (e.g. `slice.len`,
        // `tcx.sess`, `table.bucket_mask`, sub-fields of an already-loaded/copied struct) can hoist soundly!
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
        for (bi, blk) in f.blocks.iter().enumerate() {
            let b_id = BlockId(bi as u32);
            if b_id == hdr || dom.dominates(b_id, hdr) {
                for inst in &blk.insts {
                    match *inst {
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
                        if let crate::mem_opt::MemBase::Slot(s) = ptrs.loc_of_ptr(base, 0, 1).base {
                            loop_mutates_slot_all[s.index()] = true;
                            loop_writes.push(ptrs.loc_of_slot(s, 0, f.slots[s.index()].size.max(1)));
                        } else {
                            loop_has_unknown_write = true;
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
                        loop_has_any_call = true;
                        let writes = match ci.target {
                            CallTarget::Direct(cid) => attrs
                                .and_then(|a| a.get(cid as usize))
                                .is_none_or(|a| !a.is_readonly() && !a.is_nomem()),
                            _ => true,
                        };
                        if writes {
                            if let Some((nw, wlocs)) =
                                crate::mem_opt::call_uncap_write_locs(f, ci, &ptrs, attrs, &slot_min_cap)
                            {
                                for &(ws, wlo, whi) in &wlocs[..nw] {
                                    if wlo == i64::MIN && whi == i64::MAX {
                                        loop_mutates_slot_all[ws.index()] = true;
                                        loop_writes.push(ptrs.loc_of_slot(ws, 0, f.slots[ws.index()].size.max(1)));
                                    } else {
                                        loop_slot_write_ranges.push((ws, wlo, whi));
                                        loop_writes.push(crate::mem_opt::MemLoc {
                                            base: crate::mem_opt::MemBase::Slot(ws),
                                            off: wlo,
                                            size: whi.saturating_sub(wlo).min(u32::MAX as i64) as u32,
                                        });
                                    }
                                }
                            } else {
                                loop_has_writing_call_or_atomic = true;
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
                        // (rodata and uncaptured local stack slots still hoist via `is_rodata` / `uncap_unmodified_slot`).
                        loop_has_writing_call_or_atomic = true;
                    }
                    Inst::AtomicStore { ptr, .. } | Inst::AtomicRmw { ptr, .. } | Inst::AtomicCas { ptr, .. } => {
                        if let crate::mem_opt::MemBase::Slot(s) = ptrs.loc_of_ptr(ptr, 0, 1).base {
                            loop_mutates_slot_all[s.index()] = true;
                        }
                        loop_has_any_call = true;
                        loop_has_writing_call_or_atomic = true;
                    }
                    Inst::Fence { .. } => {
                        loop_has_any_call = true;
                        loop_has_writing_call_or_atomic = true;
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

        // Fixed-point loop to find all invariant instructions (bounded to 6 passes).
        for _ in 0..6 {
            let mut progress = false;
            for &bi in &ordered_blocks {
                let is_header = bi == hdr.0;
                for (ii, inst) in f.blocks[bi as usize].insts.iter().enumerate() {
                    if hoisted_set.contains(&(bi, ii)) {
                        continue;
                    }
                    let Some(dst) = inst.dst() else { continue };
                    // Never hoist 128-bit NEON vector defs (`VecSplat`/`Const128`) out of a loop containing
                    // a `Call` (AAPCS64 has zero callee-saved 128-bit `Q` registers, so hoisting forces spills).
                    if loop_has_any_call && f.val_ty[dst.index()] == Ty::V128 {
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
                                let safe_to_speculate = is_header
                                    || (loc.is_rodata() && off == 0)
                                    || matches!(
                                        loc.base,
                                        crate::mem_opt::MemBase::Slot(s)
                                            if loc.off >= 0
                                                && (loc.off as u64).saturating_add(ty.bytes() as u64)
                                                    <= f.slots[s.index()].size as u64
                                    )
                                    || deref_ranges.get(&loc.base).is_some_and(|rs| {
                                        let hi = loc.off.saturating_add(ty.bytes() as i64);
                                        rs.iter().any(|&(dlo, dhi)| dlo <= loc.off && hi <= dhi)
                                    });
                                safe_to_speculate
                                    && (loc.is_rodata()
                                        || uncap_unmodified_slot
                                        || (!slot_all_mut
                                            && loc.is_unescaped_slot(f)
                                            && !loop_writes
                                                .iter()
                                                .any(|&w| crate::mem_opt::may_alias_with_cap(f, loc, w, &slot_min_cap)))
                                        || (!slot_all_mut
                                            && !loop_has_writing_call_or_atomic
                                            && !loop_has_unknown_write
                                            && !loop_writes
                                                .iter()
                                                .any(|&w| crate::mem_opt::may_alias_with_cap(f, loc, w, &slot_min_cap))))
                            }
                            Inst::LoadIdx { base, .. } if is_header => {
                                let lbase = ptrs.loc_of_ptr(base, 0, 1).base;
                                let ro_or_unmod_uncap_slot = matches!(
                                    lbase,
                                    crate::mem_opt::MemBase::Global(crate::ir::GlobalKind::Rodata(_))
                                ) || matches!(
                                    lbase,
                                    crate::mem_opt::MemBase::Slot(ls)
                                        if (!f.slots[ls.index()].escaped || slot_min_cap[ls.index()] == u32::MAX)
                                            && !loop_mutates_slot_all[ls.index()]
                                            && !loop_slot_write_ranges.iter().any(|&(ws, _, _)| ws == ls)
                                );
                                ro_or_unmod_uncap_slot
                                    || (!loop_has_writing_call_or_atomic
                                        && !loop_has_unknown_write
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

        // Also check for expensive multi-instruction immediates baked into `IntBinImm` / `ICmpImm` inside the loop
        // (e.g. 64-bit `Mul` constants like `0x517cc1b727220a95`) so we can split them into a preheader `Inst::Const`!
        let mut has_expensive_imm = false;
        for &bi in &ordered_blocks {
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
        // invariant `SlotLoad`/`Load`s (unifying duplicate `Vec::len`/`Slice::len` loads right before `run_bce`!).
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
    any_changed
}

// ── 3. Induction Variable & Bounds-Check Elimination (BCE) ───────────────────────────────────────────────

#[derive(Clone, Copy)]
struct CanonicalIv {
    iv: Val,
    ty: Ty,
    init: Val,
    step: u64,
    next: Val,
    limit: Option<Val>,
    limit_imm: Option<u64>,
    signed: bool,
    body_entry: BlockId,
}

/// Identifies a canonical counted induction variable `iv = Phi(init, iv + step)` guarded at `lp.header` by
/// `iv < limit`, `iv < K`, or Rust's `Range::next` `iv != limit` / `iv != K` (with `init == 0 && step == 1`).
fn find_canonical_iv(f: &SsaFn, lp: &NaturalLoop) -> Option<CanonicalIv> {
    find_canonical_iv_inner(f, lp, false)
}

/// Same as `find_canonical_iv`, optionally allowing multi-latch loops (`for i in 0..n { if ... { continue; } }`)
/// where every backedge passes the exact same `next = iv + step` SSA value and every outside entry passes the
/// same `init` value (sound for BCE!).
fn find_canonical_iv_inner(f: &SsaFn, lp: &NaturalLoop, allow_multi_latch: bool) -> Option<CanonicalIv> {
    if lp.latches.is_empty() || (!allow_multi_latch && lp.latches.len() != 1) {
        return None;
    }
    let hdr = &f.blocks[lp.header.index()];
    enum HdrCmp {
        Bin(Ty, ICmpOp, Val, Val, BlockId, BlockId),
        Imm(Ty, ICmpOp, Val, u64, BlockId, BlockId),
    }
    let hcmp = match hdr.term {
        Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => HdrCmp::Bin(ty, op, lhs, rhs, then_bb, else_bb),
        Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
            HdrCmp::Imm(ty, op, lhs, imm & ty.mask_u64(), then_bb, else_bb)
        }
        Terminator::BrIf { cond, then_bb, else_bb } => hdr.insts.iter().rev().find_map(|i| match *i {
            Inst::ICmp { dst, ty, op, lhs, rhs } if dst == cond => {
                Some(HdrCmp::Bin(ty, op, lhs, rhs, then_bb, else_bb))
            }
            Inst::ICmpImm { dst, ty, op, lhs, imm } if dst == cond => {
                Some(HdrCmp::Imm(ty, op, lhs, imm & ty.mask_u64(), then_bb, else_bb))
            }
            _ => None,
        })?,
        _ => return None,
    };

    let (ty, op, lhs, rhs_opt, imm_opt, then_bb, else_bb) = match hcmp {
        HdrCmp::Bin(ty, op, l, r, t, e) => (ty, op, l, Some(r), None, t, e),
        HdrCmp::Imm(ty, op, l, k, t, e) => (ty, op, l, None, Some(k), t, e),
    };

    // Normalize so `body_entry` is inside `lp.body` and the other target exits `lp.body`.
    let (cond_op, body_entry) = if lp.body.contains(&then_bb.0) && !lp.body.contains(&else_bb.0) {
        (op, then_bb)
    } else if lp.body.contains(&else_bb.0) && !lp.body.contains(&then_bb.0) {
        (op.invert(), else_bb)
    } else {
        return None;
    };

    let (iv_val, limit, limit_imm, signed, is_ne_guard) = match (cond_op, rhs_opt, imm_opt) {
        (ICmpOp::ULt, Some(r), None) => (lhs, Some(r), None, false, false),
        (ICmpOp::UGt, Some(r), None) => (r, Some(lhs), None, false, false),
        (ICmpOp::SLt, Some(r), None) => (lhs, Some(r), None, true, false),
        (ICmpOp::SGt, Some(r), None) => (r, Some(lhs), None, true, false),
        (ICmpOp::Ne, Some(r), None) => {
            // Rust `for i in 0..n` compiles `Range::next` as `iv != limit`: pick whichever side is the header Phi!
            let lhs_phi = hdr.phis.iter().any(|p| p.dst == lhs && p.ty == ty);
            let rhs_phi = hdr.phis.iter().any(|p| p.dst == r && p.ty == ty);
            if lhs_phi && !rhs_phi {
                (lhs, Some(r), None, false, true)
            } else if rhs_phi && !lhs_phi {
                (r, Some(lhs), None, false, true)
            } else {
                return None;
            }
        }
        (ICmpOp::ULt, None, Some(k)) => (lhs, None, Some(k), false, false),
        (ICmpOp::SLt, None, Some(k)) => (lhs, None, Some(k), true, false),
        (ICmpOp::Ne, None, Some(k)) => (lhs, None, Some(k), false, true),
        _ => return None,
    };

    // Check `limit` (if SSA value) is loop-invariant (not defined inside `lp.body`).
    if let Some(lim_v) = limit {
        for &bi in &lp.body {
            for phi in &f.blocks[bi as usize].phis {
                if phi.dst == lim_v {
                    return None;
                }
            }
            for inst in &f.blocks[bi as usize].insts {
                let mut hit = false;
                inst.for_each_def(|d| hit |= d == lim_v);
                if hit {
                    return None;
                }
            }
        }
    }

    // Find `iv_val` Phi in `lp.header`: single-latch requires exactly 2 args; multi-latch requires all
    // in-loop backedges to carry the exact same `next` value and all outside entries to carry the same `init`.
    let phi = hdr.phis.iter().find(|p| p.dst == iv_val && p.ty == ty)?;
    let (init, next) = if !allow_multi_latch {
        let latch = lp.latches[0];
        if phi.args.len() != 2 {
            return None;
        }
        if phi.args[0].0 == latch && !lp.body.contains(&phi.args[1].0.0) {
            (phi.args[1].1, phi.args[0].1)
        } else if phi.args[1].0 == latch && !lp.body.contains(&phi.args[0].0.0) {
            (phi.args[0].1, phi.args[1].1)
        } else {
            return None;
        }
    } else {
        let mut init_v: Option<Val> = None;
        let mut next_v: Option<Val> = None;
        for &(pred, arg) in &phi.args {
            if lp.body.contains(&pred.0) {
                match next_v {
                    None => next_v = Some(arg),
                    Some(prev) if prev == arg => {}
                    _ => return None,
                }
            } else {
                match init_v {
                    None => init_v = Some(arg),
                    Some(prev) if prev == arg => {}
                    _ => return None,
                }
            }
        }
        (init_v?, next_v?)
    };

    // Find `next = iv + step` (`IntBinImm`, `IntBin(Add, Const)`, or `IntOvf(AddU, Const(1))`) in `lp.body`.
    let mut step = None;
    for &bi in &lp.body {
        for inst in &f.blocks[bi as usize].insts {
            match *inst {
                Inst::IntBinImm { dst, ty: ity, op: IntBinOp::Add, lhs: a, imm }
                    if dst == next && ity == ty && a == iv_val && imm >= 1 && imm <= 16 =>
                {
                    step = Some(imm);
                }
                Inst::IntBin { dst, ty: ity, op: IntBinOp::Add, lhs: a, rhs: b } if dst == next && ity == ty => {
                    if a == iv_val
                        && let Some(c) = find_const_val(f, b)
                        && (1..=16).contains(&c)
                    {
                        step = Some(c);
                    } else if b == iv_val
                        && let Some(c) = find_const_val(f, a)
                        && (1..=16).contains(&c)
                    {
                        step = Some(c);
                    }
                }
                Inst::IntOvf { dst_val, ty: ity, op: OvfOp::AddU, lhs: a, rhs: b, .. }
                    if dst_val == next && ity == ty =>
                {
                    if a == iv_val && find_const_val(f, b) == Some(1) {
                        step = Some(1);
                    } else if b == iv_val && find_const_val(f, a) == Some(1) {
                        step = Some(1);
                    }
                }
                _ => {}
            }
        }
    }
    let step = step?;
    // Soundness for `iv != limit`: requires `init == 0` AND `step == 1` so `iv` counts `0, 1, ..., limit - 1`
    // without ever stepping past `limit` or wrapping!
    if is_ne_guard && (step != 1 || find_const_val(f, init) != Some(0)) {
        return None;
    }
    let lim_c = limit_imm.or_else(|| limit.and_then(|v| find_const_val(f, v)));
    Some(CanonicalIv { iv: iv_val, ty, init, step, next, limit, limit_imm: lim_c, signed, body_entry })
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

fn run_bce(f: &mut SsaFn, loops: &[NaturalLoop]) -> usize {
    crate::check::pass(f, "loop_opt.bce", |f| run_bce_pass(f, loops))
}

fn run_bce_pass(f: &mut SsaFn, loops: &[NaturalLoop]) -> usize {
    let mut removed = 0usize;
    // Fast O(1) def-site index so `run_bce` avoids repeated O(I) scans across `f`.
    let nv = f.val_ty.len();
    let mut val_def: Vec<Option<(u32, u32)>> = vec![None; nv];
    for (bi, blk) in f.blocks.iter().enumerate() {
        for (ii, inst) in blk.insts.iter().enumerate() {
            inst.for_each_def(|d| {
                if d.index() < nv {
                    val_def[d.index()] = Some((bi as u32, ii as u32));
                }
            });
        }
    }
    let def_of = |f: &SsaFn, v: Val| -> Option<Inst> {
        let (bi, ii) = val_def.get(v.index()).copied().flatten()?;
        f.blocks.get(bi as usize)?.insts.get(ii as usize).cloned()
    };
    let fast_unwrap = |f: &SsaFn, mut v: Val| -> Val {
        for _ in 0..4 {
            match def_of(f, v) {
                Some(Inst::Copy { src, .. }) => v = src,
                Some(Inst::Bitcast { dst_ty, src, .. }) if dst_ty.bytes() == f.val_ty[src.index()].bytes() => {
                    v = src;
                }
                _ => break,
            }
        }
        v
    };
    let fast_const = |f: &SsaFn, v: Val| -> Option<u64> {
        match def_of(f, fast_unwrap(f, v)) {
            Some(Inst::Const { ty, val, .. }) => Some(val & ty.mask_u64()),
            _ => None,
        }
    };
    let fast_zext_from = |f: &SsaFn, v: Val, src_ty: Ty| -> Option<Val> {
        let u = fast_unwrap(f, v);
        match def_of(f, u) {
            Some(Inst::ZExt { src_ty: st, src, .. }) if st == src_ty => Some(fast_unwrap(f, src)),
            _ => None,
        }
    };

    for lp in loops {
        let Some(civ) = find_canonical_iv_inner(f, lp, true) else { continue };
        // For signed header `iv <s limit`, ensure `init >= 0` so `iv <u limit` also holds!
        if civ.signed {
            let Some(init_c) = fast_const(f, civ.init) else { continue };
            if crate::sccp::sext_i64(civ.ty, init_c) < 0 {
                continue;
            }
        }
        let lim_val_canon = civ.limit.map(|v| fast_unwrap(f, v));
        let lim_const = civ.limit_imm;
        let is_le_limit_bound = |f: &SsaFn, lv: Val, bv_canon: Val| -> bool {
            if bv_canon == lv {
                return true;
            }
            // Look through monotonic unsigned upper bounds on `civ.limit` (`min(a, b)` Select, `And`, `LShr`, `UDiv`),
            // e.g. `for i in 0..a.len().min(b.len()) { ... a[i] ... b[i] ... }`!
            match def_of(f, lv) {
                Some(Inst::IntBinImm { op: IntBinOp::And | IntBinOp::LShr, lhs: a, .. }) => {
                    fast_unwrap(f, a) == bv_canon
                }
                Some(Inst::IntBinImm { op: IntBinOp::UDiv, lhs: a, imm, .. }) if imm >= 1 => {
                    fast_unwrap(f, a) == bv_canon
                }
                Some(Inst::IntBin { op: IntBinOp::And, lhs: a, rhs: b, .. }) => {
                    fast_unwrap(f, a) == bv_canon || fast_unwrap(f, b) == bv_canon
                }
                Some(Inst::Select { ty: sty, cond, tval, fval, .. }) if sty == civ.ty => {
                    let ta = fast_unwrap(f, tval);
                    let fa = fast_unwrap(f, fval);
                    if ta != bv_canon && fa != bv_canon {
                        false
                    } else {
                        match def_of(f, fast_unwrap(f, cond)) {
                            Some(Inst::ICmp { ty: cty, op: ICmpOp::ULt | ICmpOp::ULe, lhs, rhs, .. })
                                if cty == civ.ty
                                    && fast_unwrap(f, lhs) == ta
                                    && fast_unwrap(f, rhs) == fa =>
                            {
                                true
                            }
                            Some(Inst::ICmp { ty: cty, op: ICmpOp::UGt | ICmpOp::UGe, lhs, rhs, .. })
                                if cty == civ.ty
                                    && fast_unwrap(f, lhs) == fa
                                    && fast_unwrap(f, rhs) == ta =>
                            {
                                true
                            }
                            _ => false,
                        }
                    }
                }
                _ => false,
            }
        };
        let bound_proven = |f: &SsaFn, cmp_ty: Ty, bound_val: Option<Val>, bound_imm: Option<u64>| -> bool {
            if let (Some(lv), Some(bv)) = (lim_val_canon, bound_val) {
                if cmp_ty == civ.ty {
                    let bvc = fast_unwrap(f, bv);
                    if is_le_limit_bound(f, lv, bvc) {
                        return true;
                    }
                } else if cmp_ty.bits() > civ.ty.bits()
                    && let Some(bvc) = fast_zext_from(f, bv, civ.ty)
                    && is_le_limit_bound(f, lv, bvc)
                {
                    return true;
                }
            }
            if let Some(l) = lim_const {
                let bc = bound_imm.or_else(|| bound_val.and_then(|bv| fast_const(f, bv)));
                if let Some(b) = bc
                    && l <= b
                {
                    return true;
                }
            }
            false
        };

        let body_blocks: Vec<u32> = lp.body.iter().copied().collect();
        for bi in body_blocks {
            if bi == lp.header.0 {
                continue;
            }
            // Fold `IntOvf(AddU, iv, 1)` AND `IntOvf(SubU, limit, iv)` inside the loop body:
            // `iv <u limit <= ty::MAX` proves both `iv + 1` never overflows and `limit - iv` never underflows!
            let mut ovf_extras: Vec<(usize, Inst)> = Vec::new();
            let mut folded_ovfs: Vec<Val> = Vec::new();
            for ii in 0..f.blocks[bi as usize].insts.len() {
                let inst = f.blocks[bi as usize].insts[ii].clone();
                if let Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } = inst
                    && ty == civ.ty
                {
                    match op {
                        OvfOp::AddU => {
                            let is_iv_plus_1 = (lhs == civ.iv && fast_const(f, rhs) == Some(1))
                                || (rhs == civ.iv && fast_const(f, lhs) == Some(1));
                            if is_iv_plus_1 {
                                let ovf_ty = f.val_ty[dst_ovf.index()];
                                f.blocks[bi as usize].insts[ii] =
                                    Inst::IntBinImm { dst: dst_val, ty, op: IntBinOp::Add, lhs: civ.iv, imm: 1 };
                                ovf_extras.push((ii, Inst::Const { dst: dst_ovf, ty: ovf_ty, val: 0 }));
                                folded_ovfs.push(dst_ovf);
                                removed += 1;
                            }
                        }
                        OvfOp::SubU => {
                            if fast_unwrap(f, rhs) == civ.iv && bound_proven(f, ty, Some(lhs), None) {
                                let ovf_ty = f.val_ty[dst_ovf.index()];
                                f.blocks[bi as usize].insts[ii] =
                                    Inst::IntBin { dst: dst_val, ty, op: IntBinOp::Sub, lhs, rhs };
                                ovf_extras.push((ii, Inst::Const { dst: dst_ovf, ty: ovf_ty, val: 0 }));
                                folded_ovfs.push(dst_ovf);
                                removed += 1;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !ovf_extras.is_empty() {
                for (ii, c_inst) in ovf_extras.into_iter().rev() {
                    f.blocks[bi as usize].insts.insert(ii + 1, c_inst);
                }
                if let Terminator::BrIf { cond, else_bb, .. } = f.blocks[bi as usize].term
                    && folded_ovfs.contains(&cond)
                {
                    f.blocks[bi as usize].term = Terminator::Jump(else_bb);
                    removed += 1;
                    continue;
                }
            }

            // Match `BrICmp`, `BrICmpImm`, `BrIf(ICmp)`, or `BrIf(ICmpImm)` comparing `v <=u civ.iv`
            // (`iv`, `ZExt(iv)`, `iv & mask`, `iv >> k`, `iv /u k`) or `civ.next` (`iv + 1 <=u bound`) against `bound`.
            let ty_ok = |ty: Ty| ty == civ.ty || ty.bits() > civ.ty.bits();
            let check = match f.blocks[bi as usize].term {
                Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } if ty_ok(ty) => {
                    Some((ty, op, lhs, Some(rhs), None, then_bb, else_bb))
                }
                Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } if ty_ok(ty) => {
                    Some((ty, op, lhs, None, Some(imm & ty.mask_u64()), then_bb, else_bb))
                }
                Terminator::BrIf { cond, then_bb, else_bb } => f.blocks[bi as usize]
                    .insts
                    .iter()
                    .rev()
                    .find_map(|i| match *i {
                        Inst::ICmp { dst, ty, op, lhs, rhs } if dst == cond && ty_ok(ty) => {
                            Some((ty, op, lhs, Some(rhs), None, then_bb, else_bb))
                        }
                        Inst::ICmpImm { dst, ty, op, lhs, imm } if dst == cond && ty_ok(ty) => {
                            Some((ty, op, lhs, None, Some(imm & ty.mask_u64()), then_bb, else_bb))
                        }
                        _ => None,
                    }),
                _ => None,
            };
            let Some((cmp_ty, op, lhs, rhs_opt, imm_opt, then_bb, else_bb)) = check else { continue };

            // Determine whether `v <=u civ.iv` (in `cmp_ty`), allowing monotonic unsigned reductions
            // (`v & mask`, `v >> k`, `v /u k`) on `civ.iv` or `ZExt(civ.iv)`.
            let is_direct_iv = |v: Val| -> bool {
                if cmp_ty == civ.ty {
                    v == civ.iv || fast_unwrap(f, v) == civ.iv
                } else {
                    fast_zext_from(f, v, civ.ty) == Some(civ.iv)
                }
            };
            let is_le_iv = |v: Val| -> bool {
                if is_direct_iv(v) {
                    return true;
                }
                let u = fast_unwrap(f, v);
                match def_of(f, u) {
                    Some(Inst::IntBinImm { op: IntBinOp::And | IntBinOp::LShr, lhs: a, .. }) => is_direct_iv(a),
                    Some(Inst::IntBinImm { op: IntBinOp::UDiv, lhs: a, imm, .. }) if imm >= 1 => is_direct_iv(a),
                    Some(Inst::IntBin { op: IntBinOp::And, lhs: a, rhs: b, .. }) => is_direct_iv(a) || is_direct_iv(b),
                    Some(Inst::ZExt { src_ty: st, src, .. }) if st == civ.ty => match def_of(f, fast_unwrap(f, src)) {
                        Some(Inst::IntBinImm { op: IntBinOp::And | IntBinOp::LShr, lhs: a, .. }) => {
                            fast_unwrap(f, a) == civ.iv
                        }
                        Some(Inst::IntBin { op: IntBinOp::And, lhs: a, rhs: b, .. }) => {
                            fast_unwrap(f, a) == civ.iv || fast_unwrap(f, b) == civ.iv
                        }
                        _ => false,
                    },
                    _ => false,
                }
            };
            // Also recognize `iv + 1` (exact `civ.next` when `step == 1`), which satisfies `iv + 1 <=u bound`!
            let is_iv_plus_1 = |v: Val| -> bool {
                civ.step == 1
                    && if cmp_ty == civ.ty {
                        v == civ.next || fast_unwrap(f, v) == civ.next
                    } else {
                        fast_zext_from(f, v, civ.ty) == Some(civ.next)
                    }
            };
            let lhs_is_iv = is_le_iv(lhs);
            let rhs_is_iv = rhs_opt.is_some_and(is_le_iv);
            let lhs_is_next = !lhs_is_iv && is_iv_plus_1(lhs);
            let rhs_is_next = !rhs_is_iv && rhs_opt.is_some_and(is_iv_plus_1);
            let (in_bounds_bb, bound_val, bound_imm) = match op {
                // `v <=u civ.iv <u bound` proves `v <u bound`, `v <=u bound`, `v != bound`!
                ICmpOp::ULt | ICmpOp::ULe | ICmpOp::Ne if lhs_is_iv => (then_bb, rhs_opt, imm_opt),
                ICmpOp::UGt | ICmpOp::UGe | ICmpOp::Ne if rhs_is_iv => (then_bb, Some(lhs), None),
                ICmpOp::UGe | ICmpOp::UGt | ICmpOp::Eq if lhs_is_iv => (else_bb, rhs_opt, imm_opt),
                ICmpOp::ULe | ICmpOp::ULt | ICmpOp::Eq if rhs_is_iv => (else_bb, Some(lhs), None),
                // `civ.iv <u bound` proves `(civ.iv + 1) <=u bound` (kills `&slice[..i + 1]` / `&slice[i + 1..]` checks!).
                ICmpOp::ULe if lhs_is_next => (then_bb, rhs_opt, imm_opt),
                ICmpOp::UGe if rhs_is_next => (then_bb, Some(lhs), None),
                ICmpOp::UGt if lhs_is_next => (else_bb, rhs_opt, imm_opt),
                ICmpOp::ULt if rhs_is_next => (else_bb, Some(lhs), None),
                _ => continue,
            };
            if bound_proven(f, cmp_ty, bound_val, bound_imm) {
                f.blocks[bi as usize].term = Terminator::Jump(in_bounds_bb);
                removed += 1;
            }
        }
    }
    removed
}

// ── 4. 128-bit ARM64 NEON Auto-Vectorization (`-O3` / `cfg.vectorize`) ───────────────────────────────────

/// Attempts to vectorize a clean single-block (or `header -> body -> header`) counted array map/clamp/reduction loop
/// using 128-bit ARM64 NEON (`VecLoad`/`VecSplat`/`VecBin`/`VecUn`/`VecBsl`/`VecStore`/`VecReduceAdd`).
fn try_vectorize_loop(f: &mut SsaFn, lp: &NaturalLoop) -> bool {
    crate::check::pass(f, "loop_opt.vectorize", |f| try_vectorize_loop_pass(f, lp))
}

fn try_vectorize_loop_pass(f: &mut SsaFn, lp: &NaturalLoop) -> bool {
    let Some(civ) = find_canonical_iv(f, lp) else { return false };
    let Some(civ_limit) = civ.limit else { return false };
    if civ.step != 1 || civ.signed {
        return false;
    }
    // Require `init == 0`.
    if find_const_val(f, civ.init) != Some(0) {
        return false;
    }
    // Accept 2-block loop (`header -> body -> header`, `body` jumps unconditionally back to `header`)
    // where `header` has only the loop Phis and the exit check.
    if lp.body.len() != 2 || civ.body_entry == lp.header || lp.latches[0] != civ.body_entry {
        return false;
    }
    let body_bb = civ.body_entry;
    if !f.blocks[body_bb.index()].phis.is_empty()
        || !matches!(f.blocks[body_bb.index()].term, Terminator::Jump(t) if t == lp.header)
    {
        return false;
    }
    // Header must contain no side effects / memory ops and no defs escaping into `hdr.phis` or `body_bb`.
    if f.blocks[lp.header.index()]
        .insts
        .iter()
        .any(|i| i.has_side_effects() || i.may_read_mem() || i.may_write_mem())
        || hdr_insts_escape(f, lp.header)
    {
        return false;
    }
    let body_insts = &f.blocks[body_bb.index()].insts;
    if body_insts.is_empty() || body_insts.len() > 32 {
        return false;
    }
    // Must not already contain SIMD ops or calls/atomics.
    if body_insts.iter().any(|i| {
        matches!(
            i,
            Inst::Call(_)
                | Inst::AtomicLoad { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. }
                | Inst::MemCpy { .. }
                | Inst::SlotCopy { .. }
                | Inst::VecLoad { .. }
                | Inst::VecStore { .. }
                | Inst::VecBin { .. }
        )
    }) {
        return false;
    }

    // Determine element type (`VecElem`) from `LoadIdx`/`StoreIdx` indexed by `civ.iv`.
    let mut elem_ty: Option<Ty> = None;
    let mut load_bases: Vec<Val> = Vec::new();
    let mut store_bases: Vec<Val> = Vec::new();
    for inst in body_insts {
        match *inst {
            Inst::LoadIdx { ty, base, idx, scale, .. } if idx == civ.iv && scale == ty.log2() => {
                if let Some(et) = elem_ty
                    && et != ty
                {
                    return false;
                }
                elem_ty = Some(ty);
                if !load_bases.contains(&base) {
                    load_bases.push(base);
                }
            }
            Inst::StoreIdx { ty, base, idx, scale, .. } if idx == civ.iv && scale == ty.log2() => {
                if let Some(et) = elem_ty
                    && et != ty
                {
                    return false;
                }
                elem_ty = Some(ty);
                if !store_bases.contains(&base) {
                    store_bases.push(base);
                }
            }
            Inst::Load { .. } | Inst::Store { .. } | Inst::SlotLoad { .. } | Inst::SlotStore { .. } => return false,
            _ => {}
        }
    }
    let Some(ety) = elem_ty else { return false };
    let vec_elem = match ety {
        Ty::I32 => VecElem::I32,
        Ty::I64 => VecElem::I64,
        Ty::F32 => VecElem::F32,
        Ty::F64 => VecElem::F64,
        _ => return false,
    };
    let lanes = vec_elem.lanes() as u64;

    // Identify optional integer sum-reduction Phis in `header` (besides `civ.iv`).
    #[derive(Clone, Copy)]
    enum RedKind {
        Add(Val),
        MAdd(Val, Val),
    }
    #[derive(Clone, Copy)]
    struct RedPhi {
        phi_dst: Val,
        init: Val,
        next: Val,
        kind: RedKind,
    }
    let mut reds: Vec<RedPhi> = Vec::new();
    for phi in &f.blocks[lp.header.index()].phis {
        if phi.dst == civ.iv {
            continue;
        }
        // Only integer sum reductions (`I32`/`I64`, exact associative wrapping add) are bit-exact in NEON.
        if phi.ty != ety || !matches!(ety, Ty::I32 | Ty::I64) || phi.args.len() != 2 {
            return false;
        }
        let (r_init, r_next) = if phi.args[0].0 == body_bb {
            (phi.args[1].1, phi.args[0].1)
        } else if phi.args[1].0 == body_bb {
            (phi.args[0].1, phi.args[1].1)
        } else {
            return false;
        };
        let red_kind = body_insts.iter().find_map(|i| match *i {
            Inst::IntBin { dst, ty, op: IntBinOp::Add, lhs, rhs } if dst == r_next && ty == ety => {
                if lhs == phi.dst {
                    Some(RedKind::Add(rhs))
                } else if rhs == phi.dst {
                    Some(RedKind::Add(lhs))
                } else {
                    None
                }
            }
            Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub: false }
                if dst == r_next && ty == ety && acc == phi.dst && ety != Ty::I64 =>
            {
                Some(RedKind::MAdd(lhs, rhs))
            }
            _ => None,
        });
        let Some(kind) = red_kind else { return false };
        reds.push(RedPhi { phi_dst: phi.dst, init: r_init, next: r_next, kind });
    }
    if store_bases.is_empty() && reds.is_empty() {
        return false;
    }

    // Collect values defined inside `lp.body` and verify every instruction in `body_bb` is vectorizable.
    let mut def_in_loop: FxSet<u32> = FxSet::default();
    let mut body_defs: FxSet<u32> = FxSet::default();
    for phi in &f.blocks[lp.header.index()].phis {
        def_in_loop.insert(phi.dst.0);
    }
    for inst in body_insts {
        inst.for_each_def(|d| {
            def_in_loop.insert(d.0);
            body_defs.insert(d.0);
        });
    }
    // Check that no value defined in `body_bb` escapes outside `lp.body` directly.
    for (bi, b) in f.blocks.iter().enumerate() {
        if lp.body.contains(&(bi as u32)) {
            continue;
        }
        let mut escapes = false;
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                if body_defs.contains(&v.0) {
                    escapes = true;
                }
            }
        }
        for inst in &b.insts {
            inst.for_each_use(|v| {
                if body_defs.contains(&v.0) {
                    escapes = true;
                }
            });
        }
        b.term.for_each_use(|v| {
            if body_defs.contains(&v.0) {
                escapes = true;
            }
        });
        if escapes {
            return false;
        }
    }
    // Check that all load/store bases are loop-invariant.
    if load_bases.iter().chain(store_bases.iter()).any(|b| def_in_loop.contains(&b.0)) {
        return false;
    }

    // Verify every instruction in `body_bb` is either the IV increment, a reduction add, or a vectorizable lane op.
    let red_nexts: FxSet<u32> = reds.iter().map(|r| r.next.0).collect();
    let red_phis: FxSet<u32> = reds.iter().map(|r| r.phi_dst.0).collect();
    // The IV, its increment and the reductions' values change with every scalar iteration and get no vector of their own:
    // no lane op may read them.
    let scalar_only = |v: Val| v == civ.iv || v == civ.next || red_phis.contains(&v.0) || red_nexts.contains(&v.0);
    // Ensure reduction operands do not reference `civ.iv` or any reduction Phi!
    for r in &reds {
        let bad = match r.kind {
            RedKind::Add(v) => scalar_only(v),
            RedKind::MAdd(a, b) => scalar_only(a) || scalar_only(b),
        };
        if bad {
            return false;
        }
    }
    // Map `ICmp` / `ICmpImm` dst -> `(op, lhs, rhs_opt, imm_opt)` for native NEON `smin`/`smax`/`umin`/`umax` fusion.
    #[derive(Clone, Copy)]
    enum CmpSrc {
        Reg(ICmpOp, Val, Val),
        Imm(ICmpOp, Val, u64),
    }
    let mut icmp_info: FxMap<u32, CmpSrc> = FxMap::default();
    let mut neg_src: FxMap<u32, Val> = FxMap::default();
    let mut scalar_consts: FxMap<u32, u64> = FxMap::default();
    for inst in body_insts {
        if let Some(d) = inst.dst()
            && (d == civ.next || red_nexts.contains(&d.0))
        {
            continue;
        }
        // Check no body inst uses them except as the index of `LoadIdx`/`StoreIdx`.
        let mut bad_use = false;
        match *inst {
            Inst::LoadIdx { base, .. } => bad_use = scalar_only(base),
            Inst::StoreIdx { base, val, .. } => bad_use = scalar_only(base) || scalar_only(val),
            _ => inst.for_each_use(|u| bad_use |= scalar_only(u)),
        }
        if bad_use {
            return false;
        }
        match *inst {
            Inst::Const { dst, ty, val } if ty == ety => {
                scalar_consts.insert(dst.0, val);
            }
            Inst::Copy { ty, .. } if ty == ety => {}
            Inst::LoadIdx { ty, idx, scale, .. } if ty == ety && idx == civ.iv && scale == ety.log2() => {}
            Inst::StoreIdx { ty, idx, scale, .. } if ty == ety && idx == civ.iv && scale == ety.log2() => {}
            Inst::IntBin { ty, op, .. }
                if ty == ety
                    && (matches!(op, IntBinOp::Add | IntBinOp::Sub | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor)
                        || (op == IntBinOp::Mul && ety != Ty::I64)) => {}
            Inst::IntBinImm { ty, op, imm, .. }
                if ty == ety
                    && (matches!(op, IntBinOp::Add | IntBinOp::Sub | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor)
                        || (op == IntBinOp::Mul && ety != Ty::I64)
                        || (op == IntBinOp::Shl && imm < ety.bits() as u64)
                        || (matches!(op, IntBinOp::AShr | IntBinOp::LShr) && imm >= 1 && imm < ety.bits() as u64)) => {}
            Inst::IntUn { dst, ty, op: IntUnOp::Neg, src } if ty == ety => {
                neg_src.insert(dst.0, src);
            }
            Inst::IntUn { ty, op: IntUnOp::Not, .. } if ty == ety => {}
            Inst::FltBin { ty, .. } if ty == ety => {}
            Inst::FltUn { ty, op: crate::ir::FltUnOp::FNeg, .. } if ty == ety => {}
            Inst::MAdd { ty, .. } if ty == ety && (ety != Ty::I64 || ety.is_float()) => {}
            Inst::ICmp { dst, ty, op, lhs, rhs } if ty == ety => {
                icmp_info.insert(dst.0, CmpSrc::Reg(op, lhs, rhs));
            }
            Inst::ICmpImm { dst, ty, op, lhs, imm } if ty == ety => {
                icmp_info.insert(dst.0, CmpSrc::Imm(op, lhs, imm));
            }
            Inst::FCmp { ty, op, .. }
                if ty == ety
                    && matches!(op, crate::ir::FCmpOp::Eq | crate::ir::FCmpOp::Ne | crate::ir::FCmpOp::Gt | crate::ir::FCmpOp::Lt) => {}
            Inst::Select { ty, cond, .. } if ty == ety => {
                // `cond` must come from an `ICmp`, `ICmpImm`, or `FCmp` in `body_bb`!
                let ok_cmp = body_insts.iter().any(|i| {
                    matches!(
                        *i,
                        Inst::ICmp { dst, ty: ct, .. }
                            | Inst::ICmpImm { dst, ty: ct, .. }
                            | Inst::FCmp { dst, ty: ct, .. }
                            if dst == cond && ct == ety
                    )
                });
                if !ok_cmp {
                    return false;
                }
            }
            _ => return false,
        }
    }

    let body_len = body_insts.len();
    // Ensure a dedicated preheader so we can cleanly insert the vector loop ahead of the scalar tail loop.
    let Some(pre) = ensure_preheader(f, lp) else { return false };

    // 4x unroll tight pure NEON loops (`uf = 4`) to saturate Apple Silicon's 4 NEON pipes, break loop-carried
    // reduction dependency chains with 4 independent vector accumulators, and unlock `ldp q, q` pair fusion!
    let uf: u64 = if body_len <= 20 && reds.len() <= 2 && store_bases.len() <= 1 { 4 } else { 1 };
    let step: u64 = lanes * uf;

    // Build blocks:
    //   `pre` -> guard (`limit >= step` && optional alias check) -> `vec_pre` / `lp.header`
    //   `vec_pre` -> splat invariants + `vec_limit = limit & !(step - 1)` + init `vacc[0..uf]` -> `vec_body`
    //   `vec_body` -> `iv_vec`, `vacc[0..uf]` Phis, `uf`x NEON ops, `iv_vec += step`, branch back or -> `vec_exit`
    //   `vec_exit` -> tree-sum `vacc[0..uf]` + `VecReduceAdd` + `Add(r_init, sum)` -> `Jump(lp.header)`
    let vec_pre = f.new_block();
    let vec_body = f.new_block();
    let vec_exit = f.new_block();

    // Alias-check chain in `pre` (when any `store_base` differs from a `load_base`).
    let mut alias_pairs: Vec<(Val, Val)> = Vec::new();
    for &sb in &store_bases {
        for &lb in &load_bases {
            if sb != lb {
                alias_pairs.push((sb, lb));
            }
        }
    }

    let c_step = f.new_val(civ.ty);
    f.blocks[pre.index()].insts.push(Inst::Const { dst: c_step, ty: civ.ty, val: step });
    let mut cur_guard_bb = pre;
    let next_bb = if alias_pairs.is_empty() { vec_pre } else { f.new_block() };
    f.blocks[cur_guard_bb.index()].term = Terminator::BrICmp {
        ty: civ.ty,
        op: ICmpOp::UGe,
        lhs: civ_limit,
        rhs: c_step,
        then_bb: next_bb,
        else_bb: lp.header,
    };
    cur_guard_bb = next_bb;

    if !alias_pairs.is_empty() {
        let byte_len = f.new_val(Ty::I64);
        let lim64 = if civ.ty == Ty::I64 || civ.ty == Ty::Ptr {
            civ_limit
        } else {
            let z = f.new_val(Ty::I64);
            f.blocks[cur_guard_bb.index()].insts.push(Inst::ZExt { dst: z, dst_ty: Ty::I64, src_ty: civ.ty, src: civ_limit });
            z
        };
        f.blocks[cur_guard_bb.index()].insts.push(Inst::IntBinImm {
            dst: byte_len,
            ty: Ty::I64,
            op: IntBinOp::Shl,
            lhs: lim64,
            imm: ety.log2() as u64,
        });
        for (pi, &(sb, lb)) in alias_pairs.iter().enumerate() {
            let sb_end = f.new_val(Ty::Ptr);
            let lb_end = f.new_val(Ty::Ptr);
            let dis1 = f.new_val(Ty::I8);
            let dis2 = f.new_val(Ty::I8);
            let disj = f.new_val(Ty::I8);
            f.blocks[cur_guard_bb.index()].insts.extend([
                Inst::IntBin { dst: sb_end, ty: Ty::Ptr, op: IntBinOp::Add, lhs: sb, rhs: byte_len },
                Inst::IntBin { dst: lb_end, ty: Ty::Ptr, op: IntBinOp::Add, lhs: lb, rhs: byte_len },
                Inst::ICmp { dst: dis1, ty: Ty::Ptr, op: ICmpOp::UGe, lhs: sb, rhs: lb_end },
                Inst::ICmp { dst: dis2, ty: Ty::Ptr, op: ICmpOp::UGe, lhs: lb, rhs: sb_end },
                Inst::IntBin { dst: disj, ty: Ty::I8, op: IntBinOp::Or, lhs: dis1, rhs: dis2 },
            ]);
            let after_bb = if pi + 1 == alias_pairs.len() { vec_pre } else { f.new_block() };
            f.blocks[cur_guard_bb.index()].term = Terminator::BrIf { cond: disj, then_bb: after_bb, else_bb: lp.header };
            cur_guard_bb = after_bb;
        }
    }

    // `vec_pre`: compute `vec_limit = limit & !(step - 1)` (for scalar tail entry),
    // `vec_trips = limit >> log2(step)` (>= 1 guaranteed by `limit >= step` guard), and splat invariants on demand.
    let vec_limit = f.new_val(civ.ty);
    let vec_trips = f.new_val(civ.ty);
    let mask_val = !(step - 1) & civ.ty.mask_u64();
    f.blocks[vec_pre.index()].insts.extend([
        Inst::IntBinImm {
            dst: vec_limit,
            ty: civ.ty,
            op: IntBinOp::And,
            lhs: civ_limit,
            imm: mask_val,
        },
        Inst::IntBinImm {
            dst: vec_trips,
            ty: civ.ty,
            op: IntBinOp::LShr,
            lhs: civ_limit,
            imm: step.trailing_zeros() as u64,
        },
    ]);

    // Helper: get or emit `VecSplat` in `vec_pre` for an invariant scalar or constant.
    let mut splat_cache: FxMap<u32, Val> = FxMap::default();
    let mut const_splat_cache: FxMap<u64, Val> = FxMap::default();

    let get_splat_val = |f: &mut SsaFn, splat_cache: &mut FxMap<u32, Val>, v: Val| -> Val {
        if let Some(&sv) = splat_cache.get(&v.0) {
            return sv;
        }
        let sv = f.new_val(Ty::V128);
        f.blocks[vec_pre.index()].insts.push(Inst::VecSplat { dst: sv, elem: vec_elem, src: v });
        splat_cache.insert(v.0, sv);
        sv
    };
    let get_splat_const = |f: &mut SsaFn, const_splat_cache: &mut FxMap<u64, Val>, c: u64| -> Val {
        let masked = c & ety.mask_u64();
        if let Some(&sv) = const_splat_cache.get(&masked) {
            return sv;
        }
        let cv = f.new_val(ety);
        let sv = f.new_val(Ty::V128);
        f.blocks[vec_pre.index()].insts.push(Inst::Const { dst: cv, ty: ety, val: masked });
        f.blocks[vec_pre.index()].insts.push(Inst::VecSplat { dst: sv, elem: vec_elem, src: cv });
        const_splat_cache.insert(masked, sv);
        sv
    };

    // Initialize vector accumulators for reductions in `vec_pre`.
    let zero_vec = if !reds.is_empty() {
        Some(get_splat_const(f, &mut const_splat_cache, 0))
    } else {
        None
    };

    // `vec_body` Phis: countdown trip counter `cnt`, direct stepping slice pointer Phis (`ptr += uf * 16` per iter,
    // eliminating `base + iv * elem_size` and feeding post-index `ldp q, q, [x], #64`), and `uf` independent `vacc` Phis.
    let cnt_vec = f.new_val(civ.ty);
    let cnt_vec_next = f.new_val(civ.ty);
    f.blocks[vec_body.index()].phis.push(Phi {
        dst: cnt_vec,
        ty: civ.ty,
        args: vec![(vec_pre, vec_trips), (vec_body, cnt_vec_next)],
    });

    let orig_body = f.blocks[body_bb.index()].insts.clone();
    let mut ptr_cache: FxMap<u32, Val> = FxMap::default();
    let mut ptr_phis: Vec<(Val, Val)> = Vec::new();
    for &base in load_bases.iter().chain(store_bases.iter()) {
        if !ptr_cache.contains_key(&base.0) {
            let p_phi = f.new_val(Ty::Ptr);
            let p_next = f.new_val(Ty::Ptr);
            f.blocks[vec_body.index()].phis.push(Phi {
                dst: p_phi,
                ty: Ty::Ptr,
                args: vec![(vec_pre, base), (vec_body, p_next)],
            });
            ptr_cache.insert(base.0, p_phi);
            ptr_phis.push((p_phi, p_next));
        }
    }

    let mut vacc_phis: Vec<Vec<(Val, Val)>> = Vec::with_capacity(reds.len());
    for _ in &reds {
        let mut lanes_acc = Vec::with_capacity(uf as usize);
        for _ in 0..uf {
            let vp = f.new_val(Ty::V128);
            let vn = f.new_val(Ty::V128);
            f.blocks[vec_body.index()].phis.push(Phi {
                dst: vp,
                ty: Ty::V128,
                args: vec![(vec_pre, zero_vec.unwrap()), (vec_body, vn)],
            });
            lanes_acc.push((vp, vn));
        }
        vacc_phis.push(lanes_acc);
    }

    // For pure-read loops (`store_bases.is_empty() && uf > 1`), emit all `uf` `VecLoad`s consecutively so
    // `peep_a64.rs` fuses `[p, #0]` + `[p, #16]` and `[p, #32]` + `[p, #48]` into `ldp q, q`!
    let mut preloaded: Vec<FxMap<u32, Val>> = vec![FxMap::default(); uf as usize];
    if store_bases.is_empty() && uf > 1 {
        for inst in &orig_body {
            if let Inst::LoadIdx { dst, base, .. } = *inst {
                let p = ptr_cache[&base.0];
                for (u, slot_map) in preloaded.iter_mut().enumerate() {
                    let vd = f.new_val(Ty::V128);
                    f.blocks[vec_body.index()].insts.push(Inst::VecLoad { dst: vd, ptr: p, off: (u as i32) * 16 });
                    slot_map.insert(dst.0, vd);
                }
            }
        }
    }

    let get_vec_operand = |f: &mut SsaFn,
                           vmap: &FxMap<u32, Val>,
                           splat_cache: &mut FxMap<u32, Val>,
                           const_splat_cache: &mut FxMap<u64, Val>,
                           scalar_consts: &FxMap<u32, u64>,
                           v: Val|
     -> Val {
        if let Some(&vv) = vmap.get(&v.0) {
            vv
        } else if let Some(&c) = scalar_consts.get(&v.0) {
            get_splat_const(f, const_splat_cache, c)
        } else if let Some(c) = find_const_val(f, v) {
            get_splat_const(f, const_splat_cache, c)
        } else {
            get_splat_val(f, splat_cache, v)
        }
    };

    let emit_vec_cmp = |f: &mut SsaFn, op: ICmpOp, vl: Val, vr: Val| -> (Val, bool) {
        let dst = f.new_val(Ty::V128);
        let (vop, a, b, inv) = match op {
            ICmpOp::Eq => (VecBinOp::CmEq, vl, vr, false),
            ICmpOp::Ne => (VecBinOp::CmEq, vl, vr, true),
            ICmpOp::SGt => (VecBinOp::CmGtS, vl, vr, false),
            ICmpOp::SLt => (VecBinOp::CmLtS, vl, vr, false),
            ICmpOp::SLe => (VecBinOp::CmGtS, vl, vr, true),
            ICmpOp::SGe => (VecBinOp::CmLtS, vl, vr, true),
            ICmpOp::UGt => (VecBinOp::CmGtU, vl, vr, false),
            ICmpOp::ULt => (VecBinOp::CmGtU, vr, vl, false),
            ICmpOp::ULe => (VecBinOp::CmGtU, vl, vr, true),
            ICmpOp::UGe => (VecBinOp::CmGtU, vr, vl, true),
        };
        f.blocks[vec_body.index()].insts.push(Inst::VecBin { dst, elem: vec_elem, op: vop, lhs: a, rhs: b });
        (dst, inv)
    };

    // Emit all `uf` unrolled NEON lanes INTERLEAVED by operation stage (`4×VecLoad -> 4×op_0 -> 4×op_1 -> ... -> 4×accum`)
    // instead of serial `lane0 -> lane1 -> lane2 -> lane3`, saturating Apple Silicon's 4-wide NEON execution pipes
    // with zero false register-reuse serialization (`v6`/`v7` WAR/WAW) and pairing `VecStore`s into `stp q, q`!
    let uf_usize = uf as usize;
    let mut vmaps: Vec<FxMap<u32, Val>> = vec![FxMap::default(); uf_usize];
    let mut cmp_inverted: Vec<FxSet<u32>> = vec![FxSet::default(); uf_usize];
    // Defer single-purpose `ICmp`/`ICmpImm`/`FCmp` instructions until their `Select` consumer so:
    // 1) `abs`/`min`/`max` selects emit zero dead compares, and
    // 2) `VecBsl` pairs `(cmp[u], bsl[u])` tightly per lane `u` (keeping only 1 live mask vector at a time —
    //    eliminating XMM spills on 16-reg x86_64 SSE4.1 AND cutting live-range pressure on ARM64 NEON!).
    let mut non_select_uses: FxSet<u32> = FxSet::default();
    for inst in &orig_body {
        if let Inst::Select { tval, fval, .. } = *inst {
            non_select_uses.insert(tval.0);
            non_select_uses.insert(fval.0);
        } else {
            inst.for_each_use(|v| {
                non_select_uses.insert(v.0);
            });
        }
    }
    let mut pending_cmp: FxMap<u32, Inst> = FxMap::default();

    for inst in &orig_body {
        if let Some(d) = inst.dst()
            && (d == civ.next || red_nexts.contains(&d.0))
        {
            continue;
        }
        match *inst {
            Inst::Const { .. } => {}
            Inst::Copy { dst, src, .. } => {
                for vmap in &mut vmaps {
                    let vv = get_vec_operand(f, vmap, &mut splat_cache, &mut const_splat_cache, &scalar_consts, src);
                    vmap.insert(dst.0, vv);
                }
            }
            Inst::LoadIdx { dst, base, .. } => {
                let p = ptr_cache[&base.0];
                for u in 0..uf_usize {
                    if let Some(&vd) = preloaded[u].get(&dst.0) {
                        vmaps[u].insert(dst.0, vd);
                    } else {
                        let vd = f.new_val(Ty::V128);
                        f.blocks[vec_body.index()].insts.push(Inst::VecLoad { dst: vd, ptr: p, off: (u as i32) * 16 });
                        vmaps[u].insert(dst.0, vd);
                    }
                }
            }
            Inst::StoreIdx { base, val, .. } => {
                let p = ptr_cache[&base.0];
                for u in 0..uf_usize {
                    let vv = get_vec_operand(f, &vmaps[u], &mut splat_cache, &mut const_splat_cache, &scalar_consts, val);
                    f.blocks[vec_body.index()].insts.push(Inst::VecStore { ptr: p, off: (u as i32) * 16, val: vv });
                }
            }
            Inst::IntBin { dst, op, lhs, rhs, .. } => {
                let vop = match op {
                    IntBinOp::Add => VecBinOp::Add,
                    IntBinOp::Sub => VecBinOp::Sub,
                    IntBinOp::Mul => VecBinOp::Mul,
                    IntBinOp::And => VecBinOp::And,
                    IntBinOp::Or => VecBinOp::Or,
                    IntBinOp::Xor => VecBinOp::Xor,
                    _ => unreachable!(),
                };
                for vmap in &mut vmaps {
                    let vl = get_vec_operand(f, vmap, &mut splat_cache, &mut const_splat_cache, &scalar_consts, lhs);
                    let vr = get_vec_operand(f, vmap, &mut splat_cache, &mut const_splat_cache, &scalar_consts, rhs);
                    let vd = f.new_val(Ty::V128);
                    f.blocks[vec_body.index()].insts.push(Inst::VecBin { dst: vd, elem: vec_elem, op: vop, lhs: vl, rhs: vr });
                    vmap.insert(dst.0, vd);
                }
            }
            Inst::IntBinImm { dst, op, lhs, imm, .. } => {
                for vmap in &mut vmaps {
                    let vl = get_vec_operand(f, vmap, &mut splat_cache, &mut const_splat_cache, &scalar_consts, lhs);
                    let vd = f.new_val(Ty::V128);
                    match op {
                        IntBinOp::Shl => f.blocks[vec_body.index()].insts.push(Inst::VecUn {
                            dst: vd,
                            elem: vec_elem,
                            op: VecUnOp::ShlImm(imm as u8),
                            src: vl,
                        }),
                        IntBinOp::AShr => f.blocks[vec_body.index()].insts.push(Inst::VecUn {
                            dst: vd,
                            elem: vec_elem,
                            op: VecUnOp::SShrImm(imm as u8),
                            src: vl,
                        }),
                        IntBinOp::LShr => f.blocks[vec_body.index()].insts.push(Inst::VecUn {
                            dst: vd,
                            elem: vec_elem,
                            op: VecUnOp::UShrImm(imm as u8),
                            src: vl,
                        }),
                        _ => {
                            let vr = get_splat_const(f, &mut const_splat_cache, imm);
                            let vop = match op {
                                IntBinOp::Add => VecBinOp::Add,
                                IntBinOp::Sub => VecBinOp::Sub,
                                IntBinOp::Mul => VecBinOp::Mul,
                                IntBinOp::And => VecBinOp::And,
                                IntBinOp::Or => VecBinOp::Or,
                                IntBinOp::Xor => VecBinOp::Xor,
                                _ => unreachable!(),
                            };
                            f.blocks[vec_body.index()].insts.push(Inst::VecBin { dst: vd, elem: vec_elem, op: vop, lhs: vl, rhs: vr });
                        }
                    }
                    vmap.insert(dst.0, vd);
                }
            }
            Inst::IntUn { dst, op, src, .. } => {
                let vop = match op {
                    IntUnOp::Neg => VecUnOp::Neg,
                    IntUnOp::Not => VecUnOp::Not,
                    _ => unreachable!(),
                };
                for vmap in &mut vmaps {
                    let vs = get_vec_operand(f, vmap, &mut splat_cache, &mut const_splat_cache, &scalar_consts, src);
                    let vd = f.new_val(Ty::V128);
                    f.blocks[vec_body.index()].insts.push(Inst::VecUn { dst: vd, elem: vec_elem, op: vop, src: vs });
                    vmap.insert(dst.0, vd);
                }
            }
            Inst::FltBin { dst, op, lhs, rhs, .. } => {
                let vop = match op {
                    crate::ir::FltBinOp::FAdd => VecBinOp::FAdd,
                    crate::ir::FltBinOp::FSub => VecBinOp::FSub,
                    crate::ir::FltBinOp::FMul => VecBinOp::FMul,
                    crate::ir::FltBinOp::FDiv => VecBinOp::FDiv,
                };
                for vmap in &mut vmaps {
                    let vl = get_vec_operand(f, vmap, &mut splat_cache, &mut const_splat_cache, &scalar_consts, lhs);
                    let vr = get_vec_operand(f, vmap, &mut splat_cache, &mut const_splat_cache, &scalar_consts, rhs);
                    let vd = f.new_val(Ty::V128);
                    f.blocks[vec_body.index()].insts.push(Inst::VecBin { dst: vd, elem: vec_elem, op: vop, lhs: vl, rhs: vr });
                    vmap.insert(dst.0, vd);
                }
            }
            Inst::FltUn { dst, op: crate::ir::FltUnOp::FNeg, src, .. } => {
                for vmap in &mut vmaps {
                    let vs = get_vec_operand(f, vmap, &mut splat_cache, &mut const_splat_cache, &scalar_consts, src);
                    let vd = f.new_val(Ty::V128);
                    f.blocks[vec_body.index()].insts.push(Inst::VecUn { dst: vd, elem: vec_elem, op: VecUnOp::Neg, src: vs });
                    vmap.insert(dst.0, vd);
                }
            }
            Inst::MAdd { dst, lhs, rhs, acc, is_sub, .. } => {
                let (mul_op, acc_op) = if ety.is_float() {
                    (VecBinOp::FMul, if is_sub { VecBinOp::FSub } else { VecBinOp::FAdd })
                } else {
                    (VecBinOp::Mul, if is_sub { VecBinOp::Sub } else { VecBinOp::Add })
                };
                let mut prods = Vec::with_capacity(uf_usize);
                for vmap in &vmaps {
                    let vl = get_vec_operand(f, vmap, &mut splat_cache, &mut const_splat_cache, &scalar_consts, lhs);
                    let vr = get_vec_operand(f, vmap, &mut splat_cache, &mut const_splat_cache, &scalar_consts, rhs);
                    let prod = f.new_val(Ty::V128);
                    f.blocks[vec_body.index()].insts.push(Inst::VecBin { dst: prod, elem: vec_elem, op: mul_op, lhs: vl, rhs: vr });
                    prods.push(prod);
                }
                for u in 0..uf_usize {
                    let va = get_vec_operand(f, &vmaps[u], &mut splat_cache, &mut const_splat_cache, &scalar_consts, acc);
                    let vd = f.new_val(Ty::V128);
                    f.blocks[vec_body.index()].insts.push(Inst::VecBin { dst: vd, elem: vec_elem, op: acc_op, lhs: va, rhs: prods[u] });
                    vmaps[u].insert(dst.0, vd);
                }
            }
            Inst::ICmp { dst, op, lhs, rhs, .. } => {
                if !non_select_uses.contains(&dst.0) {
                    pending_cmp.insert(dst.0, inst.clone());
                } else {
                    for u in 0..uf_usize {
                        let vl = get_vec_operand(f, &vmaps[u], &mut splat_cache, &mut const_splat_cache, &scalar_consts, lhs);
                        let vr = get_vec_operand(f, &vmaps[u], &mut splat_cache, &mut const_splat_cache, &scalar_consts, rhs);
                        let (vm, inv) = emit_vec_cmp(f, op, vl, vr);
                        vmaps[u].insert(dst.0, vm);
                        if inv {
                            cmp_inverted[u].insert(dst.0);
                        }
                    }
                }
            }
            Inst::ICmpImm { dst, op, lhs, imm, .. } => {
                if !non_select_uses.contains(&dst.0) {
                    pending_cmp.insert(dst.0, inst.clone());
                } else {
                    let vr = get_splat_const(f, &mut const_splat_cache, imm);
                    for u in 0..uf_usize {
                        let vl = get_vec_operand(f, &vmaps[u], &mut splat_cache, &mut const_splat_cache, &scalar_consts, lhs);
                        let (vm, inv) = emit_vec_cmp(f, op, vl, vr);
                        vmaps[u].insert(dst.0, vm);
                        if inv {
                            cmp_inverted[u].insert(dst.0);
                        }
                    }
                }
            }
            Inst::FCmp { dst, op, lhs, rhs, .. } => {
                if !non_select_uses.contains(&dst.0) {
                    pending_cmp.insert(dst.0, inst.clone());
                } else {
                    let (vop, inv) = match op {
                        crate::ir::FCmpOp::Eq => (VecBinOp::CmEq, false),
                        crate::ir::FCmpOp::Ne => (VecBinOp::CmEq, true),
                        crate::ir::FCmpOp::Gt => (VecBinOp::CmGtS, false),
                        crate::ir::FCmpOp::Lt => (VecBinOp::CmLtS, false),
                        _ => unreachable!(),
                    };
                    for u in 0..uf_usize {
                        let vl = get_vec_operand(f, &vmaps[u], &mut splat_cache, &mut const_splat_cache, &scalar_consts, lhs);
                        let vr = get_vec_operand(f, &vmaps[u], &mut splat_cache, &mut const_splat_cache, &scalar_consts, rhs);
                        let vd = f.new_val(Ty::V128);
                        f.blocks[vec_body.index()].insts.push(Inst::VecBin { dst: vd, elem: vec_elem, op: vop, lhs: vl, rhs: vr });
                        vmaps[u].insert(dst.0, vd);
                        if inv {
                            cmp_inverted[u].insert(dst.0);
                        }
                    }
                }
            }
            Inst::Select { dst, cond, tval, fval, .. } => {
                // Recognize `abs(x)` (`x < 0 ? -x : x` or `x >= 0 ? x : -x`) -> single ARM64 NEON `abs.4s`/`abs.2d`!
                let abs_src = if matches!(vec_elem, VecElem::I32 | VecElem::I64) {
                    icmp_info.get(&cond.0).and_then(|&cs| {
                        let is_zero = |v: Val| {
                            scalar_consts.get(&v.0).copied().or_else(|| find_const_val(f, v)) == Some(0)
                        };
                        let (op, x) = match cs {
                            CmpSrc::Imm(op, a, imm) if (imm & ety.mask_u64()) == 0 => (op, a),
                            CmpSrc::Reg(op, a, b) if is_zero(b) => (op, a),
                            CmpSrc::Reg(op, a, b) if is_zero(a) => (op.swap(), b),
                            _ => return None,
                        };
                        match op {
                            ICmpOp::SLt | ICmpOp::SLe
                                if fval == x && neg_src.get(&tval.0).copied() == Some(x) =>
                            {
                                Some(x)
                            }
                            ICmpOp::SGt | ICmpOp::SGe
                                if tval == x && neg_src.get(&fval.0).copied() == Some(x) =>
                            {
                                Some(x)
                            }
                            _ => None,
                        }
                    })
                } else {
                    None
                };
                // On `I32`, recognize `min`/`max` (`x < y ? x : y`, `x < c ? c : x`, etc.) -> single ARM64 NEON
                // `smin.4s` / `smax.4s` / `umin.4s` / `umax.4s` instruction!
                let minmax_op = if abs_src.is_none() && vec_elem == VecElem::I32 {
                    icmp_info.get(&cond.0).and_then(|&cs| {
                        let matches_minmax = |op: ICmpOp, a_is_t: bool| -> Option<VecBinOp> {
                            match (op, a_is_t) {
                                (ICmpOp::SLt | ICmpOp::SLe, true) | (ICmpOp::SGt | ICmpOp::SGe, false) => Some(VecBinOp::MinS),
                                (ICmpOp::SLt | ICmpOp::SLe, false) | (ICmpOp::SGt | ICmpOp::SGe, true) => Some(VecBinOp::MaxS),
                                (ICmpOp::ULt | ICmpOp::ULe, true) | (ICmpOp::UGt | ICmpOp::UGe, false) => Some(VecBinOp::MinU),
                                (ICmpOp::ULt | ICmpOp::ULe, false) | (ICmpOp::UGt | ICmpOp::UGe, true) => Some(VecBinOp::MaxU),
                                _ => None,
                            }
                        };
                        match cs {
                            CmpSrc::Reg(op, a, b) => {
                                if tval == a && fval == b {
                                    matches_minmax(op, true)
                                } else if tval == b && fval == a {
                                    matches_minmax(op, false)
                                } else {
                                    None
                                }
                            }
                            CmpSrc::Imm(op, a, imm) => {
                                let t_const = scalar_consts.get(&tval.0).copied().or_else(|| find_const_val(f, tval));
                                let f_const = scalar_consts.get(&fval.0).copied().or_else(|| find_const_val(f, fval));
                                let mask = ety.mask_u64();
                                if tval == a && f_const.is_some_and(|c| (c & mask) == (imm & mask)) {
                                    matches_minmax(op, true)
                                } else if fval == a && t_const.is_some_and(|c| (c & mask) == (imm & mask)) {
                                    matches_minmax(op, false)
                                } else {
                                    None
                                }
                            }
                        }
                    })
                } else {
                    None
                };
                for u in 0..uf_usize {
                    let vd = f.new_val(Ty::V128);
                    if let Some(ax) = abs_src {
                        let vx = get_vec_operand(f, &vmaps[u], &mut splat_cache, &mut const_splat_cache, &scalar_consts, ax);
                        f.blocks[vec_body.index()].insts.push(Inst::VecUn { dst: vd, elem: vec_elem, op: VecUnOp::Abs, src: vx });
                    } else {
                        let vt = get_vec_operand(f, &vmaps[u], &mut splat_cache, &mut const_splat_cache, &scalar_consts, tval);
                        let vf = get_vec_operand(f, &vmaps[u], &mut splat_cache, &mut const_splat_cache, &scalar_consts, fval);
                        if let Some(mm) = minmax_op {
                            f.blocks[vec_body.index()].insts.push(Inst::VecBin { dst: vd, elem: vec_elem, op: mm, lhs: vt, rhs: vf });
                        } else {
                            if !vmaps[u].contains_key(&cond.0)
                                && let Some(cmp_inst) = pending_cmp.get(&cond.0).cloned()
                            {
                                match cmp_inst {
                                    Inst::ICmp { op, lhs, rhs, .. } => {
                                        let vl = get_vec_operand(f, &vmaps[u], &mut splat_cache, &mut const_splat_cache, &scalar_consts, lhs);
                                        let vr = get_vec_operand(f, &vmaps[u], &mut splat_cache, &mut const_splat_cache, &scalar_consts, rhs);
                                        let (vm, inv) = emit_vec_cmp(f, op, vl, vr);
                                        vmaps[u].insert(cond.0, vm);
                                        if inv {
                                            cmp_inverted[u].insert(cond.0);
                                        }
                                    }
                                    Inst::ICmpImm { op, lhs, imm, .. } => {
                                        let vr = get_splat_const(f, &mut const_splat_cache, imm);
                                        let vl = get_vec_operand(f, &vmaps[u], &mut splat_cache, &mut const_splat_cache, &scalar_consts, lhs);
                                        let (vm, inv) = emit_vec_cmp(f, op, vl, vr);
                                        vmaps[u].insert(cond.0, vm);
                                        if inv {
                                            cmp_inverted[u].insert(cond.0);
                                        }
                                    }
                                    Inst::FCmp { op, lhs, rhs, .. } => {
                                        let (vop, inv) = match op {
                                            crate::ir::FCmpOp::Eq => (VecBinOp::CmEq, false),
                                            crate::ir::FCmpOp::Ne => (VecBinOp::CmEq, true),
                                            crate::ir::FCmpOp::Gt => (VecBinOp::CmGtS, false),
                                            crate::ir::FCmpOp::Lt => (VecBinOp::CmLtS, false),
                                            _ => unreachable!(),
                                        };
                                        let vl = get_vec_operand(f, &vmaps[u], &mut splat_cache, &mut const_splat_cache, &scalar_consts, lhs);
                                        let vr = get_vec_operand(f, &vmaps[u], &mut splat_cache, &mut const_splat_cache, &scalar_consts, rhs);
                                        let vm = f.new_val(Ty::V128);
                                        f.blocks[vec_body.index()].insts.push(Inst::VecBin { dst: vm, elem: vec_elem, op: vop, lhs: vl, rhs: vr });
                                        vmaps[u].insert(cond.0, vm);
                                        if inv {
                                            cmp_inverted[u].insert(cond.0);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            let vm = vmaps[u][&cond.0];
                            let (t_arg, f_arg) = if cmp_inverted[u].contains(&cond.0) { (vf, vt) } else { (vt, vf) };
                            f.blocks[vec_body.index()].insts.push(Inst::VecBsl { dst: vd, mask: vm, tval: t_arg, fval: f_arg });
                        }
                    }
                    vmaps[u].insert(dst.0, vd);
                }
            }
            _ => unreachable!(),
        }
    }

    // Emit vector reduction updates interleaved across all `uf` lanes (4×Mul -> 4×Add for MAdd, 4×Add for Add).
    for (ri, r) in reds.iter().enumerate() {
        let mut lane_vals = Vec::with_capacity(uf_usize);
        match r.kind {
            RedKind::Add(v) => {
                for vmap in &vmaps {
                    lane_vals.push(get_vec_operand(f, vmap, &mut splat_cache, &mut const_splat_cache, &scalar_consts, v));
                }
            }
            RedKind::MAdd(a, b) => {
                for vmap in &vmaps {
                    let va = get_vec_operand(f, vmap, &mut splat_cache, &mut const_splat_cache, &scalar_consts, a);
                    let vb = get_vec_operand(f, vmap, &mut splat_cache, &mut const_splat_cache, &scalar_consts, b);
                    let prod = f.new_val(Ty::V128);
                    f.blocks[vec_body.index()].insts.push(Inst::VecBin {
                        dst: prod,
                        elem: vec_elem,
                        op: VecBinOp::Mul,
                        lhs: va,
                        rhs: vb,
                    });
                    lane_vals.push(prod);
                }
            }
        }
        for u in 0..uf_usize {
            let (vp, vn) = vacc_phis[ri][u];
            f.blocks[vec_body.index()].insts.push(Inst::VecBin {
                dst: vn,
                elem: vec_elem,
                op: VecBinOp::Add,
                lhs: vp,
                rhs: lane_vals[u],
            });
        }
    }

    // Step each slice pointer directly by `stride_bytes = uf * 16`, decrement `cnt_vec -= 1`, and loop while `cnt != 0`.
    let stride_bytes = uf * 16;
    for &(p_phi, p_next) in &ptr_phis {
        f.blocks[vec_body.index()].insts.push(Inst::IntBinImm {
            dst: p_next,
            ty: Ty::Ptr,
            op: IntBinOp::Add,
            lhs: p_phi,
            imm: stride_bytes,
        });
    }
    f.blocks[vec_body.index()].insts.push(Inst::IntBinImm {
        dst: cnt_vec_next,
        ty: civ.ty,
        op: IntBinOp::Sub,
        lhs: cnt_vec,
        imm: 1,
    });
    f.blocks[vec_body.index()].term = Terminator::BrICmpImm {
        ty: civ.ty,
        op: ICmpOp::Ne,
        lhs: cnt_vec_next,
        imm: 0,
        then_bb: vec_body,
        else_bb: vec_exit,
    };

    f.blocks[vec_pre.index()].term = Terminator::Jump(vec_body);

    // `vec_exit`: tree-combine `vacc[0..uf]`, horizontally reduce into scalar + add to `r.init`, then jump to `lp.header` for tail!
    let mut red_after: FxMap<u32, Val> = FxMap::default();
    for (ri, r) in reds.iter().enumerate() {
        let mut cur_vecs: Vec<Val> = vacc_phis[ri].iter().map(|&(_, vn)| vn).collect();
        while cur_vecs.len() > 1 {
            let mut next_vecs = Vec::with_capacity(cur_vecs.len().div_ceil(2));
            let mut idx = 0;
            while idx + 1 < cur_vecs.len() {
                let s = f.new_val(Ty::V128);
                f.blocks[vec_exit.index()].insts.push(Inst::VecBin {
                    dst: s,
                    elem: vec_elem,
                    op: VecBinOp::Add,
                    lhs: cur_vecs[idx],
                    rhs: cur_vecs[idx + 1],
                });
                next_vecs.push(s);
                idx += 2;
            }
            if idx < cur_vecs.len() {
                next_vecs.push(cur_vecs[idx]);
            }
            cur_vecs = next_vecs;
        }
        let combined = cur_vecs[0];
        let sum = f.new_val(ety);
        let merged = f.new_val(ety);
        f.blocks[vec_exit.index()].insts.push(Inst::VecReduceAdd { dst: sum, dst_ty: ety, elem: vec_elem, vec: combined });
        f.blocks[vec_exit.index()].insts.push(Inst::IntBin { dst: merged, ty: ety, op: IntBinOp::Add, lhs: r.init, rhs: sum });
        red_after.insert(r.phi_dst.0, merged);
    }
    f.blocks[vec_exit.index()].term = Terminator::Jump(lp.header);

    // Wire `lp.header` Phis to accept incoming edges from ALL guard blocks (which branch to `lp.header` on bypass)
    // AND from `vec_exit` (`iv_vec_next` + `red_after`)!
    let bypass_preds: Vec<BlockId> = {
        let all_preds = f.preds();
        all_preds[lp.header.index()]
            .iter()
            .copied()
            .filter(|&p| p != body_bb && p != vec_exit)
            .collect()
    };
    for phi in &mut f.blocks[lp.header.index()].phis {
        let orig_init = phi.args.iter().find(|&&(p, _)| p == pre).map(|&(_, v)| v).unwrap();
        let latch_val = phi.args.iter().find(|&&(p, _)| p == body_bb).map(|&(_, v)| v).unwrap();
        phi.args.clear();
        for &bp in &bypass_preds {
            phi.args.push((bp, orig_init));
        }
        if phi.dst == civ.iv {
            phi.args.push((vec_exit, vec_limit));
        } else if let Some(&rv) = red_after.get(&phi.dst.0) {
            phi.args.push((vec_exit, rv));
        } else {
            phi.args.push((vec_exit, orig_init));
        }
        phi.args.push((body_bb, latch_val));
    }

    true
}

// ── 5. Induction-Variable Strength Reduction (IVSR) ──────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum InvFactor {
    Val(Val),
    Imm(u64),
}

/// Replaces `Mul(iv, K)` (and `Mul(iv_next, K)`) inside counted loops (`iv = phi(init, iv +/- step)`)
/// with a shadow induction variable `s = phi(init * K, s +/- step * K)`, turning 3-cycle `mul` into 1-cycle `add`/`sub`.
fn run_ivsr(f: &mut SsaFn, loops: &mut [NaturalLoop], skip_headers: &FxSet<u32>) -> bool {
    crate::check::pass(f, "loop_opt.ivsr", |f| run_ivsr_pass(f, loops, skip_headers))
}

fn run_ivsr_pass(f: &mut SsaFn, loops: &mut [NaturalLoop], skip_headers: &FxSet<u32>) -> bool {
    const MAX_SHADOW_IVS_PER_LOOP: usize = 4;
    let mut any_changed = false;

    for idx in 0..loops.len() {
        let hdr = loops[idx].header;
        if skip_headers.contains(&hdr.0) || loops[idx].latches.len() != 1 {
            continue;
        }
        let latch = loops[idx].latches[0];
        let dom = DomTree::compute(f);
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

    any_changed
}

// ── 6. Scalar Loop Unrolling (`2x`/`4x` at `-O3`, count-up & count-down + split accumulators) ────────────

#[derive(Clone, Copy)]
struct UnrollIv {
    iv: Val,
    ty: Ty,
    init: Val,
    limit: Option<Val>,
    limit_imm: Option<u64>,
    is_down: bool,
    body_entry: BlockId,
}

/// Identifies a unit-step counted IV suitable for scalar unrolling:
/// - count-up (`iv += 1` while `iv <u limit` or `iv != limit`), OR
/// - count-down (`iv -= 1` while `iv >u limit` or `iv != limit`, e.g. TCE'd `tco_collatz_sum`!).
fn find_unroll_iv(f: &SsaFn, lp: &NaturalLoop) -> Option<UnrollIv> {
    if lp.latches.len() != 1 || lp.body.len() != 2 {
        return None;
    }
    let latch = lp.latches[0];
    if latch == lp.header {
        return None;
    }
    let hdr = &f.blocks[lp.header.index()];
    #[derive(Clone, Copy)]
    enum CmpBound {
        Val(Val),
        Imm(u64),
    }
    let (ty, op, lhs, rhs, then_bb, else_bb) = match hdr.term {
        Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
            (ty, op, lhs, CmpBound::Val(rhs), then_bb, else_bb)
        }
        Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
            (ty, op, lhs, CmpBound::Imm(imm), then_bb, else_bb)
        }
        Terminator::BrIf { cond, then_bb, else_bb } => {
            let cmp = hdr.insts.iter().rev().find_map(|i| match *i {
                Inst::ICmp { dst, ty, op, lhs, rhs } if dst == cond => Some((ty, op, lhs, CmpBound::Val(rhs))),
                Inst::ICmpImm { dst, ty, op, lhs, imm } if dst == cond => Some((ty, op, lhs, CmpBound::Imm(imm))),
                _ => None,
            })?;
            (cmp.0, cmp.1, cmp.2, cmp.3, then_bb, else_bb)
        }
        _ => return None,
    };
    if !matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) {
        return None;
    }

    let (cond_op, body_entry) = if then_bb == latch && !lp.body.contains(&else_bb.0) {
        (op, then_bb)
    } else if else_bb == latch && !lp.body.contains(&then_bb.0) {
        (op.invert(), else_bb)
    } else {
        return None;
    };

    // Determine candidate `(iv, bound, expected_dir)` where `expected_dir` is `Some(false)` for up,
    // `Some(true)` for down, or `None` (either direction for `Ne`!).
    let mut cands: Vec<(Val, CmpBound, Option<bool>)> = Vec::new();
    match (cond_op, rhs) {
        (ICmpOp::ULt, b) => cands.push((lhs, b, Some(false))),
        (ICmpOp::UGt, CmpBound::Val(rv)) => {
            cands.push((rv, CmpBound::Val(lhs), Some(false)));
            cands.push((lhs, CmpBound::Val(rv), Some(true)));
        }
        (ICmpOp::UGt, CmpBound::Imm(c)) => cands.push((lhs, CmpBound::Imm(c), Some(true))),
        (ICmpOp::Ne, CmpBound::Val(rv)) => {
            cands.push((lhs, CmpBound::Val(rv), None));
            cands.push((rv, CmpBound::Val(lhs), None));
        }
        (ICmpOp::Ne, CmpBound::Imm(c)) => cands.push((lhs, CmpBound::Imm(c), None)),
        _ => return None,
    }

    let mask = ty.mask_u64();
    let neg_one = u64::MAX & mask;

    for (iv_val, bound, dir_hint) in cands {
        // Verify `bound` (if SSA `Val`) is not defined in `lp.body`.
        let (limit, limit_imm) = match bound {
            CmpBound::Val(lv) => {
                let mut defined_inside = false;
                for &bi in &lp.body {
                    for phi in &f.blocks[bi as usize].phis {
                        if phi.dst == lv {
                            defined_inside = true;
                        }
                    }
                    for inst in &f.blocks[bi as usize].insts {
                        inst.for_each_def(|d| defined_inside |= d == lv);
                    }
                }
                if defined_inside {
                    continue;
                }
                (Some(lv), None)
            }
            CmpBound::Imm(c) => (None, Some(c & mask)),
        };

        let Some(phi) = hdr.phis.iter().find(|p| p.dst == iv_val && p.ty == ty && p.args.len() == 2) else {
            continue;
        };
        let (init, next) = if phi.args[0].0 == latch && !lp.body.contains(&phi.args[1].0.0) {
            (phi.args[1].1, phi.args[0].1)
        } else if phi.args[1].0 == latch && !lp.body.contains(&phi.args[0].0.0) {
            (phi.args[0].1, phi.args[1].1)
        } else {
            continue;
        };

        let mut step_dir: Option<bool> = None;
        for inst in &f.blocks[body_entry.index()].insts {
            if let Inst::IntBinImm { dst, ty: ity, op, lhs: a, imm } = *inst
                && dst == next
                && ity == ty
                && a == iv_val
            {
                let m = imm & mask;
                match op {
                    IntBinOp::Add if m == 1 => step_dir = Some(false),
                    IntBinOp::Sub if m == 1 => step_dir = Some(true),
                    IntBinOp::Add if m == neg_one => step_dir = Some(true),
                    _ => {}
                }
            }
        }
        let Some(is_down) = step_dir else { continue };
        if let Some(expected) = dir_hint
            && expected != is_down
        {
            continue;
        }
        return Some(UnrollIv { iv: iv_val, ty, init, limit, limit_imm, is_down, body_entry });
    }
    None
}

fn try_unroll_loop(f: &mut SsaFn, lp: &NaturalLoop) -> bool {
    crate::check::pass(f, "loop_opt.unroll", |f| try_unroll_loop_pass(f, lp))
}

fn try_unroll_loop_pass(f: &mut SsaFn, lp: &NaturalLoop) -> bool {
    let Some(uiv) = find_unroll_iv(f, lp) else { return false };
    let body_bb = uiv.body_entry;
    if !f.blocks[body_bb.index()].phis.is_empty()
        || !matches!(f.blocks[body_bb.index()].term, Terminator::Jump(t) if t == lp.header)
    {
        return false;
    }
    if f.blocks[lp.header.index()]
        .insts
        .iter()
        .any(|i| i.has_side_effects() || i.may_read_mem() || i.may_write_mem())
        || hdr_insts_escape(f, lp.header)
    {
        return false;
    }
    let body_insts = &f.blocks[body_bb.index()].insts;
    if body_insts.is_empty() || body_insts.len() > 24 {
        return false;
    }
    // Skip calls, atomics, or already-vectorized loops.
    if body_insts.iter().any(|i| {
        matches!(
            i,
            Inst::Call(_)
                | Inst::AtomicLoad { .. }
                | Inst::AtomicStore { .. }
                | Inst::AtomicRmw { .. }
                | Inst::AtomicCas { .. }
                | Inst::Fence { .. }
                | Inst::VecLoad { .. }
                | Inst::VecStore { .. }
                | Inst::VecBin { .. }
        )
    }) {
        return false;
    }

    // Ensure every header Phi has exactly 2 args `(pre_outside, body_bb)`.
    if f.blocks[lp.header.index()].phis.iter().any(|p| p.args.len() != 2) {
        return false;
    }
    // Ensure no value defined in `body_bb` is used outside `lp.body` (except via header Phis, which are handled).
    let mut body_defs: FxSet<u32> = FxSet::default();
    for inst in body_insts {
        inst.for_each_def(|d| {
            body_defs.insert(d.0);
        });
    }
    for (bi, b) in f.blocks.iter().enumerate() {
        if lp.body.contains(&(bi as u32)) {
            continue;
        }
        let mut escapes = false;
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                if body_defs.contains(&v.0) {
                    escapes = true;
                }
            }
        }
        for inst in &b.insts {
            inst.for_each_use(|v| {
                if body_defs.contains(&v.0) {
                    escapes = true;
                }
            });
        }
        b.term.for_each_use(|v| {
            if body_defs.contains(&v.0) {
                escapes = true;
            }
        });
        if escapes {
            return false;
        }
    }

    // Analyze header Phis for:
    //  1) Associative integer reduction accumulators (`Add`/`Xor`/`Or`/`And`) that can be split into `k`
    //     independent accumulators for 4x Apple Silicon ILP!
    //  2) Linear affine IVs (`phi_next = IntBinImm(Add/Sub, phi, small_step)`) that can step in parallel
    //     at depth 1 (`uphi +/- u*step`) instead of a 4-deep serial chain!
    #[derive(Clone, Copy)]
    struct SplitRed {
        phi_idx: usize,
        op: IntBinOp,
        ty: Ty,
        ident: u64,
    }
    #[derive(Clone, Copy)]
    struct AffineStep {
        phi_idx: usize,
        op: IntBinOp,
        step: u64,
    }

    let hdr_phis_scan = &f.blocks[lp.header.index()].phis;
    let iv_pidx_scan = hdr_phis_scan.iter().position(|p| p.dst == uiv.iv).unwrap();
    let iv_latch_scan = {
        let p = &hdr_phis_scan[iv_pidx_scan];
        if p.args[0].0 == body_bb { p.args[0].1 } else { p.args[1].1 }
    };
    let mut iv_body_uses = 0usize;
    let mut iv_latch_body_uses = 0usize;
    for inst in body_insts {
        inst.for_each_use(|u| {
            if u == uiv.iv {
                iv_body_uses += 1;
            }
            if u == iv_latch_scan {
                iv_latch_body_uses += 1;
            }
        });
    }
    // Another phi of the header may take a value over from phi `p`: the one before or after this iteration's step
    // (`last = i; i += 1`). It has to be right in every copy then, and a countdown or a part of a sum is not.
    let taken_over = |p: usize| {
        let (phi, from_body) = (&hdr_phis_scan[p], |q: &Phi| q.args.iter().find(|a| a.0 == body_bb).map(|a| a.1));
        let next = from_body(phi);
        let others = hdr_phis_scan.iter().enumerate().filter(|&(q, _)| q != p);
        others.filter_map(|(_, q)| from_body(q)).any(|v| v == phi.dst || Some(v) == next)
    };
    let iv_unused_in_body = iv_body_uses == 1 && iv_latch_body_uses == 0 && !taken_over(iv_pidx_scan);

    let mut split_reds: Vec<SplitRed> = Vec::new();
    let mut affine_steps: Vec<AffineStep> = Vec::new();
    let mut split_phi_set: FxSet<usize> = FxSet::default();
    let mut affine_phi_set: FxSet<usize> = FxSet::default();

    for (pidx, phi) in hdr_phis_scan.iter().enumerate() {
        if iv_unused_in_body && pidx == iv_pidx_scan {
            continue;
        }
        let latch_v = if phi.args[0].0 == body_bb { phi.args[0].1 } else { phi.args[1].1 };
        // Check affine constant-step IV (`phi_next = phi +/- step`, `step <= 64`).
        let mut is_affine = None;
        for inst in body_insts {
            if let Inst::IntBinImm { dst, ty, op, lhs, imm } = *inst
                && dst == latch_v
                && ty == phi.ty
                && lhs == phi.dst
                && matches!(op, IntBinOp::Add | IntBinOp::Sub)
            {
                let m = imm & ty.mask_u64();
                let neg = m.wrapping_neg() & ty.mask_u64();
                if m >= 1 && m <= 64 {
                    is_affine = Some((op, m));
                } else if op == IntBinOp::Add && neg >= 1 && neg <= 64 {
                    is_affine = Some((IntBinOp::Sub, neg));
                }
            }
        }
        if let Some((op, step)) = is_affine {
            affine_steps.push(AffineStep { phi_idx: pidx, op, step });
            affine_phi_set.insert(pidx);
            continue;
        }
        // Check split-able associative reduction (`phi != uiv.iv`, `Add`/`Xor`/`Or`/`And`, <= 2 split reductions).
        if phi.dst == uiv.iv
            || split_reds.len() >= 2
            || !matches!(phi.ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64)
        {
            continue;
        }
        let mut phi_use_cnt = 0usize;
        let mut latch_use_cnt = 0usize;
        let mut red_op: Option<IntBinOp> = None;
        for inst in body_insts {
            inst.for_each_use(|u| {
                if u == phi.dst {
                    phi_use_cnt += 1;
                }
                if u == latch_v {
                    latch_use_cnt += 1;
                }
            });
            if let Inst::IntBin { dst, ty, op, lhs, rhs } = *inst
                && dst == latch_v
                && ty == phi.ty
                && matches!(op, IntBinOp::Add | IntBinOp::Xor | IntBinOp::Or | IntBinOp::And)
                && ((lhs == phi.dst && rhs != phi.dst) || (rhs == phi.dst && lhs != phi.dst))
            {
                red_op = Some(op);
            }
        }
        if let Some(op) = red_op
            && phi_use_cnt == 1
            && latch_use_cnt == 0
            && !taken_over(pidx)
        {
            let ident = match op {
                IntBinOp::And => phi.ty.mask_u64(),
                _ => 0,
            };
            split_reds.push(SplitRed { phi_idx: pidx, op, ty: phi.ty, ident });
            split_phi_set.insert(pidx);
        }
    }

    let has_mem = body_insts.iter().any(|i| i.may_read_mem() || i.may_write_mem());
    let has_store = body_insts.iter().any(|i| i.may_write_mem());
    let has_fp_math = body_insts.iter().any(|i| {
        matches!(i, Inst::FltBin { .. } | Inst::FltUn { .. } | Inst::FltToInt { .. } | Inst::IntToFlt { .. })
    });
    let known_large_trip = (|| -> Option<bool> {
        let lim = uiv.limit_imm?;
        let mut init_c = None;
        for b in &f.blocks {
            for inst in &b.insts {
                if let Inst::Const { dst, ty, val } = *inst
                    && dst == uiv.init
                {
                    init_c = Some(val & ty.mask_u64());
                    break;
                }
            }
            if init_c.is_some() {
                break;
            }
        }
        let c0 = init_c?;
        let trip = if uiv.is_down { c0.checked_sub(lim)? } else { lim.checked_sub(c0)? };
        Some(trip >= 16)
    })()
    .unwrap_or(false);

    // Gate scalar unrolling to high-ROI compute kernels only (preventing 4x bloat & guard-branch mispredicts
    // on short-trip `1..4`-elem `rustc` slice/pointer/store loops while keeping `compute_bench` 4x-unrolled!):
    //  1. Pure register arithmetic loops (`!has_mem`, e.g. `tco_collatz_sum`, `fxhash_mix`).
    //  2. Read-only associative reduction loops (`!has_store && !split_reds.is_empty()`, e.g. `i64` dot-product).
    //  3. Floating-point math loops (`has_fp_math`, e.g. `matmul` / `nbody`).
    //  4. Known-large constant-trip loops (`trip >= 16`, zero runtime guard overhead).
    if has_mem && (has_store || split_reds.is_empty()) && !has_fp_math && !known_large_trip {
        return false;
    }
    let k: usize = if (!has_mem && body_insts.len() <= 18)
        || (body_insts.len() <= 14 && (!split_reds.is_empty() || has_fp_math || known_large_trip))
    {
        4
    } else {
        2
    };
    let Some(pre) = ensure_preheader(f, lp) else { return false };

    let limit_val = match (uiv.limit, uiv.limit_imm) {
        (Some(lv), _) => lv,
        (None, Some(c)) => {
            let cv = f.new_val(uiv.ty);
            f.blocks[pre.index()].insts.push(Inst::Const { dst: cv, ty: uiv.ty, val: c });
            cv
        }
        (None, None) => return false,
    };

    let unroll_pre = f.new_block();
    let unroll_body = f.new_block();
    let unroll_exit = if split_reds.is_empty() { lp.header } else { f.new_block() };
    let check_trip_bb = f.new_block();

    // Guard 1 (`pre`): check `init <u limit` (count-up) or `init >u limit` (count-down), else bypass to `lp.header`.
    let guard_op = if uiv.is_down { ICmpOp::UGt } else { ICmpOp::ULt };
    f.blocks[pre.index()].term = Terminator::BrICmp {
        ty: uiv.ty,
        op: guard_op,
        lhs: uiv.init,
        rhs: limit_val,
        then_bb: check_trip_bb,
        else_bb: lp.header,
    };

    // Guard 2 (`check_trip_bb`): `trip = (limit - init)` or `(init - limit)`; if `trip >= k`, enter `unroll_pre`.
    let trip = f.new_val(uiv.ty);
    let c_k = f.new_val(uiv.ty);
    let (trip_lhs, trip_rhs) = if uiv.is_down { (uiv.init, limit_val) } else { (limit_val, uiv.init) };
    f.blocks[check_trip_bb.index()].insts.extend([
        Inst::IntBin { dst: trip, ty: uiv.ty, op: IntBinOp::Sub, lhs: trip_lhs, rhs: trip_rhs },
        Inst::Const { dst: c_k, ty: uiv.ty, val: k as u64 },
    ]);
    f.blocks[check_trip_bb.index()].term = Terminator::BrICmp {
        ty: uiv.ty,
        op: ICmpOp::UGe,
        lhs: trip,
        rhs: c_k,
        then_bb: unroll_pre,
        else_bb: lp.header,
    };

    // `unroll_pre`: `rem = trip & (k - 1)`, `u_limit = limit - rem` (up) or `limit + rem` (down),
    // plus `u_trips = trip >> log2(k)` (>= 1) when `uiv.iv` is dead in body and can use a countdown trip counter!
    let rem = f.new_val(uiv.ty);
    let u_limit = f.new_val(uiv.ty);
    let ulim_op = if uiv.is_down { IntBinOp::Add } else { IntBinOp::Sub };
    f.blocks[unroll_pre.index()].insts.extend([
        Inst::IntBinImm { dst: rem, ty: uiv.ty, op: IntBinOp::And, lhs: trip, imm: (k as u64) - 1 },
        // (Plain arithmetic also for a pointer: `Inst::address_step`.)
        Inst::IntBin { dst: u_limit, ty: if uiv.ty == Ty::Ptr { Ty::I64 } else { uiv.ty }, op: ulim_op, lhs: limit_val, rhs: rem },
    ]);
    let u_trips = if iv_unused_in_body {
        let ut = f.new_val(uiv.ty);
        f.blocks[unroll_pre.index()].insts.push(Inst::IntBinImm {
            dst: ut,
            ty: uiv.ty,
            op: IntBinOp::LShr,
            lhs: trip,
            imm: k.trailing_zeros() as u64,
        });
        Some(ut)
    } else {
        None
    };

    // Initialize identity constants for split reduction lanes `1..k` in `unroll_pre`.
    let mut split_ident_vals: FxMap<usize, Val> = FxMap::default();
    for sr in &split_reds {
        let iv_c = f.new_val(sr.ty);
        f.blocks[unroll_pre.index()].insts.push(Inst::Const { dst: iv_c, ty: sr.ty, val: sr.ident });
        split_ident_vals.insert(sr.phi_idx, iv_c);
    }
    f.blocks[unroll_pre.index()].term = Terminator::Jump(unroll_body);

    let hdr_phis = f.blocks[lp.header.index()].phis.clone();
    let orig_body = f.blocks[body_bb.index()].insts.clone();

    // Map each header Phi -> (orig_phi, init_val, latch_val_in_orig_body, unroll_phis_vec).
    // Split reductions have `k` independent Phis; all other Phis have 1 Phi.
    let mut phi_info: Vec<(Val, Val, Val, Vec<Val>)> = Vec::with_capacity(hdr_phis.len());
    for (pidx, phi) in hdr_phis.iter().enumerate() {
        let init_v = phi.args.iter().find(|&&(p, _)| p == pre).unwrap().1;
        let latch_v = phi.args.iter().find(|&&(p, _)| p == body_bb).unwrap().1;
        let uphis = if split_phi_set.contains(&pidx) {
            (0..k).map(|_| f.new_val(phi.ty)).collect()
        } else {
            vec![f.new_val(phi.ty)]
        };
        phi_info.push((phi.dst, init_v, latch_v, uphis));
    }

    // Pre-emit depth-1 parallel values `iv_vals[0..=k]` for every affine constant-step IV!
    let mut affine_vals: FxMap<usize, Vec<Val>> = FxMap::default();
    let mut skip_affine_latch_dsts: FxSet<u32> = FxSet::default();
    if iv_unused_in_body {
        skip_affine_latch_dsts.insert(iv_latch_scan.0);
    }
    for af in &affine_steps {
        let (_, _, latch_v, ref uphis) = phi_info[af.phi_idx];
        let base_phi = uphis[0];
        let ty = hdr_phis[af.phi_idx].ty;
        let mask = ty.mask_u64();
        let mut vals = Vec::with_capacity(k + 1);
        vals.push(base_phi);
        for u in 1..=k {
            let v = f.new_val(ty);
            let imm = (u as u64).wrapping_mul(af.step) & mask;
            f.blocks[unroll_body.index()].insts.push(Inst::IntBinImm {
                dst: v,
                ty,
                op: af.op,
                lhs: base_phi,
                imm,
            });
            vals.push(v);
        }
        affine_vals.insert(af.phi_idx, vals);
        skip_affine_latch_dsts.insert(latch_v.0);
    }

    // Track current value of non-split, non-affine Phis across lanes + per-lane back values for split reductions.
    let mut cur_phi_vals: FxMap<u32, Val> = FxMap::default();
    let mut split_back_vals: FxMap<usize, Vec<Val>> = FxMap::default();
    for (pidx, &(orig, _, _, ref uphis)) in phi_info.iter().enumerate() {
        if split_phi_set.contains(&pidx) {
            split_back_vals.insert(pidx, Vec::with_capacity(k));
        } else if !affine_phi_set.contains(&pidx) {
            cur_phi_vals.insert(orig.0, uphis[0]);
        }
    }

    // Emit `k` copies of `orig_body` into `unroll_body`.
    for lane in 0..k {
        let mut iter_map = cur_phi_vals.clone();
        for &pidx in &affine_phi_set {
            let (orig, _, latch_v, _) = phi_info[pidx];
            iter_map.insert(orig.0, affine_vals[&pidx][lane]);
            iter_map.insert(latch_v.0, affine_vals[&pidx][lane + 1]);
        }
        for &pidx in &split_phi_set {
            let (orig, _, _, ref uphis) = phi_info[pidx];
            iter_map.insert(orig.0, uphis[lane]);
        }
        for inst in &orig_body {
            if let Some(d) = inst.dst()
                && skip_affine_latch_dsts.contains(&d.0)
            {
                continue;
            }
            let mut cloned = inst.clone();
            cloned.remap_uses(|v| {
                if let Some(&nv) = iter_map.get(&v.0) {
                    *v = nv;
                }
            });
            remap_inst_defs(f, &mut cloned, &mut iter_map);
            f.blocks[unroll_body.index()].insts.push(cloned);
        }
        // Record split-reduction lane outputs and advance chained non-split Phis.
        for &pidx in &split_phi_set {
            let (_, _, latch_v, _) = phi_info[pidx];
            let out_v = iter_map.get(&latch_v.0).copied().unwrap_or(latch_v);
            split_back_vals.get_mut(&pidx).unwrap().push(out_v);
        }
        let mut next_phi_vals = FxMap::default();
        for (pidx, &(orig, _, latch_v, _)) in phi_info.iter().enumerate() {
            if !split_phi_set.contains(&pidx) && !affine_phi_set.contains(&pidx) {
                let out_v = iter_map.get(&latch_v.0).copied().unwrap_or(latch_v);
                next_phi_vals.insert(orig.0, out_v);
            }
        }
        cur_phi_vals = next_phi_vals;
    }

    // Finalize `unroll_body` Phis (including `k` independent Phis for each split reduction!).
    let iv_pidx = hdr_phis.iter().position(|p| p.dst == uiv.iv).unwrap();
    let mut final_unroll_vals: Vec<Val> = Vec::with_capacity(phi_info.len());
    let mut countdown_cnt: Option<(Val, Val)> = None;
    for (pidx, &(orig, init_v, _, ref uphis)) in phi_info.iter().enumerate() {
        let ty = hdr_phis[pidx].ty;
        if iv_unused_in_body && pidx == iv_pidx {
            let cnt_phi = uphis[0];
            let cnt_next = f.new_val(ty);
            f.blocks[unroll_body.index()].phis.push(Phi {
                dst: cnt_phi,
                ty,
                args: vec![(unroll_pre, u_trips.unwrap()), (unroll_body, cnt_next)],
            });
            countdown_cnt = Some((cnt_phi, cnt_next));
            final_unroll_vals.push(u_limit);
        } else if split_phi_set.contains(&pidx) {
            let backs = &split_back_vals[&pidx];
            let ident_v = split_ident_vals[&pidx];
            for lane in 0..k {
                let lane_init = if lane == 0 { init_v } else { ident_v };
                f.blocks[unroll_body.index()].phis.push(Phi {
                    dst: uphis[lane],
                    ty,
                    args: vec![(unroll_pre, lane_init), (unroll_body, backs[lane])],
                });
            }
            // Tree-combine `backs[0..k]` in `unroll_exit`!
            let sr = split_reds.iter().find(|r| r.phi_idx == pidx).unwrap();
            let mut cur_vals = backs.clone();
            while cur_vals.len() > 1 {
                let mut next_vals = Vec::with_capacity(cur_vals.len().div_ceil(2));
                let mut i = 0;
                while i + 1 < cur_vals.len() {
                    let s = f.new_val(ty);
                    f.blocks[unroll_exit.index()].insts.push(Inst::IntBin {
                        dst: s,
                        ty,
                        op: sr.op,
                        lhs: cur_vals[i],
                        rhs: cur_vals[i + 1],
                    });
                    next_vals.push(s);
                    i += 2;
                }
                if i < cur_vals.len() {
                    next_vals.push(cur_vals[i]);
                }
                cur_vals = next_vals;
            }
            final_unroll_vals.push(cur_vals[0]);
        } else if affine_phi_set.contains(&pidx) {
            let back_v = affine_vals[&pidx][k];
            f.blocks[unroll_body.index()].phis.push(Phi {
                dst: uphis[0],
                ty,
                args: vec![(unroll_pre, init_v), (unroll_body, back_v)],
            });
            final_unroll_vals.push(back_v);
        } else {
            let back_v = cur_phi_vals[&orig.0];
            f.blocks[unroll_body.index()].phis.push(Phi {
                dst: uphis[0],
                ty,
                args: vec![(unroll_pre, init_v), (unroll_body, back_v)],
            });
            final_unroll_vals.push(back_v);
        }
    }

    if let Some((cnt_phi, cnt_next)) = countdown_cnt {
        f.blocks[unroll_body.index()].insts.push(Inst::IntBinImm {
            dst: cnt_next,
            ty: uiv.ty,
            op: IntBinOp::Sub,
            lhs: cnt_phi,
            imm: 1,
        });
        f.blocks[unroll_body.index()].term = Terminator::BrICmpImm {
            ty: uiv.ty,
            op: ICmpOp::Ne,
            lhs: cnt_next,
            imm: 0,
            then_bb: unroll_body,
            else_bb: unroll_exit,
        };
    } else {
        let final_iv = final_unroll_vals[iv_pidx];
        let cont_op = if uiv.is_down { ICmpOp::UGt } else { ICmpOp::ULt };
        f.blocks[unroll_body.index()].term = Terminator::BrICmp {
            ty: uiv.ty,
            op: cont_op,
            lhs: final_iv,
            rhs: u_limit,
            then_bb: unroll_body,
            else_bb: unroll_exit,
        };
    }

    let unroll_pred_for_hdr = if !split_reds.is_empty() {
        f.blocks[unroll_exit.index()].term = Terminator::Jump(lp.header);
        unroll_exit
    } else {
        unroll_body
    };

    // Update `lp.header` Phis to accept incoming edges from `pre`, `check_trip_bb`, `unroll_pred_for_hdr`, and `body_bb`.
    for (pidx, phi) in f.blocks[lp.header.index()].phis.iter_mut().enumerate() {
        let (_, init_v, latch_v, _) = phi_info[pidx];
        let from_unroll = final_unroll_vals[pidx];
        phi.args = vec![
            (pre, init_v),
            (check_trip_bb, init_v),
            (unroll_pred_for_hdr, from_unroll),
            (body_bb, latch_v),
        ];
    }

    let _ = Block::empty;
    true
}

// ── 7. Loop Rotation (Top-Tested -> Bottom-Tested: 2 branches/iter -> 1 branch/iter) ─────────────────────

/// True if any instruction in `hdr.insts` defines a value used in ANY Phi (including `hdr.phis` itself,
/// e.g. if-converted `Range::fold` feeding `v_next = phi_i + 1` back into `hdr.phis`!) or any other block.
fn hdr_insts_escape(f: &SsaFn, hdr: BlockId) -> bool {
    let hdr_blk = &f.blocks[hdr.index()];
    if hdr_blk.insts.is_empty() {
        return false;
    }
    let mut defs: FxSet<u32> = FxSet::default();
    for inst in &hdr_blk.insts {
        inst.for_each_def(|d| {
            defs.insert(d.0);
        });
    }
    if defs.is_empty() {
        return false;
    }
    for (bi, b) in f.blocks.iter().enumerate() {
        for phi in &b.phis {
            for &(_, v) in &phi.args {
                if defs.contains(&v.0) {
                    return true;
                }
            }
        }
        if bi == hdr.index() {
            continue;
        }
        for inst in &b.insts {
            let mut hit = false;
            inst.for_each_use(|v| hit |= defs.contains(&v.0));
            if hit {
                return true;
            }
        }
        let mut hit = false;
        b.term.for_each_use(|v| hit |= defs.contains(&v.0));
        if hit {
            return true;
        }
    }
    false
}

/// Rotates clean top-tested single-latch loops (`header -> body -> ... -> latch -> header`) into
/// bottom-tested loops (`pre_guard -> body -> ... -> latch(branch -> body / exit)`), cutting loop
/// branches in half across `rustc-main` and scalar kernels like `fxhash_mix`.
fn run_loop_rotation(f: &mut SsaFn) -> bool {
    crate::check::pass(f, "loop_opt.rotate", |f| {
        let rotated = run_loop_rotation_pass(f);
        if rotated {
            // (The exit check was copied behind the last call of the latch.)
            f.cut_after_unwinding_calls();
        }
        rotated
    })
}

fn run_loop_rotation_pass(f: &mut SsaFn) -> bool {
    let mut rotated_any = false;

    for _iter in 0..MAX_LOOPS {
        let (loops, dom, preds) = find_loops_with_dom_preds(f);
        if loops.is_empty() || loops.len() > MAX_LOOPS {
            break;
        }
        let mut did_one = false;

        for lp in &loops {
            let hdr = lp.header;
            if hdr == BlockId::ENTRY
                || !dom.is_reachable(hdr)
                || lp.body.len() < 2
                || lp.latches.len() != 1
            {
                continue;
            }
            let latch = lp.latches[0];
            if latch == hdr {
                continue;
            }
            if !matches!(f.blocks[latch.index()].term, Terminator::Jump(t) if t == hdr) {
                continue;
            }
            let hdr_blk = &f.blocks[hdr.index()];
            let non_bitcast_cnt = hdr_blk
                .insts
                .iter()
                .filter(|i| !matches!(i, Inst::Bitcast { .. } | Inst::Copy { .. }))
                .count();
            if non_bitcast_cnt > 8 || hdr_blk.insts.len() > 16 || !hdr_blk.insts.iter().all(is_licm_pure) {
                continue;
            }
            // Header must end in a 2-way conditional branch with one target inside `lp.body` (`body_entry`)
            // and the other outside `lp.body` (`exit_bb`).
            let (then_bb, else_bb) = match hdr_blk.term {
                Terminator::BrICmp { then_bb, else_bb, .. }
                | Terminator::BrICmpImm { then_bb, else_bb, .. }
                | Terminator::BrIf { then_bb, else_bb, .. } => (then_bb, else_bb),
                _ => continue,
            };
            let (body_entry, exit_bb) = if lp.body.contains(&then_bb.0) && !lp.body.contains(&else_bb.0) {
                (then_bb, else_bb)
            } else if lp.body.contains(&else_bb.0) && !lp.body.contains(&then_bb.0) {
                (else_bb, then_bb)
            } else {
                continue;
            };
            if body_entry == hdr {
                continue;
            }
            // `body_entry` must have `hdr` as its sole predecessor and no existing Phis.
            if preds[body_entry.index()].len() != 1
                || preds[body_entry.index()][0] != hdr
                || !f.blocks[body_entry.index()].phis.is_empty()
            {
                continue;
            }

            // Ensure no instruction defined in `hdr` is used in `hdr.phis` or outside `hdr`.
            if hdr_insts_escape(f, hdr) {
                continue;
            }

            // Verify every outside-`lp.body` use of any header Phi can be soundly rewritten via `exit_bb`.
            let hdr_phi_set: FxSet<u32> = hdr_blk.phis.iter().map(|p| p.dst.0).collect();
            let exit_single_pred =
                preds[exit_bb.index()].len() == 1 && preds[exit_bb.index()][0] == hdr;
            let mut outside_used_phis: FxSet<u32> = FxSet::default();
            let mut bad_outside_use = false;

            if !hdr_phi_set.is_empty() {
                for (bi, b) in f.blocks.iter().enumerate() {
                    if lp.body.contains(&(bi as u32)) {
                        continue;
                    }
                    let bid = BlockId(bi as u32);
                    if !dom.is_reachable(bid) {
                        continue;
                    }
                    for phi in &b.phis {
                        for &(p, v) in &phi.args {
                            if hdr_phi_set.contains(&v.0) {
                                if bid == exit_bb && p == hdr {
                                    // Rewritten directly in `exit_bb.phis`!
                                } else if exit_single_pred && dom.dominates(exit_bb, p) {
                                    outside_used_phis.insert(v.0);
                                } else {
                                    bad_outside_use = true;
                                }
                            }
                        }
                    }
                    for inst in &b.insts {
                        inst.for_each_use(|v| {
                            if hdr_phi_set.contains(&v.0) {
                                if exit_single_pred && dom.dominates(exit_bb, bid) {
                                    outside_used_phis.insert(v.0);
                                } else {
                                    bad_outside_use = true;
                                }
                            }
                        });
                    }
                    b.term.for_each_use(|v| {
                        if hdr_phi_set.contains(&v.0) {
                            if exit_single_pred && dom.dominates(exit_bb, bid) {
                                outside_used_phis.insert(v.0);
                            } else {
                                bad_outside_use = true;
                            }
                        }
                    });
                }
            }
            if bad_outside_use {
                continue;
            }

            // Ensure a dedicated single outside preheader `pre` (reused if already single `Jump(hdr)`).
            let Some(pre) = ensure_preheader(f, lp) else { continue };
            // Verify `pre` and `latch` are not already predecessors of `exit_bb` and every header Phi has `(pre, latch)`.
            let mut has_edge_to_exit = false;
            f.blocks[pre.index()].for_each_succ(|s| {
                if s == exit_bb {
                    has_edge_to_exit = true;
                }
            });
            if !has_edge_to_exit {
                f.blocks[latch.index()].for_each_succ(|s| {
                    if s == exit_bb {
                        has_edge_to_exit = true;
                    }
                });
            }
            if has_edge_to_exit {
                continue;
            }
            let phis_valid = f.blocks[hdr.index()].phis.iter().all(|p| {
                p.args.len() == 2
                    && p.args.iter().any(|&(pr, _)| pr == pre)
                    && p.args.iter().any(|&(pr, _)| pr == latch)
            });
            if !phis_valid {
                continue;
            }

            // Perform rotation!
            let hdr_phis = std::mem::take(&mut f.blocks[hdr.index()].phis);
            let hdr_insts = std::mem::take(&mut f.blocks[hdr.index()].insts);
            let hdr_term = std::mem::replace(&mut f.blocks[hdr.index()].term, Terminator::Unreachable);

            let mut init_map: FxMap<u32, Val> = FxMap::default();
            let mut latch_map: FxMap<u32, Val> = FxMap::default();
            for phi in &hdr_phis {
                let init_v = phi.args.iter().find(|&&(p, _)| p == pre).unwrap().1;
                let latch_v = phi.args.iter().find(|&&(p, _)| p == latch).unwrap().1;
                init_map.insert(phi.dst.0, init_v);
                latch_map.insert(phi.dst.0, latch_v);
            }

            // 1. Move header Phis into `body_entry` (their `(pre, init_v)` and `(latch, latch_v)` args are already exact!).
            f.blocks[body_entry.index()].phis = hdr_phis.clone();

            // 2. Clone header exit check into `pre` (using `init_map`).
            {
                let mut m = init_map.clone();
                for inst in &hdr_insts {
                    let mut cloned = inst.clone();
                    cloned.remap_uses(|v| {
                        if let Some(&nv) = m.get(&v.0) {
                            *v = nv;
                        }
                    });
                    remap_inst_defs(f, &mut cloned, &mut m);
                    f.blocks[pre.index()].insts.push(cloned);
                }
                let mut t = hdr_term.clone();
                t.remap_uses(|v| {
                    if let Some(&nv) = m.get(&v.0) {
                        *v = nv;
                    }
                });
                f.blocks[pre.index()].term = t;
            }

            // 3. Clone header exit check into `latch` (using `latch_map`).
            {
                let mut m = latch_map.clone();
                for inst in &hdr_insts {
                    let mut cloned = inst.clone();
                    cloned.remap_uses(|v| {
                        if let Some(&nv) = m.get(&v.0) {
                            *v = nv;
                        }
                    });
                    remap_inst_defs(f, &mut cloned, &mut m);
                    f.blocks[latch.index()].insts.push(cloned);
                }
                let mut t = hdr_term;
                t.remap_uses(|v| {
                    if let Some(&nv) = m.get(&v.0) {
                        *v = nv;
                    }
                });
                f.blocks[latch.index()].term = t;
            }

            // 4. Update existing Phis in `exit_bb`: split `(hdr, v)` -> `(pre, init(v)), (latch, latch(v))`.
            for phi in &mut f.blocks[exit_bb.index()].phis {
                let mut new_args = Vec::with_capacity(phi.args.len() + 1);
                for &(p, v) in &phi.args {
                    if p == hdr {
                        let vi = init_map.get(&v.0).copied().unwrap_or(v);
                        let vl = latch_map.get(&v.0).copied().unwrap_or(v);
                        new_args.push((pre, vi));
                        new_args.push((latch, vl));
                    } else {
                        new_args.push((p, v));
                    }
                }
                phi.args = new_args;
            }

            // 5. For header Phis used outside `lp.body`, create exit merge Phis in `exit_bb` and rewrite outside uses!
            if exit_single_pred && !outside_used_phis.is_empty() {
                let mut exit_repl: FxMap<u32, Val> = FxMap::default();
                for phi in &hdr_phis {
                    if outside_used_phis.contains(&phi.dst.0) {
                        let ev = f.new_val(phi.ty);
                        let init_v = init_map[&phi.dst.0];
                        let latch_v = latch_map[&phi.dst.0];
                        f.blocks[exit_bb.index()].phis.push(Phi {
                            dst: ev,
                            ty: phi.ty,
                            args: vec![(pre, init_v), (latch, latch_v)],
                        });
                        exit_repl.insert(phi.dst.0, ev);
                    }
                }
                for (bi, b) in f.blocks.iter_mut().enumerate() {
                    if lp.body.contains(&(bi as u32)) {
                        continue;
                    }
                    // Skip `exit_bb.phis` (already updated in steps 4-5; preserves Phi-swap args like `(latch, b)`!).
                    if bi != exit_bb.index() {
                        for phi in &mut b.phis {
                            for (_, v) in &mut phi.args {
                                if let Some(&ev) = exit_repl.get(&v.0) {
                                    *v = ev;
                                }
                            }
                        }
                    }
                    for inst in &mut b.insts {
                        inst.remap_uses(|v| {
                            if let Some(&ev) = exit_repl.get(&v.0) {
                                *v = ev;
                            }
                        });
                    }
                    b.term.remap_uses(|v| {
                        if let Some(&ev) = exit_repl.get(&v.0) {
                            *v = ev;
                        }
                    });
                }
            }

            rotated_any = true;
            did_one = true;
            break;
        }

        if !did_one {
            break;
        }
    }

    rotated_any
}

// ── 8. Countdown Trip-Counter Transform (`add + cmp + b.lo` -> `sub + cbnz` / `subs + b.ne`) ─────────────

/// Rewrites bottom-tested single-latch counted loops whose induction variable `iv` is ONLY used by
/// `iv_next = iv +/- 1` and the latch exit test `BrICmp(ULt|UGt|Ne, iv_next, limit)` into a countdown
/// trip counter `cnt = phi(pre: trips, latch: cnt - 1); BrICmpImm(Ne, cnt_next, 0)`.
fn run_countdown_loops(f: &mut SsaFn) -> bool {
    crate::check::pass(f, "loop_opt.countdown", run_countdown_loops_pass)
}

fn run_countdown_loops_pass(f: &mut SsaFn) -> bool {
    let (loops, dom, preds) = find_loops_with_dom_preds(f);
    if loops.is_empty() || loops.len() > MAX_LOOPS {
        return false;
    }

    #[derive(Clone, Copy)]
    enum Bound {
        Val(Val),
        Imm(u64),
    }

    let extract_cmp = |f: &SsaFn, bb: BlockId| -> Option<(Ty, ICmpOp, Val, Bound, BlockId, BlockId, Option<Val>)> {
        let blk = &f.blocks[bb.index()];
        match blk.term {
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                Some((ty, op, lhs, Bound::Val(rhs), then_bb, else_bb, None))
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                Some((ty, op, lhs, Bound::Imm(imm), then_bb, else_bb, None))
            }
            Terminator::BrIf { cond, then_bb, else_bb } => {
                let (ty, op, lhs, rhs) = blk.insts.iter().rev().find_map(|i| match *i {
                    Inst::ICmp { dst, ty, op, lhs, rhs } if dst == cond => Some((ty, op, lhs, Bound::Val(rhs))),
                    Inst::ICmpImm { dst, ty, op, lhs, imm } if dst == cond => Some((ty, op, lhs, Bound::Imm(imm))),
                    _ => None,
                })?;
                Some((ty, op, lhs, rhs, then_bb, else_bb, Some(cond)))
            }
            _ => None,
        }
    };

    // Proves `init <u bound` (`!is_down`) or `init >u bound` (`is_down`) on entry to `hdr` from sole outside `pre`.
    let proven_ordered =
        |f: &SsaFn, pre: BlockId, hdr: BlockId, ty: Ty, is_down: bool, init: Val, bound: Bound| -> bool {
            let mask = ty.mask_u64();
            let init_c = find_const_val(f, init).map(|c| c & mask);
            let lim_c = match bound {
                Bound::Imm(c) => Some(c & mask),
                Bound::Val(lv) => find_const_val(f, lv).map(|c| c & mask),
            };
            if let (Some(ic), Some(lc)) = (init_c, lim_c) {
                return if is_down { ic > lc } else { ic < lc };
            }
            // Check direct branch in `pre -> hdr`, or `guard -> pre -> hdr` when `pre` has 1 pred & unconditional jump.
            let mut check_edges: Vec<(BlockId, BlockId)> = vec![(pre, hdr)];
            if matches!(f.blocks[pre.index()].term, Terminator::Jump(t) if t == hdr)
                && preds[pre.index()].len() == 1
            {
                check_edges.push((preds[pre.index()][0], pre));
            }
            for (gbb, target) in check_edges {
                let Some((gty, gop, glhs, grhs, tbb, ebb, _)) = extract_cmp(f, gbb) else {
                    continue;
                };
                if gty != ty || tbb == ebb {
                    continue;
                }
                let eff_op = if tbb == target {
                    gop
                } else if ebb == target {
                    gop.invert()
                } else {
                    continue;
                };
                let rhs_is = |want: Bound| -> bool {
                    match (grhs, want) {
                        (Bound::Val(a), Bound::Val(b)) => a == b,
                        (Bound::Imm(a), Bound::Imm(b)) => (a & mask) == (b & mask),
                        (Bound::Val(a), Bound::Imm(b)) => find_const_val(f, a).map(|c| c & mask) == Some(b & mask),
                        (Bound::Imm(a), Bound::Val(b)) => find_const_val(f, b).map(|c| c & mask) == Some(a & mask),
                    }
                };
                let grhs_const = match grhs {
                    Bound::Imm(c) => Some(c & mask),
                    Bound::Val(v) => find_const_val(f, v).map(|c| c & mask),
                };
                if !is_down {
                    // Want `init <u bound`.
                    if eff_op == ICmpOp::ULt && glhs == init && rhs_is(bound) {
                        return true;
                    }
                    if eff_op == ICmpOp::UGt
                        && let Bound::Val(lv) = bound
                        && glhs == lv
                        && rhs_is(Bound::Val(init))
                    {
                        return true;
                    }
                    if init_c == Some(0)
                        && let Bound::Val(lv) = bound
                        && glhs == lv
                    {
                        match (eff_op, grhs_const) {
                            (ICmpOp::Ne | ICmpOp::UGt, Some(0)) => return true,
                            (ICmpOp::UGe, Some(c)) if c >= 1 => return true,
                            _ => {}
                        }
                    }
                } else {
                    // Want `init >u bound`.
                    if eff_op == ICmpOp::UGt && glhs == init && rhs_is(bound) {
                        return true;
                    }
                    if eff_op == ICmpOp::ULt
                        && let Bound::Val(lv) = bound
                        && glhs == lv
                        && rhs_is(Bound::Val(init))
                    {
                        return true;
                    }
                    if lim_c == Some(0) && glhs == init {
                        match (eff_op, grhs_const) {
                            (ICmpOp::Ne | ICmpOp::UGt, Some(0)) => return true,
                            (ICmpOp::UGe, Some(c)) if c >= 1 => return true,
                            _ => {}
                        }
                    }
                }
            }
            false
        };

    let mut changed = false;

    for lp in &loops {
        if lp.latches.len() != 1 {
            continue;
        }
        let hdr = lp.header;
        let latch = lp.latches[0];
        if !dom.is_reachable(hdr) || !dom.is_reachable(latch) {
            continue;
        }
        let Some((ty, op, lhs, rhs, then_bb, else_bb, br_cond_val)) = extract_cmp(f, latch) else {
            continue;
        };
        if !matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr) {
            continue;
        }
        let (cont_op, exit_bb) = if then_bb == hdr && !lp.body.contains(&else_bb.0) {
            (op, else_bb)
        } else if else_bb == hdr && !lp.body.contains(&then_bb.0) {
            (op.invert(), then_bb)
        } else {
            continue;
        };

        let mut cands: Vec<(Val, Bound, Option<bool>)> = Vec::new();
        match (cont_op, rhs) {
            (ICmpOp::ULt, b) => cands.push((lhs, b, Some(false))),
            (ICmpOp::UGt, Bound::Val(rv)) => {
                cands.push((rv, Bound::Val(lhs), Some(false)));
                cands.push((lhs, Bound::Val(rv), Some(true)));
            }
            (ICmpOp::UGt, Bound::Imm(c)) => cands.push((lhs, Bound::Imm(c), Some(true))),
            (ICmpOp::Ne, Bound::Val(rv)) => {
                cands.push((lhs, Bound::Val(rv), None));
                cands.push((rv, Bound::Val(lhs), None));
            }
            (ICmpOp::Ne, Bound::Imm(c)) => cands.push((lhs, Bound::Imm(c), None)),
            _ => continue,
        }

        let mask = ty.mask_u64();
        let neg_one = u64::MAX & mask;

        // Build `def_block` snapshot for dominance / invariance checks.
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

        for (iv_next, bound, dir_hint) in cands {
            // Check `bound` (if SSA `Val`) is loop-invariant and dominates `hdr`.
            let bound_def_bb = match bound {
                Bound::Val(lv) => {
                    let Some(db) = def_block[lv.index()] else { continue };
                    if lp.body.contains(&db.0) || !dom.dominates(db, hdr) {
                        continue;
                    }
                    Some(db)
                }
                Bound::Imm(_) => None,
            };

            // Find matching 2-arg header Phi `(pre: init, latch: iv_next)`.
            let Some((phi_idx, iv, pre, init)) = f.blocks[hdr.index()].phis.iter().enumerate().find_map(|(pi, p)| {
                if p.ty != ty || p.args.len() != 2 {
                    return None;
                }
                if p.args[0] == (latch, iv_next) && !lp.body.contains(&p.args[1].0.0) {
                    Some((pi, p.dst, p.args[1].0, p.args[1].1))
                } else if p.args[1] == (latch, iv_next) && !lp.body.contains(&p.args[0].0.0) {
                    Some((pi, p.dst, p.args[0].0, p.args[0].1))
                } else {
                    None
                }
            }) else {
                continue;
            };
            if !dom.dominates(pre, hdr) {
                continue;
            }

            // Locate `iv_next = iv +/- 1` inside `lp.body` dominating `latch`.
            let Some(nb) = def_block[iv_next.index()] else { continue };
            if !lp.body.contains(&nb.0) || !dom.dominates(nb, latch) {
                continue;
            }
            let Some((step_ii, is_down)) =
                f.blocks[nb.index()].insts.iter().enumerate().find_map(|(ii, inst)| {
                    if let Inst::IntBinImm { dst, ty: ity, op: sop, lhs: a, imm } = *inst
                        && dst == iv_next
                        && ity == ty
                        && a == iv
                    {
                        let m = imm & mask;
                        match sop {
                            IntBinOp::Add if m == 1 => Some((ii, false)),
                            IntBinOp::Sub if m == 1 => Some((ii, true)),
                            IntBinOp::Add if m == neg_one => Some((ii, true)),
                            _ => None,
                        }
                    } else {
                        None
                    }
                })
            else {
                continue;
            };

            if let Some(expected) = dir_hint
                && expected != is_down
            {
                continue;
            }
            // Skip loops already in canonical countdown form `cnt - 1 != 0`.
            if is_down && cont_op == ICmpOp::Ne && matches!(bound, Bound::Imm(c) if (c & mask) == 0) {
                continue;
            }

            // Require `iv` to have ONLY 1 use in the entire function (`iv_next = iv +/- 1`).
            let mut iv_uses = 0usize;
            let mut iv_next_bad_use = false;
            let mut iv_next_has_outside_use = false;
            for (bi, blk) in f.blocks.iter().enumerate() {
                let bid = BlockId(bi as u32);
                let in_loop = lp.body.contains(&(bi as u32));
                for (pi, phi) in blk.phis.iter().enumerate() {
                    for &(pred, v) in &phi.args {
                        if v == iv {
                            iv_uses += 1;
                        }
                        if v == iv_next {
                            if in_loop {
                                if !(bid == hdr && pi == phi_idx && pred == latch) {
                                    iv_next_bad_use = true;
                                }
                            } else if pred == latch {
                                iv_next_has_outside_use = true;
                            } else {
                                iv_next_bad_use = true;
                            }
                        }
                    }
                }
                for inst in &blk.insts {
                    let is_latch_cmp = bid == latch && br_cond_val.is_some() && inst.dst() == br_cond_val;
                    inst.for_each_use(|v| {
                        if v == iv {
                            iv_uses += 1;
                        }
                        if v == iv_next {
                            if in_loop {
                                if !is_latch_cmp {
                                    iv_next_bad_use = true;
                                }
                            } else if bound_def_bb.is_none_or(|db| dom.dominates(db, bid)) {
                                iv_next_has_outside_use = true;
                            } else {
                                iv_next_bad_use = true;
                            }
                        }
                    });
                }
                blk.term.for_each_use(|v| {
                    if v == iv {
                        iv_uses += 1;
                    }
                    if v == iv_next {
                        if in_loop {
                            if bid != latch || br_cond_val.is_some() {
                                iv_next_bad_use = true;
                            }
                        } else if bound_def_bb.is_none_or(|db| dom.dominates(db, bid)) {
                            iv_next_has_outside_use = true;
                        } else {
                            iv_next_bad_use = true;
                        }
                    }
                });
            }
            if iv_uses != 1 || iv_next_bad_use {
                continue;
            }
            // If `br_cond_val` is also used elsewhere, don't leave a stale `ICmp` on overwritten `iv_next`.
            if let Some(cv) = br_cond_val {
                let mut cv_uses = 0usize;
                for blk in &f.blocks {
                    for phi in &blk.phis {
                        for &(_, v) in &phi.args {
                            if v == cv {
                                cv_uses += 1;
                            }
                        }
                    }
                    for inst in &blk.insts {
                        inst.for_each_use(|v| {
                            if v == cv {
                                cv_uses += 1;
                            }
                        });
                    }
                    blk.term.for_each_use(|v| {
                        if v == cv {
                            cv_uses += 1;
                        }
                    });
                }
                if cv_uses != 1 {
                    continue;
                }
            }

            // Prove exact trip count: `Ne` is unconditionally modular-exact; `ULt`/`UGt` require `init <u/>u bound`.
            if cont_op != ICmpOp::Ne && !proven_ordered(f, pre, hdr, ty, is_down, init, bound) {
                continue;
            }

            // Materialize `trips` (and `limit_val` if needed for outside uses) at the end of `pre`!
            let init_c = find_const_val(f, init).map(|c| c & mask);
            let lim_c = match bound {
                Bound::Imm(c) => Some(c & mask),
                Bound::Val(lv) => find_const_val(f, lv).map(|c| c & mask),
            };
            let limit_val_opt = match bound {
                Bound::Val(lv) => Some(lv),
                Bound::Imm(c) if iv_next_has_outside_use || init_c.is_none() => {
                    let cv = f.new_val(ty);
                    f.blocks[pre.index()].insts.push(Inst::Const { dst: cv, ty, val: c & mask });
                    Some(cv)
                }
                Bound::Imm(_) => None,
            };
            let trips = if !is_down && init_c == Some(0) && let Bound::Val(lv) = bound {
                lv
            } else if is_down && lim_c == Some(0) {
                init
            } else if let (Some(ic), Some(lc)) = (init_c, lim_c) {
                let tc = if is_down { ic.wrapping_sub(lc) } else { lc.wrapping_sub(ic) } & mask;
                let tv = f.new_val(ty);
                f.blocks[pre.index()].insts.push(Inst::Const { dst: tv, ty, val: tc });
                tv
            } else {
                let lv = limit_val_opt.unwrap();
                let tv = f.new_val(ty);
                let (s_lhs, s_rhs) = if is_down { (init, lv) } else { (lv, init) };
                f.blocks[pre.index()].insts.push(Inst::IntBin {
                    dst: tv,
                    ty,
                    op: IntBinOp::Sub,
                    lhs: s_lhs,
                    rhs: s_rhs,
                });
                tv
            };

            // Rewrite `hdr` Phi entry edge `(pre, init)` -> `(pre, trips)`, step -> `cnt - 1`, and latch -> `Ne 0`!
            for (p, v) in &mut f.blocks[hdr.index()].phis[phi_idx].args {
                if *p == pre {
                    *v = trips;
                }
            }
            f.blocks[nb.index()].insts[step_ii] = Inst::IntBinImm {
                dst: iv_next,
                ty,
                op: IntBinOp::Sub,
                lhs: iv,
                imm: 1,
            };
            f.blocks[latch.index()].term = Terminator::BrICmpImm {
                ty,
                op: ICmpOp::Ne,
                lhs: iv_next,
                imm: 0,
                then_bb: hdr,
                else_bb: exit_bb,
            };

            // Replace any outside uses of `iv_next` with `limit_val` (proven equal upon loop exit).
            if iv_next_has_outside_use {
                let repl_v = limit_val_opt.unwrap();
                for (bi, blk) in f.blocks.iter_mut().enumerate() {
                    if lp.body.contains(&(bi as u32)) {
                        continue;
                    }
                    for phi in &mut blk.phis {
                        for (_, v) in &mut phi.args {
                            if *v == iv_next {
                                *v = repl_v;
                            }
                        }
                    }
                    for inst in &mut blk.insts {
                        inst.remap_uses(|v| {
                            if *v == iv_next {
                                *v = repl_v;
                            }
                        });
                    }
                    blk.term.remap_uses(|v| {
                        if *v == iv_next {
                            *v = repl_v;
                        }
                    });
                }
            }

            changed = true;
            break;
        }
    }

    changed
}

/// Allocates fresh SSA `Val`s for every def of `inst` and records `old_def -> new_def` in `map`.
fn remap_inst_defs(f: &mut SsaFn, inst: &mut Inst, map: &mut FxMap<u32, Val>) {
    let mut alloc = |d: &mut Val| {
        let old = *d;
        let ty = f.val_ty(old);
        let nv = f.new_val(ty);
        map.insert(old.0, nv);
        *d = nv;
    };
    match inst {
        Inst::Const { dst, .. }
        | Inst::Const128 { dst, .. }
        | Inst::Copy { dst, .. }
        | Inst::Param { dst, .. }
        | Inst::StackAddr { dst, .. }
        | Inst::GlobalAddr { dst, .. }
        | Inst::ParamAddr { dst, .. }
        | Inst::IntBin { dst, .. }
        | Inst::IntBinImm { dst, .. }
        | Inst::IntUn { dst, .. }
        | Inst::FltBin { dst, .. }
        | Inst::FltUn { dst, .. }
        | Inst::MAdd { dst, .. }
        | Inst::ICmp { dst, .. }
        | Inst::ICmpImm { dst, .. }
        | Inst::FCmp { dst, .. }
        | Inst::Select { dst, .. }
        | Inst::ZExt { dst, .. }
        | Inst::SExt { dst, .. }
        | Inst::Trunc { dst, .. }
        | Inst::IntToFlt { dst, .. }
        | Inst::FltToInt { dst, .. }
        | Inst::FpExt { dst, .. }
        | Inst::FpTrunc { dst, .. }
        | Inst::Bitcast { dst, .. }
        | Inst::PtrIdx { dst, .. }
        | Inst::Load { dst, .. }
        | Inst::LoadIdx { dst, .. }
        | Inst::SlotLoad { dst, .. }
        | Inst::AtomicLoad { dst, .. }
        | Inst::AtomicRmw { dst, .. }
        | Inst::VecSplat { dst, .. }
        | Inst::VecLoad { dst, .. }
        | Inst::VecBin { dst, .. }
        | Inst::VecUn { dst, .. }
        | Inst::VecBsl { dst, .. }
        | Inst::VecExtract { dst, .. }
        | Inst::VecInsert { dst, .. }
        | Inst::VecReduceAdd { dst, .. } => alloc(dst),
        Inst::IntOvf { dst_val, dst_ovf, .. } => {
            alloc(dst_val);
            alloc(dst_ovf);
        }
        Inst::AtomicCas { dst_old, dst_ok, .. } => {
            alloc(dst_old);
            alloc(dst_ok);
        }
        Inst::Call(ci) => {
            for (_, _, d) in &mut ci.rets {
                alloc(d);
            }
        }
        Inst::Store { .. }
        | Inst::StoreIdx { .. }
        | Inst::SlotStore { .. }
        | Inst::SlotCopy { .. }
        | Inst::MemCpy { .. }
        | Inst::AtomicStore { .. }
        | Inst::Fence { .. }
        | Inst::VecStore { .. } => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::AbiReg;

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
            f.blocks[0].insts.iter().any(|i| i.dst() == Some(inv_mul)),
            "loop-invariant `scale_k + 3` must be hoisted into preheader"
        );
    }

    #[test]
    fn neon_vectorizes_clamp_select_map_loop() {
        let mut f = SsaFn::new(0, "clamp_select_loop".into());
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_exit = f.new_block();
        let ptr = f.new_val(Ty::Ptr);
        let len = f.new_val(Ty::I64);
        let lo = f.new_val(Ty::I64);
        let hi = f.new_val(Ty::I64);
        let zero = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let v = f.new_val(Ty::I64);
        let c_lo = f.new_val(Ty::I8);
        let s1 = f.new_val(Ty::I64);
        let c_hi = f.new_val(Ty::I8);
        let s2 = f.new_val(Ty::I64);
        let iv_next = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, ptr),
            (AbiReg::Gpr(1), Ty::I64, len),
            (AbiReg::Gpr(2), Ty::I64, lo),
            (AbiReg::Gpr(3), Ty::I64, hi),
        ];
        f.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: lo, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: hi, ty: Ty::I64, reg: AbiReg::Gpr(3) },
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
            Inst::LoadIdx { dst: v, ty: Ty::I64, base: ptr, idx: iv, scale: 3 },
            Inst::ICmp { dst: c_lo, ty: Ty::I64, op: ICmpOp::SLt, lhs: v, rhs: lo },
            Inst::Select { dst: s1, ty: Ty::I64, cond: c_lo, tval: lo, fval: v },
            Inst::ICmp { dst: c_hi, ty: Ty::I64, op: ICmpOp::SGt, lhs: s1, rhs: hi },
            Inst::Select { dst: s2, ty: Ty::I64, cond: c_hi, tval: hi, fval: s1 },
            Inst::StoreIdx { ty: Ty::I64, base: ptr, idx: iv, scale: 3, val: s2 },
            Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![]);

        let st = run(&mut f, &OptConfig::for_mode(3));
        assert!(f.verify().is_ok());
        assert_eq!(st.vectorized_loops, 1, "clamp_select_loop must NEON-vectorize at -O3!");
        assert!(f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::VecBsl { .. }))));
        assert!(f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::VecStore { .. }))));
    }

    #[test]
    fn scalar_loop_unroll_4x_on_tight_non_vectorizable_hash_loop() {
        let mut f = SsaFn::new(0, "hash_mix".into());
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_exit = f.new_block();
        let n = f.new_val(Ty::I64);
        let zero = f.new_val(Ty::I64);
        let seed = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let h = f.new_val(Ty::I64);
        let x1 = f.new_val(Ty::I64);
        let h_next = f.new_val(Ty::I64);
        let iv_next = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, n), (AbiReg::Gpr(1), Ty::I64, seed)];
        f.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: seed, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, zero), (b_body, iv_next)] },
            Phi { dst: h, ty: Ty::I64, args: vec![(b_pre, seed), (b_body, h_next)] },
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
            Inst::IntBin { dst: x1, ty: Ty::I64, op: IntBinOp::Xor, lhs: h, rhs: iv },
            Inst::IntBinImm { dst: h_next, ty: Ty::I64, op: IntBinOp::Mul, lhs: x1, imm: 0x517c_c1b7_2722_0a95 },
            Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, h)]);

        let st = run(&mut f, &OptConfig::for_mode(3));
        assert!(f.verify().is_ok());
        assert!(st.changed);
        assert_eq!(st.vectorized_loops, 0);
        // 64-bit multiplier constant must be hoisted into preheader, and 4x unrolled body must have 4 Mul insns!
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(i, Inst::Const { val: 0x517c_c1b7_2722_0a95, .. })),
            "64-bit Mul constant must be hoisted into preheader by LICM"
        );
        assert!(f.blocks.iter().any(|b| {
            b.insts.iter().filter(|i| matches!(i, Inst::IntBin { op: IntBinOp::Mul, .. })).count() == 4
        }));
    }

    /// `loop { h = (h ^ last) * K; s = s + h; last = X; j += STEP; i += 1 }`, where `X` is the counter, the sum or `j`,
    /// after or before the step: the copies of the body need the right one each. (optfuzz seed 50037: no valid SSA, or
    /// wrong numbers. `j` was right.)
    #[test]
    fn unrolled_loops_hand_on_the_counter_and_the_sum() {
        // (`j` starts anywhere, so it wraps around, up and down.)
        for (which, step) in (0..6).map(|w| (w, 3)).chain([(4, 3u64.wrapping_neg()), (5, 3u64.wrapping_neg())]) {
            let mut f = SsaFn::new(0, "hands_on".into());
            let [b_pre, b_hdr, b_body, b_exit] = [(); 4].map(|_| f.new_block());
            let [n, seed, zero, iv, h, s, j, last, x, h2, s2, j2, iv2, out] = [(); 14].map(|_| f.new_val(Ty::I64));
            let ty = Ty::I64;
            f.params = vec![(AbiReg::Gpr(0), ty, n), (AbiReg::Gpr(1), ty, seed)];
            let few = f.new_val(ty);
            f.blocks[b_pre.index()].insts = vec![
                Inst::Param { dst: n, ty, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: seed, ty, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: zero, ty, val: 0 },
                Inst::IntBinImm { dst: few, ty, op: IntBinOp::And, lhs: n, imm: 63 },
            ];
            f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
            let phi = |dst: Val, first: Val, next: Val| Phi { dst, ty, args: vec![(b_pre, first), (b_body, next)] };
            let kept = [iv2, iv, s2, s, j2, j][which];
            f.blocks[b_hdr.index()].phis =
                vec![phi(iv, zero, iv2), phi(h, seed, h2), phi(s, zero, s2), phi(j, seed, j2), phi(last, n, kept)];
            let (then_bb, else_bb) = (b_body, b_exit);
            f.blocks[b_hdr.index()].term =
                Terminator::BrICmp { ty, op: ICmpOp::ULt, lhs: iv, rhs: few, then_bb, else_bb };
            f.blocks[b_body.index()].insts = vec![
                Inst::IntBin { dst: x, ty, op: IntBinOp::Xor, lhs: h, rhs: last },
                Inst::IntBinImm { dst: h2, ty, op: IntBinOp::Mul, lhs: x, imm: 0x517c_c1b7_2722_0a95 },
                Inst::IntBin { dst: s2, ty, op: IntBinOp::Add, lhs: s, rhs: h2 },
                Inst::IntBinImm { dst: j2, ty, op: IntBinOp::Add, lhs: j, imm: step },
                Inst::IntBinImm { dst: iv2, ty, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ];
            f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
            f.blocks[b_exit.index()].insts = vec![Inst::IntBin { dst: out, ty, op: IntBinOp::Add, lhs: h, rhs: last }];
            f.blocks[b_exit.index()].term =
                Terminator::Ret(vec![(AbiReg::Gpr(0), ty, out), (AbiReg::Gpr(1), ty, s), (AbiReg::Gpr(2), ty, j)]);
            f.verify().expect("valid before");
            let before = f.clone();
            run(&mut f, &OptConfig::for_mode(3));
            f.verify().unwrap_or_else(|e| panic!("{which}: {e}"));
            let muls = |b: &Block| b.insts.iter().filter(|i| matches!(i, Inst::IntBin { op: IntBinOp::Mul, .. })).count();
            assert!(f.blocks.iter().any(|b| muls(b) > 1), "{which}: several iterations in one");
            let world = crate::runcheck::World::default();
            assert_eq!(crate::runcheck::differs(&world, &before, &f, 0..60, &mut Default::default()), None, "{which}");
        }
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

    #[test]
    fn end_to_end_native_arm64_jit_verifies_tce_bce_licm_neon_unroll_and_magic_div() {
        use crate::emit_a64::compile_fn;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf, NativeFn};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{OP_RET, TY_I8};
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        fn optimize_o3(f: &mut SsaFn) -> LoopOptStats {
            let cfg = OptConfig::for_mode(3);
            let mut tot = LoopOptStats::default();
            for _ in 0..2 {
                crate::sccp::run(f);
                crate::gvn::run(f, cfg.opt_mode);
                crate::mem_opt::run(f);
                let ls = run(f, &cfg);
                tot.changed |= ls.changed;
                tot.vectorized_loops += ls.vectorized_loops;
                tot.bce_removed += ls.bce_removed;
                tot.tce_applied += ls.tce_applied;
                assert!(f.verify().is_ok(), "SSA verify failed in round");
            }
            crate::sccp::run(f);
            crate::gvn::run(f, cfg.opt_mode);
            crate::layout::order_blocks(f);
            assert!(f.verify().is_ok(), "SSA verify failed post-layout");
            tot
        }

        // 1. NEON `i32` clamp_out(src, dst, len, lo, hi) -> i64 (0) with runtime alias guard + native smin/smax!
        let mut f_clamp = SsaFn::new(0, "_mid_clamp_i32".into());
        {
            let b_pre = f_clamp.new_block();
            let b_hdr = f_clamp.new_block();
            let b_body = f_clamp.new_block();
            let b_exit = f_clamp.new_block();
            let src = f_clamp.new_val(Ty::Ptr);
            let dst = f_clamp.new_val(Ty::Ptr);
            let len = f_clamp.new_val(Ty::I64);
            let lo = f_clamp.new_val(Ty::I32);
            let hi = f_clamp.new_val(Ty::I32);
            let zero = f_clamp.new_val(Ty::I64);
            let iv = f_clamp.new_val(Ty::I64);
            let v = f_clamp.new_val(Ty::I32);
            let c_lo = f_clamp.new_val(Ty::I8);
            let s1 = f_clamp.new_val(Ty::I32);
            let c_hi = f_clamp.new_val(Ty::I8);
            let s2 = f_clamp.new_val(Ty::I32);
            let iv_next = f_clamp.new_val(Ty::I64);
            f_clamp.params = vec![
                (AbiReg::Gpr(0), Ty::Ptr, src),
                (AbiReg::Gpr(1), Ty::Ptr, dst),
                (AbiReg::Gpr(2), Ty::I64, len),
                (AbiReg::Gpr(3), Ty::I32, lo),
                (AbiReg::Gpr(4), Ty::I32, hi),
            ];
            f_clamp.blocks[b_pre.index()].insts = vec![
                Inst::Param { dst: src, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: dst, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: lo, ty: Ty::I32, reg: AbiReg::Gpr(3) },
                Inst::Param { dst: hi, ty: Ty::I32, reg: AbiReg::Gpr(4) },
                Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
            ];
            f_clamp.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
            f_clamp.blocks[b_hdr.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, zero), (b_body, iv_next)] }];
            f_clamp.blocks[b_hdr.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: iv,
                rhs: len,
                then_bb: b_body,
                else_bb: b_exit,
            };
            f_clamp.blocks[b_body.index()].insts = vec![
                Inst::LoadIdx { dst: v, ty: Ty::I32, base: src, idx: iv, scale: 2 },
                Inst::ICmp { dst: c_lo, ty: Ty::I32, op: ICmpOp::SLt, lhs: v, rhs: lo },
                Inst::Select { dst: s1, ty: Ty::I32, cond: c_lo, tval: lo, fval: v },
                Inst::ICmp { dst: c_hi, ty: Ty::I32, op: ICmpOp::SGt, lhs: s1, rhs: hi },
                Inst::Select { dst: s2, ty: Ty::I32, cond: c_hi, tval: hi, fval: s1 },
                Inst::StoreIdx { ty: Ty::I32, base: dst, idx: iv, scale: 2, val: s2 },
                Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ];
            f_clamp.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
            f_clamp.blocks[b_exit.index()].term = Terminator::Ret(vec![]);
        }
        let st_clamp = optimize_o3(&mut f_clamp);
        assert_eq!(st_clamp.vectorized_loops, 1);
        let nf_clamp = compile_fn(&f_clamp).expect("compile clamp_i32");

        // 2. BCE + LICM + NEON 4-wide i32 sum(ptr, len, k) -> i32: `sum_i a[i] * (k + 3)`.
        let mut f_sum = SsaFn::new(1, "_mid_sum_i32".into());
        {
            let b_pre = f_sum.new_block();
            let b_hdr = f_sum.new_block();
            let b_chk = f_sum.new_block();
            let b_oob = f_sum.new_block();
            let b_body = f_sum.new_block();
            let b_exit = f_sum.new_block();
            let ptr = f_sum.new_val(Ty::Ptr);
            let len = f_sum.new_val(Ty::I64);
            let k = f_sum.new_val(Ty::I32);
            let z64 = f_sum.new_val(Ty::I64);
            let z32 = f_sum.new_val(Ty::I32);
            let iv = f_sum.new_val(Ty::I64);
            let acc = f_sum.new_val(Ty::I32);
            let inv = f_sum.new_val(Ty::I32);
            let el = f_sum.new_val(Ty::I32);
            let prod = f_sum.new_val(Ty::I32);
            let acc_n = f_sum.new_val(Ty::I32);
            let iv_n = f_sum.new_val(Ty::I64);
            f_sum.params = vec![
                (AbiReg::Gpr(0), Ty::Ptr, ptr),
                (AbiReg::Gpr(1), Ty::I64, len),
                (AbiReg::Gpr(2), Ty::I32, k),
            ];
            f_sum.blocks[b_pre.index()].insts = vec![
                Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: k, ty: Ty::I32, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: z64, ty: Ty::I64, val: 0 },
                Inst::Const { dst: z32, ty: Ty::I32, val: 0 },
            ];
            f_sum.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
            f_sum.blocks[b_hdr.index()].phis = vec![
                Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, z64), (b_body, iv_n)] },
                Phi { dst: acc, ty: Ty::I32, args: vec![(b_pre, z32), (b_body, acc_n)] },
            ];
            f_sum.blocks[b_hdr.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: iv,
                rhs: len,
                then_bb: b_chk,
                else_bb: b_exit,
            };
            f_sum.blocks[b_chk.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: iv,
                rhs: len,
                then_bb: b_body,
                else_bb: b_oob,
            };
            f_sum.blocks[b_oob.index()].term = Terminator::Trap;
            f_sum.blocks[b_body.index()].insts = vec![
                Inst::IntBinImm { dst: inv, ty: Ty::I32, op: IntBinOp::Add, lhs: k, imm: 3 },
                Inst::LoadIdx { dst: el, ty: Ty::I32, base: ptr, idx: iv, scale: 2 },
                Inst::IntBin { dst: prod, ty: Ty::I32, op: IntBinOp::Mul, lhs: el, rhs: inv },
                Inst::IntBin { dst: acc_n, ty: Ty::I32, op: IntBinOp::Add, lhs: acc, rhs: prod },
                Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ];
            f_sum.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
            f_sum.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, acc)]);
        }
        let st_sum = optimize_o3(&mut f_sum);
        assert!(
            f_sum.blocks.iter().all(|b| !matches!(b.term, Terminator::Trap)),
            "redundant loop bounds check must be eliminated (by GVN dominating-branch CSE or loop BCE)"
        );
        assert_eq!(st_sum.vectorized_loops, 1);
        let nf_sum = compile_fn(&f_sum).expect("compile sum_i32");

        // 3. 4x unrolled `i64` dot_product(a, b, len) -> i64.
        let mut f_dot = SsaFn::new(2, "_mid_dot_i64".into());
        {
            let b_pre = f_dot.new_block();
            let b_hdr = f_dot.new_block();
            let b_body = f_dot.new_block();
            let b_exit = f_dot.new_block();
            let a = f_dot.new_val(Ty::Ptr);
            let b = f_dot.new_val(Ty::Ptr);
            let len = f_dot.new_val(Ty::I64);
            let z = f_dot.new_val(Ty::I64);
            let iv = f_dot.new_val(Ty::I64);
            let acc = f_dot.new_val(Ty::I64);
            let ea = f_dot.new_val(Ty::I64);
            let eb = f_dot.new_val(Ty::I64);
            let prod = f_dot.new_val(Ty::I64);
            let acc_n = f_dot.new_val(Ty::I64);
            let iv_n = f_dot.new_val(Ty::I64);
            f_dot.params = vec![
                (AbiReg::Gpr(0), Ty::Ptr, a),
                (AbiReg::Gpr(1), Ty::Ptr, b),
                (AbiReg::Gpr(2), Ty::I64, len),
            ];
            f_dot.blocks[b_pre.index()].insts = vec![
                Inst::Param { dst: a, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ];
            f_dot.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
            f_dot.blocks[b_hdr.index()].phis = vec![
                Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, z), (b_body, iv_n)] },
                Phi { dst: acc, ty: Ty::I64, args: vec![(b_pre, z), (b_body, acc_n)] },
            ];
            f_dot.blocks[b_hdr.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: iv,
                rhs: len,
                then_bb: b_body,
                else_bb: b_exit,
            };
            f_dot.blocks[b_body.index()].insts = vec![
                Inst::LoadIdx { dst: ea, ty: Ty::I64, base: a, idx: iv, scale: 3 },
                Inst::LoadIdx { dst: eb, ty: Ty::I64, base: b, idx: iv, scale: 3 },
                Inst::IntBin { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: ea, rhs: eb },
                Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: prod },
                Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ];
            f_dot.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
            f_dot.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        }
        let _ = optimize_o3(&mut f_dot);
        let nf_dot = compile_fn(&f_dot).expect("compile dot_i64");

        // 4. TCE: self-recursive `sum_to(n, acc)` -> zero-call loop!
        let mut f_tce = SsaFn::new(3, "_mid_tce_sum".into());
        {
            let b0 = f_tce.new_block();
            let b_base = f_tce.new_block();
            let b_rec = f_tce.new_block();
            let n = f_tce.new_val(Ty::I64);
            let acc = f_tce.new_val(Ty::I64);
            let n1 = f_tce.new_val(Ty::I64);
            let acc1 = f_tce.new_val(Ty::I64);
            f_tce.params = vec![(AbiReg::Gpr(0), Ty::I64, n), (AbiReg::Gpr(1), Ty::I64, acc)];
            f_tce.blocks[b0.index()].insts = vec![
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: acc, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            ];
            f_tce.blocks[b0.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: n,
                imm: 0,
                then_bb: b_base,
                else_bb: b_rec,
            };
            f_tce.blocks[b_base.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f_tce.blocks[b_rec.index()].insts = vec![
                Inst::IntBinImm { dst: n1, ty: Ty::I64, op: IntBinOp::Sub, lhs: n, imm: 1 },
                Inst::IntBin { dst: acc1, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: n },
            ];
            f_tce.blocks[b_rec.index()].term = Terminator::TailCall {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::I64, n1), (AbiReg::Gpr(1), Ty::I64, acc1)],
            };
        }
        let st_tce = optimize_o3(&mut f_tce);
        assert_eq!(st_tce.tce_applied, 1);
        let nf_tce = compile_fn(&f_tce).expect("compile tce_sum");
        assert!(nf_tce.unwind.frameless, "TCE loop must be a 0-frame frameless leaf!");

        // 5. Granlund-Montgomery constant div/mod: `(u / 10) * 1000 + (u % 10) + (s / 7) * 10 + (s % 7)`.
        let mut f_div = SsaFn::new(4, "_mid_magic_div".into());
        {
            let b0 = f_div.new_block();
            let u = f_div.new_val(Ty::I64);
            let s = f_div.new_val(Ty::I64);
            let uq = f_div.new_val(Ty::I64);
            let ur = f_div.new_val(Ty::I64);
            let sq = f_div.new_val(Ty::I64);
            let sr = f_div.new_val(Ty::I64);
            let t1 = f_div.new_val(Ty::I64);
            let t2 = f_div.new_val(Ty::I64);
            let t3 = f_div.new_val(Ty::I64);
            let t4 = f_div.new_val(Ty::I64);
            let out = f_div.new_val(Ty::I64);
            f_div.params = vec![(AbiReg::Gpr(0), Ty::I64, u), (AbiReg::Gpr(1), Ty::I64, s)];
            f_div.blocks[b0.index()].insts = vec![
                Inst::Param { dst: u, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: s, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBinImm { dst: uq, ty: Ty::I64, op: IntBinOp::UDiv, lhs: u, imm: 10 },
                Inst::IntBinImm { dst: ur, ty: Ty::I64, op: IntBinOp::URem, lhs: u, imm: 10 },
                Inst::IntBinImm { dst: sq, ty: Ty::I64, op: IntBinOp::SDiv, lhs: s, imm: 7 },
                Inst::IntBinImm { dst: sr, ty: Ty::I64, op: IntBinOp::SRem, lhs: s, imm: 7 },
                Inst::IntBinImm { dst: t1, ty: Ty::I64, op: IntBinOp::Mul, lhs: uq, imm: 1000 },
                Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: ur },
                Inst::IntBinImm { dst: t3, ty: Ty::I64, op: IntBinOp::Mul, lhs: sq, imm: 10 },
                Inst::IntBin { dst: t4, ty: Ty::I64, op: IntBinOp::Add, lhs: t2, rhs: t3 },
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: t4, rhs: sr },
            ];
            f_div.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        }
        let _ = optimize_o3(&mut f_div);
        let nf_div = compile_fn(&f_div).expect("compile magic_div");

        // 6. Exact `compute_bench::clamp_select_loop`: 3-way `if/else if/else` + `abs` + `^ (c >> 3)` ->
        //    branchless `Select` + 4x-unrolled 2x`i64` NEON (`VecUnOp::Abs` + 4 `VecLoad`s + 4 accumulators)!
        let mut f_cbench = SsaFn::new(5, "_mid_cbench_clamp".into());
        {
            let b_pre = f_cbench.new_block();
            let b_hdr = f_cbench.new_block();
            let b_load = f_cbench.new_block();
            let b_lo = f_cbench.new_block();
            let b_mid = f_cbench.new_block();
            let b_hi = f_cbench.new_block();
            let b_else = f_cbench.new_block();
            let b_cmerge = f_cbench.new_block();
            let b_neg = f_cbench.new_block();
            let b_abs_merge = f_cbench.new_block();
            let b_exit = f_cbench.new_block();
            let ptr = f_cbench.new_val(Ty::Ptr);
            let len = f_cbench.new_val(Ty::I64);
            let z = f_cbench.new_val(Ty::I64);
            let iv = f_cbench.new_val(Ty::I64);
            let acc = f_cbench.new_val(Ty::I64);
            let v = f_cbench.new_val(Ty::I64);
            let c_lo = f_cbench.new_val(Ty::I64);
            let c_hi = f_cbench.new_val(Ty::I64);
            let c = f_cbench.new_val(Ty::I64);
            let neg_c = f_cbench.new_val(Ty::I64);
            let abs_v = f_cbench.new_val(Ty::I64);
            let sh = f_cbench.new_val(Ty::I64);
            let xr = f_cbench.new_val(Ty::I64);
            let acc_n = f_cbench.new_val(Ty::I64);
            let iv_n = f_cbench.new_val(Ty::I64);
            f_cbench.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, len)];
            f_cbench.blocks[b_pre.index()].insts = vec![
                Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            ];
            f_cbench.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
            f_cbench.blocks[b_hdr.index()].phis = vec![
                Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, z), (b_abs_merge, iv_n)] },
                Phi { dst: acc, ty: Ty::I64, args: vec![(b_pre, z), (b_abs_merge, acc_n)] },
            ];
            f_cbench.blocks[b_hdr.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: iv,
                rhs: len,
                then_bb: b_load,
                else_bb: b_exit,
            };
            f_cbench.blocks[b_load.index()].insts = vec![Inst::LoadIdx { dst: v, ty: Ty::I64, base: ptr, idx: iv, scale: 3 }];
            f_cbench.blocks[b_load.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::SLt,
                lhs: v,
                imm: (-500i64) as u64,
                then_bb: b_lo,
                else_bb: b_mid,
            };
            f_cbench.blocks[b_lo.index()].insts = vec![Inst::Const { dst: c_lo, ty: Ty::I64, val: (-500i64) as u64 }];
            f_cbench.blocks[b_lo.index()].term = Terminator::Jump(b_cmerge);
            f_cbench.blocks[b_mid.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::SGt,
                lhs: v,
                imm: 500,
                then_bb: b_hi,
                else_bb: b_else,
            };
            f_cbench.blocks[b_hi.index()].insts = vec![Inst::Const { dst: c_hi, ty: Ty::I64, val: 500 }];
            f_cbench.blocks[b_hi.index()].term = Terminator::Jump(b_cmerge);
            f_cbench.blocks[b_else.index()].term = Terminator::Jump(b_cmerge);
            f_cbench.blocks[b_cmerge.index()].phis = vec![Phi {
                dst: c,
                ty: Ty::I64,
                args: vec![(b_lo, c_lo), (b_hi, c_hi), (b_else, v)],
            }];
            f_cbench.blocks[b_cmerge.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::SLt,
                lhs: c,
                imm: 0,
                then_bb: b_neg,
                else_bb: b_abs_merge,
            };
            f_cbench.blocks[b_neg.index()].insts = vec![Inst::IntUn { dst: neg_c, ty: Ty::I64, op: IntUnOp::Neg, src: c }];
            f_cbench.blocks[b_neg.index()].term = Terminator::Jump(b_abs_merge);
            f_cbench.blocks[b_abs_merge.index()].phis = vec![Phi {
                dst: abs_v,
                ty: Ty::I64,
                args: vec![(b_neg, neg_c), (b_cmerge, c)],
            }];
            f_cbench.blocks[b_abs_merge.index()].insts = vec![
                Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::AShr, lhs: c, imm: 3 },
                Inst::IntBin { dst: xr, ty: Ty::I64, op: IntBinOp::Xor, lhs: abs_v, rhs: sh },
                Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: xr },
                Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ];
            f_cbench.blocks[b_abs_merge.index()].term = Terminator::Jump(b_hdr);
            f_cbench.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        }
        let st_cbench = optimize_o3(&mut f_cbench);
        assert_eq!(st_cbench.vectorized_loops, 1, "compute_bench clamp_select_loop MUST 4x NEON-vectorize!");
        assert!(
            f_cbench.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(
                i,
                Inst::VecUn { elem: VecElem::I64, op: VecUnOp::Abs, .. }
            ))),
            "clamp_select_loop must emit native ARM64 NEON abs.2d"
        );
        let nf_cbench = compile_fn(&f_cbench).expect("compile cbench_clamp");
        assert!(nf_cbench.unwind.frameless, "4x NEON clamp_select_loop must be a 0-byte frameless leaf!");

        // Load all 6 optimized NativeFns into Apple Silicon MAP_JIT and execute!
        let ctx = MetalContext::host_only();
        let fns: Vec<(&str, NativeFn)> = vec![
            ("_mid_clamp_i32", nf_clamp),
            ("_mid_sum_i32", nf_sum),
            ("_mid_dot_i64", nf_dot),
            ("_mid_tce_sum", nf_tce),
            ("_mid_magic_div", nf_div),
            ("_mid_cbench_clamp", nf_cbench),
        ];
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: fns.len(), blocks: 8 }).expect("ModuleBuf");
        let mut names: Vec<Box<str>> = Vec::new();
        let mut native_fns: Vec<Option<NativeFn>> = Vec::new();
        for (name, nf) in fns {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            names.push(name.into());
            native_fns.push(Some(nf));
        }
        m.names = names;
        m.native_fns = native_fns;
        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");

        // Verify 1: NEON clamp_i32 across non-multiple-of-4 lengths + overlapping alias fallback!
        let clamp_fn: extern "C" fn(*const i32, *mut i32, usize, i32, i32) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_mid_clamp_i32")).unwrap() as usize) };
        for n in [0usize, 1, 2, 3, 4, 5, 7, 15, 16, 17, 63] {
            let src: Vec<i32> = (0..n).map(|i| (i as i32 * 13) - 100).collect();
            let mut dst = vec![0i32; n];
            let want: Vec<i32> = src.iter().map(|&x| x.clamp(-25, 40)).collect();
            clamp_fn(src.as_ptr(), dst.as_mut_ptr(), n, -25, 40);
            assert_eq!(dst, want, "clamp_i32 disjoint mismatch for n={n}");
        }
        // Overlapping buffers (`dst = buf[1..]`, `src = buf[0..]`): runtime alias guard MUST take scalar path!
        {
            let mut buf: Vec<i32> = (0..20).map(|i| i * 10 - 50).collect();
            let mut want = buf.clone();
            for i in 0..16 {
                want[i + 1] = want[i].clamp(-20, 30);
            }
            clamp_fn(buf.as_ptr(), unsafe { buf.as_mut_ptr().add(1) }, 16, -20, 30);
            assert_eq!(buf, want, "clamp_i32 overlapping alias guard mismatch!");
        }

        // Verify 2: BCE + LICM + NEON 4-wide i32 sum!
        let sum_fn: extern "C" fn(*const i32, usize, i32) -> i32 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_mid_sum_i32")).unwrap() as usize) };
        for n in [0usize, 1, 3, 4, 5, 11, 33] {
            let a: Vec<i32> = (0..n).map(|i| (i as i32) * 7 - 20).collect();
            let k = 4i32;
            let want: i32 = a.iter().fold(0i32, |acc, &x| acc.wrapping_add(x.wrapping_mul(k.wrapping_add(3))));
            assert_eq!(sum_fn(a.as_ptr(), n, k), want, "sum_i32 mismatch for n={n}");
        }

        // Verify 3: 4x unrolled i64 dot product across tail lengths!
        let dot_fn: extern "C" fn(*const i64, *const i64, usize) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_mid_dot_i64")).unwrap() as usize) };
        for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 31] {
            let a: Vec<i64> = (0..n).map(|i| (i as i64) * 3 - 10).collect();
            let b: Vec<i64> = (0..n).map(|i| (i as i64) * 5 + 2).collect();
            let want: i64 = a.iter().zip(b.iter()).fold(0i64, |acc, (&x, &y)| acc.wrapping_add(x.wrapping_mul(y)));
            assert_eq!(dot_fn(a.as_ptr(), b.as_ptr(), n), want, "dot_i64 mismatch for n={n}");
        }

        // Verify 4: TCE recursive sum_to(n, 0) for n = 100_000 (would overflow stack if not TCE'd!).
        let tce_fn: extern "C" fn(i64, i64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_mid_tce_sum")).unwrap() as usize) };
        assert_eq!(tce_fn(0, 5), 5);
        assert_eq!(tce_fn(100_000, 0), 100_000i64 * 100_001 / 2);

        // Verify 5: Granlund-Montgomery constant UDiv/URem/SDiv/SRem on Apple Silicon!
        let div_fn: extern "C" fn(u64, i64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_mid_magic_div")).unwrap() as usize) };
        for (u, s) in [
            (0u64, 0i64),
            (7, -7),
            (10, -1),
            (99, 100),
            (123_456_789, -987_654_321),
            (u64::MAX, i64::MIN + 1),
            (u64::MAX - 1, i64::MAX),
        ] {
            let want = (u / 10).wrapping_mul(1000).wrapping_add(u % 10) as i64;
            let want = want.wrapping_add((s / 7).wrapping_mul(10)).wrapping_add(s % 7);
            assert_eq!(div_fn(u, s), want, "magic_div mismatch for u={u}, s={s}");
        }

        // Verify 6: 4x-unrolled 2x`i64` NEON `compute_bench::clamp_select_loop` across all tail lengths!
        let cbench_fn: extern "C" fn(*const i64, usize) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_mid_cbench_clamp")).unwrap() as usize) };
        for n in [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 128] {
            let mut s: u64 = 0x1234_5678_9ABC_DEF0;
            let buf: Vec<i64> = (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((s >> 32) as i32 as i64) % 1024
                })
                .collect();
            let mut want = 0i64;
            for &v in &buf {
                let c = if v < -500 { -500 } else if v > 500 { 500 } else { v };
                let abs_v = if c < 0 { -c } else { c };
                want = want.wrapping_add(abs_v ^ (c >> 3));
            }
            assert_eq!(cbench_fn(buf.as_ptr(), n), want, "cbench_clamp mismatch for n={n}");
        }
    }

    #[test]
    fn licm_hoists_invariant_slot_load_and_pre_deref_field_load_from_loop_body() {
        let mut f = SsaFn::new(0, "licm_body_loads".into());
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_exit = f.new_block();
        let table = f.new_val(Ty::Ptr);
        let n = f.new_val(Ty::I64);
        let z = f.new_val(Ty::I64);
        let pre_mask = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let body_mask = f.new_val(Ty::I64);
        let slot_val = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        let acc_n = f.new_val(Ty::I64);
        let iv_n = f.new_val(Ty::I64);
        let sl = f.new_slot(8, 8, 0);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, table), (AbiReg::Gpr(1), Ty::I64, n)];
        f.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: table, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            Inst::SlotStore { ty: Ty::I64, slot: sl, off: 0, val: n },
            // Pre-loop dereference proves `(table, 8)` is valid/mapped!
            Inst::Load { dst: pre_mask, ty: Ty::I64, ptr: table, off: 8 },
        ];
        f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, z), (b_body, iv_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b_pre, pre_mask), (b_body, acc_n)] },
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
            Inst::Load { dst: body_mask, ty: Ty::I64, ptr: table, off: 8 },
            Inst::SlotLoad { dst: slot_val, ty: Ty::I64, slot: sl, off: 0 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Xor, lhs: body_mask, rhs: slot_val },
            Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: s1 },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let st = run(&mut f, &OptConfig::for_mode(2));
        assert!(st.changed);
        assert!(f.verify().is_ok());
        assert!(
            f.blocks[b_pre.index()].insts.iter().any(|i| i.dst() == Some(body_mask)),
            "proven-dereferenceable loop-body Load(table, 8) must hoist into preheader"
        );
        assert!(
            f.blocks[b_pre.index()].insts.iter().any(|i| i.dst() == Some(slot_val)),
            "loop-body SlotLoad must hoist into preheader"
        );
        assert!(
            f.blocks[b_pre.index()].insts.iter().any(|i| i.dst() == Some(s1)),
            "pure op depending on hoisted loads must also hoist into preheader"
        );
    }

    #[test]
    fn licm_nested_inner_preheader_is_tracked_in_outer_loop_and_never_hoists_use_before_def() {
        // Models the `-O3` nested-loop bug (`HashMap::extend` / `DroplessArena::alloc_raw`):
        // Inner loop has 2 outside predecessors inside the outer loop, so inner LICM allocates a fresh
        // `pre_inner` block and hoists `y1..y6` there (leaving `y7 = y6 + 1` in `b_in_body` due to the
        // 6-pass cap). Outer LICM MUST know `pre_inner` is inside the outer loop and MUST NOT hoist
        // `y7` into `b_pre_out` above `y6`!
        let mut f = SsaFn::new(0, "licm_nested_preheader_dom".into());
        let b_pre_out = f.new_block();
        let b_out_hdr = f.new_block();
        let b_br_a = f.new_block();
        let b_br_b = f.new_block();
        let b_in_hdr = f.new_block();
        let b_in_body = f.new_block();
        let b_out_latch = f.new_block();
        let b_exit = f.new_block();

        let n = f.new_val(Ty::I64);
        let flag = f.new_val(Ty::I8);
        let z = f.new_val(Ty::I64);
        let out_iv = f.new_val(Ty::I64);
        let out_acc = f.new_val(Ty::I64);
        let in_iv = f.new_val(Ty::I64);
        let in_acc = f.new_val(Ty::I64);
        let va = f.new_val(Ty::I64);
        let vb = f.new_val(Ty::I64);
        let in_seed = f.new_val(Ty::I64);
        let ys: Vec<Val> = (0..7).map(|_| f.new_val(Ty::I64)).collect();
        let in_acc_n = f.new_val(Ty::I64);
        let in_iv_n = f.new_val(Ty::I64);
        let out_iv_n = f.new_val(Ty::I64);

        f.params = vec![(AbiReg::Gpr(0), Ty::I64, n), (AbiReg::Gpr(1), Ty::I8, flag)];
        f.blocks[b_pre_out.index()].insts = vec![
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: flag, ty: Ty::I8, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b_pre_out.index()].term = Terminator::Jump(b_out_hdr);

        f.blocks[b_out_hdr.index()].phis = vec![
            Phi { dst: out_iv, ty: Ty::I64, args: vec![(b_pre_out, z), (b_out_latch, out_iv_n)] },
            Phi { dst: out_acc, ty: Ty::I64, args: vec![(b_pre_out, z), (b_out_latch, in_acc)] },
        ];
        let cond_out = f.new_val(Ty::I8);
        f.blocks[b_out_hdr.index()].insts = vec![Inst::ICmp {
            dst: cond_out,
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: out_iv,
            rhs: n,
        }];
        let b_split = f.new_block();
        f.blocks[b_out_hdr.index()].term = Terminator::BrIf { cond: cond_out, then_bb: b_split, else_bb: b_exit };

        f.blocks[b_split.index()].term = Terminator::BrIf { cond: flag, then_bb: b_br_a, else_bb: b_br_b };
        f.blocks[b_br_a.index()].insts = vec![Inst::IntBinImm {
            dst: va,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: out_iv,
            imm: 1,
        }];
        f.blocks[b_br_a.index()].term = Terminator::Jump(b_in_hdr);
        f.blocks[b_br_b.index()].insts = vec![Inst::IntBinImm {
            dst: vb,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: out_iv,
            imm: 2,
        }];
        f.blocks[b_br_b.index()].term = Terminator::Jump(b_in_hdr);

        f.blocks[b_in_hdr.index()].phis = vec![
            Phi { dst: in_iv, ty: Ty::I64, args: vec![(b_br_a, z), (b_br_b, z), (b_in_body, in_iv_n)] },
            Phi { dst: in_acc, ty: Ty::I64, args: vec![(b_br_a, out_acc), (b_br_b, out_acc), (b_in_body, in_acc_n)] },
            Phi { dst: in_seed, ty: Ty::I64, args: vec![(b_br_a, va), (b_br_b, vb), (b_in_body, in_seed)] },
        ];
        f.blocks[b_in_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: in_iv,
            rhs: n,
            then_bb: b_in_body,
            else_bb: b_out_latch,
        };

        // Place a 7-step chain `y0 -> y1 -> ... -> y6` in reverse block order across `b_in_body` and `b_in_hdr`
        // so inner LICM's 6-pass fixed point hoists `y0..y5` into freshly-created `pre_inner` and leaves `y6`
        // (which uses `y5` defined in `pre_inner`) inside `b_in_body`!
        let b_in_mid = f.new_block();
        f.blocks[b_in_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: in_iv,
            rhs: n,
            then_bb: b_in_mid,
            else_bb: b_out_latch,
        };
        // Put `y6 = y5 + 1` in `b_in_mid` (earlier in block order!) and `y5..y0` reversed in `b_in_body`?
        // Actually even simpler: put `y0..y6` in reverse instruction order inside `b_in_body` (`y6` first is invalid SSA,
        // so place `y0..y5` in `b_in_body` and `y6` in `b_in_body` — forward order hoists all 7 in 1 pass, whereas
        // putting `y0` in `b_in_body` (higher block id) and `y1`..`y6` in descending block ids isn't valid either unless
        // `b_in_body` comes after `b_in_mid` in `ordered_blocks`! Wait: `ordered_blocks` sorts by block ID ascending!).
        // Create 7 chain blocks with DESCENDING block IDs so `b_chain[6]` (defining `y6`) has the LOWEST ID and
        // `b_chain[0]` (defining `y0` from `out_iv`) has the HIGHEST ID -> each pass of inner LICM hoists exactly 1!
        let mut chain_bbs: Vec<BlockId> = (0..7).map(|_| f.new_block()).collect();
        chain_bbs.reverse(); // `chain_bbs[0]` has highest BlockId, `chain_bbs[6]` has lowest BlockId!
        f.blocks[b_in_mid.index()].term = Terminator::Jump(chain_bbs[0]);
        for k in 0..7 {
            let src = if k == 0 { out_iv } else { ys[k - 1] };
            f.blocks[chain_bbs[k].index()].insts = vec![Inst::IntBinImm {
                dst: ys[k],
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: src,
                imm: (k as u64) + 0x28,
            }];
            let next_bb = if k + 1 < 7 { chain_bbs[k + 1] } else { b_in_body };
            f.blocks[chain_bbs[k].index()].term = Terminator::Jump(next_bb);
        }
        let s1 = f.new_val(Ty::I64);
        f.blocks[b_in_body.index()].insts = vec![
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Xor, lhs: ys[6], rhs: in_seed },
            Inst::IntBin { dst: in_acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: in_acc, rhs: s1 },
            Inst::IntBinImm { dst: in_iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: in_iv, imm: 1 },
        ];
        f.blocks[b_in_body.index()].term = Terminator::Jump(b_in_hdr);

        f.blocks[b_out_latch.index()].insts = vec![Inst::IntBinImm {
            dst: out_iv_n,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: out_iv,
            imm: 1,
        }];
        f.blocks[b_out_latch.index()].term = Terminator::Jump(b_out_hdr);
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_acc)]);

        let blocks_before = f.blocks.len();
        let st = run(&mut f, &OptConfig::for_mode(2));
        assert!(st.changed);
        assert!(f.blocks.len() > blocks_before, "inner LICM must have allocated a fresh inner preheader");
        assert!(f.verify().is_ok());

        // Strict SSA dominance check: EVERY use in EVERY reachable block must be dominated by its def block!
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
        for (bi, b) in f.blocks.iter().enumerate() {
            let bid = BlockId(bi as u32);
            if !dom.is_reachable(bid) {
                continue;
            }
            for inst in &b.insts {
                inst.for_each_use(|u| {
                    let db = def_blk[u.index()].expect("used val must be defined");
                    assert!(
                        dom.dominates(db, bid),
                        "SSA dominance violation: v{} defined in bb{} does NOT dominate use in bb{}!",
                        u.0,
                        db.0,
                        bid.0
                    );
                });
            }
            b.term.for_each_use(|u| {
                let db = def_blk[u.index()].expect("used val must be defined");
                assert!(
                    dom.dominates(db, bid),
                    "SSA dominance violation in term: v{} defined in bb{} does NOT dominate bb{}!",
                    u.0,
                    db.0,
                    bid.0
                );
            });
        }
        // `ys[6]` depends on `out_iv` (defined in outer loop) and MUST NOT be hoisted to `b_pre_out`!
        assert!(
            !f.blocks[b_pre_out.index()].insts.iter().any(|i| i.dst() == Some(ys[6])),
            "y6 depends on outer loop IV and must NEVER be hoisted into outer preheader!"
        );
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
            f.blocks[b_pre.index()].insts.iter().any(|i| i.dst() == Some(scalar_inv)),
            "scalar invariant op must still hoist to preheader"
        );
        assert!(
            !f.blocks[b_pre.index()].insts.iter().any(|i| i.dst() == Some(splat)),
            "V128 VecSplat must NOT hoist above a Call in the loop (zero callee-saved Q regs on ARM64!)"
        );
    }

    #[test]
    fn wave67_loop_rotation_ivsr_and_4x_countdown_unroll_live_arm64_jit() {
        use crate::emit_a64::compile_fn;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf, NativeFn};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{OP_RET, TY_I8};
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        fn assert_ssa_dominance(f: &SsaFn) {
            f.verify().expect("SSA verify failed");
            let dom = DomTree::compute(f);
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
                        assert!(
                            dom.dominates(db, pred),
                            "Phi dominance violation in bb{bi}: v{} (bb{}) does not dominate pred bb{}",
                            v.0,
                            db.0,
                            pred.0
                        );
                    }
                }
                for inst in &b.insts {
                    inst.for_each_use(|u| {
                        let db = def_blk[u.index()].expect("used val must be defined");
                        assert!(
                            dom.dominates(db, bid),
                            "Inst dominance violation in bb{bi}: v{} (bb{}) does not dominate bb{bi}",
                            u.0,
                            db.0
                        );
                    });
                }
                b.term.for_each_use(|u| {
                    let db = def_blk[u.index()].expect("term use must be defined");
                    assert!(
                        dom.dominates(db, bid),
                        "Term dominance violation in bb{bi}: v{} (bb{}) does not dominate bb{bi}",
                        u.0,
                        db.0
                    );
                });
            }
        }

        fn optimize_mode(f: &mut SsaFn, mode: u8) -> LoopOptStats {
            let cfg = OptConfig::for_mode(mode);
            let rounds = if mode >= 3 { 2 } else { 1 };
            let mut tot = LoopOptStats::default();
            for _ in 0..rounds {
                crate::sccp::run(f);
                crate::gvn::run(f, cfg.opt_mode);
                crate::mem_opt::run(f);
                let ls = run(f, &cfg);
                tot.changed |= ls.changed;
                tot.vectorized_loops += ls.vectorized_loops;
                tot.bce_removed += ls.bce_removed;
                tot.tce_applied += ls.tce_applied;
                assert_ssa_dominance(f);
            }
            crate::sccp::run(f);
            crate::gvn::run(f, cfg.opt_mode);
            crate::layout::order_blocks(f);
            assert_ssa_dominance(f);
            tot
        }

        // 1. Loop Rotation with Fibonacci-style Phi-swap (`a = phi(1, b); b = phi(2, (a ^ b) + i)`), `-O2`:
        //    Verifies top-tested 2-block loop rotates to a 1-block bottom-tested self-loop (1 branch/iter)!
        let mut f_rot = SsaFn::new(0, "_w67_rot_fib".into());
        {
            let b_pre = f_rot.new_block();
            let b_hdr = f_rot.new_block();
            let b_body = f_rot.new_block();
            let b_exit = f_rot.new_block();
            let n = f_rot.new_val(Ty::I64);
            let c0 = f_rot.new_val(Ty::I64);
            let c1 = f_rot.new_val(Ty::I64);
            let c2 = f_rot.new_val(Ty::I64);
            let iv = f_rot.new_val(Ty::I64);
            let a = f_rot.new_val(Ty::I64);
            let b = f_rot.new_val(Ty::I64);
            let x = f_rot.new_val(Ty::I64);
            let b_next = f_rot.new_val(Ty::I64);
            let iv_next = f_rot.new_val(Ty::I64);
            f_rot.params = vec![(AbiReg::Gpr(0), Ty::I64, n)];
            f_rot.blocks[b_pre.index()].insts = vec![
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
                Inst::Const { dst: c2, ty: Ty::I64, val: 2 },
            ];
            f_rot.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
            f_rot.blocks[b_hdr.index()].phis = vec![
                Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, c0), (b_body, iv_next)] },
                Phi { dst: a, ty: Ty::I64, args: vec![(b_pre, c1), (b_body, b)] },
                Phi { dst: b, ty: Ty::I64, args: vec![(b_pre, c2), (b_body, b_next)] },
            ];
            f_rot.blocks[b_hdr.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: iv,
                rhs: n,
                then_bb: b_body,
                else_bb: b_exit,
            };
            f_rot.blocks[b_body.index()].insts = vec![
                Inst::IntBin { dst: x, ty: Ty::I64, op: IntBinOp::Xor, lhs: a, rhs: b },
                Inst::IntBin { dst: b_next, ty: Ty::I64, op: IntBinOp::Add, lhs: x, rhs: iv },
                Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ];
            f_rot.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
            f_rot.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, a)]);
        }
        optimize_mode(&mut f_rot, 2);
        let rot_loops = find_loops(&mut f_rot);
        assert_eq!(rot_loops.len(), 1);
        assert_eq!(
            rot_loops[0].body.len(),
            1,
            "top-tested counted loop must rotate to a 1-block bottom-tested self-loop (1 branch/iter)!"
        );

        // 2. IVSR + Loop Rotation (`fxhash_mix`-style: `x = i * k; h = (h ^ x) * 0x517cc1b727220a95`) at `-O2`:
        //    Verifies `Mul(i, k)` is strength-reduced into a shadow IV `s += k` (leaving only 1 Mul in the loop!)
        //    AND rotated into a 1-block bottom-tested loop!
        let mut f_ivsr = SsaFn::new(1, "_w67_ivsr_mix".into());
        {
            let b_pre = f_ivsr.new_block();
            let b_hdr = f_ivsr.new_block();
            let b_body = f_ivsr.new_block();
            let b_exit = f_ivsr.new_block();
            let n = f_ivsr.new_val(Ty::I64);
            let k = f_ivsr.new_val(Ty::I64);
            let seed = f_ivsr.new_val(Ty::I64);
            let c0 = f_ivsr.new_val(Ty::I64);
            let iv = f_ivsr.new_val(Ty::I64);
            let h = f_ivsr.new_val(Ty::I64);
            let prod = f_ivsr.new_val(Ty::I64);
            let x = f_ivsr.new_val(Ty::I64);
            let h_next = f_ivsr.new_val(Ty::I64);
            let iv_next = f_ivsr.new_val(Ty::I64);
            f_ivsr.params = vec![
                (AbiReg::Gpr(0), Ty::I64, n),
                (AbiReg::Gpr(1), Ty::I64, k),
                (AbiReg::Gpr(2), Ty::I64, seed),
            ];
            f_ivsr.blocks[b_pre.index()].insts = vec![
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: k, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: seed, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            ];
            f_ivsr.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
            f_ivsr.blocks[b_hdr.index()].phis = vec![
                Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, c0), (b_body, iv_next)] },
                Phi { dst: h, ty: Ty::I64, args: vec![(b_pre, seed), (b_body, h_next)] },
            ];
            f_ivsr.blocks[b_hdr.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: iv,
                rhs: n,
                then_bb: b_body,
                else_bb: b_exit,
            };
            f_ivsr.blocks[b_body.index()].insts = vec![
                Inst::IntBin { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: iv, rhs: k },
                Inst::IntBin { dst: x, ty: Ty::I64, op: IntBinOp::Xor, lhs: h, rhs: prod },
                Inst::IntBinImm { dst: h_next, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, imm: 0x517c_c1b7_2722_0a95 },
                Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ];
            f_ivsr.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
            f_ivsr.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, h)]);
        }
        optimize_mode(&mut f_ivsr, 2);
        let ivsr_loops = find_loops(&mut f_ivsr);
        assert_eq!(ivsr_loops.len(), 1);
        assert_eq!(ivsr_loops[0].body.len(), 1, "ivsr_mix must rotate to a 1-block bottom-tested loop!");
        let loop_bb = &f_ivsr.blocks[ivsr_loops[0].header.index()];
        let muls_in_loop = loop_bb
            .insts
            .iter()
            .filter(|i| matches!(i, Inst::IntBin { op: IntBinOp::Mul, .. } | Inst::IntBinImm { op: IntBinOp::Mul, .. }))
            .count();
        assert_eq!(
            muls_in_loop, 1,
            "IVSR must eliminate `iv * k` leaving ONLY the 1 hash `Mul` in the loop body!"
        );

        // 3. `tco_collatz_sum(n, acc)` at `-O3`:
        //    Recursive tail call -> TCE -> IVSR (`n * 3` -> shadow IV `s -= 3`, 0 Muls!) ->
        //    4x Countdown Unrolling with 4 independent split accumulators -> 0-byte frameless leaf!
        let mut f_collatz = SsaFn::new(2, "_w67_tco_collatz".into());
        {
            let b0 = f_collatz.new_block();
            let b_done = f_collatz.new_block();
            let b_step = f_collatz.new_block();
            let n = f_collatz.new_val(Ty::I64);
            let acc = f_collatz.new_val(Ty::I64);
            let bit = f_collatz.new_val(Ty::I64);
            let is_even = f_collatz.new_val(Ty::I8);
            let half = f_collatz.new_val(Ty::I64);
            let n3 = f_collatz.new_val(Ty::I64);
            let odd = f_collatz.new_val(Ty::I64);
            let chosen = f_collatz.new_val(Ty::I64);
            let acc_next = f_collatz.new_val(Ty::I64);
            let n_next = f_collatz.new_val(Ty::I64);
            f_collatz.params = vec![(AbiReg::Gpr(0), Ty::I64, n), (AbiReg::Gpr(1), Ty::I64, acc)];
            f_collatz.blocks[b0.index()].insts = vec![
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: acc, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            ];
            f_collatz.blocks[b0.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: n,
                imm: 0,
                then_bb: b_done,
                else_bb: b_step,
            };
            f_collatz.blocks[b_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
            f_collatz.blocks[b_step.index()].insts = vec![
                Inst::IntBinImm { dst: bit, ty: Ty::I64, op: IntBinOp::And, lhs: n, imm: 1 },
                Inst::ICmpImm { dst: is_even, ty: Ty::I64, op: ICmpOp::Eq, lhs: bit, imm: 0 },
                Inst::IntBinImm { dst: half, ty: Ty::I64, op: IntBinOp::LShr, lhs: n, imm: 1 },
                Inst::IntBinImm { dst: n3, ty: Ty::I64, op: IntBinOp::Mul, lhs: n, imm: 3 },
                Inst::IntBinImm { dst: odd, ty: Ty::I64, op: IntBinOp::Add, lhs: n3, imm: 1 },
                Inst::Select { dst: chosen, ty: Ty::I64, cond: is_even, tval: half, fval: odd },
                Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: chosen },
                Inst::IntBinImm { dst: n_next, ty: Ty::I64, op: IntBinOp::Sub, lhs: n, imm: 1 },
            ];
            f_collatz.blocks[b_step.index()].term = Terminator::TailCall {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, n_next), (AbiReg::Gpr(1), Ty::I64, acc_next)],
            };
        }
        let st_collatz = optimize_mode(&mut f_collatz, 3);
        assert_eq!(st_collatz.tce_applied, 1, "tco_collatz must TCE!");
        // Unrolled main loop must have 4 split accumulators + 0 Muls (n * 3 strength-reduced to s -= 3)!
        let has_4x_split_acc_zero_mul = f_collatz.blocks.iter().any(|b| {
            b.loop_depth >= 1
                && b.phis.len() >= 6
                && b.insts
                    .iter()
                    .filter(|i| matches!(i, Inst::Select { .. }))
                    .count()
                    == 4
                && !b.insts.iter().any(|i| {
                    matches!(i, Inst::IntBin { op: IntBinOp::Mul, .. } | Inst::IntBinImm { op: IntBinOp::Mul, .. })
                })
        });
        assert!(
            has_4x_split_acc_zero_mul,
            "tco_collatz must 4x-unroll with 4 split accumulators and 0 Muls inside the hot loop!"
        );

        // Compile all 3 to native ARM64 machine code and execute LIVE on Apple Silicon MAP_JIT!
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 3, blocks: 8 }).expect("ModuleBuf");
        let mut names: Vec<Box<str>> = Vec::new();
        let mut native_fns: Vec<Option<NativeFn>> = Vec::new();
        for (idx, f_opt) in [&f_rot, &f_ivsr, &f_collatz].iter().enumerate() {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
            let nf = compile_fn(f_opt).unwrap_or_else(|| panic!("compile_fn {} failed", f_opt.name));
            if idx == 2 {
                assert!(nf.unwind.frameless, "4x-unrolled tco_collatz must be a 0-byte frameless leaf!");
            }
            names.push(f_opt.name.as_str().into());
            native_fns.push(Some(nf));
        }
        m.names = names;
        m.native_fns = native_fns;
        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");

        // Live exec 1: `_w67_rot_fib`
        let rot_fn: extern "C" fn(u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w67_rot_fib")).unwrap() as usize) };
        for n in [0u64, 1, 2, 3, 7, 15, 50] {
            let (mut a, mut b) = (1u64, 2u64);
            for i in 0..n {
                let nb = (a ^ b).wrapping_add(i);
                a = b;
                b = nb;
            }
            assert_eq!(rot_fn(n), a, "rot_fib mismatch for n={n}");
        }

        // Live exec 2: `_w67_ivsr_mix`
        let ivsr_fn: extern "C" fn(u64, u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w67_ivsr_mix")).unwrap() as usize) };
        for &(n, k, seed) in &[
            (0u64, 7u64, 0x1234u64),
            (1, 7, 0x1234),
            (2, 0, 0xdeadbeef),
            (7, 13, 0x5555),
            (100, 0x9E37_79B9_7F4A_7C15, 0xCAFE_BABE),
            (1024, 31, 0x1111_2222_3333_4444),
        ] {
            let mut h = seed;
            for i in 0..n {
                h = (h ^ i.wrapping_mul(k)).wrapping_mul(0x517c_c1b7_2722_0a95);
            }
            assert_eq!(ivsr_fn(n, k, seed), h, "ivsr_mix mismatch for n={n}, k={k}");
        }

        // Live exec 3: `_w67_tco_collatz`
        let collatz_fn: extern "C" fn(u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w67_tco_collatz")).unwrap() as usize) };
        for &(n, init_acc) in &[
            (0u64, 42u64),
            (1, 0),
            (2, 7),
            (3, 13),
            (4, 0),
            (5, 99),
            (7, 1),
            (8, 2),
            (9, 3),
            (15, 0),
            (16, 0),
            (17, 123),
            (100, 0),
            (10_000, 0xABCD),
        ] {
            let mut want = init_acc;
            let mut cur = n;
            while cur != 0 {
                let step = if (cur & 1) == 0 {
                    cur >> 1
                } else {
                    cur.wrapping_mul(3).wrapping_add(1)
                };
                want = want.wrapping_add(step);
                cur -= 1;
            }
            assert_eq!(collatz_fn(n, init_acc), want, "tco_collatz mismatch for n={n}, acc={init_acc}");
        }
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
    fn licm_hoists_invariant_load_across_readonly_call() {
        let mut f = SsaFn::new(0, "licm_ro_call".into());
        let b_pre = f.new_block();
        let b_hdr = f.new_block();
        let b_exit = f.new_block();
        let ptr = f.new_val(Ty::Ptr);
        let n = f.new_val(Ty::I64);
        let z = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let ld = f.new_val(Ty::I64);
        let cr = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);
        let acc_n = f.new_val(Ty::I64);
        let iv_n = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, n)];
        f.blocks[b_pre.index()].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, z), (b_hdr, iv_n)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b_pre, z), (b_hdr, acc_n)] },
        ];
        f.blocks[b_hdr.index()].insts = vec![
            Inst::Load { dst: ld, ty: Ty::I64, ptr, off: 8 },
            Inst::Call(Box::new(crate::ir::CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, iv)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, cr)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: ld, rhs: cr },
            Inst::IntBin { dst: acc_n, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: sum },
            Inst::IntBinImm { dst: iv_n, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[b_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv_n,
            rhs: n,
            then_bb: b_hdr,
            else_bb: b_exit,
        };
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc_n)]);

        let attrs = vec![FnAttrs::from_bits(0), FnAttrs::from_bits(FnAttrs::NO_UNWIND | FnAttrs::READ_ONLY)];
        let st = run_with_attrs(&mut f, &OptConfig::for_mode(2), Some(&attrs));
        assert!(st.changed);
        assert!(f.verify().is_ok());
        assert!(
            f.blocks[b_pre.index()].insts.iter().any(|i| matches!(i, Inst::Load { dst, .. } if *dst == ld)),
            "invariant Load must hoist into preheader across READ_ONLY call!"
        );
    }

    /// Wave 71 Lane 3 (`#1921` & `#1931`):
    /// 1. Counted loops (`fxhash_mix`-style, both 4x unrolled AND rotated) rewrite dead count-up IVs into
    ///    countdown `cnt = phi(trips, cnt - 1); BrICmpImm(Ne, cnt_next, 0)` (zero `cmp + b.lo` in hot loop!).
    /// 2. `try_vectorize_loop` (`clamp_select_loop`-style) advances slice pointers directly (`ptr += 64`) with
    ///    zero `PtrIdx` inside `vec_body` and uses a countdown trip counter `cnt - 1 != 0`.
    /// Both verified structurally AND executed bit-exact LIVE on Apple Silicon `MAP_JIT`!
    #[test]
    fn wave71_countdown_trip_counter_and_direct_ptr_neon_loop_live_jit() {
        use concorde_codegen::{
            ir::{Caps, ModuleBuf},
            jit::{JitConfig, JitImage},
            patch::sym_hash,
        };
        use concorde_gpu::MetalContext;

        // 1. `_w71_fxhash_countdown(n, seed)`: `for i in 0..n { h = (h ^ (h >> 17)) * K; }`
        let mut f_hash = SsaFn::new(0, "_w71_fxhash_countdown".into());
        {
            let b_pre = f_hash.new_block();
            let b_hdr = f_hash.new_block();
            let b_body = f_hash.new_block();
            let b_exit = f_hash.new_block();
            let n = f_hash.new_val(Ty::I64);
            let seed = f_hash.new_val(Ty::I64);
            let c0 = f_hash.new_val(Ty::I64);
            let ck = f_hash.new_val(Ty::I64);
            let iv = f_hash.new_val(Ty::I64);
            let h = f_hash.new_val(Ty::I64);
            let shr = f_hash.new_val(Ty::I64);
            let xr = f_hash.new_val(Ty::I64);
            let h_next = f_hash.new_val(Ty::I64);
            let iv_next = f_hash.new_val(Ty::I64);
            f_hash.params = vec![(AbiReg::Gpr(0), Ty::I64, n), (AbiReg::Gpr(1), Ty::I64, seed)];
            f_hash.blocks[b_pre.index()].insts = vec![
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: seed, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                Inst::Const { dst: ck, ty: Ty::I64, val: 0x517c_c1b7_2722_0a95 },
            ];
            f_hash.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
            f_hash.blocks[b_hdr.index()].phis = vec![
                Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, c0), (b_body, iv_next)] },
                Phi { dst: h, ty: Ty::I64, args: vec![(b_pre, seed), (b_body, h_next)] },
            ];
            f_hash.blocks[b_hdr.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: iv,
                rhs: n,
                then_bb: b_body,
                else_bb: b_exit,
            };
            f_hash.blocks[b_body.index()].insts = vec![
                Inst::IntBinImm { dst: shr, ty: Ty::I64, op: IntBinOp::LShr, lhs: h, imm: 17 },
                Inst::IntBin { dst: xr, ty: Ty::I64, op: IntBinOp::Xor, lhs: h, rhs: shr },
                Inst::IntBin { dst: h_next, ty: Ty::I64, op: IntBinOp::Mul, lhs: xr, rhs: ck },
                Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ];
            f_hash.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
            f_hash.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, h)]);
        }

        let st_hash = run(&mut f_hash, &OptConfig::for_mode(3));
        assert!(st_hash.changed);
        f_hash.verify().expect("valid SSA after countdown unroll + rotation");
        let countdown_backedges = f_hash
            .blocks
            .iter()
            .enumerate()
            .filter(|&(bi, b)| {
                matches!(
                    b.term,
                    Terminator::BrICmpImm { op: ICmpOp::Ne, imm: 0, then_bb, .. } if then_bb.index() == bi
                )
            })
            .count();
        assert!(
            countdown_backedges >= 1,
            "expected countdown `BrICmpImm(Ne, 0)` self-loop in unrolled fxhash loop!"
        );

        // 2. `_w71_neon_ptr_step(ptr, n)`: sum of clamped `i64` elements via 4x NEON vectorization.
        let mut f_vec = SsaFn::new(1, "_w71_neon_ptr_step".into());
        {
            let b_pre = f_vec.new_block();
            let b_hdr = f_vec.new_block();
            let b_body = f_vec.new_block();
            let b_exit = f_vec.new_block();
            let ptr = f_vec.new_val(Ty::Ptr);
            let n = f_vec.new_val(Ty::I64);
            let c0 = f_vec.new_val(Ty::I64);
            let c_hi = f_vec.new_val(Ty::I64);
            let iv = f_vec.new_val(Ty::I64);
            let acc = f_vec.new_val(Ty::I64);
            let x = f_vec.new_val(Ty::I64);
            let gt = f_vec.new_val(Ty::I8);
            let cl = f_vec.new_val(Ty::I64);
            let acc_next = f_vec.new_val(Ty::I64);
            let iv_next = f_vec.new_val(Ty::I64);
            f_vec.params = vec![(AbiReg::Gpr(0), Ty::Ptr, ptr), (AbiReg::Gpr(1), Ty::I64, n)];
            f_vec.blocks[b_pre.index()].insts = vec![
                Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                Inst::Const { dst: c_hi, ty: Ty::I64, val: 100 },
            ];
            f_vec.blocks[b_pre.index()].term = Terminator::Jump(b_hdr);
            f_vec.blocks[b_hdr.index()].phis = vec![
                Phi { dst: iv, ty: Ty::I64, args: vec![(b_pre, c0), (b_body, iv_next)] },
                Phi { dst: acc, ty: Ty::I64, args: vec![(b_pre, c0), (b_body, acc_next)] },
            ];
            f_vec.blocks[b_hdr.index()].term = Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: iv,
                rhs: n,
                then_bb: b_body,
                else_bb: b_exit,
            };
            f_vec.blocks[b_body.index()].insts = vec![
                Inst::LoadIdx { dst: x, ty: Ty::I64, base: ptr, idx: iv, scale: 3 },
                Inst::ICmp { dst: gt, ty: Ty::I64, op: ICmpOp::SGt, lhs: x, rhs: c_hi },
                Inst::Select { dst: cl, ty: Ty::I64, cond: gt, tval: c_hi, fval: x },
                Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: cl },
                Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ];
            f_vec.blocks[b_body.index()].term = Terminator::Jump(b_hdr);
            f_vec.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        }

        let st_vec = run(&mut f_vec, &OptConfig::for_mode(3));
        assert_eq!(st_vec.vectorized_loops, 1);
        f_vec.verify().expect("valid SSA after direct-ptr NEON vectorization");
        let vec_blk = f_vec
            .blocks
            .iter()
            .enumerate()
            .find(|&(_, b)| b.insts.iter().any(|i| matches!(i, Inst::VecLoad { .. })))
            .expect("expected vectorized loop block");
        assert!(
            !vec_blk.1.insts.iter().any(|i| matches!(i, Inst::PtrIdx { .. })),
            "NEON vec_body must use direct stepping pointer Phi (zero PtrIdx!): {:?}",
            vec_blk.1.insts
        );
        assert!(
            vec_blk.1.insts.iter().any(|i| matches!(i, Inst::IntBinImm { ty: Ty::Ptr, op: IntBinOp::Add, imm: 64, .. })),
            "4x NEON vec_body must step slice pointer directly by +64 B: {:?}",
            vec_blk.1.insts
        );
        assert!(
            matches!(vec_blk.1.term, Terminator::BrICmpImm { op: ICmpOp::Ne, imm: 0, then_bb, .. } if then_bb.index() == vec_blk.0),
            "NEON vec_body must terminate with countdown `BrICmpImm(Ne, 0)`: {:?}",
            vec_blk.1.term
        );
        // Wave 74: verify 4-wide NEON stages emit `4×VecLoad -> 4×(CmGtS, VecBsl) -> 4×Add` (1 live mask reg at a time
        // so 16-XMM x86_64 SSE4.1 stays 0B frameless while ARM64 `sched_a64` overlaps all 4 lanes 4-wide!).
        assert!(
            vec_blk.1.insts.len() >= 16
                && vec_blk.1.insts[0..4].iter().all(|i| matches!(i, Inst::VecLoad { .. }))
                && (0..4).all(|k| {
                    matches!(vec_blk.1.insts[4 + k * 2], Inst::VecBin { op: VecBinOp::CmGtS, .. })
                        && matches!(vec_blk.1.insts[5 + k * 2], Inst::VecBsl { .. })
                })
                && vec_blk.1.insts[12..16].iter().all(|i| matches!(i, Inst::VecBin { op: VecBinOp::Add, .. })),
            "4x NEON vec_body must pair (CmGtS, VecBsl) per lane between 4×VecLoad and 4×Add: {:?}",
            vec_blk.1.insts
        );

        // Compile BOTH to native ARM64 and execute live on Apple Silicon `MAP_JIT`!
        let nf_hash = crate::emit_a64::compile_fn(&f_hash).expect("compile _w71_fxhash_countdown");
        let nf_vec = crate::emit_a64::compile_fn(&f_vec).expect("compile _w71_neon_ptr_step");

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 2, blocks: 2 }).unwrap();
        m.n_funcs = 2;
        m.names = vec!["_w71_fxhash_countdown".into(), "_w71_neon_ptr_step".into()];
        m.exports = vec![("_w71_fxhash_countdown".into(), 0), ("_w71_neon_ptr_step".into(), 1)];
        m.native_fns = vec![Some(nf_hash), Some(nf_vec)];
        let jit = JitImage::load(&m, JitConfig::default()).expect("JIT load");

        let hash_fn: extern "C" fn(u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w71_fxhash_countdown")).unwrap() as usize) };
        for n in [0u64, 1, 2, 3, 4, 5, 7, 8, 17, 1000] {
            let mut h = 0x1234_5678_9ABC_DEF0u64;
            for _ in 0..n {
                h = (h ^ (h >> 17)).wrapping_mul(0x517c_c1b7_2722_0a95);
            }
            assert_eq!(hash_fn(n, 0x1234_5678_9ABC_DEF0), h, "fxhash mismatch at n={n}");
        }

        let vec_fn: extern "C" fn(*const i64, u64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w71_neon_ptr_step")).unwrap() as usize) };
        let data: Vec<i64> = (0..131).map(|i| ((i * 37) % 250) - 50).collect();
        for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 64, 131] {
            let want: i64 = data[..len].iter().map(|&x| x.min(100)).sum();
            assert_eq!(vec_fn(data.as_ptr(), len as u64), want, "neon ptr-step mismatch at len={len}");
        }
    }

    #[test]
    fn wave79_range_next_ne_guard_bce_and_ovf_elim() {
        // Simulates Rust `for i in 0..len { acc += slice[i]; }`: header checks `iv != len` (`Range::next`),
        // body checks `iv <u len` bounds check AND `IntOvf(AddU, iv, 1)` -> BOTH must vanish!
        let mut f = SsaFn::new(0, "_w79_range_ne_bce".into());
        let b_entry = f.new_block();
        let b_hdr = f.new_block();
        let b_body = f.new_block();
        let b_ok = f.new_block();
        let b_latch = f.new_block();
        let b_oob = f.new_block();
        let b_ovf = f.new_block();
        let b_exit = f.new_block();

        let ptr = f.new_val(Ty::Ptr);
        let len = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let elem = f.new_val(Ty::I64);
        let acc2 = f.new_val(Ty::I64);
        let iv_next = f.new_val(Ty::I64);
        let ovf_flag = f.new_val(Ty::I8);

        f.params.push((AbiReg::Gpr(0), Ty::Ptr, ptr));
        f.params.push((AbiReg::Gpr(1), Ty::I64, len));
        f.blocks[b_entry.index()].insts = vec![
            Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
        ];
        f.blocks[b_entry.index()].term = Terminator::Jump(b_hdr);

        f.blocks[b_hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b_entry, c0), (b_latch, iv_next)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b_entry, c0), (b_latch, acc2)] },
        ];
        f.blocks[b_hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Ne, lhs: iv, rhs: len, then_bb: b_body, else_bb: b_exit };

        f.blocks[b_body.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: len, then_bb: b_ok, else_bb: b_oob };
        f.blocks[b_ok.index()].insts = vec![
            Inst::LoadIdx { dst: elem, ty: Ty::I64, base: ptr, idx: iv, scale: 3 },
            Inst::IntBin { dst: acc2, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: elem },
            Inst::IntOvf { dst_val: iv_next, dst_ovf: ovf_flag, ty: Ty::I64, op: OvfOp::AddU, lhs: iv, rhs: c1 },
        ];
        f.blocks[b_ok.index()].term = Terminator::BrIf { cond: ovf_flag, then_bb: b_ovf, else_bb: b_latch };
        f.blocks[b_latch.index()].term = Terminator::Jump(b_hdr);
        f.blocks[b_oob.index()].term = Terminator::Trap;
        f.blocks[b_ovf.index()].term = Terminator::Trap;
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let st = run(&mut f, &OptConfig::for_mode(2));
        f.verify().expect("valid SSA");
        assert!(st.bce_removed >= 2, "must eliminate both bounds check and iv+1 overflow check: {st:?}");
        assert!(
            !f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "both OOB and overflow panic Traps must vanish after BCE + CFG simplification: {:?}",
            f.blocks
        );
        assert!(
            !f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, Inst::IntOvf { .. })),
            "`iv + 1` IntOvf inside `iv != len` loop must fold to IntBinImm(Add): {:?}",
            f.blocks
        );
    }

    #[test]
    fn wave83_multi_latch_bce_masked_iv_and_licm_load_dedup_disjoint_storeidx() {
        // Multi-latch Rust `for i in 0..n { if skip { continue; } slice[i & mask] + slice[i >> 2] }`
        // PLUS a disjoint `StoreIdx` into a local stack array and TWO duplicate `Load(param, 8)`s!
        let mut f = SsaFn::new(0, "_w83_multi_latch_bce_licm".into());
        let b0 = f.new_block();
        let bhdr = f.new_block();
        let bskip = f.new_block();
        let bchk1 = f.new_block();
        let bchk2 = f.new_block();
        let bwork = f.new_block();
        let btrap = f.new_block();
        let bexit = f.new_block();

        let p_slice = f.new_val(Ty::Ptr);
        let mask = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let s_local = f.new_slot(64, 8, 0);
        let p_local = f.new_val(Ty::Ptr);
        let len_hdr = f.new_val(Ty::I64);
        let len_b1 = f.new_val(Ty::I64);
        let len_b2 = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let next_iv = f.new_val(Ty::I64);
        let masked_iv = f.new_val(Ty::I64);
        let shifted_iv = f.new_val(Ty::I64);
        let bit = f.new_val(Ty::I64);
        let acc2 = f.new_val(Ty::I64);

        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, p_slice), (AbiReg::Gpr(1), Ty::I64, mask)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_slice, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: mask, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::StackAddr { dst: p_local, slot: s_local, off: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(bhdr);

        // Two backedges (`bskip` and `bwork`) both pass the EXACT SAME `next_iv`!
        f.blocks[bhdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(b0, c0), (bskip, next_iv), (bwork, next_iv)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(b0, c0), (bskip, acc), (bwork, acc2)] },
        ];
        f.blocks[bhdr.index()].insts = vec![
            Inst::Load { dst: len_hdr, ty: Ty::I64, ptr: p_slice, off: 8 },
            Inst::IntBinImm { dst: next_iv, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
        ];
        f.blocks[bhdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Ne, lhs: iv, rhs: len_hdr, then_bb: bskip, else_bb: bexit };

        f.blocks[bskip.index()].insts = vec![
            Inst::IntBinImm { dst: bit, ty: Ty::I64, op: IntBinOp::And, lhs: iv, imm: 1 },
        ];
        f.blocks[bskip.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: bit, imm: 0, then_bb: bhdr, else_bb: bchk1 };

        // Bounds check 1: `(iv & mask) <u Load(p_slice, 8)` (duplicate load must hoist & dedup with `len_hdr`!).
        f.blocks[bchk1.index()].insts = vec![
            Inst::IntBin { dst: masked_iv, ty: Ty::I64, op: IntBinOp::And, lhs: iv, rhs: mask },
            Inst::Load { dst: len_b1, ty: Ty::I64, ptr: p_slice, off: 8 },
        ];
        f.blocks[bchk1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: masked_iv, rhs: len_b1, then_bb: bchk2, else_bb: btrap };

        // Bounds check 2: `(iv >> 2) <u Load(p_slice, 8)`!
        f.blocks[bchk2.index()].insts = vec![
            Inst::IntBinImm { dst: shifted_iv, ty: Ty::I64, op: IntBinOp::LShr, lhs: iv, imm: 2 },
            Inst::Load { dst: len_b2, ty: Ty::I64, ptr: p_slice, off: 8 },
        ];
        f.blocks[bchk2.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: shifted_iv, rhs: len_b2, then_bb: bwork, else_bb: btrap };

        // Local-slot `StoreIdx` (disjoint from `Param(p_slice)`!) must NOT block hoisting `Load(p_slice, 8)`!
        f.blocks[bwork.index()].insts = vec![
            Inst::StoreIdx { ty: Ty::I64, base: p_local, idx: bit, scale: 3, val: iv },
            Inst::IntBin { dst: acc2, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: masked_iv },
        ];
        f.blocks[bwork.index()].term = Terminator::Jump(bhdr);

        f.blocks[btrap.index()].term = Terminator::Trap;
        f.blocks[bexit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        let cfg = OptConfig::for_mode(2);
        let st = run(&mut f, &cfg);
        f.verify().expect("valid SSA after multi-latch BCE + LICM dedup");
        assert!(st.bce_removed >= 2, "expected both masked & shifted bounds checks eliminated, got {}", st.bce_removed);
        assert!(
            !f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "all bounds checks in multi-latch loop must vanish: {:?}",
            f.blocks
        );
        let total_loads = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, Inst::Load { .. }))
            .count();
        assert_eq!(total_loads, 1, "3 identical hoisted Loads must deduplicate into 1 preheader Load!");
    }

    #[test]
    fn wave87_general_tail_call_promotion_match_arms_and_escape_safety() {
        use crate::ir::CallInfo;
        // 1. Multi-arm match dispatcher (`TypeFoldable::fold_with` pattern):
        //    Arm1 -> Call(callee 10); Jump(B_ret)
        //    Arm2 -> Call(callee 11); Jump(B_ret)
        //    Arm3 -> Jump(B_ret) with `x`
        //    B_ret: r = Phi[(Arm1, r1), (Arm2, r2), (Arm3, x)]; Ret(r)
        //    Both Arm1 and Arm2 MUST promote to `Terminator::TailCall`, leaving B_ret clean for Arm3!
        let mut f = SsaFn::new(1, "_w87_fold_dispatch".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let b3 = f.new_block();
        let bret = f.new_block();
        let tag = f.new_val(Ty::I64);
        let x = f.new_val(Ty::I64);
        let r1 = f.new_val(Ty::I64);
        let r2 = f.new_val(Ty::I64);
        let rphi = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, tag));
        f.params.push((AbiReg::Gpr(1), Ty::I64, x));
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: tag, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        f.blocks[b0.index()].term = Terminator::Switch {
            ty: Ty::I64,
            val: tag,
            default: b3,
            cases: vec![(0, b1), (1, b2)],
        };
        f.blocks[b1.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(10),
            args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
            lpad: None,
            lpad_catch: false,
        }))];
        f.blocks[b1.index()].term = Terminator::Jump(bret);
        f.blocks[b2.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(11),
            args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
            lpad: None,
            lpad_catch: false,
        }))];
        f.blocks[b2.index()].term = Terminator::Jump(bret);
        f.blocks[b3.index()].term = Terminator::Jump(bret);
        f.blocks[bret.index()].phis =
            vec![Phi { dst: rphi, ty: Ty::I64, args: vec![(b1, r1), (b2, r2), (b3, x)] }];
        f.blocks[bret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rphi)]);

        let cfg = OptConfig::for_mode(2);
        let st = run(&mut f, &cfg);
        assert!(st.changed);
        f.verify().expect("valid SSA after match-arm tail call promotion");
        assert!(
            matches!(f.blocks[b1.index()].term, Terminator::TailCall { target: CallTarget::Direct(10), .. }),
            "Arm1 must become TailCall(10): {:?}",
            f.blocks[b1.index()].term
        );
        assert!(
            matches!(f.blocks[b2.index()].term, Terminator::TailCall { target: CallTarget::Direct(11), .. }),
            "Arm2 must become TailCall(11): {:?}",
            f.blocks[b2.index()].term
        );
        assert_eq!(f.blocks[bret.index()].phis[0].args, vec![(b3, x)]);

        // 2. Multi-arm match self-recursion -> promoted to TailCall then turned into a ZERO-CALL loop by TCE!
        let mut f_self = SsaFn::new(42, "_w87_self_match".into());
        let s0 = f_self.new_block();
        let s_rec = f_self.new_block();
        let s_base = f_self.new_block();
        let s_ret = f_self.new_block();
        let n = f_self.new_val(Ty::I64);
        let n1 = f_self.new_val(Ty::I64);
        let r_self = f_self.new_val(Ty::I64);
        let r_out = f_self.new_val(Ty::I64);
        f_self.params.push((AbiReg::Gpr(0), Ty::I64, n));
        f_self.blocks[s0.index()].insts = vec![Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f_self.blocks[s0.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Eq, lhs: n, imm: 0, then_bb: s_base, else_bb: s_rec };
        f_self.blocks[s_rec.index()].insts = vec![
            Inst::IntBinImm { dst: n1, ty: Ty::I64, op: IntBinOp::Sub, lhs: n, imm: 1 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(42),
                args: vec![(AbiReg::Gpr(0), Ty::I64, n1)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r_self)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_self.blocks[s_rec.index()].term = Terminator::Jump(s_ret);
        f_self.blocks[s_base.index()].term = Terminator::Jump(s_ret);
        f_self.blocks[s_ret.index()].phis =
            vec![Phi { dst: r_out, ty: Ty::I64, args: vec![(s_rec, r_self), (s_base, n)] }];
        f_self.blocks[s_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_out)]);

        let st_self = run(&mut f_self, &cfg);
        f_self.verify().expect("valid SSA after self-match TCE");
        assert!(st_self.tce_applied >= 1, "self-recursive match arm must be eliminated by TCE!");
        assert!(
            !f_self.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::Call(_)))),
            "all recursive Calls must vanish after promote_tail_calls + TCE"
        );

        // 3. Soundness negative tests: passing StackAddr, captured earlier slot, lpad, or Stack arg MUST NOT promote!
        let mut nc_attr = FnAttrs::default();
        nc_attr.no_capture = FnAttrs::ALL_NC_MASK;
        let cap_attr = FnAttrs::default();
        let attrs = vec![nc_attr, cap_attr];

        // 3a: Passing StackAddr(s, 0) into tail call -> MUST NOT promote!
        let mut f_bad_arg = SsaFn::new(2, "_w87_bad_slot_arg".into());
        let ba0 = f_bad_arg.new_block();
        let s_loc = f_bad_arg.new_slot(8, 8, 0);
        f_bad_arg.slots[s_loc.index()].escaped = true;
        let p_loc = f_bad_arg.new_val(Ty::Ptr);
        f_bad_arg.blocks[ba0.index()].insts = vec![
            Inst::StackAddr { dst: p_loc, slot: s_loc, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0), // even no_capture callee still reads caller stack!
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_loc)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_bad_arg.blocks[ba0.index()].term = Terminator::Ret(vec![]);
        run_with_attrs(&mut f_bad_arg, &cfg, Some(&attrs));
        assert!(
            !matches!(f_bad_arg.blocks[ba0.index()].term, Terminator::TailCall { .. }),
            "Call receiving StackAddr of local slot MUST NOT become TailCall!"
        );

        // 3b: Earlier call captured local slot, later tail call takes no slot arg -> MUST NOT promote!
        let mut f_bad_cap = SsaFn::new(3, "_w87_bad_earlier_cap".into());
        let bc0 = f_bad_cap.new_block();
        let s_cap = f_bad_cap.new_slot(8, 8, 0);
        f_bad_cap.slots[s_cap.index()].escaped = true;
        let p_cap = f_bad_cap.new_val(Ty::Ptr);
        f_bad_cap.blocks[bc0.index()].insts = vec![
            Inst::StackAddr { dst: p_cap, slot: s_cap, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1), // cap_attr: captures p_cap!
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_cap)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_bad_cap.blocks[bc0.index()].term = Terminator::Ret(vec![]);
        run_with_attrs(&mut f_bad_cap, &cfg, Some(&attrs));
        assert!(
            !matches!(f_bad_cap.blocks[bc0.index()].term, Terminator::TailCall { .. }),
            "Function with previously captured stack slot MUST NOT promote later Call to TailCall!"
        );

        // 3c: Earlier call was strictly `no_capture`, later tail call discards return value & passes no local slot -> PROMOTES!
        let mut f_ok_uncap = SsaFn::new(4, "_w87_ok_uncap_discard_ret".into());
        let bo0 = f_ok_uncap.new_block();
        let s_nc = f_ok_uncap.new_slot(8, 8, 0);
        f_ok_uncap.slots[s_nc.index()].escaped = true;
        let p_nc = f_ok_uncap.new_val(Ty::Ptr);
        let unused_r = f_ok_uncap.new_val(Ty::Ptr);
        f_ok_uncap.blocks[bo0.index()].insts = vec![
            Inst::StackAddr { dst: p_nc, slot: s_nc, off: 0 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0), // nc_attr: strictly uncaptured!
                args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_nc)],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(0),
                args: vec![],
                rets: vec![(AbiReg::Gpr(0), Ty::Ptr, unused_r)],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f_ok_uncap.blocks[bo0.index()].term = Terminator::Ret(vec![]);
        run_with_attrs(&mut f_ok_uncap, &cfg, Some(&attrs));
        f_ok_uncap.verify().expect("valid SSA");
        assert!(
            matches!(f_ok_uncap.blocks[bo0.index()].term, Terminator::TailCall { target: CallTarget::Direct(0), .. }),
            "Strictly uncaptured local slot + void Ret discarding callee ret MUST promote to TailCall!"
        );
    }

    #[test]
    fn wave88_try_unroll_skips_short_trip_memory_store_and_slice_hash_loops_keeps_compute_kernels() {
        let cfg3 = OptConfig::for_mode(3);

        // 1. Unknown-trip memory-writing slice init (`for i in 0..n { dst[i] = i + 1; }`):
        //    MUST NOT 4x-unroll into 4+ extra guard/unroll blocks (prevents short-trip rustc bloat!).
        let mut f_store = SsaFn::new(0, "_w88_short_slice_store".into());
        {
            let pre = f_store.new_block();
            let hdr = f_store.new_block();
            let body = f_store.new_block();
            let exit = f_store.new_block();
            let dst = f_store.new_val(Ty::Ptr);
            let n = f_store.new_val(Ty::I64);
            let c0 = f_store.new_val(Ty::I64);
            let iv = f_store.new_val(Ty::I64);
            let iv1 = f_store.new_val(Ty::I64);
            f_store.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dst), (AbiReg::Gpr(1), Ty::I64, n)];
            f_store.blocks[pre.index()].insts = vec![
                Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            ];
            f_store.blocks[pre.index()].term = Terminator::Jump(hdr);
            f_store.blocks[hdr.index()].phis =
                vec![Phi { dst: iv, ty: Ty::I64, args: vec![(pre, c0), (body, iv1)] }];
            f_store.blocks[hdr.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: body, else_bb: exit };
            f_store.blocks[body.index()].insts = vec![
                Inst::IntBinImm { dst: iv1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
                Inst::StoreIdx { ty: Ty::I64, base: dst, idx: iv, scale: 3, val: iv1 },
            ];
            f_store.blocks[body.index()].term = Terminator::Jump(hdr);
            f_store.blocks[exit.index()].term = Terminator::Ret(vec![]);
        }
        run(&mut f_store, &cfg3);
        f_store.verify().expect("valid SSA");
        let n_stores: usize = f_store
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, Inst::StoreIdx { .. } | Inst::Store { .. }))
            .count();
        assert_eq!(n_stores, 1, "unknown-trip memory store loop must NOT duplicate stores via unrolling!");

        // 2. Unknown-trip non-associative slice-hash loop (`for i in 0..n { h = (h ^ src[i]) * K; }`):
        //    MUST NOT 4x-unroll!
        let mut f_hash = SsaFn::new(1, "_w88_short_slice_hash".into());
        {
            let pre = f_hash.new_block();
            let hdr = f_hash.new_block();
            let body = f_hash.new_block();
            let exit = f_hash.new_block();
            let src = f_hash.new_val(Ty::Ptr);
            let n = f_hash.new_val(Ty::I64);
            let c0 = f_hash.new_val(Ty::I64);
            let ck = f_hash.new_val(Ty::I64);
            let iv = f_hash.new_val(Ty::I64);
            let h = f_hash.new_val(Ty::I64);
            let elem = f_hash.new_val(Ty::I64);
            let xr = f_hash.new_val(Ty::I64);
            let h1 = f_hash.new_val(Ty::I64);
            let iv1 = f_hash.new_val(Ty::I64);
            f_hash.params = vec![(AbiReg::Gpr(0), Ty::Ptr, src), (AbiReg::Gpr(1), Ty::I64, n)];
            f_hash.blocks[pre.index()].insts = vec![
                Inst::Param { dst: src, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                Inst::Const { dst: ck, ty: Ty::I64, val: 0x517c_c1b7_2722_0a95 },
            ];
            f_hash.blocks[pre.index()].term = Terminator::Jump(hdr);
            f_hash.blocks[hdr.index()].phis = vec![
                Phi { dst: iv, ty: Ty::I64, args: vec![(pre, c0), (body, iv1)] },
                Phi { dst: h, ty: Ty::I64, args: vec![(pre, c0), (body, h1)] },
            ];
            f_hash.blocks[hdr.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: body, else_bb: exit };
            f_hash.blocks[body.index()].insts = vec![
                Inst::LoadIdx { dst: elem, ty: Ty::I64, base: src, idx: iv, scale: 3 },
                Inst::IntBin { dst: xr, ty: Ty::I64, op: IntBinOp::Xor, lhs: h, rhs: elem },
                Inst::IntBin { dst: h1, ty: Ty::I64, op: IntBinOp::Mul, lhs: xr, rhs: ck },
                Inst::IntBinImm { dst: iv1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ];
            f_hash.blocks[body.index()].term = Terminator::Jump(hdr);
            f_hash.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, h)]);
        }
        run(&mut f_hash, &cfg3);
        f_hash.verify().expect("valid SSA");
        let n_muls: usize = f_hash
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, Inst::IntBin { op: IntBinOp::Mul, .. }))
            .count();
        assert_eq!(n_muls, 1, "unknown-trip slice-hash loop must NOT 4x-unroll!");

        // 3. Known-large constant-trip (`0..64`) memory store loop: STILL 4x-unrolls!
        let mut f_const = SsaFn::new(2, "_w88_const64_store".into());
        {
            let pre = f_const.new_block();
            let hdr = f_const.new_block();
            let body = f_const.new_block();
            let exit = f_const.new_block();
            let dst = f_const.new_val(Ty::Ptr);
            let c0 = f_const.new_val(Ty::I64);
            let iv = f_const.new_val(Ty::I64);
            let iv1 = f_const.new_val(Ty::I64);
            f_const.params = vec![(AbiReg::Gpr(0), Ty::Ptr, dst)];
            f_const.blocks[pre.index()].insts = vec![
                Inst::Param { dst, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            ];
            f_const.blocks[pre.index()].term = Terminator::Jump(hdr);
            f_const.blocks[hdr.index()].phis =
                vec![Phi { dst: iv, ty: Ty::I64, args: vec![(pre, c0), (body, iv1)] }];
            f_const.blocks[hdr.index()].term =
                Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, imm: 64, then_bb: body, else_bb: exit };
            f_const.blocks[body.index()].insts = vec![
                Inst::IntBinImm { dst: iv1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
                Inst::StoreIdx { ty: Ty::I64, base: dst, idx: iv, scale: 3, val: iv1 },
            ];
            f_const.blocks[body.index()].term = Terminator::Jump(hdr);
            f_const.blocks[exit.index()].term = Terminator::Ret(vec![]);
        }
        run(&mut f_const, &cfg3);
        f_const.verify().expect("valid SSA");
        let n_const_stores: usize = f_const
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, Inst::StoreIdx { .. } | Inst::Store { .. }))
            .count();
        assert!(n_const_stores >= 4, "known-large 64-trip loop must still 4x-unroll, got {n_const_stores} stores");
    }

    #[test]
    fn wave89_licm_hoists_ptr_load_and_loadidx_across_uncaptured_slot_store_and_writes_g0_only_call() {
        let mut with_cap = FnAttrs::from_bits(FnAttrs::WRITES_G0_G8_ONLY | FnAttrs::NO_UNWIND);
        with_cap.no_capture = FnAttrs::ALL_NC_MASK;
        with_cap.arg_write_bounds = 4; // 24B write bound on Gpr(0)
        let unknown_cap = FnAttrs::default();
        let attrs = vec![with_cap, unknown_cap];

        // 1. Positive: loop writes to uncaptured prefix `[0..32)` of escaped `s_esc` and calls `with_cap(&mut s_esc+8)`.
        //    `Load(Ptr(heap_p), 0)` (pre-dereferenced in preheader) and `LoadIdx(Param(slice), idx)` in header MUST hoist!
        for is_captured_write in [false, true] {
            let mut f = SsaFn::new(0, format!("_w89_licm_cap_{is_captured_write}"));
            let pre = f.new_block();
            let hdr = f.new_block();
            let body = f.new_block();
            let exit = f.new_block();
            let s_esc = f.new_slot(48, 8, 0);
            f.slots[s_esc.index()].escaped = true;

            let p_tcx = f.new_val(Ty::Ptr);
            let p_slice = f.new_val(Ty::Ptr);
            let idx = f.new_val(Ty::I64);
            let n = f.new_val(Ty::I64);
            let p_hi = f.new_val(Ty::Ptr);
            let p_vec = f.new_val(Ty::Ptr);
            let heap_p = f.new_val(Ty::Ptr);
            let pre_ld = f.new_val(Ty::I64);
            let c0 = f.new_val(Ty::I64);
            let iv = f.new_val(Ty::I64);
            let acc = f.new_val(Ty::I64);
            let hdr_idx = f.new_val(Ty::I64);
            let body_ld = f.new_val(Ty::I64);
            let tmp = f.new_val(Ty::I64);
            let acc1 = f.new_val(Ty::I64);
            let iv1 = f.new_val(Ty::I64);

            f.params = vec![
                (AbiReg::Gpr(0), Ty::Ptr, p_tcx),
                (AbiReg::Gpr(1), Ty::Ptr, p_slice),
                (AbiReg::Gpr(2), Ty::I64, idx),
                (AbiReg::Gpr(3), Ty::I64, n),
            ];
            f.blocks[pre.index()].insts = vec![
                Inst::Param { dst: p_tcx, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p_slice, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(3) },
                Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
                Inst::StackAddr { dst: p_hi, slot: s_esc, off: 32 },
                Inst::Call(Box::new(crate::ir::CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_hi)],
                    rets: vec![(AbiReg::Gpr(0), Ty::Ptr, heap_p)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Load { dst: pre_ld, ty: Ty::I64, ptr: heap_p, off: 0 },
                Inst::StackAddr { dst: p_vec, slot: s_esc, off: 8 },
            ];
            f.blocks[pre.index()].term = Terminator::Jump(hdr);

            f.blocks[hdr.index()].phis = vec![
                Phi { dst: iv, ty: Ty::I64, args: vec![(pre, c0), (body, iv1)] },
                Phi { dst: acc, ty: Ty::I64, args: vec![(pre, pre_ld), (body, acc1)] },
            ];
            f.blocks[hdr.index()].insts = vec![Inst::LoadIdx { dst: hdr_idx, ty: Ty::I64, base: p_slice, idx, scale: 3 }];
            f.blocks[hdr.index()].term =
                Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::ULt, lhs: iv, rhs: n, then_bb: body, else_bb: exit };

            let store_off = if is_captured_write { 32 } else { 0 };
            f.blocks[body.index()].insts = vec![
                Inst::SlotStore { ty: Ty::I64, slot: s_esc, off: store_off, val: iv },
                Inst::Call(Box::new(crate::ir::CallInfo {
                    target: CallTarget::Direct(0), // with_cap(&mut s_esc+8, 24B -> [8..32), strictly < 32!)
                    args: vec![(AbiReg::Gpr(0), Ty::Ptr, p_vec)],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Load { dst: body_ld, ty: Ty::I64, ptr: heap_p, off: 0 },
                Inst::IntBin { dst: tmp, ty: Ty::I64, op: IntBinOp::Add, lhs: body_ld, rhs: hdr_idx },
                Inst::IntBin { dst: acc1, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: tmp },
                Inst::IntBinImm { dst: iv1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 },
            ];
            f.blocks[body.index()].term = Terminator::Jump(hdr);
            f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

            let cfg = OptConfig::for_mode(2);
            run_with_attrs(&mut f, &cfg, Some(&attrs));
            f.verify().expect("valid SSA");

            let body_has_ld = f.blocks[body.index()].insts.iter().any(|i| matches!(*i, Inst::Load { dst, .. } if dst == body_ld));
            let hdr_has_idx = f.blocks[hdr.index()].insts.iter().any(|i| matches!(*i, Inst::LoadIdx { dst, .. } if dst == hdr_idx));
            if !is_captured_write {
                assert!(!body_has_ld, "Load(Ptr(heap_p), 0) MUST hoist out of loop writing only to uncaptured s_esc[0..32)");
                assert!(!hdr_has_idx, "LoadIdx(Param(p_slice), idx) MUST hoist out of loop writing only to uncaptured s_esc[0..32)");
            } else {
                assert!(body_has_ld, "Load(Ptr(heap_p), 0) MUST NOT hoist when loop writes captured suffix s_esc+32");
                assert!(hdr_has_idx, "LoadIdx(Param(p_slice), idx) MUST NOT hoist when loop writes captured suffix s_esc+32");
            }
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
    fn wave96_bce_min_limit_subrange_and_subu_ovf() {
        // `for i in 0..a_len.min(b_len)` using `iv != limit` (`Range::next`) checking:
        // 1. `i < a_len` (`a[i]`), 2. `i <= b_len` (`&b[i..]`), 3. `(i + 1) <= b_len` (`&b[..i + 1]`),
        // 4. `IntOvf(SubU, a_len, i)` (`a_len - i`, never underflows!).
        let mut f = SsaFn::new(0, "_w96_bce_min_subrange".into());
        let pre = f.new_block();
        let hdr = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let b3 = f.new_block();
        let b4 = f.new_block();
        let exit = f.new_block();
        let panic_bb = f.new_block();

        let a_len = f.new_val(Ty::I64);
        let b_len = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let cmp_ab = f.new_val(Ty::I8);
        let lim = f.new_val(Ty::I64);
        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let iv1 = f.new_val(Ty::I64);
        let diff = f.new_val(Ty::I64);
        let diff_ovf = f.new_val(Ty::I8);
        let acc1 = f.new_val(Ty::I64);

        f.params = vec![
            (AbiReg::Gpr(0), Ty::I64, a_len),
            (AbiReg::Gpr(1), Ty::I64, b_len),
        ];
        f.blocks[pre.index()].insts = vec![
            Inst::Param { dst: a_len, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b_len, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::ICmp { dst: cmp_ab, ty: Ty::I64, op: ICmpOp::ULt, lhs: a_len, rhs: b_len },
            Inst::Select { dst: lim, ty: Ty::I64, cond: cmp_ab, tval: a_len, fval: b_len },
        ];
        f.blocks[pre.index()].term = Terminator::Jump(hdr);
        f.blocks[hdr.index()].phis = vec![
            Phi { dst: iv, ty: Ty::I64, args: vec![(pre, c0), (b4, iv1)] },
            Phi { dst: acc, ty: Ty::I64, args: vec![(pre, c0), (b4, acc1)] },
        ];
        f.blocks[hdr.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::Ne, lhs: iv, rhs: lim, then_bb: b1, else_bb: exit };
        f.blocks[b1.index()].insts =
            vec![Inst::IntBinImm { dst: iv1, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
        // 1. `i >= a_len` -> panic
        f.blocks[b1.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::UGe, lhs: iv, rhs: a_len, then_bb: panic_bb, else_bb: b2 };
        // 2. `i > b_len` (`&b[i..]`) -> panic
        f.blocks[b2.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::UGt, lhs: iv, rhs: b_len, then_bb: panic_bb, else_bb: b3 };
        // 3. `i + 1 > b_len` (`&b[..i + 1]`) -> panic
        f.blocks[b3.index()].term =
            Terminator::BrICmp { ty: Ty::I64, op: ICmpOp::UGt, lhs: iv1, rhs: b_len, then_bb: panic_bb, else_bb: b4 };
        // 4. `IntOvf(SubU, a_len, i)` -> fold to `Sub` + `Const(0)` + `Jump(hdr)`
        f.blocks[b4.index()].insts = vec![
            Inst::IntOvf { dst_val: diff, dst_ovf: diff_ovf, ty: Ty::I64, op: OvfOp::SubU, lhs: a_len, rhs: iv },
            Inst::IntBin { dst: acc1, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: diff },
        ];
        f.blocks[b4.index()].term = Terminator::BrIf { cond: diff_ovf, then_bb: panic_bb, else_bb: hdr };
        f.blocks[exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f.blocks[panic_bb.index()].term = Terminator::Trap;

        let cfg = OptConfig::for_mode(2);
        let st = run(&mut f, &cfg);
        f.verify().expect("valid SSA after Wave 96 BCE");
        assert!(st.bce_removed >= 4, "expected >=4 BCE removals, got {}", st.bce_removed);
        assert!(
            !f.blocks.iter().any(|b| matches!(b.term, Terminator::Trap)),
            "all 4 panic traps must be unreachable & pruned after BCE!"
        );
        assert!(
            !f.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, Inst::IntOvf { .. }))),
            "IntOvf(SubU, a_len, iv) must fold to plain Sub!"
        );
    }
}
