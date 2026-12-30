//! BOLT-style whole-program hot/cold `__TEXT.__text` function layout & intra-function cold-block sinking
//! (owned by Lane 4 `@front-lex`).
//!
//! 1. [`order_blocks`]: marks cold blocks (traps, landing pads, unreachable, cold-only exits), orders hot blocks
//!    first in loop-contiguous RPO with hot fallthrough preference (inverting `BrICmp`/`BrICmpImm` when `else_bb` is
//!    cold so hot paths fall through cleanly), and sinks all cold/panic/unwind blocks to the tail of `f.blocks`.
//! 2. [`compute_func_order`]: builds a weighted whole-program call graph across ALL `m.n_funcs` (lifted + unlifted),
//!    clusters hot callers immediately adjacent to their hottest callees via greedy hot-chain + max-heap BFS from
//!    `m.entry_func` / `m.exports` (maximizing Apple Silicon 16 KiB L1i page / iTLB locality!), places remaining
//!    vtable/indirect non-cold functions next, and segregates ALL cold panic/abort/error functions to the very tail.

use std::cmp::Reverse;

use concorde_codegen::ir::{FN_HINT_COLD, ModuleBuf, RelocTarget};
use concorde_codegen::opcodes::{OP_CALL, OP_FUNCADDR, OP_TAILCALL};
use concorde_cpu::{FxMap, shared_pool};

use crate::inline::{compute_fn_op_ranges, is_cold_diag_caller_name, is_cold_ext_import, is_cold_symbol_name};
use crate::ir::{BlockId, CallTarget, GlobalKind, Inst, SsaFn, Terminator};

struct DisjointMut<T>(*mut T);
// SAFETY: Callers index strictly disjoint elements via `for_each_claimed`.
unsafe impl<T: Send> Sync for DisjointMut<T> {}

impl<T> DisjointMut<T> {
    #[inline]
    fn new(slice: &mut [T]) -> Self {
        DisjointMut(slice.as_mut_ptr())
    }
    #[inline]
    unsafe fn get_mut(&self, i: usize) -> &mut T {
        unsafe { &mut *self.0.add(i) }
    }
}

/// Orders basic blocks of `f` so hot/loop-nested blocks are contiguous at the front (with hot fallthroughs adjacent)
/// and cold/trap/unwind blocks are sunk to the end, dropping unreachable blocks and remapping all `BlockId`s.
pub fn order_blocks(f: &mut SsaFn) {
    order_blocks_with_cold(f, &[], &[]);
}

/// Like [`order_blocks`], additionally using hardware-PMU PGO branch probabilities from `profile`
/// when present (overriding static Wu-Larus heuristics).
pub fn order_blocks_with_profile(
    f: &mut SsaFn,
    profile: Option<&crate::pgo_profile::ProfileData>,
) {
    crate::check::pass(f, "layout", |f| {
        order_blocks_with_cold_and_profile(f, &[], &[], &[], profile)
    })
}

/// Like [`order_blocks_with_profile`], additionally accepting `fn_names` and `imports` so
/// call-stack-only macOS `sample` profiles (`CALLSITE_BB_UNKNOWN`) automatically infer hot
/// fallthroughs and cold slow-path splits directly from `f`'s CFG.
pub fn order_blocks_with_profile_and_names(
    f: &mut SsaFn,
    profile: Option<&crate::pgo_profile::ProfileData>,
    fn_names: &[Box<str>],
    imports: &[String],
) {
    crate::check::pass(f, "layout", |f| {
        order_blocks_with_cold_and_profile(f, &[], fn_names, imports, profile)
    })
}

/// Like [`order_blocks`], additionally sinking non-entry blocks that call known-cold slow-path functions
/// (`grow_amortized`, `lock_contended`, `unlock_slow`, `reserve_rehash`, `panic_*`, `abort`, `__Unwind_Resume`)
/// out of hot loops and straight-line fast paths.
pub(crate) fn order_blocks_with_cold(f: &mut SsaFn, cold_fns: &[bool], imports: &[String]) {
    let active = crate::pgo_profile::active_profile();
    let active_names = if active.is_some() {
        crate::pgo_profile::active_fn_names()
    } else {
        None
    };
    let names_ref: &[Box<str>] = active_names.as_deref().unwrap_or(&[]);
    crate::check::pass(f, "layout", |f| {
        order_blocks_with_cold_and_profile(f, cold_fns, names_ref, imports, active.as_deref())
    })
}

/// Returns `true` for genuinely dead logging/diagnostic callees that, when confirmed unexecuted
/// (`0` samples) inside a PGO-hot function, should be split into `__text_cold` so dead
/// `tracing::debug!` / error-formatting paths never bloat the L1i hot ribbon!
/// (Container-grow helpers like `grow_one`/`reserve_rehash` are intentionally excluded here so
/// frequent `Vec::new() + push` first-allocations stay in-page after `ret` instead of jumping
/// `22 MiB` across a cold iTLB entry into `__text_cold`!)
#[inline]
fn is_cold_logging_or_slow_callee(name: &str) -> bool {
    name.contains("___is_enabled")
        || name.contains("12tracing_core")
        || name.contains("7tracing5event")
        || name.contains("rustc_errors")
        || name.contains("DiagCtxt")
        || name.contains("bug_fmt")
        || name.contains("span_bug")
}

fn order_blocks_with_cold_and_profile(
    f: &mut SsaFn,
    cold_fns: &[bool],
    fn_names: &[Box<str>],
    imports: &[String],
    profile: Option<&crate::pgo_profile::ProfileData>,
) {
    let n = f.blocks.len();
    if n <= 1 {
        return;
    }

    // 1. Identify landing pads and structurally cold blocks (never marking `ENTRY = 0` cold).
    let mut is_lpad = vec![false; n];
    for b in &f.blocks {
        for inst in &b.insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
                && lp.index() < n
            {
                is_lpad[lp.index()] = true;
            }
        }
    }
    // Two-tier coldness (Wave 125, `#3560 #2`):
    // 1. `hard_cold`: structurally diverging / unwind blocks (`is_lpad | Trap | Unreachable`) plus backward-ONLY
    //    fixpoint (`all_succs_hard_cold`). Never reaches a normal `Ret` or `TailCall`.
    // 2. `soft_cold`: pre-marked `b.is_cold` or blocks calling `cold_fns`/cold imports. Forward-ONLY fixpoint
    //    (`all_preds_cold`) into NON-LOOP (`loop_depth == 0`) blocks — NEVER backward-flooding `soft_cold` across
    //    bounds checks into the hot body and NEVER poisoning hot copy loops (`TypeckResults` 896B copy!) or the
    //    mandatory return path of a hot function!
    let mut hard_cold = vec![false; n];
    let mut soft_cold = vec![false; n];
    for bi in 1..n {
        let b = &f.blocks[bi];
        if is_lpad[bi] || matches!(b.term, Terminator::Trap | Terminator::Unreachable) {
            hard_cold[bi] = true;
            continue;
        }
        if b.is_cold {
            soft_cold[bi] = true;
            continue;
        }
        if !cold_fns.is_empty() || !imports.is_empty() {
            let calls_cold = b.insts.iter().any(|inst| {
                matches!(
                    inst,
                    Inst::Call(ci) if match ci.target {
                        CallTarget::Direct(c) => cold_fns.get(c as usize).copied().unwrap_or(false),
                        CallTarget::Ext(imp) => is_cold_ext_import(imports, imp),
                        CallTarget::Indirect(_) => false,
                    }
                )
            }) || matches!(
                b.term,
                Terminator::TailCall { target, .. } if match target {
                    CallTarget::Direct(c) => cold_fns.get(c as usize).copied().unwrap_or(false),
                    CallTarget::Ext(imp) => is_cold_ext_import(imports, imp),
                    CallTarget::Indirect(_) => false,
                }
            );
            if calls_cold {
                soft_cold[bi] = true;
            }
        }
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for bi in 0..n {
        f.blocks[bi].term.for_each_succ(|s| {
            if s.index() < n {
                preds[s.index()].push(bi);
            }
        });
        for inst in &f.blocks[bi].insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
                && lp.index() < n
            {
                preds[lp.index()].push(bi);
            }
        }
    }
    // Wave 133 + 134 (`P2-1`): PGO-guided intra-function cold-arm splitting for hot profiled functions.
    // 1. When a hot function with strong sample evidence has a 0-sample non-loop arm guarded by a
    //    >= 97% hot sibling branch, mark that cold arm `soft_cold`.
    // 2. When a hot function has a guarded non-loop arm calling a PGO-unexecuted (0-sample) logging,
    //    diagnostic, or container-grow slow helper (`tracing::__is_enabled`, `tracing_core`,
    //    `reserve_rehash`, `grow_one`, `rustc_errors`), mark it `soft_cold` so `emit_a64` splits
    //    hundreds of bytes of dead formatting/slow-path code into `__TEXT,__text_cold`!
    if let Some(prof) = profile
        && !fn_names.is_empty()
        && prof.is_hot_func(&f.name)
        && let Some(fp) = prof.func(&f.name)
    {
        if fp.total_samples >= 16 || (!prof.is_sample_based() && fp.entry_count >= 20) {
            if let Some(inferred) = prof.infer_cfg_profile(f, fn_names, imports) {
                for bi in 1..n {
                    if hard_cold[bi] || soft_cold[bi] || f.blocks[bi].loop_depth > 0 {
                        continue;
                    }
                    if inferred.block_weights.get(bi).copied().unwrap_or(0) > 0 {
                        continue;
                    }
                    if preds[bi].len() != 1 {
                        continue;
                    }
                    let pbi = preds[bi][0];
                    let Some(then_pm) = inferred.cond_then_probs.get(pbi).copied().flatten() else {
                        continue;
                    };
                    let is_pgo_cold_edge = match f.blocks[pbi].term {
                        Terminator::BrIf { then_bb, else_bb, .. }
                        | Terminator::BrICmp { then_bb, else_bb, .. }
                        | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                            (then_bb.index() == bi && then_pm <= 30)
                                || (else_bb.index() == bi && then_pm >= 970)
                        }
                        _ => false,
                    };
                    if is_pgo_cold_edge {
                        let non_trivial_arm = f.blocks[bi].insts.len() >= 3
                            || matches!(f.blocks[bi].term, Terminator::TailCall { .. })
                            || f.blocks[bi].insts.iter().any(|i| matches!(i, Inst::Call(_)));
                        if non_trivial_arm {
                            soft_cold[bi] = true;
                        }
                    }
                }
            }
        }
        if fp.total_samples >= 8 || (!prof.is_sample_based() && fp.entry_count >= 20) {
            for bi in 1..n {
                if hard_cold[bi] || soft_cold[bi] || f.blocks[bi].loop_depth > 0 || preds[bi].len() != 1 {
                    continue;
                }
                let pbi = preds[bi][0];
                let guarded_branch = matches!(
                    f.blocks[pbi].term,
                    Terminator::BrIf { .. }
                        | Terminator::BrICmp { .. }
                        | Terminator::BrICmpImm { .. }
                        | Terminator::Switch { .. }
                );
                if !guarded_branch {
                    continue;
                }
                let calls_pgo_cold_slow = f.blocks[bi].insts.iter().any(|inst| {
                    if let Inst::Call(ci) = inst
                        && let CallTarget::Direct(c) = ci.target
                        && let Some(cname) = fn_names.get(c as usize)
                    {
                        is_cold_logging_or_slow_callee(cname) && prof.is_cold_func(cname)
                    } else {
                        false
                    }
                });
                if calls_pgo_cold_slow {
                    soft_cold[bi] = true;
                }
            }
        }
    }
    // Tier 1: Backward-propagate `hard_cold` (multi-block panic formatting setup chains ending in `Trap`).
    loop {
        let mut changed = false;
        for bi in 1..n {
            if hard_cold[bi] {
                continue;
            }
            let mut has_succ = false;
            let mut all_succs_hard = true;
            f.blocks[bi].term.for_each_succ(|s| {
                has_succ = true;
                if s.index() >= n || !hard_cold[s.index()] {
                    all_succs_hard = false;
                }
            });
            if has_succ && all_succs_hard {
                hard_cold[bi] = true;
                soft_cold[bi] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Tier 2: Forward-propagate combined coldness (`hard_cold | soft_cold`) ONLY into non-loop (`loop_depth == 0`)
    // blocks whose ALL predecessors are cold (sinks `if unlikely { err_call(); return Err(..); }` tails while never
    // dragging hot copy/work loops or backward-dominating bounds checks into `__TEXT,__text_cold`).
    let mut cold: Vec<bool> = (0..n).map(|bi| hard_cold[bi] || soft_cold[bi]).collect();
    loop {
        let mut changed = false;
        for bi in 1..n {
            if cold[bi] || f.blocks[bi].loop_depth > 0 {
                continue;
            }
            if !preds[bi].is_empty() && preds[bi].iter().all(|&p| cold[p]) {
                cold[bi] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Mandatory-path safety check for hot functions: if `ENTRY` can normally reach a `Ret`/`TailCall`, ensure
    // `soft_cold` did not disconnect `ENTRY` from ALL normal returns (e.g. a mandatory `drop_glue`/`cold_fn` call
    // sitting on the main straight-line path of a hot function!).
    if !f.is_cold && !f.blocks[0].is_cold && soft_cold.iter().any(|&c| c) {
        let can_reach_normal_exit = |blocked: &[bool]| -> bool {
            let mut seen = vec![false; n];
            let mut stk = Vec::with_capacity(n.min(32));
            seen[0] = true;
            stk.push(0usize);
            while let Some(u) = stk.pop() {
                if matches!(f.blocks[u].term, Terminator::Ret(_) | Terminator::TailCall { .. }) {
                    return true;
                }
                f.blocks[u].term.for_each_succ(|s| {
                    let si = s.index();
                    if si < n && !seen[si] && !blocked[si] {
                        seen[si] = true;
                        stk.push(si);
                    }
                });
            }
            false
        };
        if can_reach_normal_exit(&hard_cold) && !can_reach_normal_exit(&cold) {
            cold.copy_from_slice(&hard_cold);
        }
    }
    for bi in 1..n {
        if cold[bi] {
            f.blocks[bi].is_cold = true;
        }
    }

    // 2. Loop-contiguous greedy hot-chain placement (LLVM `MachineBlockPlacement`-style):
    //    - Chains hot straight-line diamonds (`bb0 -> hot_arm -> merge -> ... -> exit`) contiguously with ZERO
    //      unconditional `b`s on the hot path (placing the alternate arm out-of-line after the hot chain!).
    //    - Preserves 0-branch triangles (`bb0 -> (body, merge)` where `body -> merge` places `[bb0, body, merge]`).
    //    - Keeps all blocks of every loop (`loop_depth >= d`) contiguous before exiting to outer depth `< d`.
    //    - Uses static Wu-Larus / LLVM BPI branch probabilities (`prefetch::estimate_branch_probs`) to keep hot
    //      continuations (non-null pointers, `>=s 0`, loop-continue arms, non-early-return paths) as fallthrough!
    //    - Defers all cold/trap/landing-pad blocks strictly to Phase 2 at the tail.
    let bpi = (n > 2).then(|| {
        crate::prefetch::estimate_branch_probs_with_profile_and_names(f, profile, fn_names, imports)
    });
    let has_fn_profile = profile.is_some_and(|p| p.func(&f.name).is_some());
    let mut visited = vec![false; n];
    let mut hot_order: Vec<BlockId> = Vec::with_capacity(n);
    let mut deferred_cold: Vec<BlockId> = Vec::new();
    let mut pending: Vec<BlockId> = Vec::with_capacity(n.min(64));
    let mut raw_term_succs: Vec<BlockId> = Vec::with_capacity(8);
    let mut cands: Vec<BlockId> = Vec::with_capacity(8);

    // Precompute whether each hot block directly reaches a loop (1-hop lookahead for tie-breaking diamond arms)
    // and whether it has any cold successor.
    let mut leads_to_loop = vec![false; n];
    for bi in 0..n {
        if cold[bi] {
            continue;
        }
        let d = f.blocks[bi].loop_depth;
        f.blocks[bi].term.for_each_succ(|s| {
            if s.index() < n && !cold[s.index()] && f.blocks[s.index()].loop_depth > d {
                leads_to_loop[bi] = true;
            }
        });
    }

    let term_has_succ = |f: &SsaFn, bi: usize, target: BlockId| -> bool {
        let mut found = false;
        f.blocks[bi].term.for_each_succ(|s| {
            if s == target {
                found = true;
            }
        });
        found
    };

    visited[0] = true;
    let mut cur_opt = Some(BlockId::ENTRY);
    while let Some(cur) = cur_opt {
        let bi = cur.index();
        hot_order.push(cur);
        let b = &f.blocks[bi];
        let my_depth = b.loop_depth;

        for inst in &b.insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
                && lp.index() < n
            {
                deferred_cold.push(lp);
            }
        }

        raw_term_succs.clear();
        match &b.term {
            Terminator::BrIf { then_bb, else_bb, .. }
            | Terminator::BrICmp { then_bb, else_bb, .. }
            | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                // `else_bb` first so on equal priority it stays the immediate fallthrough.
                raw_term_succs.push(*else_bb);
                if *then_bb != *else_bb {
                    raw_term_succs.push(*then_bb);
                }
            }
            _ => {
                b.term.for_each_succ(|s| {
                    if !raw_term_succs.contains(&s) {
                        raw_term_succs.push(s);
                    }
                });
            }
        }

        cands.clear();
        for &s in &raw_term_succs {
            if s.index() >= n {
                continue;
            }
            if cold[s.index()] {
                deferred_cold.push(s);
            } else if !visited[s.index()] {
                cands.push(s);
            }
        }

        // Order hot candidates best-first for immediate fallthrough chaining:
        // 1) loop contiguity (`sd > my_depth` < same loop < same depth 0 < exiting loop),
        // 2) triangle preference (if another candidate `other` at the same depth flows directly into `s`,
        //    place `other` first so `[cur, other, s]` has zero unconditional `b`s!),
        // 3) 1-hop lookahead toward entering a loop (e.g. `sharded -> merge -> probe_loop`),
        // 4) strong static Wu-Larus BPI (`>= 85%`: non-cold `99%`, loop-continue/2-hop-entry `90%`, non-null/`>=s 0`
        //    `85%`) ahead of `call_pen` so hot continuations never lose fallthrough to call-free early returns,
        // 5) leaf/call-free fast path before `Call`/`TailCall` slow path (`shrink_wrap_lookup` hit fallthrough!),
        // 6) fine-grained static Wu-Larus branch probability (`prefetch::estimate_branch_probs`, permille descending),
        // 7) original order (`else_bb` before `then_bb`).
        if cands.len() > 1 {
            let is_switch = matches!(b.term, Terminator::Switch { .. });
            let switch_freq_sum: u64 = if is_switch {
                bpi.as_ref()
                    .map_or(0, |bp| cands.iter().map(|&s| u64::from(bp.block_freq(s))).sum())
            } else {
                0
            };
            let mut scored: Vec<(u8, u8, u8, u8, u8, Reverse<u16>, Reverse<u16>, usize, BlockId)> =
                Vec::with_capacity(cands.len());
            for (idx, &s) in cands.iter().enumerate() {
                let sb = &f.blocks[s.index()];
                let sd = sb.loop_depth;
                let edge_prob = if is_switch && switch_freq_sum > 0 {
                    let sf = u64::from(bpi.as_ref().map_or(0, |bp| bp.block_freq(s)));
                    ((sf.saturating_mul(1000)) / switch_freq_sum).clamp(1, 999) as u16
                } else {
                    bpi.as_ref().map_or(500, |b| b.edge_prob_permille(cur, s))
                };
                let strong_hi = if has_fn_profile { 650 } else { 850 };
                let strong_lo = if has_fn_profile { 350 } else { 150 };
                let strong_bpi: u8 = if edge_prob >= strong_hi {
                    0
                } else if edge_prob <= strong_lo {
                    2
                } else {
                    1
                };
                // Wave 125: Do not let a statically unlikely (`<= 15%`, e.g. `sym <s 0` Huffman slow-tree walk or
                // `ptr == 0` slow-path loop) inner-loop entry hijack immediate fallthrough from an 85%-likely
                // same-loop fast path!
                let unlikely_inner_loop = strong_bpi == 2 && (sd > my_depth || leads_to_loop[s.index()]);
                let loop_prio: u8 = if sd > my_depth {
                    if unlikely_inner_loop { 2 } else { 0 }
                } else if sd == my_depth && my_depth > 0 {
                    1
                } else if sd == my_depth {
                    2
                } else {
                    3
                };
                let tri_pen: u8 = if cands.iter().any(|&other| {
                    let other_cold_pgo = has_fn_profile
                        && bpi
                            .as_ref()
                            .is_some_and(|b| b.edge_prob_permille(cur, other) <= 150);
                    other != s
                        && !other_cold_pgo
                        && f.blocks[other.index()].loop_depth == sd
                        && term_has_succ(f, other.index(), s)
                }) {
                    1
                } else {
                    0
                };
                let loop_lookahead: u8 = if leads_to_loop[s.index()] && !unlikely_inner_loop { 0 } else { 1 };
                let has_call = matches!(sb.term, Terminator::TailCall { .. })
                    || sb.insts.iter().any(|i| {
                        matches!(i, Inst::Call(_) | Inst::AtomicCas { .. } | Inst::AtomicRmw { .. })
                    });
                let call_pen: u8 = if has_call { 1 } else { 0 };
                scored.push((
                    loop_prio,
                    tri_pen,
                    loop_lookahead,
                    strong_bpi,
                    call_pen,
                    Reverse(edge_prob),
                    Reverse(sd),
                    idx,
                    s,
                ));
            }
            scored.sort_unstable();
            cands.clear();
            for item in scored {
                cands.push(item.8);
            }
        }

        // Preserve strict multi-level nested-loop contiguity: when exiting an inner loop (e.g. depth 3 -> depth 1 hit),
        // defer `best` if ANY unvisited pending block sits at a strictly deeper enclosing loop (`p.loop_depth > bd`)!
        let chain_next = cands.first().copied().filter(|&best| {
            let bd = f.blocks[best.index()].loop_depth;
            bd >= my_depth
                || !pending.iter().any(|&p| !visited[p.index()] && f.blocks[p.index()].loop_depth > bd)
        });

        if let Some(best) = chain_next {
            // Defer remaining side branches in reverse priority order so higher-priority siblings pop first.
            for &other in cands[1..].iter().rev() {
                pending.push(other);
            }
            visited[best.index()] = true;
            cur_opt = Some(best);
        } else {
            for &s in cands.iter().rev() {
                pending.push(s);
            }
            // Pick the highest-priority unvisited pending block: maximum loop depth first, deferring
            // any merge target whose same-depth predecessor is still pending (`[pred, merge]` zero-`b`),
            // and breaking ties by descending `bpi.block_freq` (keeping the hottest `Switch`/diamond
            // arms packed consecutively in the same L1i cache line!) then LIFO!
            let mut best_pos: Option<usize> = None;
            let mut best_depth: u16 = 0;
            let mut best_is_merge = true;
            let mut best_freq: u32 = 0;
            for (idx, &p) in pending.iter().enumerate() {
                if visited[p.index()] {
                    continue;
                }
                let d = f.blocks[p.index()].loop_depth;
                let is_merge = pending.iter().any(|&other| {
                    other != p
                        && !visited[other.index()]
                        && f.blocks[other.index()].loop_depth == d
                        && term_has_succ(f, other.index(), p)
                });
                let pf = bpi.as_ref().map_or(0, |bp| bp.block_freq(p));
                let better = best_pos.is_none()
                    || d > best_depth
                    || (d == best_depth
                        && ((!is_merge && best_is_merge)
                            || (is_merge == best_is_merge && pf >= best_freq)));
                if better {
                    best_depth = d;
                    best_is_merge = is_merge;
                    best_freq = pf;
                    best_pos = Some(idx);
                }
            }
            if let Some(pos) = best_pos {
                let next = pending.remove(pos);
                visited[next.index()] = true;
                cur_opt = Some(next);
            } else {
                cur_opt = None;
            }
        }
    }

    // Phase 2: Reachable cold blocks in RPO, appended strictly after all hot blocks!
    let mut succ_pool: Vec<BlockId> = Vec::with_capacity(n.saturating_mul(2).min(256));
    let mut frames: Vec<(BlockId, usize)> = Vec::with_capacity(n.min(64));
    let mut cold_order: Vec<BlockId> = Vec::new();
    let mut cold_post: Vec<BlockId> = Vec::new();
    for seed in deferred_cold {
        if seed.index() >= n || visited[seed.index()] {
            continue;
        }
        visited[seed.index()] = true;
        succ_pool.clear();
        frames.clear();
        f.blocks[seed.index()].for_each_succ(|s| {
            if s.index() < n && !visited[s.index()] {
                succ_pool.push(s);
            }
        });
        succ_pool.reverse();
        frames.push((seed, 0));
        cold_post.clear();
        while let Some(&(b, base)) = frames.last() {
            if succ_pool.len() > base {
                let next = succ_pool.pop().unwrap();
                if !visited[next.index()] {
                    visited[next.index()] = true;
                    let child_base = succ_pool.len();
                    f.blocks[next.index()].for_each_succ(|s| {
                        if s.index() < n && !visited[s.index()] {
                            succ_pool.push(s);
                        }
                    });
                    succ_pool[child_base..].reverse();
                    frames.push((next, child_base));
                }
            } else {
                frames.pop();
                cold_post.push(b);
            }
        }
        cold_post.reverse();
        cold_order.extend_from_slice(&cold_post);
    }

    let mut order = hot_order;
    order.extend(cold_order);
    debug_assert_eq!(order[0], BlockId::ENTRY);

    // Fast exit if already identically ordered and all blocks reachable.
    let unchanged = order.len() == n && order.iter().enumerate().all(|(i, b)| b.index() == i);
    if !unchanged {
        let mut old_to_new = vec![BlockId::INVALID; n];
        for (new_i, &old_b) in order.iter().enumerate() {
            old_to_new[old_b.index()] = BlockId(new_i as u32);
        }
        let mut old_blocks: Vec<Option<crate::ir::Block>> = f.blocks.drain(..).map(Some).collect();
        let mut new_blocks = Vec::with_capacity(order.len());
        for &old_b in &order {
            let mut blk = old_blocks[old_b.index()].take().unwrap();
            for phi in &mut blk.phis {
                phi.args.retain_mut(|(p, _)| {
                    let np = old_to_new[p.index()];
                    if np != BlockId::INVALID {
                        *p = np;
                        true
                    } else {
                        false
                    }
                });
            }
            for inst in &mut blk.insts {
                if let Inst::Call(ci) = inst
                    && let Some(lp) = &mut ci.lpad
                {
                    let nlp = old_to_new[lp.index()];
                    if nlp != BlockId::INVALID {
                        *lp = nlp;
                    } else {
                        ci.lpad = None;
                    }
                }
            }
            blk.term.remap_succs(|s| {
                let ns = old_to_new[s.index()];
                debug_assert_ne!(ns, BlockId::INVALID, "reachable block jumped to unreachable succ");
                *s = ns;
            });
            new_blocks.push(blk);
        }
        f.blocks = new_blocks;
    }

    // 3. Polarize `BrICmp`/`BrICmpImm` so that whenever `then_bb == bi + 1` (immediate fallthrough) and
    // `else_bb != bi + 1`, we invert the condition and put the fallthrough in `else_bb` -> zero taken branch!
    let nb = f.blocks.len();
    for bi in 0..nb {
        let next = BlockId((bi + 1) as u32);
        match &mut f.blocks[bi].term {
            Terminator::BrICmp { op, then_bb, else_bb, .. }
            | Terminator::BrICmpImm { op, then_bb, else_bb, .. } => {
                if *then_bb == next && *else_bb != next {
                    *op = op.invert();
                    std::mem::swap(then_bb, else_bb);
                }
            }
            _ => {}
        }
    }

    // 4. Wave 130: Split hot fallthrough critical edges (`bi -> bi + 1` where `bi` has 2 distinct branch targets,
    // neither block is cold, and `bi + 1` has non-trivial Phi inputs from `bi`) IN PLACE right between `bi` and
    // `bi + 1`. Otherwise both ARM64 `isel.rs` and x86_64 `x64/isel.rs` append a tail Phi-copy trampoline at the
    // very end of the function (`b tail; ...; tail: mov r, k; b bi+1`), paying 2 taken branches + an I-cache hop
    // on hot fast paths (`16,891` sites across `rustc-main`, incl. `intern_ty`/`intern_predicate`/`mk_args`!).
    if nb >= 2 {
        let mut is_lpad_final = vec![false; nb];
        for blk in &f.blocks {
            for inst in &blk.insts {
                if let Inst::Call(ci) = inst
                    && let Some(lp) = ci.lpad
                    && lp.index() < nb
                {
                    is_lpad_final[lp.index()] = true;
                }
            }
        }
        // `0` = none, `1` = split `else_bb == bi + 1`, `2` = split `then_bb == bi + 1` (for `BrIf`).
        let mut split_kind = vec![0u8; nb];
        let mut n_splits = 0usize;
        for bi in 0..(nb - 1) {
            if f.blocks[bi].is_cold || f.blocks[bi + 1].is_cold || is_lpad_final[bi + 1] {
                continue;
            }
            if f.blocks[bi + 1].phis.is_empty() {
                continue;
            }
            let next = BlockId((bi + 1) as u32);
            let kind = match f.blocks[bi].term {
                Terminator::BrICmp { then_bb, else_bb, .. }
                | Terminator::BrICmpImm { then_bb, else_bb, .. }
                    if else_bb == next && then_bb != next =>
                {
                    1
                }
                Terminator::BrIf { then_bb, else_bb, .. } if else_bb == next && then_bb != next => 1,
                Terminator::BrIf { then_bb, else_bb, .. } if then_bb == next && else_bb != next => 2,
                _ => 0,
            };
            if kind == 0 {
                continue;
            }
            let src_bb = BlockId(bi as u32);
            let needs_copy = f.blocks[bi + 1]
                .phis
                .iter()
                .any(|phi| phi.args.len() >= 2 && phi.args.iter().any(|&(p, v)| p == src_bb && v.is_valid()));
            if needs_copy {
                split_kind[bi] = kind;
                n_splits += 1;
            }
        }
        if n_splits > 0 {
            let mut old_to_new = Vec::with_capacity(nb);
            let mut cur_id = 0u32;
            for &sk in &split_kind {
                old_to_new.push(BlockId(cur_id));
                cur_id += 1;
                if sk != 0 {
                    cur_id += 1;
                }
            }
            let depths: Vec<u16> = f.blocks.iter().map(|b| b.loop_depth).collect();
            let old_blocks = std::mem::take(&mut f.blocks);
            let mut final_blocks = Vec::with_capacity(cur_id as usize);
            for (bi, mut blk) in old_blocks.into_iter().enumerate() {
                for phi in &mut blk.phis {
                    for (p, _) in &mut phi.args {
                        let pi = p.index();
                        *p = if pi + 1 == bi && split_kind[pi] != 0 {
                            BlockId(old_to_new[pi].0 + 1)
                        } else {
                            old_to_new[pi]
                        };
                    }
                }
                for inst in &mut blk.insts {
                    if let Inst::Call(ci) = inst
                        && let Some(lp) = &mut ci.lpad
                    {
                        *lp = old_to_new[lp.index()];
                    }
                }
                let sk = split_kind[bi];
                if sk != 0 {
                    let edge_bb = BlockId(old_to_new[bi].0 + 1);
                    match &mut blk.term {
                        Terminator::BrICmp { then_bb, else_bb, .. }
                        | Terminator::BrICmpImm { then_bb, else_bb, .. }
                        | Terminator::BrIf { then_bb, else_bb, .. } => {
                            if sk == 1 {
                                *then_bb = old_to_new[then_bb.index()];
                                *else_bb = edge_bb;
                            } else {
                                *then_bb = edge_bb;
                                *else_bb = old_to_new[else_bb.index()];
                            }
                        }
                        _ => unreachable!(),
                    }
                    final_blocks.push(blk);
                    final_blocks.push(crate::ir::Block {
                        phis: Vec::new(),
                        insts: Vec::new(),
                        term: Terminator::Jump(old_to_new[bi + 1]),
                        loop_depth: depths[bi].min(depths[bi + 1]),
                        is_cold: false,
                    });
                } else {
                    blk.term.remap_succs(|s| *s = old_to_new[s.index()]);
                    final_blocks.push(blk);
                }
            }
            f.blocks = final_blocks;
        }
    }

    // 4b. Wave 130: Pre-target splitting for hot taken critical edges and conditional loop backedges.
    // Whenever hot block `ti` (`1 <= ti < nb`) has Phi nodes and `ti - 1` does NOT fall through into `ti`
    // (or `ti` is a loop header `depth[ti] > depth[ti - 1]` with a hot conditional backedge `src >= ti`),
    // inserting a single inline `edge_bb` (`Jump(ti)`) immediately BEFORE `ti` lets `src -> edge_bb`
    // execute its Phi copies and fall straight through into `ti` (`1` branch instead of `2`, eliminating
    // cold tail `b.cc tramp -> mov -> b ti` double-jumps!).
    let nb2 = f.blocks.len();
    if nb2 >= 2 {
        let mut is_lpad2 = vec![false; nb2];
        for blk in &f.blocks {
            for inst in &blk.insts {
                if let Inst::Call(ci) = inst
                    && let Some(lp) = ci.lpad
                    && lp.index() < nb2
                {
                    is_lpad2[lp.index()] = true;
                }
            }
        }
        let mut split_src: Vec<Option<usize>> = vec![None; nb2];
        let mut n_pre_splits = 0usize;
        for ti in 1..nb2 {
            if f.blocks[ti].is_cold
                || is_lpad2[ti]
                || f.blocks[ti].phis.is_empty()
                || f.blocks[ti].phis.iter().all(|phi| phi.args.len() < 2)
            {
                continue;
            }
            let t_id = BlockId(ti as u32);
            let prev_targets_t = match &f.blocks[ti - 1].term {
                Terminator::Jump(s) => *s == t_id,
                Terminator::BrIf { then_bb, else_bb, .. }
                | Terminator::BrICmp { then_bb, else_bb, .. }
                | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                    *then_bb == t_id || *else_bb == t_id
                }
                Terminator::Switch { default, cases, .. } => {
                    *default == t_id || cases.iter().any(|&(_, c)| c == t_id)
                }
                _ => false,
            };
            let t_depth = f.blocks[ti].loop_depth;
            let is_loop_hdr_entry = t_depth > f.blocks[ti - 1].loop_depth;
            if prev_targets_t && !is_loop_hdr_entry {
                continue;
            }
            let mut best: Option<(bool, u16, usize, usize)> = None;
            for &(p, v) in &f.blocks[ti].phis[0].args {
                let si = p.index();
                if si == ti - 1 || si >= nb2 || f.blocks[si].is_cold {
                    continue;
                }
                let is_cond_edge = match f.blocks[si].term {
                    Terminator::BrIf { then_bb, else_bb, .. }
                    | Terminator::BrICmp { then_bb, else_bb, .. }
                    | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                        then_bb != else_bb && (then_bb == t_id || else_bb == t_id)
                    }
                    _ => false,
                };
                if !is_cond_edge {
                    continue;
                }
                let is_backedge = si >= ti && f.blocks[si].loop_depth >= t_depth;
                if prev_targets_t && !is_backedge {
                    continue;
                }
                let has_valid = v.is_valid()
                    || f.blocks[ti]
                        .phis
                        .iter()
                        .any(|phi| phi.args.iter().any(|&(pp, pv)| pp == p && pv.is_valid()));
                if !has_valid {
                    continue;
                }
                let dist = (si as isize - ti as isize).unsigned_abs();
                let cand = (is_backedge, f.blocks[si].loop_depth, usize::MAX - dist, si);
                if best.is_none_or(|b| cand > b) {
                    best = Some(cand);
                }
            }
            if let Some((_, _, _, si)) = best {
                split_src[ti] = Some(si);
                n_pre_splits += 1;
            }
        }
        if n_pre_splits > 0 {
            let mut old_to_new = Vec::with_capacity(nb2);
            let mut cur_id = 0u32;
            for &src in &split_src {
                if src.is_some() {
                    cur_id += 1;
                }
                old_to_new.push(BlockId(cur_id));
                cur_id += 1;
            }
            let depths: Vec<u16> = f.blocks.iter().map(|b| b.loop_depth).collect();
            let old_blocks = std::mem::take(&mut f.blocks);
            let mut final_blocks = Vec::with_capacity(cur_id as usize);
            for (bi, mut blk) in old_blocks.into_iter().enumerate() {
                if let Some(si) = split_src[bi] {
                    final_blocks.push(crate::ir::Block {
                        phis: Vec::new(),
                        insts: Vec::new(),
                        term: Terminator::Jump(old_to_new[bi]),
                        loop_depth: depths[si].min(depths[bi]),
                        is_cold: false,
                    });
                }
                for phi in &mut blk.phis {
                    for (p, _) in &mut phi.args {
                        let pi = p.index();
                        *p = if split_src[bi] == Some(pi) {
                            BlockId(old_to_new[bi].0 - 1)
                        } else {
                            old_to_new[pi]
                        };
                    }
                }
                for inst in &mut blk.insts {
                    if let Inst::Call(ci) = inst
                        && let Some(lp) = &mut ci.lpad
                    {
                        *lp = old_to_new[lp.index()];
                    }
                }
                match &mut blk.term {
                    Terminator::BrIf { then_bb, else_bb, .. }
                    | Terminator::BrICmp { then_bb, else_bb, .. }
                    | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                        let remap_edge = |tgt: BlockId| -> BlockId {
                            let ti = tgt.index();
                            if split_src[ti] == Some(bi) {
                                BlockId(old_to_new[ti].0 - 1)
                            } else {
                                old_to_new[ti]
                            }
                        };
                        *then_bb = remap_edge(*then_bb);
                        *else_bb = remap_edge(*else_bb);
                    }
                    _ => blk.term.remap_succs(|s| *s = old_to_new[s.index()]),
                }
                final_blocks.push(blk);
            }
            f.blocks = final_blocks;
        }
    }
}

/// Computes BOLT / C³-style whole-program hot/cold `__TEXT.__text` function order (`ModuleBuf::func_order`) returning
/// a complete permutation of `0..m.n_funcs as u32`.
///
/// Uses Pettis-Hansen / C³ bottom-up edge-weight call-chain clustering capped at Apple Silicon's 128 KiB L1i working
/// set, then orders surviving non-cold clusters with `entry_func`'s cluster first, followed by descending hot-density
/// (`cluster_heat / est_bytes`) so dense hot query/arena/hash-table kernels pack into the first 16 KiB iTLB pages,
/// and segregates ALL cold panic/abort/error functions strictly to the tail.
pub fn compute_func_order(fns: &[Option<SsaFn>], m: &ModuleBuf) -> Vec<u32> {
    compute_func_order_with_ranges(fns, m, None)
}

/// Computes whole-program `__TEXT.__text` function order using hardware-PMU PGO `profile`
/// when present (C³ / ExtTSP True Hot-Ribbon Packing into the first `2 MiB` superpage),
/// gracefully falling back to static C³ + module-locality ordering when `profile` is `None`
/// or has zero symbol overlap with `m`.
pub fn compute_func_order_with_profile(
    fns: &[Option<SsaFn>],
    m: &ModuleBuf,
    profile: Option<&crate::pgo_profile::ProfileData>,
) -> Vec<u32> {
    compute_func_order_with_ranges_and_profile(fns, m, None, profile)
}

pub(crate) fn compute_func_order_with_ranges(
    fns: &[Option<SsaFn>],
    m: &ModuleBuf,
    fn_ranges_hint: Option<&[(u32, u32)]>,
) -> Vec<u32> {
    let active = crate::pgo_profile::active_profile();
    compute_func_order_with_ranges_and_profile(fns, m, fn_ranges_hint, active.as_deref())
}

/// Computes `m.func_order` and marks profiled PGO hot+warm prefix functions with
/// [`concorde_codegen::ir::FN_HINT_PGO_HOT`] so `concorde-codegen`'s post-ICF `native.rs`
/// layout preserves our exact Stage-4 ExtTSP Hot Ribbon verbatim at the front of `__TEXT,__text`
/// and protects profiled-hot helpers (e.g. hot `drop_glue`/`reserve_rehash`) from `__text_cold`!
pub(crate) fn apply_func_order_with_ranges(
    fns: &[Option<SsaFn>],
    m: &mut ModuleBuf,
    fn_ranges_hint: Option<&[(u32, u32)]>,
) {
    let active = crate::pgo_profile::active_profile();
    apply_func_order_with_ranges_and_profile(fns, m, fn_ranges_hint, active.as_deref());
}

fn apply_func_order_with_ranges_and_profile(
    fns: &[Option<SsaFn>],
    m: &mut ModuleBuf,
    fn_ranges_hint: Option<&[(u32, u32)]>,
    profile: Option<&crate::pgo_profile::ProfileData>,
) {
    let (order, pgo_hot_n) =
        compute_func_order_with_ranges_and_profile_counted(fns, m, fn_ranges_hint, profile);
    if pgo_hot_n > 0 {
        for &fid in &order[..pgo_hot_n.min(order.len())] {
            m.set_fn_hint(fid, concorde_codegen::ir::FN_HINT_PGO_HOT);
        }
    }
    m.func_order = order;
}

fn compute_func_order_with_ranges_and_profile(
    fns: &[Option<SsaFn>],
    m: &ModuleBuf,
    fn_ranges_hint: Option<&[(u32, u32)]>,
    profile: Option<&crate::pgo_profile::ProfileData>,
) -> Vec<u32> {
    compute_func_order_with_ranges_and_profile_counted(fns, m, fn_ranges_hint, profile).0
}

fn compute_func_order_with_ranges_and_profile_counted(
    fns: &[Option<SsaFn>],
    m: &ModuleBuf,
    fn_ranges_hint: Option<&[(u32, u32)]>,
    profile: Option<&crate::pgo_profile::ProfileData>,
) -> (Vec<u32>, usize) {
    // Greedy hottest-edge C³ clusters up to 32 KiB (2 Apple Silicon 16 KiB iTLB pages, maximizing 192 KiB L1i
    // pure-hot density!) with 3-hop PageRank call-graph heat propagation so hot caller↔callee chains (`intern_ty <->
    // Sharded::lock`, `mk_args`, `mk_type_list`, `writeback`, `RawTable::find`) pack tightly at the front of `__TEXT.__text`!
    const MAX_CLUSTER_BYTES: u64 = 32 * 1024;
    const MAX_CLUSTER_FUNCS: usize = 64;
    const PAGE_DENSE_BYTES: u64 = 16 * 1024;

    let n = m.n_funcs;
    if n == 0 {
        return (Vec::new(), 0);
    }
    if n == 1 {
        return (vec![0], 0);
    }

    // 1. Classify cold (Tier 3: panics/aborts/grow/contended) and warm-cold (Tier 2: diagnostics/lint/pretty/Debug)
    //    functions across ALL `0..n` (both lifted `SsaFn` and unlifted fallback functions).
    let mut is_cold = vec![false; n];
    let mut is_warm_cold = vec![false; n];
    for fid in 0..n {
        let hint_cold = (m.fn_hints.get(fid).copied().unwrap_or(0) & FN_HINT_COLD) != 0;
        let name = m.names.get(fid).map(|s| s.as_ref()).unwrap_or("");
        if let Some(Some(f)) = fns.get(fid) {
            is_cold[fid] = f.is_cold || hint_cold;
        } else {
            is_cold[fid] = hint_cold || is_cold_symbol_name(name);
        }
        if !is_cold[fid]
            && (is_cold_diag_caller_name(name)
                || name.contains("rustc_target4spec4json")
                || name.contains("rustc_target4spec7targets")
                || name.contains("annotate_snippets")
                || name.contains("AlwaysErrorOnGenericParam")
                || name.contains("DetectNonGenericPointeeAttr")
                || name.contains("dump_mir"))
        {
            is_warm_cold[fid] = true;
        }
    }
    let entry_u32 = m.entry_func;
    if (entry_u32 as usize) < n {
        is_cold[entry_u32 as usize] = false;
        is_warm_cold[entry_u32 as usize] = false;
    }
    for &(_, fid) in &m.exports {
        if (fid as usize) < n {
            is_cold[fid as usize] = false;
            is_warm_cold[fid as usize] = false;
        }
    }

    // 2. Build weighted hot-only outgoing call graph, estimated hot code bytes, and intrinsic loop/switch heat.
    //    Direct `Call`/`TailCall` weight = `(2 << (loop_depth.min(3) * 2)).min(32)` (`2` at depth 0, `8` at depth 1,
    //    `32` at depth >= 2; discounted to `2` for unlikely `< 20%` BPI in-loop slow paths);
    //    indirect `GlobalAddr` ref weight = `1` (strictly distinguished from direct calls!).
    let mut adj: Vec<Vec<(u32, u64)>> = vec![Vec::new(); n];
    let mut est_bytes: Vec<u64> = vec![16; n];
    let mut loop_heat: Vec<u64> = vec![0; n];
    let mut has_switch: Vec<bool> = vec![false; n];
    let ops = m.ops.as_slice();
    let owned_ranges: Vec<(u32, u32)>;
    let fn_ranges_ref: &[(u32, u32)] = match fn_ranges_hint {
        Some(r) => r,
        None => {
            owned_ranges = compute_fn_op_ranges(m);
            &owned_ranges
        }
    };
    let adj_raw = DisjointMut::new(&mut adj);
    let bytes_raw = DisjointMut::new(&mut est_bytes);
    let lheat_raw = DisjointMut::new(&mut loop_heat);
    let sw_raw = DisjointMut::new(&mut has_switch);
    let names_ref: &[Box<str>] = &m.names;
    let imports_ref: &[String] = &m.imports;
    shared_pool().for_each_claimed(n, 64, |fid| {
        let mut weights: FxMap<u32, u64> = FxMap::default();
        let mut sz: u64 = 16;
        let mut lh: u64 = 0;
        let mut sw = false;
        if let Some(Some(f)) = fns.get(fid) {
            let mut hot_insts = 0u64;
            let mut max_loop_d = 0u16;
            for b in &f.blocks {
                if !b.is_cold && b.loop_depth > max_loop_d {
                    max_loop_d = b.loop_depth;
                }
            }
            // Discount direct calls inside statically unlikely in-loop slow paths (`< 20%` of entry freq) so rare
            // fallback callees don't receive loop-amplified `w = 8..32` and hijack hot-loop I-cache adjacency!
            let bpi_opt = (max_loop_d > 0 && f.blocks.len() > 2).then(|| {
                crate::prefetch::estimate_branch_probs_with_profile_and_names(
                    f,
                    profile,
                    names_ref,
                    imports_ref,
                )
            });
            let entry_freq = bpi_opt.as_ref().map_or(0, |bpi| bpi.block_freq(BlockId::ENTRY));
            for (bi, b) in f.blocks.iter().enumerate() {
                if b.is_cold {
                    continue;
                }
                hot_insts += (b.insts.len() as u64) + 1;
                if let Terminator::Switch { cases, .. } = &b.term
                    && cases.len() >= 4
                {
                    sw = true;
                }
                let mut w: u64 = (2u64 << (b.loop_depth.min(3) * 2)).min(32);
                if b.loop_depth > 0
                    && let Some(ref bpi) = bpi_opt
                    && bpi.block_freq(BlockId(bi as u32)).saturating_mul(5) < entry_freq
                {
                    w = 2;
                }
                for inst in &b.insts {
                    match inst {
                        Inst::Call(ci) => {
                            if let CallTarget::Direct(c) = ci.target
                                && (c as usize) < n
                                && c as usize != fid
                            {
                                *weights.entry(c).or_insert(0) += w;
                            }
                        }
                        Inst::GlobalAddr { kind: GlobalKind::Func(c), .. } => {
                            if (*c as usize) < n && *c as usize != fid {
                                weights.entry(*c).or_insert(1);
                            }
                        }
                        _ => {}
                    }
                }
                if let Terminator::TailCall { target: CallTarget::Direct(c), .. } = b.term
                    && (c as usize) < n
                    && c as usize != fid
                {
                    *weights.entry(c).or_insert(0) += w;
                }
            }
            if max_loop_d > 0 {
                lh = 64u64 << (max_loop_d.min(4) - 1);
            }
            sz = (hot_insts * 4).clamp(16, 65_536);
        } else if let Some(&(st, en)) = fn_ranges_ref.get(fid)
            && en > st
        {
            sz = (((en - st) as u64) * 8).clamp(16, 65_536);
            for op in &ops[st as usize..en as usize] {
                match op.code {
                    OP_CALL | OP_TAILCALL => {
                        let c = op.a as usize;
                        if c < n && c != fid {
                            *weights.entry(op.a).or_insert(0) += 2;
                        }
                    }
                    OP_FUNCADDR => {
                        let c = op.a as usize;
                        if c < n && c != fid {
                            weights.entry(op.a).or_insert(1);
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut edges: Vec<(u32, u64)> = weights.into_iter().collect();
        edges.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        // SAFETY: disjoint `fid`.
        unsafe {
            *adj_raw.get_mut(fid) = edges;
            *bytes_raw.get_mut(fid) = sz;
            *lheat_raw.get_mut(fid) = lh;
            *sw_raw.get_mut(fid) = sw;
        }
    });

    // P2-1 AutoFDO: True Hot-Ribbon Function Packing (C³ + ExtTSP call-chain affinity into the
    // first `2 MiB` superpage of `__TEXT.__text`) whenever `profile` matches functions in `m`.
    if let Some(prof) = profile
        && !prof.is_empty()
        && let Some((pgo_order, pgo_hot_n)) =
            compute_pgo_hot_ribbon_order(m, prof, &adj, &est_bytes, &is_cold, &is_warm_cold)
    {
        return (pgo_order, pgo_hot_n);
    }

    // 3. Separate incoming fan-in demand (`in_callers`, `in_loop_callers`, `in_weight`) from outgoing call weight
    //    so once-called giant functions can NEVER outscore high-fan-in hot kernels or drag them into 32 KiB clusters!
    let mut in_weight = vec![0u64; n];
    let mut out_weight = vec![0u64; n];
    let mut in_callers = vec![0u32; n];
    let mut in_loop_callers = vec![0u32; n];
    let mut has_indirect_ref = vec![false; n];
    for r in &m.relocs {
        if let RelocTarget::Func(fid) = r.target
            && (fid.0 as usize) < n
        {
            has_indirect_ref[fid.0 as usize] = true;
        }
    }
    let mut all_edges: Vec<(u32, u32, u64)> = Vec::new();
    for (u, edges) in adj.iter().enumerate() {
        if is_cold[u] || is_warm_cold[u] {
            continue;
        }
        for &(v, w) in edges {
            let vi = v as usize;
            if !is_cold[vi] && !is_warm_cold[vi] {
                out_weight[u] = out_weight[u].saturating_add(w);
                in_weight[vi] = in_weight[vi].saturating_add(w);
                if w >= 2 {
                    in_callers[vi] = in_callers[vi].saturating_add(1);
                    all_edges.push((u as u32, v, w));
                } else {
                    has_indirect_ref[vi] = true;
                }
                if w >= 8 {
                    in_loop_callers[vi] = in_loop_callers[vi].saturating_add(1);
                }
            }
        }
    }

    // 3. Base static heat (fan-in + loop callers + intrinsic loop/switch density) + 2-hop PageRank propagation!
    //    On real multi-function programs (`n >= 64`), any non-entry, non-export function that has ZERO hot callers
    //    and ZERO address-taken/vtable references is only ever called from cold/panic/lpad blocks -> relegate to Tier 2!
    if n >= 64 {
        let mut is_exported = vec![false; n];
        if (entry_u32 as usize) < n {
            is_exported[entry_u32 as usize] = true;
        }
        for &(_, fid) in &m.exports {
            if (fid as usize) < n {
                is_exported[fid as usize] = true;
            }
        }
        if let Some((pers, _)) = m.personality
            && (pers.0 as usize) < n
        {
            is_exported[pers.0 as usize] = true;
        }
        for (fid, name) in m.names.iter().enumerate().take(n) {
            if name.contains("__rdl_")
                || name.contains("__rust_alloc")
                || name.contains("__rust_dealloc")
                || name.contains("__rust_realloc")
            {
                is_exported[fid] = true;
                is_cold[fid] = false;
                is_warm_cold[fid] = false;
            }
        }
        for fid in 0..n {
            if !is_cold[fid]
                && !is_warm_cold[fid]
                && !is_exported[fid]
                && in_callers[fid] == 0
                && !has_indirect_ref[fid]
            {
                is_warm_cold[fid] = true;
            }
        }
    }
    let mut fn_heat = vec![0u64; n];
    for fid in 0..n {
        if is_cold[fid] || is_warm_cold[fid] {
            continue;
        }
        let sw_bonus: u64 = if has_switch[fid] { 48 } else { 0 };
        // Strongly prioritize distinct cross-compiler fan-in (`in_callers`) over isolated recursive AST-visitor
        // loop cliques so core kernels (`intern_ty`, `mk_args`, `Sharded::lock`) always own pages 0..30!
        fn_heat[fid] = in_weight[fid]
            .saturating_mul(2)
            .saturating_add((in_callers[fid] as u64).saturating_mul(128))
            .saturating_add((in_loop_callers[fid] as u64).saturating_mul(128))
            .saturating_add(loop_heat[fid].min(128))
            .saturating_add(sw_bonus);
    }
    if (entry_u32 as usize) < n {
        fn_heat[entry_u32 as usize] = fn_heat[entry_u32 as usize].saturating_add(64);
    }
    for &(_, fid) in &m.exports {
        if (fid as usize) < n && !is_cold[fid as usize] && !is_warm_cold[fid as usize] {
            fn_heat[fid as usize] = fn_heat[fid as usize].saturating_add(8);
        }
    }

    // 3-hop call-graph heat propagation:
    // - Forward (`caller -> callee`): hot callers (`intern_ty`/`mk_args`/`mk_type_list`) push 50% of their heat
    //   into their direct callees (`Sharded::lock`, `RawTable::find`, `TypedArena::alloc`) so low-fan-in hot
    //   callees inherit hot-core priority instead of landing at 72.9%!
    // - Backward (`hot callee -> reachable caller`): direct callers OR query-table/vtable (`m.relocs` / `GlobalAddr`)
    //   dispatchers (`serialize::Option<Span>`, `alloc_steal_mir`, `closure_captures`, `make_owner_info`, `writeback`,
    //   `rmeta::decoder`) that call hot kernels inside loops/switches OR call ultra-hot core kernels (`heat >= 512`)
    //   inherit a bounded boost (capped per-hop so shared core kernels stay strictly at pages 0..3!).
    let mut next_heat = vec![0u64; n];
    for _ in 0..3 {
        next_heat.copy_from_slice(&fn_heat);
        for (u, edges) in adj.iter().enumerate() {
            if is_cold[u] || is_warm_cold[u] {
                continue;
            }
            let hu = fn_heat[u];
            let ow = out_weight[u];
            let reachable_u = in_callers[u] >= 1 || has_indirect_ref[u];
            let mut back_gain = 0u64;
            for &(v, w) in edges {
                let vi = v as usize;
                if is_cold[vi] || is_warm_cold[vi] || w < 2 {
                    continue;
                }
                if hu > 0 && ow > 0 {
                    let fwd = ((hu as u128).saturating_mul(w as u128) / (ow as u128 * 2)).min(1_000_000) as u64;
                    next_heat[vi] = next_heat[vi].saturating_add(fwd);
                }
                if reachable_u && back_gain < 2048 {
                    let hv = fn_heat[vi];
                    let back = if (w >= 8 || has_switch[u]) && hv >= 64 {
                        (hv / 6).min(1024)
                    } else if hv >= 256 {
                        (hv / 8).min(768)
                    } else {
                        0
                    };
                    if back > 0 {
                        back_gain = back_gain.saturating_add(back).min(2048);
                    }
                }
            }
            if back_gain > 0 {
                next_heat[u] = next_heat[u].saturating_add(back_gain);
            }
        }
        std::mem::swap(&mut fn_heat, &mut next_heat);
    }

    // Sort edges descending by `w * (1 + min(heat[u], heat[v]) / 32)` so hot caller↔callee pairs
    // (`intern_ty <-> Sharded::lock`, `mk_args <-> intern_ty`) ALWAYS merge before cold edges!
    all_edges.sort_unstable_by(|&(u1, v1, w1), &(u2, v2, w2)| {
        let s1 = (w1 as u128).saturating_mul(1u128 + (fn_heat[u1 as usize].min(fn_heat[v1 as usize]) as u128 / 32));
        let s2 = (w2 as u128).saturating_mul(1u128 + (fn_heat[u2 as usize].min(fn_heat[v2 as usize]) as u128 / 32));
        s2.cmp(&s1)
            .then_with(|| w2.cmp(&w1))
            .then_with(|| {
                let h1 = fn_heat[u1 as usize].saturating_add(fn_heat[v1 as usize]);
                let h2 = fn_heat[u2 as usize].saturating_add(fn_heat[v2 as usize]);
                h2.cmp(&h1)
            })
            .then_with(|| u1.cmp(&u2))
            .then_with(|| v1.cmp(&v2))
    });

    // 4. Unwalled greedy hottest-edge C³ clustering up to 64 KiB across non-cold Tier-0/1 functions
    //    (with anti-dilution guard preventing cold 1-caller wrappers from padding shared high-fan-in kernels!).
    struct Cluster {
        members: Vec<u32>,
        bytes: u64,
        heat: u64,
        peak_heat: u64,
        has_entry: bool,
    }
    let mut clusters: Vec<Cluster> = (0..n as u32)
        .map(|u| {
            let ui = u as usize;
            if is_cold[ui] || is_warm_cold[ui] {
                Cluster { members: Vec::new(), bytes: 0, heat: 0, peak_heat: 0, has_entry: false }
            } else {
                Cluster {
                    members: vec![u],
                    bytes: est_bytes[ui],
                    heat: fn_heat[ui],
                    peak_heat: fn_heat[ui],
                    has_entry: u == entry_u32,
                }
            }
        })
        .collect();
    let mut cluster_of: Vec<u32> = (0..n as u32).collect();

    for (u, v, w) in all_edges {
        let ui = u as usize;
        let vi = v as usize;
        let cu = cluster_of[ui] as usize;
        let cv = cluster_of[vi] as usize;
        if cu == cv {
            continue;
        }
        // Keep `entry_func` strictly at the front of its cluster (never prepend a caller in front of `entry_func`).
        if clusters[cv].has_entry {
            continue;
        }
        // Anti-dilution guard: prevent a low-fan-in (`< 2` callers) wrapper from absorbing/padding a shared
        // high-fan-in kernel (`>= 4` callers), while ALWAYS allowing hot caller↔callee chains (`intern_ty <-> Sharded::lock`,
        // `mk_args <-> intern_ty`, `writeback <-> intern_ty`, `entry -> hot`) to merge!
        if !clusters[cu].has_entry && in_callers[vi] >= 4 && in_callers[ui] < 2 {
            continue;
        }
        let max_bytes = if clusters[cu].has_entry { PAGE_DENSE_BYTES } else { MAX_CLUSTER_BYTES };
        let merged_bytes = clusters[cu].bytes.saturating_add(clusters[cv].bytes);
        let merged_len = clusters[cu].members.len() + clusters[cv].members.len();
        if merged_bytes > max_bytes || merged_len > MAX_CLUSTER_FUNCS {
            continue;
        }
        // Avoid diluting a >=8 KiB hot cluster with non-loop (`w < 8`) cold/lukewarm (`< peak/6`) members so the
        // first 192 KiB Apple Silicon L1i working set stays 100% pure hot code!
        if (w <= 1
            || (w < 8 && fn_heat[vi].saturating_mul(6) < clusters[cu].peak_heat))
            && clusters[cu].bytes >= PAGE_DENSE_BYTES / 2
        {
            continue;
        }
        let mut moved = std::mem::take(&mut clusters[cv].members);
        let moved_bytes = clusters[cv].bytes;
        let moved_heat = clusters[cv].heat;
        let moved_peak = clusters[cv].peak_heat;
        clusters[cv].bytes = 0;
        clusters[cv].heat = 0;
        clusters[cv].peak_heat = 0;
        for &m_fid in &moved {
            cluster_of[m_fid as usize] = cu as u32;
        }
        clusters[cu].members.append(&mut moved);
        clusters[cu].bytes = clusters[cu].bytes.saturating_add(moved_bytes);
        clusters[cu].heat = clusters[cu].heat.saturating_add(moved_heat);
        clusters[cu].peak_heat = clusters[cu].peak_heat.max(moved_peak);
    }

    // 5. Order surviving Tier-0/1 clusters by SCALE-INVARIANT sublinear C³ iTLB density:
    //    `eff_heat / isqrt(avg_bytes + 1024)` where `eff_heat = max(avg_heat, peak_heat / 2)`!
    //    Dividing by `members.len()` eliminates `sqrt(K)` multi-function warm-cluster inflation so compact Tier-0
    //    ultra-hot core kernels (`intern_ty`, `Sharded::lock`, `mk_args`, `mk_type_list`) stay glued to pages 0..30
    //    while 1–8 KiB hot query dispatchers pack tightly behind them ahead of tiny 2-caller cold stubs!
    let mut active_clusters: Vec<usize> = clusters
        .iter()
        .enumerate()
        .filter_map(|(ci, c)| (!c.members.is_empty()).then_some(ci))
        .collect();
    let cluster_score = |c: &Cluster| -> (u128, u128) {
        let k = (c.members.len() as u64).max(1);
        let avg_heat = c.heat / k;
        let eff_heat = avg_heat.max(c.peak_heat / 2);
        let avg_bytes = c.bytes / k;
        let denom = avg_bytes.saturating_add(1024).isqrt().max(1);
        (eff_heat as u128, denom as u128)
    };
    active_clusters.sort_unstable_by(|&a, &b| {
        let ca = &clusters[a];
        let cb = &clusters[b];
        cb.has_entry
            .cmp(&ca.has_entry)
            .then_with(|| (cb.heat > 0).cmp(&(ca.heat > 0)))
            .then_with(|| {
                let (ha, da_den) = cluster_score(ca);
                let (hb, db_den) = cluster_score(cb);
                hb.saturating_mul(da_den).cmp(&ha.saturating_mul(db_den))
            })
            .then_with(|| cb.peak_heat.cmp(&ca.peak_heat))
            .then_with(|| cb.heat.cmp(&ca.heat))
            .then_with(|| ca.members[0].cmp(&cb.members[0]))
    });

    const HOT_CORE_BYTES: u64 = 512 * 1024;
    let total_active_bytes: u64 = active_clusters.iter().map(|&ci| clusters[ci].bytes).sum();
    let mut order = Vec::with_capacity(n);
    if total_active_bytes <= HOT_CORE_BYTES || active_clusters.len() <= 64 {
        for ci in active_clusters {
            order.extend_from_slice(&clusters[ci].members);
        }
    } else {
        // Wave 127: Two-zone hot layout for large binaries (`> 512 KiB`, e.g. `rustc-main` 40 MiB):
        // - Tier 0 (`0..512 KiB`): Ultra-hot high-fan-in C³ core kernels stay pinned at the very front of `__text`.
        // - Tier 1 (`>= 512 KiB`): Group remaining C³ clusters by defining Rust module `(crate, m1, m2, m3)` (ordered
        //   by descending aggregate crate heat, preserving C³ density order within each module!) so phase-local code
        //   (`borrowck::region_infer`, `hir_typeck::fn_ctxt`, `traits::select`, `infer::relate`) packs onto contiguous
        //   16 KiB iTLB pages instead of scattering across 40 MiB (`-11.2%` 80%/90%/95% iTLB pages on `rustc_middle`!).
        let mut split = 0usize;
        let mut core_bytes = 0u64;
        for (idx, &ci) in active_clusters.iter().enumerate() {
            order.extend_from_slice(&clusters[ci].members);
            core_bytes = core_bytes.saturating_add(clusters[ci].bytes);
            split = idx + 1;
            if core_bytes >= HOT_CORE_BYTES {
                break;
            }
        }
        if split < active_clusters.len() {
            let mut crate_heat: FxMap<&str, u64> = FxMap::default();
            let mut tier1: Vec<(usize, (&str, &str, &str, &str), usize)> =
                Vec::with_capacity(active_clusters.len() - split);
            for (rank, &ci) in active_clusters[split..].iter().enumerate() {
                let rep = clusters[ci].members[0] as usize;
                let name = m.names.get(rep).map(|s| s.as_ref()).unwrap_or("");
                let key = parse_module_locality_key(name);
                if !key.0.is_empty() {
                    let e = crate_heat.entry(key.0).or_insert(0);
                    *e = e.saturating_add(clusters[ci].heat);
                }
                tier1.push((ci, key, rank));
            }
            tier1.sort_unstable_by(|a, b| {
                let ha = if a.1.0.is_empty() { 0 } else { crate_heat.get(a.1.0).copied().unwrap_or(0) };
                let hb = if b.1.0.is_empty() { 0 } else { crate_heat.get(b.1.0).copied().unwrap_or(0) };
                hb.cmp(&ha)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            for (ci, _, _) in tier1 {
                order.extend_from_slice(&clusters[ci].members);
            }
        }
    }

    // 6. Tier 2: Warm-cold diagnostic/lint/pretty-print/Debug functions (strictly after hot code, before panics).
    for fid in 0..n as u32 {
        if is_warm_cold[fid as usize] {
            order.push(fid);
        }
    }

    // 7. Tier 3: Segregate ALL cold panic/abort/error/grow slow paths strictly at the tail of `__TEXT.__text`!
    for fid in 0..n as u32 {
        if is_cold[fid as usize] {
            order.push(fid);
        }
    }

    debug_assert_eq!(order.len(), n);
    (order, 0)
}

/// Evaluates the ExtTSP (Extended Traveling Salesman Problem) call-proximity score for a
/// candidate function order over directed call edges `(caller, callee, weight)`.
///
/// Higher is better: forward caller->callee adjacency within `64 KiB` scores `w * (1 - d/64K)^2`
/// (maximum `w` at distance `0`), while backward calls within `32 KiB` score `0.5 * w * (1 - |d|/32K)^2`.
pub fn ext_tsp_call_score(order: &[u32], est_bytes: &[u64], edges: &[(u32, u32, u64)]) -> f64 {
    const MAX_FWD: f64 = 65_536.0;
    const MAX_BWD: f64 = 32_768.0;
    let n = est_bytes.len();
    let mut start_off = vec![0u64; n];
    let mut cur_off = 0u64;
    for &fid in order {
        let fi = fid as usize;
        if fi < n {
            start_off[fi] = cur_off;
            cur_off = cur_off.saturating_add(est_bytes[fi]);
        }
    }
    let mut score = 0.0f64;
    for &(u, v, w) in edges {
        let ui = u as usize;
        let vi = v as usize;
        if ui >= n || vi >= n || ui == vi || w == 0 {
            continue;
        }
        let u_end = start_off[ui].saturating_add(est_bytes[ui]) as i128;
        let v_start = start_off[vi] as i128;
        let dist = v_start - u_end;
        if dist >= 0 && (dist as f64) < MAX_FWD {
            let r = 1.0 - (dist as f64) / MAX_FWD;
            score += (w as f64) * r * r;
        } else if dist < 0 && ((-dist) as f64) < MAX_BWD {
            let r = 1.0 - ((-dist) as f64) / MAX_BWD;
            score += 0.5 * (w as f64) * r * r;
        }
    }
    score
}

/// P2-1 True Hot-Ribbon Function Packing (C³ + ExtTSP call-chain affinity ordering):
///
/// Packs the real profiled top-90% hot working set contiguously at the very front of
/// `__TEXT.__text` (targeting the first `2 MiB` superpage for minimal L1I / ITLB misses),
/// merges hot caller↔callee chains using exact ExtTSP orientation scoring (`A+B` vs `B+A`),
/// places warm profiled functions directly behind the hot ribbon, and evicts unprofiled and
/// cold functions cleanly to the tail. Returns `None` if `profile` has zero symbol overlap.
fn compute_pgo_hot_ribbon_order(
    m: &ModuleBuf,
    prof: &crate::pgo_profile::ProfileData,
    adj: &[Vec<(u32, u64)>],
    est_bytes: &[u64],
    is_cold: &[bool],
    is_warm_cold: &[bool],
) -> Option<(Vec<u32>, usize)> {
    const MAX_L1I_CLUSTER_BYTES: u64 = 16 * 1024;
    const MAX_L1I_CLUSTER_FUNCS: usize = 20;
    const MAX_HOT_CLUSTER_BYTES: u64 = 32 * 1024;
    const MAX_HOT_CLUSTER_FUNCS: usize = 48;
    const MAX_WARM_CLUSTER_BYTES: u64 = 64 * 1024;
    const MAX_WARM_CLUSTER_FUNCS: usize = 80;
    const SUPERPAGE_BYTES: u64 = 2 * 1024 * 1024;

    let n = m.n_funcs;
    let entry_u32 = m.entry_func;
    let mut name_to_fid: FxMap<u64, Vec<u32>> = FxMap::default();
    let mut stripped_to_fid: FxMap<u64, Vec<u32>> = FxMap::default();
    name_to_fid.reserve(n);
    stripped_to_fid.reserve(n);
    for (fid, name) in m.names.iter().enumerate().take(n) {
        if !name.is_empty() {
            let h = crate::pgo_profile::fn_name_hash(name);
            name_to_fid.entry(h).or_default().push(fid as u32);
            let sh = crate::pgo_profile::stripped_fn_name_hash(name);
            stripped_to_fid.entry(sh).or_default().push(fid as u32);
        }
    }

    let sample_self_mode = prof.is_sample_based();
    let mut pgo_self = vec![0u64; n];
    let mut pgo_incl = vec![0u64; n];
    let mut pgo_heat = vec![0u64; n];
    let mut matched = 0usize;
    let mut exact_matches = 0usize;
    let mut stripped_matches = 0usize;
    for fid in 0..n {
        let name = m.names.get(fid).map(|s| s.as_ref()).unwrap_or("");
        if name.is_empty() {
            continue;
        }
        if let Some((fp, is_exact)) = prof.func_match_kind(name) {
            let dup_cnt = if is_exact {
                let h = crate::pgo_profile::fn_name_hash(name);
                name_to_fid.get(&h).map_or(1, Vec::len)
            } else {
                let sh = crate::pgo_profile::stripped_fn_name_hash(name);
                stripped_to_fid.get(&sh).map_or(1, Vec::len)
            };
            // Prevent un-specialized local-symbol collisions (e.g. 40+ identical `Copied::try_fold`
            // monomorphizations sharing one mangled name) from flooding the Tier-0 Hot Ribbon!
            let self_s = if dup_cnt > 2 { 0 } else { fp.total_samples / (dup_cnt as u64).max(1) };
            let incl_s = fp.entry_count.max(fp.total_samples) / (dup_cnt as u64).max(1);
            if incl_s > 0 || self_s > 0 {
                pgo_self[fid] = self_s;
                pgo_incl[fid] = incl_s.max(self_s);
                let base_heat = if sample_self_mode {
                    if self_s > 0 { self_s } else { 1 }
                } else {
                    incl_s.max(self_s)
                };
                pgo_heat[fid] = base_heat.saturating_add(fp.miss_samples.saturating_mul(2));
                matched += 1;
                if is_exact {
                    exact_matches += 1;
                } else {
                    stripped_matches += 1;
                }
            }
        }
    }
    if matched == 0 {
        return None;
    }

    // 1. Classify into 6 strict non-mixing PGO tiers (Two-Band L1i + L1-iTLB Hot Ribbon):
    //    Tier 0 = L1i Super-Hot Core (top ~45% of matched self samples, strictly packed into the
    //             first ~192 KiB Apple Silicon L1i cache with tight 16 KiB single-page clusters!),
    //    Tier 1 = L1-iTLB Hot Ribbon (`hot_cut <= self < super_hot_cut`, 32 KiB 2-page clusters),
    //    Tier 2 = Warm Profiled (`0 < incl` and `self < hot_cut`, 64 KiB clusters — NEVER merged
    //             into Tier 0/1 so `0`-self callers can never pollute L1i or eject top-30 hot fns!),
    //    Tier 3 = 1-hop static direct callees of Tier-0/1 hot functions (grouped by module),
    //    Tier 4 = unprofiled non-cold (module co-located),
    //    Tier 5 = structurally cold (`is_cold[fid]`).
    let hot_cut = if sample_self_mode {
        prof.hot_threshold_samples.max(2)
    } else {
        prof.hot_threshold_samples.max(1)
    };
    let super_hot_cut = if sample_self_mode {
        let mut pos_self: Vec<u64> = pgo_self.iter().copied().filter(|&s| s >= hot_cut).collect();
        if pos_self.len() >= 32 {
            pos_self.sort_unstable_by(|a, b| b.cmp(a));
            let tot_hot: u64 = pos_self.iter().copied().sum();
            let target = tot_hot.saturating_mul(45) / 100;
            let mut cum = 0u64;
            let mut cut = hot_cut.max(4);
            for s in pos_self {
                cum = cum.saturating_add(s);
                if cum >= target {
                    cut = s.max(hot_cut.max(4));
                    break;
                }
            }
            cut
        } else {
            hot_cut
        }
    } else {
        hot_cut
    };
    let mut tier = vec![4u8; n];
    for fid in 0..n {
        let hot_metric = if sample_self_mode { pgo_self[fid] } else { pgo_incl[fid] };
        if is_cold[fid] && hot_metric < hot_cut {
            tier[fid] = 5;
        } else if hot_metric >= super_hot_cut {
            tier[fid] = 0;
        } else if hot_metric >= hot_cut {
            tier[fid] = 1;
        } else if pgo_incl[fid] > 0 {
            tier[fid] = 2;
        } else if is_warm_cold[fid] {
            tier[fid] = 4;
        }
    }
    let mut one_hop_cnt = 0usize;
    for fid in 0..n {
        if tier[fid] > 1 {
            continue;
        }
        for &(v, sw) in &adj[fid] {
            let vi = v as usize;
            if sw >= 1 && vi < n && tier[vi] == 4 && !is_cold[vi] && !is_warm_cold[vi] {
                tier[vi] = 3;
                one_hop_cnt += 1;
            }
        }
    }

    // 2. Build real directed PGO call-edge list (both direct + profiled indirect `dyn Trait` edges!).
    let mut edge_map: FxMap<(u32, u32), u64> = FxMap::default();
    let mut pgo_edges_matched = 0usize;
    for fid in 0..n {
        if tier[fid] > 2 {
            continue;
        }
        let name = m.names.get(fid).map(|s| s.as_ref()).unwrap_or("");
        if let Some(fp) = prof.func(name) {
            for ce in &fp.call_edges {
                if ce.count == 0 {
                    continue;
                }
                let mut found_callee: Option<u32> = None;
                if let Some(cands) = name_to_fid.get(&ce.callee_hash)
                    && cands.len() <= 2
                {
                    for &callee_fid in cands {
                        let ci = callee_fid as usize;
                        if ci != fid
                            && tier[ci] <= 2
                            && m.names.get(ci).is_some_and(|cn| {
                                crate::pgo_profile::canonical_symbol_name(cn) == ce.callee_name
                            })
                        {
                            found_callee = Some(callee_fid);
                            break;
                        }
                    }
                }
                if found_callee.is_none() {
                    let stripped = crate::pgo_profile::strip_symbol_disambiguators(&ce.callee_name);
                    let sh = crate::pgo_profile::stripped_fn_name_hash(&ce.callee_name);
                    if let Some(cands) = stripped_to_fid.get(&sh)
                        && cands.len() <= 2
                    {
                        for &callee_fid in cands {
                            let ci = callee_fid as usize;
                            if ci != fid
                                && tier[ci] <= 2
                                && m.names.get(ci).is_some_and(|cn| {
                                    crate::pgo_profile::strip_symbol_disambiguators(cn) == stripped
                                })
                            {
                                found_callee = Some(callee_fid);
                                break;
                            }
                        }
                    }
                }
                if let Some(callee_fid) = found_callee {
                    // Scale dynamic call-stack edges `8×` so real measured hot call chains ALWAYS
                    // merge ahead of static direct-call backfill edges!
                    *edge_map.entry((fid as u32, callee_fid)).or_insert(0) += ce.count.saturating_mul(8);
                    pgo_edges_matched += 1;
                }
            }
        }
        // Backfill non-cold static direct call edges (`sw >= 2`) within the same tier as a
        // low-priority tiebreaker (`<= 4`) so uncaptured hot caller-callee chains still co-locate
        // without EVER overriding real dynamically observed PGO call edges!
        for &(v, sw) in &adj[fid] {
            let vi = v as usize;
            if vi == fid || tier[vi] != tier[fid] || sw < 2 {
                continue;
            }
            let fallback_w = if tier[fid] <= 1 { sw.min(4) } else { 1 };
            edge_map.entry((fid as u32, v)).or_insert(fallback_w);
        }
    }

    let mut pgo_edges: Vec<(u32, u32, u64)> = edge_map
        .into_iter()
        .map(|((u, v), w)| (u, v, w))
        .collect();
    pgo_edges.sort_unstable_by(|&(u1, v1, w1), &(u2, v2, w2)| {
        w2.cmp(&w1)
            .then_with(|| {
                pgo_heat[u2 as usize]
                    .saturating_add(pgo_heat[v2 as usize])
                    .cmp(&pgo_heat[u1 as usize].saturating_add(pgo_heat[v1 as usize]))
            })
            .then_with(|| u1.cmp(&u2))
            .then_with(|| v1.cmp(&v2))
    });

    // Build per-function outgoing adjacency list for O(deg) ExtTSP orientation checks.
    let mut out_adj: Vec<Vec<(u32, u64)>> = vec![Vec::new(); n];
    for &(u, v, w) in &pgo_edges {
        out_adj[u as usize].push((v, w));
    }

    // 3. Strictly tier-isolated ExtTSP-scored C³ call-chain clustering over Tiers 0, 1, and 2.
    struct PgoCluster {
        members: Vec<u32>,
        bytes: u64,
        heat: u64,
        peak_heat: u64,
        tier: u8,
        has_entry: bool,
    }
    let mut clusters: Vec<PgoCluster> = (0..n as u32)
        .map(|u| {
            let ui = u as usize;
            if tier[ui] <= 2 {
                PgoCluster {
                    members: vec![u],
                    bytes: est_bytes[ui],
                    heat: pgo_heat[ui],
                    peak_heat: pgo_heat[ui],
                    tier: tier[ui],
                    has_entry: u == entry_u32,
                }
            } else {
                PgoCluster {
                    members: Vec::new(),
                    bytes: 0,
                    heat: 0,
                    peak_heat: 0,
                    tier: tier[ui],
                    has_entry: false,
                }
            }
        })
        .collect();
    let mut cluster_of: Vec<u32> = (0..n as u32).collect();

    let score_order_ext_tsp = |combined: &[u32], is_l1i: bool| -> f64 {
        let mut pos_map: FxMap<u32, u64> = FxMap::default();
        let mut off = 0u64;
        for &fid in combined {
            pos_map.insert(fid, off);
            off = off.saturating_add(est_bytes[fid as usize]);
        }
        let (fwd_max, bwd_max) = if is_l1i { (16_384.0, 8_192.0) } else { (65_536.0, 32_768.0) };
        let mut score = 0.0f64;
        for &u in combined {
            let u_end = pos_map[&u].saturating_add(est_bytes[u as usize]) as i128;
            for &(v, w) in &out_adj[u as usize] {
                if let Some(&v_start) = pos_map.get(&v) {
                    let dist = (v_start as i128) - u_end;
                    if dist >= 0 && (dist as f64) < fwd_max {
                        let r = 1.0 - (dist as f64) / fwd_max;
                        score += (w as f64) * r * r;
                        if is_l1i && (dist as f64) < 4_096.0 {
                            let r_sub = 1.0 - (dist as f64) / 4_096.0;
                            score += 2.0 * (w as f64) * r_sub * r_sub;
                        }
                    } else if dist < 0 && ((-dist) as f64) < bwd_max {
                        let r = 1.0 - ((-dist) as f64) / bwd_max;
                        score += 0.5 * (w as f64) * r * r;
                    }
                }
            }
        }
        score
    };

    for (u, v, _w) in &pgo_edges {
        let cu = cluster_of[*u as usize] as usize;
        let cv = cluster_of[*v as usize] as usize;
        if cu == cv || clusters[cu].tier != clusters[cv].tier {
            continue;
        }
        let is_l1i = clusters[cu].tier == 0;
        let (max_bytes, max_funcs) = match clusters[cu].tier {
            0 => (MAX_L1I_CLUSTER_BYTES, MAX_L1I_CLUSTER_FUNCS),
            1 => (MAX_HOT_CLUSTER_BYTES, MAX_HOT_CLUSTER_FUNCS),
            _ => (MAX_WARM_CLUSTER_BYTES, MAX_WARM_CLUSTER_FUNCS),
        };
        let merged_bytes = clusters[cu].bytes.saturating_add(clusters[cv].bytes);
        let merged_len = clusters[cu].members.len() + clusters[cv].members.len();
        if merged_bytes > max_bytes || merged_len > max_funcs {
            continue;
        }

        // Choose optimal ExtTSP orientation (`cu + cv`, `cv + cu`, plus Band-0 insert-after-caller
        // split-merge `cu[..=pos_u] + cv + cu[pos_u+1..]`!), keeping `entry_func` first.
        let mut best_merged: Vec<u32> = Vec::with_capacity(merged_len);
        if clusters[cu].has_entry {
            best_merged.extend_from_slice(&clusters[cu].members);
            best_merged.extend_from_slice(&clusters[cv].members);
        } else if clusters[cv].has_entry {
            best_merged.extend_from_slice(&clusters[cv].members);
            best_merged.extend_from_slice(&clusters[cu].members);
        } else {
            best_merged.extend_from_slice(&clusters[cu].members);
            best_merged.extend_from_slice(&clusters[cv].members);
            let mut best_score = score_order_ext_tsp(&best_merged, is_l1i);

            let mut cand = Vec::with_capacity(merged_len);
            cand.extend_from_slice(&clusters[cv].members);
            cand.extend_from_slice(&clusters[cu].members);
            let s_vu = score_order_ext_tsp(&cand, is_l1i);
            if s_vu > best_score {
                best_score = s_vu;
                std::mem::swap(&mut best_merged, &mut cand);
            }

            if is_l1i
                && clusters[cu].members.len() > 1
                && let Some(pos_u) = clusters[cu].members.iter().position(|&m| m == *u)
                && pos_u + 1 < clusters[cu].members.len()
            {
                cand.clear();
                cand.extend_from_slice(&clusters[cu].members[..=pos_u]);
                cand.extend_from_slice(&clusters[cv].members);
                cand.extend_from_slice(&clusters[cu].members[pos_u + 1..]);
                let s_ins = score_order_ext_tsp(&cand, true);
                if s_ins > best_score {
                    std::mem::swap(&mut best_merged, &mut cand);
                }
            }
        }

        let (dst_c, src_c) = (cu, cv);
        let moved = std::mem::take(&mut clusters[src_c].members);
        let moved_bytes = clusters[src_c].bytes;
        let moved_heat = clusters[src_c].heat;
        let moved_peak = clusters[src_c].peak_heat;
        let moved_entry = clusters[src_c].has_entry;
        clusters[src_c].bytes = 0;
        clusters[src_c].heat = 0;
        clusters[src_c].peak_heat = 0;
        clusters[src_c].has_entry = false;
        for &mf in &moved {
            cluster_of[mf as usize] = dst_c as u32;
        }
        clusters[dst_c].members = best_merged;
        clusters[dst_c].bytes = clusters[dst_c].bytes.saturating_add(moved_bytes);
        clusters[dst_c].heat = clusters[dst_c].heat.saturating_add(moved_heat);
        clusters[dst_c].peak_heat = clusters[dst_c].peak_heat.max(moved_peak);
        clusters[dst_c].has_entry |= moved_entry;
    }

    // 4. Rank profiled clusters: Tier-0 L1i Super-Hot Core first (pure sample density
    //    `heat / (bytes + 256)` + Band-0 inter-cluster call-affinity chaining!), then Tier-1, then Tier-2.
    let mut profiled_clusters: Vec<usize> = clusters
        .iter()
        .enumerate()
        .filter_map(|(ci, c)| (!c.members.is_empty()).then_some(ci))
        .collect();
    let pgo_density = |c: &PgoCluster| -> (u128, u128) {
        let denom = c.bytes.saturating_add(256).max(1);
        (c.heat as u128, denom as u128)
    };
    profiled_clusters.sort_unstable_by(|&a, &b| {
        let ca = &clusters[a];
        let cb = &clusters[b];
        ca.tier
            .cmp(&cb.tier)
            .then_with(|| {
                let (ha, da) = pgo_density(ca);
                let (hb, db) = pgo_density(cb);
                hb.saturating_mul(da).cmp(&ha.saturating_mul(db))
            })
            .then_with(|| cb.heat.cmp(&ca.heat))
            .then_with(|| cb.peak_heat.cmp(&ca.peak_heat))
            .then_with(|| ca.members[0].cmp(&cb.members[0]))
    });

    // Wave 136: Band-0 inter-cluster L1i affinity chaining (`<= 256` clusters): keeps strongly-coupled
    // cross-cluster Tier-0 caller<->callee pairs (e.g. `mk_args` <-> `intern_ty` that couldn't merge
    // due to the 16 KiB single-page cap) physically adjacent without letting low-density clusters jump ahead!
    let t0_end = profiled_clusters.partition_point(|&ci| clusters[ci].tier == 0);
    if (2..=256).contains(&t0_end) {
        let mut inter_w: FxMap<(usize, usize), u64> = FxMap::default();
        for &(u, v, w) in &pgo_edges {
            if w < 16 {
                continue;
            }
            let cu = cluster_of[u as usize] as usize;
            let cv = cluster_of[v as usize] as usize;
            if cu != cv && clusters[cu].tier == 0 && clusters[cv].tier == 0 {
                *inter_w.entry((cu, cv)).or_insert(0) += w;
                *inter_w.entry((cv, cu)).or_insert(0) += w;
            }
        }
        if !inter_w.is_empty() {
            let mut rem: Vec<usize> = profiled_clusters[..t0_end].to_vec();
            let mut chained: Vec<usize> = Vec::with_capacity(t0_end);
            let mut cur = rem.remove(0);
            chained.push(cur);
            while !rem.is_empty() {
                let (top_h, top_d) = pgo_density(&clusters[rem[0]]);
                let mut best_pos: Option<usize> = None;
                let mut best_ew = 0u64;
                for (ri, &cand_c) in rem.iter().enumerate() {
                    let ew = inter_w.get(&(cur, cand_c)).copied().unwrap_or(0);
                    if ew <= best_ew {
                        continue;
                    }
                    let (ch, cd) = pgo_density(&clusters[cand_c]);
                    if ch.saturating_mul(top_d).saturating_mul(2) >= top_h.saturating_mul(cd) {
                        best_ew = ew;
                        best_pos = Some(ri);
                    }
                }
                let pick = best_pos.unwrap_or(0);
                cur = rem.remove(pick);
                chained.push(cur);
            }
            profiled_clusters[..t0_end].copy_from_slice(&chained);
        }
    }

    // Pack Tier-0 (L1i core) + Tier-1 (L1-iTLB ribbon) up to `2 MiB` (128 Apple Silicon 16 KiB pages)
    // strictly contiguously at the front of `__TEXT,__text` (`FN_HINT_PGO_HOT`), with Tier-0 guaranteed
    // to occupy `[0..~192 KiB]` and ZERO `0`-self Tier-2 functions ever entering the ribbon!
    let ribbon_budget_bytes: u64 = SUPERPAGE_BYTES;
    let mut order = Vec::with_capacity(n);
    let mut l1i_bytes = 0u64;
    let mut l1i_funcs = 0usize;
    let mut ribbon_bytes = 0u64;
    let mut ribbon_funcs = 0usize;
    let mut warm_bytes = 0u64;
    let mut warm_funcs = 0usize;
    let mut overflow_warm: Vec<usize> = Vec::new();
    for ci in profiled_clusters {
        let c = &clusters[ci];
        if c.tier <= 1 && ribbon_bytes.saturating_add(c.bytes) <= ribbon_budget_bytes {
            order.extend_from_slice(&c.members);
            ribbon_bytes = ribbon_bytes.saturating_add(c.bytes);
            ribbon_funcs += c.members.len();
            if c.tier == 0 {
                l1i_bytes = l1i_bytes.saturating_add(c.bytes);
                l1i_funcs += c.members.len();
            }
        } else {
            overflow_warm.push(ci);
        }
    }
    for ci in overflow_warm {
        let c = &clusters[ci];
        order.extend_from_slice(&c.members);
        warm_bytes = warm_bytes.saturating_add(c.bytes);
        warm_funcs += c.members.len();
    }

    // 5. Tier 3: 1-hop static direct callees of Tier-0/1 hot functions (grouped by module).
    let mut tier3: Vec<(u32, (&str, &str, &str, &str))> = (0..n as u32)
        .filter(|&fid| tier[fid as usize] == 3)
        .map(|fid| {
            let name = m.names.get(fid as usize).map(|s| s.as_ref()).unwrap_or("");
            (fid, parse_module_locality_key(name))
        })
        .collect();
    tier3.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    for (fid, _) in tier3 {
        order.push(fid);
    }

    // 6. Tier 4: Unprofiled non-cold functions grouped by defining Rust module for clean locality.
    let mut tier4: Vec<(u32, (&str, &str, &str, &str))> = (0..n as u32)
        .filter(|&fid| tier[fid as usize] == 4)
        .map(|fid| {
            let name = m.names.get(fid as usize).map(|s| s.as_ref()).unwrap_or("");
            (fid, parse_module_locality_key(name))
        })
        .collect();
    tier4.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    for (fid, _) in tier4 {
        order.push(fid);
    }

    // 7. Tier 5: Cold panic/trap/abort slow paths strictly at the tail of `__TEXT.__text`.
    for fid in 0..n as u32 {
        if tier[fid as usize] == 5 {
            order.push(fid);
        }
    }

    if std::env::var_os("CONCORDE_PGO_LAYOUT_STATS").is_some() {
        eprintln!(
            "[pgo-layout] matched={matched}/{} (exact={exact_matches} stripped={stripped_matches}) \
             l1i_core={l1i_funcs} ({} KiB, cut>={super_hot_cut}) hot_ribbon={ribbon_funcs} ({} KiB, cut>={hot_cut}) \
             warm={warm_funcs} ({} KiB) 1hop={one_hop_cnt} edges={pgo_edges_matched} sample_self={sample_self_mode}",
            prof.funcs.len(),
            l1i_bytes / 1024,
            ribbon_bytes / 1024,
            warm_bytes / 1024
        );
    }

    debug_assert_eq!(order.len(), n);
    // Protect Tier-0 (L1i core) + Tier-1 (L1-iTLB ribbon) (`FN_HINT_PGO_HOT`) so `native.rs`
    // pins the real hot working set at the front of `__text` while still running full static C3
    // clustering and hot/cold splitting on all remaining warm/unprofiled functions!
    let pgo_hot_prefix_len = ribbon_funcs;
    Some((order, pgo_hot_prefix_len))
}

/// Zero-allocation parser extracting `(crate, mod1, mod2, mod3)` from Rust v0 (`_RN...C[s<hash>_]<len><crate>...`)
/// or legacy (`_ZN<len><crate>...`) mangled symbol names for Tier-1 phase/module iTLB co-location.
fn parse_module_locality_key(name: &str) -> (&str, &str, &str, &str) {
    let bytes = name.as_bytes();
    let parse_len_ident = |mut p: usize| -> Option<(&str, usize)> {
        if p < bytes.len() && bytes[p] == b's' {
            let mut q = p + 1;
            while q < bytes.len() && bytes[q].is_ascii_alphanumeric() {
                q += 1;
            }
            if q < bytes.len() && bytes[q] == b'_' {
                p = q + 1;
            }
        }
        let d_start = p;
        let mut len: usize = 0;
        while p < bytes.len() && bytes[p].is_ascii_digit() {
            len = len.saturating_mul(10).saturating_add((bytes[p] - b'0') as usize);
            p += 1;
            if len > 256 {
                return None;
            }
        }
        if p == d_start || len == 0 || p + len > bytes.len() {
            return None;
        }
        let first = bytes[p];
        if !(first.is_ascii_alphabetic() || first == b'_') {
            return None;
        }
        let seg = &name[p..p + len];
        Some((seg, p + len))
    };

    // Legacy Rust mangling: `_ZN<len><crate><len><mod1>...` or `__ZN...`
    if let Some(rest_off) = name
        .strip_prefix("__ZN")
        .map(|_| 4usize)
        .or_else(|| name.strip_prefix("_ZN").map(|_| 3usize))
    {
        let mut segs = [""; 4];
        let mut p = rest_off;
        for slot in &mut segs {
            let Some((s, np)) = parse_len_ident(p) else { break };
            *slot = s;
            p = np;
        }
        return (segs[0], segs[1], segs[2], segs[3]);
    }

    // Rust v0 mangling: locate defining crate root `C[s<base62>_]<len><crate>` followed by nested `<len><mod>`s.
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'C' {
            if let Some((cr, mut p)) = parse_len_ident(i + 1) {
                let mut m1 = "";
                let mut m2 = "";
                let mut m3 = "";
                if let Some((s1, p1)) = parse_len_ident(p) {
                    m1 = s1;
                    p = p1;
                    if let Some((s2, p2)) = parse_len_ident(p) {
                        m2 = s2;
                        p = p2;
                        if let Some((s3, _)) = parse_len_ident(p) {
                            m3 = s3;
                        }
                    }
                }
                return (cr, m1, m2, m3);
            }
        }
        i += 1;
    }
    ("", "", "", "")
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AbiReg, Block, CallInfo, ICmpOp, Phi, Ty};

    fn empty_mod(n_funcs: usize, entry: u32) -> ModuleBuf {
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: n_funcs.max(1), blocks: 4 })
            .expect("ModuleBuf::new");
        m.n_funcs = n_funcs;
        m.entry_func = entry;
        m.names = (0..n_funcs).map(|i| format!("_fn_{i}").into_boxed_str()).collect();
        m
    }

    #[test]
    fn order_blocks_sinks_cold_trap_and_flips_hot_fallthrough_and_drops_dead() {
        let mut f = SsaFn::new(0, "_test".into());
        let b0 = f.new_block(); // entry
        let b1_cold_trap = f.new_block(); // cold panic block (originally placed early at bb1!)
        let b2_dead = f.new_block(); // unreachable block
        let b3_hot_ret = f.new_block(); // hot return block (originally placed late at bb3!)
        let p = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, p));

        f.blocks[b0.index()] = Block {
            phis: vec![],
            insts: vec![Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) }],
            // Hot path in `then_bb`, cold trap in `else_bb`: layout should place `b3_hot_ret` at bb1 and invert cmp!
            term: Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: p,
                imm: 100,
                then_bb: b3_hot_ret,
                else_bb: b1_cold_trap,
            },
            loop_depth: 0,
            is_cold: false,
        };
        f.blocks[b1_cold_trap.index()] = Block {
            phis: vec![],
            insts: vec![],
            term: Terminator::Trap,
            loop_depth: 0,
            is_cold: false,
        };
        f.blocks[b2_dead.index()] = Block {
            phis: vec![],
            insts: vec![],
            term: Terminator::Unreachable,
            loop_depth: 0,
            is_cold: false,
        };
        f.blocks[b3_hot_ret.index()] = Block {
            phis: vec![Phi { dst: c1, ty: Ty::I64, args: vec![(b0, p), (b2_dead, p)] }],
            insts: vec![],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c1)]),
            loop_depth: 0,
            is_cold: false,
        };

        order_blocks(&mut f);
        f.verify().expect("SSA verify after order_blocks");
        assert_eq!(f.blocks.len(), 3, "dead block must be dropped");
        assert!(!f.blocks[0].is_cold);
        assert!(!f.blocks[1].is_cold, "hot return block must be moved immediately after entry (bb1)");
        assert!(f.blocks[2].is_cold, "cold trap block must be sunk to the end (bb2)");
        assert!(matches!(f.blocks[2].term, Terminator::Trap));
        // `BrICmpImm` should have inverted `ULt -> UGe` so `else_bb` is hot fallthrough `bb1` and `then_bb` is cold `bb2`!
        match f.blocks[0].term {
            Terminator::BrICmpImm { op, then_bb, else_bb, .. } => {
                assert_eq!(op, ICmpOp::UGe);
                assert_eq!(then_bb, BlockId(2));
                assert_eq!(else_bb, BlockId(1));
            }
            ref other => panic!("expected inverted BrICmpImm, got {other:?}"),
        }
        // Phi in hot block dropped dead predecessor `b2_dead`!
        assert_eq!(f.blocks[1].phis[0].args, vec![(BlockId(0), p)]);
    }

    #[test]
    fn compute_func_order_clusters_hot_callees_at_front_and_sinks_cold_to_tail() {
        let mut m = empty_mod(6, 0);
        m.names[0] = "_main".into();
        m.names[1] = "_ZN4core9panicking18panic_bounds_checkE".into();
        m.names[2] = "_cold_helper".into();
        m.names[3] = "_hot_loop_callee".into();
        m.names[4] = "_warm_callee".into();
        m.names[5] = "_hot_leaf".into();

        // fn 0 (`_main`): calls cold fn 1, warm fn 4 (depth 0), and hot fn 3 (depth 2!)
        let mut f0 = SsaFn::new(0, "_main".into());
        let b_ent = f0.new_block();
        let b_loop = f0.new_block();
        f0.blocks[b_ent.index()].insts = vec![
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(4),
                args: vec![],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f0.blocks[b_ent.index()].term = Terminator::Jump(b_loop);
        f0.blocks[b_loop.index()].loop_depth = 2;
        f0.blocks[b_loop.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(3),
            args: vec![],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        }))];
        f0.blocks[b_loop.index()].term = Terminator::Ret(vec![]);

        // fn 3 (`_hot_loop_callee`): calls fn 5 (`_hot_leaf`) at depth 1
        let mut f3 = SsaFn::new(3, "_hot_loop_callee".into());
        let b3 = f3.new_block();
        f3.blocks[b3.index()].loop_depth = 1;
        f3.blocks[b3.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(5),
            args: vec![],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        }))];
        f3.blocks[b3.index()].term = Terminator::Ret(vec![]);

        let mut f1 = SsaFn::new(1, m.names[1].to_string());
        let b1 = f1.new_block();
        f1.blocks[b1.index()].term = Terminator::Trap;

        let mut f2 = SsaFn::new(2, "_cold_helper".into());
        let b2 = f2.new_block();
        f2.blocks[b2.index()].term = Terminator::Trap;

        let mut f4 = SsaFn::new(4, "_warm_callee".into());
        let b4 = f4.new_block();
        f4.blocks[b4.index()].term = Terminator::Ret(vec![]);

        let mut f5 = SsaFn::new(5, "_hot_leaf".into());
        let b5 = f5.new_block();
        f5.blocks[b5.index()].term = Terminator::Ret(vec![]);

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4), Some(f5)];
        crate::inline::mark_cold_fns(&mut fns, &m);

        let order = compute_func_order(&fns, &m);
        assert_eq!(order.len(), 6);
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1, 2, 3, 4, 5], "func_order must be an exact permutation");
        // Entry (0) -> hottest callee (3) -> its hottest callee (5) must be clustered right at the front!
        assert_eq!(&order[0..3], &[0, 3, 5], "hot chain 0 -> 3 -> 5 must be contiguous at front: {order:?}");
        assert_eq!(order[3], 4, "warm callee 4 comes before cold functions: {order:?}");
        // Both cold functions (1 and 2) must be segregated at the tail!
        assert!(
            order[4..6].contains(&1) && order[4..6].contains(&2),
            "cold functions 1 & 2 must be segregated at tail: {order:?}"
        );
    }

    #[test]
    fn end_to_end_fat_lto_inline_and_bolt_layout_executes_bit_exact_on_arm64_jit() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, NativeFn};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{OP_RET, TY_I8};
        use concorde_codegen::patch::sym_hash;

        use crate::ir::IntBinOp;
        use crate::{OptConfig, emit_a64, gvn, inline, sccp};

        // Build a 4-function whole-program module:
        // fn 0 (_entry_lto): checks `x < 1000` (else cold Trap), calls `fn 1(x, 7)`, adds `fn 2(x)`!
        // fn 1 (_mid_clamp): multi-return diamond: if `a < 0` returns `-a * b` else tail-calls `fn 2(a + b)`!
        // fn 2 (_leaf_mix):  returns `x * 3 + 5`!
        // fn 3 (_ZN4core9panicking18panic_bounds_checkE): cold panic slow path!
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 4, blocks: 8 }).expect("ModuleBuf");
        let names_raw = [
            "_entry_lto",
            "_mid_clamp",
            "_leaf_mix",
            "_ZN4core9panicking18panic_bounds_checkE",
        ];
        for _ in 0..4 {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        m.names = names_raw.iter().map(|&s| s.into()).collect();
        m.entry_func = 0;

        // fn 2: `leaf_mix(x) -> x * 3 + 5`
        let mut f2 = SsaFn::new(2, names_raw[2].into());
        {
            let b0 = f2.new_block();
            let x = f2.new_val(Ty::I64);
            let t = f2.new_val(Ty::I64);
            let r = f2.new_val(Ty::I64);
            f2.params.push((AbiReg::Gpr(0), Ty::I64, x));
            f2.blocks[b0.index()].insts = vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: t, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, imm: 3 },
                Inst::IntBinImm { dst: r, ty: Ty::I64, op: IntBinOp::Add, lhs: t, imm: 5 },
            ];
            f2.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        }

        // fn 1: `mid_clamp(a, b)`: if `a < 0` return `(-a) * b`, else tail-call `fn 2(a + b)`
        let mut f1 = SsaFn::new(1, names_raw[1].into());
        {
            let b_ent = f1.new_block();
            let b_neg = f1.new_block();
            let b_pos = f1.new_block();
            let a = f1.new_val(Ty::I64);
            let b = f1.new_val(Ty::I64);
            let zero = f1.new_val(Ty::I64);
            let neg_a = f1.new_val(Ty::I64);
            let prod = f1.new_val(Ty::I64);
            let sum = f1.new_val(Ty::I64);
            f1.params = vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)];
            f1.blocks[b_ent.index()].insts = vec![
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            ];
            f1.blocks[b_ent.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::SLt,
                lhs: a,
                imm: 0,
                then_bb: b_neg,
                else_bb: b_pos,
            };
            f1.blocks[b_neg.index()].insts = vec![
                Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
                Inst::IntBin { dst: neg_a, ty: Ty::I64, op: IntBinOp::Sub, lhs: zero, rhs: a },
                Inst::IntBin { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: neg_a, rhs: b },
            ];
            f1.blocks[b_neg.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, prod)]);
            f1.blocks[b_pos.index()].insts = vec![
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: a, rhs: b },
            ];
            f1.blocks[b_pos.index()].term = Terminator::TailCall {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, sum)],
            };
        }

        // fn 0: `entry_lto(x)`: if `x >= 1000` -> cold trap (placed early at bb1!); else `mid_clamp(x, 7) + leaf_mix(x)`
        let mut f0 = SsaFn::new(0, names_raw[0].into());
        {
            let b_ent = f0.new_block();
            let b_cold_oob = f0.new_block();
            let b_ok = f0.new_block();
            let x = f0.new_val(Ty::I64);
            let c7 = f0.new_val(Ty::I64);
            let r1 = f0.new_val(Ty::I64);
            let r2 = f0.new_val(Ty::I64);
            let out = f0.new_val(Ty::I64);
            f0.params.push((AbiReg::Gpr(0), Ty::I64, x));
            f0.blocks[b_ent.index()].insts = vec![Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
            f0.blocks[b_ent.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::SGe,
                lhs: x,
                imm: 1000,
                then_bb: b_cold_oob,
                else_bb: b_ok,
            };
            f0.blocks[b_cold_oob.index()].insts = vec![Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            }))];
            f0.blocks[b_cold_oob.index()].term = Terminator::Trap;
            f0.blocks[b_ok.index()].insts = vec![
                Inst::Const { dst: c7, ty: Ty::I64, val: 7 },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, c7)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                    lpad: None,
                    lpad_catch: false,
                })),
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: r1, rhs: r2 },
            ];
            f0.blocks[b_ok.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        }

        // fn 3: cold panic function
        let mut f3 = SsaFn::new(3, names_raw[3].into());
        let b3 = f3.new_block();
        f3.blocks[b3.index()].term = Terminator::Trap;

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3)];
        let cfg = OptConfig::for_mode(3);
        inline::mark_cold_fns(&mut fns, &m);
        assert!(fns[3].as_ref().unwrap().is_cold);
        let inlined = inline::run(&mut fns, &m, &cfg);
        assert!(inlined >= 3, "bottom-up LTO must inline leaf_mix into mid_clamp and both into entry_lto: {inlined}");

        // Run mid-end + intra-function cold-block sinking + BOLT whole-program func ordering!
        for f in fns.iter_mut().flatten() {
            sccp::run(f);
            gvn::run(f, cfg.opt_mode);
            order_blocks(f);
            f.verify().expect("SSA verify after full inline + mid-end + layout");
        }
        let f0_opt = fns[0].as_ref().unwrap();
        // Verify hot blocks precede cold `b_cold_oob` trap block in `f0_opt`!
        let last_blk = f0_opt.blocks.last().unwrap();
        assert!(last_blk.is_cold && matches!(last_blk.term, Terminator::Trap), "cold trap must sit at tail of f0");
        assert!(
            !f0_opt.blocks[0].is_cold && !f0_opt.blocks[1].is_cold,
            "hot path must sit at front of f0 after entry"
        );
        // Verify `fn 1` & `fn 2` were completely eliminated from `f0`'s hot path (only cold call to fn 3 remains!).
        for b in &f0_opt.blocks {
            if !b.is_cold {
                for inst in &b.insts {
                    assert!(
                        !matches!(inst, Inst::Call(ci) if matches!(ci.target, CallTarget::Direct(1 | 2))),
                        "hot calls to fn 1 & fn 2 must be fully inlined"
                    );
                }
            }
        }

        let func_order = compute_func_order(&fns, &m);
        assert_eq!(func_order[0], 0, "entry must be first in BOLT func_order");
        assert_eq!(*func_order.last().unwrap(), 3, "cold panic fn 3 must be sunk to tail of BOLT func_order");
        m.func_order = func_order;

        // Lower all 4 functions to native ARM64 machine code and execute live on Apple Silicon MAP_JIT!
        let mut native_fns: Vec<Option<NativeFn>> = Vec::with_capacity(4);
        for f_opt in &fns {
            let f = f_opt.as_ref().unwrap();
            let nf = emit_a64::compile_fn(f).expect("emit_a64::compile_fn");
            native_fns.push(Some(nf));
        }
        m.native_fns = native_fns;

        let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load");
        let entry: extern "C" fn(i64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_entry_lto")).unwrap() as usize) };
        let oracle = |x: i64| -> i64 {
            let leaf = |v: i64| v.wrapping_mul(3).wrapping_add(5);
            let mid = if x < 0 { (-x).wrapping_mul(7) } else { leaf(x.wrapping_add(7)) };
            mid.wrapping_add(leaf(x))
        };
        for x in [-500i64, -17, -1, 0, 1, 7, 42, 123, 999] {
            assert_eq!(entry(x), oracle(x), "bit-exact mismatch for x={x}");
        }
    }

    #[test]
    fn wave87_layout_4tier_itlb_packs_hot_kernels_ahead_of_diag_and_sinks_cold_calls() {
        // 1. `order_blocks_with_cold` sinks a slow-path block calling `grow_amortized` even though it returns normally!
        let mut f = SsaFn::new(0, "_vec_push".into());
        let b0 = f.new_block();
        let b1_grow = f.new_block();
        let b2_fast = f.new_block();
        let p = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, p));
        f.blocks[b0.index()].insts.push(Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: p,
            imm: 0,
            then_bb: b1_grow,
            else_bb: b2_fast,
        };
        f.blocks[b1_grow.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b1_grow.index()].term = Terminator::Jump(b2_fast);
        f.blocks[b2_fast.index()].term = Terminator::Ret(vec![]);

        order_blocks_with_cold(&mut f, &[false, true], &[]);
        assert!(!f.blocks[1].is_cold, "hot fast-path must fall through at bb1");
        assert!(f.blocks[2].is_cold, "cold grow slow-path must be sunk to bb2");

        // 2. 4-tier whole-program layout: entry (0) -> high-fanin hot kernel (1) -> warm diag `emit_lint` (3) -> panic (4).
        let mut m = empty_mod(6, 0);
        m.names[1] = "_ZN12rustc_middle2ty9intern_tyE".into();
        m.names[2] = "_caller_a".into();
        m.names[3] = "_ZN10rustc_lint14emit_lint_baseE".into();
        m.names[4] = "_ZN4core9panicking18panic_bounds_checkE".into();
        m.names[5] = "_caller_b".into();

        let make_caller = |fid: u32, name: &str, callee: u32, loop_d: u16| {
            let mut s = SsaFn::new(fid, name.into());
            let b = s.new_block();
            s.blocks[b.index()].loop_depth = loop_d;
            s.blocks[b.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(callee),
                args: vec![],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })));
            s.blocks[b.index()].term = Terminator::Ret(vec![]);
            s
        };
        let mut f0 = SsaFn::new(0, "_main".into());
        let b0 = f0.new_block();
        f0.blocks[b0.index()].term = Terminator::Ret(vec![]);

        let mut f1 = SsaFn::new(1, m.names[1].to_string());
        let b1 = f1.new_block();
        f1.blocks[b1.index()].loop_depth = 1;
        f1.blocks[b1.index()].term = Terminator::Ret(vec![]);

        let f2 = make_caller(2, "_caller_a", 1, 2);
        let f3 = make_caller(3, &m.names[3], 1, 2); // diag caller even with loop_depth=2 must land in Tier 2!
        let mut f4 = SsaFn::new(4, m.names[4].to_string());
        let b4 = f4.new_block();
        f4.blocks[b4.index()].term = Terminator::Trap;
        let f5 = make_caller(5, "_caller_b", 1, 2);

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4), Some(f5)];
        crate::inline::mark_cold_fns(&mut fns, &m);
        let order = compute_func_order(&fns, &m);
        let pos = |fid: u32| order.iter().position(|&x| x == fid).unwrap();
        assert_eq!(order[0], 0, "entry first: {order:?}");
        assert!(pos(1) < pos(3), "hot intern_ty (1) must precede Tier-2 emit_lint_base (3): {order:?}");
        assert!(pos(3) < pos(4), "Tier-2 emit_lint_base (3) must precede Tier-3 panic (4): {order:?}");
        assert_eq!(*order.last().unwrap(), 4, "cold panic (4) must sit at tail: {order:?}");
    }

    #[test]
    fn wave122_nested_loop_exit_preserves_enclosing_loop_contiguity_and_strong_bpi_beats_call_pen() {
        use crate::ir::{AbiReg, ICmpOp, Ty};
        // 1) Real `hashbrown` 3-level nested loop (`depth 1` outer -> `depth 2` probe -> `depth 3` BitMask match):
        // Exiting depth 3 (`b_match`) to depth 1 (`b_hit -> b_merge`) while depth 2 (`b_empty -> b_latch`) is pending
        // MUST keep all depth-2 probe blocks contiguous AND let `b_hit` fall straight through into `b_merge`!
        let mut f = SsaFn::new(0, "_nested_probe_layout".into());
        let b0 = f.new_block(); // depth 0
        let b_probe = f.new_block(); // depth 2
        let b_mask = f.new_block(); // depth 3
        let b_match = f.new_block(); // depth 3
        let b_empty = f.new_block(); // depth 2
        let b_latch = f.new_block(); // depth 2
        let b_hit = f.new_block(); // depth 1
        let b_merge = f.new_block(); // depth 1
        f.blocks[b_probe.index()].loop_depth = 2;
        f.blocks[b_mask.index()].loop_depth = 3;
        f.blocks[b_match.index()].loop_depth = 3;
        f.blocks[b_empty.index()].loop_depth = 2;
        f.blocks[b_latch.index()].loop_depth = 2;
        f.blocks[b_hit.index()].loop_depth = 1;
        f.blocks[b_merge.index()].loop_depth = 1;

        let p = f.new_val(Ty::I64);
        let one = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, p));
        f.blocks[b0.index()].insts.push(Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        f.blocks[b0.index()].term = Terminator::Jump(b_probe);
        f.blocks[b_probe.index()].term = Terminator::Jump(b_mask);
        f.blocks[b_mask.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: p,
            imm: 0,
            then_bb: b_empty,
            else_bb: b_match,
        };
        f.blocks[b_match.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: p,
            imm: 1,
            then_bb: b_mask,
            else_bb: b_hit,
        };
        f.blocks[b_empty.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: p,
            imm: 2,
            then_bb: b_merge,
            else_bb: b_latch,
        };
        f.blocks[b_latch.index()].term = Terminator::Jump(b_probe);
        f.blocks[b_hit.index()].insts.push(Inst::Const { dst: one, ty: Ty::I64, val: 1 });
        f.blocks[b_hit.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, p)]);

        order_blocks(&mut f);
        f.verify().expect("valid SSA after nested-loop layout");
        // All depth >= 2 blocks [1..=5] must be contiguous, followed by depth 1 [6: b_hit, 7: b_merge]!
        assert!(
            f.blocks[1..=5].iter().all(|b| b.loop_depth >= 2),
            "depth-2/3 probe+bitmask loop blocks must stay strictly contiguous: {:?}",
            f.blocks.iter().map(|b| b.loop_depth).collect::<Vec<_>>()
        );
        assert!(
            matches!(f.blocks[6].term, Terminator::Jump(BlockId(7))) && matches!(f.blocks[7].term, Terminator::Ret(_)),
            "b_hit (bb6) must fall straight through into b_merge (bb7) with zero unconditional jump: {:?}",
            f.blocks
        );

        // 2) Strong BPI (`ptr != 0`, 85%) beats `call_pen` so hot non-null call continuation falls through ahead of
        // call-free early null `Ret`!
        let mut fc = SsaFn::new(1, "_strong_bpi_call".into());
        let c0 = fc.new_block();
        let c_null = fc.new_block();
        let c_hot_call = fc.new_block();
        let c_done = fc.new_block();
        let ptr = fc.new_val(Ty::Ptr);
        let z = fc.new_val(Ty::I64);
        let r = fc.new_val(Ty::I64);
        fc.params.push((AbiReg::Gpr(0), Ty::Ptr, ptr));
        fc.blocks[c0.index()].insts.push(Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
        fc.blocks[c0.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr,
            op: ICmpOp::Ne,
            lhs: ptr,
            imm: 0,
            then_bb: c_hot_call,
            else_bb: c_null,
        };
        fc.blocks[c_null.index()].insts.push(Inst::Const { dst: z, ty: Ty::I64, val: 0 });
        fc.blocks[c_null.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
        fc.blocks[c_hot_call.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(9),
            args: vec![(AbiReg::Gpr(0), Ty::Ptr, ptr)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
            lpad: None,
            lpad_catch: false,
        })));
        fc.blocks[c_hot_call.index()].term = Terminator::Jump(c_done);
        fc.blocks[c_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);

        order_blocks(&mut fc);
        fc.verify().expect("valid SSA after strong-BPI layout");
        assert!(
            matches!(fc.blocks[1].term, Terminator::Jump(BlockId(2))),
            "85% non-null call continuation must fall through ahead of call-free null Ret: {:?}",
            fc.blocks
        );
    }

    #[test]
    fn wave122_pure_direct_call_c3_rejects_funcaddr_merge_and_discounts_unlikely_loop_call() {
        use crate::ir::{AbiReg, ICmpOp, Ty};
        // fn 0 (_main) takes GlobalAddr(Func(2)) (address-only, NEVER calls fn 2!) and directly calls fn 1.
        // fn 1 has a hot loop calling fn 3 on the 85% non-null path and fn 4 on the 15% null path!
        let m = empty_mod(5, 0);
        let mut f0 = SsaFn::new(0, "_main".into());
        let b0 = f0.new_block();
        let fp = f0.new_val(Ty::Ptr);
        f0.blocks[b0.index()].insts.push(Inst::GlobalAddr { dst: fp, kind: GlobalKind::Func(2) });
        f0.blocks[b0.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        })));
        f0.blocks[b0.index()].term = Terminator::Ret(vec![]);

        let mut f1 = SsaFn::new(1, "_hot_loop".into());
        let l0 = f1.new_block();
        let l_hdr = f1.new_block();
        let l_hot = f1.new_block();
        let l_rare = f1.new_block();
        let l_exit = f1.new_block();
        f1.blocks[l_hdr.index()].loop_depth = 1;
        f1.blocks[l_hot.index()].loop_depth = 1;
        f1.blocks[l_rare.index()].loop_depth = 1;
        let ptr = f1.new_val(Ty::Ptr);
        f1.params.push((AbiReg::Gpr(0), Ty::Ptr, ptr));
        f1.blocks[l0.index()].insts.push(Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
        f1.blocks[l0.index()].term = Terminator::Jump(l_hdr);
        f1.blocks[l_hdr.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr,
            op: ICmpOp::Ne,
            lhs: ptr,
            imm: 0,
            then_bb: l_hot,
            else_bb: l_rare,
        };
        f1.blocks[l_hot.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(3),
            args: vec![],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        })));
        f1.blocks[l_hot.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr,
            op: ICmpOp::Ne,
            lhs: ptr,
            imm: 0,
            then_bb: l_hdr,
            else_bb: l_exit,
        };
        f1.blocks[l_rare.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(4),
            args: vec![],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        })));
        f1.blocks[l_rare.index()].term = Terminator::Jump(l_exit);
        f1.blocks[l_exit.index()].term = Terminator::Ret(vec![]);

        let make_leaf = |fid: u32, name: &str| {
            let mut s = SsaFn::new(fid, name.into());
            let b = s.new_block();
            s.blocks[b.index()].term = Terminator::Ret(vec![]);
            s
        };
        let fns = vec![
            Some(f0),
            Some(f1),
            Some(make_leaf(2, "_vtable_only")),
            Some(make_leaf(3, "_hot_callee")),
            Some(make_leaf(4, "_rare_null_callee")),
        ];
        let order = compute_func_order(&fns, &m);
        let pos = |fid: u32| order.iter().position(|&x| x == fid).unwrap();
        assert_eq!(order[0], 0);
        assert!(pos(3) < pos(4), "hot loop callee (3) must precede BPI-discounted rare null callee (4): {order:?}");
        assert!(
            pos(3) < pos(2) && pos(4) < pos(2),
            "address-only GlobalAddr(Func(2)) must NOT merge ahead of direct callees: {order:?}"
        );
    }

    /// Wave 125 (`#3560 #2`): A `cold_fns` call on a mandatory path (or preceding a hot copy loop) MUST NEVER
    /// backward-poison bounds-check predecessors or forward-poison hot loops / mandatory `Ret` paths into
    /// `__TEXT,__text_cold`, while genuinely diverging `Trap` blocks STILL sink to the cold tail!
    #[test]
    fn wave125_cold_call_never_poisons_hot_loop_or_mandatory_return_path() {
        use crate::ir::{AbiReg, CallInfo, ICmpOp, IntBinOp, Phi, Ty};

        let mut f = SsaFn::new(0, "_w125_mandatory_cold_call_and_copy_loop".into());
        let p_n = f.new_val(Ty::I64);
        let z0 = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, p_n));

        let b0 = f.new_block();
        let b_check = f.new_block();
        let b_trap = f.new_block();
        let b_call_cold = f.new_block();
        let b_copy_loop = f.new_block();
        let b_ret = f.new_block();
        f.blocks[b_copy_loop.index()].loop_depth = 1;

        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b_check);

        f.blocks[b_check.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: p_n,
            imm: 0,
            then_bb: b_trap,
            else_bb: b_call_cold,
        };
        f.blocks[b_trap.index()].term = Terminator::Trap;

        // Mandatory call to a `cold_fns` helper (`fid = 1`) before the hot copy loop + `Ret`!
        f.blocks[b_call_cold.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b_call_cold.index()].term = Terminator::Jump(b_copy_loop);

        let iv = f.new_val(Ty::I64);
        let iv_next = f.new_val(Ty::I64);
        f.blocks[b_copy_loop.index()].phis =
            vec![Phi { dst: iv, ty: Ty::I64, args: vec![(b_call_cold, z0), (b_copy_loop, iv_next)] }];
        f.blocks[b_copy_loop.index()].insts =
            vec![Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
        f.blocks[b_copy_loop.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv_next,
            rhs: p_n,
            then_bb: b_copy_loop,
            else_bb: b_ret,
        };
        f.blocks[b_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, iv_next)]);
        f.verify().expect("valid SSA before");

        let cold_fns = vec![false, true];
        order_blocks_with_cold(&mut f, &cold_fns, &[]);
        f.verify().expect("valid SSA after");

        // ONLY the `Trap` block may be marked `is_cold` — `b_check`, `b_call_cold`, `b_copy_loop`, and `b_ret` MUST stay hot!
        let cold_count = f.blocks.iter().filter(|b| b.is_cold).count();
        assert_eq!(cold_count, 1, "only Trap block should be cold; got {:?}", f.blocks.iter().map(|b| b.is_cold).collect::<Vec<_>>());
        assert!(matches!(f.blocks.last().unwrap().term, Terminator::Trap), "Trap block must sit at the cold tail");
        assert!(f.blocks.iter().any(|b| b.loop_depth == 1 && !b.is_cold), "hot copy loop must stay non-cold!");
    }

    /// Wave 127: Verify `parse_module_locality_key` parses Rust v0 & legacy symbols cleanly and that Tier-1
    /// module-co-local packing groups functions from the same `(crate, m1, m2, m3)` contiguously after the
    /// `512 KiB` Tier-0 hot core!
    #[test]
    fn wave127_tier1_module_colocal_packing_groups_large_binary_modules_after_hot_core() {
        assert_eq!(
            parse_module_locality_key(
                "__RNvMNtCsd9HsURzubP9_14rustc_borrowck12region_inferNtB2_22RegionInferenceContext3new"
            ),
            ("rustc_borrowck", "region_infer", "", "")
        );
        assert_eq!(
            parse_module_locality_key(
                "__RNvMNtNtCs4HG70jjl8PP_12rustc_middle2ty7contextNtB2_6TyCtxt7mk_args"
            ),
            ("rustc_middle", "ty", "context", "")
        );
        assert_eq!(
            parse_module_locality_key("_ZN12rustc_middle2ty7context6TyCtxt7mk_argsE"),
            ("rustc_middle", "ty", "context", "TyCtxt")
        );

        use concorde_codegen::ir::Caps;
        use concorde_gpu::MetalContext;

        // Build a synthetic > 512 KiB binary (`70` functions × ~10 KiB each = ~700 KiB):
        // fn 0 is entry, fns 1..=69 alternate between `crate_a::mod_x` and `crate_b::mod_y` (all exported/indirect so
        // they stay in Tier 1 after the 512 KiB Tier-0 prefix). Verify Tier-1 functions of `crate_a::mod_x` pack
        // contiguously rather than alternating!
        let n_funcs = 72usize;
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: n_funcs, blocks: 8 }).unwrap();
        m.n_funcs = n_funcs;
        m.entry_func = 0;
        let mut names = Vec::with_capacity(n_funcs);
        let mut fns: Vec<Option<SsaFn>> = Vec::with_capacity(n_funcs);
        names.push("_entry".into());
        m.exports.push(("_entry".into(), 0));
        let mut f0 = SsaFn::new(0, "_entry".into());
        let b0 = f0.new_block();
        f0.blocks[b0.index()].term = Terminator::Ret(vec![]);
        fns.push(Some(f0));

        // 2,600 NOP-like Consts = ~10.4 KiB per fn so 50 fns > 512 KiB!
        for fid in 1..n_funcs {
            let nm = if fid % 2 == 0 {
                format!("__RNvNtCsAAAA_7crate_a5mod_x2fn{fid}")
            } else {
                format!("__RNvNtCsBBBB_7crate_b5mod_y2fn{fid}")
            };
            names.push(nm.clone().into_boxed_str());
            m.exports.push((nm.clone(), fid as u32));
            let mut f = SsaFn::new(fid as u32, nm);
            let b = f.new_block();
            let mut insts = Vec::with_capacity(2600);
            for _ in 0..2600 {
                let d = f.new_val(Ty::I64);
                insts.push(Inst::Const { dst: d, ty: Ty::I64, val: 1 });
            }
            f.blocks[b.index()].insts = insts;
            f.blocks[b.index()].term = Terminator::Ret(vec![]);
            fns.push(Some(f));
        }
        m.names = names;

        let order = compute_func_order(&fns, &m);
        assert_eq!(order.len(), n_funcs);
        assert_eq!(order[0], 0);
        // After the ~512 KiB Tier-0 prefix (~50 fns), the remaining ~20 Tier-1 fns must NOT alternate every step:
        // count crate transitions in the final 16 functions -> must be <= 2 (all crate_a together, all crate_b together)!
        let tail = &order[n_funcs - 16..];
        let transitions = tail.windows(2).filter(|w| (w[0] % 2) != (w[1] % 2)).count();
        assert!(
            transitions <= 2,
            "Tier-1 tail must pack modules contiguously (got {transitions} transitions in tail={tail:?})"
        );
    }

    #[test]
    fn wave130_hot_fallthrough_critical_edge_split_and_atomic_fast_path_zero_trampoline() {
        use crate::ir::{AbiReg, AtomicOrd, ICmpOp, IntBinOp, Phi, Ty};

        // 1. Hot fallthrough critical edge (`intern_ty` sharded-lock shape):
        //    entry: if mode == 2 -> mt_lock else -> st_lock
        //    st_lock: if flag == 1 -> trap else -> join(is_mt=0)   <-- critical edge!
        //    mt_lock: cas; -> join(is_mt=1)
        //    join(is_mt = phi[(st_lock, 0), (mt_lock, 1)]): if is_mt == 0 -> st_unlock else -> mt_unlock(cas)
        //    st_unlock: store 0 -> ret; mt_unlock: cas -> ret
        let mut f = SsaFn::new(0, "intern_lock_shape".into());
        let p_mode = f.new_val(Ty::I64);
        let p_flag = f.new_val(Ty::I64);
        let p_lock = f.new_val(Ty::Ptr);
        f.params.extend([
            (AbiReg::Gpr(0), Ty::I64, p_mode),
            (AbiReg::Gpr(1), Ty::I64, p_flag),
            (AbiReg::Gpr(2), Ty::Ptr, p_lock),
        ]);
        let (b_ent, b_st, b_mt, b_trap, b_join, b_st_u, b_mt_u, b_ret) = (
            f.new_block(),
            f.new_block(),
            f.new_block(),
            f.new_block(),
            f.new_block(),
            f.new_block(),
            f.new_block(),
            f.new_block(),
        );
        let c0 = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I64);
        f.blocks[b_ent.index()].insts.extend([
            Inst::Param { dst: p_mode, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_flag, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: p_lock, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
        ]);
        f.blocks[b_ent.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: p_mode,
            imm: 2,
            then_bb: b_mt,
            else_bb: b_st,
        };
        f.blocks[b_st.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: p_flag,
            imm: 1,
            then_bb: b_trap,
            else_bb: b_join,
        };
        f.blocks[b_trap.index()].term = Terminator::Trap;
        let (cas_old1, cas_ok1) = (f.new_val(Ty::I64), f.new_val(Ty::I8));
        f.blocks[b_mt.index()].insts.push(Inst::AtomicCas {
            dst_old: cas_old1,
            dst_ok: cas_ok1,
            ty: Ty::I64,
            ord: AtomicOrd::AcqRel,
            ptr: p_lock,
            expected: c0,
            desired: c1,
        });
        f.blocks[b_mt.index()].term = Terminator::Jump(b_join);

        let is_mt = f.new_val(Ty::I64);
        f.blocks[b_join.index()].phis.push(Phi {
            dst: is_mt,
            ty: Ty::I64,
            args: vec![(b_st, c0), (b_mt, c1)],
        });
        let rv = f.new_val(Ty::I64);
        f.blocks[b_join.index()].insts.push(Inst::IntBinImm {
            dst: rv,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: is_mt,
            imm: 42,
        });
        f.blocks[b_join.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: is_mt,
            imm: 0,
            then_bb: b_st_u,
            else_bb: b_mt_u,
        };
        f.blocks[b_st_u.index()].insts.push(Inst::Store { ty: Ty::I64, ptr: p_lock, off: 0, val: c0 });
        f.blocks[b_st_u.index()].term = Terminator::Jump(b_ret);
        let (cas_old2, cas_ok2) = (f.new_val(Ty::I64), f.new_val(Ty::I8));
        f.blocks[b_mt_u.index()].insts.push(Inst::AtomicCas {
            dst_old: cas_old2,
            dst_ok: cas_ok2,
            ty: Ty::I64,
            ord: AtomicOrd::AcqRel,
            ptr: p_lock,
            expected: c1,
            desired: c0,
        });
        f.blocks[b_mt_u.index()].term = Terminator::Jump(b_ret);
        f.blocks[b_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rv)]);
        f.verify().unwrap();

        // Check Rule 5b: `b_join` predicts non-atomic `b_st_u` (850) over `AtomicCas` `b_mt_u` (150)!
        let bpi = crate::prefetch::estimate_branch_probs(&f);
        assert!(bpi.edge_prob_permille(b_join, b_st_u) >= 850);
        assert!(bpi.edge_prob_permille(b_join, b_mt_u) <= 150);

        order_blocks(&mut f);
        f.verify().unwrap();

        // 1. `st_lock -> edge_bb -> join` must be split in place so `st_lock`'s fallthrough `else_bb` is `edge_bb`
        //    which immediately jumps to `edge_bb + 1` (join) -> ZERO tail trampoline in ARM64 machine code!
        let has_inline_edge = f.blocks.iter().enumerate().any(|(i, b)| {
            b.insts.is_empty()
                && b.phis.is_empty()
                && matches!(b.term, Terminator::Jump(t) if t.index() == i + 1 && !f.blocks[i + 1].phis.is_empty())
        });
        assert!(has_inline_edge, "hot fallthrough critical edge must be split in place:\n{f:?}");

        // 2. Non-atomic `st_unlock` (`Store`) must immediately precede `ret` as the fallthrough of `join`!
        let join_i = f.blocks.iter().position(|b| !b.phis.is_empty()).unwrap();
        assert!(
            f.blocks[join_i + 1].insts.iter().any(|i| matches!(i, Inst::Store { .. })),
            "non-atomic fast unlock must be immediate fallthrough after join:\n{f:?}"
        );

        // 3. Compile through real ARM64 `emit_a64::compile_fn` and confirm ZERO `b tramp -> k insns -> b pc+4`!
        let nf = crate::emit_a64::compile_fn(&f).expect("emit_a64 must compile cleanly");
        for (i, &w) in nf.words.iter().enumerate() {
            if (w >> 26) == 0b000101 {
                let mut imm = (w & 0x03ff_ffff) as i32;
                if (imm & 0x0200_0000) != 0 {
                    imm -= 0x0400_0000;
                }
                let tgt = i as isize + imm as isize;
                if tgt > i as isize && (tgt as usize) + 1 < nf.words.len() {
                    let ti = tgt as usize;
                    for k in 1..=3 {
                        if ti + k < nf.words.len() && (nf.words[ti + k] >> 26) == 0b000101 {
                            let mut back = (nf.words[ti + k] & 0x03ff_ffff) as i32;
                            if (back & 0x0200_0000) != 0 {
                                back -= 0x0400_0000;
                            }
                            assert_ne!(
                                (ti + k) as isize + back as isize,
                                (i + 1) as isize,
                                "must NOT emit tail Phi trampoline jumping back to pc+4 (at word {i} -> {ti})"
                            );
                            break;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn wave130_pre_target_loop_backedge_and_taken_edge_split_zero_tail_trampoline() {
        use crate::ir::{AbiReg, ICmpOp, IntBinOp, Phi, Ty};

        // Tight loop whose conditional backedge carries a Phi update back to header `b_hdr`.
        // Step 4b places `edge_bb` immediately BEFORE `b_hdr` so the backedge runs
        // `b.cc edge_bb -> mov -> /* fallthrough into b_hdr */` (1 branch/iter, 0 tail `b b_hdr`!).
        let mut f = SsaFn::new(1, "loop_backedge_phi".into());
        let n = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, n));
        let b0 = f.new_block();
        let b_hdr = f.new_block();
        let b_exit = f.new_block();
        f.blocks[b_hdr.index()].loop_depth = 1;

        let c0 = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.push(Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        f.blocks[b0.index()].insts.push(Inst::Const { dst: c0, ty: Ty::I64, val: 0 });
        f.blocks[b0.index()].insts.push(Inst::Const { dst: c1, ty: Ty::I64, val: 1 });
        f.blocks[b0.index()].term = Terminator::Jump(b_hdr);

        let iv = f.new_val(Ty::I64);
        let acc = f.new_val(Ty::I64);
        let next_iv = f.new_val(Ty::I64);
        let next_acc = f.new_val(Ty::I64);
        f.blocks[b_hdr.index()].phis.push(Phi {
            dst: iv,
            ty: Ty::I64,
            args: vec![(b0, c0), (b_hdr, next_iv)],
        });
        f.blocks[b_hdr.index()].phis.push(Phi {
            dst: acc,
            ty: Ty::I64,
            args: vec![(b0, c1), (b_hdr, next_acc)],
        });
        f.blocks[b_hdr.index()].insts.push(Inst::IntBin {
            dst: next_acc,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: acc,
            rhs: iv,
        });
        f.blocks[b_hdr.index()].insts.push(Inst::IntBinImm {
            dst: next_iv,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: iv,
            imm: 1,
        });
        f.blocks[b_hdr.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: next_iv,
            rhs: n,
            then_bb: b_hdr,
            else_bb: b_exit,
        };
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, next_acc)]);
        f.verify().unwrap();

        order_blocks(&mut f);
        f.verify().unwrap();

        let hdr_i = f.blocks.iter().position(|b| !b.phis.is_empty()).unwrap();
        assert!(hdr_i >= 1, "loop header must follow its pre-target backedge split block:\n{f:?}");
        assert!(
            f.blocks[hdr_i - 1].insts.is_empty()
                && f.blocks[hdr_i - 1].phis.is_empty()
                && matches!(f.blocks[hdr_i - 1].term, Terminator::Jump(t) if t.index() == hdr_i),
            "backedge split block must sit immediately before header and fall through:\n{f:?}"
        );
        let nf = crate::emit_a64::compile_fn(&f).expect("emit_a64 must compile cleanly");
        // Only 1 unconditional `b` is allowed in the entire function (entry skipping over `edge_bb` into `b_hdr`),
        // NEVER a second unconditional `b` backedge trampoline at the tail!
        let uncond_b = nf.words.iter().filter(|&&w| (w >> 26) == 0b000101).count();
        assert!(
            uncond_b <= 1,
            "loop backedge must not emit a tail unconditional `b` trampoline (found {uncond_b} `b` insns)"
        );
    }

    #[test]
    fn wave131_pgo_branch_probs_override_wu_larus_and_flip_arm64_fallthrough() {
        use crate::ir::{AbiReg, CallInfo, CallTarget, ICmpOp, Ty};
        use crate::pgo_profile::ProfileData;

        // Function where static Wu-Larus predicts `else_bb` (`x != 0`, call-free = 82%) over
        // `then_bb` (`x == 0`, contains a Call = 18%), whereas PGO proves `then_bb` runs 96%!
        let build_fn = || {
            let mut f = SsaFn::new(0, "pgo_skewed_branch".into());
            let x = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::I64, x));
            let b0 = f.new_block();
            let b_then = f.new_block();
            let b_else = f.new_block();
            let c1 = f.new_val(Ty::I64);
            let r_call = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            ]);
            f.blocks[b0.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: x,
                imm: 0,
                then_bb: b_then,
                else_bb: b_else,
            };
            f.blocks[b_then.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(9),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r_call)],
                lpad: None,
                lpad_catch: false,
            })));
            f.blocks[b_then.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_call)]);
            f.blocks[b_else.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c1)]);
            f.verify().unwrap();
            f
        };

        // 1. Static baseline: `b_else` (call-free) wins fallthrough (`bb1`).
        let mut f_static = build_fn();
        let bpi_static = crate::prefetch::estimate_branch_probs_with_profile(&f_static, None);
        assert!(bpi_static.edge_prob_permille(BlockId(0), BlockId(1)) <= 250);
        order_blocks_with_profile(&mut f_static, None);
        assert!(
            f_static.blocks[1].insts.is_empty(),
            "static layout must place call-free else arm at bb1:\n{f_static:?}"
        );

        // 2. PGO profile: `b_then` (bb1) executes 960/1000 -> overrides Wu-Larus + call_pen!
        let mut prof = ProfileData::new();
        prof.record_sample("_pgo_skewed_branch", 10_000);
        prof.record_branch_edge("_pgo_skewed_branch", 0, 1, 960);
        prof.record_branch_edge("_pgo_skewed_branch", 0, 2, 40);
        prof.finalize();

        let mut f_pgo = build_fn();
        let bpi_pgo = crate::prefetch::estimate_branch_probs_with_profile(&f_pgo, Some(&prof));
        assert_eq!(bpi_pgo.edge_prob_permille(BlockId(0), BlockId(1)), 960);
        assert_eq!(bpi_pgo.edge_prob_permille(BlockId(0), BlockId(2)), 40);

        order_blocks_with_profile(&mut f_pgo, Some(&prof));
        f_pgo.verify().unwrap();
        assert!(
            f_pgo.blocks[1].insts.iter().any(|i| matches!(i, Inst::Call(_))),
            "PGO layout must flip 96%-hot call arm to immediate fallthrough bb1:\n{f_pgo:?}"
        );
        match f_pgo.blocks[0].term {
            Terminator::BrICmpImm { op, then_bb, else_bb, .. } => {
                assert_eq!(op, ICmpOp::Ne, "branch must invert so 96% arm falls through");
                assert_eq!(else_bb, BlockId(1));
                assert_eq!(then_bb, BlockId(2));
            }
            ref other => panic!("expected inverted BrICmpImm, got {other:?}"),
        }
        let _nf = crate::emit_a64::compile_fn(&f_pgo).expect("emit_a64 must compile PGO-ordered fn");
    }

    #[test]
    fn wave131_pgo_hot_ribbon_superpage_packing_and_exttsp_chain_affinity() {
        use crate::ir::Ty;
        use crate::pgo_profile::ProfileData;

        // 120-function module: functions `1..100` look statically busy (dummy calls/loops),
        // while the REAL runtime hot working set is a 5-function call chain buried at `105..119`
        // including an indirect `dyn Trait` edge `117 -> 119`!
        let n = 120usize;
        let mut m = empty_mod(n, 0);
        m.names = (0..n).map(|i| format!("sym_fn_{i}").into_boxed_str()).collect();
        let mut fns: Vec<Option<SsaFn>> = (0..n)
            .map(|i| {
                let mut f = SsaFn::new(i as u32, format!("sym_fn_{i}"));
                let b0 = f.new_block();
                // Give every function ~4 KiB estimated code size so distant calls cross 64 KiB!
                for k in 0..1024u64 {
                    let v = f.new_val(Ty::I64);
                    f.blocks[b0.index()].insts.push(Inst::Const { dst: v, ty: Ty::I64, val: k });
                }
                f.blocks[b0.index()].term = Terminator::Ret(Vec::new());
                Some(f)
            })
            .collect();
        // Add decoy static call chains among cold functions `1..40` so static C³ puts them first.
        for i in 1..40u32 {
            if let Some(f) = fns[i as usize].as_mut() {
                f.blocks[0].insts.push(Inst::Call(Box::new(crate::ir::CallInfo {
                    target: CallTarget::Direct(i + 1),
                    args: Vec::new(),
                    rets: Vec::new(),
                    lpad: None,
                    lpad_catch: false,
                })));
            }
        }

        // Build real PGO profile for the hot chain `105 -> 112 -> 108 -> 117 ->(indirect) 119`.
        let hot_chain = [105u32, 112, 108, 117, 119];
        let mut prof = ProfileData::new();
        for &fid in &hot_chain {
            prof.record_sample(&format!("_sym_fn_{fid}"), 50_000);
            prof.record_miss_sample(&format!("_sym_fn_{fid}"), 2_000);
        }
        prof.record_call_edge("sym_fn_105", "sym_fn_112", 48_000, false);
        prof.record_call_edge("sym_fn_112", "sym_fn_108", 46_000, false);
        prof.record_call_edge("sym_fn_108", "sym_fn_117", 44_000, false);
        prof.record_call_edge("sym_fn_117", "sym_fn_119", 42_000, true);
        // Add one lukewarm function `50` (Tier 1) that must land behind the hot ribbon.
        prof.record_sample("sym_fn_50", 200);
        prof.finalize();

        let static_order = compute_func_order_with_profile(&fns, &m, None);
        let pgo_order = compute_func_order_with_profile(&fns, &m, Some(&prof));
        assert_eq!(pgo_order.len(), n);

        // 1. ALL 5 hot-ribbon functions must pack contiguously at the very front `0..5`!
        let ribbon_prefix = &pgo_order[..hot_chain.len()];
        for &fid in &hot_chain {
            assert!(
                ribbon_prefix.contains(&fid),
                "hot function {fid} must pack into front Hot Ribbon (got prefix={ribbon_prefix:?})"
            );
        }
        // 2. Exact caller -> callee ExtTSP chain order preserved!
        assert_eq!(ribbon_prefix, &hot_chain, "ExtTSP must orient hot chain caller->callee");
        // 3. Warm profiled `50` immediately follows the hot ribbon ahead of unprofiled fns.
        assert_eq!(pgo_order[hot_chain.len()], 50);

        // 4. Quantitative ExtTSP proximity score beats static order by a huge margin!
        let est_bytes = vec![4096u64; n];
        let hot_edges = [
            (105u32, 112u32, 48_000u64),
            (112, 108, 46_000),
            (108, 117, 44_000),
            (117, 119, 42_000),
        ];
        let s_static = ext_tsp_call_score(&static_order, &est_bytes, &hot_edges);
        let s_pgo = ext_tsp_call_score(&pgo_order, &est_bytes, &hot_edges);
        assert!(
            s_pgo > s_static * 2.0 && s_pgo > 170_000.0,
            "PGO Hot-Ribbon ExtTSP score ({s_pgo:.1}) must crush static ({s_static:.1})"
        );

        // 5. Hostile zero-overlap profile must fall back cleanly to identical static order!
        let mut unrelated = ProfileData::new();
        unrelated.record_sample("totally_unrelated_symbol", 99_999);
        unrelated.finalize();
        let fallback_order = compute_func_order_with_profile(&fns, &m, Some(&unrelated));
        assert_eq!(fallback_order, static_order, "zero-overlap profile must fall back cleanly");
    }

    #[test]
    fn wave132_callstack_sample_pgo_flips_eval_step_fast_add_to_zero_branch_fallthrough() {
        use crate::ir::{AbiReg, CallInfo, ICmpOp, Ty};
        use crate::pgo_profile::ProfileData;

        let fn_names: Vec<Box<str>> = vec![
            "_RNvC3pgo9eval_step".into(),
            "_RNvXC3pgoNtB2_7FastAddNtB2_2Op5apply".into(),
            "_RNvXC3pgoNtB2_7RareMulNtB2_2Op5apply".into(),
            "_RNvXC3pgoNtB2_7RareXorNtB2_2Op5apply".into(),
            "_RNvC3pgo14cold_slow_path".into(),
        ];
        let build_eval_step = || {
            let mut f = SsaFn::new(0, fn_names[0].to_string());
            let x = f.new_val(Ty::I64);
            let tag = f.new_val(Ty::I64);
            let fptr = f.new_val(Ty::I64);
            f.params.extend([
                (AbiReg::Gpr(0), Ty::I64, x),
                (AbiReg::Gpr(1), Ty::I64, tag),
                (AbiReg::Gpr(2), Ty::I64, fptr),
            ]);
            let (b0, b_disp, b_fast_add, b_chk_mul, b_rare_mul, b_cold_slow, b_rare_xor) = (
                f.new_block(),
                f.new_block(),
                f.new_block(),
                f.new_block(),
                f.new_block(),
                f.new_block(),
                f.new_block(),
            );
            let r_fast = f.new_val(Ty::I64);
            let r_mul = f.new_val(Ty::I64);
            let r_xor = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.extend([
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: tag, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: fptr, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            ]);
            f.blocks[b0.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: tag,
                imm: 250,
                then_bb: b_disp,
                else_bb: b_cold_slow,
            };
            f.blocks[b_disp.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: fptr,
                imm: 1,
                then_bb: b_fast_add,
                else_bb: b_chk_mul,
            };
            f.blocks[b_fast_add.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r_fast)],
                lpad: None,
                lpad_catch: false,
            })));
            f.blocks[b_fast_add.index()].term =
                Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_fast)]);
            f.blocks[b_chk_mul.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: fptr,
                imm: 2,
                then_bb: b_rare_mul,
                else_bb: b_rare_xor,
            };
            f.blocks[b_rare_mul.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r_mul)],
                lpad: None,
                lpad_catch: false,
            })));
            f.blocks[b_rare_mul.index()].term =
                Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_mul)]);
            f.blocks[b_cold_slow.index()].term = Terminator::TailCall {
                target: CallTarget::Direct(4),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
            };
            f.blocks[b_rare_xor.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::I64, x)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r_xor)],
                lpad: None,
                lpad_catch: false,
            })));
            f.blocks[b_rare_xor.index()].term =
                Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_xor)]);
            f.verify().unwrap();
            f
        };

        // Plain macOS `sample` call-stack profile: zero block_counts, zero edge_probs!
        let mut prof = ProfileData::new();
        prof.record_sample("__RNvC3pgo9eval_step", 721);
        prof.record_sample("__RNvXC3pgoNtB2_7FastAddNtB2_2Op5apply", 133);
        prof.record_sample("__RNvC3pgo14cold_slow_path", 19);
        prof.record_call_edge("__RNvC3pgo9eval_step", "__RNvC3pgo14cold_slow_path", 19, false);
        prof.finalize();

        let mut f_pgo = build_eval_step();
        order_blocks_with_profile_and_names(&mut f_pgo, Some(&prof), &fn_names, &[]);
        f_pgo.verify().unwrap();

        // bb0 (`tag < 250`) -> falls through into bb1 (`cmp fn_ptr, 1`) -> falls through into bb2 (`FastAdd::apply`)!
        assert!(
            f_pgo.blocks[2].insts.iter().any(|i| matches!(
                i,
                Inst::Call(ci) if matches!(ci.target, CallTarget::Direct(1))
            )),
            "call-stack PGO must place 98%-hot FastAdd::apply at bb2 fallthrough:\n{f_pgo:?}"
        );
        match f_pgo.blocks[1].term {
            Terminator::BrICmpImm { op, else_bb, .. } => {
                assert_eq!(op, ICmpOp::Ne, "FastAdd check must invert Eq -> Ne for 0-branch fallthrough");
                assert_eq!(else_bb, BlockId(2));
            }
            ref other => panic!("expected inverted BrICmpImm at bb1, got {other:?}"),
        }
        let _nf = crate::emit_a64::compile_fn(&f_pgo).expect("emit_a64 compiles call-stack PGO fn");
    }

    #[test]
    fn wave133_pgo_self_sample_hot_ribbon_demotes_zero_self_wrappers_and_splits_cold_arm() {
        use crate::pgo_profile::{FuncProfile, ProfileData};

        // 1. Hot-ribbon order: `0 self | 5000 incl` startup wrappers must NOT beat real on-CPU fns!
        let mut m = empty_mod(5, 0);
        m.names = vec![
            "_startup_main".into(),
            "_startup_catch_unwind".into(),
            "_rustc_hot_a".into(),
            "_rustc_hot_b".into(),
            "_unexecuted_cold".into(),
        ];
        let mut prof = ProfileData::new();
        for wname in ["startup_main", "startup_catch_unwind"] {
            let mut fp = FuncProfile::new(wname);
            fp.entry_count = 5000;
            fp.total_samples = 0;
            prof.add_func(fp);
        }
        for (hname, s) in [("rustc_hot_a", 80), ("rustc_hot_b", 60)] {
            let mut fp = FuncProfile::new(hname);
            fp.entry_count = s;
            fp.total_samples = s;
            prof.add_func(fp);
        }
        prof.record_call_edge("rustc_hot_a", "rustc_hot_b", 55, false);
        prof.finalize();

        let fns: Vec<Option<SsaFn>> = vec![None; 5];
        apply_func_order_with_ranges_and_profile(&fns, &mut m, None, Some(&prof));
        let order = &m.func_order;
        let pos = |fid: u32| order.iter().position(|&x| x == fid).unwrap();
        assert!(
            pos(2) < pos(0) && pos(3) < pos(0) && pos(2) < pos(1) && pos(3) < pos(1),
            "real on-CPU hot fns (2, 3) must sit ahead of 0-self wrappers (0, 1): order={order:?}"
        );
        assert!(
            pos(0) < pos(4) && pos(1) < pos(4),
            "warm wrappers (0, 1) must sit ahead of unexecuted fn (4): order={order:?}"
        );
        assert_ne!(m.fn_hint(2) & concorde_codegen::ir::FN_HINT_PGO_HOT, 0);
        assert_ne!(m.fn_hint(3) & concorde_codegen::ir::FN_HINT_PGO_HOT, 0);
        assert_eq!(m.fn_hint(4) & concorde_codegen::ir::FN_HINT_PGO_HOT, 0);

        // 2. Intra-function PGO cold-arm splitting: 0-sample rare arm gets `is_cold = true`!
        let fn_names: Vec<Box<str>> = vec![
            "__RNvC3pgo7hot_qry".into(),
            "__RNvC3pgo8fast_hit".into(),
            "__RNvC3pgo9slow_miss".into(),
        ];
        let mut f = SsaFn::new(0, "__RNvC3pgo7hot_qry".into());
        let b0 = f.new_block();
        let b_fast = f.new_block();
        let b_slow = f.new_block();
        let cond = f.new_val(Ty::I64);
        let r_fast = f.new_val(Ty::I64);
        let r_slow = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.push(Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: cond,
            imm: 0,
            then_bb: b_fast,
            else_bb: b_slow,
        };
        f.blocks[b_fast.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![(AbiReg::Gpr(0), Ty::I64, cond)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r_fast)],
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b_fast.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_fast)]);
        f.blocks[b_slow.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(2),
            args: vec![(AbiReg::Gpr(0), Ty::I64, cond)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r_slow)],
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b_slow.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_slow)]);
        f.verify().unwrap();

        let mut prof2 = ProfileData::new();
        prof2.record_sample("__RNvC3pgo7hot_qry", 500);
        prof2.record_sample("__RNvC3pgo8fast_hit", 495);
        prof2.record_call_edge("__RNvC3pgo7hot_qry", "__RNvC3pgo8fast_hit", 495, false);
        prof2.finalize();

        order_blocks_with_profile_and_names(&mut f, Some(&prof2), &fn_names, &[]);
        f.verify().unwrap();
        let slow_blk = f
            .blocks
            .iter()
            .find(|b| {
                b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if matches!(ci.target, CallTarget::Direct(2))))
            })
            .expect("slow_miss block");
        assert!(slow_blk.is_cold, "0-sample rare arm inside hot PGO fn must be marked is_cold for __text_cold split!");
    }

    #[test]
    fn wave134_pgo_splits_unexecuted_tracing_logging_chain_into_cold_text() {
        use crate::pgo_profile::{FLAG_SAMPLE_BASED, FuncProfile, ProfileData};

        // Models `rustc_mir_transform::simplify::UsedLocals::is_used`:
        // `bb0`: checks `flag`; if non-zero -> `bb_trace` (calls `tracing::__is_enabled`), which branches to
        // `bb_fmt` (calls `tracing_core::event::Event::dispatch`) -> merges to `bb_body` (`Ret`).
        // Under PGO (`is_used = 156 self`, `tracing::__is_enabled = 0`), `bb_trace` AND `bb_fmt` must split
        // into `is_cold = true` (`__TEXT,__text_cold`), while `bb_body` stays HOT right after `bb0`!
        let fn_names: Vec<Box<str>> = vec![
            "__RNvMNtCs85eQlRUV8mo_19rustc_mir_transform8simplifyNtB2_10UsedLocals7is_used".into(),
            "__RNvNtCsjU6wloZ1Y5f_7tracing15___macro_support12___is_enabled".into(),
            "__RNvMNtC12tracing_core5eventNtB2_5Event8dispatch".into(),
        ];
        let mut f = SsaFn::new(0, fn_names[0].to_string());
        let b0 = f.new_block();
        let b_trace = f.new_block();
        let b_fmt = f.new_block();
        let b_body = f.new_block();
        let flag = f.new_val(Ty::I64);
        let en = f.new_val(Ty::I64);
        let ret_v = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.push(Inst::Param { dst: flag, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: flag,
            imm: 0,
            then_bb: b_trace,
            else_bb: b_body,
        };
        f.blocks[b_trace.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: Vec::new(),
            rets: vec![(AbiReg::Gpr(0), Ty::I64, en)],
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b_trace.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: en,
            imm: 0,
            then_bb: b_fmt,
            else_bb: b_body,
        };
        f.blocks[b_fmt.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(2),
            args: Vec::new(),
            rets: Vec::new(),
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b_fmt.index()].term = Terminator::Jump(b_body);
        f.blocks[b_body.index()].insts.push(Inst::Const { dst: ret_v, ty: Ty::I64, val: 1 });
        f.blocks[b_body.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret_v)]);
        f.verify().unwrap();

        let mut prof = ProfileData::new();
        prof.flags = FLAG_SAMPLE_BASED;
        let mut hot_fp = FuncProfile::new(&fn_names[0]);
        hot_fp.total_samples = 156;
        hot_fp.entry_count = 156;
        prof.add_func(hot_fp);
        prof.finalize();

        order_blocks_with_profile_and_names(&mut f, Some(&prof), &fn_names, &[]);
        f.verify().unwrap();
        assert!(!f.blocks[0].is_cold);
        assert!(!f.blocks[1].is_cold, "hot body must fall through right at bb1");
        assert!(matches!(f.blocks[1].term, Terminator::Ret(_)));
        let trace_blk = f
            .blocks
            .iter()
            .find(|b| {
                b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if matches!(ci.target, CallTarget::Direct(1))))
            })
            .expect("trace block");
        let fmt_blk = f
            .blocks
            .iter()
            .find(|b| {
                b.insts.iter().any(|i| matches!(i, Inst::Call(ci) if matches!(ci.target, CallTarget::Direct(2))))
            })
            .expect("fmt block");
        assert!(trace_blk.is_cold, "0-sample tracing::__is_enabled block must split to __text_cold");
        assert!(fmt_blk.is_cold, "downstream tracing_core::Event::dispatch block must forward-propagate is_cold");
    }

    #[test]
    fn wave135_pgo_two_band_l1i_ribbon_blocks_zero_self_tier_leak_and_packs_super_hot_first() {
        use crate::pgo_profile::{CallEdgeProfile, FLAG_SAMPLE_BASED, FuncProfile, ProfileData};

        // Regression for Wave 135 L1i coverage bug:
        // 40 hot functions (`self = 2..50`) + 10 zero-self callers (`self = 0, incl = 10`) that each
        // call a `self = 2` hot function (`ce.count = 1..3`). Previously, cross-tier merging promoted
        // all 10 zero-self callers into Tier 0 (flooding the first 192 KiB L1i cache with `self == 0`
        // functions!). With strict tier isolation + Two-Band L1i (`super_hot_cut`), ZERO `self == 0`
        // functions may enter the protected hot ribbon (`..pgo_prefix`), and the super-hot Tier-0 core
        // must pack strictly ahead of both Tier-1 (`self = 2..3`) and Tier-2 (`self = 0`)!
        let n_hot = 40usize;
        let n_zero = 10usize;
        let n = n_hot + n_zero;
        let mut m = empty_mod(n, 0);
        m.names = (0..n).map(|i| format!("_fn_{i}").into_boxed_str()).collect();
        let fns: Vec<Option<SsaFn>> = (0..n)
            .map(|i| {
                let mut f = SsaFn::new(i as u32, format!("_fn_{i}"));
                let b0 = f.new_block();
                for k in 0..32u64 {
                    let v = f.new_val(Ty::I64);
                    f.blocks[b0.index()].insts.push(Inst::Const { dst: v, ty: Ty::I64, val: k });
                }
                f.blocks[b0.index()].term = Terminator::Ret(Vec::new());
                Some(f)
            })
            .collect();

        let mut prof = ProfileData::new();
        prof.flags = FLAG_SAMPLE_BASED;
        for i in 0..n_hot {
            let mut fp = FuncProfile::new(&format!("fn_{i}"));
            // 10 super-hot (`self = 30..39`) + 30 warm-hot (`self = 4`) -> `hot_cut = 4`, `super_hot_cut >= 30`
            let s = if i < 10 { 30 + (i as u64) } else { 4 };
            fp.total_samples = s;
            fp.entry_count = s;
            prof.add_func(fp);
        }
        for z in 0..n_zero {
            let fid = n_hot + z;
            let mut fp = FuncProfile::new(&format!("fn_{fid}"));
            fp.total_samples = 0;
            fp.entry_count = 15;
            // Calls a `self = 2` function with `ce.count = 3` (previously triggered cross-tier merge!).
            let target_name = format!("fn_{}", 10 + z);
            fp.call_edges.push(CallEdgeProfile {
                callsite_bb: u32::MAX,
                callee_hash: crate::pgo_profile::fn_name_hash(&target_name),
                callee_name: target_name,
                count: 3,
                is_indirect: false,
            });
            prof.add_func(fp);
        }
        prof.finalize();

        let (order, pgo_prefix) = compute_func_order_with_ranges_and_profile_counted(&fns, &m, None, Some(&prof));
        assert_eq!(order.len(), n);
        assert_eq!(pgo_prefix, n_hot, "protected ribbon must contain ONLY the 40 self>=2 hot fns");
        let pos: Vec<usize> = {
            let mut p = vec![0usize; n];
            for (idx, &fid) in order.iter().enumerate() {
                p[fid as usize] = idx;
            }
            p
        };
        // All 10 super-hot fns (`0..10`) must sit strictly inside the first 10 slots (Tier 0 L1i core)!
        for i in 0..10 {
            assert!(pos[i] < 10, "super-hot fn_{i} must pack into Tier-0 L1i core (got pos {})", pos[i]);
        }
        // All 10 zero-self callers (`n_hot..n`) must sit strictly AFTER `pgo_prefix` (Tier 2 warm)!
        for z in 0..n_zero {
            let fid = n_hot + z;
            assert!(
                pos[fid] >= pgo_prefix,
                "zero-self fn_{fid} must NEVER leak into protected Tier-0/1 hot ribbon (pos={}, prefix={pgo_prefix})",
                pos[fid]
            );
        }
    }

    #[test]
    fn wave136_pgo_band0_exttsp_insert_after_caller_and_intercluster_l1i_affinity() {
        use crate::pgo_profile::{CallEdgeProfile, FLAG_SAMPLE_BASED, FuncProfile, ProfileData};

        // 1. Insert-after-caller inside Band 0 (`<= 16 KiB`):
        //    `fn_0` (`4 KiB`) calls `fn_1` (`4 KiB`, edge weight 500) and `fn_2` (`4 KiB`, edge weight 400).
        //    First merge gives `[fn_0, fn_1]`; merging `fn_2` evaluates `[fn_0, fn_2, fn_1]` vs `[fn_0, fn_1, fn_2]`
        //    and keeps all three tightly packed in Band 0.
        // 2. Inter-cluster L1i affinity across two `10 KiB` Band-0 clusters that cannot merge (`20 KiB > 16 KiB`):
        //    Cluster A (`fn_10`, `10 KiB`, heat 120 -> highest density) calls Cluster C (`fn_12`, `10 KiB`, heat 95)
        //    heavily (`ce.count = 80`), while unrelated Cluster B (`fn_11`, `10 KiB`, heat 100) has slightly higher
        //    standalone density than C (`100` vs `95`, so C is `>= 50%` of B's density!).
        //    Band-0 inter-cluster chaining must place Cluster C immediately adjacent to Cluster A!
        let n = 40usize;
        let mut m = empty_mod(n, 0);
        m.names = (0..n).map(|i| format!("_l1i_fn_{i}").into_boxed_str()).collect();
        let make_sized = |fid: usize, n_insts: usize| -> SsaFn {
            let mut f = SsaFn::new(fid as u32, format!("_l1i_fn_{fid}"));
            let b0 = f.new_block();
            for k in 0..n_insts as u64 {
                let v = f.new_val(Ty::I64);
                f.blocks[b0.index()].insts.push(Inst::Const { dst: v, ty: Ty::I64, val: k });
            }
            f.blocks[b0.index()].term = Terminator::Ret(Vec::new());
            f
        };
        let fns: Vec<Option<SsaFn>> = (0..n)
            .map(|i| {
                let sz_insts = if matches!(i, 10..=12) { 2560 } else { 256 };
                Some(make_sized(i, sz_insts))
            })
            .collect();

        let mut prof = ProfileData::new();
        prof.flags = FLAG_SAMPLE_BASED;
        // 30 warm-hot fns (`self = 4`) so `super_hot_cut` separates the 3 big Band-0 fns cleanly.
        for i in 0..n {
            let mut fp = FuncProfile::new(&format!("l1i_fn_{i}"));
            let s = match i {
                10 => 120,
                11 => 100,
                12 => 95,
                0..=2 => 40,
                _ => 4,
            };
            fp.total_samples = s;
            fp.entry_count = s;
            if i == 10 {
                let tgt = "l1i_fn_12".to_string();
                fp.call_edges.push(CallEdgeProfile {
                    callsite_bb: u32::MAX,
                    callee_hash: crate::pgo_profile::fn_name_hash(&tgt),
                    callee_name: tgt,
                    count: 80,
                    is_indirect: false,
                });
            }
            prof.add_func(fp);
        }
        prof.finalize();

        let (order, _prefix) = compute_func_order_with_ranges_and_profile_counted(&fns, &m, None, Some(&prof));
        let mut pos = vec![0usize; n];
        for (idx, &fid) in order.iter().enumerate() {
            pos[fid as usize] = idx;
        }
        let dist_10_12 = pos[10].abs_diff(pos[12]);
        assert_eq!(
            dist_10_12, 1,
            "strongly coupled Band-0 clusters fn_10 and fn_12 must chain adjacently (pos10={}, pos11={}, pos12={})",
            pos[10], pos[11], pos[12]
        );
    }

    #[test]
    fn wave136_pgo_switch_arm_and_pending_frequency_layout_with_tiny_arm_cold_guard() {
        use crate::pgo_profile::{CallEdgeProfile, FLAG_SAMPLE_BASED, FuncProfile, ProfileData};

        // 1. 4-arm Switch where arm 2 (`tag == 2`, calls hot helper `fn1`) has 400 samples,
        //    arm 3 (`tag == 3`, calls warm helper `fn2`) has 100 samples, and arms 0/1 have 0 samples.
        //    Layout must place the hottest arm (`fn1`) immediately at `bb1` and the 2nd hottest (`fn2`)
        //    immediately after it (`bb2`), ahead of cold arms 0/1!
        let fn_names: Vec<Box<str>> = vec!["_sw_dispatch".into(), "_arm_hot".into(), "_arm_warm".into()];
        let mut f = SsaFn::new(0, fn_names[0].to_string());
        let b0 = f.new_block();
        let b_a0 = f.new_block();
        let b_a1 = f.new_block();
        let b_a2 = f.new_block();
        let b_a3 = f.new_block();
        let tag = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I64);
        let r_hot = f.new_val(Ty::I64);
        let r_warm = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.push(Inst::Param { dst: tag, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        f.blocks[b0.index()].term = Terminator::Switch {
            ty: Ty::I64,
            val: tag,
            cases: vec![(0, b_a0), (1, b_a1), (2, b_a2), (3, b_a3)],
            default: b_a0,
        };
        f.blocks[b_a0.index()].insts.push(Inst::Const { dst: c0, ty: Ty::I64, val: 10 });
        f.blocks[b_a0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c0)]);
        f.blocks[b_a1.index()].insts.push(Inst::Const { dst: c1, ty: Ty::I64, val: 20 });
        f.blocks[b_a1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c1)]);
        f.blocks[b_a2.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: Vec::new(),
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r_hot)],
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b_a2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_hot)]);
        f.blocks[b_a3.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(2),
            args: Vec::new(),
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r_warm)],
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b_a3.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r_warm)]);
        f.verify().unwrap();

        let mut prof = ProfileData::new();
        prof.flags = FLAG_SAMPLE_BASED;
        let mut fp = FuncProfile::new("sw_dispatch");
        fp.total_samples = 500;
        fp.entry_count = 500;
        fp.call_edges.push(CallEdgeProfile {
            callsite_bb: u32::MAX,
            callee_hash: crate::pgo_profile::fn_name_hash("arm_hot"),
            callee_name: "arm_hot".into(),
            count: 400,
            is_indirect: false,
        });
        fp.call_edges.push(CallEdgeProfile {
            callsite_bb: u32::MAX,
            callee_hash: crate::pgo_profile::fn_name_hash("arm_warm"),
            callee_name: "arm_warm".into(),
            count: 100,
            is_indirect: false,
        });
        prof.add_func(fp);
        prof.finalize();

        order_blocks_with_profile_and_names(&mut f, Some(&prof), &fn_names, &[]);
        f.verify().unwrap();
        let calls_id = |bi: usize, target_id: u32| {
            f.blocks[bi].insts.iter().any(|i| {
                matches!(i, Inst::Call(ci) if matches!(ci.target, CallTarget::Direct(id) if id == target_id))
            })
        };
        assert!(calls_id(1, 1), "hottest Switch arm (400 samples) must place at bb1:\n{f:?}");
        assert!(calls_id(2, 2), "2nd hottest Switch arm (100 samples) must place at bb2:\n{f:?}");

        // 2. Tiny 1-inst leaf cold arm (`<= 3%` PGO) must NOT be split 22 MiB away into `__text_cold`!
        let mut f_tiny = SsaFn::new(0, fn_names[0].to_string());
        let e0 = f_tiny.new_block();
        let e_hot = f_tiny.new_block();
        let e_rare = f_tiny.new_block();
        let x = f_tiny.new_val(Ty::I64);
        let rh = f_tiny.new_val(Ty::I64);
        let rr = f_tiny.new_val(Ty::I64);
        f_tiny.blocks[e0.index()].insts.push(Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        f_tiny.blocks[e0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: x,
            imm: 0,
            then_bb: e_hot,
            else_bb: e_rare,
        };
        f_tiny.blocks[e_hot.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: Vec::new(),
            rets: vec![(AbiReg::Gpr(0), Ty::I64, rh)],
            lpad: None,
            lpad_catch: false,
        })));
        f_tiny.blocks[e_hot.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rh)]);
        f_tiny.blocks[e_rare.index()].insts.push(Inst::Const { dst: rr, ty: Ty::I64, val: 0 });
        f_tiny.blocks[e_rare.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, rr)]);
        f_tiny.verify().unwrap();

        let mut prof_t = ProfileData::new();
        prof_t.record_sample("sw_dispatch", 500);
        prof_t.record_branch_edge("sw_dispatch", 0, 1, 990);
        prof_t.record_branch_edge("sw_dispatch", 0, 2, 10);
        prof_t.finalize();
        order_blocks_with_profile_and_names(&mut f_tiny, Some(&prof_t), &fn_names, &[]);
        f_tiny.verify().unwrap();
        assert!(
            !f_tiny.blocks.iter().any(|b| b.is_cold),
            "trivial 1-inst leaf Ret arm must stay in-page instead of splitting into __text_cold"
        );
    }
}
