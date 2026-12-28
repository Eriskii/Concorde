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

/// Like [`order_blocks`], additionally sinking non-entry blocks that call known-cold slow-path functions
/// (`grow_amortized`, `lock_contended`, `unlock_slow`, `reserve_rehash`, `panic_*`, `abort`, `__Unwind_Resume`)
/// out of hot loops and straight-line fast paths.
pub(crate) fn order_blocks_with_cold(f: &mut SsaFn, cold_fns: &[bool], imports: &[String]) {
    crate::check::pass(f, "layout", |f| order_blocks_with_cold_pass(f, cold_fns, imports))
}

fn order_blocks_with_cold_pass(f: &mut SsaFn, cold_fns: &[bool], imports: &[String]) {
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
    let bpi = (n > 2).then(|| crate::prefetch::estimate_branch_probs(f));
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
            let mut scored: Vec<(u8, u8, u8, u8, u8, Reverse<u16>, Reverse<u16>, usize, BlockId)> =
                Vec::with_capacity(cands.len());
            for (idx, &s) in cands.iter().enumerate() {
                let sb = &f.blocks[s.index()];
                let sd = sb.loop_depth;
                let edge_prob = bpi.as_ref().map_or(500, |b| b.edge_prob_permille(cur, s));
                let strong_bpi: u8 = if edge_prob >= 850 {
                    0
                } else if edge_prob <= 150 {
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
                    other != s && f.blocks[other.index()].loop_depth == sd && term_has_succ(f, other.index(), s)
                }) {
                    1
                } else {
                    0
                };
                let loop_lookahead: u8 = if leads_to_loop[s.index()] && !unlikely_inner_loop { 0 } else { 1 };
                let has_call = matches!(sb.term, Terminator::TailCall { .. })
                    || sb.insts.iter().any(|i| matches!(i, Inst::Call(_)));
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
            // Pick the most recent unvisited pending block at the maximum loop depth, deferring any merge target
            // whose same-depth predecessor is also still pending so `[pred, merge]` chains with zero unconditional `b`!
            let mut best_pos: Option<usize> = None;
            let mut best_depth: u16 = 0;
            let mut best_is_merge = true;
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
                if best_pos.is_none() || d > best_depth || (d == best_depth && (!is_merge || best_is_merge)) {
                    best_depth = d;
                    best_is_merge = is_merge;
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

pub(crate) fn compute_func_order_with_ranges(
    fns: &[Option<SsaFn>],
    m: &ModuleBuf,
    fn_ranges_hint: Option<&[(u32, u32)]>,
) -> Vec<u32> {
    // Greedy hottest-edge C³ clusters up to 32 KiB (2 Apple Silicon 16 KiB iTLB pages, maximizing 192 KiB L1i
    // pure-hot density!) with 3-hop PageRank call-graph heat propagation so hot caller↔callee chains (`intern_ty <->
    // Sharded::lock`, `mk_args`, `mk_type_list`, `writeback`, `RawTable::find`) pack tightly at the front of `__TEXT.__text`!
    const MAX_CLUSTER_BYTES: u64 = 32 * 1024;
    const MAX_CLUSTER_FUNCS: usize = 64;
    const PAGE_DENSE_BYTES: u64 = 16 * 1024;

    let n = m.n_funcs;
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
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
            let bpi_opt = (max_loop_d > 0 && f.blocks.len() > 2).then(|| crate::prefetch::estimate_branch_probs(f));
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
    order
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
    fn order_blocks_keeps_hot_loop_contiguous_and_sinks_trap_and_lpad() {
        let mut f = SsaFn::new(0, "_loop_with_lpad".into());
        let b_ent = f.new_block(); // 0
        let b_lpad = f.new_block(); // 1 (cold landing pad placed early!)
        let b_oob = f.new_block(); // 2 (cold OOB trap placed early!)
        let b_hdr = f.new_block(); // 3 (loop header, depth 1)
        let b_body = f.new_block(); // 4 (loop body, depth 1)
        let b_exit = f.new_block(); // 5 (exit)
        let p = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, p));

        f.blocks[b_ent.index()].insts = vec![Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) }];
        f.blocks[b_ent.index()].term = Terminator::Jump(b_hdr);

        f.blocks[b_lpad.index()].term = Terminator::Trap;
        f.blocks[b_oob.index()].term = Terminator::Trap;

        f.blocks[b_hdr.index()].loop_depth = 1;
        f.blocks[b_hdr.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: p,
            imm: 10,
            then_bb: b_body,
            else_bb: b_exit,
        };
        f.blocks[b_body.index()].loop_depth = 1;
        f.blocks[b_body.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Ext(0),
            args: vec![],
            rets: vec![],
            lpad: Some(b_lpad),
            lpad_catch: false,
        }))];
        f.blocks[b_body.index()].term =
            Terminator::BrICmpImm { ty: Ty::I64, op: ICmpOp::Ne, lhs: p, imm: 0, then_bb: b_oob, else_bb: b_hdr };
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, p)]);

        order_blocks(&mut f);
        f.verify().expect("SSA verify after loop + lpad layout");
        assert_eq!(f.blocks.len(), 6);
        // First 4 blocks are ALL hot (entry, loop header, loop body, exit); last 2 are BOTH cold traps/lpads!
        assert!(f.blocks[0..4].iter().all(|b| !b.is_cold), "first 4 blocks must all be hot");
        assert!(f.blocks[4..6].iter().all(|b| b.is_cold), "both trap & lpad must be sunk to tail [4..6]");
        // Loop header (bb1) and loop body (bb2) must sit contiguously!
        assert_eq!(f.blocks[1].loop_depth, 1);
        assert_eq!(f.blocks[2].loop_depth, 1);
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
    fn wave74_c3_density_clusters_indirect_hot_kernels_before_bloated_warm() {
        let mut m = empty_mod(5, 0);
        m.names[0] = "_main".into();
        m.names[1] = "_huge_warm".into();
        m.names[2] = "_query_caller".into();
        m.names[3] = "_query_leaf".into();
        m.names[4] = "_ZN4core9panicking9panic_fmtE".into();

        // fn 0: entry (standalone)
        let mut f0 = SsaFn::new(0, "_main".into());
        let b0 = f0.new_block();
        f0.blocks[b0.index()].term = Terminator::Ret(vec![]);

        // fn 1: huge function (200 insts) with small weight (1 warm edge from itself? no, called via export)
        let mut f1 = SsaFn::new(1, "_huge_warm".into());
        let b1 = f1.new_block();
        for _ in 0..200 {
            let v = f1.new_val(Ty::I64);
            f1.blocks[b1.index()].insts.push(Inst::Const { dst: v, ty: Ty::I64, val: 1 });
        }
        f1.blocks[b1.index()].term = Terminator::Ret(vec![]);
        m.exports.push(("_huge_warm".into(), 1));

        // fn 2 & fn 3: tiny indirect hot query pair (`f2` calls `f3` at loop depth 2 -> huge heat/byte density!)
        let mut f2 = SsaFn::new(2, "_query_caller".into());
        let b2 = f2.new_block();
        f2.blocks[b2.index()].loop_depth = 2;
        f2.blocks[b2.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(3),
            args: vec![],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        }))];
        f2.blocks[b2.index()].term = Terminator::Ret(vec![]);

        let mut f3 = SsaFn::new(3, "_query_leaf".into());
        let b3 = f3.new_block();
        f3.blocks[b3.index()].term = Terminator::Ret(vec![]);

        let mut f4 = SsaFn::new(4, m.names[4].to_string());
        let b4 = f4.new_block();
        f4.blocks[b4.index()].term = Terminator::Trap;

        let mut fns = vec![Some(f0), Some(f1), Some(f2), Some(f3), Some(f4)];
        crate::inline::mark_cold_fns(&mut fns, &m);
        let order = compute_func_order(&fns, &m);

        assert_eq!(order[0], 0, "entry must stay first: {order:?}");
        assert_eq!(&order[1..3], &[2, 3], "C3 must cluster dense hot query pair [2, 3] ahead of huge warm fn 1: {order:?}");
        assert_eq!(order[3], 1, "huge low-density warm fn 1 follows dense hot cluster: {order:?}");
        assert_eq!(order[4], 4, "cold panic fn 4 must stay at tail: {order:?}");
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
    fn wave88_hot_core_packs_high_fanin_kernels_contiguously_without_1caller_padding() {
        // 2 shared hot kernels (`k1 = 1`, `k2 = 2`) called from 4 separate warm 1-caller functions (`3, 4, 5, 6`),
        // where each warm caller has a big loop (`depth = 2`): `k1` and `k2` MUST pack contiguously in Tier 0
        // immediately after `entry = 0`, ahead of ALL 4 warm 1-caller functions (never padded/scattered by callers!).
        let m = empty_mod(7, 0);
        let mut f0 = SsaFn::new(0, "_main".into());
        let b0 = f0.new_block();
        f0.blocks[b0.index()].term = Terminator::Ret(vec![]);

        let make_leaf = |fid: u32, name: &str| {
            let mut s = SsaFn::new(fid, name.into());
            let b = s.new_block();
            s.blocks[b.index()].term = Terminator::Ret(vec![]);
            s
        };
        let make_warm_caller = |fid: u32, targets: &[u32]| {
            let mut s = SsaFn::new(fid, format!("_warm_{fid}"));
            let b = s.new_block();
            s.blocks[b.index()].loop_depth = 2;
            for &t in targets {
                s.blocks[b.index()].insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(t),
                    args: vec![],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })));
            }
            s.blocks[b.index()].term = Terminator::Ret(vec![]);
            s
        };
        let mut fns = vec![
            Some(f0),
            Some(make_leaf(1, "_hot_intern_ty")),
            Some(make_leaf(2, "_hot_mk_args")),
            Some(make_warm_caller(3, &[1, 2])),
            Some(make_warm_caller(4, &[1, 2])),
            Some(make_warm_caller(5, &[1, 2])),
            Some(make_warm_caller(6, &[1, 2])),
        ];
        crate::inline::mark_cold_fns(&mut fns, &m);
        let order = compute_func_order(&fns, &m);
        assert_eq!(order[0], 0, "entry first: {order:?}");
        let mut core_slice = order[1..3].to_vec();
        core_slice.sort_unstable();
        assert_eq!(
            core_slice,
            vec![1, 2],
            "both high-fan-in hot kernels [1, 2] must pack contiguously right after entry ahead of warm callers: {order:?}"
        );

        // Wave 89 2-hop PageRank + caller↔callee C³: `intern_ty` (1, called by 4 callers) calls `Sharded::lock` (2,
        // ONLY 1 caller!) -> 2-hop heat pulls `Sharded::lock` directly adjacent to `intern_ty` at the front!
        let m2 = empty_mod(8, 0);
        let mut f_intern = SsaFn::new(1, "_intern_ty".into());
        let bi = f_intern.new_block();
        f_intern.blocks[bi.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(2),
            args: vec![],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        })));
        f_intern.blocks[bi.index()].term = Terminator::Ret(vec![]);
        let mut fns2 = vec![
            Some(make_leaf(0, "_main")),
            Some(f_intern),
            Some(make_leaf(2, "_sharded_lock")),
            Some(make_warm_caller(3, &[1])),
            Some(make_warm_caller(4, &[1])),
            Some(make_warm_caller(5, &[1])),
            Some(make_warm_caller(6, &[1])),
            Some(make_leaf(7, "_unrelated_warm")),
        ];
        crate::inline::mark_cold_fns(&mut fns2, &m2);
        let order2 = compute_func_order(&fns2, &m2);
        assert_eq!(order2[0], 0, "entry first: {order2:?}");
        assert_eq!(
            &order2[1..3],
            &[1, 2],
            "2-hop PageRank + unwalled C³ must place intern_ty (1) and 1-caller Sharded::lock (2) back-to-back at front: {order2:?}"
        );
    }

    #[test]
    fn wave90_layout_pulls_medium_query_dispatcher_ahead_of_tiny_cold_stubs() {
        use concorde_codegen::ir::{FuncId, Reloc, RelocTarget};

        // Module layout:
        // - fn 0: `_main` (entry)
        // - fn 1, 2: shared high-fan-in core kernels (`_intern_ty`, `_raw_table_find`) called by 4 callers in loops
        // - fn 3: medium (~1.5 KiB) query-table dispatcher (`_make_owner_info`), 0 direct callers, referenced via
        //         `m.relocs` (`RelocTarget::Func(3)`), calling core kernels 1 & 2!
        // - fn 4, 5: tiny 24B 1-caller cold glue leaves (`_tiny_stub_a`, `_tiny_stub_b`) called at depth 0
        // - fn 6..=9: loop callers of 1 & 2 (+ fn 6 calls fn 4, fn 7 calls fn 5 at depth 0)
        let mut m = empty_mod(10, 0);
        m.relocs.push(Reloc { at: 0, target: RelocTarget::Func(FuncId(3)), addend: 0 });

        let make_leaf = |fid: u32, name: &str| {
            let mut s = SsaFn::new(fid, name.into());
            let b = s.new_block();
            s.blocks[b.index()].term = Terminator::Ret(vec![]);
            s
        };
        let make_loop_caller = |fid: u32, loop_targets: &[u32], cold_target: Option<u32>| {
            let mut s = SsaFn::new(fid, format!("_lc_{fid}"));
            let b0 = s.new_block();
            let b1 = s.new_block();
            if let Some(ct) = cold_target {
                s.blocks[b0.index()].insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(ct),
                    args: vec![],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })));
            }
            s.blocks[b0.index()].term = Terminator::Jump(b1);
            s.blocks[b1.index()].loop_depth = 2;
            for &t in loop_targets {
                s.blocks[b1.index()].insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(t),
                    args: vec![],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })));
            }
            s.blocks[b1.index()].term = Terminator::Ret(vec![]);
            s
        };

        // Medium-large (~4 KiB, 1000 insts) query dispatcher calling core kernels 1 and 2 at depth 0!
        let mut f3 = SsaFn::new(3, "_make_owner_info".into());
        let b3 = f3.new_block();
        for _ in 0..998 {
            let v = f3.new_val(Ty::I64);
            f3.blocks[b3.index()].insts.push(Inst::Const { dst: v, ty: Ty::I64, val: 1 });
        }
        for target in [1u32, 2u32] {
            f3.blocks[b3.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(target),
                args: vec![],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })));
        }
        f3.blocks[b3.index()].term = Terminator::Ret(vec![]);

        // Even with 2 separate callers on `_tiny_stub_a` (`in_callers = 2`, `est_bytes = 16`), sublinear
        // `isqrt(bytes + 64)` density must still place the 4 KiB hot query dispatcher (3) ahead of tiny stubs!
        let mut fns = vec![
            Some(make_leaf(0, "_main")),
            Some(make_leaf(1, "_intern_ty")),
            Some(make_leaf(2, "_raw_table_find")),
            Some(f3),
            Some(make_leaf(4, "_tiny_stub_a")),
            Some(make_leaf(5, "_tiny_stub_b")),
            Some(make_loop_caller(6, &[1, 2], Some(4))),
            Some(make_loop_caller(7, &[1, 2], Some(4))),
            Some(make_loop_caller(8, &[1, 2], Some(5))),
            Some(make_loop_caller(9, &[1, 2], Some(5))),
        ];
        crate::inline::mark_cold_fns(&mut fns, &m);
        let order = compute_func_order(&fns, &m);
        let pos = |fid: u32| order.iter().position(|&x| x == fid).unwrap();
        assert_eq!(order[0], 0, "entry first: {order:?}");
        assert!(pos(1) <= 2 && pos(2) <= 2, "core kernels [1, 2] must stay at the very front: {order:?}");
        assert!(
            pos(3) < pos(4) && pos(3) < pos(5),
            "medium query-table dispatcher (3) calling hot core kernels must precede tiny 1-caller stubs (4, 5): {order:?}"
        );
    }

    #[test]
    fn wave92_scale_invariant_cluster_keeps_sharded_lock_ahead_of_large_warm_cluster() {
        // Wave 92 regression guard: a 24-function warm chain (each medium heat) MUST NOT inflate by `sqrt(24)`
        // and jump ahead of a compact 1-fn ultra-hot kernel (`Sharded::lock`)!
        // - fn 0: `_main`
        // - fn 1: `_sharded_lock` (compact leaf, called inside 6 loop callers -> very high per-fn heat)
        // - fn 2..=25: 24-fn warm chain `2 -> 3 -> ... -> 25`, each called once at depth 0 (so `cluster.heat`
        //   sums 24 medium heats, which old `heat / isqrt(bytes)` inflated by ~4.9x!).
        // - fn 26..=31: 6 loop callers calling fn 1 at depth 2.
        let n = 32usize;
        let m = empty_mod(n, 0);
        let make_leaf = |fid: u32, name: &str| {
            let mut s = SsaFn::new(fid, name.into());
            let b = s.new_block();
            s.blocks[b.index()].term = Terminator::Ret(vec![]);
            s
        };
        let mut fns: Vec<Option<SsaFn>> = vec![None; n];
        fns[0] = Some(make_leaf(0, "_main"));
        fns[1] = Some(make_leaf(1, "_sharded_lock"));
        for fid in 2..26u32 {
            let mut s = SsaFn::new(fid, format!("_warm_chain_{fid}"));
            let b = s.new_block();
            for _ in 0..40 {
                let v = s.new_val(Ty::I64);
                s.blocks[b.index()].insts.push(Inst::Const { dst: v, ty: Ty::I64, val: 7 });
            }
            if fid + 1 < 26 {
                s.blocks[b.index()].insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(fid + 1),
                    args: vec![],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })));
            }
            s.blocks[b.index()].term = Terminator::Ret(vec![]);
            fns[fid as usize] = Some(s);
        }
        // Have 2 loop callers call warm chain head (2) at depth 0 (so warm chain is warm, not hot!)
        // and ALL 6 loop callers call `_sharded_lock` (1) at depth 2!
        for fid in 26..32u32 {
            let mut s = SsaFn::new(fid, format!("_hot_caller_{fid}"));
            let b0 = s.new_block();
            let b1 = s.new_block();
            if fid < 28 {
                s.blocks[b0.index()].insts.push(Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(2),
                    args: vec![],
                    rets: vec![],
                    lpad: None,
                    lpad_catch: false,
                })));
            }
            s.blocks[b0.index()].term = Terminator::Jump(b1);
            s.blocks[b1.index()].loop_depth = 2;
            s.blocks[b1.index()].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })));
            s.blocks[b1.index()].term = Terminator::Ret(vec![]);
            fns[fid as usize] = Some(s);
        }
        crate::inline::mark_cold_fns(&mut fns, &m);
        let order = compute_func_order(&fns, &m);
        let pos = |fid: u32| order.iter().position(|&x| x == fid).unwrap();
        assert!(
            pos(1) < pos(2),
            "scale-invariant cluster scoring must place ultra-hot _sharded_lock (1) ahead of 24-fn warm chain (2..25): pos(1)={}, pos(2)={}, order={order:?}",
            pos(1),
            pos(2)
        );
    }

    /// Wave 104 (`#2428` §1A): greedy hot-chain `order_blocks` places straight-line diamonds (`bb0 -> hot_arm ->
    /// merge -> exit`) contiguously with ZERO unconditional `b`s on the hot path while keeping triangles (`bb0 ->
    /// body -> merge`) zero-branch!
    #[test]
    fn wave104_order_blocks_greedy_hot_chain_diamond_and_triangle() {
        use crate::ir::{AbiReg, ICmpOp, Ty};
        // Diamond: bb0 -> (then: alt_arm, else: hot_arm); both -> merge (which returns).
        let mut f = SsaFn::new(0, "_diamond".into());
        let b0 = f.new_block();
        let b_alt = f.new_block();
        let b_hot = f.new_block();
        let b_merge = f.new_block();
        let p = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, p));
        f.blocks[b0.index()].insts.push(Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: p,
            imm: 2,
            then_bb: b_alt,
            else_bb: b_hot,
        };
        f.blocks[b_alt.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_hot.index()].term = Terminator::Jump(b_merge);
        f.blocks[b_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, p)]);

        order_blocks(&mut f);
        f.verify().expect("valid SSA after diamond layout");
        // Hot path must be `[0: b0, 1: b_hot, 2: b_merge, 3: b_alt]`: `b_hot` (bb1) jumps straight to next block `bb2` (0 `b`!)!
        assert!(matches!(f.blocks[1].term, Terminator::Jump(BlockId(2))), "hot arm must fall through to merge: {:?}", f.blocks);
        assert!(matches!(f.blocks[2].term, Terminator::Ret(_)), "merge must immediately follow hot arm: {:?}", f.blocks);

        // Triangle: bb0 -> (then: body, else: merge); body -> merge.
        let mut ft = SsaFn::new(1, "_triangle".into());
        let t0 = ft.new_block();
        let t_merge = ft.new_block();
        let t_body = ft.new_block();
        let pt = ft.new_val(Ty::I64);
        ft.params.push((AbiReg::Gpr(0), Ty::I64, pt));
        ft.blocks[t0.index()].insts.push(Inst::Param { dst: pt, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        ft.blocks[t0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: pt,
            imm: 0,
            then_bb: t_body,
            else_bb: t_merge,
        };
        ft.blocks[t_body.index()].term = Terminator::Jump(t_merge);
        ft.blocks[t_merge.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, pt)]);

        order_blocks(&mut ft);
        ft.verify().expect("valid SSA after triangle layout");
        // Triangle must place `[0: t0, 1: t_body, 2: t_merge]` (0 unconditional `b`s on BOTH paths!).
        assert!(matches!(ft.blocks[1].term, Terminator::Jump(BlockId(2))), "triangle body must precede merge: {:?}", ft.blocks);
        assert!(matches!(ft.blocks[2].term, Terminator::Ret(_)), "triangle merge must be bb2: {:?}", ft.blocks);
    }

    #[test]
    fn wave106_forward_all_preds_cold_moves_unlikely_subgraph_to_cold_tail() {
        let mut f = SsaFn::new(0, "unlikely_subgraph".into());
        let b0 = f.new_block();
        let b_cold_call = f.new_block();
        let b_cold_ret = f.new_block();
        let b_hot_ret = f.new_block();
        let cond = f.new_val(Ty::I8);
        let z = f.new_val(Ty::I64);
        let one = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I8, cond));
        f.blocks[b0.index()].insts.push(Inst::Param { dst: cond, ty: Ty::I8, reg: AbiReg::Gpr(0) });
        f.blocks[b0.index()].term = Terminator::BrIf { cond, then_bb: b_cold_call, else_bb: b_hot_ret };
        f.blocks[b_cold_call.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b_cold_call.index()].term = Terminator::Jump(b_cold_ret);
        f.blocks[b_cold_ret.index()].insts.push(Inst::Const { dst: one, ty: Ty::I64, val: 1 });
        f.blocks[b_cold_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, one)]);
        f.blocks[b_hot_ret.index()].insts.push(Inst::Const { dst: z, ty: Ty::I64, val: 0 });
        f.blocks[b_hot_ret.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);

        let cold_fns = vec![false, true];
        order_blocks_with_cold(&mut f, &cold_fns, &[]);
        f.verify().expect("valid SSA after forward cold subgraph layout");
        assert!(!f.blocks[0].is_cold && !f.blocks[1].is_cold, "bb0 + hot_ret must sit contiguously at [0..2]");
        assert!(
            f.blocks[2].is_cold && f.blocks[3].is_cold,
            "BOTH cold_call AND its dominated cold_ret must be marked is_cold and sunk to [2..4]: {:?}",
            f.blocks.iter().map(|b| b.is_cold).collect::<Vec<_>>()
        );
    }

    #[test]
    fn wave123_order_blocks_uses_branch_prob_nonnull_hot_fallthrough() {
        use crate::ir::{AbiReg, ICmpOp, Ty};
        // `if ptr != 0 { then: hot_cont -> done } else { else: early_null_ret }`:
        // Without static BPI, `else_bb` (`early_null_ret`) won tie-breaks as bb1!
        // With `prefetch::estimate_branch_probs`, `then_bb` (`ptr != 0`, 85%) chains as bb1 -> bb2!
        let mut f = SsaFn::new(0, "_nonnull_bpi".into());
        let b0 = f.new_block();
        let b_null = f.new_block();
        let b_hot = f.new_block();
        let b_done = f.new_block();
        let ptr = f.new_val(Ty::Ptr);
        let z = f.new_val(Ty::I64);
        let one = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, ptr));
        f.blocks[b0.index()].insts.push(Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::Ptr,
            op: ICmpOp::Ne,
            lhs: ptr,
            imm: 0,
            then_bb: b_hot,
            else_bb: b_null,
        };
        f.blocks[b_null.index()].insts.push(Inst::Const { dst: z, ty: Ty::I64, val: 0 });
        f.blocks[b_null.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]);
        f.blocks[b_hot.index()].insts.push(Inst::Const { dst: one, ty: Ty::I64, val: 1 });
        f.blocks[b_hot.index()].term = Terminator::Jump(b_done);
        f.blocks[b_done.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, one)]);

        order_blocks(&mut f);
        f.verify().expect("valid SSA after BPI layout");
        assert!(
            matches!(f.blocks[1].term, Terminator::Jump(BlockId(2))),
            "non-null hot continuation must fall through as bb1 -> bb2 ahead of early null Ret: {:?}",
            f.blocks
        );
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

    /// Wave 125: `miniz_oxide` `decompress_fast` Huffman fast-table pattern (`if sym >=s 0 { fast_hit } else { slow_tree_loop }`):
    /// the rare negative-sentinel inner loop (`sym <s 0`, BPI `150`) MUST NOT hijack fallthrough from the 85%-likely
    /// same-loop fast path, whereas a normal counted inner loop (`n >s 0`, BPI `900`) STILL gets immediate fallthrough!
    #[test]
    fn wave125_negative_sentinel_slow_inner_loop_keeps_fast_path_fallthrough() {
        use crate::ir::{AbiReg, ICmpOp, IntBinOp, Phi, Ty};

        let mut f = SsaFn::new(0, "_w125_huffman_fast_layout".into());
        let p_sym = f.new_val(Ty::I32);
        let p_n = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I32, p_sym), (AbiReg::Gpr(1), Ty::I64, p_n)];

        let b0 = f.new_block();
        let b_outer = f.new_block();
        let b_slow_loop = f.new_block();
        let b_fast = f.new_block();
        let b_merge = f.new_block();
        let b_exit = f.new_block();

        f.blocks[b_outer.index()].loop_depth = 1;
        f.blocks[b_slow_loop.index()].loop_depth = 2;
        f.blocks[b_fast.index()].loop_depth = 1;
        f.blocks[b_merge.index()].loop_depth = 1;

        let z0 = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p_sym, ty: Ty::I32, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p_n, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b_outer);

        let iv = f.new_val(Ty::I64);
        let iv_next = f.new_val(Ty::I64);
        f.blocks[b_outer.index()].phis = vec![Phi { dst: iv, ty: Ty::I64, args: vec![(b0, z0), (b_merge, iv_next)] }];
        // Fast-table hit (`sym >=s 0` -> `b_fast`) vs rare negative-sentinel tree-walk loop (`sym <s 0` -> `b_slow_loop`).
        f.blocks[b_outer.index()].term = Terminator::BrICmpImm {
            ty: Ty::I32,
            op: ICmpOp::SGe,
            lhs: p_sym,
            imm: 0,
            then_bb: b_fast,
            else_bb: b_slow_loop,
        };

        let s_phi = f.new_val(Ty::I32);
        let s_next = f.new_val(Ty::I32);
        f.blocks[b_slow_loop.index()].phis =
            vec![Phi { dst: s_phi, ty: Ty::I32, args: vec![(b_outer, p_sym), (b_slow_loop, s_next)] }];
        f.blocks[b_slow_loop.index()].insts =
            vec![Inst::IntBinImm { dst: s_next, ty: Ty::I32, op: IntBinOp::Add, lhs: s_phi, imm: 1 }];
        f.blocks[b_slow_loop.index()].term = Terminator::BrICmpImm {
            ty: Ty::I32,
            op: ICmpOp::SLt,
            lhs: s_next,
            imm: 0,
            then_bb: b_slow_loop,
            else_bb: b_merge,
        };

        let f_res = f.new_val(Ty::I32);
        f.blocks[b_fast.index()].insts =
            vec![Inst::IntBinImm { dst: f_res, ty: Ty::I32, op: IntBinOp::LShr, lhs: p_sym, imm: 9 }];
        f.blocks[b_fast.index()].term = Terminator::Jump(b_merge);

        let merged = f.new_val(Ty::I32);
        f.blocks[b_merge.index()].phis =
            vec![Phi { dst: merged, ty: Ty::I32, args: vec![(b_fast, f_res), (b_slow_loop, s_next)] }];
        f.blocks[b_merge.index()].insts =
            vec![Inst::IntBinImm { dst: iv_next, ty: Ty::I64, op: IntBinOp::Add, lhs: iv, imm: 1 }];
        f.blocks[b_merge.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: iv_next,
            rhs: p_n,
            then_bb: b_outer,
            else_bb: b_exit,
        };
        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I32, merged)]);
        f.verify().expect("valid SSA before layout");

        let bpi = crate::prefetch::estimate_branch_probs(&f);
        assert_eq!(bpi.edge_prob_permille(b_outer, b_fast), 850, "sym >=s 0 fast hit must be 850");
        assert_eq!(bpi.edge_prob_permille(b_outer, b_slow_loop), 150, "sym <s 0 slow loop must be 150");

        order_blocks(&mut f);
        f.verify().expect("valid SSA after layout");

        // After `order_blocks`: `bb1` (`b_outer`) MUST fall straight through to `bb2` (`b_fast`, LShr 9) -> `bb3` (`b_merge`),
        // with `b_slow_loop` (depth 2) deferred AFTER `b_merge` (`bb4`)!
        assert!(
            matches!(f.blocks[1].term, Terminator::BrICmpImm { op: ICmpOp::SLt, else_bb: BlockId(2), .. }),
            "b_outer must invert to branch-if-SLt-to-slow and fall through to fast path bb2; got {:?}",
            f.blocks[1].term
        );
        assert!(
            f.blocks[2].insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::LShr, imm: 9, .. })),
            "bb2 must be the 98% fast-table hit block!"
        );
        assert_eq!(f.blocks[4].loop_depth, 2, "rare slow loop must be deferred out-of-line after hot chain at bb4");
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

    /// Wave 126: Depth-1 hot loop call weight is `w = 2 << (1 * 2) = 8`. Verify `compute_func_order` counts
    /// depth-1 loop callers in `in_loop_callers`, propagates backward heat, and clusters the depth-1 hot callee
    /// ahead of non-loop callers!
    #[test]
    fn wave126_depth1_loop_call_weight_8_counts_in_loop_callers_and_ranks_hot() {
        use concorde_codegen::ir::Caps;
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 4, blocks: 8 }).unwrap();
        m.n_funcs = 4;
        m.entry_func = 0;
        m.names = vec!["_entry".into(), "_depth1_callee".into(), "_nonloop_callee".into(), "_cold_caller".into()];

        // fn 0 (entry): calls fn 1 inside a depth-1 loop (`w = 8`), and calls fn 2 at depth 0 (`w = 2`).
        let mut f0 = SsaFn::new(0, "_entry".into());
        let p0 = f0.new_val(Ty::I64);
        f0.params.push((AbiReg::Gpr(0), Ty::I64, p0));
        let b0 = f0.new_block();
        let b_loop = f0.new_block();
        let b_exit = f0.new_block();
        f0.blocks[b_loop.index()].loop_depth = 1;
        f0.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![],
                rets: vec![],
                lpad: None,
                lpad_catch: false,
            })),
        ];
        f0.blocks[b0.index()].term = Terminator::Jump(b_loop);
        f0.blocks[b_loop.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![],
            rets: vec![],
            lpad: None,
            lpad_catch: false,
        }))];
        f0.blocks[b_loop.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Ne,
            lhs: p0,
            imm: 0,
            then_bb: b_loop,
            else_bb: b_exit,
        };
        f0.blocks[b_exit.index()].term = Terminator::Ret(vec![]);

        let make_leaf = |fid: u32, name: &str| {
            let mut f = SsaFn::new(fid, name.into());
            let b = f.new_block();
            f.blocks[b.index()].term = Terminator::Ret(vec![]);
            f
        };
        let f1 = make_leaf(1, "_depth1_callee");
        let f2 = make_leaf(2, "_nonloop_callee");
        let f3 = make_leaf(3, "_cold_caller");

        let fns = vec![Some(f0), Some(f1), Some(f2), Some(f3)];
        let order = compute_func_order(&fns, &m);
        let pos1 = order.iter().position(|&id| id == 1).unwrap();
        let pos2 = order.iter().position(|&id| id == 2).unwrap();
        assert_eq!(order[0], 0, "entry must be first");
        assert!(pos1 < pos2, "depth-1 loop callee (fn 1, w=8) must place ahead of depth-0 callee (fn 2, w=2); order={order:?}");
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
}
