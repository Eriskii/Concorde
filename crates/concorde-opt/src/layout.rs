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
use std::collections::BinaryHeap;

use concorde_codegen::ir::ModuleBuf;
use concorde_codegen::opcodes::{OP_CALL, OP_FUNCADDR, OP_TAILCALL};
use concorde_cpu::{FxMap, shared_pool};

use crate::inline::{compute_fn_op_ranges, is_cold_symbol_name};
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
    let mut cold = vec![false; n];
    for bi in 1..n {
        let b = &f.blocks[bi];
        if b.is_cold || is_lpad[bi] || matches!(b.term, Terminator::Trap | Terminator::Unreachable) {
            cold[bi] = true;
        }
    }
    // Backward-propagate coldness to fixpoint through blocks whose ALL terminator successors are cold (e.g. multi-block
    // panic formatting setup chains that jump straight to a `Trap` block).
    loop {
        let mut changed = false;
        for bi in 1..n {
            if cold[bi] {
                continue;
            }
            let mut has_succ = false;
            let mut all_cold = true;
            f.blocks[bi].term.for_each_succ(|s| {
                has_succ = true;
                if s.index() >= n || !cold[s.index()] {
                    all_cold = false;
                }
            });
            if has_succ && all_cold {
                cold[bi] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for bi in 1..n {
        if cold[bi] {
            f.blocks[bi].is_cold = true;
        }
    }

    // 2. Compute hot-first, loop-local RPO over reachable blocks, deferring cold blocks to Phase 2.
    let mut visited = vec![false; n];
    let mut hot_post: Vec<BlockId> = Vec::with_capacity(n);
    let mut deferred_cold: Vec<BlockId> = Vec::new();
    let mut stack: Vec<(BlockId, Vec<BlockId>)> = Vec::with_capacity(n.min(64));

    let collect_ordered_succs = |f: &SsaFn, bi: usize, cold: &[bool], deferred: &mut Vec<BlockId>| -> Vec<BlockId> {
        let b = &f.blocks[bi];
        let my_depth = b.loop_depth;
        let mut hot_succs: Vec<BlockId> = Vec::new();
        // Landing pads are always cold and deferred.
        for inst in &b.insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
                && lp.index() < n
            {
                deferred.push(lp);
            }
        }
        // Order terminator successors: we want the BEST fallthrough (hot, same/deeper loop depth, `else_bb` on
        // conditional branches) to appear IMMEDIATELY AFTER `bi` in RPO. In iterative post-order DFS (`hot_post.reverse()`),
        // the successor visited LAST finishes LAST -> sits closest to `bi` in `hot_post` -> sits IMMEDIATELY AFTER `bi`
        // in RPO! Since `succs.pop()` pops from the end, the preferred immediate successor belongs at INDEX 0!
        let mut raw_term_succs: Vec<BlockId> = Vec::new();
        match &b.term {
            Terminator::BrIf { then_bb, else_bb, .. }
            | Terminator::BrICmp { then_bb, else_bb, .. }
            | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                // `else_bb` at index 0 so on equal loop depth it is popped LAST -> immediate fallthrough after `bi`!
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
        for s in raw_term_succs {
            if s.index() >= n {
                continue;
            }
            if cold[s.index()] {
                deferred.push(s);
            } else {
                hot_succs.push(s);
            }
        }
        // Stable sort placing highest-priority successor at index 0 (popped LAST -> immediate RPO successor):
        // deeper loop (`0`) < same non-zero loop (`1`) < shallower/outer (`2`), tie-broken by deeper `sd`, then
        // preserving `else_bb` before `then_bb`!
        hot_succs.sort_by_key(|s| {
            let sd = f.blocks[s.index()].loop_depth;
            let loop_prio: u8 = if sd > my_depth {
                0
            } else if sd == my_depth && my_depth > 0 {
                1
            } else {
                2
            };
            (loop_prio, Reverse(sd))
        });
        hot_succs
    };

    visited[0] = true;
    let s0 = collect_ordered_succs(f, 0, &cold, &mut deferred_cold);
    stack.push((BlockId::ENTRY, s0));
    while let Some((b, mut succs)) = stack.pop() {
        if let Some(next) = succs.pop() {
            stack.push((b, succs));
            if !visited[next.index()] {
                visited[next.index()] = true;
                let ns = collect_ordered_succs(f, next.index(), &cold, &mut deferred_cold);
                stack.push((next, ns));
            }
        } else {
            hot_post.push(b);
        }
    }
    hot_post.reverse();

    // Phase 2: Reachable cold blocks in RPO, appended strictly after all hot blocks!
    let mut cold_order: Vec<BlockId> = Vec::new();
    let mut cold_stack: Vec<(BlockId, Vec<BlockId>)> = Vec::new();
    let mut cold_post: Vec<BlockId> = Vec::new();
    for seed in deferred_cold {
        if seed.index() >= n || visited[seed.index()] {
            continue;
        }
        visited[seed.index()] = true;
        let mut ns = Vec::new();
        f.blocks[seed.index()].for_each_succ(|s| {
            if s.index() < n && !visited[s.index()] {
                ns.push(s);
            }
        });
        ns.reverse();
        cold_stack.push((seed, ns));
        cold_post.clear();
        while let Some((b, mut succs)) = cold_stack.pop() {
            if let Some(next) = succs.pop() {
                cold_stack.push((b, succs));
                if !visited[next.index()] {
                    visited[next.index()] = true;
                    let mut nns = Vec::new();
                    f.blocks[next.index()].for_each_succ(|s| {
                        if s.index() < n && !visited[s.index()] {
                            nns.push(s);
                        }
                    });
                    nns.reverse();
                    cold_stack.push((next, nns));
                }
            } else {
                cold_post.push(b);
            }
        }
        cold_post.reverse();
        cold_order.extend_from_slice(&cold_post);
    }

    let mut order = hot_post;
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

/// Computes BOLT-style whole-program hot/cold `__TEXT.__text` function order (`ModuleBuf::func_order`) returning a
/// complete permutation of `0..m.n_funcs as u32`.
///
/// - **Tier 1 (Front of `__TEXT.__text`)**: hot non-cold functions reachable from `entry_func` / `exports`, clustered
///   so hot callers sit immediately adjacent to their hottest callees (loop-depth weighted `8^depth`).
/// - **Tier 2 (Middle)**: remaining non-cold functions (vtable/indirect targets), clustered by descending hot degree.
/// - **Tier 3 (Tail)**: ALL cold panic/abort/error functions segregated at the end so cold bytes never pollute L1i!
pub fn compute_func_order(fns: &[Option<SsaFn>], m: &ModuleBuf) -> Vec<u32> {
    let n = m.n_funcs;
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }

    // 1. Classify cold functions across ALL `0..n` (both lifted `SsaFn` and unlifted fallback functions).
    let mut is_cold = vec![false; n];
    for fid in 0..n {
        if let Some(Some(f)) = fns.get(fid) {
            is_cold[fid] = f.is_cold;
        } else if let Some(name) = m.names.get(fid) {
            is_cold[fid] = is_cold_symbol_name(name);
        }
    }
    if (m.entry_func as usize) < n {
        is_cold[m.entry_func as usize] = false;
    }
    for &(_, fid) in &m.exports {
        if (fid as usize) < n {
            is_cold[fid as usize] = false;
        }
    }

    // 2. Build weighted outgoing call graph in parallel across `shared_pool()`.
    let mut adj: Vec<Vec<(u32, u64)>> = vec![Vec::new(); n];
    let ops = m.ops.as_slice();
    let fn_ranges = compute_fn_op_ranges(m);
    let fn_ranges_ref: &[(u32, u32)] = &fn_ranges;
    let adj_raw = DisjointMut::new(&mut adj);
    shared_pool().for_each_claimed(n, 64, |fid| {
        let mut weights: FxMap<u32, u64> = FxMap::default();
        if let Some(Some(f)) = fns.get(fid) {
            for b in &f.blocks {
                let w: u64 = if b.is_cold { 0 } else { 1u64 << (b.loop_depth.min(4) * 3) };
                for inst in &b.insts {
                    match inst {
                        Inst::Call(ci) => {
                            if let CallTarget::Direct(c) = ci.target
                                && (c as usize) < n
                                && c as usize != fid
                            {
                                *weights.entry(c).or_insert(0) += w.max(1);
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
                    *weights.entry(c).or_insert(0) += w.max(1);
                }
            }
        } else if let Some(&(st, en)) = fn_ranges_ref.get(fid)
            && en > st
        {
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
        // Sort deterministically: hottest callee first, tie-break by smaller FuncId.
        edges.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        // SAFETY: disjoint `fid`.
        unsafe {
            *adj_raw.get_mut(fid) = edges;
        }
    });

    // Compute total incoming hot weight per function (for tie-breaking & Tier 2 ordering).
    let mut in_weight = vec![0u64; n];
    for (u, edges) in adj.iter().enumerate() {
        if is_cold[u] {
            continue;
        }
        for &(v, w) in edges {
            if !is_cold[v as usize] {
                in_weight[v as usize] = in_weight[v as usize].saturating_add(w);
            }
        }
    }

    // 3. Tier 1: Hot-chain + weighted max-heap BFS from `entry_func` + `exports` (non-cold ONLY).
    let mut placed = vec![false; n];
    let mut order = Vec::with_capacity(n);
    // Heap item: `(priority_weight, Reverse(fid))` encoded as `(u64, u32)` with inverted fid for deterministic ties.
    let mut heap: BinaryHeap<(u64, u32)> = BinaryHeap::new();

    let push_seed = |fid: u32, prio: u64, heap: &mut BinaryHeap<(u64, u32)>, is_cold: &[bool]| {
        if (fid as usize) < n && !is_cold[fid as usize] {
            heap.push((prio, u32::MAX - fid));
        }
    };
    push_seed(m.entry_func, u64::MAX, &mut heap, &is_cold);
    for &(_, fid) in &m.exports {
        push_seed(fid, u64::MAX / 2, &mut heap, &is_cold);
    }

    // Greedy hot-chain expansion: when popping a hot function `u`, follow its hottest unplaced non-cold callee chain
    // directly so caller and hottest callees share the exact same 16 KiB L1i page, pushing sibling callees into `heap`.
    let place_hot_chain = |start: u32,
                           order: &mut Vec<u32>,
                           placed: &mut [bool],
                           heap: &mut BinaryHeap<(u64, u32)>,
                           adj: &[Vec<(u32, u64)>],
                           is_cold: &[bool],
                           in_weight: &[u64]| {
        let mut cur = start;
        let mut chain_steps = 0usize;
        loop {
            let ui = cur as usize;
            if placed[ui] || is_cold[ui] {
                break;
            }
            placed[ui] = true;
            order.push(cur);

            let mut best_next: Option<u32> = None;
            for &(v, w) in &adj[ui] {
                let vi = v as usize;
                if placed[vi] || is_cold[vi] {
                    continue;
                }
                if best_next.is_none() && chain_steps < 16 {
                    best_next = Some(v);
                } else {
                    let prio = w.saturating_add(in_weight[vi] / 4);
                    heap.push((prio, u32::MAX - v));
                }
            }
            match best_next {
                Some(nxt) => {
                    cur = nxt;
                    chain_steps += 1;
                }
                None => break,
            }
        }
    };

    while let Some((_, inv_fid)) = heap.pop() {
        let fid = u32::MAX - inv_fid;
        if !placed[fid as usize] {
            place_hot_chain(fid, &mut order, &mut placed, &mut heap, &adj, &is_cold, &in_weight);
        }
    }

    // 4. Tier 2: Remaining non-cold functions (vtable / indirect / unreached) ordered by descending hot weight.
    let mut rem_warm: Vec<u32> = (0..n as u32).filter(|&u| !placed[u as usize] && !is_cold[u as usize]).collect();
    rem_warm.sort_unstable_by(|&a, &b| {
        let wa = in_weight[a as usize] + adj[a as usize].first().map_or(0, |x| x.1);
        let wb = in_weight[b as usize] + adj[b as usize].first().map_or(0, |x| x.1);
        wb.cmp(&wa).then_with(|| a.cmp(&b))
    });
    for fid in rem_warm {
        if !placed[fid as usize] {
            place_hot_chain(fid, &mut order, &mut placed, &mut heap, &adj, &is_cold, &in_weight);
            while let Some((_, inv_f)) = heap.pop() {
                let f2 = u32::MAX - inv_f;
                if !placed[f2 as usize] {
                    place_hot_chain(f2, &mut order, &mut placed, &mut heap, &adj, &is_cold, &in_weight);
                }
            }
        }
    }

    // 5. Tier 3: Cold panic/abort/error slow paths segregated at the very tail of `__TEXT.__text`!
    for fid in 0..n as u32 {
        if !placed[fid as usize] {
            placed[fid as usize] = true;
            order.push(fid);
        }
    }

    debug_assert_eq!(order.len(), n);
    order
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
        f.blocks[b_body.index()].term = Terminator::BrIf { cond: p, then_bb: b_oob, else_bb: b_hdr };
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
}
