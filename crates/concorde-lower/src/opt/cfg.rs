//! CFG builder, RPO, Cooper-Harvey-Kennedy immediate dominators (`idom`), constant-branch folding,
//! jump threading, unreachable-block elimination, single-predecessor block merging, and Tail-Call Optimization (TCO).

use concorde_codegen::ir::{LPAD_CATCH, Op};
use concorde_codegen::opcodes::*;

use crate::peephole::classify::{ends_bb, eval_const_cmp, op_accesses, slot_of, target_block_of, tsz};

const NOP: Op = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };

/// One basic block in `ops[start..end]` (op indices relative to function start, `start >= 1`).
#[derive(Clone, Debug)]
pub struct BbInfo {
    pub start: usize,
    pub end: usize,
    pub preds: Vec<u32>,
    pub succs: Vec<u32>,
    /// True if any reachable `OP_CALL`/`OP_CALLIND`/`OP_CALLEXT` names this block as a landing pad.
    pub is_lpad: bool,
}

/// Complete intra-procedural CFG + RPO + Cooper-Harvey-Kennedy dominator tree.
#[derive(Clone, Debug)]
pub struct Cfg {
    pub blocks: Vec<BbInfo>,
    /// Maps relative op index `i in 0..len` -> basic block index (`u32::MAX` for prologue `i == 0`).
    pub op_bb: Vec<u32>,
    /// Reverse post-order of reachable blocks starting from entry BB `0`.
    pub rpo: Vec<u32>,
    /// RPO position of each block (`u32::MAX` if unreachable from entry BB `0`).
    pub rpo_num: Vec<u32>,
    /// Immediate dominator of each block (`u32::MAX` if unreachable; `idom[0] == 0`).
    pub idom: Vec<u32>,
    /// Children in the dominator tree for each reachable block.
    pub dom_children: Vec<Vec<u32>>,
}

impl Cfg {
    /// Builds CFG + RPO + immediate dominators for `ops[..len]` given `fn_blocks`/`fn_block_ops` at `fn_start`.
    pub fn build(ops: &[Op], fn_blocks: &[u32], fn_block_ops: &[u32], fn_start: usize) -> Option<Self> {
        let len = ops.len();
        if len <= 1 {
            return None;
        }
        let mut is_head = vec![false; len];
        is_head[1] = true;
        for &raw in fn_block_ops {
            let r = raw as usize;
            if r > fn_start && r < fn_start + len {
                is_head[r - fn_start] = true;
            }
        }
        for i in 1..len.saturating_sub(1) {
            if ends_bb(ops[i].code) {
                is_head[i + 1] = true;
            }
        }
        let mut blocks = Vec::new();
        let mut op_bb = vec![u32::MAX; len];
        let mut i = 1usize;
        while i < len {
            let start = i;
            i += 1;
            while i < len && !is_head[i] {
                i += 1;
            }
            let bb = blocks.len() as u32;
            for slot in &mut op_bb[start..i] {
                *slot = bb;
            }
            blocks.push(BbInfo { start, end: i, preds: Vec::new(), succs: Vec::new(), is_lpad: false });
        }
        let n_bb = blocks.len();
        if n_bb == 0 {
            return None;
        }

        // Resolve global block id -> BB index via sorted `fn_blocks`.
        let resolve_bid = |bid: u32| -> Option<u32> {
            let idx = fn_blocks.binary_search(&bid).ok()?;
            let raw = *fn_block_ops.get(idx)? as usize;
            if raw <= fn_start || raw >= fn_start + len {
                return None;
            }
            let bb = op_bb[raw - fn_start];
            (bb != u32::MAX).then_some(bb)
        };

        for b in 0..n_bb {
            let last = ops[blocks[b].end - 1];
            let falls_through = !matches!(
                last.code,
                OP_BR | OP_RET | OP_RETI | OP_TRAP | OP_TAILCALL | OP_TAILCALLIND
            );
            if falls_through && b + 1 < n_bb {
                blocks[b].succs.push((b + 1) as u32);
            }
            if let Some(bid) = target_block_of(&last) {
                if let Some(tb) = resolve_bid(bid) {
                    if !blocks[b].succs.contains(&tb) {
                        blocks[b].succs.push(tb);
                    }
                    if matches!(last.code, OP_CALL | OP_CALLIND | OP_CALLEXT) && (last.b & !LPAD_CATCH) != 0 {
                        blocks[tb as usize].is_lpad = true;
                    }
                }
            }
        }
        for b in 0..n_bb {
            let succs = blocks[b].succs.clone();
            for s in succs {
                blocks[s as usize].preds.push(b as u32);
            }
        }

        // Iterative DFS to compute RPO without stack overflow on deep CFGs.
        let mut visited = vec![false; n_bb];
        let mut post = Vec::with_capacity(n_bb);
        let mut stack: Vec<(u32, usize)> = Vec::with_capacity(n_bb.min(64));
        visited[0] = true;
        stack.push((0, 0));
        while let Some((u, si)) = stack.last_mut() {
            let u_idx = *u as usize;
            if *si < blocks[u_idx].succs.len() {
                let v = blocks[u_idx].succs[*si];
                *si += 1;
                if !visited[v as usize] {
                    visited[v as usize] = true;
                    stack.push((v, 0));
                }
            } else {
                post.push(*u);
                stack.pop();
            }
        }
        post.reverse();
        let rpo = post;
        let mut rpo_num = vec![u32::MAX; n_bb];
        for (pos, &b) in rpo.iter().enumerate() {
            rpo_num[b as usize] = pos as u32;
        }

        // Cooper-Harvey-Kennedy iterative immediate dominators.
        let mut idom = vec![u32::MAX; n_bb];
        idom[0] = 0;
        let intersect = |mut b1: u32, mut b2: u32, idom: &[u32], rpo_num: &[u32]| -> u32 {
            while b1 != b2 {
                while rpo_num[b1 as usize] > rpo_num[b2 as usize] {
                    b1 = idom[b1 as usize];
                }
                while rpo_num[b2 as usize] > rpo_num[b1 as usize] {
                    b2 = idom[b2 as usize];
                }
            }
            b1
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new_idom = u32::MAX;
                for &p in &blocks[b as usize].preds {
                    if idom[p as usize] != u32::MAX {
                        new_idom = if new_idom == u32::MAX {
                            p
                        } else {
                            intersect(p, new_idom, &idom, &rpo_num)
                        };
                    }
                }
                if new_idom != u32::MAX && idom[b as usize] != new_idom {
                    idom[b as usize] = new_idom;
                    changed = true;
                }
            }
        }

        let mut dom_children = vec![Vec::new(); n_bb];
        for &b in rpo.iter().skip(1) {
            let p = idom[b as usize];
            if p != u32::MAX && p != b {
                dom_children[p as usize].push(b);
            }
        }

        Some(Cfg { blocks, op_bb, rpo, rpo_num, idom, dom_children })
    }

    /// True iff basic block `a` dominates basic block `b` (both reachable).
    #[inline]
    pub fn dominates(&self, a: u32, mut b: u32) -> bool {
        if self.rpo_num[a as usize] == u32::MAX || self.rpo_num[b as usize] == u32::MAX {
            return false;
        }
        while b != a {
            let p = self.idom[b as usize];
            if p == b || p == u32::MAX {
                return false;
            }
            b = p;
        }
        true
    }
}

/// Returns the mutable target block-id field of a control-flow op (excluding call landing pads).
#[inline]
pub(crate) fn branch_target_mut(op: &mut Op) -> Option<&mut u32> {
    match op.code {
        OP_BR => Some(&mut op.a),
        OP_JMPNZ | OP_JMPZ | OP_BR_OVF => Some(&mut op.b),
        OP_JMP_EQ..=OP_JMP_SLE => Some(&mut op.d),
        _ => None,
    }
}

/// Returns the target block-id of a branch op (excluding call landing pads).
#[inline]
pub(crate) fn branch_target(op: &Op) -> Option<u32> {
    match op.code {
        OP_BR => Some(op.a),
        OP_JMPNZ | OP_JMPZ | OP_BR_OVF => Some(op.b),
        OP_JMP_EQ..=OP_JMP_SLE => Some(op.d),
        _ => None,
    }
}

/// Constant-branch folding + jump threading + unreachable-block elimination + single-pred block merging.
/// Returns `true` if any op was modified.
pub fn simplify_cfg(
    ops: &mut [Op],
    fn_blocks: &[u32],
    fn_block_ops: &[u32],
    fn_start: usize,
) -> bool {
    let mut changed = false;

    // 1. Intra-BB constant branch folding (catches branches exposed by GVN/const-prop).
    changed |= fold_const_branches(ops, fn_block_ops, fn_start);

    let Some(cfg) = Cfg::build(ops, fn_blocks, fn_block_ops, fn_start) else {
        return changed;
    };

    // 2. Jump threading: bypass pure `OP_NOP* + OP_BR target` trampoline blocks.
    let mut fwd_to: Vec<Option<u32>> = vec![None; cfg.blocks.len()];
    for (bi, bb) in cfg.blocks.iter().enumerate() {
        if bb.is_lpad {
            continue;
        }
        let mut only_br: Option<u32> = None;
        let mut pure_tramp = true;
        for op in &ops[bb.start..bb.end] {
            if op.code == OP_NOP {
                continue;
            }
            if op.code == OP_BR && only_br.is_none() {
                only_br = Some(op.a);
            } else {
                pure_tramp = false;
                break;
            }
        }
        if pure_tramp {
            fwd_to[bi] = only_br;
        }
    }
    let ops_len = ops.len();
    let resolve_bid = |bid: u32| -> Option<usize> {
        let idx = fn_blocks.binary_search(&bid).ok()?;
        let raw = *fn_block_ops.get(idx)? as usize;
        if raw <= fn_start || raw >= fn_start + ops_len {
            return None;
        }
        let bb = cfg.op_bb[raw - fn_start];
        (bb != u32::MAX).then_some(bb as usize)
    };
    for bb in &cfg.blocks {
        let last = &mut ops[bb.end - 1];
        if let Some(tref) = branch_target_mut(last) {
            let mut cur = *tref;
            for _ in 0..8 {
                let Some(tbb) = resolve_bid(cur) else { break };
                let Some(next_bid) = fwd_to[tbb] else { break };
                if next_bid == cur {
                    break;
                }
                cur = next_bid;
            }
            if cur != *tref {
                *tref = cur;
                changed = true;
            }
        }
    }

    // 3. Rebuild CFG after jump threading for exact reachability + single-pred block merging.
    let Some(cfg2) = Cfg::build(ops, fn_blocks, fn_block_ops, fn_start) else {
        return changed;
    };

    // 3a. Eliminate unreachable blocks (never touch reachable landing pads).
    for (bi, bb) in cfg2.blocks.iter().enumerate() {
        if cfg2.rpo_num[bi] == u32::MAX && !bb.is_lpad {
            for op in &mut ops[bb.start..bb.end] {
                if op.code != OP_NOP {
                    *op = NOP;
                    changed = true;
                }
            }
        }
    }

    // 3b. Merge fallthrough `OP_BR -> next_bb` into straight-line code whenever `next_bb` immediately follows
    //     (eliminating unconditional branch instructions & unlocking larger single-BB regalloc windows).
    for bi in 0..cfg2.blocks.len().saturating_sub(1) {
        if cfg2.rpo_num[bi] == u32::MAX {
            continue;
        }
        let bb = &cfg2.blocks[bi];
        let last = ops[bb.end - 1];
        if last.code == OP_BR {
            if let Some(tbb) = resolve_bid(last.a)
                && tbb == bi + 1
            {
                ops[bb.end - 1] = NOP;
                changed = true;
            }
        }
    }

    changed
}

/// Folds intra-BB constant conditional branches (`OP_JMPZ`/`OP_JMPNZ`/`OP_JMP_*`) into `OP_BR` or `OP_NOP`.
fn fold_const_branches(ops: &mut [Op], fn_block_ops: &[u32], fn_start: usize) -> bool {
    let len = ops.len();
    let mut is_head = vec![false; len];
    if len > 1 {
        is_head[1] = true;
    }
    for &raw in fn_block_ops {
        let r = raw as usize;
        if r > fn_start && r < fn_start + len {
            is_head[r - fn_start] = true;
        }
    }
    for i in 1..len.saturating_sub(1) {
        if ends_bb(ops[i].code) {
            is_head[i + 1] = true;
        }
    }

    let mut consts: Vec<(u32, u8, u64)> = Vec::new();
    let mut changed = false;
    for i in 1..len {
        if is_head[i] {
            consts.clear();
        }
        let op = &mut ops[i];
        match op.code {
            OP_JMPZ | OP_JMPNZ if op.ty == TY_I8 => {
                if let Some(&(_, _, va)) = consts.iter().find(|&&(s, sz, _)| s == op.a && sz == 1) {
                    let take = (op.code == OP_JMPZ) == ((va & 0xff) == 0);
                    *op = if take {
                        Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: op.b, b: 0 }
                    } else {
                        NOP
                    };
                    changed = true;
                    continue;
                }
            }
            OP_JMP_EQ..=OP_JMP_SLE if matches!(op.flags & 7, 0 | 1) && matches!(op.ty, TY_I8..=TY_I64 | TY_PTR) => {
                let sz = tsz(op.ty) as u8;
                let is_imm = (op.flags & 7) == 1;
                let va = consts.iter().find(|&&(s, ssz, _)| s == op.a && ssz == sz).map(|x| x.2);
                let vb = if is_imm {
                    Some(op.b as u64)
                } else {
                    consts.iter().find(|&&(s, ssz, _)| s == op.b && ssz == sz).map(|x| x.2)
                };
                if let (Some(va), Some(vb)) = (va, vb) {
                    let take = eval_const_cmp(op.code - OP_JMP_EQ, op.ty, va, vb, is_imm);
                    *op = if take {
                        Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: op.d, b: 0 }
                    } else {
                        NOP
                    };
                    changed = true;
                    continue;
                }
            }
            _ => {}
        }
        // Invalidate overwritten slots.
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            if !a.input {
                let w = slot_of(op, a.field);
                let w_end = w.saturating_add(a.size as u32);
                consts.retain(|&(s, ssz, _)| {
                    let s_end = s.saturating_add(ssz as u32);
                    s_end <= w || s >= w_end
                });
            }
        }
        if matches!(op.code, OP_FRAMEADDR | OP_COPYN | OP_MEMCPY | OP_CALL | OP_CALLIND | OP_CALLEXT) {
            consts.clear();
        } else if op.code == OP_CONST && matches!(op.ty, TY_I8..=TY_I64 | TY_PTR) {
            let v = op.a as u64 | ((op.b as u64) << 32);
            consts.push((op.d, tsz(op.ty) as u8, v));
        }
    }
    changed
}

/// Tail-Call Optimization: converts `OP_CALL(sub=0, lpad=0)` immediately followed by `OP_RET(sub=0)` or
/// `OP_RETVAL(d=s) + OP_RETI(a=s, sub=0)` into `OP_TAILCALL(TY_I64, sub=0, a=target)`.
///
/// Strictly guarded for 100% ABI soundness:
/// - Standard frame prologue (`OP_PROLOGUE TY_I64 sub=0`, frame < 4096, no stack probe).
/// - Zero `OP_FRAMEADDR` anywhere in the function (guarantees no pointer to caller's stack escapes into callee,
///   including `sret` pointers or `&local` borrows!).
/// - Zero `OP_ARGSTK` / `OP_PARAMSTK` (register-only arguments).
/// - No landing pad on the call (`call.b == 0`).
pub fn tail_call_opt(ops: &mut [Op], fn_block_ops: &[u32], fn_start: usize) -> bool {
    let len = ops.len();
    if len < 3
        || ops[0].code != OP_PROLOGUE
        || ops[0].ty != TY_I64
        || (ops[0].flags & 7) != 0
        || (ops[0].d & crate::peephole::COMPACT_FAR_BIT) != 0
        || ops[0].a >= 4096
    {
        return false;
    }
    for op in &ops[1..len] {
        if matches!(op.code, OP_FRAMEADDR | OP_ARGSTK | OP_PARAMSTK | OP_INSN | OP_RAW_A64) {
            return false;
        }
    }
    let mut is_target = vec![false; len];
    for &raw in fn_block_ops {
        let r = raw as usize;
        if r > fn_start && r < fn_start + len {
            is_target[r - fn_start] = true;
        }
    }

    let next_non_nop = |ops: &[Op], mut k: usize| -> Option<usize> {
        while k < len {
            if is_target[k] {
                return None;
            }
            if ops[k].code != OP_NOP {
                return Some(k);
            }
            k += 1;
        }
        None
    };

    let mut changed = false;
    for i in 1..len - 1 {
        let call = ops[i];
        if call.code != OP_CALL || (call.flags & 7) != 0 || call.b != 0 {
            continue;
        }
        let Some(j) = next_non_nop(ops, i + 1) else {
            continue;
        };
        if ops[j].code == OP_RET && ops[j].ty == TY_I8 && (ops[j].flags & 7) == 0 {
            ops[i] = Op { code: OP_TAILCALL, ty: TY_I64, flags: 0, d: 0, a: call.a, b: 0 };
            ops[j] = NOP;
            changed = true;
        } else if ops[j].code == OP_RETVAL
            && (ops[j].flags & 7) == 0
            && matches!(ops[j].ty, TY_I8..=TY_I64 | TY_PTR)
        {
            let rv_slot = ops[j].d;
            let rv_ty = ops[j].ty;
            if let Some(k) = next_non_nop(ops, j + 1)
                && ops[k].code == OP_RETI
                && ops[k].ty == rv_ty
                && (ops[k].flags & 7) == 0
                && ops[k].a == rv_slot
            {
                ops[i] = Op { code: OP_TAILCALL, ty: TY_I64, flags: 0, d: 0, a: call.a, b: 0 };
                ops[j] = NOP;
                ops[k] = NOP;
                changed = true;
            }
        }
    }
    changed
}
