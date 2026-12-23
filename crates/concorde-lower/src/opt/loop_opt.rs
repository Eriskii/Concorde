//! Natural loop detection, loop-depth weighting for `x19..x26` pinning, LICM (Loop-Invariant Code Motion),
//! simple Bounds-Check Elimination (BCE) for `0..len` loops, and 2×/4× inner-loop unrolling (`-O3`).

use concorde_codegen::ir::Op;
use concorde_codegen::opcodes::*;

use super::cfg::{Cfg, branch_target};
use super::gvn::SlotInfo;
use crate::peephole::classify::{is_pure_scalar_def, op_accesses, slot_of};

const NOP: Op = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
/// Hard cap on loops per function for LICM / unrolling so huge nested state-machine functions compile linearly.
const MAX_LOOPS_PER_FN: usize = 32;

/// One natural loop identified by back-edge(s) `latch -> header` where `header` dominates `latch`.
#[derive(Clone, Debug)]
pub struct NaturalLoop {
    pub header: u32,
    pub body: Vec<u32>,
    /// Unique outside predecessor of `header` (preheader candidate), if any.
    pub preheader: Option<u32>,
}

impl NaturalLoop {
    #[inline]
    pub fn contains(&self, bb: u32) -> bool {
        self.body.binary_search(&bb).is_ok()
    }
}

/// Detects all natural loops in `cfg` by finding back-edges `u -> h` where `h` dominates `u`.
pub fn find_loops(cfg: &Cfg) -> Vec<NaturalLoop> {
    let n_bb = cfg.blocks.len();
    let mut by_header: Vec<(u32, Vec<u32>)> = Vec::new();

    for (u, bb) in cfg.blocks.iter().enumerate() {
        if cfg.rpo_num[u] == u32::MAX {
            continue;
        }
        let u32_u = u as u32;
        for &h in &bb.succs {
            if cfg.dominates(h, u32_u) {
                // Backward BFS from `u` stopping at `h`.
                let mut in_loop = vec![false; n_bb];
                in_loop[h as usize] = true;
                let mut work = Vec::new();
                if !in_loop[u] {
                    in_loop[u] = true;
                    work.push(u32_u);
                }
                while let Some(x) = work.pop() {
                    for &p in &cfg.blocks[x as usize].preds {
                        if cfg.rpo_num[p as usize] != u32::MAX && !in_loop[p as usize] {
                            in_loop[p as usize] = true;
                            work.push(p);
                        }
                    }
                }
                let body_nodes: Vec<u32> =
                    (0..n_bb).filter(|&b| in_loop[b]).map(|b| b as u32).collect();
                if let Some((_, existing)) = by_header.iter_mut().find(|(hdr, _)| *hdr == h) {
                    for b in body_nodes {
                        if !existing.contains(&b) {
                            existing.push(b);
                        }
                    }
                    existing.sort_unstable();
                } else {
                    by_header.push((h, body_nodes));
                }
            }
        }
    }

    by_header.sort_unstable_by_key(|(h, _)| *h);
    by_header
        .into_iter()
        .map(|(header, mut body)| {
            body.sort_unstable();
            let outside_preds: Vec<u32> = cfg.blocks[header as usize]
                .preds
                .iter()
                .copied()
                .filter(|&p| cfg.rpo_num[p as usize] != u32::MAX && body.binary_search(&p).is_err())
                .collect();
            let preheader = (outside_preds.len() == 1 && !cfg.blocks[header as usize].is_lpad)
                .then(|| outside_preds[0]);
            NaturalLoop { header, body, preheader }
        })
        .collect()
}

/// Computes per-op loop nesting depth (`0..=4`) to weight `x19..x26` pinning (`10^depth`).
pub fn compute_op_loop_depths(cfg: &Cfg, loops: &[NaturalLoop], len: usize) -> Vec<u8> {
    let mut bb_depth = vec![0u8; cfg.blocks.len()];
    for lp in loops {
        for &b in &lp.body {
            bb_depth[b as usize] = bb_depth[b as usize].saturating_add(1).min(4);
        }
    }
    let mut op_depth = vec![0u8; len];
    for (bi, bb) in cfg.blocks.iter().enumerate() {
        let d = bb_depth[bi];
        if d > 0 {
            for slot in &mut op_depth[bb.start..bb.end.min(len)] {
                *slot = d;
            }
        }
    }
    op_depth
}

#[inline]
fn is_mem_or_call_writer(code: u8) -> bool {
    matches!(
        code,
        OP_STORE
            | OP_STORE_IDX
            | OP_MEMCPY
            | OP_COPYN
            | OP_CALL
            | OP_CALLIND
            | OP_CALLEXT
            | OP_ATOMIC_STORE
            | OP_ATOMIC_XCHG
            | OP_ATOMIC_CAS
            | OP_FETCH_ADD..=OP_FETCH_NAND
            | OP_VST
            | OP_ZST
            | OP_INSN
            | OP_RAW_A64
    )
}

/// LICM: hoists loop-invariant `OP_CONST`, `OP_FRAMEADDR`, `OP_GLOBALADDR`, `OP_FUNCADDR`, pure scalar ops,
/// and (when loop is memory-write-free) invariant `OP_LOAD`s from the loop header into its unique preheader.
///
/// Safety guarantees:
/// - Only hoists ops from `lp.header` (guaranteed to execute on every entry; never speculates traps/loads past guards!).
/// - Only hoists into a unique preheader `pre` whose ONLY successor is `lp.header` (so hoisted ops never run on paths
///   that don't enter the loop!).
/// - Destination slot `d` must be clean, written ONLY ONCE inside the entire loop body, and NOT read anywhere before
///   this op in the header.
/// - Every input operand slot must be clean and NEVER written anywhere inside the loop body.
pub fn licm_hoist(
    ops: &[Op],
    fn_block_ops: &[u32],
    fn_start: usize,
    cfg: &Cfg,
    loops: &[NaturalLoop],
) -> Option<(Vec<Op>, Vec<u32>)> {
    if loops.is_empty() || loops.len() > MAX_LOOPS_PER_FN {
        return None;
    }
    let slots = SlotInfo::analyze(ops);
    let len = ops.len();

    // Map `insert_before_op_idx -> Vec<Op>` and `hoisted_op_idx -> bool`.
    let mut insertions: Vec<(usize, Op)> = Vec::new();
    let mut hoisted = vec![false; len];

    for lp in loops {
        let Some(pre) = lp.preheader else { continue };
        let pre_bb = &cfg.blocks[pre as usize];
        // Preheader must exclusively branch/fallthrough to `lp.header` (no side exits!).
        if pre_bb.succs != [lp.header] || pre_bb.end <= pre_bb.start {
            continue;
        }
        let pre_last = ops[pre_bb.end - 1];
        let insert_at = if pre_last.code == OP_BR {
            pre_bb.end - 1
        } else if !crate::peephole::classify::ends_bb(pre_last.code) {
            pre_bb.end
        } else {
            continue;
        };

        // Count writes per slot across the entire loop body and detect memory writes / calls.
        let mut loop_writes: Vec<u16> = vec![0; slots.sz.len()];
        let mut has_mem_write = false;
        let mut has_alias = false;
        for &b in &lp.body {
            let bb = &cfg.blocks[b as usize];
            for &op in &ops[bb.start..bb.end] {
                if op.code == OP_NOP {
                    continue;
                }
                if is_mem_or_call_writer(op.code) {
                    has_mem_write = true;
                }
                if matches!(op.code, OP_COPYN | OP_INSN | OP_RAW_A64) {
                    has_alias = true;
                }
                let (acc, n) = op_accesses(&op);
                for a in &acc[..n] {
                    if !a.input {
                        let w = slot_of(&op, a.field) as usize;
                        if w < loop_writes.len() {
                            loop_writes[w] = loop_writes[w].saturating_add(1);
                        }
                    }
                }
            }
        }
        if has_alias {
            continue;
        }

        // Iteratively hoist invariant ops from the loop header (up to 4 rounds for chains).
        let hdr = &cfg.blocks[lp.header as usize];
        for _round in 0..4 {
            let mut round_hoisted = false;
            let mut seen_read = vec![false; slots.sz.len()];
            for i in hdr.start..hdr.end {
                if hoisted[i] {
                    continue;
                }
                let op = ops[i];
                if op.code == OP_NOP {
                    continue;
                }
                // Stop scanning header past any call/trap/side-effecting op to preserve exact exception ordering.
                if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT | OP_TRAP | OP_INSN | OP_RAW_A64) {
                    break;
                }
                let is_cand = is_pure_scalar_def(&op)
                    || op.code == OP_FRAMEADDR
                    || (op.code == OP_LOAD && !has_mem_write && op.ty != TY_I128);
                let (acc, n) = op_accesses(&op);
                if is_cand && n > 0 && !acc[0].input && acc[0].field == 0 {
                    let d = op.d as usize;
                    let d_ok = d < slots.sz.len()
                        && slots.sz[d] != 0
                        && loop_writes[d] == 1
                        && !seen_read[d];
                    let inputs_ok = acc[1..n].iter().all(|a| {
                        if !a.input {
                            return false;
                        }
                        let s = slot_of(&op, a.field) as usize;
                        s < slots.sz.len() && slots.sz[s] != 0 && loop_writes[s] == 0
                    });
                    // Do not hoist `OP_COPY` of an invariant slot (copy-prop already handles it) or self-writes.
                    if d_ok && inputs_ok && op.code != OP_COPY {
                        hoisted[i] = true;
                        loop_writes[d] = 0; // Now invariant for subsequent rounds!
                        insertions.push((insert_at, op));
                        round_hoisted = true;
                        continue;
                    }
                }
                for a in &acc[..n] {
                    if a.input {
                        let s = slot_of(&op, a.field) as usize;
                        if s < seen_read.len() {
                            seen_read[s] = true;
                        }
                    }
                }
            }
            if !round_hoisted {
                break;
            }
        }
    }

    if insertions.is_empty() {
        return None;
    }

    // Reconstruct ops stream with hoisted ops inserted at their preheaders and original slots removed.
    let mut out = Vec::with_capacity(len);
    let mut remap = vec![0u32; len + 1];
    out.push(ops[0]);
    for i in 1..len {
        for &(at, hop) in &insertions {
            if at == i {
                out.push(hop);
            }
        }
        remap[i] = out.len() as u32;
        if !hoisted[i] {
            out.push(ops[i]);
        }
    }
    remap[len] = out.len() as u32;
    for &(at, hop) in &insertions {
        if at == len {
            out.push(hop);
        }
    }
    let mut new_bops = fn_block_ops.to_vec();
    for b in &mut new_bops {
        let raw = *b as usize;
        if raw >= fn_start && raw <= fn_start + len {
            *b = (fn_start + remap[raw - fn_start] as usize) as u32;
        }
    }
    Some((out, new_bops))
}

/// Simple Bounds-Check Elimination (BCE) for canonical `0..len` loops:
/// when loop header `h` guards entry into body block `B` with `idx < len` (unsigned) and `len` is loop-invariant,
/// eliminates redundant `idx < len` / `len <= idx` checks in `B` before any modification of `idx`.
pub fn bce_pass(
    ops: &mut [Op],
    cfg: &Cfg,
    loops: &[NaturalLoop],
    fn_blocks: &[u32],
    fn_block_ops: &[u32],
    fn_start: usize,
) -> bool {
    if loops.is_empty() {
        return false;
    }
    let slots = SlotInfo::analyze(ops);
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
    let mut changed = false;

    for lp in loops {
        let hdr = &cfg.blocks[lp.header as usize];
        let term = ops[hdr.end - 1];
        // Identify proven `(idx, len, ty, guarded_bb)` from header terminator:
        // Case 1: `OP_JMP_ULT(idx, len, body)` -> inside `body` (when `body` has sole pred `header`), `idx < len`!
        // Case 2: `OP_JMP_ULE(len, idx, exit)` -> on fallthrough `header + 1` (sole pred `header`), `idx < len`!
        let guard = match term.code {
            OP_JMP_ULT if (term.flags & 7) == 0 && matches!(term.ty, TY_I32 | TY_I64) => {
                resolve_bid(term.d).filter(|&b| lp.contains(b as u32)).map(|b| (term.a, term.b, term.ty, b))
            }
            OP_JMP_ULE if (term.flags & 7) == 0 && matches!(term.ty, TY_I32 | TY_I64) => {
                let fall = lp.header as usize + 1;
                if fall < cfg.blocks.len() && lp.contains(fall as u32) {
                    Some((term.b, term.a, term.ty, fall))
                } else {
                    None
                }
            }
            _ => None,
        };
        let Some((idx_slot, len_slot, ty, guarded_bb)) = guard else {
            continue;
        };
        if slots.clean(idx_slot) == 0 || slots.clean(len_slot) == 0 {
            continue;
        }
        if cfg.blocks[guarded_bb].preds != [lp.header] {
            continue;
        }
        // Verify `len_slot` is never written inside the loop.
        let mut len_invariant = true;
        for &b in &lp.body {
            let bb = &cfg.blocks[b as usize];
            for op in &ops[bb.start..bb.end] {
                let (acc, n) = op_accesses(op);
                for a in &acc[..n] {
                    if !a.input && slot_of(op, a.field) == len_slot {
                        len_invariant = false;
                        break;
                    }
                }
            }
        }
        if !len_invariant {
            continue;
        }
        // Scan `guarded_bb` until `idx_slot` is modified; eliminate redundant `idx < len` / `len <= idx` checks!
        let gbb = &cfg.blocks[guarded_bb];
        for i in gbb.start..gbb.end {
            let op = ops[i];
            if op.ty == ty && (op.flags & 7) == 0 {
                if op.code == OP_JMP_ULT && op.a == idx_slot && op.b == len_slot {
                    // Always taken!
                    ops[i] = Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: op.d, b: 0 };
                    changed = true;
                    break;
                } else if op.code == OP_JMP_ULE && op.a == len_slot && op.b == idx_slot {
                    // Never taken (`len <= idx` is false when `idx < len`)!
                    ops[i] = NOP;
                    changed = true;
                    continue;
                } else if op.code == OP_ICMP_ULT && op.a == idx_slot && op.b == len_slot {
                    ops[i] = Op { code: OP_CONST, ty: TY_I8, flags: 0, d: op.d, a: 1, b: 0 };
                    changed = true;
                    continue;
                }
            }
            let (acc, n) = op_accesses(&op);
            if acc[..n].iter().any(|a| !a.input && slot_of(&op, a.field) == idx_slot) {
                break;
            }
        }
    }
    changed
}

/// 2× / 4× inner-loop unrolling (`-O3` / `-O4+`) for small pure single-block counted loops:
/// `i = 0; loop { body; i += 1; if i < N goto loop }` where `N` is a known constant divisible by `factor` (`4` or `2`).
pub fn unroll_inner_loops(
    ops: &[Op],
    fn_blocks: &[u32],
    fn_block_ops: &[u32],
    fn_start: usize,
    cfg: &Cfg,
    loops: &[NaturalLoop],
    max_factor: u8,
) -> Option<(Vec<Op>, Vec<u32>)> {
    if max_factor < 2 || loops.is_empty() || loops.len() > MAX_LOOPS_PER_FN {
        return None;
    }
    let slots = SlotInfo::analyze(ops);
    let len = ops.len();
    let resolve_bid = |bid: u32| -> Option<usize> {
        let idx = fn_blocks.binary_search(&bid).ok()?;
        let raw = *fn_block_ops.get(idx)? as usize;
        if raw <= fn_start || raw >= fn_start + len {
            return None;
        }
        let bb = cfg.op_bb[raw - fn_start];
        (bb != u32::MAX).then_some(bb as usize)
    };

    // Find eligible single-block counted loops `(bb_idx, factor)`.
    let mut plan: Vec<(usize, usize)> = Vec::new();
    for lp in loops {
        if lp.body.len() != 1 {
            continue;
        }
        let Some(pre) = lp.preheader else { continue };
        let h = lp.header as usize;
        let hbb = &cfg.blocks[h];
        let body_len = hbb.end - hbb.start;
        if body_len < 2 || body_len > 16 {
            continue;
        }
        let back = ops[hbb.end - 1];
        if !matches!(back.code, OP_JMP_ULT | OP_JMP_NE) || !matches!(back.ty, TY_I32 | TY_I64) {
            continue;
        }
        let Some(back_bid) = branch_target(&back) else { continue };
        if resolve_bid(back_bid) != Some(h) {
            continue;
        }
        let idx_slot = back.a;
        if slots.clean(idx_slot) == 0 {
            continue;
        }
        // Determine constant trip bound `N` (either immediate `sub == 1` or preheader `OP_CONST` in `back.b`).
        let pre_bb = &cfg.blocks[pre as usize];
        let mut init_zero = false;
        let mut bound_const: Option<u64> = ((back.flags & 7) == 1).then_some(back.b as u64);
        for &op in &ops[pre_bb.start..pre_bb.end] {
            if op.code == OP_CONST && op.d == idx_slot && op.ty == back.ty {
                init_zero = op.a == 0 && op.b == 0;
            } else if (back.flags & 7) == 0 && op.code == OP_CONST && op.d == back.b && op.ty == back.ty {
                bound_const = Some(op.a as u64 | ((op.b as u64) << 32));
            } else {
                // Any non-const write to `idx_slot` or `back.b` (or call/alias) invalidates preheader const facts.
                if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT | OP_COPYN | OP_MEMCPY) {
                    init_zero = false;
                    if (back.flags & 7) == 0 {
                        bound_const = None;
                    }
                    continue;
                }
                let (acc, n) = op_accesses(&op);
                for a in &acc[..n] {
                    if !a.input {
                        let w = slot_of(&op, a.field);
                        if w == idx_slot {
                            init_zero = false;
                        }
                        if (back.flags & 7) == 0 && w == back.b {
                            bound_const = None;
                        }
                    }
                }
            }
        }
        let Some(trip) = bound_const.filter(|&n| init_zero && n >= 4) else {
            continue;
        };
        // Body must contain zero calls/traps/inner branches and exactly ONE `idx = OP_ADDI(idx, 1)` update.
        let mut idx_updates = 0usize;
        let mut clean_body = true;
        for &op in &ops[hbb.start..hbb.end - 1] {
            if matches!(
                op.code,
                OP_CALL
                    | OP_CALLIND
                    | OP_CALLEXT
                    | OP_TRAP
                    | OP_BR
                    | OP_JMPNZ
                    | OP_JMPZ
                    | OP_JMP_EQ..=OP_JMP_SLE
                    | OP_BR_OVF
                    | OP_RET
                    | OP_RETI
                    | OP_INSN
                    | OP_RAW_A64
            ) {
                clean_body = false;
                break;
            }
            let (acc, n) = op_accesses(&op);
            if acc[..n].iter().any(|a| !a.input && slot_of(&op, a.field) == idx_slot) {
                if op.code == OP_ADDI && op.ty == back.ty && op.d == idx_slot && op.a == idx_slot && op.b == 1 {
                    idx_updates += 1;
                } else {
                    clean_body = false;
                    break;
                }
            }
            if (back.flags & 7) == 0 && acc[..n].iter().any(|a| !a.input && slot_of(&op, a.field) == back.b) {
                clean_body = false;
                break;
            }
        }
        if !clean_body || idx_updates != 1 {
            continue;
        }
        let factor = if max_factor >= 4 && trip % 4 == 0 && body_len <= 10 {
            4usize
        } else if trip % 2 == 0 {
            2usize
        } else {
            continue;
        };
        plan.push((h, factor));
    }

    if plan.is_empty() {
        return None;
    }

    let mut out = Vec::with_capacity(len + 64);
    let mut remap = vec![0u32; len + 1];
    out.push(ops[0]);
    let mut i = 1usize;
    while i < len {
        let bi = cfg.op_bb[i] as usize;
        if let Some(&(_, factor)) = plan.iter().find(|&&(h, _)| h == bi)
            && i == cfg.blocks[bi].start
        {
            let hbb = &cfg.blocks[bi];
            for k in hbb.start..hbb.end {
                remap[k] = out.len() as u32;
            }
            let body_slice = &ops[hbb.start..hbb.end - 1];
            let back_op = ops[hbb.end - 1];
            for _ in 0..factor {
                out.extend_from_slice(body_slice);
            }
            out.push(back_op);
            i = hbb.end;
            continue;
        }
        remap[i] = out.len() as u32;
        out.push(ops[i]);
        i += 1;
    }
    remap[len] = out.len() as u32;
    let mut new_bops = fn_block_ops.to_vec();
    for b in &mut new_bops {
        let raw = *b as usize;
        if raw >= fn_start && raw <= fn_start + len {
            *b = (fn_start + remap[raw - fn_start] as usize) as u32;
        }
    }
    Some((out, new_bops))
}
