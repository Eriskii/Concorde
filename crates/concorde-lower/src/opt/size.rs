//! Size optimization passes (`-Os` / `-Oz`):
//! - Cold `OP_TRAP` block tail-merging (share a single canonical trap block per function).
//! - Canonical IR normalization (commutative operand sorting `a <= b` and identity cleanup)
//!   to maximize whole-program Identical Code Folding (`concorde_codegen::strip::fold_identical`).

use concorde_codegen::ir::Op;
use concorde_codegen::opcodes::*;

use super::cfg::{Cfg, branch_target_mut};

const NOP: Op = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };

/// Merges all pure `OP_NOP* + OP_TRAP` cold blocks in a function into a single canonical trap block,
/// retargeting every branch/overflow-branch targeting a duplicate trap block to the canonical block.
pub fn merge_trap_blocks(
    ops: &mut [Op],
    cfg: &Cfg,
    fn_blocks: &[u32],
    fn_block_ops: &[u32],
    fn_start: usize,
) -> bool {
    let mut trap_bbs: Vec<(usize, u32)> = Vec::new();
    for (bi, bb) in cfg.blocks.iter().enumerate() {
        if bb.is_lpad {
            continue;
        }
        let mut saw_trap = false;
        let mut pure_trap = true;
        for op in &ops[bb.start..bb.end] {
            if op.code == OP_NOP {
                continue;
            }
            if op.code == OP_TRAP && !saw_trap {
                saw_trap = true;
            } else {
                pure_trap = false;
                break;
            }
        }
        if pure_trap && saw_trap {
            // Find a global block id pointing at `bb.start`.
            if let Some(&bid) = fn_blocks
                .iter()
                .zip(fn_block_ops.iter())
                .find(|&(_, &raw)| (raw as usize) == fn_start + bb.start)
                .map(|(bid, _)| bid)
            {
                trap_bbs.push((bi, bid));
            }
        }
    }
    if trap_bbs.len() < 2 {
        return false;
    }
    let canon_bid = trap_bbs[0].1;
    let dup_bids: Vec<u32> = trap_bbs[1..].iter().map(|x| x.1).collect();
    let mut changed = false;

    for op in ops.iter_mut().skip(1) {
        if let Some(tref) = branch_target_mut(op)
            && dup_bids.contains(tref)
        {
            *tref = canon_bid;
            changed = true;
        }
    }
    if changed {
        for &(bi, _) in &trap_bbs[1..] {
            let bb = &cfg.blocks[bi];
            // Only erase duplicate trap block if nothing falls through into it.
            let has_fallthrough_pred = bi > 0
                && !matches!(
                    ops[cfg.blocks[bi - 1].end - 1].code,
                    OP_BR | OP_RET | OP_RETI | OP_TRAP | OP_TAILCALL | OP_TAILCALLIND
                );
            if !has_fallthrough_pred {
                ops[bb.start..bb.end].fill(NOP);
            }
        }
    }
    changed
}

/// Normalizes commutative binary operands (`a <= b`) and strips trivial identities (`+0`, `-0`, `|0`, `^0`, `copy x, x`)
/// so structurally identical functions produce identical IR for `fold_identical` ICF.
pub fn canonicalize_for_icf(ops: &mut [Op]) -> bool {
    let mut changed = false;
    for op in ops.iter_mut().skip(1) {
        match op.code {
            OP_ADD | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_FADD | OP_FMUL | OP_MULHU | OP_MULHS => {
                if op.a > op.b {
                    std::mem::swap(&mut op.a, &mut op.b);
                    changed = true;
                }
            }
            OP_ICMP_EQ | OP_ICMP_NE | OP_JMP_EQ | OP_JMP_NE if (op.flags & 7) == 0 => {
                if op.a > op.b {
                    std::mem::swap(&mut op.a, &mut op.b);
                    changed = true;
                }
            }
            OP_COPY if op.d == op.a => {
                *op = NOP;
                changed = true;
            }
            OP_ADDI | OP_SUBI | OP_ORI | OP_XORI | OP_SHLI | OP_LSHRI | OP_ASHRI if op.b == 0 => {
                *op = if op.d == op.a {
                    NOP
                } else {
                    Op { code: OP_COPY, ty: op.ty, flags: 0, d: op.d, a: op.a, b: 0 }
                };
                changed = true;
            }
            _ => {}
        }
    }
    changed
}
