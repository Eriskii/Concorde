//! L1-hot per-function basic-block IR peephole for standalone proc-macro host binaries (`Cx::is_pm_host`).
//!
//! Runs right before `FuncBuilder::finish` while `m.ops[fn_start..fn_end]` is hot in L1 cache, rewriting ops in place
//! (and replacing dead pure ops with zero-word `OP_NOP`, preserving every block/function/far-op index):
//! 1. Discovers strictly non-aliased scalar frame slots (disqualifying any slot touched by `OP_FRAMEADDR` `[a..a+16)`,
//!    `OP_COPYN`, `TY_I128`/pair ops, or any overlapping/mixed-width slot access).
//! 2. Intra-basic-block copy propagation (`OP_COPY(dst, src)` -> substitute `src` into subsequent reads with reach &
//!    alignment verification; self-copy -> `OP_NOP`).
//! 3. Intra-basic-block immediate folding (`OP_CONST` + `OP_ADD`/`OP_SUB`/`OP_AND`/`OP_OR` -> `OP_ADDI`/`OP_SUBI`/
//!    `OP_ANDI`/`OP_ORI`).
//! 4. Function-wide backward dead-store elimination of pure scalar defs with zero remaining reads -> `OP_NOP`.

use crate::FxMap;
use concorde_codegen::ir::{ModuleBuf, Op};
use concorde_codegen::opcodes::*;

const NOP: Op = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };

#[derive(Clone, Copy)]
struct Access {
    /// 0 = `op.d`, 1 = `op.a`, 2 = `op.b`.
    field: u8,
    size: u32,
    input: bool,
    lim: u32,
}

#[inline]
fn tsz(ty: u8) -> u32 {
    1u32 << TY_LOG2[(ty as usize).min(N_TY - 1)]
}

#[inline]
fn reach(size: u32) -> u32 {
    match size {
        1 => 4096,
        2 => 8192,
        4 => 16384,
        _ => 32768,
    }
}

/// Zero-allocation slot operand descriptor matching `concorde_codegen::far::operands` exactly.
fn op_accesses(op: &Op) -> ([Access; 3], usize) {
    let z = Access { field: 0, size: 0, input: true, lim: 0 };
    let mut out = [z; 3];
    let t = tsz(op.ty);
    let sub = (op.flags & 7) as u8;
    let i = |field, size| Access { field, size, input: true, lim: reach(size) };
    let o = |field, size| Access { field, size, input: false, lim: reach(size) };
    let pair = |field, size| Access { field, size, input: false, lim: 4096 };
    let n = match op.code {
        OP_CONST | OP_GLOBALADDR | OP_FUNCADDR | OP_FRAMEADDR | OP_TLSADDR | OP_PARAMADDR => {
            out[0] = o(0, if op.code == OP_CONST { t } else { 8 });
            1
        }
        OP_COPY | OP_TRUNC => {
            out[0] = o(0, t);
            out[1] = i(1, t);
            2
        }
        OP_LOAD | OP_ATOMIC_LOAD => {
            out[0] = o(0, t);
            out[1] = i(1, 8);
            2
        }
        OP_STORE | OP_ATOMIC_STORE => {
            out[0] = i(0, 8);
            out[1] = i(1, t);
            2
        }
        OP_MEMCPY => {
            out[0] = i(0, 8);
            out[1] = i(1, 8);
            2
        }
        OP_PTRIDX => {
            out[0] = o(0, 8);
            out[1] = i(1, 8);
            out[2] = i(2, 8);
            3
        }
        OP_ADD..=OP_SREM | OP_FADD..=OP_FDIV => {
            out[0] = o(0, t);
            out[1] = i(1, t);
            out[2] = i(2, t);
            3
        }
        OP_ADDI..=OP_ASHRI | OP_NEG | OP_NOT | OP_FNEG | OP_FSQRT => {
            out[0] = o(0, t);
            out[1] = i(1, t);
            2
        }
        OP_ZEXT | OP_SEXT | OP_SITOFP | OP_UITOFP => {
            out[0] = o(0, t);
            out[1] = i(1, tsz(sub));
            2
        }
        OP_FPTOSI | OP_FPTOUI => {
            out[0] = o(0, t);
            out[1] = i(1, if sub == 0 { 4 } else { 8 });
            2
        }
        OP_FPEXT => {
            out[0] = o(0, 8);
            out[1] = i(1, 4);
            2
        }
        OP_FPTRUNC => {
            out[0] = o(0, 4);
            out[1] = i(1, 8);
            2
        }
        OP_ADDOVF_U..=OP_MULOVF_S => {
            out[0] = pair(0, t + 1);
            out[1] = i(1, t);
            out[2] = i(2, t);
            3
        }
        OP_ICMP_EQ..=OP_ICMP_SLE | OP_FCMP_EQ..=OP_FCMP_GE => {
            out[0] = o(0, 1);
            out[1] = i(1, t);
            out[2] = i(2, t);
            3
        }
        OP_JMPNZ | OP_JMPZ => {
            out[0] = i(1, 1);
            1
        }
        OP_JMP_EQ..=OP_JMP_SLE => {
            out[0] = i(1, t);
            out[1] = i(2, t);
            2
        }
        OP_RETI => {
            out[0] = i(1, t);
            1
        }
        OP_PARAM | OP_PARAMF | OP_PARAMSTK | OP_RETVAL | OP_RETVALF => {
            out[0] = o(0, t);
            1
        }
        OP_ARG | OP_ARGS | OP_ARGF | OP_ARGSTK => {
            out[0] = i(1, t);
            1
        }
        OP_CALLIND | OP_TAILCALLIND | OP_VLD | OP_ZLD => {
            out[0] = i(1, 8);
            1
        }
        OP_VST | OP_ZST => {
            out[0] = i(0, 8);
            1
        }
        OP_ATOMIC_XCHG | OP_FETCH_ADD..=OP_FETCH_NAND => {
            out[0] = o(0, t);
            out[1] = i(1, 8);
            out[2] = i(2, t);
            3
        }
        OP_ATOMIC_CAS => {
            out[0] = pair(0, t + 1);
            out[1] = i(1, 8);
            out[2] = Access { field: 2, size: 2 * t, input: true, lim: 4096 };
            3
        }
        _ => 0,
    };
    (out, n)
}

#[inline]
fn slot_of(op: &Op, field: u8) -> u32 {
    match field {
        0 => op.d,
        1 => op.a,
        _ => op.b,
    }
}

#[inline]
fn slot_mut(op: &mut Op, field: u8) -> &mut u32 {
    match field {
        0 => &mut op.d,
        1 => &mut op.a,
        _ => &mut op.b,
    }
}

/// Pure side-effect-free ops writing `op.d` with zero global/func/import/memory/trap effects (safe to DCE into `OP_NOP`
/// when `op.d` is a clean non-aliased scalar slot with 0 remaining reads).
#[inline]
fn is_pure_scalar_def(op: &Op) -> bool {
    op.ty != TY_I128
        && matches!(
            op.code,
            OP_CONST
                | OP_COPY
                | OP_TRUNC
                | OP_ZEXT
                | OP_SEXT
                | OP_NEG
                | OP_NOT
                | OP_ADD
                | OP_SUB
                | OP_MUL
                | OP_AND
                | OP_OR
                | OP_XOR
                | OP_SHL
                | OP_LSHR
                | OP_ASHR
                | OP_ADDI..=OP_ASHRI
                | OP_ICMP_EQ..=OP_ICMP_SLE
                | OP_FADD..=OP_FSQRT
                | OP_FCMP_EQ..=OP_FCMP_GE
                | OP_SITOFP..=OP_FPTRUNC
                | OP_PTRIDX
        )
}

#[inline]
fn ends_bb(code: u8) -> bool {
    matches!(
        code,
        OP_BR
            | OP_JMPNZ
            | OP_JMPZ
            | OP_JMP_EQ..=OP_JMP_SLE
            | OP_RET
            | OP_RETI
            | OP_TRAP
            | OP_CALL
            | OP_CALLIND
            | OP_CALLEXT
            | OP_TAILCALL
            | OP_TAILCALLIND
    )
}

/// Runs the L1-hot basic-block peephole on the function spanning `fn_start..m.n_ops` with blocks `first_blk..m.n_blocks`.
pub fn optimize_fn(m: &mut ModuleBuf, fn_start: usize, first_blk: usize) {
    let fn_end = m.n_ops;
    if fn_end <= fn_start + 2 {
        return;
    }
    let blocks = &m.block_first_op.as_slice()[first_blk..m.n_blocks];
    let ops = &mut m.ops.as_mut_slice()[fn_start..fn_end];
    optimize_ops(ops, blocks, fn_start);
}

/// Pure slice implementation (unit-testable without `MetalContext`).
pub(crate) fn optimize_ops(ops: &mut [Op], block_first_ops: &[u32], fn_start: usize) {
    let len = ops.len();
    if len <= 2 {
        return;
    }
    // 1. Collect all accessed slot intervals `(off, size)` and escaped ranges (`OP_FRAMEADDR`, `OP_COPYN`).
    let mut intervals: Vec<(u32, u32)> = Vec::with_capacity(len);
    let mut escaped: Vec<(u32, u32)> = Vec::new();
    for op in ops.iter() {
        match op.code {
            OP_FRAMEADDR => {
                // `Base::Fr` objects are <= 16 B (`place.rs:60`); conservatively mark `[a, a+16)` escaped.
                escaped.push((op.a, op.a.saturating_add(16)));
            }
            OP_COPYN => {
                escaped.push((op.d, op.d.saturating_add(op.b.max(1))));
                escaped.push((op.a, op.a.saturating_add(op.b.max(1))));
            }
            _ => {}
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            intervals.push((slot_of(op, a.field), a.size));
        }
    }
    intervals.sort_unstable();
    intervals.dedup();
    escaped.sort_unstable();
    // Merge escaped intervals for O(log E) binary search.
    let mut esc_merged: Vec<(u32, u32)> = Vec::with_capacity(escaped.len());
    for (lo, hi) in escaped {
        if let Some(last) = esc_merged.last_mut()
            && lo <= last.1
        {
            last.1 = last.1.max(hi);
        } else {
            esc_merged.push((lo, hi));
        }
    }
    let is_escaped = |lo: u32, hi: u32| -> bool {
        let i = esc_merged.partition_point(|&(_, e_hi)| e_hi <= lo);
        esc_merged.get(i).is_some_and(|&(e_lo, _)| e_lo < hi)
    };
    // Build the exact map of clean (single-width, non-overlapping, non-escaped, <= 8 B) scalar slots: `off -> size`.
    let mut clean: FxMap<u32, u32> = FxMap::default();
    let mut prev_hi = 0u32;
    let mut prev_off = u32::MAX;
    for &(off, sz) in &intervals {
        let hi = off.saturating_add(sz);
        let overlap_prev = prev_off != u32::MAX && off < prev_hi;
        if overlap_prev {
            clean.remove(&prev_off);
        }
        if !overlap_prev && sz <= 8 && sz.is_power_of_two() && !is_escaped(off, hi) {
            clean.insert(off, sz);
        }
        if hi >= prev_hi {
            prev_hi = hi;
            prev_off = off;
        }
    }
    if clean.is_empty() {
        return;
    }

    // 2. Mark basic-block heads.
    let mut is_head = vec![false; len];
    is_head[0] = true;
    for &b in block_first_ops {
        let bi = b as usize;
        if bi >= fn_start && bi < fn_start + len {
            is_head[bi - fn_start] = true;
        }
    }
    for i in 0..len.saturating_sub(1) {
        if ends_bb(ops[i].code) {
            is_head[i + 1] = true;
        }
    }

    // 3. Forward pass: intra-BB copy propagation + `OP_CONST` -> `OP_ADDI`/`OP_SUBI`/`OP_ANDI`/`OP_ORI` folding.
    let mut copy_of: FxMap<u32, (u32, u32)> = FxMap::default(); // dst -> (src, size)
    let mut const_of: FxMap<u32, (u64, u32)> = FxMap::default(); // dst -> (val, size)
    for i in 1..len {
        if is_head[i] {
            copy_of.clear();
            const_of.clear();
        }
        let op = &mut ops[i];
        if op.code == OP_NOP {
            continue;
        }
        // Rewrite read operands through `copy_of`.
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            if a.input {
                let s = slot_of(op, a.field);
                if let Some(&(src, csz)) = copy_of.get(&s)
                    && csz == a.size
                    && src.is_multiple_of(a.size)
                    && src + a.size <= a.lim
                {
                    *slot_mut(op, a.field) = src;
                }
            }
        }
        // Self-copy collapses immediately to `OP_NOP`.
        if op.code == OP_COPY && op.d == op.a {
            *op = NOP;
            continue;
        }
        // Fold `OP_CONST` + `OP_ADD`/`OP_SUB`/`OP_AND`/`OP_OR` into immediate forms (`TY_I8..=TY_I64`).
        if matches!(op.ty, TY_I8..=TY_I64) {
            let sz = tsz(op.ty);
            match op.code {
                OP_ADD => {
                    if let Some(&(v, csz)) = const_of.get(&op.b)
                        && csz == sz
                        && v <= u32::MAX as u64
                    {
                        *op = Op { code: OP_ADDI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v as u32 };
                    } else if let Some(&(v, csz)) = const_of.get(&op.a)
                        && csz == sz
                        && v <= u32::MAX as u64
                    {
                        *op = Op { code: OP_ADDI, ty: op.ty, flags: 0, d: op.d, a: op.b, b: v as u32 };
                    }
                }
                OP_SUB => {
                    if let Some(&(v, csz)) = const_of.get(&op.b)
                        && csz == sz
                        && v <= u32::MAX as u64
                    {
                        *op = Op { code: OP_SUBI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v as u32 };
                    }
                }
                OP_AND => {
                    if let Some(&(v, csz)) = const_of.get(&op.b)
                        && csz == sz
                        && v < 65536
                    {
                        *op = Op { code: OP_ANDI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v as u32 };
                    } else if let Some(&(v, csz)) = const_of.get(&op.a)
                        && csz == sz
                        && v < 65536
                    {
                        *op = Op { code: OP_ANDI, ty: op.ty, flags: 0, d: op.d, a: op.b, b: v as u32 };
                    }
                }
                OP_OR => {
                    if let Some(&(v, csz)) = const_of.get(&op.b)
                        && csz == sz
                        && v < 65536
                    {
                        *op = Op { code: OP_ORI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v as u32 };
                    } else if let Some(&(v, csz)) = const_of.get(&op.a)
                        && csz == sz
                        && v < 65536
                    {
                        *op = Op { code: OP_ORI, ty: op.ty, flags: 0, d: op.d, a: op.b, b: v as u32 };
                    }
                }
                _ => {}
            }
        }
        // Invalidate overwritten slots.
        let (acc2, n2) = op_accesses(op);
        for a in &acc2[..n2] {
            if !a.input {
                let w = slot_of(op, a.field);
                copy_of.remove(&w);
                const_of.remove(&w);
                copy_of.retain(|_, &mut (src, _)| src != w);
            }
        }
        // Record new intra-BB copy / constant facts on clean scalar slots.
        if op.code == OP_COPY && op.d != op.a && let Some(&dsz) = clean.get(&op.d) && clean.get(&op.a) == Some(&dsz) {
            copy_of.insert(op.d, (op.a, dsz));
            if let Some(&(v, csz)) = const_of.get(&op.a)
                && csz == dsz
            {
                const_of.insert(op.d, (v, dsz));
            }
        } else if op.code == OP_CONST && matches!(op.ty, TY_I8..=TY_I64) && let Some(&dsz) = clean.get(&op.d) {
            let v = op.a as u64 | ((op.b as u64) << 32);
            const_of.insert(op.d, (v, dsz));
        }
    }

    // 4. Function-wide backward DCE of pure defs writing to clean scalar slots with 0 remaining reads.
    let mut reads: FxMap<u32, u32> = FxMap::default();
    for op in ops.iter().skip(1) {
        if op.code == OP_NOP {
            continue;
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            if a.input {
                *reads.entry(slot_of(op, a.field)).or_insert(0) += 1;
            }
        }
    }
    for i in (1..len).rev() {
        let op = ops[i];
        if !is_pure_scalar_def(&op) || !clean.contains_key(&op.d) {
            continue;
        }
        if reads.get(&op.d).copied().unwrap_or(0) == 0 {
            let (acc, n) = op_accesses(&op);
            for a in &acc[..n] {
                if a.input
                    && let Some(c) = reads.get_mut(&slot_of(&op, a.field))
                {
                    *c = c.saturating_sub(1);
                }
            }
            ops[i] = NOP;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(code: u8, ty: u8, d: u32, a: u32, b: u32) -> Op {
        Op { code, ty, flags: 0, d, a, b }
    }

    #[test]
    fn peephole_propagates_copies_folds_addi_and_dces_dead_temps() {
        // Prologue; param -> s0(16); s1(24) = copy s0; c(32) = const 7; s2(40) = add s1, c; ret s2
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_PARAM, TY_I64, 16, 0, 0),
            op(OP_COPY, TY_I64, 24, 16, 0),
            op(OP_CONST, TY_I64, 32, 7, 0),
            op(OP_ADD, TY_I64, 40, 24, 32),
            op(OP_RETI, TY_I64, 0, 40, 0),
        ];
        optimize_ops(&mut ops, &[], 0);
        // Copy (op 2) and const (op 3) are DCE'd to OP_NOP; OP_ADD became OP_ADDI directly from slot 16!
        assert_eq!(ops[2].code, OP_NOP);
        assert_eq!(ops[3].code, OP_NOP);
        assert_eq!(ops[4], op(OP_ADDI, TY_I64, 40, 16, 7));
        assert_eq!(ops[5], op(OP_RETI, TY_I64, 0, 40, 0));
    }

    #[test]
    fn peephole_preserves_frameaddr_escaped_slots() {
        // Slot 16 has its address taken (`OP_FRAMEADDR`), so `OP_CONST 16, 42` MUST NOT be DCE'd.
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_CONST, TY_I64, 16, 42, 0),
            op(OP_FRAMEADDR, TY_PTR, 24, 16, 0),
            op(OP_LOAD, TY_I64, 32, 24, 0),
            op(OP_RETI, TY_I64, 0, 32, 0),
        ];
        optimize_ops(&mut ops, &[], 0);
        assert_eq!(ops[1], op(OP_CONST, TY_I64, 16, 42, 0));
    }
}
