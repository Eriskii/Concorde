//! L1-hot per-function basic-block IR peephole and single-use `FLAG_DEAD_D` (`0x8000`) stamping.
//!
//! - **Normal builds (`mark_dead_adjacent_fast`)**: stack-only (`<= 256` ops, `<= 2,048` B frame, zero heap
//!   allocations, 100% deterministic across shards) pass stamping `FLAG_DEAD_D = 0x8000` on any op writing a
//!   non-aliased single-width scalar slot whose sole read across the entire function is a single operand of the
//!   immediately following op (`ops[i + 1]`, same basic block), letting `concorde-codegen` elide BOTH `str` and `ldr`.
//! - **Standalone proc-macro host binaries (`optimize_fn`)**: full L1-hot intra-BB copy propagation, `OP_CONST` ->
//!   `OP_ADDI`/`OP_SUBI`/`OP_ANDI`/`OP_ORI` folding, function-wide backward DCE -> zero-word `OP_NOP`, and
//!   `FLAG_DEAD_D` stamping across all function sizes.

use crate::FxMap;
use concorde_codegen::ir::{ModuleBuf, Op};
use concorde_codegen::opcodes::*;

/// Bit 15 of `Op::flags`: `op.d` is a non-aliased single-width scalar slot whose sole read in the entire function is
/// a single input operand of `ops[i + 1]` (not a block head), so `concorde-codegen` may elide `op`'s trailing store
/// whenever `ops[i + 1]` consumes `op.d` from registers (`can_forward` / `forward_b_mov` / `can_forward_x9`).
pub const FLAG_DEAD_D: u16 = 0x8000;

const NOP: Op = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
const FAST_MAX_OPS: usize = 256;
const FAST_MAX_FRAME: usize = 2048;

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

/// Whether `op` writes a single scalar result (`<= 8` B) to `op.d` eligible for `FLAG_DEAD_D`.
#[inline]
fn op_writes_single_scalar_d(op: &Op) -> bool {
    if matches!(
        op.code,
        OP_NOP | OP_PROLOGUE | OP_PARAM | OP_PARAMF | OP_PARAMSTK | OP_ADDOVF_U..=OP_MULOVF_S | OP_ATOMIC_CAS
    ) {
        return false;
    }
    let (acc, n) = op_accesses(op);
    n > 0 && acc[0].field == 0 && !acc[0].input && acc[0].size <= 8 && acc[0].size.is_power_of_two()
}

/// Counts how many input slot operands of `op` read `slot`.
#[inline]
fn count_slot_reads(op: &Op, slot: u32) -> u32 {
    let (acc, n) = op_accesses(op);
    let mut c = 0u32;
    for a in &acc[..n] {
        if a.input && slot_of(op, a.field) == slot {
            c += 1;
        }
    }
    c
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

/// Poisons `[lo, hi)` plus any earlier/later overlapping slot head/continuations (`0xFE`) in `slot_sz`.
#[inline]
fn poison_range(slot_sz: &mut [u8], lo: usize, hi: usize) {
    if lo >= slot_sz.len() {
        return;
    }
    let mut s = lo;
    while s > 0 && slot_sz[s] == 0xFE {
        s -= 1;
    }
    let mut e = hi.min(slot_sz.len());
    while e < slot_sz.len() && slot_sz[e] == 0xFE {
        e += 1;
    }
    slot_sz[s..e].fill(0xFF);
}

/// Stack-only, zero-allocation `FLAG_DEAD_D` (`0x8000`) pass for normal builds (`<= 256` ops, `<= 2,048` B frame).
pub fn mark_dead_adjacent_fast(m: &mut ModuleBuf, fn_start: usize, first_blk: usize) {
    let fn_end = m.n_ops;
    let len = fn_end.saturating_sub(fn_start);
    if len <= 2 || len > FAST_MAX_OPS {
        return;
    }
    let blocks = &m.block_first_op.as_slice()[first_blk..m.n_blocks];
    let ops = &mut m.ops.as_mut_slice()[fn_start..fn_end];
    mark_dead_adjacent_fast_ops(ops, blocks, fn_start);
}

/// Pure slice implementation of the stack-only `FLAG_DEAD_D` pass (unit-testable without `MetalContext`).
pub(crate) fn mark_dead_adjacent_fast_ops(ops: &mut [Op], block_first_ops: &[u32], fn_start: usize) {
    let len = ops.len();
    if len <= 2 || len > FAST_MAX_OPS {
        return;
    }
    // `slot_sz`: 0 = untouched, 1/2/4/8 = clean single-width slot head, 0xFE = clean continuation byte, 0xFF = poisoned.
    let mut slot_sz = [0u8; FAST_MAX_FRAME];
    let mut reads = [0u8; FAST_MAX_FRAME];
    let mut is_head = [false; FAST_MAX_OPS];
    is_head[0] = true;
    for &b in block_first_ops {
        let bi = b as usize;
        if bi >= fn_start && bi < fn_start + len {
            is_head[bi - fn_start] = true;
        }
    }
    for i in 0..len {
        let op = &ops[i];
        if i + 1 < len && ends_bb(op.code) {
            is_head[i + 1] = true;
        }
        match op.code {
            OP_FRAMEADDR => {
                let lo = op.a as usize;
                poison_range(&mut slot_sz, lo, lo.saturating_add(16));
            }
            OP_COPYN => {
                let n = op.b.max(1) as usize;
                let d = op.d as usize;
                let a = op.a as usize;
                poison_range(&mut slot_sz, d, d.saturating_add(n));
                poison_range(&mut slot_sz, a, a.saturating_add(n));
            }
            _ => {}
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let off = slot_of(op, a.field) as usize;
            let sz = a.size as usize;
            if off.saturating_add(sz) > FAST_MAX_FRAME {
                return;
            }
            if sz <= 8 && sz.is_power_of_two() {
                let cur = slot_sz[off];
                if cur == sz as u8 {
                    // Exact same clean width as prior accesses.
                } else if cur == 0 && slot_sz[off + 1..off + sz].iter().all(|&b| b == 0) {
                    slot_sz[off] = sz as u8;
                    slot_sz[off + 1..off + sz].fill(0xFE);
                } else {
                    poison_range(&mut slot_sz, off, off + sz);
                }
            } else {
                poison_range(&mut slot_sz, off, off + sz);
            }
            if a.input {
                reads[off] = reads[off].saturating_add(1);
            }
        }
    }
    for i in 1..len - 1 {
        if is_head[i + 1] || !op_writes_single_scalar_d(&ops[i]) {
            continue;
        }
        let d = ops[i].d as usize;
        if d < FAST_MAX_FRAME && (1..=8).contains(&slot_sz[d]) && reads[d] == 1 && count_slot_reads(&ops[i + 1], ops[i].d) == 1
        {
            ops[i].flags |= FLAG_DEAD_D;
        }
    }
}

/// Runs the L1-hot basic-block peephole on the function spanning `fn_start..m.n_ops` with blocks `first_blk..m.n_blocks`.
pub fn optimize_fn(m: &mut ModuleBuf, fn_start: usize, first_blk: usize, mark_dead_d: bool) {
    let fn_end = m.n_ops;
    if fn_end <= fn_start + 2 {
        return;
    }
    let blocks = &m.block_first_op.as_slice()[first_blk..m.n_blocks];
    let ops = &mut m.ops.as_mut_slice()[fn_start..fn_end];
    optimize_ops(ops, blocks, fn_start, mark_dead_d);
}

/// Pure slice implementation (unit-testable without `MetalContext`).
pub(crate) fn optimize_ops(ops: &mut [Op], block_first_ops: &[u32], fn_start: usize, mark_dead_d: bool) {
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

    // 5. Stamp `FLAG_DEAD_D` (`0x8000`) on ops writing a clean scalar slot whose sole read is a single operand of `ops[i+1]`.
    if mark_dead_d {
        for i in 1..len - 1 {
            if is_head[i + 1] || !op_writes_single_scalar_d(&ops[i]) {
                continue;
            }
            let d = ops[i].d;
            if clean.contains_key(&d)
                && reads.get(&d).copied().unwrap_or(0) == 1
                && count_slot_reads(&ops[i + 1], d) == 1
            {
                ops[i].flags |= FLAG_DEAD_D;
            }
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
        optimize_ops(&mut ops, &[], 0, true);
        // Copy (op 2) and const (op 3) are DCE'd to OP_NOP; OP_ADD became OP_ADDI directly from slot 16 with FLAG_DEAD_D!
        assert_eq!(ops[2].code, OP_NOP);
        assert_eq!(ops[3].code, OP_NOP);
        assert_eq!(ops[4], Op { code: OP_ADDI, ty: TY_I64, flags: FLAG_DEAD_D, d: 40, a: 16, b: 7 });
        assert_eq!(ops[5], op(OP_RETI, TY_I64, 0, 40, 0));
    }

    #[test]
    fn peephole_preserves_frameaddr_escaped_slots() {
        // Slot 16 has its address taken (`OP_FRAMEADDR` escapes `[16..32)`), so `OP_CONST 16, 42` MUST NOT be DCE'd
        // or stamped DEAD_D; slots 32 and 40 (outside `[16..32)`) ARE single-use adjacent clean temps!
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_CONST, TY_I64, 16, 42, 0),
            op(OP_FRAMEADDR, TY_PTR, 32, 16, 0),
            op(OP_LOAD, TY_I64, 40, 32, 0),
            op(OP_RETI, TY_I64, 0, 40, 0),
        ];
        optimize_ops(&mut ops, &[], 0, true);
        assert_eq!(ops[1], op(OP_CONST, TY_I64, 16, 42, 0));
        assert_eq!(ops[2].flags & FLAG_DEAD_D, FLAG_DEAD_D);
        assert_eq!(ops[3].flags & FLAG_DEAD_D, FLAG_DEAD_D);
    }

    #[test]
    fn fast_dead_adjacent_marks_single_use_and_guards_aliases_blocks_and_double_reads() {
        // 1: param ptr(16), 2: param idx(24), 3: ptridx p(32) = 16, 24 -> 4: load v(40) = [p(32)]
        // 5: icmp_ult c(48) = v(40), idx(24) -> 6: jmpz c(48), blk0
        // 7 (block head!): add dbl(56) = idx(24), idx(24) -> 8: add bad(64) = dbl(56), dbl(56) (double read!)
        // 9: const rhs(72) = 9 -> 10: add out(80) = bad(64), rhs(72) -> 11: reti out(80)
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 96, 0),
            op(OP_PARAM, TY_PTR, 16, 0, 0),
            op(OP_PARAM, TY_I64, 24, 1, 0),
            op(OP_PTRIDX, TY_PTR, 32, 16, 24),
            op(OP_LOAD, TY_I64, 40, 32, 0),
            op(OP_ICMP_ULT, TY_I64, 48, 40, 24),
            op(OP_JMPZ, TY_I8, 0, 48, 0),
            op(OP_ADD, TY_I64, 56, 24, 24),
            op(OP_ADD, TY_I64, 64, 56, 56),
            op(OP_CONST, TY_I64, 72, 9, 0),
            op(OP_ADD, TY_I64, 80, 64, 72),
            op(OP_RETI, TY_I64, 0, 80, 0),
        ];
        mark_dead_adjacent_fast_ops(&mut ops, &[7], 0);
        assert_eq!(ops[3].flags & FLAG_DEAD_D, FLAG_DEAD_D, "OP_PTRIDX -> OP_LOAD single-use");
        assert_eq!(ops[4].flags & FLAG_DEAD_D, FLAG_DEAD_D, "OP_LOAD -> OP_ICMP_ULT single-use");
        assert_eq!(ops[5].flags & FLAG_DEAD_D, FLAG_DEAD_D, "OP_ICMP_ULT -> OP_JMPZ single-use");
        assert_eq!(ops[7].flags & FLAG_DEAD_D, 0, "dbl(56) read twice by ops[8] must NOT be stamped");
        assert_eq!(ops[8].flags & FLAG_DEAD_D, 0, "bad(64) read at ops[10] (not ops[9]) must NOT be stamped");
        assert_eq!(ops[9].flags & FLAG_DEAD_D, FLAG_DEAD_D, "OP_CONST -> OP_ADD S_B single-use");
        assert_eq!(ops[10].flags & FLAG_DEAD_D, FLAG_DEAD_D, "OP_ADD -> OP_RETI single-use");

        // Block head at `i + 1` blocks stamping even when read count is 1.
        let mut ops2 = vec![
            op(OP_PROLOGUE, TY_I64, 0, 32, 0),
            op(OP_CONST, TY_I64, 16, 5, 0),
            op(OP_RETI, TY_I64, 0, 16, 0),
        ];
        mark_dead_adjacent_fast_ops(&mut ops2, &[2], 0);
        assert_eq!(ops2[1].flags & FLAG_DEAD_D, 0, "block head at ops[2] must block FLAG_DEAD_D");

        // Overlapping `(16, 8)` and `(20, 4)` poisons both slots.
        let mut ops3 = vec![
            op(OP_PROLOGUE, TY_I64, 0, 32, 0),
            op(OP_CONST, TY_I64, 16, 5, 0),
            op(OP_RETI, TY_I32, 0, 20, 0),
        ];
        mark_dead_adjacent_fast_ops(&mut ops3, &[], 0);
        assert_eq!(ops3[1].flags & FLAG_DEAD_D, 0, "overlapping slot must be poisoned");
    }
}
