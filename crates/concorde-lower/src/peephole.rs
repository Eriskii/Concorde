//! Zero-allocation epoch-stamped per-function basic-block IR peephole, `OP_NOP` compaction, destination copy
//! coalescing, single-use `FLAG_DEAD_D` (`0x8000`) stamping, and 4-register (`x12..x15`) basic-block register caching.
//!
//! Runs on ALL non-`ceval`, non-coro, non-colouring functions without far-slot legalization (`Fx::finish`), capped at
//! `NORMAL_MAX_OPS` (`4,096` ops) on normal builds and unlimited on standalone proc-macro hosts (`is_pm_host`).
//!
//! Passes (100% deterministic across shard counts, reusing `Cx::peephole` `Scratch` with zero per-function heap
//! allocations):
//! - **Pass A**: Clean non-aliased single-width (`1, 2, 4, 8` B) scalar slot detection (`OP_FRAMEADDR`, `OP_COPYN`,
//!   overlapping widths -> poisoned) and basic-block head marking.
//! - **Pass B**: Intra-BB copy propagation and `OP_CONST` -> `OP_ADDI`/`OP_SUBI`/`OP_ANDI`/`OP_ORI` immediate folding.
//! - **Pass C**: Function-wide backward pure-scalar DCE (`reads == 0 -> OP_NOP`) + intra-BB destination copy coalescing
//!   (`t = expr; dst = copy t` -> `dst = expr`).
//! - **Pass D**: In-place `OP_NOP` compaction + `block_first_op` remapping (restoring 100% adjacency for codegen
//!   store-to-load forwarding and shrinking `ModuleBuf::n_ops` & `bound_words`).
//! - **Pass E**: Adjacent single-use `FLAG_DEAD_D` (`0x8000`) stamping.
//! - **Pass F**: Intra-BB 4-register (`x12..x15` / `w12..w15`) caching (`FLAG_CA_SHIFT`, `FLAG_CB_SHIFT`,
//!   `FLAG_FD_SHIFT`, and pinned `FLAG_REG_ONLY_D` when every read of a slot is satisfied from its cached register).

use concorde_codegen::ir::{ModuleBuf, Op, op_bound};
use concorde_codegen::opcodes::*;

const NOP: Op = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
/// Maximum function op count optimized on normal builds (proc-macro host builds have no cap).
const NORMAL_MAX_OPS: usize = 4096;
/// Direct scalar slots always live below 32 KiB (`reach(8) == 32768`); higher offsets belong to `Far`/`Huge` objects.
const MAX_SLOT_TABLE: usize = 32768;

/// Reusable per-shard scratch buffers for `optimize_fn` (zero per-function heap allocations).
#[derive(Default)]
pub struct Scratch {
    /// Current per-function generation for `slot_epoch`.
    epoch: u32,
    /// Per frame byte offset (`0..cap`): `slot_epoch[off] == epoch` means byte `off` was touched in this function.
    slot_epoch: Vec<u32>,
    /// `0` untouched, `1`/`2`/`4`/`8` clean single-width slot head, `0xFE` clean continuation byte, `0xFF` poisoned.
    slot_sz: Vec<u8>,
    /// Per clean slot head: function-wide read and write counts (zeroed on touch in Pass A).
    reads: Vec<u32>,
    writes: Vec<u32>,
    /// Current intra-BB generation for `copy_epoch` / `const_epoch` (O(1) reset per basic block).
    bb_epoch: u32,
    copy_epoch: Vec<u32>,
    copy_src: Vec<u32>,
    const_epoch: Vec<u32>,
    const_val: Vec<u64>,
    /// Active copy-prop destination slots in the current basic block (for O(active) invalidation on writes).
    copy_active: Vec<u32>,
    /// Per-op basic-block head marker (`0..len`).
    is_head: Vec<bool>,
    /// Compaction index map (`0..=len`) for remapping `block_first_op`.
    remap: Vec<u32>,
}

impl Scratch {
    fn begin_fn(&mut self, max_off: usize, len: usize) {
        if self.slot_epoch.len() < max_off {
            let cap = max_off.next_power_of_two().min(MAX_SLOT_TABLE);
            self.slot_epoch.resize(cap, 0);
            self.slot_sz.resize(cap, 0);
            self.reads.resize(cap, 0);
            self.writes.resize(cap, 0);
            self.copy_epoch.resize(cap, 0);
            self.copy_src.resize(cap, 0);
            self.const_epoch.resize(cap, 0);
            self.const_val.resize(cap, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.slot_epoch.fill(0);
            self.epoch = 1;
        }
        self.is_head.clear();
        self.is_head.resize(len, false);
        self.copy_active.clear();
    }

    #[inline]
    fn begin_bb(&mut self) {
        self.bb_epoch = self.bb_epoch.wrapping_add(1);
        if self.bb_epoch == 0 {
            self.copy_epoch.fill(0);
            self.const_epoch.fill(0);
            self.bb_epoch = 1;
        }
        self.copy_active.clear();
    }

    #[inline]
    fn touch(&mut self, off: usize) {
        if self.slot_epoch[off] != self.epoch {
            self.slot_epoch[off] = self.epoch;
            self.slot_sz[off] = 0;
            self.reads[off] = 0;
            self.writes[off] = 0;
        }
    }

    #[inline]
    fn clean_size(&self, off: u32, max_off: usize) -> u8 {
        let i = off as usize;
        if i < max_off && self.slot_epoch[i] == self.epoch {
            let sz = self.slot_sz[i];
            if (1..=8).contains(&sz) { sz } else { 0 }
        } else {
            0
        }
    }

    #[inline]
    fn poison_range(&mut self, lo: usize, hi: usize, max_off: usize) {
        if lo >= max_off {
            return;
        }
        let ep = self.epoch;
        let mut s = lo;
        while s > 0 && self.slot_epoch[s] == ep && self.slot_sz[s] == 0xFE {
            s -= 1;
        }
        let mut e = hi.min(max_off);
        while e < max_off && self.slot_epoch[e] == ep && self.slot_sz[e] == 0xFE {
            e += 1;
        }
        for k in s..e {
            self.slot_epoch[k] = ep;
            self.slot_sz[k] = 0xFF;
            self.reads[k] = 0;
            self.writes[k] = 0;
        }
    }
}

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

/// Whether `op` writes a single scalar result (`<= 8` B) to `op.d` eligible for `FLAG_DEAD_D` and destination copy
/// coalescing.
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

/// Coalesces intra-BB `t = expr; dst = copy t` (clean single-read `t`) into `dst = expr; NOP`.
fn coalesce_dest_copies(sc: &mut Scratch, ops: &mut [Op], max_off: usize) {
    let len = ops.len();
    for i in 1..len {
        if ops[i].code == OP_NOP || ends_bb(ops[i].code) || !op_writes_single_scalar_d(&ops[i]) {
            continue;
        }
        let d1 = ops[i].d;
        let d1_sz = sc.clean_size(d1, max_off);
        if d1_sz == 0 || sc.reads[d1 as usize] != 1 {
            continue;
        }
        // Find the next non-NOP op in the SAME basic block (never cross a block head, even on a DCE'd NOP).
        let mut next = None;
        for j in (i + 1)..len {
            if sc.is_head[j] {
                break;
            }
            if ops[j].code != OP_NOP {
                next = Some(j);
                break;
            }
        }
        let Some(j) = next else { continue };
        if ops[j].code != OP_COPY || ops[j].a != d1 || ops[j].d == d1 {
            continue;
        }
        let (acc, _) = op_accesses(&ops[i]);
        let d2 = ops[j].d;
        if acc[0].size != d1_sz as u32
            || acc[0].size != tsz(ops[j].ty)
            || !d2.is_multiple_of(acc[0].size)
            || d2.saturating_add(acc[0].size) > acc[0].lim
        {
            continue;
        }
        ops[i].d = d2;
        ops[j] = NOP;
        sc.reads[d1 as usize] = 0;
        sc.writes[d1 as usize] = sc.writes[d1 as usize].saturating_sub(1);
        if ops[i].code == OP_COPY && ops[i].d == ops[i].a {
            ops[i] = NOP;
            let d2i = d2 as usize;
            if d2i < max_off {
                sc.reads[d2i] = sc.reads[d2i].saturating_sub(1);
                sc.writes[d2i] = sc.writes[d2i].saturating_sub(1);
            }
        }
    }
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

#[inline]
fn int_kind_1_4(ty: u8) -> u8 {
    match ty {
        TY_I8 => 1,
        TY_I16 => 2,
        TY_I32 => 3,
        TY_I64 | TY_PTR => 4,
        _ => 0,
    }
}

/// Exact GPR producer kind (`1` byte-clean `w0`, `2` half-clean `w0`, `3` zero-ext `w0`, `4` `x0`, `0` ineligible),
/// matching `concorde_codegen::cpu::tables::Tables::op_prod_kind` on integer/pointer ops (`x12..x15` cache).
#[inline]
fn gpr_prod_kind(op: &Op) -> u8 {
    match op.code {
        OP_CONST | OP_COPY | OP_LOAD | OP_TRUNC => int_kind_1_4(op.ty),
        // Guard `OP_FRAMEADDR` with `a >= 1 << 24` because `FuncBuilder::finish` rewrites `op.flags = 1` on those.
        OP_FRAMEADDR => {
            if op.a < (1 << 24) { 4 } else { 0 }
        }
        OP_GLOBALADDR | OP_FUNCADDR | OP_PARAMADDR | OP_PTRIDX => 4,
        OP_ZEXT => match op.ty {
            TY_I16 => 2,
            TY_I32 => 3,
            TY_I64 => 4,
            _ => 0,
        },
        // `OP_SEXT` uses `ldrs* x0`, `OP_NOT` uses 64-bit `orn x0`: only `TY_I64` produces clean `prod == 4`.
        OP_SEXT | OP_NOT => {
            if op.ty == TY_I64 { 4 } else { 0 }
        }
        OP_ICMP_EQ..=OP_ICMP_SLE | OP_FCMP_EQ..=OP_FCMP_GE => 1,
        OP_ADD..=OP_SREM | OP_ADDI..=OP_ASHRI | OP_NEG => match op.ty {
            TY_I32 => 3,
            TY_I64 => 4,
            _ => 0,
        },
        OP_PARAM if (op.flags & 7) == 0 => {
            if matches!(op.ty, TY_I64 | TY_PTR) { 4 } else { 0 }
        }
        OP_RETVAL => {
            if matches!(op.ty, TY_I64 | TY_PTR) { 4 } else { 0 }
        }
        _ => 0,
    }
}

/// Exact GPR `FLAG_CA_SHIFT` consumer kind (`1..=4` for `op.a`, `0` ineligible), matching
/// `concorde_codegen::cpu::tables::Tables::cache_replacements` and `cg_prelude.metal`.
#[inline]
fn gpr_cons_a_kind(op: &Op) -> u8 {
    match op.code {
        OP_COPY | OP_TRUNC | OP_RETI | OP_ARG | OP_STORE => int_kind_1_4(op.ty),
        OP_ZEXT => match (op.flags & 7) as u8 {
            TY_I8 => 1,
            TY_I16 => 2,
            TY_I32 => 3,
            _ => 0,
        },
        OP_LOAD | OP_ATOMIC_LOAD | OP_PTRIDX => 4,
        OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_LSHR | OP_UDIV | OP_UREM | OP_ADDI
        | OP_SUBI | OP_ANDI | OP_ORI | OP_SHLI | OP_LSHRI | OP_NEG | OP_NOT | OP_ICMP_EQ | OP_ICMP_NE | OP_ICMP_ULT
        | OP_ICMP_ULE | OP_JMP_EQ | OP_JMP_NE | OP_JMP_ULT | OP_JMP_ULE => int_kind_1_4(op.ty),
        // Signed narrow ops use `ldrsb`/`ldrsh` (`cons == 0`); 32/64-bit use unsigned `ldr w0`/`x0`.
        OP_SDIV | OP_SREM | OP_ASHR | OP_ASHRI | OP_ICMP_SLT | OP_ICMP_SLE | OP_JMP_SLT | OP_JMP_SLE => match op.ty {
            TY_I32 => 3,
            TY_I64 => 4,
            _ => 0,
        },
        OP_JMPNZ | OP_JMPZ => 1,
        _ => 0,
    }
}

/// Exact GPR `FLAG_CB_SHIFT` consumer `(kind, field)` (`field == 2` for `op.b`, `field == 0` for `OP_STORE` /
/// `OP_ATOMIC_STORE` pointer `op.d`, `(0, 0)` ineligible), matching `Tables::cache_replacements`.
#[inline]
fn gpr_cons_b_kind(op: &Op) -> (u8, u8) {
    match op.code {
        OP_STORE => (4, 0),
        OP_ATOMIC_STORE if op.ty != TY_I128 => (4, 0),
        OP_PTRIDX => (4, 2),
        OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_LSHR | OP_UDIV | OP_UREM | OP_ICMP_EQ
        | OP_ICMP_NE | OP_ICMP_ULT | OP_ICMP_ULE | OP_JMP_EQ | OP_JMP_NE | OP_JMP_ULT | OP_JMP_ULE => {
            let k = int_kind_1_4(op.ty);
            if k != 0 { (k, 2) } else { (0, 0) }
        }
        OP_SDIV | OP_SREM | OP_ASHR | OP_ICMP_SLT | OP_ICMP_SLE | OP_JMP_SLT | OP_JMP_SLE => match op.ty {
            TY_I32 => (3, 2),
            TY_I64 => (4, 2),
            _ => (0, 0),
        },
        _ => (0, 0),
    }
}

/// Runs Passes A–F on the function spanning `fn_start..m.n_ops` with blocks `first_blk..m.n_blocks`, compacting
/// `OP_NOP`s in-place and keeping `m.n_ops`, `m.block_first_op`, and `m.bound_words` exact.
pub fn optimize_fn(sc: &mut Scratch, m: &mut ModuleBuf, fn_start: usize, first_blk: usize, unlimited: bool) {
    let fn_end = m.n_ops;
    let len = fn_end.saturating_sub(fn_start);
    if len <= 2 || (!unlimited && len > NORMAL_MAX_OPS) {
        return;
    }
    let old_bound: u64 = m.ops.as_slice()[fn_start..fn_end].iter().map(|o| op_bound(o) as u64).sum();
    let n_blocks = m.n_blocks;
    let ops = &mut m.ops.as_mut_slice()[fn_start..fn_end];
    let blocks = &mut m.block_first_op.as_mut_slice()[first_blk..n_blocks];
    let new_len = optimize_ops(sc, ops, blocks, fn_start, unlimited);
    m.n_ops = fn_start + new_len;
    let new_bound: u64 = m.ops.as_slice()[fn_start..fn_start + new_len].iter().map(|o| op_bound(o) as u64).sum();
    m.bound_words = m.bound_words - old_bound + new_bound;
}

/// Pure slice implementation of Passes A–F (unit-testable without `MetalContext`); returns compacted `new_len`.
pub(crate) fn optimize_ops(
    sc: &mut Scratch,
    ops: &mut [Op],
    block_first_ops: &mut [u32],
    fn_start: usize,
    unlimited: bool,
) -> usize {
    let len = ops.len();
    if len <= 2 || (!unlimited && len > NORMAL_MAX_OPS) {
        return len;
    }

    // --- Pass A: Find direct scalar slot ceiling, mark BB heads, classify clean vs poisoned slots ---
    let mut max_off = 0usize;
    for op in ops.iter() {
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let off = slot_of(op, a.field) as usize;
            if off < MAX_SLOT_TABLE {
                max_off = max_off.max(off.saturating_add(a.size as usize).min(MAX_SLOT_TABLE));
            }
        }
    }
    if max_off == 0 {
        return len;
    }
    sc.begin_fn(max_off, len);
    sc.is_head[0] = true;
    for &b in block_first_ops.iter() {
        let bi = b as usize;
        if bi >= fn_start && bi < fn_start + len {
            sc.is_head[bi - fn_start] = true;
        }
    }
    let ep = sc.epoch;
    for (i, op) in ops.iter().enumerate() {
        if i + 1 < len && ends_bb(op.code) {
            sc.is_head[i + 1] = true;
        }
        match op.code {
            OP_FRAMEADDR => {
                // `Base::Fr` objects are <= 16 B (`place.rs`); conservatively poison `[a, a+16)`.
                let lo = op.a as usize;
                sc.poison_range(lo, lo.saturating_add(16), max_off);
            }
            OP_COPYN => {
                let n = op.b.max(1) as usize;
                let d = op.d as usize;
                let a = op.a as usize;
                sc.poison_range(d, d.saturating_add(n), max_off);
                sc.poison_range(a, a.saturating_add(n), max_off);
            }
            _ => {}
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let off = slot_of(op, a.field) as usize;
            let sz = a.size as usize;
            if off >= max_off {
                continue;
            }
            if off.saturating_add(sz) > max_off || sz > 8 || !sz.is_power_of_two() {
                sc.poison_range(off, off.saturating_add(sz), max_off);
                continue;
            }
            sc.touch(off);
            let cur = sc.slot_sz[off];
            if cur == sz as u8 {
                // Exact same clean width as prior accesses.
            } else if cur == 0 && (off + 1..off + sz).all(|k| sc.slot_epoch[k] != ep || sc.slot_sz[k] == 0) {
                sc.slot_sz[off] = sz as u8;
                for k in off + 1..off + sz {
                    sc.slot_epoch[k] = ep;
                    sc.slot_sz[k] = 0xFE;
                    sc.reads[k] = 0;
                    sc.writes[k] = 0;
                }
            } else {
                sc.poison_range(off, off + sz, max_off);
            }
            if a.input {
                sc.reads[off] = sc.reads[off].saturating_add(1);
            }
        }
    }
    // Pre-copy-prop destination coalescing so loop updates (`tmp = addi i, 1; i = copy tmp; cmp i, n`) coalesce
    // directly into `i = addi i, 1` before copy-prop forwards `i -> tmp` into subsequent uses in the same BB.
    coalesce_dest_copies(sc, ops, max_off);

    // --- Pass B: Intra-BB copy propagation + `OP_CONST` -> immediate arithmetic folding ---
    sc.begin_bb();
    for i in 1..len {
        if sc.is_head[i] {
            sc.begin_bb();
        }
        let bb_ep = sc.bb_epoch;
        let op = &mut ops[i];
        if op.code == OP_NOP {
            continue;
        }
        // Rewrite read operands through `copy_src`.
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            if a.input {
                let s = slot_of(op, a.field) as usize;
                if s < max_off && sc.copy_epoch[s] == bb_ep {
                    let csz = sc.slot_sz[s] as u32;
                    let src = sc.copy_src[s];
                    if csz == a.size && src.is_multiple_of(a.size) && src + a.size <= a.lim {
                        *slot_mut(op, a.field) = src;
                    }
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
            let sz = tsz(op.ty) as u8;
            let get_const = |s: u32| -> Option<u64> {
                let si = s as usize;
                (si < max_off && sc.const_epoch[si] == bb_ep && sc.slot_sz[si] == sz).then(|| sc.const_val[si])
            };
            match op.code {
                OP_ADD => {
                    if let Some(v) = get_const(op.b).filter(|&v| v <= u32::MAX as u64) {
                        *op = Op { code: OP_ADDI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v as u32 };
                    } else if let Some(v) = get_const(op.a).filter(|&v| v <= u32::MAX as u64) {
                        *op = Op { code: OP_ADDI, ty: op.ty, flags: 0, d: op.d, a: op.b, b: v as u32 };
                    }
                }
                OP_SUB => {
                    if let Some(v) = get_const(op.b).filter(|&v| v <= u32::MAX as u64) {
                        *op = Op { code: OP_SUBI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v as u32 };
                    }
                }
                OP_AND => {
                    if let Some(v) = get_const(op.b).filter(|&v| v < 65536) {
                        *op = Op { code: OP_ANDI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v as u32 };
                    } else if let Some(v) = get_const(op.a).filter(|&v| v < 65536) {
                        *op = Op { code: OP_ANDI, ty: op.ty, flags: 0, d: op.d, a: op.b, b: v as u32 };
                    }
                }
                OP_OR => {
                    if let Some(v) = get_const(op.b).filter(|&v| v < 65536) {
                        *op = Op { code: OP_ORI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v as u32 };
                    } else if let Some(v) = get_const(op.a).filter(|&v| v < 65536) {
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
                let wi = w as usize;
                if wi < max_off {
                    sc.copy_epoch[wi] = 0;
                    sc.const_epoch[wi] = 0;
                }
                sc.copy_active.retain(|&k| {
                    let ki = k as usize;
                    if sc.copy_epoch[ki] != bb_ep {
                        false
                    } else if sc.copy_src[ki] == w {
                        sc.copy_epoch[ki] = 0;
                        false
                    } else {
                        true
                    }
                });
            }
        }
        // Record new intra-BB copy / constant facts on clean scalar slots.
        if op.code == OP_COPY && op.d != op.a {
            let dsz = sc.clean_size(op.d, max_off);
            if dsz != 0 && sc.clean_size(op.a, max_off) == dsz {
                let di = op.d as usize;
                let ai = op.a as usize;
                if sc.copy_epoch[di] != bb_ep {
                    sc.copy_active.push(op.d);
                }
                sc.copy_epoch[di] = bb_ep;
                sc.copy_src[di] = op.a;
                if sc.const_epoch[ai] == bb_ep {
                    sc.const_epoch[di] = bb_ep;
                    sc.const_val[di] = sc.const_val[ai];
                }
            }
        } else if op.code == OP_CONST && matches!(op.ty, TY_I8..=TY_I64) {
            let dsz = sc.clean_size(op.d, max_off);
            if dsz != 0 && dsz == tsz(op.ty) as u8 {
                let di = op.d as usize;
                sc.const_epoch[di] = bb_ep;
                sc.const_val[di] = op.a as u64 | ((op.b as u64) << 32);
            }
        }
    }

    // --- Pass C: Exact read/write counts + backward pure-scalar DCE + destination copy coalescing ---
    sc.reads[..max_off].fill(0);
    sc.writes[..max_off].fill(0);
    for op in ops.iter().skip(1) {
        if op.code == OP_NOP {
            continue;
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let s = slot_of(op, a.field) as usize;
            if s < max_off {
                if a.input {
                    sc.reads[s] = sc.reads[s].saturating_add(1);
                } else {
                    sc.writes[s] = sc.writes[s].saturating_add(1);
                }
            }
        }
    }
    // Backward pure-scalar DCE.
    for i in (1..len).rev() {
        let op = ops[i];
        if !is_pure_scalar_def(&op) || sc.clean_size(op.d, max_off) == 0 {
            continue;
        }
        let di = op.d as usize;
        if sc.reads[di] == 0 {
            let (acc, n) = op_accesses(&op);
            for a in &acc[..n] {
                if a.input {
                    let s = slot_of(&op, a.field) as usize;
                    if s < max_off {
                        sc.reads[s] = sc.reads[s].saturating_sub(1);
                    }
                }
            }
            sc.writes[di] = sc.writes[di].saturating_sub(1);
            ops[i] = NOP;
        }
    }
    // Second coalescing sweep for any `t = expr; dst = copy t` pairs newly exposed by Pass B / DCE.
    coalesce_dest_copies(sc, ops, max_off);

    // --- Pass D: In-place `OP_NOP` compaction + `block_first_op` remapping ---
    let new_len = if ops[1..len].iter().any(|o| o.code == OP_NOP) {
        sc.remap.clear();
        sc.remap.resize(len + 1, 0);
        let mut w = 0usize;
        for r in 0..len {
            sc.remap[r] = w as u32;
            if ops[r].code != OP_NOP {
                if w != r {
                    ops[w] = ops[r];
                }
                w += 1;
            }
        }
        sc.remap[len] = w as u32;
        for b in block_first_ops.iter_mut() {
            let raw = *b as usize;
            if raw >= fn_start && raw <= fn_start + len {
                *b = (fn_start + sc.remap[raw - fn_start] as usize) as u32;
            }
        }
        sc.is_head[..w].fill(false);
        sc.is_head[0] = true;
        for &b in block_first_ops.iter() {
            let bi = b as usize;
            if bi >= fn_start && bi < fn_start + w {
                sc.is_head[bi - fn_start] = true;
            }
        }
        for i in 0..w.saturating_sub(1) {
            if ends_bb(ops[i].code) {
                sc.is_head[i + 1] = true;
            }
        }
        w
    } else {
        len
    };
    if new_len <= 2 {
        return new_len;
    }

    // --- Pass E: Adjacent single-use `FLAG_DEAD_D` (`0x8000`) stamping ---
    for i in 1..new_len - 1 {
        if sc.is_head[i + 1] || !op_writes_single_scalar_d(&ops[i]) {
            continue;
        }
        if ops[i].code == OP_FRAMEADDR && ops[i].a >= (1 << 24) {
            continue;
        }
        let d = ops[i].d;
        if sc.clean_size(d, max_off) != 0 && sc.reads[d as usize] == 1 && count_slot_reads(&ops[i + 1], d) == 1 {
            ops[i].flags |= FLAG_DEAD_D;
        }
    }

    // --- Pass F: Intra-BB 4-register (`x12..x15` / `w12..w15`) caching + pinned `FLAG_REG_ONLY_D` ---
    // Cap Pass F on normal builds to `<= 1024` ops and basic blocks `<= 128` ops to avoid quadratic scans on huge cold
    // `std` tables while keeping 100% of hot loops & user/generic functions cached.
    if !unlimited && new_len > 1024 {
        return new_len;
    }
    let mut reg_slot = [u32::MAX; 4];
    let mut reg_kind = [0u8; 4];
    let mut reg_pinned_until = [0usize; 4];
    let mut cur_bb_end = 1usize;
    let mut skip_bb = false;
    for i in 1..new_len {
        if sc.is_head[i] || i >= cur_bb_end {
            reg_slot = [u32::MAX; 4];
            reg_kind = [0u8; 4];
            reg_pinned_until = [0usize; 4];
            let mut e = i;
            while e < new_len {
                if e > i && sc.is_head[e] {
                    break;
                }
                let c = ops[e].code;
                if c == OP_TLSADDR || c == OP_INSN {
                    break;
                }
                e += 1;
                if ends_bb(c) {
                    break;
                }
            }
            cur_bb_end = e.max(i + 1);
            skip_bb = !unlimited && (cur_bb_end - i) > 128;
        }
        if skip_bb {
            continue;
        }
        if ops[i].code == OP_TLSADDR || ops[i].code == OP_INSN {
            reg_slot = [u32::MAX; 4];
            reg_kind = [0u8; 4];
            reg_pinned_until = [0usize; 4];
            continue;
        }
        // 1. Satisfy `CA` (`op.a`) and `CB` (`op.b` or `OP_STORE`/`OP_ATOMIC_STORE` ptr `op.d`) from `x12..x15`.
        let ca_kind = gpr_cons_a_kind(&ops[i]);
        if ca_kind != 0 {
            let a_slot = ops[i].a;
            for k in 0..4 {
                if reg_slot[k] == a_slot && reg_kind[k] == ca_kind {
                    ops[i].flags |= ((k + 1) as u16) << FLAG_CA_SHIFT;
                    break;
                }
            }
        }
        let (cb_kind, cb_field) = gpr_cons_b_kind(&ops[i]);
        if cb_kind != 0 {
            let b_slot = slot_of(&ops[i], cb_field);
            for k in 0..4 {
                if reg_slot[k] == b_slot && reg_kind[k] == cb_kind {
                    ops[i].flags |= ((k + 1) as u16) << FLAG_CB_SHIFT;
                    break;
                }
            }
        }
        // 2. Invalidate any cached register whose slot is written by `ops[i]`.
        let (acc, n) = op_accesses(&ops[i]);
        for a in &acc[..n] {
            if !a.input {
                let w = slot_of(&ops[i], a.field);
                for k in 0..4 {
                    if reg_slot[k] == w {
                        reg_slot[k] = u32::MAX;
                        reg_kind[k] = 0;
                        reg_pinned_until[k] = 0;
                    }
                }
            }
        }
        if ends_bb(ops[i].code) {
            reg_slot = [u32::MAX; 4];
            reg_kind = [0u8; 4];
            reg_pinned_until = [0usize; 4];
            continue;
        }
        // 3. Allocate a cache register for `ops[i].d` when it has cacheable intra-BB uses (skipping `FLAG_DEAD_D`).
        if (ops[i].flags & FLAG_DEAD_D) != 0 {
            continue;
        }
        let prod = gpr_prod_kind(&ops[i]);
        if prod == 0 {
            continue;
        }
        let d = ops[i].d;
        if sc.clean_size(d, max_off) == 0 {
            continue;
        }
        // Scan forward in the same BB to measure intra-BB reads, cacheable reads, last use, and same-BB redefinition.
        let mut bb_uses = 0u32;
        let mut bb_cacheable = 0u32;
        let mut first_use = usize::MAX;
        let mut last_use = 0usize;
        let mut redefined_in_bb = false;
        for j in (i + 1)..cur_bb_end {
            let (j_acc, j_n) = op_accesses(&ops[j]);
            let mut j_reads = 0u32;
            let mut j_writes_d = false;
            for a in &j_acc[..j_n] {
                if slot_of(&ops[j], a.field) == d {
                    if a.input {
                        j_reads += 1;
                    } else {
                        j_writes_d = true;
                    }
                }
            }
            if j_reads > 0 {
                bb_uses += j_reads;
                if first_use == usize::MAX {
                    first_use = j;
                }
                last_use = j;
                let mut c = 0u32;
                if gpr_cons_a_kind(&ops[j]) == prod && ops[j].a == d {
                    c += 1;
                }
                let (jbk, jbf) = gpr_cons_b_kind(&ops[j]);
                if jbk == prod && slot_of(&ops[j], jbf) == d {
                    c += 1;
                }
                bb_cacheable += c.min(j_reads);
            }
            if j_writes_d {
                redefined_in_bb = true;
                break;
            }
        }
        if bb_cacheable == 0 {
            continue;
        }
        // `FLAG_REG_ONLY_D` omits `str r0, [sp, #d]` ONLY when every read of this definition is satisfied from the
        // cached register (which we pin until `last_use` so it can never be evicted before its final read!).
        let reg_only = bb_uses == bb_cacheable
            && (redefined_in_bb || (sc.writes[d as usize] == 1 && bb_uses == sc.reads[d as usize]));
        // Pick a free register, else an unpinned dead register, else the unpinned register with the furthest next use.
        let mut chosen: Option<usize> = None;
        for k in 0..4 {
            if reg_slot[k] == u32::MAX {
                chosen = Some(k);
                break;
            }
        }
        if chosen.is_none() {
            let mut best_k = None;
            let mut best_next = 0usize;
            for k in 0..4 {
                if i < reg_pinned_until[k] {
                    continue;
                }
                let s = reg_slot[k];
                let mut next_use = usize::MAX;
                for j in (i + 1)..cur_bb_end {
                    if count_slot_reads(&ops[j], s) > 0 {
                        next_use = j;
                        break;
                    }
                    let (j_acc, j_n) = op_accesses(&ops[j]);
                    if j_acc[..j_n].iter().any(|a| !a.input && slot_of(&ops[j], a.field) == s) {
                        break;
                    }
                }
                if next_use == usize::MAX {
                    best_k = Some(k);
                    best_next = usize::MAX;
                    break;
                }
                if next_use > best_next {
                    best_next = next_use;
                    best_k = Some(k);
                }
            }
            // Only evict a still-live register if `d` is needed sooner (or `reg_only` saves a store + >=2 loads).
            if let Some(k) = best_k
                && (best_next == usize::MAX || first_use < best_next || (reg_only && bb_cacheable >= 2))
            {
                chosen = Some(k);
            }
        }
        if let Some(k) = chosen {
            reg_slot[k] = d;
            reg_kind[k] = prod;
            reg_pinned_until[k] = if reg_only { last_use } else { 0 };
            ops[i].flags |= ((k + 1) as u16) << FLAG_FD_SHIFT;
            if reg_only {
                ops[i].flags |= FLAG_REG_ONLY_D;
            }
        }
    }

    new_len
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(code: u8, ty: u8, d: u32, a: u32, b: u32) -> Op {
        Op { code, ty, flags: 0, d, a, b }
    }

    fn ca(flags: u16) -> u16 {
        (flags >> FLAG_CA_SHIFT) & 7
    }

    fn cb(flags: u16) -> u16 {
        (flags >> FLAG_CB_SHIFT) & 7
    }

    fn fd(flags: u16) -> u16 {
        (flags >> FLAG_FD_SHIFT) & 7
    }

    #[test]
    fn peephole_propagates_copies_folds_addi_dces_and_compacts_nops_with_block_remap() {
        // 0: prologue; 1: param -> s0(16); 2: s1(24) = copy s0; 3: c(32) = const 7; 4: s2(40) = add s1, c; 5: reti s2
        // Block table has a block at op 2 (DCE'd NOP -> must remap to surviving op 2 = OP_ADDI!) and trailing empty
        // block at op 6 (`fn_end` -> must remap to `new_len = 4`!).
        let mut sc = Scratch::default();
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_PARAM, TY_I64, 16, 0, 0),
            op(OP_COPY, TY_I64, 24, 16, 0),
            op(OP_CONST, TY_I64, 32, 7, 0),
            op(OP_ADD, TY_I64, 40, 24, 32),
            op(OP_RETI, TY_I64, 0, 40, 0),
        ];
        // Note: place block at op 1 (param), op 3 (DCE'd const), and op 6 (fn_end); ops 2 & 3 are in the same BB when
        // no block head splits copy/const from add, so test block remap with an extra block at op 5 (`OP_RETI`) & 6.
        let mut blocks = vec![101u32, 105u32, 106u32];
        let new_len = optimize_ops(&mut sc, &mut ops, &mut blocks, 100, false);
        assert_eq!(new_len, 4, "2 dead ops (copy + const) must be compacted out");
        assert_eq!(blocks, vec![101, 103, 104], "block_first_op must remap past removed NOPs and fn_end");
        assert_eq!(ops[2].code, OP_ADDI);
        assert_eq!((ops[2].d, ops[2].a, ops[2].b), (40, 16, 7));
        assert_eq!(ops[3].code, OP_RETI);
        assert_eq!(ops[3].a, 40);
    }

    #[test]
    fn peephole_coalesces_destination_copy_into_loop_increment() {
        // `tmp(24) = addi i(16), 1; i(16) = copy tmp(24); reti i(16)` -> `i(16) = addi i(16), 1; reti i(16)`
        let mut sc = Scratch::default();
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 48, 0),
            op(OP_PARAM, TY_I64, 16, 0, 0),
            op(OP_ADDI, TY_I64, 24, 16, 1),
            op(OP_COPY, TY_I64, 16, 24, 0),
            op(OP_RETI, TY_I64, 0, 16, 0),
        ];
        let mut blocks = vec![];
        let new_len = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false);
        assert_eq!(new_len, 4, "redundant copy after ADDI must be coalesced and compacted");
        assert_eq!(ops[2].code, OP_ADDI);
        assert_eq!((ops[2].d, ops[2].a, ops[2].b), (16, 16, 1));
        assert_eq!(ops[3].code, OP_RETI);
        assert_eq!(ops[3].a, 16);
    }

    #[test]
    fn peephole_preserves_frameaddr_escaped_slots() {
        // Slot 16 has its address taken (`OP_FRAMEADDR` escapes `[16..32)`), so `OP_CONST 16, 42` MUST NOT be DCE'd
        // or stamped `FLAG_DEAD_D` / `FLAG_REG_ONLY_D`; slots 32 and 40 ARE clean single-use adjacent temps.
        let mut sc = Scratch::default();
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_CONST, TY_I64, 16, 42, 0),
            op(OP_FRAMEADDR, TY_PTR, 32, 16, 0),
            op(OP_LOAD, TY_I64, 40, 32, 0),
            op(OP_RETI, TY_I64, 0, 40, 0),
        ];
        let mut blocks = vec![];
        let new_len = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false);
        assert_eq!(new_len, 5);
        assert_eq!(ops[1], op(OP_CONST, TY_I64, 16, 42, 0));
        assert_eq!(ops[2].flags & FLAG_DEAD_D, FLAG_DEAD_D);
        assert_eq!(ops[3].flags & FLAG_DEAD_D, FLAG_DEAD_D);
    }

    #[test]
    fn reg_cache_x12_x15_stamps_fd_reg_only_ca_cb_and_resets_on_clobbers() {
        // 1: p(16) = param 0 (used 3x in BB -> cached in x12 with FLAG_REG_ONLY_D!)
        // 2: q(24) = load [p(16)] (reads p via CA=1, used 2x -> cached in x13 with FLAG_REG_ONLY_D!)
        // 3: s(32) = add q(24), p(16) (CA=2, CB=1 -> adjacent single-use FLAG_DEAD_D into store)
        // 4: store [p(16)] = s(32) (CB=1 for ptr p(16)!)
        // 5: t(40) = addi q(24), 5 (CA=2)
        // 6: tls(48) = tlsaddr 0 (clobbers x12..x15!)
        // 7: r(56) = add t(40), tls(48) (must NOT stamp CA for t(40) across OP_TLSADDR!)
        // 8: reti r(56)
        let mut sc = Scratch::default();
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 80, 0),
            op(OP_PARAM, TY_PTR, 16, 0, 0),
            op(OP_LOAD, TY_I64, 24, 16, 0),
            op(OP_ADD, TY_I64, 32, 24, 16),
            op(OP_STORE, TY_I64, 16, 32, 0),
            op(OP_ADDI, TY_I64, 40, 24, 5),
            op(OP_TLSADDR, TY_PTR, 48, 0, 0),
            op(OP_ADD, TY_I64, 56, 40, 48),
            op(OP_RETI, TY_I64, 0, 56, 0),
        ];
        let mut blocks = vec![];
        let new_len = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false);
        assert_eq!(new_len, 9);
        // p(16): cached in r1 (x12) + FLAG_REG_ONLY_D (all 3 reads in this BB hit CA/CB!).
        assert_eq!(fd(ops[1].flags), 1);
        assert_ne!(ops[1].flags & FLAG_REG_ONLY_D, 0);
        // q(24): reads p(16) via CA=1, cached in r2 (x13) + FLAG_REG_ONLY_D (both reads in this BB hit CA!).
        assert_eq!(ca(ops[2].flags), 1);
        assert_eq!(fd(ops[2].flags), 2);
        assert_ne!(ops[2].flags & FLAG_REG_ONLY_D, 0);
        // s(32) = add q(24), p(16): CA=2, CB=1, and adjacent single-use FLAG_DEAD_D into OP_STORE.
        assert_eq!(ca(ops[3].flags), 2);
        assert_eq!(cb(ops[3].flags), 1);
        assert_ne!(ops[3].flags & FLAG_DEAD_D, 0);
        // store [p(16)] = s(32): CB=1 (cached ptr p(16)).
        assert_eq!(cb(ops[4].flags), 1);
        // t(40) = addi q(24), 5: CA=2, NOT cached (its read is across OP_TLSADDR!).
        assert_eq!(ca(ops[5].flags), 2);
        assert_eq!(fd(ops[5].flags), 0);
        assert_eq!(ops[5].flags & FLAG_REG_ONLY_D, 0);
        // After OP_TLSADDR: no CA/CB from pre-TLS registers!
        assert_eq!(ca(ops[7].flags), 0);
        assert_eq!(cb(ops[7].flags), 0);
    }

    #[test]
    fn reg_cache_pins_reg_only_values_against_eviction_and_guards_block_heads() {
        // 5 live values in one BB (only 4 cache regs `x12..x15`):
        // v0..v3 are all read twice (so all 4 get `FLAG_REG_ONLY_D` and are pinned!), v4 MUST NOT evict any of them
        // before their final reads!
        let mut sc = Scratch::default();
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 128, 0),
            op(OP_CONST, TY_I64, 16, 10, 0),  // v0 -> r1 (pinned)
            op(OP_CONST, TY_I64, 24, 20, 0),  // v1 -> r2 (pinned)
            op(OP_CONST, TY_I64, 32, 30, 0),  // v2 -> r3 (pinned)
            op(OP_CONST, TY_I64, 40, 40, 0),  // v3 -> r4 (pinned)
            op(OP_LOAD, TY_I64, 48, 16, 0),   // v4 (reads v0 via CA=1; all 4 regs still pinned -> v4 NOT cached!)
            op(OP_ADD, TY_I64, 56, 24, 32),   // reads v1(CA=2), v2(CB=3)
            op(OP_ADD, TY_I64, 64, 40, 48),   // reads v3(CA=4), v4 (CB=0!)
            op(OP_ADD, TY_I64, 72, 16, 24),   // final read of v0(CA=1), v1(CB=2)
            op(OP_ADD, TY_I64, 80, 32, 40),   // final read of v2(CA=3), v3(CB=4)
            op(OP_ADD, TY_I64, 88, 56, 64),
            op(OP_ADD, TY_I64, 96, 72, 80),
            op(OP_ADD, TY_I64, 104, 88, 96),
            op(OP_ADD, TY_I64, 112, 104, 48), // 2nd read of v4 (must still be from memory, CB=0)
            op(OP_RETI, TY_I64, 0, 112, 0),
        ];
        // Prevent Pass B from folding v0..v3 into immediate ops by using OP_LOAD / OP_MUL? Wait: Pass B only folds
        // ADD/SUB/AND/OR! Use OP_MUL on ops 6..9 so v0..v3 stay as register operands!
        ops[6].code = OP_MUL;
        ops[7].code = OP_MUL;
        ops[8].code = OP_MUL;
        ops[9].code = OP_MUL;
        let mut blocks = vec![];
        let new_len = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false);
        assert_eq!(new_len, 15);
        for r in 1..=4 {
            assert_eq!(fd(ops[r].flags), r as u16);
            assert_ne!(ops[r].flags & FLAG_REG_ONLY_D, 0);
        }
        // v4 (ops[5]) could not evict any pinned reg-only slot!
        assert_eq!(fd(ops[5].flags), 0);
        assert_eq!(ops[5].flags & FLAG_REG_ONLY_D, 0);
        // Final reads of v0..v3 STILL hit their pinned registers!
        assert_eq!((ca(ops[8].flags), cb(ops[8].flags)), (1, 2));
        assert_eq!((ca(ops[9].flags), cb(ops[9].flags)), (3, 4));
    }
}
