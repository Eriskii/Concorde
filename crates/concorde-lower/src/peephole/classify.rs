//! Slot operand access tables, Pass A clean/poisoned slot classification, and codegen GPR forwarding predicates.

use concorde_codegen::ir::{LPAD_CATCH, Op};
use concorde_codegen::opcodes::*;

use super::{MAX_SLOT_TABLE, Scratch, SlotMeta};

/// Opcodes with no direct frame-slot accesses (fast-skip in Pass A/B/C scans).
#[inline(always)]
pub(super) fn is_slotless_op(code: u8) -> bool {
    matches!(code, OP_PROLOGUE | OP_NOP | OP_BR | OP_RET | OP_CALL | OP_CALLEXT | OP_TAILCALL | OP_TRAP)
}

/// Whether `op` is a `sub = 0` checked add/sub overflow candidate for Pass A0 (`fuse_ovf_jmp`).
#[inline(always)]
pub(super) fn is_ovf_cand_op(op: &Op) -> bool {
    matches!(op.code, OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S)
        && (op.flags & 7) == 0
        && matches!(op.ty, TY_I32 | TY_I64)
}

/// Compact 4-byte slot operand descriptor (`([Access; 3], usize)` returns in 2 registers instead of spilling 44 B).
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Access {
    /// 0 = `op.d`, 1 = `op.a`, 2 = `op.b`.
    pub(crate) field: u8,
    pub(crate) input: bool,
    pub(crate) size: u8,
    /// Direct reach in KiB (`4, 8, 16, 32` -> `4096..=32768`).
    pub(crate) lim_k: u8,
}

impl Access {
    #[inline]
    pub(crate) fn lim(self) -> u32 {
        (self.lim_k as u32) << 10
    }
}

#[inline]
pub(crate) fn tsz(ty: u8) -> u32 {
    1u32 << TY_LOG2[(ty as usize).min(N_TY - 1)]
}

#[inline]
pub(crate) fn reach(size: u32) -> u32 {
    match size {
        1 => 4096,
        2 => 8192,
        4 => 16384,
        _ => 32768,
    }
}

#[inline]
fn reach_k(size: u8) -> u8 {
    match size {
        1 => 4,
        2 => 8,
        4 => 16,
        _ => 32,
    }
}

/// Zero-allocation slot operand descriptor matching `concorde_codegen::far::operands` exactly.
#[inline]
pub(crate) fn op_accesses(op: &Op) -> ([Access; 3], usize) {
    let z = Access { field: 0, input: true, size: 0, lim_k: 0 };
    let t = tsz(op.ty) as u8;
    let sub = (op.flags & 7) as u8;
    let i = |field, size: u8| Access { field, input: true, size, lim_k: reach_k(size) };
    let o = |field, size: u8| Access { field, input: false, size, lim_k: reach_k(size) };
    let pair = |field, size: u8| Access { field, input: false, size, lim_k: 4 };
    let a1 = |x| ([x, z, z], 1);
    let a2 = |x, y| ([x, y, z], 2);
    let a3 = |x, y, w| ([x, y, w], 3);
    match op.code {
        OP_CONST | OP_GLOBALADDR | OP_FUNCADDR | OP_FRAMEADDR | OP_TLSADDR | OP_PARAMADDR => {
            a1(o(0, if op.code == OP_CONST { t } else { 8 }))
        }
        OP_COPY | OP_TRUNC | OP_ADDI..=OP_ASHRI | OP_XORI | OP_NEG | OP_NOT | OP_FNEG | OP_FSQRT => {
            a2(o(0, t), i(1, t))
        }
        OP_LOAD | OP_ATOMIC_LOAD => a2(o(0, t), i(1, 8)),
        OP_LOAD_IDX => a3(o(0, t), i(1, 8), i(2, 8)),
        OP_STORE | OP_ATOMIC_STORE => a2(i(0, 8), i(1, t)),
        OP_STORE_IDX => a3(i(0, 8), i(1, t), i(2, 8)),
        OP_MEMCPY => a2(i(0, 8), i(1, 8)),
        OP_PTRIDX => a3(o(0, 8), i(1, 8), i(2, 8)),
        OP_ADD..=OP_SREM | OP_FADD..=OP_FDIV => a3(o(0, t), i(1, t), i(2, t)),
        OP_ZEXT | OP_SEXT | OP_SITOFP | OP_UITOFP => a2(o(0, t), i(1, tsz(sub) as u8)),
        OP_FPTOSI | OP_FPTOUI => a2(o(0, t), i(1, if sub == 0 { 4 } else { 8 })),
        OP_FPEXT => a2(o(0, 8), i(1, 4)),
        OP_FPTRUNC => a2(o(0, 4), i(1, 8)),
        OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S if sub == 2 => a3(o(0, t), i(1, t), i(2, t)),
        OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S if sub == 3 => a2(o(0, t), i(1, t)),
        OP_ADDOVF_U..=OP_MULOVF_S => a3(pair(0, t + 1), i(1, t), i(2, t)),
        OP_ICMP_EQ..=OP_ICMP_SLE if sub == 1 => a2(o(0, 1), i(1, t)),
        OP_ICMP_EQ..=OP_ICMP_SLE | OP_FCMP_EQ..=OP_FCMP_GE => a3(o(0, 1), i(1, t), i(2, t)),
        OP_JMPNZ | OP_JMPZ => a1(i(1, 1)),
        OP_JMP_EQ..=OP_JMP_SLE if sub == 1 => a1(i(1, t)),
        OP_JMP_EQ..=OP_JMP_SLE => a2(i(1, t), i(2, t)),
        OP_RETI | OP_ARG | OP_ARGS | OP_ARGF | OP_ARGSTK => a1(i(1, t)),
        OP_PARAM | OP_PARAMF | OP_PARAMSTK | OP_RETVAL | OP_RETVALF => a1(o(0, t)),
        OP_CALLIND | OP_TAILCALLIND | OP_VLD | OP_ZLD => a1(i(1, 8)),
        OP_VST | OP_ZST => a1(i(0, 8)),
        OP_ATOMIC_XCHG | OP_FETCH_ADD..=OP_FETCH_NAND => a3(o(0, t), i(1, 8), i(2, t)),
        OP_ATOMIC_CAS => a3(pair(0, t + 1), i(1, 8), Access { field: 2, input: true, size: 2 * t, lim_k: 4 }),
        OP_SELECT if sub == 0 => a3(o(0, t), i(1, 1), Access { field: 2, input: true, size: 2 * t, lim_k: 4 }),
        OP_SELECT => a3(o(0, t), i(1, 1), i(2, t)),
        OP_MULHU | OP_MULHS => a3(o(0, t), i(1, t), i(2, t)),
        OP_MADD | OP_MSUB => a3(o(0, t), Access { field: 1, input: true, size: 2 * t, lim_k: 4 }, i(2, t)),
        OP_BITOP if sub == 3 => a3(o(0, t), i(1, t), i(2, t)),
        OP_BITOP => a2(o(0, t), i(1, t)),
        OP_SIMD64 if op.ty == TY_I128 => a3(o(0, 16), i(1, 16), i(2, 16)),
        OP_SIMD64 if sub == 0 => a2(o(0, 8), i(1, 1)),
        OP_SIMD64 => a3(o(0, 8), i(1, 8), i(2, 8)),
        _ => ([z; 3], 0),
    }
}

#[inline]
pub(crate) fn slot_of(op: &Op, field: u8) -> u32 {
    match field {
        0 => op.d,
        1 => op.a,
        _ => op.b,
    }
}

#[inline]
pub(crate) fn slot_mut(op: &mut Op, field: u8) -> &mut u32 {
    match field {
        0 => &mut op.d,
        1 => &mut op.a,
        _ => &mut op.b,
    }
}

#[inline]
pub(super) fn is_scalar_ovf_op(op: &Op) -> bool {
    matches!(op.code, OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S) && matches!(op.flags & 7, 2 | 3)
}

/// Whether `op` writes a single scalar result (`<= 8` B) to `op.d` eligible for `FLAG_DEAD_D` and destination copy
/// coalescing.
#[inline]
pub(super) fn op_writes_single_scalar_d(op: &Op) -> bool {
    if is_scalar_ovf_op(op) {
        return matches!(op.ty, TY_I32 | TY_I64);
    }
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
pub(super) fn count_slot_reads(op: &Op, slot: u32) -> u32 {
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
pub(crate) fn is_pure_scalar_def(op: &Op) -> bool {
    op.ty != TY_I128
        && matches!(
            op.code,
            OP_CONST
                | OP_COPY
                | OP_GLOBALADDR
                | OP_FUNCADDR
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
                | OP_XORI
                | OP_ICMP_EQ..=OP_ICMP_SLE
                | OP_FADD..=OP_FSQRT
                | OP_FCMP_EQ..=OP_FCMP_GE
                | OP_SITOFP..=OP_FPTRUNC
                | OP_PTRIDX
                | OP_SELECT
                | OP_MULHU
                | OP_MULHS
                | OP_MADD
                | OP_MSUB
                | OP_BITOP
                | OP_SIMD64
        )
}

#[inline]
pub(crate) fn ends_bb(code: u8) -> bool {
    matches!(
        code,
        OP_BR
            | OP_JMPNZ
            | OP_JMPZ
            | OP_JMP_EQ..=OP_JMP_SLE
            | OP_BR_OVF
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
pub(super) fn int_kind_1_4(ty: u8) -> u8 {
    match ty {
        TY_I8 => 1,
        TY_I16 => 2,
        TY_I32 => 3,
        TY_I64 | TY_PTR => 4,
        _ => 0,
    }
}

#[inline]
pub(super) fn kind_32_64(ty: u8) -> u8 {
    match ty {
        TY_I32 => 3,
        TY_I64 => 4,
        _ => 0,
    }
}

#[inline]
pub(super) fn sz_to_kind(sz: u8) -> u8 {
    match sz {
        1 => 1,
        2 => 2,
        4 => 3,
        8 => 4,
        _ => 0,
    }
}

/// Exact GPR `r0` store-to-load forwarding producer kind (`1` byte-clean `w0`, `2` half-clean `w0`, `3` zero-ext
/// `w0`, `4` `x0`, `0` ineligible), matching `concorde_codegen::cpu::tables::Tables::op_prod_kind`.
#[inline]
pub(super) fn gpr_fwd_prod_kind(op: &Op) -> u8 {
    match op.code {
        OP_CONST | OP_COPY | OP_LOAD | OP_LOAD_IDX | OP_TRUNC => int_kind_1_4(op.ty),
        // Guard `OP_FRAMEADDR` with `a >= 1 << 24` because `FuncBuilder::finish` rewrites `op.flags = 1` on those.
        OP_FRAMEADDR => u8::from(op.a < (1 << 24)) * 4,
        OP_GLOBALADDR | OP_FUNCADDR | OP_PARAMADDR | OP_PTRIDX => 4,
        OP_ZEXT => match op.ty {
            TY_I16 => 2,
            TY_I32 => 3,
            TY_I64 => 4,
            _ => 0,
        },
        // `OP_SEXT` uses `ldrs* x0`, `OP_NOT` uses 64-bit `orn x0`: only `TY_I64` produces clean `prod == 4`.
        OP_SEXT | OP_NOT => u8::from(op.ty == TY_I64) * 4,
        OP_ICMP_EQ..=OP_ICMP_SLE | OP_FCMP_EQ..=OP_FCMP_GE => 1,
        OP_ADD..=OP_SREM | OP_ADDI..=OP_ASHRI | OP_XORI | OP_NEG => kind_32_64(op.ty),
        OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S if matches!(op.flags & 7, 2 | 3) => kind_32_64(op.ty),
        OP_PARAM | OP_RETVAL if (op.flags & 7) == 0 => u8::from(matches!(op.ty, TY_I64 | TY_PTR)) * 4,
        _ => 0,
    }
}

/// Exact GPR `fill_d_mov` cache producer kind (`1..=4`, `0` ineligible) for `FLAG_FD_SHIFT` (`x12..x15`, `x19..x26`)
/// and `FLAG_REG_ONLY_D`: extends `gpr_fwd_prod_kind` to ALL register-passed `OP_PARAM` `sub = 0..=7` and `OP_RETVAL`
/// (`sub = 0` for `TY_I8..=TY_I64 | TY_PTR`, `sub = 1` for `TY_I64` `x1`), matching `Tables::fill_d_mov` and
/// `cg_prelude.metal`.
#[inline]
pub(super) fn gpr_fill_d_kind(op: &Op) -> u8 {
    match op.code {
        OP_PARAM if (op.flags & 7) <= 7 => int_kind_1_4(op.ty),
        OP_RETVAL => match op.flags & 7 {
            0 => int_kind_1_4(op.ty),
            1..=3 => u8::from(op.ty == TY_I64) * 4,
            _ => 0,
        },
        _ => gpr_fwd_prod_kind(op),
    }
}

/// Exact GPR `FLAG_CA_SHIFT` consumer kind (`1..=4` for `op.a`, `0` ineligible), matching
/// `concorde_codegen::cpu::tables::Tables::cache_replacements` and `cg_prelude.metal`.
#[inline]
pub(super) fn gpr_cons_a_kind(op: &Op) -> u8 {
    match op.code {
        OP_COPY | OP_TRUNC | OP_RETI | OP_ARG | OP_STORE | OP_STORE_IDX => int_kind_1_4(op.ty),
        OP_ZEXT => match (op.flags & 7) as u8 {
            TY_I8 => 1,
            TY_I16 => 2,
            TY_I32 => 3,
            _ => 0,
        },
        OP_LOAD | OP_LOAD_IDX | OP_ATOMIC_LOAD | OP_PTRIDX => 4,
        OP_CALLIND if op.ty == TY_I64 && (op.flags & 7) == 0 => 4,
        OP_ARGS => match op.ty {
            TY_PTR if (op.flags & 7) == 0 => 4,
            TY_I8 => 1,
            TY_I16 => 2,
            _ => 0,
        },
        OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_LSHR | OP_UDIV | OP_UREM | OP_ADDI
        | OP_SUBI | OP_ANDI | OP_ORI | OP_XORI | OP_SHLI | OP_LSHRI | OP_NEG | OP_NOT | OP_ADDOVF_U | OP_SUBOVF_U
        | OP_MULOVF_U | OP_ICMP_EQ | OP_ICMP_NE | OP_ICMP_ULT | OP_ICMP_ULE | OP_JMP_EQ | OP_JMP_NE | OP_JMP_ULT
        | OP_JMP_ULE => int_kind_1_4(op.ty),
        // Signed narrow ops use `ldrsb`/`ldrsh` (`cons == 0`); 32/64-bit use unsigned `ldr w0`/`x0`.
        OP_SDIV | OP_SREM | OP_ASHR | OP_ASHRI | OP_ADDOVF_S | OP_SUBOVF_S | OP_MULOVF_S | OP_ICMP_SLT
        | OP_ICMP_SLE | OP_JMP_SLT | OP_JMP_SLE => kind_32_64(op.ty),
        OP_JMPNZ | OP_JMPZ => 1,
        _ => 0,
    }
}

/// Whether `op` is a `TY_I8`/`TY_I16` bitwise or logical-right-shift op whose inputs (`CA` / `CB`) are already
/// cached and whose immediate satisfies codegen's `1w` direct-reg rules (`Tables::direct_reg_words`), so Pass F
/// may stamp `FD | FLAG_REG_ONLY_D` when `reg_only` holds (never when `!reg_only`, since stencil `fill_d_mov == 0`).
#[inline]
pub(super) fn narrow_bitwise_direct_ok(op: &Op) -> bool {
    if !matches!(op.ty, TY_I8 | TY_I16) || unpack_ca(op.flags) == 0 {
        return false;
    }
    match op.code {
        OP_AND | OP_OR | OP_XOR => unpack_cb(op.flags) != 0,
        OP_ANDI | OP_ORI | OP_XORI => {
            let b = op.b;
            b < if op.ty == TY_I8 { 256 } else { 65536 } && (b == 0 || (b & (b + 1)) == 0 || (b & (b - 1)) == 0)
        }
        OP_LSHRI => op.b < if op.ty == TY_I8 { 8 } else { 16 },
        _ => false,
    }
}

/// Whether `op` is an `OP_STORE_IDX` whose 3rd input (`op.b`, `TY_I64` index) can be served from `FD` (`pack_fd(k)`).
#[inline]
pub(super) fn store_idx_cons_fd_ok(op: &Op) -> bool {
    let sub = (op.flags & 7) as u8;
    op.code == OP_STORE_IDX
        && matches!(op.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR)
        && (sub == 0 || sub == TY_LOG2[op.ty as usize])
}

/// Exact GPR `FLAG_CB_SHIFT` consumer `(kind, field)` (`field == 2` for `op.b`, `field == 0` for `OP_STORE` /
/// `OP_STORE_IDX` / `OP_ATOMIC_STORE` pointer `op.d`, `(0, 0)` ineligible), matching `Tables::cache_replacements`.
#[inline]
pub(super) fn gpr_cons_b_kind(op: &Op) -> (u8, u8) {
    let f2 = |k| if k != 0 { (k, 2) } else { (0, 0) };
    match op.code {
        OP_STORE | OP_STORE_IDX => (4, 0),
        OP_ATOMIC_STORE if op.ty != TY_I128 => (4, 0),
        OP_PTRIDX | OP_LOAD_IDX => (4, 2),
        OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_LSHR | OP_UDIV | OP_UREM | OP_MULOVF_U => {
            f2(int_kind_1_4(op.ty))
        }
        OP_ADDOVF_U | OP_SUBOVF_U if (op.flags & 7) != 3 => f2(int_kind_1_4(op.ty)),
        OP_ICMP_EQ | OP_ICMP_NE | OP_ICMP_ULT | OP_ICMP_ULE | OP_JMP_EQ | OP_JMP_NE | OP_JMP_ULT | OP_JMP_ULE
            if (op.flags & 7) == 0 =>
        {
            f2(int_kind_1_4(op.ty))
        }
        OP_SDIV | OP_SREM | OP_ASHR | OP_MULOVF_S => f2(kind_32_64(op.ty)),
        OP_ADDOVF_S | OP_SUBOVF_S if (op.flags & 7) != 3 => f2(kind_32_64(op.ty)),
        OP_ICMP_SLT | OP_ICMP_SLE | OP_JMP_SLT | OP_JMP_SLE if (op.flags & 7) == 0 => f2(kind_32_64(op.ty)),
        _ => (0, 0),
    }
}

/// Whether unsigned immediate `v` is valid for `OP_ICMP_*` / `OP_JMP_*` `sub = 1` (`K_ADD12` `#imm12`, `0..4096`)
/// without altering sign-extension or width semantics.
#[inline]
pub(crate) fn cmp_imm_ok(code: u8, ty: u8, v: u64) -> bool {
    let signed = matches!(code, OP_ICMP_SLT | OP_ICMP_SLE | OP_JMP_SLT | OP_JMP_SLE);
    match (ty, signed) {
        (TY_I8, false) => v < 256,
        (TY_I8, true) => v < 128,
        (TY_I16 | TY_I32 | TY_I64, _) => v < 4096,
        (TY_PTR, false) => v < 4096,
        _ => false,
    }
}

/// Evaluates an integer comparison (`kind`: `0=EQ, 1=NE, 2=ULT, 3=ULE, 4=SLT, 5=SLE`) on two known constants at width
/// `ty`, matching ARM64 `emit_cmp` (`is_imm == false`) and `emit_cmp_imm` (`is_imm == true`, non-negative `#imm12`).
#[inline]
pub(crate) fn eval_const_cmp(kind: u8, ty: u8, va: u64, vb: u64, is_imm: bool) -> bool {
    let bits = (tsz(ty) as u32) * 8;
    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let ua = va & mask;
    let ub = if is_imm { vb } else { vb & mask };
    let sext = |x: u64| -> i64 {
        let sh = 64 - bits;
        ((x << sh) as i64) >> sh
    };
    let sa = sext(ua);
    let sb = if is_imm { vb as i64 } else { sext(ub) };
    match kind {
        0 => ua == ub,
        1 => ua != ub,
        2 => ua < ub,
        3 => ua <= ub,
        4 => sa < sb,
        _ => sa <= sb,
    }
}

/// Whether `off` is a valid scaled ARM64 immediate byte offset for `OP_LOAD` / `OP_STORE` of type `ty`, matching
/// `ops_mem.rs` (`S_B` / `S_B | S_PLUS8` unsigned 12-bit scaled reach).
#[inline]
pub(super) fn load_store_off_ok(ty: u8, off: u64) -> bool {
    if (ty as usize) >= N_TY {
        return false;
    }
    let s = TY_LOG2[ty as usize] as u32;
    if s == 4 {
        (off & 7) == 0 && (off.saturating_add(8) >> 3) < 4096
    } else {
        (off & ((1u64 << s) - 1)) == 0 && (off >> s) < 4096
    }
}

#[inline]
pub(super) fn aligned_and_in_reach(slot: u32, kind_1_4: u8) -> bool {
    let s = (kind_1_4 - 1) as u32;
    (slot & ((1u32 << s) - 1)) == 0 && (slot >> s) < 4096
}

/// Conservative exact subset of `Tables::op_prod_kind` (`tables.rs:113`): returns `0` whenever `prev` writes
/// directly to a cache register (`FD != 0` / `FLAG_REG_ONLY_D`), emits `str xzr` (`const_zero_store`), or emits
/// `OP_COPY` direct-store (`CA != 0`), guaranteeing `prev` really stores its scalar output from `r0`.
#[inline]
fn exact_prod_kind(prev: &Op) -> u8 {
    if (prev.flags & FLAG_REG_ONLY_D) != 0
        || unpack_fd(prev.flags) != 0
        || (prev.code == OP_CONST && prev.a == 0 && prev.b == 0)
        || (prev.code == OP_COPY && unpack_ca(prev.flags) != 0)
    {
        return 0;
    }
    gpr_fwd_prod_kind(prev)
}

/// Conservative exact subset of `concorde_codegen::cpu::tables::Tables::can_forward` on integer/pointer ops.
#[inline]
pub(super) fn exact_can_forward(prev: &Op, curr: &Op) -> bool {
    if unpack_ca(curr.flags) != 0
        || matches!(
            curr.code,
            OP_LOAD
                | OP_LOAD_IDX
                | OP_ATOMIC_LOAD
                | OP_STORE
                | OP_STORE_IDX
                | OP_ATOMIC_STORE
                | OP_ARG
                | OP_ARGS
                | OP_CALLIND
        )
    {
        return false;
    }
    let cons = gpr_cons_a_kind(curr);
    cons != 0 && exact_prod_kind(prev) == cons && prev.d == curr.a && aligned_and_in_reach(curr.a, cons)
}

/// Conservative exact subset of `Tables::forward_b_mov` on integer/pointer ops.
/// Mirrors `tables.rs:158-164`: codegen refuses `forward_b_mov` whenever `ca` or `cb` is cached on `curr`.
#[inline]
pub(super) fn exact_forward_b_mov(prev: &Op, curr: &Op) -> bool {
    if unpack_ca(curr.flags) != 0 || unpack_cb(curr.flags) != 0 {
        return false;
    }
    let (cons_b, field) = gpr_cons_b_kind(curr);
    field == 2
        && cons_b != 0
        && exact_prod_kind(prev) == cons_b
        && prev.d == curr.b
        && curr.a != curr.b
        && aligned_and_in_reach(curr.b, cons_b)
}

/// Conservative exact subset of `Tables::can_forward_x9` (`1` = `OP_LOAD` ptr `a`, `2` = `OP_STORE`/`OP_STORE_IDX`
/// ptr `d`, `3` = `OP_LOAD_IDX` ptr `a`). Mirrors `tables.rs:193` (`skip_x9_base_reg == 0` and `direct_reg_words == NO_DIRECT`).
#[inline]
pub(super) fn exact_can_forward_x9(prev: &Op, curr: &Op) -> u8 {
    if exact_prod_kind(prev) != 4 || unpack_ca(curr.flags) != 0 || unpack_cb(curr.flags) != 0 {
        return 0;
    }
    if curr.code == OP_LOAD && prev.d == curr.a && aligned_and_in_reach(curr.a, 4) {
        1
    } else if matches!(curr.code, OP_STORE | OP_STORE_IDX) && prev.d == curr.d && aligned_and_in_reach(curr.d, 4) {
        2
    } else if curr.code == OP_LOAD_IDX && prev.d == curr.a && aligned_and_in_reach(curr.a, 4) {
        3
    } else {
        0
    }
}

/// Conservative exact subset of `Tables::can_skip_store`: guarantees codegen omits `curr`'s trailing `str r0, [sp, #d]`.
#[inline]
pub(super) fn exact_can_skip_store(curr: &Op, next: &Op) -> bool {
    let dead_d = has_dead_d(curr.flags);
    if exact_can_forward(curr, next) {
        if dead_d {
            let (cb, f) = gpr_cons_b_kind(next);
            if f != 2 || cb == 0 {
                return true;
            }
            let sz = 1u64 << (cb - 1);
            let (nb, cd) = (next.b as u64, curr.d as u64);
            return nb + sz <= cd || nb >= cd + sz;
        }
        return next.code == OP_RETI;
    }
    if !dead_d {
        return false;
    }
    if exact_forward_b_mov(curr, next) {
        let (cb, _) = gpr_cons_b_kind(next);
        let sz = 1u64 << (cb - 1);
        let na_sz = if next.code == OP_LOAD_IDX { 8 } else { sz };
        let (na, cd) = (next.a as u64, curr.d as u64);
        return na + na_sz <= cd || na >= cd + sz;
    }
    match exact_can_forward_x9(curr, next) {
        1 => true,
        2 => {
            let (na, cd) = (next.a as u64, curr.d as u64);
            if na + 16 > cd && na < cd + 8 {
                return false;
            }
            if next.code == OP_STORE_IDX {
                let nb = next.b as u64;
                if nb + 8 > cd && nb < cd + 8 {
                    return false;
                }
            }
            true
        }
        3 => {
            let (nb, cd) = (next.b as u64, curr.d as u64);
            nb + 32 <= cd || nb >= cd + 8
        }
        _ => false,
    }
}

pub(super) fn mark_block_targets(sc: &mut Scratch, block_first_ops: &[u32], fn_start: usize, len: usize) {
    sc.is_head[0] = true;
    for &b in block_first_ops {
        let bi = b as usize;
        if bi >= fn_start && bi < fn_start + len {
            sc.is_head[bi - fn_start] = true;
            sc.is_target[bi - fn_start] = true;
        }
    }
}

/// Disjoint mutable op-buffer pointer for parallel `optimize_reachable` (each live function owns `ops[s..e]`).

#[inline(always)]
pub(crate) fn target_block_of(op: &Op) -> Option<u32> {
    match op.code {
        OP_BR => Some(op.a),
        OP_JMPNZ | OP_JMPZ | OP_BR_OVF => Some(op.b),
        OP_JMP_EQ..=OP_JMP_SLE => Some(op.d),
        OP_CALL | OP_CALLIND | OP_CALLEXT if op.b & !LPAD_CATCH != 0 => Some((op.b & !LPAD_CATCH) - 1),
        _ => None,
    }
}

/// Fused single-pass pre-scan for `optimize_and_prune_reachable`: optionally strips `!may_unwind` landing pads,

/// Summary returned by fused Pass A slot classification (`classify_slots_fused`).
pub(super) struct PassAInfo {
    pub(super) max_off: usize,
    pub(super) has_copy: bool,
    pub(super) has_const: bool,
    pub(super) has_addi: bool,
    pub(super) has_icmp: bool,
    pub(super) has_ptridx: bool,
    pub(super) has_call: bool,
    pub(super) has_multi_bb: bool,
    pub(super) can_be_frameless: bool,
}

#[inline]
fn poison_bounded(sc: &mut Scratch, lo: usize, len: usize) {
    if lo < MAX_SLOT_TABLE {
        let hi = lo.saturating_add(len).min(MAX_SLOT_TABLE);
        sc.ensure_slot_cap(hi);
        sc.poison_range(lo, hi, sc.slots.len());
    }
}

/// Shared Pass A slot-table update for one non-slotless op: poisons `OP_FRAMEADDR`/`OP_COPYN` ranges,
/// classifies clean single-width (`1, 2, 4, 8` B) slots vs overlapping/poisoned accesses, and tracks `max_off`.
#[inline]
fn record_op_slots(sc: &mut Scratch, op: &Op, ep: u16, max_off: &mut usize) {
    match op.code {
        OP_FRAMEADDR => poison_bounded(sc, op.a as usize, 64),
        OP_COPYN => {
            let n = op.b.max(1) as usize;
            poison_bounded(sc, op.d as usize, n);
            poison_bounded(sc, op.a as usize, n);
        }
        _ => {}
    }
    let (acc, n) = op_accesses(op);
    for a in &acc[..n] {
        let off = slot_of(op, a.field) as usize;
        let sz = a.size as usize;
        if off >= MAX_SLOT_TABLE {
            continue;
        }
        let hi = off.saturating_add(sz).min(MAX_SLOT_TABLE);
        *max_off = (*max_off).max(hi);
        sc.ensure_slot_cap(hi);
        if off.saturating_add(sz) > MAX_SLOT_TABLE || sz > 8 || !sz.is_power_of_two() {
            sc.poison_range(off, hi, sc.slots.len());
            continue;
        }
        sc.touch(off);
        let cur = sc.slots[off].sz;
        if cur == sz as u8 {
            // Exact same clean width as prior accesses.
        } else if cur == 0 && (off + 1..off + sz).all(|k| sc.slots[k].epoch != ep || sc.slots[k].sz == 0) {
            sc.slots[off].sz = sz as u8;
            sc.clean_heads.push(off as u32);
            let cont = SlotMeta { epoch: ep, sz: 0xFE, _pad: 0, reads: 0, writes: 0 };
            sc.slots[off + 1..off + sz].fill(cont);
        } else {
            sc.poison_range(off, off + sz, sc.slots.len());
        }
        if a.input {
            sc.slots[off].reads = sc.slots[off].reads.saturating_add(1);
        } else {
            sc.slots[off].writes = sc.slots[off].writes.saturating_add(1);
        }
    }
}

/// Pass A slot classification on an op slice (used after Pass D1.5 compaction); returns discovered `max_off`.
pub(super) fn classify_slots(sc: &mut Scratch, ops: &[Op]) -> usize {
    let ep = sc.epoch;
    let mut max_off = 0usize;
    for op in ops {
        if !is_slotless_op(op.code) {
            record_op_slots(sc, op, ep, &mut max_off);
        }
    }
    max_off
}

/// Fused Pass A scan: discovers `max_off` (up to `MAX_SLOT_TABLE`), classifies clean vs poisoned scalar slots,
/// marks basic-block heads, and records `has_copy` / `has_icmp` / `has_ptridx` / `can_be_frameless` in one pass.
pub(super) fn classify_slots_fused(sc: &mut Scratch, ops: &[Op]) -> PassAInfo {
    let ep = sc.epoch;
    let len = ops.len();
    let mut max_off = 0usize;
    let mut has_copy = false;
    let mut has_const = false;
    let mut has_addi = false;
    let mut has_icmp = false;
    let mut has_ptridx = false;
    let mut has_call = false;
    let mut has_multi_bb = false;
    let mut can_be_frameless = ops[0].code == OP_PROLOGUE && (ops[0].flags & 7) == 0;
    for (i, op) in ops.iter().enumerate() {
        if i > 1 && sc.is_head[i] {
            has_multi_bb = true;
        }
        if i + 1 < len && ends_bb(op.code) {
            sc.is_head[i + 1] = true;
        }
        if i > 0 {
            if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) {
                has_call = true;
                can_be_frameless = false;
            } else if can_be_frameless
                && (!matches!(op.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR)
                    || matches!(
                        op.code,
                        OP_TAILCALL
                            | OP_TAILCALLIND
                            | OP_FRAMEADDR
                            | OP_COPYN
                            | OP_MEMCPY
                            | OP_TLSADDR
                            | OP_INSN
                            | OP_TRAP
                            | OP_PARAMSTK
                            | OP_ARGSTK
                            | OP_PARAMF
                            | OP_ARGF
                            | OP_RETVALF
                            | OP_VLD
                            | OP_VST
                            | OP_ZLD
                            | OP_ZST
                            | OP_ATOMIC_LOAD
                            | OP_ATOMIC_STORE
                            | OP_ATOMIC_XCHG
                            | OP_ATOMIC_CAS
                            | OP_FETCH_ADD..=OP_FETCH_NAND
                            | OP_SELECT
                            | OP_MULHU
                            | OP_MULHS
                            | OP_MADD
                            | OP_MSUB
                            | OP_RAW_A64
                            | OP_BITOP
                            | OP_SIMD64
                    ))
            {
                can_be_frameless = false;
            }
        }
        if is_slotless_op(op.code) {
            continue;
        }
        match op.code {
            OP_COPY => has_copy = true,
            OP_CONST if matches!(op.ty, TY_I8..=TY_I64 | TY_PTR) => has_const = true,
            OP_ADDI if (matches!(op.ty, TY_I64 | TY_PTR) && op.d != op.a) || op.b == 0 => has_addi = true,
            OP_SUBI | OP_ANDI | OP_ORI | OP_XORI | OP_SHLI | OP_LSHRI | OP_ASHRI if op.b == 0 => has_addi = true,
            OP_ICMP_EQ..=OP_ICMP_SLE => has_icmp = true,
            OP_PTRIDX => has_ptridx = true,
            _ => {}
        }
        record_op_slots(sc, op, ep, &mut max_off);
    }
    PassAInfo { max_off, has_copy, has_const, has_addi, has_icmp, has_ptridx, has_call, has_multi_bb, can_be_frameless }
}
