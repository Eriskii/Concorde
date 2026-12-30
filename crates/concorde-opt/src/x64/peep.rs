//! Post-regalloc x86_64 peephole optimizer (`peep::run`).
//!
//! Runs after `x64::regalloc::allocate` on physical-register `X64Func`:
//! - Pass 1 (per-block local):
//!   - Deletes `Nop` and self-moves (`Mov(r, r)`), plus immediately reversed `Mov(a, b); Mov(b, a)`.
//!   - Eliminates redundant `MovImm` when the destination GPR already holds the exact constant.
//!   - Canonicalizes `CmpImm(r, 0)` -> `Test(r, r)` (1 byte shorter, sets identical ZF/SF/PF/CF=0/OF=0,
//!     and macro-fuses with `Jcc` on Intel/AMD).
//!   - Eliminates redundant `Test(r, r)` immediately after flag-setting `Alu`/`AluImm` feeding `Jcc`/`SetCc`/`CMov`
//!     (enabling hardware macro-fusion of `sub r, 1; jne loop` into 1 uop!).
//!   - Eliminates no-op `AluImm(Add|Sub|Or|Xor, 0)` and `ShiftImm(0)` when flags are not read by the next inst.
//!   - Performs intra-block private `[rsp]` `X64Mem::Spill` store-to-load forwarding and redundant spill reload
//!     elimination (`Store(Spill(o), r) ... Load(d, Spill(o))` -> `Mov(d, r)` or deleted if `d == r`).
//! - Pass 2 (CFG cleanup):
//!   - Threads empty `Jmp(t)` trampoline blocks (cycle-guarded).
//!   - Removes fallthrough `Jmp(bi + 1)` and inverts `Jcc(cc, bi + 1); Jmp(other)` -> `Jcc(cc.invert(), other)`.

use concorde_cpu::FxMap;

use super::mir::{
    CALLEE_SAVED_GPR_MASK, RBP, RCX, RSP, SCRATCH_GPR, SCRATCH_XMM, X64AluOp, X64CallTarget, X64Cc,
    X64Func, X64Inst, X64Mem, X64MemSize, X64Reg, X64RegClass, X64ShiftOp, X64UnaryOp,
};

/// True if `inst` consumes EFLAGS set by an earlier instruction.
#[inline]
fn reads_flags(inst: &X64Inst) -> bool {
    matches!(
        inst,
        X64Inst::Jcc { .. }
            | X64Inst::JmpFcc { .. }
            | X64Inst::SetCc { .. }
            | X64Inst::SetFcc { .. }
            | X64Inst::CMov { .. }
            | X64Inst::CMovMem { .. }
            | X64Inst::AdcSbb { .. }
            | X64Inst::AdcSbbImm { .. }
    )
}

/// True if `inst` unconditionally overwrites all flags (or ends the block) without reading them first.
#[inline]
fn kills_all_flags(inst: &X64Inst) -> bool {
    inst.is_terminator()
        || matches!(
            inst,
            X64Inst::Alu { .. }
                | X64Inst::AluImm { .. }
                | X64Inst::AluMem { .. }
                | X64Inst::Cmp { .. }
                | X64Inst::CmpImm { .. }
                | X64Inst::CmpImm8 { .. }
                | X64Inst::CmpMem { .. }
                | X64Inst::CmpMemImm { .. }
                | X64Inst::Test { .. }
                | X64Inst::TestImm { .. }
                | X64Inst::TestMemImm { .. }
                | X64Inst::UComi { .. }
                | X64Inst::UComiMem { .. }
                | X64Inst::Call { .. }
        )
}

/// Whether the flags as they are before `rest` are read. Instructions that move values can stand between the one that
/// sets the flags and the one that reads them (`add`, `mov`, `adc`), so this looks as far as the next one that
/// certainly sets all of them. No flag lives across blocks.
fn flags_read(rest: &[X64Inst]) -> bool {
    for inst in rest {
        if reads_flags(inst) {
            return true;
        }
        if kills_all_flags(inst) {
            return false;
        }
    }
    false
}

/// Precomputes `out[i] == flags_read(&insts[i + 1..])` in a single `O(N)` backward sweep (reusing `out`'s buffer).
fn fill_flags_live_after(insts: &[X64Inst], out: &mut Vec<bool>) {
    out.clear();
    out.resize(insts.len(), false);
    let mut live = false;
    for (i, inst) in insts.iter().enumerate().rev() {
        out[i] = live;
        if reads_flags(inst) {
            live = true;
        } else if kills_all_flags(inst) {
            live = false;
        }
    }
}

/// Whether everything that reads the flags as they are before `rest` asks for a condition `ok` accepts.
fn flag_readers_all(rest: &[X64Inst], ok: impl Fn(X64Cc) -> bool) -> bool {
    for inst in rest {
        if reads_flags(inst) {
            if !consumed_cc(inst).is_some_and(&ok) {
                return false;
            }
        } else if kills_all_flags(inst) {
            return true;
        }
    }
    true
}

/// True if `Alu`/`AluImm` with `op` sets every flag needed by `cc` identically to `test dst, dst` (`ZF, SF, OF=0, CF=0`).
#[inline]
fn alu_flags_cover_cc(op: X64AluOp, cc: X64Cc) -> bool {
    match op {
        // Bitwise `and`/`or`/`xor` always clear OF=0, CF=0 and set ZF/SF/PF identically to `test dst, dst`.
        X64AluOp::And | X64AluOp::Or | X64AluOp::Xor => true,
        // `add`/`sub` set ZF and SF identically to `test dst, dst` (OF/CF reflect arithmetic overflow/carry).
        X64AluOp::Add | X64AluOp::Sub => matches!(cc, X64Cc::E | X64Cc::Ne | X64Cc::S | X64Cc::Ns),
    }
}

/// Kind of flag-setting producer whose flags already reflect `dst == 0` / `dst < 0`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FlagResKind {
    Alu(X64AluOp),
    Neg,
    Shift,
}

impl FlagResKind {
    #[inline]
    fn covers(self, cc: X64Cc) -> bool {
        match self {
            FlagResKind::Alu(op) => alu_flags_cover_cc(op, cc),
            FlagResKind::Neg | FlagResKind::Shift => matches!(cc, X64Cc::E | X64Cc::Ne | X64Cc::S | X64Cc::Ns),
        }
    }
}

#[inline]
fn flag_res_of_inst(inst: &X64Inst) -> Option<(X64Reg, bool, FlagResKind)> {
    match *inst {
        X64Inst::Alu { dst, is64, op, .. }
        | X64Inst::AluImm { dst, is64, op, .. }
        | X64Inst::AluMem { dst, is64, op, .. }
            if dst.is_phys() =>
        {
            Some((dst, is64, FlagResKind::Alu(op)))
        }
        X64Inst::Unary { dst, is64, op: X64UnaryOp::Neg, .. } if dst.is_phys() => Some((dst, is64, FlagResKind::Neg)),
        X64Inst::ShiftImm {
            dst,
            is64,
            op: X64ShiftOp::Shl | X64ShiftOp::Shr | X64ShiftOp::Sar,
            amt,
            ..
        } if dst.is_phys() && (amt & if is64 { 63 } else { 31 }) != 0 => Some((dst, is64, FlagResKind::Shift)),
        _ => None,
    }
}

/// Returns the `X64Cc` consumed by `inst` if it is a single flag-consumer (`Jcc`/`SetCc`/`CMov`).
#[inline]
fn consumed_cc(inst: &X64Inst) -> Option<X64Cc> {
    match *inst {
        X64Inst::Jcc { cc, .. } | X64Inst::SetCc { cc, .. } | X64Inst::CMov { cc, .. } | X64Inst::CMovMem { cc, .. } => {
            Some(cc)
        }
        _ => None,
    }
}

/// Invalidate cached GPR/XMM state for all registers defined or clobbered by `inst`.
fn invalidate_state(
    inst: &X64Inst,
    const_gprs: &mut [Option<(u64, bool)>; 16],
    zext_bits: &mut [u8; 16],
    spill_cache: &mut FxMap<i32, (X64Reg, X64MemSize)>,
) {
    let scratch = inst.scratch_use();
    let mut gpr_mask = inst.clobber_gpr_mask() | (scratch.0 as u16) << SCRATCH_GPR;
    let mut xmm_mask = inst.clobber_xmm_mask() | (scratch.1 as u16) << SCRATCH_XMM;

    let is_xmm_def = x64_is_xmm_def(inst);

    if let X64Inst::Call { ret_gpr_mask, ret_xmm_mask, .. } = *inst {
        gpr_mask |= ret_gpr_mask;
        xmm_mask |= ret_xmm_mask;
    } else if let X64Inst::ParCopy(moves) = inst {
        for m in moves {
            if m.dst.is_phys() {
                match m.class {
                    X64RegClass::Gpr => gpr_mask |= 1 << m.dst.phys_num(),
                    X64RegClass::Xmm => xmm_mask |= 1 << m.dst.phys_num(),
                }
            }
        }
    } else {
        inst.for_each_def(|d| {
            if d.is_phys() {
                if is_xmm_def {
                    xmm_mask |= 1 << d.phys_num();
                } else {
                    gpr_mask |= 1 << d.phys_num();
                }
            }
        });
    }

    for r in 0..16u8 {
        if (gpr_mask & (1 << r)) != 0 {
            const_gprs[r as usize] = None;
            zext_bits[r as usize] = 64;
        }
    }
    if gpr_mask != 0 || xmm_mask != 0 {
        spill_cache.retain(|_, &mut (reg, sz)| {
            if !reg.is_phys() {
                return false;
            }
            let bit = 1u16 << reg.phys_num();
            match sz.class() {
                X64RegClass::Gpr => (gpr_mask & bit) == 0,
                X64RegClass::Xmm => (xmm_mask & bit) == 0,
            }
        });
    }
}

/// Returns `Some((phys_gpr, max_bits))` when `inst` produces a GPR result guaranteed to have all bits `>= max_bits` zero.
#[inline]
fn inst_defines_zext_bits(inst: &X64Inst, prev_bits: &[u8; 16]) -> Option<(u8, u8)> {
    match *inst {
        X64Inst::MovImm { dst, is64, val } if dst.is_phys() => {
            let v = if is64 { val } else { val & 0xFFFF_FFFF };
            Some((dst.phys_num(), (64 - v.leading_zeros()) as u8))
        }
        X64Inst::SetCc { dst, .. }
        | X64Inst::SetFcc { dst, .. }
        | X64Inst::AtomicCas { dst_ok: dst, .. }
            if dst.is_phys() =>
        {
            Some((dst.phys_num(), 1))
        }
        X64Inst::Load { dst, size: X64MemSize::U8, .. } if dst.is_phys() => Some((dst.phys_num(), 8)),
        X64Inst::Load { dst, size: X64MemSize::U16, .. } if dst.is_phys() => Some((dst.phys_num(), 16)),
        X64Inst::Load { dst, size: X64MemSize::U32, .. } if dst.is_phys() => Some((dst.phys_num(), 32)),
        X64Inst::Extend { dst, signed: false, src_bits, .. } if dst.is_phys() => Some((dst.phys_num(), src_bits)),
        X64Inst::Unary { dst, op: X64UnaryOp::Bswap16, .. } if dst.is_phys() => Some((dst.phys_num(), 16)),
        X64Inst::Unary { dst, op: X64UnaryOp::Lzcnt | X64UnaryOp::Tzcnt | X64UnaryOp::TzcntNz | X64UnaryOp::Popcnt, .. }
            if dst.is_phys() =>
        {
            Some((dst.phys_num(), 7))
        }
        X64Inst::VecAnyTrue { dst, .. } if dst.is_phys() => Some((dst.phys_num(), 16)),
        X64Inst::VecFirstTrue { dst, .. } if dst.is_phys() => Some((dst.phys_num(), 5)),
        X64Inst::VecExtract { dst, elem, .. } if dst.is_phys() => match elem {
            crate::ir::VecElem::I8 => Some((dst.phys_num(), 8)),
            crate::ir::VecElem::I16 => Some((dst.phys_num(), 16)),
            crate::ir::VecElem::I32 => Some((dst.phys_num(), 32)),
            _ => None,
        },
        X64Inst::AluImm { dst, is64, op: X64AluOp::And, lhs, imm } if dst.is_phys() => {
            let lhs_b = if lhs.is_phys() { prev_bits[lhs.phys_num() as usize] } else { 64 };
            if imm >= 0 {
                let mb = (32 - (imm as u32).leading_zeros()) as u8;
                Some((dst.phys_num(), lhs_b.min(mb)))
            } else if !is64 {
                Some((dst.phys_num(), lhs_b.min(32)))
            } else {
                None
            }
        }
        X64Inst::AluImm { dst, is64: true, op: X64AluOp::Or | X64AluOp::Xor, lhs, imm }
            if dst.is_phys() && imm >= 0 =>
        {
            let lhs_b = if lhs.is_phys() { prev_bits[lhs.phys_num() as usize] } else { 64 };
            let mb = (32 - (imm as u32).leading_zeros()) as u8;
            let res = lhs_b.max(mb);
            (res < 64).then_some((dst.phys_num(), res))
        }
        X64Inst::AluMem { dst, is64: true, op: X64AluOp::And, lhs, .. } if dst.is_phys() => {
            let lhs_b = if lhs.is_phys() { prev_bits[lhs.phys_num() as usize] } else { 64 };
            (lhs_b < 64).then_some((dst.phys_num(), lhs_b))
        }
        X64Inst::ShiftImm { dst, is64, op: X64ShiftOp::Shr, lhs, amt } if dst.is_phys() => {
            let lhs_b = if lhs.is_phys() { prev_bits[lhs.phys_num() as usize] } else { 64 };
            if is64 {
                Some((dst.phys_num(), lhs_b.saturating_sub(amt & 63)))
            } else {
                Some((dst.phys_num(), lhs_b.min(32).saturating_sub(amt & 31)))
            }
        }
        X64Inst::ShiftCl { dst, is64, op: X64ShiftOp::Shr, lhs, .. } if dst.is_phys() => {
            let lhs_b = if lhs.is_phys() { prev_bits[lhs.phys_num() as usize] } else { 64 };
            let res = if is64 { lhs_b } else { lhs_b.min(32) };
            (res < 64).then_some((dst.phys_num(), res))
        }
        X64Inst::BmiShift { dst, is64, op: X64ShiftOp::Shr, lhs, .. } if dst.is_phys() => {
            let lb = if lhs.is_phys() { prev_bits[lhs.phys_num() as usize] } else { 64 };
            let res = if is64 { lb } else { lb.min(32) };
            (res < 64).then_some((dst.phys_num(), res))
        }
        X64Inst::Alu { dst, is64: true, op: X64AluOp::And, lhs, rhs } if dst.is_phys() => {
            let lb = if lhs.is_phys() { prev_bits[lhs.phys_num() as usize] } else { 64 };
            let rb = if rhs.is_phys() { prev_bits[rhs.phys_num() as usize] } else { 64 };
            let mb = lb.min(rb);
            (mb < 64).then_some((dst.phys_num(), mb))
        }
        X64Inst::Alu { dst, is64: true, op: X64AluOp::Or | X64AluOp::Xor, lhs, rhs } if dst.is_phys() => {
            let lb = if lhs.is_phys() { prev_bits[lhs.phys_num() as usize] } else { 64 };
            let rb = if rhs.is_phys() { prev_bits[rhs.phys_num() as usize] } else { 64 };
            let mb = lb.max(rb);
            (mb < 64).then_some((dst.phys_num(), mb))
        }
        X64Inst::CMov { dst, is64: true, fval, tval, .. } if dst.is_phys() => {
            let fb = if fval.is_phys() { prev_bits[fval.phys_num() as usize] } else { 64 };
            let tb = if tval.is_phys() { prev_bits[tval.phys_num() as usize] } else { 64 };
            let mb = fb.max(tb);
            (mb < 64).then_some((dst.phys_num(), mb))
        }
        X64Inst::Alu { dst, is64: false, .. }
        | X64Inst::AluImm { dst, is64: false, .. }
        | X64Inst::AluMem { dst, is64: false, .. }
        | X64Inst::Imul { dst, is64: false, .. }
        | X64Inst::ImulMem { dst, is64: false, .. }
        | X64Inst::ImulImm { dst, is64: false, .. }
        | X64Inst::ImulMemImm { dst, is64: false, .. }
        | X64Inst::ShiftImm { dst, is64: false, .. }
        | X64Inst::ShiftCl { dst, is64: false, .. }
        | X64Inst::Andn { dst, is64: false, .. }
        | X64Inst::BmiShift { dst, is64: false, .. }
        | X64Inst::Bzhi { dst, is64: false, .. }
        | X64Inst::Rorx { dst, is64: false, .. }
        | X64Inst::ShldShrdImm { dst, is64: false, .. }
        | X64Inst::Unary { dst, is64: false, .. }
        | X64Inst::AdcSbb { dst, is64: false, .. }
        | X64Inst::AdcSbbImm { dst, is64: false, .. }
        | X64Inst::CMov { dst, is64: false, .. }
        | X64Inst::CMovMem { dst, is64: false, .. }
        | X64Inst::MovGprXmm { dst, is64: false, to_xmm: false, .. }
            if dst.is_phys() =>
        {
            Some((dst.phys_num(), 32))
        }
        _ => None,
    }
}

/// True if `inst` never modifies RFLAGS (`sub r, N; <inst>; jne` can sink `sub` past `<inst>` safely!).
#[inline]
fn preserves_flags(inst: &X64Inst) -> bool {
    matches!(
        inst,
        X64Inst::Mov { .. }
            | X64Inst::Lea { .. }
            | X64Inst::Load { .. }
            | X64Inst::Store { .. }
            | X64Inst::StoreImm { .. }
            | X64Inst::Prefetch { .. }
            | X64Inst::BmiShift { .. }
            | X64Inst::Rorx { .. }
            | X64Inst::Mulx { .. }
            | X64Inst::MovGprXmm { .. }
            | X64Inst::FltBin { .. }
            | X64Inst::FltBinMem { .. }
            | X64Inst::Fma { .. }
            | X64Inst::FltMinMax { .. }
            | X64Inst::FltMinMaxMem { .. }
            | X64Inst::FltUn { .. }
            | X64Inst::FpCvt { .. }
            | X64Inst::VecConst { .. }
            | X64Inst::VecConst128 { .. }
            | X64Inst::VecSplat { .. }
            | X64Inst::VecBin { .. }
            | X64Inst::VecBinMem { .. }
            | X64Inst::VecUn { .. }
            | X64Inst::VecBsl { .. }
            | X64Inst::VecBlendv { .. }
            | X64Inst::VecExtract { .. }
            | X64Inst::VecInsert { .. }
            | X64Inst::VecUnpackLo64 { .. }
            | X64Inst::VecAndNot { .. }
            | X64Inst::VecRot32Imm { .. }
            | X64Inst::GlobalAddr { .. }
            | X64Inst::TlsAddr { .. }
    ) || matches!(inst, X64Inst::MovImm { is64, val, .. } if *val != 0 && (*is64 || (*val as u32) != 0))
}

/// True if `inst` reads or writes physical GPR `r` (class-aware via `phys_rw_masks`, never confusing XMM0 with RAX!).
fn inst_touches_gpr(inst: &X64Inst, r: u8) -> bool {
    ((x64_gpr_use_mask(inst) | x64_gpr_def_mask(inst)) & (1u16 << r)) != 0
}

/// Sinks a matching `AluImm(Sub|Add|And|Or|Xor, r, imm)` past flag-preserving independent instructions immediately
/// before `Test(r, r); Jcc(E|Ne, target)` and deletes `Test(r, r)` to unlock macro-fused `sub r, N; jne loop`!
/// True if RFLAGS set at `idx` may be consumed by any subsequent instruction in the same block.
fn flags_live_after_x64(insts: &[X64Inst], idx: usize) -> bool {
    for inst in &insts[idx + 1..] {
        match inst {
            X64Inst::Nop => continue,
            X64Inst::Jcc { .. }
            | X64Inst::SetCc { .. }
            | X64Inst::CMov { .. }
            | X64Inst::CMovMem { .. }
            | X64Inst::AdcSbb { .. }
            | X64Inst::AdcSbbImm { .. } => {
                return true;
            }
            other if preserves_flags(other) => continue,
            _ => return false,
        }
    }
    false
}

/// Restores hardware x86_64/Rosetta macro-op fusion (`cmp`/`test`/`ptest` + `jcc` -> 1 µop) by hoisting up to
/// 2 intervening flag-preserving `Mov(Gpr|Xmm)`/`Lea`/non-zero `MovImm` ops above `Cmp`/`Test`/`PTest` when none
/// of their GPR/XMM defs collide with the flag-setter's inputs.
fn fuse_macro_op_jcc(insts: &mut [X64Inst]) {
    let n = insts.len();
    if n < 3 {
        return;
    }
    let jcc_idx = if matches!(insts[n - 1], X64Inst::Jcc { .. }) {
        n - 1
    } else if matches!(insts[n - 1], X64Inst::Jmp(_) | X64Inst::Ret { .. })
        && matches!(insts[n - 2], X64Inst::Jcc { .. })
    {
        n - 2
    } else {
        return;
    };
    if jcc_idx < 2 {
        return;
    }
    let is_hoistable = |inst: &X64Inst| -> bool {
        matches!(inst, X64Inst::Mov { .. } | X64Inst::Lea { .. })
            || matches!(inst, X64Inst::MovImm { is64, val, .. } if *val != 0 && (*is64 || (*val as u32) != 0))
    };
    let is_cmp_test = |inst: &X64Inst| -> bool {
        matches!(
            inst,
            X64Inst::Cmp { .. }
                | X64Inst::CmpImm { .. }
                | X64Inst::CmpImm8 { .. }
                | X64Inst::CmpMem { .. }
                | X64Inst::CmpMemImm { .. }
                | X64Inst::Test { .. }
                | X64Inst::TestImm { .. }
                | X64Inst::TestMemImm { .. }
                | X64Inst::PTest { .. }
        )
    };
    if !is_hoistable(&insts[jcc_idx - 1]) {
        return;
    }
    let flag_idx = if is_cmp_test(&insts[jcc_idx - 2]) {
        jcc_idx - 2
    } else if jcc_idx >= 3 && is_hoistable(&insts[jcc_idx - 2]) && is_cmp_test(&insts[jcc_idx - 3]) {
        jcc_idx - 3
    } else {
        return;
    };
    let flag_setter = &insts[flag_idx];
    let f_gpr_use = x64_gpr_use_mask(flag_setter);
    let f_xmm_use = x64_xmm_use_mask(flag_setter);
    // `Cmp`/`Test`/`PTest` defines no GPRs or XMMs, so sinking it right before `Jcc` is safe iff no hoisted
    // instruction defines any GPR or XMM read by `flag_setter`.
    let can_hoist = insts[flag_idx + 1..jcc_idx].iter().all(|mid| {
        (x64_gpr_def_mask(mid) & f_gpr_use) == 0 && (x64_xmm_def_mask(mid) & f_xmm_use) == 0
    });
    if can_hoist {
        insts[flag_idx..jcc_idx].rotate_left(1);
    }
}

fn fuse_sink_sub_jcc(insts: &mut Vec<X64Inst>) {
    let n = insts.len();
    if n < 3 {
        return;
    }
    let test_idx = if n >= 3
        && matches!(insts[n - 1], X64Inst::Jmp(_) | X64Inst::Ret { .. })
        && matches!(
            insts[n - 2],
            X64Inst::Jcc { cc: X64Cc::E | X64Cc::Ne | X64Cc::S | X64Cc::Ns, .. }
        )
        && matches!(insts[n - 3], X64Inst::Test { lhs, rhs, .. } if lhs == rhs && lhs.is_phys())
    {
        n - 3
    } else if matches!(
        insts[n - 1],
        X64Inst::Jcc { cc: X64Cc::E | X64Cc::Ne | X64Cc::S | X64Cc::Ns, .. }
    ) && matches!(insts[n - 2], X64Inst::Test { lhs, rhs, .. } if lhs == rhs && lhs.is_phys())
    {
        n - 2
    } else {
        return;
    };
    let (X64Inst::Test { is64, lhs, .. }, X64Inst::Jcc { cc, .. }) = (insts[test_idx].clone(), insts[test_idx + 1].clone())
    else {
        return;
    };
    let r = lhs.phys_num();
    let lo = test_idx.saturating_sub(8);
    let mut cand = None;
    let mut written_between = 0u16;
    for k in (lo..test_idx).rev() {
        match insts[k] {
            X64Inst::AluImm { dst, is64: a64, op, lhs: al, .. }
                if dst == lhs && al == lhs && a64 == is64 && alu_flags_cover_cc(op, cc) =>
            {
                cand = Some(k);
                break;
            }
            X64Inst::Alu { dst, is64: a64, op, lhs: al, rhs }
                if dst == lhs
                    && al == lhs
                    && a64 == is64
                    && alu_flags_cover_cc(op, cc)
                    && rhs.is_phys()
                    && (written_between & (1u16 << rhs.phys_num())) == 0 =>
            {
                cand = Some(k);
                break;
            }
            X64Inst::ShiftImm {
                dst,
                is64: s64,
                op: X64ShiftOp::Shl | X64ShiftOp::Shr | X64ShiftOp::Sar,
                lhs: sl,
                amt,
            } if dst == lhs
                && sl == lhs
                && s64 == is64
                && (amt & if s64 { 63 } else { 31 }) != 0 =>
            {
                cand = Some(k);
                break;
            }
            X64Inst::Unary { dst, is64: u64_w, op: X64UnaryOp::Neg, src }
                if dst == lhs && src == lhs && u64_w == is64 =>
            {
                cand = Some(k);
                break;
            }
            _ => {
                // `insts[k]` is a pure register op moving BELOW `k+1..test_idx` (where `Test` already overwrites
                // RFLAGS), so intervening instructions may clobber flags freely — they only must not read flags,
                // transfer control, or touch `r`!
                if reads_flags(&insts[k])
                    || insts[k].is_terminator()
                    || matches!(insts[k], X64Inst::Call { .. } | X64Inst::ParCopy(_))
                    || inst_touches_gpr(&insts[k], r)
                {
                    break;
                }
                written_between |= x64_gpr_def_mask(&insts[k]);
            }
        }
    }
    if let Some(k) = cand {
        // Rotate `insts[k]` right into `test_idx - 1` and remove `Test` at `test_idx`!
        insts[k..test_idx].rotate_left(1);
        insts.remove(test_idx);
    }
}

/// Returns true if `inst`'s explicit `for_each_def` registers are XMM (not GPR).
#[inline]
fn x64_is_xmm_def(inst: &X64Inst) -> bool {
    (super::check::phys_rw_masks(inst, true).1 >> 16) != 0
        && !matches!(inst, X64Inst::Call { .. } | X64Inst::ParCopy(_))
}

#[inline]
fn x64_gpr_def_mask(inst: &X64Inst) -> u16 {
    (super::check::phys_rw_masks(inst, true).1 as u16)
        | inst.clobber_gpr_mask()
        | (inst.scratch_use().0 as u16) << SCRATCH_GPR
}

/// Computes the exact set of physical GPRs read by `inst` (explicit operands + implicit fixed regs).
#[inline]
fn x64_gpr_use_mask(inst: &X64Inst) -> u16 {
    super::check::phys_rw_masks(inst, true).0 as u16
}

#[derive(Default)]
struct PeepScratch {
    blk_gen: Vec<u16>,
    edge_ranges: Vec<(u32, u32)>,
    live_edges: Vec<(u32, u16)>,
    exit_const_gprs: Vec<[Option<(u64, bool)>; 16]>,
    exit_zext_bits: Vec<[u8; 16]>,
    exit_spill_cache: Vec<FxMap<i32, (X64Reg, X64MemSize)>>,
    flags_live_after: Vec<bool>,
    exit_copy: Vec<[u8; 16]>,
}

thread_local! {
    static PEEP_SCRATCH: std::cell::RefCell<PeepScratch> = std::cell::RefCell::new(PeepScratch::default());
}

/// Computes exact cross-block live-in physical GPR bitmasks (`bits 0..=15`) for `X64Func` via 1-pass precomputed
/// per-block `(gen, edges)` summary (mathematically identical to per-instruction backward fixed-point, 5–10× faster!).
fn compute_live_in_gpr_x64(mf: &X64Func) -> Vec<u16> {
    let nb = mf.blocks.len();
    let mut live_in = vec![0u16; nb];
    if nb == 0 {
        return live_in;
    }
    PEEP_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        s.blk_gen.clear();
        s.blk_gen.resize(nb, 0);
        s.edge_ranges.clear();
        s.edge_ranges.resize(nb, (0, 0));
        s.live_edges.clear();

        // 1-pass forward summary over every block: composes `(gen, kill)` and records filtered successor edges!
        for bi in 0..nb {
            let blk = &mf.blocks[bi];
            let insts = &blk.insts;
            let edge_lo = s.live_edges.len() as u32;
            let mut gen_m = 0u16;
            let mut kill = 0u16;
            let mut terminated = false;
            for inst in insts {
                match *inst {
                    X64Inst::Nop => continue,
                    X64Inst::ParCopy(_) => {
                        gen_m |= !kill;
                        kill = 0xFFFF;
                        terminated = true;
                        break;
                    }
                    X64Inst::Ret { ret_gpr_mask, .. } => {
                        gen_m |= ret_gpr_mask & !kill;
                        kill = 0xFFFF;
                        terminated = true;
                        break;
                    }
                    X64Inst::TailCall { target, arg_gpr_mask, .. } => {
                        let mut m = arg_gpr_mask;
                        if let X64CallTarget::Indirect(r) = target
                            && r.is_phys()
                            && r.phys_num() < 16
                        {
                            m |= 1u16 << r.phys_num();
                        }
                        gen_m |= m & !kill;
                        kill = 0xFFFF;
                        terminated = true;
                        break;
                    }
                    X64Inst::Trap => {
                        kill = 0xFFFF;
                        terminated = true;
                        break;
                    }
                    X64Inst::Jmp(t) => {
                        if !kill != 0 {
                            s.live_edges.push((t, !kill));
                        }
                        kill = 0xFFFF;
                        terminated = true;
                        break;
                    }
                    X64Inst::Jcc { target, .. } | X64Inst::JmpFcc { target, .. } => {
                        if !kill != 0 {
                            s.live_edges.push((target, !kill));
                        }
                        continue;
                    }
                    X64Inst::JmpTable { idx, tmp, ref targets } => {
                        if idx.is_phys() && idx.phys_num() < 16 {
                            gen_m |= (1u16 << idx.phys_num()) & !kill;
                        }
                        let mut edge_mask = !kill;
                        if tmp.is_phys() && tmp.phys_num() < 16 {
                            edge_mask &= !(1u16 << tmp.phys_num());
                        }
                        if edge_mask != 0 {
                            for &t in targets {
                                s.live_edges.push((t, edge_mask));
                            }
                        }
                        kill = 0xFFFF;
                        terminated = true;
                        break;
                    }
                    X64Inst::Call { target, arg_gpr_mask, lpad, .. } => {
                        let mut use_m = arg_gpr_mask;
                        if let X64CallTarget::Indirect(r) = target
                            && r.is_phys()
                            && r.phys_num() < 16
                        {
                            use_m |= 1u16 << r.phys_num();
                        }
                        gen_m |= use_m & !kill;
                        let clob = inst.clobber_gpr_mask();
                        let pass = !kill & !clob;
                        if let Some(lp) = lpad {
                            let lp_mask = pass & CALLEE_SAVED_GPR_MASK;
                            if lp_mask != 0 {
                                s.live_edges.push((lp, lp_mask));
                            }
                        }
                        kill |= clob;
                        continue;
                    }
                    _ => {}
                }
                gen_m |= x64_gpr_use_mask(inst) & !kill;
                kill |= x64_gpr_def_mask(inst);
            }
            if !terminated && !kill != 0 {
                let pass = !kill;
                if bi + 1 < nb {
                    s.live_edges.push(((bi + 1) as u32, pass));
                } else {
                    gen_m |= pass;
                }
                for &succ in &blk.succs {
                    s.live_edges.push((succ, pass));
                }
            }
            s.blk_gen[bi] = gen_m;
            live_in[bi] = gen_m;
            s.edge_ranges[bi] = (edge_lo, s.live_edges.len() as u32);
        }

        // 1-block / edge-free fast exit (zero fixed-point iterations!).
        if s.live_edges.is_empty() {
            return;
        }

        // Pure bitmask fixed-point over compact `(target, filter_mask)` edges (zero instruction decoding!).
        let mut converged = false;
        for _iter in 0..32 {
            let mut changed = false;
            for bi in (0..nb).rev() {
                let mut m = s.blk_gen[bi];
                let (lo, hi) = s.edge_ranges[bi];
                for &(tgt, mask) in &s.live_edges[lo as usize..hi as usize] {
                    let tl = live_in.get(tgt as usize).copied().unwrap_or(0xFFFF);
                    m |= tl & mask;
                }
                if m != live_in[bi] {
                    live_in[bi] = m;
                    changed = true;
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }
        if !converged {
            live_in.fill(0xFFFF);
        }
        if s.live_edges.capacity() > 16_384 {
            s.live_edges = Vec::new();
            s.blk_gen = Vec::new();
            s.edge_ranges = Vec::new();
        }
    });
    live_in
}

/// Rewrites ONLY untied GPR read operands of `inst` using `copy_src` (`d -> s`).
/// Never touches tied 2-address `lhs`/`fval`, fixed implicit regs, or `TailCall::Indirect` (epilogue restores callee-saved regs before `jmp r`).
fn rewrite_safe_gpr_uses_x64(inst: &mut X64Inst, copy_src: &[u8; 16]) {
    let sub = |r: &mut X64Reg| {
        if r.is_phys() {
            let p = r.phys_num() as usize;
            if p < 16 && copy_src[p] != u8::MAX {
                *r = X64Reg::phys(copy_src[p]);
            }
        }
    };
    let sub_mem = |mem: &mut X64Mem| match mem {
        X64Mem::BaseDisp { base, .. } => sub(base),
        X64Mem::Sib { base, idx, .. } => {
            sub(base);
            if idx.is_phys() {
                let p = idx.phys_num() as usize;
                if p < 16 && copy_src[p] != u8::MAX && copy_src[p] != RSP {
                    *idx = X64Reg::phys(copy_src[p]);
                }
            }
        }
        _ => {}
    };
    match inst {
        X64Inst::Lea { mem, .. }
        | X64Inst::Load { mem, .. }
        | X64Inst::AluMem { mem, .. }
        | X64Inst::ImulMem { mem, .. }
        | X64Inst::ImulMemImm { mem, .. }
        | X64Inst::CMovMem { mem, .. }
        | X64Inst::FltBinMem { mem, .. }
        | X64Inst::FltMinMaxMem { mem, .. }
        | X64Inst::UComiMem { mem, .. }
        | X64Inst::VecBinMem { mem, .. }
        | X64Inst::Prefetch { mem, .. } => sub_mem(mem),
        X64Inst::Store { src, size, mem } => {
            sub_mem(mem);
            if size.class() == X64RegClass::Gpr {
                sub(src);
            }
        }
        X64Inst::Alu { op, lhs, rhs, .. } if !(*lhs == *rhs && matches!(op, X64AluOp::Xor | X64AluOp::Sub)) => {
            sub(rhs)
        }
        X64Inst::Imul { rhs, .. }
        | X64Inst::MulHi { rhs, .. }
        | X64Inst::DivMod { rhs, .. }
        | X64Inst::ShldShrdImm { src: rhs, .. } => sub(rhs),
        X64Inst::AdcSbb { is_sub, lhs, rhs, .. } if !(*is_sub && *lhs == *rhs) => sub(rhs),
        X64Inst::ImulImm { src, .. }
        | X64Inst::Rorx { src, .. }
        | X64Inst::Extend { src, .. }
        | X64Inst::IntToFlt { src, .. }
        | X64Inst::CmpImm { lhs: src, .. }
        | X64Inst::CmpImm8 { lhs: src, .. }
        | X64Inst::TestImm { lhs: src, .. }
        | X64Inst::BtImm { lhs: src, .. }
        | X64Inst::CMov { tval: src, .. }
        | X64Inst::AtomicLoad { ptr: src, .. }
        | X64Inst::JmpTable { idx: src, .. } => sub(src),
        X64Inst::Unary { op, src, .. }
            if matches!(
                op,
                X64UnaryOp::Lzcnt
                    | X64UnaryOp::Tzcnt
                    | X64UnaryOp::TzcntNz
                    | X64UnaryOp::Popcnt
                    | X64UnaryOp::BitRev
                    | X64UnaryOp::Blsr
                    | X64UnaryOp::Blsi
                    | X64UnaryOp::Blsmsk
            ) =>
        {
            sub(src)
        }
        X64Inst::MovGprXmm { src, to_xmm: true, .. } => sub(src),
        X64Inst::CmpMem { lhs, mem, .. } => {
            sub(lhs);
            sub_mem(mem);
        }
        X64Inst::AluToMem { mem, src, .. } => {
            sub(src);
            sub_mem(mem);
        }
        X64Inst::CmpMemImm { mem, .. }
        | X64Inst::TestMemImm { mem, .. }
        | X64Inst::StoreImm { mem, .. }
        | X64Inst::AluToMemImm { mem, .. } => {
            sub_mem(mem);
        }
        X64Inst::Cmp { lhs, rhs, .. }
        | X64Inst::Test { lhs, rhs, .. }
        | X64Inst::Bt { lhs, bit: rhs, .. }
        | X64Inst::Andn { not_lhs: lhs, rhs, .. }
        | X64Inst::BmiShift { lhs, rhs, .. }
        | X64Inst::Bzhi { src: lhs, idx: rhs, .. }
        | X64Inst::MemCpy { dst: lhs, src: rhs, .. }
        | X64Inst::AtomicStore { ptr: lhs, val: rhs, .. }
        | X64Inst::AtomicRmw { ptr: lhs, val: rhs, .. }
        | X64Inst::AtomicCas { ptr: lhs, desired: rhs, .. } => {
            sub(lhs);
            sub(rhs);
        }
        X64Inst::Mulx { rhs, .. } => sub(rhs),
        X64Inst::Call { target: X64CallTarget::Indirect(r), .. } => sub(r),
        // NEVER rewrite `TailCall::Indirect(r)` — epilogue restores callee-saved regs before `jmp r`!
        _ => {}
    }
}

/// Returns mutable destination GPR for strictly UNTIED single-GPR-def x86_64 instructions.
fn untied_gpr_dst_mut_x64(inst: &mut X64Inst) -> Option<&mut X64Reg> {
    match inst {
        X64Inst::MovImm { dst, .. }
        | X64Inst::Lea { dst, .. }
        | X64Inst::GlobalAddr { dst, .. }
        | X64Inst::TlsAddr { dst, .. }
        | X64Inst::ImulImm { dst, .. }
        | X64Inst::ImulMemImm { dst, .. }
        | X64Inst::Bzhi { dst, .. }
        | X64Inst::Extend { dst, .. }
        | X64Inst::SetCc { dst, .. }
        | X64Inst::SetFcc { dst, .. }
        | X64Inst::FltToInt { dst, .. } => Some(dst),
        X64Inst::Mov { dst, class: X64RegClass::Gpr, .. } => Some(dst),
        X64Inst::MovGprXmm { dst, to_xmm: false, .. }
        | X64Inst::VecAnyTrue { dst, .. }
        | X64Inst::VecFirstTrue { dst, .. } => Some(dst),
        X64Inst::Load { dst, size, .. } if size.class() == X64RegClass::Gpr => Some(dst),
        X64Inst::Unary { dst, op, .. }
            if matches!(
                op,
                X64UnaryOp::Lzcnt
                    | X64UnaryOp::Tzcnt
                    | X64UnaryOp::TzcntNz
                    | X64UnaryOp::Popcnt
                    | X64UnaryOp::BitRev
                    | X64UnaryOp::Blsr
                    | X64UnaryOp::Blsi
                    | X64UnaryOp::Blsmsk
            ) =>
        {
            Some(dst)
        }
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct ForwardPredsX64 {
    preds: [u32; 4],
    len: u8,
}

impl ForwardPredsX64 {
    const EMPTY: Self = Self { preds: [0; 4], len: 0 };
}

/// Computes forward-DAG clean predecessors (`1..=4` preds `p < bi`) iff `bi > 0`, `bi` is NOT a landing pad,
/// every incoming CFG edge `p` satisfies `p < bi`, and every `p` has no GPR/memory writes after its first branch
/// (enabling single-pred inheritance AND multi-pred diamond intersection for `const_gprs`/`zext32`/`spill_cache`/`copy_src`!).
fn compute_forward_preds_x64(mf: &X64Func) -> Vec<ForwardPredsX64> {
    let nb = mf.blocks.len();
    let mut fp = vec![ForwardPredsX64::EMPTY; nb];
    let mut invalid = vec![false; nb];
    let mut is_lpad = vec![false; nb];
    let mut clean_pred = vec![true; nb];

    let add_edge = |fp: &mut [ForwardPredsX64], invalid: &mut [bool], from: usize, to: usize| {
        if to >= nb || invalid[to] {
            return;
        }
        let f = from as u32;
        if from >= to {
            invalid[to] = true;
            return;
        }
        let entry = &mut fp[to];
        for k in 0..entry.len as usize {
            if entry.preds[k] == f {
                return;
            }
        }
        if (entry.len as usize) < 4 {
            entry.preds[entry.len as usize] = f;
            entry.len += 1;
        } else {
            invalid[to] = true;
        }
    };

    for bi in 0..nb {
        let insts = &mf.blocks[bi].insts;
        let mut saw_branch = false;
        for inst in insts {
            match inst {
                X64Inst::Jmp(t) => {
                    saw_branch = true;
                    add_edge(&mut fp, &mut invalid, bi, *t as usize);
                }
                X64Inst::Jcc { target, .. } | X64Inst::JmpFcc { target, .. } => {
                    saw_branch = true;
                    add_edge(&mut fp, &mut invalid, bi, *target as usize);
                }
                X64Inst::JmpTable { targets, .. } => {
                    saw_branch = true;
                    for &t in targets {
                        add_edge(&mut fp, &mut invalid, bi, t as usize);
                    }
                }
                X64Inst::Call { lpad: Some(lp), .. } => {
                    let lpi = *lp as usize;
                    if lpi < nb {
                        is_lpad[lpi] = true;
                        invalid[lpi] = true;
                    }
                    if saw_branch {
                        clean_pred[bi] = false;
                    }
                }
                _ => {
                    if saw_branch
                        && (x64_gpr_def_mask(inst) != 0
                            || x64_is_xmm_def(inst)
                            || matches!(
                                inst,
                                X64Inst::Call { .. }
                                    | X64Inst::ParCopy(_)
                                    | X64Inst::Store { .. }
                                    | X64Inst::StoreImm { .. }
                                    | X64Inst::AluToMem { .. }
                                    | X64Inst::AluToMemImm { .. }
                                    | X64Inst::SlotCopy { .. }
                                    | X64Inst::MemCpy { .. }
                                    | X64Inst::AtomicStore { .. }
                                    | X64Inst::AtomicRmw { .. }
                                    | X64Inst::AtomicCas { .. }
                            ))
                    {
                        clean_pred[bi] = false;
                    }
                }
            }
        }
        let falls_through = !matches!(
            insts.last(),
            Some(X64Inst::Jmp(_) | X64Inst::JmpTable { .. } | X64Inst::Ret { .. } | X64Inst::TailCall { .. } | X64Inst::Trap)
        );
        if falls_through && bi + 1 < nb {
            add_edge(&mut fp, &mut invalid, bi, bi + 1);
        }
    }

    for bi in 0..nb {
        if bi == 0 || is_lpad[bi] || invalid[bi] {
            fp[bi].len = 0;
            continue;
        }
        let ok = (0..fp[bi].len as usize).all(|k| clean_pred[fp[bi].preds[k] as usize]);
        if !ok {
            fp[bi].len = 0;
        }
    }
    fp
}

fn compute_exit_copy_x64(insts: &[X64Inst], mut copy_src: [u8; 16]) -> [u8; 16] {
    let kill_copy = |copy_src: &mut [u8; 16], mask: u16| {
        for r in 0..16u8 {
            if (mask & (1u16 << r)) != 0 {
                copy_src[r as usize] = u8::MAX;
            }
        }
        for slot in copy_src.iter_mut() {
            if *slot < 16 && (mask & (1u16 << *slot)) != 0 {
                *slot = u8::MAX;
            }
        }
    };
    for inst in insts {
        if matches!(inst, X64Inst::Nop) {
            continue;
        }
        if let X64Inst::Mov { dst, src, class: X64RegClass::Gpr } = *inst
            && dst.is_phys()
            && src.is_phys()
        {
            let d = dst.phys_num();
            let mut s = src.phys_num();
            if (s as usize) < 16 && copy_src[s as usize] != u8::MAX {
                s = copy_src[s as usize];
            }
            kill_copy(&mut copy_src, 1u16 << d);
            if d != s && d != RSP && d != RBP && d != SCRATCH_GPR && s != RSP && s != RBP && s != SCRATCH_GPR {
                copy_src[d as usize] = s;
            }
            continue;
        }
        if matches!(inst, X64Inst::ParCopy(_)) {
            copy_src.fill(u8::MAX);
        } else {
            let def_m = x64_gpr_def_mask(inst);
            if def_m != 0 {
                kill_copy(&mut copy_src, def_m);
            }
        }
    }
    kill_copy(&mut copy_src, 1u16 << SCRATCH_GPR);
    copy_src
}

/// True if physical GPR `reg` is provably dead immediately after `insts[after_idx]` in block `bi`.
fn is_gpr_dead_after_in_block(insts: &[X64Inst], after_idx: usize, bi: usize, reg: u8, live_in_gpr: &[u16]) -> bool {
    let bit = 1u16 << reg;
    let get_live = |t: u32| -> u16 { live_in_gpr.get(t as usize).copied().unwrap_or(0xFFFF) };
    for inst in &insts[after_idx + 1..] {
        match inst {
            X64Inst::Nop => continue,
            X64Inst::ParCopy(_) => return false,
            X64Inst::Ret { ret_gpr_mask, .. } => return (ret_gpr_mask & bit) == 0,
            X64Inst::TailCall { target, arg_gpr_mask, .. } => {
                if (arg_gpr_mask & bit) != 0 {
                    return false;
                }
                if let X64CallTarget::Indirect(r) = *target
                    && r.is_phys()
                    && r.phys_num() == reg
                {
                    return false;
                }
                return true;
            }
            X64Inst::Trap => return true,
            X64Inst::Jmp(t) => return (get_live(*t) & bit) == 0,
            X64Inst::Jcc { target, .. } | X64Inst::JmpFcc { target, .. } => {
                if (get_live(*target) & bit) != 0 {
                    return false;
                }
            }
            X64Inst::JmpTable { idx, tmp, targets } => {
                if idx.is_phys() && idx.phys_num() == reg {
                    return false;
                }
                if tmp.is_phys() && tmp.phys_num() == reg {
                    return true;
                }
                return targets.iter().all(|&t| (get_live(t) & bit) == 0);
            }
            X64Inst::Call { target, arg_gpr_mask, lpad, .. } => {
                if (arg_gpr_mask & bit) != 0 {
                    return false;
                }
                if let X64CallTarget::Indirect(r) = *target
                    && r.is_phys()
                    && r.phys_num() == reg
                {
                    return false;
                }
                if let Some(lp) = *lpad
                    && (get_live(lp) & CALLEE_SAVED_GPR_MASK & bit) != 0
                {
                    return false;
                }
                if (inst.clobber_gpr_mask() & bit) != 0 {
                    return true;
                }
            }
            other => {
                if (x64_gpr_use_mask(other) & bit) != 0 {
                    return false;
                }
                if (x64_gpr_def_mask(other) & bit) != 0 {
                    return true;
                }
            }
        }
    }
    (live_in_gpr.get(bi + 1).copied().unwrap_or(0xFFFF) & bit) == 0
}

fn run_backward_mov_pass_x64(
    insts: &mut [X64Inst],
    bi: usize,
    live_in_gpr: &[u16],
    unsaved_cs_mask: u16,
    any_nop: &mut bool,
) {
    let get_live = |t: u32| -> u16 { live_in_gpr.get(t as usize).copied().unwrap_or(0xFFFF) };
    let mut live_gpr: u16 = match insts.iter().rev().find(|i| !matches!(i, X64Inst::Nop)) {
        Some(X64Inst::Ret { .. } | X64Inst::TailCall { .. } | X64Inst::Jmp(_) | X64Inst::JmpTable { .. } | X64Inst::Trap) => 0,
        _ => live_in_gpr.get(bi + 1).copied().unwrap_or(0xFFFF),
    };

    for i in (0..insts.len()).rev() {
        match &insts[i] {
            X64Inst::Nop => continue,
            X64Inst::ParCopy(_) => {
                live_gpr = 0xFFFF;
                continue;
            }
            X64Inst::Ret { ret_gpr_mask, .. } => {
                live_gpr = *ret_gpr_mask;
                continue;
            }
            X64Inst::TailCall { target, arg_gpr_mask, .. } => {
                let mut m = *arg_gpr_mask;
                if let X64CallTarget::Indirect(r) = *target
                    && r.is_phys()
                    && r.phys_num() < 16
                {
                    m |= 1u16 << r.phys_num();
                }
                live_gpr = m;
                continue;
            }
            X64Inst::Trap => {
                live_gpr = 0;
                continue;
            }
            X64Inst::Jmp(t) => {
                live_gpr = get_live(*t);
                continue;
            }
            X64Inst::Jcc { cc, target } => {
                let cc = *cc;
                let target = *target;
                live_gpr |= get_live(target);
                // Fuse `SetCc(d, set_cc); Test(d, d); Jcc(E|Ne, target)` OR `SetCc(d, set_cc); CmpImm(d, 1); Jcc(E|Ne, target)`
                // (with `d` dead after `Jcc` & flags dead!) -> `Jcc(set_cc / set_cc.invert(), target)`!
                if i >= 2
                    && matches!(cc, X64Cc::E | X64Cc::Ne)
                    && !flags_read(&insts[i + 1..])
                {
                    let fused_cc = match insts[i - 1] {
                        X64Inst::Test { lhs: r, rhs: r2, .. }
                            if r == r2
                                && r.is_phys()
                                && (live_gpr & (1u16 << r.phys_num())) == 0
                                && matches!(insts[i - 2], X64Inst::SetCc { dst, .. } if dst == r) =>
                        {
                            if let X64Inst::SetCc { cc: set_cc, .. } = insts[i - 2] {
                                Some(if cc == X64Cc::Ne { set_cc } else { set_cc.invert() })
                            } else {
                                None
                            }
                        }
                        X64Inst::CmpImm { lhs: r, imm: 1, .. }
                            if r.is_phys()
                                && (live_gpr & (1u16 << r.phys_num())) == 0
                                && matches!(insts[i - 2], X64Inst::SetCc { dst, .. } if dst == r) =>
                        {
                            if let X64Inst::SetCc { cc: set_cc, .. } = insts[i - 2] {
                                Some(if cc == X64Cc::E { set_cc } else { set_cc.invert() })
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(new_cc) = fused_cc {
                        insts[i - 2] = X64Inst::Nop;
                        insts[i - 1] = X64Inst::Nop;
                        insts[i] = X64Inst::Jcc { cc: new_cc, target };
                        *any_nop = true;
                    }
                }
                // Dead 64-bit `CMov(dst, cc, fval=dst, tval); Jcc(cc, target)` when `dst` is dead on `target`:
                // on taken branch `dst` is dead, on fallthrough (`!cc`) 64-bit `cmov` is a no-op -> delete `CMov`!
                if i > 0
                    && let X64Inst::CMov { dst, is64: true, cc: c2, fval, .. } = insts[i - 1]
                    && dst == fval
                    && dst.is_phys()
                    && dst.phys_num() < 16
                    && c2 == cc
                    && (get_live(target) & (1u16 << dst.phys_num())) == 0
                {
                    insts[i - 1] = X64Inst::Nop;
                    *any_nop = true;
                }
                continue;
            }
            X64Inst::JmpFcc { target, .. } => {
                live_gpr |= get_live(*target);
                continue;
            }
            X64Inst::JmpTable { idx, tmp, targets } => {
                let mut m = 0u16;
                for &t in targets {
                    m |= get_live(t);
                }
                if tmp.is_phys() && tmp.phys_num() < 16 {
                    m &= !(1u16 << tmp.phys_num());
                }
                if idx.is_phys() && idx.phys_num() < 16 {
                    m |= 1u16 << idx.phys_num();
                }
                live_gpr = m;
                continue;
            }
            X64Inst::Call { target, arg_gpr_mask, lpad, .. } => {
                let lp_live = lpad.map_or(0, |lp| get_live(lp) & CALLEE_SAVED_GPR_MASK);
                live_gpr = ((live_gpr | lp_live) & !insts[i].clobber_gpr_mask()) | *arg_gpr_mask;
                if let X64CallTarget::Indirect(r) = *target
                    && r.is_phys()
                    && r.phys_num() < 16
                {
                    live_gpr |= 1u16 << r.phys_num();
                }
                continue;
            }
            &X64Inst::MovImm { dst, .. }
            | &X64Inst::Lea { dst, .. }
            | &X64Inst::GlobalAddr { dst, .. }
            | &X64Inst::TlsAddr { dst, .. }
            | &X64Inst::Extend { dst, .. }
                if dst.is_phys() && dst.phys_num() != RSP && dst.phys_num() != RBP =>
            {
                let d = dst.phys_num();
                if (live_gpr & (1u16 << d)) == 0 {
                    insts[i] = X64Inst::Nop;
                    *any_nop = true;
                } else {
                    // Fuse `Lea(tmp, [b + d1]); Lea(dst, [a + tmp + d2])` when `tmp` is dead after `insts[i]`
                    // -> single 3-operand `Lea(dst, [a + b + d1 + d2])` (e.g. `enum_dispatch_16` `lea 0x11(%rax,%rbx), %rax`!).
                    if let X64Inst::Lea { dst: ld, mem: X64Mem::Sib { base, idx, scale: 1, disp: d2 } } = insts[i]
                        && let Some(prev_i) = (0..i).rev().find(|&k| !matches!(insts[k], X64Inst::Nop))
                        && let X64Inst::Lea { dst: tmp, mem: X64Mem::BaseDisp { base: b, disp: d1 } } = insts[prev_i]
                        && tmp.is_phys()
                        && tmp.phys_num() < 16
                        && b.is_phys()
                        && (tmp == ld || (live_gpr & (1u16 << tmp.phys_num())) == 0)
                        && let Some(disp) = d1.checked_add(d2)
                    {
                        let rsp = X64Reg::phys(RSP);
                        let combined = if tmp == idx && tmp != base {
                            if b != rsp {
                                Some(X64Mem::Sib { base, idx: b, scale: 1, disp })
                            } else if base != rsp {
                                Some(X64Mem::Sib { base: b, idx: base, scale: 1, disp })
                            } else {
                                None
                            }
                        } else if tmp == base && tmp != idx {
                            if idx != rsp {
                                Some(X64Mem::Sib { base: b, idx, scale: 1, disp })
                            } else if b != rsp {
                                Some(X64Mem::Sib { base: idx, idx: b, scale: 1, disp })
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(mem) = combined {
                            insts[prev_i] = X64Inst::Nop;
                            insts[i] = X64Inst::Lea { dst: ld, mem };
                            *any_nop = true;
                        }
                    }
                    // Fuse `Load(src, U8|U16|U32, mem); Extend(dst, dst_64=true, signed=true, src)` when `src` is dead
                    // after `Extend` -> single `movsx`/`movsxd dst, [mem]`!
                    if i > 0
                        && let X64Inst::Extend { dst: ed, dst_64: true, src_bits, signed: true, src: es } = insts[i]
                        && es.is_phys()
                        && es.phys_num() < 16
                        && (ed == es || (live_gpr & (1u16 << es.phys_num())) == 0)
                        && let X64Inst::Load { dst: ld, size: lsz, mem: lmem } = insts[i - 1]
                        && ld == es
                        && let Some(new_sz) = match (lsz, src_bits) {
                            (X64MemSize::U8, 8) => Some(X64MemSize::S8),
                            (X64MemSize::U16, 16) => Some(X64MemSize::S16),
                            (X64MemSize::U32, 32) => Some(X64MemSize::S32),
                            _ => None,
                        }
                    {
                        insts[i - 1] = X64Inst::Nop;
                        insts[i] = X64Inst::Load { dst: ed, size: new_sz, mem: lmem };
                        *any_nop = true;
                    }
                    live_gpr &= !(1u16 << d);
                    live_gpr |= x64_gpr_use_mask(&insts[i]);
                }
                continue;
            }
            &X64Inst::ShiftCl { dst, is64, lhs, .. }
                if i > 0
                    && dst != X64Reg::phys(RCX)
                    && lhs != X64Reg::phys(RCX)
                    && (live_gpr & (1u16 << RCX)) == 0
                    && !flags_read(&insts[i + 1..]) =>
            {
                // x86_64 `shl/shr/sar/rol/ror r, cl` hardware-masks `cl` to 5 bits (32-bit) or 6 bits (64-bit).
                // When `rcx` and EFLAGS are dead after `ShiftCl`, delete a redundant `and ecx, 0x1f/0x3f`
                // directly preceding `ShiftCl` (or feeding a single-use `mov rcx, src`).
                let want_mask: i32 = if is64 { 0x3f } else { 0x1f };
                let rcx = X64Reg::phys(RCX);
                if let X64Inst::AluImm { dst: ad, op: X64AluOp::And, lhs: al, imm, .. } = insts[i - 1]
                    && ad == rcx
                    && al == rcx
                    && imm == want_mask
                {
                    insts[i - 1] = X64Inst::Nop;
                    *any_nop = true;
                } else if i >= 2
                    && let X64Inst::Mov { dst: md, src: ms, class: X64RegClass::Gpr } = insts[i - 1]
                    && md == rcx
                    && ms.is_phys()
                    && ms.phys_num() < 16
                    && ms != rcx
                    && (live_gpr & (1u16 << ms.phys_num())) == 0
                    && let X64Inst::AluImm { dst: ad, op: X64AluOp::And, lhs: al, imm, .. } = insts[i - 2]
                    && ad == ms
                    && al == ms
                    && imm == want_mask
                {
                    insts[i - 2] = X64Inst::Nop;
                    *any_nop = true;
                }
            }
            &X64Inst::CMov { dst, is64, cc, fval, tval }
                if i >= 2
                    && matches!(cc, X64Cc::E | X64Cc::Ne)
                    && !flags_read(&insts[i + 1..]) =>
            {
                // Fuse `SetCc(d, set_cc); Test(d, d); CMov(dst, E|Ne, fval, tval)` when `d` is dead & disjoint!
                if let X64Inst::Test { lhs: r, rhs: r2, .. } = insts[i - 1]
                    && r == r2
                    && r.is_phys()
                    && r != fval
                    && r != tval
                    && (r == dst || (live_gpr & (1u16 << r.phys_num())) == 0)
                    && let X64Inst::SetCc { dst: sd, cc: set_cc } = insts[i - 2]
                    && sd == r
                {
                    let new_cc = if cc == X64Cc::Ne { set_cc } else { set_cc.invert() };
                    insts[i - 2] = X64Inst::Nop;
                    insts[i - 1] = X64Inst::Nop;
                    insts[i] = X64Inst::CMov { dst, is64, cc: new_cc, fval, tval };
                    *any_nop = true;
                }
            }
            &X64Inst::AluImm { dst, is64, op: X64AluOp::And, lhs, imm }
                if dst == lhs
                    && dst.is_phys()
                    && dst.phys_num() < 16
                    && dst.phys_num() != RSP
                    && dst.phys_num() != RBP
                    && (live_gpr & (1u16 << dst.phys_num())) == 0
                    && flags_read(&insts[i + 1..])
                    && (!(128..=255).contains(&imm)
                        || flag_readers_all(&insts[i + 1..], |cc| matches!(cc, X64Cc::E | X64Cc::Ne))) =>
            {
                // Dead-dst `and r, imm` feeding flags -> non-destructive `test r, imm` (uses compact `test r8, imm8`
                // for `0..=255`, macro-fuses with `jcc`, AND folds preceding `Mov`/`Load` right away!).
                let eff_64 = if is64
                    && imm >= 0
                    && flag_readers_all(&insts[i + 1..], |cc| matches!(cc, X64Cc::E | X64Cc::Ne))
                {
                    false
                } else {
                    is64
                };
                if let Some(prev_i) = (0..i).rev().find(|&k| !matches!(insts[k], X64Inst::Nop)) {
                    match insts[prev_i] {
                        X64Inst::Mov { dst: md, src: ms, class: X64RegClass::Gpr }
                            if md == dst && ms.is_phys() && ms.phys_num() < 16 =>
                        {
                            insts[prev_i] = X64Inst::Nop;
                            insts[i] = X64Inst::TestImm { is64: eff_64, lhs: ms, imm };
                            *any_nop = true;
                        }
                        X64Inst::Load { dst: ld, size: lsz, mem: lmem } if ld == dst => {
                            let sz = match lsz {
                                X64MemSize::U8 if (0..=0xFF).contains(&imm) => Some(X64MemSize::U8),
                                X64MemSize::U16 if (0..=0xFFFF).contains(&imm) => Some(X64MemSize::U16),
                                X64MemSize::U32 if !eff_64 || imm >= 0 => Some(X64MemSize::U32),
                                X64MemSize::U64 if eff_64 => Some(X64MemSize::U64),
                                X64MemSize::U64 if imm >= 0 => Some(X64MemSize::U32),
                                _ => None,
                            };
                            if let Some(sz) = sz {
                                insts[prev_i] = X64Inst::Nop;
                                insts[i] = X64Inst::TestMemImm { size: sz, mem: lmem, imm };
                                *any_nop = true;
                            } else {
                                insts[i] = X64Inst::TestImm { is64: eff_64, lhs: dst, imm };
                            }
                        }
                        _ => {
                            insts[i] = X64Inst::TestImm { is64: eff_64, lhs: dst, imm };
                        }
                    }
                } else {
                    insts[i] = X64Inst::TestImm { is64: eff_64, lhs: dst, imm };
                }
            }
            &X64Inst::CmpImm { is64, lhs, imm }
                if i > 0
                    && lhs.is_phys()
                    && lhs.phys_num() < 16
                    && (live_gpr & (1u16 << lhs.phys_num())) == 0 =>
            {
                if let Some(prev_i) = (0..i).rev().find(|&k| !matches!(insts[k], X64Inst::Nop))
                    && let X64Inst::Load { dst: ld, size: lsz, mem: lmem } = insts[prev_i]
                    && ld == lhs
                {
                    let unsigned_cc = |cc: X64Cc| {
                        matches!(cc, X64Cc::E | X64Cc::Ne | X64Cc::B | X64Cc::Be | X64Cc::A | X64Cc::Ae)
                    };
                    let signed_cc = |cc: X64Cc| {
                        matches!(
                            cc,
                            X64Cc::E
                                | X64Cc::Ne
                                | X64Cc::S
                                | X64Cc::Ns
                                | X64Cc::L
                                | X64Cc::Le
                                | X64Cc::G
                                | X64Cc::Ge
                        )
                    };
                    let folded = match lsz {
                        X64MemSize::U64 if is64 => Some((X64MemSize::U64, imm)),
                        X64MemSize::U32 if !is64 => Some((X64MemSize::U32, imm)),
                        X64MemSize::U32 if is64 && imm >= 0 && flag_readers_all(&insts[i + 1..], unsigned_cc) => {
                            Some((X64MemSize::U32, imm))
                        }
                        X64MemSize::U8
                            if (0..=255).contains(&imm) && flag_readers_all(&insts[i + 1..], unsigned_cc) =>
                        {
                            Some((X64MemSize::U8, imm as u8 as i8 as i32))
                        }
                        X64MemSize::U16
                            if (0..=65535).contains(&imm) && flag_readers_all(&insts[i + 1..], unsigned_cc) =>
                        {
                            Some((X64MemSize::U16, imm as u16 as i16 as i32))
                        }
                        X64MemSize::S8
                            if (-128..=127).contains(&imm) && flag_readers_all(&insts[i + 1..], signed_cc) =>
                        {
                            Some((X64MemSize::U8, imm))
                        }
                        X64MemSize::S16
                            if (-32768..=32767).contains(&imm) && flag_readers_all(&insts[i + 1..], signed_cc) =>
                        {
                            Some((X64MemSize::U16, imm))
                        }
                        X64MemSize::S32 if flag_readers_all(&insts[i + 1..], signed_cc) => {
                            Some((X64MemSize::U32, imm))
                        }
                        _ => None,
                    };
                    if let Some((sz, cmp_imm)) = folded {
                        insts[prev_i] = X64Inst::Nop;
                        insts[i] = X64Inst::CmpMemImm { size: sz, mem: lmem, imm: cmp_imm };
                        *any_nop = true;
                    }
                }
            }
            &X64Inst::CmpImm8 { lhs, imm }
                if i > 0
                    && lhs.is_phys()
                    && lhs.phys_num() < 16
                    && (live_gpr & (1u16 << lhs.phys_num())) == 0 =>
            {
                if let Some(prev_i) = (0..i).rev().find(|&k| !matches!(insts[k], X64Inst::Nop))
                    && let X64Inst::Load { dst: ld, size: X64MemSize::U8, mem: lmem } = insts[prev_i]
                    && ld == lhs
                {
                    insts[prev_i] = X64Inst::Nop;
                    insts[i] = X64Inst::CmpMemImm { size: X64MemSize::U8, mem: lmem, imm: imm as i8 as i32 };
                    *any_nop = true;
                }
            }
            &X64Inst::Lea { dst: d2, mem: X64Mem::Sib { base: a, idx: b, scale: 1, disp: disp2 } }
                if i > 0 && d2.is_phys() && a.is_phys() && b.is_phys() =>
            {
                if let Some(prev_i) = (0..i).rev().find(|&k| !matches!(insts[k], X64Inst::Nop))
                    && let X64Inst::Lea { dst: t, mem: X64Mem::BaseDisp { base: orig, disp: disp1 } } = insts[prev_i]
                    && t.is_phys()
                    && t.phys_num() < 16
                    && orig.is_phys()
                    && (t == d2 || (live_gpr & (1u16 << t.phys_num())) == 0)
                    && let Some(new_disp) = disp1.checked_add(disp2)
                {
                    let new_pair = if b == t && a != t {
                        Some((a, orig))
                    } else if a == t && b != t {
                        Some((b, orig))
                    } else {
                        None
                    };
                    if let Some((r0, r1)) = new_pair {
                        let mem = if r1 != X64Reg::phys(RSP) {
                            Some(X64Mem::Sib { base: r0, idx: r1, scale: 1, disp: new_disp })
                        } else if r0 != X64Reg::phys(RSP) {
                            Some(X64Mem::Sib { base: r1, idx: r0, scale: 1, disp: new_disp })
                        } else {
                            None
                        };
                        if let Some(mem) = mem {
                            insts[prev_i] = X64Inst::Nop;
                            insts[i] = X64Inst::Lea { dst: d2, mem };
                            *any_nop = true;
                        }
                    }
                }
            }
            &X64Inst::TestImm { is64, lhs, imm }
                if i > 0
                    && lhs.is_phys()
                    && lhs.phys_num() < 16
                    && (live_gpr & (1u16 << lhs.phys_num())) == 0 =>
            {
                if let Some(prev_i) = (0..i).rev().find(|&k| !matches!(insts[k], X64Inst::Nop))
                    && let X64Inst::Load { dst: ld, size: lsz, mem: lmem } = insts[prev_i]
                    && ld == lhs
                    && let Some(sz) = match lsz {
                        X64MemSize::U8 if (0..=0xFF).contains(&imm) => Some(X64MemSize::U8),
                        X64MemSize::U16 if (0..=0xFFFF).contains(&imm) => Some(X64MemSize::U16),
                        X64MemSize::U32 if !is64 || imm >= 0 => Some(X64MemSize::U32),
                        X64MemSize::U64 if is64 => Some(X64MemSize::U64),
                        X64MemSize::U64 if !is64 => Some(X64MemSize::U32),
                        _ => None,
                    }
                {
                    insts[prev_i] = X64Inst::Nop;
                    insts[i] = X64Inst::TestMemImm { size: sz, mem: lmem, imm };
                    *any_nop = true;
                }
            }
            &X64Inst::Test { is64, lhs, rhs }
                if i > 0
                    && lhs == rhs
                    && lhs.is_phys()
                    && lhs.phys_num() < 16
                    && (live_gpr & (1u16 << lhs.phys_num())) == 0 =>
            {
                if let Some(prev_i) = (0..i).rev().find(|&k| !matches!(insts[k], X64Inst::Nop))
                    && let X64Inst::Load { dst: ld, size: lsz, mem: lmem } = insts[prev_i]
                    && ld == lhs
                {
                    let eq_only = |cc: X64Cc| matches!(cc, X64Cc::E | X64Cc::Ne);
                    let signed_cc = |cc: X64Cc| {
                        matches!(
                            cc,
                            X64Cc::E
                                | X64Cc::Ne
                                | X64Cc::S
                                | X64Cc::Ns
                                | X64Cc::L
                                | X64Cc::Le
                                | X64Cc::G
                                | X64Cc::Ge
                        )
                    };
                    let sz = match lsz {
                        X64MemSize::U64 if is64 => Some(X64MemSize::U64),
                        X64MemSize::U32 if !is64 => Some(X64MemSize::U32),
                        X64MemSize::U32 if is64 && flag_readers_all(&insts[i + 1..], eq_only) => {
                            Some(X64MemSize::U32)
                        }
                        X64MemSize::U8 if flag_readers_all(&insts[i + 1..], eq_only) => Some(X64MemSize::U8),
                        X64MemSize::U16 if flag_readers_all(&insts[i + 1..], eq_only) => Some(X64MemSize::U16),
                        X64MemSize::S8 if flag_readers_all(&insts[i + 1..], signed_cc) => Some(X64MemSize::U8),
                        X64MemSize::S16 if flag_readers_all(&insts[i + 1..], signed_cc) => Some(X64MemSize::U16),
                        X64MemSize::S32 if flag_readers_all(&insts[i + 1..], signed_cc) => Some(X64MemSize::U32),
                        _ => None,
                    };
                    if let Some(sz) = sz {
                        insts[prev_i] = X64Inst::Nop;
                        insts[i] = X64Inst::CmpMemImm { size: sz, mem: lmem, imm: 0 };
                        *any_nop = true;
                    }
                } else {
                    // Fuse `SetCc(r, set_cc); <flag-preserving>; Test(r, r); <flag-preserving|CMov(E|Ne)>+`
                    // into direct `CMov+(set_cc / set_cc.invert())` when `r` & flags are dead afterwards!
                    let mut end_k = i + 1;
                    while end_k < insts.len() {
                        match insts[end_k] {
                            X64Inst::Nop => end_k += 1,
                            X64Inst::CMov { cc: X64Cc::E | X64Cc::Ne, .. }
                            | X64Inst::CMovMem { cc: X64Cc::E | X64Cc::Ne, .. } => end_k += 1,
                            ref mid if preserves_flags(mid) => end_k += 1,
                            _ => break,
                        }
                    }
                    let has_cmov = insts[i + 1..end_k]
                        .iter()
                        .any(|ins| matches!(ins, X64Inst::CMov { .. } | X64Inst::CMovMem { .. }));
                    if has_cmov && !flags_read(&insts[end_k..]) {
                        let r_phys = lhs.phys_num();
                        let mut set_idx = None;
                        let mut ext_idx = None;
                        let scan_lo = i.saturating_sub(16);
                        for p in (scan_lo..i).rev() {
                            match insts[p] {
                                X64Inst::Nop => continue,
                                X64Inst::SetCc { dst: sd, cc: set_cc } if sd == lhs => {
                                    set_idx = Some((p, set_cc));
                                    break;
                                }
                                X64Inst::SetFcc { dst: sd, op: crate::ir::FCmpOp::Gt } if sd == lhs => {
                                    set_idx = Some((p, X64Cc::A));
                                    break;
                                }
                                X64Inst::SetFcc { dst: sd, op: crate::ir::FCmpOp::Ge } if sd == lhs => {
                                    set_idx = Some((p, X64Cc::Ae));
                                    break;
                                }
                                X64Inst::Extend { dst: ed, src: es, src_bits: 8, signed: false, .. }
                                    if ed == lhs && es == lhs && ext_idx.is_none() =>
                                {
                                    ext_idx = Some(p);
                                    continue;
                                }
                                ref mid if preserves_flags(mid) && !inst_touches_gpr(mid, r_phys) => continue,
                                _ => break,
                            }
                        }
                        if let Some((p, set_cc)) = set_idx {
                            insts[p] = X64Inst::Nop;
                            if let Some(ep) = ext_idx {
                                insts[ep] = X64Inst::Nop;
                            }
                            insts[i] = X64Inst::Nop;
                            for ins in &mut insts[i + 1..end_k] {
                                match ins {
                                    X64Inst::CMov { cc, .. } | X64Inst::CMovMem { cc, .. } => {
                                        *cc = if *cc == X64Cc::Ne { set_cc } else { set_cc.invert() };
                                    }
                                    _ => {}
                                }
                            }
                            *any_nop = true;
                        }
                    }
                }
            }
            &X64Inst::Alu { dst, is64, op, lhs, rhs }
                if i > 0
                    && dst == lhs
                    && dst != rhs
                    && rhs.is_phys()
                    && rhs.phys_num() < 16
                    && (live_gpr & (1u16 << rhs.phys_num())) == 0 =>
            {
                if let X64Inst::Load { dst: ld, size: lsz, mem: lmem } = insts[i - 1]
                    && ld == rhs
                    && ((is64 && lsz == X64MemSize::U64) || (!is64 && lsz == X64MemSize::U32))
                {
                    insts[i - 1] = X64Inst::Nop;
                    insts[i] = X64Inst::AluMem { dst, is64, op, lhs, mem: lmem };
                    *any_nop = true;
                } else if matches!(op, X64AluOp::Add | X64AluOp::Sub)
                    && !flags_read(&insts[i + 1..])
                    && let X64Inst::SetCc { dst: sd, cc: X64Cc::B } = insts[i - 1]
                    && sd == rhs
                {
                    // Fold `SetCc(t, B); Add/Sub(d, t)` (with `t` dead & flags dead!) -> 1-insn `adc/sbb d, 0`!
                    insts[i - 1] = X64Inst::Nop;
                    insts[i] = X64Inst::AdcSbbImm { dst, is64, is_sub: op == X64AluOp::Sub, lhs: dst, imm: 0 };
                    *any_nop = true;
                }
            }
            &X64Inst::Unary { dst, is64, op: X64UnaryOp::Neg, src }
                if i > 0
                    && dst == src
                    && !flags_read(&insts[i + 1..])
                    && let X64Inst::SetCc { dst: sd, cc: X64Cc::B } = insts[i - 1]
                    && sd == dst =>
            {
                // Fold `SetCc(d, B); Neg(d)` -> 1-insn `sbb d, d` (`-CF` = `a <u b ? -1 : 0`)!
                insts[i - 1] = X64Inst::Nop;
                insts[i] = X64Inst::AdcSbb { dst, is64, is_sub: true, lhs: dst, rhs: dst };
                *any_nop = true;
            }
            &X64Inst::ImulImm { dst, is64, src, imm }
                if i > 0
                    && src.is_phys()
                    && src.phys_num() < 16
                    && (dst == src || (live_gpr & (1u16 << src.phys_num())) == 0) =>
            {
                if let Some(prev_i) = (0..i).rev().find(|&k| !matches!(insts[k], X64Inst::Nop))
                    && let X64Inst::Load { dst: ld, size: lsz, mem: lmem } = insts[prev_i]
                    && ld == src
                    && ((is64 && lsz == X64MemSize::U64) || (!is64 && lsz == X64MemSize::U32))
                {
                    insts[prev_i] = X64Inst::Nop;
                    insts[i] = X64Inst::ImulMemImm { dst, is64, mem: lmem, imm };
                    *any_nop = true;
                }
            }
            &X64Inst::Cmp { is64, lhs, rhs }
                if i > 0
                    && lhs != rhs
                    && rhs.is_phys()
                    && rhs.phys_num() < 16
                    && (live_gpr & (1u16 << rhs.phys_num())) == 0 =>
            {
                if let X64Inst::Load { dst: ld, size: lsz, mem: lmem } = insts[i - 1]
                    && ld == rhs
                    && ((is64 && lsz == X64MemSize::U64) || (!is64 && lsz == X64MemSize::U32))
                {
                    insts[i - 1] = X64Inst::Nop;
                    insts[i] = X64Inst::CmpMem { is64, lhs, mem: lmem };
                    *any_nop = true;
                }
            }
            &X64Inst::Load { dst, size, mem: X64Mem::Spill { .. } | X64Mem::Slot { .. } }
                if size.class() == X64RegClass::Gpr
                    && dst.is_phys()
                    && dst.phys_num() != RSP
                    && dst.phys_num() != RBP =>
            {
                let d = dst.phys_num();
                if (live_gpr & (1u16 << d)) == 0 {
                    insts[i] = X64Inst::Nop;
                    *any_nop = true;
                } else {
                    live_gpr &= !(1u16 << d);
                }
                continue;
            }
            X64Inst::Load { .. }
            | X64Inst::Store { .. }
            | X64Inst::StoreImm { .. }
            | X64Inst::AluMem { .. }
            | X64Inst::AluToMem { .. }
            | X64Inst::AluToMemImm { .. }
            | X64Inst::ImulMem { .. }
            | X64Inst::ImulMemImm { .. }
            | X64Inst::CMovMem { .. }
            | X64Inst::CmpMem { .. }
            | X64Inst::CmpMemImm { .. }
            | X64Inst::TestMemImm { .. }
                if i > 0 =>
            {
                // First fold `Load(ld, sz, mem); Alu/AluImm(val, op, ld, ...); Store(val, sz, mem)` into
                // single-instruction RMW `AluToMem` / `AluToMemImm` (`add [base + idx*scale + disp], 1`)!
                if let X64Inst::Store { src: val, size, mem } = insts[i]
                    && i >= 2
                    && matches!(size, X64MemSize::U8 | X64MemSize::U16 | X64MemSize::U32 | X64MemSize::U64)
                    && val.is_phys()
                    && val.phys_num() < 16
                    && (live_gpr & (1u16 << val.phys_num())) == 0
                    && !flags_live_after_x64(insts, i)
                    && let X64Inst::Load { dst: ld, size: lsz, mem: lmem } = insts[i - 2]
                    && lsz.bytes() == size.bytes()
                    && lmem == mem
                    && ld.is_phys()
                    && ld.phys_num() < 16
                    && (ld == val || (live_gpr & (1u16 << ld.phys_num())) == 0)
                {
                    let mut mem_uses = 0u16;
                    mem.for_each_use(|r| {
                        if r.is_phys() && r.phys_num() < 16 {
                            mem_uses |= 1u16 << r.phys_num();
                        }
                    });
                    if (mem_uses & (1u16 << ld.phys_num())) == 0 {
                        let rmw = match insts[i - 1] {
                            X64Inst::AluImm { dst, is64, op, lhs, imm }
                                if dst == val
                                    && lhs == ld
                                    && (size != X64MemSize::U64 || is64)
                                    && match size {
                                        X64MemSize::U8 => (-128..=255).contains(&imm),
                                        X64MemSize::U16 => (-32768..=65535).contains(&imm),
                                        _ => true,
                                    } =>
                            {
                                Some(X64Inst::AluToMemImm { size, op, mem, imm })
                            }
                            X64Inst::Alu { dst, is64, op, lhs, rhs }
                                if dst == val && (size != X64MemSize::U64 || is64) =>
                            {
                                if lhs == ld && rhs != ld {
                                    Some(X64Inst::AluToMem { size, op, mem, src: rhs })
                                } else if rhs == ld && lhs != ld && !matches!(op, X64AluOp::Sub) {
                                    Some(X64Inst::AluToMem { size, op, mem, src: lhs })
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        if let Some(rmw_inst) = rmw {
                            insts[i - 2] = X64Inst::Nop;
                            insts[i - 1] = X64Inst::Nop;
                            insts[i] = rmw_inst;
                            *any_nop = true;
                        }
                    }
                }
                // Fold `Lea(p, BaseDisp|Sib|Slot); MemOp([p + d2])` AND Linux `TlsAddr(p, tlv); MemOp([p + 0])`
                // when `p` is dead after `MemOp` (and not the stored value / ALU lhs)! Scanning past `Nop`s also
                // folds `Lea/TlsAddr + Load + Add + Store` -> 1 single RMW op (`add [fs:tpoff], imm`)!
                if let Some(prev_idx) = (0..i).rev().find(|&k| !matches!(insts[k], X64Inst::Nop))
                    && let Some((p, pmem_or_tls)) = match insts[prev_idx] {
                        X64Inst::Lea { dst: p, mem: pmem } if p.is_phys() && p.phys_num() < 16 => Some((p, Ok(pmem))),
                        X64Inst::Mov { dst: p, src, class: X64RegClass::Gpr }
                            if p.is_phys()
                                && p.phys_num() < 16
                                && src.is_phys()
                                && src.phys_num() < 16
                                && src.phys_num() != RSP =>
                        {
                            Some((p, Ok(X64Mem::BaseDisp { base: src, disp: 0 })))
                        }
                        X64Inst::TlsAddr { dst: p, tlv } if p.is_phys() && p.phys_num() < 16 => Some((p, Err(tlv))),
                        _ => None,
                    }
                {
                    let (base_disp_opt, p_reused_as_val, overwrites_p) = match insts[i] {
                        X64Inst::Load { dst, size, mem: X64Mem::BaseDisp { base, disp } } if base == p => {
                            (Some(disp), false, size.class() == X64RegClass::Gpr && dst == p)
                        }
                        X64Inst::Store { src, size, mem: X64Mem::BaseDisp { base, disp } } if base == p => {
                            (Some(disp), size.class() == X64RegClass::Gpr && src == p, false)
                        }
                        X64Inst::StoreImm { mem: X64Mem::BaseDisp { base, disp }, .. } if base == p => {
                            (Some(disp), false, false)
                        }
                        X64Inst::AluMem { dst, lhs, mem: X64Mem::BaseDisp { base, disp }, .. } if base == p => {
                            (Some(disp), lhs == p, dst == p)
                        }
                        X64Inst::AluToMem { src, mem: X64Mem::BaseDisp { base, disp }, .. } if base == p => {
                            (Some(disp), src == p, false)
                        }
                        X64Inst::AluToMemImm { mem: X64Mem::BaseDisp { base, disp }, .. } if base == p => {
                            (Some(disp), false, false)
                        }
                        X64Inst::ImulMem { dst, lhs, mem: X64Mem::BaseDisp { base, disp }, .. } if base == p => {
                            (Some(disp), lhs == p, dst == p)
                        }
                        X64Inst::ImulMemImm { dst, mem: X64Mem::BaseDisp { base, disp }, .. } if base == p => {
                            (Some(disp), false, dst == p)
                        }
                        X64Inst::CMovMem { dst, mem: X64Mem::BaseDisp { base, disp }, .. } if base == p => {
                            (Some(disp), dst == p, false)
                        }
                        X64Inst::CmpMem { lhs, mem: X64Mem::BaseDisp { base, disp }, .. } if base == p => {
                            (Some(disp), lhs == p, false)
                        }
                        X64Inst::CmpMemImm { mem: X64Mem::BaseDisp { base, disp }, .. } if base == p => {
                            (Some(disp), false, false)
                        }
                        X64Inst::TestMemImm { mem: X64Mem::BaseDisp { base, disp }, .. } if base == p => {
                            (Some(disp), false, false)
                        }
                        _ => (None, false, false),
                    };
                    if let Some(d2) = base_disp_opt
                        && !p_reused_as_val
                        && (overwrites_p || (live_gpr & (1u16 << p.phys_num())) == 0)
                    {
                        let combined = match pmem_or_tls {
                            Ok(X64Mem::BaseDisp { base: b, disp: d1 }) => {
                                d1.checked_add(d2).map(|disp| X64Mem::BaseDisp { base: b, disp })
                            }
                            Ok(X64Mem::Sib { base: b, idx, scale, disp: d1 }) => {
                                d1.checked_add(d2).map(|disp| X64Mem::Sib { base: b, idx, scale, disp })
                            }
                            Ok(X64Mem::Slot { slot, disp: d1 }) => {
                                d1.checked_add(d2).map(|disp| X64Mem::Slot { slot, disp })
                            }
                            Err(tlv) if d2 == 0 => Some(X64Mem::TlsLocalExec { tlv }),
                            _ => None,
                        };
                        if let Some(new_mem) = combined {
                            match &mut insts[i] {
                                X64Inst::Load { mem, .. }
                                | X64Inst::Store { mem, .. }
                                | X64Inst::StoreImm { mem, .. }
                                | X64Inst::AluMem { mem, .. }
                                | X64Inst::AluToMem { mem, .. }
                                | X64Inst::AluToMemImm { mem, .. }
                                | X64Inst::ImulMem { mem, .. }
                                | X64Inst::ImulMemImm { mem, .. }
                                | X64Inst::CMovMem { mem, .. }
                                | X64Inst::CmpMem { mem, .. }
                                | X64Inst::CmpMemImm { mem, .. }
                                | X64Inst::TestMemImm { mem, .. } => *mem = new_mem,
                                _ => unreachable!(),
                            }
                            insts[prev_idx] = X64Inst::Nop;
                            *any_nop = true;
                        }
                    }
                }
            }
            &X64Inst::Mov { dst, src, class: X64RegClass::Gpr } if dst.is_phys() && src.is_phys() => {
                let d = dst.phys_num();
                let s = src.phys_num();
                if d == s {
                    insts[i] = X64Inst::Nop;
                    *any_nop = true;
                    continue;
                }
                if d != RSP && d != RBP && (live_gpr & (1u16 << d)) == 0 {
                    insts[i] = X64Inst::Nop;
                    *any_nop = true;
                    continue;
                }
                if d != RSP
                    && d != RBP
                    && d != SCRATCH_GPR
                    && s != RSP
                    && s != RBP
                    && (live_gpr & (1u16 << s)) == 0
                {
                    let lo = i.saturating_sub(16);
                    let mut fused = false;
                    let mut sunk_live_uses: Option<u16> = None;
                    let d_bit = 1u16 << d;
                    let s_bit = 1u16 << s;
                    let mut between_touches_d = false;
                    let mut between_uses_s = false;
                    let mut between_defs = 0u16;
                    let mut between_has_store_or_div = false;
                    for j in (lo..i).rev() {
                        if matches!(insts[j], X64Inst::Nop) {
                            continue;
                        }
                        if matches!(
                            insts[j],
                            X64Inst::Call { .. }
                                | X64Inst::Jmp(_)
                                | X64Inst::Jcc { .. }
                                | X64Inst::JmpFcc { .. }
                                | X64Inst::JmpTable { .. }
                                | X64Inst::Ret { .. }
                                | X64Inst::TailCall { .. }
                                | X64Inst::Trap
                                | X64Inst::ParCopy(_)
                        ) {
                            break;
                        }
                        let dm = x64_gpr_def_mask(&insts[j]);
                        if (dm & s_bit) != 0 {
                            if (dm & d_bit) == 0 && !between_touches_d && !between_uses_s {
                                if (s != SCRATCH_GPR || !insts[j].scratch_use().0)
                                    && let Some(dst_ref) = untied_gpr_dst_mut_x64(&mut insts[j])
                                    && *dst_ref == X64Reg::phys(s)
                                {
                                    *dst_ref = X64Reg::phys(d);
                                    if let X64Inst::Mov { dst: md, src: ms, class: X64RegClass::Gpr } = insts[j]
                                        && md == ms
                                    {
                                        insts[j] = X64Inst::Nop;
                                    }
                                    insts[i] = X64Inst::Nop;
                                    *any_nop = true;
                                    fused = true;
                                } else if s != SCRATCH_GPR && !flags_read(&insts[j + 1..]) {
                                    // Collapse 2-address `add/sub/shl1 s, ...; mov d, s` (with `s` dead & flags dead!)
                                    // into 1 single non-destructive 3-operand `lea d, [s + ...]`!
                                    let s_reg = X64Reg::phys(s);
                                    let lea_mem = match insts[j] {
                                        X64Inst::AluImm { dst, is64: true, op: X64AluOp::Add, lhs, imm }
                                            if dst == s_reg && lhs == s_reg =>
                                        {
                                            Some(X64Mem::BaseDisp { base: s_reg, disp: imm })
                                        }
                                        X64Inst::AluImm { dst, is64: true, op: X64AluOp::Sub, lhs, imm }
                                            if dst == s_reg && lhs == s_reg && imm.checked_neg().is_some() =>
                                        {
                                            Some(X64Mem::BaseDisp { base: s_reg, disp: -imm })
                                        }
                                        X64Inst::Alu { dst, is64: true, op: X64AluOp::Add, lhs, rhs }
                                            if dst == s_reg && lhs == s_reg && rhs.is_phys() =>
                                        {
                                            if rhs != X64Reg::phys(RSP) {
                                                Some(X64Mem::Sib { base: s_reg, idx: rhs, scale: 1, disp: 0 })
                                            } else {
                                                Some(X64Mem::Sib { base: rhs, idx: s_reg, scale: 1, disp: 0 })
                                            }
                                        }
                                        X64Inst::ShiftImm { dst, is64: true, op: X64ShiftOp::Shl, lhs, amt: 1 }
                                            if dst == s_reg && lhs == s_reg =>
                                        {
                                            Some(X64Mem::Sib { base: s_reg, idx: s_reg, scale: 1, disp: 0 })
                                        }
                                        _ => None,
                                    };
                                    if let Some(mem) = lea_mem {
                                        insts[j] = X64Inst::Lea { dst: X64Reg::phys(d), mem };
                                        insts[i] = X64Inst::Nop;
                                        *any_nop = true;
                                        fused = true;
                                    }
                                }
                                // Post-RA 2-instruction mini-chain `Mov` coalescing:
                                // `untied_op s, ...; tied_2addr_op s, ...; mov d, s` (with `s` dead & `d` untouched
                                // in `(k..i)`) -> rename `s -> d` across `[k, j]` and delete `mov d, s`!
                                if !fused && (s != SCRATCH_GPR || !insts[j].scratch_use().0) && j > 0 {
                                    let s_reg = X64Reg::phys(s);
                                    let d_reg = X64Reg::phys(d);
                                    let j_is_tied_s = match insts[j] {
                                        X64Inst::Alu { dst, lhs, rhs, .. } => dst == s_reg && lhs == s_reg && rhs != s_reg && rhs != d_reg,
                                        X64Inst::AluImm { dst, lhs, .. }
                                        | X64Inst::ShiftImm { dst, lhs, .. }
                                        | X64Inst::AdcSbbImm { dst, lhs, .. } => dst == s_reg && lhs == s_reg,
                                        X64Inst::ShiftCl { dst, lhs, .. } => dst == s_reg && lhs == s_reg && d != RCX,
                                        X64Inst::AluMem { dst, lhs, mem, .. } | X64Inst::ImulMem { dst, lhs, mem, .. } => {
                                            let mut mem_m = 0u16;
                                            mem.for_each_use(|r| if r.is_phys() { mem_m |= 1u16 << r.phys_num(); });
                                            dst == s_reg && lhs == s_reg && (mem_m & (s_bit | d_bit)) == 0
                                        }
                                        X64Inst::Imul { dst, lhs, rhs, .. }
                                        | X64Inst::AdcSbb { dst, lhs, rhs, .. } => dst == s_reg && lhs == s_reg && rhs != s_reg && rhs != d_reg,
                                        X64Inst::Unary { dst, op, src, .. }
                                            if matches!(op, X64UnaryOp::Neg | X64UnaryOp::Not | X64UnaryOp::Bswap | X64UnaryOp::Bswap16) =>
                                        {
                                            dst == s_reg && src == s_reg
                                        }
                                        X64Inst::CMov { dst, fval, tval, .. } => {
                                            dst == s_reg && fval == s_reg && tval != s_reg && tval != d_reg
                                        }
                                        X64Inst::CMovMem { dst, fval, mem, .. } => {
                                            let mut mem_m = 0u16;
                                            mem.for_each_use(|r| if r.is_phys() { mem_m |= 1u16 << r.phys_num(); });
                                            dst == s_reg && fval == s_reg && (mem_m & (s_bit | d_bit)) == 0
                                        }
                                        _ => false,
                                    };
                                    if j_is_tied_s {
                                        let klo = j.saturating_sub(8);
                                        let mut cand_k = None;
                                        for k in (klo..j).rev() {
                                            if matches!(insts[k], X64Inst::Nop) {
                                                continue;
                                            }
                                            if matches!(
                                                insts[k],
                                                X64Inst::Call { .. }
                                                    | X64Inst::Jmp(_)
                                                    | X64Inst::Jcc { .. }
                                                    | X64Inst::JmpFcc { .. }
                                                    | X64Inst::JmpTable { .. }
                                                    | X64Inst::Ret { .. }
                                                    | X64Inst::TailCall { .. }
                                                    | X64Inst::Trap
                                                    | X64Inst::ParCopy(_)
                                            ) {
                                                break;
                                            }
                                            let kdm = x64_gpr_def_mask(&insts[k]);
                                            let kum = x64_gpr_use_mask(&insts[k]);
                                            if (kdm & s_bit) != 0 {
                                                if (kdm & d_bit) == 0
                                                    && (s != SCRATCH_GPR || !insts[k].scratch_use().0)
                                                    && untied_gpr_dst_mut_x64(&mut insts[k])
                                                        .is_some_and(|r| *r == s_reg)
                                                {
                                                    cand_k = Some(k);
                                                }
                                                break;
                                            }
                                            if ((kdm | kum) & (d_bit | s_bit)) != 0 {
                                                break;
                                            }
                                        }
                                        if let Some(k) = cand_k {
                                            if let Some(kr) = untied_gpr_dst_mut_x64(&mut insts[k]) {
                                                *kr = d_reg;
                                            }
                                            if let X64Inst::Mov { dst: md, src: ms, class: X64RegClass::Gpr } = insts[k]
                                                && md == ms
                                            {
                                                insts[k] = X64Inst::Nop;
                                            }
                                            match &mut insts[j] {
                                                X64Inst::Alu { dst, lhs, .. }
                                                | X64Inst::AluImm { dst, lhs, .. }
                                                | X64Inst::AluMem { dst, lhs, .. }
                                                | X64Inst::Imul { dst, lhs, .. }
                                                | X64Inst::ImulMem { dst, lhs, .. }
                                                | X64Inst::ShiftImm { dst, lhs, .. }
                                                | X64Inst::ShiftCl { dst, lhs, .. }
                                                | X64Inst::AdcSbb { dst, lhs, .. }
                                                | X64Inst::AdcSbbImm { dst, lhs, .. } => {
                                                    *dst = d_reg;
                                                    *lhs = d_reg;
                                                }
                                                X64Inst::Unary { dst, src, .. } => {
                                                    *dst = d_reg;
                                                    *src = d_reg;
                                                }
                                                X64Inst::CMov { dst, fval, .. }
                                                | X64Inst::CMovMem { dst, fval, .. } => {
                                                    *dst = d_reg;
                                                    *fval = d_reg;
                                                }
                                                _ => unreachable!(),
                                            }
                                            insts[i] = X64Inst::Nop;
                                            *any_nop = true;
                                            fused = true;
                                        }
                                    }
                                }
                            } else if (dm & d_bit) == 0 && !between_uses_s {
                                // Sink-and-retarget flag-preserving untied producer across `d`-readers
                                // (e.g. `lea r10, [rdi+8]; mov rsi, [rdi]; mov rdi, r10` -> `mov rsi, [rdi]; lea rdi, [rdi+8]`)!
                                let is_sinkable_pure = matches!(
                                    insts[j],
                                    X64Inst::Lea { .. }
                                        | X64Inst::GlobalAddr { .. }
                                        | X64Inst::TlsAddr { .. }
                                        | X64Inst::Extend { .. }
                                        | X64Inst::Mov { class: X64RegClass::Gpr, .. }
                                ) || matches!(insts[j], X64Inst::MovImm { val, .. } if val != 0);
                                let is_sinkable_load = !between_has_store_or_div
                                    && matches!(
                                        insts[j],
                                        X64Inst::Load { size, .. } if size.class() == X64RegClass::Gpr
                                    );
                                if is_sinkable_pure || is_sinkable_load {
                                    let j_uses = x64_gpr_use_mask(&insts[j]);
                                    if (j_uses & between_defs) == 0 {
                                        let mut moved = std::mem::replace(&mut insts[j], X64Inst::Nop);
                                        if let Some(dst_ref) = untied_gpr_dst_mut_x64(&mut moved)
                                            && *dst_ref == X64Reg::phys(s)
                                        {
                                            *dst_ref = X64Reg::phys(d);
                                            if let X64Inst::Mov { dst: md, src: ms, class: X64RegClass::Gpr } = moved
                                                && md == ms
                                            {
                                                insts[i] = X64Inst::Nop;
                                                sunk_live_uses = None;
                                            } else {
                                                insts[i] = moved;
                                                sunk_live_uses = Some(j_uses);
                                            }
                                            *any_nop = true;
                                            fused = true;
                                        } else {
                                            insts[j] = moved;
                                        }
                                    }
                                }
                            }
                            break;
                        }
                        let um = x64_gpr_use_mask(&insts[j]);
                        between_defs |= dm;
                        if ((dm | um) & d_bit) != 0 {
                            between_touches_d = true;
                        }
                        if (um & s_bit) != 0 {
                            between_uses_s = true;
                        }
                        if matches!(
                            insts[j],
                            X64Inst::Store { .. }
                                | X64Inst::StoreImm { .. }
                                | X64Inst::AluToMem { .. }
                                | X64Inst::AluToMemImm { .. }
                                | X64Inst::SlotCopy { .. }
                                | X64Inst::MemCpy { .. }
                                | X64Inst::AtomicLoad { .. }
                                | X64Inst::AtomicStore { .. }
                                | X64Inst::AtomicRmw { .. }
                                | X64Inst::AtomicCas { .. }
                                | X64Inst::Fence { .. }
                                | X64Inst::DivMod { .. }
                        ) {
                            between_has_store_or_div = true;
                        }
                    }
                    if fused {
                        if let Some(j_uses) = sunk_live_uses {
                            live_gpr = (live_gpr & !d_bit) | j_uses;
                        }
                        continue;
                    }
                    // Forward `Mov(t, dead_s); tied_2addr(t, ...); use(t)` coalescing (with `s` dead & writable, `t`
                    // dead after `j2`!): operate directly on `s` and delete `Mov(t, s)` (`enum_dispatch_16` `ror`/`xor`!).
                    if (unsaved_cs_mask & s_bit) == 0
                        && let Some(j1) = ((i + 1)..insts.len()).find(|&k| !matches!(insts[k], X64Inst::Nop))
                        && let Some(j2) = ((j1 + 1)..insts.len()).find(|&k| !matches!(insts[k], X64Inst::Nop))
                        && !matches!(
                            insts[j2],
                            X64Inst::Call { .. }
                                | X64Inst::TailCall { .. }
                                | X64Inst::Ret { .. }
                                | X64Inst::ParCopy(_)
                                | X64Inst::JmpTable { .. }
                        )
                    {
                        let d_reg = X64Reg::phys(d);
                        let s_reg = X64Reg::phys(s);
                        let j1_tied_d = match insts[j1] {
                            X64Inst::ShiftImm { dst, lhs, .. } | X64Inst::AluImm { dst, lhs, .. } => {
                                dst == d_reg && lhs == d_reg
                            }
                            X64Inst::Alu { dst, lhs, rhs, .. } => {
                                dst == d_reg && lhs == d_reg && rhs != d_reg && rhs != s_reg
                            }
                            X64Inst::Unary { dst, op, src, .. }
                                if matches!(
                                    op,
                                    X64UnaryOp::Neg | X64UnaryOp::Not | X64UnaryOp::Bswap | X64UnaryOp::Bswap16
                                ) =>
                            {
                                dst == d_reg && src == d_reg
                            }
                            _ => false,
                        };
                        if j1_tied_d
                            && ((x64_gpr_use_mask(&insts[j2]) | x64_gpr_def_mask(&insts[j2])) & s_bit) == 0
                            && (x64_gpr_use_mask(&insts[j2]) & d_bit) != 0
                            && (x64_gpr_def_mask(&insts[j2]) & d_bit) == 0
                            && is_gpr_dead_after_in_block(insts, j2, bi, d, live_in_gpr)
                        {
                            let mut sub_map = [u8::MAX; 16];
                            sub_map[d as usize] = s;
                            let mut j2_rewritten = insts[j2].clone();
                            rewrite_safe_gpr_uses_x64(&mut j2_rewritten, &sub_map);
                            if (x64_gpr_use_mask(&j2_rewritten) & d_bit) == 0 {
                                match &mut insts[j1] {
                                    X64Inst::ShiftImm { dst, lhs, .. } | X64Inst::AluImm { dst, lhs, .. } => {
                                        *dst = s_reg;
                                        *lhs = s_reg;
                                    }
                                    X64Inst::Alu { dst, lhs, .. } => {
                                        *dst = s_reg;
                                        *lhs = s_reg;
                                    }
                                    X64Inst::Unary { dst, src, .. } => {
                                        *dst = s_reg;
                                        *src = s_reg;
                                    }
                                    _ => unreachable!(),
                                }
                                insts[j2] = j2_rewritten;
                                insts[i] = X64Inst::Nop;
                                *any_nop = true;
                            }
                        }
                    }
                }
                live_gpr &= !(1u16 << d);
                live_gpr |= 1u16 << s;
                continue;
            }
            _ => {}
        }
        live_gpr &= !x64_gpr_def_mask(&insts[i]);
        live_gpr |= x64_gpr_use_mask(&insts[i]);
    }
}

fn eliminate_redundant_moves_backward_only_x64(
    insts: &mut Vec<X64Inst>,
    bi: usize,
    live_in_gpr: &[u16],
    unsaved_cs_mask: u16,
) {
    if insts.is_empty() {
        return;
    }
    let mut any_nop = false;
    run_backward_mov_pass_x64(insts, bi, live_in_gpr, unsaved_cs_mask, &mut any_nop);
    if any_nop {
        insts.retain(|i| !matches!(i, X64Inst::Nop));
    }
}

/// Post-RA x86_64 forward GPR copy propagation (with single-pred cross-block inheritance!) + cross-block exact
/// backward liveness dead-move deletion & untied `op rS; mov rD, rS -> op rD` def-retargeting.
fn eliminate_redundant_moves_x64(
    insts: &mut Vec<X64Inst>,
    bi: usize,
    live_in_gpr: &[u16],
    unsaved_cs_mask: u16,
    init_copy: [u8; 16],
) -> ([u8; 16], bool) {
    let has_init = init_copy.iter().any(|&v| v != u8::MAX);
    if insts.is_empty() || (insts.len() < 2 && !has_init) {
        return (compute_exit_copy_x64(insts, init_copy), false);
    }

    let mut any_nop = false;

    // Pass B1: Cross-block backward dead-`Mov` deletion + untied producer retargeting BEFORE forward copy-prop
    // so forward copy-prop cannot extend `rS`'s live range past `mov rD, rS`!
    run_backward_mov_pass_x64(insts, bi, live_in_gpr, unsaved_cs_mask, &mut any_nop);

    // Pass A: Forward GPR copy propagation seeded with single-pred inherited `init_copy`.
    let mut copy_src = init_copy;
    let mut from_inh = [false; 16];
    for r in 0..16 {
        from_inh[r] = copy_src[r] != u8::MAX;
    }
    let mut used_inh = false;
    let kill_copy = |copy_src: &mut [u8; 16], from_inh: &mut [bool; 16], mask: u16| {
        for r in 0..16u8 {
            if (mask & (1u16 << r)) != 0 {
                copy_src[r as usize] = u8::MAX;
                from_inh[r as usize] = false;
            }
        }
        for i in 0..16 {
            if copy_src[i] < 16 && (mask & (1u16 << copy_src[i])) != 0 {
                copy_src[i] = u8::MAX;
                from_inh[i] = false;
            }
        }
    };

    for inst in insts.iter_mut() {
        if matches!(inst, X64Inst::Nop) {
            continue;
        }
        if let X64Inst::Mov { dst, src, class: X64RegClass::Gpr } = *inst
            && dst.is_phys()
            && src.is_phys()
        {
            let d = dst.phys_num();
            let mut s = src.phys_num();
            if (s as usize) < 16 && copy_src[s as usize] != u8::MAX {
                if from_inh[s as usize] {
                    used_inh = true;
                }
                s = copy_src[s as usize];
                *inst = X64Inst::Mov { dst, src: X64Reg::phys(s), class: X64RegClass::Gpr };
            }
            if d == s {
                *inst = X64Inst::Nop;
                any_nop = true;
                continue;
            }
            kill_copy(&mut copy_src, &mut from_inh, 1u16 << d);
            if d != RSP && d != RBP && s != RSP && s != RBP && s != SCRATCH_GPR {
                copy_src[d as usize] = s;
                from_inh[d as usize] = false;
            }
            continue;
        }

        if has_init {
            let um = x64_gpr_use_mask(inst);
            for r in 0..16 {
                if from_inh[r] && (um & (1u16 << r)) != 0 {
                    used_inh = true;
                    break;
                }
            }
        }
        rewrite_safe_gpr_uses_x64(inst, &copy_src);

        if matches!(inst, X64Inst::ParCopy(_)) {
            copy_src.fill(u8::MAX);
            from_inh.fill(false);
        } else {
            let def_m = x64_gpr_def_mask(inst);
            if def_m != 0 {
                kill_copy(&mut copy_src, &mut from_inh, def_m);
            }
        }
    }

    // Pass B2: Clean up any `Mov` whose `dst` became dead after Pass A rewrote its uses!
    run_backward_mov_pass_x64(insts, bi, live_in_gpr, unsaved_cs_mask, &mut any_nop);

    if any_nop {
        insts.retain(|i| !matches!(i, X64Inst::Nop));
    }
    (compute_exit_copy_x64(insts, init_copy), used_inh)
}

/// Runs post-regalloc x86_64 peepholes on `mf`.
pub fn run(mf: &mut X64Func) {
    let nb_init = mf.blocks.len();
    let fwd_preds_p1 = compute_forward_preds_x64(mf);
    let (mut exit_const_gprs, mut exit_zext_bits, mut exit_spill_cache, mut flags_live_after, mut exit_copy) =
        PEEP_SCRATCH.with(|cell| {
            let mut s = cell.borrow_mut();
            (
                std::mem::take(&mut s.exit_const_gprs),
                std::mem::take(&mut s.exit_zext_bits),
                std::mem::take(&mut s.exit_spill_cache),
                std::mem::take(&mut s.flags_live_after),
                std::mem::take(&mut s.exit_copy),
            )
        });
    exit_const_gprs.clear();
    exit_const_gprs.resize(nb_init, [None; 16]);
    exit_zext_bits.clear();
    exit_zext_bits.resize(nb_init, [64u8; 16]);
    for m in &mut exit_spill_cache {
        m.clear();
    }
    exit_spill_cache.resize_with(nb_init, FxMap::default);
    flags_live_after.clear();

    // ---- Pass 1: Local per-block cleanup, 3-op `Lea` folding, full `zext_bits` elision, flag fusion & spill forwarding ----
    for bi in 0..nb_init {
        let blk = &mut mf.blocks[bi];
        let old = std::mem::take(&mut blk.insts);
        let n_old = old.len();
        fill_flags_live_after(&old, &mut flags_live_after);
        let mut out: Vec<X64Inst> = Vec::with_capacity(n_old);
        let fp = fwd_preds_p1[bi];
        let (mut const_gprs, mut zext_bits, mut spill_cache) = if fp.len == 1 {
            let p = fp.preds[0] as usize;
            let sc = if exit_spill_cache[p].is_empty() {
                FxMap::default()
            } else {
                exit_spill_cache[p].clone()
            };
            (exit_const_gprs[p], exit_zext_bits[p], sc)
        } else if fp.len > 1 {
            let p0 = fp.preds[0] as usize;
            let mut cg = exit_const_gprs[p0];
            let mut zx = exit_zext_bits[p0];
            let mut sc = if exit_spill_cache[p0].is_empty() {
                FxMap::default()
            } else {
                exit_spill_cache[p0].clone()
            };
            for k in 1..fp.len as usize {
                let pk = fp.preds[k] as usize;
                for r in 0..16 {
                    zx[r] = zx[r].max(exit_zext_bits[pk][r]);
                    if cg[r] != exit_const_gprs[pk][r] {
                        cg[r] = None;
                    }
                }
                if !sc.is_empty() {
                    let other_sc = &exit_spill_cache[pk];
                    if other_sc.is_empty() {
                        sc.clear();
                    } else {
                        sc.retain(|off, val| other_sc.get(off) == Some(val));
                    }
                }
            }
            (cg, zx, sc)
        } else {
            ([None; 16], [64u8; 16], FxMap::default())
        };

        let mut last_cmp: Option<X64Inst> = None;
        let mut last_flag_res: Option<(X64Reg, bool, FlagResKind)> = None;
        for idx in 0..n_old {
            let mut inst = old[idx].clone();
            let next_reads_flags = flags_live_after[idx];

            // 1. Delete `Nop`, self-moves (`Mov(r, r)`), and no-op `Lea(r, [r + 0])`.
            if matches!(inst, X64Inst::Nop) {
                continue;
            }
            if let X64Inst::Mov { dst, src, .. } = inst
                && dst == src
            {
                continue;
            }
            if let X64Inst::Lea { dst, mem: X64Mem::BaseDisp { base, disp: 0 } } = inst
                && dst == base
            {
                continue;
            }
            // Delete immediately reversed move (`Mov(a, b); Mov(b, a)`).
            if let X64Inst::Mov { dst, src, class } = inst
                && let Some(&X64Inst::Mov { dst: pd, src: ps, class: pc }) = out.last()
                && pc == class
                && pd == src
                && ps == dst
            {
                continue;
            }

            // 1.05. Fold `Lea(d, ...) + AluImm(d, Add|Sub, d, imm)` / `Lea(d, BaseDisp) + Alu(d, Add, d, r)` when flags
            //       dead, AND fold `Lea(d, BaseDisp/Sib/Slot) + Load(d, [d + d2])` (GPR load overwriting `d`!) into 1 `Load`!
            if let Some(&X64Inst::Lea { dst: pd, mem: pmem }) = out.last()
                && pd.is_phys()
            {
                if let X64Inst::Load { dst, size, mem: X64Mem::BaseDisp { base, disp: d2 } } = inst
                    && size.class() == X64RegClass::Gpr
                    && dst == pd
                    && base == pd
                {
                    let combined = match pmem {
                        X64Mem::BaseDisp { base: b, disp: d1 } => {
                            d1.checked_add(d2).map(|disp| X64Mem::BaseDisp { base: b, disp })
                        }
                        X64Mem::Sib { base: b, idx, scale, disp: d1 } => {
                            d1.checked_add(d2).map(|disp| X64Mem::Sib { base: b, idx, scale, disp })
                        }
                        X64Mem::Slot { slot, disp: d1 } => {
                            d1.checked_add(d2).map(|disp| X64Mem::Slot { slot, disp })
                        }
                        _ => None,
                    };
                    if let Some(mem) = combined {
                        out.pop();
                        inst = X64Inst::Load { dst, size, mem };
                    }
                } else if !next_reads_flags {
                    let folded_mem = match (pmem, &inst) {
                        (
                            X64Mem::BaseDisp { base, disp: d1 },
                            &X64Inst::AluImm { dst, is64: true, op: X64AluOp::Add, lhs, imm: d2 },
                        ) if dst == pd && lhs == pd => d1.checked_add(d2).map(|disp| X64Mem::BaseDisp { base, disp }),
                        (
                            X64Mem::BaseDisp { base, disp: d1 },
                            &X64Inst::AluImm { dst, is64: true, op: X64AluOp::Sub, lhs, imm: d2 },
                        ) if dst == pd && lhs == pd => d1.checked_sub(d2).map(|disp| X64Mem::BaseDisp { base, disp }),
                        (
                            X64Mem::Sib { base, idx, scale, disp: d1 },
                            &X64Inst::AluImm { dst, is64: true, op: X64AluOp::Add, lhs, imm: d2 },
                        ) if dst == pd && lhs == pd => {
                            d1.checked_add(d2).map(|disp| X64Mem::Sib { base, idx, scale, disp })
                        }
                        (
                            X64Mem::Sib { base, idx, scale, disp: d1 },
                            &X64Inst::AluImm { dst, is64: true, op: X64AluOp::Sub, lhs, imm: d2 },
                        ) if dst == pd && lhs == pd => {
                            d1.checked_sub(d2).map(|disp| X64Mem::Sib { base, idx, scale, disp })
                        }
                        (
                            X64Mem::BaseDisp { base, disp: d1 },
                            &X64Inst::Alu { dst, is64: true, op: X64AluOp::Add, lhs, rhs },
                        ) if dst == pd && lhs == pd && rhs.is_phys() && rhs != pd && rhs != X64Reg::phys(RSP) => {
                            Some(X64Mem::Sib { base, idx: rhs, scale: 1, disp: d1 })
                        }
                        _ => None,
                    };
                    if let Some(mem) = folded_mem {
                        out.pop();
                        inst = X64Inst::Lea { dst: pd, mem };
                    }
                }
            }

            // 1.08. Collapse 3-instruction `Mov(d, s); Shl(d, 1..=3); Add(d, other)` -> 1-insn `Lea(d, [other + s*scale])`!
            if !next_reads_flags
                && out.len() >= 2
                && let X64Inst::Alu { dst, is64: true, op: X64AluOp::Add, lhs, rhs } = inst
                && dst == lhs
                && dst.is_phys()
                && rhs.is_phys()
                && rhs != dst
                && let X64Inst::ShiftImm { dst: sd, is64: true, op: X64ShiftOp::Shl, lhs: sl, amt: k @ 1..=3 } =
                    out[out.len() - 1]
                && sd == dst
                && sl == dst
                && let X64Inst::Mov { dst: md, src: ms, class: X64RegClass::Gpr } = out[out.len() - 2]
                && md == dst
                && ms.is_phys()
                && ms != X64Reg::phys(RSP)
            {
                out.pop();
                out.pop();
                inst = X64Inst::Lea {
                    dst,
                    mem: X64Mem::Sib { base: rhs, idx: ms, scale: 1u8 << k, disp: 0 },
                };
            }

            // 1.1. Collapse 2-instruction `Mov(d, s); Add/Sub/Shl1/Imul3|5|9(d, ...)` into 1-instruction 3-op `Lea`,
            //      AND strength-reduce standalone 64-bit `ImulImm(d, src, 2|3|5|9)` -> 1-cycle `Lea` when flags dead!
            if !next_reads_flags
                && let Some(&X64Inst::Mov { dst: pd, src: ps, class: X64RegClass::Gpr }) = out.last()
                && pd.is_phys()
                && ps.is_phys()
                && pd != ps
            {
                let lea_mem = match inst {
                    X64Inst::AluImm { dst, is64: true, op: X64AluOp::Add, lhs, imm } if dst == pd && lhs == pd => {
                        Some(X64Mem::BaseDisp { base: ps, disp: imm })
                    }
                    X64Inst::AluImm { dst, is64: true, op: X64AluOp::Sub, lhs, imm }
                        if dst == pd && lhs == pd && imm.checked_neg().is_some() =>
                    {
                        Some(X64Mem::BaseDisp { base: ps, disp: -imm })
                    }
                    X64Inst::Alu { dst, is64: true, op: X64AluOp::Add, lhs, rhs }
                        if dst == pd && lhs == pd && rhs.is_phys() && rhs != pd =>
                    {
                        if rhs != X64Reg::phys(RSP) {
                            Some(X64Mem::Sib { base: ps, idx: rhs, scale: 1, disp: 0 })
                        } else if ps != X64Reg::phys(RSP) {
                            Some(X64Mem::Sib { base: rhs, idx: ps, scale: 1, disp: 0 })
                        } else {
                            None
                        }
                    }
                    X64Inst::ShiftImm { dst, is64: true, op: X64ShiftOp::Shl, lhs, amt: 1 }
                        if dst == pd && lhs == pd && ps != X64Reg::phys(RSP) =>
                    {
                        Some(X64Mem::Sib { base: ps, idx: ps, scale: 1, disp: 0 })
                    }
                    X64Inst::ImulImm { dst, is64: true, src, imm: k @ (2 | 3 | 5 | 9) }
                        if dst == pd && src == pd && ps != X64Reg::phys(RSP) =>
                    {
                        let scale = (k - 1) as u8;
                        Some(X64Mem::Sib { base: ps, idx: ps, scale, disp: 0 })
                    }
                    _ => None,
                };
                if let Some(mem) = lea_mem {
                    out.pop();
                    inst = X64Inst::Lea { dst: pd, mem };
                }
            }
            if !next_reads_flags
                && let X64Inst::ImulImm { dst, is64: true, src, imm: k @ (2 | 3 | 5 | 9) } = inst
                && dst.is_phys()
                && src.is_phys()
                && src != X64Reg::phys(RSP)
            {
                inst = X64Inst::Lea {
                    dst,
                    mem: X64Mem::Sib { base: src, idx: src, scale: (k - 1) as u8, disp: 0 },
                };
            }

            // 1.15. Fold `Load(R11, mem); Alu(d, op, d, R11)` -> `AluMem(d, op, d, mem)` and
            //       `Load(R11, mem); Cmp(lhs, R11)` -> `CmpMem(lhs, mem)` (dedicated scratch `R11` is dead after 1 use!).
            if let Some(&X64Inst::Load { dst: ld, size: lsz, mem: lmem }) = out.last()
                && ld == X64Reg::phys(SCRATCH_GPR)
            {
                let folded_mem_op = match inst {
                    X64Inst::Alu { dst, is64, op, lhs, rhs }
                        if rhs == ld
                            && dst == lhs
                            && dst != ld
                            && ((is64 && lsz == X64MemSize::U64) || (!is64 && lsz == X64MemSize::U32)) =>
                    {
                        Some(X64Inst::AluMem { dst, is64, op, lhs, mem: lmem })
                    }
                    X64Inst::Cmp { is64, lhs, rhs }
                        if rhs == ld
                            && lhs != ld
                            && ((is64 && lsz == X64MemSize::U64) || (!is64 && lsz == X64MemSize::U32)) =>
                    {
                        Some(X64Inst::CmpMem { is64, lhs, mem: lmem })
                    }
                    X64Inst::ImulImm { dst, is64, src, imm }
                        if src == ld
                            && ((is64 && lsz == X64MemSize::U64) || (!is64 && lsz == X64MemSize::U32)) =>
                    {
                        Some(X64Inst::ImulMemImm { dst, is64, mem: lmem, imm })
                    }
                    _ => None,
                };
                if let Some(new_inst) = folded_mem_op {
                    out.pop();
                    spill_cache.retain(|_, &mut (r, sz)| !(sz.class() == X64RegClass::Gpr && r == ld));
                    inst = new_inst;
                }
            }

            // 1.18. Fuse `Load(d, U8|U16|U32, mem); Extend(d, dst_64=true, signed=true, d)` -> single `movsx`/`movsxd`!
            if let X64Inst::Extend { dst, dst_64: true, src_bits, signed: true, src } = inst
                && dst == src
                && let Some(X64Inst::Load { dst: ld, size: lsz, .. }) = out.last_mut()
                && *ld == dst
                && let Some(new_sz) = match (*lsz, src_bits) {
                    (X64MemSize::U8, 8) => Some(X64MemSize::S8),
                    (X64MemSize::U16, 16) => Some(X64MemSize::S16),
                    (X64MemSize::U32, 32) => Some(X64MemSize::S32),
                    _ => None,
                }
            {
                *lsz = new_sz;
                if dst.is_phys() {
                    zext_bits[dst.phys_num() as usize] = 64;
                    const_gprs[dst.phys_num() as usize] = None;
                }
                continue;
            }

            // 1.19. Fold `SetCc(d, cc); AluImm(Xor, d, 1)` (boolean `!x`, flags dead) -> `SetCc(d, cc.invert())`!
            if !next_reads_flags
                && let X64Inst::AluImm { dst, op: X64AluOp::Xor, lhs, imm: 1, .. } = inst
                && dst == lhs
                && let Some(X64Inst::SetCc { dst: sd, cc }) = out.last_mut()
                && *sd == dst
            {
                *cc = cc.invert();
                continue;
            }

            // 1.195. Cancel double `bswap`/`bswap16`/`not`/`neg` AND combine adjacent `rol`/`ror` immediates!
            match inst {
                X64Inst::Unary { dst, is64, op: op @ (X64UnaryOp::Bswap | X64UnaryOp::Not | X64UnaryOp::Neg), src }
                    if dst == src
                        && (is64 || (dst.is_phys() && zext_bits[dst.phys_num() as usize] <= 32))
                        && (op != X64UnaryOp::Neg || !next_reads_flags)
                        && matches!(
                            out.last(),
                            Some(&X64Inst::Unary { dst: pd, is64: p64, op: pop, src: ps })
                                if pd == dst && ps == dst && p64 == is64 && pop == op
                        ) =>
                {
                    out.pop();
                    last_flag_res = None;
                    continue;
                }
                X64Inst::Unary { dst, op: X64UnaryOp::Bswap16, src, .. }
                    if dst == src
                        && matches!(
                            out.last(),
                            Some(&X64Inst::Unary { dst: pd, op: X64UnaryOp::Bswap16, src: ps, .. })
                                if pd == dst && ps == dst
                        ) =>
                {
                    out.pop();
                    inst = X64Inst::Extend { dst, dst_64: false, src_bits: 16, signed: false, src };
                }
                X64Inst::ShiftImm {
                    dst,
                    is64,
                    op: op2 @ (X64ShiftOp::Rol | X64ShiftOp::Ror),
                    lhs,
                    amt: a2,
                } if dst == lhs
                    && !next_reads_flags
                    && matches!(
                        out.last(),
                        Some(&X64Inst::ShiftImm {
                            dst: pd,
                            is64: p64,
                            op: X64ShiftOp::Rol | X64ShiftOp::Ror,
                            lhs: pl,
                            ..
                        }) if pd == dst && pl == dst && p64 == is64
                    ) =>
                {
                    if let Some(X64Inst::ShiftImm { op: op1, amt: a1, .. }) = out.pop() {
                        let mask = if is64 { 63u8 } else { 31u8 };
                        let r1 = if op1 == X64ShiftOp::Ror { a1 & mask } else { (64 - (a1 & mask)) & mask };
                        let r2 = if op2 == X64ShiftOp::Ror { a2 & mask } else { (64 - (a2 & mask)) & mask };
                        let net_ror = (r1 + r2) & mask;
                        if net_ror == 0 {
                            if is64 {
                                continue;
                            }
                            inst = X64Inst::Extend { dst, dst_64: true, src_bits: 32, signed: false, src: dst };
                        } else if net_ror == mask {
                            inst = X64Inst::ShiftImm { dst, is64, op: X64ShiftOp::Rol, lhs: dst, amt: 1 };
                        } else {
                            inst = X64Inst::ShiftImm { dst, is64, op: X64ShiftOp::Ror, lhs: dst, amt: net_ror };
                        }
                    }
                }
                _ => {}
            }

            // 1.2. Eliminate redundant zero/sign extensions (`movzx`/`movsx`/`mov r32, r32`) when `src`'s upper
            //      bits are already provably zero (`zext_bits[src] <= src_bits` for unsigned, `< src_bits` for signed)!
            if let X64Inst::Extend { dst, src_bits, signed, src, .. } = inst
                && dst.is_phys()
                && src.is_phys()
            {
                let sb = zext_bits[src.phys_num() as usize];
                let redundant = if signed { sb < src_bits } else { sb <= src_bits };
                if redundant {
                    if dst == src {
                        continue;
                    }
                    inst = X64Inst::Mov { dst, src, class: X64RegClass::Gpr };
                }
            }

            // 2. Delete no-op `AluImm(Add|Sub|Or|Xor, 0)`, redundant low-bit `And` masks, and `ShiftImm(0)` when flags dead.
            if !next_reads_flags {
                match inst {
                    X64Inst::AluImm { dst, is64: true, op, lhs, imm: 0 }
                        if dst == lhs && matches!(op, X64AluOp::Add | X64AluOp::Sub | X64AluOp::Or | X64AluOp::Xor) =>
                    {
                        continue;
                    }
                    X64Inst::AluImm { dst, op: X64AluOp::And, lhs, imm, .. }
                        if dst == lhs
                            && dst.is_phys()
                            && imm > 0
                            && ((imm as u64) + 1).is_power_of_two()
                            && zext_bits[dst.phys_num() as usize] <= (imm as u32).trailing_ones() as u8 =>
                    {
                        continue;
                    }
                    X64Inst::ShiftImm { dst, is64: true, lhs, amt: 0, .. } if dst == lhs => {
                        continue;
                    }
                    _ => {}
                }
            }

            // 3. Delete redundant `MovImm` when `dst` already holds the exact constant (and share 10-byte `movabs`
            //    from another live physical GPR already holding the exact 64-bit constant!).
            if let X64Inst::MovImm { dst, is64, val } = inst
                && dst.is_phys()
                && !next_reads_flags
            {
                let norm = if is64 { val } else { val & 0xFFFF_FFFF };
                if let Some((prev_v, prev_64)) = const_gprs[dst.phys_num() as usize]
                    && prev_v == norm
                    && (prev_64 == is64 || norm <= u32::MAX as u64)
                {
                    continue;
                }
                let is_movabs = is64 && norm > u32::MAX as u64 && ((norm as i64) < i32::MIN as i64 || (norm as i64) > i32::MAX as i64);
                if is_movabs
                    && let Some(holder) = (0..16u8).find(|&r| {
                        r != dst.phys_num() && const_gprs[r as usize] == Some((norm, true))
                    })
                {
                    inst = X64Inst::Mov { dst, src: X64Reg::phys(holder), class: X64RegClass::Gpr };
                }
            }

            // 3.5. Fold known `const_gprs` operands into `AluImm` / `CmpImm` (frees constant register & shrinks insns!).
            let fit_const_imm32 = |r: X64Reg, is64: bool| -> Option<i32> {
                if !r.is_phys() || (r.phys_num() as usize) >= 16 {
                    return None;
                }
                let (cv, c64) = const_gprs[r.phys_num() as usize]?;
                if !is64 {
                    Some(cv as u32 as i32)
                } else if c64 || cv <= u32::MAX as u64 {
                    let s = cv as i64;
                    (s >= i32::MIN as i64 && s <= i32::MAX as i64).then_some(s as i32)
                } else {
                    None
                }
            };
            match inst {
                X64Inst::Alu { dst, is64, op, lhs, rhs } => {
                    if dst == lhs
                        && let Some(imm) = fit_const_imm32(rhs, is64)
                    {
                        inst = X64Inst::AluImm { dst, is64, op, lhs, imm };
                    } else if dst == rhs
                        && op != X64AluOp::Sub
                        && let Some(imm) = fit_const_imm32(lhs, is64)
                    {
                        inst = X64Inst::AluImm { dst, is64, op, lhs: rhs, imm };
                    }
                }
                X64Inst::Cmp { is64, lhs, rhs } => {
                    if let Some(imm) = fit_const_imm32(rhs, is64) {
                        inst = X64Inst::CmpImm { is64, lhs, imm };
                    }
                }
                X64Inst::Imul { dst, is64, lhs, rhs } if !flags_live_after[idx] => {
                    let lz = fit_const_imm32(lhs, is64) == Some(0);
                    let rz = fit_const_imm32(rhs, is64) == Some(0);
                    if lz || rz {
                        inst = X64Inst::MovImm { dst, is64: false, val: 0 };
                    }
                }
                X64Inst::ImulMem { dst, is64, lhs, mem: X64Mem::Spill { .. } | X64Mem::Slot { .. } }
                    if !flags_live_after[idx] && fit_const_imm32(lhs, is64) == Some(0) =>
                {
                    inst = X64Inst::MovImm { dst, is64: false, val: 0 };
                }
                _ => {}
            }
            if let X64Inst::AluImm {
                dst,
                is64,
                op: X64AluOp::Add | X64AluOp::Sub | X64AluOp::Or | X64AluOp::Xor,
                lhs,
                imm: 0,
            } = inst
                && dst == lhs
                && !flags_live_after[idx]
                && (is64 || (dst.is_phys() && (dst.phys_num() as usize) < 16 && zext_bits[dst.phys_num() as usize] <= 32))
            {
                continue;
            }

            // 4. Canonicalize `CmpImm(lhs, 0)` & `Cmp(lhs, known_zero_reg)` -> `Test(lhs, lhs)` (identical flags,
            //    shorter, frees zero register, macro-fuses with Jcc, and unlocks redundant-Test elimination!).
            match inst {
                X64Inst::CmpImm { is64, lhs, imm: 0 } => {
                    inst = X64Inst::Test { is64, lhs, rhs: lhs };
                }
                X64Inst::Cmp { is64, lhs, rhs }
                    if rhs.is_phys()
                        && (rhs.phys_num() as usize) < 16
                        && const_gprs[rhs.phys_num() as usize].is_some_and(|(v, _)| v == 0) =>
                {
                    inst = X64Inst::Test { is64, lhs, rhs: lhs };
                }
                X64Inst::Cmp { is64, lhs, rhs }
                    if lhs.is_phys()
                        && (lhs.phys_num() as usize) < 16
                        && const_gprs[lhs.phys_num() as usize].is_some_and(|(v, _)| v == 0)
                        && flag_readers_all(&old[idx + 1..], |cc| matches!(cc, X64Cc::E | X64Cc::Ne)) =>
                {
                    inst = X64Inst::Test { is64, lhs: rhs, rhs };
                }
                _ => {}
            }

            // 4.1. Eliminate duplicate `Cmp`/`CmpImm`/`Test`/`TestImm` when the exact same flags are still live in RFLAGS!
            if matches!(
                inst,
                X64Inst::Cmp { .. } | X64Inst::CmpImm { .. } | X64Inst::Test { .. } | X64Inst::TestImm { .. }
            ) && last_cmp.as_ref().is_some_and(|prev| match (prev, &inst) {
                (
                    X64Inst::Cmp { is64: a64, lhs: al, rhs: ar },
                    X64Inst::Cmp { is64: b64, lhs: bl, rhs: br },
                ) => a64 == b64 && al == bl && ar == br,
                (
                    X64Inst::CmpImm { is64: a64, lhs: al, imm: ai },
                    X64Inst::CmpImm { is64: b64, lhs: bl, imm: bi },
                ) => a64 == b64 && al == bl && ai == bi,
                (
                    X64Inst::Test { is64: a64, lhs: al, rhs: ar },
                    X64Inst::Test { is64: b64, lhs: bl, rhs: br },
                ) => a64 == b64 && ((al == bl && ar == br) || (al == br && ar == bl)),
                (
                    X64Inst::TestImm { is64: a64, lhs: al, imm: ai },
                    X64Inst::TestImm { is64: b64, lhs: bl, imm: bi },
                ) => a64 == b64 && al == bl && ai == bi,
                _ => false,
            }) {
                continue;
            }

            // 4.2. Delete no-op self-`CMov(dst, cc, dst, dst)` (for 32-bit, only when `dst` is already zero-extended).
            if let X64Inst::CMov { dst, is64, fval, tval, .. } = inst
                && dst == fval
                && dst == tval
                && (is64 || (dst.is_phys() && zext_bits[dst.phys_num() as usize] <= 32))
            {
                continue;
            }

            // 4.5. Narrow 64-bit `TestImm(lhs, imm >= 0)` -> 32-bit `test r32, imm32` (saves 1-byte REX.W prefix;
            //      `ZF` is identical for any `0..=0x7FFF_FFFF` mask when followed solely by `E|Ne` consumer!),
            //      narrow `CmpImm(zext8_lhs, 128..=255)` -> 2–4B `CmpImm8` (`cmp r8, imm8`, saves 3–5 bytes!), and
            //      narrow 64-bit `CmpImm(zext32_lhs, imm >= 0)` -> 32-bit `cmp r32, imm` for `E|Ne|B|Be|A|Ae`!
            if let X64Inst::TestImm { is64: true, lhs, imm } = inst
                && imm >= 0
                && let Some(next_inst) = old.get(idx + 1)
                && consumed_cc(next_inst).is_some()
                && flag_readers_all(&old[idx + 1..], |cc| matches!(cc, X64Cc::E | X64Cc::Ne))
            {
                inst = X64Inst::TestImm { is64: false, lhs, imm };
            } else if let X64Inst::CmpImm { lhs, imm, .. } = inst
                && (128..=255).contains(&imm)
                && lhs.is_phys()
                && (lhs.phys_num() as usize) < 16
                && zext_bits[lhs.phys_num() as usize] <= 8
                && let Some(next_inst) = old.get(idx + 1)
                && consumed_cc(next_inst).is_some()
                && flag_readers_all(&old[idx + 1..], |cc| {
                    matches!(cc, X64Cc::E | X64Cc::Ne | X64Cc::B | X64Cc::Be | X64Cc::A | X64Cc::Ae)
                })
            {
                inst = X64Inst::CmpImm8 { lhs, imm: imm as u8 };
            } else if let X64Inst::CmpImm { is64: true, lhs, imm } = inst
                && imm >= 0
                && lhs.is_phys()
                && zext_bits[lhs.phys_num() as usize] <= 32
                && let Some(next_inst) = old.get(idx + 1)
                && consumed_cc(next_inst).is_some()
                && flag_readers_all(&old[idx + 1..], |cc| {
                    matches!(cc, X64Cc::E | X64Cc::Ne | X64Cc::B | X64Cc::Be | X64Cc::A | X64Cc::Ae)
                })
            {
                inst = X64Inst::CmpImm { is64: false, lhs, imm };
            }

            // 5. Eliminate redundant `Test(r, r)` after matching flag-setting `Alu`/`AluImm`/`AluMem`/`Unary(Neg)`/
            //    `ShiftImm(amt>0)` — EVEN ACROSS intervening flag-preserving `Mov`/`Lea`/`Load`/`Store`/`Extend`/`CMov`!
            if let X64Inst::Test { is64, lhs, rhs } = inst
                && lhs == rhs
                && let Some((fr, fr64, kind)) = last_flag_res
                && fr == lhs
                && fr64 == is64
                && flags_read(&old[idx + 1..])
                && flag_readers_all(&old[idx + 1..], |cc| kind.covers(cc))
            {
                continue;
            }

            // 5.5. Fold `Test(r, r) + Jcc(E|Ne)` when `r` holds a known constant in `const_gprs` (and flags are dead!).
            if let X64Inst::Jcc { cc, target } = inst
                && matches!(cc, X64Cc::E | X64Cc::Ne)
                && !next_reads_flags
                && let Some(&X64Inst::Test { is64, lhs, rhs }) = out.last()
                && lhs == rhs
                && lhs.is_phys()
                && (lhs.phys_num() as usize) < 16
                && let Some((cv, c64)) = const_gprs[lhs.phys_num() as usize]
                && (!is64 || c64 || cv <= u32::MAX as u64)
            {
                let v = if is64 { cv } else { cv & 0xFFFF_FFFF };
                let taken = match cc {
                    X64Cc::E => v == 0,
                    X64Cc::Ne => v != 0,
                    _ => unreachable!(),
                };
                out.pop();
                last_cmp = None;
                last_flag_res = None;
                if !taken {
                    continue;
                }
                out.push(X64Inst::Jmp(target));
                break;
            }

            // 6. Private `[rsp]` spill slot store-to-load & memory-ALU forwarding (eliminates store-to-load stalls!).
            match inst {
                X64Inst::Load { dst, size, mem: X64Mem::Spill { off } }
                    if dst.is_phys()
                        && matches!(size, X64MemSize::U64 | X64MemSize::F32 | X64MemSize::F64 | X64MemSize::V128) =>
                {
                    if let Some(&(cached, csz)) = spill_cache.get(&off)
                        && csz == size
                    {
                        if cached == dst {
                            continue;
                        }
                        inst = X64Inst::Mov { dst, src: cached, class: size.class() };
                    }
                }
                X64Inst::VecBinMem { dst, elem, op, lhs, mem: X64Mem::Spill { off } } => {
                    if let Some(&(cached, X64MemSize::V128)) = spill_cache.get(&off) {
                        let cand = X64Inst::VecBin { dst, elem, op, lhs, rhs: cached };
                        if cand.tied_operand() == Some((dst, lhs))
                            && (!cached.is_phys() || cached.phys_num() != SCRATCH_XMM || !cand.scratch_use().1)
                        {
                            inst = cand;
                        }
                    }
                }
                X64Inst::AluMem { dst, is64, op, lhs, mem: X64Mem::Spill { off } } => {
                    if let Some(&(cached, X64MemSize::U64)) = spill_cache.get(&off) {
                        inst = X64Inst::Alu { dst, is64, op, lhs, rhs: cached };
                    }
                }
                X64Inst::CmpMem { is64, lhs, mem: X64Mem::Spill { off } } => {
                    if let Some(&(cached, X64MemSize::U64)) = spill_cache.get(&off) {
                        inst = X64Inst::Cmp { is64, lhs, rhs: cached };
                    }
                }
                X64Inst::FltBinMem { dst, is64, op, lhs, mem: X64Mem::Spill { off } } => {
                    let want = if is64 { X64MemSize::F64 } else { X64MemSize::F32 };
                    if let Some(&(cached, csz)) = spill_cache.get(&off)
                        && csz == want
                    {
                        inst = X64Inst::FltBin { dst, is64, op, lhs, rhs: cached };
                    }
                }
                X64Inst::UComiMem { is64, lhs, mem: X64Mem::Spill { off } } => {
                    let want = if is64 { X64MemSize::F64 } else { X64MemSize::F32 };
                    if let Some(&(cached, csz)) = spill_cache.get(&off)
                        && csz == want
                    {
                        inst = X64Inst::UComi { is64, lhs, rhs: cached };
                    }
                }
                _ => {}
            }

            // Capture `zext_bits` source state before invalidating `dst`.
            let prev_zext = zext_bits;
            let mov_src_zext = match inst {
                X64Inst::Mov { dst, src, class: X64RegClass::Gpr } if dst.is_phys() && src.is_phys() => {
                    Some((dst.phys_num(), prev_zext[src.phys_num() as usize]))
                }
                _ => None,
            };

            // Update tracked state for emitted instruction.
            invalidate_state(&inst, &mut const_gprs, &mut zext_bits, &mut spill_cache);
            if let Some((d, bits)) = mov_src_zext {
                zext_bits[d as usize] = bits;
            } else if let Some((d, bits)) = inst_defines_zext_bits(&inst, &prev_zext) {
                zext_bits[d as usize] = bits;
            }
            match inst {
                X64Inst::MovImm { dst, is64, val } if dst.is_phys() => {
                    let norm = if is64 { val } else { val & 0xFFFF_FFFF };
                    const_gprs[dst.phys_num() as usize] = Some((norm, is64));
                }
                X64Inst::Mov { dst, src, class: X64RegClass::Gpr } if dst.is_phys() && src.is_phys() => {
                    const_gprs[dst.phys_num() as usize] = const_gprs[src.phys_num() as usize];
                }
                X64Inst::Store { src, size, mem: X64Mem::Spill { off } } if src.is_phys() => {
                    let sz_bytes = size.bytes() as i32;
                    spill_cache.retain(|&o, &mut (_, s)| o + s.bytes() as i32 <= off || off + sz_bytes <= o);
                    spill_cache.insert(off, (src, size));
                }
                X64Inst::StoreImm { size, mem: X64Mem::Spill { off }, .. }
                | X64Inst::AluToMem { size, mem: X64Mem::Spill { off }, .. }
                | X64Inst::AluToMemImm { size, mem: X64Mem::Spill { off }, .. } => {
                    let sz_bytes = size.bytes() as i32;
                    spill_cache.retain(|&o, &mut (_, s)| o + s.bytes() as i32 <= off || off + sz_bytes <= o);
                }
                X64Inst::Load { dst, size, mem: X64Mem::Spill { off } } if dst.is_phys() => {
                    spill_cache.insert(off, (dst, size));
                }
                _ => {}
            }

            // Maintain live `last_cmp` & `last_flag_res` across flag-preserving instructions.
            if matches!(
                inst,
                X64Inst::Cmp { .. }
                    | X64Inst::CmpImm { .. }
                    | X64Inst::CmpImm8 { .. }
                    | X64Inst::Test { .. }
                    | X64Inst::TestImm { .. }
            ) {
                last_cmp = Some(inst.clone());
                last_flag_res = None;
            } else if let Some(fr) = flag_res_of_inst(&inst) {
                last_cmp = None;
                last_flag_res = Some(fr);
            } else if preserves_flags(&inst)
                || matches!(
                    inst,
                    X64Inst::SetCc { .. }
                    | X64Inst::CMov { .. }
                    | X64Inst::CMovMem { .. }
                    | X64Inst::Extend { .. }
                    | X64Inst::Jcc { .. }
                )
            {
                let defs = x64_gpr_def_mask(&inst);
                if let Some(ref lc) = last_cmp {
                    if (defs & x64_gpr_use_mask(lc)) != 0 {
                        last_cmp = None;
                    }
                }
                if let Some((fr, _, _)) = last_flag_res {
                    if fr.is_phys() && (defs & (1u16 << fr.phys_num())) != 0 {
                        last_flag_res = None;
                    }
                }
            } else {
                last_cmp = None;
                last_flag_res = None;
            }

            out.push(inst);
        }

        fuse_sink_sub_jcc(&mut out);
        fuse_macro_op_jcc(&mut out);
        const_gprs[SCRATCH_GPR as usize] = None;
        zext_bits[SCRATCH_GPR as usize] = 64;
        spill_cache.retain(|_, &mut (reg, sz)| {
            reg.is_phys()
                && match sz.class() {
                    X64RegClass::Gpr => reg.phys_num() != SCRATCH_GPR,
                    X64RegClass::Xmm => reg.phys_num() != super::mir::SCRATCH_XMM,
                }
        });
        exit_const_gprs[bi] = const_gprs;
        exit_zext_bits[bi] = zext_bits;
        exit_spill_cache[bi] = spill_cache;
        blk.insts = out;
    }

    // ---- Pass 1.5: Cross-block GPR liveness + forward-DAG multi-pred copy prop + dead-move deletion & retargeting ----
    let mut saved_phys_mask = 0u16;
    for (bit, &reg) in super::mir::CALLEE_SAVED_GPRS.iter().enumerate() {
        if (mf.saved_gpr_mask & (1u16 << bit)) != 0 {
            saved_phys_mask |= 1u16 << reg;
        }
    }
    let unsaved_cs_mask = CALLEE_SAVED_GPR_MASK & !saved_phys_mask;
    let live_in_gpr = compute_live_in_gpr_x64(mf);
    let fwd_preds_p15 = compute_forward_preds_x64(mf);
    exit_copy.clear();
    exit_copy.resize(mf.blocks.len(), [u8::MAX; 16]);
    let mut any_cross_block_prop = false;
    for bi in 0..mf.blocks.len() {
        let fp = fwd_preds_p15[bi];
        let init_copy = if fp.len == 1 {
            exit_copy[fp.preds[0] as usize]
        } else if fp.len > 1 {
            let mut c = exit_copy[fp.preds[0] as usize];
            for k in 1..fp.len as usize {
                let ck = &exit_copy[fp.preds[k] as usize];
                for r in 0..16 {
                    if c[r] != ck[r] {
                        c[r] = u8::MAX;
                    }
                }
            }
            c
        } else {
            [u8::MAX; 16]
        };
        let (ec, used_inh) =
            eliminate_redundant_moves_x64(&mut mf.blocks[bi].insts, bi, &live_in_gpr, unsaved_cs_mask, init_copy);
        exit_copy[bi] = ec;
        any_cross_block_prop |= used_inh;
    }
    if any_cross_block_prop {
        let live_in_gpr2 = compute_live_in_gpr_x64(mf);
        for bi in 0..mf.blocks.len() {
            eliminate_redundant_moves_backward_only_x64(&mut mf.blocks[bi].insts, bi, &live_in_gpr2, unsaved_cs_mask);
        }
    }

    // ---- Pass 1.6: Post-copy-prop 3-op `Lea` folding (catches `Mov + Add/Sub/Shl1` & `Lea + AddImm` newly exposed!) ----
    for blk in &mut mf.blocks {
        if blk.insts.len() < 2 {
            continue;
        }
        fill_flags_live_after(&blk.insts, &mut flags_live_after);
        let mut any_nop = false;
        let len = blk.insts.len();
        for i in 1..len {
            if matches!(blk.insts[i], X64Inst::Nop) || flags_live_after[i] {
                continue;
            }
            let Some(prev_i) = (0..i).rev().find(|&k| !matches!(blk.insts[k], X64Inst::Nop)) else {
                continue;
            };
            match (blk.insts[prev_i].clone(), blk.insts[i].clone()) {
                (
                    X64Inst::Mov { dst: pd, src: ps, class: X64RegClass::Gpr },
                    X64Inst::AluImm { dst, is64: true, op: X64AluOp::Add, lhs, imm },
                ) if pd.is_phys() && ps.is_phys() && pd != ps && dst == pd && lhs == pd => {
                    blk.insts[prev_i] = X64Inst::Nop;
                    blk.insts[i] = X64Inst::Lea { dst: pd, mem: X64Mem::BaseDisp { base: ps, disp: imm } };
                    any_nop = true;
                }
                (
                    X64Inst::Mov { dst: pd, src: ps, class: X64RegClass::Gpr },
                    X64Inst::AluImm { dst, is64: true, op: X64AluOp::Sub, lhs, imm },
                ) if pd.is_phys()
                    && ps.is_phys()
                    && pd != ps
                    && dst == pd
                    && lhs == pd
                    && imm.checked_neg().is_some() =>
                {
                    blk.insts[prev_i] = X64Inst::Nop;
                    blk.insts[i] = X64Inst::Lea { dst: pd, mem: X64Mem::BaseDisp { base: ps, disp: -imm } };
                    any_nop = true;
                }
                (
                    X64Inst::Mov { dst: pd, src: ps, class: X64RegClass::Gpr },
                    X64Inst::Alu { dst, is64: true, op: X64AluOp::Add, lhs, rhs },
                ) if pd.is_phys() && ps.is_phys() && pd != ps && dst == pd && lhs == pd && rhs.is_phys() && rhs != pd => {
                    let mem = if rhs != X64Reg::phys(RSP) {
                        Some(X64Mem::Sib { base: ps, idx: rhs, scale: 1, disp: 0 })
                    } else if ps != X64Reg::phys(RSP) {
                        Some(X64Mem::Sib { base: rhs, idx: ps, scale: 1, disp: 0 })
                    } else {
                        None
                    };
                    if let Some(mem) = mem {
                        blk.insts[prev_i] = X64Inst::Nop;
                        blk.insts[i] = X64Inst::Lea { dst: pd, mem };
                        any_nop = true;
                    }
                }
                (
                    X64Inst::Lea { dst: pd, mem: X64Mem::BaseDisp { base, disp: d1 } },
                    X64Inst::AluImm { dst, is64: true, op: op @ (X64AluOp::Add | X64AluOp::Sub), lhs, imm: d2 },
                ) if pd.is_phys() && dst == pd && lhs == pd => {
                    let nd = if op == X64AluOp::Add { d1.checked_add(d2) } else { d1.checked_sub(d2) };
                    if let Some(disp) = nd {
                        blk.insts[prev_i] = X64Inst::Nop;
                        blk.insts[i] = X64Inst::Lea { dst: pd, mem: X64Mem::BaseDisp { base, disp } };
                        any_nop = true;
                    }
                }
                (
                    X64Inst::Lea { dst: pd, mem: X64Mem::Sib { base, idx, scale, disp: d1 } },
                    X64Inst::AluImm { dst, is64: true, op: op @ (X64AluOp::Add | X64AluOp::Sub), lhs, imm: d2 },
                ) if pd.is_phys() && dst == pd && lhs == pd => {
                    let nd = if op == X64AluOp::Add { d1.checked_add(d2) } else { d1.checked_sub(d2) };
                    if let Some(disp) = nd {
                        blk.insts[prev_i] = X64Inst::Nop;
                        blk.insts[i] = X64Inst::Lea { dst: pd, mem: X64Mem::Sib { base, idx, scale, disp } };
                        any_nop = true;
                    }
                }
                _ => {}
            }
        }
        if any_nop {
            blk.insts.retain(|i| !matches!(i, X64Inst::Nop));
        }
    }

    // Return reusable scratch buffers to TLS (capped to avoid pinning memory after giant functions).
    let _ = PEEP_SCRATCH.try_with(|cell| {
        let mut s = cell.borrow_mut();
        const MAX_BLKS: usize = 4096;
        if exit_const_gprs.capacity() <= MAX_BLKS {
            exit_const_gprs.clear();
            s.exit_const_gprs = exit_const_gprs;
        }
        if exit_zext_bits.capacity() <= MAX_BLKS {
            exit_zext_bits.clear();
            s.exit_zext_bits = exit_zext_bits;
        }
        if exit_spill_cache.capacity() <= MAX_BLKS {
            for m in &mut exit_spill_cache {
                m.clear();
                if m.capacity() > 64 {
                    *m = FxMap::default();
                }
            }
            s.exit_spill_cache = exit_spill_cache;
        }
        if flags_live_after.capacity() <= 16_384 {
            flags_live_after.clear();
            s.flags_live_after = flags_live_after;
        }
        if exit_copy.capacity() <= MAX_BLKS {
            exit_copy.clear();
            s.exit_copy = exit_copy;
        }
    });

    // ---- Pass 1.65: Post-copy-prop `CmpImm(0) -> Test` + non-adjacent redundant `Test(r, r)` deletion & fusion ----
    // Pass 1.5 dead-move deletion and Pass 1.6 `Lea` folding can expose newly valid `alu`/`neg`/`shift` flag producers
    // before `test r, r` (including across intervening flag-preserving `mov`/`lea`/`load`/`store`/`cmov`!).
    for blk in &mut mf.blocks {
        if blk.insts.len() < 2 {
            continue;
        }
        let mut any_nop = false;
        let mut last_flag_res: Option<(X64Reg, bool, FlagResKind)> = None;
        let len = blk.insts.len();
        for i in 0..len {
            if let X64Inst::CmpImm { is64, lhs, imm: 0 } = blk.insts[i] {
                blk.insts[i] = X64Inst::Test { is64, lhs, rhs: lhs };
            }
            if let X64Inst::Test { is64, lhs, rhs } = blk.insts[i]
                && lhs == rhs
                && let Some((fr, fr64, kind)) = last_flag_res
                && fr == lhs
                && fr64 == is64
                && flags_read(&blk.insts[i + 1..])
                && flag_readers_all(&blk.insts[i + 1..], |cc| kind.covers(cc))
            {
                blk.insts[i] = X64Inst::Nop;
                any_nop = true;
                continue;
            }
            if let Some(fr) = flag_res_of_inst(&blk.insts[i]) {
                last_flag_res = Some(fr);
            } else if preserves_flags(&blk.insts[i])
                || matches!(
                    blk.insts[i],
                    X64Inst::Nop
                        | X64Inst::SetCc { .. }
                        | X64Inst::CMov { .. }
                        | X64Inst::CMovMem { .. }
                        | X64Inst::Extend { .. }
                        | X64Inst::Jcc { .. }
                )
            {
                if let Some((fr, _, _)) = last_flag_res {
                    if fr.is_phys() && (x64_gpr_def_mask(&blk.insts[i]) & (1u16 << fr.phys_num())) != 0 {
                        last_flag_res = None;
                    }
                }
            } else {
                last_flag_res = None;
            }
        }
        if any_nop {
            blk.insts.retain(|i| !matches!(i, X64Inst::Nop));
        }
        fuse_sink_sub_jcc(&mut blk.insts);
        fuse_macro_op_jcc(&mut blk.insts);
    }

    // ---- Pass 1.72: Zero-`push`/zero-`pop` `JmpTable` scratch assignment (`enum_dispatch_16`!) ----
    // Pick any dead caller-saved GPR (preferring `idx` itself when dead in all targets!) so `emit`
    // lowers `JmpTable` to 4 pure-register insns (`lea + movsxd + add + jmp`, 0 stack traffic!).
    if mf.blocks.iter().any(|b| matches!(b.insts.last(), Some(X64Inst::JmpTable { .. }))) {
        let live_in_jt = compute_live_in_gpr_x64(mf);
        for blk in &mut mf.blocks {
            if let Some(X64Inst::JmpTable { idx, tmp, targets }) = blk.insts.last_mut()
                && !tmp.is_phys()
                && idx.is_phys()
            {
                let mut live_targets = 0u16;
                for &t in targets.iter() {
                    live_targets |= live_in_jt.get(t as usize).copied().unwrap_or(0xFFFF);
                }
                let cands = [
                    idx.phys_num(),
                    super::mir::RAX,
                    RCX,
                    super::mir::RDX,
                    super::mir::RSI,
                    super::mir::RDI,
                    8,
                    9,
                    10,
                ];
                for cand in cands {
                    if cand < 16
                        && cand != RSP
                        && cand != RBP
                        && cand != SCRATCH_GPR
                        && (live_targets & (1u16 << cand)) == 0
                    {
                        *tmp = X64Reg::phys(cand);
                        break;
                    }
                }
            }
        }
    }

    // ---- Pass 1.73: Critical-path `AddImm(b, c); Lea(d, [a + b*s + disp])` -> `Lea(d, [a + b*s + disp + c*s]); AddImm(b, c)` ----
    // Breaks the 2-cycle serial chain (`step += 1; pos = pos + step` in `swisstable_probe`!) into 2 parallel 1-cycle
    // ops while preserving exact RFLAGS (since `AluImm` still runs second and `Lea` does not touch RFLAGS!).
    for blk in &mut mf.blocks {
        let len = blk.insts.len();
        if len < 2 {
            continue;
        }
        let mut i = 0;
        while i + 1 < len {
            if let X64Inst::AluImm { dst: b, is64: true, op: X64AluOp::Add, lhs: bl, imm } = blk.insts[i]
                && b == bl
                && b.is_phys()
                && b.phys_num() != RSP
            {
                let mut swapped = false;
                match blk.insts[i + 1] {
                    X64Inst::Lea { dst: d, mem: X64Mem::Sib { base: a, idx, scale, disp } } if d != b => {
                        if idx == b
                            && a != b
                            && let Some(delta) = imm.checked_mul(scale as i32)
                            && let Some(new_disp) = disp.checked_add(delta)
                        {
                            let alu = blk.insts[i].clone();
                            blk.insts[i] =
                                X64Inst::Lea { dst: d, mem: X64Mem::Sib { base: a, idx: b, scale, disp: new_disp } };
                            blk.insts[i + 1] = alu;
                            swapped = true;
                        } else if a == b
                            && idx != b
                            && let Some(new_disp) = disp.checked_add(imm)
                        {
                            let alu = blk.insts[i].clone();
                            blk.insts[i] =
                                X64Inst::Lea { dst: d, mem: X64Mem::Sib { base: b, idx, scale, disp: new_disp } };
                            blk.insts[i + 1] = alu;
                            swapped = true;
                        }
                    }
                    X64Inst::Alu { dst: d, is64: true, op: X64AluOp::Add, lhs: dl, rhs: dr }
                        if d == dl
                            && dr == b
                            && d != b
                            && d.is_phys()
                            && d.phys_num() != RSP
                            && !flags_read(&blk.insts[i + 2..]) =>
                    {
                        let alu = blk.insts[i].clone();
                        blk.insts[i] =
                            X64Inst::Lea { dst: d, mem: X64Mem::Sib { base: d, idx: b, scale: 1, disp: imm } };
                        blk.insts[i + 1] = alu;
                        swapped = true;
                    }
                    _ => {}
                }
                if swapped {
                    i += 2;
                    continue;
                }
            }
            i += 1;
        }
    }

    // ---- Pass 1.75: Post-RA XMM redundant-move elimination, untied XMM retargeting & dead-XMM Load->FltMem ----
    eliminate_redundant_xmm_moves_x64(mf);

    // ---- Pass 1.8: Dead `[rsp + off]` spill-store elimination + frameless 0-byte leaf reclaim ----
    eliminate_dead_spill_stores_x64(mf);

    // ---- Pass 1.9: Post-RA branchless diamond if-conversion (`Jcc + Mov/Jmp -> CMov`) ----
    if_convert_small_diamonds_x64(mf);

    // ---- Pass 2: Trampoline threading, dead-trampoline pruning, backedge inlining & fallthrough removal ----
    let nb = mf.blocks.len();
    if nb <= 1 {
        return;
    }

    // Identify pure `Jmp(target)` trampoline blocks (`bi > 0`, 1 instruction).
    let mut tramp: Vec<Option<u32>> = vec![None; nb];
    for (bi, blk) in mf.blocks.iter().enumerate() {
        if bi > 0
            && blk.insts.len() == 1
            && let X64Inst::Jmp(t) = blk.insts[0]
            && t as usize != bi
        {
            tramp[bi] = Some(t);
        }
    }
    let resolve_tramp = |mut t: u32| -> u32 {
        for _ in 0..8 {
            if let Some(nt) = tramp.get(t as usize).copied().flatten() {
                if nt == t {
                    break;
                }
                t = nt;
            } else {
                break;
            }
        }
        t
    };

    for bi in 0..nb {
        for inst in &mut mf.blocks[bi].insts {
            match inst {
                X64Inst::Jmp(t) | X64Inst::Jcc { target: t, .. } | X64Inst::JmpFcc { target: t, .. } => {
                    *t = resolve_tramp(*t);
                }
                X64Inst::JmpTable { targets, .. } => {
                    for t in targets {
                        *t = resolve_tramp(*t);
                    }
                }
                _ => {}
            }
        }
    }

    // Count incoming references (including landing pads and fallthroughs!) to prune unreachable pure trampolines
    // and safely inline single-pred hot backedge trampolines!
    let mut pred_cnt = vec![0u32; nb];
    pred_cnt[0] = 1;
    for bi in 0..nb {
        let mut falls = true;
        for inst in &mf.blocks[bi].insts {
            match inst {
                X64Inst::Jmp(t) => {
                    if (*t as usize) < nb {
                        pred_cnt[*t as usize] += 1;
                    }
                    falls = false;
                }
                X64Inst::Jcc { target: t, .. } | X64Inst::JmpFcc { target: t, .. } => {
                    if (*t as usize) < nb {
                        pred_cnt[*t as usize] += 1;
                    }
                }
                X64Inst::JmpTable { targets, .. } => {
                    for &t in targets {
                        if (t as usize) < nb {
                            pred_cnt[t as usize] += 1;
                        }
                    }
                    falls = false;
                }
                X64Inst::Call { lpad: Some(lp), .. } => {
                    if (*lp as usize) < nb {
                        pred_cnt[*lp as usize] += 1;
                    }
                }
                X64Inst::Ret { .. } | X64Inst::TailCall { .. } | X64Inst::Trap => {
                    falls = false;
                }
                _ => {}
            }
        }
        if falls && bi + 1 < nb {
            pred_cnt[bi + 1] += 1;
        }
    }
    for bi in 1..nb {
        if pred_cnt[bi] == 0 && tramp[bi].is_some() {
            mf.blocks[bi].insts.clear();
        }
    }

    // Pass 2.5: Tiny frameless `Ret` tail-duplication (inline `<= 2`-insn pure `Ret` blocks into `Jmp(ret_bb)`
    // sites when the function has zero prologue/epilogue, eliminating unconditional `jmp` hops with zero bloat!).
    if !mf.has_fp && mf.saved_gpr_mask == 0 && mf.frame_bytes == 0 {
        for bi in 0..nb {
            if let Some(&X64Inst::Jmp(tgt)) = mf.blocks[bi].insts.last() {
                let ti = tgt as usize;
                if ti != bi
                    && ti < nb
                    && (1..=2).contains(&mf.blocks[ti].insts.len())
                    && matches!(mf.blocks[ti].insts.last(), Some(X64Inst::Ret { .. }))
                    && mf.blocks[ti].insts[..mf.blocks[ti].insts.len() - 1].iter().all(|inst| {
                        matches!(
                            inst,
                            X64Inst::Mov { class: X64RegClass::Gpr, .. } | X64Inst::MovImm { .. }
                        )
                    })
                {
                    let tail = mf.blocks[ti].insts.clone();
                    mf.blocks[bi].insts.pop();
                    mf.blocks[bi].insts.extend(tail);
                    if pred_cnt[ti] > 0 {
                        pred_cnt[ti] -= 1;
                    }
                }
            }
        }
    }

    // Pass 2.6: Tiny hot loop-latch tail-duplication (`enum_dispatch_16` switch-merge latch!).
    // When multiple small hot blocks inside the same loop end with `Jmp(latch)` where `latch` is a tiny
    // pure-ALU loop latch (`<= 7` insns ending in `Jcc(exit/hdr); Jmp(hdr/exit)`), duplicate `latch` into
    // each arm to eliminate the unconditional `jmp latch` hop on 100% of loop iterations!
    if nb >= 4 {
        let mut latch_bodies: Vec<Option<Vec<X64Inst>>> = vec![None; nb];
        for ti in 1..nb {
            let blk = &mf.blocks[ti];
            let len = blk.insts.len();
            if blk.loop_depth == 0
                || blk.is_cold
                || !(2..=7).contains(&len)
                || !(2..=16).contains(&pred_cnt[ti])
            {
                continue;
            }
            let ends_latch = len >= 2
                && matches!(blk.insts[len - 2], X64Inst::Jcc { .. })
                && matches!(blk.insts[len - 1], X64Inst::Jmp(_));
            if !ends_latch {
                continue;
            }
            let is_backedge = match (blk.insts[len - 2].clone(), blk.insts[len - 1].clone()) {
                (X64Inst::Jcc { target: t1, .. }, X64Inst::Jmp(t2)) => {
                    ((t1 as usize) < ti && mf.blocks[t1 as usize].loop_depth >= blk.loop_depth)
                        || ((t2 as usize) < ti && mf.blocks[t2 as usize].loop_depth >= blk.loop_depth)
                }
                _ => false,
            };
            if !is_backedge {
                continue;
            }
            let pure_small = blk.insts.iter().all(|inst| {
                !inst.is_call_like()
                    && !matches!(
                        inst,
                        X64Inst::JmpTable { .. }
                            | X64Inst::MemCpy { .. }
                            | X64Inst::SlotCopy { .. }
                            | X64Inst::AtomicLoad { .. }
                            | X64Inst::AtomicStore { .. }
                            | X64Inst::AtomicRmw { .. }
                            | X64Inst::AtomicCas { .. }
                            | X64Inst::Fence { .. }
                    )
            });
            if pure_small {
                latch_bodies[ti] = Some(blk.insts.clone());
            }
        }
        for bi in 0..nb {
            if mf.blocks[bi].insts.len() > 16 || mf.blocks[bi].is_cold {
                continue;
            }
            if let Some(&X64Inst::Jmp(tgt)) = mf.blocks[bi].insts.last() {
                let ti = tgt as usize;
                if ti != bi
                    && ti < nb
                    && mf.blocks[bi].loop_depth == mf.blocks[ti].loop_depth
                    && latch_bodies[bi].is_none()
                    && let Some(ref body) = latch_bodies[ti]
                {
                    mf.blocks[bi].insts.pop();
                    mf.blocks[bi].insts.extend(body.iter().cloned());
                    if pred_cnt[ti] > 0 {
                        pred_cnt[ti] -= 1;
                    }
                }
            }
        }
        for ti in 1..nb {
            if pred_cnt[ti] == 0 && latch_bodies[ti].is_some() {
                mf.blocks[ti].insts.clear();
            }
        }
    }

    // Pass 3.5: Sink ALL `is_cold` & `lpad` blocks strictly AFTER ALL hot blocks on x86_64 too
    // (packs hot edge-split Phi trampolines together with hot blocks, unlocking 2-byte `rel8` short branches!).
    if nb > 2 {
        let mut is_lpad = vec![false; nb];
        for blk in &mf.blocks {
            for inst in &blk.insts {
                if let X64Inst::Call { lpad: Some(lp), .. } = *inst
                    && (lp as usize) < nb
                {
                    is_lpad[lp as usize] = true;
                }
            }
        }
        let mut saw_cold = false;
        let mut needs_sink = false;
        for bi in 1..nb {
            if mf.blocks[bi].insts.is_empty() {
                continue;
            }
            if mf.blocks[bi].is_cold || is_lpad[bi] {
                saw_cold = true;
            } else if saw_cold {
                needs_sink = true;
                break;
            }
        }
        if needs_sink {
            // Materialize explicit fallthrough `Jmp(next_non_empty)` so arbitrary reordering preserves exact CFG.
            for bi in 0..nb {
                if mf.blocks[bi].insts.is_empty() {
                    continue;
                }
                let ends_term = matches!(
                    mf.blocks[bi].insts.last(),
                    Some(X64Inst::Jmp(_) | X64Inst::Ret { .. } | X64Inst::TailCall { .. } | X64Inst::Trap | X64Inst::JmpTable { .. })
                );
                if !ends_term
                    && let Some(nxt) = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty())
                {
                    mf.blocks[bi].insts.push(X64Inst::Jmp(nxt as u32));
                }
            }
            let mut order: Vec<usize> = Vec::with_capacity(nb);
            order.push(0);
            for bi in 1..nb {
                if !mf.blocks[bi].is_cold && !is_lpad[bi] {
                    order.push(bi);
                }
            }
            for bi in 1..nb {
                if mf.blocks[bi].is_cold || is_lpad[bi] {
                    order.push(bi);
                }
            }
            let mut remap = vec![0u32; nb];
            for (new_i, &old_i) in order.iter().enumerate() {
                remap[old_i] = new_i as u32;
            }
            let mut old_blocks: Vec<Option<super::mir::X64Block>> = mf.blocks.drain(..).map(Some).collect();
            let mut new_blocks = Vec::with_capacity(nb);
            for &old_i in &order {
                let mut blk = old_blocks[old_i].take().unwrap();
                for inst in &mut blk.insts {
                    match inst {
                        X64Inst::Jmp(t) | X64Inst::Jcc { target: t, .. } | X64Inst::JmpFcc { target: t, .. } => {
                            *t = remap[*t as usize];
                        }
                        X64Inst::JmpTable { targets, .. } => {
                            for t in targets {
                                *t = remap[*t as usize];
                            }
                        }
                        X64Inst::Call { lpad: Some(lp), .. } => {
                            *lp = remap[*lp as usize];
                        }
                        _ => {}
                    }
                }
                for s in &mut blk.succs {
                    *s = remap[*s as usize];
                }
                new_blocks.push(blk);
            }
            mf.blocks = new_blocks;
        }
    }

    // Pass 3.6: Pre-header outer-loop latch placement + identical-tail merging (turns 2-taken-branch
    // inner-exit -> outer-latch -> outer-header chains like `swisstable_probe` hit/miss into 1 taken
    // branch + fallthrough into `hdr`, matching Clang `-O3`!).
    place_outer_loop_latches_before_header_x64(mf);

    // Recompute exact `pred_cnt` AFTER Passes 2.5, 2.6 (tail-duplication adds new edges!), 3.5 (cold sinking),
    // and 3.6 (outer-loop latch placement), BEFORE single-pred trampoline inlining steals any trampoline body!
    pred_cnt.fill(0);
    if nb > 0 {
        pred_cnt[0] = 1;
    }
    for bi in 0..nb {
        if mf.blocks[bi].insts.is_empty() {
            continue;
        }
        let mut falls = true;
        for inst in &mf.blocks[bi].insts {
            match inst {
                X64Inst::Jmp(t) => {
                    if (*t as usize) < nb {
                        pred_cnt[*t as usize] += 1;
                    }
                    falls = false;
                }
                X64Inst::Jcc { target: t, .. } | X64Inst::JmpFcc { target: t, .. } => {
                    if (*t as usize) < nb {
                        pred_cnt[*t as usize] += 1;
                    }
                }
                X64Inst::JmpTable { targets, .. } => {
                    for &t in targets {
                        if (t as usize) < nb {
                            pred_cnt[t as usize] += 1;
                        }
                    }
                    falls = false;
                }
                X64Inst::Call { lpad: Some(lp), .. } => {
                    if (*lp as usize) < nb {
                        pred_cnt[*lp as usize] += 1;
                    }
                }
                X64Inst::Ret { .. } | X64Inst::TailCall { .. } | X64Inst::Trap => {
                    falls = false;
                }
                _ => {}
            }
        }
        if falls
            && let Some(nxt) = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty())
        {
            pred_cnt[nxt] += 1;
        }
    }

    let is_inlinable_tramp = |insts: &[X64Inst]| -> bool {
        insts.len() >= 2
            && insts[..insts.len() - 1].iter().all(|inst| {
                !inst.is_call_like()
                    && !matches!(
                        inst,
                        X64Inst::Jmp(_)
                            | X64Inst::JmpTable { .. }
                            | X64Inst::Ret { .. }
                            | X64Inst::TailCall { .. }
                            | X64Inst::Trap
                    )
            })
    };

    for bi in 0..nb {
        let mut next_bb = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty()).map(|k| k as u32);
        let mut len = mf.blocks[bi].insts.len();
        // Inline small single-pred hot backedge trampoline (`Jcc(cc, tr); Jmp(exit)` where `exit == next_bb` and
        // `tr` is `<1..4 insns>; Jmp(hdr)` with `hdr <= bi`) -> `Jcc(cc.invert(), exit); <insns>; Jmp(hdr)`.
        // Fall through to hot-backedge inversion below so an inlined outer-loop latch (`Jcc(exit); Jmp(hdr)`)
        // ALSO inverts to `Jcc(!cc, hdr); Jmp(exit)` (1 macro-fused branch on every `swisstable_probe` hit!).
        if len >= 2
            && let Some(nbb) = next_bb
            && let X64Inst::Jcc { cc, target: tr } = mf.blocks[bi].insts[len - 2]
            && let X64Inst::Jmp(exit) = mf.blocks[bi].insts[len - 1]
            && exit == nbb
            && tr != nbb
            && (tr as usize) < nb
            && (tr as usize) > bi
            && pred_cnt[tr as usize] == 1
            && mf.blocks[tr as usize].insts.len() >= 2
            && mf.blocks[tr as usize].insts.len() <= 5
            && let Some(&X64Inst::Jmp(hdr)) = mf.blocks[tr as usize].insts.last()
            && (hdr as usize) <= bi
            && is_inlinable_tramp(&mf.blocks[tr as usize].insts)
        {
            let mut body = std::mem::take(&mut mf.blocks[tr as usize].insts);
            body.pop(); // remove trailing `Jmp(hdr)`
            mf.blocks[bi].insts[len - 2] = X64Inst::Jcc { cc: cc.invert(), target: exit };
            mf.blocks[bi].insts.pop(); // remove `Jmp(exit)`
            mf.blocks[bi].insts.extend(body);
            mf.blocks[bi].insts.push(X64Inst::Jmp(hdr));
            next_bb = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty()).map(|k| k as u32);
            len = mf.blocks[bi].insts.len();
        } else if len >= 1
            && let Some(nbb) = next_bb
            && let X64Inst::Jmp(tr) = mf.blocks[bi].insts[len - 1]
            && tr != nbb
            && (tr as usize) > bi
            && (tr as usize) < nb
            && pred_cnt[tr as usize] == 1
            && !mf.blocks[tr as usize].is_cold
            && (2..=5).contains(&mf.blocks[tr as usize].insts.len())
            && let Some(&X64Inst::Jmp(dst)) = mf.blocks[tr as usize].insts.last()
            && dst == nbb
            && is_inlinable_tramp(&mf.blocks[tr as usize].insts)
        {
            // Inline single-pred fallthrough setup trampoline (`Jmp(tr)` where `tr` is `<setup>; Jmp(next_bb)`,
            // e.g. `xor ebx, ebx; jmp loop_hdr`) directly into `bi` so `bi` falls straight through into `next_bb`!
            let body = std::mem::take(&mut mf.blocks[tr as usize].insts);
            mf.blocks[bi].insts.pop();
            mf.blocks[bi].insts.extend(body);
            next_bb = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty()).map(|k| k as u32);
            len = mf.blocks[bi].insts.len();
        }
        // Invert `Jcc(cc, next_bb); Jmp(other)` -> `Jcc(cc.invert(), other)`.
        if len >= 2
            && let Some(nbb) = next_bb
            && let X64Inst::Jcc { cc, target } = mf.blocks[bi].insts[len - 2]
            && let X64Inst::Jmp(other) = mf.blocks[bi].insts[len - 1]
            && target == nbb
            && other != nbb
        {
            mf.blocks[bi].insts[len - 2] = X64Inst::Jcc { cc: cc.invert(), target: other };
            mf.blocks[bi].insts.pop();
        } else if len >= 2
            && let Some(nbb) = next_bb
            && let X64Inst::JmpFcc { op, target } = mf.blocks[bi].insts[len - 2]
            && let X64Inst::Jmp(other) = mf.blocks[bi].insts[len - 1]
            && target == nbb
            && other != nbb
            && matches!(op, crate::ir::FCmpOp::Gt | crate::ir::FCmpOp::Ge)
        {
            // NaN-exact inversion of `ucomiss/ucomisd`: `ja` (!CF && !ZF) -> `jbe` (CF || ZF); `jae` (!CF) -> `jb` (CF).
            let inv_cc = if op == crate::ir::FCmpOp::Gt { X64Cc::Be } else { X64Cc::B };
            mf.blocks[bi].insts[len - 2] = X64Inst::Jcc { cc: inv_cc, target: other };
            mf.blocks[bi].insts.pop();
        } else if len >= 2
            && let X64Inst::Jcc { cc, target } = mf.blocks[bi].insts[len - 2]
            && let X64Inst::Jmp(other) = mf.blocks[bi].insts[len - 1]
            && next_bb != Some(other)
            && target != other
            && (target as usize) < nb
            && (other as usize) < nb
        {
            // Hot-backedge / hot-target branch inversion: when neither target is fallthrough `next_bb`,
            // invert `Jcc(exit/cold); Jmp(hot_backedge/hot)` -> `Jcc(!cc, hot_backedge/hot); Jmp(exit/cold)`
            // so BOTH inner AND outer loop latches (e.g. `swisstable_probe` hit -> outer loop!) execute ONE
            // macro-fused taken branch instead of TWO (`je done; jmp loop`)!
            let t_blk = &mf.blocks[target as usize];
            let o_blk = &mf.blocks[other as usize];
            let hot_backedge = (other as usize) <= bi
                && o_blk.loop_depth >= 1
                && !o_blk.is_cold
                && (t_blk.loop_depth < o_blk.loop_depth || t_blk.is_cold);
            let hot_vs_cold = t_blk.is_cold && !o_blk.is_cold;
            if hot_backedge || hot_vs_cold {
                mf.blocks[bi].insts[len - 2] = X64Inst::Jcc { cc: cc.invert(), target: other };
                mf.blocks[bi].insts[len - 1] = X64Inst::Jmp(target);
            }
        }
        // Drop redundant fallthrough `Jmp(next_bb)`.
        if let Some(nbb) = next_bb
            && let Some(&X64Inst::Jmp(t)) = mf.blocks[bi].insts.last()
            && t == nbb
        {
            mf.blocks[bi].insts.pop();
        }
    }

    // Pass 4.4: Negative-index pointer-bump loop coalescing (runs after Pass 2–4 trampoline cleanup & backedge inversion!).
    coalesce_counted_loop_ptr_bumps_x64(mf);

    // Pass 4.5: Prepare entry early-return fast paths for `x64::emit::detect_entry_shrink_wrap_x64`.
    prep_entry_shrink_wrap_x64(mf);
}

/// Pass 3.6: Pre-header outer-loop latch placement + identical-tail merging.
///
/// When an outer loop header `hdr` (entered from lower-depth `pre`) has a small taken-branch-reached backedge latch
/// `latch > hdr` (e.g. `cmp ptr, end; jne hdr; jmp exit` reached via `break`/inner-loop exits), moving `latch`
/// (plus an optional sibling `hit` block that either jumps to `latch` or shares its exact tail) immediately BEFORE
/// `hdr` turns `inner_exit ->(taken)-> latch ->(taken)-> hdr` into `inner_exit ->(taken)-> latch ->(fallthrough)-> hdr`
/// (1 taken branch per outer iteration instead of 2, matching Clang `-O3`'s `swisstable_probe` layout!).
fn place_outer_loop_latches_before_header_x64(mf: &mut X64Func) {
    let nb = mf.blocks.len();
    if nb < 5 {
        return;
    }
    let has_nested = mf.blocks.iter().any(|b| !b.is_cold && b.loop_depth >= 2);
    if !has_nested {
        return;
    }

    let mut is_lpad = vec![false; nb];
    let mut fallen_into = vec![false; nb];
    for bi in 0..nb {
        if mf.blocks[bi].insts.is_empty() {
            continue;
        }
        for inst in &mf.blocks[bi].insts {
            if let X64Inst::Call { lpad: Some(lp), .. } = *inst
                && (lp as usize) < nb
            {
                is_lpad[lp as usize] = true;
            }
        }
        let ends_term = matches!(
            mf.blocks[bi].insts.last(),
            Some(
                X64Inst::Jmp(_)
                    | X64Inst::Ret { .. }
                    | X64Inst::TailCall { .. }
                    | X64Inst::Trap
                    | X64Inst::JmpTable { .. }
            )
        );
        if !ends_term
            && let Some(nxt) = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty())
        {
            fallen_into[nxt] = true;
        }
    }

    let backedge_header_of = |bi: usize| -> Option<usize> {
        let blk = &mf.blocks[bi];
        if blk.is_cold || is_lpad[bi] || blk.loop_depth < 1 || blk.insts.len() < 2 || blk.insts.len() > 8 {
            return None;
        }
        // Reject blocks with calls or earlier control-flow jumps inside their body.
        let len = blk.insts.len();
        if blk.insts[..len - 2].iter().any(|i| {
            i.is_call_like()
                || matches!(
                    i,
                    X64Inst::Jmp(_)
                        | X64Inst::Jcc { .. }
                        | X64Inst::JmpFcc { .. }
                        | X64Inst::JmpTable { .. }
                        | X64Inst::Ret { .. }
                        | X64Inst::TailCall { .. }
                        | X64Inst::Trap
                )
        }) {
            return None;
        }
        let X64Inst::Jcc { target: t, .. } = blk.insts[len - 2] else {
            return None;
        };
        let X64Inst::Jmp(o) = blk.insts[len - 1] else {
            return None;
        };
        let (tu, ou) = (t as usize, o as usize);
        if tu >= nb || ou >= nb || tu == ou {
            return None;
        }
        let d = blk.loop_depth;
        if tu < bi && mf.blocks[tu].loop_depth == d && !mf.blocks[tu].is_cold && mf.blocks[ou].loop_depth < d {
            Some(tu)
        } else if ou < bi && mf.blocks[ou].loop_depth == d && !mf.blocks[ou].is_cold && mf.blocks[tu].loop_depth < d {
            Some(ou)
        } else {
            None
        }
    };

    // Collect `(hdr, optional_hit, latch, strip_tail_from_hit)` moves.
    let mut moves: Vec<(usize, Option<(usize, bool)>, usize)> = Vec::new();
    let mut moved = vec![false; nb];
    let mut claimed_hdr = vec![false; nb];
    for hdr in 1..nb {
        let hblk = &mf.blocks[hdr];
        if hblk.is_cold || is_lpad[hdr] || hblk.loop_depth == 0 || hblk.insts.is_empty() || claimed_hdr[hdr] {
            continue;
        }
        let Some(pre) = (0..hdr).rev().find(|&k| !mf.blocks[k].insts.is_empty()) else {
            continue;
        };
        if mf.blocks[pre].loop_depth >= hblk.loop_depth {
            continue;
        }
        // Require a nested deeper loop inside `(hdr..)` before the latch so this only fires on true
        // outer loops whose inner exits jump to the latch (never simple straight-line single loops).
        let mut best_latch: Option<usize> = None;
        for bi in (hdr + 1)..nb {
            if moved[bi] || fallen_into[bi] {
                continue;
            }
            if backedge_header_of(bi) == Some(hdr)
                && best_latch.is_none_or(|cur| mf.blocks[bi].insts.len() < mf.blocks[cur].insts.len())
            {
                best_latch = Some(bi);
            }
        }
        let Some(latch) = best_latch else {
            continue;
        };
        if !mf.blocks[(hdr + 1)..latch].iter().any(|b| !b.is_cold && b.loop_depth > hblk.loop_depth) {
            continue;
        }
        // Optionally pair one sibling `hit` block that either ends in `Jmp(latch)` or shares `latch`'s exact
        // instruction sequence as its suffix (stripping the duplicated suffix so `hit` falls straight into `latch`!).
        let llen = mf.blocks[latch].insts.len();
        let mut opt_hit: Option<(usize, bool)> = None;
        for bi in (hdr + 1)..nb {
            if bi == latch || moved[bi] || fallen_into[bi] || is_lpad[bi] {
                continue;
            }
            let b = &mf.blocks[bi];
            if b.is_cold || b.loop_depth != hblk.loop_depth || b.insts.len() < 2 || b.insts.len() > 8 {
                continue;
            }
            let is_clean_prefix = |slice: &[X64Inst]| {
                slice.iter().all(|i| {
                    !i.is_call_like()
                        && !matches!(
                            i,
                            X64Inst::Jmp(_)
                                | X64Inst::Jcc { .. }
                                | X64Inst::JmpFcc { .. }
                                | X64Inst::JmpTable { .. }
                                | X64Inst::Ret { .. }
                                | X64Inst::TailCall { .. }
                                | X64Inst::Trap
                        )
                })
            };
            let inst_eq = |a: &X64Inst, b: &X64Inst| -> bool {
                match (a, b) {
                    (
                        X64Inst::Cmp { is64: a0, lhs: a1, rhs: a2 },
                        X64Inst::Cmp { is64: b0, lhs: b1, rhs: b2 },
                    ) => a0 == b0 && a1 == b1 && a2 == b2,
                    (
                        X64Inst::CmpImm { is64: a0, lhs: a1, imm: a2 },
                        X64Inst::CmpImm { is64: b0, lhs: b1, imm: b2 },
                    ) => a0 == b0 && a1 == b1 && a2 == b2,
                    (
                        X64Inst::Test { is64: a0, lhs: a1, rhs: a2 },
                        X64Inst::Test { is64: b0, lhs: b1, rhs: b2 },
                    ) => a0 == b0 && a1 == b1 && a2 == b2,
                    (
                        X64Inst::TestImm { is64: a0, lhs: a1, imm: a2 },
                        X64Inst::TestImm { is64: b0, lhs: b1, imm: b2 },
                    ) => a0 == b0 && a1 == b1 && a2 == b2,
                    (
                        X64Inst::Alu { dst: a0, is64: a1, op: a2, lhs: a3, rhs: a4 },
                        X64Inst::Alu { dst: b0, is64: b1, op: b2, lhs: b3, rhs: b4 },
                    ) => a0 == b0 && a1 == b1 && a2 == b2 && a3 == b3 && a4 == b4,
                    (
                        X64Inst::AluImm { dst: a0, is64: a1, op: a2, lhs: a3, imm: a4 },
                        X64Inst::AluImm { dst: b0, is64: b1, op: b2, lhs: b3, imm: b4 },
                    ) => a0 == b0 && a1 == b1 && a2 == b2 && a3 == b3 && a4 == b4,
                    (
                        X64Inst::Mov { dst: a0, src: a1, class: a2 },
                        X64Inst::Mov { dst: b0, src: b1, class: b2 },
                    ) => a0 == b0 && a1 == b1 && a2 == b2,
                    (
                        X64Inst::Jcc { cc: a0, target: a1 },
                        X64Inst::Jcc { cc: b0, target: b1 },
                    ) => a0 == b0 && a1 == b1,
                    (X64Inst::Jmp(a0), X64Inst::Jmp(b0)) => a0 == b0,
                    _ => false,
                }
            };
            if matches!(b.insts.last(), Some(&X64Inst::Jmp(t)) if t == latch as u32)
                && is_clean_prefix(&b.insts[..b.insts.len() - 1])
            {
                opt_hit = Some((bi, false));
                break;
            }
            if b.insts.len() > llen
                && b.insts[b.insts.len() - llen..]
                    .iter()
                    .zip(&mf.blocks[latch].insts)
                    .all(|(x, y)| inst_eq(x, y))
                && is_clean_prefix(&b.insts[..b.insts.len() - llen])
            {
                opt_hit = Some((bi, true));
                break;
            }
        }

        claimed_hdr[hdr] = true;
        moved[latch] = true;
        if let Some((hit, _)) = opt_hit {
            moved[hit] = true;
        }
        moves.push((hdr, opt_hit, latch));
    }

    if moves.is_empty() {
        return;
    }

    // Materialize explicit fallthrough `Jmp(next_non_empty)` on every block so arbitrary reordering is 100% CFG-exact.
    for bi in 0..nb {
        if mf.blocks[bi].insts.is_empty() {
            continue;
        }
        let ends_term = matches!(
            mf.blocks[bi].insts.last(),
            Some(
                X64Inst::Jmp(_)
                    | X64Inst::Ret { .. }
                    | X64Inst::TailCall { .. }
                    | X64Inst::Trap
                    | X64Inst::JmpTable { .. }
            )
        );
        if !ends_term
            && let Some(nxt) = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty())
        {
            mf.blocks[bi].insts.push(X64Inst::Jmp(nxt as u32));
        }
    }

    // Strip duplicated latch suffix from paired `hit` blocks (now falling straight through into `latch`).
    for &(_, opt_hit, latch) in &moves {
        if let Some((hit, true)) = opt_hit {
            let llen = mf.blocks[latch].insts.len();
            let new_len = mf.blocks[hit].insts.len() - llen;
            mf.blocks[hit].insts.truncate(new_len);
            mf.blocks[hit].insts.push(X64Inst::Jmp(latch as u32));
            mf.blocks[hit].succs = vec![latch as u32];
        }
    }

    // Build new block order inserting `[hit?, latch]` immediately before each target `hdr`.
    let mut order: Vec<usize> = Vec::with_capacity(nb);
    for bi in 0..nb {
        if moved[bi] {
            continue;
        }
        if let Some(&(_, opt_hit, latch)) = moves.iter().find(|&&(h, _, _)| h == bi) {
            if let Some((hit, _)) = opt_hit {
                order.push(hit);
            }
            order.push(latch);
        }
        order.push(bi);
    }
    debug_assert_eq!(order.len(), nb);

    let mut remap = vec![0u32; nb];
    for (new_i, &old_i) in order.iter().enumerate() {
        remap[old_i] = new_i as u32;
    }
    let mut old_blocks: Vec<Option<super::mir::X64Block>> = mf.blocks.drain(..).map(Some).collect();
    let mut new_blocks = Vec::with_capacity(nb);
    for &old_i in &order {
        let mut blk = old_blocks[old_i].take().unwrap();
        for inst in &mut blk.insts {
            match inst {
                X64Inst::Jmp(t) | X64Inst::Jcc { target: t, .. } | X64Inst::JmpFcc { target: t, .. } => {
                    *t = remap[*t as usize];
                }
                X64Inst::JmpTable { targets, .. } => {
                    for t in targets {
                        *t = remap[*t as usize];
                    }
                }
                X64Inst::Call { lpad: Some(lp), .. } => {
                    *lp = remap[*lp as usize];
                }
                _ => {}
            }
        }
        for s in &mut blk.succs {
            *s = remap[*s as usize];
        }
        new_blocks.push(blk);
    }
    mf.blocks = new_blocks;
}

/// Exact physical XMM register bitmask read by `inst` (including spill stores and `Ret.ret_xmm_mask`).
#[inline]
fn x64_xmm_use_mask(inst: &X64Inst) -> u16 {
    let (r, _) = super::check::reads_writes(inst);
    let mut m = (r >> 16) as u16;
    match *inst {
        X64Inst::Store { src, size, mem: X64Mem::Spill { .. } }
            if size.class() == X64RegClass::Xmm && src.is_phys() && src.phys_num() < 16 =>
        {
            m |= 1u16 << src.phys_num();
        }
        X64Inst::Ret { ret_xmm_mask, .. } => {
            m |= ret_xmm_mask;
        }
        _ => {}
    }
    m
}

/// Exact physical XMM register bitmask defined or clobbered by `inst`.
#[inline]
fn x64_xmm_def_mask(inst: &X64Inst) -> u16 {
    let (_, w) = super::check::reads_writes(inst);
    let c = super::check::clobbers(inst);
    ((w | c) >> 16) as u16
}

/// Exact cross-block backward XMM liveness over `mf` via 1-pass precomputed `(gen_m, kill_m, edges)` bitmask summary
/// reusing `PEEP_SCRATCH` (zero per-block `Vec` allocations, 1-block fast exit!).
fn compute_live_in_xmm_x64(mf: &X64Func) -> Vec<u16> {
    let nb = mf.blocks.len();
    let mut live_in = vec![0u16; nb];
    if nb == 0 {
        return live_in;
    }
    PEEP_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        s.blk_gen.clear();
        s.blk_gen.resize(nb, 0);
        s.edge_ranges.clear();
        s.edge_ranges.resize(nb, (0, 0));
        s.live_edges.clear();

        for bi in 0..nb {
            let blk = &mf.blocks[bi];
            let edge_lo = s.live_edges.len() as u32;
            let mut gen_m = 0u16;
            let mut kill = 0u16;
            let mut falls = true;
            for inst in &blk.insts {
                if matches!(inst, X64Inst::Nop) {
                    continue;
                }
                gen_m |= x64_xmm_use_mask(inst) & !kill;
                kill |= x64_xmm_def_mask(inst);
                match inst {
                    X64Inst::Jmp(t) => {
                        if (*t as usize) < nb && !kill != 0 {
                            s.live_edges.push((*t, !kill));
                        }
                        falls = false;
                    }
                    X64Inst::Jcc { target: t, .. } | X64Inst::JmpFcc { target: t, .. } => {
                        if (*t as usize) < nb && !kill != 0 {
                            s.live_edges.push((*t, !kill));
                        }
                    }
                    X64Inst::JmpTable { targets, .. } => {
                        if !kill != 0 {
                            for &t in targets {
                                if (t as usize) < nb {
                                    s.live_edges.push((t, !kill));
                                }
                            }
                        }
                        falls = false;
                    }
                    X64Inst::Call { lpad: Some(lp), .. } => {
                        if (*lp as usize) < nb && !kill != 0 {
                            s.live_edges.push((*lp, !kill));
                        }
                    }
                    X64Inst::Ret { .. } | X64Inst::TailCall { .. } | X64Inst::Trap => {
                        falls = false;
                    }
                    _ => {}
                }
            }
            if falls && bi + 1 < nb && !kill != 0 {
                s.live_edges.push(((bi + 1) as u32, !kill));
            }
            s.blk_gen[bi] = gen_m;
            live_in[bi] = gen_m;
            s.edge_ranges[bi] = (edge_lo, s.live_edges.len() as u32);
        }

        if s.live_edges.is_empty() {
            return;
        }
        let mut changed = true;
        while changed {
            changed = false;
            for bi in (0..nb).rev() {
                let mut m = s.blk_gen[bi];
                let (lo, hi) = s.edge_ranges[bi];
                for &(tgt, mask) in &s.live_edges[lo as usize..hi as usize] {
                    m |= live_in[tgt as usize] & mask;
                }
                if m != live_in[bi] {
                    live_in[bi] = m;
                    changed = true;
                }
            }
        }
        if s.live_edges.capacity() > 16_384 {
            s.live_edges = Vec::new();
            s.blk_gen = Vec::new();
            s.edge_ranges = Vec::new();
        }
    });
    live_in
}

/// Post-RA XMM redundant-move elimination:
/// 1. Backward cross-block dead XMM `Mov` deletion + untied XMM producer retargeting (`Load`/`VecConst`/
///    `VecSplat`/`MulWide`/`FltUn(FSqrt)`/`FpCvt`/`IntToFlt`/`MovGprXmm(to_xmm)` -> `Mov d, s` when `s` dead)
///    + adjacent dead-XMM `Load(F32|F64)` -> `FltBinMem`/`FltMinMaxMem`/`UComiMem` folding
/// Returns `Some(&mut X64Mem)` if `inst`'s ONLY interaction with physical GPR `p` is reading it as the `base` of
/// `X64Mem::BaseDisp { base: p, .. }` (never reading/writing/clobbering `p` as a value operand or implicit reg).
fn mem_mut_if_only_base_disp_x64(inst: &mut X64Inst, p: X64Reg) -> Option<&mut X64Mem> {
    let pr = p.phys_num();
    if (inst.clobber_gpr_mask() & (1u16 << pr)) != 0 || (pr == SCRATCH_GPR && inst.scratch_use().0) {
        return None;
    }
    let mem = match inst {
        X64Inst::Load { dst, size, mem } if size.class() != X64RegClass::Gpr || *dst != p => mem,
        X64Inst::Store { src, size, mem } if size.class() != X64RegClass::Gpr || *src != p => mem,
        X64Inst::Lea { dst, mem } if *dst != p => mem,
        X64Inst::AluMem { dst, lhs, mem, .. } | X64Inst::ImulMem { dst, lhs, mem, .. }
            if *dst != p && *lhs != p =>
        {
            mem
        }
        X64Inst::AluToMem { src, mem, .. } if *src != p => mem,
        X64Inst::CmpMem { lhs, mem, .. } if *lhs != p => mem,
        X64Inst::ImulMemImm { dst, mem, .. } | X64Inst::CMovMem { dst, mem, .. } if *dst != p => mem,
        X64Inst::StoreImm { mem, .. }
        | X64Inst::AluToMemImm { mem, .. }
        | X64Inst::CmpMemImm { mem, .. }
        | X64Inst::TestMemImm { mem, .. }
        | X64Inst::FltBinMem { mem, .. }
        | X64Inst::FltMinMaxMem { mem, .. }
        | X64Inst::UComiMem { mem, .. }
        | X64Inst::VecBinMem { mem, .. }
        | X64Inst::Prefetch { mem, .. } => mem,
        _ => return None,
    };
    matches!(*mem, X64Mem::BaseDisp { base, .. } if base == p).then_some(mem)
}

/// Coalesces stride-bumped base pointers in single-block counted loops (`lea p_k, [p_k + S*scale]; sub cnt, S; jne`)
/// into negative-index SIB addressing (`[p_k + cnt*scale + disp]` + `add cnt, S; jne`), hoisted into the unique
/// preheader (`lea p_k, [p_k + cnt*scale]; neg cnt`). Exact in `Z / 2^64 Z`, preserving exit values (`cnt == 0`,
/// `p_k == p_k0 + cnt_0 * scale`) for post-loop tails while eliminating 1–3 `leaq` instructions per iteration!
fn coalesce_counted_loop_ptr_bumps_x64(mf: &mut X64Func) {
    let nb = mf.blocks.len();
    if nb < 2 {
        return;
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (bi, blk) in mf.blocks.iter().enumerate() {
        for inst in &blk.insts {
            match inst {
                X64Inst::Jmp(t) | X64Inst::Jcc { target: t, .. } | X64Inst::JmpFcc { target: t, .. } => {
                    if (*t as usize) < nb {
                        preds[*t as usize].push(bi);
                    }
                }
                X64Inst::JmpTable { targets, .. } => {
                    for &t in targets {
                        if (t as usize) < nb {
                            preds[t as usize].push(bi);
                        }
                    }
                }
                X64Inst::Call { lpad: Some(t), .. } => {
                    if (*t as usize) < nb {
                        preds[*t as usize].push(bi);
                    }
                }
                _ => {}
            }
        }
        let falls = !matches!(
            blk.insts.last(),
            Some(
                X64Inst::Jmp(_)
                    | X64Inst::JmpTable { .. }
                    | X64Inst::Ret { .. }
                    | X64Inst::TailCall { .. }
                    | X64Inst::Trap
            )
        );
        if falls && bi + 1 < nb {
            preds[bi + 1].push(bi);
        }
    }

    for loop_bi in 1..nb {
        if preds[loop_bi].len() != 2 {
            continue;
        }
        let (p0, p1) = (preds[loop_bi][0], preds[loop_bi][1]);
        let pre_bi = if p0 == loop_bi && p1 != loop_bi {
            p1
        } else if p1 == loop_bi && p0 != loop_bi {
            p0
        } else {
            continue;
        };

        let pre_ok = {
            let pb = &mf.blocks[pre_bi];
            let body_end = if matches!(pb.insts.last(), Some(X64Inst::Jmp(t)) if *t as usize == loop_bi) {
                pb.insts.len() - 1
            } else if pre_bi + 1 == loop_bi && !pb.insts.last().is_some_and(X64Inst::is_terminator) {
                pb.insts.len()
            } else {
                usize::MAX
            };
            body_end != usize::MAX
                && pb.insts[..body_end]
                    .iter()
                    .all(|inst| !inst.is_terminator() && !matches!(inst, X64Inst::Call { .. } | X64Inst::ParCopy(_)))
        };
        if !pre_ok {
            continue;
        }

        let (cnt, stride, sub_idx, cands) = {
            let insts = &mf.blocks[loop_bi].insts;
            let len = insts.len();
            let jcc_idx = if len >= 3
                && matches!(insts[len - 1], X64Inst::Jcc { cc: X64Cc::Ne, target } if target as usize == loop_bi)
            {
                len - 1
            } else if len >= 4
                && matches!(insts[len - 1], X64Inst::Jmp(t) if t as usize != loop_bi)
                && matches!(insts[len - 2], X64Inst::Jcc { cc: X64Cc::Ne, target } if target as usize == loop_bi)
            {
                len - 2
            } else {
                continue;
            };
            let sub_idx = jcc_idx - 1;
            let X64Inst::AluImm { dst: cnt, is64: true, op: X64AluOp::Sub, lhs: cnt2, imm: stride } = insts[sub_idx]
            else {
                continue;
            };
            if cnt != cnt2
                || !cnt.is_phys()
                || cnt.phys_num() >= 16
                || matches!(cnt.phys_num(), RSP | RBP | SCRATCH_GPR)
                || stride <= 0
            {
                continue;
            }
            let cnt_r = cnt.phys_num();
            let mut body_ok = true;
            for inst in &insts[..sub_idx] {
                if inst.is_terminator()
                    || matches!(
                        inst,
                        X64Inst::Call { .. }
                            | X64Inst::ParCopy(_)
                            | X64Inst::MemCpy { .. }
                            | X64Inst::SlotCopy { .. }
                            | X64Inst::AtomicLoad { .. }
                            | X64Inst::AtomicStore { .. }
                            | X64Inst::AtomicRmw { .. }
                            | X64Inst::AtomicCas { .. }
                            | X64Inst::Fence { .. }
                    )
                    || inst_touches_gpr(inst, cnt_r)
                {
                    body_ok = false;
                    break;
                }
            }
            if !body_ok {
                continue;
            }

            let mut bump_of: [Option<(usize, u8)>; 16] = [None; 16];
            let mut multi_bump = 0u16;
            for (k, inst) in insts[..sub_idx].iter().enumerate() {
                let bump = match *inst {
                    X64Inst::Lea { dst, mem: X64Mem::BaseDisp { base, disp } } if dst == base => Some((dst, disp)),
                    X64Inst::AluImm { dst, is64: true, op: X64AluOp::Add, lhs, imm }
                        if dst == lhs && !flags_read(&insts[k + 1..]) =>
                    {
                        Some((dst, imm))
                    }
                    _ => None,
                };
                if let Some((p, d)) = bump
                    && p.is_phys()
                    && p.phys_num() < 16
                    && p != cnt
                    && !matches!(p.phys_num(), RSP | RBP | SCRATCH_GPR)
                    && d > 0
                    && d % stride == 0
                    && matches!(d / stride, 1 | 2 | 4 | 8)
                {
                    let pr = p.phys_num() as usize;
                    if bump_of[pr].is_some() {
                        multi_bump |= 1u16 << pr;
                    } else {
                        bump_of[pr] = Some((k, (d / stride) as u8));
                    }
                }
            }

            let mut cands: Vec<(X64Reg, usize, u8)> = Vec::new();
            for pr in 0..16u8 {
                if (multi_bump & (1u16 << pr)) != 0 {
                    continue;
                }
                let Some((bump_idx, scale)) = bump_of[pr as usize] else {
                    continue;
                };
                let p = X64Reg::phys(pr);
                let mut valid = true;
                let mut mem_uses = 0usize;
                for (k, inst) in insts[..sub_idx].iter().enumerate() {
                    if k == bump_idx || !inst_touches_gpr(inst, pr) {
                        continue;
                    }
                    if k > bump_idx {
                        valid = false;
                        break;
                    }
                    let mut tmp = inst.clone();
                    if mem_mut_if_only_base_disp_x64(&mut tmp, p).is_some() {
                        mem_uses += 1;
                    } else {
                        valid = false;
                        break;
                    }
                }
                if valid && mem_uses > 0 {
                    cands.push((p, bump_idx, scale));
                }
            }
            if cands.is_empty() {
                continue;
            }
            (cnt, stride, sub_idx, cands)
        };

        {
            let insts = &mut mf.blocks[loop_bi].insts;
            for &(p, bump_idx, scale) in &cands {
                for inst in &mut insts[..bump_idx] {
                    if let Some(mem) = mem_mut_if_only_base_disp_x64(inst, p)
                        && let X64Mem::BaseDisp { base, disp } = *mem
                    {
                        *mem = X64Mem::Sib { base, idx: cnt, scale, disp };
                    }
                }
                insts[bump_idx] = X64Inst::Nop;
            }
            insts[sub_idx] = X64Inst::AluImm {
                dst: cnt,
                is64: true,
                op: X64AluOp::Add,
                lhs: cnt,
                imm: stride,
            };
            insts.retain(|i| !matches!(i, X64Inst::Nop));
        }

        {
            let pre_insts = &mut mf.blocks[pre_bi].insts;
            let trailing_jmp = if matches!(pre_insts.last(), Some(X64Inst::Jmp(t)) if *t as usize == loop_bi) {
                pre_insts.pop()
            } else {
                None
            };
            for &(p, _, scale) in &cands {
                pre_insts.push(X64Inst::Lea {
                    dst: p,
                    mem: X64Mem::Sib { base: p, idx: cnt, scale, disp: 0 },
                });
            }
            pre_insts.push(X64Inst::Unary { dst: cnt, is64: true, op: X64UnaryOp::Neg, src: cnt });
            if let Some(jmp) = trailing_jmp {
                pre_insts.push(jmp);
            }
        }
    }
}

///    + adjacent dead-XMM 16B-aligned `Load(V128)` -> `VecBinMem` folding!
/// 2. Forward intra-block XMM copy propagation (`movaps xD, xS` -> rewrite safe untied XMM uses).
/// 3. Second backward sweep to prune any `Mov { class: Xmm }` made dead by forward copy propagation.
fn eliminate_redundant_xmm_moves_x64(mf: &mut X64Func) {
    let nb = mf.blocks.len();
    if nb == 0 {
        return;
    }
    // Quick bailout for integer-only functions (0 XMM moves / loads to fold).
    let has_xmm_work = mf.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            matches!(
                i,
                X64Inst::Mov { class: X64RegClass::Xmm, .. }
                    | X64Inst::Load { size: X64MemSize::F32 | X64MemSize::F64 | X64MemSize::V128, .. }
                    | X64Inst::MovGprXmm { to_xmm: true, .. }
            )
        })
    });
    if !has_xmm_work {
        return;
    }

    let live_in = compute_live_in_xmm_x64(mf);
    let features = mf.features;
    let rsp_aligned16 = !mf.frameless || mf.frame_bytes > 0;
    let slots = mf.slots.clone();
    let slot_offs = mf.slot_offs.clone();
    let aligned16 = |mem: X64Mem| -> bool {
        if !rsp_aligned16 {
            return false;
        }
        match mem {
            X64Mem::Spill { off } => (off & 15) == 0,
            X64Mem::Slot { slot, disp } => {
                slots.get(slot.index()).is_some_and(|&(_, align, dead)| !dead && align >= 16)
                    && slot_offs.get(slot.index()).is_some_and(|&so| ((so as i32).wrapping_add(disp) & 15) == 0)
            }
            X64Mem::BaseDisp { base, disp } => base == X64Reg::phys(RSP) && (disp & 15) == 0,
            _ => false,
        }
    };

    let run_backward = |insts: &mut [X64Inst], bi: usize, any_nop: &mut bool| {
        let mut live = 0u16;
        let mut falls = true;
        for inst in insts.iter() {
            match inst {
                X64Inst::Jmp(t) => {
                    if (*t as usize) < nb {
                        live |= live_in[*t as usize];
                    }
                    falls = false;
                }
                X64Inst::Jcc { target: t, .. } | X64Inst::JmpFcc { target: t, .. } => {
                    if (*t as usize) < nb {
                        live |= live_in[*t as usize];
                    }
                }
                X64Inst::JmpTable { targets, .. } => {
                    for &t in targets {
                        if (t as usize) < nb {
                            live |= live_in[t as usize];
                        }
                    }
                    falls = false;
                }
                X64Inst::Call { lpad: Some(lp), .. } => {
                    if (*lp as usize) < nb {
                        live |= live_in[*lp as usize];
                    }
                }
                X64Inst::Ret { .. } | X64Inst::TailCall { .. } | X64Inst::Trap => {
                    falls = false;
                }
                _ => {}
            }
        }
        if falls && bi + 1 < nb {
            live |= live_in[bi + 1];
        }

        let mut i = insts.len();
        while i > 0 {
            i -= 1;
            if matches!(insts[i], X64Inst::Nop) {
                continue;
            }
            // (0) Delete pure side-effect-free XMM definitions whose destination register is dead!
            if let X64Inst::VecConst { dst, .. }
            | X64Inst::VecConst128 { dst, .. }
            | X64Inst::VecSplat { dst, .. }
            | X64Inst::VecBin { dst, .. }
            | X64Inst::VecUn { dst, .. }
            | X64Inst::VecInsert { dst, .. }
            | X64Inst::VecUnpackLo64 { dst, .. }
            | X64Inst::VecAndNot { dst, .. }
            | X64Inst::VecRot32Imm { dst, .. }
            | X64Inst::MovGprXmm { dst, to_xmm: true, .. } = insts[i]
                && dst.is_phys()
                && dst.phys_num() < 16
                && (live & (1u16 << dst.phys_num())) == 0
            {
                insts[i] = X64Inst::Nop;
                *any_nop = true;
                continue;
            }
            // (a) Delete dead `Mov { class: Xmm }` or retarget adjacent untied XMM producer!
            if let X64Inst::Mov { dst, src, class: X64RegClass::Xmm } = insts[i]
                && dst.is_phys()
                && src.is_phys()
            {
                let d = dst.phys_num();
                let s = src.phys_num();
                if d == s || (d < 16 && (live & (1u16 << d)) == 0) {
                    insts[i] = X64Inst::Nop;
                    *any_nop = true;
                    continue;
                }
                if i > 0
                    && d < 16
                    && s < 16
                    && d != super::mir::SCRATCH_XMM
                    && s != super::mir::SCRATCH_XMM
                    && (live & (1u16 << s)) == 0
                {
                    let retargeted = match &mut insts[i - 1] {
                        X64Inst::Load { dst: pd, size: X64MemSize::F32 | X64MemSize::F64 | X64MemSize::V128, .. }
                        | X64Inst::VecConst { dst: pd, .. }
                        | X64Inst::VecConst128 { dst: pd, .. }
                        | X64Inst::VecSplat { dst: pd, .. }
                        | X64Inst::FltUn { dst: pd, .. }
                        | X64Inst::FpCvt { dst: pd, .. }
                        | X64Inst::IntToFlt { dst: pd, .. }
                        | X64Inst::MovGprXmm { dst: pd, to_xmm: true, .. }
                        | X64Inst::VecBin {
                            dst: pd,
                            op: crate::ir::VecBinOp::MulWideLoU
                                | crate::ir::VecBinOp::MulWideHiU
                                | crate::ir::VecBinOp::MulWideLoS
                                | crate::ir::VecBinOp::MulWideHiS,
                            ..
                        } if *pd == src => {
                            *pd = dst;
                            true
                        }
                        X64Inst::VecRot32Imm { dst: pd, ror_amt, pshufb, .. }
                            if *pd == src
                                && (features.has(super::X64Features::AVX) || (!*pshufb && (*ror_amt & 31) == 16)) =>
                        {
                            *pd = dst;
                            true
                        }
                        _ => false,
                    };
                    if retargeted {
                        insts[i] = X64Inst::Nop;
                        *any_nop = true;
                        continue;
                    }
                }
                // (a2) 2-address XMM mini-chain coalescing:
                //      `Mov(s, a)/Load(s, mem); TiedOp(s, s, [rhs]); Mov(d, s)` -> `Mov(d, a)/Load(d, mem); TiedOp(d)`
                //      when `s` is dead after `i` and `TiedOp` does not read `d` (kills both `movaps` when `a == d`!).
                if i >= 2
                    && d < 16
                    && s < 16
                    && d != super::mir::SCRATCH_XMM
                    && (live & (1u16 << s)) == 0
                    && matches!(
                        insts[i - 2],
                        X64Inst::Mov { dst: p_d, class: X64RegClass::Xmm, .. }
                            | X64Inst::Load {
                                dst: p_d,
                                size: X64MemSize::F32 | X64MemSize::F64 | X64MemSize::V128,
                                ..
                            }
                            if p_d == src
                    )
                {
                    let can_retarget_op = match insts[i - 1] {
                        X64Inst::VecBin { dst: od, lhs, rhs, .. } => {
                            od == src
                                && lhs == src
                                && rhs != dst
                                && rhs != src
                                && insts[i - 1].tied_operand() == Some((od, lhs))
                        }
                        X64Inst::VecBinMem { dst: od, lhs, .. } => od == src && lhs == src,
                        X64Inst::VecUn { dst: od, src: os, .. }
                        | X64Inst::VecRot32Imm { dst: od, src: os, .. } => od == src && os == src,
                        X64Inst::FltBin { dst: od, lhs, rhs, .. } => {
                            od == src && lhs == src && rhs != dst && rhs != src
                        }
                        X64Inst::FltBinMem { dst: od, lhs, .. } => od == src && lhs == src,
                        _ => false,
                    };
                    if can_retarget_op {
                        match &mut insts[i - 2] {
                            X64Inst::Mov { dst: p_d, src: p_s, .. } => {
                                if *p_s == dst {
                                    insts[i - 2] = X64Inst::Nop;
                                } else {
                                    *p_d = dst;
                                }
                            }
                            X64Inst::Load { dst: p_d, .. } => *p_d = dst,
                            _ => unreachable!(),
                        }
                        match &mut insts[i - 1] {
                            X64Inst::VecBin { dst: od, lhs, .. }
                            | X64Inst::VecBinMem { dst: od, lhs, .. }
                            | X64Inst::FltBin { dst: od, lhs, .. }
                            | X64Inst::FltBinMem { dst: od, lhs, .. } => {
                                *od = dst;
                                *lhs = dst;
                            }
                            X64Inst::VecUn { dst: od, src: os, .. }
                            | X64Inst::VecRot32Imm { dst: od, src: os, .. } => {
                                *od = dst;
                                *os = dst;
                            }
                            _ => unreachable!(),
                        }
                        insts[i] = X64Inst::Nop;
                        *any_nop = true;
                        continue;
                    }
                }
            }
            // (b) Fold adjacent dead-XMM `Load(F32|F64, tmp, mem)` + `FltBin`/`FltMinMax`/`UComi` -> `*Mem`!
            if i > 0
                && let X64Inst::Load { dst: ldst, size, mem } = insts[i - 1]
                && matches!(size, X64MemSize::F32 | X64MemSize::F64)
                && ldst.is_phys()
                && ldst.phys_num() < 16
                && (live & (1u16 << ldst.phys_num())) == 0
            {
                let l64 = size == X64MemSize::F64;
                let folded = match insts[i] {
                    X64Inst::FltBin { dst, is64, op, lhs, rhs } if is64 == l64 && rhs == ldst && lhs != ldst => {
                        Some(X64Inst::FltBinMem { dst, is64, op, lhs, mem })
                    }
                    X64Inst::FltBin { dst, is64, op, lhs, rhs }
                        if is64 == l64
                            && matches!(op, crate::ir::FltBinOp::FAdd | crate::ir::FltBinOp::FMul)
                            && lhs == ldst
                            && rhs != ldst
                            && dst == rhs =>
                    {
                        Some(X64Inst::FltBinMem { dst, is64, op, lhs: rhs, mem })
                    }
                    X64Inst::FltMinMax { dst, is64, is_max, lhs, rhs }
                        if is64 == l64 && rhs == ldst && lhs != ldst =>
                    {
                        Some(X64Inst::FltMinMaxMem { dst, is64, is_max, lhs, mem })
                    }
                    X64Inst::UComi { is64, lhs, rhs } if is64 == l64 && rhs == ldst && lhs != ldst => {
                        Some(X64Inst::UComiMem { is64, lhs, mem })
                    }
                    _ => None,
                };
                if let Some(new_inst) = folded {
                    insts[i - 1] = X64Inst::Nop;
                    insts[i] = new_inst;
                    *any_nop = true;
                }
            }
            // (c) Fold dead-XMM 16B-aligned `Load(V128, tmp, mem)` + `VecBin` -> `VecBinMem` (up to 4-inst lookback
            //     so 4-way interleaved SIMD loads like `blake3`/`bstr`/`memchr` all fold cleanly!).
            if i > 0
                && let X64Inst::VecBin { dst, elem, op, lhs, rhs } = insts[i]
            {
                let comm = X64Inst::vec_bin_is_comm(op);
                let lo_k = i.saturating_sub(4);
                let mut betw_xmm_rw = 0u16;
                let mut betw_gpr_def = 0u16;
                let mut betw_heap_store = false;
                let mut betw_spill_writes: [(i32, i32); 4] = [(0, 0); 4];
                let mut n_spill_w = 0usize;
                for k in (lo_k..i).rev() {
                    if let X64Inst::Load { dst: ldst, size: X64MemSize::V128, mem } = insts[k]
                        && ldst.is_phys()
                        && ldst.phys_num() < 16
                        && ((live | betw_xmm_rw) & (1u16 << ldst.phys_num())) == 0
                        && aligned16(mem)
                    {
                        let mut addr_clob = false;
                        mem.for_each_use(|r| {
                            if !r.is_phys() || (betw_gpr_def & (1u16 << r.phys_num())) != 0 {
                                addr_clob = true;
                            }
                        });
                        let mem_clob = match mem {
                            X64Mem::Spill { off } => {
                                betw_spill_writes[..n_spill_w].iter().any(|&(o, e)| o < off + 16 && off < e)
                            }
                            _ => betw_heap_store,
                        };
                        if !addr_clob && !mem_clob {
                            let folded_vec = if super::regalloc::can_fold_vec_bin_mem(features, elem, op) {
                                if rhs == ldst && lhs != ldst {
                                    Some(X64Inst::VecBinMem { dst, elem, op, lhs, mem })
                                } else if comm && lhs == ldst && rhs != ldst && dst == rhs {
                                    Some(X64Inst::VecBinMem { dst, elem, op, lhs: rhs, mem })
                                } else {
                                    None
                                }
                            } else if op == crate::ir::VecBinOp::CmLtS
                                && lhs == ldst
                                && rhs != ldst
                                && dst == rhs
                                && super::regalloc::can_fold_vec_bin_mem(features, elem, crate::ir::VecBinOp::CmGtS)
                            {
                                Some(X64Inst::VecBinMem {
                                    dst,
                                    elem,
                                    op: crate::ir::VecBinOp::CmGtS,
                                    lhs: rhs,
                                    mem,
                                })
                            } else {
                                None
                            };
                            if let Some(new_inst) = folded_vec {
                                insts[k] = X64Inst::Nop;
                                insts[i] = new_inst;
                                *any_nop = true;
                                break;
                            }
                        }
                    }
                    let cur = &insts[k];
                    if matches!(cur, X64Inst::Nop) {
                        continue;
                    }
                    if cur.is_call_like()
                        || cur.is_terminator()
                        || matches!(
                            cur,
                            X64Inst::ParCopy(_)
                                | X64Inst::SlotCopy { .. }
                                | X64Inst::MemCpy { .. }
                                | X64Inst::AtomicLoad { .. }
                                | X64Inst::AtomicStore { .. }
                                | X64Inst::AtomicRmw { .. }
                                | X64Inst::AtomicCas { .. }
                                | X64Inst::Fence { .. }
                        )
                    {
                        break;
                    }
                    betw_xmm_rw |= x64_xmm_use_mask(cur) | x64_xmm_def_mask(cur);
                    betw_gpr_def |= x64_gpr_def_mask(cur)
                        | cur.clobber_gpr_mask()
                        | if cur.scratch_use().0 { 1u16 << SCRATCH_GPR } else { 0 };
                    match *cur {
                        X64Inst::Store { size, mem: X64Mem::Spill { off }, .. }
                        | X64Inst::StoreImm { size, mem: X64Mem::Spill { off }, .. }
                        | X64Inst::AluToMem { size, mem: X64Mem::Spill { off }, .. }
                        | X64Inst::AluToMemImm { size, mem: X64Mem::Spill { off }, .. } => {
                            if n_spill_w < 4 {
                                betw_spill_writes[n_spill_w] = (off, off + size.bytes() as i32);
                                n_spill_w += 1;
                            } else {
                                break;
                            }
                        }
                        X64Inst::Store { .. }
                        | X64Inst::StoreImm { .. }
                        | X64Inst::AluToMem { .. }
                        | X64Inst::AluToMemImm { .. } => {
                            betw_heap_store = true;
                        }
                        _ => {}
                    }
                }
            }
            let def_m = x64_xmm_def_mask(&insts[i]);
            let use_m = x64_xmm_use_mask(&insts[i]);
            live = (live & !def_m) | use_m;
        }
    };

    for bi in 0..nb {
        let insts = &mut mf.blocks[bi].insts;
        if insts.len() < 2 {
            continue;
        }
        let mut any_nop = false;
        run_backward(insts, bi, &mut any_nop);

        // Forward intra-block XMM copy propagation (`xmm_copy[d] = s` means `xmm[d] == xmm[s]`),
        // duplicate `MovGprXmm(to_xmm)` CSE, and duplicate `Load(F32|F64|V128)` -> `Mov(Xmm)` CSE!
        let mut copy_src = [u8::MAX; 16];
        let mut gpr_to_xmm = [(u8::MAX, false); 16];
        let mut xmm_load: [Option<(X64MemSize, X64Mem)>; 16] = [None; 16];
        let kill_xmm = |copy_src: &mut [u8; 16],
                        gpr_to_xmm: &mut [(u8, bool); 16],
                        xmm_load: &mut [Option<(X64MemSize, X64Mem)>; 16],
                        mask: u16| {
            for r in 0..16u8 {
                if (mask & (1u16 << r)) != 0 {
                    copy_src[r as usize] = u8::MAX;
                    xmm_load[r as usize] = None;
                }
            }
            for v in copy_src.iter_mut() {
                if *v < 16 && (mask & (1u16 << *v)) != 0 {
                    *v = u8::MAX;
                }
            }
            for e in gpr_to_xmm.iter_mut() {
                if e.0 < 16 && (mask & (1u16 << e.0)) != 0 {
                    e.0 = u8::MAX;
                }
            }
        };
        let mem_uses_gpr_mask = |mem: X64Mem, gpr_kill: u16| -> bool {
            let mut hit = false;
            match mem {
                X64Mem::BaseDisp { base, .. } => {
                    if !base.is_phys() || (gpr_kill & (1u16 << base.phys_num())) != 0 {
                        hit = true;
                    }
                }
                X64Mem::Sib { base, idx, .. } => {
                    if !base.is_phys()
                        || !idx.is_phys()
                        || (gpr_kill & ((1u16 << base.phys_num()) | (1u16 << idx.phys_num()))) != 0
                    {
                        hit = true;
                    }
                }
                X64Mem::Slot { .. }
                | X64Mem::Spill { .. }
                | X64Mem::StackParam { .. }
                | X64Mem::StackArg { .. } => {
                    if (gpr_kill & ((1u16 << super::mir::RSP) | (1u16 << super::mir::RBP))) != 0 {
                        hit = true;
                    }
                }
                X64Mem::TlsLocalExec { .. } => hit = true,
            }
            hit
        };
        let sub_xmm = |r: &mut X64Reg, copy_src: &[u8; 16]| {
            if r.is_phys() {
                let p = r.phys_num() as usize;
                if p < 16 && copy_src[p] < 16 {
                    *r = X64Reg::phys(copy_src[p]);
                }
            }
        };
        let sub_xmm_not = |r: &mut X64Reg, copy_src: &[u8; 16], forbid: X64Reg| {
            if r.is_phys() {
                let p = r.phys_num() as usize;
                if p < 16 && copy_src[p] < 16 && (!forbid.is_phys() || copy_src[p] != forbid.phys_num()) {
                    *r = X64Reg::phys(copy_src[p]);
                }
            }
        };

        for inst in insts.iter_mut() {
            if matches!(inst, X64Inst::Nop) {
                continue;
            }
            if let X64Inst::Mov { dst, src, class: X64RegClass::Xmm } = *inst
                && dst.is_phys()
                && src.is_phys()
            {
                let d = dst.phys_num();
                let mut s = src.phys_num();
                if (s as usize) < 16 && copy_src[s as usize] < 16 {
                    s = copy_src[s as usize];
                    *inst = X64Inst::Mov { dst, src: X64Reg::phys(s), class: X64RegClass::Xmm };
                }
                if d == s {
                    *inst = X64Inst::Nop;
                    any_nop = true;
                    continue;
                }
                let src_load = if (s as usize) < 16 { xmm_load[s as usize] } else { None };
                kill_xmm(&mut copy_src, &mut gpr_to_xmm, &mut xmm_load, 1u16 << d);
                if d < 16 && s < 16 && d != super::mir::SCRATCH_XMM && s != super::mir::SCRATCH_XMM {
                    copy_src[d as usize] = s;
                    xmm_load[d as usize] = src_load;
                }
                continue;
            }
            if let X64Inst::Load { dst, size, mem } = *inst
                && matches!(size, X64MemSize::F32 | X64MemSize::F64 | X64MemSize::V128)
                && dst.is_phys()
                && dst.phys_num() < 16
                && !matches!(mem, X64Mem::TlsLocalExec { .. })
            {
                let d = dst.phys_num();
                let mut phys_ok = true;
                mem.for_each_use(|r| {
                    if !r.is_phys() || r.phys_num() >= 16 {
                        phys_ok = false;
                    }
                });
                if phys_ok {
                    if let Some(r) = xmm_load.iter().position(|e| *e == Some((size, mem))) {
                        let r = r as u8;
                        if r == d {
                            *inst = X64Inst::Nop;
                            any_nop = true;
                        } else {
                            *inst = X64Inst::Mov { dst, src: X64Reg::phys(r), class: X64RegClass::Xmm };
                            kill_xmm(&mut copy_src, &mut gpr_to_xmm, &mut xmm_load, 1u16 << d);
                            if d != super::mir::SCRATCH_XMM && r != super::mir::SCRATCH_XMM {
                                copy_src[d as usize] = r;
                                xmm_load[d as usize] = Some((size, mem));
                            }
                        }
                        continue;
                    }
                    kill_xmm(&mut copy_src, &mut gpr_to_xmm, &mut xmm_load, 1u16 << d);
                    if d != super::mir::SCRATCH_XMM {
                        xmm_load[d as usize] = Some((size, mem));
                    }
                    continue;
                }
            }
            if let X64Inst::MovGprXmm { dst, src, is64, to_xmm: true } = *inst
                && dst.is_phys()
                && src.is_phys()
                && dst.phys_num() < 16
                && src.phys_num() < 16
            {
                let (d, g) = (dst.phys_num(), src.phys_num());
                let (prev_x, prev_64) = gpr_to_xmm[g as usize];
                if prev_x < 16 && prev_64 == is64 {
                    if prev_x == d {
                        *inst = X64Inst::Nop;
                        any_nop = true;
                    } else {
                        *inst = X64Inst::Mov { dst, src: X64Reg::phys(prev_x), class: X64RegClass::Xmm };
                        kill_xmm(&mut copy_src, &mut gpr_to_xmm, &mut xmm_load, 1u16 << d);
                        if d != super::mir::SCRATCH_XMM && prev_x != super::mir::SCRATCH_XMM {
                            copy_src[d as usize] = prev_x;
                        }
                    }
                    continue;
                }
                kill_xmm(&mut copy_src, &mut gpr_to_xmm, &mut xmm_load, 1u16 << d);
                if d != super::mir::SCRATCH_XMM {
                    gpr_to_xmm[g as usize] = (d, is64);
                }
                continue;
            }

            // Rewrite safe untied XMM uses (never touch tied `dst == lhs` operands or create `dst == rhs` hazards!).
            match inst {
                X64Inst::Store { src, size, .. } if size.class() == X64RegClass::Xmm => {
                    sub_xmm(src, &copy_src);
                }
                X64Inst::UComi { lhs, rhs, .. } => {
                    sub_xmm(lhs, &copy_src);
                    sub_xmm(rhs, &copy_src);
                }
                X64Inst::UComiMem { lhs, .. } => sub_xmm(lhs, &copy_src),
                X64Inst::FltBin { dst, rhs, .. } | X64Inst::FltMinMax { dst, rhs, .. } if *dst != *rhs => {
                    sub_xmm_not(rhs, &copy_src, *dst);
                }
                X64Inst::Fma { dst, a, b, .. } => {
                    if *dst != *a {
                        sub_xmm_not(a, &copy_src, *dst);
                    }
                    if *dst != *b {
                        sub_xmm_not(b, &copy_src, *dst);
                    }
                }
                X64Inst::FltUn { src, .. }
                | X64Inst::FpCvt { src, .. }
                | X64Inst::FltToInt { src, .. }
                | X64Inst::MovGprXmm { src, to_xmm: false, .. }
                | X64Inst::VecSplat { elem: crate::ir::VecElem::F32 | crate::ir::VecElem::F64, src, .. } => {
                    sub_xmm(src, &copy_src);
                }
                X64Inst::VecRot32Imm { dst, src, ror_amt, pshufb }
                    if *dst != *src
                        && (features.has(super::X64Features::AVX) || (!*pshufb && (*ror_amt & 31) == 16)) =>
                {
                    sub_xmm(src, &copy_src);
                }
                X64Inst::VecInsert { dst, elem: crate::ir::VecElem::F32 | crate::ir::VecElem::F64, val, .. }
                    if *dst != *val =>
                {
                    sub_xmm_not(val, &copy_src, *dst);
                }
                X64Inst::VecBlendv { dst, tval, .. } if *dst != *tval => {
                    sub_xmm_not(tval, &copy_src, *dst);
                }
                X64Inst::VecTbl { dst, idx, .. } if *dst != *idx => {
                    sub_xmm_not(idx, &copy_src, *dst);
                }
                X64Inst::VecUnpackLo64 { dst, hi, .. } if *dst != *hi => {
                    sub_xmm_not(hi, &copy_src, *dst);
                }
                X64Inst::VecAndNot { dst, rhs, .. } if *dst != *rhs => {
                    sub_xmm_not(rhs, &copy_src, *dst);
                }
                X64Inst::VecBsl { dst, mask, tval, .. } => {
                    if *dst != *mask {
                        sub_xmm_not(mask, &copy_src, *dst);
                    }
                    if *dst != *tval {
                        sub_xmm_not(tval, &copy_src, *dst);
                    }
                }
                X64Inst::PTest { vec }
                | X64Inst::VecExtract { vec, .. }
                | X64Inst::VecReduceAdd { vec, .. }
                | X64Inst::VecAnyTrue { vec, .. }
                | X64Inst::VecFirstTrue { mask: vec, .. } => sub_xmm(vec, &copy_src),
                X64Inst::VecBin { dst, elem, op, lhs, rhs } => {
                    if matches!(
                        op,
                        crate::ir::VecBinOp::MulWideLoU
                            | crate::ir::VecBinOp::MulWideHiU
                            | crate::ir::VecBinOp::MulWideLoS
                            | crate::ir::VecBinOp::MulWideHiS
                    ) {
                        sub_xmm(lhs, &copy_src);
                        sub_xmm(rhs, &copy_src);
                    } else {
                        let rhs_tied = (*op == crate::ir::VecBinOp::CmLtS
                            && matches!(
                                elem,
                                crate::ir::VecElem::I8
                                    | crate::ir::VecElem::I16
                                    | crate::ir::VecElem::I32
                                    | crate::ir::VecElem::I64
                            ))
                            || (*op == crate::ir::VecBinOp::CmGtS
                                && matches!(elem, crate::ir::VecElem::F32 | crate::ir::VecElem::F64));
                        if !rhs_tied && *dst != *rhs {
                            sub_xmm_not(rhs, &copy_src, *dst);
                        } else if rhs_tied && *dst != *lhs {
                            sub_xmm_not(lhs, &copy_src, *dst);
                        }
                    }
                }
                _ => {}
            }

            if matches!(inst, X64Inst::ParCopy(_)) || inst.is_call_like() {
                copy_src.fill(u8::MAX);
                gpr_to_xmm.fill((u8::MAX, false));
                xmm_load.fill(None);
            } else {
                let def_m = x64_xmm_def_mask(inst);
                if def_m != 0 {
                    kill_xmm(&mut copy_src, &mut gpr_to_xmm, &mut xmm_load, def_m);
                }
                let gpr_kill = x64_gpr_def_mask(inst)
                    | inst.clobber_gpr_mask()
                    | if inst.scratch_use().0 { 1u16 << SCRATCH_GPR } else { 0 };
                if gpr_kill != 0 {
                    for (g, e) in gpr_to_xmm.iter_mut().enumerate() {
                        if (gpr_kill & (1u16 << g)) != 0 {
                            e.0 = u8::MAX;
                        }
                    }
                    for slot in xmm_load.iter_mut() {
                        if let Some((_, mem)) = *slot
                            && mem_uses_gpr_mask(mem, gpr_kill)
                        {
                            *slot = None;
                        }
                    }
                }
                match *inst {
                    // Private `[rsp]` spill writes only invalidate overlapping `Spill` entries (never heap loads!).
                    X64Inst::Store { size, mem: X64Mem::Spill { off }, .. }
                    | X64Inst::StoreImm { size, mem: X64Mem::Spill { off }, .. }
                    | X64Inst::AluToMem { size, mem: X64Mem::Spill { off }, .. }
                    | X64Inst::AluToMemImm { size, mem: X64Mem::Spill { off }, .. } => {
                        let hi = off + size.bytes() as i32;
                        for slot in xmm_load.iter_mut() {
                            if let Some((lsz, X64Mem::Spill { off: lo })) = *slot
                                && lo < hi
                                && off < lo + lsz.bytes() as i32
                            {
                                *slot = None;
                            }
                        }
                    }
                    // Non-spill writes invalidate non-spill entries (private `Spill` slots are non-aliasing!).
                    X64Inst::Store { .. }
                    | X64Inst::StoreImm { .. }
                    | X64Inst::AluToMem { .. }
                    | X64Inst::AluToMemImm { .. } => {
                        for slot in xmm_load.iter_mut() {
                            if let Some((_, mem)) = *slot
                                && !matches!(mem, X64Mem::Spill { .. })
                            {
                                *slot = None;
                            }
                        }
                    }
                    X64Inst::SlotCopy { .. }
                    | X64Inst::MemCpy { .. }
                    | X64Inst::AtomicLoad { .. }
                    | X64Inst::AtomicStore { .. }
                    | X64Inst::AtomicRmw { .. }
                    | X64Inst::AtomicCas { .. }
                    | X64Inst::Fence { .. } => {
                        xmm_load.fill(None);
                    }
                    _ => {}
                }
            }
        }

        run_backward(insts, bi, &mut any_nop);
        if any_nop {
            insts.retain(|i| !matches!(i, X64Inst::Nop));
        }
    }
}

/// Eliminates dead `[rsp + off]` spill stores (intra-block overwritten stores AND whole-function unread spill
/// stores exposed by store-to-load forwarding), reclaiming `frame_bytes = 0` on frameless leaves when no spills
/// or local slots remain!
fn eliminate_dead_spill_stores_x64(mf: &mut X64Func) {
    // 0. Post-copy-prop/retarget redundant spill-reload elimination: if a spilled emergency save
    //    `Store(R, Spill(off))` is followed by `Load(R, Spill(off))` with no intervening write to `R`
    //    or `Spill(off)`, turn the `Load` into `Nop` so steps 1 & 2 delete the dead `Store` too!
    for blk in &mut mf.blocks {
        let mut live_spill: Vec<(i32, X64Reg, X64MemSize)> = Vec::new();
        let mut any_nop = false;
        for inst in &mut blk.insts {
            if let X64Inst::Load { dst, size, mem: X64Mem::Spill { off } } = *inst
                && dst.is_phys()
                && live_spill.iter().any(|&(o, r, s)| o == off && r == dst && s == size)
            {
                *inst = X64Inst::Nop;
                any_nop = true;
                continue;
            }
            match *inst {
                X64Inst::Store { src, size, mem: X64Mem::Spill { off } } if src.is_phys() => {
                    let hi = off + size.bytes() as i32;
                    live_spill.retain(|&(o, _, s)| o + s.bytes() as i32 <= off || hi <= o);
                    live_spill.push((off, src, size));
                }
                X64Inst::Load { dst, size, mem: X64Mem::Spill { off } } if dst.is_phys() => {
                    let is_xmm = size.class() == X64RegClass::Xmm;
                    live_spill.retain(|&(_, r, s)| (s.class() == X64RegClass::Xmm) != is_xmm || r != dst);
                    live_spill.push((off, dst, size));
                }
                X64Inst::StoreImm { size, mem: X64Mem::Spill { off }, .. }
                | X64Inst::AluToMem { size, mem: X64Mem::Spill { off }, .. }
                | X64Inst::AluToMemImm { size, mem: X64Mem::Spill { off }, .. } => {
                    let hi = off + size.bytes() as i32;
                    live_spill.retain(|&(o, _, s)| o + s.bytes() as i32 <= off || hi <= o);
                }
                ref other => {
                    if other.is_call_like() || matches!(other, X64Inst::ParCopy(_)) {
                        live_spill.clear();
                    } else {
                        let g_def = x64_gpr_def_mask(other);
                        let x_def = x64_xmm_def_mask(other);
                        if g_def != 0 || x_def != 0 {
                            live_spill.retain(|&(_, r, s)| {
                                let bit = 1u16 << r.phys_num();
                                if s.class() == X64RegClass::Xmm {
                                    (x_def & bit) == 0
                                } else {
                                    (g_def & bit) == 0
                                }
                            });
                        }
                    }
                }
            }
        }
        if any_nop {
            blk.insts.retain(|i| !matches!(i, X64Inst::Nop));
        }
    }

    // 1. Intra-block dead spill-store overwrite elimination.
    for blk in &mut mf.blocks {
        let mut overwritten: Vec<(i32, i32)> = Vec::new();
        let mut any_nop = false;
        for inst in blk.insts.iter_mut().rev() {
            match *inst {
                X64Inst::Load { size, mem: X64Mem::Spill { off }, .. } => {
                    let hi = off + size.bytes() as i32;
                    overwritten.retain(|&(o, e)| e <= off || hi <= o);
                }
                X64Inst::VecBinMem { mem: X64Mem::Spill { off }, .. } => {
                    let hi = off + 16;
                    overwritten.retain(|&(o, e)| e <= off || hi <= o);
                }
                X64Inst::AluMem { is64, mem: X64Mem::Spill { off }, .. }
                | X64Inst::ImulMem { is64, mem: X64Mem::Spill { off }, .. }
                | X64Inst::ImulMemImm { is64, mem: X64Mem::Spill { off }, .. }
                | X64Inst::CMovMem { is64, mem: X64Mem::Spill { off }, .. }
                | X64Inst::FltBinMem { is64, mem: X64Mem::Spill { off }, .. }
                | X64Inst::FltMinMaxMem { is64, mem: X64Mem::Spill { off }, .. }
                | X64Inst::UComiMem { is64, mem: X64Mem::Spill { off }, .. }
                | X64Inst::CmpMem { is64, mem: X64Mem::Spill { off }, .. } => {
                    let hi = off + if is64 { 8 } else { 4 };
                    overwritten.retain(|&(o, e)| e <= off || hi <= o);
                }
                X64Inst::CmpMemImm { size, mem: X64Mem::Spill { off }, .. }
                | X64Inst::TestMemImm { size, mem: X64Mem::Spill { off }, .. }
                | X64Inst::AluToMem { size, mem: X64Mem::Spill { off }, .. }
                | X64Inst::AluToMemImm { size, mem: X64Mem::Spill { off }, .. } => {
                    let hi = off + size.bytes() as i32;
                    overwritten.retain(|&(o, e)| e <= off || hi <= o);
                }
                X64Inst::Store { size, mem: X64Mem::Spill { off }, .. }
                | X64Inst::StoreImm { size, mem: X64Mem::Spill { off }, .. } => {
                    let hi = off + size.bytes() as i32;
                    if overwritten.iter().any(|&(o, e)| o <= off && hi <= e) {
                        *inst = X64Inst::Nop;
                        any_nop = true;
                    } else {
                        overwritten.push((off, hi));
                    }
                }
                X64Inst::Call { .. }
                | X64Inst::Jmp(_)
                | X64Inst::Jcc { .. }
                | X64Inst::JmpFcc { .. }
                | X64Inst::JmpTable { .. }
                | X64Inst::Ret { .. }
                | X64Inst::TailCall { .. }
                | X64Inst::Trap => {
                    overwritten.clear();
                }
                _ => {}
            }
        }
        if any_nop {
            blk.insts.retain(|i| !matches!(i, X64Inst::Nop));
        }
    }

    // 2. Whole-function unread spill-store sweep: collect every `[rsp + off..off+sz)` spill range ever read.
    let mut read_ranges: Vec<(i32, i32)> = Vec::new();
    let mut any_spill_store = false;
    for blk in &mf.blocks {
        for inst in &blk.insts {
            match *inst {
                X64Inst::Load { size, mem: X64Mem::Spill { off }, .. } => {
                    read_ranges.push((off, off + size.bytes() as i32));
                }
                X64Inst::VecBinMem { mem: X64Mem::Spill { off }, .. } => {
                    read_ranges.push((off, off + 16));
                }
                X64Inst::AluMem { is64, mem: X64Mem::Spill { off }, .. }
                | X64Inst::ImulMem { is64, mem: X64Mem::Spill { off }, .. }
                | X64Inst::ImulMemImm { is64, mem: X64Mem::Spill { off }, .. }
                | X64Inst::CMovMem { is64, mem: X64Mem::Spill { off }, .. }
                | X64Inst::FltBinMem { is64, mem: X64Mem::Spill { off }, .. }
                | X64Inst::FltMinMaxMem { is64, mem: X64Mem::Spill { off }, .. }
                | X64Inst::UComiMem { is64, mem: X64Mem::Spill { off }, .. }
                | X64Inst::CmpMem { is64, mem: X64Mem::Spill { off }, .. } => {
                    read_ranges.push((off, off + if is64 { 8 } else { 4 }));
                }
                X64Inst::CmpMemImm { size, mem: X64Mem::Spill { off }, .. }
                | X64Inst::TestMemImm { size, mem: X64Mem::Spill { off }, .. }
                | X64Inst::AluToMem { size, mem: X64Mem::Spill { off }, .. }
                | X64Inst::AluToMemImm { size, mem: X64Mem::Spill { off }, .. } => {
                    read_ranges.push((off, off + size.bytes() as i32));
                }
                X64Inst::Store { mem: X64Mem::Spill { .. }, .. }
                | X64Inst::StoreImm { mem: X64Mem::Spill { .. }, .. } => {
                    any_spill_store = true;
                }
                _ => {}
            }
        }
    }
    if any_spill_store {
        for blk in &mut mf.blocks {
            blk.insts.retain(|inst| match *inst {
                X64Inst::Store { size, mem: X64Mem::Spill { off }, .. }
                | X64Inst::StoreImm { size, mem: X64Mem::Spill { off }, .. } => {
                    let hi = off + size.bytes() as i32;
                    read_ranges.iter().any(|&(ro, re)| ro < hi && off < re)
                }
                _ => true,
            });
        }
    }

    // 3. Reclaim dead callee-saved GPRs whose last def was eliminated by copy-prop / dead-move / if-convert,
    //    preserving exact 16-byte SysV stack alignment (and promoting empty leaves to 0-byte frameless!).
    let no_slots = mf.slots.iter().all(|&(sz, _, dead)| dead || sz == 0);
    if mf.saved_gpr_mask != 0 {
        let mut written_gprs = 0u16;
        for blk in &mf.blocks {
            for inst in &blk.insts {
                written_gprs |= x64_gpr_def_mask(inst);
            }
        }
        let old_saved = mf.saved_gpr_mask;
        for (bit, phys) in [(0u8, super::mir::RBX), (1, super::mir::R12), (2, super::mir::R13), (3, super::mir::R14), (4, super::mir::R15)] {
            if (mf.saved_gpr_mask & (1u16 << bit)) != 0 && (written_gprs & (1u16 << phys)) == 0 {
                mf.saved_gpr_mask &= !(1u16 << bit);
            }
        }
        if mf.saved_gpr_mask != old_saved {
            let parity_changed = (mf.saved_gpr_mask.count_ones() & 1) != (old_saved.count_ones() & 1);
            if mf.saved_gpr_mask == 0
                && !mf.has_calls
                && !mf.uses_fp
                && mf.out_args == 0
                && read_ranges.is_empty()
                && no_slots
            {
                mf.has_fp = false;
                mf.frame_bytes = 0;
                mf.local_bytes = 0;
                mf.frameless = true;
            } else if parity_changed && !mf.frameless && (mf.has_calls || mf.frame_bytes > 0) {
                let max_spill = read_ranges.iter().map(|&(_, e)| e.max(0) as u32).max().unwrap_or(0);
                let min_frame = (mf.out_args + mf.local_bytes).max(max_spill);
                if mf.frame_bytes >= min_frame + 8 {
                    mf.frame_bytes -= 8;
                } else {
                    mf.frame_bytes += 8;
                }
            }
        }
    }

    // 4. If ALL spills vanished on a frameless leaf with zero local slots/out_args, reclaim `frame_bytes = 0`!
    if mf.frameless
        && !mf.has_calls
        && !mf.uses_fp
        && mf.out_args == 0
        && mf.frame_bytes > 0
        && read_ranges.is_empty()
        && no_slots
    {
        mf.frame_bytes = 0;
        mf.local_bytes = 0;
    }
}

/// Post-RA branchless diamond if-conversion: converts hot single-predecessor 2-way `Mov` diamonds
/// (`Jcc(cc, bb_t); Jmp(bb_f)` where `bb_t = [Mov(d, tv), Jmp(join)]` and `bb_f = [Mov(d, fv), Jmp(join)]`)
/// into branchless `Mov(d, fv); CMov(cc, d, tv); Jmp(join)`, eliminating mispredicted branches in hot loops!
fn if_convert_small_diamonds_x64(mf: &mut X64Func) {
    let nb = mf.blocks.len();
    if nb < 3 {
        return;
    }
    let mut pred_cnt = vec![0u32; nb];
    let mut is_lpad = vec![false; nb];
    pred_cnt[0] = 1;
    for bi in 0..nb {
        let mut falls = true;
        for inst in &mf.blocks[bi].insts {
            match inst {
                X64Inst::Jmp(t) => {
                    if (*t as usize) < nb {
                        pred_cnt[*t as usize] += 1;
                    }
                    falls = false;
                }
                X64Inst::Jcc { target: t, .. } | X64Inst::JmpFcc { target: t, .. } => {
                    if (*t as usize) < nb {
                        pred_cnt[*t as usize] += 1;
                    }
                }
                X64Inst::JmpTable { targets, .. } => {
                    for &t in targets {
                        if (t as usize) < nb {
                            pred_cnt[t as usize] += 1;
                        }
                    }
                    falls = false;
                }
                X64Inst::Call { lpad: Some(lp), .. } => {
                    if (*lp as usize) < nb {
                        pred_cnt[*lp as usize] += 1;
                        is_lpad[*lp as usize] = true;
                    }
                }
                X64Inst::Ret { .. } | X64Inst::TailCall { .. } | X64Inst::Trap => {
                    falls = false;
                }
                _ => {}
            }
        }
        if falls && bi + 1 < nb {
            pred_cnt[bi + 1] += 1;
        }
    }

    let mov_jmp = |mf: &X64Func, b: usize| -> Option<(X64Reg, X64Reg, u32)> {
        if b == 0 || b >= nb || pred_cnt[b] != 1 || is_lpad[b] || mf.blocks[b].is_cold {
            return None;
        }
        let insts = &mf.blocks[b].insts;
        let (dst, src, join) = if insts.len() == 2
            && let X64Inst::Mov { dst, src, class: X64RegClass::Gpr } = insts[0]
            && let X64Inst::Jmp(join) = insts[1]
        {
            (dst, src, join)
        } else if insts.len() == 1
            && b + 1 < nb
            && let X64Inst::Mov { dst, src, class: X64RegClass::Gpr } = insts[0]
        {
            (dst, src, (b + 1) as u32)
        } else {
            return None;
        };
        if dst.is_phys()
            && src.is_phys()
            && dst.phys_num() != RSP
            && dst.phys_num() != RBP
            && src.phys_num() != RSP
            && src.phys_num() != RBP
        {
            Some((dst, src, join))
        } else {
            None
        }
    };

    for bi in 0..nb {
        let len = mf.blocks[bi].insts.len();
        if len == 0 {
            continue;
        }
        let (cc, bb_t, bb_f, drop_tail) = if len >= 2
            && let (X64Inst::Jcc { cc, target: t }, X64Inst::Jmp(f)) =
                (mf.blocks[bi].insts[len - 2].clone(), mf.blocks[bi].insts[len - 1].clone())
        {
            (cc, t as usize, f as usize, 2usize)
        } else if bi + 1 < nb
            && let X64Inst::Jcc { cc, target: t } = mf.blocks[bi].insts[len - 1].clone()
        {
            (cc, t as usize, bi + 1, 1usize)
        } else {
            continue;
        };
        if bb_t == bb_f || bb_t == bi || bb_f == bi {
            continue;
        }
        if let (Some((dt, tv, jt)), Some((df, fv, jf))) = (mov_jmp(mf, bb_t), mov_jmp(mf, bb_f))
            && dt == df
            && jt == jf
            && jt as usize != bb_t
            && jt as usize != bb_f
        {
            mf.blocks[bi].insts.truncate(len - drop_tail);
            if dt == fv {
                mf.blocks[bi].insts.push(X64Inst::CMov { dst: dt, is64: true, cc, fval: dt, tval: tv });
            } else if dt == tv {
                mf.blocks[bi].insts.push(X64Inst::CMov { dst: dt, is64: true, cc: cc.invert(), fval: dt, tval: fv });
            } else {
                mf.blocks[bi].insts.push(X64Inst::Mov { dst: dt, src: fv, class: X64RegClass::Gpr });
                mf.blocks[bi].insts.push(X64Inst::CMov { dst: dt, is64: true, cc, fval: dt, tval: tv });
            }
            if jt as usize != bi + 1 {
                mf.blocks[bi].insts.push(X64Inst::Jmp(jt));
            }
            mf.blocks[bb_t].insts.clear();
            mf.blocks[bb_f].insts.clear();
        } else if let Some((dt, tv, jt)) = mov_jmp(mf, bb_t)
            && jt as usize == bb_f
            && jt as usize != bb_t
        {
            // Half-diamond: `if cc { dt = tv }` -> single branchless `cmovcc dt, tv`!
            mf.blocks[bi].insts.truncate(len - drop_tail);
            if dt != tv {
                mf.blocks[bi].insts.push(X64Inst::CMov { dst: dt, is64: true, cc, fval: dt, tval: tv });
            }
            if jt as usize != bi + 1 {
                mf.blocks[bi].insts.push(X64Inst::Jmp(jt));
            }
            mf.blocks[bb_t].insts.clear();
        } else if let Some((df, fv, jf)) = mov_jmp(mf, bb_f)
            && jf as usize == bb_t
            && jf as usize != bb_f
        {
            // Inverted half-diamond: `if !cc { df = fv }` -> single branchless `cmov!cc df, fv`!
            mf.blocks[bi].insts.truncate(len - drop_tail);
            if df != fv {
                mf.blocks[bi].insts.push(X64Inst::CMov { dst: df, is64: true, cc: cc.invert(), fval: df, tval: fv });
            }
            if jf as usize != bi + 1 {
                mf.blocks[bi].insts.push(X64Inst::Jmp(jf));
            }
            mf.blocks[bb_f].insts.clear();
        }
    }
}

/// Prepares x86_64 entry early-return fast paths for shrink-wrapping:
/// 1. Tail-duplicates tiny shared return blocks (`<= 3` pure `Mov/MovImm/GlobalAddr + Ret`) into single-pred entry
///    targets and runs a backward move sweep so callee-saved temps retarget directly into `RAX`!
/// 2. Sinks dead-on-fast-edge callee-saved arg saves (`mov rbx/r12..r15, caller_reg`) from `bb0` into single-pred `main_bb`!
fn prep_entry_shrink_wrap_x64(mf: &mut X64Func) {
    let nb = mf.blocks.len();
    let has_prologue = mf.has_fp || mf.saved_gpr_mask != 0 || mf.frame_bytes > 0;
    if !has_prologue || nb < 2 || mf.blocks[0].is_cold || mf.blocks[0].insts.is_empty() {
        return;
    }
    let mut pred_count = vec![0u32; nb];
    for (bi, blk) in mf.blocks.iter().enumerate() {
        if blk.insts.is_empty() {
            continue;
        }
        let mut falls = true;
        for inst in &blk.insts {
            match inst {
                X64Inst::Jmp(t) => {
                    if (*t as usize) < nb {
                        pred_count[*t as usize] += 1;
                    }
                    falls = false;
                }
                X64Inst::Jcc { target: t, .. } | X64Inst::JmpFcc { target: t, .. } => {
                    if (*t as usize) < nb {
                        pred_count[*t as usize] += 1;
                    }
                }
                X64Inst::JmpTable { targets, .. } => {
                    for &t in targets {
                        if (t as usize) < nb {
                            pred_count[t as usize] += 1;
                        }
                    }
                    falls = false;
                }
                X64Inst::Call { lpad: Some(lp), .. } => {
                    if (*lp as usize) < nb {
                        pred_count[*lp as usize] += 1;
                    }
                }
                X64Inst::Ret { .. } | X64Inst::TailCall { .. } | X64Inst::Trap => {
                    falls = false;
                }
                _ => {}
            }
        }
        if falls
            && let Some(nxt) = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty())
        {
            pred_count[nxt] += 1;
        }
    }
    if pred_count[0] != 0 {
        return;
    }
    let b0 = &mf.blocks[0];
    let mut cond_target: Option<usize> = None;
    let mut cond_idx = 0usize;
    let mut jmp_target: Option<usize> = None;
    for (idx, inst) in b0.insts.iter().enumerate() {
        match *inst {
            X64Inst::Jcc { target: t, .. } | X64Inst::JmpFcc { target: t, .. } => {
                if cond_target.is_some() {
                    return;
                }
                cond_target = Some(t as usize);
                cond_idx = idx;
            }
            X64Inst::Jmp(t) => {
                if idx + 1 != b0.insts.len() {
                    return;
                }
                jmp_target = Some(t as usize);
            }
            X64Inst::Call { .. }
            | X64Inst::Ret { .. }
            | X64Inst::TailCall { .. }
            | X64Inst::Trap
            | X64Inst::JmpTable { .. } => return,
            _ => {}
        }
    }
    let Some(t_cond) = cond_target else {
        return;
    };
    let t_fall = if let Some(jt) = jmp_target {
        if cond_idx + 2 != b0.insts.len() {
            return;
        }
        jt
    } else {
        if cond_idx + 1 != b0.insts.len() {
            return;
        }
        let Some(nxt) = (1..nb).find(|&k| !mf.blocks[k].insts.is_empty()) else {
            return;
        };
        nxt
    };
    if t_cond == 0 || t_fall == 0 || t_cond >= nb || t_fall >= nb || t_cond == t_fall {
        return;
    }
    if pred_count[t_cond] != 1 || pred_count[t_fall] != 1 {
        return;
    }

    // Step 1: Tail-duplicate tiny return merge blocks (`len <= 3` pure `Mov/MovImm/GlobalAddr + Ret`),
    // handling BOTH explicit `Jmp(ret_bb)` AND fallthrough to `next_non_empty(cand) == ret_bb` (after Pass 4)!
    for &cand in &[t_cond, t_fall] {
        let (ret_bb_opt, had_jmp) = match mf.blocks[cand].insts.last() {
            Some(&X64Inst::Jmp(r)) => (Some(r as usize), true),
            Some(X64Inst::Ret { .. } | X64Inst::TailCall { .. } | X64Inst::Trap | X64Inst::JmpTable { .. }) | None => {
                (None, false)
            }
            _ => (((cand + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty()), false),
        };
        if let Some(ret_bb) = ret_bb_opt
            && ret_bb != cand
            && ret_bb < nb
            && (1..=3).contains(&mf.blocks[ret_bb].insts.len())
            && matches!(mf.blocks[ret_bb].insts.last(), Some(X64Inst::Ret { .. }))
            && mf.blocks[ret_bb].insts[..mf.blocks[ret_bb].insts.len() - 1].iter().all(|i| {
                matches!(
                    i,
                    X64Inst::Mov { class: X64RegClass::Gpr, .. }
                        | X64Inst::MovImm { .. }
                        | X64Inst::GlobalAddr { .. }
                )
            })
        {
            let tail = mf.blocks[ret_bb].insts.clone();
            if had_jmp {
                mf.blocks[cand].insts.pop();
            }
            mf.blocks[cand].insts.extend(tail);
            if pred_count[ret_bb] > 0 {
                pred_count[ret_bb] -= 1;
                if pred_count[ret_bb] == 0 {
                    mf.blocks[ret_bb].insts.clear();
                }
            }
            let live_tmp = compute_live_in_gpr_x64(mf);
            let mut any_nop = false;
            run_backward_mov_pass_x64(&mut mf.blocks[cand].insts, cand, &live_tmp, CALLEE_SAVED_GPR_MASK, &mut any_nop);
            if any_nop {
                mf.blocks[cand].insts.retain(|i| !matches!(i, X64Inst::Nop));
            }
        }
    }

    // Step 2: Sink dead-on-fast-edge callee-saved arg saves from `bb0` into `main_bb`.
    let live_in = compute_live_in_gpr_x64(mf);
    let cs_mask: u16 = CALLEE_SAVED_GPR_MASK & !mf.pinned_entry_gpr_mask;
    let is_clean_fast_ret = |bi: usize| -> bool {
        let blk = &mf.blocks[bi];
        if blk.insts.is_empty() || !matches!(blk.insts.last(), Some(X64Inst::Ret { .. })) {
            return false;
        }
        if (live_in[bi] & cs_mask) != 0 {
            return false;
        }
        blk.insts[..blk.insts.len() - 1].iter().all(|inst| {
            !matches!(
                inst,
                X64Inst::Call { .. }
                    | X64Inst::Jmp(_)
                    | X64Inst::Jcc { .. }
                    | X64Inst::JmpFcc { .. }
                    | X64Inst::JmpTable { .. }
                    | X64Inst::Ret { .. }
                    | X64Inst::TailCall { .. }
                    | X64Inst::Trap
            )
        })
    };
    let main_bb = if is_clean_fast_ret(t_cond) {
        t_fall
    } else if is_clean_fast_ret(t_fall) {
        t_cond
    } else {
        return;
    };

    let mut sunk_movs: Vec<X64Inst> = Vec::new();
    let mut read_or_written_after = 0u16;
    let mut written_after = 0u16;
    for inst in &mf.blocks[0].insts[cond_idx..] {
        read_or_written_after |= x64_gpr_use_mask(inst) | x64_gpr_def_mask(inst);
        written_after |= x64_gpr_def_mask(inst);
    }
    for idx in (0..cond_idx).rev() {
        let inst = mf.blocks[0].insts[idx].clone();
        if let X64Inst::Mov { dst, src, class: X64RegClass::Gpr } = inst
            && dst.is_phys()
            && src.is_phys()
            && ((1u16 << dst.phys_num()) & cs_mask) != 0
            && !matches!(src.phys_num(), 3 | 4 | 5 | 12..=15)
        {
            let dbit = 1u16 << dst.phys_num();
            let sbit = 1u16 << src.phys_num();
            if (read_or_written_after & dbit) == 0 && (written_after & sbit) == 0 {
                sunk_movs.push(inst);
                mf.blocks[0].insts[idx] = X64Inst::Nop;
                read_or_written_after |= dbit;
                continue;
            }
        }
        read_or_written_after |= x64_gpr_use_mask(&inst) | x64_gpr_def_mask(&inst);
        written_after |= x64_gpr_def_mask(&inst);
    }
    if !sunk_movs.is_empty() {
        mf.blocks[0].insts.retain(|i| !matches!(i, X64Inst::Nop));
        sunk_movs.reverse();
        sunk_movs.append(&mut mf.blocks[main_bb].insts);
        mf.blocks[main_bb].insts = sunk_movs;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x64::mir::{CALLER_SAVED_GPR_MASK, CALLER_SAVED_XMM_MASK};
    use crate::ir::SlotId;
    use crate::x64::mir::{RAX, RCX, RDX, X64Block};

    fn make_func(blocks: Vec<X64Block>) -> X64Func {
        X64Func::test_new(0, blocks, super::super::X64Features::LINUX)
    }

    #[test]
    fn constant_is_reloaded_after_an_expansion_that_uses_the_scratch_register() {
        let five = X64Inst::MovImm { dst: X64Reg::phys(SCRATCH_GPR), is64: true, val: 5 };
        let store = |off| X64Inst::Store {
            src: X64Reg::phys(SCRATCH_GPR),
            size: X64MemSize::U64,
            mem: X64Mem::BaseDisp { base: X64Reg::phys(RDX), disp: off },
        };
        let run_with = |middle: X64Inst| {
            let mut mf = make_func(vec![X64Block::test_new(vec![five.clone(), store(0), middle, five.clone(), store(8), X64Inst::Ret { ret_gpr_mask: 0, ret_xmm_mask: 0 }])]);
            run(&mut mf);
            mf.blocks[0].insts.iter().filter(|i| matches!(i, X64Inst::MovImm { val: 5, .. })).count()
        };
        let copy = X64Inst::MemCpy { dst: X64Reg::phys(RAX), src: X64Reg::phys(RCX), len: 5 };
        assert_eq!(run_with(copy), 2);
        assert_eq!(run_with(X64Inst::SlotCopy { dst_slot: SlotId(0), dst_off: 0, src_slot: SlotId(1), src_off: 0, len: 5 }), 2);
        assert_eq!(run_with(X64Inst::Test { is64: true, lhs: X64Reg::phys(RAX), rhs: X64Reg::phys(RAX) }), 1);
    }

    /// `lea` sets no flags: the carry of a 128-bit addition was lost when a copy stood between `add` and `adc`.
    #[test]
    fn an_addition_whose_carry_is_read_later_stays_an_addition() {
        use crate::x64::mir::{R8, RDI, RSI};
        let r = |n| X64Reg::phys(n);
        let mov = |dst, src| X64Inst::Mov { dst, src, class: X64RegClass::Gpr };
        let sum = |carry_read: bool| {
            let mut insts = vec![
                mov(r(RAX), r(RDI)),
                X64Inst::Alu { dst: r(RAX), is64: true, op: X64AluOp::Add, lhs: r(RAX), rhs: r(RDX) },
                mov(r(R8), r(RSI)),
            ];
            insts.push(if carry_read {
                X64Inst::AdcSbb { dst: r(R8), is64: true, is_sub: false, lhs: r(R8), rhs: r(RCX) }
            } else {
                X64Inst::Alu { dst: r(R8), is64: true, op: X64AluOp::Xor, lhs: r(R8), rhs: r(RCX) }
            });
            insts.push(mov(r(RDX), r(R8)));
            insts.push(X64Inst::Ret { ret_gpr_mask: 1 << RAX | 1 << RDX, ret_xmm_mask: 0 });
            let mut mf = make_func(vec![X64Block { insts, succs: vec![], loop_depth: 0, is_cold: false }]);
            run(&mut mf);
            mf.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::Lea { .. }))
        };
        assert!(!sum(true));
        assert!(sum(false));
    }

    /// `sub` and `test` agree on zero and sign but not on the other conditions, whichever reader asks for them.
    #[test]
    fn a_test_stays_if_any_reader_needs_more_than_the_subtraction_sets() {
        let r = |n| X64Reg::phys(n);
        let tests_left = |second: X64Cc| {
            let insts = vec![
                X64Inst::AluImm { dst: r(RCX), is64: true, op: X64AluOp::Sub, lhs: r(RCX), imm: 1 },
                X64Inst::Test { is64: true, lhs: r(RCX), rhs: r(RCX) },
                X64Inst::SetCc { dst: r(RAX), cc: X64Cc::E },
                X64Inst::SetCc { dst: r(RDX), cc: second },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX | 1 << RCX | 1 << RDX, ret_xmm_mask: 0 },
            ];
            let mut mf = make_func(vec![X64Block { insts, succs: vec![], loop_depth: 0, is_cold: false }]);
            run(&mut mf);
            mf.blocks[0].insts.iter().filter(|i| matches!(i, X64Inst::Test { .. })).count()
        };
        assert_eq!(tests_left(X64Cc::S), 0);
        assert_eq!(tests_left(X64Cc::Le), 1);
    }

    #[test]
    fn peep_fuses_sub_test_jcc_forwards_spills_and_drops_fallthrough() {
        let mut mf = make_func(vec![
            X64Block {
                insts: vec![
                    X64Inst::MovImm { dst: X64Reg::phys(RAX), is64: true, val: 42 },
                    X64Inst::MovImm { dst: X64Reg::phys(RAX), is64: true, val: 42 }, // redundant -> deleted
                    X64Inst::Mov { dst: X64Reg::phys(RAX), src: X64Reg::phys(RAX), class: X64RegClass::Gpr }, // self -> deleted
                    X64Inst::Store { src: X64Reg::phys(RAX), size: X64MemSize::U64, mem: X64Mem::Spill { off: 8 } },
                    X64Inst::Load { dst: X64Reg::phys(RCX), size: X64MemSize::U64, mem: X64Mem::Spill { off: 8 } }, // -> Mov(RCX, RAX)
                    X64Inst::Jmp(1), // fallthrough -> deleted
                ],
                succs: vec![1],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block {
                insts: vec![
                    X64Inst::AluImm {
                        dst: X64Reg::phys(RDX),
                        is64: true,
                        op: X64AluOp::Sub,
                        lhs: X64Reg::phys(RDX),
                        imm: 1,
                    },
                    X64Inst::CmpImm { is64: true, lhs: X64Reg::phys(RDX), imm: 0 }, // -> Test -> deleted after Sub!
                    X64Inst::Jcc { cc: X64Cc::Ne, target: 1 },
                    X64Inst::Ret { ret_gpr_mask: (1 << RAX) | (1 << RCX), ret_xmm_mask: 0 },
                ],
                succs: vec![1],
                loop_depth: 1,
                is_cold: false,
            },
        ]);

        run(&mut mf);
        assert_eq!(
            mf.blocks[0].insts.iter().filter(|i| matches!(i, X64Inst::MovImm { .. })).count(),
            1,
            "redundant MovImm must be eliminated: {:?}",
            mf.blocks[0].insts
        );
        assert!(
            mf.blocks[0].insts.iter().any(|i| matches!(
                i,
                X64Inst::Mov { dst, src, class: X64RegClass::Gpr }
                    if *dst == X64Reg::phys(RCX) && *src == X64Reg::phys(RAX)
            )),
            "private spill load must forward to reg Mov: {:?}",
            mf.blocks[0].insts
        );
        assert!(
            !mf.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::Jmp(_))),
            "fallthrough Jmp(1) must be deleted"
        );
        assert!(
            !mf.blocks[1].insts.iter().any(|i| matches!(i, X64Inst::CmpImm { .. } | X64Inst::Test { .. })),
            "Sub + CmpImm(#0) + Jcc(Ne) must fuse to Sub + Jcc(Ne): {:?}",
            mf.blocks[1].insts
        );
    }

    #[test]
    fn wave74_peep_lea_fold_zext32_elision_and_sink_sub_jcc() {
        let mut mf = make_func(vec![X64Block {
            insts: vec![
                // `Mov(RCX, RAX); Add(RCX, 16)` -> single `Lea(RCX, [RAX + 16])`
                X64Inst::Mov { dst: X64Reg::phys(RCX), src: X64Reg::phys(RAX), class: X64RegClass::Gpr },
                X64Inst::AluImm { dst: X64Reg::phys(RCX), is64: true, op: X64AluOp::Add, lhs: X64Reg::phys(RCX), imm: 16 },
                // 32-bit add already zero-extends RDX -> redundant `Extend(32, false)` deleted!
                X64Inst::AluImm { dst: X64Reg::phys(RDX), is64: false, op: X64AluOp::Add, lhs: X64Reg::phys(RDX), imm: 5 },
                X64Inst::Extend { dst: X64Reg::phys(RDX), dst_64: true, src_bits: 32, signed: false, src: X64Reg::phys(RDX) },
                // `Sub(RAX, 4)` separated from `Test(RAX, RAX); Jcc(Ne)` by flag-preserving `Lea` -> sinks & deletes `Test`!
                X64Inst::AluImm { dst: X64Reg::phys(RAX), is64: true, op: X64AluOp::Sub, lhs: X64Reg::phys(RAX), imm: 4 },
                X64Inst::Lea { dst: X64Reg::phys(RCX), mem: X64Mem::BaseDisp { base: X64Reg::phys(RCX), disp: 64 } },
                X64Inst::Test { is64: true, lhs: X64Reg::phys(RAX), rhs: X64Reg::phys(RAX) },
                X64Inst::Jcc { cc: X64Cc::Ne, target: 0 },
                X64Inst::Ret { ret_gpr_mask: (1 << RAX) | (1 << RCX), ret_xmm_mask: 0 },
            ],
            succs: vec![0],
            loop_depth: 1,
            is_cold: false,
        }]);
        run(&mut mf);
        let insts = &mf.blocks[0].insts;
        assert!(
            matches!(insts[0], X64Inst::Lea { dst, mem: X64Mem::BaseDisp { base, disp: 16 } }
                if dst == X64Reg::phys(RCX) && base == X64Reg::phys(RAX)),
            "Mov+AddImm must fold into 1-insn Lea: {insts:?}"
        );
        assert!(
            !insts.iter().any(|i| matches!(i, X64Inst::Extend { .. })),
            "redundant 32->64 Extend after 32-bit AluImm must be deleted: {insts:?}"
        );
        assert!(
            !insts.iter().any(|i| matches!(i, X64Inst::Test { .. })),
            "Sub must sink past Lea and delete Test before Jcc(Ne): {insts:?}"
        );
    }

    #[test]
    fn wave80_x64_redundant_move_prop_retarget_and_tailcall_safety() {
        use super::super::mir::{RAX, RBX, RDI, RSI, R10};

        // 1. Untied `Load` + `Mov` into `RAX` before `Ret` retargets directly into `RAX` (ZERO `Mov`s!).
        let mut mf1 = make_func(vec![X64Block::test_new(vec![
                X64Inst::Load {
                    dst: X64Reg::phys(R10),
                    size: X64MemSize::U64,
                    mem: X64Mem::BaseDisp { base: X64Reg::phys(RDI), disp: 8 },
                },
                X64Inst::Mov { dst: X64Reg::phys(RAX), src: X64Reg::phys(R10), class: X64RegClass::Gpr },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ])]);
        run(&mut mf1);
        assert!(
            !mf1.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::Mov { .. })),
            "untied Load + Mov before Ret must retarget directly to RAX: {:?}",
            mf1.blocks[0].insts
        );
        assert!(
            matches!(mf1.blocks[0].insts[0], X64Inst::Load { dst, .. } if dst == X64Reg::phys(RAX)),
            "Load must write directly into RAX: {:?}",
            mf1.blocks[0].insts
        );

        // 2. Safety: `Mov(R10, RBX); TailCall(Indirect(R10))` MUST NOT substitute callee-saved `RBX`!
        let mut mf2 = make_func(vec![X64Block::test_new(vec![
                X64Inst::Mov { dst: X64Reg::phys(R10), src: X64Reg::phys(RBX), class: X64RegClass::Gpr },
                X64Inst::TailCall {
                    target: X64CallTarget::Indirect(X64Reg::phys(R10)),
                    arg_gpr_mask: (1 << RDI) | (1 << RSI),
                    arg_xmm_mask: 0,
                },
            ])]);
        run(&mut mf2);
        assert!(
            mf2.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, X64Inst::TailCall { target: X64CallTarget::Indirect(r), .. } if *r == X64Reg::phys(R10))),
            "TailCall Indirect MUST stay in caller-saved R10 and NEVER substitute callee-saved RBX: {:?}",
            mf2.blocks[0].insts
        );
    }

    #[test]
    fn wave82_x64_cross_block_copy_prop_kills_prologue_save_and_shares_movabs() {
        use super::super::mir::{RAX, RBX, RCX, RDI, R10};

        // 1. `bb0: mov rbx, rdi; test rcx, rcx; je bb2; jmp bb1` -> `bb1: mov rdi, rbx; call helper`
        //    rewrites `mov rdi, rbx` to self-move (deleted!) AND deletes dead `mov rbx, rdi` in `bb0`!
        let mut mf1 = make_func(vec![
            X64Block {
                insts: vec![
                    X64Inst::Mov { dst: X64Reg::phys(RBX), src: X64Reg::phys(RDI), class: X64RegClass::Gpr },
                    X64Inst::Test { is64: true, lhs: X64Reg::phys(RCX), rhs: X64Reg::phys(RCX) },
                    X64Inst::Jcc { cc: X64Cc::E, target: 2 },
                    X64Inst::Jmp(1),
                ],
                succs: vec![1, 2],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block::test_new(vec![
                    X64Inst::Mov { dst: X64Reg::phys(RDI), src: X64Reg::phys(RBX), class: X64RegClass::Gpr },
                    X64Inst::Call {
                        target: X64CallTarget::Direct(1),
                        arg_gpr_mask: 1 << RDI,
                        arg_xmm_mask: 0,
                        ret_gpr_mask: 1 << RAX,
                        ret_xmm_mask: 0,
                        clobber_gpr: CALLER_SAVED_GPR_MASK,
                        clobber_xmm: CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ]),
            X64Block::test_new(vec![
                    X64Inst::MovImm { dst: X64Reg::phys(RAX), is64: true, val: 0 },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ]),
        ]);
        run(&mut mf1);
        assert!(
            !mf1.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::Mov { .. })),
            "x64 cross-block copy prop must kill dead prologue save `mov rbx, rdi` in bb0: {:?}",
            mf1.blocks[0].insts
        );
        assert!(
            !mf1.blocks[1].insts.iter().any(|i| matches!(i, X64Inst::Mov { .. })),
            "x64 cross-block copy prop must fold `mov rdi, rbx` to self-move and delete it in bb1: {:?}",
            mf1.blocks[1].insts
        );

        // 2. Cross-block 10-byte `movabs` sharing (`FxHash` constant) eliminates duplicate `MovImm` & `Mov`!
        let k = 0x517cc1b727220a95u64;
        let mut mf2 = make_func(vec![
            X64Block {
                insts: vec![
                    X64Inst::MovImm { dst: X64Reg::phys(RBX), is64: true, val: k },
                    X64Inst::Test { is64: true, lhs: X64Reg::phys(RCX), rhs: X64Reg::phys(RCX) },
                    X64Inst::Jcc { cc: X64Cc::E, target: 2 },
                    X64Inst::Jmp(1),
                ],
                succs: vec![1, 2],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block::test_new(vec![
                    X64Inst::MovImm { dst: X64Reg::phys(R10), is64: true, val: k },
                    X64Inst::Alu {
                        dst: X64Reg::phys(RAX),
                        is64: true,
                        op: X64AluOp::Xor,
                        lhs: X64Reg::phys(RAX),
                        rhs: X64Reg::phys(R10),
                    },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ]),
            X64Block::test_new(vec![X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 }]),
        ]);
        run(&mut mf2);
        assert!(
            !mf2.blocks[1].insts.iter().any(|i| matches!(i, X64Inst::MovImm { .. } | X64Inst::Mov { .. })),
            "x64 bb1 must share RBX holding 10-byte movabs FxHash constant with ZERO MovImm/Mov: {:?}",
            mf2.blocks[1].insts
        );
        assert!(
            mf2.blocks[1].insts.iter().any(|i| matches!(i, X64Inst::Alu { rhs, .. } if *rhs == X64Reg::phys(RBX))),
            "x64 bb1 Alu must read RBX directly: {:?}",
            mf2.blocks[1].insts
        );
    }

    #[test]
    fn wave83_x64_lea_load_fold_imul_lea_and_scratch_alumem_cmpmem() {
        use super::super::mir::{RAX, RCX, RDI, SCRATCH_GPR};

        let mut mf = make_func(vec![X64Block {
            insts: vec![
                // 1. `Lea(RAX, [RDI + 16]); Load(RAX, [RAX + 8])` -> single `Load(RAX, [RDI + 24])`
                X64Inst::Lea { dst: X64Reg::phys(RAX), mem: X64Mem::BaseDisp { base: X64Reg::phys(RDI), disp: 16 } },
                X64Inst::Load {
                    dst: X64Reg::phys(RAX),
                    size: X64MemSize::U64,
                    mem: X64Mem::BaseDisp { base: X64Reg::phys(RAX), disp: 8 },
                },
                // 2. `Mov(RCX, RDI); ImulImm(RCX, RCX, 5)` -> single `Lea(RCX, [RDI + RDI*4])`
                X64Inst::Mov { dst: X64Reg::phys(RCX), src: X64Reg::phys(RDI), class: X64RegClass::Gpr },
                X64Inst::ImulImm { dst: X64Reg::phys(RCX), is64: true, src: X64Reg::phys(RCX), imm: 5 },
                // 3. `Load(R11, Spill(8)); Alu(RAX, Add, RAX, R11)` -> single `AluMem(RAX, Add, RAX, Spill(8))`
                X64Inst::Load { dst: X64Reg::phys(SCRATCH_GPR), size: X64MemSize::U64, mem: X64Mem::Spill { off: 8 } },
                X64Inst::Alu {
                    dst: X64Reg::phys(RAX),
                    is64: true,
                    op: X64AluOp::Add,
                    lhs: X64Reg::phys(RAX),
                    rhs: X64Reg::phys(SCRATCH_GPR),
                },
                // 4. `Load(R11, Spill(16)); Cmp(RAX, R11)` -> single `CmpMem(RAX, Spill(16))`
                X64Inst::Load { dst: X64Reg::phys(SCRATCH_GPR), size: X64MemSize::U64, mem: X64Mem::Spill { off: 16 } },
                X64Inst::Cmp { is64: true, lhs: X64Reg::phys(RAX), rhs: X64Reg::phys(SCRATCH_GPR) },
                X64Inst::CMov {
                    dst: X64Reg::phys(RAX),
                    is64: true,
                    cc: X64Cc::G,
                    fval: X64Reg::phys(RAX),
                    tval: X64Reg::phys(RCX),
                },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        }]);
        run(&mut mf);
        let ins = &mf.blocks[0].insts;
        assert!(
            matches!(ins[0], X64Inst::Load { dst, mem: X64Mem::BaseDisp { base, disp: 24 }, .. }
                if dst == X64Reg::phys(RAX) && base == X64Reg::phys(RDI)),
            "Lea+Load must fold to single Load [RDI+24]: {ins:?}"
        );
        assert!(
            ins.iter().any(|i| matches!(i, X64Inst::Lea { dst, mem: X64Mem::Sib { base, idx, scale: 4, disp: 0 } }
                if *dst == X64Reg::phys(RCX) && *base == X64Reg::phys(RDI) && *idx == X64Reg::phys(RDI))),
            "Mov+ImulImm(5) must fold to 1-cycle Lea [RDI+RDI*4]: {ins:?}"
        );
        assert!(
            ins.iter().any(|i| matches!(i, X64Inst::AluMem { dst, op: X64AluOp::Add, mem: X64Mem::Spill { off: 8 }, .. }
                if *dst == X64Reg::phys(RAX))),
            "Load(R11, Spill(8))+Alu must fold to AluMem: {ins:?}"
        );
        assert!(
            ins.iter().any(|i| matches!(i, X64Inst::CmpMem { lhs, mem: X64Mem::Spill { off: 16 }, .. }
                if *lhs == X64Reg::phys(RAX))),
            "Load(R11, Spill(16))+Cmp must fold to CmpMem: {ins:?}"
        );
    }

    #[test]
    fn wave87_x64_narrow_testimm_cmpimm_self_cmov_and_sparse_switch_bsearch() {
        use super::super::mir::{RAX, RCX, RDI};
        let mut mf = make_func(vec![
            X64Block {
                insts: vec![
                    // 1. 64-bit `TestImm(imm >= 0) + Jcc(Ne)` narrows to 32-bit (drops REX.W prefix!).
                    X64Inst::TestImm { is64: true, lhs: X64Reg::phys(RDI), imm: 1 << 5 },
                    X64Inst::Jcc { cc: X64Cc::Ne, target: 1 },
                    // 2. `zext32` `RCX` + 64-bit `CmpImm(42) + Jcc(B)` narrows to 32-bit `cmp ecx, 42`!
                    X64Inst::Load {
                        dst: X64Reg::phys(RCX),
                        size: X64MemSize::U32,
                        mem: X64Mem::BaseDisp { base: X64Reg::phys(RDI), disp: 0 },
                    },
                    // 3. Self-`CMov(RAX, RAX, RAX)` is deleted cleanly.
                    X64Inst::CMov {
                        dst: X64Reg::phys(RAX),
                        is64: true,
                        cc: X64Cc::E,
                        fval: X64Reg::phys(RAX),
                        tval: X64Reg::phys(RAX),
                    },
                    X64Inst::CmpImm { is64: true, lhs: X64Reg::phys(RCX), imm: 42 },
                    X64Inst::Jcc { cc: X64Cc::B, target: 1 },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ],
                succs: vec![1],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block::test_new(vec![X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 }]),
        ]);
        run(&mut mf);
        let ins = &mf.blocks[0].insts;
        assert!(
            ins.iter().any(|i| matches!(i, X64Inst::TestImm { is64: false, imm: 32, .. })),
            "64-bit TestImm(1<<5)+Jcc(Ne) must narrow to 32-bit: {ins:?}"
        );
        assert!(!ins.iter().any(|i| matches!(i, X64Inst::CMov { .. })), "self-CMov must be deleted: {ins:?}");
        assert!(
            ins.iter().any(|i| matches!(
                i,
                X64Inst::CmpImm { is64: false, imm: 42, .. }
                    | X64Inst::CmpMemImm { size: X64MemSize::U32, imm: 42, .. }
            )),
            "zext32 CmpImm(42)+Jcc(B) must narrow to 32-bit (or fold to 32-bit CmpMemImm): {ins:?}"
        );

        // 4. Verify 8-case sparse `Switch` lowers via balanced O(log N) binary search (`Jcc(B)`) on x86_64!
        let mut s = crate::ir::SsaFn::new(0, "_w87_x64_sw".into());
        let e = s.new_block();
        let k = s.new_val(crate::ir::Ty::I64);
        s.params.push((crate::ir::AbiReg::Gpr(0), crate::ir::Ty::I64, k));
        s.blocks[e.index()].insts.push(crate::ir::Inst::Param {
            dst: k,
            ty: crate::ir::Ty::I64,
            reg: crate::ir::AbiReg::Gpr(0),
        });
        let def = s.new_block();
        s.blocks[def.index()].term = crate::ir::Terminator::Ret(vec![]);
        let mut cases = Vec::new();
        for c in [0u64, 7, 19, 44, 100, 300, 900, 2000] {
            let bb = s.new_block();
            s.blocks[bb.index()].term = crate::ir::Terminator::Ret(vec![]);
            cases.push((c, bb));
        }
        s.blocks[e.index()].term = crate::ir::Terminator::Switch {
            val: k,
            ty: crate::ir::Ty::I64,
            default: def,
            cases,
        };
        let mf_sw = super::super::isel::select_fn(&s, &super::super::X64Target::MACOS).expect("x64 isel sparse switch");
        assert!(
            mf_sw.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::Jcc { cc: X64Cc::B, .. })),
            "8-case sparse x64 switch must lower via O(log N) binary search (jb): {:?}",
            mf_sw.blocks[0].insts
        );
    }

    #[test]
    fn wave90_x64_peep_load_extend_dead_reg_alumem_cmpmem_and_sink_retarget() {
        use super::super::mir::{R10, RAX, RBX, RDI, RSI};
        let rax = X64Reg::phys(RAX);
        let rbx = X64Reg::phys(RBX);
        let rdi = X64Reg::phys(super::super::mir::RDI);
        let rsi = X64Reg::phys(RSI);
        let r10 = X64Reg::phys(R10);

        // 1. Dead-reg `Load(U16) + Extend(S16)` -> `Load(S16)`, `Load(U64) + Alu` -> `AluMem`, `Load(U64) + Cmp` -> `CmpMem`!
        let mut mf = make_func(vec![X64Block::test_new(vec![
                X64Inst::Load { dst: r10, size: X64MemSize::U16, mem: X64Mem::BaseDisp { base: rbx, disp: 0 } },
                X64Inst::Extend { dst: rax, dst_64: true, src_bits: 16, signed: true, src: r10 },
                X64Inst::Load { dst: r10, size: X64MemSize::U64, mem: X64Mem::BaseDisp { base: rbx, disp: 8 } },
                X64Inst::Alu { dst: rax, is64: true, op: X64AluOp::Add, lhs: rax, rhs: r10 },
                X64Inst::Load { dst: r10, size: X64MemSize::U64, mem: X64Mem::BaseDisp { base: rbx, disp: 16 } },
                X64Inst::Cmp { is64: true, lhs: rax, rhs: r10 },
                X64Inst::SetCc { dst: rax, cc: X64Cc::E },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ])]);
        run(&mut mf);
        let ins = &mf.blocks[0].insts;
        assert!(
            ins.iter().any(|i| matches!(i, X64Inst::Load { dst, size: X64MemSize::S16, .. } if *dst == rax)),
            "Load(U16)+Extend(S16) must fuse into Load(S16): {ins:?}"
        );
        assert!(
            ins.iter().any(|i| matches!(i, X64Inst::AluMem { dst, op: X64AluOp::Add, .. } if *dst == rax)),
            "dead-reg Load(r10)+Add must fold into AluMem: {ins:?}"
        );
        assert!(
            ins.iter().any(|i| matches!(i, X64Inst::CmpMem { lhs, .. } if *lhs == rax)),
            "dead-reg Load(r10)+Cmp must fold into CmpMem: {ins:?}"
        );

        // 2. Sink-and-retarget across `RDI`-reader before Call:
        //    `lea r10, [rdi + 8]; mov rsi, [rdi]; mov rdi, r10; call` -> ZERO `Mov`s!
        let mut mf2 = make_func(vec![X64Block::test_new(vec![
                X64Inst::Lea { dst: r10, mem: X64Mem::BaseDisp { base: rdi, disp: 8 } },
                X64Inst::Load { dst: rsi, size: X64MemSize::U64, mem: X64Mem::BaseDisp { base: rdi, disp: 0 } },
                X64Inst::Mov { dst: rdi, src: r10, class: X64RegClass::Gpr },
                X64Inst::Call {
                    target: X64CallTarget::Direct(1),
                    arg_gpr_mask: (1 << RDI) | (1 << RSI),
                    arg_xmm_mask: 0,
                    ret_gpr_mask: 1 << RAX,
                    ret_xmm_mask: 0,
                    clobber_gpr: CALLER_SAVED_GPR_MASK,
                    clobber_xmm: CALLER_SAVED_XMM_MASK,
                    lpad: None,
                    lpad_catch: false,
                },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ])]);
        run(&mut mf2);
        let ins2 = &mf2.blocks[0].insts;
        assert!(
            !ins2.iter().any(|i| matches!(i, X64Inst::Mov { .. })),
            "x64 sink-and-retarget must eliminate mov rdi, r10 across Load(rsi, [rdi]): {ins2:?}"
        );
    }

    #[test]
    fn wave92_x64_diamond_spill_and_copy_intersection_and_dead_slot_load() {
        use super::super::mir::{R10, R12, RAX, RBX, RSI};
        let rax = X64Reg::phys(RAX);
        let rbx = X64Reg::phys(RBX);
        let r12 = X64Reg::phys(R12);
        let rdi = X64Reg::phys(super::super::mir::RDI);
        let rsi = X64Reg::phys(RSI);
        let r10 = X64Reg::phys(R10);

        // Diamond `b0 -> {b1, b2} -> b3`:
        // - `b0` spills `rbx` to `Spill(0)` and copies `r12 = rbx`.
        // - `b1` and `b2` touch only `rsi` (neither clobbers `rbx`, `r12`, or `Spill(0)`).
        // - `b3` reloads `Spill(0)` into `rax`, has a dead `Load(Slot)` into `r10`, and adds `r12 + rsi`.
        let mut mf = make_func(vec![
            X64Block {
                insts: vec![
                    X64Inst::Store { src: rbx, size: X64MemSize::U64, mem: X64Mem::Spill { off: 0 } },
                    X64Inst::Mov { dst: r12, src: rbx, class: X64RegClass::Gpr },
                    X64Inst::Test { is64: true, lhs: rdi, rhs: rdi },
                    X64Inst::Jcc { cc: X64Cc::E, target: 2 },
                ],
                succs: vec![1, 2],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block {
                insts: vec![
                    X64Inst::MovImm { dst: rsi, is64: true, val: 1 },
                    X64Inst::Jmp(3),
                ],
                succs: vec![3],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block {
                insts: vec![
                    X64Inst::MovImm { dst: rsi, is64: true, val: 2 },
                    X64Inst::Jmp(3),
                ],
                succs: vec![3],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block::test_new(vec![
                    X64Inst::Load { dst: rax, size: X64MemSize::U64, mem: X64Mem::Spill { off: 0 } },
                    X64Inst::Load { dst: r10, size: X64MemSize::U64, mem: X64Mem::Slot { slot: crate::ir::SlotId(0), disp: 0 } },
                    X64Inst::Alu { dst: rax, is64: true, op: X64AluOp::Add, lhs: rax, rhs: rsi },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ]),
        ]);
        run(&mut mf);
        let merge = &mf.blocks[3].insts;
        assert!(
            !merge.iter().any(|i| matches!(i, X64Inst::Load { .. })),
            "x64 diamond merge must eliminate both cached Spill load and dead Slot load: {merge:?}"
        );
    }

    #[test]
    fn wave95_x64_shift_cl_eliminates_redundant_mask() {
        use super::super::mir::{RAX, RCX, RSI};
        let rax = X64Reg::phys(RAX);
        let rcx = X64Reg::phys(RCX);
        let rdi = X64Reg::phys(super::super::mir::RDI);
        let rsi = X64Reg::phys(RSI);

        // 1. Direct `and ecx, 0x1f; shl eax, cl; ret` -> `and` deleted (`rcx` & flags dead after `shl`).
        let mut mf1 = make_func(vec![X64Block::test_new(vec![
                X64Inst::AluImm { dst: rcx, is64: false, op: X64AluOp::And, lhs: rcx, imm: 0x1f },
                X64Inst::ShiftCl { dst: rax, is64: false, op: X64ShiftOp::Shl, lhs: rax },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ])]);
        run(&mut mf1);
        assert!(
            !mf1.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::AluImm { op: X64AluOp::And, .. })),
            "redundant `and ecx, 0x1f` before 32-bit ShiftCl must be deleted: {:?}",
            mf1.blocks[0].insts
        );

        // 2. 64-bit `and rsi, 0x3f; mov rcx, rsi; shl rdi, cl; mov rax, rdi; ret` -> `and` deleted!
        let mut mf2 = make_func(vec![X64Block::test_new(vec![
                X64Inst::AluImm { dst: rsi, is64: true, op: X64AluOp::And, lhs: rsi, imm: 0x3f },
                X64Inst::Mov { dst: rcx, src: rsi, class: X64RegClass::Gpr },
                X64Inst::ShiftCl { dst: rdi, is64: true, op: X64ShiftOp::Shl, lhs: rdi },
                X64Inst::Mov { dst: rax, src: rdi, class: X64RegClass::Gpr },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ])]);
        run(&mut mf2);
        assert!(
            !mf2.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::AluImm { op: X64AluOp::And, .. })),
            "redundant `and rsi, 0x3f` before 64-bit ShiftCl must be deleted: {:?}",
            mf2.blocks[0].insts
        );

        // 3. Safety: 32-bit mask `0x1f` before 64-bit `ShiftCl` MUST be preserved!
        let mut mf3 = make_func(vec![X64Block::test_new(vec![
                X64Inst::AluImm { dst: rcx, is64: true, op: X64AluOp::And, lhs: rcx, imm: 0x1f },
                X64Inst::ShiftCl { dst: rax, is64: true, op: X64ShiftOp::Shl, lhs: rax },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ])]);
        run(&mut mf3);
        assert!(
            mf3.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::AluImm { op: X64AluOp::And, imm: 0x1f, .. })),
            "0x1f mask before 64-bit ShiftCl is NOT redundant and must stay: {:?}",
            mf3.blocks[0].insts
        );
    }

    #[test]
    fn wave96_x64_shrink_wrap_cold_sink_and_dead_cmov() {
        use super::super::mir::{R12, RAX, RBX, RDI, RSI};
        let (rax, rdi, rsi, rbx, r12) = (
            X64Reg::phys(RAX),
            X64Reg::phys(RDI),
            X64Reg::phys(RSI),
            X64Reg::phys(RBX),
            X64Reg::phys(R12),
        );

        // 1. Entry shrink-wrapping on x86_64: `mov rbx, rdi; test rsi, rsi; je fast_bb` ->
        //    `mov rbx, rdi` sinks into `main_bb`, `ret_bb` tail-dups into `fast_bb`, and `emit_fn` emits
        //    `test rsi, rsi; je` BEFORE `push rbp` (`0x55`)!
        let mut mf = make_func(vec![
            X64Block {
                insts: vec![
                    X64Inst::Mov { dst: rbx, src: rdi, class: X64RegClass::Gpr },
                    X64Inst::Test { is64: true, lhs: rsi, rhs: rsi },
                    X64Inst::Jcc { cc: X64Cc::E, target: 2 },
                    X64Inst::Jmp(1),
                ],
                succs: vec![1, 2],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block {
                insts: vec![
                    X64Inst::Alu { dst: rbx, is64: true, op: X64AluOp::Add, lhs: rbx, rhs: rsi },
                    X64Inst::Mov { dst: r12, src: rbx, class: X64RegClass::Gpr },
                    X64Inst::Jmp(3),
                ],
                succs: vec![3],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block {
                insts: vec![
                    X64Inst::MovImm { dst: r12, is64: true, val: 777 },
                    X64Inst::Jmp(3),
                ],
                succs: vec![3],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block::test_new(vec![
                    X64Inst::Mov { dst: rax, src: r12, class: X64RegClass::Gpr },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ]),
        ]);
        mf.frameless = false;
        mf.has_fp = true;
        mf.saved_gpr_mask = 0b11; // rbx, r12
        mf.frame_bytes = 16;
        run(&mut mf);
        assert!(
            !mf.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::Mov { dst, .. } if *dst == rbx)),
            "x64 shrink-wrap prep must sink `mov rbx, rdi` out of bb0: {:?}",
            mf.blocks[0].insts
        );
        let compiled = super::super::emit::emit_fn(&mf).expect("emit x64 shrink-wrapped fn");
        assert_ne!(
            compiled.bytes[0], 0x55,
            "x64 shrink-wrapped entry must NOT start with `push rbp` (0x55): {:02x?}",
            &compiled.bytes[..compiled.bytes.len().min(16)]
        );

        // 2. Dead 64-bit `CMov(cc); Jcc(cc, cold)` + Cold-block out-of-line sinking on x86_64!
        let mut mf2 = make_func(vec![
            X64Block {
                insts: vec![
                    X64Inst::AluImm { dst: rdi, is64: true, op: X64AluOp::Sub, lhs: rdi, imm: 64 },
                    X64Inst::CMov { dst: rdi, is64: true, cc: X64Cc::B, fval: rdi, tval: rsi },
                    X64Inst::Jcc { cc: X64Cc::B, target: 1 },
                    X64Inst::Jmp(2),
                ],
                succs: vec![1, 2],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block {
                insts: vec![
                    X64Inst::MovImm { dst: rax, is64: true, val: 0 },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: true,
            },
            X64Block::test_new(vec![
                    X64Inst::Mov { dst: rax, src: rdi, class: X64RegClass::Gpr },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ]),
        ]);
        run(&mut mf2);
        assert!(
            !mf2.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::CMov { .. })),
            "dead 64-bit CMov before Jcc(B) must be deleted: {:?}",
            mf2.blocks[0].insts
        );
        assert!(
            !mf2.blocks[1].is_cold && mf2.blocks[2].is_cold,
            "x64 Pass 3.5 must sink cold block after hot blocks!"
        );
    }

    #[test]
    fn wave111_x64_loop_latch_tail_dup_and_hot_backedge_inversion() {
        let rax = X64Reg::phys(RAX);
        let rcx = X64Reg::phys(RCX);
        let rdx = X64Reg::phys(RDX);
        let rdi = X64Reg::phys(super::super::mir::RDI);
        // Loop header (b0, depth=1) -> arms b1 & b2 (depth=1) -> tiny merge latch b3 (depth=1) ending
        // `cmp rcx, rdi; jae b4(exit); jmp b0(hdr)` where exit b4 is NOT immediately after b1/b2!
        let mut mf = make_func(vec![
            X64Block {
                insts: vec![
                    X64Inst::CmpImm { is64: true, lhs: rdx, imm: 0 },
                    X64Inst::Jcc { cc: X64Cc::E, target: 1 },
                    X64Inst::Jmp(2),
                ],
                succs: vec![1, 2],
                loop_depth: 1,
                is_cold: false,
            },
            X64Block {
                insts: vec![
                    X64Inst::AluImm { dst: rax, is64: true, op: X64AluOp::Add, lhs: rax, imm: 17 },
                    X64Inst::Jmp(3),
                ],
                succs: vec![3],
                loop_depth: 1,
                is_cold: false,
            },
            X64Block {
                insts: vec![
                    X64Inst::AluImm { dst: rax, is64: true, op: X64AluOp::Xor, lhs: rax, imm: 0x55 },
                    X64Inst::Jmp(3),
                ],
                succs: vec![3],
                loop_depth: 1,
                is_cold: false,
            },
            X64Block {
                insts: vec![
                    X64Inst::AluImm { dst: rcx, is64: true, op: X64AluOp::Add, lhs: rcx, imm: 1 },
                    X64Inst::Cmp { is64: true, lhs: rcx, rhs: rdi },
                    X64Inst::Jcc { cc: X64Cc::Ae, target: 4 },
                    X64Inst::Jmp(0),
                ],
                succs: vec![4, 0],
                loop_depth: 1,
                is_cold: false,
            },
            X64Block::test_new(vec![X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 }]),
        ]);
        run(&mut mf);
        // Pass 2.6 must tail-duplicate latch b3 into BOTH arms b1 & b2 and clear dead b3!
        assert!(mf.blocks[3].insts.is_empty(), "tail-duplicated merge latch b3 must become dead: {:?}", mf.blocks[3].insts);
        // Pass 4 must invert b1's `Jcc(Ae, 4); Jmp(0)` -> `Jcc(B, 0); Jmp(4)` (1 taken branch/iter!),
        // and b2 (right before exit b4) must invert to `Jcc(B, 0)` with fallthrough to b4!
        assert!(
            matches!(
                mf.blocks[1].insts.as_slice(),
                [.., X64Inst::Jcc { cc: X64Cc::B, target: 0 }, X64Inst::Jmp(4)]
            ),
            "arm b1 must invert to hot taken backedge Jcc(B, 0); Jmp(4): {:?}",
            mf.blocks[1].insts
        );
        assert!(
            matches!(mf.blocks[2].insts.last(), Some(X64Inst::Jcc { cc: X64Cc::B, target: 0 })),
            "arm b2 before exit b4 must invert to single Jcc(B, 0) fallthrough: {:?}",
            mf.blocks[2].insts
        );
    }

    #[test]
    fn wave125_x64_swisstable_preheader_latch_placement_and_no_inloop_nop() {
        use super::super::mir::{R8, R9, RAX, RBX, RCX, RDI, RDX, RSI};
        let (rax, rbx, rcx, rdi, rdx, rsi, r8, r9) = (
            X64Reg::phys(RAX),
            X64Reg::phys(RBX),
            X64Reg::phys(RCX),
            X64Reg::phys(RDI),
            X64Reg::phys(RDX),
            X64Reg::phys(RSI),
            X64Reg::phys(R8),
            X64Reg::phys(R9),
        );
        // Outer loop (`b1`, depth 1) + inner probe loop (`b2`, depth 2) with hit (`b3`) and miss/latch (`b4`)
        // duplicating the outer latch `cmp rax, r9; jne b1; jmp b5`.
        // Pass 3.6 + Pass 4 must merge `b3`'s identical latch tail into `b4`, place `[hit, latch]` right before
        // `hdr` (with `b0` jumping once to `hdr`), and invert `latch` to `je exit` falling straight through into `hdr`!
        let mut mf = make_func(vec![
            // b0: preheader (depth 0)
            X64Block {
                insts: vec![X64Inst::MovImm { dst: rcx, is64: true, val: 0 }, X64Inst::Jmp(1)],
                succs: vec![1],
                loop_depth: 0,
                is_cold: false,
            },
            // b1: outer loop header (depth 1), falls into inner loop b2
            X64Block {
                insts: vec![
                    X64Inst::Load { dst: rsi, size: X64MemSize::U64, mem: X64Mem::BaseDisp { base: rax, disp: 0 } },
                    X64Inst::Lea { dst: rax, mem: X64Mem::BaseDisp { base: rax, disp: 8 } },
                    X64Inst::Alu { dst: rbx, is64: true, op: X64AluOp::And, lhs: rsi, rhs: r8 },
                    X64Inst::Jmp(2),
                ],
                succs: vec![2],
                loop_depth: 1,
                is_cold: false,
            },
            // b2: inner probe loop (depth 2)
            X64Block {
                insts: vec![
                    X64Inst::Load {
                        dst: rdx,
                        size: X64MemSize::U8,
                        mem: X64Mem::Sib { base: rdi, idx: rbx, scale: 1, disp: 0 },
                    },
                    X64Inst::CmpImm { is64: false, lhs: rdx, imm: 0 },
                    X64Inst::Jcc { cc: X64Cc::E, target: 3 },
                    X64Inst::CmpImm { is64: false, lhs: rdx, imm: 255 },
                    X64Inst::Jcc { cc: X64Cc::E, target: 4 },
                    X64Inst::Lea { dst: rbx, mem: X64Mem::BaseDisp { base: rbx, disp: 1 } },
                    X64Inst::Alu { dst: rbx, is64: true, op: X64AluOp::And, lhs: rbx, rhs: r8 },
                    X64Inst::Jmp(2),
                ],
                succs: vec![3, 4, 2],
                loop_depth: 2,
                is_cold: false,
            },
            // b3: hit (depth 1), shares identical outer-latch suffix with b4
            X64Block {
                insts: vec![
                    X64Inst::Lea { dst: rcx, mem: X64Mem::Sib { base: rcx, idx: rbx, scale: 1, disp: 1 } },
                    X64Inst::Cmp { is64: true, lhs: rax, rhs: r9 },
                    X64Inst::Jcc { cc: X64Cc::Ne, target: 1 },
                    X64Inst::Jmp(5),
                ],
                succs: vec![1, 5],
                loop_depth: 1,
                is_cold: false,
            },
            // b4: miss/outer latch (depth 1)
            X64Block {
                insts: vec![
                    X64Inst::Cmp { is64: true, lhs: rax, rhs: r9 },
                    X64Inst::Jcc { cc: X64Cc::Ne, target: 1 },
                    X64Inst::Jmp(5),
                ],
                succs: vec![1, 5],
                loop_depth: 1,
                is_cold: false,
            },
            // b5: exit (depth 0)
            X64Block::test_new(vec![
                    X64Inst::Mov { dst: rax, src: rcx, class: X64RegClass::Gpr },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ]),
        ]);
        mf.has_fp = true;
        mf.saved_gpr_mask = 0b00001; // bit 0 = RBX (written in b1/b2)
        run(&mut mf);
        // After Pass 3.6 + Pass 4:
        // - b0 jumps to b3 (hdr)
        // - b1 (hit) is just `lea rcx, [rcx + rbx + 1]` falling through into b2 (latch)
        // - b2 (latch) is `cmp rax, r9; je b5` falling straight through into b3 (hdr) — 0 taken backedge branch!
        assert_eq!(mf.blocks[1].insts.len(), 1, "hit block must drop duplicate latch tail and fall into latch: {:?}", mf.blocks[1].insts);
        assert!(
            matches!(mf.blocks[2].insts.as_slice(), [X64Inst::Cmp { .. }, X64Inst::Jcc { cc: X64Cc::E, target: 5 }]),
            "outer latch before hdr must invert to single not-taken `je exit` fallthrough: {:?}",
            mf.blocks[2].insts
        );
        // Verify emitted code is valid and has zero `check` violations!
        assert_eq!(super::super::check::lost_flags(&mf), None);
        let code = super::super::emit::emit_fn(&mf).expect("emit preheader latch layout");
        assert!(!code.bytes.is_empty());
    }
}
