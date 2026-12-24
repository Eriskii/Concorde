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
            | X64Inst::AdcSbb { .. }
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
        if inst.is_terminator()
            || matches!(
                inst,
                X64Inst::Alu { .. }
                    | X64Inst::AluImm { .. }
                    | X64Inst::AluMem { .. }
                    | X64Inst::Cmp { .. }
                    | X64Inst::CmpImm { .. }
                    | X64Inst::CmpMem { .. }
                    | X64Inst::CmpMemImm { .. }
                    | X64Inst::Test { .. }
                    | X64Inst::TestImm { .. }
                    | X64Inst::UComi { .. }
                    | X64Inst::Call { .. }
            )
        {
            return false;
        }
    }
    false
}

/// Whether everything that reads the flags as they are before `rest` asks for a condition `ok` accepts.
fn flag_readers_all(rest: &[X64Inst], ok: impl Fn(X64Cc) -> bool) -> bool {
    for (i, inst) in rest.iter().enumerate() {
        if reads_flags(inst) {
            if !consumed_cc(inst).is_some_and(&ok) {
                return false;
            }
        } else if !flags_read(&rest[i..]) {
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

/// Returns the `X64Cc` consumed by `inst` if it is a single flag-consumer (`Jcc`/`SetCc`/`CMov`).
#[inline]
fn consumed_cc(inst: &X64Inst) -> Option<X64Cc> {
    match *inst {
        X64Inst::Jcc { cc, .. } | X64Inst::SetCc { cc, .. } | X64Inst::CMov { cc, .. } => Some(cc),
        _ => None,
    }
}

/// Invalidate cached GPR/XMM state for all registers defined or clobbered by `inst`.
fn invalidate_state(
    inst: &X64Inst,
    const_gprs: &mut [Option<(u64, bool)>; 16],
    zext32_gprs: &mut u16,
    spill_cache: &mut FxMap<i32, (X64Reg, X64MemSize)>,
) {
    let scratch = inst.scratch_use();
    let mut gpr_mask = inst.clobber_gpr_mask() | (scratch.0 as u16) << SCRATCH_GPR;
    let mut xmm_mask = inst.clobber_xmm_mask() | (scratch.1 as u16) << SCRATCH_XMM;

    let is_xmm_def = matches!(
        inst,
        X64Inst::Mov { class: X64RegClass::Xmm, .. }
            | X64Inst::FltBin { .. }
            | X64Inst::FltUn { .. }
            | X64Inst::IntToFlt { .. }
            | X64Inst::FpCvt { .. }
            | X64Inst::MovGprXmm { to_xmm: true, .. }
            | X64Inst::Load { size: X64MemSize::F32 | X64MemSize::F64 | X64MemSize::V128, .. }
            | X64Inst::VecConst { .. }
            | X64Inst::VecSplat { .. }
            | X64Inst::VecBin { .. }
            | X64Inst::VecUn { .. }
            | X64Inst::VecBsl { .. }
            | X64Inst::VecBlendv { .. }
            | X64Inst::VecExtract { elem: crate::ir::VecElem::F32 | crate::ir::VecElem::F64, .. }
            | X64Inst::VecInsert { .. }
            | X64Inst::VecReduceAdd { elem: crate::ir::VecElem::F32 | crate::ir::VecElem::F64, .. }
    );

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

    *zext32_gprs &= !gpr_mask;
    for r in 0..16u8 {
        if (gpr_mask & (1 << r)) != 0 {
            const_gprs[r as usize] = None;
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

/// True if `inst` produces a GPR result guaranteed to have upper 32 bits (`63..32`) all zero.
#[inline]
fn inst_defines_zext32(inst: &X64Inst) -> Option<u8> {
    match *inst {
        X64Inst::MovImm { dst, is64, val } if dst.is_phys() && (!is64 || val <= u32::MAX as u64) => {
            Some(dst.phys_num())
        }
        X64Inst::Alu { dst, is64: false, .. }
        | X64Inst::AluImm { dst, is64: false, .. }
        | X64Inst::AluMem { dst, is64: false, .. }
        | X64Inst::Imul { dst, is64: false, .. }
        | X64Inst::ImulImm { dst, is64: false, .. }
        | X64Inst::ShiftImm { dst, is64: false, .. }
        | X64Inst::ShiftCl { dst, is64: false, .. }
        | X64Inst::Unary { dst, is64: false, .. }
        | X64Inst::AdcSbb { dst, is64: false, .. }
        | X64Inst::CMov { dst, is64: false, .. }
        | X64Inst::SetCc { dst, .. }
        | X64Inst::SetFcc { dst, .. }
        | X64Inst::Extend { dst, signed: false, .. }
        | X64Inst::Load { dst, size: X64MemSize::U8 | X64MemSize::U16 | X64MemSize::U32, .. }
        | X64Inst::MovGprXmm { dst, is64: false, to_xmm: false, .. }
        | X64Inst::AtomicCas { dst_ok: dst, .. }
            if dst.is_phys() =>
        {
            Some(dst.phys_num())
        }
        X64Inst::AluImm { dst, is64: true, op: X64AluOp::And, imm, .. } if dst.is_phys() && imm >= 0 => {
            Some(dst.phys_num())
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
            | X64Inst::MovGprXmm { .. }
            | X64Inst::FltBin { .. }
            | X64Inst::FltUn { .. }
            | X64Inst::FpCvt { .. }
            | X64Inst::VecConst { .. }
            | X64Inst::VecSplat { .. }
            | X64Inst::VecBin { .. }
            | X64Inst::VecUn { .. }
            | X64Inst::VecBsl { .. }
            | X64Inst::VecBlendv { .. }
            | X64Inst::VecExtract { .. }
            | X64Inst::VecInsert { .. }
            | X64Inst::GlobalAddr { .. }
    ) || matches!(inst, X64Inst::MovImm { val, .. } if *val != 0)
}

/// True if `inst` reads or writes physical GPR `r` (either explicitly or via implicit clobbers).
fn inst_touches_gpr(inst: &X64Inst, r: u8) -> bool {
    if (inst.clobber_gpr_mask() & (1u16 << r)) != 0 || (r == SCRATCH_GPR && inst.scratch_use().0) {
        return true;
    }
    let mut hit = false;
    let target = X64Reg::phys(r);
    inst.for_each_use(|u| {
        if u == target {
            hit = true;
        }
    });
    inst.for_each_def(|d| {
        if d == target {
            hit = true;
        }
    });
    hit
}

/// Sinks a matching `AluImm(Sub|Add|And|Or|Xor, r, imm)` past flag-preserving independent instructions immediately
/// before `Test(r, r); Jcc(E|Ne, target)` and deletes `Test(r, r)` to unlock macro-fused `sub r, N; jne loop`!
fn fuse_sink_sub_jcc(insts: &mut Vec<X64Inst>) {
    let n = insts.len();
    if n < 3 {
        return;
    }
    let test_idx = if n >= 3
        && matches!(insts[n - 1], X64Inst::Jmp(_) | X64Inst::Ret { .. })
        && matches!(insts[n - 2], X64Inst::Jcc { cc: X64Cc::E | X64Cc::Ne, .. })
        && matches!(insts[n - 3], X64Inst::Test { lhs, rhs, .. } if lhs == rhs && lhs.is_phys())
    {
        n - 3
    } else if matches!(insts[n - 1], X64Inst::Jcc { cc: X64Cc::E | X64Cc::Ne, .. })
        && matches!(insts[n - 2], X64Inst::Test { lhs, rhs, .. } if lhs == rhs && lhs.is_phys())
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
    for k in (lo..test_idx).rev() {
        match insts[k] {
            X64Inst::AluImm { dst, is64: a64, op, lhs: al, .. }
                if dst == lhs && al == lhs && a64 == is64 && alu_flags_cover_cc(op, cc) =>
            {
                cand = Some(k);
                break;
            }
            _ => {
                if !preserves_flags(&insts[k]) || inst_touches_gpr(&insts[k], r) {
                    break;
                }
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
    matches!(
        inst,
        X64Inst::Mov { class: X64RegClass::Xmm, .. }
            | X64Inst::FltBin { .. }
            | X64Inst::FltUn { .. }
            | X64Inst::IntToFlt { .. }
            | X64Inst::FpCvt { .. }
            | X64Inst::MovGprXmm { to_xmm: true, .. }
            | X64Inst::Load { size: X64MemSize::F32 | X64MemSize::F64 | X64MemSize::V128, .. }
            | X64Inst::VecConst { .. }
            | X64Inst::VecSplat { .. }
            | X64Inst::VecBin { .. }
            | X64Inst::VecUn { .. }
            | X64Inst::VecBsl { .. }
            | X64Inst::VecBlendv { .. }
            | X64Inst::VecExtract { elem: crate::ir::VecElem::F32 | crate::ir::VecElem::F64, .. }
            | X64Inst::VecInsert { .. }
            | X64Inst::VecReduceAdd { elem: crate::ir::VecElem::F32 | crate::ir::VecElem::F64, .. }
    )
}

#[inline]
fn x64_gpr_def_mask(inst: &X64Inst) -> u16 {
    let mut mask = inst.clobber_gpr_mask() | (inst.scratch_use().0 as u16) << SCRATCH_GPR;
    if let X64Inst::Call { ret_gpr_mask, .. } = *inst {
        mask |= ret_gpr_mask;
    } else if !x64_is_xmm_def(inst) {
        inst.for_each_def(|d| {
            if d.is_phys() && d.phys_num() < 16 {
                mask |= 1u16 << d.phys_num();
            }
        });
    }
    mask
}

/// Computes the exact set of physical GPRs read by `inst` (explicit operands + implicit fixed regs).
#[inline]
fn x64_gpr_use_mask(inst: &X64Inst) -> u16 {
    let mut mask = 0u16;
    let is_xmm_only_uses = matches!(
        inst,
        X64Inst::Mov { class: X64RegClass::Xmm, .. }
            | X64Inst::FltBin { .. }
            | X64Inst::FltUn { .. }
            | X64Inst::UComi { .. }
            | X64Inst::FltToInt { .. }
            | X64Inst::FpCvt { .. }
            | X64Inst::MovGprXmm { to_xmm: false, .. }
            | X64Inst::VecBin { .. }
            | X64Inst::VecUn { .. }
            | X64Inst::VecBsl { .. }
            | X64Inst::VecBlendv { .. }
            | X64Inst::VecExtract { .. }
            | X64Inst::VecReduceAdd { .. }
    );
    match inst {
        X64Inst::Store { src, size, mem } => {
            if size.class() == X64RegClass::Gpr && src.is_phys() && src.phys_num() < 16 {
                mask |= 1u16 << src.phys_num();
            }
            match *mem {
                X64Mem::BaseDisp { base, .. } => {
                    if base.is_phys() && base.phys_num() < 16 {
                        mask |= 1u16 << base.phys_num();
                    }
                }
                X64Mem::Sib { base, idx, .. } => {
                    if base.is_phys() && base.phys_num() < 16 {
                        mask |= 1u16 << base.phys_num();
                    }
                    if idx.is_phys() && idx.phys_num() < 16 {
                        mask |= 1u16 << idx.phys_num();
                    }
                }
                _ => {}
            }
        }
        X64Inst::VecSplat { elem, src, .. } => {
            if !matches!(elem, crate::ir::VecElem::F32 | crate::ir::VecElem::F64)
                && src.is_phys()
                && src.phys_num() < 16
            {
                mask |= 1u16 << src.phys_num();
            }
        }
        X64Inst::VecInsert { elem, val, .. } => {
            if !matches!(elem, crate::ir::VecElem::F32 | crate::ir::VecElem::F64)
                && val.is_phys()
                && val.phys_num() < 16
            {
                mask |= 1u16 << val.phys_num();
            }
        }
        X64Inst::Call { target, arg_gpr_mask, .. } | X64Inst::TailCall { target, arg_gpr_mask, .. } => {
            mask |= *arg_gpr_mask;
            if let X64CallTarget::Indirect(r) = *target
                && r.is_phys()
                && r.phys_num() < 16
            {
                mask |= 1u16 << r.phys_num();
            }
        }
        X64Inst::Ret { ret_gpr_mask, .. } => {
            mask |= *ret_gpr_mask;
        }
        _ if !is_xmm_only_uses => {
            inst.for_each_use(|u| {
                if u.is_phys() && u.phys_num() < 16 {
                    mask |= 1u16 << u.phys_num();
                }
            });
        }
        _ => {}
    }
    mask
}

/// Computes exact cross-block live-in physical GPR bitmasks (`bits 0..=15`) for `X64Func`.
fn compute_live_in_gpr_x64(mf: &X64Func) -> Vec<u16> {
    let nb = mf.blocks.len();
    let mut live_in = vec![0u16; nb];
    if nb == 0 {
        return live_in;
    }
    let get_live = |live: &[u16], t: u32| -> u16 { live.get(t as usize).copied().unwrap_or(0xFFFF) };
    for _iter in 0..32 {
        let mut changed = false;
        for bi in (0..nb).rev() {
            let blk = &mf.blocks[bi];
            let insts = &blk.insts;
            let mut live: u16 = match insts.last() {
                Some(X64Inst::Ret { .. } | X64Inst::TailCall { .. } | X64Inst::Jmp(_) | X64Inst::JmpTable { .. } | X64Inst::Trap) => 0,
                _ => {
                    let mut m = if bi + 1 < nb { live_in[bi + 1] } else { 0xFFFF };
                    for &s in &blk.succs {
                        m |= get_live(&live_in, s);
                    }
                    m
                }
            };
            for i in (0..insts.len()).rev() {
                match &insts[i] {
                    X64Inst::Nop => continue,
                    X64Inst::ParCopy(_) => {
                        live = 0xFFFF;
                        continue;
                    }
                    X64Inst::Ret { ret_gpr_mask, .. } => {
                        live = *ret_gpr_mask;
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
                        live = m;
                        continue;
                    }
                    X64Inst::Trap => {
                        live = 0;
                        continue;
                    }
                    X64Inst::Jmp(t) => {
                        live = get_live(&live_in, *t);
                        continue;
                    }
                    X64Inst::Jcc { target, .. } | X64Inst::JmpFcc { target, .. } => {
                        live |= get_live(&live_in, *target);
                        continue;
                    }
                    X64Inst::JmpTable { idx, targets } => {
                        let mut m = 0u16;
                        for &t in targets {
                            m |= get_live(&live_in, t);
                        }
                        if idx.is_phys() && idx.phys_num() < 16 {
                            m |= 1u16 << idx.phys_num();
                        }
                        live = m;
                        continue;
                    }
                    X64Inst::Call { target, arg_gpr_mask, lpad, .. } => {
                        let lp_live = lpad.map_or(0, |lp| get_live(&live_in, lp) & CALLEE_SAVED_GPR_MASK);
                        live = ((live | lp_live) & !insts[i].clobber_gpr_mask()) | *arg_gpr_mask;
                        if let X64CallTarget::Indirect(r) = *target
                            && r.is_phys()
                            && r.phys_num() < 16
                        {
                            live |= 1u16 << r.phys_num();
                        }
                        continue;
                    }
                    _ => {}
                }
                live &= !x64_gpr_def_mask(&insts[i]);
                live |= x64_gpr_use_mask(&insts[i]);
            }
            if live != live_in[bi] {
                live_in[bi] = live;
                changed = true;
            }
        }
        if !changed {
            return live_in;
        }
    }
    live_in.fill(0xFFFF);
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
        X64Inst::Lea { mem, .. } | X64Inst::Load { mem, .. } | X64Inst::AluMem { mem, .. } => sub_mem(mem),
        X64Inst::Store { src, size, mem } => {
            sub_mem(mem);
            if size.class() == X64RegClass::Gpr {
                sub(src);
            }
        }
        X64Inst::Alu { rhs, .. }
        | X64Inst::Imul { rhs, .. }
        | X64Inst::MulHi { rhs, .. }
        | X64Inst::DivMod { rhs, .. }
        | X64Inst::AdcSbb { rhs, .. } => sub(rhs),
        X64Inst::ImulImm { src, .. }
        | X64Inst::Extend { src, .. }
        | X64Inst::IntToFlt { src, .. }
        | X64Inst::CmpImm { lhs: src, .. }
        | X64Inst::TestImm { lhs: src, .. }
        | X64Inst::CMov { tval: src, .. }
        | X64Inst::AtomicLoad { ptr: src, .. }
        | X64Inst::JmpTable { idx: src, .. } => sub(src),
        X64Inst::Unary { op, src, .. }
            if matches!(op, X64UnaryOp::Lzcnt | X64UnaryOp::Tzcnt | X64UnaryOp::BitRev) =>
        {
            sub(src)
        }
        X64Inst::MovGprXmm { src, to_xmm: true, .. } => sub(src),
        X64Inst::CmpMem { lhs, mem, .. } => {
            sub(lhs);
            sub_mem(mem);
        }
        X64Inst::CmpMemImm { mem, .. } => sub_mem(mem),
        X64Inst::Cmp { lhs, rhs, .. }
        | X64Inst::Test { lhs, rhs, .. }
        | X64Inst::MemCpy { dst: lhs, src: rhs, .. }
        | X64Inst::AtomicStore { ptr: lhs, val: rhs, .. }
        | X64Inst::AtomicRmw { ptr: lhs, val: rhs, .. }
        | X64Inst::AtomicCas { ptr: lhs, desired: rhs, .. } => {
            sub(lhs);
            sub(rhs);
        }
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
        | X64Inst::ImulImm { dst, .. }
        | X64Inst::Extend { dst, .. }
        | X64Inst::SetCc { dst, .. }
        | X64Inst::SetFcc { dst, .. }
        | X64Inst::FltToInt { dst, .. } => Some(dst),
        X64Inst::Mov { dst, class: X64RegClass::Gpr, .. } => Some(dst),
        X64Inst::MovGprXmm { dst, to_xmm: false, .. } => Some(dst),
        X64Inst::Load { dst, size, .. } if size.class() == X64RegClass::Gpr => Some(dst),
        X64Inst::Unary { dst, op, .. }
            if matches!(op, X64UnaryOp::Lzcnt | X64UnaryOp::Tzcnt | X64UnaryOp::BitRev) =>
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

fn run_backward_mov_pass_x64(insts: &mut [X64Inst], bi: usize, live_in_gpr: &[u16], any_nop: &mut bool) {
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
                // Fuse `SetCc(d, set_cc); Test(d, d); Jcc(E|Ne, target)` (with `d` dead after `Jcc` & flags dead!) -> `Jcc(set_cc / set_cc.invert(), target)`!
                if i >= 2
                    && matches!(cc, X64Cc::E | X64Cc::Ne)
                    && let X64Inst::Test { lhs: r, rhs: r2, .. } = insts[i - 1]
                    && r == r2
                    && r.is_phys()
                    && (live_gpr & (1u16 << r.phys_num())) == 0
                    && let X64Inst::SetCc { dst, cc: set_cc } = insts[i - 2]
                    && dst == r
                    && !flags_read(&insts[i + 1..])
                {
                    let new_cc = if cc == X64Cc::Ne { set_cc } else { set_cc.invert() };
                    insts[i - 2] = X64Inst::Nop;
                    insts[i - 1] = X64Inst::Nop;
                    insts[i] = X64Inst::Jcc { cc: new_cc, target };
                    *any_nop = true;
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
            X64Inst::JmpTable { idx, targets } => {
                let mut m = 0u16;
                for &t in targets {
                    m |= get_live(t);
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
            | &X64Inst::Extend { dst, .. }
                if dst.is_phys() && dst.phys_num() != RSP && dst.phys_num() != RBP =>
            {
                let d = dst.phys_num();
                if (live_gpr & (1u16 << d)) == 0 {
                    insts[i] = X64Inst::Nop;
                    *any_nop = true;
                } else {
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
                    && s != SCRATCH_GPR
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
                                if let Some(dst_ref) = untied_gpr_dst_mut_x64(&mut insts[j])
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
                                }
                            } else if (dm & d_bit) == 0 && !between_uses_s {
                                // Sink-and-retarget flag-preserving untied producer across `d`-readers
                                // (e.g. `lea r10, [rdi+8]; mov rsi, [rdi]; mov rdi, r10` -> `mov rsi, [rdi]; lea rdi, [rdi+8]`)!
                                let is_sinkable_pure = matches!(
                                    insts[j],
                                    X64Inst::Lea { .. }
                                        | X64Inst::GlobalAddr { .. }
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

fn eliminate_redundant_moves_backward_only_x64(insts: &mut Vec<X64Inst>, bi: usize, live_in_gpr: &[u16]) {
    if insts.is_empty() {
        return;
    }
    let mut any_nop = false;
    run_backward_mov_pass_x64(insts, bi, live_in_gpr, &mut any_nop);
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
    init_copy: [u8; 16],
) -> ([u8; 16], bool) {
    let has_init = init_copy.iter().any(|&v| v != u8::MAX);
    if insts.is_empty() || (insts.len() < 2 && !has_init) {
        return (compute_exit_copy_x64(insts, init_copy), false);
    }

    let mut any_nop = false;

    // Pass B1: Cross-block backward dead-`Mov` deletion + untied producer retargeting BEFORE forward copy-prop
    // so forward copy-prop cannot extend `rS`'s live range past `mov rD, rS`!
    run_backward_mov_pass_x64(insts, bi, live_in_gpr, &mut any_nop);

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
            if d != RSP && d != RBP && d != SCRATCH_GPR && s != RSP && s != RBP && s != SCRATCH_GPR {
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
    run_backward_mov_pass_x64(insts, bi, live_in_gpr, &mut any_nop);

    if any_nop {
        insts.retain(|i| !matches!(i, X64Inst::Nop));
    }
    (compute_exit_copy_x64(insts, init_copy), used_inh)
}

/// Runs post-regalloc x86_64 peepholes on `mf`.
pub fn run(mf: &mut X64Func) {
    let nb_init = mf.blocks.len();
    let fwd_preds_p1 = compute_forward_preds_x64(mf);
    let mut exit_const_gprs: Vec<[Option<(u64, bool)>; 16]> = vec![[None; 16]; nb_init];
    let mut exit_zext32: Vec<u16> = vec![0; nb_init];
    let mut exit_spill_cache: Vec<FxMap<i32, (X64Reg, X64MemSize)>> = vec![FxMap::default(); nb_init];

    // ---- Pass 1: Local per-block cleanup, 3-op `Lea` folding, `zext32` elision, flag fusion & spill forwarding ----
    for bi in 0..nb_init {
        let blk = &mut mf.blocks[bi];
        let old = std::mem::take(&mut blk.insts);
        let n_old = old.len();
        let mut out: Vec<X64Inst> = Vec::with_capacity(n_old);
        let fp = fwd_preds_p1[bi];
        let (mut const_gprs, mut zext32_gprs, mut spill_cache) = if fp.len == 1 {
            let p = fp.preds[0] as usize;
            (exit_const_gprs[p], exit_zext32[p], exit_spill_cache[p].clone())
        } else if fp.len > 1 {
            let p0 = fp.preds[0] as usize;
            let mut cg = exit_const_gprs[p0];
            let mut zx = exit_zext32[p0];
            let mut sc = exit_spill_cache[p0].clone();
            for k in 1..fp.len as usize {
                let pk = fp.preds[k] as usize;
                zx &= exit_zext32[pk];
                for r in 0..16 {
                    if cg[r] != exit_const_gprs[pk][r] {
                        cg[r] = None;
                    }
                }
                let other_sc = &exit_spill_cache[pk];
                sc.retain(|off, val| other_sc.get(off) == Some(val));
            }
            (cg, zx, sc)
        } else {
            ([None; 16], 0u16, FxMap::default())
        };

        for idx in 0..n_old {
            let mut inst = old[idx].clone();
            let next_reads_flags = flags_read(&old[idx + 1..]);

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

            // 1.1. Collapse 2-instruction `Mov(d, s); Add/Sub/Shl1/Imul3|5|9(d, ...)` into 1-instruction 3-op `Lea` when flags dead!
            if !next_reads_flags
                && let Some(&X64Inst::Mov { dst: pd, src: ps, class: X64RegClass::Gpr }) = out.last()
                && pd.is_phys()
                && ps.is_phys()
                && pd != ps
                && ps != X64Reg::phys(RSP)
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
                        if dst == pd && lhs == pd && rhs.is_phys() && rhs != pd && rhs != X64Reg::phys(RSP) =>
                    {
                        Some(X64Mem::Sib { base: ps, idx: rhs, scale: 1, disp: 0 })
                    }
                    X64Inst::ShiftImm { dst, is64: true, op: X64ShiftOp::Shl, lhs, amt: 1 }
                        if dst == pd && lhs == pd =>
                    {
                        Some(X64Mem::Sib { base: ps, idx: ps, scale: 1, disp: 0 })
                    }
                    X64Inst::ImulImm { dst, is64: true, src, imm: k @ (3 | 5 | 9) } if dst == pd && src == pd => {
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
                    _ => None,
                };
                if let Some(new_inst) = folded_mem_op {
                    out.pop();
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
                    zext32_gprs &= !(1u16 << dst.phys_num());
                    const_gprs[dst.phys_num() as usize] = None;
                }
                continue;
            }

            // 1.2. Eliminate redundant 32->64 zero-extension (`mov r32, r32`) when `src` is already zero-extended!
            if let X64Inst::Extend { dst, src_bits: 32, signed: false, src, .. } = inst
                && dst.is_phys()
                && src.is_phys()
                && (zext32_gprs & (1u16 << src.phys_num())) != 0
            {
                if dst == src {
                    continue;
                }
                inst = X64Inst::Mov { dst, src, class: X64RegClass::Gpr };
            }

            // 2. Delete no-op `AluImm(Add|Sub|Or|Xor, 0)` and `ShiftImm(0)` when flags are dead.
            if !next_reads_flags {
                match inst {
                    X64Inst::AluImm { dst, is64: true, op, lhs, imm: 0 }
                        if dst == lhs && matches!(op, X64AluOp::Add | X64AluOp::Sub | X64AluOp::Or | X64AluOp::Xor) =>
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

            // 4. Canonicalize `CmpImm(lhs, 0)` -> `Test(lhs, lhs)` (identical flags, shorter, macro-fuses with Jcc).
            if let X64Inst::CmpImm { is64, lhs, imm: 0 } = inst {
                inst = X64Inst::Test { is64, lhs, rhs: lhs };
            }

            // 4.2. Delete no-op self-`CMov(dst, cc, dst, dst)` (for 32-bit, only when `dst` is already zero-extended).
            if let X64Inst::CMov { dst, is64, fval, tval, .. } = inst
                && dst == fval
                && dst == tval
                && (is64 || (dst.is_phys() && (zext32_gprs & (1 << dst.phys_num())) != 0))
            {
                continue;
            }

            // 4.5. Narrow 64-bit `TestImm(lhs, imm >= 0)` -> 32-bit `test r32, imm32` (saves 1-byte REX.W prefix;
            //      `ZF` is identical for any `0..=0x7FFF_FFFF` mask when followed solely by `E|Ne` consumer!), and
            //      narrow 64-bit `CmpImm(zext32_lhs, imm >= 0)` -> 32-bit `cmp r32, imm` for `E|Ne|B|Be|A|Ae`!
            if let X64Inst::TestImm { is64: true, lhs, imm } = inst
                && imm >= 0
                && let Some(next_inst) = old.get(idx + 1)
                && consumed_cc(next_inst).is_some()
                && flag_readers_all(&old[idx + 1..], |cc| matches!(cc, X64Cc::E | X64Cc::Ne))
            {
                inst = X64Inst::TestImm { is64: false, lhs, imm };
            } else if let X64Inst::CmpImm { is64: true, lhs, imm } = inst
                && imm >= 0
                && lhs.is_phys()
                && (zext32_gprs & (1 << lhs.phys_num())) != 0
                && let Some(next_inst) = old.get(idx + 1)
                && consumed_cc(next_inst).is_some()
                && flag_readers_all(&old[idx + 1..], |cc| {
                    matches!(cc, X64Cc::E | X64Cc::Ne | X64Cc::B | X64Cc::Be | X64Cc::A | X64Cc::Ae)
                })
            {
                inst = X64Inst::CmpImm { is64: false, lhs, imm };
            }

            // 5. Eliminate redundant `Test(r, r)` immediately after matching flag-setting `Alu`/`AluImm`,
            //    unlocking macro-fused `sub r, 1; jne loop` (1 uop on Intel/AMD)!
            if let X64Inst::Test { is64, lhs, rhs } = inst
                && lhs == rhs
                && let Some(next_inst) = old.get(idx + 1)
                && consumed_cc(next_inst).is_some()
            {
                let redundant = match out.last() {
                    Some(&X64Inst::Alu { dst, is64: a64, op, .. })
                    | Some(&X64Inst::AluImm { dst, is64: a64, op, .. }) => {
                        dst == lhs
                            && a64 == is64
                            && flag_readers_all(&old[idx + 1..], |cc| alu_flags_cover_cc(op, cc))
                    }
                    _ => false,
                };
                if redundant {
                    continue;
                }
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
                if !taken {
                    continue;
                }
                out.push(X64Inst::Jmp(target));
                break;
            }

            // 6. Private `[rsp]` spill slot store-to-load forwarding & redundant reload elimination.
            if let X64Inst::Load { dst, size, mem: X64Mem::Spill { off } } = inst
                && dst.is_phys()
                && matches!(size, X64MemSize::U64 | X64MemSize::F32 | X64MemSize::F64 | X64MemSize::V128)
                && let Some(&(cached, csz)) = spill_cache.get(&off)
                && csz == size
            {
                if cached == dst {
                    continue;
                }
                inst = X64Inst::Mov { dst, src: cached, class: size.class() };
            }

            // Capture `zext32` source state before invalidating `dst`.
            let mov_src_zext = match inst {
                X64Inst::Mov { dst, src, class: X64RegClass::Gpr } if dst.is_phys() && src.is_phys() => {
                    Some((dst.phys_num(), (zext32_gprs & (1u16 << src.phys_num())) != 0))
                }
                _ => None,
            };

            // Update tracked state for emitted instruction.
            invalidate_state(&inst, &mut const_gprs, &mut zext32_gprs, &mut spill_cache);
            if let Some((d, is_z)) = mov_src_zext {
                if is_z {
                    zext32_gprs |= 1u16 << d;
                }
            } else if let Some(d) = inst_defines_zext32(&inst) {
                zext32_gprs |= 1u16 << d;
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
                X64Inst::Load { dst, size, mem: X64Mem::Spill { off } } if dst.is_phys() => {
                    spill_cache.insert(off, (dst, size));
                }
                _ => {}
            }

            out.push(inst);
        }

        fuse_sink_sub_jcc(&mut out);
        const_gprs[SCRATCH_GPR as usize] = None;
        zext32_gprs &= !(1u16 << SCRATCH_GPR);
        spill_cache.retain(|_, &mut (reg, sz)| {
            reg.is_phys()
                && match sz.class() {
                    X64RegClass::Gpr => reg.phys_num() != SCRATCH_GPR,
                    X64RegClass::Xmm => reg.phys_num() != super::mir::SCRATCH_XMM,
                }
        });
        exit_const_gprs[bi] = const_gprs;
        exit_zext32[bi] = zext32_gprs;
        exit_spill_cache[bi] = spill_cache;
        blk.insts = out;
    }

    // ---- Pass 1.5: Cross-block GPR liveness + forward-DAG multi-pred copy prop + dead-move deletion & retargeting ----
    let live_in_gpr = compute_live_in_gpr_x64(mf);
    let fwd_preds_p15 = compute_forward_preds_x64(mf);
    let mut exit_copy: Vec<[u8; 16]> = vec![[u8::MAX; 16]; mf.blocks.len()];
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
        let (ec, used_inh) = eliminate_redundant_moves_x64(&mut mf.blocks[bi].insts, bi, &live_in_gpr, init_copy);
        exit_copy[bi] = ec;
        any_cross_block_prop |= used_inh;
    }
    if any_cross_block_prop {
        let live_in_gpr2 = compute_live_in_gpr_x64(mf);
        for bi in 0..mf.blocks.len() {
            eliminate_redundant_moves_backward_only_x64(&mut mf.blocks[bi].insts, bi, &live_in_gpr2);
        }
    }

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
            // Recompute `pred_cnt` in new block numbering for the hot backedge trampoline inliner below.
            pred_cnt.fill(0);
            pred_cnt[0] = 1;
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
        }
    }

    for bi in 0..nb {
        let next_bb = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty()).map(|k| k as u32);
        let len = mf.blocks[bi].insts.len();
        // Inline small single-pred hot backedge trampoline (`Jcc(cc, tr); Jmp(exit)` where `exit == next_bb` and
        // `tr` is `<1..4 moves>; Jmp(hdr)` with `hdr <= bi`) -> `Jcc(cc.invert(), exit); <moves>; Jmp(hdr)`!
        if len >= 2
            && let Some(nbb) = next_bb
            && let X64Inst::Jcc { cc, target: tr } = mf.blocks[bi].insts[len - 2]
            && let X64Inst::Jmp(exit) = mf.blocks[bi].insts[len - 1]
            && exit == nbb
            && (tr as usize) < nb
            && (tr as usize) > bi
            && pred_cnt[tr as usize] == 1
            && mf.blocks[tr as usize].insts.len() >= 2
            && mf.blocks[tr as usize].insts.len() <= 5
            && let Some(&X64Inst::Jmp(hdr)) = mf.blocks[tr as usize].insts.last()
            && (hdr as usize) <= bi
            && !mf.blocks[tr as usize].insts.iter().any(X64Inst::is_call_like)
        {
            let mut body = std::mem::take(&mut mf.blocks[tr as usize].insts);
            body.pop(); // remove trailing `Jmp(hdr)`
            mf.blocks[bi].insts[len - 2] = X64Inst::Jcc { cc: cc.invert(), target: exit };
            mf.blocks[bi].insts.pop(); // remove `Jmp(exit)`
            mf.blocks[bi].insts.extend(body);
            mf.blocks[bi].insts.push(X64Inst::Jmp(hdr));
            continue;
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
        }
        // Drop redundant fallthrough `Jmp(next_bb)`.
        if let Some(nbb) = next_bb
            && let Some(&X64Inst::Jmp(t)) = mf.blocks[bi].insts.last()
            && t == nbb
        {
            mf.blocks[bi].insts.pop();
        }
    }

    // Pass 4.5: Prepare entry early-return fast paths for `x64::emit::detect_entry_shrink_wrap_x64`.
    prep_entry_shrink_wrap_x64(mf);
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
            | X64Inst::TlsAddr { .. }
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
            let live_tmp = compute_live_in_gpr_x64(mf);
            let mut any_nop = false;
            run_backward_mov_pass_x64(&mut mf.blocks[cand].insts, cand, &live_tmp, &mut any_nop);
            if any_nop {
                mf.blocks[cand].insts.retain(|i| !matches!(i, X64Inst::Nop));
            }
        }
    }

    // Step 2: Sink dead-on-fast-edge callee-saved arg saves from `bb0` into `main_bb`.
    let live_in = compute_live_in_gpr_x64(mf);
    let cs_mask: u16 = CALLEE_SAVED_GPR_MASK;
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
                    | X64Inst::TlsAddr { .. }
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
        X64Func {
            func_id: 0,
            blocks,
            vreg_class: vec![],
            vreg_hint: vec![],
            slots: vec![],
            slot_offs: vec![],
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            has_fp: false,
            frameless: true,
        }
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
            let mut mf = make_func(vec![X64Block {
                insts: vec![five.clone(), store(0), middle, five.clone(), store(8), X64Inst::Ret { ret_gpr_mask: 0, ret_xmm_mask: 0 }],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            }]);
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
        let mut mf1 = make_func(vec![X64Block {
            insts: vec![
                X64Inst::Load {
                    dst: X64Reg::phys(R10),
                    size: X64MemSize::U64,
                    mem: X64Mem::BaseDisp { base: X64Reg::phys(RDI), disp: 8 },
                },
                X64Inst::Mov { dst: X64Reg::phys(RAX), src: X64Reg::phys(R10), class: X64RegClass::Gpr },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        }]);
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
        let mut mf2 = make_func(vec![X64Block {
            insts: vec![
                X64Inst::Mov { dst: X64Reg::phys(R10), src: X64Reg::phys(RBX), class: X64RegClass::Gpr },
                X64Inst::TailCall {
                    target: X64CallTarget::Indirect(X64Reg::phys(R10)),
                    arg_gpr_mask: (1 << RDI) | (1 << RSI),
                    arg_xmm_mask: 0,
                },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        }]);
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
            X64Block {
                insts: vec![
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
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block {
                insts: vec![
                    X64Inst::MovImm { dst: X64Reg::phys(RAX), is64: true, val: 0 },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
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
            X64Block {
                insts: vec![
                    X64Inst::MovImm { dst: X64Reg::phys(R10), is64: true, val: k },
                    X64Inst::Alu {
                        dst: X64Reg::phys(RAX),
                        is64: true,
                        op: X64AluOp::Xor,
                        lhs: X64Reg::phys(RAX),
                        rhs: X64Reg::phys(R10),
                    },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
            X64Block {
                insts: vec![X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 }],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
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
            X64Block {
                insts: vec![X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 }],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
        ]);
        run(&mut mf);
        let ins = &mf.blocks[0].insts;
        assert!(
            ins.iter().any(|i| matches!(i, X64Inst::TestImm { is64: false, imm: 32, .. })),
            "64-bit TestImm(1<<5)+Jcc(Ne) must narrow to 32-bit: {ins:?}"
        );
        assert!(!ins.iter().any(|i| matches!(i, X64Inst::CMov { .. })), "self-CMov must be deleted: {ins:?}");
        assert!(
            ins.iter().any(|i| matches!(i, X64Inst::CmpImm { is64: false, imm: 42, .. })),
            "zext32 CmpImm(42)+Jcc(B) must narrow to 32-bit: {ins:?}"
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
        let rdi = X64Reg::phys(RDI);
        let rsi = X64Reg::phys(RSI);
        let r10 = X64Reg::phys(R10);

        // 1. Dead-reg `Load(U16) + Extend(S16)` -> `Load(S16)`, `Load(U64) + Alu` -> `AluMem`, `Load(U64) + Cmp` -> `CmpMem`!
        let mut mf = make_func(vec![X64Block {
            insts: vec![
                X64Inst::Load { dst: r10, size: X64MemSize::U16, mem: X64Mem::BaseDisp { base: rbx, disp: 0 } },
                X64Inst::Extend { dst: rax, dst_64: true, src_bits: 16, signed: true, src: r10 },
                X64Inst::Load { dst: r10, size: X64MemSize::U64, mem: X64Mem::BaseDisp { base: rbx, disp: 8 } },
                X64Inst::Alu { dst: rax, is64: true, op: X64AluOp::Add, lhs: rax, rhs: r10 },
                X64Inst::Load { dst: r10, size: X64MemSize::U64, mem: X64Mem::BaseDisp { base: rbx, disp: 16 } },
                X64Inst::Cmp { is64: true, lhs: rax, rhs: r10 },
                X64Inst::SetCc { dst: rax, cc: X64Cc::E },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        }]);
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
        let mut mf2 = make_func(vec![X64Block {
            insts: vec![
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
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        }]);
        run(&mut mf2);
        let ins2 = &mf2.blocks[0].insts;
        assert!(
            !ins2.iter().any(|i| matches!(i, X64Inst::Mov { .. })),
            "x64 sink-and-retarget must eliminate mov rdi, r10 across Load(rsi, [rdi]): {ins2:?}"
        );
    }

    #[test]
    fn wave92_x64_diamond_spill_and_copy_intersection_and_dead_slot_load() {
        use super::super::mir::{R10, R12, RAX, RBX, RDI, RSI};
        let rax = X64Reg::phys(RAX);
        let rbx = X64Reg::phys(RBX);
        let r12 = X64Reg::phys(R12);
        let rdi = X64Reg::phys(RDI);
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
            X64Block {
                insts: vec![
                    X64Inst::Load { dst: rax, size: X64MemSize::U64, mem: X64Mem::Spill { off: 0 } },
                    X64Inst::Load { dst: r10, size: X64MemSize::U64, mem: X64Mem::Slot { slot: crate::ir::SlotId(0), disp: 0 } },
                    X64Inst::Alu { dst: rax, is64: true, op: X64AluOp::Add, lhs: rax, rhs: rsi },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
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
        use super::super::mir::{RAX, RCX, RDI, RSI};
        let rax = X64Reg::phys(RAX);
        let rcx = X64Reg::phys(RCX);
        let rdi = X64Reg::phys(RDI);
        let rsi = X64Reg::phys(RSI);

        // 1. Direct `and ecx, 0x1f; shl eax, cl; ret` -> `and` deleted (`rcx` & flags dead after `shl`).
        let mut mf1 = make_func(vec![X64Block {
            insts: vec![
                X64Inst::AluImm { dst: rcx, is64: false, op: X64AluOp::And, lhs: rcx, imm: 0x1f },
                X64Inst::ShiftCl { dst: rax, is64: false, op: X64ShiftOp::Shl, lhs: rax },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        }]);
        run(&mut mf1);
        assert!(
            !mf1.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::AluImm { op: X64AluOp::And, .. })),
            "redundant `and ecx, 0x1f` before 32-bit ShiftCl must be deleted: {:?}",
            mf1.blocks[0].insts
        );

        // 2. 64-bit `and rsi, 0x3f; mov rcx, rsi; shl rdi, cl; mov rax, rdi; ret` -> `and` deleted!
        let mut mf2 = make_func(vec![X64Block {
            insts: vec![
                X64Inst::AluImm { dst: rsi, is64: true, op: X64AluOp::And, lhs: rsi, imm: 0x3f },
                X64Inst::Mov { dst: rcx, src: rsi, class: X64RegClass::Gpr },
                X64Inst::ShiftCl { dst: rdi, is64: true, op: X64ShiftOp::Shl, lhs: rdi },
                X64Inst::Mov { dst: rax, src: rdi, class: X64RegClass::Gpr },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        }]);
        run(&mut mf2);
        assert!(
            !mf2.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::AluImm { op: X64AluOp::And, .. })),
            "redundant `and rsi, 0x3f` before 64-bit ShiftCl must be deleted: {:?}",
            mf2.blocks[0].insts
        );

        // 3. Safety: 32-bit mask `0x1f` before 64-bit `ShiftCl` MUST be preserved!
        let mut mf3 = make_func(vec![X64Block {
            insts: vec![
                X64Inst::AluImm { dst: rcx, is64: true, op: X64AluOp::And, lhs: rcx, imm: 0x1f },
                X64Inst::ShiftCl { dst: rax, is64: true, op: X64ShiftOp::Shl, lhs: rax },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        }]);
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
            X64Block {
                insts: vec![
                    X64Inst::Mov { dst: rax, src: r12, class: X64RegClass::Gpr },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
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
            X64Block {
                insts: vec![
                    X64Inst::Mov { dst: rax, src: rdi, class: X64RegClass::Gpr },
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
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
}
