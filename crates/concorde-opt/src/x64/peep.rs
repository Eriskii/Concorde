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
    CALLEE_SAVED_GPR_MASK, CALLER_SAVED_GPR_MASK, RBP, RSP, SCRATCH_GPR, X64AluOp, X64CallTarget, X64Cc, X64Func,
    X64Inst, X64Mem, X64MemSize, X64Reg, X64RegClass, X64ShiftOp, X64UnaryOp,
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
    let mut gpr_mask = inst.clobber_gpr_mask();
    let mut xmm_mask = inst.clobber_xmm_mask();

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
    if (inst.clobber_gpr_mask() & (1u16 << r)) != 0 {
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
    let mut mask = inst.clobber_gpr_mask();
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
                        live = ((live | lp_live) & !CALLER_SAVED_GPR_MASK) | *arg_gpr_mask;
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

/// Computes `unique_pred[bi] = Some(p)` iff `bi > 0`, `bi` is NOT a landing pad, `p < bi`, `p` is the SOLE
/// incoming CFG edge to `bi` (counting `Jmp`/`Jcc`/`JmpFcc`/`JmpTable`/`Call::lpad`/fallthrough), AND `p` has
/// no GPR-defining instructions after its first branch.
fn compute_unique_pred_x64(mf: &X64Func) -> Vec<Option<usize>> {
    let nb = mf.blocks.len();
    const NONE: u32 = u32::MAX;
    const MULTI: u32 = u32::MAX - 1;
    let mut pred = vec![NONE; nb];
    let mut is_lpad = vec![false; nb];
    let mut clean_pred = vec![true; nb];

    let add_edge = |pred: &mut [u32], from: usize, to: usize| {
        if to >= nb {
            return;
        }
        let f = from as u32;
        if pred[to] == NONE {
            pred[to] = f;
        } else if pred[to] != f {
            pred[to] = MULTI;
        }
    };

    for bi in 0..nb {
        let insts = &mf.blocks[bi].insts;
        let mut saw_branch = false;
        for inst in insts {
            match inst {
                X64Inst::Jmp(t) => {
                    saw_branch = true;
                    add_edge(&mut pred, bi, *t as usize);
                }
                X64Inst::Jcc { target, .. } | X64Inst::JmpFcc { target, .. } => {
                    saw_branch = true;
                    add_edge(&mut pred, bi, *target as usize);
                }
                X64Inst::JmpTable { targets, .. } => {
                    saw_branch = true;
                    for &t in targets {
                        add_edge(&mut pred, bi, t as usize);
                    }
                }
                X64Inst::Call { lpad: Some(lp), .. } => {
                    let lpi = *lp as usize;
                    if lpi < nb {
                        is_lpad[lpi] = true;
                        pred[lpi] = MULTI;
                    }
                    if saw_branch {
                        clean_pred[bi] = false;
                    }
                }
                _ => {
                    if saw_branch
                        && (x64_gpr_def_mask(inst) != 0
                            || matches!(
                                inst,
                                X64Inst::Call { .. }
                                    | X64Inst::ParCopy(_)
                                    | X64Inst::Store { mem: X64Mem::Spill { .. }, .. }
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
            add_edge(&mut pred, bi, bi + 1);
        }
    }

    let mut out = vec![None; nb];
    for bi in 1..nb {
        let p = pred[bi];
        if p < bi as u32 && !is_lpad[bi] && clean_pred[p as usize] {
            out[bi] = Some(p as usize);
        }
    }
    out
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
                    && insts[i + 1..].iter().find(|x| !matches!(x, X64Inst::Nop)).is_none_or(|nx| !reads_flags(nx))
                {
                    let new_cc = if cc == X64Cc::Ne { set_cc } else { set_cc.invert() };
                    insts[i - 2] = X64Inst::Nop;
                    insts[i - 1] = X64Inst::Nop;
                    insts[i] = X64Inst::Jcc { cc: new_cc, target };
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
                live_gpr = ((live_gpr | lp_live) & !CALLER_SAVED_GPR_MASK) | *arg_gpr_mask;
                if let X64CallTarget::Indirect(r) = *target
                    && r.is_phys()
                    && r.phys_num() < 16
                {
                    live_gpr |= 1u16 << r.phys_num();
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
                    let lo = i.saturating_sub(12);
                    let mut fused = false;
                    let d_bit = 1u16 << d;
                    let s_bit = 1u16 << s;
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
                            if (dm & d_bit) == 0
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
                            }
                            break;
                        }
                        if ((dm | x64_gpr_use_mask(&insts[j])) & (d_bit | s_bit)) != 0 {
                            break;
                        }
                    }
                    if fused {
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
    let unique_pred_p1 = compute_unique_pred_x64(mf);
    let mut exit_const_gprs: Vec<[Option<(u64, bool)>; 16]> = vec![[None; 16]; nb_init];
    let mut exit_zext32: Vec<u16> = vec![0; nb_init];
    let mut exit_spill_cache: Vec<FxMap<i32, (X64Reg, X64MemSize)>> = vec![FxMap::default(); nb_init];

    // ---- Pass 1: Local per-block cleanup, 3-op `Lea` folding, `zext32` elision, flag fusion & spill forwarding ----
    for bi in 0..nb_init {
        let blk = &mut mf.blocks[bi];
        let old = std::mem::take(&mut blk.insts);
        let n_old = old.len();
        let mut out: Vec<X64Inst> = Vec::with_capacity(n_old);
        let (mut const_gprs, mut zext32_gprs, mut spill_cache) = match unique_pred_p1[bi] {
            Some(p) => (exit_const_gprs[p], exit_zext32[p], exit_spill_cache[p].clone()),
            None => ([None; 16], 0u16, FxMap::default()),
        };

        for idx in 0..n_old {
            let mut inst = old[idx].clone();
            let next_reads_flags = old.get(idx + 1).is_some_and(reads_flags);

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

            // 5. Eliminate redundant `Test(r, r)` immediately after matching flag-setting `Alu`/`AluImm`,
            //    unlocking macro-fused `sub r, 1; jne loop` (1 uop on Intel/AMD)!
            if let X64Inst::Test { is64, lhs, rhs } = inst
                && lhs == rhs
                && let Some(next_inst) = old.get(idx + 1)
                && let Some(cc) = consumed_cc(next_inst)
                && !old.get(idx + 2).is_some_and(reads_flags)
            {
                let redundant = match out.last() {
                    Some(&X64Inst::Alu { dst, is64: a64, op, .. })
                    | Some(&X64Inst::AluImm { dst, is64: a64, op, .. }) => {
                        dst == lhs && a64 == is64 && alu_flags_cover_cc(op, cc)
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

    // ---- Pass 1.5: Cross-block GPR liveness + single-pred forward copy prop + dead-move deletion & retargeting ----
    let live_in_gpr = compute_live_in_gpr_x64(mf);
    let unique_pred_p15 = compute_unique_pred_x64(mf);
    let mut exit_copy: Vec<[u8; 16]> = vec![[u8::MAX; 16]; mf.blocks.len()];
    let mut any_cross_block_prop = false;
    for bi in 0..mf.blocks.len() {
        let init_copy = unique_pred_p15[bi].map_or([u8::MAX; 16], |p| exit_copy[p]);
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
}

#[cfg(test)]
mod tests {
    use super::*;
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
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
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
}
