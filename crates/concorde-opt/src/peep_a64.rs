//! Post-regalloc ARM64 Machine Peephole Optimizer (`peep_a64.rs`).
//!
//! Operates on physical-register `MFunc` right before binary emission (`emit_a64.rs`):
//! 1. Deletes `Nop`, self-moves (`mov r, r`), and redundant unsigned zero-extensions (`uxtb`/`uxth`/`mov w, w`).
//! 2. Folds known-zero GPRs (`MovImm(0)`) into `xzr`/`wzr` (`VReg::phys(31)`) on all ARM64-legal zero-register
//!    read positions, and eliminates dead scratch-GPR (`x15..x17`) `MovImm`/`SlotAddr`/`LdrSpill`/`Mov` defs!
//! 3. Eliminates intra-block redundant `LdrSpill` reloads (full register-tracked spill cache) and forwards
//!    immediate store-to-load (`StrSpill`/`StrSlot`/`StrImm` -> `Ldr*`) into a register `Mov`.
//! 4. Fuses `ldr u8/u16/u32 + sxtb/sxth/sxtw` into single-instruction `ldrsb`/`ldrsh`/`ldrsw`.
//! 5. Fuses `cmp xN, #0; b.eq/b.ne L` (when flags are dead) into a single `cbz`/`cbnz xN, L`.
//! 6. Pairs adjacent same-base `LdrImm`/`LdrSlot`/`LdrSpill` and `StrImm`/`StrSlot`/`StrSpill`/`StoreStackArg`
//!    (in either ascending or descending offset order!) into single-cycle ARM64 `ldp`/`stp` (including 128-bit NEON
//!    and `stp xzr, xzr` zero-init pairs!).
//! 7. Threads jumps through empty trampoline blocks, sinks ALL `is_cold` blocks strictly after ALL hot blocks
//!    (including hot edge-split Phi trampolines!), inverts conditional branches targeting the fallthrough block,
//!    and deletes fallthrough `Jump(next_non_empty)`.

use crate::ir::{GlobalKind, IntUnOp, VecElem};
use crate::isel::{AluOp, Cond, MCallTarget, MFunc, MInst, MemSize, RegClass, ShiftKind, VReg};

const PHYS_SP: VReg = VReg::phys(31);
/// ARM64 zero register `xzr`/`wzr` (same numeric encoding `31` as `SP`; valid ONLY on non-SP-encoded read positions!).
const PHYS_XZR: VReg = VReg::phys(31);

#[inline]
fn mem_size_bytes(sz: MemSize) -> i32 {
    1i32 << sz.log2()
}

/// True iff `emit_a64::emit_mem_imm` cannot encode `(size, off)` directly and may clobber scratch GPRs `x15..x17`.
#[inline]
fn mem_imm_needs_scratch(size: MemSize, off: i32) -> bool {
    let log2 = size.log2() as u32;
    let align_mask = (1i32 << log2) - 1;
    if off >= 0 && (off & align_mask) == 0 && ((off as u32) >> log2) < 4096 {
        return false;
    }
    !(-256..=255).contains(&off)
}

#[inline]
fn is_zero_gpr(r: VReg, zero_gprs: u32) -> bool {
    r.is_phys() && (r.phys_num() as u32) < 31 && (zero_gprs & (1u32 << r.phys_num())) != 0
}

/// Bit index in `0..3` for the 3 dedicated scratch GPRs (`x15`, `x16`, `x17`) that are NEVER live across blocks.
#[inline]
fn scratch_gpr_bit(r: VReg) -> Option<u8> {
    if !r.is_phys() {
        return None;
    }
    match r.phys_num() {
        15 => Some(0),
        16 => Some(1),
        17 => Some(2),
        _ => None,
    }
}

/// Folds known-zero GPR read operands (`zero_gprs`) into `PHYS_XZR` (`31`) ONLY on verified ARM64 `xzr`/`wzr`
/// read positions (NEVER `base`, NEVER `AddSubImm.lhs`, NEVER `CmpImm.lhs`, NEVER `dst`, NEVER FPR/Vec!).
fn fold_zero_operands(inst: &mut MInst, zero_gprs: u32) {
    if zero_gprs == 0 {
        return;
    }
    let fold = |r: &mut VReg| {
        if is_zero_gpr(*r, zero_gprs) {
            *r = PHYS_XZR;
        }
    };
    match inst {
        MInst::StrImm { src, size, .. }
        | MInst::StrSlot { src, size, .. }
        | MInst::StrSpill { src, size, .. }
        | MInst::StoreStackArg { src, size, .. }
        | MInst::StrReg { src, size, .. }
            if size.class() == RegClass::Gpr =>
        {
            fold(src);
        }
        MInst::StpImm { src1, src2, size, .. } if size.class() == RegClass::Gpr => {
            fold(src1);
            fold(src2);
        }
        MInst::CmpReg { lhs, rhs, .. }
        | MInst::TstReg { lhs, rhs, .. }
        | MInst::AluShift { lhs, rhs, .. }
        | MInst::AddSubFlags { lhs, rhs, .. }
        | MInst::AdcSbc { lhs, rhs, .. } => {
            fold(lhs);
            fold(rhs);
        }
        // `AddExt`: `rn=31`/`rd=31` mean `SP` (NEVER `XZR`), while `rm=31` is `WZR` — fold `rhs` ONLY!
        MInst::AddExt { rhs, .. } => {
            fold(rhs);
        }
        MInst::CSel { tval, fval, .. } => {
            fold(tval);
            fold(fval);
        }
        MInst::Mov { src, class: RegClass::Gpr, .. } => {
            fold(src);
        }
        MInst::FMovGpr { src, to_fpr: true, .. } => {
            fold(src);
        }
        MInst::AtomicStore { val, .. } => {
            fold(val);
        }
        _ => {}
    }
    // Upgrade `cmp rn, xzr` (with `rn < 31`) to `cmp rn, #0` so following `b.eq/b.ne` fuses into `cbz/cbnz`!
    if let MInst::CmpReg { is64, lhs, rhs, amt: 0, .. } = *inst
        && rhs == PHYS_XZR
        && lhs.is_phys()
        && lhs.phys_num() < 31
    {
        *inst = MInst::CmpImm { is64, lhs, imm12: 0, is_cmn: false };
    }
}

/// Calls `f(phys_num, is_gpr)` for every explicit physical destination register defined by `inst` (exhaustive!).
fn for_each_phys_def(inst: &MInst, mut f: impl FnMut(u8, bool)) {
    let mut g = |v: VReg, is_gpr: bool| {
        if v.is_phys() {
            f(v.phys_num(), is_gpr);
        }
    };
    match inst {
        MInst::Nop
        | MInst::ParCopy(_)
        | MInst::StoreStackArg { .. }
        | MInst::CmpReg { .. }
        | MInst::CmpImm { .. }
        | MInst::TstImm { .. }
        | MInst::TstReg { .. }
        | MInst::FCmp { .. }
        | MInst::StrImm { .. }
        | MInst::StrReg { .. }
        | MInst::StrSlot { .. }
        | MInst::StrSpill { .. }
        | MInst::StpImm { .. }
        | MInst::SlotCopy { .. }
        | MInst::MemCpy { .. }
        | MInst::AtomicStore { .. }
        | MInst::Fence { .. }
        | MInst::Call { .. }
        | MInst::Jump(_)
        | MInst::BCond { .. }
        | MInst::Cbz { .. }
        | MInst::Tbz { .. }
        | MInst::Ret { .. }
        | MInst::TailCall { .. }
        | MInst::Trap => {}
        MInst::MovImm { dst, .. }
        | MInst::SlotAddr { dst, .. }
        | MInst::ParamAddr { dst, .. }
        | MInst::GlobalAddr { dst, .. }
        | MInst::TlsAddr { dst, .. }
        | MInst::AluShift { dst, .. }
        | MInst::AddExt { dst, .. }
        | MInst::AddSubImm { dst, .. }
        | MInst::AddSubImmFlags { dst, .. }
        | MInst::LogicImm { dst, .. }
        | MInst::Mul { dst, .. }
        | MInst::MAdd { dst, .. }
        | MInst::MulH { dst, .. }
        | MInst::Div { dst, .. }
        | MInst::ShiftReg { dst, .. }
        | MInst::ShiftImm { dst, .. }
        | MInst::Bitfield { dst, .. }
        | MInst::IntUn { dst, .. }
        | MInst::Extend { dst, .. }
        | MInst::AddSubFlags { dst, .. }
        | MInst::AdcSbc { dst, .. }
        | MInst::Cset { dst, .. }
        | MInst::CSel { dst, .. }
        | MInst::FltToInt { dst, .. }
        | MInst::AtomicLoad { dst, .. }
        | MInst::AtomicRmw { dst, .. } => g(*dst, true),
        MInst::IntOvf { dst_val, dst_ovf, .. } => {
            g(*dst_val, true);
            g(*dst_ovf, true);
        }
        MInst::AtomicCas { dst_old, dst_ok, .. } => {
            g(*dst_old, true);
            g(*dst_ok, true);
        }
        MInst::FltBin { dst, .. }
        | MInst::FltUn { dst, .. }
        | MInst::FMAdd { dst, .. }
        | MInst::FCSel { dst, .. }
        | MInst::IntToFlt { dst, .. }
        | MInst::FpCvt { dst, .. }
        | MInst::VecSplat { dst, .. }
        | MInst::VecBin { dst, .. }
        | MInst::VecUn { dst, .. }
        | MInst::VecBsl { dst, .. }
        | MInst::VecInsert { dst, .. } => g(*dst, false),
        MInst::Mov { dst, class, .. } => g(*dst, *class == RegClass::Gpr),
        MInst::FMovGpr { dst, to_fpr, .. } => g(*dst, !*to_fpr),
        MInst::LoadStackParam { dst, size, .. }
        | MInst::LdrImm { dst, size, .. }
        | MInst::LdrReg { dst, size, .. }
        | MInst::LdrSlot { dst, size, .. }
        | MInst::LdrSpill { dst, size, .. } => g(*dst, size.class() == RegClass::Gpr),
        MInst::LdpImm { dst1, dst2, size, .. } => {
            let is_gpr = size.class() == RegClass::Gpr;
            g(*dst1, is_gpr);
            g(*dst2, is_gpr);
        }
        MInst::LdpPost { dst1, dst2, size, base, .. } => {
            let is_gpr = size.class() == RegClass::Gpr;
            g(*dst1, is_gpr);
            g(*dst2, is_gpr);
            g(*base, true);
        }
        MInst::VecExtract { dst, elem, .. } | MInst::VecReduceAdd { dst, elem, .. } => {
            g(*dst, !matches!(elem, VecElem::F32 | VecElem::F64));
        }
    }
}

/// Calls `f(phys_num)` for every physical GPR READ by `inst` (exhaustive over `MInst`!).
fn for_each_gpr_use(inst: &MInst, mut f: impl FnMut(u8)) {
    let mut g = |v: VReg| {
        if v.is_phys() {
            f(v.phys_num());
        }
    };
    match inst {
        MInst::Nop
        | MInst::MovImm { .. }
        | MInst::ParCopy(_)
        | MInst::SlotAddr { .. }
        | MInst::ParamAddr { .. }
        | MInst::LoadStackParam { .. }
        | MInst::GlobalAddr { .. }
        | MInst::TlsAddr { .. }
        | MInst::Cset { .. }
        | MInst::FltBin { .. }
        | MInst::FltUn { .. }
        | MInst::FMAdd { .. }
        | MInst::FCmp { .. }
        | MInst::FCSel { .. }
        | MInst::FltToInt { .. }
        | MInst::FpCvt { .. }
        | MInst::LdrSlot { .. }
        | MInst::LdrSpill { .. }
        | MInst::SlotCopy { .. }
        | MInst::Fence { .. }
        | MInst::VecBin { .. }
        | MInst::VecUn { .. }
        | MInst::VecBsl { .. }
        | MInst::VecExtract { .. }
        | MInst::VecReduceAdd { .. }
        | MInst::Jump(_)
        | MInst::BCond { .. }
        | MInst::Ret { .. }
        | MInst::Trap => {}
        MInst::Mov { src, class, .. } => {
            if *class == RegClass::Gpr {
                g(*src);
            }
        }
        MInst::StoreStackArg { src, size, .. }
        | MInst::StrSlot { src, size, .. }
        | MInst::StrSpill { src, size, .. } => {
            if size.class() == RegClass::Gpr {
                g(*src);
            }
        }
        MInst::AddSubImm { lhs: src, .. }
        | MInst::AddSubImmFlags { lhs: src, .. }
        | MInst::LogicImm { lhs: src, .. }
        | MInst::ShiftImm { lhs: src, .. }
        | MInst::Bitfield { src, .. }
        | MInst::IntUn { src, .. }
        | MInst::Extend { src, .. }
        | MInst::CmpImm { lhs: src, .. }
        | MInst::TstImm { lhs: src, .. }
        | MInst::IntToFlt { src, .. }
        | MInst::LdrImm { base: src, .. }
        | MInst::LdpImm { base: src, .. }
        | MInst::LdpPost { base: src, .. }
        | MInst::AtomicLoad { ptr: src, .. }
        | MInst::Cbz { reg: src, .. }
        | MInst::Tbz { reg: src, .. } => g(*src),
        MInst::FMovGpr { src, to_fpr, .. } => {
            if *to_fpr {
                g(*src);
            }
        }
        MInst::VecSplat { elem, src, .. } => {
            if !matches!(elem, VecElem::F32 | VecElem::F64) {
                g(*src);
            }
        }
        MInst::VecInsert { elem, val, .. } => {
            if !matches!(elem, VecElem::F32 | VecElem::F64) {
                g(*val);
            }
        }
        MInst::StrImm { src, size, base, .. } => {
            g(*base);
            if size.class() == RegClass::Gpr {
                g(*src);
            }
        }
        MInst::StpImm { src1, src2, size, base, .. } => {
            g(*base);
            if size.class() == RegClass::Gpr {
                g(*src1);
                g(*src2);
            }
        }
        MInst::StrReg { src, size, base, idx, .. } => {
            g(*base);
            g(*idx);
            if size.class() == RegClass::Gpr {
                g(*src);
            }
        }
        MInst::AluShift { lhs, rhs, .. }
        | MInst::AddExt { lhs, rhs, .. }
        | MInst::Mul { lhs, rhs, .. }
        | MInst::MulH { lhs, rhs, .. }
        | MInst::Div { lhs, rhs, .. }
        | MInst::ShiftReg { lhs, rhs, .. }
        | MInst::AddSubFlags { lhs, rhs, .. }
        | MInst::AdcSbc { lhs, rhs, .. }
        | MInst::CmpReg { lhs, rhs, .. }
        | MInst::TstReg { lhs, rhs, .. }
        | MInst::CSel { tval: lhs, fval: rhs, .. }
        | MInst::IntOvf { lhs, rhs, .. }
        | MInst::LdrReg { base: lhs, idx: rhs, .. }
        | MInst::MemCpy { dst: lhs, src: rhs, .. }
        | MInst::AtomicStore { ptr: lhs, val: rhs, .. }
        | MInst::AtomicRmw { ptr: lhs, val: rhs, .. } => {
            g(*lhs);
            g(*rhs);
        }
        MInst::MAdd { lhs, rhs, acc, .. } => {
            g(*lhs);
            g(*rhs);
            g(*acc);
        }
        MInst::AtomicCas { ptr, expected, desired, .. } => {
            g(*ptr);
            g(*expected);
            g(*desired);
        }
        MInst::Call { target, .. } | MInst::TailCall { target, .. } => {
            if let MCallTarget::Indirect(r) = target {
                g(*r);
            }
        }
    }
}

#[inline]
fn is_full_width_forward_size(size: MemSize) -> bool {
    matches!(size, MemSize::U64 | MemSize::F32 | MemSize::F64 | MemSize::V128)
}

#[inline]
fn sp_cache_lookup(sp_cache: &[(i32, MemSize, VReg)], sp_off: i32, size: MemSize) -> Option<VReg> {
    let want_end = sp_off + mem_size_bytes(size);
    for &(o, s, reg) in sp_cache.iter().rev() {
        if o == sp_off && s == size && (is_full_width_forward_size(size) || reg == PHYS_XZR) {
            return Some(reg);
        }
        if reg == PHYS_XZR && size.class() == RegClass::Gpr && o <= sp_off && want_end <= o + mem_size_bytes(s) {
            return Some(PHYS_XZR);
        }
    }
    None
}

#[inline]
fn sp_cache_kill_range(sp_cache: &mut Vec<(i32, MemSize, VReg)>, lo: i32, len: i32) {
    let hi = lo.saturating_add(len);
    sp_cache.retain(|&(o, s, _)| !(o < hi && lo < o.saturating_add(mem_size_bytes(s))));
}

#[inline]
fn sp_cache_kill_reg(sp_cache: &mut Vec<(i32, MemSize, VReg)>, r: u8, is_gpr: bool) {
    sp_cache.retain(|&(_, s, reg)| {
        reg == PHYS_XZR || !reg.is_phys() || reg.phys_num() != r || (s.class() == RegClass::Gpr) != is_gpr
    });
}

#[inline]
fn sp_cache_insert(sp_cache: &mut Vec<(i32, MemSize, VReg)>, sp_off: i32, size: MemSize, reg: VReg) {
    if !is_full_width_forward_size(size) && reg != PHYS_XZR {
        return;
    }
    if sp_cache.len() >= 16 {
        sp_cache.remove(0);
    }
    sp_cache.push((sp_off, size, reg));
}

#[inline]
fn const_gpr_val(r: VReg, const_gprs: &[Option<u64>; 31]) -> Option<u64> {
    if r == PHYS_XZR {
        Some(0)
    } else if r.is_phys() && (r.phys_num() as usize) < 31 {
        const_gprs[r.phys_num() as usize]
    } else {
        None
    }
}

/// Strength-reduces `Mul { dst, is64, lhs, rhs }` when either operand holds a small ARM64-friendly constant
/// (`0`, `1`, `2^k`, `2^k + 1` like `#3/#5/#9/#17`, or `2^k - 1` like `#7/#15/#31`), turning 3-cycle `mul` into
/// 1–2 cycle 6-wide ALU/shift instructions (and enabling Pass 1.5 to delete the dead scratch `MovImm`!).
fn try_strength_reduce_mul(
    dst: VReg,
    is64: bool,
    lhs: VReg,
    rhs: VReg,
    const_gprs: &[Option<u64>; 31],
) -> Option<[Option<MInst>; 2]> {
    let bits: u32 = if is64 { 64 } else { 32 };
    let mask: u64 = if is64 { u64::MAX } else { 0xFFFF_FFFF };
    let (var, raw_c) = if let Some(c) = const_gpr_val(rhs, const_gprs) {
        (lhs, c & mask)
    } else if let Some(c) = const_gpr_val(lhs, const_gprs) {
        (rhs, c & mask)
    } else {
        return None;
    };
    if raw_c == 0 || var == PHYS_XZR {
        return Some([Some(MInst::MovImm { dst, is64, val: 0 }), None]);
    }
    if raw_c == 1 {
        if dst == var && is64 {
            return Some([None, None]);
        }
        if is64 {
            return Some([Some(MInst::Mov { dst, src: var, class: RegClass::Gpr }), None]);
        }
        return Some([
            Some(MInst::AluShift {
                dst,
                is64: false,
                op: AluOp::Orr,
                lhs: PHYS_XZR,
                rhs: var,
                shift: ShiftKind::Lsl,
                amt: 0,
            }),
            None,
        ]);
    }
    // `2^k` -> `lsl dst, var, #k` (1 cycle!)
    if raw_c.is_power_of_two() {
        let k = raw_c.trailing_zeros();
        if k >= 1 && k < bits {
            return Some([
                Some(MInst::ShiftImm { dst, is64, kind: 0, lhs: var, amt: k as u8 }),
                None,
            ]);
        }
    }
    // `2^k + 1` (`3, 5, 9, 17, 33, ...`) -> `add dst, var, var, lsl #k` (1 insn, 1 cycle!)
    let cm1 = raw_c - 1;
    if cm1.is_power_of_two() {
        let k = cm1.trailing_zeros();
        if k >= 1 && k < bits {
            return Some([
                Some(MInst::AluShift {
                    dst,
                    is64,
                    op: AluOp::Add,
                    lhs: var,
                    rhs: var,
                    shift: ShiftKind::Lsl,
                    amt: k as u8,
                }),
                None,
            ]);
        }
    }
    // `2^k - 1` (`7, 15, 31, 63, ...`) -> `lsl tmp, var, #k; sub dst, tmp, var` (2 cycles on 6-wide ALU!)
    if let Some(cp1) = raw_c.checked_add(1)
        && cp1.is_power_of_two()
    {
        let k = cp1.trailing_zeros();
        if k >= 2 && k < bits {
            let tmp = if dst != var {
                dst
            } else if var != VReg::phys(16) {
                VReg::phys(16)
            } else {
                VReg::phys(17)
            };
            return Some([
                Some(MInst::ShiftImm { dst: tmp, is64, kind: 0, lhs: var, amt: k as u8 }),
                Some(MInst::AluShift {
                    dst,
                    is64,
                    op: AluOp::Sub,
                    lhs: tmp,
                    rhs: var,
                    shift: ShiftKind::Lsl,
                    amt: 0,
                }),
            ]);
        }
    }
    None
}

/// Strength-reduces `MAdd { dst, is64, is_sub, lhs, rhs, acc }` (`acc +/- lhs * rhs`) when `lhs` or `rhs` holds a
/// small constant (`0`, `1`, `2^k`, `2^k + 1`, `2^k - 1`), turning e.g. `msub x11, x11, #7, x8` into 2-cycle
/// `sub tmp, x11, x11, lsl #3; add x11, x8, tmp`!
fn try_strength_reduce_madd(
    dst: VReg,
    is64: bool,
    is_sub: bool,
    lhs: VReg,
    rhs: VReg,
    acc: VReg,
    const_gprs: &[Option<u64>; 31],
) -> Option<[Option<MInst>; 2]> {
    let bits: u32 = if is64 { 64 } else { 32 };
    let mask: u64 = if is64 { u64::MAX } else { 0xFFFF_FFFF };
    let (var, raw_c) = if let Some(c) = const_gpr_val(rhs, const_gprs) {
        (lhs, c & mask)
    } else if let Some(c) = const_gpr_val(lhs, const_gprs) {
        (rhs, c & mask)
    } else {
        return None;
    };
    if raw_c == 0 || var == PHYS_XZR {
        if dst == acc && is64 {
            return Some([None, None]);
        }
        if is64 {
            return Some([Some(MInst::Mov { dst, src: acc, class: RegClass::Gpr }), None]);
        }
        return Some([
            Some(MInst::AluShift {
                dst,
                is64: false,
                op: AluOp::Orr,
                lhs: PHYS_XZR,
                rhs: acc,
                shift: ShiftKind::Lsl,
                amt: 0,
            }),
            None,
        ]);
    }
    let op_direct = if is_sub { AluOp::Sub } else { AluOp::Add };
    if raw_c == 1 {
        return Some([
            Some(MInst::AluShift {
                dst,
                is64,
                op: op_direct,
                lhs: acc,
                rhs: var,
                shift: ShiftKind::Lsl,
                amt: 0,
            }),
            None,
        ]);
    }
    // `acc +/- var * 2^k` -> single `add/sub dst, acc, var, lsl #k` (1 insn, 1 cycle!)
    if raw_c.is_power_of_two() {
        let k = raw_c.trailing_zeros();
        if k >= 1 && k < bits {
            return Some([
                Some(MInst::AluShift {
                    dst,
                    is64,
                    op: op_direct,
                    lhs: acc,
                    rhs: var,
                    shift: ShiftKind::Lsl,
                    amt: k as u8,
                }),
                None,
            ]);
        }
    }
    // `acc +/- var * (2^k + 1)` -> `add tmp, var, var, lsl #k; add/sub dst, acc, tmp`
    let cm1 = raw_c - 1;
    if cm1.is_power_of_two() {
        let k = cm1.trailing_zeros();
        if k >= 1 && k < bits {
            let tmp = if dst != acc {
                dst
            } else if acc != VReg::phys(16) {
                VReg::phys(16)
            } else {
                VReg::phys(17)
            };
            return Some([
                Some(MInst::AluShift {
                    dst: tmp,
                    is64,
                    op: AluOp::Add,
                    lhs: var,
                    rhs: var,
                    shift: ShiftKind::Lsl,
                    amt: k as u8,
                }),
                Some(MInst::AluShift {
                    dst,
                    is64,
                    op: op_direct,
                    lhs: acc,
                    rhs: tmp,
                    shift: ShiftKind::Lsl,
                    amt: 0,
                }),
            ]);
        }
    }
    // `acc - var * (2^k - 1) = acc + (var - (var << k))` (e.g. `msub x, q, #7, r` -> `sub tmp, q, q, lsl #3; add x, r, tmp`!)
    // `acc + var * (2^k - 1) = acc - (var - (var << k))`
    if let Some(cp1) = raw_c.checked_add(1)
        && cp1.is_power_of_two()
    {
        let k = cp1.trailing_zeros();
        if k >= 2 && k < bits {
            let tmp = if dst != acc {
                dst
            } else if acc != VReg::phys(16) {
                VReg::phys(16)
            } else {
                VReg::phys(17)
            };
            let op_neg = if is_sub { AluOp::Add } else { AluOp::Sub };
            return Some([
                Some(MInst::AluShift {
                    dst: tmp,
                    is64,
                    op: AluOp::Sub,
                    lhs: var,
                    rhs: var,
                    shift: ShiftKind::Lsl,
                    amt: k as u8,
                }),
                Some(MInst::AluShift {
                    dst,
                    is64,
                    op: op_neg,
                    lhs: acc,
                    rhs: tmp,
                    shift: ShiftKind::Lsl,
                    amt: 0,
                }),
            ]);
        }
    }
    None
}

/// Updates intra-block `zero_gprs`, `const_gprs`, `gpr_spill`, `fpr_spill`, and `[sp, #off]` `sp_cache` tracking after `inst` executes.
#[allow(clippy::too_many_arguments)]
fn update_block_state(
    inst: &MInst,
    slot_offs: &[u32],
    zero_gprs: &mut u32,
    const_gprs: &mut [Option<u64>; 31],
    gpr_spill: &mut [Option<(i32, MemSize)>; 31],
    fpr_spill: &mut [Option<(i32, MemSize)>; 32],
    sp_cache: &mut Vec<(i32, MemSize, VReg)>,
) {
    let clear_scratch_gpr = |zg: &mut u32,
                             cg: &mut [Option<u64>; 31],
                             gs: &mut [Option<(i32, MemSize)>; 31],
                             sc: &mut Vec<(i32, MemSize, VReg)>| {
        for r in [15u8, 16, 17] {
            gs[r as usize] = None;
            cg[r as usize] = None;
            *zg &= !(1u32 << r);
            sp_cache_kill_reg(sc, r, true);
        }
    };
    let clear_scratch_fpr =
        |fs: &mut [Option<(i32, MemSize)>; 32], sc: &mut Vec<(i32, MemSize, VReg)>| {
            for r in [29u8, 30, 31] {
                fs[r as usize] = None;
                sp_cache_kill_reg(sc, r, false);
            }
        };

    // 1. Call/TLS clobbers (caller-saved GPRs `0..=18`, caller-saved FPRs `0..=7, 16..=31`, upper 64b of `d8..=d15`,
    //    and any escaped stack slot memory!).
    if matches!(inst, MInst::Call { .. } | MInst::TlsAddr { .. }) {
        for slot in &mut gpr_spill[..=18] {
            *slot = None;
        }
        for slot in &mut const_gprs[..=18] {
            *slot = None;
        }
        *zero_gprs &= !0x0007_FFFF;
        for slot in &mut fpr_spill[..=7] {
            *slot = None;
        }
        for slot in &mut fpr_spill[16..32] {
            *slot = None;
        }
        for slot in &mut fpr_spill[8..=15] {
            if matches!(*slot, Some((_, MemSize::V128))) {
                *slot = None;
            }
        }
        sp_cache.clear();
    }

    // 2. Internal `emit_a64.rs` scratch clobbers & general memory-write invalidation of `sp_cache`.
    match *inst {
        MInst::SlotCopy { dst_slot, dst_off, len, .. } => {
            clear_scratch_gpr(zero_gprs, const_gprs, gpr_spill, sp_cache);
            clear_scratch_fpr(fpr_spill, sp_cache);
            sp_cache_kill_range(sp_cache, slot_offs[dst_slot.index()] as i32 + dst_off as i32, len as i32);
        }
        MInst::MemCpy { .. } => {
            clear_scratch_gpr(zero_gprs, const_gprs, gpr_spill, sp_cache);
            clear_scratch_fpr(fpr_spill, sp_cache);
            sp_cache.clear();
        }
        MInst::IntOvf { .. } | MInst::MulH { .. } => {
            clear_scratch_gpr(zero_gprs, const_gprs, gpr_spill, sp_cache);
        }
        MInst::AtomicRmw { .. } | MInst::AtomicCas { .. } => {
            clear_scratch_gpr(zero_gprs, const_gprs, gpr_spill, sp_cache);
            sp_cache.clear();
        }
        MInst::AtomicStore { .. } | MInst::Fence { .. } | MInst::StrReg { .. } => {
            sp_cache.clear();
        }
        MInst::VecBsl { .. } | MInst::VecInsert { .. } | MInst::VecReduceAdd { .. } => {
            clear_scratch_fpr(fpr_spill, sp_cache);
        }
        MInst::StrImm { size, base, off, .. } => {
            if mem_imm_needs_scratch(size, off) {
                clear_scratch_gpr(zero_gprs, const_gprs, gpr_spill, sp_cache);
            }
            if base != PHYS_SP {
                sp_cache.clear();
            }
        }
        MInst::StpImm { base, .. } => {
            if base != PHYS_SP {
                sp_cache.clear();
            }
        }
        MInst::StrSpill { size, off, .. } => {
            if mem_imm_needs_scratch(size, off) {
                clear_scratch_gpr(zero_gprs, const_gprs, gpr_spill, sp_cache);
            }
            sp_cache_kill_range(sp_cache, off, mem_size_bytes(size));
        }
        MInst::StoreStackArg { size, off, .. } => {
            if mem_imm_needs_scratch(size, off as i32) {
                clear_scratch_gpr(zero_gprs, const_gprs, gpr_spill, sp_cache);
            }
            sp_cache_kill_range(sp_cache, off as i32, mem_size_bytes(size));
        }
        MInst::LdrImm { size, off, .. } | MInst::LdrSpill { size, off, .. } => {
            if size.class() != RegClass::Gpr && mem_imm_needs_scratch(size, off) {
                clear_scratch_gpr(zero_gprs, const_gprs, gpr_spill, sp_cache);
            }
        }
        MInst::LoadStackParam { size, off, .. } => {
            if size.class() != RegClass::Gpr && mem_imm_needs_scratch(size, 16 + off as i32) {
                clear_scratch_gpr(zero_gprs, const_gprs, gpr_spill, sp_cache);
            }
        }
        MInst::StrSlot { size, slot, off, .. } => {
            if mem_imm_needs_scratch(size, slot_offs[slot.index()] as i32 + off) {
                clear_scratch_gpr(zero_gprs, const_gprs, gpr_spill, sp_cache);
            }
        }
        MInst::LdrSlot { size, slot, off, .. } => {
            if size.class() != RegClass::Gpr && mem_imm_needs_scratch(size, slot_offs[slot.index()] as i32 + off) {
                clear_scratch_gpr(zero_gprs, const_gprs, gpr_spill, sp_cache);
            }
        }
        _ => {}
    }

    // 3. Register-to-register `Mov` propagates spill cache, `const_gprs` & zero-flag cleanly (and invalidates `dst` in `sp_cache`).
    if let MInst::Mov { dst, src, class } = *inst {
        if class == RegClass::Gpr {
            let src_zero = src == PHYS_XZR || is_zero_gpr(src, *zero_gprs);
            let src_const = const_gpr_val(src, const_gprs);
            let src_spill = if src.is_phys() && (src.phys_num() as usize) < 31 {
                gpr_spill[src.phys_num() as usize]
            } else {
                None
            };
            if dst.is_phys() && (dst.phys_num() as usize) < 31 {
                let d = dst.phys_num() as usize;
                gpr_spill[d] = src_spill;
                const_gprs[d] = src_const;
                if src_zero {
                    *zero_gprs |= 1u32 << d;
                } else {
                    *zero_gprs &= !(1u32 << d);
                }
                sp_cache_kill_reg(sp_cache, dst.phys_num(), true);
            }
        } else {
            let src_spill = if src.is_phys() && (src.phys_num() as usize) < 32 {
                fpr_spill[src.phys_num() as usize]
            } else {
                None
            };
            if dst.is_phys() && (dst.phys_num() as usize) < 32 {
                fpr_spill[dst.phys_num() as usize] = src_spill;
                sp_cache_kill_reg(sp_cache, dst.phys_num(), false);
            }
        }
        return;
    }

    // 4. Clear every explicit destination register.
    for_each_phys_def(inst, |r, is_gpr| {
        if is_gpr {
            if (r as usize) < 31 {
                gpr_spill[r as usize] = None;
                const_gprs[r as usize] = None;
                *zero_gprs &= !(1u32 << r);
                sp_cache_kill_reg(sp_cache, r, true);
            }
        } else if (r as usize) < 32 {
            fpr_spill[r as usize] = None;
            sp_cache_kill_reg(sp_cache, r, false);
        }
    });

    // 5. Record newly established zero/constant GPRs, spill-slot bindings, and `[sp, #off]` stack-slot bindings!
    match *inst {
        MInst::MovImm { dst, is64, val } if dst.is_phys() && (dst.phys_num() as usize) < 31 => {
            let norm = if is64 { val } else { val & 0xFFFF_FFFF };
            const_gprs[dst.phys_num() as usize] = Some(norm);
            if norm == 0 {
                *zero_gprs |= 1u32 << dst.phys_num();
            }
        }
        MInst::LdrSpill { dst, size, off } if dst.is_phys() => {
            if size.class() == RegClass::Gpr {
                if (dst.phys_num() as usize) < 31 {
                    gpr_spill[dst.phys_num() as usize] = Some((off, size));
                }
            } else if (dst.phys_num() as usize) < 32 {
                fpr_spill[dst.phys_num() as usize] = Some((off, size));
            }
        }
        MInst::StrSpill { src, size, off } => {
            let sz = mem_size_bytes(size);
            for slot in gpr_spill.iter_mut() {
                if let Some((o2, s2)) = *slot
                    && o2 < off + sz
                    && off < o2 + mem_size_bytes(s2)
                {
                    *slot = None;
                }
            }
            for slot in fpr_spill.iter_mut() {
                if let Some((o2, s2)) = *slot
                    && o2 < off + sz
                    && off < o2 + mem_size_bytes(s2)
                {
                    *slot = None;
                }
            }
            if src != PHYS_XZR && src.is_phys() {
                if size.class() == RegClass::Gpr {
                    if (src.phys_num() as usize) < 31 {
                        gpr_spill[src.phys_num() as usize] = Some((off, size));
                    }
                } else if (src.phys_num() as usize) < 32 {
                    fpr_spill[src.phys_num() as usize] = Some((off, size));
                }
            }
        }
        MInst::StrSlot { src, size, slot, off } => {
            let sp_off = slot_offs[slot.index()] as i32 + off;
            sp_cache_kill_range(sp_cache, sp_off, mem_size_bytes(size));
            sp_cache_insert(sp_cache, sp_off, size, src);
        }
        MInst::StrImm { src, size, base, off } if base == PHYS_SP => {
            sp_cache_kill_range(sp_cache, off, mem_size_bytes(size));
            sp_cache_insert(sp_cache, off, size, src);
        }
        MInst::StpImm { src1, src2, size, base, off } if base == PHYS_SP => {
            let stride = mem_size_bytes(size);
            sp_cache_kill_range(sp_cache, off, stride * 2);
            sp_cache_insert(sp_cache, off, size, src1);
            sp_cache_insert(sp_cache, off + stride, size, src2);
        }
        MInst::LdrSlot { dst, size, slot, off } if is_full_width_forward_size(size) => {
            let sp_off = slot_offs[slot.index()] as i32 + off;
            sp_cache_insert(sp_cache, sp_off, size, dst);
        }
        MInst::LdrImm { dst, size, base, off } if base == PHYS_SP && is_full_width_forward_size(size) => {
            sp_cache_insert(sp_cache, off, size, dst);
        }
        MInst::LdpImm { dst1, dst2, size, base, off } if base == PHYS_SP && is_full_width_forward_size(size) => {
            let stride = mem_size_bytes(size);
            sp_cache_insert(sp_cache, off, size, dst1);
            sp_cache_insert(sp_cache, off + stride, size, dst2);
        }
        _ => {}
    }
}

/// Returns `Some(bits)` (`8`, `16`, or `32`) if `LogicImm(And, is64, enc)` is a pure low-bit mask (`0xFF`, `0xFFFF`, `0xFFFF_FFFF`).
#[inline]
fn logic_and_low_mask_bits(is64: bool, enc: u32) -> Option<u8> {
    if (!is64 && enc == 0x0007) || (is64 && enc == 0x1007) {
        Some(8)
    } else if (!is64 && enc == 0x000F) || (is64 && enc == 0x100F) {
        Some(16)
    } else if is64 && enc == 0x101F {
        Some(32)
    } else {
        None
    }
}

/// Returns `(dst, max_active_low_bits)` if `inst` guarantees all bits above `max_active_low_bits` in `dst` are zero.
#[inline]
fn inst_zext_width(inst: &MInst) -> Option<(VReg, u8)> {
    match *inst {
        MInst::Cset { dst, .. } => Some((dst, 1)),
        MInst::LdrImm { dst, size, .. }
        | MInst::LdrReg { dst, size, .. }
        | MInst::LdrSlot { dst, size, .. }
        | MInst::LdrSpill { dst, size, .. }
        | MInst::LoadStackParam { dst, size, .. } => match size {
            MemSize::U8 => Some((dst, 8)),
            MemSize::U16 => Some((dst, 16)),
            MemSize::U32 => Some((dst, 32)),
            _ => None,
        },
        MInst::Extend { dst, src_bits, signed: false, .. } => Some((dst, src_bits)),
        MInst::Bitfield { dst, signed: false, width, .. } => Some((dst, width)),
        MInst::MovImm { dst, is64, val } => {
            let v = if is64 { val } else { val & 0xFFFF_FFFF };
            Some((dst, (64 - v.leading_zeros()) as u8))
        }
        MInst::LogicImm { dst, is64, op: AluOp::And, enc, .. } => {
            if let Some(mb) = logic_and_low_mask_bits(is64, enc) {
                Some((dst, mb))
            } else if !is64 {
                Some((dst, 32))
            } else {
                None
            }
        }
        MInst::IntUn { dst, op: IntUnOp::Clz, .. } => Some((dst, 7)),
        MInst::IntUn { dst, is64: false, .. }
        | MInst::AluShift { dst, is64: false, .. }
        | MInst::AddSubImm { dst, is64: false, .. }
        | MInst::AddSubImmFlags { dst, is64: false, .. }
        | MInst::LogicImm { dst, is64: false, .. }
        | MInst::Mul { dst, is64: false, .. }
        | MInst::MAdd { dst, is64: false, .. }
        | MInst::Div { dst, is64: false, .. }
        | MInst::ShiftReg { dst, is64: false, .. }
        | MInst::ShiftImm { dst, is64: false, .. }
        | MInst::CSel { dst, is64: false, .. }
        | MInst::AddSubFlags { dst, is64: false, .. }
        | MInst::AdcSbc { dst, is64: false, .. }
        | MInst::FltToInt { dst, dst_64: false, .. }
        | MInst::FMovGpr { dst, is64: false, to_fpr: false, .. } => Some((dst, 32)),
        _ => None,
    }
}

/// Whole-block redundant unsigned `Extend` & `LogicImm(And, #0xFF/#0xFFFF/#0xFFFF_FFFF)` elimination!
/// Tracks the guaranteed zero-extended bit-width of every physical GPR (`0..31`) across the entire basic block
/// (not just the immediately preceding instruction!), deleting no-op in-place masks/extends and folding
/// cross-register redundant extends into 0-cycle register-renamer `Mov`.
fn eliminate_redundant_zext(insts: &mut Vec<MInst>, slot_offs: &[u32]) {
    if insts.len() < 2 {
        return;
    }
    let mut zext_bits = [64u8; 31];
    let mut w = 0usize;
    for r in 0..insts.len() {
        let mut inst = std::mem::replace(&mut insts[r], MInst::Nop);
        let known = |reg: VReg, zb: &[u8; 31]| -> u8 {
            if reg == PHYS_XZR {
                0
            } else if reg.is_phys() && (reg.phys_num() as usize) < 31 {
                zb[reg.phys_num() as usize]
            } else {
                64
            }
        };

        let mut drop_inst = false;
        match inst {
            MInst::Extend { dst, src_bits, signed: false, src, .. } if known(src, &zext_bits) <= src_bits => {
                if dst == src {
                    drop_inst = true;
                } else {
                    inst = MInst::Mov { dst, src, class: RegClass::Gpr };
                }
            }
            MInst::LogicImm { dst, is64, op: AluOp::And, lhs, enc } => {
                if let Some(mb) = logic_and_low_mask_bits(is64, enc)
                    && known(lhs, &zext_bits) <= mb
                {
                    if dst == lhs {
                        drop_inst = true;
                    } else {
                        inst = MInst::Mov { dst, src: lhs, class: RegClass::Gpr };
                    }
                }
            }
            _ => {}
        }

        if drop_inst {
            continue;
        }

        // Update `zext_bits` soundly across calls, implicit scratch clobbers, copies, and GPR defs.
        if matches!(inst, MInst::Call { .. } | MInst::TlsAddr { .. }) {
            zext_bits[..=18].fill(64);
        }
        let clobbers_scratch = match inst {
            MInst::SlotCopy { .. }
            | MInst::MemCpy { .. }
            | MInst::IntOvf { .. }
            | MInst::MulH { .. }
            | MInst::AtomicRmw { .. }
            | MInst::AtomicCas { .. } => true,
            MInst::LdrImm { size, off, .. }
            | MInst::StrImm { size, off, .. }
            | MInst::LdrSpill { size, off, .. }
            | MInst::StrSpill { size, off, .. } => mem_imm_needs_scratch(size, off),
            MInst::LdrSlot { size, slot, off, .. } | MInst::StrSlot { size, slot, off, .. } => {
                mem_imm_needs_scratch(size, slot_offs[slot.index()] as i32 + off)
            }
            MInst::LoadStackParam { size, off, .. } => mem_imm_needs_scratch(size, 16 + off as i32),
            MInst::StoreStackArg { size, off, .. } => mem_imm_needs_scratch(size, off as i32),
            _ => false,
        };
        if clobbers_scratch {
            zext_bits[15] = 64;
            zext_bits[16] = 64;
            zext_bits[17] = 64;
        }

        if let MInst::Mov { dst, src, class: RegClass::Gpr } = inst {
            let sk = known(src, &zext_bits);
            if dst.is_phys() && (dst.phys_num() as usize) < 31 {
                zext_bits[dst.phys_num() as usize] = sk;
            }
        } else {
            for_each_phys_def(&inst, |reg, is_gpr| {
                if is_gpr && (reg as usize) < 31 {
                    zext_bits[reg as usize] = 64;
                }
            });
            if let Some((dst, bits)) = inst_zext_width(&inst)
                && dst.is_phys()
                && (dst.phys_num() as usize) < 31
            {
                zext_bits[dst.phys_num() as usize] = bits;
            } else if let MInst::LdpImm { dst1, dst2, size: MemSize::U32, .. } = inst {
                if dst1.is_phys() && (dst1.phys_num() as usize) < 31 {
                    zext_bits[dst1.phys_num() as usize] = 32;
                }
                if dst2.is_phys() && (dst2.phys_num() as usize) < 31 {
                    zext_bits[dst2.phys_num() as usize] = 32;
                }
            }
        }

        insts[w] = inst;
        w += 1;
    }
    insts.truncate(w);
}

/// True if `inst` is guaranteed to have zero-extended `reg` across all 64 bits to at most `bits` (`8`, `16`, or `32`).
#[inline]
fn defines_zext_bits(inst: &MInst, reg: VReg, bits: u8) -> bool {
    match *inst {
        MInst::Cset { dst, .. } if dst == reg => true,
        MInst::LdrImm { dst, size, .. } | MInst::LdrReg { dst, size, .. } | MInst::LdrSlot { dst, size, .. }
            if dst == reg =>
        {
            match size {
                MemSize::U8 => true,
                MemSize::U16 => bits >= 16,
                MemSize::U32 => bits >= 32,
                _ => false,
            }
        }
        MInst::Extend { dst, src_bits, signed: false, .. } if dst == reg => src_bits <= bits,
        MInst::Bitfield { dst, signed: false, width, .. } if dst == reg => width <= bits,
        MInst::MovImm { dst, is64, val } if dst == reg => {
            let v = if is64 { val } else { val & 0xFFFF_FFFF };
            let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
            (v & !mask) == 0
        }
        MInst::IntUn { dst, op: IntUnOp::Clz, .. } if dst == reg => bits >= 8,
        MInst::IntUn { dst, is64: false, .. }
        | MInst::AluShift { dst, is64: false, .. }
        | MInst::AddSubImm { dst, is64: false, .. }
        | MInst::AddSubImmFlags { dst, is64: false, .. }
        | MInst::LogicImm { dst, is64: false, .. }
        | MInst::Mul { dst, is64: false, .. }
        | MInst::MAdd { dst, is64: false, .. }
        | MInst::Div { dst, is64: false, .. }
        | MInst::ShiftReg { dst, is64: false, .. }
        | MInst::ShiftImm { dst, is64: false, .. }
        | MInst::CSel { dst, is64: false, .. }
            if dst == reg =>
        {
            bits >= 32
        }
        _ => false,
    }
}

#[inline]
fn inst_touches_flags_or_barrier(inst: &MInst) -> bool {
    matches!(
        inst,
        MInst::CmpReg { .. }
            | MInst::CmpImm { .. }
            | MInst::TstImm { .. }
            | MInst::TstReg { .. }
            | MInst::FCmp { .. }
            | MInst::AddSubFlags { .. }
            | MInst::AddSubImmFlags { .. }
            | MInst::AdcSbc { .. }
            | MInst::Cset { .. }
            | MInst::CSel { .. }
            | MInst::FCSel { .. }
            | MInst::IntOvf { .. }
            | MInst::Call { .. }
            | MInst::TlsAddr { .. }
            | MInst::Jump(_)
            | MInst::BCond { .. }
            | MInst::Cbz { .. }
            | MInst::Tbz { .. }
            | MInst::Ret { .. }
            | MInst::TailCall { .. }
            | MInst::Trap
            | MInst::ParCopy(_)
    )
}

/// Fuses a preceding `sub d, a, b` + `cmp a, b` (or `sub d, a, #imm` + `cmp a, #imm`) within a 4-insn window
/// into a single flag-setting `subs d, a, b` / `subs d, a, #imm` (eliminating 1 insn per `checked_sub` / `Arena::alloc`!).
fn try_fuse_sub_cmp(out: &mut [MInst], cmp: &MInst, slot_offs: &[u32]) -> bool {
    let lo = out.len().saturating_sub(4);
    match *cmp {
        MInst::CmpReg { is64, lhs: a, rhs: b, amt: 0, .. } if a.is_phys() && b.is_phys() => {
            let a_num = a.phys_num();
            let b_num = b.phys_num();
            for j in (lo..out.len()).rev() {
                if let MInst::AluShift { dst: d, is64: s64, op: AluOp::Sub, lhs: a2, rhs: b2, amt: 0, .. } = out[j]
                    && s64 == is64
                    && a2 == a
                    && b2 == b
                    && d != a
                    && d != b
                    && d.is_phys()
                {
                    out[j] = MInst::AddSubFlags { dst: d, is64, is_sub: true, lhs: a, rhs: b };
                    return true;
                }
                if inst_touches_flags_or_barrier(&out[j]) {
                    break;
                }
                let mut clobbers_ab = false;
                for_each_phys_def(&out[j], |r, is_gpr| {
                    if is_gpr && ((a_num < 31 && r == a_num) || (b_num < 31 && r == b_num)) {
                        clobbers_ab = true;
                    }
                });
                if !clobbers_ab
                    && ((15..=17).contains(&a_num) || (15..=17).contains(&b_num))
                    && inst_clobbers_scratch_gpr(&out[j], slot_offs)
                {
                    clobbers_ab = true;
                }
                if clobbers_ab {
                    break;
                }
            }
            false
        }
        MInst::CmpImm { is64, lhs: a, imm12, is_cmn: false } if a.is_phys() && a.phys_num() < 31 && imm12 > 0 => {
            let a_num = a.phys_num();
            for j in (lo..out.len()).rev() {
                if let MInst::AddSubImm { dst: d, is64: s64, is_sub: true, lhs: a2, imm12: i2, shift12: false } = out[j]
                    && s64 == is64
                    && a2 == a
                    && i2 == imm12
                    && d != a
                    && d.is_phys()
                    && d.phys_num() < 31
                {
                    out[j] = MInst::AddSubImmFlags { dst: d, is64, is_sub: true, lhs: a, imm12, shift12: false };
                    return true;
                }
                if inst_touches_flags_or_barrier(&out[j]) {
                    break;
                }
                let mut clobbers_a = false;
                for_each_phys_def(&out[j], |r, is_gpr| {
                    if is_gpr && r == a_num {
                        clobbers_a = true;
                    }
                });
                if !clobbers_a && (15..=17).contains(&a_num) && inst_clobbers_scratch_gpr(&out[j], slot_offs) {
                    clobbers_a = true;
                }
                if clobbers_a {
                    break;
                }
            }
            false
        }
        _ => false,
    }
}

/// Returns `Some((dst, size, base, off))` if `inst` is a pairable load (general `[base, #off]` or `[sp, #off]`).
#[inline]
fn as_pairable_ldr(inst: &MInst, slot_offs: &[u32]) -> Option<(VReg, MemSize, VReg, i32)> {
    match *inst {
        MInst::LdrImm { dst, size, base, off } => Some((dst, size, base, off)),
        MInst::LdrSlot { dst, size, slot, off } => {
            Some((dst, size, PHYS_SP, slot_offs[slot.index()] as i32 + off))
        }
        MInst::LdrSpill { dst, size, off } => Some((dst, size, PHYS_SP, off)),
        _ => None,
    }
}

/// Returns `Some((src, size, base, off))` if `inst` is a pairable store (general `[base, #off]` or `[sp, #off]`).
#[inline]
fn as_pairable_str(inst: &MInst, slot_offs: &[u32]) -> Option<(VReg, MemSize, VReg, i32)> {
    match *inst {
        MInst::StrImm { src, size, base, off } => Some((src, size, base, off)),
        MInst::StrSlot { src, size, slot, off } => {
            Some((src, size, PHYS_SP, slot_offs[slot.index()] as i32 + off))
        }
        MInst::StrSpill { src, size, off } => Some((src, size, PHYS_SP, off)),
        MInst::StoreStackArg { src, size, off } => Some((src, size, PHYS_SP, off as i32)),
        _ => None,
    }
}

#[inline]
fn is_multi_word_mov_imm(val: u64, is64: bool) -> bool {
    let v = if is64 { val } else { val & 0xFFFF_FFFF };
    let chunks = if is64 { 4 } else { 2 };
    let mut nz = 0u32;
    let mut iz = 0u32;
    for i in 0..chunks {
        let hw = ((v >> (i * 16)) & 0xFFFF) as u16;
        if hw != 0 {
            nz += 1;
        }
        if hw != 0xFFFF {
            iz += 1;
        }
    }
    nz.min(iz) >= 2 && crate::isel::encode_logical_imm(v, is64).is_none()
}

/// Computes `unique_pred[bi] = Some(p)` iff `bi > 0`, `bi` is NOT a landing pad, `p < bi`, `p` is the SOLE
/// incoming CFG edge to `bi` (counting all branches, jumps, lpads, and implicit fallthroughs), AND `p` has
/// no GPR-defining instructions after its first branch (so `p`'s exit register state matches every outgoing edge).
fn compute_unique_pred_a64(mf: &MFunc) -> Vec<Option<usize>> {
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
            match *inst {
                MInst::Jump(t) => {
                    saw_branch = true;
                    add_edge(&mut pred, bi, t as usize);
                }
                MInst::BCond { target, .. } | MInst::Cbz { target, .. } | MInst::Tbz { target, .. } => {
                    saw_branch = true;
                    add_edge(&mut pred, bi, target as usize);
                }
                MInst::Call { lpad: Some(lp), .. } => {
                    let lpi = lp as usize;
                    if lpi < nb {
                        is_lpad[lpi] = true;
                        pred[lpi] = MULTI;
                    }
                    if saw_branch {
                        clean_pred[bi] = false;
                    }
                }
                _ => {
                    if saw_branch {
                        let mut defs = false;
                        for_each_phys_def(inst, |_, is_gpr| {
                            if is_gpr {
                                defs = true;
                            }
                        });
                        if defs
                            || matches!(
                                inst,
                                MInst::Call { .. } | MInst::TlsAddr { .. } | MInst::ParCopy(_) | MInst::StrSpill { .. }
                            )
                        {
                            clean_pred[bi] = false;
                        }
                    }
                }
            }
        }
        let falls_through = !matches!(
            insts.last(),
            Some(MInst::Jump(_) | MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap)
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum LastCmpA64 {
    Imm { is64: bool, is_cmn: bool, lhs: u8, imm12: u16 },
    Reg { is64: bool, lhs: u8, rhs: u8, shift: ShiftKind, amt: u8 },
}

/// Verified allowlist of ARM64 instructions that NEVER modify NZCV condition flags.
#[inline]
fn preserves_nzcv_a64(inst: &MInst) -> bool {
    matches!(
        inst,
        MInst::Nop
            | MInst::Mov { .. }
            | MInst::MovImm { .. }
            | MInst::SlotAddr { .. }
            | MInst::ParamAddr { .. }
            | MInst::GlobalAddr { .. }
            | MInst::AluShift { .. }
            | MInst::AddExt { .. }
            | MInst::AddSubImm { .. }
            | MInst::LogicImm { .. }
            | MInst::Mul { .. }
            | MInst::MAdd { .. }
            | MInst::MulH { .. }
            | MInst::Div { .. }
            | MInst::ShiftReg { .. }
            | MInst::ShiftImm { .. }
            | MInst::Bitfield { .. }
            | MInst::IntUn { .. }
            | MInst::Extend { .. }
            | MInst::Cset { .. }
            | MInst::CSel { .. }
            | MInst::FCSel { .. }
            | MInst::LdrImm { .. }
            | MInst::LdrReg { .. }
            | MInst::LdrSlot { .. }
            | MInst::LdrSpill { .. }
            | MInst::LoadStackParam { .. }
            | MInst::LdpImm { .. }
            | MInst::StrImm { .. }
            | MInst::StrReg { .. }
            | MInst::StrSlot { .. }
            | MInst::StrSpill { .. }
            | MInst::StoreStackArg { .. }
            | MInst::StpImm { .. }
            | MInst::FMovGpr { .. }
            | MInst::FltBin { .. }
            | MInst::FltUn { .. }
            | MInst::FMAdd { .. }
            | MInst::IntToFlt { .. }
            | MInst::FltToInt { .. }
            | MInst::FpCvt { .. }
            | MInst::BCond { .. }
            | MInst::Cbz { .. }
            | MInst::Tbz { .. }
    )
}

/// Deletes redundant back-to-back `CmpImm`/`CmpReg` separated only by flag-preserving instructions (e.g.
/// `cmp w9, #0; csel x20, ...; cmp w9, #0; csel x19, ...` in `CtxtInterners::intern_ty` / `Option` selects!).
fn eliminate_redundant_cmp_a64(insts: &mut Vec<MInst>, slot_offs: &[u32]) {
    if insts.len() < 2 {
        return;
    }
    let mut last: Option<LastCmpA64> = None;
    let mut any_del = false;
    for inst in insts.iter_mut() {
        let cur = match *inst {
            MInst::CmpImm { is64, is_cmn, lhs, imm12 } if lhs.is_phys() && lhs.phys_num() < 31 => {
                Some(LastCmpA64::Imm { is64, is_cmn, lhs: lhs.phys_num(), imm12 })
            }
            MInst::CmpReg { is64, lhs, rhs, shift, amt }
                if lhs.is_phys() && rhs.is_phys() && lhs.phys_num() < 31 =>
            {
                Some(LastCmpA64::Reg { is64, lhs: lhs.phys_num(), rhs: rhs.phys_num(), shift, amt })
            }
            _ => None,
        };
        if let Some(c) = cur {
            if last == Some(c) {
                *inst = MInst::Nop;
                any_del = true;
            } else {
                last = Some(c);
            }
            continue;
        }
        if let Some(prev) = last {
            if !preserves_nzcv_a64(inst) {
                last = None;
                continue;
            }
            let mut kills = false;
            let check = |r: u8| match prev {
                LastCmpA64::Imm { lhs, .. } => r == lhs,
                LastCmpA64::Reg { lhs, rhs, .. } => r == lhs || (rhs < 31 && r == rhs),
            };
            for_each_phys_def(inst, |r, is_gpr| {
                if is_gpr && check(r) {
                    kills = true;
                }
            });
            if !kills && inst_clobbers_scratch_gpr(inst, slot_offs) && (check(15) || check(16) || check(17)) {
                kills = true;
            }
            if kills {
                last = None;
            }
        }
    }
    if any_del {
        insts.retain(|i| !matches!(i, MInst::Nop));
    }
}

/// Deletes SwissTable SWAR `sub t, r, r, lsr #7; orr d, r, t` (`0x00`/`0x80` -> `0x00`/`0xFF` byte expansion)
/// whenever `r` is produced by `and r, _, #0x8080_8080_8080_8080`, `t` is dead, and EVERY use of `d` (either in
/// this block OR across a 1-hop `cbz d, miss` fallthrough/jump block!) is invariant under `r -> r | (r-(r>>7))`:
/// `cbz`/`cbnz`, `cmp #0` (with `Eq`/`Ne` only), or `rbit u, d; clz u, u; lsr _, u, #3` (`trailing_zeros >> 3`)!
fn elim_swisstable_swar_00_ff(mf: &mut MFunc, live_in_gpr: &[u32]) {
    let Some(enc_8080) = crate::isel::encode_logical_imm(0x8080_8080_8080_8080, true) else {
        return;
    };
    let nb = mf.blocks.len();
    let get_live = |t: u32| live_in_gpr.get(t as usize).copied().unwrap_or(0xFFFF_FFFF);

    // Checks whether `insts[start..]` uses GPR `reg` ONLY via `cbz`/`cbnz` or `rbit+clz+lsr #3` before killing `reg`
    // (or exiting to a single fallthrough/jump block when `allow_hop` is true and all other branch targets kill `reg`).
    fn uses_only_zero_or_tz_div8(
        blocks: &[crate::isel::MBlock],
        bi: usize,
        start: usize,
        reg: u8,
        get_live: &impl Fn(u32) -> u32,
        allow_hop: bool,
    ) -> bool {
        let insts = &blocks[bi].insts;
        let bit = 1u32 << reg;
        let mut i = start;
        let mut falls_through = true;
        let mut hop_target: Option<usize> = None;
        while i < insts.len() {
            let inst = &insts[i];
            if matches!(inst, MInst::Nop) {
                i += 1;
                continue;
            }
            // Check if `inst` reads `reg`.
            let mut reads_reg = false;
            for_each_gpr_use(inst, |r| {
                if r == reg {
                    reads_reg = true;
                }
            });
            match *inst {
                MInst::Ret { ret_gpr_mask, .. } => {
                    if (ret_gpr_mask as u32 & bit) != 0 {
                        return false;
                    }
                    return true;
                }
                MInst::TailCall { arg_gpr_mask, .. } => {
                    if reads_reg || (arg_gpr_mask as u32 & bit) != 0 {
                        return false;
                    }
                    return true;
                }
                MInst::Trap => return true,
                MInst::Jump(t) => {
                    falls_through = false;
                    if (get_live(t) & bit) != 0 {
                        if !allow_hop || hop_target.is_some() || (t as usize) >= blocks.len() || (t as usize) == bi {
                            return false;
                        }
                        hop_target = Some(t as usize);
                    }
                    break;
                }
                MInst::BCond { target, .. } | MInst::Tbz { target, .. } => {
                    if reads_reg {
                        return false;
                    }
                    if (get_live(target) & bit) != 0 {
                        return false;
                    }
                    i += 1;
                    continue;
                }
                MInst::Cbz { reg: cr, is64: true, target, .. } if cr == VReg::phys(reg) => {
                    if (get_live(target) & bit) != 0 {
                        return false;
                    }
                    i += 1;
                    continue;
                }
                MInst::Call { arg_gpr_mask, lpad, .. } => {
                    if reads_reg || (arg_gpr_mask as u32 & bit) != 0 {
                        return false;
                    }
                    if let Some(lp) = lpad
                        && (get_live(lp) & bit) != 0
                    {
                        return false;
                    }
                    if reg < 19 {
                        // Caller-saved `reg` is dead across `Call`!
                        return true;
                    }
                    i += 1;
                    continue;
                }
                MInst::ParCopy(_) => return false,
                _ => {}
            }
            if reads_reg {
                // Allowed read pattern: `rbit u, reg; clz u2, u; lsr sd, u2, #3` (32-bit or 64-bit `lsr #3`,
                // with `sd` equal to `u2` OR `u2` dead after `lsr`, e.g. retargeted `lsr w0, w9, #3`!).
                if let MInst::IntUn { dst: u, is64: true, op: IntUnOp::Rbit, src, .. } = *inst
                    && src == VReg::phys(reg)
                    && u.is_phys()
                    && i + 2 < insts.len()
                    && let MInst::IntUn { dst: u2, is64: true, op: IntUnOp::Clz, src: csrc, .. } = insts[i + 1]
                    && csrc == u
                    && u2 == u
                    && let MInst::ShiftImm { dst: sd, kind: 1, lhs: ssrc, amt: 3, .. } = insts[i + 2]
                    && ssrc == u2
                {
                    if sd == u2 {
                        if u.phys_num() == reg {
                            return true;
                        }
                        i += 3;
                        continue;
                    }
                    // `sd != u2`: safe iff `u2` is dead after `insts[i + 2]`!
                    let u2_r = u2.phys_num();
                    let u2_bit = 1u32 << u2_r;
                    let mut u2_dead = true;
                    let mut u2_killed = false;
                    let mut u2_falls = true;
                    for nx in &insts[i + 3..] {
                        for_each_gpr_use(nx, |ur| {
                            if ur == u2_r {
                                u2_dead = false;
                            }
                        });
                        if !u2_dead {
                            break;
                        }
                        match *nx {
                            MInst::Jump(tgt) => {
                                u2_falls = false;
                                if (get_live(tgt) & u2_bit) != 0 {
                                    u2_dead = false;
                                }
                                break;
                            }
                            MInst::BCond { target, .. } | MInst::Cbz { target, .. } | MInst::Tbz { target, .. } => {
                                if (get_live(target) & u2_bit) != 0 {
                                    u2_dead = false;
                                    break;
                                }
                            }
                            MInst::Ret { ret_gpr_mask, .. } | MInst::TailCall { arg_gpr_mask: ret_gpr_mask, .. } => {
                                u2_falls = false;
                                if (ret_gpr_mask as u32 & u2_bit) != 0 {
                                    u2_dead = false;
                                }
                                break;
                            }
                            MInst::Trap => {
                                u2_falls = false;
                                break;
                            }
                            MInst::Call { arg_gpr_mask, lpad, .. } => {
                                if (arg_gpr_mask as u32 & u2_bit) != 0
                                    || lpad.is_some_and(|lp| (get_live(lp) & u2_bit) != 0)
                                {
                                    u2_dead = false;
                                    break;
                                }
                                if u2_r < 19 {
                                    u2_killed = true;
                                    break;
                                }
                            }
                            MInst::ParCopy(_) => {
                                u2_dead = false;
                                break;
                            }
                            _ => {
                                let mut defs_u2 = false;
                                for_each_phys_def(nx, |pr, is_gpr| {
                                    if is_gpr && pr == u2_r {
                                        defs_u2 = true;
                                    }
                                });
                                if defs_u2 {
                                    u2_killed = true;
                                    break;
                                }
                            }
                        }
                    }
                    if u2_dead && !u2_killed && u2_falls && bi + 1 < blocks.len() && (get_live((bi + 1) as u32) & u2_bit) != 0 {
                        u2_dead = false;
                    }
                    if u2_dead {
                        if u.phys_num() == reg {
                            return true;
                        }
                        i += 3;
                        continue;
                    }
                }
                return false;
            }
            // If `inst` redefines `reg`, `reg` is killed -> all uses validated!
            let mut defs_reg = false;
            for_each_phys_def(inst, |r, is_gpr| {
                if is_gpr && r == reg {
                    defs_reg = true;
                }
            });
            if defs_reg {
                return true;
            }
            i += 1;
        }
        if let Some(ht) = hop_target {
            return uses_only_zero_or_tz_div8(blocks, ht, 0, reg, get_live, false);
        }
        if falls_through && bi + 1 < blocks.len() && (get_live((bi + 1) as u32) & bit) != 0 {
            if !allow_hop {
                return false;
            }
            return uses_only_zero_or_tz_div8(blocks, bi + 1, 0, reg, get_live, false);
        }
        true
    }

    let mut edits: Vec<(usize, usize)> = Vec::new();
    for bi in 0..nb {
        let insts = &mf.blocks[bi].insts;
        if insts.len() < 3 {
            continue;
        }
        for i in 2..insts.len() {
            if let MInst::AluShift { dst: d, is64: true, op: AluOp::Orr, lhs: o_lhs, rhs: o_rhs, amt: 0, .. } = insts[i]
                && let MInst::AluShift {
                    dst: t,
                    is64: true,
                    op: AluOp::Sub,
                    lhs: r,
                    rhs: r2,
                    shift: ShiftKind::Lsr,
                    amt: 7,
                } = insts[i - 1]
                && d == r
                && r == r2
                && r.is_phys()
                && r.phys_num() < 31
                && t.is_phys()
                && t.phys_num() < 31
                && t != r
                && ((o_lhs == r && o_rhs == t) || (o_lhs == t && o_rhs == r))
            {
                // Confirm `r` was produced by `LogicImm(And, r, _, 0x8080..)` within the previous 6 instructions!
                let lo = (i - 1).saturating_sub(6);
                let mut r_is_8080 = false;
                for j in (lo..i - 1).rev() {
                    if let MInst::LogicImm { dst: md, is64: true, op: AluOp::And, enc, .. } = insts[j]
                        && md == r
                        && enc == enc_8080
                    {
                        r_is_8080 = true;
                        break;
                    }
                    let mut defs_r = false;
                    for_each_phys_def(&insts[j], |pr, is_gpr| {
                        if is_gpr && pr == r.phys_num() {
                            defs_r = true;
                        }
                    });
                    if defs_r || matches!(insts[j], MInst::Call { .. } | MInst::TlsAddr { .. } | MInst::ParCopy(_)) {
                        break;
                    }
                }
                if !r_is_8080 {
                    continue;
                }
                // Verify `t` is dead after `insts[i]`!
                let t_reg = t.phys_num();
                let mut t_live = false;
                let mut t_killed = false;
                let mut falls = true;
                for nx in &insts[i + 1..] {
                    for_each_gpr_use(nx, |ur| {
                        if ur == t_reg {
                            t_live = true;
                        }
                    });
                    if t_live {
                        break;
                    }
                    match *nx {
                        MInst::Jump(tgt) => {
                            falls = false;
                            if (get_live(tgt) & (1u32 << t_reg)) != 0 {
                                t_live = true;
                            }
                            break;
                        }
                        MInst::BCond { target, .. } | MInst::Cbz { target, .. } | MInst::Tbz { target, .. } => {
                            if (get_live(target) & (1u32 << t_reg)) != 0 {
                                t_live = true;
                                break;
                            }
                        }
                        MInst::Ret { ret_gpr_mask, .. } | MInst::TailCall { arg_gpr_mask: ret_gpr_mask, .. } => {
                            falls = false;
                            if (ret_gpr_mask as u32 & (1u32 << t_reg)) != 0 {
                                t_live = true;
                            }
                            break;
                        }
                        MInst::Trap => {
                            falls = false;
                            break;
                        }
                        MInst::Call { arg_gpr_mask, lpad, .. } => {
                            if (arg_gpr_mask as u32 & (1u32 << t_reg)) != 0
                                || lpad.is_some_and(|lp| (get_live(lp) & (1u32 << t_reg)) != 0)
                            {
                                t_live = true;
                                break;
                            }
                            if t_reg < 19 {
                                t_killed = true;
                                break;
                            }
                        }
                        MInst::ParCopy(_) => {
                            t_live = true;
                            break;
                        }
                        _ => {
                            let mut defs_t = false;
                            for_each_phys_def(nx, |pr, is_gpr| {
                                if is_gpr && pr == t_reg {
                                    defs_t = true;
                                }
                            });
                            if defs_t {
                                t_killed = true;
                                break;
                            }
                        }
                    }
                }
                if !t_live && !t_killed && falls && bi + 1 < nb && (get_live((bi + 1) as u32) & (1u32 << t_reg)) != 0 {
                    t_live = true;
                }
                if !t_live && uses_only_zero_or_tz_div8(&mf.blocks, bi, i + 1, r.phys_num(), &get_live, true) {
                    edits.push((bi, i));
                }
            }
        }
    }
    for (bi, i) in edits {
        mf.blocks[bi].insts[i - 1] = MInst::Nop;
        mf.blocks[bi].insts[i] = MInst::Nop;
    }
    for blk in &mut mf.blocks {
        if blk.insts.iter().any(|i| matches!(i, MInst::Nop)) {
            blk.insts.retain(|i| !matches!(i, MInst::Nop));
        }
    }
}

pub fn run(mf: &mut MFunc) {
    run_with_opts(mf, true);
}

pub(crate) fn run_with_opts(mf: &mut MFunc, run_sched: bool) {
    let n_blocks = mf.blocks.len();
    let slot_offs = mf.slot_offs.clone();
    let unique_pred_p1 = compute_unique_pred_a64(mf);
    let mut exit_zero_gprs = vec![0u32; n_blocks];
    let mut exit_const_gprs: Vec<[Option<u64>; 31]> = vec![[None; 31]; n_blocks];
    let mut exit_gpr_spill: Vec<[Option<(i32, MemSize)>; 31]> = vec![[None; 31]; n_blocks];

    // Pass 1 & 2 per block: delete Nop, self-moves, redundant extends, fuse sign-extending loads,
    // forward store-to-load, fuse `cmp #0; b.eq/ne` -> `cbz`/`cbnz`, and pair `ldp`/`stp` (incl. stack slots/spills!).
    for bi in 0..n_blocks {
        let insts = &mut mf.blocks[bi].insts;

        // Pass 1: `xzr` zero-register folding, cross-block single-pred `LdrSpill` register caching, `[sp, #off]`
        // `StrSlot`/`StpImm` store-to-load forwarding, cleanups, extend fusion, and `cmp #0 + b.eq/ne -> cbz/cbnz`.
        let mut old = std::mem::take(insts);
        let n_old = old.len();
        let has_jump_table =
            n_old >= 3 && matches!(old.last(), Some(MInst::Trap)) && matches!(old[n_old - 2], MInst::Jump(_));
        let mut out: Vec<MInst> = Vec::with_capacity(n_old);
        let (mut zero_gprs, mut const_gprs, mut gpr_spill) = match unique_pred_p1[bi] {
            Some(p) => (exit_zero_gprs[p], exit_const_gprs[p], exit_gpr_spill[p]),
            None => (0u32, [None; 31], [None; 31]),
        };
        let mut fpr_spill: [Option<(i32, MemSize)>; 32] = [None; 32];
        let mut sp_cache: Vec<(i32, MemSize, VReg)> = Vec::with_capacity(16);

        for idx in 0..n_old {
            let mut inst = std::mem::replace(&mut old[idx], MInst::Nop);
            fold_zero_operands(&mut inst, zero_gprs);
            match inst {
                MInst::Nop => continue,
                MInst::Mov { dst, src, .. } if dst == src => continue,
                MInst::Mov { dst, src, class }
                    if matches!(out.last(), Some(MInst::Mov { dst: d2, src: s2, class: c2 }) if *d2 == src && *s2 == dst && *c2 == class) =>
                {
                    continue;
                }
                MInst::MovImm { dst, is64, val } if dst.is_phys() && (dst.phys_num() as usize) < 31 => {
                    let norm = if is64 { val } else { val & 0xFFFF_FFFF };
                    if const_gprs[dst.phys_num() as usize] == Some(norm) {
                        continue;
                    }
                    // Share multi-word immediates (`FxHash` 4-insn `mov/movk/movk/movk`, 2-insn `#0x1d870`)
                    // from any live physical GPR already holding `norm` -> 1 single 0-cycle `Mov` (often folded to 0i!).
                    let emitted = if is_multi_word_mov_imm(norm, is64)
                        && let Some(h) = (0..29u8).find(|&r| r != dst.phys_num() && const_gprs[r as usize] == Some(norm))
                    {
                        MInst::Mov { dst, src: VReg::phys(h), class: RegClass::Gpr }
                    } else {
                        MInst::MovImm { dst, is64, val }
                    };
                    update_block_state(
                        &emitted,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(emitted);
                }
                MInst::AluShift { dst, is64: true, op, lhs, rhs, .. }
                    if dst == lhs
                        && rhs == PHYS_XZR
                        && matches!(op, AluOp::Add | AluOp::Sub | AluOp::Orr | AluOp::Eor) =>
                {
                    continue;
                }
                MInst::Mul { dst, is64, lhs, rhs } => {
                    if let Some(repl) = try_strength_reduce_mul(dst, is64, lhs, rhs, &const_gprs) {
                        for ri in repl.into_iter().flatten() {
                            update_block_state(
                                &ri,
                                &slot_offs,
                                &mut zero_gprs,
                                &mut const_gprs,
                                &mut gpr_spill,
                                &mut fpr_spill,
                                &mut sp_cache,
                            );
                            out.push(ri);
                        }
                        continue;
                    }
                    let m = MInst::Mul { dst, is64, lhs, rhs };
                    update_block_state(
                        &m,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(m);
                }
                MInst::MAdd { dst, is64, is_sub, lhs, rhs, acc } => {
                    if let Some(repl) = try_strength_reduce_madd(dst, is64, is_sub, lhs, rhs, acc, &const_gprs) {
                        for ri in repl.into_iter().flatten() {
                            update_block_state(
                                &ri,
                                &slot_offs,
                                &mut zero_gprs,
                                &mut const_gprs,
                                &mut gpr_spill,
                                &mut fpr_spill,
                                &mut sp_cache,
                            );
                            out.push(ri);
                        }
                        continue;
                    }
                    let m = MInst::MAdd { dst, is64, is_sub, lhs, rhs, acc };
                    update_block_state(
                        &m,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(m);
                }
                MInst::Extend { dst, dst_64, src_bits, signed: false, src }
                    if dst == src
                        && out.last().is_some_and(|prev| defines_zext_bits(prev, dst, src_bits)) =>
                {
                    let _ = dst_64;
                    continue;
                }
                // Fuse `Ldr*(U32) + Extend(32, signed=true, dst_64=true)` -> `Ldr*(S32)` (`ldrsw xD`)
                // and `Ldr*(U8/U16) + Extend(8/16, signed=true, dst_64=false)` -> `Ldr*(S8/S16)` (`ldrsb/ldrsh wD`).
                MInst::Extend { dst, dst_64, src_bits, signed: true, src } if dst == src => {
                    let upgraded = match (dst_64, src_bits) {
                        (true, 32) => Some((MemSize::U32, MemSize::S32)),
                        (false, 16) => Some((MemSize::U16, MemSize::S16)),
                        (false, 8) => Some((MemSize::U8, MemSize::S8)),
                        _ => None,
                    };
                    if let Some((from_sz, to_sz)) = upgraded {
                        let fused_ldr = match out.last_mut() {
                            Some(MInst::LdrImm { dst: d, size, .. }) if *d == dst && *size == from_sz => {
                                *size = to_sz;
                                true
                            }
                            Some(MInst::LdrReg { dst: d, size, .. }) if *d == dst && *size == from_sz => {
                                *size = to_sz;
                                true
                            }
                            Some(MInst::LdrSlot { dst: d, size, .. }) if *d == dst && *size == from_sz => {
                                *size = to_sz;
                                true
                            }
                            _ => false,
                        };
                        if fused_ldr {
                            continue;
                        }
                    }
                    let ext = MInst::Extend { dst, dst_64, src_bits, signed: true, src };
                    update_block_state(
                        &ext,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(ext);
                }
                MInst::LdrSpill { dst, size, off } => {
                    let is_gpr = size.class() == RegClass::Gpr;
                    let cached_reg = if is_gpr {
                        if dst.is_phys() && (dst.phys_num() as usize) < 31 && gpr_spill[dst.phys_num() as usize] == Some((off, size)) {
                            Some(dst.phys_num())
                        } else {
                            gpr_spill.iter().position(|&s| s == Some((off, size))).map(|r| r as u8)
                        }
                    } else if dst.is_phys() && (dst.phys_num() as usize) < 32 && fpr_spill[dst.phys_num() as usize] == Some((off, size)) {
                        Some(dst.phys_num())
                    } else {
                        fpr_spill.iter().position(|&s| s == Some((off, size))).map(|r| r as u8)
                    };
                    if let Some(r) = cached_reg {
                        if !dst.is_phys() || dst.phys_num() != r {
                            let src = if is_gpr && is_zero_gpr(VReg::phys(r), zero_gprs) {
                                PHYS_XZR
                            } else {
                                VReg::phys(r)
                            };
                            let mv = MInst::Mov { dst, src, class: size.class() };
                            update_block_state(
                                &mv,
                                &slot_offs,
                                &mut zero_gprs,
                                &mut const_gprs,
                                &mut gpr_spill,
                                &mut fpr_spill,
                                &mut sp_cache,
                            );
                            out.push(mv);
                        }
                        continue;
                    }
                    if let Some(MInst::StrSpill { src, size: s2, off: o2 }) = out.last()
                        && *s2 == size
                        && *o2 == off
                    {
                        if dst != *src {
                            let mv = MInst::Mov { dst, src: *src, class: size.class() };
                            update_block_state(
                                &mv,
                                &slot_offs,
                                &mut zero_gprs,
                                &mut const_gprs,
                                &mut gpr_spill,
                                &mut fpr_spill,
                                &mut sp_cache,
                            );
                            out.push(mv);
                        }
                        continue;
                    }
                    let ldr = MInst::LdrSpill { dst, size, off };
                    update_block_state(
                        &ldr,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(ldr);
                }
                MInst::LdrSlot { dst, size, slot, off } => {
                    let sp_off = slot_offs[slot.index()] as i32 + off;
                    if let Some(src) = sp_cache_lookup(&sp_cache, sp_off, size) {
                        if dst != src {
                            let mv = MInst::Mov { dst, src, class: size.class() };
                            update_block_state(
                                &mv,
                                &slot_offs,
                                &mut zero_gprs,
                                &mut const_gprs,
                                &mut gpr_spill,
                                &mut fpr_spill,
                                &mut sp_cache,
                            );
                            out.push(mv);
                        }
                        continue;
                    }
                    let ldr = MInst::LdrSlot { dst, size, slot, off };
                    update_block_state(
                        &ldr,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(ldr);
                }
                MInst::LdrImm { dst, size, base, off } => {
                    if base == PHYS_SP
                        && let Some(src) = sp_cache_lookup(&sp_cache, off, size)
                    {
                        if dst != src {
                            let mv = MInst::Mov { dst, src, class: size.class() };
                            update_block_state(
                                &mv,
                                &slot_offs,
                                &mut zero_gprs,
                                &mut const_gprs,
                                &mut gpr_spill,
                                &mut fpr_spill,
                                &mut sp_cache,
                            );
                            out.push(mv);
                        }
                        continue;
                    }
                    // Only forward full-width register loads (`U64/F32/F64/V128`); narrower loads (`U8/S8/U16/S16/U32/S32`)
                    // zero/sign-extend into the destination register, which a 64-bit `Mov` would skip!
                    if is_full_width_forward_size(size)
                        && let Some(MInst::StrImm { src, size: s2, base: b2, off: o2 }) = out.last()
                        && *s2 == size
                        && *b2 == base
                        && *o2 == off
                    {
                        if dst != *src {
                            let mv = MInst::Mov { dst, src: *src, class: size.class() };
                            update_block_state(
                                &mv,
                                &slot_offs,
                                &mut zero_gprs,
                                &mut const_gprs,
                                &mut gpr_spill,
                                &mut fpr_spill,
                                &mut sp_cache,
                            );
                            out.push(mv);
                        }
                        continue;
                    }
                    // Fold `AddSubImm(d, base, ±imm12); LdrImm(d, [d, off])` -> `LdrImm(d, [base, off ± imm12])` and
                    // `SlotAddr(d, slot, off1); LdrImm(d, [d, off2])` -> `LdrSlot(d, slot, off1 + off2)` (GPR loads
                    // only, so `Ldr` overwrites `d` and the intermediate address def is dead!).
                    let mut folded_ldr: Option<MInst> = None;
                    if size.class() == RegClass::Gpr && dst == base && dst.is_phys() && dst.phys_num() < 31 {
                        match out.last() {
                            Some(&MInst::AddSubImm {
                                dst: ad,
                                is64: true,
                                is_sub,
                                lhs: ab,
                                imm12,
                                shift12: false,
                            }) if ad == dst && ab.is_phys() => {
                                let delta = if is_sub { -(imm12 as i32) } else { imm12 as i32 };
                                if let Some(new_off) = off.checked_add(delta)
                                    && !mem_imm_needs_scratch(size, new_off)
                                {
                                    out.pop();
                                    folded_ldr = Some(MInst::LdrImm { dst, size, base: ab, off: new_off });
                                }
                            }
                            Some(&MInst::SlotAddr { dst: sd, slot, off: soff }) if sd == dst => {
                                if let Some(new_off) = soff.checked_add(off)
                                    && !mem_imm_needs_scratch(
                                        size,
                                        slot_offs[slot.index()] as i32 + new_off,
                                    )
                                {
                                    out.pop();
                                    folded_ldr = Some(MInst::LdrSlot { dst, size, slot, off: new_off });
                                }
                            }
                            _ => {}
                        }
                    }
                    let ldr = folded_ldr.unwrap_or(MInst::LdrImm { dst, size, base, off });
                    update_block_state(
                        &ldr,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(ldr);
                }
                MInst::LdpImm { dst1, dst2, size, base, off } => {
                    if base == PHYS_SP && is_full_width_forward_size(size) {
                        let stride = mem_size_bytes(size);
                        if let (Some(s1), Some(s2)) =
                            (sp_cache_lookup(&sp_cache, off, size), sp_cache_lookup(&sp_cache, off + stride, size))
                        {
                            let cls = size.class();
                            if dst1 != s2 {
                                if dst1 != s1 {
                                    let mv = MInst::Mov { dst: dst1, src: s1, class: cls };
                                    update_block_state(
                                        &mv,
                                        &slot_offs,
                                        &mut zero_gprs,
                                        &mut const_gprs,
                                        &mut gpr_spill,
                                        &mut fpr_spill,
                                        &mut sp_cache,
                                    );
                                    out.push(mv);
                                }
                                if dst2 != s2 {
                                    let mv = MInst::Mov { dst: dst2, src: s2, class: cls };
                                    update_block_state(
                                        &mv,
                                        &slot_offs,
                                        &mut zero_gprs,
                                        &mut const_gprs,
                                        &mut gpr_spill,
                                        &mut fpr_spill,
                                        &mut sp_cache,
                                    );
                                    out.push(mv);
                                }
                                continue;
                            } else if dst2 != s1 {
                                if dst2 != s2 {
                                    let mv = MInst::Mov { dst: dst2, src: s2, class: cls };
                                    update_block_state(
                                        &mv,
                                        &slot_offs,
                                        &mut zero_gprs,
                                        &mut const_gprs,
                                        &mut gpr_spill,
                                        &mut fpr_spill,
                                        &mut sp_cache,
                                    );
                                    out.push(mv);
                                }
                                if dst1 != s1 {
                                    let mv = MInst::Mov { dst: dst1, src: s1, class: cls };
                                    update_block_state(
                                        &mv,
                                        &slot_offs,
                                        &mut zero_gprs,
                                        &mut const_gprs,
                                        &mut gpr_spill,
                                        &mut fpr_spill,
                                        &mut sp_cache,
                                    );
                                    out.push(mv);
                                }
                                continue;
                            }
                        }
                    }
                    let ldp = MInst::LdpImm { dst1, dst2, size, base, off };
                    update_block_state(
                        &ldp,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(ldp);
                }
                // Fold `cmp xR, #0; csel xD, xzr, xR, eq` (or `csel xD, xR, xzr, ne`): `x == 0 ? 0 : x` is identically `x`!
                MInst::CSel { dst, is64: true, op: crate::isel::CsOp::Csel, cond, tval, fval }
                    if let Some(&MInst::CmpImm { is64: true, is_cmn: false, lhs, imm12: 0 }) = out.last()
                        && lhs.is_phys()
                        && lhs.phys_num() < 31
                        && ((cond == Cond::Eq && tval == PHYS_XZR && fval == lhs)
                            || (cond == Cond::Ne && tval == lhs && fval == PHYS_XZR)) =>
                {
                    let next_reads_nzcv = old.get(idx + 1).is_some_and(|ni| {
                        matches!(
                            ni,
                            MInst::BCond { .. }
                                | MInst::Cset { .. }
                                | MInst::CSel { .. }
                                | MInst::FCSel { .. }
                                | MInst::AdcSbc { .. }
                        )
                    });
                    if !next_reads_nzcv {
                        out.pop();
                    }
                    if dst != lhs {
                        let mv = MInst::Mov { dst, src: lhs, class: RegClass::Gpr };
                        update_block_state(
                            &mv,
                            &slot_offs,
                            &mut zero_gprs,
                            &mut const_gprs,
                            &mut gpr_spill,
                            &mut fpr_spill,
                            &mut sp_cache,
                        );
                        out.push(mv);
                    }
                }
                MInst::CmpReg { .. } | MInst::CmpImm { .. } if try_fuse_sub_cmp(&mut out, &inst, &slot_offs) => {
                    continue;
                }
                // Fuse `AluShift(Add/Sub, amt=0) + CmpImm(#0) + BCond(Eq/Ne)` -> `AddSubFlags(adds/subs) + BCond`
                // (1 macro-fused uop on Apple Silicon!), or `CmpImm(#0) + BCond(Eq/Ne)` -> `Cbz`/`Cbnz` whenever
                // `BCond` is at the end of the block (followed only by optional `Jump`, so NZCV is dead!).
                MInst::BCond { cond, target }
                    if matches!(cond, Cond::Eq | Cond::Ne)
                        && idx + 2 >= n_old
                        && let Some(&MInst::CmpImm { is64, lhs, imm12: 0, is_cmn: false }) = out.last() =>
                {
                    out.pop();
                    if let Some(&MInst::AluShift { dst, is64: a64, op, lhs: al, rhs: ar, amt: 0, .. }) = out.last()
                        && dst == lhs
                        && a64 == is64
                        && matches!(op, AluOp::Add | AluOp::Sub)
                    {
                        out.pop();
                        out.push(MInst::AddSubFlags {
                            dst,
                            is64,
                            is_sub: op == AluOp::Sub,
                            lhs: al,
                            rhs: ar,
                        });
                        out.push(MInst::BCond { cond, target });
                    } else if let Some(&MInst::AddSubImm { dst, is64: a64, is_sub, lhs: al, imm12, shift12 }) = out.last()
                        && dst == lhs
                        && a64 == is64
                        && dst.is_phys()
                        && dst.phys_num() < 31
                        && al.is_phys()
                        && al.phys_num() < 31
                    {
                        out.pop();
                        out.push(MInst::AddSubImmFlags { dst, is64, is_sub, lhs: al, imm12, shift12 });
                        out.push(MInst::BCond { cond, target });
                    } else {
                        out.push(MInst::Cbz { reg: lhs, is64, nonzero: cond == Cond::Ne, target });
                    }
                }
                MInst::AtomicCas { dst_old, dst_ok, ty, ord, ptr, mut expected, mut desired } => {
                    if is_zero_gpr(expected, zero_gprs) {
                        expected = PHYS_XZR;
                    }
                    if is_zero_gpr(desired, zero_gprs) {
                        desired = PHYS_XZR;
                    }
                    let cas = MInst::AtomicCas { dst_old, dst_ok, ty, ord, ptr, expected, desired };
                    update_block_state(
                        &cas,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(cas);
                }
                MInst::Cbz { reg, is64, nonzero, target } => {
                    if !has_jump_table
                        && reg.is_phys()
                        && reg.phys_num() < 31
                        && let Some(cv) = const_gprs[reg.phys_num() as usize]
                    {
                        let v = if is64 { cv } else { cv & 0xFFFF_FFFF };
                        let taken = if nonzero { v != 0 } else { v == 0 };
                        if !taken {
                            continue;
                        }
                        out.push(MInst::Jump(target));
                        break;
                    }
                    out.push(MInst::Cbz { reg, is64, nonzero, target });
                }
                MInst::Tbz { reg, bit, nonzero, target } => {
                    if reg.is_phys()
                        && reg.phys_num() < 31
                        && let Some(cv) = const_gprs[reg.phys_num() as usize]
                    {
                        let taken = if nonzero { ((cv >> bit) & 1) != 0 } else { ((cv >> bit) & 1) == 0 };
                        if !taken {
                            continue;
                        }
                        out.push(MInst::Jump(target));
                        break;
                    }
                    out.push(MInst::Tbz { reg, bit, nonzero, target });
                }
                other => {
                    update_block_state(
                        &other,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(other);
                }
            }
        }

        // Pass 1.2: whole-block redundant unsigned `Extend`/`LogicImm(And)` & duplicate `CmpImm`/`CmpReg` elimination.
        eliminate_redundant_zext(&mut out, &slot_offs);
        eliminate_redundant_cmp_a64(&mut out, &slot_offs);

        // Pass 1.5: backward dead scratch-GPR (`x15..x17`) elimination.
        // Dedicated scratch GPRs are NEVER live across basic blocks, so any pure scratch def (`MovImm`, `SlotAddr`,
        // GPR `LdrSpill`, GPR `Mov`) whose register is dead is deleted (cleaning up `mov x16, #0` right after `xzr`
        // folding and unlocking adjacent `stp xzr, xzr` zero-init pairing in Pass 2!).
        if !out.is_empty() {
            let mut scratch_live = 0u8;
            let mut keep = vec![true; out.len()];
            let mut any_dead = false;
            for i in (0..out.len()).rev() {
                let pure_scratch_dst = match out[i] {
                    MInst::MovImm { dst, .. } | MInst::SlotAddr { dst, .. } | MInst::ParamAddr { dst, .. } => Some(dst),
                    MInst::GlobalAddr { dst, kind } if !matches!(kind, GlobalKind::ExtDataGot(_)) => Some(dst),
                    MInst::LdrSpill { dst, size, .. } if size.class() == RegClass::Gpr => Some(dst),
                    MInst::Mov { dst, class: RegClass::Gpr, .. } => Some(dst),
                    _ => None,
                };
                if let Some(dst) = pure_scratch_dst
                    && let Some(bit) = scratch_gpr_bit(dst)
                    && (scratch_live & (1u8 << bit)) == 0
                {
                    keep[i] = false;
                    any_dead = true;
                    continue;
                }
                for_each_phys_def(&out[i], |r, is_gpr| {
                    if is_gpr && let Some(bit) = scratch_gpr_bit(VReg::phys(r)) {
                        scratch_live &= !(1u8 << bit);
                    }
                });
                for_each_gpr_use(&out[i], |r| {
                    if let Some(bit) = scratch_gpr_bit(VReg::phys(r)) {
                        scratch_live |= 1u8 << bit;
                    }
                });
            }
            if any_dead {
                let mut w = 0;
                for i in 0..out.len() {
                    if keep[i] {
                        if w != i {
                            out.swap(w, i);
                        }
                        w += 1;
                    }
                }
                out.truncate(w);
            }
        }

        // Dedicated scratch GPRs `x15..=x17` are never live across basic blocks; never propagate them to successors.
        for r in 15..=17u8 {
            zero_gprs &= !(1u32 << r);
            const_gprs[r as usize] = None;
            gpr_spill[r as usize] = None;
        }
        exit_zero_gprs[bi] = zero_gprs;
        exit_const_gprs[bi] = const_gprs;
        exit_gpr_spill[bi] = gpr_spill;
        *insts = out;
    }

    // Pass 1.5 + Pass 2: Compute exact cross-block physical GPR liveness (`live_in_gpr: Vec<u32>`) + single-pred
    // forward copy propagation across blocks so `mov x21, x1; ... [bb1] mov x0, x21` -> `mov x0, x1` (and kills
    // newly-dead `mov x21, x1` in `bb0` on the follow-up backward sweep!), then SwissTable SWAR cleanup & `ldp`/`stp`!
    let live_in_gpr = compute_live_in_gpr(mf);
    let unique_pred_p15 = compute_unique_pred_a64(mf);
    let mut exit_copy: Vec<[u8; 29]> = vec![[u8::MAX; 29]; n_blocks];
    let mut any_cross_block_prop = false;
    for bi in 0..n_blocks {
        let init_copy = unique_pred_p15[bi].map_or([u8::MAX; 29], |p| exit_copy[p]);
        let (ec, used_inh) =
            eliminate_redundant_moves(&mut mf.blocks[bi].insts, &slot_offs, bi, &live_in_gpr, init_copy);
        exit_copy[bi] = ec;
        any_cross_block_prop |= used_inh;
    }
    if any_cross_block_prop {
        let mut live_cur = compute_live_in_gpr(mf);
        let mut changed = false;
        for bi in 0..n_blocks {
            let before = mf.blocks[bi].insts.len();
            eliminate_redundant_moves_backward_only(&mut mf.blocks[bi].insts, bi, &live_cur);
            if mf.blocks[bi].insts.len() < before {
                changed = true;
            }
        }
        if changed {
            live_cur = compute_live_in_gpr(mf);
            for bi in 0..n_blocks {
                eliminate_redundant_moves_backward_only(&mut mf.blocks[bi].insts, bi, &live_cur);
            }
        }
        elim_swisstable_swar_00_ff(mf, &live_cur);
    } else {
        elim_swisstable_swar_00_ff(mf, &live_in_gpr);
    }
    for bi in 0..n_blocks {
        pair_adjacent_ldp_stp(&mut mf.blocks[bi].insts, &slot_offs);
    }

    // Pass 3: thread jumps through empty trampoline blocks (`[MInst::Jump(t)]`) — e.g. loop-latch critical-edge
    // trampolines emptied by pre-regalloc Phi coalescing!
    let mut is_lpad = vec![false; n_blocks];
    for blk in &mf.blocks {
        for inst in &blk.insts {
            if let MInst::Call { lpad: Some(lp), .. } = *inst
                && (lp as usize) < n_blocks
            {
                is_lpad[lp as usize] = true;
            }
        }
    }
    let mut redirect: Vec<u32> = (0..n_blocks as u32).collect();
    for bi in 1..n_blocks {
        if !is_lpad[bi]
            && mf.blocks[bi].insts.len() == 1
            && let MInst::Jump(t) = mf.blocks[bi].insts[0]
            && t as usize != bi
        {
            redirect[bi] = t;
        }
    }
    for bi in 0..n_blocks {
        let mut cur = redirect[bi];
        for _ in 0..8 {
            let nxt = redirect[cur as usize];
            if nxt == cur {
                break;
            }
            cur = nxt;
        }
        redirect[bi] = cur;
    }
    let mut referenced = vec![false; n_blocks];
    referenced[0] = true;
    for (bi, &lp) in is_lpad.iter().enumerate() {
        if lp {
            referenced[bi] = true;
        }
    }
    for blk in &mut mf.blocks {
        for inst in &mut blk.insts {
            match inst {
                MInst::Jump(t)
                | MInst::BCond { target: t, .. }
                | MInst::Cbz { target: t, .. }
                | MInst::Tbz { target: t, .. } => {
                    *t = redirect[*t as usize];
                    referenced[*t as usize] = true;
                }
                _ => {}
            }
        }
    }
    // Clear unreachable empty trampoline blocks when previous block cannot fall through into them.
    for bi in 1..n_blocks {
        if !referenced[bi] && redirect[bi] != bi as u32 {
            let prev_falls_through = !matches!(
                mf.blocks[bi - 1].insts.last(),
                Some(MInst::Jump(_) | MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap)
            );
            if !prev_falls_through {
                mf.blocks[bi].insts.clear();
            }
        }
    }

    // Pass 3.2: Inline tiny hot loop-backedge Phi-copy trampolines (`[Mov/MovImm(1..=2), Jump(hdr <= bi)]`).
    // Converts `b.cond tramp; b exit` -> `b.!cond exit; <moves>; b hdr` so the hot backedge takes 1 branch/iter
    // instead of 2 (e.g. unrolled loops whose Phi copy couldn't coalesce onto the induction reg!).
    if n_blocks > 2 {
        let mut ref_cnt = vec![0u32; n_blocks];
        ref_cnt[0] = 1;
        for (bi, &lp) in is_lpad.iter().enumerate() {
            if lp {
                ref_cnt[bi] += 1;
            }
        }
        for blk in &mf.blocks {
            for inst in &blk.insts {
                match *inst {
                    MInst::Jump(t)
                    | MInst::BCond { target: t, .. }
                    | MInst::Cbz { target: t, .. }
                    | MInst::Tbz { target: t, .. } => {
                        if (t as usize) < n_blocks {
                            ref_cnt[t as usize] += 1;
                        }
                    }
                    _ => {}
                }
            }
        }
        for bi in 0..n_blocks {
            let len = mf.blocks[bi].insts.len();
            if len < 2 {
                continue;
            }
            let MInst::Jump(exit_t) = mf.blocks[bi].insts[len - 1] else {
                continue;
            };
            let tramp = match mf.blocks[bi].insts[len - 2] {
                MInst::BCond { target, .. } | MInst::Cbz { target, .. } | MInst::Tbz { target, .. } => target as usize,
                _ => continue,
            };
            if tramp == bi || tramp == exit_t as usize || tramp >= n_blocks || is_lpad[tramp] {
                continue;
            }
            let t_insts = &mf.blocks[tramp].insts;
            if !(2..=3).contains(&t_insts.len()) {
                continue;
            }
            let MInst::Jump(hdr) = *t_insts.last().unwrap() else {
                continue;
            };
            if hdr as usize > bi || hdr as usize == tramp {
                continue;
            }
            let body = &t_insts[..t_insts.len() - 1];
            let all_simple_moves = body.iter().all(|i| matches!(i, MInst::Mov { .. } | MInst::MovImm { .. }));
            if !all_simple_moves {
                continue;
            }
            let body_clone: Vec<MInst> = body.to_vec();
            let blk = &mut mf.blocks[bi];
            match blk.insts[len - 2] {
                MInst::BCond { cond, .. } => {
                    blk.insts[len - 2] = MInst::BCond { cond: cond.invert(), target: exit_t };
                }
                MInst::Cbz { reg, is64, nonzero, .. } => {
                    blk.insts[len - 2] = MInst::Cbz { reg, is64, nonzero: !nonzero, target: exit_t };
                }
                MInst::Tbz { reg, bit, nonzero, .. } => {
                    blk.insts[len - 2] = MInst::Tbz { reg, bit, nonzero: !nonzero, target: exit_t };
                }
                _ => unreachable!(),
            }
            blk.insts.pop(); // remove `Jump(exit_t)`
            blk.insts.extend(body_clone);
            blk.insts.push(MInst::Jump(hdr));
            blk.succs.retain(|&s| s as usize != tramp);
            if !blk.succs.contains(&hdr) {
                blk.succs.push(hdr);
            }
            ref_cnt[tramp] = ref_cnt[tramp].saturating_sub(1);
            if (hdr as usize) < n_blocks {
                ref_cnt[hdr as usize] += 1;
            }
            if ref_cnt[tramp] == 0 {
                let prev_falls_through = tramp > 0
                    && !matches!(
                        mf.blocks[tramp - 1].insts.last(),
                        Some(MInst::Jump(_) | MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap)
                    );
                if !prev_falls_through {
                    mf.blocks[tramp].insts.clear();
                    mf.blocks[tramp].succs.clear();
                }
            }
        }
    }

    // Pass 3.5: Sink ALL `is_cold` blocks strictly AFTER ALL hot blocks (packing hot edge-split Phi trampolines
    // created at the end of `mf.blocks` back together with hot blocks before fallthrough elimination!).
    // Every non-empty block still ends in an explicit terminator (`Jump`/`Ret`/`TailCall`/`Trap`), so stably
    // partitioning `1..n_blocks` by `is_cold` preserves 100% exact control flow while maximizing L1i density!
    if n_blocks > 2 {
        let mut saw_cold = false;
        let mut needs_sink = false;
        for bi in 1..n_blocks {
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
            let mut order: Vec<usize> = Vec::with_capacity(n_blocks);
            order.push(0);
            for bi in 1..n_blocks {
                if !mf.blocks[bi].is_cold && !is_lpad[bi] {
                    order.push(bi);
                }
            }
            for bi in 1..n_blocks {
                if mf.blocks[bi].is_cold || is_lpad[bi] {
                    order.push(bi);
                }
            }
            let mut remap = vec![0u32; n_blocks];
            for (new_i, &old_i) in order.iter().enumerate() {
                remap[old_i] = new_i as u32;
            }
            let mut old_blocks: Vec<Option<crate::isel::MBlock>> = mf.blocks.drain(..).map(Some).collect();
            let mut new_blocks = Vec::with_capacity(n_blocks);
            for &old_i in &order {
                let mut blk = old_blocks[old_i].take().unwrap();
                for inst in &mut blk.insts {
                    match inst {
                        MInst::Jump(t)
                        | MInst::BCond { target: t, .. }
                        | MInst::Cbz { target: t, .. }
                        | MInst::Tbz { target: t, .. } => {
                            *t = remap[*t as usize];
                        }
                        MInst::Call { lpad: Some(lp), .. } => {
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

    // Pass 4: branch-to-fallthrough inversion & fallthrough `Jump(next_non_empty)` elimination.
    for bi in 0..n_blocks {
        let next_bb = ((bi + 1)..n_blocks).find(|&k| !mf.blocks[k].insts.is_empty()).map(|k| k as u32);
        let fused = &mut mf.blocks[bi].insts;
        if let Some(nb) = next_bb {
            if fused.len() >= 2 {
                let len = fused.len();
                if let MInst::Jump(else_t) = fused[len - 1] {
                    match fused[len - 2] {
                        MInst::BCond { cond, target } if target == nb => {
                            fused[len - 2] = MInst::BCond { cond: cond.invert(), target: else_t };
                            fused.pop();
                        }
                        MInst::Cbz { reg, is64, nonzero, target } if target == nb => {
                            fused[len - 2] = MInst::Cbz { reg, is64, nonzero: !nonzero, target: else_t };
                            fused.pop();
                        }
                        MInst::Tbz { reg, bit, nonzero, target } if target == nb => {
                            fused[len - 2] = MInst::Tbz { reg, bit, nonzero: !nonzero, target: else_t };
                            fused.pop();
                        }
                        _ => {}
                    }
                }
            }
            if matches!(fused.last(), Some(&MInst::Jump(t)) if t == nb) {
                fused.pop();
            }
        }
    }

    // Pass 5: Apple Silicon post-regalloc list instruction scheduling (hoist independent loads & interleave pipes).
    if run_sched {
        crate::sched_a64::schedule_func(mf);

        // Pass 5.5: Re-run `ldp`/`stp` pairing on newly adjacent loads/stores hoisted together by `sched_a64`!
        for blk in &mut mf.blocks {
            pair_adjacent_ldp_stp(&mut blk.insts, &slot_offs);
        }
    }

    // Pass 6a: Sink `AddSubImm`/`AluShift(Add/Sub)` feeding a trailing `Cbz`/`Cbnz` right before the branch and
    // fuse into Apple Silicon macro-fused `subs/adds; b.ne/b.eq` (1 uop across every countdown loop!).
    fuse_sink_sub_cbnz(mf, &slot_offs);

    // Pass 6b: Post-index `ldp` fusion — slides `LdpImm(base, 0)` AFTER adjacent independent `[base, #off]` loads
    // so `ldp q2, q3, [base, #32]` and `ldp q0, q1, [base], #64` issue in PARALLEL on cycle 0 with ZERO RAW dep!
    fuse_post_index_ldp(mf, &slot_offs);
}

fn rewrite_safe_gpr_uses(inst: &mut MInst, copy_src: &[u8; 29]) {
    let sub = |v: &mut VReg| {
        if v.is_phys() {
            let r = v.phys_num() as usize;
            if r < 29 && copy_src[r] != u8::MAX {
                *v = VReg::phys(copy_src[r]);
            }
        }
    };
    match inst {
        MInst::Nop
        | MInst::Mov { .. }
        | MInst::MovImm { .. }
        | MInst::ParCopy(_)
        | MInst::SlotAddr { .. }
        | MInst::ParamAddr { .. }
        | MInst::LoadStackParam { .. }
        | MInst::GlobalAddr { .. }
        | MInst::TlsAddr { .. }
        | MInst::Cset { .. }
        | MInst::FltBin { .. }
        | MInst::FltUn { .. }
        | MInst::FMAdd { .. }
        | MInst::FCmp { .. }
        | MInst::FCSel { .. }
        | MInst::FltToInt { .. }
        | MInst::FpCvt { .. }
        | MInst::LdrSlot { .. }
        | MInst::LdrSpill { .. }
        | MInst::SlotCopy { .. }
        | MInst::Fence { .. }
        | MInst::VecBin { .. }
        | MInst::VecUn { .. }
        | MInst::VecBsl { .. }
        | MInst::VecExtract { .. }
        | MInst::VecReduceAdd { .. }
        | MInst::LdpPost { .. }
        | MInst::Jump(_)
        | MInst::BCond { .. }
        | MInst::Ret { .. }
        | MInst::Trap => {}
        MInst::StoreStackArg { src, size, .. }
        | MInst::StrSlot { src, size, .. }
        | MInst::StrSpill { src, size, .. } => {
            if size.class() == RegClass::Gpr {
                sub(src);
            }
        }
        MInst::AddSubImm { lhs, .. }
        | MInst::AddSubImmFlags { lhs, .. }
        | MInst::LogicImm { lhs, .. }
        | MInst::ShiftImm { lhs, .. }
        | MInst::Bitfield { src: lhs, .. }
        | MInst::IntUn { src: lhs, .. }
        | MInst::Extend { src: lhs, .. }
        | MInst::CmpImm { lhs, .. }
        | MInst::TstImm { lhs, .. }
        | MInst::IntToFlt { src: lhs, .. }
        | MInst::LdrImm { base: lhs, .. }
        | MInst::LdpImm { base: lhs, .. }
        | MInst::AtomicLoad { ptr: lhs, .. }
        | MInst::Cbz { reg: lhs, .. }
        | MInst::Tbz { reg: lhs, .. } => sub(lhs),
        MInst::FMovGpr { src, to_fpr, .. } => {
            if *to_fpr {
                sub(src);
            }
        }
        MInst::VecSplat { elem, src, .. } => {
            if !matches!(elem, VecElem::F32 | VecElem::F64) {
                sub(src);
            }
        }
        MInst::VecInsert { elem, val, .. } => {
            if !matches!(elem, VecElem::F32 | VecElem::F64) {
                sub(val);
            }
        }
        MInst::StrImm { src, size, base, .. } => {
            sub(base);
            if size.class() == RegClass::Gpr {
                sub(src);
            }
        }
        MInst::StpImm { src1, src2, size, base, .. } => {
            sub(base);
            if size.class() == RegClass::Gpr {
                sub(src1);
                sub(src2);
            }
        }
        MInst::StrReg { src, size, base, idx, .. } => {
            sub(base);
            sub(idx);
            if size.class() == RegClass::Gpr {
                sub(src);
            }
        }
        MInst::AluShift { lhs, rhs, .. }
        | MInst::AddExt { lhs, rhs, .. }
        | MInst::Mul { lhs, rhs, .. }
        | MInst::MulH { lhs, rhs, .. }
        | MInst::Div { lhs, rhs, .. }
        | MInst::ShiftReg { lhs, rhs, .. }
        | MInst::AddSubFlags { lhs, rhs, .. }
        | MInst::AdcSbc { lhs, rhs, .. }
        | MInst::CmpReg { lhs, rhs, .. }
        | MInst::TstReg { lhs, rhs, .. }
        | MInst::CSel { tval: lhs, fval: rhs, .. }
        | MInst::IntOvf { lhs, rhs, .. }
        | MInst::LdrReg { base: lhs, idx: rhs, .. }
        | MInst::MemCpy { dst: lhs, src: rhs, .. }
        | MInst::AtomicStore { ptr: lhs, val: rhs, .. }
        | MInst::AtomicRmw { ptr: lhs, val: rhs, .. } => {
            sub(lhs);
            sub(rhs);
        }
        MInst::MAdd { lhs, rhs, acc, .. } => {
            sub(lhs);
            sub(rhs);
            sub(acc);
        }
        MInst::AtomicCas { ptr, expected, desired, .. } => {
            sub(ptr);
            sub(expected);
            sub(desired);
        }
        MInst::Call { target, .. } => {
            if let MCallTarget::Indirect(r) = target {
                sub(r);
            }
        }
        // NEVER rewrite `TailCall { target: Indirect(r) }` — `emit_a64` restores callee-saved `x19..x28`
        // in the epilogue BEFORE `br r`, so `r` MUST stay in its caller-saved register!
        MInst::TailCall { .. } => {}
    }
}

fn single_retargetable_gpr_dst_mut(inst: &mut MInst) -> Option<&mut VReg> {
    match inst {
        MInst::MovImm { dst, .. }
        | MInst::SlotAddr { dst, .. }
        | MInst::ParamAddr { dst, .. }
        | MInst::GlobalAddr { dst, .. }
        | MInst::AluShift { dst, .. }
        | MInst::AddExt { dst, .. }
        | MInst::AddSubImm { dst, .. }
        | MInst::AddSubImmFlags { dst, .. }
        | MInst::LogicImm { dst, .. }
        | MInst::Mul { dst, .. }
        | MInst::MAdd { dst, .. }
        | MInst::MulH { dst, .. }
        | MInst::Div { dst, .. }
        | MInst::ShiftReg { dst, .. }
        | MInst::ShiftImm { dst, .. }
        | MInst::Bitfield { dst, .. }
        | MInst::IntUn { dst, .. }
        | MInst::Extend { dst, .. }
        | MInst::AddSubFlags { dst, .. }
        | MInst::AdcSbc { dst, .. }
        | MInst::Cset { dst, .. }
        | MInst::CSel { dst, .. }
        | MInst::FltToInt { dst, .. } => Some(dst),
        MInst::Mov { dst, class: RegClass::Gpr, .. } => Some(dst),
        MInst::FMovGpr { dst, to_fpr: false, .. } => Some(dst),
        MInst::LoadStackParam { dst, size, .. }
        | MInst::LdrImm { dst, size, .. }
        | MInst::LdrReg { dst, size, .. }
        | MInst::LdrSlot { dst, size, .. }
        | MInst::LdrSpill { dst, size, .. }
            if size.class() == RegClass::Gpr =>
        {
            Some(dst)
        }
        MInst::VecExtract { dst, elem, .. } | MInst::VecReduceAdd { dst, elem, .. }
            if !matches!(elem, VecElem::F32 | VecElem::F64) =>
        {
            Some(dst)
        }
        _ => None,
    }
}

/// Computes exact cross-block live-in physical GPR bitmasks (`bits 0..=28`) across `mf.blocks`
/// via backward fixed-point iteration, accurately handling conditional branches, jump-table
/// `[Cbz, Jump.., Trap]` sequences, `Call::lpad` unwind edges, and `Ret`/`TailCall`/`Trap`.
fn compute_live_in_gpr(mf: &MFunc) -> Vec<u32> {
    let nb = mf.blocks.len();
    let mut live_in = vec![0u32; nb];
    if nb == 0 {
        return live_in;
    }
    let get_live = |live: &[u32], t: u32| -> u32 { live.get(t as usize).copied().unwrap_or(0xFFFF_FFFF) };
    for _iter in 0..32 {
        let mut changed = false;
        for bi in (0..nb).rev() {
            let blk = &mf.blocks[bi];
            let insts = &blk.insts;
            let mut live: u32 = match insts.last() {
                Some(MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump(_)) => 0,
                Some(MInst::Trap) => {
                    // Jump-table sentinel `Trap` preceded by `Jump` does not cut off `blk.succs`.
                    if insts.len() >= 2 && matches!(insts[insts.len() - 2], MInst::Jump(_)) {
                        0
                    } else {
                        0
                    }
                }
                _ => {
                    // Possible fallthrough (or empty block): union all explicit `succs` + `bi + 1`.
                    let mut m = if bi + 1 < nb { live_in[bi + 1] } else { 0xFFFF_FFFF };
                    for &s in &blk.succs {
                        m |= get_live(&live_in, s);
                    }
                    m
                }
            };
            for i in (0..insts.len()).rev() {
                match insts[i] {
                    MInst::Nop => continue,
                    MInst::ParCopy(_) => {
                        live = 0xFFFF_FFFF;
                        continue;
                    }
                    MInst::Ret { ret_gpr_mask, .. } => {
                        live = ret_gpr_mask as u32;
                        continue;
                    }
                    MInst::TailCall { ref target, arg_gpr_mask, .. } => {
                        let mut m = arg_gpr_mask as u32;
                        if let MCallTarget::Indirect(r) = target
                            && r.is_phys()
                            && r.phys_num() < 31
                        {
                            m |= 1u32 << r.phys_num();
                        }
                        live = m;
                        continue;
                    }
                    MInst::Trap => {
                        if i > 0 && matches!(insts[i - 1], MInst::Jump(_)) {
                            // Jump-table marker sentinel: targets are accumulated by the preceding `Jump`s.
                            live = 0;
                        } else {
                            live = 0;
                        }
                        continue;
                    }
                    MInst::Jump(t) => {
                        let tl = get_live(&live_in, t);
                        if i + 1 == insts.len() {
                            live = tl;
                        } else {
                            live |= tl;
                        }
                        continue;
                    }
                    MInst::BCond { target, .. } => {
                        live |= get_live(&live_in, target);
                        continue;
                    }
                    MInst::Cbz { reg, target, .. } | MInst::Tbz { reg, target, .. } => {
                        live |= get_live(&live_in, target);
                        if reg.is_phys() && reg.phys_num() < 31 {
                            live |= 1u32 << reg.phys_num();
                        }
                        continue;
                    }
                    MInst::Call { ref target, arg_gpr_mask, lpad, .. } => {
                        let lp_live = lpad.map_or(0, |lp| get_live(&live_in, lp) & !0x0007_FFFF);
                        live = ((live | lp_live) & !0x0007_FFFF) | (arg_gpr_mask as u32);
                        if let MCallTarget::Indirect(r) = target
                            && r.is_phys()
                            && r.phys_num() < 31
                        {
                            live |= 1u32 << r.phys_num();
                        }
                        continue;
                    }
                    MInst::TlsAddr { dst, .. } => {
                        if dst.is_phys() && dst.phys_num() < 31 {
                            live &= !(1u32 << dst.phys_num());
                        }
                        live &= !0x0007_FFFF;
                        continue;
                    }
                    _ => {}
                }
                for_each_phys_def(&insts[i], |r, is_gpr| {
                    if is_gpr && r < 31 {
                        live &= !(1u32 << r);
                    }
                });
                for_each_gpr_use(&insts[i], |r| {
                    if r < 31 {
                        live |= 1u32 << r;
                    }
                });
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
    // Non-convergent fallback (should never happen on finite 32-bit monotone lattice): conservative all-live.
    live_in.fill(0xFFFF_FFFF);
    live_in
}

/// Computes the exact outgoing GPR copy map after executing `insts` starting from `init_copy`.
fn compute_exit_copy_a64(insts: &[MInst], slot_offs: &[u32], mut copy_src: [u8; 29]) -> [u8; 29] {
    let kill_copy = |copy_src: &mut [u8; 29], r: u8| {
        let ri = r as usize;
        if ri < 29 {
            copy_src[ri] = u8::MAX;
        }
        for slot in copy_src.iter_mut() {
            if *slot == r {
                *slot = u8::MAX;
            }
        }
    };
    for inst in insts {
        if matches!(inst, MInst::Nop) {
            continue;
        }
        if let MInst::Mov { dst, src, class: RegClass::Gpr } = *inst
            && dst.is_phys()
            && src.is_phys()
        {
            let d = dst.phys_num();
            let mut s = src.phys_num();
            if (s as usize) < 29 && copy_src[s as usize] != u8::MAX {
                s = copy_src[s as usize];
            }
            kill_copy(&mut copy_src, d);
            if d != s && (d as usize) < 29 && (s as usize) < 29 && !(15..=17).contains(&d) && !(15..=17).contains(&s) {
                copy_src[d as usize] = s;
            }
            continue;
        }
        match inst {
            MInst::Call { .. } | MInst::TlsAddr { .. } => {
                for r in 0..=18u8 {
                    kill_copy(&mut copy_src, r);
                }
            }
            MInst::MemCpy { .. } | MInst::SlotCopy { .. } => {
                for r in 15..=17u8 {
                    kill_copy(&mut copy_src, r);
                }
            }
            MInst::ParCopy(_) => copy_src.fill(u8::MAX),
            _ => {
                for_each_phys_def(inst, |r, is_gpr| {
                    if is_gpr {
                        kill_copy(&mut copy_src, r);
                    }
                });
                if inst_clobbers_scratch_gpr(inst, slot_offs) {
                    kill_copy(&mut copy_src, 16);
                    kill_copy(&mut copy_src, 17);
                }
            }
        }
    }
    for r in 15..=17u8 {
        kill_copy(&mut copy_src, r);
    }
    copy_src
}

fn run_backward_mov_pass_a64(insts: &mut [MInst], bi: usize, live_in_gpr: &[u32], any_nop: &mut bool) {
    let get_live = |t: u32| -> u32 { live_in_gpr.get(t as usize).copied().unwrap_or(0xFFFF_FFFF) };
    let mut live_gpr: u32 = match insts.iter().rev().find(|i| !matches!(i, MInst::Nop)) {
        Some(MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump(_) | MInst::Trap) => 0,
        _ => live_in_gpr.get(bi + 1).copied().unwrap_or(0xFFFF_FFFF),
    };

    for i in (0..insts.len()).rev() {
        match insts[i] {
            MInst::Nop => continue,
            MInst::ParCopy(_) => {
                live_gpr = 0xFFFF_FFFF;
                continue;
            }
            MInst::Ret { ret_gpr_mask, .. } => {
                live_gpr = ret_gpr_mask as u32;
                continue;
            }
            MInst::TailCall { ref target, arg_gpr_mask, .. } => {
                let mut m = arg_gpr_mask as u32;
                if let MCallTarget::Indirect(r) = target
                    && r.is_phys()
                    && r.phys_num() < 31
                {
                    m |= 1u32 << r.phys_num();
                }
                live_gpr = m;
                continue;
            }
            MInst::Trap => {
                live_gpr = 0;
                continue;
            }
            MInst::Jump(target) => {
                let tl = get_live(target);
                let is_tail = insts[i + 1..].iter().all(|x| matches!(x, MInst::Nop));
                if is_tail {
                    live_gpr = tl;
                } else {
                    live_gpr |= tl;
                }
                continue;
            }
            MInst::BCond { target, .. } => {
                live_gpr |= get_live(target);
                continue;
            }
            MInst::Cbz { reg, is64, nonzero, target } => {
                live_gpr |= get_live(target);
                // Fuse `Cset(d, cond); Cbz/Cbnz(d, target)` (when `d` is dead after branch!) -> `BCond`, and if
                // preceded by `CmpImm(lhs, #0)` with dead flags -> single `Cbz/Cbnz(lhs, target)` (3i -> 1i in `Sharded::lock`!).
                if i > 0
                    && reg.is_phys()
                    && reg.phys_num() < 31
                    && (live_gpr & (1u32 << reg.phys_num())) == 0
                    && let MInst::Cset { dst, cond } = insts[i - 1]
                    && dst == reg
                {
                    let new_cond = if nonzero { cond } else { cond.invert() };
                    insts[i - 1] = MInst::Nop;
                    *any_nop = true;
                    let flags_dead_after = insts[i + 1..].iter().find(|x| !matches!(x, MInst::Nop)).is_none_or(|nx| {
                        !matches!(
                            nx,
                            MInst::BCond { .. }
                                | MInst::Cset { .. }
                                | MInst::CSel { .. }
                                | MInst::FCSel { .. }
                                | MInst::AdcSbc { .. }
                        )
                    });
                    if i >= 2
                        && flags_dead_after
                        && matches!(new_cond, Cond::Eq | Cond::Ne)
                        && let MInst::CmpImm { is64: c64, is_cmn: false, lhs, imm12: 0 } = insts[i - 2]
                        && lhs.is_phys()
                        && lhs.phys_num() < 31
                    {
                        insts[i - 2] = MInst::Nop;
                        insts[i] = MInst::Cbz { reg: lhs, is64: c64, nonzero: new_cond == Cond::Ne, target };
                        live_gpr |= 1u32 << lhs.phys_num();
                    } else {
                        insts[i] = MInst::BCond { cond: new_cond, target };
                    }
                    let _ = is64;
                    continue;
                }
                if reg.is_phys() && reg.phys_num() < 31 {
                    live_gpr |= 1u32 << reg.phys_num();
                }
                continue;
            }
            MInst::Tbz { reg, target, .. } => {
                live_gpr |= get_live(target);
                if reg.is_phys() && reg.phys_num() < 31 {
                    live_gpr |= 1u32 << reg.phys_num();
                }
                continue;
            }
            MInst::Call { ref target, arg_gpr_mask, lpad, .. } => {
                let lp_live = lpad.map_or(0, |lp| get_live(lp) & !0x0007_FFFF);
                live_gpr = ((live_gpr | lp_live) & !0x0007_FFFF) | (arg_gpr_mask as u32);
                if let MCallTarget::Indirect(r) = target
                    && r.is_phys()
                    && r.phys_num() < 31
                {
                    live_gpr |= 1u32 << r.phys_num();
                }
                continue;
            }
            MInst::TlsAddr { dst, .. } => {
                if dst.is_phys() && dst.phys_num() < 31 {
                    live_gpr &= !(1u32 << dst.phys_num());
                }
                live_gpr &= !0x0007_FFFF;
                continue;
            }
            MInst::Mov { dst, src, class: RegClass::Gpr } if dst.is_phys() && src.is_phys() => {
                let d = dst.phys_num();
                let s = src.phys_num();
                if d == s {
                    insts[i] = MInst::Nop;
                    *any_nop = true;
                    continue;
                }
                if d < 29 && (live_gpr & (1u32 << d)) == 0 {
                    insts[i] = MInst::Nop;
                    *any_nop = true;
                    continue;
                }
                if d < 29
                    && d != 15
                    && d != 16
                    && d != 17
                    && s < 29
                    && (live_gpr & (1u32 << s)) == 0
                {
                    let lo = i.saturating_sub(24);
                    let mut fused = false;
                    for j in (lo..i).rev() {
                        if matches!(insts[j], MInst::Nop) {
                            continue;
                        }
                        if matches!(
                            insts[j],
                            MInst::Call { .. }
                                | MInst::TlsAddr { .. }
                                | MInst::MemCpy { .. }
                                | MInst::SlotCopy { .. }
                                | MInst::Jump(_)
                                | MInst::BCond { .. }
                                | MInst::Cbz { .. }
                                | MInst::Tbz { .. }
                                | MInst::Ret { .. }
                                | MInst::TailCall { .. }
                                | MInst::Trap
                                | MInst::ParCopy(_)
                        ) {
                            break;
                        }
                        let mut defs_s = false;
                        let mut defs_d = false;
                        for_each_phys_def(&insts[j], |r, is_gpr| {
                            if is_gpr {
                                if r == s {
                                    defs_s = true;
                                }
                                if r == d {
                                    defs_d = true;
                                }
                            }
                        });
                        if defs_s {
                            if !defs_d {
                                if let Some(dst_ref) = single_retargetable_gpr_dst_mut(&mut insts[j])
                                    && *dst_ref == VReg::phys(s)
                                {
                                    *dst_ref = VReg::phys(d);
                                    if let MInst::Mov { dst: md, src: ms, class: RegClass::Gpr } = insts[j]
                                        && md == ms
                                    {
                                        insts[j] = MInst::Nop;
                                    }
                                    insts[i] = MInst::Nop;
                                    *any_nop = true;
                                    fused = true;
                                } else if let MInst::LdpImm { dst1, dst2, size, base, .. } = &mut insts[j]
                                    && size.class() == RegClass::Gpr
                                    && *base != VReg::phys(d)
                                {
                                    if *dst1 == VReg::phys(s) && *dst2 != VReg::phys(d) {
                                        *dst1 = VReg::phys(d);
                                        insts[i] = MInst::Nop;
                                        *any_nop = true;
                                        fused = true;
                                    } else if *dst2 == VReg::phys(s) && *dst1 != VReg::phys(d) {
                                        *dst2 = VReg::phys(d);
                                        insts[i] = MInst::Nop;
                                        *any_nop = true;
                                        fused = true;
                                    }
                                }
                            }
                            break;
                        }
                        let mut touches_d_or_s = defs_d;
                        if !touches_d_or_s {
                            for_each_gpr_use(&insts[j], |r| {
                                if r == d || r == s {
                                    touches_d_or_s = true;
                                }
                            });
                        }
                        if touches_d_or_s {
                            break;
                        }
                    }
                    if fused {
                        continue;
                    }
                }
                if d < 31 {
                    live_gpr &= !(1u32 << d);
                }
                if s < 31 {
                    live_gpr |= 1u32 << s;
                }
                continue;
            }
            MInst::CmpImm { is64: _, is_cmn: false, lhs, imm12: 0 }
                if i > 0
                    && lhs.is_phys()
                    && lhs.phys_num() < 31
                    && (live_gpr & (1u32 << lhs.phys_num())) == 0
                    && let MInst::Cset { dst, cond } = insts[i - 1]
                    && dst == lhs =>
            {
                // Collapse `Cset(r, cond); CmpImm(r, #0); CSel/FCSel/Cset/BCond(Eq|Ne)...` (with `r` dead after `CmpImm`!)
                // into direct NZCV flag consumption (`intern_ty`: 6 insns -> 3 insns!).
                let mut ok = true;
                let mut end_j = insts.len();
                for j in (i + 1)..insts.len() {
                    let nx = &insts[j];
                    if matches!(nx, MInst::Nop) {
                        continue;
                    }
                    match *nx {
                        MInst::CSel { cond: c2, .. }
                        | MInst::FCSel { cond: c2, .. }
                        | MInst::Cset { cond: c2, .. }
                        | MInst::BCond { cond: c2, .. } => {
                            if !matches!(c2, Cond::Eq | Cond::Ne) {
                                ok = false;
                                break;
                            }
                        }
                        MInst::AdcSbc { .. } => {
                            ok = false;
                            break;
                        }
                        _ => {
                            if !preserves_nzcv_a64(nx) {
                                end_j = j;
                                break;
                            }
                        }
                    }
                }
                if ok {
                    for nx in &mut insts[(i + 1)..end_j] {
                        let map_c = |c2: Cond| if c2 == Cond::Ne { cond } else { cond.invert() };
                        match nx {
                            MInst::CSel { cond: c2, .. }
                            | MInst::FCSel { cond: c2, .. }
                            | MInst::Cset { cond: c2, .. }
                            | MInst::BCond { cond: c2, .. } => *c2 = map_c(*c2),
                            _ => {}
                        }
                    }
                    insts[i - 1] = MInst::Nop;
                    insts[i] = MInst::Nop;
                    *any_nop = true;
                    continue;
                }
            }
            MInst::LdrImm { dst, size, base, off } if i > 0 && base.is_phys() && base.phys_num() < 31 => {
                // Fold `AddSubImm(base, ab, ±imm12); LdrImm(dst, [base, off])` -> `LdrImm(dst, [ab, off ± imm12])`
                // whenever `base` is dead after `LdrImm` (e.g. `sub x9, x9, #8; ldr x19, [x9]` -> `ldur x19, [x9, #-8]`)!
                let base_dead = (live_gpr & (1u32 << base.phys_num())) == 0
                    || (size.class() == RegClass::Gpr && dst == base);
                if base_dead
                    && let MInst::AddSubImm { dst: ad, is64: true, is_sub, lhs: ab, imm12, shift12: false } =
                        insts[i - 1]
                    && ad == base
                    && ab.is_phys()
                {
                    let delta = if is_sub { -(imm12 as i32) } else { imm12 as i32 };
                    if let Some(new_off) = off.checked_add(delta)
                        && !mem_imm_needs_scratch(size, new_off)
                    {
                        insts[i - 1] = MInst::Nop;
                        insts[i] = MInst::LdrImm { dst, size, base: ab, off: new_off };
                        *any_nop = true;
                    }
                }
            }
            MInst::LogicImm { dst: out_r, is64: true, op: AluOp::And, lhs: d, enc }
                if i >= 3 && Some(enc) == crate::isel::encode_logical_imm(0x8080_8080_8080_8080, true) =>
            {
                // SwissTable SWAR identity: `r = x & 0x8080..; t = r - (r >> 7); d = r | t; out = d & 0x8080..`
                // is bit-for-bit identical to `out = r` for all 2^64 inputs! Delete the 3 redundant insns when `t`/`d` dead!
                if let MInst::AluShift { dst: o_dst, is64: true, op: AluOp::Orr, lhs: o_lhs, rhs: o_rhs, amt: 0, .. } =
                    insts[i - 1]
                    && o_dst == d
                    && let MInst::AluShift {
                        dst: t,
                        is64: true,
                        op: AluOp::Sub,
                        lhs: r,
                        rhs: r2,
                        shift: ShiftKind::Lsr,
                        amt: 7,
                    } = insts[i - 2]
                    && r == r2
                    && r.is_phys()
                    && r.phys_num() < 31
                    && t.is_phys()
                    && t.phys_num() < 31
                    && t != r
                    && ((o_lhs == r && o_rhs == t) || (o_lhs == t && o_rhs == r))
                    && let MInst::LogicImm { dst: m_dst, is64: true, op: AluOp::And, enc: m_enc, .. } = insts[i - 3]
                    && m_dst == r
                    && m_enc == enc
                {
                    let live_after = live_gpr;
                    let t_dead = (live_after & (1u32 << t.phys_num())) == 0 || t == out_r;
                    let d_dead = d == out_r
                        || (d.is_phys() && d.phys_num() < 31 && (live_after & (1u32 << d.phys_num())) == 0);
                    if t_dead && d_dead {
                        insts[i - 2] = MInst::Nop;
                        insts[i - 1] = MInst::Nop;
                        if out_r == r {
                            insts[i] = MInst::Nop;
                        } else {
                            insts[i] = MInst::Mov { dst: out_r, src: r, class: RegClass::Gpr };
                            if out_r.is_phys() && out_r.phys_num() < 31 {
                                live_gpr &= !(1u32 << out_r.phys_num());
                            }
                            live_gpr |= 1u32 << r.phys_num();
                        }
                        *any_nop = true;
                        continue;
                    }
                }
            }
            _ => {}
        }

        for_each_phys_def(&insts[i], |r, is_gpr| {
            if is_gpr && r < 31 {
                live_gpr &= !(1u32 << r);
            }
        });
        for_each_gpr_use(&insts[i], |r| {
            if r < 31 {
                live_gpr |= 1u32 << r;
            }
        });
    }
}

fn eliminate_redundant_moves_backward_only(insts: &mut Vec<MInst>, bi: usize, live_in_gpr: &[u32]) {
    if insts.is_empty() {
        return;
    }
    let mut any_nop = false;
    run_backward_mov_pass_a64(insts, bi, live_in_gpr, &mut any_nop);
    if any_nop {
        insts.retain(|i| !matches!(i, MInst::Nop));
    }
}

/// Post-RA forward GPR copy propagation (with single-pred cross-block inheritance!) + cross-block exact backward
/// liveness dead-move elimination & backward `op xT, ... ; mov xD, xT -> op xD, ...` def-retargeting.
fn eliminate_redundant_moves(
    insts: &mut Vec<MInst>,
    slot_offs: &[u32],
    bi: usize,
    live_in_gpr: &[u32],
    init_copy: [u8; 29],
) -> ([u8; 29], bool) {
    let has_init = init_copy.iter().any(|&v| v != u8::MAX);
    if insts.is_empty() || (insts.len() < 2 && !has_init) {
        return (compute_exit_copy_a64(insts, slot_offs, init_copy), false);
    }

    let mut any_nop = false;

    // Pass B1: Run cross-block backward dead-`Mov` deletion + producer def-retargeting FIRST so forward copy-prop
    // cannot extend `xS`'s live range past `mov xD, xS` (e.g. `ldr x9; mov x19, x9; cbz x19` -> `ldr x19; cbz x19`)!
    run_backward_mov_pass_a64(insts, bi, live_in_gpr, &mut any_nop);

    // Pass A: Forward GPR copy propagation (`mov xD, xS` -> rewrite later uses of `xD` to `xS`),
    // seeded with single-pred inherited `init_copy`!
    let mut copy_src = init_copy;
    let mut from_inherited = [false; 29];
    for r in 0..29 {
        from_inherited[r] = copy_src[r] != u8::MAX;
    }
    let mut used_inherited = false;
    let kill_copy = |copy_src: &mut [u8; 29], from_inh: &mut [bool; 29], r: u8| {
        let ri = r as usize;
        if ri < 29 {
            copy_src[ri] = u8::MAX;
            from_inh[ri] = false;
        }
        for i in 0..29 {
            if copy_src[i] == r {
                copy_src[i] = u8::MAX;
                from_inh[i] = false;
            }
        }
    };

    for inst in insts.iter_mut() {
        if matches!(inst, MInst::Nop) {
            continue;
        }
        if let MInst::Mov { dst, src, class: RegClass::Gpr } = *inst
            && dst.is_phys()
            && src.is_phys()
        {
            let d = dst.phys_num();
            let mut s = src.phys_num();
            if (s as usize) < 29 && copy_src[s as usize] != u8::MAX {
                if from_inherited[s as usize] {
                    used_inherited = true;
                }
                s = copy_src[s as usize];
                *inst = MInst::Mov { dst, src: VReg::phys(s), class: RegClass::Gpr };
            }
            if d == s {
                *inst = MInst::Nop;
                any_nop = true;
                continue;
            }
            kill_copy(&mut copy_src, &mut from_inherited, d);
            if (d as usize) < 29 && (s as usize) < 29 {
                copy_src[d as usize] = s;
                from_inherited[d as usize] = false;
            }
            continue;
        }

        if has_init {
            let mut touched_inh = false;
            for_each_gpr_use(inst, |r| {
                if (r as usize) < 29 && from_inherited[r as usize] {
                    touched_inh = true;
                }
            });
            if touched_inh {
                used_inherited = true;
            }
        }
        rewrite_safe_gpr_uses(inst, &copy_src);

        // Invalidate any clobbered or redefined GPRs.
        match inst {
            MInst::Call { .. } | MInst::TlsAddr { .. } => {
                for r in 0..=18u8 {
                    kill_copy(&mut copy_src, &mut from_inherited, r);
                }
            }
            MInst::MemCpy { .. } | MInst::SlotCopy { .. } => {
                for r in 15..=17u8 {
                    kill_copy(&mut copy_src, &mut from_inherited, r);
                }
            }
            MInst::ParCopy(_) => {
                copy_src.fill(u8::MAX);
                from_inherited.fill(false);
            }
            _ => {
                for_each_phys_def(inst, |r, is_gpr| {
                    if is_gpr {
                        kill_copy(&mut copy_src, &mut from_inherited, r);
                    }
                });
                if inst_clobbers_scratch_gpr(inst, slot_offs) {
                    kill_copy(&mut copy_src, &mut from_inherited, 16);
                    kill_copy(&mut copy_src, &mut from_inherited, 17);
                }
            }
        }
    }

    // Pass B2: Clean up any `Mov` whose `dst` became dead after Pass A rewrote its uses!
    run_backward_mov_pass_a64(insts, bi, live_in_gpr, &mut any_nop);

    if any_nop {
        insts.retain(|i| !matches!(i, MInst::Nop));
    }
    (compute_exit_copy_a64(insts, slot_offs, init_copy), used_inherited)
}

/// Pure GPR register-only instruction with ZERO memory accesses, ZERO flag writes/reads, ZERO control flow,
/// and ZERO FPR/Vec touches — safe to slide a single independent load up or store down past for `ldp`/`stp` pairing!
#[inline]
fn is_pure_reg_inst_for_pair(inst: &MInst) -> bool {
    matches!(
        inst,
        MInst::Mov { class: RegClass::Gpr, .. }
            | MInst::MovImm { .. }
            | MInst::AddSubImm { .. }
            | MInst::AluShift { .. }
            | MInst::AddExt { .. }
            | MInst::LogicImm { .. }
            | MInst::ShiftImm { .. }
            | MInst::ShiftReg { .. }
            | MInst::Extend { .. }
            | MInst::Bitfield { .. }
            | MInst::IntUn { .. }
            | MInst::Mul { .. }
            | MInst::MAdd { .. }
            | MInst::SlotAddr { .. }
            | MInst::ParamAddr { .. }
    )
}

#[inline]
fn pure_mid_allows_hoist_ldr(mid: &MInst, base: VReg, d2: VReg, sz: MemSize) -> bool {
    if !is_pure_reg_inst_for_pair(mid) {
        return false;
    }
    let check_base = base.is_phys() && base != PHYS_SP;
    let check_d2 = sz.class() == RegClass::Gpr && d2.is_phys() && d2.phys_num() < 31;
    let mut conflict = false;
    for_each_phys_def(mid, |r, is_gpr| {
        if is_gpr && ((check_base && r == base.phys_num()) || (check_d2 && r == d2.phys_num())) {
            conflict = true;
        }
    });
    if !conflict && check_d2 {
        for_each_gpr_use(mid, |r| {
            if r == d2.phys_num() {
                conflict = true;
            }
        });
    }
    !conflict
}

#[inline]
fn pure_mid_allows_sink_str(mid: &MInst, base: VReg, r1: VReg, sz: MemSize) -> bool {
    if !is_pure_reg_inst_for_pair(mid) {
        return false;
    }
    let check_base = base.is_phys() && base != PHYS_SP;
    let check_r1 = sz.class() == RegClass::Gpr && r1.is_phys() && r1 != PHYS_XZR;
    let mut conflict = false;
    for_each_phys_def(mid, |r, is_gpr| {
        if is_gpr && ((check_base && r == base.phys_num()) || (check_r1 && r == r1.phys_num())) {
            conflict = true;
        }
    });
    !conflict
}

fn try_pair_ldr(a: &MInst, b: &MInst, slot_offs: &[u32]) -> Option<MInst> {
    let (d1, s1, b1, o1) = as_pairable_ldr(a, slot_offs)?;
    let (d2, s2, b2, o2) = as_pairable_ldr(b, slot_offs)?;
    if s1 != s2 || b1 != b2 || d1 == d2 {
        return None;
    }
    let base_safe_1 = s1.class() != RegClass::Gpr || d1 != b1;
    let base_safe_2 = s1.class() != RegClass::Gpr || d2 != b1;
    if base_safe_1 && pair_ok(s1, o1, o2) {
        Some(MInst::LdpImm { dst1: d1, dst2: d2, size: s1, base: b1, off: o1 })
    } else if base_safe_1 && base_safe_2 && pair_ok(s1, o2, o1) {
        Some(MInst::LdpImm { dst1: d2, dst2: d1, size: s1, base: b1, off: o2 })
    } else {
        None
    }
}

fn try_pair_str(a: &MInst, b: &MInst, slot_offs: &[u32]) -> Option<MInst> {
    let (r1, s1, b1, o1) = as_pairable_str(a, slot_offs)?;
    let (r2, s2, b2, o2) = as_pairable_str(b, slot_offs)?;
    if s1 != s2 || b1 != b2 {
        return None;
    }
    if pair_ok(s1, o1, o2) {
        Some(MInst::StpImm { src1: r1, src2: r2, size: s1, base: b1, off: o1 })
    } else if pair_ok(s1, o2, o1) {
        Some(MInst::StpImm { src1: r2, src2: r1, size: s1, base: b1, off: o2 })
    } else {
        None
    }
}

fn pair_adjacent_ldp_stp(insts: &mut Vec<MInst>, slot_offs: &[u32]) {
    if insts.len() < 2 {
        return;
    }
    let mut any = false;
    let mut i = 0;
    while i + 1 < insts.len() {
        if try_pair_ldr(&insts[i], &insts[i + 1], slot_offs).is_some()
            || try_pair_str(&insts[i], &insts[i + 1], slot_offs).is_some()
        {
            any = true;
            break;
        }
        if i + 3 < insts.len()
            && let Some((d1, s1, b_src, o1)) = as_pairable_ldr(&insts[i], slot_offs)
            && let Some((r1, ss1, b_dst, do1)) = as_pairable_str(&insts[i + 1], slot_offs)
            && let Some((d2, s2, b_src2, o2)) = as_pairable_ldr(&insts[i + 2], slot_offs)
            && let Some((r2, ss2, b_dst2, do2)) = as_pairable_str(&insts[i + 3], slot_offs)
            && s1 == ss1
            && s1 == s2
            && s1 == ss2
            && b_src == b_src2
            && b_dst == b_dst2
            && b_src == b_dst
            && d1 == r1
            && d2 == r2
            && d1 != d2
            && try_pair_ldr(&insts[i], &insts[i + 2], slot_offs).is_some()
            && try_pair_str(&insts[i + 1], &insts[i + 3], slot_offs).is_some()
        {
            let span = mem_size_bytes(s1) * 2;
            let s_lo = o1.min(o2);
            let d_lo = do1.min(do2);
            if s_lo + span <= d_lo || d_lo + span <= s_lo {
                any = true;
                break;
            }
        }
        if i + 2 < insts.len() {
            if let Some((_, s1, b1, _)) = as_pairable_ldr(&insts[i], slot_offs)
                && let Some((d2, _, _, _)) = as_pairable_ldr(&insts[i + 2], slot_offs)
                && try_pair_ldr(&insts[i], &insts[i + 2], slot_offs).is_some()
                && pure_mid_allows_hoist_ldr(&insts[i + 1], b1, d2, s1)
            {
                any = true;
                break;
            }
            if let Some((r1, s1, b1, _)) = as_pairable_str(&insts[i], slot_offs)
                && try_pair_str(&insts[i], &insts[i + 2], slot_offs).is_some()
                && pure_mid_allows_sink_str(&insts[i + 1], b1, r1, s1)
            {
                any = true;
                break;
            }
        }
        i += 1;
    }
    if !any {
        return;
    }
    let old = std::mem::take(insts);
    let mut fused: Vec<MInst> = Vec::with_capacity(old.len());
    let mut i = 0;
    while i < old.len() {
        if i + 1 < old.len() {
            if let Some(ldp) = try_pair_ldr(&old[i], &old[i + 1], slot_offs) {
                fused.push(ldp);
                i += 2;
                continue;
            }
            if let Some(stp) = try_pair_str(&old[i], &old[i + 1], slot_offs) {
                fused.push(stp);
                i += 2;
                continue;
            }
        }
        if i + 3 < old.len()
            && let Some((d1, s1, b_src, o1)) = as_pairable_ldr(&old[i], slot_offs)
            && let Some((r1, ss1, b_dst, do1)) = as_pairable_str(&old[i + 1], slot_offs)
            && let Some((d2, s2, b_src2, o2)) = as_pairable_ldr(&old[i + 2], slot_offs)
            && let Some((r2, ss2, b_dst2, do2)) = as_pairable_str(&old[i + 3], slot_offs)
            && s1 == ss1
            && s1 == s2
            && s1 == ss2
            && b_src == b_src2
            && b_dst == b_dst2
            && b_src == b_dst
            && d1 == r1
            && d2 == r2
            && d1 != d2
            && let Some(ldp) = try_pair_ldr(&old[i], &old[i + 2], slot_offs)
            && let Some(stp) = try_pair_str(&old[i + 1], &old[i + 3], slot_offs)
        {
            let span = mem_size_bytes(s1) * 2;
            let s_lo = o1.min(o2);
            let d_lo = do1.min(do2);
            if s_lo + span <= d_lo || d_lo + span <= s_lo {
                fused.push(ldp);
                fused.push(stp);
                i += 4;
                continue;
            }
        }
        if i + 2 < old.len() {
            if let Some((_, s1, b1, _)) = as_pairable_ldr(&old[i], slot_offs)
                && let Some((d2, _, _, _)) = as_pairable_ldr(&old[i + 2], slot_offs)
                && let Some(ldp) = try_pair_ldr(&old[i], &old[i + 2], slot_offs)
                && pure_mid_allows_hoist_ldr(&old[i + 1], b1, d2, s1)
            {
                fused.push(ldp);
                fused.push(old[i + 1].clone());
                i += 3;
                continue;
            }
            if let Some((r1, s1, b1, _)) = as_pairable_str(&old[i], slot_offs)
                && let Some(stp) = try_pair_str(&old[i], &old[i + 2], slot_offs)
                && pure_mid_allows_sink_str(&old[i + 1], b1, r1, s1)
            {
                fused.push(old[i + 1].clone());
                fused.push(stp);
                i += 3;
                continue;
            }
        }
        fused.push(old[i].clone());
        i += 1;
    }
    *insts = fused;
}

#[inline]
fn ldp_off_ok(sz: MemSize, off: i32) -> bool {
    match sz {
        MemSize::U64 | MemSize::F64 => (off & 7) == 0 && (-512..=504).contains(&off),
        MemSize::U32 | MemSize::F32 => (off & 3) == 0 && (-256..=252).contains(&off),
        MemSize::V128 => (off & 15) == 0 && (-1024..=1008).contains(&off),
        _ => false,
    }
}

#[inline]
fn inst_clobbers_scratch_gpr(inst: &MInst, slot_offs: &[u32]) -> bool {
    match *inst {
        MInst::SlotCopy { .. }
        | MInst::MemCpy { .. }
        | MInst::IntOvf { .. }
        | MInst::MulH { .. }
        | MInst::AtomicRmw { .. }
        | MInst::AtomicCas { .. } => true,
        MInst::LdrImm { size, off, .. }
        | MInst::StrImm { size, off, .. }
        | MInst::LdrSpill { size, off, .. }
        | MInst::StrSpill { size, off, .. } => mem_imm_needs_scratch(size, off),
        MInst::LdrSlot { size, slot, off, .. } | MInst::StrSlot { size, slot, off, .. } => {
            mem_imm_needs_scratch(size, slot_offs[slot.index()] as i32 + off)
        }
        MInst::LoadStackParam { size, off, .. } => mem_imm_needs_scratch(size, 16 + off as i32),
        MInst::StoreStackArg { size, off, .. } => mem_imm_needs_scratch(size, off as i32),
        _ => false,
    }
}

/// Sinks a loop-counter `AddSubImm` (or `AluShift(Add/Sub, amt=0)`) defining `reg` right before a trailing
/// `Cbz`/`Cbnz(reg, target)` and fuses them into Apple Silicon macro-fused `AddSubImmFlags`/`AddSubFlags + BCond`!
fn fuse_sink_sub_cbnz(mf: &mut MFunc, slot_offs: &[u32]) {
    for blk in &mut mf.blocks {
        let len = blk.insts.len();
        if len < 2 {
            continue;
        }
        // Locate trailing `Cbz`/`Cbnz` at `len - 1`, or at `len - 2` followed only by `Jump`.
        let i_br = if matches!(blk.insts[len - 1], MInst::Cbz { .. }) {
            len - 1
        } else if len >= 3
            && matches!(blk.insts[len - 1], MInst::Jump(_))
            && matches!(blk.insts[len - 2], MInst::Cbz { .. })
        {
            len - 2
        } else {
            continue;
        };
        let MInst::Cbz { reg, is64, nonzero, target } = blk.insts[i_br] else {
            continue;
        };
        if !reg.is_phys() || reg.phys_num() >= 31 {
            continue;
        }
        let r_num = reg.phys_num();

        let mut found_sub: Option<usize> = None;
        for j in (0..i_br).rev() {
            let inst = &blk.insts[j];
            if matches!(
                inst,
                MInst::Call { .. }
                    | MInst::TlsAddr { .. }
                    | MInst::Jump(_)
                    | MInst::BCond { .. }
                    | MInst::Cbz { .. }
                    | MInst::Tbz { .. }
                    | MInst::Ret { .. }
                    | MInst::TailCall { .. }
                    | MInst::Trap
                    | MInst::ParCopy(_)
            ) {
                break;
            }
            let is_candidate = match *inst {
                MInst::AddSubImm { dst, is64: s64, lhs, .. } => {
                    dst == reg && s64 == is64 && lhs.is_phys() && lhs.phys_num() < 31
                }
                MInst::AluShift { dst, is64: s64, op: AluOp::Add | AluOp::Sub, lhs, rhs, amt: 0, .. } => {
                    dst == reg && s64 == is64 && lhs.is_phys() && lhs.phys_num() < 31 && rhs.is_phys()
                }
                _ => false,
            };
            if is_candidate {
                found_sub = Some(j);
                break;
            }
            // Any intervening read or write of `reg` prevents sinking past `j`.
            let mut touches_r = false;
            for_each_gpr_use(inst, |u| {
                if u == r_num {
                    touches_r = true;
                }
            });
            for_each_phys_def(inst, |d, is_gpr| {
                if is_gpr && d == r_num {
                    touches_r = true;
                }
            });
            if touches_r || ((15..=17).contains(&r_num) && inst_clobbers_scratch_gpr(inst, slot_offs)) {
                break;
            }
        }

        let Some(i_sub) = found_sub else {
            continue;
        };

        // Verify source operand(s) of `blk.insts[i_sub]` are never overwritten in `(i_sub + 1)..i_br`.
        let (src1, src2) = match blk.insts[i_sub] {
            MInst::AddSubImm { lhs, .. } => (Some(lhs.phys_num()), None),
            MInst::AluShift { lhs, rhs, .. } => {
                (Some(lhs.phys_num()), if rhs.phys_num() < 31 { Some(rhs.phys_num()) } else { None })
            }
            _ => continue,
        };
        let mut src_clobbered = false;
        for inst in &blk.insts[(i_sub + 1)..i_br] {
            for_each_phys_def(inst, |d, is_gpr| {
                if is_gpr && (Some(d) == src1 || Some(d) == src2) {
                    src_clobbered = true;
                }
            });
            if !src_clobbered
                && (src1.is_some_and(|s| (15..=17).contains(&s)) || src2.is_some_and(|s| (15..=17).contains(&s)))
                && inst_clobbers_scratch_gpr(inst, slot_offs)
            {
                src_clobbered = true;
            }
            if src_clobbered {
                break;
            }
        }
        if src_clobbered {
            continue;
        }

        // Sink `i_sub` directly to `i_br - 1` and fuse `(sub/add, cbz/cbnz)` -> `(subs/adds, b.eq/b.ne)`!
        blk.insts[i_sub..i_br].rotate_left(1);
        let fused_setter = match blk.insts[i_br - 1] {
            MInst::AddSubImm { dst, is64, is_sub, lhs, imm12, shift12 } => {
                MInst::AddSubImmFlags { dst, is64, is_sub, lhs, imm12, shift12 }
            }
            MInst::AluShift { dst, is64, op, lhs, rhs, .. } => {
                MInst::AddSubFlags { dst, is64, is_sub: op == AluOp::Sub, lhs, rhs }
            }
            _ => unreachable!(),
        };
        blk.insts[i_br - 1] = fused_setter;
        blk.insts[i_br] = MInst::BCond { cond: if nonzero { Cond::Ne } else { Cond::Eq }, target };
    }
}

/// Fuses `LdpImm { dst1, dst2, size, base, off: 0 }` + trailing `AddSubImm { dst: base, is64: true, is_sub: false, lhs: base, imm12: inc }`
/// into `LdpPost { dst1, dst2, size, base, inc }`, sliding `LdpPost` AFTER immediately following independent
/// `[base, #off]` loads so both issue in parallel on cycle 0 with ZERO RAW address dependency on `base`!
fn fuse_post_index_ldp(mf: &mut MFunc, slot_offs: &[u32]) {
    for blk in &mut mf.blocks {
        if blk.insts.len() < 2 {
            continue;
        }
        let mut any_nop = false;
        let len = blk.insts.len();
        for i_add in 1..len {
            let MInst::AddSubImm { dst: base, is64: true, is_sub: false, lhs, imm12, shift12: false } = blk.insts[i_add]
            else {
                continue;
            };
            if base != lhs || !base.is_phys() || base.phys_num() >= 31 || imm12 == 0 {
                continue;
            }
            let base_num = base.phys_num();
            let inc = imm12 as i32;

            let mut found_ldp: Option<usize> = None;
            for j in (0..i_add).rev() {
                let inst = &blk.insts[j];
                if matches!(
                    inst,
                    MInst::Call { .. }
                        | MInst::TlsAddr { .. }
                        | MInst::Jump(_)
                        | MInst::BCond { .. }
                        | MInst::Cbz { .. }
                        | MInst::Tbz { .. }
                        | MInst::Ret { .. }
                        | MInst::TailCall { .. }
                        | MInst::Trap
                        | MInst::ParCopy(_)
                        | MInst::SlotCopy { .. }
                        | MInst::MemCpy { .. }
                        | MInst::LdpPost { .. }
                ) {
                    break;
                }
                if let MInst::LdpImm { dst1, dst2, size, base: b, off: 0 } = *inst
                    && b == base
                    && ldp_off_ok(size, inc)
                    && dst1 != dst2
                    && (size.class() != RegClass::Gpr || (dst1 != base && dst2 != base))
                {
                    found_ldp = Some(j);
                    break;
                }
                let mut defs_base = false;
                for_each_phys_def(inst, |r, is_gpr| {
                    if is_gpr && r == base_num {
                        defs_base = true;
                    }
                });
                if defs_base || ((15..=17).contains(&base_num) && inst_clobbers_scratch_gpr(inst, slot_offs)) {
                    break;
                }
                let mut uses_base = false;
                for_each_gpr_use(inst, |r| {
                    if r == base_num {
                        uses_base = true;
                    }
                });
                if uses_base {
                    let adjustable = match *inst {
                        MInst::LdpImm { size: s2, base: b2, off: o2, .. } => b2 == base && ldp_off_ok(s2, o2 - inc),
                        MInst::StpImm { src1, src2, size: s2, base: b2, off: o2 } => {
                            b2 == base
                                && (s2.class() != RegClass::Gpr || (src1 != base && src2 != base))
                                && ldp_off_ok(s2, o2 - inc)
                        }
                        MInst::LdrImm { size: s2, base: b2, off: o2, .. } => {
                            b2 == base && !mem_imm_needs_scratch(s2, o2 - inc)
                        }
                        MInst::StrImm { src, size: s2, base: b2, off: o2 } => {
                            b2 == base
                                && (s2.class() != RegClass::Gpr || src != base)
                                && !mem_imm_needs_scratch(s2, o2 - inc)
                        }
                        _ => false,
                    };
                    if !adjustable {
                        break;
                    }
                }
            }

            if let Some(i_ldp) = found_ldp
                && let MInst::LdpImm { dst1, dst2, size, base, off: 0 } = blk.insts[i_ldp]
            {
                // Slide `LdpImm(base, 0)` past immediately following independent `[base, #off]` loads (`LdpImm`/`LdrImm`)
                // so those loads keep their original positive `#off` and issue in PARALLEL with `LdpPost(base, inc)`
                // on the SAME cycle (zero RAW address dependency on `base`!).
                let ldp_is_gpr = size.class() == RegClass::Gpr;
                let mut cur_ldp = i_ldp;
                while cur_ldp + 1 < i_add {
                    let can_swap = match blk.insts[cur_ldp + 1] {
                        MInst::LdpImm { dst1: o1, dst2: o2, size: osz, base: ob, .. } if ob == base => {
                            let o_is_gpr = osz.class() == RegClass::Gpr;
                            let no_base_clobber = !o_is_gpr || (o1 != base && o2 != base);
                            let no_dst_overlap = o_is_gpr != ldp_is_gpr
                                || (o1 != dst1 && o1 != dst2 && o2 != dst1 && o2 != dst2);
                            no_base_clobber && no_dst_overlap
                        }
                        MInst::LdrImm { dst: o1, size: osz, base: ob, .. } if ob == base => {
                            let o_is_gpr = osz.class() == RegClass::Gpr;
                            let no_base_clobber = !o_is_gpr || o1 != base;
                            let no_dst_overlap = o_is_gpr != ldp_is_gpr || (o1 != dst1 && o1 != dst2);
                            no_base_clobber && no_dst_overlap
                        }
                        _ => false,
                    };
                    if !can_swap {
                        break;
                    }
                    blk.insts.swap(cur_ldp, cur_ldp + 1);
                    cur_ldp += 1;
                }
                blk.insts[cur_ldp] = MInst::LdpPost { dst1, dst2, size, base, inc };
                for inst in &mut blk.insts[(cur_ldp + 1)..i_add] {
                    match inst {
                        MInst::LdpImm { base: b2, off, .. } if *b2 == base => *off -= inc,
                        MInst::StpImm { base: b2, off, .. } if *b2 == base => *off -= inc,
                        MInst::LdrImm { base: b2, off, .. } if *b2 == base => *off -= inc,
                        MInst::StrImm { base: b2, off, .. } if *b2 == base => *off -= inc,
                        _ => {}
                    }
                }
                blk.insts[i_add] = MInst::Nop;
                any_nop = true;
            }
        }
        if any_nop {
            blk.insts.retain(|i| !matches!(i, MInst::Nop));
        }
    }
}

#[inline]
fn pair_ok(sz: MemSize, o1: i32, o2: i32) -> bool {
    match sz {
        MemSize::U64 | MemSize::F64 => o2 == o1 + 8 && (o1 & 7) == 0 && (-512..=504).contains(&o1),
        MemSize::U32 | MemSize::F32 => o2 == o1 + 4 && (o1 & 3) == 0 && (-256..=252).contains(&o1),
        MemSize::V128 => o2 == o1 + 16 && (o1 & 15) == 0 && (-1024..=1008).contains(&o1),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::SlotId;
    use crate::isel::{AluOp, CsOp, MBlock, ShiftKind};

    fn make_mfunc(insts: Vec<MInst>) -> MFunc {
        MFunc {
            func_id: 0,
            blocks: vec![MBlock { insts, succs: Vec::new(), loop_depth: 0, is_cold: false }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: vec![(16, 8, false)],
            slot_offs: vec![16],
            out_args: 0,
            local_bytes: 32,
            frame_bytes: 32,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_calls: false,
            uses_fp: false,
            has_fp_lr: false,
            frameless: true,
        }
    }

    #[test]
    fn xzr_folding_dead_scratch_cleanup_and_stp_xzr_pairing() {
        let mut mf = make_mfunc(vec![
            MInst::MovImm { dst: VReg::phys(16), is64: true, val: 0 },
            MInst::StrSlot { src: VReg::phys(16), size: MemSize::U64, slot: SlotId(0), off: 0 },
            MInst::MovImm { dst: VReg::phys(16), is64: true, val: 0 },
            MInst::StrSlot { src: VReg::phys(16), size: MemSize::U64, slot: SlotId(0), off: 8 },
            MInst::AluShift {
                dst: VReg::phys(1),
                is64: true,
                op: AluOp::Add,
                lhs: VReg::phys(0),
                rhs: VReg::phys(16),
                shift: ShiftKind::Lsl,
                amt: 0,
            },
            MInst::CSel {
                dst: VReg::phys(2),
                is64: true,
                op: CsOp::Csel,
                cond: Cond::Eq,
                tval: VReg::phys(16),
                fval: VReg::phys(1),
            },
            // `AddSubImm.lhs` encodes SP (NOT xzr) when reg == 31 -> must NEVER fold `x16` to 31!
            MInst::MovImm { dst: VReg::phys(17), is64: true, val: 0 },
            MInst::AddSubImm { dst: VReg::phys(3), is64: true, is_sub: false, lhs: VReg::phys(17), imm12: 5, shift12: false },
            // `CmpReg` against zero scratch reg upgrades to `CmpImm #0` + fuses into `Cbz`!
            MInst::CmpReg { is64: true, lhs: VReg::phys(2), rhs: VReg::phys(17), shift: ShiftKind::Lsl, amt: 0 },
            MInst::BCond { cond: Cond::Eq, target: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf);
        let ins = &mf.blocks[0].insts;

        // Both `x16` MovImm(0)s deleted and both `StrSlot`s paired into a single `stp xzr, xzr, [sp, #16]`!
        assert!(
            matches!(
                ins[0],
                MInst::StpImm { src1, src2, size: MemSize::U64, base, off: 16 }
                    if src1 == PHYS_XZR && src2 == PHYS_XZR && base == PHYS_SP
            ),
            "expected `stp xzr, xzr, [sp, #16]`, got: {ins:#?}"
        );
        // `AluShift` and `CSel` folded to `PHYS_XZR`.
        assert!(matches!(ins[1], MInst::AluShift { rhs, .. } if rhs == PHYS_XZR), "AluShift should use xzr: {ins:#?}");
        assert!(matches!(ins[2], MInst::CSel { tval, .. } if tval == PHYS_XZR), "CSel should use xzr: {ins:#?}");
        // `AddSubImm.lhs` stayed `x17` (NOT 31/SP!), so `MovImm { dst: x17, val: 0 }` is KEPT!
        assert!(
            matches!(ins[3], MInst::MovImm { dst, val: 0, .. } if dst == VReg::phys(17)),
            "x17 MovImm must remain live for AddSubImm: {ins:#?}"
        );
        assert!(
            matches!(ins[4], MInst::AddSubImm { lhs, .. } if lhs == VReg::phys(17)),
            "AddSubImm.lhs must NEVER fold to SP(31): {ins:#?}"
        );
        // `CmpReg` + `BCond::Eq` fused into `Cbz`!
        assert!(matches!(ins[5], MInst::Cbz { reg, nonzero: false, .. } if reg == VReg::phys(2)), "expected Cbz: {ins:#?}");
    }

    #[test]
    fn redundant_ldr_spill_elimination_and_invalidation() {
        let mut mf = make_mfunc(vec![
            // 1. Load spill[0] into x16, use it, then redundantly reload spill[0] into x16 (eliminated!) and into x19 (Mov!).
            MInst::LdrSpill { dst: VReg::phys(16), size: MemSize::U64, off: 0 },
            MInst::AluShift {
                dst: VReg::phys(0),
                is64: true,
                op: AluOp::Add,
                lhs: VReg::phys(0),
                rhs: VReg::phys(16),
                shift: ShiftKind::Lsl,
                amt: 0,
            },
            MInst::LdrSpill { dst: VReg::phys(16), size: MemSize::U64, off: 0 }, // redundant same reg -> deleted!
            MInst::LdrSpill { dst: VReg::phys(19), size: MemSize::U64, off: 0 }, // cached in x16 -> Mov x19, x16!
            // 2. Call invalidates x16 (caller-saved/scratch), while callee-saved x19 SURVIVES!
            MInst::Call {
                target: MCallTarget::Direct(1),
                arg_gpr_mask: 0,
                arg_fpr_mask: 0,
                ret_gpr_mask: 0,
                ret_fpr_mask: 0,
                lpad: None,
                lpad_catch: false,
            },
            MInst::LdrSpill { dst: VReg::phys(2), size: MemSize::U64, off: 0 }, // hits callee-saved x19 -> Mov x2, x19!
            // 3. Overwriting spill[0] via StrSpill invalidates x19/x2 and caches x3!
            MInst::StrSpill { src: VReg::phys(3), size: MemSize::U64, off: 0 },
            MInst::LdrSpill { dst: VReg::phys(4), size: MemSize::U64, off: 0 }, // hits x3 -> Mov x4, x3!
            // 4. Clobbering x3 and x4 forces a genuine reload on the next LdrSpill!
            MInst::AddSubImm { dst: VReg::phys(3), is64: true, is_sub: false, lhs: VReg::phys(3), imm12: 1, shift12: false },
            MInst::AddSubImm { dst: VReg::phys(4), is64: true, is_sub: false, lhs: VReg::phys(4), imm12: 1, shift12: false },
            MInst::LdrSpill { dst: VReg::phys(5), size: MemSize::U64, off: 0 }, // MUST stay LdrSpill!
            MInst::Ret { ret_gpr_mask: 0x3F, ret_fpr_mask: 0 },
        ]);
        run(&mut mf);
        let ins = &mf.blocks[0].insts;

        let ldr_spills: Vec<VReg> = ins
            .iter()
            .filter_map(|i| match *i {
                MInst::LdrSpill { dst, .. } => Some(dst),
                _ => None,
            })
            .collect();
        assert_eq!(
            ldr_spills,
            vec![VReg::phys(16), VReg::phys(5)],
            "only initial load into x16 and post-invalidation load into x5 should remain: {ins:#?}"
        );
        assert!(
            ins.iter().any(|i| matches!(i, MInst::Mov { dst, src, .. } if *dst == VReg::phys(2) && *src == VReg::phys(19))),
            "post-call LdrSpill should forward from callee-saved x19: {ins:#?}"
        );
        assert!(
            ins.iter().any(|i| matches!(i, MInst::Mov { dst, src, .. } if *dst == VReg::phys(4) && *src == VReg::phys(3))),
            "post-StrSpill LdrSpill should forward from x3: {ins:#?}"
        );
    }

    #[test]
    fn stp_and_str_slot_store_to_load_forwarding_and_invalidation() {
        // 1. MutexGuard pattern: `StrSlot(x0, 0); StrSlot(x1, 8); LdrSlot(x0, 0); LdrSlot(x2, 8)`
        //    -> `LdrSlot(x0, 0)` deleted, `LdrSlot(x2, 8)` forwarded to `Mov(x2, x1)`, and Pass 2 pairs `StpImm(x0, x1)`!
        // 2. Direct `StpImm(x3, x4, [sp, #16])` -> `LdrImm(x5, [sp, #16])` & `LdpImm(x6, x7, [sp, #16])` forwarded!
        // 3. Intervening `StrImm` to unknown ptr `x9` invalidates `sp_cache`, keeping subsequent `LdrSlot`!
        let mut mf = make_mfunc(vec![
            MInst::StrSlot { src: VReg::phys(0), size: MemSize::U64, slot: SlotId(0), off: 0 },
            MInst::StrSlot { src: VReg::phys(1), size: MemSize::U64, slot: SlotId(0), off: 8 },
            MInst::LdrSlot { dst: VReg::phys(0), size: MemSize::U64, slot: SlotId(0), off: 0 }, // self-forward -> deleted!
            MInst::LdrSlot { dst: VReg::phys(2), size: MemSize::U64, slot: SlotId(0), off: 8 }, // -> Mov x2, x1!
            MInst::StpImm {
                src1: VReg::phys(3),
                src2: VReg::phys(4),
                size: MemSize::U64,
                base: PHYS_SP,
                off: 16,
            },
            MInst::LdrImm { dst: VReg::phys(5), size: MemSize::U64, base: PHYS_SP, off: 16 }, // -> Mov x5, x3!
            MInst::LdpImm {
                dst1: VReg::phys(6),
                dst2: VReg::phys(7),
                size: MemSize::U64,
                base: PHYS_SP,
                off: 16,
            }, // -> Mov x6, x3; Mov x7, x4!
            // Unknown pointer store could alias escaped stack slot -> MUST invalidate `sp_cache`!
            MInst::StrImm { src: VReg::phys(8), size: MemSize::U64, base: VReg::phys(9), off: 0 },
            MInst::LdrSlot { dst: VReg::phys(10), size: MemSize::U64, slot: SlotId(0), off: 0 }, // MUST remain LdrSlot!
            MInst::Ret { ret_gpr_mask: 0xFF, ret_fpr_mask: 0 },
        ]);
        run(&mut mf);
        let ins = &mf.blocks[0].insts;

        // First insn must be the paired `StpImm(x0, x1, [sp, #16])`!
        assert!(
            matches!(
                ins[0],
                MInst::StpImm { src1, src2, size: MemSize::U64, base, off: 16 }
                    if src1 == VReg::phys(0) && src2 == VReg::phys(1) && base == PHYS_SP
            ),
            "expected paired StpImm(x0, x1, [sp, #16]): {ins:#?}"
        );
        // Zero `LdrImm` / `LdpImm` should remain, and ONLY the post-aliasing-store `LdrSlot(x10)` should remain!
        let remaining_loads: Vec<&MInst> = ins
            .iter()
            .filter(|i| matches!(i, MInst::LdrSlot { .. } | MInst::LdrImm { .. } | MInst::LdpImm { .. }))
            .collect();
        assert_eq!(remaining_loads.len(), 1, "only post-aliasing-store LdrSlot(x10) should remain: {ins:#?}");
        assert!(
            matches!(remaining_loads[0], MInst::LdrSlot { dst, .. } if *dst == VReg::phys(10)),
            "expected LdrSlot(x10) after aliasing StrImm: {ins:#?}"
        );
        assert!(ins.iter().any(|i| matches!(i, MInst::Mov { dst, src, .. } if *dst == VReg::phys(2) && *src == VReg::phys(1))));
        assert!(ins.iter().any(|i| matches!(i, MInst::Mov { dst, src, .. } if *dst == VReg::phys(5) && *src == VReg::phys(3))));
        assert!(ins.iter().any(|i| matches!(i, MInst::Mov { dst, src, .. } if *dst == VReg::phys(6) && *src == VReg::phys(3))));
        assert!(ins.iter().any(|i| matches!(i, MInst::Mov { dst, src, .. } if *dst == VReg::phys(7) && *src == VReg::phys(4))));
    }

    #[test]
    fn strength_reduce_mul_msub_subs_bcond_and_live_arm64_jit() {
        use crate::ir::{AbiReg, Inst, IntBinOp, SsaFn, Terminator, Ty};
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{OP_RET, TY_I8};
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        // 1. Unit verification of `peep_a64::run` on `mul #3/#5/#7/#9/#8`, `msub #7` (`fxhash_mix % 7`),
        //    `madd #5`, redundant `MovImm`/`Mov`, and `AluShift(Sub) + CmpImm(#0) + BCond(Ne) -> AddSubFlags + BCond`!
        let mut mf = make_mfunc(vec![
            MInst::MovImm { dst: VReg::phys(16), is64: true, val: 3 },
            MInst::Mul { dst: VReg::phys(1), is64: true, lhs: VReg::phys(0), rhs: VReg::phys(16) },
            MInst::MovImm { dst: VReg::phys(16), is64: true, val: 7 },
            MInst::MovImm { dst: VReg::phys(16), is64: true, val: 7 }, // redundant MovImm -> deleted!
            MInst::MAdd {
                dst: VReg::phys(2),
                is64: true,
                is_sub: true,
                lhs: VReg::phys(1),
                rhs: VReg::phys(16),
                acc: VReg::phys(0),
            }, // `x0 - x1 * 7` -> `sub x2, x1, x1, lsl #3; add x2, x0, x2`!
            MInst::MovImm { dst: VReg::phys(16), is64: true, val: 9 },
            MInst::Mul { dst: VReg::phys(3), is64: true, lhs: VReg::phys(2), rhs: VReg::phys(16) },
            MInst::Mov { dst: VReg::phys(4), src: VReg::phys(3), class: RegClass::Gpr },
            MInst::Mov { dst: VReg::phys(3), src: VReg::phys(4), class: RegClass::Gpr }, // reverse Mov -> deleted!
            MInst::AluShift {
                dst: VReg::phys(0),
                is64: true,
                op: AluOp::Sub,
                lhs: VReg::phys(4),
                rhs: VReg::phys(2),
                shift: ShiftKind::Lsl,
                amt: 0,
            },
            MInst::CmpImm { is64: true, lhs: VReg::phys(0), imm12: 0, is_cmn: false },
            MInst::BCond { cond: Cond::Ne, target: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf);
        let ins = &mf.blocks[0].insts;

        assert!(
            !ins.iter().any(|i| matches!(i, MInst::Mul { .. } | MInst::MAdd { .. })),
            "all small-constant Mul/MAdd must strength-reduce to ALU/shift ops: {ins:#?}"
        );
        assert!(
            !ins.iter().any(|i| matches!(i, MInst::MovImm { dst, .. } if *dst == VReg::phys(16))),
            "Pass 1.5 must delete dead scratch x16 MovImm constants after strength reduction: {ins:#?}"
        );
        assert!(
            ins.iter().any(|i| matches!(i, MInst::AddSubFlags { is_sub: true, .. })),
            "Sub + CmpImm(#0) + BCond(Ne) must fuse into AddSubFlags(subs) + BCond: {ins:#?}"
        );
        assert_eq!(
            ins.iter().filter(|i| matches!(i, MInst::Mov { .. })).count(),
            0,
            "reverse Mov + dead cross-branch Mov must both be eliminated: {ins:#?}"
        );

        // 2. Live Apple Silicon MAP_JIT execution of `f(x, q) = (x - q * 7) + x * 3 + q * 5 + x * 7 + q * 9`:
        //    Compiles through `compile_fn` (`isel -> regalloc -> peep_a64 -> emit_a64`) and checks bit-exactness!
        let mut f = SsaFn::new(0, "_w69_strength_mul_msub".into());
        let b0 = f.new_block();
        let x = f.new_val(Ty::I64);
        let q = f.new_val(Ty::I64);
        let m7 = f.new_val(Ty::I64);
        let sub7 = f.new_val(Ty::I64);
        let m3 = f.new_val(Ty::I64);
        let m5 = f.new_val(Ty::I64);
        let m7x = f.new_val(Ty::I64);
        let m9 = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        let s2 = f.new_val(Ty::I64);
        let s3 = f.new_val(Ty::I64);
        let out = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, x), (AbiReg::Gpr(1), Ty::I64, q)];
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: q, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: m7, ty: Ty::I64, op: IntBinOp::Mul, lhs: q, imm: 7 },
            Inst::IntBin { dst: sub7, ty: Ty::I64, op: IntBinOp::Sub, lhs: x, rhs: m7 },
            Inst::IntBinImm { dst: m3, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, imm: 3 },
            Inst::IntBinImm { dst: m5, ty: Ty::I64, op: IntBinOp::Mul, lhs: q, imm: 5 },
            Inst::IntBinImm { dst: m7x, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, imm: 7 },
            Inst::IntBinImm { dst: m9, ty: Ty::I64, op: IntBinOp::Mul, lhs: q, imm: 9 },
            Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: sub7, rhs: m3 },
            Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: m5 },
            Inst::IntBin { dst: s3, ty: Ty::I64, op: IntBinOp::Add, lhs: s2, rhs: m7x },
            Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: s3, rhs: m9 },
        ];
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);

        let mut mf_jit = crate::isel::select_fn(&f).expect("select_fn");
        crate::regalloc::allocate(&mut mf_jit).expect("allocate");
        run(&mut mf_jit);
        assert!(
            !mf_jit.blocks[0].insts.iter().any(|i| matches!(i, MInst::Mul { .. } | MInst::MAdd { .. })),
            "all #3/#5/#7/#9 Muls and msub #7 must compile with 0 Mul/MAdd instructions: {:#?}",
            mf_jit.blocks[0].insts
        );

        let nf = crate::emit_a64::compile_fn(&f).expect("compile_fn");
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 1, blocks: 4 }).expect("ModuleBuf");
        let fid = m.declare_func();
        let mut fb = FuncBuilder::new(&mut m, fid, 0);
        fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
        fb.finish();
        m.names = vec!["_w69_strength_mul_msub".into()];
        m.native_fns = vec![Some(nf)];
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage");
        let h = sym_hash("_w69_strength_mul_msub");
        for &(xv, qv) in &[
            (0i64, 0i64),
            (1, 1),
            (100, 14),
            (-77, 13),
            (i64::MAX, -99),
            (i64::MIN, 7),
            (0x1234_5678_9ABCi64, -0x0FED_CBA9i64),
        ] {
            let want = xv
                .wrapping_sub(qv.wrapping_mul(7))
                .wrapping_add(xv.wrapping_mul(3))
                .wrapping_add(qv.wrapping_mul(5))
                .wrapping_add(xv.wrapping_mul(7))
                .wrapping_add(qv.wrapping_mul(9));
            assert_eq!(jit.call_i64(h, xv, qv).unwrap(), want, "mismatch for ({xv}, {qv})");
        }
    }

    #[test]
    fn w70_hot_backedge_trampoline_inlining_and_live_jit() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{OP_RET, TY_I8};
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        // Loop `b1`: computes `x2 = x0 - 1; x1 = x1 + x0; cmp x2, #0; b.ne tramp(b3); b exit(b2)`
        // Trampoline `b3`: `mov x0, x2; b b1` -> Pass 3.2 MUST invert to `b.eq exit(b2); mov x0, x2; b b1` and clear `b3`!
        let (x0, x1, x2) = (VReg::phys(0), VReg::phys(1), VReg::phys(2));
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![
                MBlock { insts: vec![MInst::Jump(1)], succs: vec![1], loop_depth: 0, is_cold: false },
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x2, is64: true, is_sub: true, lhs: x0, imm12: 1, shift12: false },
                        MInst::AluShift { dst: x1, is64: true, op: AluOp::Add, lhs: x1, rhs: x0, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::CmpImm { is64: true, lhs: x2, imm12: 0, is_cmn: false },
                        MInst::BCond { cond: Cond::Ne, target: 3 },
                        MInst::Jump(2),
                    ],
                    succs: vec![3, 2],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x0, src: x1, class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: Vec::new(),
                    loop_depth: 0,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x0, src: x2, class: RegClass::Gpr },
                        MInst::Jump(1),
                    ],
                    succs: vec![1],
                    loop_depth: 1,
                    is_cold: false,
                },
            ],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };

        run(&mut mf);
        assert!(mf.blocks[3].insts.is_empty(), "hot backedge trampoline b3 must be inlined and emptied: {:?}", mf.blocks[3].insts);
        assert!(
            matches!(mf.blocks[1].insts.last(), Some(MInst::Jump(1))),
            "loop latch b1 must jump directly back to header b1: {:?}",
            mf.blocks[1].insts
        );

        let nf = crate::emit_a64::emit_mfunc(&mf).expect("emit_mfunc");
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 1, blocks: 4 }).expect("ModuleBuf");
        let fid = m.declare_func();
        let mut fb = FuncBuilder::new(&mut m, fid, 0);
        fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
        fb.finish();
        m.names = vec!["_w70_tramp_inline".into()];
        m.native_fns = vec![Some(nf)];
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage");
        let h = sym_hash("_w70_tramp_inline");
        assert_eq!(jit.call_i64(h, 10, 0).unwrap(), 55);
        assert_eq!(jit.call_i64(h, 1, 7).unwrap(), 8);
    }

    /// Wave 70 Lane 4: whole-block `zext_bits` tracking deletes non-adjacent redundant unsigned `Extend`
    /// and `LogicImm(And, #0xFF/#0xFFFF_FFFF)` instructions, and folds cross-register redundant extends to `Mov`.
    #[test]
    fn w70_whole_block_redundant_zext_and_andimm_cleanup() {
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x2 = VReg::phys(2);
        let x3 = VReg::phys(3);
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::LdrImm { dst: x1, size: MemSize::U8, base: x0, off: 0 },
                    // Intervening unrelated 32-bit op (breaks 1-inst lookbehind!)
                    MInst::AddSubImm { dst: x2, is64: false, is_sub: false, lhs: x3, imm12: 5, shift12: false },
                    // Redundant in-place `uxtb x1, w1` and `and x1, x1, #0xFF` -> both DELETED!
                    MInst::Extend { dst: x1, dst_64: true, src_bits: 8, signed: false, src: x1 },
                    MInst::LogicImm { dst: x1, is64: true, op: AluOp::And, lhs: x1, enc: 0x1007 },
                    // Redundant 32-bit zero-extend of `w2` (`is64: false` already cleared bits 63..32!) -> `Mov x0, x2`!
                    MInst::LogicImm { dst: x0, is64: true, op: AluOp::And, lhs: x2, enc: 0x101F },
                    MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: Vec::new(),
                loop_depth: 0,
                is_cold: false,
            }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };

        run(&mut mf);
        let insts = &mf.blocks[0].insts;
        assert!(
            !insts.iter().any(|i| matches!(i, MInst::Extend { .. } | MInst::LogicImm { .. })),
            "redundant non-adjacent Extend and LogicImm(And) must be eliminated: {insts:?}"
        );
        assert!(
            insts.iter().any(|i| matches!(
                i,
                MInst::AluShift { dst, is64: true, op: AluOp::Add, lhs, rhs, .. }
                    if *dst == x0 && (*lhs == x0 || *lhs == x2) && *rhs == x1
            )) && !insts.iter().any(|i| matches!(i, MInst::Mov { .. })),
            "cross-reg redundant LogicImm(And, #0xFFFF_FFFF) must fold away completely with zero Movs: {insts:?}"
        );
    }

    #[test]
    fn wave74_sub_cmp_fuses_to_subs() {
        let (x0, x1, x2) = (VReg::phys(0), VReg::phys(1), VReg::phys(2));
        let mut mf = make_mfunc(vec![
            MInst::AluShift {
                dst: x2,
                is64: true,
                op: AluOp::Sub,
                lhs: x0,
                rhs: x1,
                shift: ShiftKind::Lsl,
                amt: 0,
            },
            MInst::CmpReg { is64: true, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
            MInst::CSel { dst: x0, is64: true, op: CsOp::Csel, cond: Cond::Lo, tval: x1, fval: x2 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf);
        let insts = &mf.blocks[0].insts;
        assert!(
            !insts.iter().any(|i| matches!(i, MInst::CmpReg { .. })),
            "redundant CmpReg after matching Sub must be eliminated: {insts:?}"
        );
        assert!(
            insts.iter().any(|i| matches!(
                i,
                MInst::AddSubFlags { dst, is64: true, is_sub: true, lhs, rhs }
                    if *dst == x2 && *lhs == x0 && *rhs == x1
            )),
            "Sub + CmpReg must fuse into AddSubFlags (subs): {insts:?}"
        );
    }

    #[test]
    fn wave78_redundant_move_forward_prop_backward_retarget_and_bcond_safety() {
        let (x0, x1, x9, x10, x19) =
            (VReg::phys(0), VReg::phys(1), VReg::phys(9), VReg::phys(10), VReg::phys(19));

        // 1. Forward copy prop + backward def-retarget before Ret:
        //    `mov x9, x19; add x10, x9, #8; mov x0, x10; ret` -> `add x0, x19, #8; ret` (ZERO movs!)
        let mut mf1 = make_mfunc(vec![
            MInst::Mov { dst: x9, src: x19, class: RegClass::Gpr },
            MInst::AddSubImm { dst: x10, is64: true, is_sub: false, lhs: x9, imm12: 8, shift12: false },
            MInst::Mov { dst: x0, src: x10, class: RegClass::Gpr },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf1);
        let ins1 = &mf1.blocks[0].insts;
        assert!(
            !ins1.iter().any(|i| matches!(i, MInst::Mov { .. })),
            "all redundant Movs before Ret must vanish: {ins1:?}"
        );
        assert!(
            matches!(ins1[0], MInst::AddSubImm { dst, lhs, imm12: 8, .. } if dst == x0 && lhs == x19),
            "AddSubImm must retarget directly from x19 into x0: {ins1:?}"
        );

        // 2. Call-arg def-retargeting unlocks adjacent `ldp x0, x1, [x19]` with ZERO movs!
        let mut mf2 = make_mfunc(vec![
            MInst::LdrImm { dst: x9, size: MemSize::U64, base: x19, off: 0 },
            MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
            MInst::LdrImm { dst: x10, size: MemSize::U64, base: x19, off: 8 },
            MInst::Mov { dst: x1, src: x10, class: RegClass::Gpr },
            MInst::Call {
                target: MCallTarget::Direct(1),
                arg_gpr_mask: 0b11,
                arg_fpr_mask: 0,
                ret_gpr_mask: 1,
                ret_fpr_mask: 0,
                lpad: None,
                lpad_catch: false,
            },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf2);
        let ins2 = &mf2.blocks[0].insts;
        assert!(
            !ins2.iter().any(|i| matches!(i, MInst::Mov { .. })),
            "call-arg Movs must retarget directly into LdrImm/LdpImm: {ins2:?}"
        );
        assert!(
            matches!(ins2[0], MInst::LdpImm { dst1, dst2, base, off: 0, .. } if dst1 == x0 && dst2 == x1 && base == x19),
            "retargeted call-arg loads must pair into LdpImm x0, x1, [x19]: {ins2:?}"
        );

        // 3. Safety check: a Mov before a mid-block conditional branch `BCond` whose source is modified
        //    before the branch MUST NOT be deleted as dead!
        let mut mf3 = make_mfunc(vec![
            MInst::Mov { dst: x9, src: x19, class: RegClass::Gpr },
            MInst::AddSubImm { dst: x19, is64: true, is_sub: false, lhs: x19, imm12: 1, shift12: false },
            MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 0 },
            MInst::BCond { cond: Cond::Eq, target: 1 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf3.blocks.push(crate::isel::MBlock {
            insts: vec![
                MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: Vec::new(),
            loop_depth: 0,
            is_cold: false,
        });
        mf3.blocks[0].succs.push(1);
        run(&mut mf3);
        assert!(
            mf3.blocks[0].insts.iter().any(|i| matches!(i, MInst::Mov { dst, src, .. } if *dst == x9 && *src == x19)),
            "Mov live across mid-block BCond must NEVER be deleted: {:?}",
            mf3.blocks[0].insts
        );
    }

    #[test]
    fn wave79_tailcall_indirect_never_rewritten_to_callee_saved_reg() {
        let (x16, x19) = (VReg::phys(16), VReg::phys(19));
        let mut mf = make_mfunc(vec![
            MInst::Mov { dst: x16, src: x19, class: RegClass::Gpr },
            MInst::TailCall { target: MCallTarget::Indirect(x16), arg_gpr_mask: 0, arg_fpr_mask: 0 },
        ]);
        run(&mut mf);
        let ins = &mf.blocks[0].insts;
        assert!(
            ins.iter().any(|i| matches!(i, MInst::TailCall { target: MCallTarget::Indirect(r), .. } if *r == x16)),
            "TailCall Indirect MUST keep scratch x16 and NEVER substitute callee-saved x19 (restored in epilogue before br): {ins:?}"
        );
    }

    #[test]
    fn wave80_cross_block_live_in_kills_moves_across_branches() {
        let (x0, x9, x19) = (VReg::phys(0), VReg::phys(9), VReg::phys(19));
        let mut mf = make_mfunc(vec![
            MInst::LdrImm { dst: x9, size: MemSize::U64, base: x0, off: 8 },
            MInst::Mov { dst: x19, src: x9, class: RegClass::Gpr },
            MInst::Cbz { reg: x19, is64: true, nonzero: false, target: 2 },
            MInst::Jump(1),
        ]);
        mf.blocks[0].succs = vec![1, 2];
        mf.blocks.push(crate::isel::MBlock {
            insts: vec![
                MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x19, imm12: 1, shift12: false },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        });
        mf.blocks.push(crate::isel::MBlock {
            insts: vec![
                MInst::MovImm { dst: x0, is64: true, val: 0 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        });
        run(&mut mf);
        assert!(
            !mf.blocks[0].insts.iter().any(|i| matches!(i, MInst::Mov { .. })),
            "cross-block live-in analysis must see x9 dead in bb1/bb2 and retarget LdrImm directly into x19: {:?}",
            mf.blocks[0].insts
        );
        assert!(
            matches!(mf.blocks[0].insts[0], MInst::LdrImm { dst, .. } if dst == x19),
            "LdrImm must write directly into x19: {:?}",
            mf.blocks[0].insts
        );
    }

    #[test]
    fn wave81_cas_zero_expected_direct_dold_and_const_cbz_fold() {
        let (x0, x9, x10, x16, x24) =
            (VReg::phys(0), VReg::phys(9), VReg::phys(10), VReg::phys(16), VReg::phys(24));
        let mut mf = make_mfunc(vec![
            MInst::MovImm { dst: x16, is64: false, val: 0 },
            MInst::AtomicCas {
                dst_old: x9,
                dst_ok: x10,
                ty: crate::ir::Ty::I8,
                ord: crate::ir::AtomicOrd::AcqRel,
                ptr: x0,
                expected: x16,
                desired: x24,
            },
            MInst::MovImm { dst: x0, is64: true, val: 0 },
            MInst::Cbz { reg: x0, is64: true, nonzero: true, target: 1 }, // never taken -> deleted!
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf.blocks[0].succs = vec![1];
        mf.blocks.push(crate::isel::MBlock {
            insts: vec![MInst::Trap],
            succs: vec![],
            loop_depth: 0,
            is_cold: true,
        });
        run(&mut mf);
        let ins = &mf.blocks[0].insts;
        assert!(
            ins.iter().any(|i| matches!(i, MInst::AtomicCas { expected, .. } if *expected == PHYS_XZR)),
            "zero expected GPR in AtomicCas must fold to PHYS_XZR: {ins:?}"
        );
        assert!(
            !ins.iter().any(|i| matches!(i, MInst::Cbz { .. })),
            "constant-0 Cbnz must be deleted completely: {ins:?}"
        );
        assert!(
            !ins.iter().any(|i| matches!(i, MInst::MovImm { dst, .. } if *dst == x16)),
            "dead scratch MovImm(x16, #0) after PHYS_XZR AtomicCas fold must be deleted: {ins:?}"
        );
    }

    #[test]
    fn wave82_cross_block_copy_prop_kills_prologue_save_and_shares_fxhash_imm() {
        let (x0, x1, x3, x9, x20, x21) =
            (VReg::phys(0), VReg::phys(1), VReg::phys(3), VReg::phys(9), VReg::phys(20), VReg::phys(21));

        // 1. Cross-block copy propagation (`bb0: mov x21, x1; cbz x3, bb2; jmp bb1` -> `bb1: mov x0, x21; bl helper`)
        //    rewrites `bb1` to `mov x0, x1` AND deletes the newly-dead `mov x21, x1` prologue save in `bb0`!
        let mut mf1 = make_mfunc(vec![
            MInst::Mov { dst: x21, src: x1, class: RegClass::Gpr },
            MInst::Cbz { reg: x3, is64: true, nonzero: false, target: 2 },
            MInst::Jump(1),
        ]);
        mf1.blocks[0].succs = vec![1, 2];
        mf1.blocks.push(crate::isel::MBlock {
            insts: vec![
                MInst::Mov { dst: x0, src: x21, class: RegClass::Gpr },
                MInst::Call {
                    target: MCallTarget::Direct(1),
                    arg_gpr_mask: 1,
                    arg_fpr_mask: 0,
                    ret_gpr_mask: 1,
                    ret_fpr_mask: 0,
                    lpad: None,
                    lpad_catch: false,
                },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        });
        mf1.blocks.push(crate::isel::MBlock {
            insts: vec![
                MInst::MovImm { dst: x0, is64: true, val: 0 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        });
        run(&mut mf1);
        assert!(
            !mf1.blocks[0].insts.iter().any(|i| matches!(i, MInst::Mov { .. })),
            "cross-block copy prop must kill dead prologue save `mov x21, x1` in bb0: {:?}",
            mf1.blocks[0].insts
        );
        assert!(
            mf1.blocks[1].insts.iter().any(|i| matches!(i, MInst::Mov { dst, src, .. } if *dst == x0 && *src == x1)),
            "bb1 must pass `x1` directly into `x0` instead of `x21`: {:?}",
            mf1.blocks[1].insts
        );

        // 2. Cross-block 4-word `FxHash` constant sharing (`0x517cc1b727220a95`) eliminates duplicate `MovImm` AND `Mov`!
        let k = 0x517cc1b727220a95u64;
        let mut mf2 = make_mfunc(vec![
            MInst::MovImm { dst: x20, is64: true, val: k },
            MInst::Cbz { reg: x3, is64: true, nonzero: false, target: 2 },
            MInst::Jump(1),
        ]);
        mf2.blocks[0].succs = vec![1, 2];
        mf2.blocks.push(crate::isel::MBlock {
            insts: vec![
                MInst::MovImm { dst: x9, is64: true, val: k },
                MInst::Mul { dst: x0, is64: true, lhs: x0, rhs: x9 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        });
        mf2.blocks.push(crate::isel::MBlock {
            insts: vec![MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        });
        run(&mut mf2);
        assert!(
            !mf2.blocks[1].insts.iter().any(|i| matches!(i, MInst::MovImm { .. } | MInst::Mov { .. })),
            "bb1 must share x20 holding 4-word FxHash constant with ZERO MovImm/Mov: {:?}",
            mf2.blocks[1].insts
        );
        assert!(
            mf2.blocks[1].insts.iter().any(|i| matches!(i, MInst::Mul { rhs, .. } if *rhs == x20)),
            "bb1 Mul must read x20 directly: {:?}",
            mf2.blocks[1].insts
        );
    }

    #[test]
    fn wave83_add_ldr_fold_and_gap1_ldp_stp_pairing() {
        let (x0, x1, x9, x10, x11) =
            (VReg::phys(0), VReg::phys(1), VReg::phys(9), VReg::phys(10), VReg::phys(11));

        // 1. `AddSubImm(x9, x0, 16); LdrImm(x9, U64, x9, 8)` -> single `LdrImm(x9, U64, x0, 24)`!
        let mut mf1 = make_mfunc(vec![
            MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x0, imm12: 16, shift12: false },
            MInst::LdrImm { dst: x9, size: MemSize::U64, base: x9, off: 8 },
            MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf1);
        assert!(
            matches!(mf1.blocks[0].insts[0], MInst::LdrImm { dst, size: MemSize::U64, base, off: 24 } if dst == x0 && base == x0),
            "AddSubImm+LdrImm must fold into single LdrImm with combined offset 24: {:?}",
            mf1.blocks[0].insts
        );

        // 2. Gap-1 `LdrImm` & `StrImm` across 1 independent pure ALU insn pair into `LdpImm` / `StpImm`!
        let mut mf2 = make_mfunc(vec![
            MInst::LdrImm { dst: x9, size: MemSize::U64, base: x0, off: 0 },
            MInst::AddSubImm { dst: x11, is64: true, is_sub: false, lhs: x1, imm12: 5, shift12: false },
            MInst::LdrImm { dst: x10, size: MemSize::U64, base: x0, off: 8 },
            MInst::StrImm { src: x9, size: MemSize::U64, base: x11, off: 0 },
            MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x9, imm12: 1, shift12: false },
            MInst::StrImm { src: x10, size: MemSize::U64, base: x11, off: 8 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf2);
        let ins2 = &mf2.blocks[0].insts;
        assert!(
            ins2.iter().any(|i| matches!(i, MInst::LdpImm { dst1, dst2, base, off: 0, .. } if *dst1 == x9 && *dst2 == x10 && *base == x0)),
            "gap-1 loads must pair into LdpImm: {ins2:?}"
        );
        assert!(
            ins2.iter().any(|i| matches!(i, MInst::StpImm { src1, src2, base, off: 0, .. } if *src1 == x9 && *src2 == x10 && *base == x11)),
            "gap-1 stores must pair into StpImm: {ins2:?}"
        );

        // 3. Safety: gap-1 load MUST NOT pair if the middle instruction modifies the shared base register!
        let mut mf3 = make_mfunc(vec![
            MInst::LdrImm { dst: x9, size: MemSize::U64, base: x0, off: 0 },
            MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 16, shift12: false },
            MInst::LdrImm { dst: x10, size: MemSize::U64, base: x0, off: 8 },
            MInst::AluShift {
                dst: x0,
                is64: true,
                op: AluOp::Add,
                lhs: x9,
                rhs: x10,
                shift: ShiftKind::Lsl,
                amt: 0,
            },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf3);
        assert!(
            !mf3.blocks[0].insts.iter().any(|i| matches!(i, MInst::LdpImm { .. })),
            "gap-1 loads MUST NOT pair when middle instruction redefines base register x0: {:?}",
            mf3.blocks[0].insts
        );
    }

    #[test]
    fn wave83_smoking_guns_sharded_lock_mk_args_ldur_swisstable_swar() {
        let (x0, x9, x10, x19) = (VReg::phys(0), VReg::phys(9), VReg::phys(10), VReg::phys(19));
        let enc_8080 = crate::isel::encode_logical_imm(0x8080_8080_8080_8080, true).unwrap();

        // 1. `#1 Sharded::lock`: `cmp w9, #0; cset w10, eq; cbz w10, slow` -> single `cbnz w9, slow`!
        let mut mf1 = make_mfunc(vec![
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x9, imm12: 0 },
            MInst::Cset { dst: x10, cond: Cond::Eq },
            MInst::Cbz { reg: x10, is64: false, nonzero: false, target: 1 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf1.blocks[0].succs = vec![1];
        mf1.blocks.push(crate::isel::MBlock {
            insts: vec![MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
            succs: vec![],
            loop_depth: 0,
            is_cold: true,
        });
        run(&mut mf1);
        assert!(
            matches!(mf1.blocks[0].insts[0], MInst::Cbz { reg, is64: false, nonzero: true, target: 1 } if reg == x9),
            "cmp w9,#0; cset w10,eq; cbz w10,1 must collapse to single cbnz w9,1: {:?}",
            mf1.blocks[0].insts
        );

        // 2. `#3 mk_args`: `cmp x0, #0; csel x9, xzr, x0, eq` -> `x9 = x0` (0 dead cmp/csel)!
        let mut mf2 = make_mfunc(vec![
            MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 0 },
            MInst::CSel { dst: x9, is64: true, op: crate::isel::CsOp::Csel, cond: Cond::Eq, tval: PHYS_XZR, fval: x0 },
            MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x9, imm12: 1, shift12: false },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf2);
        assert!(
            !mf2.blocks[0].insts.iter().any(|i| matches!(i, MInst::CmpImm { .. } | MInst::CSel { .. } | MInst::Mov { .. })),
            "cmp x0,#0; csel x9,xzr,x0,eq must vanish completely: {:?}",
            mf2.blocks[0].insts
        );

        // 3. `sub x9, x9, #8; ldr x19, [x9]` (with x9 dead!) -> single `ldur x19, [x9, #-8]`!
        let mut mf3 = make_mfunc(vec![
            MInst::AddSubImm { dst: x9, is64: true, is_sub: true, lhs: x9, imm12: 8, shift12: false },
            MInst::LdrImm { dst: x19, size: MemSize::U64, base: x9, off: 0 },
            MInst::Mov { dst: x0, src: x19, class: RegClass::Gpr },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf3);
        assert!(
            matches!(mf3.blocks[0].insts[0], MInst::LdrImm { dst, size: MemSize::U64, base, off: -8 } if dst == x0 && base == x9),
            "sub x9,x9,#8; ldr x19,[x9] must fold into single ldur [x9,#-8]: {:?}",
            mf3.blocks[0].insts
        );

        // 4. `#2 intern_ty` SwissTable SWAR identity: `and x9,x0,#0x8080..; sub x10,x9,x9,lsr #7; orr x9,x9,x10; and x9,x9,#0x8080..`
        //    deletes all 3 redundant instructions!
        let mut mf4 = make_mfunc(vec![
            MInst::LogicImm { dst: x9, is64: true, op: AluOp::And, lhs: x0, enc: enc_8080 },
            MInst::AluShift { dst: x10, is64: true, op: AluOp::Sub, lhs: x9, rhs: x9, shift: ShiftKind::Lsr, amt: 7 },
            MInst::AluShift { dst: x9, is64: true, op: AluOp::Orr, lhs: x9, rhs: x10, shift: ShiftKind::Lsl, amt: 0 },
            MInst::LogicImm { dst: x9, is64: true, op: AluOp::And, lhs: x9, enc: enc_8080 },
            MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf4);
        assert_eq!(
            mf4.blocks[0].insts.len(),
            2,
            "SwissTable SWAR dead-3-insn identity must leave only [LogicImm(x0), Ret]: {:?}",
            mf4.blocks[0].insts
        );
    }

    #[test]
    fn wave84_intern_ty_cset_dup_cmp_swar_rbit_and_xblock_spill() {
        let (x0, x1, x9, x10, x16, x19, x20) = (
            VReg::phys(0),
            VReg::phys(1),
            VReg::phys(9),
            VReg::phys(10),
            VReg::phys(16),
            VReg::phys(19),
            VReg::phys(20),
        );
        let enc_8080 = crate::isel::encode_logical_imm(0x8080_8080_8080_8080, true).unwrap();

        // 1. `#2110` §1 `intern_ty`: `cmp x9,#0; cset w9,eq; cmp w9,#0; csel x20,xzr,x16,ne; cmp w9,#0; csel x19,xzr,x10,ne`
        //    collapses from 6 insns -> 3 insns (`cmp x9,#0; csel x20,xzr,x16,eq; csel x19,xzr,x10,eq`)!
        let mut mf1 = make_mfunc(vec![
            MInst::CmpImm { is64: true, is_cmn: false, lhs: x9, imm12: 0 },
            MInst::Cset { dst: x9, cond: Cond::Eq },
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x9, imm12: 0 },
            MInst::CSel { dst: x20, is64: true, op: crate::isel::CsOp::Csel, cond: Cond::Ne, tval: PHYS_XZR, fval: x16 },
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x9, imm12: 0 },
            MInst::CSel { dst: x19, is64: true, op: crate::isel::CsOp::Csel, cond: Cond::Ne, tval: PHYS_XZR, fval: x10 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x19, rhs: x20, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf1);
        let ins1 = &mf1.blocks[0].insts;
        assert!(
            !ins1.iter().any(|i| matches!(i, MInst::Cset { .. })),
            "redundant cset w9,eq before cmp w9,#0 + csel must be eliminated: {ins1:?}"
        );
        let cmp_cnt = ins1.iter().filter(|i| matches!(i, MInst::CmpImm { .. })).count();
        assert_eq!(cmp_cnt, 1, "duplicate cmp w9,#0 must be eliminated leaving 1 CmpImm: {ins1:?}");
        assert!(
            ins1.iter().filter(|i| matches!(i, MInst::CSel { cond: Cond::Eq, .. })).count() == 2,
            "both CSels must flip cleanly to Cond::Eq: {ins1:?}"
        );

        // 2. `#2110` §1 `intern_ty` SwissTable SWAR before `cbz` + `rbit/clz/lsr #3` across 1-hop fallthrough!
        let mut mf2 = make_mfunc(vec![
            MInst::LogicImm { dst: x9, is64: true, op: AluOp::And, lhs: x0, enc: enc_8080 },
            MInst::AluShift { dst: x10, is64: true, op: AluOp::Sub, lhs: x9, rhs: x9, shift: ShiftKind::Lsr, amt: 7 },
            MInst::AluShift { dst: x9, is64: true, op: AluOp::Orr, lhs: x9, rhs: x10, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Cbz { reg: x9, is64: true, nonzero: false, target: 2 },
        ]);
        mf2.blocks[0].succs = vec![1, 2];
        mf2.blocks.push(crate::isel::MBlock {
            insts: vec![
                MInst::IntUn { dst: x9, is64: true, op: IntUnOp::Rbit, src: x9, bswap_16: false },
                MInst::IntUn { dst: x9, is64: true, op: IntUnOp::Clz, src: x9, bswap_16: false },
                MInst::ShiftImm { dst: x9, is64: false, kind: 1, lhs: x9, amt: 3 },
                MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        });
        mf2.blocks.push(crate::isel::MBlock {
            insts: vec![
                MInst::MovImm { dst: x0, is64: true, val: 0 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        });
        run(&mut mf2);
        assert!(
            !mf2.blocks[0].insts.iter().any(|i| matches!(i, MInst::AluShift { .. })),
            "SwissTable SWAR sub+orr before cbz + 1-hop rbit/clz/lsr#3 must be deleted: {:?}",
            mf2.blocks[0].insts
        );

        // 3. `#2110` §1 Cross-block single-pred `gpr_spill` forwarding: `bb0: str x0, [sp,#0x80]; cbz x1, bb2`
        //    -> `bb1: ldr x16, [sp,#0x80]; add x0, x16, #1` eliminates the redundant `LdrSpill` reload!
        let mut mf3 = make_mfunc(vec![
            MInst::StrSpill { src: x0, size: MemSize::U64, off: 0x80 },
            MInst::Cbz { reg: x1, is64: true, nonzero: false, target: 2 },
            MInst::Jump(1),
        ]);
        mf3.blocks[0].succs = vec![1, 2];
        mf3.blocks.push(crate::isel::MBlock {
            insts: vec![
                MInst::LdrSpill { dst: x16, size: MemSize::U64, off: 0x80 },
                MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x16, imm12: 1, shift12: false },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        });
        mf3.blocks.push(crate::isel::MBlock {
            insts: vec![MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        });
        run(&mut mf3);
        assert!(
            !mf3.blocks[1].insts.iter().any(|i| matches!(i, MInst::LdrSpill { .. })),
            "cross-block single-pred gpr_spill cache must forward LdrSpill [sp,#0x80] to x0: {:?}",
            mf3.blocks[1].insts
        );
    }
}
