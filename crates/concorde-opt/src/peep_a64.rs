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

use std::cell::RefCell;

use crate::ir::{GlobalKind, IntUnOp, VecBinOp, VecElem, VecUnOp};
use crate::isel::{AluOp, Cond, CsOp, MCallTarget, MFunc, MInst, MemSize, RegClass, ShiftKind, VReg, VecTernaryOp};

const PHYS_SP: VReg = VReg::phys(31);
/// ARM64 zero register `xzr`/`wzr` (same numeric encoding `31` as `SP`; valid ONLY on non-SP-encoded read positions!).
const PHYS_XZR: VReg = VReg::phys(31);

#[inline]
fn mem_size_bytes(sz: MemSize) -> i32 {
    1i32 << sz.log2()
}

/// Decodes a single-bit ARM64 logical immediate (`enc = (N << 12) | (immr << 6) | imms`) into its bit index
/// `k` (`0..64` for `is64`, `0..32` otherwise), returning `None` for any multi-bit or replicated mask.
#[inline]
fn decode_single_bit_logical_imm(is64: bool, enc: u32) -> Option<u8> {
    let n = (enc >> 12) & 1;
    let immr = (enc >> 6) & 0x3F;
    let imms = enc & 0x3F;
    if imms != 0 || n != u32::from(is64) {
        return None;
    }
    if is64 {
        Some(((64 - immr) & 63) as u8)
    } else if immr < 32 {
        Some(((32 - immr) & 31) as u8)
    } else {
        None
    }
}

/// Returns `true` iff bit `bit` (`0..64` for `is64`, `0..32` otherwise) is `1` in the decoded ARM64 logical immediate `enc`.
#[inline]
fn logical_imm_has_bit(is64: bool, enc: u32, bit: u8) -> bool {
    if !is64 && bit >= 32 {
        return false;
    }
    let n = (enc >> 12) & 1;
    let immr = (enc >> 6) & 0x3F;
    let imms = enc & 0x3F;
    if !is64 && n != 0 {
        return false;
    }
    let highest = (n << 6) | ((!imms) & 0x3F);
    if highest == 0 {
        return false;
    }
    let len = 31 - highest.leading_zeros();
    if len == 0 || len > 6 {
        return false;
    }
    let esize = 1u32 << len;
    let levels = esize - 1;
    let s = imms & levels;
    if s == levels {
        return false;
    }
    let r = immr & levels;
    (((bit as u32) + r) & levels) <= s
}

/// Decodes a low-bit contiguous ARM64 logical immediate (`(1 << k) - 1`, `immr == 0`, e.g. `0x1f`, `0x3f`, `0xff`).
#[inline]
fn decode_low_mask_logical_imm(is64: bool, enc: u32) -> Option<u64> {
    let n = (enc >> 12) & 1;
    let immr = (enc >> 6) & 0x3F;
    let imms = enc & 0x3F;
    if immr == 0 && n == u32::from(is64) && imms < if is64 { 63 } else { 31 } {
        Some((1u64 << (imms + 1)) - 1)
    } else {
        None
    }
}

/// Decodes any valid ARM64 logical immediate `enc` (`N:immr:imms`) to its exact 32-bit or 64-bit bitmask.
#[inline]
fn decode_logical_imm_a64(is64: bool, enc: u32) -> Option<u64> {
    let n = (enc >> 12) & 1;
    let immr = (enc >> 6) & 0x3F;
    let imms = enc & 0x3F;
    if !is64 && n != 0 {
        return None;
    }
    let highest = (n << 6) | ((!imms) & 0x3F);
    if highest == 0 {
        return None;
    }
    let len = 31 - highest.leading_zeros();
    if len == 0 || len > 6 {
        return None;
    }
    let esize = 1u32 << len;
    let levels = esize - 1;
    let s = imms & levels;
    if s == levels {
        return None;
    }
    let r = immr & levels;
    let welem = if s + 1 == 64 { u64::MAX } else { (1u64 << (s + 1)) - 1 };
    let rot = if esize == 64 {
        welem.rotate_right(r)
    } else {
        let mask_e = (1u64 << esize) - 1;
        let rr = r & (esize - 1);
        let elem = ((welem >> rr) | (welem << (esize - rr))) & mask_e;
        let mut rep = elem;
        let mut sh = esize;
        let width = if is64 { 64 } else { 32 };
        while sh < width {
            rep |= rep << sh;
            sh <<= 1;
        }
        rep
    };
    Some(if is64 { rot } else { rot & 0xFFFF_FFFF })
}

/// Exact ARM64 NZCV flags `(N, Z, C, V)` for compile-time constant `CmpImm`/`CmpReg`/`TstImm`/`TstReg` folding.
#[derive(Clone, Copy)]
struct ConstNzcv {
    n: bool,
    z: bool,
    c: bool,
    v: bool,
}

impl ConstNzcv {
    /// ARM64 `ADDS` (`a + b`) / `SUBS` (`a + !b + 1`) exact NZCV computation (AddWithCarry semantics).
    #[inline]
    fn from_add_sub(is64: bool, is_sub: bool, a: u64, b: u64) -> Self {
        if is64 {
            let op2 = if is_sub { !b } else { b };
            let full = (a as u128) + (op2 as u128) + u128::from(is_sub);
            let res = full as u64;
            let sa = a >> 63;
            let sb = op2 >> 63;
            let sr = res >> 63;
            Self { n: sr != 0, z: res == 0, c: (full >> 64) != 0, v: (sa == sb) && (sr != sa) }
        } else {
            let a32 = a as u32;
            let b32 = b as u32;
            let op2 = if is_sub { !b32 } else { b32 };
            let full = (a32 as u64) + (op2 as u64) + u64::from(is_sub);
            let res = full as u32;
            let sa = a32 >> 31;
            let sb = op2 >> 31;
            let sr = res >> 31;
            Self { n: sr != 0, z: res == 0, c: (full >> 32) != 0, v: (sa == sb) && (sr != sa) }
        }
    }

    /// ARM64 `ANDS` / `TST` exact NZCV computation (`C = 0, V = 0`).
    #[inline]
    fn from_and(is64: bool, res: u64) -> Self {
        let masked = if is64 { res } else { res & 0xFFFF_FFFF };
        let n = if is64 { (masked >> 63) != 0 } else { ((masked >> 31) & 1) != 0 };
        Self { n, z: masked == 0, c: false, v: false }
    }

    #[inline]
    fn eval(self, cond: Cond) -> bool {
        match cond {
            Cond::Eq => self.z,
            Cond::Ne => !self.z,
            Cond::Hs => self.c,
            Cond::Lo => !self.c,
            Cond::Mi => self.n,
            Cond::Pl => !self.n,
            Cond::Vs => self.v,
            Cond::Vc => !self.v,
            Cond::Hi => self.c && !self.z,
            Cond::Ls => !self.c || self.z,
            Cond::Ge => self.n == self.v,
            Cond::Lt => self.n != self.v,
            Cond::Gt => !self.z && (self.n == self.v),
            Cond::Le => self.z || (self.n != self.v),
        }
    }
}

/// Removes an immediately preceding dead `CmpImm`/`CmpReg`/`TstImm`/`TstReg` from `out` when NZCV is dead
/// after the folded consumer and no intervening instruction reads or writes NZCV.
#[inline]
fn remove_dead_const_cmp(out: &mut Vec<MInst>) {
    let lo = out.len().saturating_sub(8);
    for k in (lo..out.len()).rev() {
        match out[k] {
            MInst::CmpImm { .. } | MInst::CmpReg { .. } | MInst::TstImm { .. } | MInst::TstReg { .. } => {
                out.remove(k);
                return;
            }
            MInst::BCond { .. }
            | MInst::Cset { .. }
            | MInst::CSel { .. }
            | MInst::FCSel { .. }
            | MInst::AdcSbc { .. }
            | MInst::CCmpImm { .. }
            | MInst::CCmpReg { .. } => return,
            ref mid if preserves_nzcv_a64(mid) => {}
            _ => return,
        }
    }
}

/// True iff `inst` neither reads nor writes NZCV flags and is safe to step past when sinking a single-bit
/// `TstImm` into `BCond(Eq|Ne)` -> `Tbz`/`Tbnz`.
#[inline]
fn preserves_nzcv_for_tst_sink(inst: &MInst) -> bool {
    !matches!(
        inst,
        MInst::BCond { .. }
            | MInst::Cset { .. }
            | MInst::CSel { .. }
            | MInst::FCSel { .. }
            | MInst::AdcSbc { .. }
            | MInst::CmpImm { .. }
            | MInst::CmpReg { .. }
            | MInst::CCmpImm { .. }
            | MInst::CCmpReg { .. }
            | MInst::TstImm { .. }
            | MInst::TstReg { .. }
            | MInst::FCmp { .. }
            | MInst::AddSubFlags { .. }
            | MInst::AddSubImmFlags { .. }
            | MInst::AndsImm { .. }
            | MInst::AndsReg { .. }
            | MInst::IntOvf { .. }
            | MInst::Call { .. }
            | MInst::TailCall { .. }
            | MInst::TlsAddr { .. }
            | MInst::ParCopy(_)
            | MInst::MemCpy { .. }
            | MInst::SlotCopy { .. }
            | MInst::Jump(_)
            | MInst::Cbz { .. }
            | MInst::Tbz { .. }
            | MInst::Ret { .. }
            | MInst::Trap
    )
}

/// Scans up to 6 instructions backward in `out` for a single-bit `TstImm` feeding `BCond(Eq|Ne, target)`
/// (stepping past flag-preserving instructions that do not overwrite `lhs`), fusing it into `Tbz`/`Tbnz`.
fn try_fuse_tst_imm_bcond(out: &mut Vec<MInst>, cond: Cond, target: u32) -> bool {
    let mut written_gprs = 0u32;
    let lo = out.len().saturating_sub(6);
    for k in (lo..out.len()).rev() {
        match out[k] {
            MInst::TstImm { is64, lhs, enc }
                if lhs.is_phys()
                    && lhs.phys_num() < 31
                    && (written_gprs & (1u32 << lhs.phys_num())) == 0
                    && let Some(bit) = decode_single_bit_logical_imm(is64, enc) =>
            {
                out.remove(k);
                out.push(MInst::Tbz { reg: lhs, bit, nonzero: cond == Cond::Ne, target });
                return true;
            }
            ref inst if preserves_nzcv_for_tst_sink(inst) => {
                for_each_phys_def(inst, |r, is_gpr| {
                    if is_gpr && r < 31 {
                        written_gprs |= 1u32 << r;
                    }
                });
            }
            _ => break,
        }
    }
    false
}

/// True iff NZCV flags are guaranteed dead after `old[idx]` (scans forward until the first NZCV reader,
/// flag-clobbering instruction, or end of block, since NZCV is never live across MIR blocks).
#[inline]
fn nzcv_dead_after(old: &[MInst], idx: usize) -> bool {
    for ni in &old[idx + 1..] {
        match ni {
            MInst::BCond { .. }
            | MInst::Cset { .. }
            | MInst::CSel { .. }
            | MInst::FCSel { .. }
            | MInst::AdcSbc { .. }
            | MInst::CCmpImm { .. }
            | MInst::CCmpReg { .. } => return false,
            MInst::Jump(_)
            | MInst::Ret { .. }
            | MInst::Trap
            | MInst::TailCall { .. }
            | MInst::Call { .. }
            | MInst::TlsAddr { .. }
            | MInst::CmpImm { .. }
            | MInst::CmpReg { .. }
            | MInst::TstImm { .. }
            | MInst::TstReg { .. }
            | MInst::FCmp { .. }
            | MInst::AddSubFlags { .. }
            | MInst::AddSubImmFlags { .. }
            | MInst::AndsImm { .. }
            | MInst::AndsReg { .. }
            | MInst::IntOvf { .. } => return true,
            _ => {}
        }
    }
    true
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
        MInst::StpImm { src1, src2, size, .. } | MInst::StpPost { src1, src2, size, .. }
            if size.class() == RegClass::Gpr =>
        {
            fold(src1);
            fold(src2);
        }
        MInst::CmpReg { lhs, rhs, .. }
        | MInst::TstReg { lhs, rhs, .. }
        | MInst::AluShift { lhs, rhs, .. }
        | MInst::AddSubFlags { lhs, rhs, .. }
        | MInst::AndsReg { lhs, rhs, .. }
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
pub(crate) fn for_each_phys_def(inst: &MInst, mut f: impl FnMut(u8, bool)) {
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
        | MInst::CCmpImm { .. }
        | MInst::CCmpReg { .. }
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
        MInst::Prefetch { off, .. } => {
            if prefetch_clobbers_scratch(*off) {
                f(16, true);
                f(17, true);
            }
        }
        MInst::MovImm { dst, .. }
        | MInst::SlotAddr { dst, .. }
        | MInst::ParamAddr { dst, .. }
        | MInst::GlobalAddr { dst, .. }
        | MInst::TlsAddr { dst, .. }
        | MInst::AluShift { dst, .. }
        | MInst::AddExt { dst, .. }
        | MInst::AddSubImm { dst, .. }
        | MInst::AddSubImmFlags { dst, .. }
        | MInst::AndsImm { dst, .. }
        | MInst::LogicImm { dst, .. }
        | MInst::Mul { dst, .. }
        | MInst::MAdd { dst, .. }
        | MInst::MulH { dst, .. }
        | MInst::Div { dst, .. }
        | MInst::ShiftReg { dst, .. }
        | MInst::ShiftImm { dst, .. }
        | MInst::Bitfield { dst, .. }
        | MInst::BitfieldInsert { dst, .. }
        | MInst::Extr { dst, .. }
        | MInst::Crc32 { dst, .. }
        | MInst::IntUn { dst, .. }
        | MInst::Extend { dst, .. }
        | MInst::AddSubFlags { dst, .. }
        | MInst::AndsReg { dst, .. }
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
        | MInst::VecLd1r { dst, .. }
        | MInst::VecBin { dst, .. }
        | MInst::VecUn { dst, .. }
        | MInst::VecBsl { dst, .. }
        | MInst::VecTernary { dst, .. }
        | MInst::VecXar { dst, .. }
        | MInst::VecPmull { dst, .. }
        | MInst::VecDot { dst, .. }
        | MInst::VecInsert { dst, .. }
        | MInst::Neon1 { dst, .. }
        | MInst::Neon2 { dst, .. }
        | MInst::NeonAcc { dst, .. }
        | MInst::VecMovi { dst, .. } => g(*dst, false),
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
        MInst::LdrPost { dst, size, base, .. } => {
            g(*dst, size.class() == RegClass::Gpr);
            g(*base, true);
        }
        MInst::StrPost { base, .. } | MInst::StpPost { base, .. } => {
            g(*base, true);
        }
        MInst::VecExtract { dst, elem, .. } | MInst::VecReduceAdd { dst, elem, .. } => {
            g(*dst, !matches!(elem, VecElem::F32 | VecElem::F64));
        }
    }
}

/// Calls `f(phys_num)` for every physical GPR READ by `inst` (exhaustive over `MInst`!).
pub(crate) fn for_each_phys_gpr_use(inst: &MInst, f: impl FnMut(u8)) {
    for_each_gpr_use(inst, f);
}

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
        | MInst::VecTernary { .. }
        | MInst::VecXar { .. }
        | MInst::VecPmull { .. }
        | MInst::VecDot { .. }
        | MInst::VecExtract { .. }
        | MInst::VecReduceAdd { .. }
        | MInst::Neon1 { .. }
        | MInst::Neon2 { .. }
        | MInst::NeonAcc { .. }
        | MInst::VecMovi { .. }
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
        | MInst::AndsImm { lhs: src, .. }
        | MInst::LogicImm { lhs: src, .. }
        | MInst::ShiftImm { lhs: src, .. }
        | MInst::Bitfield { src, .. }
        | MInst::IntUn { src, .. }
        | MInst::Extend { src, .. }
        | MInst::CmpImm { lhs: src, .. }
        | MInst::CCmpImm { lhs: src, .. }
        | MInst::TstImm { lhs: src, .. }
        | MInst::IntToFlt { src, .. }
        | MInst::LdrImm { base: src, .. }
        | MInst::LdpImm { base: src, .. }
        | MInst::LdpPost { base: src, .. }
        | MInst::LdrPost { base: src, .. }
        | MInst::VecLd1r { base: src, .. }
        | MInst::Prefetch { base: src, .. }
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
        MInst::StrImm { src, size, base, .. } | MInst::StrPost { src, size, base, .. } => {
            g(*base);
            if size.class() == RegClass::Gpr {
                g(*src);
            }
        }
        MInst::StpImm { src1, src2, size, base, .. } | MInst::StpPost { src1, src2, size, base, .. } => {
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
        | MInst::Extr { hi: lhs, lo: rhs, .. }
        | MInst::Crc32 { acc: lhs, val: rhs, .. }
        | MInst::BitfieldInsert { dst: lhs, src: rhs, .. }
        | MInst::AddSubFlags { lhs, rhs, .. }
        | MInst::AndsReg { lhs, rhs, .. }
        | MInst::AdcSbc { lhs, rhs, .. }
        | MInst::CmpReg { lhs, rhs, .. }
        | MInst::CCmpReg { lhs, rhs, .. }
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
fn mem_size_mask(size: MemSize) -> u64 {
    match size {
        MemSize::U8 | MemSize::S8 => 0xFF,
        MemSize::U16 | MemSize::S16 => 0xFFFF,
        MemSize::U32 | MemSize::S32 => 0xFFFF_FFFF,
        _ => u64::MAX,
    }
}

#[inline]
fn sp_cache_lookup(sp_cache: &[(i32, MemSize, VReg)], sp_off: i32, size: MemSize) -> Option<VReg> {
    let want_end = sp_off + mem_size_bytes(size);
    for &(o, s, reg) in sp_cache.iter().rev() {
        if o == sp_off && s == size {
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
fn sp_cache_insert_exact(sp_cache: &mut Vec<(i32, MemSize, VReg)>, sp_off: i32, size: MemSize, reg: VReg) {
    if sp_cache.len() >= 20 {
        sp_cache.remove(0);
    }
    sp_cache.push((sp_off, size, reg));
}

#[inline]
fn sp_cache_insert(sp_cache: &mut Vec<(i32, MemSize, VReg)>, sp_off: i32, size: MemSize, reg: VReg) {
    if !is_full_width_forward_size(size) && reg != PHYS_XZR {
        return;
    }
    sp_cache_insert_exact(sp_cache, sp_off, size, reg);
}

#[inline]
fn spill_const_kill_range(sc: &mut Vec<(i32, MemSize, u64)>, lo: i32, len: i32) {
    let hi = lo.saturating_add(len);
    sc.retain(|&(o, s, _)| !(o < hi && lo < o.saturating_add(mem_size_bytes(s))));
}

#[inline]
fn spill_const_lookup(sc: &[(i32, MemSize, u64)], off: i32, size: MemSize) -> Option<u64> {
    for &(o, s, val) in sc.iter().rev() {
        if o == off && s == size {
            return Some(val);
        }
    }
    None
}

/// Little-endian lookup of a constant stored to `[sp, #off]` at width `>= size` (e.g. `str xzr, [sp, #0x70]`
/// followed by `ldr x16` / `ldr w16` / `ldrb w16`), returning the exact 64-bit register value produced by `LdrSpill`.
#[inline]
fn spill_const_lookup_le(sc: &[(i32, MemSize, u64)], off: i32, size: MemSize) -> Option<u64> {
    if size.class() != RegClass::Gpr {
        return None;
    }
    let want_bytes = mem_size_bytes(size);
    for &(o, s, val) in sc.iter().rev() {
        if o == off && s.class() == RegClass::Gpr && mem_size_bytes(s) >= want_bytes {
            return Some(match size {
                MemSize::U8 => val & 0xFF,
                MemSize::U16 => val & 0xFFFF,
                MemSize::U32 => val & 0xFFFF_FFFF,
                MemSize::U64 => val,
                MemSize::S8 => (val as i8) as i64 as u64,
                MemSize::S16 => (val as i16) as i64 as u64,
                MemSize::S32 => (val as i32) as i64 as u64,
                _ => return None,
            });
        }
    }
    None
}

#[inline]
fn spill_const_insert(sc: &mut Vec<(i32, MemSize, u64)>, off: i32, size: MemSize, val: u64) {
    if sc.len() >= 16 {
        sc.remove(0);
    }
    sc.push((off, size, val));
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

    // 1. Call/TLS clobbers (exact IPRA clobber masks for `Call`, full caller-saved masks for `TlsAddr`,
    //    upper 64b of `d8..=d15`, and any escaped stack slot memory!).
    match *inst {
        MInst::Call { clobber_gpr, clobber_fpr, .. } => {
            for r in 0..=18usize {
                if (clobber_gpr & (1u32 << r)) != 0 {
                    gpr_spill[r] = None;
                    const_gprs[r] = None;
                }
            }
            *zero_gprs &= !clobber_gpr;
            for r in 0..32usize {
                if (8..=15).contains(&r) {
                    if matches!(fpr_spill[r], Some((_, MemSize::V128))) {
                        fpr_spill[r] = None;
                    }
                } else if (clobber_fpr & (1u32 << r)) != 0 {
                    fpr_spill[r] = None;
                }
            }
            sp_cache.clear();
        }
        MInst::TlsAddr { .. } => {
            // Darwin TLV (`_tlv_get_addr`), Linux Local-Exec, and Linux TLSDESC preserve `x2..=x15`, `x19..=x28`,
            // `v0..=v31`, and all user stack/spill memory — only `x0, x1, x16, x17` (+ `lr`) are clobbered!
            for r in [0usize, 1, 16, 17] {
                gpr_spill[r] = None;
                const_gprs[r] = None;
            }
            *zero_gprs &= !((1u32 << 0) | (1u32 << 1) | (1u32 << 16) | (1u32 << 17));
        }
        _ => {}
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
        MInst::VecBsl { .. }
        | MInst::VecInsert { .. }
        | MInst::VecReduceAdd { .. }
        | MInst::VecDot { .. }
        | MInst::NeonAcc { .. } => {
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
            let narrow_clean = matches!(size, MemSize::U8 | MemSize::U16 | MemSize::U32)
                && const_gpr_val(src, const_gprs).is_some_and(|cv| (cv & !mem_size_mask(size)) == 0);
            if narrow_clean {
                sp_cache_insert_exact(sp_cache, sp_off, size, src);
            } else {
                sp_cache_insert(sp_cache, sp_off, size, src);
            }
        }
        MInst::StrImm { src, size, base, off } if base == PHYS_SP => {
            sp_cache_kill_range(sp_cache, off, mem_size_bytes(size));
            let narrow_clean = matches!(size, MemSize::U8 | MemSize::U16 | MemSize::U32)
                && const_gpr_val(src, const_gprs).is_some_and(|cv| (cv & !mem_size_mask(size)) == 0);
            if narrow_clean {
                sp_cache_insert_exact(sp_cache, off, size, src);
            } else {
                sp_cache_insert(sp_cache, off, size, src);
            }
        }
        MInst::StpImm { src1, src2, size, base, off } if base == PHYS_SP => {
            let stride = mem_size_bytes(size);
            sp_cache_kill_range(sp_cache, off, stride * 2);
            sp_cache_insert(sp_cache, off, size, src1);
            sp_cache_insert(sp_cache, off + stride, size, src2);
        }
        // Any `LdrSlot`/`LdrImm(SP)` (including narrow `U8`/`U16`/`U32`/`S8`/`S16`/`S32`!) already produces the exact
        // zero/sign-extended register value in `dst`, so caching it eliminates duplicate `[sp]` tag/discriminant loads!
        MInst::LdrSlot { dst, size, slot, off } => {
            let sp_off = slot_offs[slot.index()] as i32 + off;
            sp_cache_insert_exact(sp_cache, sp_off, size, dst);
        }
        MInst::LdrImm { dst, size, base, off } if base == PHYS_SP => {
            sp_cache_insert_exact(sp_cache, off, size, dst);
        }
        MInst::LdpImm { dst1, dst2, size, base, off } if base == PHYS_SP && is_full_width_forward_size(size) => {
            let stride = mem_size_bytes(size);
            sp_cache_insert(sp_cache, off, size, dst1);
            sp_cache_insert(sp_cache, off + stride, size, dst2);
        }
        _ => {}
    }
}

/// Returns `Some(bits)` (`1..=63` for 64-bit, `1..=31` for 32-bit) if `LogicImm(And, is64, enc)` / `AndsImm`
/// is ANY contiguous low-bit mask `(1 << bits) - 1` (`0x1`, `0x3`, `0x7`, `0xF`, `0x1F`, `0x3F`, `0x7F`, `0xFF`, `0xFFFF`, `0xFFFF_FFFF`, ...).
#[inline]
fn logic_and_low_mask_bits(is64: bool, enc: u32) -> Option<u8> {
    if is64 {
        if (enc & 0x1FC0) == 0x1000 && (enc & 0x3F) < 63 {
            Some(((enc & 0x3F) as u8) + 1)
        } else {
            None
        }
    } else if (enc & 0x1FC0) == 0 && (enc & 0x3F) < 31 {
        Some(((enc & 0x3F) as u8) + 1)
    } else {
        None
    }
}

/// Calls `f(dst, max_active_low_bits)` for every GPR destination where `inst` guarantees all bits above
/// `max_active_low_bits` are zero (handles 1-dst and 2-dst ops like `LdpImm(U32)`, `LdpPost(U32)`, `AtomicCas`, `IntOvf`).
#[inline]
fn for_each_zext_def(inst: &MInst, mut f: impl FnMut(VReg, u8)) {
    use crate::ir::Ty;
    match *inst {
        MInst::Cset { dst, .. } => f(dst, 1),
        MInst::LdrImm { dst, size, .. }
        | MInst::LdrPost { dst, size, .. }
        | MInst::LdrReg { dst, size, .. }
        | MInst::LdrSlot { dst, size, .. }
        | MInst::LdrSpill { dst, size, .. }
        | MInst::LoadStackParam { dst, size, .. } => match size {
            MemSize::U8 => f(dst, 8),
            MemSize::U16 => f(dst, 16),
            MemSize::U32 => f(dst, 32),
            _ => {}
        },
        MInst::LdpImm { dst1, dst2, size: MemSize::U32, .. }
        | MInst::LdpPost { dst1, dst2, size: MemSize::U32, .. } => {
            f(dst1, 32);
            f(dst2, 32);
        }
        MInst::Extend { dst, src_bits, signed: false, .. } => f(dst, src_bits),
        MInst::Bitfield { dst, signed: false, width, .. } => f(dst, width),
        MInst::MovImm { dst, is64, val } => {
            let v = if is64 { val } else { val & 0xFFFF_FFFF };
            f(dst, (64 - v.leading_zeros()) as u8);
        }
        MInst::LogicImm { dst, is64, op: AluOp::And, enc, .. } | MInst::AndsImm { dst, is64, enc, .. } => {
            if let Some(mb) = logic_and_low_mask_bits(is64, enc) {
                f(dst, mb);
            } else if !is64 {
                f(dst, 32);
            }
        }
        MInst::ShiftImm { dst, is64: true, kind: 1, amt, .. } if amt > 0 && amt < 64 => f(dst, 64 - amt),
        MInst::ShiftImm { dst, is64: false, kind: 1, amt, .. } if amt > 0 && amt < 32 => f(dst, 32 - amt),
        MInst::IntUn { dst, op: IntUnOp::Clz, .. } => f(dst, 7),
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
        | MInst::BitfieldInsert { dst, is64: false, .. }
        | MInst::Extr { dst, is64: false, .. }
        | MInst::Crc32 { dst, .. }
        | MInst::CSel { dst, is64: false, .. }
        | MInst::AddSubFlags { dst, is64: false, .. }
        | MInst::AndsReg { dst, is64: false, .. }
        | MInst::AdcSbc { dst, is64: false, .. }
        | MInst::FltToInt { dst, dst_64: false, .. }
        | MInst::FMovGpr { dst, is64: false, to_fpr: false, .. } => f(dst, 32),
        MInst::AtomicLoad { dst, ty, .. } | MInst::AtomicRmw { dst, ty, .. } => match ty {
            Ty::I8 => f(dst, 8),
            Ty::I16 => f(dst, 16),
            Ty::I32 => f(dst, 32),
            _ => {}
        },
        MInst::AtomicCas { dst_old, dst_ok, ty, .. } => {
            match ty {
                Ty::I8 => f(dst_old, 8),
                Ty::I16 => f(dst_old, 16),
                Ty::I32 => f(dst_old, 32),
                _ => {}
            }
            f(dst_ok, 1);
        }
        MInst::IntOvf { dst_val, dst_ovf, ty, .. } => {
            if matches!(ty, Ty::I8 | Ty::I16 | Ty::I32) {
                f(dst_val, 32);
            }
            f(dst_ovf, 1);
        }
        MInst::VecExtract { dst, elem, .. } | MInst::VecReduceAdd { dst, elem, .. } => match elem {
            VecElem::I8 => f(dst, 8),
            VecElem::I16 => f(dst, 16),
            VecElem::I32 => f(dst, 32),
            _ => {}
        },
        _ => {}
    }
}

/// Widens an active-bit count onto a finite height-9 lattice `{0, 1, 7, 8, 15, 16, 31, 32, 64}` so iterative
/// CFG `run_cfg_zext_elim` ALWAYS converges quickly even across counter loops (`add x25, x25, #8`)!
#[inline]
fn widen_zext_bits(bits: u8) -> u8 {
    match bits {
        0 => 0,
        1 => 1,
        2..=7 => 7,
        8 => 8,
        9..=15 => 15,
        16 => 16,
        17..=31 => 31,
        32 => 32,
        _ => 64,
    }
}

/// Updates per-GPR guaranteed zero-extended bit widths `zext_bits[0..31]` across `inst` (shared identically by
/// `eliminate_redundant_zext`, `compute_block_zext_exit`, and `eliminate_redundant_cmp_a64`).
fn update_zext_bits_for_inst(inst: &MInst, slot_offs: &[u32], zext_bits: &mut [u8; 31]) {
    let known = |reg: VReg, zb: &[u8; 31]| -> u8 {
        if reg == PHYS_XZR {
            0
        } else if reg.is_phys() && (reg.phys_num() as usize) < 31 {
            zb[reg.phys_num() as usize]
        } else {
            64
        }
    };
    let call_clob = match *inst {
        MInst::Call { clobber_gpr, .. } => clobber_gpr,
        MInst::TlsAddr { .. } => 0x0003_0003,
        _ => 0,
    };
    if call_clob != 0 {
        for r in 0..=18usize {
            if (call_clob & (1u32 << r)) != 0 {
                zext_bits[r] = 64;
            }
        }
    }
    if inst_clobbers_scratch_gpr(inst, slot_offs) {
        zext_bits[15] = 64;
        zext_bits[16] = 64;
        zext_bits[17] = 64;
    }
    match *inst {
        MInst::ParCopy(_) => zext_bits.fill(64),
        MInst::Mov { dst, src, class: RegClass::Gpr } => {
            let sk = known(src, zext_bits);
            if dst.is_phys() && (dst.phys_num() as usize) < 31 {
                zext_bits[dst.phys_num() as usize] = sk;
            }
        }
        MInst::AddSubImm { dst, is64, is_sub: false, lhs, imm12, shift12: false }
            if dst.is_phys() && (dst.phys_num() as usize) < 31 =>
        {
            let lk = known(lhs, zext_bits);
            let w: u8 = if is64 { 64 } else { 32 };
            let bits = if lk <= 30 {
                let max_v = ((1u64 << lk) - 1) + (imm12 as u64);
                widen_zext_bits(((64 - max_v.leading_zeros()) as u8).min(w)).min(w)
            } else {
                w
            };
            zext_bits[dst.phys_num() as usize] = bits;
        }
        MInst::CSel { dst, is64, op, tval, fval, .. }
            if dst.is_phys() && (dst.phys_num() as usize) < 31 =>
        {
            let w: u8 = if is64 { 64 } else { 32 };
            let tk = known(tval, zext_bits);
            let fk = known(fval, zext_bits);
            let bits = match op {
                CsOp::Csel => tk.max(fk).min(w),
                CsOp::Csinc if fk <= 30 => {
                    let f1 = widen_zext_bits((64 - (((1u64 << fk) - 1) + 1).leading_zeros()) as u8);
                    tk.max(f1).min(w)
                }
                _ => w,
            };
            zext_bits[dst.phys_num() as usize] = bits;
        }
        MInst::AluShift { dst, is64, op, lhs, rhs, shift: ShiftKind::Lsl, amt: 0 }
            if dst.is_phys()
                && (dst.phys_num() as usize) < 31
                && matches!(op, AluOp::Orr | AluOp::Eor | AluOp::And) =>
        {
            let w: u8 = if is64 { 64 } else { 32 };
            let lk = known(lhs, zext_bits);
            let rk = known(rhs, zext_bits);
            let bits = match op {
                AluOp::And => lk.min(rk).min(w),
                _ => lk.max(rk).min(w),
            };
            zext_bits[dst.phys_num() as usize] = bits;
        }
        MInst::ShiftImm { dst, is64, kind: 1, lhs, amt }
            if dst.is_phys() && (dst.phys_num() as usize) < 31 =>
        {
            let w: u8 = if is64 { 64 } else { 32 };
            let lk = known(lhs, zext_bits).min(w);
            zext_bits[dst.phys_num() as usize] = lk.saturating_sub(amt);
        }
        MInst::ShiftImm { dst, is64, kind: 0, lhs, amt }
            if dst.is_phys() && (dst.phys_num() as usize) < 31 =>
        {
            let w: u8 = if is64 { 64 } else { 32 };
            let lk = known(lhs, zext_bits);
            zext_bits[dst.phys_num() as usize] = widen_zext_bits(lk.saturating_add(amt).min(w)).min(w);
        }
        // Wave 117 + Wave 121: Preserve narrow `zext_bits` across `LogicImm(And)` / `AndsImm`, `AluShift(And|Bic)`
        // (any shift!), `AndsReg`, and narrow-bounded `AddSubImm(is_sub: false)` (`ldrb; add #1 -> <= 9 bits <= 16`)!
        MInst::LogicImm { dst, is64, op: AluOp::And, lhs, enc } | MInst::AndsImm { dst, is64, lhs, enc }
            if dst.is_phys() && (dst.phys_num() as usize) < 31 =>
        {
            let w: u8 = if is64 { 64 } else { 32 };
            let lk = known(lhs, zext_bits).min(w);
            let mb = logic_and_low_mask_bits(is64, enc).unwrap_or(w);
            zext_bits[dst.phys_num() as usize] = lk.min(mb);
        }
        MInst::AluShift { dst, is64, op: AluOp::And | AluOp::Bic, lhs, .. }
            if dst.is_phys() && (dst.phys_num() as usize) < 31 =>
        {
            let w: u8 = if is64 { 64 } else { 32 };
            zext_bits[dst.phys_num() as usize] = known(lhs, zext_bits).min(w);
        }
        MInst::AndsReg { dst, is64, is_bic, lhs, rhs, amt, .. }
            if dst.is_phys() && (dst.phys_num() as usize) < 31 =>
        {
            let w: u8 = if is64 { 64 } else { 32 };
            let lk = known(lhs, zext_bits).min(w);
            let bits = if !is_bic && amt == 0 {
                lk.min(known(rhs, zext_bits))
            } else {
                lk
            };
            zext_bits[dst.phys_num() as usize] = bits;
        }
        MInst::AddSubImm { dst, is64, is_sub: false, lhs, imm12, shift12: false }
        | MInst::AddSubImmFlags { dst, is64, is_sub: false, lhs, imm12, shift12: false }
            if dst.is_phys() && (dst.phys_num() as usize) < 31 && known(lhs, zext_bits) <= 30 =>
        {
            let w: u8 = if is64 { 64 } else { 32 };
            let lk = known(lhs, zext_bits);
            let max_v = ((1u64 << lk) - 1) + (imm12 as u64);
            let bits = (64 - max_v.leading_zeros()) as u8;
            zext_bits[dst.phys_num() as usize] = bits.min(w);
        }
        _ => {
            for_each_phys_def(inst, |reg, is_gpr| {
                if is_gpr && (reg as usize) < 31 {
                    zext_bits[reg as usize] = 64;
                }
            });
            for_each_zext_def(inst, |dst, bits| {
                if dst.is_phys() && (dst.phys_num() as usize) < 31 {
                    zext_bits[dst.phys_num() as usize] = bits;
                }
            });
        }
    }
}

/// Whole-block redundant unsigned & known-positive signed `Extend` (`uxtb`/`uxth`/`uxtw`/`sxtb`/`sxth`/`sxtw`)
/// and `LogicImm(And, #0xFF/#0xFFFF/#0xFFFF_FFFF)` elimination!
fn eliminate_redundant_zext(insts: &mut Vec<MInst>, slot_offs: &[u32], mut zext_bits: [u8; 31]) -> [u8; 31] {
    if insts.is_empty() {
        return zext_bits;
    }
    // Track `and r, orig, #0x1f/#0x3f` so ARM64 hardware-masked `ShiftReg` (`lsl`/`lsr`/`asr`/`ror`) reads `orig` directly!
    let mut shift_mask_src: [Option<(VReg, u64)>; 31] = [None; 31];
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
            // Sign-extend of a value whose active low bits are strictly `< src_bits` (sign bit is guaranteed 0,
            // e.g. `cset w10, hs; sxtb w10, w10` in `intern_predicate`!) is a 100% no-op / register copy!
            MInst::Extend { dst, src_bits, signed: true, src, .. } if known(src, &zext_bits) < src_bits => {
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
            // Wave 117: Collapse `tst lhs, #0xFF/#0xFFFF; b.eq/b.ne target` -> 1-insn `cbz/cbnz lhs, target`
            // whenever `lhs` is already proven zero-extended within the low mask (`ldrb`/`ldrh`/`cset`/`and #0xFF`)!
            MInst::TstImm { is64, lhs, enc }
                if r + 1 < insts.len()
                    && lhs.is_phys()
                    && lhs.phys_num() < 31
                    && let Some(mb) = logic_and_low_mask_bits(is64, enc)
                    && known(lhs, &zext_bits) <= mb
                    && let MInst::BCond { cond: c @ (Cond::Eq | Cond::Ne), target } = insts[r + 1]
                    && nzcv_dead_after(insts, r + 1) =>
            {
                insts[r + 1] = MInst::Nop;
                inst = MInst::Cbz { reg: lhs, is64, nonzero: c == Cond::Ne, target };
            }
            MInst::ShiftReg { dst, is64, kind, lhs, rhs }
                if rhs.is_phys() && (rhs.phys_num() as usize) < 31 =>
            {
                if let Some((orig, mask)) = shift_mask_src[rhs.phys_num() as usize]
                    && ((!is64 && mask == 0x1F) || (is64 && mask == 0x3F))
                {
                    inst = MInst::ShiftReg { dst, is64, kind, lhs, rhs: orig };
                }
            }
            _ => {}
        }

        if drop_inst {
            continue;
        }

        // Update `shift_mask_src` soundly across calls, implicit scratch clobbers, and GPR defs.
        let call_clob = match inst {
            MInst::Call { clobber_gpr, .. } => clobber_gpr,
            MInst::TlsAddr { .. } => 0x0003_0003,
            _ => 0,
        };
        if call_clob != 0 {
            for r in 0..=18usize {
                if (call_clob & (1u32 << r)) != 0 {
                    shift_mask_src[r] = None;
                }
            }
            for slot in &mut shift_mask_src {
                if let Some((orig, _)) = *slot
                    && orig.is_phys()
                    && orig.phys_num() <= 18
                    && (call_clob & (1u32 << orig.phys_num())) != 0
                {
                    *slot = None;
                }
            }
        }
        if inst_clobbers_scratch_gpr(&inst, slot_offs) {
            shift_mask_src[15] = None;
            shift_mask_src[16] = None;
            shift_mask_src[17] = None;
            for slot in &mut shift_mask_src {
                if let Some((orig, _)) = *slot
                    && orig.is_phys()
                    && matches!(orig.phys_num(), 15..=17)
                {
                    *slot = None;
                }
            }
        }
        for_each_phys_def(&inst, |reg, is_gpr| {
            if is_gpr && (reg as usize) < 31 {
                shift_mask_src[reg as usize] = None;
                for slot in &mut shift_mask_src {
                    if let Some((orig, _)) = *slot
                        && orig == VReg::phys(reg)
                    {
                        *slot = None;
                    }
                }
            }
        });
        if let MInst::LogicImm { dst, is64, op: AluOp::And, lhs, enc } = inst
            && dst.is_phys()
            && (dst.phys_num() as usize) < 31
            && lhs.is_phys()
            && (lhs.phys_num() as usize) < 31
            && dst != lhs
            && let Some(mask) = decode_low_mask_logical_imm(is64, enc)
            && matches!(mask, 0x1F | 0x3F)
        {
            shift_mask_src[dst.phys_num() as usize] = Some((lhs, mask));
        }

        update_zext_bits_for_inst(&inst, slot_offs, &mut zext_bits);
        insts[w] = inst;
        w += 1;
    }
    insts.truncate(w);
    // Dedicated scratch GPRs `x15..=x17` are never live across blocks.
    zext_bits[15..=17].fill(64);
    zext_bits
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
        | MInst::AndsImm { dst, is64: false, .. }
        | MInst::AndsReg { dst, is64: false, .. }
        | MInst::LogicImm { dst, is64: false, .. }
        | MInst::Mul { dst, is64: false, .. }
        | MInst::MAdd { dst, is64: false, .. }
        | MInst::Div { dst, is64: false, .. }
        | MInst::ShiftReg { dst, is64: false, .. }
        | MInst::ShiftImm { dst, is64: false, .. }
        | MInst::BitfieldInsert { dst, is64: false, .. }
        | MInst::Extr { dst, is64: false, .. }
        | MInst::Crc32 { dst, .. }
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
            | MInst::CCmpImm { .. }
            | MInst::CCmpReg { .. }
            | MInst::TstImm { .. }
            | MInst::TstReg { .. }
            | MInst::FCmp { .. }
            | MInst::AddSubFlags { .. }
            | MInst::AddSubImmFlags { .. }
            | MInst::AndsImm { .. }
            | MInst::AndsReg { .. }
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
        MInst::CmpImm { is64, lhs: a, imm12, is_cmn } if a.is_phys() && a.phys_num() < 31 && imm12 > 0 => {
            let a_num = a.phys_num();
            let want_sub = !is_cmn;
            for j in (lo..out.len()).rev() {
                if let MInst::AddSubImm { dst: d, is64: s64, is_sub, lhs: a2, imm12: i2, shift12: false } = out[j]
                    && s64 == is64
                    && is_sub == want_sub
                    && a2 == a
                    && i2 == imm12
                    && d != a
                    && d.is_phys()
                    && d.phys_num() < 31
                {
                    out[j] = MInst::AddSubImmFlags { dst: d, is64, is_sub, lhs: a, imm12, shift12: false };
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

/// Reverse fusion (Wave 123): fuses a preceding `cmp a, #imm`/`cmp a, b`/`tst a, #mask`/`tst a, b` within a 4-insn
/// flag-preserving window into the following matching `sub`/`add`/`and` -> single `subs`/`adds`/`ands`!
/// Handles `dst == lhs` (e.g. `rustc` `DroplessArena`/`TypedArena`: `cmp x9, #0x38; sub x9, x9, #0x38` -> `subs x9, x9, #0x38`)
/// because ARM64 reads `rn` before writing `rd`, producing 100% identical register & NZCV outputs.
fn try_fuse_cmp_then_alu(out: &mut Vec<MInst>, inst: &MInst, slot_offs: &[u32]) -> Option<MInst> {
    let lo = out.len().saturating_sub(4);
    match *inst {
        MInst::AddSubImm { dst, is64, is_sub, lhs, imm12, shift12: false }
            if dst.is_phys() && dst.phys_num() < 31 && lhs.is_phys() && lhs.phys_num() < 31 =>
        {
            let a_num = lhs.phys_num();
            for j in (lo..out.len()).rev() {
                if let MInst::CmpImm { is64: c64, is_cmn, lhs: cl, imm12: ci } = out[j]
                    && c64 == is64
                    && is_sub == !is_cmn
                    && cl == lhs
                    && ci == imm12
                {
                    out.remove(j);
                    return Some(MInst::AddSubImmFlags { dst, is64, is_sub, lhs, imm12, shift12: false });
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
            None
        }
        MInst::AluShift { dst, is64, op: AluOp::Sub, lhs, rhs, amt: 0, .. }
            if dst.is_phys() && dst.phys_num() < 31 && lhs.is_phys() && rhs.is_phys() =>
        {
            let a_num = lhs.phys_num();
            let b_num = rhs.phys_num();
            for j in (lo..out.len()).rev() {
                if let MInst::CmpReg { is64: c64, lhs: cl, rhs: cr, amt: 0, .. } = out[j]
                    && c64 == is64
                    && cl == lhs
                    && cr == rhs
                {
                    out.remove(j);
                    return Some(MInst::AddSubFlags { dst, is64, is_sub: true, lhs, rhs });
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
            None
        }
        MInst::LogicImm { dst, is64, op: AluOp::And, lhs, enc }
            if dst.is_phys() && dst.phys_num() < 31 && lhs.is_phys() =>
        {
            let a_num = lhs.phys_num();
            for j in (lo..out.len()).rev() {
                if let MInst::TstImm { is64: c64, lhs: cl, enc: ce } = out[j]
                    && c64 == is64
                    && cl == lhs
                    && ce == enc
                {
                    out.remove(j);
                    return Some(MInst::AndsImm { dst, is64, lhs, enc });
                }
                if inst_touches_flags_or_barrier(&out[j]) {
                    break;
                }
                let mut clobbers_a = false;
                for_each_phys_def(&out[j], |r, is_gpr| {
                    if is_gpr && a_num < 31 && r == a_num {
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
            None
        }
        MInst::AluShift { dst, is64, op: AluOp::And, lhs, rhs, shift, amt }
            if dst.is_phys() && dst.phys_num() < 31 && lhs.is_phys() && rhs.is_phys() =>
        {
            let a_num = lhs.phys_num();
            let b_num = rhs.phys_num();
            for j in (lo..out.len()).rev() {
                if let MInst::TstReg { is64: c64, lhs: cl, rhs: cr, shift: cs, amt: ca } = out[j]
                    && c64 == is64
                    && ((cl == lhs && cr == rhs && cs == shift && ca == amt)
                        || (amt == 0 && ca == 0 && cl == rhs && cr == lhs))
                {
                    out.remove(j);
                    return Some(MInst::AndsReg { dst, is64, is_bic: false, lhs, rhs, shift, amt });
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
            None
        }
        _ => None,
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
        MInst::LoadStackParam { dst, size, off } => Some((dst, size, VReg::phys(29), 16 + off as i32)),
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

#[derive(Clone, Copy)]
struct ForwardPreds {
    preds: [u32; 4],
    len: u8,
}

impl ForwardPreds {
    const EMPTY: Self = Self { preds: [0; 4], len: 0 };
}

/// Computes forward-DAG clean predecessors (`1..=4` preds `p < bi`) iff `bi > 0`, `bi` is NOT a landing pad,
/// every incoming CFG edge `p` satisfies `p < bi`, and every `p` has no GPR/FPR/memory writes after its first branch
/// (enabling exact single-pred inheritance AND multi-pred diamond intersection for `gpr_spill`/`sp_cache`/`copy_src`!).
fn compute_forward_preds_a64(mf: &MFunc) -> Vec<ForwardPreds> {
    let nb = mf.blocks.len();
    let mut fp = vec![ForwardPreds::EMPTY; nb];
    if nb <= 1 {
        return fp;
    }
    let mut invalid = vec![false; nb];
    let mut is_lpad = vec![false; nb];
    let mut clean_pred = vec![true; nb];

    let add_edge = |fp: &mut [ForwardPreds], invalid: &mut [bool], from: usize, to: usize| {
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
            match *inst {
                MInst::Jump(t) => {
                    saw_branch = true;
                    add_edge(&mut fp, &mut invalid, bi, t as usize);
                }
                MInst::BCond { target, .. } | MInst::Cbz { target, .. } | MInst::Tbz { target, .. } => {
                    saw_branch = true;
                    add_edge(&mut fp, &mut invalid, bi, target as usize);
                }
                MInst::Call { lpad: Some(lp), .. } => {
                    let lpi = lp as usize;
                    if lpi < nb {
                        is_lpad[lpi] = true;
                        invalid[lpi] = true;
                    }
                    if saw_branch {
                        clean_pred[bi] = false;
                    }
                }
                _ => {
                    if saw_branch {
                        let mut defs = false;
                        for_each_phys_def(inst, |_, _| {
                            defs = true;
                        });
                        if defs
                            || matches!(
                                inst,
                                MInst::Call { .. }
                                    | MInst::TlsAddr { .. }
                                    | MInst::ParCopy(_)
                                    | MInst::StrSpill { .. }
                                    | MInst::StrSlot { .. }
                                    | MInst::StrImm { .. }
                                    | MInst::StrReg { .. }
                                    | MInst::StrPost { .. }
                                    | MInst::StpImm { .. }
                                    | MInst::StpPost { .. }
                                    | MInst::StoreStackArg { .. }
                                    | MInst::SlotCopy { .. }
                                    | MInst::MemCpy { .. }
                                    | MInst::AtomicStore { .. }
                                    | MInst::AtomicRmw { .. }
                                    | MInst::AtomicCas { .. }
                                    | MInst::Fence { .. }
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
            | MInst::BitfieldInsert { .. }
            | MInst::Extr { .. }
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
/// Maps a flag consumer condition after `cmp r, #imm12` (`imm12` in `{0, 1}`) where `r` holds `cset r, orig_cond`
/// (`0` or `1`) back onto the original NZCV flags (`orig_cond` or `orig_cond.invert()`).
#[inline]
fn map_cset_cmp_cond(orig_cond: Cond, imm12: u16, consumer: Cond) -> Option<Cond> {
    match (imm12, consumer) {
        (0, Cond::Ne | Cond::Gt | Cond::Hi) => Some(orig_cond),
        (0, Cond::Eq | Cond::Le | Cond::Ls) => Some(orig_cond.invert()),
        (1, Cond::Eq | Cond::Ge | Cond::Hs) => Some(orig_cond),
        (1, Cond::Ne | Cond::Lt | Cond::Lo) => Some(orig_cond.invert()),
        _ => None,
    }
}

/// Deletes redundant identical `CmpImm`/`CmpReg` (including cross-width 32/64-bit `CmpImm` on `<= 31`-bit
/// zero-extended regs like `TyKind::hash`'s `ldrb w9; cmp x9, #0xe; b.lo; cmp w9, #0xe; b.eq`, and `cset r, cc; ...;
/// cmp r, #0/#1` chains like `intern_ty` and `intern_predicate`!) whenever NZCV and operands are unchanged!
#[derive(Clone, Copy, PartialEq, Eq)]
enum AddrCacheKey {
    Tls(u32),
    Global(GlobalKind),
    Slot(crate::ir::SlotId, i32),
    AddImm { base_r: u8, is_sub: bool, imm12: u16, shift12: bool },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AluCseKey {
    ShiftImm { is64: bool, kind: u8, lhs: u8, amt: u8 },
    AluShift { is64: bool, op: AluOp, lhs: u8, rhs: u8, shift: ShiftKind, amt: u8 },
    Bitfield { is64: bool, signed: bool, src: u8, lsb: u8, width: u8 },
    LogicImm { is64: bool, op: AluOp, lhs: u8, enc: u32 },
    Extend { dst_64: bool, src_bits: u8, signed: bool, src: u8 },
}

/// Wave 114b + Wave 122: Cross-block forward-DAG `TlsAddr`, `GlobalAddr`, `SlotAddr`, and `AddSubImm` CSE
/// + 8-entry intra-block `[base, #off]` GPR load CSE & same-base disjoint-offset `U64` store-to-load forwarding
/// + 8-entry intra-block pure `ShiftImm`/`AluShift` CSE & `orr xD, xLo, xHi, lsl #32` pack-then-unpack forwarding!
fn eliminate_redundant_addrs_a64(
    insts: &mut Vec<MInst>,
    slot_offs: &[u32],
    init: [Option<AddrCacheKey>; 29],
) -> [Option<AddrCacheKey>; 29] {
    let mut cache = init;
    let mut add_imm_base_mask: u32 = 0;
    for slot in &cache {
        if let Some(AddrCacheKey::AddImm { base_r, .. }) = *slot
            && (base_r as usize) < 29
        {
            add_imm_base_mask |= 1u32 << base_r;
        }
    }
    let kill_cache_reg = |c: &mut [Option<AddrCacheKey>; 29], base_mask: &mut u32, r: u8| {
        if (r as usize) < 29 {
            c[r as usize] = None;
            let bit = 1u32 << r;
            if (*base_mask & bit) != 0 {
                for slot in c.iter_mut() {
                    if matches!(*slot, Some(AddrCacheKey::AddImm { base_r, .. }) if base_r == r) {
                        *slot = None;
                    }
                }
                *base_mask &= !bit;
            }
        }
    };
    // Compact 8-entry intra-block `[base, #off]` GPR load/store-forward cache: `(base, off, size, val_reg)`.
    // Preserves disjoint offsets of the exact same `base` across `StrImm`/`StpImm` and across private `StrSpill` /
    // `StoreStackArg`; clears conservatively on all other stores/calls/atomics/fences -> 100% sound!
    let mut mem_cache: [Option<(VReg, i32, MemSize, VReg)>; 8] = [None; 8];
    let mut mem_next = 0usize;
    // Compact 8-entry intra-block pure `ShiftImm`/`AluShift` CSE cache: `(key, dst_phys)`.
    let mut alu_cache: [Option<(AluCseKey, u8)>; 8] = [None; 8];
    let mut alu_used: u8 = 0;
    let mut alu_next = 0usize;
    // Intra-block `orr xD, xLo, xHi, lsl #32` pack-then-unpack forwarding:
    // - `pack_lo[d] = Some(lo)` (unconditional: `xHi << 32` is always 0 in bits `31..0`),
    // - `pack_hi[d] = Some(hi)` (only when `xLo` is known zero-extended to `<= 32` bits & `d != hi`).
    let mut pack_lo: [Option<u8>; 29] = [None; 29];
    let mut pack_hi: [Option<u8>; 29] = [None; 29];
    let mut pack_src_mask: u32 = 0;
    let mut gpr_alias: [u8; 29] = core::array::from_fn(|i| i as u8);
    let mut alias_root_mask: u32 = 0;
    let mut zext32_mask = 0u32;
    let canon_gpr = |r: u8, alias: &[u8; 29]| -> u8 {
        if (r as usize) < 29 { alias[r as usize] } else { r }
    };
    let set_gpr_alias = |alias: &mut [u8; 29], root_mask: &mut u32, d: u8, s: u8| {
        if (d as usize) >= 29 {
            return;
        }
        let target = if (s as usize) < 29 { alias[s as usize] } else { d };
        let dbit = 1u32 << d;
        if (*root_mask & dbit) != 0 {
            // Break any existing aliases pointing to `d` first.
            for (i, a) in alias.iter_mut().enumerate() {
                if *a == d {
                    *a = i as u8;
                }
            }
            *root_mask &= !dbit;
        }
        if target == d {
            alias[d as usize] = d;
        } else {
            alias[d as usize] = target;
            *root_mask |= 1u32 << target;
        }
    };
    let kill_mem_reg = |mc: &mut [Option<(VReg, i32, MemSize, VReg)>; 8], r: u8| {
        for slot in mc.iter_mut() {
            if let Some((b, _, _, v)) = *slot
                && ((b.is_phys() && b.phys_num() == r) || (v.is_phys() && v.phys_num() == r))
            {
                *slot = None;
            }
        }
    };
    let kill_alu_pack = |ac: &mut [Option<(AluCseKey, u8)>; 8],
                         au: &mut u8,
                         plo: &mut [Option<u8>; 29],
                         phi: &mut [Option<u8>; 29],
                         pmask: &mut u32,
                         alias: &mut [u8; 29],
                         rmask: &mut u32,
                         z32: &mut u32,
                         r: u8| {
        if *au != 0 {
            let mut m = *au;
            while m != 0 {
                let idx = m.trailing_zeros() as usize;
                m &= m - 1;
                if let Some((k, d)) = ac[idx] {
                    let uses_r = match k {
                        AluCseKey::ShiftImm { lhs, .. } | AluCseKey::LogicImm { lhs, .. } => lhs == r,
                        AluCseKey::AluShift { lhs, rhs, .. } => lhs == r || rhs == r,
                        AluCseKey::Bitfield { src, .. } | AluCseKey::Extend { src, .. } => src == r,
                    };
                    if d == r || uses_r {
                        ac[idx] = None;
                        *au &= !(1u8 << idx);
                    }
                }
            }
        }
        if (r as usize) < 29 {
            let rbit = 1u32 << r;
            plo[r as usize] = None;
            phi[r as usize] = None;
            if (*rmask & rbit) != 0 {
                // Re-root any remaining registers aliased to `r` onto the lowest sibling so they stay aliased!
                let mut new_root: Option<u8> = None;
                let mut has_children = false;
                for (i, a) in alias.iter_mut().enumerate() {
                    if i != r as usize && *a == r {
                        if let Some(nr) = new_root {
                            *a = nr;
                            has_children = true;
                        } else {
                            let nr = i as u8;
                            new_root = Some(nr);
                            *a = nr;
                        }
                    }
                }
                *rmask &= !rbit;
                if has_children && let Some(nr) = new_root {
                    *rmask |= 1u32 << nr;
                }
            }
            alias[r as usize] = r;
            *z32 &= !rbit;
            if (*pmask & rbit) != 0 {
                for s in plo.iter_mut() {
                    if *s == Some(r) {
                        *s = None;
                    }
                }
                for s in phi.iter_mut() {
                    if *s == Some(r) {
                        *s = None;
                    }
                }
                *pmask &= !rbit;
            }
        }
    };
    let push_alu = |ac: &mut [Option<(AluCseKey, u8)>; 8], au: &mut u8, next: &mut usize, key: AluCseKey, d: u8| {
        if *au != 0xFF {
            let idx = (!*au).trailing_zeros() as usize;
            ac[idx] = Some((key, d));
            *au |= 1u8 << idx;
            return;
        }
        let idx = *next & 7;
        ac[idx] = Some((key, d));
        *au |= 1u8 << idx;
        *next = next.wrapping_add(1);
    };
    let kill_mem_on_store = |mc: &mut [Option<(VReg, i32, MemSize, VReg)>; 8], base: VReg, off: i32, store_bytes: i32| {
        let s_lo = off as i64;
        let s_hi = s_lo + store_bytes as i64;
        for slot in mc.iter_mut() {
            if let Some((b, o, sz, _)) = *slot {
                if b != base {
                    *slot = None;
                } else {
                    let e_lo = o as i64;
                    let e_hi = e_lo + mem_size_bytes(sz) as i64;
                    if e_lo < s_hi && s_lo < e_hi {
                        *slot = None;
                    }
                }
            }
        }
    };
    let push_mem = |mc: &mut [Option<(VReg, i32, MemSize, VReg)>; 8], next: &mut usize, entry: (VReg, i32, MemSize, VReg)| {
        for slot in mc.iter_mut() {
            if let Some((b, o, s, _)) = *slot
                && b == entry.0
                && o == entry.1
                && s == entry.2
            {
                *slot = Some(entry);
                return;
            }
        }
        for slot in mc.iter_mut() {
            if slot.is_none() {
                *slot = Some(entry);
                return;
            }
        }
        mc[*next & 7] = Some(entry);
        *next = next.wrapping_add(1);
    };
    let mut any_nop = false;
    for inst in insts.iter_mut() {
        match *inst {
            MInst::Nop => continue,
            MInst::TlsAddr { dst, tlv } => {
                let key = AddrCacheKey::Tls(tlv);
                if let Some(r_hit) = (0..29usize).find(|&r| cache[r] == Some(key)) {
                    let src = VReg::phys(r_hit as u8);
                    if dst == src {
                        *inst = MInst::Nop;
                        any_nop = true;
                    } else {
                        *inst = MInst::Mov { dst, src, class: RegClass::Gpr };
                        if dst.is_phys() && (dst.phys_num() as usize) < 29 {
                            kill_cache_reg(&mut cache, &mut add_imm_base_mask, dst.phys_num());
                            cache[dst.phys_num() as usize] = Some(key);
                            kill_mem_reg(&mut mem_cache, dst.phys_num());
                            kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, dst.phys_num());
                        }
                    }
                    continue;
                }
                for r in [0u8, 1, 16, 17] {
                    kill_cache_reg(&mut cache, &mut add_imm_base_mask, r);
                    kill_mem_reg(&mut mem_cache, r);
                    kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, r);
                }
                if dst.is_phys() && (dst.phys_num() as usize) < 29 {
                    kill_cache_reg(&mut cache, &mut add_imm_base_mask, dst.phys_num());
                    cache[dst.phys_num() as usize] = Some(key);
                    kill_mem_reg(&mut mem_cache, dst.phys_num());
                    kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, dst.phys_num());
                }
            }
            MInst::GlobalAddr { dst, kind } => {
                let key = AddrCacheKey::Global(kind);
                if let Some(r_hit) = (0..29usize).find(|&r| cache[r] == Some(key)) {
                    let src = VReg::phys(r_hit as u8);
                    if dst == src {
                        *inst = MInst::Nop;
                        any_nop = true;
                    } else {
                        *inst = MInst::Mov { dst, src, class: RegClass::Gpr };
                        if dst.is_phys() && (dst.phys_num() as usize) < 29 {
                            kill_cache_reg(&mut cache, &mut add_imm_base_mask, dst.phys_num());
                            cache[dst.phys_num() as usize] = Some(key);
                            kill_mem_reg(&mut mem_cache, dst.phys_num());
                            kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, dst.phys_num());
                        }
                    }
                    continue;
                }
                if dst.is_phys() && (dst.phys_num() as usize) < 29 {
                    kill_cache_reg(&mut cache, &mut add_imm_base_mask, dst.phys_num());
                    cache[dst.phys_num() as usize] = Some(key);
                    kill_mem_reg(&mut mem_cache, dst.phys_num());
                    kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, dst.phys_num());
                }
            }
            MInst::SlotAddr { dst, slot, off } if dst.is_phys() && (dst.phys_num() as usize) < 29 => {
                let key = AddrCacheKey::Slot(slot, off);
                if let Some(r_hit) = (0..29usize).find(|&r| cache[r] == Some(key)) {
                    let src = VReg::phys(r_hit as u8);
                    if dst == src {
                        *inst = MInst::Nop;
                        any_nop = true;
                        continue;
                    }
                    *inst = MInst::Mov { dst, src, class: RegClass::Gpr };
                    kill_cache_reg(&mut cache, &mut add_imm_base_mask, dst.phys_num());
                    cache[dst.phys_num() as usize] = Some(key);
                    kill_mem_reg(&mut mem_cache, dst.phys_num());
                    kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, dst.phys_num());
                    continue;
                }
                kill_cache_reg(&mut cache, &mut add_imm_base_mask, dst.phys_num());
                cache[dst.phys_num() as usize] = Some(key);
                kill_mem_reg(&mut mem_cache, dst.phys_num());
                kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, dst.phys_num());
            }
            MInst::AddSubImm { dst, is64: true, is_sub, lhs, imm12, shift12 }
                if dst.is_phys() && (dst.phys_num() as usize) < 29 && lhs.is_phys() && lhs.phys_num() < 29 =>
            {
                let key = AddrCacheKey::AddImm { base_r: lhs.phys_num(), is_sub, imm12, shift12 };
                if let Some(r_hit) = (0..29usize).find(|&r| cache[r] == Some(key)) {
                    let src = VReg::phys(r_hit as u8);
                    if dst == src {
                        *inst = MInst::Nop;
                        any_nop = true;
                        continue;
                    }
                    *inst = MInst::Mov { dst, src, class: RegClass::Gpr };
                    kill_cache_reg(&mut cache, &mut add_imm_base_mask, dst.phys_num());
                    if dst != lhs {
                        cache[dst.phys_num() as usize] = Some(key);
                        add_imm_base_mask |= 1u32 << lhs.phys_num();
                    }
                    kill_mem_reg(&mut mem_cache, dst.phys_num());
                    kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, dst.phys_num());
                    continue;
                }
                kill_cache_reg(&mut cache, &mut add_imm_base_mask, dst.phys_num());
                if dst != lhs {
                    cache[dst.phys_num() as usize] = Some(key);
                    add_imm_base_mask |= 1u32 << lhs.phys_num();
                }
                kill_mem_reg(&mut mem_cache, dst.phys_num());
                kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, dst.phys_num());
            }
            MInst::ShiftImm { dst, is64, kind, lhs, amt }
                if dst.is_phys() && (dst.phys_num() as usize) < 29 && lhs.is_phys() && (lhs.phys_num() < 29 || lhs == PHYS_XZR) =>
            {
                let d_r = dst.phys_num();
                let l_r = lhs.phys_num();
                // Pack-then-unpack: `orr xD, xLo, xHi, lsl #32` (with `xLo` zero-extended to `<= 32` bits)
                // followed by `lsr xT, xD, #32` -> direct `mov wT, wHi` (`AluShift(Orr, !is64, xzr, hi)`)!
                if is64 && kind == 1 && amt == 32 && (l_r as usize) < 29 && let Some(hi_r) = pack_hi[l_r as usize] {
                    *inst = MInst::AluShift {
                        dst,
                        is64: false,
                        op: AluOp::Orr,
                        lhs: PHYS_XZR,
                        rhs: VReg::phys(hi_r),
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    };
                    kill_cache_reg(&mut cache, &mut add_imm_base_mask, d_r);
                    kill_mem_reg(&mut mem_cache, d_r);
                    kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, d_r);
                    zext32_mask |= 1u32 << d_r;
                    continue;
                }
                let key = AluCseKey::ShiftImm { is64, kind, lhs: l_r, amt };
                let out_zext32 = !is64 || (kind == 1 && amt >= 32);
                if alu_used != 0 && let Some(prev_r) = alu_cache.iter().flatten().find_map(|&(k, r)| (k == key).then_some(r)) {
                    if d_r == prev_r {
                        *inst = MInst::Nop;
                        any_nop = true;
                        continue;
                    }
                    *inst = MInst::Mov { dst, src: VReg::phys(prev_r), class: RegClass::Gpr };
                    kill_cache_reg(&mut cache, &mut add_imm_base_mask, d_r);
                    kill_mem_reg(&mut mem_cache, d_r);
                    kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, d_r);
                    if out_zext32 {
                        zext32_mask |= 1u32 << d_r;
                    }
                    continue;
                }
                kill_cache_reg(&mut cache, &mut add_imm_base_mask, d_r);
                kill_mem_reg(&mut mem_cache, d_r);
                kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, d_r);
                if out_zext32 {
                    zext32_mask |= 1u32 << d_r;
                }
                if d_r != l_r {
                    push_alu(&mut alu_cache, &mut alu_used, &mut alu_next, key, d_r);
                }
            }
            MInst::AluShift { dst, is64, op, lhs, mut rhs, shift, amt }
                if dst.is_phys()
                    && (dst.phys_num() as usize) < 29
                    && lhs.is_phys()
                    && (lhs.phys_num() < 29 || lhs == PHYS_XZR)
                    && rhs.is_phys()
                    && (rhs.phys_num() < 29 || rhs == PHYS_XZR) =>
            {
                let d_r = dst.phys_num();
                // Pack-then-unpack low 32 bits: `orr xD, xLo, xHi, lsl #32; mov wT, wD` -> `mov wT, wLo`!
                if !is64
                    && op == AluOp::Orr
                    && lhs == PHYS_XZR
                    && amt == 0
                    && (rhs.phys_num() as usize) < 29
                    && let Some(lo_r) = pack_lo[rhs.phys_num() as usize]
                {
                    rhs = VReg::phys(lo_r);
                    *inst = MInst::AluShift { dst, is64: false, op: AluOp::Orr, lhs: PHYS_XZR, rhs, shift, amt: 0 };
                }
                let raw_l = lhs.phys_num();
                let raw_r = rhs.phys_num();
                let l_r = canon_gpr(raw_l, &gpr_alias);
                let r_r = canon_gpr(raw_r, &gpr_alias);
                let norm_shift = if amt == 0 { ShiftKind::Lsl } else { shift };
                let is_comm = amt == 0 && matches!(op, AluOp::Add | AluOp::And | AluOp::Orr | AluOp::Eor);
                let (kl, kr) = if is_comm { (l_r.min(r_r), l_r.max(r_r)) } else { (l_r, r_r) };
                let key = AluCseKey::AluShift { is64, op, lhs: kl, rhs: kr, shift: norm_shift, amt };
                if alu_used != 0 && let Some(prev_r) = alu_cache.iter().flatten().find_map(|&(k, r)| (k == key).then_some(r)) {
                    if d_r == prev_r {
                        *inst = MInst::Nop;
                        any_nop = true;
                        continue;
                    }
                    *inst = MInst::Mov { dst, src: VReg::phys(prev_r), class: RegClass::Gpr };
                    kill_cache_reg(&mut cache, &mut add_imm_base_mask, d_r);
                    kill_mem_reg(&mut mem_cache, d_r);
                    kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, d_r);
                    set_gpr_alias(&mut gpr_alias, &mut alias_root_mask, d_r, prev_r);
                    if !is64 {
                        zext32_mask |= 1u32 << d_r;
                    }
                    continue;
                }
                let lo_is_zext32 = lhs == PHYS_XZR || ((raw_l as usize) < 29 && (zext32_mask & (1u32 << raw_l)) != 0);
                // If `d_r` is about to clobber itself as an input, check whether a sibling reg holds its old value
                // (so `kill_alu_pack` will re-root `d_r`'s alias class to `alt_d`, preserving the CSE key!).
                let alt_d = if (alias_root_mask & (1u32 << d_r)) != 0 {
                    (0..29u8).find(|&i| i != d_r && gpr_alias[i as usize] == d_r)
                } else {
                    None
                };
                kill_cache_reg(&mut cache, &mut add_imm_base_mask, d_r);
                kill_mem_reg(&mut mem_cache, d_r);
                kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, d_r);
                if !is64 {
                    zext32_mask |= 1u32 << d_r;
                }
                if is64 && op == AluOp::Orr && shift == ShiftKind::Lsl && amt == 32 {
                    if (raw_l as usize) < 29 && d_r != raw_l {
                        pack_lo[d_r as usize] = Some(raw_l);
                        pack_src_mask |= 1u32 << raw_l;
                    }
                    if lo_is_zext32 && (raw_r as usize) < 29 && d_r != raw_r {
                        pack_hi[d_r as usize] = Some(raw_r);
                        pack_src_mask |= 1u32 << raw_r;
                    }
                }
                let cache_l = if l_r == d_r { alt_d.unwrap_or(l_r) } else { l_r };
                let cache_r = if r_r == d_r { alt_d.unwrap_or(r_r) } else { r_r };
                if d_r != cache_l && d_r != cache_r {
                    let (ckl, ckr) = if is_comm { (cache_l.min(cache_r), cache_l.max(cache_r)) } else { (cache_l, cache_r) };
                    let cache_key = AluCseKey::AluShift { is64, op, lhs: ckl, rhs: ckr, shift: norm_shift, amt };
                    push_alu(&mut alu_cache, &mut alu_used, &mut alu_next, cache_key, d_r);
                }
            }
            MInst::Bitfield { dst, is64, signed, src, lsb, width }
                if dst.is_phys()
                    && (dst.phys_num() as usize) < 29
                    && src.is_phys()
                    && (src.phys_num() < 29 || src == PHYS_XZR) =>
            {
                let d_r = dst.phys_num();
                let s_r = src.phys_num();
                let key = AluCseKey::Bitfield { is64, signed, src: s_r, lsb, width };
                let out_zext32 = !is64 || (!signed && width <= 32);
                if alu_used != 0 && let Some(prev_r) = alu_cache.iter().flatten().find_map(|&(k, r)| (k == key).then_some(r)) {
                    if d_r == prev_r {
                        *inst = MInst::Nop;
                        any_nop = true;
                        continue;
                    }
                    *inst = MInst::Mov { dst, src: VReg::phys(prev_r), class: RegClass::Gpr };
                    kill_cache_reg(&mut cache, &mut add_imm_base_mask, d_r);
                    kill_mem_reg(&mut mem_cache, d_r);
                    kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, d_r);
                    if out_zext32 {
                        zext32_mask |= 1u32 << d_r;
                    }
                    continue;
                }
                kill_cache_reg(&mut cache, &mut add_imm_base_mask, d_r);
                kill_mem_reg(&mut mem_cache, d_r);
                kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, d_r);
                if out_zext32 {
                    zext32_mask |= 1u32 << d_r;
                }
                if d_r != s_r {
                    push_alu(&mut alu_cache, &mut alu_used, &mut alu_next, key, d_r);
                }
            }
            MInst::LogicImm { dst, is64, op, lhs, enc }
                if dst.is_phys()
                    && (dst.phys_num() as usize) < 29
                    && lhs.is_phys()
                    && (lhs.phys_num() < 29 || lhs == PHYS_XZR) =>
            {
                let d_r = dst.phys_num();
                let l_r = lhs.phys_num();
                let key = AluCseKey::LogicImm { is64, op, lhs: l_r, enc };
                let out_zext32 = !is64 || (op == AluOp::And && logic_and_low_mask_bits(true, enc).is_some_and(|b| b <= 32));
                if alu_used != 0 && let Some(prev_r) = alu_cache.iter().flatten().find_map(|&(k, r)| (k == key).then_some(r)) {
                    if d_r == prev_r {
                        *inst = MInst::Nop;
                        any_nop = true;
                        continue;
                    }
                    *inst = MInst::Mov { dst, src: VReg::phys(prev_r), class: RegClass::Gpr };
                    kill_cache_reg(&mut cache, &mut add_imm_base_mask, d_r);
                    kill_mem_reg(&mut mem_cache, d_r);
                    kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, d_r);
                    if out_zext32 {
                        zext32_mask |= 1u32 << d_r;
                    }
                    continue;
                }
                kill_cache_reg(&mut cache, &mut add_imm_base_mask, d_r);
                kill_mem_reg(&mut mem_cache, d_r);
                kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, d_r);
                if out_zext32 {
                    zext32_mask |= 1u32 << d_r;
                }
                if d_r != l_r {
                    push_alu(&mut alu_cache, &mut alu_used, &mut alu_next, key, d_r);
                }
            }
            MInst::Extend { dst, dst_64, src_bits, signed, src }
                if dst.is_phys()
                    && (dst.phys_num() as usize) < 29
                    && src.is_phys()
                    && (src.phys_num() < 29 || src == PHYS_XZR) =>
            {
                let d_r = dst.phys_num();
                let s_r = src.phys_num();
                let key = AluCseKey::Extend { dst_64, src_bits, signed, src: s_r };
                let out_zext32 = !dst_64 || (!signed && src_bits <= 32);
                if alu_used != 0 && let Some(prev_r) = alu_cache.iter().flatten().find_map(|&(k, r)| (k == key).then_some(r)) {
                    if d_r == prev_r {
                        *inst = MInst::Nop;
                        any_nop = true;
                        continue;
                    }
                    *inst = MInst::Mov { dst, src: VReg::phys(prev_r), class: RegClass::Gpr };
                    kill_cache_reg(&mut cache, &mut add_imm_base_mask, d_r);
                    kill_mem_reg(&mut mem_cache, d_r);
                    kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, d_r);
                    if out_zext32 {
                        zext32_mask |= 1u32 << d_r;
                    }
                    continue;
                }
                kill_cache_reg(&mut cache, &mut add_imm_base_mask, d_r);
                kill_mem_reg(&mut mem_cache, d_r);
                kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, d_r);
                if out_zext32 {
                    zext32_mask |= 1u32 << d_r;
                }
                if d_r != s_r {
                    push_alu(&mut alu_cache, &mut alu_used, &mut alu_next, key, d_r);
                }
            }
            MInst::LdrImm { dst, size, mut base, mut off } => {
                // Wave 123: Fold derived `AddSubImm(base_r, ±imm12)` / `SlotAddr(slot, soff)` directly into
                // `[base_r, #(off ± imm12)]` / `LdrSlot(slot, soff + off)` across ALL register classes (GPR/FPR/V128),
                // breaking RAW address latency, turning `AddSubImm` dead, and unlocking `ldp` pairing!
                if base.is_phys() && (base.phys_num() as usize) < 29 {
                    match cache[base.phys_num() as usize] {
                        Some(AddrCacheKey::AddImm { base_r, is_sub, imm12, shift12: false }) => {
                            let delta = if is_sub { -(imm12 as i32) } else { imm12 as i32 };
                            let elem = mem_size_bytes(size);
                            if let Some(new_off) = off.checked_add(delta)
                                && new_off >= 0
                                && (new_off % elem) == 0
                                && !mem_imm_needs_scratch(size, new_off)
                            {
                                base = VReg::phys(base_r);
                                off = new_off;
                                *inst = MInst::LdrImm { dst, size, base, off };
                            }
                        }
                        Some(AddrCacheKey::Slot(slot, soff)) => {
                            if let Some(new_off) = soff.checked_add(off)
                                && let Some(&sb) = slot_offs.get(slot.index())
                                && !mem_imm_needs_scratch(size, sb as i32 + new_off)
                            {
                                *inst = MInst::LdrSlot { dst, size, slot, off: new_off };
                                if size.class() == RegClass::Gpr && dst.is_phys() && dst.phys_num() < 29 {
                                    kill_cache_reg(&mut cache, &mut add_imm_base_mask, dst.phys_num());
                                    kill_mem_reg(&mut mem_cache, dst.phys_num());
                                    kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, dst.phys_num());
                                    if matches!(size, MemSize::U8 | MemSize::U16 | MemSize::U32) {
                                        zext32_mask |= 1u32 << dst.phys_num();
                                    }
                                }
                                continue;
                            }
                        }
                        _ => {}
                    }
                }
                if size.class() == RegClass::Gpr
                    && base.is_phys()
                    && base.phys_num() < 31
                    && dst.is_phys()
                    && dst.phys_num() < 29
                {
                    let mut hit: Option<VReg> = None;
                    for slot in &mem_cache {
                        if let Some((b, o, s, v)) = *slot
                            && b == base
                            && o == off
                            && s == size
                        {
                            hit = Some(v);
                            break;
                        }
                    }
                    if let Some(prev) = hit {
                        if prev == PHYS_XZR {
                            *inst = MInst::MovImm { dst, is64: size == MemSize::U64, val: 0 };
                        } else if dst == prev {
                            *inst = MInst::Nop;
                            any_nop = true;
                            continue;
                        } else {
                            *inst = MInst::Mov { dst, src: prev, class: RegClass::Gpr };
                        }
                        kill_cache_reg(&mut cache, &mut add_imm_base_mask, dst.phys_num());
                        kill_mem_reg(&mut mem_cache, dst.phys_num());
                        kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, dst.phys_num());
                        if matches!(size, MemSize::U8 | MemSize::U16 | MemSize::U32) {
                            zext32_mask |= 1u32 << dst.phys_num();
                        }
                        continue;
                    }
                    kill_cache_reg(&mut cache, &mut add_imm_base_mask, dst.phys_num());
                    kill_mem_reg(&mut mem_cache, dst.phys_num());
                    kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, dst.phys_num());
                    if matches!(size, MemSize::U8 | MemSize::U16 | MemSize::U32) {
                        zext32_mask |= 1u32 << dst.phys_num();
                    }
                    if inst_clobbers_scratch_gpr(inst, slot_offs) {
                        for r in 15..=17u8 {
                            kill_cache_reg(&mut cache, &mut add_imm_base_mask, r);
                            kill_mem_reg(&mut mem_cache, r);
                            kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, r);
                        }
                    }
                    if dst != base && !(inst_clobbers_scratch_gpr(inst, slot_offs) && (15..=17).contains(&base.phys_num())) {
                        push_mem(&mut mem_cache, &mut mem_next, (base, off, size, dst));
                    }
                } else {
                    if size.class() == RegClass::Gpr && dst.is_phys() && dst.phys_num() < 29 {
                        kill_cache_reg(&mut cache, &mut add_imm_base_mask, dst.phys_num());
                        kill_mem_reg(&mut mem_cache, dst.phys_num());
                        kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, dst.phys_num());
                        if matches!(size, MemSize::U8 | MemSize::U16 | MemSize::U32) {
                            zext32_mask |= 1u32 << dst.phys_num();
                        }
                    }
                    if inst_clobbers_scratch_gpr(inst, slot_offs) {
                        for r in 15..=17u8 {
                            kill_cache_reg(&mut cache, &mut add_imm_base_mask, r);
                            kill_mem_reg(&mut mem_cache, r);
                            kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, r);
                        }
                    }
                }
            }
            MInst::LdpImm { dst1, dst2, size, base, off }
                if size.class() == RegClass::Gpr && base.is_phys() && base.phys_num() < 31 =>
            {
                for d in [dst1, dst2] {
                    if d.is_phys() && (d.phys_num() as usize) < 29 {
                        kill_cache_reg(&mut cache, &mut add_imm_base_mask, d.phys_num());
                        kill_mem_reg(&mut mem_cache, d.phys_num());
                        kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, d.phys_num());
                        if matches!(size, MemSize::U8 | MemSize::U16 | MemSize::U32) {
                            zext32_mask |= 1u32 << d.phys_num();
                        }
                    }
                }
                if dst1 != base && dst2 != base && dst1 != dst2 {
                    if dst1.is_phys() && dst1.phys_num() < 29 {
                        push_mem(&mut mem_cache, &mut mem_next, (base, off, size, dst1));
                    }
                    if dst2.is_phys() && dst2.phys_num() < 29 {
                        push_mem(&mut mem_cache, &mut mem_next, (base, off + mem_size_bytes(size), size, dst2));
                    }
                }
            }
            MInst::StrImm { src, size, mut base, mut off } => {
                // Wave 123: Fold derived `AddSubImm(base_r, ±imm12)` / `SlotAddr(slot, soff)` directly into
                // `[base_r, #(off ± imm12)]` / `StrSlot(slot, soff + off)` across ALL register classes (GPR/FPR/V128)!
                if base.is_phys() && (base.phys_num() as usize) < 29 {
                    match cache[base.phys_num() as usize] {
                        Some(AddrCacheKey::AddImm { base_r, is_sub, imm12, shift12: false }) => {
                            let delta = if is_sub { -(imm12 as i32) } else { imm12 as i32 };
                            let elem = mem_size_bytes(size);
                            if let Some(new_off) = off.checked_add(delta)
                                && new_off >= 0
                                && (new_off % elem) == 0
                                && !mem_imm_needs_scratch(size, new_off)
                            {
                                base = VReg::phys(base_r);
                                off = new_off;
                                *inst = MInst::StrImm { src, size, base, off };
                            }
                        }
                        Some(AddrCacheKey::Slot(slot, soff)) => {
                            if let Some(new_off) = soff.checked_add(off)
                                && let Some(&sb) = slot_offs.get(slot.index())
                                && !mem_imm_needs_scratch(size, sb as i32 + new_off)
                            {
                                *inst = MInst::StrSlot { src, size, slot, off: new_off };
                                mem_cache.fill(None);
                                continue;
                            }
                        }
                        _ => {}
                    }
                }
                if base.is_phys() && base.phys_num() < 31 {
                    kill_mem_on_store(&mut mem_cache, base, off, mem_size_bytes(size));
                } else {
                    mem_cache.fill(None);
                }
                if inst_clobbers_scratch_gpr(inst, slot_offs) {
                    for r in 15..=17u8 {
                        kill_cache_reg(&mut cache, &mut add_imm_base_mask, r);
                        kill_mem_reg(&mut mem_cache, r);
                        kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, r);
                    }
                }
                // Exact `U64` store-to-load forwarding (and `PHYS_XZR` for unsigned widths!) with zero alias assumptions!
                if base.is_phys()
                    && base.phys_num() < 31
                    && src.is_phys()
                    && ((size == MemSize::U64 && (src.phys_num() < 29 || src == PHYS_XZR))
                        || (src == PHYS_XZR && matches!(size, MemSize::U8 | MemSize::U16 | MemSize::U32)))
                    && !(inst_clobbers_scratch_gpr(inst, slot_offs)
                        && ((15..=17).contains(&base.phys_num()) || (15..=17).contains(&src.phys_num())))
                {
                    push_mem(&mut mem_cache, &mut mem_next, (base, off, size, src));
                }
            }
            MInst::StpImm { src1, src2, size, base, off } => {
                if base.is_phys() && base.phys_num() < 31 {
                    kill_mem_on_store(&mut mem_cache, base, off, mem_size_bytes(size) * 2);
                } else {
                    mem_cache.fill(None);
                }
                if size == MemSize::U64 && base.is_phys() && base.phys_num() < 31 {
                    if src1.is_phys() && (src1.phys_num() < 29 || src1 == PHYS_XZR) {
                        push_mem(&mut mem_cache, &mut mem_next, (base, off, size, src1));
                    }
                    if src2.is_phys() && (src2.phys_num() < 29 || src2 == PHYS_XZR) {
                        push_mem(&mut mem_cache, &mut mem_next, (base, off + 8, size, src2));
                    }
                }
            }
            MInst::Mov { dst, src, class: RegClass::Gpr } => {
                let val = if src.is_phys() && (src.phys_num() as usize) < 29 {
                    cache[src.phys_num() as usize]
                } else {
                    None
                };
                let src_zext32 = src == PHYS_XZR
                    || (src.is_phys() && (src.phys_num() as usize) < 29 && (zext32_mask & (1u32 << src.phys_num())) != 0);
                if dst.is_phys() && (dst.phys_num() as usize) < 29 {
                    let d_r = dst.phys_num();
                    kill_cache_reg(&mut cache, &mut add_imm_base_mask, d_r);
                    // Don't copy a key that depended on `dst` itself (since `dst` was just overwritten!).
                    cache[d_r as usize] = val.filter(|k| {
                        !matches!(*k, AddrCacheKey::AddImm { base_r, .. } if base_r == d_r)
                    });
                    if let Some(AddrCacheKey::AddImm { base_r, .. }) = cache[d_r as usize]
                        && (base_r as usize) < 29
                    {
                        add_imm_base_mask |= 1u32 << base_r;
                    }
                    kill_mem_reg(&mut mem_cache, d_r);
                    kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, d_r);
                    if src.is_phys() && (src.phys_num() as usize) < 29 {
                        set_gpr_alias(&mut gpr_alias, &mut alias_root_mask, d_r, src.phys_num());
                    }
                    if src_zext32 {
                        zext32_mask |= 1u32 << d_r;
                    }
                }
            }
            MInst::Call { clobber_gpr, ret_gpr_mask, .. } => {
                mem_cache.fill(None);
                let clob = (clobber_gpr | (ret_gpr_mask as u32)) & 0x1FFF_FFFF;
                if clob != 0 {
                    let mut m = clob;
                    while m != 0 {
                        let r = m.trailing_zeros() as usize;
                        m &= m - 1;
                        cache[r] = None;
                        pack_lo[r] = None;
                        pack_hi[r] = None;
                    }
                    if (add_imm_base_mask & clob) != 0 {
                        for slot in cache.iter_mut() {
                            if let Some(AddrCacheKey::AddImm { base_r, .. }) = *slot
                                && (base_r as usize) < 29
                                && (clob & (1u32 << base_r)) != 0
                            {
                                *slot = None;
                            }
                        }
                        add_imm_base_mask &= !clob;
                    }
                    if alu_used != 0 {
                        let mut am = alu_used;
                        while am != 0 {
                            let idx = am.trailing_zeros() as usize;
                            am &= am - 1;
                            if let Some((k, d)) = alu_cache[idx] {
                                let bit_in = |r: u8| (r as usize) < 29 && (clob & (1u32 << r)) != 0;
                                let uses_clob = match k {
                                    AluCseKey::ShiftImm { lhs, .. } | AluCseKey::LogicImm { lhs, .. } => bit_in(lhs),
                                    AluCseKey::AluShift { lhs, rhs, .. } => bit_in(lhs) || bit_in(rhs),
                                    AluCseKey::Bitfield { src, .. } | AluCseKey::Extend { src, .. } => bit_in(src),
                                };
                                if bit_in(d) || uses_clob {
                                    alu_cache[idx] = None;
                                    alu_used &= !(1u8 << idx);
                                }
                            }
                        }
                    }
                    if (pack_src_mask & clob) != 0 {
                        for s in pack_lo.iter_mut() {
                            if let Some(r) = *s && (r as usize) < 29 && (clob & (1u32 << r)) != 0 {
                                *s = None;
                            }
                        }
                        for s in pack_hi.iter_mut() {
                            if let Some(r) = *s && (r as usize) < 29 && (clob & (1u32 << r)) != 0 {
                                *s = None;
                            }
                        }
                        pack_src_mask &= !clob;
                    }
                    let mut dead_roots = alias_root_mask & clob;
                    while dead_roots != 0 {
                        let r = dead_roots.trailing_zeros() as u8;
                        dead_roots &= dead_roots - 1;
                        let mut new_root: Option<u8> = None;
                        let mut has_children = false;
                        for (i, a) in gpr_alias.iter_mut().enumerate() {
                            if i != r as usize && (clob & (1u32 << i)) == 0 && *a == r {
                                if let Some(nr) = new_root {
                                    *a = nr;
                                    has_children = true;
                                } else {
                                    let nr = i as u8;
                                    new_root = Some(nr);
                                    *a = nr;
                                }
                            }
                        }
                        alias_root_mask &= !(1u32 << r);
                        if has_children && let Some(nr) = new_root {
                            alias_root_mask |= 1u32 << nr;
                        }
                    }
                    let mut cm = clob;
                    while cm != 0 {
                        let r = cm.trailing_zeros() as usize;
                        cm &= cm - 1;
                        gpr_alias[r] = r as u8;
                    }
                    zext32_mask &= !clob;
                }
            }
            MInst::ParCopy(_) => {
                cache.fill(None);
                add_imm_base_mask = 0;
                mem_cache.fill(None);
                alu_cache.fill(None);
                alu_used = 0;
                pack_lo.fill(None);
                pack_hi.fill(None);
                pack_src_mask = 0;
                gpr_alias = core::array::from_fn(|i| i as u8);
                alias_root_mask = 0;
                zext32_mask = 0;
            }
            ref other => {
                // Private spill slots (`StrSpill`) and outgoing stack args (`StoreStackArg`) are never address-taken,
                // so they cannot alias any non-SP `[base, #off]` entry in `mem_cache`!
                if matches!(
                    other,
                    MInst::StrSlot { .. }
                        | MInst::StrReg { .. }
                        | MInst::StrPost { .. }
                        | MInst::StpPost { .. }
                        | MInst::SlotCopy { .. }
                        | MInst::MemCpy { .. }
                        | MInst::AtomicLoad { .. }
                        | MInst::AtomicStore { .. }
                        | MInst::AtomicRmw { .. }
                        | MInst::AtomicCas { .. }
                        | MInst::Fence { .. }
                        | MInst::TailCall { .. }
                ) {
                    mem_cache.fill(None);
                }
                for_each_phys_def(other, |r, is_gpr| {
                    if is_gpr && (r as usize) < 29 {
                        kill_cache_reg(&mut cache, &mut add_imm_base_mask, r);
                        kill_mem_reg(&mut mem_cache, r);
                        kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, r);
                        if defines_zext_bits(other, VReg::phys(r), 32) {
                            zext32_mask |= 1u32 << r;
                        }
                    }
                });
                if inst_clobbers_scratch_gpr(other, slot_offs) {
                    for r in 15..=17u8 {
                        kill_cache_reg(&mut cache, &mut add_imm_base_mask, r);
                        kill_mem_reg(&mut mem_cache, r);
                        kill_alu_pack(&mut alu_cache, &mut alu_used, &mut pack_lo, &mut pack_hi, &mut pack_src_mask, &mut gpr_alias, &mut alias_root_mask, &mut zext32_mask, r);
                    }
                }
            }
        }
    }
    if any_nop {
        insts.retain(|i| !matches!(i, MInst::Nop));
    }
    // Wave 127 (`#3667` `-Oz` `build_clone_shim` SIGSEGV): dedicated scratch GPRs `x15..=x17` are clobbered across
    // block boundaries by `emit_a64.rs` (`detect_jump_table` `adr x16; ldrsw x17; add x16, x16, x17; br x16`,
    // large-offset veneers, etc.) — never leak `cache[15..=17]` or `AddImm { base_r: 15..=17 }` into `exit_addr_cache`!
    for r in 15..=17u8 {
        kill_cache_reg(&mut cache, &mut add_imm_base_mask, r);
    }
    cache
}

fn eliminate_redundant_cmp_a64(insts: &mut Vec<MInst>, slot_offs: &[u32]) {
    if insts.len() < 2
        || !insts.iter().any(|i| {
            matches!(i, MInst::CmpImm { .. } | MInst::CmpReg { .. } | MInst::TstImm { .. } | MInst::TstReg { .. })
        })
    {
        return;
    }
    let mut last: Option<LastCmpA64> = None;
    let mut const_gprs: [Option<u64>; 31] = [None; 31];
    let mut zext_bits: [u8; 31] = [64; 31];
    let mut cset_regs: [Option<Cond>; 31] = [None; 31];
    let mut any_del = false;
    let len = insts.len();
    for idx in 0..len {
        let inst_copy = insts[idx].clone();
        // 0. Fold `cset r, orig_cond; ... [NZCV preserved, r unmodified]; cmp r, #0/#1` directly onto original NZCV!
        if let MInst::CmpImm { is64: _, is_cmn: false, lhs, imm12 } = inst_copy
            && matches!(imm12, 0 | 1)
            && lhs.is_phys()
            && (lhs.phys_num() as usize) < 31
            && let Some(orig_cond) = cset_regs[lhs.phys_num() as usize]
        {
            let mut ok = true;
            let mut end_j = len;
            for j in (idx + 1)..len {
                let nx = &insts[j];
                if matches!(nx, MInst::Nop) {
                    continue;
                }
                match *nx {
                    MInst::CSel { cond: c2, .. }
                    | MInst::FCSel { cond: c2, .. }
                    | MInst::Cset { cond: c2, .. }
                    | MInst::BCond { cond: c2, .. } => {
                        if map_cset_cmp_cond(orig_cond, imm12, c2).is_none() {
                            ok = false;
                            break;
                        }
                    }
                    MInst::AdcSbc { .. } | MInst::CCmpImm { .. } | MInst::CCmpReg { .. } => {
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
                for nx in &mut insts[(idx + 1)..end_j] {
                    match nx {
                        MInst::CSel { cond: c2, .. }
                        | MInst::FCSel { cond: c2, .. }
                        | MInst::Cset { cond: c2, .. }
                        | MInst::BCond { cond: c2, .. } => {
                            if let Some(nc) = map_cset_cmp_cond(orig_cond, imm12, *c2) {
                                *c2 = nc;
                            }
                        }
                        _ => {}
                    }
                }
                insts[idx] = MInst::Nop;
                any_del = true;
                continue;
            }
        }

        // Normalize `CmpReg(lhs, rhs, Lsl, 0)` when `rhs` holds a known `0..=4095` constant so `subs x11, x10, #40;
        // csel ...; cmp x10, x16` (where `x16 == #40`) matches `LastCmpA64::Imm { lhs: x10, imm12: 40 }`!
        let cur = match inst_copy {
            MInst::CmpImm { is64, is_cmn, lhs, imm12 } if lhs.is_phys() && lhs.phys_num() < 31 => {
                Some(LastCmpA64::Imm { is64, is_cmn, lhs: lhs.phys_num(), imm12 })
            }
            MInst::CmpReg { is64, lhs, rhs, shift, amt }
                if lhs.is_phys() && rhs.is_phys() && lhs.phys_num() < 31 =>
            {
                if shift == ShiftKind::Lsl
                    && amt == 0
                    && let Some(cv) = const_gpr_val(rhs, &const_gprs)
                    && cv <= 4095
                {
                    Some(LastCmpA64::Imm { is64, is_cmn: false, lhs: lhs.phys_num(), imm12: cv as u16 })
                } else {
                    Some(LastCmpA64::Reg { is64, lhs: lhs.phys_num(), rhs: rhs.phys_num(), shift, amt })
                }
            }
            _ => None,
        };
        if let Some(c) = cur {
            let same_cross_width = match (last, c) {
                (
                    Some(LastCmpA64::Imm { is_cmn: false, lhs: l1, imm12: i1, .. }),
                    LastCmpA64::Imm { is_cmn: false, lhs: l2, imm12: i2, .. },
                ) => l1 == l2 && i1 == i2 && zext_bits[l1 as usize] <= 31,
                _ => false,
            };
            if last == Some(c) || same_cross_width {
                insts[idx] = MInst::Nop;
                any_del = true;
                continue;
            }
            // Wave 124: Swapped-operand `cmp b, a` immediately after `cmp a, b` (`Ord::cmp` / `sort` / `BTreeMap`!):
            // delete the redundant second `cmp` and flip all NZCV consumers (`lo<->hi`, `lt<->gt`, `ls<->hs`, `le<->ge`)!
            let is_swapped = matches!(
                (last, c),
                (
                    Some(LastCmpA64::Reg { is64: w1, lhs: l1, rhs: r1, shift: ShiftKind::Lsl, amt: 0 }),
                    LastCmpA64::Reg { is64: w2, lhs: l2, rhs: r2, shift: ShiftKind::Lsl, amt: 0 },
                ) if w1 == w2 && l1 == r2 && r1 == l2 && l1 != r1
            );
            if is_swapped {
                let swap_cond = |cond: Cond| -> Option<Cond> {
                    match cond {
                        Cond::Eq => Some(Cond::Eq),
                        Cond::Ne => Some(Cond::Ne),
                        Cond::Lo => Some(Cond::Hi),
                        Cond::Hi => Some(Cond::Lo),
                        Cond::Ls => Some(Cond::Hs),
                        Cond::Hs => Some(Cond::Ls),
                        Cond::Lt => Some(Cond::Gt),
                        Cond::Gt => Some(Cond::Lt),
                        Cond::Le => Some(Cond::Ge),
                        Cond::Ge => Some(Cond::Le),
                        _ => None,
                    }
                };
                let mut ok = true;
                let mut end_j = len;
                for j in (idx + 1)..len {
                    let nx = &insts[j];
                    if matches!(nx, MInst::Nop) {
                        continue;
                    }
                    match *nx {
                        MInst::CSel { cond: c2, .. }
                        | MInst::FCSel { cond: c2, .. }
                        | MInst::Cset { cond: c2, .. }
                        | MInst::BCond { cond: c2, .. } => {
                            if swap_cond(c2).is_none() {
                                ok = false;
                                break;
                            }
                        }
                        MInst::AdcSbc { .. } | MInst::CCmpImm { .. } | MInst::CCmpReg { .. } => {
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
                    for nx in &mut insts[(idx + 1)..end_j] {
                        match nx {
                            MInst::CSel { cond: c2, .. }
                            | MInst::FCSel { cond: c2, .. }
                            | MInst::Cset { cond: c2, .. }
                            | MInst::BCond { cond: c2, .. } => {
                                if let Some(nc) = swap_cond(*c2) {
                                    *c2 = nc;
                                }
                            }
                            _ => {}
                        }
                    }
                    insts[idx] = MInst::Nop;
                    any_del = true;
                    continue;
                }
            }
            last = Some(c);
            cset_regs.fill(None);
            continue;
        }
        // Record `subs dst, lhs, #imm12` / `subs dst, lhs, rhs` as setting NZCV identically to `cmp lhs, ...`
        // (whenever `dst` does not clobber `lhs`/`rhs`)!
        let set_from_subs = match inst_copy {
            MInst::AddSubImmFlags { dst, is64, is_sub: true, lhs, imm12, shift12: false }
                if lhs.is_phys() && lhs.phys_num() < 31 && dst != lhs =>
            {
                Some(LastCmpA64::Imm { is64, is_cmn: false, lhs: lhs.phys_num(), imm12 })
            }
            MInst::AddSubFlags { dst, is64, is_sub: true, lhs, rhs }
                if lhs.is_phys() && lhs.phys_num() < 31 && rhs.is_phys() && dst != lhs && dst != rhs =>
            {
                if let Some(cv) = const_gpr_val(rhs, &const_gprs)
                    && cv <= 4095
                {
                    Some(LastCmpA64::Imm { is64, is_cmn: false, lhs: lhs.phys_num(), imm12: cv as u16 })
                } else {
                    Some(LastCmpA64::Reg {
                        is64,
                        lhs: lhs.phys_num(),
                        rhs: rhs.phys_num(),
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    })
                }
            }
            _ => None,
        };
        // Maintain `const_gprs`, `zext_bits`, and `cset_regs` soundly across calls, scratch clobbers, and defs.
        match inst_copy {
            MInst::Call { clobber_gpr, .. } => {
                for r in 0..=18usize {
                    if (clobber_gpr & (1u32 << r)) != 0 {
                        const_gprs[r] = None;
                    }
                }
            }
            MInst::TlsAddr { .. } => {
                for r in [0usize, 1, 16, 17] {
                    const_gprs[r] = None;
                }
            }
            _ => {}
        }
        if inst_clobbers_scratch_gpr(&inst_copy, slot_offs) {
            const_gprs[15] = None;
            const_gprs[16] = None;
            const_gprs[17] = None;
            cset_regs[15] = None;
            cset_regs[16] = None;
            cset_regs[17] = None;
        }
        if let MInst::Mov { dst, src, class: RegClass::Gpr } = inst_copy {
            let cv = const_gpr_val(src, &const_gprs);
            let sc = if src.is_phys() && (src.phys_num() as usize) < 31 {
                cset_regs[src.phys_num() as usize]
            } else {
                None
            };
            if dst.is_phys() && (dst.phys_num() as usize) < 31 {
                const_gprs[dst.phys_num() as usize] = cv;
                cset_regs[dst.phys_num() as usize] = sc;
            }
        } else {
            for_each_phys_def(&inst_copy, |r, is_gpr| {
                if is_gpr && (r as usize) < 31 {
                    const_gprs[r as usize] = None;
                    cset_regs[r as usize] = None;
                }
            });
            if let MInst::MovImm { dst, is64, val } = inst_copy
                && dst.is_phys()
                && (dst.phys_num() as usize) < 31
            {
                const_gprs[dst.phys_num() as usize] = Some(if is64 { val } else { val & 0xFFFF_FFFF });
            }
            if let MInst::Cset { dst, cond } = inst_copy
                && dst.is_phys()
                && (dst.phys_num() as usize) < 31
            {
                cset_regs[dst.phys_num() as usize] = Some(cond);
            }
        }
        update_zext_bits_for_inst(&inst_copy, slot_offs, &mut zext_bits);

        if let Some(sc) = set_from_subs {
            last = Some(sc);
            cset_regs.fill(None);
            continue;
        }
        if !preserves_nzcv_a64(&inst_copy) {
            last = None;
            cset_regs.fill(None);
            continue;
        }
        if let Some(prev) = last {
            let mut kills = false;
            let check = |r: u8| match prev {
                LastCmpA64::Imm { lhs, .. } => r == lhs,
                LastCmpA64::Reg { lhs, rhs, .. } => r == lhs || (rhs < 31 && r == rhs),
            };
            for_each_phys_def(&inst_copy, |r, is_gpr| {
                if is_gpr && check(r) {
                    kills = true;
                }
            });
            if !kills && inst_clobbers_scratch_gpr(&inst_copy, slot_offs) && (check(15) || check(16) || check(17)) {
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
    if !mf.blocks.iter().any(|b| {
        b.insts.len() >= 3
            && b.insts.iter().any(|i| {
                matches!(*i, MInst::LogicImm { is64: true, op: AluOp::And, enc, .. } if enc == enc_8080)
            })
    }) {
        return;
    }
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
                MInst::Call { arg_gpr_mask, clobber_gpr, lpad, .. } => {
                    if reads_reg || (arg_gpr_mask as u32 & bit) != 0 {
                        return false;
                    }
                    if let Some(lp) = lpad
                        && (get_live(lp) & bit) != 0
                    {
                        return false;
                    }
                    if (clobber_gpr & bit) != 0 {
                        // Clobbered `reg` is dead across `Call`!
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
                            MInst::Ret { ret_gpr_mask, .. } => {
                                u2_falls = false;
                                if (ret_gpr_mask as u32 & u2_bit) != 0 {
                                    u2_dead = false;
                                }
                                break;
                            }
                            MInst::TailCall { arg_gpr_mask, .. } => {
                                u2_falls = false;
                                if (arg_gpr_mask & u2_bit) != 0 {
                                    u2_dead = false;
                                }
                                break;
                            }
                            MInst::Trap => {
                                u2_falls = false;
                                break;
                            }
                            MInst::Call { arg_gpr_mask, clobber_gpr, lpad, .. } => {
                                if (arg_gpr_mask as u32 & u2_bit) != 0
                                    || lpad.is_some_and(|lp| (get_live(lp) & u2_bit) != 0)
                                {
                                    u2_dead = false;
                                    break;
                                }
                                if (clobber_gpr & u2_bit) != 0 {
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
                        MInst::Ret { ret_gpr_mask, .. } => {
                            falls = false;
                            if (ret_gpr_mask as u32 & (1u32 << t_reg)) != 0 {
                                t_live = true;
                            }
                            break;
                        }
                        MInst::TailCall { arg_gpr_mask, .. } => {
                            falls = false;
                            if (arg_gpr_mask & (1u32 << t_reg)) != 0 {
                                t_live = true;
                            }
                            break;
                        }
                        MInst::Trap => {
                            falls = false;
                            break;
                        }
                        MInst::Call { arg_gpr_mask, clobber_gpr, lpad, .. } => {
                            if (arg_gpr_mask as u32 & (1u32 << t_reg)) != 0
                                || lpad.is_some_and(|lp| (get_live(lp) & (1u32 << t_reg)) != 0)
                            {
                                t_live = true;
                                break;
                            }
                            if (clobber_gpr & (1u32 << t_reg)) != 0 {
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

/// Single-def callee-saved spill forwarding across ALL blocks (including loop headers!).
/// When a 64-bit spill slot `[sp, #off]` is written ONLY ONCE by `StrSpill { src: r, size: U64, off }` where
/// `r` is a callee-saved GPR (`x19..=x28`) defined ONLY ONCE in the entire function (and not after the `StrSpill`
/// in the same block), every `LdrSpill(_, U64, off)` (even inside a hot loop like `intern_ty`'s SwissTable probe!)
/// forwards directly to `Mov(_, r)` and the dead `StrSpill` is deleted!
fn forward_loop_invariant_spills_a64(mf: &mut MFunc) {
    if !mf.blocks.iter().any(|b| {
        b.insts
            .iter()
            .any(|i| matches!(*i, MInst::StrSpill { size: MemSize::U64, .. }))
    }) {
        return;
    }
    let mut def_count = [0u32; 31];
    let mut def_pos = [(0usize, 0usize); 31];
    // Map spill `off -> (count, def_bi, def_ii, src_reg)` using a tiny linear Vec (typically <= 16 spill slots).
    let mut spill_writes: Vec<(i32, u32, usize, usize, u8)> = Vec::new();
    for (bi, blk) in mf.blocks.iter().enumerate() {
        for (ii, inst) in blk.insts.iter().enumerate() {
            for_each_phys_def(inst, |r, is_gpr| {
                if is_gpr && (r as usize) < 31 {
                    def_count[r as usize] = def_count[r as usize].saturating_add(1);
                    def_pos[r as usize] = (bi, ii);
                }
            });
            match *inst {
                MInst::StrSpill { src, size, off } => {
                    let ok_reg = if size == MemSize::U64 && src.is_phys() && (19..=28).contains(&src.phys_num()) {
                        src.phys_num()
                    } else {
                        u8::MAX
                    };
                    if let Some(ent) = spill_writes.iter_mut().find(|e| e.0 == off) {
                        ent.1 = ent.1.saturating_add(1);
                        ent.4 = u8::MAX;
                    } else {
                        spill_writes.push((off, 1, bi, ii, ok_reg));
                    }
                }
                MInst::StpImm { base, .. }
                | MInst::LdpImm { base, .. }
                | MInst::StrImm { base, .. }
                | MInst::LdrImm { base, .. }
                    if base == PHYS_SP =>
                {
                    // Direct raw `[sp]` access already exists: bail conservatively.
                    return;
                }
                _ => {}
            }
        }
    }
    spill_writes.retain(|&(_, cnt, def_bi, def_ii, reg)| {
        cnt == 1
            && (19..=28).contains(&reg)
            && def_count[reg as usize] == 1
            && !(def_pos[reg as usize].0 == def_bi && def_pos[reg as usize].1 >= def_ii)
    });
    if spill_writes.is_empty() {
        return;
    }
    let mut still_read = vec![false; spill_writes.len()];
    let mut any_fwd = false;
    for (bi, blk) in mf.blocks.iter_mut().enumerate() {
        for (ii, inst) in blk.insts.iter_mut().enumerate() {
            if let MInst::LdrSpill { dst, size, off } = *inst
                && let Some(idx) = spill_writes.iter().position(|e| e.0 == off)
            {
                let (_, _, def_bi, def_ii, reg) = spill_writes[idx];
                if size == MemSize::U64 && !(bi == def_bi && ii < def_ii) {
                    *inst = MInst::Mov { dst, src: VReg::phys(reg), class: RegClass::Gpr };
                    any_fwd = true;
                } else {
                    still_read[idx] = true;
                }
            }
        }
    }
    if any_fwd {
        for (idx, &(_, _, def_bi, def_ii, _)) in spill_writes.iter().enumerate() {
            if !still_read[idx] {
                mf.blocks[def_bi].insts[def_ii] = MInst::Nop;
            }
        }
        for blk in &mut mf.blocks {
            if blk.insts.iter().any(|i| matches!(i, MInst::Nop)) {
                blk.insts.retain(|i| !matches!(i, MInst::Nop));
            }
        }
    }
}

/// Sinks pure `GlobalAddr` (non-GOT) & `MovImm` definitions from a non-cold block into a single-predecessor
/// `is_cold` successor whenever the defined register is dead on every hot edge (e.g. `adrp x0, lock_held_msg`
/// in `intern_ty` and `mk_type_list`!).
fn sink_cold_only_defs_a64(mf: &mut MFunc, live_in_gpr: &[u32]) {
    let nb = mf.blocks.len();
    if nb < 2 || !mf.blocks.iter().any(|b| b.is_cold) {
        return;
    }
    let mut pred_count = vec![0u32; nb];
    for (bi, blk) in mf.blocks.iter().enumerate() {
        let mut falls_through = true;
        for inst in &blk.insts {
            match *inst {
                MInst::Jump(t) => {
                    if (t as usize) < nb {
                        pred_count[t as usize] += 1;
                    }
                    falls_through = false;
                }
                MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                    if (t as usize) < nb {
                        pred_count[t as usize] += 1;
                    }
                }
                MInst::Call { lpad: Some(lp), .. } => {
                    if (lp as usize) < nb {
                        pred_count[lp as usize] += 1;
                    }
                }
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap => {
                    falls_through = false;
                }
                _ => {}
            }
        }
        if falls_through && bi + 1 < nb {
            pred_count[bi + 1] += 1;
        }
    }

    let mut to_prepend: Vec<(usize, Vec<MInst>)> = Vec::new();
    for bi in 0..nb {
        if mf.blocks[bi].is_cold || mf.blocks[bi].insts.len() < 2 {
            continue;
        }
        let mut succs = [usize::MAX; 4];
        let mut n_succs = 0usize;
        let mut has_lpad = false;
        let mut falls_through = true;
        let mut first_br_idx = mf.blocks[bi].insts.len();
        for (ii, inst) in mf.blocks[bi].insts.iter().enumerate() {
            match *inst {
                MInst::Jump(t) => {
                    if first_br_idx == mf.blocks[bi].insts.len() {
                        first_br_idx = ii;
                    }
                    let u = t as usize;
                    if u < nb && !succs[..n_succs].contains(&u) && n_succs < 4 {
                        succs[n_succs] = u;
                        n_succs += 1;
                    }
                    falls_through = false;
                }
                MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                    if first_br_idx == mf.blocks[bi].insts.len() {
                        first_br_idx = ii;
                    }
                    let u = t as usize;
                    if u < nb && !succs[..n_succs].contains(&u) && n_succs < 4 {
                        succs[n_succs] = u;
                        n_succs += 1;
                    }
                }
                MInst::Call { lpad: Some(_), .. } => {
                    has_lpad = true;
                }
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap => {
                    falls_through = false;
                }
                _ => {}
            }
        }
        if falls_through && bi + 1 < nb && !succs[..n_succs].contains(&(bi + 1)) && n_succs < 4 {
            succs[n_succs] = bi + 1;
            n_succs += 1;
        }
        if has_lpad || n_succs != 2 || first_br_idx == 0 {
            continue;
        }
        let (s0, s1) = (succs[0], succs[1]);
        let (cold_bb, hot_bb) = if mf.blocks[s0].is_cold && !mf.blocks[s1].is_cold && pred_count[s0] == 1 {
            (s0, s1)
        } else if mf.blocks[s1].is_cold && !mf.blocks[s0].is_cold && pred_count[s1] == 1 {
            (s1, s0)
        } else {
            continue;
        };
        let cold_live = live_in_gpr[cold_bb];
        let hot_live = live_in_gpr[hot_bb];
        let mut touched_after = 0u32;
        for inst in &mf.blocks[bi].insts[first_br_idx..] {
            for_each_gpr_use(inst, |r| {
                if r < 31 {
                    touched_after |= 1u32 << r;
                }
            });
            for_each_phys_def(inst, |r, is_gpr| {
                if is_gpr && r < 31 {
                    touched_after |= 1u32 << r;
                }
            });
        }
        let mut sunk = Vec::new();
        for idx in (0..first_br_idx).rev() {
            let inst = &mf.blocks[bi].insts[idx];
            let cand_dst = match *inst {
                MInst::GlobalAddr { dst, kind } if !matches!(kind, GlobalKind::ExtDataGot(_)) => Some(dst),
                MInst::MovImm { dst, .. } => Some(dst),
                _ => None,
            };
            if let Some(dst) = cand_dst
                && dst.is_phys()
                && dst.phys_num() < 29
            {
                let bit = 1u32 << dst.phys_num();
                if (touched_after & bit) == 0 && (cold_live & bit) != 0 && (hot_live & bit) == 0 {
                    sunk.push(std::mem::replace(&mut mf.blocks[bi].insts[idx], MInst::Nop));
                    touched_after |= bit;
                    continue;
                }
            }
            // Stop before calls/barriers that might overwrite or consume implicit registers; otherwise update mask.
            if matches!(inst, MInst::Call { .. } | MInst::TlsAddr { .. }) {
                touched_after |= 0x0007_FFFF;
            }
            for_each_gpr_use(inst, |r| {
                if r < 31 {
                    touched_after |= 1u32 << r;
                }
            });
            for_each_phys_def(inst, |r, is_gpr| {
                if is_gpr && r < 31 {
                    touched_after |= 1u32 << r;
                }
            });
        }
        if !sunk.is_empty() {
            mf.blocks[bi].insts.retain(|i| !matches!(i, MInst::Nop));
            sunk.reverse();
            to_prepend.push((cold_bb, sunk));
        }
    }
    for (cold_bb, mut sunk) in to_prepend {
        sunk.append(&mut mf.blocks[cold_bb].insts);
        mf.blocks[cold_bb].insts = sunk;
    }
}

/// Converts direct/external `Call [+ Mov(tmp, x0)] + [Jump(ret_bb) | Ret]` sequences into `MInst::TailCall`
/// whenever `mf.out_args == 0` and no local stack address (`SlotAddr`/`ParamAddr`/`&sp`) can reach the call.
/// Unlocks zero-frame tail-call shrink-wrapping (`__rdl_alloc -> b _malloc`, `__rdl_alloc_zeroed -> b _calloc`,
/// `__rdl_realloc -> b _realloc`) so Apple `xzone` receives the caller's exact `lr`!
fn convert_tail_calls_a64(mf: &mut MFunc) {
    let nb = mf.blocks.len();
    if mf.out_args != 0
        || nb == 0
        || !mf.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|i| matches!(i, MInst::Call { lpad: None, .. }))
        })
        || !mf
            .blocks
            .iter()
            .any(|b| matches!(b.insts.last(), Some(MInst::Ret { .. })))
    {
        return;
    }
    // 1. Forward reachability from any block computing a local stack-frame pointer (`SlotAddr`/`ParamAddr`/`&sp`).
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut has_stack_addr = vec![false; nb];
    let mut queue: Vec<usize> = Vec::new();
    for (bi, blk) in mf.blocks.iter().enumerate() {
        if blk.insts.is_empty() {
            continue;
        }
        let mut falls = true;
        for inst in &blk.insts {
            let takes_sp_addr = matches!(*inst, MInst::SlotAddr { .. } | MInst::ParamAddr { .. })
                || matches!(*inst, MInst::AddSubImm { lhs, .. } if lhs == PHYS_SP)
                || matches!(*inst, MInst::Mov { src, class: RegClass::Gpr, .. } if src == PHYS_SP);
            if takes_sp_addr && !has_stack_addr[bi] {
                has_stack_addr[bi] = true;
                queue.push(bi);
            }
            match *inst {
                MInst::Jump(t) => {
                    if (t as usize) < nb {
                        succs[bi].push(t as usize);
                    }
                    falls = false;
                }
                MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                    if (t as usize) < nb {
                        succs[bi].push(t as usize);
                    }
                }
                MInst::Call { lpad: Some(lp), .. } => {
                    if (lp as usize) < nb {
                        succs[bi].push(lp as usize);
                    }
                }
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap => {
                    falls = false;
                }
                _ => {}
            }
        }
        if falls
            && let Some(nxt) = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty())
        {
            succs[bi].push(nxt);
        }
    }
    let mut head = 0usize;
    while head < queue.len() {
        let u = queue[head];
        head += 1;
        for &v in &succs[u] {
            if !has_stack_addr[v] {
                has_stack_addr[v] = true;
                queue.push(v);
            }
        }
    }

    // 2. Rewrite eligible tail-position `Call(Direct|Ext)` into `MInst::TailCall`.
    let x0 = VReg::phys(0);
    for bi in 0..nb {
        if has_stack_addr[bi] || mf.blocks[bi].insts.is_empty() {
            continue;
        }
        let next_ne = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty());
        let len = mf.blocks[bi].insts.len();
        let Some(ci) = (len.saturating_sub(3)..len).rev().find(|&k| matches!(mf.blocks[bi].insts[k], MInst::Call { .. })) else {
            continue;
        };
        let MInst::Call {
            target: target @ (MCallTarget::Direct(_) | MCallTarget::Ext(_)),
            arg_gpr_mask,
            arg_fpr_mask,
            ret_gpr_mask,
            ret_fpr_mask,
            lpad: None,
            ..
        } = mf.blocks[bi].insts[ci]
        else {
            continue;
        };
        // I-02 Context Register Pinning soundness: NEVER turn a `BoundaryRoot -> PinnedCallee` call into a
        // `TailCall`, because `TailCall`'s epilogue restores `saved_gpr_mask` (clobbering pinned `x28`/`x27`
        // BEFORE jumping to the callee!).
        let callee_arg_mask = ((arg_gpr_mask >> 19) & 0x3FF) as u16;
        if (callee_arg_mask & mf.saved_gpr_mask) != 0 {
            continue;
        }
        let tail = &mf.blocks[bi].insts[ci + 1..];
        let ret_matches = |rg: u16, rf: u8| (rg == 0 && rf == 0) || (rg == ret_gpr_mask && rf == ret_fpr_mask);
        let is_bare_ret_bb = |rbb: usize| -> bool {
            rbb < nb
                && mf.blocks[rbb].insts.len() == 1
                && matches!(mf.blocks[rbb].insts[0], MInst::Ret { ret_gpr_mask: rg, ret_fpr_mask: rf } if ret_matches(rg, rf))
        };
        let is_mov_x0_ret_bb = |rbb: usize, tmp: VReg| -> bool {
            rbb < nb
                && mf.blocks[rbb].insts.len() == 2
                && matches!(mf.blocks[rbb].insts[0], MInst::Mov { dst, src, class: RegClass::Gpr } if dst == x0 && src == tmp)
                && matches!(mf.blocks[rbb].insts[1], MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 })
        };
        let can_tail = match tail {
            [] => next_ne.is_some_and(is_bare_ret_bb),
            [MInst::Ret { ret_gpr_mask: rg, ret_fpr_mask: rf }] => ret_matches(*rg, *rf),
            [MInst::Jump(rbb)] => is_bare_ret_bb(*rbb as usize),
            [MInst::Mov { dst: tmp, src, class: RegClass::Gpr }]
                if ret_gpr_mask == 1 && ret_fpr_mask == 0 && *src == x0 =>
            {
                next_ne.is_some_and(|rbb| is_mov_x0_ret_bb(rbb, *tmp))
            }
            [MInst::Mov { dst: tmp, src, class: RegClass::Gpr }, MInst::Jump(rbb)]
                if ret_gpr_mask == 1 && ret_fpr_mask == 0 && *src == x0 =>
            {
                is_mov_x0_ret_bb(*rbb as usize, *tmp)
            }
            _ => false,
        };
        if can_tail {
            mf.blocks[bi].insts.truncate(ci);
            mf.blocks[bi].insts.push(MInst::TailCall { target, arg_gpr_mask, arg_fpr_mask });
        }
    }
    // If every `Call` in a trivial 16-byte FP/LR-only wrapper became a `TailCall`, drop the unused frame completely!
    if mf.has_fp_lr
        && mf.frame_bytes == 16
        && mf.saved_gpr_mask == 0
        && mf.saved_fpr_mask == 0
        && mf.local_bytes == 0
        && mf.out_args == 0
        && !mf.uses_fp
    {
        let needs_frame = mf.blocks.iter().any(|b| {
            b.insts.iter().any(|inst| {
                matches!(
                    inst,
                    MInst::Call { .. }
                        | MInst::TlsAddr { .. }
                        | MInst::SlotAddr { .. }
                        | MInst::ParamAddr { .. }
                        | MInst::LdrSlot { .. }
                        | MInst::StrSlot { .. }
                        | MInst::LdrSpill { .. }
                        | MInst::StrSpill { .. }
                        | MInst::LoadStackParam { .. }
                        | MInst::StoreStackArg { .. }
                ) || matches!(
                    inst,
                    MInst::LdpImm { base, .. }
                        | MInst::StpImm { base, .. }
                        | MInst::LdrImm { base, .. }
                        | MInst::StrImm { base, .. }
                        if *base == PHYS_SP || *base == VReg::phys(29)
                )
            })
        });
        if !needs_frame {
            mf.has_calls = false;
            mf.has_fp_lr = false;
            mf.frame_bytes = 0;
            mf.frameless = true;
        }
    }
}

/// Prepares entry early-return / fast-tail-call paths for `emit_a64::detect_entry_shrink_wrap_a64`:
/// 1. Tail-duplicates a tiny shared return block (`<= 3` pure `Mov`/`MovImm`/`GlobalAddr` + `Ret`) into a fast-return
///    target and backward-retargets `x25 -> x0` so the fast-return block touches ZERO callee-saved regs!
/// 2. Sinks dead-on-fast-edge callee-saved arg saves (`mov x20, x1; mov x19, x2`) from `bb0` into `main_bb`
///    across BOTH 1-guard (`bb0 -> (fast, main)`) AND 2-guard (`bb0 -> (guard2, main); guard2 -> (fast, main)`)
///    entry trees (unlocking zero-frame `b _malloc` / `b _calloc` / `b _realloc` shrink-wrapping!).
fn prep_entry_shrink_wrap_a64(mf: &mut MFunc, slot_offs: &[u32]) {
    let nb = mf.blocks.len();
    let has_prologue = !mf.frameless || mf.frame_bytes > 0;
    if !has_prologue
        || nb < 2
        || mf.blocks[0].is_cold
        || mf.blocks[0].insts.is_empty()
        || !mf.blocks[0]
            .insts
            .iter()
            .any(|i| matches!(i, MInst::BCond { .. } | MInst::Cbz { .. } | MInst::Tbz { .. }))
    {
        return;
    }
    let mut pred_count = vec![0u32; nb];
    for (bi, blk) in mf.blocks.iter().enumerate() {
        if blk.insts.is_empty() {
            continue;
        }
        let mut falls_through = true;
        for inst in &blk.insts {
            match *inst {
                MInst::Jump(t) => {
                    if (t as usize) < nb {
                        pred_count[t as usize] += 1;
                    }
                    falls_through = false;
                }
                MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                    if (t as usize) < nb {
                        pred_count[t as usize] += 1;
                    }
                }
                MInst::Call { lpad: Some(lp), .. } => {
                    if (lp as usize) < nb {
                        pred_count[lp as usize] += 1;
                    }
                }
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap => {
                    falls_through = false;
                }
                _ => {}
            }
        }
        if falls_through
            && let Some(nxt) = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty())
        {
            pred_count[nxt] += 1;
        }
    }
    if pred_count[0] != 0 {
        return;
    }

    // Parse a 1-branch guard block `bi` into `(cond_idx, t_cond, t_fall)`.
    let parse_2succ = |mf: &MFunc, bi: usize| -> Option<(usize, usize, usize)> {
        let blk = &mf.blocks[bi];
        let mut cond_target: Option<usize> = None;
        let mut cond_idx = 0usize;
        let mut jmp_target: Option<usize> = None;
        for (idx, inst) in blk.insts.iter().enumerate() {
            match *inst {
                MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                    if cond_target.is_some() {
                        return None;
                    }
                    cond_target = Some(t as usize);
                    cond_idx = idx;
                }
                MInst::Jump(t) => {
                    if idx + 1 != blk.insts.len() {
                        return None;
                    }
                    jmp_target = Some(t as usize);
                }
                MInst::Call { .. }
                | MInst::TlsAddr { .. }
                | MInst::Ret { .. }
                | MInst::TailCall { .. }
                | MInst::Trap => return None,
                _ => {}
            }
        }
        let t_cond = cond_target?;
        let t_fall = if let Some(jt) = jmp_target {
            if cond_idx + 2 != blk.insts.len() {
                return None;
            }
            jt
        } else {
            if cond_idx + 1 != blk.insts.len() {
                return None;
            }
            ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty())?
        };
        if t_cond == 0 || t_fall == 0 || t_cond >= nb || t_fall >= nb || t_cond == t_fall {
            return None;
        }
        Some((cond_idx, t_cond, t_fall))
    };

    let Some((cond_idx, t_cond, t_fall)) = parse_2succ(mf, 0) else {
        return;
    };

    // Helper: tail-duplicate tiny shared return merge blocks into a single-pred fast-exit candidate.
    let try_tail_dup_ret = |mf: &mut MFunc, pred_count: &[u32], cand: usize| {
        if pred_count[cand] != 1 {
            return;
        }
        let (ret_bb_opt, had_jump) = match mf.blocks[cand].insts.last() {
            Some(&MInst::Jump(r)) => (Some(r as usize), true),
            Some(MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap) | None => (None, false),
            _ => (((cand + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty()), false),
        };
        if let Some(ret_bb) = ret_bb_opt
            && ret_bb != cand
            && ret_bb < nb
            && (1..=3).contains(&mf.blocks[ret_bb].insts.len())
            && matches!(mf.blocks[ret_bb].insts.last(), Some(MInst::Ret { .. }))
            && mf.blocks[ret_bb].insts[..mf.blocks[ret_bb].insts.len() - 1].iter().all(|i| {
                matches!(
                    i,
                    MInst::Mov { class: RegClass::Gpr, .. } | MInst::MovImm { .. } | MInst::GlobalAddr { .. }
                )
            })
        {
            let tail = mf.blocks[ret_bb].insts.clone();
            if had_jump {
                mf.blocks[cand].insts.pop();
            }
            mf.blocks[cand].insts.extend(tail);
            let live_tmp = compute_live_in_gpr(mf);
            eliminate_redundant_moves_backward_only(&mut mf.blocks[cand].insts, slot_offs, cand, &live_tmp);
        }
    };

    let is_clean_fast_exit = |mf: &MFunc, pred_count: &[u32], live_in: &[u32], bi: usize| -> bool {
        if pred_count[bi] != 1 {
            return false;
        }
        let blk = &mf.blocks[bi];
        if blk.insts.is_empty()
            || !matches!(
                blk.insts.last(),
                Some(MInst::Ret { .. } | MInst::TailCall { target: MCallTarget::Direct(_) | MCallTarget::Ext(_), .. })
            )
        {
            return false;
        }
        // Must need ZERO callee-saved GPRs (`x19..=x28` = bits 19..=28) from `bb0`.
        if (live_in[bi] & 0x1FF8_0000) != 0 {
            return false;
        }
        blk.insts[..blk.insts.len() - 1].iter().all(|inst| {
            !matches!(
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
            )
        })
    };

    // Step 1b (`Vec::push` / `Arena::alloc` zero-prologue fast-path shrink-wrap!):
    // If `bb0 -> (fast_bb, slow_bb)` where `pred_count[slow_bb] == 1` and `fast_bb` is a small (`<= 8` insts)
    // straight-line prologue-free fast return (`Ret` or `Direct`/`Ext` `TailCall`) ALSO targeted by `1..=2`
    // explicit `Jump(fast_bb)` slow-path blocks, tail-duplicate `fast_bb` into those slow-path blocks so
    // `pred_count[fast_bb]` drops to `1` and `detect_entry_shrink_wrap_a64` moves the prologue into `slow_bb`!
    let try_shrink_shared_fast_ret = |mf: &mut MFunc, pred_count: &mut [u32], fast_bb: usize, slow_bb: usize| -> bool {
        if pred_count[slow_bb] != 1 || !(2..=3).contains(&pred_count[fast_bb]) {
            return false;
        }
        let blk = &mf.blocks[fast_bb];
        if blk.insts.is_empty()
            || blk.insts.len() > 8
            || !matches!(
                blk.insts.last(),
                Some(MInst::Ret { .. } | MInst::TailCall { target: MCallTarget::Direct(_) | MCallTarget::Ext(_), .. })
            )
            || !blk.insts[..blk.insts.len() - 1].iter().all(|inst| {
                !matches!(
                    inst,
                    MInst::Call { .. }
                        | MInst::TlsAddr { .. }
                        | MInst::SlotAddr { .. }
                        | MInst::ParamAddr { .. }
                        | MInst::LdrSlot { .. }
                        | MInst::StrSlot { .. }
                        | MInst::LdrSpill { .. }
                        | MInst::StrSpill { .. }
                        | MInst::SlotCopy { .. }
                        | MInst::LoadStackParam { .. }
                        | MInst::StoreStackArg { .. }
                        | MInst::Jump(_)
                        | MInst::BCond { .. }
                        | MInst::Cbz { .. }
                        | MInst::Tbz { .. }
                        | MInst::Ret { .. }
                        | MInst::TailCall { .. }
                        | MInst::Trap
                ) && !matches!(
                    inst,
                    MInst::LdpImm { base, .. }
                        | MInst::StpImm { base, .. }
                        | MInst::LdrImm { base, .. }
                        | MInst::StrImm { base, .. }
                        if *base == PHYS_SP || *base == VReg::phys(29)
                )
            })
        {
            return false;
        }
        let live_in = compute_live_in_gpr(mf);
        if (live_in[fast_bb] & 0x1FF8_0000) != 0 {
            return false;
        }
        // Also ensure `fast_bb` writes zero callee-saved GPRs (`x19..=x28`) / FPRs (`d8..=d15`) or SP/FP.
        let mut writes_callee_or_sp = false;
        for inst in &blk.insts[..blk.insts.len() - 1] {
            for_each_phys_def(inst, |r, is_gpr| {
                if (is_gpr && (19..=31).contains(&r)) || (!is_gpr && (8..=15).contains(&r)) {
                    writes_callee_or_sp = true;
                }
            });
            for_each_gpr_use(inst, |r| {
                if r == 29 || r == 30 || r == 31 {
                    writes_callee_or_sp = true;
                }
            });
        }
        if writes_callee_or_sp {
            return false;
        }
        // Verify every non-`bb0` predecessor of `fast_bb` ends with an explicit `Jump(fast_bb)` (never conditional
        // or fallthrough) and `fast_bb` touches zero callee-saved regs / SP / FP.
        let mut jump_preds: Vec<usize> = Vec::new();
        for (pbi, pblk) in mf.blocks.iter().enumerate() {
            if pbi == 0 || pblk.insts.is_empty() {
                continue;
            }
            let mut other_edge = false;
            for (ii, inst) in pblk.insts.iter().enumerate() {
                match *inst {
                    MInst::Jump(t) if t as usize == fast_bb && ii + 1 == pblk.insts.len() => {
                        jump_preds.push(pbi);
                    }
                    MInst::Jump(t)
                    | MInst::BCond { target: t, .. }
                    | MInst::Cbz { target: t, .. }
                    | MInst::Tbz { target: t, .. }
                        if t as usize == fast_bb =>
                    {
                        other_edge = true;
                    }
                    MInst::Call { lpad: Some(lp), .. } if lp as usize == fast_bb => {
                        other_edge = true;
                    }
                    _ => {}
                }
            }
            let falls = !matches!(
                pblk.insts.last(),
                Some(MInst::Jump(_) | MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap)
            );
            if falls
                && ((pbi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty()) == Some(fast_bb)
            {
                other_edge = true;
            }
            if other_edge {
                return false;
            }
        }
        if jump_preds.is_empty() || (jump_preds.len() as u32) + 1 != pred_count[fast_bb] {
            return false;
        }
        let fast_clone = mf.blocks[fast_bb].insts.clone();
        for pbi in jump_preds {
            mf.blocks[pbi].insts.pop(); // drop `Jump(fast_bb)`
            mf.blocks[pbi].insts.extend(fast_clone.iter().cloned());
        }
        pred_count[fast_bb] = 1;
        true
    };
    if pred_count[t_cond] != 1 || pred_count[t_fall] != 1 {
        let _ = try_shrink_shared_fast_ret(mf, &mut pred_count, t_cond, t_fall)
            || try_shrink_shared_fast_ret(mf, &mut pred_count, t_fall, t_cond);
    }

    // Compute entry callee-saved aliases (`mov xD, xS` in `bb0[0..cond_idx]` with `xD in 19..=28`, `xS in 0..=14|18`,
    // neither `xD` nor `xS` redefined later in `bb0`) so 1-guard `fast_exit` blocks that read `x19` (e.g. returning
    // `self` via `mov x0, x19; ret`) can rewrite `x19 -> x0` and unlock zero-prologue fast-path shrink-wrapping!
    let mut entry_alias = [u8::MAX; 29];
    {
        let mut written_bb0 = 0u32;
        for inst in &mf.blocks[0].insts[cond_idx..] {
            for_each_phys_def(inst, |r, is_gpr| {
                if is_gpr && r < 31 {
                    written_bb0 |= 1u32 << r;
                }
            });
        }
        for idx in (0..cond_idx).rev() {
            let inst = &mf.blocks[0].insts[idx];
            if let MInst::Mov { dst, src, class: RegClass::Gpr } = *inst
                && dst.is_phys()
                && (19..=28).contains(&dst.phys_num())
                && src.is_phys()
                && src.phys_num() < 19
                && !(15..=17).contains(&src.phys_num())
            {
                let d = dst.phys_num();
                let s = src.phys_num();
                if (written_bb0 & ((1u32 << d) | (1u32 << s))) == 0 {
                    entry_alias[d as usize] = s;
                }
            }
            for_each_phys_def(inst, |r, is_gpr| {
                if is_gpr && r < 31 {
                    written_bb0 |= 1u32 << r;
                }
            });
        }
    }
    let try_rewrite_fast_exit_aliases = |mf: &mut MFunc, pred_count: &[u32], live_in: &[u32], bi: usize| -> bool {
        if pred_count[bi] != 1 {
            return false;
        }
        let need_cs = live_in[bi] & 0x1FF8_0000;
        if need_cs == 0 {
            return false;
        }
        let blk = &mf.blocks[bi];
        if blk.insts.is_empty()
            || !matches!(
                blk.insts.last(),
                Some(MInst::Ret { .. } | MInst::TailCall { target: MCallTarget::Direct(_) | MCallTarget::Ext(_), .. })
            )
        {
            return false;
        }
        // Every live-in callee-saved reg in `bi` must have a clean entry alias `xD -> xS`.
        for r in 19..=28usize {
            if (need_cs & (1u32 << r)) != 0 && entry_alias[r] == u8::MAX {
                return false;
            }
        }
        let mut written_s = 0u32;
        for (ii, inst) in blk.insts.iter().enumerate() {
            if ii + 1 < blk.insts.len()
                && matches!(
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
                        | MInst::LdpPost { .. }
                        | MInst::LdrPost { .. }
                        | MInst::StrPost { .. }
                        | MInst::StpPost { .. }
                )
            {
                return false;
            }
            let mut ok = true;
            for_each_gpr_use(inst, |r| {
                if (19..=28).contains(&r) {
                    let s = entry_alias[r as usize];
                    if s == u8::MAX || (written_s & (1u32 << s)) != 0 {
                        ok = false;
                    }
                }
            });
            if !ok {
                return false;
            }
            let is_nop_after_sub = matches!(
                *inst,
                MInst::Mov { dst, src, class: RegClass::Gpr }
                    if dst.is_phys()
                        && src.is_phys()
                        && (19..=28).contains(&src.phys_num())
                        && entry_alias[src.phys_num() as usize] == dst.phys_num()
            );
            let mut bad_def = false;
            for_each_phys_def(inst, |r, is_gpr| {
                if (is_gpr && (19..=28).contains(&r)) || (!is_gpr && (8..=15).contains(&r)) {
                    bad_def = true;
                } else if is_gpr && r < 31 && !is_nop_after_sub {
                    written_s |= 1u32 << r;
                }
            });
            if bad_def {
                return false;
            }
        }
        for inst in &mut mf.blocks[bi].insts {
            if let MInst::Mov { dst, src, class: RegClass::Gpr } = inst {
                if src.is_phys() && (19..=28).contains(&src.phys_num()) && entry_alias[src.phys_num() as usize] != u8::MAX {
                    *src = VReg::phys(entry_alias[src.phys_num() as usize]);
                    if *dst == *src {
                        *inst = MInst::Nop;
                    }
                }
            } else {
                rewrite_safe_gpr_uses(inst, &entry_alias);
            }
        }
        mf.blocks[bi].insts.retain(|i| !matches!(i, MInst::Nop));
        true
    };

    // Detect either 1-guard `(main_bb, guard2 = None)` OR 2-guard `(main_bb, guard2 = Some(g2))`!
    let (main_bb, guard2_opt): (usize, Option<usize>) = if pred_count[t_cond] == 1 && pred_count[t_fall] == 1 {
        try_tail_dup_ret(mf, &pred_count, t_cond);
        try_tail_dup_ret(mf, &pred_count, t_fall);
        let mut live_in = compute_live_in_gpr(mf);
        if is_clean_fast_exit(mf, &pred_count, &live_in, t_cond) {
            (t_fall, None)
        } else if is_clean_fast_exit(mf, &pred_count, &live_in, t_fall) {
            (t_cond, None)
        } else if try_rewrite_fast_exit_aliases(mf, &pred_count, &live_in, t_cond)
            && {
                live_in = compute_live_in_gpr(mf);
                is_clean_fast_exit(mf, &pred_count, &live_in, t_cond)
            }
        {
            (t_fall, None)
        } else if try_rewrite_fast_exit_aliases(mf, &pred_count, &live_in, t_fall)
            && {
                live_in = compute_live_in_gpr(mf);
                is_clean_fast_exit(mf, &pred_count, &live_in, t_fall)
            }
        {
            (t_cond, None)
        } else {
            return;
        }
    } else {
        // Check 2-guard shape: `bb0 -> (guard2, main_bb)` with `pred_count[guard2] == 1 && pred_count[main_bb] == 2`!
        let mut found: Option<(usize, usize)> = None;
        for (g2, mbb) in [(t_cond, t_fall), (t_fall, t_cond)] {
            if pred_count[g2] != 1 || pred_count[mbb] != 2 {
                continue;
            }
            if let Some((_, s1_a, s1_b)) = parse_2succ(mf, g2) {
                let fast_opt = if s1_a == mbb {
                    Some(s1_b)
                } else if s1_b == mbb {
                    Some(s1_a)
                } else {
                    None
                };
                if let Some(fast_bb) = fast_opt {
                    try_tail_dup_ret(mf, &pred_count, fast_bb);
                    let live_in = compute_live_in_gpr(mf);
                    if is_clean_fast_exit(mf, &pred_count, &live_in, fast_bb) {
                        found = Some((mbb, g2));
                        break;
                    }
                }
            }
        }
        let Some((mbb, g2)) = found else {
            return;
        };
        (mbb, Some(g2))
    };

    // Step 2: Sink dead-on-fast-edge callee-saved arg saves (`mov x20, x1; mov x19, x2`) and `MovImm` into `main_bb`!
    // When `bb0` (or `guard2`) reads `x19..=x28` before branching and neither `dst` nor `src` is redefined after `idx`,
    // rewrite those reads `xD -> xS` first so `bb0` becomes 100% callee-saved-free and `emit_a64` shrink-wraps!
    let mut sunk_movs: Vec<MInst> = Vec::new();
    let mut read_or_written_after = 0u32;
    let mut written_after = 0u32;
    let mut unsupported_reads = 0u32;
    let track_inst = |inst: &MInst, rw: &mut u32, w: &mut u32, unsup: &mut u32| {
        let is_unsup = matches!(
            inst,
            MInst::ParCopy(_)
                | MInst::LdpPost { .. }
                | MInst::LdrPost { .. }
                | MInst::StrPost { .. }
                | MInst::StpPost { .. }
                | MInst::TailCall { .. }
                | MInst::Call { .. }
        );
        if matches!(inst, MInst::ParCopy(_)) {
            *unsup = 0xFFFF_FFFF;
        }
        for_each_gpr_use(inst, |r| {
            if r < 31 {
                *rw |= 1u32 << r;
                if is_unsup {
                    *unsup |= 1u32 << r;
                }
            }
        });
        for_each_phys_def(inst, |r, is_gpr| {
            if is_gpr && r < 31 {
                *rw |= 1u32 << r;
                *w |= 1u32 << r;
            }
        });
    };
    for inst in &mf.blocks[0].insts[cond_idx..] {
        track_inst(inst, &mut read_or_written_after, &mut written_after, &mut unsupported_reads);
    }
    if let Some(g2) = guard2_opt {
        for inst in &mf.blocks[g2].insts {
            track_inst(inst, &mut read_or_written_after, &mut written_after, &mut unsupported_reads);
        }
    }
    for idx in (0..cond_idx).rev() {
        let inst = mf.blocks[0].insts[idx].clone();
        if let MInst::Mov { dst, src, class: RegClass::Gpr } = inst
            && dst.is_phys()
            && (19..=28).contains(&dst.phys_num())
            && src.is_phys()
            && src.phys_num() < 19
            && !(15..=17).contains(&src.phys_num())
        {
            let d = dst.phys_num();
            let s = src.phys_num();
            let dbit = 1u32 << d;
            let sbit = 1u32 << s;
            if (written_after & dbit) == 0 && (written_after & sbit) == 0 && (unsupported_reads & dbit) == 0 {
                if (read_or_written_after & dbit) != 0 {
                    let mut map = [u8::MAX; 29];
                    map[d as usize] = s;
                    let sub_slice = |slice: &mut [MInst]| {
                        for nx in slice {
                            if let MInst::Mov { dst: md, src: ms, class: RegClass::Gpr } = nx {
                                if *ms == dst {
                                    *ms = src;
                                    if *md == *ms {
                                        *nx = MInst::Nop;
                                    }
                                }
                            } else {
                                rewrite_safe_gpr_uses(nx, &map);
                            }
                        }
                    };
                    sub_slice(&mut mf.blocks[0].insts[(idx + 1)..]);
                    if let Some(g2) = guard2_opt {
                        sub_slice(&mut mf.blocks[g2].insts);
                        mf.blocks[g2].insts.retain(|i| !matches!(i, MInst::Nop));
                    }
                    read_or_written_after |= sbit;
                }
                sunk_movs.push(inst);
                mf.blocks[0].insts[idx] = MInst::Nop;
                read_or_written_after |= dbit;
                written_after |= dbit;
                continue;
            }
        } else if let MInst::MovImm { dst, .. } = inst
            && dst.is_phys()
            && (19..=28).contains(&dst.phys_num())
        {
            let dbit = 1u32 << dst.phys_num();
            if (read_or_written_after & dbit) == 0 {
                sunk_movs.push(inst);
                mf.blocks[0].insts[idx] = MInst::Nop;
                read_or_written_after |= dbit;
                written_after |= dbit;
                continue;
            }
        }
        track_inst(&inst, &mut read_or_written_after, &mut written_after, &mut unsupported_reads);
    }
    if !sunk_movs.is_empty() {
        mf.blocks[0].insts.retain(|i| !matches!(i, MInst::Nop));
        sunk_movs.reverse();
        sunk_movs.append(&mut mf.blocks[main_bb].insts);
        mf.blocks[main_bb].insts = sunk_movs;
    }
}

/// Wave 120 + Wave 122: Hoists loop-invariant `MovImm` (multi-word `movz+movk*` first, then single-word non-zero
/// `movz`/`movn`/`orr #imm` like `nu_value_filter_sum`'s `mov x14, #100`!) and non-GOT `GlobalAddr` (`adrp + add`)
/// out of call-free single-entry hot loops (`loop_depth >= 1`) into their preheader (supporting both 1-successor
/// preheaders AND 2-successor loop-entry guards like `cbz len, exit`) in a provably dead caller-saved GPR (`x0..=x14`).
///
/// Runs right before Pass 1/2 so Pass 2 copy-prop & DCE immediately fold the in-loop `Mov { dst, src: r_free }`
/// straight into consumers -> collapsing `1..4i` inside a hot loop down to `0i`!
fn hoist_loop_invariant_imms_a64(mf: &mut MFunc, slot_offs: &[u32]) {
    let nb = mf.blocks.len();
    if nb < 2 {
        return;
    }
    let has_cand = mf.blocks.iter().any(|b| {
        b.loop_depth > 0
            && !b.is_cold
            && b.insts.iter().any(|i| match *i {
                MInst::MovImm { dst, is64, val } => {
                    let norm = if is64 { val } else { val & 0xFFFF_FFFF };
                    dst.is_phys() && dst.phys_num() < 29 && norm != 0
                }
                MInst::GlobalAddr { dst, kind } => {
                    dst.is_phys() && dst.phys_num() < 29 && !matches!(kind, GlobalKind::ExtDataGot(_))
                }
                _ => false,
            })
    });
    if !has_cand {
        return;
    }

    // Build exact CFG `succs` / `preds` from instructions (including fallthrough & landing pads).
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for bi in 0..nb {
        let mut add_edge = |to: usize| {
            if to < nb && !succs[bi].contains(&to) {
                succs[bi].push(to);
                preds[to].push(bi);
            }
        };
        let insts = &mf.blocks[bi].insts;
        let mut falls_through = true;
        for inst in insts {
            match *inst {
                MInst::Jump(t) => {
                    add_edge(t as usize);
                    falls_through = false;
                }
                MInst::BCond { target, .. } | MInst::Cbz { target, .. } | MInst::Tbz { target, .. } => {
                    add_edge(target as usize);
                }
                MInst::Call { lpad: Some(lp), .. } => add_edge(lp as usize),
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap => {
                    falls_through = false;
                }
                _ => {}
            }
        }
        if falls_through && bi + 1 < nb {
            add_edge(bi + 1);
        }
    }

    // Sort candidate loop headers innermost-first (descending `loop_depth`) so nested loops hoist cleanly.
    let mut headers: Vec<usize> = (1..nb)
        .filter(|&b| mf.blocks[b].loop_depth > 0 && !mf.blocks[b].is_cold)
        .collect();
    headers.sort_by(|&a, &b| mf.blocks[b].loop_depth.cmp(&mf.blocks[a].loop_depth).then(a.cmp(&b)));

    let mut live_in_gpr_opt: Option<Vec<u32>> = None;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum HoistKey {
        Imm(bool, u64),
        Global(GlobalKind),
    }

    for hdr in headers {
        let d = mf.blocks[hdr].loop_depth;
        let mut outside_pred: Option<usize> = None;
        let mut outside_cnt = 0usize;
        let mut has_backedge = false;
        for &p in &preds[hdr] {
            if mf.blocks[p].loop_depth < d {
                outside_pred = Some(p);
                outside_cnt += 1;
            } else {
                has_backedge = true;
            }
        }
        if outside_cnt != 1 || !has_backedge {
            continue;
        }
        let pre = outside_pred.unwrap();
        if pre == hdr || mf.blocks[pre].is_cold {
            continue;
        }
        // `pre` must have either `hdr` as its sole successor (1-succ preheader) OR `[hdr, other]` as a clean
        // 2-successor loop-entry guard (`cbz len, exit; // fallthrough/jump to hdr`) with no `Ret`/`TailCall`/`Trap`/`ParCopy`!
        let pre_other_succ: Option<usize> = if succs[pre].len() == 1 && succs[pre][0] == hdr {
            None
        } else if succs[pre].len() == 2 && succs[pre].contains(&hdr) {
            let other = if succs[pre][0] == hdr { succs[pre][1] } else { succs[pre][0] };
            if other == hdr || other >= nb {
                continue;
            }
            Some(other)
        } else {
            continue;
        };
        let pre_insts_ref = &mf.blocks[pre].insts;
        let pre_ok = !pre_insts_ref.iter().any(|i| {
            matches!(i, MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap | MInst::ParCopy(_))
        }) && if pre_other_succ.is_none() {
            !pre_insts_ref.iter().any(|i| matches!(i, MInst::BCond { .. } | MInst::Cbz { .. } | MInst::Tbz { .. }))
        } else {
            // Find the start of the trailing branch cluster (`BCond`/`Cbz`/`Tbz`/`Jump`) and verify no earlier branches!
            let mut br_start = pre_insts_ref.len();
            while br_start > 0
                && matches!(
                    pre_insts_ref[br_start - 1],
                    MInst::Jump(_) | MInst::BCond { .. } | MInst::Cbz { .. } | MInst::Tbz { .. }
                )
            {
                br_start -= 1;
            }
            br_start < pre_insts_ref.len()
                && !pre_insts_ref[..br_start]
                    .iter()
                    .any(|i| matches!(i, MInst::Jump(_) | MInst::BCond { .. } | MInst::Cbz { .. } | MInst::Tbz { .. }))
        };
        if !pre_ok {
            continue;
        }

        // Collect the loop body via BFS within `loop_depth >= d` (capped at 16 blocks).
        let mut loop_bbs = Vec::with_capacity(8);
        loop_bbs.push(hdr);
        let mut qi = 0;
        let mut too_big = false;
        while qi < loop_bbs.len() {
            let b = loop_bbs[qi];
            qi += 1;
            for &s in &succs[b] {
                if mf.blocks[s].loop_depth >= d && !loop_bbs.contains(&s) {
                    if loop_bbs.len() >= 16 {
                        too_big = true;
                        break;
                    }
                    loop_bbs.push(s);
                }
            }
            if too_big {
                break;
            }
        }
        if too_big {
            continue;
        }
        // Verify exact single-entry natural loop (`#3051 §2`):
        // - `pre` must NOT be inside `loop_bbs`,
        // - EVERY pred of `hdr` must be EITHER `pre` OR inside `loop_bbs` (rejecting sibling same-depth loops
        //   like a 4× unrolled main loop exiting straight into a scalar tail loop at `loop_depth == d`!),
        // - `hdr` must have at least one true backedge inside `loop_bbs`, and
        // - every other block `b in loop_bbs` must have ALL preds inside `loop_bbs`!
        let single_entry = !loop_bbs.contains(&pre)
            && preds[hdr].iter().all(|&p| p == pre || loop_bbs.contains(&p))
            && preds[hdr].iter().any(|&p| loop_bbs.contains(&p))
            && loop_bbs.iter().all(|&b| b == hdr || preds[b].iter().all(|p| loop_bbs.contains(p)));
        if !single_entry {
            continue;
        }
        let call_free = loop_bbs.iter().all(|&b| {
            !mf.blocks[b].insts.iter().any(|i| {
                matches!(
                    i,
                    MInst::Call { .. } | MInst::TailCall { .. } | MInst::TlsAddr { .. } | MInst::ParCopy(_)
                )
            })
        });
        if !call_free {
            continue;
        }

        // Compute exact forbidden GPR mask: live-in at `hdr` | touched anywhere in `loop_bbs` | live at any exit
        // | (for 2-succ guard preheaders) live at `other` or read by the trailing branch cluster of `pre`!
        let live_in_gpr = live_in_gpr_opt.get_or_insert_with(|| compute_live_in_gpr(mf));
        let mut forbid_gpr = live_in_gpr[hdr];
        let mut pre_insert_at = mf.blocks[pre].insts.len();
        while pre_insert_at > 0
            && matches!(
                mf.blocks[pre].insts[pre_insert_at - 1],
                MInst::Jump(_) | MInst::BCond { .. } | MInst::Cbz { .. } | MInst::Tbz { .. }
            )
        {
            pre_insert_at -= 1;
        }
        if let Some(other) = pre_other_succ {
            // Keep `cmp/tst + b.cc` adjacent for 1-uop macro-fusion when inserting into a 2-succ guard preheader!
            if pre_insert_at > 0
                && matches!(mf.blocks[pre].insts.get(pre_insert_at), Some(MInst::BCond { .. }))
                && matches!(
                    mf.blocks[pre].insts[pre_insert_at - 1],
                    MInst::CmpImm { .. }
                        | MInst::CmpReg { .. }
                        | MInst::TstImm { .. }
                        | MInst::TstReg { .. }
                        | MInst::AddSubImmFlags { .. }
                        | MInst::AddSubFlags { .. }
                        | MInst::AndsImm { .. }
                        | MInst::AndsReg { .. }
                )
            {
                pre_insert_at -= 1;
            }
            forbid_gpr |= live_in_gpr[other];
            for br in &mf.blocks[pre].insts[pre_insert_at..] {
                for_each_gpr_use(br, |r| {
                    if r < 31 {
                        forbid_gpr |= 1u32 << r;
                    }
                });
                for_each_phys_def(br, |r, is_gpr| {
                    if is_gpr && r < 31 {
                        forbid_gpr |= 1u32 << r;
                    }
                });
            }
        }
        for &b in &loop_bbs {
            for &s in &succs[b] {
                if !loop_bbs.contains(&s) {
                    forbid_gpr |= live_in_gpr[s];
                }
            }
            for inst in &mf.blocks[b].insts {
                if let MInst::Ret { ret_gpr_mask, .. } = *inst {
                    forbid_gpr |= ret_gpr_mask as u32;
                }
                for_each_gpr_use(inst, |r| {
                    if r < 31 {
                        forbid_gpr |= 1u32 << r;
                    }
                });
                for_each_phys_def(inst, |r, is_gpr| {
                    if is_gpr && r < 31 {
                        forbid_gpr |= 1u32 << r;
                    }
                });
                if inst_clobbers_scratch_gpr(inst, slot_offs) {
                    forbid_gpr |= (1u32 << 15) | (1u32 << 16) | (1u32 << 17);
                }
            }
        }

        // Strictly caller-saved non-scratch GPRs (`x0..=x14`, preferring `x9..=x14` first; NEVER `x15..=x30`).
        let mut avail = 0x7FFFu32 & !forbid_gpr;
        if avail == 0 {
            continue;
        }

        let mut hoisted: Vec<(HoistKey, u8)> = Vec::new();
        let mut to_insert: Vec<MInst> = Vec::new();
        // Pass 1: prioritize multi-word `MovImm` (`movz+movk*`) & non-GOT `GlobalAddr` (`adrp+add`).
        // Pass 2: hoist single-word non-zero `MovImm` (e.g. `mov x14, #100` in `nu_value_filter_sum`) into any
        // remaining free dead caller-saved GPRs!
        for pass_single in [false, true] {
            if avail == 0 && hoisted.is_empty() {
                break;
            }
            for &b in &loop_bbs {
                if mf.blocks[b].is_cold {
                    continue;
                }
                for inst in &mut mf.blocks[b].insts {
                    let cand = match *inst {
                        MInst::MovImm { dst, is64, val } => {
                            let norm = if is64 { val } else { val & 0xFFFF_FFFF };
                            let want = if pass_single {
                                norm != 0 && !is_multi_word_mov_imm(norm, is64)
                            } else {
                                is_multi_word_mov_imm(norm, is64)
                            };
                            if dst.is_phys() && dst.phys_num() < 29 && want {
                                Some((dst, HoistKey::Imm(is64, norm)))
                            } else {
                                None
                            }
                        }
                        MInst::GlobalAddr { dst, kind }
                            if !pass_single
                                && dst.is_phys()
                                && dst.phys_num() < 29
                                && !matches!(kind, GlobalKind::ExtDataGot(_)) =>
                        {
                            Some((dst, HoistKey::Global(kind)))
                        }
                        _ => None,
                    };
                    let Some((dst, key)) = cand else {
                        continue;
                    };
                    let max_hoist = if pass_single { 4 } else { 3 };
                    let r_free = if let Some(&(_, r)) = hoisted.iter().find(|&&(k, _)| k == key) {
                        r
                    } else if hoisted.len() < max_hoist && avail != 0 {
                        let hi = avail & 0x7E00; // prefer x9..=x14
                        let pick = if hi != 0 { hi } else { avail };
                        let r = pick.trailing_zeros() as u8;
                        avail &= !(1u32 << r);
                        let h_inst = match key {
                            HoistKey::Imm(is64, val) => MInst::MovImm { dst: VReg::phys(r), is64, val },
                            HoistKey::Global(kind) => MInst::GlobalAddr { dst: VReg::phys(r), kind },
                        };
                        to_insert.push(h_inst);
                        hoisted.push((key, r));
                        r
                    } else {
                        continue;
                    };
                    *inst = MInst::Mov { dst, src: VReg::phys(r_free), class: RegClass::Gpr };
                }
            }
        }

        if !to_insert.is_empty() {
            let pre_insts = &mut mf.blocks[pre].insts;
            pre_insts.splice(pre_insert_at..pre_insert_at, to_insert);
            // Update `live_in_gpr` for every block in `loop_bbs` with the newly live hoisted registers so any
            // enclosing outer loop respects them cleanly!
            let mut hoisted_mask = 0u32;
            for &(_, r) in &hoisted {
                hoisted_mask |= 1u32 << r;
            }
            for &b in &loop_bbs {
                live_in_gpr[b] |= hoisted_mask;
            }
        }
    }
}

/// FTLC #4: Thread-local reusable exit-state buffers for `peep_a64::run_with_opts_for_target`
/// (eliminates 8 large per-block `Vec` heap alloc/drops on every function!).
#[derive(Default)]
struct PeepPassScratch {
    exit_zero_gprs: Vec<u32>,
    exit_const_gprs: Vec<[Option<u64>; 31]>,
    exit_gpr_spill: Vec<[Option<(i32, MemSize)>; 31]>,
    exit_sp_cache: Vec<Vec<(i32, MemSize, VReg)>>,
    exit_spill_const: Vec<Vec<(i32, MemSize, u64)>>,
    exit_zext_bits: Vec<[u8; 31]>,
    exit_addr_cache: Vec<[Option<AddrCacheKey>; 29]>,
    exit_copy: Vec<[u8; 29]>,
    tail_falls_into: Vec<bool>,
    tail_remap: Vec<u32>,
    tail_hashes: Vec<u64>,
    tail_dirty: Vec<bool>,
    tail_seen: concorde_cpu::FxMap<u64, u32>,
}

impl PeepPassScratch {
    fn reset(&mut self, n_blocks: usize) {
        self.exit_zero_gprs.clear();
        self.exit_zero_gprs.resize(n_blocks, 0u32);
        self.exit_const_gprs.clear();
        self.exit_const_gprs.resize(n_blocks, [None; 31]);
        self.exit_gpr_spill.clear();
        self.exit_gpr_spill.resize(n_blocks, [None; 31]);
        for v in &mut self.exit_sp_cache {
            v.clear();
        }
        self.exit_sp_cache.resize_with(n_blocks, Vec::new);
        for v in &mut self.exit_spill_const {
            v.clear();
        }
        self.exit_spill_const.resize_with(n_blocks, Vec::new);
        self.exit_zext_bits.clear();
        self.exit_zext_bits.resize(n_blocks, [64u8; 31]);
        self.exit_addr_cache.clear();
        self.exit_addr_cache.resize(n_blocks, [None; 29]);
        self.exit_copy.clear();
        self.exit_copy.resize(n_blocks, [u8::MAX; 29]);
    }

    fn trim_huge(&mut self) {
        const CAP: usize = 8192;
        if self.exit_zero_gprs.capacity() > CAP {
            self.exit_zero_gprs.clear();
            self.exit_zero_gprs.shrink_to(0);
            self.exit_const_gprs.clear();
            self.exit_const_gprs.shrink_to(0);
            self.exit_gpr_spill.clear();
            self.exit_gpr_spill.shrink_to(0);
            self.exit_sp_cache.clear();
            self.exit_sp_cache.shrink_to(0);
            self.exit_spill_const.clear();
            self.exit_spill_const.shrink_to(0);
            self.exit_zext_bits.clear();
            self.exit_zext_bits.shrink_to(0);
            self.exit_addr_cache.clear();
            self.exit_addr_cache.shrink_to(0);
            self.exit_copy.clear();
            self.exit_copy.shrink_to(0);
            self.tail_falls_into = Vec::new();
            self.tail_remap = Vec::new();
            self.tail_hashes = Vec::new();
            self.tail_dirty = Vec::new();
            self.tail_seen = concorde_cpu::FxMap::default();
        }
    }
}

thread_local! {
    static PEEP_PASS_SCRATCH: RefCell<PeepPassScratch> = RefCell::new(PeepPassScratch::default());
}

pub fn run(mf: &mut MFunc) {
    run_with_opts_for_target(mf, true, true);
}

pub(crate) fn run_with_opts_for_target(mf: &mut MFunc, run_sched: bool, is_macos: bool) {
    PEEP_PASS_SCRATCH.with(|cell| {
        let mut local_fb: Option<PeepPassScratch> = None;
        let mut borrowed = cell.try_borrow_mut();
        let psc = match &mut borrowed {
            Ok(g) => &mut **g,
            Err(_) => local_fb.get_or_insert_with(PeepPassScratch::default),
        };
        run_with_opts_for_target_inner(mf, run_sched, is_macos, psc);
        psc.trim_huge();
    });
}

fn run_with_opts_for_target_inner(mf: &mut MFunc, run_sched: bool, is_macos: bool, psc: &mut PeepPassScratch) {
    let n_blocks = mf.blocks.len();
    let slot_offs = mf.slot_offs.clone();
    let has_loop = n_blocks >= 2 && mf.blocks.iter().any(|b| b.loop_depth > 0 && !b.is_cold);
    let has_cold = n_blocks >= 2 && mf.blocks.iter().any(|b| b.is_cold);
    // Wave 120: Hoist loop-invariant multi-word `MovImm` (`movz+movk*`) & non-GOT `GlobalAddr` (`adrp+add`)
    // out of call-free hot loops into their sole single-successor preheader in a provably dead caller-saved GPR
    // (`x0..=x14`), letting Pass 1/2 copy-prop collapse 4i -> 0i inside the loop body!
    if has_loop {
        hoist_loop_invariant_imms_a64(mf, &slot_offs);
    }
    let fwd_preds_p1 = if n_blocks > 1 {
        compute_forward_preds_a64(mf)
    } else {
        vec![ForwardPreds::EMPTY; n_blocks]
    };
    psc.reset(n_blocks);
    let exit_zero_gprs = &mut psc.exit_zero_gprs;
    let exit_const_gprs = &mut psc.exit_const_gprs;
    let exit_gpr_spill = &mut psc.exit_gpr_spill;
    let exit_sp_cache = &mut psc.exit_sp_cache;
    let exit_spill_const = &mut psc.exit_spill_const;
    let exit_zext_bits = &mut psc.exit_zext_bits;
    let exit_addr_cache = &mut psc.exit_addr_cache;

    // Pass 1 & 2 per block: delete Nop, self-moves, redundant extends, fuse sign-extending loads,
    // forward store-to-load, fuse `cmp #0; b.eq/ne` -> `cbz`/`cbnz`, and pair `ldp`/`stp` (incl. stack slots/spills!).
    let mut out: Vec<MInst> = Vec::new();
    let mut pass1_changed_cfg = false;
    let mut has_spill_store = false;
    let mut has_fpr_vec_mov = false;
    let mut has_vec_splat_f64 = false;
    let mut has_vec_bin = false;
    for bi in 0..n_blocks {
        let insts = &mut mf.blocks[bi].insts;

        // Pass 1: `xzr` zero-register folding, cross-block forward-DAG `LdrSpill`/`LdrSlot`/`StrSlot` caching,
        // `spill_const` constant spill forwarding, cleanups, extend fusion, and `cmp #0 + b.eq/ne -> cbz/cbnz`.
        let mut old = std::mem::take(insts);
        let n_old = old.len();
        let has_jump_table =
            n_old >= 3 && matches!(old.last(), Some(MInst::Trap)) && matches!(old[n_old - 2], MInst::Jump(_));
        out.clear();
        if out.capacity() < n_old {
            out.reserve(n_old - out.capacity());
        }
        let fp = fwd_preds_p1[bi];
        let (mut zero_gprs, mut const_gprs, mut gpr_spill, mut sp_cache, mut spill_const) = if fp.len == 1 {
            let p = fp.preds[0] as usize;
            (
                exit_zero_gprs[p],
                exit_const_gprs[p],
                exit_gpr_spill[p],
                exit_sp_cache[p].clone(),
                exit_spill_const[p].clone(),
            )
        } else if fp.len > 1 {
            let p0 = fp.preds[0] as usize;
            let mut zg = exit_zero_gprs[p0];
            let mut cg = exit_const_gprs[p0];
            let mut gs = exit_gpr_spill[p0];
            let mut sc = exit_sp_cache[p0].clone();
            let mut spc = exit_spill_const[p0].clone();
            for k in 1..fp.len as usize {
                let pk = fp.preds[k] as usize;
                zg &= exit_zero_gprs[pk];
                for r in 0..31 {
                    if cg[r] != exit_const_gprs[pk][r] {
                        cg[r] = None;
                    }
                    if gs[r] != exit_gpr_spill[pk][r] {
                        gs[r] = None;
                    }
                }
                let other_sc = &exit_sp_cache[pk];
                sc.retain(|entry| other_sc.contains(entry));
                let other_spc = &exit_spill_const[pk];
                spc.retain(|entry| other_spc.contains(entry));
            }
            (zg, cg, gs, sc, spc)
        } else {
            (0u32, [None; 31], [None; 31], Vec::new(), Vec::new())
        };
        let mut fpr_spill: [Option<(i32, MemSize)>; 32] = [None; 32];
        let mut const_nzcv: Option<ConstNzcv> = None;

        for idx in 0..n_old {
            let mut inst = std::mem::replace(&mut old[idx], MInst::Nop);
            match inst {
                MInst::StrSpill { .. } => has_spill_store = true,
                MInst::Mov { class: RegClass::Vec | RegClass::Fpr, .. } => has_fpr_vec_mov = true,
                MInst::VecSplat { .. } | MInst::VecInsert { .. } => {
                    has_fpr_vec_mov = true;
                    has_vec_splat_f64 = true;
                }
                MInst::VecBin { .. } => has_vec_bin = true,
                _ => {}
            }
            fold_zero_operands(&mut inst, zero_gprs);
            if !preserves_nzcv_a64(&inst)
                && !matches!(
                    inst,
                    MInst::CmpImm { .. } | MInst::CmpReg { .. } | MInst::TstImm { .. } | MInst::TstReg { .. }
                )
            {
                const_nzcv = None;
            }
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
                // Wave 123 (#3414): General zero-operand `AluShift` folding (`xzr` on either/both sides) — collapses
                // `foldhash`'s 6-insn zero-`orr` cascade & `i128` zero-half ops while propagating `zero_gprs`/`const_gprs`!
                MInst::AluShift { dst, is64, op, lhs, rhs, shift, amt }
                    if dst.is_phys()
                        && dst.phys_num() < 31
                        && (lhs == PHYS_XZR || rhs == PHYS_XZR)
                        && (rhs == PHYS_XZR
                            || matches!(op, AluOp::And | AluOp::Bic)
                            || (amt == 0 && matches!(op, AluOp::Add | AluOp::Sub | AluOp::Orr | AluOp::Eor | AluOp::Orn | AluOp::Eon))
                            || (amt > 0 && shift != ShiftKind::Ror && matches!(op, AluOp::Add | AluOp::Orr | AluOp::Eor))) =>
                {
                    let rep: Option<MInst> = if (lhs == PHYS_XZR && rhs == PHYS_XZR && matches!(op, AluOp::Add | AluOp::Sub | AluOp::Orr | AluOp::Eor | AluOp::And | AluOp::Bic))
                        || (op == AluOp::And && (lhs == PHYS_XZR || rhs == PHYS_XZR))
                        || (op == AluOp::Bic && lhs == PHYS_XZR)
                    {
                        if const_gprs[dst.phys_num() as usize] == Some(0) {
                            None
                        } else {
                            Some(MInst::MovImm { dst, is64, val: 0 })
                        }
                    } else if lhs == PHYS_XZR && rhs == PHYS_XZR && matches!(op, AluOp::Orn | AluOp::Eon) {
                        let all_ones = if is64 { u64::MAX } else { 0xFFFF_FFFF };
                        if const_gprs[dst.phys_num() as usize] == Some(all_ones) {
                            None
                        } else {
                            Some(MInst::MovImm { dst, is64, val: all_ones })
                        }
                    } else if rhs == PHYS_XZR && matches!(op, AluOp::Add | AluOp::Sub | AluOp::Orr | AluOp::Eor | AluOp::Bic) {
                        if is64 {
                            (dst != lhs).then_some(MInst::Mov { dst, src: lhs, class: RegClass::Gpr })
                        } else {
                            Some(MInst::AluShift {
                                dst,
                                is64: false,
                                op: AluOp::Orr,
                                lhs: PHYS_XZR,
                                rhs: lhs,
                                shift: ShiftKind::Lsl,
                                amt: 0,
                            })
                        }
                    } else if lhs == PHYS_XZR && amt == 0 && matches!(op, AluOp::Add | AluOp::Orr | AluOp::Eor) {
                        if is64 {
                            (dst != rhs).then_some(MInst::Mov { dst, src: rhs, class: RegClass::Gpr })
                        } else {
                            Some(MInst::AluShift {
                                dst,
                                is64: false,
                                op: AluOp::Orr,
                                lhs: PHYS_XZR,
                                rhs,
                                shift: ShiftKind::Lsl,
                                amt: 0,
                            })
                        }
                    } else if lhs == PHYS_XZR && amt == 0 && op == AluOp::Sub {
                        Some(MInst::IntUn { dst, is64, op: IntUnOp::Neg, src: rhs, bswap_16: false })
                    } else if lhs == PHYS_XZR && amt == 0 && matches!(op, AluOp::Orn | AluOp::Eon) {
                        Some(MInst::IntUn { dst, is64, op: IntUnOp::Not, src: rhs, bswap_16: false })
                    } else if lhs == PHYS_XZR && amt > 0 && shift != ShiftKind::Ror && matches!(op, AluOp::Add | AluOp::Orr | AluOp::Eor) {
                        let kind = match shift {
                            ShiftKind::Lsl => 0,
                            ShiftKind::Lsr => 1,
                            ShiftKind::Asr => 2,
                            ShiftKind::Ror => unreachable!(),
                        };
                        Some(MInst::ShiftImm { dst, is64, kind, lhs: rhs, amt })
                    } else {
                        Some(MInst::AluShift { dst, is64, op, lhs, rhs, shift, amt })
                    };
                    if let Some(emitted) = rep {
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
                    continue;
                }
                // Wave 124: Fold `movn r, #0; eor dst, x, r` (32-bit `0xFFFF_FFFF` or 64-bit `u64::MAX`) -> 1-insn `mvn` (`IntUn::Not`)!
                MInst::AluShift { dst, is64, op: AluOp::Eor, lhs, rhs, shift: ShiftKind::Lsl, amt: 0 }
                    if {
                        let all_ones = if is64 { u64::MAX } else { 0xFFFF_FFFF };
                        const_gpr_val(rhs, &const_gprs) == Some(all_ones)
                            || const_gpr_val(lhs, &const_gprs) == Some(all_ones)
                    } =>
                {
                    let all_ones = if is64 { u64::MAX } else { 0xFFFF_FFFF };
                    let src = if const_gpr_val(rhs, &const_gprs) == Some(all_ones) { lhs } else { rhs };
                    let rep = MInst::IntUn { dst, is64, op: crate::ir::IntUnOp::Not, src, bswap_16: false };
                    update_block_state(
                        &rep,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(rep);
                    continue;
                }
                // Wave 124+: Constant-fold `IntUn` (`Neg`/`Not`/`Clz`/`Rbit`/`Bswap`) on known-constant GPR into
                // single-word `MovImm` (eliminates `mov x10, #1; neg x15, x10` -> `movn x15, #0` on every `Arc::drop`!).
                MInst::IntUn { dst, is64, op, src, bswap_16 } => {
                    let folded = const_gpr_val(src, &const_gprs).and_then(|cv| {
                        let mask = if is64 { u64::MAX } else { 0xFFFF_FFFF };
                        let v = cv & mask;
                        let val = match op {
                            IntUnOp::Neg => 0u64.wrapping_sub(v) & mask,
                            IntUnOp::Not => (!v) & mask,
                            IntUnOp::Clz => if is64 { v.leading_zeros() as u64 } else { (v as u32).leading_zeros() as u64 },
                            IntUnOp::Rbit => if is64 { v.reverse_bits() } else { (v as u32).reverse_bits() as u64 },
                            IntUnOp::Bswap => {
                                if bswap_16 {
                                    let lo16 = (v as u16).swap_bytes() as u32;
                                    let hi16 = ((v >> 16) as u16).swap_bytes() as u32;
                                    ((hi16 << 16) | lo16) as u64
                                } else if is64 {
                                    v.swap_bytes()
                                } else {
                                    (v as u32).swap_bytes() as u64
                                }
                            }
                            IntUnOp::Popcnt => return None,
                        };
                        let eff_is64 = if bswap_16 { false } else { is64 };
                        (!is_multi_word_mov_imm(val, eff_is64)).then_some((eff_is64, val))
                    });
                    let rep = if let Some((eff_is64, val)) = folded {
                        MInst::MovImm { dst, is64: eff_is64, val }
                    } else {
                        MInst::IntUn { dst, is64, op, src, bswap_16 }
                    };
                    update_block_state(
                        &rep,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(rep);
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
                        let mut sp_fix: Option<(i32, VReg)> = None;
                        let fused_ldr = match out.last_mut() {
                            Some(MInst::LdrImm { dst: d, size, base, off }) if *d == dst && *size == from_sz => {
                                *size = to_sz;
                                if *base == PHYS_SP {
                                    sp_fix = Some((*off, *d));
                                }
                                true
                            }
                            Some(MInst::LdrReg { dst: d, size, .. }) if *d == dst && *size == from_sz => {
                                *size = to_sz;
                                true
                            }
                            Some(MInst::LdrSlot { dst: d, size, slot, off }) if *d == dst && *size == from_sz => {
                                *size = to_sz;
                                sp_fix = Some((slot_offs[slot.index()] as i32 + *off, *d));
                                true
                            }
                            _ => false,
                        };
                        if fused_ldr {
                            if let Some((sp_off, d)) = sp_fix {
                                sp_cache.retain(|&(o, s, reg)| !(o == sp_off && s == from_sz && reg == d));
                                sp_cache_insert_exact(&mut sp_cache, sp_off, to_sz, d);
                            }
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
                    if is_gpr
                        && let Some(cv) = spill_const_lookup(&spill_const, off, size)
                    {
                        let is64 = matches!(size, MemSize::U64 | MemSize::S32);
                        if cv == 0 {
                            let mv = MInst::Mov { dst, src: PHYS_XZR, class: RegClass::Gpr };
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
                            continue;
                        } else if !is_multi_word_mov_imm(cv, is64) {
                            let mi = MInst::MovImm { dst, is64, val: cv };
                            update_block_state(
                                &mi,
                                &slot_offs,
                                &mut zero_gprs,
                                &mut const_gprs,
                                &mut gpr_spill,
                                &mut fpr_spill,
                                &mut sp_cache,
                            );
                            out.push(mi);
                            continue;
                        }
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
                MInst::StrSpill { src, size, off } => {
                    spill_const_kill_range(&mut spill_const, off, mem_size_bytes(size));
                    if size.class() == RegClass::Gpr
                        && let Some(cv) = const_gpr_val(src, &const_gprs)
                    {
                        spill_const_insert(&mut spill_const, off, size, cv & mem_size_mask(size));
                    }
                    let st = MInst::StrSpill { src, size, off };
                    update_block_state(
                        &st,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(st);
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
                    if nzcv_dead_after(&old, idx) {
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
                MInst::CmpImm { is64, is_cmn, lhs, imm12 } => {
                    if let Some(lv) = const_gpr_val(lhs, &const_gprs) {
                        const_nzcv = Some(ConstNzcv::from_add_sub(is64, !is_cmn, lv, imm12 as u64));
                        out.push(MInst::CmpImm { is64, is_cmn, lhs, imm12 });
                        continue;
                    }
                    const_nzcv = None;
                    let cmp_inst = MInst::CmpImm { is64, is_cmn, lhs, imm12 };
                    if !try_fuse_sub_cmp(&mut out, &cmp_inst, &slot_offs) {
                        out.push(cmp_inst);
                    }
                    continue;
                }
                MInst::CmpReg { is64, lhs, rhs, shift, amt } => {
                    if let (Some(lv), Some(rv)) = (const_gpr_val(lhs, &const_gprs), const_gpr_val(rhs, &const_gprs))
                        && let Some(rv2) = match shift {
                            ShiftKind::Lsl => Some(if is64 { rv.wrapping_shl(amt as u32) } else { (rv as u32).wrapping_shl(amt as u32) as u64 }),
                            ShiftKind::Lsr => Some(if is64 { rv.wrapping_shr(amt as u32) } else { (rv as u32).wrapping_shr(amt as u32) as u64 }),
                            ShiftKind::Asr => Some(if is64 { ((rv as i64).wrapping_shr(amt as u32)) as u64 } else { ((rv as i32).wrapping_shr(amt as u32)) as u32 as u64 }),
                            ShiftKind::Ror => None,
                        }
                    {
                        const_nzcv = Some(ConstNzcv::from_add_sub(is64, true, lv, rv2));
                        out.push(MInst::CmpReg { is64, lhs, rhs, shift, amt });
                        continue;
                    }
                    const_nzcv = None;
                    let cmp_inst = MInst::CmpReg { is64, lhs, rhs, shift, amt };
                    if !try_fuse_sub_cmp(&mut out, &cmp_inst, &slot_offs) {
                        out.push(cmp_inst);
                    }
                    continue;
                }
                MInst::TstImm { is64, lhs, enc } => {
                    const_nzcv = const_gpr_val(lhs, &const_gprs)
                        .zip(decode_logical_imm_a64(is64, enc))
                        .map(|(lv, mask)| ConstNzcv::from_and(is64, lv & mask));
                    out.push(MInst::TstImm { is64, lhs, enc });
                    continue;
                }
                MInst::TstReg { is64, lhs, rhs, shift, amt } => {
                    const_nzcv = if shift == ShiftKind::Lsl && amt == 0 {
                        const_gpr_val(lhs, &const_gprs)
                            .zip(const_gpr_val(rhs, &const_gprs))
                            .map(|(lv, rv)| ConstNzcv::from_and(is64, lv & rv))
                    } else {
                        None
                    };
                    out.push(MInst::TstReg { is64, lhs, rhs, shift, amt });
                    continue;
                }
                // Fold `BCond` when preceding `CmpImm`/`CmpReg`/`TstImm`/`TstReg` had constant operands!
                MInst::BCond { cond, target } if !has_jump_table && let Some(nzcv) = const_nzcv => {
                    pass1_changed_cfg = true;
                    let taken = nzcv.eval(cond);
                    if nzcv_dead_after(&old, idx) {
                        remove_dead_const_cmp(&mut out);
                        const_nzcv = None;
                    }
                    if !taken {
                        continue;
                    }
                    out.push(MInst::Jump(target));
                    break;
                }
                // Fold `Cset` when preceding `CmpImm`/`CmpReg`/`TstImm`/`TstReg` had constant operands!
                MInst::Cset { dst, cond } if let Some(nzcv) = const_nzcv => {
                    let bit = u64::from(nzcv.eval(cond));
                    if nzcv_dead_after(&old, idx) {
                        remove_dead_const_cmp(&mut out);
                        const_nzcv = None;
                    }
                    let rep = MInst::MovImm { dst, is64: false, val: bit };
                    update_block_state(
                        &rep,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(rep);
                    continue;
                }
                // Fold `CSel` cascade (`serde_json` `format_escaped_str_contents`!) when NZCV is known constant!
                MInst::CSel { dst, is64, op, cond, tval, fval } if let Some(nzcv) = const_nzcv => {
                    let take_t = nzcv.eval(cond);
                    let mask = if is64 { u64::MAX } else { 0xFFFF_FFFF };
                    let rep = if take_t {
                        if let Some(cv) = const_gpr_val(tval, &const_gprs)
                            && !is_multi_word_mov_imm(cv & mask, is64)
                        {
                            MInst::MovImm { dst, is64, val: cv & mask }
                        } else if is64 {
                            MInst::Mov { dst, src: tval, class: RegClass::Gpr }
                        } else {
                            MInst::AluShift {
                                dst,
                                is64: false,
                                op: AluOp::Orr,
                                lhs: PHYS_XZR,
                                rhs: tval,
                                shift: ShiftKind::Lsl,
                                amt: 0,
                            }
                        }
                    } else if let Some(cv) = const_gpr_val(fval, &const_gprs)
                        && {
                            let v = cv & mask;
                            let res = match op {
                                CsOp::Csel => v,
                                CsOp::Csinc => v.wrapping_add(1) & mask,
                                CsOp::Csinv => (!v) & mask,
                                CsOp::Csneg => 0u64.wrapping_sub(v) & mask,
                            };
                            !is_multi_word_mov_imm(res, is64)
                        }
                    {
                        let v = cv & mask;
                        let res = match op {
                            CsOp::Csel => v,
                            CsOp::Csinc => v.wrapping_add(1) & mask,
                            CsOp::Csinv => (!v) & mask,
                            CsOp::Csneg => 0u64.wrapping_sub(v) & mask,
                        };
                        MInst::MovImm { dst, is64, val: res }
                    } else {
                        match op {
                            CsOp::Csel => {
                                if is64 {
                                    MInst::Mov { dst, src: fval, class: RegClass::Gpr }
                                } else {
                                    MInst::AluShift {
                                        dst,
                                        is64: false,
                                        op: AluOp::Orr,
                                        lhs: PHYS_XZR,
                                        rhs: fval,
                                        shift: ShiftKind::Lsl,
                                        amt: 0,
                                    }
                                }
                            }
                            CsOp::Csinc => {
                                if fval == PHYS_XZR {
                                    MInst::MovImm { dst, is64, val: 1 }
                                } else {
                                    MInst::AddSubImm { dst, is64, is_sub: false, lhs: fval, imm12: 1, shift12: false }
                                }
                            }
                            CsOp::Csinv => {
                                if fval == PHYS_XZR {
                                    MInst::MovImm { dst, is64, val: mask }
                                } else {
                                    MInst::IntUn { dst, is64, op: IntUnOp::Not, src: fval, bswap_16: false }
                                }
                            }
                            CsOp::Csneg => {
                                if fval == PHYS_XZR {
                                    MInst::MovImm { dst, is64, val: 0 }
                                } else {
                                    MInst::IntUn { dst, is64, op: IntUnOp::Neg, src: fval, bswap_16: false }
                                }
                            }
                        }
                    };
                    if nzcv_dead_after(&old, idx) {
                        remove_dead_const_cmp(&mut out);
                        const_nzcv = None;
                    }
                    if let MInst::Mov { dst: md, src: ms, .. } = rep
                        && md == ms
                    {
                        continue;
                    }
                    update_block_state(
                        &rep,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(rep);
                    continue;
                }
                // Fuse single-bit `TstImm(is64, lhs, 1 << k) + [flag-preserving] + BCond(Eq/Ne, target)` -> `Tbz`/`Tbnz`
                // whenever NZCV flags are dead after `BCond` (saves 1 insn + zero flag clobber on every tag/bit check!).
                MInst::BCond { cond, target }
                    if matches!(cond, Cond::Eq | Cond::Ne)
                        && nzcv_dead_after(&old, idx)
                        && try_fuse_tst_imm_bcond(&mut out, cond, target) => {}
                // Fuse `CmpImm(#0) + BCond(Lt|Ge|Mi|Pl)` (when NZCV is dead!) -> single sign-bit `Tbnz`/`Tbz` (#63/#31)!
                MInst::BCond { cond, target }
                    if matches!(cond, Cond::Lt | Cond::Ge | Cond::Mi | Cond::Pl)
                        && nzcv_dead_after(&old, idx)
                        && let Some(&MInst::CmpImm { is64, lhs, imm12: 0, is_cmn: false }) = out.last()
                        && lhs.is_phys()
                        && lhs.phys_num() < 31 =>
                {
                    out.pop();
                    out.push(MInst::Tbz {
                        reg: lhs,
                        bit: if is64 { 63 } else { 31 },
                        nonzero: matches!(cond, Cond::Lt | Cond::Mi),
                        target,
                    });
                }
                // Fuse `AluShift(Add/Sub, amt=0) + CmpImm(#0) + BCond(Eq/Ne)` -> `AddSubFlags(adds/subs) + BCond`
                // (1 macro-fused uop on Apple Silicon!), or `CmpImm(#0) + BCond(Eq/Ne)` -> `Cbz`/`Cbnz` whenever
                // NZCV is dead after `BCond`!
                MInst::BCond { cond, target }
                    if matches!(cond, Cond::Eq | Cond::Ne)
                        && nzcv_dead_after(&old, idx)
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
                    } else if let Some(&MInst::AluShift {
                        dst,
                        is64: a64,
                        op: aop @ (AluOp::And | AluOp::Bic),
                        lhs: al,
                        rhs: ar,
                        shift,
                        amt,
                    }) = out.last()
                        && dst == lhs
                        && a64 == is64
                        && dst.is_phys()
                        && dst.phys_num() < 31
                    {
                        out.pop();
                        out.push(MInst::AndsReg {
                            dst,
                            is64,
                            is_bic: aop == AluOp::Bic,
                            lhs: al,
                            rhs: ar,
                            shift,
                            amt,
                        });
                        out.push(MInst::BCond { cond, target });
                    } else if let Some(&MInst::LogicImm { dst, is64: a64, op: AluOp::And, lhs: al, enc }) = out.last()
                        && dst == lhs
                        && a64 == is64
                        && dst.is_phys()
                        && dst.phys_num() < 31
                        && decode_single_bit_logical_imm(is64, enc).is_none()
                    {
                        out.pop();
                        out.push(MInst::AndsImm { dst, is64, lhs: al, enc });
                        out.push(MInst::BCond { cond, target });
                    } else {
                        out.push(MInst::Cbz { reg: lhs, is64, nonzero: cond == Cond::Ne, target });
                    }
                }
                // Collapse idempotent/negated `Cset(b, orig); CmpImm(b, #0); CSel/CSInc(d, ...)` ->
                // direct `Cset` (dropping `CmpImm` + `CSel/CSInc`, unlocking `Cset + Cbz -> BCond`, `#2246` B.1 6i -> 1i!).
                MInst::CSel { dst, is64, op, cond, tval, fval }
                    if nzcv_dead_after(&old, idx)
                        && out.len() >= 2
                        && let MInst::CmpImm { is_cmn: false, lhs, imm12: 0, .. } = out[out.len() - 1]
                        && let MInst::Cset { dst: b, cond: orig_cond } = out[out.len() - 2]
                        && lhs == b
                        && ((op == CsOp::Csinc && cond == Cond::Eq && (tval == b || tval == PHYS_XZR) && fval == PHYS_XZR)
                            || (op == CsOp::Csel
                                && ((cond == Cond::Ne && tval == b && fval == PHYS_XZR)
                                    || (cond == Cond::Eq && tval == PHYS_XZR && fval == b)))
                            || (op == CsOp::Csinc
                                && cond == Cond::Ne
                                && tval == PHYS_XZR
                                && (fval == b || fval == PHYS_XZR))) =>
                {
                    let _ = is64;
                    let inverted = op == CsOp::Csinc && cond == Cond::Ne;
                    out.pop(); // drop `CmpImm(b, #0)` (restoring pre-`Cset(b)` NZCV!)
                    if !inverted {
                        if dst == b {
                            continue;
                        }
                        let mv = MInst::Mov { dst, src: b, class: RegClass::Gpr };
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
                    } else {
                        if dst == b {
                            out.pop(); // drop overwritten `Cset(b, orig_cond)`
                        }
                        let cs = MInst::Cset { dst, cond: orig_cond.invert() };
                        update_block_state(
                            &cs,
                            &slot_offs,
                            &mut zero_gprs,
                            &mut const_gprs,
                            &mut gpr_spill,
                            &mut fpr_spill,
                            &mut sp_cache,
                        );
                        out.push(cs);
                    }
                    continue;
                }
                // Collapse double-negated `Cset(b, orig); CmpImm(b, #0); Cset(d, Eq|Ne)` -> single `Cset(d, cond')`!
                MInst::Cset { dst, cond: c2 @ (Cond::Eq | Cond::Ne) }
                    if nzcv_dead_after(&old, idx)
                        && out.len() >= 2
                        && let MInst::CmpImm { is_cmn: false, lhs, imm12: 0, .. } = out[out.len() - 1]
                        && let MInst::Cset { dst: b, cond: orig_cond } = out[out.len() - 2]
                        && lhs == b =>
                {
                    out.pop(); // drop `CmpImm(b, #0)` (original NZCV flags from before `Cset(b)` are intact!)
                    if dst == b {
                        out.pop(); // drop overwritten `Cset(b, orig_cond)`
                    }
                    let cs = MInst::Cset { dst, cond: if c2 == Cond::Eq { orig_cond.invert() } else { orig_cond } };
                    update_block_state(
                        &cs,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(cs);
                    continue;
                }
                // Collapse `Cset(b, orig); LogicImm(Eor, lhs=b, #1)` -> `Cset(dst, orig.invert())`
                // (e.g. `cmp w9, #0; cset w9, eq; eor w9, w9, #1; cbz w9` -> 1-insn `cbz w9` across `tracing::span!`!).
                MInst::LogicImm { dst, is64, op: AluOp::Eor, lhs, enc }
                    if ((!is64 && enc == 0x0000) || (is64 && enc == 0x1000))
                        && let Some(&MInst::Cset { dst: b, cond: orig_cond }) = out.last()
                        && lhs == b =>
                {
                    if dst == b {
                        out.pop();
                    }
                    let cs = MInst::Cset { dst, cond: orig_cond.invert() };
                    update_block_state(
                        &cs,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(cs);
                    continue;
                }
                // Fold post-RA `CSel`: identical arms (`tval == fval -> Mov`), known `1`/`-1` -> `Csinc`/`Csinv(..., xzr)`,
                // preceding out-of-place `AddSubImm(+1)` / `IntUn(Not|Neg)` (`t != x`) -> `Csinc`/`Csinv`/`Csneg`,
                // and `AddSubImm`/`AluShift(Add|Sub) + CmpImm(#0) + CSel(Eq|Ne|Mi|Pl)` -> `AddSub*Flags + CSel`!
                MInst::CSel { dst, is64, op, cond, tval, fval } => {
                    if matches!(cond, Cond::Eq | Cond::Ne | Cond::Mi | Cond::Pl)
                        && nzcv_dead_after(&old, idx)
                        && out.len() >= 2
                        && let Some(&MInst::CmpImm { is64: c64, lhs: clhs, imm12: 0, is_cmn: false }) = out.last()
                    {
                        match out[out.len() - 2] {
                            MInst::AluShift { dst: ad, is64: a64, op: aop @ (AluOp::Add | AluOp::Sub), lhs: al, rhs: ar, amt: 0, .. }
                                if ad == clhs && a64 == c64 =>
                            {
                                out.pop();
                                let last = out.len() - 1;
                                out[last] = MInst::AddSubFlags { dst: ad, is64: c64, is_sub: aop == AluOp::Sub, lhs: al, rhs: ar };
                            }
                            MInst::AddSubImm { dst: ad, is64: a64, is_sub, lhs: al, imm12, shift12 }
                                if ad == clhs
                                    && a64 == c64
                                    && ad.is_phys()
                                    && ad.phys_num() < 31
                                    && al.is_phys()
                                    && al.phys_num() < 31 =>
                            {
                                out.pop();
                                let last = out.len() - 1;
                                out[last] = MInst::AddSubImmFlags { dst: ad, is64: c64, is_sub, lhs: al, imm12, shift12 };
                            }
                            MInst::AluShift {
                                dst: ad,
                                is64: a64,
                                op: aop @ (AluOp::And | AluOp::Bic),
                                lhs: al,
                                rhs: ar,
                                shift,
                                amt,
                            } if ad == clhs && a64 == c64 && ad.is_phys() && ad.phys_num() < 31 => {
                                out.pop();
                                let last = out.len() - 1;
                                out[last] = MInst::AndsReg {
                                    dst: ad,
                                    is64: c64,
                                    is_bic: aop == AluOp::Bic,
                                    lhs: al,
                                    rhs: ar,
                                    shift,
                                    amt,
                                };
                            }
                            MInst::LogicImm { dst: ad, is64: a64, op: AluOp::And, lhs: al, enc }
                                if ad == clhs && a64 == c64 && ad.is_phys() && ad.phys_num() < 31 =>
                            {
                                out.pop();
                                let last = out.len() - 1;
                                out[last] = MInst::AndsImm { dst: ad, is64: c64, lhs: al, enc };
                            }
                            _ => {}
                        }
                    }
                    let mask = if is64 { u64::MAX } else { 0xFFFF_FFFF };
                    let const_op = |r: VReg| -> Option<crate::isel::CsOp> {
                        if r.is_phys() && r.phys_num() < 31 {
                            let c = const_gprs[r.phys_num() as usize]? & mask;
                            if c == 1 {
                                return Some(crate::isel::CsOp::Csinc);
                            }
                            if c == mask {
                                return Some(crate::isel::CsOp::Csinv);
                            }
                        }
                        None
                    };
                    let rewritten = if op == crate::isel::CsOp::Csel && tval == fval {
                        if is64 {
                            MInst::Mov { dst, src: tval, class: RegClass::Gpr }
                        } else {
                            MInst::AluShift {
                                dst,
                                is64: false,
                                op: AluOp::Orr,
                                lhs: PHYS_XZR,
                                rhs: tval,
                                shift: ShiftKind::Lsl,
                                amt: 0,
                            }
                        }
                    } else if op == crate::isel::CsOp::Csel && let Some(new_op) = const_op(fval) {
                        MInst::CSel { dst, is64, op: new_op, cond, tval, fval: PHYS_XZR }
                    } else if op == crate::isel::CsOp::Csel && let Some(new_op) = const_op(tval) {
                        MInst::CSel { dst, is64, op: new_op, cond: cond.invert(), tval: fval, fval: PHYS_XZR }
                    } else if op == crate::isel::CsOp::Csel {
                        let mut found_arm: Option<(crate::isel::CsOp, bool, VReg)> = None;
                        let mut written = 0u32;
                        let lo = out.len().saturating_sub(4);
                        for k in (lo..out.len()).rev() {
                            let prod = match out[k] {
                                MInst::AddSubImm { dst: t, is64: p64, is_sub: false, lhs: x, imm12: 1, shift12: false }
                                    if p64 == is64 =>
                                {
                                    Some((t, x, crate::isel::CsOp::Csinc))
                                }
                                MInst::IntUn { dst: t, is64: p64, op: IntUnOp::Not, src: x, .. } if p64 == is64 => {
                                    Some((t, x, crate::isel::CsOp::Csinv))
                                }
                                MInst::IntUn { dst: t, is64: p64, op: IntUnOp::Neg, src: x, .. } if p64 == is64 => {
                                    Some((t, x, crate::isel::CsOp::Csneg))
                                }
                                _ => None,
                            };
                            if let Some((t, x, new_op)) = prod
                                && t != x
                                && t.is_phys()
                                && t.phys_num() < 31
                                && x.is_phys()
                                && x.phys_num() < 31
                                && (written & ((1u32 << t.phys_num()) | (1u32 << x.phys_num()))) == 0
                            {
                                if t == fval {
                                    found_arm = Some((new_op, false, x));
                                    break;
                                } else if t == tval {
                                    found_arm = Some((new_op, true, x));
                                    break;
                                }
                            }
                            if matches!(out[k], MInst::Call { .. } | MInst::TlsAddr { .. } | MInst::ParCopy(_)) {
                                break;
                            }
                            for_each_phys_def(&out[k], |r, is_gpr| {
                                if is_gpr && r < 31 {
                                    written |= 1u32 << r;
                                }
                            });
                            if inst_clobbers_scratch_gpr(&out[k], &slot_offs) {
                                written |= (1u32 << 15) | (1u32 << 16) | (1u32 << 17);
                            }
                        }
                        match found_arm {
                            Some((new_op, false, x)) => {
                                MInst::CSel { dst, is64, op: new_op, cond, tval, fval: x }
                            }
                            Some((new_op, true, x)) => {
                                MInst::CSel { dst, is64, op: new_op, cond: cond.invert(), tval: fval, fval: x }
                            }
                            None => MInst::CSel { dst, is64, op, cond, tval, fval },
                        }
                    } else {
                        MInst::CSel { dst, is64, op, cond, tval, fval }
                    };
                    if let MInst::Mov { dst: md, src: ms, .. } = rewritten
                        && md == ms
                    {
                        continue;
                    }
                    update_block_state(
                        &rewritten,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(rewritten);
                }
                // Fuse `AddSubImm`/`AluShift(Add|Sub) + CmpImm(#0) + Cset(Eq|Ne|Mi|Pl)` -> `AddSub*Flags + Cset`!
                MInst::Cset { dst, cond }
                    if matches!(cond, Cond::Eq | Cond::Ne | Cond::Mi | Cond::Pl)
                        && nzcv_dead_after(&old, idx)
                        && out.len() >= 2
                        && let Some(&MInst::CmpImm { is64: c64, lhs: clhs, imm12: 0, is_cmn: false }) = out.last() =>
                {
                    match out[out.len() - 2] {
                        MInst::AluShift { dst: ad, is64: a64, op: aop @ (AluOp::Add | AluOp::Sub), lhs: al, rhs: ar, amt: 0, .. }
                            if ad == clhs && a64 == c64 =>
                        {
                            out.pop();
                            let last = out.len() - 1;
                            out[last] = MInst::AddSubFlags { dst: ad, is64: c64, is_sub: aop == AluOp::Sub, lhs: al, rhs: ar };
                        }
                        MInst::AddSubImm { dst: ad, is64: a64, is_sub, lhs: al, imm12, shift12 }
                            if ad == clhs
                                && a64 == c64
                                && ad.is_phys()
                                && ad.phys_num() < 31
                                && al.is_phys()
                                && al.phys_num() < 31 =>
                        {
                            out.pop();
                            let last = out.len() - 1;
                            out[last] = MInst::AddSubImmFlags { dst: ad, is64: c64, is_sub, lhs: al, imm12, shift12 };
                        }
                        MInst::AluShift {
                            dst: ad,
                            is64: a64,
                            op: aop @ (AluOp::And | AluOp::Bic),
                            lhs: al,
                            rhs: ar,
                            shift,
                            amt,
                        } if ad == clhs && a64 == c64 && ad.is_phys() && ad.phys_num() < 31 => {
                            out.pop();
                            let last = out.len() - 1;
                            out[last] = MInst::AndsReg {
                                dst: ad,
                                is64: c64,
                                is_bic: aop == AluOp::Bic,
                                lhs: al,
                                rhs: ar,
                                shift,
                                amt,
                            };
                        }
                        MInst::LogicImm { dst: ad, is64: a64, op: AluOp::And, lhs: al, enc }
                            if ad == clhs && a64 == c64 && ad.is_phys() && ad.phys_num() < 31 =>
                        {
                            out.pop();
                            let last = out.len() - 1;
                            out[last] = MInst::AndsImm { dst: ad, is64: c64, lhs: al, enc };
                        }
                        _ => {}
                    }
                    let cset = MInst::Cset { dst, cond };
                    update_block_state(
                        &cset,
                        &slot_offs,
                        &mut zero_gprs,
                        &mut const_gprs,
                        &mut gpr_spill,
                        &mut fpr_spill,
                        &mut sp_cache,
                    );
                    out.push(cset);
                }
                MInst::AtomicCas { dst_old, dst_ok, ty, ord, ptr, mut expected, mut desired, mut exp_imm } => {
                    if exp_imm.is_none()
                        && let Some(cv) = const_gpr_val(expected, &const_gprs)
                    {
                        let masked = cv & ty.mask_u64();
                        if masked <= 4095 {
                            exp_imm = Some(masked as u16);
                            expected = PHYS_XZR;
                        }
                    } else if is_zero_gpr(expected, zero_gprs) {
                        expected = PHYS_XZR;
                    }
                    if is_zero_gpr(desired, zero_gprs) {
                        desired = PHYS_XZR;
                    }
                    let cas = MInst::AtomicCas { dst_old, dst_ok, ty, ord, ptr, expected, desired, exp_imm };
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
                    if !has_jump_table && let Some(cv) = const_gpr_val(reg, &const_gprs) {
                        pass1_changed_cfg = true;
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
                    if let Some(cv) = const_gpr_val(reg, &const_gprs) {
                        pass1_changed_cfg = true;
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
                    let emitted = if const_nzcv.is_none()
                        && let Some(fused) = try_fuse_cmp_then_alu(&mut out, &other, &slot_offs)
                    {
                        fused
                    } else {
                        other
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
            }
        }

        // Pass 1.2: cross-block forward-DAG redundant unsigned `Extend`/`LogicImm(And)` & duplicate `CmpImm`/`CmpReg` elimination.
        let init_zext = if fp.len == 1 {
            exit_zext_bits[fp.preds[0] as usize]
        } else if fp.len > 1 {
            let mut zb = exit_zext_bits[fp.preds[0] as usize];
            for k in 1..fp.len as usize {
                let other = &exit_zext_bits[fp.preds[k] as usize];
                for r in 0..31 {
                    if other[r] > zb[r] {
                        zb[r] = other[r];
                    }
                }
            }
            zb
        } else {
            [64u8; 31]
        };
        exit_zext_bits[bi] = eliminate_redundant_zext(&mut out, &slot_offs, init_zext);
        let init_addr = if fp.len == 1 {
            exit_addr_cache[fp.preds[0] as usize]
        } else if fp.len > 1 {
            let mut ac = exit_addr_cache[fp.preds[0] as usize];
            for k in 1..fp.len as usize {
                let other = &exit_addr_cache[fp.preds[k] as usize];
                for r in 0..29 {
                    if ac[r] != other[r] {
                        ac[r] = None;
                    }
                }
            }
            ac
        } else {
            [None; 29]
        };
        exit_addr_cache[bi] = eliminate_redundant_addrs_a64(&mut out, &slot_offs, init_addr);
        eliminate_redundant_cmp_a64(&mut out, &slot_offs);

        // Pass 1.5: backward dead scratch-GPR (`x15..x17`) elimination.
        // Dedicated scratch GPRs are NEVER live across basic blocks, so any pure scratch def (`MovImm`, `SlotAddr`,
        // GPR `LdrSpill`, GPR `Mov`) whose register is dead is deleted (cleaning up `mov x16, #0` right after `xzr`
        // folding and unlocking adjacent `stp xzr, xzr` zero-init pairing in Pass 2!).
        let pure_scratch_dst = |inst: &MInst| -> Option<VReg> {
            match *inst {
                MInst::MovImm { dst, .. }
                | MInst::SlotAddr { dst, .. }
                | MInst::ParamAddr { dst, .. }
                | MInst::AddSubImm { dst, .. }
                | MInst::AluShift { dst, .. }
                | MInst::LogicImm { dst, .. }
                | MInst::ShiftImm { dst, .. }
                | MInst::Extend { dst, .. }
                | MInst::Bitfield { dst, .. } => Some(dst),
                MInst::GlobalAddr { dst, kind } if !matches!(kind, GlobalKind::ExtDataGot(_)) => Some(dst),
                MInst::LdrSpill { dst, size, .. } if size.class() == RegClass::Gpr => Some(dst),
                MInst::Mov { dst, class: RegClass::Gpr, .. } => Some(dst),
                _ => None,
            }
        };
        if !out.is_empty() && out.iter().any(|i| pure_scratch_dst(i).is_some_and(|d| scratch_gpr_bit(d).is_some())) {
            let mut scratch_live = 0u8;
            let mut any_dead = false;
            for i in (0..out.len()).rev() {
                if let Some(dst) = pure_scratch_dst(&out[i])
                    && let Some(bit) = scratch_gpr_bit(dst)
                    && (scratch_live & (1u8 << bit)) == 0
                {
                    out[i] = MInst::Nop;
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
                out.retain(|x| !matches!(x, MInst::Nop));
            }
        }

        // Dedicated scratch GPRs `x15..=x17` and FPRs `v29..=v31` are never live across blocks; strip before exit.
        for r in 15..=17u8 {
            zero_gprs &= !(1u32 << r);
            const_gprs[r as usize] = None;
            gpr_spill[r as usize] = None;
            sp_cache_kill_reg(&mut sp_cache, r, true);
        }
        for r in 29..=31u8 {
            sp_cache_kill_reg(&mut sp_cache, r, false);
        }
        exit_zero_gprs[bi] = zero_gprs;
        exit_const_gprs[bi] = const_gprs;
        exit_gpr_spill[bi] = gpr_spill;
        exit_sp_cache[bi] = sp_cache;
        exit_spill_const[bi] = spill_const;
        std::mem::swap(insts, &mut out);
        // Reuse `old`'s backing allocation as next block's `out` buffer (zero per-block heap allocs!).
        out = old;
    }

    // Pass 1.4: Single-def callee-saved spill forwarding across ALL blocks (including loop headers!).
    // When a spill slot `[sp, #off]` is written ONLY once by `StrSpill(r, U64, off)` from a callee-saved GPR `r`
    // (`x19..=x28`) that is defined only once in the function, every `LdrSpill(_, U64, off)` (e.g. inside `intern_ty`'s
    // SwissTable probe loop!) forwards directly to `Mov(_, r)` and deletes the dead `StrSpill`!
    if has_spill_store {
        forward_loop_invariant_spills_a64(mf);
    }

    // Pass 1.5 + Pass 2: Compute exact cross-block physical GPR liveness (`live_in_gpr: Vec<u32>`) + forward-DAG
    // multi-pred copy propagation across blocks so `mov x21, x1; ... [bb1] mov x0, x21` -> `mov x0, x1` (and kills
    // newly-dead `mov x21, x1` in `bb0` on the follow-up backward sweep!), then SwissTable SWAR cleanup & `ldp`/`stp`!
    let live_in_gpr = compute_live_in_gpr(mf);
    let fwd_preds_p15 = if pass1_changed_cfg && n_blocks > 1 {
        compute_forward_preds_a64(mf)
    } else {
        fwd_preds_p1
    };
    let exit_copy = &mut psc.exit_copy;
    let mut any_cross_block_prop = false;
    for bi in 0..n_blocks {
        let fp = fwd_preds_p15[bi];
        let init_copy = if fp.len == 1 {
            exit_copy[fp.preds[0] as usize]
        } else if fp.len > 1 {
            let mut c = exit_copy[fp.preds[0] as usize];
            for k in 1..fp.len as usize {
                let ck = &exit_copy[fp.preds[k] as usize];
                for r in 0..29 {
                    if c[r] != ck[r] {
                        c[r] = u8::MAX;
                    }
                }
            }
            c
        } else {
            [u8::MAX; 29]
        };
        let (ec, used_inh) =
            eliminate_redundant_moves(&mut mf.blocks[bi].insts, &slot_offs, bi, &live_in_gpr, init_copy);
        exit_copy[bi] = ec;
        any_cross_block_prop |= used_inh;
    }
    if any_cross_block_prop {
        let mut live_prev = live_in_gpr;
        let mut live_cur = compute_live_in_gpr(mf);
        let blk_live_out_changed = |mf: &MFunc, bi: usize, prev: &[u32], cur: &[u32]| -> bool {
            let blk = &mf.blocks[bi];
            if blk.insts.is_empty() {
                return false;
            }
            let falls = !matches!(
                blk.insts.last(),
                Some(MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump(_) | MInst::Trap)
            );
            if falls && bi + 1 < prev.len() && prev[bi + 1] != cur[bi + 1] {
                return true;
            }
            for inst in &blk.insts {
                match *inst {
                    MInst::Jump(t)
                    | MInst::BCond { target: t, .. }
                    | MInst::Cbz { target: t, .. }
                    | MInst::Tbz { target: t, .. }
                        if (t as usize) < prev.len() && prev[t as usize] != cur[t as usize] =>
                    {
                        return true;
                    }
                    MInst::Call { lpad: Some(lp), .. }
                        if (lp as usize) < prev.len() && prev[lp as usize] != cur[lp as usize] =>
                    {
                        return true;
                    }
                    _ => {}
                }
            }
            false
        };
        if live_cur != live_prev {
            let mut changed = false;
            for bi in 0..n_blocks {
                if !blk_live_out_changed(mf, bi, &live_prev, &live_cur) {
                    continue;
                }
                let before = mf.blocks[bi].insts.len();
                eliminate_redundant_moves_backward_only(&mut mf.blocks[bi].insts, &slot_offs, bi, &live_cur);
                if mf.blocks[bi].insts.len() < before {
                    changed = true;
                }
            }
            if changed {
                live_prev = live_cur;
                live_cur = compute_live_in_gpr(mf);
                if live_cur != live_prev {
                    for bi in 0..n_blocks {
                        if !blk_live_out_changed(mf, bi, &live_prev, &live_cur) {
                            continue;
                        }
                        eliminate_redundant_moves_backward_only(&mut mf.blocks[bi].insts, &slot_offs, bi, &live_cur);
                    }
                }
            }
        }
        elim_swisstable_swar_00_ff(mf, &live_cur);
        if has_cold {
            sink_cold_only_defs_a64(mf, &live_cur);
        }
    } else {
        elim_swisstable_swar_00_ff(mf, &live_in_gpr);
        if has_cold {
            sink_cold_only_defs_a64(mf, &live_in_gpr);
        }
    }
    if has_spill_store {
        dead_spill_store_elim(mf, &slot_offs);
    }
    // Wave 117: Eliminate redundant 128-bit NEON `orr vD.16b, vS.16b, vS.16b` and scalar `fmov dD, dS` moves
    // (forward copy-prop + backward producer def-retargeting + dead-move DCE) BEFORE `ldp`/`stp` pairing!
    if has_fpr_vec_mov {
        eliminate_redundant_vec_fpr_movs_a64(mf);
    }
    // Wave 123: Delete `dup.2d vD, vD[0]` (and convert `dup.2d vD, vS[0]` -> `fmov dD, dS`) whenever bits `64..128`
    // of `vD` are provably dead across ALL CFG paths (`hashbrown` / `rustc` `intern_*` 8-byte NEON probe: `ldr d16; cmeq; fmov`!).
    if has_vec_splat_f64 {
        elim_dead_hi64_splat_a64(mf);
    }
    let (slot_addr_taken, slot_only_block) = compute_slot_addr_info(mf);
    let (entry_param_regs, bb0_no_preds) = compute_entry_param_regs(mf);
    for bi in 0..n_blocks {
        pair_adjacent_ldp_stp(
            &mut mf.blocks[bi].insts,
            &slot_offs,
            &slot_addr_taken,
            &slot_only_block,
            bi,
            entry_param_regs,
            bi == 0 && bb0_no_preds,
        );
    }

    // Pass 2.5: Post-copy-prop & post-Ldp32 full-CFG iterative redundant-zext + constant `Cbz`/`Tbz` folding
    // + MIR constant jump-threading (kills `ldp w11, w12; mov w11, w11` across sunk cold predecessors AND
    // `mov w14, #1; cbz w14` + 12 dead `mov w*, #0` in `associated_items` / `make_canonicalized_qr`!).
    {
        let any_ext_changed = run_cfg_zext_elim(mf, &slot_offs);
        if any_ext_changed {
            for bi in 0..n_blocks {
                propagate_forward_gpr_copies(&mut mf.blocks[bi].insts, &slot_offs);
                eliminate_redundant_cmp_a64(&mut mf.blocks[bi].insts, &slot_offs);
            }
            let live_z = compute_live_in_gpr(mf);
            let mut shrunk = false;
            for bi in 0..n_blocks {
                let before = mf.blocks[bi].insts.len();
                eliminate_redundant_moves_backward_only(&mut mf.blocks[bi].insts, &slot_offs, bi, &live_z);
                if mf.blocks[bi].insts.len() < before {
                    shrunk = true;
                }
            }
            if shrunk {
                let live_z2 = compute_live_in_gpr(mf);
                for bi in 0..n_blocks {
                    eliminate_redundant_moves_backward_only(&mut mf.blocks[bi].insts, &slot_offs, bi, &live_z2);
                }
            }
        }
        let has_p25_branch_cand = (n_blocks > 1 || any_ext_changed)
            && mf.blocks.iter().any(|blk| {
                blk.insts.iter().any(|i| {
                    matches!(*i, MInst::MovImm { .. } | MInst::StrSpill { .. })
                        || matches!(*i, MInst::StpImm { base, .. } if base == PHYS_SP)
                })
            })
            && mf.blocks.iter().enumerate().any(|(bi, blk)| {
                let len = blk.insts.len();
                if bi >= 1
                    && (1..=4).contains(&len)
                    && matches!(
                        blk.insts[0],
                        MInst::Cbz { .. }
                            | MInst::Tbz { .. }
                            | MInst::CmpImm { .. }
                            | MInst::Extend { signed: false, .. }
                            | MInst::LdrSpill { .. }
                    )
                {
                    return true;
                }
                blk.insts.iter().any(|i| matches!(i, MInst::Cbz { .. } | MInst::Tbz { .. }))
            });
        let mut any_p25_folded = false;
        let mut any_threaded = false;
        if has_p25_branch_cand {
            let fwd_preds_p25 = compute_forward_preds_a64(mf);
            let exit_c25 = &mut psc.exit_const_gprs;
            exit_c25.fill([None; 31]);
            let exit_sc25 = &mut psc.exit_spill_const;
            for v in exit_sc25.iter_mut() {
                v.clear();
            }
            for bi in 0..n_blocks {
                let fp = fwd_preds_p25[bi];
                let insts = &mut mf.blocks[bi].insts;
                let (mut cg, mut sc) = if fp.len == 1 {
                    let p = fp.preds[0] as usize;
                    (exit_c25[p], exit_sc25[p].clone())
                } else if fp.len > 1 {
                    let p0 = fp.preds[0] as usize;
                    let mut c = exit_c25[p0];
                    let mut spc = exit_sc25[p0].clone();
                    for k in 1..fp.len as usize {
                        let pk = fp.preds[k] as usize;
                        let other = &exit_c25[pk];
                        for r in 0..31 {
                            if c[r] != other[r] {
                                c[r] = None;
                            }
                        }
                        let other_sc = &exit_sc25[pk];
                        spc.retain(|entry| other_sc.contains(entry));
                    }
                    (c, spc)
                } else {
                    ([None; 31], Vec::new())
                };
                let has_jt = insts.len() >= 3
                    && matches!(insts.last(), Some(MInst::Trap))
                    && matches!(insts[insts.len() - 2], MInst::Jump(_));
                let mut w = 0usize;
                let mut truncated = false;
                for r in 0..insts.len() {
                    let inst = std::mem::replace(&mut insts[r], MInst::Nop);
                    match inst {
                        MInst::Cbz { reg, is64, nonzero, target }
                            if !has_jt && let Some(cv) = const_gpr_val(reg, &cg) =>
                        {
                            any_p25_folded = true;
                            let v = if is64 { cv } else { cv & 0xFFFF_FFFF };
                            let taken = if nonzero { v != 0 } else { v == 0 };
                            if taken {
                                insts[w] = MInst::Jump(target);
                                w += 1;
                                truncated = true;
                                break;
                            }
                            continue;
                        }
                        MInst::Tbz { reg, bit, nonzero, target } if let Some(cv) = const_gpr_val(reg, &cg) => {
                            any_p25_folded = true;
                            let taken = if nonzero { ((cv >> bit) & 1) != 0 } else { ((cv >> bit) & 1) == 0 };
                            if taken {
                                insts[w] = MInst::Jump(target);
                                w += 1;
                                truncated = true;
                                break;
                            }
                            continue;
                        }
                        _ => {}
                    }
                    match inst {
                        MInst::Call { clobber_gpr, .. } => {
                            for ri in 0..=18usize {
                                if (clobber_gpr & (1u32 << ri)) != 0 {
                                    cg[ri] = None;
                                }
                            }
                        }
                        MInst::TlsAddr { dst, .. } => {
                            for ri in [0usize, 1, 16, 17] {
                                cg[ri] = None;
                            }
                            if dst.is_phys() && (dst.phys_num() as usize) < 31 {
                                cg[dst.phys_num() as usize] = None;
                            }
                        }
                        MInst::ParCopy(_) => {
                            cg.fill(None);
                            sc.clear();
                        }
                        MInst::Mov { dst, src, class: RegClass::Gpr } => {
                            let cv = const_gpr_val(src, &cg);
                            if dst.is_phys() && (dst.phys_num() as usize) < 31 {
                                cg[dst.phys_num() as usize] = cv;
                            }
                        }
                        MInst::MovImm { dst, is64, val } => {
                            if dst.is_phys() && (dst.phys_num() as usize) < 31 {
                                cg[dst.phys_num() as usize] = Some(if is64 { val } else { val & 0xFFFF_FFFF });
                            }
                        }
                        MInst::StrSpill { src, size, off } => {
                            spill_const_kill_range(&mut sc, off, mem_size_bytes(size));
                            if size.class() == RegClass::Gpr
                                && let Some(cv) = const_gpr_val(src, &cg)
                            {
                                spill_const_insert(&mut sc, off, size, cv & mem_size_mask(size));
                            }
                            if inst_clobbers_scratch_gpr(&inst, &slot_offs) {
                                cg[15..=17].fill(None);
                            }
                        }
                        MInst::StpImm { src1, src2, size, base, off } if base == PHYS_SP => {
                            let stride = mem_size_bytes(size);
                            spill_const_kill_range(&mut sc, off, stride * 2);
                            if size.class() == RegClass::Gpr {
                                if let Some(cv1) = const_gpr_val(src1, &cg) {
                                    spill_const_insert(&mut sc, off, size, cv1 & mem_size_mask(size));
                                }
                                if let Some(cv2) = const_gpr_val(src2, &cg) {
                                    spill_const_insert(&mut sc, off + stride, size, cv2 & mem_size_mask(size));
                                }
                            }
                            if inst_clobbers_scratch_gpr(&inst, &slot_offs) {
                                cg[15..=17].fill(None);
                            }
                        }
                        MInst::StrImm { size, base, off, .. } if base == PHYS_SP => {
                            spill_const_kill_range(&mut sc, off, mem_size_bytes(size));
                            if inst_clobbers_scratch_gpr(&inst, &slot_offs) {
                                cg[15..=17].fill(None);
                            }
                        }
                        MInst::StrSlot { size, slot, off, .. } => {
                            spill_const_kill_range(&mut sc, slot_offs[slot.index()] as i32 + off, mem_size_bytes(size));
                            if inst_clobbers_scratch_gpr(&inst, &slot_offs) {
                                cg[15..=17].fill(None);
                            }
                        }
                        MInst::StoreStackArg { size, off, .. } => {
                            spill_const_kill_range(&mut sc, off as i32, mem_size_bytes(size));
                            if inst_clobbers_scratch_gpr(&inst, &slot_offs) {
                                cg[15..=17].fill(None);
                            }
                        }
                        MInst::StrPost { base, .. } | MInst::StpPost { base, .. } if base == PHYS_SP => {
                            sc.clear();
                            cg[15..=17].fill(None);
                        }
                        MInst::LdrSpill { dst, size, off } => {
                            if inst_clobbers_scratch_gpr(&inst, &slot_offs) {
                                cg[15..=17].fill(None);
                            }
                            if size.class() == RegClass::Gpr && dst.is_phys() && (dst.phys_num() as usize) < 31 {
                                cg[dst.phys_num() as usize] = spill_const_lookup_le(&sc, off, size);
                            }
                        }
                        _ => {
                            for_each_phys_def(&inst, |pr, is_gpr| {
                                if is_gpr && (pr as usize) < 31 {
                                    cg[pr as usize] = None;
                                }
                            });
                            if inst_clobbers_scratch_gpr(&inst, &slot_offs) {
                                cg[15] = None;
                                cg[16] = None;
                                cg[17] = None;
                            }
                        }
                    }
                    insts[w] = inst;
                    w += 1;
                }
                if truncated || w < insts.len() {
                    insts.truncate(w);
                }
                cg[15..=17].fill(None);
                exit_c25[bi] = cg;
                exit_sc25[bi] = sc;
            }
            any_threaded = thread_const_branch_blocks(mf, exit_c25, exit_sc25, &slot_offs);
        }
        if any_ext_changed || any_p25_folded || any_threaded {
            dead_spill_store_elim(mf, &slot_offs);
        }
    }

    // Pass 3: thread jumps through empty trampoline blocks (`[MInst::Jump(t)]`) — e.g. loop-latch critical-edge
    // trampolines emptied by pre-regalloc Phi coalescing!
    let mut is_lpad = vec![false; n_blocks];
    if mf.has_calls {
        for blk in &mf.blocks {
            for inst in &blk.insts {
                if let MInst::Call { lpad: Some(lp), .. } = *inst
                    && (lp as usize) < n_blocks
                {
                    is_lpad[lp as usize] = true;
                }
            }
        }
    }
    let has_empty_jump_tramp = (1..n_blocks).any(|bi| {
        !is_lpad[bi]
            && mf.blocks[bi].insts.len() == 1
            && matches!(mf.blocks[bi].insts[0], MInst::Jump(t) if t as usize != bi)
    });
    if has_empty_jump_tramp {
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
        for bi in 1..n_blocks {
            if !referenced[bi] && redirect[bi] != bi as u32 {
                let target = redirect[bi];
                let prev_ne = (0..bi).rev().find(|&p| !mf.blocks[p].insts.is_empty());
                let prev_falls_through = prev_ne.is_some_and(|p| {
                    !matches!(
                        mf.blocks[p].insts.last(),
                        Some(MInst::Jump(_) | MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap)
                    )
                });
                if !prev_falls_through {
                    mf.blocks[bi].insts.clear();
                } else if let Some(p) = prev_ne {
                    mf.blocks[p].insts.push(MInst::Jump(target));
                    mf.blocks[bi].insts.clear();
                }
            }
        }
    }

    // Pass 3.2: Inline tiny hot loop-backedge Phi-copy trampolines (`[Mov/MovImm(1..=2), Jump(hdr <= bi)]`).
    // Converts `b.cond tramp; b exit` -> `b.!cond exit; <moves>; b hdr` so the hot backedge takes 1 branch/iter
    // instead of 2 (e.g. unrolled loops whose Phi copy couldn't coalesce onto the induction reg!).
    let has_backedge_tramp = n_blocks > 2
        && mf.blocks.iter().enumerate().any(|(bi, blk)| {
            !is_lpad[bi]
                && (2..=3).contains(&blk.insts.len())
                && matches!(blk.insts.last(), Some(MInst::Jump(_)))
                && blk.insts[..blk.insts.len() - 1]
                    .iter()
                    .all(|i| matches!(i, MInst::Mov { .. } | MInst::MovImm { .. }))
        });
    if has_backedge_tramp {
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

    // Ensure all unwind landing pads are explicitly marked `is_cold` so `emit_a64` splits them into `__text_cold`!
    for bi in 1..n_blocks {
        if is_lpad[bi] {
            mf.blocks[bi].is_cold = true;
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
        // Hot loop-backedge polarity inversion (Wave 112): if a hot loop latch ends in
        // `[cond_br(exit_bb), Jump(loop_hdr)]` (`loop_hdr <= bi`, `depth[loop_hdr] >= depth[bi]`,
        // `depth[exit_bb] < depth[bi]`), invert to `[cond_br(!cond, loop_hdr), Jump(exit_bb)]` so the
        // 99.9% taken loop backedge executes ONE branch instead of `b.cc exit; b loop_hdr`!
        let my_depth = mf.blocks[bi].loop_depth;
        if my_depth >= 1 && !mf.blocks[bi].is_cold && mf.blocks[bi].insts.len() >= 2 {
            let len = mf.blocks[bi].insts.len();
            if let MInst::Jump(back_t) = mf.blocks[bi].insts[len - 1]
                && (back_t as usize) <= bi
                && (back_t as usize) < n_blocks
                && mf.blocks[back_t as usize].loop_depth >= my_depth
            {
                let exit_depth_lt = |t: u32| (t as usize) < n_blocks && mf.blocks[t as usize].loop_depth < my_depth;
                match mf.blocks[bi].insts[len - 2] {
                    MInst::BCond { cond, target: exit_t } if exit_t != back_t && exit_depth_lt(exit_t) => {
                        mf.blocks[bi].insts[len - 2] = MInst::BCond { cond: cond.invert(), target: back_t };
                        mf.blocks[bi].insts[len - 1] = MInst::Jump(exit_t);
                    }
                    MInst::Cbz { reg, is64, nonzero, target: exit_t } if exit_t != back_t && exit_depth_lt(exit_t) => {
                        mf.blocks[bi].insts[len - 2] = MInst::Cbz { reg, is64, nonzero: !nonzero, target: back_t };
                        mf.blocks[bi].insts[len - 1] = MInst::Jump(exit_t);
                    }
                    MInst::Tbz { reg, bit, nonzero, target: exit_t } if exit_t != back_t && exit_depth_lt(exit_t) => {
                        mf.blocks[bi].insts[len - 2] = MInst::Tbz { reg, bit, nonzero: !nonzero, target: back_t };
                        mf.blocks[bi].insts[len - 1] = MInst::Jump(exit_t);
                    }
                    _ => {}
                }
            }
        }
    }

    if n_blocks >= 2 {
        // Pass 4.25: ARM64 `ccmp` conditional-compare synthesis — collapses short-circuit `&&`/`||` branch chains
        // (`cmp; b.cc T; cmp; b.cc T` -> `cmp; ccmp; b.cc T`) BEFORE if-conversion, tail-dup, shrink-wrapping & sched!
        synthesize_ccmp_chains_a64(mf);

        // Pass 4.26: Post-regalloc branchless ARM64 `CSel`/`CSinc`/`CSinv`/`CSneg`/`FCSel` if-conversion —
        // converts tiny pure half-diamonds and full diamonds into 0-branch conditional selects + merges `join`!
        // Runs BEFORE Pass 4.3 tiny-`Ret` tail-dup so `if cond { return a } else { return b }` -> `csel + ret`!
        if_convert_a64(mf);
    }

    // Pass 4.3: Tail-duplicate tiny (`<= 2`-insn) frameless `Ret` blocks into hot blocks ending in `Jump(ret_bb)`
    // (replaces unconditional `b .Lret` with direct `ret` / `mov + ret` — zero prologue/epilogue bloat!).
    if mf.frameless
        && mf.frame_bytes == 0
        && n_blocks >= 2
        && mf.blocks.iter().any(|blk| {
            (1..=2).contains(&blk.insts.len())
                && matches!(blk.insts.last(), Some(MInst::Ret { .. }))
        })
    {
        let mut tiny_ret: Vec<Option<Vec<MInst>>> = vec![None; n_blocks];
        for (bi, blk) in mf.blocks.iter().enumerate() {
            if (1..=2).contains(&blk.insts.len())
                && matches!(blk.insts.last(), Some(MInst::Ret { .. }))
                && blk.insts[..blk.insts.len() - 1].iter().all(|i| {
                    matches!(i, MInst::Mov { .. } | MInst::MovImm { .. } | MInst::GlobalAddr { .. })
                })
            {
                tiny_ret[bi] = Some(blk.insts.clone());
            }
        }
        for bi in 0..n_blocks {
            if !mf.blocks[bi].is_cold
                && let Some(&MInst::Jump(t)) = mf.blocks[bi].insts.last()
                && (t as usize) < n_blocks
                && (t as usize) != bi
                && let Some(ref ret_seq) = tiny_ret[t as usize]
            {
                mf.blocks[bi].insts.pop();
                // Wave 124: If `ret_seq` is `[Mov { dst: x0, src: r, Gpr }, Ret]` and the preceding instruction
                // directly defines `r` (e.g. `mov w9, #0; mov x0, x9; ret` or `cset w9, eq; mov x0, x9; ret`),
                // retarget `dst` straight to `x0` and drop the redundant `Mov`!
                if ret_seq.len() == 2
                    && let MInst::Mov { dst: rd, src: rs, class: RegClass::Gpr } = ret_seq[0]
                    && rd == VReg::phys(0)
                    && rs.is_phys()
                    && rs != rd
                    && rs.phys_num() < 19
                    && let MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 } = ret_seq[1]
                    && let Some(prev) = mf.blocks[bi].insts.last_mut()
                    && !matches!(prev, MInst::Mov { src, .. } if *src == rd)
                    && let Some(pdst) = single_retargetable_gpr_dst_mut(prev)
                    && *pdst == rs
                {
                    *pdst = rd;
                    mf.blocks[bi].insts.push(ret_seq[1].clone());
                } else {
                    mf.blocks[bi].insts.extend(ret_seq.iter().cloned());
                }
            }
        }
        // Wave 124: Also retarget fallthrough `[..., cset/mov_imm r; (fallthrough)] -> [Mov(x0, r), Ret]` when
        // the `tiny_ret` block has a single fallthrough predecessor (`IndexMap::get_index_of::closure`!)!
        let mut jump_or_br_targets = vec![false; n_blocks];
        for blk in &mf.blocks {
            for inst in &blk.insts {
                match *inst {
                    MInst::Jump(t) | MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. }
                        if (t as usize) < n_blocks =>
                    {
                        jump_or_br_targets[t as usize] = true;
                    }
                    MInst::Call { lpad: Some(lp), .. } if (lp as usize) < n_blocks => {
                        jump_or_br_targets[lp as usize] = true;
                    }
                    _ => {}
                }
            }
        }
        for bi in 0..n_blocks {
            if mf.blocks[bi].is_cold || mf.blocks[bi].insts.is_empty() {
                continue;
            }
            if matches!(
                mf.blocks[bi].insts.last(),
                Some(MInst::Jump(_) | MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap)
            ) {
                continue;
            }
            let Some(nxt) = ((bi + 1)..n_blocks).find(|&k| !mf.blocks[k].insts.is_empty()) else {
                continue;
            };
            if jump_or_br_targets[nxt] {
                continue;
            }
            if let [MInst::Mov { dst: rd, src: rs, class: RegClass::Gpr }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }] =
                mf.blocks[nxt].insts.as_slice()
                && *rd == VReg::phys(0)
                && rs.is_phys()
                && *rs != *rd
                && rs.phys_num() < 19
            {
                let (rd, rs) = (*rd, *rs);
                if let Some(prev) = mf.blocks[bi].insts.last_mut()
                    && !matches!(prev, MInst::Mov { src, .. } if *src == rd)
                    && let Some(pdst) = single_retargetable_gpr_dst_mut(prev)
                    && *pdst == rs
                {
                    *pdst = rd;
                    mf.blocks[bi].insts.push(MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 });
                    mf.blocks[nxt].insts.clear();
                }
            }
        }
    }

    // Pass 4.32 (Wave 128 + Wave 130): O(N) hash-bucketed, dirty-tracked identical tail-block merging
    // + cold-only common-suffix tail outlining (`__text` & `__text_cold` shrink with ZERO hot-path impact!).
    if n_blocks >= 2 {
        merge_identical_tail_blocks_a64_with_scratch(mf, psc);
    }
    if has_cold && n_blocks >= 3 {
        merge_common_cold_suffixes_a64(mf);
    }

    // Pass 4.35: Tail-duplicate tiny hot loop latches (`<= 7` pure non-call insts ending in a backward branch to `hdr`)
    // into hot same-loop switch/match arms ending in `Jump(latch)` (`enum_dispatch_16` & `rustc` `match`-in-loop!),
    // eliminating 1 taken `b bb_latch` branch per iteration and exposing arm+latch ILP to `sched_a64` & `subs+b.ne`!
    if has_loop {
        tail_dup_loop_latches_a64(mf);
    }

    // Pass 4.4: Convert tail-position direct/external calls (`Call [+ Mov(tmp, x0)] + Ret`) into `MInst::TailCall`
    // whenever `out_args == 0` and no stack-slot pointer can reach the call (unlocking zero-frame `b _malloc`/`b _calloc`/`b _realloc`!).
    if mf.has_calls {
        convert_tail_calls_a64(mf);
    }

    // Pass 4.48 (Wave 107 `I-13`): Apple Silicon M1+ ARMv8.2-SHA3 NEON `EOR3` (`a ^ b ^ c`) & `BCAX`
    // (`a ^ (b & ~c)`) 2-to-1 / 3-to-1 fusion (strictly gated on `is_macos`, NEVER emitted on Linux baseline!).
    if is_macos && has_vec_bin {
        fuse_apple_vec_ternary_a64(mf);
    }

    // Pass 4.49 (Wave 124): Deduplicate whole-function immutable callee-saved GPR aliases in `bb0` (e.g.
    // `mov x20, x0; ...; mov x22, x0` in `Parser::collect_tokens`, keeping `I-02` `x26..=x28` untouched when
    // `mf.has_calls`) AND shrink `mf.saved_gpr_mask`/`mf.frame_bytes` whenever a callee-saved pair is freed!
    if mf.saved_gpr_mask.count_ones() >= 2 {
        dedup_immutable_callee_saved_and_shrink_frame_a64(mf);
    }

    // Pass 4.5: Prepare entry early-return / fast-tail-call paths for shrink-wrapping (`emit_a64::detect_entry_shrink_wrap_a64`):
    // tail-duplicate tiny shared return merge blocks into entry's fast-return target AND sink dead-on-fast-edge
    // callee-saved arg saves (`mov x20, x1; mov x19, x2`) from `bb0` into `main_bb` across 1-or-2-guard entry trees!
    if n_blocks >= 2 {
        prep_entry_shrink_wrap_a64(mf, &slot_offs);
    }

    // Pass 5: Apple Silicon post-regalloc list instruction scheduling (hoist independent loads & interleave pipes).
    if run_sched {
        let any_sched_block = mf.blocks.iter().any(|b| !b.is_cold && b.insts.len() >= 6);
        if any_sched_block {
            crate::sched_a64::schedule_func(mf);

            // Pass 5.5: Re-run `ldp`/`stp` pairing ONLY on non-cold blocks with `>= 6` insts that `sched_a64`
            // can actually reorder (cold blocks and `< 6`-inst blocks were already paired in Pass 2 and untouched!).
            let (slot_addr_taken_p5, slot_only_block_p5) = compute_slot_addr_info(mf);
            let (entry_param_regs_p5, bb0_no_preds_p5) = compute_entry_param_regs(mf);
            for (bi, blk) in mf.blocks.iter_mut().enumerate() {
                if !blk.is_cold && blk.insts.len() >= 6 {
                    pair_adjacent_ldp_stp(
                        &mut blk.insts,
                        &slot_offs,
                        &slot_addr_taken_p5,
                        &slot_only_block_p5,
                        bi,
                        entry_param_regs_p5,
                        bi == 0 && bb0_no_preds_p5,
                    );
                }
            }
        }
    }

    // Pass 6a: Sink `AddSubImm`/`AluShift(Add/Sub)` feeding a trailing `Cbz`/`Cbnz` right before the branch and
    // fuse into Apple Silicon macro-fused `subs/adds; b.ne/b.eq` (1 uop across every countdown loop!).
    fuse_sink_sub_cbnz(mf, &slot_offs);

    // Pass 6b: Post-index `ldp` fusion — slides `LdpImm(base, 0)` AFTER adjacent independent `[base, #off]` loads
    // so `ldp q2, q3, [base, #32]` and `ldp q0, q1, [base], #64` issue in PARALLEL on cycle 0 with ZERO RAW dep!
    fuse_post_index_ldp(mf, &slot_offs);

    // Pass 6b.5 (Wave 118b / `#2937 §2`): Fuse `LdrPost + LdrImm -> LdpPost` (including `d1 == d2` via a provably
    // dead caller-saved FPR/Vec reg!), `StrPost + StrImm -> StpPost`, and same-reg FPR/Vec `LdrImm + LdrImm -> LdpImm`.
    // Eliminates `struct32_eq_scan`'s `ldr q16, [x0], #32; ... ldur q16, [x0, #-16]` -> 1-insn `ldp q16, qX, [x0], #32`!
    if fuse_post_and_samereg_ldp_a64(mf, &slot_offs) {
        eliminate_redundant_vec_fpr_movs_a64(mf);
    }

    // Pass 6c: Cross-block single-predecessor redundant leading `CmpImm` elimination (e.g. `TyKind::hash`'s
    // `ldrb w9; cmp x9, #0xe; b.lo left; cmp w9, #0xe; b.eq mid` where `bb1` has sole pred `bb0`!).
    // Runs strictly LAST (after `sched_a64` and `fuse_sink_sub_cbnz`) so NZCV cannot be clobbered before `emit_a64`.
    if n_blocks >= 2 {
        eliminate_cross_block_redundant_cmp_a64(mf, &slot_offs);
    }
}

#[inline]
fn hash_tail_key_a64(is_cold: bool, insts: &[MInst]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = concorde_cpu::Fx::default();
    is_cold.hash(&mut h);
    insts.len().hash(&mut h);
    insts.hash(&mut h);
    h.finish()
}

/// Wave 128 + Wave 130: O(N) hash-bucketed, dirty-tracked bottom-up identical tail-block merging.
///
/// Merges byte-identical hot (`1..=24` insts) and cold (`1..=128` insts) explicitly-terminated blocks
/// (`Ret`/`TailCall`/`Trap`/`Jump`, no fallthrough predecessor) — including identical unwind landing
/// pads & throwing-call blocks — by redirecting incoming branches/jumps/jump-table slots/`Call::lpad`
/// targets to a canonical block. Hashes each eligible block ONCE into `PeepPassScratch` and only
/// re-hashes `dirty` blocks whose target actually changed on subsequent rounds.
#[cfg(test)]
fn merge_identical_tail_blocks_a64(mf: &mut MFunc) {
    let mut psc = PeepPassScratch::default();
    merge_identical_tail_blocks_a64_with_scratch(mf, &mut psc);
}

fn merge_identical_tail_blocks_a64_with_scratch(mf: &mut MFunc, psc: &mut PeepPassScratch) {
    let nb = mf.blocks.len();
    if nb < 4 {
        return;
    }

    // Zero-allocation length pre-filter: hot `1..=24` (`u32`) and cold `1..=128` (`u128`).
    let scan_dups = |blocks: &[crate::isel::MBlock]| -> (u32, u128) {
        let mut seen_hot = 0u32;
        let mut dup_hot = 0u32;
        let mut seen_cold = 0u128;
        let mut dup_cold = 0u128;
        for blk in &blocks[1..] {
            let len = blk.insts.len();
            if len == 0 {
                continue;
            }
            let max_len = if blk.is_cold { 128 } else { 24 };
            if len > max_len {
                continue;
            }
            if !matches!(
                blk.insts[len - 1],
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap | MInst::Jump(_)
            ) {
                continue;
            }
            if blk.is_cold {
                let bit = 1u128 << (len - 1);
                if (seen_cold & bit) != 0 {
                    dup_cold |= bit;
                } else {
                    seen_cold |= bit;
                }
            } else {
                let bit = 1u32 << (len - 1);
                if (seen_hot & bit) != 0 {
                    dup_hot |= bit;
                } else {
                    seen_hot |= bit;
                }
            }
        }
        (dup_hot, dup_cold)
    };

    let (mut dup_hot, mut dup_cold) = scan_dups(&mf.blocks);
    if dup_hot == 0 && dup_cold == 0 {
        return;
    }

    let falls_into = &mut psc.tail_falls_into;
    let remap = &mut psc.tail_remap;
    let hashes = &mut psc.tail_hashes;
    let dirty = &mut psc.tail_dirty;
    let seen = &mut psc.tail_seen;

    falls_into.clear();
    falls_into.resize(nb, false);
    hashes.clear();
    hashes.resize(nb, 0u64);
    dirty.clear();
    dirty.resize(nb, true);

    for round in 0..4 {
        if round > 0 {
            let (dh, dc) = scan_dups(&mf.blocks);
            dup_hot = dh;
            dup_cold = dc;
            if dup_hot == 0 && dup_cold == 0 {
                break;
            }
        }

        falls_into.fill(false);
        let mut prev_falls = false;
        for (bi, blk) in mf.blocks.iter().enumerate() {
            if blk.insts.is_empty() {
                continue;
            }
            falls_into[bi] = prev_falls;
            prev_falls = !matches!(
                blk.insts.last(),
                Some(MInst::Jump(_) | MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap)
            );
        }

        let is_eligible = |bi: usize, blk: &crate::isel::MBlock| -> bool {
            let len = blk.insts.len();
            if bi == 0 || len == 0 {
                return false;
            }
            if blk.is_cold {
                if len > 128 || (dup_cold & (1u128 << (len - 1))) == 0 {
                    return false;
                }
            } else if len > 24 || (dup_hot & (1u32 << (len - 1))) == 0 {
                return false;
            }
            // Never merge a jump-table dispatch block (`[.., Jump(_), Trap]`).
            if len >= 3
                && matches!(blk.insts[len - 1], MInst::Trap)
                && matches!(blk.insts[len - 2], MInst::Jump(_))
            {
                return false;
            }
            matches!(
                blk.insts[len - 1],
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap | MInst::Jump(_)
            )
        };

        // Compute `u64` fingerprint ONCE per eligible block, re-hashing ONLY dirty blocks!
        for (bi, blk) in mf.blocks.iter().enumerate() {
            if dirty[bi] && is_eligible(bi, blk) {
                hashes[bi] = hash_tail_key_a64(blk.is_cold, blk.insts.as_slice());
                dirty[bi] = false;
            }
        }

        seen.clear();
        // Register fallthrough-entered blocks first so they are preferred as canonical targets.
        for (bi, blk) in mf.blocks.iter().enumerate() {
            if falls_into[bi] && is_eligible(bi, blk) {
                seen.entry(hashes[bi]).or_insert(bi as u32);
            }
        }

        remap.clear();
        remap.extend(0..nb as u32);
        let mut any_merged = false;
        for (bi, blk) in mf.blocks.iter().enumerate() {
            if falls_into[bi] || !is_eligible(bi, blk) {
                continue;
            }
            let h = hashes[bi];
            if let Some(&canon) = seen.get(&h) {
                let ci = canon as usize;
                if ci != bi
                    && mf.blocks[ci].is_cold == blk.is_cold
                    && mf.blocks[ci].insts == blk.insts
                {
                    remap[bi] = canon;
                    any_merged = true;
                }
            } else {
                seen.insert(h, bi as u32);
            }
        }
        if !any_merged {
            break;
        }

        for (bi, blk) in mf.blocks.iter_mut().enumerate() {
            let mut blk_changed = false;
            for inst in &mut blk.insts {
                match inst {
                    MInst::Jump(t)
                    | MInst::BCond { target: t, .. }
                    | MInst::Cbz { target: t, .. }
                    | MInst::Tbz { target: t, .. }
                        if (*t as usize) < nb =>
                    {
                        let nt = remap[*t as usize];
                        if nt != *t {
                            *t = nt;
                            blk_changed = true;
                        }
                    }
                    MInst::Call { lpad: Some(lp), .. } if (*lp as usize) < nb => {
                        let nlp = remap[*lp as usize];
                        if nlp != *lp {
                            *lp = nlp;
                            blk_changed = true;
                        }
                    }
                    _ => {}
                }
            }
            if blk_changed {
                dirty[bi] = true;
            }
            for s in &mut blk.succs {
                if (*s as usize) < nb {
                    *s = remap[*s as usize];
                }
            }
        }
        for bi in 1..nb {
            if remap[bi] != bi as u32 {
                mf.blocks[bi].insts.clear();
                mf.blocks[bi].succs.clear();
                dirty[bi] = false;
            }
        }
    }
}

/// Wave 130: O(N) cold-only common-suffix tail outlining (`__text_cold` shrink, 0 hot impact).
///
/// Groups explicitly-terminated `is_cold` blocks (`Trap`/`Ret`/`TailCall`/`Jump`, excluding
/// jump-tables) by their final 2 instructions, greedily extends the shared suffix backward, and
/// replaces duplicate tails with a 1-instruction `Jump(shared_tail)` whenever strictly smaller
/// (`(m - 1) * k > m`, or `k >= 2` reusing an existing exact-length cold tail block).
fn merge_common_cold_suffixes_a64(mf: &mut MFunc) {
    let nb = mf.blocks.len();
    if nb < 3 {
        return;
    }
    let is_cold_tail = |blk: &crate::isel::MBlock| -> bool {
        let len = blk.insts.len();
        if !blk.is_cold || len < 2 {
            return false;
        }
        if len >= 3
            && matches!(blk.insts[len - 1], MInst::Trap)
            && matches!(blk.insts[len - 2], MInst::Jump(_))
        {
            return false;
        }
        matches!(
            blk.insts[len - 1],
            MInst::Trap | MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump(_)
        )
    };

    let mut cold_count = 0usize;
    for blk in &mf.blocks[1..] {
        if is_cold_tail(blk) {
            cold_count += 1;
            if cold_count >= 2 {
                break;
            }
        }
    }
    if cold_count < 2 {
        return;
    }

    // Group cold tail blocks by the 64-bit FxHash of their last 2 instructions (`O(N)`).
    let mut groups: concorde_cpu::FxMap<u64, Vec<usize>> = concorde_cpu::FxMap::default();
    for bi in 1..nb {
        let blk = &mf.blocks[bi];
        if !is_cold_tail(blk) {
            continue;
        }
        let len = blk.insts.len();
        let h = hash_tail_key_a64(true, &blk.insts[len - 2..]);
        groups.entry(h).or_default().push(bi);
    }

    let mut new_blocks: Vec<crate::isel::MBlock> = Vec::new();
    for (_h, members) in groups {
        if members.len() < 2 {
            continue;
        }
        // Verify exact 2-inst suffix match against `members[0]` (guards against hash collisions).
        let rep0 = members[0];
        let l0 = mf.blocks[rep0].insts.len();
        let tail2 = [
            mf.blocks[rep0].insts[l0 - 2].clone(),
            mf.blocks[rep0].insts[l0 - 1].clone(),
        ];
        let matching: Vec<usize> = members
            .into_iter()
            .filter(|&bi| {
                let ins = &mf.blocks[bi].insts;
                ins.len() >= 2 && ins[ins.len() - 2] == tail2[0] && ins[ins.len() - 1] == tail2[1]
            })
            .collect();
        let m = matching.len();
        if m < 2 {
            continue;
        }
        // Extend common suffix backward across all `m` matching blocks.
        let min_len = matching
            .iter()
            .map(|&bi| mf.blocks[bi].insts.len())
            .min()
            .unwrap_or(2);
        let mut k = 2usize;
        while k < min_len {
            let b0 = &mf.blocks[matching[0]].insts;
            let cand = &b0[b0.len() - 1 - k];
            if matching[1..].iter().all(|&bi| {
                let ins = &mf.blocks[bi].insts;
                &ins[ins.len() - 1 - k] == cand
            }) {
                k += 1;
            } else {
                break;
            }
        }

        // Case A: An existing block already has exact length `k` -> reuse it directly (0 new blocks).
        if let Some(&exact_bi) = matching.iter().find(|&&bi| mf.blocks[bi].insts.len() == k) {
            let target = exact_bi as u32;
            for &bi in &matching {
                if bi == exact_bi {
                    continue;
                }
                let new_len = mf.blocks[bi].insts.len() - k;
                mf.blocks[bi].insts.truncate(new_len);
                mf.blocks[bi].insts.push(MInst::Jump(target));
                mf.blocks[bi].succs.clear();
                mf.blocks[bi].succs.push(target);
            }
            continue;
        }

        // Case B: Outlining a new shared cold tail saves `m*k - (k + m)` insns; require strict win.
        if (m - 1) * k <= m {
            continue;
        }
        let target = (nb + new_blocks.len()) as u32;
        let first_ins = &mf.blocks[matching[0]].insts;
        let shared_insts = first_ins[first_ins.len() - k..].to_vec();
        let shared_succs = mf.blocks[matching[0]].succs.clone();
        new_blocks.push(crate::isel::MBlock {
            insts: shared_insts,
            succs: shared_succs,
            loop_depth: 0,
            is_cold: true,
        });
        for &bi in &matching {
            let new_len = mf.blocks[bi].insts.len() - k;
            mf.blocks[bi].insts.truncate(new_len);
            mf.blocks[bi].insts.push(MInst::Jump(target));
            mf.blocks[bi].succs.clear();
            mf.blocks[bi].succs.push(target);
        }
    }
    if !new_blocks.is_empty() {
        mf.blocks.extend(new_blocks);
    }
}

/// Wave 124: Deduplicates whole-function immutable callee-saved GPR aliases defined once in `bb0` (e.g.
/// `mov x20, x0; ...; mov x22, x0` -> rewrites all reads of `x22 -> x20` and deletes `mov x22, x0`), strictly
/// preserving `I-02` context-pinning registers (`x26..=x28`) whenever `mf.has_calls`, and shrinks
/// `mf.saved_gpr_mask`/`mf.frame_bytes` whenever a callee-saved GPR pair becomes completely unused!
fn dedup_immutable_callee_saved_and_shrink_frame_a64(mf: &mut MFunc) {
    if mf.saved_gpr_mask == 0 || mf.blocks.is_empty() {
        return;
    }
    let bb0_targeted = mf.blocks.iter().any(|b| {
        b.insts.iter().any(|inst| {
            matches!(
                *inst,
                MInst::Jump(0)
                    | MInst::BCond { target: 0, .. }
                    | MInst::Cbz { target: 0, .. }
                    | MInst::Tbz { target: 0, .. }
                    | MInst::Call { lpad: Some(0), .. }
            )
        })
    });
    if !bb0_targeted {
        let mut def_cnt = [0u32; 10];
        let mut bb0_def_idx = [usize::MAX; 10];
        for (bi, blk) in mf.blocks.iter().enumerate() {
            for (ii, inst) in blk.insts.iter().enumerate() {
                for_each_phys_def(inst, |r, is_gpr| {
                    if is_gpr && (19..=28).contains(&r) {
                        let slot = (r - 19) as usize;
                        def_cnt[slot] = def_cnt[slot].saturating_add(1);
                        if bi == 0 && bb0_def_idx[slot] == usize::MAX {
                            bb0_def_idx[slot] = ii;
                        }
                    }
                });
            }
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum CsKey {
            Mov(u8, u32),
            Imm(bool, u64),
            StackParam(MemSize, u32, u32),
        }
        let max_alias_r: u8 = if mf.has_calls { 26 } else { 29 };
        let mut epoch = [0u32; 29];
        let mut mem_epoch = 0u32;
        let mut read_before_def = [false; 10];
        let mut keys: [Option<(usize, CsKey)>; 10] = [None; 10];
        for (ii, inst) in mf.blocks[0].insts.iter().enumerate() {
            for_each_gpr_use(inst, |r| {
                if (19..=28).contains(&r) {
                    let s = (r - 19) as usize;
                    if bb0_def_idx[s] == usize::MAX || ii < bb0_def_idx[s] {
                        read_before_def[s] = true;
                    }
                }
            });
            let key_opt = match *inst {
                MInst::Mov { dst, src, class: RegClass::Gpr }
                    if dst.is_phys()
                        && (19..max_alias_r).contains(&dst.phys_num())
                        && src.is_phys()
                        && src.phys_num() < 29
                        && src != dst
                        && !read_before_def[(dst.phys_num() - 19) as usize]
                        && def_cnt[(dst.phys_num() - 19) as usize] == 1
                        && bb0_def_idx[(dst.phys_num() - 19) as usize] == ii =>
                {
                    Some((dst.phys_num(), CsKey::Mov(src.phys_num(), epoch[src.phys_num() as usize])))
                }
                MInst::MovImm { dst, is64, val }
                    if dst.is_phys()
                        && (19..max_alias_r).contains(&dst.phys_num())
                        && !read_before_def[(dst.phys_num() - 19) as usize]
                        && def_cnt[(dst.phys_num() - 19) as usize] == 1
                        && bb0_def_idx[(dst.phys_num() - 19) as usize] == ii =>
                {
                    Some((dst.phys_num(), CsKey::Imm(is64, if is64 { val } else { val & 0xFFFF_FFFF })))
                }
                MInst::LoadStackParam { dst, size, off }
                    if dst.is_phys()
                        && (19..max_alias_r).contains(&dst.phys_num())
                        && !read_before_def[(dst.phys_num() - 19) as usize]
                        && def_cnt[(dst.phys_num() - 19) as usize] == 1
                        && bb0_def_idx[(dst.phys_num() - 19) as usize] == ii =>
                {
                    Some((dst.phys_num(), CsKey::StackParam(size, off, mem_epoch)))
                }
                _ => None,
            };
            if let Some((r, k)) = key_opt {
                keys[(r - 19) as usize] = Some((ii, k));
            }
            if matches!(
                *inst,
                MInst::Call { .. }
                    | MInst::StrImm { .. }
                    | MInst::StrReg { .. }
                    | MInst::StpImm { .. }
                    | MInst::MemCpy { .. }
                    | MInst::SlotCopy { .. }
                    | MInst::AtomicStore { .. }
                    | MInst::AtomicRmw { .. }
                    | MInst::AtomicCas { .. }
            ) {
                mem_epoch = mem_epoch.wrapping_add(1);
            }
            match *inst {
                MInst::Call { clobber_gpr, .. } => {
                    for r in 0..29u8 {
                        if (clobber_gpr & (1u32 << r)) != 0 {
                            epoch[r as usize] = epoch[r as usize].wrapping_add(1);
                        }
                    }
                }
                MInst::TlsAddr { dst, .. } => {
                    for r in [0usize, 1, 16, 17] {
                        epoch[r] = epoch[r].wrapping_add(1);
                    }
                    if dst.is_phys() && (dst.phys_num() as usize) < 29 {
                        let d = dst.phys_num() as usize;
                        epoch[d] = epoch[d].wrapping_add(1);
                    }
                }
                _ => {
                    for_each_phys_def(inst, |r, is_gpr| {
                        if is_gpr && (r as usize) < 29 {
                            epoch[r as usize] = epoch[r as usize].wrapping_add(1);
                        }
                    });
                }
            }
        }
        let mut alias_map = [u8::MAX; 29];
        let mut any_alias = false;
        for r2 in 19..max_alias_r {
            let Some((i2, k2)) = keys[(r2 - 19) as usize] else {
                continue;
            };
            for r1 in 19..max_alias_r {
                if r1 == r2 || alias_map[r1 as usize] != u8::MAX {
                    continue;
                }
                if let Some((i1, k1)) = keys[(r1 - 19) as usize]
                    && k1 == k2
                    && i1 < i2
                {
                    alias_map[r2 as usize] = r1;
                    any_alias = true;
                    break;
                }
            }
        }
        if any_alias {
            for blk in &mut mf.blocks {
                for inst in &mut blk.insts {
                    if let MInst::Mov { src, class: RegClass::Gpr, .. } = inst
                        && src.is_phys()
                        && (src.phys_num() as usize) < 29
                        && alias_map[src.phys_num() as usize] != u8::MAX
                    {
                        *src = VReg::phys(alias_map[src.phys_num() as usize]);
                    } else {
                        rewrite_safe_gpr_uses(inst, &alias_map);
                    }
                }
            }
            let mut still_read = [false; 10];
            for blk in &mf.blocks {
                for inst in &blk.insts {
                    for_each_gpr_use(inst, |r| {
                        if (19..=28).contains(&r) {
                            still_read[(r - 19) as usize] = true;
                        }
                    });
                }
            }
            let mut any_del = false;
            for r2 in 19..max_alias_r {
                let s2 = (r2 - 19) as usize;
                if alias_map[r2 as usize] != u8::MAX && !still_read[s2] {
                    mf.blocks[0].insts[bb0_def_idx[s2]] = MInst::Nop;
                    any_del = true;
                }
            }
            if any_del {
                mf.blocks[0].insts.retain(|i| !matches!(i, MInst::Nop));
            }
        }
    }

    // Shrink `mf.saved_gpr_mask` whenever a callee-saved GPR pair has ZERO defs and ZERO uses anywhere in `mf`.
    let mut touched_cs = 0u16;
    for blk in &mf.blocks {
        for inst in &blk.insts {
            for_each_phys_def(inst, |r, is_gpr| {
                if is_gpr && (19..=28).contains(&r) {
                    touched_cs |= 1u16 << (r - 19);
                }
            });
            for_each_gpr_use(inst, |r| {
                if (19..=28).contains(&r) {
                    touched_cs |= 1u16 << (r - 19);
                }
            });
        }
    }
    let mut new_saved_gpr = 0u16;
    let mut n_gpr_pairs = 0u32;
    for p in 0..5u16 {
        let pair = 0b11u16 << (p * 2);
        if (mf.saved_gpr_mask & pair) != 0 && (touched_cs & pair) != 0 {
            new_saved_gpr |= pair;
            n_gpr_pairs += 1;
        }
    }
    if new_saved_gpr != mf.saved_gpr_mask {
        mf.saved_gpr_mask = new_saved_gpr;
        let mut n_fpr_pairs = 0u32;
        for p in 0..4u8 {
            if (mf.saved_fpr_mask & (0b11u8 << (p * 2))) != 0 {
                n_fpr_pairs += 1;
            }
        }
        let save_bytes = (n_gpr_pairs + n_fpr_pairs) * 16;
        if !mf.has_calls && !mf.uses_fp && mf.saved_gpr_mask == 0 && mf.saved_fpr_mask == 0 && mf.local_bytes <= 65520 {
            mf.frameless = true;
            mf.has_fp_lr = false;
            mf.frame_bytes = mf.local_bytes;
        } else {
            mf.frame_bytes = mf.local_bytes + save_bytes;
        }
    }
}

/// Apple Silicon M1+ ARMv8.2-SHA3 NEON `EOR3` (`a ^ b ^ c`) & `BCAX` (`a ^ (b & ~c)`) peephole fusion
/// (Wave 107 `I-13`; strictly gated on `A64Target::Macos`, NEVER emitted on generic Linux baseline!).
fn fuse_apple_vec_ternary_a64(mf: &mut MFunc) {
    // Returns true iff physical FPR/Vec register `t` is definitely dead immediately after `idx`
    // (either overwritten by `d == t`, or never read before being overwritten or reaching a `Ret` not returning `t`).
    let is_vec_dead = |insts: &[MInst], idx: usize, d: VReg, t: VReg| -> bool {
        if d == t {
            return true;
        }
        if !t.is_phys() {
            return false;
        }
        let tr = t.phys_num();
        for inst in &insts[idx + 1..] {
            match *inst {
                MInst::Ret { ret_fpr_mask, .. } => return tr >= 8 || (ret_fpr_mask & (1u8 << tr)) == 0,
                MInst::FMovGpr { src, to_fpr: false, .. } if src == t => return false,
                MInst::FMovGpr { dst, to_fpr: true, .. } if dst == t => return true,
                MInst::FMovGpr { .. } | MInst::MovImm { .. } | MInst::AddSubImm { .. } | MInst::AluShift { .. } => {}
                MInst::VecBin { dst, lhs, rhs, .. } => {
                    if lhs == t || rhs == t {
                        return false;
                    }
                    if dst == t {
                        return true;
                    }
                }
                MInst::VecUn { dst, src, .. } => {
                    if src == t {
                        return false;
                    }
                    if dst == t {
                        return true;
                    }
                }
                MInst::VecTernary { dst, a, b, c, .. } => {
                    if a == t || b == t || c == t {
                        return false;
                    }
                    if dst == t {
                        return true;
                    }
                }
                MInst::VecXar { dst, lhs, rhs, .. } | MInst::VecPmull { dst, lhs, rhs } => {
                    if lhs == t || rhs == t {
                        return false;
                    }
                    if dst == t {
                        return true;
                    }
                }
                MInst::StrImm { src, size, .. } | MInst::StrSpill { src, size, .. } | MInst::StrSlot { src, size, .. } => {
                    if size.class() != RegClass::Gpr && src == t {
                        return false;
                    }
                }
                MInst::LdrImm { dst, size, .. } | MInst::LdrSpill { dst, size, .. } | MInst::LdrSlot { dst, size, .. } => {
                    if size.class() != RegClass::Gpr && dst == t {
                        return true;
                    }
                }
                _ => return false,
            }
        }
        false
    };

    for blk in &mut mf.blocks {
        let insts = &mut blk.insts;
        if insts.len() < 2 {
            continue;
        }
        let mut i = 0usize;
        let mut any = false;
        while i + 1 < insts.len() {
            // Pattern 0 (4-to-1 `XAR`): `eor t, a, b; ushr t1, t, #k; shl t2, t, #(64-k); orr d, t1, t2`
            // (either shift order, `VecElem::I64`) -> single 2-cycle `xar d.2d, a.2d, b.2d, #k`!
            if i + 3 < insts.len()
                && let MInst::VecBin { dst: t, op: VecBinOp::Xor, lhs: a, rhs: b, .. } = insts[i]
                && let MInst::VecUn { dst: u1, elem: VecElem::I64, op: op1, src: s1 } = insts[i + 1]
                && let MInst::VecUn { dst: u2, elem: VecElem::I64, op: op2, src: s2 } = insts[i + 2]
                && let MInst::VecBin { dst: d, op: VecBinOp::Or, lhs: ox, rhs: oy, .. } = insts[i + 3]
                && s1 == t
                && s2 == t
                && u1 != u2
                && u1 != t
                && ((ox == u1 && oy == u2) || (ox == u2 && oy == u1))
                && (d == t || (d == u1 && is_vec_dead(insts, i + 3, d, t) && is_vec_dead(insts, i + 3, d, u2))
                    || (d == u2 && is_vec_dead(insts, i + 3, d, t) && is_vec_dead(insts, i + 3, d, u1)))
            {
                let rot_amt = match (op1, op2) {
                    (VecUnOp::UShrImm(k1), VecUnOp::ShlImm(k2)) if k1 > 0 && k2 > 0 && k1 + k2 == 64 => Some(k1),
                    (VecUnOp::ShlImm(k1), VecUnOp::UShrImm(k2)) if k1 > 0 && k2 > 0 && k1 + k2 == 64 => Some(k2),
                    _ => None,
                };
                if let Some(amt) = rot_amt
                    && is_vec_dead(insts, i + 3, d, t)
                    && is_vec_dead(insts, i + 3, d, u1)
                    && is_vec_dead(insts, i + 3, d, u2)
                {
                    insts[i] = MInst::VecXar { dst: d, lhs: a, rhs: b, amt };
                    insts[i + 1] = MInst::Nop;
                    insts[i + 2] = MInst::Nop;
                    insts[i + 3] = MInst::Nop;
                    any = true;
                    i += 4;
                    continue;
                }
            }
            // Pattern 1 (3-to-1 `BCAX`): `not t1, c; and t2, t1, b; eor d, t2, a` -> `bcax d, a, b, c`
            if i + 2 < insts.len()
                && let MInst::VecUn { dst: t1, op: VecUnOp::Not, src: c, .. } = insts[i]
                && let MInst::VecBin { dst: t2, op: VecBinOp::And, lhs: x1, rhs: y1, .. } = insts[i + 1]
                && let MInst::VecBin { dst: d, op: VecBinOp::Xor, lhs: x2, rhs: y2, .. } = insts[i + 2]
                && t2 == t1
                && (x1 == t1 || y1 == t1)
                && (x2 == t2 || y2 == t2)
                && is_vec_dead(insts, i + 2, d, t2)
            {
                let b = if x1 == t1 { y1 } else { x1 };
                let a = if x2 == t2 { y2 } else { x2 };
                if b != t1 && a != t2 {
                    insts[i] = MInst::VecTernary { dst: d, op: VecTernaryOp::Bcax, a, b, c };
                    insts[i + 1] = MInst::Nop;
                    insts[i + 2] = MInst::Nop;
                    any = true;
                    i += 3;
                    continue;
                }
            }
            // Pattern 2 (2-to-1 `EOR3`): `eor t, a, b; eor d, t, c` -> `eor3 d, a, b, c`
            if let MInst::VecBin { dst: t, op: VecBinOp::Xor, lhs: a, rhs: b, .. } = insts[i]
                && let MInst::VecBin { dst: d, op: VecBinOp::Xor, lhs: x, rhs: y, .. } = insts[i + 1]
                && (x == t || y == t)
                && is_vec_dead(insts, i + 1, d, t)
            {
                let c = if x == t { y } else { x };
                if c != t {
                    insts[i] = MInst::VecTernary { dst: d, op: VecTernaryOp::Eor3, a, b, c };
                    insts[i + 1] = MInst::Nop;
                    any = true;
                    i += 2;
                    continue;
                }
            }
            // Pattern 3 (2-to-1 `BCAX` from `bic.16b`): `bic t, b, c; eor d, t, a` -> `bcax d, a, b, c`
            if let MInst::Neon2 { dst: t, lhs: b, rhs: c, word: 0x4E60_1C00 } = insts[i]
                && let MInst::VecBin { dst: d, op: VecBinOp::Xor, lhs: x, rhs: y, .. } = insts[i + 1]
                && (x == t || y == t)
                && is_vec_dead(insts, i + 1, d, t)
            {
                let a = if x == t { y } else { x };
                if a != t {
                    insts[i] = MInst::VecTernary { dst: d, op: VecTernaryOp::Bcax, a, b, c };
                    insts[i + 1] = MInst::Nop;
                    any = true;
                    i += 2;
                    continue;
                }
            }
            i += 1;
        }
        if any {
            insts.retain(|inst| !matches!(inst, MInst::Nop));
        }
    }
}

/// ARM64 `CCMP`/`CCMN` CFG Short-Circuit Synthesis (Wave 106):
/// Iteratively collapses 2..5+ chained short-circuit `&&` / `||` conditional branches into ONE single branch
/// (`cmp a, #k1; ccmp b, #k2, #nzcv, cond; b.cc target`) whenever the intermediate block `b1` has a single
/// predecessor (`b0`), is non-cold/non-lpad, shares a branch target `t_early` with `b0`, and contains ZERO
/// trapping/memory instructions (at most 1 pure flag-preserving register-only ALU op whose dst is dead at `t_early`).
fn synthesize_ccmp_chains_a64(mf: &mut MFunc) {
    let nb = mf.blocks.len();
    if nb < 3
        || !mf
            .blocks
            .iter()
            .any(|b| b.insts.iter().any(|i| matches!(i, MInst::BCond { .. })))
    {
        return;
    }
    let mut pred_count = vec![0u32; nb];
    let mut is_lpad = vec![false; nb];
    for (bi, blk) in mf.blocks.iter().enumerate() {
        if blk.insts.is_empty() {
            continue;
        }
        let mut falls = true;
        for inst in &blk.insts {
            match *inst {
                MInst::Jump(t) => {
                    if (t as usize) < nb {
                        pred_count[t as usize] += 1;
                    }
                    falls = false;
                }
                MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                    if (t as usize) < nb {
                        pred_count[t as usize] += 1;
                    }
                }
                MInst::Call { lpad: Some(lp), .. } => {
                    if (lp as usize) < nb {
                        is_lpad[lp as usize] = true;
                        pred_count[lp as usize] += 1;
                    }
                }
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap => {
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

    let mut live_in_opt: Option<Vec<u32>> = None;

    let is_jt = |insts: &[MInst]| -> bool {
        insts.len() >= 3
            && matches!(insts.last(), Some(MInst::Trap))
            && matches!(insts[insts.len() - 2], MInst::Jump(_))
    };

    #[derive(Clone, Copy)]
    enum B0Lead {
        FlagsAlreadySet,
        Cbz { reg: VReg, is64: bool },
        Tbz { reg: VReg, is64: bool, enc: u32 },
    }

    #[derive(Clone, Copy)]
    enum Cmp2 {
        Imm5 { is64: bool, is_cmn: bool, lhs: VReg, imm5: u8 },
        Imm12 { is64: bool, is_cmn: bool, lhs: VReg, imm12: u16 },
        Reg { is64: bool, lhs: VReg, rhs: VReg },
        TstImm { is64: bool, lhs: VReg, enc: u32 },
    }

    let find_scratch = |live_in: &[u32], avoid_r: u8, prefix: &[MInst], t_early: usize, b1: usize, cont_target: usize| -> Option<u8> {
        let live_mask = live_in[b1] | live_in[t_early] | live_in[cont_target];
        for cand in [16u8, 17u8] {
            if cand == avoid_r || (live_mask & (1u32 << cand)) != 0 {
                continue;
            }
            let mut touched = false;
            for p in prefix {
                for_each_gpr_use(p, |r| {
                    if r == cand {
                        touched = true;
                    }
                });
                for_each_phys_def(p, |r, is_gpr| {
                    if is_gpr && r == cand {
                        touched = true;
                    }
                });
            }
            if !touched {
                return Some(cand);
            }
        }
        None
    };

    for _round in 0..2 {
        let mut any_merged = false;
        for b0 in 0..nb {
            for _chain in 0..8 {
                if mf.blocks[b0].insts.is_empty() || mf.blocks[b0].is_cold || is_jt(&mf.blocks[b0].insts) {
                    break;
                }
                let next_ne_b0 = ((b0 + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty());
                let b0_insts = &mf.blocks[b0].insts;
                let len0 = b0_insts.len();
                // Parse trailing 2-way branch of `b0`: `(branch_idx, lead, cond1, t_cond1, t_fall1)`.
                let parse_b0_br = |inst: MInst, idx: usize, fall: usize| -> Option<(usize, B0Lead, Cond, usize, usize)> {
                    match inst {
                        MInst::BCond { cond, target } => Some((idx, B0Lead::FlagsAlreadySet, cond, target as usize, fall)),
                        MInst::Cbz { reg, is64, nonzero, target } if reg.is_phys() && reg.phys_num() < 31 => Some((
                            idx,
                            B0Lead::Cbz { reg, is64 },
                            if nonzero { Cond::Ne } else { Cond::Eq },
                            target as usize,
                            fall,
                        )),
                        MInst::Tbz { reg, bit, nonzero, target } if reg.is_phys() && reg.phys_num() < 31 && bit < 64 => {
                            let is64 = bit >= 32;
                            let enc = crate::isel::encode_logical_imm(1u64 << bit, is64)?;
                            Some((
                                idx,
                                B0Lead::Tbz { reg, is64, enc },
                                if nonzero { Cond::Ne } else { Cond::Eq },
                                target as usize,
                                fall,
                            ))
                        }
                        _ => None,
                    }
                };
                let parsed_b0 = if len0 >= 2
                    && let MInst::Jump(f) = b0_insts[len0 - 1]
                {
                    parse_b0_br(b0_insts[len0 - 2].clone(), len0 - 2, f as usize)
                } else if let Some(f) = next_ne_b0 {
                    parse_b0_br(b0_insts[len0 - 1].clone(), len0 - 1, f)
                } else {
                    None
                };
                let Some((br_idx, b0_lead, cond1, t_cond1, t_fall1)) = parsed_b0 else {
                    break;
                };
                if t_cond1 == t_fall1 || t_cond1 >= nb || t_fall1 >= nb {
                    break;
                }
                // For `BCond`, verify `b0` actually sets NZCV inside `b0[..br_idx]` with no intervening flag clobber/branch.
                if matches!(b0_lead, B0Lead::FlagsAlreadySet) {
                    let mut found_setter = false;
                    for k in (0..br_idx).rev() {
                        match b0_insts[k] {
                            MInst::CmpImm { .. }
                            | MInst::CmpReg { .. }
                            | MInst::CCmpImm { .. }
                            | MInst::CCmpReg { .. }
                            | MInst::TstImm { .. }
                            | MInst::TstReg { .. }
                            | MInst::FCmp { .. }
                            | MInst::AddSubFlags { .. }
                            | MInst::AddSubImmFlags { .. }
                            | MInst::AndsImm { .. }
                            | MInst::AndsReg { .. } => {
                                found_setter = true;
                                break;
                            }
                            ref mid if preserves_nzcv_for_tst_sink(mid) => {}
                            _ => break,
                        }
                    }
                    if !found_setter {
                        break;
                    }
                }

                // Try both orientations: `(t_early = t_cond1, b1 = t_fall1, exit_cond = cond1)` and swapped!
                let mut chosen: Option<(usize, usize, Cond, Vec<MInst>, Cmp2, Option<u8>, Cond, usize, usize)> = None;
                for (t_early, b1, exit_cond) in [
                    (t_cond1, t_fall1, cond1),
                    (t_fall1, t_cond1, cond1.invert()),
                ] {
                    if b1 == 0
                        || b1 == b0
                        || b1 == t_early
                        || pred_count[b1] != 1
                        || is_lpad[b1]
                        || mf.blocks[b1].is_cold
                        || mf.blocks[b1].insts.is_empty()
                        || is_jt(&mf.blocks[b1].insts)
                    {
                        continue;
                    }
                    let next_ne_b1 = ((b1 + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty());
                    let ins1 = &mf.blocks[b1].insts;
                    let parsed_b1 = match ins1.as_slice() {
                        [prefix @ .., MInst::CmpImm { is64, is_cmn, lhs, imm12 }, MInst::BCond { cond, target }]
                            if lhs.is_phys() && lhs.phys_num() < 31 && next_ne_b1.is_some() =>
                        {
                            let c2 = if *imm12 <= 31 {
                                Cmp2::Imm5 { is64: *is64, is_cmn: *is_cmn, lhs: *lhs, imm5: *imm12 as u8 }
                            } else {
                                Cmp2::Imm12 { is64: *is64, is_cmn: *is_cmn, lhs: *lhs, imm12: *imm12 }
                            };
                            Some((prefix, c2, *cond, *target as usize, next_ne_b1.unwrap(), false))
                        }
                        [
                            prefix @ ..,
                            MInst::CmpImm { is64, is_cmn, lhs, imm12 },
                            MInst::BCond { cond, target },
                            MInst::Jump(f),
                        ] if lhs.is_phys() && lhs.phys_num() < 31 => {
                            let c2 = if *imm12 <= 31 {
                                Cmp2::Imm5 { is64: *is64, is_cmn: *is_cmn, lhs: *lhs, imm5: *imm12 as u8 }
                            } else {
                                Cmp2::Imm12 { is64: *is64, is_cmn: *is_cmn, lhs: *lhs, imm12: *imm12 }
                            };
                            Some((prefix, c2, *cond, *target as usize, *f as usize, false))
                        }
                        [
                            prefix @ ..,
                            MInst::CmpReg { is64, lhs, rhs, shift: ShiftKind::Lsl, amt: 0 },
                            MInst::BCond { cond, target },
                        ] if lhs.is_phys()
                            && lhs.phys_num() < 31
                            && rhs.is_phys()
                            && (rhs.phys_num() < 31 || *rhs == PHYS_XZR)
                            && next_ne_b1.is_some() =>
                        {
                            Some((
                                prefix,
                                Cmp2::Reg { is64: *is64, lhs: *lhs, rhs: *rhs },
                                *cond,
                                *target as usize,
                                next_ne_b1.unwrap(),
                                false,
                            ))
                        }
                        [
                            prefix @ ..,
                            MInst::CmpReg { is64, lhs, rhs, shift: ShiftKind::Lsl, amt: 0 },
                            MInst::BCond { cond, target },
                            MInst::Jump(f),
                        ] if lhs.is_phys()
                            && lhs.phys_num() < 31
                            && rhs.is_phys()
                            && (rhs.phys_num() < 31 || *rhs == PHYS_XZR) =>
                        {
                            Some((
                                prefix,
                                Cmp2::Reg { is64: *is64, lhs: *lhs, rhs: *rhs },
                                *cond,
                                *target as usize,
                                *f as usize,
                                false,
                            ))
                        }
                        [
                            prefix @ ..,
                            MInst::TstImm { is64, lhs, enc },
                            MInst::BCond { cond: cond @ (Cond::Eq | Cond::Ne), target },
                        ] if lhs.is_phys() && lhs.phys_num() < 31 && next_ne_b1.is_some() => Some((
                            prefix,
                            Cmp2::TstImm { is64: *is64, lhs: *lhs, enc: *enc },
                            *cond,
                            *target as usize,
                            next_ne_b1.unwrap(),
                            false,
                        )),
                        [
                            prefix @ ..,
                            MInst::TstImm { is64, lhs, enc },
                            MInst::BCond { cond: cond @ (Cond::Eq | Cond::Ne), target },
                            MInst::Jump(f),
                        ] if lhs.is_phys() && lhs.phys_num() < 31 => Some((
                            prefix,
                            Cmp2::TstImm { is64: *is64, lhs: *lhs, enc: *enc },
                            *cond,
                            *target as usize,
                            *f as usize,
                            false,
                        )),
                        [prefix @ .., MInst::Cbz { reg, is64, nonzero, target }]
                            if reg.is_phys() && reg.phys_num() < 31 && next_ne_b1.is_some() =>
                        {
                            Some((
                                prefix,
                                Cmp2::Imm5 { is64: *is64, is_cmn: false, lhs: *reg, imm5: 0 },
                                if *nonzero { Cond::Ne } else { Cond::Eq },
                                *target as usize,
                                next_ne_b1.unwrap(),
                                true,
                            ))
                        }
                        [prefix @ .., MInst::Cbz { reg, is64, nonzero, target }, MInst::Jump(f)]
                            if reg.is_phys() && reg.phys_num() < 31 =>
                        {
                            Some((
                                prefix,
                                Cmp2::Imm5 { is64: *is64, is_cmn: false, lhs: *reg, imm5: 0 },
                                if *nonzero { Cond::Ne } else { Cond::Eq },
                                *target as usize,
                                *f as usize,
                                true,
                            ))
                        }
                        [prefix @ .., MInst::Tbz { reg, bit, nonzero, target }]
                            if reg.is_phys() && reg.phys_num() < 31 && *bit < 64 && next_ne_b1.is_some() =>
                        {
                            let is64 = *bit >= 32;
                            crate::isel::encode_logical_imm(1u64 << *bit, is64).map(|enc| {
                                (
                                    prefix,
                                    Cmp2::TstImm { is64, lhs: *reg, enc },
                                    if *nonzero { Cond::Ne } else { Cond::Eq },
                                    *target as usize,
                                    next_ne_b1.unwrap(),
                                    false,
                                )
                            })
                        }
                        [prefix @ .., MInst::Tbz { reg, bit, nonzero, target }, MInst::Jump(f)]
                            if reg.is_phys() && reg.phys_num() < 31 && *bit < 64 =>
                        {
                            let is64 = *bit >= 32;
                            crate::isel::encode_logical_imm(1u64 << *bit, is64).map(|enc| {
                                (
                                    prefix,
                                    Cmp2::TstImm { is64, lhs: *reg, enc },
                                    if *nonzero { Cond::Ne } else { Cond::Eq },
                                    *target as usize,
                                    *f as usize,
                                    false,
                                )
                            })
                        }
                        _ => None,
                    };
                    let Some((prefix, cmp2, cond2, t2, f2, b1_is_cbz)) = parsed_b1 else {
                        continue;
                    };
                    if t2 >= nb || f2 >= nb || t2 == f2 || t2 == b1 || f2 == b1 {
                        continue;
                    }
                    if t2 != t_early && f2 != t_early {
                        continue;
                    }
                    let cont_cand = if t2 == t_early { f2 } else { t2 };
                    let max_prefix = match cmp2 {
                        Cmp2::Imm12 { .. } | Cmp2::TstImm { .. } => 1,
                        _ => 2,
                    };
                    if prefix.len() > max_prefix
                        || (matches!(b0_lead, B0Lead::Cbz { .. }) && b1_is_cbz && !prefix.is_empty())
                    {
                        continue;
                    }
                    let scratch_opt = match cmp2 {
                        Cmp2::Imm12 { lhs, .. } | Cmp2::TstImm { lhs, .. } => {
                            let live_in = live_in_opt.get_or_insert_with(|| compute_live_in_gpr(mf));
                            let Some(s) = find_scratch(live_in, lhs.phys_num(), prefix, t_early, b1, cont_cand) else {
                                continue;
                            };
                            Some(s)
                        }
                        _ => None,
                    };
                    // Validate optional 1..=2 pure non-trapping flag-preserving register-only prefix ops
                    // (strictly NEVER speculating loads/stores/divs/calls, and every dst dead at `t_early`!).
                    let mut prefix_insts: Vec<MInst> = Vec::with_capacity(prefix.len());
                    let mut prefix_ok = true;
                    if !prefix.is_empty() {
                        let live_in = live_in_opt.get_or_insert_with(|| compute_live_in_gpr(mf));
                        for p0 in prefix {
                            let is_pure_alu = matches!(
                                p0,
                                MInst::Mov { class: RegClass::Gpr, .. }
                                    | MInst::MovImm { .. }
                                    | MInst::AddSubImm { .. }
                                    | MInst::AluShift { .. }
                                    | MInst::LogicImm { .. }
                                    | MInst::ShiftImm { .. }
                                    | MInst::Bitfield { .. }
                                    | MInst::BitfieldInsert { .. }
                                    | MInst::Extr { .. }
                                    | MInst::Extend { .. }
                                    | MInst::IntUn { .. }
                            );
                            if !is_pure_alu {
                                prefix_ok = false;
                                break;
                            }
                            for_each_phys_def(p0, |r, is_gpr| {
                                if !is_gpr || r >= 29 || (live_in[t_early] & (1u32 << r)) != 0 {
                                    prefix_ok = false;
                                }
                            });
                            if !prefix_ok {
                                break;
                            }
                            prefix_insts.push(p0.clone());
                        }
                    }
                    if !prefix_ok {
                        continue;
                    }
                    chosen = Some((t_early, b1, exit_cond, prefix_insts, cmp2, scratch_opt, cond2, t2, f2));
                    break;
                }

                let Some((t_early, b1, exit_cond, prefix_insts, cmp2, scratch_opt, cond2, t2, f2)) = chosen else {
                    break;
                };
                let (early_exit_cond, cont_target) = if t2 == t_early {
                    (cond2, f2)
                } else {
                    (cond2.invert(), t2)
                };
                let nzcv = early_exit_cond.nzcv_for(true);
                let cont_cond = exit_cond.invert();
                let next_after = ((b0 + 1)..nb).find(|&k| k != b1 && !mf.blocks[k].insts.is_empty());
                let (final_cond, final_t, final_f) = if next_after == Some(t_early) {
                    (early_exit_cond.invert(), cont_target, t_early)
                } else {
                    (early_exit_cond, t_early, cont_target)
                };

                mf.blocks[b0].insts.truncate(br_idx);
                match b0_lead {
                    B0Lead::FlagsAlreadySet => {}
                    B0Lead::Cbz { reg, is64 } => {
                        mf.blocks[b0].insts.push(MInst::CmpImm { is64, is_cmn: false, lhs: reg, imm12: 0 });
                    }
                    B0Lead::Tbz { reg, is64, enc } => {
                        mf.blocks[b0].insts.push(MInst::TstImm { is64, lhs: reg, enc });
                    }
                }
                mf.blocks[b0].insts.extend(prefix_insts);
                match cmp2 {
                    Cmp2::Imm5 { is64, is_cmn, lhs, imm5 } => {
                        mf.blocks[b0].insts.push(MInst::CCmpImm { is64, is_cmn, lhs, imm5, nzcv, cond: cont_cond });
                    }
                    Cmp2::Imm12 { is64, is_cmn, lhs, imm12 } => {
                        let s = VReg::phys(scratch_opt.unwrap());
                        mf.blocks[b0].insts.push(MInst::MovImm { dst: s, is64, val: imm12 as u64 });
                        mf.blocks[b0].insts.push(MInst::CCmpReg { is64, is_cmn, lhs, rhs: s, nzcv, cond: cont_cond });
                    }
                    Cmp2::Reg { is64, lhs, rhs } => {
                        mf.blocks[b0].insts.push(MInst::CCmpReg { is64, is_cmn: false, lhs, rhs, nzcv, cond: cont_cond });
                    }
                    Cmp2::TstImm { is64, lhs, enc } => {
                        let s = VReg::phys(scratch_opt.unwrap());
                        mf.blocks[b0].insts.push(MInst::LogicImm { dst: s, is64, op: AluOp::And, lhs, enc });
                        mf.blocks[b0].insts.push(MInst::CCmpImm {
                            is64,
                            is_cmn: false,
                            lhs: s,
                            imm5: 0,
                            nzcv,
                            cond: cont_cond,
                        });
                    }
                }
                mf.blocks[b0].insts.push(MInst::BCond { cond: final_cond, target: final_t as u32 });
                if next_after != Some(final_f) {
                    mf.blocks[b0].insts.push(MInst::Jump(final_f as u32));
                }
                mf.blocks[b1].insts.clear();
                pred_count[b1] = 0;
                pred_count[t_early] = pred_count[t_early].saturating_sub(1);
                any_merged = true;
            }
        }
        if !any_merged {
            break;
        }
    }
}

/// Post-regalloc ARM64 branchless `CSel`/`CSinc`/`CSinv`/`CSneg`/`FCSel` if-conversion (Wave 111):
/// - **Half-diamond**: `b0` branches on `skip_cond` to `join`, else executes `b1` (`pred_count == 1`, `1..=3` pure
///   non-trapping flag-preserving register-only ops) and unconditionally reaches `join` -> converts `b1` into
///   branchless `CSel`/`CSinc`/`CSinv`/`CSneg`/`FCSel` (reusing `x16`/`x17` scratch when live-at-join ALU needs it).
/// - **Full diamond**: `b0 -> {b1, b2} -> join` (`pred_count == 1` each, 1 pure `Mov`/`MovImm` to same `dst`) ->
///   single `CSel`/`CSinc`/`CSinv`/`Cset`/`FCSel`.
/// - **Sole-pred `join` merge**: when `join` now has `pred_count == 1`, merges `join` directly into `b0` so
///   sequential `if`s (`minmax_i32`) and single-block filtered loops (`multi_cond_filter`) fuse for `sched_a64`!
fn if_convert_a64(mf: &mut MFunc) {
    let nb = mf.blocks.len();
    if nb < 3 {
        return;
    }
    let is_jt = |insts: &[MInst]| -> bool {
        insts.len() >= 3
            && matches!(insts.last(), Some(MInst::Trap))
            && matches!(insts[insts.len() - 2], MInst::Jump(_))
    };

    #[derive(Clone, Copy)]
    enum B0Lead {
        FlagsAlreadySet,
        Cbz { reg: VReg, is64: bool },
        Tbz { reg: VReg, is64: bool, enc: u32 },
    }

    let pure_gpr_dst = |inst: &MInst| -> Option<VReg> {
        let d = match *inst {
            MInst::Mov { dst, class: RegClass::Gpr, .. }
            | MInst::MovImm { dst, .. }
            | MInst::AddSubImm { dst, .. }
            | MInst::AluShift { dst, .. }
            | MInst::AddExt { dst, .. }
            | MInst::LogicImm { dst, .. }
            | MInst::ShiftImm { dst, .. }
            | MInst::ShiftReg { dst, .. }
            | MInst::Bitfield { dst, .. }
            | MInst::Extr { dst, .. }
            | MInst::Extend { dst, .. }
            | MInst::IntUn { dst, .. }
            | MInst::Mul { dst, .. }
            | MInst::MAdd { dst, .. } => dst,
            _ => return None,
        };
        (d.is_phys() && d.phys_num() < 29).then_some(d)
    };

    let clone_with_gpr_dst = |inst: &MInst, nd: VReg| -> Option<MInst> {
        let mut c = inst.clone();
        match &mut c {
            MInst::Mov { dst, class: RegClass::Gpr, .. }
            | MInst::MovImm { dst, .. }
            | MInst::AddSubImm { dst, .. }
            | MInst::AluShift { dst, .. }
            | MInst::AddExt { dst, .. }
            | MInst::LogicImm { dst, .. }
            | MInst::ShiftImm { dst, .. }
            | MInst::ShiftReg { dst, .. }
            | MInst::Bitfield { dst, .. }
            | MInst::Extr { dst, .. }
            | MInst::Extend { dst, .. }
            | MInst::IntUn { dst, .. }
            | MInst::Mul { dst, .. }
            | MInst::MAdd { dst, .. } => *dst = nd,
            _ => return None,
        }
        Some(c)
    };

    let parse_uncond_to = |blocks: &[crate::isel::MBlock], bi: usize| -> Option<(usize, usize)> {
        let ins = &blocks[bi].insts;
        if ins.is_empty() || is_jt(ins) {
            return None;
        }
        // Reject any internal control-flow/call/ret/trap before the end.
        let body_len = match ins.last() {
            Some(MInst::Jump(t)) => {
                let target = *t as usize;
                let n = ins.len() - 1;
                if ins[..n].iter().any(|i| {
                    matches!(
                        i,
                        MInst::Jump(_)
                            | MInst::BCond { .. }
                            | MInst::Cbz { .. }
                            | MInst::Tbz { .. }
                            | MInst::Ret { .. }
                            | MInst::TailCall { .. }
                            | MInst::Call { .. }
                            | MInst::Trap
                    )
                }) {
                    return None;
                }
                return Some((n, target));
            }
            Some(MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap) => return None,
            _ => ins.len(),
        };
        if ins.iter().any(|i| {
            matches!(
                i,
                MInst::Jump(_)
                    | MInst::BCond { .. }
                    | MInst::Cbz { .. }
                    | MInst::Tbz { .. }
                    | MInst::Ret { .. }
                    | MInst::TailCall { .. }
                    | MInst::Call { .. }
                    | MInst::Trap
            )
        }) {
            return None;
        }
        let next_ne = ((bi + 1)..blocks.len()).find(|&k| !blocks[k].insts.is_empty())?;
        Some((body_len, next_ne))
    };

    for _round in 0..4 {
        let mut pred_count = vec![0u32; nb];
        let mut is_lpad = vec![false; nb];
        for (bi, blk) in mf.blocks.iter().enumerate() {
            if blk.insts.is_empty() {
                continue;
            }
            let mut falls = true;
            for inst in &blk.insts {
                match *inst {
                    MInst::Jump(t) => {
                        if (t as usize) < nb {
                            pred_count[t as usize] += 1;
                        }
                        falls = false;
                    }
                    MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                        if (t as usize) < nb {
                            pred_count[t as usize] += 1;
                        }
                    }
                    MInst::Call { lpad: Some(lp), .. } => {
                        if (lp as usize) < nb {
                            is_lpad[lp as usize] = true;
                            pred_count[lp as usize] += 1;
                        }
                    }
                    MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap => {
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
        let mut live_in_opt: Option<Vec<u32>> = None;
        let mut any_converted = false;

        for b0 in 0..nb {
            if mf.blocks[b0].insts.is_empty() || mf.blocks[b0].is_cold || is_jt(&mf.blocks[b0].insts) {
                continue;
            }
            let next_ne_b0 = ((b0 + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty());
            let b0_insts = &mf.blocks[b0].insts;
            let len0 = b0_insts.len();
            let parse_b0_br = |inst: MInst, idx: usize, fall: usize| -> Option<(usize, B0Lead, Cond, usize, usize)> {
                match inst {
                    MInst::BCond { cond, target } => Some((idx, B0Lead::FlagsAlreadySet, cond, target as usize, fall)),
                    MInst::Cbz { reg, is64, nonzero, target } if reg.is_phys() && reg.phys_num() < 31 => Some((
                        idx,
                        B0Lead::Cbz { reg, is64 },
                        if nonzero { Cond::Ne } else { Cond::Eq },
                        target as usize,
                        fall,
                    )),
                    MInst::Tbz { reg, bit, nonzero, target } if reg.is_phys() && reg.phys_num() < 31 && bit < 64 => {
                        let is64 = bit >= 32;
                        let enc = crate::isel::encode_logical_imm(1u64 << bit, is64)?;
                        Some((
                            idx,
                            B0Lead::Tbz { reg, is64, enc },
                            if nonzero { Cond::Ne } else { Cond::Eq },
                            target as usize,
                            fall,
                        ))
                    }
                    _ => None,
                }
            };
            let parsed_b0 = if len0 >= 2
                && let MInst::Jump(f) = b0_insts[len0 - 1]
            {
                parse_b0_br(b0_insts[len0 - 2].clone(), len0 - 2, f as usize)
            } else if let Some(f) = next_ne_b0 {
                parse_b0_br(b0_insts[len0 - 1].clone(), len0 - 1, f)
            } else {
                None
            };
            let Some((br_idx, b0_lead, cond1, t_cond1, t_fall1)) = parsed_b0 else {
                continue;
            };
            if t_cond1 == t_fall1 || t_cond1 >= nb || t_fall1 >= nb {
                continue;
            }
            if matches!(b0_lead, B0Lead::FlagsAlreadySet) {
                let mut found_setter = false;
                for k in (0..br_idx).rev() {
                    match b0_insts[k] {
                        MInst::CmpImm { .. }
                        | MInst::CmpReg { .. }
                        | MInst::CCmpImm { .. }
                        | MInst::CCmpReg { .. }
                        | MInst::TstImm { .. }
                        | MInst::TstReg { .. }
                        | MInst::FCmp { .. }
                        | MInst::AddSubFlags { .. }
                        | MInst::AddSubImmFlags { .. }
                        | MInst::AndsImm { .. }
                        | MInst::AndsReg { .. } => {
                            found_setter = true;
                            break;
                        }
                        ref mid if preserves_nzcv_for_tst_sink(mid) => {}
                        _ => break,
                    }
                }
                if !found_setter {
                    continue;
                }
            }

            // Helper: append `emitted`, clear dead arm blocks, and optionally merge sole-pred `join` into `b0`.
            let finish_rewrite = |mf: &mut MFunc,
                                  pred_count: &mut [u32],
                                  is_lpad: &[bool],
                                  b0: usize,
                                  br_idx: usize,
                                  b0_lead: B0Lead,
                                  emitted: Vec<MInst>,
                                  dead_arms: &[usize],
                                  join: usize| {
                mf.blocks[b0].insts.truncate(br_idx);
                match b0_lead {
                    B0Lead::FlagsAlreadySet => {}
                    B0Lead::Cbz { reg, is64 } => {
                        mf.blocks[b0].insts.push(MInst::CmpImm { is64, is_cmn: false, lhs: reg, imm12: 0 });
                    }
                    B0Lead::Tbz { reg, is64, enc } => {
                        mf.blocks[b0].insts.push(MInst::TstImm { is64, lhs: reg, enc });
                    }
                }
                mf.blocks[b0].insts.extend(emitted);
                for &arm in dead_arms {
                    mf.blocks[arm].insts.clear();
                    mf.blocks[arm].succs.clear();
                    pred_count[arm] = 0;
                }
                pred_count[join] = pred_count[join].saturating_sub(1);

                // If `join` now has `pred_count == 1` (only `b0`!), merge `join` directly into `b0`!
                if join != 0
                    && join != b0
                    && pred_count[join] == 1
                    && !is_lpad[join]
                    && !mf.blocks[join].is_cold
                    && !mf.blocks[join].insts.is_empty()
                    && !is_jt(&mf.blocks[join].insts)
                {
                    let join_falls = !matches!(
                        mf.blocks[join].insts.last(),
                        Some(MInst::Jump(_) | MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap)
                    );
                    let join_next_ne = ((join + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty());
                    let join_insts = std::mem::take(&mut mf.blocks[join].insts);
                    let join_succs = std::mem::take(&mut mf.blocks[join].succs);
                    mf.blocks[b0].insts.extend(join_insts);
                    mf.blocks[b0].succs = join_succs;
                    pred_count[join] = 0;
                    if join_falls {
                        let b0_next_after = ((b0 + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty());
                        if b0_next_after != join_next_ne
                            && let Some(nxt) = join_next_ne
                        {
                            mf.blocks[b0].insts.push(MInst::Jump(nxt as u32));
                        }
                    }
                } else {
                    let next_after = ((b0 + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty());
                    if next_after != Some(join) {
                        mf.blocks[b0].insts.push(MInst::Jump(join as u32));
                    }
                    mf.blocks[b0].succs = vec![join as u32];
                }
            };

            // 1. Try Half-Diamond: `(join = t_cond1, b1 = t_fall1, skip_cond = cond1)` and swapped!
            let mut half_match: Option<(usize, usize, Vec<MInst>)> = None;
            for (join, b1, skip_cond) in [(t_cond1, t_fall1, cond1), (t_fall1, t_cond1, cond1.invert())] {
                if b1 == 0
                    || b1 == b0
                    || b1 == join
                    || pred_count[b1] != 1
                    || is_lpad[b1]
                    || mf.blocks[b1].is_cold
                {
                    continue;
                }
                let Some((body_len, b1_tgt)) = parse_uncond_to(&mf.blocks, b1) else {
                    continue;
                };
                if b1_tgt != join || !(1..=3).contains(&body_len) {
                    continue;
                }
                let body = &mf.blocks[b1].insts[..body_len];

                // Single FPR move half-diamond (`if cond { f_dst = f_src; }` -> `fcsel dD, dD, dS, skip_cond`).
                if body_len == 1
                    && let MInst::Mov { dst, src, class: RegClass::Fpr } = body[0]
                    && dst.is_phys()
                    && src.is_phys()
                    && dst.phys_num() < 32
                    && src.phys_num() < 32
                {
                    half_match = Some((
                        b1,
                        join,
                        vec![MInst::FCSel { dst, is64: true, cond: skip_cond, tval: dst, fval: src }],
                    ));
                    break;
                }

                // Pure GPR body (1..=3 insts): pick an optional dead scratch GPR in `[x16, x17]`.
                let live_in = live_in_opt.get_or_insert_with(|| compute_live_in_gpr(mf));
                let live_mask = live_in[b1] | live_in[join];
                let scratch_opt = [16u8, 17u8].into_iter().find(|&cand| {
                    if (live_mask & (1u32 << cand)) != 0 {
                        return false;
                    }
                    for inst in body {
                        let mut touched = false;
                        for_each_gpr_use(inst, |r| {
                            if r == cand {
                                touched = true;
                            }
                        });
                        for_each_phys_def(inst, |r, is_gpr| {
                            if is_gpr && r == cand {
                                touched = true;
                            }
                        });
                        if touched {
                            return false;
                        }
                    }
                    true
                });

                let mut emitted: Vec<MInst> = Vec::with_capacity(5);
                let mut ok = true;
                for inst in body {
                    let Some(dst) = pure_gpr_dst(inst) else {
                        ok = false;
                        break;
                    };
                    let d_live = (live_in[join] & (1u32 << dst.phys_num())) != 0;
                    if !d_live {
                        emitted.push(inst.clone());
                        continue;
                    }
                    // Direct 0-scratch 1-insn ARM64 conditional select/inc/inv/neg when exact on all 64 bits:
                    let direct = match *inst {
                        MInst::Mov { dst: d, src, class: RegClass::Gpr }
                            if src.is_phys() && (src.phys_num() < 31 || src == PHYS_XZR) =>
                        {
                            Some(MInst::CSel { dst: d, is64: true, op: CsOp::Csel, cond: skip_cond, tval: d, fval: src })
                        }
                        MInst::AddSubImm { dst: d, is64: true, is_sub: false, lhs, imm12: 1, shift12: false }
                            if lhs == d =>
                        {
                            Some(MInst::CSel { dst: d, is64: true, op: CsOp::Csinc, cond: skip_cond, tval: d, fval: d })
                        }
                        MInst::IntUn { dst: d, is64: true, op: IntUnOp::Not, src, .. }
                            if src.is_phys() && (src.phys_num() < 31 || src == PHYS_XZR) =>
                        {
                            Some(MInst::CSel { dst: d, is64: true, op: CsOp::Csinv, cond: skip_cond, tval: d, fval: src })
                        }
                        MInst::IntUn { dst: d, is64: true, op: IntUnOp::Neg, src, .. }
                            if src.is_phys() && (src.phys_num() < 31 || src == PHYS_XZR) =>
                        {
                            Some(MInst::CSel { dst: d, is64: true, op: CsOp::Csneg, cond: skip_cond, tval: d, fval: src })
                        }
                        MInst::MovImm { dst: d, is64: true, val: 0 } => {
                            Some(MInst::CSel {
                                dst: d,
                                is64: true,
                                op: CsOp::Csel,
                                cond: skip_cond,
                                tval: d,
                                fval: PHYS_XZR,
                            })
                        }
                        MInst::MovImm { dst: d, is64: true, val: 1 } => {
                            Some(MInst::CSel {
                                dst: d,
                                is64: true,
                                op: CsOp::Csinc,
                                cond: skip_cond,
                                tval: d,
                                fval: PHYS_XZR,
                            })
                        }
                        MInst::MovImm { dst: d, is64: true, val: u64::MAX } => {
                            Some(MInst::CSel {
                                dst: d,
                                is64: true,
                                op: CsOp::Csinv,
                                cond: skip_cond,
                                tval: d,
                                fval: PHYS_XZR,
                            })
                        }
                        _ => None,
                    };
                    if let Some(d_inst) = direct {
                        emitted.push(d_inst);
                    } else if let Some(s) = scratch_opt
                        && let Some(to_s) = clone_with_gpr_dst(inst, VReg::phys(s))
                    {
                        emitted.push(to_s);
                        emitted.push(MInst::CSel {
                            dst,
                            is64: true,
                            op: CsOp::Csel,
                            cond: skip_cond,
                            tval: dst,
                            fval: VReg::phys(s),
                        });
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && emitted.len() <= 5 {
                    half_match = Some((b1, join, emitted));
                    break;
                }
            }
            if let Some((b1, join, emitted)) = half_match {
                finish_rewrite(mf, &mut pred_count, &is_lpad, b0, br_idx, b0_lead, emitted, &[b1], join);
                any_converted = true;
                continue;
            }

            // 2. Try Full Diamond: `b0` branches on `cond1` to `b_t = t_cond1` else `b_f = t_fall1`,
            //    both `b_t` & `b_f` have `pred_count == 1`, `1..=2` pure GPR/FPR insts (total `<= 3`) writing the
            //    same `dst`, and share `join` -> 1-insn `CSel`/`CSinc`/`CSinv`/`CSneg`/`FCSel`/`Cset` or 2–3-op pure `CSel`!
            let (b_t, b_f) = (t_cond1, t_fall1);
            if b_t != 0
                && b_f != 0
                && b_t != b0
                && b_f != b0
                && pred_count[b_t] == 1
                && pred_count[b_f] == 1
                && !is_lpad[b_t]
                && !is_lpad[b_f]
                && !mf.blocks[b_t].is_cold
                && !mf.blocks[b_f].is_cold
                && let Some((len_t, jt)) = parse_uncond_to(&mf.blocks, b_t)
                && let Some((len_f, jf)) = parse_uncond_to(&mf.blocks, b_f)
                && (1..=2).contains(&len_t)
                && (1..=2).contains(&len_f)
                && len_t + len_f <= 3
                && jt == jf
                && jt != b_t
                && jt != b_f
            {
                let join = jt;
                let body_t = &mf.blocks[b_t].insts[..len_t];
                let body_f = &mf.blocks[b_f].insts[..len_f];
                let live_in = live_in_opt.get_or_insert_with(|| compute_live_in_gpr(mf));
                let live_mask = live_in[b_t] | live_in[b_f] | live_in[join];
                let free_scratches: Vec<u8> = [16u8, 17u8]
                    .into_iter()
                    .filter(|&c| {
                        if (live_mask & (1u32 << c)) != 0 {
                            return false;
                        }
                        let mut touched = false;
                        for inst in body_t.iter().chain(body_f.iter()) {
                            for_each_gpr_use(inst, |r| {
                                if r == c {
                                    touched = true;
                                }
                            });
                            for_each_phys_def(inst, |r, is_gpr| {
                                if is_gpr && r == c {
                                    touched = true;
                                }
                            });
                        }
                        !touched
                    })
                    .collect();
                let mut diamond_emitted: Option<Vec<MInst>> = if len_t == 1 && len_f == 1 {
                    let (it, if_) = (&body_t[0], &body_f[0]);
                    match (it, if_) {
                        (
                            &MInst::Mov { dst: dt, src: st, class: RegClass::Gpr },
                            &MInst::Mov { dst: df, src: sf, class: RegClass::Gpr },
                        ) if dt == df
                            && dt.is_phys()
                            && dt.phys_num() < 29
                            && st.is_phys()
                            && (st.phys_num() < 31 || st == PHYS_XZR)
                            && sf.is_phys()
                            && (sf.phys_num() < 31 || sf == PHYS_XZR) =>
                        {
                            Some(vec![MInst::CSel {
                                dst: dt,
                                is64: true,
                                op: CsOp::Csel,
                                cond: cond1,
                                tval: st,
                                fval: sf,
                            }])
                        }
                        (
                            &MInst::Mov { dst: dt, src: st, class: RegClass::Fpr },
                            &MInst::Mov { dst: df, src: sf, class: RegClass::Fpr },
                        ) if dt == df
                            && dt.is_phys()
                            && dt.phys_num() < 32
                            && st.is_phys()
                            && st.phys_num() < 32
                            && sf.is_phys()
                            && sf.phys_num() < 32 =>
                        {
                            Some(vec![MInst::FCSel { dst: dt, is64: true, cond: cond1, tval: st, fval: sf }])
                        }
                        (
                            &MInst::MovImm { dst: dt, is64: t64, val: vt },
                            &MInst::MovImm { dst: df, is64: f64, val: vf },
                        ) if dt == df && dt.is_phys() && dt.phys_num() < 29 => {
                            let mask_t = if t64 { u64::MAX } else { 0xFFFF_FFFF };
                            let mask_f = if f64 { u64::MAX } else { 0xFFFF_FFFF };
                            let (ct, cf) = (vt & mask_t, vf & mask_f);
                            if ct == 1 && cf == 0 {
                                Some(vec![MInst::Cset { dst: dt, cond: cond1 }])
                            } else if ct == 0 && cf == 1 {
                                Some(vec![MInst::Cset { dst: dt, cond: cond1.invert() }])
                            } else if free_scratches.len() >= 2 {
                                let (s1, s2) = (VReg::phys(free_scratches[0]), VReg::phys(free_scratches[1]));
                                Some(vec![
                                    MInst::MovImm { dst: s1, is64: t64, val: ct },
                                    MInst::MovImm { dst: s2, is64: f64, val: cf },
                                    MInst::CSel {
                                        dst: dt,
                                        is64: true,
                                        op: CsOp::Csel,
                                        cond: cond1,
                                        tval: s1,
                                        fval: s2,
                                    },
                                ])
                            } else {
                                None
                            }
                        }
                        (
                            &MInst::Mov { dst: dt, src: st, class: RegClass::Gpr },
                            &MInst::MovImm { dst: df, is64: f64, val: vf },
                        ) if dt == df
                            && dt.is_phys()
                            && dt.phys_num() < 29
                            && st.is_phys()
                            && (st.phys_num() < 31 || st == PHYS_XZR) =>
                        {
                            let cf = if f64 { vf } else { vf & 0xFFFF_FFFF };
                            if cf == 0 {
                                Some(vec![MInst::CSel {
                                    dst: dt,
                                    is64: true,
                                    op: CsOp::Csel,
                                    cond: cond1,
                                    tval: st,
                                    fval: PHYS_XZR,
                                }])
                            } else if cf == 1 {
                                Some(vec![MInst::CSel {
                                    dst: dt,
                                    is64: true,
                                    op: CsOp::Csinc,
                                    cond: cond1,
                                    tval: st,
                                    fval: PHYS_XZR,
                                }])
                            } else if f64 && cf == u64::MAX {
                                Some(vec![MInst::CSel {
                                    dst: dt,
                                    is64: true,
                                    op: CsOp::Csinv,
                                    cond: cond1,
                                    tval: st,
                                    fval: PHYS_XZR,
                                }])
                            } else if let Some(&s) = free_scratches.first() {
                                Some(vec![
                                    MInst::MovImm { dst: VReg::phys(s), is64: f64, val: cf },
                                    MInst::CSel {
                                        dst: dt,
                                        is64: true,
                                        op: CsOp::Csel,
                                        cond: cond1,
                                        tval: st,
                                        fval: VReg::phys(s),
                                    },
                                ])
                            } else {
                                None
                            }
                        }
                        (
                            &MInst::MovImm { dst: dt, is64: t64, val: vt },
                            &MInst::Mov { dst: df, src: sf, class: RegClass::Gpr },
                        ) if dt == df
                            && dt.is_phys()
                            && dt.phys_num() < 29
                            && sf.is_phys()
                            && (sf.phys_num() < 31 || sf == PHYS_XZR) =>
                        {
                            let ct = if t64 { vt } else { vt & 0xFFFF_FFFF };
                            if ct == 0 {
                                Some(vec![MInst::CSel {
                                    dst: dt,
                                    is64: true,
                                    op: CsOp::Csel,
                                    cond: cond1.invert(),
                                    tval: sf,
                                    fval: PHYS_XZR,
                                }])
                            } else if ct == 1 {
                                Some(vec![MInst::CSel {
                                    dst: dt,
                                    is64: true,
                                    op: CsOp::Csinc,
                                    cond: cond1.invert(),
                                    tval: sf,
                                    fval: PHYS_XZR,
                                }])
                            } else if t64 && ct == u64::MAX {
                                Some(vec![MInst::CSel {
                                    dst: dt,
                                    is64: true,
                                    op: CsOp::Csinv,
                                    cond: cond1.invert(),
                                    tval: sf,
                                    fval: PHYS_XZR,
                                }])
                            } else if let Some(&s) = free_scratches.first() {
                                Some(vec![
                                    MInst::MovImm { dst: VReg::phys(s), is64: t64, val: ct },
                                    MInst::CSel {
                                        dst: dt,
                                        is64: true,
                                        op: CsOp::Csel,
                                        cond: cond1,
                                        tval: VReg::phys(s),
                                        fval: sf,
                                    },
                                ])
                            } else {
                                None
                            }
                        }
                        // Wave 118: 1-insn `CSinc`/`CSinv`/`CSneg` full diamonds (`if c { d = a } else { d = b+1 / !b / -b }`
                        // and swapped polarity)!
                        (
                            &MInst::Mov { dst: dt, src: st, class: RegClass::Gpr },
                            &MInst::AddSubImm { dst: df, is64: true, is_sub: false, lhs: sf, imm12: 1, shift12: false },
                        ) if dt == df
                            && dt.is_phys()
                            && dt.phys_num() < 29
                            && st.is_phys()
                            && (st.phys_num() < 31 || st == PHYS_XZR)
                            && sf.is_phys()
                            && sf.phys_num() < 31 =>
                        {
                            Some(vec![MInst::CSel {
                                dst: dt,
                                is64: true,
                                op: CsOp::Csinc,
                                cond: cond1,
                                tval: st,
                                fval: sf,
                            }])
                        }
                        (
                            &MInst::AddSubImm { dst: dt, is64: true, is_sub: false, lhs: st, imm12: 1, shift12: false },
                            &MInst::Mov { dst: df, src: sf, class: RegClass::Gpr },
                        ) if dt == df
                            && dt.is_phys()
                            && dt.phys_num() < 29
                            && sf.is_phys()
                            && (sf.phys_num() < 31 || sf == PHYS_XZR)
                            && st.is_phys()
                            && st.phys_num() < 31 =>
                        {
                            Some(vec![MInst::CSel {
                                dst: dt,
                                is64: true,
                                op: CsOp::Csinc,
                                cond: cond1.invert(),
                                tval: sf,
                                fval: st,
                            }])
                        }
                        (
                            &MInst::Mov { dst: dt, src: st, class: RegClass::Gpr },
                            &MInst::IntUn { dst: df, is64: true, op: uo @ (IntUnOp::Not | IntUnOp::Neg), src: sf, .. },
                        ) if dt == df
                            && dt.is_phys()
                            && dt.phys_num() < 29
                            && st.is_phys()
                            && (st.phys_num() < 31 || st == PHYS_XZR)
                            && sf.is_phys()
                            && (sf.phys_num() < 31 || sf == PHYS_XZR) =>
                        {
                            Some(vec![MInst::CSel {
                                dst: dt,
                                is64: true,
                                op: if uo == IntUnOp::Not { CsOp::Csinv } else { CsOp::Csneg },
                                cond: cond1,
                                tval: st,
                                fval: sf,
                            }])
                        }
                        (
                            &MInst::IntUn { dst: dt, is64: true, op: uo @ (IntUnOp::Not | IntUnOp::Neg), src: st, .. },
                            &MInst::Mov { dst: df, src: sf, class: RegClass::Gpr },
                        ) if dt == df
                            && dt.is_phys()
                            && dt.phys_num() < 29
                            && sf.is_phys()
                            && (sf.phys_num() < 31 || sf == PHYS_XZR)
                            && st.is_phys()
                            && (st.phys_num() < 31 || st == PHYS_XZR) =>
                        {
                            Some(vec![MInst::CSel {
                                dst: dt,
                                is64: true,
                                op: if uo == IntUnOp::Not { CsOp::Csinv } else { CsOp::Csneg },
                                cond: cond1.invert(),
                                tval: sf,
                                fval: st,
                            }])
                        }
                        _ => None,
                    }
                } else {
                    None
                };

                // Wave 118: General 2–3-op pure GPR full diamond (`len_t in 1..=2`, `len_f in 1..=2`, `len_t + len_f <= 3`)
                // writing the same `dst`: compute pure arm(s) into dead scratch `x16`/`x17` and merge with 1 `CSel`!
                if diamond_emitted.is_none()
                    && let Some(dt) = pure_gpr_dst(&body_t[len_t - 1])
                    && let Some(df) = pure_gpr_dst(&body_f[len_f - 1])
                    && dt == df
                    && dt.phys_num() < 29
                    && body_t[..len_t - 1].iter().all(|inst| pure_gpr_dst(inst).is_some())
                    && body_f[..len_f - 1].iter().all(|inst| pure_gpr_dst(inst).is_some())
                {
                    let mut uses_t = 0u32;
                    let mut uses_f = 0u32;
                    for inst in body_t {
                        for_each_gpr_use(inst, |r| {
                            if r < 31 {
                                uses_t |= 1u32 << r;
                            }
                        });
                    }
                    for inst in body_f {
                        for_each_gpr_use(inst, |r| {
                            if r < 31 {
                                uses_f |= 1u32 << r;
                            }
                        });
                    }
                    let mut pre_defs_t = 0u32;
                    let mut pre_ok = true;
                    for inst in &body_t[..len_t - 1] {
                        let td = pure_gpr_dst(inst).unwrap().phys_num();
                        if td == dt.phys_num() || (live_in[join] & (1u32 << td)) != 0 || (uses_f & (1u32 << td)) != 0 {
                            pre_ok = false;
                            break;
                        }
                        pre_defs_t |= 1u32 << td;
                    }
                    for inst in &body_f[..len_f - 1] {
                        let fd = pure_gpr_dst(inst).unwrap().phys_num();
                        if fd == dt.phys_num()
                            || (live_in[join] & (1u32 << fd)) != 0
                            || (uses_t & (1u32 << fd)) != 0
                            || (pre_defs_t & (1u32 << fd)) != 0
                        {
                            pre_ok = false;
                            break;
                        }
                    }
                    if pre_ok {
                        let direct_mov = |body: &[MInst]| -> Option<VReg> {
                            if body.len() == 1
                                && let MInst::Mov { src, class: RegClass::Gpr, .. } = body[0]
                                && src.is_phys()
                                && (src.phys_num() < 31 || src == PHYS_XZR)
                            {
                                Some(src)
                            } else {
                                None
                            }
                        };
                        let mut scratch_idx = 0usize;
                        let mut em: Vec<MInst> = Vec::with_capacity(4);
                        let rt_opt = if let Some(sr) = direct_mov(body_t) {
                            Some(sr)
                        } else if let Some(&s) = free_scratches.get(scratch_idx)
                            && let Some(last_s) = clone_with_gpr_dst(&body_t[len_t - 1], VReg::phys(s))
                        {
                            scratch_idx += 1;
                            em.extend_from_slice(&body_t[..len_t - 1]);
                            em.push(last_s);
                            Some(VReg::phys(s))
                        } else {
                            None
                        };
                        let rf_opt = if rt_opt.is_none() {
                            None
                        } else if let Some(sr) = direct_mov(body_f) {
                            Some(sr)
                        } else if let Some(&s) = free_scratches.get(scratch_idx)
                            && let Some(last_s) = clone_with_gpr_dst(&body_f[len_f - 1], VReg::phys(s))
                        {
                            em.extend_from_slice(&body_f[..len_f - 1]);
                            em.push(last_s);
                            Some(VReg::phys(s))
                        } else {
                            None
                        };
                        if let (Some(rt), Some(rf)) = (rt_opt, rf_opt) {
                            em.push(MInst::CSel {
                                dst: dt,
                                is64: true,
                                op: CsOp::Csel,
                                cond: cond1,
                                tval: rt,
                                fval: rf,
                            });
                            diamond_emitted = Some(em);
                        }
                    }
                }
                if let Some(emitted) = diamond_emitted {
                    finish_rewrite(mf, &mut pred_count, &is_lpad, b0, br_idx, b0_lead, emitted, &[b_t, b_f], join);
                    any_converted = true;
                }
            }
        }
        if !any_converted {
            break;
        }
    }
}

/// Tail-duplicates tiny hot loop latch blocks (`2..=7` pure non-call insts ending in a single backward branch
/// to loop header `hdr <= latch`) into hot same-loop arms ending in `Jump(latch)` (e.g. `enum_dispatch_16`
/// switch arms), eliminating 1 taken unconditional `b bb_latch` per iteration and enabling `sched_a64` + `subs+b.ne`!
fn tail_dup_loop_latches_a64(mf: &mut MFunc) {
    let nb = mf.blocks.len();
    if nb < 4 || !mf.blocks.iter().any(|b| b.loop_depth >= 1 && !b.is_cold) {
        return;
    }
    let is_jt = |insts: &[MInst]| -> bool {
        insts.len() >= 3
            && matches!(insts.last(), Some(MInst::Trap))
            && matches!(insts[insts.len() - 2], MInst::Jump(_))
    };
    let mut is_lpad = vec![false; nb];
    for blk in &mf.blocks {
        for inst in &blk.insts {
            if let MInst::Call { lpad: Some(lp), .. } = *inst
                && (lp as usize) < nb
            {
                is_lpad[lp as usize] = true;
            }
        }
    }

    for latch in 1..nb {
        let blk = &mf.blocks[latch];
        if blk.is_cold || is_lpad[latch] || blk.loop_depth == 0 || is_jt(&blk.insts) {
            continue;
        }
        let len = blk.insts.len();
        if !(2..=7).contains(&len) {
            continue;
        }
        // Parse either:
        //   (a) `[body @ .., cond_br(hdr), Jump(exit)]` or `[body @ .., cond_br(hdr)]` (falling through to `exit`), OR
        //   (b) `[body @ .., cond_br(exit), Jump(hdr)]` (exit-branch + backedge `Jump(hdr)`).
        let next_ne_latch = ((latch + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty());
        let (body_end, hdr, exit_bb, needs_explicit_exit) = match blk.insts.last() {
            Some(&MInst::Jump(j_tgt)) if len >= 2 => {
                let c_tgt = match blk.insts[len - 2] {
                    MInst::BCond { target, .. } | MInst::Cbz { target, .. } | MInst::Tbz { target, .. } => {
                        target as usize
                    }
                    _ => continue,
                };
                let jt = j_tgt as usize;
                if c_tgt < latch && c_tgt < nb && mf.blocks[c_tgt].loop_depth >= blk.loop_depth {
                    (len - 2, c_tgt, jt, false)
                } else if jt < latch && jt < nb && mf.blocks[jt].loop_depth >= blk.loop_depth {
                    (len - 2, jt, c_tgt, false)
                } else {
                    continue;
                }
            }
            Some(&MInst::BCond { target, .. } | &MInst::Cbz { target, .. } | &MInst::Tbz { target, .. }) => {
                let Some(ex) = next_ne_latch else {
                    continue;
                };
                (len - 1, target as usize, ex, true)
            }
            _ => continue,
        };
        // Must be a true loop backedge to an enclosing header (`hdr < latch`, `depth >= latch.depth`)!
        if hdr >= latch || hdr >= nb || exit_bb >= nb || hdr == exit_bb || mf.blocks[hdr].loop_depth < blk.loop_depth {
            continue;
        }
        // Verify `body` contains zero calls, control flow, atomics, or bulk ops.
        let body_ok = blk.insts[..body_end].iter().all(|inst| {
            !matches!(
                inst,
                MInst::Call { .. }
                    | MInst::TailCall { .. }
                    | MInst::TlsAddr { .. }
                    | MInst::ParCopy(_)
                    | MInst::SlotCopy { .. }
                    | MInst::MemCpy { .. }
                    | MInst::AtomicLoad { .. }
                    | MInst::AtomicStore { .. }
                    | MInst::AtomicRmw { .. }
                    | MInst::AtomicCas { .. }
                    | MInst::Fence { .. }
                    | MInst::Jump(_)
                    | MInst::BCond { .. }
                    | MInst::Cbz { .. }
                    | MInst::Tbz { .. }
                    | MInst::Ret { .. }
                    | MInst::Trap
            )
        });
        if !body_ok {
            continue;
        }
        let latch_depth = blk.loop_depth;
        let dup_words = len + usize::from(needs_explicit_exit);
        let mut dup_arms: Vec<usize> = Vec::new();
        for p in 0..nb {
            if p == latch || mf.blocks[p].is_cold || mf.blocks[p].loop_depth != latch_depth {
                continue;
            }
            let pins = &mf.blocks[p].insts;
            if !pins.is_empty() && !is_jt(pins) && matches!(pins.last(), Some(&MInst::Jump(t)) if t as usize == latch) {
                dup_arms.push(p);
            }
        }
        if dup_arms.len() < 2 || dup_arms.len() > 16 || dup_arms.len() * dup_words > 96 {
            continue;
        }

        let mut latch_seq = mf.blocks[latch].insts.clone();
        if needs_explicit_exit {
            latch_seq.push(MInst::Jump(exit_bb as u32));
        }
        // Normalize duplicated latch polarity so the hot backedge `hdr` is ALWAYS the conditional branch
        // (`[cond_br(hdr), Jump(exit)]` -> 1 branch/iter on every switch arm!).
        if latch_seq.len() >= 2 && matches!(latch_seq.last(), Some(&MInst::Jump(jt)) if jt as usize == hdr) {
            let l = latch_seq.len();
            match latch_seq[l - 2] {
                MInst::BCond { cond, target } if target as usize == exit_bb => {
                    latch_seq[l - 2] = MInst::BCond { cond: cond.invert(), target: hdr as u32 };
                    latch_seq[l - 1] = MInst::Jump(exit_bb as u32);
                }
                MInst::Cbz { reg, is64, nonzero, target } if target as usize == exit_bb => {
                    latch_seq[l - 2] = MInst::Cbz { reg, is64, nonzero: !nonzero, target: hdr as u32 };
                    latch_seq[l - 1] = MInst::Jump(exit_bb as u32);
                }
                MInst::Tbz { reg, bit, nonzero, target } if target as usize == exit_bb => {
                    latch_seq[l - 2] = MInst::Tbz { reg, bit, nonzero: !nonzero, target: hdr as u32 };
                    latch_seq[l - 1] = MInst::Jump(exit_bb as u32);
                }
                _ => {}
            }
        }

        for &p in &dup_arms {
            mf.blocks[p].insts.pop(); // remove `Jump(latch)`
            mf.blocks[p].insts.extend(latch_seq.iter().cloned());
            mf.blocks[p].succs.retain(|&s| s as usize != latch);
            if !mf.blocks[p].succs.contains(&(hdr as u32)) {
                mf.blocks[p].succs.push(hdr as u32);
            }
            if !mf.blocks[p].succs.contains(&(exit_bb as u32)) {
                mf.blocks[p].succs.push(exit_bb as u32);
            }
        }

        // Check if `latch` is now completely unreferenced (including fallthrough from previous non-empty block!).
        let prev_ne = (0..latch).rev().find(|&k| !mf.blocks[k].insts.is_empty());
        let mut still_ref = prev_ne.is_some_and(|p| {
            !matches!(
                mf.blocks[p].insts.last(),
                Some(MInst::Jump(_) | MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap)
            )
        });
        if !still_ref {
            'scan: for (bi, b) in mf.blocks.iter().enumerate() {
                if bi == latch {
                    continue;
                }
                for inst in &b.insts {
                    let hits = match *inst {
                        MInst::Jump(t) | MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                            t as usize == latch
                        }
                        MInst::Call { lpad: Some(lp), .. } => lp as usize == latch,
                        _ => false,
                    };
                    if hits {
                        still_ref = true;
                        break 'scan;
                    }
                }
            }
        }
        if !still_ref {
            mf.blocks[latch].insts.clear();
            mf.blocks[latch].succs.clear();
        }
        // Clean up any trailing fallthrough `Jump(next_ne)` exposed on duplicated arms.
        for &p in &dup_arms {
            let next_ne_p = ((p + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty());
            if let Some(nxt) = next_ne_p
                && matches!(mf.blocks[p].insts.last(), Some(&MInst::Jump(t)) if t as usize == nxt)
            {
                mf.blocks[p].insts.pop();
            }
        }
    }
}

/// Deletes a redundant leading `CmpImm` at the start of any non-lpad block `bi` whose SOLE predecessor `p < bi`
/// already exited with identical NZCV flags (including cross-width 32/64-bit `CmpImm` when `zext_bits[lhs] <= 31`).
fn eliminate_cross_block_redundant_cmp_a64(mf: &mut MFunc, slot_offs: &[u32]) {
    let nb = mf.blocks.len();
    if nb < 2
        || !mf.blocks[1..]
            .iter()
            .any(|b| b.insts.iter().take(4).any(|i| matches!(i, MInst::CmpImm { .. })))
    {
        return;
    }
    let mut pred_count = vec![0u32; nb];
    let mut sole_pred = vec![usize::MAX; nb];
    let mut is_lpad = vec![false; nb];
    for (bi, blk) in mf.blocks.iter().enumerate() {
        if blk.insts.is_empty() {
            continue;
        }
        let mut falls_through = true;
        let mut add_edge = |t: usize| {
            if t < nb {
                pred_count[t] += 1;
                sole_pred[t] = bi;
            }
        };
        for inst in &blk.insts {
            match *inst {
                MInst::Jump(t) => {
                    add_edge(t as usize);
                    falls_through = false;
                }
                MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                    add_edge(t as usize);
                }
                MInst::Call { lpad: Some(lp), .. } => {
                    let lpi = lp as usize;
                    if lpi < nb {
                        is_lpad[lpi] = true;
                        add_edge(lpi);
                    }
                }
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap => {
                    falls_through = false;
                }
                _ => {}
            }
        }
        if falls_through
            && let Some(nxt) = ((bi + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty())
        {
            add_edge(nxt);
        }
    }

    let mut exit_last: Vec<Option<LastCmpA64>> = vec![None; nb];
    let mut exit_zext: Vec<[u8; 31]> = vec![[64u8; 31]; nb];

    for bi in 0..nb {
        if mf.blocks[bi].insts.is_empty() {
            continue;
        }
        // Inherit `last` & `zext` only from a unique forward non-lpad predecessor `p < bi`.
        let (mut last, mut zext) = if bi > 0
            && !is_lpad[bi]
            && pred_count[bi] == 1
            && sole_pred[bi] < bi
        {
            (exit_last[sole_pred[bi]], exit_zext[sole_pred[bi]])
        } else {
            (None, [64u8; 31])
        };

        // Check if the VERY FIRST instruction of `bi` is a redundant `CmpImm` matching `last`!
        if let Some(LastCmpA64::Imm { is64: p64, is_cmn: p_cmn, lhs: pl, imm12: pi }) = last
            && let Some(&MInst::CmpImm { is64: c64, is_cmn: c_cmn, lhs: cl, imm12: ci }) =
                mf.blocks[bi].insts.first()
            && cl.is_phys()
            && cl.phys_num() == pl
            && c_cmn == p_cmn
            && ci == pi
            && (c64 == p64 || (!c_cmn && zext[pl as usize] <= 31))
            && mf.blocks[bi].insts.len() >= 2
        {
            mf.blocks[bi].insts.remove(0);
        }

        // Jump-table blocks clobber flags/regs dynamically; do not propagate out of them.
        let has_jt = mf.blocks[bi].insts.len() >= 3
            && matches!(mf.blocks[bi].insts.last(), Some(MInst::Trap))
            && matches!(mf.blocks[bi].insts[mf.blocks[bi].insts.len() - 2], MInst::Jump(_));
        if has_jt {
            continue;
        }

        for inst in &mf.blocks[bi].insts {
            update_zext_bits_for_inst(inst, slot_offs, &mut zext);
            match *inst {
                MInst::CmpImm { is64, is_cmn, lhs, imm12 } if lhs.is_phys() && lhs.phys_num() < 31 => {
                    last = Some(LastCmpA64::Imm { is64, is_cmn, lhs: lhs.phys_num(), imm12 });
                    continue;
                }
                MInst::AddSubImmFlags { dst, is64, is_sub: true, lhs, imm12, shift12: false }
                    if lhs.is_phys() && lhs.phys_num() < 31 && dst != lhs =>
                {
                    last = Some(LastCmpA64::Imm { is64, is_cmn: false, lhs: lhs.phys_num(), imm12 });
                    continue;
                }
                _ => {}
            }
            if !preserves_nzcv_a64(inst) {
                last = None;
                continue;
            }
            if let Some(LastCmpA64::Imm { lhs, .. }) = last {
                let mut kills = false;
                for_each_phys_def(inst, |r, is_gpr| {
                    if is_gpr && r == lhs {
                        kills = true;
                    }
                });
                if !kills && inst_clobbers_scratch_gpr(inst, slot_offs) && (15..=17).contains(&lhs) {
                    kills = true;
                }
                if kills {
                    last = None;
                }
            }
        }
        // Scratch regs x15..=x17 are not preserved across block boundaries.
        zext[15..=17].fill(64);
        if let Some(LastCmpA64::Imm { lhs, .. }) = last
            && (15..=17).contains(&lhs)
        {
            last = None;
        }
        exit_last[bi] = last;
        exit_zext[bi] = zext;
    }
}

/// Computes per-slot `addr_taken` flags AND optional unique non-loop block where `SlotAddr` occurs (so within
/// that single non-loop block, before any `Call` or escaping store, the slot is provably disjoint from all
/// non-derived pointers — unlocking `ldp`/`stp` pairing on `intern_ty` 32B struct copies into call-arg slots!).
fn compute_slot_addr_info(mf: &MFunc) -> (Vec<bool>, Vec<Option<usize>>) {
    if mf.slots.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut taken = vec![false; mf.slots.len()];
    let mut only_block: Vec<Option<usize>> = vec![None; mf.slots.len()];
    let mut multi_or_loop = vec![false; mf.slots.len()];
    for (bi, blk) in mf.blocks.iter().enumerate() {
        for inst in &blk.insts {
            if let MInst::SlotAddr { slot, .. } = *inst {
                let si = slot.index();
                if si < taken.len() {
                    taken[si] = true;
                    if blk.loop_depth > 0 {
                        multi_or_loop[si] = true;
                        only_block[si] = None;
                    } else if !multi_or_loop[si] {
                        match only_block[si] {
                            None => only_block[si] = Some(bi),
                            Some(prev) if prev == bi => {}
                            Some(_) => {
                                multi_or_loop[si] = true;
                                only_block[si] = None;
                            }
                        }
                    }
                }
            }
        }
    }
    (taken, only_block)
}

/// Returns `(global_entry_param_regs, bb0_no_preds)`:
/// - `global_entry_param_regs`: bitmask of GPRs (`0..=28`) guaranteed to hold an unmodified entry parameter
///   (`x0..=x7`, or a copy in `bb0` before any call/branch/SlotAddr) never redefined anywhere else in `mf`.
/// - `bb0_no_preds`: `true` iff no instruction branches back to `bb0` (so `pair_adjacent_ldp_stp` can also track
///   live unmodified entry parameters `x0..=x7` forward within `bb0` even if `x0` is later overwritten before `Ret`).
fn compute_entry_param_regs(mf: &MFunc) -> (u32, bool) {
    if mf.blocks.is_empty() {
        return (0, false);
    }
    for blk in &mf.blocks {
        for inst in &blk.insts {
            if matches!(
                *inst,
                MInst::Jump(0)
                    | MInst::BCond { target: 0, .. }
                    | MInst::Cbz { target: 0, .. }
                    | MInst::Tbz { target: 0, .. }
                    | MInst::Call { lpad: Some(0), .. }
            ) {
                return (0, false);
            }
        }
    }
    let mut is_entry_param = 0xFFu32; // x0..=x7
    let mut defined_after_copy = 0u32;
    let mut b0_cut = mf.blocks[0].insts.len();
    for (idx, inst) in mf.blocks[0].insts.iter().enumerate() {
        match *inst {
            MInst::Call { .. }
            | MInst::TlsAddr { .. }
            | MInst::ParCopy(_)
            | MInst::SlotAddr { .. }
            | MInst::ParamAddr { .. }
            | MInst::Jump(_)
            | MInst::BCond { .. }
            | MInst::Cbz { .. }
            | MInst::Tbz { .. } => {
                b0_cut = idx;
                break;
            }
            MInst::Mov { dst, src, class: RegClass::Gpr }
                if dst.is_phys() && dst.phys_num() < 29 && src.is_phys() && src.phys_num() < 29 =>
            {
                let dbit = 1u32 << dst.phys_num();
                let sbit = 1u32 << src.phys_num();
                if (is_entry_param & sbit) != 0 && (defined_after_copy & dbit) == 0 {
                    is_entry_param |= dbit;
                } else {
                    is_entry_param &= !dbit;
                }
                defined_after_copy |= dbit;
            }
            _ => {
                for_each_phys_def(inst, |r, is_gpr| {
                    if is_gpr && r < 29 {
                        is_entry_param &= !(1u32 << r);
                        defined_after_copy |= 1u32 << r;
                    }
                });
            }
        }
    }
    let kill_in_inst = |inst: &MInst, mask: &mut u32| match *inst {
        MInst::Call { clobber_gpr, .. } => *mask &= !clobber_gpr,
        MInst::TlsAddr { dst, .. } => {
            *mask &= !0x0003_0003;
            if dst.is_phys() && dst.phys_num() < 29 {
                *mask &= !(1u32 << dst.phys_num());
            }
        }
        MInst::ParCopy(_) => *mask = 0,
        _ => {
            for_each_phys_def(inst, |r, is_gpr| {
                if is_gpr && r < 29 {
                    *mask &= !(1u32 << r);
                }
            });
        }
    };
    for inst in &mf.blocks[0].insts[b0_cut..] {
        kill_in_inst(inst, &mut is_entry_param);
    }
    for blk in &mf.blocks[1..] {
        for inst in &blk.insts {
            kill_in_inst(inst, &mut is_entry_param);
        }
    }
    (is_entry_param, true)
}

/// Pure transfer function for `eliminate_redundant_zext` (computes exit `zext_bits` without mutating `insts`).
fn compute_block_zext_exit(insts: &[MInst], slot_offs: &[u32], mut zext_bits: [u8; 31]) -> [u8; 31] {
    for inst in insts {
        update_zext_bits_for_inst(inst, slot_offs, &mut zext_bits);
    }
    zext_bits[15..=17].fill(64);
    zext_bits
}

/// Evaluates an ARM64 integer comparison `lhs cmp imm` on constant `cv` (`None` for flag-only `Mi`/`Pl`/`Vs`/`Vc`).
#[inline]
fn eval_const_cmp_imm(is64: bool, cv: u64, imm12: u16, is_cmn: bool, cond: Cond) -> Option<bool> {
    let imm = if is_cmn { (imm12 as u64).wrapping_neg() } else { imm12 as u64 };
    if is64 {
        let a = cv;
        let b = imm;
        let sa = a as i64;
        let sb = b as i64;
        Some(match cond {
            Cond::Eq => a == b,
            Cond::Ne => a != b,
            Cond::Lt => sa < sb,
            Cond::Ge => sa >= sb,
            Cond::Le => sa <= sb,
            Cond::Gt => sa > sb,
            Cond::Lo => a < b,
            Cond::Hs => a >= b,
            Cond::Ls => a <= b,
            Cond::Hi => a > b,
            Cond::Mi | Cond::Pl | Cond::Vs | Cond::Vc => return None,
        })
    } else {
        let a = cv as u32;
        let b = imm as u32;
        let sa = a as i32;
        let sb = b as i32;
        Some(match cond {
            Cond::Eq => a == b,
            Cond::Ne => a != b,
            Cond::Lt => sa < sb,
            Cond::Ge => sa >= sb,
            Cond::Le => sa <= sb,
            Cond::Gt => sa > sb,
            Cond::Lo => a < b,
            Cond::Hs => a >= b,
            Cond::Ls => a <= b,
            Cond::Hi => a > b,
            Cond::Mi | Cond::Pl | Cond::Vs | Cond::Vc => return None,
        })
    }
}

/// Threads predecessors whose `exit_c25[P][reg]` or `exit_sc25[P]` spill slot is a known constant straight past
/// `Cbz`/`Tbz`/`CmpImm+BCond`/`[Extend+Cbz]`/`[LdrSpill+Cbz|Tbz|CmpImm+BCond]` dispatch blocks `M` (killing
/// `mov w14, #1; cbz w14` + 12 dead `mov w*, #0` in `associated_items`, `mov w0, #2; uxtb; cbz` in
/// `make_canonicalized_qr`, and `str xzr, [sp, #0x70]; ldr x16, [sp, #0x70]; cbz x16` in `intern_predicate`!),
/// then prunes unreachable blocks and dead defs!
fn thread_const_branch_blocks(
    mf: &mut MFunc,
    exit_c: &[[Option<u64>; 31]],
    exit_sc: &[Vec<(i32, MemSize, u64)>],
    slot_offs: &[u32],
) -> bool {
    let nb = mf.blocks.len();
    if nb < 2 {
        return false;
    }
    let mut is_lpad = vec![false; nb];
    for blk in &mf.blocks {
        for inst in &blk.insts {
            if let MInst::Call { lpad: Some(lp), .. } = *inst
                && (lp as usize) < nb
            {
                is_lpad[lp as usize] = true;
            }
        }
    }

    #[derive(Clone, Copy)]
    enum DispKind {
        Cbz { reg: u8, is64: bool, nonzero: bool, t_bb: u32, f_bb: u32 },
        ExtCbz { src: u8, dst: u8, src_bits: u8, is64: bool, nonzero: bool, t_bb: u32, f_bb: u32 },
        Tbz { reg: u8, bit: u8, nonzero: bool, t_bb: u32, f_bb: u32 },
        CmpImmBCond { reg: u8, is64: bool, imm12: u16, is_cmn: bool, cond: Cond, t_bb: u32, f_bb: u32 },
        SpillCbz { off: i32, size: MemSize, dst: u8, is64: bool, nonzero: bool, t_bb: u32, f_bb: Option<u32> },
        SpillTbz { off: i32, size: MemSize, dst: u8, bit: u8, nonzero: bool, t_bb: u32, f_bb: Option<u32> },
        SpillCmpImmBCond {
            off: i32,
            size: MemSize,
            dst: u8,
            is64: bool,
            imm12: u16,
            is_cmn: bool,
            cond: Cond,
            t_bb: u32,
            f_bb: Option<u32>,
        },
    }

    let mut disp: Vec<Option<DispKind>> = vec![None; nb];
    let mut any_disp = false;
    for m in 1..nb {
        if is_lpad[m] || mf.blocks[m].insts.is_empty() {
            continue;
        }
        let next_ne = ((m + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty()).map(|k| k as u32);
        let ins = &mf.blocks[m].insts;
        let kind = match ins.as_slice() {
            [MInst::Cbz { reg, is64, nonzero, target }]
                if reg.is_phys() && reg.phys_num() < 31 && next_ne.is_some() =>
            {
                Some(DispKind::Cbz {
                    reg: reg.phys_num(),
                    is64: *is64,
                    nonzero: *nonzero,
                    t_bb: *target,
                    f_bb: next_ne.unwrap(),
                })
            }
            [MInst::Cbz { reg, is64, nonzero, target }, MInst::Jump(f_bb)]
                if reg.is_phys() && reg.phys_num() < 31 =>
            {
                Some(DispKind::Cbz {
                    reg: reg.phys_num(),
                    is64: *is64,
                    nonzero: *nonzero,
                    t_bb: *target,
                    f_bb: *f_bb,
                })
            }
            [
                MInst::Extend { dst, src_bits, signed: false, src, .. },
                MInst::Cbz { reg, is64, nonzero, target },
            ] if dst.is_phys()
                && dst.phys_num() < 31
                && src.is_phys()
                && src.phys_num() < 31
                && *reg == *dst
                && next_ne.is_some() =>
            {
                Some(DispKind::ExtCbz {
                    src: src.phys_num(),
                    dst: dst.phys_num(),
                    src_bits: *src_bits,
                    is64: *is64,
                    nonzero: *nonzero,
                    t_bb: *target,
                    f_bb: next_ne.unwrap(),
                })
            }
            [
                MInst::Extend { dst, src_bits, signed: false, src, .. },
                MInst::Cbz { reg, is64, nonzero, target },
                MInst::Jump(f_bb),
            ] if dst.is_phys() && dst.phys_num() < 31 && src.is_phys() && src.phys_num() < 31 && *reg == *dst => {
                Some(DispKind::ExtCbz {
                    src: src.phys_num(),
                    dst: dst.phys_num(),
                    src_bits: *src_bits,
                    is64: *is64,
                    nonzero: *nonzero,
                    t_bb: *target,
                    f_bb: *f_bb,
                })
            }
            [MInst::Tbz { reg, bit, nonzero, target }]
                if reg.is_phys() && reg.phys_num() < 31 && next_ne.is_some() =>
            {
                Some(DispKind::Tbz {
                    reg: reg.phys_num(),
                    bit: *bit,
                    nonzero: *nonzero,
                    t_bb: *target,
                    f_bb: next_ne.unwrap(),
                })
            }
            [MInst::Tbz { reg, bit, nonzero, target }, MInst::Jump(f_bb)]
                if reg.is_phys() && reg.phys_num() < 31 =>
            {
                Some(DispKind::Tbz {
                    reg: reg.phys_num(),
                    bit: *bit,
                    nonzero: *nonzero,
                    t_bb: *target,
                    f_bb: *f_bb,
                })
            }
            [MInst::CmpImm { is64, lhs, imm12, is_cmn }, MInst::BCond { cond, target }]
                if lhs.is_phys() && lhs.phys_num() < 31 && next_ne.is_some() =>
            {
                Some(DispKind::CmpImmBCond {
                    reg: lhs.phys_num(),
                    is64: *is64,
                    imm12: *imm12,
                    is_cmn: *is_cmn,
                    cond: *cond,
                    t_bb: *target,
                    f_bb: next_ne.unwrap(),
                })
            }
            [MInst::CmpImm { is64, lhs, imm12, is_cmn }, MInst::BCond { cond, target }, MInst::Jump(f_bb)]
                if lhs.is_phys() && lhs.phys_num() < 31 =>
            {
                Some(DispKind::CmpImmBCond {
                    reg: lhs.phys_num(),
                    is64: *is64,
                    imm12: *imm12,
                    is_cmn: *is_cmn,
                    cond: *cond,
                    t_bb: *target,
                    f_bb: *f_bb,
                })
            }
            [MInst::LdrSpill { dst, size, off }, MInst::Cbz { reg, is64, nonzero, target }, rest @ ..]
                if size.class() == RegClass::Gpr && dst.is_phys() && dst.phys_num() < 31 && *reg == *dst =>
            {
                let f_bb = match rest {
                    [] => next_ne,
                    [MInst::Jump(f)] => Some(*f),
                    _ => None,
                };
                Some(DispKind::SpillCbz {
                    off: *off,
                    size: *size,
                    dst: dst.phys_num(),
                    is64: *is64,
                    nonzero: *nonzero,
                    t_bb: *target,
                    f_bb,
                })
            }
            [MInst::LdrSpill { dst, size, off }, MInst::Tbz { reg, bit, nonzero, target }, rest @ ..]
                if size.class() == RegClass::Gpr && dst.is_phys() && dst.phys_num() < 31 && *reg == *dst =>
            {
                let f_bb = match rest {
                    [] => next_ne,
                    [MInst::Jump(f)] => Some(*f),
                    _ => None,
                };
                Some(DispKind::SpillTbz {
                    off: *off,
                    size: *size,
                    dst: dst.phys_num(),
                    bit: *bit,
                    nonzero: *nonzero,
                    t_bb: *target,
                    f_bb,
                })
            }
            [
                MInst::LdrSpill { dst, size, off },
                MInst::CmpImm { is64, lhs, imm12, is_cmn },
                MInst::BCond { cond, target },
                rest @ ..,
            ] if size.class() == RegClass::Gpr && dst.is_phys() && dst.phys_num() < 31 && *lhs == *dst => {
                let f_bb = match rest {
                    [] => next_ne,
                    [MInst::Jump(f)] => Some(*f),
                    _ => None,
                };
                Some(DispKind::SpillCmpImmBCond {
                    off: *off,
                    size: *size,
                    dst: dst.phys_num(),
                    is64: *is64,
                    imm12: *imm12,
                    is_cmn: *is_cmn,
                    cond: *cond,
                    t_bb: *target,
                    f_bb,
                })
            }
            _ => None,
        };
        if kind.is_some() {
            disp[m] = kind;
            any_disp = true;
        }
    }
    if !any_disp {
        return false;
    }
    let need_live_in = disp.iter().any(|d| {
        matches!(
            d,
            Some(
                DispKind::ExtCbz { .. }
                    | DispKind::SpillCbz { .. }
                    | DispKind::SpillTbz { .. }
                    | DispKind::SpillCmpImmBCond { .. }
            )
        )
    });
    let live_in = if need_live_in { compute_live_in_gpr(mf) } else { Vec::new() };

    let eval_disp = |m: usize, dk: DispKind, cg: &[Option<u64>; 31], sc: &[(i32, MemSize, u64)]| -> Option<u32> {
        let dest = match dk {
            DispKind::Cbz { reg, is64, nonzero, t_bb, f_bb } => {
                let cv = cg[reg as usize]?;
                let v = if is64 { cv } else { cv & 0xFFFF_FFFF };
                let taken = if nonzero { v != 0 } else { v == 0 };
                if taken { t_bb } else { f_bb }
            }
            DispKind::ExtCbz { src, dst, src_bits, is64, nonzero, t_bb, f_bb } => {
                let cv = cg[src as usize]?;
                let mask = if src_bits >= 64 { u64::MAX } else { (1u64 << src_bits) - 1 };
                let ev = cv & mask;
                let v = if is64 { ev } else { ev & 0xFFFF_FFFF };
                let taken = if nonzero { v != 0 } else { v == 0 };
                let d = if taken { t_bb } else { f_bb };
                // Soundness: only bypass `Extend(dst, src)` if `dst` is NOT live-in at `d`!
                if (d as usize) >= nb || (live_in[d as usize] & (1u32 << dst)) != 0 {
                    return None;
                }
                d
            }
            DispKind::Tbz { reg, bit, nonzero, t_bb, f_bb } => {
                let cv = cg[reg as usize]?;
                let taken = if nonzero { ((cv >> bit) & 1) != 0 } else { ((cv >> bit) & 1) == 0 };
                if taken { t_bb } else { f_bb }
            }
            DispKind::CmpImmBCond { reg, is64, imm12, is_cmn, cond, t_bb, f_bb } => {
                let cv = cg[reg as usize]?;
                let taken = eval_const_cmp_imm(is64, cv, imm12, is_cmn, cond)?;
                if taken { t_bb } else { f_bb }
            }
            DispKind::SpillCbz { off, size, dst, is64, nonzero, t_bb, f_bb } => {
                let cv = spill_const_lookup_le(sc, off, size)?;
                let v = if is64 { cv } else { cv & 0xFFFF_FFFF };
                let taken = if nonzero { v != 0 } else { v == 0 };
                let d = if taken { t_bb } else { f_bb? };
                // Soundness: only bypass `LdrSpill(dst, off)` if `dst` is NOT live-in at `d`!
                if (d as usize) >= nb || (live_in[d as usize] & (1u32 << dst)) != 0 {
                    return None;
                }
                d
            }
            DispKind::SpillTbz { off, size, dst, bit, nonzero, t_bb, f_bb } => {
                let cv = spill_const_lookup_le(sc, off, size)?;
                let taken = if nonzero { ((cv >> bit) & 1) != 0 } else { ((cv >> bit) & 1) == 0 };
                let d = if taken { t_bb } else { f_bb? };
                if (d as usize) >= nb || (live_in[d as usize] & (1u32 << dst)) != 0 {
                    return None;
                }
                d
            }
            DispKind::SpillCmpImmBCond { off, size, dst, is64, imm12, is_cmn, cond, t_bb, f_bb } => {
                let cv = spill_const_lookup_le(sc, off, size)?;
                let taken = eval_const_cmp_imm(is64, cv, imm12, is_cmn, cond)?;
                let d = if taken { t_bb } else { f_bb? };
                if (d as usize) >= nb || (live_in[d as usize] & (1u32 << dst)) != 0 {
                    return None;
                }
                d
            }
        };
        if dest as usize == m || (dest as usize) >= nb {
            return None;
        }
        Some(dest)
    };

    let mut threaded = false;
    let mut touched_pred = vec![false; nb];
    for p in 0..nb {
        if mf.blocks[p].insts.is_empty() {
            continue;
        }
        // Skip jump-table dispatch blocks so jump-table block structure stays intact.
        let plen = mf.blocks[p].insts.len();
        if plen >= 3
            && matches!(mf.blocks[p].insts[plen - 1], MInst::Trap)
            && matches!(mf.blocks[p].insts[plen - 2], MInst::Jump(_))
        {
            continue;
        }
        // `exit_c[p]` / `exit_sc[p]` reflect state at the END of block `p`, so only use them on
        // terminators strictly after the last state-modifying instruction in `p`.
        let mut last_state_write: Option<usize> = None;
        for (ii, inst) in mf.blocks[p].insts.iter().enumerate() {
            if !matches!(
                inst,
                MInst::Nop
                    | MInst::Jump(_)
                    | MInst::BCond { .. }
                    | MInst::Cbz { .. }
                    | MInst::Tbz { .. }
                    | MInst::Ret { .. }
                    | MInst::TailCall { .. }
                    | MInst::Trap
            ) {
                last_state_write = Some(ii);
            }
        }
        let cg = &exit_c[p];
        let sc = &exit_sc[p];
        let next_ne = ((p + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty());
        let mut falls = true;
        for (ii, inst) in mf.blocks[p].insts.iter_mut().enumerate() {
            let at_exit = last_state_write.is_none_or(|lw| ii > lw);
            match inst {
                MInst::Jump(t) => {
                    let ti = *t as usize;
                    if at_exit
                        && ti < nb
                        && ti != p
                        && let Some(dk) = disp[ti]
                        && let Some(dest) = eval_disp(ti, dk, cg, sc)
                    {
                        *t = dest;
                        threaded = true;
                        touched_pred[p] = true;
                    }
                    falls = false;
                }
                MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                    let ti = *t as usize;
                    if at_exit
                        && ti < nb
                        && ti != p
                        && let Some(dk) = disp[ti]
                        && let Some(dest) = eval_disp(ti, dk, cg, sc)
                    {
                        *t = dest;
                        threaded = true;
                        touched_pred[p] = true;
                    }
                }
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap => {
                    falls = false;
                }
                _ => {}
            }
        }
        if falls
            && let Some(m) = next_ne
            && let Some(dk) = disp[m]
            && let Some(dest) = eval_disp(m, dk, cg, sc)
        {
            mf.blocks[p].insts.push(MInst::Jump(dest));
            threaded = true;
            touched_pred[p] = true;
        }
    }
    if !threaded {
        return false;
    }

    // Prune blocks made unreachable (e.g. fully threaded `cbz w14` / `ldr x16, [sp, #off]; cbz` dispatchers!) via BFS from block 0.
    let mut reach = vec![false; nb];
    reach[0] = true;
    let mut q = vec![0usize];
    let mut head = 0usize;
    while head < q.len() {
        let u = q[head];
        head += 1;
        if mf.blocks[u].insts.is_empty() {
            continue;
        }
        let mut falls = true;
        let visit = |t: usize, reach: &mut [bool], q: &mut Vec<usize>| {
            if t < nb && !reach[t] {
                reach[t] = true;
                q.push(t);
            }
        };
        for inst in &mf.blocks[u].insts {
            match *inst {
                MInst::Jump(t) => {
                    visit(t as usize, &mut reach, &mut q);
                    falls = false;
                }
                MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                    visit(t as usize, &mut reach, &mut q);
                }
                MInst::Call { lpad: Some(lp), .. } => {
                    visit(lp as usize, &mut reach, &mut q);
                }
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap => {
                    falls = false;
                }
                _ => {}
            }
        }
        if falls
            && let Some(nxt) = ((u + 1)..nb).find(|&k| !mf.blocks[k].insts.is_empty())
        {
            visit(nxt, &mut reach, &mut q);
        }
    }
    for bi in 1..nb {
        if !reach[bi] {
            mf.blocks[bi].insts.clear();
        }
    }

    // Recompute live-in GPRs and drop now-dead `MovImm`/`Mov` defs in threaded predecessors (`mov w14, #1`, 12x `mov w*, #0`!).
    let live_after = compute_live_in_gpr(mf);
    for p in 0..nb {
        if touched_pred[p] && !mf.blocks[p].insts.is_empty() {
            eliminate_redundant_moves_backward_only(&mut mf.blocks[p].insts, slot_offs, p, &live_after);
        }
    }
    true
}

/// Whole-CFG backward dead `StrSpill` elimination! Deletes any `StrSpill { off, size, .. }` whose spill byte-range
/// is never read on ANY path before being completely overwritten or exiting (`Ret`/`TailCall`/`Trap`), e.g.
/// `str xzr, [sp, #0x70]` after `thread_const_branch_blocks` bypasses `ldr x16, [sp, #0x70]; cbz x16` OR after
/// Pass 1 forwards a `LdrSpill` to a cached register/constant!
fn dead_spill_store_elim(mf: &mut MFunc, slot_offs: &[u32]) {
    let nb = mf.blocks.len();
    if nb == 0 || mf.frame_bytes == 0 {
        return;
    }
    // Collect up to 64 distinct `(off, len)` spill slots written by `StrSpill`, bailing on indexed/post-inc SP accesses.
    let mut slots: Vec<(i32, i32)> = Vec::new();
    for blk in &mf.blocks {
        for inst in &blk.insts {
            match *inst {
                MInst::LdrReg { base, .. }
                | MInst::LdrPost { base, .. }
                | MInst::LdpPost { base, .. }
                | MInst::StrPost { base, .. }
                | MInst::StpPost { base, .. }
                    if base == PHYS_SP =>
                {
                    return;
                }
                MInst::StrSpill { off, size, .. } => {
                    let key = (off, mem_size_bytes(size));
                    if slots.len() < 64 && !slots.contains(&key) {
                        slots.push(key);
                    }
                }
                _ => {}
            }
        }
    }
    if slots.is_empty() {
        return;
    }
    let all_mask: u64 = if slots.len() == 64 { u64::MAX } else { (1u64 << slots.len()) - 1 };

    let overlap_mask = |lo: i32, len: i32| -> u64 {
        let hi = lo.saturating_add(len);
        let mut m = 0u64;
        for (k, &(so, sl)) in slots.iter().enumerate() {
            if so < hi && lo < so.saturating_add(sl) {
                m |= 1u64 << k;
            }
        }
        m
    };
    let cover_mask = |lo: i32, len: i32| -> u64 {
        let hi = lo.saturating_add(len);
        let mut m = 0u64;
        for (k, &(so, sl)) in slots.iter().enumerate() {
            if lo <= so && hi >= so.saturating_add(sl) {
                m |= 1u64 << k;
            }
        }
        m
    };

    let mut next_ne: Vec<Option<usize>> = vec![None; nb];
    {
        let mut last_ne = None;
        for bi in (0..nb).rev() {
            next_ne[bi] = last_ne;
            if !mf.blocks[bi].insts.is_empty() {
                last_ne = Some(bi);
            }
        }
    }

    // Precompute exact per-block `(gen, kill, succs)` transfer summary ONCE before the fixed-point loop so
    // each fixed-point iteration executes pure `u64` bitwise ops (zero instruction rescans / `overlap_mask` scans!).
    #[derive(Clone, Copy)]
    struct SpillBlkSum {
        gen_m: u64,
        kill_m: u64,
        succ_off: u32,
        succ_len: u16,
        is_simple: bool,
    }
    let mut sums: Vec<SpillBlkSum> = Vec::with_capacity(nb);
    let mut succ_pool: Vec<u32> = Vec::with_capacity(nb * 2);
    for bi in 0..nb {
        let insts = &mf.blocks[bi].insts;
        if insts.is_empty() {
            sums.push(SpillBlkSum { gen_m: 0, kill_m: all_mask, succ_off: 0, succ_len: 0, is_simple: true });
            continue;
        }
        let succ_off = succ_pool.len();
        if !matches!(insts.last(), Some(MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump(_) | MInst::Trap))
            && let Some(nxt) = next_ne[bi]
        {
            succ_pool.push(nxt as u32);
        }
        let mut gen_m = 0u64;
        let mut kill_m = 0u64;
        let mut seen_mem = false;
        let mut is_simple = true;
        for i in (0..insts.len()).rev() {
            match insts[i] {
                MInst::Nop => continue,
                MInst::ParCopy(_) | MInst::Call { lpad: Some(_), .. } => {
                    is_simple = false;
                    break;
                }
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap => {
                    if seen_mem {
                        is_simple = false;
                        break;
                    }
                    // Clear fallthrough/later successors so `out_m == 0` unless an earlier trailing
                    // branch/jump-table (`[Cbz(t0), Jump(t1..tN), Trap]`) adds live targets; NEVER set
                    // `kill_m = all_mask` here or jump-table target liveness would be masked out!
                    succ_pool.truncate(succ_off);
                    gen_m = 0;
                    kill_m = 0;
                }
                MInst::Jump(t) => {
                    if seen_mem {
                        is_simple = false;
                        break;
                    }
                    if i + 1 == insts.len() {
                        succ_pool.truncate(succ_off);
                    }
                    succ_pool.push(t);
                }
                MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                    if seen_mem {
                        is_simple = false;
                        break;
                    }
                    succ_pool.push(t);
                }
                MInst::StrSpill { off, size, .. } => {
                    seen_mem = true;
                    let c = cover_mask(off, mem_size_bytes(size));
                    gen_m &= !c;
                    kill_m |= c;
                }
                MInst::StpImm { base, off, size, .. } if base == PHYS_SP => {
                    seen_mem = true;
                    let c = cover_mask(off, 2 * mem_size_bytes(size));
                    gen_m &= !c;
                    kill_m |= c;
                }
                MInst::LdrSpill { off, size, .. } => {
                    seen_mem = true;
                    gen_m |= overlap_mask(off, mem_size_bytes(size));
                }
                MInst::LdrImm { base, off, size, .. } if base == PHYS_SP => {
                    seen_mem = true;
                    gen_m |= overlap_mask(off, mem_size_bytes(size));
                }
                MInst::LdpImm { base, off, size, .. } if base == PHYS_SP => {
                    seen_mem = true;
                    gen_m |= overlap_mask(off, 2 * mem_size_bytes(size));
                }
                MInst::LdrSlot { slot, off, size, .. } => {
                    seen_mem = true;
                    gen_m |= overlap_mask(slot_offs[slot.index()] as i32 + off, mem_size_bytes(size));
                }
                MInst::SlotCopy { src_slot, src_off, len, .. } => {
                    seen_mem = true;
                    gen_m |= overlap_mask(slot_offs[src_slot.index()] as i32 + src_off as i32, len as i32);
                }
                MInst::LoadStackParam { off, size, .. } => {
                    seen_mem = true;
                    gen_m |= overlap_mask(off as i32, mem_size_bytes(size));
                }
                _ => {}
            }
        }
        let succ_len = succ_pool.len() - succ_off;
        if !is_simple || succ_len > u16::MAX as usize {
            succ_pool.truncate(succ_off);
            sums.push(SpillBlkSum { gen_m: 0, kill_m: 0, succ_off: 0, succ_len: 0, is_simple: false });
        } else {
            sums.push(SpillBlkSum {
                gen_m,
                kill_m,
                succ_off: succ_off as u32,
                succ_len: succ_len as u16,
                is_simple: true,
            });
        }
    }

    let mut live_in = vec![0u64; nb];
    let max_rounds = (nb * 4 + 16).min(256);
    let mut converged = false;
    for _ in 0..max_rounds {
        let mut changed = false;
        for bi in (0..nb).rev() {
            let sum = sums[bi];
            let live = if sum.is_simple {
                let s_off = sum.succ_off as usize;
                let s_end = s_off + sum.succ_len as usize;
                let mut out_m = 0u64;
                for &t in &succ_pool[s_off..s_end] {
                    out_m |= live_in.get(t as usize).copied().unwrap_or(all_mask);
                }
                sum.gen_m | (out_m & !sum.kill_m)
            } else {
                let insts = &mf.blocks[bi].insts;
                let mut live: u64 = match insts.last() {
                    Some(MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump(_) | MInst::Trap) => 0,
                    _ => next_ne[bi].map_or(0, |nxt| live_in[nxt]),
                };
                for i in (0..insts.len()).rev() {
                    match insts[i] {
                        MInst::Nop => continue,
                        MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap => live = 0,
                        MInst::Jump(t) => {
                            let tl = live_in.get(t as usize).copied().unwrap_or(all_mask);
                            if i + 1 == insts.len() {
                                live = tl;
                            } else {
                                live |= tl;
                            }
                        }
                        MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                            live |= live_in.get(t as usize).copied().unwrap_or(all_mask);
                        }
                        MInst::Call { lpad: Some(lp), .. } => {
                            live |= live_in.get(lp as usize).copied().unwrap_or(all_mask);
                        }
                        MInst::ParCopy(_) => live = all_mask,
                        MInst::StrSpill { off, size, .. } => {
                            live &= !cover_mask(off, mem_size_bytes(size));
                        }
                        MInst::StpImm { base, off, size, .. } if base == PHYS_SP => {
                            live &= !cover_mask(off, 2 * mem_size_bytes(size));
                        }
                        MInst::LdrSpill { off, size, .. } => {
                            live |= overlap_mask(off, mem_size_bytes(size));
                        }
                        MInst::LdrImm { base, off, size, .. } if base == PHYS_SP => {
                            live |= overlap_mask(off, mem_size_bytes(size));
                        }
                        MInst::LdpImm { base, off, size, .. } if base == PHYS_SP => {
                            live |= overlap_mask(off, 2 * mem_size_bytes(size));
                        }
                        MInst::LdrSlot { slot, off, size, .. } => {
                            live |= overlap_mask(slot_offs[slot.index()] as i32 + off, mem_size_bytes(size));
                        }
                        MInst::SlotCopy { src_slot, src_off, len, .. } => {
                            live |= overlap_mask(slot_offs[src_slot.index()] as i32 + src_off as i32, len as i32);
                        }
                        MInst::LoadStackParam { off, size, .. } => {
                            live |= overlap_mask(off as i32, mem_size_bytes(size));
                        }
                        _ => {}
                    }
                }
                live
            };
            if live != live_in[bi] {
                live_in[bi] = live;
                changed = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        return;
    }

    let mut touched = vec![false; nb];
    let mut any_del = false;
    for bi in 0..nb {
        if mf.blocks[bi].insts.is_empty() {
            continue;
        }
        let next_ne_bi = next_ne[bi];
        let insts = &mut mf.blocks[bi].insts;
        let mut live: u64 = match insts.last() {
            Some(MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump(_) | MInst::Trap) => 0,
            _ => next_ne_bi.map_or(0, |nxt| live_in[nxt]),
        };
        let len = insts.len();
        for i in (0..len).rev() {
            match insts[i] {
                MInst::Nop => continue,
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap => live = 0,
                MInst::Jump(t) => {
                    let tl = live_in.get(t as usize).copied().unwrap_or(all_mask);
                    if i + 1 == len {
                        live = tl;
                    } else {
                        live |= tl;
                    }
                }
                MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                    live |= live_in.get(t as usize).copied().unwrap_or(all_mask);
                }
                MInst::Call { lpad: Some(lp), .. } => {
                    live |= live_in.get(lp as usize).copied().unwrap_or(all_mask);
                }
                MInst::ParCopy(_) => live = all_mask,
                MInst::StrSpill { off, size, .. } => {
                    let bytes = mem_size_bytes(size);
                    if slots.contains(&(off, bytes)) && (live & overlap_mask(off, bytes)) == 0 {
                        insts[i] = MInst::Nop;
                        touched[bi] = true;
                        any_del = true;
                    } else {
                        live &= !cover_mask(off, bytes);
                    }
                }
                MInst::StpImm { base, off, size, .. } if base == PHYS_SP => {
                    live &= !cover_mask(off, 2 * mem_size_bytes(size));
                }
                MInst::LdrSpill { off, size, .. } => {
                    live |= overlap_mask(off, mem_size_bytes(size));
                }
                MInst::LdrImm { base, off, size, .. } if base == PHYS_SP => {
                    live |= overlap_mask(off, mem_size_bytes(size));
                }
                MInst::LdpImm { base, off, size, .. } if base == PHYS_SP => {
                    live |= overlap_mask(off, 2 * mem_size_bytes(size));
                }
                MInst::LdrSlot { slot, off, size, .. } => {
                    live |= overlap_mask(slot_offs[slot.index()] as i32 + off, mem_size_bytes(size));
                }
                MInst::SlotCopy { src_slot, src_off, len, .. } => {
                    live |= overlap_mask(slot_offs[src_slot.index()] as i32 + src_off as i32, len as i32);
                }
                MInst::LoadStackParam { off, size, .. } => {
                    live |= overlap_mask(off as i32, mem_size_bytes(size));
                }
                _ => {}
            }
        }
        if touched[bi] {
            insts.retain(|x| !matches!(x, MInst::Nop));
        }
    }
    if any_del {
        let live_after = compute_live_in_gpr(mf);
        for bi in 0..nb {
            if touched[bi] && !mf.blocks[bi].insts.is_empty() {
                eliminate_redundant_moves_backward_only(&mut mf.blocks[bi].insts, slot_offs, bi, &live_after);
            }
        }
    }
}

/// Runs full-CFG iterative `eliminate_redundant_zext` (converging across ALL reachable CFG predecessors including
/// cold blocks sunk to the tail, with conservative `[64; 31]` fallback if unconverged in 8 rounds), and returns
/// `true` if any `Extend` was rewritten into a `Mov` (unlocking backward move retargeting!).
fn run_cfg_zext_elim(mf: &mut MFunc, slot_offs: &[u32]) -> bool {
    let nb = mf.blocks.len();
    if nb == 0 {
        return false;
    }
    // Fast zero-alloc candidate pre-scan: `eliminate_redundant_zext` ONLY transforms `Extend`,
    // `LogicImm(And)`, `TstImm`, and `ShiftReg` — skip CFG dataflow & allocations if none exist!
    let is_zext_cand = |i: &MInst| {
        matches!(
            *i,
            MInst::Extend { .. }
                | MInst::LogicImm { op: AluOp::And, .. }
                | MInst::TstImm { .. }
                | MInst::ShiftReg { .. }
        )
    };
    if !mf.blocks.iter().any(|b| b.insts.iter().any(is_zext_cand)) {
        return false;
    }
    if nb == 1 {
        let insts = &mut mf.blocks[0].insts;
        let before_len = insts.len();
        let before_movs = insts.iter().filter(|i| matches!(i, MInst::Mov { .. })).count();
        let _ = eliminate_redundant_zext(insts, slot_offs, [64u8; 31]);
        let after_movs = insts.iter().filter(|i| matches!(i, MInst::Mov { .. })).count();
        return insts.len() < before_len || after_movs > before_movs;
    }
    let block_has_cand: Vec<bool> = mf
        .blocks
        .iter()
        .map(|b| b.insts.iter().any(is_zext_cand))
        .collect();

    // Build flat CSR `preds` and `succs` (zero `Vec<Vec<usize>>` per-block heap allocations!) + O(nb) `next_ne`.
    let mut next_ne: Vec<Option<usize>> = vec![None; nb];
    {
        let mut last_ne = None;
        for bi in (0..nb).rev() {
            next_ne[bi] = last_ne;
            if !mf.blocks[bi].insts.is_empty() {
                last_ne = Some(bi);
            }
        }
    }
    let mut pred_cnt = vec![0u32; nb];
    let mut succ_off = vec![0u32; nb + 1];
    let mut succ_data: Vec<u32> = Vec::with_capacity(nb * 2);
    for (bi, blk) in mf.blocks.iter().enumerate() {
        succ_off[bi] = succ_data.len() as u32;
        if blk.insts.is_empty() {
            continue;
        }
        let mut falls = true;
        for inst in &blk.insts {
            match *inst {
                MInst::Jump(t) => {
                    if (t as usize) < nb {
                        succ_data.push(t);
                        pred_cnt[t as usize] += 1;
                    }
                    falls = false;
                }
                MInst::BCond { target: t, .. } | MInst::Cbz { target: t, .. } | MInst::Tbz { target: t, .. } => {
                    if (t as usize) < nb {
                        succ_data.push(t);
                        pred_cnt[t as usize] += 1;
                    }
                }
                MInst::Call { lpad: Some(lp), .. } => {
                    if (lp as usize) < nb {
                        succ_data.push(lp);
                        pred_cnt[lp as usize] += 1;
                    }
                }
                MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Trap => {
                    falls = false;
                }
                _ => {}
            }
        }
        if falls
            && let Some(nxt) = next_ne[bi]
        {
            succ_data.push(nxt as u32);
            pred_cnt[nxt] += 1;
        }
    }
    succ_off[nb] = succ_data.len() as u32;

    let mut pred_off = vec![0u32; nb + 1];
    let mut total_edges = 0u32;
    for bi in 0..nb {
        pred_off[bi] = total_edges;
        total_edges += pred_cnt[bi];
    }
    pred_off[nb] = total_edges;
    let mut pred_data = vec![0u32; total_edges as usize];
    let mut pred_cursor = pred_off[..nb].to_vec();
    for bi in 0..nb {
        let s0 = succ_off[bi] as usize;
        let s1 = succ_off[bi + 1] as usize;
        for &t in &succ_data[s0..s1] {
            let ti = t as usize;
            pred_data[pred_cursor[ti] as usize] = bi as u32;
            pred_cursor[ti] += 1;
        }
    }

    let mut in_z = vec![[0u8; 31]; nb];
    let mut exit_z = vec![[0u8; 31]; nb];
    let mut visited = vec![false; nb];
    let mut dirty = vec![false; nb];
    in_z[0] = [64u8; 31];
    exit_z[0] = compute_block_zext_exit(&mf.blocks[0].insts, slot_offs, in_z[0]);
    visited[0] = true;
    for &s in &succ_data[succ_off[0] as usize..succ_off[1] as usize] {
        dirty[s as usize] = true;
    }

    let mut converged = false;
    for round in 0..24 {
        let mut changed = false;
        let force_widen = round >= 16;
        for bi in 0..nb {
            if !dirty[bi] {
                continue;
            }
            dirty[bi] = false;
            let p0 = pred_off[bi] as usize;
            let p1 = pred_off[bi + 1] as usize;
            if bi == 0 && p0 == p1 {
                continue;
            }
            let mut new_in = if bi == 0 || p0 == p1 {
                [64u8; 31]
            } else {
                let mut zb = [0u8; 31];
                let mut any_vis = false;
                for &p_u32 in &pred_data[p0..p1] {
                    let p = p_u32 as usize;
                    if !visited[p] {
                        continue;
                    }
                    any_vis = true;
                    let pe = &exit_z[p];
                    for r in 0..31 {
                        if pe[r] > zb[r] {
                            zb[r] = pe[r];
                        }
                    }
                }
                if !any_vis {
                    continue;
                }
                zb
            };
            if force_widen && visited[bi] {
                for r in 0..31 {
                    if new_in[r] != in_z[bi][r] {
                        new_in[r] = 64;
                    }
                }
            }
            if !visited[bi] || new_in != in_z[bi] {
                in_z[bi] = new_in;
                let new_exit = compute_block_zext_exit(&mf.blocks[bi].insts, slot_offs, new_in);
                if !visited[bi] || new_exit != exit_z[bi] {
                    exit_z[bi] = new_exit;
                    changed = true;
                    let s0 = succ_off[bi] as usize;
                    let s1 = succ_off[bi + 1] as usize;
                    for &s in &succ_data[s0..s1] {
                        dirty[s as usize] = true;
                    }
                }
                visited[bi] = true;
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }

    let mut any_changed = false;
    for bi in 0..nb {
        if !block_has_cand[bi] || mf.blocks[bi].insts.is_empty() {
            continue;
        }
        let init = if converged && visited[bi] { in_z[bi] } else { [64u8; 31] };
        let before_len = mf.blocks[bi].insts.len();
        let before_movs = mf.blocks[bi].insts.iter().filter(|i| matches!(i, MInst::Mov { .. })).count();
        let _ = eliminate_redundant_zext(&mut mf.blocks[bi].insts, slot_offs, init);
        let after_movs = mf.blocks[bi].insts.iter().filter(|i| matches!(i, MInst::Mov { .. })).count();
        if mf.blocks[bi].insts.len() < before_len || after_movs > before_movs {
            any_changed = true;
        }
    }
    any_changed
}

/// Fast intra-block forward GPR copy propagation (`mov x9, x25; mov x10, x26; orr x9, x9, x10, lsl #32`
/// -> `orr x9, x25, x26, lsl #32`), unlocking elimination of `Mov`s freshly exposed by Pass 2.5 `Extend -> Mov`!
fn propagate_forward_gpr_copies(insts: &mut [MInst], slot_offs: &[u32]) {
    let mut copy_src = [u8::MAX; 29];
    for inst in insts.iter_mut() {
        match *inst {
            MInst::Nop => continue,
            MInst::Mov { dst, src, class: RegClass::Gpr } => {
                let mut s = src;
                if s.is_phys() && (s.phys_num() as usize) < 29 && copy_src[s.phys_num() as usize] != u8::MAX {
                    s = VReg::phys(copy_src[s.phys_num() as usize]);
                }
                if dst == s {
                    *inst = MInst::Nop;
                    continue;
                }
                *inst = MInst::Mov { dst, src: s, class: RegClass::Gpr };
                if dst.is_phys() && (dst.phys_num() as usize) < 29 {
                    let d = dst.phys_num();
                    for c in &mut copy_src {
                        if *c == d {
                            *c = u8::MAX;
                        }
                    }
                    copy_src[d as usize] = if s.is_phys() && (s.phys_num() as usize) < 29 {
                        s.phys_num()
                    } else {
                        u8::MAX
                    };
                }
                continue;
            }
            MInst::Call { clobber_gpr, .. } => {
                rewrite_safe_gpr_uses(inst, &copy_src);
                for r in 0..29usize {
                    if (clobber_gpr & (1u32 << r)) != 0 || (copy_src[r] < 29 && (clobber_gpr & (1u32 << copy_src[r])) != 0)
                    {
                        copy_src[r] = u8::MAX;
                    }
                }
                continue;
            }
            MInst::TlsAddr { dst, .. } => {
                let d_opt = (dst.is_phys() && dst.phys_num() < 29).then_some(dst.phys_num());
                for r in 0..29usize {
                    if r <= 18
                        || copy_src[r] <= 18
                        || d_opt == Some(r as u8)
                        || d_opt == Some(copy_src[r])
                    {
                        copy_src[r] = u8::MAX;
                    }
                }
                continue;
            }
            _ => {}
        }
        rewrite_safe_gpr_uses(inst, &copy_src);
        let mut kill = 0u32;
        for_each_phys_def(inst, |r, is_gpr| {
            if is_gpr && r < 29 {
                kill |= 1u32 << r;
            }
        });
        if inst_clobbers_scratch_gpr(inst, slot_offs) {
            kill |= (1u32 << 15) | (1u32 << 16) | (1u32 << 17);
        }
        if kill != 0 {
            for r in 0..29usize {
                if (kill & (1u32 << r)) != 0 || (copy_src[r] < 29 && (kill & (1u32 << copy_src[r])) != 0) {
                    copy_src[r] = u8::MAX;
                }
            }
        }
    }
}

fn rewrite_safe_gpr_uses(inst: &mut MInst, copy_src: &[u8; 29]) -> bool {
    let mut changed = false;
    let mut sub = |v: &mut VReg| {
        if v.is_phys() {
            let r = v.phys_num() as usize;
            if r < 29 && copy_src[r] != u8::MAX {
                *v = VReg::phys(copy_src[r]);
                changed = true;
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
        | MInst::VecTernary { .. }
        | MInst::VecXar { .. }
        | MInst::VecPmull { .. }
        | MInst::VecDot { .. }
        | MInst::VecExtract { .. }
        | MInst::VecReduceAdd { .. }
        | MInst::Neon1 { .. }
        | MInst::Neon2 { .. }
        | MInst::NeonAcc { .. }
        | MInst::VecMovi { .. }
        | MInst::LdpPost { .. }
        | MInst::LdrPost { .. }
        | MInst::StrPost { .. }
        | MInst::StpPost { .. }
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
        | MInst::AndsImm { lhs, .. }
        | MInst::LogicImm { lhs, .. }
        | MInst::ShiftImm { lhs, .. }
        | MInst::Bitfield { src: lhs, .. }
        | MInst::BitfieldInsert { src: lhs, .. }
        | MInst::IntUn { src: lhs, .. }
        | MInst::Extend { src: lhs, .. }
        | MInst::CmpImm { lhs, .. }
        | MInst::CCmpImm { lhs, .. }
        | MInst::TstImm { lhs, .. }
        | MInst::IntToFlt { src: lhs, .. }
        | MInst::LdrImm { base: lhs, .. }
        | MInst::VecLd1r { base: lhs, .. }
        | MInst::LdpImm { base: lhs, .. }
        | MInst::Prefetch { base: lhs, .. }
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
        | MInst::Extr { hi: lhs, lo: rhs, .. }
        | MInst::Crc32 { acc: lhs, val: rhs, .. }
        | MInst::AddSubFlags { lhs, rhs, .. }
        | MInst::AndsReg { lhs, rhs, .. }
        | MInst::AdcSbc { lhs, rhs, .. }
        | MInst::CmpReg { lhs, rhs, .. }
        | MInst::CCmpReg { lhs, rhs, .. }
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
    changed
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
        | MInst::AndsImm { dst, .. }
        | MInst::LogicImm { dst, .. }
        | MInst::Mul { dst, .. }
        | MInst::MAdd { dst, .. }
        | MInst::MulH { dst, .. }
        | MInst::Div { dst, .. }
        | MInst::ShiftReg { dst, .. }
        | MInst::ShiftImm { dst, .. }
        | MInst::Bitfield { dst, .. }
        | MInst::Extr { dst, .. }
        | MInst::Crc32 { dst, .. }
        | MInst::IntUn { dst, .. }
        | MInst::Extend { dst, .. }
        | MInst::AddSubFlags { dst, .. }
        | MInst::AndsReg { dst, .. }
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
#[derive(Clone, Copy)]
struct LiveBlkSum {
    gen_m: u32,
    kill_m: u32,
    succ_off: u32,
    succ_len: u16,
    is_simple: bool,
}

#[derive(Default)]
struct PeepLiveScratch {
    sums: Vec<LiveBlkSum>,
    succ_pool: Vec<u32>,
}

thread_local! {
    static PEEP_LIVE_SCRATCH: RefCell<PeepLiveScratch> = RefCell::new(PeepLiveScratch::default());
}

pub(crate) fn compute_live_in_gpr(mf: &MFunc) -> Vec<u32> {
    let nb = mf.blocks.len();
    if nb == 0 {
        return Vec::new();
    }
    // Single-block acyclic fast path: no caller reads `live_in[0]` unless `bb0` branches to `0`.
    if nb == 1
        && !mf.blocks[0].insts.iter().any(|i| {
            matches!(
                *i,
                MInst::Jump(0)
                    | MInst::BCond { target: 0, .. }
                    | MInst::Cbz { target: 0, .. }
                    | MInst::Tbz { target: 0, .. }
                    | MInst::Call { lpad: Some(0), .. }
            )
        })
    {
        return vec![0u32; 1];
    }
    let _t = crate::timing::scope("analysis: liveness (peep)");
    let mut live_in = vec![0u32; nb];
    PEEP_LIVE_SCRATCH.with(|cell| {
        let mut local_fb: Option<PeepLiveScratch> = None;
        let mut borrowed = cell.try_borrow_mut();
        let sc = match &mut borrowed {
            Ok(g) => &mut **g,
            Err(_) => local_fb.get_or_insert_with(PeepLiveScratch::default),
        };
        compute_live_in_gpr_with_scratch(mf, &mut live_in, sc);
        sc.sums.clear();
        sc.succ_pool.clear();
        if sc.sums.capacity() > 16_384 {
            sc.sums.shrink_to(0);
        }
        if sc.succ_pool.capacity() > 32_768 {
            sc.succ_pool.shrink_to(0);
        }
    });
    live_in
}

fn compute_live_in_gpr_with_scratch(mf: &MFunc, live_in: &mut [u32], sc: &mut PeepLiveScratch) {
    let nb = mf.blocks.len();
    let get_live = |live: &[u32], t: u32| -> u32 { live.get(t as usize).copied().unwrap_or(0xFFFF_FFFF) };

    // Wave 122 + Wave 123 (FTLC #4): Precompute exact per-block `(gen, kill, succs)` transfer summary in ONE
    // single O(N) pass using thread-local reusable `sums`/`succ_pool`!
    sc.sums.clear();
    sc.succ_pool.clear();
    let sums = &mut sc.sums;
    let succ_pool = &mut sc.succ_pool;
    for (bi, blk) in mf.blocks.iter().enumerate() {
        let insts = &blk.insts;
        let succ_off = succ_pool.len() as u32;
        let falls_through = !matches!(
            insts.last(),
            Some(MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump(_) | MInst::Trap)
        );
        if falls_through {
            if bi + 1 < nb {
                succ_pool.push((bi + 1) as u32);
            } else {
                succ_pool.push(u32::MAX);
            }
            for &s in &blk.succs {
                succ_pool.push(s);
            }
        }
        let mut gen_m = 0u32;
        let mut kill_m = 0u32;
        let mut seen_non_branch = false;
        let mut is_simple = true;
        for i in (0..insts.len()).rev() {
            match insts[i] {
                MInst::Nop => continue,
                MInst::ParCopy(_) | MInst::Call { lpad: Some(_), .. } => {
                    is_simple = false;
                    break;
                }
                MInst::Ret { ret_gpr_mask, .. } => {
                    if seen_non_branch {
                        is_simple = false;
                        break;
                    }
                    gen_m = ret_gpr_mask as u32;
                    kill_m = 0xFFFF_FFFF;
                    continue;
                }
                MInst::TailCall { ref target, arg_gpr_mask, .. } => {
                    if seen_non_branch {
                        is_simple = false;
                        break;
                    }
                    let mut m = arg_gpr_mask as u32;
                    if let MCallTarget::Indirect(r) = target
                        && r.is_phys()
                        && r.phys_num() < 31
                    {
                        m |= 1u32 << r.phys_num();
                    }
                    gen_m = m;
                    kill_m = 0xFFFF_FFFF;
                    continue;
                }
                MInst::Trap => {
                    if seen_non_branch || (i > 0 && matches!(insts[i - 1], MInst::Jump(_))) {
                        is_simple = false;
                        break;
                    }
                    gen_m = 0;
                    kill_m = 0xFFFF_FFFF;
                    continue;
                }
                MInst::Jump(t) => {
                    if seen_non_branch || i + 1 != insts.len() {
                        is_simple = false;
                        break;
                    }
                    succ_pool.push(t);
                    continue;
                }
                MInst::BCond { target, .. } => {
                    if seen_non_branch {
                        is_simple = false;
                        break;
                    }
                    succ_pool.push(target);
                    continue;
                }
                MInst::Cbz { reg, target, .. } | MInst::Tbz { reg, target, .. } => {
                    if seen_non_branch {
                        is_simple = false;
                        break;
                    }
                    succ_pool.push(target);
                    if reg.is_phys() && reg.phys_num() < 31 {
                        gen_m |= 1u32 << reg.phys_num();
                    }
                    continue;
                }
                MInst::Call { ref target, arg_gpr_mask, ret_gpr_mask, clobber_gpr, lpad: None, .. } => {
                    seen_non_branch = true;
                    let k = clobber_gpr | (ret_gpr_mask as u32);
                    gen_m &= !k;
                    kill_m |= k;
                    gen_m |= arg_gpr_mask as u32;
                    if let MCallTarget::Indirect(r) = target
                        && r.is_phys()
                        && r.phys_num() < 31
                    {
                        gen_m |= 1u32 << r.phys_num();
                    }
                    continue;
                }
                MInst::TlsAddr { dst, .. } => {
                    seen_non_branch = true;
                    let mut k = 0x0003_0003u32;
                    if dst.is_phys() && dst.phys_num() < 31 {
                        k |= 1u32 << dst.phys_num();
                    }
                    gen_m &= !k;
                    kill_m |= k;
                    continue;
                }
                _ => {}
            }
            seen_non_branch = true;
            let mut d = 0u32;
            for_each_phys_def(&insts[i], |r, is_gpr| {
                if is_gpr && r < 31 {
                    d |= 1u32 << r;
                }
            });
            gen_m &= !d;
            kill_m |= d;
            for_each_gpr_use(&insts[i], |r| {
                if r < 31 {
                    gen_m |= 1u32 << r;
                }
            });
        }
        let succ_len = (succ_pool.len() as u32 - succ_off).min(u16::MAX as u32) as u16;
        if succ_pool.len() as u32 - succ_off > u16::MAX as u32 {
            is_simple = false;
        }
        sums.push(LiveBlkSum { gen_m, kill_m, succ_off, succ_len, is_simple });
    }

    // Fast path for single-block functions (no fixed-point loop needed when there is no self-loop).
    if nb == 1 && sums[0].is_simple {
        let s0 = sums[0];
        let mut live_out = 0u32;
        let sl = &succ_pool[s0.succ_off as usize..s0.succ_off as usize + s0.succ_len as usize];
        let mut self_loop = false;
        for &t in sl {
            if t == 0 {
                self_loop = true;
            } else {
                live_out |= 0xFFFF_FFFF;
            }
        }
        if !self_loop {
            live_in[0] = s0.gen_m | (live_out & !s0.kill_m);
            return;
        }
    }

    for _iter in 0..32 {
        let mut changed = false;
        for bi in (0..nb).rev() {
            let s = sums[bi];
            let live = if s.is_simple {
                let mut lo = 0u32;
                let sl = &succ_pool[s.succ_off as usize..s.succ_off as usize + s.succ_len as usize];
                for &t in sl {
                    lo |= get_live(live_in, t);
                }
                s.gen_m | (lo & !s.kill_m)
            } else {
                let blk = &mf.blocks[bi];
                let insts = &blk.insts;
                let mut live: u32 = match insts.last() {
                    Some(MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump(_) | MInst::Trap) => 0,
                    _ => {
                        let mut m = if bi + 1 < nb { live_in[bi + 1] } else { 0xFFFF_FFFF };
                        for &succ in &blk.succs {
                            m |= get_live(live_in, succ);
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
                            live = 0;
                            continue;
                        }
                        MInst::Jump(t) => {
                            let tl = get_live(live_in, t);
                            if i + 1 == insts.len() {
                                live = tl;
                            } else {
                                live |= tl;
                            }
                            continue;
                        }
                        MInst::BCond { target, .. } => {
                            live |= get_live(live_in, target);
                            continue;
                        }
                        MInst::Cbz { reg, target, .. } | MInst::Tbz { reg, target, .. } => {
                            live |= get_live(live_in, target);
                            if reg.is_phys() && reg.phys_num() < 31 {
                                live |= 1u32 << reg.phys_num();
                            }
                            continue;
                        }
                        MInst::Call { ref target, arg_gpr_mask, ret_gpr_mask, clobber_gpr, lpad, .. } => {
                            let lp_live = lpad.map_or(0, |lp| get_live(live_in, lp) & !0x0007_FFFF);
                            let kill = clobber_gpr | (ret_gpr_mask as u32);
                            live = (live & !kill) | lp_live | (arg_gpr_mask as u32);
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
                            live &= !0x0003_0003;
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
                live
            };
            if live != live_in[bi] {
                live_in[bi] = live;
                changed = true;
            }
        }
        if !changed {
            return;
        }
    }
    // Non-convergent fallback (should never happen on finite 32-bit monotone lattice): conservative all-live.
    live_in.fill(0xFFFF_FFFF);
}

/// Computes the exact outgoing GPR copy map after executing `insts` starting from `init_copy`.
fn compute_exit_copy_a64(insts: &[MInst], slot_offs: &[u32], mut copy_src: [u8; 29]) -> [u8; 29] {
    let mut active_copies = 0u32;
    for (i, &v) in copy_src.iter().enumerate() {
        if v != u8::MAX {
            active_copies |= 1u32 << i;
        }
    }
    let kill_copy = |copy_src: &mut [u8; 29], active: &mut u32, r: u8| {
        if *active == 0 {
            return;
        }
        let ri = r as usize;
        if ri < 29 && copy_src[ri] != u8::MAX {
            copy_src[ri] = u8::MAX;
            *active &= !(1u32 << ri);
        }
        let mut m = *active;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if copy_src[i] == r {
                copy_src[i] = u8::MAX;
                *active &= !(1u32 << i);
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
            kill_copy(&mut copy_src, &mut active_copies, d);
            if d != s && (d as usize) < 29 && (s as usize) < 29 && !(15..=17).contains(&d) && !(15..=17).contains(&s) {
                copy_src[d as usize] = s;
                active_copies |= 1u32 << d;
            }
            continue;
        }
        if active_copies == 0 {
            continue;
        }
        match inst {
            MInst::Call { clobber_gpr, .. } => {
                let mut cm = *clobber_gpr & 0x7_FFFF;
                while cm != 0 && active_copies != 0 {
                    let r = cm.trailing_zeros() as u8;
                    cm &= cm - 1;
                    kill_copy(&mut copy_src, &mut active_copies, r);
                }
            }
            MInst::TlsAddr { dst, .. } => {
                for r in [0u8, 1, 16, 17] {
                    kill_copy(&mut copy_src, &mut active_copies, r);
                }
                if dst.is_phys() && dst.phys_num() < 29 {
                    kill_copy(&mut copy_src, &mut active_copies, dst.phys_num());
                }
            }
            MInst::MemCpy { .. } | MInst::SlotCopy { .. } => {
                for r in 15..=17u8 {
                    kill_copy(&mut copy_src, &mut active_copies, r);
                }
            }
            MInst::ParCopy(_) => {
                copy_src.fill(u8::MAX);
                active_copies = 0;
            }
            _ => {
                for_each_phys_def(inst, |r, is_gpr| {
                    if is_gpr {
                        kill_copy(&mut copy_src, &mut active_copies, r);
                    }
                });
                if active_copies != 0 && inst_clobbers_scratch_gpr(inst, slot_offs) {
                    kill_copy(&mut copy_src, &mut active_copies, 16);
                    kill_copy(&mut copy_src, &mut active_copies, 17);
                }
            }
        }
    }
    for r in 15..=17u8 {
        kill_copy(&mut copy_src, &mut active_copies, r);
    }
    copy_src
}

/// Wave 118: Scans back up to 4 instructions for a dead `ShiftImm { dst: target_reg, is64, kind, lhs: orig, amt }`
/// with no intervening use/def/scratch clobber of `target_reg` or `orig` (for shifted-register ALU/Cmp/Tst and
/// scaled-register `ldr/str [base, idx, lsl #s]` folding!).
#[inline]
fn find_dead_shift_imm_a64(
    insts: &[MInst],
    i: usize,
    target_reg: VReg,
    is64: bool,
    allow_ror: bool,
    slot_offs: &[u32],
) -> Option<(usize, VReg, ShiftKind, u8)> {
    if i == 0 || !target_reg.is_phys() || target_reg.phys_num() >= 31 {
        return None;
    }
    let tnum = target_reg.phys_num();
    let w: u8 = if is64 { 64 } else { 32 };
    let lo = i.saturating_sub(4);
    let mut between_defs = 0u32;
    let mut scratch_clob = false;
    for k in (lo..i).rev() {
        if matches!(insts[k], MInst::Nop) {
            continue;
        }
        if let MInst::ShiftImm { dst: sd, is64: s64, kind, lhs: orig, amt } = insts[k]
            && sd == target_reg
            && s64 == is64
            && amt > 0
            && amt < w
            && orig.is_phys()
            && orig.phys_num() < 31
            && (between_defs & (1u32 << orig.phys_num())) == 0
            && (!scratch_clob || !(15..=17).contains(&orig.phys_num()))
        {
            let sk = match kind {
                0 => Some(ShiftKind::Lsl),
                1 => Some(ShiftKind::Lsr),
                2 => Some(ShiftKind::Asr),
                3 if allow_ror => Some(ShiftKind::Ror),
                _ => None,
            };
            return sk.map(|sh| (k, orig, sh, amt));
        }
        if matches!(
            insts[k],
            MInst::Call { .. }
                | MInst::TailCall { .. }
                | MInst::TlsAddr { .. }
                | MInst::ParCopy(_)
                | MInst::Jump(_)
                | MInst::BCond { .. }
                | MInst::Cbz { .. }
                | MInst::Tbz { .. }
                | MInst::Ret { .. }
                | MInst::Trap
        ) {
            break;
        }
        let mut touches_t = false;
        for_each_gpr_use(&insts[k], |u| {
            if u == tnum {
                touches_t = true;
            }
        });
        for_each_phys_def(&insts[k], |d, is_gpr| {
            if is_gpr && d < 31 {
                between_defs |= 1u32 << d;
                if d == tnum {
                    touches_t = true;
                }
            }
        });
        if inst_clobbers_scratch_gpr(&insts[k], slot_offs) {
            scratch_clob = true;
            if (15..=17).contains(&tnum) {
                touches_t = true;
            }
        }
        if touches_t {
            break;
        }
    }
    None
}

/// Wave 119: Finds a dead single-use `IntUn(Not|Neg)` defining `target_reg` within `1..=4` prior insts
/// with no intervening use/def/scratch clobber of `target_reg` or `orig`.
#[inline]
fn find_dead_int_un_a64(
    insts: &[MInst],
    i: usize,
    target_reg: VReg,
    is64: bool,
    want_op: crate::ir::IntUnOp,
    slot_offs: &[u32],
) -> Option<(usize, VReg)> {
    if i == 0 || !target_reg.is_phys() || target_reg.phys_num() >= 31 {
        return None;
    }
    let tnum = target_reg.phys_num();
    let lo = i.saturating_sub(4);
    let mut between_defs = 0u32;
    let mut scratch_clob = false;
    for k in (lo..i).rev() {
        if matches!(insts[k], MInst::Nop) {
            continue;
        }
        if let MInst::IntUn { dst: ud, is64: u64_, op, src: orig, .. } = insts[k]
            && ud == target_reg
            && u64_ == is64
            && op == want_op
            && orig.is_phys()
            && orig.phys_num() < 31
            && (between_defs & (1u32 << orig.phys_num())) == 0
            && (!scratch_clob || !(15..=17).contains(&orig.phys_num()))
        {
            return Some((k, orig));
        }
        if matches!(
            insts[k],
            MInst::Call { .. }
                | MInst::TailCall { .. }
                | MInst::TlsAddr { .. }
                | MInst::ParCopy(_)
                | MInst::Jump(_)
                | MInst::BCond { .. }
                | MInst::Cbz { .. }
                | MInst::Tbz { .. }
                | MInst::Ret { .. }
                | MInst::Trap
        ) {
            break;
        }
        let mut touches_t = false;
        for_each_gpr_use(&insts[k], |u| {
            if u == tnum {
                touches_t = true;
            }
        });
        for_each_phys_def(&insts[k], |d, is_gpr| {
            if is_gpr && d < 31 {
                between_defs |= 1u32 << d;
                if d == tnum {
                    touches_t = true;
                }
            }
        });
        if inst_clobbers_scratch_gpr(&insts[k], slot_offs) {
            scratch_clob = true;
            if (15..=17).contains(&tnum) {
                touches_t = true;
            }
        }
        if touches_t {
            break;
        }
    }
    None
}

/// Wave 119: Finds a dead single-use 32->64-bit `Extend` (`Uxtw`/`Sxtw`) defining `target_reg` within `1..=4`
/// prior insts with no intervening use/def/scratch clobber of `target_reg` or `orig` (for `ldr/str [base, wIdx, uxtw/sxtw]`).
#[inline]
fn find_dead_ext32_a64(
    insts: &[MInst],
    i: usize,
    target_reg: VReg,
    slot_offs: &[u32],
) -> Option<(usize, VReg, crate::isel::MemIdxExt)> {
    if i == 0 || !target_reg.is_phys() || target_reg.phys_num() >= 31 {
        return None;
    }
    let tnum = target_reg.phys_num();
    let lo = i.saturating_sub(4);
    let mut between_defs = 0u32;
    let mut scratch_clob = false;
    for k in (lo..i).rev() {
        if matches!(insts[k], MInst::Nop) {
            continue;
        }
        if let MInst::Extend { dst: ed, dst_64: true, src_bits: 32, signed, src: orig } = insts[k]
            && ed == target_reg
            && orig.is_phys()
            && orig.phys_num() < 31
            && (between_defs & (1u32 << orig.phys_num())) == 0
            && (!scratch_clob || !(15..=17).contains(&orig.phys_num()))
        {
            let ext = if signed { crate::isel::MemIdxExt::Sxtw } else { crate::isel::MemIdxExt::Uxtw };
            return Some((k, orig, ext));
        }
        if matches!(
            insts[k],
            MInst::Call { .. }
                | MInst::TailCall { .. }
                | MInst::TlsAddr { .. }
                | MInst::ParCopy(_)
                | MInst::Jump(_)
                | MInst::BCond { .. }
                | MInst::Cbz { .. }
                | MInst::Tbz { .. }
                | MInst::Ret { .. }
                | MInst::Trap
        ) {
            break;
        }
        let mut touches_t = false;
        for_each_gpr_use(&insts[k], |u| {
            if u == tnum {
                touches_t = true;
            }
        });
        for_each_phys_def(&insts[k], |d, is_gpr| {
            if is_gpr && d < 31 {
                between_defs |= 1u32 << d;
                if d == tnum {
                    touches_t = true;
                }
            }
        });
        if inst_clobbers_scratch_gpr(&insts[k], slot_offs) {
            scratch_clob = true;
            if (15..=17).contains(&tnum) {
                touches_t = true;
            }
        }
        if touches_t {
            break;
        }
    }
    None
}

/// Wave 118 + Wave 119: Folds a dead single-use `ShiftImm`, `IntUn(Not)` (`And|Orr|Eor|Bic|Orn|Eon` <-> inverted
/// op!), or `IntUn(Neg)` (`Add|Sub` <-> `Sub|Add`) operand directly into `AluShift(amt == 0)` (2i -> 1i!).
#[allow(clippy::too_many_arguments)]
fn try_fold_dead_shift_into_alu_a64(
    insts: &mut [MInst],
    i: usize,
    dst: VReg,
    is64: bool,
    op: AluOp,
    al: VReg,
    ar: VReg,
    live_gpr: u32,
    slot_offs: &[u32],
    any_nop: &mut bool,
) -> bool {
    if i == 0 || al == ar || !dst.is_phys() || dst.phys_num() >= 29 || (live_gpr & (1u32 << dst.phys_num())) == 0 {
        return false;
    }
    let allow_ror = !matches!(op, AluOp::Add | AluOp::Sub);
    let comm = matches!(op, AluOp::Add | AluOp::And | AluOp::Orr | AluOp::Eor);
    if ar.is_phys()
        && ar.phys_num() < 31
        && ((live_gpr & (1u32 << ar.phys_num())) == 0 || dst == ar)
        && al.is_phys()
        && (al.phys_num() < 31 || al == PHYS_XZR)
        && let Some((k, orig, shift, amt)) = find_dead_shift_imm_a64(insts, i, ar, is64, allow_ror, slot_offs)
    {
        insts[k] = MInst::Nop;
        insts[i] = MInst::AluShift { dst, is64, op, lhs: al, rhs: orig, shift, amt };
        *any_nop = true;
        return true;
    }
    if comm
        && al.is_phys()
        && al.phys_num() < 31
        && ((live_gpr & (1u32 << al.phys_num())) == 0 || dst == al)
        && ar.is_phys()
        && (ar.phys_num() < 31 || ar == PHYS_XZR)
        && let Some((k, orig, shift, amt)) = find_dead_shift_imm_a64(insts, i, al, is64, allow_ror, slot_offs)
    {
        insts[k] = MInst::Nop;
        insts[i] = MInst::AluShift { dst, is64, op, lhs: ar, rhs: orig, shift, amt };
        *any_nop = true;
        return true;
    }
    // Wave 119: Fold dead `IntUn(Not)` -> `Bic|Orn|Eon|And|Orr|Eor` and dead `IntUn(Neg)` -> `Sub|Add` (2i -> 1i!).
    let (want_un, flipped_op) = match op {
        AluOp::And => (crate::ir::IntUnOp::Not, AluOp::Bic),
        AluOp::Orr => (crate::ir::IntUnOp::Not, AluOp::Orn),
        AluOp::Eor => (crate::ir::IntUnOp::Not, AluOp::Eon),
        AluOp::Bic => (crate::ir::IntUnOp::Not, AluOp::And),
        AluOp::Orn => (crate::ir::IntUnOp::Not, AluOp::Orr),
        AluOp::Eon => (crate::ir::IntUnOp::Not, AluOp::Eor),
        AluOp::Add => (crate::ir::IntUnOp::Neg, AluOp::Sub),
        AluOp::Sub => (crate::ir::IntUnOp::Neg, AluOp::Add),
    };
    if ar.is_phys()
        && ar.phys_num() < 31
        && ((live_gpr & (1u32 << ar.phys_num())) == 0 || dst == ar)
        && al.is_phys()
        && (al.phys_num() < 31 || al == PHYS_XZR)
        && let Some((k, orig)) = find_dead_int_un_a64(insts, i, ar, is64, want_un, slot_offs)
    {
        insts[k] = MInst::Nop;
        insts[i] = MInst::AluShift { dst, is64, op: flipped_op, lhs: al, rhs: orig, shift: ShiftKind::Lsl, amt: 0 };
        *any_nop = true;
        return true;
    }
    if comm
        && al.is_phys()
        && al.phys_num() < 31
        && ((live_gpr & (1u32 << al.phys_num())) == 0 || dst == al)
        && ar.is_phys()
        && (ar.phys_num() < 31 || ar == PHYS_XZR)
        && let Some((k, orig)) = find_dead_int_un_a64(insts, i, al, is64, want_un, slot_offs)
    {
        insts[k] = MInst::Nop;
        insts[i] = MInst::AluShift { dst, is64, op: flipped_op, lhs: ar, rhs: orig, shift: ShiftKind::Lsl, amt: 0 };
        *any_nop = true;
        return true;
    }
    false
}

fn run_backward_mov_pass_a64(
    insts: &mut [MInst],
    slot_offs: &[u32],
    bi: usize,
    live_in_gpr: &[u32],
    any_nop: &mut bool,
) {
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
            MInst::BCond { cond, target } => {
                live_gpr |= get_live(target);
                // Catch single-bit `TstImm`, sign-bit `CmpImm(#0)` -> `Tbz`, OR zero-test `CmpImm(#0)` + `b.eq/ne/hi/ls` -> `Cbz/Cbnz`!
                if matches!(cond, Cond::Eq | Cond::Ne | Cond::Hi | Cond::Ls | Cond::Lt | Cond::Ge | Cond::Mi | Cond::Pl)
                    && nzcv_dead_after(insts, i)
                {
                    let mut written_gprs = 0u32;
                    let lo = i.saturating_sub(6);
                    for k in (lo..i).rev() {
                        match insts[k] {
                            MInst::Nop => continue,
                            MInst::TstImm { is64, lhs, enc }
                                if matches!(cond, Cond::Eq | Cond::Ne)
                                    && lhs.is_phys()
                                    && lhs.phys_num() < 31
                                    && (written_gprs & (1u32 << lhs.phys_num())) == 0
                                    && let Some(bit) = decode_single_bit_logical_imm(is64, enc) =>
                            {
                                insts[k] = MInst::Nop;
                                insts[i] = MInst::Tbz { reg: lhs, bit, nonzero: cond == Cond::Ne, target };
                                *any_nop = true;
                                live_gpr |= 1u32 << lhs.phys_num();
                                break;
                            }
                            MInst::CmpImm { is64, is_cmn: false, lhs, imm12: 0 }
                                if matches!(cond, Cond::Eq | Cond::Ne | Cond::Hi | Cond::Ls)
                                    && lhs.is_phys()
                                    && lhs.phys_num() < 31
                                    && (written_gprs & (1u32 << lhs.phys_num())) == 0 =>
                            {
                                insts[k] = MInst::Nop;
                                insts[i] = MInst::Cbz {
                                    reg: lhs,
                                    is64,
                                    nonzero: matches!(cond, Cond::Ne | Cond::Hi),
                                    target,
                                };
                                *any_nop = true;
                                live_gpr |= 1u32 << lhs.phys_num();
                                break;
                            }
                            MInst::CmpImm { is64, is_cmn: false, lhs, imm12: 0 }
                                if matches!(cond, Cond::Lt | Cond::Ge | Cond::Mi | Cond::Pl)
                                    && lhs.is_phys()
                                    && lhs.phys_num() < 31
                                    && (written_gprs & (1u32 << lhs.phys_num())) == 0 =>
                            {
                                insts[k] = MInst::Nop;
                                let mut tbz_reg = lhs;
                                let mut tbz_bit = if is64 { 63 } else { 31 };
                                // Immediately fold dead `sxtb/sxth lhs, src; cmp lhs, #0; b.lt/ge` -> `tbnz/tbz src, #7/#15`!
                                if k > 0
                                    && (live_gpr & (1u32 << lhs.phys_num())) == 0
                                    && let MInst::Extend { dst: ed, dst_64, src_bits, signed: true, src } =
                                        insts[k - 1]
                                    && ed == lhs
                                    && matches!(src_bits, 8 | 16 | 32)
                                    && (dst_64 || !is64)
                                    && src.is_phys()
                                    && src.phys_num() < 31
                                    && (written_gprs & (1u32 << src.phys_num())) == 0
                                {
                                    insts[k - 1] = MInst::Nop;
                                    tbz_reg = src;
                                    tbz_bit = src_bits - 1;
                                }
                                insts[i] = MInst::Tbz {
                                    reg: tbz_reg,
                                    bit: tbz_bit,
                                    nonzero: matches!(cond, Cond::Lt | Cond::Mi),
                                    target,
                                };
                                *any_nop = true;
                                live_gpr |= 1u32 << tbz_reg.phys_num();
                                break;
                            }
                            ref inst if preserves_nzcv_for_tst_sink(inst) => {
                                for_each_phys_def(inst, |r, is_gpr| {
                                    if is_gpr && r < 31 {
                                        written_gprs |= 1u32 << r;
                                    }
                                });
                            }
                            _ => break,
                        }
                    }
                }
                // Dead `CSel` before `BCond` (e.g. `subs x11, x10, #0x40; csel x11, xzr, x11, lo; b.lo grow`):
                // when `dst` is dead on the taken `target` edge and `CSel` selects `dst` unchanged on fallthrough (`!cond`),
                // `CSel` is a 100% no-op on EVERY execution path — delete it!
                if i > 0
                    && let MInst::CSel { dst, is64: true, op: CsOp::Csel, cond: c2, tval, fval } = insts[i - 1]
                    && dst.is_phys()
                    && dst.phys_num() < 29
                    && (get_live(target) & (1u32 << dst.phys_num())) == 0
                    && ((c2 == cond && fval == dst) || (c2 == cond.invert() && tval == dst))
                {
                    insts[i - 1] = MInst::Nop;
                    *any_nop = true;
                }
                continue;
            }
            MInst::Cbz { reg, is64, nonzero, target } => {
                live_gpr |= get_live(target);
                // Fuse `Cset(d, cond); [0..3 NZCV-preserving insts not touching d]; Cbz/Cbnz(d, target)`
                // (when `d` is dead after branch!) -> `BCond`, and if immediately preceded by `CmpImm(lhs, #0)`
                // with dead flags -> single `Cbz/Cbnz(lhs, target)` (3i -> 1i in `Sharded::lock` & `associated_items`!).
                let found_cset = if i > 0
                    && reg.is_phys()
                    && reg.phys_num() < 31
                    && (live_gpr & (1u32 << reg.phys_num())) == 0
                {
                    let rnum = reg.phys_num();
                    let lo = i.saturating_sub(4);
                    let mut res = None;
                    for k in (lo..i).rev() {
                        if matches!(insts[k], MInst::Nop) {
                            continue;
                        }
                        if let MInst::Cset { dst, cond } = insts[k]
                            && dst == reg
                        {
                            res = Some((k, cond));
                            break;
                        }
                        if !preserves_nzcv_a64(&insts[k]) {
                            break;
                        }
                        let mut touches = false;
                        for_each_gpr_use(&insts[k], |r| {
                            if r == rnum {
                                touches = true;
                            }
                        });
                        for_each_phys_def(&insts[k], |r, is_gpr| {
                            if is_gpr && r == rnum {
                                touches = true;
                            }
                        });
                        if touches {
                            break;
                        }
                    }
                    res
                } else {
                    None
                };
                if let Some((cset_idx, cond)) = found_cset {
                    let new_cond = if nonzero { cond } else { cond.invert() };
                    insts[cset_idx] = MInst::Nop;
                    *any_nop = true;
                    let adjacent = cset_idx + 1 == i;
                    let flags_dead_after = nzcv_dead_after(insts, i);
                    if adjacent
                        && i >= 2
                        && flags_dead_after
                        && matches!(new_cond, Cond::Eq | Cond::Ne)
                        && let MInst::CmpImm { is64: c64, is_cmn: false, lhs, imm12: 0 } = insts[i - 2]
                        && lhs.is_phys()
                        && lhs.phys_num() < 31
                    {
                        insts[i - 2] = MInst::Nop;
                        insts[i] = MInst::Cbz { reg: lhs, is64: c64, nonzero: new_cond == Cond::Ne, target };
                        live_gpr |= 1u32 << lhs.phys_num();
                    } else if adjacent
                        && i >= 2
                        && flags_dead_after
                        && matches!(new_cond, Cond::Lt | Cond::Ge | Cond::Mi | Cond::Pl)
                        && let MInst::CmpImm { is64: c64, is_cmn: false, lhs, imm12: 0 } = insts[i - 2]
                        && lhs.is_phys()
                        && lhs.phys_num() < 31
                    {
                        insts[i - 2] = MInst::Nop;
                        insts[i] = MInst::Tbz {
                            reg: lhs,
                            bit: if c64 { 63 } else { 31 },
                            nonzero: matches!(new_cond, Cond::Lt | Cond::Mi),
                            target,
                        };
                        live_gpr |= 1u32 << lhs.phys_num();
                    } else if i >= 2
                        && flags_dead_after
                        && matches!(new_cond, Cond::Eq | Cond::Ne)
                        && let MInst::TstImm { is64: t64, lhs, enc } = insts[i - 2]
                        && lhs.is_phys()
                        && lhs.phys_num() < 31
                        && let Some(bit) = decode_single_bit_logical_imm(t64, enc)
                    {
                        insts[i - 2] = MInst::Nop;
                        insts[i] = MInst::Tbz { reg: lhs, bit, nonzero: new_cond == Cond::Ne, target };
                        live_gpr |= 1u32 << lhs.phys_num();
                    } else {
                        insts[i] = MInst::BCond { cond: new_cond, target };
                    }
                    let _ = is64;
                    continue;
                }
                // Fuse `AtomicCas { dst_ok, .. }; Cbz/Cbnz(dst_ok, target)` (when `dst_ok` is dead after branch!)
                // into `AtomicCas { dst_ok: PHYS_XZR, .. }; BCond(Eq|Ne, target)` (drops `cset` + `cbz` -> `b.eq`/`b.ne`!).
                if i > 0
                    && reg.is_phys()
                    && reg.phys_num() < 31
                    && (live_gpr & (1u32 << reg.phys_num())) == 0
                    && let MInst::AtomicCas { dst_ok, .. } = &mut insts[i - 1]
                    && *dst_ok == reg
                {
                    *dst_ok = PHYS_XZR;
                    insts[i] = MInst::BCond { cond: if nonzero { Cond::Eq } else { Cond::Ne }, target };
                    continue;
                }
                // Fuse dead-def single-bit `LogicImm(And, 1 << k)`, top-bit `ShiftImm(Lsr, 31|63)`, or 1-bit `Bitfield(ubfx)`
                // + `[<= 5 independent insts]` + `Cbz/Cbnz(dst, target)` -> single `Tbz`/`Tbnz`!
                if i > 0
                    && !matches!(insts.last(), Some(MInst::Trap))
                    && reg.is_phys()
                    && reg.phys_num() < 31
                    && (live_gpr & (1u32 << reg.phys_num())) == 0
                {
                    let r_num = reg.phys_num();
                    let lo = i.saturating_sub(6);
                    let mut written = 0u32;
                    let mut scratch_clob = false;
                    let mut fused_tbz: Option<(usize, VReg, u8)> = None;
                    for k in (lo..i).rev() {
                        match insts[k] {
                            MInst::Nop => continue,
                            MInst::Call { .. }
                            | MInst::TailCall { .. }
                            | MInst::TlsAddr { .. }
                            | MInst::ParCopy(_)
                            | MInst::Jump(_)
                            | MInst::BCond { .. }
                            | MInst::Cbz { .. }
                            | MInst::Tbz { .. }
                            | MInst::Ret { .. }
                            | MInst::Trap => break,
                            MInst::LogicImm { dst, is64: l64, op: AluOp::And, lhs, enc }
                                if dst == reg
                                    && lhs.is_phys()
                                    && lhs.phys_num() < 31
                                    && let Some(bit) = decode_single_bit_logical_imm(l64, enc)
                                    && (is64 || bit < 32) =>
                            {
                                let sn = lhs.phys_num();
                                if (written & (1u32 << sn)) == 0 && (!scratch_clob || !(15..=17).contains(&sn)) {
                                    fused_tbz = Some((k, lhs, bit));
                                }
                                break;
                            }
                            MInst::ShiftImm { dst, is64: s64, kind: 1 | 2, lhs, amt }
                                if dst == reg
                                    && lhs.is_phys()
                                    && lhs.phys_num() < 31
                                    && amt == if s64 { 63 } else { 31 } =>
                            {
                                let sn = lhs.phys_num();
                                if (written & (1u32 << sn)) == 0 && (!scratch_clob || !(15..=17).contains(&sn)) {
                                    fused_tbz = Some((k, lhs, amt));
                                }
                                break;
                            }
                            MInst::Bitfield { dst, is64: b64, signed: false, src, lsb, width: 1 }
                                if dst == reg
                                    && src.is_phys()
                                    && src.phys_num() < 31
                                    && lsb < if b64 { 64 } else { 32 } =>
                            {
                                let sn = src.phys_num();
                                if (written & (1u32 << sn)) == 0 && (!scratch_clob || !(15..=17).contains(&sn)) {
                                    fused_tbz = Some((k, src, lsb));
                                }
                                break;
                            }
                            ref mid => {
                                let mut touches_r = false;
                                for_each_gpr_use(mid, |u| {
                                    if u == r_num {
                                        touches_r = true;
                                    }
                                });
                                for_each_phys_def(mid, |d, is_gpr| {
                                    if is_gpr && d < 31 {
                                        written |= 1u32 << d;
                                        if d == r_num {
                                            touches_r = true;
                                        }
                                    }
                                });
                                if inst_clobbers_scratch_gpr(mid, slot_offs) {
                                    scratch_clob = true;
                                    if (15..=17).contains(&r_num) {
                                        touches_r = true;
                                    }
                                }
                                if touches_r {
                                    break;
                                }
                            }
                        }
                    }
                    if let Some((k, src, bit)) = fused_tbz {
                        insts[k] = MInst::Nop;
                        insts[i] = MInst::Tbz { reg: src, bit, nonzero, target };
                        *any_nop = true;
                        live_gpr |= 1u32 << src.phys_num();
                        continue;
                    }
                    // Fuse dead `uxtb/uxth/sxtb/sxth reg, src; cbz/cbnz reg, target` (when NZCV dead after branch!)
                    // into Apple Silicon 1-uop macro-fused `tst src, #0xff/#0xffff; b.eq/b.ne target`!
                    if nzcv_dead_after(insts, i)
                        && let MInst::Extend { dst, src, src_bits, .. } = insts[i - 1]
                        && dst == reg
                        && matches!(src_bits, 8 | 16)
                        && src.is_phys()
                        && src.phys_num() < 31
                        && let Some(enc) =
                            crate::isel::encode_logical_imm(if src_bits == 8 { 0xFF } else { 0xFFFF }, false)
                    {
                        insts[i - 1] = MInst::TstImm { is64: false, lhs: src, enc };
                        insts[i] = MInst::BCond { cond: if nonzero { Cond::Ne } else { Cond::Eq }, target };
                        live_gpr |= 1u32 << src.phys_num();
                        continue;
                    }
                    // Wave 122: Fuse dead `lsr/lsl reg, src, #amt; cbz/cbnz reg, target` (when NZCV dead after branch!,
                    // e.g. I-07 class-0 `lsr x_cls, x_rel, #26; cbnz x_cls, slow_bb`) into Apple Silicon 1-uop
                    // macro-fused `tst src, #mask; b.eq/b.ne target` with ZERO temp register write!
                    if nzcv_dead_after(insts, i)
                        && let MInst::ShiftImm { dst, is64: s64, kind: kind @ (0 | 1), lhs: src, amt } = insts[i - 1]
                        && dst == reg
                        && s64 == is64
                        && amt > 0
                        && amt < (if is64 { 64 } else { 32 })
                        && src.is_phys()
                        && src.phys_num() < 31
                    {
                        let width = if is64 { 64u32 } else { 32u32 };
                        let wmask = if is64 { !0u64 } else { 0xFFFF_FFFFu64 };
                        let mask = match kind {
                            1 => ((!0u64) << amt) & wmask,                  // Lsr
                            0 => (1u64 << (width - amt as u32)) - 1,        // Lsl
                            _ => unreachable!(),
                        };
                        if let Some(enc) = crate::isel::encode_logical_imm(mask, is64) {
                            insts[i - 1] = MInst::TstImm { is64, lhs: src, enc };
                            insts[i] = MInst::BCond { cond: if nonzero { Cond::Ne } else { Cond::Eq }, target };
                            live_gpr |= 1u32 << src.phys_num();
                            continue;
                        }
                    }
                    // Wave 115: Fuse dead `sub/eor/and reg, a, b [, shift]; cbz/cbnz reg, target` (when NZCV dead!)
                    // into Apple Silicon 1-uop macro-fused `cmp/tst a, b [, shift]; b.eq/b.ne target`!
                    if nzcv_dead_after(insts, i)
                        && let Some(prev_k) = (0..i).rev().find(|&k| !matches!(insts[k], MInst::Nop))
                        && let MInst::AluShift { dst, is64: a64, op, lhs: a, rhs: b, shift, amt } = insts[prev_k]
                        && dst == reg
                        && a64 == is64
                        && a.is_phys()
                        && b.is_phys()
                        && ((matches!(op, AluOp::Sub | AluOp::Eor) && shift != ShiftKind::Ror) || op == AluOp::And)
                    {
                        insts[prev_k] = if op == AluOp::And {
                            MInst::TstReg { is64, lhs: a, rhs: b, shift, amt }
                        } else {
                            MInst::CmpReg { is64, lhs: a, rhs: b, shift, amt }
                        };
                        insts[i] = MInst::BCond { cond: if nonzero { Cond::Ne } else { Cond::Eq }, target };
                        continue;
                    }
                }
                if reg.is_phys() && reg.phys_num() < 31 {
                    live_gpr |= 1u32 << reg.phys_num();
                }
                continue;
            }
            MInst::AtomicCas { ref mut dst_old, ref mut dst_ok, ptr, expected, desired, .. } => {
                // Suppress unused `mov d_old, rs` / `cset d_ok, eq` in `emit_a64` whenever `dst_old`/`dst_ok` is dead!
                if dst_old.is_phys() && dst_old.phys_num() < 29 {
                    if (live_gpr & (1u32 << dst_old.phys_num())) == 0 {
                        *dst_old = PHYS_XZR;
                    } else {
                        live_gpr &= !(1u32 << dst_old.phys_num());
                    }
                }
                if dst_ok.is_phys() && dst_ok.phys_num() < 29 {
                    if (live_gpr & (1u32 << dst_ok.phys_num())) == 0 {
                        *dst_ok = PHYS_XZR;
                    } else {
                        live_gpr &= !(1u32 << dst_ok.phys_num());
                    }
                }
                for u in [ptr, expected, desired] {
                    if u.is_phys() && u.phys_num() < 31 {
                        live_gpr |= 1u32 << u.phys_num();
                    }
                }
                continue;
            }
            MInst::Tbz { reg, bit, nonzero, target } => {
                live_gpr |= get_live(target);
                // Fold dead-def `ShiftImm(Lsr/Asr/Lsl)`, `Bitfield`, `Extend`, or `LogicImm(And)` into `Tbz`/`Tbnz`!
                let mut cur_reg = reg;
                let mut cur_bit = bit;
                if i > 0
                    && cur_reg.is_phys()
                    && cur_reg.phys_num() < 31
                    && (live_gpr & (1u32 << cur_reg.phys_num())) == 0
                {
                    let r_num = cur_reg.phys_num();
                    let lo = i.saturating_sub(6);
                    let mut written = 0u32;
                    let mut scratch_clob = false;
                    let mut fused: Option<(usize, VReg, u8, bool)> = None;
                    for k in (lo..i).rev() {
                        match insts[k] {
                            MInst::Nop => continue,
                            MInst::Call { .. }
                            | MInst::TailCall { .. }
                            | MInst::TlsAddr { .. }
                            | MInst::ParCopy(_)
                            | MInst::Jump(_)
                            | MInst::BCond { .. }
                            | MInst::Cbz { .. }
                            | MInst::Tbz { .. }
                            | MInst::Ret { .. }
                            | MInst::Trap => break,
                            MInst::ShiftImm { dst, is64: s64, kind, lhs, amt }
                                if dst == cur_reg && lhs.is_phys() && lhs.phys_num() < 31 =>
                            {
                                let w: u32 = if s64 { 64 } else { 32 };
                                let new_bit = match kind {
                                    1 if (cur_bit as u32) < w && (cur_bit as u32 + amt as u32) < w => {
                                        Some(cur_bit + amt)
                                    }
                                    2 if (cur_bit as u32) < w => {
                                        Some(((cur_bit as u32 + amt as u32).min(w - 1)) as u8)
                                    }
                                    0 if (cur_bit as u32) < w && cur_bit >= amt => Some(cur_bit - amt),
                                    _ => None,
                                };
                                let sn = lhs.phys_num();
                                if let Some(nb) = new_bit
                                    && (written & (1u32 << sn)) == 0
                                    && (!scratch_clob || !(15..=17).contains(&sn))
                                {
                                    fused = Some((k, lhs, nb, false));
                                }
                                break;
                            }
                            MInst::Bitfield { dst, is64: b64, signed, src, lsb, width }
                                if dst == cur_reg && src.is_phys() && src.phys_num() < 31 && width > 0 =>
                            {
                                let w: u32 = if b64 { 64 } else { 32 };
                                let new_bit = if cur_bit < width && (lsb as u32 + cur_bit as u32) < w {
                                    Some(lsb + cur_bit)
                                } else if signed
                                    && cur_bit >= width
                                    && (cur_bit as u32) < w
                                    && (lsb as u32 + width as u32 - 1) < w
                                {
                                    Some(lsb + width - 1)
                                } else {
                                    None
                                };
                                let sn = src.phys_num();
                                if let Some(nb) = new_bit
                                    && (written & (1u32 << sn)) == 0
                                    && (!scratch_clob || !(15..=17).contains(&sn))
                                {
                                    fused = Some((k, src, nb, false));
                                }
                                break;
                            }
                            MInst::Extend { dst, dst_64, src_bits, signed, src }
                                if dst == cur_reg && src.is_phys() && src.phys_num() < 31 && src_bits > 0 =>
                            {
                                let new_bit = if cur_bit < src_bits {
                                    Some(cur_bit)
                                } else if signed && (dst_64 || cur_bit < 32) {
                                    Some(src_bits - 1)
                                } else {
                                    None
                                };
                                let sn = src.phys_num();
                                if let Some(nb) = new_bit
                                    && (written & (1u32 << sn)) == 0
                                    && (!scratch_clob || !(15..=17).contains(&sn))
                                {
                                    fused = Some((k, src, nb, false));
                                }
                                break;
                            }
                            MInst::LogicImm { dst, is64: l64, op: AluOp::And, lhs, enc }
                                if dst == cur_reg
                                    && lhs.is_phys()
                                    && lhs.phys_num() < 31
                                    && logical_imm_has_bit(l64, enc, cur_bit) =>
                            {
                                let sn = lhs.phys_num();
                                if (written & (1u32 << sn)) == 0 && (!scratch_clob || !(15..=17).contains(&sn)) {
                                    fused = Some((k, lhs, cur_bit, false));
                                }
                                break;
                            }
                            // Wave 115: Fold dead `mvn r, src` / `eor r, src, #imm` / `orr r, src, #imm` (bit clear)
                            // directly into `tbz`/`tbnz src, #bit` (inverting polarity when the tested bit flips!).
                            MInst::IntUn { dst, is64: n64, op: IntUnOp::Not, src, .. }
                                if dst == cur_reg
                                    && src.is_phys()
                                    && src.phys_num() < 31
                                    && (n64 || cur_bit < 32) =>
                            {
                                let sn = src.phys_num();
                                if (written & (1u32 << sn)) == 0 && (!scratch_clob || !(15..=17).contains(&sn)) {
                                    fused = Some((k, src, cur_bit, true));
                                }
                                break;
                            }
                            MInst::LogicImm { dst, is64: l64, op: AluOp::Eor, lhs, enc }
                                if dst == cur_reg
                                    && lhs.is_phys()
                                    && lhs.phys_num() < 31
                                    && (l64 || cur_bit < 32) =>
                            {
                                let sn = lhs.phys_num();
                                if (written & (1u32 << sn)) == 0 && (!scratch_clob || !(15..=17).contains(&sn)) {
                                    let flip = logical_imm_has_bit(l64, enc, cur_bit);
                                    fused = Some((k, lhs, cur_bit, flip));
                                }
                                break;
                            }
                            MInst::LogicImm { dst, is64: l64, op: AluOp::Orr, lhs, enc }
                                if dst == cur_reg
                                    && lhs.is_phys()
                                    && lhs.phys_num() < 31
                                    && (l64 || cur_bit < 32)
                                    && !logical_imm_has_bit(l64, enc, cur_bit) =>
                            {
                                let sn = lhs.phys_num();
                                if (written & (1u32 << sn)) == 0 && (!scratch_clob || !(15..=17).contains(&sn)) {
                                    fused = Some((k, lhs, cur_bit, false));
                                }
                                break;
                            }
                            ref mid => {
                                let mut touches_r = false;
                                for_each_gpr_use(mid, |u| {
                                    if u == r_num {
                                        touches_r = true;
                                    }
                                });
                                for_each_phys_def(mid, |d, is_gpr| {
                                    if is_gpr && d < 31 {
                                        written |= 1u32 << d;
                                        if d == r_num {
                                            touches_r = true;
                                        }
                                    }
                                });
                                if inst_clobbers_scratch_gpr(mid, slot_offs) {
                                    scratch_clob = true;
                                    if (15..=17).contains(&r_num) {
                                        touches_r = true;
                                    }
                                }
                                if touches_r {
                                    break;
                                }
                            }
                        }
                    }
                    if let Some((k, src, nb, flip_nz)) = fused {
                        insts[k] = MInst::Nop;
                        insts[i] = MInst::Tbz { reg: src, bit: nb, nonzero: nonzero ^ flip_nz, target };
                        *any_nop = true;
                        cur_reg = src;
                        cur_bit = nb;
                    }
                }
                let _ = cur_bit;
                if cur_reg.is_phys() && cur_reg.phys_num() < 31 {
                    live_gpr |= 1u32 << cur_reg.phys_num();
                }
                continue;
            }
            MInst::Call { ref target, arg_gpr_mask, ret_gpr_mask, clobber_gpr, lpad, .. } => {
                let lp_live = lpad.map_or(0, |lp| get_live(lp) & !0x0007_FFFF);
                let kill = clobber_gpr | (ret_gpr_mask as u32);
                live_gpr = (live_gpr & !kill) | lp_live | (arg_gpr_mask as u32);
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
                // Match `regalloc.rs`: `TlsAddr` preserves `x2..=x15`, clobbering ONLY `x0, x1, x16, x17` (`0x0003_0003`)!
                live_gpr &= !0x0003_0003;
                continue;
            }
            MInst::MovImm { dst, .. }
            | MInst::SlotAddr { dst, .. }
            | MInst::Extend { dst, .. }
            | MInst::Cset { dst, .. }
            | MInst::CSel { dst, .. }
                if dst.is_phys() && dst.phys_num() < 29 =>
            {
                if (live_gpr & (1u32 << dst.phys_num())) == 0 {
                    insts[i] = MInst::Nop;
                    *any_nop = true;
                } else {
                    // Fuse `ShiftImm(Lsr, tmp, orig, amt); [0..3 non-clobbering]; Extend(dst, tmp, src_bits, signed)`
                    // (when `tmp` is dead!) into single `Bitfield(ubfx/sbfx, dst, orig, lsb: amt, width: src_bits)`!
                    if i > 0
                        && let MInst::Extend { dst: ed, dst_64, src_bits, signed, src } = insts[i]
                        && src.is_phys()
                        && src.phys_num() < 31
                        && src_bits > 0
                        && ((live_gpr & (1u32 << src.phys_num())) == 0 || src == ed)
                    {
                        let snum = src.phys_num();
                        let lo = i.saturating_sub(4);
                        let mut between_defs = 0u32;
                        let mut scratch_clob = false;
                        for k in (lo..i).rev() {
                            if matches!(insts[k], MInst::Nop) {
                                continue;
                            }
                            if let MInst::ShiftImm { dst: sd, is64: s64, kind: 1, lhs: orig, amt } = insts[k]
                                && sd == src
                                && orig.is_phys()
                                && orig.phys_num() < 31
                                && (!signed || s64 == dst_64)
                                && (amt as u16) + (src_bits as u16) <= if s64 { 64 } else { 32 }
                                && (between_defs & (1u32 << orig.phys_num())) == 0
                                && (!scratch_clob || !(15..=17).contains(&orig.phys_num()))
                            {
                                insts[k] = MInst::Nop;
                                insts[i] = MInst::Bitfield {
                                    dst: ed,
                                    is64: if signed { dst_64 } else { s64 },
                                    signed,
                                    src: orig,
                                    lsb: amt,
                                    width: src_bits,
                                };
                                *any_nop = true;
                                break;
                            }
                            if matches!(
                                insts[k],
                                MInst::Call { .. }
                                    | MInst::TailCall { .. }
                                    | MInst::TlsAddr { .. }
                                    | MInst::ParCopy(_)
                                    | MInst::Jump(_)
                                    | MInst::BCond { .. }
                                    | MInst::Cbz { .. }
                                    | MInst::Tbz { .. }
                                    | MInst::Ret { .. }
                                    | MInst::Trap
                            ) {
                                break;
                            }
                            let mut touches_s = false;
                            for_each_gpr_use(&insts[k], |u| {
                                if u == snum {
                                    touches_s = true;
                                }
                            });
                            for_each_phys_def(&insts[k], |d, is_gpr| {
                                if is_gpr && d < 31 {
                                    between_defs |= 1u32 << d;
                                    if d == snum {
                                        touches_s = true;
                                    }
                                }
                            });
                            if inst_clobbers_scratch_gpr(&insts[k], slot_offs) {
                                scratch_clob = true;
                                if (15..=17).contains(&snum) {
                                    touches_s = true;
                                }
                            }
                            if touches_s {
                                break;
                            }
                        }
                    } else if i > 0
                        && let MInst::Cset { dst: cd, cond: Cond::Lt | Cond::Mi } = insts[i]
                        && nzcv_dead_after(insts, i)
                        && let MInst::CmpImm { is64, is_cmn: false, lhs, imm12: 0 } = insts[i - 1]
                        && lhs.is_phys()
                        && lhs.phys_num() < 31
                    {
                        // Fold `[sxtb/sxth/sxtw lhs, orig]; cmp lhs, #0; cset cd, lt|mi` -> single `ubfx`/`lsr`!
                        if i >= 2
                            && ((live_gpr & (1u32 << lhs.phys_num())) == 0 || lhs == cd)
                            && let MInst::Extend { dst: ed, dst_64, src_bits, signed: true, src: orig } = insts[i - 2]
                            && ed == lhs
                            && matches!(src_bits, 8 | 16 | 32)
                            && (dst_64 || !is64)
                            && orig.is_phys()
                            && orig.phys_num() < 31
                        {
                            insts[i - 2] = MInst::Nop;
                            insts[i - 1] = MInst::Nop;
                            insts[i] = if src_bits == 32 {
                                MInst::ShiftImm { dst: cd, is64: false, kind: 1, lhs: orig, amt: 31 }
                            } else {
                                MInst::Bitfield {
                                    dst: cd,
                                    is64: false,
                                    signed: false,
                                    src: orig,
                                    lsb: src_bits - 1,
                                    width: 1,
                                }
                            };
                            *any_nop = true;
                        } else {
                            insts[i - 1] = MInst::Nop;
                            insts[i] = MInst::ShiftImm {
                                dst: cd,
                                is64,
                                kind: 1,
                                lhs,
                                amt: if is64 { 63 } else { 31 },
                            };
                            *any_nop = true;
                        }
                    } else if i >= 3
                        && let MInst::CSel { dst: cd, is64: _, op, cond: c2, tval, fval } = insts[i]
                        && nzcv_dead_after(insts, i)
                        && let MInst::Cset { dst: r1, cond: c1 } = insts[i - 2]
                        && r1.is_phys()
                        && r1.phys_num() < 31
                        && ((live_gpr & (1u32 << r1.phys_num())) == 0 || cd == r1)
                        && matches!(
                            insts[i - 3],
                            MInst::CmpImm { .. }
                                | MInst::CmpReg { .. }
                                | MInst::CCmpImm { .. }
                                | MInst::CCmpReg { .. }
                                | MInst::TstImm { .. }
                                | MInst::TstReg { .. }
                                | MInst::FCmp { .. }
                                | MInst::AddSubFlags { .. }
                                | MInst::AddSubImmFlags { .. }
                        )
                    {
                        // Engine 2b (`multi_cond_filter` `#2464`): collapse `cmp1; cset r1, c1; cmp2; csel/csinc d, r1, xzr, c2`
                        // (`c1 && c2`, `c1 && !c2`, `c1 || !c2`) -> `cmp1; ccmp2; cset d, c'`!
                        let mode = match op {
                            CsOp::Csel if tval == r1 && fval == PHYS_XZR => Some((c1, c2.nzcv_for(false), c2)),
                            CsOp::Csel if tval == PHYS_XZR && fval == r1 => Some((c1, c2.nzcv_for(true), c2.invert())),
                            CsOp::Csinc if tval == r1 && fval == PHYS_XZR => {
                                Some((c1.invert(), c2.nzcv_for(false), c2.invert()))
                            }
                            _ => None,
                        };
                        if let Some((ccmp_cond, nzcv, out_cond)) = mode {
                            let ccmp = match insts[i - 1] {
                                MInst::CmpImm { is64: c64, is_cmn, lhs, imm12 }
                                    if imm12 <= 31 && lhs.is_phys() && lhs.phys_num() < 31 && lhs != r1 =>
                                {
                                    Some(MInst::CCmpImm {
                                        is64: c64,
                                        is_cmn,
                                        lhs,
                                        imm5: imm12 as u8,
                                        nzcv,
                                        cond: ccmp_cond,
                                    })
                                }
                                MInst::CmpReg { is64: c64, lhs, rhs, shift: ShiftKind::Lsl, amt: 0 }
                                    if lhs.is_phys()
                                        && lhs.phys_num() < 31
                                        && rhs.is_phys()
                                        && (rhs.phys_num() < 31 || rhs == PHYS_XZR)
                                        && lhs != r1
                                        && rhs != r1 =>
                                {
                                    Some(MInst::CCmpReg {
                                        is64: c64,
                                        is_cmn: false,
                                        lhs,
                                        rhs,
                                        nzcv,
                                        cond: ccmp_cond,
                                    })
                                }
                                _ => None,
                            };
                            if let Some(cc) = ccmp {
                                insts[i - 2] = MInst::Nop;
                                insts[i - 1] = cc;
                                insts[i] = MInst::Cset { dst: cd, cond: out_cond };
                                *any_nop = true;
                            }
                        }
                    }
                    live_gpr &= !(1u32 << dst.phys_num());
                    for_each_gpr_use(&insts[i], |r| {
                        if r < 31 {
                            live_gpr |= 1u32 << r;
                        }
                    });
                }
                continue;
            }
            MInst::LogicImm { dst, .. }
                if dst.is_phys() && dst.phys_num() < 29 && (live_gpr & (1u32 << dst.phys_num())) == 0 =>
            {
                insts[i] = MInst::Nop;
                *any_nop = true;
                continue;
            }
            MInst::LdrSpill { dst, size, .. } | MInst::LdrSlot { dst, size, .. }
                if size.class() == RegClass::Gpr && dst.is_phys() && dst.phys_num() < 29 =>
            {
                if (live_gpr & (1u32 << dst.phys_num())) == 0 {
                    insts[i] = MInst::Nop;
                    *any_nop = true;
                } else {
                    live_gpr &= !(1u32 << dst.phys_num());
                }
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
                    let mut sunk_live_uses: Option<u32> = None;
                    let mut between_uses_d = false;
                    let mut between_defs_d = false;
                    let mut between_uses_s = false;
                    let mut between_unsupported_s_user = false;
                    let mut between_defs = 0u32;
                    let mut between_has_store = false;
                    let s_is_scratch = (15..=17).contains(&s);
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
                        let mut j_defs = 0u32;
                        for_each_phys_def(&insts[j], |r, is_gpr| {
                            if is_gpr {
                                if r < 31 {
                                    j_defs |= 1u32 << r;
                                }
                                if r == s {
                                    defs_s = true;
                                }
                                if r == d {
                                    defs_d = true;
                                }
                            }
                        });
                        if defs_s {
                            if !defs_d && !between_uses_d && !between_defs_d && (!between_uses_s || !between_unsupported_s_user) {
                                // Case 1: In-place producer retarget (including multi-use `s -> d` rewrite across `(j+1)..i`
                                // whenever `d` is untouched in `(j..i)` and `s` is dead after `i`!).
                                if let Some(dst_ref) = single_retargetable_gpr_dst_mut(&mut insts[j])
                                    && *dst_ref == VReg::phys(s)
                                {
                                    *dst_ref = VReg::phys(d);
                                    if let MInst::Mov { dst: md, src: ms, class: RegClass::Gpr } = insts[j]
                                        && md == ms
                                    {
                                        insts[j] = MInst::Nop;
                                    }
                                    fused = true;
                                } else if let MInst::LdpImm { dst1, dst2, size, base, .. } = &mut insts[j]
                                    && size.class() == RegClass::Gpr
                                    && *base != VReg::phys(d)
                                {
                                    if *dst1 == VReg::phys(s) && *dst2 != VReg::phys(d) {
                                        *dst1 = VReg::phys(d);
                                        fused = true;
                                    } else if *dst2 == VReg::phys(s) && *dst1 != VReg::phys(d) {
                                        *dst2 = VReg::phys(d);
                                        fused = true;
                                    }
                                }
                                if fused {
                                    if between_uses_s {
                                        let mut map = [u8::MAX; 29];
                                        map[s as usize] = d;
                                        for k in (j + 1)..i {
                                            if let MInst::Mov { dst: md, src: ms, class: RegClass::Gpr } = &mut insts[k] {
                                                if *ms == VReg::phys(s) {
                                                    *ms = VReg::phys(d);
                                                    if *md == *ms {
                                                        insts[k] = MInst::Nop;
                                                    }
                                                }
                                            } else {
                                                rewrite_safe_gpr_uses(&mut insts[k], &map);
                                            }
                                        }
                                    }
                                    insts[i] = MInst::Nop;
                                    *any_nop = true;
                                }
                            } else if !defs_d && !between_uses_s && !inst_clobbers_scratch_gpr(&insts[j], slot_offs) {
                                // Case 2: Sink-and-retarget across `d`-readers (e.g. `ldr x9, [x0, #0]; ldr x1, [x0, #8];
                                // mov x0, x9` -> `ldr x1, [x0, #8]; ldr x0, [x0, #0]`, unlocking ZERO `mov`s + `ldp`!).
                                let is_sinkable_pure = matches!(
                                    insts[j],
                                    MInst::MovImm { .. }
                                        | MInst::Mov { class: RegClass::Gpr, .. }
                                        | MInst::SlotAddr { .. }
                                        | MInst::ParamAddr { .. }
                                        | MInst::GlobalAddr { .. }
                                        | MInst::AddSubImm { .. }
                                        | MInst::AluShift { .. }
                                        | MInst::AddExt { .. }
                                        | MInst::LogicImm { .. }
                                        | MInst::ShiftImm { .. }
                                        | MInst::ShiftReg { .. }
                                        | MInst::Bitfield { .. }
                                        | MInst::Extr { .. }
                                        | MInst::IntUn { .. }
                                        | MInst::Extend { .. }
                                        | MInst::Mul { .. }
                                        | MInst::MAdd { .. }
                                );
                                let is_sinkable_load = !between_has_store
                                    && matches!(
                                        insts[j],
                                        MInst::LdrImm { size, .. }
                                            | MInst::LdrReg { size, .. }
                                            | MInst::LdrSlot { size, .. }
                                            | MInst::LdrSpill { size, .. }
                                            | MInst::LoadStackParam { size, .. }
                                            if size.class() == RegClass::Gpr
                                    );
                                if is_sinkable_pure || is_sinkable_load {
                                    let mut j_uses = 0u32;
                                    for_each_gpr_use(&insts[j], |r| {
                                        if r < 31 {
                                            j_uses |= 1u32 << r;
                                        }
                                    });
                                    if (j_uses & between_defs) == 0 {
                                        let mut moved = std::mem::replace(&mut insts[j], MInst::Nop);
                                        if let Some(dst_ref) = single_retargetable_gpr_dst_mut(&mut moved)
                                            && *dst_ref == VReg::phys(s)
                                        {
                                            *dst_ref = VReg::phys(d);
                                            if let MInst::Mov { dst: md, src: ms, class: RegClass::Gpr } = moved
                                                && md == ms
                                            {
                                                insts[i] = MInst::Nop;
                                                // `d` is still live past `i` (nothing defines `d` here now)!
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
                        if s_is_scratch && inst_clobbers_scratch_gpr(&insts[j], slot_offs) {
                            break;
                        }
                        between_defs |= j_defs;
                        if inst_clobbers_scratch_gpr(&insts[j], slot_offs) {
                            between_defs |= (1u32 << 15) | (1u32 << 16) | (1u32 << 17);
                        }
                        if defs_d {
                            between_defs_d = true;
                        }
                        let mut j_uses_s = false;
                        for_each_gpr_use(&insts[j], |r| {
                            if r == d {
                                between_uses_d = true;
                            }
                            if r == s {
                                between_uses_s = true;
                                j_uses_s = true;
                            }
                        });
                        if j_uses_s
                            && matches!(
                                insts[j],
                                MInst::LdpPost { .. }
                                    | MInst::LdrPost { .. }
                                    | MInst::StrPost { .. }
                                    | MInst::StpPost { .. }
                            )
                        {
                            between_unsupported_s_user = true;
                        }
                        if matches!(
                            insts[j],
                            MInst::StrImm { .. }
                                | MInst::StrReg { .. }
                                | MInst::StrSlot { .. }
                                | MInst::StrSpill { .. }
                                | MInst::StrPost { .. }
                                | MInst::StpImm { .. }
                                | MInst::StpPost { .. }
                                | MInst::StoreStackArg { .. }
                                | MInst::AtomicLoad { .. }
                                | MInst::AtomicStore { .. }
                                | MInst::AtomicRmw { .. }
                                | MInst::AtomicCas { .. }
                                | MInst::Fence { .. }
                        ) {
                            between_has_store = true;
                        }
                    }
                    if fused {
                        if let Some(j_uses) = sunk_live_uses {
                            live_gpr = (live_gpr & !(1u32 << d)) | j_uses;
                        }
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
            MInst::CmpImm { is64, is_cmn: false, lhs, imm12 }
                if i > 0
                    && matches!(imm12, 0 | 1)
                    && lhs.is_phys()
                    && lhs.phys_num() < 31 =>
            {
                let lnum = lhs.phys_num();
                let lhs_dead = (live_gpr & (1u32 << lnum)) == 0;
                // 1. Collapse `Cset(r, cond); [0..7 NZCV-preserving insts not modifying r]; CmpImm(r, #0|#1);
                //    CSel/FCSel/Cset/BCond...` directly onto original NZCV (also deleting `Cset` if `r` is dead!).
                let mut found_cset: Option<(usize, Cond, bool)> = None;
                let mut read_between = false;
                let lo = i.saturating_sub(8);
                for k in (lo..i).rev() {
                    if matches!(insts[k], MInst::Nop) {
                        continue;
                    }
                    if let MInst::Cset { dst, cond } = insts[k]
                        && dst == lhs
                    {
                        found_cset = Some((k, cond, read_between));
                        break;
                    }
                    if !preserves_nzcv_a64(&insts[k]) {
                        break;
                    }
                    let mut defs_lhs = false;
                    for_each_phys_def(&insts[k], |r, is_gpr| {
                        if is_gpr && r == lnum {
                            defs_lhs = true;
                        }
                    });
                    if defs_lhs {
                        break;
                    }
                    for_each_gpr_use(&insts[k], |r| {
                        if r == lnum {
                            read_between = true;
                        }
                    });
                }
                if let Some((cset_idx, cond, read_mid)) = found_cset {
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
                                if map_cset_cmp_cond(cond, imm12, c2).is_none() {
                                    ok = false;
                                    break;
                                }
                            }
                            MInst::AdcSbc { .. } | MInst::CCmpImm { .. } | MInst::CCmpReg { .. } => {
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
                            match nx {
                                MInst::CSel { cond: c2, .. }
                                | MInst::FCSel { cond: c2, .. }
                                | MInst::Cset { cond: c2, .. }
                                | MInst::BCond { cond: c2, .. } => {
                                    if let Some(nc) = map_cset_cmp_cond(cond, imm12, *c2) {
                                        *c2 = nc;
                                    }
                                }
                                _ => {}
                            }
                        }
                        if lhs_dead && !read_mid {
                            insts[cset_idx] = MInst::Nop;
                        }
                        insts[i] = MInst::Nop;
                        *any_nop = true;
                        continue;
                    }
                }
                // 2. Fold dead `sub/add r, orig, #k; cmp r, #0` (with Eq/Ne-only NZCV consumers) -> `cmp/cmn orig, #k`!
                if imm12 == 0
                    && lhs_dead
                    && let MInst::AddSubImm { dst, is64: a64, is_sub, lhs: orig, imm12: k, shift12: false } =
                        insts[i - 1]
                    && dst == lhs
                    && a64 == is64
                    && orig.is_phys()
                    && orig.phys_num() < 31
                {
                    let mut eq_ne_only = true;
                    let mut any_use = false;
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
                                any_use = true;
                                if !matches!(c2, Cond::Eq | Cond::Ne) {
                                    eq_ne_only = false;
                                    break;
                                }
                            }
                            MInst::AdcSbc { .. } | MInst::CCmpImm { .. } | MInst::CCmpReg { .. } => {
                                eq_ne_only = false;
                                break;
                            }
                            _ => {
                                if !preserves_nzcv_a64(nx) {
                                    break;
                                }
                            }
                        }
                    }
                    if eq_ne_only && any_use {
                        insts[i - 1] = MInst::Nop;
                        insts[i] = MInst::CmpImm { is64, is_cmn: !is_sub, lhs: orig, imm12: k };
                        *any_nop = true;
                        live_gpr |= 1u32 << orig.phys_num();
                        continue;
                    }
                }
                // 2b. Wave 115: Fold dead `and r, a, b [, shift]; cmp r, #0` -> `tst a, b [, shift]`,
                //     dead `and r, a, #enc; cmp r, #0` -> `tst a, #enc` (or 3i->1i `tbz/tbnz` for 1-bit `b.eq/b.ne`!),
                //     and dead `sub/eor r, a, b [, shift]; cmp r, #0` (Eq/Ne-only) -> `cmp a, b [, shift]`!
                if imm12 == 0
                    && lhs_dead
                    && let Some(prev_k) = (0..i).rev().find(|&k| !matches!(insts[k], MInst::Nop))
                {
                    match insts[prev_k] {
                        MInst::AluShift { dst, is64: a64, op: AluOp::And, lhs: a, rhs: b, shift, amt }
                            if dst == lhs && a64 == is64 && a.is_phys() && b.is_phys() =>
                        {
                            // `tst` and `cmp #0` produce identical N, Z, V (V=0); only C differs (0 vs 1).
                            let mut nzv_only = true;
                            let mut any_use = false;
                            for nx in &insts[(i + 1)..] {
                                if matches!(nx, MInst::Nop) {
                                    continue;
                                }
                                match *nx {
                                    MInst::CSel { cond: c2, .. }
                                    | MInst::FCSel { cond: c2, .. }
                                    | MInst::Cset { cond: c2, .. }
                                    | MInst::BCond { cond: c2, .. } => {
                                        any_use = true;
                                        if !matches!(
                                            c2,
                                            Cond::Eq
                                                | Cond::Ne
                                                | Cond::Mi
                                                | Cond::Pl
                                                | Cond::Lt
                                                | Cond::Ge
                                                | Cond::Gt
                                                | Cond::Le
                                        ) {
                                            nzv_only = false;
                                            break;
                                        }
                                    }
                                    MInst::AdcSbc { .. } | MInst::CCmpImm { .. } | MInst::CCmpReg { .. } => {
                                        nzv_only = false;
                                        break;
                                    }
                                    _ => {
                                        if !preserves_nzcv_a64(nx) {
                                            break;
                                        }
                                    }
                                }
                            }
                            if nzv_only && any_use {
                                insts[prev_k] = MInst::Nop;
                                insts[i] = MInst::TstReg { is64, lhs: a, rhs: b, shift, amt };
                                *any_nop = true;
                                if a.phys_num() < 31 {
                                    live_gpr |= 1u32 << a.phys_num();
                                }
                                if b.phys_num() < 31 {
                                    live_gpr |= 1u32 << b.phys_num();
                                }
                                continue;
                            }
                        }
                        MInst::LogicImm { dst, is64: l64, op: AluOp::And, lhs: a, enc }
                            if dst == lhs && l64 == is64 && a.is_phys() && a.phys_num() < 31 =>
                        {
                            let mut nzv_only = true;
                            let mut use_cnt = 0usize;
                            let mut first_use = 0usize;
                            for (j, nx) in insts.iter().enumerate().skip(i + 1) {
                                if matches!(nx, MInst::Nop) {
                                    continue;
                                }
                                match *nx {
                                    MInst::CSel { cond: c2, .. }
                                    | MInst::FCSel { cond: c2, .. }
                                    | MInst::Cset { cond: c2, .. }
                                    | MInst::BCond { cond: c2, .. } => {
                                        if use_cnt == 0 {
                                            first_use = j;
                                        }
                                        use_cnt += 1;
                                        if !matches!(
                                            c2,
                                            Cond::Eq
                                                | Cond::Ne
                                                | Cond::Mi
                                                | Cond::Pl
                                                | Cond::Lt
                                                | Cond::Ge
                                                | Cond::Gt
                                                | Cond::Le
                                        ) {
                                            nzv_only = false;
                                            break;
                                        }
                                    }
                                    MInst::AdcSbc { .. } | MInst::CCmpImm { .. } | MInst::CCmpReg { .. } => {
                                        nzv_only = false;
                                        break;
                                    }
                                    _ => {
                                        if !preserves_nzcv_a64(nx) {
                                            break;
                                        }
                                    }
                                }
                            }
                            if nzv_only && use_cnt > 0 {
                                if use_cnt == 1
                                    && insts[(i + 1)..first_use].iter().all(|x| matches!(x, MInst::Nop))
                                    && let MInst::BCond { cond: c @ (Cond::Eq | Cond::Ne), target } = insts[first_use]
                                    && let Some(bit) = decode_single_bit_logical_imm(is64, enc)
                                    && nzcv_dead_after(insts, first_use)
                                {
                                    insts[prev_k] = MInst::Nop;
                                    insts[i] = MInst::Nop;
                                    insts[first_use] = MInst::Tbz { reg: a, bit, nonzero: c == Cond::Ne, target };
                                } else {
                                    insts[prev_k] = MInst::Nop;
                                    insts[i] = MInst::TstImm { is64, lhs: a, enc };
                                }
                                *any_nop = true;
                                live_gpr |= 1u32 << a.phys_num();
                                continue;
                            }
                        }
                        MInst::AluShift {
                            dst,
                            is64: a64,
                            op: AluOp::Sub | AluOp::Eor,
                            lhs: a,
                            rhs: b,
                            shift,
                            amt,
                        } if dst == lhs
                            && a64 == is64
                            && shift != ShiftKind::Ror
                            && a.is_phys()
                            && b.is_phys() =>
                        {
                            let mut eq_ne_only = true;
                            let mut any_use = false;
                            for nx in &insts[(i + 1)..] {
                                if matches!(nx, MInst::Nop) {
                                    continue;
                                }
                                match *nx {
                                    MInst::CSel { cond: c2, .. }
                                    | MInst::FCSel { cond: c2, .. }
                                    | MInst::Cset { cond: c2, .. }
                                    | MInst::BCond { cond: c2, .. } => {
                                        any_use = true;
                                        if !matches!(c2, Cond::Eq | Cond::Ne) {
                                            eq_ne_only = false;
                                            break;
                                        }
                                    }
                                    MInst::AdcSbc { .. } | MInst::CCmpImm { .. } | MInst::CCmpReg { .. } => {
                                        eq_ne_only = false;
                                        break;
                                    }
                                    _ => {
                                        if !preserves_nzcv_a64(nx) {
                                            break;
                                        }
                                    }
                                }
                            }
                            if eq_ne_only && any_use {
                                insts[prev_k] = MInst::Nop;
                                insts[i] = MInst::CmpReg { is64, lhs: a, rhs: b, shift, amt };
                                *any_nop = true;
                                if a.phys_num() < 31 {
                                    live_gpr |= 1u32 << a.phys_num();
                                }
                                if b.phys_num() < 31 {
                                    live_gpr |= 1u32 << b.phys_num();
                                }
                                continue;
                            }
                        }
                        _ => {}
                    }
                }
                // 3. Fold dead `uxtb/uxth r, orig; [0..3 non-clobbering]; cmp r, #0` (with Eq|Ne|Hi|Ls|Gt|Le consumers)
                //    -> `tst wOrig, #0xff/#0xffff` (Hi|Gt -> Ne, Ls|Le -> Eq), AND dead `sxtb/sxth r, orig; cmp r, #0`
                //    (with Lt|Mi|Ge|Pl consumers) -> `tst wOrig, #0x80/#0x8000` (Lt|Mi -> Ne, Ge|Pl -> Eq)!
                if imm12 == 0 && lhs_dead {
                    let lo_ext = i.saturating_sub(4);
                    let mut between_defs = 0u32;
                    let mut scratch_clob = false;
                    let mut found_ext: Option<(usize, VReg, u8, bool, bool)> = None;
                    for k in (lo_ext..i).rev() {
                        if matches!(insts[k], MInst::Nop) {
                            continue;
                        }
                        if let MInst::Extend { dst, dst_64, src_bits, signed, src: orig } = insts[k]
                            && dst == lhs
                            && matches!(src_bits, 8 | 16)
                            && orig.is_phys()
                            && orig.phys_num() < 31
                            && (between_defs & (1u32 << orig.phys_num())) == 0
                            && (!scratch_clob || !(15..=17).contains(&orig.phys_num()))
                        {
                            found_ext = Some((k, orig, src_bits, signed, dst_64));
                            break;
                        }
                        if matches!(
                            insts[k],
                            MInst::Call { .. }
                                | MInst::TailCall { .. }
                                | MInst::TlsAddr { .. }
                                | MInst::ParCopy(_)
                                | MInst::Jump(_)
                                | MInst::BCond { .. }
                                | MInst::Cbz { .. }
                                | MInst::Tbz { .. }
                                | MInst::Ret { .. }
                                | MInst::Trap
                        ) {
                            break;
                        }
                        let mut touches_l = false;
                        for_each_gpr_use(&insts[k], |u| {
                            if u == lnum {
                                touches_l = true;
                            }
                        });
                        for_each_phys_def(&insts[k], |d, is_gpr| {
                            if is_gpr && d < 31 {
                                between_defs |= 1u32 << d;
                                if d == lnum {
                                    touches_l = true;
                                }
                            }
                        });
                        if inst_clobbers_scratch_gpr(&insts[k], slot_offs) {
                            scratch_clob = true;
                            if (15..=17).contains(&lnum) {
                                touches_l = true;
                            }
                        }
                        if touches_l {
                            break;
                        }
                    }
                    if let Some((ext_idx, orig, src_bits, signed, dst_64)) = found_ext
                        && (!signed || dst_64 || !is64)
                    {
                        let mask: u64 = if !signed {
                            if src_bits == 8 { 0xFF } else { 0xFFFF }
                        } else if src_bits == 8 {
                            0x80
                        } else {
                            0x8000
                        };
                        if let Some(enc) = crate::isel::encode_logical_imm(mask, false) {
                            let mut ok = true;
                            let mut any_use = false;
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
                                        any_use = true;
                                        let valid = if !signed {
                                            matches!(c2, Cond::Eq | Cond::Ne | Cond::Hi | Cond::Ls | Cond::Gt | Cond::Le)
                                        } else {
                                            matches!(c2, Cond::Lt | Cond::Mi | Cond::Ge | Cond::Pl)
                                        };
                                        if !valid {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    MInst::AdcSbc { .. } | MInst::CCmpImm { .. } | MInst::CCmpReg { .. } => {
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
                            if ok && any_use {
                                for nx in &mut insts[(i + 1)..end_j] {
                                    match nx {
                                        MInst::CSel { cond: c2, .. }
                                        | MInst::FCSel { cond: c2, .. }
                                        | MInst::Cset { cond: c2, .. }
                                        | MInst::BCond { cond: c2, .. } => {
                                            if !signed {
                                                if matches!(*c2, Cond::Hi | Cond::Gt) {
                                                    *c2 = Cond::Ne;
                                                } else if matches!(*c2, Cond::Ls | Cond::Le) {
                                                    *c2 = Cond::Eq;
                                                }
                                            } else if matches!(*c2, Cond::Lt | Cond::Mi) {
                                                *c2 = Cond::Ne;
                                            } else if matches!(*c2, Cond::Ge | Cond::Pl) {
                                                *c2 = Cond::Eq;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                                insts[ext_idx] = MInst::Nop;
                                insts[i] = MInst::TstImm { is64: false, lhs: orig, enc };
                                *any_nop = true;
                                live_gpr |= 1u32 << orig.phys_num();
                                continue;
                            }
                        }
                    }
                }
            }
            MInst::AluShift { dst, is64: _, op: op @ (AluOp::And | AluOp::Orr), lhs: al, rhs: ar, shift: ShiftKind::Lsl, amt: 0 }
                if i >= 4
                    && nzcv_dead_after(insts, i)
                    && dst.is_phys()
                    && dst.phys_num() < 29
                    && let MInst::Cset { dst: r2, cond: c2 } = insts[i - 1]
                    && let MInst::Cset { dst: r1, cond: c1 } = insts[i - 3]
                    && r1 != r2
                    && r1.is_phys()
                    && r1.phys_num() < 31
                    && r2.is_phys()
                    && r2.phys_num() < 31
                    && ((al == r1 && ar == r2) || (al == r2 && ar == r1))
                    && ((live_gpr & (1u32 << r1.phys_num())) == 0 || dst == r1)
                    && ((live_gpr & (1u32 << r2.phys_num())) == 0 || dst == r2)
                    && matches!(
                        insts[i - 4],
                        MInst::CmpImm { .. }
                            | MInst::CmpReg { .. }
                            | MInst::CCmpImm { .. }
                            | MInst::CCmpReg { .. }
                            | MInst::TstImm { .. }
                            | MInst::TstReg { .. }
                            | MInst::FCmp { .. }
                            | MInst::AddSubFlags { .. }
                            | MInst::AddSubImmFlags { .. }
                            | MInst::AndsImm { .. }
                            | MInst::AndsReg { .. }
                    ) =>
            {
                // Engine 2: Collapse `cmp1; cset r1, c1; cmp2; cset r2, c2; and/orr d, r1, r2` (5 insns -> 3 insns!)
                // into `cmp1; ccmp2; cset d, c2` (which further fuses with `cbz`/`cbnz` into `cmp1; ccmp2; b.cc`!).
                let (ccmp_cond, nzcv) = if op == AluOp::And {
                    (c1, c2.nzcv_for(false))
                } else {
                    (c1.invert(), c2.nzcv_for(true))
                };
                let ccmp = match insts[i - 2] {
                    MInst::CmpImm { is64: c64, is_cmn, lhs, imm12 }
                        if imm12 <= 31 && lhs.is_phys() && lhs.phys_num() < 31 && lhs != r1 =>
                    {
                        Some((None, MInst::CCmpImm { is64: c64, is_cmn, lhs, imm5: imm12 as u8, nzcv, cond: ccmp_cond }))
                    }
                    // Wave 118: Reuse the dead `r1` (`cset r1, c1` slot!) as scratch for `imm12 > 31`
                    // (ASCII `'a'`/`'A'`/`'0'` & token discriminants `x == k1 || x == k2 || x == k3` -> `mov r1, #k; ccmp x, r1`!)
                    MInst::CmpImm { is64: c64, is_cmn, lhs, imm12 }
                        if imm12 > 31
                            && lhs.is_phys()
                            && lhs.phys_num() < 31
                            && lhs != r1
                            && r1 != dst
                            && (live_gpr & (1u32 << r1.phys_num())) == 0 =>
                    {
                        Some((
                            Some(MInst::MovImm { dst: r1, is64: c64, val: imm12 as u64 }),
                            MInst::CCmpReg { is64: c64, is_cmn, lhs, rhs: r1, nzcv, cond: ccmp_cond },
                        ))
                    }
                    MInst::CmpReg { is64: c64, lhs, rhs, shift: ShiftKind::Lsl, amt: 0 }
                        if lhs.is_phys()
                            && lhs.phys_num() < 31
                            && rhs.is_phys()
                            && (rhs.phys_num() < 31 || rhs == PHYS_XZR)
                            && lhs != r1
                            && rhs != r1 =>
                    {
                        Some((None, MInst::CCmpReg { is64: c64, is_cmn: false, lhs, rhs, nzcv, cond: ccmp_cond }))
                    }
                    _ => None,
                };
                if let Some((prep_opt, cc)) = ccmp {
                    insts[i - 3] = prep_opt.unwrap_or(MInst::Nop);
                    insts[i - 2] = cc;
                    insts[i - 1] = MInst::Nop;
                    insts[i] = MInst::Cset { dst, cond: c2 };
                    *any_nop = true;
                    live_gpr &= !(1u32 << dst.phys_num());
                    continue;
                }
            }
            MInst::AluShift { dst, is64, op: AluOp::Orr, lhs: ol, rhs: or, shift: sh @ (ShiftKind::Lsl | ShiftKind::Lsr), amt }
                if i > 0
                    && ol.is_phys()
                    && ol.phys_num() < 31
                    && or.is_phys()
                    && or.phys_num() < 31 =>
            {
                let w = if is64 { 64u8 } else { 32u8 };
                // 1. Fuse `(hi << (W - s)) | (lo >> s)` -> single ARMv8.0 `EXTR dst, hi, lo, #s` (also `ROR` when `hi == lo`)!
                //    `or != ol` is mandatory: if `or == ol`, the `Orr` reads `ShiftImm`'s output on BOTH operands
                //    (e.g. `lsr x9, x0, #16; orr x0, x9, x9, lsl #48` in `glam::I16Vec4::yzwy`), so deleting `ShiftImm`
                //    would leave `extr` reading an uninitialized/stale `x9`!
                if amt > 0
                    && amt < w
                    && or != ol
                    && ((live_gpr & (1u32 << ol.phys_num())) == 0 || dst == ol)
                {
                    let want_kind = if sh == ShiftKind::Lsl { 1u8 } else { 0u8 };
                    if let MInst::ShiftImm { dst: sd, is64: s64, kind, lhs: s_src, amt: s_amt } = insts[i - 1]
                        && sd == ol
                        && s64 == is64
                        && kind == want_kind
                        && s_amt == w - amt
                        && s_src.is_phys()
                        && s_src.phys_num() < 31
                    {
                        let (hi, lo, lsb) = if sh == ShiftKind::Lsl {
                            (or, s_src, s_amt)
                        } else {
                            (s_src, or, amt)
                        };
                        insts[i - 1] = MInst::Nop;
                        insts[i] = MInst::Extr { dst, is64, hi, lo, lsb };
                        *any_nop = true;
                        live_gpr = (live_gpr & !(1u32 << dst.phys_num())) | (1u32 << hi.phys_num()) | (1u32 << lo.phys_num());
                        continue;
                    }
                }
                // 2. Fuse `and dst, dst, #((1<<lsb)-1); orr dst, dst, src, lsl #lsb` -> single ARMv8.0 `BFI dst, src, #lsb, #(W - lsb)`
                //    (e.g. `(lo & 0xFFFF_FFFF) | (hi << 32)` -> 1-cycle `bfi xD, xHi, #32, #32` across `Span`/`DefId` packing!).
                //    `or != dst` is mandatory: if `or == dst`, `orr` reads the masked `dst` rather than the original unmasked `dst`!
                if sh == ShiftKind::Lsl
                    && amt > 0
                    && amt < w
                    && dst == ol
                    && or != dst
                    && let MInst::LogicImm { dst: ld, is64: l64, op: AluOp::And, lhs: ll, enc } = insts[i - 1]
                    && ld == dst
                    && ll == dst
                    && l64 == is64
                    && decode_low_mask_logical_imm(is64, enc) == Some((1u64 << amt) - 1)
                {
                    insts[i - 1] = MInst::Nop;
                    insts[i] = MInst::BitfieldInsert {
                        dst,
                        is64,
                        is_bfxil: false,
                        src: or,
                        lsb: amt,
                        width: w - amt,
                    };
                    *any_nop = true;
                    live_gpr |= (1u32 << dst.phys_num()) | (1u32 << or.phys_num());
                    continue;
                }
                // 3. Fuse `and dst, dst, #~((1<<width)-1); (ubfx|and|uxtb) tmp, src; orr dst, dst, tmp` (when `tmp` is dead!)
                //    -> single ARMv8.0 `BFXIL dst, src, #lsb, #width` (`3 insns -> 1 insn`!)!
                if sh == ShiftKind::Lsl
                    && amt == 0
                    && i >= 2
                    && (dst == ol || dst == or)
                {
                    let tmp = if dst == ol { or } else { ol };
                    if tmp != dst
                        && (live_gpr & (1u32 << tmp.phys_num())) == 0
                        && let Some((src, lsb, width)) = match insts[i - 1] {
                            MInst::Bitfield { dst: bd, is64: b64, signed: false, src, lsb, width }
                                if bd == tmp
                                    && b64 == is64
                                    && width > 0
                                    && width < w
                                    && (lsb as u16) + (width as u16) <= w as u16
                                    && src.is_phys()
                                    && src.phys_num() < 31 =>
                            {
                                Some((src, lsb, width))
                            }
                            MInst::Extend { dst: ed, src_bits, signed: false, src, .. }
                                if ed == tmp
                                    && matches!(src_bits, 8 | 16)
                                    && src.is_phys()
                                    && src.phys_num() < 31 =>
                            {
                                Some((src, 0, src_bits))
                            }
                            MInst::LogicImm { dst: td, is64: t64, op: AluOp::And, lhs: src, enc }
                                if td == tmp
                                    && t64 == is64
                                    && src.is_phys()
                                    && src.phys_num() < 31
                                    && let Some(mb) = logic_and_low_mask_bits(is64, enc)
                                    && mb > 0
                                    && mb < w =>
                            {
                                Some((src, 0, mb))
                            }
                            _ => None,
                        }
                        && let MInst::LogicImm { dst: cd, is64: c64, op: AluOp::And, lhs: cl, enc: c_enc } = insts[i - 2]
                        && cd == dst
                        && cl == dst
                        && c64 == is64
                        && (src != dst || lsb >= width)
                        && let want_clear = if is64 {
                            !((1u64 << width) - 1)
                        } else {
                            (!((1u64 << width) - 1)) & 0xFFFF_FFFF
                        }
                        && crate::isel::encode_logical_imm(want_clear, is64) == Some(c_enc)
                    {
                        insts[i - 2] = MInst::Nop;
                        insts[i - 1] = MInst::Nop;
                        insts[i] = MInst::BitfieldInsert { dst, is64, is_bfxil: true, src, lsb, width };
                        *any_nop = true;
                        live_gpr |= (1u32 << dst.phys_num()) | (1u32 << src.phys_num());
                        continue;
                    }
                }
                // 4. Wave 118: Fold dead `ShiftImm` operand into `orr dst, lhs, rhs` (`amt == 0`) -> `orr dst, lhs, orig, sh #k`!
                if sh == ShiftKind::Lsl && amt == 0 {
                    try_fold_dead_shift_into_alu_a64(insts, i, dst, is64, AluOp::Orr, ol, or, live_gpr, slot_offs, any_nop);
                }
            }
            MInst::ShiftReg { dst, is64, kind, lhs, rhs }
                if i > 0
                    && rhs.is_phys()
                    && rhs.phys_num() < 31
                    && rhs != lhs
                    && ((live_gpr & (1u32 << rhs.phys_num())) == 0 || dst == rhs) =>
            {
                // Hardware-redundant shift mask right before `ShiftReg` (including in-place `and w13, w13, #0x1f;
                // lsl w13, w8, w13` in `SpanData::decode`!): ARM64 `lslv`/`lsrv`/`asrv`/`rorv` already masks `rhs`!
                let want_mask = if is64 { 0x3Fu64 } else { 0x1Fu64 };
                if let MInst::LogicImm { dst: ld, is64: l64, op: AluOp::And, lhs: orig, enc } = insts[i - 1]
                    && ld == rhs
                    && orig.is_phys()
                    && orig.phys_num() < 31
                    && decode_low_mask_logical_imm(l64, enc) == Some(want_mask)
                {
                    insts[i - 1] = MInst::Nop;
                    insts[i] = MInst::ShiftReg { dst, is64, kind, lhs, rhs: orig };
                    *any_nop = true;
                }
            }
            MInst::LdrImm { dst, size, base, off } if i > 0 && base.is_phys() && base.phys_num() < 31 => {
                // Fold `AddSubImm(base, ab, ±imm12); LdrImm(dst, [base, off])` -> `LdrImm(dst, [ab, off ± imm12])`,
                // `SlotAddr(base, slot, soff); LdrImm(dst, [base, off])` -> `LdrSlot(dst, slot, soff + off)`, OR
                // `AluShift(Add, base, lhs, rhs, Lsl, 0|log2(size)); [0..3 non-clobbering]; LdrImm(dst, [base, 0])`
                // -> `LdrReg(dst, [lhs, rhs, lsl #s])` whenever `base` is dead after `LdrImm`!
                let base_dead = (live_gpr & (1u32 << base.phys_num())) == 0
                    || (size.class() == RegClass::Gpr && dst == base);
                if base_dead {
                    let mut folded = false;
                    match insts[i - 1] {
                        MInst::AddSubImm { dst: ad, is64: true, is_sub, lhs: ab, imm12, shift12: false }
                            if ad == base && ab.is_phys() =>
                        {
                            let delta = if is_sub { -(imm12 as i32) } else { imm12 as i32 };
                            if let Some(new_off) = off.checked_add(delta)
                                && !mem_imm_needs_scratch(size, new_off)
                            {
                                insts[i - 1] = MInst::Nop;
                                insts[i] = MInst::LdrImm { dst, size, base: ab, off: new_off };
                                *any_nop = true;
                                folded = true;
                            }
                        }
                        MInst::SlotAddr { dst: sd, slot, off: soff } if sd == base => {
                            if let Some(new_off) = soff.checked_add(off)
                                && !mem_imm_needs_scratch(size, slot_offs[slot.index()] as i32 + new_off)
                            {
                                insts[i - 1] = MInst::Nop;
                                insts[i] = MInst::LdrSlot { dst, size, slot, off: new_off };
                                *any_nop = true;
                                folded = true;
                            }
                        }
                        _ => {}
                    }
                    if !folded {
                        let bnum = base.phys_num();
                        let mut between_defs = 0u32;
                        let lo = i.saturating_sub(4);
                        for k in (lo..i).rev() {
                            if matches!(insts[k], MInst::Nop) {
                                continue;
                            }
                            if let MInst::AddSubImm { dst: ad, is64: true, is_sub, lhs: ab, imm12, shift12: false } =
                                insts[k]
                                && ad == base
                                && ab.is_phys()
                                && (ab.phys_num() >= 31 || (between_defs & (1u32 << ab.phys_num())) == 0)
                            {
                                let delta = if is_sub { -(imm12 as i32) } else { imm12 as i32 };
                                if let Some(new_off) = off.checked_add(delta)
                                    && !mem_imm_needs_scratch(size, new_off)
                                {
                                    insts[k] = MInst::Nop;
                                    insts[i] = MInst::LdrImm { dst, size, base: ab, off: new_off };
                                    *any_nop = true;
                                    break;
                                }
                            }
                            if off == 0
                                && let MInst::AluShift {
                                    dst: ad,
                                    is64: true,
                                    op: AluOp::Add,
                                    lhs,
                                    rhs,
                                    shift: ShiftKind::Lsl,
                                    amt,
                                } = insts[k]
                                && ad == base
                                && lhs.is_phys()
                                && lhs.phys_num() < 31
                                && rhs.is_phys()
                                && rhs.phys_num() < 31
                                && (amt == 0 || (amt == size.log2() && size.log2() > 0))
                                && (between_defs & ((1u32 << lhs.phys_num()) | (1u32 << rhs.phys_num()))) == 0
                            {
                                insts[k] = MInst::Nop;
                                insts[i] = MInst::LdrReg {
                                    dst,
                                    size,
                                    base: lhs,
                                    idx: rhs,
                                    scaled: amt != 0,
                                    ext: crate::isel::MemIdxExt::Lsl,
                                };
                                *any_nop = true;
                                break;
                            }
                            // Wave 119: `AddExt(Uxtw|Sxtw, #0|#log2) + LdrImm(off=0)` -> 1-insn `ldr rt, [base, wm, uxtw/sxtw {#s}]`!
                            if off == 0
                                && let MInst::AddExt { dst: ad, is_sub: false, lhs, rhs, ext, shift } = insts[k]
                                && ad == base
                                && matches!(ext, crate::isel::ExtKind::Uxtw | crate::isel::ExtKind::Sxtw)
                                && lhs.is_phys()
                                && lhs.phys_num() < 31
                                && rhs.is_phys()
                                && rhs.phys_num() < 31
                                && (shift == 0 || (shift == size.log2() && size.log2() > 0))
                                && (between_defs & ((1u32 << lhs.phys_num()) | (1u32 << rhs.phys_num()))) == 0
                            {
                                let mext = if ext == crate::isel::ExtKind::Sxtw {
                                    crate::isel::MemIdxExt::Sxtw
                                } else {
                                    crate::isel::MemIdxExt::Uxtw
                                };
                                insts[k] = MInst::Nop;
                                insts[i] = MInst::LdrReg { dst, size, base: lhs, idx: rhs, scaled: shift != 0, ext: mext };
                                *any_nop = true;
                                break;
                            }
                            let mut touches_b = false;
                            for_each_gpr_use(&insts[k], |r| {
                                if r == bnum {
                                    touches_b = true;
                                }
                            });
                            for_each_phys_def(&insts[k], |r, is_gpr| {
                                if is_gpr && r < 31 {
                                    between_defs |= 1u32 << r;
                                    if r == bnum {
                                        touches_b = true;
                                    }
                                }
                            });
                            if touches_b || matches!(insts[k], MInst::Call { .. } | MInst::TlsAddr { .. }) {
                                break;
                            }
                        }
                    }
                }
            }
            MInst::StrImm { src, size, base, off }
                if i > 0
                    && base.is_phys()
                    && base.phys_num() < 31
                    && (live_gpr & (1u32 << base.phys_num())) == 0
                    && (size.class() != RegClass::Gpr || src != base) =>
            {
                let mut folded = false;
                match insts[i - 1] {
                    MInst::SlotAddr { dst: sd, slot, off: soff } if sd == base => {
                        if let Some(new_off) = soff.checked_add(off)
                            && !mem_imm_needs_scratch(size, slot_offs[slot.index()] as i32 + new_off)
                        {
                            insts[i - 1] = MInst::Nop;
                            insts[i] = MInst::StrSlot { src, size, slot, off: new_off };
                            *any_nop = true;
                            folded = true;
                        }
                    }
                    MInst::AddSubImm { dst: ad, is64: true, is_sub, lhs: ab, imm12, shift12: false }
                        if ad == base && ab.is_phys() =>
                    {
                        let delta = if is_sub { -(imm12 as i32) } else { imm12 as i32 };
                        if let Some(new_off) = off.checked_add(delta)
                            && !mem_imm_needs_scratch(size, new_off)
                        {
                            insts[i - 1] = MInst::Nop;
                            insts[i] = MInst::StrImm { src, size, base: ab, off: new_off };
                            *any_nop = true;
                            folded = true;
                        }
                    }
                    _ => {}
                }
                if !folded {
                    let bnum = base.phys_num();
                    let mut between_defs = 0u32;
                    let lo = i.saturating_sub(4);
                    for k in (lo..i).rev() {
                        if matches!(insts[k], MInst::Nop) {
                            continue;
                        }
                        if let MInst::AddSubImm { dst: ad, is64: true, is_sub, lhs: ab, imm12, shift12: false } =
                            insts[k]
                            && ad == base
                            && ab.is_phys()
                            && (ab.phys_num() >= 31 || (between_defs & (1u32 << ab.phys_num())) == 0)
                        {
                            let delta = if is_sub { -(imm12 as i32) } else { imm12 as i32 };
                            if let Some(new_off) = off.checked_add(delta)
                                && !mem_imm_needs_scratch(size, new_off)
                            {
                                insts[k] = MInst::Nop;
                                insts[i] = MInst::StrImm { src, size, base: ab, off: new_off };
                                *any_nop = true;
                                break;
                            }
                        }
                        if off == 0
                            && let MInst::AluShift {
                                dst: ad,
                                is64: true,
                                op: AluOp::Add,
                                lhs,
                                rhs,
                                shift: ShiftKind::Lsl,
                                amt,
                            } = insts[k]
                            && ad == base
                            && lhs.is_phys()
                            && lhs.phys_num() < 31
                            && rhs.is_phys()
                            && rhs.phys_num() < 31
                            && (amt == 0 || (amt == size.log2() && size.log2() > 0))
                            && (between_defs & ((1u32 << lhs.phys_num()) | (1u32 << rhs.phys_num()))) == 0
                        {
                            insts[k] = MInst::Nop;
                            insts[i] = MInst::StrReg {
                                src,
                                size,
                                base: lhs,
                                idx: rhs,
                                scaled: amt != 0,
                                ext: crate::isel::MemIdxExt::Lsl,
                            };
                            *any_nop = true;
                            break;
                        }
                        // Wave 119: `AddExt(Uxtw|Sxtw, #0|#log2) + StrImm(off=0)` -> 1-insn `str rt, [base, wm, uxtw/sxtw {#s}]`!
                        if off == 0
                            && let MInst::AddExt { dst: ad, is_sub: false, lhs, rhs, ext, shift } = insts[k]
                            && ad == base
                            && matches!(ext, crate::isel::ExtKind::Uxtw | crate::isel::ExtKind::Sxtw)
                            && lhs.is_phys()
                            && lhs.phys_num() < 31
                            && rhs.is_phys()
                            && rhs.phys_num() < 31
                            && (shift == 0 || (shift == size.log2() && size.log2() > 0))
                            && (between_defs & ((1u32 << lhs.phys_num()) | (1u32 << rhs.phys_num()))) == 0
                        {
                            let mext = if ext == crate::isel::ExtKind::Sxtw {
                                crate::isel::MemIdxExt::Sxtw
                            } else {
                                crate::isel::MemIdxExt::Uxtw
                            };
                            insts[k] = MInst::Nop;
                            insts[i] = MInst::StrReg { src, size, base: lhs, idx: rhs, scaled: shift != 0, ext: mext };
                            *any_nop = true;
                            break;
                        }
                        let mut touches_b = false;
                        for_each_gpr_use(&insts[k], |r| {
                            if r == bnum {
                                touches_b = true;
                            }
                        });
                        for_each_phys_def(&insts[k], |r, is_gpr| {
                            if is_gpr && r < 31 {
                                between_defs |= 1u32 << r;
                                if r == bnum {
                                    touches_b = true;
                                }
                            }
                        });
                        if touches_b || matches!(insts[k], MInst::Call { .. } | MInst::TlsAddr { .. }) {
                            break;
                        }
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
            MInst::LogicImm { dst, is64, op: AluOp::And, lhs, enc }
                if i > 0
                    && dst.is_phys()
                    && dst.phys_num() < 29
                    && lhs.is_phys()
                    && lhs.phys_num() < 31
                    && ((live_gpr & (1u32 << lhs.phys_num())) == 0 || lhs == dst) =>
            {
                // Fuse `ShiftImm(Lsr, tmp, orig, amt); LogicImm(And, dst, tmp, (1<<w)-1)` (when `tmp` is dead!)
                // into single `Bitfield(ubfx, dst, orig, lsb: amt, width: w)`!
                if let Some(mb) = logic_and_low_mask_bits(is64, enc)
                    && mb > 0
                    && let MInst::ShiftImm { dst: sd, is64: s64, kind: 1, lhs: orig, amt } = insts[i - 1]
                    && sd == lhs
                    && s64 == is64
                    && orig.is_phys()
                    && orig.phys_num() < 31
                    && (amt as u16) + (mb as u16) <= if is64 { 64 } else { 32 }
                {
                    insts[i - 1] = MInst::Nop;
                    insts[i] = MInst::Bitfield { dst, is64, signed: false, src: orig, lsb: amt, width: mb };
                    *any_nop = true;
                }
            }
            // Wave 113 + Wave 114b: Post-RA `Mul + Add/Sub -> MAdd/MSub` (`amt == 0`, `0..=4` window) AND
            // `Extend(8|16|32, signed) + AluShift(Add|Sub, is64: true, Lsl, amt <= 4) -> MInst::AddExt` (`0..=3` window)!
            MInst::AluShift { dst, is64, op: op @ (AluOp::Add | AluOp::Sub), lhs: al, rhs: ar, shift: ShiftKind::Lsl, amt }
                if i > 0
                    && amt <= 4
                    && dst.is_phys()
                    && dst.phys_num() < 29
                    && (live_gpr & (1u32 << dst.phys_num())) != 0
                    && al != ar =>
            {
                let mut fused_any = false;
                if amt == 0 {
                    let mut cands: [(VReg, VReg); 2] = [(VReg::INVALID, VReg::INVALID); 2];
                    let mut nc = 0usize;
                    if ar.is_phys() && ar.phys_num() < 31 && ((live_gpr & (1u32 << ar.phys_num())) == 0 || dst == ar) {
                        cands[nc] = (ar, al);
                        nc += 1;
                    }
                    if op == AluOp::Add
                        && al.is_phys()
                        && al.phys_num() < 31
                        && ((live_gpr & (1u32 << al.phys_num())) == 0 || dst == al)
                    {
                        cands[nc] = (al, ar);
                        nc += 1;
                    }
                    for &(prod, acc) in &cands[..nc] {
                        if !acc.is_phys() || (acc.phys_num() >= 31 && acc != PHYS_XZR) {
                            continue;
                        }
                        let pnum = prod.phys_num();
                        let lo = i.saturating_sub(4);
                        let mut between_defs = 0u32;
                        let mut scratch_clob = false;
                        for k in (lo..i).rev() {
                            if matches!(insts[k], MInst::Nop) {
                                continue;
                            }
                            if let MInst::Mul { dst: md, is64: m64, lhs: ml, rhs: mr } = insts[k]
                                && md == prod
                                && m64 == is64
                                && ml.is_phys()
                                && ml.phys_num() < 31
                                && mr.is_phys()
                                && mr.phys_num() < 31
                                && (between_defs & ((1u32 << ml.phys_num()) | (1u32 << mr.phys_num()))) == 0
                                && (!scratch_clob
                                    || (!(15..=17).contains(&ml.phys_num()) && !(15..=17).contains(&mr.phys_num())))
                            {
                                insts[k] = MInst::Nop;
                                insts[i] = MInst::MAdd { dst, is64, is_sub: op == AluOp::Sub, lhs: ml, rhs: mr, acc };
                                *any_nop = true;
                                fused_any = true;
                                break;
                            }
                            if matches!(
                                insts[k],
                                MInst::Call { .. }
                                    | MInst::TailCall { .. }
                                    | MInst::TlsAddr { .. }
                                    | MInst::ParCopy(_)
                                    | MInst::Jump(_)
                                    | MInst::BCond { .. }
                                    | MInst::Cbz { .. }
                                    | MInst::Tbz { .. }
                                    | MInst::Ret { .. }
                                    | MInst::Trap
                            ) {
                                break;
                            }
                            let mut touches_p = false;
                            for_each_gpr_use(&insts[k], |u| {
                                if u == pnum {
                                    touches_p = true;
                                }
                            });
                            for_each_phys_def(&insts[k], |d, is_gpr| {
                                if is_gpr && d < 31 {
                                    between_defs |= 1u32 << d;
                                    if d == pnum {
                                        touches_p = true;
                                    }
                                }
                            });
                            if inst_clobbers_scratch_gpr(&insts[k], slot_offs) {
                                scratch_clob = true;
                                if (15..=17).contains(&pnum) {
                                    touches_p = true;
                                }
                            }
                            if touches_p {
                                break;
                            }
                        }
                        if fused_any {
                            break;
                        }
                    }
                }
                if !fused_any && is64 {
                    let mut cands: [(VReg, VReg); 2] = [(VReg::INVALID, VReg::INVALID); 2];
                    let mut nc = 0usize;
                    if ar.is_phys() && ar.phys_num() < 31 && ((live_gpr & (1u32 << ar.phys_num())) == 0 || dst == ar) {
                        cands[nc] = (ar, al);
                        nc += 1;
                    }
                    if op == AluOp::Add
                        && amt == 0
                        && al.is_phys()
                        && al.phys_num() < 31
                        && ((live_gpr & (1u32 << al.phys_num())) == 0 || dst == al)
                    {
                        cands[nc] = (al, ar);
                        nc += 1;
                    }
                    for &(ext_reg, base_reg) in &cands[..nc] {
                        if !base_reg.is_phys() || base_reg.phys_num() >= 31 {
                            continue;
                        }
                        let enum_r = ext_reg.phys_num();
                        let lo = i.saturating_sub(3);
                        let mut between_defs = 0u32;
                        let mut scratch_clob = false;
                        for k in (lo..i).rev() {
                            if matches!(insts[k], MInst::Nop) {
                                continue;
                            }
                            if let MInst::Extend { dst: ed, dst_64, src_bits, signed, src: orig } = insts[k]
                                && ed == ext_reg
                                && (!signed || dst_64)
                                && orig.is_phys()
                                && orig.phys_num() < 31
                                && (between_defs & (1u32 << orig.phys_num())) == 0
                                && (!scratch_clob || !(15..=17).contains(&orig.phys_num()))
                                && !(amt == 0
                                    && matches!(src_bits, 8 | 16)
                                    && insts[k.saturating_sub(2)..k].iter().any(|p| {
                                        matches!(*p, MInst::ShiftImm { dst: sd, kind: 1 | 2, .. } if sd == orig)
                                    }))
                                && let Some(ext) = match (signed, src_bits) {
                                    (false, 8) => Some(crate::isel::ExtKind::Uxtb),
                                    (false, 16) => Some(crate::isel::ExtKind::Uxth),
                                    (false, 32) => Some(crate::isel::ExtKind::Uxtw),
                                    (true, 8) => Some(crate::isel::ExtKind::Sxtb),
                                    (true, 16) => Some(crate::isel::ExtKind::Sxth),
                                    (true, 32) => Some(crate::isel::ExtKind::Sxtw),
                                    _ => None,
                                }
                            {
                                insts[k] = MInst::Nop;
                                insts[i] = MInst::AddExt {
                                    dst,
                                    is_sub: op == AluOp::Sub,
                                    lhs: base_reg,
                                    rhs: orig,
                                    ext,
                                    shift: amt,
                                };
                                *any_nop = true;
                                fused_any = true;
                                break;
                            }
                            if matches!(
                                insts[k],
                                MInst::Call { .. }
                                    | MInst::TailCall { .. }
                                    | MInst::TlsAddr { .. }
                                    | MInst::ParCopy(_)
                                    | MInst::Jump(_)
                                    | MInst::BCond { .. }
                                    | MInst::Cbz { .. }
                                    | MInst::Tbz { .. }
                                    | MInst::Ret { .. }
                                    | MInst::Trap
                            ) {
                                break;
                            }
                            let mut touches_e = false;
                            for_each_gpr_use(&insts[k], |u| {
                                if u == enum_r {
                                    touches_e = true;
                                }
                            });
                            for_each_phys_def(&insts[k], |d, is_gpr| {
                                if is_gpr && d < 31 {
                                    between_defs |= 1u32 << d;
                                    if d == enum_r {
                                        touches_e = true;
                                    }
                                }
                            });
                            if inst_clobbers_scratch_gpr(&insts[k], slot_offs) {
                                scratch_clob = true;
                                if (15..=17).contains(&enum_r) {
                                    touches_e = true;
                                }
                            }
                            if touches_e {
                                break;
                            }
                        }
                        if fused_any {
                            break;
                        }
                    }
                }
                if !fused_any && amt == 0 {
                    try_fold_dead_shift_into_alu_a64(insts, i, dst, is64, op, al, ar, live_gpr, slot_offs, any_nop);
                }
            }
            // Wave 118: Fold dead single-use `ShiftImm` operand into `And|Eor|Bic|Orn|Eon`, `CmpReg`, `TstReg`,
            // and scaled-register `LdrReg`/`StrReg` (`[base, idx, lsl #s]`) (2i -> 1i)!
            MInst::AluShift {
                dst,
                is64,
                op: op @ (AluOp::And | AluOp::Eor | AluOp::Bic | AluOp::Orn | AluOp::Eon),
                lhs: al,
                rhs: ar,
                shift: ShiftKind::Lsl,
                amt: 0,
            } if i > 0 => {
                try_fold_dead_shift_into_alu_a64(insts, i, dst, is64, op, al, ar, live_gpr, slot_offs, any_nop);
            }
            MInst::CmpReg { is64, lhs, rhs, shift: ShiftKind::Lsl, amt: 0 }
                if i > 0
                    && lhs != rhs
                    && lhs.is_phys()
                    && (lhs.phys_num() < 31 || lhs == PHYS_XZR)
                    && rhs.is_phys()
                    && rhs.phys_num() < 31
                    && (live_gpr & (1u32 << rhs.phys_num())) == 0 =>
            {
                if let Some((k, orig, shift, amt)) = find_dead_shift_imm_a64(insts, i, rhs, is64, false, slot_offs) {
                    insts[k] = MInst::Nop;
                    insts[i] = MInst::CmpReg { is64, lhs, rhs: orig, shift, amt };
                    *any_nop = true;
                }
            }
            MInst::TstReg { is64, lhs, rhs, shift: ShiftKind::Lsl, amt: 0 } if i > 0 && lhs != rhs => {
                if rhs.is_phys()
                    && rhs.phys_num() < 31
                    && (live_gpr & (1u32 << rhs.phys_num())) == 0
                    && lhs.is_phys()
                    && (lhs.phys_num() < 31 || lhs == PHYS_XZR)
                    && let Some((k, orig, shift, amt)) = find_dead_shift_imm_a64(insts, i, rhs, is64, true, slot_offs)
                {
                    insts[k] = MInst::Nop;
                    insts[i] = MInst::TstReg { is64, lhs, rhs: orig, shift, amt };
                    *any_nop = true;
                } else if lhs.is_phys()
                    && lhs.phys_num() < 31
                    && (live_gpr & (1u32 << lhs.phys_num())) == 0
                    && rhs.is_phys()
                    && (rhs.phys_num() < 31 || rhs == PHYS_XZR)
                    && let Some((k, orig, shift, amt)) = find_dead_shift_imm_a64(insts, i, lhs, is64, true, slot_offs)
                {
                    insts[k] = MInst::Nop;
                    insts[i] = MInst::TstReg { is64, lhs: rhs, rhs: orig, shift, amt };
                    *any_nop = true;
                }
            }
            MInst::LdrReg { dst, size, base, idx, scaled, ext: crate::isel::MemIdxExt::Lsl }
                if i > 0
                    && base != idx
                    && idx.is_phys()
                    && idx.phys_num() < 31
                    && ((live_gpr & (1u32 << idx.phys_num())) == 0
                        || (size.class() == RegClass::Gpr && dst == idx)) =>
            {
                if !scaled
                    && size.log2() > 0
                    && let Some((k, orig, ShiftKind::Lsl, amt)) =
                        find_dead_shift_imm_a64(insts, i, idx, true, false, slot_offs)
                    && amt == size.log2()
                {
                    insts[k] = MInst::Nop;
                    insts[i] = MInst::LdrReg {
                        dst,
                        size,
                        base,
                        idx: orig,
                        scaled: true,
                        ext: crate::isel::MemIdxExt::Lsl,
                    };
                    *any_nop = true;
                } else if let Some((k, orig, mext)) = find_dead_ext32_a64(insts, i, idx, slot_offs) {
                    insts[k] = MInst::Nop;
                    insts[i] = MInst::LdrReg { dst, size, base, idx: orig, scaled, ext: mext };
                    *any_nop = true;
                }
            }
            MInst::StrReg { src, size, base, idx, scaled, ext: crate::isel::MemIdxExt::Lsl }
                if i > 0
                    && base != idx
                    && idx.is_phys()
                    && idx.phys_num() < 31
                    && (live_gpr & (1u32 << idx.phys_num())) == 0
                    && (size.class() != RegClass::Gpr || src != idx) =>
            {
                if !scaled
                    && size.log2() > 0
                    && let Some((k, orig, ShiftKind::Lsl, amt)) =
                        find_dead_shift_imm_a64(insts, i, idx, true, false, slot_offs)
                    && amt == size.log2()
                {
                    insts[k] = MInst::Nop;
                    insts[i] = MInst::StrReg {
                        src,
                        size,
                        base,
                        idx: orig,
                        scaled: true,
                        ext: crate::isel::MemIdxExt::Lsl,
                    };
                    *any_nop = true;
                } else if let Some((k, orig, mext)) = find_dead_ext32_a64(insts, i, idx, slot_offs) {
                    insts[k] = MInst::Nop;
                    insts[i] = MInst::StrReg { src, size, base, idx: orig, scaled, ext: mext };
                    *any_nop = true;
                }
            }
            // Wave 119: Post-RA `ShiftImm(Lsl, s1) + ShiftImm(Lsr|Asr, s2)` (`s2 >= s1`) -> 1-insn `Bitfield(ubfx|sbfx)`!
            MInst::ShiftImm { dst, is64, kind: kind @ (1 | 2), lhs, amt: s2 }
                if i > 0
                    && s2 > 0
                    && s2 < if is64 { 64 } else { 32 }
                    && dst.is_phys()
                    && dst.phys_num() < 29
                    && (live_gpr & (1u32 << dst.phys_num())) != 0
                    && lhs.is_phys()
                    && lhs.phys_num() < 31
                    && ((live_gpr & (1u32 << lhs.phys_num())) == 0 || dst == lhs) =>
            {
                let w: u8 = if is64 { 64 } else { 32 };
                if let Some((k, orig, ShiftKind::Lsl, s1)) =
                    find_dead_shift_imm_a64(insts, i, lhs, is64, false, slot_offs)
                    && s1 > 0
                    && s2 >= s1
                {
                    insts[k] = MInst::Nop;
                    insts[i] = MInst::Bitfield {
                        dst,
                        is64,
                        signed: kind == 2,
                        src: orig,
                        lsb: s2 - s1,
                        width: w - s2,
                    };
                    *any_nop = true;
                }
            }
            MInst::IntUn { dst, is64, op: crate::ir::IntUnOp::Neg, src: prod, .. }
                if i > 0
                    && dst.is_phys()
                    && dst.phys_num() < 29
                    && (live_gpr & (1u32 << dst.phys_num())) != 0
                    && prod.is_phys()
                    && prod.phys_num() < 31
                    && ((live_gpr & (1u32 << prod.phys_num())) == 0 || dst == prod) =>
            {
                if let MInst::Mul { dst: md, is64: m64, lhs: ml, rhs: mr } = insts[i - 1]
                    && md == prod
                    && m64 == is64
                    && ml.is_phys()
                    && ml.phys_num() < 31
                    && mr.is_phys()
                    && mr.phys_num() < 31
                {
                    insts[i - 1] = MInst::Nop;
                    insts[i] = MInst::MAdd { dst, is64, is_sub: true, lhs: ml, rhs: mr, acc: PHYS_XZR };
                    *any_nop = true;
                }
            }
            // Wave 114c (#2756 §2): Zero-Cross-Domain Load-to-SIMD Fusion (SwissTable `intern_ty`/`intern_predicate`/`mk_args`!):
            // 1. `Ldr*(U64|U32, tmp) + [0..2 non-FPR insts] + FMovGpr(dst, tmp, is64, to_fpr: true)` (dead `tmp`)
            //    -> in-place `Ldr*(F64|F32, dst)` + delete `FMovGpr` (2i -> 1i, ZERO GPR->SIMD crossing!).
            // 2. `Ldr*(U64|U32, tmp) + [0..2 non-FPR insts] + VecSplat(I64|I32, dst, tmp)` (dead `tmp`)
            //    -> in-place `Ldr*(F64|F32, dst)` + `VecSplat(F64|F32, dst, dst)` (`ldr d; dup.2d v, v.d[0]`, ZERO GPR->SIMD!).
            MInst::FMovGpr { dst, src: tmp, is64, to_fpr: true }
                if i > 0
                    && dst.is_phys()
                    && tmp.is_phys()
                    && tmp.phys_num() < 31
                    && (live_gpr & (1u32 << tmp.phys_num())) == 0 =>
            {
                let want_sz = if is64 { MemSize::U64 } else { MemSize::U32 };
                let fp_sz = if is64 { MemSize::F64 } else { MemSize::F32 };
                let dnum = dst.phys_num();
                let tnum = tmp.phys_num();
                let lo = i.saturating_sub(4);
                for k in (lo..i).rev() {
                    if matches!(insts[k], MInst::Nop) {
                        continue;
                    }
                    let rewritten = match insts[k] {
                        MInst::LdrImm { dst: ld, size, base, off } if ld == tmp && size == want_sz => {
                            Some(MInst::LdrImm { dst, size: fp_sz, base, off })
                        }
                        MInst::LdrReg { dst: ld, size, base, idx, scaled, ext } if ld == tmp && size == want_sz => {
                            Some(MInst::LdrReg { dst, size: fp_sz, base, idx, scaled, ext })
                        }
                        MInst::LdrSlot { dst: ld, size, slot, off } if ld == tmp && size == want_sz => {
                            Some(MInst::LdrSlot { dst, size: fp_sz, slot, off })
                        }
                        MInst::LdrSpill { dst: ld, size, off } if ld == tmp && size == want_sz => {
                            Some(MInst::LdrSpill { dst, size: fp_sz, off })
                        }
                        _ => None,
                    };
                    if let Some(new_ldr) = rewritten {
                        insts[k] = new_ldr;
                        insts[i] = MInst::Nop;
                        *any_nop = true;
                        break;
                    }
                    if !is_pure_reg_inst_for_pair(&insts[k]) {
                        break;
                    }
                    let mut touches_t = false;
                    for_each_gpr_use(&insts[k], |u| {
                        if u == tnum {
                            touches_t = true;
                        }
                    });
                    for_each_fpr_use_a64(&insts[k], |u, _| {
                        if u == dnum {
                            touches_t = true;
                        }
                    });
                    for_each_phys_def(&insts[k], |d, is_gpr| {
                        if (!is_gpr && d == dnum) || (is_gpr && d == tnum) {
                            touches_t = true;
                        }
                    });
                    if (29..=31).contains(&dnum) && inst_clobbers_scratch_fpr(&insts[k]) {
                        touches_t = true;
                    }
                    if touches_t {
                        break;
                    }
                }
            }
            // Wave 114c + Wave 121 + Wave 123: Zero-Cross-Domain Load-to-SIMD Broadcast Fusion!
            // 1. `LdrImm(U8|S8|U16|S16|U32|S32|U64, tmp, [base, #0]) + [0..3 pure] + VecSplat(I8|I16|I32|I64, dst, tmp)`
            //    (dead `tmp`) -> 1-insn ARM64 NEON `ld1r {vD.16b/8h/4s/2d}, [base]` (2i -> 1i, ZERO GPR->SIMD crossing!).
            // 2. Non-zero offset / `LdrReg`/`LdrSlot`/`LdrSpill` for `I64|I32` -> `Ldr*(F64|F32, dst) + VecSplat(F64|F32)`.
            //    (Allows independent intervening NEON ops like `dup.16b v17, w21` when `v17 != dst`!)
            MInst::VecSplat {
                dst,
                elem: elem @ (VecElem::I8 | VecElem::I16 | VecElem::I32 | VecElem::I64),
                src: tmp,
            } if i > 0
                && dst.is_phys()
                && tmp.is_phys()
                && tmp.phys_num() < 31
                && (live_gpr & (1u32 << tmp.phys_num())) == 0 =>
            {
                let dnum = dst.phys_num();
                let tnum = tmp.phys_num();
                let matches_ld1r = |sz: MemSize| -> bool {
                    match elem {
                        VecElem::I8 => matches!(sz, MemSize::U8 | MemSize::S8),
                        VecElem::I16 => matches!(sz, MemSize::U16 | MemSize::S16),
                        VecElem::I32 => matches!(sz, MemSize::U32 | MemSize::S32),
                        VecElem::I64 => sz == MemSize::U64,
                        _ => false,
                    }
                };
                let fp_pair = match elem {
                    VecElem::I64 => Some((MemSize::U64, MemSize::F64, VecElem::F64)),
                    VecElem::I32 => Some((MemSize::U32, MemSize::F32, VecElem::F32)),
                    _ => None,
                };
                let lo = i.saturating_sub(4);
                for k in (lo..i).rev() {
                    if matches!(insts[k], MInst::Nop) {
                        continue;
                    }
                    if let MInst::LdrImm { dst: ld, size, base, off: 0 } = insts[k]
                        && ld == tmp
                        && base.is_phys()
                        && matches_ld1r(size)
                    {
                        insts[k] = MInst::VecLd1r { dst, elem, base };
                        insts[i] = MInst::Nop;
                        *any_nop = true;
                        break;
                    }
                    if let Some((want_sz, fp_sz, fp_elem)) = fp_pair {
                        let rewritten = match insts[k] {
                            MInst::LdrImm { dst: ld, size, base, off } if ld == tmp && size == want_sz => {
                                Some(MInst::LdrImm { dst, size: fp_sz, base, off })
                            }
                            MInst::LdrReg { dst: ld, size, base, idx, scaled, ext } if ld == tmp && size == want_sz => {
                                Some(MInst::LdrReg { dst, size: fp_sz, base, idx, scaled, ext })
                            }
                            MInst::LdrSlot { dst: ld, size, slot, off } if ld == tmp && size == want_sz => {
                                Some(MInst::LdrSlot { dst, size: fp_sz, slot, off })
                            }
                            MInst::LdrSpill { dst: ld, size, off } if ld == tmp && size == want_sz => {
                                Some(MInst::LdrSpill { dst, size: fp_sz, off })
                            }
                            _ => None,
                        };
                        if let Some(new_ldr) = rewritten {
                            insts[k] = new_ldr;
                            insts[i] = MInst::VecSplat { dst, elem: fp_elem, src: dst };
                            break;
                        }
                    }
                    if !is_pure_reg_inst_for_pair(&insts[k]) {
                        break;
                    }
                    let mut touches_t = false;
                    for_each_gpr_use(&insts[k], |u| {
                        if u == tnum {
                            touches_t = true;
                        }
                    });
                    for_each_fpr_use_a64(&insts[k], |u, _| {
                        if u == dnum {
                            touches_t = true;
                        }
                    });
                    for_each_phys_def(&insts[k], |d, is_gpr| {
                        if (!is_gpr && d == dnum) || (is_gpr && d == tnum) {
                            touches_t = true;
                        }
                    });
                    if (29..=31).contains(&dnum) && inst_clobbers_scratch_fpr(&insts[k]) {
                        touches_t = true;
                    }
                    if touches_t {
                        break;
                    }
                }
            }
            // Wave 113: Fold `AddSubImm(base, ab, ±imm12); Prefetch(base, off)` -> `Prefetch(ab, off ± imm12)`
            // whenever `base` is dead after `Prefetch` and the folded offset fits directly in ARM64 `prfm` encoding!
            MInst::Prefetch { base, off, write, locality }
                if i > 0
                    && base.is_phys()
                    && base.phys_num() < 31
                    && (live_gpr & (1u32 << base.phys_num())) == 0 =>
            {
                if let MInst::AddSubImm { dst: ad, is64: true, is_sub, lhs: ab, imm12, shift12: false } = insts[i - 1]
                    && ad == base
                    && ab.is_phys()
                    && ab.phys_num() < 31
                {
                    let delta = if is_sub { -(imm12 as i32) } else { imm12 as i32 };
                    if let Some(new_off) = off.checked_add(delta)
                        && ((new_off >= 0 && (new_off & 7) == 0 && new_off <= 32760) || (-256..=255).contains(&new_off))
                    {
                        insts[i - 1] = MInst::Nop;
                        insts[i] = MInst::Prefetch { base: ab, off: new_off, write, locality };
                        *any_nop = true;
                    }
                }
            }
            // Delete any provably-dead pure, non-trapping, flag-preserving GPR ALU def (e.g. `AddSubImm(+1)` /
            // `IntUn(Not|Neg)` folded into `Csinc`/`Csinv`/`Csneg`, dead address adds, dead remat chains)!
            MInst::AddSubImm { dst, .. }
            | MInst::AluShift { dst, .. }
            | MInst::AddExt { dst, .. }
            | MInst::LogicImm { dst, .. }
            | MInst::ShiftImm { dst, .. }
            | MInst::ShiftReg { dst, .. }
            | MInst::Bitfield { dst, .. }
            | MInst::BitfieldInsert { dst, .. }
            | MInst::Extr { dst, .. }
            | MInst::Extend { dst, .. }
            | MInst::IntUn { dst, .. }
            | MInst::Mul { dst, .. }
            | MInst::MAdd { dst, .. }
                if dst.is_phys() && dst.phys_num() < 29 && (live_gpr & (1u32 << dst.phys_num())) == 0 =>
            {
                insts[i] = MInst::Nop;
                *any_nop = true;
                continue;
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

fn eliminate_redundant_moves_backward_only(insts: &mut Vec<MInst>, slot_offs: &[u32], bi: usize, live_in_gpr: &[u32]) {
    if insts.is_empty() {
        return;
    }
    let mut any_nop = false;
    run_backward_mov_pass_a64(insts, slot_offs, bi, live_in_gpr, &mut any_nop);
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
    run_backward_mov_pass_a64(insts, slot_offs, bi, live_in_gpr, &mut any_nop);

    // Pass A: Forward GPR copy propagation (`mov xD, xS` -> rewrite later uses of `xD` to `xS`),
    // seeded with single-pred inherited `init_copy`!
    let mut copy_src = init_copy;
    let mut active_copies = 0u32;
    let mut inh_mask = 0u32;
    for r in 0..29 {
        if copy_src[r] != u8::MAX {
            active_copies |= 1u32 << r;
            inh_mask |= 1u32 << r;
        }
    }
    let mut used_inherited = false;
    let mut pass_a_changed = false;
    let kill_copy = |copy_src: &mut [u8; 29], active: &mut u32, inh: &mut u32, r: u8| {
        if *active == 0 {
            return;
        }
        let ri = r as usize;
        if ri < 29 && copy_src[ri] != u8::MAX {
            copy_src[ri] = u8::MAX;
            let bit = 1u32 << ri;
            *active &= !bit;
            *inh &= !bit;
        }
        let mut m = *active;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if copy_src[i] == r {
                copy_src[i] = u8::MAX;
                let bit = 1u32 << i;
                *active &= !bit;
                *inh &= !bit;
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
                if (inh_mask & (1u32 << s)) != 0 {
                    used_inherited = true;
                }
                s = copy_src[s as usize];
                *inst = MInst::Mov { dst, src: VReg::phys(s), class: RegClass::Gpr };
                pass_a_changed = true;
            }
            if d == s {
                *inst = MInst::Nop;
                any_nop = true;
                pass_a_changed = true;
                continue;
            }
            kill_copy(&mut copy_src, &mut active_copies, &mut inh_mask, d);
            if (d as usize) < 29 && (s as usize) < 29 {
                copy_src[d as usize] = s;
                let bit = 1u32 << d;
                active_copies |= bit;
                inh_mask &= !bit;
            }
            continue;
        }

        if active_copies == 0 {
            continue;
        }

        if inh_mask != 0 {
            let mut touched_inh = false;
            for_each_gpr_use(inst, |r| {
                if (r as usize) < 29 && (inh_mask & (1u32 << r)) != 0 {
                    touched_inh = true;
                }
            });
            if touched_inh {
                used_inherited = true;
            }
        }
        if rewrite_safe_gpr_uses(inst, &copy_src) {
            pass_a_changed = true;
        }

        // Invalidate any clobbered or redefined GPRs.
        match inst {
            MInst::Call { clobber_gpr, .. } => {
                let mut cm = *clobber_gpr & 0x7_FFFF;
                while cm != 0 && active_copies != 0 {
                    let r = cm.trailing_zeros() as u8;
                    cm &= cm - 1;
                    kill_copy(&mut copy_src, &mut active_copies, &mut inh_mask, r);
                }
            }
            MInst::TlsAddr { dst, .. } => {
                for r in [0u8, 1, 16, 17] {
                    kill_copy(&mut copy_src, &mut active_copies, &mut inh_mask, r);
                }
                if dst.is_phys() && dst.phys_num() < 29 {
                    kill_copy(&mut copy_src, &mut active_copies, &mut inh_mask, dst.phys_num());
                }
            }
            MInst::MemCpy { .. } | MInst::SlotCopy { .. } => {
                for r in 15..=17u8 {
                    kill_copy(&mut copy_src, &mut active_copies, &mut inh_mask, r);
                }
            }
            MInst::ParCopy(_) => {
                copy_src.fill(u8::MAX);
                active_copies = 0;
                inh_mask = 0;
            }
            _ => {
                for_each_phys_def(inst, |r, is_gpr| {
                    if is_gpr {
                        kill_copy(&mut copy_src, &mut active_copies, &mut inh_mask, r);
                    }
                });
                if active_copies != 0 && inst_clobbers_scratch_gpr(inst, slot_offs) {
                    kill_copy(&mut copy_src, &mut active_copies, &mut inh_mask, 15);
                    kill_copy(&mut copy_src, &mut active_copies, &mut inh_mask, 16);
                    kill_copy(&mut copy_src, &mut active_copies, &mut inh_mask, 17);
                }
            }
        }
    }

    // Pass B2: Clean up any `Mov` whose `dst` became dead after Pass A rewrote its uses, or chain 2-step backward
    // fusions exposed by Pass B1 (`any_nop == true`). Skip whenever neither Pass B1 nor Pass A touched the block!
    let need_b2 = pass_a_changed || any_nop;
    if need_b2 {
        run_backward_mov_pass_a64(insts, slot_offs, bi, live_in_gpr, &mut any_nop);
    }

    if any_nop {
        insts.retain(|i| !matches!(i, MInst::Nop));
    }
    let exit_copy = if need_b2 {
        compute_exit_copy_a64(insts, slot_offs, init_copy)
    } else {
        for r in 15..=17u8 {
            kill_copy(&mut copy_src, &mut active_copies, &mut inh_mask, r);
        }
        copy_src
    };
    (exit_copy, used_inherited)
}

/// Wave 117: Calls `f(phys_num, is_vec)` for every physical FPR/NEON register READ by `inst`
/// (`is_vec == true` iff the read consumes all 128 bits of `vN`; `false` iff scalar 32/64-bit `sN`/`dN`).
#[inline]
pub(crate) fn for_each_fpr_use_a64(inst: &MInst, mut f: impl FnMut(u8, bool)) {
    let mut g = |v: VReg, is_vec: bool| {
        if v.is_phys() && v.phys_num() < 32 {
            f(v.phys_num(), is_vec);
        }
    };
    match *inst {
        MInst::Mov { src, class: RegClass::Fpr, .. } => g(src, false),
        MInst::Mov { src, class: RegClass::Vec, .. } => g(src, true),
        MInst::FltBin { lhs, rhs, .. } | MInst::FCmp { lhs, rhs, .. } => {
            g(lhs, false);
            g(rhs, false);
        }
        MInst::FltUn { src, .. }
        | MInst::FltToInt { src, .. }
        | MInst::FpCvt { src, .. }
        | MInst::FMovGpr { src, to_fpr: false, .. } => g(src, false),
        MInst::FMAdd { lhs, rhs, acc, .. } => {
            g(lhs, false);
            g(rhs, false);
            g(acc, false);
        }
        MInst::FCSel { tval, fval, .. } => {
            g(tval, false);
            g(fval, false);
        }
        MInst::StrImm { src, size, .. }
        | MInst::StrReg { src, size, .. }
        | MInst::StrSlot { src, size, .. }
        | MInst::StrSpill { src, size, .. }
        | MInst::StrPost { src, size, .. }
        | MInst::StoreStackArg { src, size, .. }
            if size.class() != RegClass::Gpr =>
        {
            g(src, size == MemSize::V128);
        }
        MInst::StpImm { src1, src2, size, .. } | MInst::StpPost { src1, src2, size, .. }
            if size.class() != RegClass::Gpr =>
        {
            let is_vec = size == MemSize::V128;
            g(src1, is_vec);
            g(src2, is_vec);
        }
        MInst::VecSplat { elem, src, .. } if matches!(elem, VecElem::F32 | VecElem::F64) => g(src, false),
        MInst::VecBin { lhs, rhs, .. }
        | MInst::VecXar { lhs, rhs, .. }
        | MInst::VecPmull { lhs, rhs, .. }
        | MInst::Neon2 { lhs, rhs, .. } => {
            g(lhs, true);
            g(rhs, true);
        }
        MInst::VecUn { src, .. } | MInst::Neon1 { src, .. } => g(src, true),
        MInst::VecBsl { mask, tval, fval, .. } => {
            g(mask, true);
            g(tval, true);
            g(fval, true);
        }
        MInst::VecTernary { a, b, c, .. } => {
            g(a, true);
            g(b, true);
            g(c, true);
        }
        MInst::VecDot { acc, lhs, rhs, .. } => {
            g(acc, true);
            g(lhs, true);
            g(rhs, true);
        }
        MInst::VecExtract { vec, .. } | MInst::VecReduceAdd { vec, .. } => g(vec, true),
        MInst::VecInsert { elem, vec, val, .. } => {
            g(vec, true);
            if matches!(elem, VecElem::F32 | VecElem::F64) {
                g(val, false);
            }
        }
        MInst::NeonAcc { acc, lhs, rhs, .. } => {
            g(acc, true);
            g(lhs, true);
            if rhs != VReg::INVALID {
                g(rhs, true);
            }
        }
        _ => {}
    }
}

/// True iff `emit_a64` may clobber scratch FPR/NEON regs `v29..=v31` while lowering `inst`.
#[inline]
fn inst_clobbers_scratch_fpr(inst: &MInst) -> bool {
    matches!(
        inst,
        MInst::MemCpy { .. }
            | MInst::SlotCopy { .. }
            | MInst::VecReduceAdd { .. }
            | MInst::VecBsl { .. }
            | MInst::VecDot { .. }
            | MInst::NeonAcc { .. }
    )
}

/// Exact backward CFG liveness for physical FPR/NEON registers `v0..=v31` across all blocks.
pub(crate) fn compute_live_in_fpr_a64(mf: &MFunc) -> Vec<u32> {
    let nb = mf.blocks.len();
    let mut live_in = vec![0u32; nb];
    if nb == 0 {
        return live_in;
    }
    let mut changed = true;
    let mut iters = 0usize;
    while changed && iters < 32 {
        changed = false;
        iters += 1;
        for bi in (0..nb).rev() {
            let insts = &mf.blocks[bi].insts;
            let mut live: u32 = match insts.iter().rev().find(|i| !matches!(i, MInst::Nop)) {
                Some(MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump(_) | MInst::Trap) => 0,
                _ => live_in.get(bi + 1).copied().unwrap_or(0xFFFF_FFFF),
            };
            for inst in insts.iter().rev() {
                match *inst {
                    MInst::Nop => continue,
                    MInst::ParCopy(_) => {
                        live = 0xFFFF_FFFF;
                        continue;
                    }
                    MInst::Ret { ret_fpr_mask, .. } => {
                        live = ret_fpr_mask as u32;
                        continue;
                    }
                    MInst::TailCall { arg_fpr_mask, .. } => {
                        live = arg_fpr_mask as u32;
                        continue;
                    }
                    MInst::Trap => {
                        live = 0;
                        continue;
                    }
                    MInst::Jump(t) => {
                        live = live_in.get(t as usize).copied().unwrap_or(0xFFFF_FFFF);
                        continue;
                    }
                    MInst::BCond { target, .. } | MInst::Cbz { target, .. } | MInst::Tbz { target, .. } => {
                        live |= live_in.get(target as usize).copied().unwrap_or(0xFFFF_FFFF);
                        continue;
                    }
                    MInst::Call { arg_fpr_mask, ret_fpr_mask, clobber_fpr, lpad, .. } => {
                        // Only callee-saved `d8..=d15` (bits 8..=15) survive unwind to a landing pad.
                        let lp_live = lpad.map_or(0, |lp| live_in.get(lp as usize).copied().unwrap_or(0) & 0x0000_FF00);
                        let kill = clobber_fpr | (ret_fpr_mask as u32);
                        live = (live & !kill) | lp_live | (arg_fpr_mask as u32);
                        continue;
                    }
                    MInst::TlsAddr { .. } => continue, // Preserves ALL v0..=v31!
                    _ => {}
                }
                for_each_phys_def(inst, |r, is_gpr| {
                    if !is_gpr && r < 32 {
                        live &= !(1u32 << r);
                    }
                });
                if inst_clobbers_scratch_fpr(inst) {
                    live &= !(crate::isel::SCRATCH_FPR_MASK);
                }
                for_each_fpr_use_a64(inst, |r, _| {
                    live |= 1u32 << r;
                });
            }
            if live != live_in[bi] {
                live_in[bi] = live;
                changed = true;
            }
        }
    }
    live_in
}

/// Rewrites every physical FPR/NEON read operand of `inst` via `f(reg, is_vec) -> Option<new_reg>`.
fn rewrite_fpr_uses_a64(inst: &mut MInst, mut f: impl FnMut(u8, bool) -> Option<u8>) {
    let mut rw = |v: &mut VReg, is_vec: bool| {
        if v.is_phys() && v.phys_num() < 32
            && let Some(nr) = f(v.phys_num(), is_vec)
        {
            *v = VReg::phys(nr);
        }
    };
    match inst {
        MInst::Mov { src, class: RegClass::Fpr, .. } => rw(src, false),
        MInst::Mov { src, class: RegClass::Vec, .. } => rw(src, true),
        MInst::FltBin { lhs, rhs, .. } | MInst::FCmp { lhs, rhs, .. } => {
            rw(lhs, false);
            rw(rhs, false);
        }
        MInst::FltUn { src, .. }
        | MInst::FltToInt { src, .. }
        | MInst::FpCvt { src, .. }
        | MInst::FMovGpr { src, to_fpr: false, .. } => rw(src, false),
        MInst::FMAdd { lhs, rhs, acc, .. } => {
            rw(lhs, false);
            rw(rhs, false);
            rw(acc, false);
        }
        MInst::FCSel { tval, fval, .. } => {
            rw(tval, false);
            rw(fval, false);
        }
        MInst::StrImm { src, size, .. }
        | MInst::StrReg { src, size, .. }
        | MInst::StrSlot { src, size, .. }
        | MInst::StrSpill { src, size, .. }
        | MInst::StrPost { src, size, .. }
        | MInst::StoreStackArg { src, size, .. }
            if size.class() != RegClass::Gpr =>
        {
            rw(src, *size == MemSize::V128);
        }
        MInst::StpImm { src1, src2, size, .. } | MInst::StpPost { src1, src2, size, .. }
            if size.class() != RegClass::Gpr =>
        {
            let is_vec = *size == MemSize::V128;
            rw(src1, is_vec);
            rw(src2, is_vec);
        }
        MInst::VecSplat { elem, src, .. } if matches!(elem, VecElem::F32 | VecElem::F64) => rw(src, false),
        MInst::VecBin { lhs, rhs, .. }
        | MInst::VecXar { lhs, rhs, .. }
        | MInst::VecPmull { lhs, rhs, .. }
        | MInst::Neon2 { lhs, rhs, .. } => {
            rw(lhs, true);
            rw(rhs, true);
        }
        MInst::VecUn { src, .. } | MInst::Neon1 { src, .. } => rw(src, true),
        MInst::VecBsl { mask, tval, fval, .. } => {
            rw(mask, true);
            rw(tval, true);
            rw(fval, true);
        }
        MInst::VecTernary { a, b, c, .. } => {
            rw(a, true);
            rw(b, true);
            rw(c, true);
        }
        MInst::VecDot { acc, lhs, rhs, .. } => {
            rw(acc, true);
            rw(lhs, true);
            rw(rhs, true);
        }
        MInst::VecExtract { vec, .. } | MInst::VecReduceAdd { vec, .. } => rw(vec, true),
        MInst::VecInsert { elem, vec, val, .. } => {
            rw(vec, true);
            if matches!(elem, VecElem::F32 | VecElem::F64) {
                rw(val, false);
            }
        }
        MInst::NeonAcc { acc, lhs, rhs, .. } => {
            rw(acc, true);
            rw(lhs, true);
            if *rhs != VReg::INVALID {
                rw(rhs, true);
            }
        }
        _ => {}
    }
}

/// If `inst` is a clean single-FPR/Vec-destination instruction whose `dst` can be safely retargeted to `new_dst`
/// for a trailing `Mov { dst: new_dst, src: old_dst, class }`, returns `Some(&mut dst)`!
#[inline]
fn retargetable_fpr_dst(inst: &mut MInst, class: RegClass) -> Option<&mut VReg> {
    let is_vec_mov = class == RegClass::Vec;
    match inst {
        // Scalar FP producers (zero bits 127..64) are bit-exact for BOTH `Fpr` and `Vec` trailing moves!
        MInst::FltBin { dst, .. }
        | MInst::FltUn { dst, .. }
        | MInst::FMAdd { dst, .. }
        | MInst::FCSel { dst, .. }
        | MInst::IntToFlt { dst, .. }
        | MInst::FpCvt { dst, .. }
        | MInst::FMovGpr { dst, to_fpr: true, .. } => Some(dst),
        MInst::VecExtract { dst, elem: VecElem::F32 | VecElem::F64, .. }
        | MInst::VecReduceAdd { dst, elem: VecElem::F32 | VecElem::F64, .. } => Some(dst),
        MInst::LdrImm { dst, size, .. }
        | MInst::LdrReg { dst, size, .. }
        | MInst::LdrSlot { dst, size, .. }
        | MInst::LdrSpill { dst, size, .. }
        | MInst::LoadStackParam { dst, size, .. }
            if size.class() != RegClass::Gpr && (is_vec_mov || *size != MemSize::V128) =>
        {
            Some(dst)
        }
        // Full 128-bit vector producers are retargetable for `RegClass::Vec` (`orr vD.16b, vS.16b, vS.16b`)!
        MInst::VecSplat { dst, .. }
        | MInst::VecLd1r { dst, .. }
        | MInst::VecBin { dst, .. }
        | MInst::VecUn { dst, .. }
        | MInst::VecTernary { dst, .. }
        | MInst::VecXar { dst, .. }
        | MInst::VecPmull { dst, .. }
        | MInst::Neon1 { dst, .. }
        | MInst::Neon2 { dst, .. }
        | MInst::VecMovi { dst, .. }
            if is_vec_mov =>
        {
            Some(dst)
        }
        _ => None,
    }
}

/// Wave 117: Eliminates redundant 128-bit NEON `orr vD.16b, vS.16b, vS.16b` and scalar `fmov dD, dS` moves via:
/// 1) Forward intra-block copy propagation (tracking 128-bit vs 64-bit copy fidelity),
/// 2) Exact CFG-live backward dead-`Mov` deletion, and
/// 3) Backward producer `dst` retargeting (`op vS, ...; mov vD, vS` -> `op vD, ...`)!
/// Zero compile-time overhead on non-SIMD/non-FP functions (O(1) fast-skip when no FPR/Vec `Mov` exists).
fn eliminate_redundant_vec_fpr_movs_a64(mf: &mut MFunc) {
    let has_work = mf.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            matches!(
                i,
                MInst::Mov { class: RegClass::Vec | RegClass::Fpr, .. }
                    | MInst::VecSplat { elem: VecElem::F32 | VecElem::F64, .. }
            )
        })
    });
    if !has_work {
        return;
    }

    let kill_vcopy = |vcopy: &mut [u8; 32], full128: &mut [bool; 32], r: u8| {
        if r < 32 {
            vcopy[r as usize] = u8::MAX;
            full128[r as usize] = false;
            for k in 0..32 {
                if vcopy[k] == r {
                    vcopy[k] = u8::MAX;
                    full128[k] = false;
                }
            }
        }
    };

    // Pass 1: Forward intra-block copy propagation for `v0..=v31`.
    for blk in &mut mf.blocks {
        let mut vcopy = [u8::MAX; 32];
        let mut full128 = [false; 32];
        let mut any_nop = false;
        for inst in &mut blk.insts {
            if matches!(inst, MInst::Nop) {
                continue;
            }
            rewrite_fpr_uses_a64(inst, |r, is_vec| {
                let s = vcopy[r as usize];
                if s != u8::MAX && (!is_vec || full128[r as usize]) {
                    Some(s)
                } else {
                    None
                }
            });
            if let MInst::Mov { dst, src, class: class @ (RegClass::Vec | RegClass::Fpr) } = *inst
                && dst.is_phys()
                && src.is_phys()
                && dst.phys_num() < 32
                && src.phys_num() < 32
            {
                let d = dst.phys_num();
                let s = src.phys_num();
                let is_vec = class == RegClass::Vec;
                if d == s && is_vec {
                    *inst = MInst::Nop;
                    any_nop = true;
                    continue;
                }
                if vcopy[d as usize] == s && (!is_vec || full128[d as usize]) {
                    *inst = MInst::Nop;
                    any_nop = true;
                    continue;
                }
                kill_vcopy(&mut vcopy, &mut full128, d);
                if d != s && !(29..=31).contains(&d) && !(29..=31).contains(&s) {
                    vcopy[d as usize] = s;
                    full128[d as usize] = is_vec;
                }
                continue;
            }
            match *inst {
                MInst::Call { clobber_fpr, ret_fpr_mask, .. } => {
                    let kill = clobber_fpr | (ret_fpr_mask as u32);
                    for r in 0..32u8 {
                        if (kill & (1u32 << r)) != 0 {
                            kill_vcopy(&mut vcopy, &mut full128, r);
                        }
                    }
                }
                MInst::ParCopy(_) => {
                    vcopy.fill(u8::MAX);
                    full128.fill(false);
                }
                MInst::TlsAddr { .. } => {} // Preserves ALL v0..=v31!
                _ => {
                    for_each_phys_def(inst, |r, is_gpr| {
                        if !is_gpr {
                            kill_vcopy(&mut vcopy, &mut full128, r);
                        }
                    });
                    if inst_clobbers_scratch_fpr(inst) {
                        for r in 29..=31u8 {
                            kill_vcopy(&mut vcopy, &mut full128, r);
                        }
                    }
                }
            }
        }
        if any_nop {
            blk.insts.retain(|i| !matches!(i, MInst::Nop));
        }
    }

    // Pass 2: Backward exact CFG-live dead-`Mov` DCE + adjacent producer def-retargeting.
    let live_in_fpr = compute_live_in_fpr_a64(mf);
    let nb = mf.blocks.len();
    for bi in 0..nb {
        let insts = &mut mf.blocks[bi].insts;
        let get_live = |t: u32| -> u32 { live_in_fpr.get(t as usize).copied().unwrap_or(0xFFFF_FFFF) };
        let mut live_fpr: u32 = match insts.iter().rev().find(|i| !matches!(i, MInst::Nop)) {
            Some(MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump(_) | MInst::Trap) => 0,
            _ => live_in_fpr.get(bi + 1).copied().unwrap_or(0xFFFF_FFFF),
        };
        let mut any_nop = false;
        for i in (0..insts.len()).rev() {
            match insts[i] {
                MInst::Nop => continue,
                MInst::ParCopy(_) => {
                    live_fpr = 0xFFFF_FFFF;
                    continue;
                }
                MInst::Ret { ret_fpr_mask, .. } => {
                    live_fpr = ret_fpr_mask as u32;
                    continue;
                }
                MInst::TailCall { arg_fpr_mask, .. } => {
                    live_fpr = arg_fpr_mask as u32;
                    continue;
                }
                MInst::Trap => {
                    live_fpr = 0;
                    continue;
                }
                MInst::Jump(t) => {
                    live_fpr = get_live(t);
                    continue;
                }
                MInst::BCond { target, .. } | MInst::Cbz { target, .. } | MInst::Tbz { target, .. } => {
                    live_fpr |= get_live(target);
                    continue;
                }
                MInst::Call { arg_fpr_mask, ret_fpr_mask, clobber_fpr, lpad, .. } => {
                    let lp_live = lpad.map_or(0, |lp| get_live(lp) & 0x0000_FF00);
                    let kill = clobber_fpr | (ret_fpr_mask as u32);
                    live_fpr = (live_fpr & !kill) | lp_live | (arg_fpr_mask as u32);
                    continue;
                }
                MInst::TlsAddr { .. } => continue,
                // Wave 121: `ldr s/dTmp, [base, #0]; dup vD.4s/2d, vTmp.s/d[0]` -> 1-insn `ld1r {vD.4s/2d}, [base]`!
                MInst::VecSplat { dst, elem: elem @ (VecElem::F32 | VecElem::F64), src: tmp }
                    if i > 0
                        && dst.is_phys()
                        && dst.phys_num() < 32
                        && tmp.is_phys()
                        && tmp.phys_num() < 32
                        && ((live_fpr & (1u32 << tmp.phys_num())) == 0 || dst == tmp)
                        && let MInst::LdrImm { dst: ld, size, base, off: 0 } = insts[i - 1]
                        && ld == tmp
                        && base.is_phys()
                        && size == if elem == VecElem::F64 { MemSize::F64 } else { MemSize::F32 } =>
                {
                    insts[i - 1] = MInst::VecLd1r { dst, elem, base };
                    insts[i] = MInst::Nop;
                    any_nop = true;
                    live_fpr &= !(1u32 << dst.phys_num());
                    continue;
                }
                // Wave 123: Fuse `movi vZ, #0; [0..=2 indep]; cmeq/cmgt/cmlt vD, vZ, vS` (when `vZ` is dead after)
                // into 1-insn baseline ARMv8.0-A NEON zero-compare `cmeq/cmgt/cmlt vD.T, vS.T, #0` (`MInst::Neon1`)!
                // Cuts `hashbrown` / `rustc` `intern_*` miss-path `movi.16b v17, #0; cmgt.16b v17, v17, v16` -> `cmlt.16b v17, v16, #0`!
                MInst::VecBin {
                    dst,
                    elem: elem @ (VecElem::I8 | VecElem::I16 | VecElem::I32 | VecElem::I64),
                    op: op @ (VecBinOp::CmEq | VecBinOp::CmGtS | VecBinOp::CmLtS),
                    lhs,
                    rhs,
                } if i > 0 && dst.is_phys() && dst.phys_num() < 32 && lhs != rhs => {
                    let lo = i.saturating_sub(3);
                    let mut touched_fpr = 0u32;
                    for k in (lo..i).rev() {
                        if matches!(insts[k], MInst::Nop) {
                            continue;
                        }
                        let zero_dst = match insts[k] {
                            MInst::VecSplat {
                                dst: vz,
                                elem: VecElem::I8 | VecElem::I16 | VecElem::I32 | VecElem::I64,
                                src,
                            } if src == PHYS_XZR => Some(vz),
                            MInst::VecMovi {
                                dst: vz,
                                word: 0x4F00_E400 | 0x4F00_0400 | 0x4F00_8400 | 0x6F00_E400,
                            } => Some(vz),
                            _ => None,
                        };
                        if let Some(vz) = zero_dst
                            && vz.is_phys()
                            && vz.phys_num() < 32
                            && (vz == lhs || vz == rhs)
                            && (touched_fpr & (1u32 << vz.phys_num())) == 0
                            && (dst == vz || (live_fpr & (1u32 << vz.phys_num())) == 0)
                        {
                            let other = if vz == lhs { rhs } else { lhs };
                            let sz = elem.scalar_ty().log2() as u32;
                            let base = match (op, vz == lhs) {
                                (VecBinOp::CmEq, _) => 0x4E20_9800u32,      // cmeq vd.T, vn.T, #0
                                (VecBinOp::CmGtS, false) | (VecBinOp::CmLtS, true) => 0x4E20_8800u32, // cmgt #0
                                (VecBinOp::CmGtS, true) | (VecBinOp::CmLtS, false) => 0x4E20_A800u32, // cmlt #0
                                _ => unreachable!(),
                            };
                            insts[i] = MInst::Neon1 { dst, src: other, word: base | (sz << 22) };
                            insts[k] = MInst::Nop;
                            any_nop = true;
                            break;
                        }
                        if matches!(
                            insts[k],
                            MInst::Call { .. }
                                | MInst::TailCall { .. }
                                | MInst::ParCopy(_)
                                | MInst::Jump(_)
                                | MInst::BCond { .. }
                                | MInst::Cbz { .. }
                                | MInst::Tbz { .. }
                                | MInst::Ret { .. }
                                | MInst::Trap
                        ) {
                            break;
                        }
                        for_each_phys_def(&insts[k], |r, is_gpr| {
                            if !is_gpr && r < 32 {
                                touched_fpr |= 1u32 << r;
                            }
                        });
                        for_each_fpr_use_a64(&insts[k], |r, _| {
                            if r < 32 {
                                touched_fpr |= 1u32 << r;
                            }
                        });
                        if inst_clobbers_scratch_fpr(&insts[k]) {
                            touched_fpr |= crate::isel::SCRATCH_FPR_MASK;
                        }
                    }
                }
                MInst::Mov { dst, src, class: class @ (RegClass::Vec | RegClass::Fpr) }
                    if dst.is_phys() && src.is_phys() && dst.phys_num() < 32 && src.phys_num() < 32 =>
                {
                    let d = dst.phys_num();
                    let s = src.phys_num();
                    if (live_fpr & (1u32 << d)) == 0 {
                        insts[i] = MInst::Nop;
                        any_nop = true;
                        continue;
                    }
                    // Producer def-retargeting: `op vS, ...; [0..3 indep]; mov vD, vS` -> `op vD, ...` when `vS` is dead!
                    if d != s && !(29..=31).contains(&d) && (live_fpr & (1u32 << s)) == 0 && i > 0 {
                        let lo = i.saturating_sub(4);
                        let mut retarget_k: Option<usize> = None;
                        for k in (lo..i).rev() {
                            if matches!(insts[k], MInst::Nop) {
                                continue;
                            }
                            if matches!(
                                insts[k],
                                MInst::Call { .. }
                                    | MInst::TailCall { .. }
                                    | MInst::ParCopy(_)
                                    | MInst::Jump(_)
                                    | MInst::BCond { .. }
                                    | MInst::Cbz { .. }
                                    | MInst::Tbz { .. }
                                    | MInst::Ret { .. }
                                    | MInst::Trap
                                    | MInst::MemCpy { .. }
                                    | MInst::SlotCopy { .. }
                            ) {
                                break;
                            }
                            let mut defs_s = false;
                            let mut defs_d = false;
                            for_each_phys_def(&insts[k], |r, is_gpr| {
                                if !is_gpr {
                                    if r == s {
                                        defs_s = true;
                                    }
                                    if r == d {
                                        defs_d = true;
                                    }
                                }
                            });
                            if defs_s {
                                if !defs_d && retargetable_fpr_dst(&mut insts[k], class).is_some() {
                                    retarget_k = Some(k);
                                }
                                break;
                            }
                            // Intervening inst must not touch `d` or `s` (or clobber scratch FPRs if `d`/`s` in 29..=31).
                            let mut conflict = defs_d
                                || (inst_clobbers_scratch_fpr(&insts[k])
                                    && ((29..=31).contains(&d) || (29..=31).contains(&s)));
                            if !conflict {
                                for_each_fpr_use_a64(&insts[k], |r, _| {
                                    if r == d || r == s {
                                        conflict = true;
                                    }
                                });
                            }
                            if conflict {
                                break;
                            }
                        }
                        if let Some(k) = retarget_k
                            && let Some(prod_dst) = retargetable_fpr_dst(&mut insts[k], class)
                        {
                            *prod_dst = dst;
                            insts[i] = MInst::Nop;
                            any_nop = true;
                            // `dst` stays live until `k` is visited (where `k`'s def of `dst` clears it!).
                            continue;
                        }
                    }
                    live_fpr &= !(1u32 << d);
                    live_fpr |= 1u32 << s;
                    continue;
                }
                _ => {}
            }
            for_each_phys_def(&insts[i], |r, is_gpr| {
                if !is_gpr && r < 32 {
                    live_fpr &= !(1u32 << r);
                }
            });
            if inst_clobbers_scratch_fpr(&insts[i]) {
                live_fpr &= !crate::isel::SCRATCH_FPR_MASK;
            }
            for_each_fpr_use_a64(&insts[i], |r, _| {
                live_fpr |= 1u32 << r;
            });
        }
        if any_nop {
            insts.retain(|i| !matches!(i, MInst::Nop));
        }
    }
}

/// Returns `true` iff `word` is a baseline ARMv8.0-A lane-local NEON zero-compare (`cmeq`/`cmgt`/`cmlt`/`cmge`/`cmle #0`)
/// where lane `i` of `dst` depends strictly on lane `i` of `src` (zero cross-lane or cross-64b-half data flow).
#[inline]
fn is_lane_local_neon1_a64(word: u32) -> bool {
    let base = word & !0x00C0_0000;
    matches!(base, 0x4E20_8800 | 0x4E20_9800 | 0x4E20_A800 | 0x6E20_8800 | 0x6E20_9800)
}

/// Backward transfer function for exact high-64-bit (`bits 64..128`) liveness of physical vector registers `v0..=v31`.
fn step_hi64_liveness_a64(inst: &MInst, live_hi64: &mut u32, get_live: &impl Fn(u32) -> u32) {
    let clear_v = |live: &mut u32, v: VReg| {
        if v.is_phys() && v.phys_num() < 32 {
            *live &= !(1u32 << v.phys_num());
        }
    };
    let set_v = |live: &mut u32, v: VReg| {
        if v.is_phys() && v.phys_num() < 32 {
            *live |= 1u32 << v.phys_num();
        }
    };
    let is_hi_live = |live: u32, v: VReg| -> bool {
        if v.is_phys() && v.phys_num() < 32 { (live & (1u32 << v.phys_num())) != 0 } else { true }
    };

    match *inst {
        MInst::Nop | MInst::TlsAddr { .. } | MInst::FCmp { .. } | MInst::FltToInt { .. } => {}
        MInst::ParCopy(_) => *live_hi64 = 0xFFFF_FFFF,
        MInst::Ret { ret_fpr_mask, .. } => *live_hi64 = ret_fpr_mask as u32,
        MInst::TailCall { arg_fpr_mask, .. } => *live_hi64 = arg_fpr_mask as u32,
        MInst::Trap => *live_hi64 = 0,
        MInst::Jump(t) => *live_hi64 = get_live(t),
        MInst::BCond { target, .. } | MInst::Cbz { target, .. } | MInst::Tbz { target, .. } => {
            *live_hi64 |= get_live(target);
        }
        MInst::Call { arg_fpr_mask, ret_fpr_mask, clobber_fpr, lpad, .. } => {
            let lp_live = lpad.map_or(0, |lp| get_live(lp) & 0x0000_FF00);
            let kill = clobber_fpr | (ret_fpr_mask as u32);
            *live_hi64 = (*live_hi64 & !kill) | lp_live | (arg_fpr_mask as u32);
        }
        // Strictly lane-local / 64b-half-local vector ops: inputs need `bits 64..128` iff `dst` needs `bits 64..128`!
        MInst::VecBin { dst, lhs, rhs, .. } | MInst::VecXar { dst, lhs, rhs, .. } => {
            let d_hi = is_hi_live(*live_hi64, dst);
            clear_v(live_hi64, dst);
            if d_hi {
                set_v(live_hi64, lhs);
                set_v(live_hi64, rhs);
            }
        }
        MInst::VecUn { dst, src, .. } | MInst::Mov { dst, src, class: RegClass::Vec } => {
            let d_hi = is_hi_live(*live_hi64, dst);
            clear_v(live_hi64, dst);
            if d_hi {
                set_v(live_hi64, src);
            }
        }
        MInst::Neon1 { dst, src, word } if is_lane_local_neon1_a64(word) => {
            let d_hi = is_hi_live(*live_hi64, dst);
            clear_v(live_hi64, dst);
            if d_hi {
                set_v(live_hi64, src);
            }
        }
        MInst::VecBsl { dst, mask, tval, fval } => {
            let d_hi = is_hi_live(*live_hi64, dst);
            clear_v(live_hi64, dst);
            if d_hi {
                set_v(live_hi64, mask);
                set_v(live_hi64, tval);
                set_v(live_hi64, fval);
            }
        }
        MInst::VecTernary { dst, a, b, c, .. } => {
            let d_hi = is_hi_live(*live_hi64, dst);
            clear_v(live_hi64, dst);
            if d_hi {
                set_v(live_hi64, a);
                set_v(live_hi64, b);
                set_v(live_hi64, c);
            }
        }
        // Strictly low-64-bit readers (NEVER read bits `64..128` of their vector/FPR source!):
        MInst::FMovGpr { dst, to_fpr, .. } => {
            if to_fpr {
                clear_v(live_hi64, dst);
            }
        }
        MInst::Mov { dst, class: RegClass::Fpr, .. }
        | MInst::VecSplat { dst, elem: VecElem::F32 | VecElem::F64, .. }
        | MInst::FltBin { dst, .. }
        | MInst::FltUn { dst, .. }
        | MInst::FMAdd { dst, .. }
        | MInst::FCSel { dst, .. }
        | MInst::IntToFlt { dst, .. }
        | MInst::FpCvt { dst, .. } => {
            clear_v(live_hi64, dst);
        }
        MInst::VecExtract { dst, elem, vec, lane } => {
            if matches!(elem, VecElem::F32 | VecElem::F64) {
                clear_v(live_hi64, dst);
            }
            if ((lane as u32) + 1) * elem.scalar_ty().bits() > 64 {
                set_v(live_hi64, vec);
            }
        }
        MInst::StrImm { size, .. }
        | MInst::StrReg { size, .. }
        | MInst::StrSlot { size, .. }
        | MInst::StrSpill { size, .. }
        | MInst::StrPost { size, .. }
        | MInst::StpImm { size, .. }
        | MInst::StpPost { size, .. }
        | MInst::StoreStackArg { size, .. }
            if size != MemSize::V128 => {}
        // Conservative fallback for all cross-lane/128-bit/memory/GPR ops (`VecReduceAdd`, `VecDot`, `VecInsert`,
        // `VecPmull`, `Neon2`, `NeonAcc`, `Str*(V128)`, `Ldr*`, `VecMovi`, etc.):
        _ => {
            for_each_phys_def(inst, |r, is_gpr| {
                if !is_gpr && r < 32 {
                    *live_hi64 &= !(1u32 << r);
                }
            });
            for_each_fpr_use_a64(inst, |r, is_vec| {
                if is_vec && r < 32 {
                    *live_hi64 |= 1u32 << r;
                }
            });
        }
    }
}

/// Wave 123: Whole-function exact backward high-64-bit (`bits 64..128`) liveness elimination for `dup.2d vD, vS[0]`.
/// When every downstream use of `vD` (across ALL CFG paths, including lane-local `cmeq`/`cmlt`/`and`/`or`/`xor`)
/// only observes bits `0..64` (e.g. `hashbrown` / `rustc` `intern_*` 8-byte NEON probe reading `fmov x9, d17`):
/// - `dup.2d vD, vD[0]` is deleted completely (`ldr d16, [x20, x4]; cmeq.16b; fmov x9, d17` — ZERO `dup.2d`!),
/// - `dup.2d vD, vS[0]` (`vD != vS`) becomes 0-cycle `fmov dD, dS`.
fn elim_dead_hi64_splat_a64(mf: &mut MFunc) {
    let has_cand = mf.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            matches!(
                *i,
                MInst::VecSplat { dst, elem: VecElem::F64, src }
                    if dst.is_phys() && dst.phys_num() < 32 && src.is_phys() && src.phys_num() < 32
            )
        })
    });
    if !has_cand {
        return;
    }

    let nb = mf.blocks.len();
    let mut live_hi64_in = vec![0u32; nb];
    let mut changed = true;
    let mut iters = 0usize;
    while changed && iters < 32 {
        changed = false;
        iters += 1;
        for bi in (0..nb).rev() {
            let insts = &mf.blocks[bi].insts;
            let get_live = |t: u32| -> u32 { live_hi64_in.get(t as usize).copied().unwrap_or(0xFFFF_FFFF) };
            let mut live_hi64: u32 = match insts.iter().rev().find(|i| !matches!(i, MInst::Nop)) {
                Some(MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump(_) | MInst::Trap) => 0,
                _ => live_hi64_in.get(bi + 1).copied().unwrap_or(0xFFFF_FFFF),
            };
            for inst in insts.iter().rev() {
                step_hi64_liveness_a64(inst, &mut live_hi64, &get_live);
            }
            if live_hi64 != live_hi64_in[bi] {
                live_hi64_in[bi] = live_hi64;
                changed = true;
            }
        }
    }
    if changed {
        return; // Unconverged huge CFG: stay 100% conservative.
    }

    for bi in 0..nb {
        let insts = &mut mf.blocks[bi].insts;
        let get_live = |t: u32| -> u32 { live_hi64_in.get(t as usize).copied().unwrap_or(0xFFFF_FFFF) };
        let mut live_hi64: u32 = match insts.iter().rev().find(|i| !matches!(i, MInst::Nop)) {
            Some(MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump(_) | MInst::Trap) => 0,
            _ => live_hi64_in.get(bi + 1).copied().unwrap_or(0xFFFF_FFFF),
        };
        let mut any_nop = false;
        for i in (0..insts.len()).rev() {
            if let MInst::VecSplat { dst, elem: VecElem::F64, src } = insts[i]
                && dst.is_phys()
                && dst.phys_num() < 32
                && src.is_phys()
                && src.phys_num() < 32
                && (live_hi64 & (1u32 << dst.phys_num())) == 0
            {
                if dst == src {
                    insts[i] = MInst::Nop;
                    any_nop = true;
                    continue;
                }
                insts[i] = MInst::Mov { dst, src, class: RegClass::Fpr };
            }
            step_hi64_liveness_a64(&insts[i], &mut live_hi64, &get_live);
        }
        if any_nop {
            insts.retain(|i| !matches!(i, MInst::Nop));
        }
    }
}

/// Pure register-only GPR, scalar-FP, or NEON SIMD instruction with ZERO memory accesses, ZERO flag writes/reads,
/// and ZERO control flow — safe to slide an independent load up or store down past for `ldp`/`stp` pairing
/// (including `ldp q, q` / `stp q, q` / `ldp d, d` / `stp d, d` in unrolled SIMD & FP loops!).
#[inline]
fn is_pure_reg_inst_for_pair(inst: &MInst) -> bool {
    matches!(
        inst,
        MInst::Mov { class: RegClass::Gpr | RegClass::Fpr | RegClass::Vec, .. }
            | MInst::MovImm { .. }
            | MInst::AddSubImm { .. }
            | MInst::AluShift { .. }
            | MInst::AddExt { .. }
            | MInst::LogicImm { .. }
            | MInst::ShiftImm { .. }
            | MInst::ShiftReg { .. }
            | MInst::Extend { .. }
            | MInst::Bitfield { .. }
            | MInst::BitfieldInsert { .. }
            | MInst::Extr { .. }
            | MInst::IntUn { .. }
            | MInst::Mul { .. }
            | MInst::MAdd { .. }
            | MInst::SlotAddr { .. }
            | MInst::ParamAddr { .. }
            | MInst::FltBin { .. }
            | MInst::FltUn { .. }
            | MInst::FMAdd { .. }
            | MInst::FpCvt { .. }
            | MInst::IntToFlt { .. }
            | MInst::FltToInt { .. }
            | MInst::FMovGpr { .. }
            | MInst::VecSplat { .. }
            | MInst::VecBin { .. }
            | MInst::VecUn { .. }
            | MInst::VecBsl { .. }
            | MInst::VecTernary { .. }
            | MInst::VecXar { .. }
            | MInst::VecPmull { .. }
            | MInst::VecDot { .. }
            | MInst::VecExtract { .. }
            | MInst::VecInsert { .. }
            | MInst::VecReduceAdd { .. }
            | MInst::Neon1 { .. }
            | MInst::Neon2 { .. }
            | MInst::NeonAcc { .. }
            | MInst::VecMovi { .. }
    )
}

#[inline]
fn pure_mid_allows_hoist_ldr(mid: &MInst, base: VReg, d2: VReg, sz: MemSize) -> bool {
    if !is_pure_reg_inst_for_pair(mid) {
        return false;
    }
    let check_base = base.is_phys() && base != PHYS_SP;
    let d2_is_gpr = sz.class() == RegClass::Gpr;
    let check_d2 = d2.is_phys() && (!d2_is_gpr || d2.phys_num() < 31);
    if !d2_is_gpr && check_d2 && (29..=31).contains(&d2.phys_num()) && inst_clobbers_scratch_fpr(mid) {
        return false;
    }
    let mut conflict = false;
    for_each_phys_def(mid, |r, is_gpr| {
        if is_gpr && check_base && r == base.phys_num() {
            conflict = true;
        }
        if is_gpr == d2_is_gpr && check_d2 && r == d2.phys_num() {
            conflict = true;
        }
    });
    if !conflict && check_d2 {
        if d2_is_gpr {
            for_each_gpr_use(mid, |r| {
                if r == d2.phys_num() {
                    conflict = true;
                }
            });
        } else {
            for_each_fpr_use_a64(mid, |r, _| {
                if r == d2.phys_num() {
                    conflict = true;
                }
            });
        }
    }
    !conflict
}

#[inline]
fn pure_mid_allows_sink_str(mid: &MInst, base: VReg, r1: VReg, sz: MemSize) -> bool {
    if !is_pure_reg_inst_for_pair(mid) {
        return false;
    }
    let check_base = base.is_phys() && base != PHYS_SP;
    let r1_is_gpr = sz.class() == RegClass::Gpr;
    let check_r1 = r1.is_phys() && (!r1_is_gpr || r1 != PHYS_XZR);
    if !r1_is_gpr && check_r1 && (29..=31).contains(&r1.phys_num()) && inst_clobbers_scratch_fpr(mid) {
        return false;
    }
    let mut conflict = false;
    for_each_phys_def(mid, |r, is_gpr| {
        if is_gpr && check_base && r == base.phys_num() {
            conflict = true;
        }
        if is_gpr == r1_is_gpr && check_r1 && r == r1.phys_num() {
            conflict = true;
        }
    });
    !conflict
}

/// Wave 113: Extended load-hoist check for `gap in 1..=3` `ldp` pairing — allows pure GPR ALU OR an independent
/// load (`LdrImm`/`LdrSlot`/`LdrSpill`/`LdpImm`) that neither clobbers `base`/`d2` nor reads `d2` (so interleaved
/// two-struct reads `ldr a.0; ldr b.0; ldr a.1; ldr b.1` collapse cleanly into `ldp a.0,a.1; ldp b.0,b.1`!).
#[inline]
fn mid_allows_hoist_ldr(mid: &MInst, base: VReg, d2: VReg, sz: MemSize, slot_offs: &[u32]) -> bool {
    if pure_mid_allows_hoist_ldr(mid, base, d2, sz) {
        return true;
    }
    if !matches!(mid, MInst::LdrImm { .. } | MInst::LdrSlot { .. } | MInst::LdrSpill { .. } | MInst::LdpImm { .. })
        || inst_clobbers_scratch_gpr(mid, slot_offs)
    {
        return false;
    }
    let check_base = base.is_phys() && base != PHYS_SP;
    let d2_is_gpr = sz.class() == RegClass::Gpr;
    let check_d2 = d2.is_phys() && (!d2_is_gpr || d2.phys_num() < 31);
    let mut conflict = false;
    for_each_phys_def(mid, |r, is_gpr| {
        if is_gpr && check_base && r == base.phys_num() {
            conflict = true;
        }
        if is_gpr == d2_is_gpr && check_d2 && r == d2.phys_num() {
            conflict = true;
        }
    });
    if !conflict && d2_is_gpr && check_d2 {
        for_each_gpr_use(mid, |r| {
            if r == d2.phys_num() {
                conflict = true;
            }
        });
    }
    !conflict
}

/// Wave 113: Extended store-sink check for `gap in 1..=3` `stp` pairing — allows pure GPR ALU OR a provably
/// non-overlapping same-base store (`StrImm`/`StrSlot`/`StrSpill`/`StpImm`) so out-of-order struct/slot stores
/// (`[p+0], [p+16], [p+8]`) pair cleanly into `stp [p+0]`!
#[inline]
fn mid_allows_sink_str(mid: &MInst, base: VReg, r1: VReg, o1: i32, sz: MemSize, slot_offs: &[u32]) -> bool {
    if pure_mid_allows_sink_str(mid, base, r1, sz) {
        return true;
    }
    if inst_clobbers_scratch_gpr(mid, slot_offs) {
        return false;
    }
    let len1 = mem_size_bytes(sz);
    let (mb, mo, mlen) = match *mid {
        MInst::StrImm { size, base: b, off, .. } => (b, off, mem_size_bytes(size)),
        MInst::StrSlot { size, slot, off, .. } => (PHYS_SP, slot_offs[slot.index()] as i32 + off, mem_size_bytes(size)),
        MInst::StrSpill { size, off, .. } => (PHYS_SP, off, mem_size_bytes(size)),
        MInst::StpImm { size, base: b, off, .. } => (b, off, mem_size_bytes(size) * 2),
        _ => return false,
    };
    mb == base && (mo.saturating_add(mlen) <= o1 || o1.saturating_add(len1) <= mo)
}

/// Wave 124: Store-hoist check for `gap in 1..=4` `stp` pairing — allows hoisting `str r2, [base, #o2]` UP past
/// pure GPR ALU or a provably non-overlapping same-base store (catches `str x1, [sp, #0x90]; mov x1, x2; mov x2, x22;
/// str x7, [sp, #0x88]` where `str x1` cannot sink past `mov x1, x2`, so hoisting `str x7` forms `stp x7, x1`!).
#[inline]
fn mid_allows_hoist_str(mid: &MInst, base: VReg, r2: VReg, o2: i32, sz: MemSize, slot_offs: &[u32]) -> bool {
    if pure_mid_allows_sink_str(mid, base, r2, sz) {
        return true;
    }
    if inst_clobbers_scratch_gpr(mid, slot_offs) {
        return false;
    }
    let len2 = mem_size_bytes(sz);
    let (mb, mo, mlen) = match *mid {
        MInst::StrImm { size, base: b, off, .. } => (b, off, mem_size_bytes(size)),
        MInst::StrSlot { size, slot, off, .. } => (PHYS_SP, slot_offs[slot.index()] as i32 + off, mem_size_bytes(size)),
        MInst::StrSpill { size, off, .. } => (PHYS_SP, off, mem_size_bytes(size)),
        MInst::StpImm { size, base: b, off, .. } => (b, off, mem_size_bytes(size) * 2),
        _ => return false,
    };
    mb == base && (mo.saturating_add(mlen) <= o2 || o2.saturating_add(len2) <= mo)
}

fn try_pair_ldr(a: &MInst, b: &MInst, slot_offs: &[u32]) -> Option<MInst> {
    let (d1, s1, b1, o1) = as_pairable_ldr(a, slot_offs)?;
    let (d2, s2, b2, o2) = as_pairable_ldr(b, slot_offs)?;
    if s1 != s2 || b1 != b2 || d1 == d2 {
        return None;
    }
    // Non-writeback `LDP Xt1, Xt2, [Xn, #imm]` reads `Xn` before writing both destinations, so `dst1 == base`
    // and `dst2 == base` are architecturally legal whenever `d1 != d2` and `a` does not clobber `base` (`base_safe_1`)!
    let base_safe_1 = s1.class() != RegClass::Gpr || d1 != b1;
    if base_safe_1 && pair_ok(s1, o1, o2) {
        Some(MInst::LdpImm { dst1: d1, dst2: d2, size: s1, base: b1, off: o1 })
    } else if base_safe_1 && pair_ok(s1, o2, o1) {
        Some(MInst::LdpImm { dst1: d2, dst2: d1, size: s1, base: b1, off: o2 })
    } else {
        None
    }
}

fn try_pair_str(a: &MInst, b: &MInst, slot_offs: &[u32]) -> Option<MInst> {
    let (r1, s1, b1, o1) = as_pairable_str(a, slot_offs)?;
    let (r2, s2, b2, o2) = as_pairable_str(b, slot_offs)?;
    let norm = |s: MemSize| match s {
        MemSize::S8 => MemSize::U8,
        MemSize::S16 => MemSize::U16,
        MemSize::S32 => MemSize::U32,
        other => other,
    };
    let ns1 = norm(s1);
    let ns2 = norm(s2);
    if ns1 != ns2 || b1 != b2 {
        return None;
    }
    // Wave 115: Cascading aligned zero-store struct-zeroing coalescing!
    // Coalesce adjacent `wzr`/`xzr` stores (`2× U8 -> U16`, `2× U16 -> U32`, `2× U32 -> U64`) into a single wider
    // aligned zero-store, which `pair_adjacent_ldp_stp` recursively re-pairs all the way up to 16B `stp xzr, xzr`!
    if r1 == PHYS_XZR && r2 == PHYS_XZR {
        let (lo, hi) = if o1 <= o2 { (o1, o2) } else { (o2, o1) };
        let widened = match ns1 {
            MemSize::U8 if hi == lo.saturating_add(1) && (lo & 1) == 0 => Some(MemSize::U16),
            MemSize::U16 if hi == lo.saturating_add(2) && (lo & 3) == 0 => Some(MemSize::U32),
            MemSize::U32 if hi == lo.saturating_add(4) && (lo & 7) == 0 => Some(MemSize::U64),
            _ => None,
        };
        if let Some(wsz) = widened
            && !mem_imm_needs_scratch(wsz, lo)
        {
            return Some(MInst::StrImm { src: PHYS_XZR, size: wsz, base: b1, off: lo });
        }
    }
    if pair_ok(ns1, o1, o2) {
        Some(MInst::StpImm { src1: r1, src2: r2, size: ns1, base: b1, off: o1 })
    } else if pair_ok(ns1, o2, o1) {
        Some(MInst::StpImm { src1: r2, src2: r1, size: ns1, base: b1, off: o2 })
    } else {
        None
    }
}

/// Returns `true` if `inst` is a stack-local load/store guaranteed disjoint from any non-SP pointer register `other`
/// (spill slot, non-address-taken stack slot, unmodified entry-param pointer, OR a block-local `SlotAddr` slot
/// before any call/escaping store whose derived registers do not include `other`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn sp_mem_disjoint_from_ptr(
    inst: &MInst,
    other_base: VReg,
    slot_addr_taken: &[bool],
    slot_only_block: &[Option<usize>],
    bi: usize,
    entry_param_regs: u32,
    escaped_slot_regs: u32,
    any_escape: bool,
) -> bool {
    if other_base == PHYS_SP {
        return false;
    }
    if other_base.is_phys() && other_base.phys_num() < 31 && (entry_param_regs & (1u32 << other_base.phys_num())) != 0 {
        return true;
    }
    match *inst {
        MInst::LdrSpill { .. } | MInst::StrSpill { .. } => true,
        MInst::LdrSlot { slot, .. } | MInst::StrSlot { slot, .. } => {
            let si = slot.index();
            if !slot_addr_taken.get(si).copied().unwrap_or(true) {
                return true;
            }
            !any_escape
                && slot_only_block.get(si).copied().flatten() == Some(bi)
                && other_base.is_phys()
                && other_base.phys_num() < 31
                && (escaped_slot_regs & (1u32 << other_base.phys_num())) == 0
        }
        _ => false,
    }
}

/// Attempts to pair 4 interleaved copy instructions `ldr d1, [b_src, o1]; str d1, [b_dst, do1];
/// ldr d2, [b_src, o2]; str d2, [b_dst, do2]` (including when `d1 == d2` via dedicated scratch `x15`, preserving
/// `d1`'s final value `[b_src, o2]`, and when copying between `[sp]` and a provably disjoint `b_dst`!).
#[allow(clippy::too_many_arguments)]
fn try_pair_interleaved_copy(
    i0: &MInst,
    i1: &MInst,
    i2: &MInst,
    i3: &MInst,
    slot_offs: &[u32],
    slot_addr_taken: &[bool],
    slot_only_block: &[Option<usize>],
    bi: usize,
    entry_param_regs: u32,
    escaped_slot_regs: u32,
    any_escape: bool,
) -> Option<(MInst, MInst)> {
    let (d1, s1, b_src, o1) = as_pairable_ldr(i0, slot_offs)?;
    let (r1, ss1, b_dst, do1) = as_pairable_str(i1, slot_offs)?;
    let (d2, s2, b_src2, o2) = as_pairable_ldr(i2, slot_offs)?;
    let (r2, ss2, b_dst2, do2) = as_pairable_str(i3, slot_offs)?;
    if s1 != ss1 || s1 != s2 || s1 != ss2 || b_src != b_src2 || b_dst != b_dst2 || d1 != r1 || d2 != r2 {
        return None;
    }
    let stride = mem_size_bytes(s1);
    let same_dir = o2 == o1 + stride && do2 == do1 + stride;
    let rev_dir = o1 == o2 + stride && do1 == do2 + stride;
    if !same_dir && !rev_dir {
        return None;
    }
    let s_lo = o1.min(o2);
    let d_lo = do1.min(do2);
    if !ldp_off_ok(s1, s_lo) || !ldp_off_ok(s1, d_lo) {
        return None;
    }
    // Disjointness proof: either same base with non-overlapping 2*stride spans, OR one side is SP-local disjoint from the other!
    let disjoint = if b_src == b_dst {
        let span = stride * 2;
        s_lo + span <= d_lo || d_lo + span <= s_lo
    } else if b_src == PHYS_SP {
        sp_mem_disjoint_from_ptr(i0, b_dst, slot_addr_taken, slot_only_block, bi, entry_param_regs, escaped_slot_regs, any_escape)
            && sp_mem_disjoint_from_ptr(i2, b_dst, slot_addr_taken, slot_only_block, bi, entry_param_regs, escaped_slot_regs, any_escape)
    } else if b_dst == PHYS_SP {
        sp_mem_disjoint_from_ptr(i1, b_src, slot_addr_taken, slot_only_block, bi, entry_param_regs, escaped_slot_regs, any_escape)
            && sp_mem_disjoint_from_ptr(i3, b_src, slot_addr_taken, slot_only_block, bi, entry_param_regs, escaped_slot_regs, any_escape)
    } else {
        false
    };
    if !disjoint {
        return None;
    }
    if d1 != d2 {
        if d1 == b_src || d1 == b_dst || d2 == b_src || d2 == b_dst {
            return None;
        }
        let (reg1, reg2) = if same_dir { (d1, d2) } else { (d2, d1) };
        return Some((
            MInst::LdpImm { dst1: reg1, dst2: reg2, size: s1, base: b_src, off: s_lo },
            MInst::StpImm { src1: reg1, src2: reg2, size: s1, base: b_dst, off: d_lo },
        ));
    }
    // Same-register copy (`ldr x9, [sp, #0x70]; str x9, [x20]; ldr x9, [sp, #0x78]; str x9, [x20, #8]`):
    // use dedicated unallocated scratch `x15` for the first word so `d1` STILL ends holding the second word `[b_src, o2]`!
    if s1.class() != RegClass::Gpr {
        return None;
    }
    let scratch = VReg::phys(15);
    if d1 == b_src || d1 == b_dst || d1 == scratch || b_src == scratch || b_dst == scratch {
        return None;
    }
    let (reg1, reg2) = if same_dir { (scratch, d1) } else { (d1, scratch) };
    Some((
        MInst::LdpImm { dst1: reg1, dst2: reg2, size: s1, base: b_src, off: s_lo },
        MInst::StpImm { src1: reg1, src2: reg2, size: s1, base: b_dst, off: d_lo },
    ))
}

/// True if `mid` is a pure address/imm instruction (`SlotAddr`/`MovImm`/`AddSubImm`) that neither reads nor
/// writes any GPR used or defined by the interleaved copy `(b_src, b_dst, d1, d2)` (plus `x15` when `d1 == d2`).
#[inline]
fn pure_addr_indep_of_copy(mid: &MInst, i0: &MInst, i2: &MInst, slot_offs: &[u32]) -> bool {
    if !matches!(mid, MInst::SlotAddr { .. } | MInst::MovImm { .. } | MInst::AddSubImm { .. }) {
        return false;
    }
    let (Some((d1, s1, b_src, _)), Some((d2, _, _, _))) = (as_pairable_ldr(i0, slot_offs), as_pairable_ldr(i2, slot_offs))
    else {
        return false;
    };
    let mut forbid = 0u32;
    for r in [b_src] {
        if r.is_phys() && r.phys_num() < 31 {
            forbid |= 1u32 << r.phys_num();
        }
    }
    if s1.class() == RegClass::Gpr {
        for r in [d1, d2] {
            if r.is_phys() && r.phys_num() < 31 {
                forbid |= 1u32 << r.phys_num();
            }
        }
        if d1 == d2 {
            forbid |= 1u32 << 15;
        }
    }
    let mut clash = false;
    for_each_phys_def(mid, |r, is_gpr| {
        if is_gpr && r < 31 && (forbid & (1u32 << r)) != 0 {
            clash = true;
        }
    });
    for_each_gpr_use(mid, |r| {
        if r < 31 && (forbid & (1u32 << r)) != 0 {
            clash = true;
        }
    });
    !clash
}

#[allow(clippy::too_many_arguments)]
fn pair_adjacent_ldp_stp(
    insts: &mut Vec<MInst>,
    slot_offs: &[u32],
    slot_addr_taken: &[bool],
    slot_only_block: &[Option<usize>],
    bi: usize,
    entry_param_regs: u32,
    is_entry_bb: bool,
) {
    if insts.len() < 2 {
        return;
    }
    let advance_state = |entry_mask: &mut u32, esc_mask: &mut u32, any_esc: &mut bool, inst: &MInst| {
        if is_entry_bb {
            match *inst {
                MInst::Call { clobber_gpr, .. } => *entry_mask &= !clobber_gpr,
                MInst::TlsAddr { dst, .. } => {
                    *entry_mask &= !0x0003_0003;
                    if dst.is_phys() && dst.phys_num() < 29 {
                        *entry_mask &= !(1u32 << dst.phys_num());
                    }
                }
                MInst::ParCopy(_) => *entry_mask = 0,
                MInst::Mov { dst, src, class: RegClass::Gpr }
                    if dst.is_phys() && dst.phys_num() < 29 && src.is_phys() && src.phys_num() < 29 =>
                {
                    let dbit = 1u32 << dst.phys_num();
                    let sbit = 1u32 << src.phys_num();
                    if (*entry_mask & sbit) != 0 {
                        *entry_mask |= dbit;
                    } else {
                        *entry_mask &= !dbit;
                    }
                }
                _ => {
                    for_each_phys_def(inst, |r, is_gpr| {
                        if is_gpr && r < 29 {
                            *entry_mask &= !(1u32 << r);
                        }
                    });
                }
            }
        }
        if !*any_esc {
            match *inst {
                MInst::Call { .. } | MInst::TlsAddr { .. } | MInst::ParCopy(_) => {
                    *any_esc = true;
                }
                MInst::SlotAddr { dst, .. } if dst.is_phys() && dst.phys_num() < 31 => {
                    *esc_mask |= 1u32 << dst.phys_num();
                }
                MInst::StrImm { src, .. }
                | MInst::StrSlot { src, .. }
                | MInst::StrSpill { src, .. }
                | MInst::StrReg { src, .. }
                | MInst::StrPost { src, .. }
                | MInst::StoreStackArg { src, .. }
                | MInst::AtomicStore { val: src, .. }
                | MInst::AtomicRmw { val: src, .. } => {
                    if src.is_phys() && src.phys_num() < 31 && (*esc_mask & (1u32 << src.phys_num())) != 0 {
                        *any_esc = true;
                    }
                }
                MInst::StpImm { src1, src2, .. } | MInst::StpPost { src1, src2, .. } => {
                    for s in [src1, src2] {
                        if s.is_phys() && s.phys_num() < 31 && (*esc_mask & (1u32 << s.phys_num())) != 0 {
                            *any_esc = true;
                        }
                    }
                }
                MInst::AtomicCas { desired, .. } => {
                    if desired.is_phys() && desired.phys_num() < 31 && (*esc_mask & (1u32 << desired.phys_num())) != 0 {
                        *any_esc = true;
                    }
                }
                _ => {
                    let mut reads_esc = false;
                    for_each_gpr_use(inst, |r| {
                        if r < 31 && (*esc_mask & (1u32 << r)) != 0 {
                            reads_esc = true;
                        }
                    });
                    for_each_phys_def(inst, |r, is_gpr| {
                        if is_gpr && r < 31 {
                            if reads_esc {
                                *esc_mask |= 1u32 << r;
                            } else {
                                *esc_mask &= !(1u32 << r);
                            }
                        }
                    });
                }
            }
        }
    };
    let init_entry = if is_entry_bb { entry_param_regs | 0xFF } else { entry_param_regs };
    let mut cur_entry = init_entry;
    let mut esc_mask = 0u32;
    let mut any_esc = false;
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
            && try_pair_interleaved_copy(
                &insts[i],
                &insts[i + 1],
                &insts[i + 2],
                &insts[i + 3],
                slot_offs,
                slot_addr_taken,
                slot_only_block,
                bi,
                cur_entry,
                esc_mask,
                any_esc,
            )
            .is_some()
        {
            any = true;
            break;
        }
        // Gap-1 or Gap-2 pure address insts between `ldr d1` and `str d1` (`intern_ty` 32B copy!).
        for gap in 1..=2usize {
            if i + 3 + gap < insts.len()
                && try_pair_interleaved_copy(
                    &insts[i],
                    &insts[i + 1 + gap],
                    &insts[i + 2 + gap],
                    &insts[i + 3 + gap],
                    slot_offs,
                    slot_addr_taken,
                    slot_only_block,
                    bi,
                    cur_entry,
                    esc_mask,
                    any_esc,
                )
                .is_some()
                && insts[i + 1..i + 1 + gap]
                    .iter()
                    .all(|m| pure_addr_indep_of_copy(m, &insts[i], &insts[i + 2 + gap], slot_offs))
            {
                any = true;
                break;
            }
        }
        if any {
            break;
        }
        for gap in 1..=4usize {
            if i + 1 + gap < insts.len() {
                if let Some((_, s1, b1, _)) = as_pairable_ldr(&insts[i], slot_offs)
                    && let Some((d2, _, _, _)) = as_pairable_ldr(&insts[i + 1 + gap], slot_offs)
                    && try_pair_ldr(&insts[i], &insts[i + 1 + gap], slot_offs).is_some()
                    && insts[i + 1..i + 1 + gap].iter().all(|m| mid_allows_hoist_ldr(m, b1, d2, s1, slot_offs))
                {
                    any = true;
                    break;
                }
                if let Some((r1, s1, b1, o1)) = as_pairable_str(&insts[i], slot_offs)
                    && let Some((r2, _, b2, o2)) = as_pairable_str(&insts[i + 1 + gap], slot_offs)
                    && try_pair_str(&insts[i], &insts[i + 1 + gap], slot_offs).is_some()
                    && (insts[i + 1..i + 1 + gap].iter().all(|m| mid_allows_sink_str(m, b1, r1, o1, s1, slot_offs))
                        || insts[i + 1..i + 1 + gap].iter().all(|m| mid_allows_hoist_str(m, b2, r2, o2, s1, slot_offs)))
                {
                    any = true;
                    break;
                }
            }
        }
        if any {
            break;
        }
        advance_state(&mut cur_entry, &mut esc_mask, &mut any_esc, &insts[i]);
        i += 1;
    }
    if !any {
        return;
    }
    let old = std::mem::take(insts);
    let mut fused: Vec<MInst> = Vec::with_capacity(old.len());
    cur_entry = init_entry;
    esc_mask = 0;
    any_esc = false;
    let mut i = 0;
    let mut need_repass = false;
    while i < old.len() {
        if i + 1 < old.len() {
            if let Some(ldp) = try_pair_ldr(&old[i], &old[i + 1], slot_offs) {
                advance_state(&mut cur_entry, &mut esc_mask, &mut any_esc, &old[i]);
                advance_state(&mut cur_entry, &mut esc_mask, &mut any_esc, &old[i + 1]);
                fused.push(ldp);
                i += 2;
                continue;
            }
            if let Some(stp) = try_pair_str(&old[i], &old[i + 1], slot_offs) {
                if matches!(stp, MInst::StrImm { .. }) {
                    need_repass = true;
                }
                advance_state(&mut cur_entry, &mut esc_mask, &mut any_esc, &old[i]);
                advance_state(&mut cur_entry, &mut esc_mask, &mut any_esc, &old[i + 1]);
                fused.push(stp);
                i += 2;
                continue;
            }
        }
        if i + 3 < old.len()
            && let Some((ldp, stp)) = try_pair_interleaved_copy(
                &old[i],
                &old[i + 1],
                &old[i + 2],
                &old[i + 3],
                slot_offs,
                slot_addr_taken,
                slot_only_block,
                bi,
                cur_entry,
                esc_mask,
                any_esc,
            )
        {
            for inst in &old[i..i + 4] {
                advance_state(&mut cur_entry, &mut esc_mask, &mut any_esc, inst);
            }
            fused.push(ldp);
            fused.push(stp);
            i += 4;
            continue;
        }
        let mut matched_gap = false;
        for gap in 1..=2usize {
            if i + 3 + gap < old.len()
                && let Some((ldp, stp)) = try_pair_interleaved_copy(
                    &old[i],
                    &old[i + 1 + gap],
                    &old[i + 2 + gap],
                    &old[i + 3 + gap],
                    slot_offs,
                    slot_addr_taken,
                    slot_only_block,
                    bi,
                    cur_entry,
                    esc_mask,
                    any_esc,
                )
                && old[i + 1..i + 1 + gap]
                    .iter()
                    .all(|m| pure_addr_indep_of_copy(m, &old[i], &old[i + 2 + gap], slot_offs))
            {
                for inst in &old[i..i + 4 + gap] {
                    advance_state(&mut cur_entry, &mut esc_mask, &mut any_esc, inst);
                }
                fused.push(ldp);
                fused.push(stp);
                for m in &old[i + 1..i + 1 + gap] {
                    fused.push(m.clone());
                }
                i += 4 + gap;
                matched_gap = true;
                break;
            }
        }
        if matched_gap {
            continue;
        }
        let mut matched_pair_gap = false;
        for gap in 1..=4usize {
            if i + 1 + gap < old.len() {
                if let Some((_, s1, b1, _)) = as_pairable_ldr(&old[i], slot_offs)
                    && let Some((d2, _, _, _)) = as_pairable_ldr(&old[i + 1 + gap], slot_offs)
                    && let Some(ldp) = try_pair_ldr(&old[i], &old[i + 1 + gap], slot_offs)
                    && old[i + 1..i + 1 + gap].iter().all(|m| mid_allows_hoist_ldr(m, b1, d2, s1, slot_offs))
                {
                    for inst in &old[i..i + 2 + gap] {
                        advance_state(&mut cur_entry, &mut esc_mask, &mut any_esc, inst);
                    }
                    fused.push(ldp);
                    for m in &old[i + 1..i + 1 + gap] {
                        fused.push(m.clone());
                    }
                    i += 2 + gap;
                    matched_pair_gap = true;
                    break;
                }
                if let Some((r1, s1, b1, o1)) = as_pairable_str(&old[i], slot_offs)
                    && let Some((r2, _, b2, o2)) = as_pairable_str(&old[i + 1 + gap], slot_offs)
                    && let Some(stp) = try_pair_str(&old[i], &old[i + 1 + gap], slot_offs)
                {
                    if old[i + 1..i + 1 + gap].iter().all(|m| mid_allows_sink_str(m, b1, r1, o1, s1, slot_offs)) {
                        for inst in &old[i..i + 2 + gap] {
                            advance_state(&mut cur_entry, &mut esc_mask, &mut any_esc, inst);
                        }
                        for m in &old[i + 1..i + 1 + gap] {
                            fused.push(m.clone());
                        }
                        fused.push(stp);
                        i += 2 + gap;
                        matched_pair_gap = true;
                        break;
                    }
                    if old[i + 1..i + 1 + gap].iter().all(|m| mid_allows_hoist_str(m, b2, r2, o2, s1, slot_offs)) {
                        for inst in &old[i..i + 2 + gap] {
                            advance_state(&mut cur_entry, &mut esc_mask, &mut any_esc, inst);
                        }
                        fused.push(stp);
                        for m in &old[i + 1..i + 1 + gap] {
                            fused.push(m.clone());
                        }
                        i += 2 + gap;
                        matched_pair_gap = true;
                        break;
                    }
                }
            }
        }
        if matched_pair_gap {
            need_repass = true;
            continue;
        }
        advance_state(&mut cur_entry, &mut esc_mask, &mut any_esc, &old[i]);
        fused.push(old[i].clone());
        i += 1;
    }
    let shrank = fused.len() < old.len();
    *insts = fused;
    // Re-run whenever a gap hoist/sink or zero-store widening shrank `insts`, catching newly-adjacent sibling pairs
    // (e.g. interleaved two-struct reads `ldr a.0; ldr b.0; ldr a.1; ldr b.1` -> `ldp a; ldp b`, and cascading
    // `16× strb wzr -> 8× strh -> 4× str wzr -> 2× str xzr -> 1× stp xzr, xzr`!).
    if need_repass && shrank {
        pair_adjacent_ldp_stp(insts, slot_offs, slot_addr_taken, slot_only_block, bi, entry_param_regs, is_entry_bb);
    }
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
const fn prefetch_clobbers_scratch(off: i32) -> bool {
    off < -256 || off > 32767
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
        MInst::Prefetch { off, .. } => prefetch_clobbers_scratch(off),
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
                MInst::LogicImm { dst, is64: s64, op: AluOp::And, lhs, .. } => {
                    dst == reg && s64 == is64 && lhs.is_phys()
                }
                MInst::AluShift { dst, is64: s64, op: AluOp::And | AluOp::Bic, lhs, rhs, .. } => {
                    dst == reg && s64 == is64 && lhs.is_phys() && rhs.is_phys()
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
            MInst::AddSubImm { lhs, .. } | MInst::LogicImm { lhs, .. } => {
                (if lhs.phys_num() < 31 { Some(lhs.phys_num()) } else { None }, None)
            }
            MInst::AluShift { lhs, rhs, .. } => (
                if lhs.phys_num() < 31 { Some(lhs.phys_num()) } else { None },
                if rhs.phys_num() < 31 { Some(rhs.phys_num()) } else { None },
            ),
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

        // Sink `i_sub` directly to `i_br - 1` and fuse `(sub/add/and/bic, cbz/cbnz)` -> `(subs/adds/ands/bics, b.eq/b.ne)`!
        blk.insts[i_sub..i_br].rotate_left(1);
        let fused_setter = match blk.insts[i_br - 1] {
            MInst::AddSubImm { dst, is64, is_sub, lhs, imm12, shift12 } => {
                MInst::AddSubImmFlags { dst, is64, is_sub, lhs, imm12, shift12 }
            }
            MInst::LogicImm { dst, is64, op: AluOp::And, lhs, enc } => {
                MInst::AndsImm { dst, is64, lhs, enc }
            }
            MInst::AluShift { dst, is64, op: op @ (AluOp::Add | AluOp::Sub), lhs, rhs, .. } => {
                MInst::AddSubFlags { dst, is64, is_sub: op == AluOp::Sub, lhs, rhs }
            }
            MInst::AluShift { dst, is64, op: op @ (AluOp::And | AluOp::Bic), lhs, rhs, shift, amt } => {
                MInst::AndsReg { dst, is64, is_bic: op == AluOp::Bic, lhs, rhs, shift, amt }
            }
            _ => unreachable!(),
        };
        blk.insts[i_br - 1] = fused_setter;
        blk.insts[i_br] = MInst::BCond { cond: if nonzero { Cond::Ne } else { Cond::Eq }, target };
    }
}

/// Fuses `LdpImm { dst1, dst2, size, base, off: 0 }` + trailing `AddSubImm { dst: base, is64: true, is_sub: false, lhs: base, imm12: inc }`
/// Fuses `LdpImm`/`LdrImm`/`StrImm(base, #0) ... AddSubImm(base, base, ±#inc)` into single ARM64 post-index
/// `LdpPost`/`LdrPost`/`StpPost`/`StrPost` (`ldp`/`ldr`/`stp`/`str [base], #inc`), sliding post-index loads/stores
/// AFTER immediately following independent/non-overlapping `[base, #off]` accesses so all issue in parallel on cycle 0
/// with ZERO RAW address dependency on `base`!
fn fuse_post_index_ldp(mf: &mut MFunc, slot_offs: &[u32]) {
    #[derive(Clone, Copy)]
    enum PostCand {
        Ldp(usize),
        Ldr(usize),
        Stp(usize),
        Str(usize),
    }
    for blk in &mut mf.blocks {
        if blk.insts.len() < 2 {
            continue;
        }
        let mut any_nop = false;
        let len = blk.insts.len();
        for i_add in 1..len {
            let MInst::AddSubImm { dst: base, is64: true, is_sub, lhs, imm12, shift12: false } = blk.insts[i_add]
            else {
                continue;
            };
            if base != lhs || !base.is_phys() || base.phys_num() >= 31 || imm12 == 0 {
                continue;
            }
            let base_num = base.phys_num();
            let inc = if is_sub { -(imm12 as i32) } else { imm12 as i32 };
            let simm9_ok = (-256..=255).contains(&inc);

            let mut found: Option<PostCand> = None;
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
                        | MInst::LdrPost { .. }
                        | MInst::StrPost { .. }
                        | MInst::StpPost { .. }
                ) {
                    break;
                }
                if let MInst::LdpImm { dst1, dst2, size, base: b, off: 0 } = *inst
                    && b == base
                    && ldp_off_ok(size, inc)
                    && dst1 != dst2
                    && (size.class() != RegClass::Gpr || (dst1 != base && dst2 != base))
                {
                    found = Some(PostCand::Ldp(j));
                    break;
                }
                if let MInst::StpImm { src1, src2, size, base: b, off: 0 } = *inst
                    && b == base
                    && ldp_off_ok(size, inc)
                    && (size.class() != RegClass::Gpr || (src1 != base && src2 != base))
                {
                    found = Some(PostCand::Stp(j));
                    break;
                }
                if simm9_ok
                    && let MInst::LdrImm { dst, size, base: b, off: 0 } = *inst
                    && b == base
                    && (size.class() != RegClass::Gpr || dst != base)
                {
                    found = Some(PostCand::Ldr(j));
                    break;
                }
                if simm9_ok
                    && let MInst::StrImm { src, size, base: b, off: 0 } = *inst
                    && b == base
                    && (size.class() != RegClass::Gpr || src != base)
                {
                    found = Some(PostCand::Str(j));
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

            let adjust_after = |insts: &mut [MInst]| {
                for inst in insts {
                    match inst {
                        MInst::LdpImm { base: b2, off, .. } if *b2 == base => *off -= inc,
                        MInst::StpImm { base: b2, off, .. } if *b2 == base => *off -= inc,
                        MInst::LdrImm { base: b2, off, .. } if *b2 == base => *off -= inc,
                        MInst::StrImm { base: b2, off, .. } if *b2 == base => *off -= inc,
                        _ => {}
                    }
                }
            };

            match found {
                Some(PostCand::Ldp(i_ldp)) => {
                    if let MInst::LdpImm { dst1, dst2, size, base, off: 0 } = blk.insts[i_ldp] {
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
                        adjust_after(&mut blk.insts[(cur_ldp + 1)..i_add]);
                        blk.insts[i_add] = MInst::Nop;
                        any_nop = true;
                    }
                }
                Some(PostCand::Ldr(i_ldr)) => {
                    if let MInst::LdrImm { dst, size, base, off: 0 } = blk.insts[i_ldr] {
                        let ldr_is_gpr = size.class() == RegClass::Gpr;
                        let mut cur_ldr = i_ldr;
                        while cur_ldr + 1 < i_add {
                            let can_swap = match blk.insts[cur_ldr + 1] {
                                MInst::LdpImm { dst1: o1, dst2: o2, size: osz, base: ob, .. } if ob == base => {
                                    let o_is_gpr = osz.class() == RegClass::Gpr;
                                    let no_base_clobber = !o_is_gpr || (o1 != base && o2 != base);
                                    let no_dst_overlap = o_is_gpr != ldr_is_gpr || (o1 != dst && o2 != dst);
                                    no_base_clobber && no_dst_overlap
                                }
                                MInst::LdrImm { dst: o1, size: osz, base: ob, .. } if ob == base => {
                                    let o_is_gpr = osz.class() == RegClass::Gpr;
                                    let no_base_clobber = !o_is_gpr || o1 != base;
                                    let no_dst_overlap = o_is_gpr != ldr_is_gpr || o1 != dst;
                                    no_base_clobber && no_dst_overlap
                                }
                                _ => false,
                            };
                            if !can_swap {
                                break;
                            }
                            blk.insts.swap(cur_ldr, cur_ldr + 1);
                            cur_ldr += 1;
                        }
                        blk.insts[cur_ldr] = MInst::LdrPost { dst, size, base, inc };
                        adjust_after(&mut blk.insts[(cur_ldr + 1)..i_add]);
                        blk.insts[i_add] = MInst::Nop;
                        any_nop = true;
                    }
                }
                Some(PostCand::Stp(i_stp)) => {
                    if let MInst::StpImm { src1, src2, size, base, off: 0 } = blk.insts[i_stp] {
                        let len1 = 2 * mem_size_bytes(size);
                        let mut cur_stp = i_stp;
                        while cur_stp + 1 < i_add {
                            let can_swap = match blk.insts[cur_stp + 1] {
                                MInst::StpImm { size: osz, base: ob, off: o2, .. } if ob == base => {
                                    let len2 = 2 * mem_size_bytes(osz);
                                    o2 >= len1 || o2.saturating_add(len2) <= 0
                                }
                                MInst::StrImm { size: osz, base: ob, off: o2, .. } if ob == base => {
                                    let len2 = mem_size_bytes(osz);
                                    o2 >= len1 || o2.saturating_add(len2) <= 0
                                }
                                _ => false,
                            };
                            if !can_swap {
                                break;
                            }
                            blk.insts.swap(cur_stp, cur_stp + 1);
                            cur_stp += 1;
                        }
                        blk.insts[cur_stp] = MInst::StpPost { src1, src2, size, base, inc };
                        adjust_after(&mut blk.insts[(cur_stp + 1)..i_add]);
                        blk.insts[i_add] = MInst::Nop;
                        any_nop = true;
                    }
                }
                Some(PostCand::Str(i_str)) => {
                    if let MInst::StrImm { src, size, base, off: 0 } = blk.insts[i_str] {
                        let len1 = mem_size_bytes(size);
                        let mut cur_str = i_str;
                        while cur_str + 1 < i_add {
                            let can_swap = match blk.insts[cur_str + 1] {
                                MInst::StpImm { size: osz, base: ob, off: o2, .. } if ob == base => {
                                    let len2 = 2 * mem_size_bytes(osz);
                                    o2 >= len1 || o2.saturating_add(len2) <= 0
                                }
                                MInst::StrImm { size: osz, base: ob, off: o2, .. } if ob == base => {
                                    let len2 = mem_size_bytes(osz);
                                    o2 >= len1 || o2.saturating_add(len2) <= 0
                                }
                                _ => false,
                            };
                            if !can_swap {
                                break;
                            }
                            blk.insts.swap(cur_str, cur_str + 1);
                            cur_str += 1;
                        }
                        blk.insts[cur_str] = MInst::StrPost { src, size, base, inc };
                        adjust_after(&mut blk.insts[(cur_str + 1)..i_add]);
                        blk.insts[i_add] = MInst::Nop;
                        any_nop = true;
                    }
                }
                None => {}
            }
        }
        if any_nop {
            blk.insts.retain(|i| !matches!(i, MInst::Nop));
        }
    }
}

/// Wave 118b (`#2937 §2`): Post-index & same-register `ldp`/`stp` pairing!
///
/// Runs right after `fuse_post_index_ldp` (Pass 6b):
/// 1) `LdrPost(d1, size, base, inc) + [0..=6 safe insts] + LdrImm(d2, size, base, stride - inc)`
///    -> `LdpPost(d1, d2_eff, size, base, inc)` (handling BOTH `d1 != d2` for GPR/FPR/Vec AND `d1 == d2` for
///    FPR/Vec via a provably dead caller-saved register `alt` in `v16..=v28`/`v0..=v7` + `Mov { dst: d2, src: alt }`,
///    which `eliminate_redundant_vec_fpr_movs_a64` immediately copy-propagates and eliminates!).
/// 2) `LdrImm(d1, size, base, off1) + [0..=6 safe insts] + LdrImm(d2, size, base, off2)` with `d1 == d2`
///    (FPR/Vec) and `|off2 - off1| == stride` -> `LdpImm` + `Mov` (catches Pairs 1..3 of 4× unrolled loops
///    when `regalloc` reuses the same vector reg across each 32-byte struct!).
/// 3) `StrPost(s1, size, base, inc) + [0..=6 safe insts] + StrImm(s2, size, base, stride - inc)`
///    -> `StpPost(s1, s2, size, base, inc)`!
///
/// Returns `true` iff at least one FPR/Vec `Mov` was emitted (triggering `eliminate_redundant_vec_fpr_movs_a64`).
fn fuse_post_and_samereg_ldp_a64(mf: &mut MFunc, slot_offs: &[u32]) -> bool {
    let mut has_post = false;
    let mut has_multi_fpr_ldr = false;
    for blk in &mf.blocks {
        let mut fpr_ldrs = 0u32;
        for inst in &blk.insts {
            match *inst {
                MInst::LdrPost { size, .. } | MInst::StrPost { size, .. } => {
                    has_post = true;
                    if size.class() != RegClass::Gpr {
                        fpr_ldrs += 1;
                    }
                }
                MInst::LdrImm { size, .. } if size.class() != RegClass::Gpr => {
                    fpr_ldrs += 1;
                }
                _ => {}
            }
        }
        if fpr_ldrs >= 2 {
            has_multi_fpr_ldr = true;
        }
    }
    if !has_post && !has_multi_fpr_ldr {
        return false;
    }

    let live_in_fpr = if has_multi_fpr_ldr { Some(compute_live_in_fpr_a64(mf)) } else { None };
    let nb = mf.blocks.len();
    let mut emitted_fpr_mov = false;

    let mid_ok_for_hoist_ldr = |mid: &MInst, base: VReg| -> bool {
        if matches!(mid, MInst::Nop | MInst::LdrSpill { .. } | MInst::LdrSlot { .. })
            || is_pure_reg_inst_for_pair(mid)
        {
            return true;
        }
        matches!(mid, MInst::LdrImm { base: mb, .. } | MInst::LdpImm { base: mb, .. } if *mb == base)
    };

    let mid_writes_base = |mid: &MInst, base_num: u8| -> bool {
        if base_num >= 31 {
            return false;
        }
        let mut w = false;
        for_each_phys_def(mid, |r, is_gpr| {
            if is_gpr && r == base_num {
                w = true;
            }
        });
        w || ((15..=17).contains(&base_num) && inst_clobbers_scratch_gpr(mid, slot_offs))
    };

    let mid_touches_reg = |mid: &MInst, r_num: u8, is_gpr_reg: bool| -> bool {
        let mut t = false;
        for_each_phys_def(mid, |r, is_gpr| {
            if is_gpr == is_gpr_reg && r == r_num {
                t = true;
            }
        });
        if is_gpr_reg {
            for_each_gpr_use(mid, |r| {
                if r == r_num {
                    t = true;
                }
            });
            t || ((15..=17).contains(&r_num) && inst_clobbers_scratch_gpr(mid, slot_offs))
        } else {
            for_each_fpr_use_a64(mid, |r, _| {
                if r == r_num {
                    t = true;
                }
            });
            t || ((29..=31).contains(&r_num) && inst_clobbers_scratch_fpr(mid))
        }
    };

    let compute_live_fpr_after = |insts: &[MInst], j: usize, bi: usize, live_in: &[u32]| -> u32 {
        let get_live = |t: u32| -> u32 { live_in.get(t as usize).copied().unwrap_or(0xFFFF_FFFF) };
        let mut live = match insts.iter().rev().find(|x| !matches!(x, MInst::Nop)) {
            Some(MInst::Ret { .. } | MInst::TailCall { .. } | MInst::Jump(_) | MInst::Trap) => 0,
            _ => live_in.get(bi + 1).copied().unwrap_or(0xFFFF_FFFF),
        };
        for k in ((j + 1)..insts.len()).rev() {
            let inst = &insts[k];
            match *inst {
                MInst::Nop | MInst::TlsAddr { .. } => continue,
                MInst::ParCopy(_) => {
                    live = 0xFFFF_FFFF;
                    continue;
                }
                MInst::Ret { ret_fpr_mask, .. } => {
                    live = ret_fpr_mask as u32;
                    continue;
                }
                MInst::TailCall { arg_fpr_mask, .. } => {
                    live = arg_fpr_mask as u32;
                    continue;
                }
                MInst::Trap => {
                    live = 0;
                    continue;
                }
                MInst::Jump(t) => {
                    live = get_live(t);
                    continue;
                }
                MInst::BCond { target, .. } | MInst::Cbz { target, .. } | MInst::Tbz { target, .. } => {
                    live |= get_live(target);
                    continue;
                }
                MInst::Call { arg_fpr_mask, ret_fpr_mask, clobber_fpr, lpad, .. } => {
                    let lp_live = lpad.map_or(0, |lp| get_live(lp) & 0x0000_FF00);
                    let kill = clobber_fpr | (ret_fpr_mask as u32);
                    live = (live & !kill) | lp_live | (arg_fpr_mask as u32);
                    continue;
                }
                _ => {}
            }
            for_each_phys_def(inst, |r, is_gpr| {
                if !is_gpr && r < 32 {
                    live &= !(1u32 << r);
                }
            });
            if inst_clobbers_scratch_fpr(inst) {
                live &= !crate::isel::SCRATCH_FPR_MASK;
            }
            for_each_fpr_use_a64(inst, |r, _| {
                if r < 32 {
                    live |= 1u32 << r;
                }
            });
        }
        live
    };

    for bi in 0..nb {
        let insts = &mut mf.blocks[bi].insts;
        let len = insts.len();
        if len < 2 {
            continue;
        }
        let mut any_nop = false;
        for i in 0..(len - 1) {
            let max_j = (i + 7).min(len - 1);
            match insts[i] {
                // Case 1: `LdrPost(d1, size, base, inc) + [0..=6 safe insts] + LdrImm(d2, size, base, stride - inc)`
                //         -> `LdpPost(d1, d2_eff, size, base, inc)` (both `d1 != d2` AND FPR/Vec `d1 == d2`!).
                MInst::LdrPost { dst: d1, size, base, inc }
                    if inc != 0
                        && ldp_off_ok(size, inc)
                        && d1.is_phys()
                        && base.is_phys()
                        && base.phys_num() < 31
                        && (size.class() != RegClass::Gpr || (d1 != base && d1.phys_num() < 31)) =>
                {
                    let is_gpr = size.class() == RegClass::Gpr;
                    let base_num = base.phys_num();
                    let stride = mem_size_bytes(size);
                    let want_off = stride - inc;
                    let mut touched_fpr_mid = 0u32;
                    for j in (i + 1)..=max_j {
                        if let MInst::LdrImm { dst: d2, size: s2, base: b2, off } = insts[j]
                            && s2 == size
                            && b2 == base
                            && off == want_off
                            && d2.is_phys()
                            && (!is_gpr || (d2 != base && d2.phys_num() < 31))
                        {
                            if d1 != d2 {
                                let d2_num = d2.phys_num();
                                let d2_clean =
                                    insts[(i + 1)..j].iter().all(|m| !mid_touches_reg(m, d2_num, is_gpr));
                                if d2_clean {
                                    insts[i] = MInst::LdpPost { dst1: d1, dst2: d2, size, base, inc };
                                    insts[j] = MInst::Nop;
                                    any_nop = true;
                                    break;
                                }
                            } else if !is_gpr
                                && d1.phys_num() < 32
                                && let Some(ref live_in) = live_in_fpr
                            {
                                let live_after = compute_live_fpr_after(insts, j, bi, live_in);
                                let forbid = live_after | touched_fpr_mid | (1u32 << d1.phys_num());
                                // Caller-saved non-scratch FPR/Vec regs: `v16..=v28` first, then `v0..=v7`.
                                let avail = 0x1FFF_00FFu32 & !forbid;
                                let pick = if (avail & 0x1FFF_0000) != 0 {
                                    avail & 0x1FFF_0000
                                } else {
                                    avail & 0xFF
                                };
                                if pick != 0 {
                                    let alt = VReg::phys(pick.trailing_zeros() as u8);
                                    let mov_cls =
                                        if size == MemSize::V128 { RegClass::Vec } else { RegClass::Fpr };
                                    insts[i] = MInst::LdpPost { dst1: d1, dst2: alt, size, base, inc };
                                    insts[j] = MInst::Mov { dst: d2, src: alt, class: mov_cls };
                                    emitted_fpr_mov = true;
                                    break;
                                }
                            }
                        }
                        let mid = &insts[j];
                        if !mid_ok_for_hoist_ldr(mid, base) || mid_writes_base(mid, base_num) {
                            break;
                        }
                        if !is_gpr {
                            for_each_phys_def(mid, |r, ig| {
                                if !ig && r < 32 {
                                    touched_fpr_mid |= 1u32 << r;
                                }
                            });
                            for_each_fpr_use_a64(mid, |r, _| {
                                if r < 32 {
                                    touched_fpr_mid |= 1u32 << r;
                                }
                            });
                        }
                    }
                }

                // Case 2: Same-register FPR/Vec `LdrImm(d1, base, off1) + [0..=6 safe insts] + LdrImm(d1, base, off2)`
                //         with `|off2 - off1| == stride` -> `LdpImm(d1, alt, ...)` + `Mov(d1, alt)`!
                MInst::LdrImm { dst: d1, size, base, off: off1 }
                    if size.class() != RegClass::Gpr
                        && matches!(size, MemSize::V128 | MemSize::F64 | MemSize::F32)
                        && d1.is_phys()
                        && d1.phys_num() < 32
                        && base.is_phys()
                        && let Some(ref live_in) = live_in_fpr =>
                {
                    let base_num = base.phys_num();
                    let stride = mem_size_bytes(size) as i64;
                    let mut touched_fpr_mid = 0u32;
                    for j in (i + 1)..=max_j {
                        if let MInst::LdrImm { dst: d2, size: s2, base: b2, off: off2 } = insts[j]
                            && s2 == size
                            && b2 == base
                            && d2 == d1
                        {
                            let diff = (off2 as i64) - (off1 as i64);
                            let lo = off1.min(off2);
                            if (diff == stride || diff == -stride) && ldp_off_ok(size, lo) {
                                let live_after = compute_live_fpr_after(insts, j, bi, live_in);
                                let forbid = live_after | touched_fpr_mid | (1u32 << d1.phys_num());
                                let avail = 0x1FFF_00FFu32 & !forbid;
                                let pick = if (avail & 0x1FFF_0000) != 0 {
                                    avail & 0x1FFF_0000
                                } else {
                                    avail & 0xFF
                                };
                                if pick != 0 {
                                    let alt = VReg::phys(pick.trailing_zeros() as u8);
                                    let (dst1, dst2) = if diff > 0 { (d1, alt) } else { (alt, d1) };
                                    let mov_cls =
                                        if size == MemSize::V128 { RegClass::Vec } else { RegClass::Fpr };
                                    insts[i] = MInst::LdpImm { dst1, dst2, size, base, off: lo };
                                    insts[j] = MInst::Mov { dst: d2, src: alt, class: mov_cls };
                                    emitted_fpr_mov = true;
                                    break;
                                }
                            }
                        }
                        let mid = &insts[j];
                        if !mid_ok_for_hoist_ldr(mid, base) || mid_writes_base(mid, base_num) {
                            break;
                        }
                        for_each_phys_def(mid, |r, ig| {
                            if !ig && r < 32 {
                                touched_fpr_mid |= 1u32 << r;
                            }
                        });
                        for_each_fpr_use_a64(mid, |r, _| {
                            if r < 32 {
                                touched_fpr_mid |= 1u32 << r;
                            }
                        });
                    }
                }

                // Case 3: `StrPost(s1, size, base, inc) + [0..=6 pure insts] + StrImm(s2, size, base, stride - inc)`
                //         -> `StpPost(s1, s2, size, base, inc)`!
                MInst::StrPost { src: s1, size, base, inc }
                    if inc != 0
                        && ldp_off_ok(size, inc)
                        && s1.is_phys()
                        && base.is_phys()
                        && base.phys_num() < 31
                        && (size.class() != RegClass::Gpr || s1 != base) =>
                {
                    let is_gpr = size.class() == RegClass::Gpr;
                    let base_num = base.phys_num();
                    let stride = mem_size_bytes(size);
                    let want_off = stride - inc;
                    for j in (i + 1)..=max_j {
                        if let MInst::StrImm { src: s2, size: sz2, base: b2, off } = insts[j]
                            && sz2 == size
                            && b2 == base
                            && off == want_off
                            && s2.is_phys()
                            && (!is_gpr || s2 != base)
                        {
                            let s2_num = s2.phys_num();
                            let s2_unmodified = (is_gpr && s2_num == 31)
                                || insts[(i + 1)..j].iter().all(|m| {
                                    let mut w = false;
                                    for_each_phys_def(m, |r, ig| {
                                        if ig == is_gpr && r == s2_num {
                                            w = true;
                                        }
                                    });
                                    !w && !(is_gpr
                                        && (15..=17).contains(&s2_num)
                                        && inst_clobbers_scratch_gpr(m, slot_offs))
                                        && !(!is_gpr && (29..=31).contains(&s2_num) && inst_clobbers_scratch_fpr(m))
                                });
                            if s2_unmodified {
                                insts[i] = MInst::StpPost { src1: s1, src2: s2, size, base, inc };
                                insts[j] = MInst::Nop;
                                any_nop = true;
                                break;
                            }
                        }
                        let mid = &insts[j];
                        if !(matches!(mid, MInst::Nop) || is_pure_reg_inst_for_pair(mid))
                            || mid_writes_base(mid, base_num)
                        {
                            break;
                        }
                    }
                }
                _ => {}
            }
        }
        if any_nop {
            insts.retain(|i| !matches!(i, MInst::Nop));
        }
    }

    emitted_fpr_mov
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
            blocks: vec![MBlock::test_new(insts, Vec::new())],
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
            MInst::Ret { ret_gpr_mask: 1 | (1 << 3), ret_fpr_mask: 0 },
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
        // `AluShift(Add, x0, x16==0)` collapsed completely into `CSel { tval: xzr, fval: x0 }` (0 ALU ops!).
        assert!(
            matches!(ins[1], MInst::CSel { tval, fval, .. } if tval == PHYS_XZR && fval == VReg::phys(0)),
            "AluShift+CSel should fold directly to CSel(xzr, x0): {ins:#?}"
        );
        // `AddSubImm.lhs` stayed `x17` (NOT 31/SP!), so `MovImm { dst: x17, val: 0 }` is KEPT!
        assert!(
            matches!(ins[2], MInst::MovImm { dst, val: 0, .. } if dst == VReg::phys(17)),
            "x17 MovImm must remain live for AddSubImm: {ins:#?}"
        );
        assert!(
            matches!(ins[3], MInst::AddSubImm { lhs, .. } if lhs == VReg::phys(17)),
            "AddSubImm.lhs must NEVER fold to SP(31): {ins:#?}"
        );
        // `CmpReg` + `BCond::Eq` fused into `Cbz`!
        assert!(matches!(ins[4], MInst::Cbz { reg, nonzero: false, .. } if reg == VReg::phys(2)), "expected Cbz: {ins:#?}");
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
                clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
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
            vec![VReg::phys(19), VReg::phys(5)],
            "initial load retargets directly into callee-saved x19 (eliminating mov x19, x16!) and post-invalidation load stays x5: {ins:#?}"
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
            MInst::Ret { ret_gpr_mask: 0xFF | (1 << 10), ret_fpr_mask: 0 },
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
        let mut mf = MFunc::test_new(vec![
                MBlock::test_new(vec![MInst::Jump(1)], vec![1]),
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
                MBlock::test_new(vec![
                        MInst::Mov { dst: x0, src: x1, class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ], Vec::new()),
                MBlock {
                    insts: vec![
                        MInst::Mov { dst: x0, src: x2, class: RegClass::Gpr },
                        MInst::Jump(1),
                    ],
                    succs: vec![1],
                    loop_depth: 1,
                    is_cold: false,
                },
            ]);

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
        let mut mf = MFunc::test_new(vec![MBlock::test_new(vec![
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
                ], Vec::new())]);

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
                clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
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
            MInst::StrImm { src: x19, size: MemSize::U64, base: x1, off: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf3.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], Vec::new()));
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
        mf.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x19, imm12: 1, shift12: false },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        mf.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::MovImm { dst: x0, is64: true, val: 0 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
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
                exp_imm: None,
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
        mf1.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::Mov { dst: x0, src: x21, class: RegClass::Gpr },
                MInst::Call {
                    target: MCallTarget::Direct(1),
                    arg_gpr_mask: 1,
                    arg_fpr_mask: 0,
                    ret_gpr_mask: 1,
                    ret_fpr_mask: 0,
                    clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                    clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                    lpad: None,
                    lpad_catch: false,
                },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        mf1.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::MovImm { dst: x0, is64: true, val: 0 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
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
        mf2.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::MovImm { dst: x9, is64: true, val: k },
                MInst::Mul { dst: x0, is64: true, lhs: x0, rhs: x9 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        mf2.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::AluShift {
                    dst: x0,
                    is64: true,
                    op: AluOp::Add,
                    lhs: x0,
                    rhs: x20,
                    shift: ShiftKind::Lsl,
                    amt: 0,
                },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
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
        mf2.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::IntUn { dst: x9, is64: true, op: IntUnOp::Rbit, src: x9, bswap_16: false },
                MInst::IntUn { dst: x9, is64: true, op: IntUnOp::Clz, src: x9, bswap_16: false },
                MInst::ShiftImm { dst: x9, is64: false, kind: 1, lhs: x9, amt: 3 },
                MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        mf2.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::MovImm { dst: x0, is64: true, val: 0 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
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
        mf3.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::LdrSpill { dst: x16, size: MemSize::U64, off: 0x80 },
                MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x16, imm12: 1, shift12: false },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        mf3.blocks.push(crate::isel::MBlock::test_new(vec![MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf3);
        assert!(
            !mf3.blocks[1].insts.iter().any(|i| matches!(i, MInst::LdrSpill { .. })),
            "cross-block single-pred gpr_spill cache must forward LdrSpill [sp,#0x80] to x0: {:?}",
            mf3.blocks[1].insts
        );
    }

    #[test]
    fn wave87_tst_imm_single_bit_fuses_to_tbz_and_const_csel_folds_to_csinc_csinv() {
        let (x0, x1, x2, x3) = (VReg::phys(0), VReg::phys(1), VReg::phys(2), VReg::phys(3));
        let enc_bit7 = crate::isel::encode_logical_imm(1u64 << 7, true).unwrap();
        let enc_bit35 = crate::isel::encode_logical_imm(1u64 << 35, true).unwrap();
        let enc_two_bits = crate::isel::encode_logical_imm(0b110, true).unwrap();
        assert_eq!(decode_single_bit_logical_imm(true, enc_bit7), Some(7));
        assert_eq!(decode_single_bit_logical_imm(true, enc_bit35), Some(35));
        assert_eq!(decode_single_bit_logical_imm(true, enc_two_bits), None);

        // 1. Single-bit `TstImm + BCond(Ne)` fuses to single `Tbz(..., bit: 7, nonzero: true)`.
        let mut mf = make_mfunc(vec![
            MInst::TstImm { is64: true, lhs: x0, enc: enc_bit7 },
            MInst::BCond { cond: Cond::Ne, target: 2 },
            MInst::Jump(1),
        ]);
        mf.blocks[0].succs = vec![1, 2];
        mf.blocks.push(crate::isel::MBlock::test_new(vec![MInst::MovImm { dst: x0, is64: true, val: 10 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        mf.blocks.push(crate::isel::MBlock::test_new(vec![MInst::MovImm { dst: x0, is64: true, val: 20 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf);
        assert!(
            mf.blocks[0].insts.iter().any(|i| matches!(i, MInst::Tbz { reg, bit: 7, nonzero: true, .. } if *reg == x0)),
            "single-bit TstImm + BCond must fuse to Tbz: {:?}",
            mf.blocks[0].insts
        );
        assert!(
            !mf.blocks[0].insts.iter().any(|i| matches!(i, MInst::TstImm { .. })),
            "fused TstImm must be deleted: {:?}",
            mf.blocks[0].insts
        );

        // 2. Multi-bit `TstImm(0b110) + BCond` must NOT fuse to `Tbz`.
        let mut mf_multi = make_mfunc(vec![
            MInst::TstImm { is64: true, lhs: x0, enc: enc_two_bits },
            MInst::BCond { cond: Cond::Ne, target: 1 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_multi.blocks[0].succs = vec![1];
        mf_multi.blocks.push(crate::isel::MBlock::test_new(vec![MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_multi);
        assert!(
            mf_multi.blocks[0].insts.iter().any(|i| matches!(i, MInst::TstImm { .. })),
            "multi-bit TstImm must stay TstImm: {:?}",
            mf_multi.blocks[0].insts
        );

        // 3. Post-RA `MovImm(#1 / #-1) + CSel(Csel)` folds to `Csinc`/`Csinv(..., xzr)` and drops dead `MovImm`!
        let mut mf_cs = make_mfunc(vec![
            MInst::MovImm { dst: x1, is64: true, val: 1 },
            MInst::MovImm { dst: x2, is64: true, val: u64::MAX },
            MInst::CmpImm { is64: true, lhs: x3, imm12: 5, is_cmn: false },
            MInst::CSel { dst: x0, is64: true, op: crate::isel::CsOp::Csel, cond: Cond::Gt, tval: x0, fval: x1 },
            MInst::CmpImm { is64: true, lhs: x3, imm12: 9, is_cmn: false },
            MInst::CSel { dst: x0, is64: true, op: crate::isel::CsOp::Csel, cond: Cond::Lt, tval: x2, fval: x0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_cs);
        assert!(
            mf_cs.blocks[0].insts.iter().any(|i| matches!(i, MInst::CSel { op: crate::isel::CsOp::Csinc, fval, .. } if *fval == PHYS_XZR)),
            "MovImm(#1) + CSel must fold to Csinc(..., xzr): {:?}",
            mf_cs.blocks[0].insts
        );
        assert!(
            mf_cs.blocks[0].insts.iter().any(|i| matches!(i, MInst::CSel { op: crate::isel::CsOp::Csinv, cond: Cond::Ge, fval, .. } if *fval == PHYS_XZR)),
            "MovImm(#-1) + CSel(tval) must invert cond and fold to Csinv(..., xzr): {:?}",
            mf_cs.blocks[0].insts
        );
        assert!(
            !mf_cs.blocks[0].insts.iter().any(|i| matches!(i, MInst::MovImm { .. })),
            "dead MovImm(#1 / #-1) must be deleted after Csinc/Csinv fold: {:?}",
            mf_cs.blocks[0].insts
        );

        // 4. Wave 88: mid-block `TstImm(1<<k) + BCond + LdrImm` -> `Tbz`, `LogicImm(And, 1<<k) + Cbz` -> `Tbz`,
        //    and dead `LdrSpill` elimination!
        let enc_w3 = crate::isel::encode_logical_imm(1u64 << 3, false).unwrap();
        let mut mf_mid = make_mfunc(vec![
            MInst::LdrSpill { dst: x2, size: MemSize::U64, off: 0x20 }, // dead spill reload!
            MInst::TstImm { is64: false, lhs: x0, enc: enc_w3 },
            MInst::BCond { cond: Cond::Eq, target: 1 },
            MInst::LogicImm { dst: x1, is64: false, op: AluOp::And, lhs: x3, enc: enc_w3 },
            MInst::Cbz { reg: x1, is64: false, nonzero: true, target: 1 },
            MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 1, shift12: false },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_mid.blocks[0].succs = vec![1];
        mf_mid.blocks.push(crate::isel::MBlock::test_new(vec![MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_mid);
        let ins = &mf_mid.blocks[0].insts;
        assert!(!ins.iter().any(|i| matches!(i, MInst::LdrSpill { .. })), "dead LdrSpill must be deleted: {ins:?}");
        assert!(!ins.iter().any(|i| matches!(i, MInst::TstImm { .. })), "mid-block TstImm+BCond must fuse to Tbz: {ins:?}");
        assert!(!ins.iter().any(|i| matches!(i, MInst::LogicImm { .. })), "And(1<<3)+Cbz must fuse to Tbz: {ins:?}");
        assert_eq!(
            ins.iter().filter(|i| matches!(i, MInst::Tbz { bit: 3, .. })).count(),
            2,
            "both bit-3 tests must fuse to Tbz: {ins:?}"
        );

        // 5. Wave 89: non-adjacent `TstImm(1<<3) + [flag-preserving] + BCond(Ne)` fuses to `Tbz`, while an
        //    intervening write to `lhs` blocks the fusion cleanly (soundness!).
        let mut mf_nonadj = make_mfunc(vec![
            MInst::TstImm { is64: false, lhs: x0, enc: enc_w3 },
            MInst::AddSubImm { dst: x2, is64: true, is_sub: false, lhs: x3, imm12: 7, shift12: false },
            MInst::BCond { cond: Cond::Ne, target: 1 },
            MInst::Ret { ret_gpr_mask: (1 << 0) | (1 << 2), ret_fpr_mask: 0 },
        ]);
        mf_nonadj.blocks[0].succs = vec![1];
        mf_nonadj.blocks.push(crate::isel::MBlock::test_new(vec![MInst::Ret { ret_gpr_mask: (1 << 0) | (1 << 2), ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_nonadj);
        assert!(
            !mf_nonadj.blocks[0].insts.iter().any(|i| matches!(i, MInst::TstImm { .. }))
                && mf_nonadj.blocks[0].insts.iter().any(|i| matches!(i, MInst::Tbz { reg, bit: 3, nonzero: true, .. } if *reg == x0)),
            "non-adjacent TstImm + flag-preserving + BCond must fuse to Tbz: {:?}",
            mf_nonadj.blocks[0].insts
        );

        let mut mf_clob = make_mfunc(vec![
            MInst::TstImm { is64: false, lhs: x0, enc: enc_w3 },
            MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 1, shift12: false },
            MInst::BCond { cond: Cond::Ne, target: 1 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_clob.blocks[0].succs = vec![1];
        mf_clob.blocks.push(crate::isel::MBlock::test_new(vec![MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_clob);
        assert!(
            mf_clob.blocks[0].insts.iter().any(|i| matches!(i, MInst::TstImm { .. })),
            "intervening write to lhs MUST block TstImm->Tbz sink: {:?}",
            mf_clob.blocks[0].insts
        );
    }

    #[test]
    fn wave90_sink_and_retarget_call_args_and_multi_use_retarget_live_jit() {
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x9 = VReg::phys(9);
        let x19 = VReg::phys(19);
        let x20 = VReg::phys(20);

        // 1. Sink-and-retarget load across `x0`-reader (`ldr x9, [x0, #0]; ldr x1, [x0, #8]; mov x0, x9`):
        //    sinks `ldr x0, [x0, #0]` past `ldr x1, [x0, #8]` with ZERO `mov`s (and executes bit-exact live!).
        let mut mf1 = make_mfunc(vec![
            MInst::LdrImm { dst: x9, size: MemSize::U64, base: x0, off: 0 },
            MInst::LdrImm { dst: x1, size: MemSize::U64, base: x0, off: 8 },
            MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf1);
        let ins1 = &mf1.blocks[0].insts;
        assert!(
            !ins1.iter().any(|i| matches!(i, MInst::Mov { .. })),
            "sink-and-retarget must eliminate mov x0, x9 across ldr x1, [x0, #8]: {ins1:?}"
        );
        assert!(
            ins1.iter().any(|i| matches!(i, MInst::LdpImm { dst1, dst2, base, off: 0, .. } if *dst1 == x0 && *dst2 == x1 && *base == x0)),
            "Wave 91: sink-and-retargeted `ldr x1, [x0, #8]; ldr x0, [x0, #0]` must pair into single `ldp x0, x1, [x0, #0]`: {ins1:?}"
        );
        let nf1 = crate::emit_a64::emit_mfunc(&mf1).expect("emit_mfunc");
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 1, blocks: 4 }).expect("ModuleBuf");
        let fid = m.declare_func();
        let mut fb = concorde_codegen::builder::FuncBuilder::new(&mut m, fid, 0);
        fb.op(concorde_codegen::opcodes::OP_RET, concorde_codegen::opcodes::TY_I8, 0, 0, 0, 0);
        fb.finish();
        m.names = vec!["_w90_sink_retarget_ldr".into()];
        m.native_fns = vec![Some(nf1)];
        let mut jit = concorde_codegen::jit::JitImage::load(&m, concorde_codegen::jit::JitConfig { dead_strip: false, ..concorde_codegen::jit::JitConfig::default() }).expect("JitImage");
        let pair = [17i64, 25i64];
        let got = jit.call_i64(concorde_codegen::patch::sym_hash("_w90_sink_retarget_ldr"), pair.as_ptr() as i64, 0).unwrap();
        assert_eq!(got, 42);

        // 2. Sink-and-retarget pure ALU (`add x9, x0, #8; ldr x1, [x0, #0]; mov x0, x9; bl foo`):
        //    sinks `add x0, x0, #8` past `ldr x1, [x0, #0]` with ZERO `mov`s!
        let mut mf2 = make_mfunc(vec![
            MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x0, imm12: 8, shift12: false },
            MInst::LdrImm { dst: x1, size: MemSize::U64, base: x0, off: 0 },
            MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
            MInst::Call {
                target: MCallTarget::Direct(1),
                arg_gpr_mask: 0b11,
                arg_fpr_mask: 0,
                ret_gpr_mask: 1,
                ret_fpr_mask: 0,
                clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                lpad: None,
                lpad_catch: false,
            },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf2);
        let ins2 = &mf2.blocks[0].insts;
        assert!(
            !ins2.iter().any(|i| matches!(i, MInst::Mov { .. })),
            "sink-and-retarget must sink add x0, x0, #8 past ldr x1, [x0, #0] with ZERO movs: {ins2:?}"
        );

        // 3. Multi-use in-place retarget (`ldr x9, [x19, #0]; str x9, [x20, #0]; mov x0, x9; ret`):
        //    retargets `ldr` to `x0` AND rewrites intermediate `str x9` to `str x0`, deleting `mov x0, x9`!
        let mut mf3 = make_mfunc(vec![
            MInst::LdrImm { dst: x9, size: MemSize::U64, base: x19, off: 0 },
            MInst::StrImm { src: x9, size: MemSize::U64, base: x20, off: 0 },
            MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf3);
        let ins3 = &mf3.blocks[0].insts;
        assert!(
            !ins3.iter().any(|i| matches!(i, MInst::Mov { .. })),
            "multi-use in-place retarget must eliminate mov x0, x9 across str x9, [x20]: {ins3:?}"
        );
        assert!(
            matches!(ins3[0], MInst::LdrImm { dst, .. } if dst == x0)
                && matches!(ins3[1], MInst::StrImm { src, .. } if src == x0),
            "both ldr and str must use x0 directly: {ins3:?}"
        );
    }

    #[test]
    fn wave92_ldr_str_post_index_and_diamond_sp_cache_live_jit() {
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x2 = VReg::phys(2);
        let x3 = VReg::phys(3);
        let x9 = VReg::phys(9);

        // 1. Single-reg post-index fusion (`LdrImm/StrImm(off=0) + AddSubImm(base, ±inc) -> LdrPost/StrPost`)
        //    verified both structurally AND via live ARM64 JIT execution!
        //    fn(src: *const u8, dst: *mut u64) -> u64:
        //      b0 = *src++; b1 = *src++; *dst++ = (b0 + b1); return dst_ptr - orig_dst_ptr + b0*100 + b1
        let mut mf = make_mfunc(vec![
            MInst::LdrImm { dst: x2, size: MemSize::U8, base: x0, off: 0 },
            MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 1, shift12: false },
            MInst::LdrImm { dst: x3, size: MemSize::U8, base: x0, off: 0 },
            MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 1, shift12: false },
            MInst::AluShift { dst: x9, is64: true, op: AluOp::Add, lhs: x2, rhs: x3, shift: ShiftKind::Lsl, amt: 0 },
            MInst::StrImm { src: x9, size: MemSize::U64, base: x1, off: 0 },
            MInst::AddSubImm { dst: x1, is64: true, is_sub: false, lhs: x1, imm12: 8, shift12: false },
            MInst::StrImm { src: x2, size: MemSize::U64, base: x1, off: 0 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf);
        let ins = &mf.blocks[0].insts;
        assert!(
            ins.iter().filter(|i| matches!(i, MInst::LdrPost { size: MemSize::U8, inc: 1, .. })).count() == 2,
            "expected two LdrPost(U8, #1) instructions: {ins:?}"
        );
        assert!(
            ins.iter().any(|i| matches!(
                i,
                MInst::StrPost { size: MemSize::U64, inc: 8, .. }
                    | MInst::StpPost { size: MemSize::U64, inc: 8, .. }
            )),
            "expected StrPost/StpPost(U64, #8) instruction: {ins:?}"
        );
        let nf = crate::emit_a64::emit_mfunc(&mf).expect("emit_mfunc");
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 1, blocks: 4 }).expect("ModuleBuf");
        let fid = m.declare_func();
        let mut fb = concorde_codegen::builder::FuncBuilder::new(&mut m, fid, 0);
        fb.op(concorde_codegen::opcodes::OP_RET, concorde_codegen::opcodes::TY_I8, 0, 0, 0, 0);
        fb.finish();
        m.names = vec!["_w92_ldr_str_post".into()];
        m.native_fns = vec![Some(nf)];
        let mut jit = concorde_codegen::jit::JitImage::load(&m, concorde_codegen::jit::JitConfig { dead_strip: false, ..concorde_codegen::jit::JitConfig::default() }).expect("JitImage");
        let src = [13u8, 29u8];
        let mut dst = [0u64; 2];
        let got = jit.call_i64(concorde_codegen::patch::sym_hash("_w92_ldr_str_post"), src.as_ptr() as i64, dst.as_mut_ptr() as i64).unwrap();
        assert_eq!(dst, [42u64, 13u64], "LdrPost + StrPost must read & write adjacent slots bit-exact!");
        assert_eq!(got, (src.as_ptr() as i64 + 2).wrapping_add(dst.as_ptr() as i64 + 8));

        // 2. Forward-DAG diamond `sp_cache` + `LdrSpill` intersection across `b0 -> {b1, b2} -> b3`:
        //    both arms preserve `StrSlot(slot 0, off 0) = x19` and `StrSpill(off 0) = x20`, so `b3`
        //    must forward BOTH loads from registers with ZERO `[sp]` reloads!
        let x19 = VReg::phys(19);
        let x20 = VReg::phys(20);
        let mut mf_d = make_mfunc(vec![
            MInst::StrSlot { src: x19, size: MemSize::U64, slot: SlotId(0), off: 0 },
            MInst::StrSpill { src: x20, size: MemSize::U64, off: 0 },
            MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 2 },
        ]);
        mf_d.blocks[0].succs = vec![1, 2];
        mf_d.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::AddSubImm { dst: x1, is64: true, is_sub: false, lhs: x0, imm12: 1, shift12: false },
                MInst::Jump(3),
            ], vec![3]));
        mf_d.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::AddSubImm { dst: x1, is64: true, is_sub: false, lhs: x0, imm12: 2, shift12: false },
                MInst::Jump(3),
            ], vec![3]));
        mf_d.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::LdrSlot { dst: x2, size: MemSize::U64, slot: SlotId(0), off: 0 },
                MInst::LdrSpill { dst: x3, size: MemSize::U64, off: 0 },
                MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x2, rhs: x3, shift: ShiftKind::Lsl, amt: 0 },
                MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        run(&mut mf_d);
        let merge_ins = &mf_d.blocks[3].insts;
        assert!(
            !merge_ins.iter().any(|i| matches!(i, MInst::LdrSlot { .. } | MInst::LdrSpill { .. })),
            "diamond merge bb3 must eliminate both LdrSlot & LdrSpill via forward-DAG intersection: {merge_ins:?}"
        );
    }

    #[test]
    fn wave95_atomic_cas_4insn_cset_csinc_collapse_spill_const_cbnz_xzr_and_shift_mask_live_jit() {
        let (x0, x1, x8, x9, x10, x11, x12, x13, x16) = (
            VReg::phys(0),
            VReg::phys(1),
            VReg::phys(8),
            VReg::phys(9),
            VReg::phys(10),
            VReg::phys(11),
            VReg::phys(12),
            VReg::phys(13),
            VReg::phys(16),
        );

        // 1. 4-insn `AtomicCas` (`caslb + cmp #1 + b.ne`) + live Apple Silicon JIT!
        let mut mf_cas = make_mfunc(vec![
            MInst::MovImm { dst: x9, is64: false, val: 1 },
            MInst::MovImm { dst: x10, is64: false, val: 0 },
            MInst::AtomicCas {
                dst_old: x11,
                dst_ok: x12,
                ty: crate::ir::Ty::I8,
                ord: crate::ir::AtomicOrd::Release,
                ptr: x0,
                expected: x9,
                desired: x10,
                exp_imm: None,
            },
            MInst::Cbz { reg: x12, is64: false, nonzero: false, target: 1 },
            MInst::MovImm { dst: x0, is64: true, val: 42 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_cas.blocks[0].succs = vec![1];
        mf_cas.blocks.push(crate::isel::MBlock {
            insts: vec![
                MInst::MovImm { dst: x0, is64: true, val: 99 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: true,
        });
        run(&mut mf_cas);
        let cas_ins = &mf_cas.blocks[0].insts;
        assert!(
            cas_ins.iter().any(|i| matches!(
                i,
                MInst::AtomicCas {
                    dst_old,
                    dst_ok,
                    expected,
                    desired,
                    exp_imm: Some(1),
                    ..
                } if *dst_old == PHYS_XZR && *dst_ok == PHYS_XZR && *expected == PHYS_XZR && *desired == PHYS_XZR
            )),
            "AtomicCas must fold exp_imm=Some(1), desired=XZR, and dead dst_old/dst_ok=XZR: {cas_ins:?}"
        );
        assert!(
            cas_ins.iter().any(|i| matches!(i, MInst::BCond { cond: Cond::Ne, target: 1 })),
            "AtomicCas + Cbz(dst_ok, false) must fuse into BCond(Ne): {cas_ins:?}"
        );
        assert!(
            !cas_ins.iter().any(|i| matches!(i, MInst::Cbz { .. })),
            "Cbz must be replaced by BCond(Ne): {cas_ins:?}"
        );
        let nf = crate::emit_a64::emit_mfunc(&mf_cas).expect("emit_mfunc");
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 16, funcs: 1, blocks: 4 }).expect("ModuleBuf");
        let fid = m.declare_func();
        let mut fb = concorde_codegen::builder::FuncBuilder::new(&mut m, fid, 0);
        fb.op(concorde_codegen::opcodes::OP_RET, concorde_codegen::opcodes::TY_I8, 0, 0, 0, 0);
        fb.finish();
        m.names = vec!["_w95_cas_unlock".into()];
        m.native_fns = vec![Some(nf)];
        let mut jit = concorde_codegen::jit::JitImage::load(&m, concorde_codegen::jit::JitConfig { dead_strip: false, ..concorde_codegen::jit::JitConfig::default() }).expect("JitImage");
        let mut cell: u8 = 1;
        let r1 = jit.call_i64(concorde_codegen::patch::sym_hash("_w95_cas_unlock"), (&raw mut cell) as i64, 0).unwrap();
        assert_eq!((r1, cell), (42, 0), "CAS(1->0) on 1 must succeed and store 0!");
        let mut cell2: u8 = 2;
        let r2 = jit.call_i64(concorde_codegen::patch::sym_hash("_w95_cas_unlock"), (&raw mut cell2) as i64, 0).unwrap();
        assert_eq!((r2, cell2), (99, 2), "CAS(1->0) on 2 must fail and leave 2 untouched!");

        // 2. `Cset + CmpImm(#0) + CSInc(b, wzr, Eq) + uxtb + Cbnz` -> single `BCond(Eq)`!
        let mut mf_csinc = make_mfunc(vec![
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x9, imm12: 2 },
            MInst::Cset { dst: x10, cond: Cond::Eq },
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x10, imm12: 0 },
            MInst::CSel { dst: x10, is64: false, op: CsOp::Csinc, cond: Cond::Eq, tval: x10, fval: PHYS_XZR },
            MInst::Extend { dst: x10, dst_64: false, src_bits: 8, signed: false, src: x10 },
            MInst::Cbz { reg: x10, is64: false, nonzero: true, target: 1 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_csinc.blocks[0].succs = vec![1];
        mf_csinc.blocks.push(crate::isel::MBlock::test_new(vec![MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_csinc);
        let cs_ins = &mf_csinc.blocks[0].insts;
        assert!(
            !cs_ins.iter().any(|i| matches!(i, MInst::Cset { .. } | MInst::CSel { .. } | MInst::Extend { .. } | MInst::Cbz { .. })),
            "Cset+CmpImm(#0)+CSInc+uxtb+Cbnz must collapse to BCond(Eq): {cs_ins:?}"
        );
        assert!(
            cs_ins.iter().any(|i| matches!(i, MInst::BCond { cond: Cond::Eq, target: 1 })),
            "collapsed branch must be BCond(Eq, 1): {cs_ins:?}"
        );

        // 3. `subs + csel + MovImm(40) + cmp x10, x16` -> eliminates redundant `CmpReg` AND dead `MovImm(40)`!
        let mut mf_subs = make_mfunc(vec![
            MInst::AddSubImmFlags { dst: x11, is64: true, is_sub: true, lhs: x10, imm12: 40, shift12: false },
            MInst::CSel { dst: x0, is64: true, op: CsOp::Csel, cond: Cond::Lo, tval: PHYS_XZR, fval: x11 },
            MInst::MovImm { dst: x16, is64: true, val: 40 },
            MInst::CmpReg { is64: true, lhs: x10, rhs: x16, shift: ShiftKind::Lsl, amt: 0 },
            MInst::BCond { cond: Cond::Lo, target: 1 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_subs.blocks[0].succs = vec![1];
        mf_subs.blocks.push(crate::isel::MBlock::test_new(vec![MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_subs);
        let subs_ins = &mf_subs.blocks[0].insts;
        assert!(
            !subs_ins.iter().any(|i| matches!(i, MInst::CmpReg { .. } | MInst::MovImm { .. })),
            "subs x11, x10, #40 + csel must eliminate duplicate cmp x10, x16 AND MovImm(40): {subs_ins:?}"
        );

        // 4. `StrSpill(xzr) + LdrSpill + Cbnz` -> deletes `LdrSpill` AND dead `cbnz xzr`!
        let mut mf_sp = make_mfunc(vec![
            MInst::StrSpill { src: PHYS_XZR, size: MemSize::U64, off: 0 },
            MInst::LdrSpill { dst: x16, size: MemSize::U64, off: 0 },
            MInst::Cbz { reg: x16, is64: true, nonzero: true, target: 1 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_sp.blocks[0].succs = vec![1];
        mf_sp.blocks.push(crate::isel::MBlock {
            insts: vec![MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }],
            succs: vec![],
            loop_depth: 0,
            is_cold: true,
        });
        run(&mut mf_sp);
        let sp_ins = &mf_sp.blocks[0].insts;
        assert!(
            !sp_ins.iter().any(|i| matches!(i, MInst::LdrSpill { .. } | MInst::Cbz { .. })),
            "StrSpill(xzr) + LdrSpill + Cbnz must eliminate both LdrSpill and dead branch: {sp_ins:?}"
        );

        // 5. Hardware-redundant shift mask (`and w8, w13, #0x1f; lsl w0, w0, w8`) -> `lsl w0, w0, w13` with ZERO `LogicImm`!
        let enc_1f = crate::isel::encode_logical_imm(0x1f, false).unwrap();
        let mut mf_sh = make_mfunc(vec![
            MInst::LogicImm { dst: x8, is64: false, op: AluOp::And, lhs: x13, enc: enc_1f },
            MInst::ShiftReg { dst: x0, is64: false, kind: 0, lhs: x0, rhs: x8 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_sh);
        let sh_ins = &mf_sh.blocks[0].insts;
        assert!(
            !sh_ins.iter().any(|i| matches!(i, MInst::LogicImm { .. })),
            "redundant `and w8, w13, #0x1f` before 32-bit ShiftReg must be deleted: {sh_ins:?}"
        );
        assert!(
            sh_ins.iter().any(|i| matches!(i, MInst::ShiftReg { rhs, .. } if *rhs == x13)),
            "ShiftReg must read unmasked x13 directly: {sh_ins:?}"
        );

        // 6. Narrow `LdrSlot(U8)` `sp_cache` dedup eliminates the 2nd load of the same slot!
        let mut mf_u8 = make_mfunc(vec![
            MInst::LdrSlot { dst: x9, size: MemSize::U8, slot: SlotId(0), off: 0 },
            MInst::LdrSlot { dst: x10, size: MemSize::U8, slot: SlotId(0), off: 0 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x9, rhs: x10, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_u8);
        assert_eq!(
            mf_u8.blocks[0].insts.iter().filter(|i| matches!(i, MInst::LdrSlot { .. })).count(),
            1,
            "duplicate narrow LdrSlot(U8) must be deduplicated via sp_cache: {:?}",
            mf_u8.blocks[0].insts
        );
    }

    #[test]
    fn wave96_shrink_wrap_3insn_cas_csel_bcond_loop_spill_cold_sink_and_inplace_mask_live_jit() {
        let (x0, x1, x8, x9, x10, x11, x13, x16, x19, x20, x24, x25) = (
            VReg::phys(0),
            VReg::phys(1),
            VReg::phys(8),
            VReg::phys(9),
            VReg::phys(10),
            VReg::phys(11),
            VReg::phys(13),
            VReg::phys(16),
            VReg::phys(19),
            VReg::phys(20),
            VReg::phys(24),
            VReg::phys(25),
        );

        // 1. Entry Fast-Path Shrink-Wrapping (`mk_type_list` shape) + live Apple Silicon JIT!
        //    fn(a: i64, b: i64) -> i64: if b == 0 { return 777; } else { return a + b; } (framed with x19,x20 saved!)
        let mut mf_sw = make_mfunc(vec![
            MInst::Mov { dst: x20, src: x0, class: RegClass::Gpr },
            MInst::Mov { dst: x19, src: x1, class: RegClass::Gpr },
            MInst::Cbz { reg: x1, is64: true, nonzero: false, target: 2 },
            MInst::Jump(1),
        ]);
        mf_sw.frameless = false;
        mf_sw.has_fp_lr = true;
        mf_sw.saved_gpr_mask = 0b11 | (1 << 6); // x19, x20, x25
        mf_sw.frame_bytes = 48;
        mf_sw.local_bytes = 16;
        mf_sw.blocks[0].succs = vec![1, 2];
        mf_sw.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::StrSlot { src: x20, size: MemSize::U64, slot: SlotId(0), off: 0 },
                MInst::AluShift { dst: x25, is64: true, op: AluOp::Add, lhs: x20, rhs: x19, shift: ShiftKind::Lsl, amt: 0 },
                MInst::Jump(3),
            ], vec![3]));
        mf_sw.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::MovImm { dst: x25, is64: true, val: 777 },
                MInst::Jump(3),
            ], vec![3]));
        mf_sw.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::Mov { dst: x0, src: x25, class: RegClass::Gpr },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        run(&mut mf_sw);
        assert!(
            mf_sw.blocks[0].insts.len() == 1 && matches!(mf_sw.blocks[0].insts[0], MInst::Cbz { .. }),
            "entry callee-saved saves must sink into main_bb leaving only Cbz in bb0: {:?}",
            mf_sw.blocks[0].insts
        );
        let nf_sw = crate::emit_a64::emit_mfunc(&mf_sw).expect("emit shrink-wrapped fn");
        // Word 0 MUST be `cbz x1, ...` (`(w & 0x7F00_0000) == 0x3400_0000`), NOT `stp x29, x30`!
        assert_eq!(
            nf_sw.words[0] & 0x7F00_0000,
            0x3400_0000,
            "shrink-wrapped function must emit cbz BEFORE prologue at word 0: {:#x?}",
            nf_sw.words
        );

        // 2. 3-Insn `AtomicCas(exp_imm: Some(0))` + `BCond(Ne)` -> `mov w15, #0; casab w15, w16, [x0]; cbnz w15, slow`!
        let mut mf_cas0 = make_mfunc(vec![
            MInst::MovImm { dst: x9, is64: false, val: 0 },
            MInst::MovImm { dst: x10, is64: false, val: 1 },
            MInst::AtomicCas {
                dst_old: x11,
                dst_ok: x13,
                ty: crate::ir::Ty::I8,
                ord: crate::ir::AtomicOrd::Acquire,
                ptr: x0,
                expected: x9,
                desired: x10,
                exp_imm: None,
            },
            MInst::Cbz { reg: x13, is64: false, nonzero: false, target: 1 },
            MInst::MovImm { dst: x0, is64: true, val: 11 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_cas0.blocks[0].succs = vec![1];
        mf_cas0.blocks.push(crate::isel::MBlock {
            insts: vec![
                MInst::MovImm { dst: x0, is64: true, val: 99 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: true,
        });
        run(&mut mf_cas0);
        let nf_cas0 = crate::emit_a64::emit_mfunc(&mf_cas0).expect("emit 3-insn cas0");
        assert!(
            !nf_cas0.words.iter().any(|&w| (w & 0x7F80_001F) == 0x7100_001F),
            "3-insn CAS(0) must emit ZERO `cmp #imm` words: {:#x?}",
            nf_cas0.words
        );
        assert!(
            nf_cas0.words.iter().any(|&w| (w & 0x7F00_0000) == 0x3500_0000),
            "3-insn CAS(0) must emit `cbnz w15, slow`: {:#x?}",
            nf_cas0.words
        );

        // Execute BOTH shrink-wrapped fn & 3-insn CAS(0) live on Apple Silicon MAP_JIT!
        let ctx = concorde_gpu::MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 32, funcs: 2, blocks: 8 }).expect("ModuleBuf");
        for _ in 0..2 {
            let fid = m.declare_func();
            let mut fb = concorde_codegen::builder::FuncBuilder::new(&mut m, fid, 0);
            fb.op(concorde_codegen::opcodes::OP_RET, concorde_codegen::opcodes::TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        m.names = vec!["_w96_sw".into(), "_w96_cas0".into()];
        m.native_fns = vec![Some(nf_sw), Some(nf_cas0)];
        let mut jit = concorde_codegen::jit::JitImage::load(&m, concorde_codegen::jit::JitConfig { dead_strip: false, ..concorde_codegen::jit::JitConfig::default() }).expect("JitImage");
        assert_eq!(jit.call_i64(concorde_codegen::patch::sym_hash("_w96_sw"), 10, 0).unwrap(), 777);
        assert_eq!(jit.call_i64(concorde_codegen::patch::sym_hash("_w96_sw"), 10, 32).unwrap(), 42);
        let mut lock0: u8 = 0;
        assert_eq!(jit.call_i64(concorde_codegen::patch::sym_hash("_w96_cas0"), (&raw mut lock0) as i64, 0).unwrap(), 11);
        assert_eq!(lock0, 1);
        assert_eq!(jit.call_i64(concorde_codegen::patch::sym_hash("_w96_cas0"), (&raw mut lock0) as i64, 0).unwrap(), 99);
        assert_eq!(lock0, 1);

        // 3. Dead `CSel` before `BCond` (`subs x11, x10, #64; csel x11, xzr, x11, lo; b.lo grow`) -> `CSel` deleted!
        let mut mf_cs = make_mfunc(vec![
            MInst::AddSubImmFlags { dst: x11, is64: true, is_sub: true, lhs: x10, imm12: 64, shift12: false },
            MInst::CSel { dst: x11, is64: true, op: CsOp::Csel, cond: Cond::Lo, tval: PHYS_XZR, fval: x11 },
            MInst::BCond { cond: Cond::Lo, target: 1 },
            MInst::Mov { dst: x0, src: x11, class: RegClass::Gpr },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_cs.blocks[0].succs = vec![1];
        mf_cs.blocks.push(crate::isel::MBlock {
            insts: vec![
                MInst::MovImm { dst: x0, is64: true, val: 0 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: true,
        });
        run(&mut mf_cs);
        assert!(
            !mf_cs.blocks[0].insts.iter().any(|i| matches!(i, MInst::CSel { .. })),
            "dead CSel before BCond(Lo) must be deleted: {:?}",
            mf_cs.blocks[0].insts
        );

        // 4. In-place shift-mask DCE (`and w13, w13, #0x1f; lsl w13, w8, w13`) -> `LogicImm` deleted!
        let enc_1f = crate::isel::encode_logical_imm(0x1f, false).unwrap();
        let mut mf_im = make_mfunc(vec![
            MInst::LogicImm { dst: x13, is64: false, op: AluOp::And, lhs: x13, enc: enc_1f },
            MInst::ShiftReg { dst: x13, is64: false, kind: 0, lhs: x8, rhs: x13 },
            MInst::Mov { dst: x0, src: x13, class: RegClass::Gpr },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_im);
        assert!(
            !mf_im.blocks[0].insts.iter().any(|i| matches!(i, MInst::LogicImm { .. })),
            "in-place `and w13, w13, #0x1f` before ShiftReg must be deleted: {:?}",
            mf_im.blocks[0].insts
        );

        // 5. Non-adjacent `Cset + ldr + CmpImm(#0) + CSel` -> `Cset` & `CmpImm(#0)` deleted!
        let mut mf_na = make_mfunc(vec![
            MInst::CmpImm { is64: true, is_cmn: false, lhs: x10, imm12: 0 },
            MInst::Cset { dst: x9, cond: Cond::Eq },
            MInst::LdrImm { dst: x16, size: MemSize::U64, base: x1, off: 0 },
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x9, imm12: 0 },
            MInst::CSel { dst: x0, is64: true, op: CsOp::Csel, cond: Cond::Ne, tval: PHYS_XZR, fval: x16 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_na);
        assert!(
            !mf_na.blocks[0].insts.iter().any(|i| matches!(i, MInst::Cset { .. })),
            "non-adjacent Cset+CmpImm(#0) must collapse: {:?}",
            mf_na.blocks[0].insts
        );

        // 6. Loop-invariant single-def callee-saved `StrSpill(x20)` -> `LdrSpill(x16)` inside loop deleted!
        let mut mf_ls = make_mfunc(vec![
            MInst::LdrImm { dst: x20, size: MemSize::U64, base: x0, off: 0 },
            MInst::StrSpill { src: x20, size: MemSize::U64, off: 0 },
            MInst::Jump(1),
        ]);
        mf_ls.blocks[0].succs = vec![1];
        mf_ls.blocks.push(crate::isel::MBlock {
            insts: vec![
                MInst::LdrSpill { dst: x16, size: MemSize::U64, off: 0 },
                MInst::LdrImm { dst: x9, size: MemSize::U64, base: x16, off: 0 },
                MInst::AddSubImm { dst: x1, is64: true, is_sub: true, lhs: x1, imm12: 1, shift12: false },
                MInst::Cbz { reg: x1, is64: true, nonzero: true, target: 1 },
                MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: vec![1],
            loop_depth: 1,
            is_cold: false,
        });
        run(&mut mf_ls);
        assert!(
            !mf_ls.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, MInst::StrSpill { .. } | MInst::LdrSpill { .. })),
            "single-def callee-saved spill must be forwarded inside loop & StrSpill deleted: {:?}",
            mf_ls.blocks
        );

        // 7. Cold-only `GlobalAddr` sinking + cross-block `zext_bits` (`w24 = 1` -> `uxtb` deleted)!
        let mut mf_cg = make_mfunc(vec![
            MInst::GlobalAddr { dst: x0, kind: GlobalKind::Rodata(0) },
            MInst::MovImm { dst: x24, is64: false, val: 1 },
            MInst::Cbz { reg: x1, is64: true, nonzero: false, target: 2 },
            MInst::Jump(1),
        ]);
        mf_cg.blocks[0].succs = vec![1, 2];
        mf_cg.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::Extend { dst: x9, dst_64: false, src_bits: 8, signed: false, src: x24 },
                MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        mf_cg.blocks.push(crate::isel::MBlock {
            insts: vec![
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: true,
        });
        run(&mut mf_cg);
        assert!(
            !mf_cg.blocks[0].insts.iter().any(|i| matches!(i, MInst::GlobalAddr { .. })),
            "cold-only GlobalAddr must sink out of hot bb0 into cold bb2: {:?}",
            mf_cg.blocks[0].insts
        );
        assert!(
            !mf_cg.blocks[1].insts.iter().any(|i| matches!(i, MInst::Extend { .. })),
            "cross-block zext_bits must eliminate redundant uxtb w9, w24 in bb1: {:?}",
            mf_cg.blocks[1].insts
        );
    }

    #[test]
    fn wave98_peep_ipra_preserves_unclobbered_caller_saved_and_fuses_tbz_patterns() {
        let (x0, x1, x2, x9, x10) = (VReg::phys(0), VReg::phys(1), VReg::phys(2), VReg::phys(9), VReg::phys(10));

        // 1a. IPRA soundness in `peep_a64`: `x1` IS clobbered by `Call`, `x9` is NOT clobbered, `x10` IS clobbered.
        //     `peep_a64` MUST preserve `mov x9, x1` + `add x0, x0, x9`, while deleting dead `movz x10, #77`!
        let mut mf_ipra = make_mfunc(vec![
            MInst::Mov { dst: x9, src: x1, class: RegClass::Gpr },
            MInst::MovImm { dst: x10, is64: true, val: 77 }, // dead: clobbered by call (`bit 10`)!
            MInst::Call {
                target: MCallTarget::Direct(1),
                arg_gpr_mask: 1,
                arg_fpr_mask: 0,
                ret_gpr_mask: 1,
                ret_fpr_mask: 0,
                clobber_gpr: (1 << 0) | (1 << 1) | (1 << 10) | crate::isel::SCRATCH_GPR_MASK | (1 << 18),
                clobber_fpr: crate::isel::SCRATCH_FPR_MASK,
                lpad: None,
                lpad_catch: false,
            },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_ipra);
        assert!(
            mf_ipra.blocks[0].insts.iter().any(|i| matches!(i, MInst::Mov { dst, src, .. } if *dst == x9 && *src == x1)),
            "peep_a64 must preserve un-clobbered x9 across IPRA-narrowed Call when x1 is clobbered: {:?}",
            mf_ipra.blocks[0].insts
        );
        assert!(
            !mf_ipra.blocks[0].insts.iter().any(|i| matches!(i, MInst::MovImm { dst, .. } if *dst == x10)),
            "peep_a64 should still delete dead def of clobbered x10 before Call: {:?}",
            mf_ipra.blocks[0].insts
        );

        // 1b. Cross-call IPRA copy-prop bonus: when `x1` is ALSO un-clobbered, `mov x9, x1` forwards across `Call`
        //     directly into `add x0, x0, x1` and eliminates the `mov` completely!
        let mut mf_ipra_cp = make_mfunc(vec![
            MInst::Mov { dst: x9, src: x1, class: RegClass::Gpr },
            MInst::Call {
                target: MCallTarget::Direct(1),
                arg_gpr_mask: 1,
                arg_fpr_mask: 0,
                ret_gpr_mask: 1,
                ret_fpr_mask: 0,
                clobber_gpr: (1 << 0) | crate::isel::SCRATCH_GPR_MASK | (1 << 18),
                clobber_fpr: crate::isel::SCRATCH_FPR_MASK,
                lpad: None,
                lpad_catch: false,
            },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_ipra_cp);
        assert!(
            mf_ipra_cp.blocks[0].insts.iter().any(|i| matches!(
                i,
                MInst::AluShift { dst, op: AluOp::Add, lhs, rhs, .. } if *dst == x0 && *lhs == x0 && *rhs == x1
            )) && !mf_ipra_cp.blocks[0].insts.iter().any(|i| matches!(i, MInst::Mov { .. })),
            "cross-call IPRA copy-prop should forward un-clobbered x1 across Call: {:?}",
            mf_ipra_cp.blocks[0].insts
        );

        // 2. Sign-bit `CmpImm(#0) + BCond(Lt/Ge)` -> `Tbnz`/`Tbz #63/#31` (and negative test when flags still live!).
        let mut mf_sign = make_mfunc(vec![
            MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 0 },
            MInst::BCond { cond: Cond::Lt, target: 1 },
            MInst::MovImm { dst: x0, is64: true, val: 1 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_sign.blocks[0].succs = vec![1];
        mf_sign.blocks.push(crate::isel::MBlock::test_new(vec![MInst::MovImm { dst: x0, is64: true, val: 2 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_sign);
        assert!(
            mf_sign.blocks[0].insts.iter().any(|i| matches!(i, MInst::Tbz { reg, bit: 63, nonzero: true, .. } if *reg == x0))
                && !mf_sign.blocks[0].insts.iter().any(|i| matches!(i, MInst::CmpImm { .. })),
            "CmpImm(#0) + BCond(Lt) must fuse into Tbnz #63: {:?}",
            mf_sign.blocks[0].insts
        );

        // Negative test: NZCV read by `Cset` after `BCond(Lt)` MUST NOT delete `CmpImm(#0)`!
        let mut mf_live_flags = make_mfunc(vec![
            MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 0 },
            MInst::BCond { cond: Cond::Lt, target: 1 },
            MInst::Cset { dst: x0, cond: Cond::Eq },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_live_flags.blocks[0].succs = vec![1];
        mf_live_flags.blocks.push(crate::isel::MBlock::test_new(vec![MInst::MovImm { dst: x0, is64: true, val: 9 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_live_flags);
        assert!(
            mf_live_flags.blocks[0].insts.iter().any(|i| matches!(i, MInst::CmpImm { .. })),
            "CmpImm(#0) MUST remain when Cset reads NZCV after BCond: {:?}",
            mf_live_flags.blocks[0].insts
        );

        // 3. `ShiftImm(Lsr, 5) + LogicImm(And, 1) + Cbnz` -> single `Tbnz #5`!
        let enc_bit0 = crate::isel::encode_logical_imm(1, true).unwrap();
        let mut mf_lsr_and = make_mfunc(vec![
            MInst::ShiftImm { dst: x9, is64: true, kind: 1, lhs: x0, amt: 5 },
            MInst::LogicImm { dst: x9, is64: true, op: AluOp::And, lhs: x9, enc: enc_bit0 },
            MInst::Cbz { reg: x9, is64: true, nonzero: true, target: 1 },
            MInst::Mov { dst: x0, src: x1, class: RegClass::Gpr },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_lsr_and.blocks[0].succs = vec![1];
        mf_lsr_and.blocks.push(crate::isel::MBlock::test_new(vec![MInst::Mov { dst: x0, src: x2, class: RegClass::Gpr }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_lsr_and);
        assert!(
            mf_lsr_and.blocks[0].insts.iter().any(|i| matches!(i, MInst::Tbz { reg, bit: 5, nonzero: true, .. } if *reg == x0))
                && !mf_lsr_and.blocks[0].insts.iter().any(|i| matches!(i, MInst::ShiftImm { .. } | MInst::LogicImm { .. })),
            "ShiftImm(Lsr,5) + And(#1) + Cbnz must collapse to single Tbnz #5: {:?}",
            mf_lsr_and.blocks[0].insts
        );

        // 4. Non-adjacent `LogicImm(And, 1 << 7) + [add x2] + Cbz` -> single `Tbz #7`!
        let enc_bit7 = crate::isel::encode_logical_imm(1 << 7, true).unwrap();
        let mut mf_na_and = make_mfunc(vec![
            MInst::LogicImm { dst: x9, is64: true, op: AluOp::And, lhs: x0, enc: enc_bit7 },
            MInst::AddSubImm { dst: x2, is64: true, is_sub: false, lhs: x2, imm12: 1, shift12: false },
            MInst::Cbz { reg: x9, is64: true, nonzero: false, target: 1 },
            MInst::Mov { dst: x0, src: x2, class: RegClass::Gpr },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_na_and.blocks[0].succs = vec![1];
        mf_na_and.blocks.push(crate::isel::MBlock::test_new(vec![MInst::Mov { dst: x0, src: x1, class: RegClass::Gpr }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_na_and);
        assert!(
            mf_na_and.blocks[0].insts.iter().any(|i| matches!(i, MInst::Tbz { reg, bit: 7, nonzero: false, .. } if *reg == x0))
                && !mf_na_and.blocks[0].insts.iter().any(|i| matches!(i, MInst::LogicImm { .. })),
            "non-adjacent LogicImm(And, 1<<7) + Cbz must fuse into Tbz #7: {:?}",
            mf_na_and.blocks[0].insts
        );

        // 5. `Bitfield(Ubfx lsb=8, width=4) + Tbz(#2)` -> `Tbz(#10)`, and `LogicImm(And, 0xFF) + Tbz(#3)` -> `Tbz(#3)`!
        let enc_ff = crate::isel::encode_logical_imm(0xFF, true).unwrap();
        assert!(logical_imm_has_bit(true, enc_ff, 3));
        assert!(!logical_imm_has_bit(true, enc_ff, 8));
        let mut mf_bf = make_mfunc(vec![
            MInst::Bitfield { dst: x9, is64: true, signed: false, src: x0, lsb: 8, width: 4 },
            MInst::Tbz { reg: x9, bit: 2, nonzero: true, target: 1 },
            MInst::LogicImm { dst: x10, is64: true, op: AluOp::And, lhs: x1, enc: enc_ff },
            MInst::Tbz { reg: x10, bit: 3, nonzero: false, target: 1 },
            MInst::Mov { dst: x0, src: x2, class: RegClass::Gpr },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_bf.blocks[0].succs = vec![1];
        mf_bf.blocks.push(crate::isel::MBlock::test_new(vec![MInst::Mov { dst: x0, src: x1, class: RegClass::Gpr }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_bf);
        assert!(
            mf_bf.blocks[0].insts.iter().any(|i| matches!(i, MInst::Tbz { reg, bit: 10, nonzero: true, .. } if *reg == x0))
                && mf_bf.blocks[0].insts.iter().any(|i| matches!(i, MInst::Tbz { reg, bit: 3, nonzero: false, .. } if *reg == x1))
                && !mf_bf.blocks[0].insts.iter().any(|i| matches!(i, MInst::Bitfield { .. } | MInst::LogicImm { .. })),
            "Bitfield + Tbz and LogicImm(And,0xFF) + Tbz must collapse cleanly: {:?}",
            mf_bf.blocks[0].insts
        );
    }

    #[test]
    fn wave99_peep_ldp_u32_zext_and_post_copy_prop_const_cbz() {
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x11 = VReg::phys(11);
        let x12 = VReg::phys(12);
        let q0 = VReg::phys(0);

        // 1. Paired `ldp w11, w12, [x0]` + redundant `mov w11, w11` / `mov w12, w12`, plus `LdrPost(U32)`,
        //    `AtomicLoad(I32)`, and `VecExtract(I32)` -> ALL redundant 32-bit zero-extends must be eliminated!
        let mut mf = MFunc::test_new(vec![crate::isel::MBlock::test_new(vec![
                    MInst::LdpImm { dst1: x11, dst2: x12, size: MemSize::U32, base: x0, off: 0 },
                    MInst::Extend { dst: x11, dst_64: false, src_bits: 32, signed: false, src: x11 },
                    MInst::Extend { dst: x12, dst_64: false, src_bits: 32, signed: false, src: x12 },
                    MInst::AluShift {
                        dst: x1,
                        is64: true,
                        op: AluOp::Add,
                        lhs: x11,
                        rhs: x12,
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::LdrPost { dst: x11, size: MemSize::U32, base: x0, inc: 8 },
                    MInst::Extend { dst: x11, dst_64: false, src_bits: 32, signed: false, src: x11 },
                    MInst::AluShift {
                        dst: x1,
                        is64: true,
                        op: AluOp::Add,
                        lhs: x1,
                        rhs: x11,
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::AtomicLoad { dst: x12, ty: crate::ir::Ty::I32, ptr: x0, ord: crate::ir::AtomicOrd::Acquire },
                    MInst::Extend { dst: x12, dst_64: false, src_bits: 32, signed: false, src: x12 },
                    MInst::AluShift {
                        dst: x1,
                        is64: true,
                        op: AluOp::Add,
                        lhs: x1,
                        rhs: x12,
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::VecExtract { dst: x11, elem: crate::ir::VecElem::I32, vec: q0, lane: 1 },
                    MInst::Extend { dst: x11, dst_64: false, src_bits: 32, signed: false, src: x11 },
                    MInst::AluShift {
                        dst: x0,
                        is64: true,
                        op: AluOp::Add,
                        lhs: x1,
                        rhs: x11,
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ], vec![])]);
        run(&mut mf);
        assert!(
            !mf.blocks[0].insts.iter().any(|i| matches!(i, MInst::Extend { .. })),
            "LdpImm(U32)/LdrPost(U32)/AtomicLoad(I32)/VecExtract(I32) must eliminate every redundant Extend: {:?}",
            mf.blocks[0].insts
        );

        // 2. Post-copy-prop constant `Cbz`/`Tbz` folding in Pass 2.5:
        //    `mov x11, #0; cbz x11, bb1; mov x0, #99; ret` -> folds directly to `Jump(1)`!
        let mut mf_cbz = MFunc::test_new(vec![
                crate::isel::MBlock::test_new(vec![
                        MInst::MovImm { dst: x11, is64: true, val: 0 },
                        MInst::Mov { dst: x12, src: x11, class: RegClass::Gpr },
                        MInst::Cbz { reg: x12, is64: true, nonzero: false, target: 1 },
                        MInst::MovImm { dst: x0, is64: true, val: 99 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ], vec![1]),
                crate::isel::MBlock::test_new(vec![
                        MInst::MovImm { dst: x0, is64: true, val: 42 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ], vec![]),
            ]);
        run(&mut mf_cbz);
        assert!(
            !mf_cbz.blocks[0].insts.iter().any(|i| matches!(i, MInst::Cbz { .. } | MInst::Tbz { .. })),
            "constant Cbz must fold unconditionally: {:?}",
            mf_cbz.blocks[0].insts
        );
    }

    #[test]
    fn wave100_cfg_zext_const_thread_cset_eor_cbz_and_interleaved_sret_ldp() {
        let (x0, x1, x9, x10, x11, x12, x14, x20) = (
            VReg::phys(0),
            VReg::phys(1),
            VReg::phys(9),
            VReg::phys(10),
            VReg::phys(11),
            VReg::phys(12),
            VReg::phys(14),
            VReg::phys(20),
        );

        // 1. Full-CFG zext + constant-branch jump-threading across sunk cold predecessors (`p > bi`):
        //    Mirrors `associated_items`: `bb0` loads `(w11, w12)` via `LdpImm(U32)` + `mov w14, #1`, falls into `bb1`
        //    (`cbz w14, bb3`), while sunk cold `bb4` sets `mov w14, #0; mov w11, #0; mov w12, #0; b bb1`!
        let mut mf_cfg = MFunc::test_new(vec![
                crate::isel::MBlock::test_new(vec![
                        MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 4 },
                        MInst::LdpImm { dst1: x11, dst2: x12, size: MemSize::U32, base: x0, off: 0 },
                        MInst::MovImm { dst: x14, is64: false, val: 1 },
                    ], vec![1, 4]),
                crate::isel::MBlock::test_new(vec![MInst::Cbz { reg: x14, is64: false, nonzero: false, target: 3 }], vec![2, 3]),
                crate::isel::MBlock::test_new(vec![
                        MInst::Extend { dst: x11, src: x11, dst_64: true, src_bits: 32, signed: false },
                        MInst::Extend { dst: x12, src: x12, dst_64: true, src_bits: 32, signed: false },
                        MInst::AluShift {
                            dst: x0,
                            is64: true,
                            op: AluOp::Add,
                            lhs: x11,
                            rhs: x12,
                            shift: ShiftKind::Lsl,
                            amt: 0,
                        },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ], vec![]),
                crate::isel::MBlock::test_new(vec![
                        MInst::MovImm { dst: x0, is64: true, val: 0 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ], vec![]),
                crate::isel::MBlock {
                    insts: vec![
                        MInst::MovImm { dst: x14, is64: false, val: 0 },
                        MInst::MovImm { dst: x11, is64: false, val: 0 },
                        MInst::MovImm { dst: x12, is64: false, val: 0 },
                        MInst::Jump(1),
                    ],
                    succs: vec![1],
                    loop_depth: 0,
                    is_cold: true,
                },
            ]);
        run(&mut mf_cfg);
        assert!(
            mf_cfg.blocks[1].insts.is_empty(),
            "constant-dispatch block bb1 (`cbz w14`) must be threaded away completely: {:?}",
            mf_cfg.blocks
        );
        assert!(
            !mf_cfg.blocks[2].insts.iter().any(|i| matches!(i, MInst::Extend { .. })),
            "full-CFG zext must eliminate Uxtw on w11/w12 after LdpImm(U32): {:?}",
            mf_cfg.blocks[2].insts
        );
        assert!(
            !mf_cfg.blocks[0].insts.iter().any(|i| matches!(i, MInst::MovImm { dst, .. } if *dst == x14)),
            "dead `mov w14, #1` must be eliminated after jump-threading: {:?}",
            mf_cfg.blocks[0].insts
        );
        assert!(
            mf_cfg.blocks[4].insts.is_empty()
                && mf_cfg.blocks[0].insts.iter().any(|i| matches!(i, MInst::Cbz { target: 3, .. })),
            "sunk cold block bb4 must thread to bb3, delete dead zero-inits, and collapse away completely: {:?}",
            mf_cfg.blocks
        );

        // 2. `cmp w9, #0; cset w9, eq; eor w9, w9, #1; cbz w9, bb1` -> collapses to single `cbz w9, bb1`!
        let enc_1 = crate::isel::encode_logical_imm(1, false).unwrap();
        let mut mf_eor = make_mfunc(vec![
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x9, imm12: 0 },
            MInst::Cset { dst: x9, cond: Cond::Eq },
            MInst::LogicImm { dst: x9, is64: false, op: AluOp::Eor, lhs: x9, enc: enc_1 },
            MInst::Cbz { reg: x9, is64: false, nonzero: false, target: 1 },
            MInst::MovImm { dst: x0, is64: true, val: 1 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_eor.blocks[0].succs = vec![1];
        mf_eor.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::MovImm { dst: x0, is64: true, val: 2 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        run(&mut mf_eor);
        assert!(
            matches!(mf_eor.blocks[0].insts[0], MInst::Cbz { reg, is64: false, nonzero: false, target: 1 } if reg == x9),
            "cmp #0; cset eq; eor #1; cbz must collapse to single `cbz w9, bb1`: {:?}",
            mf_eor.blocks[0].insts
        );

        // 3. `cmp x0, #0; cset w9, eq; csel x10, x1, xzr, eq; cbnz x9, bb1` -> `cset` deleted, `cbnz` -> `b.eq`!
        let mut mf_csel = make_mfunc(vec![
            MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 0 },
            MInst::Cset { dst: x9, cond: Cond::Eq },
            MInst::CSel {
                dst: x10,
                is64: true,
                op: crate::isel::CsOp::Csel,
                cond: Cond::Eq,
                tval: x1,
                fval: PHYS_XZR,
            },
            MInst::Cbz { reg: x9, is64: true, nonzero: true, target: 1 },
            MInst::Mov { dst: x0, src: x10, class: RegClass::Gpr },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_csel.blocks[0].succs = vec![1];
        mf_csel.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::Mov { dst: x0, src: x10, class: RegClass::Gpr },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        run(&mut mf_csel);
        assert!(
            !mf_csel.blocks[0].insts.iter().any(|i| matches!(i, MInst::Cset { .. } | MInst::Cbz { .. })),
            "cset+csel+cbnz must collapse to `b.eq` with zero `cset`/`cbnz`: {:?}",
            mf_csel.blocks[0].insts
        );
        assert!(
            mf_csel.blocks[0].insts.iter().any(|i| matches!(i, MInst::BCond { cond: Cond::Eq, target: 1 })),
            "expected `BCond(Eq, 1)`: {:?}",
            mf_csel.blocks[0].insts
        );

        // 4. Interleaved same-reg copy `[sp, #0/#8] -> [x20, #0/#8]` pairs into `ldp x15, x9; stp x15, x9`!
        //    Also verify `ShiftImm(LSR #32) + Extend(Uxtw)` eliminates the redundant `Extend`!
        let mut mf_copy = make_mfunc(vec![
            MInst::Mov { dst: x20, src: x0, class: RegClass::Gpr },
            MInst::LdrImm { dst: x9, size: MemSize::U64, base: PHYS_SP, off: 0 },
            MInst::StrImm { src: x9, size: MemSize::U64, base: x20, off: 0 },
            MInst::LdrImm { dst: x9, size: MemSize::U64, base: PHYS_SP, off: 8 },
            MInst::StrImm { src: x9, size: MemSize::U64, base: x20, off: 8 },
            MInst::ShiftImm { dst: x10, is64: true, kind: 1, lhs: x1, amt: 32 },
            MInst::Extend { dst: x0, src: x10, dst_64: true, src_bits: 32, signed: false },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_copy);
        assert!(
            mf_copy.blocks[0].insts.iter().any(|i| matches!(i, MInst::LdpImm { base, off: 0, .. } if *base == PHYS_SP)),
            "interleaved same-reg SP->sret copy must pair into LdpImm via x15: {:?}",
            mf_copy.blocks[0].insts
        );
        assert!(
            mf_copy
                .blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, MInst::StpImm { base, off: 0, .. } if *base == x0 || *base == x20)),
            "interleaved same-reg SP->sret copy must pair into StpImm via x15: {:?}",
            mf_copy.blocks[0].insts
        );
        assert!(
            !mf_copy.blocks[0].insts.iter().any(|i| matches!(i, MInst::Extend { .. })),
            "ShiftImm(LSR #32) + Extend(Uxtw) must eliminate redundant Extend: {:?}",
            mf_copy.blocks[0].insts
        );
    }

    /// Wave 102 (`#2404` #2 & #3):
    /// 1. Post-zext forward GPR copy-prop collapses `lsr #32 + Extend(Uxtw) + orr` (`pat_ident_binding_mode`)
    ///    into a single 3-address `orr x0, x25, x26, lsl #32` with ZERO `Mov` and ZERO `Extend`!
    /// 2. Dead-def `AluShift(Add, Lsl, 0|log2(size)) + LdrImm/StrImm(off=0)` (adjacent & gap-1) folds into
    ///    single `LdrReg`/`StrReg`, and `AddSubImm + StrImm` folds into single `StrImm`!
    #[test]
    fn wave102_post_zext_forward_copy_prop_and_add_ldr_str_reg_fold() {
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x2 = VReg::phys(2);
        let x3 = VReg::phys(3);
        let x4 = VReg::phys(4);
        let x9 = VReg::phys(9);
        let x10 = VReg::phys(10);
        let x11 = VReg::phys(11);
        let x25 = VReg::phys(25);
        let x26 = VReg::phys(26);

        // 1. `pat_ident_binding_mode` exact shape: `x25` and `x26` remain LIVE after `orr` (stored to `[x2]`),
        //    so backward retargeting CANNOT rewrite them — ONLY post-zext forward copy-prop can eliminate both
        //    `Extend -> Mov` copies into direct `orr x0, x25, x26, lsl #32`!
        let mut mf_pack = make_mfunc(vec![
            MInst::ShiftImm { dst: x25, is64: true, kind: 1, lhs: x0, amt: 32 },
            MInst::LdrImm { dst: x26, size: MemSize::U32, base: x1, off: 0 },
            MInst::Extend { dst: x9, src: x25, dst_64: true, src_bits: 32, signed: false },
            MInst::Extend { dst: x10, src: x26, dst_64: true, src_bits: 32, signed: false },
            MInst::AluShift {
                dst: x9,
                is64: true,
                op: AluOp::Orr,
                lhs: x9,
                rhs: x10,
                shift: ShiftKind::Lsl,
                amt: 32,
            },
            MInst::StrImm { src: x25, size: MemSize::U64, base: x2, off: 0 },
            MInst::StrImm { src: x26, size: MemSize::U64, base: x2, off: 8 },
            MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_pack);
        assert!(
            !mf_pack.blocks[0].insts.iter().any(|i| matches!(i, MInst::Extend { .. } | MInst::Mov { .. })),
            "post-zext forward copy-prop must eliminate ALL Extend & Mov before 3-addr orr: {:?}",
            mf_pack.blocks[0].insts
        );
        assert!(
            mf_pack.blocks[0].insts.iter().any(|i| matches!(
                *i,
                MInst::AluShift { dst, is64: true, op: AluOp::Orr, lhs, rhs, shift: ShiftKind::Lsl, amt: 32 }
                    if dst == x0 && lhs == x25 && rhs == x26
            )),
            "expected direct `orr x0, x25, x26, lsl #32`: {:?}",
            mf_pack.blocks[0].insts
        );

        // 2. `add + ldr/str` -> `LdrReg`/`StrReg` (adjacent unscaled + gap-1 scaled) and `AddSubImm + StrImm` -> `StrImm`!
        let mut mf_addr = make_mfunc(vec![
            MInst::AluShift { dst: x9, is64: true, op: AluOp::Add, lhs: x1, rhs: x2, shift: ShiftKind::Lsl, amt: 0 },
            MInst::LdrImm { dst: x9, size: MemSize::U64, base: x9, off: 0 },
            MInst::AluShift { dst: x10, is64: true, op: AluOp::Add, lhs: x1, rhs: x3, shift: ShiftKind::Lsl, amt: 3 },
            MInst::AddSubImm { dst: x4, is64: true, is_sub: false, lhs: x4, imm12: 1, shift12: false },
            MInst::StrImm { src: x9, size: MemSize::U64, base: x10, off: 0 },
            MInst::AddSubImm { dst: x11, is64: true, is_sub: false, lhs: x1, imm12: 24, shift12: false },
            MInst::StrImm { src: x4, size: MemSize::U64, base: x11, off: 8 },
            MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_addr);
        assert!(
            mf_addr.blocks[0].insts.iter().any(|i| matches!(
                *i,
                MInst::LdrReg { size: MemSize::U64, base, idx, scaled: false, .. }
                    if base == x1 && idx == x2
            )),
            "add base, off_reg; ldr [base] must fold into LdrReg: {:?}",
            mf_addr.blocks[0].insts
        );
        assert!(
            mf_addr.blocks[0].insts.iter().any(|i| matches!(
                *i,
                MInst::StrReg { size: MemSize::U64, base, idx, scaled: true, .. }
                    if base == x1 && idx == x3
            )),
            "gap-1 add base, idx, lsl #3; str [base] must fold into scaled StrReg: {:?}",
            mf_addr.blocks[0].insts
        );
        assert!(
            mf_addr.blocks[0].insts.iter().any(|i| matches!(
                *i,
                MInst::StrImm { size: MemSize::U64, base, off: 32, .. } if base == x1
            )),
            "add base, #24; str [base, #8] must fold into StrImm(off=32): {:?}",
            mf_addr.blocks[0].insts
        );
    }

    /// Wave 103 (`#2418` §5 smoking guns):
    /// 1. Exact `intern_predicate` 8-insn chain (`cmp w9, #0; str; cset hi; cmp #1; cset hs; sxtb; cmp #0; b.le`)
    ///    collapses to `str; cbz w9` (ZERO `cset`, ZERO `sxtb`, ZERO `cmp`!), and `cset + add #1 + uxtb` drops `uxtb`!
    /// 2. Exact `intern_ty` live-`x24` `cmp x9, #0; cset w11, ne; csel; add; and; mov x24, x11; cmp w11, #0; csel`
    ///    eliminates BOTH `cmp w11, #0` AND `mov x24, x11`!
    /// 3. Exact `TyKind::hash` cross-block single-pred `ldrb w9; cmp x9, #0xe; b.lo` -> `bb1: cmp w9, #0xe; b.eq`
    ///    deletes the redundant leading `cmp w9, #0xe`!
    /// 4. Exact `generics_of` gap-1 `add #0x1d, lsl #12; add #0x810; mov #0x404; ldrh [x9]` folds to `ldrh [x9, #0x810]`,
    ///    and `intern_ty` gap-2 block-local `SlotAddr` copy pairs into `ldp`/`stp`!
    #[test]
    fn wave103_intern_predicate_8_to_1_cset_sxtb_cmp_collapse_and_cross_block_cmp_and_24bit_addr_fold() {
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x3 = VReg::phys(3);
        let x4 = VReg::phys(4);
        let x7 = VReg::phys(7);
        let x9 = VReg::phys(9);
        let x10 = VReg::phys(10);
        let x11 = VReg::phys(11);
        let x16 = VReg::phys(16);
        let x21 = VReg::phys(21);
        let x23 = VReg::phys(23);
        let x24 = VReg::phys(24);
        let x26 = VReg::phys(26);

        // 1a. `intern_predicate` 8-insn monster -> `str; cbz w9, bb1` (ZERO `cset`, ZERO `sxtb`, ZERO `cmp`!)
        let mut mf_pred = make_mfunc(vec![
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x9, imm12: 0 },
            MInst::StrImm { src: x16, size: MemSize::U64, base: PHYS_SP, off: 0x78 },
            MInst::Cset { dst: x10, cond: Cond::Hi },
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x10, imm12: 1 },
            MInst::Cset { dst: x10, cond: Cond::Hs },
            MInst::Extend { dst: x10, src: x10, dst_64: false, src_bits: 8, signed: true },
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x10, imm12: 0 },
            MInst::BCond { cond: Cond::Le, target: 1 },
            MInst::MovImm { dst: x0, is64: true, val: 1 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_pred.blocks[0].succs = vec![1];
        mf_pred.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::MovImm { dst: x0, is64: true, val: 0 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        run(&mut mf_pred);
        assert!(
            mf_pred.blocks[0].insts.iter().any(|i| matches!(
                *i,
                MInst::Cbz { reg, is64: false, nonzero: false, target: 1 } if reg == x9
            )),
            "8-insn intern_predicate chain must collapse to `cbz w9, bb1`: {:?}",
            mf_pred.blocks[0].insts
        );
        assert!(
            !mf_pred.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, MInst::Extend { .. } | MInst::Cset { .. } | MInst::CmpImm { .. })),
            "8-insn intern_predicate chain must leave ZERO Extend/Cset/CmpImm: {:?}",
            mf_pred.blocks[0].insts
        );

        // 1b. `cset + add #1 + uxtb` drops redundant `uxtb` (`zext_bits <= 2 <= 8`)!
        let mut mf_uxtb = make_mfunc(vec![
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x9, imm12: 0 },
            MInst::Cset { dst: x0, cond: Cond::Hi },
            MInst::AddSubImm { dst: x0, is64: false, is_sub: false, lhs: x0, imm12: 1, shift12: false },
            MInst::Extend { dst: x0, src: x0, dst_64: false, src_bits: 8, signed: false },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_uxtb);
        assert!(
            !mf_uxtb.blocks[0].insts.iter().any(|i| matches!(i, MInst::Extend { .. })),
            "`cset + add #1 + uxtb` must eliminate `uxtb`: {:?}",
            mf_uxtb.blocks[0].insts
        );

        // 2. `intern_ty` live-`x24` `cset w11, ne; ...; mov x24, x11; cmp w11, #0; csel x26, x9, xzr, ne`:
        let mut mf_ity = make_mfunc(vec![
            MInst::CmpImm { is64: true, is_cmn: false, lhs: x9, imm12: 0 },
            MInst::Cset { dst: x11, cond: Cond::Ne },
            MInst::CSel { dst: x9, is64: true, op: CsOp::Csel, cond: Cond::Eq, tval: PHYS_XZR, fval: x10 },
            MInst::AluShift { dst: x9, is64: true, op: AluOp::Add, lhs: x3, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x9, is64: true, op: AluOp::And, lhs: x9, rhs: x4, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Mov { dst: x24, src: x11, class: RegClass::Gpr },
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x11, imm12: 0 },
            MInst::CSel { dst: x26, is64: true, op: CsOp::Csel, cond: Cond::Ne, tval: x9, fval: PHYS_XZR },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x24, rhs: x26, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_ity);
        let cmp_cnt = mf_ity.blocks[0].insts.iter().filter(|i| matches!(i, MInst::CmpImm { .. })).count();
        assert_eq!(cmp_cnt, 1, "redundant `cmp w11, #0` after `cset w11, ne` must vanish: {:?}", mf_ity.blocks[0].insts);
        assert!(
            !mf_ity.blocks[0].insts.iter().any(|i| matches!(i, MInst::Mov { .. })),
            "`mov x24, x11` must retarget into `cset w24, ne`: {:?}",
            mf_ity.blocks[0].insts
        );

        // 3. `TyKind::hash` cross-block single-pred `ldrb w9; cmp x9, #0xe; b.lo bb2` -> `bb1: cmp w9, #0xe; b.eq bb3`:
        let mut mf_hash = make_mfunc(vec![
            MInst::LdrImm { dst: x9, size: MemSize::U8, base: x0, off: 0 },
            MInst::CmpImm { is64: true, is_cmn: false, lhs: x9, imm12: 0xe },
            MInst::BCond { cond: Cond::Lo, target: 2 },
            MInst::Jump(1),
        ]);
        mf_hash.blocks[0].succs = vec![1, 2];
        mf_hash.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::CmpImm { is64: false, is_cmn: false, lhs: x9, imm12: 0xe },
                MInst::BCond { cond: Cond::Eq, target: 3 },
                MInst::MovImm { dst: x0, is64: true, val: 1 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![3]));
        mf_hash.blocks.push(crate::isel::MBlock::test_new(vec![MInst::MovImm { dst: x0, is64: true, val: 2 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        mf_hash.blocks.push(crate::isel::MBlock::test_new(vec![MInst::MovImm { dst: x0, is64: true, val: 3 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_hash);
        assert!(
            !mf_hash.blocks[1].insts.iter().any(|i| matches!(i, MInst::CmpImm { .. })),
            "cross-block duplicate `cmp w9, #0xe` in sole-pred bb1 must be deleted: {:?}",
            mf_hash.blocks[1].insts
        );

        // 4. `generics_of` gap-1 `AddSubImm + LdrImm` + `intern_ty` gap-2 block-local `SlotAddr` `ldp`/`stp` pairing!
        let mut mf_mem = make_mfunc(vec![
            MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x21, imm12: 0x1d, shift12: true },
            MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x9, imm12: 0x810, shift12: false },
            MInst::MovImm { dst: x10, is64: false, val: 0x404 },
            MInst::LdrImm { dst: x9, size: MemSize::U16, base: x9, off: 0 },
            MInst::LdrImm { dst: x23, size: MemSize::U64, base: x7, off: 0 },
            MInst::SlotAddr { dst: x1, slot: crate::ir::SlotId(0), off: 0 },
            MInst::SlotAddr { dst: x0, slot: crate::ir::SlotId(1), off: 0 },
            MInst::StrSlot { src: x23, size: MemSize::U64, slot: crate::ir::SlotId(0), off: 0 },
            MInst::LdrImm { dst: x24, size: MemSize::U64, base: x7, off: 8 },
            MInst::StrSlot { src: x24, size: MemSize::U64, slot: crate::ir::SlotId(0), off: 8 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x9, rhs: x10, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_mem.slots = vec![(16, 8, true), (8, 8, true)];
        mf_mem.slot_offs = vec![8, 24];
        run(&mut mf_mem);
        assert!(
            mf_mem.blocks[0].insts.iter().any(|i| matches!(
                *i,
                MInst::LdrImm { size: MemSize::U16, off: 0x810, .. }
            )),
            "gap-1 `add #0x810; mov #0x404; ldrh [x9]` must fold to `ldrh [x9, #0x810]`: {:?}",
            mf_mem.blocks[0].insts
        );
        assert!(
            mf_mem.blocks[0].insts.iter().any(|i| matches!(i, MInst::LdpImm { size: MemSize::U64, base, off: 0, .. } if *base == x7))
                && mf_mem.blocks[0].insts.iter().any(|i| matches!(i, MInst::StpImm { size: MemSize::U64, base, off: 8, .. } if *base == PHYS_SP)),
            "gap-2 block-local SlotAddr interleaved copy must pair into LdpImm + StpImm: {:?}",
            mf_mem.blocks[0].insts
        );
    }

    /// Wave 104 (`#2428` §1A & §1B):
    /// 1. `run_cfg_zext_elim` widens loop-counter `add x25, x25, #8` cleanly onto a finite lattice so it converges
    ///    and STILL eliminates `uxtb w9, w21; cbz w9` -> `cbz w21` (`intern_ty` / `intern_predicate` bug fix!).
    /// 2. Consecutive unreferenced `[Jump(t)]` trampoline blocks are ALL cleared (fixes `bi - 1` dead-`b` leak!).
    /// 3. Frameless tiny `Ret` block tail-duplication eliminates unconditional `b ret_bb`.
    /// 4. Dead `uxtb w9, w0; cbz w9` -> macro-fused `tst w0, #0xff; b.eq`, and `lsr + uxtb` -> `ubfx`!
    #[test]
    fn wave104_zext_loop_converge_consecutive_trampolines_ret_taildup_and_tst_ubfx_fusions() {
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x9 = VReg::phys(9);
        let x21 = VReg::phys(21);
        let x25 = VReg::phys(25);

        // 1. Counter-loop (`add x25, x25, #8`) + `w21 = 0|1` -> `run_cfg_zext_elim` MUST converge & kill `uxtb w9, w21`!
        let mut mf_z = make_mfunc(vec![
            MInst::MovImm { dst: x21, is64: false, val: 1 },
            MInst::MovImm { dst: x25, is64: true, val: 0 },
            MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 3 },
            MInst::Jump(1),
        ]);
        mf_z.blocks[0].succs = vec![1, 3];
        mf_z.blocks.push(crate::isel::MBlock {
            insts: vec![
                MInst::AddSubImm { dst: x25, is64: true, is_sub: false, lhs: x25, imm12: 8, shift12: false },
                MInst::CmpReg { is64: true, lhs: x25, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
                MInst::BCond { cond: Cond::Lo, target: 1 },
                MInst::Jump(2),
            ],
            succs: vec![1, 2],
            loop_depth: 1,
            is_cold: false,
        });
        mf_z.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::Extend { dst: x9, src: x21, dst_64: false, src_bits: 8, signed: false },
                MInst::Cbz { reg: x9, is64: false, nonzero: false, target: 4 },
                MInst::Mov { dst: x0, src: x25, class: RegClass::Gpr },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![4]));
        mf_z.blocks.push(crate::isel::MBlock::test_new(vec![MInst::MovImm { dst: x21, is64: false, val: 0 }, MInst::Jump(1)], vec![1]));
        mf_z.blocks.push(crate::isel::MBlock::test_new(vec![MInst::MovImm { dst: x0, is64: true, val: 0 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_z);
        assert!(
            !mf_z.blocks.iter().any(|b| b.insts.iter().any(|i| matches!(i, MInst::Extend { .. }))),
            "loop-counter widening must let `run_cfg_zext_elim` converge and kill `uxtb w9, w21`: {:?}",
            mf_z.blocks
        );

        // 2. Consecutive empty `[Jump(t)]` trampolines MUST both be cleared (no dead `b` left behind!).
        let mut mf_tr = make_mfunc(vec![
            MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 1 },
            MInst::Jump(2),
        ]);
        mf_tr.blocks.push(crate::isel::MBlock::test_new(vec![MInst::Jump(3)], vec![3]));
        mf_tr.blocks.push(crate::isel::MBlock::test_new(vec![MInst::Jump(4)], vec![4]));
        mf_tr.blocks.push(crate::isel::MBlock::test_new(vec![MInst::MovImm { dst: x0, is64: true, val: 1 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        mf_tr.blocks.push(crate::isel::MBlock::test_new(vec![MInst::MovImm { dst: x0, is64: true, val: 2 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_tr);
        assert!(mf_tr.blocks[1].insts.is_empty() && mf_tr.blocks[2].insts.is_empty(), "both consecutive trampolines must be cleared: {:?}", mf_tr.blocks);

        // 3. `uxtb w9, w0; cbz w9` -> `tst w0, #0xff; b.eq` AND `lsr x9, x1, #8; uxtb w0, w9` -> `ubfx x0, x1, #8, #8`!
        let mut mf_u = make_mfunc(vec![
            MInst::Extend { dst: x9, src: x0, dst_64: false, src_bits: 8, signed: false },
            MInst::Cbz { reg: x9, is64: false, nonzero: false, target: 1 },
            MInst::ShiftImm { dst: x9, is64: true, kind: 1, lhs: x1, amt: 8 },
            MInst::Extend { dst: x0, src: x9, dst_64: false, src_bits: 8, signed: false },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        mf_u.blocks[0].succs = vec![1];
        mf_u.blocks.push(crate::isel::MBlock::test_new(vec![MInst::MovImm { dst: x0, is64: true, val: 0 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_u);
        assert!(
            mf_u.blocks[0].insts.iter().any(|i| matches!(i, MInst::TstImm { is64: false, lhs, .. } if *lhs == x0))
                && mf_u.blocks[0].insts.iter().any(|i| matches!(i, MInst::Bitfield { signed: false, src, lsb: 8, width: 8, .. } if *src == x1)),
            "expected `tst w0, #0xff; b.eq` and `ubfx x0, x1, #8, #8`: {:?}",
            mf_u.blocks[0].insts
        );
    }

    /// Wave 105 (`#2440` §2 + `#2441`):
    /// 1. `spill_const` jump-threading + CFG dead `StrSpill` elim (`intern_predicate` `str xzr, [sp, #0x70]; ldr x16; cbz`).
    /// 2. Remaining `uxtb/sxtb + cmp #0` -> `tst`/`ubfx`/`lsr`/`tbnz` + gap-1 `lsr + uxtb -> ubfx`.
    /// 3. `prep_entry_shrink_wrap_a64` rewrites `x19 -> x0` in `bb0` & `fast_exit` and sinks `mov x19, x0` & `MovImm`.
    #[test]
    fn wave105_spill_const_threading_dead_strspill_uxtb_sxtb_tst_ubfx_and_shrink_wrap_alias() {
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x2 = VReg::phys(2);
        let x8 = VReg::phys(8);
        let x9 = VReg::phys(9);
        let x10 = VReg::phys(10);
        let x16 = VReg::phys(16);
        let x19 = VReg::phys(19);
        let x20 = VReg::phys(20);

        // 1. `spill_const` jump-threading + CFG dead `StrSpill` elim!
        //    bb0: `cbnz x0, bb2; str xzr, [sp, #0x70]` (falls through to bb1!)
        //    bb1 (merge): `ldr x16, [sp, #0x70]; cbz x16, bb3; mov x0, #1; ret`
        //    bb2: `str x1, [sp, #0x70]; b bb1`
        //    bb3: `mov x0, #0; ret`
        //    Expected: bb0 threads fallthrough straight to bb3 AND deletes `str xzr, [sp, #0x70]`!
        let mut mf_sc = make_mfunc(vec![
            MInst::Cbz { reg: x0, is64: true, nonzero: true, target: 2 },
            MInst::StrSpill { src: PHYS_XZR, size: MemSize::U64, off: 0x70 },
        ]);
        mf_sc.blocks[0].succs = vec![1, 2];
        mf_sc.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::LdrSpill { dst: x16, size: MemSize::U64, off: 0x70 },
                MInst::Cbz { reg: x16, is64: true, nonzero: false, target: 3 },
                MInst::MovImm { dst: x0, is64: true, val: 1 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![3]));
        mf_sc.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::StrSpill { src: x1, size: MemSize::U64, off: 0x70 },
                MInst::Jump(1),
            ], vec![1]));
        mf_sc.blocks.push(crate::isel::MBlock::test_new(vec![MInst::MovImm { dst: x0, is64: true, val: 0 }, MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![]));
        run(&mut mf_sc);
        assert!(
            mf_sc.blocks[0].insts.iter().any(|i| matches!(i, MInst::Jump(3))),
            "bb0 must thread known-zero spill slot directly to bb3: {:?}",
            mf_sc.blocks[0].insts
        );
        assert!(
            !mf_sc.blocks[0].insts.iter().any(|i| matches!(i, MInst::StrSpill { .. })),
            "dead `str xzr, [sp, #0x70]` in bb0 must be deleted after threading: {:?}",
            mf_sc.blocks[0].insts
        );
        assert!(
            mf_sc.blocks[2].insts.iter().any(|i| matches!(i, MInst::StrSpill { off: 0x70, .. })),
            "live `str x1, [sp, #0x70]` in bb2 MUST be preserved: {:?}",
            mf_sc.blocks[2].insts
        );

        // 2a. `uxtb w9, w0; cmp w9, #0; csel x0, x1, x2, hi` -> `tst w0, #0xff; csel x0, x1, x2, ne`!
        let mut mf_ux = make_mfunc(vec![
            MInst::Extend { dst: x9, src: x0, dst_64: false, src_bits: 8, signed: false },
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x9, imm12: 0 },
            MInst::CSel { dst: x0, is64: true, op: CsOp::Csel, cond: Cond::Hi, tval: x1, fval: x2 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_ux);
        assert!(
            !mf_ux.blocks[0].insts.iter().any(|i| matches!(i, MInst::Extend { .. } | MInst::CmpImm { .. }))
                && mf_ux.blocks[0].insts.iter().any(|i| matches!(i, MInst::TstImm { is64: false, lhs, .. } if *lhs == x0))
                && mf_ux.blocks[0].insts.iter().any(|i| matches!(i, MInst::CSel { cond: Cond::Ne, .. })),
            "uxtb + cmp #0 + csel hi must fold to tst #0xff + csel ne: {:?}",
            mf_ux.blocks[0].insts
        );

        // 2b. `sxtb w9, w0; cmp w9, #0; cset w0, lt` -> single `ubfx w0, w0, #7, #1`!
        let mut mf_sx_cset = make_mfunc(vec![
            MInst::Extend { dst: x9, src: x0, dst_64: false, src_bits: 8, signed: true },
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x9, imm12: 0 },
            MInst::Cset { dst: x0, cond: Cond::Lt },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_sx_cset);
        assert!(
            matches!(
                mf_sx_cset.blocks[0].insts.as_slice(),
                [
                    MInst::Bitfield { dst, is64: false, signed: false, src, lsb: 7, width: 1 },
                    MInst::Ret { .. }
                ] if *dst == x0 && *src == x0
            ),
            "sxtb + cmp #0 + cset lt must collapse to single ubfx #7, #1: {:?}",
            mf_sx_cset.blocks[0].insts
        );

        // 2c. `sxtb w9, w0; cmp w9, #0; csel x0, x1, x2, ge` -> `tst w0, #0x80; csel x0, x1, x2, eq`!
        let mut mf_sx_csel = make_mfunc(vec![
            MInst::Extend { dst: x9, src: x0, dst_64: false, src_bits: 8, signed: true },
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x9, imm12: 0 },
            MInst::CSel { dst: x0, is64: true, op: CsOp::Csel, cond: Cond::Ge, tval: x1, fval: x2 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_sx_csel);
        assert!(
            !mf_sx_csel.blocks[0].insts.iter().any(|i| matches!(i, MInst::Extend { .. } | MInst::CmpImm { .. }))
                && mf_sx_csel.blocks[0].insts.iter().any(|i| matches!(i, MInst::TstImm { is64: false, lhs, .. } if *lhs == x0))
                && mf_sx_csel.blocks[0].insts.iter().any(|i| matches!(i, MInst::CSel { cond: Cond::Eq, .. })),
            "sxtb + cmp #0 + csel ge must fold to tst #0x80 + csel eq: {:?}",
            mf_sx_csel.blocks[0].insts
        );

        // 2d. Gap-1 `lsr x9, x0, #8; add x1, x1, #1; uxtb w9, w9` -> `add x1, x1, #1; ubfx x9, x0, #8, #8`!
        let mut mf_gap = make_mfunc(vec![
            MInst::ShiftImm { dst: x9, is64: true, kind: 1, lhs: x0, amt: 8 },
            MInst::AddSubImm { dst: x1, is64: true, is_sub: false, lhs: x1, imm12: 1, shift12: false },
            MInst::Extend { dst: x9, src: x9, dst_64: false, src_bits: 8, signed: false },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x9, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_gap);
        assert!(
            !mf_gap.blocks[0].insts.iter().any(|i| matches!(i, MInst::Extend { .. } | MInst::ShiftImm { .. }))
                && mf_gap.blocks[0]
                    .insts
                    .iter()
                    .any(|i| matches!(i, MInst::Bitfield { signed: false, src, lsb: 8, width: 8, .. } if *src == x0)),
            "gap-1 lsr + uxtb must fuse into ubfx: {:?}",
            mf_gap.blocks[0].insts
        );

        // 3. `prep_entry_shrink_wrap_a64`: `bb0` reads `x19` (`ldr x8, [x19, #8]`) AND `fast_exit` returns `x19`
        //    (`mov x0, x19; ret`) AND `bb0` has `mov x20, #0x1234` dead on `fast_exit`!
        //    Expected: `bb0` rewrites `[x19]` -> `[x0]` & sinks `mov x19, x0` + `mov x20, #0x1234` to `main_bb` (bb2),
        //    and `fast_exit` (bb1) rewrites `mov x0, x19; ret` -> `[Ret]`!
        let mut mf_sw = make_mfunc(vec![
            MInst::Mov { dst: x19, src: x0, class: RegClass::Gpr },
            MInst::MovImm { dst: x20, is64: true, val: 0x1234 },
            MInst::LdrImm { dst: x8, size: MemSize::U64, base: x19, off: 8 },
            MInst::Cbz { reg: x8, is64: true, nonzero: false, target: 1 },
            MInst::Jump(2),
        ]);
        mf_sw.blocks[0].succs = vec![1, 2];
        mf_sw.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::Mov { dst: x0, src: x19, class: RegClass::Gpr },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        mf_sw.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::Call {
                    target: MCallTarget::Direct(9),
                    arg_gpr_mask: 0,
                    arg_fpr_mask: 0,
                    ret_gpr_mask: 1,
                    ret_fpr_mask: 0,
                    clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                    clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                    lpad: None,
                    lpad_catch: false,
                },
                MInst::AluShift { dst: x10, is64: true, op: AluOp::Add, lhs: x19, rhs: x20, shift: ShiftKind::Lsl, amt: 0 },
                MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x10, shift: ShiftKind::Lsl, amt: 0 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        run(&mut mf_sw);
        assert!(
            mf_sw.blocks[0].insts.iter().any(|i| matches!(i, MInst::LdrImm { base, off: 8, .. } if *base == x0))
                && !mf_sw.blocks[0]
                    .insts
                    .iter()
                    .any(|i| matches!(i, MInst::Mov { dst, .. } | MInst::MovImm { dst, .. } if *dst == x19 || *dst == x20)),
            "bb0 must rewrite [x19] -> [x0] and sink mov x19/x20 into main_bb: {:?}",
            mf_sw.blocks[0].insts
        );
        assert!(
            matches!(mf_sw.blocks[1].insts.as_slice(), [MInst::Ret { .. }]),
            "fast_exit must rewrite `mov x0, x19; ret` -> `[Ret]` with zero callee-saved uses: {:?}",
            mf_sw.blocks[1].insts
        );
        assert!(
            mf_sw.blocks[2].insts.iter().any(|i| matches!(i, MInst::Mov { dst, src, .. } if *dst == x19 && *src == x0))
                && mf_sw.blocks[2].insts.iter().any(|i| matches!(i, MInst::MovImm { dst, val: 0x1234, .. } if *dst == x20)),
            "main_bb must receive sunk mov x19, x0 and mov x20, #0x1234: {:?}",
            mf_sw.blocks[2].insts
        );
    }

    /// Wave 123 (`#3162` §1 `/tmp/repro_f17_i128.rs` optfuzz catch):
    /// `fcmp; cset w9, hi; ...; cmp x9, #0; ccmp x16, x13, #0, eq; b.eq` MUST NOT delete `cmp x9, #0`
    /// while leaving `ccmp ..., eq` reading stale NZCV from `fcmp`!
    #[test]
    fn wave123_f17_cset_cmp0_before_ccmp_preserves_flags() {
        let d0 = VReg::phys(0);
        let d1 = VReg::phys(1);
        let x0 = VReg::phys(0);
        let x9 = VReg::phys(9);
        let x13 = VReg::phys(13);
        let x16 = VReg::phys(16);
        let mut mf = make_mfunc(vec![
            MInst::FCmp { is64: false, lhs: d0, rhs: d1 },
            MInst::Cset { dst: x9, cond: Cond::Hi },
            MInst::MovImm { dst: x13, is64: true, val: 0 },
            MInst::CmpImm { is64: true, is_cmn: false, lhs: x9, imm12: 0 },
            MInst::CCmpReg { is64: true, is_cmn: false, lhs: x16, rhs: x13, nzcv: 0, cond: Cond::Eq },
            MInst::BCond { cond: Cond::Eq, target: 2 },
            MInst::Jump(1),
        ]);
        mf.blocks[0].succs = vec![2, 1];
        mf.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        mf.blocks.push(crate::isel::MBlock::test_new(vec![
                MInst::MovImm { dst: x0, is64: true, val: 1 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        run(&mut mf);
        assert!(
            mf.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, MInst::CmpImm { lhs, imm12: 0, .. } if *lhs == x9)),
            "`cmp x9, #0` before `ccmp ..., eq` MUST be preserved (not deleted leaving stale `fcmp` flags!): {:?}",
            mf.blocks[0].insts
        );
    }

    /// Regression test for `#3304` (`glam-0.33.12::I16Vec4::yzwy` `-O3` silent miscompile) + latent self-alias guards
    /// on `BFI` and `BFXIL` fusion rules:
    /// 1. `lsr x9, x0, #16; orr x0, x9, x9, lsl #48` MUST NOT fuse into `extr x0, x9, x0, #16` (deleting `x9`'s def!).
    /// 2. `and x0, x0, #0xFFFF; orr x0, x0, x0, lsl #16` MUST NOT fuse into `bfi x0, x0, #16, #48`.
    /// 3. `and x0, x0, #~0xFFFF; ubfx x9, x0, #0, #16; orr x0, x0, x9` MUST NOT fuse into `bfxil x0, x0, #0, #16`.
    /// 4. Positive control: `lsr x9, x0, #16; orr x0, x9, x1, lsl #48` (`or != ol`) STILL fuses into `extr x0, x1, x0, #16`!
    #[test]
    fn wave124_glam_yzwy_extr_bfi_bfxil_self_alias_soundness() {
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x9 = VReg::phys(9);

        // 1. Exact `glam::I16Vec4::yzwy` pattern (`or == ol == x9`):
        let mut mf_yzwy = make_mfunc(vec![
            MInst::ShiftImm { dst: x9, is64: true, kind: 1, lhs: x0, amt: 16 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Orr, lhs: x9, rhs: x9, shift: ShiftKind::Lsl, amt: 48 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_yzwy);
        assert!(
            !mf_yzwy.blocks[0].insts.iter().any(|i| matches!(i, MInst::Extr { .. })),
            "`lsr x9, x0, #16; orr x0, x9, x9, lsl #48` MUST NOT fuse into `extr x0, x9, x0, #16`!: {:?}",
            mf_yzwy.blocks[0].insts
        );
        assert!(
            mf_yzwy.blocks[0].insts.iter().any(|i| matches!(i, MInst::ShiftImm { dst, kind: 1, amt: 16, .. } if *dst == x9)),
            "`lsr x9, x0, #16` MUST stay intact for `yzwy`: {:?}",
            mf_yzwy.blocks[0].insts
        );

        // 2. Self-aliased `and x0, x0, #0xFFFF; orr x0, x0, x0, lsl #16` MUST NOT become `bfi x0, x0, #16, #48`:
        let enc_lo16 = crate::isel::encode_logical_imm(0xFFFF, true).unwrap();
        let mut mf_bfi = make_mfunc(vec![
            MInst::LogicImm { dst: x0, is64: true, op: AluOp::And, lhs: x0, enc: enc_lo16 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Orr, lhs: x0, rhs: x0, shift: ShiftKind::Lsl, amt: 16 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_bfi);
        assert!(
            !mf_bfi.blocks[0].insts.iter().any(|i| matches!(i, MInst::BitfieldInsert { .. })),
            "self-aliased `and x0, #0xFFFF; orr x0, x0, x0, lsl #16` MUST NOT fuse into `bfi`: {:?}",
            mf_bfi.blocks[0].insts
        );

        // 3. Self-aliased `and x0, x0, #~0xFFFF; ubfx x9, x0, #0, #16; orr x0, x0, x9` MUST NOT become `bfxil x0, x0, #0, #16`:
        let enc_clr16 = crate::isel::encode_logical_imm(!0xFFFFu64, true).unwrap();
        let mut mf_bfxil = make_mfunc(vec![
            MInst::LogicImm { dst: x0, is64: true, op: AluOp::And, lhs: x0, enc: enc_clr16 },
            MInst::Bitfield { dst: x9, is64: true, signed: false, src: x0, lsb: 0, width: 16 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Orr, lhs: x0, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_bfxil);
        assert!(
            !mf_bfxil.blocks[0].insts.iter().any(|i| matches!(i, MInst::BitfieldInsert { .. })),
            "self-aliased `and x0, #~0xFFFF; ubfx x9, x0, #0, #16; orr x0, x0, x9` MUST NOT fuse into `bfxil`: {:?}",
            mf_bfxil.blocks[0].insts
        );

        // 4. Positive control: `lsr x9, x0, #16; orr x0, x9, x1, lsl #48` (`or != ol`) STILL fuses into `extr x0, x1, x0, #16`!
        let mut mf_ok = make_mfunc(vec![
            MInst::ShiftImm { dst: x9, is64: true, kind: 1, lhs: x0, amt: 16 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Orr, lhs: x9, rhs: x1, shift: ShiftKind::Lsl, amt: 48 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_ok);
        assert!(
            mf_ok.blocks[0].insts.iter().any(|i| matches!(i, MInst::Extr { dst, is64: true, hi, lo, lsb: 16 } if *dst == x0 && *hi == x1 && *lo == x0)),
            "disjoint `lsr x9, x0, #16; orr x0, x9, x1, lsl #48` must still fuse into `extr x0, x1, x0, #16`: {:?}",
            mf_ok.blocks[0].insts
        );
    }

    /// Wave 124+: Verifies `decode_logical_imm_a64`, `ConstNzcv`, `IntUn` const-folding (`Arc::drop` `mov #1; neg` -> `movn #0`),
    /// constant `TstImm`/`CmpImm`/`CSel` cascade folding (`serde_json::format_escaped_str_contents`), and intra-block
    /// `ShiftImm`/`AluShift` CSE + `orr xD, xLo, xHi, lsl #32` pack-then-unpack (`miniz_oxide`)!
    #[test]
    fn wave124_intun_const_nzcv_cascade_and_alu_pack_cse() {
        // 1. Exact round-trip of `decode_logical_imm_a64` across 32-bit & 64-bit masks:
        for &(is64, mask) in &[
            (false, 0xFFu64),
            (false, 0xFFFF),
            (false, 0x8000_0000),
            (false, 0x5555_5555),
            (false, 0xF000_0000),
            (false, 0x00FF_00FF),
            (true, 0xFF),
            (true, 0xFFFF_FFFF),
            (true, 1u64 << 63),
            (true, 0x8080_8080_8080_8080),
            (true, 0x5555_5555_5555_5555),
            (true, !0xFFFFu64),
        ] {
            let enc = crate::isel::encode_logical_imm(mask, is64).expect("encodable mask");
            assert_eq!(decode_logical_imm_a64(is64, enc), Some(mask), "is64={is64} mask={mask:#x}");
        }

        // 2. Exact `ConstNzcv::from_add_sub` edge cases (`0 - i32::MIN`, `i32::MIN - i32::MIN`, `u64::MAX + 1`):
        let f_sub_min = ConstNzcv::from_add_sub(false, true, 0, 0x8000_0000);
        assert!(f_sub_min.v && f_sub_min.n && !f_sub_min.z && !f_sub_min.c);
        assert!(f_sub_min.eval(Cond::Gt) && !f_sub_min.eval(Cond::Lt));
        let f_eq_min = ConstNzcv::from_add_sub(false, true, 0x8000_0000, 0x8000_0000);
        assert!(f_eq_min.z && f_eq_min.c && !f_eq_min.v && !f_eq_min.n);
        assert!(f_eq_min.eval(Cond::Eq) && f_eq_min.eval(Cond::Ge) && f_eq_min.eval(Cond::Le));
        let f_ovf64 = ConstNzcv::from_add_sub(true, false, u64::MAX, 1);
        assert!(f_ovf64.z && f_ovf64.c && !f_ovf64.v);

        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x2 = VReg::phys(2);
        let x9 = VReg::phys(9);
        let x10 = VReg::phys(10);
        let x11 = VReg::phys(11);
        let x12 = VReg::phys(12);
        let x16 = VReg::phys(16);
        let x17 = VReg::phys(17);

        // 3. `mov x10, #1; neg x0, x10` (`Arc::drop` / `fetch_sub`) -> single `MovImm(x0, u64::MAX)`!
        let mut mf_neg = make_mfunc(vec![
            MInst::MovImm { dst: x10, is64: true, val: 1 },
            MInst::IntUn { dst: x0, is64: true, op: IntUnOp::Neg, src: x10, bswap_16: false },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_neg);
        assert!(
            mf_neg.blocks[0].insts.iter().any(|i| matches!(i, MInst::MovImm { dst, is64: true, val: u64::MAX } if *dst == x0))
                && !mf_neg.blocks[0].insts.iter().any(|i| matches!(i, MInst::IntUn { .. })),
            "`mov x10, #1; neg x0, x10` must fold to `MovImm(x0, u64::MAX)`: {:?}",
            mf_neg.blocks[0].insts
        );

        // 4. `serde_json::format_escaped_str_contents` constant `TstImm`/`CmpImm`/`CSel` cascade -> single `MovImm(0x5c)`!
        let enc_ff = crate::isel::encode_logical_imm(0xFF, false).unwrap();
        let mut mf_json = make_mfunc(vec![
            MInst::MovImm { dst: x9, is64: false, val: 8 },
            MInst::TstImm { is64: false, lhs: x9, enc: enc_ff },
            MInst::MovImm { dst: x16, is64: false, val: 0x22 },
            MInst::MovImm { dst: x17, is64: false, val: 0x5c },
            MInst::CSel { dst: x12, is64: false, op: CsOp::Csel, cond: Cond::Eq, tval: x16, fval: x17 },
            MInst::CmpImm { is64: false, is_cmn: false, lhs: x9, imm12: 2 },
            MInst::CSel { dst: x0, is64: false, op: CsOp::Csel, cond: Cond::Eq, tval: x16, fval: x12 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_json);
        assert!(
            mf_json.blocks[0].insts.iter().any(|i| matches!(i, MInst::MovImm { dst, is64: false, val: 0x5c } if *dst == x0))
                && !mf_json.blocks[0].insts.iter().any(|i| matches!(i, MInst::TstImm { .. } | MInst::CmpImm { .. } | MInst::CSel { .. })),
            "constant TstImm/CmpImm/CSel cascade must collapse completely to MovImm(0x5c): {:?}",
            mf_json.blocks[0].insts
        );

        // 5. `miniz_oxide` duplicate `ShiftImm`/`AluShift` CSE + `orr xD, xLo, xHi, lsl #32` pack-then-unpack!
        let mut mf_cse = make_mfunc(vec![
            // Duplicate `add x10, x0, x1; add x11, x1, x0` (commutative CSE!) + duplicate `lsr x12, x2, #32; lsr x9, x2, #32`:
            MInst::AluShift { dst: x10, is64: true, op: AluOp::Add, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x11, is64: true, op: AluOp::Add, lhs: x1, rhs: x0, shift: ShiftKind::Lsl, amt: 0 },
            MInst::ShiftImm { dst: x12, is64: true, kind: 1, lhs: x2, amt: 32 },
            MInst::ShiftImm { dst: x9, is64: true, kind: 1, lhs: x2, amt: 32 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x10, rhs: x11, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x12, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_cse);
        let lsr32_cnt = mf_cse.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, MInst::ShiftImm { is64: true, kind: 1, amt: 32, .. }))
            .count();
        assert_eq!(lsr32_cnt, 1, "duplicate `lsr #32` must CSE to 1 shift: {:?}", mf_cse.blocks[0].insts);

        // 6. Pack-then-unpack: `x11` is NOT zext32 (live-in param `x0`) -> `lsr x10, x9, #32` MUST NOT drop `x0`'s upper 32 bits!
        let mut mf_dirty = make_mfunc(vec![
            MInst::AluShift { dst: x9, is64: true, op: AluOp::Orr, lhs: x0, rhs: x1, shift: ShiftKind::Lsl, amt: 32 },
            MInst::ShiftImm { dst: x0, is64: true, kind: 1, lhs: x9, amt: 32 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_dirty);
        assert!(
            mf_dirty.blocks[0].insts.iter().any(|i| matches!(i, MInst::ShiftImm { is64: true, kind: 1, amt: 32, .. })),
            "when xLo (`x0`) is NOT known zero-extended to 32b, `lsr #32` MUST NOT bypass `orr`: {:?}",
            mf_dirty.blocks[0].insts
        );
    }

    /// Wave 123: Verifies all 5 ARM64 `rustc-main` + `hashbrown` wins:
    /// 1. `#3414` `foldhash` zero-operand `AluShift` cascade folding,
    /// 2. Reverse `Cmp`/`Tst`-before-`Sub`/`And` -> `Subs`/`Ands` fusion (`DroplessArena` `dst == lhs` + negative test),
    /// 3. `Bitfield`/`LogicImm`/`Extend` CSE (`Sharded<HashTable>` duplicate `ubfx` + `add lsl #6`),
    /// 4. Multi-block `hashbrown`/`intern_ty` 8-byte NEON probe: `LdrReg(U64) + [dup.16b] + dup.2d` -> `LdrReg(F64)`,
    ///    `VecExtract(I64, 0)` -> `FMovGpr`, `movi #0; cmgt` -> `cmlt #0` (`Neon1`), and dead-hi64 `dup.2d` deletion,
    /// 5. Negative soundness tests proving `dup.2d` is PRESERVED whenever lane 1 / `VecReduceAdd` / `StrImm(V128)` / `Ret` reads hi64!
    #[test]
    fn wave123_rustc_hashbrown_zero_alu_rev_cmp_bitfield_cse_and_neon_probe() {
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x2 = VReg::phys(2);
        let x3 = VReg::phys(3);
        let x4 = VReg::phys(4);
        let x8 = VReg::phys(8);
        let x9 = VReg::phys(9);
        let x10 = VReg::phys(10);
        let x11 = VReg::phys(11);
        let x13 = VReg::phys(13);
        let x19 = VReg::phys(19);
        let x24 = VReg::phys(24);
        let x25 = VReg::phys(25);
        let x26 = VReg::phys(26);
        let v0 = VReg::phys(0);
        let v16 = VReg::phys(16);
        let v17 = VReg::phys(17);

        // 1. `#3414` `foldhash` 6-insn zero-`orr` cascade collapses completely!
        let mut mf_zero = make_mfunc(vec![
            MInst::Mov { dst: x2, src: PHYS_XZR, class: RegClass::Gpr },
            MInst::AluShift { dst: x19, is64: true, op: AluOp::Orr, lhs: x2, rhs: PHYS_XZR, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Mov { dst: x10, src: PHYS_XZR, class: RegClass::Gpr },
            MInst::AluShift { dst: x8, is64: true, op: AluOp::Orr, lhs: x2, rhs: x10, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x11, is64: true, op: AluOp::Orr, lhs: x19, rhs: x13, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x10, is64: true, op: AluOp::Orr, lhs: x11, rhs: PHYS_XZR, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Eor, lhs: x8, rhs: x4, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_zero);
        assert!(
            !mf_zero.blocks[0].insts.iter().any(|i| matches!(i, MInst::AluShift { .. })),
            "zero-operand AluShift cascade must leave ZERO AluShift ops: {:?}",
            mf_zero.blocks[0].insts
        );

        // 2. Reverse `CmpImm`/`TstImm`/`TstReg`-before-`Sub`/`And` -> `Subs`/`Ands` (incl. `dst == lhs`!).
        let enc_ff = crate::isel::encode_logical_imm(0xFF, true).unwrap();
        let mut mf_rev = make_mfunc(vec![
            MInst::CmpImm { is64: true, is_cmn: false, lhs: x9, imm12: 0x38 },
            MInst::AddSubImm { dst: x9, is64: true, is_sub: true, lhs: x9, imm12: 0x38, shift12: false },
            MInst::Cset { dst: x1, cond: Cond::Hs },
            MInst::TstImm { is64: true, lhs: x9, enc: enc_ff },
            MInst::LogicImm { dst: x9, is64: true, op: AluOp::And, lhs: x9, enc: enc_ff },
            MInst::Cset { dst: x2, cond: Cond::Ne },
            MInst::TstReg { is64: true, lhs: x9, rhs: x10, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x9, is64: true, op: AluOp::And, lhs: x10, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Cset { dst: x3, cond: Cond::Eq },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x9, rhs: x1, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x2, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x3, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_rev);
        let ri = &mf_rev.blocks[0].insts;
        assert!(
            ri.iter().any(|i| matches!(i, MInst::AddSubImmFlags { dst, is64: true, is_sub: true, lhs, imm12: 0x38, .. } if *dst == x9 && *lhs == x9))
                && ri.iter().any(|i| matches!(i, MInst::AndsImm { dst, is64: true, lhs, .. } if *dst == x9 && *lhs == x9))
                && ri.iter().any(|i| matches!(i, MInst::AndsReg { dst, is64: true, is_bic: false, .. } if *dst == x9))
                && !ri.iter().any(|i| matches!(i, MInst::CmpImm { .. } | MInst::TstImm { .. } | MInst::TstReg { .. })),
            "reverse Cmp/Tst + Sub/And must fuse into AddSubImmFlags/AndsImm/AndsReg: {ri:?}"
        );

        // 2b. Negative test: intervening write to `x9` between `cmp x9, #0x38` and `sub x9, x9, #0x38` MUST NOT fuse!
        let mut mf_rev_neg = make_mfunc(vec![
            MInst::CmpImm { is64: true, is_cmn: false, lhs: x9, imm12: 0x38 },
            MInst::AddSubImm { dst: x9, is64: true, is_sub: false, lhs: x9, imm12: 1, shift12: false },
            MInst::AddSubImm { dst: x9, is64: true, is_sub: true, lhs: x9, imm12: 0x38, shift12: false },
            MInst::Cset { dst: x0, cond: Cond::Hs },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_rev_neg);
        assert!(
            mf_rev_neg.blocks[0].insts.iter().any(|i| matches!(i, MInst::CmpImm { imm12: 0x38, .. })),
            "intervening clobber of `x9` MUST block reverse CmpImm+Sub fusion: {:?}",
            mf_rev_neg.blocks[0].insts
        );

        // 3. `Sharded<HashTable>` duplicate `ubfx` + `add lsl #6` CSE!
        let mut mf_bf = make_mfunc(vec![
            MInst::Bitfield { dst: x11, is64: true, signed: false, src: x10, lsb: 52, width: 5 },
            MInst::MovImm { dst: x26, is64: false, val: 1 },
            MInst::AluShift { dst: x25, is64: true, op: AluOp::Add, lhs: x9, rhs: x11, shift: ShiftKind::Lsl, amt: 6 },
            MInst::Bitfield { dst: x11, is64: true, signed: false, src: x10, lsb: 52, width: 5 },
            MInst::AluShift { dst: x9, is64: true, op: AluOp::Add, lhs: x9, rhs: x11, shift: ShiftKind::Lsl, amt: 6 },
            MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x9, imm12: 1, shift12: false },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x25, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x0, rhs: x26, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_bf);
        let bf_cnt = mf_bf.blocks[0].insts.iter().filter(|i| matches!(i, MInst::Bitfield { .. })).count();
        let sh_add_cnt = mf_bf.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, MInst::AluShift { op: AluOp::Add, shift: ShiftKind::Lsl, amt: 6, .. }))
            .count();
        assert_eq!(bf_cnt, 1, "duplicate ubfx must CSE to 1: {:?}", mf_bf.blocks[0].insts);
        assert_eq!(sh_add_cnt, 1, "duplicate `add ..., lsl #6` must CSE to 1: {:?}", mf_bf.blocks[0].insts);

        // 4. Multi-block `hashbrown`/`intern_ty` 8-byte NEON probe:
        //    `ldr x9, [x24, x3]; dup.16b v17, w25; dup.2d v16, x9; cmeq.16b v17, v16, v17; mov.d x9, v17[0]; cbz x9, miss`
        //    `miss: movi.16b v17, #0; cmgt.16b v17, v17, v16; mov.d x0, v17[0]; ret`
        use crate::isel::MemIdxExt;
        let mut mf_hb = MFunc {
            blocks: vec![
                MBlock::test_new(vec![
                        MInst::LdrReg { dst: x9, size: MemSize::U64, base: x24, idx: x3, scaled: false, ext: MemIdxExt::Lsl },
                        MInst::VecSplat { dst: v17, elem: VecElem::I8, src: x25 },
                        MInst::VecSplat { dst: v16, elem: VecElem::I64, src: x9 },
                        MInst::VecBin { dst: v17, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: v16, rhs: v17 },
                        MInst::VecExtract { dst: x9, elem: VecElem::I64, vec: v17, lane: 0 },
                        MInst::Cbz { reg: x9, is64: true, nonzero: false, target: 1 },
                        MInst::Mov { dst: x0, src: x9, class: RegClass::Gpr },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ], vec![1]),
                MBlock::test_new(vec![
                        MInst::VecSplat { dst: v17, elem: VecElem::I8, src: PHYS_XZR },
                        MInst::VecBin { dst: v17, elem: VecElem::I8, op: VecBinOp::CmGtS, lhs: v17, rhs: v16 },
                        MInst::VecExtract { dst: x0, elem: VecElem::I64, vec: v17, lane: 0 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ], vec![]),
            ],
            ..make_mfunc(vec![])
        };
        run(&mut mf_hb);
        let b0 = &mf_hb.blocks[0].insts;
        let b1 = &mf_hb.blocks[1].insts;
        assert!(
            b0.iter().any(|i| matches!(i, MInst::LdrReg { dst, size: MemSize::F64, .. } if *dst == v16)),
            "LdrReg(U64) + [dup.16b v17] + dup.2d v16 must fuse into LdrReg(F64, v16): {b0:?}"
        );
        assert!(
            !b0.iter().any(|i| matches!(i, MInst::VecSplat { elem: VecElem::I64 | VecElem::F64, .. })),
            "dead-hi64 `dup.2d v16, v16[0]` must be deleted completely across blocks: {b0:?}"
        );
        assert!(
            b1.iter().any(|i| matches!(i, MInst::Neon1 { dst, src, word: 0x4E20_A800 } if *dst == v17 && *src == v16))
                && !b1.iter().any(|i| matches!(i, MInst::VecSplat { .. } | MInst::VecMovi { .. } | MInst::VecBin { .. })),
            "miss-path `movi #0; cmgt` must fuse into 1-insn `cmlt.16b v17, v16, #0`: {b1:?}"
        );
        assert!(
            crate::emit_a64::emit_mfunc(&mf_hb).is_some(),
            "optimized hashbrown NEON probe must assemble cleanly in emit_a64!"
        );

        // 5. Negative soundness tests: `dup.2d` MUST be preserved whenever bits `64..128` are observable!
        // 5a. Lane 1 extraction (`VecExtract(I64, lane: 1)`):
        let mut mf_hi1 = make_mfunc(vec![
            MInst::LdrReg { dst: x9, size: MemSize::U64, base: x24, idx: x3, scaled: false, ext: MemIdxExt::Lsl },
            MInst::VecSplat { dst: v16, elem: VecElem::I64, src: x9 },
            MInst::VecBin { dst: v17, elem: VecElem::I8, op: VecBinOp::CmEq, lhs: v16, rhs: v16 },
            MInst::VecExtract { dst: x0, elem: VecElem::I64, vec: v17, lane: 1 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_hi1);
        assert!(
            mf_hi1.blocks[0].insts.iter().any(|i| matches!(i, MInst::VecSplat { elem: VecElem::F64, .. })),
            "lane-1 read MUST preserve `dup.2d`: {:?}",
            mf_hi1.blocks[0].insts
        );

        // 5b. Full 128-bit store (`StrImm(V128)`):
        let mut mf_hi2 = make_mfunc(vec![
            MInst::LdrReg { dst: x9, size: MemSize::U64, base: x24, idx: x3, scaled: false, ext: MemIdxExt::Lsl },
            MInst::VecSplat { dst: v16, elem: VecElem::I64, src: x9 },
            MInst::StrImm { src: v16, size: MemSize::V128, base: x0, off: 0 },
            MInst::Ret { ret_gpr_mask: 0, ret_fpr_mask: 0 },
        ]);
        run(&mut mf_hi2);
        assert!(
            mf_hi2.blocks[0].insts.iter().any(|i| matches!(i, MInst::VecSplat { elem: VecElem::F64, .. })),
            "V128 store MUST preserve `dup.2d`: {:?}",
            mf_hi2.blocks[0].insts
        );

        // 5c. Vector return (`Ret { ret_fpr_mask: 1 }` returning `v0`):
        let mut mf_hi3 = make_mfunc(vec![
            MInst::LdrReg { dst: x9, size: MemSize::U64, base: x24, idx: x3, scaled: false, ext: MemIdxExt::Lsl },
            MInst::VecSplat { dst: v0, elem: VecElem::I64, src: x9 },
            MInst::Ret { ret_gpr_mask: 0, ret_fpr_mask: 1 },
        ]);
        run(&mut mf_hi3);
        assert!(
            mf_hi3.blocks[0].insts.iter().any(|i| matches!(i, MInst::VecSplat { elem: VecElem::F64, .. })),
            "Ret(ret_fpr_mask=1) MUST preserve `dup.2d` on v0: {:?}",
            mf_hi3.blocks[0].insts
        );
    }

    #[test]
    fn wave126_alu_cse_gpr_alias_collapses_swisstable_probe_duplicates() {
        // Exact hot `TyCtxt::mk_args` SwissTable probe sequence from `rustc-main`:
        //   add x10, x1, x9; add x9, x1, x9
        //   and x9, x0, x9;  and x10, x10, x0
        //   sub x9, x19, x9, lsl #3; sub x21, x19, x10, lsl #3
        let (x0, x1, x9, x10, x19, x21) =
            (VReg::phys(0), VReg::phys(1), VReg::phys(9), VReg::phys(10), VReg::phys(19), VReg::phys(21));
        let mut mf = make_mfunc(vec![
            MInst::AluShift { dst: x10, is64: true, op: AluOp::Add, lhs: x1, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x9, is64: true, op: AluOp::Add, lhs: x1, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x9, is64: true, op: AluOp::And, lhs: x0, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x10, is64: true, op: AluOp::And, lhs: x10, rhs: x0, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: x9, is64: true, op: AluOp::Sub, lhs: x19, rhs: x9, shift: ShiftKind::Lsl, amt: 3 },
            MInst::AluShift { dst: x21, is64: true, op: AluOp::Sub, lhs: x19, rhs: x10, shift: ShiftKind::Lsl, amt: 3 },
            MInst::AluShift { dst: x0, is64: true, op: AluOp::Eor, lhs: x9, rhs: x21, shift: ShiftKind::Lsl, amt: 0 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf);
        let alu_cnt = mf.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, MInst::AluShift { op: AluOp::Add | AluOp::And | AluOp::Sub, .. }))
            .count();
        assert!(
            alu_cnt <= 3,
            "6 duplicate SwissTable probe ALU ops must collapse to <=3 via gpr_alias CSE (got {alu_cnt}): {:?}",
            mf.blocks[0].insts
        );
    }

    #[test]
    fn wave126_tls_addr_kills_callee_saved_dst_copy_and_const() {
        // Exact `crossbeam-channel` SIGSEGV repro: `mov x20, x24; TlsAddr { dst: x20 }; ldrb w9, [x20, #8]`.
        // `TlsAddr` writes callee-saved `dst = x20`, so `copy_src[20] = 24` MUST be killed before `[x20, #8]`!
        let (x0, x20, x24) = (VReg::phys(0), VReg::phys(20), VReg::phys(24));
        let mut mf = make_mfunc(vec![
            MInst::MovImm { dst: x24, is64: true, val: 1 },
            MInst::Mov { dst: x20, src: x24, class: RegClass::Gpr },
            MInst::TlsAddr { dst: x20, tlv: 0 },
            MInst::LdrImm { dst: x0, size: MemSize::U8, base: x20, off: 8 },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ]);
        run(&mut mf);
        let ldr = mf.blocks[0]
            .insts
            .iter()
            .find_map(|i| match *i {
                MInst::LdrImm { base, off: 8, .. } => Some(base),
                _ => None,
            })
            .expect("load from TlsAddr result must survive");
        assert_eq!(
            ldr, x20,
            "TlsAddr must kill copy_src[x20] so [x20, #8] is NEVER rewritten to [x24, #8]: {:?}",
            mf.blocks[0].insts
        );
    }

    #[test]
    fn wave127_exit_addr_cache_strips_scratch_x15_x17_across_jump_table() {
        // Exact `#3667` `-Oz` `rustc_mir_transform::shim::build_clone_shim` SIGSEGV repro:
        // `bb0` computes `add x21, x16, #8` (recording `cache[21] = AddImm { base_r: 16, imm12: 8 }`),
        // then exits via a 5-arm dense switch that `emit_a64.rs` (`detect_jump_table`) lowers using
        // `adr x16; ldrsw x17; add x16, x16, x17; br x16`, clobbering `x16`/`x17`!
        // `exit_addr_cache[0]` MUST strip `x15..=x17` so `bb1` never rewrites `ldr x0, [x21, #0x18]`
        // into `ldr x0, [x16, #0x20]`!
        let (x0, x1, x16, x21) = (VReg::phys(0), VReg::phys(1), VReg::phys(16), VReg::phys(21));
        let mut mf = MFunc {
            blocks: vec![
                MBlock::test_new(vec![
                        MInst::Mov { dst: x16, src: x0, class: RegClass::Gpr },
                        MInst::AddSubImm { dst: x21, is64: true, is_sub: false, lhs: x16, imm12: 8, shift12: false },
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x1, imm12: 0 },
                        MInst::BCond { cond: Cond::Eq, target: 1 },
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x1, imm12: 1 },
                        MInst::BCond { cond: Cond::Eq, target: 2 },
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x1, imm12: 2 },
                        MInst::BCond { cond: Cond::Eq, target: 3 },
                        MInst::CmpImm { is64: true, is_cmn: false, lhs: x1, imm12: 3 },
                        MInst::BCond { cond: Cond::Eq, target: 4 },
                        MInst::Jump(5),
                    ], vec![1, 2, 3, 4, 5]),
                MBlock::test_new(vec![
                        MInst::LdrImm { dst: x0, size: MemSize::U64, base: x21, off: 0x18 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ], vec![]),
                MBlock::test_new(vec![
                        MInst::LdrImm { dst: x0, size: MemSize::U64, base: x21, off: 0x10 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ], vec![]),
                MBlock::test_new(vec![
                        MInst::LdrImm { dst: x0, size: MemSize::U64, base: x21, off: 0x08 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ], vec![]),
                MBlock::test_new(vec![
                        MInst::LdrImm { dst: x0, size: MemSize::U64, base: x21, off: 0x00 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ], vec![]),
                MBlock::test_new(vec![
                        MInst::MovImm { dst: x0, is64: true, val: 999 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ], vec![]),
            ],
            saved_gpr_mask: 1u16 << (21 - 19),
            frameless: false,
            ..make_mfunc(vec![])
        };
        run(&mut mf);
        for (bi, expected_off) in [(1usize, 0x18i32), (2, 0x10), (3, 0x08), (4, 0x00)] {
            let ldr = mf.blocks[bi]
                .insts
                .iter()
                .find_map(|i| match *i {
                    MInst::LdrImm { base, off, .. } => Some((base, off)),
                    _ => None,
                })
                .expect("arm load must survive");
            assert_ne!(
                ldr.0, x16,
                "exit_addr_cache MUST strip x15..=x17 so bb{bi} never folds [x21, #{expected_off:#x}] onto jump-table scratch x16: {:?}",
                mf.blocks[bi].insts
            );
        }
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::ModuleBuf;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let nf = crate::emit_a64::emit_mfunc(&mf).expect("emit_mfunc");
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 8, funcs: 1, blocks: 1 }).unwrap();
            m.n_funcs = 1;
            m.entry_func = 0;
            m.names = vec!["_w127_jt_x16_cache".into()];
            m.native_fns = vec![Some(nf)];
            let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let f: extern "C" fn(*const u64, u64) -> u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w127_jt_x16_cache")).unwrap() as usize) };
            let data = [10u64, 20, 30, 40, 50];
            assert_eq!(f(data.as_ptr(), 0), 50);
            assert_eq!(f(data.as_ptr(), 1), 40);
            assert_eq!(f(data.as_ptr(), 2), 30);
            assert_eq!(f(data.as_ptr(), 3), 20);
            assert_eq!(f(data.as_ptr(), 4), 999);
        }
    }

    #[test]
    fn wave128_merge_identical_tail_blocks_collapses_2field_partial_eq_arms() {
        // Exact `TyKind::eq` post-regalloc shape: jump-table dispatches to 3 identical 2-field arms
        // (`ldr [x0,#16]; ldr [x1,#16]; cmp; b.eq bb_f2; mov w0,#0; ret` + `bb_f2: ldr [x0,#24]; ldr [x1,#24]; cmp; cset; ret`).
        // Bottom-up merging must collapse all 3 `bb_f2` leaves in Round 1 and all 3 `bb_head` arms in Round 2 -> 1 copy!
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x2 = VReg::phys(2);
        let x9 = VReg::phys(9);
        let x10 = VReg::phys(10);
        let mut blocks = vec![MBlock::test_new(vec![
                MInst::CmpImm { is64: true, is_cmn: false, lhs: x2, imm12: 2 },
                MInst::BCond { cond: Cond::Hi, target: 7 },
                // Jump table: tag 0 -> bb1, tag 1 -> bb3, tag 2 -> bb5
                MInst::Cbz { reg: x2, is64: false, nonzero: false, target: 1 },
                MInst::Jump(3),
                MInst::Jump(5),
                MInst::Trap,
            ], vec![1, 3, 5, 7])];
        for k in 0..3u32 {
            let f2_bb = 2 + k * 2;
            blocks.push(MBlock::test_new(vec![
                    MInst::LdrImm { dst: x10, size: MemSize::U64, base: x0, off: 16 },
                    MInst::LdrImm { dst: x9, size: MemSize::U64, base: x1, off: 16 },
                    MInst::CmpReg { is64: true, lhs: x10, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::BCond { cond: Cond::Eq, target: f2_bb },
                    MInst::MovImm { dst: x0, is64: false, val: 0 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ], vec![f2_bb]));
            blocks.push(MBlock::test_new(vec![
                    MInst::LdrImm { dst: x10, size: MemSize::U64, base: x0, off: 24 },
                    MInst::LdrImm { dst: x9, size: MemSize::U64, base: x1, off: 24 },
                    MInst::CmpReg { is64: true, lhs: x10, rhs: x9, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::Cset { dst: x0, cond: Cond::Eq },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ], vec![]));
        }
        blocks.push(MBlock::test_new(vec![
                MInst::MovImm { dst: x0, is64: false, val: 1 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        let mut mf = MFunc { blocks, frameless: true, ..make_mfunc(vec![]) };
        run(&mut mf);
        let non_empty = mf.blocks.iter().filter(|b| !b.insts.is_empty()).count();
        assert_eq!(
            non_empty, 4,
            "3 identical 2-field PartialEq arms (8 blocks) must bottom-up merge into 4 non-empty blocks (bb0, head, f2, default): {:?}",
            mf.blocks
        );
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::ModuleBuf;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            let nf = crate::emit_a64::emit_mfunc(&mf).expect("emit_mfunc");
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 8, funcs: 1, blocks: 1 }).unwrap();
            m.n_funcs = 1;
            m.entry_func = 0;
            m.names = vec!["_w128_merge_2field".into()];
            m.native_fns = vec![Some(nf)];
            let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let f: extern "C" fn(*const u64, *const u64, u64) -> u8 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w128_merge_2field")).unwrap() as usize) };
            let a = [0u64, 0, 111, 222];
            let b_eq = [9u64, 9, 111, 222];
            let b_ne1 = [0u64, 0, 112, 222];
            let b_ne2 = [0u64, 0, 111, 223];
            for tag in 0..3u64 {
                assert_eq!(f(a.as_ptr(), b_eq.as_ptr(), tag), 1);
                assert_eq!(f(a.as_ptr(), b_ne1.as_ptr(), tag), 0);
                assert_eq!(f(a.as_ptr(), b_ne2.as_ptr(), tag), 0);
            }
            assert_eq!(f(a.as_ptr(), b_ne1.as_ptr(), 3), 1);
        }
    }

    #[test]
    fn wave128_dead_spill_store_elim_preserves_spills_live_across_jump_table() {
        // Regression for Wave 128 P0 (`#3719`, `rustc_codegen_llvm::target_machine_factory`):
        // A 5-entry jump-table dispatch block `[StrSpill([sp,#0]), ..., Cbz(t0), Jump(t1..t4), Trap]`
        // ends in `MInst::Trap` preceded by `Jump`/`Cbz` targets. `dead_spill_store_elim` MUST
        // propagate `live_in[t0..t4]` backwards across `Trap` and preserve the live `StrSpill`!
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x9 = VReg::phys(9);
        let mut blocks = vec![MBlock::test_new(vec![
                MInst::StrSpill { src: x0, size: MemSize::U64, off: 0 },
                MInst::CmpImm { is64: true, is_cmn: false, lhs: x1, imm12: 4 },
                MInst::BCond { cond: Cond::Hi, target: 6 },
                MInst::Cbz { reg: x1, is64: false, nonzero: false, target: 1 },
                MInst::Jump(2),
                MInst::Jump(3),
                MInst::Jump(4),
                MInst::Jump(5),
                MInst::Trap,
            ], vec![1, 2, 3, 4, 5, 6])];
        for k in 1..=5u16 {
            blocks.push(MBlock::test_new(vec![
                    MInst::MovImm { dst: x0, is64: true, val: 0 },
                    MInst::LdrSpill { dst: x9, size: MemSize::U64, off: 0 },
                    MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x9, imm12: k * 10, shift12: false },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ], vec![]));
        }
        blocks.push(MBlock::test_new(vec![
                MInst::MovImm { dst: x0, is64: true, val: 99 },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ], vec![]));
        let mut mf = MFunc { blocks, frame_bytes: 16, frameless: false, ..make_mfunc(vec![]) };
        dead_spill_store_elim(&mut mf, &[]);
        assert!(
            mf.blocks[0].insts.iter().any(|i| matches!(i, MInst::StrSpill { off: 0, .. })),
            "StrSpill live across jump-table Trap terminator MUST NOT be deleted: {:?}",
            mf.blocks[0].insts
        );
        #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
        {
            use concorde_codegen::ir::ModuleBuf;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            run(&mut mf);
            let nf = crate::emit_a64::emit_mfunc(&mf).expect("emit_mfunc");
            let ctx = concorde_gpu::MetalContext::host_only();
            let mut m = ModuleBuf::new(&ctx, concorde_codegen::ir::Caps { ops: 8, funcs: 1, blocks: 1 }).unwrap();
            m.n_funcs = 1;
            m.entry_func = 0;
            m.names = vec!["_w128_jt_spill_live".into()];
            m.native_fns = vec![Some(nf)];
            let jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).unwrap();
            let f: extern "C" fn(u64, u64) -> u64 =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w128_jt_spill_live")).unwrap() as usize) };
            assert_eq!(f(100, 0), 110);
            assert_eq!(f(100, 1), 120);
            assert_eq!(f(100, 2), 130);
            assert_eq!(f(100, 3), 140);
            assert_eq!(f(100, 4), 150);
            assert_eq!(f(100, 5), 99);
        }
    }

    /// Wave 129: Verifies `merge_identical_tail_blocks_a64` merges byte-identical unwind landing pads (remapping
    /// `Call::lpad`), cascades bottom-up to merge identical throwing-call blocks sharing the canonical landing pad,
    /// and merges identical cold tail blocks with `25..=64` instructions while leaving non-identical blocks intact.
    #[test]
    fn wave129_merge_identical_lpad_and_64_insn_tails_a64() {
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let mut long_cold = Vec::new();
        for i in 0..30u16 {
            long_cold.push(MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: i + 1, shift12: false });
        }
        long_cold.push(MInst::Trap);
        let call_with_lpad = |lp: u32| {
            vec![
                MInst::Call {
                    target: MCallTarget::Direct(7),
                    arg_gpr_mask: 1,
                    arg_fpr_mask: 0,
                    ret_gpr_mask: 1,
                    ret_fpr_mask: 0,
                    clobber_gpr: 0x7FFFF,
                    clobber_fpr: 0xFFFF_00FF,
                    lpad: Some(lp),
                    lpad_catch: false,
                },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
            ]
        };
        let lpad_body = vec![
            MInst::MovImm { dst: x0, is64: true, val: 0xDEAD },
            MInst::Trap,
        ];
        let mut mf = MFunc::test_new(vec![
            // bb0: dispatch to bb1 / bb2 / bb5 / bb6
            MBlock::test_new(
                vec![
                    MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 1 },
                    MInst::Cbz { reg: x1, is64: true, nonzero: false, target: 2 },
                    MInst::CmpImm { is64: true, is_cmn: false, lhs: x0, imm12: 7 },
                    MInst::BCond { cond: Cond::Eq, target: 5 },
                    MInst::Jump(6),
                ],
                vec![1, 2, 5, 6],
            ),
            // bb1 & bb2: throwing calls pointing to separate but byte-identical landing pads bb3 & bb4!
            MBlock::test_new(call_with_lpad(3), vec![3]),
            MBlock::test_new(call_with_lpad(4), vec![4]),
            // bb3 & bb4: identical cold unwind landing pads
            MBlock { insts: lpad_body.clone(), succs: vec![], loop_depth: 0, is_cold: true },
            MBlock { insts: lpad_body, succs: vec![], loop_depth: 0, is_cold: true },
            // bb5 & bb6: identical 31-insn (> 24!) cold tail blocks
            MBlock { insts: long_cold.clone(), succs: vec![], loop_depth: 0, is_cold: true },
            MBlock { insts: long_cold, succs: vec![], loop_depth: 0, is_cold: true },
        ]);
        merge_identical_tail_blocks_a64(&mut mf);
        // Round 1 merges bb4 -> bb3 AND bb6 -> bb5; Round 2 merges bb2 -> bb1 once their lpad targets match!
        assert!(mf.blocks[4].insts.is_empty(), "duplicate landing pad bb4 must merge into bb3");
        assert!(mf.blocks[2].insts.is_empty(), "duplicate throwing-call block bb2 must merge into bb1 in round 2");
        assert!(mf.blocks[6].insts.is_empty(), "duplicate 31-insn cold tail bb6 must merge into bb5");
        assert!(!mf.blocks[1].insts.is_empty() && !mf.blocks[3].insts.is_empty() && !mf.blocks[5].insts.is_empty());
        assert!(
            matches!(mf.blocks[1].insts[0], MInst::Call { lpad: Some(3), .. }),
            "canonical bb1 must still reference canonical lpad bb3: {:?}",
            mf.blocks[1].insts
        );
        // Verify bb0's branches now target canonical blocks 1 and 5 only (no dangling 2 or 6).
        for inst in &mf.blocks[0].insts {
            match *inst {
                MInst::Cbz { target: t, .. } | MInst::BCond { target: t, .. } | MInst::Jump(t) => {
                    assert!(t == 1 || t == 5, "dangling unremapped target bb{t} in bb0: {:?}", mf.blocks[0].insts);
                }
                _ => {}
            }
        }
    }

    #[test]
    fn wave130_merge_common_cold_suffixes_a64() {
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let call_panic = MInst::Call {
            target: MCallTarget::Direct(42),
            arg_gpr_mask: 3,
            arg_fpr_mask: 0,
            ret_gpr_mask: 0,
            ret_fpr_mask: 0,
            clobber_gpr: 0x7FFFF,
            clobber_fpr: 0xFFFF_00FF,
            lpad: None,
            lpad_catch: false,
        };
        let mut mf = MFunc::test_new(vec![
            MBlock::test_new(
                vec![
                    MInst::Cbz { reg: x0, is64: true, nonzero: false, target: 1 },
                    MInst::Cbz { reg: x1, is64: true, nonzero: false, target: 2 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                vec![1, 2],
            ),
            // bb1 & bb2: distinct prefixes (`val: 10` vs `val: 20`), identical 4-insn cold tail.
            MBlock {
                insts: vec![
                    MInst::MovImm { dst: x0, is64: true, val: 10 },
                    MInst::MovImm { dst: x1, is64: true, val: 1 },
                    MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 4, shift12: false },
                    call_panic.clone(),
                    MInst::Trap,
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: true,
            },
            MBlock {
                insts: vec![
                    MInst::MovImm { dst: x0, is64: true, val: 20 },
                    MInst::MovImm { dst: x1, is64: true, val: 1 },
                    MInst::AddSubImm { dst: x0, is64: true, is_sub: false, lhs: x0, imm12: 4, shift12: false },
                    call_panic,
                    MInst::Trap,
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: true,
            },
        ]);
        let before_insts: usize = mf.blocks.iter().map(|b| b.insts.len()).sum();
        merge_common_cold_suffixes_a64(&mut mf);
        let after_insts: usize = mf.blocks.iter().map(|b| b.insts.len()).sum();
        assert_eq!(mf.blocks.len(), 4, "must outline 1 shared cold tail block bb3");
        assert!(mf.blocks[3].is_cold && mf.blocks[3].insts.len() == 4);
        assert!(matches!(mf.blocks[1].insts.last(), Some(MInst::Jump(3))));
        assert!(matches!(mf.blocks[2].insts.last(), Some(MInst::Jump(3))));
        assert!(after_insts < before_insts, "expected fewer insns: {before_insts} -> {after_insts}");
    }
}
