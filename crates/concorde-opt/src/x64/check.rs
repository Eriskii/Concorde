//! Checks of the x86-64 backend's own output, for tests and for finding a miscompile.
//!
//! [`undefined_read`] proves that no instruction of an allocated function reads a register that some path to it has not
//! written. A pass that deletes or moves an instruction it should not have shows up here at once, in the function and
//! at the instruction, instead of as a wrong result much later.
//!
//! [`lost_flags`] does the same for the flags: nothing between the instruction that sets them and the one that reads them
//! writes them, a constant 0 included (it is made with `xor`).
//!
//! `CONCORDE_X64_CHECK=1` runs it on every function (a debug build always does); `CONCORDE_X64_DUMP=NAME` prints the
//! functions whose name contains `NAME` after each stage.

use std::sync::OnceLock;

use super::mir::{CALLEE_SAVED_GPR_MASK, RAX, RBP, RCX, RDI, RDX, RSI, RSP, SCRATCH_GPR, SCRATCH_XMM};
use super::mir::{
    X64AluOp, X64CallTarget, X64Func, X64Inst, X64Mem, X64MemSize, X64Reg, X64RegClass, X64UnaryOp,
};
use crate::ir::VecElem;

/// Registers a function may read before it writes them: the arguments (xmm0-7, and rax: the number of vector
/// arguments of a variadic call), and the stack.
const ENTRY_GPRS: u32 = 1 << RAX | 1 << RDI | 1 << RSI | 1 << RDX | 1 << RCX | 1 << 8 | 1 << 9 | 1 << RSP | 1 << RBP;
const ENTRY_XMMS: u32 = 0xFF << 16;

/// Bits of GPRs (0..=15) and XMM registers (16..=31).
fn bit(r: X64Reg, class: X64RegClass) -> u32 {
    if !r.is_phys() {
        return 0;
    }
    match class {
        X64RegClass::Gpr => 1 << r.phys_num(),
        X64RegClass::Xmm => 1 << (16 + r.phys_num()),
    }
}

fn elem_class(e: VecElem) -> X64RegClass {
    if matches!(e, VecElem::F32 | VecElem::F64) { X64RegClass::Xmm } else { X64RegClass::Gpr }
}

/// The registers `inst` reads and those it writes (`bits 0..16` = GPR, `bits 16..32` = XMM).
/// When `strict` is `false` (for `undefined_read`), spill saves, `Ret`, and self-zeroing `xor/sub/sbb r, r` are ignored.
pub(super) fn phys_rw_masks(inst: &X64Inst, strict: bool) -> (u32, u32) {
    use X64RegClass::{Gpr, Xmm};
    let (g, x) = (|r| bit(r, Gpr), |r| bit(r, Xmm));
    let mem = |m: &X64Mem| {
        let mut b = 0;
        m.for_each_use(|r| b |= bit(r, Gpr));
        b
    };
    match inst {
        X64Inst::Mov { dst, src, class } => (bit(*src, *class), bit(*dst, *class)),
        X64Inst::Load { dst, size, mem: m } => (mem(m), bit(*dst, size.class())),
        // Saving a register to a spill slot is not a use of its value for `undefined_read`.
        X64Inst::Store { mem: X64Mem::Spill { .. }, .. } if !strict => (0, 0),
        X64Inst::Store { src, size, mem: m } => (mem(m) | bit(*src, size.class()), 0),
        X64Inst::StoreImm { mem: m, .. } | X64Inst::AluToMemImm { mem: m, .. } => (mem(m), 0),
        X64Inst::AluToMem { mem: m, src, .. } => (mem(m) | g(*src), 0),
        X64Inst::FltBin { dst, lhs, rhs, .. }
        | X64Inst::FltMinMax { dst, lhs, rhs, .. }
        | X64Inst::VecBin { dst, lhs, rhs, .. }
        | X64Inst::VecTbl { dst, table: lhs, idx: rhs, .. }
        | X64Inst::VecUnpackLo64 { dst, lo: lhs, hi: rhs }
        | X64Inst::VecAndNot { dst, not_lhs: lhs, rhs } => (x(*lhs) | x(*rhs), x(*dst)),
        X64Inst::FltBinMem { dst, lhs, mem: m, .. }
        | X64Inst::FltMinMaxMem { dst, lhs, mem: m, .. }
        | X64Inst::VecBinMem { dst, lhs, mem: m, .. } => {
            (x(*lhs) | mem(m), x(*dst))
        }
        X64Inst::Fma { dst, acc, a, b, .. } => (x(*acc) | x(*a) | x(*b), x(*dst)),
        X64Inst::FltUn { dst, src, .. }
        | X64Inst::VecUn { dst, src, .. }
        | X64Inst::VecRot32Imm { dst, src, .. }
        | X64Inst::FpCvt { dst, src, .. } => {
            (x(*src), x(*dst))
        }
        X64Inst::UComi { lhs, rhs, .. } => (x(*lhs) | x(*rhs), 0),
        X64Inst::UComiMem { lhs, mem: m, .. } => (x(*lhs) | mem(m), 0),
        X64Inst::IntToFlt { dst, src, .. } => (g(*src), x(*dst)),
        X64Inst::FltToInt { dst, src, .. } => (x(*src), g(*dst)),
        X64Inst::MovGprXmm { dst, src, to_xmm: true, .. } => (g(*src), x(*dst)),
        X64Inst::MovGprXmm { dst, src, to_xmm: false, .. } => (x(*src), g(*dst)),
        X64Inst::VecConst { dst, .. } | X64Inst::VecConst128 { dst, .. } => (0, x(*dst)),
        X64Inst::VecSplat { dst, elem, src } => (bit(*src, elem_class(*elem)), x(*dst)),
        X64Inst::VecBsl { dst, mask, tval, fval } => (x(*mask) | x(*tval) | x(*fval), x(*dst)),
        X64Inst::VecBlendv { dst, fval, tval } => (x(*fval) | x(*tval) | 1 << 16, x(*dst)),
        X64Inst::VecExtract { dst, elem, vec, .. } | X64Inst::VecReduceAdd { dst, elem, vec } => {
            (x(*vec), bit(*dst, elem_class(*elem)))
        }
        X64Inst::VecAnyTrue { dst, vec, .. } | X64Inst::VecFirstTrue { dst, mask: vec, .. } => (x(*vec), g(*dst)),
        X64Inst::PTest { vec } => (x(*vec), 0),
        X64Inst::VecInsert { dst, elem, vec, val, .. } => (x(*vec) | bit(*val, elem_class(*elem)), x(*dst)),
        X64Inst::Call { target, arg_gpr_mask, arg_xmm_mask, ret_gpr_mask, ret_xmm_mask, .. } => {
            let t = if let X64CallTarget::Indirect(r) = target { g(*r) } else { 0 };
            (
                t | *arg_gpr_mask as u32 | (*arg_xmm_mask as u32) << 16,
                *ret_gpr_mask as u32 | (*ret_xmm_mask as u32) << 16,
            )
        }
        X64Inst::TailCall { target, arg_gpr_mask, arg_xmm_mask } => {
            let t = if let X64CallTarget::Indirect(r) = target { g(*r) } else { 0 };
            (t | *arg_gpr_mask as u32 | (*arg_xmm_mask as u32) << 16, 0)
        }
        X64Inst::Ret { ret_gpr_mask, ret_xmm_mask } => {
            if strict { (*ret_gpr_mask as u32 | (*ret_xmm_mask as u32) << 16, 0) } else { (0, 0) }
        }
        X64Inst::ParCopy(moves) => {
            moves.iter().fold((0, 0), |(r, w), m| (r | bit(m.src, m.class), w | bit(m.dst, m.class)))
        }
        X64Inst::JmpTable { idx, tmp, .. } => (g(*idx), if tmp.is_phys() { g(*tmp) } else { 0 }),
        // `xor r, r` and `sbb r, r` read a register for form only.
        X64Inst::Alu { dst, lhs, rhs, op: super::mir::X64AluOp::Xor | super::mir::X64AluOp::Sub, .. }
            if !strict && lhs == rhs =>
        {
            (0, g(*dst))
        }
        X64Inst::AdcSbb { dst, lhs, rhs, is_sub: true, .. } if !strict && lhs == rhs => (0, g(*dst)),
        _ => {
            let (mut r, mut w) = (0, 0);
            inst.for_each_use(|u| r |= bit(u, Gpr));
            inst.for_each_def(|d| w |= bit(d, Gpr));
            (r, w)
        }
    }
}

/// The registers `inst` reads and those it writes. A register it leaves with no useful value is in neither.
#[inline]
pub(super) fn reads_writes(inst: &X64Inst) -> (u32, u32) {
    phys_rw_masks(inst, false)
}

/// The registers `inst` destroys.
pub(super) fn clobbers(inst: &X64Inst) -> u32 {
    let mut m = inst.clobber_gpr_mask() as u32 | (inst.clobber_xmm_mask() as u32) << 16;
    if let X64Inst::MulHi { .. } | X64Inst::DivMod { .. } | X64Inst::AtomicCas { .. } | X64Inst::AtomicRmw { .. } = inst
    {
        m = 0; // rax and rdx hold their results
    }
    let scratch = inst.scratch_use();
    m | (scratch.0 as u32) << SCRATCH_GPR | (scratch.1 as u32) << (16 + SCRATCH_XMM)
}

/// The general and the vector registers among the operands of `inst`.
pub fn operands(inst: &X64Inst) -> (u16, u16) {
    let (r, w) = reads_writes(inst);
    ((r | w) as u16, ((r | w) >> 16) as u16)
}

/// The first read of a register or spill slot that some path from the entry has not written: `(block, index, what)`.
/// Blocks nothing reaches are skipped.
pub fn undefined_read(mf: &X64Func) -> Option<(usize, usize, String)> {
    let nb = mf.blocks.len();
    let n_spill = 1 + mf.frame_bytes.max(mf.local_bytes) as usize / 8;
    // What is defined at the start of each block: `None` until a predecessor has been seen.
    let mut ins: Vec<Option<(u32, Vec<bool>)>> = vec![None; nb];
    ins[0] = Some((ENTRY_GPRS | ENTRY_XMMS | mf.pinned_entry_gpr_mask as u32, vec![false; n_spill]));
    let mut work = vec![0usize];
    let mut found: Option<(usize, usize, String)> = None;
    // Two rounds: reach the fixed point (definitions only shrink), then report against it.
    for report in [false, true] {
        if report {
            work = (0..nb).filter(|&b| ins[b].is_some()).collect();
            work.reverse();
        }
        while let Some(b) = work.pop() {
            let (mut regs, mut spills) = ins[b].clone().expect("reached");
            let mut flow = |t: usize, regs: u32, spills: &[bool], work: &mut Vec<usize>| {
                if report || t >= nb {
                    return;
                }
                match &mut ins[t] {
                    Some((r, s)) => {
                        let (nr, mut changed) = (*r & regs, false);
                        changed |= nr != *r;
                        *r = nr;
                        for (a, b) in s.iter_mut().zip(spills) {
                            changed |= *a && !*b;
                            *a &= *b;
                        }
                        if !changed {
                            return;
                        }
                    }
                    none => *none = Some((regs, spills.to_vec())),
                }
                if !work.contains(&t) {
                    work.push(t);
                }
            };
            let mut falls = true;
            for (i, inst) in mf.blocks[b].insts.iter().enumerate() {
                let (r, w) = reads_writes(inst);
                if report && found.is_none() && r & !regs != 0 {
                    let n = (r & !regs).trailing_zeros();
                    let name = if n < 16 { format!("gpr {n}") } else { format!("xmm{}", n - 16) };
                    found = Some((b, i, name));
                }
                if let X64Inst::AluMem { mem: X64Mem::Spill { off }, .. }
                | X64Inst::ImulMem { mem: X64Mem::Spill { off }, .. }
                | X64Inst::ImulMemImm { mem: X64Mem::Spill { off }, .. }
                | X64Inst::CMovMem { mem: X64Mem::Spill { off }, .. }
                | X64Inst::FltBinMem { mem: X64Mem::Spill { off }, .. }
                | X64Inst::FltMinMaxMem { mem: X64Mem::Spill { off }, .. }
                | X64Inst::UComiMem { mem: X64Mem::Spill { off }, .. }
                | X64Inst::VecBinMem { mem: X64Mem::Spill { off }, .. }
                | X64Inst::AluToMem { mem: X64Mem::Spill { off }, .. }
                | X64Inst::AluToMemImm { mem: X64Mem::Spill { off }, .. }
                | X64Inst::CmpMemImm { mem: X64Mem::Spill { off }, .. }
                | X64Inst::TestMemImm { mem: X64Mem::Spill { off }, .. }
                | X64Inst::CmpMem { mem: X64Mem::Spill { off }, .. } = inst
                    && report
                    && found.is_none()
                    && !spills.get(*off as usize / 8).copied().unwrap_or(false)
                {
                    found = Some((b, i, format!("spill slot {off}")));
                }
                if let X64Inst::Call { lpad: Some(lp), .. } = inst {
                    // The unwinder keeps callee-saved registers and passes the exception in rax and rdx.
                    let kept = regs & (CALLEE_SAVED_GPR_MASK as u32 | 1 << RSP | 1 << RBP);
                    flow(*lp as usize, kept | 1 << RAX | 1 << RDX, &spills, &mut work);
                }
                let stored = if let X64Inst::Store { src, size, mem: X64Mem::Spill { .. } } = inst {
                    regs & bit(*src, size.class()) != 0
                } else {
                    false
                };
                regs = regs & !clobbers(inst) | w;
                match inst {
                    X64Inst::Store { size, mem: X64Mem::Spill { off }, .. } => {
                        let words = if *size == X64MemSize::V128 { 2 } else { 1 };
                        for s in spills.iter_mut().skip(*off as usize / 8).take(words) {
                            *s = stored;
                        }
                    }
                    X64Inst::StoreImm { mem: X64Mem::Spill { off }, .. } => {
                        if let Some(s) = spills.get_mut(*off as usize / 8) {
                            *s = true;
                        }
                    }
                    X64Inst::Load { mem: X64Mem::Spill { off }, .. }
                        if !spills.get(*off as usize / 8).copied().unwrap_or(false) =>
                    {
                        regs &= !w;
                    }
                    _ => {}
                }
                match inst {
                    X64Inst::Jcc { target, .. } | X64Inst::JmpFcc { target, .. } => {
                        flow(*target as usize, regs, &spills, &mut work);
                    }
                    X64Inst::Jmp(t) => {
                        flow(*t as usize, regs, &spills, &mut work);
                        falls = false;
                    }
                    X64Inst::JmpTable { targets, .. } => {
                        for t in targets {
                            flow(*t as usize, regs, &spills, &mut work);
                        }
                        falls = false;
                    }
                    X64Inst::Ret { .. } | X64Inst::TailCall { .. } | X64Inst::Trap => falls = false,
                    _ => {}
                }
                if !falls {
                    break;
                }
            }
            if falls {
                flow(b + 1, regs, &spills, &mut work);
            }
        }
    }
    found
}

/// What the flags say at a point of a block.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Flags {
    /// Nothing: the start of a block (no flag lives across blocks), or what an instruction left behind that has no use
    /// for them.
    Lost,
    /// An integer result or comparison without a carry: `test`, `and`, `or`, `xor`.
    Logic,
    /// The carry or borrow of an addition or subtraction, with the rest of its flags.
    Carry { is_sub: bool },
    /// The upper half of a 128-bit addition, subtraction or comparison. No longer number is ever computed, so its carry
    /// is never added to anything.
    Upper,
    /// A comparison of floats.
    Float,
    /// `bt` bit-test (`CF` only; `ZF`/`SF`/`OF`/`PF` undefined). Only `B`/`Ae` (`jc`/`jnc`/`setc`/`setnc`/`cmovc`/`cmovnc`) may read it.
    BitCarry,
    /// Non-zero `shl`/`shr`/`sar r, imm8` (`ZF`/`SF` defined; `OF` undefined for `imm > 1`). Only `E`/`Ne`/`S`/`Ns` may read it.
    ZeroSign,
    /// Byte-narrowed `test r8, imm8` / `test byte [mem], imm8` with `imm in 128..=255` (`ZF` exact; `SF = bit7` differs from 32-bit `SF=0`). Only `E`/`Ne` may read it.
    ZeroOnly,
    /// Byte-narrowed `cmp r8, imm8` (`zext_bits[lhs] <= 8`, `imm in 128..=255`): `ZF`/`CF` exact, signed `SF`/`OF` differ. Only unsigned/equality (`E`/`Ne`/`B`/`Be`/`A`/`Ae`) may read it.
    UnsignedOnly,
}

/// The flags after `inst`, which were `before`. An instruction not named here counts as writing them.
fn flags_after(inst: &X64Inst, before: Flags) -> Flags {
    let of = |op: X64AluOp| match op {
        X64AluOp::Add => Flags::Carry { is_sub: false },
        X64AluOp::Sub => Flags::Carry { is_sub: true },
        X64AluOp::And | X64AluOp::Or | X64AluOp::Xor => Flags::Logic,
    };
    match inst {
        X64Inst::Alu { op, .. }
        | X64Inst::AluImm { op, .. }
        | X64Inst::AluMem { op, .. }
        | X64Inst::AluToMem { op, .. }
        | X64Inst::AluToMemImm { op, .. } => of(*op),
        X64Inst::Cmp { .. } | X64Inst::CmpImm { .. } | X64Inst::CmpMem { .. } | X64Inst::CmpMemImm { .. } => {
            Flags::Carry { is_sub: true }
        }
        X64Inst::CmpImm8 { .. } => Flags::UnsignedOnly,
        X64Inst::Unary { op: X64UnaryOp::Neg, .. } => Flags::Carry { is_sub: true },
        X64Inst::TestImm { imm, .. } if (128..=255).contains(imm) => Flags::ZeroOnly,
        X64Inst::TestMemImm { size, imm, .. } if size.bytes() > 1 && (128..=255).contains(imm) => Flags::ZeroOnly,
        X64Inst::Test { .. }
        | X64Inst::TestImm { .. }
        | X64Inst::TestMemImm { .. }
        | X64Inst::PTest { .. }
        | X64Inst::Andn { .. } => {
            Flags::Logic
        }
        X64Inst::Bt { .. } | X64Inst::BtImm { .. } => Flags::BitCarry,
        X64Inst::ShiftImm {
            is64,
            op: super::mir::X64ShiftOp::Shl | super::mir::X64ShiftOp::Shr | super::mir::X64ShiftOp::Sar,
            amt,
            ..
        } if (*amt & if *is64 { 63 } else { 31 }) != 0 => Flags::ZeroSign,
        X64Inst::AdcSbb { .. } | X64Inst::AdcSbbImm { .. } => Flags::Upper,
        X64Inst::UComi { .. } | X64Inst::UComiMem { .. } => Flags::Float,
        // The emitter makes 0 with `xor`.
        X64Inst::MovImm { is64, val, .. } if *val == 0 || !is64 && *val as u32 == 0 => Flags::Lost,
        X64Inst::Nop
        | X64Inst::MovImm { .. }
        | X64Inst::Mov { .. }
        | X64Inst::ParCopy(_)
        | X64Inst::Lea { .. }
        | X64Inst::GlobalAddr { .. }
        | X64Inst::TlsAddr { .. }
        | X64Inst::Extend { .. }
        | X64Inst::BmiShift { .. }
        | X64Inst::Rorx { .. }
        | X64Inst::Mulx { .. }
        | X64Inst::Unary { op: X64UnaryOp::Not | X64UnaryOp::Bswap, .. }
        | X64Inst::SetCc { .. }
        | X64Inst::CMov { .. }
        | X64Inst::CMovMem { .. }
        | X64Inst::Jcc { .. }
        | X64Inst::JmpFcc { .. }
        | X64Inst::FltBin { .. }
        | X64Inst::FltBinMem { .. }
        | X64Inst::Fma { .. }
        | X64Inst::FltMinMax { .. }
        | X64Inst::FltMinMaxMem { .. }
        | X64Inst::FltUn { .. }
        | X64Inst::FpCvt { .. }
        | X64Inst::IntToFlt { signed: true, .. }
        | X64Inst::MovGprXmm { .. }
        | X64Inst::Load { .. }
        | X64Inst::Store { .. }
        | X64Inst::StoreImm { .. }
        | X64Inst::Prefetch { .. }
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
        | X64Inst::VecTbl { .. }
        | X64Inst::VecUnpackLo64 { .. }
        | X64Inst::VecAndNot { .. }
        | X64Inst::VecRot32Imm { .. } => before,
        _ => Flags::Lost,
    }
}

/// The first instruction that reads flags which nothing before it in its block set for it: `(block, index)`.
pub fn lost_flags(mf: &X64Func) -> Option<(usize, usize)> {
    for (b, blk) in mf.blocks.iter().enumerate() {
        let mut flags = Flags::Lost;
        for (i, inst) in blk.insts.iter().enumerate() {
            let ok = match inst {
                X64Inst::AdcSbb { is_sub, lhs, rhs, .. } => {
                    if *is_sub && lhs == rhs {
                        matches!(
                            flags,
                            Flags::Carry { .. } | Flags::Upper | Flags::BitCarry | Flags::Logic | Flags::UnsignedOnly
                        )
                    } else {
                        flags == Flags::Carry { is_sub: *is_sub }
                    }
                }
                X64Inst::AdcSbbImm { .. } => {
                    matches!(
                        flags,
                        Flags::Carry { .. } | Flags::Upper | Flags::BitCarry | Flags::Logic | Flags::UnsignedOnly
                    )
                }
                X64Inst::CMov { cc, .. } | X64Inst::CMovMem { cc, .. } => match flags {
                    Flags::Lost => false,
                    Flags::BitCarry => matches!(cc, super::mir::X64Cc::B | super::mir::X64Cc::Ae),
                    Flags::ZeroOnly => matches!(cc, super::mir::X64Cc::E | super::mir::X64Cc::Ne),
                    Flags::UnsignedOnly => matches!(
                        cc,
                        super::mir::X64Cc::E
                            | super::mir::X64Cc::Ne
                            | super::mir::X64Cc::B
                            | super::mir::X64Cc::Be
                            | super::mir::X64Cc::A
                            | super::mir::X64Cc::Ae
                    ),
                    Flags::ZeroSign => matches!(
                        cc,
                        super::mir::X64Cc::E | super::mir::X64Cc::Ne | super::mir::X64Cc::S | super::mir::X64Cc::Ns
                    ),
                    Flags::Float => matches!(
                        cc,
                        super::mir::X64Cc::A
                            | super::mir::X64Cc::Ae
                            | super::mir::X64Cc::B
                            | super::mir::X64Cc::Be
                    ),
                    _ => true,
                },
                X64Inst::SetCc { cc, .. } => match flags {
                    Flags::Lost => false,
                    Flags::BitCarry => matches!(cc, super::mir::X64Cc::B | super::mir::X64Cc::Ae),
                    Flags::ZeroOnly => matches!(cc, super::mir::X64Cc::E | super::mir::X64Cc::Ne),
                    Flags::UnsignedOnly => matches!(
                        cc,
                        super::mir::X64Cc::E
                            | super::mir::X64Cc::Ne
                            | super::mir::X64Cc::B
                            | super::mir::X64Cc::Be
                            | super::mir::X64Cc::A
                            | super::mir::X64Cc::Ae
                    ),
                    Flags::ZeroSign => matches!(
                        cc,
                        super::mir::X64Cc::E | super::mir::X64Cc::Ne | super::mir::X64Cc::S | super::mir::X64Cc::Ns
                    ),
                    Flags::Float => matches!(cc, super::mir::X64Cc::A | super::mir::X64Cc::Ae),
                    _ => true,
                },
                X64Inst::Jcc { cc, .. } => match flags {
                    Flags::Lost => false,
                    Flags::Float => matches!(
                        cc,
                        super::mir::X64Cc::A
                            | super::mir::X64Cc::Ae
                            | super::mir::X64Cc::B
                            | super::mir::X64Cc::Be
                    ),
                    Flags::BitCarry => matches!(cc, super::mir::X64Cc::B | super::mir::X64Cc::Ae),
                    Flags::ZeroOnly => matches!(cc, super::mir::X64Cc::E | super::mir::X64Cc::Ne),
                    Flags::UnsignedOnly => matches!(
                        cc,
                        super::mir::X64Cc::E
                            | super::mir::X64Cc::Ne
                            | super::mir::X64Cc::B
                            | super::mir::X64Cc::Be
                            | super::mir::X64Cc::A
                            | super::mir::X64Cc::Ae
                    ),
                    Flags::ZeroSign => matches!(
                        cc,
                        super::mir::X64Cc::E | super::mir::X64Cc::Ne | super::mir::X64Cc::S | super::mir::X64Cc::Ns
                    ),
                    _ => true,
                },
                X64Inst::JmpFcc { .. } | X64Inst::SetFcc { .. } => flags == Flags::Float,
                _ => true,
            };
            if !ok {
                return Some((b, i));
            }
            flags = flags_after(inst, flags);
        }
    }
    None
}

/// The first non-`Nop` instruction appearing after an unconditional terminator (`Jmp`, `JmpTable`, `Ret`,
/// `TailCall`, `Trap`) in a block: `(block, index)`. Such instructions are unreachable (e.g. an emergency
/// temp restore emitted after `JmpTable`, which permanently leaves the borrowed register clobbered!).
pub fn dead_after_terminator(mf: &X64Func) -> Option<(usize, usize)> {
    for (b, blk) in mf.blocks.iter().enumerate() {
        let mut terminated = false;
        for (i, inst) in blk.insts.iter().enumerate() {
            if terminated {
                if !matches!(inst, X64Inst::Nop) {
                    return Some((b, i));
                }
                continue;
            }
            if matches!(
                inst,
                X64Inst::Jmp(_)
                    | X64Inst::JmpTable { .. }
                    | X64Inst::Ret { .. }
                    | X64Inst::TailCall { .. }
                    | X64Inst::Trap
            ) {
                terminated = true;
            }
        }
    }
    None
}

pub(super) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    cfg!(debug_assertions) || *ON.get_or_init(|| std::env::var_os("CONCORDE_X64_CHECK").is_some())
}

fn dump_name() -> Option<&'static str> {
    static NAME: OnceLock<Option<String>> = OnceLock::new();
    NAME.get_or_init(|| std::env::var("CONCORDE_X64_DUMP").ok()).as_deref()
}

/// Checks and prints `mf` after `stage`, as the environment asks.
pub(super) fn after(stage: &str, name: &str, mf: &X64Func, allocated: bool) {
    if dump_name().is_some_and(|n| name.contains(n)) {
        let mut s = format!("== {name} after {stage}\n");
        for (b, blk) in mf.blocks.iter().enumerate() {
            s += &format!("b{b}: succs {:?} depth {} cold {}\n", blk.succs, blk.loop_depth, blk.is_cold);
            for i in &blk.insts {
                s += &format!("    {i:?}\n");
            }
        }
        eprintln!("{s}");
    }
    if enabled()
        && let Some((b, i)) = lost_flags(mf)
    {
        let blk = &mf.blocks[b].insts;
        eprintln!("[x64 check] {name} after {stage}: b{b}[{i}] {:?} reads flags that are not set for it", blk[i]);
        eprintln!("    after {:?}", &blk[i.saturating_sub(4)..i]);
    }
    if allocated
        && enabled()
        && let Some((b, i)) = dead_after_terminator(mf)
    {
        eprintln!(
            "[x64 check] {name} after {stage}: b{b}[{i}] {:?} appears after an unconditional terminator",
            mf.blocks[b].insts[i]
        );
    }
    if allocated
        && enabled()
        && let Some((b, i, what)) = undefined_read(mf)
    {
        eprintln!("[x64 check] {name} after {stage}: b{b}[{i}] {:?} reads undefined {what}", mf.blocks[b].insts[i]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x64::mir::{X64Block, X64Cc};

    /// Where `insts`, run in this order, read flags that are not theirs.
    fn lost(insts: Vec<X64Inst>) -> Option<usize> {
        let mf = X64Func::test_new(0, vec![X64Block { insts, succs: vec![], loop_depth: 0, is_cold: false }], super::super::X64Features::LINUX);
        lost_flags(&mf).map(|(_, i)| i)
    }

    #[test]
    fn flags_must_reach_their_reader() {
        let (a, b, c) = (X64Reg::phys(RAX), X64Reg::phys(RDX), X64Reg::phys(RCX));
        let spill = X64Mem::Spill { off: 0 };
        let alu = |op| X64Inst::Alu { dst: a, is64: true, op, lhs: a, rhs: b };
        let carry = |is_sub| X64Inst::AdcSbb { dst: c, is64: true, is_sub, lhs: c, rhs: b };
        let mov = X64Inst::Mov { dst: c, src: b, class: X64RegClass::Gpr };
        let lea = X64Inst::Lea { dst: a, mem: X64Mem::BaseDisp { base: b, disp: 8 } };
        let imm = |val| X64Inst::MovImm { dst: c, is64: true, val };
        let store = X64Inst::Store { src: a, size: X64MemSize::U64, mem: spill };
        let load = X64Inst::Load { dst: c, size: X64MemSize::U64, mem: spill };
        let cmp = X64Inst::Cmp { is64: true, lhs: a, rhs: b };
        let cmov = X64Inst::CMov { dst: a, is64: true, cc: X64Cc::L, fval: a, tval: c };
        let set = X64Inst::SetCc { dst: a, cc: X64Cc::B };
        let (add, sub) = (alu(X64AluOp::Add), alu(X64AluOp::Sub));

        // Copies, spill stores, reloads and other constants may stand between.
        assert_eq!(lost(vec![add.clone(), store.clone(), load.clone(), mov.clone(), carry(false)]), None);
        assert_eq!(lost(vec![cmp.clone(), imm(7), cmov.clone(), set.clone()]), None);
        assert_eq!(lost(vec![sub.clone(), carry(true), set.clone()]), None);
        // `sbb d, d` & `adc/sbb d, 0` read only CF (exact match with `SetCc(B)` across Carry/Upper/BitCarry/Logic!).
        let sbb_self = X64Inst::AdcSbb { dst: c, is64: true, is_sub: true, lhs: c, rhs: c };
        let adc0 = X64Inst::AdcSbbImm { dst: c, is64: true, is_sub: false, lhs: c, imm: 0 };
        let test = X64Inst::Test { is64: true, lhs: a, rhs: a };
        assert_eq!(lost(vec![test.clone(), sbb_self.clone()]), None);
        assert_eq!(lost(vec![test.clone(), adc0.clone()]), None);
        assert_eq!(lost(vec![sub.clone(), carry(true), sbb_self]), None);
        assert_eq!(lost(vec![X64Inst::BtImm { is64: true, lhs: a, bit: 3 }, adc0]), None);
        // SSE/SIMD value ops (`VecSplat`/`VecInsert`/`VecBin`/`VecTbl`) never touch RFLAGS!
        assert_eq!(
            lost(vec![
                test,
                X64Inst::VecSplat { dst: X64Reg::phys(1), elem: VecElem::I64, src: a },
                X64Inst::VecInsert { dst: X64Reg::phys(1), elem: VecElem::I64, vec: X64Reg::phys(1), lane: 1, val: b },
                X64Inst::CMov { dst: a, is64: true, cc: X64Cc::Ne, fval: a, tval: c },
            ]),
            None
        );

        // The addition became a `lea`; whatever set flags earlier is not its carry.
        assert_eq!(lost(vec![lea.clone(), mov.clone(), carry(false)]), Some(2));
        assert_eq!(lost(vec![add.clone(), carry(false), lea, mov, carry(false)]), Some(4));
        // A constant 0 between them is an `xor`.
        assert_eq!(lost(vec![cmp.clone(), imm(0), cmov]), Some(2));
        assert_eq!(lost(vec![add.clone(), imm(0), carry(false)]), Some(2));
        // Another operation, or the flags of the wrong kind.
        assert_eq!(lost(vec![sub, alu(X64AluOp::And), carry(true)]), Some(2));
        assert_eq!(lost(vec![add, carry(true)]), Some(1));
        assert_eq!(lost(vec![cmp, X64Inst::UComi { is64: true, lhs: a, rhs: b }, set.clone()]), Some(2));
        assert_eq!(lost(vec![set]), Some(0));
    }
}
