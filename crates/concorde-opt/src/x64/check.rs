//! Checks of the x86-64 backend's own output, for tests and for finding a miscompile.
//!
//! [`undefined_read`] proves that no instruction of an allocated function reads a register that some path to it has not
//! written. A pass that deletes or moves an instruction it should not have shows up here at once, in the function and
//! at the instruction, instead of as a wrong result much later.
//!
//! `CONCORDE_X64_CHECK=1` runs it on every function (a debug build always does); `CONCORDE_X64_DUMP=NAME` prints the
//! functions whose name contains `NAME` after each stage.

use std::sync::OnceLock;

use super::mir::{CALLEE_SAVED_GPR_MASK, RAX, RBP, RCX, RDI, RDX, RSI, RSP, SCRATCH_GPR, SCRATCH_XMM};
use super::mir::{X64CallTarget, X64Func, X64Inst, X64Mem, X64MemSize, X64Reg, X64RegClass};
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

/// The registers `inst` reads and those it writes. A register it leaves with no useful value is in neither.
fn reads_writes(inst: &X64Inst) -> (u32, u32) {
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
        // Saving a register to a spill slot is not a use of its value: the allocator saves registers it borrows.
        X64Inst::Store { mem: X64Mem::Spill { .. }, .. } => (0, 0),
        X64Inst::Store { src, size, mem: m } => (mem(m) | bit(*src, size.class()), 0),
        X64Inst::FltBin { dst, lhs, rhs, .. } | X64Inst::VecBin { dst, lhs, rhs, .. } => (x(*lhs) | x(*rhs), x(*dst)),
        X64Inst::FltUn { dst, src, .. } | X64Inst::VecUn { dst, src, .. } | X64Inst::FpCvt { dst, src, .. } => {
            (x(*src), x(*dst))
        }
        X64Inst::UComi { lhs, rhs, .. } => (x(*lhs) | x(*rhs), 0),
        X64Inst::IntToFlt { dst, src, .. } => (g(*src), x(*dst)),
        X64Inst::FltToInt { dst, src, .. } => (x(*src), g(*dst)),
        X64Inst::MovGprXmm { dst, src, to_xmm: true, .. } => (g(*src), x(*dst)),
        X64Inst::MovGprXmm { dst, src, to_xmm: false, .. } => (x(*src), g(*dst)),
        X64Inst::VecConst { dst, .. } => (0, x(*dst)),
        X64Inst::VecSplat { dst, elem, src } => (bit(*src, elem_class(*elem)), x(*dst)),
        X64Inst::VecBsl { dst, mask, tval, fval } => (x(*mask) | x(*tval) | x(*fval), x(*dst)),
        X64Inst::VecBlendv { dst, fval, tval } => (x(*fval) | x(*tval) | 1 << 16, x(*dst)),
        X64Inst::VecExtract { dst, elem, vec, .. } | X64Inst::VecReduceAdd { dst, elem, vec } => {
            (x(*vec), bit(*dst, elem_class(*elem)))
        }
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
        // Which registers return values depends on the callers too; an unwritten one is not an error by itself.
        X64Inst::Ret { .. } => (0, 0),
        X64Inst::ParCopy(moves) => {
            moves.iter().fold((0, 0), |(r, w), m| (r | bit(m.src, m.class), w | bit(m.dst, m.class)))
        }
        // `xor r, r` and `sbb r, r` read a register for form only.
        X64Inst::Alu { dst, lhs, rhs, op: super::mir::X64AluOp::Xor | super::mir::X64AluOp::Sub, .. } if lhs == rhs => {
            (0, g(*dst))
        }
        X64Inst::AdcSbb { dst, lhs, rhs, is_sub: true, .. } if lhs == rhs => (0, g(*dst)),
        _ => {
            let (mut r, mut w) = (0, 0);
            inst.for_each_use(|u| r |= bit(u, Gpr));
            inst.for_each_def(|d| w |= bit(d, Gpr));
            (r, w)
        }
    }
}

/// The registers `inst` destroys.
fn clobbers(inst: &X64Inst) -> u32 {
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
    ins[0] = Some((ENTRY_GPRS | ENTRY_XMMS, vec![false; n_spill]));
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
                | X64Inst::CmpMemImm { mem: X64Mem::Spill { off }, .. }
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
    if allocated
        && enabled()
        && let Some((b, i, what)) = undefined_read(mf)
    {
        eprintln!("[x64 check] {name} after {stage}: b{b}[{i}] {:?} reads undefined {what}", mf.blocks[b].insts[i]);
    }
}
