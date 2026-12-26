//! Apple Silicon Post-Regalloc List Instruction Scheduler (`sched_a64.rs`).
//!
//! Operates on physical-register `MFunc` blocks after `peep_a64` and before `emit_a64`:
//! - Splits each non-cold block (`insts.len() >= 6`) into maximal barrier-free scheduling windows
//!   (`<= 48` instructions per window -> strict `O(N)` compile time across 300k+ functions).
//! - Builds an exact intra-window dependency DAG over:
//!   - Physical GPRs (`x0..=x30`, ignoring `xzr`/`wzr` reads), FPR/NEON regs (`v0..=v31`), and `NZCV` flags
//!     (full RAW / WAR / WAW hazard edges, including implicit `v29..v31` scratch defs on NEON ops).
//!   - Sound memory-order edges separating private spill slots (`sp >= slots_end`) from stack slots & general
//!     heap memory, while allowing independent loads AND provably disjoint same-base offsets to reorder freely!
//! - Schedules with Apple M-series latencies (`Load = 4`, `Div = 10`, `Mul/MAdd = 3`, `FPR/NEON = 2`, `ALU = 1`)
//!   and pipe diversity (`Load / Store / Alu / MulDiv / Vec`) to hoist independent loads early and feed Apple
//!   Silicon's 8-wide decode & execution pipes!

use crate::ir::{FltBinOp, VecElem};
use crate::isel::{MCallTarget, MFunc, MInst, MemSize, RegClass, VReg};

const MAX_WINDOW: usize = 48;
const PHYS_SP: u8 = 31;
/// Implicit scratch FPR/NEON mask (`v29..=v31`) for ops whose `emit_a64` lowering may clobber `VT0..VT2`.
const SCRATCH_FPR_MASK: u32 = (1u32 << 29) | (1u32 << 30) | (1u32 << 31);

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Pipe {
    Load = 0,
    Store = 1,
    Alu = 2,
    MulDiv = 3,
    Vec = 4,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MemAccess {
    None,
    /// Fixed stack offset `[sp + off .. sp + off + len)`. `is_spill == true` iff strictly above `slots_end`
    /// (private spill slot — guaranteed disjoint from all general pointers!).
    SpFixed { off: i32, len: i32, is_store: bool, is_spill: bool },
    /// General pointer access with known base GPR & constant offset (allows exact same-base disjointness!).
    BaseOff { base: u8, off: i32, len: i32, is_store: bool },
    /// General unknown-address memory access (`LdrReg`/`StrReg`/`LoadStackParam`).
    General { is_store: bool },
}

impl MemAccess {
    #[inline]
    fn is_store(self) -> bool {
        matches!(
            self,
            MemAccess::SpFixed { is_store: true, .. }
                | MemAccess::BaseOff { is_store: true, .. }
                | MemAccess::General { is_store: true }
        )
    }

    #[inline]
    fn is_load(self) -> bool {
        matches!(
            self,
            MemAccess::SpFixed { is_store: false, .. }
                | MemAccess::BaseOff { is_store: false, .. }
                | MemAccess::General { is_store: false }
        )
    }
}

#[derive(Clone, Copy)]
struct NodeInfo {
    /// Physical GPRs read (`bit r` for `r in 0..31`; bit 31 = `SP`/`XZR` ignored for reg hazards).
    gpr_use: u32,
    /// Physical GPRs written (`bit r` for `r in 0..31`).
    gpr_def: u32,
    /// Physical FPR/NEON regs read (`bit r` for `r in 0..32`).
    fpr_use: u32,
    /// Physical FPR/NEON regs written (`bit r` for `r in 0..32`).
    fpr_def: u32,
    reads_flags: bool,
    writes_flags: bool,
    is_prefetch: bool,
    mem: MemAccess,
    lat: u16,
    pipe: Pipe,
}

#[inline]
fn mem_bytes(sz: MemSize) -> i32 {
    1i32 << sz.log2()
}

/// True iff `emit_a64::emit_mem_imm` cannot encode `(size, off)` directly and may clobber scratch GPRs `x15..x17`.
#[inline]
fn mem_imm_uses_scratch(size: MemSize, off: i32) -> bool {
    let log2 = size.log2() as u32;
    let align_mask = (1i32 << log2) - 1;
    if off >= 0 && (off & align_mask) == 0 && ((off as u32) >> log2) < 4096 {
        return false;
    }
    !(-256..=255).contains(&off)
}

/// Returns `true` if `inst` must act as a hard scheduling barrier (never moved or reordered across).
fn is_barrier(inst: &MInst, slot_offs: &[u32]) -> bool {
    match *inst {
        MInst::Call { .. }
        | MInst::TailCall { .. }
        | MInst::Ret { .. }
        | MInst::Jump(_)
        | MInst::BCond { .. }
        | MInst::Cbz { .. }
        | MInst::Tbz { .. }
        | MInst::Trap
        | MInst::ParCopy(_)
        | MInst::TlsAddr { .. }
        | MInst::SlotCopy { .. }
        | MInst::MemCpy { .. }
        | MInst::AtomicLoad { .. }
        | MInst::AtomicStore { .. }
        | MInst::AtomicRmw { .. }
        | MInst::AtomicCas { .. }
        | MInst::Fence { .. }
        | MInst::IntOvf { .. } => true,
        // Post-index loads/stores are NOT scheduling barriers for normal physical base GPRs: `analyze_node` models
        // both `use_gpr(base)` and `def_gpr(base)` plus `MemAccess::General`, so same-base ops stay strictly ordered
        // via RAW/WAR on `base` while multi-stream SIMD loops (`ldp [x0], #64` + `ldp [x1], #64` + `fmla`/`smin`)
        // stay in ONE unified window and interleave across all Apple Silicon load & ASIMD pipes!
        MInst::LdpPost { base, .. }
        | MInst::LdrPost { base, .. }
        | MInst::StrPost { base, .. }
        | MInst::StpPost { base, .. } => !base.is_phys() || base.phys_num() >= 31,
        // Guard against out-of-range offsets whose `emit_a64` expansion clobbers implicit scratch GPRs (`x15..x17`).
        MInst::LdrImm { size, off, .. }
        | MInst::StrImm { size, off, .. }
        | MInst::LdrSpill { size, off, .. }
        | MInst::StrSpill { size, off, .. } => mem_imm_uses_scratch(size, off),
        MInst::LdrSlot { size, slot, off, .. } | MInst::StrSlot { size, slot, off, .. } => {
            let total = slot_offs[slot.index()] as i32 + off;
            mem_imm_uses_scratch(size, total)
        }
        MInst::LoadStackParam { size, off, .. } => mem_imm_uses_scratch(size, 16 + off as i32),
        MInst::StoreStackArg { size, off, .. } => mem_imm_uses_scratch(size, off as i32),
        MInst::SlotAddr { slot, off, .. } => {
            let total = slot_offs[slot.index()] as i32 + off;
            total.unsigned_abs() >= (1 << 24)
        }
        MInst::ParamAddr { off, .. } => (16u32.saturating_add(off)) >= (1 << 24),
        _ => false,
    }
}

/// Extracts exact physical register uses/defs, NZCV flags, memory alias class, Apple M-series latency, and pipe.
fn analyze_node(inst: &MInst, slot_offs: &[u32], slots_end: i32, slot_addr_taken: &[bool]) -> NodeInfo {
    let mut gpr_use = 0u32;
    let mut gpr_def = 0u32;
    let mut fpr_use = 0u32;
    let mut fpr_def = 0u32;
    let mut reads_flags = false;
    let mut writes_flags = false;
    let mut is_prefetch = false;
    let mut mem = MemAccess::None;
    let mut lat = 1u16;
    let mut pipe = Pipe::Alu;

    let mut use_gpr = |v: VReg| {
        if v.is_phys() && v.phys_num() < 31 {
            gpr_use |= 1u32 << v.phys_num();
        }
    };
    let mut def_gpr = |v: VReg| {
        if v.is_phys() && v.phys_num() < 31 {
            gpr_def |= 1u32 << v.phys_num();
        }
    };
    let mut use_fpr = |v: VReg| {
        if v.is_phys() {
            fpr_use |= 1u32 << v.phys_num();
        }
    };
    let mut def_fpr = |v: VReg| {
        if v.is_phys() {
            fpr_def |= 1u32 << v.phys_num();
        }
    };

    match *inst {
        MInst::Nop => {}
        MInst::MovImm { dst, .. }
        | MInst::SlotAddr { dst, .. }
        | MInst::ParamAddr { dst, .. }
        | MInst::GlobalAddr { dst, .. } => {
            def_gpr(dst);
        }
        MInst::Mov { dst, src, class } => {
            if class == RegClass::Gpr {
                use_gpr(src);
                def_gpr(dst);
                // Apple Silicon frontend register-renamer eliminates GPR-to-GPR `mov` in 0 execution cycles.
                lat = 0;
            } else {
                use_fpr(src);
                def_fpr(dst);
                lat = 2;
                pipe = Pipe::Vec;
            }
        }
        MInst::LoadStackParam { dst, size, .. } => {
            if size.class() == RegClass::Gpr {
                def_gpr(dst);
            } else {
                def_fpr(dst);
            }
            mem = MemAccess::General { is_store: false };
            lat = 4;
            pipe = Pipe::Load;
        }
        MInst::StoreStackArg { src, size, off } => {
            if size.class() == RegClass::Gpr {
                use_gpr(src);
            } else {
                use_fpr(src);
            }
            // Outgoing call-arg slots `[sp + 0 .. sp + out_args)` never escape before the call -> disjoint from heap!
            mem = MemAccess::SpFixed { off: off as i32, len: mem_bytes(size), is_store: true, is_spill: true };
            pipe = Pipe::Store;
        }
        MInst::AluShift { dst, lhs, rhs, .. } | MInst::AddExt { dst, lhs, rhs, .. } => {
            use_gpr(lhs);
            use_gpr(rhs);
            def_gpr(dst);
        }
        MInst::AddSubImm { dst, lhs, .. }
        | MInst::LogicImm { dst, lhs, .. }
        | MInst::ShiftImm { dst, lhs, .. }
        | MInst::Bitfield { dst, src: lhs, .. }
        | MInst::IntUn { dst, src: lhs, .. }
        | MInst::Extend { dst, src: lhs, .. } => {
            use_gpr(lhs);
            def_gpr(dst);
        }
        MInst::ShiftReg { dst, lhs, rhs, .. }
        | MInst::Extr { dst, hi: lhs, lo: rhs, .. } => {
            use_gpr(lhs);
            use_gpr(rhs);
            def_gpr(dst);
        }
        MInst::BitfieldInsert { dst, src, .. } => {
            use_gpr(dst);
            use_gpr(src);
            def_gpr(dst);
        }
        MInst::Mul { dst, lhs, rhs, .. } => {
            use_gpr(lhs);
            use_gpr(rhs);
            def_gpr(dst);
            lat = 3;
            pipe = Pipe::MulDiv;
        }
        MInst::MAdd { dst, lhs, rhs, acc, .. } => {
            use_gpr(lhs);
            use_gpr(rhs);
            use_gpr(acc);
            def_gpr(dst);
            lat = 3;
            pipe = Pipe::MulDiv;
        }
        MInst::MulH { dst, lhs, rhs, .. } => {
            use_gpr(lhs);
            use_gpr(rhs);
            def_gpr(dst);
            lat = 4;
            pipe = Pipe::MulDiv;
        }
        MInst::Div { dst, lhs, rhs, .. } => {
            use_gpr(lhs);
            use_gpr(rhs);
            def_gpr(dst);
            lat = 10;
            pipe = Pipe::MulDiv;
        }
        MInst::AddSubFlags { dst, lhs, rhs, .. } | MInst::AndsReg { dst, lhs, rhs, .. } => {
            use_gpr(lhs);
            use_gpr(rhs);
            def_gpr(dst);
            writes_flags = true;
        }
        MInst::AddSubImmFlags { dst, lhs, .. } | MInst::AndsImm { dst, lhs, .. } => {
            use_gpr(lhs);
            def_gpr(dst);
            writes_flags = true;
        }
        MInst::AdcSbc { dst, sets_flags, lhs, rhs, .. } => {
            use_gpr(lhs);
            use_gpr(rhs);
            def_gpr(dst);
            reads_flags = true;
            writes_flags = sets_flags;
        }
        MInst::CmpReg { lhs, rhs, .. } | MInst::TstReg { lhs, rhs, .. } => {
            use_gpr(lhs);
            use_gpr(rhs);
            writes_flags = true;
        }
        MInst::CmpImm { lhs, .. } | MInst::TstImm { lhs, .. } => {
            use_gpr(lhs);
            writes_flags = true;
        }
        MInst::CCmpReg { lhs, rhs, .. } => {
            use_gpr(lhs);
            use_gpr(rhs);
            reads_flags = true;
            writes_flags = true;
        }
        MInst::CCmpImm { lhs, .. } => {
            use_gpr(lhs);
            reads_flags = true;
            writes_flags = true;
        }
        MInst::Cset { dst, .. } => {
            def_gpr(dst);
            reads_flags = true;
        }
        MInst::CSel { dst, tval, fval, .. } => {
            use_gpr(tval);
            use_gpr(fval);
            def_gpr(dst);
            reads_flags = true;
        }
        MInst::FltBin { dst, op, lhs, rhs, .. } => {
            use_fpr(lhs);
            use_fpr(rhs);
            def_fpr(dst);
            lat = if matches!(op, FltBinOp::FDiv) { 8 } else if matches!(op, FltBinOp::FMul) { 3 } else { 2 };
            pipe = Pipe::Vec;
        }
        MInst::FltUn { dst, src, .. } | MInst::FpCvt { dst, src, .. } => {
            use_fpr(src);
            def_fpr(dst);
            lat = 2;
            pipe = Pipe::Vec;
        }
        MInst::FMAdd { dst, lhs, rhs, acc, .. } => {
            use_fpr(lhs);
            use_fpr(rhs);
            use_fpr(acc);
            def_fpr(dst);
            lat = 4;
            pipe = Pipe::Vec;
        }
        MInst::FCmp { lhs, rhs, .. } => {
            use_fpr(lhs);
            use_fpr(rhs);
            writes_flags = true;
            lat = 2;
            pipe = Pipe::Vec;
        }
        MInst::FCSel { dst, tval, fval, .. } => {
            use_fpr(tval);
            use_fpr(fval);
            def_fpr(dst);
            reads_flags = true;
            lat = 2;
            pipe = Pipe::Vec;
        }
        MInst::IntToFlt { dst, src, .. } => {
            use_gpr(src);
            def_fpr(dst);
            lat = 3;
            pipe = Pipe::Vec;
        }
        MInst::FltToInt { dst, src, .. } => {
            use_fpr(src);
            def_gpr(dst);
            lat = 3;
            pipe = Pipe::Vec;
        }
        MInst::FMovGpr { dst, src, to_fpr, .. } => {
            if to_fpr {
                use_gpr(src);
                def_fpr(dst);
            } else {
                use_fpr(src);
                def_gpr(dst);
            }
            lat = 2;
            pipe = Pipe::Vec;
        }
        MInst::LdrImm { dst, size, base, off } => {
            use_gpr(base);
            if size.class() == RegClass::Gpr {
                def_gpr(dst);
            } else {
                def_fpr(dst);
            }
            let len = mem_bytes(size);
            mem = if base.is_phys() && base.phys_num() == PHYS_SP {
                MemAccess::SpFixed { off, len, is_store: false, is_spill: off >= slots_end }
            } else if base.is_phys() {
                MemAccess::BaseOff { base: base.phys_num(), off, len, is_store: false }
            } else {
                MemAccess::General { is_store: false }
            };
            lat = 4;
            pipe = Pipe::Load;
        }
        MInst::StrImm { src, size, base, off } => {
            use_gpr(base);
            if size.class() == RegClass::Gpr {
                use_gpr(src);
            } else {
                use_fpr(src);
            }
            let len = mem_bytes(size);
            mem = if base.is_phys() && base.phys_num() == PHYS_SP {
                MemAccess::SpFixed { off, len, is_store: true, is_spill: off >= slots_end }
            } else if base.is_phys() {
                MemAccess::BaseOff { base: base.phys_num(), off, len, is_store: true }
            } else {
                MemAccess::General { is_store: true }
            };
            pipe = Pipe::Store;
        }
        MInst::LdrReg { dst, size, base, idx, .. } => {
            use_gpr(base);
            use_gpr(idx);
            if size.class() == RegClass::Gpr {
                def_gpr(dst);
            } else {
                def_fpr(dst);
            }
            mem = MemAccess::General { is_store: false };
            lat = 4;
            pipe = Pipe::Load;
        }
        MInst::StrReg { src, size, base, idx, .. } => {
            use_gpr(base);
            use_gpr(idx);
            if size.class() == RegClass::Gpr {
                use_gpr(src);
            } else {
                use_fpr(src);
            }
            mem = MemAccess::General { is_store: true };
            pipe = Pipe::Store;
        }
        MInst::LdrSlot { dst, size, slot, off } => {
            if size.class() == RegClass::Gpr {
                def_gpr(dst);
            } else {
                def_fpr(dst);
            }
            let sp_off = slot_offs[slot.index()] as i32 + off;
            let private = !slot_addr_taken.get(slot.index()).copied().unwrap_or(true);
            mem = MemAccess::SpFixed { off: sp_off, len: mem_bytes(size), is_store: false, is_spill: private };
            lat = 4;
            pipe = Pipe::Load;
        }
        MInst::StrSlot { src, size, slot, off } => {
            if size.class() == RegClass::Gpr {
                use_gpr(src);
            } else {
                use_fpr(src);
            }
            let sp_off = slot_offs[slot.index()] as i32 + off;
            let private = !slot_addr_taken.get(slot.index()).copied().unwrap_or(true);
            mem = MemAccess::SpFixed { off: sp_off, len: mem_bytes(size), is_store: true, is_spill: private };
            pipe = Pipe::Store;
        }
        MInst::LdrSpill { dst, size, off } => {
            if size.class() == RegClass::Gpr {
                def_gpr(dst);
            } else {
                def_fpr(dst);
            }
            mem = MemAccess::SpFixed { off, len: mem_bytes(size), is_store: false, is_spill: off >= slots_end };
            lat = 4;
            pipe = Pipe::Load;
        }
        MInst::StrSpill { src, size, off } => {
            if size.class() == RegClass::Gpr {
                use_gpr(src);
            } else {
                use_fpr(src);
            }
            mem = MemAccess::SpFixed { off, len: mem_bytes(size), is_store: true, is_spill: off >= slots_end };
            pipe = Pipe::Store;
        }
        MInst::LdpImm { dst1, dst2, size, base, off } => {
            use_gpr(base);
            if size.class() == RegClass::Gpr {
                def_gpr(dst1);
                def_gpr(dst2);
            } else {
                def_fpr(dst1);
                def_fpr(dst2);
            }
            let len = mem_bytes(size) * 2;
            mem = if base.is_phys() && base.phys_num() == PHYS_SP {
                MemAccess::SpFixed { off, len, is_store: false, is_spill: off >= slots_end }
            } else if base.is_phys() {
                MemAccess::BaseOff { base: base.phys_num(), off, len, is_store: false }
            } else {
                MemAccess::General { is_store: false }
            };
            lat = 4;
            pipe = Pipe::Load;
        }
        MInst::StpImm { src1, src2, size, base, off } => {
            use_gpr(base);
            if size.class() == RegClass::Gpr {
                use_gpr(src1);
                use_gpr(src2);
            } else {
                use_fpr(src1);
                use_fpr(src2);
            }
            let len = mem_bytes(size) * 2;
            mem = if base.is_phys() && base.phys_num() == PHYS_SP {
                MemAccess::SpFixed { off, len, is_store: true, is_spill: off >= slots_end }
            } else if base.is_phys() {
                MemAccess::BaseOff { base: base.phys_num(), off, len, is_store: true }
            } else {
                MemAccess::General { is_store: true }
            };
            pipe = Pipe::Store;
        }
        MInst::VecSplat { dst, elem, src } => {
            if matches!(elem, VecElem::F32 | VecElem::F64) {
                use_fpr(src);
            } else {
                use_gpr(src);
            }
            def_fpr(dst);
            lat = 2;
            pipe = Pipe::Vec;
        }
        MInst::VecLd1r { dst, elem, base } => {
            use_gpr(base);
            def_fpr(dst);
            let len = elem.scalar_ty().bytes() as i32;
            mem = if base.is_phys() && base.phys_num() == PHYS_SP {
                MemAccess::SpFixed { off: 0, len, is_store: false, is_spill: false }
            } else if base.is_phys() && base.phys_num() < 31 {
                MemAccess::BaseOff { base: base.phys_num(), off: 0, len, is_store: false }
            } else {
                MemAccess::General { is_store: false }
            };
            lat = 4;
            pipe = Pipe::Load;
        }
        MInst::VecBin { dst, lhs, rhs, .. } => {
            use_fpr(lhs);
            use_fpr(rhs);
            def_fpr(dst);
            lat = 2;
            pipe = Pipe::Vec;
        }
        MInst::VecUn { dst, src, .. } => {
            use_fpr(src);
            def_fpr(dst);
            lat = 2;
            pipe = Pipe::Vec;
        }
        MInst::Neon1 { dst, src, .. } => {
            use_fpr(src);
            def_fpr(dst);
            lat = 2;
            pipe = Pipe::Vec;
        }
        MInst::Neon2 { dst, lhs, rhs, .. } => {
            use_fpr(lhs);
            use_fpr(rhs);
            def_fpr(dst);
            lat = 2;
            pipe = Pipe::Vec;
        }
        MInst::NeonAcc { dst, acc, lhs, rhs, .. } => {
            use_fpr(acc);
            use_fpr(lhs);
            if rhs != VReg::INVALID {
                use_fpr(rhs);
            }
            def_fpr(dst);
            if dst != acc {
                fpr_def |= SCRATCH_FPR_MASK;
            }
            lat = 3;
            pipe = Pipe::Vec;
        }
        MInst::VecMovi { dst, .. } => {
            def_fpr(dst);
            pipe = Pipe::Vec;
        }
        MInst::Prefetch { base, off, .. } => {
            use_gpr(base);
            let fits = (off >= 0 && (off & 7) == 0 && off <= 32760) || (-256..=255).contains(&off);
            if !fits {
                gpr_def |= crate::isel::SCRATCH_GPR_MASK;
            }
            is_prefetch = true;
            lat = 4;
            pipe = Pipe::Load;
        }
        MInst::VecTernary { dst, a, b, c, .. } => {
            use_fpr(a);
            use_fpr(b);
            use_fpr(c);
            def_fpr(dst);
            lat = 2;
            pipe = Pipe::Vec;
        }
        MInst::VecXar { dst, lhs, rhs, .. } => {
            use_fpr(lhs);
            use_fpr(rhs);
            def_fpr(dst);
            lat = 2;
            pipe = Pipe::Vec;
        }
        MInst::VecPmull { dst, lhs, rhs } => {
            use_fpr(lhs);
            use_fpr(rhs);
            def_fpr(dst);
            lat = 3;
            pipe = Pipe::Vec;
        }
        MInst::VecDot { dst, acc, lhs, rhs, .. } => {
            use_fpr(acc);
            use_fpr(lhs);
            use_fpr(rhs);
            def_fpr(dst);
            if dst != acc {
                fpr_def |= SCRATCH_FPR_MASK;
            }
            lat = 3;
            pipe = Pipe::Vec;
        }
        MInst::Crc32 { dst, acc, val, .. } => {
            use_gpr(acc);
            use_gpr(val);
            def_gpr(dst);
            lat = 2;
            pipe = Pipe::MulDiv;
        }
        MInst::VecBsl { dst, mask, tval, fval } => {
            use_fpr(mask);
            use_fpr(tval);
            use_fpr(fval);
            def_fpr(dst);
            // `emit_a64` only uses scratch `v29` when `dst` aliases >=2 of `(mask, tval, fval)`.
            let needs_scratch = !((dst != tval && dst != fval)
                || (dst != tval && dst != mask)
                || (dst != fval && dst != mask));
            if needs_scratch {
                fpr_def |= SCRATCH_FPR_MASK;
            }
            lat = 2;
            pipe = Pipe::Vec;
        }
        MInst::VecExtract { dst, elem, vec, .. } => {
            use_fpr(vec);
            if matches!(elem, VecElem::F32 | VecElem::F64) {
                def_fpr(dst);
            } else {
                def_gpr(dst);
            }
            lat = 2;
            pipe = Pipe::Vec;
        }
        MInst::VecInsert { dst, elem, vec, val, .. } => {
            use_fpr(vec);
            if matches!(elem, VecElem::F32 | VecElem::F64) {
                use_fpr(val);
            } else {
                use_gpr(val);
            }
            def_fpr(dst);
            fpr_def |= SCRATCH_FPR_MASK;
            lat = 2;
            pipe = Pipe::Vec;
        }
        MInst::VecReduceAdd { dst, elem, vec } => {
            use_fpr(vec);
            if matches!(elem, VecElem::F32 | VecElem::F64) {
                def_fpr(dst);
            } else {
                def_gpr(dst);
            }
            fpr_def |= SCRATCH_FPR_MASK;
            lat = 4;
            pipe = Pipe::Vec;
        }
        MInst::LdpPost { dst1, dst2, size, base, .. } => {
            use_gpr(base);
            def_gpr(base);
            if size.class() == RegClass::Gpr {
                def_gpr(dst1);
                def_gpr(dst2);
            } else {
                def_fpr(dst1);
                def_fpr(dst2);
            }
            mem = MemAccess::General { is_store: false };
            lat = 4;
            pipe = Pipe::Load;
        }
        MInst::LdrPost { dst, size, base, .. } => {
            use_gpr(base);
            def_gpr(base);
            if size.class() == RegClass::Gpr {
                def_gpr(dst);
            } else {
                def_fpr(dst);
            }
            mem = MemAccess::General { is_store: false };
            lat = 4;
            pipe = Pipe::Load;
        }
        MInst::StpPost { src1, src2, size, base, .. } => {
            use_gpr(base);
            def_gpr(base);
            if size.class() == RegClass::Gpr {
                use_gpr(src1);
                use_gpr(src2);
            } else {
                use_fpr(src1);
                use_fpr(src2);
            }
            mem = MemAccess::General { is_store: true };
            pipe = Pipe::Store;
        }
        MInst::StrPost { src, size, base, .. } => {
            use_gpr(base);
            def_gpr(base);
            if size.class() == RegClass::Gpr {
                use_gpr(src);
            } else {
                use_fpr(src);
            }
            mem = MemAccess::General { is_store: true };
            pipe = Pipe::Store;
        }
        // Barriers (unreachable inside scheduled windows, kept exhaustive for compiler safety).
        MInst::Call { target, .. } | MInst::TailCall { target, .. } => {
            if let MCallTarget::Indirect(r) = target {
                use_gpr(r);
            }
        }
        MInst::ParCopy(_)
        | MInst::TlsAddr { .. }
        | MInst::IntOvf { .. }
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
        | MInst::Trap => {}
    }

    NodeInfo { gpr_use, gpr_def, fpr_use, fpr_def, reads_flags, writes_flags, is_prefetch, mem, lat, pipe }
}

#[inline]
fn intervals_overlap(o1: i32, l1: i32, o2: i32, l2: i32) -> bool {
    o1 < o2.saturating_add(l2) && o2 < o1.saturating_add(l1)
}

/// Sound memory-aliasing predicate between earlier node `a` and later node `b`.
/// `base_modified` is true if any instruction strictly between `a` and `b` writes `a`'s base GPR.
#[inline]
fn mem_may_alias(a: MemAccess, b: MemAccess, same_base_unmodified: bool) -> bool {
    use MemAccess::*;
    match (a, b) {
        (None, _) | (_, None) => false,
        // Two loads NEVER conflict!
        (SpFixed { is_store: false, .. }, SpFixed { is_store: false, .. })
        | (SpFixed { is_store: false, .. }, BaseOff { is_store: false, .. })
        | (SpFixed { is_store: false, .. }, General { is_store: false })
        | (BaseOff { is_store: false, .. }, SpFixed { is_store: false, .. })
        | (BaseOff { is_store: false, .. }, BaseOff { is_store: false, .. })
        | (BaseOff { is_store: false, .. }, General { is_store: false })
        | (General { is_store: false }, SpFixed { is_store: false, .. })
        | (General { is_store: false }, BaseOff { is_store: false, .. })
        | (General { is_store: false }, General { is_store: false }) => false,
        // Two fixed SP offsets alias iff their byte intervals overlap!
        (SpFixed { off: o1, len: l1, .. }, SpFixed { off: o2, len: l2, .. }) => intervals_overlap(o1, l1, o2, l2),
        // Private spill slots (`is_spill == true`) NEVER escape and NEVER alias general pointers!
        (SpFixed { is_spill: true, .. }, BaseOff { .. } | General { .. })
        | (BaseOff { .. } | General { .. }, SpFixed { is_spill: true, .. }) => false,
        // Same unmodified base register with disjoint `[off, off+len)` intervals NEVER alias!
        (
            BaseOff { base: b1, off: o1, len: l1, .. },
            BaseOff { base: b2, off: o2, len: l2, .. },
        ) if b1 == b2 && same_base_unmodified => intervals_overlap(o1, l1, o2, l2),
        // All other store/load or store/store pairs conservatively serialize.
        _ => true,
    }
}

/// Schedules a single barrier-free instruction slice `window` (`len in 3..=MAX_WINDOW`) in place using
/// critical-path-first Apple Silicon list scheduling, prioritizing:
/// - `MInst::Prefetch` early hoisting (maximize DRAM MLP overlap!),
/// - loads/ops feeding `tail_use_gprs`/`tail_use_fprs` (`+4` cycles, matching Apple Silicon L1D load-use latency!),
/// - non-escaping `LdrSlot`/`StrSlot` disambiguation vs heap accesses (`slot_addr_taken`),
/// - same-base load/store pairing affinity so Pass 5.5 (`pair_adjacent_ldp_stp`) pairs adjacent `[base, #k]` ops!
fn schedule_window(
    window: &mut [MInst],
    slot_offs: &[u32],
    slots_end: i32,
    slot_addr_taken: &[bool],
    tail_use_gprs: u32,
    tail_use_fprs: u32,
) {
    let n = window.len();
    if n <= 2 {
        return;
    }

    let mut info = [NodeInfo {
        gpr_use: 0,
        gpr_def: 0,
        fpr_use: 0,
        fpr_def: 0,
        reads_flags: false,
        writes_flags: false,
        is_prefetch: false,
        mem: MemAccess::None,
        lat: 1,
        pipe: Pipe::Alu,
    }; MAX_WINDOW];
    let mut has_any_high_lat = false;
    for i in 0..n {
        info[i] = analyze_node(&window[i], slot_offs, slots_end, slot_addr_taken);
        if info[i].lat >= 3 || info[i].is_prefetch {
            has_any_high_lat = true;
        }
    }
    // Fast bailout: pure 1–2 cycle ALU/NEON runs with zero loads/muls/divs don't benefit from rescheduling.
    if !has_any_high_lat {
        return;
    }

    // Build exact DAG (`succs[i]` bitmask in `u64` since `n <= 48 < 64`! Zero heap allocations!).
    let mut succ_mask = [0u64; MAX_WINDOW];
    let mut raw_mask = [0u64; MAX_WINDOW];
    let mut in_deg = [0u8; MAX_WINDOW];

    for i in 0..n {
        let a = info[i];
        let mut gpr_written_between = 0u32;
        for j in (i + 1)..n {
            let b = info[j];
            let reg_raw = (a.gpr_def & b.gpr_use) != 0
                || (a.fpr_def & b.fpr_use) != 0
                || (a.writes_flags && b.reads_flags);
            let reg_war_waw = (a.gpr_use & b.gpr_def) != 0
                || (a.gpr_def & b.gpr_def) != 0
                || (a.fpr_use & b.fpr_def) != 0
                || (a.fpr_def & b.fpr_def) != 0
                || (a.reads_flags && b.writes_flags)
                || (a.writes_flags && b.writes_flags);

            let mem_dep = if !matches!(a.mem, MemAccess::None) && !matches!(b.mem, MemAccess::None) {
                let same_base_ok = match a.mem {
                    MemAccess::BaseOff { base, .. } => {
                        base < 31 && ((gpr_written_between | a.gpr_def) & (1u32 << base)) == 0
                    }
                    _ => false,
                };
                mem_may_alias(a.mem, b.mem, same_base_ok)
            } else {
                false
            };

            if reg_raw || reg_war_waw || mem_dep {
                let bit = 1u64 << j;
                if (succ_mask[i] & bit) == 0 {
                    succ_mask[i] |= bit;
                    in_deg[j] += 1;
                }
                let mem_raw = mem_dep && a.mem.is_store() && b.mem.is_load();
                if reg_raw || mem_raw {
                    raw_mask[i] |= bit;
                }
            }
            gpr_written_between |= b.gpr_def;
        }
    }

    // Compute critical-path height `height[i]` from DAG sinks (backward pass).
    // Give any final producer of a GPR/FPR read by the immediately-following barrier (`cmp`/`fcmp`/`cbz`/`tbz`/`call`/`ret`)
    // a `+4` critical-path boost (matching Apple Silicon's 4-cycle L1D load-use latency!) and boost `Prefetch` by `+6`
    // so software prefetches issue at the very top of the window as soon as their base pointer is ready!
    let mut height = [0u16; MAX_WINDOW];
    for i in (0..n).rev() {
        let feeds_tail = ((info[i].gpr_def & tail_use_gprs) != 0 || (info[i].fpr_def & tail_use_fprs) != 0)
            && raw_mask[i] == 0;
        let tail_boost = if info[i].is_prefetch {
            6
        } else if feeds_tail {
            4
        } else {
            0
        };
        let mut h = info[i].lat.saturating_add(tail_boost);
        let mut m = succ_mask[i];
        while m != 0 {
            let j = m.trailing_zeros() as usize;
            m &= m - 1;
            let edge_lat = if (raw_mask[i] & (1u64 << j)) != 0 { info[i].lat } else { 0 };
            let cand = edge_lat.saturating_add(height[j]);
            if cand > h {
                h = cand;
            }
        }
        height[i] = h;
    }

    // List scheduling loop (Apple M-series: 6-wide issue per cycle, 3 loads, 2 stores, 2 mul/div, 4 vec).
    let mut ready_mask = 0u64;
    for i in 0..n {
        if in_deg[i] == 0 {
            ready_mask |= 1u64 << i;
        }
    }
    let mut ready_cycle = [0u16; MAX_WINDOW];
    let mut order = [0usize; MAX_WINDOW];
    let mut cur_cycle = 0u16;
    let mut issued_in_cycle = 0u8;
    let mut pipe_used = [0u8; 5];
    let mut changed = false;
    // Track `(base_reg, is_store)` of the last scheduled single load/store so adjacent same-base ops schedule
    // back-to-back and automatically pair into 1-cycle `ldp`/`stp` in Pass 5.5 (`pair_adjacent_ldp_stp`)!
    let mut last_mem_key: Option<(u8, bool)> = None;
    let mem_pair_key = |m: MemAccess| -> Option<(u8, bool)> {
        match m {
            MemAccess::SpFixed { is_store, .. } => Some((PHYS_SP, is_store)),
            MemAccess::BaseOff { base, is_store, .. } => Some((base, is_store)),
            _ => None,
        }
    };

    for step in 0..n {
        // Find minimum ready cycle among currently ready nodes; advance `cur_cycle` if all ready nodes are stalled.
        let mut min_rc = u16::MAX;
        let mut m = ready_mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            if ready_cycle[i] < min_rc {
                min_rc = ready_cycle[i];
            }
        }
        if min_rc > cur_cycle {
            cur_cycle = min_rc;
            issued_in_cycle = 0;
            pipe_used = [0; 5];
        }

        // Pick best ready node:
        //   1) Ready at `cur_cycle` (`ready_cycle <= cur_cycle`)
        //   2) Pipe slot available in `cur_cycle`
        //   3) Highest critical-path `height`
        //   4) Same-base load/store pairing affinity (groups `[base, #0]` + `[base, #8]` for `ldp`/`stp`!)
        //   5) Loads/prefetches prioritized on tie (hoist memory latency early!)
        //   6) Lower pipe contention in `cur_cycle`
        //   7) Original index (preserves original order on ties -> zero gratuitous churn!)
        let mut best_i = usize::MAX;
        let mut best_key = (0u8, 0u8, 0u16, 0u8, 0u8, 0u8, 0usize);
        let mut m = ready_mask;
        while m != 0 {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            let ready_now = u8::from(ready_cycle[i] <= cur_cycle);
            let p = info[i].pipe as usize;
            let cap = match info[i].pipe {
                Pipe::Load => 3,
                Pipe::Store => 2,
                Pipe::Alu => 6,
                Pipe::MulDiv => 2,
                Pipe::Vec => 4,
            };
            let pipe_ok = u8::from(pipe_used[p] < cap);
            let pair_aff = u8::from(last_mem_key.is_some() && mem_pair_key(info[i].mem) == last_mem_key);
            let is_load = u8::from(info[i].pipe == Pipe::Load);
            let spare_pipe = cap.saturating_sub(pipe_used[p]);
            let key = (ready_now, pipe_ok, height[i], pair_aff, is_load, spare_pipe, usize::MAX - i);
            if best_i == usize::MAX || key > best_key {
                best_i = i;
                best_key = key;
            }
        }

        order[step] = best_i;
        if best_i != step {
            changed = true;
        }
        ready_mask &= !(1u64 << best_i);
        last_mem_key = mem_pair_key(info[best_i].mem);

        let p = info[best_i].pipe as usize;
        pipe_used[p] = pipe_used[p].saturating_add(1);
        issued_in_cycle += 1;

        // Release successors and update their earliest ready cycle.
        let mut sm = succ_mask[best_i];
        while sm != 0 {
            let j = sm.trailing_zeros() as usize;
            sm &= sm - 1;
            let edge_lat = if (raw_mask[best_i] & (1u64 << j)) != 0 { info[best_i].lat } else { 0 };
            let dep_cyc = cur_cycle.saturating_add(edge_lat);
            if dep_cyc > ready_cycle[j] {
                ready_cycle[j] = dep_cyc;
            }
            in_deg[j] -= 1;
            if in_deg[j] == 0 {
                ready_mask |= 1u64 << j;
            }
        }

        if issued_in_cycle >= 6 {
            cur_cycle = cur_cycle.saturating_add(1);
            issued_in_cycle = 0;
            pipe_used = [0; 5];
        }
    }

    if !changed {
        return;
    }

    // Apply permutation in place using a stack buffer (ZERO heap allocations per scheduling window!).
    let mut tmp: [MInst; MAX_WINDOW] = std::array::from_fn(|_| MInst::Nop);
    for (dst_i, &src_i) in order[..n].iter().enumerate() {
        tmp[dst_i] = std::mem::replace(&mut window[src_i], MInst::Nop);
    }
    window.swap_with_slice(&mut tmp[..n]);
}

/// Returns `true` if `insts[i]` is a flag-setter immediately feeding a `BCond` (Apple Silicon macro-fused
/// `subs/adds/cmp/tst + b.cc` pair — keep atomically pinned at the tail so the scheduler never splits them!).
#[inline]
fn is_pinned_bcond_setter(insts: &[MInst], i: usize) -> bool {
    i + 1 < insts.len()
        && matches!(insts[i + 1], MInst::BCond { .. })
        && matches!(
            insts[i],
            MInst::AddSubFlags { .. }
                | MInst::AddSubImmFlags { .. }
                | MInst::AndsImm { .. }
                | MInst::AndsReg { .. }
                | MInst::CmpImm { .. }
                | MInst::CmpReg { .. }
                | MInst::CCmpImm { .. }
                | MInst::CCmpReg { .. }
                | MInst::TstImm { .. }
                | MInst::TstReg { .. }
                | MInst::FCmp { .. }
        )
}

/// Extracts physical `(GPR, FPR)` masks read by the barrier/pinned-setter immediately following a scheduling window.
#[inline]
fn tail_barrier_use_regs(inst: &MInst) -> (u32, u32) {
    let mut mg = 0u32;
    let mut mf = 0u32;
    let mut add_g = |v: VReg| {
        if v.is_phys() && v.phys_num() < 31 {
            mg |= 1u32 << v.phys_num();
        }
    };
    let mut add_f = |v: VReg| {
        if v.is_phys() {
            mf |= 1u32 << v.phys_num();
        }
    };
    match *inst {
        MInst::Cbz { reg, .. }
        | MInst::Tbz { reg, .. }
        | MInst::CmpImm { lhs: reg, .. }
        | MInst::CCmpImm { lhs: reg, .. }
        | MInst::TstImm { lhs: reg, .. }
        | MInst::AddSubImmFlags { lhs: reg, .. }
        | MInst::AndsImm { lhs: reg, .. } => add_g(reg),
        MInst::CmpReg { lhs, rhs, .. }
        | MInst::CCmpReg { lhs, rhs, .. }
        | MInst::TstReg { lhs, rhs, .. }
        | MInst::AddSubFlags { lhs, rhs, .. }
        | MInst::AndsReg { lhs, rhs, .. } => {
            add_g(lhs);
            add_g(rhs);
        }
        MInst::FCmp { lhs, rhs, .. } => {
            add_f(lhs);
            add_f(rhs);
        }
        MInst::Ret { ret_gpr_mask, ret_fpr_mask } => {
            mg |= ret_gpr_mask as u32;
            mf |= ret_fpr_mask as u32;
        }
        MInst::Call { target, arg_gpr_mask, arg_fpr_mask, .. }
        | MInst::TailCall { target, arg_gpr_mask, arg_fpr_mask } => {
            if let MCallTarget::Indirect(r) = target {
                add_g(r);
            }
            mg |= arg_gpr_mask;
            mf |= arg_fpr_mask as u32;
        }
        _ => {}
    }
    (mg, mf)
}

/// Schedules all non-cold blocks (`insts.len() >= 4`) of `mf` for Apple Silicon out-of-order execution.
pub fn schedule_func(mf: &mut MFunc) {
    // Compute `slots_end`: upper byte bound of all `SsaFn::slots` (everything `>= slots_end` is a private spill slot!),
    // AND `slot_addr_taken`: any local `StackSlot` whose address is NEVER taken via `SlotAddr`/`SlotCopy` is provably
    // disjoint from all heap pointers (`BaseOff`/`General`), unlocking load/store hoisting across local slots!
    let mut slots_end = mf.out_args.next_multiple_of(8) as i32;
    for (si, &(size, _, dead)) in mf.slots.iter().enumerate() {
        if !dead && size > 0 && si < mf.slot_offs.len() {
            let end = (mf.slot_offs[si] + size) as i32;
            if end > slots_end {
                slots_end = end;
            }
        }
    }
    let mut slot_addr_taken = vec![false; mf.slots.len()];
    for blk in &mf.blocks {
        for inst in &blk.insts {
            match *inst {
                MInst::SlotAddr { slot, .. } => {
                    if slot.index() < slot_addr_taken.len() {
                        slot_addr_taken[slot.index()] = true;
                    }
                }
                MInst::SlotCopy { dst_slot, src_slot, .. } => {
                    if dst_slot.index() < slot_addr_taken.len() {
                        slot_addr_taken[dst_slot.index()] = true;
                    }
                    if src_slot.index() < slot_addr_taken.len() {
                        slot_addr_taken[src_slot.index()] = true;
                    }
                }
                _ => {}
            }
        }
    }

    let slot_offs = &mf.slot_offs;
    for blk in &mut mf.blocks {
        if blk.is_cold || blk.insts.len() < 4 {
            continue;
        }
        let len = blk.insts.len();
        let mut lo = 0usize;
        while lo < len {
            if is_barrier(&blk.insts[lo], slot_offs) || is_pinned_bcond_setter(&blk.insts, lo) {
                lo += 1;
                continue;
            }
            let mut hi = lo + 1;
            while hi < len
                && hi - lo < MAX_WINDOW
                && !is_barrier(&blk.insts[hi], slot_offs)
                && !is_pinned_bcond_setter(&blk.insts, hi)
            {
                hi += 1;
            }
            if hi - lo >= 3 {
                let (tail_g, tail_f) = blk.insts.get(hi).map_or((0, 0), tail_barrier_use_regs);
                schedule_window(&mut blk.insts[lo..hi], slot_offs, slots_end, &slot_addr_taken, tail_g, tail_f);
            }
            lo = hi;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit_a64::emit_mfunc;
    use crate::isel::{AluOp, Cond, MBlock, ShiftKind};
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::{Caps, ModuleBuf, NativeFn};
    use concorde_codegen::jit::{JitConfig, JitImage};
    use concorde_codegen::opcodes::{OP_RET, TY_I8};
    use concorde_codegen::patch::sym_hash;
    use concorde_gpu::MetalContext;

    fn load_native_jit(name: &str, nf: NativeFn) -> JitImage {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 16, funcs: 2, blocks: 4 }).expect("ModuleBuf");
        let fid = m.declare_func();
        let mut fb = FuncBuilder::new(&mut m, fid, 0);
        fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
        fb.finish();
        m.names = vec![name.into()];
        m.native_fns = vec![Some(nf)];
        JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage::load")
    }

    /// Verifies `schedule_func` hoists independent 4-cycle loads ABOVE an independent ALU chain,
    /// preserves exact RAW/WAR/WAW + store/load aliasing + NZCV flags semantics, and executes bit-exact LIVE!
    #[test]
    fn sched_a64_hoists_independent_load_above_alu_chain_and_executes_live_jit() {
        let x0 = VReg::phys(0); // ptr a (contains [u64; 2])
        let x1 = VReg::phys(1); // scalar b
        let x2 = VReg::phys(2);
        let x3 = VReg::phys(3);
        let x4 = VReg::phys(4);
        let x5 = VReg::phys(5);
        let x6 = VReg::phys(6);

        // Original order: 3-step ALU chain on `x1` -> store `[x0, #0]` -> disjoint load `[x0, #8]` -> add -> cmp -> csel -> ret!
        // The disjoint load `ldr x5, [x0, #8]` has 4-cycle latency and NO dependency on `x2/x3/x4` or `str [x0, #0]`,
        // so `schedule_func` MUST hoist `ldr x5, [x0, #8]` ahead of the ALU chain (index 0 or 1)!
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::AddSubImm { dst: x2, is64: true, is_sub: false, lhs: x1, imm12: 7, shift12: false },
                    MInst::AluShift { dst: x3, is64: true, op: AluOp::Eor, lhs: x2, rhs: x1, shift: ShiftKind::Lsl, amt: 2 },
                    MInst::AddSubImm { dst: x4, is64: true, is_sub: false, lhs: x3, imm12: 11, shift12: false },
                    MInst::StrImm { src: x4, size: MemSize::U64, base: x0, off: 0 },
                    MInst::LdrImm { dst: x5, size: MemSize::U64, base: x0, off: 8 },
                    MInst::AluShift { dst: x6, is64: true, op: AluOp::Add, lhs: x5, rhs: x4, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::CmpImm { is64: true, lhs: x1, imm12: 5, is_cmn: false },
                    MInst::CSel { dst: x0, is64: true, op: crate::isel::CsOp::Csel, cond: Cond::Gt, tval: x6, fval: x5 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: Vec::new(),
                loop_depth: 1,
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

        schedule_func(&mut mf);
        let ldr_pos = mf.blocks[0]
            .insts
            .iter()
            .position(|i| matches!(i, MInst::LdrImm { dst, off: 8, .. } if *dst == x5))
            .expect("ldr x5, [x0, #8] must remain present");
        assert!(
            ldr_pos <= 1,
            "expected scheduler to hoist 4-cycle load `ldr x5, [x0, #8]` to top (pos <= 1), got pos {ldr_pos}: {:?}",
            mf.blocks[0].insts
        );

        let nf = emit_mfunc(&mf).expect("emit_mfunc");
        let mut jit = load_native_jit("_w70_sched_hoist", nf);
        for (b, init1) in [(3i64, 100i64), (10i64, 200i64), (5i64, -17i64)] {
            let mut buf = [0i64, init1];
            let got = jit.call_i64(sym_hash("_w70_sched_hoist"), buf.as_mut_ptr() as i64, b).unwrap();
            let x2v = b.wrapping_add(7);
            let x3v = x2v ^ (b << 2);
            let x4v = x3v.wrapping_add(11);
            let want = if b > 5 { init1.wrapping_add(x4v) } else { init1 };
            assert_eq!(buf[0], x4v, "store to [x0, #0] must remain exact");
            assert_eq!(got, want, "scheduled result mismatch for b={b}");
        }
    }

    /// Verifies aliasing store->load at the SAME offset is NEVER reordered across the store,
    /// while a private spill load (`off >= slots_end`) fills the store-forwarding bubble and hoists
    /// cleanly ahead of BOTH disjoint spill stores and unrelated general stores!
    #[test]
    fn sched_a64_respects_aliasing_store_load_and_hoists_private_spill() {
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x2 = VReg::phys(2);
        let x3 = VReg::phys(3);

        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::StrSpill { src: x1, size: MemSize::U64, off: 16 },
                    MInst::StrImm { src: x1, size: MemSize::U64, base: x0, off: 8 }, // unrelated general store
                    MInst::StrImm { src: x1, size: MemSize::U64, base: x0, off: 0 },
                    MInst::LdrImm { dst: x2, size: MemSize::U64, base: x0, off: 0 }, // aliases `[x0, #0]`!
                    MInst::AddSubImm { dst: x2, is64: true, is_sub: false, lhs: x2, imm12: 1, shift12: false },
                    MInst::LdrSpill { dst: x3, size: MemSize::U64, off: 24 }, // private spill (disjoint from `[sp, #16]` & `[x0, #0/#8]`)
                    MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x2, rhs: x3, shift: ShiftKind::Lsl, amt: 0 },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: Vec::new(),
                loop_depth: 0,
                is_cold: false,
            }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: vec![(16, 8, false)],
            slot_offs: vec![0],
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 32,
            local_bytes: 32,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };

        schedule_func(&mut mf);
        let str_spill_pos = mf.blocks[0].insts.iter().position(|i| matches!(i, MInst::StrSpill { off: 16, .. })).unwrap();
        let str_unrel_pos = mf.blocks[0].insts.iter().position(|i| matches!(i, MInst::StrImm { off: 8, .. })).unwrap();
        let str_alias_pos = mf.blocks[0].insts.iter().position(|i| matches!(i, MInst::StrImm { off: 0, .. })).unwrap();
        let ldr_alias_pos = mf.blocks[0].insts.iter().position(|i| matches!(i, MInst::LdrImm { off: 0, .. })).unwrap();
        let ldr_spill_pos = mf.blocks[0].insts.iter().position(|i| matches!(i, MInst::LdrSpill { off: 24, .. })).unwrap();
        assert!(str_alias_pos < ldr_alias_pos, "aliasing load must NEVER move before store to same [x0, #0]");
        assert!(
            ldr_spill_pos < ldr_alias_pos && ldr_spill_pos < str_spill_pos && ldr_spill_pos < str_unrel_pos,
            "disjoint private spill load should hoist ahead of unrelated stores & aliasing load: {:?}",
            mf.blocks[0].insts
        );
    }

    #[test]
    fn wave90_sched_a64_hides_load_use_in_small_5insn_branch_block_and_across_stack_arg() {
        let x0 = VReg::phys(0);
        let x1 = VReg::phys(1);
        let x2 = VReg::phys(2);
        let x3 = VReg::phys(3);
        let x4 = VReg::phys(4);

        // 5-instruction hot block: `add; add; ldr x4, [x0]; cmp x4, #0; b.eq exit` ->
        // `ldr x4, [x0]` feeds the tail `cmp+b.eq` barrier and MUST hoist to pos 0 ahead of both `add`s!
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![
                MBlock {
                    insts: vec![
                        MInst::AddSubImm { dst: x2, is64: true, is_sub: false, lhs: x1, imm12: 7, shift12: false },
                        MInst::AddSubImm { dst: x3, is64: true, is_sub: false, lhs: x2, imm12: 11, shift12: false },
                        MInst::LdrImm { dst: x4, size: MemSize::U64, base: x0, off: 0 },
                        MInst::CmpImm { is64: true, lhs: x4, imm12: 0, is_cmn: false },
                        MInst::BCond { cond: Cond::Eq, target: 1 },
                    ],
                    succs: vec![1],
                    loop_depth: 1,
                    is_cold: false,
                },
                MBlock {
                    insts: vec![
                        MInst::AluShift { dst: x0, is64: true, op: AluOp::Add, lhs: x3, rhs: x4, shift: ShiftKind::Lsl, amt: 0 },
                        MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                    ],
                    succs: vec![],
                    loop_depth: 0,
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

        schedule_func(&mut mf);
        assert!(
            matches!(mf.blocks[0].insts[0], MInst::LdrImm { dst, .. } if dst == x4),
            "5-insn hot block must hoist branch-feeding LdrImm to index 0: {:?}",
            mf.blocks[0].insts
        );
        // `cmp + b.eq` must stay atomically pinned at indices [3, 4]!
        assert!(matches!(mf.blocks[0].insts[3], MInst::CmpImm { .. }));
        assert!(matches!(mf.blocks[0].insts[4], MInst::BCond { .. }));

        let nf = emit_mfunc(&mf).expect("emit_mfunc");
        let mut jit = load_native_jit("_w90_sched_5insn", nf);
        for (mem_v, b) in [(0i64, 5i64), (100i64, 5i64)] {
            let slot = [mem_v];
            let got = jit.call_i64(sym_hash("_w90_sched_5insn"), slot.as_ptr() as i64, b).unwrap();
            assert_eq!(got, b + 7 + 11 + mem_v);
        }
    }

    #[test]
    fn wave109_sched_a64_hoists_private_slot_load_past_heap_store_prefetch_and_same_base_affinity() {
        use crate::ir::SlotId;
        let (x0, x1, x2, x3, x4, x5) =
            (VReg::phys(0), VReg::phys(1), VReg::phys(2), VReg::phys(3), VReg::phys(4), VReg::phys(5));

        // 1. Non-escaping `LdrSlot(slot 0)` (no `SlotAddr` anywhere in fn) MUST hoist past heap `StrImm [x0]`!
        // 2. `MInst::Prefetch [x1, #64]` MUST hoist ahead of independent ALU/stores!
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::StrImm { src: x2, size: MemSize::U64, base: x0, off: 0 },
                    MInst::AddSubImm { dst: x3, is64: true, is_sub: false, lhs: x2, imm12: 1, shift12: false },
                    MInst::LdrSlot { dst: x4, size: MemSize::U64, slot: SlotId(0), off: 0 },
                    MInst::Prefetch { base: x1, off: 64, write: false, locality: 1 },
                    MInst::AluShift {
                        dst: x5,
                        is64: true,
                        op: AluOp::Add,
                        lhs: x4,
                        rhs: x3,
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::Ret { ret_gpr_mask: 1 << 5, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 1,
                is_cold: false,
            }],
            vreg_class: vec![],
            vreg_hint: vec![],
            slots: vec![(8, 8, false)],
            slot_offs: vec![0],
            out_args: 0,
            has_calls: false,
            uses_fp: false,
            frame_bytes: 16,
            local_bytes: 16,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        schedule_func(&mut mf);
        let pos_str = mf.blocks[0].insts.iter().position(|i| matches!(i, MInst::StrImm { .. })).unwrap();
        let pos_ldr = mf.blocks[0].insts.iter().position(|i| matches!(i, MInst::LdrSlot { .. })).unwrap();
        let pos_pf = mf.blocks[0].insts.iter().position(|i| matches!(i, MInst::Prefetch { .. })).unwrap();
        assert!(
            pos_ldr < pos_str && pos_pf < pos_str,
            "non-escaping LdrSlot and Prefetch must BOTH hoist ahead of heap StrImm: {:?}",
            mf.blocks[0].insts
        );
    }

    #[test]
    fn wave112_ldppost_not_barrier_hoists_second_stream_and_preserves_base_order() {
        let (x0, x1) = (VReg::phys(0), VReg::phys(1));
        let (v0, v1, v2, v3, v4, v5) =
            (VReg::phys(0), VReg::phys(1), VReg::phys(2), VReg::phys(3), VReg::phys(4), VReg::phys(5));
        let mut mf = MFunc {
            func_id: 2,
            blocks: vec![MBlock {
                insts: vec![
                    MInst::LdpPost { dst1: v0, dst2: v1, size: MemSize::V128, base: x0, inc: 64 },
                    MInst::LdpImm { dst1: v2, dst2: v3, size: MemSize::V128, base: x0, off: -32 },
                    MInst::VecBin { dst: v4, op: crate::ir::VecBinOp::Add, elem: VecElem::I32, lhs: v4, rhs: v0 },
                    MInst::VecBin { dst: v5, op: crate::ir::VecBinOp::Sub, elem: VecElem::I32, lhs: v5, rhs: v1 },
                    MInst::LdpPost { dst1: v0, dst2: v1, size: MemSize::V128, base: x1, inc: 64 },
                    MInst::VecBin { dst: v4, op: crate::ir::VecBinOp::Add, elem: VecElem::I32, lhs: v4, rhs: v2 },
                    MInst::VecBin { dst: v5, op: crate::ir::VecBinOp::Sub, elem: VecElem::I32, lhs: v5, rhs: v3 },
                    MInst::VecBin { dst: v4, op: crate::ir::VecBinOp::Add, elem: VecElem::I32, lhs: v4, rhs: v0 },
                    MInst::VecBin { dst: v5, op: crate::ir::VecBinOp::Sub, elem: VecElem::I32, lhs: v5, rhs: v1 },
                    MInst::Ret { ret_gpr_mask: 0, ret_fpr_mask: (1 << 4) | (1 << 5) },
                ],
                succs: vec![],
                loop_depth: 1,
                is_cold: false,
            }],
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
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        schedule_func(&mut mf);
        let ins = &mf.blocks[0].insts;
        let pos_p0 = ins.iter().position(|i| matches!(i, MInst::LdpPost { base, .. } if *base == x0)).unwrap();
        let pos_imm0 = ins.iter().position(|i| matches!(i, MInst::LdpImm { base, .. } if *base == x0)).unwrap();
        let pos_p1 = ins.iter().position(|i| matches!(i, MInst::LdpPost { base, .. } if *base == x1)).unwrap();
        let first_v2 = ins
            .iter()
            .position(|i| matches!(i, MInst::VecBin { op: crate::ir::VecBinOp::Add, rhs, .. } if *rhs == v2))
            .unwrap();
        assert!(pos_p0 < pos_imm0, "RAW on x0 must keep LdpPost(x0) before LdpImm(x0, #-32): {ins:?}");
        assert!(
            pos_p1 < first_v2,
            "second stream LdpPost(x1) must hoist above independent NEON compute in unified window: {ins:?}"
        );
    }
}
