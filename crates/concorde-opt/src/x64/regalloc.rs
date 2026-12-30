//! Full 13-GPR (`rax, rcx, rdx, rsi, rdi, r8..r10, rbx, r12..r15`) + 15-XMM (`xmm0..xmm14`)
//! CFG-Exact, Hole-Aware Linear-Scan Register Allocator & 2-Address Lowering for x86_64 (`X64Func`).
//!
//! Features:
//! - Exact backward dataflow liveness over bitsets + `100^loop_depth`-weighted live intervals
//! - Exact per-physical-register fixed-range interference (`RAX`/`RDX` on `DivMod`/`MulHi`/`AtomicCas`,
//!   `RCX` on `ShiftCl`, `arg_gpr_mask`/`ret_gpr_mask` on `Call`/`Ret`/`TailCall`)
//! - Exact CFG-aware `crosses_call` (including landing-pad `live_in[lpad]` propagation!)
//! - Pre-regalloc RFLAGS-safe backedge Phi sinking + exact SSA `ParCopy` Phi coalescing
//! - Tied 2-address coalescing + alias-safe lowering (commutative operand swap, `CMov` cc-inversion,
//!   scratch fallback for non-commutative `dst == rhs` hazards, and `Alu -> AluMem` spill folding)
//! - Rematerialization (`MovImm`, `Lea(Slot/StackParam)`, non-GOT `GlobalAddr`) with RFLAGS protection
//!   so `MovImm(0)` (`xor r32, r32`) is never rematerialized right before flag consumers (`CMov`/`AdcSbb`)
//! - General `ParCopy` cycle resolver + deadlock-free multi-spill lowering via lazy emergency temp slots
//!   using a single reserved `SCRATCH_GPR` (`R11`) and `SCRATCH_XMM` (`XMM15`)
//! - Zero-byte frameless leaf promotion (`frame_bytes = 0`, 0 prologue insns) + SysV AMD64 16-byte stack
//!   alignment and `X64Unwind` metadata matching DWARF `.eh_frame`.

use crate::ir::{AtomicRmwOp, FltBinOp, FltUnOp, GlobalKind, SlotId, VecBinOp};
use crate::x64::mir::{
    ALLOC_XMMS, CALLEE_SAVED_GPRS, CALLEE_SAVED_GPR_MASK, CALLER_SAVED_GPR_MASK, CALLER_SAVED_XMM_MASK, R10, R12, R13,
    R14, R15, R8, R9, RAX, RBP, RBX, RCX, RDI, RDX, RSI, RSP, SCRATCH_GPR, SCRATCH_XMM, X64AluOp, X64CallTarget,
    X64CopyMove, X64Func, X64Inst, X64Mem, X64MemSize, X64Reg, X64RegClass, X64UnaryOp, callee_saved_bit,
};

/// Allocatable caller-saved GPRs (`r10, r9, r8` scratch/high-arg first, `rsi, rdi, rax` hottest ABI arg/ret regs
/// last so unhinted temps never steal `rax`/`rdi`/`rsi` from hinted `Param`/`Call`/`Ret` intervals!).
const CALLER_GPRS: &[u8] = &[R10, R9, R8, RCX, RDX, RSI, RDI, RAX];
/// Allocatable callee-saved GPRs (`rbx, r12, r13, r14, r15`, 5 regs; matches `CALLEE_SAVED_GPRS`).
const CALLEE_GPRS: &[u8] = &CALLEE_SAVED_GPRS;
/// Emergency GPR temp preference order (excludes `RSP`, `RBP`, `R11`; caller-saved first).
const EMER_GPR_ORDER: [u8; 13] = [R10, R9, R8, RDI, RSI, RCX, RDX, RAX, RBX, R12, R13, R14, R15];

/// Rematerializable constant, stack/param address, RIP-relative global address, or zero/all-ones XMM vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RematDef {
    MovImm { is64: bool, val: u64 },
    LeaSlot { slot: SlotId, disp: i32 },
    LeaStackParam { off: u32 },
    LeaBaseDisp { base: u8, disp: i32 },
    GlobalAddr { kind: GlobalKind },
    TlsAddr { tlv: u32 },
    VecConst { all_ones: bool },
    VecConst128 { lo: u64, hi: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Loc {
    Reg(u8),
    Spill(i32),
    Remat(RematDef),
}

#[inline]
fn remat_clobbers_flags(rd: RematDef) -> bool {
    matches!(rd, RematDef::MovImm { is64, val } if val == 0 || (!is64 && val as u32 == 0))
}

#[inline]
fn inst_reads_flags_x64(inst: &X64Inst) -> bool {
    matches!(
        inst,
        X64Inst::CMov { .. }
            | X64Inst::CMovMem { .. }
            | X64Inst::SetCc { .. }
            | X64Inst::SetFcc { .. }
            | X64Inst::Jcc { .. }
            | X64Inst::JmpFcc { .. }
            | X64Inst::AdcSbb { .. }
            | X64Inst::AdcSbbImm { .. }
    )
}

/// Exact match with `check::flags_after`: instructions that leave RFLAGS intact.
#[inline]
fn inst_preserves_flags_x64(inst: &X64Inst) -> bool {
    match inst {
        X64Inst::MovImm { is64, val, .. } if *val == 0 || (!*is64 && *val as u32 == 0) => false,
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
        | X64Inst::FltUn { op: FltUnOp::FSqrt, .. }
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
        | X64Inst::VecRot32Imm { .. } => true,
        _ => false,
    }
}

#[inline]
fn is_small_imm32(val: u64, is64: bool) -> bool {
    if !is64 {
        true
    } else {
        val <= u32::MAX as u64 || (val as i64 >= i32::MIN as i64 && val as i64 <= i32::MAX as i64)
    }
}

#[inline]
fn emit_remat(dst: u8, rd: RematDef, out: &mut Vec<X64Inst>) {
    match rd {
        RematDef::MovImm { is64, val } => {
            out.push(X64Inst::MovImm { dst: X64Reg::phys(dst), is64, val });
        }
        RematDef::LeaSlot { slot, disp } => {
            out.push(X64Inst::Lea { dst: X64Reg::phys(dst), mem: X64Mem::Slot { slot, disp } });
        }
        RematDef::LeaStackParam { off } => {
            out.push(X64Inst::Lea { dst: X64Reg::phys(dst), mem: X64Mem::StackParam { off } });
        }
        RematDef::LeaBaseDisp { base, disp } => {
            out.push(X64Inst::Lea {
                dst: X64Reg::phys(dst),
                mem: X64Mem::BaseDisp { base: X64Reg::phys(base), disp },
            });
        }
        RematDef::GlobalAddr { kind } => {
            out.push(X64Inst::GlobalAddr { dst: X64Reg::phys(dst), kind });
        }
        RematDef::TlsAddr { tlv } => {
            out.push(X64Inst::TlsAddr { dst: X64Reg::phys(dst), tlv });
        }
        RematDef::VecConst { all_ones } => {
            out.push(X64Inst::VecConst { dst: X64Reg::phys(dst), all_ones });
        }
        RematDef::VecConst128 { lo, hi } => {
            out.push(X64Inst::VecConst128 { dst: X64Reg::phys(dst), lo, hi });
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Interval {
    vreg: u32,
    class: X64RegClass,
    start: u32,
    end: u32,
    range_off: u32,
    range_len: u32,
    weight: f64,
    /// No caller-saved register survives the calls it lives across.
    crosses_call: bool,
    used_in_hot: bool,
    is_remat: bool,
    in_loop: bool,
    hint: u8,
    forbidden_mask: u16,
}

#[derive(Clone, Copy, Debug)]
struct ActiveEntry {
    end: u32,
    range_off: u32,
    range_len: u32,
    reg: u8,
    vreg: u32,
    weight: f64,
    class: X64RegClass,
    is_remat: bool,
}

/// Exact two-pointer half-open `[lo, hi)` overlap check between two sorted disjoint live-range lists.
#[inline]
fn ranges_overlap(a: &[(u32, u32)], b: &[(u32, u32)]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    if a.len() == 1 && b.len() == 1 {
        return a[0].0 < b[0].1 && b[0].0 < a[0].1;
    }
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let (a0, a1) = a[i];
        let (b0, b1) = b[j];
        if a0 < b1 && b0 < a1 {
            return true;
        }
        if a1 <= b0 {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

/// Visits every virtual register READ by `inst`.
#[inline]
fn for_each_vreg_use(inst: &X64Inst, mut f: impl FnMut(X64Reg)) {
    inst.for_each_use(|r| {
        if !r.is_phys() && r.is_valid() {
            f(r);
        }
    });
}

/// Visits every virtual register DEFINED by `inst`.
#[inline]
fn for_each_vreg_def(inst: &X64Inst, mut f: impl FnMut(X64Reg)) {
    inst.for_each_def(|r| {
        if !r.is_phys() && r.is_valid() {
            f(r);
        }
    });
}

/// Visits every virtual register operand (def or use) mutably.
#[inline]
fn for_each_vreg_mut(inst: &mut X64Inst, mut f: impl FnMut(&mut X64Reg)) {
    inst.for_each_use_mut(|r| {
        if !r.is_phys() && r.is_valid() {
            f(r);
        }
    });
    inst.for_each_def_mut(|r| {
        if !r.is_phys() && r.is_valid() {
            f(r);
        }
    });
}

/// Visits every physical register READ by `inst` with its bank (`is_gpr`: true for GPR, false for XMM).
fn for_each_phys_use(inst: &X64Inst, mut f: impl FnMut(bool, u8)) {
    let rmask = super::check::phys_rw_masks(inst, true).0;
    let mut gpr = rmask & 0xFFFF;
    while gpr != 0 {
        let r = gpr.trailing_zeros() as u8;
        f(true, r);
        gpr &= gpr - 1;
    }
    let mut xmm = rmask >> 16;
    while xmm != 0 {
        let r = xmm.trailing_zeros() as u8;
        f(false, r);
        xmm &= xmm - 1;
    }
}

/// Visits every physical register DEFINED by `inst` with its bank (`is_gpr`: true for GPR, false for XMM).
fn for_each_phys_def(inst: &X64Inst, mut f: impl FnMut(bool, u8)) {
    let wmask = super::check::phys_rw_masks(inst, true).1;
    let mut gpr = wmask & 0xFFFF;
    while gpr != 0 {
        let r = gpr.trailing_zeros() as u8;
        f(true, r);
        gpr &= gpr - 1;
    }
    let mut xmm = wmask >> 16;
    while xmm != 0 {
        let r = xmm.trailing_zeros() as u8;
        f(false, r);
        xmm &= xmm - 1;
    }
}

/// Reusable thread-local scratch buffers for [`allocate_with_reserved`] and [`compute_liveness`].
#[derive(Default)]
struct RegallocScratch {
    use_sets: Vec<u64>,
    def_sets: Vec<u64>,
    live_in: Vec<u64>,
    live_out: Vec<u64>,
    after_call: Vec<(u32, u32, u32)>,
    lpads: Vec<u32>,
    blk_start: Vec<u32>,
    blk_end: Vec<u32>,
    iv_start: Vec<u32>,
    iv_end: Vec<u32>,
    iv_weight: Vec<f64>,
    call_clob: Vec<u16>,
    used_in_hot: Vec<bool>,
    max_use_loop_depth: Vec<u16>,
    forbidden_gpr: Vec<u16>,
    used_by_flag_consumer: Vec<bool>,
    vreg_ranges: Vec<Vec<(u32, u32)>>,
    fixed_gpr_ranges: [Vec<(u32, u32)>; 16],
    fixed_xmm_ranges: [Vec<(u32, u32)>; 16],
    def_count: Vec<u32>,
    vreg_has_use: Vec<bool>,
    remat_cand: Vec<Option<RematDef>>,
    remat_def: Vec<Option<RematDef>>,
    cur_end: Vec<u32>,
    active_in_blk: Vec<u32>,
    blk_segs: Vec<(u32, u32, u32)>,
    phys_gpr_segs: Vec<(u8, u32, u32)>,
    phys_xmm_segs: Vec<(u8, u32, u32)>,
    all_ranges: Vec<(u32, u32)>,
    range_slice: Vec<(u32, u32)>,
    buddy: Vec<[u32; 2]>,
    crosses_call: Vec<bool>,
    alloc: Vec<Option<Loc>>,
    gpr_ivs: Vec<Interval>,
    xmm_ivs: Vec<Interval>,
}

thread_local! {
    static REGALLOC_SCRATCH: std::cell::RefCell<RegallocScratch> = std::cell::RefCell::new(RegallocScratch::default());
}

struct RegallocScratchGuard(RegallocScratch);

impl RegallocScratchGuard {
    fn take() -> Self {
        Self(REGALLOC_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut())))
    }
}

impl Drop for RegallocScratchGuard {
    fn drop(&mut self) {
        const MAX_VREGS: usize = 8192;
        const MAX_WORDS: usize = 32_768;
        let s = &mut self.0;
        let cap_vec = |v_cap: usize, limit: usize| v_cap > limit;
        if cap_vec(s.use_sets.capacity(), MAX_WORDS) { s.use_sets = Vec::new(); } else { s.use_sets.clear(); }
        if cap_vec(s.def_sets.capacity(), MAX_WORDS) { s.def_sets = Vec::new(); } else { s.def_sets.clear(); }
        if cap_vec(s.live_in.capacity(), MAX_WORDS) { s.live_in = Vec::new(); } else { s.live_in.clear(); }
        if cap_vec(s.live_out.capacity(), MAX_WORDS) { s.live_out = Vec::new(); } else { s.live_out.clear(); }
        if cap_vec(s.after_call.capacity(), MAX_VREGS) { s.after_call = Vec::new(); } else { s.after_call.clear(); }
        if cap_vec(s.lpads.capacity(), 512) { s.lpads = Vec::new(); } else { s.lpads.clear(); }
        if cap_vec(s.blk_start.capacity(), MAX_VREGS) { s.blk_start = Vec::new(); } else { s.blk_start.clear(); }
        if cap_vec(s.blk_end.capacity(), MAX_VREGS) { s.blk_end = Vec::new(); } else { s.blk_end.clear(); }
        if cap_vec(s.iv_start.capacity(), MAX_VREGS) { s.iv_start = Vec::new(); } else { s.iv_start.clear(); }
        if cap_vec(s.iv_end.capacity(), MAX_VREGS) { s.iv_end = Vec::new(); } else { s.iv_end.clear(); }
        if cap_vec(s.iv_weight.capacity(), MAX_VREGS) { s.iv_weight = Vec::new(); } else { s.iv_weight.clear(); }
        if cap_vec(s.call_clob.capacity(), MAX_VREGS) { s.call_clob = Vec::new(); } else { s.call_clob.clear(); }
        if cap_vec(s.used_in_hot.capacity(), MAX_VREGS) { s.used_in_hot = Vec::new(); } else { s.used_in_hot.clear(); }
        if cap_vec(s.max_use_loop_depth.capacity(), MAX_VREGS) { s.max_use_loop_depth = Vec::new(); } else { s.max_use_loop_depth.clear(); }
        if cap_vec(s.forbidden_gpr.capacity(), MAX_VREGS) { s.forbidden_gpr = Vec::new(); } else { s.forbidden_gpr.clear(); }
        if cap_vec(s.used_by_flag_consumer.capacity(), MAX_VREGS) { s.used_by_flag_consumer = Vec::new(); } else { s.used_by_flag_consumer.clear(); }
        if cap_vec(s.vreg_ranges.capacity(), MAX_VREGS) {
            s.vreg_ranges = Vec::new();
        } else {
            for r in &mut s.vreg_ranges {
                if r.capacity() > 32 { *r = Vec::new(); } else { r.clear(); }
            }
        }
        for r in &mut s.fixed_gpr_ranges {
            if r.capacity() > 1024 { *r = Vec::new(); } else { r.clear(); }
        }
        for r in &mut s.fixed_xmm_ranges {
            if r.capacity() > 1024 { *r = Vec::new(); } else { r.clear(); }
        }
        if cap_vec(s.def_count.capacity(), MAX_VREGS) { s.def_count = Vec::new(); } else { s.def_count.clear(); }
        if cap_vec(s.vreg_has_use.capacity(), MAX_VREGS) { s.vreg_has_use = Vec::new(); } else { s.vreg_has_use.clear(); }
        if cap_vec(s.remat_cand.capacity(), MAX_VREGS) { s.remat_cand = Vec::new(); } else { s.remat_cand.clear(); }
        if cap_vec(s.remat_def.capacity(), MAX_VREGS) { s.remat_def = Vec::new(); } else { s.remat_def.clear(); }
        if cap_vec(s.cur_end.capacity(), MAX_VREGS) { s.cur_end = Vec::new(); } else { s.cur_end.clear(); }
        if cap_vec(s.active_in_blk.capacity(), MAX_VREGS) { s.active_in_blk = Vec::new(); } else { s.active_in_blk.clear(); }
        if cap_vec(s.blk_segs.capacity(), MAX_VREGS) { s.blk_segs = Vec::new(); } else { s.blk_segs.clear(); }
        if cap_vec(s.phys_gpr_segs.capacity(), 2048) { s.phys_gpr_segs = Vec::new(); } else { s.phys_gpr_segs.clear(); }
        if cap_vec(s.phys_xmm_segs.capacity(), 2048) { s.phys_xmm_segs = Vec::new(); } else { s.phys_xmm_segs.clear(); }
        if cap_vec(s.all_ranges.capacity(), MAX_WORDS) { s.all_ranges = Vec::new(); } else { s.all_ranges.clear(); }
        if cap_vec(s.range_slice.capacity(), MAX_VREGS) { s.range_slice = Vec::new(); } else { s.range_slice.clear(); }
        if cap_vec(s.buddy.capacity(), MAX_VREGS) { s.buddy = Vec::new(); } else { s.buddy.clear(); }
        if cap_vec(s.crosses_call.capacity(), MAX_VREGS) { s.crosses_call = Vec::new(); } else { s.crosses_call.clear(); }
        if cap_vec(s.alloc.capacity(), MAX_VREGS) { s.alloc = Vec::new(); } else { s.alloc.clear(); }
        if cap_vec(s.gpr_ivs.capacity(), MAX_VREGS) { s.gpr_ivs = Vec::new(); } else { s.gpr_ivs.clear(); }
        if cap_vec(s.xmm_ivs.capacity(), MAX_VREGS) { s.xmm_ivs = Vec::new(); } else { s.xmm_ivs.clear(); }
        let taken = std::mem::take(s);
        let _ = REGALLOC_SCRATCH.try_with(|slot| {
            *slot.borrow_mut() = taken;
        });
    }
}

#[cfg(test)]
fn compute_liveness(mf: &X64Func, n_vregs: usize, n_words: usize) -> (Vec<u64>, Vec<u64>) {
    let mut s = RegallocScratch::default();
    compute_liveness_into(mf, n_vregs, n_words, &mut s);
    (s.live_in, s.live_out)
}

/// Computes exact per-block bitset liveness (`live_in`, `live_out`) for virtual registers in `mf` into scratch buffers.
fn compute_liveness_into(mf: &X64Func, n_vregs: usize, n_words: usize, s: &mut RegallocScratch) {
    let _t = crate::timing::scope("analysis: liveness");
    let n_blocks = mf.blocks.len();
    let total = n_blocks * n_words;
    s.live_in.clear();
    s.live_in.resize(total, 0);
    s.live_out.clear();
    s.live_out.resize(total, 0);

    // 1-block acyclic fast path: zero fixed-point loop, zero `after_call`/`lpads`!
    if n_blocks == 1 && mf.blocks[0].succs.is_empty() {
        s.def_sets.clear();
        s.def_sets.resize(n_words, 0);
        for inst in &mf.blocks[0].insts {
            for_each_vreg_use(inst, |v| {
                let idx = v.index();
                if idx < n_vregs {
                    let w = idx >> 6;
                    let bit = 1u64 << (idx & 63);
                    if (s.def_sets[w] & bit) == 0 {
                        s.live_in[w] |= bit;
                    }
                }
            });
            for_each_vreg_def(inst, |v| {
                let idx = v.index();
                if idx < n_vregs {
                    s.def_sets[idx >> 6] |= 1u64 << (idx & 63);
                }
            });
        }
        return;
    }

    s.use_sets.clear();
    s.use_sets.resize(total, 0);
    s.def_sets.clear();
    s.def_sets.resize(total, 0);
    s.after_call.clear();
    s.lpads.clear();
    for (bi, blk) in mf.blocks.iter().enumerate() {
        let base = bi * n_words;
        s.lpads.clear();
        for inst in &blk.insts {
            for_each_vreg_use(inst, |v| {
                let idx = v.index();
                if idx < n_vregs {
                    let w = idx >> 6;
                    let bit = 1u64 << (idx & 63);
                    if (s.def_sets[base + w] & bit) == 0 {
                        s.use_sets[base + w] |= bit;
                    }
                }
            });
            for_each_vreg_def(inst, |v| {
                let idx = v.index();
                if idx < n_vregs {
                    let w = idx >> 6;
                    let bit = 1u64 << (idx & 63);
                    if ((s.def_sets[base + w] | s.use_sets[base + w]) & bit) == 0 {
                        s.after_call.extend(s.lpads.iter().map(|&lp| (bi as u32, lp, v.0)));
                    }
                    s.def_sets[base + w] |= bit;
                }
            });
            if let X64Inst::Call { lpad: Some(lp), .. } = *inst
                && (lp as usize) < n_blocks
            {
                s.lpads.push(lp);
            }
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n_blocks).rev() {
            let base = bi * n_words;
            for &succ in &mf.blocks[bi].succs {
                let si = succ as usize;
                if si < n_blocks {
                    let sbase = si * n_words;
                    for w in 0..n_words {
                        let old = s.live_out[base + w];
                        let nw = old | s.live_in[sbase + w];
                        if nw != old {
                            s.live_out[base + w] = nw;
                            changed = true;
                        }
                    }
                }
            }
            for w in 0..n_words {
                let old = s.live_in[base + w];
                let nw = old | s.use_sets[base + w] | (s.live_out[base + w] & !s.def_sets[base + w]);
                if nw != old {
                    s.live_in[base + w] = nw;
                    changed = true;
                }
            }
        }
        for &(bi, lp, v) in &s.after_call {
            let (w, bit) = ((v >> 6) as usize, 1u64 << (v & 63));
            let at = bi as usize * n_words + w;
            if s.live_in[lp as usize * n_words + w] & bit != 0 && s.live_in[at] & bit == 0 {
                s.live_in[at] |= bit;
                changed = true;
            }
        }
    }
}

/// Exact interference check between two virtual registers `a` and `b` using precomputed `live_in` and `live_out` bitsets.
fn vregs_interfere_indexed(
    mf: &X64Func,
    live_in: &[u64],
    live_out: &[u64],
    n_words: usize,
    a: u32,
    b: u32,
    vreg_blocks: &[Vec<u32>],
) -> bool {
    let a_vr = X64Reg(a);
    let b_vr = X64Reg(b);
    let (aw, ab) = ((a as usize) >> 6, 1u64 << ((a as usize) & 63));
    let (bw, bb) = ((b as usize) >> 6, 1u64 << ((b as usize) & 63));

    for bi in 0..mf.blocks.len() {
        let base = bi * n_words;
        if (live_out[base + aw] & ab) != 0 && (live_out[base + bw] & bb) != 0 {
            return true;
        }
    }

    let check_block = |bi: usize| -> bool {
        let blk = &mf.blocks[bi];
        let base = bi * n_words;
        let mut la = (live_out[base + aw] & ab) != 0;
        let mut lb = (live_out[base + bw] & bb) != 0;
        if la && lb {
            return true;
        }
        for inst in blk.insts.iter().rev() {
            // Where a call unwinds to needs its values during the call, also those that are set anew after it.
            if let X64Inst::Call { lpad: Some(lp), .. } = *inst
                && (lp as usize) < mf.blocks.len()
            {
                let base = lp as usize * n_words;
                la |= live_in[base + aw] & ab != 0;
                lb |= live_in[base + bw] & bb != 0;
                if la && lb {
                    return true;
                }
            }
            match inst {
                X64Inst::ParCopy(moves) => {
                    let (mut def_a, mut def_b, mut use_a, mut use_b) = (false, false, false, false);
                    let (mut a_from_b, mut b_from_a) = (false, false);
                    for m in moves {
                        if m.dst == a_vr {
                            def_a = true;
                            if m.src == b_vr {
                                a_from_b = true;
                            }
                        }
                        if m.dst == b_vr {
                            def_b = true;
                            if m.src == a_vr {
                                b_from_a = true;
                            }
                        }
                        if m.src == a_vr {
                            use_a = true;
                        }
                        if m.src == b_vr {
                            use_b = true;
                        }
                    }
                    if def_a && def_b {
                        return true;
                    }
                    if (def_a && lb && !a_from_b) || (def_b && la && !b_from_a) {
                        return true;
                    }
                    if def_a {
                        la = false;
                    }
                    if def_b {
                        lb = false;
                    }
                    if use_a {
                        la = true;
                    }
                    if use_b {
                        lb = true;
                    }
                    if la && lb {
                        return true;
                    }
                }
                _ => {
                    let (mut def_a, mut def_b, mut use_a, mut use_b) = (false, false, false, false);
                    for_each_vreg_def(inst, |v| {
                        if v == a_vr {
                            def_a = true;
                        }
                        if v == b_vr {
                            def_b = true;
                        }
                    });
                    for_each_vreg_use(inst, |v| {
                        if v == a_vr {
                            use_a = true;
                        }
                        if v == b_vr {
                            use_b = true;
                        }
                    });
                    if def_a && def_b {
                        return true;
                    }
                    let a_from_b = matches!(inst, X64Inst::Mov { dst, src, .. } if *dst == a_vr && *src == b_vr);
                    let b_from_a = matches!(inst, X64Inst::Mov { dst, src, .. } if *dst == b_vr && *src == a_vr);
                    if (def_a && lb && !a_from_b) || (def_b && la && !b_from_a) {
                        return true;
                    }
                    if def_a {
                        la = false;
                    }
                    if def_b {
                        lb = false;
                    }
                    if use_a {
                        la = true;
                    }
                    if use_b {
                        lb = true;
                    }
                    if la && lb {
                        return true;
                    }
                }
            }
        }
        false
    };

    let ba = &vreg_blocks[a as usize];
    let bb_list = &vreg_blocks[b as usize];
    let (mut ia, mut ib) = (0usize, 0usize);
    while ia < ba.len() && ib < bb_list.len() {
        let bi = if ba[ia] < bb_list[ib] {
            let v = ba[ia];
            ia += 1;
            v
        } else if bb_list[ib] < ba[ia] {
            let v = bb_list[ib];
            ib += 1;
            v
        } else {
            let v = ba[ia];
            ia += 1;
            ib += 1;
            v
        };
        if check_block(bi as usize) {
            return true;
        }
    }
    while ia < ba.len() {
        if check_block(ba[ia] as usize) {
            return true;
        }
        ia += 1;
    }
    while ib < bb_list.len() {
        if check_block(bb_list[ib] as usize) {
            return true;
        }
        ib += 1;
    }
    false
}

#[inline]
fn is_sinkable_pure_vreg_alu(inst: &X64Inst) -> bool {
    let ok_op = matches!(
        inst,
        X64Inst::Lea { mem: X64Mem::BaseDisp { .. } | X64Mem::Sib { .. }, .. }
            | X64Inst::Alu { .. }
            | X64Inst::AluImm { .. }
            | X64Inst::Imul { .. }
            | X64Inst::ImulMem { .. }
            | X64Inst::ImulImm { .. }
            | X64Inst::ImulMemImm { .. }
            | X64Inst::ShiftImm { .. }
            | X64Inst::Extend { .. }
            | X64Inst::Unary { op: X64UnaryOp::Neg | X64UnaryOp::Not | X64UnaryOp::Bswap | X64UnaryOp::Bswap16, .. }
    );
    if !ok_op {
        return false;
    }
    let mut any_phys = false;
    inst.for_each_use(|v| {
        if v.is_phys() {
            any_phys = true;
        }
    });
    inst.for_each_def(|v| {
        if v.is_phys() {
            any_phys = true;
        }
    });
    !any_phys
}

#[inline]
fn is_block_end(inst: &X64Inst) -> bool {
    // (The landing pad of a call may read what is defined before it.)
    inst.is_terminator() || matches!(inst, X64Inst::ParCopy(_) | X64Inst::Call { lpad: Some(_), .. })
}

#[inline]
fn is_sink_barrier(inst: &X64Inst) -> bool {
    // Stop before any terminator, ParCopy, or RFLAGS producer/consumer so sinking an Alu never clobbers RFLAGS!
    is_block_end(inst)
        || matches!(
            inst,
            X64Inst::Cmp { .. }
                | X64Inst::CmpImm { .. }
                | X64Inst::CmpImm8 { .. }
                | X64Inst::CmpMem { .. }
                | X64Inst::CmpMemImm { .. }
                | X64Inst::Test { .. }
                | X64Inst::TestImm { .. }
                | X64Inst::TestMemImm { .. }
                | X64Inst::Bt { .. }
                | X64Inst::BtImm { .. }
                | X64Inst::PTest { .. }
                | X64Inst::UComi { .. }
                | X64Inst::UComiMem { .. }
                | X64Inst::SetCc { .. }
                | X64Inst::SetFcc { .. }
                | X64Inst::CMov { .. }
                | X64Inst::CMovMem { .. }
                | X64Inst::AdcSbb { .. }
                | X64Inst::AdcSbbImm { .. }
                | X64Inst::IntOvf { .. }
        )
}

/// Pre-regalloc intra-block register-pressure sinker: sinks pure flag-agnostic virtual definitions
/// (`Lea`, `VecBin`, `VecUn`, `VecBsl`, and alias-safe `V128` `Load`s) down to immediately before their first use
/// in the same basic block.
///
/// This collapses horizontal breadth-first unrolled loops (e.g. 4x SIMD `clamp_select_loop` with 8 masks live at
/// once, or 4x `tco_collatz_sum` with `n-1..n-4` all computed up front) so peak live register pressure stays
/// comfortably inside x86_64's 13 GPRs / 15 XMMs with zero spills and zero `XMM0` mask copies!
fn sink_pure_defs_to_first_use(mf: &mut X64Func) {
    for blk in &mut mf.blocks {
        let n = blk.insts.len();
        if n < 3 || n > 4096 {
            continue;
        }
        // Backward scan so sinking consumers exposes later first-use positions for their producers too!
        for i in (0..n.saturating_sub(1)).rev() {
            let is_mem_load = matches!(
                blk.insts[i],
                X64Inst::Load {
                    dst,
                    size: X64MemSize::U32 | X64MemSize::U64 | X64MemSize::V128,
                    mem: X64Mem::BaseDisp { .. } | X64Mem::Sib { .. },
                } if !dst.is_phys() && dst.is_valid()
            );
            let is_pure_flagless = is_mem_load
                || matches!(
                    blk.insts[i],
                    X64Inst::Lea { dst, .. }
                        | X64Inst::VecConst { dst, .. }
                        | X64Inst::VecConst128 { dst, .. }
                        | X64Inst::VecSplat { dst, .. }
                        | X64Inst::VecBin { dst, .. }
                        | X64Inst::VecUn { dst, .. }
                        | X64Inst::VecBsl { dst, .. }
                        | X64Inst::VecTbl { dst, .. }
                        | X64Inst::VecUnpackLo64 { dst, .. }
                        | X64Inst::VecAndNot { dst, .. }
                        | X64Inst::VecRot32Imm { dst, .. }
                        | X64Inst::FltBin { dst, .. }
                        | X64Inst::FltUn { dst, .. }
                        if !dst.is_phys() && dst.is_valid()
                );
            if !is_pure_flagless {
                continue;
            }
            let mut dst = X64Reg::INVALID;
            let mut any_phys = false;
            blk.insts[i].for_each_def(|d| {
                if d.is_phys() {
                    any_phys = true;
                } else {
                    dst = d;
                }
            });
            let mut srcs = [X64Reg::INVALID; 4];
            let mut n_srcs = 0usize;
            blk.insts[i].for_each_use(|u| {
                if u.is_phys() {
                    any_phys = true;
                } else if u.is_valid() && n_srcs < 4 {
                    srcs[n_srcs] = u;
                    n_srcs += 1;
                }
            });
            if any_phys || !dst.is_valid() {
                continue;
            }

            // Find the earliest legal sink position up to the first use of `dst` in this block (bounded O(1) window).
            let mut target = i;
            let j_lim = (i + 128).min(n);
            for j in (i + 1)..j_lim {
                let inst = &blk.insts[j];
                // Never cross terminators, calls, or `ParCopy` (and loads never cross memory writes/fences).
                if inst.is_terminator() || inst.is_call_like() || matches!(inst, X64Inst::ParCopy(_)) {
                    break;
                }
                if is_mem_load
                    && matches!(
                        inst,
                        X64Inst::Store { .. }
                            | X64Inst::StoreImm { .. }
                            | X64Inst::AluToMem { .. }
                            | X64Inst::AluToMemImm { .. }
                            | X64Inst::SlotCopy { .. }
                            | X64Inst::MemCpy { .. }
                            | X64Inst::AtomicStore { .. }
                            | X64Inst::AtomicRmw { .. }
                            | X64Inst::AtomicCas { .. }
                            | X64Inst::Fence { .. }
                    )
                {
                    break;
                }
                let mut uses_dst = false;
                inst.for_each_use(|u| {
                    if u == dst {
                        uses_dst = true;
                    }
                });
                if uses_dst {
                    target = j - 1;
                    break;
                }
                let mut clobbers_src_or_dst = false;
                inst.for_each_def(|d| {
                    if d == dst || srcs[..n_srcs].contains(&d) {
                        clobbers_src_or_dst = true;
                    }
                });
                if clobbers_src_or_dst {
                    break;
                }
            }
            if target > i {
                blk.insts[i..=target].rotate_left(1);
            }
        }
    }
}

/// Sinks pure, flag-preserving loop-exit-only definitions (such as `VecExtract`, `MovGprXmm`, `Mov`, `Extend`,
/// `Lea`) out of hot loop blocks into the single colder block that exclusively consumes them (e.g. a depth-0
/// loop-exit `ParCopy` trampoline). Eliminates dead-in-loop lane extractions and GPR spills on every iteration.
fn sink_loop_exit_pure_defs(mf: &mut X64Func) {
    let n_blocks = mf.blocks.len();
    let n_vregs = mf.vreg_class.len();
    if n_blocks <= 1 || n_vregs == 0 || n_vregs > 16_384 || n_blocks > 2048 {
        return;
    }
    if !mf.blocks.iter().any(|b| b.loop_depth > 0) {
        return;
    }

    let mut is_lpad = vec![false; n_blocks];
    let mut def_cnt = vec![0u32; n_vregs];
    let mut def_blk = vec![u32::MAX; n_vregs];
    let mut def_pos = vec![0u32; n_vregs];
    let mut use_blks: Vec<Vec<u32>> = vec![Vec::new(); n_vregs];

    for (bi, blk) in mf.blocks.iter().enumerate() {
        for (ii, inst) in blk.insts.iter().enumerate() {
            if let X64Inst::Call { lpad: Some(lp), .. } = *inst
                && (lp as usize) < n_blocks
            {
                is_lpad[lp as usize] = true;
            }
            for_each_vreg_def(inst, |v| {
                let idx = v.index();
                if idx < n_vregs {
                    def_cnt[idx] = def_cnt[idx].saturating_add(1);
                    def_blk[idx] = bi as u32;
                    def_pos[idx] = ii as u32;
                }
            });
            for_each_vreg_use(inst, |v| {
                let idx = v.index();
                if idx < n_vregs {
                    use_blks[idx].push(bi as u32);
                }
            });
        }
    }

    let mut sunk: Vec<Vec<X64Inst>> = vec![Vec::new(); n_blocks];
    let mut any_sunk = false;

    for bi in (0..n_blocks).rev() {
        let depth = mf.blocks[bi].loop_depth;
        if depth == 0 {
            continue;
        }
        let n_insts = mf.blocks[bi].insts.len();
        let last_call = mf.blocks[bi].insts.iter().rposition(|inst| inst.is_call_like());
        let mut removed = false;

        for ii in (0..n_insts).rev() {
            let inst = &mf.blocks[bi].insts[ii];
            let is_pure_sinkable = matches!(
                inst,
                X64Inst::VecExtract { .. }
                    | X64Inst::MovGprXmm { .. }
                    | X64Inst::Mov { .. }
                    | X64Inst::Extend { .. }
                    | X64Inst::Lea { mem: X64Mem::BaseDisp { .. } | X64Mem::Sib { .. }, .. }
            );
            if !is_pure_sinkable {
                continue;
            }
            // Never extend an operand's live range across a call later in the same block.
            if let Some(lc) = last_call
                && lc > ii
            {
                continue;
            }

            let mut dst = X64Reg::INVALID;
            let mut n_defs = 0usize;
            let mut any_phys = false;
            inst.for_each_def(|d| {
                if d.is_phys() {
                    any_phys = true;
                } else {
                    dst = d;
                    n_defs += 1;
                }
            });
            if any_phys || n_defs != 1 || !dst.is_valid() || dst.index() >= n_vregs {
                continue;
            }
            if def_cnt[dst.index()] != 1 {
                continue;
            }
            let ublks = &use_blks[dst.index()];
            if ublks.is_empty() {
                continue;
            }
            let exit_bi = ublks[0] as usize;
            if exit_bi == bi
                || exit_bi == 0
                || exit_bi >= n_blocks
                || is_lpad[exit_bi]
                || mf.blocks[exit_bi].loop_depth >= depth
                || !ublks.iter().all(|&b| b as usize == exit_bi)
            {
                continue;
            }

            let mut srcs = [X64Reg::INVALID; 4];
            let mut n_srcs = 0usize;
            inst.for_each_use(|u| {
                if u.is_phys() {
                    any_phys = true;
                } else if u.is_valid() {
                    if n_srcs < 4 {
                        srcs[n_srcs] = u;
                    }
                    n_srcs += 1;
                }
            });
            if any_phys || n_srcs > 4 {
                continue;
            }
            let srcs_safe = srcs[..n_srcs].iter().all(|&s| {
                let si = s.index();
                if si >= n_vregs || def_cnt[si] != 1 {
                    return false;
                }
                let db = def_blk[si] as usize;
                if db == bi {
                    (def_pos[si] as usize) < ii
                        && last_call.is_none_or(|lc| lc < def_pos[si] as usize)
                } else {
                    db < n_blocks && mf.blocks[db].loop_depth == 0
                }
            });
            if !srcs_safe {
                continue;
            }

            let moved = std::mem::replace(&mut mf.blocks[bi].insts[ii], X64Inst::Nop);
            sunk[exit_bi].push(moved);
            for &s in &srcs[..n_srcs] {
                let ub = &mut use_blks[s.index()];
                if let Some(pos) = ub.iter().position(|&b| b as usize == bi) {
                    ub[pos] = exit_bi as u32;
                }
            }
            removed = true;
            any_sunk = true;
        }
        if removed {
            mf.blocks[bi].insts.retain(|i| !matches!(i, X64Inst::Nop));
        }
    }

    if any_sunk {
        for (bi, mut moved) in sunk.into_iter().enumerate() {
            if !moved.is_empty() {
                moved.reverse();
                moved.append(&mut mf.blocks[bi].insts);
                mf.blocks[bi].insts = moved;
            }
        }
    }
}

/// RFLAGS-safe sinking of pure loop-backedge Phi-update instructions past the last intra-block use of `phi_v`
/// so `coalesce_parcopies` can coalesce `next_v` directly onto `phi_v` with zero backedge `mov`s!
fn sink_backedge_phi_defs(mf: &mut X64Func, n_vregs: usize, n_words: usize, live_out: &[u64]) {
    if mf.blocks.len() <= 1 || n_vregs > 8192 || mf.blocks.len() > 1024 {
        return;
    }
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    for blk in &mf.blocks {
        let mut depth = blk.loop_depth;
        for &s in &blk.succs {
            if (s as usize) < mf.blocks.len() {
                depth = depth.max(mf.blocks[s as usize].loop_depth);
            }
        }
        if depth == 0 {
            continue;
        }
        for inst in &blk.insts {
            if let X64Inst::ParCopy(moves) = inst {
                for m in moves {
                    if !m.dst.is_phys() && !m.src.is_phys() && m.dst != m.src {
                        pairs.push((m.dst.0, m.src.0));
                    }
                }
            }
        }
    }
    if pairs.is_empty() {
        return;
    }

    let mut def_blk = vec![u32::MAX; n_vregs];
    for (bi, blk) in mf.blocks.iter().enumerate() {
        for inst in &blk.insts {
            for_each_vreg_def(inst, |v| {
                let i = v.index();
                if i < n_vregs {
                    if def_blk[i] == u32::MAX {
                        def_blk[i] = bi as u32;
                    } else {
                        def_blk[i] = u32::MAX - 1;
                    }
                }
            });
        }
    }

    for (phi_v, next_v) in pairs {
        if (phi_v as usize) >= n_vregs || (next_v as usize) >= n_vregs {
            continue;
        }
        let bi = def_blk[next_v as usize];
        if bi >= mf.blocks.len() as u32 {
            continue;
        }
        let bi = bi as usize;
        let pw = (phi_v as usize) >> 6;
        let pb = 1u64 << ((phi_v as usize) & 63);
        if (live_out[bi * n_words + pw] & pb) != 0 {
            continue;
        }

        let blk = &mut mf.blocks[bi];
        let next_vr = X64Reg(next_v);
        let phi_vr = X64Reg(phi_v);

        let mut def_idx = None;
        for (idx, inst) in blk.insts.iter().enumerate() {
            if inst.is_terminator() || matches!(inst, X64Inst::ParCopy(_)) {
                break;
            }
            let mut defs_next = false;
            for_each_vreg_def(inst, |v| {
                if v == next_vr {
                    defs_next = true;
                }
            });
            if defs_next {
                def_idx = Some(idx);
                break;
            }
        }
        let Some(def_idx) = def_idx else {
            continue;
        };
        if !is_sinkable_pure_vreg_alu(&blk.insts[def_idx]) {
            continue;
        }
        // `Lea` never touches RFLAGS so it can sink past `Cmp`/`Test`/`CMov` all the way to `ParCopy`/terminator!
        let end_lim = if matches!(blk.insts[def_idx], X64Inst::Lea { .. }) {
            blk.insts.iter().position(is_block_end).unwrap_or(blk.insts.len())
        } else {
            blk.insts.iter().position(is_sink_barrier).unwrap_or(blk.insts.len())
        };
        if def_idx >= end_lim {
            continue;
        }

        let mut last_phi_use = def_idx;
        for (idx, inst) in blk.insts[..end_lim].iter().enumerate().skip(def_idx + 1) {
            let mut uses_phi = false;
            for_each_vreg_use(inst, |v| {
                if v == phi_vr {
                    uses_phi = true;
                }
            });
            if uses_phi {
                last_phi_use = idx;
            }
        }
        if last_phi_use <= def_idx {
            continue;
        }

        let mut srcs = [X64Reg::INVALID; 4];
        let mut n_srcs = 0usize;
        for_each_vreg_use(&blk.insts[def_idx], |v| {
            if n_srcs < 4 {
                srcs[n_srcs] = v;
                n_srcs += 1;
            }
        });

        let mut safe = true;
        for inst in &blk.insts[(def_idx + 1)..=last_phi_use] {
            for_each_vreg_use(inst, |v| {
                if v == next_vr {
                    safe = false;
                }
            });
            for_each_vreg_def(inst, |v| {
                if srcs[..n_srcs].contains(&v) {
                    safe = false;
                }
            });
            if !safe {
                break;
            }
        }
        if safe {
            blk.insts[def_idx..=last_phi_use].rotate_left(1);
        }
    }
}

/// Whether no register of `class` that a call may overwrite survives all the calls with these clobber masks together:
/// a value that lives across them needs a callee-saved register (vector registers have none: a stack slot).
fn none_survives(class: X64RegClass, clobbered: u16) -> bool {
    let regs: &[u8] = if class == X64RegClass::Gpr { CALLER_GPRS } else { &ALLOC_XMMS };
    regs.iter().all(|&r| clobbered & 1 << r != 0)
}

/// Pre-regalloc exact SSA `ParCopy` Phi coalescing: eliminates loop-carried `Phi` back-edge copies (both GPR and XMM)
/// even when linear-scan `[start, end]` spans would falsely overlap across trampoline blocks!
fn coalesce_parcopies(mf: &mut X64Func, n_vregs: usize, n_words: usize, live_in: &mut [u64], live_out: &mut [u64]) -> bool {
    let n_blocks = mf.blocks.len();
    if n_vregs > 32_768 || n_blocks > 4096 {
        return false;
    }
    // Zero-alloc fast exit when the function has no vreg-to-vreg `ParCopy` or `Mov` candidates!
    let has_vreg_copy = mf.blocks.iter().any(|b| {
        b.insts.iter().any(|inst| match inst {
            X64Inst::ParCopy(moves) => moves.iter().any(|m| !m.dst.is_phys() && !m.src.is_phys() && m.dst != m.src),
            X64Inst::Mov { dst, src, .. } => !dst.is_phys() && !src.is_phys() && dst != src,
            _ => false,
        })
    });
    if !has_vreg_copy {
        return false;
    }

    // What the calls each vreg lives across overwrite, in its class.
    let mut call_clob = vec![0u16; n_vregs];
    let mut def_cnt = vec![0u32; n_vregs];
    let mut use_cnt = vec![0u32; n_vregs];
    let mut is_zero_def = vec![false; n_vregs];
    let mut vreg_blocks: Vec<Vec<u32>> = vec![Vec::new(); n_vregs];
    let mut cands: Vec<(u16, u32, u32)> = Vec::new();
    for (bi, blk) in mf.blocks.iter().enumerate() {
        let bi_u32 = bi as u32;
        let mut depth = blk.loop_depth;
        for &s in &blk.succs {
            if (s as usize) < n_blocks {
                depth = depth.max(mf.blocks[s as usize].loop_depth);
            }
        }
        let mut has_call = false;
        for inst in &blk.insts {
            if inst.is_call_like() {
                has_call = true;
            }
            if let X64Inst::MovImm { dst, val: 0, .. } = *inst
                && !dst.is_phys()
                && dst.is_valid()
                && dst.index() < n_vregs
            {
                is_zero_def[dst.index()] = true;
            }
            for_each_vreg_def(inst, |v| {
                let vi = v.index();
                if vi < n_vregs {
                    def_cnt[vi] = def_cnt[vi].saturating_add(1);
                    if vreg_blocks[vi].last().copied() != Some(bi_u32) {
                        vreg_blocks[vi].push(bi_u32);
                    }
                }
            });
            for_each_vreg_use(inst, |v| {
                let vi = v.index();
                if vi < n_vregs {
                    use_cnt[vi] = use_cnt[vi].saturating_add(1);
                    if vreg_blocks[vi].last().copied() != Some(bi_u32) {
                        vreg_blocks[vi].push(bi_u32);
                    }
                }
            });
            match inst {
                X64Inst::ParCopy(moves) => {
                    for m in moves {
                        if !m.dst.is_phys() && !m.src.is_phys() && m.dst != m.src {
                            let (d, s) = (m.dst.0, m.src.0);
                            if mf.vreg_class[d as usize] == mf.vreg_class[s as usize] {
                                cands.push((depth, d, s));
                            }
                        }
                    }
                }
                X64Inst::Mov { dst, src, .. } if !dst.is_phys() && !src.is_phys() && dst != src => {
                    let (d, s) = (dst.0, src.0);
                    if mf.vreg_class[d as usize] == mf.vreg_class[s as usize] {
                        cands.push((depth, d, s));
                    }
                }
                _ => {}
            }
        }
        if has_call {
            let base = bi * n_words;
            let mut live = live_out[base..base + n_words].to_vec();
            for inst in blk.insts.iter().rev() {
                if inst.is_call_like() {
                    for (w, &bits) in live.iter().enumerate() {
                        let mut m = bits;
                        while m != 0 {
                            let tz = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let v = (w << 6) + tz;
                            if v < n_vregs {
                                call_clob[v] |= match mf.vreg_class[v] {
                                    X64RegClass::Xmm => inst.clobber_xmm_mask(),
                                    X64RegClass::Gpr => inst.clobber_gpr_mask(),
                                };
                            }
                        }
                    }
                }
                for_each_vreg_def(inst, |v| {
                    let i = v.index();
                    if i < n_vregs {
                        live[i >> 6] &= !(1u64 << (i & 63));
                    }
                });
                for_each_vreg_use(inst, |v| {
                    let i = v.index();
                    if i < n_vregs {
                        live[i >> 6] |= 1u64 << (i & 63);
                    }
                });
            }
        }
    }
    if cands.is_empty() {
        return false;
    }
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

    let mut uf: Vec<u32> = (0..n_vregs as u32).collect();
    let find = |uf: &mut [u32], mut x: u32| -> u32 {
        while uf[x as usize] != x {
            uf[x as usize] = uf[uf[x as usize] as usize];
            x = uf[x as usize];
        }
        x
    };

    let mut any = false;
    let mut merged_blks: Vec<u32> = Vec::with_capacity(16);
    for (depth, raw_d, raw_s) in cands {
        let a = find(&mut uf, raw_d);
        let b = find(&mut uf, raw_s);
        if a == b {
            continue;
        }
        let a_pure_zero = def_cnt[a as usize] == 1 && is_zero_def[a as usize] && use_cnt[a as usize] > 1;
        let b_pure_zero = def_cnt[b as usize] == 1 && is_zero_def[b as usize] && use_cnt[b as usize] > 1;
        if a_pure_zero || b_pure_zero {
            continue;
        }
        let ha = mf.vreg_hint[a as usize];
        let hb = mf.vreg_hint[b as usize];
        // A hint to a register that the calls it lives across overwrite is no use.
        let hint = |h: u8, clob: u16| if h < 16 && clob & 1 << h != 0 { u8::MAX } else { h };
        let (clob_a, clob_b) = (call_clob[a as usize], call_clob[b as usize]);
        let (eff_ha, eff_hb) = (hint(ha, clob_a), hint(hb, clob_b));
        if depth == 0 && eff_ha != u8::MAX && eff_hb != u8::MAX && eff_ha != eff_hb {
            continue;
        }
        // One that has to live on the stack does not take the other with it.
        let spilled = |clob| none_survives(X64RegClass::Xmm, clob);
        if mf.vreg_class[a as usize] == X64RegClass::Xmm
            && spilled(clob_a | clob_b) != (spilled(clob_a) && spilled(clob_b))
        {
            continue;
        }
        if vregs_interfere_indexed(mf, live_in, live_out, n_words, a, b, &vreg_blocks) {
            continue;
        }
        uf[b as usize] = a;
        def_cnt[a as usize] = def_cnt[a as usize].saturating_add(def_cnt[b as usize]);
        use_cnt[a as usize] = use_cnt[a as usize].saturating_add(use_cnt[b as usize]);
        is_zero_def[a as usize] &= is_zero_def[b as usize];
        call_clob[a as usize] |= clob_b;
        if eff_ha == u8::MAX && eff_hb != u8::MAX {
            mf.vreg_hint[a as usize] = eff_hb;
        } else if eff_ha == u8::MAX {
            mf.vreg_hint[a as usize] = u8::MAX;
        }
        let a_vr = X64Reg(a);
        let b_vr = X64Reg(b);
        let b_blks = std::mem::take(&mut vreg_blocks[b as usize]);
        for &bi_u32 in &b_blks {
            let blk = &mut mf.blocks[bi_u32 as usize];
            for inst in &mut blk.insts {
                for_each_vreg_mut(inst, |v| {
                    if *v == b_vr {
                        *v = a_vr;
                    }
                });
                if let X64Inst::ParCopy(moves) = inst {
                    moves.retain(|m| m.dst != m.src);
                }
            }
            blk.insts.retain(|inst| match inst {
                X64Inst::ParCopy(moves) => !moves.is_empty(),
                X64Inst::Mov { dst, src, .. } => dst != src,
                _ => true,
            });
        }
        if !b_blks.is_empty() {
            merged_blks.clear();
            let a_blks = &vreg_blocks[a as usize];
            let (mut ia, mut ib) = (0usize, 0usize);
            while ia < a_blks.len() && ib < b_blks.len() {
                if a_blks[ia] < b_blks[ib] {
                    merged_blks.push(a_blks[ia]);
                    ia += 1;
                } else if b_blks[ib] < a_blks[ia] {
                    merged_blks.push(b_blks[ib]);
                    ib += 1;
                } else {
                    merged_blks.push(a_blks[ia]);
                    ia += 1;
                    ib += 1;
                }
            }
            merged_blks.extend_from_slice(&a_blks[ia..]);
            merged_blks.extend_from_slice(&b_blks[ib..]);
            vreg_blocks[a as usize].clear();
            vreg_blocks[a as usize].extend_from_slice(&merged_blks);
        }
        let (aw, ab) = ((a as usize) >> 6, 1u64 << ((a as usize) & 63));
        let (bw, bb) = ((b as usize) >> 6, 1u64 << ((b as usize) & 63));
        for bi in 0..n_blocks {
            let base = bi * n_words;
            if (live_in[base + bw] & bb) != 0 {
                live_in[base + aw] |= ab;
                live_in[base + bw] &= !bb;
            }
            if (live_out[base + bw] & bb) != 0 {
                live_out[base + aw] |= ab;
                live_out[base + bw] &= !bb;
            }
        }
        any = true;
    }
    any
}

/// Computes exact natural loop depths on `mf.blocks` via iterative RPO back-edge reachability.
fn compute_loop_depths(mf: &X64Func) -> Vec<u16> {
    let n = mf.blocks.len();
    let mut depths: Vec<u16> = mf.blocks.iter().map(|b| b.loop_depth).collect();
    if n == 0 || (n == 1 && mf.blocks[0].succs.is_empty()) || n > 4096 {
        return depths;
    }
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, blk) in mf.blocks.iter().enumerate() {
        for &s in &blk.succs {
            let si = s as usize;
            if si < n {
                preds[si].push(bi);
            }
        }
    }
    let mut visited = vec![false; n];
    let mut post = Vec::with_capacity(n);
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    visited[0] = true;
    while let Some((u, idx)) = stack.last_mut() {
        let cur = *u;
        if *idx < mf.blocks[cur].succs.len() {
            let v = mf.blocks[cur].succs[*idx] as usize;
            *idx += 1;
            if v < n && !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            post.push(cur);
            stack.pop();
        }
    }
    let mut rpo_idx = vec![usize::MAX; n];
    for (ri, &b) in post.iter().rev().enumerate() {
        rpo_idx[b] = ri;
    }

    let mut latches_by_hdr: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, blk) in mf.blocks.iter().enumerate() {
        if rpo_idx[bi] == usize::MAX {
            continue;
        }
        for &s in &blk.succs {
            let h = s as usize;
            if h < n && rpo_idx[h] != usize::MAX && rpo_idx[h] <= rpo_idx[bi] {
                latches_by_hdr[h].push(bi);
            }
        }
    }

    let mut computed = vec![0u16; n];
    let mut in_loop = vec![false; n];
    let mut wl = Vec::new();
    for (h, latches) in latches_by_hdr.iter().enumerate() {
        if latches.is_empty() {
            continue;
        }
        in_loop.fill(false);
        in_loop[h] = true;
        wl.clear();
        for &l in latches {
            if !in_loop[l] {
                in_loop[l] = true;
                wl.push(l);
            }
        }
        while let Some(u) = wl.pop() {
            for &p in &preds[u] {
                if rpo_idx[p] != usize::MAX && rpo_idx[p] >= rpo_idx[h] && !in_loop[p] {
                    in_loop[p] = true;
                    wl.push(p);
                }
            }
        }
        for bi in 0..n {
            if in_loop[bi] {
                computed[bi] = computed[bi].saturating_add(1);
            }
        }
    }
    for bi in 0..n {
        depths[bi] = depths[bi].max(computed[bi]);
    }
    depths
}

fn push_range_merged(segs: &mut Vec<(u32, u32)>, lo: u32, hi: u32) {
    if lo >= hi {
        return;
    }
    if let Some(last) = segs.last_mut()
        && last.1 >= lo
    {
        last.1 = last.1.max(hi);
    } else {
        segs.push((lo, hi));
    }
}

/// Allocates physical x86_64 registers for every virtual `X64Reg` in `mf`, enforces all x86_64 2-address
/// `tied_operand()` constraints, resolves all `ParCopy` groups (with cycle breaking), inserts spill reloads/stores
/// and rematerializations, and computes exact SysV AMD64 stack frame & `X64Unwind` metadata.
///
/// Returns `true` on success, or `false` if the function exceeds the 16 MiB stack frame cap (clean stencil fallback).
pub fn allocate(mf: &mut X64Func) -> bool {
    allocate_with_reserved(mf, 0, 0)
}

/// [`allocate`] with I-02 Context Register Pinning support:
/// - `reserved_gpr_mask`: hardware GPR bitmask (`1 << r`) excluded from register allocation & emergency temps.
/// - `pinned_save_gpr_mask`: subset of callee-saved GPRs (`r15`/`r14`) that MUST be saved/restored in the normal
///   prologue/epilogue + DWARF unwind (non-zero for `BoundaryRoot`, `0` for `PinnedCallee`!).
pub fn allocate_with_reserved(mf: &mut X64Func, reserved_gpr_mask: u16, pinned_save_gpr_mask: u16) -> bool {
    let n_vregs = mf.vreg_class.len();
    let n_blocks = mf.blocks.len();
    if n_blocks == 0 {
        return false;
    }

    // 1. Capture direct physical-register ABI hints (`Param`/`Call`/`Ret`) before `coalesce_parcopies`
    //    (transitive vreg<->vreg hint propagation runs after `crosses_call` so call-crossing vregs never poison
    //    non-call-crossing buddies with dead caller-saved `rdi`/`rax` hints!).
    for blk in &mf.blocks {
        for inst in &blk.insts {
            match inst {
                X64Inst::Mov { dst, src, .. } if dst.is_phys() != src.is_phys() => {
                    propagate_hint(&mut mf.vreg_hint, *dst, *src);
                }
                X64Inst::ParCopy(moves) => {
                    for m in moves {
                        if m.dst.is_phys() != m.src.is_phys() {
                            propagate_hint(&mut mf.vreg_hint, m.dst, m.src);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Pre-regalloc pressure-reducing sink + loop-exit pure-def sink + exact backward liveness + backedge Phi
    //    sinking + `ParCopy` coalescing!
    sink_pure_defs_to_first_use(mf);
    sink_loop_exit_pure_defs(mf);
    let mut ra_guard = RegallocScratchGuard::take();
    let n_words = n_vregs.div_ceil(64).max(1);
    compute_liveness_into(mf, n_vregs, n_words, &mut ra_guard.0);
    sink_backedge_phi_defs(mf, n_vregs, n_words, &ra_guard.0.live_out);
    if coalesce_parcopies(mf, n_vregs, n_words, &mut ra_guard.0.live_in, &mut ra_guard.0.live_out) {
        compute_liveness_into(mf, n_vregs, n_words, &mut ra_guard.0);
    }

    let RegallocScratch {
        live_in,
        live_out,
        blk_start,
        blk_end,
        iv_start,
        iv_end,
        iv_weight,
        call_clob,
        used_in_hot,
        max_use_loop_depth,
        forbidden_gpr,
        used_by_flag_consumer,
        vreg_ranges,
        fixed_gpr_ranges,
        fixed_xmm_ranges,
        def_count,
        vreg_has_use,
        remat_cand,
        remat_def,
        cur_end,
        active_in_blk,
        blk_segs,
        phys_gpr_segs,
        phys_xmm_segs,
        all_ranges,
        range_slice,
        buddy,
        crosses_call,
        alloc,
        gpr_ivs,
        xmm_ivs,
        ..
    } = &mut ra_guard.0;

    // 3. Number instructions globally.
    blk_start.clear();
    blk_start.resize(n_blocks, 0);
    blk_end.clear();
    blk_end.resize(n_blocks, 0);
    let mut cur_pos = 0u32;
    for (bi, blk) in mf.blocks.iter().enumerate() {
        blk_start[bi] = cur_pos;
        cur_pos += blk.insts.len() as u32;
        blk_end[bi] = cur_pos.max(blk_start[bi] + 1);
        cur_pos = blk_end[bi];
    }

    // 4. Build exact hole-aware live-range segments (`vreg_ranges`), per-physical-register fixed live ranges,
    //    exact CFG-aware `crosses_call`, `forbidden_gpr` masks, RFLAGS-safety flags, and remat candidates!
    let loop_depths = compute_loop_depths(mf);
    for (bi, blk) in mf.blocks.iter_mut().enumerate() {
        blk.loop_depth = blk.loop_depth.max(loop_depths[bi]);
    }
    iv_start.clear();
    iv_start.resize(n_vregs, u32::MAX);
    iv_end.clear();
    iv_end.resize(n_vregs, 0);
    iv_weight.clear();
    iv_weight.resize(n_vregs, 0.0f64);
    call_clob.clear();
    call_clob.resize(n_vregs, 0u16);
    used_in_hot.clear();
    used_in_hot.resize(n_vregs, false);
    max_use_loop_depth.clear();
    max_use_loop_depth.resize(n_vregs, 0u16);
    forbidden_gpr.clear();
    forbidden_gpr.resize(n_vregs, 0u16);
    used_by_flag_consumer.clear();
    used_by_flag_consumer.resize(n_vregs, false);
    for r in vreg_ranges.iter_mut() {
        r.clear();
    }
    vreg_ranges.resize_with(n_vregs, Vec::new);
    for r in fixed_gpr_ranges.iter_mut() {
        r.clear();
    }
    for r in fixed_xmm_ranges.iter_mut() {
        r.clear();
    }
    def_count.clear();
    def_count.resize(n_vregs, 0u32);
    vreg_has_use.clear();
    vreg_has_use.resize(n_vregs, false);
    remat_cand.clear();
    remat_cand.resize(n_vregs, None);
    cur_end.clear();
    cur_end.resize(n_vregs, u32::MAX);
    active_in_blk.clear();
    blk_segs.clear();
    phys_gpr_segs.clear();
    phys_xmm_segs.clear();

    for (bi, blk) in mf.blocks.iter().enumerate() {
        let base = bi * n_words;
        let b_lo = blk_start[bi];
        let b_hi = blk_end[bi];
        let is_cold_blk = blk.is_cold || matches!(blk.insts.last(), Some(X64Inst::Trap));
        let w_factor = if is_cold_blk {
            0.01
        } else {
            64.0f64.powi(loop_depths[bi].min(4) as i32)
        };

        // Forward pass: weights, def_count, remat candidates, fixed-reg forbidden masks, and flag-consumer uses.
        for inst in &blk.insts {
            match *inst {
                X64Inst::MovImm { dst, is64, val } if !dst.is_phys() => {
                    remat_cand[dst.index()] = Some(RematDef::MovImm { is64, val });
                }
                X64Inst::Lea { dst, mem: X64Mem::Slot { slot, disp } } if !dst.is_phys() => {
                    remat_cand[dst.index()] = Some(RematDef::LeaSlot { slot, disp });
                }
                X64Inst::Lea { dst, mem: X64Mem::StackParam { off } } if !dst.is_phys() => {
                    remat_cand[dst.index()] = Some(RematDef::LeaStackParam { off });
                }
                X64Inst::Lea { dst, mem: X64Mem::BaseDisp { base, disp } }
                    if !dst.is_phys()
                        && base.is_phys()
                        && (mf.pinned_entry_gpr_mask & (1u16 << base.phys_num())) != 0 =>
                {
                    remat_cand[dst.index()] = Some(RematDef::LeaBaseDisp { base: base.phys_num(), disp });
                }
                X64Inst::GlobalAddr { dst, kind }
                    if !dst.is_phys() && !matches!(kind, GlobalKind::ExtDataGot(_)) =>
                {
                    remat_cand[dst.index()] = Some(RematDef::GlobalAddr { kind });
                }
                X64Inst::TlsAddr { dst, tlv } if !dst.is_phys() => {
                    remat_cand[dst.index()] = Some(RematDef::TlsAddr { tlv });
                }
                X64Inst::VecConst { dst, all_ones } if !dst.is_phys() => {
                    remat_cand[dst.index()] = Some(RematDef::VecConst { all_ones });
                }
                X64Inst::VecConst128 { dst, lo, hi } if !dst.is_phys() => {
                    remat_cand[dst.index()] = Some(RematDef::VecConst128 { lo, hi });
                }
                X64Inst::DivMod { rhs, .. } | X64Inst::MulHi { rhs, .. } => {
                    if !rhs.is_phys() && rhs.is_valid() {
                        forbidden_gpr[rhs.index()] |= (1 << RAX) | (1 << RDX);
                    }
                }
                X64Inst::ShiftCl { dst, lhs, .. } => {
                    if !dst.is_phys() && dst.is_valid() {
                        forbidden_gpr[dst.index()] |= 1 << RCX;
                    }
                    if !lhs.is_phys() && lhs.is_valid() {
                        forbidden_gpr[lhs.index()] |= 1 << RCX;
                    }
                }
                X64Inst::AtomicCas { dst_ok, ptr, desired, .. } => {
                    for r in [dst_ok, ptr, desired] {
                        if !r.is_phys() && r.is_valid() {
                            forbidden_gpr[r.index()] |= 1 << RAX;
                        }
                    }
                }
                X64Inst::AtomicRmw { dst, op, ptr, val, .. } => {
                    if !matches!(op, AtomicRmwOp::Xchg | AtomicRmwOp::Add | AtomicRmwOp::Sub) {
                        for r in [dst, ptr, val] {
                            if !r.is_phys() && r.is_valid() {
                                forbidden_gpr[r.index()] |= 1 << RAX;
                            }
                        }
                    }
                }
                _ => {}
            }
            // Scratch-aware & `VecBinMem`-foldable XMM spill cost weighting:
            // - XMM operands of instructions that clobber `SCRATCH_XMM` (`rot12`/`rot7`, `VecBsl`, etc.) cannot use
            //   `xmm15` when spilled and force emergency victim save/restore (+2.5x weight!).
            // - Non-tied foldable `VecBin` operands fold into 1-insn `VecBinMem` when spilled (0.65x weight!).
            let inst_uses_sx = match *inst {
                X64Inst::VecBin { elem, op, .. } => X64Inst::vec_bin_always_uses_scratch_xmm(elem, op),
                _ => inst.scratch_use().1,
            };
            let foldable_xmm_op = match *inst {
                X64Inst::VecBin { elem, op, lhs, rhs, .. }
                    if lhs != rhs && can_fold_vec_bin_mem(mf.features, elem, op) =>
                {
                    rhs
                }
                X64Inst::VecBin { elem, op: VecBinOp::CmLtS, lhs, rhs, .. }
                    if lhs != rhs && can_fold_vec_bin_mem(mf.features, elem, VecBinOp::CmGtS) =>
                {
                    lhs
                }
                _ => X64Reg::INVALID,
            };
            for_each_vreg_use(inst, |v| {
                let i = v.index();
                vreg_has_use[i] = true;
                let use_mult = if mf.vreg_class[i] == X64RegClass::Xmm {
                    if inst_uses_sx {
                        3.5
                    } else if v == foldable_xmm_op {
                        0.65
                    } else {
                        1.25
                    }
                } else {
                    1.25
                };
                iv_weight[i] += use_mult * w_factor;
                if !is_cold_blk {
                    used_in_hot[i] = true;
                    if loop_depths[bi] > max_use_loop_depth[i] {
                        max_use_loop_depth[i] = loop_depths[bi];
                    }
                }
            });
            for_each_vreg_def(inst, |v| {
                let i = v.index();
                let def_mult = if mf.vreg_class[i] == X64RegClass::Xmm && inst_uses_sx { 3.0 } else { 1.0 };
                iv_weight[i] += def_mult * w_factor;
                def_count[i] = def_count[i].saturating_add(1);
            });
        }

        // Exact backward liveness walk over `bi` (virtual registers + physical register fixed ranges).
        for w in 0..n_words {
            let mut lout = live_out[base + w];
            while lout != 0 {
                let tz = lout.trailing_zeros() as usize;
                lout &= lout - 1;
                let v = (w << 6) + tz;
                if v < n_vregs && cur_end[v] == u32::MAX {
                    cur_end[v] = b_hi;
                    active_in_blk.push(v as u32);
                }
            }
        }

        let mut phys_gpr_end = [u32::MAX; 16];
        let mut phys_xmm_end = [u32::MAX; 16];
        let mut rflags_live = false;

        for (ii, inst) in blk.insts.iter().enumerate().rev() {
            let pos = b_lo + ii as u32;
            // Exact backward RFLAGS-liveness scan: any vreg read by ANY instruction inside a live-RFLAGS span
            // (including flag-preserving `Lea`/`Load`/`Store`/`Mov`/`Extend`/`ParCopy` between `Cmp` and `CMov`/`Jcc`)
            // MUST NOT rematerialize `MovImm(0)` (`xor r32, r32`), which would clobber RFLAGS right before the reader!
            let rflags_live_before = inst_reads_flags_x64(inst) || (rflags_live && inst_preserves_flags_x64(inst));
            if rflags_live_before {
                for_each_vreg_use(inst, |v| {
                    let vi = v.index();
                    if vi < n_vregs {
                        used_by_flag_consumer[vi] = true;
                    }
                });
            }
            rflags_live = rflags_live_before;

            // Landing pad liveness: any vreg live into `lpad` is live across this `Call`!
            if let X64Inst::Call { lpad: Some(lp), .. } = *inst {
                let lpi = lp as usize;
                if lpi < n_blocks {
                    let lp_base = lpi * n_words;
                    for w in 0..n_words {
                        let mut lp_in = live_in[lp_base + w];
                        while lp_in != 0 {
                            let tz = lp_in.trailing_zeros() as usize;
                            lp_in &= lp_in - 1;
                            let v = (w << 6) + tz;
                            if v < n_vregs {
                                // The unwinder restores the callee-saved registers and no others.
                                call_clob[v] |= match mf.vreg_class[v] {
                                    X64RegClass::Gpr => CALLER_SAVED_GPR_MASK,
                                    X64RegClass::Xmm => CALLER_SAVED_XMM_MASK,
                                };
                                if cur_end[v] == u32::MAX {
                                    cur_end[v] = pos + 1;
                                    active_in_blk.push(v as u32);
                                } else if cur_end[v] < pos + 1 {
                                    cur_end[v] = pos + 1;
                                }
                            }
                        }
                    }
                }
            }

            // Virtual defs end their backward live segment at `pos`.
            for_each_vreg_def(inst, |v| {
                let vi = v.index();
                if vi < n_vregs {
                    if cur_end[vi] != u32::MAX {
                        let e = cur_end[vi].max(pos + 1);
                        blk_segs.push((v.0, pos, e));
                        cur_end[vi] = u32::MAX;
                    } else {
                        blk_segs.push((v.0, pos, pos + 1));
                    }
                }
            });

            // Physical defs flush their fixed-reg range `[pos, end)`.
            for_each_phys_def(inst, |is_gpr, r| {
                let ri = r as usize;
                if is_gpr {
                    let e = if phys_gpr_end[ri] != u32::MAX { phys_gpr_end[ri].max(pos + 1) } else { pos + 1 };
                    phys_gpr_segs.push((r, pos, e));
                    phys_gpr_end[ri] = u32::MAX;
                } else {
                    let e = if phys_xmm_end[ri] != u32::MAX { phys_xmm_end[ri].max(pos + 1) } else { pos + 1 };
                    phys_xmm_segs.push((r, pos, e));
                    phys_xmm_end[ri] = u32::MAX;
                }
            });

            // Non-call clobbers (`MulHi`, `DivMod`, `AtomicCas`, `AtomicRmw`) occupy `[pos, pos + 1)`
            // so any vreg live across `pos` cannot live in the clobbered physical reg!
            if !inst.is_call_like() {
                let cg = inst.clobber_gpr_mask();
                if cg != 0 {
                    for r in 0..16u8 {
                        if (cg & (1 << r)) != 0 {
                            phys_gpr_segs.push((r, pos, pos + 1));
                        }
                    }
                }
            } else {
                // Every vreg still live before the call's results are defined lives across it.
                for &v in active_in_blk.iter() {
                    if cur_end[v as usize] != u32::MAX {
                        call_clob[v as usize] |= match mf.vreg_class[v as usize] {
                            X64RegClass::Gpr => inst.clobber_gpr_mask(),
                            X64RegClass::Xmm => inst.clobber_xmm_mask(),
                        };
                    }
                }
            }

            // Early-clobber protection on `AtomicRmw { dst, ptr, val }` and `AtomicCas { dst_ok, ptr, desired }`:
            // `ptr` and `val`/`desired` must stay alive through `pos + 1` so `dst`/`dst_ok` never aliases `ptr`!
            if matches!(inst, X64Inst::AtomicRmw { .. } | X64Inst::AtomicCas { .. }) {
                for_each_vreg_use(inst, |v| {
                    let vi = v.index();
                    if vi < n_vregs {
                        if cur_end[vi] == u32::MAX {
                            cur_end[vi] = pos + 1;
                            active_in_blk.push(v.0);
                        } else if cur_end[vi] < pos + 1 {
                            cur_end[vi] = pos + 1;
                        }
                    }
                });
            } else {
                for_each_vreg_use(inst, |v| {
                    let vi = v.index();
                    if vi < n_vregs && cur_end[vi] == u32::MAX {
                        cur_end[vi] = pos;
                        active_in_blk.push(v.0);
                    }
                });
            }

            // Physical uses start a backward fixed-reg range ending at `pos`.
            for_each_phys_use(inst, |is_gpr, r| {
                let ri = r as usize;
                if is_gpr {
                    if phys_gpr_end[ri] == u32::MAX {
                        phys_gpr_end[ri] = pos;
                    }
                } else if phys_xmm_end[ri] == u32::MAX {
                    phys_xmm_end[ri] = pos;
                }
            });
        }

        for &v in active_in_blk.iter() {
            let vi = v as usize;
            let e = cur_end[vi];
            if e != u32::MAX {
                cur_end[vi] = u32::MAX;
                if e > b_lo {
                    blk_segs.push((v, b_lo, e));
                } else if bi == 0 {
                    blk_segs.push((v, b_lo, b_lo + 1));
                }
            }
        }
        active_in_blk.clear();

        for r in 0..16u8 {
            if phys_gpr_end[r as usize] != u32::MAX {
                let e = phys_gpr_end[r as usize];
                if e > b_lo {
                    phys_gpr_segs.push((r, b_lo, e));
                }
            }
            if phys_xmm_end[r as usize] != u32::MAX {
                let e = phys_xmm_end[r as usize];
                if e > b_lo {
                    phys_xmm_segs.push((r, b_lo, e));
                }
            }
        }

        for (v, lo, hi) in blk_segs.drain(..).rev() {
            push_range_merged(&mut vreg_ranges[v as usize], lo, hi);
        }
        for (r, lo, hi) in phys_gpr_segs.drain(..).rev() {
            push_range_merged(&mut fixed_gpr_ranges[r as usize], lo, hi);
        }
        for (r, lo, hi) in phys_xmm_segs.drain(..).rev() {
            push_range_merged(&mut fixed_xmm_ranges[r as usize], lo, hi);
        }
    }

    // Flatten virtual live-range segments into one cache-friendly array `all_ranges`.
    all_ranges.clear();
    range_slice.clear();
    range_slice.resize(n_vregs, (0, 0));
    for (v, segs) in vreg_ranges.iter().enumerate() {
        if segs.is_empty() {
            continue;
        }
        let off = all_ranges.len() as u32;
        all_ranges.extend_from_slice(segs);
        range_slice[v] = (off, segs.len() as u32);
        iv_start[v] = segs[0].0;
        iv_end[v] = segs[segs.len() - 1].1;
    }

    // Finalize rematerialization candidates (single-def, non-entry-live GPRs + XMM `VecConst`; protect `MovImm(0)` from RFLAGS consumers!).
    remat_def.clear();
    remat_def.resize(n_vregs, None);
    let raw_weight = iv_weight.clone();
    for v in 0..n_vregs {
        let live_in_entry = (live_in[v >> 6] & (1u64 << (v & 63))) != 0;
        if def_count[v] == 1
            && !live_in_entry
            && let Some(rd) = remat_cand[v]
            && (mf.vreg_class[v] == X64RegClass::Gpr
                || (mf.vreg_class[v] == X64RegClass::Xmm
                    && matches!(rd, RematDef::VecConst { .. } | RematDef::VecConst128 { .. })))
        {
            if remat_clobbers_flags(rd) && used_by_flag_consumer[v] {
                continue;
            }
            remat_def[v] = Some(rd);
            let use_d = max_use_loop_depth[v];
            let cap = if use_d >= 1 && !remat_clobbers_flags(rd) {
                // Keep loop-invariant constants (especially 10-byte `movabs` 64-bit hash/SWAR constants) in a
                // register across inner loops instead of letting depth-0 temps evict them, while still yielding
                // to real same-depth loop variables (`>= 12.5 * 10^(d-1)`)!
                let scale = 64.0f64.powi((use_d.min(4) - 1) as i32);
                match rd {
                    RematDef::MovImm { is64, val } if !is_small_imm32(val, is64) => 10.0 * scale,
                    RematDef::VecConst128 { .. } => 6.0 * scale,
                    RematDef::LeaSlot { .. }
                    | RematDef::LeaStackParam { .. }
                    | RematDef::LeaBaseDisp { .. }
                    | RematDef::GlobalAddr { .. }
                    | RematDef::TlsAddr { .. } => {
                        5.0 * scale
                    }
                    RematDef::VecConst { .. } => 2.0 * scale,
                    RematDef::MovImm { .. } => 4.0 * scale,
                }
            } else {
                match rd {
                    _ if remat_clobbers_flags(rd) => 0.5,
                    RematDef::VecConst { .. } => 0.5,
                    RematDef::VecConst128 { .. } => 2.0,
                    RematDef::MovImm { is64, val } if is_small_imm32(val, is64) => 1.0,
                    RematDef::LeaSlot { .. }
                    | RematDef::LeaStackParam { .. }
                    | RematDef::LeaBaseDisp { .. }
                    | RematDef::GlobalAddr { .. }
                    | RematDef::TlsAddr { .. } => 1.5,
                    // 10-byte `movabs` 64-bit constants (e.g. `FxHash` `0x517cc1b727220a95`) are expensive to re-emit.
                    RematDef::MovImm { .. } => 4.0,
                }
            };
            iv_weight[v] = iv_weight[v].min(cap);
        }
    }

    // Collect dual-candidate coalescing buddies (`Mov`, `ParCopy`, 2-address `tied_operand()`, AND commutative/CMov
    // `secondary_buddy()` so when `lhs`/`fval` stays live, `dst` coalesces onto dying `rhs`/`tval` with zero copies!).
    buddy.clear();
    buddy.resize(n_vregs, [u32::MAX; 2]);
    let mut set_buddy = |a: X64Reg, b: X64Reg| {
        if !a.is_phys() && !b.is_phys() && a.is_valid() && b.is_valid() && a != b {
            let (ai, bi) = (a.index(), b.index());
            if buddy[ai][0] == u32::MAX {
                buddy[ai][0] = b.0;
            } else if buddy[ai][0] != b.0 && buddy[ai][1] == u32::MAX {
                buddy[ai][1] = b.0;
            }
            if buddy[bi][0] == u32::MAX {
                buddy[bi][0] = a.0;
            } else if buddy[bi][0] != a.0 && buddy[bi][1] == u32::MAX {
                buddy[bi][1] = a.0;
            }
        }
    };
    for blk in &mf.blocks {
        for inst in &blk.insts {
            match inst {
                X64Inst::Mov { dst, src, .. } => set_buddy(*dst, *src),
                X64Inst::ParCopy(moves) => {
                    for m in moves {
                        set_buddy(m.dst, m.src);
                    }
                }
                _ => {
                    if let Some((dst, tied)) = inst.tied_operand() {
                        set_buddy(dst, tied);
                    }
                    if let Some((dst, alt)) = inst.secondary_buddy() {
                        set_buddy(dst, alt);
                    }
                }
            }
        }
    }

    // Clear dead caller-saved ABI hints on call-crossing intervals, then propagate ONLY surviving usable hints
    // across `Mov`/`ParCopy`/2-address tied edges (so call-crossing params in `rbx/r12..r15` coalesce cleanly!).
    for v in 0..n_vregs {
        let h = mf.vreg_hint[v];
        if h < 16 && call_clob[v] & 1 << h != 0 {
            mf.vreg_hint[v] = u8::MAX;
        }
    }
    crosses_call.clear();
    crosses_call.extend((0..n_vregs).map(|v| none_survives(mf.vreg_class[v], call_clob[v])));
    for _ in 0..3 {
        for blk in &mf.blocks {
            for inst in &blk.insts {
                match inst {
                    X64Inst::Mov { dst, src, .. }
                        if !dst.is_phys()
                            && !src.is_phys()
                            && dst.is_valid()
                            && src.is_valid()
                            && !crosses_call[dst.index()]
                            && !crosses_call[src.index()] =>
                    {
                        propagate_hint(&mut mf.vreg_hint, *dst, *src);
                    }
                    X64Inst::ParCopy(moves) => {
                        for m in moves {
                            if !m.dst.is_phys()
                                && !m.src.is_phys()
                                && m.dst.is_valid()
                                && m.src.is_valid()
                                && !crosses_call[m.dst.index()]
                                && !crosses_call[m.src.index()]
                            {
                                propagate_hint(&mut mf.vreg_hint, m.dst, m.src);
                            }
                        }
                    }
                    _ => {
                        if let Some((dst, tied)) = inst.tied_operand()
                            && !dst.is_phys()
                            && !tied.is_phys()
                            && dst.is_valid()
                            && tied.is_valid()
                            && !crosses_call[dst.index()]
                            && !crosses_call[tied.index()]
                        {
                            propagate_hint(&mut mf.vreg_hint, dst, tied);
                        }
                    }
                }
            }
        }
    }

    alloc.clear();
    alloc.resize(n_vregs, None);
    gpr_ivs.clear();
    xmm_ivs.clear();
    for v in 0..n_vregs {
        if iv_start[v] == u32::MAX {
            continue;
        }
        // Drop dead unused pure constants/addresses/moves completely (e.g. `Inst::Const` folded into `CmpImm`)!
        if !vreg_has_use[v] && def_count[v] == 1 {
            if let Some(rd) = remat_cand[v] {
                alloc[v] = Some(Loc::Remat(rd));
                continue;
            }
        }
        let s = iv_start[v];
        let e = iv_end[v];
        let xcall = crosses_call[v];
        // Eagerly rematerialize zero-cost `MovImm(0)` (when safe from RFLAGS consumers), cold-only call-crossing
        // remats (0 hot insns & 0 callee-save traffic!), and single-use depth-0 small call-crossing remats
        // (never eagerly rematerializing 10-byte `movabs` or loop-used constants!).
        if let Some(rd) = remat_def[v] {
            let is_movabs = matches!(rd, RematDef::MovImm { is64, val } if !is_small_imm32(val, is64));
            if remat_clobbers_flags(rd)
                || (xcall && !used_in_hot[v])
                || (xcall && max_use_loop_depth[v] == 0 && !is_movabs && raw_weight[v] <= 2.5)
            {
                alloc[v] = Some(Loc::Remat(rd));
                continue;
            }
        }
        let weight = if remat_def[v].is_some() {
            iv_weight[v]
        } else {
            let span = e.saturating_sub(s).max(1) as f64;
            let base = iv_weight[v] / (4.0 + 0.25 * span);
            if used_in_hot[v] { base } else { base * 0.15 }
        };
        let (range_off, range_len) = range_slice[v];
        let is_movabs_remat = matches!(
            remat_def[v],
            Some(RematDef::MovImm { is64, val }) if !is_small_imm32(val, is64)
        );
        // Pin high-reuse 10-byte `movabs` constants (>= 4 loop uses, e.g. `blake3::hash4` 32x mask) against
        // blind eviction by low-weight temps; if still evicted by density weight, `remat_def[v]` still remats!
        let pin_hot_movabs = is_movabs_remat
            && max_use_loop_depth[v] >= 1
            && raw_weight[v] >= 4.0 * 64.0f64.powi(max_use_loop_depth[v].min(4) as i32);
        let iv = Interval {
            vreg: v as u32,
            class: mf.vreg_class[v],
            start: s,
            end: e,
            range_off,
            range_len,
            weight,
            crosses_call: xcall,
            used_in_hot: used_in_hot[v],
            is_remat: remat_def[v].is_some() && !pin_hot_movabs,
            // Only 10-byte loop-invariant `movabs` constants in non-frameless functions justify dirtying a fresh
            // callee-saved GPR (`push`/`pop` stack ops); small constants reuse free caller/already-dirty regs only!
            in_loop: max_use_loop_depth[v] >= 1 && is_movabs_remat && (mf.has_calls || mf.uses_fp),
            hint: mf.vreg_hint[v],
            forbidden_mask: call_clob[v] | if mf.vreg_class[v] == X64RegClass::Gpr { forbidden_gpr[v] } else { 0 },
        };
        if iv.class == X64RegClass::Gpr {
            gpr_ivs.push(iv);
        } else {
            xmm_ivs.push(iv);
        }
    }

    // 5. Run hole-aware Linear-Scan allocation on GPR (13 regs: 8 caller + 5 callee) and XMM (15 caller regs).
    let mut spill_bytes: Vec<(u32, u32)> = Vec::new();
    let mut used_callee_gpr = 0u16; // bits 0..=4 -> [RBX, R12, R13, R14, R15]
    if pinned_save_gpr_mask != 0 {
        for &r in CALLEE_GPRS {
            if (pinned_save_gpr_mask & (1u16 << r)) != 0
                && let Some(bit) = callee_saved_bit(r)
            {
                used_callee_gpr |= 1u16 << bit;
            }
        }
    }
    let mut caller_buf = [0u8; 8];
    let mut caller_len = 0usize;
    for &r in CALLER_GPRS {
        if (reserved_gpr_mask & (1u16 << r)) == 0 {
            caller_buf[caller_len] = r;
            caller_len += 1;
        }
    }
    let mut callee_buf = [0u8; 5];
    let mut callee_len = 0usize;
    for &r in CALLEE_GPRS {
        if (reserved_gpr_mask & (1u16 << r)) == 0 {
            callee_buf[callee_len] = r;
            callee_len += 1;
        }
    }
    if reserved_gpr_mask != 0 {
        for iv in gpr_ivs.iter_mut() {
            if iv.hint < 16 && (reserved_gpr_mask & (1u16 << iv.hint)) != 0 {
                iv.hint = u8::MAX;
            }
            iv.forbidden_mask |= reserved_gpr_mask;
        }
    }

    linear_scan_bank(
        gpr_ivs,
        all_ranges,
        fixed_gpr_ranges,
        &caller_buf[..caller_len],
        &callee_buf[..callee_len],
        buddy,
        alloc,
        &mut spill_bytes,
        &mut used_callee_gpr,
        true,
    );
    linear_scan_bank(
        xmm_ivs,
        all_ranges,
        fixed_xmm_ranges,
        &ALLOC_XMMS,
        &[],
        buddy,
        alloc,
        &mut spill_bytes,
        &mut used_callee_gpr,
        false,
    );

    // 6. Compute stack offsets for `out_args`, local `slots`, and hole-reused spill slots!
    let mut cur_off = mf.out_args.next_multiple_of(8);
    let mut slot_offs = vec![0u32; mf.slots.len()];
    for (si, &(size, align, dead)) in mf.slots.iter().enumerate() {
        if dead || size == 0 {
            continue;
        }
        let a = align.max(1);
        cur_off = cur_off.next_multiple_of(a);
        slot_offs[si] = cur_off;
        cur_off += size;
    }

    // Hole-aware spill slot reuse: disjoint spilled intervals share the exact same `[rsp + off]` slot!
    spill_bytes.sort_unstable_by_key(|&(v, _)| (iv_start[v as usize], iv_end[v as usize], v));
    let mut spill_slots_8: Vec<(i32, u32, Vec<(u32, u32)>)> = Vec::new();
    let mut spill_slots_16: Vec<(i32, u32, Vec<(u32, u32)>)> = Vec::new();
    for (v, sz) in spill_bytes {
        if let Some(rd) = remat_def[v as usize] {
            alloc[v as usize] = Some(Loc::Remat(rd));
            continue;
        }
        let vi = v as usize;
        let s = iv_start[vi];
        let e = iv_end[vi];
        let (roff, rlen) = range_slice[vi];
        let v_ranges = &all_ranges[roff as usize..(roff + rlen) as usize];
        let pool = if sz <= 8 { &mut spill_slots_8 } else { &mut spill_slots_16 };
        let reusable = pool.iter_mut().find(|(_, max_end, members)| {
            if *max_end <= s {
                return true;
            }
            if rlen == 0 {
                return false;
            }
            members.iter().all(|&(moff, mlen)| {
                let m_ranges = &all_ranges[moff as usize..(moff + mlen) as usize];
                !ranges_overlap(m_ranges, v_ranges)
            })
        });
        if let Some((off, max_end, members)) = reusable {
            *max_end = (*max_end).max(e);
            if rlen > 0 {
                members.push((roff, rlen));
            }
            alloc[vi] = Some(Loc::Spill(*off));
        } else {
            let a = sz.max(8);
            cur_off = cur_off.next_multiple_of(a);
            let off = cur_off as i32;
            cur_off += sz;
            let mut members = Vec::with_capacity(4);
            if rlen > 0 {
                members.push((roff, rlen));
            }
            pool.push((off, e, members));
            alloc[vi] = Some(Loc::Spill(off));
        }
    }

    // Identify caller-saved GPRs and XMMs that are completely unused anywhere in the function so `take_temp` /
    // `emit_loc_move` can borrow them directly with ZERO stack spill and ZERO emergency stack frame!
    let mut ever_used_gpr: u16 = (1 << RSP)
        | (1 << RBP)
        | (1 << SCRATCH_GPR)
        | reserved_gpr_mask
        | mf.pinned_entry_gpr_mask
        | CALLEE_SAVED_GPR_MASK;
    let mut ever_used_xmm: u16 = 1 << SCRATCH_XMM;
    for blk in &mf.blocks {
        for inst in &blk.insts {
            for_each_phys_use(inst, |is_gpr, r| {
                if is_gpr {
                    ever_used_gpr |= 1u16 << r;
                } else {
                    ever_used_xmm |= 1u16 << r;
                }
            });
            for_each_phys_def(inst, |is_gpr, r| {
                if is_gpr {
                    ever_used_gpr |= 1u16 << r;
                } else {
                    ever_used_xmm |= 1u16 << r;
                }
            });
        }
    }
    for (v, loc) in alloc.iter().enumerate() {
        if let Some(Loc::Reg(r)) = *loc {
            match mf.vreg_class[v] {
                X64RegClass::Gpr => ever_used_gpr |= 1u16 << r,
                X64RegClass::Xmm => ever_used_xmm |= 1u16 << r,
            }
        }
    }

    // Reserve lazy emergency save-slot offsets (allocated into `cur_off` ONLY if any instruction needs them!).
    let emer_gpr_base = cur_off.next_multiple_of(8);
    let emer_xmm_base = (emer_gpr_base + 24).next_multiple_of(16);
    let mut borrowable_gpr: u16 = 0;
    for &r in CALLER_GPRS {
        borrowable_gpr |= 1u16 << r;
    }
    for (bit, &r) in CALLEE_GPRS.iter().enumerate() {
        if (used_callee_gpr & (1u16 << bit)) != 0 {
            borrowable_gpr |= 1u16 << r;
        }
    }
    borrowable_gpr &=
        !((1u16 << RSP) | (1u16 << RBP) | (1u16 << SCRATCH_GPR) | reserved_gpr_mask | mf.pinned_entry_gpr_mask);
    let borrowable_xmm: u16 = ((1u16 << 15) - 1) & !(1u16 << SCRATCH_XMM);
    let mut emer_state = EmerState {
        gpr_base: emer_gpr_base as i32,
        xmm_base: emer_xmm_base as i32,
        max_gpr: 0,
        max_xmm: 0,
        reserved_gpr: reserved_gpr_mask,
        free_temp_gpr: !ever_used_gpr,
        free_temp_xmm: !ever_used_xmm,
    };

    // 7. Rewrite every instruction: virtual -> physical regs, 2-address lowering, `ParCopy` resolution, spills!
    //    Track exact per-instruction dead physical GPR/XMM masks so `take_temp` / `emit_loc_move` borrow dead
    //    registers at that program point with ZERO emergency stack save/restore traffic!
    let (phys_out_gpr, phys_out_xmm) = compute_fixed_phys_live_out(mf);
    let features = mf.features;
    let mut free_gpr_at: Vec<u16> = Vec::new();
    let mut free_xmm_at: Vec<u16> = Vec::new();
    for (bi, blk) in mf.blocks.iter_mut().enumerate() {
        let old = std::mem::take(&mut blk.insts);
        let mut exit_gpr = phys_out_gpr[bi];
        let mut exit_xmm = phys_out_xmm[bi];
        let row = &live_out[bi * n_words..(bi + 1) * n_words];
        for (wi, &word) in row.iter().enumerate() {
            let mut w = word;
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                let v = wi * 64 + b;
                if v < n_vregs
                    && let Some(Loc::Reg(p)) = alloc[v]
                {
                    if mf.vreg_class[v] == X64RegClass::Gpr {
                        exit_gpr |= 1u16 << p;
                    } else {
                        exit_xmm |= 1u16 << p;
                    }
                }
                w &= w - 1;
            }
        }
        free_gpr_at.clear();
        free_gpr_at.resize(old.len(), !ever_used_gpr);
        free_xmm_at.clear();
        free_xmm_at.resize(old.len(), !ever_used_xmm);
        let mut cur_gpr = exit_gpr;
        let mut cur_xmm = exit_xmm;
        for ii in (0..old.len()).rev() {
            let after_gpr = cur_gpr;
            let after_xmm = cur_xmm;
            let (ug, dg, ux, dx) = inst_alloc_phys_rw(&old[ii], alloc, &mf.vreg_class);
            cur_gpr = (cur_gpr & !dg) | ug;
            cur_xmm = (cur_xmm & !dx) | ux;
            free_gpr_at[ii] = (borrowable_gpr & !(after_gpr | cur_gpr | dg)) | (!ever_used_gpr);
            free_xmm_at[ii] = (borrowable_xmm & !(after_xmm | cur_xmm | dx)) | (!ever_used_xmm);
        }
        let mut new_insts = Vec::with_capacity(old.len() + 4);
        for (ii, inst) in old.into_iter().enumerate() {
            emer_state.free_temp_gpr = free_gpr_at[ii];
            emer_state.free_temp_xmm = free_xmm_at[ii];
            rewrite_inst(inst, alloc, &mf.vreg_class, features, &mut emer_state, &mut new_insts);
        }
        blk.insts = new_insts;
    }

    if emer_state.max_xmm > 0 {
        cur_off = emer_xmm_base + emer_state.max_xmm * 16;
    } else if emer_state.max_gpr > 0 {
        cur_off = emer_gpr_base + emer_state.max_gpr * 8;
    }

    // 7b. Promote `U64` GPR and `V128` XMM spill slots inside compact call-free hot loop cycles into dead
    //     borrowable registers (live-range splitting across cold/nested high-pressure branches or calls!).
    if cur_off > 0 && borrowable_gpr != 0 {
        promote_hot_loop_spills(mf, borrowable_gpr);
    }
    if cur_off > 0 {
        promote_hot_loop_xmm_spills(mf);
    }

    // 8. Finalize SysV AMD64 stack frame layout (`rsp % 16 == 0` at every `call` and for every 16B spill/slot!).
    //    Leaf functions with no calls & no `uses_fp` stay frameless (skipping `push rbp; mov rbp, rsp` even when
    //    pushing callee-saved GPRs, and skipping `sub rsp, 8` when `local_bytes == 0`!).
    let local_bytes = cur_off;
    let is_frameless = !mf.has_calls && !mf.uses_fp;
    let has_fp = !is_frameless;
    let n_saved = used_callee_gpr.count_ones();
    let frame_bytes = if is_frameless {
        if local_bytes == 0 {
            0
        } else if (n_saved & 1) == 0 {
            // Entry `rsp % 16 == 8`; even pushes -> `rsp % 16 == 8`; pad to `8 (mod 16)` so `rsp % 16 == 0`!
            ((local_bytes.max(8) + 7) & !15) + 8
        } else {
            // Odd pushes already align `rsp % 16 == 0`!
            local_bytes.next_multiple_of(16)
        }
    } else {
        // Entry `rsp % 16 == 8` -> `push rbp` (`%16 == 0`) -> `n_saved` pushes -> `sub rsp, frame_bytes`.
        // Need `(n_saved * 8 + frame_bytes) % 16 == 0`!
        if (n_saved & 1) == 0 {
            local_bytes.next_multiple_of(16)
        } else if local_bytes == 0 {
            8
        } else {
            ((local_bytes + 7) & !15) + 8
        }
    };

    if frame_bytes > (16 << 20) {
        return false;
    }

    mf.slot_offs = slot_offs;
    mf.local_bytes = local_bytes;
    mf.frame_bytes = frame_bytes;
    mf.saved_gpr_mask = used_callee_gpr;
    mf.has_fp = has_fp;
    mf.frameless = is_frameless;
    true
}

fn propagate_hint(hints: &mut [u8], a: X64Reg, b: X64Reg) {
    if !a.is_valid() || !b.is_valid() {
        return;
    }
    if a.is_phys() && !b.is_phys() {
        let bi = b.index();
        if bi < hints.len() && hints[bi] == u8::MAX {
            hints[bi] = a.phys_num();
        }
    } else if b.is_phys() && !a.is_phys() {
        let ai = a.index();
        if ai < hints.len() && hints[ai] == u8::MAX {
            hints[ai] = b.phys_num();
        }
    } else if !a.is_phys() && !b.is_phys() {
        let (ai, bi) = (a.index(), b.index());
        if ai < hints.len() && bi < hints.len() {
            if hints[ai] != u8::MAX && hints[bi] == u8::MAX {
                hints[bi] = hints[ai];
            } else if hints[bi] != u8::MAX && hints[ai] == u8::MAX {
                hints[ai] = hints[bi];
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn linear_scan_bank(
    ivs: &mut [Interval],
    all_ranges: &[(u32, u32)],
    fixed_ranges: &[Vec<(u32, u32)>; 16],
    caller_regs: &[u8],
    callee_regs: &[u8],
    buddy: &[[u32; 2]],
    alloc: &mut [Option<Loc>],
    spill_bytes: &mut Vec<(u32, u32)>,
    used_callee_gpr: &mut u16,
    is_gpr: bool,
) {
    // Sort hinted intervals before unhinted intervals at the same `start` so entry `Param`s claim their exact
    // SysV ABI registers (`rdi/rsi/rdx/rcx/r8/r9` / `xmm0..7`) first before unhinted temporaries!
    ivs.sort_unstable_by_key(|iv| (iv.start, iv.hint == u8::MAX, iv.end, iv.vreg));
    let mut active: Vec<ActiveEntry> = Vec::with_capacity(64);

    let mark_callee = |r: u8, used_gpr: &mut u16| {
        if is_gpr
            && let Some(bit) = callee_saved_bit(r)
        {
            *used_gpr |= 1u16 << bit;
        }
    };
    let is_fresh_callee = |r: u8, used_gpr: u16| -> bool {
        if is_gpr
            && let Some(bit) = callee_saved_bit(r)
        {
            (used_gpr & (1u16 << bit)) == 0
        } else {
            false
        }
    };

    for iv_idx in 0..ivs.len() {
        let iv = &ivs[iv_idx];
        // Expire intervals whose `end <= iv.start`.
        let mut keep = 0;
        for i in 0..active.len() {
            if active[i].end > iv.start {
                active[keep] = active[i];
                keep += 1;
            }
        }
        active.truncate(keep);

        // SysV AMD64: all 16 XMMs are caller-saved, so any XMM interval crossing a call MUST spill (16 bytes)!
        if !is_gpr && iv.crosses_call {
            spill_bytes.push((iv.vreg, 16));
            continue;
        }

        let iv_ranges = &all_ranges[iv.range_off as usize..(iv.range_off + iv.range_len) as usize];

        // Exact hole-aware interference bitmask: combine active virtual intervals, fixed physical register ranges,
        // and instruction-level forbidden registers (`RCX` on `ShiftCl`, `RAX`/`RDX` on `DivMod`/`MulHi`, etc.)!
        let mut fixed_blocked = iv.forbidden_mask;
        for &r in caller_regs.iter().chain(callee_regs.iter()) {
            let fr = &fixed_ranges[r as usize];
            if !fr.is_empty() && ranges_overlap(fr, iv_ranges) {
                fixed_blocked |= 1u16 << r;
            }
        }
        let mut blocked = fixed_blocked;
        for a in &active {
            if (blocked & (1u16 << a.reg)) != 0 {
                continue;
            }
            let overlaps = if a.range_len == 1 && iv.range_len == 1 {
                true
            } else {
                let a_ranges = &all_ranges[a.range_off as usize..(a.range_off + a.range_len) as usize];
                ranges_overlap(a_ranges, iv_ranges)
            };
            if overlaps {
                blocked |= 1u16 << a.reg;
            }
        }

        let reg_allowed = |r: u8| -> bool {
            if (fixed_blocked & (1u16 << r)) != 0 {
                return false;
            }
            if iv.crosses_call {
                callee_regs.contains(&r)
            } else {
                caller_regs.contains(&r) || callee_regs.contains(&r)
            }
        };

        // Cold-only intervals AND depth-0 rematerializable constants may reuse ALREADY-dirty callee-saved regs
        // for free, but NEVER dirty a fresh callee-saved reg (`push`/`pop` adds stack memory ops on every entry!).
        let allow_fresh_callee = iv.used_in_hot && (!iv.is_remat || iv.in_loop);

        // 1. Try preferred hint register or either coalescing/2-address buddy (primary `lhs`/`fval`, then secondary
        //    commutative `rhs`/`tval`) if free & allowed (without dirtying a fresh callee-saved reg unnecessarily).
        let mut chosen: Option<u8> = None;
        let bpair = buddy[iv.vreg as usize];
        let mut prefs = [iv.hint, u8::MAX, u8::MAX];
        if bpair[0] != u32::MAX
            && let Some(Loc::Reg(r)) = alloc[bpair[0] as usize]
        {
            prefs[1] = r;
        }
        if bpair[1] != u32::MAX
            && let Some(Loc::Reg(r)) = alloc[bpair[1] as usize]
        {
            prefs[2] = r;
        }
        for pref in prefs {
            if pref != u8::MAX && reg_allowed(pref) && (blocked & (1u16 << pref)) == 0 {
                let dirty_fresh_callee =
                    (!iv.crosses_call || !allow_fresh_callee) && is_fresh_callee(pref, *used_callee_gpr);
                if !dirty_fresh_callee {
                    chosen = Some(pref);
                    break;
                }
            }
        }
        // 2. Try ALL free caller-saved regs first (avoiding registers hinted by upcoming overlapping `Call`-arg /
        //    `Ret` intervals before falling back to any free caller-saved reg, preserving scarce callee-saved regs!).
        if chosen.is_none() && !iv.crosses_call {
            let mut future_hints = 0u16;
            let look_hi = (iv_idx + 17).min(ivs.len());
            for fut in &ivs[iv_idx + 1..look_hi] {
                if fut.start >= iv.end {
                    break;
                }
                if !fut.crosses_call && fut.hint < 16 {
                    future_hints |= 1u16 << fut.hint;
                }
            }
            if future_hints != 0 {
                for &r in caller_regs {
                    if (blocked & (1u16 << r)) == 0 && (future_hints & (1u16 << r)) == 0 {
                        chosen = Some(r);
                        break;
                    }
                }
            }
            if chosen.is_none() {
                for &r in caller_regs {
                    if (blocked & (1u16 << r)) == 0 {
                        chosen = Some(r);
                        break;
                    }
                }
            }
        }
        // 3. Try free callee-saved regs (cold-only / depth-0 remat intervals reuse already-dirty callee-saved regs only).
        if chosen.is_none() {
            for &r in callee_regs {
                if (blocked & (1u16 << r)) == 0 && (allow_fresh_callee || !is_fresh_callee(r, *used_callee_gpr)) {
                    chosen = Some(r);
                    break;
                }
            }
        }

        if let Some(r) = chosen {
            alloc[iv.vreg as usize] = Some(Loc::Reg(r));
            mark_callee(r, used_callee_gpr);
            active.push(ActiveEntry {
                end: iv.end,
                range_off: iv.range_off,
                range_len: iv.range_len,
                reg: r,
                vreg: iv.vreg,
                weight: iv.weight,
                class: iv.class,
                is_remat: iv.is_remat,
            });
        } else {
            // Hole-aware eviction heuristic: keep `remat_def` priority strictly below real non-remat variables so
            // constants NEVER evict real values to stack (`sp_mem`!) and real values always reclaim constant regs!
            let mut sum_w = [0.0f64; 16];
            let mut max_end = [0u32; 16];
            let mut cnt = [0u32; 16];
            let mut has_non_remat = [false; 16];
            for a in &active {
                if !reg_allowed(a.reg) {
                    continue;
                }
                let overlaps = if a.range_len == 1 && iv.range_len == 1 {
                    true
                } else {
                    let a_ranges = &all_ranges[a.range_off as usize..(a.range_off + a.range_len) as usize];
                    ranges_overlap(a_ranges, iv_ranges)
                };
                if overlaps {
                    let ri = a.reg as usize;
                    sum_w[ri] += a.weight;
                    max_end[ri] = max_end[ri].max(a.end);
                    cnt[ri] += 1;
                    if !a.is_remat {
                        has_non_remat[ri] = true;
                    }
                }
            }

            let mut best_reg: Option<u8> = None;
            let mut best_is_non_remat = true;
            let mut best_weight = f64::INFINITY;
            let mut best_end = 0u32;
            let consider = |r: u8,
                            best_reg: &mut Option<u8>,
                            best_is_non_remat: &mut bool,
                            best_weight: &mut f64,
                            best_end: &mut u32| {
                let ri = r as usize;
                if cnt[ri] == 0 {
                    return;
                }
                let nr = has_non_remat[ri];
                if iv.is_remat && nr {
                    return;
                }
                let w = sum_w[ri];
                let e = max_end[ri];
                let better = if !iv.is_remat && nr != *best_is_non_remat {
                    !nr
                } else {
                    w < *best_weight || (w == *best_weight && e > *best_end)
                };
                if better {
                    *best_is_non_remat = nr;
                    *best_weight = w;
                    *best_end = e;
                    *best_reg = Some(r);
                }
            };
            if !iv.crosses_call {
                for &r in caller_regs {
                    if (fixed_blocked & (1u16 << r)) == 0 {
                        consider(r, &mut best_reg, &mut best_is_non_remat, &mut best_weight, &mut best_end);
                    }
                }
            }
            for &r in callee_regs {
                if (fixed_blocked & (1u16 << r)) == 0 {
                    consider(r, &mut best_reg, &mut best_is_non_remat, &mut best_weight, &mut best_end);
                }
            }

            let should_evict = best_reg.is_some()
                && ((!iv.is_remat && !best_is_non_remat)
                    || best_weight < iv.weight
                    || (best_weight == iv.weight && best_end > iv.end));
            if should_evict {
                let r = best_reg.unwrap();
                let mut keep = 0;
                for i in 0..active.len() {
                    let a = active[i];
                    let evict_this = a.reg == r
                        && if a.range_len == 1 && iv.range_len == 1 {
                            true
                        } else {
                            let a_ranges = &all_ranges[a.range_off as usize..(a.range_off + a.range_len) as usize];
                            ranges_overlap(a_ranges, iv_ranges)
                        };
                    if evict_this {
                        let sz = if a.class == X64RegClass::Xmm { 16 } else { 8 };
                        spill_bytes.push((a.vreg, sz));
                    } else {
                        active[keep] = a;
                        keep += 1;
                    }
                }
                active.truncate(keep);
                alloc[iv.vreg as usize] = Some(Loc::Reg(r));
                mark_callee(r, used_callee_gpr);
                active.push(ActiveEntry {
                    end: iv.end,
                    range_off: iv.range_off,
                    range_len: iv.range_len,
                    reg: r,
                    vreg: iv.vreg,
                    weight: iv.weight,
                    class: iv.class,
                    is_remat: iv.is_remat,
                });
            } else {
                let sz = if iv.class == X64RegClass::Xmm { 16 } else { 8 };
                spill_bytes.push((iv.vreg, sz));
            }
        }
    }
}

#[inline]
fn loc_of(v: X64Reg, alloc: &[Option<Loc>]) -> Loc {
    if v.is_phys() {
        Loc::Reg(v.phys_num())
    } else if !v.is_valid() {
        Loc::Reg(RAX)
    } else {
        alloc[v.index()].unwrap_or(Loc::Reg(RAX))
    }
}

#[inline]
fn spill_mem_size(class: X64RegClass) -> X64MemSize {
    match class {
        X64RegClass::Gpr => X64MemSize::U64,
        X64RegClass::Xmm => X64MemSize::V128,
    }
}

/// Tracks lazy emergency temp save slots used ONLY when an instruction has 2+ simultaneous spilled operands
/// of the same register bank or needs a temp distinct from `SCRATCH_GPR`/`SCRATCH_XMM`.
struct EmerState {
    gpr_base: i32,
    xmm_base: i32,
    max_gpr: u32,
    max_xmm: u32,
    reserved_gpr: u16,
    free_temp_gpr: u16,
    free_temp_xmm: u16,
}

impl EmerState {
    fn gpr_slot(&mut self, idx: u32) -> i32 {
        self.max_gpr = self.max_gpr.max(idx + 1);
        self.gpr_base + (idx as i32) * 8
    }

    fn xmm_slot(&mut self, idx: u32) -> i32 {
        self.max_xmm = self.max_xmm.max(idx + 1);
        self.xmm_base + (idx as i32) * 16
    }
}

fn pick_clean_gpr(avoid_mask: u16) -> u8 {
    for r in EMER_GPR_ORDER {
        if (avoid_mask & (1u16 << r)) == 0 {
            return r;
        }
    }
    R10
}

fn pick_clean_xmm(avoid_mask: u16) -> u8 {
    for r in ALLOC_XMMS.into_iter().rev() {
        if (avoid_mask & (1u16 << r)) == 0 {
            return r;
        }
    }
    14
}

#[inline]
fn pick_free_temp(free_mask: u16, avoid_mask: u16) -> Option<u8> {
    let avail = free_mask & !avoid_mask;
    if avail != 0 {
        Some(avail.trailing_zeros() as u8)
    } else {
        None
    }
}

/// Resolves a simultaneous parallel copy group (including arbitrary `Reg`/`Spill`/`Remat` cycles!) using
/// `SCRATCH_GPR` (`R11`) / `SCRATCH_XMM` (`XMM15`), borrowing an emergency temp ONLY on `Spill <-> Spill` cycles.
fn emit_par_copy(moves: &[X64CopyMove], alloc: &[Option<Loc>], emer: &mut EmerState, out: &mut Vec<X64Inst>) {
    let mut gpr_pending: Vec<(Loc, Loc)> = Vec::new();
    let mut xmm_pending: Vec<(Loc, Loc)> = Vec::new();
    for m in moves {
        let d = loc_of(m.dst, alloc);
        let s = loc_of(m.src, alloc);
        if d == s {
            continue;
        }
        if m.class == X64RegClass::Gpr {
            gpr_pending.push((d, s));
        } else {
            xmm_pending.push((d, s));
        }
    }
    resolve_bank_copies(&mut gpr_pending, X64RegClass::Gpr, SCRATCH_GPR, emer, out);
    resolve_bank_copies(&mut xmm_pending, X64RegClass::Xmm, SCRATCH_XMM, emer, out);
}

fn emit_loc_move(
    dst: Loc,
    src: Loc,
    class: X64RegClass,
    scratch: u8,
    scratch_busy: bool,
    avoid_mask: u16,
    emer: &mut EmerState,
    out: &mut Vec<X64Inst>,
) {
    let sz = spill_mem_size(class);
    match (dst, src) {
        (Loc::Reg(d), Loc::Reg(s)) if d != s => {
            out.push(X64Inst::Mov { dst: X64Reg::phys(d), src: X64Reg::phys(s), class });
        }
        (Loc::Reg(d), Loc::Spill(off)) => {
            out.push(X64Inst::Load { dst: X64Reg::phys(d), size: sz, mem: X64Mem::Spill { off } });
        }
        (Loc::Reg(d), Loc::Remat(rd)) => {
            emit_remat(d, rd, out);
        }
        (Loc::Spill(off), Loc::Reg(s)) => {
            out.push(X64Inst::Store { src: X64Reg::phys(s), size: sz, mem: X64Mem::Spill { off } });
        }
        (Loc::Spill(off), Loc::Remat(rd)) => {
            if !scratch_busy {
                emit_remat(scratch, rd, out);
                out.push(X64Inst::Store { src: X64Reg::phys(scratch), size: sz, mem: X64Mem::Spill { off } });
            } else if class == X64RegClass::Gpr {
                let avoid = avoid_mask | emer.reserved_gpr | (1 << scratch) | (1 << RSP) | (1 << RBP);
                if let Some(tmp) = pick_free_temp(emer.free_temp_gpr, avoid) {
                    emit_remat(tmp, rd, out);
                    out.push(X64Inst::Store { src: X64Reg::phys(tmp), size: sz, mem: X64Mem::Spill { off } });
                } else {
                    let tmp = pick_clean_gpr(avoid);
                    let eslot = emer.gpr_slot(0);
                    out.push(X64Inst::Store { src: X64Reg::phys(tmp), size: X64MemSize::U64, mem: X64Mem::Spill { off: eslot } });
                    emit_remat(tmp, rd, out);
                    out.push(X64Inst::Store { src: X64Reg::phys(tmp), size: sz, mem: X64Mem::Spill { off } });
                    out.push(X64Inst::Load { dst: X64Reg::phys(tmp), size: X64MemSize::U64, mem: X64Mem::Spill { off: eslot } });
                }
            } else {
                let avoid = avoid_mask | (1 << scratch);
                if let Some(tmp) = pick_free_temp(emer.free_temp_xmm, avoid) {
                    emit_remat(tmp, rd, out);
                    out.push(X64Inst::Store { src: X64Reg::phys(tmp), size: sz, mem: X64Mem::Spill { off } });
                } else {
                    let tmp = pick_clean_xmm(avoid);
                    let eslot = emer.xmm_slot(0);
                    out.push(X64Inst::Store { src: X64Reg::phys(tmp), size: X64MemSize::V128, mem: X64Mem::Spill { off: eslot } });
                    emit_remat(tmp, rd, out);
                    out.push(X64Inst::Store { src: X64Reg::phys(tmp), size: sz, mem: X64Mem::Spill { off } });
                    out.push(X64Inst::Load { dst: X64Reg::phys(tmp), size: X64MemSize::V128, mem: X64Mem::Spill { off: eslot } });
                }
            }
        }
        (Loc::Spill(od), Loc::Spill(os)) if od != os => {
            if !scratch_busy {
                out.push(X64Inst::Load { dst: X64Reg::phys(scratch), size: sz, mem: X64Mem::Spill { off: os } });
                out.push(X64Inst::Store { src: X64Reg::phys(scratch), size: sz, mem: X64Mem::Spill { off: od } });
            } else if class == X64RegClass::Gpr {
                let avoid = avoid_mask | emer.reserved_gpr | (1 << scratch) | (1 << RSP) | (1 << RBP);
                if let Some(tmp) = pick_free_temp(emer.free_temp_gpr, avoid) {
                    out.push(X64Inst::Load { dst: X64Reg::phys(tmp), size: sz, mem: X64Mem::Spill { off: os } });
                    out.push(X64Inst::Store { src: X64Reg::phys(tmp), size: sz, mem: X64Mem::Spill { off: od } });
                } else {
                    let tmp = pick_clean_gpr(avoid);
                    let eslot = emer.gpr_slot(0);
                    out.push(X64Inst::Store { src: X64Reg::phys(tmp), size: X64MemSize::U64, mem: X64Mem::Spill { off: eslot } });
                    out.push(X64Inst::Load { dst: X64Reg::phys(tmp), size: sz, mem: X64Mem::Spill { off: os } });
                    out.push(X64Inst::Store { src: X64Reg::phys(tmp), size: sz, mem: X64Mem::Spill { off: od } });
                    out.push(X64Inst::Load { dst: X64Reg::phys(tmp), size: X64MemSize::U64, mem: X64Mem::Spill { off: eslot } });
                }
            } else {
                let avoid = avoid_mask | (1 << scratch);
                if let Some(tmp) = pick_free_temp(emer.free_temp_xmm, avoid) {
                    out.push(X64Inst::Load { dst: X64Reg::phys(tmp), size: sz, mem: X64Mem::Spill { off: os } });
                    out.push(X64Inst::Store { src: X64Reg::phys(tmp), size: sz, mem: X64Mem::Spill { off: od } });
                } else {
                    let tmp = pick_clean_xmm(avoid);
                    let eslot = emer.xmm_slot(0);
                    out.push(X64Inst::Store { src: X64Reg::phys(tmp), size: X64MemSize::V128, mem: X64Mem::Spill { off: eslot } });
                    out.push(X64Inst::Load { dst: X64Reg::phys(tmp), size: sz, mem: X64Mem::Spill { off: os } });
                    out.push(X64Inst::Store { src: X64Reg::phys(tmp), size: sz, mem: X64Mem::Spill { off: od } });
                    out.push(X64Inst::Load { dst: X64Reg::phys(tmp), size: X64MemSize::V128, mem: X64Mem::Spill { off: eslot } });
                }
            }
        }
        _ => {}
    }
}

fn resolve_bank_copies(
    pending: &mut Vec<(Loc, Loc)>,
    class: X64RegClass,
    scratch: u8,
    emer: &mut EmerState,
    out: &mut Vec<X64Inst>,
) {
    pending.retain(|&(d, s)| d != s);
    while !pending.is_empty() {
        let mut ready = None;
        for i in 0..pending.len() {
            let d = pending[i].0;
            if !pending.iter().any(|&(_, s)| s == d) {
                ready = Some(i);
                break;
            }
        }
        if let Some(i) = ready {
            let (d, s) = pending.swap_remove(i);
            let scratch_busy = pending.iter().any(|&(_, ps)| ps == Loc::Reg(scratch));
            let mut avoid = 0u16;
            if scratch_busy {
                for &(pd, ps) in pending.iter() {
                    if let Loc::Reg(r) = pd {
                        avoid |= 1u16 << r;
                    }
                    if let Loc::Reg(r) = ps {
                        avoid |= 1u16 << r;
                    }
                }
            }
            emit_loc_move(d, s, class, scratch, scratch_busy, avoid, emer, out);
        } else {
            // Pure cycle: save `pending[0].1` (`src`) into `scratch`, redirect all reads of `src` to `scratch`.
            let (_, s) = pending[0];
            emit_loc_move(Loc::Reg(scratch), s, class, scratch, false, 0, emer, out);
            for item in pending.iter_mut() {
                if item.1 == s {
                    item.1 = Loc::Reg(scratch);
                }
            }
        }
    }
}

struct RewriteCx<'a> {
    alloc: &'a [Option<Loc>],
    classes: &'a [X64RegClass],
    emer: &'a mut EmerState,
    avoid_gpr_mask: u16,
    avoid_xmm_mask: u16,
    avoid_scratch_gpr: bool,
    avoid_scratch_xmm: bool,
    scratch_gpr_free: bool,
    scratch_xmm_free: bool,
    emer_gpr_cnt: u32,
    emer_xmm_cnt: u32,
    loaded_gpr: [(X64Reg, X64Reg); 4],
    loaded_gpr_len: usize,
    loaded_xmm: [(X64Reg, X64Reg); 4],
    loaded_xmm_len: usize,
    pre: Vec<X64Inst>,
    post_store: Vec<X64Inst>,
    post_restore: Vec<X64Inst>,
}

impl<'a> RewriteCx<'a> {
    fn new(
        inst: &X64Inst,
        alloc: &'a [Option<Loc>],
        classes: &'a [X64RegClass],
        emer: &'a mut EmerState,
        avoid_scratch_gpr: bool,
        avoid_scratch_xmm: bool,
    ) -> Self {
        let mut avoid_gpr_mask: u16 = (1 << RSP) | (1 << RBP) | (1 << SCRATCH_GPR) | emer.reserved_gpr;
        let mut avoid_xmm_mask: u16 = 1 << SCRATCH_XMM;
        avoid_gpr_mask |= inst.clobber_gpr_mask();
        // Mark every physical register already allocated to any operand (use or def) of `inst` so an emergency
        // temp never collides with another operand of the same instruction!
        inst.for_each_use(|r| {
            if r.is_phys() {
                avoid_gpr_mask |= 1u16 << r.phys_num();
            } else if r.is_valid()
                && let Loc::Reg(p) = loc_of(r, alloc)
            {
                if classes[r.index()] == X64RegClass::Gpr {
                    avoid_gpr_mask |= 1u16 << p;
                } else {
                    avoid_xmm_mask |= 1u16 << p;
                }
            }
        });
        inst.for_each_def(|r| {
            if r.is_phys() {
                avoid_gpr_mask |= 1u16 << r.phys_num();
            } else if r.is_valid()
                && let Loc::Reg(p) = loc_of(r, alloc)
            {
                if classes[r.index()] == X64RegClass::Gpr {
                    avoid_gpr_mask |= 1u16 << p;
                } else {
                    avoid_xmm_mask |= 1u16 << p;
                }
            }
        });
        for_each_phys_use(inst, |is_gpr, r| {
            if is_gpr {
                avoid_gpr_mask |= 1u16 << r;
            } else {
                avoid_xmm_mask |= 1u16 << r;
            }
        });
        for_each_phys_def(inst, |is_gpr, r| {
            if is_gpr {
                avoid_gpr_mask |= 1u16 << r;
            } else {
                avoid_xmm_mask |= 1u16 << r;
            }
        });

        Self {
            alloc,
            classes,
            emer,
            avoid_gpr_mask,
            avoid_xmm_mask,
            avoid_scratch_gpr,
            avoid_scratch_xmm,
            scratch_gpr_free: !avoid_scratch_gpr,
            scratch_xmm_free: !avoid_scratch_xmm,
            emer_gpr_cnt: 0,
            emer_xmm_cnt: 0,
            loaded_gpr: [(X64Reg::INVALID, X64Reg::INVALID); 4],
            loaded_gpr_len: 0,
            loaded_xmm: [(X64Reg::INVALID, X64Reg::INVALID); 4],
            loaded_xmm_len: 0,
            pre: Vec::new(),
            post_store: Vec::new(),
            post_restore: Vec::new(),
        }
    }

    fn class_of(&self, v: X64Reg) -> X64RegClass {
        if v.is_phys() || !v.is_valid() {
            X64RegClass::Gpr
        } else {
            self.classes[v.index()]
        }
    }

    /// Allocates a clean physical temporary register of `cls` (`SCRATCH_GPR`/`SCRATCH_XMM` first if free,
    /// then any unused caller-saved GPR / XMM with ZERO stack traffic, and only as a last resort saves a
    /// clean victim register to a lazy emergency slot and schedules its restore after the inst!).
    fn take_temp(&mut self, cls: X64RegClass) -> u8 {
        if cls == X64RegClass::Gpr {
            if self.scratch_gpr_free {
                self.scratch_gpr_free = false;
                return SCRATCH_GPR;
            }
            if let Some(r) = pick_free_temp(self.emer.free_temp_gpr, self.avoid_gpr_mask) {
                self.avoid_gpr_mask |= 1u16 << r;
                return r;
            }
            let r = pick_clean_gpr(self.avoid_gpr_mask);
            self.avoid_gpr_mask |= 1u16 << r;
            let eslot = self.emer.gpr_slot(self.emer_gpr_cnt);
            self.emer_gpr_cnt += 1;
            self.pre.push(X64Inst::Store {
                src: X64Reg::phys(r),
                size: X64MemSize::U64,
                mem: X64Mem::Spill { off: eslot },
            });
            self.post_restore.push(X64Inst::Load {
                dst: X64Reg::phys(r),
                size: X64MemSize::U64,
                mem: X64Mem::Spill { off: eslot },
            });
            r
        } else {
            if self.scratch_xmm_free {
                self.scratch_xmm_free = false;
                return SCRATCH_XMM;
            }
            if let Some(r) = pick_free_temp(self.emer.free_temp_xmm, self.avoid_xmm_mask) {
                self.avoid_xmm_mask |= 1u16 << r;
                return r;
            }
            let r = pick_clean_xmm(self.avoid_xmm_mask);
            self.avoid_xmm_mask |= 1u16 << r;
            let eslot = self.emer.xmm_slot(self.emer_xmm_cnt);
            self.emer_xmm_cnt += 1;
            self.pre.push(X64Inst::Store {
                src: X64Reg::phys(r),
                size: X64MemSize::V128,
                mem: X64Mem::Spill { off: eslot },
            });
            self.post_restore.push(X64Inst::Load {
                dst: X64Reg::phys(r),
                size: X64MemSize::V128,
                mem: X64Mem::Spill { off: eslot },
            });
            r
        }
    }

    /// Rewrites a read operand `v` to a physical `X64Reg` (reloading/rematerializing into a temp if needed,
    /// deduplicating repeated reads of the same vreg within one instruction).
    fn r(&mut self, v: X64Reg) -> X64Reg {
        match loc_of(v, self.alloc) {
            Loc::Reg(r) => X64Reg::phys(r),
            Loc::Spill(off) => {
                let cls = self.class_of(v);
                if cls == X64RegClass::Gpr {
                    for &(prev, phys) in &self.loaded_gpr[..self.loaded_gpr_len] {
                        if prev == v {
                            return phys;
                        }
                    }
                    let tr = self.take_temp(cls);
                    let phys = X64Reg::phys(tr);
                    self.pre.push(X64Inst::Load {
                        dst: phys,
                        size: X64MemSize::U64,
                        mem: X64Mem::Spill { off },
                    });
                    if self.loaded_gpr_len < 4 {
                        self.loaded_gpr[self.loaded_gpr_len] = (v, phys);
                        self.loaded_gpr_len += 1;
                    }
                    phys
                } else {
                    for &(prev, phys) in &self.loaded_xmm[..self.loaded_xmm_len] {
                        if prev == v {
                            return phys;
                        }
                    }
                    let tr = self.take_temp(cls);
                    let phys = X64Reg::phys(tr);
                    self.pre.push(X64Inst::Load {
                        dst: phys,
                        size: X64MemSize::V128,
                        mem: X64Mem::Spill { off },
                    });
                    if self.loaded_xmm_len < 4 {
                        self.loaded_xmm[self.loaded_xmm_len] = (v, phys);
                        self.loaded_xmm_len += 1;
                    }
                    phys
                }
            }
            Loc::Remat(rd) => {
                let cls = self.class_of(v);
                if cls == X64RegClass::Gpr {
                    for &(prev, phys) in &self.loaded_gpr[..self.loaded_gpr_len] {
                        if prev == v {
                            return phys;
                        }
                    }
                    let tr = self.take_temp(X64RegClass::Gpr);
                    let phys = X64Reg::phys(tr);
                    emit_remat(tr, rd, &mut self.pre);
                    if self.loaded_gpr_len < 4 {
                        self.loaded_gpr[self.loaded_gpr_len] = (v, phys);
                        self.loaded_gpr_len += 1;
                    }
                    phys
                } else {
                    for &(prev, phys) in &self.loaded_xmm[..self.loaded_xmm_len] {
                        if prev == v {
                            return phys;
                        }
                    }
                    let tr = self.take_temp(X64RegClass::Xmm);
                    let phys = X64Reg::phys(tr);
                    emit_remat(tr, rd, &mut self.pre);
                    if self.loaded_xmm_len < 4 {
                        self.loaded_xmm[self.loaded_xmm_len] = (v, phys);
                        self.loaded_xmm_len += 1;
                    }
                    phys
                }
            }
        }
    }

    fn r_mem(&mut self, mem: X64Mem) -> X64Mem {
        match mem {
            X64Mem::BaseDisp { base, disp } => {
                if !base.is_phys()
                    && let Loc::Remat(RematDef::LeaSlot { slot, disp: sdisp }) = loc_of(base, self.alloc)
                    && let Some(tot) = sdisp.checked_add(disp)
                {
                    X64Mem::Slot { slot, disp: tot }
                } else if !base.is_phys()
                    && let Loc::Remat(RematDef::LeaBaseDisp { base: pbase, disp: sdisp }) = loc_of(base, self.alloc)
                    && let Some(tot) = sdisp.checked_add(disp)
                {
                    X64Mem::BaseDisp { base: X64Reg::phys(pbase), disp: tot }
                } else {
                    X64Mem::BaseDisp { base: self.r(base), disp }
                }
            }
            X64Mem::Sib { base, idx, scale, disp } => {
                let b = self.r(base);
                let i = self.r(idx);
                X64Mem::Sib { base: b, idx: i, scale, disp }
            }
            other => other,
        }
    }

    /// Rewrites an untied write operand `v` to a physical `X64Reg`, scheduling a spill store after the instruction.
    fn w(&mut self, v: X64Reg) -> X64Reg {
        match loc_of(v, self.alloc) {
            Loc::Reg(r) => X64Reg::phys(r),
            Loc::Spill(off) => {
                let cls = self.class_of(v);
                let tr = self.take_temp(cls);
                let phys = X64Reg::phys(tr);
                self.post_store.push(X64Inst::Store {
                    src: phys,
                    size: spill_mem_size(cls),
                    mem: X64Mem::Spill { off },
                });
                phys
            }
            Loc::Remat(_) => {
                let tr = self.take_temp(self.class_of(v));
                X64Reg::phys(tr)
            }
        }
    }

    /// Like [`Self::w`], for single-result instructions (`Load`, `Lea`, `Extend`, `ImulImm`, `ImulMemImm`)
    /// whose x86_64 encoding reads all inputs BEFORE writing `dst` and never touches `SCRATCH_GPR` internally:
    /// reuses `SCRATCH_GPR` directly for spilled `dst` even when `SCRATCH_GPR` held a reloaded input,
    /// eliminating emergency temp save/restore spills!
    fn w_reuse_scratch(&mut self, v: X64Reg) -> X64Reg {
        if let Loc::Spill(off) = loc_of(v, self.alloc)
            && self.class_of(v) == X64RegClass::Gpr
            && !self.avoid_scratch_gpr
        {
            self.scratch_gpr_free = false;
            let phys = X64Reg::phys(SCRATCH_GPR);
            self.post_store.push(X64Inst::Store {
                src: phys,
                size: X64MemSize::U64,
                mem: X64Mem::Spill { off },
            });
            return phys;
        }
        self.w(v)
    }

    /// XMM counterpart of [`Self::w_reuse_scratch`] for ops whose encoding reads `src` before overwriting `dst`
    /// and never needs `SCRATCH_XMM` internally (e.g. SSSE3 `pshufb` / `pshuflw+pshufhw` `VecRot32Imm`).
    fn w_reuse_scratch_xmm(&mut self, v: X64Reg) -> X64Reg {
        if let Loc::Spill(off) = loc_of(v, self.alloc)
            && self.class_of(v) == X64RegClass::Xmm
            && !self.avoid_scratch_xmm
        {
            self.scratch_xmm_free = false;
            let phys = X64Reg::phys(SCRATCH_XMM);
            self.post_store.push(X64Inst::Store {
                src: phys,
                size: X64MemSize::V128,
                mem: X64Mem::Spill { off },
            });
            return phys;
        }
        self.w(v)
    }

    /// Prepares a 2-address tied pair `(dst, tied_src)` where `other_phys_conflict` is `true` iff `dst`'s
    /// allocated physical register aliases another read operand of the SAME instruction!
    ///
    /// Returns the single physical register `reg` to use for BOTH `dst` and `tied_src` on the instruction itself,
    /// emitting any required setup `Mov`/`Load`/`Remat` into `self.pre` and any required result `Mov`/`Store`
    /// into `self.post_store`!
    fn prepare_tied(&mut self, dst: X64Reg, tied_src: X64Reg, cls: X64RegClass, conflict_mask: u16) -> X64Reg {
        let dloc = loc_of(dst, self.alloc);
        let sloc = loc_of(tied_src, self.alloc);

        match dloc {
            Loc::Reg(d) => {
                let d_phys = X64Reg::phys(d);
                if sloc == Loc::Reg(d) {
                    // Already coalesced (`dst == tied_src`): zero extra moves!
                    return d_phys;
                }
                if (conflict_mask & (1u16 << d)) == 0 {
                    // Safe to load/copy `tied_src` directly into `d` before the instruction!
                    match sloc {
                        Loc::Reg(s) => {
                            self.pre.push(X64Inst::Mov { dst: d_phys, src: X64Reg::phys(s), class: cls });
                        }
                        Loc::Spill(off) => {
                            self.pre.push(X64Inst::Load {
                                dst: d_phys,
                                size: spill_mem_size(cls),
                                mem: X64Mem::Spill { off },
                            });
                        }
                        Loc::Remat(rd) => emit_remat(d, rd, &mut self.pre),
                    }
                    d_phys
                } else {
                    // `d` aliases another read operand of this instruction: compute into a clean temp `t`, then `Mov(d, t)`!
                    let t = self.take_temp(cls);
                    let t_phys = X64Reg::phys(t);
                    match sloc {
                        Loc::Reg(s) => {
                            self.pre.push(X64Inst::Mov { dst: t_phys, src: X64Reg::phys(s), class: cls });
                        }
                        Loc::Spill(off) => {
                            self.pre.push(X64Inst::Load {
                                dst: t_phys,
                                size: spill_mem_size(cls),
                                mem: X64Mem::Spill { off },
                            });
                        }
                        Loc::Remat(rd) => emit_remat(t, rd, &mut self.pre),
                    }
                    self.post_store.push(X64Inst::Mov { dst: d_phys, src: t_phys, class: cls });
                    t_phys
                }
            }
            Loc::Spill(dst_off) => {
                // `dst` is spilled: compute into a clean temp `t`, then store `t -> [rsp + dst_off]`!
                let t = self.take_temp(cls);
                let t_phys = X64Reg::phys(t);
                match sloc {
                    Loc::Reg(s) => {
                        self.pre.push(X64Inst::Mov { dst: t_phys, src: X64Reg::phys(s), class: cls });
                    }
                    Loc::Spill(off) => {
                        self.pre.push(X64Inst::Load {
                            dst: t_phys,
                            size: spill_mem_size(cls),
                            mem: X64Mem::Spill { off },
                        });
                    }
                    Loc::Remat(rd) => emit_remat(t, rd, &mut self.pre),
                }
                self.post_store.push(X64Inst::Store {
                    src: t_phys,
                    size: spill_mem_size(cls),
                    mem: X64Mem::Spill { off: dst_off },
                });
                t_phys
            }
            Loc::Remat(_) => {
                let t = self.take_temp(cls);
                let t_phys = X64Reg::phys(t);
                match sloc {
                    Loc::Reg(s) => {
                        self.pre.push(X64Inst::Mov { dst: t_phys, src: X64Reg::phys(s), class: cls });
                    }
                    Loc::Spill(off) => {
                        self.pre.push(X64Inst::Load {
                            dst: t_phys,
                            size: spill_mem_size(cls),
                            mem: X64Mem::Spill { off },
                        });
                    }
                    Loc::Remat(rd) => emit_remat(t, rd, &mut self.pre),
                }
                t_phys
            }
        }
    }

    fn flush(self, rewritten: X64Inst, out: &mut Vec<X64Inst>) {
        debug_assert!(
            !matches!(
                rewritten,
                X64Inst::Jmp(_)
                    | X64Inst::Jcc { .. }
                    | X64Inst::JmpFcc { .. }
                    | X64Inst::JmpTable { .. }
                    | X64Inst::Ret { .. }
                    | X64Inst::TailCall { .. }
                    | X64Inst::Trap
            ) || (self.post_store.is_empty() && self.post_restore.is_empty()),
            "unreachable post-terminator spill/restore emitted after {rewritten:?}: store={:?} restore={:?}",
            self.post_store,
            self.post_restore,
        );
        out.extend(self.pre);
        out.push(rewritten);
        out.extend(self.post_store);
        out.extend(self.post_restore.into_iter().rev());
    }
}

#[inline]
fn is_commutative_alu(op: X64AluOp) -> bool {
    matches!(op, X64AluOp::Add | X64AluOp::And | X64AluOp::Or | X64AluOp::Xor)
}

#[inline]
fn is_commutative_flt(op: FltBinOp) -> bool {
    matches!(op, FltBinOp::FAdd | FltBinOp::FMul)
}

#[inline]
fn is_commutative_vec(op: VecBinOp) -> bool {
    X64Inst::vec_bin_is_comm(op)
}

#[inline]
fn mem_reg_mask(mem: &X64Mem) -> u16 {
    let mut m = 0u16;
    mem.for_each_use(|r| {
        if r.is_phys() {
            m |= 1u16 << r.phys_num();
        }
    });
    m
}

pub(super) fn can_fold_vec_bin_mem(features: super::X64Features, elem: crate::ir::VecElem, op: VecBinOp) -> bool {
    use crate::ir::VecElem;
    let sse41 = features.has(super::X64Features::SSE41);
    let sse42 = features.has(super::X64Features::SSE42);
    match (op, elem) {
        (VecBinOp::Add | VecBinOp::Sub, VecElem::I8 | VecElem::I16 | VecElem::I32 | VecElem::I64)
        | (
            VecBinOp::AddSatS | VecBinOp::AddSatU | VecBinOp::SubSatS | VecBinOp::SubSatU | VecBinOp::AvgU,
            VecElem::I8 | VecElem::I16,
        )
        | (VecBinOp::Mul | VecBinOp::MulHiU | VecBinOp::MaddWd, VecElem::I16)
        | (VecBinOp::MaddUbs, VecElem::I8)
        | (VecBinOp::And | VecBinOp::Or | VecBinOp::Xor, _)
        | (VecBinOp::CmEq | VecBinOp::CmGtS, VecElem::I8 | VecElem::I16 | VecElem::I32)
        | (VecBinOp::MinS | VecBinOp::MaxS, VecElem::I16 | VecElem::F32 | VecElem::F64)
        | (VecBinOp::FMin | VecBinOp::FMax, VecElem::F32 | VecElem::F64)
        | (VecBinOp::MinU | VecBinOp::MaxU, VecElem::I8)
        | (VecBinOp::FAdd | VecBinOp::FSub | VecBinOp::FMul | VecBinOp::FDiv, VecElem::F32 | VecElem::F64)
        | (VecBinOp::ZipLo | VecBinOp::ZipHi, _) => true,
        (VecBinOp::Mul, VecElem::I32)
        | (VecBinOp::CmEq, VecElem::I64)
        | (VecBinOp::MinS | VecBinOp::MaxS, VecElem::I8 | VecElem::I32)
        | (VecBinOp::MinU | VecBinOp::MaxU, VecElem::I16 | VecElem::I32) => sse41,
        (VecBinOp::CmGtS, VecElem::I64) => sse42,
        _ => false,
    }
}

fn rewrite_inst(
    mut inst: X64Inst,
    alloc: &[Option<Loc>],
    classes: &[X64RegClass],
    features: super::X64Features,
    emer: &mut EmerState,
    out: &mut Vec<X64Inst>,
) {
    if let X64Inst::ParCopy(moves) = inst {
        emit_par_copy(&moves, alloc, emer, out);
        return;
    }

    // Drop pure rematerialized definitions completely (recomputed directly at each use site!).
    match &inst {
        X64Inst::MovImm { dst, .. }
        | X64Inst::Lea { dst, mem: X64Mem::Slot { .. } | X64Mem::StackParam { .. } | X64Mem::BaseDisp { .. } }
        | X64Inst::GlobalAddr { dst, .. }
        | X64Inst::TlsAddr { dst, .. }
        | X64Inst::VecConst { dst, .. }
        | X64Inst::VecConst128 { dst, .. }
            if matches!(loc_of(*dst, alloc), Loc::Remat(_)) =>
        {
            return;
        }
        X64Inst::Mov { dst, src, class } => {
            let dl = loc_of(*dst, alloc);
            let sl = loc_of(*src, alloc);
            if dl == sl {
                return;
            }
            let scratch = if *class == X64RegClass::Gpr { SCRATCH_GPR } else { SCRATCH_XMM };
            emit_loc_move(dl, sl, *class, scratch, false, 0, emer, out);
            return;
        }
        _ => {}
    }

    let (avoid_sg, avoid_sx) = match inst {
        // `lower_inst` satisfies `VecBin`'s 2-address tie via `prepare_tied`, so single-insn SSE ops never touch
        // `SCRATCH_XMM` and can borrow `xmm15` cleanly instead of allocating an emergency stack spill slot!
        X64Inst::VecBin { elem, op, .. } => (false, X64Inst::vec_bin_always_uses_scratch_xmm(elem, op)),
        _ => inst.scratch_use(),
    };
    let mut cx = RewriteCx::new(&inst, alloc, classes, emer, avoid_sg, avoid_sx);

    let rewritten = match inst {
        X64Inst::Nop => X64Inst::Nop,
        X64Inst::MovImm { dst, is64, val } => X64Inst::MovImm { dst: cx.w(dst), is64, val },
        X64Inst::Mov { .. } | X64Inst::ParCopy(_) => unreachable!(),
        X64Inst::Lea { dst, mem } => {
            let m = cx.r_mem(mem);
            X64Inst::Lea { dst: cx.w_reuse_scratch(dst), mem: m }
        }
        X64Inst::GlobalAddr { dst, kind } => X64Inst::GlobalAddr { dst: cx.w(dst), kind },
        X64Inst::TlsAddr { dst, tlv } => X64Inst::TlsAddr { dst: cx.w(dst), tlv },

        // ---- 2-address Integer ALU (with commutative swap + `Alu -> AluMem` spill folding!) ----
        X64Inst::Alu { dst, is64, op, mut lhs, mut rhs } => {
            if is_commutative_alu(op) {
                let dl = loc_of(dst, alloc);
                let ll = loc_of(lhs, alloc);
                let rl = loc_of(rhs, alloc);
                // Prefer `dst == lhs`, else prefer spilling `rhs` into `AluMem`!
                if (dl != ll && dl == rl) || (matches!(ll, Loc::Spill(_)) && matches!(rl, Loc::Reg(_))) {
                    std::mem::swap(&mut lhs, &mut rhs);
                }
            }
            if let Loc::Spill(rhs_off) = loc_of(rhs, alloc) {
                let d = cx.prepare_tied(dst, lhs, X64RegClass::Gpr, 0);
                X64Inst::AluMem { dst: d, is64, op, lhs: d, mem: X64Mem::Spill { off: rhs_off } }
            } else {
                let r_phys = cx.r(rhs);
                let d = cx.prepare_tied(dst, lhs, X64RegClass::Gpr, 1u16 << r_phys.phys_num());
                X64Inst::Alu { dst: d, is64, op, lhs: d, rhs: r_phys }
            }
        }
        X64Inst::AluImm { dst, is64, op, lhs, imm } => {
            let d = cx.prepare_tied(dst, lhs, X64RegClass::Gpr, 0);
            X64Inst::AluImm { dst: d, is64, op, lhs: d, imm }
        }
        X64Inst::AluMem { dst, is64, op, lhs, mem } => {
            let m = cx.r_mem(mem);
            let d = cx.prepare_tied(dst, lhs, X64RegClass::Gpr, mem_reg_mask(&m));
            X64Inst::AluMem { dst: d, is64, op, lhs: d, mem: m }
        }
        X64Inst::Imul { dst, is64, mut lhs, mut rhs } => {
            let dl = loc_of(dst, alloc);
            let ll = loc_of(lhs, alloc);
            let rl = loc_of(rhs, alloc);
            if (dl != ll && dl == rl) || (matches!(ll, Loc::Spill(_)) && matches!(rl, Loc::Reg(_))) {
                std::mem::swap(&mut lhs, &mut rhs);
            }
            if let Loc::Spill(rhs_off) = loc_of(rhs, alloc) {
                let d = cx.prepare_tied(dst, lhs, X64RegClass::Gpr, 0);
                X64Inst::ImulMem { dst: d, is64, lhs: d, mem: X64Mem::Spill { off: rhs_off } }
            } else {
                let r_phys = cx.r(rhs);
                let d = cx.prepare_tied(dst, lhs, X64RegClass::Gpr, 1u16 << r_phys.phys_num());
                X64Inst::Imul { dst: d, is64, lhs: d, rhs: r_phys }
            }
        }
        X64Inst::ImulMem { dst, is64, lhs, mem } => {
            let m = cx.r_mem(mem);
            let d = cx.prepare_tied(dst, lhs, X64RegClass::Gpr, mem_reg_mask(&m));
            X64Inst::ImulMem { dst: d, is64, lhs: d, mem: m }
        }
        X64Inst::ImulImm { dst, is64, src, imm } => {
            if let Loc::Spill(src_off) = loc_of(src, alloc) {
                X64Inst::ImulMemImm { dst: cx.w_reuse_scratch(dst), is64, mem: X64Mem::Spill { off: src_off }, imm }
            } else {
                let s = cx.r(src);
                X64Inst::ImulImm { dst: cx.w_reuse_scratch(dst), is64, src: s, imm }
            }
        }
        X64Inst::ImulMemImm { dst, is64, mem, imm } => {
            let m = cx.r_mem(mem);
            X64Inst::ImulMemImm { dst: cx.w_reuse_scratch(dst), is64, mem: m, imm }
        }
        X64Inst::MulHi { is64, signed, rhs } => X64Inst::MulHi { is64, signed, rhs: cx.r(rhs) },
        X64Inst::Mulx { dst_hi, dst_lo, is64, rhs } => {
            let rh = cx.r(rhs);
            let dh = cx.w(dst_hi);
            let dl = dst_lo.map(|l| cx.w(l));
            X64Inst::Mulx { dst_hi: dh, dst_lo: dl, is64, rhs: rh }
        }
        X64Inst::Bzhi { dst, is64, src, idx } => {
            let s = cx.r(src);
            let ix = cx.r(idx);
            X64Inst::Bzhi { dst: cx.w(dst), is64, src: s, idx: ix }
        }
        X64Inst::DivMod { is64, signed, rhs } => X64Inst::DivMod { is64, signed, rhs: cx.r(rhs) },
        X64Inst::ShiftImm { dst, is64, op, lhs, amt } => {
            let d = cx.prepare_tied(dst, lhs, X64RegClass::Gpr, 0);
            X64Inst::ShiftImm { dst: d, is64, op, lhs: d, amt }
        }
        X64Inst::ShiftCl { dst, is64, op, lhs } => {
            let d = cx.prepare_tied(dst, lhs, X64RegClass::Gpr, 1u16 << RCX);
            X64Inst::ShiftCl { dst: d, is64, op, lhs: d }
        }
        X64Inst::Andn { dst, is64, not_lhs, rhs } => {
            let n = cx.r(not_lhs);
            let rh = cx.r(rhs);
            X64Inst::Andn { dst: cx.w(dst), is64, not_lhs: n, rhs: rh }
        }
        X64Inst::BmiShift { dst, is64, op, lhs, rhs } => {
            let l = cx.r(lhs);
            let rh = cx.r(rhs);
            X64Inst::BmiShift { dst: cx.w(dst), is64, op, lhs: l, rhs: rh }
        }
        X64Inst::Rorx { dst, is64, src, amt } => {
            let s = cx.r(src);
            X64Inst::Rorx { dst: cx.w(dst), is64, src: s, amt }
        }
        X64Inst::ShldShrdImm { dst, is64, is_right, lhs, src, amt } => {
            let s_phys = cx.r(src);
            let d = cx.prepare_tied(dst, lhs, X64RegClass::Gpr, 1u16 << s_phys.phys_num());
            X64Inst::ShldShrdImm { dst: d, is64, is_right, lhs: d, src: s_phys, amt }
        }
        X64Inst::Unary { dst, is64, op, src } => {
            if matches!(op, X64UnaryOp::Neg | X64UnaryOp::Not | X64UnaryOp::Bswap | X64UnaryOp::Bswap16) {
                let d = cx.prepare_tied(dst, src, X64RegClass::Gpr, 0);
                X64Inst::Unary { dst: d, is64, op, src: d }
            } else {
                let s = cx.r(src);
                X64Inst::Unary { dst: cx.w(dst), is64, op, src: s }
            }
        }
        X64Inst::Extend { dst, dst_64, src_bits, signed, src } => {
            let s = cx.r(src);
            X64Inst::Extend { dst: cx.w_reuse_scratch(dst), dst_64, src_bits, signed, src: s }
        }
        X64Inst::AdcSbb { dst, is64, is_sub, mut lhs, mut rhs } => {
            if !is_sub && loc_of(dst, alloc) != loc_of(lhs, alloc) && loc_of(dst, alloc) == loc_of(rhs, alloc) {
                std::mem::swap(&mut lhs, &mut rhs);
            }
            let r_phys = cx.r(rhs);
            let d = cx.prepare_tied(dst, lhs, X64RegClass::Gpr, 1u16 << r_phys.phys_num());
            X64Inst::AdcSbb { dst: d, is64, is_sub, lhs: d, rhs: r_phys }
        }
        X64Inst::AdcSbbImm { dst, is64, is_sub, lhs, imm } => {
            let d = cx.prepare_tied(dst, lhs, X64RegClass::Gpr, 0);
            X64Inst::AdcSbbImm { dst: d, is64, is_sub, lhs: d, imm }
        }
        X64Inst::IntOvf { dst_val, dst_ovf, ty, op, mut lhs, mut rhs } => {
            let comm = matches!(op, crate::ir::OvfOp::AddU | crate::ir::OvfOp::AddS | crate::ir::OvfOp::MulU | crate::ir::OvfOp::MulS);
            if comm && loc_of(dst_val, alloc) != loc_of(lhs, alloc) && loc_of(dst_val, alloc) == loc_of(rhs, alloc) {
                std::mem::swap(&mut lhs, &mut rhs);
            }
            let r_phys = cx.r(rhs);
            let ovf_phys = cx.w(dst_ovf);
            let d_val = cx.prepare_tied(
                dst_val,
                lhs,
                X64RegClass::Gpr,
                (1u16 << r_phys.phys_num()) | (1u16 << ovf_phys.phys_num()),
            );
            X64Inst::IntOvf { dst_val: d_val, dst_ovf: ovf_phys, ty, op, lhs: d_val, rhs: r_phys }
        }

        X64Inst::AluToMem { size, op, mem, src } => {
            let s = cx.r(src);
            let m = cx.r_mem(mem);
            X64Inst::AluToMem { size, op, mem: m, src: s }
        }
        X64Inst::AluToMemImm { size, op, mem, imm } => X64Inst::AluToMemImm { size, op, mem: cx.r_mem(mem), imm },
        // ---- Compare & Conditional ----
        X64Inst::Cmp { is64, lhs, rhs } => {
            if let Loc::Spill(rhs_off) = loc_of(rhs, alloc) {
                let l = cx.r(lhs);
                X64Inst::CmpMem { is64, lhs: l, mem: X64Mem::Spill { off: rhs_off } }
            } else {
                let l = cx.r(lhs);
                let r = cx.r(rhs);
                X64Inst::Cmp { is64, lhs: l, rhs: r }
            }
        }
        X64Inst::CmpImm { is64, lhs, imm } => {
            if let Loc::Spill(off) = loc_of(lhs, alloc) {
                X64Inst::CmpMemImm {
                    size: if is64 { X64MemSize::U64 } else { X64MemSize::U32 },
                    mem: X64Mem::Spill { off },
                    imm,
                }
            } else {
                X64Inst::CmpImm { is64, lhs: cx.r(lhs), imm }
            }
        }
        X64Inst::CmpImm8 { lhs, imm } => X64Inst::CmpImm8 { lhs: cx.r(lhs), imm },
        X64Inst::CmpMem { is64, lhs, mem } => {
            let l = cx.r(lhs);
            let m = cx.r_mem(mem);
            X64Inst::CmpMem { is64, lhs: l, mem: m }
        }
        X64Inst::CmpMemImm { size, mem, imm } => X64Inst::CmpMemImm { size, mem: cx.r_mem(mem), imm },
        X64Inst::Test { is64, lhs, rhs } => {
            if lhs == rhs
                && let Loc::Spill(off) = loc_of(lhs, alloc)
            {
                X64Inst::CmpMemImm {
                    size: if is64 { X64MemSize::U64 } else { X64MemSize::U32 },
                    mem: X64Mem::Spill { off },
                    imm: 0,
                }
            } else {
                let l = cx.r(lhs);
                let r = cx.r(rhs);
                X64Inst::Test { is64, lhs: l, rhs: r }
            }
        }
        X64Inst::TestImm { is64, lhs, imm } => {
            if let Loc::Spill(off) = loc_of(lhs, alloc) {
                X64Inst::TestMemImm {
                    size: if is64 { X64MemSize::U64 } else { X64MemSize::U32 },
                    mem: X64Mem::Spill { off },
                    imm,
                }
            } else {
                X64Inst::TestImm { is64, lhs: cx.r(lhs), imm }
            }
        }
        X64Inst::TestMemImm { size, mem, imm } => X64Inst::TestMemImm { size, mem: cx.r_mem(mem), imm },
        X64Inst::Bt { is64, lhs, bit } => {
            let l = cx.r(lhs);
            let b = cx.r(bit);
            X64Inst::Bt { is64, lhs: l, bit: b }
        }
        X64Inst::BtImm { is64, lhs, bit } => X64Inst::BtImm { is64, lhs: cx.r(lhs), bit },
        X64Inst::PTest { vec } => X64Inst::PTest { vec: cx.r(vec) },
        X64Inst::SetCc { dst, cc } => X64Inst::SetCc { dst: cx.w(dst), cc },
        X64Inst::CMov { dst, is64, mut cc, mut fval, mut tval } => {
            // If `dst == tval` and `dst != fval`, invert `cc` and swap `(fval, tval)` for ZERO extra `mov`s!
            // Also prefer keeping a spilled operand as `tval` so it folds directly into 1-insn `CMovMem`!
            let dl = loc_of(dst, alloc);
            let fl = loc_of(fval, alloc);
            let tl = loc_of(tval, alloc);
            if (dl != fl && dl == tl) || (dl != fl && matches!(fl, Loc::Spill(_)) && matches!(tl, Loc::Reg(_))) {
                cc = cc.invert();
                std::mem::swap(&mut fval, &mut tval);
            }
            if let Loc::Spill(t_off) = loc_of(tval, alloc) {
                let d = cx.prepare_tied(dst, fval, X64RegClass::Gpr, 0);
                X64Inst::CMovMem { dst: d, is64, cc, fval: d, mem: X64Mem::Spill { off: t_off } }
            } else {
                let t_phys = cx.r(tval);
                let d = cx.prepare_tied(dst, fval, X64RegClass::Gpr, 1u16 << t_phys.phys_num());
                X64Inst::CMov { dst: d, is64, cc, fval: d, tval: t_phys }
            }
        }
        X64Inst::CMovMem { dst, is64, cc, fval, mem } => {
            let m = cx.r_mem(mem);
            let d = cx.prepare_tied(dst, fval, X64RegClass::Gpr, mem_reg_mask(&m));
            X64Inst::CMovMem { dst: d, is64, cc, fval: d, mem: m }
        }

        // ---- Floating-Point (SSE2 / SSE4.1 / AVX / FMA) ----
        X64Inst::FltBin { dst, is64, op, mut lhs, mut rhs } => {
            if is_commutative_flt(op) {
                let dl = loc_of(dst, alloc);
                let ll = loc_of(lhs, alloc);
                let rl = loc_of(rhs, alloc);
                if (dl != ll && dl == rl) || (matches!(ll, Loc::Spill(_)) && matches!(rl, Loc::Reg(_))) {
                    std::mem::swap(&mut lhs, &mut rhs);
                }
            }
            if features.has(super::X64Features::AVX) {
                if let Loc::Spill(rhs_off) = loc_of(rhs, alloc) {
                    let l = cx.r(lhs);
                    X64Inst::FltBinMem { dst: cx.w(dst), is64, op, lhs: l, mem: X64Mem::Spill { off: rhs_off } }
                } else {
                    let l = cx.r(lhs);
                    let r_phys = cx.r(rhs);
                    X64Inst::FltBin { dst: cx.w(dst), is64, op, lhs: l, rhs: r_phys }
                }
            } else if let Loc::Spill(rhs_off) = loc_of(rhs, alloc) {
                let d = cx.prepare_tied(dst, lhs, X64RegClass::Xmm, 0);
                X64Inst::FltBinMem { dst: d, is64, op, lhs: d, mem: X64Mem::Spill { off: rhs_off } }
            } else {
                let r_phys = cx.r(rhs);
                let d = cx.prepare_tied(dst, lhs, X64RegClass::Xmm, 1u16 << r_phys.phys_num());
                X64Inst::FltBin { dst: d, is64, op, lhs: d, rhs: r_phys }
            }
        }
        X64Inst::FltBinMem { dst, is64, op, lhs, mem } => {
            let m = cx.r_mem(mem);
            if features.has(super::X64Features::AVX) {
                let l = cx.r(lhs);
                X64Inst::FltBinMem { dst: cx.w(dst), is64, op, lhs: l, mem: m }
            } else {
                let d = cx.prepare_tied(dst, lhs, X64RegClass::Xmm, 0);
                X64Inst::FltBinMem { dst: d, is64, op, lhs: d, mem: m }
            }
        }
        X64Inst::Fma { dst, is64, packed, acc, a, b } => {
            let ap = cx.r(a);
            let bp = cx.r(b);
            let d = cx.prepare_tied(dst, acc, X64RegClass::Xmm, (1u16 << ap.phys_num()) | (1u16 << bp.phys_num()));
            X64Inst::Fma { dst: d, is64, packed, acc: d, a: ap, b: bp }
        }
        X64Inst::FltMinMax { dst, is64, is_max, lhs, rhs } => {
            // NON-commutative (`minsd/maxsd dst, src` returns `src` on NaN or ±0.0 == ±0.0): NEVER swap!
            if features.has(super::X64Features::AVX) {
                if let Loc::Spill(rhs_off) = loc_of(rhs, alloc) {
                    let l = cx.r(lhs);
                    X64Inst::FltMinMaxMem { dst: cx.w(dst), is64, is_max, lhs: l, mem: X64Mem::Spill { off: rhs_off } }
                } else {
                    let l = cx.r(lhs);
                    let r_phys = cx.r(rhs);
                    X64Inst::FltMinMax { dst: cx.w(dst), is64, is_max, lhs: l, rhs: r_phys }
                }
            } else if let Loc::Spill(rhs_off) = loc_of(rhs, alloc) {
                let d = cx.prepare_tied(dst, lhs, X64RegClass::Xmm, 0);
                X64Inst::FltMinMaxMem { dst: d, is64, is_max, lhs: d, mem: X64Mem::Spill { off: rhs_off } }
            } else {
                let r_phys = cx.r(rhs);
                let d = cx.prepare_tied(dst, lhs, X64RegClass::Xmm, 1u16 << r_phys.phys_num());
                X64Inst::FltMinMax { dst: d, is64, is_max, lhs: d, rhs: r_phys }
            }
        }
        X64Inst::FltMinMaxMem { dst, is64, is_max, lhs, mem } => {
            let m = cx.r_mem(mem);
            if features.has(super::X64Features::AVX) {
                let l = cx.r(lhs);
                X64Inst::FltMinMaxMem { dst: cx.w(dst), is64, is_max, lhs: l, mem: m }
            } else {
                let d = cx.prepare_tied(dst, lhs, X64RegClass::Xmm, 0);
                X64Inst::FltMinMaxMem { dst: d, is64, is_max, lhs: d, mem: m }
            }
        }
        X64Inst::FltUn { dst, is64, op, src } => {
            let s = cx.r(src);
            X64Inst::FltUn { dst: cx.w_reuse_scratch_xmm(dst), is64, op, src: s }
        }
        X64Inst::UComi { is64, lhs, rhs } => {
            if let Loc::Spill(rhs_off) = loc_of(rhs, alloc) {
                X64Inst::UComiMem { is64, lhs: cx.r(lhs), mem: X64Mem::Spill { off: rhs_off } }
            } else {
                let l = cx.r(lhs);
                let r = cx.r(rhs);
                X64Inst::UComi { is64, lhs: l, rhs: r }
            }
        }
        X64Inst::UComiMem { is64, lhs, mem } => {
            let l = cx.r(lhs);
            let m = cx.r_mem(mem);
            X64Inst::UComiMem { is64, lhs: l, mem: m }
        }
        X64Inst::SetFcc { dst, op } => X64Inst::SetFcc { dst: cx.w(dst), op },
        X64Inst::IntToFlt { dst, dst_64, src_64, signed, src } => {
            let s = cx.r(src);
            X64Inst::IntToFlt { dst: cx.w(dst), dst_64, src_64, signed, src: s }
        }
        X64Inst::FltToInt { dst, dst_64, src_64, signed, src } => {
            let s = cx.r(src);
            X64Inst::FltToInt { dst: cx.w(dst), dst_64, src_64, signed, src: s }
        }
        X64Inst::FpCvt { dst, to_64, src } => {
            let s = cx.r(src);
            X64Inst::FpCvt { dst: cx.w(dst), to_64, src: s }
        }
        X64Inst::MovGprXmm { dst, src, is64, to_xmm } => {
            let s = cx.r(src);
            X64Inst::MovGprXmm { dst: cx.w(dst), src: s, is64, to_xmm }
        }

        // ---- Memory ----
        X64Inst::Load { dst, size, mem } => {
            let m = cx.r_mem(mem);
            X64Inst::Load { dst: cx.w_reuse_scratch(dst), size, mem: m }
        }
        X64Inst::Store { src, size, mem } => {
            if matches!(size, X64MemSize::U8 | X64MemSize::U16 | X64MemSize::U32 | X64MemSize::U64)
                && let Loc::Remat(RematDef::MovImm { is64, val }) = loc_of(src, alloc)
            {
                let imm_ok = match size {
                    X64MemSize::U8 => Some((val as i8) as i32),
                    X64MemSize::U16 => Some((val as i16) as i32),
                    X64MemSize::U32 => Some(val as i32),
                    X64MemSize::U64 => {
                        let s = if is64 { val as i64 } else { (val as u32) as i64 };
                        if s >= i32::MIN as i64 && s <= i32::MAX as i64 {
                            Some(s as i32)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(imm) = imm_ok {
                    X64Inst::StoreImm { size, mem: cx.r_mem(mem), imm }
                } else {
                    let s = cx.r(src);
                    let m = cx.r_mem(mem);
                    X64Inst::Store { src: s, size, mem: m }
                }
            } else {
                let s = cx.r(src);
                let m = cx.r_mem(mem);
                X64Inst::Store { src: s, size, mem: m }
            }
        }
        X64Inst::StoreImm { size, mem, imm } => X64Inst::StoreImm { size, mem: cx.r_mem(mem), imm },
        X64Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
            X64Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len }
        }
        X64Inst::MemCpy { dst, src, len } => {
            let d = cx.r(dst);
            let s = cx.r(src);
            X64Inst::MemCpy { dst: d, src: s, len }
        }
        X64Inst::Prefetch { mem, access, locality } => X64Inst::Prefetch { mem: cx.r_mem(mem), access, locality },

        // ---- Atomics ----
        X64Inst::AtomicLoad { dst, ty, ord, ptr } => {
            let p = cx.r(ptr);
            X64Inst::AtomicLoad { dst: cx.w(dst), ty, ord, ptr: p }
        }
        X64Inst::AtomicStore { ty, ord, ptr, val } => {
            let p = cx.r(ptr);
            let v = cx.r(val);
            X64Inst::AtomicStore { ty, ord, ptr: p, val: v }
        }
        X64Inst::AtomicRmw { dst, ty, op, ord, ptr, val } => {
            let p = cx.r(ptr);
            let v = cx.r(val);
            X64Inst::AtomicRmw { dst: cx.w(dst), ty, op, ord, ptr: p, val: v }
        }
        X64Inst::AtomicCas { dst_ok, ty, ord, ptr, desired } => {
            let p = cx.r(ptr);
            let d = cx.r(desired);
            X64Inst::AtomicCas { dst_ok: cx.w(dst_ok), ty, ord, ptr: p, desired: d }
        }
        X64Inst::Fence { ord } => X64Inst::Fence { ord },

        // ---- 128-bit SSE2 / SSE4.1 SIMD (`V128`) ----
        X64Inst::VecConst { dst, all_ones } => X64Inst::VecConst { dst: cx.w(dst), all_ones },
        X64Inst::VecConst128 { dst, lo, hi } => X64Inst::VecConst128 { dst: cx.w(dst), lo, hi },
        X64Inst::VecSplat { dst, elem, src } => {
            let s = cx.r(src);
            X64Inst::VecSplat { dst: cx.w(dst), elem, src: s }
        }
        X64Inst::VecBin { dst, elem, op, mut lhs, mut rhs } => {
            let has_avx = features.has(super::X64Features::AVX);
            let avx_3op = has_avx
                && !matches!(
                    op,
                    VecBinOp::MulWideLoU
                        | VecBinOp::MulWideHiU
                        | VecBinOp::MulWideLoS
                        | VecBinOp::MulWideHiS
                        | VecBinOp::CmGtU
                )
                && (op != VecBinOp::Mul || matches!(elem, crate::ir::VecElem::I16 | crate::ir::VecElem::I32));
            if matches!(
                op,
                VecBinOp::MulWideLoU
                    | VecBinOp::MulWideHiU
                    | VecBinOp::MulWideLoS
                    | VecBinOp::MulWideHiS
            ) {
                let l_phys = cx.r(lhs);
                let r_phys = cx.r(rhs);
                X64Inst::VecBin { dst: cx.w(dst), elem, op, lhs: l_phys, rhs: r_phys }
            } else if avx_3op {
                if is_commutative_vec(op) && matches!(loc_of(lhs, alloc), Loc::Spill(_)) && matches!(loc_of(rhs, alloc), Loc::Reg(_)) {
                    std::mem::swap(&mut lhs, &mut rhs);
                }
                if op == VecBinOp::CmLtS
                    && can_fold_vec_bin_mem(features, elem, VecBinOp::CmGtS)
                    && let Loc::Spill(lhs_off) = loc_of(lhs, alloc)
                    && (lhs_off & 15) == 0
                {
                    let r_phys = cx.r(rhs);
                    X64Inst::VecBinMem { dst: cx.w(dst), elem, op: VecBinOp::CmGtS, lhs: r_phys, mem: X64Mem::Spill { off: lhs_off } }
                } else if can_fold_vec_bin_mem(features, elem, op)
                    && let Loc::Spill(rhs_off) = loc_of(rhs, alloc)
                    && (rhs_off & 15) == 0
                {
                    let l_phys = cx.r(lhs);
                    X64Inst::VecBinMem { dst: cx.w(dst), elem, op, lhs: l_phys, mem: X64Mem::Spill { off: rhs_off } }
                } else {
                    let l_phys = cx.r(lhs);
                    let r_phys = cx.r(rhs);
                    X64Inst::VecBin { dst: cx.w(dst), elem, op, lhs: l_phys, rhs: r_phys }
                }
            } else {
            let swapped_2addr = (op == VecBinOp::CmLtS
                && matches!(
                    elem,
                    crate::ir::VecElem::I8
                        | crate::ir::VecElem::I16
                        | crate::ir::VecElem::I32
                        | crate::ir::VecElem::I64
                ))
                || (op == VecBinOp::CmGtS && matches!(elem, crate::ir::VecElem::F32 | crate::ir::VecElem::F64));
            if swapped_2addr {
                if op == VecBinOp::CmLtS
                    && can_fold_vec_bin_mem(features, elem, VecBinOp::CmGtS)
                    && let Loc::Spill(lhs_off) = loc_of(lhs, alloc)
                    && (lhs_off & 15) == 0
                {
                    let d = cx.prepare_tied(dst, rhs, X64RegClass::Xmm, 0);
                    X64Inst::VecBinMem { dst: d, elem, op: VecBinOp::CmGtS, lhs: d, mem: X64Mem::Spill { off: lhs_off } }
                } else {
                    let l_phys = cx.r(lhs);
                    let d = cx.prepare_tied(dst, rhs, X64RegClass::Xmm, 1u16 << l_phys.phys_num());
                    X64Inst::VecBin { dst: d, elem, op, lhs: l_phys, rhs: d }
                }
            } else {
                if is_commutative_vec(op) {
                    let dl = loc_of(dst, alloc);
                    let ll = loc_of(lhs, alloc);
                    let rl = loc_of(rhs, alloc);
                    if (dl != ll && dl == rl) || (matches!(ll, Loc::Spill(_)) && matches!(rl, Loc::Reg(_))) {
                        std::mem::swap(&mut lhs, &mut rhs);
                    }
                }
                if can_fold_vec_bin_mem(features, elem, op)
                    && let Loc::Spill(rhs_off) = loc_of(rhs, alloc)
                    && (rhs_off & 15) == 0
                {
                    let d = cx.prepare_tied(dst, lhs, X64RegClass::Xmm, 0);
                    X64Inst::VecBinMem { dst: d, elem, op, lhs: d, mem: X64Mem::Spill { off: rhs_off } }
                } else {
                    let r_phys = cx.r(rhs);
                    let d = cx.prepare_tied(dst, lhs, X64RegClass::Xmm, 1u16 << r_phys.phys_num());
                    X64Inst::VecBin { dst: d, elem, op, lhs: d, rhs: r_phys }
                }
            }
            }
        }
        X64Inst::VecBinMem { dst, elem, op, lhs, mem } => {
            let m = cx.r_mem(mem);
            if features.has(super::X64Features::AVX) {
                let l = cx.r(lhs);
                X64Inst::VecBinMem { dst: cx.w(dst), elem, op, lhs: l, mem: m }
            } else {
                let d = cx.prepare_tied(dst, lhs, X64RegClass::Xmm, 0);
                X64Inst::VecBinMem { dst: d, elem, op, lhs: d, mem: m }
            }
        }
        X64Inst::VecUn { dst, elem, op, src } => {
            let d = cx.prepare_tied(dst, src, X64RegClass::Xmm, 0);
            X64Inst::VecUn { dst: d, elem, op, src: d }
        }
        X64Inst::VecBsl { dst, mask, tval, fval } => {
            let m_phys = cx.r(mask);
            let t_phys = cx.r(tval);
            let d = cx.prepare_tied(
                dst,
                fval,
                X64RegClass::Xmm,
                (1u16 << m_phys.phys_num()) | (1u16 << t_phys.phys_num()),
            );
            X64Inst::VecBsl { dst: d, mask: m_phys, tval: t_phys, fval: d }
        }
        X64Inst::VecBlendv { dst, fval, tval } => {
            if features.has(super::X64Features::AVX) {
                let fv = cx.r(fval);
                let tv = cx.r(tval);
                X64Inst::VecBlendv { dst: cx.w(dst), fval: fv, tval: tv }
            } else {
                let t_phys = cx.r(tval);
                // Bit 0 (`XMM0`) is in conflict_mask so `prepare_tied` never overwrites `XMM0`'s implicit mask before `pblendvb`!
                let d = cx.prepare_tied(dst, fval, X64RegClass::Xmm, (1u16 << t_phys.phys_num()) | 1u16);
                X64Inst::VecBlendv { dst: d, fval: d, tval: t_phys }
            }
        }
        X64Inst::VecExtract { dst, elem, vec, lane } => {
            let v = cx.r(vec);
            X64Inst::VecExtract { dst: cx.w(dst), elem, vec: v, lane }
        }
        X64Inst::VecInsert { dst, elem, vec, lane, val } => {
            let v_phys = cx.r(val);
            let conflict = if matches!(elem, crate::ir::VecElem::F32 | crate::ir::VecElem::F64) {
                1u16 << v_phys.phys_num()
            } else {
                0
            };
            let d = cx.prepare_tied(dst, vec, X64RegClass::Xmm, conflict);
            X64Inst::VecInsert { dst: d, elem, vec: d, lane, val: v_phys }
        }
        X64Inst::VecReduceAdd { dst, elem, vec } => {
            let v = cx.r(vec);
            X64Inst::VecReduceAdd { dst: cx.w(dst), elem, vec: v }
        }
        X64Inst::VecAnyTrue { dst, vec, is_mask } => {
            let v = cx.r(vec);
            X64Inst::VecAnyTrue { dst: cx.w(dst), vec: v, is_mask }
        }
        X64Inst::VecFirstTrue { dst, elem, mask } => {
            let m = cx.r(mask);
            X64Inst::VecFirstTrue { dst: cx.w(dst), elem, mask: m }
        }
        X64Inst::VecTbl { dst, table, idx, idx_lt16 } => {
            if idx_lt16 && features.has(super::X64Features::AVX) {
                let t_phys = cx.r(table);
                let i_phys = cx.r(idx);
                X64Inst::VecTbl { dst: cx.w(dst), table: t_phys, idx: i_phys, idx_lt16 }
            } else {
                let i_phys = cx.r(idx);
                let d = cx.prepare_tied(dst, table, X64RegClass::Xmm, 1u16 << i_phys.phys_num());
                X64Inst::VecTbl { dst: d, table: d, idx: i_phys, idx_lt16 }
            }
        }
        X64Inst::VecUnpackLo64 { dst, lo, hi } => {
            if features.has(super::X64Features::AVX) {
                let l_phys = cx.r(lo);
                let h_phys = cx.r(hi);
                X64Inst::VecUnpackLo64 { dst: cx.w(dst), lo: l_phys, hi: h_phys }
            } else {
                let h_phys = cx.r(hi);
                let d = cx.prepare_tied(dst, lo, X64RegClass::Xmm, 1u16 << h_phys.phys_num());
                X64Inst::VecUnpackLo64 { dst: d, lo: d, hi: h_phys }
            }
        }
        X64Inst::VecAndNot { dst, not_lhs, rhs } => {
            if features.has(super::X64Features::AVX) {
                let n_phys = cx.r(not_lhs);
                let r_phys = cx.r(rhs);
                X64Inst::VecAndNot { dst: cx.w(dst), not_lhs: n_phys, rhs: r_phys }
            } else {
                let r_phys = cx.r(rhs);
                let d = cx.prepare_tied(dst, not_lhs, X64RegClass::Xmm, 1u16 << r_phys.phys_num());
                X64Inst::VecAndNot { dst: d, not_lhs: d, rhs: r_phys }
            }
        }
        X64Inst::VecRot32Imm { dst, src, ror_amt, pshufb } => {
            let k = ror_amt & 31;
            if features.has(super::X64Features::AVX) || (!pshufb && k == 16) || k == 0 {
                let s = cx.r(src);
                X64Inst::VecRot32Imm { dst: cx.w_reuse_scratch_xmm(dst), src: s, ror_amt, pshufb }
            } else {
                // Non-AVX 2-address `pshufb` / `psrld+pslld+por`: tie `dst == src` via `prepare_tied` so spilled
                // rotations need at most 1 temp (0 when `dst` is in a reg!) and expose explicit `Mov` to `peep`!
                let d = cx.prepare_tied(dst, src, X64RegClass::Xmm, 0);
                X64Inst::VecRot32Imm { dst: d, src: d, ror_amt, pshufb }
            }
        }

        // ---- Calls & Control Flow ----
        X64Inst::Call { target: X64CallTarget::Indirect(v), .. } => {
            let p = cx.r(v);
            let X64Inst::Call { target, .. } = &mut inst else { unreachable!() };
            *target = X64CallTarget::Indirect(p);
            inst
        }
        X64Inst::Call { .. } => inst,
        X64Inst::TailCall { target, arg_gpr_mask, arg_xmm_mask } => {
            // Epilogue restores callee-saved GPRs (`RBX, R12..R15, RBP`) BEFORE `jmp target`!
            // Reload spilled/remat targets (and move callee-saved/arg targets) directly into `SCRATCH_GPR` (`R11`)
            // so `TailCall` never allocates an emergency temp or emits unreachable post-terminator restores!
            let target = match target {
                X64CallTarget::Indirect(v) => match loc_of(v, alloc) {
                    Loc::Reg(pn) => {
                        let unsafe_for_tail = callee_saved_bit(pn).is_some()
                            || pn == RBP
                            || pn == RSP
                            || (arg_gpr_mask & (1u16 << pn)) != 0;
                        if unsafe_for_tail && pn != SCRATCH_GPR {
                            cx.pre.push(X64Inst::Mov {
                                dst: X64Reg::phys(SCRATCH_GPR),
                                src: X64Reg::phys(pn),
                                class: X64RegClass::Gpr,
                            });
                            X64CallTarget::Indirect(X64Reg::phys(SCRATCH_GPR))
                        } else {
                            X64CallTarget::Indirect(X64Reg::phys(pn))
                        }
                    }
                    Loc::Spill(off) => {
                        cx.pre.push(X64Inst::Load {
                            dst: X64Reg::phys(SCRATCH_GPR),
                            size: X64MemSize::U64,
                            mem: X64Mem::Spill { off },
                        });
                        X64CallTarget::Indirect(X64Reg::phys(SCRATCH_GPR))
                    }
                    Loc::Remat(rd) => {
                        emit_remat(SCRATCH_GPR, rd, &mut cx.pre);
                        X64CallTarget::Indirect(X64Reg::phys(SCRATCH_GPR))
                    }
                },
                other => other,
            };
            X64Inst::TailCall { target, arg_gpr_mask, arg_xmm_mask }
        }
        X64Inst::Jmp(t) => X64Inst::Jmp(t),
        X64Inst::Jcc { cc, target } => X64Inst::Jcc { cc, target },
        X64Inst::JmpFcc { op, target } => X64Inst::JmpFcc { op, target },
        X64Inst::JmpTable { idx, tmp, targets } => {
            // Reload spilled/remat `idx` directly into `SCRATCH_GPR` (`R11`) instead of calling `cx.r(idx)`:
            // `JmpTable` is an unconditional terminator so any emergency temp `post_restore` emitted after it
            // would be 100% unreachable, leaving the borrowed live GPR permanently clobbered in every target!
            // `emit::expand` explicitly reads `idx` into `tmp` (or pushed `t`) BEFORE loading the jump table into `R11`.
            let idx_phys = match loc_of(idx, alloc) {
                Loc::Reg(r) => X64Reg::phys(r),
                Loc::Spill(off) => {
                    cx.pre.push(X64Inst::Load {
                        dst: X64Reg::phys(SCRATCH_GPR),
                        size: X64MemSize::U64,
                        mem: X64Mem::Spill { off },
                    });
                    X64Reg::phys(SCRATCH_GPR)
                }
                Loc::Remat(rd) => {
                    emit_remat(SCRATCH_GPR, rd, &mut cx.pre);
                    X64Reg::phys(SCRATCH_GPR)
                }
            };
            X64Inst::JmpTable { idx: idx_phys, tmp, targets }
        }
        X64Inst::Ret { ret_gpr_mask, ret_xmm_mask } => X64Inst::Ret { ret_gpr_mask, ret_xmm_mask },
        X64Inst::Trap => X64Inst::Trap,
    };

    cx.flush(rewritten, out);
}

/// Computes block-exit liveness of fixed physical registers (e.g., landing-pad `RAX`/`RDX` or cross-block ABI regs)
/// before virtual-to-physical rewriting so per-instruction dead-register borrowing never clobbers a live physical reg.
fn compute_fixed_phys_live_out(mf: &X64Func) -> (Vec<u16>, Vec<u16>) {
    let nb = mf.blocks.len();
    let mut use_g = vec![0u16; nb];
    let mut def_g = vec![0u16; nb];
    let mut use_x = vec![0u16; nb];
    let mut def_x = vec![0u16; nb];
    let mut lpads: Vec<usize> = Vec::new();
    for (bi, blk) in mf.blocks.iter().enumerate() {
        let (mut ug, mut dg, mut ux, mut dx) = (0u16, 0u16, 0u16, 0u16);
        for inst in &blk.insts {
            if let X64Inst::Call { lpad: Some(lp), .. } = *inst {
                lpads.push(lp as usize);
            }
            for_each_phys_use(inst, |is_gpr, r| {
                let b = 1u16 << r;
                if is_gpr {
                    ug |= b & !dg;
                } else {
                    ux |= b & !dx;
                }
            });
            for_each_phys_def(inst, |is_gpr, r| {
                let b = 1u16 << r;
                if is_gpr {
                    dg |= b;
                } else {
                    dx |= b;
                }
            });
            dg |= inst.clobber_gpr_mask();
            dx |= inst.clobber_xmm_mask();
        }
        use_g[bi] = ug;
        def_g[bi] = dg;
        use_x[bi] = ux;
        def_x[bi] = dx;
    }
    for lp in lpads {
        if lp < nb {
            use_g[lp] |= (1u16 << RAX) | (1u16 << RDX);
        }
    }
    let mut in_g = use_g.clone();
    let mut out_g = vec![0u16; nb];
    let mut in_x = use_x.clone();
    let mut out_x = vec![0u16; nb];
    let mut converged = false;
    for _ in 0..32 {
        let mut ch = false;
        for bi in (0..nb).rev() {
            let (mut og, mut ox) = (0u16, 0u16);
            for &s in &mf.blocks[bi].succs {
                let si = s as usize;
                if si < nb {
                    og |= in_g[si];
                    ox |= in_x[si];
                }
            }
            for inst in &mf.blocks[bi].insts {
                if let X64Inst::Call { lpad: Some(lp), .. } = *inst {
                    let li = lp as usize;
                    if li < nb {
                        og |= in_g[li];
                        ox |= in_x[li];
                    }
                }
            }
            let ng = use_g[bi] | (og & !def_g[bi]);
            let nx = use_x[bi] | (ox & !def_x[bi]);
            if og != out_g[bi] || ng != in_g[bi] || ox != out_x[bi] || nx != in_x[bi] {
                out_g[bi] = og;
                in_g[bi] = ng;
                out_x[bi] = ox;
                in_x[bi] = nx;
                ch = true;
            }
        }
        if !ch {
            converged = true;
            break;
        }
    }
    if !converged {
        out_g.fill(0xFFFF);
        out_x.fill(0xFFFF);
    }
    (out_g, out_x)
}

/// Returns `(use_gpr, def_gpr, use_xmm, def_xmm)` physical masks for pre-rewrite instruction `inst` given `alloc`.
fn inst_alloc_phys_rw(inst: &X64Inst, alloc: &[Option<Loc>], classes: &[X64RegClass]) -> (u16, u16, u16, u16) {
    let (mut ug, mut dg, mut ux, mut dx) = (0u16, 0u16, 0u16, 0u16);
    if let X64Inst::ParCopy(moves) = inst {
        for m in moves {
            if let Loc::Reg(r) = loc_of(m.src, alloc) {
                if m.class == X64RegClass::Gpr {
                    ug |= 1u16 << r;
                } else {
                    ux |= 1u16 << r;
                }
            }
            if let Loc::Reg(r) = loc_of(m.dst, alloc) {
                if m.class == X64RegClass::Gpr {
                    dg |= 1u16 << r;
                } else {
                    dx |= 1u16 << r;
                }
            }
        }
        return (ug, dg, ux, dx);
    }
    for_each_phys_use(inst, |is_gpr, r| {
        if is_gpr {
            ug |= 1u16 << r;
        } else {
            ux |= 1u16 << r;
        }
    });
    for_each_phys_def(inst, |is_gpr, r| {
        if is_gpr {
            dg |= 1u16 << r;
        } else {
            dx |= 1u16 << r;
        }
    });
    inst.for_each_use(|v| {
        if !v.is_phys() && v.is_valid() && let Some(Loc::Reg(r)) = alloc[v.index()] {
            if classes[v.index()] == X64RegClass::Gpr {
                ug |= 1u16 << r;
            } else {
                ux |= 1u16 << r;
            }
        }
    });
    inst.for_each_def(|v| {
        if !v.is_phys() && v.is_valid() && let Some(Loc::Reg(r)) = alloc[v.index()] {
            if classes[v.index()] == X64RegClass::Gpr {
                dg |= 1u16 << r;
            } else {
                dx |= 1u16 << r;
            }
        }
    });
    dg |= inst.clobber_gpr_mask();
    dx |= inst.clobber_xmm_mask();
    (ug, dg, ux, dx)
}

#[inline]
fn mem_size_bytes(sz: X64MemSize) -> i32 {
    match sz {
        X64MemSize::U8 | X64MemSize::S8 => 1,
        X64MemSize::U16 | X64MemSize::S16 => 2,
        X64MemSize::U32 | X64MemSize::S32 | X64MemSize::F32 => 4,
        X64MemSize::U64 | X64MemSize::F64 => 8,
        X64MemSize::V128 => 16,
    }
}

/// If `inst` references an `X64Mem::Spill { off }`, returns `(off, byte_len, is_write, is_clean_u64_promotable)`.
fn spill_access_info(inst: &X64Inst) -> Option<(i32, i32, bool, bool)> {
    match *inst {
        X64Inst::Load { size, mem: X64Mem::Spill { off }, .. } => {
            Some((off, mem_size_bytes(size), false, size == X64MemSize::U64))
        }
        X64Inst::Store { size, mem: X64Mem::Spill { off }, .. } => {
            Some((off, mem_size_bytes(size), true, size == X64MemSize::U64))
        }
        X64Inst::CmpMem { is64, mem: X64Mem::Spill { off }, .. } => Some((off, if is64 { 8 } else { 4 }, false, is64)),
        X64Inst::CmpMemImm { size, mem: X64Mem::Spill { off }, .. } => {
            Some((off, mem_size_bytes(size), false, size == X64MemSize::U64))
        }
        X64Inst::AluMem { is64, mem: X64Mem::Spill { off }, .. } => Some((off, if is64 { 8 } else { 4 }, false, is64)),
        X64Inst::CMovMem { is64, mem: X64Mem::Spill { off }, .. } => {
            Some((off, if is64 { 8 } else { 4 }, false, is64))
        }
        X64Inst::Lea { mem: X64Mem::Spill { off }, .. } => Some((off, 8, false, false)),
        X64Inst::AluToMem { size, mem: X64Mem::Spill { off }, .. }
        | X64Inst::AluToMemImm { size, mem: X64Mem::Spill { off }, .. }
        | X64Inst::StoreImm { size, mem: X64Mem::Spill { off }, .. } => Some((off, mem_size_bytes(size), true, false)),
        X64Inst::TestMemImm { size, mem: X64Mem::Spill { off }, .. } => {
            Some((off, mem_size_bytes(size), false, false))
        }
        X64Inst::ImulMem { is64, mem: X64Mem::Spill { off }, .. }
        | X64Inst::ImulMemImm { is64, mem: X64Mem::Spill { off }, .. }
        | X64Inst::FltBinMem { is64, mem: X64Mem::Spill { off }, .. }
        | X64Inst::FltMinMaxMem { is64, mem: X64Mem::Spill { off }, .. }
        | X64Inst::UComiMem { is64, mem: X64Mem::Spill { off }, .. } => {
            Some((off, if is64 { 8 } else { 4 }, false, false))
        }
        X64Inst::VecBinMem { mem: X64Mem::Spill { off }, .. } => Some((off, 16, false, false)),
        X64Inst::Prefetch { mem: X64Mem::Spill { off }, .. } => Some((off, 8, false, false)),
        _ => None,
    }
}

fn can_redirect_from(blk: &super::mir::X64Block, target: u32) -> bool {
    !blk.insts.iter().any(|i| match *i {
        X64Inst::JmpTable { .. } => true,
        X64Inst::Call { lpad: Some(lp), .. } => lp == target,
        _ => false,
    })
}

fn redirect_block_edge(blk: &mut super::mir::X64Block, old_t: u32, new_t: u32) {
    let mut patched = false;
    for inst in &mut blk.insts {
        match inst {
            X64Inst::Jmp(tgt) | X64Inst::Jcc { target: tgt, .. } | X64Inst::JmpFcc { target: tgt, .. }
                if *tgt == old_t =>
            {
                *tgt = new_t;
                patched = true;
            }
            _ => {}
        }
    }
    if !patched && blk.succs.contains(&old_t) {
        blk.insts.push(X64Inst::Jmp(new_t));
    }
    for s in &mut blk.succs {
        if *s == old_t {
            *s = new_t;
        }
    }
}

/// Promotes `U64` spill slots accessed inside compact call-free hot loop cycles into dead borrowable GPRs
/// (caller-saved or already-saved callee-saved), loading on cycle entry edges and storing back on exit edges
/// for written slots. Eliminates inner-loop stack traffic when outer loop variables were evicted by cold/nested
/// high-pressure regions elsewhere in the same function (e.g. `memmem::searcher_kind_sse2`, `bstr::utf8::fast`).
fn promote_hot_loop_spills(mf: &mut X64Func, borrowable_gpr: u16) {
    if mf.blocks.len() < 2 || mf.blocks.len() > 2048 {
        return;
    }
    if !mf.blocks.iter().any(|b| {
        b.loop_depth >= 1 && !b.is_cold && b.insts.iter().any(|i| spill_access_info(i).is_some())
    }) {
        return;
    }

    let mut claimed: Vec<bool> = vec![false; mf.blocks.len()];
    for _round in 0..4 {
        let nb = mf.blocks.len();
        if claimed.len() < nb {
            claimed.resize(nb, true); // Never re-enter newly synthesized entry/exit stubs.
        }

        // 1. Exact physical GPR liveness + touched mask + landing pads + predecessors on current `mf`.
        let mut is_lpad = vec![false; nb];
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
        let mut use_g = vec![0u16; nb];
        let mut def_g = vec![0u16; nb];
        let mut touched_g = vec![0u16; nb];
        let mut bad_blk = vec![false; nb];
        for (bi, blk) in mf.blocks.iter().enumerate() {
            if blk.is_cold || blk.insts.len() > 64 {
                bad_blk[bi] = true;
            }
            for &s in &blk.succs {
                let si = s as usize;
                if si < nb {
                    preds[si].push(bi);
                }
            }
            let (mut ug, mut dg, mut tg) = (0u16, 0u16, 0u16);
            for inst in &blk.insts {
                match *inst {
                    X64Inst::Call { lpad, .. } => {
                        bad_blk[bi] = true;
                        if let Some(lp) = lpad {
                            let li = lp as usize;
                            if li < nb {
                                is_lpad[li] = true;
                                preds[li].push(bi);
                            }
                        }
                    }
                    X64Inst::TailCall { .. }
                    | X64Inst::Ret { .. }
                    | X64Inst::Trap
                    | X64Inst::ParCopy(_) => {
                        bad_blk[bi] = true;
                    }
                    X64Inst::JmpTable { ref targets, .. } => {
                        bad_blk[bi] = true;
                        for &t in targets {
                            let ti = t as usize;
                            if ti < nb {
                                preds[ti].push(bi);
                            }
                        }
                    }
                    _ => {}
                }
                let (rm, wm) = super::check::phys_rw_masks(inst, true);
                let clob = super::check::clobbers(inst) as u16;
                let r = rm as u16;
                let w = wm as u16 | clob;
                ug |= r & !dg;
                dg |= w;
                tg |= r | w;
            }
            use_g[bi] = ug;
            def_g[bi] = dg;
            touched_g[bi] = tg;
        }
        for bi in 0..nb {
            if is_lpad[bi] {
                bad_blk[bi] = true;
                use_g[bi] |= (1u16 << RAX) | (1u16 << RDX);
            }
            preds[bi].sort_unstable();
            preds[bi].dedup();
        }
        let mut live_in = use_g.clone();
        let mut live_out = vec![0u16; nb];
        let mut converged = false;
        for _ in 0..64 {
            let mut ch = false;
            for bi in (0..nb).rev() {
                let mut out = 0u16;
                for &s in &mf.blocks[bi].succs {
                    let si = s as usize;
                    if si < nb {
                        out |= live_in[si];
                    }
                }
                for inst in &mf.blocks[bi].insts {
                    if let X64Inst::Call { lpad: Some(lp), .. } = *inst {
                        let li = lp as usize;
                        if li < nb {
                            out |= live_in[li];
                        }
                    }
                }
                let nin = use_g[bi] | (out & !def_g[bi]);
                if out != live_out[bi] || nin != live_in[bi] {
                    live_out[bi] = out;
                    live_in[bi] = nin;
                    ch = true;
                }
            }
            if !ch {
                converged = true;
                break;
            }
        }
        if !converged {
            return;
        }

        // 2. Find the first unclaimed compact call-free hot cycle (`1..=6` blocks) that has promotable spills and
        //    at least one dead borrowable GPR across the entire cycle.
        let mut did_promote = false;
        for h in 1..nb {
            if claimed[h] || bad_blk[h] || mf.blocks[h].loop_depth == 0 {
                continue;
            }
            if !mf.blocks[h].insts.iter().any(|i| spill_access_info(i).is_some_and(|x| x.3)) {
                continue;
            }
            let depth = mf.blocks[h].loop_depth;
            // Bounded BFS for the shortest eligible cycle `h -> ... -> h` (`<= 6` blocks).
            let mut parent = vec![usize::MAX; nb];
            let mut dist = vec![u8::MAX; nb];
            let mut queue: Vec<usize> = Vec::with_capacity(16);
            dist[h] = 0;
            queue.push(h);
            let mut qi = 0usize;
            let mut latch: Option<usize> = None;
            while qi < queue.len() && latch.is_none() {
                let u = queue[qi];
                qi += 1;
                if dist[u] >= 5 {
                    continue;
                }
                for &s in &mf.blocks[u].succs {
                    let v = s as usize;
                    if v == h {
                        latch = Some(u);
                        break;
                    }
                    if v < nb
                        && v != 0
                        && !claimed[v]
                        && !bad_blk[v]
                        && mf.blocks[v].loop_depth == depth
                        && dist[v] == u8::MAX
                    {
                        dist[v] = dist[u] + 1;
                        parent[v] = u;
                        queue.push(v);
                    }
                }
            }
            let cycle: Vec<usize> = if let Some(mut cur) = latch {
                let mut c = vec![cur];
                while cur != h {
                    cur = parent[cur];
                    c.push(cur);
                }
                c.reverse();
                c
            } else {
                // Phase B: compact call-free multi-depth natural loop body rooted at `h` (`<= 16` blocks,
                // e.g. `hashbrown` lookup loop containing inner probe + bitmask loops!).
                let mut in_fwd = vec![false; nb];
                let mut fwd = vec![h];
                in_fwd[h] = true;
                let mut fi = 0usize;
                let mut overflow = false;
                while fi < fwd.len() {
                    let u = fwd[fi];
                    fi += 1;
                    for &s in &mf.blocks[u].succs {
                        let v = s as usize;
                        if v < nb
                            && v != 0
                            && !claimed[v]
                            && !bad_blk[v]
                            && mf.blocks[v].loop_depth >= depth
                            && !in_fwd[v]
                        {
                            in_fwd[v] = true;
                            fwd.push(v);
                            if fwd.len() > 20 {
                                overflow = true;
                                break;
                            }
                        }
                    }
                    if overflow {
                        break;
                    }
                }
                if overflow {
                    continue;
                }
                // Keep only blocks in `fwd` that can reach `h` back (actual loop body).
                let mut in_rev = vec![false; nb];
                let mut rev: Vec<usize> = Vec::with_capacity(fwd.len());
                for &p in &preds[h] {
                    if in_fwd[p] && !in_rev[p] {
                        in_rev[p] = true;
                        rev.push(p);
                    }
                }
                let mut ri = 0usize;
                while ri < rev.len() {
                    let u = rev[ri];
                    ri += 1;
                    if u == h {
                        continue;
                    }
                    for &p in &preds[u] {
                        if in_fwd[p] && !in_rev[p] {
                            in_rev[p] = true;
                            rev.push(p);
                        }
                    }
                }
                if !in_rev[h] || rev.len() > 16 {
                    continue;
                }
                rev.sort_unstable();
                rev
            };
            let mut in_cycle = vec![false; nb];
            for &b in &cycle {
                in_cycle[b] = true;
            }

            // Collect dead borrowable GPRs across the entire cycle.
            let mut busy = 0u16;
            for &b in &cycle {
                busy |= live_in[b] | live_out[b] | touched_g[b];
            }
            let free_gprs = borrowable_gpr & !busy;
            if free_gprs == 0 {
                continue;
            }

            // Collect entry edges `(p -> t)` (`p ∉ cycle, t ∈ cycle`) and exit edges `(u -> w)`.
            let mut entry_edges: Vec<(usize, usize)> = Vec::new();
            let mut exit_edges: Vec<(usize, usize)> = Vec::new();
            let mut ok_edges = true;
            for &t in &cycle {
                for &p in &preds[t] {
                    if !in_cycle[p] {
                        if !can_redirect_from(&mf.blocks[p], t as u32) {
                            ok_edges = false;
                            break;
                        }
                        entry_edges.push((p, t));
                    }
                }
                if !ok_edges {
                    break;
                }
                for &s in &mf.blocks[t].succs {
                    let w = s as usize;
                    if w < nb && !in_cycle[w] {
                        exit_edges.push((t, w));
                    }
                }
            }
            if !ok_edges || entry_edges.is_empty() {
                continue;
            }
            entry_edges.sort_unstable();
            entry_edges.dedup();
            exit_edges.sort_unstable();
            exit_edges.dedup();

            // Gather candidate `U64` spill slots accessed inside `cycle`.
            let mut cands: Vec<(i32, u32, bool)> = Vec::new(); // (off, ref_cnt, is_written)
            let mut bad_offs: Vec<i32> = Vec::new();
            for &b in &cycle {
                for inst in &mf.blocks[b].insts {
                    if let Some((off, len, is_write, is_clean)) = spill_access_info(inst) {
                        if !is_clean || len != 8 || (off & 7) != 0 {
                            bad_offs.push(off);
                            continue;
                        }
                        if let Some(slot) = cands.iter_mut().find(|c| c.0 == off) {
                            slot.1 += 1;
                            slot.2 |= is_write;
                        } else {
                            cands.push((off, 1, is_write));
                        }
                    }
                }
            }
            cands.retain(|c| !bad_offs.contains(&c.0));
            if cands.is_empty() {
                continue;
            }

            // Disqualify any candidate offset that overlaps a non-8B or misaligned spill access anywhere in `mf`.
            let mut valid = vec![true; cands.len()];
            for blk in &mf.blocks {
                for inst in &blk.insts {
                    if let Some((off, len, _, _)) = spill_access_info(inst) {
                        for (ci, &(coff, _, _)) in cands.iter().enumerate() {
                            if valid[ci] && off < coff + 8 && off + len > coff && !(off == coff && len == 8) {
                                valid[ci] = false;
                            }
                        }
                    }
                }
            }
            let mut filtered: Vec<(i32, u32, bool)> =
                cands.into_iter().enumerate().filter(|&(i, _)| valid[i]).map(|(_, c)| c).collect();
            if filtered.is_empty() {
                continue;
            }
            filtered.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)).then_with(|| a.0.cmp(&b.0)));
            filtered.truncate(16);

            // Forward must-def dataflow on the `<= 16` candidate spill offsets: require every promoted slot to be
            // guaranteed defined on EVERY entry predecessor `p` (matches `x64/check.rs` 100%!).
            let mut def_in: Vec<Option<u16>> = vec![None; nb];
            let mut def_out: Vec<Option<u16>> = vec![None; nb];
            def_in[0] = Some(0);
            let mut work = vec![0usize];
            while let Some(bi) = work.pop() {
                let mut cur = def_in[bi].unwrap();
                for inst in &mf.blocks[bi].insts {
                    if let X64Inst::Call { lpad: Some(lp), .. } = *inst {
                        let li = lp as usize;
                        if li < nb {
                            let next = match def_in[li] {
                                None => Some(cur),
                                Some(old) => Some(old & cur),
                            };
                            if next != def_in[li] {
                                def_in[li] = next;
                                work.push(li);
                            }
                        }
                    }
                    if let Some((off, 8, true, true)) = spill_access_info(inst)
                        && let Some(k) = filtered.iter().position(|c| c.0 == off)
                    {
                        cur |= 1u16 << k;
                    }
                }
                def_out[bi] = Some(cur);
                for &s in &mf.blocks[bi].succs {
                    let si = s as usize;
                    if si < nb {
                        let next = match def_in[si] {
                            None => Some(cur),
                            Some(old) => Some(old & cur),
                        };
                        if next != def_in[si] {
                            def_in[si] = next;
                            work.push(si);
                        }
                    }
                }
                for inst in &mf.blocks[bi].insts {
                    if let X64Inst::JmpTable { ref targets, .. } = *inst {
                        for &t in targets {
                            let ti = t as usize;
                            if ti < nb {
                                let next = match def_in[ti] {
                                    None => Some(cur),
                                    Some(old) => Some(old & cur),
                                };
                                if next != def_in[ti] {
                                    def_in[ti] = next;
                                    work.push(ti);
                                }
                            }
                        }
                    }
                }
            }

            let mut entry_must_def = u16::MAX;
            let mut all_entries_reachable = true;
            for &(p, _) in &entry_edges {
                if let Some(m) = def_out[p] {
                    entry_must_def &= m;
                } else {
                    all_entries_reachable = false;
                    break;
                }
            }
            if !all_entries_reachable {
                continue;
            }

            let mut avail_regs: Vec<u8> = Vec::with_capacity(13);
            for &r in CALLER_GPRS {
                if (free_gprs & (1u16 << r)) != 0 {
                    avail_regs.push(r);
                }
            }
            for &r in CALLEE_GPRS {
                if (free_gprs & (1u16 << r)) != 0 {
                    avail_regs.push(r);
                }
            }

            let mut promoted: Vec<(i32, u8, bool)> = Vec::new(); // (off, phys_reg, is_written)
            for (k, &(off, _, is_written)) in filtered.iter().enumerate() {
                if (entry_must_def & (1u16 << k)) == 0 {
                    continue;
                }
                if promoted.len() >= avail_regs.len() {
                    break;
                }
                promoted.push((off, avail_regs[promoted.len()], is_written));
            }
            if promoted.is_empty() {
                continue;
            }

            // 3. Apply the promotion cleanly:
            //    (a) Entry loads on every `(p -> t)` edge entering `cycle`.
            for &(p, t) in &entry_edges {
                let single_jmp_pred = mf.blocks[p].succs.len() == 1
                    && mf.blocks[p].succs[0] as usize == t
                    && matches!(mf.blocks[p].insts.last(), Some(X64Inst::Jmp(tgt)) if *tgt == t as u32)
                    && !mf.blocks[p]
                        .insts
                        .iter()
                        .any(|i| matches!(i, X64Inst::Call { lpad: Some(_), .. }));
                if single_jmp_pred {
                    let jmp = mf.blocks[p].insts.pop().unwrap();
                    for &(off, r, _) in &promoted {
                        mf.blocks[p].insts.push(X64Inst::Load {
                            dst: X64Reg::phys(r),
                            size: X64MemSize::U64,
                            mem: X64Mem::Spill { off },
                        });
                    }
                    mf.blocks[p].insts.push(jmp);
                } else {
                    let stub_id = mf.blocks.len() as u32;
                    let mut insts = Vec::with_capacity(promoted.len() + 1);
                    for &(off, r, _) in &promoted {
                        insts.push(X64Inst::Load {
                            dst: X64Reg::phys(r),
                            size: X64MemSize::U64,
                            mem: X64Mem::Spill { off },
                        });
                    }
                    insts.push(X64Inst::Jmp(t as u32));
                    let stub_depth = mf.blocks[p].loop_depth.min(mf.blocks[t].loop_depth);
                    mf.blocks.push(super::mir::X64Block {
                        insts,
                        succs: vec![t as u32],
                        loop_depth: stub_depth,
                        is_cold: mf.blocks[p].is_cold,
                    });
                    redirect_block_edge(&mut mf.blocks[p], t as u32, stub_id);
                }
            }

            //    (b) Exit stores on every `(u -> w)` edge leaving `cycle` for written spill slots.
            if promoted.iter().any(|p| p.2) {
                for &(u, w) in &exit_edges {
                    let stub_id = mf.blocks.len() as u32;
                    let mut insts = Vec::with_capacity(promoted.len() + 1);
                    for &(off, r, is_written) in &promoted {
                        if is_written {
                            insts.push(X64Inst::Store {
                                src: X64Reg::phys(r),
                                size: X64MemSize::U64,
                                mem: X64Mem::Spill { off },
                            });
                        }
                    }
                    insts.push(X64Inst::Jmp(w as u32));
                    let stub_depth = mf.blocks[u].loop_depth.min(mf.blocks[w].loop_depth);
                    mf.blocks.push(super::mir::X64Block {
                        insts,
                        succs: vec![w as u32],
                        loop_depth: stub_depth,
                        is_cold: mf.blocks[w].is_cold,
                    });
                    redirect_block_edge(&mut mf.blocks[u], w as u32, stub_id);
                }
            }

            //    (c) Rewrite all promoted spill accesses inside `cycle` to pure register ops (`peep.rs` folds Movs!).
            let lookup = |off: i32| promoted.iter().find(|p| p.0 == off).map(|p| X64Reg::phys(p.1));
            for &b in &cycle {
                claimed[b] = true;
                let old = std::mem::take(&mut mf.blocks[b].insts);
                let mut out = Vec::with_capacity(old.len());
                for inst in old {
                    match inst {
                        X64Inst::Load { dst, size: X64MemSize::U64, mem: X64Mem::Spill { off } }
                            if let Some(pr) = lookup(off) =>
                        {
                            if dst != pr {
                                out.push(X64Inst::Mov { dst, src: pr, class: X64RegClass::Gpr });
                            }
                        }
                        X64Inst::Store { src, size: X64MemSize::U64, mem: X64Mem::Spill { off } }
                            if let Some(pr) = lookup(off) =>
                        {
                            if src != pr {
                                out.push(X64Inst::Mov { dst: pr, src, class: X64RegClass::Gpr });
                            }
                        }
                        X64Inst::CmpMem { is64: true, lhs, mem: X64Mem::Spill { off } }
                            if let Some(pr) = lookup(off) =>
                        {
                            out.push(X64Inst::Cmp { is64: true, lhs, rhs: pr });
                        }
                        X64Inst::CmpMemImm { size: X64MemSize::U64, mem: X64Mem::Spill { off }, imm }
                            if let Some(pr) = lookup(off) =>
                        {
                            out.push(X64Inst::CmpImm { is64: true, lhs: pr, imm });
                        }
                        X64Inst::AluMem { dst, is64: true, op, lhs, mem: X64Mem::Spill { off } }
                            if let Some(pr) = lookup(off) =>
                        {
                            out.push(X64Inst::Alu { dst, is64: true, op, lhs, rhs: pr });
                        }
                        X64Inst::CMovMem { dst, is64: true, cc, fval, mem: X64Mem::Spill { off } }
                            if let Some(pr) = lookup(off) =>
                        {
                            out.push(X64Inst::CMov { dst, is64: true, cc, fval, tval: pr });
                        }
                        other => out.push(other),
                    }
                }
                mf.blocks[b].insts = out;
            }
            did_promote = true;
            break;
        }
        if !did_promote {
            break;
        }
    }
}

/// If `inst` is a clean 16B-aligned `V128` spill access, returns `(off, is_write)`.
#[inline]
fn xmm_spill_access_info(inst: &X64Inst) -> Option<(i32, bool)> {
    match *inst {
        X64Inst::Load { size: X64MemSize::V128, mem: X64Mem::Spill { off }, .. } if (off & 15) == 0 => {
            Some((off, false))
        }
        X64Inst::Store { size: X64MemSize::V128, mem: X64Mem::Spill { off }, .. } if (off & 15) == 0 => {
            Some((off, true))
        }
        X64Inst::VecBinMem { mem: X64Mem::Spill { off }, .. } if (off & 15) == 0 => Some((off, false)),
        _ => None,
    }
}

/// Promotes 16B-aligned `V128` XMM spill slots accessed inside compact call-free hot loop cycles into dead
/// caller-saved XMM registers (`xmm0..xmm14`, zero prologue/epilogue cost!), loading on entry edges and storing
/// back on exit edges for written slots. Eliminates inner-loop `[rsp + off]` reloads for XMM needles/masks/state
/// that were spilled by outer/cold calls (SysV AMD64 has zero callee-saved XMMs!).
fn promote_hot_loop_xmm_spills(mf: &mut X64Func) {
    if mf.blocks.len() < 2 || mf.blocks.len() > 2048 {
        return;
    }
    if !mf.blocks.iter().any(|b| {
        b.loop_depth >= 1 && !b.is_cold && b.insts.iter().any(|i| xmm_spill_access_info(i).is_some())
    }) {
        return;
    }

    let borrowable_xmm: u16 = (1u16 << 15) - 1; // `xmm0..xmm14` (never `SCRATCH_XMM = 15`).
    let mut claimed: Vec<bool> = vec![false; mf.blocks.len()];
    for _round in 0..4 {
        let nb = mf.blocks.len();
        if claimed.len() < nb {
            claimed.resize(nb, true);
        }

        // 1. Exact physical XMM liveness + touched mask + landing pads + predecessors on current `mf`.
        let mut is_lpad = vec![false; nb];
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
        let mut use_x = vec![0u16; nb];
        let mut def_x = vec![0u16; nb];
        let mut touched_x = vec![0u16; nb];
        let mut bad_blk = vec![false; nb];
        for (bi, blk) in mf.blocks.iter().enumerate() {
            if blk.is_cold || blk.insts.len() > 64 {
                bad_blk[bi] = true;
            }
            for &s in &blk.succs {
                let si = s as usize;
                if si < nb {
                    preds[si].push(bi);
                }
            }
            let (mut ux, mut dx, mut tx) = (0u16, 0u16, 0u16);
            for inst in &blk.insts {
                match *inst {
                    X64Inst::Call { lpad, .. } => {
                        bad_blk[bi] = true;
                        if let Some(lp) = lpad {
                            let li = lp as usize;
                            if li < nb {
                                is_lpad[li] = true;
                                preds[li].push(bi);
                            }
                        }
                    }
                    X64Inst::TailCall { .. } | X64Inst::Ret { .. } | X64Inst::Trap | X64Inst::ParCopy(_) => {
                        bad_blk[bi] = true;
                    }
                    X64Inst::JmpTable { ref targets, .. } => {
                        bad_blk[bi] = true;
                        for &t in targets {
                            let ti = t as usize;
                            if ti < nb {
                                preds[ti].push(bi);
                            }
                        }
                    }
                    _ => {}
                }
                let (rm, wm) = super::check::phys_rw_masks(inst, true);
                let clob = (super::check::clobbers(inst) >> 16) as u16;
                let r = (rm >> 16) as u16;
                let w = ((wm >> 16) as u16) | clob;
                ux |= r & !dx;
                dx |= w;
                tx |= r | w;
            }
            use_x[bi] = ux;
            def_x[bi] = dx;
            touched_x[bi] = tx;
        }
        for bi in 0..nb {
            if is_lpad[bi] {
                bad_blk[bi] = true;
            }
            preds[bi].sort_unstable();
            preds[bi].dedup();
        }
        let mut live_in = use_x.clone();
        let mut live_out = vec![0u16; nb];
        let mut converged = false;
        for _ in 0..64 {
            let mut ch = false;
            for bi in (0..nb).rev() {
                let mut out = 0u16;
                for &s in &mf.blocks[bi].succs {
                    let si = s as usize;
                    if si < nb {
                        out |= live_in[si];
                    }
                }
                for inst in &mf.blocks[bi].insts {
                    if let X64Inst::Call { lpad: Some(lp), .. } = *inst {
                        let li = lp as usize;
                        if li < nb {
                            out |= live_in[li];
                        }
                    }
                }
                let nin = use_x[bi] | (out & !def_x[bi]);
                if out != live_out[bi] || nin != live_in[bi] {
                    live_out[bi] = out;
                    live_in[bi] = nin;
                    ch = true;
                }
            }
            if !ch {
                converged = true;
                break;
            }
        }
        if !converged {
            return;
        }

        // 2. Find the first unclaimed compact call-free hot cycle with promotable `V128` spills and dead XMMs.
        let mut did_promote = false;
        for h in 1..nb {
            if claimed[h] || bad_blk[h] || mf.blocks[h].loop_depth == 0 {
                continue;
            }
            if !mf.blocks[h].insts.iter().any(|i| xmm_spill_access_info(i).is_some()) {
                continue;
            }
            let depth = mf.blocks[h].loop_depth;
            let mut parent = vec![usize::MAX; nb];
            let mut dist = vec![u8::MAX; nb];
            let mut queue: Vec<usize> = Vec::with_capacity(16);
            dist[h] = 0;
            queue.push(h);
            let mut qi = 0usize;
            let mut latch: Option<usize> = None;
            while qi < queue.len() && latch.is_none() {
                let u = queue[qi];
                qi += 1;
                if dist[u] >= 5 {
                    continue;
                }
                for &s in &mf.blocks[u].succs {
                    let v = s as usize;
                    if v == h {
                        latch = Some(u);
                        break;
                    }
                    if v < nb
                        && v != 0
                        && !claimed[v]
                        && !bad_blk[v]
                        && mf.blocks[v].loop_depth == depth
                        && dist[v] == u8::MAX
                    {
                        dist[v] = dist[u] + 1;
                        parent[v] = u;
                        queue.push(v);
                    }
                }
            }
            let cycle: Vec<usize> = if let Some(mut cur) = latch {
                let mut c = vec![cur];
                while cur != h {
                    cur = parent[cur];
                    c.push(cur);
                }
                c.reverse();
                c
            } else {
                let mut in_fwd = vec![false; nb];
                let mut fwd = vec![h];
                in_fwd[h] = true;
                let mut fi = 0usize;
                let mut overflow = false;
                while fi < fwd.len() {
                    let u = fwd[fi];
                    fi += 1;
                    for &s in &mf.blocks[u].succs {
                        let v = s as usize;
                        if v < nb
                            && v != 0
                            && !claimed[v]
                            && !bad_blk[v]
                            && mf.blocks[v].loop_depth >= depth
                            && !in_fwd[v]
                        {
                            in_fwd[v] = true;
                            fwd.push(v);
                            if fwd.len() > 20 {
                                overflow = true;
                                break;
                            }
                        }
                    }
                    if overflow {
                        break;
                    }
                }
                if overflow {
                    continue;
                }
                let mut in_rev = vec![false; nb];
                let mut rev: Vec<usize> = Vec::with_capacity(fwd.len());
                for &p in &preds[h] {
                    if in_fwd[p] && !in_rev[p] {
                        in_rev[p] = true;
                        rev.push(p);
                    }
                }
                let mut ri = 0usize;
                while ri < rev.len() {
                    let u = rev[ri];
                    ri += 1;
                    if u == h {
                        continue;
                    }
                    for &p in &preds[u] {
                        if in_fwd[p] && !in_rev[p] {
                            in_rev[p] = true;
                            rev.push(p);
                        }
                    }
                }
                if !in_rev[h] || rev.len() > 16 {
                    continue;
                }
                rev.sort_unstable();
                rev
            };
            let mut in_cycle = vec![false; nb];
            for &b in &cycle {
                in_cycle[b] = true;
            }

            let mut busy = 0u16;
            for &b in &cycle {
                busy |= live_in[b] | live_out[b] | touched_x[b];
            }
            let free_xmms = borrowable_xmm & !busy;
            if free_xmms == 0 {
                continue;
            }

            let mut entry_edges: Vec<(usize, usize)> = Vec::new();
            let mut exit_edges: Vec<(usize, usize)> = Vec::new();
            let mut ok_edges = true;
            for &t in &cycle {
                for &p in &preds[t] {
                    if !in_cycle[p] {
                        if !can_redirect_from(&mf.blocks[p], t as u32) {
                            ok_edges = false;
                            break;
                        }
                        entry_edges.push((p, t));
                    }
                }
                if !ok_edges {
                    break;
                }
                for &s in &mf.blocks[t].succs {
                    let w = s as usize;
                    if w < nb && !in_cycle[w] {
                        exit_edges.push((t, w));
                    }
                }
            }
            if !ok_edges || entry_edges.is_empty() {
                continue;
            }
            entry_edges.sort_unstable();
            entry_edges.dedup();
            exit_edges.sort_unstable();
            exit_edges.dedup();

            // Gather candidate 16B `V128` spill slots accessed inside `cycle`.
            let mut cands: Vec<(i32, u32, bool)> = Vec::new();
            let mut bad_offs: Vec<i32> = Vec::new();
            for &b in &cycle {
                for inst in &mf.blocks[b].insts {
                    if let Some((off, is_write)) = xmm_spill_access_info(inst) {
                        if let Some(slot) = cands.iter_mut().find(|c| c.0 == off) {
                            slot.1 += 1;
                            slot.2 |= is_write;
                        } else {
                            cands.push((off, 1, is_write));
                        }
                    } else if let Some((off, _, _, _)) = spill_access_info(inst) {
                        bad_offs.push(off);
                    }
                }
            }
            cands.retain(|c| !bad_offs.contains(&c.0));
            if cands.is_empty() {
                continue;
            }

            // Disqualify any candidate offset overlapping any non-16B or misaligned spill access anywhere in `mf`.
            let mut valid = vec![true; cands.len()];
            for blk in &mf.blocks {
                for inst in &blk.insts {
                    if let Some((off, len, _, _)) = spill_access_info(inst) {
                        for (ci, &(coff, _, _)) in cands.iter().enumerate() {
                            if valid[ci] && off < coff + 16 && off + len > coff && !(off == coff && len == 16) {
                                valid[ci] = false;
                            }
                        }
                    }
                }
            }
            let mut filtered: Vec<(i32, u32, bool)> =
                cands.into_iter().enumerate().filter(|&(i, _)| valid[i]).map(|(_, c)| c).collect();
            if filtered.is_empty() {
                continue;
            }
            filtered.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)).then_with(|| a.0.cmp(&b.0)));
            filtered.truncate(16);

            // Forward must-def dataflow on the `<= 16` candidate `V128` spill offsets.
            let mut def_in: Vec<Option<u16>> = vec![None; nb];
            let mut def_out: Vec<Option<u16>> = vec![None; nb];
            def_in[0] = Some(0);
            let mut work = vec![0usize];
            while let Some(bi) = work.pop() {
                let mut cur = def_in[bi].unwrap();
                for inst in &mf.blocks[bi].insts {
                    if let X64Inst::Call { lpad: Some(lp), .. } = *inst {
                        let li = lp as usize;
                        if li < nb {
                            let next = match def_in[li] {
                                None => Some(cur),
                                Some(old) => Some(old & cur),
                            };
                            if next != def_in[li] {
                                def_in[li] = next;
                                work.push(li);
                            }
                        }
                    }
                    if let Some((off, true)) = xmm_spill_access_info(inst)
                        && let Some(k) = filtered.iter().position(|c| c.0 == off)
                    {
                        cur |= 1u16 << k;
                    }
                }
                def_out[bi] = Some(cur);
                for &s in &mf.blocks[bi].succs {
                    let si = s as usize;
                    if si < nb {
                        let next = match def_in[si] {
                            None => Some(cur),
                            Some(old) => Some(old & cur),
                        };
                        if next != def_in[si] {
                            def_in[si] = next;
                            work.push(si);
                        }
                    }
                }
                for inst in &mf.blocks[bi].insts {
                    if let X64Inst::JmpTable { ref targets, .. } = *inst {
                        for &t in targets {
                            let ti = t as usize;
                            if ti < nb {
                                let next = match def_in[ti] {
                                    None => Some(cur),
                                    Some(old) => Some(old & cur),
                                };
                                if next != def_in[ti] {
                                    def_in[ti] = next;
                                    work.push(ti);
                                }
                            }
                        }
                    }
                }
            }

            let mut entry_must_def = u16::MAX;
            let mut all_entries_reachable = true;
            for &(p, _) in &entry_edges {
                if let Some(m) = def_out[p] {
                    entry_must_def &= m;
                } else {
                    all_entries_reachable = false;
                    break;
                }
            }
            if !all_entries_reachable {
                continue;
            }

            let mut avail_regs: Vec<u8> = Vec::with_capacity(15);
            // Prefer high XMMs (`xmm14..xmm1`, then `xmm0`) to avoid colliding with `XMM0` return/blendv conventions.
            for r in (0..15u8).rev() {
                if (free_xmms & (1u16 << r)) != 0 {
                    avail_regs.push(r);
                }
            }
            let mut promoted: Vec<(i32, u8, bool)> = Vec::new();
            for (k, &(off, _, is_written)) in filtered.iter().enumerate() {
                if (entry_must_def & (1u16 << k)) == 0 {
                    continue;
                }
                if promoted.len() >= avail_regs.len() {
                    break;
                }
                promoted.push((off, avail_regs[promoted.len()], is_written));
            }
            if promoted.is_empty() {
                continue;
            }

            // 3. Emit entry loads, exit stores (for written slots), and rewrite in-cycle accesses!
            for &(p, t) in &entry_edges {
                let single_jmp_pred = mf.blocks[p].succs.len() == 1
                    && mf.blocks[p].succs[0] as usize == t
                    && matches!(mf.blocks[p].insts.last(), Some(X64Inst::Jmp(tgt)) if *tgt == t as u32)
                    && !mf.blocks[p]
                        .insts
                        .iter()
                        .any(|i| matches!(i, X64Inst::Call { lpad: Some(_), .. }));
                if single_jmp_pred {
                    let jmp = mf.blocks[p].insts.pop().unwrap();
                    for &(off, r, _) in &promoted {
                        mf.blocks[p].insts.push(X64Inst::Load {
                            dst: X64Reg::phys(r),
                            size: X64MemSize::V128,
                            mem: X64Mem::Spill { off },
                        });
                    }
                    mf.blocks[p].insts.push(jmp);
                } else {
                    let stub_id = mf.blocks.len() as u32;
                    let mut insts = Vec::with_capacity(promoted.len() + 1);
                    for &(off, r, _) in &promoted {
                        insts.push(X64Inst::Load {
                            dst: X64Reg::phys(r),
                            size: X64MemSize::V128,
                            mem: X64Mem::Spill { off },
                        });
                    }
                    insts.push(X64Inst::Jmp(t as u32));
                    let stub_depth = mf.blocks[p].loop_depth.min(mf.blocks[t].loop_depth);
                    mf.blocks.push(super::mir::X64Block {
                        insts,
                        succs: vec![t as u32],
                        loop_depth: stub_depth,
                        is_cold: mf.blocks[p].is_cold,
                    });
                    redirect_block_edge(&mut mf.blocks[p], t as u32, stub_id);
                }
            }

            if promoted.iter().any(|p| p.2) {
                for &(u, w) in &exit_edges {
                    let stub_id = mf.blocks.len() as u32;
                    let mut insts = Vec::with_capacity(promoted.len() + 1);
                    for &(off, r, is_written) in &promoted {
                        if is_written {
                            insts.push(X64Inst::Store {
                                src: X64Reg::phys(r),
                                size: X64MemSize::V128,
                                mem: X64Mem::Spill { off },
                            });
                        }
                    }
                    insts.push(X64Inst::Jmp(w as u32));
                    let stub_depth = mf.blocks[u].loop_depth.min(mf.blocks[w].loop_depth);
                    mf.blocks.push(super::mir::X64Block {
                        insts,
                        succs: vec![w as u32],
                        loop_depth: stub_depth,
                        is_cold: mf.blocks[w].is_cold,
                    });
                    redirect_block_edge(&mut mf.blocks[u], w as u32, stub_id);
                }
            }

            let lookup = |off: i32| promoted.iter().find(|p| p.0 == off).map(|p| X64Reg::phys(p.1));
            for &b in &cycle {
                claimed[b] = true;
                let old = std::mem::take(&mut mf.blocks[b].insts);
                let mut out = Vec::with_capacity(old.len());
                for inst in old {
                    match inst {
                        X64Inst::Load { dst, size: X64MemSize::V128, mem: X64Mem::Spill { off } }
                            if let Some(pr) = lookup(off) =>
                        {
                            if dst != pr {
                                out.push(X64Inst::Mov { dst, src: pr, class: X64RegClass::Xmm });
                            }
                        }
                        X64Inst::Store { src, size: X64MemSize::V128, mem: X64Mem::Spill { off } }
                            if let Some(pr) = lookup(off) =>
                        {
                            if src != pr {
                                out.push(X64Inst::Mov { dst: pr, src, class: X64RegClass::Xmm });
                            }
                        }
                        X64Inst::VecBinMem { dst, elem, op, lhs, mem: X64Mem::Spill { off } }
                            if let Some(pr) = lookup(off) =>
                        {
                            let cand = X64Inst::VecBin { dst, elem, op, lhs, rhs: pr };
                            if cand.tied_operand() == Some((dst, lhs)) {
                                out.push(cand);
                            } else {
                                out.push(X64Inst::VecBinMem { dst, elem, op, lhs, mem: X64Mem::Spill { off } });
                            }
                        }
                        other => out.push(other),
                    }
                }
                mf.blocks[b].insts = out;
            }
            did_promote = true;
            break;
        }
        if !did_promote {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x64::mir::{X64Block, X64Cc};

    fn empty_fn() -> X64Func {
        X64Func { frameless: false, ..X64Func::test_new(0, Vec::new(), super::super::X64Features::LINUX) }
    }

    fn assert_all_phys_and_tied(mf: &X64Func) {
        for (bi, blk) in mf.blocks.iter().enumerate() {
            for (ii, inst) in blk.insts.iter().enumerate() {
                assert!(!matches!(inst, X64Inst::ParCopy(_)), "bb{bi}:{ii} leftover ParCopy");
                inst.for_each_use(|r| assert!(r.is_phys(), "bb{bi}:{ii} unallocated use {r:?} in {inst:?}"));
                inst.for_each_def(|r| assert!(r.is_phys(), "bb{bi}:{ii} unallocated def {r:?} in {inst:?}"));
                if let Some((dst, tied)) = inst.tied_operand() {
                    assert_eq!(dst, tied, "bb{bi}:{ii} violated x86_64 2-address tying in {inst:?}");
                }
            }
        }
    }

    #[test]
    fn x64_frameless_zero_byte_leaf_and_2addr_lowering() {
        // Leaf `f(a: rdi, b: rsi) -> (a - b) + (b if a < b else a)`:
        // Tests 0-byte frameless leaf, non-commutative `Sub` where `dst` gets `rhs` (forces scratch without clobbering),
        // and `CMov` cc-inversion when `dst == tval`.
        let mut mf = empty_fn();
        let a = mf.new_vreg(X64RegClass::Gpr);
        let b = mf.new_vreg(X64RegClass::Gpr);
        let diff = mf.new_vreg(X64RegClass::Gpr);
        let sel = mf.new_vreg(X64RegClass::Gpr);
        let sum = mf.new_vreg(X64RegClass::Gpr);
        mf.set_hint(a, RDI);
        mf.set_hint(b, RSI);
        mf.set_hint(diff, RSI); // force `dst == rhs` on `Sub`!
        mf.set_hint(sel, RDI); // force `dst == tval` on `CMov`!
        mf.set_hint(sum, RAX);

        mf.blocks.push(X64Block {
            insts: vec![
                X64Inst::ParCopy(vec![
                    X64CopyMove { dst: a, src: X64Reg::phys(RDI), class: X64RegClass::Gpr },
                    X64CopyMove { dst: b, src: X64Reg::phys(RSI), class: X64RegClass::Gpr },
                ]),
                X64Inst::Alu { dst: diff, is64: true, op: X64AluOp::Sub, lhs: a, rhs: b },
                X64Inst::Cmp { is64: true, lhs: a, rhs: b },
                X64Inst::CMov { dst: sel, is64: true, cc: X64Cc::L, fval: b, tval: a },
                X64Inst::Alu { dst: sum, is64: true, op: X64AluOp::Add, lhs: diff, rhs: sel },
                X64Inst::Mov { dst: X64Reg::phys(RAX), src: sum, class: X64RegClass::Gpr },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        });

        assert!(allocate(&mut mf));
        assert_all_phys_and_tied(&mf);
        assert!(mf.frameless && !mf.has_fp, "leaf must be frameless");
        assert_eq!(mf.frame_bytes, 0, "zero-byte frameless leaf expected");
        assert_eq!(mf.saved_gpr_mask, 0, "leaf must dirty 0 callee-saved GPRs");
    }

    #[test]
    fn x64_cfg_exact_crosses_call_and_fixed_regs_shift_div_cas() {
        // Hot path does NOT cross the call on the cold branch -> hot-only vreg stays in caller-saved reg;
        // real call-crossing GPR gets callee-saved reg; real call-crossing XMM spills cleanly;
        // `ShiftCl` (`RCX`), `DivMod` (`RAX`/`RDX`), and `AtomicCas` (`RAX`) respect fixed-reg interference!
        let mut mf = empty_fn();
        mf.has_calls = true;

        let x = mf.new_vreg(X64RegClass::Gpr);
        let y = mf.new_vreg(X64RegClass::Gpr);
        let sh = mf.new_vreg(X64RegClass::Gpr);
        let q = mf.new_vreg(X64RegClass::Gpr);
        let xf = mf.new_vreg(X64RegClass::Xmm);
        let yf = mf.new_vreg(X64RegClass::Xmm);

        // bb0: entry -> branch to cold call (bb1) or hot shift+div (bb2)
        mf.blocks.push(X64Block {
            insts: vec![
                X64Inst::ParCopy(vec![
                    X64CopyMove { dst: x, src: X64Reg::phys(RDI), class: X64RegClass::Gpr },
                    X64CopyMove { dst: y, src: X64Reg::phys(RSI), class: X64RegClass::Gpr },
                    X64CopyMove { dst: xf, src: X64Reg::phys(0), class: X64RegClass::Xmm },
                ]),
                X64Inst::CmpImm { is64: true, lhs: x, imm: 0 },
                X64Inst::Jcc { cc: X64Cc::E, target: 1 },
                X64Inst::Jmp(2),
            ],
            succs: vec![1, 2],
            loop_depth: 0,
            is_cold: false,
        });
        // bb1 (cold): calls helper(x), then returns `xf + ret_xmm`
        mf.blocks.push(X64Block {
            insts: vec![
                X64Inst::Mov { dst: X64Reg::phys(RDI), src: x, class: X64RegClass::Gpr },
                X64Inst::Call {
                    target: X64CallTarget::Direct(1),
                    arg_gpr_mask: 1 << RDI,
                    arg_xmm_mask: 0,
                    ret_gpr_mask: 1 << RAX,
                    ret_xmm_mask: 1 << 0,
                    clobber_gpr: CALLER_SAVED_GPR_MASK,
                    clobber_xmm: CALLER_SAVED_XMM_MASK,
                    lpad: None,
                    lpad_catch: false,
                },
                X64Inst::Mov { dst: yf, src: X64Reg::phys(0), class: X64RegClass::Xmm },
                X64Inst::FltBin { dst: yf, is64: true, op: FltBinOp::FAdd, lhs: yf, rhs: xf },
                X64Inst::Mov { dst: X64Reg::phys(0), src: yf, class: X64RegClass::Xmm },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 1 << 0 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: true,
        });
        // bb2 (hot): `sh = x << y; q = sh / y`
        mf.blocks.push(X64Block::test_new(vec![
                X64Inst::Mov { dst: X64Reg::phys(RCX), src: y, class: X64RegClass::Gpr },
                X64Inst::ShiftCl { dst: sh, is64: true, op: crate::x64::mir::X64ShiftOp::Shl, lhs: x },
                X64Inst::Mov { dst: X64Reg::phys(RAX), src: sh, class: X64RegClass::Gpr },
                X64Inst::DivMod { is64: true, signed: false, rhs: y },
                X64Inst::Mov { dst: q, src: X64Reg::phys(RAX), class: X64RegClass::Gpr },
                X64Inst::Mov { dst: X64Reg::phys(RAX), src: q, class: X64RegClass::Gpr },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ]));

        assert!(allocate(&mut mf));
        assert_all_phys_and_tied(&mf);
        assert!(mf.has_fp && !mf.frameless);
        // Verify `ShiftCl` lhs/dst is NOT `RCX` and `DivMod` rhs is NOT `RAX`/`RDX`!
        for inst in &mf.blocks[2].insts {
            if let X64Inst::ShiftCl { dst, lhs, .. } = *inst {
                assert_ne!(dst.phys_num(), RCX);
                assert_ne!(lhs.phys_num(), RCX);
            }
            if let X64Inst::DivMod { rhs, .. } = *inst {
                assert_ne!(rhs.phys_num(), RAX);
                assert_ne!(rhs.phys_num(), RDX);
            }
        }
        // Stack alignment at Call: `(n_saved * 8 + frame_bytes) % 16 == 0`!
        assert_eq!((mf.saved_gpr_mask.count_ones() * 8 + mf.frame_bytes) % 16, 0);
    }

    #[test]
    fn x64_heavy_spill_3way_sib_store_vec_bsl_and_spill_parcopy_cycle() {
        // Force 18 simultaneously live GPRs + 18 simultaneously live XMMs (exceeding 13 GPR + 15 XMM!),
        // then execute:
        // - `Store { src: Spill, mem: Sib { base: Spill, idx: Spill } }` (3 simultaneous spilled GPRs!)
        // - `VecBsl { dst: Spill, mask: Spill, tval: Spill, fval: Spill }` (3 spilled XMMs + internal `SCRATCH_XMM`!)
        // - `ParCopy` swapping two spilled GPRs (`Spill <-> Spill` cycle with single `SCRATCH_GPR`!)
        let mut mf = empty_fn();
        let mut gprs = Vec::new();
        let mut xmms = Vec::new();
        let mut insts = Vec::new();
        for i in 0..18u32 {
            let g = mf.new_vreg(X64RegClass::Gpr);
            let x = mf.new_vreg(X64RegClass::Xmm);
            gprs.push(g);
            xmms.push(x);
            // Non-rematerializable loads so all 18 GPRs & 18 XMMs occupy real regs/spills!
            insts.push(X64Inst::Load {
                dst: g,
                size: X64MemSize::U64,
                mem: X64Mem::BaseDisp { base: X64Reg::phys(RDI), disp: (i * 8) as i32 },
            });
            insts.push(X64Inst::Load {
                dst: x,
                size: X64MemSize::V128,
                mem: X64Mem::BaseDisp { base: X64Reg::phys(RSI), disp: (i * 16) as i32 },
            });
        }
        // Use the last 3 GPRs (which spilled!) in a single 3-operand SIB store, and last 3 XMMs in VecBsl!
        insts.push(X64Inst::Store {
            src: gprs[15],
            size: X64MemSize::U64,
            mem: X64Mem::Sib { base: gprs[16], idx: gprs[17], scale: 8, disp: 0 },
        });
        let bsl_out = mf.new_vreg(X64RegClass::Xmm);
        insts.push(X64Inst::VecBsl { dst: bsl_out, mask: xmms[15], tval: xmms[16], fval: xmms[17] });
        insts.push(X64Inst::Store {
            src: bsl_out,
            size: X64MemSize::V128,
            mem: X64Mem::BaseDisp { base: X64Reg::phys(RSI), disp: 0 },
        });
        // Parallel copy swap between two spilled GPRs (`gprs[16] <-> gprs[17]`)!
        insts.push(X64Inst::ParCopy(vec![
            X64CopyMove { dst: gprs[16], src: gprs[17], class: X64RegClass::Gpr },
            X64CopyMove { dst: gprs[17], src: gprs[16], class: X64RegClass::Gpr },
        ]));
        // Keep all 18 GPRs & 18 XMMs live to the end.
        let mut acc = gprs[0];
        for &g in &gprs[1..] {
            let n = mf.new_vreg(X64RegClass::Gpr);
            insts.push(X64Inst::Alu { dst: n, is64: true, op: X64AluOp::Add, lhs: acc, rhs: g });
            acc = n;
        }
        let mut xacc = xmms[0];
        for &x in &xmms[1..] {
            let n = mf.new_vreg(X64RegClass::Xmm);
            insts.push(X64Inst::VecBin { dst: n, elem: crate::ir::VecElem::I32, op: VecBinOp::Add, lhs: xacc, rhs: x });
            xacc = n;
        }
        insts.push(X64Inst::Mov { dst: X64Reg::phys(RAX), src: acc, class: X64RegClass::Gpr });
        insts.push(X64Inst::Mov { dst: X64Reg::phys(0), src: xacc, class: X64RegClass::Xmm });
        insts.push(X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 1 << 0 });

        mf.blocks.push(X64Block { insts, succs: vec![], loop_depth: 0, is_cold: false });

        assert!(allocate(&mut mf));
        assert_all_phys_and_tied(&mf);
        // Verify `VecBsl` NEVER uses `SCRATCH_XMM` (`XMM15`) as any operand!
        for inst in &mf.blocks[0].insts {
            if let X64Inst::VecBsl { dst, mask, tval, fval } = *inst {
                for r in [dst, mask, tval, fval] {
                    assert_ne!(r.phys_num(), SCRATCH_XMM, "VecBsl operand must not clobber SCRATCH_XMM");
                }
            }
        }
    }

    #[test]
    fn x64_remat_protects_rflags_before_cmov_zero() {
        // `MovImm(0)` used as `fval` of `CMov` must NOT be rematerialized right between `Cmp` and `CMov`
        // (because `MovImm(0)` emits `xor r32, r32` which clobbers RFLAGS!).
        let mut mf = empty_fn();
        let x = mf.new_vreg(X64RegClass::Gpr);
        let z = mf.new_vreg(X64RegClass::Gpr);
        let out = mf.new_vreg(X64RegClass::Gpr);
        mf.blocks.push(X64Block::test_new(vec![
                X64Inst::Mov { dst: x, src: X64Reg::phys(RDI), class: X64RegClass::Gpr },
                X64Inst::MovImm { dst: z, is64: true, val: 0 },
                X64Inst::CmpImm { is64: true, lhs: x, imm: 5 },
                X64Inst::CMov { dst: out, is64: true, cc: X64Cc::G, fval: z, tval: x },
                X64Inst::Mov { dst: X64Reg::phys(RAX), src: out, class: X64RegClass::Gpr },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ]));

        assert!(allocate(&mut mf));
        assert_all_phys_and_tied(&mf);
        let insts = &mf.blocks[0].insts;
        let cmp_pos = insts.iter().position(|i| matches!(i, X64Inst::CmpImm { .. })).expect("CmpImm");
        let cmov_pos = insts.iter().position(|i| matches!(i, X64Inst::CMov { .. })).expect("CMov");
        assert!(
            !insts[cmp_pos + 1..cmov_pos].iter().any(|i| matches!(i, X64Inst::MovImm { val: 0, .. })),
            "MovImm(0) must NEVER be inserted between Cmp and CMov (would clobber RFLAGS!): {insts:?}"
        );
    }

    #[test]
    fn wave90_x64_loop_movabs_kept_and_lookahead_sysv_arg_coalesce() {
        // 1a. Loop-invariant 10-byte `movabs` (`FxHash` 0x517cc1b727220a95) claims a free callee-saved GPR when
        //     4 real call-crossing values (`3 outers + cnt`) leave 1 reg free (ZERO remat in loop `bb1` & ZERO spills!),
        // 1b. When all 5 callee-saved GPRs hold real values (`4 outers + cnt`), `movabs` NEVER evicts a real var to stack!
        let build_loop_movabs = |n_outers: usize| {
            let mut mf = empty_fn();
            mf.has_calls = true;
            let mut outers = Vec::new();
            let mut b0_insts = Vec::new();
            for i in 0..n_outers {
                let v = mf.new_vreg(X64RegClass::Gpr);
                outers.push(v);
                b0_insts.push(X64Inst::Load {
                    dst: v,
                    size: X64MemSize::U64,
                    mem: X64Mem::BaseDisp { base: X64Reg::phys(RDI), disp: (i as i32) * 8 },
                });
            }
            let fx_k = mf.new_vreg(X64RegClass::Gpr);
            b0_insts.push(X64Inst::MovImm { dst: fx_k, is64: true, val: 0x517cc1b727220a95 });
            let cnt = mf.new_vreg(X64RegClass::Gpr);
            b0_insts.push(X64Inst::Mov { dst: cnt, src: X64Reg::phys(RSI), class: X64RegClass::Gpr });
            b0_insts.push(X64Inst::Jmp(1));
            mf.blocks.push(X64Block { insts: b0_insts, succs: vec![1], loop_depth: 0, is_cold: false });

            let res = mf.new_vreg(X64RegClass::Gpr);
            let prod = mf.new_vreg(X64RegClass::Gpr);
            let dec = mf.new_vreg(X64RegClass::Gpr);
            mf.blocks.push(X64Block {
                insts: vec![
                    X64Inst::Call {
                        target: X64CallTarget::Direct(1),
                        arg_gpr_mask: 0,
                        arg_xmm_mask: 0,
                        ret_gpr_mask: 1 << RAX,
                        ret_xmm_mask: 0,
                        clobber_gpr: CALLER_SAVED_GPR_MASK,
                        clobber_xmm: CALLER_SAVED_XMM_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    X64Inst::Mov { dst: res, src: X64Reg::phys(RAX), class: X64RegClass::Gpr },
                    X64Inst::Imul { dst: prod, is64: true, lhs: res, rhs: fx_k },
                    X64Inst::AluImm { dst: dec, is64: true, op: X64AluOp::Sub, lhs: cnt, imm: 1 },
                    X64Inst::ParCopy(vec![X64CopyMove { dst: cnt, src: dec, class: X64RegClass::Gpr }]),
                    X64Inst::Test { is64: true, lhs: cnt, rhs: cnt },
                    X64Inst::Jcc { cc: X64Cc::Ne, target: 1 },
                    X64Inst::Jmp(2),
                ],
                succs: vec![1, 2],
                loop_depth: 1,
                is_cold: false,
            });

            let mut b2_insts = Vec::new();
            let mut acc = prod;
            for &ov in &outers {
                let n = mf.new_vreg(X64RegClass::Gpr);
                b2_insts.push(X64Inst::Alu { dst: n, is64: true, op: X64AluOp::Add, lhs: acc, rhs: ov });
                acc = n;
            }
            b2_insts.push(X64Inst::Mov { dst: X64Reg::phys(RAX), src: acc, class: X64RegClass::Gpr });
            b2_insts.push(X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 });
            mf.blocks.push(X64Block::test_new(b2_insts));
            mf
        };

        let mut mf_free = build_loop_movabs(3);
        assert!(allocate(&mut mf_free));
        assert_all_phys_and_tied(&mf_free);
        assert!(
            !mf_free.blocks[1].insts.iter().any(|i| matches!(i, X64Inst::MovImm { val: 0x517cc1b727220a95, .. })),
            "loop-invariant 10-byte movabs must claim free callee-saved GPR instead of rematting in loop bb1: {:?}",
            mf_free.blocks[1].insts
        );
        let has_spill = |m: &X64Func| {
            m.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                matches!(
                    i,
                    X64Inst::Load { mem: X64Mem::Spill { .. }, .. }
                        | X64Inst::Store { mem: X64Mem::Spill { .. }, .. }
                        | X64Inst::AluMem { mem: X64Mem::Spill { .. }, .. }
                )
            })
        };
        assert!(!has_spill(&mf_free), "4 real vars + 1 movabs must fit in 5 callee-saved GPRs with ZERO spills");

        let mut mf_full = build_loop_movabs(4);
        assert!(allocate(&mut mf_full));
        assert_all_phys_and_tied(&mf_full);
        assert!(
            !has_spill(&mf_full),
            "Wave 91: loop-used movabs must NEVER evict any of the 5 real call-crossing vars to stack!"
        );

        // 2. Look-ahead hint avoidance on SysV AMD64: an unhinted temp overlapping an upcoming `Call` arg hinted
        //    for `R9` must skip `R9` (picking `R8` instead after `R10` is occupied) so the Call arg lands in `R9`!
        let mut mf2 = empty_fn();
        mf2.has_calls = true;
        let t0 = mf2.new_vreg(X64RegClass::Gpr);
        let t1 = mf2.new_vreg(X64RegClass::Gpr);
        let arg_r9 = mf2.new_vreg(X64RegClass::Gpr);
        mf2.set_hint(arg_r9, R9);
        let sum = mf2.new_vreg(X64RegClass::Gpr);
        mf2.set_hint(sum, RDI);
        mf2.blocks.push(X64Block {
            insts: vec![
                X64Inst::Load { dst: t0, size: X64MemSize::U64, mem: X64Mem::BaseDisp { base: X64Reg::phys(RBX), disp: 0 } },
                X64Inst::Load { dst: t1, size: X64MemSize::U64, mem: X64Mem::BaseDisp { base: X64Reg::phys(RBX), disp: 8 } },
                X64Inst::Lea { dst: arg_r9, mem: X64Mem::BaseDisp { base: t0, disp: 16 } },
                X64Inst::Alu { dst: sum, is64: true, op: X64AluOp::Add, lhs: t0, rhs: t1 },
                X64Inst::ParCopy(vec![
                    X64CopyMove { dst: X64Reg::phys(RDI), src: sum, class: X64RegClass::Gpr },
                    X64CopyMove { dst: X64Reg::phys(R9), src: arg_r9, class: X64RegClass::Gpr },
                ]),
                X64Inst::Call {
                    target: X64CallTarget::Direct(1),
                    arg_gpr_mask: (1 << RDI) | (1 << R9),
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
        });
        assert!(allocate(&mut mf2));
        assert_all_phys_and_tied(&mf2);
        assert!(
            mf2.blocks[0].insts.iter().any(|i| matches!(i, X64Inst::Lea { dst, .. } if *dst == X64Reg::phys(R9))),
            "look-ahead hint avoidance must keep R9 free so Lea emits directly into R9: {:?}",
            mf2.blocks[0].insts
        );
    }

    /// A loop: `b1` makes `next`, `b2` calls with landing pad `b3` and then sets `i = next`; `b3` returns `i` or `other`.
    fn loop_with_landing_pad(pad_needs_i: bool) -> (X64Func, [X64Reg; 3]) {
        let mut mf = empty_fn();
        let [i, next, other] = [0; 3].map(|_| mf.new_vreg(X64RegClass::Gpr));
        let copy = |dst, src| X64Inst::ParCopy(vec![X64CopyMove { dst, src, class: X64RegClass::Gpr }]);
        let call = X64Inst::Call {
            target: X64CallTarget::Direct(1),
            arg_gpr_mask: 1 << RDI,
            arg_xmm_mask: 0,
            ret_gpr_mask: 0,
            ret_xmm_mask: 0,
            clobber_gpr: CALLER_SAVED_GPR_MASK,
            clobber_xmm: CALLER_SAVED_XMM_MASK,
            lpad: Some(3),
            lpad_catch: false,
        };
        let blocks = [
            (vec![copy(i, X64Reg::phys(RDI)), copy(other, X64Reg::phys(RSI)), X64Inst::Jmp(1)], vec![1]),
            (
                vec![X64Inst::Lea { dst: next, mem: X64Mem::BaseDisp { base: i, disp: 1 } }, X64Inst::Jmp(2)],
                vec![2],
            ),
            (vec![copy(X64Reg::phys(RDI), next), call, copy(i, next), X64Inst::Jmp(1)], vec![3, 1]),
            (
                vec![
                    copy(X64Reg::phys(RAX), if pad_needs_i { i } else { other }),
                    X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
                ],
                vec![],
            ),
        ];
        mf.has_calls = true;
        mf.blocks = blocks.map(|(insts, succs)| X64Block { insts, succs, loop_depth: 0, is_cold: false }).into();
        (mf, [i, next, other])
    }

    #[test]
    fn a_landing_pad_gets_the_value_from_before_the_call() {
        for pad_needs_i in [true, false] {
            let (mut mf, [i, next, _]) = loop_with_landing_pad(pad_needs_i);
            let (live_in, live_out) = compute_liveness(&mf, 3, 1);
            // `i` is live from `b0` on, through `b2`, although `b2` sets it.
            assert_eq!(live_in[2] >> i.0 & 1 != 0, pad_needs_i);
            assert_eq!(live_out[1] >> i.0 & 1 != 0, pad_needs_i);
            // `next` may take the register of `i` only if `b3` does not read `i`.
            let blocks = [vec![0, 1, 2, 3], vec![1, 2], vec![0, 3]];
            assert_eq!(vregs_interfere_indexed(&mf, &live_in, &live_out, 1, i.0, next.0, &blocks), pad_needs_i);
            assert!(allocate(&mut mf));
            assert_all_phys_and_tied(&mf);
            let in_loop = mf.blocks[1].insts.iter().chain(&mf.blocks[2].insts);
            let copies = in_loop.filter(|x| matches!(x, X64Inst::Mov { dst, .. } if *dst != X64Reg::phys(RDI))).count();
            assert_eq!(copies, pad_needs_i as usize, "{:?}", mf.blocks);
        }
    }

    /// `loop { next = f + 8; f(); f = next }`, where the landing pad of the call returns `next`: without arguments, no copy
    /// stands before the call.
    #[test]
    fn a_definition_does_not_sink_below_a_call_whose_landing_pad_reads_it() {
        for lpad in [None, Some(2)] {
            let mut mf = empty_fn();
            let [callee, next] = [0; 2].map(|_| mf.new_vreg(X64RegClass::Gpr));
            let copy = |dst, src| X64Inst::ParCopy(vec![X64CopyMove { dst, src, class: X64RegClass::Gpr }]);
            let call = X64Inst::Call {
                target: X64CallTarget::Indirect(callee),
                arg_gpr_mask: 0,
                arg_xmm_mask: 0,
                ret_gpr_mask: 0,
                ret_xmm_mask: 0,
                clobber_gpr: CALLER_SAVED_GPR_MASK,
                clobber_xmm: CALLER_SAVED_XMM_MASK,
                lpad,
                lpad_catch: false,
            };
            let step = X64Inst::Lea { dst: next, mem: X64Mem::BaseDisp { base: callee, disp: 8 } };
            let ret = X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 };
            let blocks = [
                (vec![copy(callee, X64Reg::phys(RDI)), X64Inst::Jmp(1)], vec![1], 0),
                (vec![step, call, X64Inst::Jmp(3)], vec![3, 2], 1),
                (vec![copy(X64Reg::phys(RAX), next), ret], vec![], 0),
                (vec![copy(callee, next), X64Inst::Jmp(1)], vec![1], 1),
            ];
            mf.has_calls = true;
            mf.blocks =
                blocks.map(|(insts, succs, loop_depth)| X64Block { insts, succs, loop_depth, is_cold: false }).into();
            let (_, live_out) = compute_liveness(&mf, 2, 1);
            sink_backedge_phi_defs(&mut mf, 2, 1, &live_out);
            let first = matches!(mf.blocks[1].insts[0], X64Inst::Lea { .. });
            assert_eq!(first, lpad.is_some(), "{:?}", mf.blocks[1].insts);
        }
    }

    #[test]
    fn wave119_remat_protects_rflags_across_intervening_lea_before_cmov() {
        // Exact reproducer for the `MachHeader64::parse` / `ArchiveFile::parse` `#3045` bug:
        // `MovImm(zero, 0)` used by a flag-preserving `Lea(Sib { base, idx: zero })` sitting between `CmpImm`
        // and `CMov` MUST NOT rematerialize `xor r, r` right before `Lea` and clobber RFLAGS!
        let mut mf = empty_fn();
        let base = mf.new_vreg(X64RegClass::Gpr);
        let len = mf.new_vreg(X64RegClass::Gpr);
        let zero = mf.new_vreg(X64RegClass::Gpr);
        let zero32 = mf.new_vreg(X64RegClass::Gpr);
        let ptr = mf.new_vreg(X64RegClass::Gpr);
        let res = mf.new_vreg(X64RegClass::Gpr);
        mf.blocks.push(X64Block::test_new(vec![
                X64Inst::Mov { dst: base, src: X64Reg::phys(RDI), class: X64RegClass::Gpr },
                X64Inst::Mov { dst: len, src: X64Reg::phys(RSI), class: X64RegClass::Gpr },
                X64Inst::MovImm { dst: zero, is64: true, val: 0 },
                X64Inst::MovImm { dst: zero32, is64: false, val: 0x1_0000_0000 },
                X64Inst::CmpImm { is64: true, lhs: len, imm: 0 },
                X64Inst::Lea { dst: ptr, mem: X64Mem::Sib { base, idx: zero, scale: 1, disp: 8 } },
                X64Inst::CMov { dst: res, is64: true, cc: crate::x64::mir::X64Cc::Ae, fval: zero32, tval: ptr },
                X64Inst::Mov { dst: X64Reg::phys(RAX), src: res, class: X64RegClass::Gpr },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ]));
        assert!(allocate(&mut mf));
        assert_all_phys_and_tied(&mf);
        assert_eq!(
            super::super::check::lost_flags(&mf),
            None,
            "MovImm(0) remat must never clobber RFLAGS across intervening Lea before CMov: {:?}",
            mf.blocks[0].insts
        );
    }

    #[test]
    fn wave119_take_temp_uses_free_xmm_without_emergency_frame() {
        // `VecBsl` reserves `SCRATCH_XMM` (`xmm15`) internally; when `tval` is a rematerialized `VecConst`,
        // `take_temp(Xmm)` must borrow an unused caller-saved XMM register with ZERO emergency stack spill and
        // ZERO stack frame (`frame_bytes == 0`)!
        let mut mf = empty_fn();
        let mask = mf.new_vreg(X64RegClass::Xmm);
        let fval = mf.new_vreg(X64RegClass::Xmm);
        let zvec = mf.new_vreg(X64RegClass::Xmm);
        let dst = mf.new_vreg(X64RegClass::Xmm);
        mf.blocks.push(X64Block::test_new(vec![
                X64Inst::Mov { dst: mask, src: X64Reg::phys(0), class: X64RegClass::Xmm },
                X64Inst::Mov { dst: fval, src: X64Reg::phys(1), class: X64RegClass::Xmm },
                X64Inst::VecConst { dst: zvec, all_ones: false },
                X64Inst::VecBsl { dst, mask, tval: zvec, fval },
                X64Inst::Mov { dst: X64Reg::phys(0), src: dst, class: X64RegClass::Xmm },
                X64Inst::Ret { ret_gpr_mask: 0, ret_xmm_mask: 1 },
            ]));
        assert!(allocate(&mut mf));
        assert_all_phys_and_tied(&mf);
        assert_eq!(mf.frame_bytes, 0, "frameless VecBsl must not allocate emergency stack frame: {:?}", mf.blocks[0].insts);
        assert!(
            !mf.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, X64Inst::Store { mem: X64Mem::Spill { .. }, .. })),
            "take_temp must borrow free XMM instead of spilling to stack: {:?}",
            mf.blocks[0].insts
        );
    }

    #[test]
    fn wave127_spilled_jmptable_and_tailcall_never_emit_post_terminator_restore() {
        // Regression for pulldown-cmark-0.13.6 `HtmlWriter::run` (`#3633`):
        // When `JmpTable.idx` (or `TailCall` indirect target) is spilled AND all 14 allocatable GPRs are
        // live across the terminator (`free_temp_gpr == 0`), `rewrite_inst` MUST reload directly into
        // `SCRATCH_GPR` (`r11`) instead of borrowing a live GPR via `cx.r(idx)` and emitting an unreachable
        // `post_restore` after the terminator!
        let mut mf = empty_fn();
        let ptr = mf.new_vreg(X64RegClass::Gpr);
        let idx = mf.new_vreg(X64RegClass::Gpr);
        let mut live = Vec::new();
        for _ in 0..16 {
            live.push(mf.new_vreg(X64RegClass::Gpr));
        }
        let mut b0 = vec![
            X64Inst::Mov { dst: ptr, src: X64Reg::phys(RDI), class: X64RegClass::Gpr },
            // Define `idx` BEFORE the 16 live loads so its long-lived interval spills!
            X64Inst::Load { dst: idx, size: X64MemSize::U64, mem: X64Mem::BaseDisp { base: ptr, disp: 0 } },
        ];
        for (k, &v) in live.iter().enumerate() {
            b0.push(X64Inst::Load {
                dst: v,
                size: X64MemSize::U64,
                mem: X64Mem::BaseDisp { base: ptr, disp: ((k + 1) * 8) as i32 },
            });
        }
        // Keep all 16 `live` values hot before AND after `JmpTable`, leaving `idx` as the lowest-weight spill candidate!
        for &v in &live {
            b0.push(X64Inst::AluImm { dst: v, is64: true, op: X64AluOp::Add, lhs: v, imm: 1 });
        }
        b0.push(X64Inst::JmpTable { idx, tmp: X64Reg::INVALID, targets: vec![1, 2, 3, 4] });
        mf.blocks.push(X64Block { insts: b0, succs: vec![1, 2, 3, 4], loop_depth: 0, is_cold: false });

        for arm in 0..4u64 {
            let acc = mf.new_vreg(X64RegClass::Gpr);
            let mut bi = vec![X64Inst::MovImm { dst: acc, is64: true, val: arm }];
            for &v in &live {
                bi.push(X64Inst::Alu { dst: acc, is64: true, op: X64AluOp::Add, lhs: acc, rhs: v });
            }
            bi.push(X64Inst::Mov { dst: X64Reg::phys(RAX), src: acc, class: X64RegClass::Gpr });
            bi.push(X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 });
            mf.blocks.push(X64Block::test_new(bi));
        }

        assert!(allocate(&mut mf));
        assert_all_phys_and_tied(&mf);
        assert_eq!(
            super::super::check::dead_after_terminator(&mf),
            None,
            "JmpTable must never leave unreachable post_restore instructions behind: {:?}",
            mf.blocks[0].insts
        );
        assert_eq!(super::super::check::undefined_read(&mf), None);
        assert_eq!(super::super::check::lost_flags(&mf), None);
        assert!(
            matches!(mf.blocks[0].insts.last(), Some(X64Inst::JmpTable { .. })),
            "JmpTable must be the final instruction of b0: {:?}",
            mf.blocks[0].insts
        );
        super::super::peep::run(&mut mf);
        assert_eq!(super::super::check::dead_after_terminator(&mf), None);
        assert_eq!(super::super::check::undefined_read(&mf), None);
        assert!(super::super::emit::emit_fn(&mf).is_some(), "emit_fn must accept JmpTable with idx=SCRATCH_GPR");

        // Also test spilled indirect `TailCall` under full GPR pressure!
        let mut mf_tc = empty_fn();
        let p2 = mf_tc.new_vreg(X64RegClass::Gpr);
        let callee = mf_tc.new_vreg(X64RegClass::Gpr);
        let mut live2 = Vec::new();
        for _ in 0..16 {
            live2.push(mf_tc.new_vreg(X64RegClass::Gpr));
        }
        let mut t0 = vec![
            X64Inst::Mov { dst: p2, src: X64Reg::phys(RDI), class: X64RegClass::Gpr },
            X64Inst::Load { dst: callee, size: X64MemSize::U64, mem: X64Mem::BaseDisp { base: p2, disp: 0 } },
        ];
        for (k, &v) in live2.iter().enumerate() {
            t0.push(X64Inst::Load {
                dst: v,
                size: X64MemSize::U64,
                mem: X64Mem::BaseDisp { base: p2, disp: ((k + 1) * 8) as i32 },
            });
        }
        let sum = mf_tc.new_vreg(X64RegClass::Gpr);
        t0.push(X64Inst::MovImm { dst: sum, is64: true, val: 0 });
        for &v in &live2 {
            t0.push(X64Inst::Alu { dst: sum, is64: true, op: X64AluOp::Add, lhs: sum, rhs: v });
        }
        t0.push(X64Inst::Mov { dst: X64Reg::phys(RDI), src: sum, class: X64RegClass::Gpr });
        t0.push(X64Inst::TailCall {
            target: X64CallTarget::Indirect(callee),
            arg_gpr_mask: 1 << RDI,
            arg_xmm_mask: 0,
        });
        mf_tc.blocks.push(X64Block::test_new(t0));
        assert!(allocate(&mut mf_tc));
        assert_all_phys_and_tied(&mf_tc);
        assert_eq!(super::super::check::dead_after_terminator(&mf_tc), None);
        assert!(super::super::emit::emit_fn(&mf_tc).is_some(), "emit_fn must accept spilled indirect TailCall");
    }

    #[test]
    fn wave134_point_precise_dead_gpr_borrowing_and_hot_cycle_spill_promotion() {
        // 1. Hot call-free depth-1 loop (`b1`) whose loop-carried `cur` and invariant `off`/`end` are evicted by
        //    a nested depth-3 high-pressure match branch (`b2`), while `b1` itself has abundant dead GPRs.
        //    `promote_hot_loop_spills` + point-precise dead-GPR borrowing must eliminate ALL spill ops in `b1`!
        let mut mf = empty_fn();
        let cur = mf.new_vreg(X64RegClass::Gpr);
        let off = mf.new_vreg(X64RegClass::Gpr);
        let end = mf.new_vreg(X64RegClass::Gpr);
        let byte_v = mf.new_vreg(X64RegClass::Gpr);
        let next_cur = mf.new_vreg(X64RegClass::Gpr);
        let acc = mf.new_vreg(X64RegClass::Gpr);
        let mut inner = Vec::new();
        for _ in 0..14 {
            inner.push(mf.new_vreg(X64RegClass::Gpr));
        }

        // b0 (entry, depth 0): initialize cur, off, end, acc
        let b0 = X64Block {
            insts: vec![
                X64Inst::Mov { dst: cur, src: X64Reg::phys(RDI), class: X64RegClass::Gpr },
                X64Inst::Mov { dst: off, src: X64Reg::phys(RSI), class: X64RegClass::Gpr },
                X64Inst::Mov { dst: end, src: X64Reg::phys(RDX), class: X64RegClass::Gpr },
                X64Inst::MovImm { dst: acc, is64: true, val: 0 },
                X64Inst::Jmp(1),
            ],
            succs: vec![1],
            loop_depth: 0,
            is_cold: false,
        };
        // b1 (hot depth-1 loop): load [cur + off], branch to rare b2 if byte == 42, else cur += 1, loop if cur < end
        let b1 = X64Block {
            insts: vec![
                X64Inst::Load {
                    dst: byte_v,
                    size: X64MemSize::U8,
                    mem: X64Mem::Sib { base: cur, idx: off, scale: 1, disp: 0 },
                },
                X64Inst::CmpImm { is64: false, lhs: byte_v, imm: 42 },
                X64Inst::Jcc { cc: X64Cc::E, target: 2 },
                X64Inst::Jmp(3),
            ],
            succs: vec![2, 3],
            loop_depth: 1,
            is_cold: false,
        };
        // b2 (depth-3 high-pressure match region that uses 14 simultaneous GPRs to force eviction of cur/off/end)
        let mut b2_insts = Vec::new();
        for (k, &v) in inner.iter().enumerate() {
            b2_insts.push(X64Inst::Load {
                dst: v,
                size: X64MemSize::U64,
                mem: X64Mem::BaseDisp { base: cur, disp: (k as i32) * 8 },
            });
        }
        for &v in &inner {
            b2_insts.push(X64Inst::Alu { dst: acc, is64: true, op: X64AluOp::Xor, lhs: acc, rhs: v });
        }
        b2_insts.push(X64Inst::CmpImm { is64: true, lhs: acc, imm: 0 });
        b2_insts.push(X64Inst::Jcc { cc: X64Cc::E, target: 2 });
        b2_insts.push(X64Inst::Jmp(3));
        let b2 = X64Block { insts: b2_insts, succs: vec![2, 3], loop_depth: 3, is_cold: false };
        // b3 (hot depth-1 latch): cur = cur + 1; if cur < end goto b1 else b4
        let b3 = X64Block {
            insts: vec![
                X64Inst::Lea { dst: next_cur, mem: X64Mem::BaseDisp { base: cur, disp: 1 } },
                X64Inst::ParCopy(vec![X64CopyMove { dst: cur, src: next_cur, class: X64RegClass::Gpr }]),
                X64Inst::Cmp { is64: true, lhs: cur, rhs: end },
                X64Inst::Jcc { cc: X64Cc::B, target: 1 },
                X64Inst::Jmp(4),
            ],
            succs: vec![1, 4],
            loop_depth: 1,
            is_cold: false,
        };
        // b4 (exit): return acc + cur
        let b4 = X64Block {
            insts: vec![
                X64Inst::Alu { dst: acc, is64: true, op: X64AluOp::Add, lhs: acc, rhs: cur },
                X64Inst::Mov { dst: X64Reg::phys(RAX), src: acc, class: X64RegClass::Gpr },
                X64Inst::Ret { ret_gpr_mask: 1 << RAX, ret_xmm_mask: 0 },
            ],
            succs: Vec::new(),
            loop_depth: 0,
            is_cold: false,
        };
        mf.blocks = vec![b0, b1, b2, b3, b4];
        assert!(allocate(&mut mf));
        assert_all_phys_and_tied(&mf);
        assert_eq!(super::super::check::undefined_read(&mf), None);
        assert_eq!(super::super::check::lost_flags(&mf), None);
        let b1_spills = mf.blocks[1].insts.iter().filter(|i| spill_access_info(i).is_some()).count();
        let b3_spills = mf.blocks[3].insts.iter().filter(|i| spill_access_info(i).is_some()).count();
        assert_eq!(b1_spills + b3_spills, 0, "hot cycle b1/b3 must have 0 spill ops after promotion");
        super::super::peep::run(&mut mf);
        assert_eq!(super::super::check::undefined_read(&mf), None);
        assert_eq!(super::super::check::lost_flags(&mf), None);
        assert!(super::super::emit::emit_fn(&mf).is_some());
    }
}
