//! Full 25-GPR (`x0..x14, x19..x28`) + 29-FPR/NEON (`v0..v28`) Linear-Scan Register Allocator with:
//! - Exact backward dataflow liveness + `10^loop_depth`-weighted live intervals
//! - ABI hints (`Param`, `Call`, `Ret`) + Phi/copy register coalescing
//! - General register/spill parallel-copy resolver with cycle breaking (`x15..x17` / `v29..v31` dedicated scratch)
//! - Zero-frame leaf promotion (`frame_bytes = 0`, 0 prologue insns!) + frameless stack leaves + minimal Apple
//!   Darwin `UNWIND_ARM64_MODE_FRAME` callee-saved pair layout (`x19..x28`, `d8..d15`).

use std::cell::RefCell;

use crate::ir::GlobalKind;
use crate::isel::{
    ALLOC_CALLER_FPR_MASK, ALLOC_CALLER_GPR_MASK, CALLEE_FPR_MASK, CALLEE_GPR_MASK, CALLER_SAVED_FPR_MASK,
    CALLER_SAVED_GPR_MASK, CopyMove, MCallTarget, MFunc, MInst, MemSize, RegClass, VReg,
};

/// Dedicated GPR scratch registers (NEVER allocated to virtual registers -> deadlock-free 3-operand spilling!).
pub const SCRATCH_GPR: [u8; 3] = [16, 17, 15];
/// Dedicated FPR/NEON scratch registers (NEVER allocated to virtual registers!).
pub const SCRATCH_FPR: [u8; 3] = [30, 31, 29];

/// Allocatable caller-saved GPRs (`x9..=x14, x8` scratch first, `x7..=x0` ABI arg/ret regs last so unhinted
/// temporaries never steal `x0..x7` from hinted `Param`/`Call`/`Ret` intervals!).
const CALLER_GPRS: &[u8] = &[9, 10, 11, 12, 13, 14, 8, 7, 6, 5, 4, 3, 2, 1, 0];
/// Allocatable callee-saved GPRs (`x19..=x28`, 10 regs).
const CALLEE_GPRS: &[u8] = &[19, 20, 21, 22, 23, 24, 25, 26, 27, 28];

/// Allocatable caller-saved FPR/NEON regs (`v16..=v28` scratch first, `v7..=v0` ABI arg/ret regs last).
const CALLER_FPRS: &[u8] = &[16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 7, 6, 5, 4, 3, 2, 1, 0];
/// Allocatable callee-saved scalar FPRs (`d8..=d15`, 8 regs — NEVER used for `V128` across calls!).
const CALLEE_FPRS: &[u8] = &[8, 9, 10, 11, 12, 13, 14, 15];

/// Rematerializable constant, stack/param address, PC-relative global address, or callee-saved base+imm pointer
/// (recomputed in 1 cycle or folded directly into `ldr`/`str` instead of spilling to `[sp]`!).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RematDef {
    MovImm { is64: bool, val: u64 },
    SlotAddr { slot: crate::ir::SlotId, off: i32 },
    ParamAddr { off: u32 },
    GlobalAddr { kind: GlobalKind },
    AddImm { base_r: u8, is_sub: bool, imm12: u16, shift12: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Loc {
    Reg(u8),
    Spill(i32),
    Remat(RematDef),
}

/// Counts ARM64 `movz`/`movn` + `movk` instruction words required to materialize `val`.
#[inline]
fn mov_imm_words(val: u64, is64: bool) -> u32 {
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
    let w = nz.min(iz).max(1);
    if w > 1 && crate::isel::encode_logical_imm(v, is64).is_some() {
        1
    } else {
        w
    }
}

#[inline]
fn emit_remat(dst: u8, rd: RematDef, out: &mut Vec<MInst>) {
    match rd {
        RematDef::MovImm { is64, val } => {
            out.push(MInst::MovImm { dst: VReg::phys(dst), is64, val });
        }
        RematDef::SlotAddr { slot, off } => {
            out.push(MInst::SlotAddr { dst: VReg::phys(dst), slot, off });
        }
        RematDef::ParamAddr { off } => {
            out.push(MInst::ParamAddr { dst: VReg::phys(dst), off });
        }
        RematDef::GlobalAddr { kind } => {
            out.push(MInst::GlobalAddr { dst: VReg::phys(dst), kind });
        }
        RematDef::AddImm { base_r, is_sub, imm12, shift12 } => {
            out.push(MInst::AddSubImm {
                dst: VReg::phys(dst),
                is64: true,
                is_sub,
                lhs: VReg::phys(base_r),
                imm12,
                shift12,
            });
        }
    }
}

/// True iff `emit_a64` encodes `LdrImm`/`StrImm` at `(size, off)` in 1 word without scratch GPRs.
#[inline]
fn fits_ldr_str_imm(size: MemSize, off: i32) -> bool {
    let log2 = size.log2() as u32;
    let align_mask = (1i32 << log2) - 1;
    (off >= 0 && (off & align_mask) == 0 && ((off as u32) >> log2) < 4096) || (-256..=255).contains(&off)
}

#[inline]
fn fits_ldp_stp_imm(size: MemSize, off: i32) -> bool {
    match size {
        MemSize::U64 | MemSize::F64 => (off & 7) == 0 && (-512..=504).contains(&off),
        MemSize::U32 | MemSize::F32 => (off & 3) == 0 && (-256..=252).contains(&off),
        MemSize::V128 => (off & 15) == 0 && (-1024..=1008).contains(&off),
        _ => false,
    }
}

/// True iff every half-open segment `[a, b)` in `inner` is completely contained within some `[c, d)` in `outer`.
#[inline]
fn ranges_cover(outer: &[(u32, u32)], inner: &[(u32, u32)]) -> bool {
    if inner.is_empty() {
        return true;
    }
    let mut oi = 0usize;
    for &(a, b) in inner {
        while oi < outer.len() && outer[oi].1 < b {
            oi += 1;
        }
        if oi >= outer.len() || outer[oi].0 > a {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy, Debug)]
struct Interval {
    vreg: u32,
    class: RegClass,
    start: u32,
    end: u32,
    range_off: u32,
    range_len: u32,
    weight: f64,
    /// Bitmask of physical registers in this bank clobbered by calls/TLS/lpads crossed by this interval.
    call_clob: u32,
    used_in_hot: bool,
    is_remat: bool,
    in_loop: bool,
    hint: u8,
}

#[derive(Clone, Copy, Debug)]
struct RegSlot {
    start: u32,
    end: u32,
    range_off: u32,
    range_len: u32,
}

/// FTLC #4: Thread-local reusable scratch bundle for `linear_scan_bank` (eliminates 128 `Vec` alloc/drops per fn!).
struct LinearScanScratch {
    reg_slots: [Vec<RegSlot>; 32],
    hint_spans: [Vec<(u32, u32, usize)>; 32],
}

impl Default for LinearScanScratch {
    fn default() -> Self {
        Self {
            reg_slots: std::array::from_fn(|_| Vec::new()),
            hint_spans: std::array::from_fn(|_| Vec::new()),
        }
    }
}

impl LinearScanScratch {
    fn reset(&mut self) {
        for v in &mut self.reg_slots {
            v.clear();
            if v.capacity() > 4096 {
                v.shrink_to(0);
            }
        }
        for v in &mut self.hint_spans {
            v.clear();
            if v.capacity() > 4096 {
                v.shrink_to(0);
            }
        }
    }
}

/// FTLC #4: Thread-local reusable scratch bundle for `allocate_with_reserved` + `compute_liveness`,
/// including a flat intrusive segment arena (`seg_head`/`seg_tail`/`seg_len`/`seg_nodes`) that eliminates
/// ALL `n_vregs` per-vreg `Vec<(u32, u32)>` heap allocations!
#[derive(Default)]
struct RaScratch {
    use_sets: Vec<u64>,
    def_sets: Vec<u64>,
    live_in: Vec<u64>,
    live_out: Vec<u64>,
    blk_start: Vec<u32>,
    blk_end: Vec<u32>,
    iv_start: Vec<u32>,
    iv_end: Vec<u32>,
    iv_weight: Vec<f64>,
    raw_weight: Vec<f64>,
    call_clob: Vec<u32>,
    used_in_hot: Vec<bool>,
    max_use_loop_depth: Vec<u16>,
    seg_head: Vec<u32>,
    seg_tail: Vec<u32>,
    seg_len: Vec<u32>,
    seg_nodes: Vec<(u32, u32, u32)>,
    all_ranges: Vec<(u32, u32)>,
    range_slice: Vec<(u32, u32)>,
    def_count: Vec<u32>,
    remat_cand: Vec<Option<RematDef>>,
    add_imm_cand: Vec<Option<(u32, bool, u16, bool)>>,
    def_block: Vec<u32>,
    def_pos: Vec<u32>,
    cur_end: Vec<u32>,
    active_in_blk: Vec<u32>,
    blk_segs: Vec<(u32, u32, u32)>,
    remat_def: Vec<Option<RematDef>>,
    buddy: Vec<[u32; 2]>,
    alloc: Vec<Option<Loc>>,
    gpr_ivs: Vec<Interval>,
    fpr_ivs: Vec<Interval>,
    spill_bytes: Vec<(u32, u32)>,
    cold_call_vregs: Vec<u32>,
    // Wave 128: Reusable `coalesce_parcopies` buffers (eliminates `n_vregs` per-vreg `Vec<u32>` allocs/function!).
    coal_cands: Vec<(u16, u32, u32)>,
    coal_uf: Vec<u32>,
    coal_use_cnt: Vec<u32>,
    coal_is_zero_def: Vec<bool>,
    coal_live_tmp: Vec<u64>,
    coal_merged_blks: Vec<u32>,
    coal_vb_pool: Vec<Vec<u32>>,
    coal_vb_touched: Vec<u32>,
}

impl RaScratch {
    fn trim_huge(&mut self) {
        const CAP: usize = 65_536;
        macro_rules! trim {
            ($($f:ident),* $(,)?) => {
                $(
                    self.$f.clear();
                    if self.$f.capacity() > CAP {
                        self.$f.shrink_to(0);
                    }
                )*
            };
        }
        trim!(
            use_sets, def_sets, live_in, live_out, blk_start, blk_end, iv_start, iv_end, iv_weight, raw_weight,
            call_clob, used_in_hot, max_use_loop_depth, seg_head, seg_tail, seg_len, seg_nodes,
            all_ranges, range_slice, def_count, remat_cand, add_imm_cand, def_block, def_pos,
            cur_end, active_in_blk, blk_segs, remat_def, buddy, alloc, gpr_ivs, fpr_ivs,
            spill_bytes, cold_call_vregs,
            coal_cands, coal_uf, coal_use_cnt, coal_is_zero_def, coal_live_tmp, coal_merged_blks, coal_vb_touched,
        );
        if self.coal_vb_pool.capacity() > 4096 {
            self.coal_vb_pool.clear();
            self.coal_vb_pool.shrink_to(0);
        }
    }
}

thread_local! {
    static LS_SCRATCH: RefCell<LinearScanScratch> = RefCell::new(LinearScanScratch::default());
    static RA_SCRATCH: RefCell<RaScratch> = RefCell::new(RaScratch::default());
}

#[inline]
fn reset_fill<T: Clone>(v: &mut Vec<T>, n: usize, val: T) {
    v.clear();
    v.resize(n, val);
}

/// Exact two-pointer half-open `[lo, hi)` overlap check between two sorted disjoint live-range lists.
#[inline]
fn ranges_overlap(a: &[(u32, u32)], b: &[(u32, u32)]) -> bool {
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

/// Calls `f(vreg)` for every virtual register READ by `inst`.
fn for_each_vreg_use(inst: &MInst, mut f: impl FnMut(VReg)) {
    let mut g = |v: VReg| {
        if !v.is_phys() && v != VReg::INVALID {
            f(v);
        }
    };
    match inst {
        MInst::Nop
        | MInst::MovImm { .. }
        | MInst::SlotAddr { .. }
        | MInst::ParamAddr { .. }
        | MInst::LoadStackParam { .. }
        | MInst::GlobalAddr { .. }
        | MInst::TlsAddr { .. }
        | MInst::LdrSlot { .. }
        | MInst::LdrSpill { .. }
        | MInst::SlotCopy { .. }
        | MInst::VecMovi { .. }
        | MInst::Fence { .. }
        | MInst::Cset { .. }
        | MInst::Jump(_)
        | MInst::BCond { .. }
        | MInst::Ret { .. }
        | MInst::Trap => {}
        MInst::Mov { src, .. }
        | MInst::StoreStackArg { src, .. }
        | MInst::AddSubImm { lhs: src, .. }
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
        | MInst::FltUn { src, .. }
        | MInst::IntToFlt { src, .. }
        | MInst::FltToInt { src, .. }
        | MInst::FpCvt { src, .. }
        | MInst::FMovGpr { src, .. }
        | MInst::LdrImm { base: src, .. }
        | MInst::LdpImm { base: src, .. }
        | MInst::LdpPost { base: src, .. }
        | MInst::LdrPost { base: src, .. }
        | MInst::StrSlot { src, .. }
        | MInst::StrSpill { src, .. }
        | MInst::Prefetch { base: src, .. }
        | MInst::AtomicLoad { ptr: src, .. }
        | MInst::VecSplat { src, .. }
        | MInst::VecLd1r { base: src, .. }
        | MInst::VecUn { src, .. }
        | MInst::VecExtract { vec: src, .. }
        | MInst::VecReduceAdd { vec: src, .. }
        | MInst::Neon1 { src, .. }
        | MInst::Cbz { reg: src, .. }
        | MInst::Tbz { reg: src, .. } => g(*src),
        MInst::AluShift { lhs, rhs, .. }
        | MInst::AddExt { lhs, rhs, .. }
        | MInst::Mul { lhs, rhs, .. }
        | MInst::MulH { lhs, rhs, .. }
        | MInst::Div { lhs, rhs, .. }
        | MInst::ShiftReg { lhs, rhs, .. }
        | MInst::Extr { hi: lhs, lo: rhs, .. }
        | MInst::BitfieldInsert { dst: lhs, src: rhs, .. }
        | MInst::AddSubFlags { lhs, rhs, .. }
        | MInst::AndsReg { lhs, rhs, .. }
        | MInst::AdcSbc { lhs, rhs, .. }
        | MInst::CmpReg { lhs, rhs, .. }
        | MInst::CCmpReg { lhs, rhs, .. }
        | MInst::TstReg { lhs, rhs, .. }
        | MInst::IntOvf { lhs, rhs, .. }
        | MInst::FltBin { lhs, rhs, .. }
        | MInst::FCmp { lhs, rhs, .. }
        | MInst::CSel { tval: lhs, fval: rhs, .. }
        | MInst::FCSel { tval: lhs, fval: rhs, .. }
        | MInst::StrImm { src: lhs, base: rhs, .. }
        | MInst::StrPost { src: lhs, base: rhs, .. }
        | MInst::LdrReg { base: lhs, idx: rhs, .. }
        | MInst::MemCpy { dst: lhs, src: rhs, .. }
        | MInst::AtomicStore { ptr: lhs, val: rhs, .. }
        | MInst::AtomicRmw { ptr: lhs, val: rhs, .. }
        | MInst::VecBin { lhs, rhs, .. }
        | MInst::VecXar { lhs, rhs, .. }
        | MInst::VecPmull { lhs, rhs, .. }
        | MInst::Crc32 { acc: lhs, val: rhs, .. }
        | MInst::Neon2 { lhs, rhs, .. }
        | MInst::VecInsert { vec: lhs, val: rhs, .. } => {
            g(*lhs);
            g(*rhs);
        }
        MInst::MAdd { lhs, rhs, acc, .. }
        | MInst::FMAdd { lhs, rhs, acc, .. }
        | MInst::VecDot { lhs, rhs, acc, .. }
        | MInst::NeonAcc { lhs, rhs, acc, .. } => {
            g(*lhs);
            g(*rhs);
            g(*acc);
        }
        MInst::StrReg { src, base, idx, .. } => {
            g(*src);
            g(*base);
            g(*idx);
        }
        MInst::StpImm { src1, src2, base, .. } | MInst::StpPost { src1, src2, base, .. } => {
            g(*src1);
            g(*src2);
            g(*base);
        }
        MInst::AtomicCas { ptr, expected, desired, .. } => {
            g(*ptr);
            g(*expected);
            g(*desired);
        }
        MInst::VecBsl { mask, tval, fval, .. }
        | MInst::VecTernary { a: mask, b: tval, c: fval, .. } => {
            g(*mask);
            g(*tval);
            g(*fval);
        }
        MInst::ParCopy(moves) => {
            for m in moves {
                g(m.src);
            }
        }
        MInst::Call { target, .. } | MInst::TailCall { target, .. } => {
            if let MCallTarget::Indirect(v) = target {
                g(*v);
            }
        }
    }
}

/// Calls `f(vreg)` for every virtual register DEFINED by `inst`.
fn for_each_vreg_def(inst: &MInst, mut f: impl FnMut(VReg)) {
    let mut g = |v: VReg| {
        if !v.is_phys() && v != VReg::INVALID {
            f(v);
        }
    };
    match inst {
        MInst::MovImm { dst, .. }
        | MInst::Mov { dst, .. }
        | MInst::SlotAddr { dst, .. }
        | MInst::ParamAddr { dst, .. }
        | MInst::LoadStackParam { dst, .. }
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
        | MInst::IntUn { dst, .. }
        | MInst::Extend { dst, .. }
        | MInst::AddSubFlags { dst, .. }
        | MInst::AndsReg { dst, .. }
        | MInst::AdcSbc { dst, .. }
        | MInst::Cset { dst, .. }
        | MInst::CSel { dst, .. }
        | MInst::FltBin { dst, .. }
        | MInst::FltUn { dst, .. }
        | MInst::FMAdd { dst, .. }
        | MInst::FCSel { dst, .. }
        | MInst::IntToFlt { dst, .. }
        | MInst::FltToInt { dst, .. }
        | MInst::FpCvt { dst, .. }
        | MInst::FMovGpr { dst, .. }
        | MInst::LdrImm { dst, .. }
        | MInst::LdrReg { dst, .. }
        | MInst::LdrSlot { dst, .. }
        | MInst::LdrSpill { dst, .. }
        | MInst::AtomicLoad { dst, .. }
        | MInst::AtomicRmw { dst, .. }
        | MInst::VecSplat { dst, .. }
        | MInst::VecLd1r { dst, .. }
        | MInst::VecBin { dst, .. }
        | MInst::VecUn { dst, .. }
        | MInst::VecBsl { dst, .. }
        | MInst::VecTernary { dst, .. }
        | MInst::VecXar { dst, .. }
        | MInst::VecPmull { dst, .. }
        | MInst::VecDot { dst, .. }
        | MInst::Crc32 { dst, .. }
        | MInst::VecExtract { dst, .. }
        | MInst::VecInsert { dst, .. }
        | MInst::VecReduceAdd { dst, .. }
        | MInst::Neon1 { dst, .. }
        | MInst::Neon2 { dst, .. }
        | MInst::NeonAcc { dst, .. }
        | MInst::VecMovi { dst, .. } => g(*dst),
        MInst::IntOvf { dst_val, dst_ovf, .. } => {
            g(*dst_val);
            g(*dst_ovf);
        }
        MInst::AtomicCas { dst_old, dst_ok, .. } => {
            g(*dst_old);
            g(*dst_ok);
        }
        MInst::LdpImm { dst1, dst2, .. } => {
            g(*dst1);
            g(*dst2);
        }
        MInst::LdpPost { dst1, dst2, base, .. } => {
            g(*dst1);
            g(*dst2);
            g(*base);
        }
        MInst::LdrPost { dst, base, .. } => {
            g(*dst);
            g(*base);
        }
        MInst::StrPost { base, .. } | MInst::StpPost { base, .. } => {
            g(*base);
        }
        MInst::ParCopy(moves) => {
            for m in moves {
                g(m.dst);
            }
        }
        _ => {}
    }
}

/// Calls `f(&mut vreg)` for every virtual register operand (def or use) in `inst` (exhaustive over `MInst`).
fn for_each_vreg_mut(inst: &mut MInst, mut f: impl FnMut(&mut VReg)) {
    let mut g = |v: &mut VReg| {
        if !v.is_phys() && *v != VReg::INVALID {
            f(v);
        }
    };
    match inst {
        MInst::Nop
        | MInst::SlotCopy { .. }
        | MInst::Fence { .. }
        | MInst::Jump(_)
        | MInst::BCond { .. }
        | MInst::Ret { .. }
        | MInst::Trap => {}
        MInst::MovImm { dst, .. }
        | MInst::SlotAddr { dst, .. }
        | MInst::ParamAddr { dst, .. }
        | MInst::LoadStackParam { dst, .. }
        | MInst::GlobalAddr { dst, .. }
        | MInst::TlsAddr { dst, .. }
        | MInst::Cset { dst, .. }
        | MInst::LdrSlot { dst, .. }
        | MInst::LdrSpill { dst, .. }
        | MInst::VecMovi { dst, .. } => g(dst),
        MInst::StoreStackArg { src, .. }
        | MInst::CmpImm { lhs: src, .. }
        | MInst::CCmpImm { lhs: src, .. }
        | MInst::TstImm { lhs: src, .. }
        | MInst::StrSlot { src, .. }
        | MInst::StrSpill { src, .. }
        | MInst::Prefetch { base: src, .. }
        | MInst::Cbz { reg: src, .. }
        | MInst::Tbz { reg: src, .. } => g(src),
        MInst::Mov { dst, src, .. }
        | MInst::AddSubImm { dst, lhs: src, .. }
        | MInst::AddSubImmFlags { dst, lhs: src, .. }
        | MInst::AndsImm { dst, lhs: src, .. }
        | MInst::LogicImm { dst, lhs: src, .. }
        | MInst::ShiftImm { dst, lhs: src, .. }
        | MInst::Bitfield { dst, src, .. }
        | MInst::BitfieldInsert { dst, src, .. }
        | MInst::IntUn { dst, src, .. }
        | MInst::Extend { dst, src, .. }
        | MInst::FltUn { dst, src, .. }
        | MInst::IntToFlt { dst, src, .. }
        | MInst::FltToInt { dst, src, .. }
        | MInst::FpCvt { dst, src, .. }
        | MInst::FMovGpr { dst, src, .. }
        | MInst::LdrImm { dst, base: src, .. }
        | MInst::AtomicLoad { dst, ptr: src, .. }
        | MInst::VecSplat { dst, src, .. }
        | MInst::VecLd1r { dst, base: src, .. }
        | MInst::VecUn { dst, src, .. }
        | MInst::VecExtract { dst, vec: src, .. }
        | MInst::VecReduceAdd { dst, vec: src, .. }
        | MInst::Neon1 { dst, src, .. } => {
            g(dst);
            g(src);
        }
        MInst::CmpReg { lhs, rhs, .. }
        | MInst::CCmpReg { lhs, rhs, .. }
        | MInst::TstReg { lhs, rhs, .. }
        | MInst::FCmp { lhs, rhs, .. }
        | MInst::StrImm { src: lhs, base: rhs, .. }
        | MInst::MemCpy { dst: lhs, src: rhs, .. }
        | MInst::AtomicStore { ptr: lhs, val: rhs, .. } => {
            g(lhs);
            g(rhs);
        }
        MInst::AluShift { dst, lhs, rhs, .. }
        | MInst::AddExt { dst, lhs, rhs, .. }
        | MInst::Mul { dst, lhs, rhs, .. }
        | MInst::MulH { dst, lhs, rhs, .. }
        | MInst::Div { dst, lhs, rhs, .. }
        | MInst::ShiftReg { dst, lhs, rhs, .. }
        | MInst::Extr { dst, hi: lhs, lo: rhs, .. }
        | MInst::AddSubFlags { dst, lhs, rhs, .. }
        | MInst::AndsReg { dst, lhs, rhs, .. }
        | MInst::AdcSbc { dst, lhs, rhs, .. }
        | MInst::CSel { dst, tval: lhs, fval: rhs, .. }
        | MInst::FltBin { dst, lhs, rhs, .. }
        | MInst::FCSel { dst, tval: lhs, fval: rhs, .. }
        | MInst::LdrReg { dst, base: lhs, idx: rhs, .. }
        | MInst::AtomicRmw { dst, ptr: lhs, val: rhs, .. }
        | MInst::VecBin { dst, lhs, rhs, .. }
        | MInst::VecXar { dst, lhs, rhs, .. }
        | MInst::VecPmull { dst, lhs, rhs }
        | MInst::Crc32 { dst, acc: lhs, val: rhs, .. }
        | MInst::Neon2 { dst, lhs, rhs, .. }
        | MInst::VecInsert { dst, vec: lhs, val: rhs, .. } => {
            g(dst);
            g(lhs);
            g(rhs);
        }
        MInst::LdpImm { dst1, dst2, base, .. } | MInst::LdpPost { dst1, dst2, base, .. } => {
            g(dst1);
            g(dst2);
            g(base);
        }
        MInst::LdrPost { dst, base, .. } | MInst::StrPost { src: dst, base, .. } => {
            g(dst);
            g(base);
        }
        MInst::StpImm { src1, src2, base, .. }
        | MInst::StpPost { src1, src2, base, .. }
        | MInst::StrReg { src: src1, base: src2, idx: base, .. } => {
            g(src1);
            g(src2);
            g(base);
        }
        MInst::MAdd { dst, lhs, rhs, acc, .. }
        | MInst::FMAdd { dst, lhs, rhs, acc, .. }
        | MInst::VecDot { dst, lhs, rhs, acc, .. }
        | MInst::NeonAcc { dst, lhs, rhs, acc, .. } => {
            g(dst);
            g(lhs);
            g(rhs);
            g(acc);
        }
        MInst::IntOvf { dst_val, dst_ovf, lhs, rhs, .. } => {
            g(dst_val);
            g(dst_ovf);
            g(lhs);
            g(rhs);
        }
        MInst::AtomicCas { dst_old, dst_ok, ptr, expected, desired, .. } => {
            g(dst_old);
            g(dst_ok);
            g(ptr);
            g(expected);
            g(desired);
        }
        MInst::VecBsl { dst, mask, tval, fval }
        | MInst::VecTernary { dst, a: mask, b: tval, c: fval, .. } => {
            g(dst);
            g(mask);
            g(tval);
            g(fval);
        }
        MInst::ParCopy(moves) => {
            for m in moves {
                g(&mut m.dst);
                g(&mut m.src);
            }
        }
        MInst::Call { target, .. } | MInst::TailCall { target, .. } => {
            if let MCallTarget::Indirect(v) = target {
                g(v);
            }
        }
    }
}

/// Computes exact per-block bitset liveness (`live_in`, `live_out`) for `mf` directly into reusable scratch buffers.
fn compute_liveness_into(
    mf: &MFunc,
    n_vregs: usize,
    n_words: usize,
    use_sets: &mut Vec<u64>,
    def_sets: &mut Vec<u64>,
    live_in: &mut Vec<u64>,
    live_out: &mut Vec<u64>,
) {
    let _t = crate::timing::scope("analysis: liveness");
    let n_blocks = mf.blocks.len();
    let total = n_blocks * n_words;
    reset_fill(use_sets, total, 0u64);
    reset_fill(def_sets, total, 0u64);
    reset_fill(live_out, total, 0u64);
    if n_blocks == 1 && mf.blocks[0].succs.is_empty() {
        for inst in &mf.blocks[0].insts {
            for_each_vreg_use(inst, |v| {
                let idx = v.index();
                if idx < n_vregs {
                    let w = idx >> 6;
                    let bit = 1u64 << (idx & 63);
                    if (def_sets[w] & bit) == 0 {
                        use_sets[w] |= bit;
                    }
                }
            });
            for_each_vreg_def(inst, |v| {
                let idx = v.index();
                if idx < n_vregs {
                    def_sets[idx >> 6] |= 1u64 << (idx & 63);
                }
            });
        }
        live_in.clear();
        live_in.extend_from_slice(use_sets);
        return;
    }
    for (bi, blk) in mf.blocks.iter().enumerate() {
        let base = bi * n_words;
        for inst in &blk.insts {
            for_each_vreg_use(inst, |v| {
                let idx = v.index();
                if idx < n_vregs {
                    let w = idx >> 6;
                    let bit = 1u64 << (idx & 63);
                    if (def_sets[base + w] & bit) == 0 {
                        use_sets[base + w] |= bit;
                    }
                }
            });
            for_each_vreg_def(inst, |v| {
                let idx = v.index();
                if idx < n_vregs {
                    let w = idx >> 6;
                    let bit = 1u64 << (idx & 63);
                    def_sets[base + w] |= bit;
                }
            });
        }
    }

    live_in.clear();
    live_in.extend_from_slice(use_sets);
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n_blocks).rev() {
            let succs = &mf.blocks[bi].succs;
            if succs.is_empty() {
                continue;
            }
            let base = bi * n_words;
            let mut out_changed = false;
            for &succ in succs {
                let sbase = (succ as usize) * n_words;
                for w in 0..n_words {
                    let old = live_out[base + w];
                    let nw = old | live_in[sbase + w];
                    if nw != old {
                        live_out[base + w] = nw;
                        out_changed = true;
                    }
                }
            }
            if out_changed {
                for w in 0..n_words {
                    let old = live_in[base + w];
                    let nw = use_sets[base + w] | (live_out[base + w] & !def_sets[base + w]);
                    if nw != old {
                        live_in[base + w] = nw;
                        changed = true;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
fn compute_liveness(mf: &MFunc, n_vregs: usize, n_words: usize) -> (Vec<u64>, Vec<u64>) {
    let (mut u, mut d, mut li, mut lo) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    compute_liveness_into(mf, n_vregs, n_words, &mut u, &mut d, &mut li, &mut lo);
    (li, lo)
}

/// Exact interference check between two virtual registers `a` and `b` using precomputed `live_out` bitsets.
/// Exact interference check between two non-physical vregs `a` and `b` using pre-indexed `vreg_blocks`:
/// 1) Fast `O(n_blocks)` bitmask check on `live_out` (2 loads per block, zero instruction scanning).
/// 2) Exact backward per-instruction check ONLY on blocks in `vreg_blocks[a] U vreg_blocks[b]` (typically 2-4 blocks!).
fn vregs_interfere_indexed(
    mf: &MFunc,
    live_out: &[u64],
    n_words: usize,
    a: u32,
    b: u32,
    vreg_blocks: &[Vec<u32>],
) -> bool {
    let a_vr = VReg(a);
    let b_vr = VReg(b);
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
            match inst {
                MInst::ParCopy(moves) => {
                    let mut def_a = false;
                    let mut def_b = false;
                    let mut use_a = false;
                    let mut use_b = false;
                    let mut a_from_b = false;
                    let mut b_from_a = false;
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
                    let mut def_a = false;
                    let mut def_b = false;
                    let mut use_a = false;
                    let mut use_b = false;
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
                    let a_from_b = matches!(inst, MInst::Mov { dst, src, .. } if *dst == a_vr && *src == b_vr);
                    let b_from_a = matches!(inst, MInst::Mov { dst, src, .. } if *dst == b_vr && *src == a_vr);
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

    // Walk sorted unique union of `vreg_blocks[a]` and `vreg_blocks[b]` with zero allocations.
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
fn is_sinkable_pure_vreg_alu(inst: &MInst) -> bool {
    let ok_op = matches!(
        inst,
        MInst::AddSubImm { .. }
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
    if !ok_op {
        return false;
    }
    let mut any_phys = false;
    for_each_vreg_use(inst, |v| {
        if v.is_phys() {
            any_phys = true;
        }
    });
    for_each_vreg_def(inst, |v| {
        if v.is_phys() {
            any_phys = true;
        }
    });
    !any_phys
}

#[inline]
fn is_block_end_barrier(inst: &MInst) -> bool {
    matches!(
        inst,
        MInst::ParCopy(_)
            | MInst::Jump(_)
            | MInst::BCond { .. }
            | MInst::Cbz { .. }
            | MInst::Tbz { .. }
            | MInst::Ret { .. }
            | MInst::TailCall { .. }
            | MInst::Trap
            // The landing pad may read what is defined before it.
            | MInst::Call { lpad: Some(_), .. }
    )
}

/// Sinks pure loop-backedge Phi-update instructions (e.g. 4× unrolled affine `n4 = sub n_phi, #4`, `s4 = sub s_phi, #12`)
/// past the last intra-block use of `phi_v` so `phi_v` and `next_v` no longer artificially interfere, allowing
/// `coalesce_parcopies` to coalesce `next_v` directly onto `phi_v` with zero backedge `mov`s or trampolines!
fn sink_backedge_phi_defs(mf: &mut MFunc, n_vregs: usize, n_words: usize, live_out: &[u64]) {
    if n_vregs > 8192 || mf.blocks.len() > 1024 {
        return;
    }
    let mut pairs: Vec<(u32, u32)> = Vec::new();
    for blk in &mf.blocks {
        let mut depth = blk.loop_depth;
        for &s in &blk.succs {
            depth = depth.max(mf.blocks[s as usize].loop_depth);
        }
        if depth == 0 {
            continue;
        }
        for inst in &blk.insts {
            if let MInst::ParCopy(moves) = inst {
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

    // Find single-definition block for each VReg (`u32::MAX` = none, `u32::MAX - 1` = multiple).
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
        // If `phi_v` is live-out of `bi`, sinking inside `bi` cannot remove cross-block interference.
        let pw = (phi_v as usize) >> 6;
        let pb = 1u64 << ((phi_v as usize) & 63);
        if (live_out[bi * n_words + pw] & pb) != 0 {
            continue;
        }

        let blk = &mut mf.blocks[bi];
        let end_lim = blk.insts.iter().position(is_block_end_barrier).unwrap_or(blk.insts.len());
        let next_vr = VReg(next_v);
        let phi_vr = VReg(phi_v);

        let mut def_idx = None;
        for (idx, inst) in blk.insts[..end_lim].iter().enumerate() {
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

        // Find last use of `phi_v` before the block's ParCopy/terminator region.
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

        // Collect source VRegs of `blk.insts[def_idx]` (at most 3 for `MAdd`).
        let mut srcs = [VReg(u32::MAX); 4];
        let mut n_srcs = 0usize;
        for_each_vreg_use(&blk.insts[def_idx], |v| {
            if n_srcs < 4 {
                srcs[n_srcs] = v;
                n_srcs += 1;
            }
        });

        // Verify `next_v` is not read and none of `srcs` are redefined in `(def_idx + 1)..=last_phi_use`.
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

/// Returns `(gpr_mask, fpr_mask)` of fixed physical registers explicitly WRITTEN by `inst` (including `ParCopy` dsts).
/// Every virtual register live across `inst` must avoid these physical registers so fixed ABI writes never clobber it!
#[inline]
fn inst_phys_def_masks(inst: &MInst) -> (u32, u32) {
    let mut gpr = 0u32;
    let mut fpr = 0u32;
    match inst {
        MInst::ParCopy(moves) => {
            for m in moves {
                if m.dst.is_phys() {
                    let r = m.dst.phys_num();
                    match m.class {
                        RegClass::Gpr if r < 31 => gpr |= 1u32 << r,
                        RegClass::Fpr | RegClass::Vec if r < 32 => fpr |= 1u32 << r,
                        _ => {}
                    }
                }
            }
        }
        _ => {
            crate::peep_a64::for_each_phys_def(inst, |r, is_gpr| {
                if is_gpr {
                    if r < 31 {
                        gpr |= 1u32 << r;
                    }
                } else if r < 32 {
                    fpr |= 1u32 << r;
                }
            });
        }
    }
    (gpr, fpr)
}

/// Pre-regalloc exact SSA `ParCopy` Phi coalescing: eliminates loop-carried `Phi` back-edge copies (both GPRs and
/// NEON `V128` accumulators) even when linear-scan `[start, end]` intervals would falsely overlap across trampoline blocks!
fn coalesce_parcopies(mf: &mut MFunc, n_vregs: usize, n_words: usize, sc: &mut RaScratch) -> bool {
    let n_blocks = mf.blocks.len();
    if n_vregs > 32_768 || n_blocks > 4096 {
        return false;
    }
    let has_any_cand = mf.blocks.iter().any(|blk| {
        blk.insts.iter().any(|inst| match inst {
            MInst::ParCopy(moves) => moves.iter().any(|m| !m.dst.is_phys() && !m.src.is_phys() && m.dst != m.src),
            MInst::Mov { dst, src, .. } => !dst.is_phys() && !src.is_phys() && dst != src,
            _ => false,
        })
    });
    if !has_any_cand {
        return false;
    }

    // Collect `(priority, dst, src)` from BOTH `ParCopy` groups AND `MInst::Mov` (prioritizing loop latches / higher `loop_depth`!)
    // and pre-index `vreg_blocks[v]` (sorted unique block list mentioning `v`) in a single linear pass using reusable `RaScratch`!
    let RaScratch {
        live_in,
        live_out,
        call_clob,
        def_count: def_cnt,
        coal_cands: cands,
        coal_uf: uf,
        coal_use_cnt: use_cnt,
        coal_is_zero_def: is_zero_def,
        coal_live_tmp: live_tmp,
        coal_merged_blks: merged_blks,
        coal_vb_pool: vreg_blocks,
        coal_vb_touched: vb_touched,
        ..
    } = sc;
    cands.clear();
    if vreg_blocks.len() < n_vregs {
        vreg_blocks.resize_with(n_vregs, Vec::new);
    }
    vb_touched.clear();
    reset_fill(call_clob, n_vregs, 0u32);
    reset_fill(def_cnt, n_vregs, 0u32);
    reset_fill(use_cnt, n_vregs, 0u32);
    reset_fill(is_zero_def, n_vregs, false);
    let entry_is_cold = mf.blocks.first().is_some_and(|b| b.is_cold);

    for (bi, blk) in mf.blocks.iter().enumerate() {
        let bi_u32 = bi as u32;
        let mut depth = blk.loop_depth;
        for &s in &blk.succs {
            depth = depth.max(mf.blocks[s as usize].loop_depth);
        }
        let mut has_call_or_phys_def = false;
        let mut blk_call_count = 0usize;
        for inst in &blk.insts {
            let (pg, pf) = inst_phys_def_masks(inst);
            if matches!(inst, MInst::Call { .. }) {
                blk_call_count += 1;
                has_call_or_phys_def = true;
            } else if matches!(inst, MInst::TlsAddr { .. }) || (pg | pf) != 0 {
                has_call_or_phys_def = true;
            }
            if let MInst::MovImm { dst, val: 0, .. } = *inst
                && !dst.is_phys()
                && dst.index() < n_vregs
            {
                is_zero_def[dst.index()] = true;
            }
            for_each_vreg_def(inst, |v| {
                let vi = v.index();
                if vi < n_vregs {
                    def_cnt[vi] = def_cnt[vi].saturating_add(1);
                    let vb = &mut vreg_blocks[vi];
                    if vb.is_empty() {
                        vb_touched.push(vi as u32);
                        vb.push(bi_u32);
                    } else if vb[vb.len() - 1] != bi_u32 {
                        vb.push(bi_u32);
                    }
                }
            });
            for_each_vreg_use(inst, |v| {
                let vi = v.index();
                if vi < n_vregs {
                    use_cnt[vi] = use_cnt[vi].saturating_add(1);
                    let vb = &mut vreg_blocks[vi];
                    if vb.is_empty() {
                        vb_touched.push(vi as u32);
                        vb.push(bi_u32);
                    } else if vb[vb.len() - 1] != bi_u32 {
                        vb.push(bi_u32);
                    }
                }
            });
            match inst {
                MInst::ParCopy(moves) => {
                    for m in moves {
                        if !m.dst.is_phys() && !m.src.is_phys() && m.dst != m.src {
                            let (d, s) = (m.dst.0, m.src.0);
                            if mf.vreg_class[d as usize] == mf.vreg_class[s as usize] {
                                cands.push((depth, d, s));
                            }
                        }
                    }
                }
                MInst::Mov { dst, src, .. } if !dst.is_phys() && !src.is_phys() && dst != src => {
                    let (d, s) = (dst.0, src.0);
                    if mf.vreg_class[d as usize] == mf.vreg_class[s as usize] {
                        cands.push((depth, d, s));
                    }
                }
                _ => {}
            }
        }
        if has_call_or_phys_def {
            let base = bi * n_words;
            live_tmp.clear();
            live_tmp.extend_from_slice(&live_out[base..base + n_words]);
            let live = live_tmp.as_mut_slice();
            for inst in blk.insts.iter().rev() {
                if let MInst::Call { lpad: Some(lp), .. } = *inst {
                    let lpi = lp as usize;
                    if lpi < n_blocks {
                        let lp_base = lpi * n_words;
                        for w in 0..n_words {
                            let mut m = live_in[lp_base + w];
                            while m != 0 {
                                let tz = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let v = (w << 6) + tz;
                                if v < n_vregs {
                                    call_clob[v] |= match mf.vreg_class[v] {
                                        RegClass::Gpr => CALLER_SAVED_GPR_MASK,
                                        RegClass::Fpr => CALLER_SAVED_FPR_MASK,
                                        RegClass::Vec => u32::MAX,
                                    };
                                }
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
                let (pg, pf) = inst_phys_def_masks(inst);
                if (pg | pf) != 0 {
                    for (w, &bits) in live.iter().enumerate() {
                        let mut m = bits;
                        while m != 0 {
                            let tz = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let v = (w << 6) + tz;
                            if v < n_vregs {
                                call_clob[v] |= match mf.vreg_class[v] {
                                    RegClass::Gpr => pg,
                                    RegClass::Fpr | RegClass::Vec => pf,
                                };
                            }
                        }
                    }
                }
                match *inst {
                    MInst::Call {
                        arg_gpr_mask,
                        arg_fpr_mask,
                        ret_gpr_mask,
                        ret_fpr_mask,
                        clobber_gpr,
                        clobber_fpr,
                        ..
                    } => {
                        let cold_wrap = bi > 0
                            && blk.is_cold
                            && !entry_is_cold
                            && (1..=4).contains(&blk_call_count);
                        let eff_gpr = if cold_wrap {
                            (arg_gpr_mask as u32) | (ret_gpr_mask as u32)
                        } else {
                            clobber_gpr
                        };
                        let eff_fpr = if cold_wrap {
                            (arg_fpr_mask as u32) | (ret_fpr_mask as u32)
                        } else {
                            clobber_fpr & CALLER_SAVED_FPR_MASK
                        };
                        let eff_vec = if cold_wrap {
                            (arg_fpr_mask as u32) | (ret_fpr_mask as u32) | CALLEE_FPR_MASK
                        } else {
                            clobber_fpr | CALLEE_FPR_MASK
                        };
                        for (w, &bits) in live.iter().enumerate() {
                            let mut m = bits;
                            while m != 0 {
                                let tz = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let v = (w << 6) + tz;
                                if v < n_vregs {
                                    call_clob[v] |= match mf.vreg_class[v] {
                                        RegClass::Gpr => eff_gpr,
                                        RegClass::Fpr => eff_fpr,
                                        RegClass::Vec => eff_vec,
                                    };
                                }
                            }
                        }
                    }
                    MInst::TlsAddr { .. } => {
                        // Darwin ARM64 TLV (`_tlv_get_addr`), Linux ELF Local-Exec (`mrs tpidr_el0`), and
                        // Linux ELF TLSDESC all preserve `x2..=x15` and ALL `v0..=v31` (clobbering only `x0,x1,x16,x17,lr`)!
                        const TLS_ADDR_CLOBBER_GPR: u32 = (1u32 << 0) | (1u32 << 1) | (1u32 << 16) | (1u32 << 17);
                        for (w, &bits) in live.iter().enumerate() {
                            let mut m = bits;
                            while m != 0 {
                                let tz = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let v = (w << 6) + tz;
                                if v < n_vregs && mf.vreg_class[v] == RegClass::Gpr {
                                    call_clob[v] |= TLS_ADDR_CLOBBER_GPR;
                                }
                            }
                        }
                    }
                    _ => {}
                }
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
        for &vi in vb_touched.iter() {
            vreg_blocks[vi as usize].clear();
        }
        vb_touched.clear();
        return false;
    }
    cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

    uf.clear();
    uf.extend(0..n_vregs as u32);
    let find = |uf: &mut [u32], mut x: u32| -> u32 {
        while uf[x as usize] != x {
            uf[x as usize] = uf[uf[x as usize] as usize];
            x = uf[x as usize];
        }
        x
    };

    let mut any = false;
    for ci in 0..cands.len() {
        let (depth, raw_d, raw_s) = cands[ci];
        let a = find(uf, raw_d);
        let b = find(uf, raw_s);
        if a == b {
            continue;
        }
        // NEVER coalesce a multi-use `MovImm(0)` into another vreg/Phi: keeping it separate lets linear-scan
        // rematerialize it directly to `xzr` (0 registers, freeing callee-saved regs like `x23` in `intern_ty`!).
        let a_pure_zero = def_cnt[a as usize] == 1 && is_zero_def[a as usize] && use_cnt[a as usize] > 1;
        let b_pure_zero = def_cnt[b as usize] == 1 && is_zero_def[b as usize] && use_cnt[b as usize] > 1;
        if a_pure_zero || b_pure_zero {
            continue;
        }
        let ha = mf.vreg_hint[a as usize];
        let hb = mf.vreg_hint[b as usize];
        let ca = call_clob[a as usize];
        let cb = call_clob[b as usize];
        // Ignore clobbered hints so two call-crossing values with clobbered Param/Call/Ret hints still coalesce!
        let eff_ha = if ha < 32 && (ca & (1u32 << ha)) != 0 { u8::MAX } else { ha };
        let eff_hb = if hb < 32 && (cb & (1u32 << hb)) != 0 { u8::MAX } else { hb };
        // On cold/non-loop edges (`depth == 0`), preserve distinct usable ABI hints (`Param` vs `Ret`/`Call`);
        // on hot loop backedges (`depth >= 1`), NEVER let a soft entry/exit hint conflict block coalescing!
        if depth == 0 && eff_ha != u8::MAX && eff_hb != u8::MAX && eff_ha != eff_hb {
            continue;
        }
        if mf.vreg_class[a as usize] == RegClass::Vec {
            let bank = ALLOC_CALLER_FPR_MASK | CALLEE_FPR_MASK;
            let a_ok = (bank & !ca) != 0;
            let b_ok = (bank & !cb) != 0;
            let both_ok = (bank & !(ca | cb)) != 0;
            if (a_ok || b_ok) && !both_ok {
                continue;
            }
        }
        if vregs_interfere_indexed(mf, live_out, n_words, a, b, &vreg_blocks) {
            continue;
        }
        // Coalesce `b` into `a` — touch ONLY the blocks in `vreg_blocks[b]` (typically 1-4 blocks)!
        uf[b as usize] = a;
        def_cnt[a as usize] = def_cnt[a as usize].saturating_add(def_cnt[b as usize]);
        use_cnt[a as usize] = use_cnt[a as usize].saturating_add(use_cnt[b as usize]);
        is_zero_def[a as usize] &= is_zero_def[b as usize];
        call_clob[a as usize] = ca | cb;
        if eff_ha == u8::MAX && eff_hb != u8::MAX && (ca & (1u32 << eff_hb)) == 0 {
            mf.vreg_hint[a as usize] = eff_hb;
        } else if eff_ha == u8::MAX || (cb & (1u32 << eff_ha)) != 0 {
            mf.vreg_hint[a as usize] = u8::MAX;
        }
        let a_vr = VReg(a);
        let b_vr = VReg(b);
        let b_blks = std::mem::take(&mut vreg_blocks[b as usize]);
        for &bi_u32 in &b_blks {
            let blk = &mut mf.blocks[bi_u32 as usize];
            for inst in &mut blk.insts {
                for_each_vreg_mut(inst, |v| {
                    if *v == b_vr {
                        *v = a_vr;
                    }
                });
                if let MInst::ParCopy(moves) = inst {
                    moves.retain(|m| m.dst != m.src);
                }
            }
            blk.insts.retain(|inst| match inst {
                MInst::ParCopy(moves) => !moves.is_empty(),
                MInst::Mov { dst, src, .. } => dst != src,
                _ => true,
            });
        }
        // Merge sorted `b_blks` into sorted `vreg_blocks[a]`.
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
        // Soundly merge `b`'s live bits into `a`'s live bits in-place (`O(n_blocks)`).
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
    for &vi in vb_touched.iter() {
        vreg_blocks[vi as usize].clear();
    }
    vb_touched.clear();
    any
}

/// Computes exact natural loop depths on `mf.blocks` via iterative RPO back-edge reachability,
/// combined with any pre-stamped `blk.loop_depth` so `regalloc` NEVER spills hot loop variables due to stale depths.
fn compute_mfunc_loop_depths(mf: &MFunc) -> Vec<u16> {
    let n = mf.blocks.len();
    let mut depths: Vec<u16> = mf.blocks.iter().map(|b| b.loop_depth).collect();
    if n == 0 || n > 4096 {
        return depths;
    }
    // Build predecessor lists + iterative DFS post-order to get RPO indices.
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

    // Group back-edges `latch -> header` (`rpo_idx[header] <= rpo_idx[latch]`) by header and collect natural loop body.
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

/// Allocates physical ARM64 registers for every `VReg` in `mf`, resolves all `ParCopy` groups (with cycle breaking),
/// rewrites all virtual registers to physical `VReg::phys(r)` (inserting spill loads/stores via `x15..x17`/`v29..v31`),
/// and computes the exact Apple Darwin stack frame & `NativeUnwind` layout.
pub fn allocate(mf: &mut MFunc) -> Option<()> {
    allocate_with_reserved(mf, 0, 0)
}

/// Allocates physical ARM64 registers while excluding `reserved_gpr_mask` (e.g. `1<<28` / `1<<27` for **I-02
/// Context Register Pinning**) and forcing `pinned_save_gpr_mask` (callee-saved bitmask `0..10` for `x19..=x28`)
/// to be saved/restored in the function's prologue/epilogue (`BoundaryRoot`!).
pub fn allocate_with_reserved(mf: &mut MFunc, reserved_gpr_mask: u32, pinned_save_gpr_mask: u16) -> Option<()> {
    let mut local_fallback: Option<RaScratch> = None;
    RA_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let res = allocate_with_reserved_inner(mf, reserved_gpr_mask, pinned_save_gpr_mask, &mut guard);
            guard.trim_huge();
            res
        } else {
            let sc = local_fallback.get_or_insert_with(RaScratch::default);
            allocate_with_reserved_inner(mf, reserved_gpr_mask, pinned_save_gpr_mask, sc)
        }
    })
}

fn allocate_with_reserved_inner(
    mf: &mut MFunc,
    reserved_gpr_mask: u32,
    pinned_save_gpr_mask: u16,
    sc: &mut RaScratch,
) -> Option<()> {
    let n_vregs = mf.vreg_class.len();
    let n_blocks = mf.blocks.len();
    if n_blocks == 0 {
        return None;
    }

    // 1. Capture direct physical-register ABI hints (`Param`/`Call`/`Ret`) before `coalesce_parcopies`
    //    (transitive vreg<->vreg hint propagation runs after `crosses_call` so call-crossing vregs never poison
    //    non-call-crossing buddies with dead caller-saved `x0..x7` hints!).
    for blk in &mf.blocks {
        for inst in &blk.insts {
            match inst {
                MInst::Mov { dst, src, .. } if dst.is_phys() != src.is_phys() => {
                    propagate_hint(&mut mf.vreg_hint, *dst, *src);
                }
                MInst::ParCopy(moves) => {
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

    // 2. Exact backward dataflow liveness over bitsets (`u64` words) + pre-regalloc `ParCopy` Phi coalescing!
    let n_words = n_vregs.div_ceil(64).max(1);
    compute_liveness_into(
        mf,
        n_vregs,
        n_words,
        &mut sc.use_sets,
        &mut sc.def_sets,
        &mut sc.live_in,
        &mut sc.live_out,
    );
    sink_backedge_phi_defs(mf, n_vregs, n_words, &sc.live_out);
    // Wave 128: `coalesce_parcopies` already merges `sc.live_in` / `sc.live_out` soundly in-place on every
    // coalesced pair (`O(n_blocks)` bit transfer), avoiding 146k+ redundant full `compute_liveness_into` re-runs!
    let _ = coalesce_parcopies(mf, n_vregs, n_words, sc);
    let live_in = &sc.live_in;
    let live_out = &sc.live_out;

    // 3. Number instructions globally (after coalescing empties trivial ParCopies!).
    reset_fill(&mut sc.blk_start, n_blocks, 0u32);
    reset_fill(&mut sc.blk_end, n_blocks, 0u32);
    let blk_start = &mut sc.blk_start;
    let blk_end = &mut sc.blk_end;
    let mut cur_pos = 0u32;
    for (bi, blk) in mf.blocks.iter().enumerate() {
        blk_start[bi] = cur_pos;
        cur_pos += blk.insts.len() as u32;
        blk_end[bi] = cur_pos.max(blk_start[bi] + 1);
        cur_pos = blk_end[bi];
    }

    // 4. Build EXACT hole-aware live-range segments (`seg_nodes`), EXACT per-block CFG-aware `crosses_call`,
    //    `100^loop_depth` weights, and rematerialization detection!
    let loop_depths = compute_mfunc_loop_depths(mf);
    reset_fill(&mut sc.iv_start, n_vregs, u32::MAX);
    reset_fill(&mut sc.iv_end, n_vregs, 0u32);
    reset_fill(&mut sc.iv_weight, n_vregs, 0.0f64);
    reset_fill(&mut sc.call_clob, n_vregs, 0u32);
    reset_fill(&mut sc.used_in_hot, n_vregs, false);
    reset_fill(&mut sc.max_use_loop_depth, n_vregs, 0u16);
    reset_fill(&mut sc.seg_head, n_vregs, u32::MAX);
    reset_fill(&mut sc.seg_tail, n_vregs, u32::MAX);
    reset_fill(&mut sc.seg_len, n_vregs, 0u32);
    sc.seg_nodes.clear();
    reset_fill(&mut sc.def_count, n_vregs, 0u32);
    reset_fill(&mut sc.remat_cand, n_vregs, None);
    reset_fill(&mut sc.add_imm_cand, n_vregs, None);
    reset_fill(&mut sc.def_block, n_vregs, u32::MAX);
    reset_fill(&mut sc.def_pos, n_vregs, u32::MAX);
    reset_fill(&mut sc.cur_end, n_vregs, u32::MAX);
    sc.active_in_blk.clear();
    sc.blk_segs.clear();
    sc.cold_call_vregs.clear();
    let iv_start = &mut sc.iv_start;
    let iv_end = &mut sc.iv_end;
    let iv_weight = &mut sc.iv_weight;
    let call_clob = &mut sc.call_clob;
    let used_in_hot = &mut sc.used_in_hot;
    let max_use_loop_depth = &mut sc.max_use_loop_depth;
    let seg_head = &mut sc.seg_head;
    let seg_tail = &mut sc.seg_tail;
    let seg_len = &mut sc.seg_len;
    let seg_nodes = &mut sc.seg_nodes;
    let def_count = &mut sc.def_count;
    let remat_cand = &mut sc.remat_cand;
    let add_imm_cand = &mut sc.add_imm_cand;
    let def_block = &mut sc.def_block;
    let def_pos = &mut sc.def_pos;
    let mut phys_cs_written: u16 = 0;

    // Sparse per-block backward liveness workspace (`cur_end[v] != u32::MAX` iff `v` is currently live in `bi`).
    let cur_end = &mut sc.cur_end;
    let active_in_blk = &mut sc.active_in_blk;
    let blk_segs = &mut sc.blk_segs;
    // Cold-call caller-save splitting: calls in `is_cold` non-loop blocks (`bi > 0`) save/restore any live
    // caller-saved GPR/FPR/Vec registers INSIDE the cold block right around the `Call` instead of forcing hot-path
    // values into callee-saved `x19..x28` (eliminating hot prologue/epilogue `stp`/`ldp` on 100% of fast paths!).
    struct ColdCallSite {
        bi: u32,
        ii: u32,
        clobber_gpr: u32,
        clobber_fpr: u32,
        vreg_off: u32,
        vreg_len: u32,
    }
    let mut cold_call_sites: Vec<ColdCallSite> = Vec::new();
    let cold_call_vregs = &mut sc.cold_call_vregs;
    let entry_is_cold = mf.blocks.first().is_some_and(|b| b.is_cold);
    // Pre-compute `used_in_hot` across all hot blocks so cold-call caller-save splitting only wraps hot-path values!
    for blk in &mf.blocks {
        let is_cold_blk = blk.is_cold || matches!(blk.insts.last(), Some(MInst::Trap));
        if !is_cold_blk {
            for inst in &blk.insts {
                for_each_vreg_use(inst, |v| {
                    let i = v.index();
                    if i < n_vregs {
                        used_in_hot[i] = true;
                    }
                });
            }
        }
    }

    for (bi, blk) in mf.blocks.iter().enumerate() {
        let base = bi * n_words;
        let b_lo = blk_start[bi];
        let b_hi = blk_end[bi];
        let is_cold_blk = blk.is_cold || matches!(blk.insts.last(), Some(MInst::Trap));
        let w_factor = if is_cold_blk {
            0.01
        } else {
            16.0f64.powi(loop_depths[bi].min(4) as i32)
        };
        // Wave 118: Allow cold-call caller-save splitting inside hot loops too (`blk.is_cold && !entry_is_cold`
        // regardless of `loop_depths[bi]`), so cold `RawVec::grow_one` / `slab_alloc_slow` / `reserve_rehash` blocks
        // inside hot loops save/restore caller-saved GPRs & 128-bit NEON `V128` vectors INSIDE the cold block instead
        // of spilling every hot loop iteration or dirtying callee-saved `x19..=x28`!
        let cold_call_count = if bi > 0 && blk.is_cold && !entry_is_cold {
            blk.insts.iter().filter(|i| matches!(i, MInst::Call { .. })).count()
        } else {
            0
        };
        let allow_cold_wrap_blk = (1..=4).contains(&cold_call_count);

        // Forward pass for weights, def_count, hot-block usage, and rematerializable candidates.
        for (ii, inst) in blk.insts.iter().enumerate() {
            let pos = b_lo + ii as u32;
            match *inst {
                MInst::MovImm { dst, is64, val } if !dst.is_phys() => {
                    remat_cand[dst.index()] = Some(RematDef::MovImm { is64, val });
                }
                MInst::SlotAddr { dst, slot, off } if !dst.is_phys() => {
                    remat_cand[dst.index()] = Some(RematDef::SlotAddr { slot, off });
                }
                MInst::ParamAddr { dst, off } if !dst.is_phys() => {
                    remat_cand[dst.index()] = Some(RematDef::ParamAddr { off });
                }
                MInst::GlobalAddr { dst, kind }
                    if !dst.is_phys() && !matches!(kind, GlobalKind::ExtDataGot(_)) =>
                {
                    remat_cand[dst.index()] = Some(RematDef::GlobalAddr { kind });
                }
                MInst::AddSubImm { dst, is64: true, is_sub, lhs, imm12, shift12 }
                    if !dst.is_phys() && !lhs.is_phys() && lhs != dst =>
                {
                    add_imm_cand[dst.index()] = Some((lhs.0, is_sub, imm12, shift12));
                }
                // I-02 Context Register Pinning: `AddSubImm(pinned_x28/x27, ±imm12)` is directly rematerializable
                // on `PinnedCallee` (where `pinned_x28/x27` is immutable throughout the function -> 0 spills & folds
                // directly into `ldr`/`str`/`ldp`/`stp`/`prfm [x28, #off ± imm]`!).
                MInst::AddSubImm { dst, is64: true, is_sub, lhs, imm12, shift12 }
                    if !dst.is_phys()
                        && lhs.is_phys()
                        && (19..=28).contains(&lhs.phys_num())
                        && (reserved_gpr_mask & (1u32 << lhs.phys_num())) != 0
                        && (pinned_save_gpr_mask & (1u16 << (lhs.phys_num() - 19))) == 0 =>
                {
                    remat_cand[dst.index()] = Some(RematDef::AddImm {
                        base_r: lhs.phys_num(),
                        is_sub,
                        imm12,
                        shift12,
                    });
                }
                _ => {}
            }
            // Track any explicit pre-regalloc writes to physical callee-saved GPRs (`x19..=x28`).
            match *inst {
                MInst::Mov { dst, class: RegClass::Gpr, .. }
                | MInst::MovImm { dst, .. }
                | MInst::AddSubImm { dst, .. }
                | MInst::AluShift { dst, .. }
                | MInst::LdrImm { dst, .. }
                | MInst::LdrSlot { dst, .. }
                | MInst::LdrSpill { dst, .. }
                    if dst.is_phys() && (19..=28).contains(&dst.phys_num()) =>
                {
                    phys_cs_written |= 1u16 << (dst.phys_num() - 19);
                }
                MInst::ParCopy(ref moves) => {
                    for m in moves {
                        if m.class == RegClass::Gpr && m.dst.is_phys() && (19..=28).contains(&m.dst.phys_num()) {
                            phys_cs_written |= 1u16 << (m.dst.phys_num() - 19);
                        }
                    }
                }
                _ => {}
            }
            for_each_vreg_use(inst, |v| {
                let i = v.index();
                // Weight reads 1.25x defs (each spilled use pays a latency-critical `LdrSpill` reload!).
                iv_weight[i] += 1.25 * w_factor;
                if !is_cold_blk {
                    used_in_hot[i] = true;
                    if loop_depths[bi] > max_use_loop_depth[i] {
                        max_use_loop_depth[i] = loop_depths[bi];
                    }
                }
            });
            for_each_vreg_def(inst, |v| {
                let i = v.index();
                iv_weight[i] += w_factor;
                def_count[i] = def_count[i].saturating_add(1);
                def_block[i] = bi as u32;
                def_pos[i] = pos;
            });
        }

        // Exact backward liveness walk over `bi`: computes exact disjoint live-range segments AND exact `crosses_call`
        // (so sibling cold-branch calls NEVER falsely kick hot values out of caller-saved `x0..x14`!).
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

        for (ii, inst) in blk.insts.iter().enumerate().rev() {
            let pos = b_lo + ii as u32;
            // If this `Call` has a landing pad `lp`, every vreg in `live_in[lp]` is live across this call even if a
            // later instruction in `bi` redefines it.
            if let MInst::Call { lpad: Some(lp), .. } = *inst {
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
                                // Unwinder restores ONLY callee-saved GPRs `x19..=x28` and scalar `d8..=d15`!
                                call_clob[v] |= match mf.vreg_class[v] {
                                    RegClass::Gpr => CALLER_SAVED_GPR_MASK,
                                    RegClass::Fpr => CALLER_SAVED_FPR_MASK,
                                    RegClass::Vec => u32::MAX,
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

            for_each_vreg_def(inst, |v| {
                let vi = v.index();
                if vi < n_vregs {
                    if cur_end[vi] != u32::MAX {
                        let e = cur_end[vi].max(pos + 1);
                        blk_segs.push((v.0, pos, e));
                        cur_end[vi] = u32::MAX;
                    } else {
                        // Dead def (or unused twin def on `IntOvf`/`AtomicCas`/`LdpImm`): `[pos, pos + 1)`.
                        blk_segs.push((v.0, pos, pos + 1));
                    }
                }
            });

            let (pg, pf) = inst_phys_def_masks(inst);
            if (pg | pf) != 0 {
                for &v in active_in_blk.iter() {
                    let vi = v as usize;
                    if cur_end[vi] != u32::MAX {
                        call_clob[vi] |= match mf.vreg_class[vi] {
                            RegClass::Gpr => pg,
                            RegClass::Fpr | RegClass::Vec => pf,
                        };
                    }
                }
            }

            match *inst {
                MInst::Call {
                    arg_gpr_mask,
                    arg_fpr_mask,
                    ret_gpr_mask,
                    ret_fpr_mask,
                    clobber_gpr,
                    clobber_fpr,
                    ..
                } => {
                    // Wave 122: Allow cold-call caller-save splitting even when `lpad.is_some()`! Every vreg in
                    // `live_in[lp]` already had full `CALLER_SAVED_*` clobber masks set above (forcing them into
                    // unwind-preserved callee-saved regs or spills), so only unwind-dead hot values stay in
                    // caller-saved regs and get wrapped inside the cold block (fixed static `sp` offset)!
                    let cold_wrap = allow_cold_wrap_blk;
                    let wrap_gpr = (arg_gpr_mask as u32) | (ret_gpr_mask as u32);
                    let wrap_fpr = (arg_fpr_mask as u32) | (ret_fpr_mask as u32);
                    let wrap_vec = wrap_fpr | CALLEE_FPR_MASK;
                    let vreg_off = cold_call_vregs.len() as u32;
                    for &v in active_in_blk.iter() {
                        let vi = v as usize;
                        if cur_end[vi] != u32::MAX {
                            if cold_wrap && used_in_hot[vi] {
                                call_clob[vi] |= match mf.vreg_class[vi] {
                                    RegClass::Gpr => wrap_gpr,
                                    RegClass::Fpr => wrap_fpr,
                                    RegClass::Vec => wrap_vec,
                                };
                                cold_call_vregs.push(v);
                            } else {
                                call_clob[vi] |= match mf.vreg_class[vi] {
                                    RegClass::Gpr => clobber_gpr,
                                    RegClass::Fpr => clobber_fpr & CALLER_SAVED_FPR_MASK,
                                    RegClass::Vec => clobber_fpr | CALLEE_FPR_MASK,
                                };
                            }
                        }
                    }
                    if cold_wrap {
                        let vreg_len = cold_call_vregs.len() as u32 - vreg_off;
                        if vreg_len > 0 {
                            cold_call_sites.push(ColdCallSite {
                                bi: bi as u32,
                                ii: ii as u32,
                                clobber_gpr,
                                clobber_fpr,
                                vreg_off,
                                vreg_len,
                            });
                        }
                    }
                }
                MInst::TlsAddr { .. } => {
                    const TLS_ADDR_CLOBBER_GPR: u32 = (1u32 << 0) | (1u32 << 1) | (1u32 << 16) | (1u32 << 17);
                    for &v in active_in_blk.iter() {
                        let vi = v as usize;
                        if cur_end[vi] != u32::MAX && mf.vreg_class[vi] == RegClass::Gpr {
                            call_clob[vi] |= TLS_ADDR_CLOBBER_GPR;
                        }
                    }
                }
                _ => {}
            }

            for_each_vreg_use(inst, |v| {
                let vi = v.index();
                if vi < n_vregs && cur_end[vi] == u32::MAX {
                    cur_end[vi] = pos;
                    active_in_blk.push(v.0);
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

        // Flush `blk_segs` in ascending `pos` order into flat arena `seg_nodes`, merging adjacent/overlapping segments!
        for (v, lo, hi) in blk_segs.drain(..).rev() {
            let vi = v as usize;
            let tail = seg_tail[vi];
            if tail != u32::MAX && seg_nodes[tail as usize].1 >= lo {
                let last = &mut seg_nodes[tail as usize];
                last.1 = last.1.max(hi);
            } else {
                let idx = seg_nodes.len() as u32;
                seg_nodes.push((lo, hi, u32::MAX));
                if tail != u32::MAX {
                    seg_nodes[tail as usize].2 = idx;
                } else {
                    seg_head[vi] = idx;
                }
                seg_tail[vi] = idx;
                seg_len[vi] += 1;
            }
        }
    }

    // Flatten per-vreg live-range segments into one cache-friendly array `all_ranges` and populate `iv_start`/`iv_end`.
    sc.all_ranges.clear();
    reset_fill(&mut sc.range_slice, n_vregs, (0u32, 0u32));
    let all_ranges = &mut sc.all_ranges;
    let range_slice = &mut sc.range_slice;
    for v in 0..n_vregs {
        let len = seg_len[v];
        if len == 0 {
            continue;
        }
        let off = all_ranges.len() as u32;
        let mut cur = seg_head[v];
        iv_start[v] = seg_nodes[cur as usize].0;
        let mut last_end = 0u32;
        while cur != u32::MAX {
            let (lo, hi, next) = seg_nodes[cur as usize];
            all_ranges.push((lo, hi));
            last_end = hi;
            cur = next;
        }
        range_slice[v] = (off, len);
        iv_end[v] = last_end;
    }

    // Propagate `SlotAddr + AddSubImm -> SlotAddr` (2 passes for nested struct-in-struct field offsets) so
    // derived stack-slot pointers rematerialize with ZERO stack spills and fold straight into `LdrSlot`/`StrSlot`!
    for _ in 0..2 {
        for v in 0..n_vregs {
            if remat_cand[v].is_some()
                || def_count[v] != 1
                || (live_in[v >> 6] & (1u64 << (v & 63))) != 0
            {
                continue;
            }
            if let Some((base_v, is_sub, imm12, shift12)) = add_imm_cand[v] {
                let bi = base_v as usize;
                if def_count[bi] == 1
                    && (live_in[bi >> 6] & (1u64 << (bi & 63))) == 0
                    && let Some(RematDef::SlotAddr { slot, off }) = remat_cand[bi]
                {
                    let delta = if shift12 { (imm12 as i32) << 12 } else { imm12 as i32 };
                    let new_off = if is_sub { off.checked_sub(delta) } else { off.checked_add(delta) };
                    if let Some(no) = new_off
                        && no.unsigned_abs() < (1 << 20)
                    {
                        remat_cand[v] = Some(RematDef::SlotAddr { slot, off: no });
                    }
                }
            }
        }
    }

    reset_fill(&mut sc.remat_def, n_vregs, None);
    sc.raw_weight.clear();
    sc.raw_weight.extend_from_slice(iv_weight);
    let remat_def = &mut sc.remat_def;
    let raw_weight = &sc.raw_weight;
    for v in 0..n_vregs {
        let live_in_entry = (live_in[v >> 6] & (1u64 << (v & 63))) != 0;
        if def_count[v] == 1
            && !live_in_entry
            && mf.vreg_class[v] == RegClass::Gpr
            && let Some(rd) = remat_cand[v]
        {
            remat_def[v] = Some(rd);
            let use_d = max_use_loop_depth[v];
            let cap = if use_d >= 1 && !matches!(rd, RematDef::MovImm { val: 0, .. }) {
                // Keep loop-invariant constants (especially 2..4-word `movz+movk` and `adrp+add`) in a register
                // across inner-loop iterations instead of letting depth-0 temps evict them into per-iter remat,
                // while still yielding to real same-depth loop variables (`>= 12.5 * 10^(d-1)`)!
                let scale = 10.0f64.powi((use_d.min(3) - 1) as i32);
                match rd {
                    RematDef::MovImm { is64, val } if mov_imm_words(val, is64) >= 3 => 10.0 * scale,
                    RematDef::MovImm { is64, val } if mov_imm_words(val, is64) >= 2 => 8.0 * scale,
                    RematDef::GlobalAddr { .. } => 8.0 * scale,
                    RematDef::SlotAddr { .. } | RematDef::ParamAddr { .. } | RematDef::AddImm { .. } => 5.0 * scale,
                    RematDef::MovImm { .. } => 4.0 * scale,
                }
            } else {
                match rd {
                    RematDef::MovImm { val: 0, .. } => 0.5,
                    RematDef::MovImm { is64, val } if mov_imm_words(val, is64) == 1 => 1.0,
                    RematDef::SlotAddr { .. } | RematDef::ParamAddr { .. } | RematDef::AddImm { .. } => 1.5,
                    RematDef::MovImm { is64, val } if mov_imm_words(val, is64) >= 3 => 3.0,
                    RematDef::MovImm { .. } | RematDef::GlobalAddr { .. } => 2.0,
                }
            };
            iv_weight[v] = iv_weight[v].min(cap);
        }
    }

    // Collect up to 2 coalescing buddies per vreg (`vreg -> other vreg` copied to/from) so linear scan can prefer a buddy's reg!
    reset_fill(&mut sc.buddy, n_vregs, [u32::MAX; 2]);
    let buddy = &mut sc.buddy;
    let mut add_buddy = |a: usize, b: u32| {
        if buddy[a][0] == u32::MAX {
            buddy[a][0] = b;
        } else if buddy[a][0] != b && buddy[a][1] == u32::MAX {
            buddy[a][1] = b;
        }
    };
    for blk in &mf.blocks {
        for inst in &blk.insts {
            match inst {
                MInst::Mov { dst, src, .. } if !dst.is_phys() && !src.is_phys() => {
                    add_buddy(dst.index(), src.0);
                    add_buddy(src.index(), dst.0);
                }
                MInst::ParCopy(moves) => {
                    for m in moves {
                        if !m.dst.is_phys() && !m.src.is_phys() {
                            add_buddy(m.dst.index(), m.src.0);
                            add_buddy(m.src.index(), m.dst.0);
                        }
                    }
                }
                MInst::VecBsl { dst, mask, fval, .. } => {
                    // Prefer `dst == mask` (zero-copy `BSL`) or `dst == fval` (zero-copy `BIT`)!
                    if !dst.is_phys() {
                        if !mask.is_phys() {
                            add_buddy(dst.index(), mask.0);
                        }
                        if !fval.is_phys() {
                            add_buddy(dst.index(), fval.0);
                        }
                    }
                }
                MInst::NeonAcc { dst, acc, .. } | MInst::VecInsert { dst, vec: acc, .. }
                    if !dst.is_phys() && !acc.is_phys() =>
                {
                    add_buddy(dst.index(), acc.0);
                    add_buddy(acc.index(), dst.0);
                }
                _ => {}
            }
        }
    }

    // Clear unusable clobbered ABI hints on call-crossing intervals, then propagate ONLY surviving usable hints
    // across `Mov`/`ParCopy` chains (so call-crossing params in un-clobbered caller regs or `x19..x28` coalesce cleanly!).
    for v in 0..n_vregs {
        let h = mf.vreg_hint[v];
        if h < 32 && (call_clob[v] & (1u32 << h)) != 0 {
            mf.vreg_hint[v] = u8::MAX;
        }
    }
    let propagate_safe_hint = |hints: &mut [u8], a: VReg, b: VReg, call_clob: &[u32]| {
        let (ai, bi) = (a.index(), b.index());
        if ai < hints.len() && bi < hints.len() {
            let (ha, hb) = (hints[ai], hints[bi]);
            if ha != u8::MAX && hb == u8::MAX && ha < 32 && (call_clob[bi] & (1u32 << ha)) == 0 {
                hints[bi] = ha;
            } else if hb != u8::MAX && ha == u8::MAX && hb < 32 && (call_clob[ai] & (1u32 << hb)) == 0 {
                hints[ai] = hb;
            }
        }
    };
    for _ in 0..3 {
        for blk in &mf.blocks {
            for inst in &blk.insts {
                match inst {
                    MInst::Mov { dst, src, .. } if !dst.is_phys() && !src.is_phys() => {
                        propagate_safe_hint(&mut mf.vreg_hint, *dst, *src, &call_clob);
                    }
                    MInst::ParCopy(moves) => {
                        for m in moves {
                            if !m.dst.is_phys() && !m.src.is_phys() {
                                propagate_safe_hint(&mut mf.vreg_hint, m.dst, m.src, &call_clob);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    reset_fill(&mut sc.alloc, n_vregs, None);
    sc.gpr_ivs.clear();
    sc.fpr_ivs.clear();
    let alloc = &mut sc.alloc;
    let gpr_ivs = &mut sc.gpr_ivs;
    let fpr_ivs = &mut sc.fpr_ivs;
    for v in 0..n_vregs {
        if iv_start[v] == u32::MAX {
            continue;
        }
        let s = iv_start[v];
        let e = iv_end[v];
        let clob = call_clob[v];
        let needs_callee = (clob & ALLOC_CALLER_GPR_MASK) == ALLOC_CALLER_GPR_MASK;
        // Always rematerialize `MovImm(0)` (folds to `xzr` -> 0 insns & 0 reg pressure!), cold-only call-crossing
        // remats (0 hot insns & 0 callee-save traffic!), and single-use depth-0 1-insn call-crossing remats when
        // all caller-saved regs are clobbered (never eagerly rematerializing multi-insn `movz+movk` or loop constants!).
        if let Some(rd) = remat_def[v] {
            let is_multi_word = matches!(rd, RematDef::MovImm { is64, val } if mov_imm_words(val, is64) >= 2);
            if matches!(rd, RematDef::MovImm { val: 0, .. })
                || (needs_callee && !used_in_hot[v])
                || (needs_callee && max_use_loop_depth[v] == 0 && !is_multi_word && raw_weight[v] <= 2.5)
            {
                alloc[v] = Some(Loc::Remat(rd));
                continue;
            }
        }
        // Gentle span-density decay for non-remat intervals so high-use pointers (`table` reloaded 12x!)
        // and loop-invariant pointers (`tcx`/`infcx`/`self` used inside loops) NEVER get evicted by 1-use temps!
        let weight = if remat_def[v].is_some() {
            iv_weight[v]
        } else {
            let span = e.saturating_sub(s).max(1) as f64;
            let decay = if max_use_loop_depth[v] >= 1 {
                1.0 + 0.0005 * span.min(400.0)
            } else {
                1.0 + 0.004 * span
            };
            let base = iv_weight[v] / decay;
            if used_in_hot[v] { base } else { base * 0.15 }
        };
        let (range_off, range_len) = range_slice[v];
        let is_multi_word_remat = matches!(
            remat_def[v],
            Some(RematDef::MovImm { is64, val }) if mov_imm_words(val, is64) >= 2
        ) || matches!(remat_def[v], Some(RematDef::GlobalAddr { .. }));
        let iv = Interval {
            vreg: v as u32,
            class: mf.vreg_class[v],
            start: s,
            end: e,
            range_off,
            range_len,
            weight,
            call_clob: clob,
            used_in_hot: used_in_hot[v],
            is_remat: remat_def[v].is_some(),
            // Only multi-word loop constants (`movz+movk` / `adrp+add`) in non-frameless functions justify
            // dirtying a fresh callee-saved pair (`stp`/`ldp` = +2 `sp_mem` ops!); 1-word constants reuse
            // free caller-saved or already-dirty callee-saved regs only!
            in_loop: max_use_loop_depth[v] >= 1 && is_multi_word_remat && (mf.has_calls || mf.uses_fp),
            hint: mf.vreg_hint[v],
        };
        if iv.class == RegClass::Gpr {
            gpr_ivs.push(iv);
        } else {
            fpr_ivs.push(iv);
        }
    }

    // 5. Run hole-aware Linear-Scan allocation independently on GPR and FPR/NEON register banks.
    sc.spill_bytes.clear();
    let spill_bytes = &mut sc.spill_bytes; // (vreg, size: 8 or 16)
    let mut used_callee_gpr = pinned_save_gpr_mask;
    let mut used_callee_fpr = 0u8;

    linear_scan_bank(
        gpr_ivs,
        &all_ranges,
        CALLER_GPRS,
        CALLEE_GPRS,
        &buddy,
        alloc,
        spill_bytes,
        &mut used_callee_gpr,
        &mut used_callee_fpr,
        true,
        reserved_gpr_mask,
    );
    linear_scan_bank(
        fpr_ivs,
        &all_ranges,
        CALLER_FPRS,
        CALLEE_FPRS,
        &buddy,
        alloc,
        spill_bytes,
        &mut used_callee_gpr,
        &mut used_callee_fpr,
        false,
        0,
    );

    // 6. Compute exact Apple Darwin stack frame layout!
    //    `[sp + 0 .. out_args)`: outgoing stack args
    //    `[sp + out_args .. locals_end)`: non-dead `SsaFn::slots`
    //    `[sp + locals_end .. local_bytes)`: spill slots
    //    Above `local_bytes` (only when `!frameless`): callee-saved FPR pairs, callee-saved GPR pairs, `(x29, x30)`!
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
    // Post-allocation spill-to-remat promotion (`AddSubImm(base_v, ±imm12)` -> `RematDef::AddImm { base_r, .. }`):
    // Any spilled single-def derived pointer from a single-def callee-saved `base_r` (`x19..=x28`, e.g. `tcx`/`self`)
    // that stays unmodified throughout `v`'s lifetime is promoted to ZERO-spill remat (and folds straight into `ldr`/`str`)!
    if !spill_bytes.is_empty() {
        let mut cs_reg_users = [0u32; 10];
        for v in 0..n_vregs {
            if mf.vreg_class[v] == RegClass::Gpr
                && let Some(Loc::Reg(r)) = alloc[v]
                && (19..=28).contains(&r)
            {
                cs_reg_users[(r - 19) as usize] += 1;
            }
        }
        for _pass in 0..2 {
            let mut promoted_any = false;
            for &(v, _) in spill_bytes.iter() {
                let vi = v as usize;
                if remat_def[vi].is_some()
                    || mf.vreg_class[vi] != RegClass::Gpr
                    || def_count[vi] != 1
                    || (live_in[vi >> 6] & (1u64 << (vi & 63))) != 0
                {
                    continue;
                }
                if let Some((base_v, is_sub, imm12, shift12)) = add_imm_cand[vi] {
                    let bi = base_v as usize;
                    if def_count[bi] != 1 || (live_in[bi >> 6] & (1u64 << (bi & 63))) != 0 {
                        continue;
                    }
                    let delta = if is_sub {
                        -((imm12 as i32) << if shift12 { 12 } else { 0 })
                    } else {
                        (imm12 as i32) << if shift12 { 12 } else { 0 }
                    };
                    // 1. Chained `SlotAddr + ±imm12` -> direct `RematDef::SlotAddr { slot, off ± imm12 }` (0 spills!)
                    if let Some(RematDef::SlotAddr { slot, off }) = remat_def[bi] {
                        if let Some(new_off) = off.checked_add(delta) {
                            remat_def[vi] = Some(RematDef::SlotAddr { slot, off: new_off });
                            promoted_any = true;
                        }
                        continue;
                    }
                    // 1b. Chained `ParamAddr + ±imm12` -> direct `RematDef::ParamAddr { off ± imm12 }` (0 spills!)
                    if let Some(RematDef::ParamAddr { off }) = remat_def[bi] {
                        if let Some(new_off) = off.checked_add_signed(delta)
                            && new_off < (1 << 20)
                        {
                            remat_def[vi] = Some(RematDef::ParamAddr { off: new_off });
                            promoted_any = true;
                        }
                        continue;
                    }
                    // 2. Chained `AddImm(x19..=x28) + ±imm12` -> combined `RematDef::AddImm` (0 spills!)
                    if !shift12
                        && let Some(RematDef::AddImm { base_r, is_sub: b_sub, imm12: b_imm, shift12: false }) = remat_def[bi]
                    {
                        let b_delta = if b_sub { -(b_imm as i32) } else { b_imm as i32 };
                        let comb = b_delta + delta;
                        if (-4095..=4095).contains(&comb)
                            && (19..=28).contains(&base_r)
                            && (phys_cs_written & (1u16 << (base_r - 19))) == 0
                        {
                            let (vo, vl) = range_slice[vi];
                            let v_ranges = &all_ranges[vo as usize..(vo + vl) as usize];
                            let (bo, bl) = range_slice[bi];
                            let b_ranges = &all_ranges[bo as usize..(bo + bl) as usize];
                            let cond_a = cs_reg_users[(base_r - 19) as usize] == 1
                                && def_block[bi] == 0
                                && (def_block[vi] > 0 || def_pos[bi] < def_pos[vi]);
                            let b_def_inside_v = v_ranges.iter().any(|&(a, b)| def_pos[bi] >= a && def_pos[bi] < b);
                            let cond_b = !b_def_inside_v
                                && def_pos[bi] != def_pos[vi]
                                && ranges_cover(b_ranges, v_ranges);
                            if cond_a || cond_b {
                                remat_def[vi] = Some(RematDef::AddImm {
                                    base_r,
                                    is_sub: comb < 0,
                                    imm12: comb.unsigned_abs() as u16,
                                    shift12: false,
                                });
                                promoted_any = true;
                            }
                        }
                        continue;
                    }
                    if let Some(Loc::Reg(base_r)) = alloc[bi]
                        && (19..=28).contains(&base_r)
                        && (phys_cs_written & (1u16 << (base_r - 19))) == 0
                    {
                        let (vo, vl) = range_slice[vi];
                        let v_ranges = &all_ranges[vo as usize..(vo + vl) as usize];
                        let (bo, bl) = range_slice[bi];
                        let b_ranges = &all_ranges[bo as usize..(bo + bl) as usize];
                        let cond_a = cs_reg_users[(base_r - 19) as usize] == 1
                            && def_block[bi] == 0
                            && (def_block[vi] > 0 || def_pos[bi] < def_pos[vi]);
                        let b_def_inside_v = v_ranges.iter().any(|&(a, b)| def_pos[bi] >= a && def_pos[bi] < b);
                        let cond_b = !b_def_inside_v
                            && def_pos[bi] != def_pos[vi]
                            && ranges_cover(b_ranges, v_ranges);
                        if cond_a || cond_b {
                            remat_def[vi] = Some(RematDef::AddImm { base_r, is_sub, imm12, shift12 });
                            promoted_any = true;
                        }
                    }
                }
            }
            if !promoted_any {
                break;
            }
        }
    }

    // Hole-aware spill slot reuse: two spilled vregs whose exact live-range segments do not overlap (e.g. disjoint
    // `match` arms in `Ty::super_fold_with` / `SpanData::decode`!) share the exact same stack spill slot, keeping
    // stack frames compact (`<= 504 B` ldp/stp reach!) while rematerialized vregs take ZERO stack slots!
    spill_bytes.sort_unstable_by_key(|&(v, _)| (iv_start[v as usize], iv_end[v as usize], v));
    // Each spill slot tracks `(sp_off, max_end, assigned_vregs_range_slices)`.
    let mut spill_slots_8: Vec<(i32, u32, Vec<(u32, u32)>)> = Vec::new();
    let mut spill_slots_16: Vec<(i32, u32, Vec<(u32, u32)>)> = Vec::new();
    for (v, sz) in spill_bytes.iter().copied() {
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
    // Reserve one shared cold-call caller-save scratch region in `[sp + cold_save_base ..)` for any live caller-saved
    // registers wrapped around cold `Call` sites (fixed `sp` offset -> 100% compact-unwind & landing-pad safe!).
    let mut cold_wrap_plans: Vec<(u32, u32, Vec<(u8, RegClass, i32)>)> = Vec::new();
    if !cold_call_sites.is_empty() {
        let mut max_cold_bytes = 0u32;
        let cold_base = cur_off.next_multiple_of(16);
        let mut site_regs: Vec<(u8, RegClass)> = Vec::new();
        for site in &cold_call_sites {
            site_regs.clear();
            let vs = &cold_call_vregs[site.vreg_off as usize..(site.vreg_off + site.vreg_len) as usize];
            for &v in vs {
                let vi = v as usize;
                let Some(Loc::Reg(r)) = alloc[vi] else {
                    continue;
                };
                let cls = mf.vreg_class[vi];
                let clobbered = match cls {
                    RegClass::Gpr => (site.clobber_gpr & (1u32 << r)) != 0,
                    RegClass::Fpr => (site.clobber_fpr & CALLER_SAVED_FPR_MASK & (1u32 << r)) != 0,
                    RegClass::Vec => ((site.clobber_fpr | CALLEE_FPR_MASK) & (1u32 << r)) != 0,
                };
                if clobbered {
                    site_regs.push((r, cls));
                }
            }
            if site_regs.is_empty() {
                continue;
            }
            // Place 16-byte `Vec` saves first (naturally 16B-aligned), then sorted `Gpr`s, then sorted `Fpr`s
            // so adjacent saves/restores pair cleanly into `stp`/`ldp` in `peep_a64`!
            site_regs.sort_unstable_by_key(|&(r, cls)| {
                let grp = match cls {
                    RegClass::Vec => 0u8,
                    RegClass::Gpr => 1u8,
                    RegClass::Fpr => 2u8,
                };
                (grp, r)
            });
            site_regs.dedup();
            let mut off = cold_base;
            let mut entries: Vec<(u8, RegClass, i32)> = Vec::with_capacity(site_regs.len());
            for &(r, cls) in &site_regs {
                let sz = if cls == RegClass::Vec { 16 } else { 8 };
                off = off.next_multiple_of(sz);
                entries.push((r, cls, off as i32));
                off += sz;
            }
            max_cold_bytes = max_cold_bytes.max(off - cold_base);
            cold_wrap_plans.push((site.bi, site.ii, entries));
        }
        if max_cold_bytes > 0 {
            cur_off = cold_base + max_cold_bytes;
            cold_wrap_plans.sort_unstable_by_key(|&(bi, ii, _)| (bi, ii));
        }
    }
    let local_bytes = cur_off.next_multiple_of(16);

    // Pair-align callee-saved masks to Apple Darwin compact unwind pairs!
    let mut paired_gpr = 0u16;
    let mut n_gpr_pairs = 0u32;
    for p in 0..5u16 {
        let pair_bits = 0b11u16 << (p * 2);
        if (used_callee_gpr & pair_bits) != 0 {
            paired_gpr |= pair_bits;
            n_gpr_pairs += 1;
        }
    }
    let mut paired_fpr = 0u8;
    let mut n_fpr_pairs = 0u32;
    for p in 0..4u8 {
        let pair_bits = 0b11u8 << (p * 2);
        if (used_callee_fpr & pair_bits) != 0 {
            paired_fpr |= pair_bits;
            n_fpr_pairs += 1;
        }
    }

    let save_bytes = (n_gpr_pairs + n_fpr_pairs) * 16;
    let is_frameless = !mf.has_calls
        && !mf.uses_fp
        && paired_gpr == 0
        && paired_fpr == 0
        && local_bytes <= 65520; // `UNWIND_ARM64_MODE_FRAMELESS` max = 4095 * 16 = 65520 B

    let frame_bytes = if is_frameless { local_bytes } else { local_bytes + save_bytes };
    // Bail cleanly to stencil fallback if a function's stack exceeds 16 MiB.
    if frame_bytes > (16 << 20) {
        return None;
    }

    mf.slot_offs = slot_offs;
    mf.local_bytes = local_bytes;
    mf.frame_bytes = frame_bytes;
    mf.saved_gpr_mask = paired_gpr;
    mf.saved_fpr_mask = paired_fpr;
    mf.has_fp_lr = !is_frameless;
    mf.frameless = is_frameless;

    // 7. Rewrite all instructions in every block: replace VRegs with physical regs, resolve ParCopy, insert spills!
    let mut wrap_cursor = 0usize;
    for (bi, blk) in mf.blocks.iter_mut().enumerate() {
        let old = std::mem::take(&mut blk.insts);
        let mut new_insts = Vec::with_capacity(old.len() + 4);
        for (ii, inst) in old.into_iter().enumerate() {
            let wrap_idx = if wrap_cursor < cold_wrap_plans.len()
                && cold_wrap_plans[wrap_cursor].0 == bi as u32
                && cold_wrap_plans[wrap_cursor].1 == ii as u32
            {
                let idx = wrap_cursor;
                wrap_cursor += 1;
                Some(idx)
            } else {
                None
            };
            if let Some(wi) = wrap_idx {
                for &(r, cls, off) in &cold_wrap_plans[wi].2 {
                    new_insts.push(MInst::StrSpill { src: VReg::phys(r), size: spill_mem_size(cls), off });
                }
            }
            rewrite_inst(inst, &alloc, &mf.vreg_class, &mut new_insts);
            if let Some(wi) = wrap_idx {
                for &(r, cls, off) in &cold_wrap_plans[wi].2 {
                    new_insts.push(MInst::LdrSpill { dst: VReg::phys(r), size: spill_mem_size(cls), off });
                }
            }
        }
        blk.insts = new_insts;
    }

    Some(())
}

/// Instead of [`allocate`], for `check.rs`: every value has a place of its own on the stack. Slow code, but if it is
/// wrong too, the allocator is not to blame.
pub(crate) fn on_stack(mf: &mut MFunc) {
    let mut end = mf.out_args.next_multiple_of(8);
    let mut place = |size: u32, align: u32| {
        let off = end.next_multiple_of(align.max(1));
        end = off + size;
        off
    };
    mf.slot_offs =
        mf.slots.iter().map(|&(size, align, dead)| if dead || size == 0 { 0 } else { place(size, align) }).collect();
    let alloc: Vec<_> = mf.vreg_class.iter().map(|_| Some(Loc::Spill(place(16, 16) as i32))).collect();
    mf.local_bytes = end.next_multiple_of(16);
    mf.frame_bytes = mf.local_bytes;
    (mf.saved_gpr_mask, mf.saved_fpr_mask) = (0, 0);
    (mf.has_fp_lr, mf.frameless) = (true, false);
    for blk in &mut mf.blocks {
        for inst in std::mem::take(&mut blk.insts) {
            rewrite_inst(inst, &alloc, &mf.vreg_class, &mut blk.insts);
        }
    }
}

fn propagate_hint(hints: &mut [u8], a: VReg, b: VReg) {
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

/// LLVM `RegAllocGreedy`-style priority-ordered hole-aware register allocator (Wave 106):
/// Allocates hot, non-remat, highest-weight, longest-span intervals FIRST into the best non-overlapping physical
/// register (packing non-overlapping intervals tightly via first-fit, preserving ABI hints via exact `hint_ranges`
/// avoidance, honoring coalescing buddies, and never letting cold-only or depth-0 remat dirty a fresh callee-saved pair!).
#[allow(clippy::too_many_arguments)]
fn linear_scan_bank(
    ivs: &mut [Interval],
    all_ranges: &[(u32, u32)],
    caller_regs: &[u8],
    callee_regs: &[u8],
    buddy: &[[u32; 2]],
    alloc: &mut [Option<Loc>],
    spill_bytes: &mut Vec<(u32, u32)>,
    used_callee_gpr: &mut u16,
    used_callee_fpr: &mut u8,
    is_gpr: bool,
    reserved_mask: u32,
) {
    // Priority order: hot > cold, real > remat, highest weight (100^loop_depth * uses / decay) first,
    // longer span first (better bin-packing), hinted first, then deterministic (start, vreg).
    ivs.sort_unstable_by(|a, b| {
        b.used_in_hot
            .cmp(&a.used_in_hot)
            .then_with(|| a.is_remat.cmp(&b.is_remat))
            .then_with(|| b.weight.total_cmp(&a.weight))
            .then_with(|| b.end.saturating_sub(b.start).cmp(&a.end.saturating_sub(a.start)))
            .then_with(|| (a.hint == u8::MAX).cmp(&(b.hint == u8::MAX)))
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| a.vreg.cmp(&b.vreg))
    });

    LS_SCRATCH.with(|cell| {
        let mut local_fallback: Option<LinearScanScratch> = None;
        let mut borrowed = cell.try_borrow_mut();
        let ls = match &mut borrowed {
            Ok(g) => &mut **g,
            Err(_) => local_fallback.get_or_insert_with(LinearScanScratch::default),
        };
        ls.reset();
        linear_scan_bank_with_scratch(
            ivs,
            all_ranges,
            caller_regs,
            callee_regs,
            buddy,
            alloc,
            spill_bytes,
            used_callee_gpr,
            used_callee_fpr,
            is_gpr,
            reserved_mask,
            ls,
        );
        ls.reset();
    });
}

#[allow(clippy::too_many_arguments)]
fn linear_scan_bank_with_scratch(
    ivs: &mut [Interval],
    all_ranges: &[(u32, u32)],
    caller_regs: &[u8],
    callee_regs: &[u8],
    buddy: &[[u32; 2]],
    alloc: &mut [Option<Loc>],
    spill_bytes: &mut Vec<(u32, u32)>,
    used_callee_gpr: &mut u16,
    used_callee_fpr: &mut u8,
    is_gpr: bool,
    reserved_mask: u32,
    ls: &mut LinearScanScratch,
) {
    let reg_slots = &mut ls.reg_slots;
    let mut reg_min_start = [u32::MAX; 32];
    let mut reg_max_end = [0u32; 32];
    // Track `(start, end, iv_idx)` of every interval hinting a caller-saved ABI reg so unhinted intervals
    // skip regs wanted by overlapping hinted call args/params whenever another caller-saved reg is free!
    let hint_spans = &mut ls.hint_spans;
    let mut hint_head = [0usize; 32];
    let mut hint_min_start = [u32::MAX; 32];
    let mut hint_max_end = [0u32; 32];
    for (idx, iv) in ivs.iter().enumerate() {
        if iv.hint < 32 && (iv.call_clob & (1u32 << iv.hint)) == 0 {
            let h = iv.hint as usize;
            hint_spans[h].push((iv.start, iv.end, idx));
            hint_min_start[h] = hint_min_start[h].min(iv.start);
            hint_max_end[h] = hint_max_end[h].max(iv.end);
        }
    }

    let mark_callee = |r: u8, used_gpr: &mut u16, used_fpr: &mut u8| {
        if is_gpr && (19..=28).contains(&r) {
            *used_gpr |= 1u16 << (r - 19);
        } else if !is_gpr && (8..=15).contains(&r) {
            *used_fpr |= 1u8 << (r - 8);
        }
    };

    let is_fresh_callee = |r: u8, used_gpr: u16, used_fpr: u8| -> bool {
        if is_gpr && (19..=28).contains(&r) {
            let pair_bits = 0b11u16 << (((r - 19) / 2) * 2);
            (used_gpr & pair_bits) == 0
        } else if !is_gpr && (8..=15).contains(&r) {
            let pair_bits = 0b11u8 << (((r - 8) / 2) * 2);
            (used_fpr & pair_bits) == 0
        } else {
            false
        }
    };

    let reg_free = |r: u8,
                    iv: &Interval,
                    iv_ranges: &[(u32, u32)],
                    reg_slots: &[Vec<RegSlot>; 32],
                    reg_min_start: &[u32; 32],
                    reg_max_end: &[u32; 32]|
     -> bool {
        let ru = r as usize;
        if iv.start >= reg_max_end[ru] || iv.end <= reg_min_start[ru] {
            return true;
        }
        for s in &reg_slots[ru] {
            if s.end > iv.start && iv.end > s.start {
                if s.range_len == 1 && iv.range_len == 1 {
                    return false;
                }
                let s_ranges = &all_ranges[s.range_off as usize..(s.range_off + s.range_len) as usize];
                if ranges_overlap(s_ranges, iv_ranges) {
                    return false;
                }
            }
        }
        true
    };

    let caller_mask = if is_gpr { ALLOC_CALLER_GPR_MASK & !reserved_mask } else { ALLOC_CALLER_FPR_MASK };
    let callee_mask = if is_gpr { CALLEE_GPR_MASK & !reserved_mask } else { CALLEE_FPR_MASK };

    for iv_idx in 0..ivs.len() {
        let iv = &ivs[iv_idx];
        let allowed = (caller_mask | callee_mask) & !iv.call_clob;
        if allowed == 0 {
            let sz = if iv.class == RegClass::Vec { 16 } else { 8 };
            spill_bytes.push((iv.vreg, sz));
            continue;
        }
        let iv_ranges = &all_ranges[iv.range_off as usize..(iv.range_off + iv.range_len) as usize];
        let reg_allowed = |r: u8| -> bool { (allowed & (1u32 << r)) != 0 };

        // Determine preferred register hint (explicit ABI hint or already-allocated coalescing buddy).
        let mut pref = iv.hint;
        if pref == u8::MAX || !reg_allowed(pref) || !reg_free(pref, iv, iv_ranges, &reg_slots, &reg_min_start, &reg_max_end) {
            pref = u8::MAX;
            for &b in &buddy[iv.vreg as usize] {
                if b != u32::MAX
                    && let Some(Loc::Reg(r)) = alloc[b as usize]
                    && reg_allowed(r)
                    && reg_free(r, iv, iv_ranges, &reg_slots, &reg_min_start, &reg_max_end)
                {
                    pref = r;
                    break;
                }
            }
        }

        // Cold-only intervals AND depth-0 rematerializable constants may reuse ALREADY-dirty callee-saved pairs
        // for free, but NEVER dirty a fresh callee-saved pair (`stp`/`ldp` adds 2 `sp_mem` ops on every entry!).
        let allow_fresh_callee = iv.used_in_hot && (!iv.is_remat || iv.in_loop);

        // Quick check whether any allowed caller-saved reg is free.
        let mut first_free_caller: Option<u8> = None;
        let mut first_unhinted_caller: Option<u8> = None;
        if (allowed & caller_mask) != 0 {
            for &r in caller_regs {
                if reg_allowed(r) && reg_free(r, iv, iv_ranges, &reg_slots, &reg_min_start, &reg_max_end) {
                    if first_free_caller.is_none() {
                        first_free_caller = Some(r);
                    }
                    let ru = r as usize;
                    let hs_slice = &hint_spans[ru];
                    let mut hh = hint_head[ru];
                    while hh < hs_slice.len() && hs_slice[hh].2 <= iv_idx {
                        hh += 1;
                    }
                    hint_head[ru] = hh;
                    let conflicts_hint = hh < hs_slice.len()
                        && iv.start < hint_max_end[ru]
                        && iv.end > hint_min_start[ru]
                        && hs_slice[hh..].iter().any(|&(hs, he, _)| he > iv.start && iv.end > hs);
                    if !conflicts_hint {
                        first_unhinted_caller = Some(r);
                        break;
                    }
                }
            }
        }
        let has_free_caller = first_free_caller.is_some();

        // 1. Try preferred hint / buddy register if free & allowed (without unnecessarily dirtying a fresh callee pair).
        let mut chosen: Option<u8> = None;
        if pref != u8::MAX {
            let dirty_fresh_callee = (has_free_caller || !allow_fresh_callee)
                && is_fresh_callee(pref, *used_callee_gpr, *used_callee_fpr);
            if !dirty_fresh_callee {
                chosen = Some(pref);
            }
        }
        // 2. Try free un-clobbered caller-saved regs (`x9..x14, x8, x7..x0`), avoiding overlapping future ABI hints!
        if chosen.is_none() {
            chosen = first_unhinted_caller.or(first_free_caller);
        }
        // 3. Try free callee-saved regs: prefer ALREADY-dirty pairs before dirtying a fresh pair!
        if chosen.is_none() && (allowed & callee_mask) != 0 {
            for &r in callee_regs {
                if reg_allowed(r)
                    && !is_fresh_callee(r, *used_callee_gpr, *used_callee_fpr)
                    && reg_free(r, iv, iv_ranges, &reg_slots, &reg_min_start, &reg_max_end)
                {
                    chosen = Some(r);
                    break;
                }
            }
            if chosen.is_none() && allow_fresh_callee {
                for &r in callee_regs {
                    if reg_allowed(r) && reg_free(r, iv, iv_ranges, &reg_slots, &reg_min_start, &reg_max_end) {
                        chosen = Some(r);
                        break;
                    }
                }
            }
        }

        if let Some(r) = chosen {
            let ru = r as usize;
            alloc[iv.vreg as usize] = Some(Loc::Reg(r));
            mark_callee(r, used_callee_gpr, used_callee_fpr);
            reg_min_start[ru] = reg_min_start[ru].min(iv.start);
            reg_max_end[ru] = reg_max_end[ru].max(iv.end);
            reg_slots[ru].push(RegSlot {
                start: iv.start,
                end: iv.end,
                range_off: iv.range_off,
                range_len: iv.range_len,
            });
        } else {
            let sz = if iv.class == RegClass::Vec { 16 } else { 8 };
            spill_bytes.push((iv.vreg, sz));
        }
    }
}

#[inline]
fn loc_of(v: VReg, alloc: &[Option<Loc>]) -> Loc {
    if v.is_phys() {
        Loc::Reg(v.phys_num())
    } else if v == VReg::INVALID {
        Loc::Reg(0)
    } else {
        alloc[v.index()].unwrap_or(Loc::Reg(0))
    }
}

#[inline]
fn spill_mem_size(class: RegClass) -> MemSize {
    match class {
        RegClass::Gpr => MemSize::U64,
        RegClass::Fpr => MemSize::F64,
        RegClass::Vec => MemSize::V128,
    }
}

/// Resolves a simultaneous parallel copy group (including cycles and arbitrary Reg/Spill combinations) using
/// dedicated scratch registers `x16/x17` (GPR) and `v30/v31` (FPR/Vec).
fn emit_par_copy(moves: &[CopyMove], alloc: &[Option<Loc>], out: &mut Vec<MInst>) {
    // Partition by register bank (`Gpr` vs `Fpr`/`Vec` which share `v0..v31`).
    let mut gpr_pending: Vec<(Loc, Loc, RegClass)> = Vec::new();
    let mut fpr_pending: Vec<(Loc, Loc, RegClass)> = Vec::new();
    for m in moves {
        let d = loc_of(m.dst, alloc);
        let s = loc_of(m.src, alloc);
        if d == s {
            continue;
        }
        if m.class == RegClass::Gpr {
            gpr_pending.push((d, s, RegClass::Gpr));
        } else {
            fpr_pending.push((d, s, m.class));
        }
    }
    resolve_bank_copies(&mut gpr_pending, SCRATCH_GPR[0], SCRATCH_GPR[1], out);
    resolve_bank_copies(&mut fpr_pending, SCRATCH_FPR[0], SCRATCH_FPR[1], out);
}

fn emit_loc_move(dst: Loc, src: Loc, class: RegClass, scratch1: u8, out: &mut Vec<MInst>) {
    let sz = spill_mem_size(class);
    match (dst, src) {
        (Loc::Reg(d), Loc::Reg(s)) if d != s => {
            out.push(MInst::Mov { dst: VReg::phys(d), src: VReg::phys(s), class });
        }
        (Loc::Reg(d), Loc::Spill(o)) => {
            out.push(MInst::LdrSpill { dst: VReg::phys(d), size: sz, off: o });
        }
        (Loc::Reg(d), Loc::Remat(rd)) => {
            emit_remat(d, rd, out);
        }
        (Loc::Spill(o), Loc::Reg(s)) => {
            out.push(MInst::StrSpill { src: VReg::phys(s), size: sz, off: o });
        }
        (Loc::Spill(o), Loc::Remat(RematDef::MovImm { val: 0, .. })) if class == RegClass::Gpr => {
            out.push(MInst::StrSpill { src: VReg::phys(31), size: sz, off: o });
        }
        (Loc::Spill(o), Loc::Remat(rd)) => {
            emit_remat(scratch1, rd, out);
            out.push(MInst::StrSpill { src: VReg::phys(scratch1), size: sz, off: o });
        }
        (Loc::Spill(od), Loc::Spill(os)) if od != os => {
            out.push(MInst::LdrSpill { dst: VReg::phys(scratch1), size: sz, off: os });
            out.push(MInst::StrSpill { src: VReg::phys(scratch1), size: sz, off: od });
        }
        _ => {}
    }
}

fn resolve_bank_copies(pending: &mut Vec<(Loc, Loc, RegClass)>, scratch0: u8, scratch1: u8, out: &mut Vec<MInst>) {
    // Deduplicate any identical dst (keep last) and drop trivial moves.
    pending.retain(|&(d, s, _)| d != s);
    while !pending.is_empty() {
        // Find a move whose `dst` is NOT read as a `src` by any other pending move.
        let mut ready = None;
        for i in 0..pending.len() {
            let d = pending[i].0;
            if !pending.iter().any(|&(_, s, _)| s == d) {
                ready = Some(i);
                break;
            }
        }
        if let Some(i) = ready {
            let (d, s, cls) = pending.swap_remove(i);
            emit_loc_move(d, s, cls, scratch1, out);
        } else {
            // Pure cycle: save `pending[0].1` (`src`) into `scratch0`, redirect all reads of `src` to `scratch0`!
            let (_, s, cls) = pending[0];
            emit_loc_move(Loc::Reg(scratch0), s, cls, scratch1, out);
            for item in pending.iter_mut() {
                if item.1 == s {
                    item.1 = Loc::Reg(scratch0);
                }
            }
        }
    }
}

struct RewriteCx<'a> {
    alloc: &'a [Option<Loc>],
    classes: &'a [RegClass],
    gpr_used: usize,
    fpr_used: usize,
    loaded_gpr: [(VReg, VReg); 3],
    loaded_gpr_len: usize,
    loaded_fpr: [(VReg, VReg); 3],
    loaded_fpr_len: usize,
    pre: Vec<MInst>,
    post: Vec<MInst>,
}

impl<'a> RewriteCx<'a> {
    fn new(alloc: &'a [Option<Loc>], classes: &'a [RegClass]) -> Self {
        Self {
            alloc,
            classes,
            gpr_used: 0,
            fpr_used: 0,
            loaded_gpr: [(VReg::INVALID, VReg::INVALID); 3],
            loaded_gpr_len: 0,
            loaded_fpr: [(VReg::INVALID, VReg::INVALID); 3],
            loaded_fpr_len: 0,
            pre: Vec::new(),
            post: Vec::new(),
        }
    }

    fn class_of(&self, v: VReg) -> RegClass {
        if v.is_phys() || v == VReg::INVALID { RegClass::Gpr } else { self.classes[v.index()] }
    }

    fn take_scratch(&mut self, cls: RegClass) -> u8 {
        if cls == RegClass::Gpr {
            let r = SCRATCH_GPR[self.gpr_used.min(2)];
            self.gpr_used += 1;
            r
        } else {
            let r = SCRATCH_FPR[self.fpr_used.min(2)];
            self.fpr_used += 1;
            r
        }
    }

    /// Rewrites a read operand `v` to a physical `VReg`, emitting a reload or rematerialization before the
    /// instruction (deduplicating repeated reads of the same vreg within one instruction!).
    fn r(&mut self, v: VReg) -> VReg {
        match loc_of(v, self.alloc) {
            Loc::Reg(r) => VReg::phys(r),
            Loc::Spill(off) => {
                let cls = self.class_of(v);
                if cls == RegClass::Gpr {
                    for &(prev, phys) in &self.loaded_gpr[..self.loaded_gpr_len] {
                        if prev == v {
                            return phys;
                        }
                    }
                    let sr = self.take_scratch(cls);
                    let phys = VReg::phys(sr);
                    self.pre.push(MInst::LdrSpill { dst: phys, size: spill_mem_size(cls), off });
                    if self.loaded_gpr_len < 3 {
                        self.loaded_gpr[self.loaded_gpr_len] = (v, phys);
                        self.loaded_gpr_len += 1;
                    }
                    phys
                } else {
                    for &(prev, phys) in &self.loaded_fpr[..self.loaded_fpr_len] {
                        if prev == v {
                            return phys;
                        }
                    }
                    let sr = self.take_scratch(cls);
                    let phys = VReg::phys(sr);
                    self.pre.push(MInst::LdrSpill { dst: phys, size: spill_mem_size(cls), off });
                    if self.loaded_fpr_len < 3 {
                        self.loaded_fpr[self.loaded_fpr_len] = (v, phys);
                        self.loaded_fpr_len += 1;
                    }
                    phys
                }
            }
            Loc::Remat(rd) => {
                for &(prev, phys) in &self.loaded_gpr[..self.loaded_gpr_len] {
                    if prev == v {
                        return phys;
                    }
                }
                let sr = self.take_scratch(RegClass::Gpr);
                let phys = VReg::phys(sr);
                emit_remat(sr, rd, &mut self.pre);
                if self.loaded_gpr_len < 3 {
                    self.loaded_gpr[self.loaded_gpr_len] = (v, phys);
                    self.loaded_gpr_len += 1;
                }
                phys
            }
        }
    }

    /// Rewrites a write operand `v` to a physical `VReg`, scheduling a spill store after the instruction if spilled.
    fn w(&mut self, v: VReg, slot_idx: usize) -> VReg {
        match loc_of(v, self.alloc) {
            Loc::Reg(r) => VReg::phys(r),
            Loc::Spill(off) => {
                let cls = self.class_of(v);
                let sr = if cls == RegClass::Gpr { SCRATCH_GPR[slot_idx.min(2)] } else { SCRATCH_FPR[slot_idx.min(2)] };
                self.post.push(MInst::StrSpill { src: VReg::phys(sr), size: spill_mem_size(cls), off });
                VReg::phys(sr)
            }
            Loc::Remat(_) => VReg::phys(SCRATCH_GPR[slot_idx.min(2)]),
        }
    }

    /// Like `w(v, 0)`, but when a spilled GPR source was already loaded into `SCRATCH_GPR[0]` (`x16`), writes a
    /// spilled GPR destination through `SCRATCH_GPR[1]` (`x17`) so `x16` stays cached for `peep_a64::gpr_spill`!
    fn w_preserve_t0(&mut self, v: VReg) -> VReg {
        let slot_idx = if self.class_of(v) == RegClass::Gpr && self.loaded_gpr_len > 0 { 1 } else { 0 };
        self.w(v, slot_idx)
    }
}

fn rewrite_inst(inst: MInst, alloc: &[Option<Loc>], classes: &[RegClass], out: &mut Vec<MInst>) {
    if let MInst::ParCopy(moves) = inst {
        emit_par_copy(&moves, alloc, out);
        return;
    }

    let mut cx = RewriteCx::new(alloc, classes);
    let rewritten = match inst {
        MInst::Nop => MInst::Nop,
        MInst::MovImm { dst, is64, val } => {
            if matches!(loc_of(dst, alloc), Loc::Remat(_)) {
                return;
            }
            MInst::MovImm { dst: cx.w(dst, 0), is64, val }
        }
        MInst::Mov { dst, src, class } => {
            let dl = loc_of(dst, alloc);
            let sl = loc_of(src, alloc);
            if dl == sl {
                return;
            }
            emit_loc_move(dl, sl, class, if class == RegClass::Gpr { SCRATCH_GPR[1] } else { SCRATCH_FPR[1] }, out);
            return;
        }
        MInst::ParCopy(_) => unreachable!(),
        MInst::SlotAddr { dst, slot, off } => {
            if matches!(loc_of(dst, alloc), Loc::Remat(_)) {
                return;
            }
            MInst::SlotAddr { dst: cx.w(dst, 0), slot, off }
        }
        MInst::ParamAddr { dst, off } => {
            if matches!(loc_of(dst, alloc), Loc::Remat(_)) {
                return;
            }
            MInst::ParamAddr { dst: cx.w(dst, 0), off }
        }
        MInst::LoadStackParam { dst, size, off } => MInst::LoadStackParam { dst: cx.w(dst, 0), size, off },
        MInst::StoreStackArg { src, size, off } => MInst::StoreStackArg { src: cx.r(src), size, off },
        MInst::GlobalAddr { dst, kind } => {
            if matches!(loc_of(dst, alloc), Loc::Remat(_)) {
                return;
            }
            MInst::GlobalAddr { dst: cx.w(dst, 0), kind }
        }
        MInst::TlsAddr { dst, tlv } => MInst::TlsAddr { dst: cx.w(dst, 0), tlv },
        MInst::AluShift { dst, is64, op, lhs, rhs, shift, amt } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::AluShift { dst: cx.w_preserve_t0(dst), is64, op, lhs: l, rhs: r, shift, amt }
        }
        MInst::AddExt { dst, is_sub, lhs, rhs, ext, shift } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::AddExt { dst: cx.w_preserve_t0(dst), is_sub, lhs: l, rhs: r, ext, shift }
        }
        MInst::AddSubImm { dst, is64, is_sub, lhs, imm12, shift12 } => {
            if matches!(loc_of(dst, alloc), Loc::Remat(_)) {
                return;
            }
            let l = cx.r(lhs);
            MInst::AddSubImm { dst: cx.w_preserve_t0(dst), is64, is_sub, lhs: l, imm12, shift12 }
        }
        MInst::AddSubImmFlags { dst, is64, is_sub, lhs, imm12, shift12 } => {
            let l = cx.r(lhs);
            MInst::AddSubImmFlags { dst: cx.w_preserve_t0(dst), is64, is_sub, lhs: l, imm12, shift12 }
        }
        MInst::AndsImm { dst, is64, lhs, enc } => {
            let l = cx.r(lhs);
            MInst::AndsImm { dst: cx.w_preserve_t0(dst), is64, lhs: l, enc }
        }
        MInst::AndsReg { dst, is64, is_bic, lhs, rhs, shift, amt } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::AndsReg { dst: cx.w(dst, 0), is64, is_bic, lhs: l, rhs: r, shift, amt }
        }
        MInst::LogicImm { dst, is64, op, lhs, enc } => {
            let l = cx.r(lhs);
            MInst::LogicImm { dst: cx.w_preserve_t0(dst), is64, op, lhs: l, enc }
        }
        MInst::Mul { dst, is64, lhs, rhs } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::Mul { dst: cx.w(dst, 0), is64, lhs: l, rhs: r }
        }
        MInst::MAdd { dst, is64, is_sub, lhs, rhs, acc } => {
            let (l, r, a) = (cx.r(lhs), cx.r(rhs), cx.r(acc));
            MInst::MAdd { dst: cx.w(dst, 0), is64, is_sub, lhs: l, rhs: r, acc: a }
        }
        MInst::MulH { dst, is64, signed, lhs, rhs } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::MulH { dst: cx.w(dst, 0), is64, signed, lhs: l, rhs: r }
        }
        MInst::Div { dst, is64, signed, lhs, rhs } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::Div { dst: cx.w(dst, 0), is64, signed, lhs: l, rhs: r }
        }
        MInst::ShiftReg { dst, is64, kind, lhs, rhs } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::ShiftReg { dst: cx.w(dst, 0), is64, kind, lhs: l, rhs: r }
        }
        MInst::ShiftImm { dst, is64, kind, lhs, amt } => {
            let l = cx.r(lhs);
            MInst::ShiftImm { dst: cx.w(dst, 0), is64, kind, lhs: l, amt }
        }
        MInst::Bitfield { dst, is64, signed, src, lsb, width } => {
            let s = cx.r(src);
            MInst::Bitfield { dst: cx.w(dst, 0), is64, signed, src: s, lsb, width }
        }
        MInst::BitfieldInsert { dst, is64, is_bfxil, src, lsb, width } => {
            let (d_in, s) = (cx.r(dst), cx.r(src));
            let d_out = cx.w(dst, 0);
            if d_out != d_in {
                cx.pre.push(MInst::Mov { dst: d_out, src: d_in, class: RegClass::Gpr });
            }
            MInst::BitfieldInsert { dst: d_out, is64, is_bfxil, src: s, lsb, width }
        }
        MInst::Extr { dst, is64, hi, lo, lsb } => {
            let (h, l) = (cx.r(hi), cx.r(lo));
            MInst::Extr { dst: cx.w_preserve_t0(dst), is64, hi: h, lo: l, lsb }
        }
        MInst::IntUn { dst, is64, op, src, bswap_16 } => {
            let s = cx.r(src);
            MInst::IntUn { dst: cx.w(dst, 0), is64, op, src: s, bswap_16 }
        }
        MInst::Extend { dst, dst_64, src_bits, signed, src } => {
            let s = cx.r(src);
            MInst::Extend { dst: cx.w(dst, 0), dst_64, src_bits, signed, src: s }
        }
        MInst::AddSubFlags { dst, is64, is_sub, lhs, rhs } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::AddSubFlags { dst: cx.w(dst, 0), is64, is_sub, lhs: l, rhs: r }
        }
        MInst::AdcSbc { dst, is64, is_sub, sets_flags, lhs, rhs } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::AdcSbc { dst: cx.w(dst, 0), is64, is_sub, sets_flags, lhs: l, rhs: r }
        }
        MInst::CmpReg { is64, lhs, rhs, shift, amt } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::CmpReg { is64, lhs: l, rhs: r, shift, amt }
        }
        MInst::CmpImm { is64, lhs, imm12, is_cmn } => MInst::CmpImm { is64, lhs: cx.r(lhs), imm12, is_cmn },
        MInst::CCmpImm { is64, is_cmn, lhs, imm5, nzcv, cond } => {
            MInst::CCmpImm { is64, is_cmn, lhs: cx.r(lhs), imm5, nzcv, cond }
        }
        MInst::CCmpReg { is64, is_cmn, lhs, rhs, nzcv, cond } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::CCmpReg { is64, is_cmn, lhs: l, rhs: r, nzcv, cond }
        }
        MInst::TstImm { is64, lhs, enc } => MInst::TstImm { is64, lhs: cx.r(lhs), enc },
        MInst::TstReg { is64, lhs, rhs, shift, amt } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::TstReg { is64, lhs: l, rhs: r, shift, amt }
        }
        MInst::Cset { dst, cond } => MInst::Cset { dst: cx.w(dst, 0), cond },
        MInst::CSel { dst, is64, op, cond, tval, fval } => {
            let (t, f) = (cx.r(tval), cx.r(fval));
            MInst::CSel { dst: cx.w(dst, 0), is64, op, cond, tval: t, fval: f }
        }
        MInst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            let dv = cx.w(dst_val, 0);
            let do_ = cx.w(dst_ovf, 1);
            MInst::IntOvf { dst_val: dv, dst_ovf: do_, ty, op, lhs: l, rhs: r }
        }
        MInst::FltBin { dst, is64, op, lhs, rhs } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::FltBin { dst: cx.w(dst, 0), is64, op, lhs: l, rhs: r }
        }
        MInst::FltUn { dst, is64, op, src } => {
            let s = cx.r(src);
            MInst::FltUn { dst: cx.w(dst, 0), is64, op, src: s }
        }
        MInst::FMAdd { dst, is64, is_sub, lhs, rhs, acc } => {
            let (l, r, a) = (cx.r(lhs), cx.r(rhs), cx.r(acc));
            MInst::FMAdd { dst: cx.w(dst, 0), is64, is_sub, lhs: l, rhs: r, acc: a }
        }
        MInst::FCmp { is64, lhs, rhs } => MInst::FCmp { is64, lhs: cx.r(lhs), rhs: cx.r(rhs) },
        MInst::FCSel { dst, is64, cond, tval, fval } => {
            let (t, f) = (cx.r(tval), cx.r(fval));
            MInst::FCSel { dst: cx.w(dst, 0), is64, cond, tval: t, fval: f }
        }
        MInst::IntToFlt { dst, dst_64, src_64, signed, src } => {
            let s = cx.r(src);
            MInst::IntToFlt { dst: cx.w(dst, 0), dst_64, src_64, signed, src: s }
        }
        MInst::FltToInt { dst, dst_64, src_64, signed, src } => {
            let s = cx.r(src);
            MInst::FltToInt { dst: cx.w(dst, 0), dst_64, src_64, signed, src: s }
        }
        MInst::FpCvt { dst, to_64, src } => {
            let s = cx.r(src);
            MInst::FpCvt { dst: cx.w(dst, 0), to_64, src: s }
        }
        MInst::FMovGpr { dst, src, is64, to_fpr } => {
            let s = cx.r(src);
            MInst::FMovGpr { dst: cx.w(dst, 0), src: s, is64, to_fpr }
        }
        MInst::LdrImm { dst, size, base, off } => {
            if !base.is_phys()
                && let Loc::Remat(RematDef::SlotAddr { slot, off: soff }) = loc_of(base, alloc)
                && let Some(tot) = soff.checked_add(off)
            {
                MInst::LdrSlot { dst: cx.w(dst, 0), size, slot, off: tot }
            } else if !base.is_phys()
                && let Loc::Remat(RematDef::AddImm { base_r, is_sub, imm12, shift12 }) = loc_of(base, alloc)
                && let delta = if shift12 { (imm12 as i32) << 12 } else { imm12 as i32 }
                && let Some(tot) = if is_sub { off.checked_sub(delta) } else { off.checked_add(delta) }
                && fits_ldr_str_imm(size, tot)
            {
                MInst::LdrImm { dst: cx.w(dst, 0), size, base: VReg::phys(base_r), off: tot }
            } else {
                let b = cx.r(base);
                MInst::LdrImm { dst: cx.w_preserve_t0(dst), size, base: b, off }
            }
        }
        MInst::StrImm { src, size, base, off } => {
            let s = cx.r(src);
            if !base.is_phys()
                && let Loc::Remat(RematDef::SlotAddr { slot, off: soff }) = loc_of(base, alloc)
                && let Some(tot) = soff.checked_add(off)
            {
                MInst::StrSlot { src: s, size, slot, off: tot }
            } else if !base.is_phys()
                && let Loc::Remat(RematDef::AddImm { base_r, is_sub, imm12, shift12 }) = loc_of(base, alloc)
                && let delta = if shift12 { (imm12 as i32) << 12 } else { imm12 as i32 }
                && let Some(tot) = if is_sub { off.checked_sub(delta) } else { off.checked_add(delta) }
                && fits_ldr_str_imm(size, tot)
            {
                MInst::StrImm { src: s, size, base: VReg::phys(base_r), off: tot }
            } else {
                MInst::StrImm { src: s, size, base: cx.r(base), off }
            }
        }
        MInst::LdrReg { dst, size, base, idx, scaled, ext } => {
            let (b, i) = (cx.r(base), cx.r(idx));
            MInst::LdrReg { dst: cx.w(dst, 0), size, base: b, idx: i, scaled, ext }
        }
        MInst::StrReg { src, size, base, idx, scaled, ext } => {
            MInst::StrReg { src: cx.r(src), size, base: cx.r(base), idx: cx.r(idx), scaled, ext }
        }
        MInst::LdrSlot { dst, size, slot, off } => MInst::LdrSlot { dst: cx.w(dst, 0), size, slot, off },
        MInst::StrSlot { src, size, slot, off } => MInst::StrSlot { src: cx.r(src), size, slot, off },
        MInst::LdrSpill { dst, size, off } => MInst::LdrSpill { dst: cx.w(dst, 0), size, off },
        MInst::StrSpill { src, size, off } => MInst::StrSpill { src: cx.r(src), size, off },
        MInst::LdpImm { dst1, dst2, size, base, off } => {
            if !base.is_phys()
                && let Loc::Remat(RematDef::AddImm { base_r, is_sub, imm12, shift12 }) = loc_of(base, alloc)
                && let delta = if shift12 { (imm12 as i32) << 12 } else { imm12 as i32 }
                && let Some(tot) = if is_sub { off.checked_sub(delta) } else { off.checked_add(delta) }
                && fits_ldp_stp_imm(size, tot)
            {
                MInst::LdpImm { dst1: cx.w(dst1, 0), dst2: cx.w(dst2, 1), size, base: VReg::phys(base_r), off: tot }
            } else {
                let b = cx.r(base);
                MInst::LdpImm { dst1: cx.w(dst1, 0), dst2: cx.w(dst2, 1), size, base: b, off }
            }
        }
        MInst::LdpPost { dst1, dst2, size, base, inc } => {
            let b = cx.r(base);
            MInst::LdpPost { dst1: cx.w(dst1, 0), dst2: cx.w(dst2, 1), size, base: b, inc }
        }
        MInst::LdrPost { dst, size, base, inc } => {
            let b = cx.r(base);
            MInst::LdrPost { dst: cx.w(dst, 0), size, base: b, inc }
        }
        MInst::StrPost { src, size, base, inc } => {
            MInst::StrPost { src: cx.r(src), size, base: cx.r(base), inc }
        }
        MInst::StpPost { src1, src2, size, base, inc } => {
            MInst::StpPost { src1: cx.r(src1), src2: cx.r(src2), size, base: cx.r(base), inc }
        }
        MInst::StpImm { src1, src2, size, base, off } => {
            let (s1, s2) = (cx.r(src1), cx.r(src2));
            if !base.is_phys()
                && let Loc::Remat(RematDef::AddImm { base_r, is_sub, imm12, shift12 }) = loc_of(base, alloc)
                && let delta = if shift12 { (imm12 as i32) << 12 } else { imm12 as i32 }
                && let Some(tot) = if is_sub { off.checked_sub(delta) } else { off.checked_add(delta) }
                && fits_ldp_stp_imm(size, tot)
            {
                MInst::StpImm { src1: s1, src2: s2, size, base: VReg::phys(base_r), off: tot }
            } else {
                MInst::StpImm { src1: s1, src2: s2, size, base: cx.r(base), off }
            }
        }
        MInst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
            MInst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len }
        }
        MInst::MemCpy { dst, src, len } => {
            let d = cx.r(dst);
            // `emit_a64` copies `(dst, src)` into `(T0=x16, T1=x17)` for `len > 128` loops; if `dst` did not
            // need `T0`, reserve `T0` so a remat/spilled `src` (`SlotAddr`) materializes directly into `T1=x17`!
            if len > 128 && cx.gpr_used == 0 && d != VReg::phys(SCRATCH_GPR[0]) {
                cx.gpr_used = 1;
            }
            let s = cx.r(src);
            MInst::MemCpy { dst: d, src: s, len }
        }
        MInst::Prefetch { base, off, write, locality } => {
            if !base.is_phys()
                && let Loc::Remat(RematDef::AddImm { base_r, is_sub, imm12, shift12 }) = loc_of(base, alloc)
                && let delta = if shift12 { (imm12 as i32) << 12 } else { imm12 as i32 }
                && let Some(new_off) = if is_sub { off.checked_sub(delta) } else { off.checked_add(delta) }
            {
                MInst::Prefetch { base: VReg::phys(base_r), off: new_off, write, locality }
            } else {
                MInst::Prefetch { base: cx.r(base), off, write, locality }
            }
        }
        MInst::AtomicLoad { dst, ty, ord, ptr } => {
            let p = cx.r(ptr);
            MInst::AtomicLoad { dst: cx.w(dst, 0), ty, ord, ptr: p }
        }
        MInst::AtomicStore { ty, ord, ptr, val } => MInst::AtomicStore { ty, ord, ptr: cx.r(ptr), val: cx.r(val) },
        MInst::AtomicRmw { dst, ty, op, ord, ptr, val } => {
            let (p, v) = (cx.r(ptr), cx.r(val));
            MInst::AtomicRmw { dst: cx.w(dst, 0), ty, op, ord, ptr: p, val: v }
        }
        MInst::AtomicCas { dst_old, dst_ok, ty, ord, ptr, expected, desired, exp_imm } => {
            let (p, e, d) = (cx.r(ptr), cx.r(expected), cx.r(desired));
            let do_old = cx.w(dst_old, 0);
            let do_ok = cx.w(dst_ok, 1);
            MInst::AtomicCas { dst_old: do_old, dst_ok: do_ok, ty, ord, ptr: p, expected: e, desired: d, exp_imm }
        }
        MInst::Fence { ord } => MInst::Fence { ord },
        MInst::VecSplat { dst, elem, src } => {
            let s = cx.r(src);
            MInst::VecSplat { dst: cx.w(dst, 0), elem, src: s }
        }
        MInst::VecLd1r { dst, elem, base } => {
            let b = cx.r(base);
            MInst::VecLd1r { dst: cx.w(dst, 0), elem, base: b }
        }
        MInst::VecBin { dst, elem, op, lhs, rhs } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::VecBin { dst: cx.w(dst, 0), elem, op, lhs: l, rhs: r }
        }
        MInst::VecUn { dst, elem, op, src } => {
            let s = cx.r(src);
            MInst::VecUn { dst: cx.w(dst, 0), elem, op, src: s }
        }
        MInst::VecBsl { dst, mask, tval, fval } => {
            let (m, t, f) = (cx.r(mask), cx.r(tval), cx.r(fval));
            MInst::VecBsl { dst: cx.w(dst, 0), mask: m, tval: t, fval: f }
        }
        MInst::VecTernary { dst, op, a, b, c } => {
            let (ra, rb, rc) = (cx.r(a), cx.r(b), cx.r(c));
            MInst::VecTernary { dst: cx.w(dst, 0), op, a: ra, b: rb, c: rc }
        }
        MInst::VecXar { dst, lhs, rhs, amt } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::VecXar { dst: cx.w(dst, 0), lhs: l, rhs: r, amt }
        }
        MInst::VecPmull { dst, lhs, rhs } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::VecPmull { dst: cx.w(dst, 0), lhs: l, rhs: r }
        }
        MInst::VecDot { dst, acc, lhs, rhs, signed } => {
            let (a, l, r) = (cx.r(acc), cx.r(lhs), cx.r(rhs));
            MInst::VecDot { dst: cx.w(dst, 0), acc: a, lhs: l, rhs: r, signed }
        }
        MInst::Crc32 { dst, acc, val, size, castagnoli } => {
            let (a, v) = (cx.r(acc), cx.r(val));
            MInst::Crc32 { dst: cx.w(dst, 0), acc: a, val: v, size, castagnoli }
        }
        MInst::VecExtract { dst, elem, vec, lane } => {
            let v = cx.r(vec);
            MInst::VecExtract { dst: cx.w(dst, 0), elem, vec: v, lane }
        }
        MInst::VecInsert { dst, elem, vec, lane, val } => {
            let (v, x) = (cx.r(vec), cx.r(val));
            MInst::VecInsert { dst: cx.w(dst, 0), elem, vec: v, lane, val: x }
        }
        MInst::VecReduceAdd { dst, elem, vec } => {
            let v = cx.r(vec);
            MInst::VecReduceAdd { dst: cx.w(dst, 0), elem, vec: v }
        }
        MInst::Neon1 { dst, src, word } => {
            let s = cx.r(src);
            MInst::Neon1 { dst: cx.w(dst, 0), src: s, word }
        }
        MInst::Neon2 { dst, lhs, rhs, word } => {
            let (l, r) = (cx.r(lhs), cx.r(rhs));
            MInst::Neon2 { dst: cx.w(dst, 0), lhs: l, rhs: r, word }
        }
        MInst::NeonAcc { dst, acc, lhs, rhs, word } => {
            let (a, l) = (cx.r(acc), cx.r(lhs));
            let r = if rhs == VReg::INVALID { rhs } else { cx.r(rhs) };
            MInst::NeonAcc { dst: cx.w(dst, 0), acc: a, lhs: l, rhs: r, word }
        }
        MInst::VecMovi { dst, word } => MInst::VecMovi { dst: cx.w(dst, 0), word },
        MInst::Call {
            target,
            arg_gpr_mask,
            arg_fpr_mask,
            ret_gpr_mask,
            ret_fpr_mask,
            clobber_gpr,
            clobber_fpr,
            lpad,
            lpad_catch,
        } => {
            let t = match target {
                MCallTarget::Indirect(v) => MCallTarget::Indirect(cx.r(v)),
                other => other,
            };
            MInst::Call {
                target: t,
                arg_gpr_mask,
                arg_fpr_mask,
                ret_gpr_mask,
                ret_fpr_mask,
                clobber_gpr,
                clobber_fpr,
                lpad,
                lpad_catch,
            }
        }
        MInst::Jump(t) => MInst::Jump(t),
        MInst::BCond { cond, target } => MInst::BCond { cond, target },
        MInst::Cbz { reg, is64, nonzero, target } => MInst::Cbz { reg: cx.r(reg), is64, nonzero, target },
        MInst::Tbz { reg, bit, nonzero, target } => MInst::Tbz { reg: cx.r(reg), bit, nonzero, target },
        MInst::Ret { ret_gpr_mask, ret_fpr_mask } => MInst::Ret { ret_gpr_mask, ret_fpr_mask },
        MInst::TailCall { target, arg_gpr_mask, arg_fpr_mask } => {
            let t = match target {
                MCallTarget::Indirect(v) => MCallTarget::Indirect(cx.r(v)),
                other => other,
            };
            MInst::TailCall { target: t, arg_gpr_mask, arg_fpr_mask }
        }
        MInst::Trap => MInst::Trap,
    };

    out.extend(cx.pre);
    out.push(rewritten);
    out.extend(cx.post);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isel::{AluOp, Cond, MBlock, MCallTarget, MFunc, MInst, ShiftKind};

    #[test]
    fn loop_hot_interval_evicts_cold_outer_intervals_and_trivial_zero_const() {
        // Fill all 10 callee-saved GPRs (`x19..x28`) in entry block `b0` (`loop_depth = 0`) with 9 cold outer vars
        // + 1 trivial `MovImm(0)` constant (used across the function), then enter a `loop_depth = 1` loop (`b1`)
        // whose mutable accumulator `h` ALSO crosses a post-loop call (`b2`).
        // `h` MUST stay in a physical register (ZERO spill loads/stores inside `b1`), evicting a cold outer value!
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![
                MBlock { insts: Vec::new(), succs: vec![1], loop_depth: 0, is_cold: false },
                MBlock { insts: Vec::new(), succs: vec![1, 2], loop_depth: 0, is_cold: false }, // intentionally 0 to also test `compute_mfunc_loop_depths`!
                MBlock { insts: Vec::new(), succs: Vec::new(), loop_depth: 0, is_cold: false },
            ],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            local_bytes: 0,
            frame_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_calls: true,
            uses_fp: false,
            has_fp_lr: true,
            frameless: false,
        };
        let zero = mf.new_vreg(RegClass::Gpr);
        mf.blocks[0].insts.push(MInst::MovImm { dst: zero, is64: true, val: 0 });
        let mut colds = Vec::new();
        for k in 1..=10u64 {
            let v = mf.new_vreg(RegClass::Gpr);
            mf.blocks[0].insts.push(MInst::MovImm { dst: v, is64: true, val: 0x1_0000_0000 + k });
            colds.push(v);
        }
        // Hot loop accumulator `h` and counter `i` born right after the 11 entry values.
        let h = mf.new_vreg(RegClass::Gpr);
        let i_reg = mf.new_vreg(RegClass::Gpr);
        let n_lim = mf.new_vreg(RegClass::Gpr);
        mf.blocks[0].insts.push(MInst::MovImm { dst: h, is64: true, val: 0xDEAD_BEEF_CAFE_BABE });
        mf.blocks[0].insts.push(MInst::MovImm { dst: i_reg, is64: true, val: 0 });
        mf.blocks[0].insts.push(MInst::MovImm { dst: n_lim, is64: true, val: 1000 });
        mf.blocks[0].insts.push(MInst::Jump(1));

        // Loop block `b1`: hot updates to `h` and `i_reg` + one use of `zero`!
        let tmp = mf.new_vreg(RegClass::Gpr);
        mf.blocks[1].insts.extend([
            MInst::AluShift { dst: tmp, is64: true, op: AluOp::Eor, lhs: h, rhs: i_reg, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AluShift { dst: h, is64: true, op: AluOp::Add, lhs: h, rhs: tmp, shift: ShiftKind::Lsl, amt: 3 },
            MInst::AluShift { dst: h, is64: true, op: AluOp::Add, lhs: h, rhs: zero, shift: ShiftKind::Lsl, amt: 0 },
            MInst::AddSubImm { dst: i_reg, is64: true, is_sub: false, lhs: i_reg, imm12: 1, shift12: false },
            MInst::CmpReg { is64: true, lhs: i_reg, rhs: n_lim, shift: crate::isel::ShiftKind::Lsl, amt: 0 },
            MInst::BCond { cond: Cond::Lo, target: 1 },
            MInst::Jump(2),
        ]);

        // Exit block `b2`: a call so ALL `colds`, `zero`, and `h` cross a call (`crosses_call = true`),
        // then sum them all into `x0`!
        mf.blocks[2].insts.push(MInst::Call {
            target: MCallTarget::Direct(99),
            arg_gpr_mask: 0,
            arg_fpr_mask: 0,
            ret_gpr_mask: 0,
            ret_fpr_mask: 0,
            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
            lpad: None,
            lpad_catch: false,
        });
        let mut acc = h;
        for &c in &colds {
            let nxt = mf.new_vreg(RegClass::Gpr);
            mf.blocks[2].insts.push(MInst::AluShift {
                dst: nxt,
                is64: true,
                op: AluOp::Add,
                lhs: acc,
                rhs: c,
                shift: ShiftKind::Lsl,
                amt: 0,
            });
            acc = nxt;
        }
        let fin = mf.new_vreg(RegClass::Gpr);
        mf.blocks[2].insts.push(MInst::AluShift {
            dst: fin,
            is64: true,
            op: AluOp::Add,
            lhs: acc,
            rhs: zero,
            shift: ShiftKind::Lsl,
            amt: 0,
        });
        mf.blocks[2].insts.push(MInst::Mov { dst: VReg::phys(0), src: fin, class: RegClass::Gpr });
        mf.blocks[2].insts.push(MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 });

        allocate(&mut mf).expect("allocate");

        // Hot loop block `b1` MUST have ZERO spill stores (`h` and `i_reg` stayed in physical registers!)
        // and ZERO spill loads (since `zero` is rematerialized)!
        let loop_spill_stores = mf.blocks[1].insts.iter().filter(|i| matches!(i, MInst::StrSpill { .. })).count();
        let loop_spill_loads = mf.blocks[1].insts.iter().filter(|i| matches!(i, MInst::LdrSpill { .. })).count();
        assert_eq!(loop_spill_stores, 0, "hot loop accumulator `h` must NEVER be spilled inside the loop!");
        assert_eq!(loop_spill_loads, 0, "rematerializable constants must NEVER emit LdrSpill!");
    }

    #[test]
    fn rematerializes_15_constants_and_slot_addrs_with_zero_spills_and_executes_bit_exact() {
        use crate::ir::*;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{OP_RET, TY_I8};
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        // Callee 0: `_helper_mix(x, y) -> x * 3 + (y ^ 0x55)` (clobbers caller-saved regs across the call!).
        let mut f_helper = SsaFn::new(0, "_remat_helper".into());
        let hb0 = f_helper.new_block();
        let hx = f_helper.new_val(Ty::I64);
        let hy = f_helper.new_val(Ty::I64);
        f_helper.params.push((AbiReg::Gpr(0), Ty::I64, hx));
        f_helper.params.push((AbiReg::Gpr(1), Ty::I64, hy));
        let hc3 = f_helper.new_val(Ty::I64);
        let hmul = f_helper.new_val(Ty::I64);
        let hxor = f_helper.new_val(Ty::I64);
        let hres = f_helper.new_val(Ty::I64);
        f_helper.blocks[hb0.index()].insts.extend([
            Inst::Const { dst: hc3, ty: Ty::I64, val: 3 },
            Inst::IntBin { dst: hmul, ty: Ty::I64, op: IntBinOp::Mul, lhs: hx, rhs: hc3 },
            Inst::IntBinImm { dst: hxor, ty: Ty::I64, op: IntBinOp::Xor, lhs: hy, imm: 0x55 },
            Inst::IntBin { dst: hres, ty: Ty::I64, op: IntBinOp::Add, lhs: hmul, rhs: hxor },
        ]);
        f_helper.blocks[hb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hres)]);

        // Caller 1: 15 distinct rematerializable constants (<= 2 ARM64 insns each) + 3 `StackAddr`s = 18 values
        // live simultaneously across a call (exceeding all 10 callee-saved GPRs `x19..x28`!).
        // Every single one MUST either stay in a reg or rematerialize -> ZERO spill slots & ZERO StrSpill/LdrSpill!
        let mut f = SsaFn::new(1, "_remat_high_pressure".into());
        let b0 = f.new_block();
        let a = f.new_val(Ty::I64);
        let b = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, a));
        f.params.push((AbiReg::Gpr(1), Ty::I64, b));

        let s0 = f.new_slot(16, 8, 0);
        let s1 = f.new_slot(16, 8, 16);
        let s2 = f.new_slot(16, 8, 32);
        let p0 = f.new_val(Ty::Ptr);
        let p1 = f.new_val(Ty::Ptr);
        let p2 = f.new_val(Ty::Ptr);
        f.blocks[b0.index()].insts.extend([
            Inst::StackAddr { dst: p0, slot: s0, off: 0 },
            Inst::StackAddr { dst: p1, slot: s1, off: 0 },
            Inst::StackAddr { dst: p2, slot: s2, off: 0 },
        ]);

        let consts: [u64; 15] = [
            0,
            1,
            u64::MAX,
            7,
            42,
            0x1234,
            0xFFFF,
            0x1_0000,
            0x1234_5678,
            0xFFFF_FFFF_FFFF_1234,
            0x00FF_0000_0000_00AA,
            0xCAFE_0000_0000_0000,
            0x0000_BEEF_0000_0005,
            0xFFFF_FFFF_0000_0000,
            0x0000_0000_8000_0001,
        ];
        let mut cvals = Vec::with_capacity(consts.len());
        for &cv in &consts {
            let v = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.push(Inst::Const { dst: v, ty: Ty::I64, val: cv });
            cvals.push(v);
        }

        // Store `0` (`cvals[0]`) twice into `s0` (triggers `xzr` folding + `stp xzr, xzr`!) and store `a`, `b` into `s1`, `s2`.
        f.blocks[b0.index()].insts.extend([
            Inst::Store { ty: Ty::I64, ptr: p0, off: 0, val: cvals[0] },
            Inst::Store { ty: Ty::I64, ptr: p0, off: 8, val: cvals[0] },
            Inst::Store { ty: Ty::I64, ptr: p1, off: 0, val: a },
            Inst::Store { ty: Ty::I64, ptr: p2, off: 0, val: b },
        ]);

        // Call `_remat_helper(a, b)` while all 15 constants + 3 `StackAddr`s are live across the call!
        let call_ret = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(0),
            args: vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, call_ret)],
            lpad: None,
            lpad_catch: false,
        })));

        // After the call, read back from `p0`, `p1`, `p2` AND fold all 15 constants TWICE (so multi-use constants
        // genuinely saturate callee-saved GPRs and force rematerialization!) into the return value!
        let ld0 = f.new_val(Ty::I64);
        let ld0_hi = f.new_val(Ty::I64);
        let ld1 = f.new_val(Ty::I64);
        let ld2 = f.new_val(Ty::I64);
        f.blocks[b0.index()].insts.extend([
            Inst::Load { dst: ld0, ty: Ty::I64, ptr: p0, off: 0 },
            Inst::Load { dst: ld0_hi, ty: Ty::I64, ptr: p0, off: 8 },
            Inst::Load { dst: ld1, ty: Ty::I64, ptr: p1, off: 0 },
            Inst::Load { dst: ld2, ty: Ty::I64, ptr: p2, off: 0 },
        ]);

        let mut acc = call_ret;
        for &lv in &[ld0, ld0_hi, ld1, ld2] {
            let nxt = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.push(Inst::IntBin { dst: nxt, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: lv });
            acc = nxt;
        }
        // First pass: XOR each constant; second pass: ADD each constant (guarantees >= 2 uses per constant!).
        for &cv in &cvals {
            let nxt = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.push(Inst::IntBin { dst: nxt, ty: Ty::I64, op: IntBinOp::Xor, lhs: acc, rhs: cv });
            acc = nxt;
        }
        for &cv in &cvals {
            let nxt = f.new_val(Ty::I64);
            f.blocks[b0.index()].insts.push(Inst::IntBin { dst: nxt, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: cv });
            acc = nxt;
        }
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        // 1. Inspect machine IR after `isel -> regalloc -> peep_a64`: MUST have 0 spill slots & 0 StrSpill/LdrSpill!
        let mut mf = crate::isel::select_fn(&f).expect("select_fn");
        allocate(&mut mf).expect("allocate");
        crate::peep_a64::run(&mut mf);

        let str_spills: usize = mf.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, MInst::StrSpill { .. })).count();
        let ldr_spills: usize = mf.blocks.iter().flat_map(|b| &b.insts).filter(|i| matches!(i, MInst::LdrSpill { .. })).count();
        assert_eq!(str_spills, 0, "rematerializable constants & SlotAddrs must emit 0 StrSpill!");
        assert_eq!(ldr_spills, 0, "rematerializable constants & SlotAddrs must emit 0 LdrSpill!");
        assert_eq!(mf.local_bytes, 48, "0 bytes of spill slots should be allocated (only 3 * 16B stack slots = 48B)!");
        let has_xzr_store = mf.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i,
                MInst::StpImm { src1, src2, .. } if *src1 == VReg::phys(31) && *src2 == VReg::phys(31)
            ) || matches!(i, MInst::StrSlot { src, .. } | MInst::StrImm { src, .. } if *src == VReg::phys(31))
        });
        assert!(has_xzr_store, "zero constant stores must fold to ARM64 xzr!");

        // 2. Compile to live Apple Silicon ARM64 machine code and verify bit-exact execution on MAP_JIT!
        let nf_helper = crate::emit_a64::compile_fn(&f_helper).expect("compile helper");
        let nf_main = crate::emit_a64::compile_fn(&f).expect("compile main");
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 8 }).expect("ModuleBuf");
        for _ in 0..2 {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        m.names = vec!["_remat_helper".into(), "_remat_high_pressure".into()];
        m.native_fns = vec![Some(nf_helper), Some(nf_main)];
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage");
        let h = sym_hash("_remat_high_pressure");

        for (av, bv) in [(0i64, 0i64), (17, -42), (0x1234_5678, -0x7FFF_1234)] {
            let mut want = (av as u64).wrapping_mul(3).wrapping_add((bv as u64) ^ 0x55);
            want = want.wrapping_add(av as u64).wrapping_add(bv as u64);
            for &cv in &consts {
                want ^= cv;
            }
            for &cv in &consts {
                want = want.wrapping_add(cv);
            }
            let got = jit.call_i64(h, av, bv).unwrap() as u64;
            assert_eq!(got, want, "bit-exact mismatch for ({av}, {bv})");
        }
    }

    #[test]
    fn wave68_cfg_exact_crosses_call_and_hole_aware_regalloc_live_jit() {
        use crate::ir::*;
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{OP_RET, TY_I8};
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        // Callee 0: `_w68_cold_helper(x, y) -> x * 11 + y`
        let mut f_cold = SsaFn::new(0, "_w68_cold_helper".into());
        let cb0 = f_cold.new_block();
        let cx = f_cold.new_val(Ty::I64);
        let cy = f_cold.new_val(Ty::I64);
        f_cold.params.push((AbiReg::Gpr(0), Ty::I64, cx));
        f_cold.params.push((AbiReg::Gpr(1), Ty::I64, cy));
        let c11 = f_cold.new_val(Ty::I64);
        let cmul = f_cold.new_val(Ty::I64);
        let cres = f_cold.new_val(Ty::I64);
        f_cold.blocks[cb0.index()].insts.extend([
            Inst::Const { dst: c11, ty: Ty::I64, val: 11 },
            Inst::IntBin { dst: cmul, ty: Ty::I64, op: IntBinOp::Mul, lhs: cx, rhs: c11 },
            Inst::IntBin { dst: cres, ty: Ty::I64, op: IntBinOp::Add, lhs: cmul, rhs: cy },
        ]);
        f_cold.blocks[cb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cres)]);

        // Caller 1: `_w68_hot_fast_path(a, b)`
        // `b0` computes 12 real non-rematerializable GPR values, then branches to `b1` (cold sibling branch with Call,
        // placed linearly BETWEEN `b0` and `b2`!) when `a < 0`, else `b2` (hot fast path summing all 12 values!).
        // With exact CFG-aware `crosses_call`, NONE of the 12 values cross `b1`'s call -> ALL 12 stay in caller-saved
        // `x0..x14` with ZERO callee-saved pushes (`saved_gpr_mask == 0`) and ZERO spills (`local_bytes == 0`)!
        let mut f = SsaFn::new(1, "_w68_hot_fast_path".into());
        let b0 = f.new_block();
        let b1 = f.new_block();
        let b2 = f.new_block();
        let a = f.new_val(Ty::I64);
        let b = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::I64, a));
        f.params.push((AbiReg::Gpr(1), Ty::I64, b));

        let mut hot_vals = Vec::new();
        let mut cur = a;
        for k in 1..=12u64 {
            let v = f.new_val(Ty::I64);
            let op = if k % 2 == 0 { IntBinOp::Xor } else { IntBinOp::Add };
            f.blocks[b0.index()].insts.push(Inst::IntBinImm { dst: v, ty: Ty::I64, op, lhs: cur, imm: k * 7 });
            hot_vals.push(v);
            cur = v;
        }
        f.blocks[b0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::SLt,
            lhs: a,
            imm: 0,
            then_bb: b1,
            else_bb: b2,
        };

        // `b1`: cold sibling branch (linearly between `b0` and `b2`!) with a real Call!
        let call_ret = f.new_val(Ty::I64);
        f.blocks[b1.index()].is_cold = true;
        f.blocks[b1.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(0),
            args: vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, call_ret)],
            lpad: None,
            lpad_catch: false,
        })));
        f.blocks[b1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, call_ret)]);

        // `b2`: hot path (linearly after `b1`!) summing all 12 hot values + `b`!
        let mut acc = b;
        for &v in &hot_vals {
            let nxt = f.new_val(Ty::I64);
            f.blocks[b2.index()].insts.push(Inst::IntBin { dst: nxt, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: v });
            acc = nxt;
        }
        f.blocks[b2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);

        // Caller 2: `_w68_hole_sharing(a, b)` — 14 values live in `b0` & `b2` (hole over `b1`) + 14 OTHER values
        // live exclusively inside `b1` (28 total values > 25 allocatable GPRs -> 0 spills ONLY with hole-aware regalloc!).
        let mut f_hole = SsaFn::new(2, "_w68_hole_sharing".into());
        let hb0 = f_hole.new_block();
        let hb1 = f_hole.new_block();
        let hb2 = f_hole.new_block();
        let ha = f_hole.new_val(Ty::I64);
        let hb = f_hole.new_val(Ty::I64);
        f_hole.params.push((AbiReg::Gpr(0), Ty::I64, ha));
        f_hole.params.push((AbiReg::Gpr(1), Ty::I64, hb));

        let mut outer_vals = Vec::new();
        for k in 1..=14u64 {
            let v = f_hole.new_val(Ty::I64);
            f_hole.blocks[hb0.index()].insts.push(Inst::IntBinImm {
                dst: v,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: if k % 2 == 0 { ha } else { hb },
                imm: k * 13,
            });
            outer_vals.push(v);
        }
        f_hole.blocks[hb0.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: ha,
            imm: 0,
            then_bb: hb1,
            else_bb: hb2,
        };
        let mut inner_vals = Vec::new();
        for k in 1..=14u64 {
            let v = f_hole.new_val(Ty::I64);
            f_hole.blocks[hb1.index()].insts.push(Inst::IntBinImm {
                dst: v,
                ty: Ty::I64,
                op: IntBinOp::Xor,
                lhs: hb,
                imm: k * 17,
            });
            inner_vals.push(v);
        }
        let mut inner_acc = inner_vals[0];
        for &v in &inner_vals[1..] {
            let nxt = f_hole.new_val(Ty::I64);
            f_hole.blocks[hb1.index()].insts.push(Inst::IntBin {
                dst: nxt,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: inner_acc,
                rhs: v,
            });
            inner_acc = nxt;
        }
        f_hole.blocks[hb1.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, inner_acc)]);

        let mut outer_acc = outer_vals[0];
        for &v in &outer_vals[1..] {
            let nxt = f_hole.new_val(Ty::I64);
            f_hole.blocks[hb2.index()].insts.push(Inst::IntBin {
                dst: nxt,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: outer_acc,
                rhs: v,
            });
            outer_acc = nxt;
        }
        f_hole.blocks[hb2.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, outer_acc)]);

        // 1. Verify ZERO callee-saved pushes & ZERO spills on `_w68_hot_fast_path`!
        let mut mf = crate::isel::select_fn(&f).expect("select_fn hot_fast_path");
        allocate(&mut mf).expect("allocate hot_fast_path");
        crate::peep_a64::run(&mut mf);
        assert_eq!(
            mf.saved_gpr_mask, 0,
            "hot values NOT live across sibling cold Call must stay in caller-saved x0..x14 with 0 callee-saved pushes!"
        );
        assert_eq!(mf.local_bytes, 0, "hot_fast_path must have 0 spill bytes!");
        let hot_spills: usize = mf
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, MInst::StrSpill { .. } | MInst::LdrSpill { .. }))
            .count();
        assert_eq!(hot_spills, 0, "hot_fast_path must have 0 StrSpill/LdrSpill!");

        // 2. Verify ZERO spills on `_w68_hole_sharing` (28 values across disjoint arms sharing registers via holes!).
        let mut mf_hole = crate::isel::select_fn(&f_hole).expect("select_fn hole_sharing");
        allocate(&mut mf_hole).expect("allocate hole_sharing");
        crate::peep_a64::run(&mut mf_hole);
        assert_eq!(mf_hole.local_bytes, 0, "hole_sharing must reuse regs in lifetime holes with 0 spill bytes!");
        let hole_spills: usize = mf_hole
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, MInst::StrSpill { .. } | MInst::LdrSpill { .. }))
            .count();
        assert_eq!(hole_spills, 0, "hole_sharing must have 0 StrSpill/LdrSpill!");

        // 3. Compile & execute BOTH functions live on Apple Silicon MAP_JIT and verify bit-exact outputs!
        let nf_cold = crate::emit_a64::compile_fn(&f_cold).expect("compile cold");
        let nf_hot = crate::emit_a64::compile_fn(&f).expect("compile hot");
        let nf_hole = crate::emit_a64::compile_fn(&f_hole).expect("compile hole");
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 3, blocks: 8 }).expect("ModuleBuf");
        for _ in 0..3 {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        m.names = vec!["_w68_cold_helper".into(), "_w68_hot_fast_path".into(), "_w68_hole_sharing".into()];
        m.native_fns = vec![Some(nf_cold), Some(nf_hot), Some(nf_hole)];
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage");

        let h_hot = sym_hash("_w68_hot_fast_path");
        for (av, bv) in [(5i64, 19i64), (0, 100), (-3, 42), (-99, -7)] {
            let want = if av < 0 {
                av.wrapping_mul(11).wrapping_add(bv)
            } else {
                let mut cur = av as u64;
                let mut sum = bv as u64;
                for k in 1..=12u64 {
                    cur = if k % 2 == 0 { cur ^ (k * 7) } else { cur.wrapping_add(k * 7) };
                    sum = sum.wrapping_add(cur);
                }
                sum as i64
            };
            assert_eq!(jit.call_i64(h_hot, av, bv).unwrap(), want, "hot_fast_path mismatch for ({av}, {bv})");
        }

        let h_hole = sym_hash("_w68_hole_sharing");
        for (av, bv) in [(0i64, 77i64), (11, 29)] {
            let want: i64 = if av == 0 {
                (1..=14u64).fold(0u64, |acc, k| acc.wrapping_add((bv as u64) ^ (k * 17))) as i64
            } else {
                (1..=14u64).fold(0u64, |acc, k| {
                    let base = if k % 2 == 0 { av as u64 } else { bv as u64 };
                    acc.wrapping_add(base.wrapping_add(k * 13))
                }) as i64
            };
            assert_eq!(jit.call_i64(h_hole, av, bv).unwrap(), want, "hole_sharing mismatch for ({av}, {bv})");
        }
    }

    #[test]
    fn cold_only_call_crossing_intervals_never_dirty_callee_saved_pairs_live_jit() {
        use crate::ir::{AbiReg, CallInfo, CallTarget, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty};
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, ModuleBuf};
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{OP_RET, TY_I8};
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        // fn 0: cold helper `cold_helper(x) -> x * 5 + 3`
        let mut f_cold = SsaFn::new(0, "_w69_cold_slow".into());
        let cb0 = f_cold.new_block();
        let cx = f_cold.new_val(Ty::I64);
        let cm = f_cold.new_val(Ty::I64);
        let cr = f_cold.new_val(Ty::I64);
        f_cold.params = vec![(AbiReg::Gpr(0), Ty::I64, cx)];
        f_cold.blocks[cb0.index()].insts = vec![
            Inst::Param { dst: cx, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::IntBinImm { dst: cm, ty: Ty::I64, op: IntBinOp::Mul, lhs: cx, imm: 5 },
            Inst::IntBinImm { dst: cr, ty: Ty::I64, op: IntBinOp::Add, lhs: cm, imm: 3 },
        ];
        f_cold.blocks[cb0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cr)]);

        // fn 1: hot fast path (zero calls, 10 ALU ops) vs cold slow path (`is_cold = true`, 6 cold-only
        // values live across a cold `Call` to fn 0!).
        // Hot prologue MUST push 0 callee-saved pairs (`saved_gpr_mask == 0`) and spill ONLY inside the cold block!
        let mut f = SsaFn::new(1, "_w69_cold_no_callee_push".into());
        let b_entry = f.new_block();
        let b_hot = f.new_block();
        let b_cold = f.new_block();
        f.blocks[b_cold.index()].is_cold = true;

        let a = f.new_val(Ty::I64);
        let b = f.new_val(Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, a), (AbiReg::Gpr(1), Ty::I64, b)];
        f.blocks[b_entry.index()].insts = vec![
            Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        f.blocks[b_entry.index()].term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::SLt,
            lhs: a,
            imm: 0,
            then_bb: b_cold,
            else_bb: b_hot,
        };

        // Hot fast path: pure caller-saved computation.
        let mut hcur = a;
        let mut hsum = b;
        for k in 1..=8u64 {
            let t = f.new_val(Ty::I64);
            let s = f.new_val(Ty::I64);
            f.blocks[b_hot.index()].insts.push(Inst::IntBinImm {
                dst: t,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: hcur,
                imm: k * 3,
            });
            f.blocks[b_hot.index()].insts.push(Inst::IntBin {
                dst: s,
                ty: Ty::I64,
                op: IntBinOp::Xor,
                lhs: hsum,
                rhs: t,
            });
            hcur = t;
            hsum = s;
        }
        f.blocks[b_hot.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, hsum)]);

        // Cold slow path: compute 6 cold-only values BEFORE calling `cold_helper`, then combine ALL 6 AFTER!
        let mut cold_vals = Vec::new();
        for k in 1..=6u64 {
            let v = f.new_val(Ty::I64);
            f.blocks[b_cold.index()].insts.push(Inst::IntBinImm {
                dst: v,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: if k % 2 == 0 { b } else { a },
                imm: k * 11,
            });
            cold_vals.push(v);
        }
        let call_ret = f.new_val(Ty::I64);
        f.blocks[b_cold.index()].insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(0),
            args: vec![(AbiReg::Gpr(0), Ty::I64, a)],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, call_ret)],
            lpad: None,
            lpad_catch: false,
        })));
        let mut csum = call_ret;
        for &v in &cold_vals {
            let nxt = f.new_val(Ty::I64);
            f.blocks[b_cold.index()].insts.push(Inst::IntBin {
                dst: nxt,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: csum,
                rhs: v,
            });
            csum = nxt;
        }
        f.blocks[b_cold.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, csum)]);

        let mut mf = crate::isel::select_fn(&f).expect("select_fn");
        allocate(&mut mf).expect("allocate");
        crate::peep_a64::run(&mut mf);
        assert_eq!(
            mf.saved_gpr_mask, 0,
            "cold-only call-crossing vregs MUST NOT dirty callee-saved pairs in the hot prologue!"
        );
        let hot_spills: usize = mf
            .blocks
            .iter()
            .filter(|blk| !blk.is_cold)
            .flat_map(|blk| &blk.insts)
            .filter(|i| matches!(i, MInst::StrSpill { .. } | MInst::LdrSpill { .. }))
            .count();
        assert_eq!(hot_spills, 0, "hot fast path must have 0 spills!");

        let nf_cold = crate::emit_a64::compile_fn(&f_cold).expect("compile cold");
        let nf = crate::emit_a64::compile_fn(&f).expect("compile main");
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 64, funcs: 2, blocks: 8 }).expect("ModuleBuf");
        for _ in 0..2 {
            let fid = m.declare_func();
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            fb.op(OP_RET, TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        m.names = vec!["_w69_cold_slow".into(), "_w69_cold_no_callee_push".into()];
        m.native_fns = vec![Some(nf_cold), Some(nf)];
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JitImage");

        let h = sym_hash("_w69_cold_no_callee_push");
        for (av, bv) in [(5i64, 19i64), (0, 100), (-3, 42), (-99, -7)] {
            let want = if av < 0 {
                let mut sum = av.wrapping_mul(5).wrapping_add(3);
                for k in 1..=6i64 {
                    let base = if k % 2 == 0 { bv } else { av };
                    sum = sum.wrapping_add(base.wrapping_add(k * 11));
                }
                sum
            } else {
                let mut cur = av;
                let mut sum = bv;
                for k in 1..=8i64 {
                    cur = cur.wrapping_add(k * 3);
                    sum ^= cur;
                }
                sum
            };
            assert_eq!(jit.call_i64(h, av, bv).unwrap(), want, "mismatch for ({av}, {bv})");
        }
    }

    #[test]
    fn w70_global_param_addr_remat_and_hole_aware_spill_reuse() {
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![MBlock { insts: Vec::new(), succs: Vec::new(), loop_depth: 0, is_cold: false }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: true,
            uses_fp: true,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        let mut addrs = Vec::new();
        for k in 0..14u32 {
            let v = mf.new_vreg(RegClass::Gpr);
            mf.blocks[0].insts.push(MInst::GlobalAddr { dst: v, kind: GlobalKind::Rodata(k * 16) });
            addrs.push(v);
        }
        for k in 0..4u32 {
            let v = mf.new_vreg(RegClass::Gpr);
            mf.blocks[0].insts.push(MInst::ParamAddr { dst: v, off: k * 8 });
            addrs.push(v);
        }
        mf.blocks[0].insts.push(MInst::Call {
            target: MCallTarget::Direct(1),
            arg_gpr_mask: 0,
            arg_fpr_mask: 0,
            ret_gpr_mask: 1,
            ret_fpr_mask: 0,
            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
            lpad: None,
            lpad_catch: false,
        });
        let mut acc = mf.new_vreg(RegClass::Gpr);
        mf.blocks[0].insts.push(MInst::Mov { dst: acc, src: VReg::phys(0), class: RegClass::Gpr });
        for &a in &addrs {
            let nxt = mf.new_vreg(RegClass::Gpr);
            mf.blocks[0].insts.push(MInst::AluShift {
                dst: nxt,
                is64: true,
                op: AluOp::Eor,
                lhs: acc,
                rhs: a,
                shift: ShiftKind::Lsl,
                amt: 0,
            });
            acc = nxt;
        }
        mf.blocks[0].insts.push(MInst::Mov { dst: VReg::phys(0), src: acc, class: RegClass::Gpr });
        mf.blocks[0].insts.push(MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 });

        allocate(&mut mf).expect("allocate");
        assert_eq!(mf.local_bytes, 0, "GlobalAddr/ParamAddr remat must allocate 0 stack spill bytes!");
        let spills = mf.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, MInst::StrSpill { .. } | MInst::LdrSpill { .. }))
            .count();
        assert_eq!(spills, 0, "GlobalAddr/ParamAddr remat must emit 0 StrSpill/LdrSpill instructions!");
    }

    #[test]
    fn wave78_scratch_first_caller_gprs_and_indexed_mov_coalescing() {
        // Unhinted temp `v_tmp` starts BEFORE hinted return value `v_ret` (`hint = x0`).
        // With scratch-first `CALLER_GPRS`, `v_tmp` takes `x9` instead of stealing `x0`, and `MInst::Mov`
        // coalesces `v_copy <- v_ret` directly into `x0` -> ZERO Movs emitted!
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![MBlock { insts: Vec::new(), succs: Vec::new(), loop_depth: 0, is_cold: false }],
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
        let v_arg0 = mf.new_vreg(RegClass::Gpr);
        let v_tmp = mf.new_vreg(RegClass::Gpr);
        let v_ret = mf.new_vreg(RegClass::Gpr);
        let v_copy = mf.new_vreg(RegClass::Gpr);
        mf.set_hint(v_arg0, 0);
        mf.set_hint(v_copy, 0);

        mf.blocks[0].insts = vec![
            MInst::ParCopy(vec![CopyMove { dst: v_arg0, src: VReg::phys(0), class: RegClass::Gpr }]),
            MInst::AddSubImm { dst: v_tmp, is64: true, is_sub: false, lhs: v_arg0, imm12: 7, shift12: false },
            MInst::AddSubImm { dst: v_ret, is64: true, is_sub: false, lhs: v_tmp, imm12: 3, shift12: false },
            MInst::Mov { dst: v_copy, src: v_ret, class: RegClass::Gpr },
            MInst::ParCopy(vec![CopyMove { dst: VReg::phys(0), src: v_copy, class: RegClass::Gpr }]),
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ];

        allocate(&mut mf).expect("allocate");
        let movs = mf.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, MInst::Mov { dst, src, .. } if dst != src))
            .count();
        assert_eq!(movs, 0, "scratch-first CALLER_GPRS + Mov coalescing must emit 0 non-identity Movs: {:?}", mf.blocks[0].insts);
    }

    #[test]
    fn wave83_call_crossing_dead_hint_coalesces_callee_saved_reg() {
        // Two call-crossing vregs with conflicting dead caller-saved hints (`x0` from Param vs `x1` from Call2 arg)
        // MUST ignore their unusable caller-saved hints and coalesce into ONE callee-saved register (`x19`)!
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![MBlock { insts: Vec::new(), succs: Vec::new(), loop_depth: 0, is_cold: false }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        let v_a = mf.new_vreg(RegClass::Gpr);
        let v_b = mf.new_vreg(RegClass::Gpr);
        mf.set_hint(v_a, 0); // dead caller-saved hint x0 (crosses call 1)
        mf.set_hint(v_b, 1); // dead caller-saved hint x1 (crosses call 2)

        mf.blocks[0].insts = vec![
            MInst::Mov { dst: v_a, src: VReg::phys(0), class: RegClass::Gpr },
            MInst::Call {
                target: MCallTarget::Direct(1),
                arg_gpr_mask: 0,
                arg_fpr_mask: 0,
                ret_gpr_mask: 1,
                ret_fpr_mask: 0,
                clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                lpad: None,
                lpad_catch: false,
            },
            MInst::Mov { dst: v_b, src: v_a, class: RegClass::Gpr },
            MInst::Call {
                target: MCallTarget::Direct(2),
                arg_gpr_mask: 0,
                arg_fpr_mask: 0,
                ret_gpr_mask: 1,
                ret_fpr_mask: 0,
                clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                lpad: None,
                lpad_catch: false,
            },
            MInst::Mov { dst: VReg::phys(1), src: v_b, class: RegClass::Gpr },
            MInst::Call {
                target: MCallTarget::Direct(3),
                arg_gpr_mask: 2,
                arg_fpr_mask: 0,
                ret_gpr_mask: 1,
                ret_fpr_mask: 0,
                clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                lpad: None,
                lpad_catch: false,
            },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ];

        allocate(&mut mf).expect("allocate");
        // Only ONE callee-saved register pair `(x19, x20)` (mask `0b11`) should be needed, and zero `mov x20, x19`!
        let callee_to_callee_mov = mf.blocks[0].insts.iter().any(|i| {
            matches!(i, MInst::Mov { dst, src, class: RegClass::Gpr }
                if dst.is_phys() && src.is_phys() && dst != src && dst.phys_num() >= 19 && src.phys_num() >= 19)
        });
        assert!(
            !callee_to_callee_mov,
            "call-crossing vregs with dead caller-saved hints must coalesce into ONE callee-saved reg (no mov x20, x19): {:?}",
            mf.blocks[0].insts
        );
    }

    #[test]
    fn wave84_multi_use_zero_never_trapped_in_callee_saved_reg() {
        // Reproduces `#2110` §1 `intern_ty`: `v_zero = MovImm(0)` used in BOTH a Phi `ParCopy` AND a later `CSel`
        // across a call MUST stay uncoalesced so linear-scan rematerializes it to `xzr` instead of trapping `0`
        // in a callee-saved register like `x23`!
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![
                MBlock { insts: Vec::new(), succs: vec![1], loop_depth: 0, is_cold: false },
                MBlock { insts: Vec::new(), succs: Vec::new(), loop_depth: 0, is_cold: false },
            ],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        let v_zero = mf.new_vreg(RegClass::Gpr);
        let v_phi = mf.new_vreg(RegClass::Gpr);
        let v_res = mf.new_vreg(RegClass::Gpr);
        let v_sel = mf.new_vreg(RegClass::Gpr);
        let v_sum = mf.new_vreg(RegClass::Gpr);

        mf.blocks[0].insts = vec![
            MInst::MovImm { dst: v_zero, is64: true, val: 0 },
            MInst::ParCopy(vec![CopyMove { dst: v_phi, src: v_zero, class: RegClass::Gpr }]),
            MInst::Jump(1),
        ];
        mf.blocks[1].insts = vec![
            MInst::Call {
                target: MCallTarget::Direct(1),
                arg_gpr_mask: 0,
                arg_fpr_mask: 0,
                ret_gpr_mask: 1,
                ret_fpr_mask: 0,
                clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                lpad: None,
                lpad_catch: false,
            },
            MInst::Mov { dst: v_res, src: VReg::phys(0), class: RegClass::Gpr },
            MInst::CmpImm { is64: true, is_cmn: false, lhs: v_res, imm12: 0 },
            MInst::CSel {
                dst: v_sel,
                is64: true,
                op: crate::isel::CsOp::Csel,
                cond: crate::isel::Cond::Eq,
                tval: v_zero,
                fval: v_res,
            },
            MInst::AluShift {
                dst: v_sum,
                is64: true,
                op: AluOp::Add,
                lhs: v_phi,
                rhs: v_sel,
                shift: ShiftKind::Lsl,
                amt: 0,
            },
            MInst::Mov { dst: VReg::phys(0), src: v_sum, class: RegClass::Gpr },
            MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
        ];

        allocate(&mut mf).expect("allocate");
        // Only `v_phi` crosses the call (1 callee-saved reg `x19` -> pair mask `0b11`); `v_zero` MUST be rematerialized
        // (not assigned a second callee-saved reg like `x20`/`x23`)!
        let zero_in_callee_saved_count = mf.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, MInst::MovImm { dst, val: 0, .. } if dst.is_phys() && dst.phys_num() >= 19))
            .count();
        assert_eq!(
            zero_in_callee_saved_count, 1,
            "only v_phi (not v_zero itself!) should initialize a callee-saved reg to 0: {:?}",
            mf.blocks
        );
    }

    #[test]
    fn wave85_high_use_table_ptr_beats_low_use_outer_vals_for_callee_saved_reg() {
        // Reproduces `#2126` §1 `intern_ty`: 11 call-crossing GPRs compete for 10 callee-saved GPRs (`x19..x28`),
        // where 10 are 1-use outer values and 1 (`v_table`) is read 12x across the function -> `v_table` MUST stay
        // in a callee-saved register (0 spills of `v_table`, spilling only a 1-use value)!
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![MBlock { insts: Vec::new(), succs: Vec::new(), loop_depth: 0, is_cold: false }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        let mut outers = Vec::new();
        for i in 0..10u32 {
            let v = mf.new_vreg(RegClass::Gpr);
            outers.push(v);
            mf.blocks[0].insts.push(MInst::LdrImm {
                dst: v,
                size: MemSize::U64,
                base: VReg::phys(0),
                off: (i as i32) * 8,
            });
        }
        let v_table = mf.new_vreg(RegClass::Gpr);
        mf.blocks[0].insts.push(MInst::LdrImm {
            dst: v_table,
            size: MemSize::U64,
            base: VReg::phys(0),
            off: 80,
        });
        mf.blocks[0].insts.push(MInst::Call {
            target: MCallTarget::Direct(1),
            arg_gpr_mask: 0,
            arg_fpr_mask: 0,
            ret_gpr_mask: 1,
            ret_fpr_mask: 0,
            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
            lpad: None,
            lpad_catch: false,
        });
        let mut acc = mf.new_vreg(RegClass::Gpr);
        mf.blocks[0].insts.push(MInst::Mov { dst: acc, src: VReg::phys(0), class: RegClass::Gpr });
        // Read `v_table` 12 times!
        for k in 0..12i32 {
            let tmp = mf.new_vreg(RegClass::Gpr);
            let nxt = mf.new_vreg(RegClass::Gpr);
            mf.blocks[0].insts.push(MInst::LdrImm {
                dst: tmp,
                size: MemSize::U64,
                base: v_table,
                off: k * 8,
            });
            mf.blocks[0].insts.push(MInst::AluShift {
                dst: nxt,
                is64: true,
                op: AluOp::Add,
                lhs: acc,
                rhs: tmp,
                shift: ShiftKind::Lsl,
                amt: 0,
            });
            acc = nxt;
        }
        // Read each of the 10 outer values ONCE.
        for &ov in &outers {
            let nxt = mf.new_vreg(RegClass::Gpr);
            mf.blocks[0].insts.push(MInst::AluShift {
                dst: nxt,
                is64: true,
                op: AluOp::Add,
                lhs: acc,
                rhs: ov,
                shift: ShiftKind::Lsl,
                amt: 0,
            });
            acc = nxt;
        }
        mf.blocks[0].insts.push(MInst::Mov { dst: VReg::phys(0), src: acc, class: RegClass::Gpr });
        mf.blocks[0].insts.push(MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 });

        allocate(&mut mf).expect("allocate");
        let reloads = mf.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, MInst::LdrSpill { .. }))
            .count();
        assert_eq!(
            reloads, 1,
            "12-use v_table must evict a 1-use outer value (total 1 LdrSpill, NOT 12 reloads!): {reloads}"
        );
    }

    #[test]
    fn wave90_loop_invariant_2word_movimm_kept_and_lookahead_call_arg_coalesce() {
        // 1. A 2-word `MovImm` (`0x1234_5678`, requires `movz+movk`) defined at depth 0 and used inside a loop
        //    must beat 10 depth-0 outer call-crossing values and STAY in a callee-saved register instead of
        //    rematerializing `movz+movk` on every loop iteration!
        let new_mf = || MFunc {
            func_id: 0,
            blocks: vec![MBlock { insts: Vec::new(), succs: Vec::new(), loop_depth: 0, is_cold: false }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        // 1a. A 2-word `MovImm` (`0x1234_5678`, requires `movz+movk`) defined at depth 0 and used inside a loop
        //     keeps a free callee-saved register when 9 real call-crossing values (`8 outers + v_cnt`) leave 1 reg
        //     free (ZERO remat inside loop `bb1` AND ZERO stack spills!), while 1b verifies that when all 10
        //     callee-saved regs hold real values, the constant NEVER evicts a real variable to stack (`0` spills)!
        let build_loop_const_fn = |n_outers: u32| {
            let mut mf = new_mf();
            let mut outers = Vec::new();
            for i in 0..n_outers {
                let v = mf.new_vreg(RegClass::Gpr);
                outers.push(v);
                mf.blocks[0].insts.push(MInst::LdrImm {
                    dst: v,
                    size: MemSize::U64,
                    base: VReg::phys(0),
                    off: (i as i32) * 8,
                });
            }
            let v_const = mf.new_vreg(RegClass::Gpr);
            mf.blocks[0].insts.push(MInst::MovImm { dst: v_const, is64: true, val: 0x1234_5678 });
            let v_cnt = mf.new_vreg(RegClass::Gpr);
            mf.blocks[0].insts.push(MInst::Mov { dst: v_cnt, src: VReg::phys(1), class: RegClass::Gpr });
            mf.blocks[0].insts.push(MInst::Jump(1));
            mf.blocks[0].succs = vec![1];

            let v_res = mf.new_vreg(RegClass::Gpr);
            let v_mix = mf.new_vreg(RegClass::Gpr);
            let v_dec = mf.new_vreg(RegClass::Gpr);
            mf.blocks.push(MBlock {
                insts: vec![
                    MInst::Call {
                        target: MCallTarget::Direct(1),
                        arg_gpr_mask: 0,
                        arg_fpr_mask: 0,
                        ret_gpr_mask: 1,
                        ret_fpr_mask: 0,
                        clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                        clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    MInst::Mov { dst: v_res, src: VReg::phys(0), class: RegClass::Gpr },
                    MInst::AluShift {
                        dst: v_mix,
                        is64: true,
                        op: AluOp::Eor,
                        lhs: v_res,
                        rhs: v_const,
                        shift: ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::AddSubImm { dst: v_dec, is64: true, is_sub: true, lhs: v_cnt, imm12: 1, shift12: false },
                    MInst::ParCopy(vec![CopyMove { dst: v_cnt, src: v_dec, class: RegClass::Gpr }]),
                    MInst::Cbz { reg: v_cnt, is64: true, nonzero: true, target: 1 },
                    MInst::Jump(2),
                ],
                succs: vec![1, 2],
                loop_depth: 1,
                is_cold: false,
            });

            let mut exit_insts = Vec::new();
            let mut acc = v_mix;
            for &ov in &outers {
                let n = mf.new_vreg(RegClass::Gpr);
                exit_insts.push(MInst::AluShift {
                    dst: n,
                    is64: true,
                    op: AluOp::Add,
                    lhs: acc,
                    rhs: ov,
                    shift: ShiftKind::Lsl,
                    amt: 0,
                });
                acc = n;
            }
            exit_insts.push(MInst::Mov { dst: VReg::phys(0), src: acc, class: RegClass::Gpr });
            exit_insts.push(MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 });
            mf.blocks.push(MBlock { insts: exit_insts, succs: vec![], loop_depth: 0, is_cold: false });
            mf
        };

        let mut mf_free = build_loop_const_fn(8);
        allocate(&mut mf_free).expect("allocate");
        assert!(
            !mf_free.blocks[1].insts.iter().any(|i| matches!(i, MInst::MovImm { val: 0x1234_5678, .. })),
            "2-word loop-invariant MovImm must claim free callee-saved reg instead of rematting in bb1: {:?}",
            mf_free.blocks[1].insts
        );
        assert!(
            !mf_free.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, MInst::LdrSpill { .. } | MInst::StrSpill { .. })),
            "9 real vars + 1 loop const must fit in 10 callee-saved regs with ZERO spills"
        );

        let mut mf_full = build_loop_const_fn(9);
        allocate(&mut mf_full).expect("allocate");
        assert!(
            !mf_full.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i, MInst::LdrSpill { .. } | MInst::StrSpill { .. })),
            "Wave 91: loop-used MovImm must NEVER evict any of the 10 real call-crossing vars to stack!"
        );

        // 2. Look-ahead hint avoidance: when 7 non-arg scratch regs (`x9..x14, x8`) are occupied and an 8th
        //    unhinted temp overlaps an upcoming `Call`-arg vreg hinted for `x7`, the unhinted temp skips `x7`
        //    so the `Call`-arg vreg lands directly in `x7` with ZERO `mov x7, ...`!
        let mut mf2 = new_mf();
        let base = mf2.new_vreg(RegClass::Gpr);
        mf2.blocks[0].insts.push(MInst::Mov { dst: base, src: VReg::phys(19), class: RegClass::Gpr });
        let mut temps = Vec::new();
        for i in 0..8i32 {
            let t = mf2.new_vreg(RegClass::Gpr);
            temps.push(t);
            mf2.blocks[0].insts.push(MInst::LdrImm { dst: t, size: MemSize::U64, base, off: i * 8 });
        }
        let arg7 = mf2.new_vreg(RegClass::Gpr);
        mf2.set_hint(arg7, 7);
        mf2.blocks[0].insts.push(MInst::AddSubImm { dst: arg7, is64: true, is_sub: false, lhs: temps[0], imm12: 1, shift12: false });
        // Use all 8 unhinted temps to keep them live past `arg7`'s def (and before the call).
        let mut sum = temps[0];
        for &t in &temps[1..] {
            let s = mf2.new_vreg(RegClass::Gpr);
            mf2.blocks[0].insts.push(MInst::AluShift {
                dst: s,
                is64: true,
                op: AluOp::Add,
                lhs: sum,
                rhs: t,
                shift: ShiftKind::Lsl,
                amt: 0,
            });
            sum = s;
        }
        mf2.set_hint(sum, 0);
        mf2.blocks[0].insts.push(MInst::ParCopy(vec![
            CopyMove { dst: VReg::phys(0), src: sum, class: RegClass::Gpr },
            CopyMove { dst: VReg::phys(7), src: arg7, class: RegClass::Gpr },
        ]));
        mf2.blocks[0].insts.push(MInst::Call {
            target: MCallTarget::Direct(1),
            arg_gpr_mask: (1 << 0) | (1 << 7),
            arg_fpr_mask: 0,
            ret_gpr_mask: 1,
            ret_fpr_mask: 0,
            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
            lpad: None,
            lpad_catch: false,
        });
        mf2.blocks[0].insts.push(MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 });
        allocate(&mut mf2).expect("allocate");
        assert!(
            mf2.blocks[0].insts.iter().any(|i| matches!(i, MInst::AddSubImm { dst, imm12: 1, .. } if *dst == VReg::phys(7))),
            "look-ahead hint avoidance must keep x7 free so Call-arg AddSubImm emits directly into x7: {:?}",
            mf2.blocks[0].insts
        );
    }

    #[test]
    fn wave92_one_word_loop_const_does_not_dirty_fresh_callee_saved_pair() {
        // Wave 92: a 1-word `MovImm(42)` used across a loop `Call` MUST remat instead of dirtying
        // a brand-new callee-saved register pair (`stp`/`ldp` `sp_mem` in prologue/epilogue)!
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![
                MBlock { insts: Vec::new(), succs: vec![1], loop_depth: 0, is_cold: false },
                MBlock { insts: Vec::new(), succs: vec![1, 2], loop_depth: 1, is_cold: false },
                MBlock { insts: Vec::new(), succs: vec![], loop_depth: 0, is_cold: false },
            ],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            local_bytes: 0,
            frame_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_calls: true,
            uses_fp: false,
            has_fp_lr: true,
            frameless: false,
        };
        let c1 = mf.new_vreg(RegClass::Gpr);
        mf.blocks[0].insts.push(MInst::MovImm { dst: c1, is64: true, val: 42 });
        mf.blocks[0].insts.push(MInst::Jump(1));

        // Loop body calls an external function passing `c1` in `x0` and checks return value `x0`.
        mf.blocks[1].insts.push(MInst::Mov { dst: VReg::phys(0), src: c1, class: RegClass::Gpr });
        mf.blocks[1].insts.push(MInst::Call {
            target: MCallTarget::Direct(1),
            arg_gpr_mask: 1,
            arg_fpr_mask: 0,
            ret_gpr_mask: 1,
            ret_fpr_mask: 0,
            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
            lpad: None,
            lpad_catch: false,
        });
        mf.blocks[1].insts.push(MInst::Cbz { reg: VReg::phys(0), is64: true, nonzero: true, target: 1 });
        mf.blocks[1].insts.push(MInst::Jump(2));

        mf.blocks[2].insts.push(MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 });

        allocate(&mut mf).expect("allocate");
        assert_eq!(
            mf.saved_gpr_mask, 0,
            "1-word loop MovImm(42) must NOT dirty a fresh callee-saved pair (saved_gpr_mask={:#x})",
            mf.saved_gpr_mask
        );
    }

    #[test]
    fn wave94_cold_only_read_remat_defined_in_entry_never_steals_callee_saved_reg() {
        // Wave 94: a `SlotAddr`/`GlobalAddr` defined in entry block `b0` (`!is_cold`) but ONLY read in a cold
        // slow-path / landing-pad block `b1` (`is_cold = true`) across a call MUST rematerialize (`saved_gpr_mask == 0`)!
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![
                MBlock { insts: Vec::new(), succs: vec![1, 2], loop_depth: 0, is_cold: false },
                MBlock { insts: Vec::new(), succs: vec![], loop_depth: 0, is_cold: true },
                MBlock { insts: Vec::new(), succs: vec![], loop_depth: 0, is_cold: false },
            ],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: vec![(16, 8, false)],
            slot_offs: vec![0],
            out_args: 0,
            local_bytes: 16,
            frame_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_calls: true,
            uses_fp: false,
            has_fp_lr: true,
            frameless: false,
        };
        let p_slot = mf.new_vreg(RegClass::Gpr);
        let p_glob = mf.new_vreg(RegClass::Gpr);
        mf.blocks[0].insts.push(MInst::SlotAddr { dst: p_slot, slot: crate::ir::SlotId(0), off: 0 });
        mf.blocks[0].insts.push(MInst::GlobalAddr { dst: p_glob, kind: crate::ir::GlobalKind::Rodata(0) });
        mf.blocks[0].insts.push(MInst::Call {
            target: MCallTarget::Direct(1),
            arg_gpr_mask: 0,
            arg_fpr_mask: 0,
            ret_gpr_mask: 1,
            ret_fpr_mask: 0,
            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
            lpad: None,
            lpad_catch: false,
        });
        mf.blocks[0].insts.push(MInst::Cbz { reg: VReg::phys(0), is64: true, nonzero: false, target: 2 });
        mf.blocks[0].insts.push(MInst::Jump(1));

        // Cold block reads `p_slot` and `p_glob` ONLY on the slow path!
        mf.blocks[1].insts.push(MInst::Mov { dst: VReg::phys(0), src: p_slot, class: RegClass::Gpr });
        mf.blocks[1].insts.push(MInst::Mov { dst: VReg::phys(1), src: p_glob, class: RegClass::Gpr });
        mf.blocks[1].insts.push(MInst::Call {
            target: MCallTarget::Direct(2),
            arg_gpr_mask: 0b11,
            arg_fpr_mask: 0,
            ret_gpr_mask: 0,
            ret_fpr_mask: 0,
            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
            lpad: None,
            lpad_catch: false,
        });
        mf.blocks[1].insts.push(MInst::Trap);

        mf.blocks[2].insts.push(MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 });

        allocate(&mut mf).expect("allocate");
        assert_eq!(
            mf.saved_gpr_mask, 0,
            "entry-defined SlotAddr/GlobalAddr read ONLY in cold slow path must remat with 0 callee-saved regs (mask={:#x})",
            mf.saved_gpr_mask
        );
    }

    #[test]
    fn wave96_remat_slotaddr_folds_directly_into_ldr_slot_and_pairs_ldp_v128() {
        // Exact `lower_expr` 64B stack-to-arena copy shape: `p_slot = SlotAddr(slot 0)` crosses a `Call`,
        // forcing `Loc::Remat(RematDef::SlotAddr)`, then 4× `LdrImm(V128, p_slot, 0..48)` + 4× `StrImm(V128, dst, 0..48)`.
        // Must fold directly into `LdrSlot(V128)` (ZERO `SlotAddr`/`mov x16, sp`!) and pair into 2× `LdpImm(V128, [sp])`!
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![crate::isel::MBlock { insts: vec![], succs: vec![], loop_depth: 0, is_cold: false }],
            vreg_class: vec![],
            vreg_hint: vec![],
            slots: vec![(64, 16, false)],
            slot_offs: vec![0],
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 64,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        let p_slot = mf.new_vreg(RegClass::Gpr);
        let dst_ptr = mf.new_vreg(RegClass::Gpr);
        mf.blocks[0].insts.push(MInst::SlotAddr { dst: p_slot, slot: crate::ir::SlotId(0), off: 0 });
        mf.blocks[0].insts.push(MInst::Mov { dst: VReg::phys(0), src: p_slot, class: RegClass::Gpr });
        mf.blocks[0].insts.push(MInst::Call {
            target: MCallTarget::Direct(1),
            arg_gpr_mask: 1,
            arg_fpr_mask: 0,
            ret_gpr_mask: 1,
            ret_fpr_mask: 0,
            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
            lpad: None,
            lpad_catch: false,
        });
        mf.blocks[0].insts.push(MInst::Mov { dst: dst_ptr, src: VReg::phys(0), class: RegClass::Gpr });
        let mut qregs = Vec::new();
        for k in 0..4i32 {
            let q = mf.new_vreg(RegClass::Vec);
            qregs.push(q);
            mf.blocks[0].insts.push(MInst::LdrImm { dst: q, size: MemSize::V128, base: p_slot, off: k * 16 });
        }
        for (k, &q) in qregs.iter().enumerate() {
            mf.blocks[0].insts.push(MInst::StrImm { src: q, size: MemSize::V128, base: dst_ptr, off: (k as i32) * 16 });
        }
        mf.blocks[0].insts.push(MInst::Mov { dst: VReg::phys(0), src: dst_ptr, class: RegClass::Gpr });
        mf.blocks[0].insts.push(MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 });

        allocate(&mut mf).expect("allocate");
        crate::peep_a64::run(&mut mf);
        let ins = &mf.blocks[0].insts;
        let post_call_idx = ins.iter().position(|i| matches!(i, MInst::Call { .. })).unwrap() + 1;
        let post_call = &ins[post_call_idx..];
        assert!(
            !post_call.iter().any(|i| matches!(i, MInst::SlotAddr { .. })),
            "remat SlotAddr loads must emit ZERO post-call SlotAddr (`mov x16, sp`): {post_call:?}"
        );
        assert_eq!(
            post_call.iter().filter(|i| matches!(i, MInst::LdpImm { size: MemSize::V128, base, .. } if *base == VReg::phys(31))).count(),
            2,
            "4x LdrSlot(V128) must pair into 2x `ldp q, [sp]` matching Stock LLVM: {post_call:?}"
        );
    }

    /// `loop { next = f + 8; f(); f = next }`, where the landing pad of the call returns `next`: without arguments, no copy
    /// stands before the call.
    #[test]
    fn a_definition_does_not_sink_below_a_call_whose_landing_pad_reads_it() {
        for lpad in [None, Some(2)] {
            let mut mf = MFunc {
                func_id: 0,
                blocks: Vec::new(),
                vreg_class: Vec::new(),
                vreg_hint: Vec::new(),
                slots: Vec::new(),
                slot_offs: Vec::new(),
                out_args: 0,
                has_calls: true,
                uses_fp: false,
                frame_bytes: 0,
                local_bytes: 0,
                saved_gpr_mask: 0,
                saved_fpr_mask: 0,
                has_fp_lr: true,
                frameless: false,
            };
            let [callee, next] = [0; 2].map(|_| mf.new_vreg(RegClass::Gpr));
            let copy = |dst, src| MInst::ParCopy(vec![CopyMove { dst, src, class: RegClass::Gpr }]);
            let call = MInst::Call {
                target: MCallTarget::Indirect(callee),
                arg_gpr_mask: 0,
                arg_fpr_mask: 0,
                ret_gpr_mask: 0,
                ret_fpr_mask: 0,
                clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                lpad,
                lpad_catch: false,
            };
            let step = MInst::AddSubImm { dst: next, is64: true, is_sub: false, lhs: callee, imm12: 8, shift12: false };
            let blocks = [
                (vec![copy(callee, VReg::phys(0)), MInst::Jump(1)], vec![1], 0),
                (vec![step, call, MInst::Jump(3)], vec![3, 2], 1),
                (vec![copy(VReg::phys(0), next), MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 }], vec![], 0),
                (vec![copy(callee, next), MInst::Jump(1)], vec![1], 1),
            ];
            mf.blocks = blocks.map(|(insts, succs, loop_depth)| MBlock { insts, succs, loop_depth, is_cold: false }).into();
            let (_, live_out) = compute_liveness(&mf, 2, 1);
            sink_backedge_phi_defs(&mut mf, 2, 1, &live_out);
            let first = matches!(mf.blocks[1].insts[0], MInst::AddSubImm { .. });
            assert_eq!(first, lpad.is_some(), "{:?}", mf.blocks[1].insts);
        }
    }

    /// Wave 101 (`#2387` §2 Bomb #1A): Cold-call caller-save splitting + zero-prologue fast-path shrink-wrap!
    /// 1. Hot fast path (`Vec::push` shape) with a cold `grow` call keeps all live values in caller-saved regs
    ///    (`saved_gpr_mask == 0`), wraps the cold call in `StrSpill`/`LdrSpill` (paired to `stp`/`ldp`), AND
    ///    shrink-wraps the entire prologue into `bb_cold` so entry word 0 has ZERO frame setup!
    /// 2. Live JIT executes BOTH the fast path (0 prologue!) and slow path (calls `_strlen` + restores caller-saved
    ///    regs bit-exact!).
    /// 3. `lpad` soundness: a vreg in `live_in[lpad]` STILL gets callee-saved `x19` (never caller-saved!), while
    ///    a sibling vreg live ONLY on the normal post-call path stays in a caller-saved register!
    #[test]
    fn wave101_cold_call_caller_save_splitting_zero_prologue_vec_push_live_jit() {
        use concorde_codegen::ir::Caps;
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::patch::sym_hash;
        use concorde_gpu::MetalContext;

        // 1. `w101_push_like(ptr_str: x0, a: x1, b: x2)`:
        //    if a == 0 { bb_cold: _ = _strlen(ptr_str); a = 7; b bb_hot }
        //    bb_hot: return a + b + (ptr_str as usize & 0xFF)
        let mut mf = MFunc {
            func_id: 0,
            blocks: Vec::new(),
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        let v_ptr = mf.new_vreg(RegClass::Gpr);
        let v_a = mf.new_vreg(RegClass::Gpr);
        let v_b = mf.new_vreg(RegClass::Gpr);
        let v_len = mf.new_vreg(RegClass::Gpr);
        let v_sum = mf.new_vreg(RegClass::Gpr);
        let v_res = mf.new_vreg(RegClass::Gpr);
        mf.blocks = vec![
            // bb0: copy params; cbz v_a, bb2 (cold)
            MBlock {
                insts: vec![
                    MInst::Mov { dst: v_ptr, src: VReg::phys(0), class: RegClass::Gpr },
                    MInst::Mov { dst: v_a, src: VReg::phys(1), class: RegClass::Gpr },
                    MInst::Mov { dst: v_b, src: VReg::phys(2), class: RegClass::Gpr },
                    MInst::Cbz { reg: v_a, is64: true, nonzero: false, target: 2 },
                ],
                succs: vec![1, 2],
                loop_depth: 0,
                is_cold: false,
            },
            // bb1 (hot fast return): return v_a + v_b + *(u8*)v_ptr
            MBlock {
                insts: vec![
                    MInst::LdrImm { dst: v_len, size: MemSize::U8, base: v_ptr, off: 0 },
                    MInst::AluShift {
                        dst: v_sum,
                        is64: true,
                        op: crate::isel::AluOp::Add,
                        lhs: v_a,
                        rhs: v_b,
                        shift: crate::isel::ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::AluShift {
                        dst: v_res,
                        is64: true,
                        op: crate::isel::AluOp::Add,
                        lhs: v_sum,
                        rhs: v_len,
                        shift: crate::isel::ShiftKind::Lsl,
                        amt: 0,
                    },
                    MInst::Mov { dst: VReg::phys(0), src: v_res, class: RegClass::Gpr },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: false,
            },
            // bb2 (cold grow slow path): call _strlen(v_ptr); v_a = ret; b bb1
            MBlock {
                insts: vec![
                    MInst::Mov { dst: VReg::phys(0), src: v_ptr, class: RegClass::Gpr },
                    MInst::Call {
                        target: MCallTarget::Ext(0),
                        arg_gpr_mask: 1,
                        arg_fpr_mask: 0,
                        ret_gpr_mask: 1,
                        ret_fpr_mask: 0,
                        clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                        clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                        lpad: None,
                        lpad_catch: false,
                    },
                    MInst::Mov { dst: v_a, src: VReg::phys(0), class: RegClass::Gpr },
                    MInst::Jump(1),
                ],
                succs: vec![1],
                loop_depth: 0,
                is_cold: true,
            },
        ];

        allocate(&mut mf).expect("allocate");
        assert_eq!(
            mf.saved_gpr_mask, 0,
            "cold-call caller-save splitting must keep ALL hot values in caller-saved regs (saved_gpr_mask={:#x})!",
            mf.saved_gpr_mask
        );
        crate::peep_a64::run(&mut mf);
        let nf = crate::emit_a64::emit_mfunc(&mf).expect("emit");
        // Entry word 0 MUST NOT be a prologue `stp x29, x30` (`0xA9BF_7BFD` / `0xA9BD_...`)!
        assert_ne!(
            nf.words[0] & 0xFFC0_7FFF,
            0xA980_7BFD,
            "zero-prologue fast-path shrink-wrap must defer prologue to bb_cold: {:08x?}",
            nf.words
        );

        // Live JIT execution of BOTH fast path and cold `_strlen` slow path!
        let ctx = MetalContext::host_only();
        let mut m = concorde_codegen::ir::ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 1, blocks: 1 }).unwrap();
        m.n_funcs = 1;
        let _ = m.import("_strlen");
        m.native_fns = vec![Some(nf)];
        m.names = vec!["_w101_push_like".into()];
        let jit = JitImage::load(&m, JitConfig::default()).expect("JitImage::load");
        let f_ptr: extern "C" fn(*const u8, usize, usize) -> usize =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_w101_push_like")).unwrap() as *const ()) };
        // Fast path (a = 10 != 0): 10 + 30 + b'A'(65) = 105
        assert_eq!(f_ptr(c"ABCDE".as_ptr().cast(), 10, 30), 105);
        // Slow path (a = 0 -> _strlen("ABCDE") = 5): 5 + 30 + b'A'(65) = 100 (proves v_ptr & v_b survived cold call!)
        assert_eq!(f_ptr(c"ABCDE".as_ptr().cast(), 0, 30), 100);

        // 2. Landing-pad soundness: `v_lp` live in `live_in[lpad]` MUST be callee-saved (`saved_gpr_mask != 0`)!
        let mut mf_lp = MFunc {
            func_id: 1,
            blocks: Vec::new(),
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        let v_lp = mf_lp.new_vreg(RegClass::Gpr);
        mf_lp.blocks = vec![
            MBlock {
                insts: vec![
                    MInst::Mov { dst: v_lp, src: VReg::phys(1), class: RegClass::Gpr },
                    MInst::Cbz { reg: VReg::phys(0), is64: true, nonzero: false, target: 2 },
                    MInst::AddSubImm { dst: VReg::phys(0), is64: true, is_sub: false, lhs: v_lp, imm12: 1, shift12: false },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![2],
                loop_depth: 0,
                is_cold: false,
            },
            MBlock {
                insts: vec![
                    MInst::Mov { dst: VReg::phys(0), src: v_lp, class: RegClass::Gpr },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![],
                loop_depth: 0,
                is_cold: true,
            },
            MBlock {
                insts: vec![
                    MInst::Call {
                        target: MCallTarget::Ext(0),
                        arg_gpr_mask: 0,
                        arg_fpr_mask: 0,
                        ret_gpr_mask: 0,
                        ret_fpr_mask: 0,
                        clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
                        clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
                        lpad: Some(1),
                        lpad_catch: true,
                    },
                    MInst::Mov { dst: VReg::phys(0), src: v_lp, class: RegClass::Gpr },
                    MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 },
                ],
                succs: vec![1],
                loop_depth: 0,
                is_cold: true,
            },
        ];
        allocate(&mut mf_lp).expect("allocate lpad");
        assert_ne!(
            mf_lp.saved_gpr_mask, 0,
            "vreg live in cold call's landing pad MUST stay in callee-saved x19..x28 for libunwind soundness!"
        );
    }

    /// Wave 105 (`#2441` `intern_predicate` `0x100028804..0x100028814`): when a spilled base pointer `v_ptr`
    /// is loaded into `SCRATCH_GPR[0]` (`x16`) and the instruction's spilled destination `v_dst` is rewritten,
    /// `w_preserve_t0` MUST route `v_dst` through `SCRATCH_GPR[1]` (`x17`) instead of clobbering `x16`, so
    /// `peep_a64`'s `gpr_spill` cache keeps `v_ptr` live in `x16` and deletes the immediate reload!
    #[test]
    fn wave105_spilled_dst_preserves_t0_cached_spill_base() {
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![MBlock { insts: Vec::new(), succs: Vec::new(), loop_depth: 0, is_cold: false }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        // Occupy all 10 callee-saved GPRs across a call so extra values spill cleanly.
        let mut pinned = Vec::new();
        for i in 0..10 {
            let v = mf.new_vreg(RegClass::Gpr);
            pinned.push(v);
            mf.blocks[0].insts.push(MInst::LdrImm {
                dst: v,
                size: MemSize::U64,
                base: VReg::phys(0),
                off: i * 8,
            });
        }
        let v_ptr = mf.new_vreg(RegClass::Gpr);
        mf.blocks[0].insts.push(MInst::LdrImm { dst: v_ptr, size: MemSize::U64, base: VReg::phys(1), off: 0 });
        let v_dst = mf.new_vreg(RegClass::Gpr);
        let v_f2 = mf.new_vreg(RegClass::Gpr);
        // Force a call right after defining `pinned` + `v_ptr` so `v_ptr` spills.
        mf.blocks[0].insts.push(MInst::Call {
            target: MCallTarget::Direct(1),
            arg_gpr_mask: 0,
            arg_fpr_mask: 0,
            ret_gpr_mask: 1,
            ret_fpr_mask: 0,
            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
            lpad: None,
            lpad_catch: false,
        });
        // Two consecutive loads from spilled `v_ptr`: first writes spilled `v_dst` (must use x17, preserving x16!),
        // second reads `v_ptr` again (must reuse cached x16 after `peep_a64::run` with ZERO 2nd `LdrSpill` of `v_ptr`!).
        mf.blocks[0].insts.push(MInst::LdrImm { dst: v_dst, size: MemSize::U64, base: v_ptr, off: 0 });
        mf.blocks[0].insts.push(MInst::LdrImm { dst: v_f2, size: MemSize::U64, base: v_ptr, off: 16 });
        // Second call so `v_dst` MUST spill (all 10 callee-saved regs are still live across it!).
        mf.blocks[0].insts.push(MInst::Call {
            target: MCallTarget::Direct(2),
            arg_gpr_mask: 0,
            arg_fpr_mask: 0,
            ret_gpr_mask: 1,
            ret_fpr_mask: 0,
            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
            lpad: None,
            lpad_catch: false,
        });
        let mut acc = v_dst;
        for &p in &pinned {
            let nxt = mf.new_vreg(RegClass::Gpr);
            mf.blocks[0].insts.push(MInst::AluShift {
                dst: nxt,
                is64: true,
                op: AluOp::Add,
                lhs: acc,
                rhs: p,
                shift: ShiftKind::Lsl,
                amt: 0,
            });
            acc = nxt;
        }
        let final_v = mf.new_vreg(RegClass::Gpr);
        mf.blocks[0].insts.push(MInst::AluShift {
            dst: final_v,
            is64: true,
            op: AluOp::Add,
            lhs: acc,
            rhs: v_f2,
            shift: ShiftKind::Lsl,
            amt: 0,
        });
        mf.blocks[0].insts.push(MInst::Mov { dst: VReg::phys(0), src: final_v, class: RegClass::Gpr });
        mf.blocks[0].insts.push(MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 });

        allocate(&mut mf).expect("allocate");
        // Find the `LdrImm { off: 0 }` and `LdrImm { off: 16 }` between the two calls:
        let call1 = mf.blocks[0].insts.iter().position(|i| matches!(i, MInst::Call { .. })).unwrap();
        let call2 = mf.blocks[0].insts[(call1 + 1)..]
            .iter()
            .position(|i| matches!(i, MInst::Call { .. }))
            .unwrap()
            + call1
            + 1;
        // If `v_ptr` and `v_dst` both spilled, `StrSpill` of `v_dst` must use `x17` (not `x16`)!
        let mid_before = &mf.blocks[0].insts[(call1 + 1)..call2];
        if mid_before.iter().any(|i| matches!(i, MInst::LdrSpill { dst, .. } if *dst == VReg::phys(16)))
            && mid_before.iter().any(|i| matches!(i, MInst::StrSpill { .. }))
        {
            assert!(
                mid_before.iter().any(|i| matches!(i, MInst::StrSpill { src, .. } if *src == VReg::phys(17))),
                "spilled dst after spilled src in x16 must write through x17 (`w_preserve_t0`): {:?}",
                mid_before
            );
            crate::peep_a64::run(&mut mf);
            let call1_p = mf.blocks[0].insts.iter().position(|i| matches!(i, MInst::Call { .. })).unwrap();
            let call2_p = mf.blocks[0].insts[(call1_p + 1)..]
                .iter()
                .position(|i| matches!(i, MInst::Call { .. }))
                .unwrap()
                + call1_p
                + 1;
            let ldr_spills_mid = mf.blocks[0].insts[(call1_p + 1)..call2_p]
                .iter()
                .filter(|i| matches!(i, MInst::LdrSpill { .. }))
                .count();
            assert_eq!(
                ldr_spills_mid, 1,
                "peep_a64 must reuse cached x16 for 2nd load from spilled v_ptr (1 LdrSpill, not 2!): {:?}",
                &mf.blocks[0].insts[(call1_p + 1)..call2_p]
            );
        }
    }

    /// Wave 106 (`#2456` §1 — True Rematerialization `RematDef::AddImm` + Greedy Priority Regalloc):
    /// When a derived pointer `v_field = AddSubImm(v_base, +0x40)` overflows the 10 callee-saved GPRs while
    /// `v_base` stays in a callee-saved register `x19..=x28`, post-allocation spill-to-remat promotion converts
    /// `v_field` from `Loc::Spill` to `Loc::Remat(RematDef::AddImm)` — allocating ZERO stack spill slot, emitting
    /// ZERO `StrSpill`/`LdrSpill`, and folding `LdrImm [v_field, #8]` straight into `LdrImm [xBase, #0x48]`!
    #[test]
    fn wave106_addimm_remat_folds_into_ldr_imm_with_zero_spills() {
        let mut mf = MFunc {
            func_id: 0,
            blocks: vec![MBlock { insts: Vec::new(), succs: Vec::new(), loop_depth: 0, is_cold: false }],
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            has_calls: true,
            uses_fp: false,
            frame_bytes: 0,
            local_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        };
        let v_base = mf.new_vreg(RegClass::Gpr);
        mf.blocks[0].insts.push(MInst::Mov { dst: v_base, src: VReg::phys(0), class: RegClass::Gpr });
        // 9 other high-weight call-crossing values so all 10 callee-saved GPRs (`v_base` + 9) are occupied!
        let mut pinned = Vec::new();
        for i in 0..9 {
            let v = mf.new_vreg(RegClass::Gpr);
            pinned.push(v);
            mf.blocks[0].insts.push(MInst::LdrImm {
                dst: v,
                size: MemSize::U64,
                base: v_base,
                off: (i + 1) * 8,
            });
        }
        // Derived field pointer `v_field = v_base + 0x40` (11th call-crossing value -> would spill without `AddImm` remat!).
        let v_field = mf.new_vreg(RegClass::Gpr);
        mf.blocks[0].insts.push(MInst::AddSubImm {
            dst: v_field,
            is64: true,
            is_sub: false,
            lhs: v_base,
            imm12: 0x40,
            shift12: false,
        });
        mf.blocks[0].insts.push(MInst::Call {
            target: MCallTarget::Direct(1),
            arg_gpr_mask: 0,
            arg_fpr_mask: 0,
            ret_gpr_mask: 1,
            ret_fpr_mask: 0,
            clobber_gpr: crate::isel::CALLER_SAVED_GPR_MASK,
            clobber_fpr: crate::isel::CALLER_SAVED_FPR_MASK,
            lpad: None,
            lpad_catch: false,
        });
        // Use `v_base` & all 9 `pinned` multiple times so they strictly out-prioritize 1-use `v_field`.
        let v_loaded = mf.new_vreg(RegClass::Gpr);
        mf.blocks[0].insts.push(MInst::LdrImm { dst: v_loaded, size: MemSize::U64, base: v_field, off: 8 });
        let mut acc = v_loaded;
        for &p in &pinned {
            for _ in 0..2 {
                let nxt = mf.new_vreg(RegClass::Gpr);
                mf.blocks[0].insts.push(MInst::AluShift {
                    dst: nxt,
                    is64: true,
                    op: AluOp::Add,
                    lhs: acc,
                    rhs: p,
                    shift: ShiftKind::Lsl,
                    amt: 0,
                });
                acc = nxt;
            }
        }
        let v_end = mf.new_vreg(RegClass::Gpr);
        mf.blocks[0].insts.push(MInst::AluShift {
            dst: v_end,
            is64: true,
            op: AluOp::Add,
            lhs: acc,
            rhs: v_base,
            shift: ShiftKind::Lsl,
            amt: 0,
        });
        mf.blocks[0].insts.push(MInst::Mov { dst: VReg::phys(0), src: v_end, class: RegClass::Gpr });
        mf.blocks[0].insts.push(MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 0 });

        allocate(&mut mf).expect("allocate");
        assert!(
            !mf.blocks[0].insts.iter().any(|i| matches!(i, MInst::StrSpill { .. } | MInst::LdrSpill { .. })),
            "v_field = v_base + 0x40 must remat with ZERO StrSpill/LdrSpill: {:?}",
            mf.blocks[0].insts
        );
        assert!(
            mf.blocks[0].insts.iter().any(|i| matches!(i, MInst::LdrImm { base, off: 0x48, .. } if base.is_phys() && (19..=28).contains(&base.phys_num()))),
            "LdrImm [v_field, #8] must fold straight into LdrImm [xBase, #0x48]: {:?}",
            mf.blocks[0].insts
        );
    }

    #[test]
    fn wave114_tls_addr_preserves_caller_gprs_and_v128_zero_callee_saves() {
        let mut mf = MFunc {
            func_id: 114,
            blocks: Vec::new(),
            vreg_class: Vec::new(),
            vreg_hint: Vec::new(),
            slots: Vec::new(),
            slot_offs: Vec::new(),
            out_args: 0,
            local_bytes: 0,
            frame_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_calls: true,
            uses_fp: false,
            has_fp_lr: true,
            frameless: false,
        };
        let v_a = mf.new_vreg(RegClass::Gpr);
        let v_b = mf.new_vreg(RegClass::Gpr);
        let v_vec = mf.new_vreg(RegClass::Vec);
        let v_tls = mf.new_vreg(RegClass::Gpr);
        mf.set_hint(v_tls, 0);
        let v_sum = mf.new_vreg(RegClass::Gpr);
        let v_out = mf.new_vreg(RegClass::Gpr);
        mf.blocks.push(MBlock {
            insts: vec![
                MInst::Mov { dst: v_a, src: VReg::phys(2), class: RegClass::Gpr },
                MInst::Mov { dst: v_b, src: VReg::phys(3), class: RegClass::Gpr },
                MInst::VecMovi { dst: v_vec, word: 7 },
                MInst::TlsAddr { dst: v_tls, tlv: 0 },
                MInst::AluShift { dst: v_sum, is64: true, op: AluOp::Add, lhs: v_a, rhs: v_b, shift: ShiftKind::Lsl, amt: 0 },
                MInst::AluShift { dst: v_out, is64: true, op: AluOp::Add, lhs: v_sum, rhs: v_tls, shift: ShiftKind::Lsl, amt: 0 },
                MInst::Mov { dst: VReg::phys(0), src: v_out, class: RegClass::Gpr },
                MInst::Mov { dst: VReg::phys(0), src: v_vec, class: RegClass::Vec },
                MInst::Ret { ret_gpr_mask: 1, ret_fpr_mask: 1 },
            ],
            succs: vec![],
            loop_depth: 0,
            is_cold: false,
        });
        allocate(&mut mf).expect("allocate tls");
        assert_eq!(
            mf.saved_gpr_mask, 0,
            "TlsAddr preserves x2..=x15 -> must use ZERO callee-saved GPRs: {:?}",
            mf.blocks[0].insts
        );
        assert!(
            !mf.blocks[0].insts.iter().any(|i| matches!(i, MInst::StrSpill { .. } | MInst::LdrSpill { .. })),
            "TlsAddr preserves v0..=v31 -> must emit ZERO V128/GPR spills: {:?}",
            mf.blocks[0].insts
        );
        assert!(
            mf.blocks[0].insts.iter().any(|i| matches!(i, MInst::TlsAddr { dst, .. } if *dst == VReg::phys(0))),
            "TlsAddr dst should coalesce directly into x0 (0 trailing mov): {:?}",
            mf.blocks[0].insts
        );
    }
}
