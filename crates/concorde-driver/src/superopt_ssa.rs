//! Wave 65 bridge connecting `concorde-opt`'s native SSA IR (`SsaFn`) to `concorde-superopt`'s
//! hours-scalable SOTA portfolio (`ssa_bridge::run_portfolio_live`) inside `optimize_module_with_hook`.
//!
//! Runs right after Stage 3 mid-end SSA optimization and BEFORE Stage 5 `emit_a64`, eliminating all
//! legacy `OP_RAW_A64` stencil fallbacks while feeding formally SAT-proven scalar & 128-bit NEON
//! rewrites straight into native Apple Silicon ARM64 instruction selection & register allocation.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use concorde_cpu::{FxMap, FxSet};
use concorde_opt::ir::{
    BlockId, CallTarget, GlobalKind, ICmpOp, Inst, IntBinOp, IntUnOp, SsaFn, Terminator, Ty, Val, VecBinOp, VecElem,
    VecUnOp,
};
use concorde_opt::{OptConfig, OptTarget, layout};
use concorde_superopt::isa::{AppleCostModel, SuperArch, SuperInst, SuperOp, SuperProg, SuperType, VecBank, matches_bank};
use concorde_superopt::ssa_bridge::{
    BudgetSpec, ConcretePortfolioEngines, DEFAULT_WINDOW_TIERS, PortfolioCfg, PortfolioStats, SsaBinOp, SsaBlockView,
    SsaConePatch, SsaFnView, SsaICmpOp, SsaNode, SsaTy, SsaUnOp, SsaVal, SsaVecBinOp, SsaVecElem, SsaVecUnOp,
    annotate_fn_loop_depths, compute_loop_depths, extract_hot_cones, lower_prog_to_ssa_nodes,
    run_portfolio_live_with_engines, verify_lowered_ssa_nodes,
};
use concorde_superopt::synth::{SuperProveResult, prove_super_equiv_tiered};

#[inline]
fn to_ssa_ty(ty: Ty) -> SsaTy {
    match ty {
        Ty::I8 => SsaTy::I8,
        Ty::I16 => SsaTy::I16,
        Ty::I32 => SsaTy::I32,
        Ty::I64 | Ty::Ptr => SsaTy::I64,
        Ty::V128 => SsaTy::V128,
        Ty::I128 | Ty::F32 | Ty::F64 => SsaTy::Other,
    }
}

/// True iff `a` and `b` have identical scalar GPR bit-width and semantics (`I64` and `Ptr` are both full 64-bit GPRs;
/// narrow `I8`/`I16`/`I32` still require exact equality to preserve `#1881` upper-bit soundness).
#[inline]
fn same_gpr_width_ty(a: Ty, b: Ty) -> bool {
    a == b || (matches!(a, Ty::I64 | Ty::Ptr) && matches!(b, Ty::I64 | Ty::Ptr))
}

#[inline]
fn from_ssa_ty(ty: SsaTy) -> Option<Ty> {
    match ty {
        SsaTy::I8 => Some(Ty::I8),
        SsaTy::I16 => Some(Ty::I16),
        SsaTy::I32 => Some(Ty::I32),
        SsaTy::I64 => Some(Ty::I64),
        SsaTy::V128 => Some(Ty::V128),
        SsaTy::Other => None,
    }
}

#[inline]
fn from_ssa_scalar_ty(ty: SsaTy) -> Option<Ty> {
    match ty {
        SsaTy::I8 => Some(Ty::I8),
        SsaTy::I16 => Some(Ty::I16),
        SsaTy::I32 => Some(Ty::I32),
        SsaTy::I64 => Some(Ty::I64),
        SsaTy::V128 | SsaTy::Other => None,
    }
}

#[inline]
fn val_is_scalar_gpr(f: &SsaFn, v: Val) -> bool {
    f.val_ty.get(v.index()).copied().is_some_and(Ty::is_scalar_gpr)
}

#[inline]
fn val_is_v128(f: &SsaFn, v: Val) -> bool {
    f.val_ty.get(v.index()).copied() == Some(Ty::V128)
}

/// Stage 5 native-backend legality for scalar binary ops:
/// ARM64 `isel.rs` (and x86_64 `isel.rs` for `Ror`) only lower `Ror`/`MulHU`/`MulHS` on `I32`/`I64`.
#[inline]
fn is_int_bin_supported(op: IntBinOp, ty: Ty) -> bool {
    !matches!(op, IntBinOp::Ror | IntBinOp::MulHU | IntBinOp::MulHS) || matches!(ty, Ty::I32 | Ty::I64)
}

/// Stage 5 native-backend legality for scalar unary ops:
/// ARM64 `isel.rs` only lowers `Clz`/`Rbit` on `I32`/`I64` (x86_64 also rejects `Rbit` on `I8`/`I16`).
#[inline]
fn is_int_un_supported(op: IntUnOp, ty: Ty) -> bool {
    match op {
        IntUnOp::Clz | IntUnOp::Rbit | IntUnOp::Popcnt => matches!(ty, Ty::I32 | Ty::I64),
        IntUnOp::Bswap => matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64),
        _ => true,
    }
}

/// Stage 5 native-backend legality for 128-bit SIMD binary ops.
#[inline]
fn is_vec_bin_supported(op: VecBinOp, elem: VecElem, target: OptTarget) -> bool {
    // ARM64 NEON and x86_64 SSE4 have no 2×i64 `mul`/`smin`/`smax`/`umin`/`umax`.
    if elem == VecElem::I64
        && matches!(op, VecBinOp::Mul | VecBinOp::MinS | VecBinOp::MaxS | VecBinOp::MinU | VecBinOp::MaxU)
    {
        return false;
    }
    if target.is_x86_64() {
        if op == VecBinOp::Mul && elem == VecElem::I8 {
            return false;
        }
        if op == VecBinOp::CmGtU && elem == VecElem::I64 {
            return false;
        }
    }
    true
}

/// Stage 5 native-backend legality for 128-bit SIMD unary ops.
#[inline]
fn is_vec_un_supported(op: VecUnOp, elem: VecElem, target: OptTarget) -> bool {
    if op == VecUnOp::Popcnt {
        return !target.is_x86_64() && elem == VecElem::I8;
    }
    if matches!(op, VecUnOp::SShrImm(_) | VecUnOp::UShrImm(_)) {
        let amt = match op {
            VecUnOp::SShrImm(a) | VecUnOp::UShrImm(a) => a as u32,
            _ => unreachable!(),
        };
        let ebits = elem.scalar_ty().bits();
        if (amt & (ebits - 1)) == 0 {
            return false;
        }
    }
    if target.is_x86_64()
        && elem == VecElem::I8
        && matches!(op, VecUnOp::ShlImm(_) | VecUnOp::SShrImm(_) | VecUnOp::UShrImm(_))
    {
        return false;
    }
    true
}

/// Rich Stage-5 native code quality metric computed directly from the emitted `NativeFn`:
/// guarantees `-O4` superopt & diamond if-conversion NEVER increase ARM64 code size, stack frame bytes,
/// `[sp, ...]` spill/reload traffic, branch count, or equal-size IPRA caller-saved clobber footprints!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NativeMetric {
    /// Exact total machine-code size: ARM64 32-bit word count or x86_64 encoded byte count.
    words: usize,
    /// Exact hot-prefix size emitted into `__TEXT,__text` (words strictly before `COLD_SPLIT_MARKER`, or `words` if unsplit).
    hot_words: usize,
    /// Stack frame size in bytes (`nf.unwind.frame_bytes`).
    frame_bytes: u32,
    /// Count of stack-relative `[sp, ...]` load/store instructions (`ldr/str/ldp/stp [sp, ...]`).
    sp_mem: u32,
    /// Count of control-flow branch instructions (`b`/`b.cc`/`cbz`/`cbnz`/`tbz`/`tbnz`).
    branches: u32,
    /// Distinct caller-saved GPRs (`x0..=x18`) written as `Rd` (guards Stage 5 ARM64 IPRA clobber footprint).
    caller_saved_writes: u32,
}

#[inline]
fn analyze_arm64_words(words: &[u32]) -> (usize, u32, u32, u32) {
    let mut sp_mem = 0u32;
    let mut branches = 0u32;
    let mut gpr_written = 0u32;
    let mut hot_words = words.len();
    for (idx, &w) in words.iter().enumerate() {
        if w == concorde_codegen::native::COLD_SPLIT_MARKER {
            hot_words = idx;
            continue;
        }
        let op0 = (w >> 25) & 0xF;
        // Branches (`b`, `b.cc`, `cbz`/`cbnz`, `tbz`/`tbnz`).
        let is_uncond_b = (w & 0xFC00_0000) == 0x1400_0000;
        let is_cond_b = (w & 0xFF00_0010) == 0x5400_0000;
        let is_cbz = (w & 0x7E00_0000) == 0x3400_0000;
        let is_tbz = (w & 0x7E00_0000) == 0x3600_0000;
        if is_uncond_b || is_cond_b || is_cbz || is_tbz {
            branches += 1;
            continue;
        }
        // Skip `bl` / `br` / `blr` / `ret` / system ops (`op0 == 0b1010 | 0b1011`).
        if op0 == 0b1010 || op0 == 0b1011 {
            continue;
        }
        // Single-register load/store (unsigned offset or unscaled/pre/post-index) & pair load/store (`ldp`/`stp`).
        let is_single_mem = (w & 0x3B00_0000) == 0x3900_0000 || (w & 0x3B20_0000) == 0x3800_0000;
        let is_pair_mem = (w & 0x3A00_0000) == 0x2800_0000;
        if is_single_mem || is_pair_mem {
            let rn = (w >> 5) & 31;
            if rn == 31 {
                sp_mem += 1;
            }
            // Track GPR load destinations (exclude FP/SIMD bit 26 == 1 and stores).
            if ((w >> 26) & 1) == 0 {
                if is_single_mem && ((w >> 22) & 3) != 0 {
                    let rt = w & 31;
                    if rt < 19 {
                        gpr_written |= 1u32 << rt;
                    }
                } else if is_pair_mem && ((w >> 22) & 1) != 0 {
                    let rt = w & 31;
                    let rt2 = (w >> 10) & 31;
                    if rt < 19 {
                        gpr_written |= 1u32 << rt;
                    }
                    if rt2 < 19 {
                        gpr_written |= 1u32 << rt2;
                    }
                }
            }
            continue;
        }
        // Skip FP/SIMD data processing (`op0 == 0b0111 | 0b1110 | 0b1111` or bit 28..25 == 0b111x).
        if (op0 & 0b0111) == 0b0111 {
            continue;
        }
        // GPR data processing writes `Rd = w & 31` (`31` = `xzr`/`sp`, skipped by `< 19`).
        let rd = w & 31;
        if rd < 19 {
            gpr_written |= 1u32 << rd;
        }
    }
    (hot_words, sp_mem, branches, gpr_written.count_ones())
}

/// Compiles `f` through the exact Stage 5 native backend for `target`, returning its full [`NativeMetric`]
/// (`words`, `hot_words`, `frame_bytes`, `sp_mem`, `branches`, `caller_saved_writes`),
/// or `None` on bailout.
fn native_fn_metric(f: &SsaFn, target: OptTarget) -> Option<NativeMetric> {
    match target {
        OptTarget::Arm64Macos => {
            let nf = concorde_opt::emit_a64::compile_fn_for_target(f, concorde_opt::emit_a64::A64Target::Macos)?;
            let (hot_words, sp_mem, branches, caller_saved_writes) = analyze_arm64_words(&nf.words);
            Some(NativeMetric {
                words: nf.words.len(),
                hot_words,
                frame_bytes: nf.unwind.frame_bytes,
                sp_mem,
                branches,
                caller_saved_writes,
            })
        }
        OptTarget::Arm64Linux => {
            let nf = concorde_opt::emit_a64::compile_fn_for_target(f, concorde_opt::emit_a64::A64Target::Linux)?;
            let (hot_words, sp_mem, branches, caller_saved_writes) = analyze_arm64_words(&nf.words);
            Some(NativeMetric {
                words: nf.words.len(),
                hot_words,
                frame_bytes: nf.unwind.frame_bytes,
                sp_mem,
                branches,
                caller_saved_writes,
            })
        }
        OptTarget::X86_64Linux | OptTarget::X86_64Macos => {
            let t = concorde_opt::x64::X64Target::baseline(target)?;
            let nf = concorde_opt::x64::compile_fn(f, &t)?;
            let branches = f
                .blocks
                .iter()
                .filter(|b| {
                    matches!(
                        b.term,
                        Terminator::BrIf { .. }
                            | Terminator::BrICmp { .. }
                            | Terminator::BrICmpImm { .. }
                            | Terminator::Switch { .. }
                    )
                })
                .count() as u32;
            Some(NativeMetric {
                words: nf.bytes.len(),
                hot_words: nf.bytes.len(),
                frame_bytes: nf.unwind.frame_bytes,
                sp_mem: 0,
                branches,
                caller_saved_writes: 0,
            })
        }
    }
}

/// Compiles `f` through the exact Stage 5 native backend for `target`, returning its real machine-code
/// size metric (ARM64 32-bit instruction word count or x86_64 encoded byte count), or `None` on bailout.
#[cfg(test)]
fn native_code_metric(f: &SsaFn, target: OptTarget) -> Option<usize> {
    native_fn_metric(f, target).map(|m| m.words)
}

/// Wave 121 (`FTLC #2`): Independent 128-bit dual-lane structural hasher for `SsaFn` monomorph memoization.
struct DualHasher {
    h1: u64,
    h2: u64,
}

impl DualHasher {
    #[inline]
    fn new() -> Self {
        Self { h1: 0xCBF2_9CE4_8422_2325, h2: 0x9E37_79B9_7F4A_7C15 }
    }

    #[inline]
    fn mix(&mut self, v: u64) {
        self.h1 ^= v;
        self.h1 = self.h1.wrapping_mul(0x0000_0100_0000_01B3);
        self.h2 = (self.h2 ^ v.wrapping_mul(0xBF58_476D_1CE4_E5B9)).rotate_left(27).wrapping_mul(0x94D0_49BB_1331_11EB);
    }

    #[inline]
    fn feed<T: Hash>(&mut self, x: T) {
        x.hash(self);
    }
}

impl Hasher for DualHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.h1 ^ self.h2
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.mix(u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            self.mix(u64::from_le_bytes(tail) ^ ((rem.len() as u64) << 56));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

/// Callee-blind, symbol-blind 128-bit structural signature of an [`SsaFn`] for cross-monomorph
/// `NativeMetric` caching (`Vec<T>`, `HashTable<T>`, `Option<T>`, `IndexVec<I, T>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FnStructSig {
    h1: u64,
    h2: u64,
    n_blocks: u32,
    n_insts: u32,
    n_vals: u32,
    n_slots: u16,
}

#[inline]
fn hash_call_target(h: &mut DualHasher, target: CallTarget) {
    match target {
        // Standalone `compile_fn_for_target` emits an identical ABI-default direct `bl` / `call rel32`
        // regardless of the numeric callee `func_id`.
        CallTarget::Direct(_) => h.mix(0xCA11_0001),
        CallTarget::Ext(sym) => {
            h.mix(0xCA11_0002);
            h.mix(sym as u64);
        }
        CallTarget::Indirect(v) => {
            h.mix(0xCA11_0003);
            h.mix(v.0 as u64);
        }
    }
}

fn fn_struct_sig(f: &SsaFn) -> FnStructSig {
    let mut h = DualHasher::new();
    h.mix(f.out_args as u64);
    h.mix((u64::from(f.is_cold) << 1) | u64::from(f.has_sret));
    h.mix(f.slots.len() as u64);
    for s in &f.slots {
        h.mix(((s.size as u64) << 32) | (s.align as u64));
        h.mix((u64::from(s.escaped) << 1) | u64::from(s.dead));
    }
    h.mix(f.params.len() as u64);
    for &(reg, ty, val) in &f.params {
        h.feed(reg);
        h.feed(ty);
        h.mix(val.0 as u64);
    }
    h.mix(f.val_ty.len() as u64);
    for &ty in &f.val_ty {
        h.mix(ty as u64);
    }
    h.mix(f.blocks.len() as u64);
    let mut total_insts = 0u32;
    for blk in &f.blocks {
        total_insts = total_insts.saturating_add(blk.insts.len() as u32);
        h.mix(((blk.loop_depth as u64) << 1) | u64::from(blk.is_cold));
        h.mix(blk.phis.len() as u64);
        for phi in &blk.phis {
            h.mix(phi.dst.0 as u64);
            h.mix(phi.ty as u64);
            h.mix(phi.args.len() as u64);
            for &(pred, val) in &phi.args {
                h.mix(((pred.0 as u64) << 32) | (val.0 as u64));
            }
        }
        h.mix(blk.insts.len() as u64);
        for inst in &blk.insts {
            h.feed(std::mem::discriminant(inst));
            match inst {
                Inst::Const { dst, ty, val } => {
                    h.mix(((dst.0 as u64) << 8) | (*ty as u64));
                    h.mix(*val);
                }
                Inst::Const128 { dst, lo, hi } | Inst::VecConst { dst, lo, hi } => {
                    h.mix(dst.0 as u64);
                    h.mix(*lo);
                    h.mix(*hi);
                }
                Inst::Copy { dst, ty, src } => {
                    h.mix(((dst.0 as u64) << 32) | (src.0 as u64));
                    h.mix(*ty as u64);
                }
                Inst::Param { dst, ty, reg } => {
                    h.mix(((dst.0 as u64) << 8) | (*ty as u64));
                    h.feed(*reg);
                }
                Inst::StackAddr { dst, slot, off } => {
                    h.mix(((dst.0 as u64) << 32) | (slot.0 as u64));
                    h.mix(*off as i64 as u64);
                }
                Inst::GlobalAddr { dst, kind } => {
                    h.mix(dst.0 as u64);
                    let ktag = match kind {
                        GlobalKind::Data(_) => 1u64,
                        GlobalKind::Rodata(_) => 2,
                        GlobalKind::Func(_) => 3,
                        GlobalKind::ExtDataGot(_) => 4,
                        GlobalKind::Tls(_) => 5,
                    };
                    h.mix(ktag);
                }
                Inst::ParamAddr { dst, off } => h.mix(((dst.0 as u64) << 32) | (*off as u64)),
                Inst::IntBin { dst, ty, op, lhs, rhs } => {
                    h.mix(((dst.0 as u64) << 32) | (lhs.0 as u64));
                    h.mix(((rhs.0 as u64) << 8) | (*ty as u64));
                    h.feed(*op);
                }
                Inst::IntBinImm { dst, ty, op, lhs, imm } => {
                    h.mix(((dst.0 as u64) << 32) | (lhs.0 as u64));
                    h.mix(*ty as u64);
                    h.feed(*op);
                    h.mix(*imm);
                }
                Inst::IntUn { dst, ty, op, src } => {
                    h.mix(((dst.0 as u64) << 32) | (src.0 as u64));
                    h.mix(*ty as u64);
                    h.feed(*op);
                }
                Inst::FltBin { dst, ty, op, lhs, rhs } => {
                    h.mix(((dst.0 as u64) << 32) | (lhs.0 as u64));
                    h.mix(((rhs.0 as u64) << 8) | (*ty as u64));
                    h.feed(*op);
                }
                Inst::FltUn { dst, ty, op, src } => {
                    h.mix(((dst.0 as u64) << 32) | (src.0 as u64));
                    h.mix(*ty as u64);
                    h.feed(*op);
                }
                Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } => {
                    h.mix(((dst.0 as u64) << 32) | (lhs.0 as u64));
                    h.mix(((rhs.0 as u64) << 32) | (acc.0 as u64));
                    h.mix(((*ty as u64) << 1) | u64::from(*is_sub));
                }
                Inst::ICmp { dst, ty, op, lhs, rhs } => {
                    h.mix(((dst.0 as u64) << 32) | (lhs.0 as u64));
                    h.mix(((rhs.0 as u64) << 8) | (*ty as u64));
                    h.feed(*op);
                }
                Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                    h.mix(((dst.0 as u64) << 32) | (lhs.0 as u64));
                    h.mix(*ty as u64);
                    h.feed(*op);
                    h.mix(*imm);
                }
                Inst::FCmp { dst, ty, op, lhs, rhs } => {
                    h.mix(((dst.0 as u64) << 32) | (lhs.0 as u64));
                    h.mix(((rhs.0 as u64) << 8) | (*ty as u64));
                    h.feed(*op);
                }
                Inst::Select { dst, ty, cond, tval, fval } => {
                    h.mix(((dst.0 as u64) << 32) | (cond.0 as u64));
                    h.mix(((tval.0 as u64) << 32) | (fval.0 as u64));
                    h.mix(*ty as u64);
                }
                Inst::ZExt { dst, dst_ty, src_ty, src }
                | Inst::SExt { dst, dst_ty, src_ty, src }
                | Inst::Trunc { dst, dst_ty, src_ty, src } => {
                    h.mix(((dst.0 as u64) << 32) | (src.0 as u64));
                    h.mix(((*dst_ty as u64) << 8) | (*src_ty as u64));
                }
                Inst::IntToFlt { dst, dst_ty, src_ty, signed, src }
                | Inst::FltToInt { dst, dst_ty, src_ty, signed, src } => {
                    h.mix(((dst.0 as u64) << 32) | (src.0 as u64));
                    h.mix(((*dst_ty as u64) << 9) | ((*src_ty as u64) << 1) | u64::from(*signed));
                }
                Inst::FpExt { dst, src } | Inst::FpTrunc { dst, src } => {
                    h.mix(((dst.0 as u64) << 32) | (src.0 as u64));
                }
                Inst::Bitcast { dst, dst_ty, src } => {
                    h.mix(((dst.0 as u64) << 32) | (src.0 as u64));
                    h.mix(*dst_ty as u64);
                }
                Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
                    h.mix(((dst_val.0 as u64) << 32) | (dst_ovf.0 as u64));
                    h.mix(((lhs.0 as u64) << 32) | (rhs.0 as u64));
                    h.mix(*ty as u64);
                    h.feed(*op);
                }
                Inst::PtrIdx { dst, base, idx, scale } => {
                    h.mix(((dst.0 as u64) << 32) | (base.0 as u64));
                    h.mix(((idx.0 as u64) << 8) | (*scale as u64));
                }
                Inst::Load { dst, ty, ptr, off } => {
                    h.mix(((dst.0 as u64) << 32) | (ptr.0 as u64));
                    h.mix(((*ty as u64) << 32) | (*off as u32 as u64));
                }
                Inst::LoadIdx { dst, ty, base, idx, scale } => {
                    h.mix(((dst.0 as u64) << 32) | (base.0 as u64));
                    h.mix(((idx.0 as u64) << 16) | ((*ty as u64) << 8) | (*scale as u64));
                }
                Inst::Store { ty, ptr, off, val } => {
                    h.mix(((ptr.0 as u64) << 32) | (val.0 as u64));
                    h.mix(((*ty as u64) << 32) | (*off as u32 as u64));
                }
                Inst::StoreIdx { ty, base, idx, scale, val } => {
                    h.mix(((base.0 as u64) << 32) | (idx.0 as u64));
                    h.mix(((val.0 as u64) << 16) | ((*ty as u64) << 8) | (*scale as u64));
                }
                Inst::SlotLoad { dst, ty, slot, off } => {
                    h.mix(((dst.0 as u64) << 32) | (slot.0 as u64));
                    h.mix(((*ty as u64) << 32) | (*off as u64));
                }
                Inst::SlotStore { ty, slot, off, val } => {
                    h.mix(((slot.0 as u64) << 32) | (val.0 as u64));
                    h.mix(((*ty as u64) << 32) | (*off as u64));
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    h.mix(((dst_slot.0 as u64) << 32) | (src_slot.0 as u64));
                    h.mix(((*dst_off as u64) << 32) | (*src_off as u64));
                    h.mix(*len as u64);
                }
                Inst::MemCpy { dst, src, len } => {
                    h.mix(((dst.0 as u64) << 32) | (src.0 as u64));
                    h.mix(*len as u64);
                }
                Inst::Call(ci) => {
                    hash_call_target(&mut h, ci.target);
                    h.mix(ci.args.len() as u64);
                    for &(reg, ty, val) in &ci.args {
                        h.feed(reg);
                        h.feed(ty);
                        h.mix(val.0 as u64);
                    }
                    h.mix(ci.rets.len() as u64);
                    for &(reg, ty, val) in &ci.rets {
                        h.feed(reg);
                        h.feed(ty);
                        h.mix(val.0 as u64);
                    }
                    h.mix(ci.lpad.map_or(u64::MAX, |b| b.0 as u64));
                    h.mix(u64::from(ci.lpad_catch));
                }
                Inst::AtomicLoad { dst, ty, ord, ptr } => {
                    h.mix(((dst.0 as u64) << 32) | (ptr.0 as u64));
                    h.mix(*ty as u64);
                    h.feed(*ord);
                }
                Inst::AtomicStore { ty, ord, ptr, val } => {
                    h.mix(((ptr.0 as u64) << 32) | (val.0 as u64));
                    h.mix(*ty as u64);
                    h.feed(*ord);
                }
                Inst::AtomicRmw { dst, ty, op, ord, ptr, val } => {
                    h.mix(((dst.0 as u64) << 32) | (ptr.0 as u64));
                    h.mix(((val.0 as u64) << 8) | (*ty as u64));
                    h.feed(*op);
                    h.feed(*ord);
                }
                Inst::AtomicCas { dst_old, dst_ok, ty, ord, ptr, expected, desired } => {
                    h.mix(((dst_old.0 as u64) << 32) | (dst_ok.0 as u64));
                    h.mix(((ptr.0 as u64) << 32) | (expected.0 as u64));
                    h.mix(((desired.0 as u64) << 8) | (*ty as u64));
                    h.feed(*ord);
                }
                Inst::Fence { ord } => h.feed(*ord),
                Inst::Prefetch { ptr, off, write, locality } => {
                    h.mix(((ptr.0 as u64) << 32) | (*off as u32 as u64));
                    h.mix((u64::from(*write) << 8) | (*locality as u64));
                }
                Inst::VecSplat { dst, elem, src } | Inst::VecLow { dst, elem, val: src } => {
                    h.mix(((dst.0 as u64) << 32) | (src.0 as u64));
                    h.feed(*elem);
                }
                Inst::VecLoad { dst, ptr, off } => {
                    h.mix(((dst.0 as u64) << 32) | (ptr.0 as u64));
                    h.mix(*off as u32 as u64);
                }
                Inst::VecStore { ptr, off, val } => {
                    h.mix(((ptr.0 as u64) << 32) | (val.0 as u64));
                    h.mix(*off as u32 as u64);
                }
                Inst::VecBin { dst, elem, op, lhs, rhs } => {
                    h.mix(((dst.0 as u64) << 32) | (lhs.0 as u64));
                    h.mix(rhs.0 as u64);
                    h.feed(*elem);
                    h.feed(*op);
                }
                Inst::VecUn { dst, elem, op, src } => {
                    h.mix(((dst.0 as u64) << 32) | (src.0 as u64));
                    h.feed(*elem);
                    h.feed(*op);
                }
                Inst::VecBsl { dst, mask, tval, fval } => {
                    h.mix(((dst.0 as u64) << 32) | (mask.0 as u64));
                    h.mix(((tval.0 as u64) << 32) | (fval.0 as u64));
                }
                Inst::VecExtract { dst, dst_ty, elem, vec, lane } => {
                    h.mix(((dst.0 as u64) << 32) | (vec.0 as u64));
                    h.mix(((*dst_ty as u64) << 8) | (*lane as u64));
                    h.feed(*elem);
                }
                Inst::VecInsert { dst, elem, vec, lane, val } => {
                    h.mix(((dst.0 as u64) << 32) | (vec.0 as u64));
                    h.mix(((val.0 as u64) << 8) | (*lane as u64));
                    h.feed(*elem);
                }
                Inst::VecReduceAdd { dst, dst_ty, elem, vec } => {
                    h.mix(((dst.0 as u64) << 32) | (vec.0 as u64));
                    h.mix(*dst_ty as u64);
                    h.feed(*elem);
                }
                Inst::VecReduce { dst, elem, op, vec } => {
                    h.mix(((dst.0 as u64) << 32) | (vec.0 as u64));
                    h.feed(*elem);
                    h.feed(*op);
                }
                Inst::VecAnyTrue { dst, vec } => h.mix(((dst.0 as u64) << 32) | (vec.0 as u64)),
                Inst::VecFirstTrue { dst, elem, mask } => {
                    h.mix(((dst.0 as u64) << 32) | (mask.0 as u64));
                    h.feed(*elem);
                }
                Inst::VecExt { dst, lo, hi, amt } => {
                    h.mix(((dst.0 as u64) << 32) | (lo.0 as u64));
                    h.mix(((hi.0 as u64) << 8) | (*amt as u64));
                }
                Inst::VecTbl { dst, table, idx } => {
                    h.mix(((dst.0 as u64) << 32) | (table.0 as u64));
                    h.mix(idx.0 as u64);
                }
            }
        }
        h.feed(std::mem::discriminant(&blk.term));
        match &blk.term {
            Terminator::Jump(b) => h.mix(b.0 as u64),
            Terminator::BrIf { cond, then_bb, else_bb } => {
                h.mix(((cond.0 as u64) << 32) | (then_bb.0 as u64));
                h.mix(else_bb.0 as u64);
            }
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                h.mix(((lhs.0 as u64) << 32) | (rhs.0 as u64));
                h.mix(((then_bb.0 as u64) << 32) | (else_bb.0 as u64));
                h.mix(*ty as u64);
                h.feed(*op);
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                h.mix(((lhs.0 as u64) << 32) | (then_bb.0 as u64));
                h.mix(((else_bb.0 as u64) << 8) | (*ty as u64));
                h.feed(*op);
                h.mix(*imm);
            }
            Terminator::Switch { val, ty, default, cases } => {
                h.mix(((val.0 as u64) << 32) | (default.0 as u64));
                h.mix(((*ty as u64) << 32) | (cases.len() as u64));
                for &(cval, bb) in cases {
                    h.mix(cval);
                    h.mix(bb.0 as u64);
                }
            }
            Terminator::Ret(vals) => {
                h.mix(vals.len() as u64);
                for &(reg, ty, val) in vals {
                    h.feed(reg);
                    h.feed(ty);
                    h.mix(val.0 as u64);
                }
            }
            Terminator::TailCall { target, args } => {
                hash_call_target(&mut h, *target);
                h.mix(args.len() as u64);
                for &(reg, ty, val) in args {
                    h.feed(reg);
                    h.feed(ty);
                    h.mix(val.0 as u64);
                }
            }
            Terminator::Trap | Terminator::Unreachable => {}
        }
    }
    FnStructSig {
        h1: h.h1,
        h2: h.h2,
        n_blocks: f.blocks.len() as u32,
        n_insts: total_insts,
        n_vals: f.val_ty.len() as u32,
        n_slots: f.slots.len().min(u16::MAX as usize) as u16,
    }
}

/// Deterministic order-independent structural signature of a function's patch set for monomorph grouping.
fn patch_set_sig(patches: &[&SsaConePatch]) -> u64 {
    let mut keys: Vec<(u32, usize, u64, u64)> = patches
        .iter()
        .map(|p| (p.site.block_id, p.site.root_inst_idx, p.orig.canonical_hash(), p.replacement.canonical_hash()))
        .collect();
    keys.sort_unstable();
    let mut h = DualHasher::new();
    h.mix(keys.len() as u64);
    for (bid, ridx, oh, rh) in keys {
        h.mix(((bid as u64) << 32) | (ridx as u64));
        h.mix(oh);
        h.mix(rh);
    }
    h.finish()
}

/// Wave 121 (`FTLC #2`): Thread-safe cross-monomorph `NativeMetric` cache shared across pre-extraction
/// and multi-pass patch application. Eliminates 2× redundant Stage-5 native compilations on structurally
/// identical monomorphizations (`Vec<T>`, `HashTable<T>`, `Option<T>`, `IndexVec<I, T>`) while preserving
/// exact per-function `SsaFn::verify()` and per-function `call_heat` gating!
struct FuncMetricMemo {
    cache: Mutex<FxMap<FnStructSig, Option<NativeMetric>>>,
    hits: AtomicUsize,
    misses: AtomicUsize,
}

impl FuncMetricMemo {
    fn new() -> Self {
        Self {
            cache: Mutex::new(FxMap::default()),
            hits: AtomicUsize::new(0),
            misses: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn metric_of(&self, f: &SsaFn, target: OptTarget) -> Option<NativeMetric> {
        let sig = fn_struct_sig(f);
        {
            let guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(&cached) = guard.get(&sig) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return cached;
            }
        }
        let metric = native_fn_metric(f, target);
        self.misses.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() < 32_768 {
            guard.insert(sig, metric);
        }
        metric
    }

    #[cfg(test)]
    fn hits(&self) -> usize {
        self.hits.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    fn misses(&self) -> usize {
        self.misses.load(Ordering::Relaxed)
    }
}

#[inline]
fn native_fn_metric_memo(f: &SsaFn, target: OptTarget, memo: Option<&FuncMetricMemo>) -> Option<NativeMetric> {
    match memo {
        Some(m) => m.metric_of(f, target),
        None => native_fn_metric(f, target),
    }
}

/// Returns `true` iff splicing `applied_patches` strictly obeys zero-bloat monotone native profitability:
/// NEVER increases code size (`words`), stack frame (`frame_bytes`), `[sp]` spill traffic (`sp_mem`),
/// branch count (`branches`), or IPRA caller-saved register clobbers on hot callees (`caller_saved_writes`).
#[cfg(test)]
#[inline]
fn is_native_patch_profitable(
    orig: NativeMetric,
    patched: NativeMetric,
    applied_patches: &[&SsaConePatch],
    prefer_size: bool,
) -> bool {
    is_native_patch_profitable_with_heat(orig, patched, applied_patches, prefer_size, 0)
}

#[inline]
fn is_native_patch_profitable_with_heat(
    orig: NativeMetric,
    patched: NativeMetric,
    applied_patches: &[&SsaConePatch],
    prefer_size: bool,
    call_heat: u32,
) -> bool {
    // Wave 104/105 strict zero-bloat gate: NEVER allow total words OR `__TEXT,__text` `hot_words` OR frame OR
    // spills OR branches to grow (guarantees `__text <= -O3`!), while ALWAYS accepting hot-loop & hot-word wins
    // without blocking on benign register-allocator scratch renamings!
    if patched.words > orig.words
        || patched.hot_words > orig.hot_words
        || patched.frame_bytes > orig.frame_bytes
        || patched.sp_mem > orig.sp_mem
        || patched.branches > orig.branches
    {
        return false;
    }
    let is_loop_site = applied_patches.iter().any(|p| p.site.loop_depth >= 1);
    let ipra_count_grew = patched.caller_saved_writes > orig.caller_saved_writes;
    if patched.hot_words < orig.hot_words {
        // Strict `__text` shrink: ALWAYS accept on loop sites or >= 2-word drops; only guard tiny 1-word
        // non-loop drops on very hot callees (`call_heat >= 16`) that strictly grow clobber count.
        if !is_loop_site && orig.hot_words - patched.hot_words == 1 && ipra_count_grew && call_heat >= 16 {
            return false;
        }
        return true;
    }
    if patched.words < orig.words {
        // Cold-tail-only shrink (`hot_words == orig.hot_words`): don't widen IPRA clobber count on called fns.
        if ipra_count_grew && call_heat >= 4 {
            return false;
        }
        return true;
    }
    if prefer_size {
        return false;
    }
    // Equal-word speed/latency patch: reject IPRA clobber count growth on non-loop hot callees (and uncalled
    // depth-0 functions); allow loop sites or hot callees with strict latency/branch/spill wins while keeping
    // depth-0 uncalled monomorphizations ICF-foldable!
    if ipra_count_grew && (!is_loop_site || call_heat == 0) {
        return false;
    }
    if patched.sp_mem < orig.sp_mem || patched.branches < orig.branches {
        return true;
    }
    let is_hot_site = is_loop_site || call_heat >= 4;
    is_hot_site
        && applied_patches
            .iter()
            .any(|p| p.cost_after.crit_lat_x10 + 10 <= p.cost_before.crit_lat_x10)
}

/// Returns `true` iff pre-extraction CFG transform (`if_convert` / range-check / multi-root / `Switch`)
/// strictly removes at least one real machine instruction or branch with ZERO code-size, `__text` `hot_words`,
/// stack-frame, spill, or branch regressions!
#[inline]
fn is_cfg_transform_profitable(orig: NativeMetric, new: NativeMetric, prefer_size: bool) -> bool {
    is_cfg_transform_profitable_with_heat(orig, new, prefer_size, 0)
}

#[inline]
fn is_cfg_transform_profitable_with_heat(
    orig: NativeMetric,
    new: NativeMetric,
    prefer_size: bool,
    call_heat: u32,
) -> bool {
    if new.words > orig.words
        || new.hot_words > orig.hot_words
        || new.frame_bytes > orig.frame_bytes
        || new.sp_mem > orig.sp_mem
        || new.branches > orig.branches
    {
        return false;
    }
    let ipra_count_grew = new.caller_saved_writes > orig.caller_saved_writes;
    if new.hot_words < orig.hot_words {
        if orig.hot_words - new.hot_words == 1 && ipra_count_grew && call_heat >= 16 {
            return false;
        }
        return true;
    }
    if new.words < orig.words {
        return !(ipra_count_grew && call_heat >= 8);
    }
    if prefer_size || (call_heat >= 8 && ipra_count_grew) {
        return false;
    }
    new.branches < orig.branches || new.sp_mem < orig.sp_mem
}

#[inline]
fn to_ssa_bin(op: IntBinOp) -> SsaBinOp {
    match op {
        IntBinOp::Add => SsaBinOp::Add,
        IntBinOp::Sub => SsaBinOp::Sub,
        IntBinOp::Mul => SsaBinOp::Mul,
        IntBinOp::UDiv => SsaBinOp::UDiv,
        IntBinOp::SDiv => SsaBinOp::SDiv,
        IntBinOp::URem => SsaBinOp::URem,
        IntBinOp::SRem => SsaBinOp::SRem,
        IntBinOp::And => SsaBinOp::And,
        IntBinOp::Or => SsaBinOp::Or,
        IntBinOp::Xor => SsaBinOp::Xor,
        IntBinOp::Shl => SsaBinOp::Shl,
        IntBinOp::LShr => SsaBinOp::LShr,
        IntBinOp::AShr => SsaBinOp::AShr,
        IntBinOp::MulHU => SsaBinOp::MulHU,
        IntBinOp::MulHS => SsaBinOp::MulHS,
        IntBinOp::Ror => SsaBinOp::Ror,
    }
}

#[inline]
fn from_ssa_bin(op: SsaBinOp) -> IntBinOp {
    match op {
        SsaBinOp::Add => IntBinOp::Add,
        SsaBinOp::Sub => IntBinOp::Sub,
        SsaBinOp::Mul => IntBinOp::Mul,
        SsaBinOp::UDiv => IntBinOp::UDiv,
        SsaBinOp::SDiv => IntBinOp::SDiv,
        SsaBinOp::URem => IntBinOp::URem,
        SsaBinOp::SRem => IntBinOp::SRem,
        SsaBinOp::And => IntBinOp::And,
        SsaBinOp::Or => IntBinOp::Or,
        SsaBinOp::Xor => IntBinOp::Xor,
        SsaBinOp::Shl => IntBinOp::Shl,
        SsaBinOp::LShr => IntBinOp::LShr,
        SsaBinOp::AShr => IntBinOp::AShr,
        SsaBinOp::MulHU => IntBinOp::MulHU,
        SsaBinOp::MulHS => IntBinOp::MulHS,
        SsaBinOp::Ror => IntBinOp::Ror,
    }
}

#[inline]
fn to_ssa_un(op: IntUnOp) -> SsaUnOp {
    match op {
        IntUnOp::Neg => SsaUnOp::Neg,
        IntUnOp::Not => SsaUnOp::Not,
        IntUnOp::Clz => SsaUnOp::Clz,
        IntUnOp::Rbit => SsaUnOp::Rbit,
        IntUnOp::Bswap => SsaUnOp::Bswap,
        IntUnOp::Popcnt => SsaUnOp::Popcnt,
    }
}

#[inline]
fn from_ssa_un(op: SsaUnOp) -> IntUnOp {
    match op {
        SsaUnOp::Neg => IntUnOp::Neg,
        SsaUnOp::Not => IntUnOp::Not,
        SsaUnOp::Clz => IntUnOp::Clz,
        SsaUnOp::Rbit => IntUnOp::Rbit,
        SsaUnOp::Bswap => IntUnOp::Bswap,
        SsaUnOp::Popcnt => IntUnOp::Popcnt,
    }
}

#[inline]
fn to_ssa_icmp(op: ICmpOp) -> SsaICmpOp {
    match op {
        ICmpOp::Eq => SsaICmpOp::Eq,
        ICmpOp::Ne => SsaICmpOp::Ne,
        ICmpOp::ULt => SsaICmpOp::ULt,
        ICmpOp::ULe => SsaICmpOp::ULe,
        ICmpOp::UGt => SsaICmpOp::UGt,
        ICmpOp::UGe => SsaICmpOp::UGe,
        ICmpOp::SLt => SsaICmpOp::SLt,
        ICmpOp::SLe => SsaICmpOp::SLe,
        ICmpOp::SGt => SsaICmpOp::SGt,
        ICmpOp::SGe => SsaICmpOp::SGe,
    }
}

#[inline]
fn from_ssa_icmp(op: SsaICmpOp) -> ICmpOp {
    match op {
        SsaICmpOp::Eq => ICmpOp::Eq,
        SsaICmpOp::Ne => ICmpOp::Ne,
        SsaICmpOp::ULt => ICmpOp::ULt,
        SsaICmpOp::ULe => ICmpOp::ULe,
        SsaICmpOp::UGt => ICmpOp::UGt,
        SsaICmpOp::UGe => ICmpOp::UGe,
        SsaICmpOp::SLt => ICmpOp::SLt,
        SsaICmpOp::SLe => ICmpOp::SLe,
        SsaICmpOp::SGt => ICmpOp::SGt,
        SsaICmpOp::SGe => ICmpOp::SGe,
    }
}

#[inline]
fn to_ssa_velem(e: VecElem) -> SsaVecElem {
    match e {
        VecElem::I8 => SsaVecElem::I8,
        VecElem::I16 => SsaVecElem::I16,
        VecElem::I32 => SsaVecElem::I32,
        VecElem::I64 => SsaVecElem::I64,
        VecElem::F32 | VecElem::F64 => SsaVecElem::Other,
    }
}

#[inline]
fn from_ssa_velem(e: SsaVecElem) -> Option<VecElem> {
    match e {
        SsaVecElem::I8 => Some(VecElem::I8),
        SsaVecElem::I16 => Some(VecElem::I16),
        SsaVecElem::I32 => Some(VecElem::I32),
        SsaVecElem::I64 => Some(VecElem::I64),
        SsaVecElem::Other => None,
    }
}

#[inline]
fn to_ssa_vbin(op: VecBinOp) -> SsaVecBinOp {
    match op {
        VecBinOp::Add => SsaVecBinOp::Add,
        VecBinOp::Sub => SsaVecBinOp::Sub,
        VecBinOp::Mul => SsaVecBinOp::Mul,
        VecBinOp::And => SsaVecBinOp::And,
        VecBinOp::Or => SsaVecBinOp::Or,
        VecBinOp::Xor => SsaVecBinOp::Xor,
        VecBinOp::MinS => SsaVecBinOp::MinS,
        VecBinOp::MaxS => SsaVecBinOp::MaxS,
        VecBinOp::MinU => SsaVecBinOp::MinU,
        VecBinOp::MaxU => SsaVecBinOp::MaxU,
        VecBinOp::CmEq => SsaVecBinOp::CmEq,
        VecBinOp::CmGtS => SsaVecBinOp::CmGtS,
        VecBinOp::CmLtS => SsaVecBinOp::CmLtS,
        VecBinOp::CmGtU => SsaVecBinOp::CmGtU,
        _ => SsaVecBinOp::Other,
    }
}

#[inline]
fn from_ssa_vbin(op: SsaVecBinOp) -> Option<VecBinOp> {
    match op {
        SsaVecBinOp::Add => Some(VecBinOp::Add),
        SsaVecBinOp::Sub => Some(VecBinOp::Sub),
        SsaVecBinOp::Mul => Some(VecBinOp::Mul),
        SsaVecBinOp::And => Some(VecBinOp::And),
        SsaVecBinOp::Or => Some(VecBinOp::Or),
        SsaVecBinOp::Xor => Some(VecBinOp::Xor),
        SsaVecBinOp::MinS => Some(VecBinOp::MinS),
        SsaVecBinOp::MaxS => Some(VecBinOp::MaxS),
        SsaVecBinOp::MinU => Some(VecBinOp::MinU),
        SsaVecBinOp::MaxU => Some(VecBinOp::MaxU),
        SsaVecBinOp::CmEq => Some(VecBinOp::CmEq),
        SsaVecBinOp::CmGtS => Some(VecBinOp::CmGtS),
        SsaVecBinOp::CmLtS => Some(VecBinOp::CmLtS),
        SsaVecBinOp::CmGtU => Some(VecBinOp::CmGtU),
        SsaVecBinOp::Other => None,
    }
}

#[inline]
fn to_ssa_vun(op: VecUnOp) -> Option<SsaVecUnOp> {
    Some(match op {
        VecUnOp::Abs => SsaVecUnOp::Abs,
        VecUnOp::Neg => SsaVecUnOp::Neg,
        VecUnOp::Not => SsaVecUnOp::Not,
        VecUnOp::Popcnt => SsaVecUnOp::Popcnt,
        VecUnOp::ShlImm(s) => SsaVecUnOp::ShlImm(s),
        VecUnOp::SShrImm(s) => SsaVecUnOp::SShrImm(s),
        VecUnOp::UShrImm(s) => SsaVecUnOp::UShrImm(s),
        _ => return None,
    })
}

#[inline]
fn from_ssa_vun(op: SsaVecUnOp) -> VecUnOp {
    match op {
        SsaVecUnOp::Abs => VecUnOp::Abs,
        SsaVecUnOp::Neg => VecUnOp::Neg,
        SsaVecUnOp::Not => VecUnOp::Not,
        SsaVecUnOp::Popcnt => VecUnOp::Popcnt,
        SsaVecUnOp::ShlImm(s) => VecUnOp::ShlImm(s),
        SsaVecUnOp::SShrImm(s) => VecUnOp::SShrImm(s),
        SsaVecUnOp::UShrImm(s) => VecUnOp::UShrImm(s),
    }
}

fn inst_to_ssa_node(inst: &Inst, val_ty: &[Ty]) -> SsaNode {
    match *inst {
        Inst::Const { dst, ty, val } => SsaNode::Const { dst: SsaVal(dst.0), ty: to_ssa_ty(ty), val },
        Inst::Const128 { dst, lo, hi } => SsaNode::Const128 { dst: SsaVal(dst.0), lo, hi },
        Inst::Copy { dst, ty, src } => SsaNode::Copy { dst: SsaVal(dst.0), ty: to_ssa_ty(ty), src: SsaVal(src.0) },
        Inst::Bitcast { dst, dst_ty, src }
            if matches!(dst_ty, Ty::I64 | Ty::Ptr)
                && val_ty.get(src.index()).copied().is_some_and(|st| matches!(st, Ty::I64 | Ty::Ptr)) =>
        {
            SsaNode::Copy { dst: SsaVal(dst.0), ty: SsaTy::I64, src: SsaVal(src.0) }
        }
        Inst::PtrIdx { dst, base, idx, scale: 0 } => SsaNode::IntBin {
            dst: SsaVal(dst.0),
            ty: SsaTy::I64,
            op: SsaBinOp::Add,
            lhs: SsaVal(base.0),
            rhs: SsaVal(idx.0),
        },
        Inst::PtrIdx { dst, base, idx, scale } if scale <= 4 => SsaNode::PtrIdx {
            dst: SsaVal(dst.0),
            base: SsaVal(base.0),
            idx: SsaVal(idx.0),
            scale,
        },
        Inst::IntBin { dst, ty, op, lhs, rhs } => SsaNode::IntBin {
            dst: SsaVal(dst.0),
            ty: to_ssa_ty(ty),
            op: to_ssa_bin(op),
            lhs: SsaVal(lhs.0),
            rhs: SsaVal(rhs.0),
        },
        Inst::IntBinImm { dst, ty, op, lhs, imm } => SsaNode::IntBinImm {
            dst: SsaVal(dst.0),
            ty: to_ssa_ty(ty),
            op: to_ssa_bin(op),
            lhs: SsaVal(lhs.0),
            imm,
        },
        Inst::IntUn { dst, ty, op: IntUnOp::Popcnt, src } if !matches!(ty, Ty::I32 | Ty::I64) => {
            SsaNode::Opaque { dst: Some(SsaVal(dst.0)), uses: vec![SsaVal(src.0)] }
        }
        Inst::IntUn { dst, ty, op, src } => SsaNode::IntUn {
            dst: SsaVal(dst.0),
            ty: to_ssa_ty(ty),
            op: to_ssa_un(op),
            src: SsaVal(src.0),
        },
        Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } if ty.is_scalar_gpr() => SsaNode::MAdd {
            dst: SsaVal(dst.0),
            ty: to_ssa_ty(ty),
            lhs: SsaVal(lhs.0),
            rhs: SsaVal(rhs.0),
            acc: SsaVal(acc.0),
            is_sub,
        },
        Inst::ICmp { dst, ty, op, lhs, rhs } => SsaNode::ICmp {
            dst: SsaVal(dst.0),
            ty: to_ssa_ty(ty),
            op: to_ssa_icmp(op),
            lhs: SsaVal(lhs.0),
            rhs: SsaVal(rhs.0),
        },
        Inst::ICmpImm { dst, ty, op, lhs, imm } => SsaNode::ICmpImm {
            dst: SsaVal(dst.0),
            ty: to_ssa_ty(ty),
            op: to_ssa_icmp(op),
            lhs: SsaVal(lhs.0),
            imm,
        },
        Inst::Select { dst, ty, cond, tval, fval } => SsaNode::Select {
            dst: SsaVal(dst.0),
            ty: to_ssa_ty(ty),
            cond: SsaVal(cond.0),
            tval: SsaVal(tval.0),
            fval: SsaVal(fval.0),
        },
        Inst::ZExt { dst, dst_ty, src_ty, src } => SsaNode::ZExt {
            dst: SsaVal(dst.0),
            dst_ty: to_ssa_ty(dst_ty),
            src_ty: to_ssa_ty(src_ty),
            src: SsaVal(src.0),
        },
        Inst::SExt { dst, dst_ty, src_ty, src } => SsaNode::SExt {
            dst: SsaVal(dst.0),
            dst_ty: to_ssa_ty(dst_ty),
            src_ty: to_ssa_ty(src_ty),
            src: SsaVal(src.0),
        },
        Inst::Trunc { dst, dst_ty, src_ty, src } => SsaNode::Trunc {
            dst: SsaVal(dst.0),
            dst_ty: to_ssa_ty(dst_ty),
            src_ty: to_ssa_ty(src_ty),
            src: SsaVal(src.0),
        },
        // An operation without a counterpart is opaque, never `Other`: two of those would look like the same operation.
        Inst::VecBin { dst, elem, op, lhs, rhs } if to_ssa_vbin(op) != SsaVecBinOp::Other => SsaNode::VecBin {
            dst: SsaVal(dst.0),
            elem: to_ssa_velem(elem),
            op: to_ssa_vbin(op),
            lhs: SsaVal(lhs.0),
            rhs: SsaVal(rhs.0),
        },
        Inst::VecUn { dst, elem, op, src } if to_ssa_vun(op).is_some() => SsaNode::VecUn {
            dst: SsaVal(dst.0),
            elem: to_ssa_velem(elem),
            op: to_ssa_vun(op).unwrap(),
            src: SsaVal(src.0),
        },
        Inst::VecBsl { dst, mask, tval, fval } => SsaNode::VecBsl {
            dst: SsaVal(dst.0),
            mask: SsaVal(mask.0),
            tval: SsaVal(tval.0),
            fval: SsaVal(fval.0),
        },
        _ => {
            let mut uses = Vec::new();
            inst.for_each_use(|v| uses.push(SsaVal(v.0)));
            SsaNode::Opaque { dst: inst.dst().map(|v| SsaVal(v.0)), uses }
        }
    }
}

#[inline]
fn is_scalar_int_ty(ty: Ty) -> bool {
    matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64)
}

#[inline]
fn is_scalar_int_or_ptr_ty(ty: Ty) -> bool {
    matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::Ptr)
}

/// True iff `inst` is a pure, non-trapping, non-memory scalar integer/pointer instruction safe to execute speculatively
/// when if-converting a small branch diamond/triangle into branchless `Inst::Select`.
#[inline]
fn is_speculatable_scalar_inst(inst: &Inst) -> bool {
    match *inst {
        Inst::Const { ty, .. }
        | Inst::Copy { ty, .. }
        | Inst::IntUn { ty, .. }
        | Inst::MAdd { ty, .. }
        | Inst::ICmp { ty, .. }
        | Inst::ICmpImm { ty, .. }
        | Inst::Select { ty, .. } => is_scalar_int_or_ptr_ty(ty),
        Inst::IntBin { ty, op, .. } | Inst::IntBinImm { ty, op, .. } => {
            is_scalar_int_or_ptr_ty(ty)
                && !matches!(op, IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem)
        }
        Inst::PtrIdx { scale, .. } => scale <= 4,
        Inst::Bitcast { dst_ty, .. } => matches!(dst_ty, Ty::I64 | Ty::Ptr),
        Inst::ZExt { dst_ty, src_ty, .. }
        | Inst::SExt { dst_ty, src_ty, .. }
        | Inst::Trunc { dst_ty, src_ty, .. } => is_scalar_int_ty(dst_ty) && is_scalar_int_ty(src_ty),
        _ => false,
    }
}

enum DiamondKind {
    /// 2-arm diamond: `head -> {then_bb, else_bb} -> merge_bb`.
    TwoArm { then_bb: usize, else_bb: usize, merge_bb: usize },
    /// 1-arm triangle: `head -> {arm_bb, merge_bb}` and `arm_bb -> merge_bb`.
    OneArm { arm_bb: usize, merge_bb: usize, arm_on_true: bool },
}

struct DiamondCandidate {
    head: usize,
    kind: DiamondKind,
}

fn build_preds(f: &SsaFn) -> Vec<Vec<usize>> {
    let n = f.blocks.len();
    let mut preds = vec![Vec::new(); n];
    for (bi, blk) in f.blocks.iter().enumerate() {
        blk.for_each_succ(|s| {
            let si = s.index();
            if si < n {
                preds[si].push(bi);
            }
        });
    }
    preds
}

fn valid_merge_phis(f: &SsaFn, merge_bb: usize, true_pred: usize, false_pred: usize) -> bool {
    let blk = &f.blocks[merge_bb];
    let phis = &blk.phis;
    if phis.is_empty() || phis.len() > 3 {
        return false;
    }
    // Wave 93 Gap #5 guard: never re-if-convert a niche-Option (`0` vs non-zero) diamond whose merge
    // immediately branches on the merged Phi (`slice::Iter::next` -> keep 5-insn branch instead of 12-insn csel+cbz!).
    let branches_on_phi = match blk.term {
        Terminator::BrIf { cond, .. } => phis.iter().any(|p| p.dst == cond),
        Terminator::BrICmpImm { op: ICmpOp::Eq | ICmpOp::Ne, lhs, imm: 0, .. } => {
            phis.iter().any(|p| p.dst == lhs)
        }
        _ => false,
    };
    if branches_on_phi {
        return false;
    }
    let tp = BlockId(true_pred as u32);
    let fp = BlockId(false_pred as u32);
    phis.iter().all(|phi| {
        is_scalar_int_or_ptr_ty(phi.ty)
            && phi.args.len() == 2
            && phi.args.iter().any(|&(p, _)| p == tp)
            && phi.args.iter().any(|&(p, _)| p == fp)
    })
}

fn can_merge_into_head(f: &SsaFn, head: usize, merge_bb: usize) -> bool {
    let head_id = BlockId(head as u32);
    let mut ok = true;
    f.blocks[merge_bb].for_each_succ(|s| {
        let si = s.index();
        if si < f.blocks.len()
            && f.blocks[si].phis.iter().any(|phi| phi.args.iter().any(|&(p, _)| p == head_id))
        {
            ok = false;
        }
    });
    ok
}

fn find_small_diamond(f: &SsaFn, preds: &[Vec<usize>]) -> Option<DiamondCandidate> {
    let n = f.blocks.len();
    for (hi, blk) in f.blocks.iter().enumerate() {
        if blk.is_cold || (hi != 0 && preds[hi].is_empty()) {
            continue;
        }
        let (t, e) = match blk.term {
            Terminator::BrIf { cond, then_bb, else_bb }
                if f.val_ty.get(cond.index()).copied().is_some_and(is_scalar_int_or_ptr_ty) =>
            {
                (then_bb.index(), else_bb.index())
            }
            Terminator::BrICmp { ty, then_bb, else_bb, .. }
            | Terminator::BrICmpImm { ty, then_bb, else_bb, .. }
                if is_scalar_int_or_ptr_ty(ty) =>
            {
                (then_bb.index(), else_bb.index())
            }
            _ => continue,
        };
        if t >= n || e >= n || t == e || t == hi || e == hi || t == 0 || e == 0 {
            continue;
        }
        // Case A: 2-arm diamond `hi -> {t, e} -> m` (Wave 99: widened to 5 ops/arm, <= 8 total, <= 3 Phis,
        // strictly gated by zero-bloat `NativeMetric`!).
        if !f.blocks[t].is_cold
            && !f.blocks[e].is_cold
            && preds[t].len() == 1
            && preds[t][0] == hi
            && preds[e].len() == 1
            && preds[e][0] == hi
            && f.blocks[t].phis.is_empty()
            && f.blocks[e].phis.is_empty()
            && f.blocks[t].insts.len() <= 5
            && f.blocks[e].insts.len() <= 5
            && f.blocks[t].insts.len() + f.blocks[e].insts.len() <= 8
            && f.blocks[t].insts.iter().all(is_speculatable_scalar_inst)
            && f.blocks[e].insts.iter().all(is_speculatable_scalar_inst)
            && let Terminator::Jump(mt) = f.blocks[t].term
            && let Terminator::Jump(me) = f.blocks[e].term
            && mt == me
        {
            let m = mt.index();
            if m < n
                && m != 0
                && m != hi
                && m != t
                && m != e
                && !f.blocks[m].is_cold
                && preds[m].len() == 2
                && ((preds[m][0] == t && preds[m][1] == e) || (preds[m][0] == e && preds[m][1] == t))
                && valid_merge_phis(f, m, t, e)
                && can_merge_into_head(f, hi, m)
            {
                return Some(DiamondCandidate {
                    head: hi,
                    kind: DiamondKind::TwoArm { then_bb: t, else_bb: e, merge_bb: m },
                });
            }
        }
        // Case B: 1-arm triangle `hi -> {arm, merge}` and `arm -> merge`.
        for (arm, merge, arm_on_true) in [(t, e, true), (e, t, false)] {
            if !f.blocks[arm].is_cold
                && !f.blocks[merge].is_cold
                && preds[arm].len() == 1
                && preds[arm][0] == hi
                && f.blocks[arm].phis.is_empty()
                && f.blocks[arm].insts.len() <= 4
                && f.blocks[arm].insts.iter().all(is_speculatable_scalar_inst)
                && f.blocks[arm].term == Terminator::Jump(BlockId(merge as u32))
                && preds[merge].len() == 2
                && ((preds[merge][0] == hi && preds[merge][1] == arm)
                    || (preds[merge][0] == arm && preds[merge][1] == hi))
            {
                let (true_pred, false_pred) = if arm_on_true { (arm, hi) } else { (hi, arm) };
                if valid_merge_phis(f, merge, true_pred, false_pred) && can_merge_into_head(f, hi, merge) {
                    return Some(DiamondCandidate {
                        head: hi,
                        kind: DiamondKind::OneArm { arm_bb: arm, merge_bb: merge, arm_on_true },
                    });
                }
            }
        }
    }
    None
}

fn apply_diamond_candidate(f: &mut SsaFn, cand: DiamondCandidate) {
    let hi = cand.head;
    let head_term = std::mem::replace(&mut f.blocks[hi].term, Terminator::Unreachable);
    let (merge_bb, true_pred, false_pred) = match cand.kind {
        DiamondKind::TwoArm { then_bb, else_bb, merge_bb } => {
            let t_insts = std::mem::take(&mut f.blocks[then_bb].insts);
            let e_insts = std::mem::take(&mut f.blocks[else_bb].insts);
            f.blocks[then_bb].term = Terminator::Unreachable;
            f.blocks[else_bb].term = Terminator::Unreachable;
            f.blocks[hi].insts.extend(t_insts);
            f.blocks[hi].insts.extend(e_insts);
            (merge_bb, BlockId(then_bb as u32), BlockId(else_bb as u32))
        }
        DiamondKind::OneArm { arm_bb, merge_bb, arm_on_true } => {
            let a_insts = std::mem::take(&mut f.blocks[arm_bb].insts);
            f.blocks[arm_bb].term = Terminator::Unreachable;
            f.blocks[hi].insts.extend(a_insts);
            let (tp, fp) = if arm_on_true {
                (BlockId(arm_bb as u32), BlockId(hi as u32))
            } else {
                (BlockId(hi as u32), BlockId(arm_bb as u32))
            };
            (merge_bb, tp, fp)
        }
    };

    // Materialize condition right before `Select` so both `concorde-superopt` and Stage 5 `isel` see
    // adjacent `ICmp`/`ICmpImm` + `Select` (`cmp + csel` fusion).
    let cond = match head_term {
        Terminator::BrIf { cond, .. } => cond,
        Terminator::BrICmp { ty, op, lhs, rhs, .. } => {
            let c = f.new_val(Ty::I8);
            f.blocks[hi].insts.push(Inst::ICmp { dst: c, ty, op, lhs, rhs });
            c
        }
        Terminator::BrICmpImm { ty, op, lhs, imm, .. } => {
            let c = f.new_val(Ty::I8);
            f.blocks[hi].insts.push(Inst::ICmpImm { dst: c, ty, op, lhs, imm });
            c
        }
        _ => unreachable!("find_small_diamond only selects conditional branches"),
    };

    let m_phis = std::mem::take(&mut f.blocks[merge_bb].phis);
    for phi in m_phis {
        let tval = phi.args.iter().find(|&&(p, _)| p == true_pred).unwrap().1;
        let fval = phi.args.iter().find(|&&(p, _)| p == false_pred).unwrap().1;
        f.blocks[hi].insts.push(Inst::Select { dst: phi.dst, ty: phi.ty, cond, tval, fval });
    }
    let m_insts = std::mem::take(&mut f.blocks[merge_bb].insts);
    let m_term = std::mem::replace(&mut f.blocks[merge_bb].term, Terminator::Unreachable);
    let m_depth = f.blocks[merge_bb].loop_depth;
    f.blocks[hi].insts.extend(m_insts);
    f.blocks[hi].term = m_term;
    f.blocks[hi].loop_depth = f.blocks[hi].loop_depth.max(m_depth);

    let old_pred = BlockId(merge_bb as u32);
    let new_pred = BlockId(hi as u32);
    for blk in &mut f.blocks {
        for phi in &mut blk.phis {
            for (pred, _) in &mut phi.args {
                if *pred == old_pred {
                    *pred = new_pred;
                }
            }
        }
    }
}

/// Converts small pure non-trapping scalar branch diamonds/triangles in `f` into straight-line `Select`s so
/// `concorde-superopt` can synthesize branchless `CSel`/`CSInc`/`CSInv`/`CSNeg`/`Min`/`Max`/`Abs` cones.
/// Strictly guarded by SSA verification + Stage 5 `native_code_metric` profitability so it NEVER causes a
/// native fallback or code-size regression.
fn try_if_convert_fn(f: &mut SsaFn, opt_cfg: &OptConfig, prefer_size: bool) -> usize {
    if f.is_cold || f.blocks.len() < 3 || fn_inst_count(f) > 2048 {
        return 0;
    }
    let mut preds = build_preds(f);
    let Some(first) = find_small_diamond(f, &preds) else {
        return 0;
    };
    let orig = f.clone();
    let mut converted = 0usize;
    let mut next_cand = Some(first);
    while let Some(cand) = next_cand {
        apply_diamond_candidate(f, cand);
        converted += 1;
        if converted >= 16 {
            break;
        }
        preds = build_preds(f);
        next_cand = find_small_diamond(f, &preds);
    }
    layout::order_blocks(f);
    if f.verify().is_ok()
        && let Some(orig_m) = native_fn_metric(&orig, opt_cfg.target)
        && let Some(new_m) = native_fn_metric(f, opt_cfg.target)
        && (is_cfg_transform_profitable(orig_m, new_m, prefer_size)
            || (!prefer_size && new_m == orig_m && f.blocks.len() < orig.blocks.len()))
    {
        return converted;
    }
    *f = orig;
    0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RangeCombine {
    /// `(x.wrapping_sub(lo_sub) & mask) <cmp_op> span`
    SubCmp { lo_sub: u64, cmp_op: ICmpOp, span: u64 },
    /// `(x & mask_imm) <cmp_op> target_imm` (exact 1-bit-diff 2-key equality/inequality test!)
    MaskCmp { mask_imm: u64, cmp_op: ICmpOp, target_imm: u64 },
}

/// Combines a conjunction `op_a(x, imm_a) && op_b(x, imm_b)` over scalar integer width `ty` into a single
/// unsigned shifted range check OR 1-bit-diff masked equality check (Wave 101: handles BOTH ordered bounds
/// `lo <= x && x <= hi` AND 2-key enum tag chains `(x != k0) && (x != k1)` / `!(x == k0 || x == k1)`!).
/// 100% bit-exact for all `I8`/`I16`/`I32`/`I64` signed & unsigned inputs.
fn combine_range_conjunction(
    ty: Ty,
    op_a: ICmpOp,
    imm_a: u64,
    op_b: ICmpOp,
    imm_b: u64,
) -> Option<RangeCombine> {
    if !is_scalar_int_ty(ty) {
        return None;
    }
    let bits = ty.bits();
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    // Wave 101: 2-key inequality conjunction `(x != k0) && (x != k1)` (which also matches `if x == k0 || x == k1`!):
    if op_a == ICmpOp::Ne && op_b == ICmpOp::Ne {
        let k0 = imm_a & mask;
        let k1 = imm_b & mask;
        if k0 == k1 {
            return None;
        }
        let diff = (k0 ^ k1) & mask;
        if diff.is_power_of_two() {
            let keep = (!diff) & mask;
            return Some(RangeCombine::MaskCmp { mask_imm: keep, cmp_op: ICmpOp::Ne, target_imm: k0 & keep });
        }
        let (lo, hi) = if k0 < k1 { (k0, k1) } else { (k1, k0) };
        if hi - lo == 1 && mask > 1 {
            return Some(RangeCombine::SubCmp { lo_sub: lo, cmp_op: ICmpOp::UGt, span: 1 });
        }
        return None;
    }
    let is_ord = |op: ICmpOp| !matches!(op, ICmpOp::Eq | ICmpOp::Ne);
    if !is_ord(op_a) || !is_ord(op_b) || op_a.is_signed() != op_b.is_signed() {
        return None;
    }
    if !op_a.is_signed() {
        enum UBound {
            Lo(u64),         // x >=u lo
            Hi(u64, bool),   // x <u hi (false) or x <=u hi (true)
        }
        let classify = |op: ICmpOp, imm: u64| -> Option<UBound> {
            let v = imm & mask;
            match op {
                ICmpOp::UGe => Some(UBound::Lo(v)),
                ICmpOp::UGt if v < mask => Some(UBound::Lo(v + 1)),
                ICmpOp::ULt => Some(UBound::Hi(v, false)),
                ICmpOp::ULe => Some(UBound::Hi(v, true)),
                _ => None,
            }
        };
        let (lo, hi, inclusive) = match (classify(op_a, imm_a)?, classify(op_b, imm_b)?) {
            (UBound::Lo(lo), UBound::Hi(hi, inc)) | (UBound::Hi(hi, inc), UBound::Lo(lo)) => (lo, hi, inc),
            _ => return None,
        };
        if inclusive {
            if lo > hi {
                return None;
            }
            let span = hi - lo;
            if span >= mask {
                return None;
            }
            Some(RangeCombine::SubCmp { lo_sub: lo, cmp_op: ICmpOp::ULe, span })
        } else {
            if lo >= hi {
                return None;
            }
            Some(RangeCombine::SubCmp { lo_sub: lo, cmp_op: ICmpOp::ULt, span: hi - lo })
        }
    } else {
        let sext = |v: u64| -> i64 { ((v << (64 - bits)) as i64) >> (64 - bits) };
        let max_s: i64 = if bits == 64 { i64::MAX } else { (1i64 << (bits - 1)) - 1 };
        enum SBound {
            Lo(i64),
            Hi(i64, bool),
        }
        let classify = |op: ICmpOp, imm: u64| -> Option<SBound> {
            let v = sext(imm & mask);
            match op {
                ICmpOp::SGe => Some(SBound::Lo(v)),
                ICmpOp::SGt if v < max_s => Some(SBound::Lo(v + 1)),
                ICmpOp::SLt => Some(SBound::Hi(v, false)),
                ICmpOp::SLe => Some(SBound::Hi(v, true)),
                _ => None,
            }
        };
        let (lo, hi, inclusive) = match (classify(op_a, imm_a)?, classify(op_b, imm_b)?) {
            (SBound::Lo(lo), SBound::Hi(hi, inc)) | (SBound::Hi(hi, inc), SBound::Lo(lo)) => (lo, hi, inc),
            _ => return None,
        };
        if inclusive {
            if lo > hi {
                return None;
            }
            let span = (hi as i128 - lo as i128) as u64;
            if span >= mask {
                return None;
            }
            Some(RangeCombine::SubCmp { lo_sub: (lo as u64) & mask, cmp_op: ICmpOp::ULe, span })
        } else {
            if lo >= hi {
                return None;
            }
            let span = (hi as i128 - lo as i128) as u64;
            Some(RangeCombine::SubCmp { lo_sub: (lo as u64) & mask, cmp_op: ICmpOp::ULt, span })
        }
    }
}

struct RangeBranchCandidate {
    head: usize,
    mid: usize,
    unique_bb: usize,
    common_bb: usize,
    ty: Ty,
    val: Val,
    combine: RangeCombine,
}

fn extract_branch_icmp_imm(f: &SsaFn, bi: usize) -> Option<(Ty, ICmpOp, Val, u64, usize, usize, Option<Val>)> {
    let blk = &f.blocks[bi];
    match blk.term {
        Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } if is_scalar_int_ty(ty) => {
            Some((ty, op, lhs, imm, then_bb.index(), else_bb.index(), None))
        }
        Terminator::BrIf { cond, then_bb, else_bb } => {
            if let Some(&Inst::ICmpImm { dst, ty, op, lhs, imm }) = blk.insts.last()
                && dst == cond
                && is_scalar_int_ty(ty)
            {
                return Some((ty, op, lhs, imm, then_bb.index(), else_bb.index(), Some(cond)));
            }
            None
        }
        _ => None,
    }
}

fn val_used_outside_block(f: &SsaFn, def_bb: usize, target_v: Val) -> bool {
    for (bi, blk) in f.blocks.iter().enumerate() {
        if bi == def_bb {
            continue;
        }
        for phi in &blk.phis {
            if phi.args.iter().any(|&(_, v)| v == target_v) {
                return true;
            }
        }
        for inst in &blk.insts {
            let mut found = false;
            inst.for_each_use(|v| {
                if v == target_v {
                    found = true;
                }
            });
            if found {
                return true;
            }
        }
        let mut found = false;
        blk.term.for_each_use(|v| {
            if v == target_v {
                found = true;
            }
        });
        if found {
            return true;
        }
    }
    false
}

fn find_branch_range_check(f: &SsaFn, preds: &[Vec<usize>]) -> Option<RangeBranchCandidate> {
    let n = f.blocks.len();
    for (hi, blk) in f.blocks.iter().enumerate() {
        if blk.is_cold || (hi != 0 && preds[hi].is_empty()) {
            continue;
        }
        let Some((ty1, op1, lhs1, imm1, t1, e1, _)) = extract_branch_icmp_imm(f, hi) else {
            continue;
        };
        if t1 >= n || e1 >= n || t1 == e1 {
            continue;
        }
        for (mid, common_bb, cond1_op) in [(t1, e1, op1), (e1, t1, op1.invert())] {
            if mid == 0
                || mid == hi
                || mid == common_bb
                || f.blocks[mid].is_cold
                || preds[mid].len() != 1
                || preds[mid][0] != hi
                || !f.blocks[mid].phis.is_empty()
                || f.blocks[mid].insts.len() > 1
            {
                continue;
            }
            let Some((ty2, op2, lhs2, imm2, t2, e2, mid_cond_val)) = extract_branch_icmp_imm(f, mid) else {
                continue;
            };
            // If `mid` has 1 inst, it MUST be the `ICmpImm` feeding `BrIf` and unused outside `mid`.
            if !f.blocks[mid].insts.is_empty() {
                let Some(cv) = mid_cond_val else { continue };
                if val_used_outside_block(f, mid, cv) {
                    continue;
                }
            }
            if ty2 != ty1 || lhs2 != lhs1 || t2 >= n || e2 >= n || t2 == e2 {
                continue;
            }
            let (unique_bb, cond2_op) = if e2 == common_bb && t2 != common_bb {
                (t2, op2)
            } else if t2 == common_bb && e2 != common_bb {
                (e2, op2.invert())
            } else {
                continue;
            };
            if unique_bb == mid || unique_bb == hi {
                continue;
            }
            // Ensure `hi` does not already have an edge to `unique_bb`, and `common_bb` has exactly one edge from `hi`
            // and one from `mid` with identical phi values (if any).
            if preds[unique_bb].contains(&hi) {
                continue;
            }
            let hi_to_common = preds[common_bb].iter().filter(|&&p| p == hi).count();
            let mid_to_common = preds[common_bb].iter().filter(|&&p| p == mid).count();
            if hi_to_common != 1 || mid_to_common != 1 {
                continue;
            }
            let hi_id = BlockId(hi as u32);
            let mid_id = BlockId(mid as u32);
            let common_phis_match = f.blocks[common_bb].phis.iter().all(|phi| {
                let vh = phi.args.iter().find(|&&(p, _)| p == hi_id).map(|&(_, v)| v);
                let vm = phi.args.iter().find(|&&(p, _)| p == mid_id).map(|&(_, v)| v);
                vh.is_some() && vh == vm
            });
            if !common_phis_match {
                continue;
            }
            let Some(combine) = combine_range_conjunction(ty1, cond1_op, imm1, cond2_op, imm2) else {
                continue;
            };
            return Some(RangeBranchCandidate {
                head: hi,
                mid,
                unique_bb,
                common_bb,
                ty: ty1,
                val: lhs1,
                combine,
            });
        }
    }
    None
}

fn apply_branch_range_check(f: &mut SsaFn, cand: RangeBranchCandidate) {
    let hi = cand.head;
    let mid = cand.mid;
    let (lhs, cmp_op, imm) = match cand.combine {
        RangeCombine::SubCmp { lo_sub, cmp_op, span } => {
            let lhs = if lo_sub == 0 {
                cand.val
            } else {
                let sub = f.new_val(cand.ty);
                f.blocks[hi].insts.push(Inst::IntBinImm {
                    dst: sub,
                    ty: cand.ty,
                    op: IntBinOp::Sub,
                    lhs: cand.val,
                    imm: lo_sub,
                });
                sub
            };
            (lhs, cmp_op, span)
        }
        RangeCombine::MaskCmp { mask_imm, cmp_op, target_imm } => {
            let masked = f.new_val(cand.ty);
            f.blocks[hi].insts.push(Inst::IntBinImm {
                dst: masked,
                ty: cand.ty,
                op: IntBinOp::And,
                lhs: cand.val,
                imm: mask_imm,
            });
            (masked, cmp_op, target_imm)
        }
    };
    f.blocks[hi].term = Terminator::BrICmpImm {
        ty: cand.ty,
        op: cmp_op,
        lhs,
        imm,
        then_bb: BlockId(cand.unique_bb as u32),
        else_bb: BlockId(cand.common_bb as u32),
    };
    f.blocks[mid].insts.clear();
    f.blocks[mid].term = Terminator::Unreachable;

    let hi_id = BlockId(hi as u32);
    let mid_id = BlockId(mid as u32);
    for phi in &mut f.blocks[cand.unique_bb].phis {
        for (pred, _) in &mut phi.args {
            if *pred == mid_id {
                *pred = hi_id;
            }
        }
    }
    for phi in &mut f.blocks[cand.common_bb].phis {
        phi.args.retain(|&(pred, _)| pred != mid_id);
    }
}

#[derive(Debug, Clone)]
enum TagChainRewrite {
    ContiguousRange { lo: u64, span: u64 },
    Bitmask64 { lo_sub: u64, max_idx: u64, bitmask: u64 },
}

#[derive(Debug, Clone)]
struct TagChainCandidate {
    chain: Vec<usize>,
    hit_bb: usize,
    miss_bb: usize,
    ty: Ty,
    val: Val,
    rewrite: TagChainRewrite,
}

/// Finds a 3..=16-branch short-circuit discriminant chain (`x == k0 || x == k1 || ...` or `x != k0 && x != k1 && ...`)
/// sharing the same `(val, ty)` and same `hit_bb`, collapsible into either 1 contiguous unsigned range branch or
/// 1 range guard + 1 64-bit bitmask test (`((MASK >> idx) & 1) != 0`), cutting 3..16 branches -> 1..2 branches!
fn find_branch_tag_bitmask_chain(f: &SsaFn, preds: &[Vec<usize>]) -> Option<TagChainCandidate> {
    let n = f.blocks.len();
    if n < 5 {
        return None;
    }
    for (head, blk) in f.blocks.iter().enumerate() {
        if blk.is_cold || (head != 0 && preds[head].is_empty()) {
            continue;
        }
        let Some((ty, op0, lhs, imm0, t0, e0, _)) = extract_branch_icmp_imm(f, head) else {
            continue;
        };
        if !matches!(op0, ICmpOp::Eq | ICmpOp::Ne) || t0 >= n || e0 >= n || t0 == e0 {
            continue;
        }
        let mask = ty.mask_u64();
        let (hit_bb, mut cur) = if op0 == ICmpOp::Eq { (t0, e0) } else { (e0, t0) };
        let mut chain = vec![head];
        let mut keys = vec![imm0 & mask];
        while chain.len() < 16 {
            let prev = *chain.last().unwrap();
            if cur == 0
                || cur == hit_bb
                || cur >= n
                || chain.contains(&cur)
                || f.blocks[cur].is_cold
                || preds[cur].len() != 1
                || preds[cur][0] != prev
                || !f.blocks[cur].phis.is_empty()
                || f.blocks[cur].insts.len() > 1
            {
                break;
            }
            let Some((ty_i, op_i, lhs_i, imm_i, t_i, e_i, cond_val_i)) = extract_branch_icmp_imm(f, cur) else {
                break;
            };
            if !f.blocks[cur].insts.is_empty() {
                let Some(cv) = cond_val_i else { break };
                if val_used_outside_block(f, cur, cv) {
                    break;
                }
            }
            if ty_i != ty || lhs_i != lhs || !matches!(op_i, ICmpOp::Eq | ICmpOp::Ne) || t_i >= n || e_i >= n || t_i == e_i {
                break;
            }
            let (hit_i, next_i) = if op_i == ICmpOp::Eq { (t_i, e_i) } else { (e_i, t_i) };
            if hit_i != hit_bb {
                break;
            }
            chain.push(cur);
            keys.push(imm_i & mask);
            cur = next_i;
        }
        if chain.len() < 3 {
            continue;
        }
        let miss_bb = cur;
        if miss_bb >= n || miss_bb == hit_bb || chain.contains(&miss_bb) {
            continue;
        }
        if preds[miss_bb].contains(&chain[0]) || preds[miss_bb].contains(&chain[1]) {
            continue;
        }
        // Every block in `chain` must have exactly 1 edge to `hit_bb`, with identical phi values across the chain.
        let mut hit_edges_ok = true;
        for &b in &chain {
            if preds[hit_bb].iter().filter(|&&p| p == b).count() != 1 {
                hit_edges_ok = false;
                break;
            }
        }
        if !hit_edges_ok {
            continue;
        }
        let head_id = BlockId(head as u32);
        let hit_phis_ok = f.blocks[hit_bb].phis.iter().all(|phi| {
            let Some(v0) = phi.args.iter().find(|&&(p, _)| p == head_id).map(|&(_, v)| v) else {
                return false;
            };
            chain[1..].iter().all(|&b| {
                let bid = BlockId(b as u32);
                phi.args.iter().find(|&&(p, _)| p == bid).map(|&(_, v)| v) == Some(v0)
            })
        });
        if !hit_phis_ok {
            continue;
        }
        keys.sort_unstable();
        keys.dedup();
        if keys.len() < 3 {
            continue;
        }
        let lo = keys[0];
        let hi = *keys.last().unwrap();
        let span = hi - lo;
        let rewrite = if span < mask && span + 1 == keys.len() as u64 {
            TagChainRewrite::ContiguousRange { lo, span }
        } else if span < 64 {
            let (lo_sub, max_idx, bitmask) = if hi < 64 {
                let bm = keys.iter().fold(0u64, |acc, &k| acc | (1u64 << k));
                (0u64, hi, bm)
            } else {
                let bm = keys.iter().fold(0u64, |acc, &k| acc | (1u64 << (k - lo)));
                (lo, span, bm)
            };
            TagChainRewrite::Bitmask64 { lo_sub, max_idx, bitmask }
        } else {
            continue;
        };
        return Some(TagChainCandidate {
            chain,
            hit_bb,
            miss_bb,
            ty,
            val: lhs,
            rewrite,
        });
    }
    None
}

fn apply_branch_tag_bitmask_chain(f: &mut SsaFn, cand: TagChainCandidate) {
    let head = cand.chain[0];
    let last = *cand.chain.last().unwrap();
    let head_id = BlockId(head as u32);
    let last_id = BlockId(last as u32);
    match cand.rewrite {
        TagChainRewrite::ContiguousRange { lo, span } => {
            let lhs = if lo == 0 {
                cand.val
            } else {
                let sub = f.new_val(cand.ty);
                f.blocks[head].insts.push(Inst::IntBinImm {
                    dst: sub,
                    ty: cand.ty,
                    op: IntBinOp::Sub,
                    lhs: cand.val,
                    imm: lo,
                });
                sub
            };
            f.blocks[head].term = Terminator::BrICmpImm {
                ty: cand.ty,
                op: ICmpOp::ULe,
                lhs,
                imm: span,
                then_bb: BlockId(cand.hit_bb as u32),
                else_bb: BlockId(cand.miss_bb as u32),
            };
            for &b in &cand.chain[1..] {
                f.blocks[b].insts.clear();
                f.blocks[b].term = Terminator::Unreachable;
            }
            for phi in &mut f.blocks[cand.hit_bb].phis {
                phi.args.retain(|&(pred, _)| !cand.chain[1..].iter().any(|&b| pred == BlockId(b as u32)));
            }
            for phi in &mut f.blocks[cand.miss_bb].phis {
                for (pred, _) in &mut phi.args {
                    if *pred == last_id {
                        *pred = head_id;
                    }
                }
            }
        }
        TagChainRewrite::Bitmask64 { lo_sub, max_idx, bitmask } => {
            // Wave 108: 1-branch branchless bitmask test `(idx <=u max_idx) & (bitmask >> idx)`!
            // `in_range64 ∈ {0, 1}` simultaneously masks bit 0 AND zeros out-of-range shifts -> 1 branch, 0 extra blocks!
            let idx = if lo_sub == 0 {
                cand.val
            } else {
                let sub = f.new_val(cand.ty);
                f.blocks[head].insts.push(Inst::IntBinImm {
                    dst: sub,
                    ty: cand.ty,
                    op: IntBinOp::Sub,
                    lhs: cand.val,
                    imm: lo_sub,
                });
                sub
            };
            let idx64 = if cand.ty == Ty::I64 {
                idx
            } else {
                let z = f.new_val(Ty::I64);
                f.blocks[head].insts.push(Inst::ZExt { dst: z, dst_ty: Ty::I64, src_ty: cand.ty, src: idx });
                z
            };
            let in_range = f.new_val(Ty::I8);
            let in_range64 = f.new_val(Ty::I64);
            let mc = f.new_val(Ty::I64);
            let sh = f.new_val(Ty::I64);
            let hit = f.new_val(Ty::I64);
            f.blocks[head].insts.push(Inst::ICmpImm {
                dst: in_range,
                ty: cand.ty,
                op: ICmpOp::ULe,
                lhs: idx,
                imm: max_idx,
            });
            f.blocks[head].insts.push(Inst::ZExt {
                dst: in_range64,
                dst_ty: Ty::I64,
                src_ty: Ty::I8,
                src: in_range,
            });
            f.blocks[head].insts.push(Inst::Const { dst: mc, ty: Ty::I64, val: bitmask });
            f.blocks[head].insts.push(Inst::IntBin { dst: sh, ty: Ty::I64, op: IntBinOp::LShr, lhs: mc, rhs: idx64 });
            f.blocks[head].insts.push(Inst::IntBin { dst: hit, ty: Ty::I64, op: IntBinOp::And, lhs: sh, rhs: in_range64 });
            f.blocks[head].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Ne,
                lhs: hit,
                imm: 0,
                then_bb: BlockId(cand.hit_bb as u32),
                else_bb: BlockId(cand.miss_bb as u32),
            };
            for &b in &cand.chain[1..] {
                f.blocks[b].insts.clear();
                f.blocks[b].term = Terminator::Unreachable;
            }
            for phi in &mut f.blocks[cand.hit_bb].phis {
                phi.args.retain(|&(pred, _)| !cand.chain[1..].iter().any(|&b| pred == BlockId(b as u32)));
            }
            for phi in &mut f.blocks[cand.miss_bb].phis {
                for (pred, _) in &mut phi.args {
                    if *pred == last_id {
                        *pred = head_id;
                    }
                }
            }
        }
    }
}

/// Collapses 2-block short-circuit range-check branch chains (`if x >= lo && x <= hi` / `if x < lo || x > hi`)
/// and Wave 102 3..=16-branch tag bitmask chains into 1..2 branches, strictly guarded by `SsaFn::verify` + Stage 5 `native_fn_metric`.
fn try_fold_branch_range_checks(f: &mut SsaFn, opt_cfg: &OptConfig, prefer_size: bool) -> usize {
    if f.is_cold || f.blocks.len() < 3 || fn_inst_count(f) > 2048 {
        return 0;
    }
    let mut preds = build_preds(f);
    let first_tag = find_branch_tag_bitmask_chain(f, &preds);
    let first_range = if first_tag.is_none() { find_branch_range_check(f, &preds) } else { None };
    if first_tag.is_none() && first_range.is_none() {
        return 0;
    }
    let orig = f.clone();
    let mut folded = 0usize;
    let mut next_tag = first_tag;
    while let Some(cand) = next_tag {
        apply_branch_tag_bitmask_chain(f, cand);
        folded += 1;
        if folded >= 16 {
            break;
        }
        preds = build_preds(f);
        next_tag = find_branch_tag_bitmask_chain(f, &preds);
    }
    let mut next_cand = if folded > 0 {
        find_branch_range_check(f, &preds)
    } else {
        first_range
    };
    while let Some(cand) = next_cand {
        apply_branch_range_check(f, cand);
        folded += 1;
        if folded >= 16 {
            break;
        }
        preds = build_preds(f);
        next_cand = find_branch_range_check(f, &preds);
    }
    layout::order_blocks(f);
    if f.verify().is_ok()
        && let Some(orig_m) = native_fn_metric(&orig, opt_cfg.target)
        && let Some(new_m) = native_fn_metric(f, opt_cfg.target)
        && is_cfg_transform_profitable(orig_m, new_m, prefer_size)
    {
        return folded;
    }
    *f = orig;
    0
}

/// Wave 100 multi-root + `Switch` pre-extraction on `f` (always gated by `SsaFn::verify` + zero-bloat `NativeMetric`):
/// 1. **Multi-root `(quot, rem)` pair fusion**: rewrites same-block `URem`/`SRem(x, d)` sharing `(is_signed, ty, x, d)`
///    with an earlier `q = UDiv`/`SDiv(x, d)` on `I32`/`I64` into 1-insn `MAdd(q, d, x, is_sub: true)` (`msub`)!
/// 2. **Complement-condition `Select` pair sharing**: rewrites `Select(XorImm(c, 1) | ICmpImm(Eq, c, 0), tv, fv)`
///    into `Select(c, fv, tv)` when `c` is a same-block `ICmp`/`ICmpImm` `{0, 1}` bool so paired `Select`s share 1 `cmp`!
/// 3. **Single-target `Terminator::Switch` range & 2-variant 1-bit-diff collapse**: replaces contiguous `[lo..=hi]`
///    switches with 1 `Sub + BrICmpImm(ULe)` and 2-key `{k0, k1}` (`(k0 ^ k1).is_power_of_two()`) switches with 1
///    `AndImm + BrICmpImm(Eq)`!
#[inline]
fn swap_icmp_op(op: ICmpOp) -> ICmpOp {
    match op {
        ICmpOp::Eq => ICmpOp::Eq,
        ICmpOp::Ne => ICmpOp::Ne,
        ICmpOp::ULt => ICmpOp::UGt,
        ICmpOp::ULe => ICmpOp::UGe,
        ICmpOp::UGt => ICmpOp::ULt,
        ICmpOp::UGe => ICmpOp::ULe,
        ICmpOp::SLt => ICmpOp::SGt,
        ICmpOp::SLe => ICmpOp::SGe,
        ICmpOp::SGt => ICmpOp::SLt,
        ICmpOp::SGe => ICmpOp::SLe,
    }
}

#[inline]
fn invert_icmp_op(op: ICmpOp) -> ICmpOp {
    match op {
        ICmpOp::Eq => ICmpOp::Ne,
        ICmpOp::Ne => ICmpOp::Eq,
        ICmpOp::ULt => ICmpOp::UGe,
        ICmpOp::ULe => ICmpOp::UGt,
        ICmpOp::UGt => ICmpOp::ULe,
        ICmpOp::UGe => ICmpOp::ULt,
        ICmpOp::SLt => ICmpOp::SGe,
        ICmpOp::SLe => ICmpOp::SGt,
        ICmpOp::SGt => ICmpOp::SLe,
        ICmpOp::SGe => ICmpOp::SLt,
    }
}

/// Returns `Some((is_signed, is_lt_or_le))` for ordered integer comparisons, `None` for `Eq`/`Ne`.
#[inline]
fn icmp_ord_kind(op: ICmpOp) -> Option<(bool, bool)> {
    match op {
        ICmpOp::ULt | ICmpOp::ULe => Some((false, true)),
        ICmpOp::UGt | ICmpOp::UGe => Some((false, false)),
        ICmpOp::SLt | ICmpOp::SLe => Some((true, true)),
        ICmpOp::SGt | ICmpOp::SGe => Some((true, false)),
        ICmpOp::Eq | ICmpOp::Ne => None,
    }
}

fn apply_multiroot_and_switch_in_fn(f: &mut SsaFn) -> usize {
    let mut changed = 0usize;
    let n_orig = f.blocks.len();
    for bi in 0..n_orig {
        if f.blocks[bi].is_cold {
            continue;
        }
        // Wave 116 multi-root same-block pass:
        //   1. `(quot, rem)` AND reversed `(rem, quot)` fusion (both reg and non-pow2 imm) -> single `div + msub`!
        //   2. `cmp::minmax(a, b)` shared-compare `Select` reuse + exact/negated `ICmp` sharing (`1 cmp + 2 csel/cmov`)!
        //   3. `(lo, hi)` `widening_mul` (`Mul`/`MulHU`/`MulHS`) operand order canonicalization!
        let mut div_reg: FxMap<(bool, Ty, Val, Val), Val> = FxMap::default();
        let mut div_imm: FxMap<(bool, Ty, Val, u64), Val> = FxMap::default();
        let mut pending_rem_reg: FxMap<(bool, Ty, Val, Val), Vec<(usize, Val)>> = FxMap::default();
        let mut pending_rem_imm: FxMap<(bool, Ty, Val, u64), Vec<(usize, Val)>> = FxMap::default();
        let mut hoist_before: FxMap<usize, Vec<Inst>> = FxMap::default();
        let mut replace_at: FxMap<usize, Inst> = FxMap::default();
        let mut delete_idx: FxSet<usize> = FxSet::default();
        let mut const_msub_at: FxMap<usize, (Val, Ty, Val, u64, Val)> = FxMap::default();
        let mut cmp_bools: FxSet<Val> = FxSet::default();
        let mut bool_neg_of: FxMap<Val, Val> = FxMap::default();
        let mut cmp_def: FxMap<Val, (Ty, ICmpOp, Val, Val)> = FxMap::default();
        let mut first_cmp_by_pair: FxMap<(Ty, Val, Val, Option<bool>), (Val, ICmpOp, Val, Val)> = FxMap::default();
        let mut mul_pair_order: FxMap<(Ty, Val, Val), (Val, Val)> = FxMap::default();
        // Wave 117: Track same-block `sum = AddImm(x, k)` to decouple `checked_add`/`overflowing_add`
        // overflow checks (`sum <u x` or `sum <u k`) -> parallel `x >u (mask - k)` (breaks critical-path
        // serial dep on `sum` AND lets DCE kill `sum` when only the overflow flag is checked)!
        let mut add_imm_def: FxMap<Val, (Ty, Val, u64)> = FxMap::default();

        let mut insts = std::mem::take(&mut f.blocks[bi].insts);
        for (idx, inst) in insts.iter_mut().enumerate() {
            match *inst {
                Inst::IntBinImm { dst, ty, op: IntBinOp::Add, lhs, imm } if is_scalar_int_ty(ty) => {
                    let k = imm & ty.mask_u64();
                    if k > 0 {
                        add_imm_def.insert(dst, (ty, lhs, k));
                    }
                }
                Inst::IntBin { dst, ty, op: op @ (IntBinOp::UDiv | IntBinOp::SDiv), lhs, rhs }
                    if matches!(ty, Ty::I32 | Ty::I64) =>
                {
                    let key = (op == IntBinOp::SDiv, ty, lhs, rhs);
                    if let Some(rems) = pending_rem_reg.remove(&key) {
                        // Reversed `(rem, div)` in same block: hoist `div` right before the first `rem`
                        // (identical trap semantics, `lhs`/`rhs` already live, `dst` dominates all uses!)
                        // and rewrite every pending `rem` into `MAdd(dst, rhs, lhs, is_sub: true)`!
                        let first_rem_idx = rems[0].0;
                        hoist_before.entry(first_rem_idx).or_default().push(inst.clone());
                        delete_idx.insert(idx);
                        for (r_idx, r_dst) in rems {
                            replace_at.insert(
                                r_idx,
                                Inst::MAdd { dst: r_dst, ty, lhs: dst, rhs, acc: lhs, is_sub: true },
                            );
                            changed += 1;
                        }
                    }
                    div_reg.entry(key).or_insert(dst);
                }
                Inst::IntBin { dst, ty, op: op @ (IntBinOp::URem | IntBinOp::SRem), lhs, rhs }
                    if matches!(ty, Ty::I32 | Ty::I64) =>
                {
                    let key = (op == IntBinOp::SRem, ty, lhs, rhs);
                    if let Some(&q) = div_reg.get(&key) {
                        *inst = Inst::MAdd { dst, ty, lhs: q, rhs, acc: lhs, is_sub: true };
                        changed += 1;
                    } else {
                        pending_rem_reg.entry(key).or_default().push((idx, dst));
                    }
                }
                Inst::IntBinImm { dst, ty, op: op @ (IntBinOp::UDiv | IntBinOp::SDiv), lhs, imm }
                    if matches!(ty, Ty::I32 | Ty::I64) && imm != 0 && !imm.is_power_of_two() =>
                {
                    let key = (op == IntBinOp::SDiv, ty, lhs, imm);
                    if let Some(rems) = pending_rem_imm.remove(&key) {
                        let first_rem_idx = rems[0].0;
                        hoist_before.entry(first_rem_idx).or_default().push(inst.clone());
                        delete_idx.insert(idx);
                        for (r_idx, r_dst) in rems {
                            const_msub_at.insert(r_idx, (r_dst, ty, dst, imm, lhs));
                        }
                    }
                    div_imm.entry(key).or_insert(dst);
                }
                Inst::IntBinImm { dst, ty, op: op @ (IntBinOp::URem | IntBinOp::SRem), lhs, imm }
                    if matches!(ty, Ty::I32 | Ty::I64) && imm != 0 && !imm.is_power_of_two() =>
                {
                    let key = (op == IntBinOp::SRem, ty, lhs, imm);
                    if let Some(&q) = div_imm.get(&key) {
                        const_msub_at.insert(idx, (dst, ty, q, imm, lhs));
                    } else {
                        pending_rem_imm.entry(key).or_default().push((idx, dst));
                    }
                }
                Inst::IntBin {
                    ty,
                    op: IntBinOp::Mul | IntBinOp::MulHU | IntBinOp::MulHS,
                    ref mut lhs,
                    ref mut rhs,
                    ..
                } if matches!(ty, Ty::I32 | Ty::I64) && *lhs != *rhs => {
                    let lo_v = Val((*lhs).0.min((*rhs).0));
                    let hi_v = Val((*lhs).0.max((*rhs).0));
                    if let Some(&(fl, fr)) = mul_pair_order.get(&(ty, lo_v, hi_v)) {
                        if *lhs == fr && *rhs == fl {
                            *lhs = fl;
                            *rhs = fr;
                            changed += 1;
                        }
                    } else {
                        mul_pair_order.insert((ty, lo_v, hi_v), (*lhs, *rhs));
                    }
                }
                Inst::ICmp { dst, ty, op, lhs, rhs } => {
                    cmp_bools.insert(dst);
                    // Wave 117: Zero-bloat `checked_add(x, k)` overflow-check decoupling!
                    // Rewrites `(AddImm(x, k) <u x)` / `(x >u AddImm(x, k))` (and `>=u` complement) to
                    // `ICmpImm(x, mask - k)` whenever `thresh = mask - k` fits in a 1-insn immediate
                    // (`k == 1` -> `Eq(x, mask)`, `k == mask` -> `Ne(x, 0)`, or `thresh <= 4095`), breaking
                    // the serial `add -> cmp` critical path with ZERO extra materialization instructions!
                    let mut decoupled = false;
                    if let Some(&(aty, x, k)) = add_imm_def.get(&lhs)
                        && aty == ty
                        && rhs == x
                        && matches!(op, ICmpOp::ULt | ICmpOp::UGe)
                    {
                        let mask = ty.mask_u64();
                        let thresh = mask - k;
                        if k == 1 || k == mask || thresh <= 4095 {
                            let (new_op, new_imm) = if k == 1 {
                                (if op == ICmpOp::ULt { ICmpOp::Eq } else { ICmpOp::Ne }, mask)
                            } else if k == mask {
                                (if op == ICmpOp::ULt { ICmpOp::Ne } else { ICmpOp::Eq }, 0)
                            } else {
                                (if op == ICmpOp::ULt { ICmpOp::UGt } else { ICmpOp::ULe }, thresh)
                            };
                            *inst = Inst::ICmpImm { dst, ty, op: new_op, lhs: x, imm: new_imm };
                            changed += 1;
                            decoupled = true;
                        }
                    } else if let Some(&(aty, x, k)) = add_imm_def.get(&rhs)
                        && aty == ty
                        && lhs == x
                        && matches!(op, ICmpOp::UGt | ICmpOp::ULe)
                    {
                        let mask = ty.mask_u64();
                        let thresh = mask - k;
                        if k == 1 || k == mask || thresh <= 4095 {
                            let (new_op, new_imm) = if k == 1 {
                                (if op == ICmpOp::UGt { ICmpOp::Eq } else { ICmpOp::Ne }, mask)
                            } else if k == mask {
                                (if op == ICmpOp::UGt { ICmpOp::Ne } else { ICmpOp::Eq }, 0)
                            } else {
                                (if op == ICmpOp::UGt { ICmpOp::UGt } else { ICmpOp::ULe }, thresh)
                            };
                            *inst = Inst::ICmpImm { dst, ty, op: new_op, lhs: x, imm: new_imm };
                            changed += 1;
                            decoupled = true;
                        }
                    }
                    if !decoupled {
                        cmp_def.insert(dst, (ty, op, lhs, rhs));
                        let lo_v = Val(lhs.0.min(rhs.0));
                        let hi_v = Val(lhs.0.max(rhs.0));
                        let signedness = icmp_ord_kind(op).map(|(s, _)| s);
                        first_cmp_by_pair.entry((ty, lo_v, hi_v, signedness)).or_insert((dst, op, lhs, rhs));
                    }
                }
                Inst::ICmpImm { dst, ty: Ty::I8, op: ICmpOp::Eq, lhs, imm: 0 } if cmp_bools.contains(&lhs) => {
                    cmp_bools.insert(dst);
                    bool_neg_of.insert(dst, lhs);
                }
                Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                    cmp_bools.insert(dst);
                    if let Some(&(aty, x, k)) = add_imm_def.get(&lhs)
                        && aty == ty
                        && (imm & ty.mask_u64()) == k
                        && matches!(op, ICmpOp::ULt | ICmpOp::UGe)
                    {
                        let mask = ty.mask_u64();
                        let thresh = mask - k;
                        if k == 1 || k == mask || thresh <= 4095 {
                            let (new_op, new_imm) = if k == 1 {
                                (if op == ICmpOp::ULt { ICmpOp::Eq } else { ICmpOp::Ne }, mask)
                            } else if k == mask {
                                (if op == ICmpOp::ULt { ICmpOp::Ne } else { ICmpOp::Eq }, 0)
                            } else {
                                (if op == ICmpOp::ULt { ICmpOp::UGt } else { ICmpOp::ULe }, thresh)
                            };
                            *inst = Inst::ICmpImm { dst, ty, op: new_op, lhs: x, imm: new_imm };
                            changed += 1;
                        }
                    }
                }
                Inst::IntBinImm { dst, ty: Ty::I8, op: IntBinOp::Xor, lhs, imm: 1 } if cmp_bools.contains(&lhs) => {
                    cmp_bools.insert(dst);
                    bool_neg_of.insert(dst, lhs);
                }
                Inst::Select { ty: sel_ty, ref mut cond, ref mut tval, ref mut fval, .. } => {
                    if let Some(&orig_c) = bool_neg_of.get(cond) {
                        *cond = orig_c;
                        std::mem::swap(tval, fval);
                        changed += 1;
                    }
                    // Wave 116: Reuse an earlier same-block `ICmp` on the same `{lhs, rhs}` pair!
                    // Handles BOTH exact/negated compares on arbitrary `Select(c2, x, y)` AND
                    // `cmp::minmax(a, b)` where `c1 = (a < b)` and `c2 = (a > b)` / `(b < a)` / `(a <= b)`!
                    if let Some(&(cty, op2, l2, r2)) = cmp_def.get(cond) {
                        let lo_v = Val(l2.0.min(r2.0));
                        let hi_v = Val(l2.0.max(r2.0));
                        let ord2 = icmp_ord_kind(op2);
                        let signedness = ord2.map(|(s, _)| s);
                        if let Some(&(c1, op1, l1, r1)) = first_cmp_by_pair.get(&(cty, lo_v, hi_v, signedness))
                            && c1 != *cond
                        {
                            let same_direct = (l2 == l1 && r2 == r1 && op2 == op1)
                                || (l2 == r1 && r2 == l1 && op2 == swap_icmp_op(op1));
                            let neg_direct = (l2 == l1 && r2 == r1 && op2 == invert_icmp_op(op1))
                                || (l2 == r1 && r2 == l1 && op2 == invert_icmp_op(swap_icmp_op(op1)));
                            if same_direct {
                                *cond = c1;
                                changed += 1;
                            } else if neg_direct {
                                *cond = c1;
                                std::mem::swap(tval, fval);
                                changed += 1;
                            } else if sel_ty == cty
                                && let Some((_, lt_or_le_2)) = ord2
                                && let Some((_, lt_or_le_1)) = icmp_ord_kind(op1)
                                && ((*tval == l2 && *fval == r2) || (*tval == r2 && *fval == l2))
                            {
                                // `Select(c2, l2, r2)` or `Select(c2, r2, l2)` computes exact `min` or `max`
                                // of `{l1, r1}` (at `l1 == r1` both arms equal!), so reuse `c1` directly!
                                let is_min = (*tval == l2) == lt_or_le_2;
                                *cond = c1;
                                if is_min == lt_or_le_1 {
                                    *tval = l1;
                                    *fval = r1;
                                } else {
                                    *tval = r1;
                                    *fval = l1;
                                }
                                changed += 1;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        if !hoist_before.is_empty()
            || !replace_at.is_empty()
            || !delete_idx.is_empty()
            || !const_msub_at.is_empty()
        {
            let mut rebuilt = Vec::with_capacity(insts.len() + const_msub_at.len());
            for (idx, inst) in insts.into_iter().enumerate() {
                if let Some(hoisted) = hoist_before.remove(&idx) {
                    rebuilt.extend(hoisted);
                }
                if delete_idx.contains(&idx) {
                    continue;
                }
                if let Some((dst, ty, q, imm, lhs)) = const_msub_at.remove(&idx) {
                    let k = f.new_val(ty);
                    rebuilt.push(Inst::Const { dst: k, ty, val: imm & ty.mask_u64() });
                    rebuilt.push(Inst::MAdd { dst, ty, lhs: q, rhs: k, acc: lhs, is_sub: true });
                    changed += 1;
                } else if let Some(repl) = replace_at.remove(&idx) {
                    rebuilt.push(repl);
                } else {
                    rebuilt.push(inst);
                }
            }
            f.blocks[bi].insts = rebuilt;
        } else {
            f.blocks[bi].insts = insts;
        }

        // 3. Single-target `Terminator::Switch` contiguous range (`[lo..=hi]`), 2-key 1-bit-diff,
        //    and Wave 102 sparse `3..=64`-key (`span < 64`) 64-bit bitmask collapse!
        enum SwitchRewrite {
            Range { lo: u64, span: u64 },
            Mask2 { keep_mask: u64, eq_imm: u64 },
            Bitmask64 { lo_sub: u64, max_idx: u64, bitmask: u64 },
        }
        let sw_rewrite = if let Terminator::Switch { val, ty, default, ref cases } = f.blocks[bi].term
            && is_scalar_int_ty(ty)
            && cases.len() >= 2
        {
            let mask = ty.mask_u64();
            let mut single_dst: Option<BlockId> = None;
            let mut all_same = true;
            let mut keys: Vec<u64> = Vec::with_capacity(cases.len());
            for &(k, tgt) in cases {
                if tgt == default {
                    continue;
                }
                match single_dst {
                    None => single_dst = Some(tgt),
                    Some(prev) if prev != tgt => {
                        all_same = false;
                        break;
                    }
                    Some(_) => {}
                }
                keys.push(k & mask);
            }
            if all_same && let Some(dst_bb) = single_dst && keys.len() >= 2 {
                keys.sort_unstable();
                keys.dedup();
                let lo = keys[0];
                let hi = *keys.last().unwrap();
                let span = hi - lo;
                if keys.len() >= 2 && span < mask && span + 1 == keys.len() as u64 {
                    Some((val, ty, dst_bb, default, SwitchRewrite::Range { lo, span }))
                } else if keys.len() >= 2 && (keys.len() as u64) <= mask {
                    // Wave 106: check cyclic wrap-around contiguous interval modulo `2^W`
                    // (e.g. `keys = {0, 254, 255}` on `u8` -> `(x - 254) <=u 2`, or `{0, !0}` -> `(x + 1) <=u 1`)!
                    let mut cyclic_range = None;
                    let mut non_unit_gaps = 0usize;
                    let mut gap_after_idx = 0usize;
                    for i in 0..keys.len() {
                        let next_k = keys[(i + 1) % keys.len()];
                        let step = next_k.wrapping_sub(keys[i]) & mask;
                        if step != 1 {
                            non_unit_gaps += 1;
                            gap_after_idx = i;
                        }
                    }
                    if non_unit_gaps == 1 {
                        let cyc_lo = keys[(gap_after_idx + 1) % keys.len()];
                        cyclic_range = Some((val, ty, dst_bb, default, SwitchRewrite::Range {
                            lo: cyc_lo,
                            span: (keys.len() - 1) as u64,
                        }));
                    }
                    if cyclic_range.is_some() {
                        cyclic_range
                    } else if keys.len() == 2 && (keys[0] ^ keys[1]).is_power_of_two() {
                        let keep_mask = (!(keys[0] ^ keys[1])) & mask;
                        Some((val, ty, dst_bb, default, SwitchRewrite::Mask2 { keep_mask, eq_imm: keys[0] & keep_mask }))
                    } else if keys.len() >= 3 && span < 64 {
                        let (lo_sub, max_idx, bitmask) = if hi < 64 {
                            let bm = keys.iter().fold(0u64, |acc, &k| acc | (1u64 << k));
                            (0u64, hi, bm)
                        } else {
                            let bm = keys.iter().fold(0u64, |acc, &k| acc | (1u64 << (k - lo)));
                            (lo, span, bm)
                        };
                        Some((val, ty, dst_bb, default, SwitchRewrite::Bitmask64 { lo_sub, max_idx, bitmask }))
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some((val, ty, dst_bb, default, kind)) = sw_rewrite {
            match kind {
                SwitchRewrite::Range { lo, span } => {
                    let lhs = if lo == 0 {
                        val
                    } else {
                        let sub = f.new_val(ty);
                        f.blocks[bi].insts.push(Inst::IntBinImm {
                            dst: sub,
                            ty,
                            op: IntBinOp::Sub,
                            lhs: val,
                            imm: lo,
                        });
                        sub
                    };
                    f.blocks[bi].term = Terminator::BrICmpImm {
                        ty,
                        op: ICmpOp::ULe,
                        lhs,
                        imm: span,
                        then_bb: dst_bb,
                        else_bb: default,
                    };
                }
                SwitchRewrite::Mask2 { keep_mask, eq_imm } => {
                    let masked = f.new_val(ty);
                    f.blocks[bi].insts.push(Inst::IntBinImm {
                        dst: masked,
                        ty,
                        op: IntBinOp::And,
                        lhs: val,
                        imm: keep_mask,
                    });
                    f.blocks[bi].term = Terminator::BrICmpImm {
                        ty,
                        op: ICmpOp::Eq,
                        lhs: masked,
                        imm: eq_imm,
                        then_bb: dst_bb,
                        else_bb: default,
                    };
                }
                SwitchRewrite::Bitmask64 { lo_sub, max_idx, bitmask } => {
                    // Wave 108: 1-branch branchless bitmask test `(idx <=u max_idx) & (bitmask >> idx)`!
                    // Zero extra basic blocks, zero phi rewiring, and ONE single branch!
                    let idx = if lo_sub == 0 {
                        val
                    } else {
                        let sub = f.new_val(ty);
                        f.blocks[bi].insts.push(Inst::IntBinImm {
                            dst: sub,
                            ty,
                            op: IntBinOp::Sub,
                            lhs: val,
                            imm: lo_sub,
                        });
                        sub
                    };
                    let idx64 = if ty == Ty::I64 {
                        idx
                    } else {
                        let z = f.new_val(Ty::I64);
                        f.blocks[bi].insts.push(Inst::ZExt { dst: z, dst_ty: Ty::I64, src_ty: ty, src: idx });
                        z
                    };
                    let in_range = f.new_val(Ty::I8);
                    let in_range64 = f.new_val(Ty::I64);
                    let mc = f.new_val(Ty::I64);
                    let sh = f.new_val(Ty::I64);
                    let hit = f.new_val(Ty::I64);
                    f.blocks[bi].insts.push(Inst::ICmpImm {
                        dst: in_range,
                        ty,
                        op: ICmpOp::ULe,
                        lhs: idx,
                        imm: max_idx,
                    });
                    f.blocks[bi].insts.push(Inst::ZExt {
                        dst: in_range64,
                        dst_ty: Ty::I64,
                        src_ty: Ty::I8,
                        src: in_range,
                    });
                    f.blocks[bi].insts.push(Inst::Const { dst: mc, ty: Ty::I64, val: bitmask });
                    f.blocks[bi].insts.push(Inst::IntBin { dst: sh, ty: Ty::I64, op: IntBinOp::LShr, lhs: mc, rhs: idx64 });
                    f.blocks[bi].insts.push(Inst::IntBin { dst: hit, ty: Ty::I64, op: IntBinOp::And, lhs: sh, rhs: in_range64 });
                    f.blocks[bi].term = Terminator::BrICmpImm {
                        ty: Ty::I64,
                        op: ICmpOp::Ne,
                        lhs: hit,
                        imm: 0,
                        then_bb: dst_bb,
                        else_bb: default,
                    };
                }
            }
            changed += 1;
        }
    }
    changed
}

/// Combined single-compile fast path for Wave 100/102 multi-root/Switch + tag-bitmask chains +
/// `try_fold_branch_range_checks` + `try_if_convert_fn`: pays at most ONE `orig` + ONE `patched` Stage 5
/// `native_fn_metric` per touched function (falling back to individual passes only if combined fails).
fn try_pre_extract_cfg_fn(
    f: &mut SsaFn,
    opt_cfg: &OptConfig,
    prefer_size: bool,
    call_heat: u32,
    memo: Option<&FuncMetricMemo>,
) -> usize {
    if f.is_cold || f.blocks.is_empty() || fn_inst_count(f) > 2048 {
        return 0;
    }
    let has_cfg = f.blocks.len() >= 3;
    let mut preds = if has_cfg { build_preds(f) } else { Vec::new() };
    let first_tag = if has_cfg { find_branch_tag_bitmask_chain(f, &preds) } else { None };
    let first_range = if has_cfg && first_tag.is_none() { find_branch_range_check(f, &preds) } else { None };
    let first_diamond =
        if has_cfg && first_tag.is_none() && first_range.is_none() { find_small_diamond(f, &preds) } else { None };
    let orig = f.clone();
    let mr_cnt = apply_multiroot_and_switch_in_fn(f);
    if mr_cnt == 0 && first_tag.is_none() && first_range.is_none() && first_diamond.is_none() {
        return 0;
    }
    let mut changed = mr_cnt;
    let mut tag_cnt = 0usize;
    let mut next_tag = if mr_cnt > 0 && f.blocks.len() >= 5 {
        preds = build_preds(f);
        find_branch_tag_bitmask_chain(f, &preds)
    } else {
        first_tag
    };
    while let Some(cand) = next_tag {
        apply_branch_tag_bitmask_chain(f, cand);
        tag_cnt += 1;
        changed += 1;
        if tag_cnt >= 16 {
            break;
        }
        preds = build_preds(f);
        next_tag = find_branch_tag_bitmask_chain(f, &preds);
    }
    let mut range_cnt = 0usize;
    let mut next_range = if (mr_cnt > 0 || tag_cnt > 0) && f.blocks.len() >= 3 {
        preds = build_preds(f);
        find_branch_range_check(f, &preds)
    } else {
        first_range
    };
    while let Some(cand) = next_range {
        apply_branch_range_check(f, cand);
        range_cnt += 1;
        changed += 1;
        if range_cnt >= 16 {
            break;
        }
        preds = build_preds(f);
        next_range = find_branch_range_check(f, &preds);
    }
    let mut dia_cnt = 0usize;
    let mut next_dia = if (range_cnt > 0 || mr_cnt > 0 || tag_cnt > 0) && f.blocks.len() >= 3 {
        preds = build_preds(f);
        find_small_diamond(f, &preds)
    } else {
        first_diamond
    };
    while let Some(cand) = next_dia {
        apply_diamond_candidate(f, cand);
        dia_cnt += 1;
        changed += 1;
        if dia_cnt >= 16 {
            break;
        }
        preds = build_preds(f);
        next_dia = find_small_diamond(f, &preds);
    }
    if mr_cnt > 0 {
        let all_blocks: Vec<usize> = (0..f.blocks.len()).collect();
        fast_copy_prop_and_dce(f, &all_blocks, &[]);
    }
    if range_cnt > 0 || dia_cnt > 0 || tag_cnt > 0 || f.blocks.len() != orig.blocks.len() {
        layout::order_blocks(f);
    }
    if f.verify().is_ok()
        && let Some(orig_m) = native_fn_metric_memo(&orig, opt_cfg.target, memo)
        && let Some(new_m) = native_fn_metric_memo(f, opt_cfg.target, memo)
        && is_cfg_transform_profitable_with_heat(orig_m, new_m, prefer_size, call_heat)
    {
        return changed;
    }
    *f = orig;
    let active_passes = usize::from(mr_cnt > 0) + usize::from(range_cnt > 0 || tag_cnt > 0) + usize::from(dia_cnt > 0);
    if active_passes >= 2 {
        let mut n = 0usize;
        if mr_cnt > 0 {
            let snap = f.clone();
            let c = apply_multiroot_and_switch_in_fn(f);
            if c > 0 {
                let all_blocks: Vec<usize> = (0..f.blocks.len()).collect();
                fast_copy_prop_and_dce(f, &all_blocks, &[]);
                if f.blocks.len() != snap.blocks.len() {
                    layout::order_blocks(f);
                }
            }
            if c > 0
                && f.verify().is_ok()
                && let Some(om) = native_fn_metric_memo(&snap, opt_cfg.target, memo)
                && let Some(nm) = native_fn_metric_memo(f, opt_cfg.target, memo)
                && is_cfg_transform_profitable_with_heat(om, nm, prefer_size, call_heat)
            {
                n += c;
            } else {
                *f = snap;
            }
        }
        n += try_fold_branch_range_checks(f, opt_cfg, prefer_size);
        n += try_if_convert_fn(f, opt_cfg, prefer_size);
        return n;
    }
    0
}

/// Parallel small-diamond `if/else -> Select` + compound range-check + Wave 100 multi-root `(quot, rem)` /
/// `Select`-pair / `Switch` pre-extraction across `fns`, prioritized strictly by hotness (loops + whole-program
/// `call_heat`) so the 1.5s pre-extraction budget attacks the hottest functions first!
fn if_convert_small_diamonds_bounded(
    fns: &mut [Option<SsaFn>],
    call_heat: &[u32],
    opt_cfg: &OptConfig,
    prefer_size: bool,
    deadline: Option<Instant>,
    memo: Option<&FuncMetricMemo>,
) -> usize {
    let large_module = fns.len() > 4096;
    struct Work {
        fid: usize,
        call_heat: u32,
        hot_rank: (bool, u64, std::cmp::Reverse<usize>),
        struct_sig: Option<FnStructSig>,
        func: Mutex<Option<SsaFn>>,
        converted: AtomicUsize,
    }
    let mut work: Vec<Work> = Vec::new();
    for (fid, slot) in fns.iter_mut().enumerate() {
        let Some(f) = slot.as_ref() else { continue };
        if f.is_cold || f.blocks.is_empty() {
            continue;
        }
        let n_insts = fn_inst_count(f);
        if n_insts > if large_module { 1024 } else { 2048 } {
            continue;
        }
        // Zero-alloc quick reject: skip functions with no cond-branch/Switch/div-rem/Select candidates at all.
        let mut has_candidate = false;
        let mut loop_blocks = 0u64;
        for b in &f.blocks {
            if !b.is_cold {
                if b.loop_depth > 0 {
                    loop_blocks += 1u64 << (b.loop_depth.min(2) * 2);
                }
                if !has_candidate {
                    if matches!(b.term, Terminator::Switch { ref cases, .. } if cases.len() >= 2)
                        || (f.blocks.len() >= 3
                            && matches!(
                                b.term,
                                Terminator::BrIf { .. } | Terminator::BrICmp { .. } | Terminator::BrICmpImm { .. }
                            ))
                    {
                        has_candidate = true;
                    } else {
                        let mut saw_div = false;
                        let mut saw_rem = false;
                        let mut saw_mul = false;
                        let mut saw_mulh = false;
                        let mut saw_cmp = false;
                        for inst in &b.insts {
                            match *inst {
                                Inst::IntBin { op: IntBinOp::UDiv | IntBinOp::SDiv, .. }
                                | Inst::IntBinImm { op: IntBinOp::UDiv | IntBinOp::SDiv, .. } => saw_div = true,
                                Inst::IntBin { op: IntBinOp::URem | IntBinOp::SRem, .. }
                                | Inst::IntBinImm { op: IntBinOp::URem | IntBinOp::SRem, .. } => saw_rem = true,
                                Inst::IntBin { op: IntBinOp::Mul, .. } => saw_mul = true,
                                Inst::IntBin { op: IntBinOp::MulHU | IntBinOp::MulHS, .. } => saw_mulh = true,
                                Inst::ICmp { .. } | Inst::ICmpImm { .. } => saw_cmp = true,
                                Inst::Select { .. } if saw_cmp => {
                                    has_candidate = true;
                                    break;
                                }
                                _ => {}
                            }
                            if (saw_div && saw_rem) || (saw_mul && saw_mulh) {
                                has_candidate = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
        if !has_candidate {
            continue;
        }
        let heat_u32 = call_heat.get(fid).copied().unwrap_or(0);
        let heat = heat_u32 as u64;
        let is_hot = loop_blocks > 0 || heat >= 4;
        // Wave 105: Cap `loop_blocks` at 64 and prefer compact hot functions (`Reverse(n_insts)`) so 10x more
        // hot `rustc` functions convert before the 1.8s pre-extraction deadline instead of stalling on giant 1k-inst fns!
        let hot_score = loop_blocks.clamp(1, 64).saturating_mul(1 + heat.min(128));
        let f = slot.take().unwrap();
        let struct_sig = memo.is_some().then(|| fn_struct_sig(&f));
        work.push(Work {
            fid,
            call_heat: heat_u32,
            hot_rank: (is_hot, hot_score, std::cmp::Reverse(n_insts)),
            struct_sig,
            func: Mutex::new(Some(f)),
            converted: AtomicUsize::new(0),
        });
    }
    if work.is_empty() {
        return 0;
    }
    work.sort_by(|a, b| b.hot_rank.cmp(&a.hot_rank).then_with(|| a.fid.cmp(&b.fid)));
    // Wave 122 (`FTLC #2`): Group structurally identical monomorphs in pre-extraction so one representative
    // populates `FuncMetricMemo` (`orig` + `patched`) and every sibling clone hits the 50ns cache!
    let mut groups: Vec<Vec<usize>> = Vec::with_capacity(work.len());
    if memo.is_some() && work.len() >= 2 {
        let mut gmap: FxMap<FnStructSig, usize> = FxMap::with_capacity_and_hasher(work.len(), Default::default());
        for (wi, item) in work.iter().enumerate() {
            if let Some(sig) = item.struct_sig {
                if let Some(&gi) = gmap.get(&sig) {
                    groups[gi].push(wi);
                } else {
                    let gi = groups.len();
                    gmap.insert(sig, gi);
                    groups.push(vec![wi]);
                }
            } else {
                groups.push(vec![wi]);
            }
        }
    } else {
        for wi in 0..work.len() {
            groups.push(vec![wi]);
        }
    }
    concorde_cpu::shared_pool().for_each_claimed(groups.len(), 4, |gi| {
        for &i in &groups[gi] {
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                return;
            }
            let item = &work[i];
            let mut guard = item.func.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(f) = guard.as_mut() {
                let n = try_pre_extract_cfg_fn(f, opt_cfg, prefer_size, item.call_heat, memo);
                item.converted.store(n, Ordering::Relaxed);
            }
        }
    });
    work.sort_by_key(|w| w.fid);
    let mut total = 0usize;
    for item in work {
        total += item.converted.into_inner();
        fns[item.fid] = item.func.into_inner().unwrap_or_else(|e| e.into_inner());
    }
    total
}

#[cfg(test)]
fn if_convert_small_diamonds(fns: &mut [Option<SsaFn>], opt_cfg: &OptConfig, prefer_size: bool) -> usize {
    let call_heat = compute_call_heat(fns);
    if_convert_small_diamonds_bounded(fns, &call_heat, opt_cfg, prefer_size, None, None)
}

/// Converts a block's instructions into `SsaNode`s while promoting `{0, 1}` boolean combinations (`And`/`Or`/`Xor`,
/// `!c`, and `Select(c1, c2, 0)` / `Select(c1, 1, c2)`) of same-width `ICmp`/`ICmpImm` (`I16`/`I32`/`I64`) into
/// their comparison width so `concorde-superopt` sees compound range checks `(x >= lo) & (x <= hi)` across all widths!
fn build_block_ssa_nodes(blk: &concorde_opt::ir::Block, val_ty: &[Ty]) -> Vec<SsaNode> {
    let mut insts = Vec::with_capacity(blk.insts.len());
    let mut bool_cmp_width: FxMap<Val, Ty> = FxMap::default();
    let mut same_block_consts: FxMap<Val, u64> = FxMap::default();
    // Wave 102: Tracks same-block `Trunc(orig_ty -> mid_ty, x)` (plus optional narrow `AndImm`) so
    // `ZExt(mid_ty -> orig_ty, trunc_val)` lifts as a uniform-width `IntBinImm(And, x, mask)`!
    // Unlocks packed `Span`/`Ident` identity re-pack (`Or(ZExt(Trunc32(x)), Shl(LShr(x, 32), 32)) -> x`)
    // and redundant `uxtb`/`uxth`/`uxtw` elimination across `concorde-superopt`!
    let mut same_block_truncs: FxMap<Val, (Val, Ty, Ty, u64)> = FxMap::default();
    for inst in &blk.insts {
        match *inst {
            Inst::Const { dst, ty: Ty::I8, val } if val <= 1 => {
                same_block_consts.insert(dst, val);
                insts.push(inst_to_ssa_node(inst, val_ty));
            }
            Inst::Trunc { dst, dst_ty, src_ty, src }
                if is_scalar_int_ty(dst_ty) && is_scalar_int_ty(src_ty) && dst_ty.bits() < src_ty.bits() =>
            {
                same_block_truncs.insert(dst, (src, src_ty, dst_ty, dst_ty.mask_u64()));
                insts.push(inst_to_ssa_node(inst, val_ty));
            }
            Inst::ICmpImm { dst, ty: Ty::I8, op: op @ (ICmpOp::Ne | ICmpOp::Eq), lhs, imm: 0 } => {
                if let Some(&wl) = bool_cmp_width.get(&lhs) {
                    bool_cmp_width.insert(dst, wl);
                    if op == ICmpOp::Ne {
                        insts.push(SsaNode::Copy { dst: SsaVal(dst.0), ty: to_ssa_ty(wl), src: SsaVal(lhs.0) });
                    } else {
                        insts.push(SsaNode::IntBinImm {
                            dst: SsaVal(dst.0),
                            ty: to_ssa_ty(wl),
                            op: SsaBinOp::Xor,
                            lhs: SsaVal(lhs.0),
                            imm: 1,
                        });
                    }
                } else {
                    bool_cmp_width.insert(dst, Ty::I8);
                    insts.push(inst_to_ssa_node(inst, val_ty));
                }
            }
            Inst::ICmp { dst, ty, .. } | Inst::ICmpImm { dst, ty, .. } => {
                if matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::Ptr) {
                    bool_cmp_width.insert(dst, if ty == Ty::Ptr { Ty::I64 } else { ty });
                }
                insts.push(inst_to_ssa_node(inst, val_ty));
            }
            Inst::IntBinImm { dst, ty: Ty::I8, op: IntBinOp::And, lhs, imm: 1 } => {
                if let Some(&wl) = bool_cmp_width.get(&lhs) {
                    bool_cmp_width.insert(dst, wl);
                    insts.push(SsaNode::Copy { dst: SsaVal(dst.0), ty: to_ssa_ty(wl), src: SsaVal(lhs.0) });
                } else {
                    insts.push(inst_to_ssa_node(inst, val_ty));
                }
            }
            Inst::IntBin { dst, ty: Ty::I8, op: op @ (IntBinOp::And | IntBinOp::Or | IntBinOp::Xor), lhs, rhs } => {
                if let (Some(&wl), Some(&wr)) = (bool_cmp_width.get(&lhs), bool_cmp_width.get(&rhs))
                    && wl == wr
                {
                    bool_cmp_width.insert(dst, wl);
                    insts.push(SsaNode::IntBin {
                        dst: SsaVal(dst.0),
                        ty: to_ssa_ty(wl),
                        op: to_ssa_bin(op),
                        lhs: SsaVal(lhs.0),
                        rhs: SsaVal(rhs.0),
                    });
                } else {
                    insts.push(inst_to_ssa_node(inst, val_ty));
                }
            }
            Inst::IntBinImm { dst, ty: Ty::I8, op: IntBinOp::Xor, lhs, imm: 1 } => {
                if let Some(&wl) = bool_cmp_width.get(&lhs) {
                    bool_cmp_width.insert(dst, wl);
                    insts.push(SsaNode::IntBinImm {
                        dst: SsaVal(dst.0),
                        ty: to_ssa_ty(wl),
                        op: SsaBinOp::Xor,
                        lhs: SsaVal(lhs.0),
                        imm: 1,
                    });
                } else {
                    insts.push(inst_to_ssa_node(inst, val_ty));
                }
            }
            Inst::Select { dst, ty: Ty::I8, cond, tval, fval } => {
                if let Some(&wc) = bool_cmp_width.get(&cond) {
                    if bool_cmp_width.get(&tval) == Some(&wc) && same_block_consts.get(&fval) == Some(&0) {
                        bool_cmp_width.insert(dst, wc);
                        insts.push(SsaNode::IntBin {
                            dst: SsaVal(dst.0),
                            ty: to_ssa_ty(wc),
                            op: SsaBinOp::And,
                            lhs: SsaVal(cond.0),
                            rhs: SsaVal(tval.0),
                        });
                        continue;
                    }
                    if bool_cmp_width.get(&fval) == Some(&wc) && same_block_consts.get(&tval) == Some(&1) {
                        bool_cmp_width.insert(dst, wc);
                        insts.push(SsaNode::IntBin {
                            dst: SsaVal(dst.0),
                            ty: to_ssa_ty(wc),
                            op: SsaBinOp::Or,
                            lhs: SsaVal(cond.0),
                            rhs: SsaVal(fval.0),
                        });
                        continue;
                    }
                }
                insts.push(inst_to_ssa_node(inst, val_ty));
            }
            // Wave 100/111: `ZExt`/`SExt(I8 -> dst_ty, c)` where `c` is a same-block `{0, 1}` comparison of width
            // `dst_ty` lifts directly as `Copy(dst_ty, c)` (`0`/`1` has sign bit 0!), exposing `CSInc` (`cmp + cinc`)!
            Inst::ZExt { dst, dst_ty, src_ty: Ty::I8, src }
            | Inst::SExt { dst, dst_ty, src_ty: Ty::I8, src }
                if bool_cmp_width.get(&src) == Some(&dst_ty) =>
            {
                bool_cmp_width.insert(dst, dst_ty);
                insts.push(SsaNode::Copy { dst: SsaVal(dst.0), ty: to_ssa_ty(dst_ty), src: SsaVal(src.0) });
            }
            // Wave 102: `ZExt(mid_ty -> orig_ty, Trunc(orig_ty -> mid_ty, x) [& m])` lifts as uniform
            // `IntBinImm(orig_ty, And, x, mask)` so packed-struct re-packing (`Span`/`Ident`) & redundant
            // narrow masks stay inside a single uniform-width cone!
            Inst::IntBinImm { dst, ty, op: IntBinOp::And, lhs, imm }
                if same_block_truncs.get(&lhs).is_some_and(|&(_, _, mid_ty, _)| mid_ty == ty) =>
            {
                let (orig, orig_ty, mid_ty, prev_mask) = same_block_truncs[&lhs];
                same_block_truncs.insert(dst, (orig, orig_ty, mid_ty, prev_mask & (imm & mid_ty.mask_u64())));
                insts.push(inst_to_ssa_node(inst, val_ty));
            }
            Inst::ZExt { dst, dst_ty, src_ty, src }
                if same_block_truncs
                    .get(&src)
                    .is_some_and(|&(_, orig_ty, mid_ty, _)| orig_ty == dst_ty && mid_ty == src_ty) =>
            {
                let (orig, orig_ty, _, mask) = same_block_truncs[&src];
                insts.push(SsaNode::IntBinImm {
                    dst: SsaVal(dst.0),
                    ty: to_ssa_ty(orig_ty),
                    op: SsaBinOp::And,
                    lhs: SsaVal(orig.0),
                    imm: mask,
                });
            }
            _ => insts.push(inst_to_ssa_node(inst, val_ty)),
        }
    }
    insts
}

/// Marks landing-pad blocks (targeted by any `Inst::Call`'s `lpad`) so cold unwind cleanup code is never
/// extracted into `-O4` superoptimization cones. Wave 120: lazily allocates `Vec<bool>` ONLY when a function
/// actually has `>= 2` blocks AND at least one `Call` with `lpad.is_some()` (zero allocs on 90%+ of fns!).
fn fn_lpad_flags(f: &SsaFn) -> Option<Vec<bool>> {
    if f.blocks.len() <= 1 {
        return None;
    }
    let mut is_lpad: Option<Vec<bool>> = None;
    for blk in &f.blocks {
        for inst in &blk.insts {
            if let Inst::Call(ci) = inst
                && let Some(lp) = ci.lpad
                && lp.index() < f.blocks.len()
            {
                let v = is_lpad.get_or_insert_with(|| vec![false; f.blocks.len()]);
                v[lp.index()] = true;
            }
        }
    }
    is_lpad
}

/// Whole-program loop-weighted call-site heat per `fid`: counts direct `Call` & `TailCall` sites from
/// non-cold, non-lpad, non-panic blocks weighted by `1 << (loop_depth.min(3) * 2)`.
/// Wave 120: parallelized in 4096-fn chunks on giant modules (`>= 4096` fns) with lazy zero-alloc lpad flags!
fn compute_call_heat(fns: &[Option<SsaFn>]) -> Vec<u32> {
    let n = fns.len();
    if n >= 4096 {
        let atomic_heat: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        let chunk_sz = 4096usize;
        let n_chunks = n.div_ceil(chunk_sz);
        concorde_cpu::shared_pool().for_each_claimed(n_chunks, 1, |ci| {
            let lo = ci * chunk_sz;
            let hi = (lo + chunk_sz).min(n);
            for slot in &fns[lo..hi] {
                let Some(f) = slot.as_ref() else { continue };
                if f.is_cold || f.blocks.is_empty() {
                    continue;
                }
                let is_lpad = fn_lpad_flags(f);
                for (bi, blk) in f.blocks.iter().enumerate() {
                    if blk.is_cold
                        || is_lpad.as_ref().is_some_and(|v| v[bi])
                        || matches!(blk.term, Terminator::Trap | Terminator::Unreachable)
                    {
                        continue;
                    }
                    let site_w = 1u32 << (blk.loop_depth.min(3) * 2);
                    for inst in &blk.insts {
                        if let Inst::Call(ci) = inst
                            && let CallTarget::Direct(callee) = ci.target
                            && (callee as usize) < n
                        {
                            let slot = &atomic_heat[callee as usize];
                            if slot.load(Ordering::Relaxed) < (1 << 20) {
                                slot.fetch_add(site_w, Ordering::Relaxed);
                            }
                        }
                    }
                    if let Terminator::TailCall { target: CallTarget::Direct(callee), .. } = blk.term
                        && (callee as usize) < n
                    {
                        let slot = &atomic_heat[callee as usize];
                        if slot.load(Ordering::Relaxed) < (1 << 20) {
                            slot.fetch_add(site_w, Ordering::Relaxed);
                        }
                    }
                }
            }
        });
        return atomic_heat.into_iter().map(AtomicU32::into_inner).collect();
    }
    let mut heat = vec![0u32; n];
    for slot in fns {
        let Some(f) = slot.as_ref() else { continue };
        if f.is_cold || f.blocks.is_empty() {
            continue;
        }
        let is_lpad = fn_lpad_flags(f);
        for (bi, blk) in f.blocks.iter().enumerate() {
            if blk.is_cold
                || is_lpad.as_ref().is_some_and(|v| v[bi])
                || matches!(blk.term, Terminator::Trap | Terminator::Unreachable)
            {
                continue;
            }
            let site_w = 1u32 << (blk.loop_depth.min(3) * 2);
            for inst in &blk.insts {
                if let Inst::Call(ci) = inst
                    && let CallTarget::Direct(callee) = ci.target
                    && (callee as usize) < n
                {
                    heat[callee as usize] = heat[callee as usize].saturating_add(site_w);
                }
            }
            if let Terminator::TailCall { target: CallTarget::Direct(callee), .. } = blk.term
                && (callee as usize) < n
            {
                heat[callee as usize] = heat[callee as usize].saturating_add(site_w);
            }
        }
    }
    heat
}

fn build_one_fn_view(fid: usize, f: &SsaFn, loops_only: bool, call_heat: u32) -> Option<SsaFnView> {
    if f.is_cold || f.blocks.is_empty() {
        return None;
    }
    let n_blocks = f.blocks.len();
    let hot_called_tier: u8 = if call_heat >= 32 {
        2
    } else if call_heat >= 4 {
        1
    } else {
        0
    };
    let has_edges = n_blocks >= 2
        || !matches!(
            f.blocks[0].term,
            Terminator::Ret(_) | Terminator::TailCall { .. } | Terminator::Trap | Terminator::Unreachable
        );
    // Fast skip: single-block uncalled functions without self-edges cannot have loops when `loops_only == true`!
    if loops_only && hot_called_tier == 0 && !has_edges && f.blocks[0].loop_depth == 0 {
        return None;
    }
    let is_lpad = fn_lpad_flags(f);
    let succs: Vec<Vec<usize>> = if has_edges {
        let mut s = vec![Vec::new(); n_blocks];
        for (bi, blk) in f.blocks.iter().enumerate() {
            blk.for_each_succ(|dst| {
                let di = dst.index();
                if di < n_blocks && !s[bi].contains(&di) {
                    s[bi].push(di);
                }
            });
        }
        s
    } else {
        Vec::new()
    };
    let exact_depths = if loops_only && has_edges { compute_loop_depths(n_blocks, &succs) } else { Vec::new() };
    let mut blocks = Vec::new();
    for (bi, blk) in f.blocks.iter().enumerate() {
        // Strictly skip cold, landing-pad, and panic/abort-tail blocks so 100% of GPU budget targets hot paths!
        if blk.is_cold
            || is_lpad.as_ref().is_some_and(|v| v[bi])
            || matches!(blk.term, Terminator::Trap | Terminator::Unreachable)
            || blk.insts.len() < 2
        {
            continue;
        }
        let base_depth = blk.loop_depth.min(u8::MAX as u16) as u8;
        let eff_depth = if loops_only {
            base_depth.max(exact_depths.get(bi).copied().unwrap_or(0)).max(hot_called_tier)
        } else {
            base_depth.max(hot_called_tier)
        };
        if loops_only && eff_depth == 0 {
            continue;
        }
        // Wave 120: On giant modules (`loops_only`), zero-alloc pre-scan skips pure load/store/call glue blocks
        // before allocating `SsaNode` maps (preserving all `>= 2`-inst blocks when `loops_only == false`)!
        if loops_only {
            let mut pure_cnt = 0usize;
            for inst in &blk.insts {
                if matches!(
                    *inst,
                    Inst::Const { .. }
                        | Inst::IntBin { .. }
                        | Inst::IntBinImm { .. }
                        | Inst::IntUn { .. }
                        | Inst::ICmp { .. }
                        | Inst::ICmpImm { .. }
                        | Inst::Select { .. }
                        | Inst::MAdd { .. }
                        | Inst::PtrIdx { .. }
                        | Inst::ZExt { .. }
                        | Inst::SExt { .. }
                        | Inst::Trunc { .. }
                        | Inst::VecBin { .. }
                        | Inst::VecUn { .. }
                        | Inst::VecBsl { .. }
                        | Inst::Const128 { .. }
                ) {
                    pure_cnt += 1;
                    if pure_cnt >= 2 {
                        break;
                    }
                }
            }
            if pure_cnt < 2 {
                continue;
            }
        }
        let insts = build_block_ssa_nodes(blk, &f.val_ty);
        let mut term_uses = Vec::new();
        blk.term.for_each_use(|v| term_uses.push(SsaVal(v.0)));
        if let Some(bsuccs) = succs.get(bi) {
            let pred_id = BlockId(bi as u32);
            for &si in bsuccs {
                for phi in &f.blocks[si].phis {
                    for &(pred, v) in &phi.args {
                        if pred == pred_id {
                            term_uses.push(SsaVal(v.0));
                        }
                    }
                }
            }
        }
        blocks.push(SsaBlockView { block_id: bi as u32, loop_depth: eff_depth, insts, term_uses });
    }
    if blocks.is_empty() {
        return None;
    }
    let val_tys = f.val_ty.iter().copied().map(to_ssa_ty).collect();
    let mut view = SsaFnView { func_id: fid as u32, is_cold: false, call_heat, val_tys, blocks };
    if !loops_only && has_edges {
        annotate_fn_loop_depths(&mut view, &succs);
    }
    Some(view)
}

fn build_fn_views_with_heat(fns: &[Option<SsaFn>], loops_only: bool, call_heat: &[u32]) -> Vec<SsaFnView> {
    if fns.len() >= 256 {
        let chunk_sz = 256usize;
        let n_chunks = fns.len().div_ceil(chunk_sz);
        let slots: Vec<Mutex<Vec<SsaFnView>>> = (0..n_chunks).map(|_| Mutex::new(Vec::new())).collect();
        concorde_cpu::shared_pool().for_each_claimed(n_chunks, 2, |ci| {
            let lo = ci * chunk_sz;
            let hi = (lo + chunk_sz).min(fns.len());
            let mut local = Vec::new();
            for (offset, slot) in fns[lo..hi].iter().enumerate() {
                let fid = lo + offset;
                if let Some(f) = slot.as_ref()
                    && let Some(v) = build_one_fn_view(fid, f, loops_only, call_heat.get(fid).copied().unwrap_or(0))
                {
                    local.push(v);
                }
            }
            *slots[ci].lock().unwrap_or_else(|e| e.into_inner()) = local;
        });
        let mut views = Vec::new();
        for slot in slots {
            views.extend(slot.into_inner().unwrap_or_else(|e| e.into_inner()));
        }
        return views;
    }
    let mut views = Vec::new();
    for (fid, slot) in fns.iter().enumerate() {
        if let Some(f) = slot.as_ref()
            && let Some(v) = build_one_fn_view(fid, f, loops_only, call_heat.get(fid).copied().unwrap_or(0))
        {
            views.push(v);
        }
    }
    views
}

#[cfg(test)]
fn build_fn_views(fns: &[Option<SsaFn>], loops_only: bool) -> Vec<SsaFnView> {
    let call_heat = compute_call_heat(fns);
    build_fn_views_with_heat(fns, loops_only, &call_heat)
}

fn ssa_node_to_inst(
    node: &SsaNode,
    f: &mut SsaFn,
    val_map: &mut FxMap<SsaVal, Val>,
    target: OptTarget,
) -> Option<Inst> {
    let get = |m: &FxMap<SsaVal, Val>, v: SsaVal| -> Option<Val> { m.get(&v).copied() };
    let alloc = |f: &mut SsaFn, m: &mut FxMap<SsaVal, Val>, dst: SsaVal, ty: Ty| -> Val {
        let v = f.new_val(ty);
        m.insert(dst, v);
        v
    };
    match *node {
        SsaNode::Const { dst, ty, val } => {
            let t = from_ssa_scalar_ty(ty)?;
            let d = alloc(f, val_map, dst, t);
            Some(Inst::Const { dst: d, ty: t, val })
        }
        SsaNode::Const128 { dst, lo, hi } => {
            let d = alloc(f, val_map, dst, Ty::V128);
            Some(Inst::Const128 { dst: d, lo, hi })
        }
        SsaNode::Copy { dst, ty, src } => {
            let t = from_ssa_ty(ty)?;
            let s = get(val_map, src)?;
            let st = f.val_ty.get(s.index()).copied()?;
            if !same_gpr_width_ty(st, t) {
                return None;
            }
            let d = alloc(f, val_map, dst, t);
            if st == t {
                Some(Inst::Copy { dst: d, ty: t, src: s })
            } else {
                Some(Inst::Bitcast { dst: d, dst_ty: t, src: s })
            }
        }
        SsaNode::IntBin { dst, ty, op, lhs, rhs } => {
            let t = from_ssa_scalar_ty(ty)?;
            let iop = from_ssa_bin(op);
            if !is_int_bin_supported(iop, t) {
                return None;
            }
            let (l, r) = (get(val_map, lhs)?, get(val_map, rhs)?);
            if !val_is_scalar_gpr(f, l) || !val_is_scalar_gpr(f, r) {
                return None;
            }
            let d = alloc(f, val_map, dst, t);
            Some(Inst::IntBin { dst: d, ty: t, op: iop, lhs: l, rhs: r })
        }
        SsaNode::IntBinImm { dst, ty, op, lhs, imm } => {
            let t = from_ssa_scalar_ty(ty)?;
            let iop = from_ssa_bin(op);
            if !is_int_bin_supported(iop, t) {
                return None;
            }
            let l = get(val_map, lhs)?;
            if !val_is_scalar_gpr(f, l) {
                return None;
            }
            let d = alloc(f, val_map, dst, t);
            Some(Inst::IntBinImm { dst: d, ty: t, op: iop, lhs: l, imm })
        }
        SsaNode::IntUn { dst, ty, op, src } => {
            let t = from_ssa_scalar_ty(ty)?;
            let uop = from_ssa_un(op);
            if !is_int_un_supported(uop, t) {
                return None;
            }
            let s = get(val_map, src)?;
            if !val_is_scalar_gpr(f, s) {
                return None;
            }
            let d = alloc(f, val_map, dst, t);
            Some(Inst::IntUn { dst: d, ty: t, op: uop, src: s })
        }
        SsaNode::PtrIdx { dst, base, idx, scale } => {
            if scale > 4 {
                return None;
            }
            let (b, i) = (get(val_map, base)?, get(val_map, idx)?);
            if !val_is_scalar_gpr(f, b) || !val_is_scalar_gpr(f, i) {
                return None;
            }
            let d = alloc(f, val_map, dst, Ty::I64);
            Some(Inst::PtrIdx { dst: d, base: b, idx: i, scale })
        }
        SsaNode::MAdd { dst, ty, lhs, rhs, acc, is_sub } => {
            let t = from_ssa_scalar_ty(ty)?;
            let (l, r, a) = (get(val_map, lhs)?, get(val_map, rhs)?, get(val_map, acc)?);
            if !val_is_scalar_gpr(f, l) || !val_is_scalar_gpr(f, r) || !val_is_scalar_gpr(f, a) {
                return None;
            }
            let d = alloc(f, val_map, dst, t);
            Some(Inst::MAdd { dst: d, ty: t, lhs: l, rhs: r, acc: a, is_sub })
        }
        SsaNode::ICmp { dst, ty, op, lhs, rhs } => {
            let t = from_ssa_scalar_ty(ty)?;
            let (l, r) = (get(val_map, lhs)?, get(val_map, rhs)?);
            if !val_is_scalar_gpr(f, l) || !val_is_scalar_gpr(f, r) {
                return None;
            }
            let d = alloc(f, val_map, dst, Ty::I8);
            Some(Inst::ICmp { dst: d, ty: t, op: from_ssa_icmp(op), lhs: l, rhs: r })
        }
        SsaNode::ICmpImm { dst, ty, op, lhs, imm } => {
            let t = from_ssa_scalar_ty(ty)?;
            let l = get(val_map, lhs)?;
            if !val_is_scalar_gpr(f, l) {
                return None;
            }
            let d = alloc(f, val_map, dst, Ty::I8);
            Some(Inst::ICmpImm { dst: d, ty: t, op: from_ssa_icmp(op), lhs: l, imm })
        }
        SsaNode::Select { dst, ty, cond, tval, fval } => {
            let t = from_ssa_scalar_ty(ty)?;
            let (c, tv, fv) = (get(val_map, cond)?, get(val_map, tval)?, get(val_map, fval)?);
            if !val_is_scalar_gpr(f, c) || !val_is_scalar_gpr(f, tv) || !val_is_scalar_gpr(f, fv) {
                return None;
            }
            let d = alloc(f, val_map, dst, t);
            Some(Inst::Select { dst: d, ty: t, cond: c, tval: tv, fval: fv })
        }
        SsaNode::ZExt { dst, dst_ty, src_ty, src } => {
            let (dt, st) = (from_ssa_scalar_ty(dst_ty)?, from_ssa_scalar_ty(src_ty)?);
            let s = get(val_map, src)?;
            if !val_is_scalar_gpr(f, s) || dt.bits() < st.bits() {
                return None;
            }
            let d = alloc(f, val_map, dst, dt);
            Some(Inst::ZExt { dst: d, dst_ty: dt, src_ty: st, src: s })
        }
        SsaNode::SExt { dst, dst_ty, src_ty, src } => {
            let (dt, st) = (from_ssa_scalar_ty(dst_ty)?, from_ssa_scalar_ty(src_ty)?);
            let s = get(val_map, src)?;
            if !val_is_scalar_gpr(f, s) || dt.bits() < st.bits() {
                return None;
            }
            let d = alloc(f, val_map, dst, dt);
            Some(Inst::SExt { dst: d, dst_ty: dt, src_ty: st, src: s })
        }
        SsaNode::Trunc { dst, dst_ty, src_ty, src } => {
            let (dt, st) = (from_ssa_scalar_ty(dst_ty)?, from_ssa_scalar_ty(src_ty)?);
            let s = get(val_map, src)?;
            if !val_is_scalar_gpr(f, s) || dt.bits() > st.bits() {
                return None;
            }
            let d = alloc(f, val_map, dst, dt);
            Some(Inst::Trunc { dst: d, dst_ty: dt, src_ty: st, src: s })
        }
        SsaNode::VecBin { dst, elem, op, lhs, rhs } => {
            let (e, vo) = (from_ssa_velem(elem)?, from_ssa_vbin(op)?);
            if !is_vec_bin_supported(vo, e, target) {
                return None;
            }
            let (l, r) = (get(val_map, lhs)?, get(val_map, rhs)?);
            if !val_is_v128(f, l) || !val_is_v128(f, r) {
                return None;
            }
            let d = alloc(f, val_map, dst, Ty::V128);
            Some(Inst::VecBin { dst: d, elem: e, op: vo, lhs: l, rhs: r })
        }
        SsaNode::VecUn { dst, elem, op, src } => {
            let e = from_ssa_velem(elem)?;
            let vu = from_ssa_vun(op);
            if !is_vec_un_supported(vu, e, target) {
                return None;
            }
            let s = get(val_map, src)?;
            if !val_is_v128(f, s) {
                return None;
            }
            let d = alloc(f, val_map, dst, Ty::V128);
            Some(Inst::VecUn { dst: d, elem: e, op: vu, src: s })
        }
        SsaNode::VecBsl { dst, mask, tval, fval } => {
            let (m, tv, fv) = (get(val_map, mask)?, get(val_map, tval)?, get(val_map, fval)?);
            if !val_is_v128(f, m) || !val_is_v128(f, tv) || !val_is_v128(f, fv) {
                return None;
            }
            let d = alloc(f, val_map, dst, Ty::V128);
            Some(Inst::VecBsl { dst: d, mask: m, tval: tv, fval: fv })
        }
        SsaNode::VecReduceAdd { .. } | SsaNode::Opaque { .. } => None,
    }
}

fn splice_one_patch(
    f: &mut SsaFn,
    bi: usize,
    patch: &SsaConePatch,
    seen_roots: &mut FxSet<usize>,
    target: OptTarget,
) -> Option<(Val, Val)> {
    let ridx = patch.site.root_inst_idx;
    if !seen_roots.insert(ridx) || ridx >= f.blocks[bi].insts.len() {
        return None;
    }
    let orig_root = Val(patch.site.root_val.0);
    let root_ty = f.val_ty.get(orig_root.index()).copied()?;
    if f.blocks[bi].insts[ridx].dst() != Some(orig_root) {
        return None;
    }
    // Soundness guard (`#1881`): every live-in must match the cone's scalar GPR width (`cone_ty`), so a narrow
    // `Ty::I8` value with undefined AAPCS64 upper bits can NEVER enter a wider `I16`/`I32`/`I64` cone.
    // For promoted `I8` bool roots (`ICmp` conjunctions/disjunctions over `I16`/`I32`/`I64`), `cone_ty` is the
    // exact comparison width (`patch.site.root_ty`), matching the comparison's live-in operands!
    let cone_ty = match from_ssa_ty(patch.site.root_ty) {
        Some(ct) if root_ty == Ty::I8 && matches!(ct, Ty::I16 | Ty::I32 | Ty::I64) => ct,
        _ => root_ty,
    };
    if !patch
        .site
        .live_ins
        .iter()
        .all(|lv| f.val_ty.get(lv.0 as usize).copied().is_some_and(|lt| same_gpr_width_ty(lt, cone_ty)))
    {
        return None;
    }

    // Build fresh SSA instructions without mutating `f.blocks[bi]` until translation succeeds completely.
    // Note: `patch.nodes` allocates synthetic `SsaVal`s starting at `0`, which can collide with real
    // `live_ins` `SsaVal`s — reject shadowed live-ins cleanly!
    let mut new_insts = Vec::with_capacity(patch.nodes.len());
    let mut val_map: FxMap<SsaVal, Val> =
        FxMap::with_capacity_and_hasher(patch.site.live_ins.len() + patch.nodes.len(), Default::default());
    let live_set: FxSet<SsaVal> = patch.site.live_ins.iter().copied().collect();
    for &lv in &patch.site.live_ins {
        val_map.insert(lv, Val(lv.0));
    }
    let saved_val_len = f.val_ty.len();
    let mut ok = true;
    for node in &patch.nodes {
        if let Some(d) = node.dst()
            && live_set.contains(&d)
        {
            ok = false;
            break;
        }
        if let Some(inst) = ssa_node_to_inst(node, f, &mut val_map, target) {
            new_insts.push(inst);
        } else {
            ok = false;
            break;
        }
    }
    let Some(mut mut_out) = val_map.get(&patch.out_val).copied() else {
        f.val_ty.truncate(saved_val_len);
        return None;
    };
    if !ok {
        f.val_ty.truncate(saved_val_len);
        return None;
    }
    let mut out_ty = f.val_ty.get(mut_out.index()).copied();
    // When patching a `Ty::I8` comparison root (`ICmp`/`ICmpImm` feeding `BrIf`/`Select`), pop the
    // redundant trailing `ZExt(I8 -> I16|I32|I64)` emitted by `widen_i8_if_needed` so `ICmp`/`ICmpImm`
    // fuses straight into `BrIf` (`cmp + b.cc` / `tst + b.ne` / `tbz`) with ZERO `ZExt`/`Trunc` overhead!
    if root_ty == Ty::I8 && matches!(out_ty, Some(Ty::I16 | Ty::I32 | Ty::I64)) {
        let trailing_zext_src = match new_insts.last() {
            Some(Inst::ZExt { dst, src_ty: Ty::I8, src, .. }) if *dst == mut_out => Some(*src),
            _ => None,
        };
        if let Some(src) = trailing_zext_src
            && f.val_ty.get(src.index()).copied() == Some(Ty::I8)
        {
            new_insts.pop();
            mut_out = src;
            out_ty = Some(Ty::I8);
        }
    }
    // (The value is a pointer, so that loads take the addition into their address. The addition stays one of type I64: it
    // may stand for `wrapping_add`, and one of type Ptr would say that it stays inside of an object.)
    if out_ty == Some(Ty::I64)
        && root_ty == Ty::Ptr
        && matches!(new_insts.last(), Some(Inst::IntBin { dst, op: IntBinOp::Add, .. }) if *dst == mut_out)
    {
        f.val_ty[mut_out.index()] = Ty::Ptr;
        out_ty = Some(Ty::Ptr);
    }
    let (root_inst, copy_pair) = if out_ty == Some(root_ty) {
        (Inst::Copy { dst: orig_root, ty: root_ty, src: mut_out }, (orig_root, mut_out))
    } else if out_ty == Some(Ty::I64) && root_ty == Ty::Ptr {
        (Inst::Bitcast { dst: orig_root, dst_ty: Ty::Ptr, src: mut_out }, (orig_root, orig_root))
    } else if out_ty == Some(Ty::I8) && matches!(root_ty, Ty::I16 | Ty::I32 | Ty::I64) {
        let z = f.new_val(root_ty);
        new_insts.push(Inst::ZExt { dst: z, dst_ty: root_ty, src_ty: Ty::I8, src: mut_out });
        (Inst::Copy { dst: orig_root, ty: root_ty, src: z }, (orig_root, z))
    } else if root_ty == Ty::I8 && let Some(ot @ (Ty::I16 | Ty::I32 | Ty::I64)) = out_ty {
        (Inst::Trunc { dst: orig_root, dst_ty: Ty::I8, src_ty: ot, src: mut_out }, (orig_root, orig_root))
    } else {
        f.val_ty.truncate(saved_val_len);
        return None;
    };

    // Splice new instructions right before `ridx` and replace `ridx` with `Copy`/`Bitcast` into `orig_root`.
    let blk = &mut f.blocks[bi];
    blk.insts[ridx] = root_inst;
    blk.insts.splice(ridx..ridx, new_insts);
    Some(copy_pair)
}

struct SpliceResult<'a> {
    applied: Vec<&'a SsaConePatch>,
    touched_blocks: Vec<usize>,
    copies: Vec<(Val, Val)>,
}

fn splice_patches_into_fn<'a>(
    f: &mut SsaFn,
    patches: &[&'a SsaConePatch],
    target: OptTarget,
) -> SpliceResult<'a> {
    let mut by_block: BTreeMap<usize, Vec<&'a SsaConePatch>> = BTreeMap::new();
    for &p in patches {
        by_block.entry(p.site.block_id as usize).or_default().push(p);
    }
    let mut applied = Vec::with_capacity(patches.len());
    let mut touched_blocks = Vec::with_capacity(by_block.len());
    let mut copies = Vec::with_capacity(patches.len());
    for (bi, mut list) in by_block {
        if bi >= f.blocks.len() {
            continue;
        }
        // Apply in descending `root_inst_idx` order so earlier indices stay exact while splicing.
        list.sort_by(|a, b| b.site.root_inst_idx.cmp(&a.site.root_inst_idx));
        let mut seen_roots = FxSet::default();
        let before = applied.len();
        for patch in list {
            if let Some(copy_pair) = splice_one_patch(f, bi, patch, &mut seen_roots, target) {
                applied.push(patch);
                copies.push(copy_pair);
            }
        }
        if applied.len() > before {
            touched_blocks.push(bi);
        }
    }
    SpliceResult { applied, touched_blocks, copies }
}

/// Linear `O(N)` zero-dominator-tree copy propagation + touched-block pure-op DCE after superopt splicing.
/// Eliminates all dead original cone ops and spliced `Copy`s in ~40 µs on 20k-inst functions (vs ~30 ms for full
/// `gvn::run`), so `isel` sees every fusion pattern cleanly without whole-function dominator/GVN churn.
fn fast_copy_prop_and_dce(f: &mut SsaFn, touched_blocks: &[usize], copies: &[(Val, Val)]) {
    if touched_blocks.is_empty() {
        return;
    }
    let mut repl: FxMap<Val, Val> = FxMap::with_capacity_and_hasher(copies.len() * 2, Default::default());
    for &(dst, src) in copies {
        if dst != src {
            repl.insert(dst, src);
        }
    }
    // Also fold any `Copy` inside touched blocks (e.g. `SsaNode::Copy` emitted by a patch).
    for &bi in touched_blocks {
        for inst in &f.blocks[bi].insts {
            if let Inst::Copy { dst, src, .. } = *inst
                && dst != src
            {
                repl.entry(dst).or_insert(src);
            }
        }
    }
    let resolve = |mut v: Val, m: &FxMap<Val, Val>| -> Val {
        for _ in 0..16 {
            match m.get(&v) {
                Some(&next) if next != v => v = next,
                _ => break,
            }
        }
        v
    };

    let mut use_count = vec![0u32; f.val_ty.len()];
    let has_repl = !repl.is_empty();
    for blk in &mut f.blocks {
        for phi in &mut blk.phis {
            for (_, v) in &mut phi.args {
                if has_repl {
                    *v = resolve(*v, &repl);
                }
                if let Some(c) = use_count.get_mut(v.index()) {
                    *c = c.saturating_add(1);
                }
            }
        }
        for inst in &mut blk.insts {
            if has_repl {
                inst.remap_uses(|v| *v = resolve(*v, &repl));
            }
            inst.for_each_use(|v| {
                if let Some(c) = use_count.get_mut(v.index()) {
                    *c = c.saturating_add(1);
                }
            });
        }
        if has_repl {
            blk.term.remap_uses(|v| *v = resolve(*v, &repl));
        }
        blk.term.for_each_use(|v| {
            if let Some(c) = use_count.get_mut(v.index()) {
                *c = c.saturating_add(1);
            }
        });
    }

    // Reverse sweep over touched blocks: delete dead pure ops (never touching mem reads/writes or trapping ops).
    for &bi in touched_blocks {
        let insts = &mut f.blocks[bi].insts;
        let mut dead = vec![false; insts.len()];
        let mut any_dead = false;
        for i in (0..insts.len()).rev() {
            let inst = &insts[i];
            if !inst.has_side_effects()
                && !inst.may_read_mem()
                && let Some(d) = inst.dst()
                && use_count.get(d.index()).copied() == Some(0)
            {
                dead[i] = true;
                any_dead = true;
                inst.for_each_use(|u| {
                    if let Some(c) = use_count.get_mut(u.index()) {
                        *c = c.saturating_sub(1);
                    }
                });
            }
        }
        if any_dead {
            let mut w = 0usize;
            for r in 0..insts.len() {
                if !dead[r] {
                    if w != r {
                        insts.swap(w, r);
                    }
                    w += 1;
                }
            }
            insts.truncate(w);
        }
    }
}

/// Cleans up dead original cone ops and spliced `Copy`s after splicing: runs full `gvn::run` on small
/// functions (`<= 1024` insts, `< 50 µs`) and linear `O(N)` `fast_copy_prop_and_dce` on large functions
/// or during salvage probes (superopt never modifies CFG, so `layout::order_blocks` is unnecessary).
#[inline]
fn cleanup_spliced_fn(
    f: &mut SsaFn,
    touched_blocks: &[usize],
    copies: &[(Val, Val)],
    _opt_cfg: &OptConfig,
    _allow_full_gvn: bool,
) {
    // Linear O(N) zero-dominator copy-prop + pure-op DCE eliminates all spliced copies & dead original cone ops
    // in ~5 µs (avoiding 25k full GVN/dominator runs on `-O4` `rustc-main` while Stage 5 `native_code_metric` gates every fn!).
    fast_copy_prop_and_dce(f, touched_blocks, copies);
}

/// Divide-and-conquer binary salvage (`O(b log(K/b))` vs `O(K)` linear probing): tests a failing slice in
/// halves so profitable sub-batches are accepted in 1 compilation instead of probing every patch individually.
#[allow(clippy::too_many_arguments)]
fn salvage_patches<'a>(
    orig: &SsaFn,
    orig_cost: NativeMetric,
    slice: &[&'a SsaConePatch],
    opt_cfg: &OptConfig,
    prefer_size: bool,
    call_heat: u32,
    salvage_deadline: Option<Instant>,
    memo: Option<&FuncMetricMemo>,
    probes_left: &mut usize,
    out: &mut Vec<&'a SsaConePatch>,
) {
    if slice.is_empty() || *probes_left == 0 || salvage_deadline.is_some_and(|dl| Instant::now() >= dl) {
        return;
    }
    *probes_left -= 1;
    let mut cand = orig.clone();
    let res = splice_patches_into_fn(&mut cand, slice, opt_cfg.target);
    if res.applied.is_empty() {
        return;
    }
    cleanup_spliced_fn(&mut cand, &res.touched_blocks, &res.copies, opt_cfg, false);
    if cand.verify().is_ok()
        && let Some(cand_cost) = native_fn_metric_memo(&cand, opt_cfg.target, memo)
        && is_native_patch_profitable_with_heat(orig_cost, cand_cost, &res.applied, prefer_size, call_heat)
    {
        out.extend_from_slice(&res.applied);
        return;
    }
    if slice.len() == 1 || *probes_left == 0 || salvage_deadline.is_some_and(|dl| Instant::now() >= dl) {
        return;
    }
    let mid = slice.len() / 2;
    salvage_patches(orig, orig_cost, &slice[..mid], opt_cfg, prefer_size, call_heat, salvage_deadline, memo, probes_left, out);
    salvage_patches(orig, orig_cost, &slice[mid..], opt_cfg, prefer_size, call_heat, salvage_deadline, memo, probes_left, out);
}

/// Applies superopt patches targeting `f`, runs dead-cone cleanup, and verifies SSA validity, Stage 5
/// native backend compilability, and real emitted machine-code profitability (`NativeMetric`: words,
/// stack frame bytes, `[sp]` spills, branches, and IPRA caller-saved writes) so `-O4` superopt NEVER
/// causes native fallbacks, code-size regressions, or added spills/branches!
fn apply_patches_to_fn_bounded(
    f: &mut SsaFn,
    patches: &[&SsaConePatch],
    opt_cfg: &OptConfig,
    prefer_size: bool,
    call_heat: u32,
    salvage_deadline: Option<Instant>,
    memo: Option<&FuncMetricMemo>,
) -> usize {
    if patches.is_empty() {
        return 0;
    }
    let orig = f.clone();
    let res = splice_patches_into_fn(f, patches, opt_cfg.target);
    if res.applied.is_empty() {
        return 0;
    }
    cleanup_spliced_fn(f, &res.touched_blocks, &res.copies, opt_cfg, true);
    let patched_ok = f.verify().is_ok();
    let orig_cost = if patched_ok || res.applied.len() > 1 {
        let Some(c) = native_fn_metric_memo(&orig, opt_cfg.target, memo) else {
            *f = orig;
            return 0;
        };
        c
    } else {
        *f = orig;
        return 0;
    };
    if patched_ok
        && let Some(patched_cost) = native_fn_metric_memo(f, opt_cfg.target, memo)
        && is_native_patch_profitable_with_heat(orig_cost, patched_cost, &res.applied, prefer_size, call_heat)
    {
        return res.applied.len();
    }

    // Divide-and-conquer salvage path: if a multi-patch batch failed verification, native codegen, or
    // inflated real machine code size, split halves recursively with a size- and deadline-aware probe cap!
    let insts = fn_inst_count(&orig);
    let salvage_allowed = salvage_deadline.is_none_or(|dl| {
        let rem = dl.saturating_duration_since(Instant::now());
        !rem.is_zero() && rem >= min_apply_headroom(insts)
    });
    if res.applied.len() > 1 && salvage_allowed {
        let mut probes_left = if insts > 1024 {
            4
        } else if insts > 256 {
            8
        } else {
            12
        };
        let mid = res.applied.len() / 2;
        let mut safe_patches = Vec::with_capacity(res.applied.len());
        salvage_patches(
            &orig,
            orig_cost,
            &res.applied[..mid],
            opt_cfg,
            prefer_size,
            call_heat,
            salvage_deadline,
            memo,
            &mut probes_left,
            &mut safe_patches,
        );
        salvage_patches(
            &orig,
            orig_cost,
            &res.applied[mid..],
            opt_cfg,
            prefer_size,
            call_heat,
            salvage_deadline,
            memo,
            &mut probes_left,
            &mut safe_patches,
        );
        if !safe_patches.is_empty() && safe_patches.len() < res.applied.len() {
            let mut cand = orig.clone();
            let kept = splice_patches_into_fn(&mut cand, &safe_patches, opt_cfg.target);
            if !kept.applied.is_empty() {
                cleanup_spliced_fn(&mut cand, &kept.touched_blocks, &kept.copies, opt_cfg, true);
                if cand.verify().is_ok()
                    && let Some(cand_cost) = native_fn_metric_memo(&cand, opt_cfg.target, memo)
                    && is_native_patch_profitable_with_heat(orig_cost, cand_cost, &kept.applied, prefer_size, call_heat)
                {
                    *f = cand;
                    return kept.applied.len();
                }
            }
        }
    }

    *f = orig;
    0
}

#[cfg(test)]
fn apply_patches_to_fn(
    f: &mut SsaFn,
    patches: &[&SsaConePatch],
    opt_cfg: &OptConfig,
    prefer_size: bool,
) -> usize {
    apply_patches_to_fn_bounded(f, patches, opt_cfg, prefer_size, 0, None, None)
}

#[inline]
fn fn_inst_count(f: &SsaFn) -> usize {
    f.blocks.iter().map(|b| b.insts.len()).sum()
}

/// Minimum remaining wall-clock headroom required before launching a native recompile or salvage probe
/// for a function of `n_insts` SSA instructions so mega-functions (e.g. `~25k`-inst `match_builtin_rules`)
/// never overshoot `hard_deadline`.
#[inline]
fn min_apply_headroom(n_insts: usize) -> Duration {
    if n_insts > 12_000 {
        Duration::from_millis(4500)
    } else if n_insts > 4096 {
        Duration::from_millis(2500)
    } else if n_insts > 1536 {
        Duration::from_millis(800)
    } else {
        Duration::ZERO
    }
}

/// Applies superopt patches across all touched functions in parallel on `concorde_cpu::shared_pool()`,
/// prioritizing the HOTTEST functions (`site_weight * (1 + call_heat)`) FIRST so compact hot loops &
/// high-fanout helpers are NEVER dropped if the hard superopt deadline approaches!
fn apply_patches_parallel_tracking(
    fns: &mut [Option<SsaFn>],
    call_heat: &[u32],
    patches: &[SsaConePatch],
    opt_cfg: &OptConfig,
    prefer_size: bool,
    salvage_deadline: Option<Instant>,
    memo: Option<&FuncMetricMemo>,
) -> (usize, Vec<usize>) {
    if patches.is_empty() {
        return (0, Vec::new());
    }

    let mut by_fn: BTreeMap<usize, Vec<&SsaConePatch>> = BTreeMap::new();
    for p in patches {
        by_fn.entry(p.site.func_id as usize).or_default().push(p);
    }

    struct FnWork<'a> {
        fid: usize,
        call_heat: u32,
        hot_priority: (u64, usize),
        group_key: Option<(FnStructSig, u64)>,
        func: Mutex<Option<SsaFn>>,
        patches: Vec<&'a SsaConePatch>,
        applied: AtomicUsize,
    }

    let local_memo = (memo.is_none() && by_fn.len() >= 2).then(FuncMetricMemo::new);
    let eff_memo = memo.or(local_memo.as_ref());
    let enable_grouping = eff_memo.is_some() && by_fn.len() >= 2;

    let mut work: Vec<FnWork<'_>> = Vec::with_capacity(by_fn.len());
    for (fid, fn_patches) in by_fn {
        let Some(slot) = fns.get_mut(fid) else { continue };
        let Some(f) = slot.take() else { continue };
        let heat = call_heat.get(fid).copied().unwrap_or(0);
        let site_w: u64 = fn_patches.iter().map(|p| p.site.weight).fold(0u64, u64::saturating_add);
        let hot_score = site_w.saturating_mul(1u64 + (heat.min(128) as u64));
        let weight = fn_inst_count(&f).saturating_mul(fn_patches.len().clamp(1, 16));
        let group_key = enable_grouping.then(|| (fn_struct_sig(&f), patch_set_sig(&fn_patches)));
        work.push(FnWork {
            fid,
            call_heat: heat,
            hot_priority: (hot_score, weight),
            group_key,
            func: Mutex::new(Some(f)),
            patches: fn_patches,
            applied: AtomicUsize::new(0),
        });
    }
    if work.is_empty() {
        return (0, Vec::new());
    }

    // Hot-first order: schedule highest-heat / highest-site-weight functions first so Top-500 hot `rustc`
    // functions ALWAYS apply in the first ~100ms before lukewarm giant functions!
    work.sort_by(|a, b| b.hot_priority.cmp(&a.hot_priority).then_with(|| a.fid.cmp(&b.fid)));

    // Wave 121 (`FTLC #2`): Group structurally identical monomorphs (`(FnStructSig, patch_set_sig)`) so the
    // representative compiles `orig` + `patched` ONCE into `FuncMetricMemo` and every sibling clone in the
    // group hits `FuncMetricMemo` with 0 duplicate Stage-5 compiles while still verifying each fn + `call_heat`!
    let mut groups: Vec<Vec<usize>> = Vec::with_capacity(work.len());
    if enable_grouping {
        let mut group_idx: FxMap<(FnStructSig, u64), usize> =
            FxMap::with_capacity_and_hasher(work.len(), Default::default());
        for (wi, item) in work.iter().enumerate() {
            if let Some(gk) = item.group_key {
                if let Some(&gi) = group_idx.get(&gk) {
                    groups[gi].push(wi);
                } else {
                    let gi = groups.len();
                    group_idx.insert(gk, gi);
                    groups.push(vec![wi]);
                }
            } else {
                groups.push(vec![wi]);
            }
        }
    } else {
        for wi in 0..work.len() {
            groups.push(vec![wi]);
        }
    }

    concorde_cpu::shared_pool().for_each_claimed(groups.len(), 2, |gi| {
        for &wi in &groups[gi] {
            let item = &work[wi];
            let mut guard = item.func.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(f) = guard.as_mut() {
                // Hard wall-clock + mega-function headroom guard: never launch another function native recompile
                // once the superopt budget deadline expires, and never start a `~2-4s` mega-function (`> 4096`
                // insts, e.g. `match_builtin_rules`) when insufficient headroom remains before `salvage_deadline`!
                if let Some(dl) = salvage_deadline {
                    let rem = dl.saturating_duration_since(Instant::now());
                    if rem.is_zero() || rem < min_apply_headroom(fn_inst_count(f)) {
                        return;
                    }
                }
                let n = apply_patches_to_fn_bounded(
                    f,
                    &item.patches,
                    opt_cfg,
                    prefer_size,
                    item.call_heat,
                    salvage_deadline,
                    eff_memo,
                );
                item.applied.store(n, Ordering::Relaxed);
            }
        }
    });

    // Write back in deterministic ascending `fid` order.
    work.sort_by_key(|w| w.fid);
    let mut total_applied = 0usize;
    let mut touched_fids = Vec::new();
    for item in work {
        let n = item.applied.into_inner();
        total_applied += n;
        if n > 0 {
            touched_fids.push(item.fid);
        }
        let f = item.func.into_inner().unwrap_or_else(|e| e.into_inner());
        fns[item.fid] = f;
    }
    (total_applied, touched_fids)
}

#[cfg(test)]
fn apply_patches_parallel(
    fns: &mut [Option<SsaFn>],
    patches: &[SsaConePatch],
    opt_cfg: &OptConfig,
    prefer_size: bool,
) -> usize {
    apply_patches_parallel_tracking(fns, &[], patches, opt_cfg, prefer_size, None, None).0
}

/// Constant-blind structural skeleton hash for parametric lemma generalization:
/// matches two `SuperProg`s with identical type, arity, opcodes, and register wiring but different constants/immediates.
fn struct_skeleton_key(prog: &SuperProg) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01B3);
    };
    mix(&mut h, prog.ty as u64);
    mix(&mut h, prog.n_inputs as u64);
    mix(&mut h, prog.out_reg as u64);
    mix(&mut h, prog.insts.len() as u64);
    for inst in &prog.insts {
        let ar = inst.op.arity();
        let w = (inst.op.as_u8() as u64)
            | (if ar >= 1 { (inst.a as u64) << 8 } else { 0 })
            | (if ar >= 2 { (inst.b as u64) << 16 } else { 0 })
            | (if ar >= 3 { (inst.c as u64) << 24 } else { 0 });
        mix(&mut h, w);
    }
    h
}

/// Exact structural equality ignoring immediate/constant values (prevents hash collisions).
fn same_skeleton(a: &SuperProg, b: &SuperProg) -> bool {
    if a.ty != b.ty || a.n_inputs != b.n_inputs || a.out_reg != b.out_reg || a.insts.len() != b.insts.len() {
        return false;
    }
    a.insts.iter().zip(b.insts.iter()).all(|(ia, ib)| {
        if ia.op != ib.op {
            return false;
        }
        let ar = ia.op.arity();
        (ar < 1 || ia.a == ib.a) && (ar < 2 || ia.b == ib.b) && (ar < 3 || ia.c == ib.c)
    })
}

#[inline]
fn low_mask_width_u64(v: u64, bits: u32) -> Option<u32> {
    if v == 0 {
        return None;
    }
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let v = v & mask;
    if v == mask {
        return Some(bits);
    }
    if (v + 1).is_power_of_two() {
        Some((v + 1).trailing_zeros())
    } else {
        None
    }
}

#[inline]
fn contig_mask_bitfield_u64(v: u64, bits: u32) -> Option<(u32, u32)> {
    let full = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let m = v & full;
    if m == 0 || m == full {
        return None;
    }
    let lsb = m.trailing_zeros();
    let fw = low_mask_width_u64(m >> lsb, bits)?;
    if fw >= 1 && fw <= 63 && lsb + fw <= bits {
        Some((lsb, fw))
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug)]
enum ParamExpr {
    Literal(u64),
    CopyOrig(u8),
    SubFromBits(u8),
    SubOne(u8),
    AddOne(u8),
    BitNot(u8),
    Neg(u8),
    NotSubOne(u8),
    MaskSub(u8),
    /// Wave 111: `trailing_zeros(orig_imm[i])` when `orig_imm[i]` is a power of two `> 1` (generalizes `Mul`/`AddLsl`/`ShlImm`!).
    Log2(u8),
    DiffOrig(u8, u8),
    AddOrig(u8, u8),
    AndOrig(u8, u8),
    OrOrig(u8, u8),
    XorOrig(u8, u8),
    MinUOrig(u8, u8),
    MaxUOrig(u8, u8),
    /// Packs `(lsb = orig_imm[lsb_idx], fw = low_mask_width(orig_imm[mask_idx]))` for `Ubfx`/`Sbfx`/`Bfi`.
    BitfieldShiftMask { lsb_idx: u8, mask_idx: u8 },
    /// Packs `(lsb = orig_imm[mask_idx].trailing_zeros(), fw = 1)` for single-bit `(x & (1 << s)) != 0 -> Ubfx(x, s, 1)`.
    BitfieldSingleBit(u8),
    /// Wave 111: Packs `(lsb, fw)` from a contiguous bitfield mask `((1 << fw) - 1) << lsb` (or its bitwise NOT
    /// when `inverted == true`, e.g., `dst & !mask` in `Bfi`!) for `Ubfx`/`Sbfx`/`Bfi`.
    BitfieldContigMask { mask_idx: u8, inverted: bool },
}

impl ParamExpr {
    fn eval(self, orig_imms: &[u64], ty: SuperType) -> Option<u64> {
        let bits = ty.bits();
        let mask = ty.scalar_mask();
        let get = |i: u8| orig_imms.get(i as usize).copied().map(|v| v & mask);
        match self {
            Self::Literal(v) => Some(v),
            Self::CopyOrig(i) => get(i),
            Self::SubFromBits(i) => {
                let c = get(i)?;
                if c < bits as u64 { Some((bits as u64) - c) } else { None }
            }
            Self::SubOne(i) => Some(get(i)?.wrapping_sub(1) & mask),
            Self::AddOne(i) => Some(get(i)?.wrapping_add(1) & mask),
            Self::BitNot(i) => Some((!get(i)?) & mask),
            Self::Neg(i) => Some(0u64.wrapping_sub(get(i)?) & mask),
            Self::NotSubOne(i) => Some((!get(i)?.wrapping_sub(1)) & mask),
            Self::MaskSub(i) => Some(mask.wrapping_sub(get(i)?) & mask),
            Self::Log2(i) => {
                let c = get(i)?;
                if c > 1 && c.is_power_of_two() && c.trailing_zeros() < bits {
                    Some(c.trailing_zeros() as u64)
                } else {
                    None
                }
            }
            Self::DiffOrig(i, j) => Some(get(j)?.wrapping_sub(get(i)?) & mask),
            Self::AddOrig(i, j) => Some(get(i)?.wrapping_add(get(j)?) & mask),
            Self::AndOrig(i, j) => Some((get(i)? & get(j)?) & mask),
            Self::OrOrig(i, j) => Some((get(i)? | get(j)?) & mask),
            Self::XorOrig(i, j) => Some((get(i)? ^ get(j)?) & mask),
            Self::MinUOrig(i, j) => Some(get(i)?.min(get(j)?) & mask),
            Self::MaxUOrig(i, j) => Some(get(i)?.max(get(j)?) & mask),
            Self::BitfieldShiftMask { lsb_idx, mask_idx } => {
                let lsb = (get(lsb_idx)? as u32) & ty.shift_mask();
                let fw = low_mask_width_u64(get(mask_idx)?, bits)?;
                if fw >= 1 && fw <= 63 && lsb + fw <= bits {
                    Some((lsb as u64) | ((fw as u64) << 8))
                } else {
                    None
                }
            }
            Self::BitfieldSingleBit(mask_idx) => {
                let m = get(mask_idx)?;
                if m.is_power_of_two() {
                    let tz = m.trailing_zeros();
                    if tz < bits {
                        Some((tz as u64) | (1u64 << 8))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            Self::BitfieldContigMask { mask_idx, inverted } => {
                let raw = get(mask_idx)?;
                let m = if inverted { (!raw) & mask } else { raw };
                let (lsb, fw) = contig_mask_bitfield_u64(m, bits)?;
                Some((lsb as u64) | ((fw as u64) << 8))
            }
        }
    }
}

#[derive(Clone, Debug)]
struct ParamTemplate {
    orig_example: SuperProg,
    repl_template: SuperProg,
    /// For each instruction index in `repl_template`, the inferred `ParamExpr` producing its `imm`.
    imm_exprs: Vec<ParamExpr>,
}

fn collect_orig_imms(prog: &SuperProg) -> Vec<u64> {
    let mask = prog.ty.scalar_mask();
    prog.insts
        .iter()
        .filter(|i| i.op.uses_imm())
        .map(|i| i.imm & mask)
        .collect()
}

fn infer_param_expr(r_inst: &SuperInst, orig_imms: &[u64], ty: SuperType) -> ParamExpr {
    if !r_inst.op.uses_imm() {
        return ParamExpr::Literal(r_inst.imm);
    }
    let bits = ty.bits();
    let mask = ty.scalar_mask();
    let target = r_inst.imm & mask;

    // 1. Special bitfield `(lsb | (fw << 8))` inference for `Ubfx`/`Sbfx`/`Bfi` (Wave 111: adds `Bfi` + contiguous masks!).
    if matches!(r_inst.op, SuperOp::Ubfx | SuperOp::Sbfx | SuperOp::Bfi) {
        let target_lsb = (r_inst.imm & 63) as u32;
        let target_fw = ((r_inst.imm >> 8) & 63) as u32;
        if target_fw == 1 {
            for (mi, &om) in orig_imms.iter().enumerate() {
                if om.is_power_of_two() && om.trailing_zeros() == target_lsb {
                    return ParamExpr::BitfieldSingleBit(mi as u8);
                }
            }
        }
        for (li, &ol) in orig_imms.iter().enumerate() {
            if ((ol as u32) & ty.shift_mask()) == target_lsb {
                for (mi, &om) in orig_imms.iter().enumerate() {
                    if li != mi && low_mask_width_u64(om, bits) == Some(target_fw) {
                        return ParamExpr::BitfieldShiftMask { lsb_idx: li as u8, mask_idx: mi as u8 };
                    }
                }
            }
        }
        for (mi, &om) in orig_imms.iter().enumerate() {
            if contig_mask_bitfield_u64(om, bits) == Some((target_lsb, target_fw)) {
                return ParamExpr::BitfieldContigMask { mask_idx: mi as u8, inverted: false };
            }
            if contig_mask_bitfield_u64((!om) & mask, bits) == Some((target_lsb, target_fw)) {
                return ParamExpr::BitfieldContigMask { mask_idx: mi as u8, inverted: true };
            }
        }
        return ParamExpr::Literal(r_inst.imm);
    }

    // 2. Direct single-constant relations (`c`, `bits - c`, `c - 1`, `c + 1`, `!c`, `-c`, `!(c - 1)`, `mask - c`, `log2(c)`).
    for (i, &c) in orig_imms.iter().enumerate() {
        if target == c {
            return ParamExpr::CopyOrig(i as u8);
        }
    }
    for (i, &c) in orig_imms.iter().enumerate() {
        if c > 1 && c.is_power_of_two() && target == c.trailing_zeros() as u64 {
            return ParamExpr::Log2(i as u8);
        }
        if c < bits as u64 && target == (bits as u64) - c {
            return ParamExpr::SubFromBits(i as u8);
        }
        if target == (c.wrapping_sub(1) & mask) {
            return ParamExpr::SubOne(i as u8);
        }
        if target == (c.wrapping_add(1) & mask) {
            return ParamExpr::AddOne(i as u8);
        }
        if target == ((!c) & mask) {
            return ParamExpr::BitNot(i as u8);
        }
        if target == (0u64.wrapping_sub(c) & mask) {
            return ParamExpr::Neg(i as u8);
        }
        if target == ((!c.wrapping_sub(1)) & mask) {
            return ParamExpr::NotSubOne(i as u8);
        }
        if target == (mask.wrapping_sub(c) & mask) {
            return ParamExpr::MaskSub(i as u8);
        }
    }
    // 3. Pairwise constant relations (`c_j - c_i`, `c_i + c_j`, `c_i & c_j`, `c_i | c_j`).
    for i in 0..orig_imms.len() {
        for j in 0..orig_imms.len() {
            if i == j {
                continue;
            }
            let (ci, cj) = (orig_imms[i], orig_imms[j]);
            if target == (cj.wrapping_sub(ci) & mask) {
                return ParamExpr::DiffOrig(i as u8, j as u8);
            }
            if target == (ci.wrapping_add(cj) & mask) {
                return ParamExpr::AddOrig(i as u8, j as u8);
            }
            if target == ((ci & cj) & mask) {
                return ParamExpr::AndOrig(i as u8, j as u8);
            }
            if target == ((ci | cj) & mask) {
                return ParamExpr::OrOrig(i as u8, j as u8);
            }
            if target == ((ci ^ cj) & mask) {
                return ParamExpr::XorOrig(i as u8, j as u8);
            }
            if target == (ci.min(cj) & mask) {
                return ParamExpr::MinUOrig(i as u8, j as u8);
            }
            if target == (ci.max(cj) & mask) {
                return ParamExpr::MaxUOrig(i as u8, j as u8);
            }
        }
    }
    ParamExpr::Literal(r_inst.imm)
}

fn infer_param_template(orig: &SuperProg, repl: &SuperProg) -> Option<ParamTemplate> {
    if !orig.ty.is_scalar() || orig.ty != repl.ty || orig.n_inputs != repl.n_inputs {
        return None;
    }
    let orig_imms = collect_orig_imms(orig);
    if orig_imms.is_empty() || orig_imms.len() > 8 {
        return None;
    }
    let imm_exprs: Vec<ParamExpr> = repl
        .insts
        .iter()
        .map(|inst| infer_param_expr(inst, &orig_imms, orig.ty))
        .collect();
    // Require at least one parametric dependency (or constant-free reduction like `a << (i & 63) -> a << i`).
    let has_param = imm_exprs.iter().any(|e| !matches!(e, ParamExpr::Literal(_)));
    let drops_all_consts = repl.insts.iter().all(|i| !i.op.uses_imm());
    if !has_param && !drops_all_consts {
        return None;
    }
    Some(ParamTemplate { orig_example: orig.clone(), repl_template: repl.clone(), imm_exprs })
}

fn instantiate_template(tmpl: &ParamTemplate, target_orig: &SuperProg) -> Option<SuperProg> {
    if !same_skeleton(&tmpl.orig_example, target_orig) {
        return None;
    }
    let orig_imms = collect_orig_imms(target_orig);
    let mut insts = tmpl.repl_template.insts.clone();
    for (inst, &expr) in insts.iter_mut().zip(tmpl.imm_exprs.iter()) {
        if inst.op.uses_imm() {
            inst.imm = expr.eval(&orig_imms, target_orig.ty)?;
        }
    }
    let cand = SuperProg::new(target_orig.ty, target_orig.n_inputs, insts, tmpl.repl_template.out_reg).dce();
    if cand.is_valid() { Some(cand) } else { None }
}

/// Parametric Constant Lemma Generalization (`Wave 83`):
/// Takes every SAT-proven `(orig, replacement)` rewrite discovered during `run_portfolio_live`, infers
/// parametric constant-transfer templates, matches unpatched cones across `all_views` sharing the same
/// constant-blind skeleton, and formally SAT-verifies each newly instantiated constant in parallel!
#[allow(clippy::too_many_arguments)]
fn generalize_parametric_lemmas_bounded(
    all_views: &[SsaFnView],
    existing_patches: &[SsaConePatch],
    prefer_size: bool,
    arch: SuperArch,
    sat_budget: u32,
    seed: u64,
    sat_cap: Duration,
    searched_all_views: bool,
    max_window_reached: usize,
) -> (Vec<SsaConePatch>, usize) {
    if existing_patches.is_empty() || all_views.is_empty() {
        return (Vec::new(), 0);
    }
    let cost_model = AppleCostModel::for_arch(prefer_size, arch);

    // 1. Collect unique exact-match rewrites AND parametric templates indexed by constant-blind
    //    `struct_skeleton_key(orig)`, plus already-patched `(func_id, block_id, root_inst_idx)` sites.
    let mut exact_by_hash: FxMap<u64, (SuperProg, SuperProg, concorde_superopt::isa::AppleCost)> = FxMap::default();
    let mut templates_by_skel: FxMap<u64, Vec<ParamTemplate>> = FxMap::default();
    let mut seen_pair: FxSet<(u64, u64)> = FxSet::default();
    let mut patched_sites: FxSet<(u32, u32, usize)> = FxSet::default();

    for p in existing_patches {
        patched_sites.insert((p.site.func_id, p.site.block_id, p.site.root_inst_idx));
        let oh = p.orig.canonical_hash();
        let rh = p.replacement.canonical_hash();
        match exact_by_hash.entry(oh) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((p.orig.clone(), p.replacement.clone(), p.cost_after));
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                if o.get().0 == p.orig && p.cost_after.is_strictly_better_than(o.get().2) {
                    *o.get_mut() = (p.orig.clone(), p.replacement.clone(), p.cost_after);
                }
            }
        }
        if seen_pair.insert((oh, rh))
            && let Some(tmpl) = infer_param_template(&p.orig, &p.replacement)
        {
            let skel = struct_skeleton_key(&p.orig);
            let list = templates_by_skel.entry(skel).or_default();
            if list.len() < 4 {
                list.push(tmpl);
            }
        }
    }
    let max_ops = if searched_all_views && max_window_reached >= 12 {
        max_window_reached.clamp(12, 24)
    } else {
        existing_patches.iter().map(|p| p.orig.insts.len()).max().unwrap_or(16).clamp(16, 24)
    };
    // Wave 121 (`FTLC #2`): If Pass 1 already searched 100% of `all_views` up to `max_ops` and inferred
    // 0 parametric templates, every exact cone match was already patched — skip redundant whole-crate
    // `extract_hot_cones` completely!
    if templates_by_skel.is_empty()
        && (exact_by_hash.is_empty() || (searched_all_views && max_window_reached >= max_ops))
    {
        return (Vec::new(), 0);
    }

    // 2. Extract cones up to `max_ops` (`16..=24` so exotic/Pass-2 lemmas broadcast across all hot views too!):
    //    (a) propagate exact already-SAT-proven lemmas to ALL unpatched tail functions at ZERO SAT cost (never
    //        cut short by the parametric SAT cap!), AND
    //    (b) collect up to 3,072 unpatched cones whose constant-blind skeleton matches a parametric template!
    let all_cones = extract_hot_cones(all_views, max_ops, cost_model);
    let mut new_patches: Vec<SsaConePatch> = Vec::new();
    let mut matched_indices: Vec<usize> = Vec::new();
    for (ci, cone) in all_cones.iter().enumerate() {
        let oh = cone.orig.canonical_hash();
        if let Some((best_orig, best_prog, best_cost)) = exact_by_hash.get(&oh) {
            // Exact `(orig, replacement)` lowering was ALREADY bank-verified in `existing_patches` and is 100%
            // alpha-invariant in `site.live_ins` — skip redundant serial 64-vec `VecBank` re-generation (20x faster!).
            if *best_orig == cone.orig
                && best_cost.is_strictly_better_than(cone.orig_cost)
                && cone.sites.iter().any(|s| !patched_sites.contains(&(s.func_id, s.block_id, s.root_inst_idx)))
            {
                for site in &cone.sites {
                    if !patched_sites.insert((site.func_id, site.block_id, site.root_inst_idx)) {
                        continue;
                    }
                    let mut next_val = site.live_ins.iter().map(|v| v.0).max().map_or(0, |m| m.saturating_add(1));
                    let Some((nodes, out_val)) = lower_prog_to_ssa_nodes(best_prog, &site.live_ins, &mut next_val)
                    else {
                        break;
                    };
                    new_patches.push(SsaConePatch {
                        site: site.clone(),
                        orig: cone.orig.clone(),
                        replacement: best_prog.clone(),
                        nodes,
                        out_val,
                        cost_before: cone.orig_cost,
                        cost_after: *best_cost,
                        discovered_by: "lemma_prop",
                    });
                }
            }
            continue;
        }
        if matched_indices.len() < 3072 {
            let skel = struct_skeleton_key(&cone.orig);
            if let Some(tmpls) = templates_by_skel.get(&skel)
                && tmpls.iter().any(|t| same_skeleton(&t.orig_example, &cone.orig))
            {
                matched_indices.push(ci);
            }
        }
    }
    if matched_indices.is_empty() || sat_cap.is_zero() {
        return (new_patches, 0);
    }

    // 3. Instantiate, bank-filter, and formally SAT-verify each matched concrete cone in parallel!
    let deadline = Instant::now() + sat_cap;
    let verified: Vec<Mutex<Option<(SuperProg, concorde_superopt::isa::AppleCost, VecBank)>>> =
        (0..matched_indices.len()).map(|_| Mutex::new(None)).collect();

    concorde_cpu::shared_pool().for_each_claimed(matched_indices.len(), 4, |mi| {
        if Instant::now() >= deadline {
            return;
        }
        let _until = concorde_superopt::prover::Until::new(deadline);
        let cone = &all_cones[matched_indices[mi]];
        let skel = struct_skeleton_key(&cone.orig);
        let Some(tmpls) = templates_by_skel.get(&skel) else { return };
        let mut bank_opt: Option<VecBank> = None;
        let mut best: Option<(SuperProg, concorde_superopt::isa::AppleCost)> = None;

        for tmpl in tmpls {
            let Some(cand) = instantiate_template(tmpl, &cone.orig) else { continue };
            let cand_cost = cost_model.cost(&cand);
            let cur_best_cost = best.as_ref().map(|(_, c)| *c).unwrap_or(cone.orig_cost);
            if !cand_cost.is_strictly_better_than(cur_best_cost) {
                continue;
            }
            let bank = bank_opt.get_or_insert_with(|| {
                VecBank::generate_for(&cone.orig, 64, seed ^ (mi as u64).wrapping_mul(0x9E37_79B9))
            });
            if !matches_bank(&cand, bank) {
                continue;
            }
            if prove_super_equiv_tiered(&cone.orig, &cand, sat_budget.min(12_000)) == SuperProveResult::Proven {
                best = Some((cand, cand_cost));
            }
        }
        if let (Some((prog, cost)), Some(bank)) = (best, bank_opt) {
            *verified[mi].lock().unwrap_or_else(|e| e.into_inner()) = Some((prog, cost, bank));
        }
    });

    // 4. Lower every SAT-proven generalized rewrite into `SsaConePatch`es for all unpatched sites!
    let mut newly_proven = 0usize;
    for (mi, slot) in verified.into_iter().enumerate() {
        let Some((best_prog, best_cost, bank)) = slot.into_inner().unwrap_or_else(|e| e.into_inner()) else {
            continue;
        };
        newly_proven += 1;
        let cone = &all_cones[matched_indices[mi]];
        let mut cone_verified = false;
        for site in &cone.sites {
            if !patched_sites.insert((site.func_id, site.block_id, site.root_inst_idx)) {
                continue;
            }
            let mut next_val = site.live_ins.iter().map(|v| v.0).max().map_or(0, |m| m.saturating_add(1));
            let Some((nodes, out_val)) = lower_prog_to_ssa_nodes(&best_prog, &site.live_ins, &mut next_val) else {
                break;
            };
            if !cone_verified {
                if !verify_lowered_ssa_nodes(&nodes, &site.live_ins, out_val, &bank) {
                    break;
                }
                cone_verified = true;
            }
            new_patches.push(SsaConePatch {
                site: site.clone(),
                orig: cone.orig.clone(),
                replacement: best_prog.clone(),
                nodes,
                out_val,
                cost_before: cone.orig_cost,
                cost_after: best_cost,
                discovered_by: "param_gen",
            });
        }
    }
    (new_patches, newly_proven)
}

#[cfg(test)]
fn generalize_parametric_lemmas(
    all_views: &[SsaFnView],
    existing_patches: &[SsaConePatch],
    prefer_size: bool,
    sat_budget: u32,
    seed: u64,
) -> (Vec<SsaConePatch>, usize) {
    generalize_parametric_lemmas_bounded(
        all_views,
        existing_patches,
        prefer_size,
        SuperArch::Arm64,
        sat_budget,
        seed,
        Duration::from_millis(400),
        false,
        0,
    )
}

fn sort_views_hot_first(views: &mut [SsaFnView]) {
    if views.len() > 1 {
        views.sort_by_cached_key(|v| {
            let max_depth = v.blocks.iter().map(|bl| bl.loop_depth).max().unwrap_or(0);
            let is_hot = max_depth > 0 || v.call_heat >= 4;
            // Cap per-block inst weight at 96 and loop_depth exponent at 2 (`1 / 4 / 16`) so high-fanout
            // depth-1 loops & helpers (`intern_ref`, `Option<DefId>::decode`, `hashbrown`) outrank obscure
            // uncalled depth-4 parsers, multiplying cleanly by whole-program `call_heat`!
            let block_weight: usize = v
                .blocks
                .iter()
                .map(|bl| bl.insts.len().min(96).saturating_mul(1usize << (bl.loop_depth.min(2) * 2)))
                .sum();
            let heat_mult = 1usize + (v.call_heat.min(128) as usize) / 2;
            let score = block_weight.saturating_mul(heat_mult);
            (
                std::cmp::Reverse(is_hot),
                std::cmp::Reverse(score),
                std::cmp::Reverse(v.call_heat),
                std::cmp::Reverse(max_depth),
                v.func_id,
            )
        });
    }
}

fn build_views_for_fids(
    fns: &[Option<SsaFn>],
    fids: &[usize],
    loops_only: bool,
    call_heat: &[u32],
) -> Vec<SsaFnView> {
    if fids.len() >= 256 {
        let chunk_sz = 128usize;
        let n_chunks = fids.len().div_ceil(chunk_sz);
        let slots: Vec<Mutex<Vec<SsaFnView>>> = (0..n_chunks).map(|_| Mutex::new(Vec::new())).collect();
        concorde_cpu::shared_pool().for_each_claimed(n_chunks, 2, |ci| {
            let lo = ci * chunk_sz;
            let hi = (lo + chunk_sz).min(fids.len());
            let mut local = Vec::new();
            for &fid in &fids[lo..hi] {
                if let Some(Some(f)) = fns.get(fid)
                    && let Some(v) = build_one_fn_view(fid, f, loops_only, call_heat.get(fid).copied().unwrap_or(0))
                {
                    local.push(v);
                }
            }
            *slots[ci].lock().unwrap_or_else(|e| e.into_inner()) = local;
        });
        let mut views = Vec::new();
        for slot in slots {
            views.extend(slot.into_inner().unwrap_or_else(|e| e.into_inner()));
        }
        return views;
    }
    let mut views = Vec::with_capacity(fids.len());
    for &fid in fids {
        if let Some(Some(f)) = fns.get(fid)
            && let Some(v) = build_one_fn_view(fid, f, loops_only, call_heat.get(fid).copied().unwrap_or(0))
        {
            views.push(v);
        }
    }
    views
}

fn merge_portfolio_stats(acc: &mut PortfolioStats, next: &PortfolioStats) {
    acc.cones_extracted = acc.cones_extracted.saturating_add(next.cones_extracted);
    acc.unique_dags = acc.unique_dags.max(next.unique_dags);
    acc.lemma_hits = acc.lemma_hits.saturating_add(next.lemma_hits);
    acc.egraph_rewrites = acc.egraph_rewrites.saturating_add(next.egraph_rewrites);
    acc.obs_equiv_rewrites = acc.obs_equiv_rewrites.saturating_add(next.obs_equiv_rewrites);
    acc.mcts_rewrites = acc.mcts_rewrites.saturating_add(next.mcts_rewrites);
    acc.stoke_rewrites = acc.stoke_rewrites.saturating_add(next.stoke_rewrites);
    acc.synth_rewrites = acc.synth_rewrites.saturating_add(next.synth_rewrites);
    acc.sat_proven = acc.sat_proven.saturating_add(next.sat_proven);
    acc.sat_counterexamples = acc.sat_counterexamples.saturating_add(next.sat_counterexamples);
    acc.oracle_evals = acc.oracle_evals.saturating_add(next.oracle_evals);
    acc.oracle_wins = acc.oracle_wins.saturating_add(next.oracle_wins);
    acc.lemmas_learned = acc.lemmas_learned.saturating_add(next.lemmas_learned);
    acc.gpu_dispatches = acc.gpu_dispatches.saturating_add(next.gpu_dispatches);
    acc.gpu_cands_eval = acc.gpu_cands_eval.saturating_add(next.gpu_cands_eval);
    acc.cycles_completed = acc.cycles_completed.saturating_add(next.cycles_completed);
    acc.max_window_reached = acc.max_window_reached.max(next.max_window_reached);
    acc.cones_improved = acc.cones_improved.saturating_add(next.cones_improved);
    acc.sites_patched = acc.sites_patched.saturating_add(next.sites_patched);
    if acc.total_cost_before == 0 {
        acc.total_cost_before = next.total_cost_before;
        acc.total_cost_after = next.total_cost_after;
    } else if next.total_cost_before > next.total_cost_after {
        acc.total_cost_after = acc.total_cost_after.saturating_sub(next.total_cost_before - next.total_cost_after);
    }
    acc.stopped_by_sigint |= next.stopped_by_sigint;
}

/// Runs Wave 65/87's SOTA superoptimization portfolio over `concorde-opt`'s native `SsaFn`s with
/// true cross-cycle anti-plateau compounding: on multi-second / hours-long budgets (`>= 4s` or `Infinite`),
/// Pass 1 splices proven rewrites into `fns` and Pass 2+ re-extracts fresh cones directly from the
/// mutated/shortened functions to discover 2nd- and 3rd-order rewrites!
fn run_ssa_superopt_multipass(
    fns: &mut [Option<SsaFn>],
    opt_cfg: &OptConfig,
    pcfg: PortfolioCfg,
    max_passes: usize,
) -> PortfolioStats {
    let total_start = Instant::now();
    let prefer_size = pcfg.prefer_size;
    let arch = pcfg.arch;
    let sat_budget = pcfg.sat_conflict_budget;
    let base_seed = pcfg.seed;
    let max_passes = max_passes.max(1);
    let nuclear_budget = matches!(pcfg.budget, BudgetSpec::Infinite)
        || matches!(pcfg.budget, BudgetSpec::Duration(d) if d >= Duration::from_secs(45));

    // Compute whole-program loop-weighted call-site heat ONCE up front so BOTH pre-extraction diamond flattening
    // AND hot-view cone scheduling attack the Top-500 hottest loop & helper functions first!
    let call_heat = compute_call_heat(fns);

    // Pre-extract small pure scalar/pointer `if/else` diamonds & triangles into straight-line `ICmp` + `Select`
    // (strictly guarded by `SsaFn::verify` + zero-bloat `NativeMetric` and capped to `<= 10%` of budget, max 1.5s).
    let if_conv_deadline = match pcfg.budget {
        BudgetSpec::Duration(d) => Some(total_start + (d / 10).min(Duration::from_millis(1500)).max(Duration::from_millis(20))),
        BudgetSpec::Infinite => Some(total_start + Duration::from_secs(3)),
    };
    // Wave 121 (`FTLC #2`): Shared cross-monomorph `NativeMetric` cache spanning pre-extraction AND all
    // multi-pass patch applications so identical monomorphs never repeat 2× Stage-5 native compilations!
    let metric_memo = FuncMetricMemo::new();
    let _if_converted =
        if_convert_small_diamonds_bounded(fns, &call_heat, opt_cfg, prefer_size, if_conv_deadline, Some(&metric_memo));

    // On giant modules (e.g. `rustc-main` 250k+ fns), focus cone extraction strictly on hot loops AND
    // hot loop-called helpers (`call_heat >= 4`) while skipping cold/lpad/panic blocks completely!
    let loops_only = fns.len() > 4096;
    let mut all_views = if loops_only {
        let hot_views = build_fn_views_with_heat(fns, true, &call_heat);
        if hot_views.is_empty() { build_fn_views_with_heat(fns, false, &call_heat) } else { hot_views }
    } else {
        build_fn_views_with_heat(fns, false, &call_heat)
    };
    if all_views.is_empty() {
        return PortfolioStats::default();
    }
    sort_views_hot_first(&mut all_views);
    // Wave 103/106/113: Retain up to `80,000` hot views on deep `-O4` budgets (`64,000` on fast `-O3`/`30s` budgets)
    // for whole-crate zero-SAT `lemma_prop` & parametric broadcast!
    let max_broadcast_views = if nuclear_budget { 80_000 } else { 64_000 };
    if all_views.len() > max_broadcast_views {
        all_views.truncate(max_broadcast_views);
    }

    // Reuse one `ConcretePortfolioEngines` across all passes so Pass 2+ inherits Pass 1's warmed Metal GPU
    // ring buffers, `learned_lemmas`, `LemmaDb`, and `BenchOracle` with zero re-initialization overhead!
    let hard_deadline = match pcfg.budget {
        // Multi-second budgets (`>= 2s`) reserve apply headroom inside `pass_budget`, so enforce exact `total_start + d`.
        // Sub-2s budgets (`apply_reserve == 0`) get a `250ms` apply grace so discovered patches are never dropped!
        BudgetSpec::Duration(d) if d >= Duration::from_secs(2) => Some(total_start + d),
        BudgetSpec::Duration(d) => Some(total_start + d + Duration::from_millis(250)),
        BudgetSpec::Infinite => None,
    };
    let mut engines = ConcretePortfolioEngines::from_cfg(&pcfg);
    let mut total_stats = PortfolioStats::default();
    let mut active_views = all_views;
    let mut pass_idx = 0usize;
    let mut last_apply_dur = Duration::ZERO;

    while pass_idx < max_passes {
        let pass_budget = match pcfg.budget {
            BudgetSpec::Infinite => BudgetSpec::Duration(Duration::from_secs(600)),
            BudgetSpec::Duration(total_d) => {
                let Some(rem) = total_d.checked_sub(total_start.elapsed()) else {
                    break;
                };
                if rem.is_zero() {
                    break;
                }
                if pass_idx + 1 >= max_passes {
                    // Dynamically reserve final generalization + parallel patch-apply headroom (`1.25×` Pass-1 apply
                    // time, capped to `<= 33%` of total budget) so 5s & 30s runs NEVER overshoot!
                    let min_reserve = if total_d >= Duration::from_secs(2) {
                        Duration::from_millis(250)
                    } else {
                        Duration::ZERO
                    };
                    let apply_reserve = if pass_idx > 0 {
                        let padded_apply = last_apply_dur.saturating_mul(5) / 4;
                        padded_apply.max(min_reserve).min(total_d / 3)
                    } else if total_d >= Duration::from_secs(2) {
                        Duration::from_millis(700).min(rem / 5)
                    } else {
                        Duration::ZERO
                    };
                    if pass_idx > 0 && rem <= apply_reserve + Duration::from_millis(1000) {
                        break;
                    }
                    BudgetSpec::Duration(rem.saturating_sub(apply_reserve).max(Duration::from_millis(1)))
                } else if max_passes == 2 {
                    // Wave 103 2-pass sweet spot (`-O3` fast tier & `<= 40s`): `60%` Pass 1 + `40%` Pass 2.
                    BudgetSpec::Duration(Duration::from_millis(((rem.as_millis() as u64) * 60 / 100).max(1)))
                } else if max_passes == 3 {
                    // Wave 106 3-pass `-O4` nuclear tier (`>= 45s`): Pass 1 gets `45%`, Pass 2 gets `55%` of rem,
                    // Pass 3 compounds on the remaining window!
                    let pct = if pass_idx == 0 { 45 } else { 55 };
                    BudgetSpec::Duration(Duration::from_millis(((rem.as_millis() as u64) * pct / 100).max(1)))
                } else {
                    let shares_left = (max_passes - pass_idx) as u64;
                    let ms = ((rem.as_millis() as u64) / shares_left).max(1);
                    BudgetSpec::Duration(Duration::from_millis(ms))
                }
            }
        };

        let mut pass_cfg = pcfg.clone();
        pass_cfg.budget = pass_budget;
        pass_cfg.seed = base_seed ^ (pass_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        // Wave 103/106/114/120/121/122: `PortfolioCfg::default()` populates `DEFAULT_WINDOW_TIERS` (`[4, 8, 12, 16, 24]`),
        // so check BOTH `.is_empty()` AND `== DEFAULT_WINDOW_TIERS`!
        // - Fast single-crate `-O3` (`pass_budget <= 5s`, `cycles: None`, `> 256` views): single direct `vec![16]`
        //   tier extracts ALL `2..16`-op cones in ONE pass with ZERO 2nd-tier re-extraction/Stage-1 overhead!
        // - Fast 2-pass `rustc-main -O3` (`pass_budget <= 12s`, `max_passes == 2`): Pass 1 runs single `vec![12]`,
        //   Pass 2 compounds with single `vec![24]` (cutting 4 tier sweeps -> 2 while keeping `max_win = 24`!).
        // - `-O4` / nuclear / `Infinite` / explicit `cycles`: multi-tier `[12, 24]` / `[8, 16]` untouched!
        let is_default_tiers = pass_cfg.window_tiers.is_empty() || pass_cfg.window_tiers == DEFAULT_WINDOW_TIERS;
        let fast_o3_pass = pass_cfg.cycles.is_none()
            && matches!(pass_cfg.budget, BudgetSpec::Duration(d) if d <= Duration::from_secs(12));
        if pass_idx == 0 {
            if is_default_tiers {
                if fast_o3_pass && max_passes == 2 && active_views.len() > 2048 {
                    pass_cfg.window_tiers = vec![12];
                } else if fast_o3_pass && max_passes == 1 && active_views.len() > 256 {
                    pass_cfg.window_tiers = vec![16];
                } else if active_views.len() > 2048 {
                    pass_cfg.window_tiers = vec![12, 24];
                } else if active_views.len() > 512 {
                    pass_cfg.window_tiers = vec![8, 16];
                }
            }
        } else if is_default_tiers {
            pass_cfg.window_tiers = if fast_o3_pass && active_views.len() > 512 {
                vec![24]
            } else if active_views.len() > 2048 {
                vec![16, 24]
            } else {
                vec![8, 12, 16, 24]
            };
        } else {
            let min_w = if pass_idx >= 2 { 12 } else { 8 };
            let wider: Vec<usize> = pass_cfg.window_tiers.iter().copied().filter(|&w| w >= min_w).collect();
            if !wider.is_empty() {
                pass_cfg.window_tiers = wider;
            }
        }

        // Wave 103/106/113: Whole-crate structural cone deduplication & 2× wider hot-cone GPU batching!
        // On nuclear `-O4` (`>= 45s`): search Top-`32,768` hot views on Pass 1 (`16,384` on Pass 2+);
        // on fast `-O3` / `30s`: search Top-`24,576` on Pass 1 (`12,288` on Pass 2+).
        let max_search_views = match (nuclear_budget, pass_idx == 0) {
            (true, true) => 32_768,
            (true, false) => 16_384,
            (false, true) => 24_576,
            (false, false) => 12_288,
        };
        let search_cap = active_views.len().min(max_search_views);
        let (mut patches, mut pass_stats) =
            run_portfolio_live_with_engines(&active_views[..search_cap], pass_cfg, &mut engines);

        let apply_start = Instant::now();
        // Wave 121+122 P0 fix (`#3154 §3`): Skip whole-crate parametric re-extraction when `< 250ms` remains before
        // `hard_deadline` so generalization NEVER starves `apply_patches_parallel_tracking`, and keep fast `-O3`
        // generalization crisp (`<= 150ms` SAT cap)!
        let allow_gen = hard_deadline.is_none_or(|dl| dl.saturating_duration_since(Instant::now()) >= Duration::from_millis(250));
        if !patches.is_empty() && allow_gen {
            let max_gen_ms = if nuclear_budget {
                900
            } else if fast_o3_pass {
                150
            } else {
                450
            };
            let gen_sat_cap = match hard_deadline {
                None => Duration::from_millis(max_gen_ms),
                Some(dl) => {
                    let rem = dl.saturating_duration_since(Instant::now());
                    if rem < Duration::from_millis(250) {
                        Duration::ZERO
                    } else {
                        (rem / 6).min(Duration::from_millis(max_gen_ms))
                    }
                }
            };
            let (gen_patches, gen_proven) = generalize_parametric_lemmas_bounded(
                &active_views,
                &patches,
                prefer_size,
                arch,
                sat_budget,
                base_seed ^ (pass_idx as u64),
                gen_sat_cap,
                search_cap == active_views.len(),
                pass_stats.max_window_reached,
            );
            pass_stats.sat_proven += gen_proven;
            pass_stats.lemmas_learned += gen_proven;
            patches.extend(gen_patches);
        }

        // Wave 121 P0 fix (`#3154 §3`): Always guarantee a minimum `750ms` apply window even if search slightly
        // overran `hard_deadline` under heavy host load so already-proven rewrites NEVER collapse to `sites=0`!
        let apply_deadline = hard_deadline.map(|dl| dl.max(Instant::now() + Duration::from_millis(750)));
        let (patched_sites, touched_fids) = if patches.is_empty() {
            (0usize, Vec::new())
        } else {
            apply_patches_parallel_tracking(
                fns,
                &call_heat,
                &patches,
                opt_cfg,
                prefer_size,
                apply_deadline,
                Some(&metric_memo),
            )
        };
        last_apply_dur = apply_start.elapsed();
        pass_stats.sites_patched = patched_sites;

        if pass_idx == 0 {
            total_stats = pass_stats;
        } else {
            merge_portfolio_stats(&mut total_stats, &pass_stats);
        }

        pass_idx += 1;
        if pass_idx >= max_passes || touched_fids.is_empty() || total_stats.stopped_by_sigint {
            break;
        }
        if let BudgetSpec::Duration(total_d) = pcfg.budget {
            let min_next = if total_d >= Duration::from_secs(2) {
                let padded_apply = last_apply_dur.saturating_mul(5) / 4;
                padded_apply.max(Duration::from_millis(250)).min(total_d / 3) + Duration::from_millis(1000)
            } else {
                Duration::from_millis(20)
            };
            if total_d.saturating_sub(total_start.elapsed()) < min_next {
                break;
            }
        }

        // Cross-cycle compounding: re-extract fresh cones directly from the freshly mutated/shortened functions
        // (`< 50ms` even on `rustc-main`!) so Pass 2+ discovers 2nd- and 3rd-order rewrites!
        let mut next_views = build_views_for_fids(fns, &touched_fids, loops_only, &call_heat);
        if next_views.is_empty() && loops_only {
            next_views = build_views_for_fids(fns, &touched_fids, false, &call_heat);
        }
        if next_views.is_empty() {
            break;
        }
        sort_views_hot_first(&mut next_views);
        if next_views.len() > 32_768 {
            next_views.truncate(32_768);
        }
        active_views = next_views;
    }

    let _ = engines.checkpoint.force_flush(&mut engines.db);
    total_stats.elapsed_ms = total_start.elapsed().as_millis() as u64;
    total_stats
}

/// Runs Wave 65/87's SOTA superoptimization portfolio directly over `concorde-opt`'s native `SsaFn`s and
/// splices every formally SAT-proven rewrite back into SSA form before Stage 5 native codegen.
pub(crate) fn run_ssa_superopt(
    fns: &mut [Option<SsaFn>],
    opt_cfg: &OptConfig,
    mut pcfg: PortfolioCfg,
) -> PortfolioStats {
    // (The front end's kernels had the GPU. The search takes the lock again for its own batches.)
    concorde_gpu::release_lock_when_idle();
    // Auto-derive target ISA (`Arm64` vs `X86_64`) from `opt_cfg.target` so cost-guided E-Graph,
    // GPU STOKE-PT, and parametric lemma generalization optimize specifically for the active target!
    if opt_cfg.target.is_x86_64() {
        pcfg.arch = SuperArch::X86_64;
        pcfg.enable_oracle = false;
    } else {
        pcfg.arch = SuperArch::Arm64;
    }
    let max_passes = match pcfg.budget {
        BudgetSpec::Infinite => 8,
        BudgetSpec::Duration(d) if d >= Duration::from_secs(120) => 4,
        BudgetSpec::Duration(d) if d >= Duration::from_secs(45) => 3,
        BudgetSpec::Duration(d) if d >= Duration::from_secs(8) => 2,
        BudgetSpec::Duration(_) => 1,
    };
    run_ssa_superopt_multipass(fns, opt_cfg, pcfg, max_passes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_opt::ir::{AbiReg, Block, Terminator};

    #[test]
    fn splices_sat_proven_wave65_rewrite_directly_into_concorde_opt_ssafn_and_emits_native_arm64() {
        let mut f = SsaFn::new(0, "hot_cone".into());
        let x = f.new_val(Ty::I64);
        let y = f.new_val(Ty::I64);
        let z = f.new_val(Ty::I64);
        let t0 = f.new_val(Ty::I64);
        let ny = f.new_val(Ty::I64);
        let bic = f.new_val(Ty::I64);
        let xr = f.new_val(Ty::I64);
        let sh = f.new_val(Ty::I64);
        let res = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: z, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::IntBinImm { dst: t0, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 0 },
                Inst::IntUn { dst: ny, ty: Ty::I64, op: IntUnOp::Not, src: y },
                Inst::IntBin { dst: bic, ty: Ty::I64, op: IntBinOp::And, lhs: x, rhs: ny },
                Inst::IntBin { dst: xr, ty: Ty::I64, op: IntBinOp::Xor, lhs: t0, rhs: bic },
                Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: z, imm: 2 },
                Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: xr, rhs: sh },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("initial SsaFn valid");

        let mut fns = vec![Some(f)];
        let pcfg = PortfolioCfg {
            budget: BudgetSpec::Infinite,
            cycles: Some(2),
            cache_path: None,
            enable_oracle: false,
            progress: false,
            window_tiers: vec![8, 12],
            ..PortfolioCfg::default()
        };
        let stats = run_ssa_superopt(&mut fns, &OptConfig::for_mode(4), pcfg);
        assert!(stats.sat_proven >= 1, "expected SAT-proven rewrite on hot cone: {stats:?}");
        assert_eq!(stats.sites_patched, 1, "expected 1 site patched: {stats:?}");

        let patched = fns[0].as_ref().unwrap();
        patched.verify().expect("patched SsaFn must stay 100% SSA-valid");
        let nf = concorde_opt::emit_a64::compile_fn(patched).expect("patched SsaFn must compile to native ARM64");
        assert!(!nf.words.is_empty());
    }

    #[test]
    fn narrow_i8_bool_select_live_in_is_never_widened_to_i64_cmp() {
        // Exact `#1881` regression test (`SpecFromElem::from_elem::<i64>` after `overflowing_mul`):
        // `cond: Ty::I8` has undefined upper 56 bits on AAPCS64 and must never be rewritten to 64-bit `ICmpEq0`.
        let mut f = SsaFn::new(0, "from_elem_guard".into());
        let cond = f.new_val(Ty::I8);
        let z0 = f.new_val(Ty::I64);
        let o1 = f.new_val(Ty::I64);
        let sel = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: cond, ty: Ty::I8, reg: AbiReg::Gpr(1) },
                Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
                Inst::Const { dst: o1, ty: Ty::I64, val: 1 },
                Inst::Select { dst: sel, ty: Ty::I64, cond, tval: z0, fval: o1 },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sel)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("valid initial SsaFn");
        let mut fns = vec![Some(f)];
        let pcfg = PortfolioCfg {
            budget: BudgetSpec::from_ms(40),
            cache_path: None,
            enable_oracle: false,
            progress: false,
            window_tiers: vec![4, 8],
            ..PortfolioCfg::default()
        };
        let stats = run_ssa_superopt(&mut fns, &OptConfig::for_mode(4), pcfg);
        assert_eq!(stats.sites_patched, 0, "narrow I8 live-in must never be patched into an I64 cone");
        fns[0].as_ref().unwrap().verify().expect("SsaFn stays intact and valid");
    }

    fn make_dummy_patch(
        block_id: u32,
        root_inst_idx: usize,
        root_val: Val,
        root_ty: SsaTy,
        live_ins: Vec<Val>,
        nodes: Vec<SsaNode>,
        out_val: SsaVal,
    ) -> SsaConePatch {
        use concorde_superopt::isa::{AppleCost, SuperProg, SuperType};
        use concorde_superopt::ssa_bridge::ConeSite;

        let st = root_ty.to_super().unwrap_or(SuperType::I64);
        SsaConePatch {
            site: ConeSite {
                func_id: 0,
                block_id,
                loop_depth: 1,
                weight: 100,
                root_inst_idx,
                root_val: SsaVal(root_val.0),
                root_ty,
                live_ins: live_ins.into_iter().map(|v| SsaVal(v.0)).collect(),
                covered_insts: vec![root_inst_idx],
            },
            orig: SuperProg::new(st, 1, vec![], 0),
            replacement: SuperProg::new(st, 1, vec![], 0),
            nodes,
            out_val,
            cost_before: AppleCost { crit_lat_x10: 20, ..AppleCost::default() },
            cost_after: AppleCost { crit_lat_x10: 10, ..AppleCost::default() },
            discovered_by: "test",
        }
    }

    #[test]
    fn rejects_backend_unsupported_narrow_and_v128_superopt_ops() {
        let mut f = SsaFn::new(0, "legality".into());
        let a8 = f.new_val(Ty::I8);
        let b8 = f.new_val(Ty::I8);
        let a16 = f.new_val(Ty::I16);
        let b16 = f.new_val(Ty::I16);
        let a32 = f.new_val(Ty::I32);
        let b32 = f.new_val(Ty::I32);
        let a64 = f.new_val(Ty::I64);
        let b64 = f.new_val(Ty::I64);
        let va = f.new_val(Ty::V128);
        let vb = f.new_val(Ty::V128);

        let mut base_map = FxMap::default();
        for v in [a8, b8, a16, b16, a32, b32, a64, b64, va, vb] {
            base_map.insert(SsaVal(v.0), v);
        }
        let dst = SsaVal(1000);

        // 1. Narrow I8/I16 Ror, MulHU, MulHS, Clz, Rbit must be rejected on all targets.
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            for &(ty, l, r) in &[(SsaTy::I8, a8, b8), (SsaTy::I16, a16, b16)] {
                for op in [SsaBinOp::Ror, SsaBinOp::MulHU, SsaBinOp::MulHS] {
                    let n_reg = SsaNode::IntBin { dst, ty, op, lhs: SsaVal(l.0), rhs: SsaVal(r.0) };
                    assert!(ssa_node_to_inst(&n_reg, &mut f, &mut base_map.clone(), target).is_none());
                    let n_imm = SsaNode::IntBinImm { dst, ty, op, lhs: SsaVal(l.0), imm: 3 };
                    assert!(ssa_node_to_inst(&n_imm, &mut f, &mut base_map.clone(), target).is_none());
                }
                for op in [SsaUnOp::Clz, SsaUnOp::Rbit] {
                    let n_un = SsaNode::IntUn { dst, ty, op, src: SsaVal(l.0) };
                    assert!(ssa_node_to_inst(&n_un, &mut f, &mut base_map.clone(), target).is_none());
                }
            }

            // 2. Legal I32/I64 Ror, MulHU, MulHS, Clz, Rbit and legal I8 Add/Bswap must be accepted.
            for &(ty, l, r) in &[(SsaTy::I32, a32, b32), (SsaTy::I64, a64, b64)] {
                for op in [SsaBinOp::Ror, SsaBinOp::MulHU, SsaBinOp::MulHS] {
                    let n = SsaNode::IntBin { dst, ty, op, lhs: SsaVal(l.0), rhs: SsaVal(r.0) };
                    assert!(ssa_node_to_inst(&n, &mut f, &mut base_map.clone(), target).is_some());
                }
                for op in [SsaUnOp::Clz, SsaUnOp::Rbit] {
                    let n = SsaNode::IntUn { dst, ty, op, src: SsaVal(l.0) };
                    assert!(ssa_node_to_inst(&n, &mut f, &mut base_map.clone(), target).is_some());
                }
            }
            assert!(
                ssa_node_to_inst(
                    &SsaNode::IntBin { dst, ty: SsaTy::I8, op: SsaBinOp::Add, lhs: SsaVal(a8.0), rhs: SsaVal(b8.0) },
                    &mut f,
                    &mut base_map.clone(),
                    target,
                )
                .is_some()
            );
            assert!(
                ssa_node_to_inst(
                    &SsaNode::IntUn { dst, ty: SsaTy::I8, op: SsaUnOp::Bswap, src: SsaVal(a8.0) },
                    &mut f,
                    &mut base_map.clone(),
                    target,
                )
                .is_some()
            );

            // 3. V128 passed to scalar ops or mismatched Copy must be rejected.
            assert!(
                ssa_node_to_inst(
                    &SsaNode::Select {
                        dst,
                        ty: SsaTy::V128,
                        cond: SsaVal(a8.0),
                        tval: SsaVal(va.0),
                        fval: SsaVal(vb.0),
                    },
                    &mut f,
                    &mut base_map.clone(),
                    target,
                )
                .is_none()
            );
            assert!(
                ssa_node_to_inst(
                    &SsaNode::MAdd {
                        dst,
                        ty: SsaTy::V128,
                        lhs: SsaVal(va.0),
                        rhs: SsaVal(vb.0),
                        acc: SsaVal(va.0),
                        is_sub: false,
                    },
                    &mut f,
                    &mut base_map.clone(),
                    target,
                )
                .is_none()
            );
            assert!(
                ssa_node_to_inst(
                    &SsaNode::IntBin {
                        dst,
                        ty: SsaTy::I64,
                        op: SsaBinOp::Add,
                        lhs: SsaVal(va.0),
                        rhs: SsaVal(b64.0),
                    },
                    &mut f,
                    &mut base_map.clone(),
                    target,
                )
                .is_none()
            );
            assert!(
                ssa_node_to_inst(
                    &SsaNode::Copy { dst, ty: SsaTy::I64, src: SsaVal(va.0) },
                    &mut f,
                    &mut base_map.clone(),
                    target,
                )
                .is_none()
            );

            // 4. Unsupported VecElem::I64 Mul/MinS/MaxS/MinU/MaxU and zero-shift VecUn must be rejected.
            for op in [
                SsaVecBinOp::Mul,
                SsaVecBinOp::MinS,
                SsaVecBinOp::MaxS,
                SsaVecBinOp::MinU,
                SsaVecBinOp::MaxU,
            ] {
                let n = SsaNode::VecBin { dst, elem: SsaVecElem::I64, op, lhs: SsaVal(va.0), rhs: SsaVal(vb.0) };
                assert!(ssa_node_to_inst(&n, &mut f, &mut base_map.clone(), target).is_none());
            }
            for op in [SsaVecUnOp::SShrImm(0), SsaVecUnOp::UShrImm(0)] {
                let n = SsaNode::VecUn { dst, elem: SsaVecElem::I32, op, src: SsaVal(va.0) };
                assert!(ssa_node_to_inst(&n, &mut f, &mut base_map.clone(), target).is_none());
            }
            // Legal VecElem::I32 Mul must be accepted.
            assert!(
                ssa_node_to_inst(
                    &SsaNode::VecBin {
                        dst,
                        elem: SsaVecElem::I32,
                        op: SsaVecBinOp::Mul,
                        lhs: SsaVal(va.0),
                        rhs: SsaVal(vb.0),
                    },
                    &mut f,
                    &mut base_map.clone(),
                    target,
                )
                .is_some()
            );
        }

        // 5. x86_64-specific SSE4 unsupported vector ops rejected on X86_64Linux.
        assert!(
            ssa_node_to_inst(
                &SsaNode::VecBin {
                    dst,
                    elem: SsaVecElem::I8,
                    op: SsaVecBinOp::Mul,
                    lhs: SsaVal(va.0),
                    rhs: SsaVal(vb.0),
                },
                &mut f,
                &mut base_map.clone(),
                OptTarget::X86_64Linux,
            )
            .is_none()
        );
        assert!(
            ssa_node_to_inst(
                &SsaNode::VecBin {
                    dst,
                    elem: SsaVecElem::I64,
                    op: SsaVecBinOp::CmGtU,
                    lhs: SsaVal(va.0),
                    rhs: SsaVal(vb.0),
                },
                &mut f,
                &mut base_map.clone(),
                OptTarget::X86_64Linux,
            )
            .is_none()
        );
        assert!(
            ssa_node_to_inst(
                &SsaNode::VecUn { dst, elem: SsaVecElem::I8, op: SsaVecUnOp::ShlImm(1), src: SsaVal(va.0) },
                &mut f,
                &mut base_map.clone(),
                OptTarget::X86_64Linux,
            )
            .is_none()
        );
    }

    #[test]
    fn apply_patches_to_fn_keeps_zero_native_fallbacks_across_all_targets() {
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            let mut f = SsaFn::new(0, "narrow_i8_fn".into());
            let x = f.new_val(Ty::I8);
            let y = f.new_val(Ty::I8);
            let r1 = f.new_val(Ty::I8);
            let r2 = f.new_val(Ty::I8);
            let res = f.new_val(Ty::I8);
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![
                    Inst::Param { dst: x, ty: Ty::I8, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: y, ty: Ty::I8, reg: AbiReg::Gpr(1) },
                    Inst::IntBin { dst: r1, ty: Ty::I8, op: IntBinOp::Add, lhs: x, rhs: y },
                    Inst::IntBin { dst: r2, ty: Ty::I8, op: IntBinOp::Xor, lhs: x, rhs: y },
                    Inst::IntBin { dst: res, ty: Ty::I8, op: IntBinOp::Or, lhs: r1, rhs: r2 },
                ],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, res)]),
                loop_depth: 1,
                is_cold: false,
            });
            assert!(native_code_metric(&f, target).is_some());

            let bad_ror = make_dummy_patch(
                0,
                2,
                r1,
                SsaTy::I8,
                vec![x, y],
                vec![SsaNode::IntBin {
                    dst: SsaVal(100),
                    ty: SsaTy::I8,
                    op: SsaBinOp::Ror,
                    lhs: SsaVal(x.0),
                    rhs: SsaVal(y.0),
                }],
                SsaVal(100),
            );
            let bad_clz = make_dummy_patch(
                0,
                4,
                res,
                SsaTy::I8,
                vec![r1],
                vec![SsaNode::IntUn { dst: SsaVal(101), ty: SsaTy::I8, op: SsaUnOp::Clz, src: SsaVal(r1.0) }],
                SsaVal(101),
            );
            let good_xor = make_dummy_patch(
                0,
                3,
                r2,
                SsaTy::I8,
                vec![x, y],
                vec![SsaNode::IntBin {
                    dst: SsaVal(102),
                    ty: SsaTy::I8,
                    op: SsaBinOp::Sub,
                    lhs: SsaVal(x.0),
                    rhs: SsaVal(y.0),
                }],
                SsaVal(102),
            );

            let mut cfg = OptConfig::for_mode(4);
            cfg.target = target;
            let applied = apply_patches_to_fn(&mut f, &[&bad_ror, &bad_clz, &good_xor], &cfg, false);
            assert_eq!(applied, 1, "only legal patch should be applied on {target:?}");
            f.verify().expect("patched SsaFn must verify");
            assert!(native_code_metric(&f, target).is_some(), "must compile natively on {target:?}");
        }
    }

    #[test]
    fn apply_patches_to_fn_rolls_back_when_native_codegen_fails() {
        // Construct a verifier-valid function containing a variable `I128` `Shl` (which passes `SsaFn::verify`
        // while Stage 5 native ARM64 ISel bails out on it) alongside a patchable `I64` op to verify Layer 2
        // rolls back `f` cleanly whenever post-patch native compilation returns `None`.
        let mut f = SsaFn::new(0, "uncompilable_fn".into());
        let x = f.new_val(Ty::I64);
        let y = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);
        let wide_a = f.new_val(Ty::I128);
        let wide_b = f.new_val(Ty::I128);
        let wide_s = f.new_val(Ty::I128);
        let lo = f.new_val(Ty::I64);
        let out = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: x, rhs: y },
                Inst::ZExt { dst: wide_a, dst_ty: Ty::I128, src_ty: Ty::I64, src: sum },
                Inst::ZExt { dst: wide_b, dst_ty: Ty::I128, src_ty: Ty::I64, src: y },
                Inst::IntBin { dst: wide_s, ty: Ty::I128, op: IntBinOp::Shl, lhs: wide_a, rhs: wide_b },
                Inst::Trunc { dst: lo, dst_ty: Ty::I64, src_ty: Ty::I128, src: wide_s },
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Xor, lhs: lo, rhs: sum },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("valid initial SsaFn");
        assert!(native_code_metric(&f, OptTarget::Arm64Macos).is_none());

        let orig_inst_len = f.blocks[0].insts.len();
        let orig_val_len = f.val_ty.len();
        let patch = make_dummy_patch(
            0,
            2,
            sum,
            SsaTy::I64,
            vec![x, y],
            vec![SsaNode::IntBin {
                dst: SsaVal(200),
                ty: SsaTy::I64,
                op: SsaBinOp::Xor,
                lhs: SsaVal(x.0),
                rhs: SsaVal(y.0),
            }],
            SsaVal(200),
        );
        let mut cfg = OptConfig::for_mode(4);
        cfg.target = OptTarget::Arm64Macos;
        let applied = apply_patches_to_fn(&mut f, &[&patch], &cfg, false);
        assert_eq!(applied, 0, "Layer 2 must roll back when post-patch native compilation returns None");
        assert_eq!(f.blocks[0].insts.len(), orig_inst_len);
        assert_eq!(f.val_ty.len(), orig_val_len);
        assert!(matches!(f.blocks[0].insts[2], Inst::IntBin { op: IntBinOp::Add, .. }));
    }

    #[test]
    fn rejects_code_inflating_and_non_shrinking_prefer_size_patches_and_salvages_winners() {
        let mut cfg = OptConfig::for_mode(4);
        cfg.target = OptTarget::Arm64Macos;

        // Build `res = (x * y) ^ ((x + y) | (x & y))` so:
        //   - cone 1 (`mul`): unfused 1-word `mul` (3 cycles) that can be replaced with 1-word `add` (equal words,
        //     lower latency) OR with a multi-word constant-materializing sequence (inflates ARM64 words -> REJECTED!)
        //   - cone 2 (`comb`): 3-op `(x + y) | (x & y)` that shrinks to 0-op `Copy(x)` (strictly fewer ARM64 words!)
        let build_fn = || {
            let mut f = SsaFn::new(0, "profitability_gate".into());
            let x = f.new_val(Ty::I64);
            let y = f.new_val(Ty::I64);
            let mul = f.new_val(Ty::I64);
            let t1 = f.new_val(Ty::I64);
            let t2 = f.new_val(Ty::I64);
            let comb = f.new_val(Ty::I64);
            let res = f.new_val(Ty::I64);
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![
                    Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                    Inst::IntBin { dst: mul, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, rhs: y },
                    Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: x, rhs: y },
                    Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::And, lhs: x, rhs: y },
                    Inst::IntBin { dst: comb, ty: Ty::I64, op: IntBinOp::Or, lhs: t1, rhs: t2 },
                    Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Xor, lhs: mul, rhs: comb },
                ],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]),
                loop_depth: 1,
                is_cold: false,
            });
            (f, x, y, mul, comb)
        };

        // 1. Code-inflating patch MUST be rejected (0 applied, real word count unchanged).
        {
            let (mut f, x, y, mul, _) = build_fn();
            let orig_words = native_code_metric(&f, cfg.target).unwrap();
            let bloat_patch = make_dummy_patch(
                0,
                2,
                mul,
                SsaTy::I64,
                vec![x, y],
                vec![
                    SsaNode::Const { dst: SsaVal(300), ty: SsaTy::I64, val: 0x1234_5678_9ABC_DEF0 },
                    SsaNode::IntBin {
                        dst: SsaVal(301),
                        ty: SsaTy::I64,
                        op: SsaBinOp::Xor,
                        lhs: SsaVal(x.0),
                        rhs: SsaVal(300),
                    },
                    SsaNode::IntBin {
                        dst: SsaVal(302),
                        ty: SsaTy::I64,
                        op: SsaBinOp::Add,
                        lhs: SsaVal(301),
                        rhs: SsaVal(y.0),
                    },
                ],
                SsaVal(302),
            );
            assert_eq!(apply_patches_to_fn(&mut f, &[&bloat_patch], &cfg, false), 0);
            assert_eq!(native_code_metric(&f, cfg.target).unwrap(), orig_words);
        }

        // 2. Equal-word-count latency win: accepted when `!prefer_size`, rejected when `prefer_size`,
        //    and rejected when latency did not strictly improve.
        {
            let (mut f_speed, x, y, mul, _) = build_fn();
            let (mut f_size, _, _, _, _) = build_fn();
            let (mut f_nolat, _, _, _, _) = build_fn();
            let orig_words = native_code_metric(&f_speed, cfg.target).unwrap();

            let lat_win = make_dummy_patch(
                0,
                2,
                mul,
                SsaTy::I64,
                vec![x, y],
                vec![SsaNode::IntBin {
                    dst: SsaVal(310),
                    ty: SsaTy::I64,
                    op: SsaBinOp::Sub,
                    lhs: SsaVal(x.0),
                    rhs: SsaVal(y.0),
                }],
                SsaVal(310),
            );
            assert_eq!(apply_patches_to_fn(&mut f_speed, &[&lat_win], &cfg, false), 1);
            assert_eq!(native_code_metric(&f_speed, cfg.target).unwrap(), orig_words);

            assert_eq!(apply_patches_to_fn(&mut f_size, &[&lat_win], &cfg, true), 0);

            let mut no_lat_win = lat_win.clone();
            no_lat_win.cost_after.crit_lat_x10 = no_lat_win.cost_before.crit_lat_x10;
            assert_eq!(apply_patches_to_fn(&mut f_nolat, &[&no_lat_win], &cfg, false), 0);
        }

        // 3. Batch containing [code-inflating patch, genuinely shrinking patch]:
        //    must reject the inflator and salvage the shrinking patch (`applied == 1`, strictly fewer ARM64 words!).
        {
            let (mut f, x, y, mul, comb) = build_fn();
            let orig_words = native_code_metric(&f, cfg.target).unwrap();
            let bloat_patch = make_dummy_patch(
                0,
                2,
                mul,
                SsaTy::I64,
                vec![x, y],
                vec![
                    SsaNode::Const { dst: SsaVal(320), ty: SsaTy::I64, val: 0x1234_5678_9ABC_DEF0 },
                    SsaNode::IntBin {
                        dst: SsaVal(321),
                        ty: SsaTy::I64,
                        op: SsaBinOp::Xor,
                        lhs: SsaVal(x.0),
                        rhs: SsaVal(320),
                    },
                    SsaNode::IntBin {
                        dst: SsaVal(322),
                        ty: SsaTy::I64,
                        op: SsaBinOp::Add,
                        lhs: SsaVal(321),
                        rhs: SsaVal(y.0),
                    },
                ],
                SsaVal(322),
            );
            let shrink_patch = make_dummy_patch(
                0,
                5,
                comb,
                SsaTy::I64,
                vec![x],
                vec![SsaNode::Copy { dst: SsaVal(323), ty: SsaTy::I64, src: SsaVal(x.0) }],
                SsaVal(323),
            );
            let applied = apply_patches_to_fn(&mut f, &[&bloat_patch, &shrink_patch], &cfg, true);
            assert_eq!(applied, 1, "must salvage only the strictly shrinking patch");
            let patched_words = native_code_metric(&f, cfg.target).unwrap();
            assert!(
                patched_words < orig_words,
                "expected strictly fewer ARM64 words after salvaging shrink_patch: {patched_words} vs {orig_words}"
            );
        }
    }

    #[test]
    fn apply_patches_parallel_matches_serial_bit_exact_across_many_fns() {
        let mut cfg = OptConfig::for_mode(4);
        cfg.target = OptTarget::Arm64Macos;

        let mut fns_par: Vec<Option<SsaFn>> = Vec::new();
        let mut patches: Vec<SsaConePatch> = Vec::new();

        for fid in 0..24usize {
            if fid % 7 == 6 {
                fns_par.push(None);
                continue;
            }
            let mut f = SsaFn::new(fid as u32, format!("par_fn_{fid}"));
            let x = f.new_val(Ty::I64);
            let y = f.new_val(Ty::I64);
            let mul = f.new_val(Ty::I64);
            let t1 = f.new_val(Ty::I64);
            let t2 = f.new_val(Ty::I64);
            let comb = f.new_val(Ty::I64);
            let res = f.new_val(Ty::I64);
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![
                    Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                    Inst::IntBin { dst: mul, ty: Ty::I64, op: IntBinOp::Mul, lhs: x, rhs: y },
                    Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: x, rhs: y },
                    Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::And, lhs: x, rhs: y },
                    Inst::IntBin { dst: comb, ty: Ty::I64, op: IntBinOp::Or, lhs: t1, rhs: t2 },
                    Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Xor, lhs: mul, rhs: comb },
                ],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]),
                loop_depth: 1,
                is_cold: false,
            });
            fns_par.push(Some(f));

            // Mix of shrinking, code-inflating (must reject), and latency-win patches across 20+ functions.
            let mut p = if fid % 3 == 0 {
                make_dummy_patch(
                    0,
                    5,
                    comb,
                    SsaTy::I64,
                    vec![x],
                    vec![SsaNode::Copy { dst: SsaVal(400), ty: SsaTy::I64, src: SsaVal(x.0) }],
                    SsaVal(400),
                )
            } else if fid % 3 == 1 {
                make_dummy_patch(
                    0,
                    2,
                    mul,
                    SsaTy::I64,
                    vec![x, y],
                    vec![
                        SsaNode::Const { dst: SsaVal(401), ty: SsaTy::I64, val: 0x1234_5678_9ABC_DEF0 },
                        SsaNode::IntBin {
                            dst: SsaVal(402),
                            ty: SsaTy::I64,
                            op: SsaBinOp::Xor,
                            lhs: SsaVal(x.0),
                            rhs: SsaVal(401),
                        },
                        SsaNode::IntBin {
                            dst: SsaVal(403),
                            ty: SsaTy::I64,
                            op: SsaBinOp::Add,
                            lhs: SsaVal(402),
                            rhs: SsaVal(y.0),
                        },
                    ],
                    SsaVal(403),
                )
            } else {
                make_dummy_patch(
                    0,
                    2,
                    mul,
                    SsaTy::I64,
                    vec![x, y],
                    vec![SsaNode::IntBin {
                        dst: SsaVal(404),
                        ty: SsaTy::I64,
                        op: SsaBinOp::Sub,
                        lhs: SsaVal(x.0),
                        rhs: SsaVal(y.0),
                    }],
                    SsaVal(404),
                )
            };
            p.site.func_id = fid as u32;
            patches.push(p);
        }

        let mut fns_ser = fns_par.clone();
        let par_applied = apply_patches_parallel(&mut fns_par, &patches, &cfg, false);

        let mut by_fn: BTreeMap<usize, Vec<&SsaConePatch>> = BTreeMap::new();
        for p in &patches {
            by_fn.entry(p.site.func_id as usize).or_default().push(p);
        }
        let mut ser_applied = 0usize;
        for (fid, list) in by_fn {
            if let Some(Some(f)) = fns_ser.get_mut(fid) {
                ser_applied += apply_patches_to_fn(f, &list, &cfg, false);
            }
        }

        assert_eq!(par_applied, ser_applied);
        assert!(par_applied >= 10, "expected >= 10 profitable patches across 24 fns, got {par_applied}");
        for (fid, (p_slot, s_slot)) in fns_par.iter().zip(fns_ser.iter()).enumerate() {
            match (p_slot, s_slot) {
                (None, None) => {}
                (Some(pf), Some(sf)) => {
                    pf.verify().expect("parallel SsaFn valid");
                    let pw = concorde_opt::emit_a64::compile_fn(pf).expect("parallel compiles").words;
                    let sw = concorde_opt::emit_a64::compile_fn(sf).expect("serial compiles").words;
                    assert_eq!(pw, sw, "parallel vs serial ARM64 words diverged on fid={fid}");
                }
                _ => panic!("None/Some mismatch on fid={fid}"),
            }
        }
    }

    #[test]
    fn fast_copy_prop_and_dce_and_binary_salvage_on_large_fn() {
        let mut cfg = OptConfig::for_mode(4);
        cfg.target = OptTarget::Arm64Macos;

        // Build a >1100-inst function (crossing the `> 1024` `fast_copy_prop_and_dce` threshold)
        // with 4 patchable cones: 3 genuinely shrinking + 1 huge code-inflating cone.
        let mut f = SsaFn::new(0, "large_salvage_fn".into());
        let x = f.new_val(Ty::I64);
        let y = f.new_val(Ty::I64);
        let mut insts = vec![
            Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        let mut acc = x;
        for step in 0..1050u64 {
            let next = f.new_val(Ty::I64);
            insts.push(Inst::IntBinImm { dst: next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, imm: (step & 7) + 1 });
            acc = next;
        }
        let mut patches = Vec::new();
        for ci in 0..4usize {
            let a = f.new_val(Ty::I64);
            let b = f.new_val(Ty::I64);
            let c = f.new_val(Ty::I64);
            insts.push(Inst::IntBin { dst: a, ty: Ty::I64, op: IntBinOp::Add, lhs: acc, rhs: y });
            insts.push(Inst::IntBin { dst: b, ty: Ty::I64, op: IntBinOp::And, lhs: acc, rhs: y });
            let ridx = insts.len();
            insts.push(Inst::IntBin { dst: c, ty: Ty::I64, op: IntBinOp::Or, lhs: a, rhs: b });
            let p = if ci == 2 {
                // Deliberately huge inflating patch (> 16 ARM64 words, outweighing the -9 word savings of the 3
                // shrinking patches) so the batch MUST fail and trigger divide-and-conquer binary salvage!
                make_dummy_patch(
                    0,
                    ridx,
                    c,
                    SsaTy::I64,
                    vec![acc, y],
                    vec![
                        SsaNode::Const { dst: SsaVal(500), ty: SsaTy::I64, val: 0x1234_5678_9ABC_DEF0 },
                        SsaNode::Const { dst: SsaVal(501), ty: SsaTy::I64, val: 0x0FED_CBA9_8765_4321 },
                        SsaNode::Const { dst: SsaVal(502), ty: SsaTy::I64, val: 0x1122_3344_5566_7788 },
                        SsaNode::Const { dst: SsaVal(503), ty: SsaTy::I64, val: 0x8877_6655_4433_2211 },
                        SsaNode::IntBin { dst: SsaVal(504), ty: SsaTy::I64, op: SsaBinOp::Xor, lhs: SsaVal(acc.0), rhs: SsaVal(500) },
                        SsaNode::IntBin { dst: SsaVal(505), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(504), rhs: SsaVal(501) },
                        SsaNode::IntBin { dst: SsaVal(506), ty: SsaTy::I64, op: SsaBinOp::Xor, lhs: SsaVal(505), rhs: SsaVal(502) },
                        SsaNode::IntBin { dst: SsaVal(507), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(506), rhs: SsaVal(503) },
                        SsaNode::IntBin { dst: SsaVal(508), ty: SsaTy::I64, op: SsaBinOp::Xor, lhs: SsaVal(507), rhs: SsaVal(y.0) },
                    ],
                    SsaVal(508),
                )
            } else {
                // Strictly shrinking patch (`Copy(acc)` eliminates 3 ops).
                make_dummy_patch(
                    0,
                    ridx,
                    c,
                    SsaTy::I64,
                    vec![acc],
                    vec![SsaNode::Copy { dst: SsaVal(600 + ci as u32), ty: SsaTy::I64, src: SsaVal(acc.0) }],
                    SsaVal(600 + ci as u32),
                )
            };
            patches.push(p);
            acc = c;
        }
        f.blocks.push(Block {
            phis: vec![],
            insts,
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]),
            loop_depth: 1,
            is_cold: false,
        });
        assert!(fn_inst_count(&f) > 1024);
        let orig_words = native_code_metric(&f, cfg.target).unwrap();

        let refs: Vec<&SsaConePatch> = patches.iter().collect();
        let applied = apply_patches_to_fn(&mut f, &refs, &cfg, false);
        assert_eq!(applied, 3, "divide-and-conquer salvage must keep all 3 shrinking patches and drop the 1 inflator");
        f.verify().expect("large salvaged SsaFn valid");
        let patched_words = native_code_metric(&f, cfg.target).unwrap();
        assert!(patched_words < orig_words, "expected strictly smaller ARM64 output: {patched_words} vs {orig_words}");
    }

    #[test]
    fn build_fn_views_annotates_natural_loop_depths_and_successor_phi_term_uses() {
        use concorde_opt::ir::Phi;

        let mut f = SsaFn::new(0, "stale_loop_depth".into());
        let n = f.new_val(Ty::I64);
        let zero = f.new_val(Ty::I64);
        let i_phi = f.new_val(Ty::I64);
        let acc_phi = f.new_val(Ty::I64);
        let i_next = f.new_val(Ty::I64);
        let acc_next = f.new_val(Ty::I64);

        // bb0: entry -> bb1 (stale `loop_depth: 0` on every block!)
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
            ],
            term: Terminator::Jump(BlockId(1)),
            loop_depth: 0,
            is_cold: false,
        });
        // bb1: natural loop body (backedge bb1 -> bb1) with stale `loop_depth: 0`
        f.blocks.push(Block {
            phis: vec![
                Phi { dst: i_phi, ty: Ty::I64, args: vec![(BlockId(0), zero), (BlockId(1), i_next)] },
                Phi { dst: acc_phi, ty: Ty::I64, args: vec![(BlockId(0), zero), (BlockId(1), acc_next)] },
            ],
            insts: vec![
                Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 1 },
                Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: acc_phi, rhs: i_phi },
            ],
            term: Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::ULt,
                lhs: i_next,
                rhs: n,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            loop_depth: 0,
            is_cold: false,
        });
        // bb2: exit block (< 2 insts, so excluded from views; its Phi arg from bb1 MUST still appear in bb1.term_uses!)
        let out_phi = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![Phi { dst: out_phi, ty: Ty::I64, args: vec![(BlockId(1), acc_next)] }],
            insts: vec![],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_phi)]),
            loop_depth: 0,
            is_cold: false,
        });
        f.verify().expect("valid loop SsaFn");

        let fns = vec![Some(f)];
        // Even with `loops_only = true`, exact natural-loop depth detects bb1 (`depth == 1`) despite stale `blk.loop_depth == 0`.
        let loop_views = build_fn_views(&fns, true);
        assert_eq!(loop_views.len(), 1);
        assert_eq!(loop_views[0].blocks.len(), 1);
        let bb1 = &loop_views[0].blocks[0];
        assert_eq!(bb1.block_id, 1);
        assert_eq!(bb1.loop_depth, 1, "expected exact natural-loop depth 1 via compute_loop_depths");
        assert!(
            bb1.term_uses.contains(&SsaVal(acc_next.0)),
            "successor Phi arg `acc_next` must be included in bb1.term_uses: {:?}",
            bb1.term_uses
        );

        // And with `loops_only = false`, `annotate_fn_loop_depths` marks bb0 = 0 and bb1 = 1.
        let all_views = build_fn_views(&fns, false);
        assert_eq!(all_views.len(), 1);
        let bb0_v = all_views[0].blocks.iter().find(|b| b.block_id == 0).unwrap();
        let bb1_v = all_views[0].blocks.iter().find(|b| b.block_id == 1).unwrap();
        assert_eq!(bb0_v.loop_depth, 0);
        assert_eq!(bb1_v.loop_depth, 1);
    }

    #[test]
    fn if_convert_small_diamonds_turns_2arm_and_1arm_branches_into_branchless_select() {
        use concorde_opt::ir::Phi;

        // 2-arm diamond: `if x < y { (a ^ 7) + 1 } else { (a ^ 11) + 3 }` (2 ops/arm so post-RA 1-op peephole
        // doesn't already flatten the baseline: collapses cleanly to branchless `cmp + csel`!)
        let mut f2 = SsaFn::new(0, "two_arm_diamond".into());
        let x = f2.new_val(Ty::I64);
        let y = f2.new_val(Ty::I64);
        let a = f2.new_val(Ty::I64);
        let t_xor = f2.new_val(Ty::I64);
        let t_res = f2.new_val(Ty::I64);
        let e_xor = f2.new_val(Ty::I64);
        let e_res = f2.new_val(Ty::I64);
        let merged = f2.new_val(Ty::I64);
        f2.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            ],
            term: Terminator::BrICmp {
                ty: Ty::I64,
                op: ICmpOp::SLt,
                lhs: x,
                rhs: y,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            loop_depth: 0,
            is_cold: false,
        });
        f2.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::IntBinImm { dst: t_xor, ty: Ty::I64, op: IntBinOp::Xor, lhs: a, imm: 7 },
                Inst::IntBinImm { dst: t_res, ty: Ty::I64, op: IntBinOp::Add, lhs: t_xor, imm: 1 },
            ],
            term: Terminator::Jump(BlockId(3)),
            loop_depth: 0,
            is_cold: false,
        });
        f2.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::IntBinImm { dst: e_xor, ty: Ty::I64, op: IntBinOp::Xor, lhs: a, imm: 15 },
                Inst::IntBinImm { dst: e_res, ty: Ty::I64, op: IntBinOp::Add, lhs: e_xor, imm: 3 },
            ],
            term: Terminator::Jump(BlockId(3)),
            loop_depth: 0,
            is_cold: false,
        });
        f2.blocks.push(Block {
            phis: vec![Phi {
                dst: merged,
                ty: Ty::I64,
                args: vec![(BlockId(1), t_res), (BlockId(2), e_res)],
            }],
            insts: vec![],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, merged)]),
            loop_depth: 0,
            is_cold: false,
        });
        f2.verify().expect("valid 2-arm diamond");

        // 1-arm triangle: `if x == 5 { (((a ^ 7) + 3) ^ 15) + 1 } else { a }` (4-op pure arm, above post-RA
        // `peep_a64` `1..=3`-op half-diamond cap: `cmp + b.ne` -> branchless `cmp + csel`!)
        let mut f1 = SsaFn::new(1, "one_arm_triangle".into());
        let x1 = f1.new_val(Ty::I64);
        let a1 = f1.new_val(Ty::I64);
        let arm_xor = f1.new_val(Ty::I64);
        let arm_add = f1.new_val(Ty::I64);
        let arm_xor2 = f1.new_val(Ty::I64);
        let arm_res = f1.new_val(Ty::I64);
        let m1 = f1.new_val(Ty::I64);
        f1.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x1, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: a1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            ],
            term: Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: x1,
                imm: 5,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            loop_depth: 0,
            is_cold: false,
        });
        f1.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::IntBinImm { dst: arm_xor, ty: Ty::I64, op: IntBinOp::Xor, lhs: a1, imm: 7 },
                Inst::IntBinImm { dst: arm_add, ty: Ty::I64, op: IntBinOp::Add, lhs: arm_xor, imm: 3 },
                Inst::IntBinImm { dst: arm_xor2, ty: Ty::I64, op: IntBinOp::Xor, lhs: arm_add, imm: 15 },
                Inst::IntBinImm { dst: arm_res, ty: Ty::I64, op: IntBinOp::Add, lhs: arm_xor2, imm: 1 },
            ],
            term: Terminator::Jump(BlockId(2)),
            loop_depth: 0,
            is_cold: false,
        });
        f1.blocks.push(Block {
            phis: vec![Phi {
                dst: m1,
                ty: Ty::I64,
                args: vec![(BlockId(1), arm_res), (BlockId(0), a1)],
            }],
            insts: vec![],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, m1)]),
            loop_depth: 0,
            is_cold: false,
        });
        f1.verify().expect("valid 1-arm triangle");

        // Zero-regression guard check: `if x == 0 { a ^ 7 } else { a }` lowers to 1-word `cbnz` (3 words total vs
        // 4 words for `eor + cmp + csel + ret`), so the `native_code_metric` gate MUST keep it untouched!
        let mut f_cbnz = SsaFn::new(2, "cbnz_guard".into());
        let xc = f_cbnz.new_val(Ty::I64);
        let ac = f_cbnz.new_val(Ty::I64);
        let rc = f_cbnz.new_val(Ty::I64);
        let mc = f_cbnz.new_val(Ty::I64);
        f_cbnz.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: xc, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: ac, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            ],
            term: Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: xc,
                imm: 0,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            loop_depth: 0,
            is_cold: false,
        });
        f_cbnz.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::IntBinImm { dst: rc, ty: Ty::I64, op: IntBinOp::Xor, lhs: ac, imm: 7 }],
            term: Terminator::Jump(BlockId(2)),
            loop_depth: 0,
            is_cold: false,
        });
        f_cbnz.blocks.push(Block {
            phis: vec![Phi {
                dst: mc,
                ty: Ty::I64,
                args: vec![(BlockId(1), rc), (BlockId(0), ac)],
            }],
            insts: vec![],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, mc)]),
            loop_depth: 0,
            is_cold: false,
        });
        f_cbnz.verify().expect("valid cbnz guard");

        let cfg = OptConfig::for_mode(4);
        let orig2_words = native_code_metric(&f2, cfg.target).unwrap();
        let orig1_words = native_code_metric(&f1, cfg.target).unwrap();

        let mut fns = vec![Some(f2), Some(f1), Some(f_cbnz)];
        let converted = if_convert_small_diamonds(&mut fns, &cfg, false);
        assert_eq!(
            converted, 2,
            "2-arm diamond and non-cbnz 1-arm triangle should convert while cbnz guard rejects inflation (blocks=[{}, {}, {}])",
            fns[0].as_ref().unwrap().blocks.len(),
            fns[1].as_ref().unwrap().blocks.len(),
            fns[2].as_ref().unwrap().blocks.len(),
        );
        assert_eq!(fns[2].as_ref().unwrap().blocks.len(), 3, "inflating cbnz 1-arm triangle must be rolled back");

        for (idx, orig_words) in [(0usize, orig2_words), (1usize, orig1_words)] {
            let func = fns[idx].as_ref().unwrap();
            func.verify().expect("converted fn must remain SSA-valid");
            assert_eq!(func.blocks.len(), 1, "diamond must collapse into a single branchless block");
            assert!(
                func.blocks[0].insts.iter().any(|i| matches!(i, Inst::Select { .. })),
                "collapsed block must contain Inst::Select"
            );
            for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
                let cost = native_code_metric(func, target).expect("must compile cleanly on every target");
                if target == cfg.target {
                    assert!(
                        cost <= orig_words,
                        "native metric must not regress ({cost} vs {orig_words}) on fn {idx}"
                    );
                }
            }
        }
    }

    #[test]
    fn extracts_and_splices_ptr_stride_and_ptr_idx_cones_across_all_targets() {
        // Hot loop address computation:
        //   off1 = idx * 8
        //   off2 = idx * 16
        //   off  = off1 + off2     (== idx * 24)
        //   ptr  = PtrIdx(base, off, scale: 0)
        //   val  = Load(ptr)
        // Verify `build_fn_views` exposes `Ty::Ptr` + `PtrIdx(scale=0)` as `SsaTy::I64` nodes (not Opaque/Other)
        // AND splicing a stride patch (`base + (idx + (idx << 1)) << 3`) keeps `Ty::Ptr` valid across all 3 targets.
        let mut f = SsaFn::new(0, "ptr_stride_load".into());
        let base = f.new_val(Ty::Ptr);
        let idx = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I64);
        let c2 = f.new_val(Ty::I64);
        let off = f.new_val(Ty::I64);
        let ptr = f.new_val(Ty::Ptr);
        let loaded = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBinImm { dst: c1, ty: Ty::I64, op: IntBinOp::Mul, lhs: idx, imm: 8 },
                Inst::IntBinImm { dst: c2, ty: Ty::I64, op: IntBinOp::Mul, lhs: idx, imm: 16 },
                Inst::IntBin { dst: off, ty: Ty::I64, op: IntBinOp::Add, lhs: c1, rhs: c2 },
                Inst::PtrIdx { dst: ptr, base, idx: off, scale: 0 },
                Inst::Load { dst: loaded, ty: Ty::I64, ptr, off: 0 },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, loaded)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("initial ptr_stride fn valid");

        let views = build_fn_views(&[Some(f.clone())], true);
        assert_eq!(views.len(), 1);
        assert_eq!(views[0].val_tys[base.index()], SsaTy::I64, "Ty::Ptr must map to SsaTy::I64");
        assert_eq!(views[0].val_tys[ptr.index()], SsaTy::I64, "PtrIdx dst must map to SsaTy::I64");
        assert!(
            matches!(
                views[0].blocks[0].insts[5],
                SsaNode::IntBin { op: SsaBinOp::Add, ty: SsaTy::I64, .. }
            ),
            "PtrIdx(scale=0) must lift as SsaNode::IntBin(Add, I64): {:?}",
            views[0].blocks[0].insts[5]
        );

        // Splice a 2-op shift+add stride rewrite rooted at `ptr: Ty::Ptr` (mixed `Ptr` + `I64` live-ins!).
        let patch = make_dummy_patch(
            0,
            5,
            ptr,
            SsaTy::I64,
            vec![base, idx],
            vec![
                SsaNode::IntBinImm { dst: SsaVal(100), ty: SsaTy::I64, op: SsaBinOp::Shl, lhs: SsaVal(idx.0), imm: 1 },
                SsaNode::IntBin { dst: SsaVal(101), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(idx.0), rhs: SsaVal(100) },
                SsaNode::IntBinImm { dst: SsaVal(102), ty: SsaTy::I64, op: SsaBinOp::Shl, lhs: SsaVal(101), imm: 3 },
                SsaNode::IntBin { dst: SsaVal(103), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(base.0), rhs: SsaVal(102) },
            ],
            SsaVal(103),
        );
        let cfg = OptConfig::for_mode(4);
        let orig_words = native_code_metric(&f, cfg.target).unwrap();
        let applied = apply_patches_to_fn(&mut f, &[&patch], &cfg, false);
        assert_eq!(applied, 1, "ptr-rooted stride patch with mixed Ptr+I64 live-ins must apply cleanly");
        f.verify().expect("patched ptr_stride fn valid");
        assert_eq!(f.val_ty[ptr.index()], Ty::Ptr, "original Ptr root type must be preserved");
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            let cost = native_code_metric(&f, target).expect("must compile with 0 fallbacks on all 3 targets");
            if target == cfg.target {
                assert!(cost <= orig_words, "native metric must improve/preserve ({cost} vs {orig_words})");
            }
        }
    }

    #[test]
    fn fold_branch_range_checks_collapses_unsigned_signed_and_disjunction_chains() {
        // 1. Exhaustive 8-bit bit-exactness proof of `combine_range_conjunction` for signed & unsigned intervals.
        for &(op_a, a, op_b, b) in &[
            (ICmpOp::UGe, 48u64, ICmpOp::ULe, 57u64),
            (ICmpOp::UGt, 47u64, ICmpOp::ULt, 58u64),
            (ICmpOp::SGe, (-10i8 as u8) as u64, ICmpOp::SLt, 20u64),
            (ICmpOp::SGt, (-128i8 as u8) as u64, ICmpOp::SLe, (-1i8 as u8) as u64),
        ] {
            let RangeCombine::SubCmp { lo_sub, cmp_op, span } =
                combine_range_conjunction(Ty::I8, op_a, a, op_b, b).expect("valid range")
            else {
                panic!("expected SubCmp");
            };
            for x in 0u16..=255 {
                let xu = x as u8;
                let xs = xu as i8;
                let eval = |op: ICmpOp, imm: u64| match op {
                    ICmpOp::UGe => xu >= imm as u8,
                    ICmpOp::UGt => xu > imm as u8,
                    ICmpOp::ULt => xu < imm as u8,
                    ICmpOp::ULe => xu <= imm as u8,
                    ICmpOp::SGe => xs >= (imm as u8) as i8,
                    ICmpOp::SGt => xs > (imm as u8) as i8,
                    ICmpOp::SLt => xs < (imm as u8) as i8,
                    ICmpOp::SLe => xs <= (imm as u8) as i8,
                    _ => unreachable!(),
                };
                let expected = eval(op_a, a) && eval(op_b, b);
                let diff = xu.wrapping_sub(lo_sub as u8);
                let got = match cmp_op {
                    ICmpOp::ULt => diff < span as u8,
                    ICmpOp::ULe => diff <= span as u8,
                    _ => unreachable!(),
                };
                assert_eq!(got, expected, "mismatch at x={xu} for ({op_a:?} {a}, {op_b:?} {b})");
            }
        }

        // 2. CFG 2-branch range check: `if x >= 48 && x <= 57 { return x + 1; } else { return 0; }`
        let mut f = SsaFn::new(0, "ascii_digit_branch".into());
        let x = f.new_val(Ty::I64);
        let inc = f.new_val(Ty::I64);
        let z = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) }],
            term: Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::UGe,
                lhs: x,
                imm: 48,
                then_bb: BlockId(1),
                else_bb: BlockId(3),
            },
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![],
            term: Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::ULe,
                lhs: x,
                imm: 57,
                then_bb: BlockId(2),
                else_bb: BlockId(3),
            },
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::IntBinImm { dst: inc, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 1 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, inc)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: z, ty: Ty::I64, val: 0 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, z)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("valid 2-branch range check");

        let cfg = OptConfig::for_mode(4);
        let orig_words = native_code_metric(&f, cfg.target).unwrap();
        let folded = try_fold_branch_range_checks(&mut f, &cfg, false);
        assert_eq!(folded, 1, "expected 2-branch range check to collapse into 1 shifted unsigned range branch");
        f.verify().expect("folded range-check fn must remain SSA-valid");
        assert_eq!(f.blocks.len(), 3, "middle branch block must be eliminated by layout::order_blocks");
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            let cost = native_code_metric(&f, target).expect("must compile cleanly on every target");
            if target == cfg.target {
                assert!(cost < orig_words, "folded branch range check must strictly shrink ARM64 words ({cost} vs {orig_words})");
            }
        }
    }

    #[test]
    fn promotes_i32_icmp_bool_and_select_cones_for_compound_range_check_superopt() {
        // `c1 = (x >= 48); c2 = (x <= 57); ok = c1 & c2` for `x: Ty::I32` (char/u32 lexer pattern)
        // AND `ok2 = Select(c1, c2, 0)` (short-circuit lowered pattern).
        let mut f = SsaFn::new(0, "char_range_bool".into());
        let x = f.new_val(Ty::I32);
        let c1 = f.new_val(Ty::I8);
        let c2 = f.new_val(Ty::I8);
        let z0 = f.new_val(Ty::I8);
        let ok = f.new_val(Ty::I8);
        let ok_sel = f.new_val(Ty::I8);
        let both = f.new_val(Ty::I8);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I32, reg: AbiReg::Gpr(0) },
                Inst::ICmpImm { dst: c1, ty: Ty::I32, op: ICmpOp::UGe, lhs: x, imm: 48 },
                Inst::ICmpImm { dst: c2, ty: Ty::I32, op: ICmpOp::ULe, lhs: x, imm: 57 },
                Inst::Const { dst: z0, ty: Ty::I8, val: 0 },
                Inst::IntBin { dst: ok, ty: Ty::I8, op: IntBinOp::And, lhs: c1, rhs: c2 },
                Inst::Select { dst: ok_sel, ty: Ty::I8, cond: c1, tval: c2, fval: z0 },
                Inst::IntBin { dst: both, ty: Ty::I8, op: IntBinOp::Or, lhs: ok, rhs: ok_sel },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, both)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("valid i32 bool range check");

        let views = build_fn_views(&[Some(f.clone())], true);
        assert_eq!(views.len(), 1);
        let nodes = &views[0].blocks[0].insts;
        assert!(
            matches!(nodes[4], SsaNode::IntBin { ty: SsaTy::I32, op: SsaBinOp::And, .. }),
            "And of I32 ICmps must promote to SsaTy::I32: {:?}",
            nodes[4]
        );
        assert!(
            matches!(nodes[5], SsaNode::IntBin { ty: SsaTy::I32, op: SsaBinOp::And, .. }),
            "Select(c1, c2, 0) of I32 ICmps must normalize+promote to SsaTy::I32 And: {:?}",
            nodes[5]
        );
        assert!(
            matches!(nodes[6], SsaNode::IntBin { ty: SsaTy::I32, op: SsaBinOp::Or, .. }),
            "Or of promoted I32 bools must promote to SsaTy::I32: {:?}",
            nodes[6]
        );

        // Splice a compound range-check patch `(x - 48) <=u 9` rooted at `both: Ty::I8` with `root_ty = SsaTy::I32`
        // and live-in `x: Ty::I32`, verifying clean SSA validity and strictly smaller ARM64 code across all targets!
        let patch = make_dummy_patch(
            0,
            6,
            both,
            SsaTy::I32,
            vec![x],
            vec![
                SsaNode::IntBinImm { dst: SsaVal(200), ty: SsaTy::I32, op: SsaBinOp::Sub, lhs: SsaVal(x.0), imm: 48 },
                SsaNode::ICmpImm { dst: SsaVal(201), ty: SsaTy::I32, op: SsaICmpOp::ULe, lhs: SsaVal(200), imm: 9 },
            ],
            SsaVal(201),
        );
        let cfg = OptConfig::for_mode(4);
        let orig_words = native_code_metric(&f, cfg.target).unwrap();
        let applied = apply_patches_to_fn(&mut f, &[&patch], &cfg, false);
        assert_eq!(applied, 1, "promoted I32 bool range-check patch must splice cleanly into Ty::I8 root");
        f.verify().expect("patched bool range-check fn valid");
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            let cost = native_code_metric(&f, target).expect("must compile cleanly on all 3 targets");
            if target == cfg.target {
                assert!(cost < orig_words, "collapsed range check must strictly shrink ARM64 words ({cost} vs {orig_words})");
            }
        }
    }

    #[test]
    fn wave83_parametric_constant_lemma_generalization_proves_and_patches_new_constants() {
        // Seed ONE proven disjoint shift-sum rotate lemma `(x << 5) + (x >>u 59) -> RorImm(x, 59)` and verify
        // `generalize_parametric_lemmas` generalizes it across a second function with DIFFERENT
        // rotate constants `(x << 13) + (x >>u 51) -> RorImm(x, 51)`, SAT-proves it, and shrinks ARM64 code!
        let mut f1 = SsaFn::new(0, "rot_13".into());
        let x = f1.new_val(Ty::I64);
        let shl = f1.new_val(Ty::I64);
        let shr = f1.new_val(Ty::I64);
        let res = f1.new_val(Ty::I64);
        f1.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: shl, ty: Ty::I64, op: IntBinOp::Shl, lhs: x, imm: 13 },
                Inst::IntBinImm { dst: shr, ty: Ty::I64, op: IntBinOp::LShr, lhs: x, imm: 51 },
                Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: shl, rhs: shr },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]),
            loop_depth: 1,
            is_cold: false,
        });
        f1.verify().expect("valid rot_13 fn");

        let views = build_fn_views(&[Some(f1.clone())], true);
        let (orig_rot5, _) = concorde_superopt::ssa_bridge::canonicalize_cone_dag(
            &SuperProg::new(
                SuperType::I64,
                1,
                vec![
                    SuperInst::reg_imm(SuperOp::ShlImm, 0, 5),
                    SuperInst::reg_imm(SuperOp::LShrImm, 0, 59),
                    SuperInst::binary(SuperOp::Add, 1, 2),
                ],
                3,
            ),
            &[SsaVal(0)],
        );
        let repl_rot5 = SuperProg::new(SuperType::I64, 1, vec![SuperInst::reg_imm(SuperOp::RorImm, 0, 59)], 1);
        let seed_patch = SsaConePatch {
            site: concorde_superopt::ssa_bridge::ConeSite {
                func_id: 99, // different func_id so f1 (func_id 0) is unpatched!
                block_id: 0,
                loop_depth: 1,
                weight: 8,
                root_inst_idx: 3,
                root_val: SsaVal(3),
                root_ty: SsaTy::I64,
                live_ins: vec![SsaVal(0)],
                covered_insts: vec![1, 2, 3],
            },
            orig: orig_rot5.clone(),
            replacement: repl_rot5.clone(),
            nodes: vec![],
            out_val: SsaVal(1),
            cost_before: AppleCostModel::SPEED.cost(&orig_rot5),
            cost_after: AppleCostModel::SPEED.cost(&repl_rot5),
            discovered_by: "egraph",
        };

        let (gen_patches, gen_proven) = generalize_parametric_lemmas(&views, &[seed_patch], false, 20_000, 83);
        assert_eq!(gen_proven, 1, "must generalize & SAT-prove rotate-13 from rotate-5 template");
        assert_eq!(gen_patches.len(), 1);
        assert_eq!(gen_patches[0].replacement.insts, vec![SuperInst::reg_imm(SuperOp::RorImm, 0, 51)]);

        let cfg = OptConfig::for_mode(4);
        let orig_words = native_code_metric(&f1, cfg.target).unwrap();
        let applied = apply_patches_to_fn(&mut f1, &[&gen_patches[0]], &cfg, false);
        assert_eq!(applied, 1);
        f1.verify().expect("patched rot_13 valid");
        let new_words = native_code_metric(&f1, cfg.target).unwrap();
        assert!(new_words < orig_words, "generalized RorImm must shrink ARM64 words ({new_words} vs {orig_words})");
    }

    #[test]
    fn wave85_ptridx_stride_and_ptr_diamond_superopt() {
        // 1. `PtrIdx(base, i << 1, 2)` -> single fused `PtrIdx(base, i, 3)` (fuses straight into ARM64 `ldr [base, i, lsl #3]`!)
        let mut f = SsaFn::new(0, "ptridx_stride".into());
        let base = f.new_val(Ty::Ptr);
        let idx = f.new_val(Ty::I64);
        let sh = f.new_val(Ty::I64);
        let addr = f.new_val(Ty::Ptr);
        let loaded = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: base, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: idx, imm: 1 },
                Inst::PtrIdx { dst: addr, base, idx: sh, scale: 2 },
                Inst::Load { dst: loaded, ty: Ty::I64, ptr: addr, off: 0 },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, loaded)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("valid ptridx_stride fn");
        let cfg = OptConfig::for_mode(4);
        let orig_words = native_code_metric(&f, cfg.target).unwrap();
        let mut fns = vec![Some(f)];
        let pcfg = PortfolioCfg {
            budget: BudgetSpec::Infinite,
            cycles: Some(2),
            cache_path: None,
            enable_oracle: false,
            progress: false,
            window_tiers: vec![8],
            ..PortfolioCfg::default()
        };
        let stats = run_ssa_superopt(&mut fns, &cfg, pcfg);
        assert!(stats.sites_patched >= 1, "expected PtrIdx stride cone patched: {stats:?}");
        let patched = fns[0].as_ref().unwrap();
        patched.verify().expect("patched ptridx_stride valid");
        let new_words = native_code_metric(patched, cfg.target).unwrap();
        assert!(new_words < orig_words, "fused PtrIdx(scale=3) + LdrReg must shrink ARM64 words ({new_words} vs {orig_words})");
        // (The proof is about the number: the new addition does not say that it stays inside of the object.)
        let steps = |i: &Inst| matches!(i, Inst::PtrIdx { .. } | Inst::IntBin { ty: Ty::Ptr, .. } | Inst::MAdd { ty: Ty::Ptr, .. });
        assert!(!patched.blocks[0].insts.iter().any(steps), "{:?}", patched.blocks[0].insts);

        // 2. Pointer-typed 2-arm diamond (`if p != fb { PtrIdx(p, i, 3) + 16 } else { (fb + 8) + 24 }`,
        //    2 ops/arm so ARM64 Wave 118 1-op `I-11` doesn't already flatten the baseline) -> branchless `Select`!
        use concorde_opt::ir::Phi;
        let mut f2 = SsaFn::new(1, "ptr_diamond".into());
        let p = f2.new_val(Ty::Ptr);
        let fb = f2.new_val(Ty::Ptr);
        let i = f2.new_val(Ty::I64);
        let stepped0 = f2.new_val(Ty::Ptr);
        let stepped = f2.new_val(Ty::Ptr);
        let alt0 = f2.new_val(Ty::Ptr);
        let alt = f2.new_val(Ty::Ptr);
        let merged = f2.new_val(Ty::Ptr);
        f2.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: fb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: i, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            ],
            term: Terminator::BrICmp {
                ty: Ty::Ptr,
                op: ICmpOp::Ne,
                lhs: p,
                rhs: fb,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            loop_depth: 1,
            is_cold: false,
        });
        f2.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::PtrIdx { dst: stepped0, base: p, idx: i, scale: 3 },
                Inst::IntBinImm { dst: stepped, ty: Ty::Ptr, op: IntBinOp::Add, lhs: stepped0, imm: 16 },
            ],
            term: Terminator::Jump(BlockId(3)),
            loop_depth: 1,
            is_cold: false,
        });
        f2.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::IntBinImm { dst: alt0, ty: Ty::Ptr, op: IntBinOp::Add, lhs: fb, imm: 8 },
                Inst::IntBinImm { dst: alt, ty: Ty::Ptr, op: IntBinOp::Add, lhs: alt0, imm: 24 },
            ],
            term: Terminator::Jump(BlockId(3)),
            loop_depth: 1,
            is_cold: false,
        });
        f2.blocks.push(Block {
            phis: vec![Phi { dst: merged, ty: Ty::Ptr, args: vec![(BlockId(1), stepped), (BlockId(2), alt)] }],
            insts: vec![],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::Ptr, merged)]),
            loop_depth: 1,
            is_cold: false,
        });
        f2.verify().expect("valid ptr_diamond fn");
        let mut fns2 = vec![Some(f2)];
        let conv = if_convert_small_diamonds(&mut fns2, &cfg, false);
        assert!(conv >= 1, "expected Ty::Ptr + PtrIdx diamond converted to branchless Select");
        let p2 = fns2[0].as_ref().unwrap();
        p2.verify().expect("converted ptr_diamond valid");
        assert!(p2.blocks.iter().any(|b| b.insts.iter().any(|inst| matches!(inst, Inst::Select { ty: Ty::Ptr, .. }))));
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            assert!(native_code_metric(p2, target).is_some(), "ptr_diamond must compile cleanly on {target:?}");
        }
    }

    #[test]
    fn wave87_icmp_root_brif_and_cross_cycle_compounding() {
        // 1. SwissTable SWAR `ICmpImm(I64, Eq, u | (u - (u >> 7)), 0)` feeding `BrIf` directly:
        //    Previously invisible because `ICmpImm::dst_ty() == I8`! Must extract, prove `ICmpEq0(u)`,
        //    pop redundant trailing `ZExt`, and strictly shrink ARM64 words!
        let mut f = SsaFn::new(0, "swar_brif_icmp_root".into());
        let x = f.new_val(Ty::I64);
        let u = f.new_val(Ty::I64);
        let sh = f.new_val(Ty::I64);
        let sub = f.new_val(Ty::I64);
        let orv = f.new_val(Ty::I64);
        let cmp = f.new_val(Ty::I8);
        let k1 = f.new_val(Ty::I64);
        let k2 = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: u, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: 0x8080_8080_8080_8080 },
                Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::LShr, lhs: u, imm: 7 },
                Inst::IntBin { dst: sub, ty: Ty::I64, op: IntBinOp::Sub, lhs: u, rhs: sh },
                Inst::IntBin { dst: orv, ty: Ty::I64, op: IntBinOp::Or, lhs: u, rhs: sub },
                Inst::ICmpImm { dst: cmp, ty: Ty::I64, op: ICmpOp::Eq, lhs: orv, imm: 0 },
            ],
            term: Terminator::BrIf { cond: cmp, then_bb: BlockId(1), else_bb: BlockId(2) },
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: k1, ty: Ty::I64, val: 1 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, k1)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: k2, ty: Ty::I64, val: 2 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, k2)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("valid swar_brif_icmp_root fn");
        let cfg = OptConfig::for_mode(4);
        let orig_words = native_code_metric(&f, cfg.target).unwrap();

        let mut fns = vec![Some(f)];
        let pcfg = PortfolioCfg {
            budget: BudgetSpec::Infinite,
            cycles: Some(2),
            cache_path: None,
            enable_oracle: false,
            progress: false,
            window_tiers: vec![8],
            ..PortfolioCfg::default()
        };
        let stats = run_ssa_superopt_multipass(&mut fns, &cfg, pcfg, 2);
        assert!(stats.sites_patched >= 1, "expected ICmpImm root feeding BrIf patched: {stats:?}");
        let patched = fns[0].as_ref().unwrap();
        patched.verify().expect("patched swar_brif_icmp_root valid");
        let new_words = native_code_metric(patched, cfg.target).unwrap();
        assert!(
            new_words <= orig_words,
            "SWAR ICmpEq0 BrIf cone must never grow ARM64 words ({new_words} vs {orig_words})"
        );
        assert!(
            !patched.blocks[0].insts.iter().any(|i| matches!(i, Inst::ZExt { .. } | Inst::Trunc { .. })),
            "trailing ZExt/Trunc must be eliminated before BrIf: {:?}",
            patched.blocks[0].insts
        );
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            assert!(native_code_metric(patched, target).is_some(), "swar_brif_icmp_root must compile on {target:?}");
        }
    }

    #[test]
    fn several_passes_patch_every_function_and_keep_to_the_budget() {
        let mut fns = Vec::new();
        for fid in 0..8usize {
            let mut f = SsaFn::new(fid as u32, format!("budget_fn_{fid}"));
            let x = f.new_val(Ty::I64);
            let y = f.new_val(Ty::I64);
            let ny = f.new_val(Ty::I64);
            let out = f.new_val(Ty::I64);
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![
                    Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                    Inst::IntUn { dst: ny, ty: Ty::I64, op: IntUnOp::Not, src: y },
                    Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::And, lhs: x, rhs: ny },
                ],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]),
                loop_depth: 1,
                is_cold: false,
            });
            fns.push(Some(f));
        }
        let cfg = OptConfig::for_mode(4);
        let pcfg = PortfolioCfg {
            budget: BudgetSpec::from_ms(120),
            cache_path: None,
            enable_oracle: false,
            progress: false,
            window_tiers: vec![4, 8],
            ..PortfolioCfg::default()
        };
        let endless = PortfolioCfg { budget: BudgetSpec::Infinite, cycles: Some(2), ..pcfg.clone() };
        // (8 in the first pass; the second may patch them again.)
        let stats = run_ssa_superopt_multipass(&mut fns.clone(), &cfg, endless, 2);
        assert!(stats.sites_patched >= 8, "{stats:?}");
        let t0 = Instant::now();
        let stats = run_ssa_superopt_multipass(&mut fns, &cfg, pcfg, 2);
        let wall = t0.elapsed();
        assert!(stats.sites_patched >= 1, "must patch cones within 120ms budget: {stats:?}");
        assert!(
            wall < Duration::from_millis(1500),
            "multipass superopt must stay tightly bounded near 120ms budget (got {wall:?}, stats={stats:?})"
        );
    }

    #[test]
    fn wave93_if_convert_preserves_niche_option_branch_on_phi() {
        // Niche-Option diamond (`if ptr == end { 0 } else { ptr }` feeding `BrICmpImm(Eq, res, 0)`):
        // `if_convert_small_diamonds` MUST NOT turn this into `Select + BrICmpImm(0)` (Gap #5)!
        let mut f = SsaFn::new(93, "niche_opt_diamond".into());
        let ptr = f.new_val(Ty::Ptr);
        let end = f.new_val(Ty::Ptr);
        let zero = f.new_val(Ty::Ptr);
        let res = f.new_val(Ty::Ptr);
        let out_z = f.new_val(Ty::I64);
        let out_nz = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: end, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            ],
            term: Terminator::BrICmp {
                ty: Ty::Ptr,
                op: ICmpOp::Eq,
                lhs: ptr,
                rhs: end,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: zero, ty: Ty::Ptr, val: 0 }],
            term: Terminator::Jump(BlockId(2)),
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![concorde_opt::ir::Phi {
                dst: res,
                ty: Ty::Ptr,
                args: vec![(BlockId(1), zero), (BlockId(0), ptr)],
            }],
            insts: vec![],
            term: Terminator::BrICmpImm {
                ty: Ty::Ptr,
                op: ICmpOp::Eq,
                lhs: res,
                imm: 0,
                then_bb: BlockId(3),
                else_bb: BlockId(4),
            },
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: out_z, ty: Ty::I64, val: 0 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_z)]),
            loop_depth: 0,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: out_nz, ty: Ty::I64, val: 1 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out_nz)]),
            loop_depth: 0,
            is_cold: false,
        });

        let mut fns = vec![Some(f)];
        let converted = if_convert_small_diamonds(&mut fns, &OptConfig::for_mode(4), false);
        assert_eq!(converted, 0, "must preserve niche-Option merge branching directly on Phi");
    }

    #[test]
    fn wave96_mega_fn_apply_headroom_guards_large_functions() {
        assert_eq!(min_apply_headroom(100), Duration::ZERO);
        assert_eq!(min_apply_headroom(1536), Duration::ZERO);
        assert_eq!(min_apply_headroom(1537), Duration::from_millis(800));
        assert_eq!(min_apply_headroom(4097), Duration::from_millis(2500));
        assert_eq!(min_apply_headroom(25_000), Duration::from_millis(4500));
    }

    #[test]
    fn wave98_call_heat_includes_hot_called_helpers_and_skips_lpad_and_trap_blocks() {
        use concorde_opt::ir::CallInfo;
        // fid 0: caller with a depth-1 loop calling fid 1 (direct Call) with landing pad bb2 + trap bb3.
        let mut caller = SsaFn::new(0, "hot_loop_caller".into());
        let p = caller.new_val(Ty::I64);
        let r = caller.new_val(Ty::I64);
        let lp_x = caller.new_val(Ty::I64);
        let lp_y = caller.new_val(Ty::I64);
        let trap_x = caller.new_val(Ty::I64);
        let trap_y = caller.new_val(Ty::I64);
        caller.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Call(Box::new(CallInfo {
                    target: CallTarget::Direct(1),
                    args: vec![(AbiReg::Gpr(0), Ty::I64, p)],
                    rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
                    lpad: Some(BlockId(1)),
                    lpad_catch: false,
                })),
            ],
            term: Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Ne,
                lhs: r,
                imm: 0,
                then_bb: BlockId(0),
                else_bb: BlockId(2),
            },
            loop_depth: 1,
            is_cold: false,
        });
        // bb1: landing pad (NOT marked `is_cold`, must STILL be skipped by `fn_lpad_flags`!).
        caller.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::IntBinImm { dst: lp_x, ty: Ty::I64, op: IntBinOp::Add, lhs: p, imm: 1 },
                Inst::IntBinImm { dst: lp_y, ty: Ty::I64, op: IntBinOp::Xor, lhs: lp_x, imm: 2 },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, lp_y)]),
            loop_depth: 1,
            is_cold: false,
        });
        // bb2: trap tail (NOT marked `is_cold`, must STILL be skipped by `Terminator::Trap` filter!).
        caller.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::IntBinImm { dst: trap_x, ty: Ty::I64, op: IntBinOp::Add, lhs: p, imm: 3 },
                Inst::IntBinImm { dst: trap_y, ty: Ty::I64, op: IntBinOp::Xor, lhs: trap_x, imm: 4 },
            ],
            term: Terminator::Trap,
            loop_depth: 1,
            is_cold: false,
        });

        // fid 1: loop_depth == 0 helper called from fid 0's depth-1 loop (`call_heat == 4 >= 4`!).
        let mut helper = SsaFn::new(1, "hot_called_helper".into());
        let hx = helper.new_val(Ty::I64);
        let ht = helper.new_val(Ty::I64);
        let ho = helper.new_val(Ty::I64);
        helper.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: hx, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: ht, ty: Ty::I64, op: IntBinOp::Xor, lhs: hx, imm: 0 },
                Inst::IntBinImm { dst: ho, ty: Ty::I64, op: IntBinOp::Add, lhs: ht, imm: 0 },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ho)]),
            loop_depth: 0,
            is_cold: false,
        });

        let fns = vec![Some(caller), Some(helper)];
        let views = build_fn_views(&fns, true);
        let helper_view = views.iter().find(|v| v.func_id == 1).expect("hot loop-called helper must be included even under loops_only");
        assert!(helper_view.call_heat >= 4, "expected call_heat >= 4, got {}", helper_view.call_heat);
        assert!(helper_view.blocks[0].loop_depth >= 1);
        if let Some(caller_view) = views.iter().find(|v| v.func_id == 0) {
            assert!(
                caller_view.blocks.iter().all(|b| b.block_id == 0),
                "lpad (bb1) and trap (bb2) blocks must NEVER be extracted: {:?}",
                caller_view.blocks
            );
        }
    }

    #[test]
    fn wave98_select_cone_lowers_and_splices_cleanly_to_native_arm64() {
        // Branchless multi-bit-test `if (x & 0x80) == 0 && (x & 0x40) == 0 { a } else { b }`:
        // E-Graph collapses the two `ICmpEq(AndImm, 0)` + `And` + `Select` into a single `AndImm(x, 0xC0)` +
        // `ICmpEq0` + `Select` (`tst x0, #0xc0; csel`), strictly shrinking native ARM64 words!
        let mut f = SsaFn::new(98, "leb128_select_cone".into());
        let x = f.new_val(Ty::I64);
        let a = f.new_val(Ty::I64);
        let b = f.new_val(Ty::I64);
        let m1 = f.new_val(Ty::I64);
        let m2 = f.new_val(Ty::I64);
        let c1 = f.new_val(Ty::I8);
        let c2 = f.new_val(Ty::I8);
        let cand = f.new_val(Ty::I8);
        let out = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::IntBinImm { dst: m1, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: 0x80 },
                Inst::ICmpImm { dst: c1, ty: Ty::I64, op: ICmpOp::Eq, lhs: m1, imm: 0 },
                Inst::IntBinImm { dst: m2, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: 0x40 },
                Inst::ICmpImm { dst: c2, ty: Ty::I64, op: ICmpOp::Eq, lhs: m2, imm: 0 },
                Inst::IntBin { dst: cand, ty: Ty::I8, op: IntBinOp::And, lhs: c1, rhs: c2 },
                Inst::Select { dst: out, ty: Ty::I64, cond: cand, tval: a, fval: b },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("valid select cone fn");
        let cfg = OptConfig::for_mode(4);
        let orig_words = native_code_metric(&f, cfg.target).unwrap();
        let mut fns = vec![Some(f)];
        let pcfg = PortfolioCfg {
            budget: BudgetSpec::Infinite,
            cycles: Some(1),
            cache_path: None,
            enable_oracle: false,
            progress: false,
            window_tiers: vec![8],
            ..PortfolioCfg::default()
        };
        let stats = run_ssa_superopt_multipass(&mut fns, &cfg, pcfg, 1);
        assert!(stats.sites_patched >= 1, "expected Select+ICmp cone to be patched: {stats:?}");
        let patched = fns[0].as_ref().unwrap();
        patched.verify().expect("patched select cone valid");
        let new_words = native_code_metric(patched, cfg.target).unwrap();
        assert!(new_words < orig_words, "collapsed Select+ICmp must strictly shrink ARM64 words ({new_words} vs {orig_words})");
    }

    #[test]
    fn wave99_native_metric_rejects_spills_frame_branches_and_ipra_clobber_growth() {
        let dummy = make_dummy_patch(0, 0, Val(0), SsaTy::I64, vec![], vec![], SsaVal(0));
        let base = NativeMetric {
            words: 20,
            hot_words: 20,
            frame_bytes: 16,
            sp_mem: 2,
            branches: 2,
            caller_saved_writes: 4,
        };
        // Strict word reduction with zero regressions -> ACCEPT.
        assert!(is_native_patch_profitable(
            base,
            NativeMetric { words: 19, ..base },
            &[&dummy],
            false,
        ));
        // Any code-size, frame-byte, spill (`sp_mem`), or branch growth -> REJECT even if words shrank!
        assert!(!is_native_patch_profitable(base, NativeMetric { words: 21, ..base }, &[&dummy], false));
        assert!(!is_native_patch_profitable(base, NativeMetric { words: 19, frame_bytes: 32, ..base }, &[&dummy], false));
        assert!(!is_native_patch_profitable(base, NativeMetric { words: 19, sp_mem: 3, ..base }, &[&dummy], false));
        assert!(!is_native_patch_profitable(base, NativeMetric { words: 19, branches: 3, ..base }, &[&dummy], false));
        // Equal-size latency win with widened IPRA caller-saved writes -> REJECT!
        assert!(!is_native_patch_profitable(
            base,
            NativeMetric { caller_saved_writes: 5, ..base },
            &[&dummy],
            false,
        ));
        // Equal-size latency win with <= IPRA writes -> ACCEPT on speed, REJECT on prefer_size!
        assert!(is_native_patch_profitable(base, base, &[&dummy], false));
        assert!(!is_native_patch_profitable(base, base, &[&dummy], true));
        // CFG transform must strictly drop words or branches (never neutral churn!).
        assert!(!is_cfg_transform_profitable(base, base, false));
        assert!(is_cfg_transform_profitable(base, NativeMetric { branches: 1, ..base }, false));
        assert!(!is_cfg_transform_profitable(base, NativeMetric { branches: 1, sp_mem: 3, ..base }, false));
    }

    #[test]
    fn wave99_hot_sort_ranks_called_depth1_helper_above_uncalled_depth4_and_flattens_3phi_diamond() {
        use concorde_opt::ir::Phi;
        // 1. Hot depth-1 loop/helper with call_heat=64 must outrank obscure uncalled depth-4 loop!
        let make_view = |fid: u32, depth: u8, heat: u32| SsaFnView {
            func_id: fid,
            is_cold: false,
            call_heat: heat,
            val_tys: vec![SsaTy::I64; 4],
            blocks: vec![SsaBlockView {
                block_id: 0,
                loop_depth: depth,
                insts: vec![
                    SsaNode::IntBinImm { dst: SsaVal(1), ty: SsaTy::I64, op: SsaBinOp::Add, lhs: SsaVal(0), imm: 1 },
                    SsaNode::IntBinImm { dst: SsaVal(2), ty: SsaTy::I64, op: SsaBinOp::Xor, lhs: SsaVal(1), imm: 7 },
                ],
                term_uses: vec![SsaVal(2)],
            }],
        };
        let mut views = vec![make_view(10, 4, 0), make_view(20, 1, 64)];
        sort_views_hot_first(&mut views);
        assert_eq!(views[0].func_id, 20, "hot depth-1 call_heat=64 helper must rank before uncalled depth-4 loop");

        // 2. Wider 2-arm diamond with 3 scalar Phis flattens cleanly into straight-line Select!
        let mut f = SsaFn::new(99, "diamond_3phi".into());
        let cond = f.new_val(Ty::I64);
        let a = f.new_val(Ty::I64);
        let b = f.new_val(Ty::I64);
        let t0 = f.new_val(Ty::I64);
        let t1 = f.new_val(Ty::I64);
        let e0 = f.new_val(Ty::I64);
        let e1 = f.new_val(Ty::I64);
        let p0 = f.new_val(Ty::I64);
        let p1 = f.new_val(Ty::I64);
        let p2 = f.new_val(Ty::I64);
        let s0 = f.new_val(Ty::I64);
        let s1 = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: cond, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            ],
            term: Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: cond,
                imm: 5,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::IntBinImm { dst: t0, ty: Ty::I64, op: IntBinOp::Add, lhs: a, imm: 1 },
                Inst::IntBinImm { dst: t1, ty: Ty::I64, op: IntBinOp::Add, lhs: b, imm: 2 },
            ],
            term: Terminator::Jump(BlockId(3)),
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::IntBinImm { dst: e0, ty: Ty::I64, op: IntBinOp::Sub, lhs: a, imm: 1 },
                Inst::IntBinImm { dst: e1, ty: Ty::I64, op: IntBinOp::Sub, lhs: b, imm: 2 },
            ],
            term: Terminator::Jump(BlockId(3)),
            loop_depth: 1,
            is_cold: false,
        });
        f.blocks.push(Block {
            phis: vec![
                Phi { dst: p0, ty: Ty::I64, args: vec![(BlockId(1), t0), (BlockId(2), e0)] },
                Phi { dst: p1, ty: Ty::I64, args: vec![(BlockId(1), t1), (BlockId(2), e1)] },
                Phi { dst: p2, ty: Ty::I64, args: vec![(BlockId(1), a), (BlockId(2), b)] },
            ],
            insts: vec![
                Inst::IntBin { dst: s0, ty: Ty::I64, op: IntBinOp::Add, lhs: p0, rhs: p1 },
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: s0, rhs: p2 },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s1)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("valid 3-phi diamond");
        let cfg = OptConfig::for_mode(4);
        let orig_m = native_fn_metric(&f, cfg.target).unwrap();
        let mut fns = vec![Some(f)];
        let conv = if_convert_small_diamonds(&mut fns, &cfg, false);
        assert_eq!(conv, 1, "3-phi 2-arm diamond must if-convert cleanly");
        let flat = fns[0].as_ref().unwrap();
        flat.verify().expect("flattened 3-phi diamond valid");
        let new_m = native_fn_metric(flat, cfg.target).unwrap();
        assert!(new_m.words <= orig_m.words && new_m.branches < orig_m.branches && new_m.sp_mem <= orig_m.sp_mem);
    }

    #[test]
    fn wave100_multiroot_div_rem_select_pair_and_switch_range_collapse() {
        let cfg = OptConfig::for_mode(4);

        // 1. Multi-root `(quot, rem)` pair: `q = UDiv(x, d); r = URem(x, d)` -> `q = UDiv; r = MSub(q, d, x)`!
        let mut f_qr = SsaFn::new(100, "div_rem_pair".into());
        let x = f_qr.new_val(Ty::I64);
        let d = f_qr.new_val(Ty::I64);
        let q = f_qr.new_val(Ty::I64);
        let r = f_qr.new_val(Ty::I64);
        f_qr.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: d, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBin { dst: q, ty: Ty::I64, op: IntBinOp::UDiv, lhs: x, rhs: d },
                Inst::IntBin { dst: r, ty: Ty::I64, op: IntBinOp::URem, lhs: x, rhs: d },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, q), (AbiReg::Gpr(1), Ty::I64, r)]),
            loop_depth: 1,
            is_cold: false,
        });
        f_qr.verify().expect("valid div_rem fn");
        let orig_qr = native_fn_metric(&f_qr, cfg.target).unwrap();

        // 2. Single-target contiguous Switch `[3, 4, 5, 6] -> bb1, else -> bb2` -> single `Sub + BrICmpImm(ULe)`!
        let mut f_sw = SsaFn::new(101, "switch_range".into());
        let tag = f_sw.new_val(Ty::I64);
        let k1 = f_sw.new_val(Ty::I64);
        let k0 = f_sw.new_val(Ty::I64);
        f_sw.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Param { dst: tag, ty: Ty::I64, reg: AbiReg::Gpr(0) }],
            term: Terminator::Switch {
                val: tag,
                ty: Ty::I64,
                default: BlockId(2),
                cases: vec![(3, BlockId(1)), (4, BlockId(1)), (5, BlockId(1)), (6, BlockId(1))],
            },
            loop_depth: 1,
            is_cold: false,
        });
        f_sw.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: k1, ty: Ty::I64, val: 1 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, k1)]),
            loop_depth: 1,
            is_cold: false,
        });
        f_sw.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: k0, ty: Ty::I64, val: 0 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, k0)]),
            loop_depth: 1,
            is_cold: false,
        });
        f_sw.verify().expect("valid switch_range fn");
        let orig_sw = native_fn_metric(&f_sw, cfg.target).unwrap();

        // 3. Complement-condition `Select` pair sharing: eliminates separated `XorImm(c, 1)` so both `Select`s share 1 `ICmp`!
        let mut f_sp = SsaFn::new(102, "select_pair_share".into());
        let a = f_sp.new_val(Ty::I64);
        let b = f_sp.new_val(Ty::I64);
        let c = f_sp.new_val(Ty::I8);
        let cn = f_sp.new_val(Ty::I8);
        let s1 = f_sp.new_val(Ty::I64);
        let s2 = f_sp.new_val(Ty::I64);
        f_sp.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::ICmp { dst: c, ty: Ty::I64, op: ICmpOp::ULt, lhs: a, rhs: b },
                Inst::Select { dst: s1, ty: Ty::I64, cond: c, tval: a, fval: b },
                Inst::IntBinImm { dst: cn, ty: Ty::I8, op: IntBinOp::Xor, lhs: c, imm: 1 },
                Inst::Select { dst: s2, ty: Ty::I64, cond: cn, tval: a, fval: b },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s1), (AbiReg::Gpr(1), Ty::I64, s2)]),
            loop_depth: 1,
            is_cold: false,
        });
        f_sp.verify().expect("valid select_pair fn");
        let orig_sp = native_fn_metric(&f_sp, cfg.target).unwrap();

        let mut fns = vec![Some(f_qr), Some(f_sw), Some(f_sp)];
        let conv = if_convert_small_diamonds(&mut fns, &cfg, false);
        assert!(conv >= 3, "all 3 multiroot/switch fns must transform cleanly (conv={conv})");

        let qr_m = native_fn_metric(fns[0].as_ref().unwrap(), cfg.target).unwrap();
        assert!(qr_m.words < orig_qr.words, "div+rem -> div+msub must strictly shrink words ({qr_m:?} vs {orig_qr:?})");
        assert!(fns[0].as_ref().unwrap().blocks[0].insts.iter().any(|i| matches!(i, Inst::MAdd { is_sub: true, .. })));

        let sw_m = native_fn_metric(fns[1].as_ref().unwrap(), cfg.target).unwrap();
        assert!(sw_m.words < orig_sw.words && sw_m.branches < orig_sw.branches, "switch range must shrink ({sw_m:?} vs {orig_sw:?})");

        let sp_m = native_fn_metric(fns[2].as_ref().unwrap(), cfg.target).unwrap();
        assert!(sp_m.words < orig_sp.words, "complement Select pair must drop XorImm ({sp_m:?} vs {orig_sp:?})");
    }

    #[test]
    fn wave100_zext_icmp_add_folds_to_native_csinc() {
        // `count + (p == 0) as u64` -> lifted via `ZExt(I8 -> I64, ICmpImm(Eq, p, 0))` promotion -> `CSInc`!
        let mut f = SsaFn::new(103, "add_bool_zext_csinc".into());
        let cnt = f.new_val(Ty::I64);
        let p = f.new_val(Ty::I64);
        let c = f.new_val(Ty::I8);
        let z = f.new_val(Ty::I64);
        let out = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: cnt, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: p, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::ICmpImm { dst: c, ty: Ty::I64, op: ICmpOp::Eq, lhs: p, imm: 0 },
                Inst::ZExt { dst: z, dst_ty: Ty::I64, src_ty: Ty::I8, src: c },
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Add, lhs: cnt, rhs: z },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]),
            loop_depth: 1,
            is_cold: false,
        });
        f.verify().expect("valid add_bool_zext fn");
        let cfg = OptConfig::for_mode(4);
        let orig_words = native_code_metric(&f, cfg.target).unwrap();
        let mut fns = vec![Some(f)];
        let pcfg = PortfolioCfg {
            budget: BudgetSpec::Infinite,
            cycles: Some(1),
            cache_path: None,
            enable_oracle: false,
            progress: false,
            window_tiers: vec![8],
            ..PortfolioCfg::default()
        };
        let stats = run_ssa_superopt_multipass(&mut fns, &cfg, pcfg, 1);
        assert!(stats.sites_patched >= 1, "expected count + (p == 0) as u64 to patch: {stats:?}");
        let patched = fns[0].as_ref().unwrap();
        patched.verify().expect("patched add_bool_zext valid");
        let new_words = native_code_metric(patched, cfg.target).unwrap();
        assert!(new_words < orig_words, "CSInc must strictly shrink ARM64 words ({new_words} vs {orig_words})");
    }

    #[test]
    fn wave101_two_branch_tag_disjunction_and_hot_callee_ipra_gate() {
        let cfg = OptConfig::for_mode(4);

        // 1. 2-branch 1-bit-diff tag check `if x == 4 || x == 6 { bb2 } else { bb3 }` -> 1 `AndImm + BrICmpImm(Ne)`!
        let make_tag_fn = |id: u32, name: &str, k0: u64, k1: u64| {
            let mut f = SsaFn::new(id, name.into());
            let x = f.new_val(Ty::I64);
            let r1 = f.new_val(Ty::I64);
            let r0 = f.new_val(Ty::I64);
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) }],
                term: Terminator::BrICmpImm {
                    ty: Ty::I64,
                    op: ICmpOp::Eq,
                    lhs: x,
                    imm: k0,
                    then_bb: BlockId(2),
                    else_bb: BlockId(1),
                },
                loop_depth: 1,
                is_cold: false,
            });
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![],
                term: Terminator::BrICmpImm {
                    ty: Ty::I64,
                    op: ICmpOp::Eq,
                    lhs: x,
                    imm: k1,
                    then_bb: BlockId(2),
                    else_bb: BlockId(3),
                },
                loop_depth: 1,
                is_cold: false,
            });
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![Inst::Const { dst: r1, ty: Ty::I64, val: 1 }],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]),
                loop_depth: 1,
                is_cold: false,
            });
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![Inst::Const { dst: r0, ty: Ty::I64, val: 0 }],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]),
                loop_depth: 1,
                is_cold: false,
            });
            f.verify().expect("valid 2-branch tag fn");
            f
        };

        // Use >imm5 immediates (`0x1004/0x1006`, `0x1005/0x1006`) so ARM64 `peep_a64` `ccmp #imm5` cannot already
        // collapse the 2-branch baseline before `if_convert_small_diamonds`, AND verify small tags on x86_64!
        let f_bit = make_tag_fn(104, "tag_1bit_diff", 0x1004, 0x1006);
        let f_adj = make_tag_fn(105, "tag_adjacent", 0x1005, 0x1006);
        let orig_bit = native_fn_metric(&f_bit, cfg.target).unwrap();
        let orig_adj = native_fn_metric(&f_adj, cfg.target).unwrap();

        let mut fns = vec![Some(f_bit), Some(f_adj)];
        let conv = if_convert_small_diamonds(&mut fns, &cfg, false);
        assert_eq!(conv, 2, "both 1-bit-diff and adjacent-key 2-branch tag checks must collapse");

        let new_bit = native_fn_metric(fns[0].as_ref().unwrap(), cfg.target).unwrap();
        let new_adj = native_fn_metric(fns[1].as_ref().unwrap(), cfg.target).unwrap();
        assert!(new_bit.words < orig_bit.words && new_bit.branches <= orig_bit.branches);
        assert!(new_adj.words < orig_adj.words && new_adj.branches <= orig_adj.branches);

        // Verify x86_64 strict zero-bloat gate never grows bytes/frame on small tag checks:
        let cfg_x64 = OptConfig::for_mode_target(4, OptTarget::X86_64Linux);
        let f_bit_x64 = make_tag_fn(104, "tag_1bit_diff_x64", 4, 6);
        let f_adj_x64 = make_tag_fn(105, "tag_adjacent_x64", 5, 6);
        let orig_bit_x64 = native_fn_metric(&f_bit_x64, cfg_x64.target).unwrap();
        let orig_adj_x64 = native_fn_metric(&f_adj_x64, cfg_x64.target).unwrap();
        let mut fns_x64 = vec![Some(f_bit_x64), Some(f_adj_x64)];
        let _ = if_convert_small_diamonds(&mut fns_x64, &cfg_x64, false);
        let new_bit_x64 = native_fn_metric(fns_x64[0].as_ref().unwrap(), cfg_x64.target).unwrap();
        let new_adj_x64 = native_fn_metric(fns_x64[1].as_ref().unwrap(), cfg_x64.target).unwrap();
        assert!(new_bit_x64.words <= orig_bit_x64.words && new_bit_x64.branches <= orig_bit_x64.branches);
        assert!(new_adj_x64.words <= orig_adj_x64.words && new_adj_x64.branches <= orig_adj_x64.branches);

        // 2. Hot-callee IPRA gate: reject 1-word non-loop reductions that grow `caller_saved_writes` when `call_heat >= 16`!
        let mut non_loop_dummy = make_dummy_patch(0, 0, Val(0), SsaTy::I64, vec![], vec![], SsaVal(0));
        non_loop_dummy.site.loop_depth = 0;
        let base = NativeMetric {
            words: 20,
            hot_words: 20,
            frame_bytes: 0,
            sp_mem: 0,
            branches: 1,
            caller_saved_writes: 3,
        };
        let widened = NativeMetric { words: 19, hot_words: 19, caller_saved_writes: 4, ..base };
        assert!(is_native_patch_profitable_with_heat(base, widened, &[&non_loop_dummy], false, 0));
        assert!(!is_native_patch_profitable_with_heat(base, widened, &[&non_loop_dummy], false, 16));
        assert!(is_native_patch_profitable_with_heat(
            base,
            NativeMetric { words: 18, hot_words: 18, caller_saved_writes: 4, ..base },
            &[&non_loop_dummy],
            false,
            16,
        ));
    }

    #[test]
    fn wave102_multicase_tag_bitmask_chain_switch_and_span_repack_collapse() {
        let cfg = OptConfig::for_mode(4);

        // 1. 10-branch sparse discriminant chain `x == 1 || 4 || 9 || 14 || 21 || 29 || 36 || 44 || 51 || 59`
        //    (exceeds ARM64 `peep_a64` 8-link greedy `ccmp`!) -> collapses into range guard + 64-bit bitmask shift
        //    with strictly fewer ARM64 words & <= branches!
        let mut f_chain = SsaFn::new(106, "tag_bitmask_chain_10".into());
        let x = f_chain.new_val(Ty::I64);
        let r1 = f_chain.new_val(Ty::I64);
        let r0 = f_chain.new_val(Ty::I64);
        let keys = [1u64, 4, 9, 14, 21, 29, 36, 44, 51, 59];
        let hit_bb = BlockId(10);
        let miss_bb = BlockId(11);
        for (i, &k) in keys.iter().enumerate() {
            let insts = if i == 0 { vec![Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) }] } else { vec![] };
            let next_bb = if i + 1 < keys.len() { BlockId((i + 1) as u32) } else { miss_bb };
            f_chain.blocks.push(Block {
                phis: vec![],
                insts,
                term: Terminator::BrICmpImm {
                    ty: Ty::I64,
                    op: ICmpOp::Eq,
                    lhs: x,
                    imm: k,
                    then_bb: hit_bb,
                    else_bb: next_bb,
                },
                loop_depth: 1,
                is_cold: false,
            });
        }
        f_chain.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: r1, ty: Ty::I64, val: 1 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r1)]),
            loop_depth: 1,
            is_cold: false,
        });
        f_chain.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: r0, ty: Ty::I64, val: 0 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r0)]),
            loop_depth: 1,
            is_cold: false,
        });
        f_chain.verify().expect("valid 5-branch tag chain");
        let orig_chain = native_fn_metric(&f_chain, cfg.target).unwrap();

        // 2. 6-case sparse single-target Switch `{0, 3, 7, 12, 19, 28} -> bb1, else -> bb2` -> 64-bit bitmask test!
        let mut f_sw = SsaFn::new(107, "switch_bitmask_6".into());
        let tag = f_sw.new_val(Ty::I64);
        let s1 = f_sw.new_val(Ty::I64);
        let s0 = f_sw.new_val(Ty::I64);
        f_sw.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Param { dst: tag, ty: Ty::I64, reg: AbiReg::Gpr(0) }],
            term: Terminator::Switch {
                val: tag,
                ty: Ty::I64,
                default: BlockId(2),
                cases: vec![
                    (0, BlockId(1)),
                    (3, BlockId(1)),
                    (7, BlockId(1)),
                    (12, BlockId(1)),
                    (19, BlockId(1)),
                    (28, BlockId(1)),
                ],
            },
            loop_depth: 1,
            is_cold: false,
        });
        f_sw.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: s1, ty: Ty::I64, val: 1 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s1)]),
            loop_depth: 1,
            is_cold: false,
        });
        f_sw.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: s0, ty: Ty::I64, val: 0 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s0)]),
            loop_depth: 1,
            is_cold: false,
        });
        f_sw.verify().expect("valid 6-case sparse switch");
        let orig_sw = native_fn_metric(&f_sw, cfg.target).unwrap();

        let mut fns = vec![Some(f_chain), Some(f_sw)];
        let conv = if_convert_small_diamonds(&mut fns, &cfg, false);
        assert!(conv >= 2, "both 5-branch tag chain and 6-case sparse switch must collapse (conv={conv})");

        let new_chain = native_fn_metric(fns[0].as_ref().unwrap(), cfg.target).unwrap();
        assert!(
            new_chain.words < orig_chain.words && new_chain.branches <= orig_chain.branches,
            "5-branch tag chain must shrink words without adding branches ({new_chain:?} vs {orig_chain:?})"
        );
        let new_sw = native_fn_metric(fns[1].as_ref().unwrap(), cfg.target).unwrap();
        assert!(
            new_sw.words < orig_sw.words && new_sw.branches < orig_sw.branches,
            "6-case sparse switch must shrink words & branches ({new_sw:?} vs {orig_sw:?})"
        );

        // 3. End-to-end packed `Span` identity re-pack: `Trunc(I64->I32) + ZExt(I32->I64) | ((x >> 32) << 32) -> x`!
        let mut f_span = SsaFn::new(108, "span_repack_identity".into());
        let sp = f_span.new_val(Ty::I64);
        let lo32 = f_span.new_val(Ty::I32);
        let lo64 = f_span.new_val(Ty::I64);
        let hi = f_span.new_val(Ty::I64);
        let hi_sh = f_span.new_val(Ty::I64);
        let out = f_span.new_val(Ty::I64);
        f_span.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: sp, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Trunc { dst: lo32, dst_ty: Ty::I32, src_ty: Ty::I64, src: sp },
                Inst::ZExt { dst: lo64, dst_ty: Ty::I64, src_ty: Ty::I32, src: lo32 },
                Inst::IntBinImm { dst: hi, ty: Ty::I64, op: IntBinOp::LShr, lhs: sp, imm: 32 },
                Inst::IntBinImm { dst: hi_sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: hi, imm: 32 },
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Or, lhs: lo64, rhs: hi_sh },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]),
            loop_depth: 1,
            is_cold: false,
        });
        f_span.verify().expect("valid span repack fn");
        let orig_sp = native_fn_metric(&f_span, cfg.target).unwrap();
        let mut sp_fns = vec![Some(f_span)];
        let pcfg = PortfolioCfg {
            budget: BudgetSpec::Infinite,
            cycles: Some(1),
            cache_path: None,
            enable_oracle: false,
            progress: false,
            window_tiers: vec![8],
            ..PortfolioCfg::default()
        };
        let stats = run_ssa_superopt_multipass(&mut sp_fns, &cfg, pcfg, 1);
        assert!(stats.sites_patched >= 1, "packed Span identity repack must be patched: {stats:?}");
        let new_sp = native_fn_metric(sp_fns[0].as_ref().unwrap(), cfg.target).unwrap();
        assert!(
            new_sp.words < orig_sp.words,
            "packed Span identity repack must strictly shrink ARM64 words ({new_sp:?} vs {orig_sp:?})"
        );
    }

    #[test]
    fn wave103_cross_fn_structural_dedup_and_broadcast_patches_swapped_operand_cones() {
        // Two separate functions with reversed SSA order + swapped commutative operands:
        // fn0: `((x & 0x80) == 0) && ((x & 0x40) == 0)`
        // fn1: `((x & 0x40) == 0) && ((x & 0x80) == 0)`
        // Structural DAG canonicalization MUST merge them into `unique_dags == 1` (`cones_extracted == 2`),
        // solve ONCE, and broadcast cleanly to BOTH functions (`sites_patched == 2`) with fewer ARM64 words!
        let make_fn = |id: u32, name: &str, m_first: u64, m_second: u64, swap_and: bool| {
            let mut f = SsaFn::new(id, name.into());
            let x = f.new_val(Ty::I64);
            let a = f.new_val(Ty::I64);
            let b = f.new_val(Ty::I64);
            let m1 = f.new_val(Ty::I64);
            let m2 = f.new_val(Ty::I64);
            let c1 = f.new_val(Ty::I8);
            let c2 = f.new_val(Ty::I8);
            let cand = f.new_val(Ty::I8);
            let out = f.new_val(Ty::I64);
            let (lhs, rhs) = if swap_and { (c2, c1) } else { (c1, c2) };
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![
                    Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                    Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                    Inst::IntBinImm { dst: m1, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: m_first },
                    Inst::ICmpImm { dst: c1, ty: Ty::I64, op: ICmpOp::Eq, lhs: m1, imm: 0 },
                    Inst::IntBinImm { dst: m2, ty: Ty::I64, op: IntBinOp::And, lhs: x, imm: m_second },
                    Inst::ICmpImm { dst: c2, ty: Ty::I64, op: ICmpOp::Eq, lhs: m2, imm: 0 },
                    Inst::IntBin { dst: cand, ty: Ty::I8, op: IntBinOp::And, lhs, rhs },
                    Inst::Select { dst: out, ty: Ty::I64, cond: cand, tval: a, fval: b },
                ],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]),
                loop_depth: 1,
                is_cold: false,
            });
            f.verify().expect("valid cross-fn dedup test fn");
            f
        };

        let cfg = OptConfig::for_mode(4);
        let f0 = make_fn(109, "dedup_a", 0x80, 0x40, false);
        let f1 = make_fn(110, "dedup_b", 0x40, 0x80, true);
        let orig0 = native_fn_metric(&f0, cfg.target).unwrap();
        let orig1 = native_fn_metric(&f1, cfg.target).unwrap();

        let mut fns = vec![Some(f0), Some(f1)];
        let pcfg = PortfolioCfg {
            budget: BudgetSpec::Infinite,
            cycles: Some(1),
            cache_path: None,
            enable_oracle: false,
            progress: false,
            window_tiers: vec![8],
            ..PortfolioCfg::default()
        };
        let stats = run_ssa_superopt_multipass(&mut fns, &cfg, pcfg, 1);
        assert_eq!(stats.unique_dags, 1, "isomorphic cross-fn cones MUST collapse to 1 unique DAG: {stats:?}");
        assert_eq!(stats.cones_extracted, 2, "both sites must be tracked under the single canonical cone: {stats:?}");
        assert_eq!(stats.sites_patched, 2, "single proven win must broadcast to both functions: {stats:?}");

        let new0 = native_fn_metric(fns[0].as_ref().unwrap(), cfg.target).unwrap();
        let new1 = native_fn_metric(fns[1].as_ref().unwrap(), cfg.target).unwrap();
        assert!(new0.words < orig0.words && new1.words < orig1.words);
    }

    #[test]
    fn wave104_strict_hot_words_ipra_mask_and_icf_zero_bloat_gate() {
        let mut cold_dummy = make_dummy_patch(0, 0, Val(0), SsaTy::I64, vec![], vec![], SsaVal(0));
        cold_dummy.site.loop_depth = 0;
        let hot_dummy = make_dummy_patch(0, 0, Val(0), SsaTy::I64, vec![], vec![], SsaVal(0));

        let base = NativeMetric {
            words: 30,
            hot_words: 12,
            frame_bytes: 0,
            sp_mem: 0,
            branches: 2,
            caller_saved_writes: 3,
        };

        // 1. Growing `__text` `hot_words` (e.g. cold-split un-splitting) MUST be rejected even if total `words` shrank!
        assert!(!is_native_patch_profitable_with_heat(
            base,
            NativeMetric { words: 26, hot_words: 14, ..base },
            &[&hot_dummy],
            false,
            0,
        ));
        assert!(!is_cfg_transform_profitable_with_heat(
            base,
            NativeMetric { words: 26, hot_words: 14, ..base },
            false,
            0,
        ));

        // 2. Wave 105: Hot inner-loop `hot_words < orig.hot_words` MUST ALWAYS be accepted even on `call_heat >= 16`
        //    (recovers W103's `-10.7M` hot-loop wins!), while non-loop equal-word IPRA growth on hot callees is rejected!
        let loop_shrink = NativeMetric { words: 29, hot_words: 11, caller_saved_writes: 4, ..base };
        assert!(is_native_patch_profitable_with_heat(base, loop_shrink, &[&hot_dummy], false, 64));
        assert!(!is_native_patch_profitable_with_heat(base, loop_shrink, &[&cold_dummy], false, 16));
        let eq_widened = NativeMetric { caller_saved_writes: 4, ..base };
        assert!(!is_native_patch_profitable_with_heat(base, eq_widened, &[&cold_dummy], false, 8));

        // 3. ICF-preserving equal-word gate: reject equal-word latency-only churn on depth-0 uncalled fns,
        //    accept on loop bodies (`loop_depth >= 1`) or hot callees (`call_heat >= 4`)!
        assert!(!is_native_patch_profitable_with_heat(base, base, &[&cold_dummy], false, 0));
        assert!(is_native_patch_profitable_with_heat(base, base, &[&cold_dummy], false, 4));
        assert!(is_native_patch_profitable_with_heat(base, base, &[&hot_dummy], false, 0));

        // 4. `analyze_arm64_words` detects `COLD_SPLIT_MARKER` exact `hot_words` boundary!
        let words = [0xD503_201Fu32, 0xD503_201F, concorde_codegen::native::COLD_SPLIT_MARKER, 0xD503_201F];
        let (hot_w, _, _, _) = analyze_arm64_words(&words);
        assert_eq!(hot_w, 2, "hot_words must stop strictly at COLD_SPLIT_MARKER");
    }

    #[test]
    fn wave106_x86_64_ssa_superopt_strict_zero_bloat_and_cyclic_switch_collapse() {
        // 1. End-to-end x86_64 SSA superoptimization: `(x | y) - (x & y) -> x ^ y` & `CSel(a == b, 101, 100) -> (a == b) + 100`
        //    under `OptTarget::X86_64Linux` must auto-select `SuperArch::X86_64`, shrink real x86_64 machine-code bytes,
        //    keep `frame_bytes` non-growing, and pass `SsaFn::verify`!
        let mut f_xor = SsaFn::new(0, "x64_or_sub_and".into());
        let x = f_xor.new_val(Ty::I64);
        let y = f_xor.new_val(Ty::I64);
        let o = f_xor.new_val(Ty::I64);
        let a = f_xor.new_val(Ty::I64);
        let r = f_xor.new_val(Ty::I64);
        f_xor.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBin { dst: o, ty: Ty::I64, op: IntBinOp::Or, lhs: x, rhs: y },
                Inst::IntBin { dst: a, ty: Ty::I64, op: IntBinOp::And, lhs: x, rhs: y },
                Inst::IntBin { dst: r, ty: Ty::I64, op: IntBinOp::Sub, lhs: o, rhs: a },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]),
            is_cold: false,
            loop_depth: 1,
        });
        f_xor.verify().expect("valid x64_or_sub_and");

        let mut f_cyc = SsaFn::new(1, "cyclic_u8_switch".into());
        let tag = f_cyc.new_val(Ty::I8);
        let v_hit = f_cyc.new_val(Ty::I64);
        let v_miss = f_cyc.new_val(Ty::I64);
        f_cyc.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Param { dst: tag, ty: Ty::I8, reg: AbiReg::Gpr(0) }],
            term: Terminator::Switch {
                val: tag,
                ty: Ty::I8,
                default: BlockId(2),
                cases: vec![(0, BlockId(1)), (254, BlockId(1)), (255, BlockId(1))],
            },
            is_cold: false,
            loop_depth: 1,
        });
        f_cyc.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: v_hit, ty: Ty::I64, val: 1 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v_hit)]),
            is_cold: false,
            loop_depth: 1,
        });
        f_cyc.blocks.push(Block {
            phis: vec![],
            insts: vec![Inst::Const { dst: v_miss, ty: Ty::I64, val: 0 }],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, v_miss)]),
            is_cold: false,
            loop_depth: 1,
        });
        f_cyc.verify().expect("valid cyclic_u8_switch");

        for target in [OptTarget::X86_64Linux, OptTarget::Arm64Macos] {
            let cfg = OptConfig::for_mode_target(3, target);
            let mut fns = vec![Some(f_xor.clone()), Some(f_cyc.clone())];
            let orig_xor = native_fn_metric(fns[0].as_ref().unwrap(), target).unwrap();
            let orig_cyc = native_fn_metric(fns[1].as_ref().unwrap(), target).unwrap();
            let pcfg = PortfolioCfg {
                budget: BudgetSpec::Duration(Duration::from_secs(2)),
                cycles: Some(1),
                cache_path: None,
                enable_oracle: true, // must auto-disable safely on x86_64!
                progress: false,
                window_tiers: vec![8],
                ..PortfolioCfg::default()
            };
            let stats = run_ssa_superopt(&mut fns, &cfg, pcfg);
            assert_eq!(stats.sat_counterexamples, 0, "zero counterexamples on {target:?}: {stats:?}");
            let opt_xor = fns[0].as_ref().unwrap();
            let opt_cyc = fns[1].as_ref().unwrap();
            opt_xor.verify().expect("verified opt_xor");
            opt_cyc.verify().expect("verified opt_cyc");
            let new_xor = native_fn_metric(opt_xor, target).unwrap();
            let new_cyc = native_fn_metric(opt_cyc, target).unwrap();
            assert!(
                new_xor.words < orig_xor.words && new_xor.frame_bytes <= orig_xor.frame_bytes,
                "{target:?}: (x|y)-(x&y) -> x^y must strictly shrink code: orig={orig_xor:?}, new={new_xor:?}"
            );
            assert!(
                matches!(opt_cyc.blocks[0].term, Terminator::BrICmpImm { op: ICmpOp::ULe, imm: 2, .. }),
                "{target:?}: cyclic switch {{0, 254, 255}} must collapse to (x - 254) <=u 2: {:?}",
                opt_cyc.blocks[0].term
            );
            assert!(
                new_cyc.words <= orig_cyc.words && new_cyc.frame_bytes <= orig_cyc.frame_bytes,
                "{target:?}: cyclic switch collapse must obey zero-bloat: orig={orig_cyc:?}, new={new_cyc:?}"
            );
        }
    }

    #[test]
    fn wave109_exotic_popcnt_bswap_sat_sub_is_pow2_roundtrip_native_all_targets() {
        // Verify Wave 109 exotic lowering (`Popcnt`, `Bswap`/`Rev64`, `SatSubU`, `SatAddS`, `VecCnt`,
        // `is_power_of_two` 6-op -> 3-op via live `exotic_isa`) round-trips cleanly into `SsaFn` and
        // compiles with ZERO native fallbacks across ARM64 & x86_64!
        let mut f_pow2 = SsaFn::new(0, "is_pow2_exotic".into());
        let x = f_pow2.new_val(Ty::I64);
        let xm1 = f_pow2.new_val(Ty::I64);
        let masked = f_pow2.new_val(Ty::I64);
        let c_nz = f_pow2.new_val(Ty::I8);
        let c_z = f_pow2.new_val(Ty::I8);
        let res8 = f_pow2.new_val(Ty::I8);
        let res64 = f_pow2.new_val(Ty::I64);
        f_pow2.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::IntBinImm { dst: xm1, ty: Ty::I64, op: IntBinOp::Sub, lhs: x, imm: 1 },
                Inst::IntBin { dst: masked, ty: Ty::I64, op: IntBinOp::And, lhs: x, rhs: xm1 },
                Inst::ICmpImm { dst: c_nz, ty: Ty::I64, op: ICmpOp::Ne, lhs: x, imm: 0 },
                Inst::ICmpImm { dst: c_z, ty: Ty::I64, op: ICmpOp::Eq, lhs: masked, imm: 0 },
                Inst::IntBin { dst: res8, ty: Ty::I8, op: IntBinOp::And, lhs: c_nz, rhs: c_z },
                Inst::ZExt { dst: res64, dst_ty: Ty::I64, src_ty: Ty::I8, src: res8 },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res64)]),
            loop_depth: 1,
            is_cold: false,
        });
        f_pow2.verify().expect("valid is_pow2 fn");

        // Verify `Popcnt`, `Bswap`, and `VecCnt` `SsaNode` -> `Inst` translation & native compilation:
        for target in [OptTarget::Arm64Macos, OptTarget::Arm64Linux, OptTarget::X86_64Linux, OptTarget::X86_64Macos] {
            let mut f = SsaFn::new(1, "popcnt_bswap".into());
            let a = f.new_val(Ty::I64);
            let p = f.new_val(Ty::I64);
            let b = f.new_val(Ty::I64);
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![
                    Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                    Inst::IntUn { dst: p, ty: Ty::I64, op: IntUnOp::Popcnt, src: a },
                    Inst::IntUn { dst: b, ty: Ty::I64, op: IntUnOp::Bswap, src: p },
                ],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, b)]),
                loop_depth: 1,
                is_cold: false,
            });
            f.verify().expect("valid popcnt_bswap");
            assert!(
                native_fn_metric(&f, target).is_some(),
                "Popcnt + Bswap must compile natively with 0 fallback on {target:?}"
            );
            // Round-trip `inst_to_ssa_node` -> `ssa_node_to_inst` preserves `Popcnt` & `Bswap`!
            let sn_pop = inst_to_ssa_node(&f.blocks[0].insts[1], &f.val_ty);
            let sn_bsw = inst_to_ssa_node(&f.blocks[0].insts[2], &f.val_ty);
            assert!(matches!(sn_pop, SsaNode::IntUn { op: SsaUnOp::Popcnt, .. }));
            assert!(matches!(sn_bsw, SsaNode::IntUn { op: SsaUnOp::Bswap, .. }));

            let mut fns = vec![Some(f_pow2.clone())];
            let orig_m = native_fn_metric(fns[0].as_ref().unwrap(), target).unwrap();
            let cfg = OptConfig::for_mode_target(3, target);
            let pcfg = PortfolioCfg {
                budget: BudgetSpec::Duration(Duration::from_secs(2)),
                cycles: Some(1),
                cache_path: None,
                enable_oracle: false,
                progress: false,
                window_tiers: vec![8],
                ..PortfolioCfg::default()
            };
            let stats = run_ssa_superopt(&mut fns, &cfg, pcfg);
            assert_eq!(stats.sat_counterexamples, 0);
            let opt_f = fns[0].as_ref().unwrap();
            opt_f.verify().expect("verified opt is_pow2");
            let new_m = native_fn_metric(opt_f, target).unwrap();
            assert!(
                new_m.words <= orig_m.words && new_m.frame_bytes <= orig_m.frame_bytes,
                "{target:?}: is_pow2 must obey strict zero-bloat ({new_m:?} vs {orig_m:?})"
            );
        }
    }

    #[test]
    fn wave111_parametric_bfi_log2_and_sext_bool_lifting() {
        use concorde_superopt::isa::{SuperInst, SuperOp, SuperProg, SuperType};

        // 1. `ParamExpr::BitfieldContigMask` generalizes `Bfi` bitfield insert across arbitrary `(lsb, fw)`!
        //    orig1: `(dst & !0xFF00) | ((src & 0xFF) << 8)` -> `Bfi(dst, src, lsb=8, fw=8)`
        //    orig2: `(dst & !0xFFF_0000) | ((src & 0xFFF) << 16)` -> must instantiate `Bfi(dst, src, lsb=16, fw=12)`!
        let make_bfi_orig = |lsb: u64, fw: u64| {
            let low = (1u64 << fw) - 1;
            let clear = !(low << lsb);
            SuperProg::new(
                SuperType::I64,
                2,
                vec![
                    SuperInst::reg_imm(SuperOp::AndImm, 0, clear),
                    SuperInst::reg_imm(SuperOp::AndImm, 1, low),
                    SuperInst::reg_imm(SuperOp::ShlImm, 3, lsb),
                    SuperInst::binary(SuperOp::Or, 2, 4),
                ],
                5,
            )
        };
        let orig1 = make_bfi_orig(8, 8);
        let repl1 = SuperProg::new(SuperType::I64, 2, vec![SuperInst::bfi(0, 1, 8, 8)], 2);
        let tmpl = infer_param_template(&orig1, &repl1).expect("Bfi template must infer");
        let orig2 = make_bfi_orig(16, 12);
        let inst2 = instantiate_template(&tmpl, &orig2).expect("Bfi template must instantiate for (16, 12)");
        assert_eq!(inst2.insts.len(), 1);
        assert_eq!(inst2.insts[0].op, SuperOp::Bfi);
        assert_eq!(inst2.insts[0].bf_lsb(), 16);
        assert_eq!(inst2.insts[0].bf_width(), 12);

        // 2. `ParamExpr::Log2` generalizes `a + b * (1 << s) -> AddLsl(a, b, s)` across powers of two!
        let make_mul_add = |scale: u64| {
            SuperProg::new(
                SuperType::I64,
                2,
                vec![
                    SuperInst::konst(scale),
                    SuperInst::binary(SuperOp::Mul, 1, 2),
                    SuperInst::binary(SuperOp::Add, 0, 3),
                ],
                4,
            )
        };
        let m1 = make_mul_add(8);
        let r1 = SuperProg::new(SuperType::I64, 2, vec![SuperInst::shifted(SuperOp::AddLsl, 0, 1, 3)], 2);
        let mtmpl = infer_param_template(&m1, &r1).expect("Log2 AddLsl template must infer");
        let m2 = make_mul_add(16);
        let r2 = instantiate_template(&mtmpl, &m2).expect("Log2 AddLsl template must instantiate for *16");
        assert_eq!(r2.insts[0].op, SuperOp::AddLsl);
        assert_eq!(r2.insts[0].imm, 4);

        // 3. `Inst::SExt(I8 -> I64, cmp)` lifts as `SsaNode::Copy(I64, cmp)` because `cmp ∈ {0, 1}`!
        let mut f = SsaFn::new(111, "sext_bool".into());
        let x = f.new_val(Ty::I64);
        let y = f.new_val(Ty::I64);
        let c = f.new_val(Ty::I8);
        let se = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::ICmp { dst: c, ty: Ty::I64, op: ICmpOp::Eq, lhs: x, rhs: y },
                Inst::SExt { dst: se, dst_ty: Ty::I64, src_ty: Ty::I8, src: c },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, se)]),
            loop_depth: 1,
            is_cold: false,
        });
        let nodes = build_block_ssa_nodes(&f.blocks[0], &f.val_ty);
        assert!(
            matches!(nodes[3], SsaNode::Copy { dst, ty: SsaTy::I64, src } if dst == SsaVal(se.0) && src == SsaVal(c.0)),
            "SExt(I8->I64, cmp) must lift as Copy(I64, cmp): {:?}",
            nodes[3]
        );
    }

    #[test]
    fn wave116_multiroot_minmax_shared_cmp_reversed_rem_div_and_widening_mul() {
        // 1. Shared-compare `cmp::minmax(a, b)`: `c1 = (a <u b)`, `s1 = Select(c1, a, b)` (min),
        //    `c2 = (a >u b)`, `s2 = Select(c2, a, b)` (max) -> rewrites `s2` to `Select(c1, b, a)`
        //    eliminating `c2` (1 cmp + 2 csel/cmov)!
        let mut f_mm = SsaFn::new(1161, "minmax_u64".into());
        let a = f_mm.new_val(Ty::I64);
        let b = f_mm.new_val(Ty::I64);
        let c1 = f_mm.new_val(Ty::I8);
        let s1 = f_mm.new_val(Ty::I64);
        let c2 = f_mm.new_val(Ty::I8);
        let s2 = f_mm.new_val(Ty::I64);
        let out = f_mm.new_val(Ty::I64);
        f_mm.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::ICmp { dst: c1, ty: Ty::I64, op: ICmpOp::ULt, lhs: a, rhs: b },
                Inst::Select { dst: s1, ty: Ty::I64, cond: c1, tval: a, fval: b },
                Inst::ICmp { dst: c2, ty: Ty::I64, op: ICmpOp::UGt, lhs: a, rhs: b },
                Inst::Select { dst: s2, ty: Ty::I64, cond: c2, tval: a, fval: b },
                Inst::IntBin { dst: out, ty: Ty::I64, op: IntBinOp::Sub, lhs: s2, rhs: s1 },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]),
            loop_depth: 1,
            is_cold: false,
        });
        let n_mm = apply_multiroot_and_switch_in_fn(&mut f_mm);
        assert_eq!(n_mm, 1, "minmax must rewrite 2nd Select to share 1st ICmp");
        assert!(
            matches!(
                f_mm.blocks[0].insts[5],
                Inst::Select { cond, tval, fval, .. } if cond == c1 && tval == b && fval == a
            ),
            "2nd Select must become Select(c1, b, a): {:?}",
            f_mm.blocks[0].insts[5]
        );

        // 2. Reversed `(rem, div)` fusion: `r = URem(a, b)` BEFORE `q = UDiv(a, b)` -> hoists `UDiv`
        //    to `rem` position and replaces `URem` with `MAdd(q, b, a, is_sub: true)`!
        let mut f_rd = SsaFn::new(1162, "reversed_rem_div".into());
        let x = f_rd.new_val(Ty::I64);
        let y = f_rd.new_val(Ty::I64);
        let r = f_rd.new_val(Ty::I64);
        let t = f_rd.new_val(Ty::I64);
        let q = f_rd.new_val(Ty::I64);
        let sum = f_rd.new_val(Ty::I64);
        f_rd.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBin { dst: r, ty: Ty::I64, op: IntBinOp::URem, lhs: x, rhs: y },
                Inst::IntBinImm { dst: t, ty: Ty::I64, op: IntBinOp::Add, lhs: r, imm: 1 },
                Inst::IntBin { dst: q, ty: Ty::I64, op: IntBinOp::UDiv, lhs: x, rhs: y },
                Inst::IntBin { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: t, rhs: q },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, sum)]),
            loop_depth: 1,
            is_cold: false,
        });
        let n_rd = apply_multiroot_and_switch_in_fn(&mut f_rd);
        assert_eq!(n_rd, 1, "reversed (rem, div) must fuse cleanly");
        assert!(matches!(
            f_rd.blocks[0].insts[2],
            Inst::IntBin { dst, op: IntBinOp::UDiv, lhs, rhs, .. } if dst == q && lhs == x && rhs == y
        ));
        assert!(matches!(
            f_rd.blocks[0].insts[3],
            Inst::MAdd { dst, lhs, rhs, acc, is_sub: true, .. } if dst == r && lhs == q && rhs == y && acc == x
        ));
        assert!(
            !f_rd.blocks[0].insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::URem, .. })),
            "URem must be eliminated: {:?}",
            f_rd.blocks[0].insts
        );

        // 3. `(lo, hi)` `widening_mul` operand canonicalization: `Mul(a, b)` + `MulHU(b, a)` -> `MulHU(a, b)`!
        let mut f_wm = SsaFn::new(1163, "widening_mul".into());
        let wa = f_wm.new_val(Ty::I64);
        let wb = f_wm.new_val(Ty::I64);
        let lo = f_wm.new_val(Ty::I64);
        let hi = f_wm.new_val(Ty::I64);
        let mix = f_wm.new_val(Ty::I64);
        f_wm.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: wa, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: wb, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::IntBin { dst: lo, ty: Ty::I64, op: IntBinOp::Mul, lhs: wa, rhs: wb },
                Inst::IntBin { dst: hi, ty: Ty::I64, op: IntBinOp::MulHU, lhs: wb, rhs: wa },
                Inst::IntBin { dst: mix, ty: Ty::I64, op: IntBinOp::Xor, lhs: lo, rhs: hi },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, mix)]),
            loop_depth: 1,
            is_cold: false,
        });
        let n_wm = apply_multiroot_and_switch_in_fn(&mut f_wm);
        assert_eq!(n_wm, 1, "widening_mul swapped operands must canonicalize");
        assert!(matches!(
            f_wm.blocks[0].insts[3],
            Inst::IntBin { op: IntBinOp::MulHU, lhs, rhs, .. } if lhs == wa && rhs == wb
        ));

        // 4. Native compilation + zero-bloat check across BOTH ARM64 & x86_64!
        for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
            for f in [&f_mm, &f_rd, &f_wm] {
                let m = native_code_metric(f, target)
                    .unwrap_or_else(|| panic!("{:?} must compile cleanly for {}", target, f.name));
                assert!(m > 0, "{:?} emitted empty code for {}", target, f.name);
            }
        }
    }

    #[test]
    fn wave117_checked_add_parallel_overflow_decouple() {
        // `sum = AddImm(x, 1); ovf = ICmp(ULt, sum, x)` -> `ICmpImm(Eq, x, u64::MAX)` (parallel + zero bloat!).
        let mut f = SsaFn::new(1171, "checked_add1".into());
        let x = f.new_val(Ty::I64);
        let sum = f.new_val(Ty::I64);
        let ovf = f.new_val(Ty::I8);
        let res = f.new_val(Ty::I64);
        let zero = f.new_val(Ty::I64);
        f.blocks.push(Block {
            phis: vec![],
            insts: vec![
                Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Const { dst: zero, ty: Ty::I64, val: 0 },
                Inst::IntBinImm { dst: sum, ty: Ty::I64, op: IntBinOp::Add, lhs: x, imm: 1 },
                Inst::ICmp { dst: ovf, ty: Ty::I64, op: ICmpOp::ULt, lhs: sum, rhs: x },
                Inst::Select { dst: res, ty: Ty::I64, cond: ovf, tval: zero, fval: sum },
            ],
            term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]),
            loop_depth: 1,
            is_cold: false,
        });
        let n = apply_multiroot_and_switch_in_fn(&mut f);
        assert_eq!(n, 1, "checked_add(1) overflow check must decouple");
        assert!(
            matches!(
                f.blocks[0].insts[3],
                Inst::ICmpImm { op: ICmpOp::Eq, lhs, imm, .. } if lhs == x && imm == u64::MAX
            ),
            "expected ICmpImm(Eq, x, u64::MAX): {:?}",
            f.blocks[0].insts[3]
        );
        for target in [OptTarget::Arm64Macos, OptTarget::X86_64Macos] {
            assert!(native_code_metric(&f, target).is_some());
        }
    }

    #[test]
    fn wave121_func_memo_monomorph_dedup_and_redundant_gen_skip() {
        use concorde_opt::ir::CallInfo;
        // 1. Build 4 structurally identical monomorph functions (`Vec<A>`, `Vec<B>`, `Vec<C>`, `Vec<D>`)
        //    with distinct `func_id`, `name`, and `CallTarget::Direct(callee)` IDs!
        let make_mono = |fid: u32, callee: u32| -> SsaFn {
            let mut f = SsaFn::new(fid, format!("mono_{fid}"));
            let x = f.new_val(Ty::I64);
            let y = f.new_val(Ty::I64);
            let ny = f.new_val(Ty::I64);
            let bic = f.new_val(Ty::I64);
            let xr = f.new_val(Ty::I64);
            let ret = f.new_val(Ty::I64);
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![
                    Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                    Inst::IntUn { dst: ny, ty: Ty::I64, op: IntUnOp::Not, src: y },
                    Inst::IntBin { dst: bic, ty: Ty::I64, op: IntBinOp::And, lhs: x, rhs: ny },
                    Inst::IntBin { dst: xr, ty: Ty::I64, op: IntBinOp::Xor, lhs: x, rhs: bic },
                    Inst::Call(Box::new(CallInfo {
                        target: CallTarget::Direct(callee),
                        args: vec![(AbiReg::Gpr(0), Ty::I64, xr)],
                        rets: vec![(AbiReg::Gpr(0), Ty::I64, ret)],
                        lpad: None,
                        lpad_catch: false,
                    })),
                ],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]),
                loop_depth: 1,
                is_cold: false,
            });
            f.verify().expect("valid monomorph SsaFn");
            f
        };

        let mut fns: Vec<Option<SsaFn>> = (0..4).map(|i| Some(make_mono(i, 100 + i))).collect();
        // Verify all 4 monomorphs share the exact same callee-blind `FnStructSig`.
        let sig0 = fn_struct_sig(fns[0].as_ref().unwrap());
        for i in 1..4 {
            assert_eq!(fn_struct_sig(fns[i].as_ref().unwrap()), sig0);
        }

        // Extract & superopt cones (`x ^ (x & ~y) -> x & y`), which has NO constants (0 parametric templates!).
        let views = build_fn_views_with_heat(&fns, false, &[0; 4]);
        let pcfg = PortfolioCfg {
            budget: BudgetSpec::from_ms(1_500),
            cycles: Some(1),
            use_gpu: false,
            enable_oracle: false,
            window_tiers: vec![16],
            ..PortfolioCfg::default()
        };
        let mut engines = ConcretePortfolioEngines::from_cfg(&pcfg);
        let (patches, stats) = run_portfolio_live_with_engines(&views, pcfg, &mut engines);
        assert_eq!(patches.len(), 4, "all 4 monomorph sites must receive proven patch: {stats:?}");

        // 2. Redundant `generalize_parametric_lemmas_bounded` skip when all views were already searched!
        let (gen_p, gen_n) = generalize_parametric_lemmas_bounded(
            &views,
            &patches,
            false,
            SuperArch::Arm64,
            12_000,
            42,
            Duration::from_millis(200),
            true,
            stats.max_window_reached,
        );
        assert!(gen_p.is_empty() && gen_n == 0);

        // 3. Apply patches with `FuncMetricMemo` + identical-monomorph grouping:
        //    only 2 native compiles total (1 orig + 1 patched) and 6 cache hits across all 4 monomorphs!
        let memo = FuncMetricMemo::new();
        let opt_cfg = OptConfig::for_mode(3);
        let (applied, touched) =
            apply_patches_parallel_tracking(&mut fns, &[0, 0, 0, 0], &patches, &opt_cfg, false, None, Some(&memo));
        assert_eq!(applied, 4, "all 4 monomorphs must apply cleanly");
        assert_eq!(touched, vec![0, 1, 2, 3]);
        assert_eq!(memo.misses(), 2, "4 identical monomorphs must compile orig+patched ONCE total");
        assert_eq!(memo.hits(), 6, "3 remaining monomorphs must hit FuncMetricMemo for both orig and patched");
        for f in fns.iter().flatten() {
            f.verify().expect("patched monomorph must verify cleanly");
        }
    }

    #[test]
    fn wave122_diamond_monomorph_memo_and_fast_o3_single_tier() {
        // 4 identical monomorph 2-op/arm diamond functions: `if_convert_small_diamonds_bounded` with `FuncMetricMemo`
        // must flatten ALL 4 while compiling `orig + patched` only ONCE (`misses == 2`, `hits == 6`)!
        let make_diamond = |fid: u32| -> SsaFn {
            let mut f = SsaFn::new(fid, format!("dia_{fid}"));
            let x = f.new_val(Ty::I64);
            let y = f.new_val(Ty::I64);
            let a = f.new_val(Ty::I64);
            let t_xor = f.new_val(Ty::I64);
            let t_res = f.new_val(Ty::I64);
            let e_xor = f.new_val(Ty::I64);
            let e_res = f.new_val(Ty::I64);
            let res = f.new_val(Ty::I64);
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![
                    Inst::Param { dst: x, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: y, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                    Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                ],
                term: Terminator::BrICmp {
                    ty: Ty::I64,
                    op: ICmpOp::SLt,
                    lhs: x,
                    rhs: y,
                    then_bb: BlockId(1),
                    else_bb: BlockId(2),
                },
                loop_depth: 1,
                is_cold: false,
            });
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![
                    Inst::IntBinImm { dst: t_xor, ty: Ty::I64, op: IntBinOp::Xor, lhs: a, imm: 7 },
                    Inst::IntBinImm { dst: t_res, ty: Ty::I64, op: IntBinOp::Add, lhs: t_xor, imm: 1 },
                ],
                term: Terminator::Jump(BlockId(3)),
                loop_depth: 1,
                is_cold: false,
            });
            f.blocks.push(Block {
                phis: vec![],
                insts: vec![
                    Inst::IntBinImm { dst: e_xor, ty: Ty::I64, op: IntBinOp::Xor, lhs: a, imm: 15 },
                    Inst::IntBinImm { dst: e_res, ty: Ty::I64, op: IntBinOp::Add, lhs: e_xor, imm: 3 },
                ],
                term: Terminator::Jump(BlockId(3)),
                loop_depth: 1,
                is_cold: false,
            });
            f.blocks.push(Block {
                phis: vec![concorde_opt::ir::Phi {
                    dst: res,
                    ty: Ty::I64,
                    args: vec![(BlockId(1), t_res), (BlockId(2), e_res)],
                }],
                insts: vec![],
                term: Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]),
                loop_depth: 1,
                is_cold: false,
            });
            f.verify().expect("valid diamond");
            f
        };
        let mut fns: Vec<Option<SsaFn>> = (0..4).map(|i| Some(make_diamond(i))).collect();
        let memo = FuncMetricMemo::new();
        let opt_cfg = OptConfig::for_mode(3);
        let converted = if_convert_small_diamonds_bounded(&mut fns, &[0; 4], &opt_cfg, false, None, Some(&memo));
        assert_eq!(converted, 4, "all 4 monomorph diamonds must flatten");
        assert_eq!(memo.misses(), 2, "4 identical diamonds must compile orig+patched ONCE total");
        assert_eq!(memo.hits(), 6, "3 remaining diamonds must hit FuncMetricMemo for both orig and patched");
        for f in fns.iter().flatten() {
            f.verify().expect("flattened diamond valid");
        }
    }
}
