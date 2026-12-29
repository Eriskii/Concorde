//! TPDE-style 2-Pass Zero-MachineIR Baseline x86_64 Code Generator (`tpde_x64`).
//!
//! Compiles an [`SsaFn`] directly into raw x86_64 machine code bytes (`Vec<u8>` + `Vec<X64Reloc>` +
//! `X64Unwind`) in two strictly linear passes with **zero** intermediate `X64Func` / `X64Block` / `X64Inst`
//! allocations:
//!
//! 1. **Pass 1 (`analyze`)**: Fast eligibility check (clean `None` fallback for `I128`/`V128`, atomics,
//!    unwinding landing pads, TLS, or oversized stack frames), iterative RPO block ordering, exact linear
//!    `last_use` + loop-backedge lifetime extension, cross-block/Phi home-slot assignment, and fixed
//!    `rbp`-relative stack-slot layout.
//! 2. **Pass 2 (`codegen`)**: Fused SysV AMD64 / Win64 rolling register allocator (caller-saved first,
//!    O(1) last-use release, Belady farthest-use eviction to lazy `[rbp - off]` slots, zero callee-saved
//!    clobbers) + direct x86_64 byte emission + `rel32` forward-branch patching + 1-shot prologue frame
//!    backpatching.

use std::cell::RefCell;

use concorde_codegen::ir::{ModuleBuf, NativeFn};

use crate::ir::{
    AbiReg, BlockId, CallTarget, FCmpOp, FltBinOp, FltUnOp, GlobalKind, ICmpOp, Inst, IntBinOp, IntUnOp,
    OvfOp, SsaFn, Terminator, Ty, Val,
};

use super::mir::{
    R8, R9, R10, R11, RAX, RBP, RCX, RDI, RDX, RSI, RSP, SYSV_ARG_GPRS, SYSV_ARG_XMMS, SYSV_RET_GPRS,
    SYSV_RET_XMMS, X64Cc, X64CompiledFn, X64Reloc, X64Unwind,
};
use super::{X64Target, into_native_fn};

/// Calling convention targeted by [`compile_fn`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpdeAbi {
    /// System V AMD64 (macOS / Linux x86_64).
    SysV,
    /// Microsoft x64 (Windows x86_64, 32-byte shadow/home space, XMM0..=XMM5 volatile).
    Win64,
}

const SYSV_ALLOC_GPRS: &[u8] = &[R10, R9, R8, RCX, RDX, RSI, RDI, RAX];
const WIN64_ALLOC_GPRS: &[u8] = &[R10, R9, R8, RDX, RCX, RAX];
const SYSV_ALLOC_XMMS: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];
const WIN64_ALLOC_XMMS: &[u8] = &[0, 1, 2, 3];

const WIN64_ARG_GPRS: [u8; 4] = [RCX, RDX, R8, R9];
const WIN64_ARG_XMMS: [u8; 4] = [0, 1, 2, 3];
const WIN64_RET_GPRS: [u8; 1] = [RAX];
const WIN64_RET_XMMS: [u8; 1] = [0];

const SCRATCH_GPR: u8 = R11;

impl TpdeAbi {
    #[inline]
    fn alloc_gprs(self) -> &'static [u8] {
        match self {
            TpdeAbi::SysV => SYSV_ALLOC_GPRS,
            TpdeAbi::Win64 => WIN64_ALLOC_GPRS,
        }
    }

    #[inline]
    fn alloc_xmms(self) -> &'static [u8] {
        match self {
            TpdeAbi::SysV => SYSV_ALLOC_XMMS,
            TpdeAbi::Win64 => WIN64_ALLOC_XMMS,
        }
    }

    #[inline]
    fn scratch_xmm(self) -> u8 {
        match self {
            TpdeAbi::SysV => 15,
            TpdeAbi::Win64 => 5,
        }
    }

    #[inline]
    fn scratch_xmm2(self) -> u8 {
        match self {
            TpdeAbi::SysV => 14,
            TpdeAbi::Win64 => 4,
        }
    }

    #[inline]
    fn arg_gprs(self) -> &'static [u8] {
        match self {
            TpdeAbi::SysV => &SYSV_ARG_GPRS,
            TpdeAbi::Win64 => &WIN64_ARG_GPRS,
        }
    }

    #[inline]
    fn arg_xmms(self) -> &'static [u8] {
        match self {
            TpdeAbi::SysV => &SYSV_ARG_XMMS,
            TpdeAbi::Win64 => &WIN64_ARG_XMMS,
        }
    }

    #[inline]
    fn ret_gprs(self) -> &'static [u8] {
        match self {
            TpdeAbi::SysV => &SYSV_RET_GPRS,
            TpdeAbi::Win64 => &WIN64_RET_GPRS,
        }
    }

    #[inline]
    fn ret_xmms(self) -> &'static [u8] {
        match self {
            TpdeAbi::SysV => &SYSV_RET_XMMS,
            TpdeAbi::Win64 => &WIN64_RET_XMMS,
        }
    }

    #[inline]
    fn shadow_space(self) -> u32 {
        match self {
            TpdeAbi::SysV => 0,
            TpdeAbi::Win64 => 32,
        }
    }
}

/// Hard frame cap keeping `[rsp]` strictly below the 4 KiB guard-page probe threshold.
const MAX_FRAME_BYTES: u32 = 3840;
const MAX_BLOCKS: usize = 4096;
const MAX_VALS: usize = 32_768;

/// Reusable Pass-1 / Pass-2 scratch buffers so compilation performs near-zero heap allocations.
#[derive(Default)]
struct TpdeScratch {
    rpo: Vec<u32>,
    rpo_pos: Vec<u32>,
    visited: Vec<u8>,
    dfs_stack: Vec<(u32, u32)>,
    blk_start: Vec<u32>,
    blk_end: Vec<u32>,
    def_blk: Vec<u32>,
    def_pos: Vec<u32>,
    last_use: Vec<u32>,
    cross_blk: Vec<u8>,
    slot_rbp_off: Vec<i32>,
    val_home: Vec<i32>,
    val_reg: Vec<u8>,
    val_dirty: Vec<u8>,
    bb_pc: Vec<usize>,
    fixups: Vec<(usize, u32)>,
    bytes: Vec<u8>,
    relocs: Vec<X64Reloc>,
}

thread_local! {
    static TPDE_SCRATCH: RefCell<TpdeScratch> = RefCell::new(TpdeScratch::default());
}

struct ScratchGuard(TpdeScratch);

impl ScratchGuard {
    fn take() -> Self {
        Self(TPDE_SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut())))
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        let s = &mut self.0;
        if s.bytes.capacity() <= 65_536 && s.val_home.capacity() <= MAX_VALS {
            let taken = std::mem::take(s);
            let _ = TPDE_SCRATCH.try_with(|slot| {
                *slot.borrow_mut() = taken;
            });
        }
    }
}

#[inline]
fn is_fp_ty(ty: Ty) -> bool {
    matches!(ty, Ty::F32 | Ty::F64)
}

#[inline]
fn is_supported_ty(ty: Ty) -> bool {
    matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64 | Ty::Ptr | Ty::F32 | Ty::F64)
}

#[inline]
fn align_up(v: u32, align: u32) -> u32 {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

#[inline]
fn fit_i32(val: u64, is64: bool) -> Option<i32> {
    if !is64 {
        Some(val as u32 as i32)
    } else {
        let s = val as i64;
        if s >= i32::MIN as i64 && s <= i32::MAX as i64 {
            Some(s as i32)
        } else {
            None
        }
    }
}

/// Summary statistics returned by [`compile_module_tpde_x64`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TpdeX64Stats {
    pub total_fns: usize,
    pub compiled_fns: usize,
    pub fallback_fns: usize,
}

/// Returns `true` when the user opted into TPDE 2-pass `-O0` baseline codegen via `CONCORDE_TPDE=1`.
#[inline]
pub fn tpde_enabled() -> bool {
    std::env::var_os("CONCORDE_TPDE").is_some_and(|v| v != "0" && !v.is_empty())
}

/// Compiles `f` via the 2-pass TPDE zero-MachineIR baseline backend.
/// Returns `None` cleanly for unsupported IR constructs so callers fall back seamlessly.
pub fn compile_fn(f: &SsaFn, _target: &X64Target, abi: TpdeAbi) -> Option<X64CompiledFn> {
    let mut guard = ScratchGuard::take();
    let s = &mut guard.0;
    let plan = analyze(f, abi, s)?;
    codegen(f, abi, &plan, s)
}

/// Convenience wrapper producing a linker-ready SysV [`NativeFn`] directly via TPDE.
pub fn compile_native(f: &SsaFn, target: &X64Target) -> Option<NativeFn> {
    compile_fn(f, target, TpdeAbi::SysV).map(into_native_fn)
}

/// Compiles all eligible functions in `m` directly via TPDE x86_64 (`-O0` `CONCORDE_TPDE=1` mode),
/// leaving unsupported functions (e.g. `I128`, atomics, landing pads, oversized frames) as `None`
/// for seamless x86_64 stencil fallback.
pub fn compile_module_tpde_x64(m: &mut ModuleBuf, target: &X64Target) -> TpdeX64Stats {
    let n_funcs = m.n_funcs;
    if n_funcs == 0 {
        return TpdeX64Stats::default();
    }
    let view = crate::lift::LiftView::from_module(m);
    let existing = m.native_fns.len();
    let already_native: Vec<bool> = (0..n_funcs)
        .map(|fi| fi < existing && m.native_fns[fi].is_some())
        .collect();

    let n_threads = if n_funcs >= 32 {
        std::thread::available_parallelism().map_or(1, |n| n.get()).min(8)
    } else {
        1
    };

    let mut results: Vec<Option<NativeFn>> = vec![None; n_funcs];
    if n_threads <= 1 {
        for fi in 0..n_funcs {
            if already_native[fi] {
                continue;
            }
            if let Some(ssa) = crate::lift::lift_fn_from_view(&view, fi as u32) {
                results[fi] = compile_native(&ssa, target);
            }
        }
    } else {
        let chunk = n_funcs.div_ceil(n_threads);
        std::thread::scope(|sc| {
            for (ci, slice) in results.chunks_mut(chunk).enumerate() {
                let start = ci * chunk;
                let view_ref = &view;
                let already_ref = &already_native;
                sc.spawn(move || {
                    for (off, slot) in slice.iter_mut().enumerate() {
                        let fi = start + off;
                        if already_ref[fi] {
                            continue;
                        }
                        if let Some(ssa) = crate::lift::lift_fn_from_view(view_ref, fi as u32) {
                            *slot = compile_native(&ssa, target);
                        }
                    }
                });
            }
        });
    }

    if m.native_fns.len() < n_funcs {
        m.native_fns.resize_with(n_funcs, || None);
    }
    let mut compiled_fns = 0usize;
    let mut fallback_fns = 0usize;
    for (fi, nf) in results.into_iter().enumerate() {
        if let Some(native) = nf {
            m.native_fns[fi] = Some(native);
            compiled_fns += 1;
        } else if !already_native[fi] {
            fallback_fns += 1;
        }
    }
    if compiled_fns > 0 {
        m.strip_plan = None;
    }
    TpdeX64Stats { total_fns: n_funcs, compiled_fns, fallback_fns }
}

struct Pass1Plan {
    /// Positive distance downward from `rbp` already consumed by `SsaFn.slots` + cross-block home slots.
    init_local_bytes: u32,
    /// Outgoing call stack argument area (includes Win64 32-byte shadow space when calls exist).
    out_args: u32,
}

/// Pass 1: Eligibility check, iterative RPO, loop-aware `last_use`, and `rbp`-relative slot/home layout.
fn analyze(f: &SsaFn, abi: TpdeAbi, s: &mut TpdeScratch) -> Option<Pass1Plan> {
    let n_blocks = f.blocks.len();
    let n_vals = f.val_ty.len();
    if n_blocks == 0 || n_blocks > MAX_BLOCKS || n_vals > MAX_VALS {
        return None;
    }
    for &ty in &f.val_ty {
        if !is_supported_ty(ty) {
            return None;
        }
    }

    // 1. Iterative RPO from entry block `0`.
    s.rpo.clear();
    s.rpo_pos.clear();
    s.rpo_pos.resize(n_blocks, u32::MAX);
    s.visited.clear();
    s.visited.resize(n_blocks, 0);
    s.dfs_stack.clear();
    s.visited[0] = 1;
    s.dfs_stack.push((0, 0));

    let mut succs_buf: Vec<u32> = Vec::new();
    while let Some((bi, next_idx)) = s.dfs_stack.pop() {
        succs_buf.clear();
        f.blocks[bi as usize].term.for_each_succ(|b| succs_buf.push(b.0));
        if (next_idx as usize) < succs_buf.len() {
            s.dfs_stack.push((bi, next_idx + 1));
            let succ = succs_buf[next_idx as usize];
            if (succ as usize) < n_blocks && s.visited[succ as usize] == 0 {
                s.visited[succ as usize] = 1;
                s.dfs_stack.push((succ, 0));
            }
        } else {
            s.rpo.push(bi);
        }
    }
    s.rpo.reverse();
    for (idx, &bi) in s.rpo.iter().enumerate() {
        s.rpo_pos[bi as usize] = idx as u32;
    }

    // 2. Eligibility scan + linear instruction positions + def/last_use + cross-block detection.
    s.blk_start.clear();
    s.blk_start.resize(n_blocks, 0);
    s.blk_end.clear();
    s.blk_end.resize(n_blocks, 0);
    s.def_blk.clear();
    s.def_blk.resize(n_vals, u32::MAX);
    s.def_pos.clear();
    s.def_pos.resize(n_vals, 0);
    s.last_use.clear();
    s.last_use.resize(n_vals, 0);
    s.cross_blk.clear();
    s.cross_blk.resize(n_vals, 0);

    let mut pos = 1u32;
    let mut out_args = 0u32;
    let mut has_calls = false;

    for &bi_u32 in &s.rpo {
        let bi = bi_u32 as usize;
        let blk = &f.blocks[bi];
        s.blk_start[bi] = pos;
        for phi in &blk.phis {
            if !is_supported_ty(phi.ty) {
                return None;
            }
            let vi = phi.dst.index();
            if vi >= n_vals {
                return None;
            }
            s.def_blk[vi] = bi_u32;
            s.def_pos[vi] = pos;
            s.cross_blk[vi] = 1;
            pos += 1;
        }
        for inst in &blk.insts {
            if !check_inst_supported(f, inst, abi, &mut out_args, &mut has_calls) {
                return None;
            }
            inst.for_each_def(|v| {
                let vi = v.index();
                if vi < n_vals {
                    s.def_blk[vi] = bi_u32;
                    s.def_pos[vi] = pos;
                }
            });
            pos += 1;
        }
        if !check_term_supported(&blk.term, abi) {
            return None;
        }
        pos += 1;
        s.blk_end[bi] = pos;
    }

    // Record exact last_use + cross-block flags across all reachable blocks.
    let mut bad_use = false;
    let mut loop_end: Vec<(u32, u32)> = Vec::new();
    for &bi_u32 in &s.rpo {
        let bi = bi_u32 as usize;
        let blk = &f.blocks[bi];
        let mut p = s.blk_start[bi] + blk.phis.len() as u32;
        for inst in &blk.insts {
            inst.for_each_use(|v| {
                let vi = v.index();
                if vi >= n_vals || s.def_blk[vi] == u32::MAX {
                    bad_use = true;
                } else {
                    if p > s.last_use[vi] {
                        s.last_use[vi] = p;
                    }
                    if s.def_blk[vi] != bi_u32 {
                        s.cross_blk[vi] = 1;
                    }
                }
            });
            p += 1;
        }
        let term_pos = p;
        blk.term.for_each_use(|v| {
            let vi = v.index();
            if vi >= n_vals || s.def_blk[vi] == u32::MAX {
                bad_use = true;
            } else {
                if term_pos > s.last_use[vi] {
                    s.last_use[vi] = term_pos;
                }
                if s.def_blk[vi] != bi_u32 {
                    s.cross_blk[vi] = 1;
                }
            }
        });

        // Phi incoming args are evaluated on the outgoing edge at `term_pos`.
        blk.term.for_each_succ(|succ| {
            let si = succ.index();
            if si >= n_blocks || s.rpo_pos[si] == u32::MAX {
                return;
            }
            if s.rpo_pos[si] <= s.rpo_pos[bi] {
                loop_end.push((s.blk_start[si], s.blk_end[bi]));
            }
            for phi in &f.blocks[si].phis {
                if let Some(&(_, arg)) = phi.args.iter().find(|&&(pred, _)| pred == BlockId(bi_u32)) {
                    let vi = arg.index();
                    if vi >= n_vals || s.def_blk[vi] == u32::MAX {
                        bad_use = true;
                    } else {
                        if term_pos > s.last_use[vi] {
                            s.last_use[vi] = term_pos;
                        }
                        s.cross_blk[vi] = 1;
                    }
                }
            }
        });
    }
    if bad_use {
        return None;
    }

    // Loop-exit lifetime extension for loop-invariant values live across backedges.
    for &(hdr_start, latch_end) in &loop_end {
        for vi in 0..n_vals {
            if s.def_blk[vi] != u32::MAX
                && s.def_pos[vi] < hdr_start
                && s.last_use[vi] >= hdr_start
                && s.last_use[vi] < latch_end
            {
                s.last_use[vi] = latch_end;
                s.cross_blk[vi] = 1;
            }
        }
    }

    if has_calls {
        out_args = out_args.max(abi.shadow_space());
    }

    // 3. Fixed `rbp`-relative layout for `SsaFn.slots` and cross-block/Phi home slots.
    s.slot_rbp_off.clear();
    s.slot_rbp_off.resize(f.slots.len(), 0);
    let mut local_bytes = 0u32;
    for (si, slot) in f.slots.iter().enumerate() {
        if slot.dead || slot.size == 0 {
            continue;
        }
        // `rbp` is guaranteed 16-byte aligned; fall back cleanly for over-aligned slots (`align > 16`).
        if slot.align > 16 {
            return None;
        }
        let sz = align_up(slot.size, slot.align.max(1));
        local_bytes = align_up(local_bytes.checked_add(sz)?, slot.align.max(1));
        if local_bytes > MAX_FRAME_BYTES {
            return None;
        }
        s.slot_rbp_off[si] = -(local_bytes as i32);
    }

    s.val_home.clear();
    s.val_home.resize(n_vals, 0);
    local_bytes = align_up(local_bytes, 8);
    for vi in 0..n_vals {
        if s.cross_blk[vi] != 0 && s.def_blk[vi] != u32::MAX {
            local_bytes = local_bytes.checked_add(8)?;
            if local_bytes + out_args > MAX_FRAME_BYTES {
                return None;
            }
            s.val_home[vi] = -(local_bytes as i32);
        }
    }

    Some(Pass1Plan { init_local_bytes: local_bytes, out_args })
}

fn check_inst_supported(f: &SsaFn, inst: &Inst, abi: TpdeAbi, out_args: &mut u32, has_calls: &mut bool) -> bool {
    match inst {
        Inst::Const { ty, .. }
        | Inst::Copy { ty, .. }
        | Inst::IntBin { ty, .. }
        | Inst::IntBinImm { ty, .. }
        | Inst::IntUn { ty, .. }
        | Inst::FltBin { ty, .. }
        | Inst::FltUn { ty, .. }
        | Inst::MAdd { ty, .. }
        | Inst::ICmp { ty, .. }
        | Inst::ICmpImm { ty, .. }
        | Inst::FCmp { ty, .. }
        | Inst::Select { ty, .. }
        | Inst::Load { ty, .. }
        | Inst::LoadIdx { ty, .. }
        | Inst::Store { ty, .. }
        | Inst::StoreIdx { ty, .. }
        | Inst::IntOvf { ty, .. } => is_supported_ty(*ty),
        Inst::SlotLoad { ty, slot, .. } | Inst::SlotStore { ty, slot, .. } => {
            is_supported_ty(*ty) && f.slots.get(slot.index()).is_some_and(|sl| !sl.dead && sl.size > 0)
        }
        Inst::Param { ty, reg, .. } => {
            if !is_supported_ty(*ty) {
                return false;
            }
            match *reg {
                AbiReg::Gpr(k) | AbiReg::GprSext(k) => (k as usize) < abi.arg_gprs().len(),
                AbiReg::Fpr(k) => (k as usize) < abi.arg_xmms().len(),
                AbiReg::Stack { .. } => true,
            }
        }
        Inst::StackAddr { slot, .. } => f.slots.get(slot.index()).is_some_and(|sl| !sl.dead && sl.size > 0),
        Inst::SlotCopy { dst_slot, src_slot, len, .. } => {
            *len <= 256
                && f.slots.get(dst_slot.index()).is_some_and(|sl| !sl.dead && sl.size > 0)
                && f.slots.get(src_slot.index()).is_some_and(|sl| !sl.dead && sl.size > 0)
        }
        Inst::MemCpy { len, .. } => *len <= 256,
        Inst::ParamAddr { .. }
        | Inst::PtrIdx { .. }
        | Inst::FpExt { .. }
        | Inst::FpTrunc { .. }
        | Inst::Prefetch { .. } => true,
        Inst::GlobalAddr { kind, .. } => !matches!(kind, GlobalKind::Tls(_)),
        Inst::ZExt { dst_ty, src_ty, .. }
        | Inst::SExt { dst_ty, src_ty, .. }
        | Inst::Trunc { dst_ty, src_ty, .. }
        | Inst::IntToFlt { dst_ty, src_ty, .. }
        | Inst::FltToInt { dst_ty, src_ty, .. } => is_supported_ty(*dst_ty) && is_supported_ty(*src_ty),
        Inst::Bitcast { dst_ty, .. } => is_supported_ty(*dst_ty),
        Inst::Call(ci) => {
            if ci.lpad.is_some() {
                return false;
            }
            *has_calls = true;
            for &(reg, ty, _) in &ci.args {
                if !is_supported_ty(ty) {
                    return false;
                }
                match reg {
                    AbiReg::Gpr(k) | AbiReg::GprSext(k) => {
                        if (k as usize) >= abi.arg_gprs().len() {
                            return false;
                        }
                    }
                    AbiReg::Fpr(k) => {
                        if (k as usize) >= abi.arg_xmms().len() {
                            return false;
                        }
                    }
                    AbiReg::Stack { off, .. } => {
                        let end = abi.shadow_space().saturating_add(off).saturating_add(8);
                        *out_args = (*out_args).max(end);
                    }
                }
            }
            for &(reg, ty, _) in &ci.rets {
                if !is_supported_ty(ty) {
                    return false;
                }
                match reg {
                    AbiReg::Gpr(k) | AbiReg::GprSext(k) => {
                        if (k as usize) >= abi.ret_gprs().len() {
                            return false;
                        }
                    }
                    AbiReg::Fpr(k) => {
                        if (k as usize) >= abi.ret_xmms().len() {
                            return false;
                        }
                    }
                    AbiReg::Stack { .. } => return false,
                }
            }
            true
        }
        Inst::Const128 { .. }
        | Inst::AtomicLoad { .. }
        | Inst::AtomicStore { .. }
        | Inst::AtomicRmw { .. }
        | Inst::AtomicCas { .. }
        | Inst::Fence { .. }
        | Inst::VecSplat { .. }
        | Inst::VecConst { .. }
        | Inst::VecLoad { .. }
        | Inst::VecStore { .. }
        | Inst::VecBin { .. }
        | Inst::VecUn { .. }
        | Inst::VecBsl { .. }
        | Inst::VecExtract { .. }
        | Inst::VecInsert { .. }
        | Inst::VecLow { .. }
        | Inst::VecReduceAdd { .. }
        | Inst::VecReduce { .. }
        | Inst::VecAnyTrue { .. }
        | Inst::VecFirstTrue { .. }
        | Inst::VecExt { .. }
        | Inst::VecTbl { .. } => false,
    }
}

fn check_term_supported(term: &Terminator, abi: TpdeAbi) -> bool {
    match term {
        Terminator::Jump(_) | Terminator::BrIf { .. } | Terminator::Trap | Terminator::Unreachable => true,
        Terminator::BrICmp { ty, .. } | Terminator::BrICmpImm { ty, .. } | Terminator::Switch { ty, .. } => {
            is_supported_ty(*ty)
        }
        Terminator::Ret(vals) => vals.iter().all(|&(reg, ty, _)| {
            is_supported_ty(ty)
                && match reg {
                    AbiReg::Gpr(k) | AbiReg::GprSext(k) => (k as usize) < abi.ret_gprs().len(),
                    AbiReg::Fpr(k) => (k as usize) < abi.ret_xmms().len(),
                    AbiReg::Stack { .. } => false,
                }
        }),
        Terminator::TailCall { args, .. } => args.iter().all(|&(reg, ty, _)| {
            is_supported_ty(ty)
                && match reg {
                    AbiReg::Gpr(k) | AbiReg::GprSext(k) => (k as usize) < abi.arg_gprs().len(),
                    AbiReg::Fpr(k) => (k as usize) < abi.arg_xmms().len(),
                    AbiReg::Stack { .. } => false,
                }
        }),
    }
}

const NO_REG: u8 = u8::MAX;
const NO_VAL: u32 = u32::MAX;

/// Pass 2 fused rolling register allocator + direct x86_64 machine-code byte encoder.
struct TpdeGen<'a> {
    f: &'a SsaFn,
    abi: TpdeAbi,
    s: &'a mut TpdeScratch,
    /// `gpr_owner[r]` = SSA value index currently residing in GPR `r`, or `NO_VAL`.
    gpr_owner: [u32; 16],
    /// `xmm_owner[r]` = SSA value index currently residing in XMM `r`, or `NO_VAL`.
    xmm_owner: [u32; 16],
    /// Current dynamic negative `rbp` local/spill watermark (starts at `plan.init_local_bytes`).
    local_bytes: u32,
    out_args: u32,
    cur_pos: u32,
    overflowed: bool,
}

impl<'a> TpdeGen<'a> {
    // ---- Raw x86_64 byte emission primitives ----

    #[inline]
    fn pc(&self) -> usize {
        self.s.bytes.len()
    }

    #[inline]
    fn b(&mut self, v: u8) {
        self.s.bytes.push(v);
    }

    #[inline]
    fn slice(&mut self, data: &[u8]) {
        self.s.bytes.extend_from_slice(data);
    }

    #[inline]
    fn i32(&mut self, v: i32) {
        self.s.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u32(&mut self, v: u32) {
        self.s.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn u64(&mut self, v: u64) {
        self.s.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn rex(&mut self, w: bool, reg: u8, idx: u8, rm: u8, force: bool) {
        let v = 0x40
            | (u8::from(w) << 3)
            | (((reg >> 3) & 1) << 2)
            | (((idx >> 3) & 1) << 1)
            | ((rm >> 3) & 1);
        if v != 0x40 || force {
            self.b(v);
        }
    }

    #[inline]
    fn modrm_rr(&mut self, reg: u8, rm: u8) {
        self.b(0xC0 | ((reg & 7) << 3) | (rm & 7));
    }

    fn modrm_mem(&mut self, reg: u8, base: u8, disp: i32) {
        let r = (reg & 7) << 3;
        let b = base & 7;
        let need_sib = b == 4;
        if disp == 0 && b != 5 {
            self.b(r | b);
            if need_sib {
                self.b(0x24);
            }
        } else if (-128..=127).contains(&disp) {
            self.b(0x40 | r | b);
            if need_sib {
                self.b(0x24);
            }
            self.b(disp as i8 as u8);
        } else {
            self.b(0x80 | r | b);
            if need_sib {
                self.b(0x24);
            }
            self.i32(disp);
        }
    }

    fn modrm_sib(&mut self, reg: u8, base: u8, idx: u8, scale_log2: u8, disp: i32) {
        let r = (reg & 7) << 3;
        let b = base & 7;
        let sib = ((scale_log2 & 3) << 6) | ((idx & 7) << 3) | b;
        if disp == 0 && b != 5 {
            self.b(r | 4);
            self.b(sib);
        } else if (-128..=127).contains(&disp) {
            self.b(0x40 | r | 4);
            self.b(sib);
            self.b(disp as i8 as u8);
        } else {
            self.b(0x80 | r | 4);
            self.b(sib);
            self.i32(disp);
        }
    }

    #[inline]
    fn emit_mov_rr(&mut self, is64: bool, dst: u8, src: u8) {
        if dst == src && is64 {
            return;
        }
        self.rex(is64, src, 0, dst, false);
        self.b(0x89);
        self.modrm_rr(src, dst);
    }

    fn emit_mov_imm(&mut self, is64: bool, dst: u8, val: u64) {
        let v = if is64 { val } else { val & 0xFFFF_FFFF };
        if v == 0 {
            self.rex(false, dst, 0, dst, false);
            self.b(0x31);
            self.modrm_rr(dst, dst);
        } else if v <= u32::MAX as u64 {
            self.rex(false, 0, 0, dst, false);
            self.b(0xB8 | (dst & 7));
            self.u32(v as u32);
        } else if let Some(s32) = fit_i32(v, true) {
            self.rex(true, 0, 0, dst, false);
            self.b(0xC7);
            self.modrm_rr(0, dst);
            self.i32(s32);
        } else {
            self.rex(true, 0, 0, dst, false);
            self.b(0xB8 | (dst & 7));
            self.u64(v);
        }
    }

    fn emit_load_gpr(&mut self, dst: u8, ty: Ty, base: u8, disp: i32) {
        match ty {
            Ty::I8 => {
                self.rex(false, dst, 0, base, false);
                self.slice(&[0x0F, 0xB6]);
                self.modrm_mem(dst, base, disp);
            }
            Ty::I16 => {
                self.rex(false, dst, 0, base, false);
                self.slice(&[0x0F, 0xB7]);
                self.modrm_mem(dst, base, disp);
            }
            Ty::I32 => {
                self.rex(false, dst, 0, base, false);
                self.b(0x8B);
                self.modrm_mem(dst, base, disp);
            }
            Ty::I64 | Ty::Ptr => {
                self.rex(true, dst, 0, base, false);
                self.b(0x8B);
                self.modrm_mem(dst, base, disp);
            }
            _ => unreachable!(),
        }
    }

    fn emit_store_gpr(&mut self, src: u8, ty: Ty, base: u8, disp: i32) {
        match ty {
            Ty::I8 => {
                self.rex(false, src, 0, base, (4..=7).contains(&src));
                self.b(0x88);
                self.modrm_mem(src, base, disp);
            }
            Ty::I16 => {
                self.b(0x66);
                self.rex(false, src, 0, base, false);
                self.b(0x89);
                self.modrm_mem(src, base, disp);
            }
            Ty::I32 => {
                self.rex(false, src, 0, base, false);
                self.b(0x89);
                self.modrm_mem(src, base, disp);
            }
            Ty::I64 | Ty::Ptr => {
                self.rex(true, src, 0, base, false);
                self.b(0x89);
                self.modrm_mem(src, base, disp);
            }
            _ => unreachable!(),
        }
    }

    fn emit_load_xmm(&mut self, dst: u8, is_f64: bool, base: u8, disp: i32) {
        self.b(if is_f64 { 0xF2 } else { 0xF3 });
        self.rex(false, dst, 0, base, false);
        self.slice(&[0x0F, 0x10]);
        self.modrm_mem(dst, base, disp);
    }

    fn emit_store_xmm(&mut self, src: u8, is_f64: bool, base: u8, disp: i32) {
        self.b(if is_f64 { 0xF2 } else { 0xF3 });
        self.rex(false, src, 0, base, false);
        self.slice(&[0x0F, 0x11]);
        self.modrm_mem(src, base, disp);
    }

    #[inline]
    fn emit_movaps_rr(&mut self, dst: u8, src: u8) {
        if dst == src {
            return;
        }
        self.rex(false, dst, 0, src, false);
        self.slice(&[0x0F, 0x28]);
        self.modrm_rr(dst, src);
    }

    fn emit_lea(&mut self, dst: u8, base: u8, disp: i32) {
        self.rex(true, dst, 0, base, false);
        self.b(0x8D);
        self.modrm_mem(dst, base, disp);
    }

    fn emit_alu_rr(&mut self, is64: bool, opc: u8, dst: u8, rhs: u8) {
        self.rex(is64, rhs, 0, dst, false);
        self.b(opc);
        self.modrm_rr(rhs, dst);
    }

    fn emit_alu_imm(&mut self, is64: bool, ext: u8, dst: u8, imm: i32) {
        self.rex(is64, 0, 0, dst, false);
        if (-128..=127).contains(&imm) {
            self.b(0x83);
            self.modrm_rr(ext, dst);
            self.b(imm as i8 as u8);
        } else {
            self.b(0x81);
            self.modrm_rr(ext, dst);
            self.i32(imm);
        }
    }

    fn emit_extend(&mut self, dst: u8, dst_64: bool, src_bits: u32, signed: bool, src: u8) {
        match (src_bits, signed) {
            (8, false) => {
                self.rex(false, dst, 0, src, (4..=7).contains(&src));
                self.slice(&[0x0F, 0xB6]);
                self.modrm_rr(dst, src);
            }
            (8, true) => {
                self.rex(dst_64, dst, 0, src, (4..=7).contains(&src));
                self.slice(&[0x0F, 0xBE]);
                self.modrm_rr(dst, src);
            }
            (16, false) => {
                self.rex(false, dst, 0, src, false);
                self.slice(&[0x0F, 0xB7]);
                self.modrm_rr(dst, src);
            }
            (16, true) => {
                self.rex(dst_64, dst, 0, src, false);
                self.slice(&[0x0F, 0xBF]);
                self.modrm_rr(dst, src);
            }
            (32, false) => {
                self.emit_mov_rr(false, dst, src);
            }
            (32, true) => {
                self.rex(true, dst, 0, src, false);
                self.b(0x63);
                self.modrm_rr(dst, src);
            }
            _ => self.emit_mov_rr(true, dst, src),
        }
    }

    fn emit_setcc(&mut self, dst: u8, cc: X64Cc) {
        self.rex(false, 0, 0, dst, (4..=7).contains(&dst));
        self.slice(&[0x0F, 0x90 | (cc as u8)]);
        self.modrm_rr(0, dst);
        self.emit_extend(dst, false, 8, false, dst);
    }

    fn emit_jmp_bb(&mut self, target_bb: u32) {
        self.b(0xE9);
        let disp_off = self.pc();
        self.i32(0);
        self.s.fixups.push((disp_off, target_bb));
    }

    fn emit_jcc_bb(&mut self, cc: X64Cc, target_bb: u32) {
        self.slice(&[0x0F, 0x80 | (cc as u8)]);
        let disp_off = self.pc();
        self.i32(0);
        self.s.fixups.push((disp_off, target_bb));
    }

    fn emit_jcc_local(&mut self, cc: X64Cc) -> usize {
        self.slice(&[0x0F, 0x80 | (cc as u8)]);
        let disp_off = self.pc();
        self.i32(0);
        disp_off
    }

    fn emit_jmp_local(&mut self) -> usize {
        self.b(0xE9);
        let disp_off = self.pc();
        self.i32(0);
        disp_off
    }

    fn patch_local(&mut self, disp_off: usize) {
        let rel = (self.pc() as isize) - (disp_off as isize + 4);
        self.s.bytes[disp_off..disp_off + 4].copy_from_slice(&(rel as i32).to_le_bytes());
    }

    fn emit_epilogue(&mut self) {
        self.slice(&[0x48, 0x89, 0xEC, 0x5D, 0xC3]); // mov rsp, rbp; pop rbp; ret
    }

    // ---- Rolling Register Allocator (O(1) last-use free + farthest-use Belady eviction) ----

    fn ensure_home_slot(&mut self, vi: usize) -> i32 {
        let off = self.s.val_home[vi];
        if off != 0 {
            return off;
        }
        self.local_bytes = self.local_bytes.saturating_add(8);
        if self.local_bytes + self.out_args > MAX_FRAME_BYTES {
            self.overflowed = true;
        }
        let neg = -(self.local_bytes as i32);
        self.s.val_home[vi] = neg;
        neg
    }

    fn evict_gpr(&mut self, r: u8) {
        let vi = self.gpr_owner[r as usize];
        if vi == NO_VAL {
            return;
        }
        let u = vi as usize;
        if self.s.val_dirty[u] != 0 && (self.s.cross_blk[u] != 0 || self.s.last_use[u] >= self.cur_pos) {
            let off = self.ensure_home_slot(u);
            self.emit_store_gpr(r, Ty::I64, RBP, off);
            self.s.val_dirty[u] = 0;
        }
        self.s.val_reg[u] = NO_REG;
        self.gpr_owner[r as usize] = NO_VAL;
    }

    fn evict_xmm(&mut self, r: u8) {
        let vi = self.xmm_owner[r as usize];
        if vi == NO_VAL {
            return;
        }
        let u = vi as usize;
        if self.s.val_dirty[u] != 0 && (self.s.cross_blk[u] != 0 || self.s.last_use[u] >= self.cur_pos) {
            let off = self.ensure_home_slot(u);
            self.emit_store_xmm(r, true, RBP, off);
            self.s.val_dirty[u] = 0;
        }
        self.s.val_reg[u] = NO_REG;
        self.xmm_owner[r as usize] = NO_VAL;
    }

    /// Releases every register whose SSA value is provably dead (`last_use < cur_pos` and not dirty cross-block).
    fn free_dead_regs(&mut self) {
        for &r in self.abi.alloc_gprs() {
            let vi = self.gpr_owner[r as usize];
            if vi != NO_VAL {
                let u = vi as usize;
                if self.s.last_use[u] < self.cur_pos && self.s.cross_blk[u] == 0 {
                    self.s.val_reg[u] = NO_REG;
                    self.s.val_dirty[u] = 0;
                    self.gpr_owner[r as usize] = NO_VAL;
                }
            }
        }
        for &r in self.abi.alloc_xmms() {
            let vi = self.xmm_owner[r as usize];
            if vi != NO_VAL {
                let u = vi as usize;
                if self.s.last_use[u] < self.cur_pos && self.s.cross_blk[u] == 0 {
                    self.s.val_reg[u] = NO_REG;
                    self.s.val_dirty[u] = 0;
                    self.xmm_owner[r as usize] = NO_VAL;
                }
            }
        }
    }

    /// Flushes all dirty values that remain live (cross-block or `last_use >= cur_pos`) to `[rbp - off]`.
    fn flush_all_live(&mut self, keep_regs: bool) {
        for &r in self.abi.alloc_gprs() {
            let vi = self.gpr_owner[r as usize];
            if vi != NO_VAL {
                let u = vi as usize;
                if self.s.val_dirty[u] != 0 && (self.s.cross_blk[u] != 0 || self.s.last_use[u] >= self.cur_pos) {
                    let off = self.ensure_home_slot(u);
                    self.emit_store_gpr(r, Ty::I64, RBP, off);
                    self.s.val_dirty[u] = 0;
                }
                if !keep_regs {
                    self.s.val_reg[u] = NO_REG;
                    self.gpr_owner[r as usize] = NO_VAL;
                }
            }
        }
        for &r in self.abi.alloc_xmms() {
            let vi = self.xmm_owner[r as usize];
            if vi != NO_VAL {
                let u = vi as usize;
                if self.s.val_dirty[u] != 0 && (self.s.cross_blk[u] != 0 || self.s.last_use[u] >= self.cur_pos) {
                    let off = self.ensure_home_slot(u);
                    self.emit_store_xmm(r, true, RBP, off);
                    self.s.val_dirty[u] = 0;
                }
                if !keep_regs {
                    self.s.val_reg[u] = NO_REG;
                    self.xmm_owner[r as usize] = NO_VAL;
                }
            }
        }
    }

    fn alloc_gpr(&mut self, pinned: u16) -> u8 {
        let mut best_r = NO_REG;
        let mut best_dist = 0u32;
        for &r in self.abi.alloc_gprs() {
            if (pinned & (1 << r)) != 0 {
                continue;
            }
            let vi = self.gpr_owner[r as usize];
            if vi == NO_VAL {
                return r;
            }
            let u = vi as usize;
            if self.s.last_use[u] < self.cur_pos && self.s.cross_blk[u] == 0 {
                self.s.val_reg[u] = NO_REG;
                self.s.val_dirty[u] = 0;
                self.gpr_owner[r as usize] = NO_VAL;
                return r;
            }
            let dist = self.s.last_use[u].saturating_add(1);
            if best_r == NO_REG || dist > best_dist {
                best_r = r;
                best_dist = dist;
            }
        }
        self.evict_gpr(best_r);
        best_r
    }

    fn alloc_xmm(&mut self, pinned: u16) -> u8 {
        let mut best_r = NO_REG;
        let mut best_dist = 0u32;
        for &r in self.abi.alloc_xmms() {
            if (pinned & (1 << r)) != 0 {
                continue;
            }
            let vi = self.xmm_owner[r as usize];
            if vi == NO_VAL {
                return r;
            }
            let u = vi as usize;
            if self.s.last_use[u] < self.cur_pos && self.s.cross_blk[u] == 0 {
                self.s.val_reg[u] = NO_REG;
                self.s.val_dirty[u] = 0;
                self.xmm_owner[r as usize] = NO_VAL;
                return r;
            }
            let dist = self.s.last_use[u].saturating_add(1);
            if best_r == NO_REG || dist > best_dist {
                best_r = r;
                best_dist = dist;
            }
        }
        self.evict_xmm(best_r);
        best_r
    }

    fn bind_gpr(&mut self, v: Val, r: u8) {
        let vi = v.index();
        if self.gpr_owner[r as usize] != NO_VAL && self.gpr_owner[r as usize] != v.0 {
            self.evict_gpr(r);
        }
        let old = self.s.val_reg[vi];
        if old != NO_REG && old != r {
            self.gpr_owner[old as usize] = NO_VAL;
        }
        self.gpr_owner[r as usize] = v.0;
        self.s.val_reg[vi] = r;
        self.s.val_dirty[vi] = 1;
    }

    fn bind_xmm(&mut self, v: Val, r: u8) {
        let vi = v.index();
        if self.xmm_owner[r as usize] != NO_VAL && self.xmm_owner[r as usize] != v.0 {
            self.evict_xmm(r);
        }
        let old = self.s.val_reg[vi];
        if old != NO_REG && old != r {
            self.xmm_owner[old as usize] = NO_VAL;
        }
        self.xmm_owner[r as usize] = v.0;
        self.s.val_reg[vi] = r;
        self.s.val_dirty[vi] = 1;
    }

    fn get_gpr(&mut self, v: Val, pinned: u16) -> u8 {
        let vi = v.index();
        let cur = self.s.val_reg[vi];
        if cur != NO_REG {
            return cur;
        }
        let r = self.alloc_gpr(pinned);
        let off = self.s.val_home[vi];
        self.emit_load_gpr(r, Ty::I64, RBP, off);
        self.gpr_owner[r as usize] = v.0;
        self.s.val_reg[vi] = r;
        self.s.val_dirty[vi] = 0;
        r
    }

    fn get_xmm(&mut self, v: Val, pinned: u16) -> u8 {
        let vi = v.index();
        let cur = self.s.val_reg[vi];
        if cur != NO_REG {
            return cur;
        }
        let r = self.alloc_xmm(pinned);
        let off = self.s.val_home[vi];
        self.emit_load_xmm(r, true, RBP, off);
        self.xmm_owner[r as usize] = v.0;
        self.s.val_reg[vi] = r;
        self.s.val_dirty[vi] = 0;
        r
    }

    /// Allocates a fresh destination GPR, reusing `reuse` in-place when `reuse` dies at `cur_pos` and is not cross-block.
    fn alloc_dst_gpr(&mut self, dst: Val, reuse: Option<Val>, pinned: u16) -> u8 {
        if let Some(rv) = reuse {
            let ri = rv.index();
            let r = self.s.val_reg[ri];
            if r != NO_REG && self.s.last_use[ri] <= self.cur_pos && self.s.cross_blk[ri] == 0 {
                self.s.val_reg[ri] = NO_REG;
                self.s.val_dirty[ri] = 0;
                self.gpr_owner[r as usize] = NO_VAL;
                self.bind_gpr(dst, r);
                return r;
            }
        }
        let r = self.alloc_gpr(pinned);
        self.bind_gpr(dst, r);
        r
    }

    fn alloc_dst_xmm(&mut self, dst: Val, reuse: Option<Val>, pinned: u16) -> u8 {
        if let Some(rv) = reuse {
            let ri = rv.index();
            let r = self.s.val_reg[ri];
            if r != NO_REG && self.s.last_use[ri] <= self.cur_pos && self.s.cross_blk[ri] == 0 {
                self.s.val_reg[ri] = NO_REG;
                self.s.val_dirty[ri] = 0;
                self.xmm_owner[r as usize] = NO_VAL;
                self.bind_xmm(dst, r);
                return r;
            }
        }
        let r = self.alloc_xmm(pinned);
        self.bind_xmm(dst, r);
        r
    }

    /// Loads `v` into `dst` (which may be `SCRATCH_GPR`), zero- or sign-extending narrow `I8`/`I16`.
    fn copy_clean_narrow(&mut self, dst: u8, src: u8, ty: Ty, signed: bool) {
        match ty {
            Ty::I8 => self.emit_extend(dst, false, 8, signed, src),
            Ty::I16 => self.emit_extend(dst, false, 16, signed, src),
            Ty::I32 => self.emit_mov_rr(false, dst, src),
            _ => self.emit_mov_rr(true, dst, src),
        }
    }

    // ---- Instruction lowering directly to x86_64 bytes ----

    fn emit_inst(&mut self, inst: &Inst) {
        match *inst {
            Inst::Param { dst, ty, reg } => {
                match reg {
                    AbiReg::Gpr(k) | AbiReg::GprSext(k) => {
                        let pr = self.abi.arg_gprs()[k as usize];
                        if self.gpr_owner[pr as usize] == NO_VAL {
                            self.bind_gpr(dst, pr);
                        } else {
                            let d = self.alloc_dst_gpr(dst, None, 1 << pr);
                            self.emit_mov_rr(true, d, pr);
                        }
                    }
                    AbiReg::Fpr(k) => {
                        let px = self.abi.arg_xmms()[k as usize];
                        if self.xmm_owner[px as usize] == NO_VAL {
                            self.bind_xmm(dst, px);
                        } else {
                            let d = self.alloc_dst_xmm(dst, None, 1 << px);
                            self.emit_movaps_rr(d, px);
                        }
                    }
                    AbiReg::Stack { off, .. } => {
                        let disp = 16i32 + self.abi.shadow_space() as i32 + off as i32;
                        if is_fp_ty(ty) {
                            let d = self.alloc_dst_xmm(dst, None, 0);
                            self.emit_load_xmm(d, ty == Ty::F64, RBP, disp);
                        } else {
                            let d = self.alloc_dst_gpr(dst, None, 0);
                            self.emit_load_gpr(d, ty, RBP, disp);
                        }
                    }
                }
            }
            Inst::Const { dst, ty, val } => {
                if is_fp_ty(ty) {
                    let d = self.alloc_dst_xmm(dst, None, 0);
                    let bits = if ty == Ty::F64 { val } else { val & 0xFFFF_FFFF };
                    if bits == 0 {
                        self.rex(false, d, 0, d, false);
                        self.slice(&[0x0F, 0x57]); // xorps d, d
                        self.modrm_rr(d, d);
                    } else {
                        self.emit_mov_imm(ty == Ty::F64, SCRATCH_GPR, bits);
                        self.b(0x66);
                        self.rex(ty == Ty::F64, d, 0, SCRATCH_GPR, false);
                        self.slice(&[0x0F, 0x6E]); // movd/movq xmm, r11
                        self.modrm_rr(d, SCRATCH_GPR);
                    }
                } else {
                    let d = self.alloc_dst_gpr(dst, None, 0);
                    self.emit_mov_imm(ty.is_64(), d, val & ty.mask_u64());
                }
            }
            Inst::Copy { dst, ty, src } => {
                if is_fp_ty(ty) {
                    let sr = self.get_xmm(src, 0);
                    let dr = self.alloc_dst_xmm(dst, Some(src), 1 << sr);
                    self.emit_movaps_rr(dr, sr);
                } else {
                    let sr = self.get_gpr(src, 0);
                    let dr = self.alloc_dst_gpr(dst, Some(src), 1 << sr);
                    self.emit_mov_rr(true, dr, sr);
                }
            }
            Inst::StackAddr { dst, slot, off } => {
                let d = self.alloc_dst_gpr(dst, None, 0);
                let base_off = self.s.slot_rbp_off[slot.index()];
                self.emit_lea(d, RBP, base_off + off);
            }
            Inst::ParamAddr { dst, off } => {
                let d = self.alloc_dst_gpr(dst, None, 0);
                let disp = 16i32 + self.abi.shadow_space() as i32 + off as i32;
                self.emit_lea(d, RBP, disp);
            }
            Inst::GlobalAddr { dst, kind } => {
                let d = self.alloc_dst_gpr(dst, None, 0);
                match kind {
                    GlobalKind::ExtDataGot(import) => {
                        self.rex(true, d, 0, 0, false);
                        self.slice(&[0x8B, ((d & 7) << 3) | 5]);
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.s.relocs.push(X64Reloc::GotRel32Ext { off, import, is_tail: false });
                    }
                    GlobalKind::Data(data_off) => {
                        self.rex(true, d, 0, 0, false);
                        self.slice(&[0x8D, ((d & 7) << 3) | 5]);
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.s.relocs.push(X64Reloc::Rel32Data { off, data_off });
                    }
                    GlobalKind::Rodata(ro_off) => {
                        self.rex(true, d, 0, 0, false);
                        self.slice(&[0x8D, ((d & 7) << 3) | 5]);
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.s.relocs.push(X64Reloc::Rel32Rodata { off, ro_off });
                    }
                    GlobalKind::Func(func) => {
                        self.rex(true, d, 0, 0, false);
                        self.slice(&[0x8D, ((d & 7) << 3) | 5]);
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.s.relocs.push(X64Reloc::Rel32Func { off, func, is_tail: false });
                    }
                    GlobalKind::Tls(_) => unreachable!(),
                }
            }

            // ---- Integer Binary Ops ----
            Inst::IntBin { dst, ty, op, lhs, rhs } => {
                self.emit_int_bin(dst, ty, op, lhs, rhs);
            }
            Inst::IntBinImm { dst, ty, op, lhs, imm } => {
                self.emit_int_bin_imm(dst, ty, op, lhs, imm);
            }
            Inst::IntUn { dst, ty, op, src } => {
                self.emit_int_un(dst, ty, op, src);
            }
            Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } => {
                if is_fp_ty(ty) {
                    let is_f64 = ty == Ty::F64;
                    let pfx = if is_f64 { 0xF2 } else { 0xF3 };
                    let lr = self.get_xmm(lhs, 0);
                    let rr = self.get_xmm(rhs, 1 << lr);
                    let ar = self.get_xmm(acc, (1 << lr) | (1 << rr));
                    let tmp = self.abi.scratch_xmm();
                    self.emit_movaps_rr(tmp, lr);
                    self.b(pfx);
                    self.rex(false, tmp, 0, rr, false);
                    self.slice(&[0x0F, 0x59]); // mulss/sd tmp, rr
                    self.modrm_rr(tmp, rr);
                    let dr = self.alloc_dst_xmm(dst, Some(acc), (1 << ar) | (1 << lr) | (1 << rr));
                    self.emit_movaps_rr(dr, ar);
                    self.b(pfx);
                    self.rex(false, dr, 0, tmp, false);
                    self.slice(&[0x0F, if is_sub { 0x5C } else { 0x58 }]); // sub/addss/sd dr, tmp
                    self.modrm_rr(dr, tmp);
                } else {
                    let is64 = ty.is_64();
                    let lr = self.get_gpr(lhs, 0);
                    let rr = self.get_gpr(rhs, 1 << lr);
                    let ar = self.get_gpr(acc, (1 << lr) | (1 << rr));
                    self.emit_mov_rr(is64, SCRATCH_GPR, lr);
                    self.rex(is64, SCRATCH_GPR, 0, rr, false);
                    self.slice(&[0x0F, 0xAF]); // imul r11, rr
                    self.modrm_rr(SCRATCH_GPR, rr);
                    let dr = self.alloc_dst_gpr(dst, Some(acc), (1 << ar) | (1 << lr) | (1 << rr));
                    self.emit_mov_rr(is64, dr, ar);
                    self.emit_alu_rr(is64, if is_sub { 0x29 } else { 0x01 }, dr, SCRATCH_GPR);
                }
            }
            Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
                self.emit_int_ovf(dst_val, dst_ovf, ty, op, lhs, rhs);
            }

            // ---- Comparisons & Select ----
            Inst::ICmp { dst, ty, op, lhs, rhs } => {
                let cc = self.emit_icmp_flags(ty, op, lhs, rhs);
                let dr = self.alloc_dst_gpr(dst, None, 0);
                self.emit_setcc(dr, cc);
            }
            Inst::ICmpImm { dst, ty, op, lhs, imm } => {
                let cc = self.emit_icmp_imm_flags(ty, op, lhs, imm);
                let dr = self.alloc_dst_gpr(dst, None, 0);
                self.emit_setcc(dr, cc);
            }
            Inst::FCmp { dst, ty, op, lhs, rhs } => {
                self.emit_fcmp(dst, ty == Ty::F64, op, lhs, rhs);
            }
            Inst::Select { dst, ty, cond, tval, fval } => {
                let cr = self.get_gpr(cond, 0);
                if is_fp_ty(ty) {
                    let tr = self.get_xmm(tval, 0);
                    let fr = self.get_xmm(fval, 1 << tr);
                    let dr = self.alloc_dst_xmm(dst, Some(fval), (1 << tr) | (1 << fr));
                    self.emit_movaps_rr(dr, fr);
                    self.rex(false, cr, 0, cr, (4..=7).contains(&cr));
                    self.b(0x84); // test cr8, cr8
                    self.modrm_rr(cr, cr);
                    let j_skip = self.emit_jcc_local(X64Cc::E);
                    self.emit_movaps_rr(dr, tr);
                    self.patch_local(j_skip);
                } else {
                    let tr = self.get_gpr(tval, 1 << cr);
                    let fr = self.get_gpr(fval, (1 << cr) | (1 << tr));
                    let dr = self.alloc_dst_gpr(dst, Some(fval), (1 << cr) | (1 << tr) | (1 << fr));
                    let eff_t = if dr == tr {
                        self.emit_mov_rr(true, SCRATCH_GPR, tr);
                        SCRATCH_GPR
                    } else {
                        tr
                    };
                    self.emit_mov_rr(true, dr, fr);
                    self.rex(false, cr, 0, cr, (4..=7).contains(&cr));
                    self.b(0x84); // test cr8, cr8
                    self.modrm_rr(cr, cr);
                    self.rex(true, dr, 0, eff_t, false);
                    self.slice(&[0x0F, 0x45]); // cmovne dr, eff_t
                    self.modrm_rr(dr, eff_t);
                }
            }

            // ---- Casts & Conversions ----
            Inst::ZExt { dst, dst_ty, src_ty, src } => {
                let sr = self.get_gpr(src, 0);
                let dr = self.alloc_dst_gpr(dst, Some(src), 1 << sr);
                self.emit_extend(dr, dst_ty.is_64(), src_ty.bits(), false, sr);
            }
            Inst::SExt { dst, dst_ty, src_ty, src } => {
                let sr = self.get_gpr(src, 0);
                let dr = self.alloc_dst_gpr(dst, Some(src), 1 << sr);
                self.emit_extend(dr, dst_ty.is_64(), src_ty.bits(), true, sr);
            }
            Inst::Trunc { dst, dst_ty, src, .. } => {
                let sr = self.get_gpr(src, 0);
                let dr = self.alloc_dst_gpr(dst, Some(src), 1 << sr);
                self.emit_mov_rr(dst_ty.is_64(), dr, sr);
            }
            Inst::Bitcast { dst, dst_ty, src } => {
                let src_ty = self.f.val_ty[src.index()];
                match (is_fp_ty(dst_ty), is_fp_ty(src_ty)) {
                    (true, false) => {
                        let sr = self.get_gpr(src, 0);
                        let dr = self.alloc_dst_xmm(dst, None, 0);
                        self.b(0x66);
                        self.rex(dst_ty == Ty::F64, dr, 0, sr, false);
                        self.slice(&[0x0F, 0x6E]); // movd/movq dr, sr
                        self.modrm_rr(dr, sr);
                    }
                    (false, true) => {
                        let sr = self.get_xmm(src, 0);
                        let dr = self.alloc_dst_gpr(dst, None, 0);
                        self.b(0x66);
                        self.rex(src_ty == Ty::F64, sr, 0, dr, false);
                        self.slice(&[0x0F, 0x7E]); // movd/movq dr, sr
                        self.modrm_rr(sr, dr);
                    }
                    (true, true) => {
                        let sr = self.get_xmm(src, 0);
                        let dr = self.alloc_dst_xmm(dst, Some(src), 1 << sr);
                        self.emit_movaps_rr(dr, sr);
                    }
                    (false, false) => {
                        let sr = self.get_gpr(src, 0);
                        let dr = self.alloc_dst_gpr(dst, Some(src), 1 << sr);
                        self.emit_mov_rr(true, dr, sr);
                    }
                }
            }
            Inst::FltBin { dst, ty, op, lhs, rhs } => {
                let is_f64 = ty == Ty::F64;
                let lr = self.get_xmm(lhs, 0);
                let rr = self.get_xmm(rhs, 1 << lr);
                let dr = self.alloc_dst_xmm(dst, Some(lhs), (1 << lr) | (1 << rr));
                let eff_r = if dr == rr && dr != lr {
                    let sx = self.abi.scratch_xmm();
                    self.emit_movaps_rr(sx, rr);
                    sx
                } else {
                    rr
                };
                self.emit_movaps_rr(dr, lr);
                self.b(if is_f64 { 0xF2 } else { 0xF3 });
                self.rex(false, dr, 0, eff_r, false);
                let opc = match op {
                    FltBinOp::FAdd => 0x58,
                    FltBinOp::FSub => 0x5C,
                    FltBinOp::FMul => 0x59,
                    FltBinOp::FDiv => 0x5E,
                };
                self.slice(&[0x0F, opc]);
                self.modrm_rr(dr, eff_r);
            }
            Inst::FltUn { dst, ty, op, src } => {
                let is_f64 = ty == Ty::F64;
                let sr = self.get_xmm(src, 0);
                let dr = self.alloc_dst_xmm(dst, Some(src), 1 << sr);
                match op {
                    FltUnOp::FNeg => {
                        self.emit_movaps_rr(dr, sr);
                        let sx = self.abi.scratch_xmm();
                        let sign = if is_f64 { 0x8000_0000_0000_0000u64 } else { 0x8000_0000u64 };
                        self.emit_mov_imm(is_f64, SCRATCH_GPR, sign);
                        self.b(0x66);
                        self.rex(is_f64, sx, 0, SCRATCH_GPR, false);
                        self.slice(&[0x0F, 0x6E]);
                        self.modrm_rr(sx, SCRATCH_GPR);
                        if is_f64 {
                            self.b(0x66);
                        }
                        self.rex(false, dr, 0, sx, false);
                        self.slice(&[0x0F, 0x57]); // xorps/xorpd dr, sx
                        self.modrm_rr(dr, sx);
                    }
                    FltUnOp::FSqrt => {
                        self.b(if is_f64 { 0xF2 } else { 0xF3 });
                        self.rex(false, dr, 0, sr, false);
                        self.slice(&[0x0F, 0x51]);
                        self.modrm_rr(dr, sr);
                    }
                }
            }
            Inst::FpExt { dst, src } => {
                let sr = self.get_xmm(src, 0);
                let dr = self.alloc_dst_xmm(dst, Some(src), 1 << sr);
                self.b(0xF3);
                self.rex(false, dr, 0, sr, false);
                self.slice(&[0x0F, 0x5A]); // cvtss2sd
                self.modrm_rr(dr, sr);
            }
            Inst::FpTrunc { dst, src } => {
                let sr = self.get_xmm(src, 0);
                let dr = self.alloc_dst_xmm(dst, Some(src), 1 << sr);
                self.b(0xF2);
                self.rex(false, dr, 0, sr, false);
                self.slice(&[0x0F, 0x5A]); // cvtsd2ss
                self.modrm_rr(dr, sr);
            }
            Inst::IntToFlt { dst, dst_ty, src_ty, signed, src } => {
                self.emit_int_to_flt(dst, dst_ty == Ty::F64, src_ty, signed, src);
            }
            Inst::FltToInt { dst, dst_ty, src_ty, signed, src } => {
                self.emit_flt_to_int(dst, dst_ty, src_ty == Ty::F64, signed, src);
            }

            // ---- Memory & Stack Slots ----
            Inst::PtrIdx { dst, base, idx, scale } => {
                let br = self.get_gpr(base, 0);
                let ir = self.get_gpr(idx, 1 << br);
                let dr = self.alloc_dst_gpr(dst, Some(base), (1 << br) | (1 << ir));
                if scale <= 3 {
                    self.rex(true, dr, ir, br, false);
                    self.b(0x8D); // lea dr, [br + ir * (1 << scale)]
                    self.modrm_sib(dr, br, ir, scale, 0);
                } else {
                    self.emit_mov_rr(true, SCRATCH_GPR, ir);
                    self.rex(true, 0, 0, SCRATCH_GPR, false);
                    self.b(0xC1);
                    self.modrm_rr(4, SCRATCH_GPR);
                    self.b(scale);
                    self.emit_mov_rr(true, dr, br);
                    self.emit_alu_rr(true, 0x01, dr, SCRATCH_GPR);
                }
            }
            Inst::Load { dst, ty, ptr, off } => {
                let pr = self.get_gpr(ptr, 0);
                if is_fp_ty(ty) {
                    let dr = self.alloc_dst_xmm(dst, None, 0);
                    self.emit_load_xmm(dr, ty == Ty::F64, pr, off);
                } else {
                    let dr = self.alloc_dst_gpr(dst, Some(ptr), 1 << pr);
                    self.emit_load_gpr(dr, ty, pr, off);
                }
            }
            Inst::Store { ty, ptr, off, val } => {
                let pr = self.get_gpr(ptr, 0);
                if is_fp_ty(ty) {
                    let vr = self.get_xmm(val, 0);
                    self.emit_store_xmm(vr, ty == Ty::F64, pr, off);
                } else {
                    let vr = self.get_gpr(val, 1 << pr);
                    self.emit_store_gpr(vr, ty, pr, off);
                }
            }
            Inst::LoadIdx { dst, ty, base, idx, scale } => {
                let br = self.get_gpr(base, 0);
                let ir = self.get_gpr(idx, 1 << br);
                self.emit_addr_sib_to_scratch(br, ir, scale);
                if is_fp_ty(ty) {
                    let dr = self.alloc_dst_xmm(dst, None, 0);
                    self.emit_load_xmm(dr, ty == Ty::F64, SCRATCH_GPR, 0);
                } else {
                    let dr = self.alloc_dst_gpr(dst, Some(base), 0);
                    self.emit_load_gpr(dr, ty, SCRATCH_GPR, 0);
                }
            }
            Inst::StoreIdx { ty, base, idx, scale, val } => {
                let br = self.get_gpr(base, 0);
                let ir = self.get_gpr(idx, 1 << br);
                if is_fp_ty(ty) {
                    let vr = self.get_xmm(val, 0);
                    self.emit_addr_sib_to_scratch(br, ir, scale);
                    self.emit_store_xmm(vr, ty == Ty::F64, SCRATCH_GPR, 0);
                } else {
                    let vr = self.get_gpr(val, (1 << br) | (1 << ir));
                    self.emit_addr_sib_to_scratch(br, ir, scale);
                    self.emit_store_gpr(vr, ty, SCRATCH_GPR, 0);
                }
            }
            Inst::SlotLoad { dst, ty, slot, off } => {
                let disp = self.s.slot_rbp_off[slot.index()] + off as i32;
                if is_fp_ty(ty) {
                    let dr = self.alloc_dst_xmm(dst, None, 0);
                    self.emit_load_xmm(dr, ty == Ty::F64, RBP, disp);
                } else {
                    let dr = self.alloc_dst_gpr(dst, None, 0);
                    self.emit_load_gpr(dr, ty, RBP, disp);
                }
            }
            Inst::SlotStore { ty, slot, off, val } => {
                let disp = self.s.slot_rbp_off[slot.index()] + off as i32;
                if is_fp_ty(ty) {
                    let vr = self.get_xmm(val, 0);
                    self.emit_store_xmm(vr, ty == Ty::F64, RBP, disp);
                } else {
                    let vr = self.get_gpr(val, 0);
                    self.emit_store_gpr(vr, ty, RBP, disp);
                }
            }
            Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                let d_base = self.s.slot_rbp_off[dst_slot.index()] + dst_off as i32;
                let s_base = self.s.slot_rbp_off[src_slot.index()] + src_off as i32;
                self.emit_copy_bytes(RBP, d_base, RBP, s_base, len);
            }
            Inst::MemCpy { dst, src, len } => {
                let dr = self.get_gpr(dst, 0);
                let sr = self.get_gpr(src, 1 << dr);
                self.emit_copy_bytes(dr, 0, sr, 0, len);
            }
            Inst::Prefetch { .. } => {}
            Inst::Call(ref ci) => {
                self.emit_call(ci);
            }
            _ => unreachable!("filtered in Pass 1"),
        }
    }

    fn emit_addr_sib_to_scratch(&mut self, br: u8, ir: u8, scale: u8) {
        if scale <= 3 {
            self.rex(true, SCRATCH_GPR, ir, br, false);
            self.b(0x8D);
            self.modrm_sib(SCRATCH_GPR, br, ir, scale, 0);
        } else {
            self.emit_mov_rr(true, SCRATCH_GPR, ir);
            self.rex(true, 0, 0, SCRATCH_GPR, false);
            self.b(0xC1);
            self.modrm_rr(4, SCRATCH_GPR);
            self.b(scale);
            self.emit_alu_rr(true, 0x01, SCRATCH_GPR, br);
        }
    }

    fn emit_copy_bytes(&mut self, dst_base: u8, dst_disp: i32, src_base: u8, src_disp: i32, len: u32) {
        let mut off = 0i32;
        let mut rem = len;
        while rem >= 8 {
            self.emit_load_gpr(SCRATCH_GPR, Ty::I64, src_base, src_disp + off);
            self.emit_store_gpr(SCRATCH_GPR, Ty::I64, dst_base, dst_disp + off);
            off += 8;
            rem -= 8;
        }
        if rem >= 4 {
            self.emit_load_gpr(SCRATCH_GPR, Ty::I32, src_base, src_disp + off);
            self.emit_store_gpr(SCRATCH_GPR, Ty::I32, dst_base, dst_disp + off);
            off += 4;
            rem -= 4;
        }
        if rem >= 2 {
            self.emit_load_gpr(SCRATCH_GPR, Ty::I16, src_base, src_disp + off);
            self.emit_store_gpr(SCRATCH_GPR, Ty::I16, dst_base, dst_disp + off);
            off += 2;
            rem -= 2;
        }
        if rem >= 1 {
            self.emit_load_gpr(SCRATCH_GPR, Ty::I8, src_base, src_disp + off);
            self.emit_store_gpr(SCRATCH_GPR, Ty::I8, dst_base, dst_disp + off);
        }
    }

    fn emit_int_bin(&mut self, dst: Val, ty: Ty, op: IntBinOp, lhs: Val, rhs: Val) {
        let is64 = ty.is_64();
        match op {
            IntBinOp::Add | IntBinOp::Sub | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor => {
                let opc = match op {
                    IntBinOp::Add => 0x01,
                    IntBinOp::Sub => 0x29,
                    IntBinOp::And => 0x21,
                    IntBinOp::Or => 0x09,
                    IntBinOp::Xor => 0x31,
                    _ => unreachable!(),
                };
                let lr = self.get_gpr(lhs, 0);
                let rr = self.get_gpr(rhs, 1 << lr);
                let dr = self.alloc_dst_gpr(dst, Some(lhs), (1 << lr) | (1 << rr));
                let eff_r = if dr == rr && dr != lr {
                    self.emit_mov_rr(is64, SCRATCH_GPR, rr);
                    SCRATCH_GPR
                } else {
                    rr
                };
                self.emit_mov_rr(is64, dr, lr);
                self.emit_alu_rr(is64, opc, dr, eff_r);
            }
            IntBinOp::Mul => {
                let lr = self.get_gpr(lhs, 0);
                let rr = self.get_gpr(rhs, 1 << lr);
                let dr = self.alloc_dst_gpr(dst, Some(lhs), (1 << lr) | (1 << rr));
                let eff_r = if dr == rr && dr != lr {
                    self.emit_mov_rr(is64, SCRATCH_GPR, rr);
                    SCRATCH_GPR
                } else {
                    rr
                };
                self.emit_mov_rr(is64, dr, lr);
                self.rex(is64, dr, 0, eff_r, false);
                self.slice(&[0x0F, 0xAF]);
                self.modrm_rr(dr, eff_r);
            }
            IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem => {
                let signed = matches!(op, IntBinOp::SDiv | IntBinOp::SRem);
                let is_rem = matches!(op, IntBinOp::URem | IntBinOp::SRem);
                let lr = self.get_gpr(lhs, 0);
                let rr = self.get_gpr(rhs, 1 << lr);
                self.copy_clean_narrow(SCRATCH_GPR, rr, ty, signed);
                let lhs_tmp = if lr == RAX {
                    RAX
                } else {
                    self.evict_gpr(RAX);
                    self.copy_clean_narrow(RAX, lr, ty, signed);
                    RAX
                };
                if lr == RAX {
                    if matches!(ty, Ty::I8 | Ty::I16) {
                        self.copy_clean_narrow(RAX, RAX, ty, signed);
                    }
                    self.evict_gpr(RAX);
                }
                let _ = lhs_tmp;
                self.evict_gpr(RDX);
                if signed {
                    if is64 {
                        self.slice(&[0x48, 0x99]); // cqo
                    } else {
                        self.b(0x99); // cdq
                    }
                    self.rex(is64, 0, 0, SCRATCH_GPR, false);
                    self.b(0xF7);
                    self.modrm_rr(7, SCRATCH_GPR); // idiv r11
                } else {
                    self.slice(&[0x31, 0xD2]); // xor edx, edx
                    self.rex(is64, 0, 0, SCRATCH_GPR, false);
                    self.b(0xF7);
                    self.modrm_rr(6, SCRATCH_GPR); // div r11
                }
                self.bind_gpr(dst, if is_rem { RDX } else { RAX });
            }
            IntBinOp::MulHU | IntBinOp::MulHS => {
                let signed = op == IntBinOp::MulHS;
                let lr = self.get_gpr(lhs, 0);
                let rr = self.get_gpr(rhs, 1 << lr);
                self.emit_mov_rr(is64, SCRATCH_GPR, rr);
                if lr != RAX {
                    self.evict_gpr(RAX);
                    self.emit_mov_rr(is64, RAX, lr);
                } else {
                    self.evict_gpr(RAX);
                }
                self.evict_gpr(RDX);
                self.rex(is64, 0, 0, SCRATCH_GPR, false);
                self.b(0xF7);
                self.modrm_rr(if signed { 5 } else { 4 }, SCRATCH_GPR);
                self.bind_gpr(dst, RDX);
            }
            IntBinOp::Shl | IntBinOp::LShr | IntBinOp::AShr | IntBinOp::Ror => {
                let lr = self.get_gpr(lhs, 0);
                let rr = self.get_gpr(rhs, 1 << lr);
                // Put shift amount in `RCX`, preserving `lhs` if `lhs` was in `RCX`.
                self.emit_mov_rr(true, SCRATCH_GPR, lr);
                if rr != RCX {
                    self.evict_gpr(RCX);
                    self.emit_mov_rr(false, RCX, rr);
                } else if self.s.last_use[rhs.index()] >= self.cur_pos || self.s.cross_blk[rhs.index()] != 0 {
                    // Evict `rhs` cleanly if we are about to mask `ecx` for narrow types.
                    if ty.bits() < 32 {
                        self.evict_gpr(RCX);
                        self.emit_load_gpr(RCX, Ty::I32, RBP, self.s.val_home[rhs.index()]);
                    }
                }
                if ty.bits() < 32 {
                    self.emit_alu_imm(false, 4, RCX, (ty.bits() - 1) as i32); // and ecx, bits-1
                }
                let dr = self.alloc_dst_gpr(dst, None, 1 << RCX);
                match op {
                    IntBinOp::Shl => {
                        self.emit_mov_rr(is64, dr, SCRATCH_GPR);
                        self.rex(is64, 0, 0, dr, false);
                        self.b(0xD3);
                        self.modrm_rr(4, dr);
                    }
                    IntBinOp::LShr => {
                        self.copy_clean_narrow(dr, SCRATCH_GPR, ty, false);
                        self.rex(is64, 0, 0, dr, false);
                        self.b(0xD3);
                        self.modrm_rr(5, dr);
                    }
                    IntBinOp::AShr => {
                        self.copy_clean_narrow(dr, SCRATCH_GPR, ty, true);
                        self.rex(is64, 0, 0, dr, false);
                        self.b(0xD3);
                        self.modrm_rr(7, dr);
                    }
                    IntBinOp::Ror => {
                        self.emit_mov_rr(is64, dr, SCRATCH_GPR);
                        match ty {
                            Ty::I8 => {
                                self.rex(false, 0, 0, dr, (4..=7).contains(&dr));
                                self.b(0xD2);
                                self.modrm_rr(1, dr);
                            }
                            Ty::I16 => {
                                self.b(0x66);
                                self.rex(false, 0, 0, dr, false);
                                self.b(0xD3);
                                self.modrm_rr(1, dr);
                            }
                            _ => {
                                self.rex(is64, 0, 0, dr, false);
                                self.b(0xD3);
                                self.modrm_rr(1, dr);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    fn emit_int_bin_imm(&mut self, dst: Val, ty: Ty, op: IntBinOp, lhs: Val, imm: u64) {
        let is64 = ty.is_64();
        let masked = imm & ty.mask_u64();
        match op {
            IntBinOp::Add | IntBinOp::Sub | IntBinOp::And | IntBinOp::Or | IntBinOp::Xor => {
                let (ext, opc) = match op {
                    IntBinOp::Add => (0u8, 0x01u8),
                    IntBinOp::Sub => (5, 0x29),
                    IntBinOp::And => (4, 0x21),
                    IntBinOp::Or => (1, 0x09),
                    IntBinOp::Xor => (6, 0x31),
                    _ => unreachable!(),
                };
                let lr = self.get_gpr(lhs, 0);
                let dr = self.alloc_dst_gpr(dst, Some(lhs), 1 << lr);
                self.emit_mov_rr(is64, dr, lr);
                if let Some(s32) = fit_i32(masked, is64) {
                    self.emit_alu_imm(is64, ext, dr, s32);
                } else {
                    self.emit_mov_imm(is64, SCRATCH_GPR, masked);
                    self.emit_alu_rr(is64, opc, dr, SCRATCH_GPR);
                }
            }
            IntBinOp::Mul => {
                let lr = self.get_gpr(lhs, 0);
                let dr = self.alloc_dst_gpr(dst, Some(lhs), 1 << lr);
                if let Some(s32) = fit_i32(masked, is64) {
                    self.rex(is64, dr, 0, lr, false);
                    if (-128..=127).contains(&s32) {
                        self.b(0x6B);
                        self.modrm_rr(dr, lr);
                        self.b(s32 as i8 as u8);
                    } else {
                        self.b(0x69);
                        self.modrm_rr(dr, lr);
                        self.i32(s32);
                    }
                } else {
                    self.emit_mov_rr(is64, dr, lr);
                    self.emit_mov_imm(is64, SCRATCH_GPR, masked);
                    self.rex(is64, dr, 0, SCRATCH_GPR, false);
                    self.slice(&[0x0F, 0xAF]);
                    self.modrm_rr(dr, SCRATCH_GPR);
                }
            }
            IntBinOp::Shl | IntBinOp::LShr | IntBinOp::AShr | IntBinOp::Ror => {
                let amt = (imm & (ty.bits() as u64 - 1)) as u8;
                let lr = self.get_gpr(lhs, 0);
                let dr = self.alloc_dst_gpr(dst, Some(lhs), 1 << lr);
                match op {
                    IntBinOp::Shl => {
                        self.emit_mov_rr(is64, dr, lr);
                        if amt != 0 {
                            self.rex(is64, 0, 0, dr, false);
                            self.b(0xC1);
                            self.modrm_rr(4, dr);
                            self.b(amt);
                        }
                    }
                    IntBinOp::LShr => {
                        self.copy_clean_narrow(dr, lr, ty, false);
                        if amt != 0 {
                            self.rex(is64, 0, 0, dr, false);
                            self.b(0xC1);
                            self.modrm_rr(5, dr);
                            self.b(amt);
                        }
                    }
                    IntBinOp::AShr => {
                        self.copy_clean_narrow(dr, lr, ty, true);
                        if amt != 0 {
                            self.rex(is64, 0, 0, dr, false);
                            self.b(0xC1);
                            self.modrm_rr(7, dr);
                            self.b(amt);
                        }
                    }
                    IntBinOp::Ror => {
                        self.emit_mov_rr(is64, dr, lr);
                        if amt != 0 {
                            match ty {
                                Ty::I8 => {
                                    self.rex(false, 0, 0, dr, (4..=7).contains(&dr));
                                    self.b(0xC0);
                                    self.modrm_rr(1, dr);
                                    self.b(amt);
                                }
                                Ty::I16 => {
                                    self.b(0x66);
                                    self.rex(false, 0, 0, dr, false);
                                    self.b(0xC1);
                                    self.modrm_rr(1, dr);
                                    self.b(amt);
                                }
                                _ => {
                                    self.rex(is64, 0, 0, dr, false);
                                    self.b(0xC1);
                                    self.modrm_rr(1, dr);
                                    self.b(amt);
                                }
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
            IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem | IntBinOp::MulHU | IntBinOp::MulHS => {
                // Materialize imm into SCRATCH_GPR and run exact hardware div/mul.
                let signed = matches!(op, IntBinOp::SDiv | IntBinOp::SRem | IntBinOp::MulHS);
                let lr = self.get_gpr(lhs, 0);
                if matches!(op, IntBinOp::MulHU | IntBinOp::MulHS) {
                    self.emit_mov_imm(is64, SCRATCH_GPR, masked);
                    if lr != RAX {
                        self.evict_gpr(RAX);
                        self.emit_mov_rr(is64, RAX, lr);
                    } else {
                        self.evict_gpr(RAX);
                    }
                    self.evict_gpr(RDX);
                    self.rex(is64, 0, 0, SCRATCH_GPR, false);
                    self.b(0xF7);
                    self.modrm_rr(if signed { 5 } else { 4 }, SCRATCH_GPR);
                    self.bind_gpr(dst, RDX);
                } else {
                    let imm_ext = if signed && ty == Ty::I8 {
                        masked as i8 as i64 as u64
                    } else if signed && ty == Ty::I16 {
                        masked as i16 as i64 as u64
                    } else {
                        masked
                    };
                    self.emit_mov_imm(is64, SCRATCH_GPR, imm_ext);
                    if lr != RAX {
                        self.evict_gpr(RAX);
                        self.copy_clean_narrow(RAX, lr, ty, signed);
                    } else {
                        if matches!(ty, Ty::I8 | Ty::I16) {
                            self.copy_clean_narrow(RAX, RAX, ty, signed);
                        }
                        self.evict_gpr(RAX);
                    }
                    self.evict_gpr(RDX);
                    if signed {
                        if is64 {
                            self.slice(&[0x48, 0x99]);
                        } else {
                            self.b(0x99);
                        }
                        self.rex(is64, 0, 0, SCRATCH_GPR, false);
                        self.b(0xF7);
                        self.modrm_rr(7, SCRATCH_GPR);
                    } else {
                        self.slice(&[0x31, 0xD2]);
                        self.rex(is64, 0, 0, SCRATCH_GPR, false);
                        self.b(0xF7);
                        self.modrm_rr(6, SCRATCH_GPR);
                    }
                    let is_rem = matches!(op, IntBinOp::URem | IntBinOp::SRem);
                    self.bind_gpr(dst, if is_rem { RDX } else { RAX });
                }
            }
        }
    }

    fn emit_int_un(&mut self, dst: Val, ty: Ty, op: IntUnOp, src: Val) {
        let is64 = ty.is_64();
        let sr = self.get_gpr(src, 0);
        let dr = self.alloc_dst_gpr(dst, Some(src), 1 << sr);
        match op {
            IntUnOp::Neg => {
                self.emit_mov_rr(is64, dr, sr);
                self.rex(is64, 0, 0, dr, false);
                self.b(0xF7);
                self.modrm_rr(3, dr);
            }
            IntUnOp::Not => {
                self.emit_mov_rr(is64, dr, sr);
                self.rex(is64, 0, 0, dr, false);
                self.b(0xF7);
                self.modrm_rr(2, dr);
            }
            IntUnOp::Bswap => {
                self.emit_mov_rr(is64, dr, sr);
                if ty == Ty::I16 {
                    self.b(0x66);
                    self.rex(false, 0, 0, dr, false);
                    self.b(0xC1);
                    self.modrm_rr(1, dr); // ror r16, 8
                    self.b(8);
                } else if ty != Ty::I8 {
                    self.rex(is64, 0, 0, dr, false);
                    self.slice(&[0x0F, 0xC8 | (dr & 7)]);
                }
            }
            IntUnOp::Clz => {
                // Baseline `bsr` (works on every x86_64 CPU including Rosetta 2!).
                self.copy_clean_narrow(SCRATCH_GPR, sr, ty, false);
                let bits = ty.bits();
                self.emit_mov_imm(false, dr, bits as u64);
                self.rex(is64, SCRATCH_GPR, 0, SCRATCH_GPR, false);
                self.b(0x85); // test r11, r11
                self.modrm_rr(SCRATCH_GPR, SCRATCH_GPR);
                let jz = self.emit_jcc_local(X64Cc::E);
                self.rex(is64, dr, 0, SCRATCH_GPR, false);
                self.slice(&[0x0F, 0xBD]); // bsr dr, r11
                self.modrm_rr(dr, SCRATCH_GPR);
                if bits == 64 || bits == 32 {
                    self.emit_alu_imm(false, 6, dr, (bits - 1) as i32); // xor dr, bits-1
                } else {
                    self.rex(false, 0, 0, dr, false);
                    self.b(0xF7);
                    self.modrm_rr(3, dr); // neg dr
                    self.emit_alu_imm(false, 0, dr, (bits - 1) as i32); // add dr, bits-1
                }
                self.patch_local(jz);
            }
            IntUnOp::Popcnt => {
                self.copy_clean_narrow(SCRATCH_GPR, sr, ty, false);
                self.b(0xF3);
                self.rex(is64, dr, 0, SCRATCH_GPR, false);
                self.slice(&[0x0F, 0xB8]); // popcnt dr, r11
                self.modrm_rr(dr, SCRATCH_GPR);
            }
            IntUnOp::Rbit => {
                // Compact bit-reversal loop using `dr` (acc), `SCRATCH_GPR` (shift src), and `tmp` (counter).
                let tmp = self.alloc_gpr((1 << dr) | (1 << sr));
                self.copy_clean_narrow(SCRATCH_GPR, sr, ty, false);
                self.emit_mov_imm(false, dr, 0);
                self.emit_mov_imm(false, tmp, ty.bits() as u64);
                let loop_pc = self.pc();
                self.rex(is64, 0, 0, SCRATCH_GPR, false);
                self.b(0xD1);
                self.modrm_rr(5, SCRATCH_GPR); // shr r11, 1
                self.rex(is64, dr, 0, dr, false);
                self.b(0x11);
                self.modrm_rr(dr, dr); // adc dr, dr
                self.emit_alu_imm(false, 5, tmp, 1); // sub tmp, 1
                let rel = (loop_pc as isize) - (self.pc() as isize + 6);
                self.slice(&[0x0F, 0x85]); // jne loop_pc
                self.i32(rel as i32);
            }
        }
    }

    fn emit_int_ovf(&mut self, dst_val: Val, dst_ovf: Val, ty: Ty, op: OvfOp, lhs: Val, rhs: Val) {
        let is64 = ty.is_64();
        let lr = self.get_gpr(lhs, 0);
        let rr = self.get_gpr(rhs, 1 << lr);
        match op {
            OvfOp::AddU | OvfOp::AddS | OvfOp::SubU | OvfOp::SubS => {
                let is_sub = matches!(op, OvfOp::SubU | OvfOp::SubS);
                let signed = matches!(op, OvfOp::AddS | OvfOp::SubS);
                let cc = if signed { X64Cc::O } else { X64Cc::B };
                let dr = self.alloc_dst_gpr(dst_val, Some(lhs), (1 << lr) | (1 << rr));
                let eff_r = if dr == rr && dr != lr {
                    self.emit_mov_rr(true, SCRATCH_GPR, rr);
                    SCRATCH_GPR
                } else {
                    rr
                };
                self.emit_mov_rr(true, dr, lr);
                match ty {
                    Ty::I8 => {
                        self.rex(false, eff_r, 0, dr, (4..=7).contains(&eff_r) || (4..=7).contains(&dr));
                        self.b(if is_sub { 0x28 } else { 0x00 });
                        self.modrm_rr(eff_r, dr);
                    }
                    Ty::I16 => {
                        self.b(0x66);
                        self.rex(false, eff_r, 0, dr, false);
                        self.b(if is_sub { 0x29 } else { 0x01 });
                        self.modrm_rr(eff_r, dr);
                    }
                    _ => {
                        self.emit_alu_rr(is64, if is_sub { 0x29 } else { 0x01 }, dr, eff_r);
                    }
                }
                let or = self.alloc_dst_gpr(dst_ovf, None, 1 << dr);
                self.emit_setcc(or, cc);
            }
            OvfOp::MulS => {
                let dr = self.alloc_dst_gpr(dst_val, Some(lhs), (1 << lr) | (1 << rr));
                let eff_r = if dr == rr && dr != lr {
                    self.emit_mov_rr(true, SCRATCH_GPR, rr);
                    SCRATCH_GPR
                } else {
                    rr
                };
                match ty {
                    Ty::I8 => {
                        self.emit_extend(dr, false, 8, true, lr);
                        self.emit_extend(SCRATCH_GPR, false, 8, true, eff_r);
                        self.rex(false, dr, 0, SCRATCH_GPR, false);
                        self.slice(&[0x0F, 0xAF]);
                        self.modrm_rr(dr, SCRATCH_GPR);
                        self.emit_extend(SCRATCH_GPR, false, 8, true, dr);
                        self.emit_alu_rr(false, 0x39, dr, SCRATCH_GPR);
                        let or = self.alloc_dst_gpr(dst_ovf, None, 1 << dr);
                        self.emit_setcc(or, X64Cc::Ne);
                    }
                    Ty::I16 => {
                        self.emit_mov_rr(false, dr, lr);
                        self.b(0x66);
                        self.rex(false, dr, 0, eff_r, false);
                        self.slice(&[0x0F, 0xAF]);
                        self.modrm_rr(dr, eff_r);
                        let or = self.alloc_dst_gpr(dst_ovf, None, 1 << dr);
                        self.emit_setcc(or, X64Cc::O);
                    }
                    _ => {
                        self.emit_mov_rr(is64, dr, lr);
                        self.rex(is64, dr, 0, eff_r, false);
                        self.slice(&[0x0F, 0xAF]);
                        self.modrm_rr(dr, eff_r);
                        let or = self.alloc_dst_gpr(dst_ovf, None, 1 << dr);
                        self.emit_setcc(or, X64Cc::O);
                    }
                }
            }
            OvfOp::MulU => {
                self.emit_mov_rr(true, SCRATCH_GPR, rr);
                if lr != RAX {
                    self.evict_gpr(RAX);
                    self.emit_mov_rr(true, RAX, lr);
                } else {
                    self.evict_gpr(RAX);
                }
                self.evict_gpr(RDX);
                match ty {
                    Ty::I8 => {
                        self.rex(false, 0, 0, SCRATCH_GPR, false);
                        self.b(0xF6);
                        self.modrm_rr(4, SCRATCH_GPR); // mul r11b -> ax (CF/OF = ah != 0)
                    }
                    Ty::I16 => {
                        self.b(0x66);
                        self.rex(false, 0, 0, SCRATCH_GPR, false);
                        self.b(0xF7);
                        self.modrm_rr(4, SCRATCH_GPR);
                    }
                    _ => {
                        self.rex(is64, 0, 0, SCRATCH_GPR, false);
                        self.b(0xF7);
                        self.modrm_rr(4, SCRATCH_GPR);
                    }
                }
                self.bind_gpr(dst_val, RAX);
                self.emit_setcc(RDX, X64Cc::O);
                self.bind_gpr(dst_ovf, RDX);
            }
        }
    }

    fn emit_icmp_flags(&mut self, ty: Ty, op: ICmpOp, lhs: Val, rhs: Val) -> X64Cc {
        let lr = self.get_gpr(lhs, 0);
        let rr = self.get_gpr(rhs, 1 << lr);
        match ty {
            Ty::I8 => {
                self.rex(false, rr, 0, lr, (4..=7).contains(&rr) || (4..=7).contains(&lr));
                self.b(0x38); // cmp lr8, rr8
                self.modrm_rr(rr, lr);
            }
            Ty::I16 => {
                self.b(0x66);
                self.rex(false, rr, 0, lr, false);
                self.b(0x39); // cmp lr16, rr16
                self.modrm_rr(rr, lr);
            }
            _ => {
                self.emit_alu_rr(ty.is_64(), 0x39, lr, rr);
            }
        }
        X64Cc::from_icmp(op)
    }

    fn emit_icmp_imm_flags(&mut self, ty: Ty, op: ICmpOp, lhs: Val, imm: u64) -> X64Cc {
        let lr = self.get_gpr(lhs, 0);
        let masked = imm & ty.mask_u64();
        match ty {
            Ty::I8 => {
                self.rex(false, 0, 0, lr, (4..=7).contains(&lr));
                self.b(0x80);
                self.modrm_rr(7, lr);
                self.b(masked as u8);
            }
            Ty::I16 => {
                self.b(0x66);
                self.rex(false, 0, 0, lr, false);
                self.b(0x81);
                self.modrm_rr(7, lr);
                self.slice(&(masked as u16).to_le_bytes());
            }
            _ => {
                let is64 = ty.is_64();
                if let Some(s32) = fit_i32(masked, is64) {
                    self.emit_alu_imm(is64, 7, lr, s32);
                } else {
                    self.emit_mov_imm(is64, SCRATCH_GPR, masked);
                    self.emit_alu_rr(is64, 0x39, lr, SCRATCH_GPR);
                }
            }
        }
        X64Cc::from_icmp(op)
    }

    fn emit_fcmp(&mut self, dst: Val, is_f64: bool, op: FCmpOp, lhs: Val, rhs: Val) {
        let lr = self.get_xmm(lhs, 0);
        let rr = self.get_xmm(rhs, 1 << lr);
        let dr = self.alloc_dst_gpr(dst, None, 0);
        let (a, b) = match op {
            FCmpOp::Lt | FCmpOp::Le => (rr, lr),
            _ => (lr, rr),
        };
        if is_f64 {
            self.b(0x66);
        }
        self.rex(false, a, 0, b, false);
        self.slice(&[0x0F, 0x2E]); // ucomiss/ucomisd a, b
        self.modrm_rr(a, b);
        match op {
            FCmpOp::Eq => {
                self.emit_setcc(dr, X64Cc::E);
                self.emit_setcc(SCRATCH_GPR, X64Cc::Np);
                self.emit_alu_rr(false, 0x21, dr, SCRATCH_GPR);
            }
            FCmpOp::Ne => {
                self.emit_setcc(dr, X64Cc::Ne);
                self.emit_setcc(SCRATCH_GPR, X64Cc::P);
                self.emit_alu_rr(false, 0x09, dr, SCRATCH_GPR);
            }
            FCmpOp::Gt | FCmpOp::Lt => self.emit_setcc(dr, X64Cc::A),
            FCmpOp::Ge | FCmpOp::Le => self.emit_setcc(dr, X64Cc::Ae),
        }
    }

    fn emit_int_to_flt(&mut self, dst: Val, dst_f64: bool, src_ty: Ty, signed: bool, src: Val) {
        let sr = self.get_gpr(src, 0);
        let dr = self.alloc_dst_xmm(dst, None, 0);
        let pfx = if dst_f64 { 0xF2 } else { 0xF3 };
        if signed || src_ty.bits() < 64 {
            self.emit_extend(SCRATCH_GPR, true, src_ty.bits(), signed, sr);
            self.b(pfx);
            self.rex(true, dr, 0, SCRATCH_GPR, false);
            self.slice(&[0x0F, 0x2A]); // cvtsi2ss/sd dr, r11
            self.modrm_rr(dr, SCRATCH_GPR);
        } else {
            // IEEE-754 exact `u64 -> f32/f64`.
            self.emit_mov_rr(true, SCRATCH_GPR, sr);
            self.rex(true, SCRATCH_GPR, 0, SCRATCH_GPR, false);
            self.b(0x85);
            self.modrm_rr(SCRATCH_GPR, SCRATCH_GPR);
            let j_neg = self.emit_jcc_local(X64Cc::S);
            self.b(pfx);
            self.rex(true, dr, 0, SCRATCH_GPR, false);
            self.slice(&[0x0F, 0x2A]);
            self.modrm_rr(dr, SCRATCH_GPR);
            let j_done = self.emit_jmp_local();
            self.patch_local(j_neg);
            let tmp = self.alloc_gpr(1 << sr);
            self.emit_mov_rr(true, tmp, SCRATCH_GPR);
            self.rex(true, 0, 0, SCRATCH_GPR, false);
            self.b(0xD1);
            self.modrm_rr(5, SCRATCH_GPR); // shr r11, 1
            self.emit_alu_imm(false, 4, tmp, 1); // and tmp, 1
            self.emit_alu_rr(true, 0x09, SCRATCH_GPR, tmp); // or r11, tmp
            self.b(pfx);
            self.rex(true, dr, 0, SCRATCH_GPR, false);
            self.slice(&[0x0F, 0x2A]);
            self.modrm_rr(dr, SCRATCH_GPR);
            self.b(pfx);
            self.rex(false, dr, 0, dr, false);
            self.slice(&[0x0F, 0x58]); // addss/sd dr, dr
            self.modrm_rr(dr, dr);
            self.patch_local(j_done);
        }
    }

    fn emit_flt_to_int(&mut self, dst: Val, dst_ty: Ty, src_f64: bool, signed: bool, src: Val) {
        let sr = self.get_xmm(src, 0);
        let dr = self.alloc_dst_gpr(dst, None, 0);
        let pfx = if src_f64 { 0xF2 } else { 0xF3 };
        let sx = self.abi.scratch_xmm();
        if signed {
            self.b(pfx);
            self.rex(true, dr, 0, sr, false);
            self.slice(&[0x0F, 0x2C]); // cvttss2si/sd2si dr, sr
            self.modrm_rr(dr, sr);
            self.emit_mov_imm(true, SCRATCH_GPR, 0x8000_0000_0000_0000u64);
            self.emit_alu_rr(true, 0x39, dr, SCRATCH_GPR);
            let j_ok = self.emit_jcc_local(X64Cc::Ne);
            if src_f64 {
                self.b(0x66);
            }
            self.rex(false, sr, 0, sr, false);
            self.slice(&[0x0F, 0x2E]); // ucomis* sr, sr
            self.modrm_rr(sr, sr);
            let j_not_nan = self.emit_jcc_local(X64Cc::Np);
            self.emit_mov_imm(false, dr, 0);
            let j_sp_done = self.emit_jmp_local();
            self.patch_local(j_not_nan);
            self.rex(false, sx, 0, sx, false);
            self.slice(&[0x0F, 0x57]); // xorps sx, sx
            self.modrm_rr(sx, sx);
            if src_f64 {
                self.b(0x66);
            }
            self.rex(false, sr, 0, sx, false);
            self.slice(&[0x0F, 0x2E]); // ucomis* sr, 0.0
            self.modrm_rr(sr, sx);
            let j_neg = self.emit_jcc_local(X64Cc::B);
            self.emit_alu_imm(true, 5, dr, 1); // dec dr -> i64::MAX
            self.patch_local(j_neg);
            self.patch_local(j_sp_done);
            self.patch_local(j_ok);
            if dst_ty.bits() < 64 {
                let (min_v, max_v): (i64, u64) = match dst_ty {
                    Ty::I8 => (i8::MIN as i64, i8::MAX as u64),
                    Ty::I16 => (i16::MIN as i64, i16::MAX as u64),
                    _ => (i32::MIN as i64, i32::MAX as u64),
                };
                self.emit_mov_imm(true, SCRATCH_GPR, max_v);
                self.emit_alu_rr(true, 0x39, dr, SCRATCH_GPR);
                self.rex(true, dr, 0, SCRATCH_GPR, false);
                self.slice(&[0x0F, 0x4F]); // cmovg
                self.modrm_rr(dr, SCRATCH_GPR);
                self.emit_mov_imm(true, SCRATCH_GPR, min_v as u64);
                self.emit_alu_rr(true, 0x39, dr, SCRATCH_GPR);
                self.rex(true, dr, 0, SCRATCH_GPR, false);
                self.slice(&[0x0F, 0x4C]); // cmovl
                self.modrm_rr(dr, SCRATCH_GPR);
            }
        } else {
            // Rust saturating `f -> uN`: NaN/<=0 -> 0, >= 2^64 -> uN::MAX.
            self.rex(false, sx, 0, sx, false);
            self.slice(&[0x0F, 0x57]); // xorps sx, sx (0.0)
            self.modrm_rr(sx, sx);
            if src_f64 {
                self.b(0x66);
            }
            self.rex(false, sr, 0, sx, false);
            self.slice(&[0x0F, 0x2E]); // ucomis* sr, 0.0
            self.modrm_rr(sr, sx);
            let j_pos = self.emit_jcc_local(X64Cc::A);
            self.emit_mov_imm(false, dr, 0);
            let j_done0 = self.emit_jmp_local();
            self.patch_local(j_pos);
            // Compare against 2^63 (`0x5F00_0000` f32 / `0x43E0_0000_0000_0000` f64).
            let c2p63 = if src_f64 { 0x43E0_0000_0000_0000u64 } else { 0x5F00_0000u64 };
            self.emit_mov_imm(src_f64, SCRATCH_GPR, c2p63);
            self.b(0x66);
            self.rex(src_f64, sx, 0, SCRATCH_GPR, false);
            self.slice(&[0x0F, 0x6E]);
            self.modrm_rr(sx, SCRATCH_GPR);
            if src_f64 {
                self.b(0x66);
            }
            self.rex(false, sr, 0, sx, false);
            self.slice(&[0x0F, 0x2E]);
            self.modrm_rr(sr, sx);
            let j_hi = self.emit_jcc_local(X64Cc::Ae);
            self.b(pfx);
            self.rex(true, dr, 0, sr, false);
            self.slice(&[0x0F, 0x2C]);
            self.modrm_rr(dr, sr);
            let j_done1 = self.emit_jmp_local();
            self.patch_local(j_hi);
            let sx2 = self.abi.scratch_xmm2();
            self.emit_movaps_rr(sx2, sr);
            self.b(pfx);
            self.rex(false, sx2, 0, sx, false);
            self.slice(&[0x0F, 0x5C]); // subss/sd sx2, 2^63
            self.modrm_rr(sx2, sx);
            self.b(pfx);
            self.rex(true, dr, 0, sx2, false);
            self.slice(&[0x0F, 0x2C]);
            self.modrm_rr(dr, sx2);
            self.emit_mov_imm(true, SCRATCH_GPR, 0x8000_0000_0000_0000u64);
            self.emit_alu_rr(true, 0x39, dr, SCRATCH_GPR);
            let j_ovf = self.emit_jcc_local(X64Cc::E);
            self.emit_alu_rr(true, 0x09, dr, SCRATCH_GPR); // dr |= 1 << 63
            let j_done2 = self.emit_jmp_local();
            self.patch_local(j_ovf);
            self.emit_mov_imm(true, dr, u64::MAX);
            self.patch_local(j_done2);
            self.patch_local(j_done1);
            if dst_ty.bits() < 64 {
                self.emit_mov_imm(true, SCRATCH_GPR, dst_ty.mask_u64());
                self.emit_alu_rr(true, 0x39, dr, SCRATCH_GPR);
                self.rex(true, dr, 0, SCRATCH_GPR, false);
                self.slice(&[0x0F, 0x47]); // cmova dr, mask
                self.modrm_rr(dr, SCRATCH_GPR);
            }
            self.patch_local(j_done0);
        }
    }

    fn emit_call(&mut self, ci: &crate::ir::CallInfo) {
        // Flush every live value to its `[rbp - off]` slot and clear all volatile regs!
        self.flush_all_live(false);
        // 1. Outgoing stack arguments `[rsp + shadow + off]`.
        let shadow = self.abi.shadow_space();
        for &(reg, ty, val) in &ci.args {
            if let AbiReg::Stack { off, .. } = reg {
                let src_off = self.s.val_home[val.index()];
                let dst_disp = (shadow + off) as i32;
                if is_fp_ty(ty) {
                    let sx = self.abi.scratch_xmm();
                    self.emit_load_xmm(sx, ty == Ty::F64, RBP, src_off);
                    self.emit_store_xmm(sx, ty == Ty::F64, RSP, dst_disp);
                } else {
                    self.emit_load_gpr(SCRATCH_GPR, ty, RBP, src_off);
                    self.emit_store_gpr(SCRATCH_GPR, ty, RSP, dst_disp);
                }
            }
        }
        // 2. Load register arguments cleanly from `[rbp - off]` (zero parallel-copy hazards!).
        let is_direct = matches!(ci.target, CallTarget::Direct(_));
        let mut n_xmm_args = 0u64;
        for &(reg, ty, val) in &ci.args {
            let src_off = self.s.val_home[val.index()];
            match reg {
                AbiReg::Gpr(k) => {
                    let pr = self.abi.arg_gprs()[k as usize];
                    let load_ty = if is_direct { Ty::I64 } else { ty };
                    self.emit_load_gpr(pr, load_ty, RBP, src_off);
                }
                AbiReg::GprSext(k) => {
                    let pr = self.abi.arg_gprs()[k as usize];
                    self.emit_load_gpr(pr, Ty::I64, RBP, src_off);
                    self.copy_clean_narrow(pr, pr, ty, true);
                }
                AbiReg::Fpr(k) => {
                    let px = self.abi.arg_xmms()[k as usize];
                    self.emit_load_xmm(px, ty == Ty::F64, RBP, src_off);
                    n_xmm_args += 1;
                }
                AbiReg::Stack { .. } => {}
            }
        }
        // SysV AMD64 variadic C ABI requires `%al` = number of XMM vector args on external calls.
        if self.abi == TpdeAbi::SysV && matches!(ci.target, CallTarget::Ext(_)) {
            self.emit_mov_imm(false, RAX, n_xmm_args);
        }
        // 3. Emit direct, GOT-indirect, or register-indirect call.
        match ci.target {
            CallTarget::Direct(func) => {
                self.b(0xE8);
                let off = self.pc() as u32;
                self.i32(0);
                self.s.relocs.push(X64Reloc::Rel32Func { off, func, is_tail: false });
            }
            CallTarget::Ext(import) => {
                self.slice(&[0xFF, 0x15]);
                let off = self.pc() as u32;
                self.i32(0);
                self.s.relocs.push(X64Reloc::GotRel32Ext { off, import, is_tail: false });
            }
            CallTarget::Indirect(fn_ptr) => {
                let src_off = self.s.val_home[fn_ptr.index()];
                self.emit_load_gpr(SCRATCH_GPR, Ty::Ptr, RBP, src_off);
                self.slice(&[0x41, 0xFF, 0xD3]); // call r11
            }
        }
        // 4. Bind return values directly into the rolling allocator.
        for &(reg, _, val) in &ci.rets {
            match reg {
                AbiReg::Gpr(k) | AbiReg::GprSext(k) => {
                    self.bind_gpr(val, self.abi.ret_gprs()[k as usize]);
                }
                AbiReg::Fpr(k) => {
                    self.bind_xmm(val, self.abi.ret_xmms()[k as usize]);
                }
                AbiReg::Stack { .. } => unreachable!(),
            }
        }
    }

    /// Emits cycle-safe parallel copies from `src_bi` into `dst_bb`'s Phi home slots.
    /// Assumes all live values in `src_bi` have already been flushed to `[rbp - off]`.
    fn emit_edge_phis(&mut self, src_bi: u32, dst_bb: BlockId) {
        let phis = &self.f.blocks[dst_bb.index()].phis;
        if phis.is_empty() {
            return;
        }
        // Collect `(dst_home_off, src_home_off, is_fp)` excluding no-op self copies.
        let mut pending: Vec<(i32, i32, bool)> = Vec::new();
        for phi in phis {
            if let Some(&(_, arg)) = phi.args.iter().find(|&&(p, _)| p == BlockId(src_bi)) {
                let d_off = self.s.val_home[phi.dst.index()];
                let s_off = self.s.val_home[arg.index()];
                if d_off != s_off {
                    pending.push((d_off, s_off, is_fp_ty(phi.ty)));
                }
            }
        }
        // Topological + cycle-breaking parallel copy on `[rbp - off]` slots (uses `SCRATCH_GPR` + `RAX`).
        while !pending.is_empty() {
            if let Some(idx) = pending.iter().position(|&(d, _, _)| !pending.iter().any(|&(_, s, _)| s == d)) {
                let (d_off, s_off, _) = pending.swap_remove(idx);
                self.emit_load_gpr(SCRATCH_GPR, Ty::I64, RBP, s_off);
                self.emit_store_gpr(SCRATCH_GPR, Ty::I64, RBP, d_off);
            } else {
                // Cycle: break by saving `pending[0].dst` into `RAX` (all regs were flushed!) and redirecting
                // any remaining source referencing `saved_slot` to finish at the end.
                let (d0, s0, _) = pending.swap_remove(0);
                self.emit_load_gpr(RAX, Ty::I64, RBP, d0);
                self.emit_load_gpr(SCRATCH_GPR, Ty::I64, RBP, s0);
                self.emit_store_gpr(SCRATCH_GPR, Ty::I64, RBP, d0);
                // Now `d0` is written; resolve the chain backwards until we reach the move reading `d0`.
                let mut cur_free = s0;
                while cur_free != d0 {
                    if let Some(pos) = pending.iter().position(|&(d, _, _)| d == cur_free) {
                        let (dn, sn, _) = pending.swap_remove(pos);
                        if sn == d0 {
                            self.emit_store_gpr(RAX, Ty::I64, RBP, dn);
                        } else {
                            self.emit_load_gpr(SCRATCH_GPR, Ty::I64, RBP, sn);
                            self.emit_store_gpr(SCRATCH_GPR, Ty::I64, RBP, dn);
                        }
                        cur_free = sn;
                    } else {
                        break;
                    }
                }
            }
        }
    }

    fn emit_term(&mut self, bi: u32, next_rpo_bb: Option<u32>) {
        let term = &self.f.blocks[bi as usize].term;
        match term {
            Terminator::Jump(target) => {
                self.flush_all_live(false);
                self.emit_edge_phis(bi, *target);
                if next_rpo_bb != Some(target.0) {
                    self.emit_jmp_bb(target.0);
                }
            }
            Terminator::BrIf { cond, then_bb, else_bb } => {
                self.flush_all_live(true);
                let cr = self.get_gpr(*cond, 0);
                self.rex(false, cr, 0, cr, (4..=7).contains(&cr));
                self.b(0x84); // test cr8, cr8
                self.modrm_rr(cr, cr);
                self.clear_reg_state();
                self.emit_cond_branch(bi, X64Cc::Ne, *then_bb, *else_bb, next_rpo_bb);
            }
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                self.flush_all_live(true);
                let cc = self.emit_icmp_flags(*ty, *op, *lhs, *rhs);
                self.clear_reg_state();
                self.emit_cond_branch(bi, cc, *then_bb, *else_bb, next_rpo_bb);
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                self.flush_all_live(true);
                let cc = self.emit_icmp_imm_flags(*ty, *op, *lhs, *imm);
                self.clear_reg_state();
                self.emit_cond_branch(bi, cc, *then_bb, *else_bb, next_rpo_bb);
            }
            Terminator::Switch { val, ty, default, cases } => {
                self.flush_all_live(true);
                let vr = self.get_gpr(*val, 0);
                self.copy_clean_narrow(SCRATCH_GPR, vr, *ty, false);
                self.clear_reg_state();
                let is64 = ty.is_64();
                for &(cval, target) in cases {
                    let masked = cval & ty.mask_u64();
                    if let Some(s32) = fit_i32(masked, is64) {
                        self.emit_alu_imm(is64, 7, SCRATCH_GPR, s32);
                    } else {
                        self.emit_mov_imm(is64, RAX, masked);
                        self.emit_alu_rr(is64, 0x39, SCRATCH_GPR, RAX);
                    }
                    if self.f.blocks[target.index()].phis.is_empty() {
                        self.emit_jcc_bb(X64Cc::E, target.0);
                    } else {
                        let j_skip = self.emit_jcc_local(X64Cc::Ne);
                        self.emit_edge_phis(bi, target);
                        self.emit_jmp_bb(target.0);
                        self.patch_local(j_skip);
                    }
                }
                self.emit_edge_phis(bi, *default);
                if next_rpo_bb != Some(default.0) {
                    self.emit_jmp_bb(default.0);
                }
            }
            Terminator::Ret(vals) => {
                // Flush any values needed for return to `[rbp - off]`, then load cleanly into ABI ret regs.
                for &(_, _, v) in vals {
                    let vi = v.index();
                    let r = self.s.val_reg[vi];
                    if r != NO_REG && self.s.val_dirty[vi] != 0 {
                        let off = self.ensure_home_slot(vi);
                        if is_fp_ty(self.f.val_ty[vi]) {
                            self.emit_store_xmm(r, true, RBP, off);
                        } else {
                            self.emit_store_gpr(r, Ty::I64, RBP, off);
                        }
                        self.s.val_dirty[vi] = 0;
                    }
                }
                for &(reg, ty, v) in vals {
                    let off = self.s.val_home[v.index()];
                    match reg {
                        AbiReg::Gpr(k) | AbiReg::GprSext(k) => {
                            let pr = self.abi.ret_gprs()[k as usize];
                            self.emit_load_gpr(pr, Ty::I64, RBP, off);
                        }
                        AbiReg::Fpr(k) => {
                            let px = self.abi.ret_xmms()[k as usize];
                            self.emit_load_xmm(px, ty == Ty::F64, RBP, off);
                        }
                        AbiReg::Stack { .. } => unreachable!(),
                    }
                }
                self.clear_reg_state();
                self.emit_epilogue();
            }
            Terminator::TailCall { target, args } => {
                self.flush_all_live(false);
                let is_direct = matches!(target, CallTarget::Direct(_));
                let mut n_xmm_args = 0u64;
                for &(reg, ty, val) in args {
                    let src_off = self.s.val_home[val.index()];
                    match reg {
                        AbiReg::Gpr(k) => {
                            let pr = self.abi.arg_gprs()[k as usize];
                            self.emit_load_gpr(pr, if is_direct { Ty::I64 } else { ty }, RBP, src_off);
                        }
                        AbiReg::GprSext(k) => {
                            let pr = self.abi.arg_gprs()[k as usize];
                            self.emit_load_gpr(pr, Ty::I64, RBP, src_off);
                            self.copy_clean_narrow(pr, pr, ty, true);
                        }
                        AbiReg::Fpr(k) => {
                            let px = self.abi.arg_xmms()[k as usize];
                            self.emit_load_xmm(px, ty == Ty::F64, RBP, src_off);
                            n_xmm_args += 1;
                        }
                        AbiReg::Stack { .. } => unreachable!(),
                    }
                }
                if self.abi == TpdeAbi::SysV && matches!(target, CallTarget::Ext(_)) {
                    self.emit_mov_imm(false, RAX, n_xmm_args);
                }
                if let CallTarget::Indirect(fn_ptr) = *target {
                    self.emit_load_gpr(SCRATCH_GPR, Ty::Ptr, RBP, self.s.val_home[fn_ptr.index()]);
                }
                self.slice(&[0x48, 0x89, 0xEC, 0x5D]); // mov rsp, rbp; pop rbp
                match *target {
                    CallTarget::Direct(func) => {
                        self.b(0xE9);
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.s.relocs.push(X64Reloc::Rel32Func { off, func, is_tail: true });
                    }
                    CallTarget::Ext(import) => {
                        self.slice(&[0xFF, 0x25]);
                        let off = self.pc() as u32;
                        self.i32(0);
                        self.s.relocs.push(X64Reloc::GotRel32Ext { off, import, is_tail: true });
                    }
                    CallTarget::Indirect(_) => {
                        self.slice(&[0x41, 0xFF, 0xE3]); // jmp r11
                    }
                }
            }
            Terminator::Trap | Terminator::Unreachable => {
                self.clear_reg_state();
                self.slice(&[0x0F, 0x0B]); // ud2
            }
        }
    }

    fn emit_cond_branch(
        &mut self,
        bi: u32,
        cc: X64Cc,
        then_bb: BlockId,
        else_bb: BlockId,
        next_rpo_bb: Option<u32>,
    ) {
        let then_phis = !self.f.blocks[then_bb.index()].phis.is_empty();
        let else_phis = !self.f.blocks[else_bb.index()].phis.is_empty();
        if !then_phis && !else_phis {
            if next_rpo_bb == Some(then_bb.0) {
                self.emit_jcc_bb(cc.invert(), else_bb.0);
            } else {
                self.emit_jcc_bb(cc, then_bb.0);
                if next_rpo_bb != Some(else_bb.0) {
                    self.emit_jmp_bb(else_bb.0);
                }
            }
        } else {
            let j_else = self.emit_jcc_local(cc.invert());
            self.emit_edge_phis(bi, then_bb);
            self.emit_jmp_bb(then_bb.0);
            self.patch_local(j_else);
            self.emit_edge_phis(bi, else_bb);
            if next_rpo_bb != Some(else_bb.0) {
                self.emit_jmp_bb(else_bb.0);
            }
        }
    }

    fn clear_reg_state(&mut self) {
        for &r in self.abi.alloc_gprs() {
            let vi = self.gpr_owner[r as usize];
            if vi != NO_VAL {
                self.s.val_reg[vi as usize] = NO_REG;
                self.s.val_dirty[vi as usize] = 0;
                self.gpr_owner[r as usize] = NO_VAL;
            }
        }
        for &r in self.abi.alloc_xmms() {
            let vi = self.xmm_owner[r as usize];
            if vi != NO_VAL {
                self.s.val_reg[vi as usize] = NO_REG;
                self.s.val_dirty[vi as usize] = 0;
                self.xmm_owner[r as usize] = NO_VAL;
            }
        }
    }
}

/// Pass 2: Emits prologue, RPO basic blocks, epilogues, backpatches `sub rsp, imm32` & all `rel32` branches.
fn codegen(f: &SsaFn, abi: TpdeAbi, plan: &Pass1Plan, s: &mut TpdeScratch) -> Option<X64CompiledFn> {
    let n_blocks = f.blocks.len();
    let n_vals = f.val_ty.len();
    s.val_reg.clear();
    s.val_reg.resize(n_vals, NO_REG);
    s.val_dirty.clear();
    s.val_dirty.resize(n_vals, 0);
    s.bb_pc.clear();
    s.bb_pc.resize(n_blocks, 0);
    s.fixups.clear();
    s.bytes.clear();
    s.relocs.clear();

    // Fixed 11-byte prologue: `push rbp; mov rbp, rsp; sub rsp, <imm32>` (imm32 backpatched at end!).
    s.bytes.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x81, 0xEC, 0, 0, 0, 0]);
    let rpo_len = s.rpo.len();
    let rpo_copy: Vec<u32> = s.rpo.clone();

    let mut g = TpdeGen {
        f,
        abi,
        s,
        gpr_owner: [NO_VAL; 16],
        xmm_owner: [NO_VAL; 16],
        local_bytes: plan.init_local_bytes,
        out_args: plan.out_args,
        cur_pos: 0,
        overflowed: false,
    };

    for (ri, &bi_u32) in rpo_copy.iter().enumerate() {
        let bi = bi_u32 as usize;
        g.s.bb_pc[bi] = g.pc();
        g.clear_reg_state();
        let blk = &f.blocks[bi];
        let base_pos = g.s.blk_start[bi] + blk.phis.len() as u32;
        // In entry block `bb0`, bind all incoming register `Param`s FIRST so preceding stack-param loads
        // or other instructions can never allocate and clobber an unread incoming argument register!
        if bi == 0 {
            for (ii, inst) in blk.insts.iter().enumerate() {
                if matches!(inst, Inst::Param { reg: AbiReg::Gpr(_) | AbiReg::GprSext(_) | AbiReg::Fpr(_), .. }) {
                    g.cur_pos = base_pos + ii as u32;
                    g.emit_inst(inst);
                }
            }
        }
        let mut pos = base_pos;
        for inst in &blk.insts {
            if bi == 0
                && matches!(inst, Inst::Param { reg: AbiReg::Gpr(_) | AbiReg::GprSext(_) | AbiReg::Fpr(_), .. })
            {
                pos += 1;
                continue;
            }
            g.cur_pos = pos;
            g.free_dead_regs();
            g.emit_inst(inst);
            pos += 1;
        }
        g.cur_pos = pos;
        let next_bb = rpo_copy.get(ri + 1).copied();
        g.emit_term(bi_u32, next_bb);
    }

    if g.overflowed {
        return None;
    }

    // Backpatch `sub rsp, frame_bytes` (aligned to 16B so `rsp % 16 == 0` at every call!).
    let frame_bytes = align_up(g.local_bytes.checked_add(g.out_args)?, 16);
    if frame_bytes > MAX_FRAME_BYTES {
        return None;
    }
    g.s.bytes[7..11].copy_from_slice(&frame_bytes.to_le_bytes());

    // Patch all forward & backward `rel32` branch fixups in one linear sweep.
    for &(disp_off, target_bb) in &g.s.fixups {
        let target_pc = *g.s.bb_pc.get(target_bb as usize)?;
        let rel = i32::try_from((target_pc as isize) - (disp_off as isize + 4)).ok()?;
        g.s.bytes[disp_off..disp_off + 4].copy_from_slice(&rel.to_le_bytes());
    }
    let _ = rpo_len;

    Some(X64CompiledFn {
        bytes: g.s.bytes.clone(),
        relocs: g.s.relocs.clone(),
        unwind: X64Unwind { frame_bytes, saved_gpr_mask: 0, has_fp: true, frameless: false },
        call_sites: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{AtomicOrd, AtomicRmwOp, CallInfo, Phi};

    fn new_vals<const N: usize>(f: &mut SsaFn, ty: Ty) -> [Val; N] {
        std::array::from_fn(|_| f.new_val(ty))
    }

    /// Builds a rich multi-block SSA benchmark/oracle function with loops, phi swap cycles,
    /// `Select`, `Switch`, `IntOvf`, shifts/div/rem/bitops, stack slots, and SSE2 `F64` math.
    fn build_oracle_kernel(id: u32, name: &str) -> SsaFn {
        let mut f = SsaFn::new(id, name.into());
        let b0 = f.new_block();
        let b_loop = f.new_block();
        let b_sw0 = f.new_block();
        let b_sw1 = f.new_block();
        let b_swd = f.new_block();
        let b_merge = f.new_block();
        let b_exit = f.new_block();

        let slot = f.new_slot(16, 8, 0);
        let [pn, px] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, pn), (AbiReg::Gpr(1), Ty::I64, px)];

        let [c0, c1, c3, c7, c_init_a, c_init_b] = new_vals(&mut f, Ty::I64);
        f.blocks[b0.index()].insts = vec![
            Inst::Param { dst: pn, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: px, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Const { dst: c3, ty: Ty::I64, val: 3 },
            Inst::Const { dst: c7, ty: Ty::I64, val: 7 },
            Inst::IntBin { dst: c_init_a, ty: Ty::I64, op: IntBinOp::Xor, lhs: px, rhs: c7 },
            Inst::IntBin { dst: c_init_b, ty: Ty::I64, op: IntBinOp::Add, lhs: px, rhs: c3 },
            Inst::SlotStore { ty: Ty::I64, slot, off: 0, val: c_init_a },
            Inst::SlotStore { ty: Ty::I64, slot, off: 8, val: c_init_b },
        ];
        f.blocks[b0.index()].term = Terminator::Jump(b_loop);

        let [i_phi, a_phi, b_phi, acc_phi] = new_vals(&mut f, Ty::I64);
        let [sw_key, v_sw0, v_sw1, v_swd, step_v] = new_vals(&mut f, Ty::I64);
        let [next_i, next_a, next_b, next_acc, prod, rem, rot, clz_v, pop_v, slot_ld, ovf_v] =
            new_vals(&mut f, Ty::I64);
        let ovf_f = f.new_val(Ty::I8);
        let ovf_z = f.new_val(Ty::I64);
        let [fa, fb, fc, fd] = new_vals(&mut f, Ty::F64);
        let f_int = f.new_val(Ty::I64);
        let f_cmp = f.new_val(Ty::I8);
        let sel_v = f.new_val(Ty::I64);

        f.blocks[b_loop.index()].phis = vec![
            Phi { dst: i_phi, ty: Ty::I64, args: vec![(b0, c0), (b_merge, next_i)] },
            // Intentional phi swap cycle (`a <- b`, `b <- a`) across backedge!
            Phi { dst: a_phi, ty: Ty::I64, args: vec![(b0, c_init_a), (b_merge, next_a)] },
            Phi { dst: b_phi, ty: Ty::I64, args: vec![(b0, c_init_b), (b_merge, next_b)] },
            Phi { dst: acc_phi, ty: Ty::I64, args: vec![(b0, c0), (b_merge, next_acc)] },
        ];
        f.blocks[b_loop.index()].insts = vec![
            Inst::IntBinImm { dst: sw_key, ty: Ty::I64, op: IntBinOp::And, lhs: i_phi, imm: 3 },
        ];
        f.blocks[b_loop.index()].term = Terminator::Switch {
            val: sw_key,
            ty: Ty::I64,
            default: b_swd,
            cases: vec![(0, b_sw0), (1, b_sw1)],
        };

        f.blocks[b_sw0.index()].insts = vec![
            Inst::IntBin { dst: v_sw0, ty: Ty::I64, op: IntBinOp::Add, lhs: a_phi, rhs: b_phi },
        ];
        f.blocks[b_sw0.index()].term = Terminator::Jump(b_merge);

        f.blocks[b_sw1.index()].insts = vec![
            Inst::IntBin { dst: v_sw1, ty: Ty::I64, op: IntBinOp::Sub, lhs: a_phi, rhs: b_phi },
        ];
        f.blocks[b_sw1.index()].term = Terminator::Jump(b_merge);

        f.blocks[b_swd.index()].insts = vec![
            Inst::IntBin { dst: v_swd, ty: Ty::I64, op: IntBinOp::Xor, lhs: a_phi, rhs: b_phi },
        ];
        f.blocks[b_swd.index()].term = Terminator::Jump(b_merge);

        f.blocks[b_merge.index()].phis = vec![Phi {
            dst: step_v,
            ty: Ty::I64,
            args: vec![(b_sw0, v_sw0), (b_sw1, v_sw1), (b_swd, v_swd)],
        }];
        let [t1, t2, t3, t4, t5] = new_vals(&mut f, Ty::I64);
        f.blocks[b_merge.index()].insts = vec![
            Inst::IntBinImm { dst: prod, ty: Ty::I64, op: IntBinOp::Mul, lhs: step_v, imm: 13 },
            Inst::IntBinImm { dst: rem, ty: Ty::I64, op: IntBinOp::SRem, lhs: prod, imm: 97 },
            Inst::IntBinImm { dst: rot, ty: Ty::I64, op: IntBinOp::Ror, lhs: b_phi, imm: 5 },
            Inst::IntUn { dst: clz_v, ty: Ty::I64, op: IntUnOp::Clz, src: a_phi },
            Inst::IntUn { dst: pop_v, ty: Ty::I64, op: IntUnOp::Popcnt, src: b_phi },
            Inst::SlotLoad { dst: slot_ld, ty: Ty::I64, slot, off: 0 },
            Inst::IntOvf { dst_val: ovf_v, dst_ovf: ovf_f, ty: Ty::I64, op: OvfOp::AddS, lhs: rem, rhs: slot_ld },
            Inst::ZExt { dst: ovf_z, dst_ty: Ty::I64, src_ty: Ty::I8, src: ovf_f },
            Inst::IntToFlt { dst: fa, dst_ty: Ty::F64, src_ty: Ty::I64, signed: true, src: a_phi },
            Inst::IntToFlt { dst: fb, dst_ty: Ty::F64, src_ty: Ty::I64, signed: true, src: c3 },
            Inst::FltBin { dst: fc, ty: Ty::F64, op: FltBinOp::FAdd, lhs: fa, rhs: fb },
            Inst::FltBin { dst: fd, ty: Ty::F64, op: FltBinOp::FMul, lhs: fc, rhs: fb },
            Inst::FCmp { dst: f_cmp, ty: Ty::F64, op: FCmpOp::Gt, lhs: fd, rhs: fa },
            Inst::FltToInt { dst: f_int, dst_ty: Ty::I64, src_ty: Ty::F64, signed: true, src: fd },
            Inst::Select { dst: sel_v, ty: Ty::I64, cond: f_cmp, tval: f_int, fval: rot },
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Xor, lhs: ovf_v, rhs: clz_v },
            Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: pop_v },
            Inst::IntBin { dst: t3, ty: Ty::I64, op: IntBinOp::Xor, lhs: t2, rhs: ovf_z },
            Inst::IntBin { dst: t4, ty: Ty::I64, op: IntBinOp::Add, lhs: t3, rhs: sel_v },
            Inst::IntBin { dst: next_acc, ty: Ty::I64, op: IntBinOp::Xor, lhs: acc_phi, rhs: t4 },
            Inst::SlotStore { ty: Ty::I64, slot, off: 0, val: next_acc },
            // Swap `a_phi` and `b_phi` (`next_a = b_phi`, `next_b = a_phi + 1`) to test phi cycle breaking!
            Inst::Copy { dst: next_a, ty: Ty::I64, src: b_phi },
            Inst::IntBinImm { dst: t5, ty: Ty::I64, op: IntBinOp::Add, lhs: a_phi, imm: 1 },
            Inst::Copy { dst: next_b, ty: Ty::I64, src: t5 },
            Inst::IntBinImm { dst: next_i, ty: Ty::I64, op: IntBinOp::Add, lhs: i_phi, imm: 1 },
        ];
        f.blocks[b_merge.index()].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::SLt,
            lhs: next_i,
            rhs: pn,
            then_bb: b_loop,
            else_bb: b_exit,
        };

        f.blocks[b_exit.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, next_acc)]);
        f
    }

    /// Builds a high-register-pressure function (>14 simultaneously live GPRs + a nested call)
    /// to stress Belady eviction and call-boundary flushing.
    fn build_pressure_fn(id: u32, name: &str, callee_id: u32) -> SsaFn {
        let mut f = SsaFn::new(id, name.into());
        let b0 = f.new_block();
        let [p0, p1] = new_vals(&mut f, Ty::I64);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, p0), (AbiReg::Gpr(1), Ty::I64, p1)];
        let mut insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: p1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
        ];
        let mut live = Vec::new();
        for k in 0..16u64 {
            let v = f.new_val(Ty::I64);
            insts.push(Inst::IntBinImm {
                dst: v,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: if k & 1 == 0 { p0 } else { p1 },
                imm: k * 17 + 3,
            });
            live.push(v);
        }
        let call_ret = f.new_val(Ty::I64);
        let c5 = f.new_val(Ty::I64);
        insts.push(Inst::Const { dst: c5, ty: Ty::I64, val: 5 });
        insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(callee_id),
            args: vec![(AbiReg::Gpr(0), Ty::I64, c5), (AbiReg::Gpr(1), Ty::I64, live[7])],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, call_ret)],
            lpad: None,
            lpad_catch: false,
        })));
        let mut acc = call_ret;
        for v in live {
            let next = f.new_val(Ty::I64);
            insts.push(Inst::IntBin { dst: next, ty: Ty::I64, op: IntBinOp::Xor, lhs: acc, rhs: v });
            acc = next;
        }
        f.blocks[b0.index()].insts = insts;
        f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f
    }

    #[test]
    fn tpde_hostile_negative_fallbacks() {
        let t = X64Target::MACOS;

        // 1. I128 value -> clean `None` fallback.
        let mut f_i128 = SsaFn::new(0, "_neg_i128".into());
        let b0 = f_i128.new_block();
        let v = f_i128.new_val(Ty::I128);
        f_i128.blocks[b0.index()].insts = vec![Inst::Const128 { dst: v, lo: 1, hi: 2 }];
        f_i128.blocks[b0.index()].term = Terminator::Ret(vec![]);
        assert!(compile_fn(&f_i128, &t, TpdeAbi::SysV).is_none());

        // 2. AtomicRmw -> clean `None` fallback.
        let mut f_atom = SsaFn::new(1, "_neg_atom".into());
        let b0 = f_atom.new_block();
        let p = f_atom.new_val(Ty::Ptr);
        let [val, out] = new_vals(&mut f_atom, Ty::I64);
        f_atom.blocks[b0.index()].insts = vec![
            Inst::Param { dst: p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: val, ty: Ty::I64, val: 1 },
            Inst::AtomicRmw { dst: out, ty: Ty::I64, op: AtomicRmwOp::Add, ord: AtomicOrd::AcqRel, ptr: p, val },
        ];
        f_atom.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, out)]);
        assert!(compile_fn(&f_atom, &t, TpdeAbi::SysV).is_none());

        // 3. Unwinding call with landing pad -> clean `None` fallback.
        let mut f_lpad = SsaFn::new(2, "_neg_lpad".into());
        let b0 = f_lpad.new_block();
        let b1 = f_lpad.new_block();
        f_lpad.blocks[b0.index()].insts = vec![Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(9),
            args: vec![],
            rets: vec![],
            lpad: Some(b1),
            lpad_catch: false,
        }))];
        f_lpad.blocks[b0.index()].term = Terminator::Ret(vec![]);
        f_lpad.blocks[b1.index()].term = Terminator::Trap;
        assert!(compile_fn(&f_lpad, &t, TpdeAbi::SysV).is_none());

        // 4. Oversized stack frame (> MAX_FRAME_BYTES) -> clean `None` fallback.
        let mut f_big = SsaFn::new(3, "_neg_big".into());
        let b0 = f_big.new_block();
        let _ = f_big.new_slot(8192, 16, 0);
        f_big.blocks[b0.index()].term = Terminator::Ret(vec![]);
        assert!(compile_fn(&f_big, &t, TpdeAbi::SysV).is_none());
    }

    #[test]
    fn tpde_win64_abi_encodes_shadow_space_and_regs() {
        let f_k = build_oracle_kernel(1, "_w64_kernel");
        let f_p = build_pressure_fn(0, "_w64_pressure", 1);
        let c_k = compile_fn(&f_k, &X64Target::LINUX, TpdeAbi::Win64).expect("Win64 kernel");
        let c_p = compile_fn(&f_p, &X64Target::LINUX, TpdeAbi::Win64).expect("Win64 pressure");
        assert!(c_k.unwind.has_fp && c_k.unwind.saved_gpr_mask == 0);
        assert!(c_p.unwind.frame_bytes >= 32, "Win64 caller must reserve >=32B shadow space");
        assert_eq!(&c_k.bytes[..4], &[0x55, 0x48, 0x89, 0xE5]);
        assert!(c_k.bytes.ends_with(&[0x48, 0x89, 0xEC, 0x5D, 0xC3]));

        // Verify emitted x86_64 machine code decodes cleanly via `/usr/bin/objdump` (0 invalid opcodes).
        if std::path::Path::new("/usr/bin/objdump").exists() {
            let tmp = std::env::temp_dir().join(format!("tpde_objdump_{}.bin", std::process::id()));
            if std::fs::write(&tmp, &c_k.bytes).is_ok() {
                if let Ok(out) = std::process::Command::new("/usr/bin/objdump")
                    .args(["-D", "-b", "binary", "-m", "i386:x86-64"])
                    .arg(&tmp)
                    .output()
                {
                    let _ = std::fs::remove_file(&tmp);
                    if out.status.success() {
                        let txt = String::from_utf8_lossy(&out.stdout);
                        assert!(!txt.contains("<unknown>") && !txt.contains("(bad)"), "bad decode:\n{txt}");
                    }
                } else {
                    let _ = std::fs::remove_file(&tmp);
                }
            }
        }
    }

    #[test]
    fn tpde_rosetta2_differential_oracle_and_speed_bench() {
        let t = X64Target::MACOS;
        let f_k_tpde = build_oracle_kernel(1, "_tpde_k");
        let f_k_full = build_oracle_kernel(2, "_full_k");
        let f_p_tpde = build_pressure_fn(3, "_tpde_p", 1);
        let f_p_full = build_pressure_fn(4, "_full_p", 2);

        let n_k_tpde = compile_native(&f_k_tpde, &t).expect("tpde kernel");
        let n_k_full = crate::x64::compile_fn(&f_k_full, &t).expect("full kernel");
        let n_p_tpde = compile_native(&f_p_tpde, &t).expect("tpde pressure");
        let n_p_full = crate::x64::compile_fn(&f_p_full, &t).expect("full pressure");

        // Driver `_main`: runs BOTH TPDE and full x64 backend on multiple inputs and asserts bit-exact equality!
        let mut f_main = SsaFn::new(0, "_main".into());
        let bm = f_main.new_block();
        let [c12, c42, c99, r1, r2, r3, r4, d1, d2, diff, c0, ok, c77, c1, ret] = new_vals(&mut f_main, Ty::I64);
        f_main.blocks[bm.index()].insts = vec![
            Inst::Const { dst: c12, ty: Ty::I64, val: 12 },
            Inst::Const { dst: c42, ty: Ty::I64, val: 42 },
            Inst::Const { dst: c99, ty: Ty::I64, val: 99 },
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c12), (AbiReg::Gpr(1), Ty::I64, c42)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c12), (AbiReg::Gpr(1), Ty::I64, c42)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(3),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c42), (AbiReg::Gpr(1), Ty::I64, c99)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r3)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(4),
                args: vec![(AbiReg::Gpr(0), Ty::I64, c42), (AbiReg::Gpr(1), Ty::I64, c99)],
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r4)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::IntBin { dst: d1, ty: Ty::I64, op: IntBinOp::Xor, lhs: r1, rhs: r2 },
            Inst::IntBin { dst: d2, ty: Ty::I64, op: IntBinOp::Xor, lhs: r3, rhs: r4 },
            Inst::IntBin { dst: diff, ty: Ty::I64, op: IntBinOp::Or, lhs: d1, rhs: d2 },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::ICmp { dst: ok, ty: Ty::I64, op: ICmpOp::Eq, lhs: diff, rhs: c0 },
            Inst::Const { dst: c77, ty: Ty::I64, val: 77 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Select { dst: ret, ty: Ty::I64, cond: ok, tval: c77, fval: c1 },
        ];
        f_main.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);

        let n_main = compile_native(&f_main, &t).expect("tpde main");

        if let Some(code) = crate::x64::tests::run_rosetta_code_pub(
            "tpde_oracle",
            &["_main", "_tpde_k", "_full_k", "_tpde_p", "_full_p"],
            vec![Some(n_main), Some(n_k_tpde), Some(n_k_full), Some(n_p_tpde), Some(n_p_full)],
        ) {
            assert_eq!(code, 77, "TPDE vs full x64 Rosetta 2 differential oracle mismatch: {code}");
        }

        // Measured compile-time throughput benchmark (1,000 compilations: TPDE vs full x64 pipeline).
        const N_ITERS: usize = 1000;
        let t0 = std::time::Instant::now();
        let mut tpde_bytes = 0usize;
        for _ in 0..N_ITERS {
            tpde_bytes += compile_fn(&f_k_tpde, &t, TpdeAbi::SysV).unwrap().bytes.len();
        }
        let tpde_us = t0.elapsed().as_micros().max(1);

        let t1 = std::time::Instant::now();
        let mut full_bytes = 0usize;
        for _ in 0..N_ITERS {
            full_bytes += crate::x64::compile_fn_raw(&f_k_tpde, &t).unwrap().bytes.len();
        }
        let full_us = t1.elapsed().as_micros().max(1);
        eprintln!(
            "[tpde_x64 bench] {N_ITERS}× oracle_kernel: tpde={}us ({}B) vs full={}us ({}B) => {:.2}× faster",
            tpde_us,
            tpde_bytes / N_ITERS,
            full_us,
            full_bytes / N_ITERS,
            full_us as f64 / tpde_us as f64
        );
    }

    #[test]
    fn tpde_interleaved_stack_and_reg_params_live_rosetta2() {
        let t = X64Target::MACOS;
        // Interleaves `Stack { off: 0 }` BEFORE `Gpr(4)`/`Gpr(5)` so a buggy allocator that allocates
        // `R9`/`R8` for the stack param would clobber unread incoming register args!
        let make_fn = |id: u32, name: &str| -> SsaFn {
            let mut f = SsaFn::new(id, name.into());
            let b0 = f.new_block();
            let [a0, a1, a2, a3, a4, a5, a6, a7] = new_vals(&mut f, Ty::I64);
            f.params = vec![
                (AbiReg::Gpr(0), Ty::I64, a0),
                (AbiReg::Gpr(1), Ty::I64, a1),
                (AbiReg::Gpr(2), Ty::I64, a2),
                (AbiReg::Gpr(3), Ty::I64, a3),
                (AbiReg::Gpr(4), Ty::I64, a4),
                (AbiReg::Gpr(5), Ty::I64, a5),
                (AbiReg::Stack { off: 0, packed: false }, Ty::I64, a6),
                (AbiReg::Stack { off: 8, packed: false }, Ty::I64, a7),
            ];
            let [s1, s2, s3, s4, s5, s6, s7] = new_vals(&mut f, Ty::I64);
            f.blocks[b0.index()].insts = vec![
                // Intentionally place Stack params BEFORE Gpr(4)/Gpr(5)!
                Inst::Param { dst: a6, ty: Ty::I64, reg: AbiReg::Stack { off: 0, packed: false } },
                Inst::Param { dst: a7, ty: Ty::I64, reg: AbiReg::Stack { off: 8, packed: false } },
                Inst::Param { dst: a0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
                Inst::Param { dst: a1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
                Inst::Param { dst: a2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
                Inst::Param { dst: a3, ty: Ty::I64, reg: AbiReg::Gpr(3) },
                Inst::Param { dst: a4, ty: Ty::I64, reg: AbiReg::Gpr(4) },
                Inst::Param { dst: a5, ty: Ty::I64, reg: AbiReg::Gpr(5) },
                Inst::IntBin { dst: s1, ty: Ty::I64, op: IntBinOp::Add, lhs: a0, rhs: a1 },
                Inst::IntBin { dst: s2, ty: Ty::I64, op: IntBinOp::Add, lhs: s1, rhs: a2 },
                Inst::IntBin { dst: s3, ty: Ty::I64, op: IntBinOp::Add, lhs: s2, rhs: a3 },
                Inst::IntBin { dst: s4, ty: Ty::I64, op: IntBinOp::Add, lhs: s3, rhs: a4 },
                Inst::IntBin { dst: s5, ty: Ty::I64, op: IntBinOp::Add, lhs: s4, rhs: a5 },
                Inst::IntBin { dst: s6, ty: Ty::I64, op: IntBinOp::Add, lhs: s5, rhs: a6 },
                Inst::IntBin { dst: s7, ty: Ty::I64, op: IntBinOp::Add, lhs: s6, rhs: a7 },
            ];
            f.blocks[b0.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, s7)]);
            f
        };
        let f_tpde = make_fn(1, "_tpde_8args");
        let f_full = make_fn(2, "_full_8args");
        let n_tpde = compile_native(&f_tpde, &t).expect("tpde 8args");
        let n_full = crate::x64::compile_fn(&f_full, &t).expect("full 8args");

        let mut fm = SsaFn::new(0, "_main".into());
        let bm = fm.new_block();
        let ks = new_vals::<8>(&mut fm, Ty::I64);
        let [r1, r2, eq, c88, c1, ret] = new_vals(&mut fm, Ty::I64);
        let eq8 = fm.new_val(Ty::I8);
        let mut insts = Vec::new();
        for (i, &k) in ks.iter().enumerate() {
            insts.push(Inst::Const { dst: k, ty: Ty::I64, val: (i as u64 + 1) * 11 });
        }
        let mk_args = || {
            vec![
                (AbiReg::Gpr(0), Ty::I64, ks[0]),
                (AbiReg::Gpr(1), Ty::I64, ks[1]),
                (AbiReg::Gpr(2), Ty::I64, ks[2]),
                (AbiReg::Gpr(3), Ty::I64, ks[3]),
                (AbiReg::Gpr(4), Ty::I64, ks[4]),
                (AbiReg::Gpr(5), Ty::I64, ks[5]),
                (AbiReg::Stack { off: 0, packed: false }, Ty::I64, ks[6]),
                (AbiReg::Stack { off: 8, packed: false }, Ty::I64, ks[7]),
            ]
        };
        insts.extend([
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(1),
                args: mk_args(),
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r1)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(2),
                args: mk_args(),
                rets: vec![(AbiReg::Gpr(0), Ty::I64, r2)],
                lpad: None,
                lpad_catch: false,
            })),
            Inst::ICmp { dst: eq8, ty: Ty::I64, op: ICmpOp::Eq, lhs: r1, rhs: r2 },
            Inst::ZExt { dst: eq, dst_ty: Ty::I64, src_ty: Ty::I8, src: eq8 },
            Inst::Const { dst: c88, ty: Ty::I64, val: 88 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
            Inst::Select { dst: ret, ty: Ty::I64, cond: eq, tval: c88, fval: c1 },
        ]);
        fm.blocks[bm.index()].insts = insts;
        fm.blocks[bm.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, ret)]);
        let nm = compile_native(&fm, &t).expect("tpde main");
        if let Some(code) = crate::x64::tests::run_rosetta_code_pub(
            "tpde_8args",
            &["_main", "_tpde_8args", "_full_8args"],
            vec![Some(nm), Some(n_tpde), Some(n_full)],
        ) {
            assert_eq!(code, 88, "TPDE interleaved 8-arg Rosetta 2 mismatch: {code}");
        }
    }
}
