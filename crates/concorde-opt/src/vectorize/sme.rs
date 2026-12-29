//! P2-4A: Apple M4/M5 SME/SME2 (512-bit Streaming SVE + ZA Matrix Tiles) Auto-Lowering.
//!
//! Detects dense floating-point kernels in `SsaFn` and lowers them to runtime-guarded,
//! ABI-compliant Apple Silicon SME/SME2 microkernels (backed by [`crate::emit_sme`]) with
//! seamless NEON/scalar fallback for small dimensions, pointer aliasing, or non-SME Macs:
//!
//! - **Kernel 1 (Dense `f32`/`f64` GEMM)**: Triple-nested `i-j-k` and `i-k-j` matrix multiply
//!   (`C[i,j] = (0 | C[i,j]) + sum_k A[i,k] * B[k,j]`) -> `2×(16×16 f32)` / `2×(8×8 f64)`
//!   `ZA` `fmopa` tiles + in-`ZA` hardware transpose (`za2`).
//! - **Kernel 2 (512-bit Streaming SVE)**: Dense `f32`/`f64` dot-product / L2 norm, `saxpy` /
//!   `daxpy`, horizontal sum reduction, and elementwise `FAdd`/`FSub`/`FMul` -> 4-way unrolled
//!   512-bit Streaming SVE (`64 f32`/iter or `32 f64`/iter) with predicated `whilelo` tails.
//!
//! # Soundness & macOS SME ABI Guarantees
//! 1. **Zero calls / traps / atomics / stack escapes** in any SME-lowered function.
//! 2. **Zero live NEON/FP registers across `smstart`/`smstop`**: every emitted microkernel
//!    saves/restores `d8..d15` around `smstart`/`smstop` and stages FP scalars in GPRs.
//! 3. **Overflow-safe runtime pointer-alias disambiguation**: if output buffers overlap inputs
//!    or byte-size multiplication overflows, the wrapper tail-jumps cleanly to the unmodified
//!    NEON/scalar fallback before touching `sp`, callee-saved registers, or FP registers.
//! 4. **Runtime `FEAT_SME` & size guards**: respects `emit_sme::sme_enabled()`,
//!    `has_apple_sme_f64f64()`, optional dynamic `AtomicU8` flag pointers, and minimum trip
//!    thresholds so tiny loops and M1/M2/M3 Macs pay zero mode-switch overhead.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use concorde_codegen::ir::{NativeCallSite, NativeFn, NativeReloc};

use crate::emit_sme::{self, SmeElem, enc};
use crate::ir::{AbiReg, Block, BlockId, DomTree, FltBinOp, ICmpOp, Inst, IntBinOp, SsaFn, Terminator, Ty, Val};
use crate::loops::LoopForest;
use crate::scev::Defs;

// ============================================================================
// 1. Kernel IR Descriptions, Dispatch Policy, and Pipeline Handoff Registry
// ============================================================================

/// Floating-point element type supported by SME/SME2 lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SmeElemTy {
    F32,
    F64,
}

impl SmeElemTy {
    #[inline]
    pub const fn from_ty(ty: Ty) -> Option<Self> {
        match ty {
            Ty::F32 => Some(Self::F32),
            Ty::F64 => Some(Self::F64),
            _ => None,
        }
    }

    #[inline]
    pub const fn ty(self) -> Ty {
        match self {
            Self::F32 => Ty::F32,
            Self::F64 => Ty::F64,
        }
    }

    #[inline]
    pub const fn sme_elem(self) -> SmeElem {
        match self {
            Self::F32 => SmeElem::S,
            Self::F64 => SmeElem::D,
        }
    }

    #[inline]
    pub const fn elem_bytes(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    #[inline]
    pub const fn lsl_shift(self) -> u8 {
        match self {
            Self::F32 => 2,
            Self::F64 => 3,
        }
    }
}

/// Source of a matrix or vector dimension (`usize` parameter in `x0..=x7`, `min(r0, r1)`, or constant).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DimSrc {
    Reg { reg: u8, signed: bool },
    MinRegs { r0: u8, r1: u8 },
    Const(u64),
}

/// Source of a scalar floating-point operand (`s/d0..=7`, Concorde internal GPR bits, or constant bits).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FpSrc {
    Fpr(u8),
    GprBits(u8),
    ConstBits(u64),
}

/// Return-value ABI location for scalar floating-point reductions (`extern "C"` `s0`/`d0` vs Rust internal `x0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FpRetAbi {
    Fpr0,
    Gpr0,
}

/// Matrix dimension product checked against a slice length register before entering SME GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LenProd {
    MN,
    MK,
    KN,
}

/// Elementwise binary floating-point operation for 512-bit Streaming SVE.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SmeBinOp {
    FAdd,
    FSub,
    FMul,
}

/// High-level dense floating-point kernel recognized from `SsaFn`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SmeKernel {
    /// Row-major dense GEMM: `C[M×N] = (if accum_c { C } else { 0 }) + A[M×K] * B[K×N]`.
    Gemm {
        elem: SmeElemTy,
        accum_c: bool,
        c_reg: u8,
        a_reg: u8,
        b_reg: u8,
        m: DimSrc,
        n: DimSrc,
        k: DimSrc,
        /// Optional `(dim_product, slice_len_gpr)` bounds checks required to prove cold panic blocks unreachable.
        len_guards: [Option<(LenProd, u8)>; 4],
    },
    /// Dense dot product (or L2 norm squared when `a_reg == b_reg`): `init + sum_i a[i] * b[i]`.
    Dot { elem: SmeElemTy, ret_abi: FpRetAbi, a_reg: u8, b_reg: u8, n: DimSrc, init_bits: u64 },
    /// Dense `saxpy`/`daxpy`: `y[i] += alpha * x[i]` (`fused_fma` selects `fmla` vs strict IEEE-754 `fmul + fadd`).
    Saxpy { elem: SmeElemTy, y_reg: u8, x_reg: u8, n: DimSrc, alpha: FpSrc, fused_fma: bool },
    /// Dense horizontal floating-point sum reduction: `init + sum_i a[i]`.
    SumReduce { elem: SmeElemTy, ret_abi: FpRetAbi, a_reg: u8, n: DimSrc, init_bits: u64 },
    /// Dense elementwise binary map: `dst[i] = a[i] op b[i]`.
    VecBin { elem: SmeElemTy, op: SmeBinOp, dst_reg: u8, a_reg: u8, b_reg: u8, n: DimSrc },
}

impl SmeKernel {
    #[inline]
    pub const fn elem(self) -> SmeElemTy {
        match self {
            Self::Gemm { elem, .. }
            | Self::Dot { elem, .. }
            | Self::Saxpy { elem, .. }
            | Self::SumReduce { elem, .. }
            | Self::VecBin { elem, .. } => elem,
        }
    }

    #[inline]
    pub const fn needs_f64_za(self) -> bool {
        matches!(self, Self::Gemm { elem: SmeElemTy::F64, .. })
    }
}

/// Profitability and hardware-gating policy for SME/SME2 dispatch.
#[derive(Clone, Copy, Debug)]
pub struct SmePolicy {
    /// Minimum `M * N * K` multiply-adds before entering SME `ZA` GEMM (below -> NEON/scalar).
    pub min_gemm_ops: u64,
    /// Minimum element count for 512-bit Streaming SVE `f32` loops (below -> NEON/scalar).
    pub min_sve_f32_len: u64,
    /// Minimum element count for 512-bit Streaming SVE `f64` loops (below -> NEON/scalar).
    pub min_sve_f64_len: u64,
    /// When true, verifies host `emit_sme::sme_enabled()` (and `has_apple_sme_f64f64()` for f64 GEMM).
    pub check_host_sme: bool,
    /// Optional address of a `u8` / `AtomicU8` runtime feature flag (`0` => fallback, non-zero => SME).
    pub runtime_flag_ptr: Option<usize>,
    /// Permit non-IEEE-754 parallel reassociation for scalar FP reductions (`Dot` / `SumReduce`).
    /// Disabled by default to preserve strict left-to-right Rust IEEE-754 floating-point semantics.
    pub allow_fp_reassoc: bool,
}

impl Default for SmePolicy {
    fn default() -> Self {
        Self {
            min_gemm_ops: 16 * 16 * 16,
            min_sve_f32_len: 256,
            min_sve_f64_len: 128,
            check_host_sme: true,
            runtime_flag_ptr: None,
            allow_fp_reassoc: false,
        }
    }
}

impl SmePolicy {
    /// Test policy with zero size thresholds so small/odd dimensions exercise SME directly.
    pub const fn force_all_sizes() -> Self {
        Self {
            min_gemm_ops: 0,
            min_sve_f32_len: 0,
            min_sve_f64_len: 0,
            check_host_sme: true,
            runtime_flag_ptr: None,
            allow_fp_reassoc: true,
        }
    }
}

/// Fingerprint tying a pre-NEON detected [`SmeKernel`] to its exact [`SsaFn`] identity and ABI
/// (`params` registers/types + reachable `Ret` registers/types) with zero heap allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FnKey {
    func_id: u32,
    name_hash: u64,
    abi_hash: u64,
}

static RECORDED_COUNT: AtomicUsize = AtomicUsize::new(0);

fn recorded_kernels() -> &'static Mutex<HashMap<FnKey, SmeKernel>> {
    static MAP: OnceLock<Mutex<HashMap<FnKey, SmeKernel>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

#[inline]
fn fnv_mix(mut h: u64, v: u64) -> u64 {
    h ^= v;
    h.wrapping_mul(0x0100_0000_01b3)
}

#[inline]
fn abi_reg_tag(reg: AbiReg) -> u64 {
    match reg {
        AbiReg::Gpr(r) => r as u64,
        AbiReg::GprSext(r) => 0x300 | (r as u64),
        AbiReg::Fpr(r) => 0x100 | (r as u64),
        AbiReg::Stack { off, .. } => 0x200 | ((off as u64) << 16),
    }
}

#[inline]
fn fn_key(f: &SsaFn) -> FnKey {
    let mut nh = 0xcbf2_9ce4_8422_2325u64;
    for &b in f.name.as_bytes() {
        nh = fnv_mix(nh, b as u64);
    }
    let mut ah = fnv_mix(0xcbf2_9ce4_8422_2325u64, f.params.len() as u64);
    for &(reg, ty, _) in &f.params {
        ah = fnv_mix(ah, abi_reg_tag(reg) | ((ty as u64) << 48));
    }
    for b in &f.blocks {
        if let Terminator::Ret(rets) = &b.term {
            ah = fnv_mix(ah, 0x700 | (rets.len() as u64));
            for &(reg, ty, _) in rets {
                ah = fnv_mix(ah, abi_reg_tag(reg) | ((ty as u64) << 48));
            }
            break;
        }
    }
    FnKey { func_id: f.func_id, name_hash: nh, abi_hash: ah }
}

/// O(1) fast pre-filter so non-FP, sret, or single-block functions pay ~0 ns and never contend
/// on `recorded_kernels()` or build dominator trees.
#[inline]
fn fast_fp_loop_candidate(f: &SsaFn) -> bool {
    !f.has_sret && f.blocks.len() >= 2 && f.val_ty.iter().any(|t| matches!(t, Ty::F32 | Ty::F64))
}

/// Records an [`SmeKernel`] detected before 128-bit NEON loop vectorization so the NEON pass can
/// still optimize the fallback body while `emit_a64` wraps it with the SME/SME2 fast path.
pub fn record_pre_neon_kernel(f: &SsaFn) -> Option<SmeKernel> {
    if !emit_sme::sme_enabled() || !fast_fp_loop_candidate(f) {
        return None;
    }
    let k = detect_sme_kernel(f)?;
    if k.needs_f64_za() && !emit_sme::has_apple_sme_f64f64() {
        return None;
    }
    if let Ok(mut map) = recorded_kernels().lock() {
        if map.len() >= 4096 {
            map.clear();
            RECORDED_COUNT.store(0, Ordering::Relaxed);
        }
        if map.insert(fn_key(f), k).is_none() {
            RECORDED_COUNT.fetch_add(1, Ordering::Relaxed);
        }
    }
    Some(k)
}

/// Looks up a previously recorded pre-NEON kernel without consuming it (Stage 5 may compile a
/// function multiple times across `trace_alloc` speculative evaluation and final codegen).
fn lookup_recorded_kernel(f: &SsaFn) -> Option<SmeKernel> {
    if RECORDED_COUNT.load(Ordering::Relaxed) == 0 {
        return None;
    }
    recorded_kernels().lock().ok()?.get(&fn_key(f)).copied()
}

thread_local! {
    static BYPASS_SME: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` with automatic SME wrapping temporarily disabled (for NEON/scalar differential baselines).
pub fn with_sme_bypass<T>(f: impl FnOnce() -> T) -> T {
    let prev = BYPASS_SME.with(|c| c.replace(true));
    let out = f();
    BYPASS_SME.with(|c| c.set(prev));
    out
}

/// Hook for `emit_a64`: if `f` matches an Apple Silicon SME/SME2 kernel (either recorded before
/// NEON vectorization or detected directly on `f`), wraps `fallback` with a runtime-guarded
/// SME/SME2 fast path and returns the dual-path [`NativeFn`].
pub fn try_wrap_sme_fn(f: &SsaFn, fallback: &NativeFn) -> Option<NativeFn> {
    if BYPASS_SME.with(Cell::get) {
        return None;
    }
    try_wrap_sme_fn_with_policy(f, fallback, SmePolicy::default())
}

/// Same as [`try_wrap_sme_fn`], parameterized by [`SmePolicy`] for benchmarking and edge tests.
pub fn try_wrap_sme_fn_with_policy(f: &SsaFn, fallback: &NativeFn, policy: SmePolicy) -> Option<NativeFn> {
    if (policy.check_host_sme && !emit_sme::sme_enabled())
        || fallback.is_byte_code()
        || !fast_fp_loop_candidate(f)
        || !is_sme_safe_fn(f)
    {
        return None;
    }
    let kernel = lookup_recorded_kernel(f).or_else(|| detect_sme_kernel(f))?;
    if policy.check_host_sme && kernel.needs_f64_za() && !emit_sme::has_apple_sme_f64f64() {
        return None;
    }
    // Strict non-FMA `saxpy` (`y[i] += alpha * x[i]` without `MAdd`) is L2-bandwidth-bound and
    // stays faster on 8-way unrolled 128-bit NEON than Streaming SVE `fmul+fadd` in production.
    if matches!(kernel, SmeKernel::Saxpy { fused_fma: false, .. }) && policy.min_sve_f32_len > 0 {
        return None;
    }
    // Preserve strict IEEE-754 left-to-right FP reduction semantics unless reassociation is allowed.
    if matches!(kernel, SmeKernel::Dot { .. } | SmeKernel::SumReduce { .. }) && !policy.allow_fp_reassoc {
        return None;
    }
    emit_sme_wrapped_fn(kernel, fallback, policy)
}

// ============================================================================
// 2. Strict Function Safety & SSA Loop-Nest / Affine Pattern Detection
// ============================================================================

#[inline]
fn is_cold_panic_block(b: &Block) -> bool {
    b.is_cold && matches!(b.term, Terminator::Trap | Terminator::Unreachable)
}

fn reachable_blocks(f: &SsaFn) -> Vec<bool> {
    let mut vis = vec![false; f.blocks.len()];
    if f.blocks.is_empty() {
        return vis;
    }
    let mut stack = vec![BlockId(0)];
    vis[0] = true;
    while let Some(bb) = stack.pop() {
        f.blocks[bb.index()].term.for_each_succ(|s| {
            let si = s.index();
            if si < vis.len() && !vis[si] {
                vis[si] = true;
                stack.push(s);
            }
        });
    }
    vis
}

/// Verifies `f` has zero calls, traps, atomics, stack escapes, globals, or stack params on non-cold paths.
/// Cold panic blocks (`is_cold && Trap|Unreachable`, e.g. Rust slice bounds checks) are allowed here and
/// strictly proven unreachable by verified slice-length guards inside `detect_gemm` / `detect_single_loop_sve`.
pub fn is_sme_safe_fn(f: &SsaFn) -> bool {
    if f.blocks.is_empty() || f.has_sret {
        return false;
    }
    for &(reg, _, _) in &f.params {
        match reg {
            AbiReg::Gpr(r) | AbiReg::Fpr(r) if r < 8 => {}
            _ => return false,
        }
    }
    let reach = reachable_blocks(f);
    for (bi, b) in f.blocks.iter().enumerate() {
        if !reach[bi] || is_cold_panic_block(b) {
            continue;
        }
        for inst in &b.insts {
            if matches!(
                inst,
                Inst::Call(_)
                    | Inst::AtomicLoad { .. }
                    | Inst::AtomicStore { .. }
                    | Inst::AtomicRmw { .. }
                    | Inst::AtomicCas { .. }
                    | Inst::Fence { .. }
                    | Inst::MemCpy { .. }
                    | Inst::SlotCopy { .. }
                    | Inst::SlotLoad { .. }
                    | Inst::SlotStore { .. }
                    | Inst::StackAddr { .. }
                    | Inst::GlobalAddr { .. }
                    | Inst::ParamAddr { .. }
            ) {
                return false;
            }
        }
        match &b.term {
            Terminator::TailCall { .. } | Terminator::Trap | Terminator::Switch { .. } => return false,
            Terminator::Ret(rets) => {
                if rets.len() > 1 {
                    return false;
                }
                if let Some(&(reg, ty, _)) = rets.first() {
                    let ok_fpr = matches!(reg, AbiReg::Fpr(0)) && matches!(ty, Ty::F32 | Ty::F64);
                    let ok_gpr = matches!(reg, AbiReg::Gpr(0)) && matches!(ty, Ty::I64 | Ty::I32);
                    if !ok_fpr && !ok_gpr {
                        return false;
                    }
                }
            }
            _ => {}
        }
    }
    true
}

fn strip_copy(f: &SsaFn, defs: &Defs, mut v: Val) -> Val {
    for _ in 0..16 {
        match defs.inst(f, v) {
            Some(&Inst::Copy { src, .. }) => v = src,
            _ => return v,
        }
    }
    v
}

fn const_u64(f: &SsaFn, defs: &Defs, v: Val) -> Option<u64> {
    match defs.inst(f, strip_copy(f, defs, v)) {
        Some(&Inst::Const { val, .. }) => Some(val),
        _ => None,
    }
}

fn param_gpr(f: &SsaFn, defs: &Defs, mut v: Val) -> Option<u8> {
    for _ in 0..8 {
        v = strip_copy(f, defs, v);
        match defs.inst(f, v) {
            Some(&Inst::Param { reg: AbiReg::Gpr(r), .. }) if r < 8 => return Some(r),
            Some(&Inst::Bitcast { dst_ty: Ty::Ptr | Ty::I64, src, .. }) => v = src,
            _ => return None,
        }
    }
    None
}

fn param_fpr(f: &SsaFn, defs: &Defs, v: Val) -> Option<u8> {
    match defs.inst(f, strip_copy(f, defs, v)) {
        Some(&Inst::Param { reg: AbiReg::Fpr(r), .. }) if r < 8 => Some(r),
        _ => None,
    }
}

fn dim_src(f: &SsaFn, defs: &Defs, v: Val, signed: bool) -> Option<DimSrc> {
    let v = strip_copy(f, defs, v);
    if let Some(k) = const_u64(f, defs, v) {
        if signed && (k as i64) < 0 {
            return None;
        }
        return Some(DimSrc::Const(k));
    }
    if let Some(reg) = param_gpr(f, defs, v) {
        return Some(DimSrc::Reg { reg, signed });
    }
    // Match `a.len().min(b.len())` (`Select { cond: ICmp(ULt/ULe, a, b), tval: a, fval: b }`).
    if !signed
        && let Some(&Inst::Select { ty: Ty::I64, cond, tval, fval, .. }) = defs.inst(f, v)
        && let Some(&Inst::ICmp { ty: Ty::I64, op, lhs, rhs, .. }) = defs.inst(f, strip_copy(f, defs, cond))
    {
        let (tv, fv) = (strip_copy(f, defs, tval), strip_copy(f, defs, fval));
        let (lh, rh) = (strip_copy(f, defs, lhs), strip_copy(f, defs, rhs));
        let is_min = (matches!(op, ICmpOp::ULt | ICmpOp::ULe) && lh == tv && rh == fv)
            || (matches!(op, ICmpOp::UGt | ICmpOp::UGe) && lh == fv && rh == tv);
        if is_min && let (Some(r0), Some(r1)) = (param_gpr(f, defs, tv), param_gpr(f, defs, fv)) {
            return Some(DimSrc::MinRegs { r0, r1 });
        }
    }
    None
}

fn fp_src(f: &SsaFn, defs: &Defs, v: Val) -> Option<FpSrc> {
    let v = strip_copy(f, defs, v);
    if let Some(bits) = const_u64(f, defs, v) {
        return Some(FpSrc::ConstBits(bits));
    }
    if let Some(r) = param_fpr(f, defs, v) {
        return Some(FpSrc::Fpr(r));
    }
    // Concorde internal Rust ABI passes scalar `f32`/`f64` in GPRs (`Param(I64) [-> Trunc(I32)] -> Bitcast(F32|F64)`).
    if let Some(&Inst::Bitcast { dst_ty: Ty::F32 | Ty::F64, src, .. }) = defs.inst(f, v) {
        let mut s = strip_copy(f, defs, src);
        if let Some(&Inst::Trunc { dst_ty: Ty::I32, src: tsrc, .. }) = defs.inst(f, s) {
            s = strip_copy(f, defs, tsrc);
        }
        if let Some(r) = param_gpr(f, defs, s) {
            return Some(FpSrc::GprBits(r));
        }
    }
    None
}

#[derive(Clone, Debug)]
struct CountedLoop {
    header: BlockId,
    preheader: BlockId,
    latch: BlockId,
    exit_bb: BlockId,
    iv: Val,
    bound: Val,
    signed_bound: bool,
}

fn is_iv_inc1(f: &SsaFn, defs: &Defs, iv: Val, next: Val) -> bool {
    let next = strip_copy(f, defs, next);
    match defs.inst(f, next) {
        Some(&Inst::IntBinImm { op: IntBinOp::Add, lhs, imm: 1, .. }) => strip_copy(f, defs, lhs) == iv,
        Some(&Inst::IntBin { op: IntBinOp::Add, lhs, rhs, .. }) => {
            (strip_copy(f, defs, lhs) == iv && const_u64(f, defs, rhs) == Some(1))
                || (strip_copy(f, defs, rhs) == iv && const_u64(f, defs, lhs) == Some(1))
        }
        _ => false,
    }
}

/// Checks if `term` branches to `in_bb` iff `lhs < bound` (or `!= bound`), else `out_bb`.
fn match_bound_branch(
    f: &SsaFn,
    defs: &Defs,
    term: &Terminator,
    target_val: Val,
    in_bb: BlockId,
    out_bb: BlockId,
) -> Option<(Val, bool)> {
    let check_cmp = |op: ICmpOp, lhs: Val, rhs: Val, then_bb: BlockId, else_bb: BlockId| -> Option<(Val, bool)> {
        let (op, lhs, rhs) = if then_bb == in_bb && else_bb == out_bb {
            (op, lhs, rhs)
        } else if then_bb == out_bb && else_bb == in_bb {
            (op.invert(), lhs, rhs)
        } else {
            return None;
        };
        let (l, r) = (strip_copy(f, defs, lhs), strip_copy(f, defs, rhs));
        match op {
            ICmpOp::ULt | ICmpOp::Ne if l == target_val => Some((r, false)),
            ICmpOp::SLt if l == target_val => Some((r, true)),
            ICmpOp::UGt | ICmpOp::Ne if r == target_val => Some((l, false)),
            ICmpOp::SGt if r == target_val => Some((l, true)),
            _ => None,
        }
    };
    match *term {
        Terminator::BrICmp { ty: Ty::I64, op, lhs, rhs, then_bb, else_bb } => check_cmp(op, lhs, rhs, then_bb, else_bb),
        Terminator::BrIf { cond, then_bb, else_bb } => {
            let c = strip_copy(f, defs, cond);
            match defs.inst(f, c) {
                Some(&Inst::ICmp { ty: Ty::I64, op, lhs, rhs, .. }) => check_cmp(op, lhs, rhs, then_bb, else_bb),
                _ => None,
            }
        }
        _ => None,
    }
}

fn match_bound_branch_imm(
    f: &SsaFn,
    defs: &Defs,
    term: &Terminator,
    target_val: Val,
    in_bb: BlockId,
    out_bb: BlockId,
) -> Option<(u64, bool)> {
    let check_imm = |op: ICmpOp, lhs: Val, imm: u64, then_bb: BlockId, else_bb: BlockId| -> Option<(u64, bool)> {
        let op = if then_bb == in_bb && else_bb == out_bb {
            op
        } else if then_bb == out_bb && else_bb == in_bb {
            op.invert()
        } else {
            return None;
        };
        if strip_copy(f, defs, lhs) != target_val {
            return None;
        }
        match op {
            ICmpOp::ULt | ICmpOp::Ne => Some((imm, false)),
            ICmpOp::SLt if (imm as i64) >= 0 => Some((imm, true)),
            _ => None,
        }
    };
    match *term {
        Terminator::BrICmpImm { ty: Ty::I64, op, lhs, imm, then_bb, else_bb } => {
            check_imm(op, lhs, imm, then_bb, else_bb)
        }
        Terminator::BrIf { cond, then_bb, else_bb } => {
            let c = strip_copy(f, defs, cond);
            match defs.inst(f, c) {
                Some(&Inst::ICmpImm { ty: Ty::I64, op, lhs, imm, .. }) => check_imm(op, lhs, imm, then_bb, else_bb),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Matches a canonical counted loop `iv = 0; while iv < bound { ...; iv += 1 }` (pre-tested or guarded do-while).
fn match_counted_loop(
    f: &SsaFn,
    dom: &DomTree,
    forest: &LoopForest,
    preds: &[Vec<BlockId>],
    defs: &Defs,
    loop_id: usize,
) -> Option<(CountedLoop, Option<u64>)> {
    let lp = &forest.loops[loop_id];
    let non_cold_exits: Vec<(BlockId, BlockId)> =
        lp.exits.iter().copied().filter(|&(_, dst)| !is_cold_panic_block(&f.blocks[dst.index()])).collect();
    if lp.latches.len() != 1 || non_cold_exits.len() != 1 {
        return None;
    }
    let header = lp.header;
    let latch = lp.latches[0];
    let (exit_src, exit_bb) = non_cold_exits[0];
    let outside_preds: Vec<BlockId> = preds[header.index()]
        .iter()
        .copied()
        .filter(|&p| dom.rpo_idx[p.index()] != u32::MAX && !forest.contains(loop_id, p))
        .collect();
    if outside_preds.len() != 1 {
        return None;
    }
    let preheader = outside_preds[0];

    for phi in &f.blocks[header.index()].phis {
        if phi.ty != Ty::I64 || phi.args.len() != 2 {
            continue;
        }
        let init_val = phi.args.iter().find(|&&(b, _)| b == preheader).map(|&(_, v)| v)?;
        let next_val = phi.args.iter().find(|&&(b, _)| b == latch).map(|&(_, v)| v)?;
        if const_u64(f, defs, init_val) != Some(0) || !is_iv_inc1(f, defs, phi.dst, next_val) {
            continue;
        }
        // Case 1: Pre-tested header (`exit_src == header`, compares `iv < bound`).
        if exit_src == header {
            let mut body_bb = None;
            f.blocks[header.index()].term.for_each_succ(|s| {
                if s != exit_bb {
                    body_bb = Some(s);
                }
            });
            let body_bb = body_bb?;
            if !forest.contains(loop_id, body_bb) {
                return None;
            }
            if let Some((bound, signed)) =
                match_bound_branch(f, defs, &f.blocks[header.index()].term, phi.dst, body_bb, exit_bb)
            {
                return Some((
                    CountedLoop { header, preheader, latch, exit_bb, iv: phi.dst, bound, signed_bound: signed },
                    None,
                ));
            }
            if let Some((k, signed)) =
                match_bound_branch_imm(f, defs, &f.blocks[header.index()].term, phi.dst, body_bb, exit_bb)
            {
                return Some((
                    CountedLoop {
                        header,
                        preheader,
                        latch,
                        exit_bb,
                        iv: phi.dst,
                        bound: Val::INVALID,
                        signed_bound: signed,
                    },
                    Some(k),
                ));
            }
        }
        // Case 2: Guarded do-while (`exit_src == latch`, compares `iv_next < bound`, dominating guard `0 < bound`).
        if exit_src == latch {
            let next_clean = strip_copy(f, defs, next_val);
            if let Some((bound, signed)) =
                match_bound_branch(f, defs, &f.blocks[latch.index()].term, next_clean, header, exit_bb)
            {
                if preheader_guards_zero(f, dom, preds, defs, preheader, bound, header, exit_bb, signed) {
                    return Some((
                        CountedLoop { header, preheader, latch, exit_bb, iv: phi.dst, bound, signed_bound: signed },
                        None,
                    ));
                }
            }
            if let Some((k, signed)) =
                match_bound_branch_imm(f, defs, &f.blocks[latch.index()].term, next_clean, header, exit_bb)
                && k > 0
            {
                return Some((
                    CountedLoop {
                        header,
                        preheader,
                        latch,
                        exit_bb,
                        iv: phi.dst,
                        bound: Val::INVALID,
                        signed_bound: signed,
                    },
                    Some(k),
                ));
            }
        }
    }
    None
}

/// Checks if `term` branches to `target_bb` only when `bound > 0` (and to `req_else`, if given, otherwise).
fn branch_guards_gt_zero(
    f: &SsaFn,
    defs: &Defs,
    term: &Terminator,
    bound: Val,
    target_bb: BlockId,
    req_else: Option<BlockId>,
    signed: bool,
) -> bool {
    let check = |op: ICmpOp, lhs: Val, imm: u64, then_bb: BlockId, else_bb: BlockId| -> bool {
        if then_bb == else_bb {
            return false;
        }
        let op = if then_bb == target_bb && req_else.is_none_or(|e| else_bb == e) {
            op
        } else if else_bb == target_bb && req_else.is_none_or(|e| then_bb == e) {
            op.invert()
        } else {
            return false;
        };
        if strip_copy(f, defs, lhs) != bound || imm != 0 {
            return false;
        }
        if signed { matches!(op, ICmpOp::SGt) } else { matches!(op, ICmpOp::UGt | ICmpOp::Ne) }
    };
    match *term {
        Terminator::BrICmpImm { ty: Ty::I64, op, lhs, imm, then_bb, else_bb } => check(op, lhs, imm, then_bb, else_bb),
        Terminator::BrICmp { ty: Ty::I64, op, lhs, rhs, then_bb, else_bb } => {
            if const_u64(f, defs, rhs) == Some(0) {
                check(op, lhs, 0, then_bb, else_bb)
            } else if const_u64(f, defs, lhs) == Some(0) {
                check(op.swap(), rhs, 0, then_bb, else_bb)
            } else {
                false
            }
        }
        Terminator::BrIf { cond, then_bb, else_bb } => match defs.inst(f, strip_copy(f, defs, cond)) {
            Some(&Inst::ICmpImm { ty: Ty::I64, op, lhs, imm, .. }) => check(op, lhs, imm, then_bb, else_bb),
            Some(&Inst::ICmp { ty: Ty::I64, op, lhs, rhs, .. }) => {
                if const_u64(f, defs, rhs) == Some(0) {
                    check(op, lhs, 0, then_bb, else_bb)
                } else if const_u64(f, defs, lhs) == Some(0) {
                    check(op.swap(), rhs, 0, then_bb, else_bb)
                } else {
                    false
                }
            }
            _ => false,
        },
        _ => false,
    }
}

/// Checks that `bound > 0` holds on every path entering `header` (either directly via `preheader` /
/// jump-chain to `exit_bb`, or via a dominating exclusive `0 < bound` branch edge such as `bb0 -> bb21`
/// shared across all 3 rotated loops of Rust `for i in 0..n { for k in 0..n { for j in 0..n } }`).
#[allow(clippy::too_many_arguments)]
fn preheader_guards_zero(
    f: &SsaFn,
    dom: &DomTree,
    preds: &[Vec<BlockId>],
    defs: &Defs,
    preheader: BlockId,
    bound: Val,
    header: BlockId,
    exit_bb: BlockId,
    signed: bool,
) -> bool {
    let mut cur = preheader;
    let mut child = header;
    for _ in 0..6 {
        if branch_guards_gt_zero(f, defs, &f.blocks[cur.index()].term, bound, child, Some(exit_bb), signed) {
            return true;
        }
        if !matches!(f.blocks[cur.index()].term, Terminator::Jump(t) if t == child) {
            break;
        }
        let rpreds: Vec<BlockId> =
            preds[cur.index()].iter().copied().filter(|&p| dom.rpo_idx[p.index()] != u32::MAX).collect();
        if rpreds.len() != 1 {
            break;
        }
        child = cur;
        cur = rpreds[0];
    }
    let mut node = header;
    for _ in 0..f.blocks.len() {
        let idom_raw = dom.idom[node.index()];
        if idom_raw == u32::MAX || idom_raw == node.0 {
            break;
        }
        let idom = BlockId(idom_raw);
        let rpreds: Vec<BlockId> =
            preds[node.index()].iter().copied().filter(|&p| dom.rpo_idx[p.index()] != u32::MAX).collect();
        if rpreds.len() == 1
            && rpreds[0] == idom
            && branch_guards_gt_zero(f, defs, &f.blocks[idom.index()].term, bound, node, None, signed)
        {
            return true;
        }
        node = idom;
    }
    false
}

/// Checks whether integer expression `v` equals `row_iv * stride + col_iv` (or `row_iv * const_stride + col_iv`).
fn matches_2d_index(f: &SsaFn, defs: &Defs, v: Val, row_iv: Val, stride: DimSrc, col_iv: Val) -> bool {
    let v = strip_copy(f, defs, v);
    let Some(&Inst::IntBin { op: IntBinOp::Add, lhs, rhs, .. }) = defs.inst(f, v) else {
        return false;
    };
    let (l, r) = (strip_copy(f, defs, lhs), strip_copy(f, defs, rhs));
    (r == col_iv && matches_mul_dim(f, defs, l, row_iv, stride))
        || (l == col_iv && matches_mul_dim(f, defs, r, row_iv, stride))
}

fn matches_mul_dim(f: &SsaFn, defs: &Defs, v: Val, iv: Val, stride: DimSrc) -> bool {
    let v = strip_copy(f, defs, v);
    match stride {
        DimSrc::Const(1) => v == iv,
        DimSrc::Const(k) => match defs.inst(f, v) {
            Some(&Inst::IntBinImm { op: IntBinOp::Mul, lhs, imm, .. }) => strip_copy(f, defs, lhs) == iv && imm == k,
            Some(&Inst::IntBinImm { op: IntBinOp::Shl, lhs, imm, .. }) => {
                strip_copy(f, defs, lhs) == iv && imm < 63 && (1u64 << imm) == k
            }
            Some(&Inst::IntBin { op: IntBinOp::Mul, lhs, rhs, .. }) => {
                (strip_copy(f, defs, lhs) == iv && const_u64(f, defs, rhs) == Some(k))
                    || (strip_copy(f, defs, rhs) == iv && const_u64(f, defs, lhs) == Some(k))
            }
            _ => false,
        },
        DimSrc::Reg { reg, .. } => match defs.inst(f, v) {
            Some(&Inst::IntBin { op: IntBinOp::Mul, lhs, rhs, .. }) => {
                (strip_copy(f, defs, lhs) == iv && param_gpr(f, defs, rhs) == Some(reg))
                    || (strip_copy(f, defs, rhs) == iv && param_gpr(f, defs, lhs) == Some(reg))
            }
            _ => false,
        },
        DimSrc::MinRegs { .. } => false,
    }
}

/// Decomposes a scaled byte offset `idx * esz` into the element index `idx`.
fn unscale_elem_bytes(f: &SsaFn, defs: &Defs, v: Val, elem: SmeElemTy) -> Option<Val> {
    let v = strip_copy(f, defs, v);
    let sh = elem.lsl_shift() as u64;
    let eb = elem.elem_bytes();
    match defs.inst(f, v) {
        Some(&Inst::IntBinImm { op: IntBinOp::Shl, lhs, imm, .. }) if imm == sh => Some(strip_copy(f, defs, lhs)),
        Some(&Inst::IntBinImm { op: IntBinOp::Mul, lhs, imm, .. }) if imm == eb => Some(strip_copy(f, defs, lhs)),
        Some(&Inst::IntBin { op: IntBinOp::Mul, lhs, rhs, .. }) => {
            if const_u64(f, defs, rhs) == Some(eb) {
                Some(strip_copy(f, defs, lhs))
            } else if const_u64(f, defs, lhs) == Some(eb) {
                Some(strip_copy(f, defs, rhs))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Matches a 1D element address `base_reg[iv]` for element type `elem`.
fn match_1d_addr(f: &SsaFn, defs: &Defs, inst: &Inst, iv: Val, elem: SmeElemTy) -> Option<u8> {
    let shift = elem.lsl_shift();
    match *inst {
        Inst::LoadIdx { ty, base, idx, scale, .. } | Inst::StoreIdx { ty, base, idx, scale, .. }
            if ty == elem.ty() && scale == shift && strip_copy(f, defs, idx) == iv =>
        {
            param_gpr(f, defs, base)
        }
        Inst::Load { ty, ptr, off: 0, .. } | Inst::Store { ty, ptr, off: 0, .. } if ty == elem.ty() => {
            match_1d_ptr(f, defs, ptr, iv, elem)
        }
        _ => None,
    }
}

fn match_1d_ptr(f: &SsaFn, defs: &Defs, ptr: Val, iv: Val, elem: SmeElemTy) -> Option<u8> {
    let p = strip_copy(f, defs, ptr);
    match defs.inst(f, p) {
        Some(&Inst::PtrIdx { base, idx, scale, .. }) if scale == elem.lsl_shift() && strip_copy(f, defs, idx) == iv => {
            param_gpr(f, defs, base)
        }
        Some(&Inst::IntBin { op: IntBinOp::Add, lhs, rhs, .. }) => {
            if unscale_elem_bytes(f, defs, rhs, elem) == Some(iv) {
                param_gpr(f, defs, lhs)
            } else if unscale_elem_bytes(f, defs, lhs, elem) == Some(iv) {
                param_gpr(f, defs, rhs)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Matches a 2D row-major address `base_reg[row_iv * stride + col_iv]`.
fn match_2d_addr(
    f: &SsaFn,
    defs: &Defs,
    inst: &Inst,
    row_iv: Val,
    stride: DimSrc,
    col_iv: Val,
    elem: SmeElemTy,
) -> Option<u8> {
    let shift = elem.lsl_shift();
    match *inst {
        Inst::LoadIdx { ty, base, idx, scale, .. } | Inst::StoreIdx { ty, base, idx, scale, .. }
            if ty == elem.ty() && scale == shift =>
        {
            if let Some(reg) = param_gpr(f, defs, base)
                && matches_2d_index(f, defs, idx, row_iv, stride, col_iv)
            {
                return Some(reg);
            }
            if strip_copy(f, defs, idx) == col_iv {
                return match_row_base_ptr(f, defs, base, row_iv, stride, elem);
            }
            None
        }
        Inst::Load { ty, ptr, off: 0, .. } | Inst::Store { ty, ptr, off: 0, .. } if ty == elem.ty() => {
            let p = strip_copy(f, defs, ptr);
            match defs.inst(f, p) {
                Some(&Inst::PtrIdx { base, idx, scale, .. }) if scale == shift => {
                    if let Some(reg) = param_gpr(f, defs, base)
                        && matches_2d_index(f, defs, idx, row_iv, stride, col_iv)
                    {
                        return Some(reg);
                    }
                    if strip_copy(f, defs, idx) == col_iv {
                        return match_row_base_ptr(f, defs, base, row_iv, stride, elem);
                    }
                    None
                }
                Some(&Inst::IntBin { op: IntBinOp::Add, lhs, rhs, .. }) => {
                    if let Some(idx) = unscale_elem_bytes(f, defs, rhs, elem) {
                        if let Some(reg) = param_gpr(f, defs, lhs)
                            && matches_2d_index(f, defs, idx, row_iv, stride, col_iv)
                        {
                            return Some(reg);
                        }
                        if idx == col_iv {
                            return match_row_base_ptr(f, defs, lhs, row_iv, stride, elem);
                        }
                    }
                    if let Some(idx) = unscale_elem_bytes(f, defs, lhs, elem) {
                        if let Some(reg) = param_gpr(f, defs, rhs)
                            && matches_2d_index(f, defs, idx, row_iv, stride, col_iv)
                        {
                            return Some(reg);
                        }
                        if idx == col_iv {
                            return match_row_base_ptr(f, defs, rhs, row_iv, stride, elem);
                        }
                    }
                    None
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn match_row_base_ptr(f: &SsaFn, defs: &Defs, ptr: Val, row_iv: Val, stride: DimSrc, elem: SmeElemTy) -> Option<u8> {
    let p = strip_copy(f, defs, ptr);
    match defs.inst(f, p) {
        Some(&Inst::PtrIdx { base, idx, scale, .. })
            if scale == elem.lsl_shift() && matches_mul_dim(f, defs, idx, row_iv, stride) =>
        {
            param_gpr(f, defs, base)
        }
        Some(&Inst::IntBin { op: IntBinOp::Add, lhs, rhs, .. }) => {
            if let Some(idx) = unscale_elem_bytes(f, defs, rhs, elem)
                && matches_mul_dim(f, defs, idx, row_iv, stride)
            {
                return param_gpr(f, defs, lhs);
            }
            if let Some(idx) = unscale_elem_bytes(f, defs, lhs, elem)
                && matches_mul_dim(f, defs, idx, row_iv, stride)
            {
                return param_gpr(f, defs, rhs);
            }
            None
        }
        _ => None,
    }
}

/// Extracts `(lhs, rhs)` from `acc + lhs * rhs` (either `FAdd(acc, FMul(lhs, rhs))` or `MAdd { is_sub: false }`).
fn match_fma_update(f: &SsaFn, defs: &Defs, val: Val, acc: Val, elem: SmeElemTy) -> Option<(Val, Val)> {
    let v = strip_copy(f, defs, val);
    match defs.inst(f, v) {
        Some(&Inst::MAdd { ty, lhs, rhs, acc: m_acc, is_sub: false, .. })
            if ty == elem.ty() && strip_copy(f, defs, m_acc) == acc =>
        {
            Some((strip_copy(f, defs, lhs), strip_copy(f, defs, rhs)))
        }
        Some(&Inst::FltBin { ty, op: FltBinOp::FAdd, lhs, rhs, .. }) if ty == elem.ty() => {
            let (l, r) = (strip_copy(f, defs, lhs), strip_copy(f, defs, rhs));
            let prod = if l == acc {
                r
            } else if r == acc {
                l
            } else {
                return None;
            };
            match defs.inst(f, prod) {
                Some(&Inst::FltBin { ty: mty, op: FltBinOp::FMul, lhs: ml, rhs: mr, .. }) if mty == elem.ty() => {
                    Some((strip_copy(f, defs, ml), strip_copy(f, defs, mr)))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

fn fn_void_return(f: &SsaFn, dom: &DomTree) -> bool {
    f.blocks.iter().enumerate().all(|(bi, b)| {
        if dom.rpo_idx[bi] == u32::MAX {
            return true;
        }
        match &b.term {
            Terminator::Ret(rets) => rets.is_empty(),
            _ => true,
        }
    })
}

fn fn_single_fp_return(f: &SsaFn, dom: &DomTree, defs: &Defs) -> Option<(SmeElemTy, FpRetAbi, Val)> {
    let mut ret_val = None;
    for (bi, b) in f.blocks.iter().enumerate() {
        if dom.rpo_idx[bi] == u32::MAX {
            continue;
        }
        if let Terminator::Ret(rets) = &b.term {
            if rets.len() != 1 {
                return None;
            }
            let (reg, ty, v) = rets[0];
            let v = strip_copy(f, defs, v);
            let parsed = if reg == AbiReg::Fpr(0) {
                let elem = SmeElemTy::from_ty(ty)?;
                (elem, FpRetAbi::Fpr0, v)
            } else if reg == AbiReg::Gpr(0) && matches!(ty, Ty::I64 | Ty::I32) {
                // Concorde internal Rust ABI returns `f32` via `Bitcast(I32) -> ZExt(I64)`
                // and `f64` via `Bitcast(I64)`.
                let mut inner = v;
                if let Some(&Inst::ZExt { dst_ty: Ty::I64, src_ty: Ty::I32, src, .. }) = defs.inst(f, inner) {
                    inner = strip_copy(f, defs, src);
                }
                match defs.inst(f, inner) {
                    Some(&Inst::Bitcast { dst_ty: Ty::I32, src, .. }) if f.val_ty[src.index()] == Ty::F32 => {
                        (SmeElemTy::F32, FpRetAbi::Gpr0, strip_copy(f, defs, src))
                    }
                    Some(&Inst::Bitcast { dst_ty: Ty::I64, src, .. }) if f.val_ty[src.index()] == Ty::F64 => {
                        (SmeElemTy::F64, FpRetAbi::Gpr0, strip_copy(f, defs, src))
                    }
                    _ => return None,
                }
            } else {
                return None;
            };
            match ret_val {
                None => ret_val = Some(parsed),
                Some(prev) if prev == parsed => {}
                Some(_) => return None,
            }
        }
    }
    ret_val
}

fn collect_all_stores(f: &SsaFn, dom: &DomTree) -> Vec<(BlockId, usize)> {
    let mut out = Vec::new();
    for (bi, b) in f.blocks.iter().enumerate() {
        if dom.rpo_idx[bi] == u32::MAX || is_cold_panic_block(b) {
            continue;
        }
        for (ii, inst) in b.insts.iter().enumerate() {
            if inst.may_write_mem() {
                out.push((BlockId(bi as u32), ii));
            }
        }
    }
    out
}

fn has_any_cold_panic_block(f: &SsaFn, dom: &DomTree) -> bool {
    f.blocks.iter().enumerate().any(|(bi, b)| dom.rpo_idx[bi] != u32::MAX && is_cold_panic_block(b))
}

/// Checks whether `v` equals `(iv + 1) * stride` (slice range upper bound in `&slice[iv*S..(iv+1)*S]`).
fn matches_iv_plus1_mul_dim(f: &SsaFn, defs: &Defs, v: Val, iv: Val, stride: DimSrc) -> bool {
    let v = strip_copy(f, defs, v);
    let check_inc = |x: Val| is_iv_inc1(f, defs, iv, x);
    match stride {
        DimSrc::Const(1) => check_inc(v),
        DimSrc::Const(k) => match defs.inst(f, v) {
            Some(&Inst::IntBinImm { op: IntBinOp::Mul, lhs, imm, .. }) => check_inc(lhs) && imm == k,
            Some(&Inst::IntBinImm { op: IntBinOp::Shl, lhs, imm, .. }) => {
                check_inc(lhs) && imm < 63 && (1u64 << imm) == k
            }
            Some(&Inst::IntBin { op: IntBinOp::Mul, lhs, rhs, .. }) => {
                (check_inc(lhs) && const_u64(f, defs, rhs) == Some(k))
                    || (check_inc(rhs) && const_u64(f, defs, lhs) == Some(k))
            }
            _ => false,
        },
        DimSrc::Reg { reg, .. } => match defs.inst(f, v) {
            Some(&Inst::IntBin { op: IntBinOp::Mul, lhs, rhs, .. }) => {
                (check_inc(lhs) && param_gpr(f, defs, rhs) == Some(reg))
                    || (check_inc(rhs) && param_gpr(f, defs, lhs) == Some(reg))
            }
            _ => false,
        },
        DimSrc::MinRegs { .. } => false,
    }
}

/// Checks whether `v` equals `((iv + 1) * S) - (iv * S)` (length of `&slice[iv*S..(iv+1)*S]`, which equals `S`).
fn matches_slice_row_len(f: &SsaFn, defs: &Defs, v: Val, iv: Val, stride: DimSrc) -> bool {
    let v = strip_copy(f, defs, v);
    match stride {
        DimSrc::Const(k) if const_u64(f, defs, v) == Some(k) => return true,
        DimSrc::Reg { reg, .. } if param_gpr(f, defs, v) == Some(reg) => return true,
        _ => {}
    }
    if let Some(&Inst::IntBin { op: IntBinOp::Sub, lhs, rhs, .. }) = defs.inst(f, v) {
        return matches_iv_plus1_mul_dim(f, defs, lhs, iv, stride) && matches_mul_dim(f, defs, rhs, iv, stride);
    }
    false
}

/// Proves every branch to any cold panic block in a GEMM function is a Rust slice bounds check implied by
/// `(M*N <= len_c, M*K <= len_a, K*N <= len_b)` plus non-overflowing products and loop bounds `i<M, k<K, j<N`.
/// Returns the exact set of `(LenProd, slice_len_gpr)` checks that MUST pass before entering SME.
#[allow(clippy::too_many_arguments)]
fn verify_gemm_cold_bounds(
    f: &SsaFn,
    dom: &DomTree,
    defs: &Defs,
    i_iv: Val,
    j_iv: Val,
    k_iv: Val,
    m: DimSrc,
    n: DimSrc,
    k: DimSrc,
) -> Option<[Option<(LenProd, u8)>; 4]> {
    let mut guards: [Option<(LenProd, u8)>; 4] = [None; 4];
    let mut n_guards = 0usize;
    let mut push_guard = |prod: LenProd, reg: u8| -> bool {
        if guards[..n_guards].contains(&Some((prod, reg))) {
            return true;
        }
        if n_guards >= guards.len() {
            return false;
        }
        guards[n_guards] = Some((prod, reg));
        n_guards += 1;
        true
    };
    let _ = m;
    // Candidate `(row_iv, stride, prod_kind)` triples for row-slice ranges `&mat[row_iv*S..(row_iv+1)*S]`.
    let row_shapes = [(i_iv, n, LenProd::MN), (i_iv, k, LenProd::MK), (k_iv, n, LenProd::KN)];
    let elem_checks = [(k_iv, i_iv, k), (j_iv, i_iv, n), (j_iv, k_iv, n)];

    for (bi, b) in f.blocks.iter().enumerate() {
        if dom.rpo_idx[bi] == u32::MAX || is_cold_panic_block(b) {
            continue;
        }
        let (op, lhs, rhs, ok_when_true) = match b.term {
            Terminator::BrICmp { ty: Ty::I64, op, lhs, rhs, then_bb, else_bb } => {
                let tc = is_cold_panic_block(&f.blocks[then_bb.index()]);
                let ec = is_cold_panic_block(&f.blocks[else_bb.index()]);
                if !tc && !ec {
                    continue;
                }
                if tc && ec {
                    return None;
                }
                (op, strip_copy(f, defs, lhs), strip_copy(f, defs, rhs), ec)
            }
            Terminator::BrIf { cond, then_bb, else_bb } => {
                let tc = is_cold_panic_block(&f.blocks[then_bb.index()]);
                let ec = is_cold_panic_block(&f.blocks[else_bb.index()]);
                if !tc && !ec {
                    continue;
                }
                if tc && ec {
                    return None;
                }
                let Some(&Inst::ICmp { ty: Ty::I64, op, lhs, rhs, .. }) = defs.inst(f, strip_copy(f, defs, cond))
                else {
                    return None;
                };
                (op, strip_copy(f, defs, lhs), strip_copy(f, defs, rhs), ec)
            }
            _ => {
                let mut jumps_cold = false;
                b.term.for_each_succ(|s| {
                    if is_cold_panic_block(&f.blocks[s.index()]) {
                        jumps_cold = true;
                    }
                });
                if jumps_cold {
                    return None;
                }
                continue;
            }
        };
        // Normalize so `norm_op(lhs, rhs)` is the condition that MUST HOLD to AVOID panicking!
        let ok_op = if ok_when_true { op } else { op.invert() };
        let mut proven = false;
        // Pattern 1: Range ordering `iv*S <= (iv+1)*S` (implied by non-overflowing `M*K`/`M*N`/`K*N`).
        if ok_op == ICmpOp::ULe {
            for &(riv, stride, _) in &row_shapes {
                if matches_mul_dim(f, defs, lhs, riv, stride) && matches_iv_plus1_mul_dim(f, defs, rhs, riv, stride) {
                    proven = true;
                    break;
                }
            }
        }
        // Pattern 2: Range upper bound `(iv+1)*S <= slice_len_reg` -> record runtime guard `prod <= slice_len_reg`.
        if !proven
            && ok_op == ICmpOp::ULe
            && let Some(len_reg) = param_gpr(f, defs, rhs)
        {
            for &(riv, stride, prod) in &row_shapes {
                if matches_iv_plus1_mul_dim(f, defs, lhs, riv, stride) {
                    if !push_guard(prod, len_reg) {
                        return None;
                    }
                    proven = true;
                    break;
                }
            }
        }
        // Pattern 3: Element index in row slice `col_iv < slice_row_len`
        // (`ULe(len, col_iv) -> cold` => `ULt(col_iv, len)`).
        if !proven {
            let (idx_v, bound_v) = match ok_op {
                ICmpOp::ULt => (lhs, rhs),
                ICmpOp::UGt => (rhs, lhs),
                _ => (Val::INVALID, Val::INVALID),
            };
            if idx_v.is_valid() {
                for &(civ, riv, stride) in &elem_checks {
                    if idx_v == civ && matches_slice_row_len(f, defs, bound_v, riv, stride) {
                        proven = true;
                        break;
                    }
                }
                // Pattern 4: Direct 2D indexing `row*S + col < slice_len_reg` -> record
                // runtime guard `prod <= slice_len_reg`.
                if !proven && let Some(len_reg) = param_gpr(f, defs, bound_v) {
                    let flat_shapes =
                        [(i_iv, n, j_iv, LenProd::MN), (i_iv, k, k_iv, LenProd::MK), (k_iv, n, j_iv, LenProd::KN)];
                    for &(riv, stride, civ, prod) in &flat_shapes {
                        if matches_2d_index(f, defs, idx_v, riv, stride, civ) {
                            if !push_guard(prod, len_reg) {
                                return None;
                            }
                            proven = true;
                            break;
                        }
                    }
                }
            }
        }
        if !proven {
            return None;
        }
    }
    Some(guards)
}

/// Top-level SSA kernel recognizer: detects dense `f32`/`f64` GEMM (`i-j-k` and `i-k-j`) and
/// 512-bit Streaming SVE (`dot`, `saxpy`/`daxpy`, `sum`, `vec_bin`) loops.
pub fn detect_sme_kernel(f: &SsaFn) -> Option<SmeKernel> {
    if !fast_fp_loop_candidate(f) || !is_sme_safe_fn(f) {
        return None;
    }
    let (dom, preds) = DomTree::compute_with_preds(f);
    let forest = LoopForest::build(f, &dom, &preds);
    if forest.loops.is_empty() {
        return None;
    }
    let defs = Defs::new(f);
    if forest.loops.len() == 3 {
        return detect_gemm(f, &dom, &forest, &preds, &defs);
    }
    if forest.loops.len() == 1 {
        return detect_single_loop_sve(f, &dom, &forest, &preds, &defs);
    }
    None
}

fn resolve_dim(f: &SsaFn, defs: &Defs, cl: &CountedLoop, imm_k: Option<u64>) -> Option<DimSrc> {
    match imm_k {
        Some(k) => Some(DimSrc::Const(k)),
        None => dim_src(f, defs, cl.bound, cl.signed_bound),
    }
}

/// Detects triple-nested row-major `f32`/`f64` GEMM in both `i-j-k` and `i-k-j` loop orders.
fn detect_gemm(
    f: &SsaFn,
    dom: &DomTree,
    forest: &LoopForest,
    preds: &[Vec<BlockId>],
    defs: &Defs,
) -> Option<SmeKernel> {
    if !fn_void_return(f, dom) {
        return None;
    }
    // Must have exactly one memory store in the entire reachable function (the `C[i*N + j]` store).
    let stores = collect_all_stores(f, dom);
    if stores.len() != 1 {
        return None;
    }
    let (st_bb, st_ii) = stores[0];
    let st_inst = &f.blocks[st_bb.index()].insts[st_ii];
    let (st_ty, st_val) = match *st_inst {
        Inst::Store { ty, val, .. } | Inst::StoreIdx { ty, val, .. } => (ty, strip_copy(f, defs, val)),
        _ => return None,
    };
    let elem = SmeElemTy::from_ty(st_ty)?;

    // Identify the exact 3-deep chain: `outer (depth 1) -> mid (depth 2) -> inner (depth 3)`.
    let inner_id = forest.loops.iter().position(|l| l.depth == 3 && l.innermost)?;
    let mid_id = forest.loops[inner_id].parent? as usize;
    let outer_id = forest.loops[mid_id].parent? as usize;
    if forest.loops[outer_id].depth != 1 || forest.loops[mid_id].depth != 2 {
        return None;
    }
    let (cl_outer, k_outer) = match_counted_loop(f, dom, forest, preds, defs, outer_id)?;
    let (cl_mid, k_mid) = match_counted_loop(f, dom, forest, preds, defs, mid_id)?;
    let (cl_inner, k_inner) = match_counted_loop(f, dom, forest, preds, defs, inner_id)?;

    let d_outer = resolve_dim(f, defs, &cl_outer, k_outer)?;
    let d_mid = resolve_dim(f, defs, &cl_mid, k_mid)?;
    let d_inner = resolve_dim(f, defs, &cl_inner, k_inner)?;

    // Order A (`i-j-k`): store is in `mid` (outside `inner`), `inner` reduces `acc += A[i,k] * B[k,j]`.
    if forest.contains(mid_id, st_bb) && !forest.contains(inner_id, st_bb) {
        let (m, n, k) = (d_outer, d_mid, d_inner);
        let c_reg = match_2d_addr(f, defs, st_inst, cl_outer.iv, n, cl_mid.iv, elem)?;
        // Find the inner loop accumulator phi feeding `st_val`.
        let (acc_phi, acc_init, acc_next) = find_inner_acc_phi(f, defs, &cl_inner, st_val, elem)?;
        let accum_c = if const_u64(f, defs, acc_init) == Some(0) {
            false
        } else if let Some(init_inst) = defs.inst(f, acc_init)
            && match_2d_addr(f, defs, init_inst, cl_outer.iv, n, cl_mid.iv, elem) == Some(c_reg)
        {
            true
        } else {
            return None;
        };
        let (p0, p1) = match_fma_update(f, defs, acc_next, acc_phi, elem)?;
        let (i0, i1) = (defs.inst(f, p0)?, defs.inst(f, p1)?);
        let (a_reg, b_reg) = if let (Some(a), Some(b)) = (
            match_2d_addr(f, defs, i0, cl_outer.iv, k, cl_inner.iv, elem),
            match_2d_addr(f, defs, i1, cl_inner.iv, n, cl_mid.iv, elem),
        ) {
            (a, b)
        } else if let (Some(a), Some(b)) = (
            match_2d_addr(f, defs, i1, cl_outer.iv, k, cl_inner.iv, elem),
            match_2d_addr(f, defs, i0, cl_inner.iv, n, cl_mid.iv, elem),
        ) {
            (a, b)
        } else {
            return None;
        };
        let len_guards = verify_gemm_cold_bounds(f, dom, defs, cl_outer.iv, cl_mid.iv, cl_inner.iv, m, n, k)?;
        return Some(SmeKernel::Gemm { elem, accum_c, c_reg, a_reg, b_reg, m, n, k, len_guards });
    }

    // Order B (`i-k-j`): store is in `inner` (`C[i,j] = C[i,j] + A[i,k] * B[k,j]`).
    if forest.contains(inner_id, st_bb) {
        let (m, k, n) = (d_outer, d_mid, d_inner);
        let c_reg = match_2d_addr(f, defs, st_inst, cl_outer.iv, n, cl_inner.iv, elem)?;
        // `st_val` must be `c_old + aik * bkj` where `c_old = Load(C[i, j])`.
        let (c_old, p0, p1) = match_fma_any_acc(f, defs, st_val, elem)?;
        let c_old_inst = defs.inst(f, c_old)?;
        if match_2d_addr(f, defs, c_old_inst, cl_outer.iv, n, cl_inner.iv, elem) != Some(c_reg) {
            return None;
        }
        let (i0, i1) = (defs.inst(f, p0)?, defs.inst(f, p1)?);
        let (a_reg, b_reg) = if let (Some(a), Some(b)) = (
            match_2d_addr(f, defs, i0, cl_outer.iv, k, cl_mid.iv, elem),
            match_2d_addr(f, defs, i1, cl_mid.iv, n, cl_inner.iv, elem),
        ) {
            (a, b)
        } else if let (Some(a), Some(b)) = (
            match_2d_addr(f, defs, i1, cl_outer.iv, k, cl_mid.iv, elem),
            match_2d_addr(f, defs, i0, cl_mid.iv, n, cl_inner.iv, elem),
        ) {
            (a, b)
        } else {
            return None;
        };
        let len_guards = verify_gemm_cold_bounds(f, dom, defs, cl_outer.iv, cl_inner.iv, cl_mid.iv, m, n, k)?;
        return Some(SmeKernel::Gemm { elem, accum_c: true, c_reg, a_reg, b_reg, m, n, k, len_guards });
    }
    None
}

fn match_fma_any_acc(f: &SsaFn, defs: &Defs, val: Val, elem: SmeElemTy) -> Option<(Val, Val, Val)> {
    let v = strip_copy(f, defs, val);
    match defs.inst(f, v) {
        Some(&Inst::MAdd { ty, lhs, rhs, acc, is_sub: false, .. }) if ty == elem.ty() => {
            Some((strip_copy(f, defs, acc), strip_copy(f, defs, lhs), strip_copy(f, defs, rhs)))
        }
        Some(&Inst::FltBin { ty, op: FltBinOp::FAdd, lhs, rhs, .. }) if ty == elem.ty() => {
            let (l, r) = (strip_copy(f, defs, lhs), strip_copy(f, defs, rhs));
            if let Some(&Inst::FltBin { ty: mty, op: FltBinOp::FMul, lhs: ml, rhs: mr, .. }) = defs.inst(f, r)
                && mty == elem.ty()
            {
                return Some((l, strip_copy(f, defs, ml), strip_copy(f, defs, mr)));
            }
            if let Some(&Inst::FltBin { ty: mty, op: FltBinOp::FMul, lhs: ml, rhs: mr, .. }) = defs.inst(f, l)
                && mty == elem.ty()
            {
                return Some((r, strip_copy(f, defs, ml), strip_copy(f, defs, mr)));
            }
            None
        }
        _ => None,
    }
}

/// Finds the loop's FP reduction phi `(phi_dst, init_val, latch_next)` feeding `exit_val`.
fn find_inner_acc_phi(
    f: &SsaFn,
    defs: &Defs,
    cl: &CountedLoop,
    exit_val: Val,
    elem: SmeElemTy,
) -> Option<(Val, Val, Val)> {
    let exit_val = strip_copy(f, defs, exit_val);
    // In a pre-tested loop `exit_val == phi.dst`; in a guarded do-while `exit_val` is an exit phi
    // merging `(preheader -> init, latch -> acc_next)`.
    for phi in &f.blocks[cl.header.index()].phis {
        if phi.ty != elem.ty() || phi.args.len() != 2 {
            continue;
        }
        let init = strip_copy(f, defs, phi.args.iter().find(|&&(b, _)| b == cl.preheader)?.1);
        let next = strip_copy(f, defs, phi.args.iter().find(|&&(b, _)| b == cl.latch)?.1);
        if exit_val == phi.dst {
            return Some((phi.dst, init, next));
        }
        if let Some(ep) = f.blocks[cl.exit_bb.index()].phis.iter().find(|p| p.dst == exit_val)
            && ep.args.len() == 2
        {
            let from_pre = ep.args.iter().find(|&&(b, _)| b == cl.preheader).map(|&(_, v)| strip_copy(f, defs, v));
            let from_lat = ep.args.iter().find(|&&(b, _)| b == cl.latch).map(|&(_, v)| strip_copy(f, defs, v));
            if from_pre == Some(init) && from_lat == Some(next) {
                return Some((phi.dst, init, next));
            }
        }
    }
    None
}

/// Detects single-loop 512-bit Streaming SVE kernels (`Dot`, `SumReduce`, `Saxpy`, `VecBin`).
fn detect_single_loop_sve(
    f: &SsaFn,
    dom: &DomTree,
    forest: &LoopForest,
    preds: &[Vec<BlockId>],
    defs: &Defs,
) -> Option<SmeKernel> {
    if has_any_cold_panic_block(f, dom) {
        return None;
    }
    let (cl, imm_n) = match_counted_loop(f, dom, forest, preds, defs, 0)?;
    let n = resolve_dim(f, defs, &cl, imm_n)?;
    let stores = collect_all_stores(f, dom);

    // Case 1: Pure reductions (`Dot` / `SumReduce`) — zero memory stores, returns scalar FP in `Fpr(0)` or `Gpr(0)`.
    if stores.is_empty() {
        let (elem, ret_abi, ret_val) = fn_single_fp_return(f, dom, defs)?;
        let (acc_phi, acc_init, acc_next) = find_inner_acc_phi(f, defs, &cl, ret_val, elem)?;
        let init_bits = const_u64(f, defs, acc_init)?;
        if let Some((p0, p1)) = match_fma_update(f, defs, acc_next, acc_phi, elem) {
            let a_reg = match_1d_addr(f, defs, defs.inst(f, p0)?, cl.iv, elem)?;
            let b_reg = match_1d_addr(f, defs, defs.inst(f, p1)?, cl.iv, elem)?;
            return Some(SmeKernel::Dot { elem, ret_abi, a_reg, b_reg, n, init_bits });
        }
        if let Some(&Inst::FltBin { ty, op: FltBinOp::FAdd, lhs, rhs, .. }) = defs.inst(f, acc_next)
            && ty == elem.ty()
        {
            let (l, r) = (strip_copy(f, defs, lhs), strip_copy(f, defs, rhs));
            let load_v = if l == acc_phi {
                r
            } else if r == acc_phi {
                l
            } else {
                return None;
            };
            let a_reg = match_1d_addr(f, defs, defs.inst(f, load_v)?, cl.iv, elem)?;
            return Some(SmeKernel::SumReduce { elem, ret_abi, a_reg, n, init_bits });
        }
        return None;
    }

    // Case 2: Single-store map (`Saxpy` / `VecBin`) — exactly one store in the loop, void return.
    if stores.len() != 1 || !fn_void_return(f, dom) {
        return None;
    }
    let (st_bb, st_ii) = stores[0];
    if !forest.contains(0, st_bb) {
        return None;
    }
    let st_inst = &f.blocks[st_bb.index()].insts[st_ii];
    let (st_ty, st_val) = match *st_inst {
        Inst::Store { ty, val, .. } | Inst::StoreIdx { ty, val, .. } => (ty, strip_copy(f, defs, val)),
        _ => return None,
    };
    let elem = SmeElemTy::from_ty(st_ty)?;
    let dst_reg = match_1d_addr(f, defs, st_inst, cl.iv, elem)?;

    // Try `Saxpy`: `y[i] = y[i] + alpha * x[i]` (records whether source used fused `MAdd` vs strict `FMul + FAdd`).
    let fused_fma = matches!(defs.inst(f, st_val), Some(Inst::MAdd { .. }));
    if let Some((acc_v, p0, p1)) = match_fma_any_acc(f, defs, st_val, elem)
        && let Some(acc_inst) = defs.inst(f, acc_v)
        && match_1d_addr(f, defs, acc_inst, cl.iv, elem) == Some(dst_reg)
    {
        if let Some(alpha) = fp_src(f, defs, p0)
            && let Some(x_reg) = defs.inst(f, p1).and_then(|i| match_1d_addr(f, defs, i, cl.iv, elem))
        {
            return Some(SmeKernel::Saxpy { elem, y_reg: dst_reg, x_reg, n, alpha, fused_fma });
        }
        if let Some(alpha) = fp_src(f, defs, p1)
            && let Some(x_reg) = defs.inst(f, p0).and_then(|i| match_1d_addr(f, defs, i, cl.iv, elem))
        {
            return Some(SmeKernel::Saxpy { elem, y_reg: dst_reg, x_reg, n, alpha, fused_fma });
        }
    }

    // Try `VecBin`: `dst[i] = a[i] {+,-,*} b[i]`.
    if let Some(&Inst::FltBin { ty, op, lhs, rhs, .. }) = defs.inst(f, st_val)
        && ty == elem.ty()
    {
        let sme_op = match op {
            FltBinOp::FAdd => SmeBinOp::FAdd,
            FltBinOp::FSub => SmeBinOp::FSub,
            FltBinOp::FMul => SmeBinOp::FMul,
            FltBinOp::FDiv => return None,
        };
        let a_reg = match_1d_addr(f, defs, defs.inst(f, strip_copy(f, defs, lhs))?, cl.iv, elem)?;
        let b_reg = match_1d_addr(f, defs, defs.inst(f, strip_copy(f, defs, rhs))?, cl.iv, elem)?;
        return Some(SmeKernel::VecBin { elem, op: sme_op, dst_reg, a_reg, b_reg, n });
    }
    None
}

// ============================================================================
// 3. Extra ARM64 Scalar Encoders & Runtime-Guarded Dual-Path Wrapper Builder
// ============================================================================

const COND_HI: u8 = 0x8;
const COND_LS: u8 = 0x9;
const COND_NFIRST: u8 = 0x5;

#[inline]
const fn movk_x(rd: u8, imm16: u16, shift16: u8) -> u32 {
    0xF280_0000 | ((shift16 as u32) << 21) | ((imm16 as u32) << 5) | (rd as u32)
}

#[inline]
const fn mul_x(rd: u8, rn: u8, rm: u8) -> u32 {
    enc::madd_x(rd, rn, rm, 31)
}

#[inline]
const fn umulh_x(rd: u8, rn: u8, rm: u8) -> u32 {
    0x9BC0_7C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
const fn adds_x_reg(rd: u8, rn: u8, rm: u8) -> u32 {
    0xAB00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
const fn lsr_x_imm(rd: u8, rn: u8, sh: u8) -> u32 {
    0xD340_FC00 | ((sh as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
const fn ldrb_w_uoff(wt: u8, xn: u8, imm12: u16) -> u32 {
    0x3940_0000 | (((imm12 as u32) & 0xFFF) << 10) | ((xn as u32) << 5) | (wt as u32)
}

#[inline]
const fn cbz_w(wt: u8, delta_words: i32) -> u32 {
    0x3400_0000 | (((delta_words as u32) & 0x7_FFFF) << 5) | (wt as u32)
}

#[inline]
const fn cbnz_x(xt: u8, delta_words: i32) -> u32 {
    0xB500_0000 | (((delta_words as u32) & 0x7_FFFF) << 5) | (xt as u32)
}

#[inline]
const fn tbnz_x_bit63(xt: u8, delta_words: i32) -> u32 {
    0xB7F8_0000 | (((delta_words as u32) & 0x3FFF) << 5) | (xt as u32)
}

#[inline]
const fn fmov_s_reg(sd: u8, sn: u8) -> u32 {
    0x1E20_4000 | ((sn as u32) << 5) | (sd as u32)
}

#[inline]
const fn fadd_s(sd: u8, sn: u8, sm: u8) -> u32 {
    0x1E20_2800 | ((sm as u32) << 16) | ((sn as u32) << 5) | (sd as u32)
}

#[inline]
const fn fadd_d(dd: u8, dn: u8, dm: u8) -> u32 {
    0x1E60_2800 | ((dm as u32) << 16) | ((dn as u32) << 5) | (dd as u32)
}

#[derive(Clone, Copy)]
enum FixupKind {
    Cond19,
    Tbnz14,
}

struct GuardAsm {
    words: Vec<u32>,
    fallback_fixups: Vec<(usize, FixupKind)>,
}

impl GuardAsm {
    fn new(cap: usize) -> Self {
        Self { words: Vec::with_capacity(cap), fallback_fixups: Vec::new() }
    }

    #[inline]
    fn pc(&self) -> usize {
        self.words.len()
    }

    #[inline]
    fn push(&mut self, w: u32) {
        self.words.push(w);
    }

    fn emit_mov_u64(&mut self, rd: u8, val: u64) {
        self.push(enc::movz_x(rd, (val & 0xFFFF) as u16));
        for shift in 1..4u8 {
            let chunk = ((val >> (shift * 16)) & 0xFFFF) as u16;
            if chunk != 0 {
                self.push(movk_x(rd, chunk, shift));
            }
        }
    }

    fn emit_load_dim(&mut self, rd: u8, src: DimSrc) {
        match src {
            DimSrc::Reg { reg, signed } => {
                self.push(enc::mov_x(rd, reg));
                if signed {
                    self.emit_tbnz63_fallback(rd);
                }
            }
            DimSrc::MinRegs { r0, r1 } => {
                self.push(enc::cmp_x_reg(r0, r1));
                self.push(enc::csel_lo_x(rd, r0, r1));
            }
            DimSrc::Const(k) => self.emit_mov_u64(rd, k),
        }
    }

    fn emit_b_cond_fallback(&mut self, cond: u8) {
        self.fallback_fixups.push((self.pc(), FixupKind::Cond19));
        self.push(enc::b_cond(cond, 0));
    }

    fn emit_cbnz_fallback(&mut self, xt: u8) {
        self.fallback_fixups.push((self.pc(), FixupKind::Cond19));
        self.push(cbnz_x(xt, 0));
    }

    fn emit_cbz_w_fallback(&mut self, wt: u8) {
        self.fallback_fixups.push((self.pc(), FixupKind::Cond19));
        self.push(cbz_w(wt, 0));
    }

    fn emit_tbnz63_fallback(&mut self, xt: u8) {
        self.fallback_fixups.push((self.pc(), FixupKind::Tbnz14));
        self.push(tbnz_x_bit63(xt, 0));
    }

    fn emit_runtime_flag_guard(&mut self, flag_ptr: Option<usize>) {
        if let Some(addr) = flag_ptr {
            self.emit_mov_u64(9, addr as u64);
            self.push(ldrb_w_uoff(9, 9, 0));
            self.emit_cbz_w_fallback(9);
        }
    }

    /// Computes `end_reg = base_reg + (count_reg << lsl)` with overflow checks -> fallback.
    /// Clobbers `tmp_reg` (must differ from `base_reg` and `count_reg`).
    fn emit_checked_end(&mut self, end_reg: u8, base_reg: u8, count_reg: u8, lsl: u8, tmp_reg: u8) {
        debug_assert!(tmp_reg != base_reg && tmp_reg != count_reg);
        self.push(lsr_x_imm(tmp_reg, count_reg, 64 - lsl));
        self.emit_cbnz_fallback(tmp_reg);
        self.push(enc::lsl_x_imm(tmp_reg, count_reg, lsl));
        self.push(adds_x_reg(end_reg, base_reg, tmp_reg));
        self.emit_b_cond_fallback(enc::COND_HS); // b.cs (carry set = unsigned pointer wrap)
    }

    /// Branches to fallback if `[a_start, a_end)` overlaps `[b_start, b_end)`.
    /// When `allow_eq` is true, exact `a_start == b_start` is allowed (e.g. in-place `y[i] += a * y[i]`).
    fn emit_disjoint_guard(&mut self, a_start: u8, a_end: u8, b_start: u8, b_end: u8, allow_eq: bool) {
        let mut ok_branches = Vec::with_capacity(2);
        if allow_eq {
            self.push(enc::cmp_x_reg(a_start, b_start));
            ok_branches.push(self.pc());
            self.push(enc::b_cond(enc::COND_EQ, 0));
        }
        // If `a_end <= b_start`, disjoint!
        self.push(enc::cmp_x_reg(a_end, b_start));
        ok_branches.push(self.pc());
        self.push(enc::b_cond(COND_LS, 0));
        // Otherwise require `b_end <= a_start`; if `b_end > a_start`, overlap -> fallback!
        self.push(enc::cmp_x_reg(b_end, a_start));
        self.emit_b_cond_fallback(COND_HI);
        let ok_pc = self.pc();
        for at in ok_branches {
            let delta = (ok_pc as i32) - (at as i32);
            self.words[at] |= ((delta as u32) & 0x7_FFFF) << 5;
        }
    }

    fn patch_b_cond(&mut self, at: usize, target: usize) {
        let delta = (target as i32) - (at as i32);
        self.words[at] |= ((delta as u32) & 0x7_FFFF) << 5;
    }

    fn patch_cbz(&mut self, at: usize, target: usize) {
        let delta = (target as i32) - (at as i32);
        self.words[at] |= ((delta as u32) & 0x7_FFFF) << 5;
    }

    fn finish_with_fallback(mut self, fallback: &NativeFn) -> Option<NativeFn> {
        let fb_pc = self.pc();
        let fb_u32 = u32::try_from(fb_pc).ok()?;
        for (at, kind) in self.fallback_fixups {
            let delta = (fb_pc as i32) - (at as i32);
            match kind {
                FixupKind::Cond19 => self.words[at] |= ((delta as u32) & 0x7_FFFF) << 5,
                FixupKind::Tbnz14 => self.words[at] |= ((delta as u32) & 0x3FFF) << 5,
            }
        }
        let mut relocs = Vec::with_capacity(fallback.relocs.len());
        for &r in &fallback.relocs {
            let shifted = match r {
                NativeReloc::CallFunc { word, func, is_tail } => {
                    NativeReloc::CallFunc { word: word + fb_u32, func, is_tail }
                }
                NativeReloc::CallExt { word, import, is_tail } => {
                    NativeReloc::CallExt { word: word + fb_u32, import, is_tail }
                }
                NativeReloc::FuncAddr { word, func } => NativeReloc::FuncAddr { word: word + fb_u32, func },
                NativeReloc::RodataAddr { word, off } => NativeReloc::RodataAddr { word: word + fb_u32, off },
                NativeReloc::DataAddr { word, off } => NativeReloc::DataAddr { word: word + fb_u32, off },
                NativeReloc::ExtDataGot { word, import } => NativeReloc::ExtDataGot { word: word + fb_u32, import },
                NativeReloc::TlsAddr { word, tlv } => NativeReloc::TlsAddr { word: word + fb_u32, tlv },
                NativeReloc::JumpTable { word, jmptab } => NativeReloc::JumpTable { word: word + fb_u32, jmptab },
                NativeReloc::Arm64TlsLocalExec { word, tlv } => {
                    NativeReloc::Arm64TlsLocalExec { word: word + fb_u32, tlv }
                }
                NativeReloc::Arm64TlsDescGot { word, tlv } => NativeReloc::Arm64TlsDescGot { word: word + fb_u32, tlv },
                _ => return None,
            };
            relocs.push(shifted);
        }
        let call_sites: Vec<NativeCallSite> = fallback
            .call_sites
            .iter()
            .map(|cs| NativeCallSite {
                call_word: cs.call_word + fb_u32,
                lpad_word: cs.lpad_word + fb_u32,
                is_catch: cs.is_catch,
            })
            .collect();
        self.words.extend_from_slice(&fallback.words);
        Some(NativeFn { words: self.words, bytes: Vec::new(), relocs, unwind: fallback.unwind, call_sites })
    }
}

/// Emits a dual-path runtime-guarded SME/SME2 + NEON fallback [`NativeFn`] for `kernel`.
pub fn emit_sme_wrapped_fn(kernel: SmeKernel, fallback: &NativeFn, policy: SmePolicy) -> Option<NativeFn> {
    if fallback.is_byte_code() {
        return None;
    }
    let mut g = GuardAsm::new(224 + fallback.words.len());
    g.emit_runtime_flag_guard(policy.runtime_flag_ptr);

    match kernel {
        SmeKernel::Gemm { elem, accum_c, c_reg, a_reg, b_reg, m, n, k, len_guards } => {
            emit_gemm_wrapped(&mut g, elem, accum_c, c_reg, a_reg, b_reg, m, n, k, len_guards, policy.min_gemm_ops);
        }
        SmeKernel::Dot { elem, ret_abi, a_reg, b_reg, n, init_bits } => {
            let min_n = match elem {
                SmeElemTy::F32 => policy.min_sve_f32_len,
                SmeElemTy::F64 => policy.min_sve_f64_len,
            };
            emit_dot_wrapped(&mut g, elem, ret_abi, a_reg, b_reg, n, init_bits, min_n);
        }
        SmeKernel::Saxpy { elem, y_reg, x_reg, n, alpha, fused_fma } => {
            let min_n = match elem {
                SmeElemTy::F32 => policy.min_sve_f32_len,
                SmeElemTy::F64 => policy.min_sve_f64_len,
            };
            emit_saxpy_wrapped(&mut g, elem, y_reg, x_reg, n, alpha, fused_fma, min_n);
        }
        SmeKernel::SumReduce { elem, ret_abi, a_reg, n, init_bits } => {
            let min_n = match elem {
                SmeElemTy::F32 => policy.min_sve_f32_len,
                SmeElemTy::F64 => policy.min_sve_f64_len,
            };
            emit_sum_reduce_wrapped(&mut g, elem, ret_abi, a_reg, n, init_bits, min_n);
        }
        SmeKernel::VecBin { elem, op, dst_reg, a_reg, b_reg, n } => {
            let min_n = match elem {
                SmeElemTy::F32 => policy.min_sve_f32_len,
                SmeElemTy::F64 => policy.min_sve_f64_len,
            };
            emit_vec_bin_wrapped(&mut g, elem, op, dst_reg, a_reg, b_reg, n, min_n);
        }
    }

    g.finish_with_fallback(fallback)
}

#[allow(clippy::too_many_arguments)]
fn emit_gemm_wrapped(
    g: &mut GuardAsm,
    elem: SmeElemTy,
    accum_c: bool,
    c_reg: u8,
    a_reg: u8,
    b_reg: u8,
    m: DimSrc,
    n: DimSrc,
    k: DimSrc,
    len_guards: [Option<(LenProd, u8)>; 4],
    min_ops: u64,
) {
    // Stage into caller-saved scratch registers without mutating entry args `x0..x7` yet:
    //   x9=C, x10=A, x11=B, x12=M, x13=N, x14=K.
    g.push(enc::mov_x(9, c_reg));
    g.push(enc::mov_x(10, a_reg));
    g.push(enc::mov_x(11, b_reg));
    g.emit_load_dim(12, m);
    g.emit_load_dim(13, n);
    g.emit_load_dim(14, k);

    // Overflow-checked `mn = M * N` (in x15) + verified slice-length guards for `MN`.
    g.push(umulh_x(16, 12, 13));
    g.emit_cbnz_fallback(16);
    g.push(mul_x(15, 12, 13));
    for &(prod, len_reg) in len_guards.iter().flatten() {
        if prod == LenProd::MN {
            g.push(enc::cmp_x_reg(15, len_reg));
            g.emit_b_cond_fallback(COND_HI);
        }
    }

    // Profitability check: `M * N * K >= min_ops`.
    if min_ops > 0 {
        g.push(umulh_x(16, 15, 14));
        g.emit_cbnz_fallback(16);
        g.push(mul_x(16, 15, 14));
        g.emit_mov_u64(17, min_ops);
        g.push(enc::cmp_x_reg(16, 17));
        g.emit_b_cond_fallback(enc::COND_LO);
    }

    // Overflow-checked `c_end = C + (M * N) * elem_bytes` (in x16).
    let lsl = elem.lsl_shift();
    g.emit_checked_end(16, 9, 15, lsl, 17);

    // Overflow-checked `a_end = A + (M * K) * elem_bytes` (in x17) + slice-length guards `MK` & disjoint `C` vs `A`.
    g.push(umulh_x(15, 12, 14));
    g.emit_cbnz_fallback(15);
    g.push(mul_x(15, 12, 14));
    for &(prod, len_reg) in len_guards.iter().flatten() {
        if prod == LenProd::MK {
            g.push(enc::cmp_x_reg(15, len_reg));
            g.emit_b_cond_fallback(COND_HI);
        }
    }
    g.emit_checked_end(17, 10, 15, lsl, 17);
    g.emit_disjoint_guard(9, 16, 10, 17, false);

    // Overflow-checked `b_end = B + (K * N) * elem_bytes` (in x17) + slice-length guards `KN` & disjoint `C` vs `B`.
    g.push(umulh_x(15, 14, 13));
    g.emit_cbnz_fallback(15);
    g.push(mul_x(15, 14, 13));
    for &(prod, len_reg) in len_guards.iter().flatten() {
        if prod == LenProd::KN {
            g.push(enc::cmp_x_reg(15, len_reg));
            g.emit_b_cond_fallback(COND_HI);
        }
    }
    g.emit_checked_end(17, 11, 15, lsl, 17);
    g.emit_disjoint_guard(9, 16, 11, 17, false);

    // All guards passed! Shuffle staged args into canonical `(x0=C, x1=A, x2=B, x3=M, x4=N, x5=K)`
    // and inline the position-independent Apple M4/M5 SME `fmopa` microkernel!
    g.push(enc::mov_x(0, 9));
    g.push(enc::mov_x(1, 10));
    g.push(enc::mov_x(2, 11));
    g.push(enc::mov_x(3, 12));
    g.push(enc::mov_x(4, 13));
    g.push(enc::mov_x(5, 14));
    let kernel_nf = match elem {
        SmeElemTy::F32 => emit_sme::emit_sme_gemm_f32_fn(accum_c),
        SmeElemTy::F64 => emit_sme::emit_sme_gemm_f64_fn(accum_c),
    };
    g.words.extend_from_slice(&kernel_nf.words);
}

#[allow(clippy::too_many_arguments)]
fn emit_dot_wrapped(
    g: &mut GuardAsm,
    elem: SmeElemTy,
    ret_abi: FpRetAbi,
    a_reg: u8,
    b_reg: u8,
    n: DimSrc,
    init_bits: u64,
    min_n: u64,
) {
    g.push(enc::mov_x(9, a_reg));
    g.push(enc::mov_x(10, b_reg));
    g.emit_load_dim(11, n);
    if min_n > 0 {
        g.emit_mov_u64(12, min_n);
        g.push(enc::cmp_x_reg(11, 12));
        g.emit_b_cond_fallback(enc::COND_LO);
    }
    // Canonical `(x0=a, x1=b, x2=n)`.
    g.push(enc::mov_x(0, 9));
    g.push(enc::mov_x(1, 10));
    g.push(enc::mov_x(2, 11));
    if init_bits == 0 && ret_abi == FpRetAbi::Fpr0 {
        let kernel_nf = match elem {
            SmeElemTy::F32 => emit_sme::emit_sme_dot_f32_fn(),
            SmeElemTy::F64 => emit_sme::emit_sme_dot_f64_fn(),
        };
        g.words.extend_from_slice(&kernel_nf.words);
    } else {
        emit_sve_dot_with_init(g, elem, init_bits, ret_abi);
    }
}

/// Emits 4-way unrolled 512-bit Streaming SVE dot product with arbitrary `init_bits` and `FpRetAbi`.
fn emit_sve_dot_with_init(g: &mut GuardAsm, elem: SmeElemTy, init_bits: u64, ret_abi: FpRetAbi) {
    let is_f64 = elem == SmeElemTy::F64;
    let se = elem.sme_elem();
    let lsl = elem.lsl_shift();

    let cbz_n = g.pc();
    g.push(enc::cbz_x(2, 0));

    // Save d8..d15 (64B) before `smstart sm`.
    g.push(enc::sub_x_imm(31, 31, 64));
    g.push(enc::stp_d_sp(8, 9, 0));
    g.push(enc::stp_d_sp(10, 11, 16));
    g.push(enc::stp_d_sp(12, 13, 32));
    g.push(enc::stp_d_sp(14, 15, 48));
    g.push(enc::smstart_sm());

    g.push(enc::ptrue_all(0, se));
    for z in 0..4u8 {
        g.push(enc::mov_z_zero(z, se));
    }
    g.push(if is_f64 { enc::cntd(4) } else { enc::cntw(4) });
    g.push(enc::lsl_x_imm(5, 4, 2));
    g.push(enc::movz_x(3, 0));

    g.push(enc::add_x_reg(6, 3, 5));
    g.push(enc::cmp_x_reg(6, 2));
    let skip_main = g.pc();
    g.push(enc::b_cond(COND_HI, 0));

    let main_loop = g.pc();
    g.push(enc::add_x_lsl(7, 0, 3, lsl));
    g.push(enc::add_x_lsl(8, 1, 3, lsl));
    for u in 0..4u8 {
        let (za, zb) = (4 + u, 8 + u);
        if is_f64 {
            g.push(enc::ld1d_imm(za, 0, 7, u as i8));
            g.push(enc::ld1d_imm(zb, 0, 8, u as i8));
        } else {
            g.push(enc::ld1w_imm(za, 0, 7, u as i8));
            g.push(enc::ld1w_imm(zb, 0, 8, u as i8));
        }
        g.push(enc::fmla(u, se, 0, za, zb));
    }
    g.push(enc::add_x_reg(3, 3, 5));
    g.push(enc::add_x_reg(6, 3, 5));
    g.push(enc::cmp_x_reg(6, 2));
    g.push(enc::b_cond(COND_LS, (main_loop as i32) - (g.pc() as i32)));

    let tail_entry = g.pc();
    g.patch_b_cond(skip_main, tail_entry);
    g.push(enc::fadd(0, se, 0, 1));
    g.push(enc::fadd(2, se, 2, 3));
    g.push(enc::fadd(0, se, 0, 2));

    g.push(enc::whilelo(1, se, 3, 2));
    let skip_tail = g.pc();
    g.push(enc::b_cond(COND_NFIRST, 0));
    let tail_loop = g.pc();
    if is_f64 {
        g.push(enc::ld1d_reg(4, 1, 0, 3));
        g.push(enc::ld1d_reg(5, 1, 1, 3));
    } else {
        g.push(enc::ld1w_reg(4, 1, 0, 3));
        g.push(enc::ld1w_reg(5, 1, 1, 3));
    }
    g.push(enc::fmla(0, se, 1, 4, 5));
    g.push(if is_f64 { enc::incd(3) } else { enc::incw(3) });
    g.push(enc::whilelo(1, se, 3, 2));
    g.push(enc::b_cond(enc::COND_FIRST, (tail_loop as i32) - (g.pc() as i32)));

    let red_pc = g.pc();
    g.patch_b_cond(skip_tail, red_pc);
    g.push(enc::faddv(0, se, 0, 0));
    g.push(if is_f64 { enc::fmov_x_from_d(0, 0) } else { enc::fmov_w_from_s(0, 0) });
    g.push(enc::smstop_sm());
    g.push(enc::ldp_d_sp(8, 9, 0));
    g.push(enc::ldp_d_sp(10, 11, 16));
    g.push(enc::ldp_d_sp(12, 13, 32));
    g.push(enc::ldp_d_sp(14, 15, 48));
    g.push(enc::add_x_imm(31, 31, 64));
    // Add `init_bits` (if non-zero) and return in `s0`/`d0` (`Fpr0`) or `w0`/`x0` (`Gpr0`).
    if init_bits == 0 {
        if ret_abi == FpRetAbi::Fpr0 {
            g.push(if is_f64 { enc::fmov_d_from_x(0, 0) } else { enc::fmov_s_from_w(0, 0) });
        }
    } else {
        g.emit_mov_u64(1, init_bits);
        if is_f64 {
            g.push(enc::fmov_d_from_x(0, 0));
            g.push(enc::fmov_d_from_x(1, 1));
            g.push(fadd_d(0, 1, 0));
            if ret_abi == FpRetAbi::Gpr0 {
                g.push(enc::fmov_x_from_d(0, 0));
            }
        } else {
            g.push(enc::fmov_s_from_w(0, 0));
            g.push(enc::fmov_s_from_w(1, 1));
            g.push(fadd_s(0, 1, 0));
            if ret_abi == FpRetAbi::Gpr0 {
                g.push(enc::fmov_w_from_s(0, 0));
            }
        }
    }
    g.push(enc::ret());

    let zero_ret = g.pc();
    g.patch_cbz(cbz_n, zero_ret);
    g.emit_mov_u64(0, init_bits);
    if ret_abi == FpRetAbi::Fpr0 {
        g.push(if is_f64 { enc::fmov_d_from_x(0, 0) } else { enc::fmov_s_from_w(0, 0) });
    }
    g.push(enc::ret());
}

fn emit_saxpy_wrapped(
    g: &mut GuardAsm,
    elem: SmeElemTy,
    y_reg: u8,
    x_reg: u8,
    n: DimSrc,
    alpha: FpSrc,
    fused_fma: bool,
    min_n: u64,
) {
    let lsl = elem.lsl_shift();
    g.push(enc::mov_x(9, y_reg));
    g.push(enc::mov_x(10, x_reg));
    g.emit_load_dim(11, n);
    if min_n > 0 {
        g.emit_mov_u64(12, min_n);
        g.push(enc::cmp_x_reg(11, 12));
        g.emit_b_cond_fallback(enc::COND_LO);
    }
    // Disjoint or exact-identity (`y == x`) alias check.
    g.emit_checked_end(12, 9, 11, lsl, 14);
    g.emit_checked_end(13, 10, 11, lsl, 14);
    g.emit_disjoint_guard(9, 12, 10, 13, true);

    // Stage GPR-passed `alpha` BEFORE overwriting `x0..x2`!
    let staged_alpha = match alpha {
        FpSrc::GprBits(r) => {
            g.push(enc::mov_x(15, r));
            FpSrc::GprBits(15)
        }
        other => other,
    };
    // Guards passed! Stage `(x0=y, x1=x, x2=n)`.
    g.push(enc::mov_x(0, 9));
    g.push(enc::mov_x(1, 10));
    g.push(enc::mov_x(2, 11));
    if elem == SmeElemTy::F32 && fused_fma {
        match staged_alpha {
            FpSrc::Fpr(r) => {
                if r != 0 {
                    g.push(fmov_s_reg(0, r));
                }
            }
            FpSrc::GprBits(r) => {
                g.push(enc::fmov_s_from_w(0, r));
            }
            FpSrc::ConstBits(bits) => {
                g.emit_mov_u64(9, bits);
                g.push(enc::fmov_s_from_w(0, 9));
            }
        }
        let kernel_nf = emit_sme::emit_sme_saxpy_f32_fn();
        g.words.extend_from_slice(&kernel_nf.words);
    } else {
        emit_sve_axpy(g, elem, staged_alpha, fused_fma);
    }
}

/// Emits 4-way unrolled 512-bit Streaming SVE `saxpy`/`daxpy` (`y[i] += alpha * x[i]`).
/// When `fused_fma == false`, emits separate `fmul` + `fadd` for bit-exact IEEE-754 parity.
/// Expects canonical `x0=y, x1=x, x2=n`.
fn emit_sve_axpy(g: &mut GuardAsm, elem: SmeElemTy, alpha: FpSrc, fused_fma: bool) {
    let is_f64 = elem == SmeElemTy::F64;
    let se = elem.sme_elem();
    let lsl = elem.lsl_shift();

    let cbz_n = g.pc();
    g.push(enc::cbz_x(2, 0));

    match alpha {
        FpSrc::Fpr(r) => g.push(if is_f64 { enc::fmov_x_from_d(9, r) } else { enc::fmov_w_from_s(9, r) }),
        FpSrc::GprBits(r) => g.push(enc::mov_x(9, r)),
        FpSrc::ConstBits(bits) => g.emit_mov_u64(9, bits),
    }
    g.push(enc::sub_x_imm(31, 31, 64));
    g.push(enc::stp_d_sp(8, 9, 0));
    g.push(enc::stp_d_sp(10, 11, 16));
    g.push(enc::stp_d_sp(12, 13, 32));
    g.push(enc::stp_d_sp(14, 15, 48));
    g.push(enc::smstart_sm());

    g.push(enc::ptrue_all(0, se));
    g.push(enc::dup_z_gpr(0, se, 9));
    g.push(if is_f64 { enc::cntd(4) } else { enc::cntw(4) });
    g.push(enc::lsl_x_imm(5, 4, 2));
    g.push(enc::movz_x(3, 0));

    g.push(enc::add_x_reg(6, 3, 5));
    g.push(enc::cmp_x_reg(6, 2));
    let skip_main = g.pc();
    g.push(enc::b_cond(COND_HI, 0));

    let main_loop = g.pc();
    g.push(enc::add_x_lsl(7, 0, 3, lsl));
    g.push(enc::add_x_lsl(8, 1, 3, lsl));
    for u in 0..4u8 {
        let (zy, zx) = (1 + u, 5 + u);
        if is_f64 {
            g.push(enc::ld1d_imm(zy, 0, 7, u as i8));
            g.push(enc::ld1d_imm(zx, 0, 8, u as i8));
        } else {
            g.push(enc::ld1w_imm(zy, 0, 7, u as i8));
            g.push(enc::ld1w_imm(zx, 0, 8, u as i8));
        }
        if fused_fma {
            g.push(enc::fmla(zy, se, 0, zx, 0));
        } else {
            g.push(enc::fmul(zx, se, zx, 0));
            g.push(enc::fadd(zy, se, zy, zx));
        }
        if is_f64 {
            g.push(enc::st1d_imm(zy, 0, 7, u as i8));
        } else {
            g.push(enc::st1w_imm(zy, 0, 7, u as i8));
        }
    }
    g.push(enc::add_x_reg(3, 3, 5));
    g.push(enc::add_x_reg(6, 3, 5));
    g.push(enc::cmp_x_reg(6, 2));
    g.push(enc::b_cond(COND_LS, (main_loop as i32) - (g.pc() as i32)));

    let tail_entry = g.pc();
    g.patch_b_cond(skip_main, tail_entry);
    g.push(enc::whilelo(1, se, 3, 2));
    let skip_tail = g.pc();
    g.push(enc::b_cond(COND_NFIRST, 0));
    let tail_loop = g.pc();
    if is_f64 {
        g.push(enc::ld1d_reg(1, 1, 0, 3));
        g.push(enc::ld1d_reg(2, 1, 1, 3));
    } else {
        g.push(enc::ld1w_reg(1, 1, 0, 3));
        g.push(enc::ld1w_reg(2, 1, 1, 3));
    }
    if fused_fma {
        g.push(enc::fmla(1, se, 1, 2, 0));
    } else {
        g.push(enc::fmul(2, se, 2, 0));
        g.push(enc::fadd(1, se, 1, 2));
    }
    if is_f64 {
        g.push(enc::st1d_reg(1, 1, 0, 3));
        g.push(enc::incd(3));
    } else {
        g.push(enc::st1w_reg(1, 1, 0, 3));
        g.push(enc::incw(3));
    }
    g.push(enc::whilelo(1, se, 3, 2));
    g.push(enc::b_cond(enc::COND_FIRST, (tail_loop as i32) - (g.pc() as i32)));

    let exit_pc = g.pc();
    g.patch_b_cond(skip_tail, exit_pc);
    g.push(enc::smstop_sm());
    g.push(enc::ldp_d_sp(8, 9, 0));
    g.push(enc::ldp_d_sp(10, 11, 16));
    g.push(enc::ldp_d_sp(12, 13, 32));
    g.push(enc::ldp_d_sp(14, 15, 48));
    g.push(enc::add_x_imm(31, 31, 64));
    let ret_pc = g.pc();
    g.patch_cbz(cbz_n, ret_pc);
    g.push(enc::ret());
}

/// Emits 4-way unrolled 512-bit Streaming SVE horizontal sum reduction (`init + sum_i a[i]`).
fn emit_sum_reduce_wrapped(
    g: &mut GuardAsm,
    elem: SmeElemTy,
    ret_abi: FpRetAbi,
    a_reg: u8,
    n: DimSrc,
    init_bits: u64,
    min_n: u64,
) {
    let is_f64 = elem == SmeElemTy::F64;
    let se = elem.sme_elem();
    let lsl = elem.lsl_shift();

    g.push(enc::mov_x(9, a_reg));
    g.emit_load_dim(10, n);
    if min_n > 0 {
        g.emit_mov_u64(11, min_n);
        g.push(enc::cmp_x_reg(10, 11));
        g.emit_b_cond_fallback(enc::COND_LO);
    }
    g.push(enc::mov_x(0, 9));
    g.push(enc::mov_x(1, 10));

    let cbz_n = g.pc();
    g.push(enc::cbz_x(1, 0));

    g.push(enc::sub_x_imm(31, 31, 64));
    g.push(enc::stp_d_sp(8, 9, 0));
    g.push(enc::stp_d_sp(10, 11, 16));
    g.push(enc::stp_d_sp(12, 13, 32));
    g.push(enc::stp_d_sp(14, 15, 48));
    g.push(enc::smstart_sm());

    g.push(enc::ptrue_all(0, se));
    for z in 0..4u8 {
        g.push(enc::mov_z_zero(z, se));
    }
    g.push(if is_f64 { enc::cntd(4) } else { enc::cntw(4) });
    g.push(enc::lsl_x_imm(5, 4, 2));
    g.push(enc::movz_x(3, 0));

    g.push(enc::add_x_reg(6, 3, 5));
    g.push(enc::cmp_x_reg(6, 1));
    let skip_main = g.pc();
    g.push(enc::b_cond(COND_HI, 0));

    let main_loop = g.pc();
    g.push(enc::add_x_lsl(7, 0, 3, lsl));
    for u in 0..4u8 {
        let za = 4 + u;
        if is_f64 {
            g.push(enc::ld1d_imm(za, 0, 7, u as i8));
        } else {
            g.push(enc::ld1w_imm(za, 0, 7, u as i8));
        }
        g.push(enc::fadd(u, se, u, za));
    }
    g.push(enc::add_x_reg(3, 3, 5));
    g.push(enc::add_x_reg(6, 3, 5));
    g.push(enc::cmp_x_reg(6, 1));
    g.push(enc::b_cond(COND_LS, (main_loop as i32) - (g.pc() as i32)));

    let tail_entry = g.pc();
    g.patch_b_cond(skip_main, tail_entry);
    g.push(enc::fadd(0, se, 0, 1));
    g.push(enc::fadd(2, se, 2, 3));
    g.push(enc::fadd(0, se, 0, 2));

    g.push(enc::whilelo(1, se, 3, 1));
    let skip_tail = g.pc();
    g.push(enc::b_cond(COND_NFIRST, 0));
    let tail_loop = g.pc();
    // Predicated zeroing load (`p1/z`) puts +0.0 in inactive lanes so unpredicated `fadd` is exact!
    if is_f64 {
        g.push(enc::ld1d_reg(4, 1, 0, 3));
    } else {
        g.push(enc::ld1w_reg(4, 1, 0, 3));
    }
    g.push(enc::fadd(0, se, 0, 4));
    g.push(if is_f64 { enc::incd(3) } else { enc::incw(3) });
    g.push(enc::whilelo(1, se, 3, 1));
    g.push(enc::b_cond(enc::COND_FIRST, (tail_loop as i32) - (g.pc() as i32)));

    let red_pc = g.pc();
    g.patch_b_cond(skip_tail, red_pc);
    g.push(enc::faddv(0, se, 0, 0));
    g.push(if is_f64 { enc::fmov_x_from_d(0, 0) } else { enc::fmov_w_from_s(0, 0) });
    g.push(enc::smstop_sm());
    g.push(enc::ldp_d_sp(8, 9, 0));
    g.push(enc::ldp_d_sp(10, 11, 16));
    g.push(enc::ldp_d_sp(12, 13, 32));
    g.push(enc::ldp_d_sp(14, 15, 48));
    g.push(enc::add_x_imm(31, 31, 64));
    if init_bits == 0 {
        if ret_abi == FpRetAbi::Fpr0 {
            g.push(if is_f64 { enc::fmov_d_from_x(0, 0) } else { enc::fmov_s_from_w(0, 0) });
        }
    } else {
        g.emit_mov_u64(1, init_bits);
        if is_f64 {
            g.push(enc::fmov_d_from_x(0, 0));
            g.push(enc::fmov_d_from_x(1, 1));
            g.push(fadd_d(0, 1, 0));
            if ret_abi == FpRetAbi::Gpr0 {
                g.push(enc::fmov_x_from_d(0, 0));
            }
        } else {
            g.push(enc::fmov_s_from_w(0, 0));
            g.push(enc::fmov_s_from_w(1, 1));
            g.push(fadd_s(0, 1, 0));
            if ret_abi == FpRetAbi::Gpr0 {
                g.push(enc::fmov_w_from_s(0, 0));
            }
        }
    }
    g.push(enc::ret());

    let zero_ret = g.pc();
    g.patch_cbz(cbz_n, zero_ret);
    g.emit_mov_u64(0, init_bits);
    if ret_abi == FpRetAbi::Fpr0 {
        g.push(if is_f64 { enc::fmov_d_from_x(0, 0) } else { enc::fmov_s_from_w(0, 0) });
    }
    g.push(enc::ret());
}

/// Emits 4-way unrolled 512-bit Streaming SVE elementwise `dst[i] = a[i] op b[i]`.
#[allow(clippy::too_many_arguments)]
fn emit_vec_bin_wrapped(
    g: &mut GuardAsm,
    elem: SmeElemTy,
    op: SmeBinOp,
    dst_reg: u8,
    a_reg: u8,
    b_reg: u8,
    n: DimSrc,
    min_n: u64,
) {
    let is_f64 = elem == SmeElemTy::F64;
    let se = elem.sme_elem();
    let lsl = elem.lsl_shift();

    g.push(enc::mov_x(9, dst_reg));
    g.push(enc::mov_x(10, a_reg));
    g.push(enc::mov_x(11, b_reg));
    g.emit_load_dim(12, n);
    if min_n > 0 {
        g.emit_mov_u64(13, min_n);
        g.push(enc::cmp_x_reg(12, 13));
        g.emit_b_cond_fallback(enc::COND_LO);
    }
    // Check `dst` disjoint (or exact identity) against both `a` and `b`.
    g.emit_checked_end(13, 9, 12, lsl, 15);
    g.emit_checked_end(14, 10, 12, lsl, 15);
    g.emit_disjoint_guard(9, 13, 10, 14, true);
    g.emit_checked_end(14, 11, 12, lsl, 15);
    g.emit_disjoint_guard(9, 13, 11, 14, true);

    // Canonical `(x0=dst, x1=a, x2=b, x3=n)`.
    g.push(enc::mov_x(0, 9));
    g.push(enc::mov_x(1, 10));
    g.push(enc::mov_x(2, 11));
    g.push(enc::mov_x(3, 12));

    let cbz_n = g.pc();
    g.push(enc::cbz_x(3, 0));

    g.push(enc::sub_x_imm(31, 31, 64));
    g.push(enc::stp_d_sp(8, 9, 0));
    g.push(enc::stp_d_sp(10, 11, 16));
    g.push(enc::stp_d_sp(12, 13, 32));
    g.push(enc::stp_d_sp(14, 15, 48));
    g.push(enc::smstart_sm());

    g.push(enc::ptrue_all(0, se));
    g.push(if is_f64 { enc::cntd(5) } else { enc::cntw(5) });
    g.push(enc::lsl_x_imm(6, 5, 2)); // 4 * vl
    g.push(enc::movz_x(4, 0)); // i = 0

    g.push(enc::add_x_reg(7, 4, 6));
    g.push(enc::cmp_x_reg(7, 3));
    let skip_main = g.pc();
    g.push(enc::b_cond(COND_HI, 0));

    let emit_op = |zd: u8, zn: u8, zm: u8| -> u32 {
        match op {
            SmeBinOp::FAdd => enc::fadd(zd, se, zn, zm),
            SmeBinOp::FSub => enc::fsub(zd, se, zn, zm),
            SmeBinOp::FMul => enc::fmul(zd, se, zn, zm),
        }
    };

    let main_loop = g.pc();
    g.push(enc::add_x_lsl(8, 0, 4, lsl));
    g.push(enc::add_x_lsl(9, 1, 4, lsl));
    g.push(enc::add_x_lsl(10, 2, 4, lsl));
    for u in 0..4u8 {
        let (za, zb) = (u, 4 + u);
        if is_f64 {
            g.push(enc::ld1d_imm(za, 0, 9, u as i8));
            g.push(enc::ld1d_imm(zb, 0, 10, u as i8));
            g.push(emit_op(za, za, zb));
            g.push(enc::st1d_imm(za, 0, 8, u as i8));
        } else {
            g.push(enc::ld1w_imm(za, 0, 9, u as i8));
            g.push(enc::ld1w_imm(zb, 0, 10, u as i8));
            g.push(emit_op(za, za, zb));
            g.push(enc::st1w_imm(za, 0, 8, u as i8));
        }
    }
    g.push(enc::add_x_reg(4, 4, 6));
    g.push(enc::add_x_reg(7, 4, 6));
    g.push(enc::cmp_x_reg(7, 3));
    g.push(enc::b_cond(COND_LS, (main_loop as i32) - (g.pc() as i32)));

    let tail_entry = g.pc();
    g.patch_b_cond(skip_main, tail_entry);
    g.push(enc::whilelo(1, se, 4, 3));
    let skip_tail = g.pc();
    g.push(enc::b_cond(COND_NFIRST, 0));
    let tail_loop = g.pc();
    if is_f64 {
        g.push(enc::ld1d_reg(0, 1, 1, 4));
        g.push(enc::ld1d_reg(1, 1, 2, 4));
        g.push(emit_op(0, 0, 1));
        g.push(enc::st1d_reg(0, 1, 0, 4));
    } else {
        g.push(enc::ld1w_reg(0, 1, 1, 4));
        g.push(enc::ld1w_reg(1, 1, 2, 4));
        g.push(emit_op(0, 0, 1));
        g.push(enc::st1w_reg(0, 1, 0, 4));
    }
    g.push(if is_f64 { enc::incd(4) } else { enc::incw(4) });
    g.push(enc::whilelo(1, se, 4, 3));
    g.push(enc::b_cond(enc::COND_FIRST, (tail_loop as i32) - (g.pc() as i32)));

    let exit_pc = g.pc();
    g.patch_b_cond(skip_tail, exit_pc);
    g.push(enc::smstop_sm());
    g.push(enc::ldp_d_sp(8, 9, 0));
    g.push(enc::ldp_d_sp(10, 11, 16));
    g.push(enc::ldp_d_sp(12, 13, 32));
    g.push(enc::ldp_d_sp(14, 15, 48));
    g.push(enc::add_x_imm(31, 31, 64));
    let ret_pc = g.pc();
    g.patch_cbz(cbz_n, ret_pc);
    g.push(enc::ret());
}

// ============================================================================
// 4. Comprehensive Soundness, Hostile Negative & Live Apple M5 Pro Benchmarks
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptConfig;
    use crate::ir::{Block, CallInfo, CallTarget, Phi};

    /// Builds SSA IR for `gemm(a, b, c, m, n, k)` (deliberately non-canonical param order!) in `i-j-k` order.
    fn build_gemm_ijk_ssa(name: &str, ty: Ty, accum_c: bool, with_call: bool) -> SsaFn {
        let mut f = SsaFn::new(0, name.to_string());
        let scale = ty.log2();
        for _ in 0..10 {
            f.blocks.push(Block::empty());
        }
        // bb0: entry, params: x0=a, x1=b, x2=c, x3=m, x4=n, x5=k (permuted order!).
        let pa = f.new_val(Ty::Ptr);
        let pb = f.new_val(Ty::Ptr);
        let pc = f.new_val(Ty::Ptr);
        let pm = f.new_val(Ty::I64);
        let pn = f.new_val(Ty::I64);
        let pk = f.new_val(Ty::I64);
        let zero_i = f.new_val(Ty::I64);
        let zero_f = f.new_val(ty);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, pa),
            (AbiReg::Gpr(1), Ty::Ptr, pb),
            (AbiReg::Gpr(2), Ty::Ptr, pc),
            (AbiReg::Gpr(3), Ty::I64, pm),
            (AbiReg::Gpr(4), Ty::I64, pn),
            (AbiReg::Gpr(5), Ty::I64, pk),
        ];
        f.blocks[0].insts.extend([
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: pc, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: pm, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Param { dst: pn, ty: Ty::I64, reg: AbiReg::Gpr(4) },
            Inst::Param { dst: pk, ty: Ty::I64, reg: AbiReg::Gpr(5) },
            Inst::Const { dst: zero_i, ty: Ty::I64, val: 0 },
            Inst::Const { dst: zero_f, ty, val: 0 },
        ]);
        f.blocks[0].term = Terminator::Jump(BlockId(1));

        // bb1: outer i header
        let vi = f.new_val(Ty::I64);
        let vi_next = f.new_val(Ty::I64);
        f.blocks[1].phis.push(Phi { dst: vi, ty: Ty::I64, args: vec![(BlockId(0), zero_i), (BlockId(8), vi_next)] });
        f.blocks[1].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: vi,
            rhs: pm,
            then_bb: BlockId(2),
            else_bb: BlockId(9),
        };

        // bb2: i body -> j preheader
        let row_a = f.new_val(Ty::I64);
        let row_c = f.new_val(Ty::I64);
        f.blocks[2].insts.extend([
            Inst::IntBin { dst: row_a, ty: Ty::I64, op: crate::ir::IntBinOp::Mul, lhs: vi, rhs: pk },
            Inst::IntBin { dst: row_c, ty: Ty::I64, op: crate::ir::IntBinOp::Mul, lhs: vi, rhs: pn },
        ]);
        f.blocks[2].term = Terminator::Jump(BlockId(3));

        // bb3: middle j header
        let vj = f.new_val(Ty::I64);
        let vj_next = f.new_val(Ty::I64);
        f.blocks[3].phis.push(Phi { dst: vj, ty: Ty::I64, args: vec![(BlockId(2), zero_i), (BlockId(7), vj_next)] });
        f.blocks[3].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: vj,
            rhs: pn,
            then_bb: BlockId(4),
            else_bb: BlockId(8),
        };

        // bb4: j body -> k preheader
        let c_idx = f.new_val(Ty::I64);
        f.blocks[4].insts.push(Inst::IntBin {
            dst: c_idx,
            ty: Ty::I64,
            op: crate::ir::IntBinOp::Add,
            lhs: row_c,
            rhs: vj,
        });
        let init_acc = if accum_c {
            let v = f.new_val(ty);
            f.blocks[4].insts.push(Inst::LoadIdx { dst: v, ty, base: pc, idx: c_idx, scale });
            v
        } else {
            zero_f
        };
        f.blocks[4].term = Terminator::Jump(BlockId(5));

        // bb5: inner k header
        let vk = f.new_val(Ty::I64);
        let vk_next = f.new_val(Ty::I64);
        let acc = f.new_val(ty);
        let acc_next = f.new_val(ty);
        f.blocks[5].phis.push(Phi { dst: vk, ty: Ty::I64, args: vec![(BlockId(4), zero_i), (BlockId(6), vk_next)] });
        f.blocks[5].phis.push(Phi { dst: acc, ty, args: vec![(BlockId(4), init_acc), (BlockId(6), acc_next)] });
        f.blocks[5].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: vk,
            rhs: pk,
            then_bb: BlockId(6),
            else_bb: BlockId(7),
        };

        // bb6: inner k body
        let a_idx = f.new_val(Ty::I64);
        let b_row = f.new_val(Ty::I64);
        let b_idx = f.new_val(Ty::I64);
        let av = f.new_val(ty);
        let bv = f.new_val(ty);
        let prod = f.new_val(ty);
        f.blocks[6].insts.extend([
            Inst::IntBin { dst: a_idx, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: row_a, rhs: vk },
            Inst::LoadIdx { dst: av, ty, base: pa, idx: a_idx, scale },
            Inst::IntBin { dst: b_row, ty: Ty::I64, op: crate::ir::IntBinOp::Mul, lhs: vk, rhs: pn },
            Inst::IntBin { dst: b_idx, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: b_row, rhs: vj },
            Inst::LoadIdx { dst: bv, ty, base: pb, idx: b_idx, scale },
            Inst::FltBin { dst: prod, ty, op: FltBinOp::FMul, lhs: av, rhs: bv },
            Inst::FltBin { dst: acc_next, ty, op: FltBinOp::FAdd, lhs: acc, rhs: prod },
            Inst::IntBinImm { dst: vk_next, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: vk, imm: 1 },
        ]);
        if with_call {
            f.blocks[6].insts.push(Inst::Call(Box::new(CallInfo {
                target: CallTarget::Direct(99),
                args: Vec::new(),
                rets: Vec::new(),
                lpad: None,
                lpad_catch: false,
            })));
        }
        f.blocks[6].term = Terminator::Jump(BlockId(5));

        // bb7: j latch
        f.blocks[7].insts.extend([
            Inst::StoreIdx { ty, base: pc, idx: c_idx, scale, val: acc },
            Inst::IntBinImm { dst: vj_next, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: vj, imm: 1 },
        ]);
        f.blocks[7].term = Terminator::Jump(BlockId(3));

        // bb8: i latch
        f.blocks[8].insts.push(Inst::IntBinImm {
            dst: vi_next,
            ty: Ty::I64,
            op: crate::ir::IntBinOp::Add,
            lhs: vi,
            imm: 1,
        });
        f.blocks[8].term = Terminator::Jump(BlockId(1));

        // bb9: exit
        f.blocks[9].term = Terminator::Ret(Vec::new());
        f.verify().unwrap();
        f
    }

    /// Builds SSA IR for `i-k-j` outer-product GEMM: `C[i,j] += A[i,k] * B[k,j]`.
    fn build_gemm_ikj_ssa(name: &str, ty: Ty) -> SsaFn {
        let mut f = SsaFn::new(1, name.to_string());
        let scale = ty.log2();
        for _ in 0..10 {
            f.blocks.push(Block::empty());
        }
        let pc = f.new_val(Ty::Ptr);
        let pa = f.new_val(Ty::Ptr);
        let pb = f.new_val(Ty::Ptr);
        let pm = f.new_val(Ty::I64);
        let pn = f.new_val(Ty::I64);
        let pk = f.new_val(Ty::I64);
        let zero_i = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, pc),
            (AbiReg::Gpr(1), Ty::Ptr, pa),
            (AbiReg::Gpr(2), Ty::Ptr, pb),
            (AbiReg::Gpr(3), Ty::I64, pm),
            (AbiReg::Gpr(4), Ty::I64, pn),
            (AbiReg::Gpr(5), Ty::I64, pk),
        ];
        f.blocks[0].insts.extend([
            Inst::Param { dst: pc, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: pm, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Param { dst: pn, ty: Ty::I64, reg: AbiReg::Gpr(4) },
            Inst::Param { dst: pk, ty: Ty::I64, reg: AbiReg::Gpr(5) },
            Inst::Const { dst: zero_i, ty: Ty::I64, val: 0 },
        ]);
        f.blocks[0].term = Terminator::Jump(BlockId(1));

        let vi = f.new_val(Ty::I64);
        let vi_next = f.new_val(Ty::I64);
        f.blocks[1].phis.push(Phi { dst: vi, ty: Ty::I64, args: vec![(BlockId(0), zero_i), (BlockId(8), vi_next)] });
        f.blocks[1].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: vi,
            rhs: pm,
            then_bb: BlockId(2),
            else_bb: BlockId(9),
        };

        let row_a = f.new_val(Ty::I64);
        let row_c = f.new_val(Ty::I64);
        f.blocks[2].insts.extend([
            Inst::IntBin { dst: row_a, ty: Ty::I64, op: crate::ir::IntBinOp::Mul, lhs: vi, rhs: pk },
            Inst::IntBin { dst: row_c, ty: Ty::I64, op: crate::ir::IntBinOp::Mul, lhs: vi, rhs: pn },
        ]);
        f.blocks[2].term = Terminator::Jump(BlockId(3));

        let vk = f.new_val(Ty::I64);
        let vk_next = f.new_val(Ty::I64);
        f.blocks[3].phis.push(Phi { dst: vk, ty: Ty::I64, args: vec![(BlockId(2), zero_i), (BlockId(7), vk_next)] });
        f.blocks[3].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: vk,
            rhs: pk,
            then_bb: BlockId(4),
            else_bb: BlockId(8),
        };

        let a_idx = f.new_val(Ty::I64);
        let aik = f.new_val(ty);
        let row_b = f.new_val(Ty::I64);
        f.blocks[4].insts.extend([
            Inst::IntBin { dst: a_idx, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: row_a, rhs: vk },
            Inst::LoadIdx { dst: aik, ty, base: pa, idx: a_idx, scale },
            Inst::IntBin { dst: row_b, ty: Ty::I64, op: crate::ir::IntBinOp::Mul, lhs: vk, rhs: pn },
        ]);
        f.blocks[4].term = Terminator::Jump(BlockId(5));

        let vj = f.new_val(Ty::I64);
        let vj_next = f.new_val(Ty::I64);
        f.blocks[5].phis.push(Phi { dst: vj, ty: Ty::I64, args: vec![(BlockId(4), zero_i), (BlockId(6), vj_next)] });
        f.blocks[5].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: vj,
            rhs: pn,
            then_bb: BlockId(6),
            else_bb: BlockId(7),
        };

        let c_idx = f.new_val(Ty::I64);
        let b_idx = f.new_val(Ty::I64);
        let cold = f.new_val(ty);
        let bkj = f.new_val(ty);
        let cnew = f.new_val(ty);
        f.blocks[6].insts.extend([
            Inst::IntBin { dst: c_idx, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: row_c, rhs: vj },
            Inst::IntBin { dst: b_idx, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: row_b, rhs: vj },
            Inst::LoadIdx { dst: cold, ty, base: pc, idx: c_idx, scale },
            Inst::LoadIdx { dst: bkj, ty, base: pb, idx: b_idx, scale },
            Inst::MAdd { dst: cnew, ty, lhs: aik, rhs: bkj, acc: cold, is_sub: false },
            Inst::StoreIdx { ty, base: pc, idx: c_idx, scale, val: cnew },
            Inst::IntBinImm { dst: vj_next, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: vj, imm: 1 },
        ]);
        f.blocks[6].term = Terminator::Jump(BlockId(5));

        f.blocks[7].insts.push(Inst::IntBinImm {
            dst: vk_next,
            ty: Ty::I64,
            op: crate::ir::IntBinOp::Add,
            lhs: vk,
            imm: 1,
        });
        f.blocks[7].term = Terminator::Jump(BlockId(3));

        f.blocks[8].insts.push(Inst::IntBinImm {
            dst: vi_next,
            ty: Ty::I64,
            op: crate::ir::IntBinOp::Add,
            lhs: vi,
            imm: 1,
        });
        f.blocks[8].term = Terminator::Jump(BlockId(1));
        f.blocks[9].term = Terminator::Ret(Vec::new());
        f.verify().unwrap();
        f
    }

    fn build_dot_ssa(name: &str, ty: Ty, init_bits: u64, signed_cmp: bool) -> SsaFn {
        let mut f = SsaFn::new(2, name.to_string());
        let scale = ty.log2();
        for _ in 0..4 {
            f.blocks.push(Block::empty());
        }
        // Permuted params: (x0=n, x1=a, x2=b).
        let pn = f.new_val(Ty::I64);
        let pa = f.new_val(Ty::Ptr);
        let pb = f.new_val(Ty::Ptr);
        let z = f.new_val(Ty::I64);
        let init = f.new_val(ty);
        f.params = vec![(AbiReg::Gpr(0), Ty::I64, pn), (AbiReg::Gpr(1), Ty::Ptr, pa), (AbiReg::Gpr(2), Ty::Ptr, pb)];
        f.blocks[0].insts.extend([
            Inst::Param { dst: pn, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            Inst::Const { dst: init, ty, val: init_bits },
        ]);
        f.blocks[0].term = Terminator::Jump(BlockId(1));

        let vi = f.new_val(Ty::I64);
        let vi_next = f.new_val(Ty::I64);
        let acc = f.new_val(ty);
        let acc_next = f.new_val(ty);
        f.blocks[1].phis.push(Phi { dst: vi, ty: Ty::I64, args: vec![(BlockId(0), z), (BlockId(2), vi_next)] });
        f.blocks[1].phis.push(Phi { dst: acc, ty, args: vec![(BlockId(0), init), (BlockId(2), acc_next)] });
        f.blocks[1].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: if signed_cmp { ICmpOp::SLt } else { ICmpOp::ULt },
            lhs: vi,
            rhs: pn,
            then_bb: BlockId(2),
            else_bb: BlockId(3),
        };

        let av = f.new_val(ty);
        let bv = f.new_val(ty);
        let prod = f.new_val(ty);
        f.blocks[2].insts.extend([
            Inst::LoadIdx { dst: av, ty, base: pa, idx: vi, scale },
            Inst::LoadIdx { dst: bv, ty, base: pb, idx: vi, scale },
            Inst::FltBin { dst: prod, ty, op: FltBinOp::FMul, lhs: av, rhs: bv },
            Inst::FltBin { dst: acc_next, ty, op: FltBinOp::FAdd, lhs: acc, rhs: prod },
            Inst::IntBinImm { dst: vi_next, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: vi, imm: 1 },
        ]);
        f.blocks[2].term = Terminator::Jump(BlockId(1));
        f.blocks[3].term = Terminator::Ret(vec![(AbiReg::Fpr(0), ty, acc)]);
        f.verify().unwrap();
        f
    }

    fn build_saxpy_ssa(name: &str, ty: Ty) -> SsaFn {
        let mut f = SsaFn::new(3, name.to_string());
        let scale = ty.log2();
        for _ in 0..4 {
            f.blocks.push(Block::empty());
        }
        let py = f.new_val(Ty::Ptr);
        let px = f.new_val(Ty::Ptr);
        let pn = f.new_val(Ty::I64);
        let alpha = f.new_val(ty);
        let z = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, py),
            (AbiReg::Gpr(1), Ty::Ptr, px),
            (AbiReg::Gpr(2), Ty::I64, pn),
            (AbiReg::Fpr(0), ty, alpha),
        ];
        f.blocks[0].insts.extend([
            Inst::Param { dst: py, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: px, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: pn, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: alpha, ty, reg: AbiReg::Fpr(0) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        ]);
        f.blocks[0].term = Terminator::Jump(BlockId(1));

        let vi = f.new_val(Ty::I64);
        let vi_next = f.new_val(Ty::I64);
        f.blocks[1].phis.push(Phi { dst: vi, ty: Ty::I64, args: vec![(BlockId(0), z), (BlockId(2), vi_next)] });
        f.blocks[1].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: vi,
            rhs: pn,
            then_bb: BlockId(2),
            else_bb: BlockId(3),
        };

        let yv = f.new_val(ty);
        let xv = f.new_val(ty);
        let prod = f.new_val(ty);
        let res = f.new_val(ty);
        f.blocks[2].insts.extend([
            Inst::LoadIdx { dst: yv, ty, base: py, idx: vi, scale },
            Inst::LoadIdx { dst: xv, ty, base: px, idx: vi, scale },
            Inst::FltBin { dst: prod, ty, op: FltBinOp::FMul, lhs: alpha, rhs: xv },
            Inst::FltBin { dst: res, ty, op: FltBinOp::FAdd, lhs: yv, rhs: prod },
            Inst::StoreIdx { ty, base: py, idx: vi, scale, val: res },
            Inst::IntBinImm { dst: vi_next, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: vi, imm: 1 },
        ]);
        f.blocks[2].term = Terminator::Jump(BlockId(1));
        f.blocks[3].term = Terminator::Ret(Vec::new());
        f.verify().unwrap();
        f
    }

    fn build_sum_ssa(name: &str, ty: Ty, init_bits: u64) -> SsaFn {
        let mut f = SsaFn::new(4, name.to_string());
        let scale = ty.log2();
        for _ in 0..4 {
            f.blocks.push(Block::empty());
        }
        let pa = f.new_val(Ty::Ptr);
        let pn = f.new_val(Ty::I64);
        let z = f.new_val(Ty::I64);
        let init = f.new_val(ty);
        f.params = vec![(AbiReg::Gpr(0), Ty::Ptr, pa), (AbiReg::Gpr(1), Ty::I64, pn)];
        f.blocks[0].insts.extend([
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pn, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            Inst::Const { dst: init, ty, val: init_bits },
        ]);
        f.blocks[0].term = Terminator::Jump(BlockId(1));

        let vi = f.new_val(Ty::I64);
        let vi_next = f.new_val(Ty::I64);
        let acc = f.new_val(ty);
        let acc_next = f.new_val(ty);
        f.blocks[1].phis.push(Phi { dst: vi, ty: Ty::I64, args: vec![(BlockId(0), z), (BlockId(2), vi_next)] });
        f.blocks[1].phis.push(Phi { dst: acc, ty, args: vec![(BlockId(0), init), (BlockId(2), acc_next)] });
        f.blocks[1].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: vi,
            rhs: pn,
            then_bb: BlockId(2),
            else_bb: BlockId(3),
        };

        let av = f.new_val(ty);
        f.blocks[2].insts.extend([
            Inst::LoadIdx { dst: av, ty, base: pa, idx: vi, scale },
            Inst::FltBin { dst: acc_next, ty, op: FltBinOp::FAdd, lhs: acc, rhs: av },
            Inst::IntBinImm { dst: vi_next, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: vi, imm: 1 },
        ]);
        f.blocks[2].term = Terminator::Jump(BlockId(1));
        f.blocks[3].term = Terminator::Ret(vec![(AbiReg::Fpr(0), ty, acc)]);
        f.verify().unwrap();
        f
    }

    fn build_vec_bin_ssa(name: &str, ty: Ty, op: FltBinOp) -> SsaFn {
        let mut f = SsaFn::new(5, name.to_string());
        let scale = ty.log2();
        for _ in 0..4 {
            f.blocks.push(Block::empty());
        }
        let pd = f.new_val(Ty::Ptr);
        let pa = f.new_val(Ty::Ptr);
        let pb = f.new_val(Ty::Ptr);
        let pn = f.new_val(Ty::I64);
        let z = f.new_val(Ty::I64);
        f.params = vec![
            (AbiReg::Gpr(0), Ty::Ptr, pd),
            (AbiReg::Gpr(1), Ty::Ptr, pa),
            (AbiReg::Gpr(2), Ty::Ptr, pb),
            (AbiReg::Gpr(3), Ty::I64, pn),
        ];
        f.blocks[0].insts.extend([
            Inst::Param { dst: pd, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: pa, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: pb, ty: Ty::Ptr, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: pn, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
        ]);
        f.blocks[0].term = Terminator::Jump(BlockId(1));

        let vi = f.new_val(Ty::I64);
        let vi_next = f.new_val(Ty::I64);
        f.blocks[1].phis.push(Phi { dst: vi, ty: Ty::I64, args: vec![(BlockId(0), z), (BlockId(2), vi_next)] });
        f.blocks[1].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: vi,
            rhs: pn,
            then_bb: BlockId(2),
            else_bb: BlockId(3),
        };

        let av = f.new_val(ty);
        let bv = f.new_val(ty);
        let res = f.new_val(ty);
        f.blocks[2].insts.extend([
            Inst::LoadIdx { dst: av, ty, base: pa, idx: vi, scale },
            Inst::LoadIdx { dst: bv, ty, base: pb, idx: vi, scale },
            Inst::FltBin { dst: res, ty, op, lhs: av, rhs: bv },
            Inst::StoreIdx { ty, base: pd, idx: vi, scale, val: res },
            Inst::IntBinImm { dst: vi_next, ty: Ty::I64, op: crate::ir::IntBinOp::Add, lhs: vi, imm: 1 },
        ]);
        f.blocks[2].term = Terminator::Jump(BlockId(1));
        f.blocks[3].term = Terminator::Ret(Vec::new());
        f.verify().unwrap();
        f
    }

    #[test]
    fn sme_detection_and_hostile_negative_rejections() {
        let g32 = build_gemm_ijk_ssa("gemm32", Ty::F32, false, false);
        assert_eq!(
            detect_sme_kernel(&g32),
            Some(SmeKernel::Gemm {
                elem: SmeElemTy::F32,
                accum_c: false,
                c_reg: 2,
                a_reg: 0,
                b_reg: 1,
                m: DimSrc::Reg { reg: 3, signed: false },
                n: DimSrc::Reg { reg: 4, signed: false },
                k: DimSrc::Reg { reg: 5, signed: false },
                len_guards: [None; 4],
            })
        );

        let g64_ikj = build_gemm_ikj_ssa("gemm64_ikj", Ty::F64);
        assert_eq!(
            detect_sme_kernel(&g64_ikj),
            Some(SmeKernel::Gemm {
                elem: SmeElemTy::F64,
                accum_c: true,
                c_reg: 0,
                a_reg: 1,
                b_reg: 2,
                m: DimSrc::Reg { reg: 3, signed: false },
                n: DimSrc::Reg { reg: 4, signed: false },
                k: DimSrc::Reg { reg: 5, signed: false },
                len_guards: [None; 4],
            })
        );

        // Hostile negative 1: Call inside streaming loop MUST be rejected!
        let g_call = build_gemm_ijk_ssa("gemm_call", Ty::F32, false, true);
        assert!(!is_sme_safe_fn(&g_call));
        assert_eq!(detect_sme_kernel(&g_call), None);

        // Hostile negative 2: FDiv is not supported in VecBin.
        let v_div = build_vec_bin_ssa("vdiv", Ty::F32, FltBinOp::FDiv);
        assert_eq!(detect_sme_kernel(&v_div), None);

        // Positive detections for Streaming SVE kernels.
        assert!(matches!(detect_sme_kernel(&build_dot_ssa("dot32", Ty::F32, 0, true)), Some(SmeKernel::Dot { .. })));
        assert!(matches!(detect_sme_kernel(&build_saxpy_ssa("daxpy", Ty::F64)), Some(SmeKernel::Saxpy { .. })));
        assert!(matches!(detect_sme_kernel(&build_sum_ssa("sum64", Ty::F64, 0)), Some(SmeKernel::SumReduce { .. })));
        assert!(matches!(
            detect_sme_kernel(&build_vec_bin_ssa("vadd32", Ty::F32, FltBinOp::FAdd)),
            Some(SmeKernel::VecBin { op: SmeBinOp::FAdd, .. })
        ));
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn live_m5_sme_auto_lowering_soundness_aliasing_and_benchmarks() {
        use crate::emit_a64::tests::load_native_jit;
        use concorde_codegen::patch::sym_hash;
        use std::sync::atomic::{AtomicU8, Ordering};

        if !emit_sme::has_apple_sme() {
            return;
        }
        let runtime_flag = AtomicU8::new(1);
        let pol = SmePolicy {
            runtime_flag_ptr: Some((&runtime_flag as *const AtomicU8) as usize),
            ..SmePolicy::force_all_sizes()
        };

        // Compile pure NEON/scalar baselines via `with_sme_bypass`, verify end-to-end `emit_a64::compile_fn`
        // automatically emits SME `smstart` + `fmopa`, and wrap custom-policy variants for edge/alias tests.
        let g32_ssa = build_gemm_ijk_ssa("_sme_auto_gemm32", Ty::F32, false, false);
        let g32_e2e = crate::emit_a64::compile_fn(&g32_ssa).unwrap();
        assert!(
            g32_e2e.words.contains(&enc::smstart()) && g32_e2e.words.iter().any(|&w| (w & 0xFFE0_0000) == 0x8080_0000),
            "end-to-end emit_a64::compile_fn must auto-lower f32 GEMM to SME smstart + fmopa!"
        );
        let g32_neon = with_sme_bypass(|| crate::emit_a64::compile_fn(&g32_ssa).unwrap());
        assert!(!g32_neon.words.contains(&enc::smstart()), "baseline must not contain smstart");
        let g32_sme = try_wrap_sme_fn_with_policy(&g32_ssa, &g32_neon, pol).expect("wrap gemm32");

        let g64_ssa = build_gemm_ikj_ssa("_sme_auto_gemm64_ikj", Ty::F64);
        let g64_neon = with_sme_bypass(|| crate::emit_a64::compile_fn(&g64_ssa).unwrap());
        let g64_sme = try_wrap_sme_fn_with_policy(&g64_ssa, &g64_neon, pol).expect("wrap gemm64_ikj");

        // Also test full NEON-vectorized fallback + pre-NEON recorded SME kernel for dot, saxpy, sum, vec_bin!
        let mut dot32_ssa = build_dot_ssa("_sme_auto_dot32", Ty::F32, (-0.0f32).to_bits() as u64, true);
        let mut dot32_neon_ssa = dot32_ssa.clone();
        assert!(record_pre_neon_kernel(&dot32_ssa).is_some());
        let cfg = OptConfig::for_mode(3);
        let _ = crate::vectorize::run(&mut dot32_ssa, &cfg);
        let _ = crate::vectorize::run(&mut dot32_neon_ssa, &cfg);
        let dot32_neon = with_sme_bypass(|| crate::emit_a64::compile_fn(&dot32_neon_ssa).unwrap());
        let dot32_sme = try_wrap_sme_fn_with_policy(&dot32_ssa, &dot32_neon, pol).expect("wrap dot32");

        let mut saxpy32_ssa = build_saxpy_ssa("_sme_auto_saxpy32", Ty::F32);
        let mut saxpy32_neon_ssa = saxpy32_ssa.clone();
        let _ = crate::vectorize::run(&mut saxpy32_neon_ssa, &cfg);
        let saxpy32_neon = with_sme_bypass(|| crate::emit_a64::compile_fn(&saxpy32_neon_ssa).unwrap());
        let saxpy32_sme = try_wrap_sme_fn_with_policy(&saxpy32_ssa, &saxpy32_neon, pol).expect("wrap saxpy32");

        let daxpy64_ssa = build_saxpy_ssa("_sme_auto_daxpy64", Ty::F64);
        let daxpy64_neon = with_sme_bypass(|| crate::emit_a64::compile_fn(&daxpy64_ssa).unwrap());
        let daxpy64_sme = try_wrap_sme_fn_with_policy(&daxpy64_ssa, &daxpy64_neon, pol).expect("wrap daxpy64");

        let sum32_ssa = build_sum_ssa("_sme_auto_sum32", Ty::F32, 3.5f32.to_bits() as u64);
        let sum32_neon = with_sme_bypass(|| crate::emit_a64::compile_fn(&sum32_ssa).unwrap());
        let sum32_sme = try_wrap_sme_fn_with_policy(&sum32_ssa, &sum32_neon, pol).expect("wrap sum32");

        let vadd32_ssa = build_vec_bin_ssa("_sme_auto_vadd32", Ty::F32, FltBinOp::FAdd);
        let vadd32_neon = with_sme_bypass(|| crate::emit_a64::compile_fn(&vadd32_ssa).unwrap());
        let vadd32_sme = try_wrap_sme_fn_with_policy(&vadd32_ssa, &vadd32_neon, pol).expect("wrap vadd32");

        // Keep unused `mut` clean.
        let _ = &mut saxpy32_ssa;

        let jit = load_native_jit(vec![
            ("_sme_auto_gemm32", g32_sme),
            ("_neon_gemm32", g32_neon),
            ("_sme_auto_gemm64_ikj", g64_sme),
            ("_sme_auto_dot32", dot32_sme),
            ("_neon_dot32", dot32_neon),
            ("_sme_auto_saxpy32", saxpy32_sme),
            ("_neon_saxpy32", saxpy32_neon),
            ("_sme_auto_daxpy64", daxpy64_sme),
            ("_sme_auto_sum32", sum32_sme),
            ("_sme_auto_vadd32", vadd32_sme),
        ]);

        let f_gemm32: extern "C" fn(*const f32, *const f32, *mut f32, usize, usize, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_sme_auto_gemm32")).unwrap() as usize) };
        let f_gemm32_neon: extern "C" fn(*const f32, *const f32, *mut f32, usize, usize, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_neon_gemm32")).unwrap() as usize) };
        let f_gemm64_ikj: extern "C" fn(*mut f64, *const f64, *const f64, usize, usize, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_sme_auto_gemm64_ikj")).unwrap() as usize) };
        let f_dot32: extern "C" fn(isize, *const f32, *const f32) -> f32 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_sme_auto_dot32")).unwrap() as usize) };
        let f_dot32_neon: extern "C" fn(isize, *const f32, *const f32) -> f32 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_neon_dot32")).unwrap() as usize) };
        let f_saxpy32: extern "C" fn(*mut f32, *const f32, usize, f32) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_sme_auto_saxpy32")).unwrap() as usize) };
        let f_saxpy32_neon: extern "C" fn(*mut f32, *const f32, usize, f32) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_neon_saxpy32")).unwrap() as usize) };
        let f_daxpy64: extern "C" fn(*mut f64, *const f64, usize, f64) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_sme_auto_daxpy64")).unwrap() as usize) };
        let f_sum32: extern "C" fn(*const f32, usize) -> f32 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_sme_auto_sum32")).unwrap() as usize) };
        let f_vadd32: extern "C" fn(*mut f32, *const f32, *const f32, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_sme_auto_vadd32")).unwrap() as usize) };

        // 1. Differential GEMM (permuted params + i-k-j) across edge & odd shapes.
        for &(m, n, k) in &[(0, 0, 0), (1, 1, 1), (3, 5, 7), (15, 17, 19), (16, 16, 16), (33, 17, 31)] {
            let a: Vec<f32> = (0..m * k).map(|i| ((i * 7 + 1) % 19) as f32 * 0.25 - 2.0).collect();
            let b: Vec<f32> = (0..k * n).map(|i| ((i * 11 + 3) % 23) as f32 * 0.25 - 2.5).collect();
            let mut c_sme = vec![7.0f32; m * n];
            let mut c_ref = vec![7.0f32; m * n];
            f_gemm32(a.as_ptr(), b.as_ptr(), c_sme.as_mut_ptr(), m, n, k);
            f_gemm32_neon(a.as_ptr(), b.as_ptr(), c_ref.as_mut_ptr(), m, n, k);
            for i in 0..m * n {
                assert!((c_sme[i] - c_ref[i]).abs() <= 1e-4, "gemm32 ({m},{n},{k})[{i}]");
            }
            if emit_sme::has_apple_sme_f64f64() {
                let a64: Vec<f64> = a.iter().map(|&x| x as f64).collect();
                let b64: Vec<f64> = b.iter().map(|&x| x as f64).collect();
                let mut c64_sme = vec![1.5f64; m * n];
                let mut c64_ref = vec![1.5f64; m * n];
                f_gemm64_ikj(c64_sme.as_mut_ptr(), a64.as_ptr(), b64.as_ptr(), m, n, k);
                for ii in 0..m {
                    for kk in 0..k {
                        for jj in 0..n {
                            c64_ref[ii * n + jj] += a64[ii * k + kk] * b64[kk * n + jj];
                        }
                    }
                }
                for i in 0..m * n {
                    assert!((c64_sme[i] - c64_ref[i]).abs() <= 1e-11, "gemm64_ikj ({m},{n},{k})[{i}]");
                }
            }
        }

        // 2. Hostile aliasing tests: BOTH `C == A` AND partial overlap `A < C < a_end` MUST trigger runtime
        // alias guard and match scalar bit-for-bit!
        {
            let m = 17usize;
            let mut buf_sme: Vec<f32> = (0..m * m).map(|i| ((i % 7) as f32) * 0.5).collect();
            let mut buf_ref = buf_sme.clone();
            let b: Vec<f32> = (0..m * m).map(|i| ((i % 5) as f32) * 0.25).collect();
            f_gemm32(buf_sme.as_ptr(), b.as_ptr(), buf_sme.as_mut_ptr(), m, m, m);
            f_gemm32_neon(buf_ref.as_ptr(), b.as_ptr(), buf_ref.as_mut_ptr(), m, m, m);
            assert_eq!(buf_sme, buf_ref, "aliasing GEMM C==A must fall back cleanly to exact scalar semantics!");

            let mut part_sme: Vec<f32> = (0..m * m + 5).map(|i| ((i % 11) as f32) * 0.25).collect();
            let mut part_ref = part_sme.clone();
            unsafe {
                f_gemm32(part_sme.as_ptr(), b.as_ptr(), part_sme.as_mut_ptr().add(3), m, m, m);
                f_gemm32_neon(part_ref.as_ptr(), b.as_ptr(), part_ref.as_mut_ptr().add(3), m, m, m);
            }
            let got_bits: Vec<u32> = part_sme.iter().map(|x| x.to_bits()).collect();
            let ref_bits: Vec<u32> = part_ref.iter().map(|x| x.to_bits()).collect();
            assert_eq!(got_bits, ref_bits, "partial-overlap GEMM A<C<a_end must fall back to exact scalar!");
        }

        // 3. Hostile partial-overlap SAXPY (`y = buf[1..]`, `x = buf[0..]`) MUST fall back to scalar!
        {
            let mut buf_sme: Vec<f32> = (0..129).map(|i| (i as f32) * 0.125).collect();
            let mut buf_ref = buf_sme.clone();
            unsafe {
                f_saxpy32(buf_sme.as_mut_ptr().add(1), buf_sme.as_ptr(), 128, 2.0);
                f_saxpy32_neon(buf_ref.as_mut_ptr().add(1), buf_ref.as_ptr(), 128, 2.0);
            }
            assert_eq!(buf_sme, buf_ref, "partial-overlap saxpy must fall back to exact scalar loop!");
        }

        // 4. Hostile negative signed bound (`n = -5`) + `-0.0` preservation on `n == 0` + dynamic flag = 0!
        {
            let x = [1.0f32, 2.0, 3.0];
            let r_neg = f_dot32(-5, x.as_ptr(), x.as_ptr());
            assert_eq!(r_neg.to_bits(), (-0.0f32).to_bits(), "negative signed bound must return exact -0.0");
            let r_zero = f_dot32(0, x.as_ptr(), x.as_ptr());
            assert_eq!(r_zero.to_bits(), (-0.0f32).to_bits(), "n==0 must preserve exact -0.0 init");

            // Flip runtime flag to 0 (simulating M1/M2/M3 without SME!) and verify seamless fallback!
            runtime_flag.store(0, Ordering::Relaxed);
            let a = vec![1.0f32; 64];
            let b = vec![2.0f32; 64];
            let mut c = vec![0.0f32; 64];
            f_gemm32(a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), 8, 8, 8);
            assert!((c[0] - 16.0).abs() < 1e-4 && (c[63] - 16.0).abs() < 1e-4);
            runtime_flag.store(1, Ordering::Relaxed);
        }

        // 5. Differential Streaming SVE tests across edge lengths (0..4097) + NaN/Inf propagation.
        for &n in &[0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129, 4097] {
            let x32: Vec<f32> = (0..n).map(|i| ((i % 13) as f32) * 0.25 - 1.5).collect();
            let y32: Vec<f32> = (0..n).map(|i| ((i % 11) as f32) * 0.5 - 2.0).collect();
            let d_sme = f_dot32(n as isize, x32.as_ptr(), y32.as_ptr());
            let d_ref: f32 = x32.iter().zip(&y32).map(|(a, b)| a * b).sum();
            assert!((d_sme - d_ref).abs() <= 2e-3, "dot32 n={n}: got={d_sme} ref={d_ref}");

            let s_sme = f_sum32(x32.as_ptr(), n);
            let s_ref = 3.5f32 + x32.iter().sum::<f32>();
            assert!((s_sme - s_ref).abs() <= 2e-3, "sum32 n={n}: got={s_sme} ref={s_ref}");

            let mut out_v = vec![0.0f32; n];
            f_vadd32(out_v.as_mut_ptr(), x32.as_ptr(), y32.as_ptr(), n);
            for i in 0..n {
                assert_eq!(out_v[i], x32[i] + y32[i], "vadd32 n={n}[{i}]");
            }

            let mut y64: Vec<f64> = y32.iter().map(|&v| v as f64).collect();
            let x64: Vec<f64> = x32.iter().map(|&v| v as f64).collect();
            f_daxpy64(y64.as_mut_ptr(), x64.as_ptr(), n, -1.75);
            for i in 0..n {
                let want = (y32[i] as f64) + (-1.75) * x64[i];
                assert!((y64[i] - want).abs() <= 1e-11, "daxpy64 n={n}[{i}]");
            }
        }
        // Hostile NaN in Streaming SVE dot & sum.
        {
            let mut x = vec![1.0f32; 73];
            x[70] = f32::NAN;
            assert!(f_dot32(73, x.as_ptr(), x.as_ptr()).is_nan(), "dot32 must propagate NaN");
            assert!(f_sum32(x.as_ptr(), 73).is_nan(), "sum32 must propagate NaN");
        }

        // 6. Live Apple M5 Pro Benchmarks: SME fmopa GEMM & 512-bit SVE Dot/SAXPY vs NEON/Scalar!
        {
            let n = 256usize;
            let a = vec![0.5f32; n * n];
            let b = vec![0.25f32; n * n];
            let mut c_sme = vec![0.0f32; n * n];
            let mut c_ref = vec![0.0f32; n * n];
            f_gemm32(a.as_ptr(), b.as_ptr(), c_sme.as_mut_ptr(), n, n, n);
            f_gemm32_neon(a.as_ptr(), b.as_ptr(), c_ref.as_mut_ptr(), n, n, n);
            assert!((c_sme[0] - c_ref[0]).abs() < 1e-3);

            let iters = 20u32;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                f_gemm32(a.as_ptr(), b.as_ptr(), c_sme.as_mut_ptr(), n, n, n);
            }
            let dt_sme = t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            for _ in 0..4u32 {
                f_gemm32_neon(a.as_ptr(), b.as_ptr(), c_ref.as_mut_ptr(), n, n, n);
            }
            let dt_scalar = t1.elapsed().as_secs_f64() * 5.0;
            let gflops_sme = 2.0 * (n as f64).powi(3) * (iters as f64) / dt_sme / 1e9;
            let gflops_base = 2.0 * (n as f64).powi(3) * (iters as f64) / dt_scalar / 1e9;

            let vlen = 65_536usize;
            let vx = vec![0.5f32; vlen];
            let mut vy_sme = vec![1.0f32; vlen];
            let mut vy_neon = vec![1.0f32; vlen];
            let _ = f_dot32(vlen as isize, vx.as_ptr(), vy_sme.as_ptr());
            let _ = f_dot32_neon(vlen as isize, vx.as_ptr(), vy_neon.as_ptr());
            let td0 = std::time::Instant::now();
            let mut acc_s = 0.0f32;
            for _ in 0..2000u32 {
                acc_s += f_dot32(vlen as isize, vx.as_ptr(), vy_sme.as_ptr());
            }
            let dt_dot_sme = td0.elapsed().as_secs_f64();
            let td1 = std::time::Instant::now();
            let mut acc_n = 0.0f32;
            for _ in 0..2000u32 {
                acc_n += f_dot32_neon(vlen as isize, vx.as_ptr(), vy_neon.as_ptr());
            }
            let dt_dot_neon = td1.elapsed().as_secs_f64();
            assert!((acc_s - acc_n).abs() <= 1e-1);

            let ts0 = std::time::Instant::now();
            for _ in 0..1000u32 {
                f_saxpy32(vy_sme.as_mut_ptr(), vx.as_ptr(), vlen, 0.25);
            }
            let dt_sax_sme = ts0.elapsed().as_secs_f64();
            let ts1 = std::time::Instant::now();
            for _ in 0..1000u32 {
                f_saxpy32_neon(vy_neon.as_mut_ptr(), vx.as_ptr(), vlen, 0.25);
            }
            let dt_sax_neon = ts1.elapsed().as_secs_f64();
            assert!((vy_sme[0] - vy_neon[0]).abs() < 1e-2);

            eprintln!(
                "[vectorize::sme] Apple M5 Pro auto-lowered: 256x256 f32 GEMM = {gflops_sme:.1} GFLOP/s \
                 ({:.1}x vs baseline {gflops_base:.1} GFLOP/s) | dot64K: {:.2}x vs NEON | saxpy64K: {:.2}x vs NEON",
                gflops_sme / gflops_base,
                dt_dot_neon / dt_dot_sme,
                dt_sax_neon / dt_sax_sme
            );
        }
    }

    /// Tests Concorde's exact internal Rust ABI (`&[f32]` -> `Param(I64)+Bitcast(Ptr)`, `Select(min(a.len, b.len))`,
    /// `f32` passed/returned in `Gpr(0)`, and `&a[i*n..(i+1)*n]` cold bounds-check panic blocks) LIVE on M5 Pro!
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn live_m5_sme_rust_slice_internal_abi_and_cold_bounds_checks() {
        use crate::emit_a64::tests::load_native_jit;
        use concorde_codegen::patch::sym_hash;

        if !emit_sme::has_apple_sme() {
            return;
        }
        // 1. Real Rust `dot_f32(a: &[f32], b: &[f32]) -> f32` (Concorde internal ABI: returns f32 bits in x0!).
        let mut f_dot = SsaFn::new(10, "_rust_dot_f32".into());
        for _ in 0..4 {
            f_dot.blocks.push(Block::empty());
        }
        let pa0 = f_dot.new_val(Ty::I64);
        let pa = f_dot.new_val(Ty::Ptr);
        let pal = f_dot.new_val(Ty::I64);
        let pb0 = f_dot.new_val(Ty::I64);
        let pb = f_dot.new_val(Ty::Ptr);
        let pbl = f_dot.new_val(Ty::I64);
        let cmp = f_dot.new_val(Ty::I8);
        let nmin = f_dot.new_val(Ty::I64);
        let z = f_dot.new_val(Ty::I64);
        let zf = f_dot.new_val(Ty::F32);
        f_dot.params = vec![
            (AbiReg::Gpr(0), Ty::I64, pa0),
            (AbiReg::Gpr(1), Ty::I64, pal),
            (AbiReg::Gpr(2), Ty::I64, pb0),
            (AbiReg::Gpr(3), Ty::I64, pbl),
        ];
        f_dot.blocks[0].insts.extend([
            Inst::Param { dst: pa0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Bitcast { dst: pa, dst_ty: Ty::Ptr, src: pa0 },
            Inst::Param { dst: pal, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: pb0, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Bitcast { dst: pb, dst_ty: Ty::Ptr, src: pb0 },
            Inst::Param { dst: pbl, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::ICmp { dst: cmp, ty: Ty::I64, op: ICmpOp::ULt, lhs: pbl, rhs: pal },
            Inst::Select { dst: nmin, ty: Ty::I64, cond: cmp, tval: pbl, fval: pal },
            Inst::Const { dst: z, ty: Ty::I64, val: 0 },
            Inst::Const { dst: zf, ty: Ty::F32, val: 0 },
        ]);
        f_dot.blocks[0].term = Terminator::Jump(BlockId(1));
        let vi = f_dot.new_val(Ty::I64);
        let vi_next = f_dot.new_val(Ty::I64);
        let acc = f_dot.new_val(Ty::F32);
        let acc_next = f_dot.new_val(Ty::F32);
        f_dot.blocks[1].phis.push(Phi { dst: vi, ty: Ty::I64, args: vec![(BlockId(0), z), (BlockId(2), vi_next)] });
        f_dot.blocks[1].phis.push(Phi { dst: acc, ty: Ty::F32, args: vec![(BlockId(0), zf), (BlockId(2), acc_next)] });
        f_dot.blocks[1].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: vi,
            rhs: nmin,
            then_bb: BlockId(2),
            else_bb: BlockId(3),
        };
        let av = f_dot.new_val(Ty::F32);
        let bv = f_dot.new_val(Ty::F32);
        let pr = f_dot.new_val(Ty::F32);
        f_dot.blocks[2].insts.extend([
            Inst::LoadIdx { dst: av, ty: Ty::F32, base: pa, idx: vi, scale: 2 },
            Inst::LoadIdx { dst: bv, ty: Ty::F32, base: pb, idx: vi, scale: 2 },
            Inst::FltBin { dst: pr, ty: Ty::F32, op: FltBinOp::FMul, lhs: av, rhs: bv },
            Inst::FltBin { dst: acc_next, ty: Ty::F32, op: FltBinOp::FAdd, lhs: acc, rhs: pr },
            Inst::IntBinImm { dst: vi_next, ty: Ty::I64, op: IntBinOp::Add, lhs: vi, imm: 1 },
        ]);
        f_dot.blocks[2].term = Terminator::Jump(BlockId(1));
        let b32 = f_dot.new_val(Ty::I32);
        let b64 = f_dot.new_val(Ty::I64);
        f_dot.blocks[3].insts.extend([
            Inst::Bitcast { dst: b32, dst_ty: Ty::I32, src: acc },
            Inst::ZExt { dst: b64, dst_ty: Ty::I64, src_ty: Ty::I32, src: b32 },
        ]);
        f_dot.blocks[3].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, b64)]);
        f_dot.verify().unwrap();
        assert_eq!(
            detect_sme_kernel(&f_dot),
            Some(SmeKernel::Dot {
                elem: SmeElemTy::F32,
                ret_abi: FpRetAbi::Gpr0,
                a_reg: 0,
                b_reg: 2,
                n: DimSrc::MinRegs { r0: 3, r1: 1 },
                init_bits: 0,
            })
        );

        // 2. Real Rust `saxpy_f32(alpha: f32, x: &[f32], y: &mut [f32])` (alpha in Gpr(0)!).
        let mut f_sax = SsaFn::new(11, "_rust_saxpy_f32".into());
        for _ in 0..4 {
            f_sax.blocks.push(Block::empty());
        }
        let a_raw = f_sax.new_val(Ty::I64);
        let a_t = f_sax.new_val(Ty::I32);
        let alpha = f_sax.new_val(Ty::F32);
        let px0 = f_sax.new_val(Ty::I64);
        let px = f_sax.new_val(Ty::Ptr);
        let pxl = f_sax.new_val(Ty::I64);
        let py0 = f_sax.new_val(Ty::I64);
        let py = f_sax.new_val(Ty::Ptr);
        let pyl = f_sax.new_val(Ty::I64);
        let scmp = f_sax.new_val(Ty::I8);
        let sn = f_sax.new_val(Ty::I64);
        let sz = f_sax.new_val(Ty::I64);
        f_sax.params = vec![
            (AbiReg::Gpr(0), Ty::I64, a_raw),
            (AbiReg::Gpr(1), Ty::I64, px0),
            (AbiReg::Gpr(2), Ty::I64, pxl),
            (AbiReg::Gpr(3), Ty::I64, py0),
            (AbiReg::Gpr(4), Ty::I64, pyl),
        ];
        f_sax.blocks[0].insts.extend([
            Inst::Param { dst: a_raw, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Trunc { dst: a_t, dst_ty: Ty::I32, src_ty: Ty::I64, src: a_raw },
            Inst::Bitcast { dst: alpha, dst_ty: Ty::F32, src: a_t },
            Inst::Param { dst: px0, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Bitcast { dst: px, dst_ty: Ty::Ptr, src: px0 },
            Inst::Param { dst: pxl, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: py0, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Bitcast { dst: py, dst_ty: Ty::Ptr, src: py0 },
            Inst::Param { dst: pyl, ty: Ty::I64, reg: AbiReg::Gpr(4) },
            Inst::ICmp { dst: scmp, ty: Ty::I64, op: ICmpOp::ULt, lhs: pyl, rhs: pxl },
            Inst::Select { dst: sn, ty: Ty::I64, cond: scmp, tval: pyl, fval: pxl },
            Inst::Const { dst: sz, ty: Ty::I64, val: 0 },
        ]);
        f_sax.blocks[0].term = Terminator::Jump(BlockId(1));
        let si = f_sax.new_val(Ty::I64);
        let si_next = f_sax.new_val(Ty::I64);
        f_sax.blocks[1].phis.push(Phi { dst: si, ty: Ty::I64, args: vec![(BlockId(0), sz), (BlockId(2), si_next)] });
        f_sax.blocks[1].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: si,
            rhs: sn,
            then_bb: BlockId(2),
            else_bb: BlockId(3),
        };
        let xv = f_sax.new_val(Ty::F32);
        let yv = f_sax.new_val(Ty::F32);
        let sp = f_sax.new_val(Ty::F32);
        let sr = f_sax.new_val(Ty::F32);
        f_sax.blocks[2].insts.extend([
            Inst::LoadIdx { dst: xv, ty: Ty::F32, base: px, idx: si, scale: 2 },
            Inst::FltBin { dst: sp, ty: Ty::F32, op: FltBinOp::FMul, lhs: alpha, rhs: xv },
            Inst::LoadIdx { dst: yv, ty: Ty::F32, base: py, idx: si, scale: 2 },
            Inst::FltBin { dst: sr, ty: Ty::F32, op: FltBinOp::FAdd, lhs: yv, rhs: sp },
            Inst::StoreIdx { ty: Ty::F32, base: py, idx: si, scale: 2, val: sr },
            Inst::IntBinImm { dst: si_next, ty: Ty::I64, op: IntBinOp::Add, lhs: si, imm: 1 },
        ]);
        f_sax.blocks[2].term = Terminator::Jump(BlockId(1));
        f_sax.blocks[3].term = Terminator::Ret(Vec::new());
        f_sax.verify().unwrap();
        assert_eq!(
            detect_sme_kernel(&f_sax),
            Some(SmeKernel::Saxpy {
                elem: SmeElemTy::F32,
                y_reg: 3,
                x_reg: 1,
                n: DimSrc::MinRegs { r0: 4, r1: 2 },
                alpha: FpSrc::GprBits(0),
                fused_fma: false,
            })
        );

        // 3. Real Rust slice GEMM with cold bounds-check panic blocks (`&a[i*n..(i+1)*n]`)!
        let mut f_gm = SsaFn::new(12, "_rust_slice_gemm_f32".into());
        for _ in 0..14 {
            f_gm.blocks.push(Block::empty());
        }
        let pn = f_gm.new_val(Ty::I64);
        let ga0 = f_gm.new_val(Ty::I64);
        let ga = f_gm.new_val(Ty::Ptr);
        let gal = f_gm.new_val(Ty::I64);
        let gb0 = f_gm.new_val(Ty::I64);
        let gb = f_gm.new_val(Ty::Ptr);
        let gbl = f_gm.new_val(Ty::I64);
        let gc0 = f_gm.new_val(Ty::I64);
        let gc = f_gm.new_val(Ty::Ptr);
        let gcl = f_gm.new_val(Ty::I64);
        let gz = f_gm.new_val(Ty::I64);
        f_gm.params = vec![
            (AbiReg::Gpr(0), Ty::I64, pn),
            (AbiReg::Gpr(1), Ty::I64, ga0),
            (AbiReg::Gpr(2), Ty::I64, gal),
            (AbiReg::Gpr(3), Ty::I64, gb0),
            (AbiReg::Gpr(4), Ty::I64, gbl),
            (AbiReg::Gpr(5), Ty::I64, gc0),
            (AbiReg::Gpr(6), Ty::I64, gcl),
        ];
        f_gm.blocks[0].insts.extend([
            Inst::Param { dst: pn, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: ga0, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Bitcast { dst: ga, dst_ty: Ty::Ptr, src: ga0 },
            Inst::Param { dst: gal, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: gb0, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Bitcast { dst: gb, dst_ty: Ty::Ptr, src: gb0 },
            Inst::Param { dst: gbl, ty: Ty::I64, reg: AbiReg::Gpr(4) },
            Inst::Param { dst: gc0, ty: Ty::I64, reg: AbiReg::Gpr(5) },
            Inst::Bitcast { dst: gc, dst_ty: Ty::Ptr, src: gc0 },
            Inst::Param { dst: gcl, ty: Ty::I64, reg: AbiReg::Gpr(6) },
            Inst::Const { dst: gz, ty: Ty::I64, val: 0 },
        ]);
        f_gm.blocks[0].term = Terminator::Jump(BlockId(1));
        let gi = f_gm.new_val(Ty::I64);
        let gi1 = f_gm.new_val(Ty::I64);
        f_gm.blocks[1].phis.push(Phi { dst: gi, ty: Ty::I64, args: vec![(BlockId(0), gz), (BlockId(6), gi1)] });
        f_gm.blocks[1].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: gi,
            rhs: pn,
            then_bb: BlockId(2),
            else_bb: BlockId(12),
        };
        // bb2: i*n .. (i+1)*n range ordering + a_len check -> cold bb13
        let r0 = f_gm.new_val(Ty::I64);
        let r1 = f_gm.new_val(Ty::I64);
        f_gm.blocks[2].insts.extend([
            Inst::IntBin { dst: r0, ty: Ty::I64, op: IntBinOp::Mul, lhs: gi, rhs: pn },
            Inst::IntBinImm { dst: gi1, ty: Ty::I64, op: IntBinOp::Add, lhs: gi, imm: 1 },
            Inst::IntBin { dst: r1, ty: Ty::I64, op: IntBinOp::Mul, lhs: gi1, rhs: pn },
        ]);
        f_gm.blocks[2].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULe,
            lhs: r0,
            rhs: r1,
            then_bb: BlockId(3),
            else_bb: BlockId(13),
        };
        let row_len = f_gm.new_val(Ty::I64);
        f_gm.blocks[3].insts.push(Inst::IntBin { dst: row_len, ty: Ty::I64, op: IntBinOp::Sub, lhs: r1, rhs: r0 });
        f_gm.blocks[3].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULe,
            lhs: r1,
            rhs: gal,
            then_bb: BlockId(4),
            else_bb: BlockId(13),
        };
        let ai_ptr = f_gm.new_val(Ty::Ptr);
        f_gm.blocks[4].insts.push(Inst::PtrIdx { dst: ai_ptr, base: ga, idx: r0, scale: 2 });
        f_gm.blocks[4].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULe,
            lhs: r1,
            rhs: gcl,
            then_bb: BlockId(5),
            else_bb: BlockId(13),
        };
        let ci_ptr = f_gm.new_val(Ty::Ptr);
        f_gm.blocks[5].insts.push(Inst::PtrIdx { dst: ci_ptr, base: gc, idx: r0, scale: 2 });
        f_gm.blocks[5].term = Terminator::Jump(BlockId(6));
        // bb6: k header (latch of i!)
        let gk = f_gm.new_val(Ty::I64);
        let gk1 = f_gm.new_val(Ty::I64);
        f_gm.blocks[6].phis.push(Phi { dst: gk, ty: Ty::I64, args: vec![(BlockId(5), gz), (BlockId(9), gk1)] });
        f_gm.blocks[6].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: gk,
            rhs: pn,
            then_bb: BlockId(7),
            else_bb: BlockId(1),
        };
        let aik = f_gm.new_val(Ty::F32);
        let b0 = f_gm.new_val(Ty::I64);
        let b1 = f_gm.new_val(Ty::I64);
        f_gm.blocks[7].insts.extend([
            Inst::LoadIdx { dst: aik, ty: Ty::F32, base: ai_ptr, idx: gk, scale: 2 },
            Inst::IntBin { dst: b0, ty: Ty::I64, op: IntBinOp::Mul, lhs: gk, rhs: pn },
            Inst::IntBinImm { dst: gk1, ty: Ty::I64, op: IntBinOp::Add, lhs: gk, imm: 1 },
            Inst::IntBin { dst: b1, ty: Ty::I64, op: IntBinOp::Mul, lhs: gk1, rhs: pn },
        ]);
        f_gm.blocks[7].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULe,
            lhs: b1,
            rhs: gbl,
            then_bb: BlockId(8),
            else_bb: BlockId(13),
        };
        let bk_ptr = f_gm.new_val(Ty::Ptr);
        f_gm.blocks[8].insts.push(Inst::PtrIdx { dst: bk_ptr, base: gb, idx: b0, scale: 2 });
        f_gm.blocks[8].term = Terminator::Jump(BlockId(9));
        // bb9: j header (latch of k!)
        let gj = f_gm.new_val(Ty::I64);
        let gj1 = f_gm.new_val(Ty::I64);
        f_gm.blocks[9].phis.push(Phi { dst: gj, ty: Ty::I64, args: vec![(BlockId(8), gz), (BlockId(11), gj1)] });
        f_gm.blocks[9].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: gj,
            rhs: pn,
            then_bb: BlockId(10),
            else_bb: BlockId(6),
        };
        // bb10: element bounds check `j < row_len`
        f_gm.blocks[10].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULe,
            lhs: row_len,
            rhs: gj,
            then_bb: BlockId(13),
            else_bb: BlockId(11),
        };
        let bkj = f_gm.new_val(Ty::F32);
        let cold = f_gm.new_val(Ty::F32);
        let prd = f_gm.new_val(Ty::F32);
        let cnew = f_gm.new_val(Ty::F32);
        f_gm.blocks[11].insts.extend([
            Inst::LoadIdx { dst: bkj, ty: Ty::F32, base: bk_ptr, idx: gj, scale: 2 },
            Inst::FltBin { dst: prd, ty: Ty::F32, op: FltBinOp::FMul, lhs: aik, rhs: bkj },
            Inst::LoadIdx { dst: cold, ty: Ty::F32, base: ci_ptr, idx: gj, scale: 2 },
            Inst::FltBin { dst: cnew, ty: Ty::F32, op: FltBinOp::FAdd, lhs: cold, rhs: prd },
            Inst::StoreIdx { ty: Ty::F32, base: ci_ptr, idx: gj, scale: 2, val: cnew },
            Inst::IntBinImm { dst: gj1, ty: Ty::I64, op: IntBinOp::Add, lhs: gj, imm: 1 },
        ]);
        f_gm.blocks[11].term = Terminator::Jump(BlockId(9));
        f_gm.blocks[12].term = Terminator::Ret(Vec::new());
        // bb13: cold panic block (`is_cold = true`, `Trap`).
        f_gm.blocks[13].is_cold = true;
        f_gm.blocks[13].term = Terminator::Trap;
        f_gm.verify().unwrap();

        let det_gm = detect_sme_kernel(&f_gm).expect("must detect real Rust slice GEMM with cold bounds checks!");
        match det_gm {
            SmeKernel::Gemm { c_reg: 5, a_reg: 1, b_reg: 3, len_guards, .. } => {
                // Must have captured all 3 slice length guards: a_len(2), c_len(6), b_len(4)!
                let regs: Vec<u8> = len_guards.iter().flatten().map(|&(_, r)| r).collect();
                assert!(regs.contains(&2) && regs.contains(&4) && regs.contains(&6), "missing len guards: {regs:?}");
            }
            other => panic!("unexpected kernel: {other:?}"),
        }

        // Compile & execute ALL THREE real-Rust-ABI kernels LIVE on Apple M5 Pro!
        let pol = SmePolicy::force_all_sizes();
        let dot_fb = with_sme_bypass(|| crate::emit_a64::compile_fn(&f_dot).unwrap());
        let dot_sme = try_wrap_sme_fn_with_policy(&f_dot, &dot_fb, pol).expect("wrap rust dot");
        let sax_fb = with_sme_bypass(|| crate::emit_a64::compile_fn(&f_sax).unwrap());
        let sax_sme = try_wrap_sme_fn_with_policy(&f_sax, &sax_fb, pol).expect("wrap rust saxpy");
        let gm_fb = with_sme_bypass(|| crate::emit_a64::compile_fn(&f_gm).unwrap());
        let gm_sme = try_wrap_sme_fn_with_policy(&f_gm, &gm_fb, pol).expect("wrap rust slice gemm");

        let jit = load_native_jit(vec![
            ("_rust_dot_f32", dot_sme),
            ("_rust_saxpy_f32", sax_sme),
            ("_rust_slice_gemm_f32", gm_sme),
        ]);
        let run_dot: extern "C" fn(*const f32, usize, *const f32, usize) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_rust_dot_f32")).unwrap() as usize) };
        let run_sax: extern "C" fn(u64, *const f32, usize, *mut f32, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_rust_saxpy_f32")).unwrap() as usize) };
        let run_gm: extern "C" fn(usize, *const f32, usize, *const f32, usize, *mut f32, usize) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_rust_slice_gemm_f32")).unwrap() as usize) };

        let x: Vec<f32> = (0..137).map(|i| ((i % 9) as f32) * 0.25 - 1.0).collect();
        let mut y: Vec<f32> = (0..95).map(|i| ((i % 7) as f32) * 0.5 - 1.5).collect();
        let got_bits = run_dot(x.as_ptr(), x.len(), y.as_ptr(), y.len());
        assert_eq!(got_bits >> 32, 0, "Gpr0 f32 return must be zero-extended in upper 32 bits!");
        let got_dot = f32::from_bits(got_bits as u32);
        let want_dot: f32 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
        assert!((got_dot - want_dot).abs() <= 1e-3, "rust dot_f32: got={got_dot} want={want_dot}");

        let y_orig = y.clone();
        let alpha = 1.75f32;
        run_sax(alpha.to_bits() as u64, x.as_ptr(), x.len(), y.as_mut_ptr(), y.len());
        for i in 0..y.len() {
            assert!((y[i] - (y_orig[i] + alpha * x[i])).abs() <= 1e-5, "rust saxpy[{i}]");
        }

        let n = 19usize;
        let a: Vec<f32> = (0..n * n).map(|i| ((i * 5 + 1) % 13) as f32 * 0.25 - 1.0).collect();
        let b: Vec<f32> = (0..n * n).map(|i| ((i * 7 + 2) % 17) as f32 * 0.25 - 1.5).collect();
        let mut c = vec![2.0f32; n * n];
        let mut c_ref = c.clone();
        run_gm(n, a.as_ptr(), a.len(), b.as_ptr(), b.len(), c.as_mut_ptr(), c.len());
        for i in 0..n {
            for k in 0..n {
                for j in 0..n {
                    c_ref[i * n + j] += a[i * n + k] * b[k * n + j];
                }
            }
        }
        for i in 0..n * n {
            assert!((c[i] - c_ref[i]).abs() <= 1e-4, "rust slice gemm[{i}]: got={} ref={}", c[i], c_ref[i]);
        }

        // Verify default policy gates strict non-FMA saxpy back to NEON (no 0.65x regression!)
        // and preserves strict IEEE-754 left-to-right ordering on scalar FP dot reductions.
        assert!(
            try_wrap_sme_fn_with_policy(&f_sax, &sax_fb, SmePolicy::default()).is_none(),
            "default policy must gate non-FMA saxpy back to NEON"
        );
        assert!(
            try_wrap_sme_fn_with_policy(&f_dot, &dot_fb, SmePolicy::default()).is_none(),
            "default policy must preserve strict IEEE-754 left-to-right ordering on scalar FP dot reductions"
        );
        // Verify rotated (bottom-tested) + dominating-guard + unreachable-peeled-block GEMM
        // matching real Rust `loop_opt.rotate` + `loop_opt.peel` IR from `SME_GEMM_RS`!
        let mut f_dw = SsaFn::new(13, "_rust_rotated_slice_gemm_f32".into());
        for _ in 0..15 {
            f_dw.blocks.push(Block::empty());
        }
        let dn = f_dw.new_val(Ty::I64);
        let da0 = f_dw.new_val(Ty::I64);
        let da = f_dw.new_val(Ty::Ptr);
        let dal = f_dw.new_val(Ty::I64);
        let db0 = f_dw.new_val(Ty::I64);
        let db = f_dw.new_val(Ty::Ptr);
        let dbl = f_dw.new_val(Ty::I64);
        let dc0 = f_dw.new_val(Ty::I64);
        let dc = f_dw.new_val(Ty::Ptr);
        let dcl = f_dw.new_val(Ty::I64);
        let dz = f_dw.new_val(Ty::I64);
        f_dw.params = vec![
            (AbiReg::Gpr(0), Ty::I64, dn),
            (AbiReg::Gpr(1), Ty::I64, da0),
            (AbiReg::Gpr(2), Ty::I64, dal),
            (AbiReg::Gpr(3), Ty::I64, db0),
            (AbiReg::Gpr(4), Ty::I64, dbl),
            (AbiReg::Gpr(5), Ty::I64, dc0),
            (AbiReg::Gpr(6), Ty::I64, dcl),
        ];
        f_dw.blocks[0].insts.extend([
            Inst::Param { dst: dn, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: da0, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: dal, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: db0, ty: Ty::I64, reg: AbiReg::Gpr(3) },
            Inst::Param { dst: dbl, ty: Ty::I64, reg: AbiReg::Gpr(4) },
            Inst::Param { dst: dc0, ty: Ty::I64, reg: AbiReg::Gpr(5) },
            Inst::Param { dst: dcl, ty: Ty::I64, reg: AbiReg::Gpr(6) },
            Inst::Const { dst: dz, ty: Ty::I64, val: 0 },
        ]);
        f_dw.blocks[0].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: dz,
            rhs: dn,
            then_bb: BlockId(1),
            else_bb: BlockId(12),
        };
        f_dw.blocks[1].insts.extend([
            Inst::Bitcast { dst: da, dst_ty: Ty::Ptr, src: da0 },
            Inst::Bitcast { dst: db, dst_ty: Ty::Ptr, src: db0 },
            Inst::Bitcast { dst: dc, dst_ty: Ty::Ptr, src: dc0 },
        ]);
        f_dw.blocks[1].term = Terminator::Jump(BlockId(2));
        f_dw.blocks[2].term = Terminator::Jump(BlockId(3));
        let di = f_dw.new_val(Ty::I64);
        let di1 = f_dw.new_val(Ty::I64);
        let din = f_dw.new_val(Ty::I64);
        let di1n = f_dw.new_val(Ty::I64);
        let drlen = f_dw.new_val(Ty::I64);
        let dai_p = f_dw.new_val(Ty::Ptr);
        let dci_p = f_dw.new_val(Ty::Ptr);
        f_dw.blocks[3].phis.push(Phi { dst: di, ty: Ty::I64, args: vec![(BlockId(2), dz), (BlockId(11), di1)] });
        f_dw.blocks[3].insts.extend([
            Inst::IntBin { dst: din, ty: Ty::I64, op: IntBinOp::Mul, lhs: di, rhs: dn },
            Inst::IntBinImm { dst: di1, ty: Ty::I64, op: IntBinOp::Add, lhs: di, imm: 1 },
            Inst::IntBin { dst: di1n, ty: Ty::I64, op: IntBinOp::Mul, lhs: di1, rhs: dn },
        ]);
        f_dw.blocks[3].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULe,
            lhs: di1n,
            rhs: dal,
            then_bb: BlockId(4),
            else_bb: BlockId(13),
        };
        f_dw.blocks[4].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULe,
            lhs: di1n,
            rhs: dcl,
            then_bb: BlockId(5),
            else_bb: BlockId(13),
        };
        f_dw.blocks[5].insts.extend([
            Inst::IntBin { dst: drlen, ty: Ty::I64, op: IntBinOp::Sub, lhs: di1n, rhs: din },
            Inst::PtrIdx { dst: dai_p, base: da, idx: din, scale: 2 },
            Inst::PtrIdx { dst: dci_p, base: dc, idx: din, scale: 2 },
        ]);
        f_dw.blocks[5].term = Terminator::Jump(BlockId(6));
        let dk = f_dw.new_val(Ty::I64);
        let dk1 = f_dw.new_val(Ty::I64);
        let daik = f_dw.new_val(Ty::F32);
        let dkn = f_dw.new_val(Ty::I64);
        let dk1n = f_dw.new_val(Ty::I64);
        let dbk_p = f_dw.new_val(Ty::Ptr);
        f_dw.blocks[6].phis.push(Phi { dst: dk, ty: Ty::I64, args: vec![(BlockId(5), dz), (BlockId(10), dk1)] });
        f_dw.blocks[6].insts.extend([
            Inst::LoadIdx { dst: daik, ty: Ty::F32, base: dai_p, idx: dk, scale: 2 },
            Inst::IntBin { dst: dkn, ty: Ty::I64, op: IntBinOp::Mul, lhs: dk, rhs: dn },
            Inst::IntBinImm { dst: dk1, ty: Ty::I64, op: IntBinOp::Add, lhs: dk, imm: 1 },
            Inst::IntBin { dst: dk1n, ty: Ty::I64, op: IntBinOp::Mul, lhs: dk1, rhs: dn },
        ]);
        f_dw.blocks[6].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULe,
            lhs: dk1n,
            rhs: dbl,
            then_bb: BlockId(7),
            else_bb: BlockId(13),
        };
        f_dw.blocks[7].insts.push(Inst::PtrIdx { dst: dbk_p, base: db, idx: dkn, scale: 2 });
        f_dw.blocks[7].term = Terminator::Jump(BlockId(8));
        let dj = f_dw.new_val(Ty::I64);
        let dj1 = f_dw.new_val(Ty::I64);
        f_dw.blocks[8].phis.push(Phi { dst: dj, ty: Ty::I64, args: vec![(BlockId(7), dz), (BlockId(9), dj1)] });
        f_dw.blocks[8].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULe,
            lhs: drlen,
            rhs: dj,
            then_bb: BlockId(13),
            else_bb: BlockId(9),
        };
        let dbkj = f_dw.new_val(Ty::F32);
        let dcold = f_dw.new_val(Ty::F32);
        let dprd = f_dw.new_val(Ty::F32);
        let dcnew = f_dw.new_val(Ty::F32);
        f_dw.blocks[9].insts.extend([
            Inst::LoadIdx { dst: dbkj, ty: Ty::F32, base: dbk_p, idx: dj, scale: 2 },
            Inst::FltBin { dst: dprd, ty: Ty::F32, op: FltBinOp::FMul, lhs: daik, rhs: dbkj },
            Inst::LoadIdx { dst: dcold, ty: Ty::F32, base: dci_p, idx: dj, scale: 2 },
            Inst::FltBin { dst: dcnew, ty: Ty::F32, op: FltBinOp::FAdd, lhs: dcold, rhs: dprd },
            Inst::StoreIdx { ty: Ty::F32, base: dci_p, idx: dj, scale: 2, val: dcnew },
            Inst::IntBinImm { dst: dj1, ty: Ty::I64, op: IntBinOp::Add, lhs: dj, imm: 1 },
        ]);
        f_dw.blocks[9].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: dj1,
            rhs: dn,
            then_bb: BlockId(8),
            else_bb: BlockId(10),
        };
        f_dw.blocks[10].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: dk1,
            rhs: dn,
            then_bb: BlockId(6),
            else_bb: BlockId(11),
        };
        f_dw.blocks[11].term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: di1,
            rhs: dn,
            then_bb: BlockId(3),
            else_bb: BlockId(12),
        };
        f_dw.blocks[12].term = Terminator::Ret(Vec::new());
        f_dw.blocks[13].is_cold = true;
        f_dw.blocks[13].term = Terminator::Trap;
        // bb14: unreachable peeled block with an extra store (must be ignored by reachability!).
        f_dw.blocks[14].insts.push(Inst::StoreIdx { ty: Ty::F32, base: dci_p, idx: dz, scale: 2, val: dcnew });
        f_dw.blocks[14].term = Terminator::Trap;
        // Unmarked dead slot (common after SCCP/Mem2Reg removes all reachable Slot* ops).
        f_dw.slots.push(crate::ir::StackSlot { size: 8, align: 8, orig_off: 0, escaped: false, dead: false });
        assert!(
            matches!(detect_sme_kernel(&f_dw), Some(SmeKernel::Gemm { c_reg: 5, a_reg: 1, b_reg: 3, .. })),
            "must detect rotated dominating-guard Rust slice GEMM even with dead peeled blocks & unused slots!"
        );
        // Repeated Stage-5 wraps (e.g. trace_alloc speculative compile + final emit) must both hit the recorded kernel,
        // while any ABI register mutation (e.g. custom calling convention) must invalidate `FnKey` cleanly.
        if emit_sme::sme_enabled() {
            let mut f_rec = f_dw.clone();
            f_rec.func_id = 9991;
            assert!(record_pre_neon_kernel(&f_rec).is_some());
            assert!(lookup_recorded_kernel(&f_rec).is_some());
            assert!(lookup_recorded_kernel(&f_rec).is_some(), "recorded kernel must survive repeated Stage-5 compiles");
            f_rec.params[0].0 = AbiReg::Gpr(9);
            assert!(lookup_recorded_kernel(&f_rec).is_none(), "ABI change must invalidate recorded SME kernel");
        }
    }
}
