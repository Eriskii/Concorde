//! P1-3: Flat-SoA unified-memory batch IR and Apple Silicon Metal GPU small-function optimizer.
//!
//! ~85% of compiled Rust functions are small and acyclic (`<= 4` basic blocks, `<= 64` SSA values,
//! `<= 64` instructions). Instead of allocating millions of per-function heap `Vec`s on CPU, this
//! module packs eligible functions directly into contiguous Structure-of-Arrays (SoA)
//! `MTLResourceOptions::StorageModeShared` unified-memory buffers (`FlatSsaBatch`) and dispatches
//! three Metal compute kernels (`sccp_const_fold`, `instcombine`, `dce_liveness`) back-to-back in
//! a single `CommandBatch` — 1 GPU thread per function across 10,000+ functions simultaneously.
//!
//! On hosts without a Metal GPU or when `CONCORDE_UNITS` contains `no-gpu`, the exact same
//! `FlatSsaBatch` buffers run through a bit-identical CPU reference implementation.

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use concorde_codegen::ir::{NativeFn, NativeReloc, NativeUnwind};
use concorde_cpu::shared_pool;
use concorde_gpu::{GpuBuffer, LibrarySpec, MetalContext, PendingBatch, ensure_cap};

use crate::ir::{
    AbiReg, AtomicOrd, Block, BlockId, CallTarget, GlobalKind, ICmpOp, Inst, IntBinOp, IntUnOp,
    OvfOp, Phi, SlotId, SsaFn, Terminator, Ty, Val,
};

/// Maximum basic blocks per GPU-eligible small acyclic function (Stage-3 optimizer).
pub const MAX_BLOCKS: usize = 4;
/// Maximum basic blocks per Phase-3 GPU ARM64 codegen acyclic function.
pub const MAX_CG_BLOCKS: usize = 32;
/// Maximum total instructions per Stage-3 GPU-eligible function.
pub const MAX_INSTS: usize = 64;
/// Maximum total instructions per Phase-3 GPU ARM64 codegen function.
pub const MAX_CG_INSTS: usize = 240;
/// Maximum SSA values per Stage-3 GPU-eligible function (fits liveness + const masks in a `u64`).
pub const MAX_VALS: usize = 64;
/// Maximum dense live SSA values per Phase-3 GPU ARM64 codegen function.
pub const MAX_CG_VALS: usize = 128;
/// Maximum `Phi` nodes per Stage-3 GPU-eligible function.
pub const MAX_PHIS: usize = 16;
/// Maximum `Phi` nodes per Phase-3 GPU ARM64 codegen function.
pub const MAX_CG_PHIS: usize = 48;
/// Maximum forward branch fixups per Phase-3 GPU ARM64 codegen function (`2 * MAX_CG_BLOCKS`).
const MAX_CG_FIXUPS: usize = 64;
/// Maximum 16-byte-aligned local stack frame size for frameless leaf codegen (`< 4 KiB` guard page).
pub const MAX_CG_FRAME_BYTES: u32 = 2048;
/// Maximum inline pure-GPR `MemCpy`/`SlotCopy` byte length in Phase-3 GPU codegen (`0` FPR clobber).
pub const MAX_CG_MEMCPY_BYTES: u32 = 128;
/// Maximum incoming predecessor edges per `Phi` node (fits cleanly in 32-byte `align(16)` `FlatPhi`).
pub const MAX_PHI_ARGS: usize = 6;
/// Maximum live non-folded `Phi` nodes in any single Phase-3 codegen basic block.
const MAX_EDGE_PHIS: usize = 16;
/// Maximum return / tail-call GPR values per `Terminator::Ret` / `Terminator::TailCall`.
pub const MAX_RETS: usize = 8;
/// Maximum ARM64 `u32` instruction words emitted per leaf function by `arm64_codegen_small_fns`.
pub const MAX_CODEGEN_WORDS: usize = 512;
/// Sentinel stored in `FlatInst::aux` for folded Phase-3 stack slot offsets (distinguishes from Stage-3 `SlotId`).
const CG_SLOT_FOLDED: u64 = u64::MAX;
/// Minimum module function count before [`prewarm_async_for_module`] spawns background shader builds.
pub const MIN_PREWARM_FUNCS: usize = 8_192;
/// Minimum eligible small functions required before the live `-O3` pipeline pays a cold shader build.
pub const MIN_PIPELINE_BATCH: usize = 4_096;
/// Minimum eligible small functions once the Metal library & PSOs are already warm (`~0 ms` build cost).
pub const MIN_WARM_PIPELINE_BATCH: usize = 1_024;
/// Minimum batch size before `pack`/`unpack` fan out across `concorde_cpu::shared_pool()`.
const PAR_PACK_THRESHOLD: usize = 256;

/// Codegen status codes written to [`FlatCodegenDesc::status`].
pub const CODEGEN_STATUS_OK: u32 = 0;
pub const CODEGEN_STATUS_INELIGIBLE: u32 = 1;
pub const CODEGEN_STATUS_SPILL: u32 = 2;
pub const CODEGEN_STATUS_OVERFLOW: u32 = 3;

const ALLOC_GPRS: u8 = 14; // x0..=x13 caller-saved ABI/allocatable; x14/x15/x16 are scratch
const ALLOC_CALLER_MASK: u32 = 0x0000_3FFF; // x0..=x13
const ALLOC_CALLEE_MASK: u32 = 0x01F8_0000; // x19..=x24 (3 Darwin callee-saved pairs)
const ALLOC_ALL_MASK: u32 = ALLOC_CALLER_MASK | ALLOC_CALLEE_MASK;
const MAX_PHYS_GPR: u8 = 25;
const TMP0: u32 = 14;
const TMP1: u32 = 15;
const TMP2: u32 = 16;

// Packed metadata inside `FlatCodegenDesc::clobber_mask`:
// bits 0..19 = caller-saved GPR clobber mask (x0..=x18), bits 24..27 = saved callee-saved pair mask
// (x19_20, x21_22, x23_24), bit 27 = `has_tail_call` (forces IPRA `RegSet::ALL` in `lib.rs`).
const CG_CLOBBER_GPR_MASK: u32 = 0x0007_FFFF;
const CG_SAVED_PAIR_SHIFT: u32 = 24;
const CG_HAS_TAIL_CALL_BIT: u32 = 1 << 27;

const FIXUP_B26: u8 = 0;
const FIXUP_B19: u8 = 1;
const FIXUP_B14: u8 = 2;

const INVALID_VAL: u16 = u16::MAX;
const INVALID_POS: u16 = u16::MAX;
const INVALID_BB: u8 = u8::MAX;
const TG_SIZE: usize = 64;

// --- FlatInst opcodes (shared identically between Rust and MSL) ---
const OP_CONST: u8 = 0;
const OP_COPY: u8 = 1;
const OP_PARAM: u8 = 2;
const OP_STACK_ADDR: u8 = 3;
const OP_GLOBAL_ADDR: u8 = 4;
const OP_PARAM_ADDR: u8 = 5;
const OP_INT_BIN: u8 = 6;
const OP_INT_BIN_IMM: u8 = 7;
const OP_INT_UN: u8 = 8;
const OP_ICMP: u8 = 9;
const OP_ICMP_IMM: u8 = 10;
const OP_SELECT: u8 = 11;
const OP_ZEXT: u8 = 12;
const OP_SEXT: u8 = 13;
const OP_TRUNC: u8 = 14;
const OP_BITCAST: u8 = 15;
const OP_PTR_IDX: u8 = 16;
const OP_LOAD: u8 = 17;
const OP_LOAD_IDX: u8 = 18;
const OP_STORE: u8 = 19;
const OP_STORE_IDX: u8 = 20;
const OP_SLOT_LOAD: u8 = 21;
const OP_SLOT_STORE: u8 = 22;
const OP_MADD: u8 = 23;
const OP_ATOMIC_LOAD: u8 = 24;
const OP_ATOMIC_STORE: u8 = 25;
const OP_FENCE: u8 = 26;
const OP_MEMCPY: u8 = 27;
const OP_SLOT_COPY: u8 = 28;
const OP_INT_OVF: u8 = 29;

// --- FlatInst flags ---
const INST_FLAG_DEAD: u32 = 1 << 0;
const INST_FLAG_SIDE_EFFECT: u32 = 1 << 1;

// --- FlatPhi flags ---
const PHI_FLAG_DEAD: u8 = 1 << 0;
const PHI_FLAG_FOLDED_CONST: u8 = 1 << 1;

// --- FlatBlock terminator kinds ---
const TERM_JUMP: u8 = 0;
const TERM_BR_IF: u8 = 1;
const TERM_BR_ICMP: u8 = 2;
const TERM_BR_ICMP_IMM: u8 = 3;
const TERM_RET: u8 = 4;
const TERM_TRAP: u8 = 5;
const TERM_UNREACHABLE: u8 = 6;
const TERM_TAIL_CALL: u8 = 7;

// --- TailCall target kinds stored in `FlatBlock::term_op` ---
const TC_DIRECT: u8 = 0;
const TC_EXT: u8 = 1;
const TC_INDIRECT: u8 = 2;

// --- FlatBlock flags ---
const BB_FLAG_COLD: u8 = 1 << 0;
/// Set on block 0 of a packed Phase-3 codegen function when any `GlobalAddr` or direct/ext `TailCall` reloc exists.
const BB_FLAG_HAS_RELOC: u8 = 1 << 1;
/// Set on block 0 when targeting Linux ARM64 ELF (`TailCall::Ext` emits 3-word `adrp+ldr+br` instead of macOS `b`).
const BB_FLAG_LINUX_EXT_TAIL: u8 = 1 << 2;

// --- Compact GlobalKind tag stored in high 32 bits of `FlatInst::aux` ---
const GK_DATA: u32 = 0;
const GK_RODATA: u32 = 1;
const GK_FUNC: u32 = 2;
const GK_EXT_DATA_GOT: u32 = 3;
const GK_TLS: u32 = 4;

/// Per-function descriptor in a [`FlatSsaBatch`] (32 bytes = `2 × uint4`, 16-byte aligned, zero padding).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlatFnDesc {
    pub inst_off: u32,
    pub inst_len: u32,
    pub bb_off: u32,
    pub bb_len: u32,
    pub phi_off: u32,
    pub phi_len: u32,
    pub val_off: u32,
    pub val_len: u32,
}

/// Per-basic-block descriptor in a [`FlatSsaBatch`] (80 bytes = `5 × uint4`, 16-byte aligned, zero padding).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlatBlock {
    pub term_imm: u64,
    pub inst_off: u32,
    pub inst_len: u32,
    pub phi_off: u32,
    pub phi_len: u32,
    pub term_kind: u8,
    pub term_ty: u8,
    pub term_op: u8,
    pub ret_len: u8,
    pub succ0: u8,
    pub succ1: u8,
    pub reachable: u8,
    pub flags: u8,
    pub term_a: u16,
    pub term_b: u16,
    pub loop_depth: u16,
    pub _pad: u16,
    pub ret_vals: [u16; MAX_RETS],
    pub ret_regs: [u16; MAX_RETS],
    pub ret_tys: [u8; MAX_RETS],
}

/// Flat 32-byte (`2 × uint4`) coalesced POD instruction (16-byte aligned, zero padding).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlatInst {
    pub imm: u64,
    pub aux: u64,
    pub flags: u32,
    pub dst: u16,
    pub a: u16,
    pub b: u16,
    pub c: u16,
    pub opcode: u8,
    pub subop: u8,
    pub ty: u8,
    pub src_ty: u8,
}

/// Flat 32-byte (`2 × uint4`) coalesced POD `Phi` node (16-byte aligned, `MAX_PHI_ARGS = 6`, zero implicit padding).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlatPhi {
    pub folded_const: u64,
    pub arg_val: [u16; MAX_PHI_ARGS],
    pub dst: u16,
    pub pred_bb: [u8; MAX_PHI_ARGS],
    pub ty: u8,
    pub n_args: u8,
    pub flags: u8,
    pub _pad: u8,
}

/// Per-function optimization counters emitted by the GPU/CPU passes (32 bytes = `2 × uint4`, 16-byte aligned).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlatOptStats {
    pub consts_folded: u32,
    pub insts_simplified: u32,
    pub insts_killed: u32,
    pub branches_folded: u32,
    pub phis_folded: u32,
    pub changed: u32,
    pub _pad: [u32; 2],
}

/// Per-function ARM64 machine-code output descriptor emitted by `arm64_codegen_small_fns` (16 bytes = `1 × uint4`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlatCodegenDesc {
    pub word_off: u32,
    pub word_len: u32,
    pub clobber_mask: u32,
    pub status: u32,
}

const _: () = {
    assert!(std::mem::size_of::<FlatFnDesc>() == 32 && std::mem::align_of::<FlatFnDesc>() == 16);
    assert!(std::mem::size_of::<FlatBlock>() == 80 && std::mem::align_of::<FlatBlock>() == 16);
    assert!(std::mem::size_of::<FlatInst>() == 32 && std::mem::align_of::<FlatInst>() == 16);
    assert!(std::mem::size_of::<FlatPhi>() == 32 && std::mem::align_of::<FlatPhi>() == 16);
    assert!(std::mem::size_of::<FlatOptStats>() == 32 && std::mem::align_of::<FlatOptStats>() == 16);
    assert!(std::mem::size_of::<FlatCodegenDesc>() == 16 && std::mem::align_of::<FlatCodegenDesc>() == 16);
};

/// Summary telemetry for a batched small-function optimization run.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuBatchReport {
    pub total_fns: usize,
    pub eligible_fns: usize,
    pub used_gpu: bool,
    pub pack_ms: f64,
    pub exec_ms: f64,
    pub unpack_ms: f64,
    pub total_ms: f64,
    pub consts_folded: u64,
    pub insts_simplified: u64,
    pub insts_killed: u64,
    pub branches_folded: u64,
    pub phis_folded: u64,
    pub fns_changed: u64,
}

/// Result of [`optimize_small_fns_pipeline`] for direct Stage 3 wiring in `concorde-opt/src/lib.rs`.
#[derive(Clone, Debug, Default)]
pub struct GpuBatchPipelineResult {
    pub report: GpuBatchReport,
    /// Indexed by `fid` (`0..fns.len()`): `true` if `fid` was optimized by the GPU batch pass.
    pub gpu_optimized: Vec<bool>,
    /// Indexed by `fid` (`0..fns.len()`): `true` if `fid` is pure acyclic with zero slots, memory ops,
    /// calls, traps, or globals so Stage 3 CPU can skip redundant multi-round `sccp`/`mem_opt`/`loop_opt`.
    pub pure_complete: Vec<bool>,
}

/// Summary telemetry for a batched ARM64 GPU leaf codegen run (`arm64_codegen_small_fns`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuCodegenReport {
    pub total_fns: usize,
    pub eligible_fns: usize,
    pub compiled_fns: usize,
    pub spilled_fns: usize,
    pub overflow_fns: usize,
    pub total_words: u64,
    pub used_gpu: bool,
    pub pack_ms: f64,
    pub exec_ms: f64,
    pub unpack_ms: f64,
    pub total_ms: f64,
}

/// Result of [`codegen_small_leaf_fns_pipeline`] for direct Stage 5 wiring in `concorde-opt/src/lib.rs`.
#[derive(Clone, Debug, Default)]
pub struct GpuCodegenPipelineResult {
    pub report: GpuCodegenReport,
    /// `(fid, NativeFn, clobber_gpr_mask, has_tail_call)` for every function compiled cleanly on GPU.
    /// When `has_tail_call` is `true`, callers must publish `ipra::RegSet::ALL` (callee clobbers unknown).
    pub compiled: Vec<(usize, NativeFn, u32, bool)>,
}

/// Reusable unified-memory scratch buffers for zero-allocation repeated GPU batch dispatches.
#[derive(Default)]
pub struct ScratchBatch {
    fns: Option<GpuBuffer<FlatFnDesc>>,
    blocks: Option<GpuBuffer<FlatBlock>>,
    insts: Option<GpuBuffer<FlatInst>>,
    phis: Option<GpuBuffer<FlatPhi>>,
    val_tys: Option<GpuBuffer<u8>>,
    stats: Option<GpuBuffer<FlatOptStats>>,
    cg_descs: Option<GpuBuffer<FlatCodegenDesc>>,
    cg_words: Option<GpuBuffer<u32>>,
    cg_work_cursor: Option<GpuBuffer<u32>>,
    orig_indices: Vec<usize>,
    pure_flags: Vec<bool>,
    n_fns: usize,
    n_blocks: usize,
    n_insts: usize,
    n_phis: usize,
    n_vals: usize,
}

impl ScratchBatch {
    /// Number of packed functions currently active in this scratch batch.
    #[inline]
    pub fn num_fns(&self) -> usize {
        self.n_fns
    }

    /// True if zero eligible functions are currently packed.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n_fns == 0
    }

    fn ensure_opt_buffers(
        &mut self,
        ctx: &MetalContext,
        n_fns: usize,
        n_blocks: usize,
        n_insts: usize,
        n_phis: usize,
        n_vals: usize,
    ) -> Result<(), String> {
        ensure_cap(&mut self.fns, ctx, n_fns.max(1))?;
        ensure_cap(&mut self.blocks, ctx, n_blocks.max(1))?;
        ensure_cap(&mut self.insts, ctx, n_insts.max(1))?;
        ensure_cap(&mut self.phis, ctx, n_phis.max(1))?;
        ensure_cap(&mut self.val_tys, ctx, n_vals.max(1))?;
        ensure_cap(&mut self.stats, ctx, n_fns.max(1))?;
        self.n_fns = n_fns;
        self.n_blocks = n_blocks;
        self.n_insts = n_insts;
        self.n_phis = n_phis;
        self.n_vals = n_vals;
        Ok(())
    }

    fn ensure_codegen_buffers(&mut self, ctx: &MetalContext, n_fns: usize) -> Result<(), String> {
        ensure_cap(&mut self.cg_descs, ctx, n_fns.max(1))?;
        ensure_cap(&mut self.cg_words, ctx, n_fns.max(1).saturating_mul(MAX_CODEGEN_WORDS))?;
        ensure_cap(&mut self.cg_work_cursor, ctx, 1)?;
        Ok(())
    }

    /// Sums per-function optimization counters across `0..self.n_fns`.
    pub fn aggregate_stats(&self) -> (u64, u64, u64, u64, u64, u64) {
        let Some(ref stats) = self.stats else {
            return (0, 0, 0, 0, 0, 0);
        };
        let mut cf = 0u64;
        let mut simp = 0u64;
        let mut kill = 0u64;
        let mut br = 0u64;
        let mut phi = 0u64;
        let mut chg = 0u64;
        for s in &stats.as_slice()[..self.n_fns] {
            cf += s.consts_folded as u64;
            simp += s.insts_simplified as u64;
            kill += s.insts_killed as u64;
            br += s.branches_folded as u64;
            phi += s.phis_folded as u64;
            chg += u64::from(s.changed != 0);
        }
        (cf, simp, kill, br, phi, chg)
    }
}

/// Standalone unified-memory output buffers for `arm64_codegen_small_fns`.
pub struct FlatCodegenOut {
    pub descs: GpuBuffer<FlatCodegenDesc>,
    pub words: GpuBuffer<u32>,
}

struct DisjointPtr<T>(*mut T);
// SAFETY: Callers index strictly disjoint ranges per worker thread inside `shared_pool().for_each_claimed`.
unsafe impl<T: Send> Sync for DisjointPtr<T> {}
unsafe impl<T: Send> Send for DisjointPtr<T> {}

impl<T> DisjointPtr<T> {
    #[inline]
    fn new(slice: &mut [T]) -> Self {
        Self(slice.as_mut_ptr())
    }

    #[inline]
    unsafe fn write(&self, idx: usize, val: T) {
        // SAFETY: caller guarantees `idx` is in-bounds and uniquely owned by this worker.
        unsafe {
            self.0.add(idx).write(val);
        }
    }

    #[inline]
    unsafe fn get_mut(&self, idx: usize) -> &mut T {
        // SAFETY: caller guarantees `idx` is in-bounds and uniquely owned by this worker.
        unsafe { &mut *self.0.add(idx) }
    }
}

struct GpuBatchSession {
    ctx: MetalContext,
    scratch: ScratchBatch,
    opt_warm: bool,
    cg_warm: bool,
}

thread_local! {
    static THREAD_SESSION: RefCell<Option<GpuBatchSession>> = const { RefCell::new(None) };
}

fn with_gpu_session<R>(f: impl FnOnce(&mut GpuBatchSession) -> Result<R, String>) -> Result<R, String> {
    THREAD_SESSION.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            let mut ctx = MetalContext::empty()?;
            if ctx.has_device() {
                register(&mut ctx)?;
            }
            *slot = Some(GpuBatchSession { ctx, scratch: ScratchBatch::default(), opt_warm: false, cg_warm: false });
        }
        f(slot.as_mut().expect("session initialized"))
    })
}

fn session_opt_warm() -> bool {
    THREAD_SESSION.with(|cell| cell.borrow().as_ref().is_some_and(|s| s.opt_warm))
}

fn session_cg_warm() -> bool {
    THREAD_SESSION.with(|cell| cell.borrow().as_ref().is_some_and(|s| s.cg_warm))
}

/// Handle to an asynchronously committed Metal GPU small-function optimization batch (`P1-3`).
///
/// While an `InFlightGpuBatch` is live, the Apple Silicon GPU executes `sccp_const_fold`,
/// `instcombine`, and `dce_liveness` in hardware **concurrently** with the CPU P-cores running
/// Stage 3 on big/cyclic functions (`!batch.gpu_claimed()[fid]`). Call [`finish_small_fns_gpu`]
/// once the CPU loop completes to wait (if still running), release `concorde-gpu.lock`, and
/// parallel-unpack modified functions back into `fns`.
pub struct InFlightGpuBatch {
    pending: Option<PendingBatch>,
    gpu_claimed: Vec<bool>,
    pure_complete: Vec<bool>,
    n_total: usize,
    eligible_fns: usize,
    pack_ms: f64,
    t_total: Instant,
}

impl InFlightGpuBatch {
    /// Indexed by `fid` (`0..fns.len()`): `true` for every function currently executing on Metal GPU.
    /// Stage 3 CPU workers skip `gpu_claimed[fid]` during the concurrent pass.
    #[inline]
    pub fn gpu_claimed(&self) -> &[bool] {
        &self.gpu_claimed
    }

    /// Indexed by `fid` (`0..fns.len()`): `true` for pure acyclic functions (zero slots/mem/calls/
    /// traps/globals) that need at most a single lightweight post-GPU cleanup pass on CPU.
    #[inline]
    pub fn pure_complete(&self) -> &[bool] {
        &self.pure_complete
    }

    /// Number of eligible functions currently executing on the GPU in this batch.
    #[inline]
    pub fn num_fns(&self) -> usize {
        self.eligible_fns
    }
}

impl Drop for InFlightGpuBatch {
    fn drop(&mut self) {
        if let Some(pending) = self.pending.take() {
            let _ = pending.wait();
            concorde_gpu::release_lock_when_idle();
        }
    }
}

/// Unified-memory SoA container holding a batch of eligible small acyclic functions.
///
/// Backed by `concorde_gpu::GpuBuffer<T>` (`MTLStorageModeShared` on Apple Silicon — zero
/// CPU<->GPU copy; 16-KiB page-aligned host memory on host-only fallback contexts).
pub struct FlatSsaBatch {
    pub fns: GpuBuffer<FlatFnDesc>,
    pub blocks: GpuBuffer<FlatBlock>,
    pub insts: GpuBuffer<FlatInst>,
    pub phis: GpuBuffer<FlatPhi>,
    pub val_tys: GpuBuffer<u8>,
    pub stats: GpuBuffer<FlatOptStats>,
    /// Indices into the caller's `&mut [SsaFn]` slice corresponding to `fns[0..num_fns]`.
    pub orig_indices: Vec<usize>,
}

impl FlatSsaBatch {
    /// Number of packed eligible functions in this batch.
    #[inline]
    pub fn num_fns(&self) -> usize {
        self.orig_indices.len()
    }

    /// True if zero eligible functions were packed.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.orig_indices.is_empty()
    }

    /// Sums per-function counters from `self.stats`.
    pub fn aggregate_stats(&self) -> (u64, u64, u64, u64, u64, u64) {
        let mut cf = 0u64;
        let mut simp = 0u64;
        let mut kill = 0u64;
        let mut br = 0u64;
        let mut phi = 0u64;
        let mut chg = 0u64;
        for s in self.stats.as_slice() {
            cf += s.consts_folded as u64;
            simp += s.insts_simplified as u64;
            kill += s.insts_killed as u64;
            br += s.branches_folded as u64;
            phi += s.phis_folded as u64;
            chg += u64::from(s.changed != 0);
        }
        (cf, simp, kill, br, phi, chg)
    }
}

/// Split Metal library specification for the 3 P1-3 small-function optimizer kernels.
pub const SPEC_OPT: LibrarySpec<'static> = LibrarySpec {
    label: "concorde-opt/gpu_batch_opt",
    sources: &[
        ("gpu_batch_common.metal", GPU_BATCH_COMMON_METAL),
        ("gpu_batch_opt.metal", GPU_BATCH_OPT_METAL),
    ],
    kernels: &["sccp_const_fold", "instcombine", "dce_liveness"],
};

/// Split Metal library specification for the P1-3 Phase-3 ARM64 machine-code generator kernels.
pub const SPEC_CODEGEN: LibrarySpec<'static> = LibrarySpec {
    label: "concorde-opt/gpu_batch_codegen",
    sources: &[
        ("gpu_batch_common.metal", GPU_BATCH_COMMON_METAL),
        ("gpu_batch_codegen.metal", GPU_BATCH_CODEGEN_METAL),
    ],
    kernels: &["arm64_codegen_small_fns", "arm64_codegen_small_fns_ws"],
};

/// Combined Metal library specification alias (`SPEC_OPT` for callers referencing `gpu_batch::SPEC`).
pub const SPEC: LibrarySpec<'static> = SPEC_OPT;

/// Registers both split P1-3 Metal compute libraries lazily with `ctx`. Idempotent.
pub fn register(ctx: &mut MetalContext) -> Result<(), String> {
    ctx.declare_libraries(&[SPEC_OPT, SPEC_CODEGEN])
}

/// Starts compiling `SPEC_OPT` and `SPEC_CODEGEN` asynchronously on `concorde-gpu` background boot
/// threads (non-blocking, `< 0.01 ms`). Call [`prewarm_async_for_module`] from the live optimizer
/// driver so small single-shot crates (`n_funcs < MIN_PREWARM_FUNCS`) pay zero shader compile tax.
pub fn prewarm_async() {
    if !gpu_batch_pipeline_enabled() {
        return;
    }
    if gpu_codegen_pipeline_enabled() {
        concorde_gpu::boot::prewarm(&[SPEC_OPT, SPEC_CODEGEN]);
    } else {
        concorde_gpu::boot::prewarm(&[SPEC_OPT]);
    }
}

/// Module-size-gated version of [`prewarm_async`] for Stage 1 of `optimize_module_with_hook`.
///
/// Skips background Metal shader compilation on small modules (`n_funcs < MIN_PREWARM_FUNCS`) so
/// `MTLCompilerService` never contends with CPU P-cores on sub-second builds, while large builds
/// (`rustc-main`, `syn`, `splat-workbench`) overlap shader warmup behind Stage 1+2 for `0 ms` cost.
pub fn prewarm_async_for_module(n_funcs: usize) {
    if n_funcs >= MIN_PREWARM_FUNCS {
        prewarm_async();
    }
}

#[inline]
fn effective_opt_min_batch() -> usize {
    if session_opt_warm() || concorde_gpu::boot::is_spec_ready(&SPEC_OPT) {
        MIN_WARM_PIPELINE_BATCH
    } else {
        MIN_PIPELINE_BATCH
    }
}

#[inline]
fn effective_cg_min_batch() -> usize {
    if session_cg_warm() || concorde_gpu::boot::is_spec_ready(&SPEC_CODEGEN) {
        MIN_WARM_PIPELINE_BATCH
    } else {
        MIN_PIPELINE_BATCH
    }
}

/// Returns `false` when `CONCORDE_UNITS` disables GPU execution (`no-gpu`).
pub fn gpu_enabled() -> bool {
    if !concorde_cpu::Capabilities::global().has_gpu() {
        return false;
    }
    match std::env::var("CONCORDE_UNITS") {
        Ok(val) => !val.split(',').any(|tok| tok.trim() == "no-gpu"),
        Err(_) => true,
    }
}

/// Returns `true` when the live `-O3` GPU batch optimization pipeline is enabled.
///
/// Honors `CONCORDE_NO_GPU_BATCH=1`, `CONCORDE_GPU_BATCH=0|off|false|no`, and `CONCORDE_UNITS=no-gpu`.
pub fn gpu_batch_pipeline_enabled() -> bool {
    if !gpu_enabled() || std::env::var_os("CONCORDE_NO_GPU_BATCH").is_some() {
        return false;
    }
    if let Ok(v) = std::env::var("CONCORDE_GPU_BATCH") {
        let s = v.trim();
        if matches!(s, "0" | "off" | "false" | "no" | "OFF" | "FALSE" | "NO") {
            return false;
        }
    }
    true
}

/// Returns `true` when the live GPU ARM64 straight-line leaf codegen pipeline is enabled.
///
/// Honors `CONCORDE_NO_GPU_CODEGEN=1` in addition to [`gpu_batch_pipeline_enabled`].
pub fn gpu_codegen_pipeline_enabled() -> bool {
    gpu_batch_pipeline_enabled() && std::env::var_os("CONCORDE_NO_GPU_CODEGEN").is_none()
}

// --- Enum encoding helpers ---

#[inline]
fn encode_ty(ty: Ty) -> u8 {
    ty as u8
}

#[inline]
fn decode_ty(code: u8) -> Ty {
    match code {
        0 => Ty::I8,
        1 => Ty::I16,
        2 => Ty::I32,
        3 => Ty::I64,
        4 => Ty::I128,
        5 => Ty::F32,
        6 => Ty::F64,
        7 => Ty::Ptr,
        8 => Ty::V128,
        _ => Ty::I64,
    }
}

#[inline]
fn ty_is_scalar_gpr(code: u8) -> bool {
    matches!(code, 0 | 1 | 2 | 3 | 7)
}

#[inline]
fn ty_bits(code: u8) -> u32 {
    match code {
        0 => 8,
        1 => 16,
        2 | 5 => 32,
        _ => 64,
    }
}

#[inline]
fn ty_mask(code: u8) -> u64 {
    match code {
        0 => 0xFF,
        1 => 0xFFFF,
        2 | 5 => 0xFFFF_FFFF,
        _ => u64::MAX,
    }
}

#[inline]
fn encode_abi_reg(reg: AbiReg) -> Option<u16> {
    match reg {
        AbiReg::Gpr(r) => Some(r as u16),
        AbiReg::GprSext(r) => Some(0x0100 | (r as u16)),
        AbiReg::Fpr(r) => Some(0x0200 | (r as u16)),
        AbiReg::Stack { off, packed } if off < 0x3FFF => {
            let p = if packed { 0x4000 } else { 0 };
            Some(0x8000 | p | (off as u16))
        }
        AbiReg::Stack { .. } => None,
    }
}

#[inline]
fn decode_abi_reg(code: u16) -> AbiReg {
    if code & 0x8000 != 0 {
        let packed = (code & 0x4000) != 0;
        let off = (code & 0x3FFF) as u32;
        AbiReg::Stack { off, packed }
    } else {
        match code >> 8 {
            0 => AbiReg::Gpr((code & 0xFF) as u8),
            1 => AbiReg::GprSext((code & 0xFF) as u8),
            _ => AbiReg::Fpr((code & 0xFF) as u8),
        }
    }
}

#[inline]
fn encode_int_bin(op: IntBinOp) -> u8 {
    match op {
        IntBinOp::Add => 0,
        IntBinOp::Sub => 1,
        IntBinOp::Mul => 2,
        IntBinOp::UDiv => 3,
        IntBinOp::SDiv => 4,
        IntBinOp::URem => 5,
        IntBinOp::SRem => 6,
        IntBinOp::And => 7,
        IntBinOp::Or => 8,
        IntBinOp::Xor => 9,
        IntBinOp::Shl => 10,
        IntBinOp::LShr => 11,
        IntBinOp::AShr => 12,
        IntBinOp::MulHU => 13,
        IntBinOp::MulHS => 14,
        IntBinOp::Ror => 15,
    }
}

#[inline]
fn decode_int_bin(code: u8) -> IntBinOp {
    match code {
        0 => IntBinOp::Add,
        1 => IntBinOp::Sub,
        2 => IntBinOp::Mul,
        3 => IntBinOp::UDiv,
        4 => IntBinOp::SDiv,
        5 => IntBinOp::URem,
        6 => IntBinOp::SRem,
        7 => IntBinOp::And,
        8 => IntBinOp::Or,
        9 => IntBinOp::Xor,
        10 => IntBinOp::Shl,
        11 => IntBinOp::LShr,
        12 => IntBinOp::AShr,
        13 => IntBinOp::MulHU,
        14 => IntBinOp::MulHS,
        _ => IntBinOp::Ror,
    }
}

#[inline]
fn encode_int_un(op: IntUnOp) -> u8 {
    match op {
        IntUnOp::Neg => 0,
        IntUnOp::Not => 1,
        IntUnOp::Clz => 2,
        IntUnOp::Rbit => 3,
        IntUnOp::Bswap => 4,
        IntUnOp::Popcnt => 5,
    }
}

#[inline]
fn decode_int_un(code: u8) -> IntUnOp {
    match code {
        0 => IntUnOp::Neg,
        1 => IntUnOp::Not,
        2 => IntUnOp::Clz,
        3 => IntUnOp::Rbit,
        4 => IntUnOp::Bswap,
        _ => IntUnOp::Popcnt,
    }
}

#[inline]
fn encode_icmp(op: ICmpOp) -> u8 {
    match op {
        ICmpOp::Eq => 0,
        ICmpOp::Ne => 1,
        ICmpOp::ULt => 2,
        ICmpOp::ULe => 3,
        ICmpOp::UGt => 4,
        ICmpOp::UGe => 5,
        ICmpOp::SLt => 6,
        ICmpOp::SLe => 7,
        ICmpOp::SGt => 8,
        ICmpOp::SGe => 9,
    }
}

#[inline]
fn decode_icmp(code: u8) -> ICmpOp {
    match code {
        0 => ICmpOp::Eq,
        1 => ICmpOp::Ne,
        2 => ICmpOp::ULt,
        3 => ICmpOp::ULe,
        4 => ICmpOp::UGt,
        5 => ICmpOp::UGe,
        6 => ICmpOp::SLt,
        7 => ICmpOp::SLe,
        8 => ICmpOp::SGt,
        _ => ICmpOp::SGe,
    }
}

#[inline]
fn encode_global_kind(kind: GlobalKind) -> u64 {
    let (tag, id) = match kind {
        GlobalKind::Data(x) => (GK_DATA, x),
        GlobalKind::Rodata(x) => (GK_RODATA, x),
        GlobalKind::Func(x) => (GK_FUNC, x),
        GlobalKind::ExtDataGot(x) => (GK_EXT_DATA_GOT, x),
        GlobalKind::Tls(x) => (GK_TLS, x),
    };
    ((tag as u64) << 32) | (id as u64)
}

#[inline]
fn decode_global_kind(aux: u64) -> GlobalKind {
    let tag = (aux >> 32) as u32;
    let id = aux as u32;
    match tag {
        GK_DATA => GlobalKind::Data(id),
        GK_RODATA => GlobalKind::Rodata(id),
        GK_FUNC => GlobalKind::Func(id),
        GK_EXT_DATA_GOT => GlobalKind::ExtDataGot(id),
        _ => GlobalKind::Tls(id),
    }
}

/// Checks whether a single `Inst` is representable in the GPU Flat-SoA IR.
fn inst_eligible(inst: &Inst) -> bool {
    match *inst {
        Inst::Const { ty, .. } | Inst::Copy { ty, .. } => ty.is_scalar_gpr() || ty.is_float(),
        Inst::Param { ty, reg, .. } => {
            (ty.is_scalar_gpr() || ty.is_float()) && encode_abi_reg(reg).is_some()
        }
        Inst::StackAddr { .. } | Inst::GlobalAddr { .. } | Inst::ParamAddr { .. } => true,
        Inst::IntBin { ty, .. } | Inst::IntBinImm { ty, .. } | Inst::IntUn { ty, .. } => {
            ty.is_scalar_gpr()
        }
        Inst::ICmp { ty, .. } | Inst::ICmpImm { ty, .. } => ty.is_scalar_gpr(),
        Inst::Select { ty, .. } => ty.is_scalar_gpr() || ty.is_float(),
        Inst::ZExt { dst_ty, src_ty, .. }
        | Inst::SExt { dst_ty, src_ty, .. }
        | Inst::Trunc { dst_ty, src_ty, .. } => dst_ty.is_scalar_gpr() && src_ty.is_scalar_gpr(),
        Inst::Bitcast { dst_ty, .. } => dst_ty.is_scalar_gpr() || dst_ty.is_float(),
        Inst::PtrIdx { .. } => true,
        Inst::Load { ty, .. }
        | Inst::LoadIdx { ty, .. }
        | Inst::Store { ty, .. }
        | Inst::StoreIdx { ty, .. }
        | Inst::SlotLoad { ty, .. }
        | Inst::SlotStore { ty, .. } => ty.is_scalar_gpr() || ty.is_float(),
        _ => false,
    }
}

/// Checks whether a `Terminator` is representable and strictly forward-DAG (`succ > bb_idx`).
fn term_eligible(term: &Terminator, bb_idx: usize, n_blocks: usize) -> bool {
    match term {
        Terminator::Jump(b) => {
            let s = b.index();
            s > bb_idx && s < n_blocks
        }
        Terminator::BrIf { then_bb, else_bb, .. } => {
            let t = then_bb.index();
            let e = else_bb.index();
            t > bb_idx && t < n_blocks && e > bb_idx && e < n_blocks
        }
        Terminator::BrICmp { ty, then_bb, else_bb, .. }
        | Terminator::BrICmpImm { ty, then_bb, else_bb, .. } => {
            let t = then_bb.index();
            let e = else_bb.index();
            ty.is_scalar_gpr() && t > bb_idx && t < n_blocks && e > bb_idx && e < n_blocks
        }
        Terminator::Ret(vals) => {
            vals.len() <= MAX_RETS
                && vals.iter().all(|&(reg, ty, _)| {
                    (ty.is_scalar_gpr() || ty.is_float()) && encode_abi_reg(reg).is_some()
                })
        }
        Terminator::Trap | Terminator::Unreachable => true,
        Terminator::Switch { .. } | Terminator::TailCall { .. } => false,
    }
}

#[inline]
fn inst_is_pure_complete(inst: &Inst) -> bool {
    !matches!(
        *inst,
        Inst::StackAddr { .. }
            | Inst::GlobalAddr { .. }
            | Inst::ParamAddr { .. }
            | Inst::PtrIdx { .. }
            | Inst::Load { .. }
            | Inst::LoadIdx { .. }
            | Inst::Store { .. }
            | Inst::StoreIdx { .. }
            | Inst::SlotLoad { .. }
            | Inst::SlotStore { .. }
    )
}

/// Fused single-pass eligibility + count scan returning `(bb_len, inst_len, phi_len, val_len, pure_complete)`.
fn count_eligible(f: &SsaFn) -> Option<(u32, u32, u32, u32, bool)> {
    let n_blocks = f.blocks.len();
    if n_blocks == 0 || n_blocks > MAX_BLOCKS {
        return None;
    }
    let n_vals = f.val_ty.len();
    if n_vals == 0 || n_vals > MAX_VALS {
        return None;
    }
    let mut pure_complete = f.slots.iter().all(|s| s.dead);
    let mut total_insts = 0usize;
    let mut total_phis = 0usize;
    for (bb_idx, bb) in f.blocks.iter().enumerate() {
        total_insts += bb.insts.len();
        total_phis += bb.phis.len();
        if total_insts > MAX_INSTS || total_phis > MAX_PHIS {
            return None;
        }
        if !term_eligible(&bb.term, bb_idx, n_blocks) {
            return None;
        }
        if matches!(bb.term, Terminator::Trap | Terminator::Unreachable) {
            pure_complete = false;
        }
        for phi in &bb.phis {
            if phi.args.len() > MAX_PHI_ARGS || (!phi.ty.is_scalar_gpr() && !phi.ty.is_float()) {
                return None;
            }
            if phi.dst.index() >= n_vals {
                return None;
            }
            for &(pred, v) in &phi.args {
                if pred.index() >= bb_idx || v.index() >= n_vals {
                    return None;
                }
            }
        }
        for inst in &bb.insts {
            if !inst_eligible(inst) {
                return None;
            }
            if pure_complete && !inst_is_pure_complete(inst) {
                pure_complete = false;
            }
            let mut ok = true;
            inst.for_each_def(|v| {
                if v.index() >= n_vals {
                    ok = false;
                }
            });
            inst.for_each_use(|v| {
                if v.index() >= n_vals {
                    ok = false;
                }
            });
            if !ok {
                return None;
            }
        }
        let mut ok = true;
        bb.term.for_each_use(|v| {
            if v.index() >= n_vals {
                ok = false;
            }
        });
        if !ok {
            return None;
        }
    }
    Some((n_blocks as u32, total_insts as u32, total_phis as u32, n_vals as u32, pure_complete))
}

/// Returns `true` if `f` is a small, strictly-acyclic function eligible for P1-3 GPU batching.
pub fn is_eligible(f: &SsaFn) -> bool {
    count_eligible(f).is_some()
}

/// Zero-heap-alloc open-addressing map compacting referenced `Val` IDs into dense `0..MAX_CG_VALS`.
struct DenseValMap {
    keys: [u32; 256],
    vals: [u8; 256],
    orig_vals: [u32; MAX_CG_VALS],
    len: u8,
}

impl DenseValMap {
    #[inline]
    fn new() -> Self {
        Self { keys: [u32::MAX; 256], vals: [0; 256], orig_vals: [0; MAX_CG_VALS], len: 0 }
    }

    #[inline]
    fn intern(&mut self, v: Val, n_fn_vals: usize) -> Option<u16> {
        if v.index() >= n_fn_vals {
            return None;
        }
        let k = v.0;
        let mut slot = ((k.wrapping_mul(0x9E37_79B1)) >> 24) as usize & 255;
        loop {
            let cur = self.keys[slot];
            if cur == k {
                return Some(self.vals[slot] as u16);
            }
            if cur == u32::MAX {
                if (self.len as usize) >= MAX_CG_VALS {
                    return None;
                }
                let id = self.len;
                self.len += 1;
                self.keys[slot] = k;
                self.vals[slot] = id;
                self.orig_vals[id as usize] = k;
                return Some(id as u16);
            }
            slot = (slot + 1) & 255;
        }
    }
}

/// Zero-heap-alloc local stack slot offset table for frameless Phase-3 leaf functions (`<= 64` slots inline).
enum CgSlotOffs {
    Empty,
    Inline([u32; 64]),
    Heap(Vec<u32>),
}

impl CgSlotOffs {
    #[inline]
    fn get(&self, idx: usize) -> u32 {
        match self {
            Self::Empty => 0,
            Self::Inline(arr) => arr[idx],
            Self::Heap(v) => v[idx],
        }
    }
}

struct CgSlotLayout {
    offs: CgSlotOffs,
    frame_bytes: u16,
}

/// Computes exact 16-byte-aligned frameless stack layout over ONLY reachable live slots (`<= MAX_CG_FRAME_BYTES`).
fn compute_cg_slot_layout(f: &SsaFn, topo: &AcyclicTopo) -> Result<CgSlotLayout, CgReject> {
    let n_slots = f.slots.len();
    if n_slots == 0 {
        return Ok(CgSlotLayout { offs: CgSlotOffs::Empty, frame_bytes: 0 });
    }
    let mut used_inline = [false; 64];
    let mut used_heap = if n_slots > 64 { vec![false; n_slots] } else { Vec::new() };
    let used: &mut [bool] = if n_slots <= 64 { &mut used_inline[..n_slots] } else { &mut used_heap };
    let mut any_used = false;

    for new_b in 0..(topo.n_reach as usize) {
        let bb = &f.blocks[topo.order[new_b] as usize];
        for inst in &bb.insts {
            match *inst {
                Inst::StackAddr { slot, .. } | Inst::SlotLoad { slot, .. } | Inst::SlotStore { slot, .. } => {
                    let si = slot.index();
                    if si >= n_slots || f.slots[si].dead {
                        return Err(CgReject::Slots);
                    }
                    used[si] = true;
                    any_used = true;
                }
                Inst::SlotCopy { dst_slot, src_slot, .. } => {
                    for slot in [dst_slot, src_slot] {
                        let si = slot.index();
                        if si >= n_slots || f.slots[si].dead {
                            return Err(CgReject::Slots);
                        }
                        used[si] = true;
                        any_used = true;
                    }
                }
                _ => {}
            }
        }
    }

    if !any_used {
        return Ok(CgSlotLayout { offs: CgSlotOffs::Empty, frame_bytes: 0 });
    }

    let mut cur_off = 0u32;
    let mut offs = if n_slots <= 64 { CgSlotOffs::Inline([0; 64]) } else { CgSlotOffs::Heap(vec![0; n_slots]) };
    let offs_slice: &mut [u32] = match &mut offs {
        CgSlotOffs::Empty => unreachable!(),
        CgSlotOffs::Inline(a) => &mut a[..n_slots],
        CgSlotOffs::Heap(v) => v.as_mut_slice(),
    };

    for (si, s) in f.slots.iter().enumerate() {
        if !used[si] || s.dead || s.size == 0 {
            continue;
        }
        let align = s.align.max(1);
        if align > 16 || !align.is_power_of_two() {
            return Err(CgReject::Slots);
        }
        cur_off = cur_off.checked_next_multiple_of(align).ok_or(CgReject::Slots)?;
        offs_slice[si] = cur_off;
        cur_off = cur_off.checked_add(s.size).ok_or(CgReject::Slots)?;
    }

    let frame_bytes = cur_off.checked_next_multiple_of(16).ok_or(CgReject::Slots)?;
    if frame_bytes > MAX_CG_FRAME_BYTES {
        return Err(CgReject::Slots);
    }
    Ok(CgSlotLayout { offs, frame_bytes: frame_bytes as u16 })
}

/// Reverse-postorder (RPO) layout of reachable blocks in a `1..=MAX_CG_BLOCKS` CFG (acyclic or cyclic).
struct AcyclicTopo {
    order: [u8; MAX_CG_BLOCKS],
    old_to_new: [u8; MAX_CG_BLOCKS],
    n_reach: u8,
}

#[derive(Clone, Copy, Debug)]
enum CgReject {
    Blocks = 0,
    Slots = 1,
    Params = 2,
    Vals = 3,
    Insts = 4,
    Phis = 5,
    Ret = 6,
    Call = 7,
    TailCall = 8,
    Switch = 9,
    GlobalAddr = 10,
    StackAddr = 11,
    Float = 12,
    Simd = 13,
    I128 = 14,
    AtomicRmw = 15,
    IntOvf = 16,
    Other = 17,
}

const NUM_CG_REJECT: usize = 18;

struct CgRejectStats {
    counts: [AtomicUsize; NUM_CG_REJECT],
    eligible: AtomicUsize,
}

impl CgRejectStats {
    fn new() -> Self {
        Self {
            counts: std::array::from_fn(|_| AtomicUsize::new(0)),
            eligible: AtomicUsize::new(0),
        }
    }

    #[inline]
    fn bump(&self, r: CgReject) {
        self.counts[r as usize].fetch_add(1, Ordering::Relaxed);
    }

    fn print(&self, compiled: usize, spilled: usize, overflow: usize, gpu_ms: f64) {
        let names = [
            "blocks>32", "slots", "params", "vals>128", "insts>240", "phis>48", "ret", "call",
            "tail_call", "switch", "global_addr", "stack_addr", "float", "simd", "i128",
            "atomic_rmw", "int_ovf", "other",
        ];
        let mut parts = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let c = self.counts[i].load(Ordering::Relaxed);
            if c > 0 {
                parts.push(format!("{name}={c}"));
            }
        }
        eprintln!(
            "[gpu_cg_stats] eligible={} compiled={} spilled={} overflow={} gpu_ms={gpu_ms:.3} | rejects: {}",
            self.eligible.load(Ordering::Relaxed),
            compiled,
            spilled,
            overflow,
            parts.join(" "),
        );
    }
}

#[inline]
fn cg_gpr_reg(reg: AbiReg) -> Option<u8> {
    match reg {
        AbiReg::Gpr(r) | AbiReg::GprSext(r) if r < ALLOC_GPRS => Some(r),
        _ => None,
    }
}

/// Computes deterministic Reverse Postorder (RPO) over reachable blocks of a `1..=MAX_CG_BLOCKS`
/// CFG (supporting both acyclic DAGs and structured cyclic loops, plus `Terminator::TailCall`).
fn order_cg_blocks(f: &SsaFn) -> Result<AcyclicTopo, CgReject> {
    let n_blocks = f.blocks.len();
    if n_blocks == 0 || n_blocks > MAX_CG_BLOCKS {
        return Err(CgReject::Blocks);
    }
    if !f.blocks[0].phis.is_empty() {
        return Err(CgReject::Phis);
    }

    // Iterative postorder DFS from entry block 0 (pushing succ1 before succ0 so RPO prefers succ0 fallthrough).
    let mut visited: u32 = 1u32;
    let mut stack_bb = [0u8; MAX_CG_BLOCKS];
    let mut stack_next = [0u8; MAX_CG_BLOCKS];
    let mut succs = [[INVALID_BB; 2]; MAX_CG_BLOCKS];
    let mut sp = 1usize;
    let mut post = [0u8; MAX_CG_BLOCKS];
    let mut n_post = 0usize;

    while sp > 0 {
        let top = sp - 1;
        let b = stack_bb[top] as usize;
        let step = stack_next[top];
        if step == 0 {
            match &f.blocks[b].term {
                Terminator::Jump(t) => {
                    let s0 = t.index();
                    if s0 >= n_blocks {
                        return Err(CgReject::Other);
                    }
                    succs[b][0] = s0 as u8;
                }
                Terminator::BrIf { then_bb, else_bb, .. }
                | Terminator::BrICmp { then_bb, else_bb, .. }
                | Terminator::BrICmpImm { then_bb, else_bb, .. } => {
                    let s0 = then_bb.index();
                    let s1 = else_bb.index();
                    if s0 >= n_blocks || s1 >= n_blocks {
                        return Err(CgReject::Other);
                    }
                    succs[b][0] = s0 as u8;
                    if s1 != s0 {
                        succs[b][1] = s1 as u8;
                    }
                }
                Terminator::Ret(_)
                | Terminator::TailCall { .. }
                | Terminator::Trap
                | Terminator::Unreachable => {}
                Terminator::Switch { .. } => return Err(CgReject::Switch),
            }
            stack_next[top] = 1;
            let s1 = succs[b][1];
            if s1 != INVALID_BB && (visited & (1u32 << s1)) == 0 {
                visited |= 1u32 << s1;
                stack_bb[sp] = s1;
                stack_next[sp] = 0;
                sp += 1;
            }
        } else if step == 1 {
            stack_next[top] = 2;
            let s0 = succs[b][0];
            if s0 != INVALID_BB && (visited & (1u32 << s0)) == 0 {
                visited |= 1u32 << s0;
                stack_bb[sp] = s0;
                stack_next[sp] = 0;
                sp += 1;
            }
        } else {
            sp -= 1;
            post[n_post] = b as u8;
            n_post += 1;
        }
    }

    let mut order = [0u8; MAX_CG_BLOCKS];
    let mut old_to_new = [INVALID_BB; MAX_CG_BLOCKS];
    for i in 0..n_post {
        let old_b = post[n_post - 1 - i];
        order[i] = old_b;
        old_to_new[old_b as usize] = i as u8;
    }
    if n_post == 0 || order[0] != 0 {
        return Err(CgReject::Other);
    }
    Ok(AcyclicTopo { order, old_to_new, n_reach: n_post as u8 })
}

#[inline]
fn classify_inst_reject(inst: &Inst) -> CgReject {
    match inst {
        Inst::Call(_) => CgReject::Call,
        Inst::GlobalAddr { .. } => CgReject::GlobalAddr,
        Inst::StackAddr { .. } | Inst::ParamAddr { .. } | Inst::SlotLoad { .. }
        | Inst::SlotStore { .. } | Inst::SlotCopy { .. } => CgReject::StackAddr,
        Inst::FltBin { .. } | Inst::FltUn { .. } | Inst::FCmp { .. } | Inst::IntToFlt { .. }
        | Inst::FltToInt { .. } | Inst::FpExt { .. } | Inst::FpTrunc { .. } => CgReject::Float,
        Inst::VecSplat { .. } | Inst::VecConst { .. } | Inst::VecLoad { .. }
        | Inst::VecStore { .. } | Inst::VecBin { .. } | Inst::VecUn { .. }
        | Inst::VecBsl { .. } | Inst::VecExtract { .. } | Inst::VecInsert { .. }
        | Inst::VecLow { .. } | Inst::VecReduceAdd { .. } | Inst::VecReduce { .. }
        | Inst::VecAnyTrue { .. } | Inst::VecFirstTrue { .. } | Inst::VecExt { .. }
        | Inst::VecTbl { .. } => CgReject::Simd,
        Inst::Const128 { .. } => CgReject::I128,
        Inst::AtomicRmw { .. } | Inst::AtomicCas { .. } => CgReject::AtomicRmw,
        Inst::IntOvf { .. } => CgReject::IntOvf,
        _ => {
            let mut is_i128 = false;
            let mut is_flt = false;
            match *inst {
                Inst::Const { ty, .. }
                | Inst::Copy { ty, .. }
                | Inst::Param { ty, .. }
                | Inst::IntBin { ty, .. }
                | Inst::IntBinImm { ty, .. }
                | Inst::IntUn { ty, .. }
                | Inst::MAdd { ty, .. }
                | Inst::ICmp { ty, .. }
                | Inst::ICmpImm { ty, .. }
                | Inst::Select { ty, .. }
                | Inst::Load { ty, .. }
                | Inst::LoadIdx { ty, .. }
                | Inst::Store { ty, .. }
                | Inst::StoreIdx { ty, .. }
                | Inst::AtomicLoad { ty, .. }
                | Inst::AtomicStore { ty, .. } => {
                    is_i128 = ty == Ty::I128;
                    is_flt = ty.is_float();
                }
                Inst::ZExt { dst_ty, src_ty, .. }
                | Inst::SExt { dst_ty, src_ty, .. }
                | Inst::Trunc { dst_ty, src_ty, .. } => {
                    is_i128 = dst_ty == Ty::I128 || src_ty == Ty::I128;
                }
                Inst::Bitcast { dst_ty, .. } => {
                    is_i128 = dst_ty == Ty::I128;
                    is_flt = dst_ty.is_float();
                }
                _ => {}
            }
            if is_i128 {
                CgReject::I128
            } else if is_flt {
                CgReject::Float
            } else {
                CgReject::Other
            }
        }
    }
}

/// Single-pass eligibility + count scan for `arm64_codegen_small_fns`.
///
/// Accepts `1..=32`-block acyclic OR structured cyclic leaf/tail-call functions (RPO ordered during
/// packing; unbounded `f.val_ty.len()` compacted to `<= 128` live dense vals), `sret`, local stack
/// slots (`<= 2048 B`), `GlobalAddr`, `1..=8`-GPR `Ret` & `TailCall` (`Direct`/`Ext`/`Indirect`),
/// pure-GPR `MemCpy`/`SlotCopy` (`<= 128 B`), `IntOvf`, `MAdd`, `Load`/`Store`/`PtrIdx`/`LoadIdx`/
/// `StoreIdx`, `AtomicLoad`/`AtomicStore`/`Fence`/`Prefetch`, cyclic/acyclic `Phi`s (`<= 6` args),
/// and up to `20` GPRs (`x0..=x13` + callee-saved `x19..=x24`).
fn check_codegen_leaf_eligible(f: &SsaFn) -> Result<(u32, u32, u32, u32), CgReject> {
    if !f.params.iter().all(|&(reg, ty, _)| cg_gpr_reg(reg).is_some() && ty.is_scalar_gpr()) {
        return Err(CgReject::Params);
    }
    let topo = order_cg_blocks(f)?;
    let slot_layout = compute_cg_slot_layout(f, &topo)?;
    let n_fn_vals = f.val_ty.len();
    let mut vmap = DenseValMap::new();
    let mut total_insts = 0usize;
    let mut total_phis = 0usize;
    let mut seen_param_regs = 0u16;

    for new_b in 0..(topo.n_reach as usize) {
        let old_b = topo.order[new_b] as usize;
        let bb = &f.blocks[old_b];
        if bb.phis.len() > MAX_EDGE_PHIS {
            return Err(CgReject::Phis);
        }
        total_phis += bb.phis.len();
        if total_phis > MAX_CG_PHIS {
            return Err(CgReject::Phis);
        }
        for phi in &bb.phis {
            if !phi.ty.is_scalar_gpr() {
                return Err(if phi.ty == Ty::I128 { CgReject::I128 } else { CgReject::Float });
            }
            if vmap.intern(phi.dst, n_fn_vals).is_none() {
                return Err(CgReject::Vals);
            }
            let mut n_reach_args = 0usize;
            for &(pred, v) in &phi.args {
                let p_old = pred.index();
                if p_old >= f.blocks.len() {
                    return Err(CgReject::Other);
                }
                let p_new = topo.old_to_new[p_old];
                if p_new == INVALID_BB {
                    continue;
                }
                if vmap.intern(v, n_fn_vals).is_none() {
                    return Err(CgReject::Vals);
                }
                n_reach_args += 1;
            }
            if n_reach_args == 0 || n_reach_args > MAX_PHI_ARGS {
                return Err(CgReject::Phis);
            }
        }

        match &bb.term {
            Terminator::Jump(_) | Terminator::Trap | Terminator::Unreachable => {}
            Terminator::BrIf { cond, .. } => {
                if cond.index() >= n_fn_vals || !f.val_ty[cond.index()].is_scalar_gpr() {
                    return Err(CgReject::Other);
                }
                if vmap.intern(*cond, n_fn_vals).is_none() {
                    return Err(CgReject::Vals);
                }
            }
            Terminator::BrICmp { ty, lhs, rhs, .. } => {
                if !ty.is_scalar_gpr() {
                    return Err(if *ty == Ty::I128 { CgReject::I128 } else { CgReject::Other });
                }
                if vmap.intern(*lhs, n_fn_vals).is_none() || vmap.intern(*rhs, n_fn_vals).is_none() {
                    return Err(CgReject::Vals);
                }
            }
            Terminator::BrICmpImm { ty, lhs, .. } => {
                if !ty.is_scalar_gpr() {
                    return Err(if *ty == Ty::I128 { CgReject::I128 } else { CgReject::Other });
                }
                if vmap.intern(*lhs, n_fn_vals).is_none() {
                    return Err(CgReject::Vals);
                }
            }
            Terminator::Ret(vals) if vals.len() <= MAX_RETS => {
                let mut seen_regs = 0u16;
                for &(reg, ty, v) in vals {
                    if !ty.is_scalar_gpr() {
                        let r = if ty == Ty::I128 {
                            CgReject::I128
                        } else if ty.is_float() {
                            CgReject::Float
                        } else {
                            CgReject::Ret
                        };
                        return Err(r);
                    }
                    let Some(r) = cg_gpr_reg(reg) else {
                        return Err(CgReject::Ret);
                    };
                    let bit = 1u16 << r;
                    if (seen_regs & bit) != 0 {
                        return Err(CgReject::Ret);
                    }
                    seen_regs |= bit;
                    if vmap.intern(v, n_fn_vals).is_none() {
                        return Err(CgReject::Vals);
                    }
                }
            }
            Terminator::Ret(_) => return Err(CgReject::Ret),
            Terminator::TailCall { target, args } if args.len() <= MAX_RETS => {
                if let CallTarget::Indirect(tv) = *target {
                    if tv.index() >= n_fn_vals || !f.val_ty[tv.index()].is_scalar_gpr() {
                        return Err(CgReject::TailCall);
                    }
                    if vmap.intern(tv, n_fn_vals).is_none() {
                        return Err(CgReject::Vals);
                    }
                }
                let mut seen_regs = 0u16;
                for &(reg, ty, v) in args {
                    if !ty.is_scalar_gpr() {
                        let r = if ty == Ty::I128 {
                            CgReject::I128
                        } else if ty.is_float() {
                            CgReject::Float
                        } else {
                            CgReject::TailCall
                        };
                        return Err(r);
                    }
                    let Some(r) = cg_gpr_reg(reg) else {
                        return Err(CgReject::TailCall);
                    };
                    let bit = 1u16 << r;
                    if (seen_regs & bit) != 0 {
                        return Err(CgReject::TailCall);
                    }
                    seen_regs |= bit;
                    if vmap.intern(v, n_fn_vals).is_none() {
                        return Err(CgReject::Vals);
                    }
                }
            }
            Terminator::TailCall { .. } => return Err(CgReject::TailCall),
            Terminator::Switch { .. } => return Err(CgReject::Switch),
        }

        for inst in &bb.insts {
            if let Inst::Prefetch { ptr, .. } = *inst {
                if ptr.index() >= n_fn_vals {
                    return Err(CgReject::Other);
                }
                continue;
            }
            total_insts += 1;
            if total_insts > MAX_CG_INSTS {
                return Err(CgReject::Insts);
            }
            match *inst {
                Inst::Param { ty, reg, .. } => {
                    if new_b != 0 || !ty.is_scalar_gpr() {
                        return Err(CgReject::Params);
                    }
                    let Some(r) = cg_gpr_reg(reg) else {
                        return Err(CgReject::Params);
                    };
                    let bit = 1u16 << r;
                    if (seen_param_regs & bit) != 0 {
                        return Err(CgReject::Params);
                    }
                    seen_param_regs |= bit;
                }
                Inst::Const { ty, .. } | Inst::Copy { ty, .. } | Inst::Select { ty, .. } => {
                    if !ty.is_scalar_gpr() {
                        return Err(classify_inst_reject(inst));
                    }
                }
                Inst::IntBin { ty, op, .. } | Inst::IntBinImm { ty, op, .. } => {
                    if !ty.is_scalar_gpr() {
                        return Err(classify_inst_reject(inst));
                    }
                    if matches!(op, IntBinOp::MulHU | IntBinOp::MulHS)
                        && !matches!(ty, Ty::I32 | Ty::I64 | Ty::Ptr)
                    {
                        return Err(CgReject::Other);
                    }
                }
                Inst::IntUn { ty, op, .. } => {
                    if !ty.is_scalar_gpr() || op == IntUnOp::Popcnt {
                        return Err(classify_inst_reject(inst));
                    }
                }
                Inst::MAdd { ty, .. } => {
                    if !ty.is_scalar_gpr() {
                        return Err(classify_inst_reject(inst));
                    }
                }
                Inst::ICmp { ty, .. } | Inst::ICmpImm { ty, .. } => {
                    if !ty.is_scalar_gpr() {
                        return Err(classify_inst_reject(inst));
                    }
                }
                Inst::ZExt { dst_ty, src_ty, .. }
                | Inst::SExt { dst_ty, src_ty, .. }
                | Inst::Trunc { dst_ty, src_ty, .. } => {
                    if !dst_ty.is_scalar_gpr() || !src_ty.is_scalar_gpr() {
                        return Err(classify_inst_reject(inst));
                    }
                }
                Inst::Bitcast { dst_ty, src, .. } => {
                    if !dst_ty.is_scalar_gpr()
                        || src.index() >= n_fn_vals
                        || !f.val_ty[src.index()].is_scalar_gpr()
                    {
                        return Err(classify_inst_reject(inst));
                    }
                }
                Inst::PtrIdx { scale, .. } => {
                    if scale > 4 {
                        return Err(CgReject::Other);
                    }
                }
                Inst::Load { ty, .. }
                | Inst::Store { ty, .. }
                | Inst::AtomicLoad { ty, .. }
                | Inst::AtomicStore { ty, .. } => {
                    if !ty.is_scalar_gpr() {
                        return Err(classify_inst_reject(inst));
                    }
                }
                Inst::LoadIdx { ty, scale, .. } | Inst::StoreIdx { ty, scale, .. } => {
                    if !ty.is_scalar_gpr() || scale > 4 {
                        return Err(classify_inst_reject(inst));
                    }
                }
                Inst::StackAddr { slot, off, .. } => {
                    let base = slot_layout.offs.get(slot.index()) as i64;
                    if base.checked_add(off as i64).and_then(|v| i32::try_from(v).ok()).is_none() {
                        return Err(CgReject::Slots);
                    }
                }
                Inst::SlotLoad { ty, slot, off, .. } | Inst::SlotStore { ty, slot, off, .. } => {
                    if !ty.is_scalar_gpr() {
                        return Err(classify_inst_reject(inst));
                    }
                    let base = slot_layout.offs.get(slot.index()) as i64;
                    if base.checked_add(off as i64).and_then(|v| i32::try_from(v).ok()).is_none() {
                        return Err(CgReject::Slots);
                    }
                }
                Inst::GlobalAddr { kind, .. } => {
                    if matches!(kind, GlobalKind::Tls(_)) {
                        return Err(CgReject::GlobalAddr);
                    }
                }
                Inst::MemCpy { len, .. } => {
                    if len > MAX_CG_MEMCPY_BYTES {
                        return Err(CgReject::Other);
                    }
                }
                Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
                    if len > MAX_CG_MEMCPY_BYTES {
                        return Err(CgReject::StackAddr);
                    }
                    let d_end = (slot_layout.offs.get(dst_slot.index()) as i64)
                        .checked_add(dst_off as i64)
                        .and_then(|v| v.checked_add(len as i64));
                    let s_end = (slot_layout.offs.get(src_slot.index()) as i64)
                        .checked_add(src_off as i64)
                        .and_then(|v| v.checked_add(len as i64));
                    if d_end.is_none_or(|v| v > 4095) || s_end.is_none_or(|v| v > 4095) {
                        return Err(CgReject::Slots);
                    }
                }
                Inst::IntOvf { dst_val, dst_ovf, ty, .. } => {
                    if !matches!(ty, Ty::I8 | Ty::I16 | Ty::I32 | Ty::I64) || dst_val == dst_ovf {
                        return Err(CgReject::IntOvf);
                    }
                }
                Inst::Fence { .. } => {}
                _ => return Err(classify_inst_reject(inst)),
            }
            let mut val_ok = true;
            inst.for_each_def(|v| {
                if vmap.intern(v, n_fn_vals).is_none() {
                    val_ok = false;
                }
            });
            inst.for_each_use(|v| {
                if vmap.intern(v, n_fn_vals).is_none() {
                    val_ok = false;
                }
            });
            if !val_ok {
                return Err(CgReject::Vals);
            }
        }
    }
    Ok((topo.n_reach as u32, total_insts as u32, total_phis as u32, vmap.len as u32))
}

#[inline]
fn count_codegen_leaf_eligible(f: &SsaFn) -> Option<(u32, u32, u32, u32)> {
    check_codegen_leaf_eligible(f).ok()
}

/// Returns `true` if `f` is a frameless `1..=8`-block acyclic scalar GPR leaf function eligible
/// for direct Apple Silicon Metal GPU ARM64 machine-code emission (`arm64_codegen_small_fns`).
pub fn is_codegen_leaf_eligible(f: &SsaFn) -> bool {
    count_codegen_leaf_eligible(f).is_some()
}

fn pack_inst(inst: &Inst) -> FlatInst {
    let mut fi = FlatInst {
        imm: 0,
        aux: 0,
        flags: if inst.has_side_effects() { INST_FLAG_SIDE_EFFECT } else { 0 },
        dst: INVALID_VAL,
        a: INVALID_VAL,
        b: INVALID_VAL,
        c: INVALID_VAL,
        opcode: 0,
        subop: 0,
        ty: 0,
        src_ty: 0,
    };
    match *inst {
        Inst::Const { dst, ty, val } => {
            fi.opcode = OP_CONST;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.imm = val;
        }
        Inst::Copy { dst, ty, src } => {
            fi.opcode = OP_COPY;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = src.0 as u16;
        }
        Inst::Param { dst, ty, reg } => {
            fi.opcode = OP_PARAM;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.aux = encode_abi_reg(reg).unwrap_or(0) as u64;
        }
        Inst::StackAddr { dst, slot, off } => {
            fi.opcode = OP_STACK_ADDR;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(Ty::Ptr);
            fi.imm = off as i64 as u64;
            fi.aux = slot.0 as u64;
        }
        Inst::GlobalAddr { dst, kind } => {
            fi.opcode = OP_GLOBAL_ADDR;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(Ty::Ptr);
            fi.aux = encode_global_kind(kind);
        }
        Inst::ParamAddr { dst, off } => {
            fi.opcode = OP_PARAM_ADDR;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(Ty::Ptr);
            fi.imm = off as u64;
        }
        Inst::IntBin { dst, ty, op, lhs, rhs } => {
            fi.opcode = OP_INT_BIN;
            fi.subop = encode_int_bin(op);
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = lhs.0 as u16;
            fi.b = rhs.0 as u16;
        }
        Inst::IntBinImm { dst, ty, op, lhs, imm } => {
            fi.opcode = OP_INT_BIN_IMM;
            fi.subop = encode_int_bin(op);
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = lhs.0 as u16;
            fi.imm = imm;
            if op.may_trap_by(ty, imm) {
                fi.flags |= INST_FLAG_SIDE_EFFECT;
            }
        }
        Inst::IntUn { dst, ty, op, src } => {
            fi.opcode = OP_INT_UN;
            fi.subop = encode_int_un(op);
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = src.0 as u16;
        }
        Inst::ICmp { dst, ty, op, lhs, rhs } => {
            fi.opcode = OP_ICMP;
            fi.subop = encode_icmp(op);
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = lhs.0 as u16;
            fi.b = rhs.0 as u16;
        }
        Inst::ICmpImm { dst, ty, op, lhs, imm } => {
            fi.opcode = OP_ICMP_IMM;
            fi.subop = encode_icmp(op);
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = lhs.0 as u16;
            fi.imm = imm;
        }
        Inst::Select { dst, ty, cond, tval, fval } => {
            fi.opcode = OP_SELECT;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = cond.0 as u16;
            fi.b = tval.0 as u16;
            fi.c = fval.0 as u16;
        }
        Inst::ZExt { dst, dst_ty, src_ty, src } => {
            fi.opcode = OP_ZEXT;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(dst_ty);
            fi.src_ty = encode_ty(src_ty);
            fi.a = src.0 as u16;
        }
        Inst::SExt { dst, dst_ty, src_ty, src } => {
            fi.opcode = OP_SEXT;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(dst_ty);
            fi.src_ty = encode_ty(src_ty);
            fi.a = src.0 as u16;
        }
        Inst::Trunc { dst, dst_ty, src_ty, src } => {
            fi.opcode = OP_TRUNC;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(dst_ty);
            fi.src_ty = encode_ty(src_ty);
            fi.a = src.0 as u16;
        }
        Inst::Bitcast { dst, dst_ty, src } => {
            fi.opcode = OP_BITCAST;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(dst_ty);
            fi.a = src.0 as u16;
        }
        Inst::PtrIdx { dst, base, idx, scale } => {
            fi.opcode = OP_PTR_IDX;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(Ty::Ptr);
            fi.a = base.0 as u16;
            fi.b = idx.0 as u16;
            fi.subop = scale;
        }
        Inst::Load { dst, ty, ptr, off } => {
            fi.opcode = OP_LOAD;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = ptr.0 as u16;
            fi.imm = off as i64 as u64;
        }
        Inst::LoadIdx { dst, ty, base, idx, scale } => {
            fi.opcode = OP_LOAD_IDX;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.a = base.0 as u16;
            fi.b = idx.0 as u16;
            fi.subop = scale;
        }
        Inst::Store { ty, ptr, off, val } => {
            fi.opcode = OP_STORE;
            fi.ty = encode_ty(ty);
            fi.a = ptr.0 as u16;
            fi.b = val.0 as u16;
            fi.imm = off as i64 as u64;
        }
        Inst::StoreIdx { ty, base, idx, scale, val } => {
            fi.opcode = OP_STORE_IDX;
            fi.ty = encode_ty(ty);
            fi.a = base.0 as u16;
            fi.b = idx.0 as u16;
            fi.c = val.0 as u16;
            fi.subop = scale;
        }
        Inst::SlotLoad { dst, ty, slot, off } => {
            fi.opcode = OP_SLOT_LOAD;
            fi.dst = dst.0 as u16;
            fi.ty = encode_ty(ty);
            fi.aux = slot.0 as u64;
            fi.imm = off as u64;
        }
        Inst::SlotStore { ty, slot, off, val } => {
            fi.opcode = OP_SLOT_STORE;
            fi.ty = encode_ty(ty);
            fi.a = val.0 as u16;
            fi.aux = slot.0 as u64;
            fi.imm = off as u64;
        }
        _ => unreachable!("pack_inst called on ineligible instruction"),
    }
    fi
}

fn unpack_inst(fi: &FlatInst) -> Inst {
    let dst = Val(fi.dst as u32);
    let a = Val(fi.a as u32);
    let b = Val(fi.b as u32);
    let c = Val(fi.c as u32);
    let ty = decode_ty(fi.ty);
    match fi.opcode {
        OP_CONST => Inst::Const { dst, ty, val: fi.imm },
        OP_COPY => Inst::Copy { dst, ty, src: a },
        OP_PARAM => Inst::Param { dst, ty, reg: decode_abi_reg(fi.aux as u16) },
        OP_STACK_ADDR => Inst::StackAddr { dst, slot: SlotId(fi.aux as u32), off: fi.imm as i32 },
        OP_GLOBAL_ADDR => Inst::GlobalAddr { dst, kind: decode_global_kind(fi.aux) },
        OP_PARAM_ADDR => Inst::ParamAddr { dst, off: fi.imm as u32 },
        OP_INT_BIN => Inst::IntBin { dst, ty, op: decode_int_bin(fi.subop), lhs: a, rhs: b },
        OP_INT_BIN_IMM => {
            Inst::IntBinImm { dst, ty, op: decode_int_bin(fi.subop), lhs: a, imm: fi.imm }
        }
        OP_INT_UN => Inst::IntUn { dst, ty, op: decode_int_un(fi.subop), src: a },
        OP_ICMP => Inst::ICmp { dst, ty, op: decode_icmp(fi.subop), lhs: a, rhs: b },
        OP_ICMP_IMM => Inst::ICmpImm { dst, ty, op: decode_icmp(fi.subop), lhs: a, imm: fi.imm },
        OP_SELECT => Inst::Select { dst, ty, cond: a, tval: b, fval: c },
        OP_ZEXT => Inst::ZExt { dst, dst_ty: ty, src_ty: decode_ty(fi.src_ty), src: a },
        OP_SEXT => Inst::SExt { dst, dst_ty: ty, src_ty: decode_ty(fi.src_ty), src: a },
        OP_TRUNC => Inst::Trunc { dst, dst_ty: ty, src_ty: decode_ty(fi.src_ty), src: a },
        OP_BITCAST => Inst::Bitcast { dst, dst_ty: ty, src: a },
        OP_PTR_IDX => Inst::PtrIdx { dst, base: a, idx: b, scale: fi.subop },
        OP_LOAD => Inst::Load { dst, ty, ptr: a, off: fi.imm as i32 },
        OP_LOAD_IDX => Inst::LoadIdx { dst, ty, base: a, idx: b, scale: fi.subop },
        OP_STORE => Inst::Store { ty, ptr: a, off: fi.imm as i32, val: b },
        OP_STORE_IDX => Inst::StoreIdx { ty, base: a, idx: b, scale: fi.subop, val: c },
        OP_SLOT_LOAD => Inst::SlotLoad { dst, ty, slot: SlotId(fi.aux as u32), off: fi.imm as u32 },
        OP_SLOT_STORE => Inst::SlotStore { ty, slot: SlotId(fi.aux as u32), off: fi.imm as u32, val: a },
        _ => unreachable!("invalid FlatInst opcode {}", fi.opcode),
    }
}

#[inline]
fn pack_one_fn_at(
    f: &SsaFn,
    desc: FlatFnDesc,
    bb_out: &DisjointPtr<FlatBlock>,
    inst_out: &DisjointPtr<FlatInst>,
    phi_out: &DisjointPtr<FlatPhi>,
    val_out: &DisjointPtr<u8>,
) {
    let mut cur_bb = desc.bb_off as usize;
    let mut cur_inst = desc.inst_off as usize;
    let mut cur_phi = desc.phi_off as usize;
    let mut cur_val = desc.val_off as usize;

    for &ty in &f.val_ty {
        // SAFETY: `cur_val` lies strictly within `desc.val_off..desc.val_off+desc.val_len`.
        unsafe { val_out.write(cur_val, encode_ty(ty)) };
        cur_val += 1;
    }

    for bb in &f.blocks {
        let bb_inst_off = cur_inst;
        for inst in &bb.insts {
            // SAFETY: `cur_inst` lies strictly within `desc.inst_off..desc.inst_off+desc.inst_len`.
            unsafe { inst_out.write(cur_inst, pack_inst(inst)) };
            cur_inst += 1;
        }
        let bb_phi_off = cur_phi;
        for phi in &bb.phis {
            let mut fp = FlatPhi {
                folded_const: 0,
                arg_val: [INVALID_VAL; MAX_PHI_ARGS],
                dst: phi.dst.0 as u16,
                pred_bb: [INVALID_BB; MAX_PHI_ARGS],
                ty: encode_ty(phi.ty),
                n_args: phi.args.len() as u8,
                flags: 0,
                _pad: 0,
            };
            for (k, &(pred, val)) in phi.args.iter().enumerate() {
                fp.pred_bb[k] = pred.0 as u8;
                fp.arg_val[k] = val.0 as u16;
            }
            // SAFETY: `cur_phi` lies strictly within `desc.phi_off..desc.phi_off+desc.phi_len`.
            unsafe { phi_out.write(cur_phi, fp) };
            cur_phi += 1;
        }

        let mut fb = FlatBlock {
            term_imm: 0,
            inst_off: bb_inst_off as u32,
            inst_len: bb.insts.len() as u32,
            phi_off: bb_phi_off as u32,
            phi_len: bb.phis.len() as u32,
            term_kind: TERM_UNREACHABLE,
            term_ty: 0,
            term_op: 0,
            ret_len: 0,
            succ0: INVALID_BB,
            succ1: INVALID_BB,
            reachable: 1,
            flags: if bb.is_cold { BB_FLAG_COLD } else { 0 },
            term_a: INVALID_VAL,
            term_b: INVALID_VAL,
            loop_depth: bb.loop_depth,
            _pad: 0,
            ret_vals: [INVALID_VAL; MAX_RETS],
            ret_regs: [0; MAX_RETS],
            ret_tys: [0; MAX_RETS],
        };
        match &bb.term {
            Terminator::Jump(target) => {
                fb.term_kind = TERM_JUMP;
                fb.succ0 = target.0 as u8;
            }
            Terminator::BrIf { cond, then_bb, else_bb } => {
                fb.term_kind = TERM_BR_IF;
                fb.term_a = cond.0 as u16;
                fb.succ0 = then_bb.0 as u8;
                fb.succ1 = else_bb.0 as u8;
            }
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                fb.term_kind = TERM_BR_ICMP;
                fb.term_ty = encode_ty(*ty);
                fb.term_op = encode_icmp(*op);
                fb.term_a = lhs.0 as u16;
                fb.term_b = rhs.0 as u16;
                fb.succ0 = then_bb.0 as u8;
                fb.succ1 = else_bb.0 as u8;
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                fb.term_kind = TERM_BR_ICMP_IMM;
                fb.term_ty = encode_ty(*ty);
                fb.term_op = encode_icmp(*op);
                fb.term_a = lhs.0 as u16;
                fb.term_imm = *imm;
                fb.succ0 = then_bb.0 as u8;
                fb.succ1 = else_bb.0 as u8;
            }
            Terminator::Ret(vals) => {
                fb.term_kind = TERM_RET;
                fb.ret_len = vals.len() as u8;
                for (k, &(reg, ty, v)) in vals.iter().enumerate() {
                    fb.ret_regs[k] = encode_abi_reg(reg).unwrap_or(0);
                    fb.ret_tys[k] = encode_ty(ty);
                    fb.ret_vals[k] = v.0 as u16;
                }
            }
            Terminator::Trap => fb.term_kind = TERM_TRAP,
            Terminator::Unreachable => fb.term_kind = TERM_UNREACHABLE,
            _ => unreachable!("pack_one_fn_at saw ineligible terminator"),
        }
        // SAFETY: `cur_bb` lies strictly within `desc.bb_off..desc.bb_off+desc.bb_len`.
        unsafe { bb_out.write(cur_bb, fb) };
        cur_bb += 1;
    }
}

fn pack_codegen_inst(
    inst: &Inst,
    vmap: &mut DenseValMap,
    n_fn_vals: usize,
    slot_offs: &CgSlotOffs,
) -> FlatInst {
    let mut fi = FlatInst {
        imm: 0,
        aux: 0,
        flags: if inst.has_side_effects() { INST_FLAG_SIDE_EFFECT } else { 0 },
        dst: INVALID_VAL,
        a: INVALID_VAL,
        b: INVALID_VAL,
        c: INVALID_VAL,
        opcode: 0,
        subop: 0,
        ty: 0,
        src_ty: 0,
    };
    let mut m = |v: Val| vmap.intern(v, n_fn_vals).expect("validated dense val");
    match *inst {
        Inst::Const { dst, ty, val } => {
            fi.opcode = OP_CONST;
            fi.dst = m(dst);
            fi.ty = encode_ty(ty);
            fi.imm = val;
        }
        Inst::Copy { dst, ty, src } => {
            fi.opcode = OP_COPY;
            fi.dst = m(dst);
            fi.ty = encode_ty(ty);
            fi.a = m(src);
        }
        Inst::Param { dst, ty, reg } => {
            fi.opcode = OP_PARAM;
            fi.dst = m(dst);
            fi.ty = encode_ty(ty);
            fi.aux = encode_abi_reg(reg).unwrap_or(0) as u64;
        }
        Inst::StackAddr { dst, slot, off } => {
            let total = (slot_offs.get(slot.index()) as i64 + off as i64) as i32;
            fi.opcode = OP_STACK_ADDR;
            fi.dst = m(dst);
            fi.ty = encode_ty(Ty::Ptr);
            fi.imm = total as i64 as u64;
            fi.aux = CG_SLOT_FOLDED;
        }
        Inst::GlobalAddr { dst, kind } => {
            fi.opcode = OP_GLOBAL_ADDR;
            fi.dst = m(dst);
            fi.ty = encode_ty(Ty::Ptr);
            fi.aux = encode_global_kind(kind);
            // Force emission even if dst is dead so packed GlobalAddr matches emitted `adrp` words 1-to-1.
            fi.flags |= INST_FLAG_SIDE_EFFECT;
        }
        Inst::IntBin { dst, ty, op, lhs, rhs } => {
            fi.opcode = OP_INT_BIN;
            fi.subop = encode_int_bin(op);
            fi.dst = m(dst);
            fi.ty = encode_ty(ty);
            fi.a = m(lhs);
            fi.b = m(rhs);
        }
        Inst::IntBinImm { dst, ty, op, lhs, imm } => {
            fi.opcode = OP_INT_BIN_IMM;
            fi.subop = encode_int_bin(op);
            fi.dst = m(dst);
            fi.ty = encode_ty(ty);
            fi.a = m(lhs);
            fi.imm = imm;
        }
        Inst::IntUn { dst, ty, op, src } => {
            fi.opcode = OP_INT_UN;
            fi.subop = encode_int_un(op);
            fi.dst = m(dst);
            fi.ty = encode_ty(ty);
            fi.a = m(src);
        }
        Inst::MAdd { dst, ty, lhs, rhs, acc, is_sub } => {
            fi.opcode = OP_MADD;
            fi.subop = u8::from(is_sub);
            fi.dst = m(dst);
            fi.ty = encode_ty(ty);
            fi.a = m(lhs);
            fi.b = m(rhs);
            fi.c = m(acc);
        }
        Inst::ICmp { dst, ty, op, lhs, rhs } => {
            fi.opcode = OP_ICMP;
            fi.subop = encode_icmp(op);
            fi.dst = m(dst);
            fi.ty = encode_ty(ty);
            fi.a = m(lhs);
            fi.b = m(rhs);
        }
        Inst::ICmpImm { dst, ty, op, lhs, imm } => {
            fi.opcode = OP_ICMP_IMM;
            fi.subop = encode_icmp(op);
            fi.dst = m(dst);
            fi.ty = encode_ty(ty);
            fi.a = m(lhs);
            fi.imm = imm;
        }
        Inst::Select { dst, ty, cond, tval, fval } => {
            fi.opcode = OP_SELECT;
            fi.dst = m(dst);
            fi.ty = encode_ty(ty);
            fi.a = m(cond);
            fi.b = m(tval);
            fi.c = m(fval);
        }
        Inst::ZExt { dst, dst_ty, src_ty, src } => {
            fi.opcode = OP_ZEXT;
            fi.dst = m(dst);
            fi.ty = encode_ty(dst_ty);
            fi.src_ty = encode_ty(src_ty);
            fi.a = m(src);
        }
        Inst::SExt { dst, dst_ty, src_ty, src } => {
            fi.opcode = OP_SEXT;
            fi.dst = m(dst);
            fi.ty = encode_ty(dst_ty);
            fi.src_ty = encode_ty(src_ty);
            fi.a = m(src);
        }
        Inst::Trunc { dst, dst_ty, src_ty, src } => {
            fi.opcode = OP_TRUNC;
            fi.dst = m(dst);
            fi.ty = encode_ty(dst_ty);
            fi.src_ty = encode_ty(src_ty);
            fi.a = m(src);
        }
        Inst::Bitcast { dst, dst_ty, src } => {
            fi.opcode = OP_BITCAST;
            fi.dst = m(dst);
            fi.ty = encode_ty(dst_ty);
            fi.a = m(src);
        }
        Inst::PtrIdx { dst, base, idx, scale } => {
            fi.opcode = OP_PTR_IDX;
            fi.dst = m(dst);
            fi.ty = encode_ty(Ty::Ptr);
            fi.a = m(base);
            fi.b = m(idx);
            fi.subop = scale;
        }
        Inst::Load { dst, ty, ptr, off } => {
            fi.opcode = OP_LOAD;
            fi.dst = m(dst);
            fi.ty = encode_ty(ty);
            fi.a = m(ptr);
            fi.imm = off as i64 as u64;
        }
        Inst::LoadIdx { dst, ty, base, idx, scale } => {
            fi.opcode = OP_LOAD_IDX;
            fi.dst = m(dst);
            fi.ty = encode_ty(ty);
            fi.a = m(base);
            fi.b = m(idx);
            fi.subop = scale;
        }
        Inst::Store { ty, ptr, off, val } => {
            fi.opcode = OP_STORE;
            fi.ty = encode_ty(ty);
            fi.a = m(ptr);
            fi.b = m(val);
            fi.imm = off as i64 as u64;
        }
        Inst::StoreIdx { ty, base, idx, scale, val } => {
            fi.opcode = OP_STORE_IDX;
            fi.ty = encode_ty(ty);
            fi.a = m(base);
            fi.b = m(idx);
            fi.c = m(val);
            fi.subop = scale;
        }
        Inst::SlotLoad { dst, ty, slot, off } => {
            let total = (slot_offs.get(slot.index()) as i64 + off as i64) as i32;
            fi.opcode = OP_SLOT_LOAD;
            fi.dst = m(dst);
            fi.ty = encode_ty(ty);
            fi.imm = total as i64 as u64;
            fi.aux = CG_SLOT_FOLDED;
        }
        Inst::SlotStore { ty, slot, off, val } => {
            let total = (slot_offs.get(slot.index()) as i64 + off as i64) as i32;
            fi.opcode = OP_SLOT_STORE;
            fi.ty = encode_ty(ty);
            fi.a = m(val);
            fi.imm = total as i64 as u64;
            fi.aux = CG_SLOT_FOLDED;
        }
        Inst::AtomicLoad { dst, ty, ord, ptr } => {
            fi.opcode = OP_ATOMIC_LOAD;
            fi.dst = m(dst);
            fi.ty = encode_ty(ty);
            fi.a = m(ptr);
            fi.subop = u8::from(ord != AtomicOrd::Relaxed);
        }
        Inst::AtomicStore { ty, ord, ptr, val } => {
            fi.opcode = OP_ATOMIC_STORE;
            fi.ty = encode_ty(ty);
            fi.a = m(ptr);
            fi.b = m(val);
            fi.subop = u8::from(ord != AtomicOrd::Relaxed);
        }
        Inst::Fence { ord } => {
            fi.opcode = OP_FENCE;
            fi.subop = if ord == AtomicOrd::Acquire { 0x9 } else { 0xB };
        }
        Inst::MemCpy { dst, src, len } => {
            fi.opcode = OP_MEMCPY;
            fi.a = m(dst);
            fi.b = m(src);
            fi.imm = len as u64;
            fi.flags |= INST_FLAG_SIDE_EFFECT;
        }
        Inst::SlotCopy { dst_slot, dst_off, src_slot, src_off, len } => {
            let d_total = slot_offs.get(dst_slot.index()) + dst_off;
            let s_total = slot_offs.get(src_slot.index()) + src_off;
            fi.opcode = OP_SLOT_COPY;
            fi.subop = len as u8;
            fi.imm = (d_total as u64) | ((s_total as u64) << 32);
            fi.aux = CG_SLOT_FOLDED;
            fi.flags |= INST_FLAG_SIDE_EFFECT;
        }
        Inst::IntOvf { dst_val, dst_ovf, ty, op, lhs, rhs } => {
            fi.opcode = OP_INT_OVF;
            fi.subop = match op {
                OvfOp::AddU => 0,
                OvfOp::AddS => 1,
                OvfOp::SubU => 2,
                OvfOp::SubS => 3,
                OvfOp::MulU => 4,
                OvfOp::MulS => 5,
            };
            fi.ty = encode_ty(ty);
            fi.dst = m(dst_val);
            fi.c = m(dst_ovf);
            fi.a = m(lhs);
            fi.b = m(rhs);
        }
        _ => unreachable!("pack_codegen_inst called on ineligible instruction"),
    }
    fi
}

/// Packs a Phase-3 codegen-eligible function into RPO `1..=32`-block order with dense
/// `0..MAX_CG_VALS` SSA value compaction, folded local stack slot offsets, and `TailCall` targets.
fn pack_one_codegen_fn_at(
    f: &SsaFn,
    desc: FlatFnDesc,
    is_macos: bool,
    bb_out: &DisjointPtr<FlatBlock>,
    inst_out: &DisjointPtr<FlatInst>,
    phi_out: &DisjointPtr<FlatPhi>,
    val_out: &DisjointPtr<u8>,
) {
    let topo = order_cg_blocks(f).expect("validated codegen fn");
    let slot_layout = compute_cg_slot_layout(f, &topo).expect("validated codegen slot layout");
    let n_fn_vals = f.val_ty.len();
    let mut vmap = DenseValMap::new();
    let mut cur_bb = desc.bb_off as usize;
    let mut cur_inst = desc.inst_off as usize;
    let mut cur_phi = desc.phi_off as usize;
    let mut has_reloc = false;

    for new_b in 0..(topo.n_reach as usize) {
        let old_b = topo.order[new_b] as usize;
        let bb = &f.blocks[old_b];

        let bb_phi_off = cur_phi;
        for phi in &bb.phis {
            let mut fp = FlatPhi {
                folded_const: 0,
                arg_val: [INVALID_VAL; MAX_PHI_ARGS],
                dst: vmap.intern(phi.dst, n_fn_vals).expect("validated phi dst"),
                pred_bb: [INVALID_BB; MAX_PHI_ARGS],
                ty: encode_ty(phi.ty),
                n_args: 0,
                flags: 0,
                _pad: 0,
            };
            let mut k = 0usize;
            for &(pred, val) in &phi.args {
                let p_new = topo.old_to_new[pred.index()];
                if p_new == INVALID_BB {
                    continue;
                }
                fp.pred_bb[k] = p_new;
                fp.arg_val[k] = vmap.intern(val, n_fn_vals).expect("validated phi arg");
                k += 1;
            }
            fp.n_args = k as u8;
            // SAFETY: `cur_phi` lies strictly within `desc.phi_off..desc.phi_off+desc.phi_len`.
            unsafe { phi_out.write(cur_phi, fp) };
            cur_phi += 1;
        }

        let bb_inst_off = cur_inst;
        for inst in &bb.insts {
            if matches!(inst, Inst::Prefetch { .. }) {
                continue;
            }
            if matches!(inst, Inst::GlobalAddr { .. }) {
                has_reloc = true;
            }
            let fi = pack_codegen_inst(inst, &mut vmap, n_fn_vals, &slot_layout.offs);
            // SAFETY: `cur_inst` lies strictly within `desc.inst_off..desc.inst_off+desc.inst_len`.
            unsafe { inst_out.write(cur_inst, fi) };
            cur_inst += 1;
        }

        let mut fb = FlatBlock {
            term_imm: 0,
            inst_off: bb_inst_off as u32,
            inst_len: (cur_inst - bb_inst_off) as u32,
            phi_off: bb_phi_off as u32,
            phi_len: (cur_phi - bb_phi_off) as u32,
            term_kind: TERM_UNREACHABLE,
            term_ty: 0,
            term_op: 0,
            ret_len: 0,
            succ0: INVALID_BB,
            succ1: INVALID_BB,
            reachable: 1,
            flags: if bb.is_cold { BB_FLAG_COLD } else { 0 },
            term_a: INVALID_VAL,
            term_b: INVALID_VAL,
            loop_depth: if new_b == 0 { slot_layout.frame_bytes } else { 0 },
            _pad: 0,
            ret_vals: [INVALID_VAL; MAX_RETS],
            ret_regs: [0; MAX_RETS],
            ret_tys: [0; MAX_RETS],
        };
        match &bb.term {
            Terminator::Jump(target) => {
                fb.term_kind = TERM_JUMP;
                fb.succ0 = topo.old_to_new[target.index()];
            }
            Terminator::BrIf { cond, then_bb, else_bb } => {
                fb.term_kind = TERM_BR_IF;
                fb.term_a = vmap.intern(*cond, n_fn_vals).expect("validated cond");
                fb.succ0 = topo.old_to_new[then_bb.index()];
                fb.succ1 = topo.old_to_new[else_bb.index()];
            }
            Terminator::BrICmp { ty, op, lhs, rhs, then_bb, else_bb } => {
                fb.term_kind = TERM_BR_ICMP;
                fb.term_ty = encode_ty(*ty);
                fb.term_op = encode_icmp(*op);
                fb.term_a = vmap.intern(*lhs, n_fn_vals).expect("validated lhs");
                fb.term_b = vmap.intern(*rhs, n_fn_vals).expect("validated rhs");
                fb.succ0 = topo.old_to_new[then_bb.index()];
                fb.succ1 = topo.old_to_new[else_bb.index()];
            }
            Terminator::BrICmpImm { ty, op, lhs, imm, then_bb, else_bb } => {
                fb.term_kind = TERM_BR_ICMP_IMM;
                fb.term_ty = encode_ty(*ty);
                fb.term_op = encode_icmp(*op);
                fb.term_a = vmap.intern(*lhs, n_fn_vals).expect("validated lhs");
                fb.term_imm = *imm;
                fb.succ0 = topo.old_to_new[then_bb.index()];
                fb.succ1 = topo.old_to_new[else_bb.index()];
            }
            Terminator::Ret(vals) => {
                fb.term_kind = TERM_RET;
                fb.ret_len = vals.len() as u8;
                for (k, &(reg, ty, v)) in vals.iter().enumerate() {
                    fb.ret_regs[k] = encode_abi_reg(reg).unwrap_or(0);
                    fb.ret_tys[k] = encode_ty(ty);
                    fb.ret_vals[k] = vmap.intern(v, n_fn_vals).expect("validated ret");
                }
            }
            Terminator::TailCall { target, args } => {
                fb.term_kind = TERM_TAIL_CALL;
                match *target {
                    CallTarget::Direct(func) => {
                        fb.term_op = TC_DIRECT;
                        fb.term_imm = func as u64;
                        has_reloc = true;
                    }
                    CallTarget::Ext(import) => {
                        fb.term_op = TC_EXT;
                        fb.term_imm = import as u64;
                        has_reloc = true;
                    }
                    CallTarget::Indirect(tv) => {
                        fb.term_op = TC_INDIRECT;
                        fb.term_a = vmap.intern(tv, n_fn_vals).expect("validated tail target");
                    }
                }
                fb.ret_len = args.len() as u8;
                for (k, &(reg, ty, v)) in args.iter().enumerate() {
                    fb.ret_regs[k] = encode_abi_reg(reg).unwrap_or(0);
                    fb.ret_tys[k] = encode_ty(ty);
                    fb.ret_vals[k] = vmap.intern(v, n_fn_vals).expect("validated tail arg");
                }
            }
            Terminator::Trap => fb.term_kind = TERM_TRAP,
            Terminator::Unreachable => fb.term_kind = TERM_UNREACHABLE,
            _ => unreachable!("pack_one_codegen_fn_at saw ineligible terminator"),
        }
        // SAFETY: `cur_bb` lies strictly within `desc.bb_off..desc.bb_off+desc.bb_len`.
        unsafe { bb_out.write(cur_bb, fb) };
        cur_bb += 1;
    }

    let mut b0_flags = 0u8;
    if has_reloc {
        b0_flags |= BB_FLAG_HAS_RELOC;
    }
    if !is_macos {
        b0_flags |= BB_FLAG_LINUX_EXT_TAIL;
    }
    if b0_flags != 0 {
        // SAFETY: `desc.bb_off` is block 0 of this function (uniquely owned by this worker).
        unsafe { bb_out.get_mut(desc.bb_off as usize).flags |= b0_flags };
    }

    let val_base = desc.val_off as usize;
    for dense_id in 0..(vmap.len as usize) {
        let orig_v = vmap.orig_vals[dense_id] as usize;
        // SAFETY: `val_base + dense_id` lies strictly within `desc.val_off..desc.val_off+desc.val_len`.
        unsafe { val_out.write(val_base + dense_id, encode_ty(f.val_ty[orig_v])) };
    }
}

#[derive(Clone, Copy, Default)]
struct FnPackMeta {
    bb_len: u8,
    inst_len: u8,
    phi_len: u8,
    val_len: u8,
    flags: u8, // bit 0 = eligible, bit 1 = pure_complete
}

/// Packs eligible small acyclic functions into a reusable [`ScratchBatch`] using parallel
/// two-pass packing over `concorde_cpu::shared_pool()` with zero `MTLBuffer` reallocations.
pub fn pack_small_fns_into(
    ctx: &MetalContext,
    fns: &[SsaFn],
    scratch: &mut ScratchBatch,
) -> Result<(), String> {
    let n = fns.len();
    let mut meta = vec![FnPackMeta::default(); n];
    if n >= PAR_PACK_THRESHOLD {
        let meta_ptr = DisjointPtr::new(&mut meta);
        shared_pool().for_each_claimed(n, 64, |idx| {
            if let Some((b, i, p, v, pure)) = count_eligible(&fns[idx]) {
                let flags = 1u8 | (u8::from(pure) << 1);
                // SAFETY: `idx` is uniquely claimed.
                unsafe {
                    meta_ptr.write(
                        idx,
                        FnPackMeta { bb_len: b as u8, inst_len: i as u8, phi_len: p as u8, val_len: v as u8, flags },
                    );
                }
            }
        });
    } else {
        for (idx, f) in fns.iter().enumerate() {
            if let Some((b, i, p, v, pure)) = count_eligible(f) {
                meta[idx] = FnPackMeta {
                    bb_len: b as u8,
                    inst_len: i as u8,
                    phi_len: p as u8,
                    val_len: v as u8,
                    flags: 1u8 | (u8::from(pure) << 1),
                };
            }
        }
    }

    scratch.orig_indices.clear();
    scratch.pure_flags.clear();
    let mut total_blocks = 0usize;
    let mut total_insts = 0usize;
    let mut total_phis = 0usize;
    let mut total_vals = 0usize;
    for (idx, m) in meta.iter().enumerate() {
        if (m.flags & 1) != 0 {
            scratch.orig_indices.push(idx);
            scratch.pure_flags.push((m.flags & 2) != 0);
            total_blocks += m.bb_len as usize;
            total_insts += m.inst_len as usize;
            total_phis += m.phi_len as usize;
            total_vals += m.val_len as usize;
        }
    }

    let n_fns = scratch.orig_indices.len();
    scratch.ensure_opt_buffers(ctx, n_fns, total_blocks, total_insts, total_phis, total_vals)?;
    if n_fns == 0 {
        return Ok(());
    }

    let fn_s = &mut scratch.fns.as_mut().unwrap().as_mut_slice()[..n_fns];
    let mut cur_bb = 0u32;
    let mut cur_inst = 0u32;
    let mut cur_phi = 0u32;
    let mut cur_val = 0u32;
    for (slot, &orig_idx) in scratch.orig_indices.iter().enumerate() {
        let m = meta[orig_idx];
        fn_s[slot] = FlatFnDesc {
            inst_off: cur_inst,
            inst_len: m.inst_len as u32,
            bb_off: cur_bb,
            bb_len: m.bb_len as u32,
            phi_off: cur_phi,
            phi_len: m.phi_len as u32,
            val_off: cur_val,
            val_len: m.val_len as u32,
        };
        cur_bb += m.bb_len as u32;
        cur_inst += m.inst_len as u32;
        cur_phi += m.phi_len as u32;
        cur_val += m.val_len as u32;
    }

    let fn_descs: &[FlatFnDesc] = &scratch.fns.as_ref().unwrap().as_slice()[..n_fns];
    let orig_ref: &[usize] = &scratch.orig_indices;
    let bb_ptr = DisjointPtr::new(scratch.blocks.as_mut().unwrap().as_mut_slice());
    let inst_ptr = DisjointPtr::new(scratch.insts.as_mut().unwrap().as_mut_slice());
    let phi_ptr = DisjointPtr::new(scratch.phis.as_mut().unwrap().as_mut_slice());
    let val_ptr = DisjointPtr::new(scratch.val_tys.as_mut().unwrap().as_mut_slice());
    let stat_ptr = DisjointPtr::new(scratch.stats.as_mut().unwrap().as_mut_slice());

    if n_fns >= PAR_PACK_THRESHOLD {
        shared_pool().for_each_claimed(n_fns, 64, |slot| {
            let desc = fn_descs[slot];
            pack_one_fn_at(&fns[orig_ref[slot]], desc, &bb_ptr, &inst_ptr, &phi_ptr, &val_ptr);
            // SAFETY: `slot` is uniquely owned by this worker.
            unsafe { stat_ptr.write(slot, FlatOptStats::default()) };
        });
    } else {
        for slot in 0..n_fns {
            let desc = fn_descs[slot];
            pack_one_fn_at(&fns[orig_ref[slot]], desc, &bb_ptr, &inst_ptr, &phi_ptr, &val_ptr);
            // SAFETY: single-threaded loop over `0..n_fns`.
            unsafe { stat_ptr.write(slot, FlatOptStats::default()) };
        }
    }
    Ok(())
}

struct ScannedOptMeta {
    meta: Vec<FnPackMeta>,
    orig_indices: Vec<usize>,
    pure_flags: Vec<bool>,
    total_blocks: usize,
    total_insts: usize,
    total_phis: usize,
    total_vals: usize,
}

/// Pure-CPU parallel eligibility scan over `&[Option<SsaFn>]` (ZERO `MetalContext` / GPU lock!).
/// Returns `None` immediately when fewer than `min_batch` functions qualify.
fn scan_opt_fns_meta(
    fns: &[Option<SsaFn>],
    leaf_codegen_only: bool,
    allow_fid: &(dyn Fn(usize) -> bool + Sync),
    min_batch: usize,
    cg_stats: Option<&CgRejectStats>,
) -> Option<ScannedOptMeta> {
    let n = fns.len();
    let mut meta = vec![FnPackMeta::default(); n];
    if n >= PAR_PACK_THRESHOLD {
        let meta_ptr = DisjointPtr::new(&mut meta);
        shared_pool().for_each_claimed(n, 64, |idx| {
            let Some(ref f) = fns[idx] else {
                return;
            };
            if !allow_fid(idx) {
                return;
            }
            if leaf_codegen_only {
                match check_codegen_leaf_eligible(f) {
                    Ok((b, i, p, v)) => {
                        if let Some(st) = cg_stats {
                            st.eligible.fetch_add(1, Ordering::Relaxed);
                        }
                        // SAFETY: `idx` is uniquely claimed.
                        unsafe {
                            meta_ptr.write(
                                idx,
                                FnPackMeta {
                                    bb_len: b as u8,
                                    inst_len: i as u8,
                                    phi_len: p as u8,
                                    val_len: v as u8,
                                    flags: 3,
                                },
                            );
                        }
                    }
                    Err(r) => {
                        if let Some(st) = cg_stats {
                            st.bump(r);
                        }
                    }
                }
            } else if let Some((b, i, p, v, pure)) = count_eligible(f) {
                let flags = 1u8 | (u8::from(pure) << 1);
                // SAFETY: `idx` is uniquely claimed.
                unsafe {
                    meta_ptr.write(
                        idx,
                        FnPackMeta { bb_len: b as u8, inst_len: i as u8, phi_len: p as u8, val_len: v as u8, flags },
                    );
                }
            }
        });
    } else {
        for (idx, slot) in fns.iter().enumerate() {
            let Some(ref f) = *slot else {
                continue;
            };
            if !allow_fid(idx) {
                continue;
            }
            if leaf_codegen_only {
                match check_codegen_leaf_eligible(f) {
                    Ok((b, i, p, v)) => {
                        if let Some(st) = cg_stats {
                            st.eligible.fetch_add(1, Ordering::Relaxed);
                        }
                        meta[idx] = FnPackMeta {
                            bb_len: b as u8,
                            inst_len: i as u8,
                            phi_len: p as u8,
                            val_len: v as u8,
                            flags: 3,
                        };
                    }
                    Err(r) => {
                        if let Some(st) = cg_stats {
                            st.bump(r);
                        }
                    }
                }
            } else if let Some((b, i, p, v, pure)) = count_eligible(f) {
                meta[idx] = FnPackMeta {
                    bb_len: b as u8,
                    inst_len: i as u8,
                    phi_len: p as u8,
                    val_len: v as u8,
                    flags: 1u8 | (u8::from(pure) << 1),
                };
            }
        }
    }

    let mut orig_indices = Vec::new();
    let mut pure_flags = Vec::new();
    let mut total_blocks = 0usize;
    let mut total_insts = 0usize;
    let mut total_phis = 0usize;
    let mut total_vals = 0usize;
    for (idx, m) in meta.iter().enumerate() {
        if (m.flags & 1) != 0 {
            orig_indices.push(idx);
            pure_flags.push((m.flags & 2) != 0);
            total_blocks += m.bb_len as usize;
            total_insts += m.inst_len as usize;
            total_phis += m.phi_len as usize;
            total_vals += m.val_len as usize;
        }
    }

    let n_fns = orig_indices.len();
    if n_fns < min_batch || n_fns == 0 {
        return None;
    }

    Some(ScannedOptMeta {
        meta,
        orig_indices,
        pure_flags,
        total_blocks,
        total_insts,
        total_phis,
        total_vals,
    })
}

/// O(N) 32-bucket descending LPT sort grouping homogeneous function sizes into 32-lane simdgroups
/// (`W136-05`: eliminates simdgroup divergence and tail stragglers on Apple Silicon GPU).
fn sort_indices_by_cost_desc(
    indices: &mut Vec<usize>,
    mut pure_flags: Option<&mut Vec<bool>>,
    meta: &[FnPackMeta],
) {
    let n = indices.len();
    if n < 64 {
        return;
    }
    let bucket_of = |orig_idx: usize| -> usize {
        let m = meta[orig_idx];
        ((m.inst_len as usize + 4 * m.bb_len as usize) >> 3).min(31)
    };
    let mut counts = [0usize; 32];
    for &orig_idx in indices.iter() {
        counts[bucket_of(orig_idx)] += 1;
    }
    let mut offsets = [0usize; 32];
    let mut cur = 0usize;
    for b in (0..32).rev() {
        offsets[b] = cur;
        cur += counts[b];
    }
    let mut sorted_idx = vec![0usize; n];
    if let Some(pf) = pure_flags.as_mut() {
        let mut sorted_pf = vec![false; n];
        for (&orig_idx, &p) in indices.iter().zip(pf.iter()) {
            let b = bucket_of(orig_idx);
            let dst = offsets[b];
            offsets[b] = dst + 1;
            sorted_idx[dst] = orig_idx;
            sorted_pf[dst] = p;
        }
        *indices = sorted_idx;
        **pf = sorted_pf;
    } else {
        for &orig_idx in indices.iter() {
            let b = bucket_of(orig_idx);
            let dst = offsets[b];
            offsets[b] = dst + 1;
            sorted_idx[dst] = orig_idx;
        }
        *indices = sorted_idx;
    }
}

/// Packs pre-scanned eligible functions from `&[Option<SsaFn>]` into `scratch` (zero clones, parallel).
fn pack_scanned_opt_fns_into(
    ctx: &MetalContext,
    fns: &[Option<SsaFn>],
    scratch: &mut ScratchBatch,
    leaf_codegen_only: bool,
    is_macos: bool,
    mut scanned: ScannedOptMeta,
) -> Result<(), String> {
    sort_indices_by_cost_desc(
        &mut scanned.orig_indices,
        Some(&mut scanned.pure_flags),
        &scanned.meta,
    );
    let n_fns = scanned.orig_indices.len();
    scratch.orig_indices = scanned.orig_indices;
    scratch.pure_flags = scanned.pure_flags;
    scratch.ensure_opt_buffers(
        ctx,
        n_fns,
        scanned.total_blocks,
        scanned.total_insts,
        scanned.total_phis,
        scanned.total_vals,
    )?;
    if leaf_codegen_only {
        scratch.ensure_codegen_buffers(ctx, n_fns)?;
    }

    let fn_s = &mut scratch.fns.as_mut().unwrap().as_mut_slice()[..n_fns];
    let mut cur_bb = 0u32;
    let mut cur_inst = 0u32;
    let mut cur_phi = 0u32;
    let mut cur_val = 0u32;
    for (slot, &orig_idx) in scratch.orig_indices.iter().enumerate() {
        let m = scanned.meta[orig_idx];
        fn_s[slot] = FlatFnDesc {
            inst_off: cur_inst,
            inst_len: m.inst_len as u32,
            bb_off: cur_bb,
            bb_len: m.bb_len as u32,
            phi_off: cur_phi,
            phi_len: m.phi_len as u32,
            val_off: cur_val,
            val_len: m.val_len as u32,
        };
        cur_bb += m.bb_len as u32;
        cur_inst += m.inst_len as u32;
        cur_phi += m.phi_len as u32;
        cur_val += m.val_len as u32;
    }

    let fn_descs: &[FlatFnDesc] = &scratch.fns.as_ref().unwrap().as_slice()[..n_fns];
    let orig_ref: &[usize] = &scratch.orig_indices;
    let bb_ptr = DisjointPtr::new(scratch.blocks.as_mut().unwrap().as_mut_slice());
    let inst_ptr = DisjointPtr::new(scratch.insts.as_mut().unwrap().as_mut_slice());
    let phi_ptr = DisjointPtr::new(scratch.phis.as_mut().unwrap().as_mut_slice());
    let val_ptr = DisjointPtr::new(scratch.val_tys.as_mut().unwrap().as_mut_slice());
    let stat_ptr = DisjointPtr::new(scratch.stats.as_mut().unwrap().as_mut_slice());

    if n_fns >= PAR_PACK_THRESHOLD {
        shared_pool().for_each_claimed(n_fns, 64, |slot| {
            let f = fns[orig_ref[slot]].as_ref().expect("packed fn present");
            if leaf_codegen_only {
                pack_one_codegen_fn_at(
                    f,
                    fn_descs[slot],
                    is_macos,
                    &bb_ptr,
                    &inst_ptr,
                    &phi_ptr,
                    &val_ptr,
                );
            } else {
                pack_one_fn_at(f, fn_descs[slot], &bb_ptr, &inst_ptr, &phi_ptr, &val_ptr);
            }
            // SAFETY: `slot` is uniquely claimed.
            unsafe { stat_ptr.write(slot, FlatOptStats::default()) };
        });
    } else {
        for slot in 0..n_fns {
            let f = fns[orig_ref[slot]].as_ref().expect("packed fn present");
            if leaf_codegen_only {
                pack_one_codegen_fn_at(
                    f,
                    fn_descs[slot],
                    is_macos,
                    &bb_ptr,
                    &inst_ptr,
                    &phi_ptr,
                    &val_ptr,
                );
            } else {
                pack_one_fn_at(f, fn_descs[slot], &bb_ptr, &inst_ptr, &phi_ptr, &val_ptr);
            }
            // SAFETY: single-threaded loop over `0..n_fns`.
            unsafe { stat_ptr.write(slot, FlatOptStats::default()) };
        }
    }
    Ok(())
}

/// Packs every Phase-3 codegen-eligible `1..=32`-block function in `fns` (RPO ordering, dense
/// live `Val` compaction, and LPT simdgroup size-bucketing for `>= 64` fns) into unified memory.
pub fn pack_codegen_fns(ctx: &MetalContext, fns: &[SsaFn]) -> Result<FlatSsaBatch, String> {
    pack_codegen_fns_for_target(ctx, fns, true)
}

/// Same as [`pack_codegen_fns`] with explicit `is_macos` flag (`false` emits Linux ELF `TailCall::Ext`).
pub fn pack_codegen_fns_for_target(
    ctx: &MetalContext,
    fns: &[SsaFn],
    is_macos: bool,
) -> Result<FlatSsaBatch, String> {
    let n = fns.len();
    let mut meta = vec![FnPackMeta::default(); n];
    if n >= PAR_PACK_THRESHOLD {
        let meta_ptr = DisjointPtr::new(&mut meta);
        shared_pool().for_each_claimed(n, 64, |idx| {
            if let Some((b, i, p, v)) = count_codegen_leaf_eligible(&fns[idx]) {
                // SAFETY: `idx` is uniquely claimed.
                unsafe {
                    meta_ptr.write(
                        idx,
                        FnPackMeta {
                            bb_len: b as u8,
                            inst_len: i as u8,
                            phi_len: p as u8,
                            val_len: v as u8,
                            flags: 3,
                        },
                    );
                }
            }
        });
    } else {
        for (idx, f) in fns.iter().enumerate() {
            if let Some((b, i, p, v)) = count_codegen_leaf_eligible(f) {
                meta[idx] = FnPackMeta {
                    bb_len: b as u8,
                    inst_len: i as u8,
                    phi_len: p as u8,
                    val_len: v as u8,
                    flags: 3,
                };
            }
        }
    }

    let mut orig_indices = Vec::new();
    let mut total_blocks = 0usize;
    let mut total_insts = 0usize;
    let mut total_phis = 0usize;
    let mut total_vals = 0usize;
    for (idx, m) in meta.iter().enumerate() {
        if (m.flags & 1) != 0 {
            orig_indices.push(idx);
            total_blocks += m.bb_len as usize;
            total_insts += m.inst_len as usize;
            total_phis += m.phi_len as usize;
            total_vals += m.val_len as usize;
        }
    }

    sort_indices_by_cost_desc(&mut orig_indices, None, &meta);
    let n_fns = orig_indices.len();
    let mut fn_buf = ctx.alloc_buffer::<FlatFnDesc>(n_fns.max(1))?;
    let mut bb_buf = ctx.alloc_buffer::<FlatBlock>(total_blocks.max(1))?;
    let mut inst_buf = ctx.alloc_buffer::<FlatInst>(total_insts.max(1))?;
    let mut phi_buf = ctx.alloc_buffer::<FlatPhi>(total_phis.max(1))?;
    let mut val_buf = ctx.alloc_buffer::<u8>(total_vals.max(1))?;
    let mut stat_buf = ctx.alloc_buffer::<FlatOptStats>(n_fns.max(1))?;
    fn_buf.truncate(n_fns);
    bb_buf.truncate(total_blocks);
    inst_buf.truncate(total_insts);
    phi_buf.truncate(total_phis);
    val_buf.truncate(total_vals);
    stat_buf.truncate(n_fns);

    if n_fns > 0 {
        let fn_s = fn_buf.as_mut_slice();
        let mut cur_bb = 0u32;
        let mut cur_inst = 0u32;
        let mut cur_phi = 0u32;
        let mut cur_val = 0u32;
        for (slot, &orig_idx) in orig_indices.iter().enumerate() {
            let m = meta[orig_idx];
            fn_s[slot] = FlatFnDesc {
                inst_off: cur_inst,
                inst_len: m.inst_len as u32,
                bb_off: cur_bb,
                bb_len: m.bb_len as u32,
                phi_off: cur_phi,
                phi_len: m.phi_len as u32,
                val_off: cur_val,
                val_len: m.val_len as u32,
            };
            cur_bb += m.bb_len as u32;
            cur_inst += m.inst_len as u32;
            cur_phi += m.phi_len as u32;
            cur_val += m.val_len as u32;
        }
        let fn_descs = fn_buf.as_slice();
        let bb_ptr = DisjointPtr::new(bb_buf.as_mut_slice());
        let inst_ptr = DisjointPtr::new(inst_buf.as_mut_slice());
        let phi_ptr = DisjointPtr::new(phi_buf.as_mut_slice());
        let val_ptr = DisjointPtr::new(val_buf.as_mut_slice());
        let orig_ref: &[usize] = &orig_indices;
        if n_fns >= PAR_PACK_THRESHOLD {
            shared_pool().for_each_claimed(n_fns, 64, |slot| {
                pack_one_codegen_fn_at(
                    &fns[orig_ref[slot]],
                    fn_descs[slot],
                    is_macos,
                    &bb_ptr,
                    &inst_ptr,
                    &phi_ptr,
                    &val_ptr,
                );
            });
        } else {
            for slot in 0..n_fns {
                pack_one_codegen_fn_at(
                    &fns[orig_ref[slot]],
                    fn_descs[slot],
                    is_macos,
                    &bb_ptr,
                    &inst_ptr,
                    &phi_ptr,
                    &val_ptr,
                );
            }
        }
    }

    Ok(FlatSsaBatch {
        fns: fn_buf,
        blocks: bb_buf,
        insts: inst_buf,
        phis: phi_buf,
        val_tys: val_buf,
        stats: stat_buf,
        orig_indices,
    })
}

/// Packs every eligible small acyclic function in `fns` directly into zero-copy unified-memory
/// SoA `GpuBuffer`s owned by `ctx` (using parallel two-pass packing on `shared_pool()` when
/// `fns.len() >= 256`, writing straight into `StorageModeShared` memory).
pub fn pack_small_fns(ctx: &MetalContext, fns: &[SsaFn]) -> Result<FlatSsaBatch, String> {
    let n = fns.len();
    let mut meta = vec![FnPackMeta::default(); n];
    if n >= PAR_PACK_THRESHOLD {
        let meta_ptr = DisjointPtr::new(&mut meta);
        shared_pool().for_each_claimed(n, 64, |idx| {
            if let Some((b, i, p, v, pure)) = count_eligible(&fns[idx]) {
                let flags = 1u8 | (u8::from(pure) << 1);
                // SAFETY: `idx` is uniquely claimed.
                unsafe {
                    meta_ptr.write(
                        idx,
                        FnPackMeta { bb_len: b as u8, inst_len: i as u8, phi_len: p as u8, val_len: v as u8, flags },
                    );
                }
            }
        });
    } else {
        for (idx, f) in fns.iter().enumerate() {
            if let Some((b, i, p, v, pure)) = count_eligible(f) {
                meta[idx] = FnPackMeta {
                    bb_len: b as u8,
                    inst_len: i as u8,
                    phi_len: p as u8,
                    val_len: v as u8,
                    flags: 1u8 | (u8::from(pure) << 1),
                };
            }
        }
    }

    let mut orig_indices = Vec::new();
    let mut total_blocks = 0usize;
    let mut total_insts = 0usize;
    let mut total_phis = 0usize;
    let mut total_vals = 0usize;
    for (idx, m) in meta.iter().enumerate() {
        if (m.flags & 1) != 0 {
            orig_indices.push(idx);
            total_blocks += m.bb_len as usize;
            total_insts += m.inst_len as usize;
            total_phis += m.phi_len as usize;
            total_vals += m.val_len as usize;
        }
    }

    sort_indices_by_cost_desc(&mut orig_indices, None, &meta);
    let n_fns = orig_indices.len();
    let mut fn_buf = ctx.alloc_buffer::<FlatFnDesc>(n_fns.max(1))?;
    let mut bb_buf = ctx.alloc_buffer::<FlatBlock>(total_blocks.max(1))?;
    let mut inst_buf = ctx.alloc_buffer::<FlatInst>(total_insts.max(1))?;
    let mut phi_buf = ctx.alloc_buffer::<FlatPhi>(total_phis.max(1))?;
    let mut val_buf = ctx.alloc_buffer::<u8>(total_vals.max(1))?;
    let mut stat_buf = ctx.alloc_buffer::<FlatOptStats>(n_fns.max(1))?;
    fn_buf.truncate(n_fns);
    bb_buf.truncate(total_blocks);
    inst_buf.truncate(total_insts);
    phi_buf.truncate(total_phis);
    val_buf.truncate(total_vals);
    stat_buf.truncate(n_fns);

    if n_fns > 0 {
        let fn_s = fn_buf.as_mut_slice();
        let mut cur_bb = 0u32;
        let mut cur_inst = 0u32;
        let mut cur_phi = 0u32;
        let mut cur_val = 0u32;
        for (slot, &orig_idx) in orig_indices.iter().enumerate() {
            let m = meta[orig_idx];
            fn_s[slot] = FlatFnDesc {
                inst_off: cur_inst,
                inst_len: m.inst_len as u32,
                bb_off: cur_bb,
                bb_len: m.bb_len as u32,
                phi_off: cur_phi,
                phi_len: m.phi_len as u32,
                val_off: cur_val,
                val_len: m.val_len as u32,
            };
            cur_bb += m.bb_len as u32;
            cur_inst += m.inst_len as u32;
            cur_phi += m.phi_len as u32;
            cur_val += m.val_len as u32;
        }

        let fn_descs: &[FlatFnDesc] = fn_buf.as_slice();
        let orig_ref: &[usize] = &orig_indices;
        let bb_ptr = DisjointPtr::new(bb_buf.as_mut_slice());
        let inst_ptr = DisjointPtr::new(inst_buf.as_mut_slice());
        let phi_ptr = DisjointPtr::new(phi_buf.as_mut_slice());
        let val_ptr = DisjointPtr::new(val_buf.as_mut_slice());
        let stat_ptr = DisjointPtr::new(stat_buf.as_mut_slice());

        if n_fns >= PAR_PACK_THRESHOLD {
            shared_pool().for_each_claimed(n_fns, 64, |slot| {
                pack_one_fn_at(&fns[orig_ref[slot]], fn_descs[slot], &bb_ptr, &inst_ptr, &phi_ptr, &val_ptr);
                // SAFETY: `slot` is uniquely claimed.
                unsafe { stat_ptr.write(slot, FlatOptStats::default()) };
            });
        } else {
            for slot in 0..n_fns {
                pack_one_fn_at(&fns[orig_ref[slot]], fn_descs[slot], &bb_ptr, &inst_ptr, &phi_ptr, &val_ptr);
                // SAFETY: single-threaded loop over `0..n_fns`.
                unsafe { stat_ptr.write(slot, FlatOptStats::default()) };
            }
        }
    }

    Ok(FlatSsaBatch {
        fns: fn_buf,
        blocks: bb_buf,
        insts: inst_buf,
        phis: phi_buf,
        val_tys: val_buf,
        stats: stat_buf,
        orig_indices,
    })
}

fn unpack_one_fn(
    desc: FlatFnDesc,
    bb_s: &[FlatBlock],
    inst_s: &[FlatInst],
    phi_s: &[FlatPhi],
    out: &mut SsaFn,
) {
    let bb_base = desc.bb_off as usize;
    let bb_len = desc.bb_len as usize;

    let mut old_to_new = [INVALID_BB; MAX_BLOCKS];
    let mut new_count = 0u8;
    for b in 0..bb_len {
        if bb_s[bb_base + b].reachable != 0 {
            old_to_new[b] = new_count;
            new_count += 1;
        }
    }

    // Compute surviving predecessor bitmasks (indexed by old block id) so pruned branches
    // never leave dangling predecessor entries inside surviving `Phi` nodes.
    let mut pred_mask = [0u8; MAX_BLOCKS];
    for b in 0..bb_len {
        let fb = &bb_s[bb_base + b];
        if fb.reachable == 0 {
            continue;
        }
        match fb.term_kind {
            TERM_JUMP => {
                if (fb.succ0 as usize) < bb_len {
                    pred_mask[fb.succ0 as usize] |= 1u8 << b;
                }
            }
            TERM_BR_IF | TERM_BR_ICMP | TERM_BR_ICMP_IMM => {
                if (fb.succ0 as usize) < bb_len {
                    pred_mask[fb.succ0 as usize] |= 1u8 << b;
                }
                if (fb.succ1 as usize) < bb_len {
                    pred_mask[fb.succ1 as usize] |= 1u8 << b;
                }
            }
            _ => {}
        }
    }

    let mut new_blocks = Vec::with_capacity(new_count as usize);
    for b in 0..bb_len {
        let fb = &bb_s[bb_base + b];
        if fb.reachable == 0 {
            continue;
        }
        let mut phis = Vec::new();
        let mut insts = Vec::with_capacity(fb.inst_len as usize);

        let p0 = fb.phi_off as usize;
        let p1 = p0 + fb.phi_len as usize;
        for fp in &phi_s[p0..p1] {
            if (fp.flags & PHI_FLAG_DEAD) != 0 {
                continue;
            }
            if (fp.flags & PHI_FLAG_FOLDED_CONST) != 0 {
                insts.push(Inst::Const {
                    dst: Val(fp.dst as u32),
                    ty: decode_ty(fp.ty),
                    val: fp.folded_const,
                });
                continue;
            }
            let mut args = Vec::with_capacity(fp.n_args as usize);
            let mut seen_preds = 0u8;
            for k in 0..(fp.n_args as usize) {
                let old_p = fp.pred_bb[k] as usize;
                if old_p < bb_len && (pred_mask[b] & (1u8 << old_p)) != 0 {
                    let bit = 1u8 << old_p;
                    if (seen_preds & bit) == 0 {
                        seen_preds |= bit;
                        args.push((BlockId(old_to_new[old_p] as u32), Val(fp.arg_val[k] as u32)));
                    }
                }
            }
            phis.push(Phi { dst: Val(fp.dst as u32), ty: decode_ty(fp.ty), args });
        }

        let i0 = fb.inst_off as usize;
        let i1 = i0 + fb.inst_len as usize;
        for fi in &inst_s[i0..i1] {
            if (fi.flags & INST_FLAG_DEAD) != 0 {
                continue;
            }
            insts.push(unpack_inst(fi));
        }

        let map_bb = |old: u8| BlockId(old_to_new[old as usize] as u32);
        let term = match fb.term_kind {
            TERM_JUMP => Terminator::Jump(map_bb(fb.succ0)),
            TERM_BR_IF => Terminator::BrIf {
                cond: Val(fb.term_a as u32),
                then_bb: map_bb(fb.succ0),
                else_bb: map_bb(fb.succ1),
            },
            TERM_BR_ICMP => Terminator::BrICmp {
                ty: decode_ty(fb.term_ty),
                op: decode_icmp(fb.term_op),
                lhs: Val(fb.term_a as u32),
                rhs: Val(fb.term_b as u32),
                then_bb: map_bb(fb.succ0),
                else_bb: map_bb(fb.succ1),
            },
            TERM_BR_ICMP_IMM => Terminator::BrICmpImm {
                ty: decode_ty(fb.term_ty),
                op: decode_icmp(fb.term_op),
                lhs: Val(fb.term_a as u32),
                imm: fb.term_imm,
                then_bb: map_bb(fb.succ0),
                else_bb: map_bb(fb.succ1),
            },
            TERM_RET => {
                let mut rets = Vec::with_capacity(fb.ret_len as usize);
                for k in 0..(fb.ret_len as usize) {
                    rets.push((
                        decode_abi_reg(fb.ret_regs[k]),
                        decode_ty(fb.ret_tys[k]),
                        Val(fb.ret_vals[k] as u32),
                    ));
                }
                Terminator::Ret(rets)
            }
            TERM_TRAP => Terminator::Trap,
            _ => Terminator::Unreachable,
        };

        new_blocks.push(Block {
            phis,
            insts,
            term,
            loop_depth: fb.loop_depth,
            is_cold: (fb.flags & BB_FLAG_COLD) != 0,
        });
    }

    out.blocks = new_blocks;
}

/// Unpacks an optimized [`FlatSsaBatch`] back into the corresponding `SsaFn`s in-place, pruning
/// dead instructions, dead phis, and unreachable blocks while preserving exact SSA validity.
pub fn unpack_into_fns(batch: &FlatSsaBatch, fns: &mut [SsaFn]) {
    let fn_s = batch.fns.as_slice();
    let bb_s = batch.blocks.as_slice();
    let inst_s = batch.insts.as_slice();
    let phi_s = batch.phis.as_slice();
    let n_fns = batch.orig_indices.len();

    if n_fns >= PAR_PACK_THRESHOLD {
        let orig_ref: &[usize] = &batch.orig_indices;
        let fns_ptr = DisjointPtr::new(fns);
        shared_pool().for_each_claimed(n_fns, 64, |slot| {
            // SAFETY: every `orig_ref[slot]` is strictly unique.
            let target = unsafe { fns_ptr.get_mut(orig_ref[slot]) };
            unpack_one_fn(fn_s[slot], bb_s, inst_s, phi_s, target);
        });
    } else {
        for (slot, &orig_idx) in batch.orig_indices.iter().enumerate() {
            unpack_one_fn(fn_s[slot], bb_s, inst_s, phi_s, &mut fns[orig_idx]);
        }
    }
}

fn unpack_scratch_into_opt_fns(scratch: &ScratchBatch, fns: &mut [Option<SsaFn>]) {
    let n_fns = scratch.n_fns;
    if n_fns == 0 {
        return;
    }
    let fn_s = &scratch.fns.as_ref().unwrap().as_slice()[..n_fns];
    let bb_s = &scratch.blocks.as_ref().unwrap().as_slice()[..scratch.n_blocks];
    let inst_s = &scratch.insts.as_ref().unwrap().as_slice()[..scratch.n_insts];
    let phi_s = &scratch.phis.as_ref().unwrap().as_slice()[..scratch.n_phis];
    let stat_s = &scratch.stats.as_ref().unwrap().as_slice()[..n_fns];

    if n_fns >= PAR_PACK_THRESHOLD {
        let orig_ref: &[usize] = &scratch.orig_indices;
        let fns_ptr = DisjointPtr::new(fns);
        shared_pool().for_each_claimed(n_fns, 64, |slot| {
            if stat_s[slot].changed == 0 {
                return;
            }
            // SAFETY: every `orig_ref[slot]` is strictly unique.
            if let Some(target) = unsafe { fns_ptr.get_mut(orig_ref[slot]) } {
                unpack_one_fn(fn_s[slot], bb_s, inst_s, phi_s, target);
            }
        });
    } else {
        for (slot, &orig_idx) in scratch.orig_indices.iter().enumerate() {
            if stat_s[slot].changed == 0 {
                continue;
            }
            if let Some(ref mut target) = fns[orig_idx] {
                unpack_one_fn(fn_s[slot], bb_s, inst_s, phi_s, target);
            }
        }
    }
}

/// Dispatches the 3 Metal compute kernels (`sccp_const_fold`, `instcombine`, `dce_liveness`)
/// back-to-back in a single `CommandBatch` over `batch`. Returns hardware GPU execution time (ms).
pub fn dispatch_gpu(ctx: &mut MetalContext, batch: &mut FlatSsaBatch) -> Result<f64, String> {
    if batch.is_empty() {
        return Ok(0.0);
    }
    if !ctx.has_device() {
        return Err("MetalContext has no GPU device".to_string());
    }
    register(ctx)?;
    ctx.prewarm(&["sccp_const_fold", "instcombine", "dce_liveness"])?;
    let n_fns = batch.num_fns() as u32;
    let cmd = ctx.begin_batch()?;

    for kernel in ["sccp_const_fold", "instcombine", "dce_liveness"] {
        cmd.bind_pipeline(ctx.pipeline(kernel));
        cmd.set_buffer(0, &batch.fns);
        cmd.set_buffer(1, &batch.blocks);
        cmd.set_buffer(2, &batch.insts);
        cmd.set_buffer(3, &batch.phis);
        cmd.set_buffer(4, &batch.val_tys);
        cmd.set_buffer(5, &batch.stats);
        cmd.set_bytes(6, &n_fns);
        cmd.dispatch_threads(batch.num_fns(), TG_SIZE);
    }

    cmd.commit_and_wait()
}

fn dispatch_scratch_gpu_async(
    ctx: &mut MetalContext,
    scratch: &ScratchBatch,
) -> Result<PendingBatch, String> {
    if !ctx.has_device() {
        return Err("MetalContext has no GPU device".to_string());
    }
    register(ctx)?;
    ctx.prewarm(&["sccp_const_fold", "instcombine", "dce_liveness"])?;
    let n_fns = scratch.n_fns as u32;
    let cmd = ctx.begin_batch()?;
    let fns = scratch.fns.as_ref().unwrap();
    let blocks = scratch.blocks.as_ref().unwrap();
    let insts = scratch.insts.as_ref().unwrap();
    let phis = scratch.phis.as_ref().unwrap();
    let val_tys = scratch.val_tys.as_ref().unwrap();
    let stats = scratch.stats.as_ref().unwrap();

    for kernel in ["sccp_const_fold", "instcombine", "dce_liveness"] {
        cmd.bind_pipeline(ctx.pipeline(kernel));
        cmd.set_buffer(0, fns);
        cmd.set_buffer(1, blocks);
        cmd.set_buffer(2, insts);
        cmd.set_buffer(3, phis);
        cmd.set_buffer(4, val_tys);
        cmd.set_buffer(5, stats);
        cmd.set_bytes(6, &n_fns);
        cmd.dispatch_threads(scratch.n_fns, TG_SIZE);
    }

    Ok(cmd.commit())
}

#[cfg(test)]
fn dispatch_scratch_gpu(ctx: &mut MetalContext, scratch: &mut ScratchBatch) -> Result<f64, String> {
    if scratch.is_empty() {
        return Ok(0.0);
    }
    dispatch_scratch_gpu_async(ctx, scratch)?.wait()
}

/// Dispatches the Phase-3 `arm64_codegen_small_fns` Metal compute kernel over `batch`, emitting
/// ARM64 machine-code words directly in unified memory for `1..=4`-block acyclic leaf functions.
pub fn dispatch_arm64_codegen_gpu(
    ctx: &mut MetalContext,
    batch: &FlatSsaBatch,
) -> Result<(FlatCodegenOut, f64), String> {
    let n = batch.num_fns();
    if n == 0 {
        let mut descs = ctx.alloc_buffer::<FlatCodegenDesc>(1)?;
        let mut words = ctx.alloc_buffer::<u32>(1)?;
        descs.truncate(0);
        words.truncate(0);
        return Ok((FlatCodegenOut { descs, words }, 0.0));
    }
    if !ctx.has_device() {
        return Err("MetalContext has no GPU device".to_string());
    }
    register(ctx)?;
    ctx.prewarm(&["arm64_codegen_small_fns"])?;
    let descs = ctx.alloc_buffer::<FlatCodegenDesc>(n)?;
    let words = ctx.alloc_buffer::<u32>(n.saturating_mul(MAX_CODEGEN_WORDS))?;
    let n_fns = n as u32;
    let cmd = ctx.begin_batch()?;
    cmd.bind_pipeline(ctx.pipeline("arm64_codegen_small_fns"));
    cmd.set_buffer(0, &batch.fns);
    cmd.set_buffer(1, &batch.blocks);
    cmd.set_buffer(2, &batch.insts);
    cmd.set_buffer(3, &batch.phis);
    cmd.set_buffer(4, &batch.val_tys);
    cmd.set_buffer(5, &descs);
    cmd.set_buffer(6, &words);
    cmd.set_bytes(7, &n_fns);
    cmd.dispatch_threads(n, TG_SIZE);
    let ms = cmd.commit_and_wait()?;
    Ok((FlatCodegenOut { descs, words }, ms))
}

/// Dispatches the Phase-3 `arm64_codegen_small_fns_ws` persistent simdgroup atomic work-stealing
/// Metal compute kernel over `batch` (`W136-05`: bit-identical to [`dispatch_arm64_codegen_gpu`]).
pub fn dispatch_arm64_codegen_gpu_worksteal(
    ctx: &mut MetalContext,
    batch: &FlatSsaBatch,
) -> Result<(FlatCodegenOut, f64), String> {
    let n = batch.num_fns();
    if n == 0 {
        let mut descs = ctx.alloc_buffer::<FlatCodegenDesc>(1)?;
        let mut words = ctx.alloc_buffer::<u32>(1)?;
        descs.truncate(0);
        words.truncate(0);
        return Ok((FlatCodegenOut { descs, words }, 0.0));
    }
    if !ctx.has_device() {
        return Err("MetalContext has no GPU device".to_string());
    }
    register(ctx)?;
    ctx.prewarm(&["arm64_codegen_small_fns_ws"])?;
    let descs = ctx.alloc_buffer::<FlatCodegenDesc>(n)?;
    let words = ctx.alloc_buffer::<u32>(n.saturating_mul(MAX_CODEGEN_WORDS))?;
    let mut cursor = ctx.alloc_buffer::<u32>(1)?;
    cursor.as_mut_slice()[0] = 0;
    let n_fns = n as u32;
    let launch_threads = n.min(4096).max(TG_SIZE);
    let cmd = ctx.begin_batch()?;
    cmd.bind_pipeline(ctx.pipeline("arm64_codegen_small_fns_ws"));
    cmd.set_buffer(0, &batch.fns);
    cmd.set_buffer(1, &batch.blocks);
    cmd.set_buffer(2, &batch.insts);
    cmd.set_buffer(3, &batch.phis);
    cmd.set_buffer(4, &batch.val_tys);
    cmd.set_buffer(5, &descs);
    cmd.set_buffer(6, &words);
    cmd.set_buffer(7, &cursor);
    cmd.set_bytes(8, &n_fns);
    cmd.dispatch_threads(launch_threads, TG_SIZE);
    let ms = cmd.commit_and_wait()?;
    Ok((FlatCodegenOut { descs, words }, ms))
}

fn dispatch_scratch_arm64_codegen_gpu(
    ctx: &mut MetalContext,
    scratch: &mut ScratchBatch,
) -> Result<f64, String> {
    if scratch.is_empty() {
        return Ok(0.0);
    }
    if !ctx.has_device() {
        return Err("MetalContext has no GPU device".to_string());
    }
    register(ctx)?;
    let use_ws = std::env::var_os("CONCORDE_GPU_WORKSTEAL").is_some();
    let n_fns = scratch.n_fns as u32;
    if use_ws {
        ctx.prewarm(&["arm64_codegen_small_fns_ws"])?;
        scratch.cg_work_cursor.as_mut().unwrap().as_mut_slice()[0] = 0;
        let launch_threads = scratch.n_fns.min(4096).max(TG_SIZE);
        let cmd = ctx.begin_batch()?;
        cmd.bind_pipeline(ctx.pipeline("arm64_codegen_small_fns_ws"));
        cmd.set_buffer(0, scratch.fns.as_ref().unwrap());
        cmd.set_buffer(1, scratch.blocks.as_ref().unwrap());
        cmd.set_buffer(2, scratch.insts.as_ref().unwrap());
        cmd.set_buffer(3, scratch.phis.as_ref().unwrap());
        cmd.set_buffer(4, scratch.val_tys.as_ref().unwrap());
        cmd.set_buffer(5, scratch.cg_descs.as_ref().unwrap());
        cmd.set_buffer(6, scratch.cg_words.as_ref().unwrap());
        cmd.set_buffer(7, scratch.cg_work_cursor.as_ref().unwrap());
        cmd.set_bytes(8, &n_fns);
        cmd.dispatch_threads(launch_threads, TG_SIZE);
        cmd.commit_and_wait()
    } else {
        ctx.prewarm(&["arm64_codegen_small_fns"])?;
        let cmd = ctx.begin_batch()?;
        cmd.bind_pipeline(ctx.pipeline("arm64_codegen_small_fns"));
        cmd.set_buffer(0, scratch.fns.as_ref().unwrap());
        cmd.set_buffer(1, scratch.blocks.as_ref().unwrap());
        cmd.set_buffer(2, scratch.insts.as_ref().unwrap());
        cmd.set_buffer(3, scratch.phis.as_ref().unwrap());
        cmd.set_buffer(4, scratch.val_tys.as_ref().unwrap());
        cmd.set_buffer(5, scratch.cg_descs.as_ref().unwrap());
        cmd.set_buffer(6, scratch.cg_words.as_ref().unwrap());
        cmd.set_bytes(7, &n_fns);
        cmd.dispatch_threads(scratch.n_fns, TG_SIZE);
        cmd.commit_and_wait()
    }
}

// ============================================================================
// Bit-Exact CPU Reference Oracle (mirrors the 3 MSL kernels 1-for-1)
// ============================================================================

#[inline]
fn cpu_sext_i64(ty: u8, v: u64) -> i64 {
    match ty {
        0 => (v as u8 as i8) as i64,
        1 => (v as u16 as i16) as i64,
        2 => (v as u32 as i32) as i64,
        _ => v as i64,
    }
}

#[inline]
fn cpu_min_signed(ty: u8) -> i64 {
    match ty {
        0 => i8::MIN as i64,
        1 => i16::MIN as i64,
        2 => i32::MIN as i64,
        _ => i64::MIN,
    }
}

fn cpu_eval_int_bin(ty: u8, op: u8, lhs: u64, rhs: u64) -> Option<u64> {
    if !ty_is_scalar_gpr(ty) {
        return None;
    }
    let mask = ty_mask(ty);
    let bits = ty_bits(ty);
    let a = lhs & mask;
    let b = rhs & mask;
    let sh = (b as u32) & (bits - 1);
    let res = match op {
        0 => a.wrapping_add(b),
        1 => a.wrapping_sub(b),
        2 => a.wrapping_mul(b),
        3 => {
            if b == 0 {
                return None;
            }
            a / b
        }
        4 => {
            let sa = cpu_sext_i64(ty, a);
            let sb = cpu_sext_i64(ty, b);
            if sb == 0 || (sa == cpu_min_signed(ty) && sb == -1) {
                return None;
            }
            sa.wrapping_div(sb) as u64
        }
        5 => {
            if b == 0 {
                return None;
            }
            a % b
        }
        6 => {
            let sa = cpu_sext_i64(ty, a);
            let sb = cpu_sext_i64(ty, b);
            if sb == 0 || (sa == cpu_min_signed(ty) && sb == -1) {
                return None;
            }
            sa.wrapping_rem(sb) as u64
        }
        7 => a & b,
        8 => a | b,
        9 => a ^ b,
        10 => a.wrapping_shl(sh),
        11 => a.wrapping_shr(sh),
        12 => (cpu_sext_i64(ty, a).wrapping_shr(sh)) as u64,
        13 => match ty {
            2 => (((a as u32) as u64) * ((b as u32) as u64)) >> 32,
            3 | 7 => (((a as u128) * (b as u128)) >> 64) as u64,
            _ => return None,
        },
        14 => match ty {
            2 => ((((a as u32 as i32) as i64) * ((b as u32 as i32) as i64)) >> 32) as u32 as u64,
            3 | 7 => ((((a as i64) as i128) * ((b as i64) as i128)) >> 64) as u64,
            _ => return None,
        },
        15 => {
            if sh == 0 {
                a
            } else {
                (a >> sh) | (a << (bits - sh))
            }
        }
        _ => return None,
    };
    Some(res & mask)
}

fn cpu_eval_int_un(ty: u8, op: u8, src: u64) -> Option<u64> {
    if !ty_is_scalar_gpr(ty) {
        return None;
    }
    let mask = ty_mask(ty);
    let a = src & mask;
    let res = match op {
        0 => a.wrapping_neg(),
        1 => !a,
        2 => match ty {
            0 => (a as u8).leading_zeros() as u64,
            1 => (a as u16).leading_zeros() as u64,
            2 => (a as u32).leading_zeros() as u64,
            _ => a.leading_zeros() as u64,
        },
        3 => match ty {
            0 => (a as u8).reverse_bits() as u64,
            1 => (a as u16).reverse_bits() as u64,
            2 => (a as u32).reverse_bits() as u64,
            _ => a.reverse_bits(),
        },
        4 => match ty {
            0 => a,
            1 => (a as u16).swap_bytes() as u64,
            2 => (a as u32).swap_bytes() as u64,
            _ => a.swap_bytes(),
        },
        5 => a.count_ones() as u64,
        _ => return None,
    };
    Some(res & mask)
}

fn cpu_eval_icmp(ty: u8, op: u8, lhs: u64, rhs: u64) -> Option<u64> {
    if !ty_is_scalar_gpr(ty) {
        return None;
    }
    let mask = ty_mask(ty);
    let a = lhs & mask;
    let b = rhs & mask;
    let sa = cpu_sext_i64(ty, a);
    let sb = cpu_sext_i64(ty, b);
    let r = match op {
        0 => a == b,
        1 => a != b,
        2 => a < b,
        3 => a <= b,
        4 => a > b,
        5 => a >= b,
        6 => sa < sb,
        7 => sa <= sb,
        8 => sa > sb,
        9 => sa >= sb,
        _ => return None,
    };
    Some(u64::from(r))
}

#[inline]
fn cpu_swap_icmp(op: u8) -> u8 {
    match op {
        0 => 0,
        1 => 1,
        2 => 4,
        3 => 5,
        4 => 2,
        5 => 3,
        6 => 8,
        7 => 9,
        8 => 6,
        _ => 7,
    }
}

#[inline]
fn cpu_resolve_alias(alias: &[u8; MAX_VALS], v: u16) -> u16 {
    if v == INVALID_VAL || (v as usize) >= MAX_VALS {
        return v;
    }
    let a = alias[v as usize];
    if a == INVALID_BB { v } else { a as u16 }
}

fn cpu_rewrite_inst_uses(fi: &mut FlatInst, alias: &[u8; MAX_VALS]) {
    match fi.opcode {
        OP_COPY | OP_INT_BIN_IMM | OP_INT_UN | OP_ICMP_IMM | OP_ZEXT | OP_SEXT | OP_TRUNC
        | OP_BITCAST | OP_LOAD | OP_SLOT_STORE => {
            fi.a = cpu_resolve_alias(alias, fi.a);
        }
        OP_INT_BIN | OP_ICMP | OP_PTR_IDX | OP_LOAD_IDX | OP_STORE => {
            fi.a = cpu_resolve_alias(alias, fi.a);
            fi.b = cpu_resolve_alias(alias, fi.b);
        }
        OP_SELECT | OP_STORE_IDX => {
            fi.a = cpu_resolve_alias(alias, fi.a);
            fi.b = cpu_resolve_alias(alias, fi.b);
            fi.c = cpu_resolve_alias(alias, fi.c);
        }
        _ => {}
    }
}

fn cpu_rewrite_term_uses(fb: &mut FlatBlock, alias: &[u8; MAX_VALS]) {
    match fb.term_kind {
        TERM_BR_IF | TERM_BR_ICMP_IMM => {
            fb.term_a = cpu_resolve_alias(alias, fb.term_a);
        }
        TERM_BR_ICMP => {
            fb.term_a = cpu_resolve_alias(alias, fb.term_a);
            fb.term_b = cpu_resolve_alias(alias, fb.term_b);
        }
        TERM_RET => {
            for k in 0..(fb.ret_len as usize) {
                fb.ret_vals[k] = cpu_resolve_alias(alias, fb.ret_vals[k]);
            }
        }
        _ => {}
    }
}

fn sccp_const_fold_fn_cpu(
    desc: FlatFnDesc,
    blocks: &mut [FlatBlock],
    insts: &mut [FlatInst],
    phis: &mut [FlatPhi],
    val_tys: &[u8],
    stats: &mut FlatOptStats,
) {
    let bb_base = desc.bb_off as usize;
    let bb_len = desc.bb_len as usize;
    let val_base = desc.val_off as usize;
    let mut reach_mask: u8 = 1u8;
    let mut edge_reach = [0u8; MAX_BLOCKS];
    let mut const_mask: u64 = 0u64;
    let mut const_val = [0u64; MAX_VALS];
    let mut alias = [INVALID_BB; MAX_VALS];

    for b in 0..bb_len {
        let is_reach = (reach_mask & (1u8 << b)) != 0;
        blocks[bb_base + b].reachable = u8::from(is_reach);
        if !is_reach {
            continue;
        }

        let p0 = blocks[bb_base + b].phi_off as usize;
        let p1 = p0 + blocks[bb_base + b].phi_len as usize;
        for fp in &mut phis[p0..p1] {
            let mut n_reach = 0u32;
            let mut all_const = true;
            let mut same_const = true;
            let mut first_const = 0u64;
            let mut same_val = true;
            let mut first_val = INVALID_VAL;

            for k in 0..(fp.n_args as usize) {
                let pred = fp.pred_bb[k];
                if pred >= MAX_BLOCKS as u8 || (edge_reach[b] & (1u8 << pred)) == 0 {
                    continue;
                }
                let v = cpu_resolve_alias(&alias, fp.arg_val[k]);
                fp.arg_val[k] = v;
                let v_is_const = v < MAX_VALS as u16 && (const_mask & (1u64 << v)) != 0;
                if n_reach == 0 {
                    first_val = v;
                    if v_is_const {
                        first_const = const_val[v as usize];
                    } else {
                        all_const = false;
                    }
                } else {
                    if v != first_val {
                        same_val = false;
                    }
                    if !v_is_const {
                        all_const = false;
                    } else if all_const && const_val[v as usize] != first_const {
                        same_const = false;
                    }
                }
                n_reach += 1;
            }

            if n_reach > 0 && all_const && same_const {
                fp.flags |= PHI_FLAG_FOLDED_CONST;
                fp.folded_const = first_const;
                const_mask |= 1u64 << fp.dst;
                const_val[fp.dst as usize] = first_const;
                stats.phis_folded += 1;
                stats.changed = 1;
            } else if n_reach > 0 && same_val && first_val != INVALID_VAL {
                alias[fp.dst as usize] = first_val as u8;
                stats.phis_folded += 1;
                stats.changed = 1;
            }
        }

        let i0 = blocks[bb_base + b].inst_off as usize;
        let i1 = i0 + blocks[bb_base + b].inst_len as usize;
        for fi in &mut insts[i0..i1] {
            if (fi.flags & INST_FLAG_DEAD) != 0 {
                continue;
            }
            cpu_rewrite_inst_uses(fi, &alias);

            match fi.opcode {
                OP_CONST => {
                    if ty_is_scalar_gpr(fi.ty) {
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = fi.imm & ty_mask(fi.ty);
                    }
                }
                OP_COPY => {
                    let src = fi.a;
                    if src < MAX_VALS as u16 && (const_mask & (1u64 << src)) != 0 && ty_is_scalar_gpr(fi.ty) {
                        let c = const_val[src as usize] & ty_mask(fi.ty);
                        fi.opcode = OP_CONST;
                        fi.a = INVALID_VAL;
                        fi.imm = c;
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = c;
                        stats.consts_folded += 1;
                        stats.changed = 1;
                    } else if src < MAX_VALS as u16 {
                        alias[fi.dst as usize] = src as u8;
                    }
                }
                OP_INT_BIN => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    let b_c = fi.b < MAX_VALS as u16 && (const_mask & (1u64 << fi.b)) != 0;
                    if a_c && b_c {
                        if let Some(c) =
                            cpu_eval_int_bin(fi.ty, fi.subop, const_val[fi.a as usize], const_val[fi.b as usize])
                        {
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.a = INVALID_VAL;
                            fi.b = INVALID_VAL;
                            fi.imm = c;
                            fi.flags &= !INST_FLAG_SIDE_EFFECT;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                        }
                    }
                }
                OP_INT_BIN_IMM => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if a_c {
                        if let Some(c) = cpu_eval_int_bin(fi.ty, fi.subop, const_val[fi.a as usize], fi.imm) {
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.a = INVALID_VAL;
                            fi.imm = c;
                            fi.flags &= !INST_FLAG_SIDE_EFFECT;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                        }
                    }
                }
                OP_INT_UN => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if a_c {
                        if let Some(c) = cpu_eval_int_un(fi.ty, fi.subop, const_val[fi.a as usize]) {
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.a = INVALID_VAL;
                            fi.imm = c;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                        }
                    }
                }
                OP_ICMP => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    let b_c = fi.b < MAX_VALS as u16 && (const_mask & (1u64 << fi.b)) != 0;
                    if a_c && b_c {
                        if let Some(c) =
                            cpu_eval_icmp(fi.ty, fi.subop, const_val[fi.a as usize], const_val[fi.b as usize])
                        {
                            let dst_ty = val_tys[val_base + fi.dst as usize];
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.ty = dst_ty;
                            fi.a = INVALID_VAL;
                            fi.b = INVALID_VAL;
                            fi.imm = c;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                        }
                    }
                }
                OP_ICMP_IMM => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if a_c {
                        if let Some(c) = cpu_eval_icmp(fi.ty, fi.subop, const_val[fi.a as usize], fi.imm) {
                            let dst_ty = val_tys[val_base + fi.dst as usize];
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.ty = dst_ty;
                            fi.a = INVALID_VAL;
                            fi.imm = c;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                        }
                    }
                }
                OP_SELECT => {
                    let cond_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if cond_c {
                        let chosen = if const_val[fi.a as usize] != 0 { fi.b } else { fi.c };
                        if chosen < MAX_VALS as u16
                            && (const_mask & (1u64 << chosen)) != 0
                            && ty_is_scalar_gpr(fi.ty)
                        {
                            let c = const_val[chosen as usize] & ty_mask(fi.ty);
                            fi.opcode = OP_CONST;
                            fi.a = INVALID_VAL;
                            fi.b = INVALID_VAL;
                            fi.c = INVALID_VAL;
                            fi.imm = c;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                        } else {
                            fi.opcode = OP_COPY;
                            fi.a = chosen;
                            fi.b = INVALID_VAL;
                            fi.c = INVALID_VAL;
                            if chosen < MAX_VALS as u16 {
                                alias[fi.dst as usize] = chosen as u8;
                            }
                        }
                        stats.consts_folded += 1;
                        stats.changed = 1;
                    } else if fi.b == fi.c {
                        let chosen = fi.b;
                        fi.opcode = OP_COPY;
                        fi.a = chosen;
                        fi.b = INVALID_VAL;
                        fi.c = INVALID_VAL;
                        if chosen < MAX_VALS as u16 {
                            alias[fi.dst as usize] = chosen as u8;
                        }
                        stats.insts_simplified += 1;
                        stats.changed = 1;
                    }
                }
                OP_ZEXT | OP_TRUNC => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if a_c && ty_is_scalar_gpr(fi.ty) && ty_is_scalar_gpr(fi.src_ty) {
                        let c = (const_val[fi.a as usize] & ty_mask(fi.src_ty)) & ty_mask(fi.ty);
                        fi.opcode = OP_CONST;
                        fi.src_ty = 0;
                        fi.a = INVALID_VAL;
                        fi.imm = c;
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = c;
                        stats.consts_folded += 1;
                        stats.changed = 1;
                    }
                }
                OP_SEXT => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if a_c && ty_is_scalar_gpr(fi.ty) && ty_is_scalar_gpr(fi.src_ty) {
                        let c = (cpu_sext_i64(fi.src_ty, const_val[fi.a as usize]) as u64) & ty_mask(fi.ty);
                        fi.opcode = OP_CONST;
                        fi.src_ty = 0;
                        fi.a = INVALID_VAL;
                        fi.imm = c;
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = c;
                        stats.consts_folded += 1;
                        stats.changed = 1;
                    }
                }
                OP_BITCAST => {
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if a_c && ty_is_scalar_gpr(fi.ty) {
                        let c = const_val[fi.a as usize] & ty_mask(fi.ty);
                        fi.opcode = OP_CONST;
                        fi.a = INVALID_VAL;
                        fi.imm = c;
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = c;
                        stats.consts_folded += 1;
                        stats.changed = 1;
                    }
                }
                _ => {}
            }
        }

        let fb = &mut blocks[bb_base + b];
        cpu_rewrite_term_uses(fb, &alias);
        let b_bit = 1u8 << b;
        match fb.term_kind {
            TERM_JUMP => {
                if (fb.succ0 as usize) < bb_len {
                    reach_mask |= 1u8 << fb.succ0;
                    edge_reach[fb.succ0 as usize] |= b_bit;
                }
            }
            TERM_BR_IF => {
                if fb.term_a < MAX_VALS as u16 && (const_mask & (1u64 << fb.term_a)) != 0 {
                    let taken = if const_val[fb.term_a as usize] != 0 { fb.succ0 } else { fb.succ1 };
                    fb.term_kind = TERM_JUMP;
                    fb.term_a = INVALID_VAL;
                    fb.succ0 = taken;
                    fb.succ1 = INVALID_BB;
                    if (taken as usize) < bb_len {
                        reach_mask |= 1u8 << taken;
                        edge_reach[taken as usize] |= b_bit;
                    }
                    stats.branches_folded += 1;
                    stats.changed = 1;
                } else {
                    if (fb.succ0 as usize) < bb_len {
                        reach_mask |= 1u8 << fb.succ0;
                        edge_reach[fb.succ0 as usize] |= b_bit;
                    }
                    if (fb.succ1 as usize) < bb_len {
                        reach_mask |= 1u8 << fb.succ1;
                        edge_reach[fb.succ1 as usize] |= b_bit;
                    }
                }
            }
            TERM_BR_ICMP => {
                let a_c = fb.term_a < MAX_VALS as u16 && (const_mask & (1u64 << fb.term_a)) != 0;
                let b_c = fb.term_b < MAX_VALS as u16 && (const_mask & (1u64 << fb.term_b)) != 0;
                if a_c && b_c {
                    if let Some(res) = cpu_eval_icmp(
                        fb.term_ty,
                        fb.term_op,
                        const_val[fb.term_a as usize],
                        const_val[fb.term_b as usize],
                    ) {
                        let taken = if res != 0 { fb.succ0 } else { fb.succ1 };
                        fb.term_kind = TERM_JUMP;
                        fb.term_a = INVALID_VAL;
                        fb.term_b = INVALID_VAL;
                        fb.succ0 = taken;
                        fb.succ1 = INVALID_BB;
                        if (taken as usize) < bb_len {
                            reach_mask |= 1u8 << taken;
                            edge_reach[taken as usize] |= b_bit;
                        }
                        stats.branches_folded += 1;
                        stats.changed = 1;
                    } else {
                        if (fb.succ0 as usize) < bb_len {
                            reach_mask |= 1u8 << fb.succ0;
                            edge_reach[fb.succ0 as usize] |= b_bit;
                        }
                        if (fb.succ1 as usize) < bb_len {
                            reach_mask |= 1u8 << fb.succ1;
                            edge_reach[fb.succ1 as usize] |= b_bit;
                        }
                    }
                } else {
                    if (fb.succ0 as usize) < bb_len {
                        reach_mask |= 1u8 << fb.succ0;
                        edge_reach[fb.succ0 as usize] |= b_bit;
                    }
                    if (fb.succ1 as usize) < bb_len {
                        reach_mask |= 1u8 << fb.succ1;
                        edge_reach[fb.succ1 as usize] |= b_bit;
                    }
                }
            }
            TERM_BR_ICMP_IMM => {
                let a_c = fb.term_a < MAX_VALS as u16 && (const_mask & (1u64 << fb.term_a)) != 0;
                if a_c {
                    if let Some(res) =
                        cpu_eval_icmp(fb.term_ty, fb.term_op, const_val[fb.term_a as usize], fb.term_imm)
                    {
                        let taken = if res != 0 { fb.succ0 } else { fb.succ1 };
                        fb.term_kind = TERM_JUMP;
                        fb.term_a = INVALID_VAL;
                        fb.succ0 = taken;
                        fb.succ1 = INVALID_BB;
                        if (taken as usize) < bb_len {
                            reach_mask |= 1u8 << taken;
                            edge_reach[taken as usize] |= b_bit;
                        }
                        stats.branches_folded += 1;
                        stats.changed = 1;
                    } else {
                        if (fb.succ0 as usize) < bb_len {
                            reach_mask |= 1u8 << fb.succ0;
                            edge_reach[fb.succ0 as usize] |= b_bit;
                        }
                        if (fb.succ1 as usize) < bb_len {
                            reach_mask |= 1u8 << fb.succ1;
                            edge_reach[fb.succ1 as usize] |= b_bit;
                        }
                    }
                } else {
                    if (fb.succ0 as usize) < bb_len {
                        reach_mask |= 1u8 << fb.succ0;
                        edge_reach[fb.succ0 as usize] |= b_bit;
                    }
                    if (fb.succ1 as usize) < bb_len {
                        reach_mask |= 1u8 << fb.succ1;
                        edge_reach[fb.succ1 as usize] |= b_bit;
                    }
                }
            }
            _ => {}
        }
    }
}

fn instcombine_fn_cpu(
    desc: FlatFnDesc,
    blocks: &mut [FlatBlock],
    insts: &mut [FlatInst],
    phis: &mut [FlatPhi],
    val_tys: &[u8],
    stats: &mut FlatOptStats,
) {
    let bb_base = desc.bb_off as usize;
    let bb_len = desc.bb_len as usize;
    let val_base = desc.val_off as usize;
    let mut const_mask: u64 = 0u64;
    let mut const_val = [0u64; MAX_VALS];
    let mut alias = [INVALID_BB; MAX_VALS];
    let mut un_op = [INVALID_BB; MAX_VALS];
    let mut un_src = [INVALID_BB; MAX_VALS];

    for b in 0..bb_len {
        if blocks[bb_base + b].reachable == 0 {
            continue;
        }
        let p0 = blocks[bb_base + b].phi_off as usize;
        let p1 = p0 + blocks[bb_base + b].phi_len as usize;
        for fp in &mut phis[p0..p1] {
            if (fp.flags & PHI_FLAG_DEAD) != 0 {
                continue;
            }
            if (fp.flags & PHI_FLAG_FOLDED_CONST) != 0 {
                const_mask |= 1u64 << fp.dst;
                const_val[fp.dst as usize] = fp.folded_const;
                continue;
            }
            for k in 0..(fp.n_args as usize) {
                fp.arg_val[k] = cpu_resolve_alias(&alias, fp.arg_val[k]);
            }
        }

        let i0 = blocks[bb_base + b].inst_off as usize;
        let i1 = i0 + blocks[bb_base + b].inst_len as usize;
        for fi in &mut insts[i0..i1] {
            if (fi.flags & INST_FLAG_DEAD) != 0 {
                continue;
            }
            cpu_rewrite_inst_uses(fi, &alias);

            // Commutative IntBin with constant operand -> canonical IntBinImm.
            if fi.opcode == OP_INT_BIN && ty_is_scalar_gpr(fi.ty) {
                let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                let b_c = fi.b < MAX_VALS as u16 && (const_mask & (1u64 << fi.b)) != 0;
                let is_comm = matches!(fi.subop, 0 | 2 | 7 | 8 | 9);
                if b_c && !a_c {
                    let imm = const_val[fi.b as usize] & ty_mask(fi.ty);
                    let traps = match fi.subop {
                        3 | 5 => imm == 0,
                        4 | 6 => imm == 0 || imm == ty_mask(fi.ty),
                        _ => false,
                    };
                    fi.opcode = OP_INT_BIN_IMM;
                    fi.b = INVALID_VAL;
                    fi.imm = imm;
                    if !traps {
                        fi.flags &= !INST_FLAG_SIDE_EFFECT;
                    }
                    stats.insts_simplified += 1;
                    stats.changed = 1;
                } else if a_c && !b_c && is_comm {
                    let imm = const_val[fi.a as usize] & ty_mask(fi.ty);
                    fi.opcode = OP_INT_BIN_IMM;
                    fi.a = fi.b;
                    fi.b = INVALID_VAL;
                    fi.imm = imm;
                    fi.flags &= !INST_FLAG_SIDE_EFFECT;
                    stats.insts_simplified += 1;
                    stats.changed = 1;
                }
            }

            // ICmp with constant operand -> canonical ICmpImm.
            if fi.opcode == OP_ICMP && ty_is_scalar_gpr(fi.ty) {
                let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                let b_c = fi.b < MAX_VALS as u16 && (const_mask & (1u64 << fi.b)) != 0;
                if b_c && !a_c {
                    fi.opcode = OP_ICMP_IMM;
                    fi.imm = const_val[fi.b as usize] & ty_mask(fi.ty);
                    fi.b = INVALID_VAL;
                    stats.insts_simplified += 1;
                    stats.changed = 1;
                } else if a_c && !b_c {
                    fi.opcode = OP_ICMP_IMM;
                    fi.subop = cpu_swap_icmp(fi.subop);
                    fi.imm = const_val[fi.a as usize] & ty_mask(fi.ty);
                    fi.a = fi.b;
                    fi.b = INVALID_VAL;
                    stats.insts_simplified += 1;
                    stats.changed = 1;
                }
            }

            // Algebraic simplifications.
            match fi.opcode {
                OP_CONST => {
                    if ty_is_scalar_gpr(fi.ty) {
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = fi.imm & ty_mask(fi.ty);
                    }
                }
                OP_COPY => {
                    if fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0 && ty_is_scalar_gpr(fi.ty) {
                        let c = const_val[fi.a as usize] & ty_mask(fi.ty);
                        fi.opcode = OP_CONST;
                        fi.a = INVALID_VAL;
                        fi.imm = c;
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = c;
                        stats.consts_folded += 1;
                        stats.changed = 1;
                    } else if fi.a < MAX_VALS as u16 {
                        alias[fi.dst as usize] = fi.a as u8;
                    }
                }
                OP_INT_BIN if fi.a == fi.b && ty_is_scalar_gpr(fi.ty) => {
                    match fi.subop {
                        // x - x == 0, x ^ x == 0
                        1 | 9 => {
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.a = INVALID_VAL;
                            fi.b = INVALID_VAL;
                            fi.imm = 0;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = 0;
                            stats.insts_simplified += 1;
                            stats.changed = 1;
                        }
                        // x & x == x, x | x == x
                        7 | 8 => {
                            let src = fi.a;
                            fi.opcode = OP_COPY;
                            fi.subop = 0;
                            fi.b = INVALID_VAL;
                            if src < MAX_VALS as u16 {
                                alias[fi.dst as usize] = src as u8;
                            }
                            stats.insts_simplified += 1;
                            stats.changed = 1;
                        }
                        _ => {}
                    }
                }
                OP_INT_BIN_IMM if ty_is_scalar_gpr(fi.ty) => {
                    let mask = ty_mask(fi.ty);
                    let bits = ty_bits(fi.ty);
                    let imm = fi.imm & mask;
                    let a_c = fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0;
                    if a_c {
                        if let Some(c) = cpu_eval_int_bin(fi.ty, fi.subop, const_val[fi.a as usize], imm) {
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.a = INVALID_VAL;
                            fi.imm = c;
                            fi.flags &= !INST_FLAG_SIDE_EFFECT;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                            continue;
                        }
                    }
                    let sh = (imm as u32) & (bits - 1);
                    let to_copy = match fi.subop {
                        // x + 0, x - 0, x | 0, x ^ 0
                        0 | 1 | 8 | 9 => imm == 0,
                        // x * 1, x /u 1, x /s 1
                        2 | 3 | 4 => imm == 1,
                        // x & all_ones
                        7 => imm == mask,
                        // x << 0, x >>u 0, x >>s 0, ror(x, 0)
                        10 | 11 | 12 | 15 => sh == 0,
                        _ => false,
                    };
                    if to_copy {
                        let src = fi.a;
                        fi.opcode = OP_COPY;
                        fi.subop = 0;
                        fi.imm = 0;
                        fi.flags &= !INST_FLAG_SIDE_EFFECT;
                        if src < MAX_VALS as u16 {
                            alias[fi.dst as usize] = src as u8;
                        }
                        stats.insts_simplified += 1;
                        stats.changed = 1;
                    } else if (fi.subop == 2 && imm == 0)
                        || (fi.subop == 7 && imm == 0)
                        || ((fi.subop == 5 || fi.subop == 6) && imm == 1)
                    {
                        // x * 0 == 0, x & 0 == 0, x %u 1 == 0, x %s 1 == 0
                        fi.opcode = OP_CONST;
                        fi.subop = 0;
                        fi.a = INVALID_VAL;
                        fi.imm = 0;
                        fi.flags &= !INST_FLAG_SIDE_EFFECT;
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = 0;
                        stats.insts_simplified += 1;
                        stats.changed = 1;
                    } else if fi.subop == 8 && imm == mask {
                        // x | all_ones == all_ones
                        fi.opcode = OP_CONST;
                        fi.subop = 0;
                        fi.a = INVALID_VAL;
                        fi.imm = mask;
                        const_mask |= 1u64 << fi.dst;
                        const_val[fi.dst as usize] = mask;
                        stats.insts_simplified += 1;
                        stats.changed = 1;
                    } else if imm >= 2 && imm.is_power_of_two() {
                        let log2 = imm.trailing_zeros();
                        if log2 < bits {
                            match fi.subop {
                                // x * 2^k -> x << k
                                2 => {
                                    fi.subop = 10;
                                    fi.imm = log2 as u64;
                                    stats.insts_simplified += 1;
                                    stats.changed = 1;
                                }
                                // x /u 2^k -> x >>u k
                                3 => {
                                    fi.subop = 11;
                                    fi.imm = log2 as u64;
                                    fi.flags &= !INST_FLAG_SIDE_EFFECT;
                                    stats.insts_simplified += 1;
                                    stats.changed = 1;
                                }
                                // x %u 2^k -> x & (2^k - 1)
                                5 => {
                                    fi.subop = 7;
                                    fi.imm = imm - 1;
                                    fi.flags &= !INST_FLAG_SIDE_EFFECT;
                                    stats.insts_simplified += 1;
                                    stats.changed = 1;
                                }
                                _ => {}
                            }
                        }
                    }
                }
                OP_INT_UN if ty_is_scalar_gpr(fi.ty) => {
                    let src = fi.a;
                    let is_involution = matches!(fi.subop, 0 | 1 | 3 | 4);
                    if src < MAX_VALS as u16 && (const_mask & (1u64 << src)) != 0 {
                        if let Some(c) = cpu_eval_int_un(fi.ty, fi.subop, const_val[src as usize]) {
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.a = INVALID_VAL;
                            fi.imm = c;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                            continue;
                        }
                    }
                    if is_involution
                        && src < MAX_VALS as u16
                        && un_op[src as usize] == fi.subop
                        && un_src[src as usize] != INVALID_BB
                    {
                        let orig = un_src[src as usize] as u16;
                        fi.opcode = OP_COPY;
                        fi.subop = 0;
                        fi.a = orig;
                        alias[fi.dst as usize] = orig as u8;
                        stats.insts_simplified += 1;
                        stats.changed = 1;
                    } else if src < MAX_VALS as u16 {
                        un_op[fi.dst as usize] = fi.subop;
                        un_src[fi.dst as usize] = src as u8;
                    }
                }
                OP_ICMP if fi.a == fi.b && ty_is_scalar_gpr(fi.ty) => {
                    // Eq/ULe/UGe/SLe/SGe -> 1, Ne/ULt/UGt/SLt/SGt -> 0
                    let c = u64::from(matches!(fi.subop, 0 | 3 | 5 | 7 | 9));
                    let dst_ty = val_tys[val_base + fi.dst as usize];
                    fi.opcode = OP_CONST;
                    fi.subop = 0;
                    fi.ty = dst_ty;
                    fi.a = INVALID_VAL;
                    fi.b = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= 1u64 << fi.dst;
                    const_val[fi.dst as usize] = c;
                    stats.insts_simplified += 1;
                    stats.changed = 1;
                }
                OP_ICMP_IMM if ty_is_scalar_gpr(fi.ty) => {
                    if fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0 {
                        if let Some(c) = cpu_eval_icmp(fi.ty, fi.subop, const_val[fi.a as usize], fi.imm) {
                            let dst_ty = val_tys[val_base + fi.dst as usize];
                            fi.opcode = OP_CONST;
                            fi.subop = 0;
                            fi.ty = dst_ty;
                            fi.a = INVALID_VAL;
                            fi.imm = c;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                            stats.consts_folded += 1;
                            stats.changed = 1;
                        }
                    }
                }
                OP_SELECT => {
                    if fi.a < MAX_VALS as u16 && (const_mask & (1u64 << fi.a)) != 0 {
                        let chosen = if const_val[fi.a as usize] != 0 { fi.b } else { fi.c };
                        if chosen < MAX_VALS as u16
                            && (const_mask & (1u64 << chosen)) != 0
                            && ty_is_scalar_gpr(fi.ty)
                        {
                            let c = const_val[chosen as usize] & ty_mask(fi.ty);
                            fi.opcode = OP_CONST;
                            fi.a = INVALID_VAL;
                            fi.b = INVALID_VAL;
                            fi.c = INVALID_VAL;
                            fi.imm = c;
                            const_mask |= 1u64 << fi.dst;
                            const_val[fi.dst as usize] = c;
                        } else {
                            fi.opcode = OP_COPY;
                            fi.a = chosen;
                            fi.b = INVALID_VAL;
                            fi.c = INVALID_VAL;
                            if chosen < MAX_VALS as u16 {
                                alias[fi.dst as usize] = chosen as u8;
                            }
                        }
                        stats.consts_folded += 1;
                        stats.changed = 1;
                    } else if fi.b == fi.c {
                        let chosen = fi.b;
                        fi.opcode = OP_COPY;
                        fi.a = chosen;
                        fi.b = INVALID_VAL;
                        fi.c = INVALID_VAL;
                        if chosen < MAX_VALS as u16 {
                            alias[fi.dst as usize] = chosen as u8;
                        }
                        stats.insts_simplified += 1;
                        stats.changed = 1;
                    }
                }
                _ => {}
            }
        }

        cpu_rewrite_term_uses(&mut blocks[bb_base + b], &alias);
    }
}

fn mark_inst_uses_live(fi: &FlatInst, live: &mut u64) {
    let mut mark = |v: u16| {
        if v < MAX_VALS as u16 {
            *live |= 1u64 << v;
        }
    };
    match fi.opcode {
        OP_COPY | OP_INT_BIN_IMM | OP_INT_UN | OP_ICMP_IMM | OP_ZEXT | OP_SEXT | OP_TRUNC
        | OP_BITCAST | OP_LOAD | OP_SLOT_STORE => mark(fi.a),
        OP_INT_BIN | OP_ICMP | OP_PTR_IDX | OP_LOAD_IDX | OP_STORE => {
            mark(fi.a);
            mark(fi.b);
        }
        OP_SELECT | OP_STORE_IDX => {
            mark(fi.a);
            mark(fi.b);
            mark(fi.c);
        }
        _ => {}
    }
}

fn dce_liveness_fn_cpu(
    desc: FlatFnDesc,
    blocks: &[FlatBlock],
    insts: &mut [FlatInst],
    phis: &mut [FlatPhi],
    stats: &mut FlatOptStats,
) {
    let bb_base = desc.bb_off as usize;
    let bb_len = desc.bb_len as usize;
    let mut live: u64 = 0u64;

    // Reverse topological pass: since CFG is strictly forward-DAG, one backward sweep is exact!
    for b in (0..bb_len).rev() {
        let fb = &blocks[bb_base + b];
        if fb.reachable == 0 {
            continue;
        }
        match fb.term_kind {
            TERM_BR_IF | TERM_BR_ICMP_IMM => {
                if fb.term_a < MAX_VALS as u16 {
                    live |= 1u64 << fb.term_a;
                }
            }
            TERM_BR_ICMP => {
                if fb.term_a < MAX_VALS as u16 {
                    live |= 1u64 << fb.term_a;
                }
                if fb.term_b < MAX_VALS as u16 {
                    live |= 1u64 << fb.term_b;
                }
            }
            TERM_RET => {
                for k in 0..(fb.ret_len as usize) {
                    let v = fb.ret_vals[k];
                    if v < MAX_VALS as u16 {
                        live |= 1u64 << v;
                    }
                }
            }
            _ => {}
        }

        let i0 = fb.inst_off as usize;
        let i1 = i0 + fb.inst_len as usize;
        for idx in (i0..i1).rev() {
            let fi = &mut insts[idx];
            if (fi.flags & INST_FLAG_DEAD) != 0 {
                continue;
            }
            let has_se = (fi.flags & INST_FLAG_SIDE_EFFECT) != 0;
            let dst_live = fi.dst < MAX_VALS as u16 && (live & (1u64 << fi.dst)) != 0;
            if has_se || dst_live {
                mark_inst_uses_live(fi, &mut live);
            } else {
                fi.flags |= INST_FLAG_DEAD;
                stats.insts_killed += 1;
                stats.changed = 1;
            }
        }

        let p0 = fb.phi_off as usize;
        let p1 = p0 + fb.phi_len as usize;
        for fp in &mut phis[p0..p1] {
            if (fp.flags & PHI_FLAG_DEAD) != 0 {
                continue;
            }
            let dst_live = fp.dst < MAX_VALS as u16 && (live & (1u64 << fp.dst)) != 0;
            if !dst_live {
                fp.flags |= PHI_FLAG_DEAD;
                stats.insts_killed += 1;
                stats.changed = 1;
            } else if (fp.flags & PHI_FLAG_FOLDED_CONST) == 0 {
                for k in 0..(fp.n_args as usize) {
                    let pred = fp.pred_bb[k] as usize;
                    if pred < bb_len {
                        let pfb = &blocks[bb_base + pred];
                        let edge_live = pfb.reachable != 0
                            && match pfb.term_kind {
                                TERM_JUMP => pfb.succ0 as usize == b,
                                TERM_BR_IF | TERM_BR_ICMP | TERM_BR_ICMP_IMM => {
                                    pfb.succ0 as usize == b || pfb.succ1 as usize == b
                                }
                                _ => false,
                            };
                        if edge_live {
                            let v = fp.arg_val[k];
                            if v < MAX_VALS as u16 {
                                live |= 1u64 << v;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Runs the exact 3-pass optimizer (`sccp_const_fold` -> `instcombine` -> `dce_liveness`) on CPU
/// directly over `batch`, bit-identical to [`dispatch_gpu`].
pub fn optimize_batch_cpu(batch: &mut FlatSsaBatch) -> f64 {
    let t0 = Instant::now();
    let n_fns = batch.num_fns();
    let fns = batch.fns.as_slice();
    let blocks = batch.blocks.as_mut_slice();
    let insts = batch.insts.as_mut_slice();
    let phis = batch.phis.as_mut_slice();
    let val_tys = batch.val_tys.as_slice();
    let stats = batch.stats.as_mut_slice();

    for i in 0..n_fns {
        let desc = fns[i];
        sccp_const_fold_fn_cpu(desc, blocks, insts, phis, val_tys, &mut stats[i]);
        instcombine_fn_cpu(desc, blocks, insts, phis, val_tys, &mut stats[i]);
        dce_liveness_fn_cpu(desc, blocks, insts, phis, &mut stats[i]);
    }
    t0.elapsed().as_secs_f64() * 1000.0
}

// ============================================================================
// High-Level Driver Entrypoints
// ============================================================================

/// Packs eligible small functions from `fns` into unified memory, runs the 3 Metal GPU compute
/// kernels, and unpacks the optimized functions back in-place.
pub fn optimize_small_fns_gpu(
    ctx: &mut MetalContext,
    fns: &mut [SsaFn],
) -> Result<GpuBatchReport, String> {
    let t_total = Instant::now();
    let t_pack = Instant::now();
    let mut batch = pack_small_fns(ctx, fns)?;
    let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;
    let eligible_fns = batch.num_fns();
    if eligible_fns == 0 {
        return Ok(GpuBatchReport {
            total_fns: fns.len(),
            eligible_fns: 0,
            used_gpu: true,
            pack_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
            ..Default::default()
        });
    }

    let exec_ms = dispatch_gpu(ctx, &mut batch)?;
    let (consts_folded, insts_simplified, insts_killed, branches_folded, phis_folded, fns_changed) =
        batch.aggregate_stats();

    let t_unpack = Instant::now();
    unpack_into_fns(&batch, fns);
    let unpack_ms = t_unpack.elapsed().as_secs_f64() * 1000.0;

    Ok(GpuBatchReport {
        total_fns: fns.len(),
        eligible_fns,
        used_gpu: true,
        pack_ms,
        exec_ms,
        unpack_ms,
        total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        consts_folded,
        insts_simplified,
        insts_killed,
        branches_folded,
        phis_folded,
        fns_changed,
    })
}

/// Packs eligible small functions into host-memory Flat-SoA buffers, runs the bit-identical CPU
/// reference optimizer, and unpacks back in-place.
pub fn optimize_small_fns_cpu(fns: &mut [SsaFn]) -> GpuBatchReport {
    let t_total = Instant::now();
    let host = MetalContext::host_only();
    let t_pack = Instant::now();
    let Ok(mut batch) = pack_small_fns(&host, fns) else {
        return GpuBatchReport { total_fns: fns.len(), ..Default::default() };
    };
    let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;
    let eligible_fns = batch.num_fns();
    if eligible_fns == 0 {
        return GpuBatchReport {
            total_fns: fns.len(),
            eligible_fns: 0,
            used_gpu: false,
            pack_ms,
            total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
            ..Default::default()
        };
    }

    let exec_ms = optimize_batch_cpu(&mut batch);
    let (consts_folded, insts_simplified, insts_killed, branches_folded, phis_folded, fns_changed) =
        batch.aggregate_stats();

    let t_unpack = Instant::now();
    unpack_into_fns(&batch, fns);
    let unpack_ms = t_unpack.elapsed().as_secs_f64() * 1000.0;

    GpuBatchReport {
        total_fns: fns.len(),
        eligible_fns,
        used_gpu: false,
        pack_ms,
        exec_ms,
        unpack_ms,
        total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        consts_folded,
        insts_simplified,
        insts_killed,
        branches_folded,
        phis_folded,
        fns_changed,
    }
}

/// Optimizes eligible small acyclic functions on Metal GPU when `ctx` has a device and
/// `CONCORDE_UNITS` does not include `no-gpu`; otherwise falls back seamlessly to the bit-identical
/// CPU Flat-SoA implementation.
pub fn optimize_small_fns_auto(
    ctx: Option<&mut MetalContext>,
    fns: &mut [SsaFn],
) -> GpuBatchReport {
    if gpu_enabled() {
        if let Some(ctx) = ctx {
            if ctx.has_device() {
                if let Ok(report) = optimize_small_fns_gpu(ctx, fns) {
                    return report;
                }
            }
        }
    }
    optimize_small_fns_cpu(fns)
}

struct ReleaseGpuLockGuard;

impl Drop for ReleaseGpuLockGuard {
    fn drop(&mut self) {
        concorde_gpu::release_lock_when_idle();
    }
}

/// Starts the P1-3 small-function Metal GPU optimization batch asynchronously (Stage 3).
///
/// Packs eligible small acyclic functions from `fns` in parallel into thread-local reusable
/// unified-memory buffers (`StorageModeShared`), commits `sccp_const_fold -> instcombine ->
/// dce_liveness` asynchronously via `CommandBatch::commit()`, and returns immediately so the
/// Apple Silicon GPU runs in parallel with CPU P-cores optimizing big/cyclic functions.
///
/// Uses [`MIN_WARM_PIPELINE_BATCH`] (`256`) when `SPEC_OPT` is already warm and
/// [`MIN_PIPELINE_BATCH`] (`2048`) when cold so small single-shot builds never stall on cold
/// shader compilation. Call [`finish_small_fns_gpu`] on the same thread once the CPU loop ends.
pub fn begin_small_fns_gpu(fns: &[Option<SsaFn>]) -> Option<InFlightGpuBatch> {
    begin_small_fns_gpu_with_min(fns, effective_opt_min_batch())
}

/// Same as [`begin_small_fns_gpu`] with an explicit minimum batch threshold (for tests).
pub fn begin_small_fns_gpu_with_min(
    fns: &[Option<SsaFn>],
    min_batch: usize,
) -> Option<InFlightGpuBatch> {
    let n_total = fns.len();
    if !gpu_batch_pipeline_enabled() || n_total < min_batch {
        return None;
    }

    let t_total = Instant::now();
    let t_pack = Instant::now();
    let allow_all = |_: usize| true;
    // Pure-CPU parallel eligibility scan BEFORE touching `MetalContext` or `concorde-gpu.lock`!
    let scanned = scan_opt_fns_meta(fns, false, &allow_all, min_batch, None)?;

    let release_on_bail = ReleaseGpuLockGuard;
    let res = with_gpu_session(|sess| {
        if !sess.ctx.has_device() {
            return Ok(None);
        }
        pack_scanned_opt_fns_into(&sess.ctx, fns, &mut sess.scratch, false, true, scanned)?;
        let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;

        let pending = dispatch_scratch_gpu_async(&mut sess.ctx, &sess.scratch)?;
        sess.opt_warm = true;
        let eligible_fns = sess.scratch.num_fns();

        let mut gpu_claimed = vec![false; n_total];
        let mut pure_complete = vec![false; n_total];
        for (&orig_idx, &pure) in sess.scratch.orig_indices.iter().zip(&sess.scratch.pure_flags) {
            gpu_claimed[orig_idx] = true;
            pure_complete[orig_idx] = pure;
        }

        Ok(Some(InFlightGpuBatch {
            pending: Some(pending),
            gpu_claimed,
            pure_complete,
            n_total,
            eligible_fns,
            pack_ms,
            t_total,
        }))
    });

    match res {
        Ok(Some(in_flight)) => {
            std::mem::forget(release_on_bail);
            Some(in_flight)
        }
        _ => None,
    }
}

/// Waits for an asynchronously committed [`InFlightGpuBatch`] (if not already finished on GPU),
/// releases `concorde-gpu.lock` immediately, and parallel-unpacks modified functions into `fns`.
pub fn finish_small_fns_gpu(
    mut in_flight: InFlightGpuBatch,
    fns: &mut [Option<SsaFn>],
) -> GpuBatchPipelineResult {
    let _release_lock = ReleaseGpuLockGuard;
    let exec_ms = match in_flight.pending.take() {
        Some(pending) => match pending.wait() {
            Ok(ms) => ms,
            Err(_) => {
                concorde_gpu::release_lock_when_idle();
                return GpuBatchPipelineResult {
                    report: GpuBatchReport {
                        total_fns: in_flight.n_total,
                        pack_ms: in_flight.pack_ms,
                        total_ms: in_flight.t_total.elapsed().as_secs_f64() * 1000.0,
                        ..Default::default()
                    },
                    ..Default::default()
                };
            }
        },
        None => 0.0,
    };
    concorde_gpu::release_lock_when_idle();

    let (consts_folded, insts_simplified, insts_killed, branches_folded, phis_folded, fns_changed, unpack_ms) =
        with_gpu_session(|sess| {
            let (cf, simp, kill, br, phi, chg) = sess.scratch.aggregate_stats();
            let t_unpack = Instant::now();
            unpack_scratch_into_opt_fns(&sess.scratch, fns);
            let unpack_ms = t_unpack.elapsed().as_secs_f64() * 1000.0;
            Ok((cf, simp, kill, br, phi, chg, unpack_ms))
        })
        .unwrap_or((0, 0, 0, 0, 0, 0, 0.0));

    let gpu_optimized = std::mem::take(&mut in_flight.gpu_claimed);
    let pure_complete = std::mem::take(&mut in_flight.pure_complete);

    GpuBatchPipelineResult {
        report: GpuBatchReport {
            total_fns: in_flight.n_total,
            eligible_fns: in_flight.eligible_fns,
            used_gpu: true,
            pack_ms: in_flight.pack_ms,
            exec_ms,
            unpack_ms,
            total_ms: in_flight.t_total.elapsed().as_secs_f64() * 1000.0,
            consts_folded,
            insts_simplified,
            insts_killed,
            branches_folded,
            phis_folded,
            fns_changed,
        },
        gpu_optimized,
        pure_complete,
    }
}

/// Live `-O3` synchronous pipeline entrypoint for `concorde-opt/src/lib.rs` (Stage 3).
///
/// Equivalent to [`begin_small_fns_gpu`] followed immediately by [`finish_small_fns_gpu`].
pub fn optimize_small_fns_pipeline(fns: &mut [Option<SsaFn>]) -> GpuBatchPipelineResult {
    optimize_small_fns_pipeline_with_min(fns, effective_opt_min_batch())
}

/// Same as [`optimize_small_fns_pipeline`] with an explicit minimum batch threshold (for tests).
pub fn optimize_small_fns_pipeline_with_min(
    fns: &mut [Option<SsaFn>],
    min_batch: usize,
) -> GpuBatchPipelineResult {
    let n_total = fns.len();
    match begin_small_fns_gpu_with_min(fns, min_batch) {
        Some(in_flight) => finish_small_fns_gpu(in_flight, fns),
        None => GpuBatchPipelineResult {
            report: GpuBatchReport { total_fns: n_total, ..Default::default() },
            ..Default::default()
        },
    }
}

// ============================================================================
// P1-3 Phase 3: Bit-Exact CPU ARM64 Codegen Oracle (mirrors MSL kernel 1-for-1)
// ============================================================================

struct A64Emit<'a> {
    out: &'a mut [u32],
    len: usize,
    clobber_mask: u32,
    overflow: bool,
}

impl<'a> A64Emit<'a> {
    #[inline]
    fn push(&mut self, word: u32) {
        if self.len < MAX_CODEGEN_WORDS {
            self.out[self.len] = word;
            self.len += 1;
        } else {
            self.overflow = true;
        }
    }

    #[inline]
    fn mark(&mut self, rd: u32) {
        if rd < 19 {
            self.clobber_mask |= 1u32 << rd;
        }
    }

    #[inline]
    fn mov_reg(&mut self, is64: bool, rd: u32, rm: u32) {
        if is64 && rd == rm {
            return;
        }
        let sf = u32::from(is64);
        self.push((sf << 31) | 0x2A00_03E0 | (rm << 16) | rd);
        self.mark(rd);
    }

    #[inline]
    fn uxtb(&mut self, rd: u32, rn: u32) {
        self.push(0x5300_1C00 | (rn << 5) | rd);
        self.mark(rd);
    }

    #[inline]
    fn uxth(&mut self, rd: u32, rn: u32) {
        self.push(0x5300_3C00 | (rn << 5) | rd);
        self.mark(rd);
    }

    #[inline]
    fn sxtb(&mut self, is64: bool, rd: u32, rn: u32) {
        let base = if is64 { 0x9340_1C00 } else { 0x1300_1C00 };
        self.push(base | (rn << 5) | rd);
        self.mark(rd);
    }

    #[inline]
    fn sxth(&mut self, is64: bool, rd: u32, rn: u32) {
        let base = if is64 { 0x9340_3C00 } else { 0x1300_3C00 };
        self.push(base | (rn << 5) | rd);
        self.mark(rd);
    }

    #[inline]
    fn sxtw(&mut self, rd: u32, rn: u32) {
        self.push(0x9340_7C00 | (rn << 5) | rd);
        self.mark(rd);
    }

    fn mov_imm(&mut self, rd: u32, is64: bool, val: u64) {
        let sf = u32::from(is64);
        let v = if is64 { val } else { val & 0xFFFF_FFFF };
        if v == 0 {
            self.push(0x5280_0000 | rd);
            self.mark(rd);
            return;
        }
        let chunks = if is64 { 4u32 } else { 2u32 };
        let mut nz = 0u32;
        let mut nf = 0u32;
        for hw in 0..chunks {
            let p = ((v >> (hw * 16)) & 0xFFFF) as u32;
            if p != 0 {
                nz += 1;
            }
            if p != 0xFFFF {
                nf += 1;
            }
        }
        if nf == 0 {
            self.push((sf << 31) | 0x1280_0000 | rd); // movn xd/wd, #0 -> all ones
            self.mark(rd);
            return;
        }
        if nf < nz {
            let mut first = true;
            for hw in 0..chunks {
                let p = ((v >> (hw * 16)) & 0xFFFF) as u32;
                if p != 0xFFFF {
                    if first {
                        let inv = (!p) & 0xFFFF;
                        self.push((sf << 31) | 0x1280_0000 | (hw << 21) | (inv << 5) | rd);
                        first = false;
                    } else {
                        self.push((sf << 31) | 0x7280_0000 | (hw << 21) | (p << 5) | rd);
                    }
                }
            }
        } else {
            let mut first = true;
            for hw in 0..chunks {
                let p = ((v >> (hw * 16)) & 0xFFFF) as u32;
                if p != 0 {
                    let opc = if first { 0x5280_0000 } else { 0x7280_0000 };
                    self.push((sf << 31) | opc | (hw << 21) | (p << 5) | rd);
                    first = false;
                }
            }
        }
        self.mark(rd);
    }

    #[inline]
    fn ext_for_abi(&mut self, ty: u8, is_sext: bool, rd: u32, rs: u32) {
        match ty {
            0 => {
                if is_sext {
                    self.sxtb(false, rd, rs);
                } else {
                    self.uxtb(rd, rs);
                }
            }
            1 => {
                if is_sext {
                    self.sxth(false, rd, rs);
                } else {
                    self.uxth(rd, rs);
                }
            }
            2 => self.mov_reg(false, rd, rs),
            _ => self.mov_reg(true, rd, rs),
        }
    }

    fn emit_prologue(&mut self, local_bytes: u32, saved_pair_mask: u8) {
        if saved_pair_mask == 0 {
            if local_bytes > 0 {
                self.push(0xD100_03FF | (local_bytes << 10)); // sub sp, sp, #local_bytes
            }
            return;
        }
        let n_pairs = (saved_pair_mask & 0x7).count_ones();
        let total_frame = local_bytes + n_pairs * 16;
        self.push(0xA9BF_7BFD); // stp x29, x30, [sp, #-16]!
        self.push(0x9100_03FD); // mov x29, sp
        self.push(0xD100_03FF | (total_frame << 10)); // sub sp, sp, #(local_bytes + save_bytes)
        let mut neg_off = 16i32;
        for p in 0..3u32 {
            if (saved_pair_mask & (1u8 << p)) != 0 {
                let r_lo = 19 + p * 2;
                let r_hi = r_lo + 1;
                let imm7 = (((-neg_off) >> 3) as u32) & 0x7F;
                self.push(0xA900_0000 | (imm7 << 15) | (r_lo << 10) | (29u32 << 5) | r_hi);
                neg_off += 16;
            }
        }
    }

    fn emit_epilogue(&mut self, local_bytes: u32, saved_pair_mask: u8) {
        if saved_pair_mask == 0 {
            if local_bytes > 0 {
                self.push(0x9100_03FF | (local_bytes << 10)); // add sp, sp, #local_bytes
            }
            return;
        }
        let mut neg_off = 16i32;
        for p in 0..3u32 {
            if (saved_pair_mask & (1u8 << p)) != 0 {
                let r_lo = 19 + p * 2;
                let r_hi = r_lo + 1;
                let imm7 = (((-neg_off) >> 3) as u32) & 0x7F;
                self.push(0xA940_0000 | (imm7 << 15) | (r_lo << 10) | (29u32 << 5) | r_hi);
                neg_off += 16;
            }
        }
        self.push(0x9100_03BF); // mov sp, x29
        self.push(0xA8C1_7BFD); // ldp x29, x30, [sp], #16
    }

    fn emit_parallel_moves(
        &mut self,
        n: usize,
        src: &mut [u32; MAX_EDGE_PHIS],
        dst: &mut [u32; MAX_EDGE_PHIS],
    ) {
        let mut done = [false; MAX_EDGE_PHIS];
        let mut rem = n;
        for _iter in 0..(2 * MAX_EDGE_PHIS) {
            if rem == 0 {
                break;
            }
            let mut progressed = false;
            for k in 0..n {
                if done[k] {
                    continue;
                }
                let mut blocked = false;
                for j in 0..n {
                    if !done[j] && j != k && src[j] == dst[k] {
                        blocked = true;
                        break;
                    }
                }
                if !blocked {
                    self.mov_reg(true, dst[k], src[k]);
                    done[k] = true;
                    rem -= 1;
                    progressed = true;
                }
            }
            if !progressed {
                for k in 0..n {
                    if !done[k] {
                        let saved = src[k];
                        self.mov_reg(true, TMP0, saved);
                        for j in 0..n {
                            if !done[j] && src[j] == saved {
                                src[j] = TMP0;
                            }
                        }
                        break;
                    }
                }
            }
        }
    }

    #[inline]
    fn patch_branch(&mut self, pos: usize, kind: u8, delta: i32) {
        if pos >= MAX_CODEGEN_WORDS {
            return;
        }
        match kind {
            FIXUP_B26 => self.out[pos] |= (delta as u32) & 0x03FF_FFFF,
            FIXUP_B19 => self.out[pos] |= ((delta as u32) & 0x7FFFF) << 5,
            _ => self.out[pos] |= ((delta as u32) & 0x3FFF) << 5,
        }
    }

    fn emit_sp_offset(&mut self, rd: u32, off: i32) {
        if (0..=4095).contains(&off) {
            self.push(0x9100_03E0 | ((off as u32) << 10) | rd); // add xd, sp, #off
        } else if (-4095..0).contains(&off) {
            self.push(0xD100_03E0 | (((-off) as u32) << 10) | rd); // sub xd, sp, #-off
        } else {
            self.mov_imm(TMP0, true, off as i64 as u64);
            self.push(0x8B20_63E0 | (TMP0 << 16) | rd); // add xd, sp, x14, uxtx
        }
        self.mark(rd);
    }

    fn emit_slot_mem(&mut self, is_store: bool, ty: u8, rt: u32, off: i32) {
        let shift: u32 = match ty {
            0 => 0,
            1 => 1,
            2 => 2,
            _ => 3,
        };
        let sz_bits = shift << 30;
        let align_mask = (1i32 << shift) - 1;
        if off >= 0 && (off & align_mask) == 0 && ((off as u32) >> shift) <= 4095 {
            let opc = if is_store { 0x3900_0000 } else { 0x3940_0000 };
            let imm12 = (off as u32) >> shift;
            self.push(sz_bits | opc | (imm12 << 10) | (31u32 << 5) | rt);
        } else if (-256..=255).contains(&off) {
            let opc = if is_store { 0x3800_0000 } else { 0x3840_0000 };
            let imm9 = (off as u32) & 0x1FF;
            self.push(sz_bits | opc | (imm9 << 12) | (31u32 << 5) | rt);
        } else {
            self.emit_sp_offset(TMP1, off);
            let opc = if is_store { 0x3900_0000 } else { 0x3940_0000 };
            self.push(sz_bits | opc | (TMP1 << 5) | rt);
        }
        if !is_store {
            self.mark(rt);
        }
    }

    fn emit_int_ovf(
        &mut self,
        ty: u8,
        op: u8,
        dv: u32,
        dovf: u32,
        val_used: bool,
        ovf_used: bool,
        a: u32,
        b: u32,
    ) {
        if (ty == 2 || ty == 3) && op <= 3 {
            let is64 = ty == 3;
            let sf = u32::from(is64);
            let base = if op >= 2 { 0x6B00_0000 } else { 0x2B00_0000 };
            self.push((sf << 31) | base | (b << 16) | (a << 5) | TMP2);
            self.mark(TMP2);
            let cond = if op == 0 {
                2u32
            } else if op == 2 {
                3u32
            } else {
                6u32
            };
            if ovf_used {
                self.push(0x1A9F_07E0 | ((cond ^ 1) << 12) | dovf);
                self.mark(dovf);
            }
            if val_used {
                self.mov_reg(is64, dv, TMP2);
            }
        } else if ty <= 1 {
            let signed = (op & 1) != 0;
            if ty == 0 {
                if signed {
                    self.sxtb(false, TMP0, a);
                    self.sxtb(false, TMP1, b);
                } else {
                    self.uxtb(TMP0, a);
                    self.uxtb(TMP1, b);
                }
            } else if signed {
                self.sxth(false, TMP0, a);
                self.sxth(false, TMP1, b);
            } else {
                self.uxth(TMP0, a);
                self.uxth(TMP1, b);
            }
            let alu = if op <= 1 {
                0x0B00_0000
            } else if op <= 3 {
                0x4B00_0000
            } else {
                0x1B00_7C00
            };
            self.push(alu | (TMP1 << 16) | (TMP0 << 5) | TMP2);
            self.mark(TMP2);
            if ty == 0 {
                if signed {
                    self.sxtb(false, TMP0, TMP2);
                } else {
                    self.uxtb(TMP0, TMP2);
                }
            } else if signed {
                self.sxth(false, TMP0, TMP2);
            } else {
                self.uxth(TMP0, TMP2);
            }
            self.push(0x6B00_001F | (TMP0 << 16) | (TMP2 << 5));
            if ovf_used {
                self.push(0x1A9F_07E0 | dovf); // cset dovf, ne (NE=1, inv=0)
                self.mark(dovf);
            }
            if val_used {
                self.mov_reg(false, dv, TMP0);
            }
        } else if ty == 2 {
            let signed = op == 5;
            let base = if signed { 0x9B20_7C00 } else { 0x9BA0_7C00 };
            self.push(base | (b << 16) | (a << 5) | TMP2);
            self.mark(TMP2);
            if signed {
                self.sxtw(TMP0, TMP2);
                self.push(0xEB00_001F | (TMP0 << 16) | (TMP2 << 5));
            } else {
                self.push(0xD360_FC00 | (TMP2 << 5) | TMP0);
                self.mark(TMP0);
                self.push(0xF100_001F | (TMP0 << 5));
            }
            if ovf_used {
                self.push(0x1A9F_07E0 | dovf);
                self.mark(dovf);
            }
            if val_used {
                self.mov_reg(false, dv, TMP2);
            }
        } else {
            let signed = op == 5;
            self.push(0x9B00_7C00 | (b << 16) | (a << 5) | TMP2);
            self.mark(TMP2);
            let hi_op = if signed { 0x9B40_7C00 } else { 0x9BC0_7C00 };
            self.push(hi_op | (b << 16) | (a << 5) | TMP0);
            self.mark(TMP0);
            if signed {
                self.push(0xEB80_FC1F | (TMP2 << 16) | (TMP0 << 5));
            } else {
                self.push(0xF100_001F | (TMP0 << 5));
            }
            if ovf_used {
                self.push(0x1A9F_07E0 | dovf);
                self.mark(dovf);
            }
            if val_used {
                self.mov_reg(true, dv, TMP2);
            }
        }
    }

    fn emit_mem_imm(&mut self, is_store: bool, ty: u8, rt: u32, rn: u32, off: i32) {
        let shift: u32 = match ty {
            0 => 0,
            1 => 1,
            2 => 2,
            _ => 3,
        };
        let sz_bits = shift << 30;
        let align_mask = (1i32 << shift) - 1;
        if off >= 0 && (off & align_mask) == 0 && ((off as u32) >> shift) <= 4095 {
            let opc = if is_store { 0x3900_0000 } else { 0x3940_0000 };
            let imm12 = (off as u32) >> shift;
            self.push(sz_bits | opc | (imm12 << 10) | (rn << 5) | rt);
        } else if (-256..=255).contains(&off) {
            let opc = if is_store { 0x3800_0000 } else { 0x3840_0000 };
            let imm9 = (off as u32) & 0x1FF;
            self.push(sz_bits | opc | (imm9 << 12) | (rn << 5) | rt);
        } else {
            self.mov_imm(TMP0, true, off as i64 as u64);
            self.push(0x8B00_0000 | (TMP0 << 16) | (rn << 5) | TMP0);
            self.mark(TMP0);
            let opc = if is_store { 0x3900_0000 } else { 0x3940_0000 };
            self.push(sz_bits | opc | (TMP0 << 5) | rt);
        }
        if !is_store {
            self.mark(rt);
        }
    }

    fn emit_icmp_cmp(&mut self, ty: u8, op: u8, ra: u32, rb: u32) {
        let is64 = ty == 3 || ty == 7;
        let sf = u32::from(is64);
        let signed = op >= 6;
        let mut ea = ra;
        let mut eb = rb;
        if ty == 0 {
            if signed {
                self.sxtb(false, TMP0, ra);
                self.sxtb(false, TMP1, rb);
            } else {
                self.uxtb(TMP0, ra);
                self.uxtb(TMP1, rb);
            }
            ea = TMP0;
            eb = TMP1;
        } else if ty == 1 {
            if signed {
                self.sxth(false, TMP0, ra);
                self.sxth(false, TMP1, rb);
            } else {
                self.uxth(TMP0, ra);
                self.uxth(TMP1, rb);
            }
            ea = TMP0;
            eb = TMP1;
        }
        self.push((sf << 31) | 0x6B00_001F | (eb << 16) | (ea << 5));
    }

    fn emit_icmp_imm_cmp(&mut self, ty: u8, op: u8, ra: u32, raw_imm: u64) {
        let is64 = ty == 3 || ty == 7;
        let sf = u32::from(is64);
        let signed = op >= 6;
        let imm = raw_imm & ty_mask(ty);
        if ty == 0 || ty == 1 {
            if signed {
                if ty == 0 {
                    self.sxtb(false, TMP0, ra);
                } else {
                    self.sxth(false, TMP0, ra);
                }
                let simm = (cpu_sext_i64(ty, imm) as u64) & 0xFFFF_FFFF;
                self.mov_imm(TMP1, false, simm);
                self.push(0x6B00_001F | (TMP1 << 16) | (TMP0 << 5));
            } else {
                if ty == 0 {
                    self.uxtb(TMP0, ra);
                } else {
                    self.uxth(TMP0, ra);
                }
                if imm <= 4095 {
                    self.push(0x7100_001F | ((imm as u32) << 10) | (TMP0 << 5));
                } else {
                    self.mov_imm(TMP1, false, imm);
                    self.push(0x6B00_001F | (TMP1 << 16) | (TMP0 << 5));
                }
            }
        } else if imm <= 4095 {
            self.push((sf << 31) | 0x7100_001F | ((imm as u32) << 10) | (ra << 5));
        } else {
            self.mov_imm(TMP1, is64, imm);
            self.push((sf << 31) | 0x6B00_001F | (TMP1 << 16) | (ra << 5));
        }
    }
}

#[inline]
fn icmp_to_a64_cond(op: u8) -> u32 {
    match op {
        0 => 0,  // Eq
        1 => 1,  // Ne
        2 => 3,  // ULt -> Lo
        3 => 9,  // ULe -> Ls
        4 => 8,  // UGt -> Hi
        5 => 2,  // UGe -> Hs
        6 => 11, // SLt -> Lt
        7 => 13, // SLe -> Le
        8 => 12, // SGt -> Gt
        _ => 10, // SGe -> Ge
    }
}

#[inline]
fn cpu_cg_alloc_reg(free_mask: &mut u32, pref: u8, saved_pair_mask: &mut u8) -> Option<u8> {
    if pref < ALLOC_GPRS && (*free_mask & (1u32 << pref)) != 0 {
        *free_mask &= !(1u32 << pref);
        return Some(pref);
    }
    let caller_free = *free_mask & ALLOC_CALLER_MASK;
    if caller_free != 0 {
        let r = caller_free.trailing_zeros() as u8;
        *free_mask &= !(1u32 << r);
        return Some(r);
    }
    let callee_free = *free_mask & ALLOC_CALLEE_MASK;
    if callee_free == 0 {
        return None;
    }
    let r = callee_free.trailing_zeros() as u8;
    *free_mask &= !(1u32 << r);
    *saved_pair_mask |= 1u8 << ((r - 19) >> 1);
    Some(r)
}

#[inline]
fn cpu_cg_collect_edge_phis(
    b: u8,
    succ: u8,
    bb_base: usize,
    blocks: &[FlatBlock],
    phis: &[FlatPhi],
    last_use: &[u16; MAX_CG_VALS],
    val_reg: &[u8; MAX_CG_VALS],
    p_src: &mut [u32; MAX_EDGE_PHIS],
    p_dst: &mut [u32; MAX_EDGE_PHIS],
) -> Option<usize> {
    let sfb = &blocks[bb_base + succ as usize];
    let sp0 = sfb.phi_off as usize;
    let sp1 = sp0 + sfb.phi_len as usize;
    let mut n = 0usize;
    for fp in &phis[sp0..sp1] {
        if (fp.flags & (PHI_FLAG_DEAD | PHI_FLAG_FOLDED_CONST)) != 0 {
            continue;
        }
        if fp.dst >= MAX_CG_VALS as u16 || last_use[fp.dst as usize] == INVALID_POS {
            continue;
        }
        let mut arg = INVALID_VAL;
        for k in 0..(fp.n_args as usize) {
            if fp.pred_bb[k] == b {
                arg = fp.arg_val[k];
                break;
            }
        }
        if arg >= MAX_CG_VALS as u16
            || val_reg[arg as usize] >= MAX_PHYS_GPR
            || val_reg[fp.dst as usize] >= MAX_PHYS_GPR
        {
            return None;
        }
        let sr = val_reg[arg as usize] as u32;
        let dr = val_reg[fp.dst as usize] as u32;
        if sr != dr {
            if n >= MAX_EDGE_PHIS {
                return None;
            }
            p_src[n] = sr;
            p_dst[n] = dr;
            n += 1;
        }
    }
    Some(n)
}

fn cpu_cg_emit_int_bin(
    em: &mut A64Emit<'_>,
    ty: u8,
    op: u8,
    rd: u32,
    ra: u32,
    rb: u32,
    is_imm: bool,
    raw_imm: u64,
) {
    let is64 = ty == 3 || ty == 7;
    let sf = u32::from(is64);
    let mask = ty_mask(ty);
    let imm = raw_imm & mask;

    // Fast 1-word immediate forms for Add/Sub and 32/64-bit shifts.
    if is_imm {
        if (op == 0 || op == 1) && imm <= 4095 {
            let base = if op == 1 { 0x5100_0000 } else { 0x1100_0000 };
            em.push((sf << 31) | base | ((imm as u32) << 10) | (ra << 5) | rd);
            em.mark(rd);
            return;
        }
        if (ty == 2 || ty == 3 || ty == 7) && (op == 10 || op == 11 || op == 12 || op == 15) {
            let w = if is64 { 64u32 } else { 32u32 };
            let s = (imm as u32) & (w - 1);
            if s == 0 {
                em.mov_reg(is64, rd, ra);
            } else if op == 10 {
                let immr = (w - s) & 63;
                let imms = (w - 1 - s) & 63;
                em.push((sf << 31) | 0x5300_0000 | (sf << 22) | (immr << 16) | (imms << 10) | (ra << 5) | rd);
                em.mark(rd);
            } else if op == 11 {
                em.push((sf << 31) | 0x5300_0000 | (sf << 22) | (s << 16) | ((w - 1) << 10) | (ra << 5) | rd);
                em.mark(rd);
            } else if op == 12 {
                em.push((sf << 31) | 0x1300_0000 | (sf << 22) | (s << 16) | ((w - 1) << 10) | (ra << 5) | rd);
                em.mark(rd);
            } else {
                em.push((sf << 31) | 0x1380_0000 | (sf << 22) | (ra << 16) | (s << 10) | (ra << 5) | rd);
                em.mark(rd);
            }
            return;
        }
    }

    let mut rhs = rb;
    if is_imm {
        em.mov_imm(TMP1, is64, imm);
        rhs = TMP1;
    }

    match op {
        0 => {
            em.push((sf << 31) | 0x0B00_0000 | (rhs << 16) | (ra << 5) | rd);
            em.mark(rd);
        }
        1 => {
            em.push((sf << 31) | 0x4B00_0000 | (rhs << 16) | (ra << 5) | rd);
            em.mark(rd);
        }
        2 => {
            em.push((sf << 31) | 0x1B00_7C00 | (rhs << 16) | (ra << 5) | rd);
            em.mark(rd);
        }
        3 | 5 => {
            // UDiv / URem
            let mut ea = ra;
            let mut eb = rhs;
            if ty == 0 {
                em.uxtb(TMP0, ra);
                em.uxtb(TMP1, rhs);
                ea = TMP0;
                eb = TMP1;
            } else if ty == 1 {
                em.uxth(TMP0, ra);
                em.uxth(TMP1, rhs);
                ea = TMP0;
                eb = TMP1;
            }
            if op == 3 {
                em.push((sf << 31) | 0x1AC0_0800 | (eb << 16) | (ea << 5) | rd);
                em.mark(rd);
            } else {
                em.push((sf << 31) | 0x1AC0_0800 | (eb << 16) | (ea << 5) | TMP2);
                em.mark(TMP2);
                em.push((sf << 31) | 0x1B00_8000 | (eb << 16) | (ea << 10) | (TMP2 << 5) | rd);
                em.mark(rd);
            }
        }
        4 | 6 => {
            // SDiv / SRem
            let mut ea = ra;
            let mut eb = rhs;
            if ty == 0 {
                em.sxtb(false, TMP0, ra);
                em.sxtb(false, TMP1, rhs);
                ea = TMP0;
                eb = TMP1;
            } else if ty == 1 {
                em.sxth(false, TMP0, ra);
                em.sxth(false, TMP1, rhs);
                ea = TMP0;
                eb = TMP1;
            }
            if op == 4 {
                em.push((sf << 31) | 0x1AC0_0C00 | (eb << 16) | (ea << 5) | rd);
                em.mark(rd);
            } else {
                em.push((sf << 31) | 0x1AC0_0C00 | (eb << 16) | (ea << 5) | TMP2);
                em.mark(TMP2);
                em.push((sf << 31) | 0x1B00_8000 | (eb << 16) | (ea << 10) | (TMP2 << 5) | rd);
                em.mark(rd);
            }
        }
        7 => {
            em.push((sf << 31) | 0x0A00_0000 | (rhs << 16) | (ra << 5) | rd);
            em.mark(rd);
        }
        8 => {
            em.push((sf << 31) | 0x2A00_0000 | (rhs << 16) | (ra << 5) | rd);
            em.mark(rd);
        }
        9 => {
            em.push((sf << 31) | 0x4A00_0000 | (rhs << 16) | (ra << 5) | rd);
            em.mark(rd);
        }
        10 => {
            // Shl
            if ty == 0 || ty == 1 {
                let imms = if ty == 0 { 2u32 } else { 3u32 }; // & 7 or & 15
                em.push(0x1200_0000 | (imms << 10) | (rhs << 5) | TMP1);
                em.mark(TMP1);
                em.push(0x1AC0_2000 | (TMP1 << 16) | (ra << 5) | rd);
                em.mark(rd);
            } else {
                em.push((sf << 31) | 0x1AC0_2000 | (rhs << 16) | (ra << 5) | rd);
                em.mark(rd);
            }
        }
        11 => {
            // LShr
            if ty == 0 || ty == 1 {
                if ty == 0 {
                    em.uxtb(TMP0, ra);
                } else {
                    em.uxth(TMP0, ra);
                }
                let imms = if ty == 0 { 2u32 } else { 3u32 };
                em.push(0x1200_0000 | (imms << 10) | (rhs << 5) | TMP1);
                em.mark(TMP1);
                em.push(0x1AC0_2400 | (TMP1 << 16) | (TMP0 << 5) | rd);
                em.mark(rd);
            } else {
                em.push((sf << 31) | 0x1AC0_2400 | (rhs << 16) | (ra << 5) | rd);
                em.mark(rd);
            }
        }
        12 => {
            // AShr
            if ty == 0 || ty == 1 {
                if ty == 0 {
                    em.sxtb(false, TMP0, ra);
                } else {
                    em.sxth(false, TMP0, ra);
                }
                let imms = if ty == 0 { 2u32 } else { 3u32 };
                em.push(0x1200_0000 | (imms << 10) | (rhs << 5) | TMP1);
                em.mark(TMP1);
                em.push(0x1AC0_2800 | (TMP1 << 16) | (TMP0 << 5) | rd);
                em.mark(rd);
            } else {
                em.push((sf << 31) | 0x1AC0_2800 | (rhs << 16) | (ra << 5) | rd);
                em.mark(rd);
            }
        }
        13 => {
            // MulHU (I32 / I64 / Ptr)
            if is64 {
                em.push(0x9BC0_7C00 | (rhs << 16) | (ra << 5) | rd);
                em.mark(rd);
            } else {
                em.push(0x9BA0_7C00 | (rhs << 16) | (ra << 5) | TMP2);
                em.mark(TMP2);
                em.push(0xD360_FC00 | (TMP2 << 5) | rd);
                em.mark(rd);
            }
        }
        14 => {
            // MulHS (I32 / I64 / Ptr)
            if is64 {
                em.push(0x9B40_7C00 | (rhs << 16) | (ra << 5) | rd);
                em.mark(rd);
            } else {
                em.push(0x9B20_7C00 | (rhs << 16) | (ra << 5) | TMP2);
                em.mark(TMP2);
                em.push(0xD360_FC00 | (TMP2 << 5) | rd);
                em.mark(rd);
            }
        }
        _ => {
            // Ror (15)
            if ty == 0 {
                em.uxtb(TMP0, ra);
                em.push(0x2A00_0000 | (TMP0 << 16) | (8 << 10) | (TMP0 << 5) | TMP0); // orr w14, w14, w14, lsl #8
                em.push(0x2A00_0000 | (TMP0 << 16) | (16 << 10) | (TMP0 << 5) | TMP0); // orr w14, w14, w14, lsl #16
                em.push(0x1200_0800 | (rhs << 5) | TMP1); // and w15, w_rhs, #7
                em.mark(TMP1);
                em.push(0x1AC0_2C00 | (TMP1 << 16) | (TMP0 << 5) | rd);
                em.mark(rd);
            } else if ty == 1 {
                em.uxth(TMP0, ra);
                em.push(0x2A00_0000 | (TMP0 << 16) | (16 << 10) | (TMP0 << 5) | TMP0); // orr w14, w14, w14, lsl #16
                em.push(0x1200_0C00 | (rhs << 5) | TMP1); // and w15, w_rhs, #15
                em.mark(TMP1);
                em.push(0x1AC0_2C00 | (TMP1 << 16) | (TMP0 << 5) | rd);
                em.mark(rd);
            } else {
                em.push((sf << 31) | 0x1AC0_2C00 | (rhs << 16) | (ra << 5) | rd);
                em.mark(rd);
            }
        }
    }
}

fn codegen_leaf_fn_cpu(
    desc: FlatFnDesc,
    blocks: &[FlatBlock],
    insts: &[FlatInst],
    phis: &[FlatPhi],
    val_tys: &[u8],
    word_off: u32,
    words_out: &mut [u32],
) -> FlatCodegenDesc {
    let ineligible = || FlatCodegenDesc {
        word_off,
        word_len: 0,
        clobber_mask: 0,
        status: CODEGEN_STATUS_INELIGIBLE,
    };
    let spilled = || FlatCodegenDesc {
        word_off,
        word_len: 0,
        clobber_mask: 0,
        status: CODEGEN_STATUS_SPILL,
    };
    let bb_len = desc.bb_len as usize;
    let val_len = desc.val_len as usize;
    if bb_len == 0 || bb_len > MAX_CG_BLOCKS || val_len > MAX_CG_VALS {
        return ineligible();
    }
    let bb_base = desc.bb_off as usize;
    let val_base = desc.val_off as usize;
    let fb0_flags = blocks[bb_base].flags;
    let frame_bytes = blocks[bb_base].loop_depth as u32;
    if frame_bytes > MAX_CG_FRAME_BYTES || (frame_bytes & 15) != 0 {
        return ineligible();
    }

    // Phase A: Compute linear positions, iterative CFG reachability, and backedge loop spans.
    let mut bb_phi_pos = [0u16; MAX_CG_BLOCKS];
    let mut bb_inst_pos = [0u16; MAX_CG_BLOCKS];
    let mut bb_term_pos = [0u16; MAX_CG_BLOCKS];
    let mut cur_pos: u32 = 0;
    for b in 0..bb_len {
        let fb = &blocks[bb_base + b];
        bb_phi_pos[b] = cur_pos as u16;
        cur_pos += 1;
        bb_inst_pos[b] = cur_pos as u16;
        cur_pos += fb.inst_len;
        bb_term_pos[b] = cur_pos as u16;
        cur_pos += 1;
        if cur_pos > 512 {
            return ineligible();
        }
    }

    let mut reach_mask: u32 = 1u32;
    for _iter in 0..bb_len {
        let prev_mask = reach_mask;
        for b in 0..bb_len {
            if (reach_mask & (1u32 << b)) == 0 {
                continue;
            }
            let fb = &blocks[bb_base + b];
            match fb.term_kind {
                TERM_JUMP => {
                    let s0 = fb.succ0 as usize;
                    if s0 >= bb_len {
                        return ineligible();
                    }
                    reach_mask |= 1u32 << s0;
                }
                TERM_BR_IF | TERM_BR_ICMP | TERM_BR_ICMP_IMM => {
                    let s0 = fb.succ0 as usize;
                    let s1 = fb.succ1 as usize;
                    if s0 >= bb_len || s1 >= bb_len {
                        return ineligible();
                    }
                    reach_mask |= (1u32 << s0) | (1u32 << s1);
                }
                TERM_RET => {
                    if fb.ret_len as usize > MAX_RETS {
                        return ineligible();
                    }
                }
                TERM_TAIL_CALL => {
                    if fb.ret_len as usize > MAX_RETS || fb.term_op > TC_INDIRECT {
                        return ineligible();
                    }
                }
                TERM_TRAP | TERM_UNREACHABLE => {}
                _ => return ineligible(),
            }
        }
        if reach_mask == prev_mask {
            break;
        }
    }

    let mut loop_end = [0u16; MAX_CG_BLOCKS];
    for b in 0..bb_len {
        if (reach_mask & (1u32 << b)) == 0 {
            continue;
        }
        let fb = &blocks[bb_base + b];
        let tpos = bb_term_pos[b];
        let succs = match fb.term_kind {
            TERM_JUMP => [fb.succ0, INVALID_BB],
            TERM_BR_IF | TERM_BR_ICMP | TERM_BR_ICMP_IMM => [fb.succ0, fb.succ1],
            _ => [INVALID_BB, INVALID_BB],
        };
        for succ in succs {
            if succ != INVALID_BB && (succ as usize) <= b && tpos > loop_end[succ as usize] {
                loop_end[succ as usize] = tpos;
            }
        }
    }

    // Phase B: Record `def_pos`, fixed-point cyclic backward liveness, and backedge interval closure.
    let mut def_pos = [INVALID_POS; MAX_CG_VALS];
    let mut last_use = [INVALID_POS; MAX_CG_VALS];
    let mut ret_pref = [INVALID_BB; MAX_CG_VALS];
    for b in 0..bb_len {
        if (reach_mask & (1u32 << b)) == 0 {
            continue;
        }
        let fb = &blocks[bb_base + b];
        let p0 = fb.phi_off as usize;
        let p1 = p0 + fb.phi_len as usize;
        for fp in &phis[p0..p1] {
            if (fp.flags & PHI_FLAG_DEAD) == 0 && (fp.dst as usize) < val_len {
                def_pos[fp.dst as usize] = bb_phi_pos[b];
            }
        }
        let i0 = fb.inst_off as usize;
        let i_len = fb.inst_len as usize;
        for local_i in 0..i_len {
            let fi = &insts[i0 + local_i];
            if (fi.flags & INST_FLAG_DEAD) != 0 {
                continue;
            }
            let pos = if fi.opcode == OP_PARAM {
                bb_phi_pos[0]
            } else {
                bb_inst_pos[b] + local_i as u16
            };
            if (fi.dst as usize) < val_len {
                def_pos[fi.dst as usize] = pos;
            }
            if fi.opcode == OP_INT_OVF && (fi.c as usize) < val_len {
                def_pos[fi.c as usize] = pos;
            }
        }
    }

    let mark_at = |last_use: &mut [u16; MAX_CG_VALS], changed: &mut bool, v: u16, pos: u16| {
        if (v as usize) < val_len && (last_use[v as usize] == INVALID_POS || pos > last_use[v as usize]) {
            last_use[v as usize] = pos;
            *changed = true;
        }
    };
    for _iter in 0..=bb_len {
        let mut changed = false;
        for b in (0..bb_len).rev() {
            if (reach_mask & (1u32 << b)) == 0 {
                continue;
            }
            let fb = &blocks[bb_base + b];
            let tpos = bb_term_pos[b];

            let succs = match fb.term_kind {
                TERM_JUMP => [fb.succ0, INVALID_BB],
                TERM_BR_IF | TERM_BR_ICMP | TERM_BR_ICMP_IMM => {
                    [fb.succ0, if fb.succ1 != fb.succ0 { fb.succ1 } else { INVALID_BB }]
                }
                _ => [INVALID_BB, INVALID_BB],
            };
            for succ in succs {
                if succ == INVALID_BB {
                    continue;
                }
                let sfb = &blocks[bb_base + succ as usize];
                let p0 = sfb.phi_off as usize;
                let p1 = p0 + sfb.phi_len as usize;
                for fp in &phis[p0..p1] {
                    if (fp.flags & (PHI_FLAG_DEAD | PHI_FLAG_FOLDED_CONST)) != 0 {
                        continue;
                    }
                    if (fp.dst as usize) >= val_len || last_use[fp.dst as usize] == INVALID_POS {
                        continue;
                    }
                    for k in 0..(fp.n_args as usize) {
                        if fp.pred_bb[k] == b as u8 {
                            mark_at(&mut last_use, &mut changed, fp.arg_val[k], tpos);
                            break;
                        }
                    }
                }
            }

            match fb.term_kind {
                TERM_BR_IF | TERM_BR_ICMP_IMM => mark_at(&mut last_use, &mut changed, fb.term_a, tpos),
                TERM_BR_ICMP => {
                    mark_at(&mut last_use, &mut changed, fb.term_a, tpos);
                    mark_at(&mut last_use, &mut changed, fb.term_b, tpos);
                }
                TERM_RET | TERM_TAIL_CALL => {
                    if fb.term_kind == TERM_TAIL_CALL && fb.term_op == TC_INDIRECT {
                        mark_at(&mut last_use, &mut changed, fb.term_a, tpos);
                    }
                    for k in 0..(fb.ret_len as usize) {
                        let v = fb.ret_vals[k];
                        mark_at(&mut last_use, &mut changed, v, tpos);
                        if (v as usize) < val_len && ret_pref[v as usize] == INVALID_BB {
                            let r = (fb.ret_regs[k] & 0xFF) as u8;
                            if r < ALLOC_GPRS {
                                ret_pref[v as usize] = r;
                            }
                        }
                    }
                }
                _ => {}
            }

            let i0 = fb.inst_off as usize;
            let i_len = fb.inst_len as usize;
            for local_i in (0..i_len).rev() {
                let fi = &insts[i0 + local_i];
                if (fi.flags & INST_FLAG_DEAD) != 0 {
                    continue;
                }
                let has_se = (fi.flags & INST_FLAG_SIDE_EFFECT) != 0;
                let dst_used = (fi.dst as usize) < val_len && last_use[fi.dst as usize] != INVALID_POS;
                let ovf_used = fi.opcode == OP_INT_OVF
                    && (fi.c as usize) < val_len
                    && last_use[fi.c as usize] != INVALID_POS;
                if !has_se && !dst_used && !ovf_used {
                    continue;
                }
                let pos = bb_inst_pos[b] + local_i as u16;
                match fi.opcode {
                    OP_COPY | OP_INT_BIN_IMM | OP_INT_UN | OP_ICMP_IMM | OP_ZEXT | OP_SEXT | OP_TRUNC
                    | OP_BITCAST | OP_LOAD | OP_ATOMIC_LOAD | OP_SLOT_STORE => {
                        mark_at(&mut last_use, &mut changed, fi.a, pos);
                    }
                    OP_INT_BIN | OP_ICMP | OP_PTR_IDX | OP_LOAD_IDX | OP_STORE | OP_ATOMIC_STORE
                    | OP_MEMCPY | OP_INT_OVF => {
                        mark_at(&mut last_use, &mut changed, fi.a, pos);
                        mark_at(&mut last_use, &mut changed, fi.b, pos);
                    }
                    OP_SELECT | OP_STORE_IDX | OP_MADD => {
                        mark_at(&mut last_use, &mut changed, fi.a, pos);
                        mark_at(&mut last_use, &mut changed, fi.b, pos);
                        mark_at(&mut last_use, &mut changed, fi.c, pos);
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }

    // Backedge live-interval closure (2 passes for nested loops): any value defined at or before
    // a loop header `hdr` (incl. `hdr`'s Phis and `bb0` Params) that is live at or past `hdr`
    // must remain live through the furthest backedge latch `loop_end[hdr]`.
    for _pass in 0..2 {
        for hdr in (0..bb_len).rev() {
            let lend = loop_end[hdr];
            if lend == 0 {
                continue;
            }
            let lstart = bb_phi_pos[hdr];
            for v in 0..val_len {
                if last_use[v] != INVALID_POS && def_pos[v] <= lstart && last_use[v] >= lstart {
                    if lend > last_use[v] {
                        last_use[v] = lend;
                    }
                }
            }
        }
    }

    // Phase C: Single-pass linear-scan allocation over `x0..=x13` + callee-saved `x19..=x24` (`20` GPRs).
    let mut free_mask: u32 = ALLOC_ALL_MASK;
    let mut saved_pair_mask: u8 = 0;
    let mut val_reg = [INVALID_BB; MAX_CG_VALS];
    let fb0 = &blocks[bb_base];
    for local_i in 0..(fb0.inst_len as usize) {
        let fi = &insts[fb0.inst_off as usize + local_i];
        if (fi.flags & INST_FLAG_DEAD) != 0 || fi.opcode != OP_PARAM {
            continue;
        }
        let r = (fi.aux & 0xFF) as u8;
        if r >= ALLOC_GPRS || (fi.dst as usize) >= val_len {
            return ineligible();
        }
        if last_use[fi.dst as usize] != INVALID_POS {
            val_reg[fi.dst as usize] = r;
            free_mask &= !(1u32 << r);
        }
    }

    for b in 0..bb_len {
        if (reach_mask & (1u32 << b)) == 0 {
            continue;
        }
        let fb = &blocks[bb_base + b];
        let p0 = fb.phi_off as usize;
        let p1 = p0 + fb.phi_len as usize;
        for fp in &phis[p0..p1] {
            if (fp.flags & PHI_FLAG_DEAD) != 0
                || (fp.dst as usize) >= val_len
                || last_use[fp.dst as usize] == INVALID_POS
            {
                continue;
            }
            let Some(r) = cpu_cg_alloc_reg(&mut free_mask, ret_pref[fp.dst as usize], &mut saved_pair_mask) else {
                return spilled();
            };
            val_reg[fp.dst as usize] = r;
        }

        let i0 = fb.inst_off as usize;
        let i_len = fb.inst_len as usize;
        for local_i in 0..i_len {
            let fi = &insts[i0 + local_i];
            if (fi.flags & INST_FLAG_DEAD) != 0 || fi.opcode == OP_PARAM {
                continue;
            }
            let has_se = (fi.flags & INST_FLAG_SIDE_EFFECT) != 0;
            let dst_used = (fi.dst as usize) < val_len && last_use[fi.dst as usize] != INVALID_POS;
            let ovf_used =
                fi.opcode == OP_INT_OVF && (fi.c as usize) < val_len && last_use[fi.c as usize] != INVALID_POS;
            if !has_se && !dst_used && !ovf_used {
                continue;
            }
            let pos = bb_inst_pos[b] + local_i as u16;
            let mut release_if_last = |v: u16| {
                if (v as usize) < val_len && last_use[v as usize] == pos {
                    let r = val_reg[v as usize];
                    if r < MAX_PHYS_GPR {
                        free_mask |= 1u32 << r;
                    }
                }
            };
            match fi.opcode {
                OP_COPY | OP_INT_BIN_IMM | OP_INT_UN | OP_ICMP_IMM | OP_ZEXT | OP_SEXT | OP_TRUNC
                | OP_BITCAST | OP_LOAD | OP_ATOMIC_LOAD | OP_SLOT_STORE => {
                    if (fi.a as usize) >= val_len || val_reg[fi.a as usize] >= MAX_PHYS_GPR {
                        return ineligible();
                    }
                    release_if_last(fi.a);
                }
                OP_INT_BIN | OP_ICMP | OP_PTR_IDX | OP_LOAD_IDX | OP_STORE | OP_ATOMIC_STORE
                | OP_MEMCPY | OP_INT_OVF => {
                    if (fi.a as usize) >= val_len
                        || (fi.b as usize) >= val_len
                        || val_reg[fi.a as usize] >= MAX_PHYS_GPR
                        || val_reg[fi.b as usize] >= MAX_PHYS_GPR
                    {
                        return ineligible();
                    }
                    release_if_last(fi.a);
                    release_if_last(fi.b);
                }
                OP_SELECT | OP_STORE_IDX | OP_MADD => {
                    if (fi.a as usize) >= val_len
                        || (fi.b as usize) >= val_len
                        || (fi.c as usize) >= val_len
                        || val_reg[fi.a as usize] >= MAX_PHYS_GPR
                        || val_reg[fi.b as usize] >= MAX_PHYS_GPR
                        || val_reg[fi.c as usize] >= MAX_PHYS_GPR
                    {
                        return ineligible();
                    }
                    release_if_last(fi.a);
                    release_if_last(fi.b);
                    release_if_last(fi.c);
                }
                OP_CONST | OP_FENCE | OP_STACK_ADDR | OP_SLOT_LOAD | OP_GLOBAL_ADDR | OP_SLOT_COPY => {}
                _ => return ineligible(),
            }
            if dst_used {
                let Some(r) = cpu_cg_alloc_reg(&mut free_mask, ret_pref[fi.dst as usize], &mut saved_pair_mask)
                else {
                    return spilled();
                };
                val_reg[fi.dst as usize] = r;
            }
            if ovf_used {
                let Some(r) = cpu_cg_alloc_reg(&mut free_mask, ret_pref[fi.c as usize], &mut saved_pair_mask) else {
                    return spilled();
                };
                val_reg[fi.c as usize] = r;
            }
        }

        let tpos = bb_term_pos[b];
        for v in 0..val_len {
            if last_use[v] == tpos && val_reg[v] < MAX_PHYS_GPR {
                free_mask |= 1u32 << val_reg[v];
            }
        }
    }

    // Phase D: Direct ARM64 emission with exact prologue/epilogue, edge-split Phi moves,
    // compare-branch fusion (`cbz`/`cbnz`, `tbz`/`tbnz`), `TailCall`, and signed branch patching.
    let mut em = A64Emit { out: words_out, len: 0, clobber_mask: 0, overflow: false };
    em.emit_prologue(frame_bytes, saved_pair_mask);
    let mut bb_start_word = [0u16; MAX_CG_BLOCKS];
    let mut fixup_pos = [0u16; MAX_CG_FIXUPS];
    let mut fixup_bb = [0u8; MAX_CG_FIXUPS];
    let mut fixup_kind = [FIXUP_B26; MAX_CG_FIXUPS];
    let mut n_fixups: usize = 0;
    let mut has_tail_call = false;

    for b in 0..bb_len {
        if (reach_mask & (1u32 << b)) == 0 {
            continue;
        }
        bb_start_word[b] = em.len as u16;
        let fb = &blocks[bb_base + b];

        let p0 = fb.phi_off as usize;
        let p1 = p0 + fb.phi_len as usize;
        for fp in &phis[p0..p1] {
            if (fp.flags & PHI_FLAG_DEAD) != 0
                || (fp.dst as usize) >= val_len
                || last_use[fp.dst as usize] == INVALID_POS
            {
                continue;
            }
            if (fp.flags & PHI_FLAG_FOLDED_CONST) != 0 {
                let r = val_reg[fp.dst as usize];
                if r >= MAX_PHYS_GPR {
                    return ineligible();
                }
                em.mov_imm(r as u32, fp.ty == 3 || fp.ty == 7, fp.folded_const & ty_mask(fp.ty));
            }
        }

        let i0 = fb.inst_off as usize;
        let i_len = fb.inst_len as usize;
        for local_i in 0..i_len {
            let fi = &insts[i0 + local_i];
            if (fi.flags & INST_FLAG_DEAD) != 0 || fi.opcode == OP_PARAM {
                continue;
            }
            let has_se = (fi.flags & INST_FLAG_SIDE_EFFECT) != 0;
            let dst_used = (fi.dst as usize) < val_len && last_use[fi.dst as usize] != INVALID_POS;
            let ovf_used =
                fi.opcode == OP_INT_OVF && (fi.c as usize) < val_len && last_use[fi.c as usize] != INVALID_POS;
            if !has_se && !dst_used && !ovf_used {
                continue;
            }

            let ra = if (fi.a as usize) < val_len { val_reg[fi.a as usize] as u32 } else { INVALID_BB as u32 };
            let rb = if (fi.b as usize) < val_len { val_reg[fi.b as usize] as u32 } else { INVALID_BB as u32 };
            let rc = if (fi.c as usize) < val_len { val_reg[fi.c as usize] as u32 } else { INVALID_BB as u32 };
            let rd = if dst_used { val_reg[fi.dst as usize] as u32 } else { TMP2 };
            let rd_ovf = if ovf_used { val_reg[fi.c as usize] as u32 } else { TMP2 };

            let is64 = fi.ty == 3 || fi.ty == 7;
            let sf = u32::from(is64);

            match fi.opcode {
                OP_CONST => em.mov_imm(rd, is64, fi.imm & ty_mask(fi.ty)),
                OP_COPY => em.mov_reg(is64, rd, ra),
                OP_INT_BIN => cpu_cg_emit_int_bin(&mut em, fi.ty, fi.subop, rd, ra, rb, false, 0),
                OP_INT_BIN_IMM => cpu_cg_emit_int_bin(&mut em, fi.ty, fi.subop, rd, ra, 0, true, fi.imm),
                OP_INT_UN => match fi.subop {
                    0 => {
                        em.push((sf << 31) | 0x4B00_03E0 | (ra << 16) | rd);
                        em.mark(rd);
                    }
                    1 => {
                        em.push((sf << 31) | 0x2A20_03E0 | (ra << 16) | rd);
                        em.mark(rd);
                    }
                    2 => {
                        if fi.ty == 0 {
                            em.push(0x5308_1C00 | (ra << 5) | TMP0);
                            em.mark(TMP0);
                            em.push(0x52A0_1000 | TMP1);
                            em.mark(TMP1);
                            em.push(0x2A00_0000 | (TMP1 << 16) | (TMP0 << 5) | TMP0);
                            em.push(0x5AC0_1000 | (TMP0 << 5) | rd);
                            em.mark(rd);
                        } else if fi.ty == 1 {
                            em.push(0x5310_3C00 | (ra << 5) | TMP0);
                            em.mark(TMP0);
                            em.push(0x5290_0000 | TMP1);
                            em.mark(TMP1);
                            em.push(0x2A00_0000 | (TMP1 << 16) | (TMP0 << 5) | TMP0);
                            em.push(0x5AC0_1000 | (TMP0 << 5) | rd);
                            em.mark(rd);
                        } else {
                            em.push((sf << 31) | 0x5AC0_1000 | (ra << 5) | rd);
                            em.mark(rd);
                        }
                    }
                    3 => {
                        if fi.ty == 0 {
                            em.push(0x5AC0_0000 | (ra << 5) | TMP0);
                            em.mark(TMP0);
                            em.push(0x5318_7C00 | (TMP0 << 5) | rd);
                            em.mark(rd);
                        } else if fi.ty == 1 {
                            em.push(0x5AC0_0000 | (ra << 5) | TMP0);
                            em.mark(TMP0);
                            em.push(0x5310_7C00 | (TMP0 << 5) | rd);
                            em.mark(rd);
                        } else {
                            em.push((sf << 31) | 0x5AC0_0000 | (ra << 5) | rd);
                            em.mark(rd);
                        }
                    }
                    4 => {
                        if fi.ty == 0 {
                            em.uxtb(rd, ra);
                        } else if fi.ty == 1 {
                            em.push(0x5AC0_0400 | (ra << 5) | TMP0);
                            em.mark(TMP0);
                            em.uxth(rd, TMP0);
                        } else if fi.ty == 2 {
                            em.push(0x5AC0_0800 | (ra << 5) | rd);
                            em.mark(rd);
                        } else {
                            em.push(0xDAC0_0C00 | (ra << 5) | rd);
                            em.mark(rd);
                        }
                    }
                    _ => return ineligible(),
                },
                OP_ICMP => {
                    em.emit_icmp_cmp(fi.ty, fi.subop, ra, rb);
                    let cond = icmp_to_a64_cond(fi.subop);
                    em.push(0x1A9F_07E0 | ((cond ^ 1) << 12) | rd);
                    em.mark(rd);
                }
                OP_ICMP_IMM => {
                    em.emit_icmp_imm_cmp(fi.ty, fi.subop, ra, fi.imm);
                    let cond = icmp_to_a64_cond(fi.subop);
                    em.push(0x1A9F_07E0 | ((cond ^ 1) << 12) | rd);
                    em.mark(rd);
                }
                OP_SELECT => {
                    let cond_ty = if (fi.a as usize) < val_len { val_tys[val_base + fi.a as usize] } else { 0 };
                    let cmp_r = if cond_ty == 0 {
                        em.uxtb(TMP0, ra);
                        TMP0
                    } else if cond_ty == 1 {
                        em.uxth(TMP0, ra);
                        TMP0
                    } else {
                        ra
                    };
                    let c_sf = u32::from(cond_ty == 3 || cond_ty == 7);
                    em.push((c_sf << 31) | 0x7100_001F | (cmp_r << 5));
                    em.push((sf << 31) | 0x1A80_0000 | (rc << 16) | (1u32 << 12) | (rb << 5) | rd);
                    em.mark(rd);
                }
                OP_ZEXT => match fi.src_ty {
                    0 => em.uxtb(rd, ra),
                    1 => em.uxth(rd, ra),
                    2 => em.mov_reg(false, rd, ra),
                    _ => em.mov_reg(true, rd, ra),
                },
                OP_SEXT => match fi.src_ty {
                    0 => em.sxtb(is64, rd, ra),
                    1 => em.sxth(is64, rd, ra),
                    2 => {
                        if is64 {
                            em.sxtw(rd, ra);
                        } else {
                            em.mov_reg(false, rd, ra);
                        }
                    }
                    _ => em.mov_reg(true, rd, ra),
                },
                OP_TRUNC | OP_BITCAST => match fi.ty {
                    0 => em.uxtb(rd, ra),
                    1 => em.uxth(rd, ra),
                    2 => em.mov_reg(false, rd, ra),
                    _ => em.mov_reg(true, rd, ra),
                },
                OP_PTR_IDX => {
                    if fi.subop > 4 {
                        return ineligible();
                    }
                    em.push(0x8B00_0000 | (rb << 16) | ((fi.subop as u32) << 10) | (ra << 5) | rd);
                    em.mark(rd);
                }
                OP_LOAD => em.emit_mem_imm(false, fi.ty, rd, ra, fi.imm as i32),
                OP_LOAD_IDX => {
                    if fi.subop > 4 {
                        return ineligible();
                    }
                    em.push(0x8B00_0000 | (rb << 16) | ((fi.subop as u32) << 10) | (ra << 5) | TMP0);
                    em.mark(TMP0);
                    em.emit_mem_imm(false, fi.ty, rd, TMP0, 0);
                }
                OP_STORE => em.emit_mem_imm(true, fi.ty, rb, ra, fi.imm as i32),
                OP_STORE_IDX => {
                    if fi.subop > 4 {
                        return ineligible();
                    }
                    em.push(0x8B00_0000 | (rb << 16) | ((fi.subop as u32) << 10) | (ra << 5) | TMP0);
                    em.mark(TMP0);
                    em.emit_mem_imm(true, fi.ty, rc, TMP0, 0);
                }
                OP_MADD => {
                    let base = if fi.subop != 0 { 0x1B00_8000 } else { 0x1B00_0000 };
                    em.push((sf << 31) | base | (rb << 16) | (rc << 10) | (ra << 5) | rd);
                    em.mark(rd);
                }
                OP_ATOMIC_LOAD => {
                    if fi.subop == 0 {
                        em.emit_mem_imm(false, fi.ty, rd, ra, 0);
                    } else {
                        let sz: u32 = match fi.ty {
                            0 => 0,
                            1 => 1,
                            2 => 2,
                            _ => 3,
                        };
                        em.push((sz << 30) | 0x08DF_FC00 | (ra << 5) | rd);
                        em.mark(rd);
                    }
                }
                OP_ATOMIC_STORE => {
                    if fi.subop == 0 {
                        em.emit_mem_imm(true, fi.ty, rb, ra, 0);
                    } else {
                        let sz: u32 = match fi.ty {
                            0 => 0,
                            1 => 1,
                            2 => 2,
                            _ => 3,
                        };
                        em.push((sz << 30) | 0x089F_FC00 | (ra << 5) | rb);
                    }
                }
                OP_FENCE => {
                    let crm = (fi.subop as u32) & 0xF;
                    em.push(0xD503_30BF | (crm << 8));
                }
                OP_STACK_ADDR => {
                    if fi.aux != CG_SLOT_FOLDED {
                        return ineligible();
                    }
                    em.emit_sp_offset(rd, fi.imm as i32);
                }
                OP_SLOT_LOAD => {
                    if fi.aux != CG_SLOT_FOLDED {
                        return ineligible();
                    }
                    em.emit_slot_mem(false, fi.ty, rd, fi.imm as i32);
                }
                OP_SLOT_STORE => {
                    if fi.aux != CG_SLOT_FOLDED {
                        return ineligible();
                    }
                    em.emit_slot_mem(true, fi.ty, ra, fi.imm as i32);
                }
                OP_GLOBAL_ADDR => {
                    let gk_tag = (fi.aux >> 32) as u32;
                    if gk_tag >= GK_TLS {
                        return ineligible();
                    }
                    em.push(0x9000_0000 | rd); // adrp xd, #0
                    if gk_tag == GK_EXT_DATA_GOT {
                        em.push(0xF940_0000 | (rd << 5) | rd); // ldr xd, [xd, #0]
                    } else {
                        em.push(0x9100_0000 | (rd << 5) | rd); // add xd, xd, #0
                    }
                    em.mark(rd);
                }
                OP_MEMCPY => {
                    let len = fi.imm as u32;
                    if len > MAX_CG_MEMCPY_BYTES {
                        return ineligible();
                    }
                    let mut off = 0u32;
                    while off + 8 <= len {
                        em.emit_mem_imm(false, 3, TMP0, rb, off as i32);
                        em.emit_mem_imm(true, 3, TMP0, ra, off as i32);
                        off += 8;
                    }
                    if off + 4 <= len {
                        em.emit_mem_imm(false, 2, TMP0, rb, off as i32);
                        em.emit_mem_imm(true, 2, TMP0, ra, off as i32);
                        off += 4;
                    }
                    if off + 2 <= len {
                        em.emit_mem_imm(false, 1, TMP0, rb, off as i32);
                        em.emit_mem_imm(true, 1, TMP0, ra, off as i32);
                        off += 2;
                    }
                    if off < len {
                        em.emit_mem_imm(false, 0, TMP0, rb, off as i32);
                        em.emit_mem_imm(true, 0, TMP0, ra, off as i32);
                    }
                }
                OP_SLOT_COPY => {
                    let len = fi.subop as u32;
                    if fi.aux != CG_SLOT_FOLDED || len > MAX_CG_MEMCPY_BYTES {
                        return ineligible();
                    }
                    let d_base = (fi.imm & 0xFFFF_FFFF) as i32;
                    let s_base = (fi.imm >> 32) as i32;
                    let mut off = 0u32;
                    while off + 8 <= len {
                        em.emit_slot_mem(false, 3, TMP0, s_base + off as i32);
                        em.emit_slot_mem(true, 3, TMP0, d_base + off as i32);
                        off += 8;
                    }
                    if off + 4 <= len {
                        em.emit_slot_mem(false, 2, TMP0, s_base + off as i32);
                        em.emit_slot_mem(true, 2, TMP0, d_base + off as i32);
                        off += 4;
                    }
                    if off + 2 <= len {
                        em.emit_slot_mem(false, 1, TMP0, s_base + off as i32);
                        em.emit_slot_mem(true, 1, TMP0, d_base + off as i32);
                        off += 2;
                    }
                    if off < len {
                        em.emit_slot_mem(false, 0, TMP0, s_base + off as i32);
                        em.emit_slot_mem(true, 0, TMP0, d_base + off as i32);
                    }
                }
                OP_INT_OVF => {
                    if fi.ty > 3 || fi.subop > 5 {
                        return ineligible();
                    }
                    em.emit_int_ovf(fi.ty, fi.subop, rd, rd_ovf, dst_used, ovf_used, ra, rb);
                }
                _ => return ineligible(),
            }
        }

        // Next reachable block for fallthrough elimination.
        let mut next_reach = INVALID_BB;
        for nb in (b + 1)..bb_len {
            if (reach_mask & (1u32 << nb)) != 0 {
                next_reach = nb as u8;
                break;
            }
        }

        match fb.term_kind {
            TERM_JUMP => {
                let mut p_src = [0u32; MAX_EDGE_PHIS];
                let mut p_dst = [0u32; MAX_EDGE_PHIS];
                let Some(n0) = cpu_cg_collect_edge_phis(
                    b as u8,
                    fb.succ0,
                    bb_base,
                    blocks,
                    phis,
                    &last_use,
                    &val_reg,
                    &mut p_src,
                    &mut p_dst,
                ) else {
                    return ineligible();
                };
                if n0 > 0 {
                    em.emit_parallel_moves(n0, &mut p_src, &mut p_dst);
                }
                if fb.succ0 != next_reach {
                    if (fb.succ0 as usize) <= b && bb_start_word[fb.succ0 as usize] as usize == em.len {
                        em.push(0xD503_201F); // nop so backedge delta != 0 (0x1400_0000 unique to TailCall)
                    }
                    if n_fixups >= MAX_CG_FIXUPS {
                        return ineligible();
                    }
                    fixup_pos[n_fixups] = em.len as u16;
                    fixup_bb[n_fixups] = fb.succ0;
                    fixup_kind[n_fixups] = FIXUP_B26;
                    n_fixups += 1;
                    em.push(0x1400_0000);
                }
            }
            TERM_BR_IF | TERM_BR_ICMP | TERM_BR_ICMP_IMM => {
                if fb.succ0 == fb.succ1 {
                    let mut p_src = [0u32; MAX_EDGE_PHIS];
                    let mut p_dst = [0u32; MAX_EDGE_PHIS];
                    let Some(n0) = cpu_cg_collect_edge_phis(
                        b as u8,
                        fb.succ0,
                        bb_base,
                        blocks,
                        phis,
                        &last_use,
                        &val_reg,
                        &mut p_src,
                        &mut p_dst,
                    ) else {
                        return ineligible();
                    };
                    if n0 > 0 {
                        em.emit_parallel_moves(n0, &mut p_src, &mut p_dst);
                    }
                    if fb.succ0 != next_reach {
                        if (fb.succ0 as usize) <= b && bb_start_word[fb.succ0 as usize] as usize == em.len {
                            em.push(0xD503_201F);
                        }
                        if n_fixups >= MAX_CG_FIXUPS {
                            return ineligible();
                        }
                        fixup_pos[n_fixups] = em.len as u16;
                        fixup_bb[n_fixups] = fb.succ0;
                        fixup_kind[n_fixups] = FIXUP_B26;
                        n_fixups += 1;
                        em.push(0x1400_0000);
                    }
                } else {
                    // Compare-branch fusion (`cbz`/`cbnz`, `tbz`/`tbnz`, or `cmp + b.cond`).
                    let (br_word, inv_br_word, br_kind) = if fb.term_kind == TERM_BR_IF {
                        if (fb.term_a as usize) >= val_len || val_reg[fb.term_a as usize] >= MAX_PHYS_GPR {
                            return ineligible();
                        }
                        let ra = val_reg[fb.term_a as usize] as u32;
                        let cond_ty = val_tys[val_base + fb.term_a as usize];
                        let (cmp_r, c_sf) = if cond_ty == 0 {
                            em.uxtb(TMP0, ra);
                            (TMP0, 0u32)
                        } else if cond_ty == 1 {
                            em.uxth(TMP0, ra);
                            (TMP0, 0u32)
                        } else {
                            (ra, u32::from(cond_ty == 3 || cond_ty == 7))
                        };
                        let w = (c_sf << 31) | 0x3500_0000 | cmp_r; // cbnz
                        (w, w ^ 0x0100_0000, FIXUP_B19)
                    } else if fb.term_kind == TERM_BR_ICMP {
                        if (fb.term_a as usize) >= val_len
                            || (fb.term_b as usize) >= val_len
                            || val_reg[fb.term_a as usize] >= MAX_PHYS_GPR
                            || val_reg[fb.term_b as usize] >= MAX_PHYS_GPR
                        {
                            return ineligible();
                        }
                        em.emit_icmp_cmp(
                            fb.term_ty,
                            fb.term_op,
                            val_reg[fb.term_a as usize] as u32,
                            val_reg[fb.term_b as usize] as u32,
                        );
                        let cond = icmp_to_a64_cond(fb.term_op);
                        (0x5400_0000 | cond, 0x5400_0000 | (cond ^ 1), FIXUP_B19)
                    } else {
                        if (fb.term_a as usize) >= val_len || val_reg[fb.term_a as usize] >= MAX_PHYS_GPR {
                            return ineligible();
                        }
                        let ra = val_reg[fb.term_a as usize] as u32;
                        let imm = fb.term_imm & ty_mask(fb.term_ty);
                        if imm == 0 && (fb.term_op == 0 || fb.term_op == 1) {
                            let (cmp_r, c_sf) = if fb.term_ty == 0 {
                                em.uxtb(TMP0, ra);
                                (TMP0, 0u32)
                            } else if fb.term_ty == 1 {
                                em.uxth(TMP0, ra);
                                (TMP0, 0u32)
                            } else {
                                (ra, u32::from(fb.term_ty == 3 || fb.term_ty == 7))
                            };
                            let base = if fb.term_op == 1 { 0x3500_0000 } else { 0x3400_0000 };
                            let w = (c_sf << 31) | base | cmp_r;
                            (w, w ^ 0x0100_0000, FIXUP_B19)
                        } else if imm == 0 && (fb.term_op == 6 || fb.term_op == 9) {
                            let bit: u32 = match fb.term_ty {
                                0 => 7,
                                1 => 15,
                                2 => 31,
                                _ => 63,
                            };
                            let b5 = (bit >> 5) & 1;
                            let b40 = bit & 31;
                            let base = if fb.term_op == 6 { 0x3700_0000 } else { 0x3600_0000 };
                            let w = (b5 << 31) | base | (b40 << 19) | ra;
                            (w, w ^ 0x0100_0000, FIXUP_B14)
                        } else {
                            em.emit_icmp_imm_cmp(fb.term_ty, fb.term_op, ra, fb.term_imm);
                            let cond = icmp_to_a64_cond(fb.term_op);
                            (0x5400_0000 | cond, 0x5400_0000 | (cond ^ 1), FIXUP_B19)
                        }
                    };

                    let mut src0 = [0u32; MAX_EDGE_PHIS];
                    let mut dst0 = [0u32; MAX_EDGE_PHIS];
                    let mut src1 = [0u32; MAX_EDGE_PHIS];
                    let mut dst1 = [0u32; MAX_EDGE_PHIS];
                    let Some(n0) = cpu_cg_collect_edge_phis(
                        b as u8,
                        fb.succ0,
                        bb_base,
                        blocks,
                        phis,
                        &last_use,
                        &val_reg,
                        &mut src0,
                        &mut dst0,
                    ) else {
                        return ineligible();
                    };
                    let Some(n1) = cpu_cg_collect_edge_phis(
                        b as u8,
                        fb.succ1,
                        bb_base,
                        blocks,
                        phis,
                        &last_use,
                        &val_reg,
                        &mut src1,
                        &mut dst1,
                    ) else {
                        return ineligible();
                    };

                    if n0 == 0 && n1 == 0 {
                        if fb.succ1 == next_reach {
                            if n_fixups >= MAX_CG_FIXUPS {
                                return ineligible();
                            }
                            fixup_pos[n_fixups] = em.len as u16;
                            fixup_bb[n_fixups] = fb.succ0;
                            fixup_kind[n_fixups] = br_kind;
                            n_fixups += 1;
                            em.push(br_word);
                        } else if fb.succ0 == next_reach {
                            if n_fixups >= MAX_CG_FIXUPS {
                                return ineligible();
                            }
                            fixup_pos[n_fixups] = em.len as u16;
                            fixup_bb[n_fixups] = fb.succ1;
                            fixup_kind[n_fixups] = br_kind;
                            n_fixups += 1;
                            em.push(inv_br_word);
                        } else {
                            if n_fixups + 2 > MAX_CG_FIXUPS {
                                return ineligible();
                            }
                            fixup_pos[n_fixups] = em.len as u16;
                            fixup_bb[n_fixups] = fb.succ0;
                            fixup_kind[n_fixups] = br_kind;
                            n_fixups += 1;
                            em.push(br_word);
                            fixup_pos[n_fixups] = em.len as u16;
                            fixup_bb[n_fixups] = fb.succ1;
                            fixup_kind[n_fixups] = FIXUP_B26;
                            n_fixups += 1;
                            em.push(0x1400_0000);
                        }
                    } else if n0 > 0 && n1 == 0 {
                        if n_fixups + 2 > MAX_CG_FIXUPS {
                            return ineligible();
                        }
                        fixup_pos[n_fixups] = em.len as u16;
                        fixup_bb[n_fixups] = fb.succ1;
                        fixup_kind[n_fixups] = br_kind;
                        n_fixups += 1;
                        em.push(inv_br_word);
                        em.emit_parallel_moves(n0, &mut src0, &mut dst0);
                        if fb.succ0 != next_reach {
                            fixup_pos[n_fixups] = em.len as u16;
                            fixup_bb[n_fixups] = fb.succ0;
                            fixup_kind[n_fixups] = FIXUP_B26;
                            n_fixups += 1;
                            em.push(0x1400_0000);
                        }
                    } else if n0 == 0 && n1 > 0 {
                        if n_fixups + 2 > MAX_CG_FIXUPS {
                            return ineligible();
                        }
                        fixup_pos[n_fixups] = em.len as u16;
                        fixup_bb[n_fixups] = fb.succ0;
                        fixup_kind[n_fixups] = br_kind;
                        n_fixups += 1;
                        em.push(br_word);
                        em.emit_parallel_moves(n1, &mut src1, &mut dst1);
                        if fb.succ1 != next_reach {
                            fixup_pos[n_fixups] = em.len as u16;
                            fixup_bb[n_fixups] = fb.succ1;
                            fixup_kind[n_fixups] = FIXUP_B26;
                            n_fixups += 1;
                            em.push(0x1400_0000);
                        }
                    } else {
                        if n_fixups + 2 > MAX_CG_FIXUPS {
                            return ineligible();
                        }
                        let skip_pos = em.len;
                        em.push(inv_br_word);
                        em.emit_parallel_moves(n0, &mut src0, &mut dst0);
                        fixup_pos[n_fixups] = em.len as u16;
                        fixup_bb[n_fixups] = fb.succ0;
                        fixup_kind[n_fixups] = FIXUP_B26;
                        n_fixups += 1;
                        em.push(0x1400_0000);
                        let skip_delta = (em.len as i32) - (skip_pos as i32);
                        em.patch_branch(skip_pos, br_kind, skip_delta);
                        em.emit_parallel_moves(n1, &mut src1, &mut dst1);
                        if fb.succ1 != next_reach {
                            fixup_pos[n_fixups] = em.len as u16;
                            fixup_bb[n_fixups] = fb.succ1;
                            fixup_kind[n_fixups] = FIXUP_B26;
                            n_fixups += 1;
                            em.push(0x1400_0000);
                        }
                    }
                }
            }
            TERM_RET | TERM_TAIL_CALL => {
                let is_tail = fb.term_kind == TERM_TAIL_CALL;
                if is_tail {
                    has_tail_call = true;
                    if fb.term_op == TC_INDIRECT {
                        if (fb.term_a as usize) >= val_len || val_reg[fb.term_a as usize] >= MAX_PHYS_GPR {
                            return ineligible();
                        }
                        em.mov_reg(true, TMP2, val_reg[fb.term_a as usize] as u32);
                    }
                }
                let n_ret = fb.ret_len as usize;
                if n_ret > 0 {
                    let mut r_src = [0u32; MAX_RETS];
                    let mut r_dst = [0u32; MAX_RETS];
                    let mut r_ty = [0u8; MAX_RETS];
                    let mut r_sext = [false; MAX_RETS];
                    let mut r_done = [false; MAX_RETS];
                    let mut seen_d: u16 = 0;
                    for k in 0..n_ret {
                        let vk = fb.ret_vals[k];
                        let dk = (fb.ret_regs[k] & 0xFF) as u32;
                        if (vk as usize) >= val_len
                            || val_reg[vk as usize] >= MAX_PHYS_GPR
                            || dk >= ALLOC_GPRS as u32
                            || (seen_d & (1u16 << dk)) != 0
                        {
                            return ineligible();
                        }
                        seen_d |= 1u16 << dk;
                        r_src[k] = val_reg[vk as usize] as u32;
                        r_dst[k] = dk;
                        r_ty[k] = fb.ret_tys[k];
                        r_sext[k] = (fb.ret_regs[k] & 0x0100) != 0;
                    }
                    let mut rem = n_ret;
                    for _iter in 0..(2 * MAX_RETS) {
                        if rem == 0 {
                            break;
                        }
                        let mut progressed = false;
                        for k in 0..n_ret {
                            if r_done[k] {
                                continue;
                            }
                            let mut blocked = false;
                            for j in 0..n_ret {
                                if !r_done[j] && j != k && r_src[j] == r_dst[k] {
                                    blocked = true;
                                    break;
                                }
                            }
                            if !blocked {
                                em.ext_for_abi(r_ty[k], r_sext[k], r_dst[k], r_src[k]);
                                r_done[k] = true;
                                rem -= 1;
                                progressed = true;
                            }
                        }
                        if !progressed {
                            for k in 0..n_ret {
                                if !r_done[k] {
                                    let saved_r = r_src[k];
                                    em.mov_reg(true, TMP0, saved_r);
                                    for j in 0..n_ret {
                                        if !r_done[j] && r_src[j] == saved_r {
                                            r_src[j] = TMP0;
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                }
                em.emit_epilogue(frame_bytes, saved_pair_mask);
                if !is_tail {
                    em.push(0xD65F_03C0); // ret
                } else if fb.term_op == TC_DIRECT {
                    em.push(0x1400_0000); // b #0 (patched by NativeReloc::CallFunc { is_tail: true })
                } else if fb.term_op == TC_EXT {
                    if (fb0_flags & BB_FLAG_LINUX_EXT_TAIL) != 0 {
                        em.push(0x9000_0010); // adrp x16, #0
                        em.push(0xF940_0210); // ldr  x16, [x16, #0]
                        em.push(0xD61F_0200); // br   x16
                    } else {
                        em.push(0x1400_0000); // b #0 (patched by NativeReloc::CallExt { is_tail: true })
                    }
                } else {
                    em.push(0xD61F_0200); // br x16
                }
            }
            TERM_TRAP => em.push(0xD420_0020),
            TERM_UNREACHABLE => em.push(0xD420_0000),
            _ => return ineligible(),
        }
    }

    if em.overflow {
        return FlatCodegenDesc { word_off, word_len: 0, clobber_mask: 0, status: CODEGEN_STATUS_OVERFLOW };
    }

    // Patch all forward and backward branch displacements (`b`, `b.cond`/`cbz`/`cbnz`, `tbz`/`tbnz`).
    for fi in 0..n_fixups {
        let pos = fixup_pos[fi] as usize;
        let target = bb_start_word[fixup_bb[fi] as usize] as i32;
        let delta = target - (pos as i32);
        em.patch_branch(pos, fixup_kind[fi], delta);
    }

    let packed_meta = (em.clobber_mask & CG_CLOBBER_GPR_MASK)
        | ((saved_pair_mask as u32) << CG_SAVED_PAIR_SHIFT)
        | if has_tail_call { CG_HAS_TAIL_CALL_BIT } else { 0 };
    FlatCodegenDesc {
        word_off,
        word_len: em.len as u32,
        clobber_mask: packed_meta,
        status: CODEGEN_STATUS_OK,
    }
}

/// Runs the bit-exact CPU reference ARM64 leaf codegen oracle over `batch`.
pub fn codegen_batch_cpu(
    ctx: &MetalContext,
    batch: &FlatSsaBatch,
) -> Result<(FlatCodegenOut, f64), String> {
    let n = batch.num_fns();
    let mut descs = ctx.alloc_buffer::<FlatCodegenDesc>(n.max(1))?;
    let mut words = ctx.alloc_buffer::<u32>(n.max(1).saturating_mul(MAX_CODEGEN_WORDS))?;
    descs.truncate(n);
    words.truncate(n.saturating_mul(MAX_CODEGEN_WORDS));
    if n == 0 {
        return Ok((FlatCodegenOut { descs, words }, 0.0));
    }

    let t0 = Instant::now();
    let fns_s = batch.fns.as_slice();
    let bb_s = batch.blocks.as_slice();
    let inst_s = batch.insts.as_slice();
    let phi_s = batch.phis.as_slice();
    let val_s = batch.val_tys.as_slice();
    let desc_s = descs.as_mut_slice();
    let word_s = words.as_mut_slice();

    for i in 0..n {
        let off = i * MAX_CODEGEN_WORDS;
        desc_s[i] = codegen_leaf_fn_cpu(
            fns_s[i],
            bb_s,
            inst_s,
            phi_s,
            val_s,
            off as u32,
            &mut word_s[off..off + MAX_CODEGEN_WORDS],
        );
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((FlatCodegenOut { descs, words }, ms))
}

/// Unpacks compiled [`NativeFn`]s from `descs`/`words`, reconstructing `NativeUnwind` (frameless or
/// Apple `UNWIND_ARM64_MODE_FRAME` with `saved_gpr_mask`) and `NativeReloc`s for `OP_GLOBAL_ADDR`
/// and `TERM_TAIL_CALL` (`CallFunc`/`CallExt`, `is_tail: true`) in exact RPO block emit order.
fn unpack_codegen_results(
    orig_indices: &[usize],
    fn_descs: &[FlatFnDesc],
    blocks: &[FlatBlock],
    insts: &[FlatInst],
    descs: &[FlatCodegenDesc],
    words: &[u32],
) -> (Vec<(usize, NativeFn, u32, bool)>, usize, usize, u64) {
    let mut compiled = Vec::with_capacity(orig_indices.len());
    let mut spilled = 0usize;
    let mut overflow = 0usize;
    let mut total_words = 0u64;
    for (slot, &orig_idx) in orig_indices.iter().enumerate() {
        let d = descs[slot];
        match d.status {
            CODEGEN_STATUS_OK if d.word_len > 0 => {
                let start = d.word_off as usize;
                let end = start + d.word_len as usize;
                let fn_words = &words[start..end];
                let fd = fn_descs[slot];
                let fb0 = &blocks[fd.bb_off as usize];
                let local_bytes = fb0.loop_depth as u32;
                let clobber_gpr = d.clobber_mask & CG_CLOBBER_GPR_MASK;
                let saved_pair_mask = ((d.clobber_mask >> CG_SAVED_PAIR_SHIFT) & 0x7) as u8;
                let has_tail_call = (d.clobber_mask & CG_HAS_TAIL_CALL_BIT) != 0;
                let unwind = if saved_pair_mask == 0 {
                    NativeUnwind { frame_bytes: local_bytes, frameless: true, ..Default::default() }
                } else {
                    let mut saved_gpr_mask = 0u16;
                    let mut n_pairs = 0u32;
                    for p in 0..3u16 {
                        if (saved_pair_mask & (1u8 << p)) != 0 {
                            saved_gpr_mask |= 0b11 << (2 * p);
                            n_pairs += 1;
                        }
                    }
                    NativeUnwind {
                        frame_bytes: local_bytes + n_pairs * 16,
                        saved_gpr_mask,
                        saved_fpr_mask: 0,
                        has_fp_lr: true,
                        frameless: false,
                    }
                };
                let mut relocs = Vec::new();
                if (fb0.flags & BB_FLAG_HAS_RELOC) != 0 {
                    let is_linux_ext = (fb0.flags & BB_FLAG_LINUX_EXT_TAIL) != 0;
                    let mut wi = 0usize;
                    let mut ok = true;
                    for b in 0..(fd.bb_len as usize) {
                        let fb = &blocks[fd.bb_off as usize + b];
                        let i0 = fb.inst_off as usize;
                        let i1 = i0 + fb.inst_len as usize;
                        for fi in &insts[i0..i1] {
                            if (fi.flags & INST_FLAG_DEAD) != 0 || fi.opcode != OP_GLOBAL_ADDR {
                                continue;
                            }
                            while wi < fn_words.len() && (fn_words[wi] & 0x9F00_0000) != 0x9000_0000 {
                                wi += 1;
                            }
                            if wi >= fn_words.len() {
                                ok = false;
                                break;
                            }
                            let word = wi as u32;
                            let reloc = match decode_global_kind(fi.aux) {
                                GlobalKind::Data(off) => NativeReloc::DataAddr { word, off },
                                GlobalKind::Rodata(off) => NativeReloc::RodataAddr { word, off },
                                GlobalKind::Func(func) => NativeReloc::FuncAddr { word, func },
                                GlobalKind::ExtDataGot(import) => NativeReloc::ExtDataGot { word, import },
                                GlobalKind::Tls(_) => {
                                    ok = false;
                                    break;
                                }
                            };
                            relocs.push(reloc);
                            wi += 2;
                        }
                        if !ok {
                            break;
                        }
                        if fb.term_kind == TERM_TAIL_CALL {
                            if fb.term_op == TC_DIRECT {
                                while wi < fn_words.len() && fn_words[wi] != 0x1400_0000 {
                                    wi += 1;
                                }
                                if wi >= fn_words.len() {
                                    ok = false;
                                    break;
                                }
                                relocs.push(NativeReloc::CallFunc {
                                    word: wi as u32,
                                    func: fb.term_imm as u32,
                                    is_tail: true,
                                });
                                wi += 1;
                            } else if fb.term_op == TC_EXT {
                                let target_word = if is_linux_ext { 0x9000_0010 } else { 0x1400_0000 };
                                while wi < fn_words.len() && fn_words[wi] != target_word {
                                    wi += 1;
                                }
                                if wi >= fn_words.len() {
                                    ok = false;
                                    break;
                                }
                                relocs.push(NativeReloc::CallExt {
                                    word: wi as u32,
                                    import: fb.term_imm as u32,
                                    is_tail: true,
                                });
                                wi += if is_linux_ext { 3 } else { 1 };
                            }
                        }
                    }
                    let tail = &fn_words[wi.min(fn_words.len())..];
                    if !ok
                        || tail
                            .iter()
                            .any(|&w| (w & 0x9F00_0000) == 0x9000_0000 || w == 0x1400_0000)
                    {
                        continue;
                    }
                }
                total_words += d.word_len as u64;
                compiled.push((
                    orig_idx,
                    NativeFn {
                        words: fn_words.to_vec(),
                        relocs,
                        unwind,
                        ..Default::default()
                    },
                    clobber_gpr,
                    has_tail_call,
                ));
            }
            CODEGEN_STATUS_SPILL => spilled += 1,
            CODEGEN_STATUS_OVERFLOW => overflow += 1,
            _ => {}
        }
    }
    (compiled, spilled, overflow, total_words)
}

/// Live Stage-5 pipeline entrypoint for `concorde-opt/src/lib.rs` (ARM64 macOS default).
pub fn codegen_small_leaf_fns_pipeline(
    fns: &[Option<SsaFn>],
    allow_fid: impl Fn(usize) -> bool + Sync,
) -> GpuCodegenPipelineResult {
    codegen_small_leaf_fns_pipeline_with_target_and_min(fns, true, allow_fid, effective_cg_min_batch())
}

/// Live Stage-5 pipeline entrypoint with explicit `is_macos` flag (`false` for `Arm64Linux`).
pub fn codegen_small_leaf_fns_pipeline_for_target(
    fns: &[Option<SsaFn>],
    is_macos: bool,
    allow_fid: impl Fn(usize) -> bool + Sync,
) -> GpuCodegenPipelineResult {
    codegen_small_leaf_fns_pipeline_with_target_and_min(fns, is_macos, allow_fid, effective_cg_min_batch())
}

/// Same as [`codegen_small_leaf_fns_pipeline`] with an explicit minimum batch threshold.
pub fn codegen_small_leaf_fns_pipeline_with_min(
    fns: &[Option<SsaFn>],
    allow_fid: impl Fn(usize) -> bool + Sync,
    min_batch: usize,
) -> GpuCodegenPipelineResult {
    codegen_small_leaf_fns_pipeline_with_target_and_min(fns, true, allow_fid, min_batch)
}

/// Full Stage-5 GPU ARM64 codegen pipeline with explicit `is_macos` target and minimum batch size.
pub fn codegen_small_leaf_fns_pipeline_with_target_and_min(
    fns: &[Option<SsaFn>],
    is_macos: bool,
    allow_fid: impl Fn(usize) -> bool + Sync,
    min_batch: usize,
) -> GpuCodegenPipelineResult {
    let n_total = fns.len();
    let log_stats = std::env::var_os("CONCORDE_GPU_CG_STATS").is_some();
    if !gpu_codegen_pipeline_enabled() || (!log_stats && n_total < min_batch) {
        return GpuCodegenPipelineResult {
            report: GpuCodegenReport { total_fns: n_total, ..Default::default() },
            compiled: Vec::new(),
        };
    }

    let t_total = Instant::now();
    let t_pack = Instant::now();
    let cg_stats = log_stats.then(CgRejectStats::new);
    // Pure-CPU parallel eligibility scan BEFORE touching `MetalContext` or `concorde-gpu.lock`!
    let Some(scanned) = scan_opt_fns_meta(fns, true, &allow_fid, min_batch, cg_stats.as_ref()) else {
        let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;
        if let Some(st) = cg_stats.as_ref() {
            st.print(0, 0, 0, 0.0);
        }
        return GpuCodegenPipelineResult {
            report: GpuCodegenReport {
                total_fns: n_total,
                pack_ms,
                total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
                ..Default::default()
            },
            compiled: Vec::new(),
        };
    };

    let _release_lock = ReleaseGpuLockGuard;
    let res = with_gpu_session(|sess| {
        if !sess.ctx.has_device() {
            return Ok(GpuCodegenPipelineResult {
                report: GpuCodegenReport { total_fns: n_total, ..Default::default() },
                compiled: Vec::new(),
            });
        }
        pack_scanned_opt_fns_into(&sess.ctx, fns, &mut sess.scratch, true, is_macos, scanned)?;
        let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;

        let eligible_fns = sess.scratch.num_fns();
        let exec_ms = dispatch_scratch_arm64_codegen_gpu(&mut sess.ctx, &mut sess.scratch)?;
        sess.cg_warm = true;
        concorde_gpu::release_lock_when_idle();

        let t_unpack = Instant::now();
        let fn_descs = &sess.scratch.fns.as_ref().unwrap().as_slice()[..eligible_fns];
        let blocks = sess.scratch.blocks.as_ref().unwrap().as_slice();
        let insts = sess.scratch.insts.as_ref().unwrap().as_slice();
        let descs = &sess.scratch.cg_descs.as_ref().unwrap().as_slice()[..eligible_fns];
        let words = sess.scratch.cg_words.as_ref().unwrap().as_slice();
        let (compiled, spilled_fns, overflow_fns, total_words) =
            unpack_codegen_results(&sess.scratch.orig_indices, fn_descs, blocks, insts, descs, words);
        let unpack_ms = t_unpack.elapsed().as_secs_f64() * 1000.0;
        if let Some(st) = cg_stats.as_ref() {
            st.print(compiled.len(), spilled_fns, overflow_fns, exec_ms);
        }

        Ok(GpuCodegenPipelineResult {
            report: GpuCodegenReport {
                total_fns: n_total,
                eligible_fns,
                compiled_fns: compiled.len(),
                spilled_fns,
                overflow_fns,
                total_words,
                used_gpu: true,
                pack_ms,
                exec_ms,
                unpack_ms,
                total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
            },
            compiled,
        })
    });

    res.unwrap_or_else(|_| GpuCodegenPipelineResult {
        report: GpuCodegenReport { total_fns: n_total, ..Default::default() },
        compiled: Vec::new(),
    })
}

// ============================================================================
// Metal Shading Language (MSL) Compute Kernels
// ============================================================================

const GPU_BATCH_COMMON_METAL: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant uint MAX_BLOCKS = 4u;
constant uint MAX_CG_BLOCKS = 32u;
constant uint MAX_VALS = 64u;
constant uint MAX_CG_VALS = 128u;
constant uint MAX_PHI_ARGS = 6u;
constant uint MAX_EDGE_PHIS = 16u;
constant uint MAX_RETS = 8u;
constant uint MAX_CG_FIXUPS = 64u;
constant uint32_t MAX_CG_FRAME_BYTES = 2048u;
constant uint32_t MAX_CG_MEMCPY_BYTES = 128u;
constant uint16_t INVALID_VAL = 0xFFFFu;
constant uint16_t INVALID_POS = 0xFFFFu;
constant uint8_t INVALID_BB = 0xFFu;

constant uint8_t OP_CONST = 0u;
constant uint8_t OP_COPY = 1u;
constant uint8_t OP_STACK_ADDR = 3u;
constant uint8_t OP_GLOBAL_ADDR = 4u;
constant uint8_t OP_INT_BIN = 6u;
constant uint8_t OP_INT_BIN_IMM = 7u;
constant uint8_t OP_INT_UN = 8u;
constant uint8_t OP_ICMP = 9u;
constant uint8_t OP_ICMP_IMM = 10u;
constant uint8_t OP_SELECT = 11u;
constant uint8_t OP_ZEXT = 12u;
constant uint8_t OP_SEXT = 13u;
constant uint8_t OP_TRUNC = 14u;
constant uint8_t OP_BITCAST = 15u;
constant uint8_t OP_PTR_IDX = 16u;
constant uint8_t OP_LOAD = 17u;
constant uint8_t OP_LOAD_IDX = 18u;
constant uint8_t OP_STORE = 19u;
constant uint8_t OP_STORE_IDX = 20u;
constant uint8_t OP_SLOT_LOAD = 21u;
constant uint8_t OP_SLOT_STORE = 22u;
constant uint8_t OP_MADD = 23u;
constant uint8_t OP_ATOMIC_LOAD = 24u;
constant uint8_t OP_ATOMIC_STORE = 25u;
constant uint8_t OP_FENCE = 26u;
constant uint8_t OP_MEMCPY = 27u;
constant uint8_t OP_SLOT_COPY = 28u;
constant uint8_t OP_INT_OVF = 29u;

constant uint32_t GK_EXT_DATA_GOT = 3u;
constant uint32_t GK_TLS = 4u;
constant uint64_t CG_SLOT_FOLDED = 0xFFFFFFFFFFFFFFFFull;

constant uint32_t INST_FLAG_DEAD = 1u << 0u;
constant uint32_t INST_FLAG_SIDE_EFFECT = 1u << 1u;

constant uint8_t PHI_FLAG_DEAD = 1u << 0u;
constant uint8_t PHI_FLAG_FOLDED_CONST = 1u << 1u;

constant uint8_t TERM_JUMP = 0u;
constant uint8_t TERM_BR_IF = 1u;
constant uint8_t TERM_BR_ICMP = 2u;
constant uint8_t TERM_BR_ICMP_IMM = 3u;
constant uint8_t TERM_RET = 4u;
constant uint8_t TERM_TRAP = 5u;
constant uint8_t TERM_UNREACHABLE = 6u;
constant uint8_t TERM_TAIL_CALL = 7u;

constant uint8_t TC_DIRECT = 0u;
constant uint8_t TC_EXT = 1u;
constant uint8_t TC_INDIRECT = 2u;

constant uint8_t BB_FLAG_LINUX_EXT_TAIL = 1u << 2u;

struct alignas(16) FlatFnDesc {
    uint32_t inst_off;
    uint32_t inst_len;
    uint32_t bb_off;
    uint32_t bb_len;
    uint32_t phi_off;
    uint32_t phi_len;
    uint32_t val_off;
    uint32_t val_len;
};

struct alignas(16) FlatBlock {
    uint64_t term_imm;
    uint32_t inst_off;
    uint32_t inst_len;
    uint32_t phi_off;
    uint32_t phi_len;
    uint8_t term_kind;
    uint8_t term_ty;
    uint8_t term_op;
    uint8_t ret_len;
    uint8_t succ0;
    uint8_t succ1;
    uint8_t reachable;
    uint8_t flags;
    uint16_t term_a;
    uint16_t term_b;
    uint16_t loop_depth;
    uint16_t _pad;
    uint16_t ret_vals[8];
    uint16_t ret_regs[8];
    uint8_t ret_tys[8];
};

struct alignas(16) FlatInst {
    uint64_t imm;
    uint64_t aux;
    uint32_t flags;
    uint16_t dst;
    uint16_t a;
    uint16_t b;
    uint16_t c;
    uint8_t opcode;
    uint8_t subop;
    uint8_t ty;
    uint8_t src_ty;
};

struct alignas(16) FlatPhi {
    uint64_t folded_const;
    uint16_t arg_val[6];
    uint16_t dst;
    uint8_t pred_bb[6];
    uint8_t ty;
    uint8_t n_args;
    uint8_t flags;
    uint8_t _pad;
};

struct alignas(16) FlatOptStats {
    uint32_t consts_folded;
    uint32_t insts_simplified;
    uint32_t insts_killed;
    uint32_t branches_folded;
    uint32_t phis_folded;
    uint32_t changed;
    uint32_t _pad[2];
};

inline bool ty_is_scalar_gpr(uint8_t ty) {
    return ty == 0u || ty == 1u || ty == 2u || ty == 3u || ty == 7u;
}

inline uint32_t ty_bits(uint8_t ty) {
    if (ty == 0u) return 8u;
    if (ty == 1u) return 16u;
    if (ty == 2u || ty == 5u) return 32u;
    return 64u;
}

inline uint64_t ty_mask(uint8_t ty) {
    if (ty == 0u) return 0xFFull;
    if (ty == 1u) return 0xFFFFull;
    if (ty == 2u || ty == 5u) return 0xFFFFFFFFull;
    return 0xFFFFFFFFFFFFFFFFull;
}

inline int64_t sext_i64(uint8_t ty, uint64_t v) {
    if (ty == 0u) return int64_t(int8_t(v & 0xFFull));
    if (ty == 1u) return int64_t(int16_t(v & 0xFFFFull));
    if (ty == 2u) return int64_t(int32_t(v & 0xFFFFFFFFull));
    return int64_t(v);
}
"#;

const GPU_BATCH_OPT_METAL: &str = r#"
inline int64_t min_signed(uint8_t ty) {
    if (ty == 0u) return -128ll;
    if (ty == 1u) return -32768ll;
    if (ty == 2u) return -2147483648ll;
    return (-9223372036854775807ll - 1ll);
}

inline uint64_t u64_mulhi(uint64_t a, uint64_t b) {
    uint64_t a_lo = a & 0xFFFFFFFFull;
    uint64_t a_hi = a >> 32u;
    uint64_t b_lo = b & 0xFFFFFFFFull;
    uint64_t b_hi = b >> 32u;
    uint64_t p0 = a_lo * b_lo;
    uint64_t p1 = a_lo * b_hi;
    uint64_t p2 = a_hi * b_lo;
    uint64_t p3 = a_hi * b_hi;
    uint64_t cy = ((p0 >> 32u) + (p1 & 0xFFFFFFFFull) + (p2 & 0xFFFFFFFFull)) >> 32u;
    return p3 + (p1 >> 32u) + (p2 >> 32u) + cy;
}

inline uint64_t i64_mulhi(int64_t sa, int64_t sb) {
    uint64_t a = uint64_t(sa);
    uint64_t b = uint64_t(sb);
    uint64_t hi = u64_mulhi(a, b);
    if (sa < 0ll) hi -= b;
    if (sb < 0ll) hi -= a;
    return hi;
}

inline bool eval_int_bin(uint8_t ty, uint8_t op, uint64_t lhs, uint64_t rhs, thread uint64_t& out) {
    if (!ty_is_scalar_gpr(ty)) return false;
    uint64_t mask = ty_mask(ty);
    uint32_t bits = ty_bits(ty);
    uint64_t a = lhs & mask;
    uint64_t b = rhs & mask;
    uint32_t sh = uint32_t(b) & (bits - 1u);
    uint64_t res = 0ull;
    switch (op) {
        case 0u: res = a + b; break;
        case 1u: res = a - b; break;
        case 2u: res = a * b; break;
        case 3u:
            if (b == 0ull) return false;
            res = a / b;
            break;
        case 4u: {
            int64_t sa = sext_i64(ty, a);
            int64_t sb = sext_i64(ty, b);
            if (sb == 0ll || (sa == min_signed(ty) && sb == -1ll)) return false;
            res = uint64_t(sa / sb);
            break;
        }
        case 5u:
            if (b == 0ull) return false;
            res = a % b;
            break;
        case 6u: {
            int64_t sa = sext_i64(ty, a);
            int64_t sb = sext_i64(ty, b);
            if (sb == 0ll || (sa == min_signed(ty) && sb == -1ll)) return false;
            res = uint64_t(sa % sb);
            break;
        }
        case 7u: res = a & b; break;
        case 8u: res = a | b; break;
        case 9u: res = a ^ b; break;
        case 10u: res = a << sh; break;
        case 11u: res = a >> sh; break;
        case 12u: {
            int64_t sa = sext_i64(ty, a);
            res = uint64_t(sa >> sh);
            break;
        }
        case 13u:
            if (ty == 2u) {
                res = (uint64_t(uint32_t(a)) * uint64_t(uint32_t(b))) >> 32u;
            } else if (ty == 3u || ty == 7u) {
                res = u64_mulhi(a, b);
            } else {
                return false;
            }
            break;
        case 14u:
            if (ty == 2u) {
                int64_t p = int64_t(int32_t(a)) * int64_t(int32_t(b));
                res = uint64_t(uint32_t(uint64_t(p) >> 32u));
            } else if (ty == 3u || ty == 7u) {
                res = i64_mulhi(int64_t(a), int64_t(b));
            } else {
                return false;
            }
            break;
        case 15u:
            res = (sh == 0u) ? a : ((a >> sh) | (a << (bits - sh)));
            break;
        default:
            return false;
    }
    out = res & mask;
    return true;
}

inline uint64_t bswap64(uint64_t x) {
    x = ((x & 0x00FF00FF00FF00FFull) << 8u) | ((x >> 8u) & 0x00FF00FF00FF00FFull);
    x = ((x & 0x0000FFFF0000FFFFull) << 16u) | ((x >> 16u) & 0x0000FFFF0000FFFFull);
    return (x << 32u) | (x >> 32u);
}

inline uint64_t rbit64(uint64_t x) {
    uint32_t lo = reverse_bits(uint32_t(x));
    uint32_t hi = reverse_bits(uint32_t(x >> 32u));
    return (uint64_t(lo) << 32u) | uint64_t(hi);
}

inline bool eval_int_un(uint8_t ty, uint8_t op, uint64_t src, thread uint64_t& out) {
    if (!ty_is_scalar_gpr(ty)) return false;
    uint64_t mask = ty_mask(ty);
    uint64_t a = src & mask;
    uint64_t res = 0ull;
    switch (op) {
        case 0u: res = 0ull - a; break;
        case 1u: res = ~a; break;
        case 2u:
            if (ty == 0u) res = uint64_t(clz(uint8_t(a)));
            else if (ty == 1u) res = uint64_t(clz(uint16_t(a)));
            else if (ty == 2u) res = uint64_t(clz(uint32_t(a)));
            else {
                uint32_t hi = uint32_t(a >> 32u);
                res = (hi != 0u) ? uint64_t(clz(hi)) : uint64_t(32u + clz(uint32_t(a)));
            }
            break;
        case 3u:
            if (ty == 0u) res = uint64_t(reverse_bits(uint8_t(a)));
            else if (ty == 1u) res = uint64_t(reverse_bits(uint16_t(a)));
            else if (ty == 2u) res = uint64_t(reverse_bits(uint32_t(a)));
            else res = rbit64(a);
            break;
        case 4u:
            if (ty == 0u) res = a;
            else if (ty == 1u) res = ((a & 0xFFull) << 8u) | ((a >> 8u) & 0xFFull);
            else if (ty == 2u) {
                uint32_t v = uint32_t(a);
                res = uint64_t(((v & 0xFFu) << 24u) | ((v & 0xFF00u) << 8u) |
                               ((v >> 8u) & 0xFF00u) | ((v >> 24u) & 0xFFu));
            } else {
                res = bswap64(a);
            }
            break;
        case 5u:
            res = uint64_t(popcount(uint32_t(a)) + popcount(uint32_t(a >> 32u)));
            break;
        default:
            return false;
    }
    out = res & mask;
    return true;
}

inline bool eval_icmp(uint8_t ty, uint8_t op, uint64_t lhs, uint64_t rhs, thread uint64_t& out) {
    if (!ty_is_scalar_gpr(ty)) return false;
    uint64_t mask = ty_mask(ty);
    uint64_t a = lhs & mask;
    uint64_t b = rhs & mask;
    int64_t sa = sext_i64(ty, a);
    int64_t sb = sext_i64(ty, b);
    bool r = false;
    switch (op) {
        case 0u: r = (a == b); break;
        case 1u: r = (a != b); break;
        case 2u: r = (a < b); break;
        case 3u: r = (a <= b); break;
        case 4u: r = (a > b); break;
        case 5u: r = (a >= b); break;
        case 6u: r = (sa < sb); break;
        case 7u: r = (sa <= sb); break;
        case 8u: r = (sa > sb); break;
        case 9u: r = (sa >= sb); break;
        default: return false;
    }
    out = r ? 1ull : 0ull;
    return true;
}

inline uint8_t swap_icmp(uint8_t op) {
    switch (op) {
        case 0u: return 0u;
        case 1u: return 1u;
        case 2u: return 4u;
        case 3u: return 5u;
        case 4u: return 2u;
        case 5u: return 3u;
        case 6u: return 8u;
        case 7u: return 9u;
        case 8u: return 6u;
        default: return 7u;
    }
}

inline uint16_t resolve_alias(thread const uint8_t* alias, uint16_t v) {
    if (v == INVALID_VAL || v >= MAX_VALS) return v;
    uint8_t a = alias[v];
    return (a == INVALID_BB) ? v : uint16_t(a);
}

inline void rewrite_inst_uses(device FlatInst& fi, thread const uint8_t* alias) {
    switch (fi.opcode) {
        case OP_COPY:
        case OP_INT_BIN_IMM:
        case OP_INT_UN:
        case OP_ICMP_IMM:
        case OP_ZEXT:
        case OP_SEXT:
        case OP_TRUNC:
        case OP_BITCAST:
        case OP_LOAD:
        case OP_SLOT_STORE:
            fi.a = resolve_alias(alias, fi.a);
            break;
        case OP_INT_BIN:
        case OP_ICMP:
        case OP_PTR_IDX:
        case OP_LOAD_IDX:
        case OP_STORE:
            fi.a = resolve_alias(alias, fi.a);
            fi.b = resolve_alias(alias, fi.b);
            break;
        case OP_SELECT:
        case OP_STORE_IDX:
            fi.a = resolve_alias(alias, fi.a);
            fi.b = resolve_alias(alias, fi.b);
            fi.c = resolve_alias(alias, fi.c);
            break;
        default:
            break;
    }
}

inline void rewrite_term_uses(device FlatBlock& fb, thread const uint8_t* alias) {
    if (fb.term_kind == TERM_BR_IF || fb.term_kind == TERM_BR_ICMP_IMM) {
        fb.term_a = resolve_alias(alias, fb.term_a);
    } else if (fb.term_kind == TERM_BR_ICMP) {
        fb.term_a = resolve_alias(alias, fb.term_a);
        fb.term_b = resolve_alias(alias, fb.term_b);
    } else if (fb.term_kind == TERM_RET) {
        for (uint k = 0u; k < fb.ret_len; ++k) {
            fb.ret_vals[k] = resolve_alias(alias, fb.ret_vals[k]);
        }
    }
}

kernel void sccp_const_fold(
    device const FlatFnDesc* fns [[buffer(0)]],
    device FlatBlock* blocks [[buffer(1)]],
    device FlatInst* insts [[buffer(2)]],
    device FlatPhi* phis [[buffer(3)]],
    device const uint8_t* val_tys [[buffer(4)]],
    device FlatOptStats* stats [[buffer(5)]],
    constant uint32_t& num_fns [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_fns) return;
    FlatFnDesc desc = fns[tid];
    uint32_t bb_base = desc.bb_off;
    uint32_t bb_len = desc.bb_len;
    uint32_t val_base = desc.val_off;

    uint8_t reach_mask = 1u;
    uint8_t edge_reach[MAX_BLOCKS] = {0u, 0u, 0u, 0u};
    uint64_t const_mask = 0ull;
    uint64_t const_val[MAX_VALS];
    uint8_t alias[MAX_VALS];
    for (uint i = 0u; i < desc.val_len; ++i) {
        const_val[i] = 0ull;
        alias[i] = INVALID_BB;
    }

    FlatOptStats st = stats[tid];

    for (uint b = 0u; b < bb_len; ++b) {
        bool is_reach = (reach_mask & (1u << b)) != 0u;
        blocks[bb_base + b].reachable = is_reach ? 1u : 0u;
        if (!is_reach) continue;

        uint32_t p0 = blocks[bb_base + b].phi_off;
        uint32_t p1 = p0 + blocks[bb_base + b].phi_len;
        for (uint32_t pi = p0; pi < p1; ++pi) {
            device FlatPhi& fp = phis[pi];
            uint32_t n_reach = 0u;
            bool all_const = true;
            bool same_const = true;
            uint64_t first_const = 0ull;
            bool same_val = true;
            uint16_t first_val = INVALID_VAL;

            for (uint k = 0u; k < fp.n_args; ++k) {
                uint8_t pred = fp.pred_bb[k];
                if (pred >= MAX_BLOCKS || (edge_reach[b] & (1u << pred)) == 0u) continue;
                uint16_t v = resolve_alias(alias, fp.arg_val[k]);
                fp.arg_val[k] = v;
                bool v_is_const = (v < MAX_VALS) && ((const_mask & (1ull << v)) != 0ull);
                if (n_reach == 0u) {
                    first_val = v;
                    if (v_is_const) {
                        first_const = const_val[v];
                    } else {
                        all_const = false;
                    }
                } else {
                    if (v != first_val) same_val = false;
                    if (!v_is_const) {
                        all_const = false;
                    } else if (all_const && const_val[v] != first_const) {
                        same_const = false;
                    }
                }
                n_reach += 1u;
            }

            if (n_reach > 0u && all_const && same_const) {
                fp.flags |= PHI_FLAG_FOLDED_CONST;
                fp.folded_const = first_const;
                const_mask |= (1ull << fp.dst);
                const_val[fp.dst] = first_const;
                st.phis_folded += 1u;
                st.changed = 1u;
            } else if (n_reach > 0u && same_val && first_val != INVALID_VAL) {
                alias[fp.dst] = uint8_t(first_val);
                st.phis_folded += 1u;
                st.changed = 1u;
            }
        }

        uint32_t i0 = blocks[bb_base + b].inst_off;
        uint32_t i1 = i0 + blocks[bb_base + b].inst_len;
        for (uint32_t ii = i0; ii < i1; ++ii) {
            device FlatInst& fi = insts[ii];
            if ((fi.flags & INST_FLAG_DEAD) != 0u) continue;
            rewrite_inst_uses(fi, alias);

            uint8_t opc = fi.opcode;
            if (opc == OP_CONST) {
                if (ty_is_scalar_gpr(fi.ty)) {
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = fi.imm & ty_mask(fi.ty);
                }
            } else if (opc == OP_COPY) {
                uint16_t src = fi.a;
                if (src < MAX_VALS && ((const_mask & (1ull << src)) != 0ull) && ty_is_scalar_gpr(fi.ty)) {
                    uint64_t c = const_val[src] & ty_mask(fi.ty);
                    fi.opcode = OP_CONST;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                } else if (src < MAX_VALS) {
                    alias[fi.dst] = uint8_t(src);
                }
            } else if (opc == OP_INT_BIN) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                bool b_c = (fi.b < MAX_VALS) && ((const_mask & (1ull << fi.b)) != 0ull);
                uint64_t c = 0ull;
                if (a_c && b_c && eval_int_bin(fi.ty, fi.subop, const_val[fi.a], const_val[fi.b], c)) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.b = INVALID_VAL;
                    fi.imm = c;
                    fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_INT_BIN_IMM) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                uint64_t c = 0ull;
                if (a_c && eval_int_bin(fi.ty, fi.subop, const_val[fi.a], fi.imm, c)) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_INT_UN) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                uint64_t c = 0ull;
                if (a_c && eval_int_un(fi.ty, fi.subop, const_val[fi.a], c)) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_ICMP) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                bool b_c = (fi.b < MAX_VALS) && ((const_mask & (1ull << fi.b)) != 0ull);
                uint64_t c = 0ull;
                if (a_c && b_c && eval_icmp(fi.ty, fi.subop, const_val[fi.a], const_val[fi.b], c)) {
                    uint8_t dst_ty = val_tys[val_base + uint32_t(fi.dst)];
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.ty = dst_ty;
                    fi.a = INVALID_VAL;
                    fi.b = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_ICMP_IMM) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                uint64_t c = 0ull;
                if (a_c && eval_icmp(fi.ty, fi.subop, const_val[fi.a], fi.imm, c)) {
                    uint8_t dst_ty = val_tys[val_base + uint32_t(fi.dst)];
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.ty = dst_ty;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_SELECT) {
                bool cond_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                if (cond_c) {
                    uint16_t chosen = (const_val[fi.a] != 0ull) ? fi.b : fi.c;
                    if (chosen < MAX_VALS && ((const_mask & (1ull << chosen)) != 0ull) && ty_is_scalar_gpr(fi.ty)) {
                        uint64_t c = const_val[chosen] & ty_mask(fi.ty);
                        fi.opcode = OP_CONST;
                        fi.a = INVALID_VAL;
                        fi.b = INVALID_VAL;
                        fi.c = INVALID_VAL;
                        fi.imm = c;
                        const_mask |= (1ull << fi.dst);
                        const_val[fi.dst] = c;
                    } else {
                        fi.opcode = OP_COPY;
                        fi.a = chosen;
                        fi.b = INVALID_VAL;
                        fi.c = INVALID_VAL;
                        if (chosen < MAX_VALS) alias[fi.dst] = uint8_t(chosen);
                    }
                    st.consts_folded += 1u;
                    st.changed = 1u;
                } else if (fi.b == fi.c) {
                    uint16_t chosen = fi.b;
                    fi.opcode = OP_COPY;
                    fi.a = chosen;
                    fi.b = INVALID_VAL;
                    fi.c = INVALID_VAL;
                    if (chosen < MAX_VALS) alias[fi.dst] = uint8_t(chosen);
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_ZEXT || opc == OP_TRUNC) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                if (a_c && ty_is_scalar_gpr(fi.ty) && ty_is_scalar_gpr(fi.src_ty)) {
                    uint64_t c = (const_val[fi.a] & ty_mask(fi.src_ty)) & ty_mask(fi.ty);
                    fi.opcode = OP_CONST;
                    fi.src_ty = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_SEXT) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                if (a_c && ty_is_scalar_gpr(fi.ty) && ty_is_scalar_gpr(fi.src_ty)) {
                    uint64_t c = uint64_t(sext_i64(fi.src_ty, const_val[fi.a])) & ty_mask(fi.ty);
                    fi.opcode = OP_CONST;
                    fi.src_ty = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_BITCAST) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                if (a_c && ty_is_scalar_gpr(fi.ty)) {
                    uint64_t c = const_val[fi.a] & ty_mask(fi.ty);
                    fi.opcode = OP_CONST;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            }
        }

        device FlatBlock& fb = blocks[bb_base + b];
        rewrite_term_uses(fb, alias);
        uint8_t b_bit = uint8_t(1u << b);
        if (fb.term_kind == TERM_JUMP) {
            if (fb.succ0 < bb_len) {
                reach_mask |= (1u << fb.succ0);
                edge_reach[fb.succ0] |= b_bit;
            }
        } else if (fb.term_kind == TERM_BR_IF) {
            if (fb.term_a < MAX_VALS && ((const_mask & (1ull << fb.term_a)) != 0ull)) {
                uint8_t taken = (const_val[fb.term_a] != 0ull) ? fb.succ0 : fb.succ1;
                fb.term_kind = TERM_JUMP;
                fb.term_a = INVALID_VAL;
                fb.succ0 = taken;
                fb.succ1 = INVALID_BB;
                if (taken < bb_len) {
                    reach_mask |= (1u << taken);
                    edge_reach[taken] |= b_bit;
                }
                st.branches_folded += 1u;
                st.changed = 1u;
            } else {
                if (fb.succ0 < bb_len) {
                    reach_mask |= (1u << fb.succ0);
                    edge_reach[fb.succ0] |= b_bit;
                }
                if (fb.succ1 < bb_len) {
                    reach_mask |= (1u << fb.succ1);
                    edge_reach[fb.succ1] |= b_bit;
                }
            }
        } else if (fb.term_kind == TERM_BR_ICMP) {
            bool a_c = (fb.term_a < MAX_VALS) && ((const_mask & (1ull << fb.term_a)) != 0ull);
            bool b_c = (fb.term_b < MAX_VALS) && ((const_mask & (1ull << fb.term_b)) != 0ull);
            uint64_t res = 0ull;
            if (a_c && b_c && eval_icmp(fb.term_ty, fb.term_op, const_val[fb.term_a], const_val[fb.term_b], res)) {
                uint8_t taken = (res != 0ull) ? fb.succ0 : fb.succ1;
                fb.term_kind = TERM_JUMP;
                fb.term_a = INVALID_VAL;
                fb.term_b = INVALID_VAL;
                fb.succ0 = taken;
                fb.succ1 = INVALID_BB;
                if (taken < bb_len) {
                    reach_mask |= (1u << taken);
                    edge_reach[taken] |= b_bit;
                }
                st.branches_folded += 1u;
                st.changed = 1u;
            } else {
                if (fb.succ0 < bb_len) {
                    reach_mask |= (1u << fb.succ0);
                    edge_reach[fb.succ0] |= b_bit;
                }
                if (fb.succ1 < bb_len) {
                    reach_mask |= (1u << fb.succ1);
                    edge_reach[fb.succ1] |= b_bit;
                }
            }
        } else if (fb.term_kind == TERM_BR_ICMP_IMM) {
            bool a_c = (fb.term_a < MAX_VALS) && ((const_mask & (1ull << fb.term_a)) != 0ull);
            uint64_t res = 0ull;
            if (a_c && eval_icmp(fb.term_ty, fb.term_op, const_val[fb.term_a], fb.term_imm, res)) {
                uint8_t taken = (res != 0ull) ? fb.succ0 : fb.succ1;
                fb.term_kind = TERM_JUMP;
                fb.term_a = INVALID_VAL;
                fb.succ0 = taken;
                fb.succ1 = INVALID_BB;
                if (taken < bb_len) {
                    reach_mask |= (1u << taken);
                    edge_reach[taken] |= b_bit;
                }
                st.branches_folded += 1u;
                st.changed = 1u;
            } else {
                if (fb.succ0 < bb_len) {
                    reach_mask |= (1u << fb.succ0);
                    edge_reach[fb.succ0] |= b_bit;
                }
                if (fb.succ1 < bb_len) {
                    reach_mask |= (1u << fb.succ1);
                    edge_reach[fb.succ1] |= b_bit;
                }
            }
        }
    }

    stats[tid] = st;
}

kernel void instcombine(
    device const FlatFnDesc* fns [[buffer(0)]],
    device FlatBlock* blocks [[buffer(1)]],
    device FlatInst* insts [[buffer(2)]],
    device FlatPhi* phis [[buffer(3)]],
    device const uint8_t* val_tys [[buffer(4)]],
    device FlatOptStats* stats [[buffer(5)]],
    constant uint32_t& num_fns [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_fns) return;
    FlatFnDesc desc = fns[tid];
    uint32_t bb_base = desc.bb_off;
    uint32_t bb_len = desc.bb_len;
    uint32_t val_base = desc.val_off;

    uint64_t const_mask = 0ull;
    uint64_t const_val[MAX_VALS];
    uint8_t alias[MAX_VALS];
    uint8_t un_op[MAX_VALS];
    uint8_t un_src[MAX_VALS];
    for (uint i = 0u; i < desc.val_len; ++i) {
        const_val[i] = 0ull;
        alias[i] = INVALID_BB;
        un_op[i] = INVALID_BB;
        un_src[i] = INVALID_BB;
    }

    FlatOptStats st = stats[tid];

    for (uint b = 0u; b < bb_len; ++b) {
        if (blocks[bb_base + b].reachable == 0u) continue;

        uint32_t p0 = blocks[bb_base + b].phi_off;
        uint32_t p1 = p0 + blocks[bb_base + b].phi_len;
        for (uint32_t pi = p0; pi < p1; ++pi) {
            device FlatPhi& fp = phis[pi];
            if ((fp.flags & PHI_FLAG_DEAD) != 0u) continue;
            if ((fp.flags & PHI_FLAG_FOLDED_CONST) != 0u) {
                const_mask |= (1ull << fp.dst);
                const_val[fp.dst] = fp.folded_const;
                continue;
            }
            for (uint k = 0u; k < fp.n_args; ++k) {
                fp.arg_val[k] = resolve_alias(alias, fp.arg_val[k]);
            }
        }

        uint32_t i0 = blocks[bb_base + b].inst_off;
        uint32_t i1 = i0 + blocks[bb_base + b].inst_len;
        for (uint32_t ii = i0; ii < i1; ++ii) {
            device FlatInst& fi = insts[ii];
            if ((fi.flags & INST_FLAG_DEAD) != 0u) continue;
            rewrite_inst_uses(fi, alias);

            if (fi.opcode == OP_INT_BIN && ty_is_scalar_gpr(fi.ty)) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                bool b_c = (fi.b < MAX_VALS) && ((const_mask & (1ull << fi.b)) != 0ull);
                bool is_comm = (fi.subop == 0u || fi.subop == 2u || fi.subop == 7u ||
                                fi.subop == 8u || fi.subop == 9u);
                if (b_c && !a_c) {
                    uint64_t imm = const_val[fi.b] & ty_mask(fi.ty);
                    bool traps = ((fi.subop == 3u || fi.subop == 5u) && imm == 0ull) ||
                                 ((fi.subop == 4u || fi.subop == 6u) &&
                                  (imm == 0ull || imm == ty_mask(fi.ty)));
                    fi.opcode = OP_INT_BIN_IMM;
                    fi.b = INVALID_VAL;
                    fi.imm = imm;
                    if (!traps) fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                } else if (a_c && !b_c && is_comm) {
                    uint64_t imm = const_val[fi.a] & ty_mask(fi.ty);
                    fi.opcode = OP_INT_BIN_IMM;
                    fi.a = fi.b;
                    fi.b = INVALID_VAL;
                    fi.imm = imm;
                    fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                }
            }

            if (fi.opcode == OP_ICMP && ty_is_scalar_gpr(fi.ty)) {
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                bool b_c = (fi.b < MAX_VALS) && ((const_mask & (1ull << fi.b)) != 0ull);
                if (b_c && !a_c) {
                    fi.opcode = OP_ICMP_IMM;
                    fi.imm = const_val[fi.b] & ty_mask(fi.ty);
                    fi.b = INVALID_VAL;
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                } else if (a_c && !b_c) {
                    fi.opcode = OP_ICMP_IMM;
                    fi.subop = swap_icmp(fi.subop);
                    fi.imm = const_val[fi.a] & ty_mask(fi.ty);
                    fi.a = fi.b;
                    fi.b = INVALID_VAL;
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                }
            }

            uint8_t opc = fi.opcode;
            if (opc == OP_CONST) {
                if (ty_is_scalar_gpr(fi.ty)) {
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = fi.imm & ty_mask(fi.ty);
                }
            } else if (opc == OP_COPY) {
                if (fi.a < MAX_VALS && ((const_mask & (1ull << fi.a)) != 0ull) && ty_is_scalar_gpr(fi.ty)) {
                    uint64_t c = const_val[fi.a] & ty_mask(fi.ty);
                    fi.opcode = OP_CONST;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                } else if (fi.a < MAX_VALS) {
                    alias[fi.dst] = uint8_t(fi.a);
                }
            } else if (opc == OP_INT_BIN && fi.a == fi.b && ty_is_scalar_gpr(fi.ty)) {
                if (fi.subop == 1u || fi.subop == 9u) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.b = INVALID_VAL;
                    fi.imm = 0ull;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = 0ull;
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                } else if (fi.subop == 7u || fi.subop == 8u) {
                    uint16_t src = fi.a;
                    fi.opcode = OP_COPY;
                    fi.subop = 0u;
                    fi.b = INVALID_VAL;
                    if (src < MAX_VALS) alias[fi.dst] = uint8_t(src);
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_INT_BIN_IMM && ty_is_scalar_gpr(fi.ty)) {
                uint64_t mask = ty_mask(fi.ty);
                uint32_t bits = ty_bits(fi.ty);
                uint64_t imm = fi.imm & mask;
                bool a_c = (fi.a < MAX_VALS) && ((const_mask & (1ull << fi.a)) != 0ull);
                uint64_t c = 0ull;
                if (a_c && eval_int_bin(fi.ty, fi.subop, const_val[fi.a], imm, c)) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                    continue;
                }
                uint32_t sh = uint32_t(imm) & (bits - 1u);
                bool to_copy = false;
                if (fi.subop == 0u || fi.subop == 1u || fi.subop == 8u || fi.subop == 9u) {
                    to_copy = (imm == 0ull);
                } else if (fi.subop == 2u || fi.subop == 3u || fi.subop == 4u) {
                    to_copy = (imm == 1ull);
                } else if (fi.subop == 7u) {
                    to_copy = (imm == mask);
                } else if (fi.subop == 10u || fi.subop == 11u || fi.subop == 12u || fi.subop == 15u) {
                    to_copy = (sh == 0u);
                }

                if (to_copy) {
                    uint16_t src = fi.a;
                    fi.opcode = OP_COPY;
                    fi.subop = 0u;
                    fi.imm = 0ull;
                    fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                    if (src < MAX_VALS) alias[fi.dst] = uint8_t(src);
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                } else if ((fi.subop == 2u && imm == 0ull) ||
                           (fi.subop == 7u && imm == 0ull) ||
                           ((fi.subop == 5u || fi.subop == 6u) && imm == 1ull)) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = 0ull;
                    fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = 0ull;
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                } else if (fi.subop == 8u && imm == mask) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = mask;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = mask;
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                } else if (imm >= 2ull && ((imm & (imm - 1ull)) == 0ull)) {
                    uint32_t lo = uint32_t(imm);
                    uint32_t log2 = (lo != 0u) ? uint32_t(ctz(lo)) : (32u + uint32_t(ctz(uint32_t(imm >> 32u))));
                    if (log2 < bits) {
                        if (fi.subop == 2u) {
                            fi.subop = 10u;
                            fi.imm = uint64_t(log2);
                            st.insts_simplified += 1u;
                            st.changed = 1u;
                        } else if (fi.subop == 3u) {
                            fi.subop = 11u;
                            fi.imm = uint64_t(log2);
                            fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                            st.insts_simplified += 1u;
                            st.changed = 1u;
                        } else if (fi.subop == 5u) {
                            fi.subop = 7u;
                            fi.imm = imm - 1ull;
                            fi.flags &= ~INST_FLAG_SIDE_EFFECT;
                            st.insts_simplified += 1u;
                            st.changed = 1u;
                        }
                    }
                }
            } else if (opc == OP_INT_UN && ty_is_scalar_gpr(fi.ty)) {
                uint16_t src = fi.a;
                bool is_inv = (fi.subop == 0u || fi.subop == 1u || fi.subop == 3u || fi.subop == 4u);
                uint64_t c = 0ull;
                if (src < MAX_VALS && ((const_mask & (1ull << src)) != 0ull) &&
                    eval_int_un(fi.ty, fi.subop, const_val[src], c)) {
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                    continue;
                }
                if (is_inv && src < MAX_VALS && un_op[src] == fi.subop && un_src[src] != INVALID_BB) {
                    uint16_t orig = uint16_t(un_src[src]);
                    fi.opcode = OP_COPY;
                    fi.subop = 0u;
                    fi.a = orig;
                    alias[fi.dst] = uint8_t(orig);
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                } else if (src < MAX_VALS) {
                    un_op[fi.dst] = fi.subop;
                    un_src[fi.dst] = uint8_t(src);
                }
            } else if (opc == OP_ICMP && fi.a == fi.b && ty_is_scalar_gpr(fi.ty)) {
                uint64_t c = (fi.subop == 0u || fi.subop == 3u || fi.subop == 5u ||
                              fi.subop == 7u || fi.subop == 9u) ? 1ull : 0ull;
                uint8_t dst_ty = val_tys[val_base + uint32_t(fi.dst)];
                fi.opcode = OP_CONST;
                fi.subop = 0u;
                fi.ty = dst_ty;
                fi.a = INVALID_VAL;
                fi.b = INVALID_VAL;
                fi.imm = c;
                const_mask |= (1ull << fi.dst);
                const_val[fi.dst] = c;
                st.insts_simplified += 1u;
                st.changed = 1u;
            } else if (opc == OP_ICMP_IMM && ty_is_scalar_gpr(fi.ty)) {
                uint64_t c = 0ull;
                if (fi.a < MAX_VALS && ((const_mask & (1ull << fi.a)) != 0ull) &&
                    eval_icmp(fi.ty, fi.subop, const_val[fi.a], fi.imm, c)) {
                    uint8_t dst_ty = val_tys[val_base + uint32_t(fi.dst)];
                    fi.opcode = OP_CONST;
                    fi.subop = 0u;
                    fi.ty = dst_ty;
                    fi.a = INVALID_VAL;
                    fi.imm = c;
                    const_mask |= (1ull << fi.dst);
                    const_val[fi.dst] = c;
                    st.consts_folded += 1u;
                    st.changed = 1u;
                }
            } else if (opc == OP_SELECT) {
                if (fi.a < MAX_VALS && ((const_mask & (1ull << fi.a)) != 0ull)) {
                    uint16_t chosen = (const_val[fi.a] != 0ull) ? fi.b : fi.c;
                    if (chosen < MAX_VALS && ((const_mask & (1ull << chosen)) != 0ull) && ty_is_scalar_gpr(fi.ty)) {
                        uint64_t c = const_val[chosen] & ty_mask(fi.ty);
                        fi.opcode = OP_CONST;
                        fi.a = INVALID_VAL;
                        fi.b = INVALID_VAL;
                        fi.c = INVALID_VAL;
                        fi.imm = c;
                        const_mask |= (1ull << fi.dst);
                        const_val[fi.dst] = c;
                    } else {
                        fi.opcode = OP_COPY;
                        fi.a = chosen;
                        fi.b = INVALID_VAL;
                        fi.c = INVALID_VAL;
                        if (chosen < MAX_VALS) alias[fi.dst] = uint8_t(chosen);
                    }
                    st.consts_folded += 1u;
                    st.changed = 1u;
                } else if (fi.b == fi.c) {
                    uint16_t chosen = fi.b;
                    fi.opcode = OP_COPY;
                    fi.a = chosen;
                    fi.b = INVALID_VAL;
                    fi.c = INVALID_VAL;
                    if (chosen < MAX_VALS) alias[fi.dst] = uint8_t(chosen);
                    st.insts_simplified += 1u;
                    st.changed = 1u;
                }
            }
        }

        rewrite_term_uses(blocks[bb_base + b], alias);
    }

    stats[tid] = st;
}

inline void mark_uses_live(device const FlatInst& fi, thread uint64_t& live) {
    switch (fi.opcode) {
        case OP_COPY:
        case OP_INT_BIN_IMM:
        case OP_INT_UN:
        case OP_ICMP_IMM:
        case OP_ZEXT:
        case OP_SEXT:
        case OP_TRUNC:
        case OP_BITCAST:
        case OP_LOAD:
        case OP_SLOT_STORE:
            if (fi.a < MAX_VALS) live |= (1ull << fi.a);
            break;
        case OP_INT_BIN:
        case OP_ICMP:
        case OP_PTR_IDX:
        case OP_LOAD_IDX:
        case OP_STORE:
            if (fi.a < MAX_VALS) live |= (1ull << fi.a);
            if (fi.b < MAX_VALS) live |= (1ull << fi.b);
            break;
        case OP_SELECT:
        case OP_STORE_IDX:
            if (fi.a < MAX_VALS) live |= (1ull << fi.a);
            if (fi.b < MAX_VALS) live |= (1ull << fi.b);
            if (fi.c < MAX_VALS) live |= (1ull << fi.c);
            break;
        default:
            break;
    }
}

kernel void dce_liveness(
    device const FlatFnDesc* fns [[buffer(0)]],
    device const FlatBlock* blocks [[buffer(1)]],
    device FlatInst* insts [[buffer(2)]],
    device FlatPhi* phis [[buffer(3)]],
    device const uint8_t* val_tys [[buffer(4)]],
    device FlatOptStats* stats [[buffer(5)]],
    constant uint32_t& num_fns [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_fns) return;
    (void)val_tys;
    FlatFnDesc desc = fns[tid];
    uint32_t bb_base = desc.bb_off;
    uint32_t bb_len = desc.bb_len;

    uint64_t live = 0ull;
    FlatOptStats st = stats[tid];

    for (int bi = int(bb_len) - 1; bi >= 0; --bi) {
        uint b = uint(bi);
        device const FlatBlock& fb = blocks[bb_base + b];
        if (fb.reachable == 0u) continue;

        if (fb.term_kind == TERM_BR_IF || fb.term_kind == TERM_BR_ICMP_IMM) {
            if (fb.term_a < MAX_VALS) live |= (1ull << fb.term_a);
        } else if (fb.term_kind == TERM_BR_ICMP) {
            if (fb.term_a < MAX_VALS) live |= (1ull << fb.term_a);
            if (fb.term_b < MAX_VALS) live |= (1ull << fb.term_b);
        } else if (fb.term_kind == TERM_RET) {
            for (uint k = 0u; k < fb.ret_len; ++k) {
                uint16_t v = fb.ret_vals[k];
                if (v < MAX_VALS) live |= (1ull << v);
            }
        }

        uint32_t i0 = fb.inst_off;
        uint32_t i1 = i0 + fb.inst_len;
        for (int ii = int(i1) - 1; ii >= int(i0); --ii) {
            device FlatInst& fi = insts[uint(ii)];
            if ((fi.flags & INST_FLAG_DEAD) != 0u) continue;
            bool has_se = (fi.flags & INST_FLAG_SIDE_EFFECT) != 0u;
            bool dst_live = (fi.dst < MAX_VALS) && ((live & (1ull << fi.dst)) != 0ull);
            if (has_se || dst_live) {
                mark_uses_live(fi, live);
            } else {
                fi.flags |= INST_FLAG_DEAD;
                st.insts_killed += 1u;
                st.changed = 1u;
            }
        }

        uint32_t p0 = fb.phi_off;
        uint32_t p1 = p0 + fb.phi_len;
        for (uint32_t pi = p0; pi < p1; ++pi) {
            device FlatPhi& fp = phis[pi];
            if ((fp.flags & PHI_FLAG_DEAD) != 0u) continue;
            bool dst_live = (fp.dst < MAX_VALS) && ((live & (1ull << fp.dst)) != 0ull);
            if (!dst_live) {
                fp.flags |= PHI_FLAG_DEAD;
                st.insts_killed += 1u;
                st.changed = 1u;
            } else if ((fp.flags & PHI_FLAG_FOLDED_CONST) == 0u) {
                for (uint k = 0u; k < fp.n_args; ++k) {
                    uint8_t pred = fp.pred_bb[k];
                    if (pred < bb_len) {
                        device const FlatBlock& pfb = blocks[bb_base + pred];
                        bool edge_live = (pfb.reachable != 0u) &&
                            ((pfb.term_kind == TERM_JUMP && pfb.succ0 == b) ||
                             ((pfb.term_kind == TERM_BR_IF || pfb.term_kind == TERM_BR_ICMP ||
                               pfb.term_kind == TERM_BR_ICMP_IMM) &&
                              (pfb.succ0 == b || pfb.succ1 == b)));
                        if (edge_live) {
                            uint16_t v = fp.arg_val[k];
                            if (v < MAX_VALS) live |= (1ull << v);
                        }
                    }
                }
            }
        }
    }

    stats[tid] = st;
}
"#;

const GPU_BATCH_CODEGEN_METAL: &str = r#"
// ============================================================================
// P1-3 Phase 3: Metal GPU Direct ARM64 Machine-Code Generator (1..=32-Block Leaf Functions)
// ============================================================================

constant uint MAX_CODEGEN_WORDS = 512u;
constant uint32_t CODEGEN_STATUS_OK = 0u;
constant uint32_t CODEGEN_STATUS_INELIGIBLE = 1u;
constant uint32_t CODEGEN_STATUS_SPILL = 2u;
constant uint32_t CODEGEN_STATUS_OVERFLOW = 3u;

constant uint8_t OP_PARAM = 2u;
constant uint8_t ALLOC_GPRS = 14u;
constant uint32_t ALLOC_CALLER_MASK = 0x00003FFFu;
constant uint32_t ALLOC_CALLEE_MASK = 0x01F80000u;
constant uint32_t ALLOC_ALL_MASK = 0x01F83FFFu;
constant uint8_t MAX_PHYS_GPR = 25u;
constant uint32_t CG_CLOBBER_GPR_MASK = 0x0007FFFFu;
constant uint32_t CG_SAVED_PAIR_SHIFT = 24u;
constant uint32_t CG_HAS_TAIL_CALL_BIT = 1u << 27u;
constant uint8_t FIXUP_B26 = 0u;
constant uint8_t FIXUP_B19 = 1u;
constant uint8_t FIXUP_B14 = 2u;
constant uint32_t TMP0 = 14u;
constant uint32_t TMP1 = 15u;
constant uint32_t TMP2 = 16u;

struct alignas(16) FlatCodegenDesc {
    uint32_t word_off;
    uint32_t word_len;
    uint32_t clobber_mask;
    uint32_t status;
};

struct A64Emit {
    device uint32_t* out;
    uint32_t len;
    uint32_t clobber_mask;
    bool overflow;
};

inline FlatInst cg_load_inst(device const FlatInst* insts, uint32_t idx) {
    device const uint4* raw = reinterpret_cast<device const uint4*>(insts + idx);
    uint4 lo = raw[0];
    uint4 hi = raw[1];
    FlatInst fi;
    fi.imm = uint64_t(lo.x) | (uint64_t(lo.y) << 32u);
    fi.aux = uint64_t(lo.z) | (uint64_t(lo.w) << 32u);
    fi.flags = hi.x;
    fi.dst = uint16_t(hi.y & 0xFFFFu);
    fi.a = uint16_t(hi.y >> 16u);
    fi.b = uint16_t(hi.z & 0xFFFFu);
    fi.c = uint16_t(hi.z >> 16u);
    fi.opcode = uint8_t(hi.w & 0xFFu);
    fi.subop = uint8_t((hi.w >> 8u) & 0xFFu);
    fi.ty = uint8_t((hi.w >> 16u) & 0xFFu);
    fi.src_ty = uint8_t(hi.w >> 24u);
    return fi;
}

inline void cg_push(thread A64Emit& em, uint32_t word) {
    if (em.len < MAX_CODEGEN_WORDS) {
        em.out[em.len] = word;
        em.len += 1u;
    } else {
        em.overflow = true;
    }
}

inline void cg_mark(thread A64Emit& em, uint32_t rd) {
    if (rd < 19u) em.clobber_mask |= (1u << rd);
}

inline void cg_mov_reg(thread A64Emit& em, bool is64, uint32_t rd, uint32_t rm) {
    if (is64 && rd == rm) return;
    uint32_t sf = is64 ? 1u : 0u;
    cg_push(em, (sf << 31u) | 0x2A0003E0u | (rm << 16u) | rd);
    cg_mark(em, rd);
}

inline void cg_uxtb(thread A64Emit& em, uint32_t rd, uint32_t rn) {
    cg_push(em, 0x53001C00u | (rn << 5u) | rd);
    cg_mark(em, rd);
}

inline void cg_uxth(thread A64Emit& em, uint32_t rd, uint32_t rn) {
    cg_push(em, 0x53003C00u | (rn << 5u) | rd);
    cg_mark(em, rd);
}

inline void cg_sxtb(thread A64Emit& em, bool is64, uint32_t rd, uint32_t rn) {
    uint32_t base = is64 ? 0x93401C00u : 0x13001C00u;
    cg_push(em, base | (rn << 5u) | rd);
    cg_mark(em, rd);
}

inline void cg_sxth(thread A64Emit& em, bool is64, uint32_t rd, uint32_t rn) {
    uint32_t base = is64 ? 0x93403C00u : 0x13003C00u;
    cg_push(em, base | (rn << 5u) | rd);
    cg_mark(em, rd);
}

inline void cg_sxtw(thread A64Emit& em, uint32_t rd, uint32_t rn) {
    cg_push(em, 0x93407C00u | (rn << 5u) | rd);
    cg_mark(em, rd);
}

inline void cg_mov_imm(thread A64Emit& em, uint32_t rd, bool is64, uint64_t val) {
    uint32_t sf = is64 ? 1u : 0u;
    uint64_t v = is64 ? val : (val & 0xFFFFFFFFull);
    if (v == 0ull) {
        cg_push(em, 0x52800000u | rd);
        cg_mark(em, rd);
        return;
    }
    uint32_t chunks = is64 ? 4u : 2u;
    uint32_t nz = 0u;
    uint32_t nf = 0u;
    for (uint32_t hw = 0u; hw < chunks; ++hw) {
        uint32_t p = uint32_t((v >> (hw * 16u)) & 0xFFFFull);
        if (p != 0u) nz += 1u;
        if (p != 0xFFFFu) nf += 1u;
    }
    if (nf == 0u) {
        cg_push(em, (sf << 31u) | 0x12800000u | rd);
        cg_mark(em, rd);
        return;
    }
    if (nf < nz) {
        bool first = true;
        for (uint32_t hw = 0u; hw < chunks; ++hw) {
            uint32_t p = uint32_t((v >> (hw * 16u)) & 0xFFFFull);
            if (p != 0xFFFFu) {
                if (first) {
                    uint32_t inv = (~p) & 0xFFFFu;
                    cg_push(em, (sf << 31u) | 0x12800000u | (hw << 21u) | (inv << 5u) | rd);
                    first = false;
                } else {
                    cg_push(em, (sf << 31u) | 0x72800000u | (hw << 21u) | (p << 5u) | rd);
                }
            }
        }
    } else {
        bool first = true;
        for (uint32_t hw = 0u; hw < chunks; ++hw) {
            uint32_t p = uint32_t((v >> (hw * 16u)) & 0xFFFFull);
            if (p != 0u) {
                uint32_t opc = first ? 0x52800000u : 0x72800000u;
                cg_push(em, (sf << 31u) | opc | (hw << 21u) | (p << 5u) | rd);
                first = false;
            }
        }
    }
    cg_mark(em, rd);
}

inline void cg_ext_for_abi(thread A64Emit& em, uint8_t ty, bool is_sext, uint32_t rd, uint32_t rs) {
    if (ty == 0u) {
        if (is_sext) cg_sxtb(em, false, rd, rs);
        else cg_uxtb(em, rd, rs);
    } else if (ty == 1u) {
        if (is_sext) cg_sxth(em, false, rd, rs);
        else cg_uxth(em, rd, rs);
    } else if (ty == 2u) {
        cg_mov_reg(em, false, rd, rs);
    } else {
        cg_mov_reg(em, true, rd, rs);
    }
}

inline void cg_emit_prologue(thread A64Emit& em, uint32_t local_bytes, uint8_t saved_pair_mask) {
    if (saved_pair_mask == 0u) {
        if (local_bytes > 0u) {
            cg_push(em, 0xD10003FFu | (local_bytes << 10u));
        }
        return;
    }
    uint32_t n_pairs = popcount(uint32_t(saved_pair_mask & 0x7u));
    uint32_t total_frame = local_bytes + n_pairs * 16u;
    cg_push(em, 0xA9BF7BFDu);
    cg_push(em, 0x910003FDu);
    cg_push(em, 0xD10003FFu | (total_frame << 10u));
    int32_t neg_off = 16;
    for (uint32_t p = 0u; p < 3u; ++p) {
        if ((saved_pair_mask & uint8_t(1u << p)) != 0u) {
            uint32_t r_lo = 19u + p * 2u;
            uint32_t r_hi = r_lo + 1u;
            uint32_t imm7 = uint32_t((-neg_off) >> 3) & 0x7Fu;
            cg_push(em, 0xA9000000u | (imm7 << 15u) | (r_lo << 10u) | (29u << 5u) | r_hi);
            neg_off += 16;
        }
    }
}

inline void cg_emit_epilogue(thread A64Emit& em, uint32_t local_bytes, uint8_t saved_pair_mask) {
    if (saved_pair_mask == 0u) {
        if (local_bytes > 0u) {
            cg_push(em, 0x910003FFu | (local_bytes << 10u));
        }
        return;
    }
    int32_t neg_off = 16;
    for (uint32_t p = 0u; p < 3u; ++p) {
        if ((saved_pair_mask & uint8_t(1u << p)) != 0u) {
            uint32_t r_lo = 19u + p * 2u;
            uint32_t r_hi = r_lo + 1u;
            uint32_t imm7 = uint32_t((-neg_off) >> 3) & 0x7Fu;
            cg_push(em, 0xA9400000u | (imm7 << 15u) | (r_lo << 10u) | (29u << 5u) | r_hi);
            neg_off += 16;
        }
    }
    cg_push(em, 0x910003BFu);
    cg_push(em, 0xA8C17BFDu);
}

inline void cg_emit_parallel_moves(
    thread A64Emit& em,
    uint n,
    thread uint32_t* src,
    thread uint32_t* dst
) {
    bool done[MAX_EDGE_PHIS];
    for (uint k = 0u; k < n; ++k) done[k] = false;
    uint rem = n;
    for (uint iter = 0u; iter < (2u * MAX_EDGE_PHIS); ++iter) {
        if (rem == 0u) break;
        bool progressed = false;
        for (uint k = 0u; k < n; ++k) {
            if (done[k]) continue;
            bool blocked = false;
            for (uint j = 0u; j < n; ++j) {
                if (!done[j] && j != k && src[j] == dst[k]) {
                    blocked = true;
                    break;
                }
            }
            if (!blocked) {
                cg_mov_reg(em, true, dst[k], src[k]);
                done[k] = true;
                rem -= 1u;
                progressed = true;
            }
        }
        if (!progressed) {
            for (uint k = 0u; k < n; ++k) {
                if (!done[k]) {
                    uint32_t saved = src[k];
                    cg_mov_reg(em, true, TMP0, saved);
                    for (uint j = 0u; j < n; ++j) {
                        if (!done[j] && src[j] == saved) src[j] = TMP0;
                    }
                    break;
                }
            }
        }
    }
}

inline void cg_patch_branch(thread A64Emit& em, uint32_t pos, uint8_t kind, int32_t delta) {
    if (pos >= MAX_CODEGEN_WORDS) return;
    if (kind == FIXUP_B26) {
        em.out[pos] |= uint32_t(delta) & 0x03FFFFFFu;
    } else if (kind == FIXUP_B19) {
        em.out[pos] |= (uint32_t(delta) & 0x7FFFFu) << 5u;
    } else {
        em.out[pos] |= (uint32_t(delta) & 0x3FFFu) << 5u;
    }
}

inline void cg_emit_sp_offset(thread A64Emit& em, uint32_t rd, int32_t off) {
    if (off >= 0 && off <= 4095) {
        cg_push(em, 0x910003E0u | (uint32_t(off) << 10u) | rd);
    } else if (off >= -4095 && off < 0) {
        cg_push(em, 0xD10003E0u | (uint32_t(-off) << 10u) | rd);
    } else {
        cg_mov_imm(em, TMP0, true, uint64_t(int64_t(off)));
        cg_push(em, 0x8B2063E0u | (TMP0 << 16u) | rd);
    }
    cg_mark(em, rd);
}

inline void cg_emit_slot_mem(thread A64Emit& em, bool is_store, uint8_t ty, uint32_t rt, int32_t off) {
    uint32_t shift = (ty == 0u) ? 0u : ((ty == 1u) ? 1u : ((ty == 2u) ? 2u : 3u));
    uint32_t sz_bits = shift << 30u;
    int32_t align_mask = (1 << shift) - 1;
    if (off >= 0 && (off & align_mask) == 0 && (uint32_t(off) >> shift) <= 4095u) {
        uint32_t opc = is_store ? 0x39000000u : 0x39400000u;
        uint32_t imm12 = uint32_t(off) >> shift;
        cg_push(em, sz_bits | opc | (imm12 << 10u) | (31u << 5u) | rt);
    } else if (off >= -256 && off <= 255) {
        uint32_t opc = is_store ? 0x38000000u : 0x38400000u;
        uint32_t imm9 = uint32_t(off) & 0x1FFu;
        cg_push(em, sz_bits | opc | (imm9 << 12u) | (31u << 5u) | rt);
    } else {
        cg_emit_sp_offset(em, TMP1, off);
        uint32_t opc = is_store ? 0x39000000u : 0x39400000u;
        cg_push(em, sz_bits | opc | (TMP1 << 5u) | rt);
    }
    if (!is_store) cg_mark(em, rt);
}

inline void cg_emit_int_ovf(
    thread A64Emit& em,
    uint8_t ty,
    uint8_t op,
    uint32_t dv,
    uint32_t dovf,
    bool val_used,
    bool ovf_used,
    uint32_t a,
    uint32_t b
) {
    if ((ty == 2u || ty == 3u) && op <= 3u) {
        bool is64 = (ty == 3u);
        uint32_t sf = is64 ? 1u : 0u;
        uint32_t base = (op >= 2u) ? 0x6B000000u : 0x2B000000u;
        cg_push(em, (sf << 31u) | base | (b << 16u) | (a << 5u) | TMP2);
        cg_mark(em, TMP2);
        uint32_t cond = (op == 0u) ? 2u : ((op == 2u) ? 3u : 6u);
        if (ovf_used) {
            cg_push(em, 0x1A9F07E0u | ((cond ^ 1u) << 12u) | dovf);
            cg_mark(em, dovf);
        }
        if (val_used) cg_mov_reg(em, is64, dv, TMP2);
    } else if (ty <= 1u) {
        bool is_signed = ((op & 1u) != 0u);
        if (ty == 0u) {
            if (is_signed) {
                cg_sxtb(em, false, TMP0, a);
                cg_sxtb(em, false, TMP1, b);
            } else {
                cg_uxtb(em, TMP0, a);
                cg_uxtb(em, TMP1, b);
            }
        } else {
            if (is_signed) {
                cg_sxth(em, false, TMP0, a);
                cg_sxth(em, false, TMP1, b);
            } else {
                cg_uxth(em, TMP0, a);
                cg_uxth(em, TMP1, b);
            }
        }
        uint32_t alu = (op <= 1u) ? 0x0B000000u : ((op <= 3u) ? 0x4B000000u : 0x1B007C00u);
        cg_push(em, alu | (TMP1 << 16u) | (TMP0 << 5u) | TMP2);
        cg_mark(em, TMP2);
        if (ty == 0u) {
            if (is_signed) cg_sxtb(em, false, TMP0, TMP2);
            else cg_uxtb(em, TMP0, TMP2);
        } else {
            if (is_signed) cg_sxth(em, false, TMP0, TMP2);
            else cg_uxth(em, TMP0, TMP2);
        }
        cg_push(em, 0x6B00001Fu | (TMP0 << 16u) | (TMP2 << 5u));
        if (ovf_used) {
            cg_push(em, 0x1A9F07E0u | dovf);
            cg_mark(em, dovf);
        }
        if (val_used) cg_mov_reg(em, false, dv, TMP0);
    } else if (ty == 2u) {
        bool is_signed = (op == 5u);
        uint32_t base = is_signed ? 0x9B207C00u : 0x9BA07C00u;
        cg_push(em, base | (b << 16u) | (a << 5u) | TMP2);
        cg_mark(em, TMP2);
        if (is_signed) {
            cg_sxtw(em, TMP0, TMP2);
            cg_push(em, 0xEB00001Fu | (TMP0 << 16u) | (TMP2 << 5u));
        } else {
            cg_push(em, 0xD360FC00u | (TMP2 << 5u) | TMP0);
            cg_mark(em, TMP0);
            cg_push(em, 0xF100001Fu | (TMP0 << 5u));
        }
        if (ovf_used) {
            cg_push(em, 0x1A9F07E0u | dovf);
            cg_mark(em, dovf);
        }
        if (val_used) cg_mov_reg(em, false, dv, TMP2);
    } else {
        bool is_signed = (op == 5u);
        cg_push(em, 0x9B007C00u | (b << 16u) | (a << 5u) | TMP2);
        cg_mark(em, TMP2);
        uint32_t hi_op = is_signed ? 0x9B407C00u : 0x9BC07C00u;
        cg_push(em, hi_op | (b << 16u) | (a << 5u) | TMP0);
        cg_mark(em, TMP0);
        if (is_signed) {
            cg_push(em, 0xEB80FC1Fu | (TMP2 << 16u) | (TMP0 << 5u));
        } else {
            cg_push(em, 0xF100001Fu | (TMP0 << 5u));
        }
        if (ovf_used) {
            cg_push(em, 0x1A9F07E0u | dovf);
            cg_mark(em, dovf);
        }
        if (val_used) cg_mov_reg(em, true, dv, TMP2);
    }
}

inline void cg_emit_mem_imm(thread A64Emit& em, bool is_store, uint8_t ty, uint32_t rt, uint32_t rn, int32_t off) {
    uint32_t shift = (ty == 0u) ? 0u : ((ty == 1u) ? 1u : ((ty == 2u) ? 2u : 3u));
    uint32_t sz_bits = shift << 30u;
    int32_t align_mask = (1 << shift) - 1;
    if (off >= 0 && (off & align_mask) == 0 && (uint32_t(off) >> shift) <= 4095u) {
        uint32_t opc = is_store ? 0x39000000u : 0x39400000u;
        uint32_t imm12 = uint32_t(off) >> shift;
        cg_push(em, sz_bits | opc | (imm12 << 10u) | (rn << 5u) | rt);
    } else if (off >= -256 && off <= 255) {
        uint32_t opc = is_store ? 0x38000000u : 0x38400000u;
        uint32_t imm9 = uint32_t(off) & 0x1FFu;
        cg_push(em, sz_bits | opc | (imm9 << 12u) | (rn << 5u) | rt);
    } else {
        cg_mov_imm(em, TMP0, true, uint64_t(int64_t(off)));
        cg_push(em, 0x8B000000u | (TMP0 << 16u) | (rn << 5u) | TMP0);
        cg_mark(em, TMP0);
        uint32_t opc = is_store ? 0x39000000u : 0x39400000u;
        cg_push(em, sz_bits | opc | (TMP0 << 5u) | rt);
    }
    if (!is_store) cg_mark(em, rt);
}

inline void cg_emit_icmp_cmp(thread A64Emit& em, uint8_t ty, uint8_t op, uint32_t ra, uint32_t rb) {
    bool is64 = (ty == 3u || ty == 7u);
    uint32_t sf = is64 ? 1u : 0u;
    bool is_signed = (op >= 6u);
    uint32_t ea = ra;
    uint32_t eb = rb;
    if (ty == 0u) {
        if (is_signed) {
            cg_sxtb(em, false, TMP0, ra);
            cg_sxtb(em, false, TMP1, rb);
        } else {
            cg_uxtb(em, TMP0, ra);
            cg_uxtb(em, TMP1, rb);
        }
        ea = TMP0;
        eb = TMP1;
    } else if (ty == 1u) {
        if (is_signed) {
            cg_sxth(em, false, TMP0, ra);
            cg_sxth(em, false, TMP1, rb);
        } else {
            cg_uxth(em, TMP0, ra);
            cg_uxth(em, TMP1, rb);
        }
        ea = TMP0;
        eb = TMP1;
    }
    cg_push(em, (sf << 31u) | 0x6B00001Fu | (eb << 16u) | (ea << 5u));
}

inline void cg_emit_icmp_imm_cmp(thread A64Emit& em, uint8_t ty, uint8_t op, uint32_t ra, uint64_t raw_imm) {
    bool is64 = (ty == 3u || ty == 7u);
    uint32_t sf = is64 ? 1u : 0u;
    bool is_signed = (op >= 6u);
    uint64_t imm = raw_imm & ty_mask(ty);
    if (ty == 0u || ty == 1u) {
        if (is_signed) {
            if (ty == 0u) cg_sxtb(em, false, TMP0, ra);
            else cg_sxth(em, false, TMP0, ra);
            uint64_t simm = uint64_t(sext_i64(ty, imm)) & 0xFFFFFFFFull;
            cg_mov_imm(em, TMP1, false, simm);
            cg_push(em, 0x6B00001Fu | (TMP1 << 16u) | (TMP0 << 5u));
        } else {
            if (ty == 0u) cg_uxtb(em, TMP0, ra);
            else cg_uxth(em, TMP0, ra);
            if (imm <= 4095ull) {
                cg_push(em, 0x7100001Fu | (uint32_t(imm) << 10u) | (TMP0 << 5u));
            } else {
                cg_mov_imm(em, TMP1, false, imm);
                cg_push(em, 0x6B00001Fu | (TMP1 << 16u) | (TMP0 << 5u));
            }
        }
    } else if (imm <= 4095ull) {
        cg_push(em, (sf << 31u) | 0x7100001Fu | (uint32_t(imm) << 10u) | (ra << 5u));
    } else {
        cg_mov_imm(em, TMP1, is64, imm);
        cg_push(em, (sf << 31u) | 0x6B00001Fu | (TMP1 << 16u) | (ra << 5u));
    }
}

inline uint32_t cg_icmp_to_cond(uint8_t op) {
    switch (op) {
        case 0u: return 0u;
        case 1u: return 1u;
        case 2u: return 3u;
        case 3u: return 9u;
        case 4u: return 8u;
        case 5u: return 2u;
        case 6u: return 11u;
        case 7u: return 13u;
        case 8u: return 12u;
        default: return 10u;
    }
}

inline uint8_t cg_alloc_reg(thread uint32_t& free_mask, uint8_t pref, thread uint8_t& saved_pair_mask) {
    if (pref < ALLOC_GPRS && ((free_mask & (1u << pref)) != 0u)) {
        free_mask &= ~(1u << pref);
        return pref;
    }
    uint32_t caller_free = free_mask & ALLOC_CALLER_MASK;
    if (caller_free != 0u) {
        uint8_t r = uint8_t(ctz(caller_free));
        free_mask &= ~(1u << r);
        return r;
    }
    uint32_t callee_free = free_mask & ALLOC_CALLEE_MASK;
    if (callee_free == 0u) return INVALID_BB;
    uint8_t r = uint8_t(ctz(callee_free));
    free_mask &= ~(1u << r);
    saved_pair_mask |= uint8_t(1u << ((r - 19u) >> 1u));
    return r;
}

inline int cg_collect_edge_phis(
    uint8_t b,
    uint8_t succ,
    uint32_t bb_base,
    uint32_t val_len,
    device const FlatBlock* blocks,
    device const FlatPhi* phis,
    thread const uint16_t* last_use,
    thread const uint8_t* val_reg,
    thread uint32_t* p_src,
    thread uint32_t* p_dst
) {
    device const FlatBlock& sfb = blocks[bb_base + succ];
    uint32_t sp0 = sfb.phi_off;
    uint32_t sp1 = sp0 + sfb.phi_len;
    uint n = 0u;
    for (uint32_t pi = sp0; pi < sp1; ++pi) {
        device const FlatPhi& fp = phis[pi];
        if ((fp.flags & (PHI_FLAG_DEAD | PHI_FLAG_FOLDED_CONST)) != 0u) continue;
        if (fp.dst >= val_len || last_use[fp.dst] == INVALID_POS) continue;
        uint16_t arg = INVALID_VAL;
        for (uint k = 0u; k < fp.n_args; ++k) {
            if (fp.pred_bb[k] == b) {
                arg = fp.arg_val[k];
                break;
            }
        }
        if (arg >= val_len || val_reg[arg] >= MAX_PHYS_GPR || val_reg[fp.dst] >= MAX_PHYS_GPR) {
            return -1;
        }
        uint32_t sr = uint32_t(val_reg[arg]);
        uint32_t dr = uint32_t(val_reg[fp.dst]);
        if (sr != dr) {
            if (n >= MAX_EDGE_PHIS) return -1;
            p_src[n] = sr;
            p_dst[n] = dr;
            n += 1u;
        }
    }
    return int(n);
}

inline void cg_emit_int_bin(
    thread A64Emit& em,
    uint8_t ty,
    uint8_t op,
    uint32_t rd,
    uint32_t ra,
    uint32_t rb,
    bool is_imm,
    uint64_t raw_imm
) {
    bool is64 = (ty == 3u || ty == 7u);
    uint32_t sf = is64 ? 1u : 0u;
    uint64_t mask = ty_mask(ty);
    uint64_t imm = raw_imm & mask;

    if (is_imm) {
        if ((op == 0u || op == 1u) && imm <= 4095ull) {
            uint32_t base = (op == 1u) ? 0x51000000u : 0x11000000u;
            cg_push(em, (sf << 31u) | base | (uint32_t(imm) << 10u) | (ra << 5u) | rd);
            cg_mark(em, rd);
            return;
        }
        if ((ty == 2u || ty == 3u || ty == 7u) && (op == 10u || op == 11u || op == 12u || op == 15u)) {
            uint32_t w = is64 ? 64u : 32u;
            uint32_t s = uint32_t(imm) & (w - 1u);
            if (s == 0u) {
                cg_mov_reg(em, is64, rd, ra);
            } else if (op == 10u) {
                uint32_t immr = (w - s) & 63u;
                uint32_t imms = (w - 1u - s) & 63u;
                cg_push(em, (sf << 31u) | 0x53000000u | (sf << 22u) | (immr << 16u) | (imms << 10u) | (ra << 5u) | rd);
                cg_mark(em, rd);
            } else if (op == 11u) {
                cg_push(em, (sf << 31u) | 0x53000000u | (sf << 22u) | (s << 16u) | ((w - 1u) << 10u) | (ra << 5u) | rd);
                cg_mark(em, rd);
            } else if (op == 12u) {
                cg_push(em, (sf << 31u) | 0x13000000u | (sf << 22u) | (s << 16u) | ((w - 1u) << 10u) | (ra << 5u) | rd);
                cg_mark(em, rd);
            } else {
                cg_push(em, (sf << 31u) | 0x13800000u | (sf << 22u) | (ra << 16u) | (s << 10u) | (ra << 5u) | rd);
                cg_mark(em, rd);
            }
            return;
        }
    }

    uint32_t rhs = rb;
    if (is_imm) {
        cg_mov_imm(em, TMP1, is64, imm);
        rhs = TMP1;
    }

    switch (op) {
        case 0u:
            cg_push(em, (sf << 31u) | 0x0B000000u | (rhs << 16u) | (ra << 5u) | rd);
            cg_mark(em, rd);
            break;
        case 1u:
            cg_push(em, (sf << 31u) | 0x4B000000u | (rhs << 16u) | (ra << 5u) | rd);
            cg_mark(em, rd);
            break;
        case 2u:
            cg_push(em, (sf << 31u) | 0x1B007C00u | (rhs << 16u) | (ra << 5u) | rd);
            cg_mark(em, rd);
            break;
        case 3u:
        case 5u: {
            uint32_t ea = ra;
            uint32_t eb = rhs;
            if (ty == 0u) {
                cg_uxtb(em, TMP0, ra);
                cg_uxtb(em, TMP1, rhs);
                ea = TMP0;
                eb = TMP1;
            } else if (ty == 1u) {
                cg_uxth(em, TMP0, ra);
                cg_uxth(em, TMP1, rhs);
                ea = TMP0;
                eb = TMP1;
            }
            if (op == 3u) {
                cg_push(em, (sf << 31u) | 0x1AC00800u | (eb << 16u) | (ea << 5u) | rd);
                cg_mark(em, rd);
            } else {
                cg_push(em, (sf << 31u) | 0x1AC00800u | (eb << 16u) | (ea << 5u) | TMP2);
                cg_mark(em, TMP2);
                cg_push(em, (sf << 31u) | 0x1B008000u | (eb << 16u) | (ea << 10u) | (TMP2 << 5u) | rd);
                cg_mark(em, rd);
            }
            break;
        }
        case 4u:
        case 6u: {
            uint32_t ea = ra;
            uint32_t eb = rhs;
            if (ty == 0u) {
                cg_sxtb(em, false, TMP0, ra);
                cg_sxtb(em, false, TMP1, rhs);
                ea = TMP0;
                eb = TMP1;
            } else if (ty == 1u) {
                cg_sxth(em, false, TMP0, ra);
                cg_sxth(em, false, TMP1, rhs);
                ea = TMP0;
                eb = TMP1;
            }
            if (op == 4u) {
                cg_push(em, (sf << 31u) | 0x1AC00C00u | (eb << 16u) | (ea << 5u) | rd);
                cg_mark(em, rd);
            } else {
                cg_push(em, (sf << 31u) | 0x1AC00C00u | (eb << 16u) | (ea << 5u) | TMP2);
                cg_mark(em, TMP2);
                cg_push(em, (sf << 31u) | 0x1B008000u | (eb << 16u) | (ea << 10u) | (TMP2 << 5u) | rd);
                cg_mark(em, rd);
            }
            break;
        }
        case 7u:
            cg_push(em, (sf << 31u) | 0x0A000000u | (rhs << 16u) | (ra << 5u) | rd);
            cg_mark(em, rd);
            break;
        case 8u:
            cg_push(em, (sf << 31u) | 0x2A000000u | (rhs << 16u) | (ra << 5u) | rd);
            cg_mark(em, rd);
            break;
        case 9u:
            cg_push(em, (sf << 31u) | 0x4A000000u | (rhs << 16u) | (ra << 5u) | rd);
            cg_mark(em, rd);
            break;
        case 10u:
            if (ty == 0u || ty == 1u) {
                uint32_t imms = (ty == 0u) ? 2u : 3u;
                cg_push(em, 0x12000000u | (imms << 10u) | (rhs << 5u) | TMP1);
                cg_mark(em, TMP1);
                cg_push(em, 0x1AC02000u | (TMP1 << 16u) | (ra << 5u) | rd);
                cg_mark(em, rd);
            } else {
                cg_push(em, (sf << 31u) | 0x1AC02000u | (rhs << 16u) | (ra << 5u) | rd);
                cg_mark(em, rd);
            }
            break;
        case 11u:
            if (ty == 0u || ty == 1u) {
                if (ty == 0u) cg_uxtb(em, TMP0, ra);
                else cg_uxth(em, TMP0, ra);
                uint32_t imms = (ty == 0u) ? 2u : 3u;
                cg_push(em, 0x12000000u | (imms << 10u) | (rhs << 5u) | TMP1);
                cg_mark(em, TMP1);
                cg_push(em, 0x1AC02400u | (TMP1 << 16u) | (TMP0 << 5u) | rd);
                cg_mark(em, rd);
            } else {
                cg_push(em, (sf << 31u) | 0x1AC02400u | (rhs << 16u) | (ra << 5u) | rd);
                cg_mark(em, rd);
            }
            break;
        case 12u:
            if (ty == 0u || ty == 1u) {
                if (ty == 0u) cg_sxtb(em, false, TMP0, ra);
                else cg_sxth(em, false, TMP0, ra);
                uint32_t imms = (ty == 0u) ? 2u : 3u;
                cg_push(em, 0x12000000u | (imms << 10u) | (rhs << 5u) | TMP1);
                cg_mark(em, TMP1);
                cg_push(em, 0x1AC02800u | (TMP1 << 16u) | (TMP0 << 5u) | rd);
                cg_mark(em, rd);
            } else {
                cg_push(em, (sf << 31u) | 0x1AC02800u | (rhs << 16u) | (ra << 5u) | rd);
                cg_mark(em, rd);
            }
            break;
        case 13u:
            if (is64) {
                cg_push(em, 0x9BC07C00u | (rhs << 16u) | (ra << 5u) | rd);
                cg_mark(em, rd);
            } else {
                cg_push(em, 0x9BA07C00u | (rhs << 16u) | (ra << 5u) | TMP2);
                cg_mark(em, TMP2);
                cg_push(em, 0xD360FC00u | (TMP2 << 5u) | rd);
                cg_mark(em, rd);
            }
            break;
        case 14u:
            if (is64) {
                cg_push(em, 0x9B407C00u | (rhs << 16u) | (ra << 5u) | rd);
                cg_mark(em, rd);
            } else {
                cg_push(em, 0x9B207C00u | (rhs << 16u) | (ra << 5u) | TMP2);
                cg_mark(em, TMP2);
                cg_push(em, 0xD360FC00u | (TMP2 << 5u) | rd);
                cg_mark(em, rd);
            }
            break;
        default:
            if (ty == 0u) {
                cg_uxtb(em, TMP0, ra);
                cg_push(em, 0x2A000000u | (TMP0 << 16u) | (8u << 10u) | (TMP0 << 5u) | TMP0);
                cg_push(em, 0x2A000000u | (TMP0 << 16u) | (16u << 10u) | (TMP0 << 5u) | TMP0);
                cg_push(em, 0x12000800u | (rhs << 5u) | TMP1);
                cg_mark(em, TMP1);
                cg_push(em, 0x1AC02C00u | (TMP1 << 16u) | (TMP0 << 5u) | rd);
                cg_mark(em, rd);
            } else if (ty == 1u) {
                cg_uxth(em, TMP0, ra);
                cg_push(em, 0x2A000000u | (TMP0 << 16u) | (16u << 10u) | (TMP0 << 5u) | TMP0);
                cg_push(em, 0x12000C00u | (rhs << 5u) | TMP1);
                cg_mark(em, TMP1);
                cg_push(em, 0x1AC02C00u | (TMP1 << 16u) | (TMP0 << 5u) | rd);
                cg_mark(em, rd);
            } else {
                cg_push(em, (sf << 31u) | 0x1AC02C00u | (rhs << 16u) | (ra << 5u) | rd);
                cg_mark(em, rd);
            }
            break;
    }
}

inline void cg_compile_one_fn(
    uint tid,
    device const FlatFnDesc* fns,
    device const FlatBlock* blocks,
    device const FlatInst* insts,
    device const FlatPhi* phis,
    device const uint8_t* val_tys,
    device FlatCodegenDesc* cg_descs,
    device uint32_t* cg_words
) {
    FlatFnDesc desc = fns[tid];
    uint32_t word_off = tid * MAX_CODEGEN_WORDS;
    uint32_t bb_len = desc.bb_len;
    uint32_t val_len = desc.val_len;
    if (bb_len == 0u || bb_len > MAX_CG_BLOCKS || val_len > MAX_CG_VALS) {
        cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
        return;
    }
    uint32_t bb_base = desc.bb_off;
    uint32_t val_base = desc.val_off;
    uint8_t fb0_flags = blocks[bb_base].flags;
    uint32_t frame_bytes = uint32_t(blocks[bb_base].loop_depth);
    if (frame_bytes > MAX_CG_FRAME_BYTES || (frame_bytes & 15u) != 0u) {
        cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
        return;
    }

    // Phase A: Linear positions, iterative CFG reachability, and backedge loop spans.
    uint16_t bb_phi_pos[MAX_CG_BLOCKS];
    uint16_t bb_inst_pos[MAX_CG_BLOCKS];
    uint16_t bb_term_pos[MAX_CG_BLOCKS];
    uint16_t loop_end[MAX_CG_BLOCKS];
    uint32_t cur_pos = 0u;
    for (uint b = 0u; b < bb_len; ++b) {
        device const FlatBlock& fb = blocks[bb_base + b];
        bb_phi_pos[b] = uint16_t(cur_pos);
        cur_pos += 1u;
        bb_inst_pos[b] = uint16_t(cur_pos);
        cur_pos += fb.inst_len;
        bb_term_pos[b] = uint16_t(cur_pos);
        cur_pos += 1u;
        loop_end[b] = 0u;
        if (cur_pos > 512u) {
            cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
            return;
        }
    }

    uint32_t reach_mask = 1u;
    for (uint iter = 0u; iter < bb_len; ++iter) {
        uint32_t prev_mask = reach_mask;
        for (uint b = 0u; b < bb_len; ++b) {
            if ((reach_mask & (1u << b)) == 0u) continue;
            device const FlatBlock& fb = blocks[bb_base + b];
            if (fb.term_kind == TERM_JUMP) {
                if (fb.succ0 >= bb_len) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
                reach_mask |= (1u << fb.succ0);
            } else if (fb.term_kind == TERM_BR_IF || fb.term_kind == TERM_BR_ICMP ||
                       fb.term_kind == TERM_BR_ICMP_IMM) {
                if (fb.succ0 >= bb_len || fb.succ1 >= bb_len) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
                reach_mask |= ((1u << fb.succ0) | (1u << fb.succ1));
            } else if (fb.term_kind == TERM_RET) {
                if (fb.ret_len > MAX_RETS) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
            } else if (fb.term_kind == TERM_TAIL_CALL) {
                if (fb.ret_len > MAX_RETS || fb.term_op > TC_INDIRECT) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
            } else if (fb.term_kind != TERM_TRAP && fb.term_kind != TERM_UNREACHABLE) {
                cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                return;
            }
        }
        if (reach_mask == prev_mask) break;
    }

    for (uint b = 0u; b < bb_len; ++b) {
        if ((reach_mask & (1u << b)) == 0u) continue;
        device const FlatBlock& fb = blocks[bb_base + b];
        uint16_t tpos = bb_term_pos[b];
        uint8_t s0 = INVALID_BB;
        uint8_t s1 = INVALID_BB;
        if (fb.term_kind == TERM_JUMP) {
            s0 = fb.succ0;
        } else if (fb.term_kind == TERM_BR_IF || fb.term_kind == TERM_BR_ICMP ||
                   fb.term_kind == TERM_BR_ICMP_IMM) {
            s0 = fb.succ0;
            s1 = fb.succ1;
        }
        if (s0 != INVALID_BB && uint(s0) <= b && tpos > loop_end[s0]) loop_end[s0] = tpos;
        if (s1 != INVALID_BB && uint(s1) <= b && tpos > loop_end[s1]) loop_end[s1] = tpos;
    }

    // Phase B: `def_pos`, fixed-point cyclic backward liveness, and backedge closure.
    uint16_t def_pos[MAX_CG_VALS];
    uint16_t last_use[MAX_CG_VALS];
    uint8_t ret_pref[MAX_CG_VALS];
    uint8_t val_reg[MAX_CG_VALS];
    for (uint i = 0u; i < val_len; ++i) {
        def_pos[i] = INVALID_POS;
        last_use[i] = INVALID_POS;
        ret_pref[i] = INVALID_BB;
        val_reg[i] = INVALID_BB;
    }

    for (uint b = 0u; b < bb_len; ++b) {
        if ((reach_mask & (1u << b)) == 0u) continue;
        device const FlatBlock& fb = blocks[bb_base + b];
        uint32_t p0 = fb.phi_off;
        uint32_t p1 = p0 + fb.phi_len;
        for (uint32_t pi = p0; pi < p1; ++pi) {
            device const FlatPhi& fp = phis[pi];
            if ((fp.flags & PHI_FLAG_DEAD) == 0u && fp.dst < val_len) {
                def_pos[fp.dst] = bb_phi_pos[b];
            }
        }
        uint32_t i0 = fb.inst_off;
        uint32_t i_len = fb.inst_len;
        for (uint32_t li = 0u; li < i_len; ++li) {
            FlatInst fi = cg_load_inst(insts, i0 + li);
            if ((fi.flags & INST_FLAG_DEAD) != 0u) continue;
            uint16_t pos = (fi.opcode == OP_PARAM) ? bb_phi_pos[0]
                                                   : uint16_t(bb_inst_pos[b] + uint16_t(li));
            if (fi.dst < val_len) def_pos[fi.dst] = pos;
            if (fi.opcode == OP_INT_OVF && fi.c < val_len) def_pos[fi.c] = pos;
        }
    }

    for (uint iter = 0u; iter <= bb_len; ++iter) {
        bool changed = false;
        for (int bi = int(bb_len) - 1; bi >= 0; --bi) {
            uint b = uint(bi);
            if ((reach_mask & (1u << b)) == 0u) continue;
            device const FlatBlock& fb = blocks[bb_base + b];
            uint16_t tpos = bb_term_pos[b];

            uint8_t succs[2] = {INVALID_BB, INVALID_BB};
            if (fb.term_kind == TERM_JUMP) {
                succs[0] = fb.succ0;
            } else if (fb.term_kind == TERM_BR_IF || fb.term_kind == TERM_BR_ICMP ||
                       fb.term_kind == TERM_BR_ICMP_IMM) {
                succs[0] = fb.succ0;
                if (fb.succ1 != fb.succ0) succs[1] = fb.succ1;
            }
            for (uint si = 0u; si < 2u; ++si) {
                uint8_t succ = succs[si];
                if (succ == INVALID_BB) continue;
                device const FlatBlock& sfb = blocks[bb_base + succ];
                uint32_t p0 = sfb.phi_off;
                uint32_t p1 = p0 + sfb.phi_len;
                for (uint32_t pi = p0; pi < p1; ++pi) {
                    device const FlatPhi& fp = phis[pi];
                    if ((fp.flags & (PHI_FLAG_DEAD | PHI_FLAG_FOLDED_CONST)) != 0u) continue;
                    if (fp.dst >= val_len || last_use[fp.dst] == INVALID_POS) continue;
                    for (uint k = 0u; k < fp.n_args; ++k) {
                        if (fp.pred_bb[k] == uint8_t(b)) {
                            uint16_t v = fp.arg_val[k];
                            if (v < val_len && (last_use[v] == INVALID_POS || tpos > last_use[v])) {
                                last_use[v] = tpos;
                                changed = true;
                            }
                            break;
                        }
                    }
                }
            }

            if (fb.term_kind == TERM_BR_IF || fb.term_kind == TERM_BR_ICMP_IMM) {
                uint16_t va = fb.term_a;
                if (va < val_len && (last_use[va] == INVALID_POS || tpos > last_use[va])) {
                    last_use[va] = tpos;
                    changed = true;
                }
            } else if (fb.term_kind == TERM_BR_ICMP) {
                uint16_t va = fb.term_a;
                uint16_t vb = fb.term_b;
                if (va < val_len && (last_use[va] == INVALID_POS || tpos > last_use[va])) {
                    last_use[va] = tpos;
                    changed = true;
                }
                if (vb < val_len && (last_use[vb] == INVALID_POS || tpos > last_use[vb])) {
                    last_use[vb] = tpos;
                    changed = true;
                }
            } else if (fb.term_kind == TERM_RET || fb.term_kind == TERM_TAIL_CALL) {
                if (fb.term_kind == TERM_TAIL_CALL && fb.term_op == TC_INDIRECT) {
                    uint16_t va = fb.term_a;
                    if (va < val_len && (last_use[va] == INVALID_POS || tpos > last_use[va])) {
                        last_use[va] = tpos;
                        changed = true;
                    }
                }
                for (uint k = 0u; k < fb.ret_len; ++k) {
                    uint16_t v = fb.ret_vals[k];
                    if (v < val_len) {
                        if (last_use[v] == INVALID_POS || tpos > last_use[v]) {
                            last_use[v] = tpos;
                            changed = true;
                        }
                        if (ret_pref[v] == INVALID_BB) {
                            uint8_t r = uint8_t(fb.ret_regs[k] & 0xFFu);
                            if (r < ALLOC_GPRS) ret_pref[v] = r;
                        }
                    }
                }
            }

            uint32_t i0 = fb.inst_off;
            uint32_t i_len = fb.inst_len;
            for (int li = int(i_len) - 1; li >= 0; --li) {
                FlatInst fi = cg_load_inst(insts, i0 + uint32_t(li));
                if ((fi.flags & INST_FLAG_DEAD) != 0u) continue;
                bool has_se = (fi.flags & INST_FLAG_SIDE_EFFECT) != 0u;
                bool dst_used = (fi.dst < val_len) && (last_use[fi.dst] != INVALID_POS);
                bool ovf_used = (fi.opcode == OP_INT_OVF) && (fi.c < val_len) &&
                                (last_use[fi.c] != INVALID_POS);
                if (!has_se && !dst_used && !ovf_used) continue;
                uint16_t pos = uint16_t(bb_inst_pos[b] + uint16_t(li));
                switch (fi.opcode) {
                    case OP_COPY:
                    case OP_INT_BIN_IMM:
                    case OP_INT_UN:
                    case OP_ICMP_IMM:
                    case OP_ZEXT:
                    case OP_SEXT:
                    case OP_TRUNC:
                    case OP_BITCAST:
                    case OP_LOAD:
                    case OP_ATOMIC_LOAD:
                    case OP_SLOT_STORE:
                        if (fi.a < val_len && (last_use[fi.a] == INVALID_POS || pos > last_use[fi.a])) {
                            last_use[fi.a] = pos;
                            changed = true;
                        }
                        break;
                    case OP_INT_BIN:
                    case OP_ICMP:
                    case OP_PTR_IDX:
                    case OP_LOAD_IDX:
                    case OP_STORE:
                    case OP_ATOMIC_STORE:
                    case OP_MEMCPY:
                    case OP_INT_OVF:
                        if (fi.a < val_len && (last_use[fi.a] == INVALID_POS || pos > last_use[fi.a])) {
                            last_use[fi.a] = pos;
                            changed = true;
                        }
                        if (fi.b < val_len && (last_use[fi.b] == INVALID_POS || pos > last_use[fi.b])) {
                            last_use[fi.b] = pos;
                            changed = true;
                        }
                        break;
                    case OP_SELECT:
                    case OP_STORE_IDX:
                    case OP_MADD:
                        if (fi.a < val_len && (last_use[fi.a] == INVALID_POS || pos > last_use[fi.a])) {
                            last_use[fi.a] = pos;
                            changed = true;
                        }
                        if (fi.b < val_len && (last_use[fi.b] == INVALID_POS || pos > last_use[fi.b])) {
                            last_use[fi.b] = pos;
                            changed = true;
                        }
                        if (fi.c < val_len && (last_use[fi.c] == INVALID_POS || pos > last_use[fi.c])) {
                            last_use[fi.c] = pos;
                            changed = true;
                        }
                        break;
                    default:
                        break;
                }
            }
        }
        if (!changed) break;
    }

    for (uint pass = 0u; pass < 2u; ++pass) {
        for (int hi = int(bb_len) - 1; hi >= 0; --hi) {
            uint hdr = uint(hi);
            uint16_t lend = loop_end[hdr];
            if (lend == 0u) continue;
            uint16_t lstart = bb_phi_pos[hdr];
            for (uint v = 0u; v < val_len; ++v) {
                if (last_use[v] != INVALID_POS && def_pos[v] <= lstart && last_use[v] >= lstart) {
                    if (lend > last_use[v]) last_use[v] = lend;
                }
            }
        }
    }

    // Phase C: Linear-scan allocation over `x0..=x13` + callee-saved `x19..=x24` (`20` GPRs).
    uint32_t free_mask = ALLOC_ALL_MASK;
    uint8_t saved_pair_mask = 0u;
    device const FlatBlock& fb0 = blocks[bb_base];
    for (uint32_t li = 0u; li < fb0.inst_len; ++li) {
        FlatInst fi = cg_load_inst(insts, fb0.inst_off + li);
        if ((fi.flags & INST_FLAG_DEAD) != 0u || fi.opcode != OP_PARAM) continue;
        uint8_t r = uint8_t(fi.aux & 0xFFull);
        if (r >= ALLOC_GPRS || fi.dst >= val_len) {
            cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
            return;
        }
        if (last_use[fi.dst] != INVALID_POS) {
            val_reg[fi.dst] = r;
            free_mask &= ~(1u << r);
        }
    }

    for (uint b = 0u; b < bb_len; ++b) {
        if ((reach_mask & (1u << b)) == 0u) continue;
        device const FlatBlock& fb = blocks[bb_base + b];
        uint32_t p0 = fb.phi_off;
        uint32_t p1 = p0 + fb.phi_len;
        for (uint32_t pi = p0; pi < p1; ++pi) {
            device const FlatPhi& fp = phis[pi];
            if ((fp.flags & PHI_FLAG_DEAD) != 0u || fp.dst >= val_len ||
                last_use[fp.dst] == INVALID_POS) continue;
            uint8_t r = cg_alloc_reg(free_mask, ret_pref[fp.dst], saved_pair_mask);
            if (r == INVALID_BB) {
                cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_SPILL};
                return;
            }
            val_reg[fp.dst] = r;
        }

        uint32_t i0 = fb.inst_off;
        uint32_t i_len = fb.inst_len;
        for (uint32_t li = 0u; li < i_len; ++li) {
            FlatInst fi = cg_load_inst(insts, i0 + li);
            if ((fi.flags & INST_FLAG_DEAD) != 0u || fi.opcode == OP_PARAM) continue;
            bool has_se = (fi.flags & INST_FLAG_SIDE_EFFECT) != 0u;
            bool dst_used = (fi.dst < val_len) && (last_use[fi.dst] != INVALID_POS);
            bool ovf_used = (fi.opcode == OP_INT_OVF) && (fi.c < val_len) &&
                            (last_use[fi.c] != INVALID_POS);
            if (!has_se && !dst_used && !ovf_used) continue;

            uint16_t pos = uint16_t(bb_inst_pos[b] + uint16_t(li));
            switch (fi.opcode) {
                case OP_COPY:
                case OP_INT_BIN_IMM:
                case OP_INT_UN:
                case OP_ICMP_IMM:
                case OP_ZEXT:
                case OP_SEXT:
                case OP_TRUNC:
                case OP_BITCAST:
                case OP_LOAD:
                case OP_ATOMIC_LOAD:
                case OP_SLOT_STORE:
                    if (fi.a >= val_len || val_reg[fi.a] >= MAX_PHYS_GPR) {
                        cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                        return;
                    }
                    if (last_use[fi.a] == pos) free_mask |= (1u << val_reg[fi.a]);
                    break;
                case OP_INT_BIN:
                case OP_ICMP:
                case OP_PTR_IDX:
                case OP_LOAD_IDX:
                case OP_STORE:
                case OP_ATOMIC_STORE:
                case OP_MEMCPY:
                case OP_INT_OVF:
                    if (fi.a >= val_len || fi.b >= val_len ||
                        val_reg[fi.a] >= MAX_PHYS_GPR || val_reg[fi.b] >= MAX_PHYS_GPR) {
                        cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                        return;
                    }
                    if (last_use[fi.a] == pos) free_mask |= (1u << val_reg[fi.a]);
                    if (last_use[fi.b] == pos) free_mask |= (1u << val_reg[fi.b]);
                    break;
                case OP_SELECT:
                case OP_STORE_IDX:
                case OP_MADD:
                    if (fi.a >= val_len || fi.b >= val_len || fi.c >= val_len ||
                        val_reg[fi.a] >= MAX_PHYS_GPR || val_reg[fi.b] >= MAX_PHYS_GPR ||
                        val_reg[fi.c] >= MAX_PHYS_GPR) {
                        cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                        return;
                    }
                    if (last_use[fi.a] == pos) free_mask |= (1u << val_reg[fi.a]);
                    if (last_use[fi.b] == pos) free_mask |= (1u << val_reg[fi.b]);
                    if (last_use[fi.c] == pos) free_mask |= (1u << val_reg[fi.c]);
                    break;
                case OP_CONST:
                case OP_FENCE:
                case OP_STACK_ADDR:
                case OP_SLOT_LOAD:
                case OP_GLOBAL_ADDR:
                case OP_SLOT_COPY:
                    break;
                default:
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
            }
            if (dst_used) {
                uint8_t r = cg_alloc_reg(free_mask, ret_pref[fi.dst], saved_pair_mask);
                if (r == INVALID_BB) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_SPILL};
                    return;
                }
                val_reg[fi.dst] = r;
            }
            if (ovf_used) {
                uint8_t r = cg_alloc_reg(free_mask, ret_pref[fi.c], saved_pair_mask);
                if (r == INVALID_BB) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_SPILL};
                    return;
                }
                val_reg[fi.c] = r;
            }
        }

        uint16_t tpos = bb_term_pos[b];
        for (uint v = 0u; v < val_len; ++v) {
            if (last_use[v] == tpos && val_reg[v] < MAX_PHYS_GPR) {
                free_mask |= (1u << val_reg[v]);
            }
        }
    }

    // Phase D: Direct ARM64 emission with prologue/epilogue, edge-split Phis, fusion, and TailCall.
    A64Emit em;
    em.out = cg_words + word_off;
    em.len = 0u;
    em.clobber_mask = 0u;
    em.overflow = false;
    cg_emit_prologue(em, frame_bytes, saved_pair_mask);

    uint16_t bb_start_word[MAX_CG_BLOCKS];
    uint16_t fixup_pos[MAX_CG_FIXUPS];
    uint8_t fixup_bb[MAX_CG_FIXUPS];
    uint8_t fixup_kind[MAX_CG_FIXUPS];
    uint32_t n_fixups = 0u;
    bool has_tail_call = false;

    for (uint b = 0u; b < bb_len; ++b) {
        if ((reach_mask & (1u << b)) == 0u) continue;
        bb_start_word[b] = uint16_t(em.len);
        device const FlatBlock& fb = blocks[bb_base + b];

        uint32_t p0 = fb.phi_off;
        uint32_t p1 = p0 + fb.phi_len;
        for (uint32_t pi = p0; pi < p1; ++pi) {
            device const FlatPhi& fp = phis[pi];
            if ((fp.flags & PHI_FLAG_DEAD) != 0u || fp.dst >= val_len ||
                last_use[fp.dst] == INVALID_POS) continue;
            if ((fp.flags & PHI_FLAG_FOLDED_CONST) != 0u) {
                uint8_t r = val_reg[fp.dst];
                if (r >= MAX_PHYS_GPR) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
                cg_mov_imm(em, uint32_t(r), (fp.ty == 3u || fp.ty == 7u), fp.folded_const & ty_mask(fp.ty));
            }
        }

        uint32_t i0 = fb.inst_off;
        uint32_t i_len = fb.inst_len;
        for (uint32_t li = 0u; li < i_len; ++li) {
            FlatInst fi = cg_load_inst(insts, i0 + li);
            if ((fi.flags & INST_FLAG_DEAD) != 0u || fi.opcode == OP_PARAM) continue;
            bool has_se = (fi.flags & INST_FLAG_SIDE_EFFECT) != 0u;
            bool dst_used = (fi.dst < val_len) && (last_use[fi.dst] != INVALID_POS);
            bool ovf_used = (fi.opcode == OP_INT_OVF) && (fi.c < val_len) &&
                            (last_use[fi.c] != INVALID_POS);
            if (!has_se && !dst_used && !ovf_used) continue;

            uint32_t ra = (fi.a < val_len) ? uint32_t(val_reg[fi.a]) : uint32_t(INVALID_BB);
            uint32_t rb = (fi.b < val_len) ? uint32_t(val_reg[fi.b]) : uint32_t(INVALID_BB);
            uint32_t rc = (fi.c < val_len) ? uint32_t(val_reg[fi.c]) : uint32_t(INVALID_BB);
            uint32_t rd = dst_used ? uint32_t(val_reg[fi.dst]) : TMP2;
            uint32_t rd_ovf = ovf_used ? uint32_t(val_reg[fi.c]) : TMP2;

            bool is64 = (fi.ty == 3u || fi.ty == 7u);
            uint32_t sf = is64 ? 1u : 0u;
            uint8_t opc = fi.opcode;

            if (opc == OP_CONST) {
                cg_mov_imm(em, rd, is64, fi.imm & ty_mask(fi.ty));
            } else if (opc == OP_COPY) {
                cg_mov_reg(em, is64, rd, ra);
            } else if (opc == OP_INT_BIN) {
                cg_emit_int_bin(em, fi.ty, fi.subop, rd, ra, rb, false, 0ull);
            } else if (opc == OP_INT_BIN_IMM) {
                cg_emit_int_bin(em, fi.ty, fi.subop, rd, ra, 0u, true, fi.imm);
            } else if (opc == OP_INT_UN) {
                if (fi.subop == 0u) {
                    cg_push(em, (sf << 31u) | 0x4B0003E0u | (ra << 16u) | rd);
                    cg_mark(em, rd);
                } else if (fi.subop == 1u) {
                    cg_push(em, (sf << 31u) | 0x2A2003E0u | (ra << 16u) | rd);
                    cg_mark(em, rd);
                } else if (fi.subop == 2u) {
                    if (fi.ty == 0u) {
                        cg_push(em, 0x53081C00u | (ra << 5u) | TMP0);
                        cg_mark(em, TMP0);
                        cg_push(em, 0x52A01000u | TMP1);
                        cg_mark(em, TMP1);
                        cg_push(em, 0x2A000000u | (TMP1 << 16u) | (TMP0 << 5u) | TMP0);
                        cg_push(em, 0x5AC01000u | (TMP0 << 5u) | rd);
                        cg_mark(em, rd);
                    } else if (fi.ty == 1u) {
                        cg_push(em, 0x53103C00u | (ra << 5u) | TMP0);
                        cg_mark(em, TMP0);
                        cg_push(em, 0x52900000u | TMP1);
                        cg_mark(em, TMP1);
                        cg_push(em, 0x2A000000u | (TMP1 << 16u) | (TMP0 << 5u) | TMP0);
                        cg_push(em, 0x5AC01000u | (TMP0 << 5u) | rd);
                        cg_mark(em, rd);
                    } else {
                        cg_push(em, (sf << 31u) | 0x5AC01000u | (ra << 5u) | rd);
                        cg_mark(em, rd);
                    }
                } else if (fi.subop == 3u) {
                    if (fi.ty == 0u) {
                        cg_push(em, 0x5AC00000u | (ra << 5u) | TMP0);
                        cg_mark(em, TMP0);
                        cg_push(em, 0x53187C00u | (TMP0 << 5u) | rd);
                        cg_mark(em, rd);
                    } else if (fi.ty == 1u) {
                        cg_push(em, 0x5AC00000u | (ra << 5u) | TMP0);
                        cg_mark(em, TMP0);
                        cg_push(em, 0x53107C00u | (TMP0 << 5u) | rd);
                        cg_mark(em, rd);
                    } else {
                        cg_push(em, (sf << 31u) | 0x5AC00000u | (ra << 5u) | rd);
                        cg_mark(em, rd);
                    }
                } else if (fi.subop == 4u) {
                    if (fi.ty == 0u) {
                        cg_uxtb(em, rd, ra);
                    } else if (fi.ty == 1u) {
                        cg_push(em, 0x5AC00400u | (ra << 5u) | TMP0);
                        cg_mark(em, TMP0);
                        cg_uxth(em, rd, TMP0);
                    } else if (fi.ty == 2u) {
                        cg_push(em, 0x5AC00800u | (ra << 5u) | rd);
                        cg_mark(em, rd);
                    } else {
                        cg_push(em, 0xDAC00C00u | (ra << 5u) | rd);
                        cg_mark(em, rd);
                    }
                } else {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
            } else if (opc == OP_ICMP) {
                cg_emit_icmp_cmp(em, fi.ty, fi.subop, ra, rb);
                uint32_t cond = cg_icmp_to_cond(fi.subop);
                cg_push(em, 0x1A9F07E0u | ((cond ^ 1u) << 12u) | rd);
                cg_mark(em, rd);
            } else if (opc == OP_ICMP_IMM) {
                cg_emit_icmp_imm_cmp(em, fi.ty, fi.subop, ra, fi.imm);
                uint32_t cond = cg_icmp_to_cond(fi.subop);
                cg_push(em, 0x1A9F07E0u | ((cond ^ 1u) << 12u) | rd);
                cg_mark(em, rd);
            } else if (opc == OP_SELECT) {
                uint8_t cond_ty = (fi.a < val_len) ? val_tys[val_base + uint32_t(fi.a)] : 0u;
                uint32_t cmp_r = ra;
                if (cond_ty == 0u) {
                    cg_uxtb(em, TMP0, ra);
                    cmp_r = TMP0;
                } else if (cond_ty == 1u) {
                    cg_uxth(em, TMP0, ra);
                    cmp_r = TMP0;
                }
                uint32_t c_sf = (cond_ty == 3u || cond_ty == 7u) ? 1u : 0u;
                cg_push(em, (c_sf << 31u) | 0x7100001Fu | (cmp_r << 5u));
                cg_push(em, (sf << 31u) | 0x1A800000u | (rc << 16u) | (1u << 12u) | (rb << 5u) | rd);
                cg_mark(em, rd);
            } else if (opc == OP_ZEXT) {
                if (fi.src_ty == 0u) cg_uxtb(em, rd, ra);
                else if (fi.src_ty == 1u) cg_uxth(em, rd, ra);
                else if (fi.src_ty == 2u) cg_mov_reg(em, false, rd, ra);
                else cg_mov_reg(em, true, rd, ra);
            } else if (opc == OP_SEXT) {
                if (fi.src_ty == 0u) cg_sxtb(em, is64, rd, ra);
                else if (fi.src_ty == 1u) cg_sxth(em, is64, rd, ra);
                else if (fi.src_ty == 2u) {
                    if (is64) cg_sxtw(em, rd, ra);
                    else cg_mov_reg(em, false, rd, ra);
                } else {
                    cg_mov_reg(em, true, rd, ra);
                }
            } else if (opc == OP_TRUNC || opc == OP_BITCAST) {
                if (fi.ty == 0u) cg_uxtb(em, rd, ra);
                else if (fi.ty == 1u) cg_uxth(em, rd, ra);
                else if (fi.ty == 2u) cg_mov_reg(em, false, rd, ra);
                else cg_mov_reg(em, true, rd, ra);
            } else if (opc == OP_PTR_IDX) {
                if (fi.subop > 4u) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
                cg_push(em, 0x8B000000u | (rb << 16u) | (uint32_t(fi.subop) << 10u) | (ra << 5u) | rd);
                cg_mark(em, rd);
            } else if (opc == OP_LOAD) {
                cg_emit_mem_imm(em, false, fi.ty, rd, ra, int32_t(fi.imm));
            } else if (opc == OP_LOAD_IDX) {
                if (fi.subop > 4u) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
                cg_push(em, 0x8B000000u | (rb << 16u) | (uint32_t(fi.subop) << 10u) | (ra << 5u) | TMP0);
                cg_mark(em, TMP0);
                cg_emit_mem_imm(em, false, fi.ty, rd, TMP0, 0);
            } else if (opc == OP_STORE) {
                cg_emit_mem_imm(em, true, fi.ty, rb, ra, int32_t(fi.imm));
            } else if (opc == OP_STORE_IDX) {
                if (fi.subop > 4u) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
                cg_push(em, 0x8B000000u | (rb << 16u) | (uint32_t(fi.subop) << 10u) | (ra << 5u) | TMP0);
                cg_mark(em, TMP0);
                cg_emit_mem_imm(em, true, fi.ty, rc, TMP0, 0);
            } else if (opc == OP_MADD) {
                uint32_t base = (fi.subop != 0u) ? 0x1B008000u : 0x1B000000u;
                cg_push(em, (sf << 31u) | base | (rb << 16u) | (rc << 10u) | (ra << 5u) | rd);
                cg_mark(em, rd);
            } else if (opc == OP_ATOMIC_LOAD) {
                if (fi.subop == 0u) {
                    cg_emit_mem_imm(em, false, fi.ty, rd, ra, 0);
                } else {
                    uint32_t sz = (fi.ty == 0u) ? 0u : ((fi.ty == 1u) ? 1u : ((fi.ty == 2u) ? 2u : 3u));
                    cg_push(em, (sz << 30u) | 0x08DFFC00u | (ra << 5u) | rd);
                    cg_mark(em, rd);
                }
            } else if (opc == OP_ATOMIC_STORE) {
                if (fi.subop == 0u) {
                    cg_emit_mem_imm(em, true, fi.ty, rb, ra, 0);
                } else {
                    uint32_t sz = (fi.ty == 0u) ? 0u : ((fi.ty == 1u) ? 1u : ((fi.ty == 2u) ? 2u : 3u));
                    cg_push(em, (sz << 30u) | 0x089FFC00u | (ra << 5u) | rb);
                }
            } else if (opc == OP_FENCE) {
                uint32_t crm = uint32_t(fi.subop) & 0xFu;
                cg_push(em, 0xD50330BFu | (crm << 8u));
            } else if (opc == OP_STACK_ADDR) {
                if (fi.aux != CG_SLOT_FOLDED) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
                cg_emit_sp_offset(em, rd, int32_t(fi.imm));
            } else if (opc == OP_SLOT_LOAD) {
                if (fi.aux != CG_SLOT_FOLDED) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
                cg_emit_slot_mem(em, false, fi.ty, rd, int32_t(fi.imm));
            } else if (opc == OP_SLOT_STORE) {
                if (fi.aux != CG_SLOT_FOLDED) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
                cg_emit_slot_mem(em, true, fi.ty, ra, int32_t(fi.imm));
            } else if (opc == OP_GLOBAL_ADDR) {
                uint32_t gk_tag = uint32_t(fi.aux >> 32u);
                if (gk_tag >= GK_TLS) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
                cg_push(em, 0x90000000u | rd);
                if (gk_tag == GK_EXT_DATA_GOT) {
                    cg_push(em, 0xF9400000u | (rd << 5u) | rd);
                } else {
                    cg_push(em, 0x91000000u | (rd << 5u) | rd);
                }
                cg_mark(em, rd);
            } else if (opc == OP_MEMCPY) {
                uint32_t len = uint32_t(fi.imm);
                if (len > MAX_CG_MEMCPY_BYTES) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
                uint32_t off = 0u;
                while (off + 8u <= len) {
                    cg_emit_mem_imm(em, false, 3u, TMP0, rb, int32_t(off));
                    cg_emit_mem_imm(em, true, 3u, TMP0, ra, int32_t(off));
                    off += 8u;
                }
                if (off + 4u <= len) {
                    cg_emit_mem_imm(em, false, 2u, TMP0, rb, int32_t(off));
                    cg_emit_mem_imm(em, true, 2u, TMP0, ra, int32_t(off));
                    off += 4u;
                }
                if (off + 2u <= len) {
                    cg_emit_mem_imm(em, false, 1u, TMP0, rb, int32_t(off));
                    cg_emit_mem_imm(em, true, 1u, TMP0, ra, int32_t(off));
                    off += 2u;
                }
                if (off < len) {
                    cg_emit_mem_imm(em, false, 0u, TMP0, rb, int32_t(off));
                    cg_emit_mem_imm(em, true, 0u, TMP0, ra, int32_t(off));
                }
            } else if (opc == OP_SLOT_COPY) {
                uint32_t len = uint32_t(fi.subop);
                if (fi.aux != CG_SLOT_FOLDED || len > MAX_CG_MEMCPY_BYTES) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
                int32_t d_base = int32_t(fi.imm & 0xFFFFFFFFull);
                int32_t s_base = int32_t(fi.imm >> 32u);
                uint32_t off = 0u;
                while (off + 8u <= len) {
                    cg_emit_slot_mem(em, false, 3u, TMP0, s_base + int32_t(off));
                    cg_emit_slot_mem(em, true, 3u, TMP0, d_base + int32_t(off));
                    off += 8u;
                }
                if (off + 4u <= len) {
                    cg_emit_slot_mem(em, false, 2u, TMP0, s_base + int32_t(off));
                    cg_emit_slot_mem(em, true, 2u, TMP0, d_base + int32_t(off));
                    off += 4u;
                }
                if (off + 2u <= len) {
                    cg_emit_slot_mem(em, false, 1u, TMP0, s_base + int32_t(off));
                    cg_emit_slot_mem(em, true, 1u, TMP0, d_base + int32_t(off));
                    off += 2u;
                }
                if (off < len) {
                    cg_emit_slot_mem(em, false, 0u, TMP0, s_base + int32_t(off));
                    cg_emit_slot_mem(em, true, 0u, TMP0, d_base + int32_t(off));
                }
            } else if (opc == OP_INT_OVF) {
                if (fi.ty > 3u || fi.subop > 5u) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
                cg_emit_int_ovf(em, fi.ty, fi.subop, rd, rd_ovf, dst_used, ovf_used, ra, rb);
            } else {
                cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                return;
            }
        }

        uint8_t next_reach = INVALID_BB;
        for (uint nb = b + 1u; nb < bb_len; ++nb) {
            if ((reach_mask & (1u << nb)) != 0u) {
                next_reach = uint8_t(nb);
                break;
            }
        }

        if (fb.term_kind == TERM_JUMP) {
            uint32_t p_src[MAX_EDGE_PHIS];
            uint32_t p_dst[MAX_EDGE_PHIS];
            int n0 = cg_collect_edge_phis(
                uint8_t(b), fb.succ0, bb_base, val_len, blocks, phis, last_use, val_reg, p_src, p_dst
            );
            if (n0 < 0) {
                cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                return;
            }
            if (n0 > 0) cg_emit_parallel_moves(em, uint(n0), p_src, p_dst);
            if (fb.succ0 != next_reach) {
                if (uint(fb.succ0) <= b && uint32_t(bb_start_word[fb.succ0]) == em.len) {
                    cg_push(em, 0xD503201Fu);
                }
                if (n_fixups >= MAX_CG_FIXUPS) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
                fixup_pos[n_fixups] = uint16_t(em.len);
                fixup_bb[n_fixups] = fb.succ0;
                fixup_kind[n_fixups] = FIXUP_B26;
                n_fixups += 1u;
                cg_push(em, 0x14000000u);
            }
        } else if (fb.term_kind == TERM_BR_IF || fb.term_kind == TERM_BR_ICMP ||
                   fb.term_kind == TERM_BR_ICMP_IMM) {
            if (fb.succ0 == fb.succ1) {
                uint32_t p_src[MAX_EDGE_PHIS];
                uint32_t p_dst[MAX_EDGE_PHIS];
                int n0 = cg_collect_edge_phis(
                    uint8_t(b), fb.succ0, bb_base, val_len, blocks, phis, last_use, val_reg, p_src, p_dst
                );
                if (n0 < 0) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }
                if (n0 > 0) cg_emit_parallel_moves(em, uint(n0), p_src, p_dst);
                if (fb.succ0 != next_reach) {
                    if (uint(fb.succ0) <= b && uint32_t(bb_start_word[fb.succ0]) == em.len) {
                        cg_push(em, 0xD503201Fu);
                    }
                    if (n_fixups >= MAX_CG_FIXUPS) {
                        cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                        return;
                    }
                    fixup_pos[n_fixups] = uint16_t(em.len);
                    fixup_bb[n_fixups] = fb.succ0;
                    fixup_kind[n_fixups] = FIXUP_B26;
                    n_fixups += 1u;
                    cg_push(em, 0x14000000u);
                }
            } else {
                uint32_t br_word = 0u;
                uint32_t inv_br_word = 0u;
                uint8_t br_kind = FIXUP_B19;
                if (fb.term_kind == TERM_BR_IF) {
                    if (fb.term_a >= val_len || val_reg[fb.term_a] >= MAX_PHYS_GPR) {
                        cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                        return;
                    }
                    uint32_t ra = uint32_t(val_reg[fb.term_a]);
                    uint8_t cond_ty = val_tys[val_base + uint32_t(fb.term_a)];
                    uint32_t cmp_r = ra;
                    uint32_t c_sf = 0u;
                    if (cond_ty == 0u) {
                        cg_uxtb(em, TMP0, ra);
                        cmp_r = TMP0;
                    } else if (cond_ty == 1u) {
                        cg_uxth(em, TMP0, ra);
                        cmp_r = TMP0;
                    } else {
                        c_sf = (cond_ty == 3u || cond_ty == 7u) ? 1u : 0u;
                    }
                    br_word = (c_sf << 31u) | 0x35000000u | cmp_r;
                    inv_br_word = br_word ^ 0x01000000u;
                    br_kind = FIXUP_B19;
                } else if (fb.term_kind == TERM_BR_ICMP) {
                    if (fb.term_a >= val_len || fb.term_b >= val_len ||
                        val_reg[fb.term_a] >= MAX_PHYS_GPR || val_reg[fb.term_b] >= MAX_PHYS_GPR) {
                        cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                        return;
                    }
                    cg_emit_icmp_cmp(
                        em, fb.term_ty, fb.term_op, uint32_t(val_reg[fb.term_a]), uint32_t(val_reg[fb.term_b])
                    );
                    uint32_t cond = cg_icmp_to_cond(fb.term_op);
                    br_word = 0x54000000u | cond;
                    inv_br_word = 0x54000000u | (cond ^ 1u);
                    br_kind = FIXUP_B19;
                } else {
                    if (fb.term_a >= val_len || val_reg[fb.term_a] >= MAX_PHYS_GPR) {
                        cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                        return;
                    }
                    uint32_t ra = uint32_t(val_reg[fb.term_a]);
                    uint64_t imm = fb.term_imm & ty_mask(fb.term_ty);
                    if (imm == 0ull && (fb.term_op == 0u || fb.term_op == 1u)) {
                        uint32_t cmp_r = ra;
                        uint32_t c_sf = 0u;
                        if (fb.term_ty == 0u) {
                            cg_uxtb(em, TMP0, ra);
                            cmp_r = TMP0;
                        } else if (fb.term_ty == 1u) {
                            cg_uxth(em, TMP0, ra);
                            cmp_r = TMP0;
                        } else {
                            c_sf = (fb.term_ty == 3u || fb.term_ty == 7u) ? 1u : 0u;
                        }
                        uint32_t base = (fb.term_op == 1u) ? 0x35000000u : 0x34000000u;
                        br_word = (c_sf << 31u) | base | cmp_r;
                        inv_br_word = br_word ^ 0x01000000u;
                        br_kind = FIXUP_B19;
                    } else if (imm == 0ull && (fb.term_op == 6u || fb.term_op == 9u)) {
                        uint32_t bit = (fb.term_ty == 0u) ? 7u
                                       : ((fb.term_ty == 1u) ? 15u
                                          : ((fb.term_ty == 2u) ? 31u : 63u));
                        uint32_t b5 = (bit >> 5u) & 1u;
                        uint32_t b40 = bit & 31u;
                        uint32_t base = (fb.term_op == 6u) ? 0x37000000u : 0x36000000u;
                        br_word = (b5 << 31u) | base | (b40 << 19u) | ra;
                        inv_br_word = br_word ^ 0x01000000u;
                        br_kind = FIXUP_B14;
                    } else {
                        cg_emit_icmp_imm_cmp(em, fb.term_ty, fb.term_op, ra, fb.term_imm);
                        uint32_t cond = cg_icmp_to_cond(fb.term_op);
                        br_word = 0x54000000u | cond;
                        inv_br_word = 0x54000000u | (cond ^ 1u);
                        br_kind = FIXUP_B19;
                    }
                }

                uint32_t src0[MAX_EDGE_PHIS];
                uint32_t dst0[MAX_EDGE_PHIS];
                uint32_t src1[MAX_EDGE_PHIS];
                uint32_t dst1[MAX_EDGE_PHIS];
                int n0 = cg_collect_edge_phis(
                    uint8_t(b), fb.succ0, bb_base, val_len, blocks, phis, last_use, val_reg, src0, dst0
                );
                int n1 = cg_collect_edge_phis(
                    uint8_t(b), fb.succ1, bb_base, val_len, blocks, phis, last_use, val_reg, src1, dst1
                );
                if (n0 < 0 || n1 < 0) {
                    cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                    return;
                }

                if (n0 == 0 && n1 == 0) {
                    if (fb.succ1 == next_reach) {
                        if (n_fixups >= MAX_CG_FIXUPS) {
                            cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                            return;
                        }
                        fixup_pos[n_fixups] = uint16_t(em.len);
                        fixup_bb[n_fixups] = fb.succ0;
                        fixup_kind[n_fixups] = br_kind;
                        n_fixups += 1u;
                        cg_push(em, br_word);
                    } else if (fb.succ0 == next_reach) {
                        if (n_fixups >= MAX_CG_FIXUPS) {
                            cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                            return;
                        }
                        fixup_pos[n_fixups] = uint16_t(em.len);
                        fixup_bb[n_fixups] = fb.succ1;
                        fixup_kind[n_fixups] = br_kind;
                        n_fixups += 1u;
                        cg_push(em, inv_br_word);
                    } else {
                        if (n_fixups + 2u > MAX_CG_FIXUPS) {
                            cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                            return;
                        }
                        fixup_pos[n_fixups] = uint16_t(em.len);
                        fixup_bb[n_fixups] = fb.succ0;
                        fixup_kind[n_fixups] = br_kind;
                        n_fixups += 1u;
                        cg_push(em, br_word);
                        fixup_pos[n_fixups] = uint16_t(em.len);
                        fixup_bb[n_fixups] = fb.succ1;
                        fixup_kind[n_fixups] = FIXUP_B26;
                        n_fixups += 1u;
                        cg_push(em, 0x14000000u);
                    }
                } else if (n0 > 0 && n1 == 0) {
                    if (n_fixups + 2u > MAX_CG_FIXUPS) {
                        cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                        return;
                    }
                    fixup_pos[n_fixups] = uint16_t(em.len);
                    fixup_bb[n_fixups] = fb.succ1;
                    fixup_kind[n_fixups] = br_kind;
                    n_fixups += 1u;
                    cg_push(em, inv_br_word);
                    cg_emit_parallel_moves(em, uint(n0), src0, dst0);
                    if (fb.succ0 != next_reach) {
                        fixup_pos[n_fixups] = uint16_t(em.len);
                        fixup_bb[n_fixups] = fb.succ0;
                        fixup_kind[n_fixups] = FIXUP_B26;
                        n_fixups += 1u;
                        cg_push(em, 0x14000000u);
                    }
                } else if (n0 == 0 && n1 > 0) {
                    if (n_fixups + 2u > MAX_CG_FIXUPS) {
                        cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                        return;
                    }
                    fixup_pos[n_fixups] = uint16_t(em.len);
                    fixup_bb[n_fixups] = fb.succ0;
                    fixup_kind[n_fixups] = br_kind;
                    n_fixups += 1u;
                    cg_push(em, br_word);
                    cg_emit_parallel_moves(em, uint(n1), src1, dst1);
                    if (fb.succ1 != next_reach) {
                        fixup_pos[n_fixups] = uint16_t(em.len);
                        fixup_bb[n_fixups] = fb.succ1;
                        fixup_kind[n_fixups] = FIXUP_B26;
                        n_fixups += 1u;
                        cg_push(em, 0x14000000u);
                    }
                } else {
                    if (n_fixups + 2u > MAX_CG_FIXUPS) {
                        cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                        return;
                    }
                    uint32_t skip_pos = em.len;
                    cg_push(em, inv_br_word);
                    cg_emit_parallel_moves(em, uint(n0), src0, dst0);
                    fixup_pos[n_fixups] = uint16_t(em.len);
                    fixup_bb[n_fixups] = fb.succ0;
                    fixup_kind[n_fixups] = FIXUP_B26;
                    n_fixups += 1u;
                    cg_push(em, 0x14000000u);
                    int32_t skip_delta = int32_t(em.len) - int32_t(skip_pos);
                    cg_patch_branch(em, skip_pos, br_kind, skip_delta);
                    cg_emit_parallel_moves(em, uint(n1), src1, dst1);
                    if (fb.succ1 != next_reach) {
                        fixup_pos[n_fixups] = uint16_t(em.len);
                        fixup_bb[n_fixups] = fb.succ1;
                        fixup_kind[n_fixups] = FIXUP_B26;
                        n_fixups += 1u;
                        cg_push(em, 0x14000000u);
                    }
                }
            }
        } else if (fb.term_kind == TERM_RET || fb.term_kind == TERM_TAIL_CALL) {
            bool is_tail = (fb.term_kind == TERM_TAIL_CALL);
            if (is_tail) {
                has_tail_call = true;
                if (fb.term_op == TC_INDIRECT) {
                    if (fb.term_a >= val_len || val_reg[fb.term_a] >= MAX_PHYS_GPR) {
                        cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                        return;
                    }
                    cg_mov_reg(em, true, TMP2, uint32_t(val_reg[fb.term_a]));
                }
            }
            uint n_ret = uint(fb.ret_len);
            if (n_ret > 0u) {
                uint32_t r_src[MAX_RETS];
                uint32_t r_dst[MAX_RETS];
                uint8_t r_ty[MAX_RETS];
                bool r_sext[MAX_RETS];
                bool r_done[MAX_RETS];
                uint16_t seen_d = 0u;
                for (uint k = 0u; k < n_ret; ++k) {
                    uint16_t vk = fb.ret_vals[k];
                    uint32_t dk = uint32_t(fb.ret_regs[k] & 0xFFu);
                    if (vk >= val_len || val_reg[vk] >= MAX_PHYS_GPR ||
                        dk >= ALLOC_GPRS || ((seen_d & uint16_t(1u << dk)) != 0u)) {
                        cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
                        return;
                    }
                    seen_d |= uint16_t(1u << dk);
                    r_src[k] = uint32_t(val_reg[vk]);
                    r_dst[k] = dk;
                    r_ty[k] = fb.ret_tys[k];
                    r_sext[k] = ((fb.ret_regs[k] & 0x0100u) != 0u);
                    r_done[k] = false;
                }
                uint rem = n_ret;
                for (uint iter = 0u; iter < (2u * MAX_RETS); ++iter) {
                    if (rem == 0u) break;
                    bool progressed = false;
                    for (uint k = 0u; k < n_ret; ++k) {
                        if (r_done[k]) continue;
                        bool blocked = false;
                        for (uint j = 0u; j < n_ret; ++j) {
                            if (!r_done[j] && j != k && r_src[j] == r_dst[k]) {
                                blocked = true;
                                break;
                            }
                        }
                        if (!blocked) {
                            cg_ext_for_abi(em, r_ty[k], r_sext[k], r_dst[k], r_src[k]);
                            r_done[k] = true;
                            rem -= 1u;
                            progressed = true;
                        }
                    }
                    if (!progressed) {
                        for (uint k = 0u; k < n_ret; ++k) {
                            if (!r_done[k]) {
                                uint32_t saved_r = r_src[k];
                                cg_mov_reg(em, true, TMP0, saved_r);
                                for (uint j = 0u; j < n_ret; ++j) {
                                    if (!r_done[j] && r_src[j] == saved_r) {
                                        r_src[j] = TMP0;
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
            }
            cg_emit_epilogue(em, frame_bytes, saved_pair_mask);
            if (!is_tail) {
                cg_push(em, 0xD65F03C0u);
            } else if (fb.term_op == TC_DIRECT) {
                cg_push(em, 0x14000000u);
            } else if (fb.term_op == TC_EXT) {
                if ((fb0_flags & BB_FLAG_LINUX_EXT_TAIL) != 0u) {
                    cg_push(em, 0x90000010u);
                    cg_push(em, 0xF9400210u);
                    cg_push(em, 0xD61F0200u);
                } else {
                    cg_push(em, 0x14000000u);
                }
            } else {
                cg_push(em, 0xD61F0200u);
            }
        } else if (fb.term_kind == TERM_TRAP) {
            cg_push(em, 0xD4200020u);
        } else if (fb.term_kind == TERM_UNREACHABLE) {
            cg_push(em, 0xD4200000u);
        } else {
            cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_INELIGIBLE};
            return;
        }
    }

    if (em.overflow) {
        cg_descs[tid] = FlatCodegenDesc{word_off, 0u, 0u, CODEGEN_STATUS_OVERFLOW};
        return;
    }

    for (uint32_t fi = 0u; fi < n_fixups; ++fi) {
        uint32_t pos = uint32_t(fixup_pos[fi]);
        int32_t target = int32_t(bb_start_word[fixup_bb[fi]]);
        int32_t delta = target - int32_t(pos);
        cg_patch_branch(em, pos, fixup_kind[fi], delta);
    }

    uint32_t packed_meta = (em.clobber_mask & CG_CLOBBER_GPR_MASK)
        | (uint32_t(saved_pair_mask) << CG_SAVED_PAIR_SHIFT)
        | (has_tail_call ? CG_HAS_TAIL_CALL_BIT : 0u);
    cg_descs[tid] = FlatCodegenDesc{word_off, em.len, packed_meta, CODEGEN_STATUS_OK};
}

kernel void arm64_codegen_small_fns(
    device const FlatFnDesc* fns [[buffer(0)]],
    device const FlatBlock* blocks [[buffer(1)]],
    device const FlatInst* insts [[buffer(2)]],
    device const FlatPhi* phis [[buffer(3)]],
    device const uint8_t* val_tys [[buffer(4)]],
    device FlatCodegenDesc* cg_descs [[buffer(5)]],
    device uint32_t* cg_words [[buffer(6)]],
    constant uint32_t& num_fns [[buffer(7)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_fns) return;
    cg_compile_one_fn(tid, fns, blocks, insts, phis, val_tys, cg_descs, cg_words);
}

kernel void arm64_codegen_small_fns_ws(
    device const FlatFnDesc* fns [[buffer(0)]],
    device const FlatBlock* blocks [[buffer(1)]],
    device const FlatInst* insts [[buffer(2)]],
    device const FlatPhi* phis [[buffer(3)]],
    device const uint8_t* val_tys [[buffer(4)]],
    device FlatCodegenDesc* cg_descs [[buffer(5)]],
    device uint32_t* cg_words [[buffer(6)]],
    device atomic_uint* work_cursor [[buffer(7)]],
    constant uint32_t& num_fns [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    for (;;) {
        uint base = 0u;
        if (lane == 0u) {
            base = atomic_fetch_add_explicit(work_cursor, 32u, memory_order_relaxed);
        }
        base = simd_broadcast_first(base);
        if (base >= num_fns) break;
        uint tid = base + lane;
        if (tid < num_fns) {
            cg_compile_one_fn(tid, fns, blocks, insts, phis, val_tys, cg_descs, cg_words);
        }
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp;
    use crate::ir::{CallInfo, CallTarget, StackSlot};

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn range(&mut self, n: usize) -> usize {
            (self.next() as usize) % n
        }
    }

    fn make_empty_fn() -> SsaFn {
        SsaFn::new(0, String::new())
    }

    fn new_val(f: &mut SsaFn, ty: Ty) -> Val {
        f.new_val(ty)
    }

    fn build_random_small_fn(rng: &mut Rng, id: u32) -> SsaFn {
        let mut f = SsaFn::new(id, format!("fn_{id}"));
        let tys = [Ty::I8, Ty::I16, Ty::I32, Ty::I64];
        let main_ty = tys[rng.range(tys.len())];
        let p0 = new_val(&mut f, main_ty);
        let p1 = new_val(&mut f, main_ty);
        let mut entry = Block::empty();
        entry.insts.push(Inst::Param { dst: p0, ty: main_ty, reg: AbiReg::Gpr(0) });
        entry.insts.push(Inst::Param { dst: p1, ty: main_ty, reg: AbiReg::Gpr(1) });

        // Pool of available values of `main_ty`.
        let mut pool = vec![p0, p1];

        // Emit 2..4 constants (including edge values: 0, 1, pow2, all_ones, MIN).
        let edge_consts: [u64; 8] = [
            0,
            1,
            2,
            8,
            16,
            main_ty.mask_u64(),
            1u64 << (main_ty.bits() - 1),
            rng.next() & main_ty.mask_u64(),
        ];
        for _ in 0..(2 + rng.range(3)) {
            let c = new_val(&mut f, main_ty);
            let val = edge_consts[rng.range(edge_consts.len())];
            entry.insts.push(Inst::Const { dst: c, ty: main_ty, val });
            pool.push(c);
        }

        let bin_ops = [
            IntBinOp::Add,
            IntBinOp::Sub,
            IntBinOp::Mul,
            IntBinOp::UDiv,
            IntBinOp::SDiv,
            IntBinOp::URem,
            IntBinOp::SRem,
            IntBinOp::And,
            IntBinOp::Or,
            IntBinOp::Xor,
            IntBinOp::Shl,
            IntBinOp::LShr,
            IntBinOp::AShr,
            IntBinOp::Ror,
        ];
        let un_ops = [
            IntUnOp::Neg,
            IntUnOp::Not,
            IntUnOp::Clz,
            IntUnOp::Rbit,
            IntUnOp::Bswap,
            IntUnOp::Popcnt,
        ];
        let cmp_ops = [
            ICmpOp::Eq,
            ICmpOp::Ne,
            ICmpOp::ULt,
            ICmpOp::ULe,
            ICmpOp::UGt,
            ICmpOp::UGe,
            ICmpOp::SLt,
            ICmpOp::SLe,
            ICmpOp::SGt,
            ICmpOp::SGe,
        ];

        // Emit 8..18 random arithmetic/unary/cmp/select/cast/dead ops in entry.
        let n_ops = 8 + rng.range(11);
        for _ in 0..n_ops {
            if f.val_ty.len() + 6 >= MAX_VALS {
                break;
            }
            match rng.range(8) {
                0 | 1 => {
                    let op = bin_ops[rng.range(bin_ops.len())];
                    let lhs = pool[rng.range(pool.len())];
                    let rhs = pool[rng.range(pool.len())];
                    // Avoid dynamic traps in interpreter by keeping div/rem non-zero / non--1.
                    if op.divides() {
                        let safe = new_val(&mut f, main_ty);
                        let imm = (2 + rng.range(13)) as u64;
                        entry.insts.push(Inst::Const { dst: safe, ty: main_ty, val: imm });
                        let dst = new_val(&mut f, main_ty);
                        entry.insts.push(Inst::IntBin { dst, ty: main_ty, op, lhs, rhs: safe });
                        pool.push(dst);
                    } else {
                        let dst = new_val(&mut f, main_ty);
                        entry.insts.push(Inst::IntBin { dst, ty: main_ty, op, lhs, rhs });
                        pool.push(dst);
                    }
                }
                2 => {
                    let mut op = bin_ops[rng.range(bin_ops.len())];
                    if matches!(main_ty, Ty::I32 | Ty::I64) && rng.range(5) == 0 {
                        op = if rng.range(2) == 0 { IntBinOp::MulHU } else { IntBinOp::MulHS };
                    }
                    let lhs = pool[rng.range(pool.len())];
                    let mut imm = edge_consts[rng.range(edge_consts.len())];
                    if op.divides() && (imm == 0 || imm == main_ty.mask_u64()) {
                        imm = 4;
                    }
                    let dst = new_val(&mut f, main_ty);
                    entry.insts.push(Inst::IntBinImm { dst, ty: main_ty, op, lhs, imm });
                    pool.push(dst);
                }
                3 => {
                    let op = un_ops[rng.range(un_ops.len())];
                    let src = pool[rng.range(pool.len())];
                    let dst = new_val(&mut f, main_ty);
                    entry.insts.push(Inst::IntUn { dst, ty: main_ty, op, src });
                    pool.push(dst);
                }
                4 => {
                    // Double involution (Not(Not(x)) or Neg(Neg(x))) to exercise instcombine.
                    let op = if rng.range(2) == 0 { IntUnOp::Not } else { IntUnOp::Neg };
                    let src = pool[rng.range(pool.len())];
                    let mid = new_val(&mut f, main_ty);
                    let dst = new_val(&mut f, main_ty);
                    entry.insts.push(Inst::IntUn { dst: mid, ty: main_ty, op, src });
                    entry.insts.push(Inst::IntUn { dst, ty: main_ty, op, src: mid });
                    pool.push(dst);
                }
                5 => {
                    let op = cmp_ops[rng.range(cmp_ops.len())];
                    let lhs = pool[rng.range(pool.len())];
                    let rhs = pool[rng.range(pool.len())];
                    let cond = new_val(&mut f, Ty::I8);
                    let tval = pool[rng.range(pool.len())];
                    let fval = pool[rng.range(pool.len())];
                    let dst = new_val(&mut f, main_ty);
                    entry.insts.push(Inst::ICmp { dst: cond, ty: main_ty, op, lhs, rhs });
                    entry.insts.push(Inst::Select { dst, ty: main_ty, cond, tval, fval });
                    pool.push(dst);
                }
                6 => {
                    // Cast round-trip (ZExt/SExt/Trunc).
                    let src = pool[rng.range(pool.len())];
                    if main_ty != Ty::I64 {
                        let wide = new_val(&mut f, Ty::I64);
                        let back = new_val(&mut f, main_ty);
                        if rng.range(2) == 0 {
                            entry.insts.push(Inst::ZExt { dst: wide, dst_ty: Ty::I64, src_ty: main_ty, src });
                        } else {
                            entry.insts.push(Inst::SExt { dst: wide, dst_ty: Ty::I64, src_ty: main_ty, src });
                        }
                        entry.insts.push(Inst::Trunc { dst: back, dst_ty: main_ty, src_ty: Ty::I64, src: wide });
                        pool.push(back);
                    } else {
                        let narrow = new_val(&mut f, Ty::I32);
                        let back = new_val(&mut f, Ty::I64);
                        entry.insts.push(Inst::Trunc { dst: narrow, dst_ty: Ty::I32, src_ty: Ty::I64, src });
                        entry.insts.push(Inst::ZExt { dst: back, dst_ty: Ty::I64, src_ty: Ty::I32, src: narrow });
                        pool.push(back);
                    }
                }
                _ => {
                    // Pure dead chain to exercise DCE.
                    let lhs = pool[rng.range(pool.len())];
                    let dead = new_val(&mut f, main_ty);
                    entry.insts.push(Inst::IntBinImm {
                        dst: dead,
                        ty: main_ty,
                        op: IntBinOp::Xor,
                        lhs,
                        imm: 0x55 & main_ty.mask_u64(),
                    });
                }
            }
        }

        // Half single-block, half 4-block diamond with Phi (some constant branches, some dynamic).
        let make_diamond = rng.range(2) == 0 && f.val_ty.len() + 6 <= MAX_VALS;
        if !make_diamond {
            let ret_v = *pool.last().unwrap();
            entry.term = Terminator::Ret(vec![(AbiReg::Gpr(0), main_ty, ret_v)]);
            f.blocks.push(entry);
            return f;
        }

        let br_a = pool[rng.range(pool.len())];
        let br_b = pool[rng.range(pool.len())];
        let cmp = cmp_ops[rng.range(cmp_ops.len())];
        entry.term = match rng.range(3) {
            0 => Terminator::BrICmp {
                ty: main_ty,
                op: cmp,
                lhs: br_a,
                rhs: br_b,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            1 => Terminator::BrICmpImm {
                ty: main_ty,
                op: cmp,
                lhs: br_a,
                imm: edge_consts[rng.range(edge_consts.len())],
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            },
            _ => {
                let c = new_val(&mut f, Ty::I8);
                entry.insts.push(Inst::Const { dst: c, ty: Ty::I8, val: rng.range(2) as u64 });
                Terminator::BrIf { cond: c, then_bb: BlockId(1), else_bb: BlockId(2) }
            }
        };

        let mut b1 = Block::empty();
        let v1 = new_val(&mut f, main_ty);
        b1.insts.push(Inst::IntBinImm {
            dst: v1,
            ty: main_ty,
            op: IntBinOp::Add,
            lhs: pool[rng.range(pool.len())],
            imm: 7 & main_ty.mask_u64(),
        });
        b1.term = Terminator::Jump(BlockId(3));

        let mut b2 = Block::empty();
        let v2 = new_val(&mut f, main_ty);
        b2.insts.push(Inst::IntBinImm {
            dst: v2,
            ty: main_ty,
            op: IntBinOp::Xor,
            lhs: pool[rng.range(pool.len())],
            imm: 13 & main_ty.mask_u64(),
        });
        b2.term = Terminator::Jump(BlockId(3));

        let mut b3 = Block::empty();
        let merged = new_val(&mut f, main_ty);
        b3.phis.push(Phi {
            dst: merged,
            ty: main_ty,
            args: vec![(BlockId(1), v1), (BlockId(2), v2)],
        });
        let out = new_val(&mut f, main_ty);
        b3.insts.push(Inst::IntBinImm {
            dst: out,
            ty: main_ty,
            op: IntBinOp::Add,
            lhs: merged,
            imm: 0,
        });
        b3.term = Terminator::Ret(vec![(AbiReg::Gpr(0), main_ty, out)]);

        f.blocks.push(entry);
        f.blocks.push(b1);
        f.blocks.push(b2);
        f.blocks.push(b3);
        f
    }

    #[test]
    fn eligibility_and_roundtrip_verify() {
        // 1. Cyclic function must be rejected.
        let mut cyc = make_empty_fn();
        let mut b0 = Block::empty();
        b0.term = Terminator::Jump(BlockId(0));
        cyc.blocks.push(b0);
        cyc.new_val(Ty::I64);
        assert!(!is_eligible(&cyc), "cyclic CFG must be rejected");

        // 2. Function with Call must be rejected.
        let mut with_call = make_empty_fn();
        let r = with_call.new_val(Ty::I64);
        let mut b0 = Block::empty();
        b0.insts.push(Inst::Call(Box::new(CallInfo {
            target: CallTarget::Direct(1),
            args: vec![],
            rets: vec![(AbiReg::Gpr(0), Ty::I64, r)],
            lpad: None,
            lpad_catch: false,
        })));
        b0.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, r)]);
        with_call.blocks.push(b0);
        assert!(!is_eligible(&with_call), "Call inst must be rejected");

        // 3. Valid small acyclic diamond must be accepted and round-trip cleanly.
        let mut rng = Rng(0xDEAD_BEEF_CAFE_BABEu64);
        let orig = build_random_small_fn(&mut rng, 7);
        assert!(is_eligible(&orig));
        orig.verify().expect("orig must verify");

        let host = MetalContext::host_only();
        let batch = pack_small_fns(&host, std::slice::from_ref(&orig)).unwrap();
        assert_eq!(batch.num_fns(), 1);
        let mut unpacked = vec![orig.clone()];
        unpack_into_fns(&batch, &mut unpacked);
        unpacked[0].verify().expect("unpacked roundtrip must verify");
        assert_eq!(orig.blocks.len(), unpacked[0].blocks.len());
    }

    #[test]
    fn hostile_soundness_div_by_zero_min_div_neg1_and_stores() {
        // Build a function containing:
        //  (a) unused `10 / 0` (must NOT fold AND must NOT be DCE'd!)
        //  (b) unused `i64::MIN / -1` (must NOT fold AND must NOT be DCE'd!)
        //  (c) unused `i32::MIN % -1` (must NOT fold AND must NOT be DCE'd!)
        //  (d) `SlotStore` to a stack slot (must NOT be DCE'd!)
        let mut f = SsaFn::new(0, "hostile".to_string());
        f.slots.push(StackSlot { size: 8, align: 8, orig_off: 0, escaped: false, dead: false });
        let p0 = f.new_val(Ty::I64);
        let c10 = f.new_val(Ty::I64);
        let c0 = f.new_val(Ty::I64);
        let div0 = f.new_val(Ty::I64);
        let cmin64 = f.new_val(Ty::I64);
        let cneg1_64 = f.new_val(Ty::I64);
        let sdiv_ovf = f.new_val(Ty::I64);
        let cmin32 = f.new_val(Ty::I32);
        let cneg1_32 = f.new_val(Ty::I32);
        let srem_ovf = f.new_val(Ty::I32);
        let dead_add = f.new_val(Ty::I64);

        let mut b0 = Block::empty();
        b0.insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c10, ty: Ty::I64, val: 10 },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::IntBin { dst: div0, ty: Ty::I64, op: IntBinOp::UDiv, lhs: c10, rhs: c0 },
            Inst::Const { dst: cmin64, ty: Ty::I64, val: i64::MIN as u64 },
            Inst::Const { dst: cneg1_64, ty: Ty::I64, val: u64::MAX },
            Inst::IntBin { dst: sdiv_ovf, ty: Ty::I64, op: IntBinOp::SDiv, lhs: cmin64, rhs: cneg1_64 },
            Inst::Const { dst: cmin32, ty: Ty::I32, val: i32::MIN as u32 as u64 },
            Inst::Const { dst: cneg1_32, ty: Ty::I32, val: 0xFFFF_FFFF },
            Inst::IntBin { dst: srem_ovf, ty: Ty::I32, op: IntBinOp::SRem, lhs: cmin32, rhs: cneg1_32 },
            Inst::SlotStore { ty: Ty::I64, slot: SlotId(0), off: 0, val: p0 },
            Inst::IntBinImm { dst: dead_add, ty: Ty::I64, op: IntBinOp::Add, lhs: p0, imm: 123 },
        ];
        b0.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, p0)]);
        f.blocks.push(b0);
        f.verify().unwrap();

        let mut cpu_fns = vec![f.clone()];
        let cpu_rep = optimize_small_fns_cpu(&mut cpu_fns);
        cpu_fns[0].verify().unwrap();
        assert_eq!(cpu_rep.eligible_fns, 1);

        let check_preserved = |opt_fn: &SsaFn| {
            let insts = &opt_fn.blocks[0].insts;
            assert!(insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::UDiv, .. })), "div0 must survive");
            assert!(
                insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::SDiv, .. })),
                "MIN/-1 sdiv must survive"
            );
            assert!(
                insts.iter().any(|i| matches!(i, Inst::IntBin { op: IntBinOp::SRem, .. })),
                "MIN%-1 srem must survive"
            );
            assert!(insts.iter().any(|i| matches!(i, Inst::SlotStore { .. })), "SlotStore must survive");
            assert!(
                !insts.iter().any(|i| matches!(i, Inst::IntBinImm { op: IntBinOp::Add, imm: 123, .. })),
                "pure dead add must be DCE'd"
            );
        };
        check_preserved(&cpu_fns[0]);

        if let Ok(mut ctx) = MetalContext::empty() {
            if ctx.has_device() {
                let mut gpu_fns = vec![f];
                optimize_small_fns_gpu(&mut ctx, &mut gpu_fns).unwrap();
                gpu_fns[0].verify().unwrap();
                check_preserved(&gpu_fns[0]);
                assert_eq!(gpu_fns[0].blocks[0].insts, cpu_fns[0].blocks[0].insts);
            }
        }
    }

    #[test]
    fn no_gpu_fallback_matches_cpu_oracle() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF0);
        let orig: Vec<SsaFn> = (0..64).map(|i| build_random_small_fn(&mut rng, i)).collect();
        let mut auto_fns = orig.clone();
        let mut cpu_fns = orig;

        let rep_auto = optimize_small_fns_auto(None, &mut auto_fns);
        let rep_cpu = optimize_small_fns_cpu(&mut cpu_fns);

        assert!(!rep_auto.used_gpu);
        assert_eq!(rep_auto.eligible_fns, rep_cpu.eligible_fns);
        assert_eq!(rep_auto.consts_folded, rep_cpu.consts_folded);
        assert_eq!(rep_auto.insts_killed, rep_cpu.insts_killed);
        for (a, b) in auto_fns.iter().zip(&cpu_fns) {
            assert_eq!(a.blocks.len(), b.blocks.len());
            for (ba, bb) in a.blocks.iter().zip(&b.blocks) {
                assert_eq!(ba.insts, bb.insts);
                assert_eq!(ba.phis, bb.phis);
                assert_eq!(ba.term, bb.term);
            }
        }
    }

    #[test]
    fn differential_oracle_2048_small_fns_gpu_vs_cpu_and_interp() {
        const N: usize = 2048;
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let orig: Vec<SsaFn> = (0..N as u32).map(|i| build_random_small_fn(&mut rng, i)).collect();

        let host = MetalContext::host_only();
        let mut cpu_batch = pack_small_fns(&host, &orig).unwrap();
        assert_eq!(cpu_batch.num_fns(), N);
        optimize_batch_cpu(&mut cpu_batch);

        let mut cpu_fns = orig.clone();
        unpack_into_fns(&cpu_batch, &mut cpu_fns);

        // Triple-check CPU oracle against SSA interpreter & verifier on every function.
        let test_inputs: [(u64, u64); 4] = [
            (0, 0),
            (1, 0xFFFF_FFFF_FFFF_FFFF),
            (0x1234_5678_9ABC_DEF0, 0x0F0F_F0F0_5555_AAAA),
            (42, 7),
        ];
        for (idx, (before, after)) in orig.iter().zip(&cpu_fns).enumerate() {
            after.verify().unwrap_or_else(|e| panic!("fn {idx} failed verify: {e}"));
            for &(a0, a1) in &test_inputs {
                let r_before = interp::run_with(before, &[a0, a1], 32, |_, _| {});
                let r_after = interp::run_with(after, &[a0, a1], 32, |_, _| {});
                assert_eq!(
                    r_before, r_after,
                    "fn {idx} semantic mismatch on inputs ({a0:#x}, {a1:#x})"
                );
            }
        }

        // Run the exact same 2,048 functions on the real Apple M5 Metal GPU and assert 100% bit-exactness!
        let mut ctx = MetalContext::empty().expect("MetalContext::empty");
        if !ctx.has_device() {
            return;
        }
        let mut gpu_batch = pack_small_fns(&ctx, &orig).unwrap();
        let gpu_ms = dispatch_gpu(&mut ctx, &mut gpu_batch).expect("dispatch_gpu");
        assert_eq!(gpu_batch.insts.as_slice(), cpu_batch.insts.as_slice(), "FlatInst GPU != CPU");
        assert_eq!(gpu_batch.blocks.as_slice(), cpu_batch.blocks.as_slice(), "FlatBlock GPU != CPU");
        assert_eq!(gpu_batch.phis.as_slice(), cpu_batch.phis.as_slice(), "FlatPhi GPU != CPU");
        assert_eq!(gpu_batch.stats.as_slice(), cpu_batch.stats.as_slice(), "FlatOptStats GPU != CPU");

        let mut gpu_fns = orig;
        unpack_into_fns(&gpu_batch, &mut gpu_fns);
        for (idx, (g, c)) in gpu_fns.iter().zip(&cpu_fns).enumerate() {
            g.verify().unwrap_or_else(|e| panic!("gpu fn {idx} failed verify: {e}"));
            assert_eq!(g.blocks.len(), c.blocks.len());
            for (bg, bc) in g.blocks.iter().zip(&c.blocks) {
                assert_eq!(bg.insts, bc.insts);
                assert_eq!(bg.phis, bc.phis);
                assert_eq!(bg.term, bc.term);
            }
        }
        let (cf, simp, kill, br, phi, chg) = gpu_batch.aggregate_stats();
        eprintln!(
            "[gpu_batch] 2048-fn differential oracle 100% BIT-EXACT in {gpu_ms:.3} ms GPU \
             (folded={cf}, simp={simp}, killed={kill}, br={br}, phi={phi}, changed={chg}/{N})"
        );
    }

    #[test]
    fn diamond_phi_const_branch_prunes_unreachable_block_and_folds_phi() {
        let mut f = SsaFn::new(99, "diamond_const_br".to_string());
        let p0 = f.new_val(Ty::I64);
        let c5 = f.new_val(Ty::I64);
        let c10 = f.new_val(Ty::I64);
        let c20 = f.new_val(Ty::I64);
        let v1 = f.new_val(Ty::I64);
        let v2 = f.new_val(Ty::I64);
        let phi_v = f.new_val(Ty::I64);
        let res = f.new_val(Ty::I64);

        let mut b0 = Block::empty();
        b0.insts = vec![
            Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c5, ty: Ty::I64, val: 5 },
        ];
        b0.term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: c5,
            imm: 5,
            then_bb: BlockId(1),
            else_bb: BlockId(2),
        };

        let mut b1 = Block::empty();
        b1.insts = vec![
            Inst::Const { dst: c10, ty: Ty::I64, val: 10 },
            Inst::IntBinImm { dst: v1, ty: Ty::I64, op: IntBinOp::Mul, lhs: c10, imm: 4 },
        ];
        b1.term = Terminator::Jump(BlockId(3));

        let mut b2 = Block::empty();
        b2.insts = vec![
            Inst::Const { dst: c20, ty: Ty::I64, val: 20 },
            Inst::IntBin { dst: v2, ty: Ty::I64, op: IntBinOp::Add, lhs: c20, rhs: p0 },
        ];
        b2.term = Terminator::Jump(BlockId(3));

        let mut b3 = Block::empty();
        b3.phis.push(Phi {
            dst: phi_v,
            ty: Ty::I64,
            args: vec![(BlockId(1), v1), (BlockId(2), v2)],
        });
        b3.insts.push(Inst::IntBin { dst: res, ty: Ty::I64, op: IntBinOp::Add, lhs: phi_v, rhs: p0 });
        b3.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res)]);

        f.blocks = vec![b0, b1, b2, b3];
        f.verify().unwrap();

        let mut cpu_fns = vec![f.clone()];
        let rep = optimize_small_fns_cpu(&mut cpu_fns);
        cpu_fns[0].verify().unwrap();
        assert_eq!(rep.branches_folded, 1, "constant BrICmpImm must fold to Jump");
        assert_eq!(rep.phis_folded, 1, "single-reachable-pred Phi must fold to Const(40)");
        assert_eq!(cpu_fns[0].blocks.len(), 3, "unreachable b2 must be pruned");
        assert!(cpu_fns[0].blocks[2].phis.is_empty(), "folded Phi must be replaced/eliminated");

        let r_before = interp::run_with(&f, &[7], 16, |_, _| {});
        let r_after = interp::run_with(&cpu_fns[0], &[7], 16, |_, _| {});
        assert_eq!(r_before, r_after);
        assert_eq!(r_after.end, interp::End::Ret(vec![47]));

        if let Ok(mut ctx) = MetalContext::empty() {
            if ctx.has_device() {
                let mut gpu_fns = vec![f];
                let grep = optimize_small_fns_gpu(&mut ctx, &mut gpu_fns).unwrap();
                gpu_fns[0].verify().unwrap();
                assert_eq!(grep.branches_folded, 1);
                assert_eq!(grep.phis_folded, 1);
                assert_eq!(gpu_fns[0].blocks.len(), 3);
                assert_eq!(
                    interp::run_with(&gpu_fns[0], &[7], 16, |_, _| {}),
                    r_after
                );
            }
        }
    }

    #[test]
    fn benchmark_16384_small_fns_m5_metal_throughput() {
        const N: usize = 16_384;
        let mut rng = Rng(0xC0DE_2026_1229_0131);
        let orig: Vec<SsaFn> = (0..N as u32).map(|i| build_random_small_fn(&mut rng, i)).collect();

        let mut ctx = MetalContext::empty().expect("MetalContext::empty");
        if !ctx.has_device() {
            return;
        }
        // Prewarm the Metal library so the measured dispatch reflects steady-state kernel speed.
        register(&mut ctx).unwrap();
        ctx.prewarm_all().unwrap();

        let t_pack = Instant::now();
        let mut gpu_batch = pack_small_fns(&ctx, &orig).unwrap();
        let pack_ms = t_pack.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = dispatch_gpu(&mut ctx, &mut gpu_batch).expect("dispatch_gpu 16384");

        let host = MetalContext::host_only();
        let mut cpu_batch = pack_small_fns(&host, &orig).unwrap();
        let cpu_ms = optimize_batch_cpu(&mut cpu_batch);

        assert_eq!(gpu_batch.insts.as_slice(), cpu_batch.insts.as_slice(), "16384-fn GPU != CPU");
        assert_eq!(gpu_batch.blocks.as_slice(), cpu_batch.blocks.as_slice(), "16384-fn blocks GPU != CPU");
        assert_eq!(gpu_batch.stats.as_slice(), cpu_batch.stats.as_slice(), "16384-fn stats GPU != CPU");

        let gpu_fns_per_ms = N as f64 / gpu_ms.max(1e-6);
        let cpu_fns_per_ms = N as f64 / cpu_ms.max(1e-6);
        let (cf, simp, kill, br, phi, chg) = gpu_batch.aggregate_stats();
        eprintln!(
            "[gpu_batch] 16,384 fns M5 Metal GPU: {gpu_ms:.3} ms ({gpu_fns_per_ms:.0} fns/ms) | \
             CPU 1T: {cpu_ms:.3} ms ({cpu_fns_per_ms:.0} fns/ms) | speedup: {:.2}x | \
             pack: {pack_ms:.2} ms | folded={cf} simp={simp} killed={kill} br={br} phi={phi} chg={chg}",
            cpu_ms / gpu_ms.max(1e-6),
        );
    }

    /// Generates a randomized straight-line pure scalar GPR leaf function (1 block, 0 phis, 0 slots)
    /// exercising all 16 `IntBinOp`s, 5 GPR `IntUnOp`s, 10 `ICmpOp`s, `Select`, `ZExt`/`SExt`/`Trunc`,
    /// arbitrary 64-bit constants, and 1- or 2-value `Ret` while staying safe against div-by-zero traps.
    fn build_random_leaf_codegen_fn(rng: &mut Rng, id: u32, two_rets: bool) -> SsaFn {
        let mut f = SsaFn::new(id, format!("_gpu_leaf_{id}"));
        let tys = [Ty::I8, Ty::I16, Ty::I32, Ty::I64];
        let main_ty = tys[rng.range(tys.len())];
        let p0 = f.new_val(main_ty);
        let p1 = f.new_val(main_ty);
        f.params.push((AbiReg::Gpr(0), main_ty, p0));
        f.params.push((AbiReg::Gpr(1), main_ty, p1));
        let mut bb = Block::empty();
        bb.insts.push(Inst::Param { dst: p0, ty: main_ty, reg: AbiReg::Gpr(0) });
        bb.insts.push(Inst::Param { dst: p1, ty: main_ty, reg: AbiReg::Gpr(1) });
        let mut pool = vec![p0, p1];

        let edge_consts: [u64; 10] = [
            0,
            1,
            3,
            7,
            16,
            0x7F,
            0x8000,
            0xFFFF_FFFF,
            0xFFFF_0000_FFFF_0000,
            0xFFFF_FFFF_FFFF_FFFF,
        ];
        let n_consts = 2 + rng.range(3);
        for _ in 0..n_consts {
            let v = f.new_val(main_ty);
            let raw = if rng.range(2) == 0 { edge_consts[rng.range(edge_consts.len())] } else { rng.next() };
            bb.insts.push(Inst::Const { dst: v, ty: main_ty, val: raw & main_ty.mask_u64() });
            pool.push(v);
        }

        let safe_divs: [u64; 5] = [1, 2, 3, 7, 13];
        let bin_ops = [
            IntBinOp::Add,
            IntBinOp::Sub,
            IntBinOp::Mul,
            IntBinOp::And,
            IntBinOp::Or,
            IntBinOp::Xor,
            IntBinOp::Shl,
            IntBinOp::LShr,
            IntBinOp::AShr,
            IntBinOp::Ror,
            IntBinOp::UDiv,
            IntBinOp::SDiv,
            IntBinOp::URem,
            IntBinOp::SRem,
            IntBinOp::MulHU,
            IntBinOp::MulHS,
        ];
        let un_ops = [IntUnOp::Neg, IntUnOp::Not, IntUnOp::Clz, IntUnOp::Rbit, IntUnOp::Bswap];
        let cmp_ops = [
            ICmpOp::Eq,
            ICmpOp::Ne,
            ICmpOp::ULt,
            ICmpOp::ULe,
            ICmpOp::UGt,
            ICmpOp::UGe,
            ICmpOp::SLt,
            ICmpOp::SLe,
            ICmpOp::SGt,
            ICmpOp::SGe,
        ];

        let n_ops = 8 + rng.range(12);
        for _ in 0..n_ops {
            if f.val_ty.len() >= 36 || bb.insts.len() >= 48 {
                break;
            }
            let a = pool[rng.range(pool.len())];
            let b = pool[rng.range(pool.len())];
            match rng.range(7) {
                0 => {
                    let mut op = bin_ops[rng.range(bin_ops.len())];
                    if matches!(op, IntBinOp::MulHU | IntBinOp::MulHS | IntBinOp::Ror)
                        && !matches!(main_ty, Ty::I32 | Ty::I64)
                    {
                        op = IntBinOp::Xor;
                    }
                    let dst = f.new_val(main_ty);
                    if matches!(op, IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem) {
                        let d = safe_divs[rng.range(safe_divs.len())];
                        bb.insts.push(Inst::IntBinImm { dst, ty: main_ty, op, lhs: a, imm: d });
                    } else if matches!(op, IntBinOp::Shl | IntBinOp::LShr | IntBinOp::AShr)
                        && matches!(main_ty, Ty::I8 | Ty::I16)
                    {
                        let sh_m = f.new_val(main_ty);
                        let m = (main_ty.bits() - 1) as u64;
                        bb.insts.push(Inst::IntBinImm { dst: sh_m, ty: main_ty, op: IntBinOp::And, lhs: b, imm: m });
                        bb.insts.push(Inst::IntBin { dst, ty: main_ty, op, lhs: a, rhs: sh_m });
                    } else {
                        bb.insts.push(Inst::IntBin { dst, ty: main_ty, op, lhs: a, rhs: b });
                    }
                    pool.push(dst);
                }
                1 => {
                    let mut op = bin_ops[rng.range(bin_ops.len())];
                    if matches!(op, IntBinOp::MulHU | IntBinOp::MulHS | IntBinOp::Ror)
                        && !matches!(main_ty, Ty::I32 | Ty::I64)
                    {
                        op = IntBinOp::Add;
                    }
                    let dst = f.new_val(main_ty);
                    let imm = if matches!(op, IntBinOp::UDiv | IntBinOp::SDiv | IntBinOp::URem | IntBinOp::SRem) {
                        safe_divs[rng.range(safe_divs.len())]
                    } else if matches!(op, IntBinOp::Shl | IntBinOp::LShr | IntBinOp::AShr) {
                        rng.next() & (main_ty.bits() as u64 - 1)
                    } else if rng.range(2) == 0 {
                        edge_consts[rng.range(edge_consts.len())] & main_ty.mask_u64()
                    } else {
                        rng.next() & main_ty.mask_u64()
                    };
                    bb.insts.push(Inst::IntBinImm { dst, ty: main_ty, op, lhs: a, imm });
                    pool.push(dst);
                }
                2 => {
                    let mut op = un_ops[rng.range(un_ops.len())];
                    if matches!(op, IntUnOp::Clz | IntUnOp::Rbit) && !matches!(main_ty, Ty::I32 | Ty::I64) {
                        op = IntUnOp::Bswap;
                    }
                    let dst = f.new_val(main_ty);
                    bb.insts.push(Inst::IntUn { dst, ty: main_ty, op, src: a });
                    pool.push(dst);
                }
                3 => {
                    let op = cmp_ops[rng.range(cmp_ops.len())];
                    let cond = f.new_val(Ty::I8);
                    let dst = f.new_val(main_ty);
                    if rng.range(2) == 0 {
                        bb.insts.push(Inst::ICmp { dst: cond, ty: main_ty, op, lhs: a, rhs: b });
                    } else {
                        let imm = edge_consts[rng.range(edge_consts.len())] & main_ty.mask_u64();
                        bb.insts.push(Inst::ICmpImm { dst: cond, ty: main_ty, op, lhs: a, imm });
                    }
                    let tv = pool[rng.range(pool.len())];
                    let fv = pool[rng.range(pool.len())];
                    bb.insts.push(Inst::Select { dst, ty: main_ty, cond, tval: tv, fval: fv });
                    pool.push(dst);
                }
                4 => {
                    // ZExt/SExt -> I64 -> Trunc back to main_ty.
                    let wide = f.new_val(Ty::I64);
                    if main_ty == Ty::I64 {
                        bb.insts.push(Inst::Copy { dst: wide, ty: Ty::I64, src: a });
                    } else if rng.range(2) == 0 {
                        bb.insts.push(Inst::ZExt { dst: wide, dst_ty: Ty::I64, src_ty: main_ty, src: a });
                    } else {
                        bb.insts.push(Inst::SExt { dst: wide, dst_ty: Ty::I64, src_ty: main_ty, src: a });
                    }
                    let back = f.new_val(main_ty);
                    if main_ty == Ty::I64 {
                        bb.insts.push(Inst::Bitcast { dst: back, dst_ty: Ty::I64, src: wide });
                    } else {
                        bb.insts.push(Inst::Trunc { dst: back, dst_ty: main_ty, src_ty: Ty::I64, src: wide });
                    }
                    pool.push(back);
                }
                5 => {
                    let dst = f.new_val(main_ty);
                    bb.insts.push(Inst::Copy { dst, ty: main_ty, src: a });
                    pool.push(dst);
                }
                _ => {
                    // Explicit non-zero register-register UDiv/SDiv/URem/SRem via `b | 1` (odd & != -1 if masked).
                    let mask_val = f.new_val(main_ty);
                    let safe_rhs = f.new_val(main_ty);
                    let dst = f.new_val(main_ty);
                    let half_mask = (main_ty.mask_u64() >> 1).max(1);
                    bb.insts.push(Inst::IntBinImm {
                        dst: mask_val,
                        ty: main_ty,
                        op: IntBinOp::And,
                        lhs: b,
                        imm: half_mask,
                    });
                    bb.insts.push(Inst::IntBinImm {
                        dst: safe_rhs,
                        ty: main_ty,
                        op: IntBinOp::Or,
                        lhs: mask_val,
                        imm: 1,
                    });
                    let div_ops = [IntBinOp::UDiv, IntBinOp::SDiv, IntBinOp::URem, IntBinOp::SRem];
                    let op = div_ops[rng.range(div_ops.len())];
                    bb.insts.push(Inst::IntBin { dst, ty: main_ty, op, lhs: a, rhs: safe_rhs });
                    pool.push(dst);
                }
            }
        }

        let r0 = *pool.last().unwrap();
        if two_rets {
            let r1 = pool[pool.len().saturating_sub(2)];
            bb.term = Terminator::Ret(vec![
                (AbiReg::Gpr(0), main_ty, r0),
                (AbiReg::Gpr(1), main_ty, r1),
            ]);
        } else {
            bb.term = Terminator::Ret(vec![(AbiReg::Gpr(0), main_ty, r0)]);
        }
        f.blocks.push(bb);
        f.verify().unwrap();
        f
    }

    #[test]
    fn benchmark_parallel_pack_and_pipeline_16384_fns() {
        const N: usize = 16_384;
        let mut rng = Rng(0xA5A5_1320_BEEF_CAFE);
        let orig: Vec<SsaFn> = (0..N as u32).map(|i| build_random_small_fn(&mut rng, i)).collect();

        let mut ctx = MetalContext::empty().expect("MetalContext::empty");
        if !ctx.has_device() {
            return;
        }
        register(&mut ctx).unwrap();
        ctx.prewarm_all().unwrap();

        let mut scratch = ScratchBatch::default();
        // Cold pack allocates reusable unified-memory buffers once; warm pack does 0 MTLBuffer allocs.
        pack_small_fns_into(&ctx, &orig, &mut scratch).unwrap();
        let t_warm = Instant::now();
        pack_small_fns_into(&ctx, &orig, &mut scratch).unwrap();
        let warm_pack_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = dispatch_scratch_gpu(&mut ctx, &mut scratch).unwrap();
        assert_eq!(scratch.num_fns(), N);

        // Verify live `optimize_small_fns_pipeline` on `&mut [Option<SsaFn>]` (256 fns).
        let mut opt_fns: Vec<Option<SsaFn>> = orig[..256].iter().cloned().map(Some).collect();
        let mut cpu_fns: Vec<SsaFn> = orig[..256].to_vec();
        let pipe = optimize_small_fns_pipeline_with_min(&mut opt_fns, 16);
        let cpu_rep = optimize_small_fns_cpu(&mut cpu_fns);
        if gpu_batch_pipeline_enabled() {
            assert!(pipe.report.used_gpu);
            assert_eq!(pipe.report.eligible_fns, 256);
            assert_eq!(pipe.report.consts_folded, cpu_rep.consts_folded);
            assert_eq!(pipe.report.insts_killed, cpu_rep.insts_killed);
            assert_eq!(pipe.gpu_optimized.iter().filter(|&&b| b).count(), 256);
            assert_eq!(pipe.pure_complete.iter().filter(|&&b| b).count(), 256);
            for (g_opt, c) in opt_fns.iter().zip(&cpu_fns) {
                let g = g_opt.as_ref().unwrap();
                g.verify().unwrap();
                assert_eq!(g.blocks.len(), c.blocks.len());
                for (bg, bc) in g.blocks.iter().zip(&c.blocks) {
                    assert_eq!(bg.insts, bc.insts);
                    assert_eq!(bg.term, bc.term);
                }
            }
        }
        eprintln!(
            "[gpu_batch] W132 parallel warm ScratchBatch pack 16,384 fns: {warm_pack_ms:.2} ms | \
             GPU exec: {gpu_ms:.3} ms | pipeline 256-fn total: {:.2} ms",
            pipe.report.total_ms,
        );
    }

    #[test]
    fn arm64_gpu_codegen_2048_leaf_fns_live_map_jit_vs_emit_a64_and_interp() {
        use crate::emit_a64;
        use concorde_codegen::patch::sym_hash;

        const N: usize = 2048;
        let mut rng = Rng(0x2026_1229_0132_A640);
        let fns: Vec<SsaFn> = (0..N as u32).map(|i| build_random_leaf_codegen_fn(&mut rng, i, false)).collect();
        for f in &fns {
            assert!(is_codegen_leaf_eligible(f), "leaf fn {} must be eligible", f.name);
        }

        let host = MetalContext::host_only();
        let cpu_batch = pack_small_fns(&host, &fns).unwrap();
        let (cpu_out, cpu_ms) = codegen_batch_cpu(&host, &cpu_batch).unwrap();

        let mut ctx = MetalContext::empty().expect("MetalContext::empty");
        let (active_out, gpu_ms, used_gpu) = if ctx.has_device() {
            let gpu_batch = pack_small_fns(&ctx, &fns).unwrap();
            let (gpu_out, ms) = dispatch_arm64_codegen_gpu(&mut ctx, &gpu_batch).expect("arm64_codegen_small_fns");
            // 1. Assert 100.00% word-for-word ARM64 machine-code equality: Metal GPU == CPU oracle!
            assert_eq!(gpu_out.descs.as_slice(), cpu_out.descs.as_slice(), "FlatCodegenDesc GPU != CPU");
            for (i, d) in gpu_out.descs.as_slice().iter().enumerate() {
                if d.status == CODEGEN_STATUS_OK {
                    let s = d.word_off as usize;
                    let e = s + d.word_len as usize;
                    assert_eq!(
                        &gpu_out.words.as_slice()[s..e],
                        &cpu_out.words.as_slice()[s..e],
                        "fn {i} ARM64 machine words GPU != CPU"
                    );
                }
            }
            (gpu_out, ms, true)
        } else {
            (cpu_out, cpu_ms, false)
        };

        // 2. Load ALL GPU-compiled functions + CPU `emit_a64::compile_fn` functions LIVE into Apple M5 MAP_JIT!
        let (compiled, spilled, overflow, total_words) = unpack_codegen_results(
            &cpu_batch.orig_indices,
            cpu_batch.fns.as_slice(),
            cpu_batch.blocks.as_slice(),
            cpu_batch.insts.as_slice(),
            active_out.descs.as_slice(),
            active_out.words.as_slice(),
        );
        assert_eq!(overflow, 0, "no leaf fn should overflow MAX_CODEGEN_WORDS");
        assert!(compiled.len() >= N * 9 / 10, "expected >= 90% compiled without spill, got {}/{N}", compiled.len());

        // Deduplicate identical machine-code word slices before `JitImage::load` so `native.rs` ICF
        // never merges two test symbols away from `nlayout.order` (when GPU & `emit_a64` emit identical bytes!).
        let mut unique_words: std::collections::HashMap<Vec<u32>, usize> = std::collections::HashMap::new();
        let mut unique_names: Vec<String> = Vec::new();
        let mut unique_nfs: Vec<NativeFn> = Vec::new();
        let mut gpu_sym_hashes: Vec<u64> = Vec::with_capacity(compiled.len());
        let mut a64_sym_hashes: Vec<u64> = Vec::with_capacity(compiled.len());

        let mut intern_nf = |nf: NativeFn| -> u64 {
            if let Some(&id) = unique_words.get(&nf.words) {
                sym_hash(&unique_names[id])
            } else {
                let id = unique_nfs.len();
                let name = format!("_jit_u_{id}");
                let h = sym_hash(&name);
                unique_words.insert(nf.words.clone(), id);
                unique_names.push(name);
                unique_nfs.push(nf);
                h
            }
        };

        for &(idx, ref gpu_nf, _, _) in &compiled {
            gpu_sym_hashes.push(intern_nf(gpu_nf.clone()));
            let a64_nf = emit_a64::compile_fn(&fns[idx]).expect("emit_a64::compile_fn");
            a64_sym_hashes.push(intern_nf(a64_nf));
        }

        let jit_entries: Vec<(&str, NativeFn)> = unique_names
            .iter()
            .zip(unique_nfs)
            .map(|(n, nf)| (n.as_str(), nf))
            .collect();
        let mut jit = emit_a64::tests::load_native_jit(jit_entries);
        let test_inputs: [(u64, u64); 4] = [
            (0, 0),
            (1, 0xFFFF_FFFF_FFFF_FFFF),
            (0x1234_5678_9ABC_DEF0, 0x0F0F_F0F0_5555_AAAA),
            (42, 7),
        ];

        let mut checks = 0usize;
        for (k, &(idx, ..)) in compiled.iter().enumerate() {
            let f = &fns[idx];
            let ret_ty = match &f.blocks[0].term {
                Terminator::Ret(v) => v[0].1,
                _ => unreachable!(),
            };
            let mask = ret_ty.mask_u64();
            let hg = gpu_sym_hashes[k];
            let ha = a64_sym_hashes[k];
            for &(a0, a1) in &test_inputs {
                let got_gpu = jit.call_i64(hg, a0 as i64, a1 as i64).unwrap() as u64;
                let got_a64 = jit.call_i64(ha, a0 as i64, a1 as i64).unwrap() as u64;
                let ir_res = interp::run_with(f, &[a0, a1], 16, |_, _| {});
                let want = match ir_res.end {
                    interp::End::Ret(ref vs) => vs[0] & mask,
                    other => panic!("fn {idx} unexpected interp end: {other:?}"),
                };
                assert_eq!(
                    got_gpu, want,
                    "fn {idx} ({ret_ty:?}) GPU MAP_JIT mismatch on ({a0:#x}, {a1:#x}): gpu={got_gpu:#x} want={want:#x}"
                );
                assert_eq!(
                    got_gpu,
                    got_a64 & mask,
                    "fn {idx} ({ret_ty:?}) GPU MAP_JIT != emit_a64 MAP_JIT on ({a0:#x}, {a1:#x})"
                );
                checks += 1;
            }
        }
        eprintln!(
            "[gpu_batch] arm64_codegen_small_fns 2048-fn LIVE M5 MAP_JIT 100% BIT-EXACT! \
             compiled={}/{N} spilled={spilled} words={total_words} live_calls={checks} \
             (used_gpu={used_gpu}, {gpu_ms:.3} ms)",
            compiled.len(),
        );
    }

    #[test]
    fn arm64_gpu_codegen_hostile_edges_and_spill_fallback() {
        use crate::emit_a64;
        use concorde_codegen::patch::sym_hash;

        // 1. Register pressure > 20 simultaneous live vals (14 caller + 6 callee-saved) -> CODEGEN_STATUS_SPILL!
        let mut f_spill = SsaFn::new(0, "_spill_22".to_string());
        let p0 = f_spill.new_val(Ty::I64);
        let mut bb = Block::empty();
        bb.insts.push(Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        let mut live_vs = Vec::new();
        for k in 1..=22u64 {
            let v = f_spill.new_val(Ty::I64);
            bb.insts.push(Inst::IntBinImm { dst: v, ty: Ty::I64, op: IntBinOp::Add, lhs: p0, imm: k });
            live_vs.push(v);
        }
        let mut acc = live_vs[0];
        for &v in &live_vs[1..] {
            let nxt = f_spill.new_val(Ty::I64);
            bb.insts.push(Inst::IntBin { dst: nxt, ty: Ty::I64, op: IntBinOp::Xor, lhs: acc, rhs: v });
            acc = nxt;
        }
        bb.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc)]);
        f_spill.blocks.push(bb);
        f_spill.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_spill));

        // 2. 2-value return register swap cycle `(x0, x1) -> (x1, x0)`!
        let mut f_swap = SsaFn::new(1, "_swap_pair".to_string());
        let a = f_swap.new_val(Ty::I64);
        let b = f_swap.new_val(Ty::I64);
        let mut bb_sw = Block::empty();
        bb_sw.insts.push(Inst::Param { dst: a, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        bb_sw.insts.push(Inst::Param { dst: b, ty: Ty::I64, reg: AbiReg::Gpr(1) });
        bb_sw.term = Terminator::Ret(vec![
            (AbiReg::Gpr(0), Ty::I64, b),
            (AbiReg::Gpr(1), Ty::I64, a),
        ]);
        f_swap.blocks.push(bb_sw);
        f_swap.verify().unwrap();

        // 3. Dirty upper bits on I8 param: `clz(0) == 8`, `ror(x, 0) == x & 0xFF`, `sdiv(-128, 2) == -64`!
        let mut f_dirty_i8 = SsaFn::new(2, "_dirty_i8".to_string());
        let x8 = f_dirty_i8.new_val(Ty::I8);
        let y8 = f_dirty_i8.new_val(Ty::I8);
        let c_clz = f_dirty_i8.new_val(Ty::I8);
        let c_ror = f_dirty_i8.new_val(Ty::I8);
        let c_sum = f_dirty_i8.new_val(Ty::I8);
        let mut bb_d8 = Block::empty();
        bb_d8.insts.push(Inst::Param { dst: x8, ty: Ty::I8, reg: AbiReg::Gpr(0) });
        bb_d8.insts.push(Inst::Param { dst: y8, ty: Ty::I8, reg: AbiReg::Gpr(1) });
        bb_d8.insts.push(Inst::IntUn { dst: c_clz, ty: Ty::I8, op: IntUnOp::Clz, src: x8 });
        bb_d8.insts.push(Inst::IntBin { dst: c_ror, ty: Ty::I8, op: IntBinOp::Ror, lhs: y8, rhs: x8 });
        bb_d8.insts.push(Inst::IntBin { dst: c_sum, ty: Ty::I8, op: IntBinOp::Add, lhs: c_clz, rhs: c_ror });
        bb_d8.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I8, c_sum)]);
        f_dirty_i8.blocks.push(bb_d8);
        f_dirty_i8.verify().unwrap();

        let all = vec![f_spill, f_swap, f_dirty_i8];
        let mut ctx = MetalContext::empty().unwrap_or_else(|_| MetalContext::host_only());
        let batch = pack_small_fns(&ctx, &all).unwrap();
        let (out, _) = if ctx.has_device() {
            dispatch_arm64_codegen_gpu(&mut ctx, &batch).unwrap()
        } else {
            codegen_batch_cpu(&ctx, &batch).unwrap()
        };
        let descs = out.descs.as_slice();
        assert_eq!(descs[0].status, CODEGEN_STATUS_SPILL, "16 live vals must cleanly spill-fallback");
        assert_eq!(descs[1].status, CODEGEN_STATUS_OK, "swap pair must compile");
        assert_eq!(descs[2].status, CODEGEN_STATUS_OK, "dirty i8 must compile");

        let (compiled, spilled, overflow, _) = unpack_codegen_results(
            &batch.orig_indices,
            batch.fns.as_slice(),
            batch.blocks.as_slice(),
            batch.insts.as_slice(),
            descs,
            out.words.as_slice(),
        );
        assert_eq!(spilled, 1);
        assert_eq!(overflow, 0);
        assert_eq!(compiled.len(), 2);

        let mut jit = emit_a64::tests::load_native_jit(vec![
            ("_swap_pair", compiled[0].1.clone()),
            ("_dirty_i8", compiled[1].1.clone()),
        ]);

        // Live hardware call for 2-register swap pair `(x0, x1) -> (x1, x0)`.
        #[repr(C)]
        #[derive(Debug, PartialEq, Eq)]
        struct Pair(u64, u64);
        let addr = jit.fn_addr(sym_hash("_swap_pair")).expect("swap addr");
        // SAFETY: `addr` points to valid executable AAPCS64 machine code emitted by `arm64_codegen_small_fns`.
        let swap_fn: extern "C" fn(u64, u64) -> Pair = unsafe { std::mem::transmute(addr as usize) };
        assert_eq!(
            swap_fn(0x1111_2222_3333_4444, 0xAAAA_BBBB_CCCC_DDDD),
            Pair(0xAAAA_BBBB_CCCC_DDDD, 0x1111_2222_3333_4444),
        );

        // Live hardware call with dirty upper 56 bits in x0 (low=0 -> clz=8) & x1 (low=0xA5, ror 0 = 0xA5).
        let got_d8 = jit
            .call_i64(sym_hash("_dirty_i8"), 0xDEAD_BEEF_CAFE_0000u64 as i64, 0xFFFF_FFFF_FFFF_FFA5u64 as i64)
            .unwrap() as u64;
        assert_eq!(got_d8, (8u64 + 0xA5u64) & 0xFF, "dirty upper bits must not corrupt I8 clz/ror");
    }

    #[test]
    fn benchmark_16384_leaf_fns_arm64_gpu_codegen_m5_throughput() {
        const N: usize = 16_384;
        let mut rng = Rng(0xC0DE_A640_2026_0132);
        let fns: Vec<SsaFn> = (0..N as u32).map(|i| build_random_leaf_codegen_fn(&mut rng, i, false)).collect();

        let mut ctx = MetalContext::empty().expect("MetalContext::empty");
        if !ctx.has_device() {
            return;
        }
        register(&mut ctx).unwrap();
        ctx.prewarm_all().unwrap();

        let gpu_batch = pack_small_fns(&ctx, &fns).unwrap();
        let (gpu_out, gpu_ms) = dispatch_arm64_codegen_gpu(&mut ctx, &gpu_batch).expect("16384 GPU codegen");

        let host = MetalContext::host_only();
        let cpu_batch = pack_small_fns(&host, &fns).unwrap();
        let (cpu_out, cpu_ms) = codegen_batch_cpu(&host, &cpu_batch).expect("16384 CPU codegen");

        assert_eq!(gpu_out.descs.as_slice(), cpu_out.descs.as_slice(), "16384-fn codegen descs GPU != CPU");
        let mut compiled = 0usize;
        let mut total_words = 0u64;
        for (i, d) in gpu_out.descs.as_slice().iter().enumerate() {
            if d.status == CODEGEN_STATUS_OK {
                compiled += 1;
                total_words += d.word_len as u64;
                let s = d.word_off as usize;
                let e = s + d.word_len as usize;
                assert_eq!(
                    &gpu_out.words.as_slice()[s..e],
                    &cpu_out.words.as_slice()[s..e],
                    "16384-fn codegen words mismatch at fn {i}"
                );
            }
        }

        let gpu_fns_per_ms = N as f64 / gpu_ms.max(1e-6);
        let cpu_fns_per_ms = N as f64 / cpu_ms.max(1e-6);
        eprintln!(
            "[gpu_batch] 16,384 leaf fns ARM64 GPU Codegen: {gpu_ms:.3} ms ({gpu_fns_per_ms:.0} fns/ms, \
             {total_words} ARM64 words, {compiled}/{N} compiled) | CPU 1T: {cpu_ms:.3} ms \
             ({cpu_fns_per_ms:.0} fns/ms) | speedup: {:.2}x",
            cpu_ms / gpu_ms.max(1e-6),
        );
    }

    #[test]
    fn pipeline_releases_gpu_lock_when_idle() {
        let mut rng = Rng(0x10C4_2026_1229_0132);
        let mut opt_fns: Vec<Option<SsaFn>> = (0..32u32)
            .map(|i| Some(build_random_leaf_codegen_fn(&mut rng, i, false)))
            .collect();

        // 1. Active GPU optimize batch must release `concorde-gpu.lock` before returning.
        let _ = optimize_small_fns_pipeline_with_min(&mut opt_fns, 16);
        assert!(concorde_gpu::lock_held().now.is_zero(), "optimize_small_fns_pipeline leaked concorde-gpu.lock");

        // 2. Active GPU codegen batch must release `concorde-gpu.lock` before returning.
        let cg = codegen_small_leaf_fns_pipeline_with_min(&opt_fns, |_| true, 16);
        assert!(concorde_gpu::lock_held().now.is_zero(), "codegen_small_leaf_fns_pipeline leaked concorde-gpu.lock");
        if gpu_codegen_pipeline_enabled() && cg.report.used_gpu {
            assert_eq!(cg.compiled.len(), 32);
        }

        // 3. Early return (`eligible < min_batch`) after lazy session init must also not hold the lock.
        let mut none_fns: Vec<Option<SsaFn>> = vec![None; 64];
        let _ = optimize_small_fns_pipeline_with_min(&mut none_fns, 16);
        assert!(concorde_gpu::lock_held().now.is_zero(), "early-return pipeline leaked concorde-gpu.lock");
    }

    #[test]
    fn async_overlap_begin_finish_and_prewarm_release_lock() {
        prewarm_async();

        let mut rng = Rng(0xA57C_0133_2026_1229);
        let mut fns: Vec<Option<SsaFn>> = Vec::with_capacity(64);
        let mut cpu_small: Vec<SsaFn> = Vec::with_capacity(48);
        for i in 0..48u32 {
            let f = build_random_small_fn(&mut rng, i);
            cpu_small.push(f.clone());
            fns.push(Some(f));
        }
        // Add 16 non-eligible functions (backedge loop -> skipped by GPU, owned by CPU in parallel!).
        for i in 48..64u32 {
            let mut f = SsaFn::new(i, format!("_loop_{i}"));
            let p0 = f.new_val(Ty::I64);
            f.params.push((AbiReg::Gpr(0), Ty::I64, p0));
            let mut b0 = Block::empty();
            b0.insts.push(Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) });
            b0.term = Terminator::Jump(BlockId(1));
            let mut b1 = Block::empty();
            b1.term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Eq,
                lhs: p0,
                imm: 0,
                then_bb: BlockId(2),
                else_bb: BlockId(1), // backedge -> not GPU-eligible
            };
            let mut b2 = Block::empty();
            b2.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, p0)]);
            f.blocks = vec![b0, b1, b2];
            assert!(!is_eligible(&f));
            fns.push(Some(f));
        }

        let cpu_rep = optimize_small_fns_cpu(&mut cpu_small);
        if let Some(in_flight) = begin_small_fns_gpu_with_min(&fns, 16) {
            assert_eq!(in_flight.num_fns(), 48);
            assert_eq!(in_flight.gpu_claimed().iter().filter(|&&b| b).count(), 48);
            assert!(in_flight.gpu_claimed()[..48].iter().all(|&b| b));
            assert!(in_flight.gpu_claimed()[48..].iter().all(|&b| !b));

            // Simulate concurrent Stage-3 CPU optimization on non-claimed functions while GPU runs!
            let mut cpu_touched = 0usize;
            for (fid, slot) in fns.iter_mut().enumerate() {
                if in_flight.gpu_claimed()[fid] {
                    continue;
                }
                if let Some(f) = slot.as_mut() {
                    f.verify().unwrap();
                    cpu_touched += 1;
                }
            }
            assert_eq!(cpu_touched, 16);

            let res = finish_small_fns_gpu(in_flight, &mut fns);
            assert!(concorde_gpu::lock_held().now.is_zero(), "finish_small_fns_gpu leaked lock");
            assert!(res.report.used_gpu);
            assert_eq!(res.report.eligible_fns, 48);
            assert_eq!(res.report.consts_folded, cpu_rep.consts_folded);
            assert_eq!(res.report.insts_killed, cpu_rep.insts_killed);
            for (idx, (g_opt, c)) in fns[..48].iter().zip(&cpu_small).enumerate() {
                let g = g_opt.as_ref().unwrap();
                g.verify().unwrap();
                assert_eq!(g.blocks.len(), c.blocks.len(), "fn {idx} block count mismatch");
                for (bg, bc) in g.blocks.iter().zip(&c.blocks) {
                    assert_eq!(bg.insts, bc.insts, "fn {idx} insts mismatch");
                    assert_eq!(bg.term, bc.term, "fn {idx} term mismatch");
                }
            }
        } else {
            assert!(concorde_gpu::lock_held().now.is_zero(), "skipped begin_small_fns_gpu leaked lock");
        }
    }

    fn build_random_multiblock_cfg_fn(rng: &mut Rng, id: u32) -> SsaFn {
        let tys = [Ty::I8, Ty::I16, Ty::I32, Ty::I64];
        let ty = tys[rng.range(tys.len())];
        let mut f = SsaFn::new(id, format!("_mb_cfg_{id}"));
        let p0 = f.new_val(ty);
        let p1 = f.new_val(ty);
        f.params.push((AbiReg::Gpr(0), ty, p0));
        f.params.push((AbiReg::Gpr(1), ty, p1));

        let ops = [IntBinOp::Add, IntBinOp::Sub, IntBinOp::Xor, IntBinOp::Or, IntBinOp::And];
        let cmps = [
            ICmpOp::Eq, ICmpOp::Ne, ICmpOp::ULt, ICmpOp::ULe, ICmpOp::UGt,
            ICmpOp::UGe, ICmpOp::SLt, ICmpOp::SLe, ICmpOp::SGt, ICmpOp::SGe,
        ];
        let kind = id % 3;

        if kind == 0 {
            // 4-block diamond: B0 -> (B1, B2) -> B3 with 2 Phis in B3.
            let mut b0 = Block::empty();
            b0.insts.push(Inst::Param { dst: p0, ty, reg: AbiReg::Gpr(0) });
            b0.insts.push(Inst::Param { dst: p1, ty, reg: AbiReg::Gpr(1) });
            let cmp = cmps[rng.range(cmps.len())];
            match rng.range(3) {
                0 => {
                    let c = f.new_val(Ty::I8);
                    b0.insts.push(Inst::ICmp { dst: c, ty, op: cmp, lhs: p0, rhs: p1 });
                    b0.term = Terminator::BrIf { cond: c, then_bb: BlockId(1), else_bb: BlockId(2) };
                }
                1 => {
                    b0.term = Terminator::BrICmp {
                        ty,
                        op: cmp,
                        lhs: p0,
                        rhs: p1,
                        then_bb: BlockId(1),
                        else_bb: BlockId(2),
                    };
                }
                _ => {
                    let imm = rng.next() & ty.mask_u64();
                    b0.term = Terminator::BrICmpImm {
                        ty,
                        op: cmp,
                        lhs: p0,
                        imm,
                        then_bb: BlockId(1),
                        else_bb: BlockId(2),
                    };
                }
            }

            let mut b1 = Block::empty();
            let v1a = f.new_val(ty);
            let v1b = f.new_val(ty);
            let op1 = ops[rng.range(ops.len())];
            b1.insts.push(Inst::IntBin { dst: v1a, ty, op: op1, lhs: p0, rhs: p1 });
            b1.insts.push(Inst::IntBinImm {
                dst: v1b,
                ty,
                op: IntBinOp::Add,
                lhs: v1a,
                imm: (rng.next() & 0xFF) | 1,
            });
            b1.term = Terminator::Jump(BlockId(3));

            let mut b2 = Block::empty();
            let v2a = f.new_val(ty);
            let v2b = f.new_val(ty);
            let op2 = ops[rng.range(ops.len())];
            b2.insts.push(Inst::IntBin { dst: v2a, ty, op: op2, lhs: p1, rhs: p0 });
            b2.insts.push(Inst::IntBinImm {
                dst: v2b,
                ty,
                op: IntBinOp::Xor,
                lhs: v2a,
                imm: (rng.next() & 0xFFF) | 3,
            });
            b2.term = Terminator::Jump(BlockId(3));

            let mut b3 = Block::empty();
            let phi0 = f.new_val(ty);
            let phi1 = f.new_val(ty);
            let res = f.new_val(ty);
            b3.phis.push(Phi {
                dst: phi0,
                ty,
                args: vec![(BlockId(1), v1a), (BlockId(2), v2a)],
            });
            b3.phis.push(Phi {
                dst: phi1,
                ty,
                args: vec![(BlockId(1), v1b), (BlockId(2), v2b)],
            });
            b3.insts.push(Inst::IntBin { dst: res, ty, op: IntBinOp::Add, lhs: phi0, rhs: phi1 });
            b3.term = Terminator::Ret(vec![(AbiReg::Gpr(0), ty, res)]);
            f.blocks = vec![b0, b1, b2, b3];
        } else if kind == 1 {
            // 3-block triangle with critical edge: B0 -> (B1, B2), B1 -> B2, Phi in B2 from (B0, B1).
            let mut b0 = Block::empty();
            b0.insts.push(Inst::Param { dst: p0, ty, reg: AbiReg::Gpr(0) });
            b0.insts.push(Inst::Param { dst: p1, ty, reg: AbiReg::Gpr(1) });
            let init = f.new_val(ty);
            b0.insts.push(Inst::IntBinImm {
                dst: init,
                ty,
                op: IntBinOp::Xor,
                lhs: p0,
                imm: (rng.next() & 0x3FF) + 5,
            });
            let cmp = cmps[rng.range(cmps.len())];
            b0.term = Terminator::BrICmp {
                ty,
                op: cmp,
                lhs: p0,
                rhs: p1,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            };

            let mut b1 = Block::empty();
            let modv = f.new_val(ty);
            b1.insts.push(Inst::IntBin { dst: modv, ty, op: ops[rng.range(ops.len())], lhs: init, rhs: p1 });
            b1.term = Terminator::Jump(BlockId(2));

            let mut b2 = Block::empty();
            let merged = f.new_val(ty);
            let fin = f.new_val(ty);
            b2.phis.push(Phi {
                dst: merged,
                ty,
                args: vec![(BlockId(0), init), (BlockId(1), modv)],
            });
            b2.insts.push(Inst::IntBin { dst: fin, ty, op: IntBinOp::Add, lhs: merged, rhs: p0 });
            b2.term = Terminator::Ret(vec![(AbiReg::Gpr(0), ty, fin)]);
            f.blocks = vec![b0, b1, b2];
        } else {
            // 4-block early-return cascade: B0 -> (B1=Ret, B2) -> (B3=Ret, Ret-in-B2).
            let mut b0 = Block::empty();
            b0.insts.push(Inst::Param { dst: p0, ty, reg: AbiReg::Gpr(0) });
            b0.insts.push(Inst::Param { dst: p1, ty, reg: AbiReg::Gpr(1) });
            b0.term = Terminator::BrICmpImm {
                ty,
                op: cmps[rng.range(cmps.len())],
                lhs: p0,
                imm: rng.next() & 0xFF,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            };

            let mut b1 = Block::empty();
            let r1 = f.new_val(ty);
            b1.insts.push(Inst::IntBinImm { dst: r1, ty, op: IntBinOp::Add, lhs: p1, imm: 17 });
            b1.term = Terminator::Ret(vec![(AbiReg::Gpr(0), ty, r1)]);

            let mut b2 = Block::empty();
            let t2 = f.new_val(ty);
            b2.insts.push(Inst::IntBin { dst: t2, ty, op: IntBinOp::Sub, lhs: p0, rhs: p1 });
            b2.term = Terminator::BrICmp {
                ty,
                op: cmps[rng.range(cmps.len())],
                lhs: t2,
                rhs: p1,
                then_bb: BlockId(3),
                else_bb: BlockId(3), // also tests degenerate same-target BrICmp!
            };

            let mut b3 = Block::empty();
            let r3 = f.new_val(ty);
            b3.insts.push(Inst::IntBinImm { dst: r3, ty, op: IntBinOp::Xor, lhs: t2, imm: 0x55 });
            b3.term = Terminator::Ret(vec![(AbiReg::Gpr(0), ty, r3)]);
            f.blocks = vec![b0, b1, b2, b3];
        }
        f.verify().unwrap();
        f
    }

    fn build_mem_leaf_fn(id: u32, ty: Ty, off: i32, scale: u8) -> SsaFn {
        // fn(buf: *mut u8, idx: u64) -> u64
        // Reads from `buf + 256 + off`, reads via `LoadIdx(buf, idx, scale)`, stores via `Store`
        // & `StoreIdx`, and computes a `PtrIdx` load to verify every memory addressing mode!
        let mut f = SsaFn::new(id, format!("_mem_leaf_{id}"));
        let base_in = f.new_val(Ty::Ptr);
        let idx = f.new_val(Ty::I64);
        f.params.push((AbiReg::Gpr(0), Ty::Ptr, base_in));
        f.params.push((AbiReg::Gpr(1), Ty::I64, idx));

        let mut b0 = Block::empty();
        b0.insts.push(Inst::Param { dst: base_in, ty: Ty::Ptr, reg: AbiReg::Gpr(0) });
        b0.insts.push(Inst::Param { dst: idx, ty: Ty::I64, reg: AbiReg::Gpr(1) });
        let mid = f.new_val(Ty::Ptr);
        let v_off = f.new_val(ty);
        let v_idx = f.new_val(ty);
        let sum = f.new_val(ty);
        let p_elem = f.new_val(Ty::Ptr);
        let v_back = f.new_val(ty);
        let res64 = f.new_val(Ty::I64);

        b0.insts.push(Inst::IntBinImm { dst: mid, ty: Ty::Ptr, op: IntBinOp::Add, lhs: base_in, imm: 512 });
        b0.insts.push(Inst::Load { dst: v_off, ty, ptr: mid, off });
        b0.insts.push(Inst::LoadIdx { dst: v_idx, ty, base: base_in, idx, scale });
        b0.insts.push(Inst::IntBin { dst: sum, ty, op: IntBinOp::Add, lhs: v_off, rhs: v_idx });
        b0.insts.push(Inst::Store { ty, ptr: mid, off, val: sum });
        b0.insts.push(Inst::StoreIdx { ty, base: base_in, idx, scale, val: sum });
        b0.insts.push(Inst::PtrIdx { dst: p_elem, base: base_in, idx, scale });
        b0.insts.push(Inst::Load { dst: v_back, ty, ptr: p_elem, off: 0 });
        if ty == Ty::I64 {
            b0.insts.push(Inst::Copy { dst: res64, ty: Ty::I64, src: v_back });
        } else {
            b0.insts.push(Inst::ZExt { dst: res64, dst_ty: Ty::I64, src_ty: ty, src: v_back });
        }
        b0.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, res64)]);
        f.blocks.push(b0);
        f.verify().unwrap();
        f
    }

    #[test]
    fn arm64_gpu_codegen_multiblock_diamonds_phis_and_mem_live_map_jit() {
        use crate::emit_a64;
        use concorde_codegen::patch::sym_hash;

        const N_CFG: usize = 512;
        let mut rng = Rng(0x2026_1229_0133_CF60);
        let mut fns: Vec<SsaFn> = (0..N_CFG as u32)
            .map(|i| build_random_multiblock_cfg_fn(&mut rng, i))
            .collect();

        // Add memory-op leaf functions covering I8/I16/I32/I64, u12/s9/negative/large offsets, scales 0..=4.
        let mem_specs: [(Ty, i32, u8); 12] = [
            (Ty::I8, 0, 0),
            (Ty::I8, -17, 1),
            (Ty::I8, 4100, 2),
            (Ty::I16, 16, 1),
            (Ty::I16, -64, 2),
            (Ty::I16, 5000, 3),
            (Ty::I32, 32, 2),
            (Ty::I32, -128, 3),
            (Ty::I32, -400, 4),
            (Ty::I64, 64, 3),
            (Ty::I64, -248, 3),
            (Ty::I64, 6144, 4),
        ];
        for (k, &(ty, off, scale)) in mem_specs.iter().enumerate() {
            fns.push(build_mem_leaf_fn((N_CFG + k) as u32, ty, off, scale));
        }
        let n_total = fns.len();
        for f in &fns {
            assert!(is_codegen_leaf_eligible(f), "fn {} must be eligible", f.name);
        }

        let host = MetalContext::host_only();
        let cpu_batch = pack_small_fns(&host, &fns).unwrap();
        let (cpu_out, cpu_ms) = codegen_batch_cpu(&host, &cpu_batch).unwrap();

        let mut ctx = MetalContext::empty().expect("MetalContext::empty");
        let (active_out, gpu_ms, used_gpu) = if ctx.has_device() {
            let gpu_batch = pack_small_fns(&ctx, &fns).unwrap();
            let (gpu_out, ms) = dispatch_arm64_codegen_gpu(&mut ctx, &gpu_batch).expect("arm64_codegen_small_fns");
            assert_eq!(gpu_out.descs.as_slice(), cpu_out.descs.as_slice(), "multiblock+mem descs GPU != CPU");
            for (i, d) in gpu_out.descs.as_slice().iter().enumerate() {
                assert_eq!(d.status, CODEGEN_STATUS_OK, "fn {i} ({}) failed codegen: {d:?}", fns[i].name);
                let s = d.word_off as usize;
                let e = s + d.word_len as usize;
                assert_eq!(
                    &gpu_out.words.as_slice()[s..e],
                    &cpu_out.words.as_slice()[s..e],
                    "fn {i} ({}) machine words GPU != CPU",
                    fns[i].name
                );
            }
            (gpu_out, ms, true)
        } else {
            (cpu_out, cpu_ms, false)
        };

        let (compiled, spilled, overflow, total_words) = unpack_codegen_results(
            &cpu_batch.orig_indices,
            cpu_batch.fns.as_slice(),
            cpu_batch.blocks.as_slice(),
            cpu_batch.insts.as_slice(),
            active_out.descs.as_slice(),
            active_out.words.as_slice(),
        );
        assert_eq!(spilled, 0);
        assert_eq!(overflow, 0);
        assert_eq!(compiled.len(), n_total);

        let mut unique_words: std::collections::HashMap<Vec<u32>, usize> = std::collections::HashMap::new();
        let mut unique_names: Vec<String> = Vec::new();
        let mut unique_nfs: Vec<NativeFn> = Vec::new();
        let mut gpu_hashes: Vec<u64> = vec![0u64; n_total];
        let mut a64_hashes: Vec<u64> = vec![0u64; n_total];
        let mut intern_nf = |nf: NativeFn| -> u64 {
            if let Some(&id) = unique_words.get(&nf.words) {
                sym_hash(&unique_names[id])
            } else {
                let id = unique_nfs.len();
                let name = format!("_w133_jit_{id}");
                let h = sym_hash(&name);
                unique_words.insert(nf.words.clone(), id);
                unique_names.push(name);
                unique_nfs.push(nf);
                h
            }
        };
        for &(idx, ref gpu_nf, _, _) in &compiled {
            gpu_hashes[idx] = intern_nf(gpu_nf.clone());
            a64_hashes[idx] = intern_nf(emit_a64::compile_fn(&fns[idx]).expect("emit_a64"));
        }

        let entries: Vec<(&str, NativeFn)> = unique_names
            .iter()
            .zip(unique_nfs)
            .map(|(n, nf)| (n.as_str(), nf))
            .collect();
        let mut jit = emit_a64::tests::load_native_jit(entries);

        // 1. Verify all 512 randomized multi-block diamonds / triangles / early-returns live on M5 MAP_JIT!
        let inputs: [(u64, u64); 5] = [
            (0, 0),
            (1, 2),
            (0xFFFF_FFFF_FFFF_FFFF, 7),
            (0x8000_0000_0000_0000, 0x7FFF_FFFF_FFFF_FFFF),
            (0x1357_9BDF_2468_ACE0, 0x0246_8ACE_1357_9BDF),
        ];
        let mut cfg_checks = 0usize;
        for idx in 0..N_CFG {
            let f = &fns[idx];
            let ret_ty = f.params[0].1;
            let mask = ret_ty.mask_u64();
            for &(a0, a1) in &inputs {
                let got_gpu = jit.call_i64(gpu_hashes[idx], a0 as i64, a1 as i64).unwrap() as u64;
                let got_a64 = jit.call_i64(a64_hashes[idx], a0 as i64, a1 as i64).unwrap() as u64;
                let want = match interp::run_with(f, &[a0, a1], 16, |_, _| {}).end {
                    interp::End::Ret(ref vs) => vs[0] & mask,
                    other => panic!("fn {idx} unexpected interp end: {other:?}"),
                };
                assert_eq!(got_gpu, want, "fn {idx} ({}) GPU != interp on ({a0:#x}, {a1:#x})", f.name);
                assert_eq!(got_gpu, got_a64 & mask, "fn {idx} ({}) GPU != emit_a64", f.name);
                cfg_checks += 1;
            }
        }

        // 2. Verify all 12 memory-op functions live on M5 MAP_JIT (both return value AND mutated buffer)!
        let mut mem_checks = 0usize;
        for k in 0..mem_specs.len() {
            let idx = N_CFG + k;
            let mut buf_gpu = vec![0u8; 8192];
            for (bi, b) in buf_gpu.iter_mut().enumerate() {
                *b = ((bi.wrapping_mul(37) ^ (bi >> 3) ^ k) & 0xFF) as u8;
            }
            let mut buf_a64 = buf_gpu.clone();
            let g_addr = jit.fn_addr(gpu_hashes[idx]).unwrap();
            let a_addr = jit.fn_addr(a64_hashes[idx]).unwrap();
            // SAFETY: both addresses are valid executable AAPCS64 machine code for `fn(*mut u8, u64) -> u64`.
            let g_fn: extern "C" fn(*mut u8, u64) -> u64 = unsafe { std::mem::transmute(g_addr as usize) };
            let a_fn: extern "C" fn(*mut u8, u64) -> u64 = unsafe { std::mem::transmute(a_addr as usize) };
            for test_idx in [0u64, 3, 7, 15] {
                let r_gpu = g_fn(buf_gpu.as_mut_ptr(), test_idx);
                let r_a64 = a_fn(buf_a64.as_mut_ptr(), test_idx);
                assert_eq!(r_gpu, r_a64, "mem fn {k} ({:?}) ret mismatch on idx={test_idx}", mem_specs[k]);
                assert_eq!(buf_gpu, buf_a64, "mem fn {k} ({:?}) memory state mismatch", mem_specs[k]);
                mem_checks += 1;
            }
        }

        eprintln!(
            "[gpu_batch] W133 1..=4-block CFG + Phi + Mem LIVE M5 MAP_JIT 100% BIT-EXACT! \
             fns={n_total} words={total_words} cfg_calls={cfg_checks} mem_calls={mem_checks} \
             (used_gpu={used_gpu}, {gpu_ms:.3} ms)"
        );
    }

    #[test]
    fn arm64_gpu_codegen_w134_8block_topo_dense_vals_trace_alloc_madd_atomics_live_map_jit() {
        use crate::emit_a64;
        use concorde_codegen::patch::sym_hash;

        // 0. Module-size prewarm gate + zero-GPU-lock early return below `MIN_PIPELINE_BATCH`.
        concorde_gpu::release_lock_when_idle();
        prewarm_async_for_module(1500);
        let small_nones: Vec<Option<SsaFn>> = vec![None; 64];
        assert!(begin_small_fns_gpu(&small_nones).is_none());
        assert!(concorde_gpu::lock_held().now.is_zero(), "below-threshold begin leaked lock");

        // 1. Out-of-order 8-block acyclic CFG (with unreachable dead block 7) + 180 dead unused
        //    Vals (`f.val_ty.len() > 200`, compacted to <= 64 dense vals!) + Phis across reordered blocks!
        let mut f_8blk = SsaFn::new(0, "_w134_8blk_topo".to_string());
        for _ in 0..180 {
            let _dead = f_8blk.new_val(Ty::I64);
        }
        let p0 = f_8blk.new_val(Ty::I64);
        let p1 = f_8blk.new_val(Ty::I64);
        f_8blk.params.push((AbiReg::Gpr(0), Ty::I64, p0));
        f_8blk.params.push((AbiReg::Gpr(1), Ty::I64, p1));
        assert!(f_8blk.val_ty.len() > 180);

        // Scrambled BlockIds: 0 -> (6, 4); 6 -> (2, 5); 4 -> (5, 3); 2 -> 1; 5 -> 1; 3 -> 1; 7 dead!
        let mut b0 = Block::empty();
        b0.insts.push(Inst::Const { dst: f_8blk.new_val(Ty::I64), ty: Ty::I64, val: 99 }); // before Param!
        b0.insts.push(Inst::Param { dst: p0, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        b0.insts.push(Inst::Param { dst: p1, ty: Ty::I64, reg: AbiReg::Gpr(1) });
        b0.term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: p0,
            imm: 100,
            then_bb: BlockId(6),
            else_bb: BlockId(4),
        };

        let mut b6 = Block::empty();
        let v6 = f_8blk.new_val(Ty::I64);
        b6.insts.push(Inst::MAdd { dst: v6, ty: Ty::I64, lhs: p0, rhs: p1, acc: p0, is_sub: false });
        b6.term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: p1,
            imm: 0,
            then_bb: BlockId(2),
            else_bb: BlockId(5),
        };

        let mut b4 = Block::empty();
        let v4 = f_8blk.new_val(Ty::I64);
        b4.insts.push(Inst::MAdd { dst: v4, ty: Ty::I64, lhs: p0, rhs: p1, acc: p1, is_sub: true });
        b4.term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::UGt,
            lhs: p0,
            rhs: p1,
            then_bb: BlockId(5),
            else_bb: BlockId(3),
        };

        let mut b2 = Block::empty();
        let v2 = f_8blk.new_val(Ty::I64);
        b2.insts.push(Inst::IntBinImm { dst: v2, ty: Ty::I64, op: IntBinOp::Add, lhs: v6, imm: 11 });
        b2.term = Terminator::Jump(BlockId(1));

        let mut b5 = Block::empty();
        let phi5 = f_8blk.new_val(Ty::I64);
        let v5 = f_8blk.new_val(Ty::I64);
        b5.phis.push(Phi { dst: phi5, ty: Ty::I64, args: vec![(BlockId(6), v6), (BlockId(4), v4)] });
        b5.insts.push(Inst::IntBinImm { dst: v5, ty: Ty::I64, op: IntBinOp::Xor, lhs: phi5, imm: 0x5A });
        b5.term = Terminator::Jump(BlockId(1));

        let mut b3 = Block::empty();
        let v3 = f_8blk.new_val(Ty::I64);
        b3.insts.push(Inst::IntBinImm { dst: v3, ty: Ty::I64, op: IntBinOp::Sub, lhs: v4, imm: 7 });
        b3.term = Terminator::Jump(BlockId(1));

        let mut b1 = Block::empty();
        let phi1 = f_8blk.new_val(Ty::I64);
        b1.phis.push(Phi {
            dst: phi1,
            ty: Ty::I64,
            args: vec![(BlockId(2), v2), (BlockId(5), v5), (BlockId(3), v3)],
        });
        b1.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, phi1)]);

        let mut b7 = Block::empty(); // Unreachable dead block!
        b7.term = Terminator::Trap;

        f_8blk.blocks = vec![b0, b1, b2, b3, b4, b5, b6, b7];
        f_8blk.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_8blk));

        // 2. Empty void function (`f.val_ty.len() == 0`) -> 1-word `ret`!
        let mut f_void = SsaFn::new(1, "_w134_void".to_string());
        let mut bv = Block::empty();
        bv.term = Terminator::Ret(vec![]);
        f_void.blocks = vec![bv];
        f_void.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_void));

        // 3. `AtomicLoad` + `AtomicStore` + `Fence` + `Prefetch` + `MAdd(I32)`.
        let mut f_atom = SsaFn::new(2, "_w134_atom".to_string());
        let a_ptr = f_atom.new_val(Ty::Ptr);
        let a_val = f_atom.new_val(Ty::I64);
        f_atom.params.push((AbiReg::Gpr(0), Ty::Ptr, a_ptr));
        f_atom.params.push((AbiReg::Gpr(1), Ty::I64, a_val));
        let mut ba = Block::empty();
        let old = f_atom.new_val(Ty::I64);
        let c3 = f_atom.new_val(Ty::I64);
        let next = f_atom.new_val(Ty::I64);
        ba.insts.extend([
            Inst::Param { dst: a_ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: a_val, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Prefetch { ptr: a_ptr, off: 0, write: true, locality: 3 },
            Inst::AtomicLoad { dst: old, ty: Ty::I64, ord: AtomicOrd::Acquire, ptr: a_ptr },
            Inst::Fence { ord: AtomicOrd::Acquire },
            Inst::Const { dst: c3, ty: Ty::I64, val: 3 },
            Inst::MAdd { dst: next, ty: Ty::I64, lhs: old, rhs: c3, acc: a_val, is_sub: false },
            Inst::AtomicStore { ty: Ty::I64, ord: AtomicOrd::Release, ptr: a_ptr, val: next },
            Inst::Fence { ord: AtomicOrd::Release },
        ]);
        ba.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, next)]);
        f_atom.blocks = vec![ba];
        f_atom.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_atom));

        // 4. `trace_alloc` custom GPR ABI (`Param` in x5, x8 -> swap-return in x8, x5!).
        let mut f_ta = SsaFn::new(3, "_w134_ta_custom_regs".to_string());
        let ta0 = f_ta.new_val(Ty::I64);
        let ta1 = f_ta.new_val(Ty::I64);
        f_ta.params.push((AbiReg::Gpr(5), Ty::I64, ta0));
        f_ta.params.push((AbiReg::Gpr(8), Ty::I64, ta1));
        let mut bta = Block::empty();
        let s0 = f_ta.new_val(Ty::I64);
        bta.insts.extend([
            Inst::Param { dst: ta0, ty: Ty::I64, reg: AbiReg::Gpr(5) },
            Inst::Param { dst: ta1, ty: Ty::I64, reg: AbiReg::Gpr(8) },
            Inst::IntBinImm { dst: s0, ty: Ty::I64, op: IntBinOp::Add, lhs: ta0, imm: 5 },
        ]);
        bta.term = Terminator::Ret(vec![
            (AbiReg::Gpr(8), Ty::I64, s0),
            (AbiReg::Gpr(5), Ty::I64, ta1),
        ]);
        f_ta.blocks = vec![bta];
        f_ta.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_ta));

        let fns = vec![f_8blk, f_void, f_atom, f_ta];
        let host = MetalContext::host_only();
        let cpu_batch = pack_codegen_fns(&host, &fns).unwrap();
        let (cpu_out, _) = codegen_batch_cpu(&host, &cpu_batch).unwrap();

        let mut ctx = MetalContext::empty().expect("MetalContext::empty");
        let (active_out, used_gpu) = if ctx.has_device() {
            let gpu_batch = pack_codegen_fns(&ctx, &fns).unwrap();
            let (gpu_out, _) = dispatch_arm64_codegen_gpu(&mut ctx, &gpu_batch).expect("W134 GPU codegen");
            assert_eq!(gpu_out.descs.as_slice(), cpu_out.descs.as_slice(), "W134 descs GPU != CPU");
            for (i, d) in gpu_out.descs.as_slice().iter().enumerate() {
                assert_eq!(d.status, CODEGEN_STATUS_OK, "fn {i} failed codegen: {d:?}");
                let s = d.word_off as usize;
                let e = s + d.word_len as usize;
                assert_eq!(
                    &gpu_out.words.as_slice()[s..e],
                    &cpu_out.words.as_slice()[s..e],
                    "W134 fn {i} words GPU != CPU"
                );
            }
            (gpu_out, true)
        } else {
            (cpu_out, false)
        };

        let (compiled, spilled, overflow, _) = unpack_codegen_results(
            &cpu_batch.orig_indices,
            cpu_batch.fns.as_slice(),
            cpu_batch.blocks.as_slice(),
            cpu_batch.insts.as_slice(),
            active_out.descs.as_slice(),
            active_out.words.as_slice(),
        );
        assert_eq!(spilled, 0);
        assert_eq!(overflow, 0);
        assert_eq!(compiled.len(), 4);
        assert_eq!(compiled[1].1.words, vec![0xD65F_03C0], "void fn must emit 1-word ret");

        // Live Apple M5 Pro MAP_JIT verification for 8-block topo + dense vals, void, and atomics!
        let a64_8blk = emit_a64::compile_fn(&fns[0]).expect("emit_a64 8blk");
        let a64_atom = emit_a64::compile_fn(&fns[2]).expect("emit_a64 atom");
        let mut jit = emit_a64::tests::load_native_jit(vec![
            ("_g_8blk", compiled[0].1.clone()),
            ("_a_8blk", a64_8blk),
            ("_g_void", compiled[1].1.clone()),
            ("_g_atom", compiled[2].1.clone()),
            ("_a_atom", a64_atom),
        ]);

        for &(x, y) in &[(0u64, 0u64), (50, 0), (50, 7), (200, 10), (100, 300), (999, 999)] {
            let g = jit.call_i64(sym_hash("_g_8blk"), x as i64, y as i64).unwrap() as u64;
            let a = jit.call_i64(sym_hash("_a_8blk"), x as i64, y as i64).unwrap() as u64;
            let want = match interp::run_with(&fns[0], &[x, y], 16, |_, _| {}).end {
                interp::End::Ret(ref vs) => vs[0],
                other => panic!("unexpected interp end: {other:?}"),
            };
            assert_eq!(g, want, "8blk GPU != interp on ({x}, {y})");
            assert_eq!(g, a, "8blk GPU != emit_a64 on ({x}, {y})");
        }

        let void_fn: extern "C" fn() =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_g_void")).unwrap() as usize) };
        void_fn();

        let g_atom_fn: extern "C" fn(*mut u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_g_atom")).unwrap() as usize) };
        let a_atom_fn: extern "C" fn(*mut u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_a_atom")).unwrap() as usize) };
        let mut cell_g = 41u64;
        let mut cell_a = 41u64;
        let rg = g_atom_fn(&mut cell_g as *mut u64, 19);
        let ra = a_atom_fn(&mut cell_a as *mut u64, 19);
        assert_eq!(rg, 41 * 3 + 19);
        assert_eq!(rg, ra);
        assert_eq!(cell_g, cell_a);
        eprintln!(
            "[gpu_batch] W134 8-blk topo + dense vals + void + trace_alloc + MAdd + Atomics \
             LIVE M5 MAP_JIT PASS (used_gpu={used_gpu})!"
        );
    }

    #[test]
    fn arm64_gpu_codegen_w135_sret_slots_multiret_16blk_globals_live_map_jit() {
        use crate::emit_a64;
        use crate::ir::StackSlot;
        use concorde_codegen::patch::sym_hash;

        // 1. `sret` leaf function with an unreferenced non-dead slot (must emit `frame_bytes == 0`).
        let mut f_sret = SsaFn::new(0, "_w135_sret_unused_slot".to_string());
        f_sret.has_sret = true;
        f_sret.slots.push(StackSlot { size: 32, align: 8, orig_off: 0, escaped: false, dead: false });
        let sp0 = f_sret.new_val(Ty::Ptr);
        let sx = f_sret.new_val(Ty::I64);
        let sy = f_sret.new_val(Ty::I64);
        f_sret.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, sp0),
            (AbiReg::Gpr(1), Ty::I64, sx),
            (AbiReg::Gpr(2), Ty::I64, sy),
        ]);
        let ssum = f_sret.new_val(Ty::I64);
        let sdiff = f_sret.new_val(Ty::I64);
        let mut bsret = Block::empty();
        bsret.insts.extend([
            Inst::Param { dst: sp0, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: sx, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: sy, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::IntBin { dst: ssum, ty: Ty::I64, op: IntBinOp::Add, lhs: sx, rhs: sy },
            Inst::IntBin { dst: sdiff, ty: Ty::I64, op: IntBinOp::Sub, lhs: sx, rhs: sy },
            Inst::Store { ty: Ty::I64, ptr: sp0, off: 0, val: ssum },
            Inst::Store { ty: Ty::I64, ptr: sp0, off: 8, val: sdiff },
        ]);
        bsret.term = Terminator::Ret(vec![]);
        f_sret.blocks.push(bsret);
        f_sret.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_sret));

        // 2. Frameless local stack slots (`StackAddr`, `SlotStore`, `SlotLoad`, incl. unaligned > 255B offset!).
        let mut f_slots = SsaFn::new(1, "_w135_frameless_slots".to_string());
        let s_pad = SlotId(0);
        let s_pair = SlotId(1);
        let s_unaligned = SlotId(2);
        f_slots.slots.push(StackSlot { size: 260, align: 1, orig_off: 0, escaped: false, dead: false });
        f_slots.slots.push(StackSlot { size: 16, align: 8, orig_off: 264, escaped: true, dead: false });
        f_slots.slots.push(StackSlot { size: 17, align: 1, orig_off: 280, escaped: false, dead: false });
        let fa = f_slots.new_val(Ty::I64);
        let fb = f_slots.new_val(Ty::I64);
        f_slots.params.extend([(AbiReg::Gpr(0), Ty::I64, fa), (AbiReg::Gpr(1), Ty::I64, fb)]);
        let p_pair = f_slots.new_val(Ty::Ptr);
        let p_pad = f_slots.new_val(Ty::Ptr);
        let l0 = f_slots.new_val(Ty::I64);
        let l1 = f_slots.new_val(Ty::I64);
        let l2 = f_slots.new_val(Ty::I64);
        let l3 = f_slots.new_val(Ty::I8);
        let l3_64 = f_slots.new_val(Ty::I64);
        let t0 = f_slots.new_val(Ty::I64);
        let t1 = f_slots.new_val(Ty::I64);
        let t2 = f_slots.new_val(Ty::I64);
        let fb8 = f_slots.new_val(Ty::I8);
        let mut bsl = Block::empty();
        bsl.insts.extend([
            Inst::Param { dst: fa, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: fb, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: p_pad, slot: s_pad, off: 0 },
            Inst::Trunc { dst: fb8, dst_ty: Ty::I8, src_ty: Ty::I64, src: fb },
            Inst::Store { ty: Ty::I8, ptr: p_pad, off: 0, val: fb8 },
            Inst::SlotStore { ty: Ty::I64, slot: s_pair, off: 0, val: fa },
            Inst::SlotStore { ty: Ty::I64, slot: s_pair, off: 8, val: fb },
            Inst::SlotStore { ty: Ty::I64, slot: s_unaligned, off: 3, val: fa }, // unaligned offset > 255B!
            Inst::StackAddr { dst: p_pair, slot: s_pair, off: 8 },
            Inst::Load { dst: l1, ty: Ty::I64, ptr: p_pair, off: 0 },
            Inst::SlotLoad { dst: l0, ty: Ty::I64, slot: s_pair, off: 0 },
            Inst::SlotLoad { dst: l2, ty: Ty::I64, slot: s_unaligned, off: 3 },
            Inst::SlotLoad { dst: l3, ty: Ty::I8, slot: s_pad, off: 0 },
            Inst::ZExt { dst: l3_64, dst_ty: Ty::I64, src_ty: Ty::I8, src: l3 },
            Inst::IntBin { dst: t0, ty: Ty::I64, op: IntBinOp::Add, lhs: l0, rhs: l1 },
            Inst::IntBin { dst: t1, ty: Ty::I64, op: IntBinOp::Xor, lhs: t0, rhs: l2 },
            Inst::IntBin { dst: t2, ty: Ty::I64, op: IntBinOp::Add, lhs: t1, rhs: l3_64 },
        ]);
        bsl.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, t2)]);
        f_slots.blocks.push(bsl);
        f_slots.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_slots));

        // 3. Multi-GPR `Ret(4)` 4-cycle permutation `(x0<-x1, x1<-x2, x2<-x3, x3<-x0)` + `Ret(8)` 2-cycles + broadcast!
        let mut f_ret4 = SsaFn::new(2, "_w135_ret4_cycle".to_string());
        let r0 = f_ret4.new_val(Ty::I64);
        let r1 = f_ret4.new_val(Ty::I64);
        let r2 = f_ret4.new_val(Ty::I64);
        let r3 = f_ret4.new_val(Ty::I64);
        f_ret4.params.extend([
            (AbiReg::Gpr(0), Ty::I64, r0),
            (AbiReg::Gpr(1), Ty::I64, r1),
            (AbiReg::Gpr(2), Ty::I64, r2),
            (AbiReg::Gpr(3), Ty::I64, r3),
        ]);
        let mut br4 = Block::empty();
        br4.insts.extend([
            Inst::Param { dst: r0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: r1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: r2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::Param { dst: r3, ty: Ty::I64, reg: AbiReg::Gpr(3) },
        ]);
        br4.term = Terminator::Ret(vec![
            (AbiReg::Gpr(0), Ty::I64, r1),
            (AbiReg::Gpr(1), Ty::I64, r2),
            (AbiReg::Gpr(2), Ty::I64, r3),
            (AbiReg::Gpr(3), Ty::I64, r0),
        ]);
        f_ret4.blocks.push(br4);
        f_ret4.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_ret4));

        let mut f_ret8 = SsaFn::new(3, "_w135_ret8_cycles_broadcast".to_string());
        let q_tys = [Ty::I64, Ty::I64, Ty::I64, Ty::I64, Ty::I8, Ty::I16];
        let q: Vec<Val> = q_tys.iter().map(|&t| f_ret8.new_val(t)).collect();
        for (i, (&v, &t)) in q.iter().zip(&q_tys).enumerate() {
            f_ret8.params.push((AbiReg::Gpr(i as u8), t, v));
        }
        let mut br8 = Block::empty();
        for (i, (&v, &t)) in q.iter().zip(&q_tys).enumerate() {
            br8.insts.push(Inst::Param { dst: v, ty: t, reg: AbiReg::Gpr(i as u8) });
        }
        // Two disjoint swaps (0<->1, 2<->3), a self-dest + broadcast (4<-4, 6<-4), plus (5<-5, 7<-0)!
        br8.term = Terminator::Ret(vec![
            (AbiReg::Gpr(0), Ty::I64, q[1]),
            (AbiReg::Gpr(1), Ty::I64, q[0]),
            (AbiReg::Gpr(2), Ty::I64, q[3]),
            (AbiReg::Gpr(3), Ty::I64, q[2]),
            (AbiReg::Gpr(4), Ty::I8, q[4]),
            (AbiReg::Gpr(5), Ty::I16, q[5]),
            (AbiReg::Gpr(6), Ty::I8, q[4]),
            (AbiReg::Gpr(7), Ty::I64, q[0]),
        ]);
        f_ret8.blocks.push(br8);
        f_ret8.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_ret8));

        // 4. 16-block scrambled acyclic CFG with > 70 live dense Vals (tests MAX_CG_BLOCKS=16, MAX_CG_VALS=128)!
        let mut f_16b = SsaFn::new(4, "_w135_16blk_70vals".to_string());
        let x0 = f_16b.new_val(Ty::I64);
        let x1 = f_16b.new_val(Ty::I64);
        f_16b.params.extend([(AbiReg::Gpr(0), Ty::I64, x0), (AbiReg::Gpr(1), Ty::I64, x1)]);
        // Chain of 5 diamonds (1 + 5*3 = 16 blocks total: entry + 5*(then, else, join)) with scrambled IDs!
        let mut blocks_16 = vec![Block::empty(); 16];
        // Permute block indices 1..=15 so BlockIds are thoroughly out-of-order!
        let bid = |step: usize| -> BlockId {
            const PERM: [u32; 16] = [0, 15, 7, 11, 3, 14, 6, 10, 2, 13, 5, 9, 1, 12, 4, 8];
            BlockId(PERM[step])
        };
        let mut cur_v = x0;
        {
            let e = &mut blocks_16[bid(0).index()];
            e.insts.push(Inst::Param { dst: x0, ty: Ty::I64, reg: AbiReg::Gpr(0) });
            e.insts.push(Inst::Param { dst: x1, ty: Ty::I64, reg: AbiReg::Gpr(1) });
            // Add 40 live chained instructions in entry so total live dense Vals > 70!
            for k in 1..=40u64 {
                let nxt = f_16b.new_val(Ty::I64);
                e.insts.push(Inst::IntBinImm { dst: nxt, ty: Ty::I64, op: IntBinOp::Add, lhs: cur_v, imm: k });
                cur_v = nxt;
            }
        }
        let mut cur_step = 0usize;
        for d in 0..5usize {
            let then_id = bid(1 + d * 3);
            let else_id = bid(2 + d * 3);
            let join_id = bid(3 + d * 3);
            let bit = f_16b.new_val(Ty::I64);
            let pred_id = bid(cur_step);
            blocks_16[pred_id.index()].insts.push(Inst::IntBinImm {
                dst: bit,
                ty: Ty::I64,
                op: IntBinOp::And,
                lhs: x1,
                imm: 1u64 << d,
            });
            blocks_16[pred_id.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Ne,
                lhs: bit,
                imm: 0,
                then_bb: then_id,
                else_bb: else_id,
            };

            let tv = f_16b.new_val(Ty::I64);
            blocks_16[then_id.index()].insts.push(Inst::IntBinImm {
                dst: tv,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: cur_v,
                imm: (d as u64 + 1) * 13,
            });
            blocks_16[then_id.index()].term = Terminator::Jump(join_id);

            let ev = f_16b.new_val(Ty::I64);
            blocks_16[else_id.index()].insts.push(Inst::IntBinImm {
                dst: ev,
                ty: Ty::I64,
                op: IntBinOp::Xor,
                lhs: cur_v,
                imm: (d as u64 + 1) * 0x55,
            });
            blocks_16[else_id.index()].term = Terminator::Jump(join_id);

            let pv = f_16b.new_val(Ty::I64);
            blocks_16[join_id.index()].phis.push(Phi {
                dst: pv,
                ty: Ty::I64,
                args: vec![(then_id, tv), (else_id, ev)],
            });
            let jv = f_16b.new_val(Ty::I64);
            blocks_16[join_id.index()].insts.push(Inst::IntBinImm {
                dst: jv,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: pv,
                imm: 3,
            });
            cur_v = jv;
            cur_step = 3 + d * 3;
        }
        blocks_16[bid(cur_step).index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, cur_v)]);
        f_16b.blocks = blocks_16;
        f_16b.verify().unwrap();
        assert!(f_16b.val_ty.len() > 64, "16-blk test must exceed old MAX_VALS=64");
        assert!(is_codegen_leaf_eligible(&f_16b));

        // 5. `GlobalAddr` (`Data`, `Rodata`, `Func`, `ExtDataGot`) including a dead `GlobalAddr`!
        let mut f_glob = SsaFn::new(5, "_w135_global_addrs".to_string());
        let g_data = f_glob.new_val(Ty::Ptr);
        let g_dead = f_glob.new_val(Ty::Ptr);
        let g_ro = f_glob.new_val(Ty::Ptr);
        let g_fn = f_glob.new_val(Ty::Ptr);
        let g_got = f_glob.new_val(Ty::Ptr);
        let x_ab = f_glob.new_val(Ty::I64);
        let x_cd = f_glob.new_val(Ty::I64);
        let x_all = f_glob.new_val(Ty::I64);
        let mut bg = Block::empty();
        bg.insts.extend([
            Inst::GlobalAddr { dst: g_data, kind: GlobalKind::Data(0x40) },
            Inst::GlobalAddr { dst: g_dead, kind: GlobalKind::Rodata(0x10) }, // dead dst -> still 1-to-1 reloc!
            Inst::GlobalAddr { dst: g_ro, kind: GlobalKind::Rodata(0x88) },
            Inst::GlobalAddr { dst: g_fn, kind: GlobalKind::Func(7) },
            Inst::GlobalAddr { dst: g_got, kind: GlobalKind::ExtDataGot(3) },
            Inst::IntBin { dst: x_ab, ty: Ty::I64, op: IntBinOp::Xor, lhs: g_data, rhs: g_ro },
            Inst::IntBin { dst: x_cd, ty: Ty::I64, op: IntBinOp::Xor, lhs: g_fn, rhs: g_got },
            Inst::IntBin { dst: x_all, ty: Ty::I64, op: IntBinOp::Xor, lhs: x_ab, rhs: x_cd },
        ]);
        bg.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, x_all)]);
        f_glob.blocks.push(bg);
        f_glob.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_glob));

        let fns = vec![f_sret, f_slots, f_ret4, f_ret8, f_16b, f_glob];
        let host = MetalContext::host_only();
        let cpu_batch = pack_codegen_fns(&host, &fns).unwrap();
        let (cpu_out, _) = codegen_batch_cpu(&host, &cpu_batch).unwrap();

        let mut ctx = MetalContext::empty().expect("MetalContext::empty");
        let (active_out, used_gpu) = if ctx.has_device() {
            let gpu_batch = pack_codegen_fns(&ctx, &fns).unwrap();
            let (gpu_out, _) = dispatch_arm64_codegen_gpu(&mut ctx, &gpu_batch).expect("W135 GPU codegen");
            assert_eq!(gpu_out.descs.as_slice(), cpu_out.descs.as_slice(), "W135 descs GPU != CPU");
            for (i, d) in gpu_out.descs.as_slice().iter().enumerate() {
                assert_eq!(d.status, CODEGEN_STATUS_OK, "W135 fn {i} failed codegen: {d:?}");
                let s = d.word_off as usize;
                let e = s + d.word_len as usize;
                assert_eq!(
                    &gpu_out.words.as_slice()[s..e],
                    &cpu_out.words.as_slice()[s..e],
                    "W135 fn {i} words GPU != CPU"
                );
            }
            (gpu_out, true)
        } else {
            (cpu_out, false)
        };

        let (compiled, spilled, overflow, _) = unpack_codegen_results(
            &cpu_batch.orig_indices,
            cpu_batch.fns.as_slice(),
            cpu_batch.blocks.as_slice(),
            cpu_batch.insts.as_slice(),
            active_out.descs.as_slice(),
            active_out.words.as_slice(),
        );
        assert_eq!(spilled, 0);
        assert_eq!(overflow, 0);
        assert_eq!(compiled.len(), 6);

        // Verify unwind metadata on sret (unreferenced slot -> 0B) vs live frameless slots (> 0B, 16B-aligned)!
        assert!(compiled[0].1.unwind.frameless && compiled[0].1.unwind.frame_bytes == 0);
        assert!(compiled[1].1.unwind.frameless && compiled[1].1.unwind.frame_bytes == 304);

        // Verify GlobalAddr relocs match exact `adrp` instructions 1-to-1!
        let g_nf = &compiled[5].1;
        assert_eq!(g_nf.relocs.len(), 5, "expected 5 relocs incl. dead GlobalAddr: {:?}", g_nf.relocs);
        for (ri, rel) in g_nf.relocs.iter().enumerate() {
            let (w_idx, is_got) = match *rel {
                NativeReloc::DataAddr { word, off } => {
                    assert_eq!((ri, off), (0, 0x40));
                    (word as usize, false)
                }
                NativeReloc::RodataAddr { word, off } => {
                    assert!(matches!((ri, off), (1, 0x10) | (2, 0x88)));
                    (word as usize, false)
                }
                NativeReloc::FuncAddr { word, func } => {
                    assert_eq!((ri, func), (3, 7));
                    (word as usize, false)
                }
                NativeReloc::ExtDataGot { word, import } => {
                    assert_eq!((ri, import), (4, 3));
                    (word as usize, true)
                }
                other => panic!("unexpected reloc {other:?}"),
            };
            assert_eq!(g_nf.words[w_idx] & 0x9F00_0000, 0x9000_0000, "reloc {ri} must point at adrp");
            let next_op = g_nf.words[w_idx + 1] & 0xFFC0_0000;
            if is_got {
                assert_eq!(next_op, 0xF940_0000, "ExtDataGot must follow adrp with ldr");
            } else {
                assert_eq!(next_op, 0x9100_0000, "Data/Rodata/Func must follow adrp with add");
            }
        }

        // Live Apple M5 Pro MAP_JIT execution vs `emit_a64::compile_fn` + `interp::run_with`!
        let a64_sret = emit_a64::compile_fn(&fns[0]).expect("emit_a64 sret");
        let a64_slots = emit_a64::compile_fn(&fns[1]).expect("emit_a64 slots");
        let a64_16b = emit_a64::compile_fn(&fns[4]).expect("emit_a64 16blk");
        let mut jit = emit_a64::tests::load_native_jit(vec![
            ("_g_sret", compiled[0].1.clone()),
            ("_a_sret", a64_sret),
            ("_g_slots", compiled[1].1.clone()),
            ("_a_slots", a64_slots),
            ("_g_ret4", compiled[2].1.clone()),
            ("_g_16b", compiled[4].1.clone()),
            ("_a_16b", a64_16b),
        ]);

        // Live M5 check 1: `sret` leaf!
        let g_sret_fn: extern "C" fn(*mut [u64; 2], u64, u64) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_g_sret")).unwrap() as usize) };
        let a_sret_fn: extern "C" fn(*mut [u64; 2], u64, u64) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_a_sret")).unwrap() as usize) };
        let (mut out_g, mut out_a) = ([0u64; 2], [0u64; 2]);
        g_sret_fn(&mut out_g, 1000, 333);
        a_sret_fn(&mut out_a, 1000, 333);
        assert_eq!(out_g, [1333, 667]);
        assert_eq!(out_g, out_a);

        // Live M5 check 2: Frameless local stack slots (aligned + unaligned > 255B + StackAddr + sp unwind)!
        for &(x, y) in &[(0u64, 0u64), (42, 0x1234_5678_9ABC_DE05), (0xDEAD_BEEF, 0xCAFE_BABE)] {
            let g = jit.call_i64(sym_hash("_g_slots"), x as i64, y as i64).unwrap() as u64;
            let a = jit.call_i64(sym_hash("_a_slots"), x as i64, y as i64).unwrap() as u64;
            let want = ((x.wrapping_add(y)) ^ x).wrapping_add(y & 0xFF);
            assert_eq!(g, want, "slots GPU != expected on ({x:#x}, {y:#x})");
            assert_eq!(g, a, "slots GPU != emit_a64 on ({x:#x}, {y:#x})");
        }

        // Live M5 check 3: 4-GPR return cycle `(x0, x1, x2, x3) -> (x1, x2, x3, x0)` (check x0..x3 via asm)!
        #[cfg(target_arch = "aarch64")]
        {
            let fptr = jit.fn_addr(sym_hash("_g_ret4")).unwrap() as usize;
            let (mut o0, mut o1, mut o2, mut o3): (u64, u64, u64, u64) = (11, 22, 33, 44);
            unsafe {
                std::arch::asm!(
                    "blr {fptr}",
                    fptr = in(reg) fptr,
                    inout("x0") o0,
                    inout("x1") o1,
                    inout("x2") o2,
                    inout("x3") o3,
                    out("x14") _,
                    out("x15") _,
                    out("x16") _,
                    clobber_abi("C"),
                );
            }
            assert_eq!((o0, o1, o2, o3), (22, 33, 44, 11), "4-GPR return cycle mismatch!");
        }

        // Live M5 check 4: 8-GPR return with 2 cycles + narrow zero-ext + broadcast!
        #[cfg(target_arch = "aarch64")]
        {
            let jit8 = emit_a64::tests::load_native_jit(vec![("_g_ret8", compiled[3].1.clone())]);
            let fptr = jit8.fn_addr(sym_hash("_g_ret8")).unwrap() as usize;
            let (mut o0, mut o1, mut o2, mut o3) = (0xAA00u64, 0xBB11u64, 0xCC22u64, 0xDD33u64);
            let (mut o4, mut o5, mut o6, mut o7) = (0x1234_5678_9ABC_DE44u64, 0xFEDC_BA98_7654_3255u64, 0u64, 0u64);
            unsafe {
                std::arch::asm!(
                    "blr {fptr}",
                    fptr = in(reg) fptr,
                    inout("x0") o0,
                    inout("x1") o1,
                    inout("x2") o2,
                    inout("x3") o3,
                    inout("x4") o4,
                    inout("x5") o5,
                    inout("x6") o6,
                    inout("x7") o7,
                    out("x14") _,
                    out("x15") _,
                    out("x16") _,
                    clobber_abi("C"),
                );
            }
            assert_eq!(
                (o0, o1, o2, o3, o4, o5, o6, o7),
                (0xBB11, 0xAA00, 0xDD33, 0xCC22, 0x44, 0x3255, 0x44, 0xAA00),
                "8-GPR return 2-cycles + narrow ext + broadcast mismatch!"
            );
        }

        // Live M5 check 5: 16-block scrambled CFG with > 70 live dense Vals across all 32 path bitmasks!
        for mask in 0..32u64 {
            let x = 0x1000_0000u64 + mask * 17;
            let g = jit.call_i64(sym_hash("_g_16b"), x as i64, mask as i64).unwrap() as u64;
            let a = jit.call_i64(sym_hash("_a_16b"), x as i64, mask as i64).unwrap() as u64;
            let want = match interp::run_with(&fns[4], &[x, mask], 64, |_, _| {}).end {
                interp::End::Ret(ref vs) => vs[0],
                other => panic!("16blk unexpected interp end: {other:?}"),
            };
            assert_eq!(g, want, "16blk GPU != interp on mask={mask}");
            assert_eq!(g, a, "16blk GPU != emit_a64 on mask={mask}");
        }

        eprintln!(
            "[gpu_batch] W135 sret + frameless slots + Ret(4/8) cycles + 16-blk(>70 vals) + GlobalAddr \
             LIVE M5 MAP_JIT PASS (used_gpu={used_gpu})!"
        );
    }

    #[test]
    fn arm64_gpu_codegen_w135_memcpy_slotcopy_intovf_32blk_live_map_jit() {
        use crate::emit_a64;
        use crate::ir::StackSlot;
        use concorde_codegen::patch::sym_hash;

        let mut fns: Vec<SsaFn> = Vec::new();

        // 1. Pure-GPR `MemCpy` (odd length 45B = 5*8 + 4 + 1) + `SlotCopy` (37B = 4*8 + 4 + 1) roundtrip!
        let mut f_cpy = SsaFn::new(0, "_w135_memcpy_slotcopy".to_string());
        let sa = SlotId(0);
        let sb = SlotId(1);
        f_cpy.slots.push(StackSlot { size: 48, align: 8, orig_off: 0, escaped: true, dead: false });
        f_cpy.slots.push(StackSlot { size: 48, align: 1, orig_off: 48, escaped: true, dead: false });
        let dst_p = f_cpy.new_val(Ty::Ptr);
        let src_p = f_cpy.new_val(Ty::Ptr);
        f_cpy.params.extend([(AbiReg::Gpr(0), Ty::Ptr, dst_p), (AbiReg::Gpr(1), Ty::Ptr, src_p)]);
        let pa = f_cpy.new_val(Ty::Ptr);
        let pb = f_cpy.new_val(Ty::Ptr);
        let mut bc = Block::empty();
        bc.insts.extend([
            Inst::Param { dst: dst_p, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: src_p, ty: Ty::Ptr, reg: AbiReg::Gpr(1) },
            Inst::StackAddr { dst: pa, slot: sa, off: 0 },
            Inst::StackAddr { dst: pb, slot: sb, off: 0 },
            Inst::MemCpy { dst: pa, src: src_p, len: 45 },
            Inst::SlotCopy { dst_slot: sb, dst_off: 0, src_slot: sa, src_off: 0, len: 45 },
            Inst::MemCpy { dst: dst_p, src: pb, len: 45 },
        ]);
        bc.term = Terminator::Ret(vec![]);
        f_cpy.blocks.push(bc);
        f_cpy.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_cpy));
        fns.push(f_cpy);

        // 2. All 24 `(I8|I16|I32|I64) x (AddU|AddS|SubU|SubS|MulU|MulS)` `IntOvf` ops!
        let ovf_tys = [Ty::I8, Ty::I16, Ty::I32, Ty::I64];
        let ovf_ops = [
            OvfOp::AddU,
            OvfOp::AddS,
            OvfOp::SubU,
            OvfOp::SubS,
            OvfOp::MulU,
            OvfOp::MulS,
        ];
        for &ty in &ovf_tys {
            for &op in &ovf_ops {
                let id = fns.len() as u32;
                let mut f = SsaFn::new(id, format!("_w135_ovf_{ty:?}_{op:?}"));
                let a = f.new_val(ty);
                let b = f.new_val(ty);
                f.params.extend([(AbiReg::Gpr(0), ty, a), (AbiReg::Gpr(1), ty, b)]);
                let dv = f.new_val(ty);
                let dovf = f.new_val(Ty::I8);
                let dv64 = if ty == Ty::I64 { dv } else { f.new_val(Ty::I64) };
                let ovf64 = f.new_val(Ty::I64);
                let sh = f.new_val(Ty::I64);
                let packed = f.new_val(Ty::I64);
                let mut bb = Block::empty();
                bb.insts.extend([
                    Inst::Param { dst: a, ty, reg: AbiReg::Gpr(0) },
                    Inst::Param { dst: b, ty, reg: AbiReg::Gpr(1) },
                    Inst::IntOvf { dst_val: dv, dst_ovf: dovf, ty, op, lhs: a, rhs: b },
                ]);
                if ty != Ty::I64 {
                    bb.insts.push(Inst::ZExt { dst: dv64, dst_ty: Ty::I64, src_ty: ty, src: dv });
                }
                bb.insts.extend([
                    Inst::ZExt { dst: ovf64, dst_ty: Ty::I64, src_ty: Ty::I8, src: dovf },
                    Inst::IntBinImm { dst: sh, ty: Ty::I64, op: IntBinOp::Shl, lhs: ovf64, imm: 63 },
                    // Pack `(val ^ (ovf << 63))` into x0 and also return raw `ovf` in x1!
                    Inst::IntBin { dst: packed, ty: Ty::I64, op: IntBinOp::Xor, lhs: dv64, rhs: sh },
                ]);
                bb.term = Terminator::Ret(vec![
                    (AbiReg::Gpr(0), Ty::I64, packed),
                    (AbiReg::Gpr(1), Ty::I8, dovf),
                ]);
                f.blocks.push(bb);
                f.verify().unwrap();
                assert!(is_codegen_leaf_eligible(&f));
                fns.push(f);
            }
        }

        // 3. 32-block scrambled acyclic CFG (chain of 10 diamonds + entry + tail = 32 blocks)!
        let mut f_32b = SsaFn::new(fns.len() as u32, "_w135_32blk_dag".to_string());
        let x0 = f_32b.new_val(Ty::I64);
        let x1 = f_32b.new_val(Ty::I64);
        f_32b.params.extend([(AbiReg::Gpr(0), Ty::I64, x0), (AbiReg::Gpr(1), Ty::I64, x1)]);
        let mut blks = vec![Block::empty(); 32];
        // Scrambled permutation of 1..=31 keeping 0 at index 0.
        let bid = |step: usize| -> BlockId {
            if step == 0 {
                BlockId(0)
            } else {
                BlockId((((step * 7) % 31) + 1) as u32)
            }
        };
        blks[0].insts.push(Inst::Param { dst: x0, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        blks[0].insts.push(Inst::Param { dst: x1, ty: Ty::I64, reg: AbiReg::Gpr(1) });
        let mut cur_v = x0;
        let mut cur_step = 0usize;
        for d in 0..10usize {
            let then_id = bid(1 + d * 3);
            let else_id = bid(2 + d * 3);
            let join_id = bid(3 + d * 3);
            let bit = f_32b.new_val(Ty::I64);
            let pred_id = bid(cur_step);
            blks[pred_id.index()].insts.push(Inst::IntBinImm {
                dst: bit,
                ty: Ty::I64,
                op: IntBinOp::And,
                lhs: x1,
                imm: 1u64 << d,
            });
            blks[pred_id.index()].term = Terminator::BrICmpImm {
                ty: Ty::I64,
                op: ICmpOp::Ne,
                lhs: bit,
                imm: 0,
                then_bb: then_id,
                else_bb: else_id,
            };
            let tv = f_32b.new_val(Ty::I64);
            blks[then_id.index()].insts.push(Inst::IntBinImm {
                dst: tv,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: cur_v,
                imm: (d as u64 + 1) * 19,
            });
            blks[then_id.index()].term = Terminator::Jump(join_id);
            let ev = f_32b.new_val(Ty::I64);
            blks[else_id.index()].insts.push(Inst::IntBinImm {
                dst: ev,
                ty: Ty::I64,
                op: IntBinOp::Xor,
                lhs: cur_v,
                imm: (d as u64 + 1) * 0x33,
            });
            blks[else_id.index()].term = Terminator::Jump(join_id);
            let pv = f_32b.new_val(Ty::I64);
            blks[join_id.index()].phis.push(Phi {
                dst: pv,
                ty: Ty::I64,
                args: vec![(then_id, tv), (else_id, ev)],
            });
            cur_v = pv;
            cur_step = 3 + d * 3;
        }
        let fin_id = bid(31);
        blks[bid(cur_step).index()].term = Terminator::Jump(fin_id);
        let fin_v = f_32b.new_val(Ty::I64);
        blks[fin_id.index()].insts.push(Inst::IntBinImm {
            dst: fin_v,
            ty: Ty::I64,
            op: IntBinOp::Add,
            lhs: cur_v,
            imm: 777,
        });
        blks[fin_id.index()].term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, fin_v)]);
        f_32b.blocks = blks;
        f_32b.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_32b));
        let idx_32b = fns.len();
        fns.push(f_32b);

        let host = MetalContext::host_only();
        let cpu_batch = pack_codegen_fns(&host, &fns).unwrap();
        let (cpu_out, _) = codegen_batch_cpu(&host, &cpu_batch).unwrap();

        let mut ctx = MetalContext::empty().expect("MetalContext::empty");
        let (active_out, used_gpu) = if ctx.has_device() {
            let gpu_batch = pack_codegen_fns(&ctx, &fns).unwrap();
            let (gpu_out, _) = dispatch_arm64_codegen_gpu(&mut ctx, &gpu_batch).expect("W135 R2 GPU codegen");
            assert_eq!(gpu_out.descs.as_slice(), cpu_out.descs.as_slice(), "W135 R2 descs GPU != CPU");
            for (i, d) in gpu_out.descs.as_slice().iter().enumerate() {
                assert_eq!(d.status, CODEGEN_STATUS_OK, "W135 R2 fn {i} failed: {d:?}");
                let s = d.word_off as usize;
                let e = s + d.word_len as usize;
                assert_eq!(
                    &gpu_out.words.as_slice()[s..e],
                    &cpu_out.words.as_slice()[s..e],
                    "W135 R2 fn {i} words GPU != CPU"
                );
            }
            (gpu_out, true)
        } else {
            (cpu_out, false)
        };

        let (compiled, spilled, overflow, _) = unpack_codegen_results(
            &cpu_batch.orig_indices,
            cpu_batch.fns.as_slice(),
            cpu_batch.blocks.as_slice(),
            cpu_batch.insts.as_slice(),
            active_out.descs.as_slice(),
            active_out.words.as_slice(),
        );
        assert_eq!((spilled, overflow, compiled.len()), (0, 0, fns.len()));

        let mut entries: Vec<(String, NativeFn)> = Vec::new();
        for (i, f) in fns.iter().enumerate() {
            entries.push((format!("_g_{i}"), compiled[i].1.clone()));
            entries.push((format!("_a_{i}"), emit_a64::compile_fn(f).expect("emit_a64")));
        }
        let borrowed: Vec<(&str, NativeFn)> = entries.iter().map(|(n, nf)| (n.as_str(), nf.clone())).collect();
        let mut jit = emit_a64::tests::load_native_jit(borrowed);

        // Live M5 check 1: `MemCpy` + `SlotCopy` 45B exact byte-for-byte copy!
        let g_cpy: extern "C" fn(*mut u8, *const u8) =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_g_0")).unwrap() as usize) };
        let src_bytes: Vec<u8> = (0..45u8).map(|i| i.wrapping_mul(37) ^ 0xA5).collect();
        let mut dst_bytes = vec![0u8; 45];
        g_cpy(dst_bytes.as_mut_ptr(), src_bytes.as_ptr());
        assert_eq!(dst_bytes, src_bytes, "MemCpy+SlotCopy 45B mismatch!");

        // Live M5 check 2: All 24 `IntOvf` ops across boundary + dirty-upper-bits inputs!
        #[repr(C)]
        #[derive(Debug, PartialEq, Eq)]
        struct OvfRet(u64, u64);
        let pairs: [(u64, u64); 8] = [
            (0, 0),
            (127, 1),
            (0xDEAD_0080, 0xBEEF_0001),
            (0xFFFF_FFFF_FFFF_FFFF, 1),
            (0x7FFF_FFFF, 1),
            (0x8000_0000_0000_0000, 0xFFFF_FFFF_FFFF_FFFF),
            (0x1_0000_0000, 0x1_0000_0000),
            (30000, 30000),
        ];
        for i in 1..idx_32b {
            let gf: extern "C" fn(u64, u64) -> OvfRet =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash(&format!("_g_{i}"))).unwrap() as usize) };
            let af: extern "C" fn(u64, u64) -> OvfRet =
                unsafe { std::mem::transmute(jit.fn_addr(sym_hash(&format!("_a_{i}"))).unwrap() as usize) };
            for &(a, b) in &pairs {
                let gr = gf(a, b);
                let ar = af(a, b);
                assert_eq!(gr.0, ar.0, "IntOvf fn {} packed mismatch on ({a:#x}, {b:#x})", fns[i].name);
                assert_eq!(gr.1 & 0xFF, ar.1 & 0xFF, "IntOvf fn {} flag mismatch on ({a:#x}, {b:#x})", fns[i].name);
            }
        }

        // Live M5 check 3: 32-block scrambled acyclic CFG across 32 path bitmasks!
        let hg32 = sym_hash(&format!("_g_{idx_32b}"));
        let ha32 = sym_hash(&format!("_a_{idx_32b}"));
        for m in 0..32u64 {
            let mask = m * 33;
            let x = 0x5555_0000u64 + m * 13;
            let g = jit.call_i64(hg32, x as i64, mask as i64).unwrap() as u64;
            let a = jit.call_i64(ha32, x as i64, mask as i64).unwrap() as u64;
            let want = match interp::run_with(&fns[idx_32b], &[x, mask], 128, |_, _| {}).end {
                interp::End::Ret(ref vs) => vs[0],
                other => panic!("32blk unexpected interp end: {other:?}"),
            };
            assert_eq!(g, want, "32blk GPU != interp on mask={mask:#x}");
            assert_eq!(g, a, "32blk GPU != emit_a64 on mask={mask:#x}");
        }

        eprintln!(
            "[gpu_batch] W135 R2 MemCpy(45B) + SlotCopy(45B) + 24x IntOvf + 32-blk DAG \
             LIVE M5 MAP_JIT PASS (used_gpu={used_gpu})!"
        );
    }

    #[test]
    fn arm64_gpu_codegen_w136_tailcall_loops_calleesaved_cbz_tbz_live_map_jit() {
        use crate::emit_a64;
        use crate::ir::StackSlot;
        use concorde_codegen::patch::sym_hash;

        let mut fns: Vec<SsaFn> = Vec::new();

        // 0. TailCall::Direct with arg swap + GprSext(I8) + caller-saved work (has_tail_call = true).
        let mut f_tc_dir = SsaFn::new(0, "_w136_tc_direct".to_string());
        let da = f_tc_dir.new_val(Ty::I8);
        let db = f_tc_dir.new_val(Ty::I64);
        let dsum = f_tc_dir.new_val(Ty::I64);
        f_tc_dir.params.extend([(AbiReg::Gpr(0), Ty::I8, da), (AbiReg::Gpr(1), Ty::I64, db)]);
        let mut b_tcd = Block::empty();
        b_tcd.insts.extend([
            Inst::Param { dst: da, ty: Ty::I8, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: db, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::IntBinImm { dst: dsum, ty: Ty::I64, op: IntBinOp::Add, lhs: db, imm: 7 },
        ]);
        b_tcd.term = Terminator::TailCall {
            target: CallTarget::Direct(42),
            args: vec![(AbiReg::GprSext(1), Ty::I8, da), (AbiReg::Gpr(0), Ty::I64, dsum)],
        };
        f_tc_dir.blocks.push(b_tcd);
        f_tc_dir.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_tc_dir));
        fns.push(f_tc_dir);

        // 1. TailCall::Ext (verified for BOTH macOS 1-word `b` AND Linux 3-word `adrp+ldr+br`!).
        let mut f_tc_ext = SsaFn::new(1, "_w136_tc_ext".to_string());
        let ea = f_tc_ext.new_val(Ty::I64);
        f_tc_ext.params.push((AbiReg::Gpr(0), Ty::I64, ea));
        let mut b_tce = Block::empty();
        b_tce.insts.push(Inst::Param { dst: ea, ty: Ty::I64, reg: AbiReg::Gpr(0) });
        b_tce.term = Terminator::TailCall {
            target: CallTarget::Ext(9),
            args: vec![(AbiReg::Gpr(0), Ty::I64, ea)],
        };
        f_tc_ext.blocks.push(b_tce);
        f_tc_ext.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_tc_ext));
        fns.push(f_tc_ext);

        // 2. TailCall::Indirect where fn ptr is in `x0` (aliased with arg dst `x0`!) + GprSext(I8) +
        //    live local stack frame (`frame_bytes = 16`, verifies epilogue before `br x16`)!
        let mut f_tc_ind = SsaFn::new(2, "_w136_tc_indirect".to_string());
        f_tc_ind.slots.push(StackSlot { size: 8, align: 8, orig_off: 0, escaped: false, dead: false });
        let fptr_v = f_tc_ind.new_val(Ty::Ptr);
        let arg_i8 = f_tc_ind.new_val(Ty::I8);
        let arg_x2 = f_tc_ind.new_val(Ty::I64);
        let slot_ld = f_tc_ind.new_val(Ty::I64);
        f_tc_ind.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, fptr_v),
            (AbiReg::Gpr(1), Ty::I8, arg_i8),
            (AbiReg::Gpr(2), Ty::I64, arg_x2),
        ]);
        let mut b_tci = Block::empty();
        b_tci.insts.extend([
            Inst::Param { dst: fptr_v, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: arg_i8, ty: Ty::I8, reg: AbiReg::Gpr(1) },
            Inst::Param { dst: arg_x2, ty: Ty::I64, reg: AbiReg::Gpr(2) },
            Inst::SlotStore { ty: Ty::I64, slot: SlotId(0), off: 0, val: arg_x2 },
            Inst::SlotLoad { dst: slot_ld, ty: Ty::I64, slot: SlotId(0), off: 0 },
        ]);
        b_tci.term = Terminator::TailCall {
            target: CallTarget::Indirect(fptr_v),
            args: vec![(AbiReg::GprSext(0), Ty::I8, arg_i8), (AbiReg::Gpr(1), Ty::I64, slot_ld)],
        };
        f_tc_ind.blocks.push(b_tci);
        f_tc_ind.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_tc_ind));
        fns.push(f_tc_ind);

        // 3. Cyclic sum loop (`sum(n) = 1+..+n`) with `BrICmpImm(Eq, 0)` -> fused `cbz`/`cbnz`!
        let mut f_sum = SsaFn::new(3, "_w136_loop_sum".to_string());
        let n0 = f_sum.new_val(Ty::I64);
        let z0 = f_sum.new_val(Ty::I64);
        let phi_i = f_sum.new_val(Ty::I64);
        let phi_acc = f_sum.new_val(Ty::I64);
        let acc_next = f_sum.new_val(Ty::I64);
        let i_next = f_sum.new_val(Ty::I64);
        f_sum.params.push((AbiReg::Gpr(0), Ty::I64, n0));
        let mut b_s0 = Block::empty();
        b_s0.insts.extend([
            Inst::Param { dst: n0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: z0, ty: Ty::I64, val: 0 },
        ]);
        b_s0.term = Terminator::Jump(BlockId(1));
        let mut b_s1 = Block::empty();
        b_s1.phis.extend([
            Phi { dst: phi_i, ty: Ty::I64, args: vec![(BlockId(0), n0), (BlockId(2), i_next)] },
            Phi { dst: phi_acc, ty: Ty::I64, args: vec![(BlockId(0), z0), (BlockId(2), acc_next)] },
        ]);
        b_s1.term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: phi_i,
            imm: 0,
            then_bb: BlockId(3),
            else_bb: BlockId(2),
        };
        let mut b_s2 = Block::empty();
        b_s2.insts.extend([
            Inst::IntBin { dst: acc_next, ty: Ty::I64, op: IntBinOp::Add, lhs: phi_acc, rhs: phi_i },
            Inst::IntBinImm { dst: i_next, ty: Ty::I64, op: IntBinOp::Sub, lhs: phi_i, imm: 1 },
        ]);
        b_s2.term = Terminator::Jump(BlockId(1));
        let mut b_s3 = Block::empty();
        b_s3.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, phi_acc)]);
        f_sum.blocks = vec![b_s0, b_s1, b_s2, b_s3];
        f_sum.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_sum));
        fns.push(f_sum);

        // 4. Cyclic Fibonacci swap-Phi loop (`(i, a, b) -> (i-1, b, a+b)`) testing parallel-move
        //    swap/chain resolution on the conditional backedge!
        let mut f_fib = SsaFn::new(4, "_w136_loop_fib_swap".to_string());
        let fn_n = f_fib.new_val(Ty::I64);
        let c0 = f_fib.new_val(Ty::I64);
        let c1 = f_fib.new_val(Ty::I64);
        let pi = f_fib.new_val(Ty::I64);
        let pa = f_fib.new_val(Ty::I64);
        let pb = f_fib.new_val(Ty::I64);
        let sum_ab = f_fib.new_val(Ty::I64);
        let i_dec = f_fib.new_val(Ty::I64);
        f_fib.params.push((AbiReg::Gpr(0), Ty::I64, fn_n));
        let mut bf0 = Block::empty();
        bf0.insts.extend([
            Inst::Param { dst: fn_n, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Const { dst: c0, ty: Ty::I64, val: 0 },
            Inst::Const { dst: c1, ty: Ty::I64, val: 1 },
        ]);
        bf0.term = Terminator::Jump(BlockId(1));
        let mut bf1 = Block::empty();
        bf1.phis.extend([
            Phi { dst: pi, ty: Ty::I64, args: vec![(BlockId(0), fn_n), (BlockId(2), i_dec)] },
            Phi { dst: pa, ty: Ty::I64, args: vec![(BlockId(0), c0), (BlockId(2), pb)] },
            Phi { dst: pb, ty: Ty::I64, args: vec![(BlockId(0), c1), (BlockId(2), sum_ab)] },
        ]);
        bf1.term = Terminator::BrICmpImm {
            ty: Ty::I64,
            op: ICmpOp::Eq,
            lhs: pi,
            imm: 0,
            then_bb: BlockId(3),
            else_bb: BlockId(2),
        };
        let mut bf2 = Block::empty();
        bf2.insts.extend([
            Inst::IntBin { dst: sum_ab, ty: Ty::I64, op: IntBinOp::Add, lhs: pa, rhs: pb },
            Inst::IntBinImm { dst: i_dec, ty: Ty::I64, op: IntBinOp::Sub, lhs: pi, imm: 1 },
        ]);
        bf2.term = Terminator::Jump(BlockId(1));
        let mut bf3 = Block::empty();
        bf3.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, pa)]);
        f_fib.blocks = vec![bf0, bf1, bf2, bf3];
        f_fib.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_fib));
        fns.push(f_fib);

        // 5. Hostile `bb0` entry-block backedge WITH local stack frame (`frame_bytes = 16`):
        //    increments `*ptr` until `*ptr >= limit` by looping directly back to `bb0`!
        //    Verifies `bb_start_word[0]` lands STRICTLY AFTER `sub sp, sp, #16`!
        let mut f_bb0_loop = SsaFn::new(5, "_w136_bb0_backedge_frame".to_string());
        f_bb0_loop.slots.push(StackSlot { size: 8, align: 8, orig_off: 0, escaped: false, dead: false });
        let l_ptr = f_bb0_loop.new_val(Ty::Ptr);
        let l_lim = f_bb0_loop.new_val(Ty::I64);
        let cur = f_bb0_loop.new_val(Ty::I64);
        let nxt = f_bb0_loop.new_val(Ty::I64);
        let slot_back = f_bb0_loop.new_val(Ty::I64);
        f_bb0_loop.params.extend([
            (AbiReg::Gpr(0), Ty::Ptr, l_ptr),
            (AbiReg::Gpr(1), Ty::I64, l_lim),
        ]);
        let mut bl0 = Block::empty();
        bl0.insts.extend([
            Inst::Param { dst: l_ptr, ty: Ty::Ptr, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: l_lim, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::Load { dst: cur, ty: Ty::I64, ptr: l_ptr, off: 0 },
            Inst::IntBinImm { dst: nxt, ty: Ty::I64, op: IntBinOp::Add, lhs: cur, imm: 1 },
            Inst::SlotStore { ty: Ty::I64, slot: SlotId(0), off: 0, val: nxt },
            Inst::SlotLoad { dst: slot_back, ty: Ty::I64, slot: SlotId(0), off: 0 },
            Inst::Store { ty: Ty::I64, ptr: l_ptr, off: 0, val: slot_back },
        ]);
        bl0.term = Terminator::BrICmp {
            ty: Ty::I64,
            op: ICmpOp::ULt,
            lhs: slot_back,
            rhs: l_lim,
            then_bb: BlockId(0), // direct backedge to bb0!
            else_bb: BlockId(1),
        };
        let mut bl1 = Block::empty();
        bl1.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, slot_back)]);
        f_bb0_loop.blocks = vec![bl0, bl1];
        f_bb0_loop.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_bb0_loop));
        fns.push(f_bb0_loop);

        // 6. 18 simultaneous live GPRs + local stack slot -> allocates callee-saved `x19..=x22`
        //    (2 Darwin pairs, `UNWIND_ARM64_MODE_FRAME`, preserves caller's `x19..=x24`!).
        let mut f_cs = SsaFn::new(6, "_w136_callee_saved_18".to_string());
        f_cs.slots.push(StackSlot { size: 16, align: 8, orig_off: 0, escaped: false, dead: false });
        let cp0 = f_cs.new_val(Ty::I64);
        let cp1 = f_cs.new_val(Ty::I64);
        f_cs.params.extend([(AbiReg::Gpr(0), Ty::I64, cp0), (AbiReg::Gpr(1), Ty::I64, cp1)]);
        let mut bcs = Block::empty();
        bcs.insts.extend([
            Inst::Param { dst: cp0, ty: Ty::I64, reg: AbiReg::Gpr(0) },
            Inst::Param { dst: cp1, ty: Ty::I64, reg: AbiReg::Gpr(1) },
            Inst::SlotStore { ty: Ty::I64, slot: SlotId(0), off: 8, val: cp1 },
        ]);
        let mut cs_live = Vec::new();
        for k in 1..=17u64 {
            let v = f_cs.new_val(Ty::I64);
            bcs.insts.push(Inst::IntBinImm {
                dst: v,
                ty: Ty::I64,
                op: IntBinOp::Add,
                lhs: cp0,
                imm: k * 13,
            });
            cs_live.push(v);
        }
        let s_ld = f_cs.new_val(Ty::I64);
        bcs.insts.push(Inst::SlotLoad { dst: s_ld, ty: Ty::I64, slot: SlotId(0), off: 8 });
        let mut acc_cs = s_ld;
        for &v in &cs_live {
            let nxt = f_cs.new_val(Ty::I64);
            bcs.insts.push(Inst::IntBin { dst: nxt, ty: Ty::I64, op: IntBinOp::Xor, lhs: acc_cs, rhs: v });
            acc_cs = nxt;
        }
        bcs.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, acc_cs)]);
        f_cs.blocks.push(bcs);
        f_cs.verify().unwrap();
        assert!(is_codegen_leaf_eligible(&f_cs));
        fns.push(f_cs);

        // 7..10. Compare-branch fusion `tbz`/`tbnz` on `BrICmpImm(SLt, 0)` for ALL 4 widths
        //        (`I8`, `I16`, `I32`, `I64`), verifying dirty upper bits on `I8`/`I16`!
        let tbz_tys = [Ty::I8, Ty::I16, Ty::I32, Ty::I64];
        for &ty in &tbz_tys {
            let id = fns.len() as u32;
            let mut ft = SsaFn::new(id, format!("_w136_tbz_{ty:?}"));
            let px = ft.new_val(ty);
            let c_neg = ft.new_val(Ty::I64);
            let c_pos = ft.new_val(Ty::I64);
            ft.params.push((AbiReg::Gpr(0), ty, px));
            let mut bt0 = Block::empty();
            bt0.insts.push(Inst::Param { dst: px, ty, reg: AbiReg::Gpr(0) });
            bt0.term = Terminator::BrICmpImm {
                ty,
                op: ICmpOp::SLt,
                lhs: px,
                imm: 0,
                then_bb: BlockId(1),
                else_bb: BlockId(2),
            };
            let mut bt1 = Block::empty();
            bt1.insts.push(Inst::Const { dst: c_neg, ty: Ty::I64, val: 111 });
            bt1.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c_neg)]);
            let mut bt2 = Block::empty();
            bt2.insts.push(Inst::Const { dst: c_pos, ty: Ty::I64, val: 222 });
            bt2.term = Terminator::Ret(vec![(AbiReg::Gpr(0), Ty::I64, c_pos)]);
            ft.blocks = vec![bt0, bt1, bt2];
            ft.verify().unwrap();
            assert!(is_codegen_leaf_eligible(&ft));
            fns.push(ft);
        }

        // Run CPU oracle + live Metal GPU parity (macOS target)!
        let host = MetalContext::host_only();
        let cpu_batch = pack_codegen_fns_for_target(&host, &fns, true).unwrap();
        let (cpu_out, _) = codegen_batch_cpu(&host, &cpu_batch).unwrap();

        let mut ctx = MetalContext::empty().expect("MetalContext::empty");
        let (active_out, used_gpu) = if ctx.has_device() {
            let gpu_batch = pack_codegen_fns_for_target(&ctx, &fns, true).unwrap();
            let (gpu_out, _) = dispatch_arm64_codegen_gpu(&mut ctx, &gpu_batch).expect("W136 GPU codegen");
            assert_eq!(gpu_out.descs.as_slice(), cpu_out.descs.as_slice(), "W136 descs GPU != CPU");
            for (i, d) in gpu_out.descs.as_slice().iter().enumerate() {
                assert_eq!(d.status, CODEGEN_STATUS_OK, "W136 fn {i} failed: {d:?}");
                let s = d.word_off as usize;
                let e = s + d.word_len as usize;
                assert_eq!(
                    &gpu_out.words.as_slice()[s..e],
                    &cpu_out.words.as_slice()[s..e],
                    "W136 fn {i} words GPU != CPU"
                );
            }
            (gpu_out, true)
        } else {
            (cpu_out, false)
        };

        let (compiled, spilled, overflow, _) = unpack_codegen_results(
            &cpu_batch.orig_indices,
            cpu_batch.fns.as_slice(),
            cpu_batch.blocks.as_slice(),
            cpu_batch.insts.as_slice(),
            active_out.descs.as_slice(),
            active_out.words.as_slice(),
        );
        assert_eq!((spilled, overflow, compiled.len()), (0, 0, fns.len()));

        // Verify TailCall::Direct & TailCall::Ext (macOS) relocs + has_tail_call IPRA flag!
        assert!(compiled[0].3, "TailCall::Direct must set has_tail_call=true");
        assert_eq!(compiled[0].1.relocs.len(), 1);
        assert!(matches!(
            compiled[0].1.relocs[0],
            NativeReloc::CallFunc { func: 42, is_tail: true, .. }
        ));
        assert!(compiled[1].3, "TailCall::Ext must set has_tail_call=true");
        assert_eq!(compiled[1].1.relocs.len(), 1);
        assert!(matches!(
            compiled[1].1.relocs[0],
            NativeReloc::CallExt { import: 9, is_tail: true, .. }
        ));
        assert_eq!(*compiled[1].1.words.last().unwrap(), 0x1400_0000, "macOS Ext tail must emit b #0");

        // Verify TailCall::Ext on Linux emits 3-word `adrp x16, #0; ldr x16, [x16, #0]; br x16`!
        let linux_batch = pack_codegen_fns_for_target(&host, &fns[1..2], false).unwrap();
        let (linux_out, _) = codegen_batch_cpu(&host, &linux_batch).unwrap();
        let (linux_comp, _, _, _) = unpack_codegen_results(
            &linux_batch.orig_indices,
            linux_batch.fns.as_slice(),
            linux_batch.blocks.as_slice(),
            linux_batch.insts.as_slice(),
            linux_out.descs.as_slice(),
            linux_out.words.as_slice(),
        );
        assert_eq!(linux_comp.len(), 1);
        assert_eq!(linux_comp[0].1.words, vec![0x9000_0010, 0xF940_0210, 0xD61F_0200]);
        assert!(matches!(
            linux_comp[0].1.relocs[0],
            NativeReloc::CallExt { word: 0, import: 9, is_tail: true }
        ));

        // Verify compare-branch fusion instructions (`cbz`/`cbnz` in sum loop, `tbz`/`tbnz` in 7..11)!
        assert!(
            compiled[3].1.words.iter().any(|&w| (w & 0x7E00_0000) == 0x3400_0000),
            "sum loop must emit fused cbz/cbnz: {:08x?}",
            compiled[3].1.words
        );
        for k in 7..11 {
            assert!(
                compiled[k].1.words.iter().any(|&w| (w & 0x7E00_0000) == 0x3600_0000),
                "tbz fn {k} must emit fused tbz/tbnz: {:08x?}",
                compiled[k].1.words
            );
            assert!(compiled[k].1.unwind.frameless && compiled[k].1.unwind.saved_gpr_mask == 0);
        }

        // Verify callee-saved unwind metadata on fn 6 (`UNWIND_ARM64_MODE_FRAME`, 2 pairs, local 16B)!
        let u6 = compiled[6].1.unwind;
        assert!(!u6.frameless && u6.has_fp_lr, "18-live fn must use UNWIND_ARM64_MODE_FRAME: {u6:?}");
        assert_eq!(u6.saved_gpr_mask, 0b00_1111, "expected x19..=x22 (2 pairs) saved: {u6:?}");
        assert_eq!(u6.frame_bytes, 16 + 32, "frame_bytes = 16B local + 32B saved pairs");
        assert_eq!(compiled[6].1.words[0], 0xA9BF_7BFD, "prologue must start with stp x29, x30, [sp, #-16]!");

        // Load into LIVE Apple M5 Pro MAP_JIT and execute every test function!
        let mut jit = emit_a64::tests::load_native_jit(vec![
            ("_g_tci", compiled[2].1.clone()),
            ("_g_sum", compiled[3].1.clone()),
            ("_a_sum", emit_a64::compile_fn(&fns[3]).unwrap()),
            ("_g_fib", compiled[4].1.clone()),
            ("_a_fib", emit_a64::compile_fn(&fns[4]).unwrap()),
            ("_g_bb0", compiled[5].1.clone()),
            ("_g_cs", compiled[6].1.clone()),
            ("_a_cs", emit_a64::compile_fn(&fns[6]).unwrap()),
            ("_g_tbz8", compiled[7].1.clone()),
            ("_g_tbz16", compiled[8].1.clone()),
            ("_g_tbz32", compiled[9].1.clone()),
            ("_g_tbz64", compiled[10].1.clone()),
        ]);

        // Live M5 check 1: Indirect TailCall with x0 alias + GprSext(I8) + frame teardown!
        extern "C" fn tail_callee(signed_byte: i32, b: u64) -> i64 {
            (signed_byte as i64).wrapping_mul(1000).wrapping_add(b as i64)
        }
        let g_tci: extern "C" fn(usize, u64, u64) -> i64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_g_tci")).unwrap() as usize) };
        let callee_addr = tail_callee as *const () as usize;
        // Pass 0xDEAD_00FF (low byte = -1i8) -> GprSext sign-extends to -1i32!
        assert_eq!(g_tci(callee_addr, 0xDEAD_00FF, 42), -1000 + 42);
        assert_eq!(g_tci(callee_addr, 0xDEAD_0007, 15), 7000 + 15);

        // Live M5 check 2: Cyclic sum loop + Fibonacci swap-Phi loop vs emit_a64 & formula!
        for n in [0u64, 1, 2, 5, 10, 20] {
            let gs = jit.call_i64(sym_hash("_g_sum"), n as i64, 0).unwrap() as u64;
            let as_ = jit.call_i64(sym_hash("_a_sum"), n as i64, 0).unwrap() as u64;
            assert_eq!(gs, n * (n + 1) / 2, "sum({n}) mismatch");
            assert_eq!(gs, as_);

            let gf = jit.call_i64(sym_hash("_g_fib"), n as i64, 0).unwrap() as u64;
            let af = jit.call_i64(sym_hash("_a_fib"), n as i64, 0).unwrap() as u64;
            assert_eq!(gf, af, "fib({n}) GPU != emit_a64");
        }
        assert_eq!(jit.call_i64(sym_hash("_g_fib"), 10, 0).unwrap(), 55);
        assert_eq!(jit.call_i64(sym_hash("_g_fib"), 20, 0).unwrap(), 6765);

        // Live M5 check 3: Hostile `bb0` backedge with local stack frame (50 iterations)!
        let g_bb0: extern "C" fn(*mut u64, u64) -> u64 =
            unsafe { std::mem::transmute(jit.fn_addr(sym_hash("_g_bb0")).unwrap() as usize) };
        let mut counter = 0u64;
        assert_eq!(g_bb0(&mut counter, 50), 50);
        assert_eq!(counter, 50);

        // Live M5 check 4: 18-live-val callee-saved fn preserving caller's x19..=x24 via asm!
        let g_cs_val = jit.call_i64(sym_hash("_g_cs"), 1000, 0xCAFE_BABE).unwrap() as u64;
        let a_cs_val = jit.call_i64(sym_hash("_a_cs"), 1000, 0xCAFE_BABE).unwrap() as u64;
        assert_eq!(g_cs_val, a_cs_val, "18-live callee-saved result GPU != emit_a64");
        #[cfg(target_arch = "aarch64")]
        {
            let fptr = jit.fn_addr(sym_hash("_g_cs")).unwrap() as usize;
            let mut r0 = 1000u64;
            let r1 = 0xCAFE_BABEu64;
            let diff: u64;
            unsafe {
                std::arch::asm!(
                    "stp x19, x20, [sp, #-32]!",
                    "stp x21, x22, [sp, #16]",
                    "mov x19, #0x1919",
                    "mov x20, #0x2020",
                    "mov x21, #0x2121",
                    "mov x22, #0x2222",
                    "blr x10",
                    "mov x11, #0x1919",
                    "eor x9, x19, x11",
                    "mov x11, #0x2020",
                    "eor x11, x20, x11",
                    "orr x9, x9, x11",
                    "mov x11, #0x2121",
                    "eor x11, x21, x11",
                    "orr x9, x9, x11",
                    "mov x11, #0x2222",
                    "eor x11, x22, x11",
                    "orr x9, x9, x11",
                    "ldp x21, x22, [sp, #16]",
                    "ldp x19, x20, [sp], #32",
                    in("x10") fptr,
                    lateout("x9") diff,
                    inout("x0") r0,
                    in("x1") r1,
                    clobber_abi("C"),
                );
            }
            assert_eq!(r0, a_cs_val);
            assert_eq!(diff, 0, "callee-saved x19..=x22 clobbered!");
        }

        // Live M5 check 5: `tbz`/`tbnz` sign-bit fusion on I8/I16/I32/I64 incl. dirty upper bits!
        assert_eq!(jit.call_i64(sym_hash("_g_tbz8"), 0xDEAD_007Fu64 as i64, 0).unwrap(), 222);
        assert_eq!(jit.call_i64(sym_hash("_g_tbz8"), 0x0000_0080u64 as i64, 0).unwrap(), 111);
        assert_eq!(jit.call_i64(sym_hash("_g_tbz16"), 0xDEAD_7FFFu64 as i64, 0).unwrap(), 222);
        assert_eq!(jit.call_i64(sym_hash("_g_tbz16"), 0x0000_8000u64 as i64, 0).unwrap(), 111);
        assert_eq!(jit.call_i64(sym_hash("_g_tbz32"), 0x7FFF_FFFFu64 as i64, 0).unwrap(), 222);
        assert_eq!(jit.call_i64(sym_hash("_g_tbz32"), 0x8000_0000u64 as i64, 0).unwrap(), 111);
        assert_eq!(jit.call_i64(sym_hash("_g_tbz64"), i64::MAX, 0).unwrap(), 222);
        assert_eq!(jit.call_i64(sym_hash("_g_tbz64"), i64::MIN, 0).unwrap(), 111);

        eprintln!(
            "[gpu_batch] W136-04 TailCall(Direct/Ext/Indirect) + Loops(sum/fib/bb0-frame) + \
             CalleeSaved(x19..x22) + cbz/tbz LIVE M5 MAP_JIT PASS (used_gpu={used_gpu})!"
        );
    }

    #[test]
    fn arm64_gpu_codegen_w136_size_buckets_worksteal_and_uint4_parity() {
        // W136-07: Verify 16-byte POD alignment & size multiple on all 6 GPU buffers.
        assert_eq!(std::mem::align_of::<FlatFnDesc>(), 16);
        assert_eq!(std::mem::align_of::<FlatBlock>(), 16);
        assert_eq!(std::mem::align_of::<FlatInst>(), 16);
        assert_eq!(std::mem::align_of::<FlatPhi>(), 16);
        assert_eq!(std::mem::align_of::<FlatOptStats>(), 16);
        assert_eq!(std::mem::align_of::<FlatCodegenDesc>(), 16);

        // W136-05: Build 160 mixed-size functions (>= 64 triggers O(N) 32-bucket descending sort).
        let mut rng = Rng(0x1360_5007_2026_1230);
        let mut fns: Vec<SsaFn> = Vec::with_capacity(160);
        for i in 0..160u32 {
            if i % 3 == 0 {
                // Tiny 1-block leaf fn.
                fns.push(build_random_leaf_codegen_fn(&mut rng, i, false));
            } else {
                // Multi-block CFG + Phi fn.
                fns.push(build_random_small_fn(&mut rng, i));
            }
        }

        let host = MetalContext::host_only();
        let cpu_batch = pack_codegen_fns(&host, &fns).unwrap();
        assert!(cpu_batch.num_fns() >= 128, "expected >= 128 eligible mixed fns");

        // Verify cost buckets are monotonically non-increasing across packed slots (`W136-05`)!
        let fdescs = cpu_batch.fns.as_slice();
        let mut prev_bucket = 31usize;
        for d in fdescs {
            let b = ((d.inst_len as usize + 4 * d.bb_len as usize) >> 3).min(31);
            assert!(b <= prev_bucket, "simdgroup bucket order violated: {b} > {prev_bucket}");
            prev_bucket = b;
        }

        let (cpu_out, _) = codegen_batch_cpu(&host, &cpu_batch).unwrap();

        let mut ctx = MetalContext::empty().expect("MetalContext::empty");
        if ctx.has_device() {
            let gpu_batch = pack_codegen_fns(&ctx, &fns).unwrap();
            let (std_out, std_ms) = dispatch_arm64_codegen_gpu(&mut ctx, &gpu_batch).expect("std GPU");
            let (ws_out, ws_ms) =
                dispatch_arm64_codegen_gpu_worksteal(&mut ctx, &gpu_batch).expect("worksteal GPU");
            assert_eq!(std_out.descs.as_slice(), cpu_out.descs.as_slice(), "std GPU != CPU descs");
            assert_eq!(ws_out.descs.as_slice(), cpu_out.descs.as_slice(), "worksteal GPU != CPU descs");
            for (i, d) in cpu_out.descs.as_slice().iter().enumerate() {
                if d.status == CODEGEN_STATUS_OK {
                    let s = d.word_off as usize;
                    let e = s + d.word_len as usize;
                    assert_eq!(&std_out.words.as_slice()[s..e], &cpu_out.words.as_slice()[s..e], "std {i}");
                    assert_eq!(&ws_out.words.as_slice()[s..e], &cpu_out.words.as_slice()[s..e], "ws {i}");
                }
            }
            eprintln!(
                "[gpu_batch] W136-05/07 size-buckets + persistent work-stealing + uint4 loads \
                 100% BIT-EXACT ({} fns: std={std_ms:.3}ms, ws={ws_ms:.3}ms)!",
                cpu_batch.num_fns()
            );
        }
    }
}
