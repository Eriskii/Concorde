//! TPDE 2-Pass Zero-MachineIR ARM64 Baseline Backend (`P1-4 / R-3`, TUM 2025-2026).
//!
//! Compiles `-O0` IR functions (`&[Op]`) directly to ARM64 machine words (`NativeFn`) in two strictly linear passes
//! without allocating any `MachineIR` / `MInst` / `MFunc` intermediate structures:
//!
//! - **Pass 1 (`analyze_fn`)**: Single O(N) scan validating opcode eligibility, constructing basic blocks, computing
//!   iterative Reverse Postorder (RPO) and back-edge loop nesting depths, classifying clean non-aliased scalar slots
//!   versus fixed stack slots, computing exact per-block last-use op indices, and selecting up to 8 loop-weighted
//!   callee-saved registers (`x19..=x26`) for hot cross-BB / call-crossing scalars.
//! - **Pass 2 (`emit_fn`)**: Single fused ARM64 instruction selector + rolling register allocator (`x9..=x15` GPR,
//!   `d18..=d31` FPR, with immediate last-use freeing and farthest-next-use cold eviction) + direct `u32` machine-word
//!   encoder emitting directly into a contiguous `Vec<u32>` with forward-branch fixup patching and `NativeReloc`s.
//!
//! Functions containing unsupported exotic ops (raw inline asm, SVE/NEON `OP_INSN`/`OP_VLD`, atomics, landing pads,
//! 128-bit arithmetic, huge frames) cleanly return `None` and fall back to the standard stencil backend.
//!
//! Enabled on `-O0` ARM64 builds via `CONCORDE_TPDE=1`.

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

use concorde_codegen::ir::{ModuleBuf, NativeFn, NativeReloc, NativeUnwind, Op};
use concorde_codegen::opcodes::*;
use concorde_codegen::strip::Funcs;

use crate::peephole::classify::{ends_bb, op_accesses, slot_of, target_block_of, tsz};

/// Maximum direct frame size supported by TPDE (`12 KiB`, keeping all `1/2/4/8`-byte `[sp, #off]` offsets within
/// ARM64 scaled 12-bit unsigned immediates and `sub sp` within 1-2 instructions).
const MAX_FRAME_BYTES: u32 = 12_288;
/// Maximum slot table offset tracked in `TpdeScratch` (matches `MAX_FRAME_BYTES`).
const MAX_SLOTS: usize = MAX_FRAME_BYTES as usize;

/// Rolling caller-saved GPR pool (`x9..=x15`, disjoint from ABI arg/ret `x0..=x7` and scratch `x16..=x17`).
const ROLLING_GPRS: [u8; 7] = [9, 10, 11, 12, 13, 14, 15];
/// Rolling caller-saved FPR pool (`d18..=d31`, disjoint from ABI arg/ret `d0..=d7`, callee-saved `d8..=d15`,
/// and scratch `d16..=d17`).
const ROLLING_FPRS: [u8; 14] = [18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31];
/// Whole-function callee-saved GPR pool (`x19..=x26`, saved in Darwin `UNWIND_ARM64_MODE_FRAME` pair order).
const PIN_GPRS: [u8; 8] = [19, 20, 21, 22, 23, 24, 25, 26];

/// Scratch registers reserved exclusively for materialization and addressing (never assigned to rolling slots).
const SCRATCH0: u8 = 16;
const SCRATCH1: u8 = 17;
const FSCRATCH0: u8 = 16;
const FSCRATCH1: u8 = 17;
const FP: u8 = 29;
const SP: u8 = 31;
const XZR: u8 = 31;

#[inline]
const fn is_scratch_gpr(r: u8) -> bool {
    r == SCRATCH0 || r == SCRATCH1
}

#[inline]
const fn rbit(r: u8) -> u32 {
    1u32 << (r & 31)
}

/// ARM64 condition codes (`b.cond` / `cset` / `csel`).
const COND_EQ: u32 = 0;
const COND_NE: u32 = 1;
const COND_HS: u32 = 2; // unsigned >= / carry set
const COND_LO: u32 = 3; // unsigned < / carry clear
const COND_MI: u32 = 4; // FP < (minus)
const COND_VS: u32 = 6; // signed overflow set
const COND_LS: u32 = 9; // unsigned <= / FP <=
const COND_GE: u32 = 10; // signed >= / FP >=
const COND_LT: u32 = 11; // signed <
const COND_GT: u32 = 12; // signed > / FP >
const COND_LE: u32 = 13; // signed <=

/// Summary statistics returned by [`compile_module_tpde_a64`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TpdeStats {
    pub compiled: usize,
    pub fallback: usize,
    pub words_emitted: usize,
    pub frameless: usize,
}

/// Returns `true` when the user opted into TPDE single-pass ARM64 `-O0` baseline codegen via `CONCORDE_TPDE=1`.
#[inline]
pub fn tpde_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("CONCORDE_TPDE").is_some_and(|v| v != "0" && !v.is_empty())
    })
}

// ── Pass 1 Data Structures (Reused Across Functions in `TpdeScratch`) ────────────────────────────

#[derive(Clone, Copy, Default)]
struct TpdeBlock {
    start: u32,
    end: u32,
    succs: [u32; 2],
    n_succs: u8,
    loop_depth: u8,
}

/// Per-slot Pass 1 metadata (epoch-stamped for O(1) per-function reset without zeroing 12 KiB).
#[derive(Clone, Copy, Default)]
struct SlotInfo {
    epoch: u16,
    /// `0` untouched, `1`/`2`/`4`/`8` clean non-aliased GPR, `0x84`/`0x88` clean FPR (`f32`/`f64`),
    /// `0xFE` continuation byte, `0xFF` aliased/escaped/poisoned.
    kind: u8,
    /// Assigned pinned callee-saved GPR (`19..=26`), or `0xFF` if unpinned.
    pin_reg: u8,
    /// First basic block index where this slot was seen (`u32::MAX` if multiple blocks -> cross-BB).
    first_bb: u32,
    /// Loop-weighted access score for callee-saved pinning priority.
    weight: u32,
    /// Flags: bit 0 = cross_bb, bit 1 = live_across_call, bit 2 = read_before_write_in_bb.
    flags: u8,
}

const SLOT_CROSS_BB: u8 = 1 << 0;
const SLOT_CALL_LIVE: u8 = 1 << 1;
const SLOT_READ_BEFORE_DEF: u8 = 1 << 2;
const KIND_F32: u8 = 0x84;
const KIND_F64: u8 = 0x88;
const KIND_CONT: u8 = 0xFE;
const KIND_POISON: u8 = 0xFF;

#[derive(Clone, Copy)]
enum FixupKind {
    B26,
    BCond19(u32),
    Cbz19 { sf: u32, is_nz: bool, rt: u8 },
}

#[derive(Clone, Copy)]
struct BranchFixup {
    word_idx: u32,
    target_blk: u32,
    kind: FixupKind,
}

/// Reusable per-thread scratch state for zero-allocation TPDE compilation.
#[derive(Default)]
pub struct TpdeScratch {
    epoch: u16,
    slots: Vec<SlotInfo>,
    clean_heads: Vec<u32>,
    is_head: Vec<bool>,
    block_starts: Vec<u32>,
    blocks: Vec<TpdeBlock>,
    rpo: Vec<u32>,
    rpo_pos: Vec<u32>,
    dfs_vis: Vec<u8>,
    dfs_stack: Vec<(u32, u8)>,
    /// Exact last-use op index within its basic block for each op's operand slots (indexed by `op_idx * 2 + k`).
    /// For a clean slot `s` read at op `i`, `op_last_use[i]` bit `k` (`0` = `op.a`, `1` = `op.b`, `2` = `op.d` ptr)
    /// is set iff `i` is the final read of `s` in its basic block before either BB end or redefinition.
    op_last_use: Vec<u8>,
    /// Per-op next-use op index for clean slots currently tracked inside Pass 1 backward liveness.
    bb_next_use: Vec<(u16, u32)>,
    bb_epoch: u16,
    /// Pinned callee-saved candidate list `(weight, slot)`.
    pin_cands: Vec<(u32, u32)>,
    /// Pass 2 block word offsets & forward-branch fixups.
    block_word_off: Vec<u32>,
    fixups: Vec<BranchFixup>,
    /// Pass 2 per-block forward next-use map for cold-spill victim selection.
    op_next_use: Vec<[u32; 2]>,
}

impl TpdeScratch {
    fn reset_epoch(&mut self, max_slot: usize) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.epoch = 1;
            self.slots.fill(SlotInfo::default());
        }
        if self.slots.len() < max_slot {
            self.slots.resize(max_slot, SlotInfo::default());
        }
        self.clean_heads.clear();
    }

    fn reset_bb_epoch(&mut self, max_slot: usize) {
        self.bb_epoch = self.bb_epoch.wrapping_add(1);
        if self.bb_epoch == 0 {
            self.bb_epoch = 1;
            self.bb_next_use.fill((0, u32::MAX));
        }
        if self.bb_next_use.len() < max_slot {
            self.bb_next_use.resize(max_slot, (0, u32::MAX));
        }
    }

    #[inline]
    fn slot_mut(&mut self, off: usize) -> &mut SlotInfo {
        let ep = self.epoch;
        let s = &mut self.slots[off];
        if s.epoch != ep {
            *s = SlotInfo {
                epoch: ep,
                kind: 0,
                pin_reg: 0xFF,
                first_bb: u32::MAX - 1,
                weight: 0,
                flags: 0,
            };
        }
        s
    }

    #[inline]
    fn slot_info(&self, off: usize) -> Option<&SlotInfo> {
        self.slots.get(off).filter(|s| s.epoch == self.epoch)
    }

    #[inline]
    fn is_clean_gpr(&self, off: usize) -> Option<u8> {
        let s = self.slot_info(off)?;
        matches!(s.kind, 1 | 2 | 4 | 8).then_some(s.kind)
    }

    #[inline]
    fn is_clean_fpr(&self, off: usize) -> Option<u8> {
        let s = self.slot_info(off)?;
        match s.kind {
            KIND_F32 => Some(4),
            KIND_F64 => Some(8),
            _ => None,
        }
    }

    fn poison_range(&mut self, lo: usize, hi: usize, lim: usize) {
        let mut start = lo.min(lim);
        let mut end = hi.min(lim);
        if start >= end {
            return;
        }
        let ep = self.epoch;
        while start > 0 && self.slots.get(start).is_some_and(|s| s.epoch == ep && s.kind == KIND_CONT) {
            start -= 1;
        }
        while end < lim && self.slots.get(end).is_some_and(|s| s.epoch == ep && s.kind == KIND_CONT) {
            end += 1;
        }
        for off in start..end {
            self.slot_mut(off).kind = KIND_POISON;
        }
    }
}

/// Pass 1 summary passed directly into Pass 2 without any intermediate IR.
struct FnPlan {
    frame_size: u32,
    frame_shift: u32,
    has_calls: bool,
    has_paramstk: bool,
    saved_gpr_pairs: u8,
    saved_gpr_mask: u16,
    is_darwin: bool,
}

#[inline]
fn is_fp_ty(ty: u8) -> bool {
    matches!(ty, TY_F32 | TY_F64)
}

#[inline]
fn is_scalar_int_ty(ty: u8) -> bool {
    matches!(ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR)
}

#[inline]
fn ty_size(ty: u8) -> u32 {
    1u32 << TY_LOG2[ty as usize]
}

/// Checks whether an individual IR op is directly supported by TPDE Pass 2.
fn op_supported(op: &Op, is_darwin: bool) -> bool {
    let sub = (op.flags & 7) as u8;
    match op.code {
        OP_NOP => true,
        OP_PROLOGUE => sub == 0 && op.a <= MAX_FRAME_BYTES && op.a.is_multiple_of(16),
        OP_CONST | OP_COPY => is_scalar_int_ty(op.ty) || is_fp_ty(op.ty),
        OP_COPYN | OP_MEMCPY => op.b <= 4096,
        OP_FRAMEADDR => op.a <= MAX_FRAME_BYTES,
        OP_PARAMADDR => op.a <= 4095,
        OP_GLOBALADDR => sub <= 2,
        OP_FUNCADDR => true,
        OP_TLSADDR => (is_darwin && sub == 0) || (!is_darwin && sub == 1),
        OP_LOAD | OP_STORE => is_scalar_int_ty(op.ty) || is_fp_ty(op.ty),
        OP_LOAD_IDX | OP_STORE_IDX => (is_scalar_int_ty(op.ty) || is_fp_ty(op.ty)) && sub <= 4,
        OP_PTRIDX => is_scalar_int_ty(op.ty) && sub <= 4,
        OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_LSHR | OP_ASHR | OP_UDIV | OP_SDIV
        | OP_UREM | OP_SREM | OP_NEG | OP_NOT => is_scalar_int_ty(op.ty),
        OP_ADDI | OP_SUBI | OP_ANDI | OP_ORI | OP_XORI | OP_SHLI | OP_LSHRI | OP_ASHRI => is_scalar_int_ty(op.ty),
        OP_ZEXT | OP_SEXT => is_scalar_int_ty(op.ty) && is_scalar_int_ty(sub),
        OP_TRUNC => is_scalar_int_ty(op.ty),
        OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S => {
            matches!(op.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64)
                && (sub == 0 || (matches!(sub, 2 | 3) && matches!(op.ty, TY_I32 | TY_I64)))
        }
        OP_MULOVF_U | OP_MULOVF_S => matches!(op.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64) && sub == 0,
        OP_BR_OVF => (sub & 3) <= 2,
        OP_ICMP_EQ..=OP_ICMP_SLE => is_scalar_int_ty(op.ty) && sub <= 1,
        OP_FADD | OP_FSUB | OP_FMUL | OP_FDIV | OP_FNEG | OP_FSQRT | OP_FCMP_EQ..=OP_FCMP_GE => is_fp_ty(op.ty),
        OP_SITOFP | OP_UITOFP => is_fp_ty(op.ty) && matches!(sub, TY_I8 | TY_I16 | TY_I32 | TY_I64),
        OP_FPTOSI | OP_FPTOUI => matches!(op.ty, TY_I32 | TY_I64) && sub <= 1,
        OP_FPEXT => op.ty == TY_F64,
        OP_FPTRUNC => op.ty == TY_F32,
        OP_SELECT => {
            (sub == 0 && (is_scalar_int_ty(op.ty) || is_fp_ty(op.ty))) || (sub == 1 && is_scalar_int_ty(op.ty))
        }
        OP_BR => true,
        OP_JMPNZ | OP_JMPZ => sub == 0 || sub == 4,
        OP_JMP_EQ..=OP_JMP_SLE => is_scalar_int_ty(op.ty) && matches!(sub, 0 | 1 | 4 | 5),
        OP_RET => sub == 0,
        OP_RETI => is_scalar_int_ty(op.ty) && sub == 0,
        OP_TRAP => true,
        OP_PARAM | OP_RETVAL | OP_ARG => (is_scalar_int_ty(op.ty) || is_fp_ty(op.ty)) && sub <= 7,
        OP_ARGS => is_scalar_int_ty(op.ty) && sub <= 7,
        OP_PARAMF | OP_RETVALF | OP_ARGF => is_fp_ty(op.ty) && sub <= 7,
        OP_ARGSTK | OP_PARAMSTK => (is_scalar_int_ty(op.ty) || is_fp_ty(op.ty)) && sub <= 1,
        OP_CALL | OP_CALLIND | OP_CALLEXT => op.b == 0, // nounwind only (unwinding falls back to standard path)
        OP_TAILCALL | OP_TAILCALLIND => true,
        _ => false,
    }
}

/// Resolves a global block id to a relative op index inside `ops[0..len]`.
#[inline]
fn resolve_rel_target(bid: u32, block_first_op: &[u32], fn_start: usize, len: usize) -> Option<usize> {
    let raw = *block_first_op.get(bid as usize)? as usize;
    if raw > fn_start && raw < fn_start + len { Some(raw - fn_start) } else { None }
}

// ── Pass 1: Linear RPO + Loop Depth + Slot Classification + Last-Use Liveness ────────────────────

fn analyze_fn(
    ops: &[Op],
    block_first_op: &[u32],
    fn_start: usize,
    is_darwin: bool,
    sc: &mut TpdeScratch,
) -> Option<FnPlan> {
    let n = ops.len();
    if n < 2 || ops[0].code != OP_PROLOGUE || !op_supported(&ops[0], is_darwin) {
        return None;
    }
    let frame_size = ops[0].a;
    let max_slot = (frame_size as usize).min(MAX_SLOTS);
    let mut has_calls = false;
    let mut has_paramstk = false;
    let mut out_args = 0u32;
    let mut min_slot = u32::MAX;

    sc.is_head.clear();
    sc.is_head.resize(n, false);
    sc.is_head[1] = true;

    for i in 1..n {
        let op = &ops[i];
        if !op_supported(op, is_darwin) {
            return None;
        }
        match op.code {
            OP_CALL | OP_CALLIND | OP_CALLEXT => has_calls = true,
            OP_TLSADDR if is_darwin => has_calls = true,
            OP_PARAMSTK | OP_PARAMADDR => has_paramstk = true,
            OP_FRAMEADDR => min_slot = min_slot.min(op.a),
            OP_COPYN => min_slot = min_slot.min(op.d).min(op.a),
            OP_ARGSTK => {
                let sz = if (op.flags & 7) == 1 { ty_size(op.ty) } else { ty_size(op.ty).max(8) };
                out_args = out_args.max(op.b.saturating_add(sz));
            }
            _ => {}
        }
        let (acc, na) = op_accesses(op);
        for a in &acc[..na] {
            min_slot = min_slot.min(slot_of(op, a.field));
        }
        if let Some(bid) = target_block_of(op) {
            let rel = resolve_rel_target(bid, block_first_op, fn_start, n)?;
            sc.is_head[rel] = true;
        }
        if ends_bb(op.code) && i + 1 < n {
            sc.is_head[i + 1] = true;
        }
    }
    out_args = out_args.next_multiple_of(16);
    if out_args > frame_size {
        return None;
    }
    let shift_step = if ops[0].d == 2 {
        16u32
    } else if (ops[0].d & crate::peephole::COMPACT_FAR_BIT) != 0 {
        (1u32 << ((ops[0].d >> 24) & 7)).max(16)
    } else {
        0u32
    };
    let (eff_frame_size, frame_shift) = if shift_step > 0 && min_slot != u32::MAX && min_slot >= out_args {
        let sh = (min_slot - out_args) & !(shift_step - 1);
        (frame_size.saturating_sub(sh), sh)
    } else if shift_step > 0 && min_slot == u32::MAX {
        (out_args, 0)
    } else {
        (frame_size, 0)
    };

    // Build basic blocks in layout order.
    sc.block_starts.clear();
    for i in 1..n {
        if sc.is_head[i] {
            sc.block_starts.push(i as u32);
        }
    }
    let nb = sc.block_starts.len();
    if nb == 0 || nb > 16_384 {
        return None;
    }
    sc.blocks.clear();
    for b in 0..nb {
        let start = sc.block_starts[b];
        let end = sc.block_starts.get(b + 1).copied().unwrap_or(n as u32);
        let mut succs = [u32::MAX; 2];
        let mut n_succs = 0u8;
        let last = &ops[(end - 1) as usize];
        let mut push_succ = |t: u32| {
            if n_succs < 2 && (n_succs == 0 || succs[0] != t) {
                succs[n_succs as usize] = t;
                n_succs += 1;
            }
        };
        if let Some(bid) = target_block_of(last)
            && let Some(rel) = resolve_rel_target(bid, block_first_op, fn_start, n)
            && let Ok(tb) = sc.block_starts.binary_search(&(rel as u32))
        {
            push_succ(tb as u32);
        }
        let falls_through = !matches!(last.code, OP_BR | OP_RET | OP_RETI | OP_TRAP | OP_TAILCALL | OP_TAILCALLIND);
        if falls_through && b + 1 < nb {
            push_succ((b + 1) as u32);
        }
        sc.blocks.push(TpdeBlock { start, end, succs, n_succs, loop_depth: 0 });
    }

    // Iterative RPO traversal from block 0 + back-edge loop depth detection.
    sc.dfs_vis.clear();
    sc.dfs_vis.resize(nb, 0);
    sc.rpo.clear();
    sc.dfs_stack.clear();
    sc.dfs_stack.push((0, 0));
    sc.dfs_vis[0] = 1;
    while let Some((b, k)) = sc.dfs_stack.pop() {
        let blk = sc.blocks[b as usize];
        if k < blk.n_succs {
            sc.dfs_stack.push((b, k + 1));
            let s = blk.succs[k as usize];
            if sc.dfs_vis[s as usize] == 0 {
                sc.dfs_vis[s as usize] = 1;
                sc.dfs_stack.push((s, 0));
            }
        } else {
            sc.rpo.push(b);
        }
    }
    sc.rpo.reverse();
    sc.rpo_pos.clear();
    sc.rpo_pos.resize(nb, u32::MAX);
    for (pos, &b) in sc.rpo.iter().enumerate() {
        sc.rpo_pos[b as usize] = pos as u32;
    }
    // Back-edge loop depth marking: any edge `u -> h` with `rpo_pos[h] <= rpo_pos[u]` marks `h..=u` in RPO.
    for (u_pos, &u) in sc.rpo.iter().enumerate() {
        let blk = sc.blocks[u as usize];
        for k in 0..blk.n_succs as usize {
            let h = blk.succs[k] as usize;
            let h_pos = sc.rpo_pos[h];
            if h_pos <= u_pos as u32 {
                for &mid in &sc.rpo[h_pos as usize..=u_pos] {
                    let d = &mut sc.blocks[mid as usize].loop_depth;
                    *d = (*d).saturating_add(1).min(4);
                }
            }
        }
    }

    // Slot classification across all reachable blocks.
    sc.reset_epoch(max_slot);
    let mut any_aliased = false;
    let out_lim = out_args as usize;
    if out_lim > 0 {
        sc.poison_range(0, out_lim, max_slot);
        any_aliased = true;
    }

    for rpo_i in 0..sc.rpo.len() {
        let b_u32 = sc.rpo[rpo_i];
        let blk = sc.blocks[b_u32 as usize];
        let weight_inc = 1u32 + 8u32 * blk.loop_depth as u32;
        for i in blk.start as usize..blk.end as usize {
            let op = &ops[i];
            match op.code {
                OP_FRAMEADDR => {
                    // Escaped frame address: conservatively poison `[op.a..max_slot)` so aliased objects and any
                    // interior pointer arithmetic stay 100% sound in memory.
                    sc.poison_range(op.a as usize, max_slot, max_slot);
                    any_aliased = true;
                }
                OP_COPYN => {
                    sc.poison_range(op.d as usize, (op.d + op.b) as usize, max_slot);
                    sc.poison_range(op.a as usize, (op.a + op.b) as usize, max_slot);
                    any_aliased = true;
                }
                OP_ADDOVF_U..=OP_MULOVF_S if (op.flags & 7) == 0 => {
                    // Writes both `d` and `d + tsz(ty)` (overflow bool byte).
                    let sz = tsz(op.ty) as usize;
                    sc.poison_range(op.d as usize, op.d as usize + sz + 1, max_slot);
                    any_aliased = true;
                }
                OP_SELECT if (op.flags & 7) == 0 => {
                    let sz = tsz(op.ty) as usize;
                    sc.poison_range(op.b as usize, op.b as usize + 2 * sz, max_slot);
                    any_aliased = true;
                }
                OP_MADD | OP_MSUB => {
                    let sz = tsz(op.ty) as usize;
                    sc.poison_range(op.a as usize, op.a as usize + 2 * sz, max_slot);
                    any_aliased = true;
                }
                OP_ATOMIC_CAS => {
                    let sz = tsz(op.ty) as usize;
                    sc.poison_range(op.d as usize, op.d as usize + sz + 1, max_slot);
                    sc.poison_range(op.b as usize, op.b as usize + 2 * sz, max_slot);
                    any_aliased = true;
                }
                _ => {}
            }
            let (acc, na) = op_accesses(op);
            for a in &acc[..na] {
                let off = slot_of(op, a.field) as usize;
                let sz = a.size as usize;
                if off + sz > max_slot {
                    return None;
                }
                // Specifically: `OP_SITOFP`/`OP_UITOFP` input is int, `OP_FPTOSI`/`OP_FPTOUI` input is FP,
                // `OP_LOAD`/`OP_LOAD_IDX`/`OP_STORE`/`OP_STORE_IDX` pointer operand is GPR.
                let is_fp_opnd = match op.code {
                    OP_FADD..=OP_FSQRT | OP_FPEXT | OP_FPTRUNC | OP_PARAMF | OP_RETVALF | OP_ARGF => true,
                    OP_FCMP_EQ..=OP_FCMP_GE => a.input,
                    OP_SITOFP | OP_UITOFP => !a.input,
                    OP_FPTOSI | OP_FPTOUI => a.input,
                    OP_COPY | OP_CONST | OP_PARAM | OP_RETVAL | OP_ARG | OP_ARGSTK | OP_PARAMSTK => is_fp_ty(op.ty),
                    OP_LOAD | OP_LOAD_IDX => !a.input && is_fp_ty(op.ty),
                    OP_STORE | OP_STORE_IDX => a.field == 1 && is_fp_ty(op.ty),
                    OP_SELECT => !a.input && is_fp_ty(op.ty),
                    _ => false,
                };
                // Only cache naturally-aligned slots reachable in 1-insn scaled `[sp, #off]` (`off / sz < 4096`) so
                // clean-slot spills/reloads NEVER touch `SCRATCH1`!
                let fits_uimm = sz > 0 && (off & (sz - 1)) == 0 && (off / sz) < 4096;
                let want_kind = if !fits_uimm {
                    KIND_POISON
                } else if is_fp_opnd {
                    if sz == 4 { KIND_F32 } else if sz == 8 { KIND_F64 } else { KIND_POISON }
                } else if matches!(sz, 1 | 2 | 4 | 8) {
                    sz as u8
                } else {
                    KIND_POISON
                };
                if want_kind == KIND_POISON {
                    sc.poison_range(off, off + sz, max_slot);
                    any_aliased = true;
                    continue;
                }
                let head = sc.slot_mut(off);
                if head.kind == 0 {
                    head.kind = want_kind;
                    head.first_bb = b_u32;
                    head.weight = weight_inc;
                    sc.clean_heads.push(off as u32);
                    for k in 1..sz {
                        let cont = sc.slot_mut(off + k);
                        if cont.kind != 0 {
                            sc.poison_range(off, off + sz, max_slot);
                            any_aliased = true;
                            break;
                        }
                        cont.kind = KIND_CONT;
                    }
                } else if head.kind == want_kind {
                    if head.first_bb != b_u32 {
                        head.first_bb = u32::MAX;
                        head.flags |= SLOT_CROSS_BB;
                    }
                    head.weight = head.weight.saturating_add(weight_inc);
                } else {
                    sc.poison_range(off, off + sz, max_slot);
                    any_aliased = true;
                }
            }
        }
    }

    // Per-block backward exact last-use liveness & call-crossing detection.
    sc.op_last_use.clear();
    sc.op_last_use.resize(n, 0);
    sc.op_next_use.clear();
    sc.op_next_use.resize(n, [u32::MAX; 2]);
    let mut any_cross_bb = false;
    for rpo_i in 0..sc.rpo.len() {
        let b_u32 = sc.rpo[rpo_i];
        let blk = sc.blocks[b_u32 as usize];
        sc.reset_bb_epoch(max_slot);
        let bb_ep = sc.bb_epoch;
        let mut seen_call = false;
        for i in (blk.start as usize..blk.end as usize).rev() {
            let op = &ops[i];
            let (acc, na) = op_accesses(op);
            // Process outputs first (definition kills liveness going backward).
            for a in &acc[..na] {
                if !a.input {
                    let off = slot_of(op, a.field) as usize;
                    if sc.bb_next_use[off].0 == bb_ep && seen_call {
                        if let Some(si) = sc.slots.get_mut(off).filter(|s| s.epoch == sc.epoch) {
                            si.flags |= SLOT_CALL_LIVE;
                        }
                    }
                    sc.bb_next_use[off] = (bb_ep, u32::MAX);
                }
            }
            if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) || (is_darwin && op.code == OP_TLSADDR) {
                seen_call = true;
                // Any slot live after this call is call-crossing!
                for &h in &sc.clean_heads {
                    let off = h as usize;
                    if sc.bb_next_use[off].0 == bb_ep && sc.bb_next_use[off].1 != u32::MAX {
                        sc.slots[off].flags |= SLOT_CALL_LIVE;
                    }
                }
            }
            // Process inputs: mark exact last-use bit if not live after op `i`.
            let mut in_idx = 0usize;
            for a in &acc[..na] {
                if a.input {
                    let off = slot_of(op, a.field) as usize;
                    let cur = if sc.bb_next_use[off].0 == bb_ep { sc.bb_next_use[off].1 } else { u32::MAX };
                    if in_idx < 2 {
                        sc.op_next_use[i][in_idx] = cur;
                    }
                    if cur == u32::MAX {
                        let bit = match a.field {
                            1 => 1u8,
                            2 => 2u8,
                            _ => 4u8,
                        };
                        sc.op_last_use[i] |= bit;
                    }
                    sc.bb_next_use[off] = (bb_ep, i as u32);
                    in_idx += 1;
                }
            }
        }
        // Any clean slot still live at entry of `blk` was read before being defined in `blk` -> cross-BB!
        for &h in &sc.clean_heads {
            let off = h as usize;
            if sc.bb_next_use[off].0 == bb_ep && sc.bb_next_use[off].1 != u32::MAX {
                let s = &mut sc.slots[off];
                if s.epoch == sc.epoch {
                    s.flags |= SLOT_CROSS_BB | SLOT_READ_BEFORE_DEF;
                }
            }
        }
    }

    // Select up to 8 hot cross-BB or call-crossing clean GPR slots for callee-saved `x19..=x26`.
    // Only allocate callee-saved pairs when the slot is hot enough (`weight >= 3` or call-live) so tiny leaf
    // functions stay 100% frameless with 0 callee-saved spills!
    sc.pin_cands.clear();
    let mut max_live_intra_gpr = 0usize;
    let mut max_live_intra_fpr = 0usize;
    for &h in &sc.clean_heads {
        let s = sc.slots[h as usize];
        if s.epoch != sc.epoch {
            continue;
        }
        let is_gpr = matches!(s.kind, 1 | 2 | 4 | 8);
        let is_fpr = matches!(s.kind, KIND_F32 | KIND_F64);
        if !is_gpr && !is_fpr {
            continue;
        }
        let cross = (s.flags & (SLOT_CROSS_BB | SLOT_CALL_LIVE)) != 0;
        if cross {
            any_cross_bb = true;
            if is_gpr && ((s.flags & SLOT_CALL_LIVE) != 0 || s.weight >= 3) {
                sc.pin_cands.push((s.weight, h));
            }
        } else if is_gpr {
            max_live_intra_gpr += 1;
        } else {
            max_live_intra_fpr += 1;
        }
    }
    sc.pin_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let n_pin = sc.pin_cands.len().min(PIN_GPRS.len());
    for k in 0..n_pin {
        let slot = sc.pin_cands[k].1 as usize;
        sc.slots[slot].pin_reg = PIN_GPRS[k];
    }
    let saved_gpr_pairs = n_pin.div_ceil(2) as u8;
    let mut saved_gpr_mask = 0u16;
    for p in 0..saved_gpr_pairs as u16 {
        saved_gpr_mask |= 3u16 << (2 * p);
    }

    let unpinned_cross_bb = any_cross_bb
        && sc.clean_heads.iter().any(|&h| {
            let s = sc.slots[h as usize];
            s.epoch == sc.epoch
                && s.kind != KIND_POISON
                && (s.flags & (SLOT_CROSS_BB | SLOT_CALL_LIVE)) != 0
                && s.pin_reg == 0xFF
        });
    let needs_stack = any_aliased
        || unpinned_cross_bb
        || max_live_intra_gpr > ROLLING_GPRS.len()
        || max_live_intra_fpr > ROLLING_FPRS.len()
        || has_calls;

    Some(FnPlan {
        frame_size: if needs_stack { eff_frame_size } else { 0 },
        frame_shift: if needs_stack { frame_shift } else { 0 },
        has_calls,
        has_paramstk,
        saved_gpr_pairs,
        saved_gpr_mask,
        is_darwin,
    })
}

// ── Direct ARM64 Machine-Word Encoder ────────────────────────────────────────────────────────────

#[inline]
fn movz(sf: u32, rd: u8, imm16: u16, hw: u32) -> u32 {
    (sf << 31) | 0x5280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd as u32)
}

#[inline]
fn movn(sf: u32, rd: u8, imm16: u16, hw: u32) -> u32 {
    (sf << 31) | 0x1280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd as u32)
}

#[inline]
fn movk(sf: u32, rd: u8, imm16: u16, hw: u32) -> u32 {
    (sf << 31) | 0x7280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd as u32)
}

#[inline]
fn mov_reg(sf: u32, rd: u8, rm: u8) -> u32 {
    (sf << 31) | 0x2A00_03E0 | ((rm as u32) << 16) | (rd as u32)
}

#[inline]
fn add_imm(sf: u32, rd: u8, rn: u8, imm12: u32, shift12: bool) -> u32 {
    (sf << 31) | 0x1100_0000 | ((shift12 as u32) << 22) | ((imm12 & 0xFFF) << 10) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn sub_imm(sf: u32, rd: u8, rn: u8, imm12: u32, shift12: bool) -> u32 {
    (sf << 31) | 0x5100_0000 | ((shift12 as u32) << 22) | ((imm12 & 0xFFF) << 10) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn adds_imm(sf: u32, rd: u8, rn: u8, imm12: u32) -> u32 {
    (sf << 31) | 0x3100_0000 | ((imm12 & 0xFFF) << 10) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn subs_imm(sf: u32, rd: u8, rn: u8, imm12: u32) -> u32 {
    (sf << 31) | 0x7100_0000 | ((imm12 & 0xFFF) << 10) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn add_reg(sf: u32, rd: u8, rn: u8, rm: u8, lsl: u32) -> u32 {
    (sf << 31) | 0x0B00_0000 | ((rm as u32) << 16) | ((lsl & 63) << 10) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn adds_reg(sf: u32, rd: u8, rn: u8, rm: u8) -> u32 {
    (sf << 31) | 0x2B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn sub_reg(sf: u32, rd: u8, rn: u8, rm: u8) -> u32 {
    (sf << 31) | 0x4B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn subs_reg(sf: u32, rd: u8, rn: u8, rm: u8) -> u32 {
    (sf << 31) | 0x6B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn logic_reg(sf: u32, opc: u32, rd: u8, rn: u8, rm: u8) -> u32 {
    // opc: 0 = and, 1 = orr, 2 = eor
    (sf << 31) | (opc << 29) | 0x0A00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn mvn_reg(sf: u32, rd: u8, rm: u8) -> u32 {
    (sf << 31) | 0x2A20_03E0 | ((rm as u32) << 16) | (rd as u32)
}

#[inline]
fn mul_reg(sf: u32, rd: u8, rn: u8, rm: u8) -> u32 {
    (sf << 31) | 0x1B00_7C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn msub_reg(sf: u32, rd: u8, rn: u8, rm: u8, ra: u8) -> u32 {
    (sf << 31) | 0x1B00_8000 | ((rm as u32) << 16) | ((ra as u32) << 10) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn mulh_reg(signed: bool, rd: u8, rn: u8, rm: u8) -> u32 {
    let base = if signed { 0x9B40_7C00 } else { 0x9BC0_7C00 };
    base | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn div_reg(sf: u32, signed: bool, rd: u8, rn: u8, rm: u8) -> u32 {
    (sf << 31) | 0x1AC0_0800 | ((signed as u32) << 10) | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn shift_reg(sf: u32, op2: u32, rd: u8, rn: u8, rm: u8) -> u32 {
    // op2: 0 = lslv, 1 = lsrv, 2 = asrv
    (sf << 31) | 0x1AC0_2000 | (op2 << 10) | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn ubfm(sf: u32, rd: u8, rn: u8, immr: u32, imms: u32) -> u32 {
    (sf << 31) | 0x5300_0000 | (sf << 22) | ((immr & 63) << 16) | ((imms & 63) << 10) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn sbfm(sf: u32, rd: u8, rn: u8, immr: u32, imms: u32) -> u32 {
    (sf << 31) | 0x1300_0000 | (sf << 22) | ((immr & 63) << 16) | ((imms & 63) << 10) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn cset(rd: u8, cond: u32) -> u32 {
    0x1A9F_07E0 | (((cond ^ 1) & 15) << 12) | (rd as u32)
}

#[inline]
fn csel(sf: u32, rd: u8, rn: u8, rm: u8, cond: u32) -> u32 {
    (sf << 31) | 0x1A80_0000 | ((rm as u32) << 16) | ((cond & 15) << 12) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn ldr_uimm(size: u32, rt: u8, rn: u8, off: u32) -> u32 {
    let imm12 = off >> size;
    debug_assert!(imm12 < 4096 && (off & ((1 << size) - 1)) == 0);
    (size << 30) | 0x3940_0000 | (imm12 << 10) | ((rn as u32) << 5) | (rt as u32)
}

#[inline]
fn str_uimm(size: u32, rt: u8, rn: u8, off: u32) -> u32 {
    let imm12 = off >> size;
    debug_assert!(imm12 < 4096 && (off & ((1 << size) - 1)) == 0);
    (size << 30) | 0x3900_0000 | (imm12 << 10) | ((rn as u32) << 5) | (rt as u32)
}

#[inline]
fn ldr_fp_uimm(is_f64: bool, rt: u8, rn: u8, off: u32) -> u32 {
    let size = if is_f64 { 3u32 } else { 2u32 };
    let imm12 = off >> size;
    debug_assert!(imm12 < 4096 && (off & ((1 << size) - 1)) == 0);
    (size << 30) | 0x3D40_0000 | (imm12 << 10) | ((rn as u32) << 5) | (rt as u32)
}

#[inline]
fn str_fp_uimm(is_f64: bool, rt: u8, rn: u8, off: u32) -> u32 {
    let size = if is_f64 { 3u32 } else { 2u32 };
    let imm12 = off >> size;
    debug_assert!(imm12 < 4096 && (off & ((1 << size) - 1)) == 0);
    (size << 30) | 0x3D00_0000 | (imm12 << 10) | ((rn as u32) << 5) | (rt as u32)
}

#[inline]
fn stp_x_signed(rt: u8, rt2: u8, rn: u8, simm_bytes: i32) -> u32 {
    let imm7 = ((simm_bytes / 8) as u32) & 0x7F;
    0xA900_0000 | (imm7 << 15) | ((rt2 as u32) << 10) | ((rn as u32) << 5) | (rt as u32)
}

#[inline]
fn ldp_x_signed(rt: u8, rt2: u8, rn: u8, simm_bytes: i32) -> u32 {
    let imm7 = ((simm_bytes / 8) as u32) & 0x7F;
    0xA940_0000 | (imm7 << 15) | ((rt2 as u32) << 10) | ((rn as u32) << 5) | (rt as u32)
}

#[inline]
fn fmov_reg(is_f64: bool, rd: u8, rn: u8) -> u32 {
    0x1E20_4000 | ((is_f64 as u32) << 22) | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn fmov_gpr_to_fpr(is_f64: bool, fd: u8, rn: u8) -> u32 {
    ((is_f64 as u32) << 31) | 0x1E27_0000 | ((is_f64 as u32) << 22) | ((rn as u32) << 5) | (fd as u32)
}

#[inline]
fn fmov_fpr_to_gpr(is_f64: bool, rd: u8, fn_reg: u8) -> u32 {
    ((is_f64 as u32) << 31) | 0x1E26_0000 | ((is_f64 as u32) << 22) | ((fn_reg as u32) << 5) | (rd as u32)
}

#[inline]
fn fp_bin(is_f64: bool, op_bits: u32, rd: u8, rn: u8, rm: u8) -> u32 {
    0x1E20_0000 | ((is_f64 as u32) << 22) | ((rm as u32) << 16) | op_bits | ((rn as u32) << 5) | (rd as u32)
}

#[inline]
fn fp_cmp(is_f64: bool, rn: u8, rm: u8) -> u32 {
    0x1E20_2000 | ((is_f64 as u32) << 22) | ((rm as u32) << 16) | ((rn as u32) << 5)
}

#[inline]
fn fcsel(is_f64: bool, rd: u8, rn: u8, rm: u8, cond: u32) -> u32 {
    0x1E20_0C00 | ((is_f64 as u32) << 22) | ((rm as u32) << 16) | ((cond & 15) << 12) | ((rn as u32) << 5) | (rd as u32)
}

// ── Pass 2: Fused ARM64 Isel + Rolling Regalloc + Direct Machine-Word Emission ───────────────────

#[derive(Clone, Copy)]
struct LiveSlot {
    slot: u32,
    ty: u8,
    dirty: bool,
    cross_bb: bool,
    next_use: u32,
}

struct Emitter<'a> {
    words: Vec<u32>,
    relocs: Vec<NativeReloc>,
    plan: &'a FnPlan,
    sc: &'a mut TpdeScratch,
    gpr: [Option<LiveSlot>; 7],
    fpr: [Option<LiveSlot>; 14],
}

impl<'a> Emitter<'a> {
    fn new(plan: &'a FnPlan, sc: &'a mut TpdeScratch, est_words: usize) -> Self {
        Self {
            words: Vec::with_capacity(est_words),
            relocs: Vec::new(),
            plan,
            sc,
            gpr: [None; 7],
            fpr: [None; 14],
        }
    }

    #[inline]
    fn emit(&mut self, w: u32) {
        self.words.push(w);
    }

    /// Materializes a 64-bit constant into `rd` using minimal `movz`/`movn` + `movk` words.
    fn emit_imm64(&mut self, rd: u8, val: u64, is_64: bool) {
        let v = if is_64 { val } else { (val as u32) as u64 };
        let sf = u32::from(is_64);
        let n_hw = if is_64 { 4 } else { 2 };
        let mut zero_hw = 0u32;
        let mut ones_hw = 0u32;
        for h in 0..n_hw {
            let chunk = ((v >> (h * 16)) & 0xFFFF) as u16;
            if chunk == 0 {
                zero_hw += 1;
            } else if chunk == 0xFFFF {
                ones_hw += 1;
            }
        }
        if zero_hw == n_hw {
            self.emit(movz(sf, rd, 0, 0));
            return;
        }
        if ones_hw > zero_hw {
            let mut first = true;
            for h in 0..n_hw {
                let chunk = ((v >> (h * 16)) & 0xFFFF) as u16;
                if chunk != 0xFFFF {
                    if first {
                        self.emit(movn(sf, rd, !chunk, h));
                        first = false;
                    } else {
                        self.emit(movk(sf, rd, chunk, h));
                    }
                }
            }
            if first {
                self.emit(movn(sf, rd, 0, 0));
            }
        } else {
            let mut first = true;
            for h in 0..n_hw {
                let chunk = ((v >> (h * 16)) & 0xFFFF) as u16;
                if chunk != 0 {
                    if first {
                        self.emit(movz(sf, rd, chunk, h));
                        first = false;
                    } else {
                        self.emit(movk(sf, rd, chunk, h));
                    }
                }
            }
        }
    }

    /// Emits `add/sub rd, rn, #off` (handling offsets > 4095 via shifted imm12 or `SCRATCH1`).
    fn emit_sp_add(&mut self, rd: u8, rn: u8, off: u32, is_sub: bool) {
        if off == 0 {
            if rd != rn {
                self.emit(add_imm(1, rd, rn, 0, false));
            }
            return;
        }
        let lo = off & 0xFFF;
        let hi = off >> 12;
        if hi == 0 {
            self.emit(if is_sub { sub_imm(1, rd, rn, lo, false) } else { add_imm(1, rd, rn, lo, false) });
        } else if hi < 4096 {
            self.emit(if is_sub { sub_imm(1, rd, rn, hi, true) } else { add_imm(1, rd, rn, hi, true) });
            if lo != 0 {
                self.emit(if is_sub { sub_imm(1, rd, rd, lo, false) } else { add_imm(1, rd, rd, lo, false) });
            }
        } else {
            self.emit_imm64(SCRATCH1, off as u64, true);
            self.emit(if is_sub { sub_reg(1, rd, rn, SCRATCH1) } else { add_reg(1, rd, rn, SCRATCH1, 0) });
        }
    }

    fn emit_load_slot_gpr(&mut self, rt: u8, slot: u32, ty: u8) {
        let sp_off = slot - self.plan.frame_shift;
        let size = TY_LOG2[ty as usize] as u32;
        if (sp_off & ((1 << size) - 1)) == 0 && (sp_off >> size) < 4096 {
            self.emit(ldr_uimm(size, rt, SP, sp_off));
        } else {
            self.emit_sp_add(SCRATCH1, SP, sp_off, false);
            self.emit(ldr_uimm(size, rt, SCRATCH1, 0));
        }
    }

    fn emit_store_raw_sp_gpr(&mut self, rt: u8, sp_off: u32, ty: u8) {
        let size = TY_LOG2[ty as usize] as u32;
        if (sp_off & ((1 << size) - 1)) == 0 && (sp_off >> size) < 4096 {
            self.emit(str_uimm(size, rt, SP, sp_off));
        } else {
            self.emit_sp_add(SCRATCH1, SP, sp_off, false);
            self.emit(str_uimm(size, rt, SCRATCH1, 0));
        }
    }

    fn emit_store_slot_gpr(&mut self, rt: u8, slot: u32, ty: u8) {
        self.emit_store_raw_sp_gpr(rt, slot - self.plan.frame_shift, ty);
    }

    fn emit_load_slot_fpr(&mut self, ft: u8, slot: u32, ty: u8) {
        let sp_off = slot - self.plan.frame_shift;
        let is_f64 = ty == TY_F64;
        let size = if is_f64 { 3u32 } else { 2u32 };
        if (sp_off & ((1 << size) - 1)) == 0 && (sp_off >> size) < 4096 {
            self.emit(ldr_fp_uimm(is_f64, ft, SP, sp_off));
        } else {
            self.emit_sp_add(SCRATCH1, SP, sp_off, false);
            self.emit(ldr_fp_uimm(is_f64, ft, SCRATCH1, 0));
        }
    }

    fn emit_store_raw_sp_fpr(&mut self, ft: u8, sp_off: u32, ty: u8) {
        let is_f64 = ty == TY_F64;
        let size = if is_f64 { 3u32 } else { 2u32 };
        if (sp_off & ((1 << size) - 1)) == 0 && (sp_off >> size) < 4096 {
            self.emit(str_fp_uimm(is_f64, ft, SP, sp_off));
        } else {
            self.emit_sp_add(SCRATCH1, SP, sp_off, false);
            self.emit(str_fp_uimm(is_f64, ft, SCRATCH1, 0));
        }
    }

    fn emit_store_slot_fpr(&mut self, ft: u8, slot: u32, ty: u8) {
        self.emit_store_raw_sp_fpr(ft, slot - self.plan.frame_shift, ty);
    }

    fn emit_prologue(&mut self) -> NativeUnwind {
        let p = self.plan;
        if !p.has_calls && !p.has_paramstk && p.saved_gpr_pairs == 0 {
            if p.frame_size > 0 {
                self.emit_sp_add(SP, SP, p.frame_size, true);
            }
            return NativeUnwind {
                frame_bytes: p.frame_size,
                saved_gpr_mask: 0,
                saved_fpr_mask: 0,
                has_fp_lr: false,
                frameless: true,
            };
        }
        let saved_bytes = u32::from(p.saved_gpr_pairs) * 16;
        let total_sub = p.frame_size + saved_bytes;
        // Exact Darwin `UNWIND_ARM64_MODE_FRAME` prologue:
        // `stp x29, x30, [sp, #-16]!; mov x29, sp; sub sp, sp, #total_sub; stp x20, x19, [x29, #-16]; ...`
        self.emit(0xA9BF_7BFD); // stp x29, x30, [sp, #-16]!
        self.emit(0x9100_03FD); // mov x29, sp
        if total_sub > 0 {
            self.emit_sp_add(SP, SP, total_sub, true);
        }
        for pair in 0..p.saved_gpr_pairs {
            let lo = 19 + 2 * pair;
            let hi = lo + 1;
            let off = -16 * (i32::from(pair) + 1);
            self.emit(stp_x_signed(hi, lo, FP, off));
        }
        NativeUnwind {
            frame_bytes: total_sub,
            saved_gpr_mask: p.saved_gpr_mask,
            saved_fpr_mask: 0,
            has_fp_lr: true,
            frameless: false,
        }
    }

    fn emit_epilogue_body(&mut self) {
        let p = self.plan;
        if !p.has_calls && !p.has_paramstk && p.saved_gpr_pairs == 0 {
            if p.frame_size > 0 {
                self.emit_sp_add(SP, SP, p.frame_size, false);
            }
            return;
        }
        for pair in (0..p.saved_gpr_pairs).rev() {
            let lo = 19 + 2 * pair;
            let hi = lo + 1;
            let off = -16 * (i32::from(pair) + 1);
            self.emit(ldp_x_signed(hi, lo, FP, off));
        }
        self.emit(0x9100_03BF); // mov sp, x29
        self.emit(0xA8C1_7BFD); // ldp x29, x30, [sp], #16
    }

    #[inline]
    fn pinned_reg(&self, slot: u32) -> Option<u8> {
        let s = self.sc.slot_info(slot as usize)?;
        (s.pin_reg != 0xFF).then_some(s.pin_reg)
    }

    #[inline]
    fn slot_cross_bb(&self, slot: u32) -> bool {
        self.sc.slot_info(slot as usize).is_some_and(|s| (s.flags & (SLOT_CROSS_BB | SLOT_CALL_LIVE)) != 0)
    }

    /// Finds a rolling GPR holding `slot`, or allocates/evicts one (never touching any reg in `avoid_mask`),
    /// loading `[sp, #slot]`.
    fn read_gpr(&mut self, slot: u32, ty: u8, next_use: u32, avoid_mask: u32) -> u8 {
        if let Some(pin) = self.pinned_reg(slot) {
            return pin;
        }
        if self.sc.is_clean_gpr(slot as usize).is_none() {
            let dst = if (avoid_mask & rbit(SCRATCH0)) != 0 { SCRATCH1 } else { SCRATCH0 };
            self.emit_load_slot_gpr(dst, slot, ty);
            return dst;
        }
        for idx in 0..ROLLING_GPRS.len() {
            if let Some(ls) = &mut self.gpr[idx]
                && ls.slot == slot
            {
                ls.next_use = next_use;
                return ROLLING_GPRS[idx];
            }
        }
        let idx = self.alloc_rolling_gpr(avoid_mask);
        let reg = ROLLING_GPRS[idx];
        self.emit_load_slot_gpr(reg, slot, ty);
        self.gpr[idx] = Some(LiveSlot {
            slot,
            ty,
            dirty: false,
            cross_bb: self.slot_cross_bb(slot),
            next_use,
        });
        reg
    }

    /// Allocates a destination physical GPR for `slot` (reusing existing rolling/pinned reg, or allocating a fresh
    /// rolling reg outside `avoid_mask` so live source operands are never evicted).
    fn def_gpr(&mut self, slot: u32, ty: u8, avoid_mask: u32) -> (u8, bool) {
        if let Some(pin) = self.pinned_reg(slot) {
            return (pin, false);
        }
        if self.sc.is_clean_gpr(slot as usize).is_none() {
            let dst = if (avoid_mask & rbit(SCRATCH0)) != 0 { SCRATCH1 } else { SCRATCH0 };
            return (dst, true);
        }
        for idx in 0..ROLLING_GPRS.len() {
            if let Some(ls) = &mut self.gpr[idx]
                && ls.slot == slot
            {
                ls.ty = ty;
                ls.dirty = true;
                ls.next_use = u32::MAX - 1;
                return (ROLLING_GPRS[idx], false);
            }
        }
        let idx = self.alloc_rolling_gpr(avoid_mask);
        let reg = ROLLING_GPRS[idx];
        self.gpr[idx] = Some(LiveSlot {
            slot,
            ty,
            dirty: true,
            cross_bb: self.slot_cross_bb(slot),
            next_use: u32::MAX - 1,
        });
        (reg, false)
    }

    /// Commits a destination write if `slot` was aliased (must write through to `[sp, #slot]`).
    #[inline]
    fn commit_gpr(&mut self, reg: u8, slot: u32, ty: u8, write_through: bool) {
        if write_through {
            self.emit_store_slot_gpr(reg, slot, ty);
        }
    }

    fn alloc_rolling_gpr(&mut self, avoid_mask: u32) -> usize {
        for idx in 0..ROLLING_GPRS.len() {
            if self.gpr[idx].is_none() && (avoid_mask & rbit(ROLLING_GPRS[idx])) == 0 {
                return idx;
            }
        }
        // Evict farthest-next-use victim outside `avoid_mask` (preferring clean non-dirty slots first).
        let mut best = usize::MAX;
        let mut best_score = 0u64;
        for idx in 0..ROLLING_GPRS.len() {
            if (avoid_mask & rbit(ROLLING_GPRS[idx])) != 0 {
                continue;
            }
            let ls = self.gpr[idx].unwrap();
            let score = ((u64::from(!ls.dirty)) << 33) | (ls.next_use as u64);
            if best == usize::MAX || score >= best_score {
                best_score = score;
                best = idx;
            }
        }
        debug_assert!(best < ROLLING_GPRS.len(), "rolling GPR pool exhausted by avoid_mask");
        if let Some(ev) = self.gpr[best].take()
            && ev.dirty
        {
            self.emit_store_slot_gpr(ROLLING_GPRS[best], ev.slot, ev.ty);
        }
        best
    }

    fn free_gpr_slot(&mut self, slot: u32) {
        for idx in 0..ROLLING_GPRS.len() {
            if let Some(ls) = self.gpr[idx]
                && ls.slot == slot
            {
                if ls.dirty && ls.cross_bb {
                    self.emit_store_slot_gpr(ROLLING_GPRS[idx], ls.slot, ls.ty);
                }
                self.gpr[idx] = None;
                return;
            }
        }
    }

    fn read_fpr(&mut self, slot: u32, ty: u8, next_use: u32, avoid_mask: u32) -> u8 {
        if self.sc.is_clean_fpr(slot as usize).is_none() {
            let dst = if (avoid_mask & rbit(FSCRATCH0)) != 0 { FSCRATCH1 } else { FSCRATCH0 };
            self.emit_load_slot_fpr(dst, slot, ty);
            return dst;
        }
        for idx in 0..ROLLING_FPRS.len() {
            if let Some(ls) = &mut self.fpr[idx]
                && ls.slot == slot
            {
                ls.next_use = next_use;
                return ROLLING_FPRS[idx];
            }
        }
        let idx = self.alloc_rolling_fpr(avoid_mask);
        let reg = ROLLING_FPRS[idx];
        self.emit_load_slot_fpr(reg, slot, ty);
        self.fpr[idx] = Some(LiveSlot {
            slot,
            ty,
            dirty: false,
            cross_bb: self.slot_cross_bb(slot),
            next_use,
        });
        reg
    }

    fn def_fpr(&mut self, slot: u32, ty: u8, avoid_mask: u32) -> (u8, bool) {
        if self.sc.is_clean_fpr(slot as usize).is_none() {
            let dst = if (avoid_mask & rbit(FSCRATCH0)) != 0 { FSCRATCH1 } else { FSCRATCH0 };
            return (dst, true);
        }
        for idx in 0..ROLLING_FPRS.len() {
            if let Some(ls) = &mut self.fpr[idx]
                && ls.slot == slot
            {
                ls.ty = ty;
                ls.dirty = true;
                ls.next_use = u32::MAX - 1;
                return (ROLLING_FPRS[idx], false);
            }
        }
        let idx = self.alloc_rolling_fpr(avoid_mask);
        let reg = ROLLING_FPRS[idx];
        self.fpr[idx] = Some(LiveSlot {
            slot,
            ty,
            dirty: true,
            cross_bb: self.slot_cross_bb(slot),
            next_use: u32::MAX - 1,
        });
        (reg, false)
    }

    #[inline]
    fn commit_fpr(&mut self, reg: u8, slot: u32, ty: u8, write_through: bool) {
        if write_through {
            self.emit_store_slot_fpr(reg, slot, ty);
        }
    }

    fn alloc_rolling_fpr(&mut self, avoid_mask: u32) -> usize {
        for idx in 0..ROLLING_FPRS.len() {
            if self.fpr[idx].is_none() && (avoid_mask & rbit(ROLLING_FPRS[idx])) == 0 {
                return idx;
            }
        }
        let mut best = usize::MAX;
        let mut best_score = 0u64;
        for idx in 0..ROLLING_FPRS.len() {
            if (avoid_mask & rbit(ROLLING_FPRS[idx])) != 0 {
                continue;
            }
            let ls = self.fpr[idx].unwrap();
            let score = ((u64::from(!ls.dirty)) << 33) | (ls.next_use as u64);
            if best == usize::MAX || score >= best_score {
                best_score = score;
                best = idx;
            }
        }
        debug_assert!(best < ROLLING_FPRS.len(), "rolling FPR pool exhausted by avoid_mask");
        if let Some(ev) = self.fpr[best].take()
            && ev.dirty
        {
            self.emit_store_slot_fpr(ROLLING_FPRS[best], ev.slot, ev.ty);
        }
        best
    }

    fn free_fpr_slot(&mut self, slot: u32) {
        for idx in 0..ROLLING_FPRS.len() {
            if let Some(ls) = self.fpr[idx]
                && ls.slot == slot
            {
                if ls.dirty && ls.cross_bb {
                    self.emit_store_slot_fpr(ROLLING_FPRS[idx], ls.slot, ls.ty);
                }
                self.fpr[idx] = None;
                return;
            }
        }
    }

    /// Flushes all dirty cross-BB (or call-live) rolling registers and clears caller-saved state.
    fn flush_caller_saved(&mut self, for_call: bool) {
        for idx in 0..ROLLING_GPRS.len() {
            if let Some(ls) = self.gpr[idx].take()
                && ls.dirty
                && (ls.cross_bb || for_call)
            {
                self.emit_store_slot_gpr(ROLLING_GPRS[idx], ls.slot, ls.ty);
            }
        }
        for idx in 0..ROLLING_FPRS.len() {
            if let Some(ls) = self.fpr[idx].take()
                && ls.dirty
                && (ls.cross_bb || for_call)
            {
                self.emit_store_slot_fpr(ROLLING_FPRS[idx], ls.slot, ls.ty);
            }
        }
    }

    fn emit_branch_to(&mut self, target_blk: u32, kind: FixupKind) {
        let word_idx = self.words.len() as u32;
        let known = self.sc.block_word_off[target_blk as usize];
        if known != u32::MAX {
            let diff = known as i64 - word_idx as i64;
            if let Some(w) = encode_branch(kind, diff) {
                self.emit(w);
                return;
            }
        }
        self.emit(0xD503_201F); // patched in fixup sweep
        self.sc.fixups.push(BranchFixup { word_idx, target_blk, kind });
    }

    fn emit_sign_extend_narrow(&mut self, dst: u8, src: u8, ty: u8, to64: bool) -> u8 {
        match ty {
            TY_I8 => {
                self.emit(sbfm(u32::from(to64), dst, src, 0, 7));
                dst
            }
            TY_I16 => {
                self.emit(sbfm(u32::from(to64), dst, src, 0, 15));
                dst
            }
            TY_I32 if to64 => {
                self.emit(sbfm(1, dst, src, 0, 31));
                dst
            }
            _ => src,
        }
    }

    fn emit_zero_extend_narrow(&mut self, dst: u8, src: u8, ty: u8) -> u8 {
        match ty {
            TY_I8 => {
                self.emit(ubfm(0, dst, src, 0, 7));
                dst
            }
            TY_I16 => {
                self.emit(ubfm(0, dst, src, 0, 15));
                dst
            }
            _ => src,
        }
    }

    fn emit_compare_regs(&mut self, ty: u8, cmp_idx: u8, ra: u8, rb: u8) -> u32 {
        let signed = cmp_idx >= 4;
        let sf = u32::from(matches!(ty, TY_I64 | TY_PTR));
        let (la, lb) = if signed {
            (
                self.emit_sign_extend_narrow(SCRATCH0, ra, ty, false),
                self.emit_sign_extend_narrow(SCRATCH1, rb, ty, false),
            )
        } else {
            (
                self.emit_zero_extend_narrow(SCRATCH0, ra, ty),
                self.emit_zero_extend_narrow(SCRATCH1, rb, ty),
            )
        };
        self.emit(subs_reg(sf, XZR, la, lb));
        [COND_EQ, COND_NE, COND_LO, COND_LS, COND_LT, COND_LE][cmp_idx as usize]
    }

    fn emit_compare_imm(&mut self, ty: u8, cmp_idx: u8, ra: u8, imm: u32) -> u32 {
        let signed = cmp_idx >= 4;
        let sf = u32::from(matches!(ty, TY_I64 | TY_PTR));
        let la = if signed {
            self.emit_sign_extend_narrow(SCRATCH0, ra, ty, false)
        } else {
            self.emit_zero_extend_narrow(SCRATCH0, ra, ty)
        };
        if imm < 4096 {
            self.emit(subs_imm(sf, XZR, la, imm));
        } else {
            self.emit_imm64(SCRATCH1, imm as u64, sf == 1);
            self.emit(subs_reg(sf, XZR, la, SCRATCH1));
        }
        [COND_EQ, COND_NE, COND_LO, COND_LS, COND_LT, COND_LE][cmp_idx as usize]
    }

    fn emit_copy_bytes(&mut self, dst_ptr: u8, src_ptr: u8, mut nbytes: u32) {
        let mut off = 0u32;
        if nbytes >= 64 {
            let mut cur_off = 0u32;
            while cur_off + 8 <= nbytes {
                self.emit(ldr_uimm(3, SCRATCH0, src_ptr, cur_off));
                self.emit(str_uimm(3, SCRATCH0, dst_ptr, cur_off));
                cur_off += 8;
            }
            off = cur_off;
            nbytes -= cur_off;
        }
        for &(sz, step) in &[(3u32, 8u32), (2, 4), (1, 2), (0, 1)] {
            while nbytes >= step {
                if (off & (step - 1)) == 0 && (off >> sz) < 4096 {
                    self.emit(ldr_uimm(sz, SCRATCH0, src_ptr, off));
                    self.emit(str_uimm(sz, SCRATCH0, dst_ptr, off));
                } else {
                    self.emit_sp_add(SCRATCH1, src_ptr, off, false);
                    self.emit(ldr_uimm(sz, SCRATCH0, SCRATCH1, 0));
                    self.emit_sp_add(SCRATCH1, dst_ptr, off, false);
                    self.emit(str_uimm(sz, SCRATCH0, SCRATCH1, 0));
                }
                off += step;
                nbytes -= step;
            }
        }
    }

    fn emit_op(
        &mut self,
        ops: &[Op],
        i: usize,
        block_first_op: &[u32],
        fn_start: usize,
        next_rpo_blk: Option<u32>,
    ) -> bool {
        let op = &ops[i];
        let sub = (op.flags & 7) as u8;
        let last_use = self.sc.op_last_use[i];
        let next_uses = self.sc.op_next_use[i];

        match op.code {
            OP_NOP => {}
            OP_CONST => {
                let raw = (op.a as u64) | ((op.b as u64) << 32);
                if is_fp_ty(op.ty) {
                    let is_f64 = op.ty == TY_F64;
                    let (fd, wt) = self.def_fpr(op.d, op.ty, 0);
                    self.emit_imm64(SCRATCH0, raw, is_f64);
                    self.emit(fmov_gpr_to_fpr(is_f64, fd, SCRATCH0));
                    self.commit_fpr(fd, op.d, op.ty, wt);
                } else {
                    let is_64 = matches!(op.ty, TY_I64 | TY_PTR);
                    let (rd, wt) = self.def_gpr(op.d, op.ty, 0);
                    self.emit_imm64(rd, raw, is_64);
                    self.commit_gpr(rd, op.d, op.ty, wt);
                }
            }
            OP_COPY => {
                if is_fp_ty(op.ty) {
                    let is_f64 = op.ty == TY_F64;
                    let fa = self.read_fpr(op.a, op.ty, next_uses[0], 0);
                    let (fd, wt) = self.def_fpr(op.d, op.ty, rbit(fa));
                    if fd != fa {
                        self.emit(fmov_reg(is_f64, fd, fa));
                    }
                    self.commit_fpr(fd, op.d, op.ty, wt);
                    if (last_use & 1) != 0 && op.a != op.d {
                        self.free_fpr_slot(op.a);
                    }
                } else {
                    let sf = u32::from(matches!(op.ty, TY_I64 | TY_PTR));
                    let ra = self.read_gpr(op.a, op.ty, next_uses[0], 0);
                    let (rd, wt) = self.def_gpr(op.d, op.ty, rbit(ra));
                    if rd != ra {
                        self.emit(mov_reg(sf, rd, ra));
                    }
                    self.commit_gpr(rd, op.d, op.ty, wt);
                    if (last_use & 1) != 0 && op.a != op.d {
                        self.free_gpr_slot(op.a);
                    }
                }
            }
            OP_COPYN => {
                // Direct `[sp + a .. +b] -> [sp + d .. +b]` copy; flush nothing (both ranges poisoned in Pass 1).
                let sh = self.plan.frame_shift;
                let mut off = 0u32;
                let mut rem = op.b;
                for &(sz, step) in &[(3u32, 8u32), (2, 4), (1, 2), (0, 1)] {
                    while rem >= step {
                        let s_off = op.a - sh + off;
                        let d_off = op.d - sh + off;
                        if (s_off & (step - 1)) == 0 && (s_off >> sz) < 4096 {
                            self.emit(ldr_uimm(sz, SCRATCH0, SP, s_off));
                        } else {
                            self.emit_sp_add(SCRATCH1, SP, s_off, false);
                            self.emit(ldr_uimm(sz, SCRATCH0, SCRATCH1, 0));
                        }
                        if (d_off & (step - 1)) == 0 && (d_off >> sz) < 4096 {
                            self.emit(str_uimm(sz, SCRATCH0, SP, d_off));
                        } else {
                            self.emit_sp_add(SCRATCH1, SP, d_off, false);
                            self.emit(str_uimm(sz, SCRATCH0, SCRATCH1, 0));
                        }
                        off += step;
                        rem -= step;
                    }
                }
            }
            OP_MEMCPY => {
                let ra = self.read_gpr(op.a, TY_PTR, next_uses[0], 0);
                let rd_ptr = self.read_gpr(op.d, TY_PTR, next_uses[1], rbit(SCRATCH0) | rbit(ra));
                // Ensure neither pointer is `SCRATCH0`/`SCRATCH1` before `emit_copy_bytes` uses scratch regs.
                if is_scratch_gpr(ra) || is_scratch_gpr(rd_ptr) {
                    self.flush_caller_saved(true);
                    let src_r = if let Some(p) = self.pinned_reg(op.a) {
                        p
                    } else {
                        self.emit_load_slot_gpr(9, op.a, TY_PTR);
                        9
                    };
                    let dst_r = if let Some(p) = self.pinned_reg(op.d) {
                        p
                    } else {
                        self.emit_load_slot_gpr(10, op.d, TY_PTR);
                        10
                    };
                    self.emit_copy_bytes(dst_r, src_r, op.b);
                } else {
                    self.emit_copy_bytes(rd_ptr, ra, op.b);
                }
                if (last_use & 1) != 0 {
                    self.free_gpr_slot(op.a);
                }
                if (last_use & 4) != 0 {
                    self.free_gpr_slot(op.d);
                }
            }
            OP_FRAMEADDR => {
                let (rd, wt) = self.def_gpr(op.d, TY_PTR, 0);
                self.emit_sp_add(rd, SP, op.a - self.plan.frame_shift, false);
                self.commit_gpr(rd, op.d, TY_PTR, wt);
            }
            OP_PARAMADDR => {
                let (rd, wt) = self.def_gpr(op.d, TY_PTR, 0);
                self.emit(add_imm(1, rd, FP, op.a, false));
                self.commit_gpr(rd, op.d, TY_PTR, wt);
            }
            OP_GLOBALADDR => {
                let (rd, wt) = self.def_gpr(op.d, TY_PTR, 0);
                let word = self.words.len() as u32;
                match sub {
                    0 => {
                        self.emit(0x9000_0000 | (rd as u32));
                        self.emit(0x9100_0000 | ((rd as u32) << 5) | (rd as u32));
                        self.relocs.push(NativeReloc::DataAddr { word, off: op.a });
                    }
                    1 => {
                        self.emit(0x9000_0000 | (rd as u32));
                        self.emit(0x9100_0000 | ((rd as u32) << 5) | (rd as u32));
                        self.relocs.push(NativeReloc::RodataAddr { word, off: op.a });
                    }
                    _ => {
                        self.emit(0x9000_0000 | (rd as u32));
                        self.emit(0xF940_0000 | ((rd as u32) << 5) | (rd as u32));
                        self.relocs.push(NativeReloc::ExtDataGot { word, import: op.a });
                    }
                }
                self.commit_gpr(rd, op.d, TY_PTR, wt);
            }
            OP_FUNCADDR => {
                let (rd, wt) = self.def_gpr(op.d, TY_PTR, 0);
                let word = self.words.len() as u32;
                self.emit(0x9000_0000 | (rd as u32));
                self.emit(0x9100_0000 | ((rd as u32) << 5) | (rd as u32));
                self.relocs.push(NativeReloc::FuncAddr { word, func: op.a });
                self.commit_gpr(rd, op.d, TY_PTR, wt);
            }
            OP_TLSADDR => {
                if self.plan.is_darwin {
                    self.flush_caller_saved(true);
                    let word = self.words.len() as u32;
                    self.emit(0x9000_0000); // adrp x0, tlv@PAGE
                    self.emit(0x9100_0000); // add x0, x0, tlv@PAGEOFF
                    self.relocs.push(NativeReloc::TlsAddr { word, tlv: op.a });
                    self.emit(ldr_uimm(3, SCRATCH0, 0, 0)); // ldr x16, [x0]
                    self.emit(0xD63F_0200); // blr x16
                    let (rd, wt) = self.def_gpr(op.d, TY_PTR, 0);
                    self.emit(mov_reg(1, rd, 0));
                    self.commit_gpr(rd, op.d, TY_PTR, wt);
                } else {
                    let (rd, wt) = self.def_gpr(op.d, TY_PTR, 0);
                    self.emit(0xD53B_D040 | (rd as u32)); // mrs x{rd}, tpidr_el0
                    let word = self.words.len() as u32;
                    self.emit(0x9140_0000 | ((rd as u32) << 5) | (rd as u32));
                    self.emit(0x9100_0000 | ((rd as u32) << 5) | (rd as u32));
                    self.relocs.push(NativeReloc::Arm64TlsLocalExec { word, tlv: op.a });
                    self.commit_gpr(rd, op.d, TY_PTR, wt);
                }
            }
            OP_LOAD => {
                let ptr = self.read_gpr(op.a, TY_PTR, next_uses[0], 0);
                let size = TY_LOG2[op.ty as usize] as u32;
                let off = op.b;
                let base = if (off & ((1 << size) - 1)) == 0 && (off >> size) < 4096 {
                    ptr
                } else {
                    self.emit_sp_add(SCRATCH1, ptr, off, false);
                    SCRATCH1
                };
                let eff_off = if base == ptr { off } else { 0 };
                if is_fp_ty(op.ty) {
                    let (fd, wt) = self.def_fpr(op.d, op.ty, 0);
                    self.emit(ldr_fp_uimm(op.ty == TY_F64, fd, base, eff_off));
                    self.commit_fpr(fd, op.d, op.ty, wt);
                } else {
                    let (rd, wt) = self.def_gpr(op.d, op.ty, rbit(base));
                    self.emit(ldr_uimm(size, rd, base, eff_off));
                    self.commit_gpr(rd, op.d, op.ty, wt);
                }
                if (last_use & 1) != 0 && op.a != op.d {
                    self.free_gpr_slot(op.a);
                }
            }
            OP_STORE => {
                let ptr = self.read_gpr(op.d, TY_PTR, next_uses[0], 0);
                let size = TY_LOG2[op.ty as usize] as u32;
                let off = op.b;
                if is_fp_ty(op.ty) {
                    let fv = self.read_fpr(op.a, op.ty, next_uses[1], 0);
                    if (off & ((1 << size) - 1)) == 0 && (off >> size) < 4096 {
                        self.emit(str_fp_uimm(op.ty == TY_F64, fv, ptr, off));
                    } else {
                        self.emit_sp_add(SCRATCH1, ptr, off, false);
                        self.emit(str_fp_uimm(op.ty == TY_F64, fv, SCRATCH1, 0));
                    }
                    if (last_use & 1) != 0 {
                        self.free_fpr_slot(op.a);
                    }
                } else {
                    let val = self.read_gpr(op.a, op.ty, next_uses[1], rbit(SCRATCH0) | rbit(ptr));
                    if (off & ((1 << size) - 1)) == 0 && (off >> size) < 4096 {
                        self.emit(str_uimm(size, val, ptr, off));
                    } else {
                        let tmp = if val == SCRATCH1 || ptr == SCRATCH1 {
                            if val == SCRATCH0 || ptr == SCRATCH0 {
                                // Both operands in scratch: reload ptr via stack cleanly.
                                self.emit_load_slot_gpr(SCRATCH1, op.d, TY_PTR);
                                SCRATCH1
                            } else {
                                SCRATCH0
                            }
                        } else {
                            SCRATCH1
                        };
                        self.emit_sp_add(tmp, ptr, off, false);
                        self.emit(str_uimm(size, val, tmp, 0));
                    }
                    if (last_use & 1) != 0 {
                        self.free_gpr_slot(op.a);
                    }
                }
                if (last_use & 4) != 0 {
                    self.free_gpr_slot(op.d);
                }
            }
            OP_LOAD_IDX => {
                let ptr = self.read_gpr(op.a, TY_PTR, next_uses[0], 0);
                let idx = self.read_gpr(op.b, TY_I64, next_uses[1], rbit(SCRATCH0) | rbit(ptr));
                self.emit(add_reg(1, SCRATCH1, ptr, idx, u32::from(sub)));
                let size = TY_LOG2[op.ty as usize] as u32;
                if is_fp_ty(op.ty) {
                    let (fd, wt) = self.def_fpr(op.d, op.ty, 0);
                    self.emit(ldr_fp_uimm(op.ty == TY_F64, fd, SCRATCH1, 0));
                    self.commit_fpr(fd, op.d, op.ty, wt);
                } else {
                    let (rd, wt) = self.def_gpr(op.d, op.ty, rbit(SCRATCH1));
                    self.emit(ldr_uimm(size, rd, SCRATCH1, 0));
                    self.commit_gpr(rd, op.d, op.ty, wt);
                }
                if (last_use & 1) != 0 && op.a != op.d {
                    self.free_gpr_slot(op.a);
                }
                if (last_use & 2) != 0 && op.b != op.d {
                    self.free_gpr_slot(op.b);
                }
            }
            OP_STORE_IDX => {
                let size = TY_LOG2[op.ty as usize] as u32;
                let ptr = self.read_gpr(op.d, TY_PTR, next_uses[0], 0);
                let idx = self.read_gpr(op.b, TY_I64, next_uses[1], rbit(SCRATCH0) | rbit(ptr));
                if is_fp_ty(op.ty) {
                    // Read FP value BEFORE computing address into `SCRATCH1` so far FP loads cannot clobber `SCRATCH1`.
                    let fv = self.read_fpr(op.a, op.ty, u32::MAX, 0);
                    self.emit(add_reg(1, SCRATCH1, ptr, idx, u32::from(sub)));
                    self.emit(str_fp_uimm(op.ty == TY_F64, fv, SCRATCH1, 0));
                    if (last_use & 1) != 0 {
                        self.free_fpr_slot(op.a);
                    }
                } else if is_scratch_gpr(ptr) || is_scratch_gpr(idx) {
                    // Flush rolling regs and materialize in `x9`/`x10` so `op.a` can freely use scratch regs.
                    self.flush_caller_saved(true);
                    let pr = if let Some(p) = self.pinned_reg(op.d) {
                        p
                    } else {
                        self.emit_load_slot_gpr(9, op.d, TY_PTR);
                        9
                    };
                    let ir = if let Some(p) = self.pinned_reg(op.b) {
                        p
                    } else {
                        self.emit_load_slot_gpr(10, op.b, TY_I64);
                        10
                    };
                    let vr = if let Some(p) = self.pinned_reg(op.a) {
                        p
                    } else {
                        self.emit_load_slot_gpr(SCRATCH0, op.a, op.ty);
                        SCRATCH0
                    };
                    self.emit(add_reg(1, SCRATCH1, pr, ir, u32::from(sub)));
                    self.emit(str_uimm(size, vr, SCRATCH1, 0));
                } else {
                    let val = self.read_gpr(op.a, op.ty, u32::MAX, rbit(ptr) | rbit(idx));
                    self.emit(add_reg(1, SCRATCH1, ptr, idx, u32::from(sub)));
                    self.emit(str_uimm(size, val, SCRATCH1, 0));
                    if (last_use & 1) != 0 {
                        self.free_gpr_slot(op.a);
                    }
                }
                if (last_use & 4) != 0 {
                    self.free_gpr_slot(op.d);
                }
                if (last_use & 2) != 0 {
                    self.free_gpr_slot(op.b);
                }
            }
            OP_PTRIDX => {
                let ptr = self.read_gpr(op.a, TY_PTR, next_uses[0], 0);
                let idx = self.read_gpr(op.b, TY_I64, next_uses[1], rbit(SCRATCH0) | rbit(ptr));
                let (rd, wt) = self.def_gpr(op.d, op.ty, rbit(SCRATCH1) | rbit(ptr) | rbit(idx));
                self.emit(add_reg(1, rd, ptr, idx, u32::from(sub)));
                self.commit_gpr(rd, op.d, op.ty, wt);
                if (last_use & 1) != 0 && op.a != op.d {
                    self.free_gpr_slot(op.a);
                }
                if (last_use & 2) != 0 && op.b != op.d {
                    self.free_gpr_slot(op.b);
                }
            }
            OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_LSHR | OP_ASHR | OP_UDIV | OP_SDIV
            | OP_UREM | OP_SREM => {
                let sf = u32::from(matches!(op.ty, TY_I64 | TY_PTR));
                let ra = self.read_gpr(op.a, op.ty, next_uses[0], 0);
                let rb = self.read_gpr(op.b, op.ty, next_uses[1], rbit(SCRATCH0) | rbit(ra));
                let (rd, wt) = self.def_gpr(op.d, op.ty, rbit(SCRATCH1) | rbit(ra) | rbit(rb));
                match op.code {
                    OP_ADD => self.emit(add_reg(sf, rd, ra, rb, 0)),
                    OP_SUB => self.emit(sub_reg(sf, rd, ra, rb)),
                    OP_MUL => self.emit(mul_reg(sf, rd, ra, rb)),
                    OP_AND => self.emit(logic_reg(sf, 0, rd, ra, rb)),
                    OP_OR => self.emit(logic_reg(sf, 1, rd, ra, rb)),
                    OP_XOR => self.emit(logic_reg(sf, 2, rd, ra, rb)),
                    OP_SHL => self.emit(shift_reg(sf, 0, rd, ra, rb)),
                    OP_LSHR => {
                        let la = self.emit_zero_extend_narrow(SCRATCH0, ra, op.ty);
                        self.emit(shift_reg(sf, 1, rd, la, rb));
                    }
                    OP_ASHR => {
                        let la = self.emit_sign_extend_narrow(SCRATCH0, ra, op.ty, false);
                        self.emit(shift_reg(sf, 2, rd, la, rb));
                    }
                    OP_UDIV | OP_SDIV => {
                        let signed = op.code == OP_SDIV;
                        let (la, lb) = if signed {
                            (
                                self.emit_sign_extend_narrow(SCRATCH0, ra, op.ty, false),
                                self.emit_sign_extend_narrow(SCRATCH1, rb, op.ty, false),
                            )
                        } else {
                            (
                                self.emit_zero_extend_narrow(SCRATCH0, ra, op.ty),
                                self.emit_zero_extend_narrow(SCRATCH1, rb, op.ty),
                            )
                        };
                        self.emit(div_reg(sf, signed, rd, la, lb));
                    }
                    OP_UREM | OP_SREM => {
                        let signed = op.code == OP_SREM;
                        let (la, lb) = if signed {
                            (
                                self.emit_sign_extend_narrow(SCRATCH0, ra, op.ty, false),
                                self.emit_sign_extend_narrow(SCRATCH1, rb, op.ty, false),
                            )
                        } else {
                            (
                                self.emit_zero_extend_narrow(SCRATCH0, ra, op.ty),
                                self.emit_zero_extend_narrow(SCRATCH1, rb, op.ty),
                            )
                        };
                        // `rd = la - (la / lb) * lb` — compute `q = la / lb` into `rd` ONLY if `rd != la && rd != lb`.
                        if rd != la && rd != lb {
                            self.emit(div_reg(sf, signed, rd, la, lb));
                            self.emit(msub_reg(sf, rd, rd, lb, la));
                        } else {
                            // `la` or `lb` collides with `rd`: compute `q` into a spare scratch if free, else safe seq.
                            let q = if la != SCRATCH0 && lb != SCRATCH0 {
                                SCRATCH0
                            } else if la != SCRATCH1 && lb != SCRATCH1 {
                                SCRATCH1
                            } else {
                                // Both scratch regs hold extended narrow `la`/`lb`; flush and use `x9`/`x10` safely.
                                self.flush_caller_saved(true);
                                self.emit_load_slot_gpr(9, op.a, op.ty);
                                self.emit_load_slot_gpr(10, op.b, op.ty);
                                let ea = if signed {
                                    self.emit_sign_extend_narrow(9, 9, op.ty, false)
                                } else {
                                    self.emit_zero_extend_narrow(9, 9, op.ty)
                                };
                                let eb = if signed {
                                    self.emit_sign_extend_narrow(10, 10, op.ty, false)
                                } else {
                                    self.emit_zero_extend_narrow(10, 10, op.ty)
                                };
                                self.emit(div_reg(sf, signed, SCRATCH0, ea, eb));
                                self.emit(msub_reg(sf, SCRATCH0, SCRATCH0, eb, ea));
                                self.emit_store_slot_gpr(SCRATCH0, op.d, op.ty);
                                return true;
                            };
                            self.emit(div_reg(sf, signed, q, la, lb));
                            self.emit(msub_reg(sf, rd, q, lb, la));
                        }
                    }
                    _ => unreachable!(),
                }
                self.commit_gpr(rd, op.d, op.ty, wt);
                if (last_use & 1) != 0 && op.a != op.d {
                    self.free_gpr_slot(op.a);
                }
                if (last_use & 2) != 0 && op.b != op.d {
                    self.free_gpr_slot(op.b);
                }
            }
            OP_ADDI | OP_SUBI | OP_ANDI | OP_ORI | OP_XORI | OP_SHLI | OP_LSHRI | OP_ASHRI => {
                let sf = u32::from(matches!(op.ty, TY_I64 | TY_PTR));
                let bits = if sf == 1 { 64u32 } else { 32u32 };
                let ra = self.read_gpr(op.a, op.ty, next_uses[0], 0);
                let (rd, wt) = self.def_gpr(op.d, op.ty, rbit(ra));
                match op.code {
                    OP_ADDI => {
                        if op.b < 4096 {
                            self.emit(add_imm(sf, rd, ra, op.b, false));
                        } else {
                            self.emit_imm64(SCRATCH1, op.b as u64, sf == 1);
                            self.emit(add_reg(sf, rd, ra, SCRATCH1, 0));
                        }
                    }
                    OP_SUBI => {
                        if op.b < 4096 {
                            self.emit(sub_imm(sf, rd, ra, op.b, false));
                        } else {
                            self.emit_imm64(SCRATCH1, op.b as u64, sf == 1);
                            self.emit(sub_reg(sf, rd, ra, SCRATCH1));
                        }
                    }
                    OP_ANDI | OP_ORI | OP_XORI => {
                        let opc = match op.code {
                            OP_ANDI => 0,
                            OP_ORI => 1,
                            _ => 2,
                        };
                        self.emit_imm64(SCRATCH1, op.b as u64, sf == 1);
                        self.emit(logic_reg(sf, opc, rd, ra, SCRATCH1));
                    }
                    OP_SHLI => {
                        let k = op.b & (bits - 1);
                        if k == 0 {
                            if rd != ra {
                                self.emit(mov_reg(sf, rd, ra));
                            }
                        } else {
                            self.emit(ubfm(sf, rd, ra, bits - k, bits - 1 - k));
                        }
                    }
                    OP_LSHRI => {
                        let k = op.b & (bits - 1);
                        let la = self.emit_zero_extend_narrow(SCRATCH0, ra, op.ty);
                        if k == 0 {
                            if rd != la {
                                self.emit(mov_reg(sf, rd, la));
                            }
                        } else {
                            self.emit(ubfm(sf, rd, la, k, bits - 1));
                        }
                    }
                    OP_ASHRI => {
                        let k = op.b & (bits - 1);
                        let la = self.emit_sign_extend_narrow(SCRATCH0, ra, op.ty, false);
                        if k == 0 {
                            if rd != la {
                                self.emit(mov_reg(sf, rd, la));
                            }
                        } else {
                            self.emit(sbfm(sf, rd, la, k, bits - 1));
                        }
                    }
                    _ => unreachable!(),
                }
                self.commit_gpr(rd, op.d, op.ty, wt);
                if (last_use & 1) != 0 && op.a != op.d {
                    self.free_gpr_slot(op.a);
                }
            }
            OP_NEG | OP_NOT => {
                let sf = u32::from(matches!(op.ty, TY_I64 | TY_PTR));
                let ra = self.read_gpr(op.a, op.ty, next_uses[0], 0);
                let (rd, wt) = self.def_gpr(op.d, op.ty, rbit(ra));
                if op.code == OP_NEG {
                    self.emit(sub_reg(sf, rd, XZR, ra));
                } else {
                    self.emit(mvn_reg(sf, rd, ra));
                }
                self.commit_gpr(rd, op.d, op.ty, wt);
                if (last_use & 1) != 0 && op.a != op.d {
                    self.free_gpr_slot(op.a);
                }
            }
            OP_ZEXT => {
                let src_ty = sub;
                let ra = self.read_gpr(op.a, src_ty, next_uses[0], 0);
                let (rd, wt) = self.def_gpr(op.d, op.ty, rbit(ra));
                match src_ty {
                    TY_I8 => self.emit(ubfm(0, rd, ra, 0, 7)),
                    TY_I16 => self.emit(ubfm(0, rd, ra, 0, 15)),
                    TY_I32 => self.emit(mov_reg(0, rd, ra)),
                    _ => {
                        if rd != ra {
                            self.emit(mov_reg(1, rd, ra));
                        }
                    }
                }
                self.commit_gpr(rd, op.d, op.ty, wt);
                if (last_use & 1) != 0 && op.a != op.d {
                    self.free_gpr_slot(op.a);
                }
            }
            OP_SEXT => {
                let src_ty = sub;
                let sf = u32::from(matches!(op.ty, TY_I64 | TY_PTR));
                let ra = self.read_gpr(op.a, src_ty, next_uses[0], 0);
                let (rd, wt) = self.def_gpr(op.d, op.ty, rbit(ra));
                match src_ty {
                    TY_I8 => self.emit(sbfm(sf, rd, ra, 0, 7)),
                    TY_I16 => self.emit(sbfm(sf, rd, ra, 0, 15)),
                    TY_I32 if sf == 1 => self.emit(sbfm(1, rd, ra, 0, 31)),
                    _ => {
                        if rd != ra {
                            self.emit(mov_reg(sf, rd, ra));
                        }
                    }
                }
                self.commit_gpr(rd, op.d, op.ty, wt);
                if (last_use & 1) != 0 && op.a != op.d {
                    self.free_gpr_slot(op.a);
                }
            }
            OP_TRUNC => {
                let ra = self.read_gpr(op.a, op.ty, next_uses[0], 0);
                let (rd, wt) = self.def_gpr(op.d, op.ty, rbit(ra));
                match op.ty {
                    TY_I8 => self.emit(ubfm(0, rd, ra, 0, 7)),
                    TY_I16 => self.emit(ubfm(0, rd, ra, 0, 15)),
                    TY_I32 => self.emit(mov_reg(0, rd, ra)),
                    _ => {
                        if rd != ra {
                            self.emit(mov_reg(1, rd, ra));
                        }
                    }
                }
                self.commit_gpr(rd, op.d, op.ty, wt);
                if (last_use & 1) != 0 && op.a != op.d {
                    self.free_gpr_slot(op.a);
                }
            }
            OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S | OP_MULOVF_U | OP_MULOVF_S => {
                self.emit_ovf_op(op, sub, next_uses, last_use);
            }
            OP_BR_OVF => {
                let cond = match sub & 3 {
                    0 => COND_HS,
                    1 => COND_LO,
                    _ => COND_VS,
                };
                self.flush_caller_saved(false);
                let Some(rel) = resolve_rel_target(op.b, block_first_op, fn_start, ops.len()) else {
                    return false;
                };
                let Ok(tb) = self.sc.block_starts.binary_search(&(rel as u32)) else {
                    return false;
                };
                self.emit_branch_to(tb as u32, FixupKind::BCond19(cond));
            }
            OP_ICMP_EQ..=OP_ICMP_SLE => {
                let cmp_idx = op.code - OP_ICMP_EQ;
                let ra = self.read_gpr(op.a, op.ty, next_uses[0], 0);
                let cond = if sub == 1 {
                    self.emit_compare_imm(op.ty, cmp_idx, ra, op.b)
                } else {
                    let rb = self.read_gpr(op.b, op.ty, next_uses[1], rbit(SCRATCH0) | rbit(ra));
                    self.emit_compare_regs(op.ty, cmp_idx, ra, rb)
                };
                let (rd, wt) = self.def_gpr(op.d, TY_I8, 0);
                self.emit(cset(rd, cond));
                self.commit_gpr(rd, op.d, TY_I8, wt);
                if (last_use & 1) != 0 && op.a != op.d {
                    self.free_gpr_slot(op.a);
                }
                if sub == 0 && (last_use & 2) != 0 && op.b != op.d {
                    self.free_gpr_slot(op.b);
                }
            }
            OP_FADD | OP_FSUB | OP_FMUL | OP_FDIV => {
                let is_f64 = op.ty == TY_F64;
                let fa = self.read_fpr(op.a, op.ty, next_uses[0], 0);
                let fb = self.read_fpr(op.b, op.ty, next_uses[1], rbit(FSCRATCH0) | rbit(fa));
                let (fd, wt) = self.def_fpr(op.d, op.ty, rbit(fa) | rbit(fb));
                let bits = match op.code {
                    OP_FADD => 0x2800,
                    OP_FSUB => 0x3800,
                    OP_FMUL => 0x0800,
                    _ => 0x1800,
                };
                self.emit(fp_bin(is_f64, bits, fd, fa, fb));
                self.commit_fpr(fd, op.d, op.ty, wt);
                if (last_use & 1) != 0 && op.a != op.d {
                    self.free_fpr_slot(op.a);
                }
                if (last_use & 2) != 0 && op.b != op.d {
                    self.free_fpr_slot(op.b);
                }
            }
            OP_FNEG | OP_FSQRT => {
                let is_f64 = op.ty == TY_F64;
                let fa = self.read_fpr(op.a, op.ty, next_uses[0], 0);
                let (fd, wt) = self.def_fpr(op.d, op.ty, rbit(fa));
                let base = if op.code == OP_FNEG { 0x1E21_4000 } else { 0x1E21_C000 };
                self.emit(base | ((is_f64 as u32) << 22) | ((fa as u32) << 5) | (fd as u32));
                self.commit_fpr(fd, op.d, op.ty, wt);
                if (last_use & 1) != 0 && op.a != op.d {
                    self.free_fpr_slot(op.a);
                }
            }
            OP_FCMP_EQ..=OP_FCMP_GE => {
                let is_f64 = op.ty == TY_F64;
                let fa = self.read_fpr(op.a, op.ty, next_uses[0], 0);
                let fb = self.read_fpr(op.b, op.ty, next_uses[1], rbit(FSCRATCH0) | rbit(fa));
                self.emit(fp_cmp(is_f64, fa, fb));
                let cond = [COND_EQ, COND_NE, COND_MI, COND_LS, COND_GT, COND_GE][(op.code - OP_FCMP_EQ) as usize];
                let (rd, wt) = self.def_gpr(op.d, TY_I8, 0);
                self.emit(cset(rd, cond));
                self.commit_gpr(rd, op.d, TY_I8, wt);
                if (last_use & 1) != 0 {
                    self.free_fpr_slot(op.a);
                }
                if (last_use & 2) != 0 {
                    self.free_fpr_slot(op.b);
                }
            }
            OP_SITOFP | OP_UITOFP => {
                let signed = op.code == OP_SITOFP;
                let src_ty = sub;
                let is_f64 = op.ty == TY_F64;
                let ra = self.read_gpr(op.a, src_ty, next_uses[0], 0);
                let ea = if signed {
                    self.emit_sign_extend_narrow(SCRATCH0, ra, src_ty, true)
                } else {
                    match src_ty {
                        TY_I8 => {
                            self.emit(ubfm(0, SCRATCH0, ra, 0, 7));
                            SCRATCH0
                        }
                        TY_I16 => {
                            self.emit(ubfm(0, SCRATCH0, ra, 0, 15));
                            SCRATCH0
                        }
                        TY_I32 => {
                            self.emit(mov_reg(0, SCRATCH0, ra));
                            SCRATCH0
                        }
                        _ => ra,
                    }
                };
                let (fd, wt) = self.def_fpr(op.d, op.ty, 0);
                let base = if signed { 0x9E22_0000 } else { 0x9E23_0000 };
                self.emit(base | ((is_f64 as u32) << 22) | ((ea as u32) << 5) | (fd as u32));
                self.commit_fpr(fd, op.d, op.ty, wt);
                if (last_use & 1) != 0 {
                    self.free_gpr_slot(op.a);
                }
            }
            OP_FPTOSI | OP_FPTOUI => {
                let signed = op.code == OP_FPTOSI;
                let src_is_f64 = sub == 1;
                let src_ty = if src_is_f64 { TY_F64 } else { TY_F32 };
                let fa = self.read_fpr(op.a, src_ty, next_uses[0], 0);
                let sf = u32::from(op.ty == TY_I64);
                let (rd, wt) = self.def_gpr(op.d, op.ty, 0);
                let base = if signed { 0x1E38_0000 } else { 0x1E39_0000 };
                self.emit((sf << 31) | base | ((src_is_f64 as u32) << 22) | ((fa as u32) << 5) | (rd as u32));
                self.commit_gpr(rd, op.d, op.ty, wt);
                if (last_use & 1) != 0 {
                    self.free_fpr_slot(op.a);
                }
            }
            OP_FPEXT => {
                let fa = self.read_fpr(op.a, TY_F32, next_uses[0], 0);
                let (fd, wt) = self.def_fpr(op.d, TY_F64, rbit(fa));
                self.emit(0x1E22_C000 | ((fa as u32) << 5) | (fd as u32));
                self.commit_fpr(fd, op.d, TY_F64, wt);
                if (last_use & 1) != 0 && op.a != op.d {
                    self.free_fpr_slot(op.a);
                }
            }
            OP_FPTRUNC => {
                let fa = self.read_fpr(op.a, TY_F64, next_uses[0], 0);
                let (fd, wt) = self.def_fpr(op.d, TY_F32, rbit(fa));
                self.emit(0x1E62_4000 | ((fa as u32) << 5) | (fd as u32));
                self.commit_fpr(fd, op.d, TY_F32, wt);
                if (last_use & 1) != 0 && op.a != op.d {
                    self.free_fpr_slot(op.a);
                }
            }
            OP_SELECT => {
                let cond_r = self.read_gpr(op.a, TY_I8, next_uses[0], 0);
                let sz = ty_size(op.ty);
                if is_fp_ty(op.ty) {
                    let is_f64 = op.ty == TY_F64;
                    // Test `cond_r & 0xFF` FIRST (`tst w{cond_r}, #0xff`); subsequent `ldr`/`add` NEVER touch NZCV!
                    self.emit(0x7200_1C1F | ((cond_r as u32) << 5));
                    self.emit_load_slot_fpr(FSCRATCH0, op.b, op.ty);
                    self.emit_load_slot_fpr(FSCRATCH1, op.b + sz, op.ty);
                    let (fd, wt) = self.def_fpr(op.d, op.ty, 0);
                    self.emit(fcsel(is_f64, fd, FSCRATCH0, FSCRATCH1, COND_NE));
                    self.commit_fpr(fd, op.d, op.ty, wt);
                } else {
                    let sf = u32::from(matches!(op.ty, TY_I64 | TY_PTR));
                    if sub == 1 {
                        let tv = self.read_gpr(op.b, op.ty, next_uses[1], rbit(SCRATCH0) | rbit(cond_r));
                        self.emit(0x7200_1C1F | ((cond_r as u32) << 5));
                        let (rd, wt) = self.def_gpr(op.d, op.ty, rbit(tv) | rbit(cond_r));
                        self.emit(csel(sf, rd, tv, XZR, COND_NE));
                        self.commit_gpr(rd, op.d, op.ty, wt);
                        if (last_use & 2) != 0 && op.b != op.d {
                            self.free_gpr_slot(op.b);
                        }
                    } else {
                        // Test `cond_r & 0xFF` BEFORE loading `SCRATCH0`/`SCRATCH1` so aliased `cond_r` is
                        // consumed before `emit_load_slot_gpr` overwrites scratch (loads preserve NZCV).
                        self.emit(0x7200_1C1F | ((cond_r as u32) << 5));
                        self.emit_load_slot_gpr(SCRATCH0, op.b, op.ty);
                        self.emit_load_slot_gpr(SCRATCH1, op.b + sz, op.ty);
                        let (rd, wt) = self.def_gpr(op.d, op.ty, rbit(SCRATCH1));
                        self.emit(csel(sf, rd, SCRATCH0, SCRATCH1, COND_NE));
                        self.commit_gpr(rd, op.d, op.ty, wt);
                    }
                }
                if (last_use & 1) != 0 && op.a != op.d {
                    self.free_gpr_slot(op.a);
                }
            }
            OP_BR => {
                self.flush_caller_saved(false);
                let Some(rel) = resolve_rel_target(op.a, block_first_op, fn_start, ops.len()) else {
                    return false;
                };
                let Ok(tb) = self.sc.block_starts.binary_search(&(rel as u32)) else {
                    return false;
                };
                if next_rpo_blk != Some(tb as u32) {
                    self.emit_branch_to(tb as u32, FixupKind::B26);
                }
            }
            OP_JMPNZ | OP_JMPZ => {
                let ra = self.read_gpr(op.a, TY_I8, next_uses[0], 0);
                self.emit(ubfm(0, SCRATCH0, ra, 0, 7));
                self.flush_caller_saved(false);
                let Some(rel) = resolve_rel_target(op.b, block_first_op, fn_start, ops.len()) else {
                    return false;
                };
                let Ok(tb) = self.sc.block_starts.binary_search(&(rel as u32)) else {
                    return false;
                };
                let is_nz = op.code == OP_JMPNZ;
                self.emit_branch_to(tb as u32, FixupKind::Cbz19 { sf: 0, is_nz, rt: SCRATCH0 });
            }
            OP_JMP_EQ..=OP_JMP_SLE => {
                let cmp_idx = op.code - OP_JMP_EQ;
                let is_imm = (sub & 1) != 0;
                let ra = self.read_gpr(op.a, op.ty, next_uses[0], 0);
                let rb = if is_imm { 0 } else { self.read_gpr(op.b, op.ty, next_uses[1], rbit(SCRATCH0) | rbit(ra)) };
                // `flush_caller_saved` only emits `str`/`add` (never touches NZCV), so `cmp` right before flush
                // preserves NZCV cleanly across stores!
                let cond = if is_imm {
                    self.emit_compare_imm(op.ty, cmp_idx, ra, op.b)
                } else {
                    self.emit_compare_regs(op.ty, cmp_idx, ra, rb)
                };
                self.flush_caller_saved(false);
                let Some(rel) = resolve_rel_target(op.d, block_first_op, fn_start, ops.len()) else {
                    return false;
                };
                let Ok(tb) = self.sc.block_starts.binary_search(&(rel as u32)) else {
                    return false;
                };
                self.emit_branch_to(tb as u32, FixupKind::BCond19(cond));
            }
            OP_RET => {
                self.gpr = [None; 7];
                self.fpr = [None; 14];
                self.emit_epilogue_body();
                self.emit(0xD65F_03C0); // ret
            }
            OP_RETI => {
                let ra = self.read_gpr(op.a, op.ty, u32::MAX, 0);
                match op.ty {
                    TY_I8 => self.emit(ubfm(0, 0, ra, 0, 7)),
                    TY_I16 => self.emit(ubfm(0, 0, ra, 0, 15)),
                    TY_I32 => self.emit(mov_reg(0, 0, ra)),
                    _ => self.emit(mov_reg(1, 0, ra)),
                }
                self.gpr = [None; 7];
                self.fpr = [None; 14];
                self.emit_epilogue_body();
                self.emit(0xD65F_03C0); // ret
            }
            OP_TRAP => {
                self.gpr = [None; 7];
                self.fpr = [None; 14];
                self.emit(0xD420_0020); // brk #1
            }
            OP_PARAM | OP_RETVAL => {
                if is_fp_ty(op.ty) {
                    let is_f64 = op.ty == TY_F64;
                    let (fd, wt) = self.def_fpr(op.d, op.ty, 0);
                    self.emit(fmov_gpr_to_fpr(is_f64, fd, sub));
                    self.commit_fpr(fd, op.d, op.ty, wt);
                } else {
                    let sf = u32::from(matches!(op.ty, TY_I64 | TY_PTR));
                    let (rd, wt) = self.def_gpr(op.d, op.ty, 0);
                    self.emit(mov_reg(sf, rd, sub));
                    self.commit_gpr(rd, op.d, op.ty, wt);
                }
            }
            OP_PARAMF | OP_RETVALF => {
                let is_f64 = op.ty == TY_F64;
                let (fd, wt) = self.def_fpr(op.d, op.ty, 0);
                self.emit(fmov_reg(is_f64, fd, sub));
                self.commit_fpr(fd, op.d, op.ty, wt);
            }
            OP_PARAMSTK => {
                let packed = sub == 1;
                if is_fp_ty(op.ty) {
                    let is_f64 = op.ty == TY_F64;
                    let size = if is_f64 { 3u32 } else { 2u32 };
                    let (fd, wt) = self.def_fpr(op.d, op.ty, 0);
                    if (op.a & ((1 << size) - 1)) == 0 && (op.a >> size) < 4096 {
                        self.emit(ldr_fp_uimm(is_f64, fd, FP, op.a));
                    } else {
                        self.emit_sp_add(SCRATCH1, FP, op.a, false);
                        self.emit(ldr_fp_uimm(is_f64, fd, SCRATCH1, 0));
                    }
                    self.commit_fpr(fd, op.d, op.ty, wt);
                } else {
                    let size = if packed { TY_LOG2[op.ty as usize] as u32 } else { 3u32 };
                    let (rd, wt) = self.def_gpr(op.d, op.ty, 0);
                    if (op.a & ((1 << size) - 1)) == 0 && (op.a >> size) < 4096 {
                        self.emit(ldr_uimm(size, rd, FP, op.a));
                    } else {
                        self.emit_sp_add(SCRATCH1, FP, op.a, false);
                        self.emit(ldr_uimm(size, rd, SCRATCH1, 0));
                    }
                    self.commit_gpr(rd, op.d, op.ty, wt);
                }
            }
            OP_ARG | OP_ARGS => {
                if op.code == OP_ARG && is_fp_ty(op.ty) {
                    let is_f64 = op.ty == TY_F64;
                    let fa = self.read_fpr(op.a, op.ty, next_uses[0], 0);
                    self.emit(fmov_fpr_to_gpr(is_f64, sub, fa));
                    if (last_use & 1) != 0 {
                        self.free_fpr_slot(op.a);
                    }
                } else {
                    let ra = self.read_gpr(op.a, op.ty, next_uses[0], 0);
                    if op.code == OP_ARGS {
                        if op.ty == TY_PTR {
                            // Indirect C return pointer (`x8` / `sret`): `OP_ARGS` with `TY_PTR, sub = 0`.
                            self.emit(mov_reg(1, 8, ra));
                        } else {
                            match op.ty {
                                TY_I8 => self.emit(sbfm(0, sub, ra, 0, 7)),
                                TY_I16 => self.emit(sbfm(0, sub, ra, 0, 15)),
                                TY_I32 => self.emit(mov_reg(0, sub, ra)),
                                _ => self.emit(mov_reg(1, sub, ra)),
                            }
                        }
                    } else {
                        match op.ty {
                            TY_I8 => self.emit(ubfm(0, sub, ra, 0, 7)),
                            TY_I16 => self.emit(ubfm(0, sub, ra, 0, 15)),
                            TY_I32 => self.emit(mov_reg(0, sub, ra)),
                            _ => self.emit(mov_reg(1, sub, ra)),
                        }
                    }
                    if (last_use & 1) != 0 {
                        self.free_gpr_slot(op.a);
                    }
                }
            }
            OP_ARGF => {
                let is_f64 = op.ty == TY_F64;
                let fa = self.read_fpr(op.a, op.ty, next_uses[0], 0);
                self.emit(fmov_reg(is_f64, sub, fa));
                if (last_use & 1) != 0 {
                    self.free_fpr_slot(op.a);
                }
            }
            OP_ARGSTK => {
                let packed = sub == 1;
                if is_fp_ty(op.ty) {
                    let fa = self.read_fpr(op.a, op.ty, next_uses[0], 0);
                    if !packed && op.ty == TY_F32 {
                        self.emit(fmov_fpr_to_gpr(false, SCRATCH0, fa));
                        self.emit_store_raw_sp_gpr(SCRATCH0, op.b, TY_I64);
                    } else {
                        self.emit_store_raw_sp_fpr(fa, op.b, op.ty);
                    }
                    if (last_use & 1) != 0 {
                        self.free_fpr_slot(op.a);
                    }
                } else {
                    let ra = self.read_gpr(op.a, op.ty, next_uses[0], 0);
                    if packed {
                        self.emit_store_raw_sp_gpr(ra, op.b, op.ty);
                    } else {
                        let ea = match op.ty {
                            TY_I8 => {
                                self.emit(ubfm(0, SCRATCH0, ra, 0, 7));
                                SCRATCH0
                            }
                            TY_I16 => {
                                self.emit(ubfm(0, SCRATCH0, ra, 0, 15));
                                SCRATCH0
                            }
                            TY_I32 => {
                                self.emit(mov_reg(0, SCRATCH0, ra));
                                SCRATCH0
                            }
                            _ => ra,
                        };
                        self.emit_store_raw_sp_gpr(ea, op.b, TY_I64);
                    }
                    if (last_use & 1) != 0 {
                        self.free_gpr_slot(op.a);
                    }
                }
            }
            OP_CALL => {
                self.flush_caller_saved(true);
                let word = self.words.len() as u32;
                self.emit(0x9400_0000); // bl #0
                self.relocs.push(NativeReloc::CallFunc { word, func: op.a, is_tail: false });
            }
            OP_CALLIND => {
                let ptr = self.read_gpr(op.a, TY_PTR, u32::MAX, 0);
                self.emit(mov_reg(1, SCRATCH0, ptr));
                self.flush_caller_saved(true);
                self.emit(0xD63F_0200); // blr x16
            }
            OP_CALLEXT => {
                self.flush_caller_saved(true);
                let word = self.words.len() as u32;
                self.emit(0x9000_0010); // adrp x16, got@PAGE
                self.emit(0xF940_0210); // ldr x16, [x16, got@PAGEOFF]
                self.emit(0xD63F_0200); // blr x16
                self.relocs.push(NativeReloc::CallExt { word, import: op.a, is_tail: false });
            }
            OP_TAILCALL => {
                self.gpr = [None; 7];
                self.fpr = [None; 14];
                self.emit_epilogue_body();
                let word = self.words.len() as u32;
                self.emit(0x1400_0000); // b #0
                self.relocs.push(NativeReloc::CallFunc { word, func: op.a, is_tail: true });
            }
            OP_TAILCALLIND => {
                let ptr = self.read_gpr(op.a, TY_PTR, u32::MAX, 0);
                self.emit(mov_reg(1, SCRATCH0, ptr));
                self.gpr = [None; 7];
                self.fpr = [None; 14];
                self.emit_epilogue_body();
                self.emit(0xD61F_0200); // br x16
            }
            _ => return false,
        }
        true
    }

    fn emit_ovf_op(&mut self, op: &Op, sub: u8, next_uses: [u32; 2], last_use: u8) {
        let is_sub = matches!(op.code, OP_SUBOVF_U | OP_SUBOVF_S);
        let is_mul = matches!(op.code, OP_MULOVF_U | OP_MULOVF_S);
        let signed = matches!(op.code, OP_ADDOVF_S | OP_SUBOVF_S | OP_MULOVF_S);
        let sf = u32::from(op.ty == TY_I64);
        let ra = self.read_gpr(op.a, op.ty, next_uses[0], 0);

        // Flag-setting scalar variants (`sub = 2` reg-reg, `sub = 3` imm12) paired with `OP_BR_OVF`.
        if sub == 2 || sub == 3 {
            if sub == 3 {
                let (rd, wt) = self.def_gpr(op.d, op.ty, rbit(ra));
                self.emit(if is_sub { subs_imm(sf, rd, ra, op.b) } else { adds_imm(sf, rd, ra, op.b) });
                self.commit_gpr(rd, op.d, op.ty, wt);
            } else {
                let rb = self.read_gpr(op.b, op.ty, next_uses[1], rbit(SCRATCH0) | rbit(ra));
                let (rd, wt) = self.def_gpr(op.d, op.ty, rbit(SCRATCH1) | rbit(ra) | rbit(rb));
                self.emit(if is_sub { subs_reg(sf, rd, ra, rb) } else { adds_reg(sf, rd, ra, rb) });
                self.commit_gpr(rd, op.d, op.ty, wt);
                if (last_use & 2) != 0 && op.b != op.d {
                    self.free_gpr_slot(op.b);
                }
            }
            if (last_use & 1) != 0 && op.a != op.d {
                self.free_gpr_slot(op.a);
            }
            return;
        }

        // Standard pair variant (`sub = 0`): writes result to `op.d` and overflow bool byte to `op.d + tsz(ty)`.
        let rb = self.read_gpr(op.b, op.ty, next_uses[1], rbit(SCRATCH0) | rbit(ra));
        let flag_off = op.d + ty_size(op.ty);
        match op.ty {
            TY_I8 | TY_I16 => {
                let (la, lb) = if signed {
                    (
                        self.emit_sign_extend_narrow(SCRATCH0, ra, op.ty, false),
                        self.emit_sign_extend_narrow(SCRATCH1, rb, op.ty, false),
                    )
                } else {
                    (
                        self.emit_zero_extend_narrow(SCRATCH0, ra, op.ty),
                        self.emit_zero_extend_narrow(SCRATCH1, rb, op.ty),
                    )
                };
                if is_mul {
                    self.emit(mul_reg(0, SCRATCH0, la, lb));
                } else if is_sub {
                    self.emit(sub_reg(0, SCRATCH0, la, lb));
                } else {
                    self.emit(add_reg(0, SCRATCH0, la, lb, 0));
                }
                self.emit_store_slot_gpr(SCRATCH0, op.d, op.ty);
                // Re-extend the truncated result and compare against the wide result in `SCRATCH0`.
                let trunc_ext = if signed {
                    self.emit_sign_extend_narrow(SCRATCH1, SCRATCH0, op.ty, false)
                } else {
                    self.emit_zero_extend_narrow(SCRATCH1, SCRATCH0, op.ty)
                };
                self.emit(subs_reg(0, XZR, SCRATCH0, trunc_ext));
                self.emit(cset(SCRATCH1, COND_NE));
                self.emit_store_slot_gpr(SCRATCH1, flag_off, TY_I8);
            }
            TY_I32 | TY_I64 => {
                if !is_mul {
                    self.emit(if is_sub { subs_reg(sf, SCRATCH0, ra, rb) } else { adds_reg(sf, SCRATCH0, ra, rb) });
                    let cond = if signed {
                        COND_VS
                    } else if is_sub {
                        COND_LO
                    } else {
                        COND_HS
                    };
                    self.emit(cset(SCRATCH1, cond));
                    self.emit_store_slot_gpr(SCRATCH0, op.d, op.ty);
                    self.emit_store_slot_gpr(SCRATCH1, flag_off, TY_I8);
                } else if op.ty == TY_I32 {
                    if signed {
                        self.emit(sbfm(1, SCRATCH0, ra, 0, 31));
                        self.emit(sbfm(1, SCRATCH1, rb, 0, 31));
                        self.emit(mul_reg(1, SCRATCH0, SCRATCH0, SCRATCH1));
                        self.emit(sbfm(1, SCRATCH1, SCRATCH0, 0, 31));
                    } else {
                        self.emit(mov_reg(0, SCRATCH0, ra));
                        self.emit(mov_reg(0, SCRATCH1, rb));
                        self.emit(mul_reg(1, SCRATCH0, SCRATCH0, SCRATCH1));
                        self.emit(mov_reg(0, SCRATCH1, SCRATCH0));
                    }
                    self.emit(subs_reg(1, XZR, SCRATCH0, SCRATCH1));
                    self.emit(cset(SCRATCH1, COND_NE));
                    self.emit_store_slot_gpr(SCRATCH0, op.d, TY_I32);
                    self.emit_store_slot_gpr(SCRATCH1, flag_off, TY_I8);
                } else {
                    // 64-bit multiply overflow: `lo = mul(ra, rb)`, `hi = {s,u}mulh(ra, rb)`.
                    // Unsigned: `hi != 0`; Signed: `hi != (lo >> 63)`.
                    // Ensure `ra`/`rb` aren't `SCRATCH0`/`SCRATCH1` before `mul`+`mulh` write them!
                    if is_scratch_gpr(ra) || is_scratch_gpr(rb) {
                        self.flush_caller_saved(true);
                        let la = if let Some(p) = self.pinned_reg(op.a) {
                            p
                        } else {
                            self.emit_load_slot_gpr(9, op.a, TY_I64);
                            9
                        };
                        let lb = if let Some(p) = self.pinned_reg(op.b) {
                            p
                        } else {
                            self.emit_load_slot_gpr(10, op.b, TY_I64);
                            10
                        };
                        self.emit(mul_reg(1, SCRATCH0, la, lb));
                        self.emit(mulh_reg(signed, SCRATCH1, la, lb));
                    } else {
                        self.emit(mul_reg(1, SCRATCH0, ra, rb));
                        self.emit(mulh_reg(signed, SCRATCH1, ra, rb));
                    }
                    self.emit_store_slot_gpr(SCRATCH0, op.d, TY_I64);
                    if signed {
                        self.emit(sbfm(1, SCRATCH0, SCRATCH0, 63, 63));
                        self.emit(subs_reg(1, XZR, SCRATCH1, SCRATCH0));
                    } else {
                        self.emit(subs_imm(1, XZR, SCRATCH1, 0));
                    }
                    self.emit(cset(SCRATCH1, COND_NE));
                    self.emit_store_slot_gpr(SCRATCH1, flag_off, TY_I8);
                }
            }
            _ => unreachable!(),
        }
        if (last_use & 1) != 0 {
            self.free_gpr_slot(op.a);
        }
        if (last_use & 2) != 0 {
            self.free_gpr_slot(op.b);
        }
    }
}

fn encode_branch(kind: FixupKind, diff: i64) -> Option<u32> {
    match kind {
        FixupKind::B26 => {
            if !(-(1 << 25)..(1 << 25)).contains(&diff) {
                return None;
            }
            Some(0x1400_0000 | ((diff as u32) & 0x03FF_FFFF))
        }
        FixupKind::BCond19(cond) => {
            if !(-(1 << 18)..(1 << 18)).contains(&diff) {
                return None;
            }
            Some(0x5400_0000 | (((diff as u32) & 0x7FFFF) << 5) | (cond & 15))
        }
        FixupKind::Cbz19 { sf, is_nz, rt } => {
            if !(-(1 << 18)..(1 << 18)).contains(&diff) {
                return None;
            }
            Some((sf << 31) | 0x3400_0000 | ((is_nz as u32) << 24) | (((diff as u32) & 0x7FFFF) << 5) | (rt as u32))
        }
    }
}

/// Compiles a single function slice `ops[..]` directly into ARM64 machine words (`NativeFn`) via TPDE's 2-pass
/// zero-MachineIR pipeline. Returns `None` for functions containing unsupported exotic ops (seamless fallback).
pub fn compile_fn(
    ops: &[Op],
    block_first_op: &[u32],
    fn_start: usize,
    is_darwin: bool,
    sc: &mut TpdeScratch,
) -> Option<NativeFn> {
    let plan = analyze_fn(ops, block_first_op, fn_start, is_darwin, sc)?;
    let nb = sc.blocks.len();
    sc.block_word_off.clear();
    sc.block_word_off.resize(nb, u32::MAX);
    sc.fixups.clear();

    let est_words = (ops.len() * 2 + 16).min(65_536);
    let rpo_len = sc.rpo.len();
    let mut em = Emitter::new(&plan, sc, est_words);
    let unwind = em.emit_prologue();

    for rpo_idx in 0..rpo_len {
        let b = em.sc.rpo[rpo_idx];
        em.sc.block_word_off[b as usize] = em.words.len() as u32;
        let blk = em.sc.blocks[b as usize];
        let next_rpo = (rpo_idx + 1 < rpo_len).then(|| em.sc.rpo[rpo_idx + 1]);
        em.gpr = [None; 7];
        em.fpr = [None; 14];

        for i in blk.start as usize..blk.end as usize {
            if !em.emit_op(ops, i, block_first_op, fn_start, next_rpo) {
                return None;
            }
        }
        // If block falls through to layout successor `b + 1`, flush rolling regs and emit `b` if `b + 1 != next_rpo`.
        let last = &ops[(blk.end - 1) as usize];
        let falls_through = !matches!(last.code, OP_BR | OP_RET | OP_RETI | OP_TRAP | OP_TAILCALL | OP_TAILCALLIND);
        if falls_through && (b as usize + 1) < nb {
            let fall = b + 1;
            em.flush_caller_saved(false);
            if next_rpo != Some(fall) {
                em.emit_branch_to(fall, FixupKind::B26);
            }
        }
    }

    // Patch all forward branches in one linear pass.
    for fi in 0..em.sc.fixups.len() {
        let fx = em.sc.fixups[fi];
        let target_word = em.sc.block_word_off[fx.target_blk as usize];
        if target_word == u32::MAX {
            return None;
        }
        let diff = target_word as i64 - fx.word_idx as i64;
        let encoded = encode_branch(fx.kind, diff)?;
        em.words[fx.word_idx as usize] = encoded;
    }

    Some(NativeFn {
        words: em.words,
        bytes: Vec::new(),
        relocs: em.relocs,
        unwind,
        call_sites: Vec::new(),
    })
}

/// Compiles all eligible live functions in `m` directly to `NativeFn` in parallel across `concorde_cpu::shared_pool()`
/// using TPDE's 2-pass zero-MachineIR ARM64 baseline backend. Unsupported functions remain `None` in `m.native_fns`
/// and seamlessly compile via the standard stencil path.
pub fn compile_module_tpde_a64(m: &mut ModuleBuf, plan: &Funcs, is_darwin: bool) -> TpdeStats {
    let n_funcs = m.n_funcs;
    let n_ops = m.n_ops;
    let nf = plan.starts.len();
    if n_funcs == 0 || nf == 0 {
        return TpdeStats::default();
    }
    if m.native_fns.len() < n_funcs {
        m.native_fns.resize(n_funcs, None);
    }

    // Collect canonical `(fid, r, start, end)` for every live function not already compiled as `NativeFn`.
    let ffo = &m.func_first_op.as_slice()[..n_funcs];
    let mut seen_r = vec![false; nf];
    let mut jobs: Vec<(u32, usize, usize)> = Vec::new();
    for (fid, &r_u32) in plan.of_id.iter().enumerate() {
        if r_u32 == u32::MAX || m.native_fns[fid].is_some() {
            continue;
        }
        let r = r_u32 as usize;
        if r >= nf || !plan.live[r] || seen_r[r] {
            continue;
        }
        let s = plan.starts[r] as usize;
        if ffo[fid] as usize != s {
            continue;
        }
        seen_r[r] = true;
        let e = plan.end(r, n_ops) as usize;
        jobs.push((fid as u32, s, e));
    }
    if jobs.is_empty() {
        return TpdeStats::default();
    }

    let ops_slice = &m.ops.as_slice()[..n_ops];
    let bfo_slice = &m.block_first_op.as_slice()[..m.n_blocks];
    let compiled = AtomicUsize::new(0);
    let fallback = AtomicUsize::new(0);
    let words_emitted = AtomicUsize::new(0);
    let frameless = AtomicUsize::new(0);

    thread_local! {
        static TPDE_SCRATCH: RefCell<TpdeScratch> = RefCell::new(TpdeScratch::default());
    }

    #[derive(Clone, Copy)]
    struct NativeOut(*mut Option<NativeFn>);
    // SAFETY: every `(fid, ..)` in `jobs` has a strictly unique `fid < m.native_fns.len()`.
    unsafe impl Send for NativeOut {}
    unsafe impl Sync for NativeOut {}
    impl NativeOut {
        #[inline]
        unsafe fn set(self, fid: usize, nf: NativeFn) {
            unsafe { *self.0.add(fid) = Some(nf) };
        }
    }
    let out = NativeOut(m.native_fns.as_mut_ptr());
    let jobs_ref = &jobs;

    let run_one = |ji: usize, sc: &mut TpdeScratch, loc: &mut TpdeStats| {
        let (fid, s, e) = jobs_ref[ji];
        let fops = &ops_slice[s..e];
        if let Some(nf) = compile_fn(fops, bfo_slice, s, is_darwin, sc) {
            loc.words_emitted += nf.words.len();
            if nf.unwind.frameless {
                loc.frameless += 1;
            }
            loc.compiled += 1;
            // SAFETY: `fid` is unique across `jobs` and `< m.native_fns.len()`.
            unsafe { out.set(fid as usize, nf) };
        } else {
            loc.fallback += 1;
        }
    };

    let pool = concorde_cpu::shared_pool();
    if jobs.len() >= 64 && pool.threads() >= 2 {
        let next = AtomicUsize::new(0);
        pool.run(&|_| {
            let mut loc = TpdeStats::default();
            TPDE_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                loop {
                    let lo = next.fetch_add(64, Ordering::Relaxed);
                    if lo >= jobs_ref.len() {
                        break;
                    }
                    let hi = (lo + 64).min(jobs_ref.len());
                    for ji in lo..hi {
                        run_one(ji, &mut sc, &mut loc);
                    }
                }
            });
            compiled.fetch_add(loc.compiled, Ordering::Relaxed);
            fallback.fetch_add(loc.fallback, Ordering::Relaxed);
            words_emitted.fetch_add(loc.words_emitted, Ordering::Relaxed);
            frameless.fetch_add(loc.frameless, Ordering::Relaxed);
        });
    } else {
        let mut loc = TpdeStats::default();
        TPDE_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            for ji in 0..jobs.len() {
                run_one(ji, &mut sc, &mut loc);
            }
        });
        return loc;
    }

    TpdeStats {
        compiled: compiled.load(Ordering::Relaxed),
        fallback: fallback.load(Ordering::Relaxed),
        words_emitted: words_emitted.load(Ordering::Relaxed),
        frameless: frameless.load(Ordering::Relaxed),
    }
}

#[cfg(all(test, target_arch = "aarch64", target_os = "macos"))]
mod tests {
    use super::*;
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::{Caps, ModuleBuf};
    use concorde_codegen::jit::{JitConfig, JitImage};
    use concorde_codegen::patch::sym_hash;
    use concorde_gpu::MetalContext;

    /// Builds a rich multi-function test module exercising loops, recursion, arithmetic, narrow shifts, division,
    /// overflow checks, `OP_SELECT`, `OP_LOAD_IDX`/`OP_STORE_IDX`/`OP_PTRIDX`, `OP_COPYN`/`OP_FRAMEADDR`,
    /// floating-point ops/comparisons/conversions, `OP_GLOBALADDR` rodata, indirect calls (`OP_FUNCADDR`),
    /// tail calls, callee-saved preservation across calls, and 12-argument stack-passed calls.
    fn build_oracle_module(ctx: &MetalContext) -> ModuleBuf {
        let mut m = ModuleBuf::new(ctx, Caps { ops: 2048, funcs: 16, blocks: 64 }).unwrap();
        let ro_off = m.add_rodata(&[10u8, 20, 30, 40, 50, 60, 70, 80], 8);

        let f_leaf = m.declare_func();
        let f_fib = m.declare_func();
        let f_loop_sum = m.declare_func();
        let f_div_shift = m.declare_func();
        let f_ovf_select = m.declare_func();
        let f_fp_math = m.declare_func();
        let f_mem_idx = m.declare_func();
        let f_stack12 = m.declare_func();
        let f_caller12 = m.declare_func();
        let f_indirect = m.declare_func();
        let f_tail = m.declare_func();
        let f_fallback = m.declare_func();

        m.names = vec![Box::default(); m.n_funcs];
        let pairs = [
            (f_leaf, "_t_leaf"),
            (f_fib, "_t_fib"),
            (f_loop_sum, "_t_loop_sum"),
            (f_div_shift, "_t_div_shift"),
            (f_ovf_select, "_t_ovf_select"),
            (f_fp_math, "_t_fp_math"),
            (f_mem_idx, "_t_mem_idx"),
            (f_stack12, "_t_stack12"),
            (f_caller12, "_t_caller12"),
            (f_indirect, "_t_indirect"),
            (f_tail, "_t_tail"),
            (f_fallback, "_t_fallback"),
        ];
        for (fid, name) in pairs {
            m.names[fid.0 as usize] = name.into();
            m.exports.push((name.into(), fid.0));
        }
        m.entry_func = f_leaf.0;

        // 1. Frameless leaf: `(a, b) -> (a * 3 + b) ^ (a >> 2)`
        {
            let mut b = FuncBuilder::new(&mut m, f_leaf, 192);
            let ps = b.params(&[TY_I64, TY_I64]);
            let c3 = b.konst_new(TY_I64, 3);
            let t1 = b.bin_new(OP_MUL, TY_I64, ps[0], c3);
            let t2 = b.bin_new(OP_ADD, TY_I64, t1, ps[1]);
            let t3 = b.slot(TY_I64);
            b.imm(OP_LSHRI, TY_I64, t3, ps[0], 2);
            let res = b.bin_new(OP_XOR, TY_I64, t2, t3);
            b.ret_val(TY_I64, res);
            b.finish();
        }

        // 2. Recursive Fibonacci: exercises calls + callee-saved `x19..` preservation across recursive `bl`!
        {
            let mut b = FuncBuilder::new(&mut m, f_fib, 192);
            let ps = b.params(&[TY_I64]);
            let n = ps[0];
            let base = b.new_block();
            let rec = b.new_block();
            b.op(OP_JMP_ULE, TY_I64, 1, base.0, n, 1);
            b.br(rec);
            b.place(base);
            b.ret_val(TY_I64, n);
            b.place(rec);
            let n1 = b.slot(TY_I64);
            b.imm(OP_SUBI, TY_I64, n1, n, 1);
            let r1 = b.call(f_fib, &[(TY_I64, n1)], Some(TY_I64)).unwrap();
            let n2 = b.slot(TY_I64);
            b.imm(OP_SUBI, TY_I64, n2, n, 2);
            let r2 = b.call(f_fib, &[(TY_I64, n2)], Some(TY_I64)).unwrap();
            let sum = b.bin_new(OP_ADD, TY_I64, r1, r2);
            b.ret_val(TY_I64, sum);
            b.finish();
        }

        // 3. Loop sum over `[0..n)` with back-edge + loop-carried accumulator & counter.
        {
            let mut b = FuncBuilder::new(&mut m, f_loop_sum, 192);
            let ps = b.params(&[TY_I64]);
            let n = ps[0];
            let i = b.konst_new(TY_I64, 0);
            let acc = b.konst_new(TY_I64, 0);
            let hdr = b.new_block();
            let done = b.new_block();
            b.br(hdr);
            b.place(hdr);
            b.jmp_cmp(OP_JMP_ULE, TY_I64, n, i, done);
            let sq = b.bin_new(OP_MUL, TY_I64, i, i);
            b.bin(OP_ADD, TY_I64, acc, acc, sq);
            b.imm(OP_ADDI, TY_I64, i, i, 1);
            b.br(hdr);
            b.place(done);
            b.ret_val(TY_I64, acc);
            b.finish();
        }

        // 4. Signed/unsigned division, remainder, narrow `i8` arithmetic shift, `sdiv`/`srem`/`udiv`/`urem`.
        {
            let mut b = FuncBuilder::new(&mut m, f_div_shift, 192);
            let ps = b.params(&[TY_I64, TY_I64]);
            let a = ps[0];
            let d = ps[1];
            let q = b.bin_new(OP_SDIV, TY_I64, a, d);
            let r = b.bin_new(OP_SREM, TY_I64, a, d);
            let b8 = b.slot(TY_I8);
            b.op(OP_TRUNC, TY_I8, 0, b8, a, 0);
            let sh8 = b.slot(TY_I8);
            b.imm(OP_ASHRI, TY_I8, sh8, b8, 2);
            let sx = b.slot(TY_I64);
            b.op(OP_SEXT, TY_I64, TY_I8 as u16, sx, sh8, 0);
            let t = b.bin_new(OP_ADD, TY_I64, q, r);
            let res = b.bin_new(OP_ADD, TY_I64, t, sx);
            b.ret_val(TY_I64, res);
            b.finish();
        }

        // 5. Overflow arithmetic (`OP_ADDOVF_U`, `OP_MULOVF_S`) + `OP_SELECT` (sub 0 & sub 1).
        {
            let mut b = FuncBuilder::new(&mut m, f_ovf_select, 192);
            let ps = b.params(&[TY_I64, TY_I64]);
            let pair = b.pair_slot(TY_I64);
            b.op(OP_ADDOVF_U, TY_I64, 0, pair, ps[0], ps[1]);
            let flag = b.slot(TY_I8);
            b.copy(TY_I8, flag, pair + 8);
            let k99 = b.konst_new(TY_I64, 99);
            let s1 = b.slot(TY_I64);
            b.op(OP_SELECT, TY_I64, 1, s1, flag, k99);
            let sel_pair = b.slot_bytes(16, 8);
            let k1 = b.konst_new(TY_I64, 1000);
            let k2 = b.konst_new(TY_I64, 2000);
            b.copy(TY_I64, sel_pair, k1);
            b.copy(TY_I64, sel_pair + 8, k2);
            let s0 = b.slot(TY_I64);
            b.op(OP_SELECT, TY_I64, 0, s0, flag, sel_pair);
            let res = b.bin_new(OP_ADD, TY_I64, pair, s1);
            let res2 = b.bin_new(OP_ADD, TY_I64, res, s0);
            b.ret_val(TY_I64, res2);
            b.finish();
        }

        // 6. Floating-point ops (`sitofp`, `fadd`, `fmul`, `fdiv`, `fsqrt`, `fcmp`, `fptosi`, `fpext`/`fptrunc`).
        {
            let mut b = FuncBuilder::new(&mut m, f_fp_math, 192);
            let ps = b.params(&[TY_I64, TY_I64]);
            let fa = b.slot(TY_F64);
            let fb = b.slot(TY_F64);
            b.op(OP_SITOFP, TY_F64, TY_I64 as u16, fa, ps[0], 0);
            b.op(OP_SITOFP, TY_F64, TY_I64 as u16, fb, ps[1], 0);
            let sum = b.bin_new(OP_FADD, TY_F64, fa, fb);
            let prod = b.bin_new(OP_FMUL, TY_F64, sum, fa);
            let f32v = b.slot(TY_F32);
            b.op(OP_FPTRUNC, TY_F32, 0, f32v, prod, 0);
            let back = b.slot(TY_F64);
            b.op(OP_FPEXT, TY_F64, 0, back, f32v, 0);
            let lt = b.cmp_new(OP_FCMP_LT, TY_F64, fa, fb);
            let lt64 = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, lt64, lt, 0);
            let iv = b.slot(TY_I64);
            b.op(OP_FPTOSI, TY_I64, 1, iv, back, 0);
            let out = b.bin_new(OP_ADD, TY_I64, iv, lt64);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // 7. Memory + `OP_GLOBALADDR` rodata + `OP_FRAMEADDR` + `OP_COPYN` + `OP_LOAD_IDX`/`OP_STORE_IDX`.
        {
            let mut b = FuncBuilder::new(&mut m, f_mem_idx, 192);
            let ps = b.params(&[TY_I64]);
            let ro_p = b.slot(TY_PTR);
            b.op(OP_GLOBALADDR, TY_PTR, 1, ro_p, ro_off, 0);
            let arr = b.slot_bytes(16, 8);
            let arr_p = b.slot(TY_PTR);
            b.frame_addr(arr_p, arr);
            b.op(OP_MEMCPY, TY_I8, 0, arr_p, ro_p, 8);
            let arr2 = b.slot_bytes(16, 8);
            b.op(OP_COPYN, TY_I8, 0, arr2, arr, 8);
            let arr2_p = b.slot(TY_PTR);
            b.frame_addr(arr2_p, arr2);
            let idx = ps[0];
            let k7 = b.konst_new(TY_I8, 7);
            let val = b.slot(TY_I8);
            b.op(OP_LOAD_IDX, TY_I8, 0, val, arr2_p, idx);
            let bumped = b.bin_new(OP_ADD, TY_I8, val, k7);
            b.op(OP_STORE_IDX, TY_I8, 0, arr2_p, bumped, idx);
            let back = b.slot(TY_I8);
            b.op(OP_LOAD_IDX, TY_I8, 0, back, arr2_p, idx);
            let out = b.slot(TY_I64);
            b.op(OP_ZEXT, TY_I64, TY_I8 as u16, out, back, 0);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // 8 & 9. 12-argument stack-passed call (`OP_ARGSTK` + `OP_PARAMSTK`).
        {
            let mut b = FuncBuilder::new(&mut m, f_stack12, 192);
            let ps = b.params(&[TY_I64; 12]);
            let mut acc = b.konst_new(TY_I64, 0);
            for (k, &p) in ps.iter().enumerate() {
                let w = b.konst_new(TY_I64, (k as u64) + 1);
                let term = b.bin_new(OP_MUL, TY_I64, p, w);
                acc = b.bin_new(OP_ADD, TY_I64, acc, term);
            }
            b.ret_val(TY_I64, acc);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, f_caller12, 192);
            let ps = b.params(&[TY_I64]);
            let mut args = Vec::with_capacity(12);
            for k in 0..12u64 {
                let c = b.konst_new(TY_I64, k + 1);
                let v = b.bin_new(OP_ADD, TY_I64, ps[0], c);
                args.push((TY_I64, v));
            }
            let r = b.call(f_stack12, &args, Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }

        // 10. Indirect call via `OP_FUNCADDR` + `OP_CALLIND`.
        {
            let mut b = FuncBuilder::new(&mut m, f_indirect, 192);
            let ps = b.params(&[TY_I64, TY_I64]);
            let fp = b.slot(TY_PTR);
            b.op(OP_FUNCADDR, TY_PTR, 0, fp, f_leaf.0, 0);
            let r = b.call_ind(fp, &[(TY_I64, ps[0]), (TY_I64, ps[1])], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }

        // 11. Tail call (`OP_TAILCALL`).
        {
            let mut b = FuncBuilder::new(&mut m, f_tail, 192);
            let ps = b.params(&[TY_I64, TY_I64]);
            b.tail_call(f_leaf, &[(TY_I64, ps[0]), (TY_I64, ps[1])]);
            b.finish();
        }

        // 12. Unsupported exotic op (`OP_BITOP` clz) -> MUST seamlessly fall back to standard stencils and run exact!
        {
            let mut b = FuncBuilder::new(&mut m, f_fallback, 192);
            let ps = b.params(&[TY_I64]);
            let d = b.slot(TY_I64);
            b.op(OP_BITOP, TY_I64, 0, d, ps[0], 0);
            b.ret_val(TY_I64, d);
            b.finish();
        }

        m
    }

    #[test]
    fn wave131_tpde_a64_live_m5_differential_oracle_vs_standard_o0() {
        let ctx = MetalContext::host_only();

        // Compile identical module via BOTH standard `-O0` stencils AND TPDE 2-pass zero-MachineIR!
        let m_std = build_oracle_module(&ctx);
        let mut m_tpde = build_oracle_module(&ctx);
        let plan = Funcs::reachable(&m_tpde);
        let stats = compile_module_tpde_a64(&mut m_tpde, &plan, true);
        assert_eq!(stats.compiled, 11, "all 11 eligible functions must compile via TPDE: {stats:?}");
        assert_eq!(stats.fallback, 1, "exotic OP_BITOP function must cleanly fall back: {stats:?}");
        assert!(stats.frameless >= 4, "leaf functions must emit frameless prologues: {stats:?}");
        assert!(stats.words_emitted > 0);

        let jit_std = JitImage::load(&m_std, JitConfig::default()).expect("std JIT");
        let jit_tpde = JitImage::load(&m_tpde, JitConfig::default()).expect("TPDE JIT");

        let get1 = |j: &JitImage, name: &str| -> extern "C" fn(i64) -> i64 {
            let p = j.fn_addr(sym_hash(name)).expect(name);
            unsafe { std::mem::transmute(p) }
        };
        let get2 = |j: &JitImage, name: &str| -> extern "C" fn(i64, i64) -> i64 {
            let p = j.fn_addr(sym_hash(name)).expect(name);
            unsafe { std::mem::transmute(p) }
        };

        for &(a, b) in &[(0, 0), (7, 13), (12345, -99), (i64::MAX / 4, 42)] {
            assert_eq!(get2(&jit_tpde, "_t_leaf")(a, b), get2(&jit_std, "_t_leaf")(a, b), "leaf({a},{b})");
            assert_eq!(get2(&jit_tpde, "_t_indirect")(a, b), get2(&jit_std, "_t_indirect")(a, b), "indirect({a},{b})");
            assert_eq!(get2(&jit_tpde, "_t_tail")(a, b), get2(&jit_std, "_t_tail")(a, b), "tail({a},{b})");
        }
        for n in [0, 1, 2, 5, 10, 15] {
            assert_eq!(get1(&jit_tpde, "_t_fib")(n), get1(&jit_std, "_t_fib")(n), "fib({n})");
        }
        for n in [0, 1, 10, 100] {
            assert_eq!(get1(&jit_tpde, "_t_loop_sum")(n), get1(&jit_std, "_t_loop_sum")(n), "loop_sum({n})");
        }
        for &(a, d) in &[(100, 7), (-100, 7), (100, -7), (-255, 3), (0x7F, 5), (0x80, 5)] {
            assert_eq!(
                get2(&jit_tpde, "_t_div_shift")(a, d),
                get2(&jit_std, "_t_div_shift")(a, d),
                "div_shift({a},{d})"
            );
        }
        for &(a, b) in &[(10, 20), (u64::MAX as i64, 1), (u64::MAX as i64 - 5, 3)] {
            assert_eq!(get2(&jit_tpde, "_t_ovf_select")(a, b), get2(&jit_std, "_t_ovf_select")(a, b), "ovf_select");
        }
        for &(a, b) in &[(3, 5), (-10, 4), (0, 0), (100, -25)] {
            assert_eq!(get2(&jit_tpde, "_t_fp_math")(a, b), get2(&jit_std, "_t_fp_math")(a, b), "fp_math({a},{b})");
        }
        for idx in 0..8 {
            assert_eq!(get1(&jit_tpde, "_t_mem_idx")(idx), get1(&jit_std, "_t_mem_idx")(idx), "mem_idx({idx})");
        }
        for base in [0, 5, -100, 1000] {
            assert_eq!(get1(&jit_tpde, "_t_caller12")(base), get1(&jit_std, "_t_caller12")(base), "caller12({base})");
        }
        for v in [0, 1, 0x100, i64::MIN] {
            assert_eq!(get1(&jit_tpde, "_t_fallback")(v), get1(&jit_std, "_t_fallback")(v), "fallback({v})");
        }
    }

    #[test]
    fn wave131_tpde_a64_hostile_eviction_ovf_select_and_macho_unwind() {
        use concorde_codegen::cpu::CpuBackend;

        let ctx = MetalContext::host_only();
        let build = || {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 2048, funcs: 8, blocks: 64 }).unwrap();
            let f_spill = m.declare_func();
            let f_brovf = m.declare_func();
            let f_mulovf = m.declare_func();
            let f_sel_alias = m.declare_func();
            let f_odd_copy = m.declare_func();
            m.names = vec![Box::default(); m.n_funcs];
            for (fid, name) in [
                (f_spill, "_h_spill"),
                (f_brovf, "_h_brovf"),
                (f_mulovf, "_h_mulovf"),
                (f_sel_alias, "_h_sel_alias"),
                (f_odd_copy, "_h_odd_copy"),
            ] {
                m.names[fid.0 as usize] = name.into();
                m.exports.push((name.into(), fid.0));
            }
            m.entry_func = f_spill.0;

            // 1. High GPR pressure: 14 simultaneously live intra-BB values (exceeds 7 rolling GPRs -> cold eviction).
            {
                let mut b = FuncBuilder::new(&mut m, f_spill, 256);
                let ps = b.params(&[TY_I64]);
                let mut vs = Vec::with_capacity(14);
                for k in 0..14u64 {
                    let c = b.konst_new(TY_I64, (k + 1) * 17);
                    let v = b.bin_new(OP_ADD, TY_I64, ps[0], c);
                    vs.push(v);
                }
                let mut acc = b.konst_new(TY_I64, 0);
                for (k, &v) in vs.iter().enumerate() {
                    let sh = b.slot(TY_I64);
                    b.imm(OP_SHLI, TY_I64, sh, v, (k as u32) & 3);
                    acc = b.bin_new(OP_XOR, TY_I64, acc, sh);
                    acc = b.bin_new(OP_ADD, TY_I64, acc, v);
                }
                b.ret_val(TY_I64, acc);
                b.finish();
            }

            // 2. Hardware-flag `OP_ADDOVF_U sub=2` + `OP_BR_OVF sub=0` and `OP_SUBOVF_S sub=3` + `OP_BR_OVF sub=2`.
            {
                let mut b = FuncBuilder::new(&mut m, f_brovf, 192);
                let ps = b.params(&[TY_I64, TY_I64]);
                let ovf = b.new_block();
                let ok1 = b.new_block();
                let sum = b.slot(TY_I64);
                b.op(OP_ADDOVF_U, TY_I64, 2, sum, ps[0], ps[1]);
                b.op(OP_BR_OVF, TY_I8, 0, 0, 0, ovf.0);
                b.br(ok1);
                b.place(ok1);
                let diff = b.slot(TY_I64);
                b.op(OP_SUBOVF_S, TY_I64, 3, diff, sum, 5);
                b.op(OP_BR_OVF, TY_I8, 2, 0, 0, ovf.0);
                b.ret_val(TY_I64, diff);
                b.place(ovf);
                let neg1 = b.konst_new(TY_I64, (-1i64) as u64);
                b.ret_val(TY_I64, neg1);
                b.finish();
            }

            // 3. `OP_MULOVF_S` on `I8`, `I16`, `I32`, `I64` (checking both result and overflow flags).
            {
                let mut b = FuncBuilder::new(&mut m, f_mulovf, 256);
                let ps = b.params(&[TY_I64, TY_I64]);
                let a8 = b.slot(TY_I8);
                let b8 = b.slot(TY_I8);
                b.op(OP_TRUNC, TY_I8, 0, a8, ps[0], 0);
                b.op(OP_TRUNC, TY_I8, 0, b8, ps[1], 0);
                let p8 = b.pair_slot(TY_I8);
                b.op(OP_MULOVF_S, TY_I8, 0, p8, a8, b8);
                let f8 = b.slot(TY_I64);
                b.op(OP_ZEXT, TY_I64, TY_I8 as u16, f8, p8 + 1, 0);

                let a32 = b.slot(TY_I32);
                let b32 = b.slot(TY_I32);
                b.op(OP_TRUNC, TY_I32, 0, a32, ps[0], 0);
                b.op(OP_TRUNC, TY_I32, 0, b32, ps[1], 0);
                let p32 = b.pair_slot(TY_I32);
                b.op(OP_MULOVF_S, TY_I32, 0, p32, a32, b32);
                let f32_fl = b.slot(TY_I64);
                b.op(OP_ZEXT, TY_I64, TY_I8 as u16, f32_fl, p32 + 4, 0);

                let p64 = b.pair_slot(TY_I64);
                b.op(OP_MULOVF_S, TY_I64, 0, p64, ps[0], ps[1]);
                let f64_fl = b.slot(TY_I64);
                b.op(OP_ZEXT, TY_I64, TY_I8 as u16, f64_fl, p64 + 8, 0);

                let s1 = b.slot(TY_I64);
                b.imm(OP_SHLI, TY_I64, s1, f32_fl, 1);
                let s2 = b.slot(TY_I64);
                b.imm(OP_SHLI, TY_I64, s2, f64_fl, 2);
                let m1 = b.bin_new(OP_OR, TY_I64, f8, s1);
                let mask = b.bin_new(OP_OR, TY_I64, m1, s2);
                let out = b.bin_new(OP_XOR, TY_I64, p64, mask);
                b.ret_val(TY_I64, out);
                b.finish();
            }

            // 4. `OP_SELECT` sub=0 where `cond` is aliased (address taken -> `SCRATCH0`), plus `TY_F64` select!
            {
                let mut b = FuncBuilder::new(&mut m, f_sel_alias, 256);
                let ps = b.params(&[TY_I64, TY_I64]);
                let cond_slot = b.slot(TY_I8);
                b.op(OP_ICMP_SLT, TY_I8, 0, cond_slot, ps[0], ps[1]);
                let cptr = b.slot(TY_PTR);
                b.frame_addr(cptr, cond_slot);
                // Write cond through pointer so `cond_slot` is guaranteed aliased (`SCRATCH0`).
                let sel_i = b.slot_bytes(16, 8);
                b.copy(TY_I64, sel_i, ps[0]);
                b.copy(TY_I64, sel_i + 8, ps[1]);
                let ri = b.slot(TY_I64);
                b.op(OP_SELECT, TY_I64, 0, ri, cond_slot, sel_i);

                let fa = b.slot(TY_F64);
                let fb = b.slot(TY_F64);
                b.op(OP_SITOFP, TY_F64, TY_I64 as u16, fa, ps[0], 0);
                b.op(OP_SITOFP, TY_F64, TY_I64 as u16, fb, ps[1], 0);
                let sel_f = b.slot_bytes(16, 8);
                b.copy(TY_F64, sel_f, fa);
                b.copy(TY_F64, sel_f + 8, fb);
                let rf = b.slot(TY_F64);
                b.op(OP_SELECT, TY_F64, 0, rf, cond_slot, sel_f);
                let rfi = b.slot(TY_I64);
                b.op(OP_FPTOSI, TY_I64, 1, rfi, rf, 0);
                let sum = b.bin_new(OP_ADD, TY_I64, ri, rfi);
                b.ret_val(TY_I64, sum);
                b.finish();
            }

            // 5. Odd-sized `OP_MEMCPY` (73 B -> >= 64 B loop + 8 + 1 tail) & `OP_COPYN` (13 B -> 8 + 4 + 1).
            {
                let mut b = FuncBuilder::new(&mut m, f_odd_copy, 512);
                let ps = b.params(&[TY_I64]);
                let buf1 = b.slot_bytes(80, 8);
                let buf2 = b.slot_bytes(80, 8);
                let buf3 = b.slot_bytes(16, 8);
                let p1 = b.slot(TY_PTR);
                let p2 = b.slot(TY_PTR);
                b.frame_addr(p1, buf1);
                b.frame_addr(p2, buf2);
                b.op(OP_STORE, TY_I64, 0, p1, ps[0], 0);
                b.op(OP_STORE, TY_I64, 0, p1, ps[0], 64);
                let low = b.slot(TY_I8);
                b.op(OP_TRUNC, TY_I8, 0, low, ps[0], 0);
                b.op(OP_STORE, TY_I8, 0, p1, low, 72);
                b.op(OP_MEMCPY, TY_I8, 0, p2, p1, 73);
                b.op(OP_COPYN, TY_I8, 0, buf3, buf2 + 60, 13);
                let p3 = b.slot(TY_PTR);
                b.frame_addr(p3, buf3);
                let tail_b = b.slot(TY_I8);
                b.op(OP_LOAD, TY_I8, 0, tail_b, p3, 12);
                let tail64 = b.slot(TY_I64);
                b.op(OP_ZEXT, TY_I64, TY_I8 as u16, tail64, tail_b, 0);
                let head64 = b.slot(TY_I64);
                b.op(OP_LOAD, TY_I64, 0, head64, p2, 0);
                let res = b.bin_new(OP_ADD, TY_I64, head64, tail64);
                b.ret_val(TY_I64, res);
                b.finish();
            }

            // 6. Wave 132 (`#3865`) Dual-spill binary-op reload regression: 10 live locals from 1 param (`v0..v9`)
            //    so `seed` and constants spill and both operands of `seed + k` reload when all 7 rolling GPRs are full,
            //    PLUS 16 live `f64` locals exceeding all 14 rolling FPRs (`d18..=d31`)!
            let f_dual_spill = m.declare_func();
            let f_fp_spill = m.declare_func();
            m.names.push("_h_dual_spill".into());
            m.names.push("_h_fp_spill".into());
            m.exports.push(("_h_dual_spill".into(), f_dual_spill.0));
            m.exports.push(("_h_fp_spill".into(), f_fp_spill.0));
            {
                let mut b = FuncBuilder::new(&mut m, f_dual_spill, 512);
                let ps = b.params(&[TY_I64]);
                let seed = ps[0];
                let mut vs = Vec::with_capacity(10);
                for k in 1..=10u64 {
                    let ck = b.konst_new(TY_I64, k);
                    let vk = b.bin_new(OP_ADD, TY_I64, seed, ck);
                    vs.push(vk);
                }
                let mut sum = vs[0];
                for &vk in &vs[1..] {
                    sum = b.bin_new(OP_ADD, TY_I64, sum, vk);
                }
                let ends = b.bin_new(OP_XOR, TY_I64, vs[0], vs[9]);
                let out = b.bin_new(OP_XOR, TY_I64, sum, ends);
                b.ret_val(TY_I64, out);
                b.finish();
            }
            {
                let mut b = FuncBuilder::new(&mut m, f_fp_spill, 512);
                let ps = b.params(&[TY_I64]);
                let fseed = b.slot(TY_F64);
                b.op(OP_SITOFP, TY_F64, TY_I64 as u16, fseed, ps[0], 0);
                let mut fvs = Vec::with_capacity(16);
                for k in 1..=16u64 {
                    let fk = b.konst_new(TY_F64, (k as f64).to_bits());
                    let fv = b.bin_new(OP_FADD, TY_F64, fseed, fk);
                    fvs.push(fv);
                }
                let mut fsum = fvs[0];
                for &fv in &fvs[1..] {
                    fsum = b.bin_new(OP_FADD, TY_F64, fsum, fv);
                }
                let out = b.slot(TY_I64);
                b.op(OP_FPTOSI, TY_I64, 1, out, fsum, 0);
                b.ret_val(TY_I64, out);
                b.finish();
            }

            m
        };

        let m_std = build();
        let mut m_tpde = build();
        let plan = Funcs::reachable(&m_tpde);
        let stats = compile_module_tpde_a64(&mut m_tpde, &plan, true);
        assert_eq!(stats.compiled, 7, "all 7 hostile functions must compile via TPDE: {stats:?}");
        assert_eq!(stats.fallback, 0);

        // Also validate full ARM64 Mach-O emission + `__unwind_info` generation in RAM!
        let (macho_img, _tm) = CpuBackend::new().compile_bytes(&m_tpde, "tpde_hostile").expect("Mach-O build");
        assert_eq!(&macho_img.bytes()[0..4], &0xFEED_FACFu32.to_le_bytes(), "valid MH_MAGIC_64 Mach-O header");

        let jit_std = JitImage::load(&m_std, JitConfig::default()).expect("std JIT");
        let jit_tpde = JitImage::load(&m_tpde, JitConfig::default()).expect("TPDE JIT");
        let get1 = |j: &JitImage, name: &str| -> extern "C" fn(i64) -> i64 {
            let p = j.fn_addr(sym_hash(name)).expect(name);
            unsafe { std::mem::transmute(p) }
        };
        let get2 = |j: &JitImage, name: &str| -> extern "C" fn(i64, i64) -> i64 {
            let p = j.fn_addr(sym_hash(name)).expect(name);
            unsafe { std::mem::transmute(p) }
        };

        for x in [0, 1, -7, 42, 123456789] {
            assert_eq!(get1(&jit_tpde, "_h_spill")(x), get1(&jit_std, "_h_spill")(x), "spill({x})");
            assert_eq!(get1(&jit_tpde, "_h_odd_copy")(x), get1(&jit_std, "_h_odd_copy")(x), "odd_copy({x})");
            assert_eq!(get1(&jit_tpde, "_h_dual_spill")(x), get1(&jit_std, "_h_dual_spill")(x), "dual_spill({x})");
            assert_eq!(get1(&jit_tpde, "_h_fp_spill")(x), get1(&jit_std, "_h_fp_spill")(x), "fp_spill({x})");
        }
        for &(a, b) in &[
            (10, 20),
            (u64::MAX as i64, 1),
            (i64::MIN, 0),
            (i64::MIN + 2, 0),
            (100, -5),
        ] {
            assert_eq!(get2(&jit_tpde, "_h_brovf")(a, b), get2(&jit_std, "_h_brovf")(a, b), "brovf({a},{b})");
            assert_eq!(get2(&jit_tpde, "_h_sel_alias")(a, b), get2(&jit_std, "_h_sel_alias")(a, b), "sel({a},{b})");
        }
        for &(a, b) in &[
            (3, 4),
            (20, 10),
            (-16, 16),
            (100_000, 100_000),
            (1i64 << 40, 1i64 << 30),
            (i64::MIN, -1),
        ] {
            assert_eq!(get2(&jit_tpde, "_h_mulovf")(a, b), get2(&jit_std, "_h_mulovf")(a, b), "mulovf({a},{b})");
        }
    }

    #[test]
    fn wave133_tpde_a64_frame_shift_reclaims_unused_out_args_live_jit() {
        let ctx = MetalContext::host_only();
        let build = || {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
            let f_sum10 = m.declare_func();
            let f_no_stk = m.declare_func();
            let f_with_stk = m.declare_func();
            m.exports.push(("_fs_no_stk".into(), f_no_stk.0));
            m.exports.push(("_fs_with_stk".into(), f_with_stk.0));
            m.names = vec!["_sum10".into(), "_fs_no_stk".into(), "_fs_with_stk".into()];
            m.entry_func = f_no_stk.0;

            // Callee taking 10 i64 args (8 in x0..x7 + 2 on stack at [fp+16], [fp+24]).
            {
                let mut b = FuncBuilder::new(&mut m, f_sum10, 192);
                let ps = b.params(&[TY_I64; 10]);
                let mut acc = ps[0];
                for &p in &ps[1..] {
                    acc = b.bin_new(OP_ADD, TY_I64, acc, p);
                }
                b.ret_val(TY_I64, acc);
                b.finish();
            }
            // Function with `OP_PROLOGUE.d = 2` (certifying align <= 16), `OP_FRAMEADDR`, `OP_COPYN`, zero `OP_ARGSTK`.
            {
                let mut b = FuncBuilder::new(&mut m, f_no_stk, 192);
                let ps = b.params(&[TY_I64]);
                let buf1 = b.slot_bytes(16, 8);
                let buf2 = b.slot_bytes(16, 8);
                let p1 = b.slot(TY_PTR);
                b.op(OP_FRAMEADDR, TY_PTR, 0, p1, buf1, 0);
                b.op(OP_STORE, TY_I64, 0, p1, ps[0], 0);
                b.op(OP_COPYN, TY_I8, 0, buf2, buf1, 8);
                let p2 = b.slot(TY_PTR);
                b.op(OP_FRAMEADDR, TY_PTR, 0, p2, buf2, 0);
                let loaded = b.slot(TY_I64);
                b.op(OP_LOAD, TY_I64, 0, loaded, p2, 0);
                let c7 = b.konst_new(TY_I64, 7);
                let out = b.bin_new(OP_ADD, TY_I64, loaded, c7);
                b.ret_val(TY_I64, out);
                let s = b.first_op();
                b.finish();
                m.ops.as_mut_slice()[s].d = 2;
            }
            // Function with `OP_PROLOGUE.d = 2` AND active 16 B `OP_ARGSTK` (`call f_sum10`).
            {
                let mut b = FuncBuilder::new(&mut m, f_with_stk, 192);
                let ps = b.params(&[TY_I64]);
                let mut args = Vec::with_capacity(10);
                for k in 0..10u64 {
                    let ck = b.konst_new(TY_I64, k + 1);
                    let v = b.bin_new(OP_ADD, TY_I64, ps[0], ck);
                    args.push((TY_I64, v));
                }
                let r = b.call(f_sum10, &args, Some(TY_I64)).unwrap();
                b.ret_val(TY_I64, r);
                let s = b.first_op();
                b.finish();
                m.ops.as_mut_slice()[s].d = 2;
            }
            m
        };

        let m_std = build();
        let mut m_tpde = build();
        let plan = Funcs::reachable(&m_tpde);
        let stats = compile_module_tpde_a64(&mut m_tpde, &plan, true);
        assert_eq!(stats.compiled, 3);
        let nf_no_stk = m_tpde.native_fns[1].as_ref().expect("f_no_stk compiled");
        let nf_with_stk = m_tpde.native_fns[2].as_ref().expect("f_with_stk compiled");
        let orig_no_stk = m_std.ops.as_slice()[m_std.func_first_op.as_slice()[1] as usize].a;
        let orig_with_stk = m_std.ops.as_slice()[m_std.func_first_op.as_slice()[2] as usize].a;
        assert!(
            nf_no_stk.unwind.frame_bytes + 176 <= orig_no_stk,
            "f_no_stk must reclaim unused 192 B out_args (orig={orig_no_stk} B, got={} B)",
            nf_no_stk.unwind.frame_bytes
        );
        assert!(
            nf_with_stk.unwind.frame_bytes >= 16 && nf_with_stk.unwind.frame_bytes + 112 <= orig_with_stk,
            "f_with_stk must preserve 16 B OP_ARGSTK and reclaim unused out_args (orig={orig_with_stk} B, got={} B)",
            nf_with_stk.unwind.frame_bytes
        );

        let jit_std = JitImage::load(&m_std, JitConfig::default()).expect("std JIT");
        let jit_tpde = JitImage::load(&m_tpde, JitConfig::default()).expect("TPDE JIT");
        let get1 = |j: &JitImage, name: &str| -> extern "C" fn(i64) -> i64 {
            let p = j.fn_addr(sym_hash(name)).expect(name);
            unsafe { std::mem::transmute(p) }
        };
        for x in [0, 1, -13, 42, 9999] {
            assert_eq!(get1(&jit_tpde, "_fs_no_stk")(x), get1(&jit_std, "_fs_no_stk")(x));
            assert_eq!(get1(&jit_tpde, "_fs_with_stk")(x), get1(&jit_std, "_fs_with_stk")(x));
        }
    }

    #[test]
    fn wave134_tpde_a64_subslot_overlap_poisons_enclosing_clean_head_live_jit() {
        // Reproduces `#4039` (`chrono-0.4.45` `Time::minute` + `tracing-attributes` on `rustc-main`):
        // a 2-reg call writes `OP_RETVAL(TY_I64)` at `[slot..slot+8)` & `[slot+8..slot+16)`, and a later op reads
        // an interior `TY_I32` at `slot + 4` (which landed on `KIND_CONT` without poisoning the head at `slot`).
        let ctx = MetalContext::host_only();
        let build = || {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 4, blocks: 16 }).unwrap();
            let f_hms = m.declare_func();
            let f_minute = m.declare_func();
            m.exports.push(("_hms".into(), f_hms.0));
            m.exports.push(("_minute".into(), f_minute.0));
            m.names = vec!["_hms".into(), "_minute".into()];
            m.entry_func = f_minute.0;

            // Returns `(h | (m << 32))` in `x0` and `s` in `x1`.
            {
                let mut b = FuncBuilder::new(&mut m, f_hms, 192);
                let ps = b.params(&[TY_I64]);
                let c60 = b.konst_new(TY_I64, 60);
                let sec = b.bin_new(OP_UREM, TY_I64, ps[0], c60);
                let mins = b.bin_new(OP_UDIV, TY_I64, ps[0], c60);
                let h = b.bin_new(OP_UDIV, TY_I64, mins, c60);
                let min = b.bin_new(OP_UREM, TY_I64, mins, c60);
                let min_hi = b.slot(TY_I64);
                b.imm(OP_SHLI, TY_I64, min_hi, min, 32);
                let w0 = b.bin_new(OP_OR, TY_I64, h, min_hi);
                b.op(OP_ARG, TY_I64, 0, 0, w0, 0);
                b.op(OP_ARG, TY_I64, 1, 0, sec, 0);
                b.op(OP_RET, TY_I8, 0, 0, 0, 0);
                b.finish();
            }
            // Calls `_hms(secs)`, stores `x0` at `ret_buf+0`, `x1` at `ret_buf+8`, then reads `TY_I32` at `ret_buf+4`!
            {
                let mut b = FuncBuilder::new(&mut m, f_minute, 192);
                let ps = b.params(&[TY_I64]);
                let ret_buf = b.slot_bytes(16, 8);
                b.op(OP_ARG, TY_I64, 0, 0, ps[0], 0);
                b.op(OP_CALL, TY_I64, 0, 0, f_hms.0, 0);
                b.op(OP_RETVAL, TY_I64, 0, ret_buf, 0, 0);
                b.op(OP_RETVAL, TY_I64, 1, ret_buf + 8, 0, 0);
                let out = b.slot(TY_I64);
                b.op(OP_ZEXT, TY_I64, TY_I32 as u16, out, ret_buf + 4, 0);
                b.ret_val(TY_I64, out);
                let s = b.first_op();
                b.finish();
                m.ops.as_mut_slice()[s].d = 2;
            }
            m
        };

        let m_std = build();
        let mut m_tpde = build();
        let plan = Funcs::reachable(&m_tpde);
        let stats = compile_module_tpde_a64(&mut m_tpde, &plan, true);
        assert_eq!(stats.compiled, 2);

        let jit_std = JitImage::load(&m_std, JitConfig::default()).expect("std JIT");
        let jit_tpde = JitImage::load(&m_tpde, JitConfig::default()).expect("TPDE JIT");
        let get1 = |j: &JitImage, name: &str| -> extern "C" fn(i64) -> i64 {
            let p = j.fn_addr(sym_hash(name)).expect(name);
            unsafe { std::mem::transmute(p) }
        };
        for secs in [0, 59, 60, 3 * 3600 + 5 * 60 + 7, 23 * 3600 + 59 * 60 + 59] {
            assert_eq!(get1(&jit_tpde, "_minute")(secs), get1(&jit_std, "_minute")(secs), "secs={secs}");
        }
    }

    #[test]
    fn wave131_tpde_a64_benchmark_5000_fns_zero_machine_ir_throughput() {
        use concorde_codegen::cpu::CpuBackend;
        use std::time::Instant;

        const N_FNS: usize = 5000;
        let ctx = MetalContext::host_only();
        let build = || {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: N_FNS * 24, funcs: N_FNS + 4, blocks: N_FNS * 4 }).unwrap();
            let mut fids = Vec::with_capacity(N_FNS);
            for k in 0..N_FNS {
                let f = m.declare_func();
                fids.push(f);
                let mut b = FuncBuilder::new(&mut m, f, 192);
                let ps = b.params(&[TY_I64, TY_I64]);
                let acc = b.konst_new(TY_I64, k as u64);
                let i = b.konst_new(TY_I64, 0);
                let hdr = b.new_block();
                let done = b.new_block();
                b.br(hdr);
                b.place(hdr);
                b.jmp_cmp(OP_JMP_ULE, TY_I64, ps[0], i, done);
                let t = b.bin_new(OP_MUL, TY_I64, i, ps[1]);
                b.bin(OP_ADD, TY_I64, acc, acc, t);
                b.imm(OP_ADDI, TY_I64, i, i, 1);
                b.br(hdr);
                b.place(done);
                b.ret_val(TY_I64, acc);
                b.finish();
                m.exports.push((format!("_tpde_b{k}"), f.0));
            }
            m.entry_func = fids[0].0;
            m
        };

        // Warm the shared worker pool before timing both backends so thread-spawn latency doesn't skew Run 1.
        concorde_cpu::shared_pool().run(&|_| {});

        let mut m_tpde = build();
        let plan_tpde = Funcs::reachable(&m_tpde);
        let t0 = Instant::now();
        let stats = compile_module_tpde_a64(&mut m_tpde, &plan_tpde, true);
        let tpde_emit_ms = t0.elapsed().as_secs_f64() * 1e3;
        let (_tpde_bytes, _) = CpuBackend::new().compile_bytes(&m_tpde, "tpde_bench").expect("TPDE Mach-O");
        let tpde_total_ms = t0.elapsed().as_secs_f64() * 1e3;

        let mut m_std = build();
        // Mark prologues for deferred peephole just like `Fx::finish` in real `-O0` builds.
        for fid in 0..m_std.n_funcs {
            let s = m_std.func_first_op.as_slice()[fid] as usize;
            m_std.ops.as_mut_slice()[s].d = 1;
        }
        let mut plan_std = Funcs::reachable(&m_std);
        let t1 = Instant::now();
        crate::peephole::optimize_and_prune_reachable_ex(
            &mut m_std,
            &mut plan_std,
            false,
            true,
            false,
            false,
            crate::opt::OptCfg::from_mode(0, false),
            false,
        );
        let std_peep_ms = t1.elapsed().as_secs_f64() * 1e3;
        let (_std_bytes, _) = CpuBackend::new().compile_bytes(&m_std, "std_bench").expect("Std Mach-O");
        let std_total_ms = t1.elapsed().as_secs_f64() * 1e3;

        assert_eq!(stats.compiled, N_FNS);
        assert_eq!(stats.fallback, 0);
        assert!(stats.words_emitted < N_FNS * 25, "compact ARM64 codegen expected: {stats:?}");
        eprintln!(
            "[tpde_a64 bench] {} fns ({} words, {:.1} w/fn): TPDE emit {:.2} ms ({:.0} fns/ms), \
             TPDE+Mach-O {:.2} ms vs Std peep {:.2} ms / Std+Mach-O {:.2} ms ({:.2}x emit, {:.2}x total)",
            stats.compiled,
            stats.words_emitted,
            stats.words_emitted as f64 / stats.compiled as f64,
            tpde_emit_ms,
            stats.compiled as f64 / tpde_emit_ms.max(0.001),
            tpde_total_ms,
            std_peep_ms,
            std_total_ms,
            std_peep_ms / tpde_emit_ms.max(0.001),
            std_total_ms / tpde_total_ms.max(0.001),
        );
    }
}
