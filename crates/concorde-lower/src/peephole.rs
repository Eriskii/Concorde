//! Zero-allocation epoch-stamped per-function basic-block IR peephole, fused `OP_ICMP + OP_JMPZ/JMPNZ`, `OP_NOP`
//! compaction, destination copy coalescing, whole-function callee-saved `x19..x26` scalar pinning, single-use
//! `FLAG_DEAD_D` (`0x8000` with `fd_lo == 0`) stamping, 4-register (`x12..x15`) basic-block register caching, and
//! multi-arg frameless register-only leaf promotion.
//!
//! All builds (normal + `is_pm_host`) defer peephole via `OP_PROLOGUE.d = 1` in `Fx::finish` and run in parallel
//! strictly on reachable live functions inside `optimize_and_prune_reachable` (fused with parallel bottom-up `nounwind`
//! LSDA pruning and in-place `measure_fn_words_and_pads`, zero work on the ~88% dead unreached functions!).
//!
//! Passes (100% deterministic across shard counts, zero per-function heap allocations):
//! - **Pass A**: Clean non-aliased single-width (`1, 2, 4, 8` B) scalar slot detection (`OP_FRAMEADDR`, `OP_COPYN`,
//!   overlapping widths -> poisoned), BB head marking, and pre-copy-prop destination coalescing.
//! - **Pass B**: Intra-BB copy propagation, `OP_ADDI` pointer-offset folding into `OP_LOAD`/`OP_STORE`, and
//!   `OP_CONST` -> `OP_ADDI`/`OP_SUBI`/`OP_ANDI`/`OP_ORI`/`OP_SHLI`/`OP_LSHRI`/`OP_ASHRI`/`OP_ICMP_*`/`OP_JMP_*`
//!   immediate folding.
//! - **Pass C**: Function-wide backward pure-scalar DCE (`reads == 0 -> OP_NOP`), destination copy coalescing,
//!   fused `OP_ICMP_* + OP_JMPZ/OP_JMPNZ -> OP_JMP_EQ..=OP_JMP_SLE`, and fused `OP_PTRIDX + OP_LOAD/OP_STORE ->
//!   OP_LOAD_IDX/OP_STORE_IDX`.
//! - **Pass D**: In-place `OP_NOP` compaction + `block_first_op` remapping.
//! - **Pass D2**: Whole-function callee-saved `x19..x26` (`k = 4..=7, 9..=12`) pinning for hot multi-BB / call-crossing
//!   scalar slots (`OP_PROLOGUE TY_I64 sub=5/6/7` & `TY_PTR sub=3..=7`, `OP_RET`/`OP_RETI sub=2..=5`, exact
//!   `FLAG_REG_ONLY_D` when BB0-init & 100% cached).
//! - **Pass E**: Adjacent single-use `FLAG_DEAD_D` (`0x8000` with `fd_lo == 0`) stamping.
//! - **Pass F**: Intra-BB 4-register (`x12..x15` / `w12..w15`, `k = 1..=3, 13`) caching (`FLAG_CA_SHIFT`/`FLAG_CA_HI`,
//!   `FLAG_CB_SHIFT`/`FLAG_CB_HI`, `FLAG_FD_SHIFT`/`FLAG_FD_HI`, and pinned `FLAG_REG_ONLY_D`, incl. `OP_PARAM 0..=7`).
//! - **Pass G**: Multi-arg frameless register-only leaf promotion (`OP_PROLOGUE sub=4` = 0 words, `OP_RET`/`OP_RETI sub=1`).

use concorde_codegen::ir::{LPAD_CATCH, ModuleBuf, Op, op_bound};
use concorde_codegen::opcodes::*;
use concorde_codegen::strip::Funcs;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

const NOP: Op = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
/// Maximum function op count optimized on normal builds (proc-macro host builds have no cap).
pub(crate) const NORMAL_MAX_OPS: usize = 4096;
/// `OP_PROLOGUE.d` tag bit certifying a contiguous `Base::Far` block at `[d & 0xFFFF, frame)` (`align = 1 << ((d >> 24) & 7)`).
pub(crate) const COMPACT_FAR_BIT: u32 = 0x8000_0000;
/// Direct scalar slots always live below 32 KiB (`reach(8) == 32768`); higher offsets belong to `Far`/`Huge` objects.
const MAX_SLOT_TABLE: usize = 32768;

/// 4-bit register-cache tags matching `concorde-codegen` (`opcodes.rs` / `tables.rs` / `cg_prelude.metal`):
/// - Scratch caller-saved (`x12..x15`): `1, 2, 3, 13`.
/// - Callee-saved (`x19..x26`): `4, 5, 6, 7, 9, 10, 11, 12`.
const SCRATCH_TAGS: [u16; 4] = [1, 2, 3, 13];
const PIN_TAGS: [u16; 8] = [4, 5, 6, 7, 9, 10, 11, 12];

#[inline]
fn is_scratch_tag(k: u32) -> bool {
    matches!(k, 1..=3 | 13)
}

/// Cache-packed per-slot metadata (`8` B = 1 cache line instead of 4 separate arrays).
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct SlotMeta {
    epoch: u16,
    /// `0` untouched, `1`/`2`/`4`/`8` clean single-width slot head, `0xFE` continuation byte, `0xFF` poisoned.
    sz: u8,
    _pad: u8,
    reads: u16,
    writes: u16,
}

/// Tag bit in `BbSlot::val_tag_idx`: `0` = index into `Scratch::const_vals`, `1` = index into `Scratch::addi_vals`.
/// Constant and pointer-offset facts on a slot are mutually exclusive within a basic block.
const BB_VAL_ADDI: u16 = 0x8000;
const BB_VAL_IDX_MASK: u16 = 0x7FFF;

/// Cache-packed per-BB copy + mutually-exclusive const/addi tracking (`8` B power-of-2 word instead of 6 arrays).
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct BbSlot {
    copy_ep: u16,
    copy_src: u16,
    val_ep: u16,
    val_tag_idx: u16,
}

impl BbSlot {
    #[inline]
    fn const_idx(self, bb_ep: u16) -> Option<usize> {
        (self.val_ep == bb_ep && (self.val_tag_idx & BB_VAL_ADDI) == 0).then_some(self.val_tag_idx as usize)
    }

    #[inline]
    fn addi_idx(self, bb_ep: u16) -> Option<usize> {
        (self.val_ep == bb_ep && (self.val_tag_idx & BB_VAL_ADDI) != 0)
            .then_some((self.val_tag_idx & BB_VAL_IDX_MASK) as usize)
    }
}

/// Cache-packed Pass D2 (`x19..x26`) pinning metadata (`8` B = 1 cache line, lazily resized up to `16384`).
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct PinSlot {
    bad: u16,
    cached: u16,
    seg: u16,
    bb0: u8,
    _pad: u8,
}

/// Epoch-stamped per-slot forward-use state for Pass F's O(BB_LEN) backward summary pass.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct BbUseSlot {
    ep: u16,
    redefined: u8,
    _pad: u8,
    uses: u32,
    cacheable: u32,
    first_use: u32,
    last_use: u32,
}

/// Precomputed intra-BB use summary for op `i`'s defined clean scalar slot in Pass F.
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct BbDefInfo {
    uses: u32,
    cacheable: u32,
    first_use: u32,
    last_use: u32,
    redefined: bool,
}

/// Reusable per-shard / per-worker scratch buffers (zero per-function heap allocations; cache-packed AoS arrays).
#[derive(Default)]
pub struct Scratch {
    /// Current per-function generation for `slots[off].epoch`.
    epoch: u16,
    slots: Vec<SlotMeta>,
    /// Current intra-BB generation for `bb[off].{copy_ep, const_ep, addi_ep}` (O(1) reset per basic block).
    bb_epoch: u16,
    bb: Vec<BbSlot>,
    /// Current intra-BB generation for Pass F's O(L) backward use-summary table (`bb_use`).
    bb_use_epoch: u16,
    bb_use: Vec<BbUseSlot>,
    bb_def_info: Vec<BbDefInfo>,
    const_vals: Vec<u64>,
    /// Active copy-prop destination slots in the current basic block (for O(active) invalidation on writes).
    copy_active: Vec<u16>,
    /// Per-BB pointer-offset tracking (`d = OP_ADDI(base, off)`) for folding into `OP_LOAD` / `OP_STORE`.
    addi_vals: Vec<(u16, u32)>,
    addi_active: Vec<u16>,
    /// Per-op basic-block head marker (`0..len`, includes fallthroughs after branches).
    is_head: Vec<bool>,
    /// Per-op explicit branch/landing-pad target marker (`0..len`, strictly from `block_first_ops`).
    is_target: Vec<bool>,
    /// Compaction index map (`0..=len`) for remapping `block_first_op`.
    remap: Vec<u32>,
    /// Reusable block-id and block-first-op scratch buffers for `optimize_and_prune_reachable`.
    fn_blocks: Vec<u32>,
    fn_block_ops: Vec<u32>,
    /// Reusable whole-function `x19..x26` pinning scratch buffers (lazily grown up to `16384` in Pass D2).
    pin: Vec<PinSlot>,
    pin_cands: Vec<(u32, u32, u8, bool)>,
    /// Clean scalar slot head offsets discovered in Pass A (avoids O(`max_off`) fills/scans in Passes C & D2).
    clean_heads: Vec<u32>,
}

impl Scratch {
    #[inline]
    fn ensure_slot_cap(&mut self, need: usize) {
        if self.slots.len() < need {
            let cap = need.next_multiple_of(1024).min(MAX_SLOT_TABLE);
            self.slots.resize(cap, SlotMeta::default());
            self.bb.resize(cap, BbSlot::default());
            self.bb_use.resize(cap, BbUseSlot::default());
        }
    }

    fn reset_epoch(&mut self, max_off: usize) {
        self.ensure_slot_cap(max_off);
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            for s in &mut self.slots {
                s.epoch = 0;
            }
            for p in &mut self.pin {
                p.bad = 0;
            }
            self.epoch = 1;
        }
        self.clean_heads.clear();
    }

    fn begin_fn(&mut self, max_off: usize, len: usize) {
        self.reset_epoch(max_off);
        self.is_head.clear();
        self.is_head.resize(len, false);
        self.is_target.clear();
        self.is_target.resize(len, false);
        self.copy_active.clear();
        self.addi_active.clear();
        self.const_vals.clear();
        self.addi_vals.clear();
    }

    #[inline]
    fn begin_bb(&mut self) {
        self.bb_epoch = self.bb_epoch.wrapping_add(1);
        if self.bb_epoch == 0 {
            self.bb.fill(BbSlot::default());
            self.bb_epoch = 1;
        }
        self.copy_active.clear();
        self.addi_active.clear();
        self.const_vals.clear();
        self.addi_vals.clear();
    }

    #[inline]
    fn begin_bb_use(&mut self) -> u16 {
        self.bb_use_epoch = self.bb_use_epoch.wrapping_add(1);
        if self.bb_use_epoch == 0 {
            for u in &mut self.bb_use {
                u.ep = 0;
            }
            self.bb_use_epoch = 1;
        }
        self.bb_use_epoch
    }

    #[inline]
    fn touch(&mut self, off: usize) {
        let s = &mut self.slots[off];
        if s.epoch != self.epoch {
            *s = SlotMeta { epoch: self.epoch, sz: 0, _pad: 0, reads: 0, writes: 0 };
        }
    }

    #[inline]
    fn clean_size(&self, off: u32, max_off: usize) -> u8 {
        let i = off as usize;
        if i < max_off {
            let s = self.slots[i];
            if s.epoch == self.epoch && (1..=8).contains(&s.sz) { s.sz } else { 0 }
        } else {
            0
        }
    }

    #[inline]
    fn poison_range(&mut self, lo: usize, hi: usize, max_off: usize) {
        if lo >= max_off {
            return;
        }
        let ep = self.epoch;
        let mut s = lo;
        while s > 0 && self.slots[s].epoch == ep && self.slots[s].sz == 0xFE {
            s -= 1;
        }
        let mut e = hi.min(max_off);
        while e < max_off && self.slots[e].epoch == ep && self.slots[e].sz == 0xFE {
            e += 1;
        }
        let poisoned = SlotMeta { epoch: ep, sz: 0xFF, _pad: 0, reads: 0, writes: 0 };
        self.slots[s..e].fill(poisoned);
    }
}

/// Compact 4-byte slot operand descriptor (`([Access; 3], usize)` returns in 2 registers instead of spilling 44 B).
#[derive(Clone, Copy)]
#[repr(C)]
struct Access {
    /// 0 = `op.d`, 1 = `op.a`, 2 = `op.b`.
    field: u8,
    input: bool,
    size: u8,
    /// Direct reach in KiB (`4, 8, 16, 32` -> `4096..=32768`).
    lim_k: u8,
}

impl Access {
    #[inline]
    fn lim(self) -> u32 {
        (self.lim_k as u32) << 10
    }
}

#[inline]
fn tsz(ty: u8) -> u32 {
    1u32 << TY_LOG2[(ty as usize).min(N_TY - 1)]
}

#[inline]
fn reach(size: u32) -> u32 {
    match size {
        1 => 4096,
        2 => 8192,
        4 => 16384,
        _ => 32768,
    }
}

#[inline]
fn reach_k(size: u8) -> u8 {
    match size {
        1 => 4,
        2 => 8,
        4 => 16,
        _ => 32,
    }
}

/// Zero-allocation slot operand descriptor matching `concorde_codegen::far::operands` exactly.
#[inline]
fn op_accesses(op: &Op) -> ([Access; 3], usize) {
    let z = Access { field: 0, input: true, size: 0, lim_k: 0 };
    let t = tsz(op.ty) as u8;
    let sub = (op.flags & 7) as u8;
    let i = |field, size: u8| Access { field, input: true, size, lim_k: reach_k(size) };
    let o = |field, size: u8| Access { field, input: false, size, lim_k: reach_k(size) };
    let pair = |field, size: u8| Access { field, input: false, size, lim_k: 4 };
    let a1 = |x| ([x, z, z], 1);
    let a2 = |x, y| ([x, y, z], 2);
    let a3 = |x, y, w| ([x, y, w], 3);
    match op.code {
        OP_CONST | OP_GLOBALADDR | OP_FUNCADDR | OP_FRAMEADDR | OP_TLSADDR | OP_PARAMADDR => {
            a1(o(0, if op.code == OP_CONST { t } else { 8 }))
        }
        OP_COPY | OP_TRUNC | OP_ADDI..=OP_ASHRI | OP_XORI | OP_NEG | OP_NOT | OP_FNEG | OP_FSQRT => {
            a2(o(0, t), i(1, t))
        }
        OP_LOAD | OP_ATOMIC_LOAD => a2(o(0, t), i(1, 8)),
        OP_LOAD_IDX => a3(o(0, t), i(1, 8), i(2, 8)),
        OP_STORE | OP_ATOMIC_STORE => a2(i(0, 8), i(1, t)),
        OP_STORE_IDX => a3(i(0, 8), i(1, t), i(2, 8)),
        OP_MEMCPY => a2(i(0, 8), i(1, 8)),
        OP_PTRIDX => a3(o(0, 8), i(1, 8), i(2, 8)),
        OP_ADD..=OP_SREM | OP_FADD..=OP_FDIV => a3(o(0, t), i(1, t), i(2, t)),
        OP_ZEXT | OP_SEXT | OP_SITOFP | OP_UITOFP => a2(o(0, t), i(1, tsz(sub) as u8)),
        OP_FPTOSI | OP_FPTOUI => a2(o(0, t), i(1, if sub == 0 { 4 } else { 8 })),
        OP_FPEXT => a2(o(0, 8), i(1, 4)),
        OP_FPTRUNC => a2(o(0, 4), i(1, 8)),
        OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S if sub == 2 => a3(o(0, t), i(1, t), i(2, t)),
        OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S if sub == 3 => a2(o(0, t), i(1, t)),
        OP_ADDOVF_U..=OP_MULOVF_S => a3(pair(0, t + 1), i(1, t), i(2, t)),
        OP_ICMP_EQ..=OP_ICMP_SLE if sub == 1 => a2(o(0, 1), i(1, t)),
        OP_ICMP_EQ..=OP_ICMP_SLE | OP_FCMP_EQ..=OP_FCMP_GE => a3(o(0, 1), i(1, t), i(2, t)),
        OP_JMPNZ | OP_JMPZ => a1(i(1, 1)),
        OP_JMP_EQ..=OP_JMP_SLE if sub == 1 => a1(i(1, t)),
        OP_JMP_EQ..=OP_JMP_SLE => a2(i(1, t), i(2, t)),
        OP_RETI | OP_ARG | OP_ARGS | OP_ARGF | OP_ARGSTK => a1(i(1, t)),
        OP_PARAM | OP_PARAMF | OP_PARAMSTK | OP_RETVAL | OP_RETVALF => a1(o(0, t)),
        OP_CALLIND | OP_TAILCALLIND | OP_VLD | OP_ZLD => a1(i(1, 8)),
        OP_VST | OP_ZST => a1(i(0, 8)),
        OP_ATOMIC_XCHG | OP_FETCH_ADD..=OP_FETCH_NAND => a3(o(0, t), i(1, 8), i(2, t)),
        OP_ATOMIC_CAS => a3(pair(0, t + 1), i(1, 8), Access { field: 2, input: true, size: 2 * t, lim_k: 4 }),
        _ => ([z; 3], 0),
    }
}

#[inline]
fn slot_of(op: &Op, field: u8) -> u32 {
    match field {
        0 => op.d,
        1 => op.a,
        _ => op.b,
    }
}

#[inline]
fn slot_mut(op: &mut Op, field: u8) -> &mut u32 {
    match field {
        0 => &mut op.d,
        1 => &mut op.a,
        _ => &mut op.b,
    }
}

#[inline]
fn is_scalar_ovf_op(op: &Op) -> bool {
    matches!(op.code, OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S) && matches!(op.flags & 7, 2 | 3)
}

/// Whether `op` writes a single scalar result (`<= 8` B) to `op.d` eligible for `FLAG_DEAD_D` and destination copy
/// coalescing.
#[inline]
fn op_writes_single_scalar_d(op: &Op) -> bool {
    if is_scalar_ovf_op(op) {
        return matches!(op.ty, TY_I32 | TY_I64);
    }
    if matches!(
        op.code,
        OP_NOP | OP_PROLOGUE | OP_PARAM | OP_PARAMF | OP_PARAMSTK | OP_ADDOVF_U..=OP_MULOVF_S | OP_ATOMIC_CAS
    ) {
        return false;
    }
    let (acc, n) = op_accesses(op);
    n > 0 && acc[0].field == 0 && !acc[0].input && acc[0].size <= 8 && acc[0].size.is_power_of_two()
}

/// Verifies that the overflow target block starting at `start` diverges (`OP_TRAP`) within a few ops without reading
/// `dst`, so coalescing `OP_ADDOVF/SUBOVF(sub=2|3).d = dst` across `OP_BR_OVF` never clobbers a value live in the
/// overflow handler (e.g., user `overflowing_add` returning `a` on overflow stays untouched!).
fn block_traps_without_reading(ops: &[Op], start: usize, dst: u32) -> bool {
    let lim = (start + 8).min(ops.len());
    for op in &ops[start..lim] {
        if op.code == OP_NOP {
            continue;
        }
        if op.code == OP_TRAP {
            return true;
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            if a.input && slot_of(op, a.field) == dst {
                return false;
            }
        }
        if matches!(
            op.code,
            OP_BR
                | OP_JMPNZ
                | OP_JMPZ
                | OP_JMP_EQ..=OP_JMP_SLE
                | OP_BR_OVF
                | OP_RET
                | OP_RETI
                | OP_TAILCALL
                | OP_TAILCALLIND
        ) {
            return false;
        }
    }
    false
}

/// Pass A0 (runs BEFORE Pass A alias scanning): fuses `OP_ADDOVF_{U,S}` / `OP_SUBOVF_{U,S}` (`TY_I32 | TY_I64`,
/// `sub = 0`, `d = pair_off`) + immediately following `OP_JMPNZ(a = pair_off + sz, b = panic_blk)` into scalar-dest
/// flag-setting `sub = 2` + hardware-`NZCV` `OP_BR_OVF` when `pair_off + sz` has zero other touches anywhere in the fn.
fn fuse_ovf_jmp(sc: &mut Scratch, ops: &mut [Op], max_off: usize) -> bool {
    let len = ops.len();
    let mut stack_cands = [(0usize, 0u32); 8];
    let mut n_stack = 0usize;
    let mut spill_cands: Vec<(usize, u32)> = Vec::new();
    for i in 1..len.saturating_sub(1) {
        let op = ops[i];
        if !matches!(op.code, OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S)
            || (op.flags & 7) != 0
            || !matches!(op.ty, TY_I32 | TY_I64)
        {
            continue;
        }
        let sz = tsz(op.ty);
        let ovf_slot = op.d.saturating_add(sz);
        if sc.is_target[i + 1]
            || (ovf_slot as usize) >= max_off
            || !op.d.is_multiple_of(sz)
            || op.d.saturating_add(sz) > reach(sz)
        {
            continue;
        }
        let next = ops[i + 1];
        if next.code != OP_JMPNZ || next.ty != TY_I8 || next.a != ovf_slot {
            continue;
        }
        if spill_cands.is_empty() && n_stack < stack_cands.len() {
            stack_cands[n_stack] = (i, ovf_slot);
            n_stack += 1;
        } else {
            if spill_cands.is_empty() {
                spill_cands.extend_from_slice(&stack_cands[..n_stack]);
            }
            spill_cands.push((i, ovf_slot));
        }
    }
    if n_stack == 0 && spill_cands.is_empty() {
        return false;
    }
    let cands: &[(usize, u32)] = if spill_cands.is_empty() { &stack_cands[..n_stack] } else { &spill_cands };
    let mut stack_cnt = [0u8; 8];
    let mut spill_cnt: Vec<u8> = Vec::new();
    let counts: &mut [u8] = if spill_cands.is_empty() {
        &mut stack_cnt[..n_stack]
    } else {
        spill_cnt.resize(cands.len(), 0);
        &mut spill_cnt
    };
    let mut min_s = u32::MAX;
    let mut max_s = 0u32;
    for &(_, s) in cands {
        min_s = min_s.min(s);
        max_s = max_s.max(s);
    }
    let bump_range = |lo: u32, hi: u32, add: u8, counts: &mut [u8]| {
        if hi <= min_s || lo > max_s {
            return;
        }
        for (ci, &(_, s)) in cands.iter().enumerate() {
            if s >= lo && s < hi {
                counts[ci] = counts[ci].saturating_add(add);
            }
        }
    };
    for op in ops.iter() {
        match op.code {
            OP_FRAMEADDR => {
                let lo = op.a;
                let hi = op.a.saturating_add(32);
                bump_range(lo, hi, 255, counts);
            }
            OP_COPYN => {
                let n = op.b.max(1);
                bump_range(op.d, op.d.saturating_add(n), 255, counts);
                bump_range(op.a, op.a.saturating_add(n), 255, counts);
            }
            _ => {}
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let lo = slot_of(op, a.field);
            let hi = lo.saturating_add(a.size as u32);
            bump_range(lo, hi, 1, counts);
        }
    }
    let mut fused_any = false;
    for (&(i, _), &cnt) in cands.iter().zip(counts.iter()) {
        if cnt != 2 {
            continue;
        }
        let op = ops[i];
        let next = ops[i + 1];
        ops[i].flags = (ops[i].flags & !7) | 2;
        let ovf_sub = match op.code {
            OP_ADDOVF_U => 0,
            OP_SUBOVF_U => 1,
            _ => 2,
        };
        ops[i + 1] = Op { code: OP_BR_OVF, ty: TY_I8, flags: ovf_sub, d: 0, a: 0, b: next.b };
        fused_any = true;
    }
    fused_any
}

#[inline]
fn next_non_nop(ops: &[Op], stop: &[bool], from: usize) -> Option<usize> {
    for j in from..ops.len() {
        if stop[j] {
            return None;
        }
        if ops[j].code != OP_NOP {
            return Some(j);
        }
    }
    None
}

/// Coalesces intra-BB `t = expr; dst = copy t` (and `t = OP_ADDOVF/SUBOVF(sub=2|3); OP_BR_OVF panic_blk; dst = copy t`
/// when `panic_blk` traps without reading `dst`) into `dst = expr; NOP`.
fn coalesce_dest_copies(
    sc: &mut Scratch,
    ops: &mut [Op],
    block_first_ops: &[u32],
    fn_start: usize,
    max_off: usize,
) {
    let len = ops.len();
    for i in 1..len {
        if ops[i].code == OP_NOP || ends_bb(ops[i].code) || !op_writes_single_scalar_d(&ops[i]) {
            continue;
        }
        let d1 = ops[i].d;
        let d1_sz = sc.clean_size(d1, max_off);
        if d1_sz == 0 || sc.slots[d1 as usize].reads != 1 {
            continue;
        }
        let Some(j) = next_non_nop(ops, &sc.is_head, i + 1) else { continue };
        // Fallthrough copy after `OP_ADDOVF/SUBOVF(sub=2|3); OP_BR_OVF panic_blk; dst = copy t`.
        let copy_idx = if is_scalar_ovf_op(&ops[i]) && ops[j].code == OP_BR_OVF {
            let Some(m) = next_non_nop(ops, &sc.is_target, j + 1) else { continue };
            if ops[m].code != OP_COPY || ops[m].a != d1 || ops[m].d == d1 || sc.clean_size(ops[m].d, max_off) != d1_sz {
                continue;
            }
            let pb = ops[j].b;
            let pb_raw = if !sc.fn_blocks.is_empty() {
                sc.fn_blocks.binary_search(&pb).ok().map(|idx| block_first_ops[idx])
            } else {
                block_first_ops.get(pb as usize).copied()
            };
            let Some(pb_start) = pb_raw
                .filter(|&raw| (raw as usize) >= fn_start && (raw as usize) < fn_start + len)
                .map(|raw| raw as usize - fn_start)
            else {
                continue;
            };
            if !block_traps_without_reading(ops, pb_start, ops[m].d) {
                continue;
            }
            m
        } else {
            if ops[j].code != OP_COPY || ops[j].a != d1 || ops[j].d == d1 {
                continue;
            }
            j
        };
        let (acc, _) = op_accesses(&ops[i]);
        let d2 = ops[copy_idx].d;
        let acc_sz = acc[0].size as u32;
        if acc_sz != d1_sz as u32
            || acc_sz != tsz(ops[copy_idx].ty)
            || !d2.is_multiple_of(acc_sz)
            || d2.saturating_add(acc_sz) > acc[0].lim()
        {
            continue;
        }
        ops[i].d = d2;
        ops[copy_idx] = NOP;
        sc.slots[d1 as usize].reads = 0;
        sc.slots[d1 as usize].writes = sc.slots[d1 as usize].writes.saturating_sub(1);
        if ops[i].code == OP_COPY && ops[i].d == ops[i].a {
            ops[i] = NOP;
            let d2i = d2 as usize;
            if d2i < max_off {
                sc.slots[d2i].reads = sc.slots[d2i].reads.saturating_sub(1);
                sc.slots[d2i].writes = sc.slots[d2i].writes.saturating_sub(1);
            }
        }
    }
}

/// Counts how many input slot operands of `op` read `slot`.
#[inline]
fn count_slot_reads(op: &Op, slot: u32) -> u32 {
    let (acc, n) = op_accesses(op);
    let mut c = 0u32;
    for a in &acc[..n] {
        if a.input && slot_of(op, a.field) == slot {
            c += 1;
        }
    }
    c
}

/// Pure side-effect-free ops writing `op.d` with zero global/func/import/memory/trap effects (safe to DCE into `OP_NOP`
/// when `op.d` is a clean non-aliased scalar slot with 0 remaining reads).
#[inline]
fn is_pure_scalar_def(op: &Op) -> bool {
    op.ty != TY_I128
        && matches!(
            op.code,
            OP_CONST
                | OP_COPY
                | OP_GLOBALADDR
                | OP_FUNCADDR
                | OP_TRUNC
                | OP_ZEXT
                | OP_SEXT
                | OP_NEG
                | OP_NOT
                | OP_ADD
                | OP_SUB
                | OP_MUL
                | OP_AND
                | OP_OR
                | OP_XOR
                | OP_SHL
                | OP_LSHR
                | OP_ASHR
                | OP_ADDI..=OP_ASHRI
                | OP_XORI
                | OP_ICMP_EQ..=OP_ICMP_SLE
                | OP_FADD..=OP_FSQRT
                | OP_FCMP_EQ..=OP_FCMP_GE
                | OP_SITOFP..=OP_FPTRUNC
                | OP_PTRIDX
        )
}

#[inline]
fn ends_bb(code: u8) -> bool {
    matches!(
        code,
        OP_BR
            | OP_JMPNZ
            | OP_JMPZ
            | OP_JMP_EQ..=OP_JMP_SLE
            | OP_BR_OVF
            | OP_RET
            | OP_RETI
            | OP_TRAP
            | OP_CALL
            | OP_CALLIND
            | OP_CALLEXT
            | OP_TAILCALL
            | OP_TAILCALLIND
    )
}

#[inline]
fn int_kind_1_4(ty: u8) -> u8 {
    match ty {
        TY_I8 => 1,
        TY_I16 => 2,
        TY_I32 => 3,
        TY_I64 | TY_PTR => 4,
        _ => 0,
    }
}

#[inline]
fn kind_32_64(ty: u8) -> u8 {
    match ty {
        TY_I32 => 3,
        TY_I64 => 4,
        _ => 0,
    }
}

#[inline]
fn sz_to_kind(sz: u8) -> u8 {
    match sz {
        1 => 1,
        2 => 2,
        4 => 3,
        8 => 4,
        _ => 0,
    }
}

/// Exact GPR `r0` store-to-load forwarding producer kind (`1` byte-clean `w0`, `2` half-clean `w0`, `3` zero-ext
/// `w0`, `4` `x0`, `0` ineligible), matching `concorde_codegen::cpu::tables::Tables::op_prod_kind`.
#[inline]
fn gpr_fwd_prod_kind(op: &Op) -> u8 {
    match op.code {
        OP_CONST | OP_COPY | OP_LOAD | OP_LOAD_IDX | OP_TRUNC => int_kind_1_4(op.ty),
        // Guard `OP_FRAMEADDR` with `a >= 1 << 24` because `FuncBuilder::finish` rewrites `op.flags = 1` on those.
        OP_FRAMEADDR => u8::from(op.a < (1 << 24)) * 4,
        OP_GLOBALADDR | OP_FUNCADDR | OP_PARAMADDR | OP_PTRIDX => 4,
        OP_ZEXT => match op.ty {
            TY_I16 => 2,
            TY_I32 => 3,
            TY_I64 => 4,
            _ => 0,
        },
        // `OP_SEXT` uses `ldrs* x0`, `OP_NOT` uses 64-bit `orn x0`: only `TY_I64` produces clean `prod == 4`.
        OP_SEXT | OP_NOT => u8::from(op.ty == TY_I64) * 4,
        OP_ICMP_EQ..=OP_ICMP_SLE | OP_FCMP_EQ..=OP_FCMP_GE => 1,
        OP_ADD..=OP_SREM | OP_ADDI..=OP_ASHRI | OP_XORI | OP_NEG => kind_32_64(op.ty),
        OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S if matches!(op.flags & 7, 2 | 3) => kind_32_64(op.ty),
        OP_PARAM | OP_RETVAL if (op.flags & 7) == 0 => u8::from(matches!(op.ty, TY_I64 | TY_PTR)) * 4,
        _ => 0,
    }
}

/// Exact GPR `fill_d_mov` cache producer kind (`1..=4`, `0` ineligible) for `FLAG_FD_SHIFT` (`x12..x15`, `x19..x26`)
/// and `FLAG_REG_ONLY_D`: extends `gpr_fwd_prod_kind` to ALL register-passed `OP_PARAM` `sub = 0..=7` and `OP_RETVAL`
/// (`sub = 0` for `TY_I8..=TY_I64 | TY_PTR`, `sub = 1` for `TY_I64` `x1`), matching `Tables::fill_d_mov` and
/// `cg_prelude.metal`.
#[inline]
fn gpr_fill_d_kind(op: &Op) -> u8 {
    match op.code {
        OP_PARAM if (op.flags & 7) <= 7 => int_kind_1_4(op.ty),
        OP_RETVAL => match op.flags & 7 {
            0 => int_kind_1_4(op.ty),
            1 => u8::from(op.ty == TY_I64) * 4,
            _ => 0,
        },
        _ => gpr_fwd_prod_kind(op),
    }
}

/// Exact GPR `FLAG_CA_SHIFT` consumer kind (`1..=4` for `op.a`, `0` ineligible), matching
/// `concorde_codegen::cpu::tables::Tables::cache_replacements` and `cg_prelude.metal`.
#[inline]
fn gpr_cons_a_kind(op: &Op) -> u8 {
    match op.code {
        OP_COPY | OP_TRUNC | OP_RETI | OP_ARG | OP_STORE | OP_STORE_IDX => int_kind_1_4(op.ty),
        OP_ZEXT => match (op.flags & 7) as u8 {
            TY_I8 => 1,
            TY_I16 => 2,
            TY_I32 => 3,
            _ => 0,
        },
        OP_LOAD | OP_LOAD_IDX | OP_ATOMIC_LOAD | OP_PTRIDX => 4,
        OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_LSHR | OP_UDIV | OP_UREM | OP_ADDI
        | OP_SUBI | OP_ANDI | OP_ORI | OP_XORI | OP_SHLI | OP_LSHRI | OP_NEG | OP_NOT | OP_ADDOVF_U | OP_SUBOVF_U
        | OP_MULOVF_U | OP_ICMP_EQ | OP_ICMP_NE | OP_ICMP_ULT | OP_ICMP_ULE | OP_JMP_EQ | OP_JMP_NE | OP_JMP_ULT
        | OP_JMP_ULE => int_kind_1_4(op.ty),
        // Signed narrow ops use `ldrsb`/`ldrsh` (`cons == 0`); 32/64-bit use unsigned `ldr w0`/`x0`.
        OP_SDIV | OP_SREM | OP_ASHR | OP_ASHRI | OP_ADDOVF_S | OP_SUBOVF_S | OP_MULOVF_S | OP_ICMP_SLT
        | OP_ICMP_SLE | OP_JMP_SLT | OP_JMP_SLE => kind_32_64(op.ty),
        OP_JMPNZ | OP_JMPZ => 1,
        _ => 0,
    }
}

/// Whether `op` is a `TY_I8`/`TY_I16` bitwise or logical-right-shift op whose inputs (`CA` / `CB`) are already
/// cached and whose immediate satisfies codegen's `1w` direct-reg rules (`Tables::direct_reg_words`), so Pass F
/// may stamp `FD | FLAG_REG_ONLY_D` when `reg_only` holds (never when `!reg_only`, since stencil `fill_d_mov == 0`).
#[inline]
fn narrow_bitwise_direct_ok(op: &Op) -> bool {
    if !matches!(op.ty, TY_I8 | TY_I16) || unpack_ca(op.flags) == 0 {
        return false;
    }
    match op.code {
        OP_AND | OP_OR | OP_XOR => unpack_cb(op.flags) != 0,
        OP_ANDI | OP_ORI | OP_XORI => {
            let b = op.b;
            b < if op.ty == TY_I8 { 256 } else { 65536 } && (b == 0 || (b & (b + 1)) == 0 || (b & (b - 1)) == 0)
        }
        OP_LSHRI => op.b < if op.ty == TY_I8 { 8 } else { 16 },
        _ => false,
    }
}

/// Whether `op` is an `OP_STORE_IDX` whose 3rd input (`op.b`, `TY_I64` index) can be served from `FD` (`pack_fd(k)`).
#[inline]
fn store_idx_cons_fd_ok(op: &Op) -> bool {
    let sub = (op.flags & 7) as u8;
    op.code == OP_STORE_IDX
        && matches!(op.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR)
        && (sub == 0 || sub == TY_LOG2[op.ty as usize])
}

/// Exact GPR `FLAG_CB_SHIFT` consumer `(kind, field)` (`field == 2` for `op.b`, `field == 0` for `OP_STORE` /
/// `OP_STORE_IDX` / `OP_ATOMIC_STORE` pointer `op.d`, `(0, 0)` ineligible), matching `Tables::cache_replacements`.
#[inline]
fn gpr_cons_b_kind(op: &Op) -> (u8, u8) {
    let f2 = |k| if k != 0 { (k, 2) } else { (0, 0) };
    match op.code {
        OP_STORE | OP_STORE_IDX => (4, 0),
        OP_ATOMIC_STORE if op.ty != TY_I128 => (4, 0),
        OP_PTRIDX | OP_LOAD_IDX => (4, 2),
        OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_LSHR | OP_UDIV | OP_UREM | OP_MULOVF_U => {
            f2(int_kind_1_4(op.ty))
        }
        OP_ADDOVF_U | OP_SUBOVF_U if (op.flags & 7) != 3 => f2(int_kind_1_4(op.ty)),
        OP_ICMP_EQ | OP_ICMP_NE | OP_ICMP_ULT | OP_ICMP_ULE | OP_JMP_EQ | OP_JMP_NE | OP_JMP_ULT | OP_JMP_ULE
            if (op.flags & 7) == 0 =>
        {
            f2(int_kind_1_4(op.ty))
        }
        OP_SDIV | OP_SREM | OP_ASHR | OP_MULOVF_S => f2(kind_32_64(op.ty)),
        OP_ADDOVF_S | OP_SUBOVF_S if (op.flags & 7) != 3 => f2(kind_32_64(op.ty)),
        OP_ICMP_SLT | OP_ICMP_SLE | OP_JMP_SLT | OP_JMP_SLE if (op.flags & 7) == 0 => f2(kind_32_64(op.ty)),
        _ => (0, 0),
    }
}

/// Whether unsigned immediate `v` is valid for `OP_ICMP_*` / `OP_JMP_*` `sub = 1` (`K_ADD12` `#imm12`, `0..4096`)
/// without altering sign-extension or width semantics.
#[inline]
fn cmp_imm_ok(code: u8, ty: u8, v: u64) -> bool {
    let signed = matches!(code, OP_ICMP_SLT | OP_ICMP_SLE | OP_JMP_SLT | OP_JMP_SLE);
    match (ty, signed) {
        (TY_I8, false) => v < 256,
        (TY_I8, true) => v < 128,
        (TY_I16 | TY_I32 | TY_I64, _) => v < 4096,
        (TY_PTR, false) => v < 4096,
        _ => false,
    }
}

/// Evaluates an integer comparison (`kind`: `0=EQ, 1=NE, 2=ULT, 3=ULE, 4=SLT, 5=SLE`) on two known constants at width
/// `ty`, matching ARM64 `emit_cmp` (`is_imm == false`) and `emit_cmp_imm` (`is_imm == true`, non-negative `#imm12`).
#[inline]
fn eval_const_cmp(kind: u8, ty: u8, va: u64, vb: u64, is_imm: bool) -> bool {
    let bits = (tsz(ty) as u32) * 8;
    let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let ua = va & mask;
    let ub = if is_imm { vb } else { vb & mask };
    let sext = |x: u64| -> i64 {
        let sh = 64 - bits;
        ((x << sh) as i64) >> sh
    };
    let sa = sext(ua);
    let sb = if is_imm { vb as i64 } else { sext(ub) };
    match kind {
        0 => ua == ub,
        1 => ua != ub,
        2 => ua < ub,
        3 => ua <= ub,
        4 => sa < sb,
        _ => sa <= sb,
    }
}

/// Fuses intra-BB `OP_ICMP_*` (clean single-read bool `d`, `sub = 0` or `sub = 1`) + `OP_JMPZ`/`OP_JMPNZ` into
/// `OP_JMP_EQ..=OP_JMP_SLE`, also folding swapped LHS constants (e.g. `10 <= x` + `JMPZ` -> `OP_JMP_ULT sub=1 #10`).
fn fuse_icmp_jmp(sc: &mut Scratch, ops: &mut [Op], max_off: usize) {
    let len = ops.len();
    for i in 1..len {
        let (code, sub, d) = (ops[i].code, ops[i].flags & 7, ops[i].d);
        if !(OP_ICMP_EQ..=OP_ICMP_SLE).contains(&code)
            || !matches!(ops[i].ty, TY_I8..=TY_I64 | TY_PTR)
            || sub > 1
            || sc.clean_size(d, max_off) != 1
            || sc.slots[d as usize].reads != 1
        {
            continue;
        }
        let Some(j) = next_non_nop(ops, &sc.is_head, i + 1) else { continue };
        let jcode = ops[j].code;
        let (jmp_idx, zext_kill, jump_if_true, blk) = if matches!(jcode, OP_JMPNZ | OP_JMPZ) && ops[j].a == d {
            (j, None, jcode == OP_JMPNZ, ops[j].b)
        } else if jcode == OP_ZEXT
            && ops[j].ty == TY_I64
            && (ops[j].flags & 7) == TY_I8 as u16
            && ops[j].a == d
            && sc.clean_size(ops[j].d, max_off) == 8
            && sc.slots[ops[j].d as usize].reads == 1
        {
            // Fold `OP_ICMP_* -> OP_ZEXT(I8->I64) -> OP_JMP_EQ/NE sub=1 #0/#1` (niche 2-variant `Option` checks).
            let z = ops[j].d;
            let Some(k) = ((j + 1)..len).take_while(|&k| !sc.is_head[k]).find(|&k| {
                let kc = ops[k].code;
                kc != OP_NOP
                    && !(kc == OP_CONST && sc.clean_size(ops[k].d, max_off) != 0 && sc.slots[ops[k].d as usize].reads == 0)
            }) else {
                continue;
            };
            if !matches!(ops[k].code, OP_JMP_EQ | OP_JMP_NE)
                || (ops[k].flags & 7) != 1
                || ops[k].ty != TY_I64
                || ops[k].a != z
                || ops[k].b > 1
            {
                continue;
            }
            (k, Some((j, z)), (ops[k].code == OP_JMP_EQ) == (ops[k].b == 1), ops[k].d)
        } else {
            continue;
        };
        let cmp_ty = if ops[i].ty == TY_PTR { TY_I64 } else { ops[i].ty };
        let (a, b) = (ops[i].a, ops[i].b);
        let (fused_code, mut fused_flags, lhs, mut rhs) = if jump_if_true {
            (OP_JMP_EQ + (code - OP_ICMP_EQ), sub, a, b)
        } else if sub == 1 {
            match code {
                OP_ICMP_EQ => (OP_JMP_NE, 1, a, b),
                OP_ICMP_NE => (OP_JMP_EQ, 1, a, b),
                _ => continue,
            }
        } else {
            match code {
                OP_ICMP_EQ => (OP_JMP_NE, 0, a, b),
                OP_ICMP_NE => (OP_JMP_EQ, 0, a, b),
                OP_ICMP_ULT => (OP_JMP_ULE, 0, b, a),
                OP_ICMP_ULE => (OP_JMP_ULT, 0, b, a),
                OP_ICMP_SLT => (OP_JMP_SLE, 0, b, a),
                _ => (OP_JMP_SLT, 0, b, a),
            }
        };
        // If `OP_JMPZ` swapped a former LHS constant onto `rhs`, fold directly to `OP_JMP_* sub=1`.
        if fused_flags == 0
            && (rhs as usize) < max_off
            && sc.clean_size(rhs, max_off) == tsz(cmp_ty) as u8
            && sc.slots[rhs as usize].writes == 1
        {
            for k in (1..i).rev() {
                if sc.is_head[k + 1] {
                    break;
                }
                if ops[k].code == OP_CONST
                    && ops[k].d == rhs
                    && matches!(ops[k].ty, TY_I8..=TY_I64 | TY_PTR)
                    && tsz(ops[k].ty) == tsz(cmp_ty)
                {
                    let v = ops[k].a as u64 | ((ops[k].b as u64) << 32);
                    if cmp_imm_ok(fused_code, cmp_ty, v) {
                        sc.slots[rhs as usize].reads = sc.slots[rhs as usize].reads.saturating_sub(1);
                        fused_flags = 1;
                        rhs = v as u32;
                    }
                    break;
                }
            }
        }
        ops[i] = NOP;
        sc.slots[d as usize].reads = 0;
        sc.slots[d as usize].writes = sc.slots[d as usize].writes.saturating_sub(1);
        if let Some((zi, z)) = zext_kill {
            ops[zi] = NOP;
            sc.slots[z as usize].reads = 0;
            sc.slots[z as usize].writes = sc.slots[z as usize].writes.saturating_sub(1);
        }
        ops[jmp_idx] = Op { code: fused_code, ty: cmp_ty, flags: fused_flags, d: blk, a: lhs, b: rhs };
    }
}

/// Whether `off` is a valid scaled ARM64 immediate byte offset for `OP_LOAD` / `OP_STORE` of type `ty`, matching
/// `ops_mem.rs` (`S_B` / `S_B | S_PLUS8` unsigned 12-bit scaled reach).
#[inline]
fn load_store_off_ok(ty: u8, off: u64) -> bool {
    if (ty as usize) >= N_TY {
        return false;
    }
    let s = TY_LOG2[ty as usize] as u32;
    if s == 4 {
        (off & 7) == 0 && (off.saturating_add(8) >> 3) < 4096
    } else {
        (off & ((1u64 << s) - 1)) == 0 && (off >> s) < 4096
    }
}

/// Fuses intra-BB `t = OP_PTRIDX(TY_I64, sh, base, idx)` with a following single-use `OP_LOAD(ty, t, 0)` or
/// `OP_STORE(ty, d=t, a=val, b=0)` (clean single-read `t`, non-128 `ty`, `sh in 0..=4`) into `OP_LOAD_IDX` /
/// `OP_STORE_IDX` + `NOP` when neither `t`, `base`, nor `idx` is clobbered between them.
fn fuse_ptridx_mem(sc: &mut Scratch, ops: &mut [Op], max_off: usize) {
    let len = ops.len();
    for i in 1..len {
        let op = ops[i];
        if op.code != OP_PTRIDX || op.ty != TY_I64 {
            continue;
        }
        let sh = op.flags & 7;
        if sh > 4 {
            continue;
        }
        let t = op.d;
        if sc.clean_size(t, max_off) != 8 || sc.slots[t as usize].reads != 1 {
            continue;
        }
        let base = op.a;
        let idx = op.b;
        if !base.is_multiple_of(8) || base + 8 > reach(8) || !idx.is_multiple_of(8) || idx + 8 > reach(8) {
            continue;
        }
        let both_clean = sc.clean_size(base, max_off) == 8 && sc.clean_size(idx, max_off) == 8;
        for j in (i + 1)..len {
            if sc.is_head[j] {
                break;
            }
            let next = ops[j];
            if next.code == OP_NOP {
                continue;
            }
            let fused = if (next.flags & 7) == 0
                && next.b == 0
                && matches!(next.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_F32 | TY_F64 | TY_PTR)
            {
                if next.code == OP_LOAD && next.a == t {
                    Some(Op { code: OP_LOAD_IDX, ty: next.ty, flags: sh, d: next.d, a: base, b: idx })
                } else if next.code == OP_STORE && next.d == t && next.a != t {
                    Some(Op { code: OP_STORE_IDX, ty: next.ty, flags: sh, d: base, a: next.a, b: idx })
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(fop) = fused {
                ops[j] = fop;
                ops[i] = NOP;
                sc.slots[t as usize].reads = 0;
                sc.slots[t as usize].writes = sc.slots[t as usize].writes.saturating_sub(1);
                break;
            }
            if ends_bb(next.code) {
                break;
            }
            let (acc, n) = op_accesses(&next);
            let mut hazard = false;
            for a in &acc[..n] {
                let s = slot_of(&next, a.field);
                if a.input {
                    if s == t {
                        hazard = true;
                        break;
                    }
                } else {
                    let s_end = s.saturating_add(a.size as u32);
                    if (s < t + 8 && s_end > t)
                        || (s < base + 8 && s_end > base)
                        || (s < idx + 8 && s_end > idx)
                    {
                        hazard = true;
                        break;
                    }
                }
            }
            if hazard {
                break;
            }
            if !both_clean
                && matches!(
                    next.code,
                    OP_STORE
                        | OP_STORE_IDX
                        | OP_MEMCPY
                        | OP_COPYN
                        | OP_ATOMIC_STORE
                        | OP_ATOMIC_XCHG
                        | OP_ATOMIC_CAS
                        | OP_FETCH_ADD..=OP_FETCH_NAND
                        | OP_VST
                        | OP_ZST
                        | OP_INSN
                        | OP_TLSADDR
                )
            {
                break;
            }
        }
    }
}

#[inline]
fn aligned_and_in_reach(slot: u32, kind_1_4: u8) -> bool {
    let s = (kind_1_4 - 1) as u32;
    (slot & ((1u32 << s) - 1)) == 0 && (slot >> s) < 4096
}

/// Conservative exact subset of `concorde_codegen::cpu::tables::Tables::can_forward` on integer/pointer ops.
#[inline]
fn exact_can_forward(prev: &Op, curr: &Op) -> bool {
    if (prev.flags & FLAG_REG_ONLY_D) != 0
        || matches!(
            curr.code,
            OP_LOAD | OP_LOAD_IDX | OP_ATOMIC_LOAD | OP_STORE | OP_STORE_IDX | OP_ATOMIC_STORE | OP_ARG
        )
    {
        return false;
    }
    let cons = gpr_cons_a_kind(curr);
    cons != 0 && gpr_fwd_prod_kind(prev) == cons && prev.d == curr.a && aligned_and_in_reach(curr.a, cons)
}

/// Conservative exact subset of `Tables::forward_b_mov` on integer/pointer ops.
#[inline]
fn exact_forward_b_mov(prev: &Op, curr: &Op) -> bool {
    if (prev.flags & FLAG_REG_ONLY_D) != 0 {
        return false;
    }
    let (cons_b, field) = gpr_cons_b_kind(curr);
    field == 2
        && cons_b != 0
        && gpr_fwd_prod_kind(prev) == cons_b
        && prev.d == curr.b
        && curr.a != curr.b
        && aligned_and_in_reach(curr.b, cons_b)
}

/// Conservative exact subset of `Tables::can_forward_x9` (`1` = `OP_LOAD` ptr `a`, `2` = `OP_STORE`/`OP_STORE_IDX`
/// ptr `d`, `3` = `OP_LOAD_IDX` ptr `a`).
#[inline]
fn exact_can_forward_x9(prev: &Op, curr: &Op) -> u8 {
    if (prev.flags & FLAG_REG_ONLY_D) != 0 || gpr_fwd_prod_kind(prev) != 4 {
        return 0;
    }
    if curr.code == OP_LOAD && prev.d == curr.a && aligned_and_in_reach(curr.a, 4) {
        1
    } else if matches!(curr.code, OP_STORE | OP_STORE_IDX) && prev.d == curr.d && aligned_and_in_reach(curr.d, 4) {
        2
    } else if curr.code == OP_LOAD_IDX && prev.d == curr.a && aligned_and_in_reach(curr.a, 4) {
        3
    } else {
        0
    }
}

/// Conservative exact subset of `Tables::can_skip_store`: guarantees codegen omits `curr`'s trailing `str r0, [sp, #d]`.
#[inline]
fn exact_can_skip_store(curr: &Op, next: &Op) -> bool {
    let dead_d = has_dead_d(curr.flags);
    if exact_can_forward(curr, next) {
        if dead_d {
            let (cb, f) = gpr_cons_b_kind(next);
            if f != 2 || cb == 0 {
                return true;
            }
            let sz = 1u64 << (cb - 1);
            let (nb, cd) = (next.b as u64, curr.d as u64);
            return nb + sz <= cd || nb >= cd + sz;
        }
        return next.code == OP_RETI;
    }
    if !dead_d {
        return false;
    }
    if exact_forward_b_mov(curr, next) {
        let (cb, _) = gpr_cons_b_kind(next);
        let sz = 1u64 << (cb - 1);
        let (na, cd) = (next.a as u64, curr.d as u64);
        return na + sz <= cd || na >= cd + sz;
    }
    match exact_can_forward_x9(curr, next) {
        1 => true,
        2 => {
            let (na, cd) = (next.a as u64, curr.d as u64);
            if na + 16 > cd && na < cd + 8 {
                return false;
            }
            if next.code == OP_STORE_IDX {
                let nb = next.b as u64;
                if nb + 8 > cd && nb < cd + 8 {
                    return false;
                }
            }
            true
        }
        3 => {
            let (nb, cd) = (next.b as u64, curr.d as u64);
            nb + 32 <= cd || nb >= cd + 8
        }
        _ => false,
    }
}

/// Pass D2: Whole-function callee-saved `x19..x26` (`k in PIN_TAGS`) scalar slot pinning for multi-BB / call-crossing
/// functions. Allocates the minimal callee-saved pair tier (`1..=2` -> 1 pair `+16B`, `3..=4` -> 2 pairs `+32B`,
/// `5..=6` -> 3 pairs `+48B`, `7..=8` -> 4 pairs `+64B`). Sets `FLAG_REG_ONLY_D` strictly when 100% of reads are cached
/// AND the slot is provably initialized before any read in entry block 0.
fn pin_callee_saved_slots(
    sc: &mut Scratch,
    ops: &mut [Op],
    new_len: usize,
    max_off: usize,
    unlimited: bool,
    after_b_finish: bool,
    is_x86: bool,
) {
    if !after_b_finish || (!unlimited && new_len > 1024) || new_len < 4 {
        return;
    }
    let old_a = ops[0].a;
    if ops[0].code != OP_PROLOGUE
        || ops[0].ty != TY_I64
        || (ops[0].flags & 7) != 0
        || (old_a & 15) != 0
        || old_a >= 16384 - 64
        || (old_a as usize) < max_off
    {
        return;
    }
    if sc.pin.len() < max_off {
        let cap = max_off.next_multiple_of(1024).min(16384);
        sc.pin.resize(cap, PinSlot::default());
    }
    let ep = sc.epoch;
    for &s_u32 in &sc.clean_heads {
        let s = s_u32 as usize;
        if s < max_off {
            let p = &mut sc.pin[s];
            p.cached = 0;
            p.seg = 0;
            p.bb0 = 0;
        }
    }
    // Single fused pass over `ops[1..new_len]`: checks eligibility (`worth_frame` / no tailcalls / valid ret),
    // tracks `in_bb0` (exact entry dominator prefix `1..bb0_end`), and gathers `pin.{seg, cached, bad, bb0}`.
    let mut has_multi_bb = false;
    let mut worth_frame = false;
    let mut in_bb0 = true;
    let mut seg_id = 1u16;
    for (idx, op) in ops.iter().enumerate().take(new_len).skip(1) {
        if idx > 1 && sc.is_head[idx] {
            has_multi_bb = true;
            worth_frame = true;
            seg_id = seg_id.saturating_add(1).min(u16::MAX - 1);
            if sc.is_target[idx] {
                in_bb0 = false;
            }
        }
        match op.code {
            OP_TAILCALL | OP_TAILCALLIND | OP_INSN => return,
            OP_RET if (op.flags & 7) != 0 || op.ty != TY_I8 => return,
            OP_RETI
                if (op.flags & 7) != 0
                    || !matches!(op.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR | TY_I128) =>
            {
                return;
            }
            OP_CALL | OP_CALLIND | OP_CALLEXT | OP_TLSADDR | OP_FRAMEADDR | OP_COPYN | OP_MEMCPY | OP_PARAMSTK
            | OP_ARGSTK => {
                worth_frame = true;
            }
            _ => {}
        }
        if !matches!(op.code, OP_NOP | OP_BR | OP_RET | OP_TRAP | OP_CALL | OP_CALLEXT) {
            let (acc, n) = op_accesses(op);
            for a in &acc[..n] {
                let s = slot_of(op, a.field);
                let si = s as usize;
                if si >= max_off {
                    continue;
                }
                let sz = sc.clean_size(s, max_off);
                if sz == 0 {
                    continue;
                }
                let p = &mut sc.pin[si];
                if p.seg == 0 {
                    p.seg = seg_id;
                } else if p.seg != seg_id {
                    p.seg = u16::MAX;
                }
                let kind = sz_to_kind(sz);
                if !a.input {
                    let is_scalar_d_write = op.code == OP_PARAM || op_writes_single_scalar_d(op);
                    if a.field != 0
                        || !is_scalar_d_write
                        || gpr_fill_d_kind(op) != kind
                        || !aligned_and_in_reach(s, kind)
                    {
                        p.bad = ep;
                    } else if in_bb0 && p.bb0 == 0 {
                        p.bb0 = 1;
                    }
                } else if in_bb0 && p.bb0 == 0 {
                    p.bb0 = 2;
                }
            }
            let mut bump_cached = |slot: u32, kind: u8| {
                let s = slot as usize;
                if kind != 0
                    && s < max_off
                    && sc.clean_size(slot, max_off) == (1u8 << (kind - 1))
                    && aligned_and_in_reach(slot, kind)
                {
                    sc.pin[s].cached = sc.pin[s].cached.saturating_add(1);
                }
            };
            bump_cached(op.a, gpr_cons_a_kind(op));
            let (cbk, cbf) = gpr_cons_b_kind(op);
            bump_cached(slot_of(op, cbf), cbk);
            if store_idx_cons_fd_ok(op) {
                bump_cached(op.b, 4);
            }
        }
        if op.code == OP_TLSADDR {
            seg_id = seg_id.saturating_add(1).min(u16::MAX - 1);
        }
        if in_bb0
            && ends_bb(op.code)
            && !(matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) && op.b == 0)
        {
            in_bb0 = false;
        }
    }
    // Single-BB call-free pure scalar leaves stay framed=0 so Pass F (`x12..x14`) + Pass G promote them to 0-word leaves.
    if !worth_frame {
        return;
    }

    let min_ops = if has_multi_bb { 3u32 } else { 4u32 };
    sc.pin_cands.clear();
    for &s_u32 in &sc.clean_heads {
        let s = s_u32 as usize;
        let sm = sc.slots[s];
        let pm = sc.pin[s];
        if sm.epoch != ep || pm.bad == ep || pm.seg != u16::MAX {
            continue;
        }
        let kind = sz_to_kind(sm.sz);
        if kind == 0 {
            continue;
        }
        let (writes, reads, cached) = (sm.writes as u32, sm.reads as u32, pm.cached as u32);
        if writes == 0 || cached < 2 || writes.saturating_add(cached) < min_ops || !aligned_and_in_reach(s as u32, kind)
        {
            continue;
        }
        let reg_only = cached == reads && pm.bb0 == 1;
        let score = cached.saturating_mul(2).saturating_add(if reg_only { writes } else { 0 });
        sc.pin_cands.push((score, s as u32, kind, reg_only));
    }
    if sc.pin_cands.is_empty() {
        return;
    }
    sc.pin_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    // x86_64 has 5 callee-saved cache registers (`PIN_TAGS[..5] = [4, 5, 6, 7, 9]` -> `rbx, r12..r15`);
    // AArch64 has 8 (`x19..x26`).
    let max_pin = if is_x86 { 5 } else { PIN_TAGS.len() };
    let n_pin = sc.pin_cands.len().min(max_pin);
    let mut pinned = [(u32::MAX, 0u8, false); 8];
    for i in 0..n_pin {
        let (_, slot, kind, reg_only) = sc.pin_cands[i];
        pinned[i] = (slot, kind, reg_only);
    }

    let (add_bytes, pty, pflags, ret_sub) = match n_pin {
        1..=2 => (16, if old_a + 16 < 4096 { TY_I64 } else { TY_PTR }, if old_a + 16 < 4096 { 5 } else { 3 }, 2u16),
        3..=4 => (32, TY_I64, if old_a + 32 < 4096 { 6 } else { 7 }, 3),
        5..=6 => (48, TY_PTR, if old_a + 48 < 4096 { 5 } else { 4 }, 4),
        _ => (64, TY_PTR, if old_a + 64 < 4096 { 6 } else { 7 }, 5),
    };
    ops[0].a = old_a + add_bytes;
    ops[0].ty = pty;
    ops[0].flags = pflags;

    let find_pin = |slot: u32, want_kind: u8| -> Option<(u16, bool)> {
        (want_kind != 0)
            .then(|| pinned[..n_pin].iter().position(|&(s, k, _)| s == slot && k == want_kind))
            .flatten()
            .map(|idx| (PIN_TAGS[idx], pinned[idx].2))
    };
    for op in &mut ops[1..new_len] {
        if matches!(op.code, OP_RET | OP_RETI) {
            op.flags = (op.flags & !7) | ret_sub;
        }
        if let Some((tag, _)) = find_pin(op.a, gpr_cons_a_kind(op)) {
            op.flags |= pack_ca(tag);
        }
        let (cbk, cbf) = gpr_cons_b_kind(op);
        if let Some((tag, _)) = find_pin(slot_of(op, cbf), cbk) {
            op.flags |= pack_cb(tag);
        }
        if store_idx_cons_fd_ok(op)
            && let Some((tag, _)) = find_pin(op.b, 4)
        {
            op.flags |= pack_fd(tag);
        }
        if (op.code == OP_PARAM || op_writes_single_scalar_d(op))
            && let Some((tag, reg_only)) = find_pin(op.d, gpr_fill_d_kind(op))
        {
            op.flags |= pack_fd(tag);
            if reg_only {
                op.flags |= FLAG_REG_ONLY_D;
            }
        }
    }
}

/// Promotes a 100% register-only leaf function (`0` stack writes, `0` stack reads, no calls/stack-ops, using only
/// caller-saved `x12..x15` `k in SCRATCH_TAGS` + `OP_PARAM 0..=7`) to frameless execution: `OP_PROLOGUE(sub=4)` (`0`
/// words) and `OP_RET`/`OP_RETI(sub=1)` (`1`-word `ret` / `2`-word `ldv+ret`).
fn promote_frameless_leaf(
    ops: &mut [Op],
    is_head: &[bool],
    new_len: usize,
    max_off: usize,
    after_b_finish: bool,
    is_x86: bool,
) {
    if new_len < 2 || ops[0].code != OP_PROLOGUE || (ops[0].flags & 7) != 0 {
        return;
    }
    // Before `FuncBuilder::finish`, guard frame size so `finish` cannot overwrite `flags = 4` with a stack probe.
    if !after_b_finish && (max_off >= 8192 || new_len > 64) {
        return;
    }
    let max_param = if is_x86 { 5 } else { 7 };
    for i in 1..new_len {
        let op = &ops[i];
        if !matches!(op.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR) {
            return;
        }
        let allowed = match op.code {
            OP_CONST | OP_COPY | OP_TRUNC | OP_ZEXT | OP_SEXT | OP_GLOBALADDR | OP_FUNCADDR | OP_LOAD | OP_LOAD_IDX
            | OP_STORE | OP_PTRIDX | OP_ADD..=OP_SREM | OP_ADDI..=OP_ASHRI | OP_XORI | OP_NEG | OP_NOT
            | OP_ICMP_EQ..=OP_ICMP_SLE | OP_BR | OP_JMPNZ | OP_JMPZ | OP_JMP_EQ..=OP_JMP_SLE | OP_BR_OVF | OP_RET
            | OP_RETI => true,
            OP_STORE_IDX => store_idx_cons_fd_ok(op),
            OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S => {
                matches!(op.flags & 7, 2 | 3) && matches!(op.ty, TY_I32 | TY_I64)
            }
            OP_PARAM => (op.flags & 7) <= max_param,
            _ => false,
        };
        if !allowed {
            return;
        }
        let (acc, n) = op_accesses(op);
        // 1. Verify zero stack writes: any output slot must be provably elided by `FLAG_REG_ONLY_D` or `can_skip_store`.
        if n > 0 && !acc[0].input {
            let fd = unpack_fd(op.flags);
            let reg_only_ok = is_scratch_tag(fd)
                && (op.flags & FLAG_REG_ONLY_D) != 0
                && (gpr_fill_d_kind(op) != 0 || narrow_bitwise_direct_ok(op));
            let skip_ok = i + 1 < new_len && !is_head[i + 1] && exact_can_skip_store(op, &ops[i + 1]);
            if !reg_only_ok && !skip_ok {
                return;
            }
        }
        // 2. Verify zero stack reads: every input slot must be served from `x12..x15` (`CA`/`CB`/`FD`) or adjacent forwarding.
        let ca = unpack_ca(op.flags);
        let cb = unpack_cb(op.flags);
        let prev_ok = i > 1 && !is_head[i];
        for a in &acc[..n] {
            if !a.input {
                continue;
            }
            let ok = match a.field {
                1 => {
                    if op.code == OP_LOAD {
                        (is_scratch_tag(ca) && aligned_and_in_reach(op.a, 4))
                            || (prev_ok && exact_can_forward_x9(&ops[i - 1], op) == 1)
                    } else if op.code == OP_LOAD_IDX {
                        (is_scratch_tag(ca) && aligned_and_in_reach(op.a, 4))
                            || (prev_ok && exact_can_forward_x9(&ops[i - 1], op) == 3)
                    } else if matches!(op.code, OP_STORE | OP_STORE_IDX) {
                        let ak = gpr_cons_a_kind(op);
                        is_scratch_tag(ca) && ak != 0 && aligned_and_in_reach(op.a, ak)
                    } else {
                        let ak = gpr_cons_a_kind(op);
                        (is_scratch_tag(ca) && ak != 0 && aligned_and_in_reach(op.a, ak))
                            || (prev_ok && exact_can_forward(&ops[i - 1], op))
                    }
                }
                2 => {
                    if store_idx_cons_fd_ok(op) {
                        is_scratch_tag(unpack_fd(op.flags)) && aligned_and_in_reach(op.b, 4)
                    } else {
                        let (bk, bf) = gpr_cons_b_kind(op);
                        bf == 2
                            && bk != 0
                            && aligned_and_in_reach(op.b, bk)
                            && (is_scratch_tag(cb) || (prev_ok && exact_forward_b_mov(&ops[i - 1], op)))
                    }
                }
                0 => {
                    matches!(op.code, OP_STORE | OP_STORE_IDX)
                        && aligned_and_in_reach(op.d, 4)
                        && (is_scratch_tag(cb) || (prev_ok && exact_can_forward_x9(&ops[i - 1], op) == 2))
                }
                _ => false,
            };
            if !ok {
                return;
            }
        }
    }
    ops[0].flags = 4;
    ops[0].a = 0;
    for op in &mut ops[1..new_len] {
        if matches!(op.code, OP_RET | OP_RETI) {
            op.flags = (op.flags & !7) | 1;
        }
    }
}

/// Runs `run_range(state, lo..hi)` over `0..len` in parallel chunks and merges per-thread states into `acc`.
fn par_chunks<L, A>(
    len: usize,
    chunk: usize,
    min_par: usize,
    mut acc: A,
    init: impl Fn() -> L + Sync,
    run_range: impl Fn(&mut L, usize, usize) + Sync,
    merge: impl Fn(&mut A, L) + Sync,
) -> A
where
    A: Send,
{
    let pool = concorde_cpu::shared_pool();
    if len <= min_par || pool.threads() <= 1 {
        let mut local = init();
        run_range(&mut local, 0, len);
        merge(&mut acc, local);
        return acc;
    }
    let next = AtomicUsize::new(0);
    let acc = Mutex::new(acc);
    pool.run(&|_| {
        let mut local = init();
        loop {
            let lo = next.fetch_add(chunk, Ordering::Relaxed);
            if lo >= len {
                break;
            }
            run_range(&mut local, lo, (lo + chunk).min(len));
        }
        merge(&mut acc.lock().unwrap_or_else(|e| e.into_inner()), local);
    });
    acc.into_inner().unwrap_or_else(|e| e.into_inner())
}

fn mark_block_targets(sc: &mut Scratch, block_first_ops: &[u32], fn_start: usize, len: usize) {
    sc.is_head[0] = true;
    for &b in block_first_ops {
        let bi = b as usize;
        if bi >= fn_start && bi < fn_start + len {
            sc.is_head[bi - fn_start] = true;
            sc.is_target[bi - fn_start] = true;
        }
    }
}

/// Disjoint mutable op-buffer pointer for parallel `optimize_reachable` (each live function owns `ops[s..e]`).
#[derive(Clone, Copy)]
struct OpsPtr(*mut Op);
unsafe impl Send for OpsPtr {}
unsafe impl Sync for OpsPtr {}
impl OpsPtr {
    #[inline]
    fn p(self) -> *mut Op {
        self.0
    }
}

/// Disjoint mutable metadata pointers for parallel `optimize_and_prune_reachable` (each `r` in `todo` is unique).
#[derive(Clone, Copy)]
struct MetaPtr {
    words: *mut u32,
    pads: *mut bool,
    ms: *mut concorde_codegen::ir::MeasuredFn,
    ms_len: usize,
}
unsafe impl Send for MetaPtr {}
unsafe impl Sync for MetaPtr {}
impl MetaPtr {
    /// Writes `(new_words, new_pads)` for unique index `r`; returns `false` only if `ms` is non-empty and unaligned.
    #[inline]
    unsafe fn write(self, r: usize, first: u32, new_words: u32, new_pads: bool) -> bool {
        unsafe {
            if new_words != u32::MAX {
                *self.words.add(r) = new_words;
            }
            *self.pads.add(r) = new_pads;
            if self.ms_len == 0 {
                return true;
            }
            if r < self.ms_len {
                let mf = &mut *self.ms.add(r);
                if mf.first == first {
                    if new_words != u32::MAX {
                        mf.words = new_words;
                    }
                    mf.pads = new_pads;
                    return true;
                }
            }
            false
        }
    }
}

#[inline(always)]
fn target_block_of(op: &Op) -> Option<u32> {
    match op.code {
        OP_BR => Some(op.a),
        OP_JMPNZ | OP_JMPZ | OP_BR_OVF => Some(op.b),
        OP_JMP_EQ..=OP_JMP_SLE => Some(op.d),
        OP_CALL | OP_CALLIND | OP_CALLEXT if op.b & !LPAD_CATCH != 0 => Some((op.b & !LPAD_CATCH) - 1),
        _ => None,
    }
}

/// Fused single-pass pre-scan for `optimize_and_prune_reachable`: optionally strips `!may_unwind` landing pads,
/// collects distinct referenced block ids, sums `op_bound(op)`, and detects `OP_ADDOVF`/`OP_SUBOVF` (`sub=0`) candidates.
fn prepare_fn_ops(
    fops: &mut [Op],
    strip_pads: bool,
    of_id: &[u32],
    nf: usize,
    may_unwind: &[bool],
    out_blocks: &mut Vec<u32>,
) -> (bool, i64, bool) {
    out_blocks.clear();
    let mut still_has_pad = false;
    let mut old_b = 0i64;
    let mut has_ovf_cand = false;
    for op in fops.iter_mut() {
        if strip_pads && (op.b & !LPAD_CATCH) != 0 {
            match op.code {
                OP_CALL => {
                    let cr = of_id.get(op.a as usize).copied().unwrap_or(u32::MAX);
                    if cr != u32::MAX && (cr as usize) < nf && !may_unwind[cr as usize] {
                        op.b = 0;
                    } else {
                        still_has_pad = true;
                    }
                }
                OP_CALLIND | OP_CALLEXT => still_has_pad = true,
                _ => {}
            }
        }
        old_b += op_bound(op) as i64;
        if let Some(bid) = target_block_of(op) {
            out_blocks.push(bid);
        }
        if matches!(op.code, OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S)
            && (op.flags & 7) == 0
            && matches!(op.ty, TY_I32 | TY_I64)
        {
            has_ovf_cand = true;
        }
    }
    if out_blocks.len() > 1 {
        out_blocks.sort_unstable();
        out_blocks.dedup();
    }
    (still_has_pad, old_b, has_ovf_cand)
}

/// Summary returned by fused Pass A slot classification (`classify_slots_fused`).
struct PassAInfo {
    max_off: usize,
    has_copy: bool,
    has_const: bool,
    has_addi: bool,
    has_icmp: bool,
    has_ptridx: bool,
    has_call: bool,
    has_multi_bb: bool,
    can_be_frameless: bool,
}

/// Pass A slot classification: classifies clean scalar slots vs poisoned/aliased ranges and records exact `reads`/`writes`.
#[inline]
fn classify_slots(sc: &mut Scratch, ops: &[Op], max_off: usize, mark_heads: bool) {
    let ep = sc.epoch;
    let len = ops.len();
    for (i, op) in ops.iter().enumerate() {
        if mark_heads && i + 1 < len && ends_bb(op.code) {
            sc.is_head[i + 1] = true;
        }
        match op.code {
            OP_PROLOGUE | OP_NOP | OP_BR | OP_RET | OP_CALL | OP_CALLEXT | OP_TAILCALL | OP_TRAP => continue,
            OP_FRAMEADDR => {
                let lo = op.a as usize;
                sc.poison_range(lo, lo.saturating_add(32), max_off);
            }
            OP_COPYN => {
                let n = op.b.max(1) as usize;
                let (d, a) = (op.d as usize, op.a as usize);
                sc.poison_range(d, d.saturating_add(n), max_off);
                sc.poison_range(a, a.saturating_add(n), max_off);
            }
            _ => {}
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let off = slot_of(op, a.field) as usize;
            let sz = a.size as usize;
            if off >= max_off {
                continue;
            }
            if off.saturating_add(sz) > max_off || sz > 8 || !sz.is_power_of_two() {
                sc.poison_range(off, off.saturating_add(sz), max_off);
                continue;
            }
            sc.touch(off);
            let cur = sc.slots[off].sz;
            if cur == sz as u8 {
                // Exact same clean width as prior accesses.
            } else if cur == 0 && (off + 1..off + sz).all(|k| sc.slots[k].epoch != ep || sc.slots[k].sz == 0) {
                sc.slots[off].sz = sz as u8;
                sc.clean_heads.push(off as u32);
                let cont = SlotMeta { epoch: ep, sz: 0xFE, _pad: 0, reads: 0, writes: 0 };
                sc.slots[off + 1..off + sz].fill(cont);
            } else {
                sc.poison_range(off, off + sz, max_off);
            }
            if a.input {
                sc.slots[off].reads = sc.slots[off].reads.saturating_add(1);
            } else {
                sc.slots[off].writes = sc.slots[off].writes.saturating_add(1);
            }
        }
    }
}

/// Fused Pass A scan: discovers `max_off` (up to `MAX_SLOT_TABLE`), classifies clean vs poisoned scalar slots,
/// marks basic-block heads, and records `has_copy` / `has_icmp` / `has_ptridx` / `can_be_frameless` in one pass.
fn classify_slots_fused(sc: &mut Scratch, ops: &[Op]) -> PassAInfo {
    let ep = sc.epoch;
    let len = ops.len();
    let mut max_off = 0usize;
    let mut has_copy = false;
    let mut has_const = false;
    let mut has_addi = false;
    let mut has_icmp = false;
    let mut has_ptridx = false;
    let mut has_call = false;
    let mut has_multi_bb = false;
    let mut can_be_frameless = ops[0].code == OP_PROLOGUE && (ops[0].flags & 7) == 0;
    for (i, op) in ops.iter().enumerate() {
        if i > 1 && sc.is_head[i] {
            has_multi_bb = true;
        }
        if i + 1 < len && ends_bb(op.code) {
            sc.is_head[i + 1] = true;
        }
        if i > 0 {
            if matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) {
                has_call = true;
                can_be_frameless = false;
            } else if can_be_frameless
                && (!matches!(op.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR)
                    || matches!(
                        op.code,
                        OP_TAILCALL
                            | OP_TAILCALLIND
                            | OP_FRAMEADDR
                            | OP_COPYN
                            | OP_MEMCPY
                            | OP_TLSADDR
                            | OP_INSN
                            | OP_TRAP
                            | OP_PARAMSTK
                            | OP_ARGSTK
                            | OP_PARAMF
                            | OP_ARGF
                            | OP_RETVALF
                            | OP_VLD
                            | OP_VST
                            | OP_ZLD
                            | OP_ZST
                            | OP_ATOMIC_LOAD
                            | OP_ATOMIC_STORE
                            | OP_ATOMIC_XCHG
                            | OP_ATOMIC_CAS
                            | OP_FETCH_ADD..=OP_FETCH_NAND
                    ))
            {
                can_be_frameless = false;
            }
        }
        match op.code {
            OP_PROLOGUE | OP_NOP | OP_BR | OP_RET | OP_CALL | OP_CALLEXT | OP_TAILCALL | OP_TRAP => continue,
            OP_COPY => has_copy = true,
            OP_CONST if matches!(op.ty, TY_I8..=TY_I64 | TY_PTR) => has_const = true,
            OP_ADDI if matches!(op.ty, TY_I64 | TY_PTR) && op.d != op.a => has_addi = true,
            OP_ICMP_EQ..=OP_ICMP_SLE => has_icmp = true,
            OP_PTRIDX => has_ptridx = true,
            OP_FRAMEADDR => {
                let lo = op.a as usize;
                if lo < MAX_SLOT_TABLE {
                    let hi = lo.saturating_add(32).min(MAX_SLOT_TABLE);
                    sc.ensure_slot_cap(hi);
                    sc.poison_range(lo, hi, sc.slots.len());
                }
            }
            OP_COPYN => {
                let n = op.b.max(1) as usize;
                let (d, a) = (op.d as usize, op.a as usize);
                if d < MAX_SLOT_TABLE {
                    let hi = d.saturating_add(n).min(MAX_SLOT_TABLE);
                    sc.ensure_slot_cap(hi);
                    sc.poison_range(d, hi, sc.slots.len());
                }
                if a < MAX_SLOT_TABLE {
                    let hi = a.saturating_add(n).min(MAX_SLOT_TABLE);
                    sc.ensure_slot_cap(hi);
                    sc.poison_range(a, hi, sc.slots.len());
                }
            }
            _ => {}
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let off = slot_of(op, a.field) as usize;
            let sz = a.size as usize;
            if off >= MAX_SLOT_TABLE {
                continue;
            }
            let hi = off.saturating_add(sz).min(MAX_SLOT_TABLE);
            max_off = max_off.max(hi);
            sc.ensure_slot_cap(hi);
            if off.saturating_add(sz) > MAX_SLOT_TABLE || sz > 8 || !sz.is_power_of_two() {
                sc.poison_range(off, hi, sc.slots.len());
                continue;
            }
            sc.touch(off);
            let cur = sc.slots[off].sz;
            if cur == sz as u8 {
                // Exact same clean width as prior accesses.
            } else if cur == 0 && (off + 1..off + sz).all(|k| sc.slots[k].epoch != ep || sc.slots[k].sz == 0) {
                sc.slots[off].sz = sz as u8;
                sc.clean_heads.push(off as u32);
                let cont = SlotMeta { epoch: ep, sz: 0xFE, _pad: 0, reads: 0, writes: 0 };
                sc.slots[off + 1..off + sz].fill(cont);
            } else {
                sc.poison_range(off, off + sz, sc.slots.len());
            }
            if a.input {
                sc.slots[off].reads = sc.slots[off].reads.saturating_add(1);
            } else {
                sc.slots[off].writes = sc.slots[off].writes.saturating_add(1);
            }
        }
    }
    PassAInfo { max_off, has_copy, has_const, has_addi, has_icmp, has_ptridx, has_call, has_multi_bb, can_be_frameless }
}

#[cfg(test)]
fn collect_referenced_blocks(ops: &[Op], out: &mut Vec<u32>) {
    out.clear();
    for op in ops {
        if let Some(bid) = target_block_of(op) {
            out.push(bid);
        }
    }
    out.sort_unstable();
    out.dedup();
}

/// Strips `op.b = 0` on direct `OP_CALL` ops targeting provably `!may_unwind` callees; returns whether any pad remains.
fn strip_fn_pads(fops: &mut [Op], of_id: &[u32], nf: usize, may_unwind: &[bool]) -> bool {
    let mut still_has_pad = false;
    for op in fops.iter_mut() {
        if op.b & !LPAD_CATCH == 0 {
            continue;
        }
        match op.code {
            OP_CALL => {
                let cr = of_id.get(op.a as usize).copied().unwrap_or(u32::MAX);
                if cr != u32::MAX && (cr as usize) < nf && !may_unwind[cr as usize] {
                    op.b = 0;
                } else {
                    still_has_pad = true;
                }
            }
            OP_CALLIND | OP_CALLEXT => still_has_pad = true,
            _ => {}
        }
    }
    still_has_pad
}

/// Pure slice implementation of whole-program bottom-up `nounwind` LSDA pruning (unit-testable without `MetalContext`).
#[cfg(test)]
pub(crate) fn prune_nounwind_lsdas_slice(ops: &mut [Op], plan: &mut Funcs) -> usize {
    let n_ops = ops.len();
    let nf = plan.starts.len();
    if nf == 0 || !plan.live.iter().zip(&plan.pads).any(|(&l, &p)| l && p) {
        return 0;
    }
    let may_unwind = compute_may_unwind(ops, plan);
    let mut pruned = 0usize;
    for r in 0..nf {
        if !plan.live[r] || !plan.pads[r] {
            continue;
        }
        let (s, e) = (plan.starts[r] as usize, plan.end(r, n_ops) as usize);
        if !strip_fn_pads(&mut ops[s..e], &plan.of_id, nf, &may_unwind) {
            plan.pads[r] = false;
            pruned += 1;
        }
    }
    pruned
}

/// Computes bottom-up `may_unwind[0..nf]` over reachable live functions in parallel (Phase 1 parallel op scan across
/// `shared_pool()`, Phase 2 linear CSR reverse-call-graph worklist).
fn compute_may_unwind(ops: &[Op], plan: &Funcs) -> Vec<bool> {
    let n_ops = ops.len();
    let nf = plan.starts.len();
    let live_rs: Vec<usize> = (0..nf).filter(|&r| plan.live[r]).collect();
    let scan_slice = |slice: &[usize], intr: &mut Vec<usize>, edges: &mut Vec<(u32, u32)>| {
        let mut fn_callees: Vec<u32> = Vec::new();
        for &r in slice {
            let s = plan.starts[r] as usize;
            let e = plan.end(r, n_ops) as usize;
            fn_callees.clear();
            let mut intrinsic = false;
            for op in &ops[s..e] {
                match op.code {
                    OP_CALLIND | OP_TAILCALLIND | OP_CALLEXT | OP_INSN => {
                        intrinsic = true;
                        break;
                    }
                    OP_CALL | OP_TAILCALL => {
                        let cr = plan.of_id.get(op.a as usize).copied().unwrap_or(u32::MAX);
                        if cr == u32::MAX || (cr as usize) >= nf || !plan.live[cr as usize] {
                            intrinsic = true;
                            break;
                        }
                        if (cr as usize) != r {
                            fn_callees.push(cr);
                        }
                    }
                    _ => {}
                }
            }
            if intrinsic {
                intr.push(r);
            } else if !fn_callees.is_empty() {
                if fn_callees.len() > 1 {
                    fn_callees.sort_unstable();
                    fn_callees.dedup();
                }
                for &cr in &fn_callees {
                    edges.push((cr, r as u32));
                }
            }
        }
    };

    let (intr, edge_chunks) = par_chunks(
        live_rs.len(),
        128,
        256,
        (Vec::<usize>::new(), Vec::<Vec<(u32, u32)>>::new()),
        || (Vec::new(), Vec::new()),
        |l, lo, hi| scan_slice(&live_rs[lo..hi], &mut l.0, &mut l.1),
        |g, (intr, edges)| {
            g.0.extend(intr);
            if !edges.is_empty() {
                g.1.push(edges);
            }
        },
    );

    let mut may_unwind = vec![false; nf];
    let mut worklist = Vec::with_capacity(intr.len());
    for r in intr {
        if !may_unwind[r] {
            may_unwind[r] = true;
            worklist.push(r);
        }
    }
    let total_edges: usize = edge_chunks.iter().map(Vec::len).sum();
    if total_edges == 0 || worklist.is_empty() {
        return may_unwind;
    }
    let mut rev_off = vec![0u32; nf + 1];
    for chunk in &edge_chunks {
        for &(callee, _) in chunk {
            rev_off[callee as usize + 1] += 1;
        }
    }
    for i in 0..nf {
        rev_off[i + 1] += rev_off[i];
    }
    let mut cur = rev_off[..nf].to_vec();
    let mut rev_callers = vec![0u32; total_edges];
    for chunk in &edge_chunks {
        for &(callee, caller) in chunk {
            let idx = cur[callee as usize] as usize;
            rev_callers[idx] = caller;
            cur[callee as usize] += 1;
        }
    }
    while let Some(u) = worklist.pop() {
        let lo = rev_off[u] as usize;
        let hi = rev_off[u + 1] as usize;
        for &caller in &rev_callers[lo..hi] {
            let c = caller as usize;
            if !may_unwind[c] {
                may_unwind[c] = true;
                worklist.push(c);
            }
        }
    }
    may_unwind
}

/// Fused parallel post-reachability pass (`worklist/names.rs`):
/// 1. When `do_prune_lsda`, computes `may_unwind` bottom-up in parallel (`compute_may_unwind`).
/// 2. In ONE parallel L1-hot pass over reachable live functions needing LSDA stripping and/or deferred peephole:
///    - strips `op.b = 0` on direct `OP_CALL` ops targeting provably `!may_unwind` callees,
///    - runs peephole Passes A–G (`optimize_ops`) on functions marked `OP_PROLOGUE.d == 1` with trailing `OP_NOP` padding,
///    - recomputes `(words, pads)` in-place via `concorde_codegen::unwind::measure_fn_words_and_pads` and updates
///      `plan.words[r]`, `plan.pads[r]`, `m.measured`, and `m.bound_words` without `ms.forget`.
pub fn optimize_and_prune_reachable(
    m: &mut ModuleBuf,
    plan: &mut Funcs,
    do_prune_lsda: bool,
    do_peephole: bool,
    unlimited: bool,
    is_x86: bool,
) {
    let n_ops = m.n_ops;
    let n_blocks = m.n_blocks;
    let nf = plan.starts.len();
    if nf == 0 || (!do_prune_lsda && !do_peephole) {
        return;
    }

    let may_unwind: Vec<bool> =
        if do_prune_lsda && plan.live.iter().zip(&plan.pads).any(|(&l, &p)| l && p) {
            compute_may_unwind(&m.ops.as_slice()[..n_ops], plan)
        } else {
            Vec::new()
        };
    let has_may_unwind = !may_unwind.is_empty();

    let mut todo: Vec<(usize, bool, bool)> = {
        let ops = &m.ops.as_slice()[..n_ops];
        (0..nf)
            .filter_map(|r| {
                if !plan.live[r] {
                    return None;
                }
                let s = plan.starts[r] as usize;
                let e = plan.end(r, n_ops) as usize;
                let strip_pads = has_may_unwind && plan.pads[r];
                let run_peep = do_peephole && s < e && ops[s].code == OP_PROLOGUE && ops[s].d != 0;
                (strip_pads || run_peep).then_some((r, strip_pads, run_peep))
            })
            .collect()
    };
    if todo.is_empty() {
        return;
    }
    // Partition heavy functions (`>= 256` ops) to the front in O(N) and sort only the heavy prefix for LPT tail
    // balance, avoiding an O(N log N) sort over hundreds of thousands of tiny functions.
    let mut heavy_end = 0usize;
    for i in 0..todo.len() {
        let r = todo[i].0;
        if plan.end(r, n_ops) - plan.starts[r] >= 256 {
            todo.swap(heavy_end, i);
            heavy_end += 1;
        }
    }
    todo[..heavy_end].sort_unstable_by(|a, b| {
        let la = plan.end(a.0, n_ops) - plan.starts[a.0];
        let lb = plan.end(b.0, n_ops) - plan.starts[b.0];
        lb.cmp(&la)
    });

    let ops_ptr = OpsPtr(m.ops.as_mut_slice().as_mut_ptr());
    let (ms_ptr, ms_len) = match m.measured.as_mut() {
        Some(ms) => (ms.funcs.as_mut_ptr(), ms.funcs.len()),
        None => (std::ptr::null_mut(), 0),
    };
    let meta_ptr = MetaPtr {
        words: plan.words.as_mut_ptr(),
        pads: plan.pads.as_mut_ptr(),
        ms: ms_ptr,
        ms_len,
    };
    let bfo: &[u32] = &m.block_first_op.as_slice()[..n_blocks];
    let starts: &[u32] = &plan.starts;
    let of_id: &[u32] = &plan.of_id;
    let may_unwind_ref: &[bool] = &may_unwind;
    let end_of = |r: usize| starts.get(r + 1).copied().unwrap_or(n_ops as u32) as usize;

    let run_range = |sc: &mut Scratch,
                     lo: usize,
                     hi: usize,
                     delta: &mut i64,
                     b_updates: &mut Vec<(u32, u32)>,
                     ms_fallback: &mut Vec<(usize, u32, bool)>| {
        for &(r, strip_pads, run_peep) in &todo[lo..hi] {
            let s = starts[r] as usize;
            let e = end_of(r);
            // SAFETY: live functions' `[s, e)` ranges in `plan.starts` are strictly sorted and non-overlapping,
            // and every `r` in `todo` is unique so `meta_ptr.write(r, ...)` writes disjoint elements.
            let fops = unsafe { std::slice::from_raw_parts_mut(ops_ptr.p().add(s), e - s) };
            if !run_peep {
                if strip_pads && !strip_fn_pads(fops, of_id, nf, may_unwind_ref) {
                    if !unsafe { meta_ptr.write(r, s as u32, u32::MAX, false) } {
                        ms_fallback.push((r, u32::MAX, false));
                    }
                }
                continue;
            }
            let compact_cfg = match fops[0].d {
                2 => Some((0u32, 16u32)),
                tag if tag & COMPACT_FAR_BIT != 0 => Some((tag & 0xFFFF, 1u32 << ((tag >> 24) & 7))),
                _ => None,
            };
            fops[0].d = 0;
            if fops.len() <= 2 {
                if strip_pads && !strip_fn_pads(fops, of_id, nf, may_unwind_ref) {
                    if !unsafe { meta_ptr.write(r, s as u32, u32::MAX, false) } {
                        ms_fallback.push((r, u32::MAX, false));
                    }
                }
                continue;
            }
            let (_still_has_pad, old_b, has_ovf_cand) =
                prepare_fn_ops(fops, strip_pads, of_id, nf, may_unwind_ref, &mut sc.fn_blocks);
            sc.fn_block_ops.clear();
            for &bid in &sc.fn_blocks {
                sc.fn_block_ops.push(bfo.get(bid as usize).copied().unwrap_or(u32::MAX));
            }
            let mut fn_block_ops = std::mem::take(&mut sc.fn_block_ops);
            let new_len = optimize_ops_inner(
                sc,
                fops,
                &mut fn_block_ops,
                s,
                unlimited,
                true,
                is_x86,
                compact_cfg,
                Some(has_ovf_cand),
            );
            if new_len < fops.len() {
                fops[new_len..].fill(NOP);
                for (&bid, &new_op) in sc.fn_blocks.iter().zip(&fn_block_ops) {
                    if let Some(&old_op) = bfo.get(bid as usize)
                        && new_op != old_op
                    {
                        b_updates.push((bid, new_op));
                    }
                }
            }
            let (new_words, new_pads) = concorde_codegen::unwind::measure_fn_words_and_pads(&fops[..new_len]);
            *delta += new_words as i64 - old_b;
            sc.fn_block_ops = fn_block_ops;
            if !unsafe { meta_ptr.write(r, s as u32, new_words, new_pads) } {
                ms_fallback.push((r, new_words, new_pads));
            }
        }
    };

    thread_local! {
        static PEEP_SCRATCH: std::cell::RefCell<Scratch> = std::cell::RefCell::new(Scratch::default());
    }
    let (total_delta, all_updates, all_ms_fallback) = {
        let pool = concorde_cpu::shared_pool();
        if todo.len() <= 16 || pool.threads() <= 1 {
            let (mut d, mut u, mut mu) = (0i64, Vec::new(), Vec::new());
            PEEP_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                run_range(&mut sc, 0, todo.len(), &mut d, &mut u, &mut mu);
            });
            (d, if u.is_empty() { vec![] } else { vec![u] }, if mu.is_empty() { vec![] } else { vec![mu] })
        } else {
            // Tapered LPT: claim the top 128 heaviest functions 1-by-1 so all P-cores share the largest functions
            // simultaneously instead of one worker getting `todo[0..64]`, then batch the smaller tail in chunks of 64.
            const HEAD_SINGLE: usize = 128;
            const TAIL_CHUNK: usize = 64;
            let head_end = HEAD_SINGLE.min(todo.len());
            let next_head = AtomicUsize::new(0);
            let next_tail = AtomicUsize::new(head_end);
            let acc = Mutex::new((0i64, Vec::<Vec<(u32, u32)>>::new(), Vec::<Vec<(usize, u32, bool)>>::new()));
            pool.run(&|_| {
                let (mut d, mut u, mut mu) = (0i64, Vec::new(), Vec::new());
                PEEP_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    loop {
                        let i = next_head.fetch_add(1, Ordering::Relaxed);
                        if i >= head_end {
                            break;
                        }
                        run_range(&mut sc, i, i + 1, &mut d, &mut u, &mut mu);
                    }
                    loop {
                        let lo = next_tail.fetch_add(TAIL_CHUNK, Ordering::Relaxed);
                        if lo >= todo.len() {
                            break;
                        }
                        run_range(&mut sc, lo, (lo + TAIL_CHUNK).min(todo.len()), &mut d, &mut u, &mut mu);
                    }
                });
                let mut g = acc.lock().unwrap_or_else(|e| e.into_inner());
                g.0 += d;
                if !u.is_empty() {
                    g.1.push(u);
                }
                if !mu.is_empty() {
                    g.2.push(mu);
                }
            });
            acc.into_inner().unwrap_or_else(|e| e.into_inner())
        }
    };

    let bfo_mut = m.block_first_op.as_mut_slice();
    for chunk in all_updates {
        for (bid, new_op) in chunk {
            bfo_mut[bid as usize] = new_op;
        }
    }
    if !all_ms_fallback.is_empty()
        && let Some(ms) = m.measured.as_mut()
    {
        for chunk in &all_ms_fallback {
            for &(r, new_words, new_pads) in chunk {
                let first = plan.starts[r];
                let i = ms.funcs.partition_point(|f| f.first < first);
                if let Some(mf) = ms.funcs.get_mut(i).filter(|f| f.first == first) {
                    if new_words != u32::MAX {
                        mf.words = new_words;
                    }
                    mf.pads = new_pads;
                }
            }
        }
    }
    m.bound_words = m.bound_words.wrapping_add_signed(total_delta);
}

/// Compacts clean non-aliased scalar slots (`1, 2, 4, 8` B) on oversized (`>= 4 KiB`) frames via exact CFG cross-BB
/// bitset liveness + intra-BB linear scan. Keeps `Base::Fr` `OP_FRAMEADDR`/`OP_COPYN`/poisoned ranges pinned at their
/// original offsets, and when `far_base > 0` slides the contiguous `Base::Far` block `[far_base, orig_frame)` down
/// onto the compacted scalar top (updating `OP_FRAMEADDR.a >= far_base`).
/// Re-runs Pass A slot classification + `reads`/`writes` when the frame shrinks and returns the updated `max_off`.
fn compact_clean_scalar_slots(
    sc: &mut Scratch,
    ops: &mut [Op],
    new_len: usize,
    block_first_ops: &[u32],
    fn_start: usize,
    max_off: usize,
    is_x86: bool,
    far_base: u32,
    far_align: u32,
) -> usize {
    let orig_frame = ops[0].a as usize;
    let out_args = crate::fx::out_args_for(is_x86) as usize;
    let has_far = far_base > 0;
    let scalar_lim = if has_far { far_base as usize } else { orig_frame };
    if orig_frame <= out_args
        || orig_frame > MAX_SLOT_TABLE
        || scalar_lim <= out_args
        || (has_far && scalar_lim >= orig_frame)
        || ops[1..new_len].iter().any(|o| o.code == OP_INSN)
    {
        return max_off;
    }

    // 1. Partition `ops[1..new_len]` into basic blocks and build exact CFG successors (including landing pads).
    let mut bb_starts: Vec<usize> = Vec::with_capacity(64);
    let mut bb_of = vec![0u32; new_len];
    for i in 1..new_len {
        if i == 1 || sc.is_head[i] {
            bb_starts.push(i);
        }
        bb_of[i] = (bb_starts.len() - 1) as u32;
    }
    let n_bb = bb_starts.len();
    if n_bb == 0 {
        return max_off;
    }
    let resolve_blk = |bid: u32| -> Option<Option<u32>> {
        let raw = if !sc.fn_blocks.is_empty() {
            sc.fn_blocks.binary_search(&bid).ok().map(|idx| block_first_ops[idx])
        } else {
            block_first_ops.get(bid as usize).copied()
        }?;
        let r = raw as usize;
        if r < fn_start || r > fn_start + new_len {
            return None;
        }
        let rel = r - fn_start;
        if rel == new_len {
            Some(None)
        } else if rel >= 1 {
            Some(Some(bb_of[rel]))
        } else {
            None
        }
    };
    let mut succs: Vec<Vec<u32>> = vec![Vec::new(); n_bb];
    for b in 0..n_bb {
        let hi = bb_starts.get(b + 1).copied().unwrap_or(new_len);
        let last = ops[hi - 1];
        if !matches!(last.code, OP_BR | OP_RET | OP_RETI | OP_TRAP | OP_TAILCALL | OP_TAILCALLIND) && b + 1 < n_bb {
            succs[b].push((b + 1) as u32);
        }
        if let Some(bid) = target_block_of(&last) {
            let Some(res) = resolve_blk(bid) else {
                return max_off;
            };
            if let Some(tb) = res
                && !succs[b].contains(&tb)
            {
                succs[b].push(tb);
            }
        }
    }

    // 2. Build original aliased/poisoned byte occupancy in `[0, scalar_lim)` (`[0, out_args)`, `Base::Fr` `OP_FRAMEADDR`,
    //    `OP_COPYN`, poisoned), then rigidly compact maximal pinned clusters down toward `out_args` by exact multiples
    //    of 16 bytes (preserving all internal offsets, alignments <= 16, and direct reach).
    let n_byte_words = scalar_lim.div_ceil(64);
    let mut orig_pinned = vec![0u64; n_byte_words];
    let set_range = |bits: &mut [u64], lo: usize, hi: usize| {
        for k in lo..hi {
            bits[k >> 6] |= 1u64 << (k & 63);
        }
    };
    let is_set = |bits: &[u64], lo: usize, hi: usize| -> bool {
        (lo..hi).any(|k| (bits[k >> 6] & (1u64 << (k & 63))) != 0)
    };
    set_range(&mut orig_pinned, 0, out_args);
    let ep = sc.epoch;
    for k in out_args..max_off.min(scalar_lim) {
        let sm = sc.slots[k];
        if sm.epoch == ep && sm.sz == 0xFF {
            orig_pinned[k >> 6] |= 1u64 << (k & 63);
        }
    }
    for op in &ops[1..new_len] {
        match op.code {
            OP_FRAMEADDR => {
                let lo = op.a as usize;
                if has_far && lo >= scalar_lim {
                    if lo > orig_frame {
                        return max_off;
                    }
                } else {
                    if lo < out_args || lo >= scalar_lim {
                        return max_off;
                    }
                    let hi = lo.saturating_add(32).min(scalar_lim);
                    set_range(&mut orig_pinned, lo, hi);
                }
            }
            OP_COPYN => {
                let n = op.b.max(1) as usize;
                for base in [op.d as usize, op.a as usize] {
                    let hi = base.saturating_add(n);
                    if base < out_args || hi > scalar_lim {
                        return max_off;
                    }
                    set_range(&mut orig_pinned, base, hi);
                }
            }
            _ => {}
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let off = slot_of(op, a.field) as usize;
            let sz = a.size as usize;
            let hi = off.saturating_add(sz);
            if off < out_args || hi > scalar_lim {
                return max_off;
            }
            if sc.clean_size(off as u32, max_off) != sz as u8 {
                set_range(&mut orig_pinned, off, hi);
            }
        }
    }
    // Extract maximal contiguous pinned clusters `(orig_lo, orig_hi, delta)` in `[out_args, scalar_lim)` and pack them
    // rigidly toward `out_args` preserving `mod 16` phase (`delta % 16 == 0`).
    let mut clusters: Vec<(usize, usize, u32)> = Vec::new();
    let mut pinned = vec![0u64; n_byte_words];
    set_range(&mut pinned, 0, out_args);
    let mut cursor = out_args;
    let mut k = out_args;
    while k < scalar_lim {
        if (orig_pinned[k >> 6] & (1u64 << (k & 63))) == 0 {
            if orig_pinned[k >> 6] == 0 {
                k = ((k >> 6) + 1) << 6;
            } else {
                k += 1;
            }
            continue;
        }
        let lo = k;
        while k < scalar_lim && (orig_pinned[k >> 6] & (1u64 << (k & 63))) != 0 {
            k += 1;
        }
        let hi = k;
        let phase = lo & 15;
        let base16 = cursor & !15;
        let target = if (cursor & 15) <= phase { base16 + phase } else { base16 + 16 + phase };
        let (new_lo, delta) = if target < lo { (target, (lo - target) as u32) } else { (lo, 0u32) };
        let new_hi = new_lo + (hi - lo);
        set_range(&mut pinned, new_lo, new_hi);
        clusters.push((lo, hi, delta));
        cursor = new_hi;
    }
    let max_pinned = cursor.max(out_args);

    // 3. Collect live clean scalar slots and classify intra-BB-local vs cross-BB.
    struct SlotInfo {
        orig_off: u32,
        sz: u8,
        first_bb: u32,
        multi_bb: bool,
        first_op: u32,
        last_op: u32,
        read_before_write: bool,
        has_write: bool,
        cross_id: u32,
        new_off: u32,
    }
    let mut slot_id = vec![u32::MAX; max_off];
    let mut slots: Vec<SlotInfo> = Vec::with_capacity(256);
    for i in 1..new_len {
        let b = bb_of[i];
        let (acc, n) = op_accesses(&ops[i]);
        // Inspect inputs before outputs so read-modify-write ops record `read_before_write = true`.
        for want_input in [true, false] {
            for a in &acc[..n] {
                if a.input != want_input {
                    continue;
                }
                let off = slot_of(&ops[i], a.field) as usize;
                let sz = a.size as usize;
                if off < out_args || off >= max_off || sc.clean_size(off as u32, max_off) != sz as u8 {
                    continue;
                }
                if is_set(&orig_pinned, off, off + sz) {
                    continue;
                }
                let id = if slot_id[off] != u32::MAX {
                    slot_id[off] as usize
                } else {
                    let nid = slots.len();
                    slot_id[off] = nid as u32;
                    slots.push(SlotInfo {
                        orig_off: off as u32,
                        sz: sz as u8,
                        first_bb: b,
                        multi_bb: false,
                        first_op: i as u32,
                        last_op: i as u32,
                        read_before_write: a.input,
                        has_write: !a.input,
                        cross_id: u32::MAX,
                        new_off: u32::MAX,
                    });
                    nid
                };
                let s = &mut slots[id];
                if b != s.first_bb {
                    s.multi_bb = true;
                }
                s.last_op = i as u32;
                if !a.input {
                    s.has_write = true;
                }
            }
        }
    }

    let mut cross_slots: Vec<usize> = Vec::new();
    let mut local_by_bb: Vec<Vec<usize>> = Vec::new();
    for (id, s) in slots.iter_mut().enumerate() {
        if !s.multi_bb && !s.read_before_write && s.has_write {
            if local_by_bb.is_empty() {
                local_by_bb.resize_with(n_bb, Vec::new);
            }
            local_by_bb[s.first_bb as usize].push(id);
        } else {
            s.cross_id = cross_slots.len() as u32;
            cross_slots.push(id);
        }
    }

    // 4. Exact backward CFG bitset liveness on cross-BB slots only.
    let n_cross = cross_slots.len();
    let cw = n_cross.div_ceil(64);
    let mut bb_live = vec![0u64; n_bb * cw];
    if n_cross > 0 {
        let mut use_s = vec![0u64; n_bb * cw];
        let mut def_s = vec![0u64; n_bb * cw];
        let mut touch_s = vec![0u64; n_bb * cw];
        for b in 0..n_bb {
            let lo = bb_starts[b];
            let hi = bb_starts.get(b + 1).copied().unwrap_or(new_len);
            let base = b * cw;
            for i in lo..hi {
                let (acc, n) = op_accesses(&ops[i]);
                for want_input in [true, false] {
                    for a in &acc[..n] {
                        if a.input != want_input {
                            continue;
                        }
                        let off = slot_of(&ops[i], a.field) as usize;
                        if off >= max_off || slot_id[off] == u32::MAX {
                            continue;
                        }
                        let cid = slots[slot_id[off] as usize].cross_id;
                        if cid == u32::MAX {
                            continue;
                        }
                        let (w, bit) = ((cid as usize) >> 6, 1u64 << (cid & 63));
                        touch_s[base + w] |= bit;
                        if a.input {
                            if (def_s[base + w] & bit) == 0 {
                                use_s[base + w] |= bit;
                            }
                        } else if (use_s[base + w] & bit) == 0 {
                            def_s[base + w] |= bit;
                        }
                    }
                }
            }
        }
        let mut live_in = vec![0u64; n_bb * cw];
        let mut live_out = vec![0u64; n_bb * cw];
        let mut changed = true;
        while changed {
            changed = false;
            for b in (0..n_bb).rev() {
                let base = b * cw;
                for &sb in &succs[b] {
                    let sbase = sb as usize * cw;
                    for w in 0..cw {
                        live_out[base + w] |= live_in[sbase + w];
                    }
                }
                for w in 0..cw {
                    let nin = use_s[base + w] | (live_out[base + w] & !def_s[base + w]);
                    if nin != live_in[base + w] {
                        live_in[base + w] = nin;
                        changed = true;
                    }
                }
            }
        }
        for i in 0..bb_live.len() {
            bb_live[i] = live_in[i] | live_out[i] | touch_s[i];
        }
    }

    let sz_mask = |sz: usize| if sz == 8 { 0xFFu64 } else { (1u64 << sz) - 1 };
    let find_free = |occ: &[u64], sz: usize| -> Option<usize> {
        let lim = scalar_lim.min(reach(sz as u32) as usize);
        let mask = sz_mask(sz);
        let mut off = out_args.next_multiple_of(sz);
        while off + sz <= lim {
            let w = occ[off >> 6];
            if w == u64::MAX {
                off = (((off >> 6) + 1) << 6).next_multiple_of(sz);
                continue;
            }
            if (w & (mask << (off & 63))) == 0 {
                return Some(off);
            }
            off += sz;
        }
        None
    };

    // 5. Assign cross-BB slots (size descending, then original offset) using per-BB interference bitsets.
    let mut highest_byte = max_pinned;
    if n_cross > 0 {
        let bw = n_bb.div_ceil(64);
        let mut cross_bb_bits = vec![0u64; n_cross * bw];
        for b in 0..n_bb {
            let base = b * cw;
            for w in 0..cw {
                let mut v = bb_live[base + w];
                while v != 0 {
                    let tz = v.trailing_zeros() as usize;
                    let cid = (w << 6) + tz;
                    cross_bb_bits[cid * bw + (b >> 6)] |= 1u64 << (b & 63);
                    v &= v - 1;
                }
            }
        }
        let mut bb_span: Vec<(usize, usize)> = vec![(bw, 0); n_cross];
        for cid in 0..n_cross {
            let bits = &cross_bb_bits[cid * bw..(cid + 1) * bw];
            let mut lo = bw;
            let mut hi = 0;
            for (w, &v) in bits.iter().enumerate() {
                if v != 0 {
                    if lo == bw {
                        lo = w;
                    }
                    hi = w;
                }
            }
            bb_span[cid] = (lo, hi);
        }
        let mut order: Vec<usize> = (0..n_cross).collect();
        order.sort_unstable_by(|&a, &b| {
            let (sa, sb) = (&slots[cross_slots[a]], &slots[cross_slots[b]]);
            sb.sz.cmp(&sa.sz).then_with(|| sa.orig_off.cmp(&sb.orig_off))
        });
        // `(pcid, word_idx, shifted_mask, first_bb_word, last_bb_word)` — skip any `pcid` whose bits are already
        // set in `occ` (`(occ[w] & m) == m`) without touching `cross_bb_bits[pcid]`, and only intersect non-zero spans.
        let mut placed: Vec<(usize, usize, u64, usize, usize)> = Vec::with_capacity(n_cross);
        let mut occ = vec![0u64; n_byte_words];
        for &cid in &order {
            let occ_words = highest_byte.div_ceil(64).min(n_byte_words);
            occ[..occ_words].copy_from_slice(&pinned[..occ_words]);
            let (a_lo, a_hi) = bb_span[cid];
            if a_lo <= a_hi {
                let a_bits = &cross_bb_bits[cid * bw..(cid + 1) * bw];
                for &(pcid, pw, pm, b_lo, b_hi) in &placed {
                    if (occ[pw] & pm) == pm || a_hi < b_lo || b_hi < a_lo {
                        continue;
                    }
                    let lo = a_lo.max(b_lo);
                    let hi = a_hi.min(b_hi);
                    let b_bits = &cross_bb_bits[pcid * bw..(pcid + 1) * bw];
                    if (lo..=hi).any(|w| (a_bits[w] & b_bits[w]) != 0) {
                        occ[pw] |= pm;
                    }
                }
            }
            let sz = slots[cross_slots[cid]].sz as usize;
            let Some(off) = find_free(&occ, sz) else {
                return max_off;
            };
            slots[cross_slots[cid]].new_off = off as u32;
            let new_hi = off + sz;
            if new_hi > highest_byte {
                let old_w = highest_byte.div_ceil(64).min(n_byte_words);
                let new_w = new_hi.div_ceil(64).min(n_byte_words);
                if new_w > old_w {
                    occ[old_w..new_w].copy_from_slice(&pinned[old_w..new_w]);
                }
                highest_byte = new_hi;
            }
            placed.push((cid, off >> 6, sz_mask(sz) << (off & 63), a_lo, a_hi));
        }
    }

    // 6. Assign intra-BB local slots independently per BB via linear scan (incremental `occ` bitset updates).
    if !local_by_bb.is_empty() {
        let mut occ = vec![0u64; n_byte_words];
        let mut active: Vec<(u32, usize, u64)> = Vec::new();
        for (b, locals) in local_by_bb.iter_mut().enumerate() {
            if locals.is_empty() {
                continue;
            }
            occ.copy_from_slice(&pinned);
            if n_cross > 0 {
                let base = b * cw;
                for w in 0..cw {
                    let mut v = bb_live[base + w];
                    while v != 0 {
                        let tz = v.trailing_zeros() as usize;
                        let s = &slots[cross_slots[(w << 6) + tz]];
                        let o = s.new_off as usize;
                        occ[o >> 6] |= sz_mask(s.sz as usize) << (o & 63);
                        v &= v - 1;
                    }
                }
            }
            locals.sort_unstable_by(|&a, &b| {
                let (sa, sb) = (&slots[a], &slots[b]);
                sa.first_op.cmp(&sb.first_op).then_with(|| sb.sz.cmp(&sa.sz)).then_with(|| sa.orig_off.cmp(&sb.orig_off))
            });
            active.clear();
            for &id in locals.iter() {
                let (first_op, last_op, sz) = (slots[id].first_op, slots[id].last_op, slots[id].sz as usize);
                active.retain(|&(end, aw, am)| {
                    if end >= first_op {
                        true
                    } else {
                        occ[aw] &= !am;
                        false
                    }
                });
                let Some(off) = find_free(&occ, sz) else {
                    return max_off;
                };
                slots[id].new_off = off as u32;
                highest_byte = highest_byte.max(off + sz);
                let mask = sz_mask(sz) << (off & 63);
                occ[off >> 6] |= mask;
                active.push((last_op, off >> 6, mask));
            }
        }
    }

    let compacted_end = highest_byte.max(out_args);
    let (new_frame, far_delta) = if has_far {
        let new_far_base = compacted_end.next_multiple_of((far_align as usize).max(16));
        let far_len = orig_frame - scalar_lim;
        let nf = (new_far_base + far_len).next_multiple_of(16);
        if new_far_base > scalar_lim || nf >= orig_frame {
            return max_off;
        }
        (nf, (scalar_lim - new_far_base) as u32)
    } else {
        let nf = compacted_end.next_multiple_of(16);
        if nf >= orig_frame {
            return max_off;
        }
        (nf, 0u32)
    };

    // 7. Apply clean scalar remap, rigid pinned-cluster shifts, `Base::Far` slide, and shrink `OP_PROLOGUE`.
    let cluster_delta = |off: usize| -> u32 {
        let i = clusters.partition_point(|&(lo, _, _)| lo <= off);
        if i > 0 {
            let (lo, hi, delta) = clusters[i - 1];
            if off >= lo && off < hi {
                return delta;
            }
        }
        0
    };
    let mut slot_remap = vec![u32::MAX; max_off];
    for s in &slots {
        if s.new_off != u32::MAX {
            slot_remap[s.orig_off as usize] = s.new_off;
        }
    }
    for op in &mut ops[1..new_len] {
        match op.code {
            OP_FRAMEADDR => {
                let lo = op.a as usize;
                if has_far && lo >= scalar_lim {
                    op.a -= far_delta;
                } else {
                    op.a -= cluster_delta(lo);
                }
            }
            OP_COPYN => {
                op.d -= cluster_delta(op.d as usize);
                op.a -= cluster_delta(op.a as usize);
            }
            _ => {}
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let old = slot_of(op, a.field) as usize;
            if old < max_off && slot_remap[old] != u32::MAX {
                *slot_mut(op, a.field) = slot_remap[old];
            } else {
                let d = cluster_delta(old);
                if d != 0 {
                    *slot_mut(op, a.field) -= d;
                }
            }
        }
    }
    ops[0].a = new_frame as u32;
    ops[0].b = 0;
    ops[0].flags = if (new_frame as u64) >= concorde_codegen::builder::PROBE_MIN { 1 } else { 0 };

    // 8. Refresh Pass A slot classification + exact `reads`/`writes` on the compacted frame for Passes D2–G.
    let mut new_max_off = 0usize;
    for op in &ops[1..new_len] {
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let off = slot_of(op, a.field) as usize;
            if off < MAX_SLOT_TABLE {
                new_max_off = new_max_off.max(off.saturating_add(a.size as usize).min(MAX_SLOT_TABLE));
            }
        }
    }
    if new_max_off == 0 {
        return 0;
    }
    sc.reset_epoch(new_max_off);
    classify_slots(sc, &ops[1..new_len], new_max_off, false);
    new_max_off
}

/// Pure slice implementation of Passes A–G (unit-testable without `MetalContext`); returns compacted `new_len`.
#[cfg(test)]
pub(crate) fn optimize_ops(
    sc: &mut Scratch,
    ops: &mut [Op],
    block_first_ops: &mut [u32],
    fn_start: usize,
    unlimited: bool,
    after_b_finish: bool,
    is_x86: bool,
    compact_cfg: Option<(u32, u32)>,
) -> usize {
    optimize_ops_inner(sc, ops, block_first_ops, fn_start, unlimited, after_b_finish, is_x86, compact_cfg, None)
}

#[allow(clippy::too_many_arguments)]
fn optimize_ops_inner(
    sc: &mut Scratch,
    ops: &mut [Op],
    block_first_ops: &mut [u32],
    fn_start: usize,
    unlimited: bool,
    after_b_finish: bool,
    is_x86: bool,
    compact_cfg: Option<(u32, u32)>,
    known_ovf_cand: Option<bool>,
) -> usize {
    let len = ops.len();
    if len <= 2 || (!unlimited && len > NORMAL_MAX_OPS) {
        return len;
    }

    // --- Pass A: Mark BB targets, optional Pass A0 ovf fusion, fused slot classification & ceiling discovery ---
    let has_ovf_cand = known_ovf_cand.unwrap_or_else(|| {
        ops.iter().any(|op| {
            matches!(op.code, OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S)
                && (op.flags & 7) == 0
                && matches!(op.ty, TY_I32 | TY_I64)
        })
    });
    let init_cap = (ops[0].a as usize).clamp(256, MAX_SLOT_TABLE);
    sc.begin_fn(init_cap, len);
    mark_block_targets(sc, block_first_ops, fn_start, len);
    // Pass A0: fuse checked `OP_ADDOVF/SUBOVF(sub=0)` + `OP_JMPNZ` -> scalar-dest `sub=2` + `OP_BR_OVF` before Pass A.
    let fused_ovf = has_ovf_cand && fuse_ovf_jmp(sc, ops, MAX_SLOT_TABLE);
    let pa = classify_slots_fused(sc, ops);
    let mut max_off = pa.max_off;
    if max_off == 0 {
        return len;
    }
    let mut has_copy = pa.has_copy;
    let has_icmp = pa.has_icmp;
    let has_ptridx = pa.has_ptridx;
    // Pre-copy-prop destination coalescing so loop updates (`tmp = addi i, 1; i = copy tmp; cmp i, n`) coalesce
    // directly into `i = addi i, 1` before copy-prop forwards `i -> tmp` into subsequent uses in the same BB.
    if has_copy {
        coalesce_dest_copies(sc, ops, block_first_ops, fn_start, max_off);
    }

    // --- Pass B: Intra-BB copy propagation + `OP_CONST` -> immediate arithmetic, pow2 strength reduction & const-branch folding ---
    let mut pass_b_changed = false;
    if has_copy || pa.has_const || pa.has_addi {
    sc.begin_bb();
    let mut dead_tail = false;
    for i in 1..len {
        if sc.is_target[i] {
            dead_tail = false;
        }
        if sc.is_head[i] {
            sc.begin_bb();
        }
        let bb_ep = sc.bb_epoch;
        let op = &mut ops[i];
        if op.code == OP_NOP {
            continue;
        }
        if dead_tail {
            if !matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) {
                *op = NOP;
                pass_b_changed = true;
            }
            continue;
        }
        if matches!(op.code, OP_PROLOGUE | OP_BR | OP_RET | OP_CALL | OP_CALLEXT | OP_TAILCALL | OP_TRAP) {
            continue;
        }
        // Rewrite read operands through `copy_src`.
        let (acc, n) = op_accesses(op);
        if !sc.copy_active.is_empty() {
            for a in &acc[..n] {
                if a.input {
                    let s = slot_of(op, a.field) as usize;
                    if s < max_off && sc.bb[s].copy_ep == bb_ep {
                        let csz = sc.slots[s].sz as u32;
                        let asz = a.size as u32;
                        let src = sc.bb[s].copy_src as u32;
                        if csz == asz && src.is_multiple_of(asz) && src + asz <= a.lim() {
                            *slot_mut(op, a.field) = src;
                            pass_b_changed = true;
                        }
                    }
                }
            }
        }
        // Self-copy collapses immediately to `OP_NOP`.
        if op.code == OP_COPY && op.d == op.a {
            *op = NOP;
            pass_b_changed = true;
            continue;
        }
        // Fold intra-BB `p1 = OP_ADDI(base, off1)` directly into `OP_LOAD [p1 + off2]` / `OP_STORE [p1 + off2]`.
        if matches!(op.code, OP_LOAD | OP_STORE) && !sc.addi_active.is_empty() {
            let pf = if op.code == OP_LOAD { 1 } else { 0 };
            let pi = slot_of(op, pf) as usize;
            if pi < max_off
                && let Some(aidx) = sc.bb[pi].addi_idx(bb_ep)
            {
                let (base_u16, aoff) = sc.addi_vals[aidx];
                let base = base_u16 as u32;
                let new_off = (op.b as u64).saturating_add(aoff as u64);
                if base.is_multiple_of(8) && base + 8 <= reach(8) && load_store_off_ok(op.ty, new_off) {
                    *slot_mut(op, pf) = base;
                    op.b = new_off as u32;
                    pass_b_changed = true;
                }
            }
        }
        // Fold `OP_CONST` into immediate arithmetic/shift/compare forms (`TY_I8..=TY_I64 | TY_PTR`).
        let orig_code = op.code;
        let orig_flags = op.flags;
        if matches!(op.ty, TY_I8..=TY_I64 | TY_PTR) {
            let sz = tsz(op.ty) as u8;
            let mask = if sz >= 8 { u64::MAX } else { (1u64 << (sz * 8)) - 1 };
            let get_const = |s: u32| -> Option<u64> {
                let si = s as usize;
                (si < max_off && sc.slots[si].sz == sz)
                    .then(|| sc.bb[si].const_idx(bb_ep))
                    .flatten()
                    .map(|idx| sc.const_vals[idx])
            };
            let copy_or_nop = |d: u32, a: u32, ty: u8| {
                if d == a { NOP } else { Op { code: OP_COPY, ty, flags: 0, d, a, b: 0 } }
            };
            match op.code {
                OP_ADD if op.ty != TY_PTR => {
                    if let Some(v) = get_const(op.b).filter(|&v| v <= u32::MAX as u64) {
                        *op = Op { code: OP_ADDI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v as u32 };
                    } else if let Some(v) = get_const(op.a).filter(|&v| v <= u32::MAX as u64) {
                        *op = Op { code: OP_ADDI, ty: op.ty, flags: 0, d: op.d, a: op.b, b: v as u32 };
                    }
                }
                OP_SUB if op.ty != TY_PTR => {
                    if let Some(v) = get_const(op.b).filter(|&v| v <= u32::MAX as u64) {
                        *op = Op { code: OP_SUBI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v as u32 };
                    }
                }
                OP_AND | OP_OR | OP_XOR if op.ty != TY_PTR => {
                    let lim = if op.ty == TY_I8 { 256u64 } else { 65536u64 };
                    let imm_code = match op.code {
                        OP_AND => OP_ANDI,
                        OP_OR => OP_ORI,
                        _ => OP_XORI,
                    };
                    if let Some(v) = get_const(op.b).map(|x| x & mask).filter(|&v| v < lim) {
                        *op = Op { code: imm_code, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v as u32 };
                    } else if let Some(v) = get_const(op.a).map(|x| x & mask).filter(|&v| v < lim) {
                        *op = Op { code: imm_code, ty: op.ty, flags: 0, d: op.d, a: op.b, b: v as u32 };
                    }
                }
                OP_SHL | OP_LSHR | OP_ASHR if op.ty != TY_PTR => {
                    if let Some(v) = get_const(op.b).filter(|&v| v < (sz as u64) * 8) {
                        *op = if v == 0 {
                            copy_or_nop(op.d, op.a, op.ty)
                        } else {
                            let code = match op.code {
                                OP_SHL => OP_SHLI,
                                OP_LSHR => OP_LSHRI,
                                _ => OP_ASHRI,
                            };
                            Op { code, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v as u32 }
                        };
                    }
                }
                OP_UDIV if op.ty != TY_PTR => {
                    if let Some(v) = get_const(op.b).map(|x| x & mask).filter(|&v| v > 0 && v.is_power_of_two()) {
                        *op = if v == 1 {
                            copy_or_nop(op.d, op.a, op.ty)
                        } else {
                            Op { code: OP_LSHRI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v.trailing_zeros() }
                        };
                    }
                }
                OP_UREM if op.ty != TY_PTR => {
                    if let Some(v) = get_const(op.b).map(|x| x & mask).filter(|&v| v > 0 && v.is_power_of_two()) {
                        if v == 1 {
                            *op = Op { code: OP_CONST, ty: op.ty, flags: 0, d: op.d, a: 0, b: 0 };
                        } else if v - 1 < 65536 {
                            *op = Op { code: OP_ANDI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: (v - 1) as u32 };
                        }
                    }
                }
                OP_MUL if op.ty != TY_PTR => {
                    let pow2 = get_const(op.b)
                        .map(|x| (x & mask, op.a))
                        .filter(|&(v, _)| v == 0 || v.is_power_of_two())
                        .or_else(|| get_const(op.a).map(|x| (x & mask, op.b)).filter(|&(v, _)| v == 0 || v.is_power_of_two()));
                    if let Some((v, other)) = pow2 {
                        *op = match v {
                            0 => Op { code: OP_CONST, ty: op.ty, flags: 0, d: op.d, a: 0, b: 0 },
                            1 => copy_or_nop(op.d, other, op.ty),
                            _ => Op { code: OP_SHLI, ty: op.ty, flags: 0, d: op.d, a: other, b: v.trailing_zeros() },
                        };
                    }
                }
                OP_ICMP_EQ..=OP_ICMP_SLE | OP_JMP_EQ..=OP_JMP_SLE if matches!(op.flags & 7, 0 | 1) => {
                    let (is_imm, is_jmp) = ((op.flags & 7) == 1, op.code >= OP_JMP_EQ);
                    let kind = if is_jmp { op.code - OP_JMP_EQ } else { op.code - OP_ICMP_EQ };
                    let (va, vb) = (get_const(op.a), if is_imm { Some(op.b as u64) } else { get_const(op.b) });
                    if let (Some(va), Some(vb)) = (va, vb) {
                        let res = eval_const_cmp(kind, op.ty, va, vb, is_imm);
                        if !is_jmp {
                            *op = Op { code: OP_CONST, ty: TY_I8, flags: 0, d: op.d, a: res as u32, b: 0 };
                        } else if res {
                            *op = Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: op.d, b: 0 };
                            dead_tail = true;
                        } else {
                            *op = NOP;
                            if i + 1 < len && !sc.is_target[i + 1] {
                                sc.is_head[i + 1] = false;
                            }
                        }
                    } else if !is_imm {
                        if let Some(v) = vb.filter(|&v| cmp_imm_ok(op.code, op.ty, v)) {
                            op.flags = (op.flags & !7) | 1;
                            op.b = v as u32;
                        } else if matches!(op.code, OP_ICMP_EQ | OP_ICMP_NE | OP_JMP_EQ | OP_JMP_NE)
                            && let Some(v) = va.filter(|&v| cmp_imm_ok(op.code, op.ty, v))
                        {
                            op.a = op.b;
                            op.b = v as u32;
                            op.flags = (op.flags & !7) | 1;
                        }
                    }
                }
                OP_JMPZ | OP_JMPNZ if op.ty == TY_I8 => {
                    if let Some(va) = get_const(op.a) {
                        if (op.code == OP_JMPZ) == ((va & 0xff) == 0) {
                            *op = Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: op.b, b: 0 };
                            dead_tail = true;
                        } else {
                            *op = NOP;
                            if i + 1 < len && !sc.is_target[i + 1] {
                                sc.is_head[i + 1] = false;
                            }
                        }
                    }
                }
                OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S
                    if (op.flags & 7) == 2 && matches!(op.ty, TY_I32 | TY_I64) =>
                {
                    if let Some(v) = get_const(op.b).filter(|&v| v < 4096) {
                        op.flags = (op.flags & !7) | 3;
                        op.b = v as u32;
                    } else if matches!(op.code, OP_ADDOVF_U | OP_ADDOVF_S)
                        && let Some(v) = get_const(op.a).filter(|&v| v < 4096)
                    {
                        op.a = op.b;
                        op.b = v as u32;
                        op.flags = (op.flags & !7) | 3;
                    }
                }
                _ => {}
            }
        }
        // Invalidate overwritten slots (reuse `acc` when Pass B did not rewrite `op.code`/`op.flags`).
        let (acc2, n2) = if op.code == orig_code && op.flags == orig_flags {
            (acc, n)
        } else {
            pass_b_changed = true;
            if op.code == OP_COPY {
                has_copy = true;
            }
            op_accesses(op)
        };
        for a in &acc2[..n2] {
            if !a.input {
                let w = slot_of(op, a.field);
                let wi = w as usize;
                if wi < max_off {
                    let b = &mut sc.bb[wi];
                    b.copy_ep = 0;
                    b.val_ep = 0;
                }
                if !sc.copy_active.is_empty() {
                    let w16 = w as u16;
                    sc.copy_active.retain(|&k| {
                        let ki = k as usize;
                        let b = &mut sc.bb[ki];
                        if b.copy_ep != bb_ep {
                            false
                        } else if b.copy_src == w16 && w < MAX_SLOT_TABLE as u32 {
                            b.copy_ep = 0;
                            false
                        } else {
                            true
                        }
                    });
                }
                if !sc.addi_active.is_empty() {
                    let w16 = w as u16;
                    sc.addi_active.retain(|&k| {
                        let ki = k as usize;
                        let b = &mut sc.bb[ki];
                        match b.addi_idx(bb_ep) {
                            None => false,
                            Some(aidx) if sc.addi_vals[aidx].0 == w16 && w < MAX_SLOT_TABLE as u32 => {
                                b.val_ep = 0;
                                false
                            }
                            Some(_) => true,
                        }
                    });
                }
            }
        }
        // Record new intra-BB copy / constant / pointer-offset facts on clean scalar slots.
        if op.code == OP_COPY && op.d != op.a {
            let dsz = sc.clean_size(op.d, max_off);
            if dsz != 0 && sc.clean_size(op.a, max_off) == dsz {
                let di = op.d as usize;
                let ai = op.a as usize;
                let a_bb = sc.bb[ai];
                let d_bb = &mut sc.bb[di];
                if d_bb.copy_ep != bb_ep {
                    sc.copy_active.push(op.d as u16);
                }
                d_bb.copy_ep = bb_ep;
                d_bb.copy_src = op.a as u16;
                if let Some(cidx) = a_bb.const_idx(bb_ep) {
                    d_bb.val_ep = bb_ep;
                    d_bb.val_tag_idx = cidx as u16;
                } else if dsz == 8
                    && let Some(aidx) = a_bb.addi_idx(bb_ep)
                {
                    if d_bb.addi_idx(bb_ep).is_none() {
                        sc.addi_active.push(op.d as u16);
                    }
                    d_bb.val_ep = bb_ep;
                    d_bb.val_tag_idx = BB_VAL_ADDI | (aidx as u16);
                }
            }
        } else if op.code == OP_CONST && matches!(op.ty, TY_I8..=TY_I64 | TY_PTR) {
            let dsz = sc.clean_size(op.d, max_off);
            if dsz != 0 && dsz == tsz(op.ty) as u8 && sc.const_vals.len() < BB_VAL_ADDI as usize {
                let di = op.d as usize;
                let idx = sc.const_vals.len() as u16;
                sc.const_vals.push(op.a as u64 | ((op.b as u64) << 32));
                sc.bb[di].val_ep = bb_ep;
                sc.bb[di].val_tag_idx = idx;
            }
        } else if op.code == OP_ADDI && matches!(op.ty, TY_I64 | TY_PTR) && op.d != op.a {
            if sc.clean_size(op.d, max_off) == 8
                && sc.clean_size(op.a, max_off) == 8
                && sc.addi_vals.len() < BB_VAL_ADDI as usize
            {
                let di = op.d as usize;
                let ai = op.a as usize;
                let (base, off) = if let Some(aidx) = sc.bb[ai].addi_idx(bb_ep) {
                    let (ab, ao) = sc.addi_vals[aidx];
                    match ao.checked_add(op.b) {
                        Some(sum) => (ab, sum),
                        None => (op.a as u16, op.b),
                    }
                } else {
                    (op.a as u16, op.b)
                };
                if base as u32 != op.d {
                    if sc.bb[di].addi_idx(bb_ep).is_none() {
                        sc.addi_active.push(op.d as u16);
                    }
                    let idx = sc.addi_vals.len() as u16;
                    sc.addi_vals.push((base, off));
                    sc.bb[di].val_ep = bb_ep;
                    sc.bb[di].val_tag_idx = BB_VAL_ADDI | idx;
                }
            }
        }
    }
    }

    // --- Pass C: Exact read/write counts + backward pure-scalar DCE + destination copy coalescing ---
    if fused_ovf || pass_b_changed {
        for &s_u32 in &sc.clean_heads {
            let sm = &mut sc.slots[s_u32 as usize];
            sm.reads = 0;
            sm.writes = 0;
        }
        for op in ops.iter().skip(1) {
            if matches!(op.code, OP_NOP | OP_PROLOGUE | OP_BR | OP_RET | OP_CALL | OP_CALLEXT | OP_TAILCALL | OP_TRAP) {
                continue;
            }
            let (acc, n) = op_accesses(op);
            for a in &acc[..n] {
                let s = slot_of(op, a.field) as usize;
                if s < max_off {
                    if a.input {
                        sc.slots[s].reads = sc.slots[s].reads.saturating_add(1);
                    } else {
                        sc.slots[s].writes = sc.slots[s].writes.saturating_add(1);
                    }
                }
            }
        }
    }
    // Fuse `OP_ICMP_*` + `OP_JMPZ`/`OP_JMPNZ` (incl. `sub=1` `#imm12` and swapped LHS constants) and
    // `OP_PTRIDX` + `OP_LOAD`/`OP_STORE` -> `OP_LOAD_IDX`/`OP_STORE_IDX` BEFORE backward DCE so dead intermediates
    // compact out too.
    if has_copy && pass_b_changed {
        coalesce_dest_copies(sc, ops, block_first_ops, fn_start, max_off);
    }
    if has_icmp {
        fuse_icmp_jmp(sc, ops, max_off);
    }
    if has_ptridx {
        fuse_ptridx_mem(sc, ops, max_off);
    }
    // Backward pure-scalar DCE.
    let mut dce_any = false;
    for i in (1..len).rev() {
        let op = ops[i];
        if !is_pure_scalar_def(&op) || sc.clean_size(op.d, max_off) == 0 {
            continue;
        }
        let di = op.d as usize;
        if sc.slots[di].reads == 0 {
            let (acc, n) = op_accesses(&op);
            for a in &acc[..n] {
                if a.input {
                    let s = slot_of(&op, a.field) as usize;
                    if s < max_off {
                        sc.slots[s].reads = sc.slots[s].reads.saturating_sub(1);
                    }
                }
            }
            sc.slots[di].writes = sc.slots[di].writes.saturating_sub(1);
            ops[i] = NOP;
            dce_any = true;
        }
    }
    // Second coalescing sweep for any `t = expr; dst = copy t` pairs newly exposed by DCE.
    if has_copy && dce_any {
        coalesce_dest_copies(sc, ops, block_first_ops, fn_start, max_off);
    }

    // --- Pass D: In-place `OP_NOP` compaction + `block_first_op` remapping ---
    let new_len = if ops[1..len].iter().any(|o| o.code == OP_NOP) {
        sc.remap.clear();
        sc.remap.resize(len + 1, 0);
        let mut w = 0usize;
        for r in 0..len {
            sc.remap[r] = w as u32;
            if ops[r].code != OP_NOP {
                if w != r {
                    ops[w] = ops[r];
                }
                w += 1;
            }
        }
        sc.remap[len] = w as u32;
        for b in block_first_ops.iter_mut() {
            let raw = *b as usize;
            if raw >= fn_start && raw <= fn_start + len {
                *b = (fn_start + sc.remap[raw - fn_start] as usize) as u32;
            }
        }
        sc.is_head[..w].fill(false);
        sc.is_target[..w].fill(false);
        mark_block_targets(sc, block_first_ops, fn_start, w);
        for i in 0..w.saturating_sub(1) {
            if ends_bb(ops[i].code) {
                sc.is_head[i + 1] = true;
            }
        }
        w
    } else {
        len
    };
    if new_len <= 2 {
        return new_len;
    }

    // --- Pass D1.5: Oversized (`>= 4 KiB`) clean scalar frame compaction (zero cost on `< 4 KiB` frames) ---
    if let Some((far_base, far_align)) = compact_cfg
        && after_b_finish
        && ops[0].code == OP_PROLOGUE
        && ops[0].ty == TY_I64
        && matches!(ops[0].flags & 7, 0 | 1)
        && ops[0].b == 0
        && ops[0].a >= 4096
        && ops[0].a <= MAX_SLOT_TABLE as u32
    {
        max_off = compact_clean_scalar_slots(
            sc,
            ops,
            new_len,
            block_first_ops,
            fn_start,
            max_off,
            is_x86,
            far_base,
            far_align,
        );
        if max_off == 0 {
            return new_len;
        }
    }

    // --- Pass D2: Whole-function callee-saved (`x19..x26` on ARM64, `rbx, r12..r15` on x86_64) pinning ---
    // Single-BB frameless-eligible leaves have `worth_frame == false` and skip Pass D2 directly.
    if !(pa.can_be_frameless && !pa.has_multi_bb) {
        pin_callee_saved_slots(sc, ops, new_len, max_off, unlimited, after_b_finish, is_x86);
    }

    // --- Pass E: Adjacent single-use `FLAG_DEAD_D` (`0x8000` with `fd_lo == 0`) stamping ---
    for i in 1..new_len - 1 {
        if sc.is_head[i + 1] || !op_writes_single_scalar_d(&ops[i]) || unpack_fd(ops[i].flags) != 0 {
            continue;
        }
        if ops[i].code == OP_FRAMEADDR && ops[i].a >= (1 << 24) {
            continue;
        }
        // Non-`x0` / narrow `OP_PARAM`, `OP_RETVAL`, and `TY_I8`/`TY_I16` bitwise/shift ops cannot forward via `r0`;
        // leave clean for Pass F (`x12..x15`) + `FLAG_REG_ONLY_D` (`1w` direct-reg synthesis).
        if matches!(
            ops[i].code,
            OP_PARAM | OP_RETVAL | OP_AND | OP_OR | OP_XOR | OP_ANDI | OP_ORI | OP_XORI | OP_LSHRI
        ) && gpr_fwd_prod_kind(&ops[i]) == 0
        {
            continue;
        }
        let d = ops[i].d;
        // Do not stamp `FLAG_DEAD_D` when consumed as `OP_STORE_IDX.b`: `OP_STORE_IDX` does not forward `r0` to `b`,
        // so leaving it for Pass F lets `b` get `x12..x15` + `FLAG_REG_ONLY_D` and `1w` direct-reg `OP_STORE_IDX` (`FD`).
        if store_idx_cons_fd_ok(&ops[i + 1]) && ops[i + 1].b == d {
            continue;
        }
        if sc.clean_size(d, max_off) != 0 && sc.slots[d as usize].reads == 1 && count_slot_reads(&ops[i + 1], d) == 1 {
            ops[i].flags |= FLAG_DEAD_D;
        }
    }

    // --- Pass F: Intra-BB 4-register (`x12..x15` / `w12..w15`, `k in SCRATCH_TAGS`) caching + pinned `FLAG_REG_ONLY_D` ---
    // Cap Pass F on normal builds to `<= 1024` ops and basic blocks `<= 128` ops to avoid quadratic scans on huge cold
    // `std` tables while keeping 100% of hot loops & user/generic functions cached.
    if !unlimited && new_len > 1024 {
        return new_len;
    }
    // On x86_64, scratch tags `1` (`r8`) and `2` (`r9`) overlap SysV incoming `OP_PARAM 4/5` and outgoing
    // `OP_ARG`/`OP_ARGS 4/5`; protect `r8`/`r9` until `OP_PARAM 4/5` have been read and flush before `OP_ARG 4/5`.
    let (mut last_p4, mut last_p5) = (0usize, 0usize);
    if is_x86 {
        for (idx, op) in ops.iter().enumerate().take(new_len).skip(1) {
            if op.code == OP_PARAM {
                match op.flags & 7 {
                    4 => last_p4 = idx,
                    5 => last_p5 = idx,
                    _ => {}
                }
            }
        }
    }
    let is_barrier = |op: &Op| {
        op.code == OP_TLSADDR
            || op.code == OP_INSN
            || (is_x86
                && ((matches!(op.code, OP_ARG | OP_ARGS) && (op.flags & 7) >= 4)
                    || (matches!(op.code, OP_ARGSTK | OP_PARAMSTK) && op.ty == TY_I128)))
    };
    let op_slot_rw = |oj: &Op, slot: u32| -> (u32, bool) {
        if oj.d != slot && oj.a != slot && oj.b != slot {
            return (0, false);
        }
        let (acc, n) = op_accesses(oj);
        let (mut r, mut w) = (0u32, false);
        for a in &acc[..n] {
            if slot_of(oj, a.field) == slot {
                if a.input { r += 1; } else { w = true; }
            }
        }
        (r, w)
    };
    let (mut reg_slot, mut reg_kind, mut reg_pinned_until, mut reg_first_use, mut reg_last_use) =
        ([u32::MAX; 4], [0u8; 4], [0usize; 4], [0usize; 4], [0usize; 4]);
    let (mut cur_bb_start, mut cur_bb_end, mut skip_bb) = (1usize, 1usize, false);
    for i in 1..new_len {
        if sc.is_head[i] || i >= cur_bb_end {
            (reg_slot, reg_kind, reg_pinned_until, reg_first_use, reg_last_use) =
                ([u32::MAX; 4], [0u8; 4], [0usize; 4], [0usize; 4], [0usize; 4]);
            let mut e = i;
            while e < new_len && !(e > i && sc.is_head[e]) {
                if is_barrier(&ops[e]) {
                    break;
                }
                let c = ops[e].code;
                e += 1;
                if ends_bb(c) {
                    break;
                }
            }
            cur_bb_start = i;
            cur_bb_end = e.max(i + 1);
            let bb_len = cur_bb_end - cur_bb_start;
            skip_bb = !unlimited && bb_len > 128;
            if !skip_bb {
                sc.bb_def_info.clear();
                sc.bb_def_info.resize(bb_len, BbDefInfo::default());
                if bb_len > 1 {
                    let use_ep = sc.begin_bb_use();
                    for j in (cur_bb_start..cur_bb_end).rev() {
                        let oj = &ops[j];
                        if matches!(
                            oj.code,
                            OP_NOP | OP_PROLOGUE | OP_BR | OP_BR_OVF | OP_RET | OP_CALL | OP_CALLEXT | OP_TAILCALL
                                | OP_TRAP
                        ) {
                            continue;
                        }
                        let (acc, n) = op_accesses(oj);
                        if n == 0 {
                            continue;
                        }
                        if !acc[0].input {
                            let d = oj.d;
                            let di = d as usize;
                            if sc.clean_size(d, max_off) != 0 {
                                let u = &mut sc.bb_use[di];
                                if u.ep == use_ep {
                                    sc.bb_def_info[j - cur_bb_start] = BbDefInfo {
                                        uses: u.uses,
                                        cacheable: u.cacheable,
                                        first_use: u.first_use,
                                        last_use: u.last_use,
                                        redefined: u.redefined != 0,
                                    };
                                }
                                *u = BbUseSlot {
                                    ep: use_ep,
                                    redefined: 1,
                                    _pad: 0,
                                    uses: 0,
                                    cacheable: 0,
                                    first_use: u32::MAX,
                                    last_use: 0,
                                };
                            }
                        }
                        let cons_a = gpr_cons_a_kind(oj);
                        let (jbk, jbf) = gpr_cons_b_kind(oj);
                        let st_idx_fd = store_idx_cons_fd_ok(oj);
                        for a in &acc[..n] {
                            if !a.input {
                                continue;
                            }
                            let s = slot_of(oj, a.field);
                            let sz = sc.clean_size(s, max_off);
                            if sz == 0 {
                                continue;
                            }
                            let kind = sz_to_kind(sz);
                            let cach = match a.field {
                                1 => cons_a == kind,
                                0 => jbf == 0 && jbk == kind,
                                _ => (jbf == 2 && jbk == kind) || (kind == 4 && st_idx_fd),
                            };
                            let u = &mut sc.bb_use[s as usize];
                            if u.ep != use_ep {
                                *u = BbUseSlot {
                                    ep: use_ep,
                                    redefined: 0,
                                    _pad: 0,
                                    uses: 1,
                                    cacheable: u32::from(cach),
                                    first_use: j as u32,
                                    last_use: j as u32,
                                };
                            } else {
                                u.uses += 1;
                                u.cacheable += u32::from(cach);
                                u.first_use = j as u32;
                                if u.last_use == 0 {
                                    u.last_use = j as u32;
                                }
                            }
                        }
                    }
                }
            }
        }
        if skip_bb {
            continue;
        }
        if is_barrier(&ops[i]) {
            (reg_slot, reg_kind, reg_pinned_until, reg_first_use, reg_last_use) =
                ([u32::MAX; 4], [0u8; 4], [0usize; 4], [0usize; 4], [0usize; 4]);
            continue;
        }
        // 1. Satisfy `CA`/`CB`/`OP_STORE_IDX.b` (`FD`) from `x12..x15`, preserving Pass D2 `x19..x26` tags.
        let find_scratch = |slot: u32, want_kind: u8| -> Option<u16> {
            (want_kind != 0)
                .then(|| (0..4).find(|&k| reg_slot[k] == slot && reg_kind[k] == want_kind))
                .flatten()
                .map(|k| SCRATCH_TAGS[k])
        };
        if unpack_ca(ops[i].flags) == 0
            && let Some(tag) = find_scratch(ops[i].a, gpr_cons_a_kind(&ops[i]))
        {
            ops[i].flags |= pack_ca(tag);
        }
        if unpack_cb(ops[i].flags) == 0 {
            let (cb_kind, cb_field) = gpr_cons_b_kind(&ops[i]);
            if let Some(tag) = find_scratch(slot_of(&ops[i], cb_field), cb_kind) {
                ops[i].flags |= pack_cb(tag);
            }
        }
        if store_idx_cons_fd_ok(&ops[i])
            && unpack_fd(ops[i].flags) == 0
            && let Some(tag) = find_scratch(ops[i].b, 4)
        {
            ops[i].flags |= pack_fd(tag);
        }
        // 2. Invalidate any cached scratch register whose slot is written by `ops[i]` (skip pure-read/control ops).
        if !matches!(
            ops[i].code,
            OP_NOP
                | OP_PROLOGUE
                | OP_BR
                | OP_BR_OVF
                | OP_JMPNZ
                | OP_JMPZ
                | OP_JMP_EQ..=OP_JMP_SLE
                | OP_STORE
                | OP_STORE_IDX
                | OP_MEMCPY
                | OP_ARG
                | OP_ARGS
                | OP_ARGF
                | OP_ARGSTK
                | OP_RET
                | OP_RETI
                | OP_CALL
                | OP_CALLEXT
                | OP_CALLIND
                | OP_TAILCALL
                | OP_TAILCALLIND
                | OP_TRAP
                | OP_VST
                | OP_ZST
        ) {
            let (acc, n) = op_accesses(&ops[i]);
            for a in &acc[..n] {
                if !a.input {
                    let w = slot_of(&ops[i], a.field);
                    for k in 0..4 {
                        if reg_slot[k] == w {
                            (reg_slot[k], reg_kind[k], reg_pinned_until[k], reg_first_use[k], reg_last_use[k]) =
                                (u32::MAX, 0, 0, 0, 0);
                        }
                    }
                }
            }
        }
        if ends_bb(ops[i].code) {
            (reg_slot, reg_kind, reg_pinned_until, reg_first_use, reg_last_use) =
                ([u32::MAX; 4], [0u8; 4], [0usize; 4], [0usize; 4], [0usize; 4]);
            continue;
        }
        // 3. Allocate a scratch cache register (`x12..x15`) for `ops[i].d` when not pinned to `x19..x26` or `FLAG_DEAD_D`.
        if has_dead_d(ops[i].flags) || unpack_fd(ops[i].flags) != 0 {
            continue;
        }
        let mut prod = gpr_fill_d_kind(&ops[i]);
        let require_reg_only = prod == 0 && narrow_bitwise_direct_ok(&ops[i]);
        if require_reg_only {
            prod = int_kind_1_4(ops[i].ty);
        }
        let d = ops[i].d;
        if prod == 0 || sc.clean_size(d, max_off) == 0 || sc.slots[d as usize].reads == 0 {
            continue;
        }
        let info = sc.bb_def_info[i - cur_bb_start];
        if info.cacheable == 0 {
            continue;
        }
        let slot_meta = sc.slots[d as usize];
        let (bb_uses, bb_cacheable, first_use, last_use, redefined_in_bb) =
            (info.uses, info.cacheable, info.first_use as usize, info.last_use as usize, info.redefined);
        // `FLAG_REG_ONLY_D` omits `str` only when every read of this def is served from the pinned register.
        let reg_only = bb_uses == bb_cacheable
            && (redefined_in_bb || (slot_meta.writes == 1 && bb_uses == slot_meta.reads as u32));
        if require_reg_only && !reg_only {
            continue;
        }
        // Pick a free register, else an unpinned dead register, else the unpinned register with the furthest next use.
        let allow_k = |k: usize| !is_x86 || ((k != 0 || i >= last_p4) && (k != 1 || i >= last_p5));
        let mut chosen = (0..4).find(|&k| allow_k(k) && reg_slot[k] == u32::MAX);
        if chosen.is_none() {
            let (mut best_k, mut best_next) = (None, 0usize);
            for k in 0..4 {
                if !allow_k(k) || i < reg_pinned_until[k] {
                    continue;
                }
                let next_use = if i >= reg_last_use[k] {
                    usize::MAX
                } else if i < reg_first_use[k] {
                    reg_first_use[k]
                } else {
                    let s = reg_slot[k];
                    let mut nu = usize::MAX;
                    let lim = (reg_last_use[k] + 1).min(cur_bb_end);
                    for j in (i + 1)..lim {
                        let (r, w) = op_slot_rw(&ops[j], s);
                        if r > 0 {
                            nu = j;
                            break;
                        }
                        if w {
                            break;
                        }
                    }
                    nu
                };
                if next_use > best_next {
                    (best_next, best_k) = (next_use, Some(k));
                    if next_use == usize::MAX {
                        break;
                    }
                }
            }
            // Only evict a still-live register if `d` is needed sooner (or `reg_only` saves a store + >=2 loads).
            if let Some(k) = best_k
                && (best_next == usize::MAX || first_use < best_next || (reg_only && bb_cacheable >= 2))
            {
                chosen = Some(k);
            }
        }
        if let Some(k) = chosen {
            (reg_slot[k], reg_kind[k], reg_pinned_until[k], reg_first_use[k], reg_last_use[k]) =
                (d, prod, if reg_only { last_use } else { 0 }, first_use, last_use);
            ops[i].flags |= pack_fd(SCRATCH_TAGS[k]) | if reg_only { FLAG_REG_ONLY_D } else { 0 };
        }
    }

    // --- Pass G: Frameless register-only leaf promotion (`OP_PROLOGUE sub=4` + `OP_RET`/`OP_RETI sub=1`) ---
    if !pa.has_call && (pa.can_be_frameless || pass_b_changed || dce_any) {
        promote_frameless_leaf(ops, &sc.is_head, new_len, max_off, after_b_finish, is_x86);
    }

    new_len
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(code: u8, ty: u8, d: u32, a: u32, b: u32) -> Op { Op { code, ty, flags: 0, d, a, b } }
    fn opf(code: u8, ty: u8, flags: u16, d: u32, a: u32, b: u32) -> Op { Op { code, ty, flags, d, a, b } }
    fn pro(sz: u32) -> Op { op(OP_PROLOGUE, TY_I64, 0, sz, 0) }
    fn prm(i: u16, ty: u8, d: u32) -> Op { opf(OP_PARAM, ty, i, d, 0, 0) }
    fn kn(ty: u8, d: u32, v: u32) -> Op { op(OP_CONST, ty, d, v, 0) }
    fn cp(ty: u8, d: u32, a: u32) -> Op { op(OP_COPY, ty, d, a, 0) }
    fn call(f: u32) -> Op { op(OP_CALL, TY_I64, 0, f, 0) }
    fn ret() -> Op { op(OP_RET, TY_I8, 0, 0, 0) }
    fn reti(ty: u8, a: u32) -> Op { op(OP_RETI, ty, 0, a, 0) }
    fn ca(flags: u16) -> u16 { unpack_ca(flags) as u16 }
    fn cb(flags: u16) -> u16 { unpack_cb(flags) as u16 }
    fn fd(flags: u16) -> u16 { unpack_fd(flags) as u16 }
    fn opt(sc: &mut Scratch, ops: &mut [Op]) -> usize { optimize_ops(sc, ops, &mut [], 0, false, true, false, None) }
    fn opt_b(sc: &mut Scratch, ops: &mut [Op], blocks: &mut [u32], fn_start: usize) -> usize {
        optimize_ops(sc, ops, blocks, fn_start, false, true, false, None)
    }

    #[test]
    fn peephole_propagates_copies_folds_addi_dces_and_compacts_nops_with_block_remap() {
        let mut sc = Scratch::default();
        let mut ops = vec![
            pro(64), prm(0, TY_I64, 16), cp(TY_I64, 24, 16), kn(TY_I64, 32, 7),
            op(OP_ADD, TY_I64, 40, 24, 32), reti(TY_I64, 40),
        ];
        let mut blocks = vec![101u32, 105, 106];
        assert_eq!(opt_b(&mut sc, &mut ops, &mut blocks, 100), 4);
        assert_eq!(blocks, vec![101, 103, 104]);
        assert_eq!((ops[2].code, ops[2].d, ops[2].a, ops[2].b), (OP_ADDI, 40, 16, 7));
        assert_eq!((ops[3].code, ops[3].a), (OP_RETI, 40));
    }

    #[test]
    fn peephole_coalesces_destination_copy_into_loop_increment() {
        let mut sc = Scratch::default();
        let mut ops = vec![pro(48), prm(0, TY_I64, 16), op(OP_ADDI, TY_I64, 24, 16, 1), cp(TY_I64, 16, 24), reti(TY_I64, 16)];
        assert_eq!(opt(&mut sc, &mut ops), 4);
        assert_eq!((ops[2].code, ops[2].d, ops[2].a, ops[2].b), (OP_ADDI, 16, 16, 1));
        assert_eq!((ops[3].code, ops[3].a, ops[3].flags & 7, ops[0].flags, ops[0].a), (OP_RETI, 16, 1, 4, 0));
    }

    #[test]
    fn peephole_preserves_frameaddr_escaped_slots() {
        let mut sc = Scratch::default();
        let mut ops = vec![
            pro(80), kn(TY_I64, 16, 42), kn(TY_I64, 32, 99),
            op(OP_FRAMEADDR, TY_PTR, 48, 16, 0), op(OP_LOAD, TY_I64, 56, 48, 0), reti(TY_I64, 56),
        ];
        assert_eq!(opt(&mut sc, &mut ops), 6);
        assert_eq!((ops[0].flags, ops[1], ops[2]), (0, kn(TY_I64, 16, 42), kn(TY_I64, 32, 99)));
        assert!(has_dead_d(ops[3].flags) && has_dead_d(ops[4].flags));
    }

    #[test]
    fn reg_cache_x12_x15_stamps_fd_reg_only_ca_cb_and_resets_on_clobbers() {
        let mut sc = Scratch::default();
        let mut ops = vec![
            pro(80), prm(0, TY_PTR, 16), op(OP_LOAD, TY_I64, 24, 16, 0), op(OP_ADD, TY_I64, 32, 24, 16),
            op(OP_STORE, TY_I64, 16, 32, 0), op(OP_ADDI, TY_I64, 40, 24, 5), op(OP_TLSADDR, TY_PTR, 48, 0, 0),
            op(OP_ADD, TY_I64, 56, 40, 48), reti(TY_I64, 56),
        ];
        assert_eq!(opt(&mut sc, &mut ops), 9);
        assert_eq!((ops[0].flags, fd(ops[1].flags), ca(ops[2].flags), fd(ops[2].flags)), (0, 1, 1, 2));
        assert!(ops[1].flags & FLAG_REG_ONLY_D != 0 && ops[2].flags & FLAG_REG_ONLY_D != 0);
        assert_eq!((ca(ops[3].flags), cb(ops[3].flags), ops[3].flags & FLAG_DEAD_D != 0), (2, 1, true));
        assert_eq!((cb(ops[4].flags), ca(ops[5].flags), fd(ops[5].flags), ops[5].flags & FLAG_REG_ONLY_D), (1, 2, 0, 0));
        assert_eq!((ca(ops[7].flags), cb(ops[7].flags)), (0, 0));
    }

    #[test]
    fn reg_cache_pins_reg_only_values_against_eviction_and_guards_block_heads() {
        let mut sc = Scratch::default();
        let mut ops = vec![
            pro(128), kn(TY_I64, 16, 10), kn(TY_I64, 24, 20), kn(TY_I64, 32, 30), kn(TY_I64, 40, 40),
            op(OP_LOAD, TY_I64, 48, 16, 0), op(OP_MUL, TY_I64, 56, 24, 32), op(OP_MUL, TY_I64, 64, 40, 48),
            op(OP_MUL, TY_I64, 72, 16, 24), op(OP_MUL, TY_I64, 80, 32, 40), op(OP_ADD, TY_I64, 88, 56, 64),
            op(OP_ADD, TY_I64, 96, 72, 80), op(OP_ADD, TY_I64, 104, 88, 96), op(OP_ADD, TY_I64, 112, 104, 48),
            reti(TY_I64, 112),
        ];
        assert_eq!(opt(&mut sc, &mut ops), 15);
        assert_eq!(ops[0].flags, 0);
        for r in 1..=3 {
            assert_eq!((fd(ops[r].flags), ops[r].flags & FLAG_REG_ONLY_D != 0), (r as u16, true));
        }
        assert_eq!((fd(ops[4].flags), ops[4].flags & FLAG_REG_ONLY_D != 0, has_dead_d(ops[4].flags)), (13, true, false));
        assert_eq!((fd(ops[5].flags), ops[5].flags & FLAG_REG_ONLY_D, ca(ops[8].flags), cb(ops[8].flags), ca(ops[9].flags), cb(ops[9].flags)), (0, 0, 1, 2, 3, 13));
    }

    #[test]
    fn fuse_icmp_jmp_fuses_and_inverts_all_comparisons_and_ptr_ty() {
        let mut sc = Scratch::default();
        for (ic, ty, jc, wc, wty, wa, wb) in [
            (OP_ICMP_EQ, TY_I64, OP_JMPZ, OP_JMP_NE, TY_I64, 16, 24),
            (OP_ICMP_NE, TY_PTR, OP_JMPZ, OP_JMP_EQ, TY_I64, 16, 24),
            (OP_ICMP_ULT, TY_I64, OP_JMPZ, OP_JMP_ULE, TY_I64, 24, 16),
            (OP_ICMP_ULE, TY_I32, OP_JMPZ, OP_JMP_ULT, TY_I32, 24, 16),
            (OP_ICMP_SLT, TY_I64, OP_JMPZ, OP_JMP_SLE, TY_I64, 24, 16),
            (OP_ICMP_SLE, TY_I64, OP_JMPZ, OP_JMP_SLT, TY_I64, 24, 16),
            (OP_ICMP_ULT, TY_PTR, OP_JMPNZ, OP_JMP_ULT, TY_I64, 16, 24),
        ] {
            let mut ops = vec![pro(64), prm(0, ty, 16), prm(1, ty, 24), op(ic, ty, 32, 16, 24), op(jc, TY_I8, 0, 32, 7), ret()];
            let mut blocks = vec![5];
            assert_eq!(opt_b(&mut sc, &mut ops, &mut blocks, 0), 5);
            assert_eq!((ops[3].code, ops[3].ty, ops[3].d, ops[3].a, ops[3].b, blocks), (wc, wty, 7, wa, wb, vec![4]));
        }
    }

    #[test]
    fn frameless_leaf_promotes_multi_arg_and_narrow_param_leaves_and_rejects_calls() {
        let mut sc = Scratch::default();
        let mut leaf = vec![pro(192), prm(0, TY_PTR, 16), op(OP_LOAD, TY_I64, 24, 16, 8), reti(TY_I64, 24)];
        assert_eq!(opt(&mut sc, &mut leaf), 4);
        assert_eq!((leaf[0].flags, leaf[0].a, leaf[3].flags & 7), (4, 0, 1));

        let mut with_call = vec![pro(192), call(3), ret()];
        let _ = opt(&mut sc, &mut with_call);
        assert_eq!((with_call[0].flags, with_call[2].flags), (0, 0));

        let mut three_param = vec![
            pro(192), prm(0, TY_I64, 16), prm(1, TY_I64, 24), prm(2, TY_I8, 32),
            op(OP_ADD, TY_I64, 40, 16, 24), opf(OP_ZEXT, TY_I64, TY_I8 as u16, 48, 32, 0),
            op(OP_ADD, TY_I64, 56, 40, 48), reti(TY_I64, 56),
        ];
        let _ = opt(&mut sc, &mut three_param);
        assert_eq!((three_param[0].flags, three_param[0].a, three_param[7].flags & 7), (4, 0, 1));
        for k in 1..=3 {
            assert_eq!((fd(three_param[k].flags), three_param[k].flags & FLAG_REG_ONLY_D != 0), (k as u16, true));
        }
    }

    #[test]
    fn callee_saved_x19_x22_pins_hot_loop_and_call_crossing_slots_cleanly() {
        let mut sc = Scratch::default();
        let mut loop2 = vec![
            pro(64), prm(0, TY_I64, 16), kn(TY_I64, 24, 0), op(OP_JMP_EQ, TY_I64, 1, 16, 24),
            call(7), op(OP_ADDOVF_U, TY_I64, 32, 24, 16), cp(TY_I64, 24, 32),
            op(OP_ADDI, TY_I64, 16, 16, 1), op(OP_BR, TY_I8, 0, 0, 0), reti(TY_I64, 24),
        ];
        assert_eq!(opt_b(&mut sc, &mut loop2, &mut [3, 9], 0), 10);
        assert_eq!((loop2[0].flags, loop2[0].a, loop2[9].flags & 7), (5, 80, 2));
        let (i_reg, s_reg) = (fd(loop2[1].flags), fd(loop2[2].flags));
        assert!((4..=5).contains(&i_reg) && (4..=5).contains(&s_reg) && i_reg != s_reg);
        assert!(loop2[1].flags & FLAG_REG_ONLY_D != 0 && loop2[2].flags & FLAG_REG_ONLY_D != 0);
        assert_eq!((ca(loop2[5].flags), cb(loop2[5].flags), ca(loop2[9].flags)), (s_reg, i_reg, s_reg));

        let mut big = vec![pro(4096), prm(0, TY_I64, 16), call(1), op(OP_ADDI, TY_I64, 16, 16, 1), op(OP_ADD, TY_I64, 24, 16, 16), reti(TY_I64, 24)];
        let _ = opt(&mut sc, &mut big);
        assert_eq!((big[0].ty, big[0].flags, big[0].a, big[5].flags & 7, fd(big[1].flags)), (TY_PTR, 3, 4112, 2, 4));

        let mut tc = vec![pro(64), prm(0, TY_I64, 16), call(1), op(OP_ADDI, TY_I64, 16, 16, 1), op(OP_ADD, TY_I64, 24, 16, 16), op(OP_TAILCALL, TY_I64, 0, 2, 0)];
        let _ = opt(&mut sc, &mut tc);
        assert_eq!(tc[0].flags, 0);
    }

    #[test]
    fn collect_referenced_blocks_tracks_branches_and_landing_pads_and_tail_nop_compaction() {
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 1, 64, 0), prm(0, TY_I64, 16), cp(TY_I64, 24, 16), kn(TY_I64, 32, 1),
            op(OP_ICMP_EQ, TY_I64, 40, 24, 32), op(OP_JMPZ, TY_I8, 0, 40, 10),
            op(OP_CALL, TY_I64, 0, 5, (11 + 1) | LPAD_CATCH), op(OP_BR, TY_I8, 0, 12, 0), ret(),
        ];
        let mut bids = Vec::new();
        collect_referenced_blocks(&ops, &mut bids);
        assert_eq!(bids, vec![10, 11, 12]);
        let mut bops = vec![57u32, 58, 58];
        let mut sc = Scratch::default();
        ops[0].d = 0;
        let new_len = opt_b(&mut sc, &mut ops, &mut bops, 50);
        ops[new_len..].fill(NOP);
        assert!(new_len < ops.len() && ops[new_len..].iter().all(|o| o.code == OP_NOP));
        let shift = (ops.len() - new_len) as u32;
        assert_eq!(bops, vec![57 - shift, 58 - shift, 58 - shift]);
    }

    #[test]
    fn prune_nounwind_lsdas_strips_nounwind_calls_and_preserves_unwinding_paths() {
        let mut ops = vec![
            pro(32), ret(),
            pro(32), call(0), ret(),
            pro(32), op(OP_CALL, TY_I64, 0, 1, 8), ret(),
            pro(32), op(OP_CALLEXT, TY_I64, 0, 0, 0), ret(),
            pro(32), call(3), ret(),
            pro(32), op(OP_CALL, TY_I64, 0, 1, 10), op(OP_CALL, TY_I64, 0, 4, 11), ret(),
        ];
        let mut plan = Funcs::default();
        plan.starts = vec![0, 2, 5, 8, 11, 14];
        plan.pads = vec![false, false, true, false, false, true];
        plan.live = vec![true; 6];
        plan.words = vec![u32::MAX; 6];
        plan.of_id = vec![0, 1, 2, 3, 4, 5];
        assert_eq!(prune_nounwind_lsdas_slice(&mut ops, &mut plan), 1);
        assert_eq!((ops[6].b, plan.pads[2], ops[15].b, ops[16].b, plan.pads[5]), (0, false, 0, 11, true));
        assert_eq!(compute_may_unwind(&ops, &plan), vec![false, false, false, true, true, true]);
    }

    #[test]
    fn peephole_folds_constant_shifts_within_bitwidth() {
        let mut sc = Scratch::default();
        for (src, dst, ty, amt) in [(OP_SHL, OP_SHLI, TY_I64, 3u32), (OP_LSHR, OP_LSHRI, TY_I32, 7), (OP_ASHR, OP_ASHRI, TY_I64, 63)] {
            let mut ops = vec![pro(64), prm(0, ty, 16), kn(ty, 24, amt), op(src, ty, 32, 16, 24), reti(ty, 32)];
            assert_eq!(opt(&mut sc, &mut ops), 4);
            assert_eq!((ops[2].code, ops[2].a, ops[2].b), (dst, 16, amt));
        }
        let mut bad = vec![pro(64), prm(0, TY_I32, 16), kn(TY_I32, 24, 32), op(OP_SHL, TY_I32, 32, 16, 24), reti(TY_I32, 32)];
        assert_eq!((opt(&mut sc, &mut bad), bad[3].code), (5, OP_SHL));
    }

    #[test]
    fn fold_const_icmp_and_jmp_imm12_handles_rhs_lhs_swaps_and_signed_bounds() {
        let mut sc = Scratch::default();
        let mut tag_eq = vec![pro(64), prm(0, TY_I8, 16), kn(TY_I8, 24, 3), op(OP_ICMP_EQ, TY_I8, 32, 16, 24), op(OP_JMPZ, TY_I8, 0, 32, 7), ret()];
        assert_eq!(opt(&mut sc, &mut tag_eq), 4);
        assert_eq!((tag_eq[2].code, tag_eq[2].flags & 7, tag_eq[2].d, tag_eq[2].a, tag_eq[2].b, cb(tag_eq[2].flags), tag_eq[0].flags), (OP_JMP_NE, 1, 7, 16, 3, 0, 4));

        let mut ptr_null = vec![pro(64), prm(0, TY_PTR, 16), kn(TY_PTR, 24, 0), op(OP_ICMP_EQ, TY_PTR, 32, 24, 16), op(OP_JMPZ, TY_I8, 0, 32, 9), ret()];
        assert_eq!(opt(&mut sc, &mut ptr_null), 4);
        assert_eq!((ptr_null[2].code, ptr_null[2].ty, ptr_null[2].flags & 7, ptr_null[2].d, ptr_null[2].a, ptr_null[2].b), (OP_JMP_NE, TY_I64, 1, 9, 16, 0));

        let mut range_lo = vec![pro(64), prm(0, TY_I64, 16), kn(TY_I64, 24, 10), op(OP_ICMP_ULE, TY_I64, 32, 24, 16), op(OP_JMPZ, TY_I8, 0, 32, 5), ret()];
        assert_eq!(opt(&mut sc, &mut range_lo), 4);
        assert_eq!((range_lo[2].code, range_lo[2].flags & 7, range_lo[2].d, range_lo[2].a, range_lo[2].b), (OP_JMP_ULT, 1, 5, 16, 10));

        let mut s8_neg = vec![pro(64), prm(0, TY_I8, 16), kn(TY_I8, 24, 200), op(OP_ICMP_SLT, TY_I8, 32, 16, 24), reti(TY_I8, 32)];
        assert_eq!((opt(&mut sc, &mut s8_neg), s8_neg[3].flags & 7), (5, 0));

        let mut s8_pos = vec![pro(64), prm(0, TY_I8, 16), kn(TY_I8, 24, 42), op(OP_ICMP_SLT, TY_I8, 32, 16, 24), reti(TY_I8, 32)];
        assert_eq!(opt(&mut sc, &mut s8_pos), 4);
        assert_eq!((s8_pos[2].code, s8_pos[2].flags & 7, s8_pos[2].b, gpr_cons_a_kind(&s8_pos[2]), gpr_cons_b_kind(&s8_pos[2])), (OP_ICMP_SLT, 1, 42, 0, (0, 0)));
    }

    #[test]
    fn peephole_folds_addi_pointer_offsets_into_load_and_store_and_dces_addi() {
        let mut sc = Scratch::default();
        let mut chained = vec![
            pro(64), prm(0, TY_PTR, 16), op(OP_ADDI, TY_I64, 24, 16, 8), op(OP_ADDI, TY_I64, 32, 24, 16),
            op(OP_LOAD, TY_I64, 40, 32, 8), op(OP_STORE, TY_I64, 24, 40, 24), reti(TY_I64, 40),
        ];
        assert_eq!(opt(&mut sc, &mut chained), 5);
        assert_eq!((chained[2].code, chained[2].a, chained[2].b, chained[3].code, chained[3].d, chained[3].b, chained[0].flags), (OP_LOAD, 16, 32, OP_STORE, 16, 32, 4));

        let mut clobbered = vec![pro(64), prm(0, TY_PTR, 16), op(OP_ADDI, TY_I64, 24, 16, 8), op(OP_ADDI, TY_I64, 16, 16, 16), op(OP_LOAD, TY_I64, 32, 24, 0), reti(TY_I64, 32)];
        assert_eq!(opt(&mut sc, &mut clobbered), 6);
        assert_eq!((clobbered[4].code, clobbered[4].a, clobbered[4].b), (OP_LOAD, 24, 0));

        for bad_off in [4u32, 32768] {
            let mut ops = vec![pro(64), prm(0, TY_PTR, 16), op(OP_ADDI, TY_I64, 24, 16, bad_off), op(OP_LOAD, TY_I64, 32, 24, 0), reti(TY_I64, 32)];
            assert_eq!((opt(&mut sc, &mut ops), ops[3].code, ops[3].a, ops[3].b), (5, OP_LOAD, 24, 0));
        }
    }

    #[test]
    fn peephole_fuses_ptridx_and_load_into_load_idx_frameless_leaf() {
        let mut sc = Scratch::default();
        let mut fused = vec![pro(64), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), opf(OP_PTRIDX, TY_I64, 3, 32, 16, 24), op(OP_LOAD, TY_I64, 40, 32, 0), reti(TY_I64, 40)];
        assert_eq!(opt(&mut sc, &mut fused), 5);
        assert_eq!((fused[3].code, fused[3].ty, fused[3].flags & 7, fused[3].d, fused[3].a, fused[3].b), (OP_LOAD_IDX, TY_I64, 3, 40, 16, 24));
        assert!(ca(fused[3].flags) != 0 && cb(fused[3].flags) != 0 && (fused[0].flags, fused[4].flags & 7) == (4, 1));

        for (ty, sh, off) in [(TY_I128, 4u16, 0u32), (TY_I64, 3, 8)] {
            let mut ops = vec![pro(96), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), opf(OP_PTRIDX, TY_I64, sh, 32, 16, 24), op(OP_LOAD, ty, 48, 32, off), reti(ty, 48)];
            assert_eq!((opt(&mut sc, &mut ops), ops[4].code), (6, OP_LOAD));
        }
        let mut clobbered = vec![
            pro(64), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), opf(OP_PTRIDX, TY_I64, 3, 32, 16, 24),
            op(OP_ADDI, TY_I64, 24, 24, 1), op(OP_LOAD, TY_I64, 40, 32, 0), op(OP_ADD, TY_I64, 48, 40, 24), reti(TY_I64, 48),
        ];
        assert_eq!((opt(&mut sc, &mut clobbered), clobbered[5].code), (8, OP_LOAD));
    }

    #[test]
    fn peephole_fuses_ptridx_and_store_into_store_idx_with_ca_cb_and_guards() {
        let mut sc = Scratch::default();
        let mut fused = vec![
            pro(96), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), prm(2, TY_I64, 32),
            opf(OP_PTRIDX, TY_I64, 3, 40, 16, 24), op(OP_ADDI, TY_I64, 48, 32, 1), op(OP_STORE, TY_I64, 40, 48, 0), reti(TY_I64, 48),
        ];
        assert_eq!(opt(&mut sc, &mut fused), 7);
        assert_eq!((fused[5].code, fused[5].ty, fused[5].flags & 7, fused[5].d, fused[5].a, fused[5].b), (OP_STORE_IDX, TY_I64, 3, 16, 48, 24));
        assert!(cb(fused[5].flags) != 0 && ca(fused[5].flags) != 0 && fd(fused[5].flags) != 0);
        assert_eq!((fused[5].flags & FLAG_REG_ONLY_D, has_dead_d(fused[5].flags), fused[2].flags & FLAG_REG_ONLY_D != 0, fused[0].flags, fused[0].a), (0, false, true, 4, 0));

        let mut mismatched = vec![pro(96), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), prm(2, TY_I64, 32), opf(OP_PTRIDX, TY_I64, 4, 40, 16, 24), op(OP_STORE, TY_I64, 40, 32, 0), ret()];
        assert_eq!(opt(&mut sc, &mut mismatched), 6);
        assert_eq!((mismatched[4].code, mismatched[4].flags & 7, fd(mismatched[4].flags), mismatched[2].flags & FLAG_REG_ONLY_D, mismatched[0].flags), (OP_STORE_IDX, 4, 0, 0, 0));

        let mut store_loop = vec![
            pro(96), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), kn(TY_I64, 32, 0),
            opf(OP_PTRIDX, TY_I64, 3, 40, 16, 32), op(OP_STORE, TY_I64, 40, 32, 0),
            op(OP_ADDI, TY_I64, 32, 32, 1), op(OP_JMP_ULT, TY_I64, 0, 32, 24), op(OP_LOAD, TY_I64, 48, 16, 0), reti(TY_I64, 48),
        ];
        assert_eq!(opt_b(&mut sc, &mut store_loop, &mut [4], 0), 9);
        assert_eq!((store_loop[4].code, store_loop[4].flags & 7), (OP_STORE_IDX, 3));
        assert!(ca(store_loop[4].flags) >= 4 && cb(store_loop[4].flags) >= 4 && fd(store_loop[4].flags) >= 4 && ca(store_loop[4].flags) == fd(store_loop[4].flags));
        assert!(store_loop[3].flags & FLAG_REG_ONLY_D != 0 && store_loop[5].flags & FLAG_REG_ONLY_D != 0);

        let mut i128_st = vec![pro(96), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), opf(OP_PTRIDX, TY_I64, 4, 32, 16, 24), op(OP_STORE, TY_I128, 32, 48, 0), ret()];
        assert_eq!((opt(&mut sc, &mut i128_st), i128_st[4].code), (6, OP_STORE));
        let mut nz_off = vec![pro(96), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), prm(2, TY_I64, 32), opf(OP_PTRIDX, TY_I64, 3, 40, 16, 24), op(OP_STORE, TY_I64, 40, 32, 8), ret()];
        assert_eq!((opt(&mut sc, &mut nz_off), nz_off[5].code), (7, OP_STORE));
        let mut clob = vec![pro(96), prm(0, TY_PTR, 16), prm(1, TY_I64, 24), opf(OP_PTRIDX, TY_I64, 3, 32, 16, 24), op(OP_ADDI, TY_I64, 24, 24, 1), op(OP_STORE, TY_I64, 32, 24, 0), ret()];
        assert_eq!((opt(&mut sc, &mut clob), clob[5].code), (7, OP_STORE));
    }

    #[test]
    fn peephole_sroa_two_word_copy_promotes_pairs_and_poisons_subword_overlaps() {
        let mut sc = Scratch::default();
        let mut pair64 = vec![pro(96), prm(0, TY_I64, 16), prm(1, TY_I64, 24), cp(TY_I64, 32, 16), cp(TY_I64, 40, 24), op(OP_ADD, TY_I64, 48, 32, 40), reti(TY_I64, 48)];
        assert_eq!((opt(&mut sc, &mut pair64), pair64[3].code, pair64[3].a, pair64[3].b, pair64[0].flags), (5, OP_ADD, 16, 24, 4));
        let mut sw_after = vec![pro(96), prm(0, TY_I64, 16), cp(TY_I64, 24, 16), op(OP_ADD, TY_I32, 32, 24, 28), reti(TY_I32, 32)];
        assert_eq!((opt(&mut sc, &mut sw_after), sw_after[2].flags & FLAG_REG_ONLY_D, sw_after[0].flags), (5, 0, 0));
        let mut sw_before = vec![pro(96), prm(0, TY_I32, 16), prm(1, TY_I32, 20), cp(TY_I64, 24, 16), reti(TY_I64, 24)];
        assert_eq!((opt(&mut sc, &mut sw_before), sw_before[1].flags & FLAG_REG_ONLY_D, sw_before[2].flags & FLAG_REG_ONLY_D, sw_before[0].flags), (5, 0, 0, 0));
    }

    #[test]
    fn peephole_fuses_checked_ovf_into_scalar_sub2_sub3_br_ovf_and_pins_x19() {
        let mut sc = Scratch::default();
        let mut loop_ovf = vec![
            pro(128), prm(0, TY_I64, 16), kn(TY_I64, 24, 0), kn(TY_I64, 32, 0),
            op(OP_ADDOVF_U, TY_I64, 48, 32, 24), op(OP_JMPNZ, TY_I8, 0, 56, 1), cp(TY_I64, 32, 48),
            kn(TY_I64, 64, 1), op(OP_ADDOVF_U, TY_I64, 80, 24, 64), op(OP_JMPNZ, TY_I8, 0, 88, 1),
            cp(TY_I64, 24, 80), op(OP_JMP_ULT, TY_I64, 0, 24, 16), reti(TY_I64, 32), op(OP_TRAP, TY_I8, 0, 0, 0),
        ];
        let mut blocks = vec![4u32, 13];
        assert_eq!(opt_b(&mut sc, &mut loop_ovf, &mut blocks, 0), 11);
        assert_eq!((loop_ovf[4].code, loop_ovf[4].flags & 7, loop_ovf[4].d, loop_ovf[4].a, loop_ovf[4].b), (OP_ADDOVF_U, 2, 32, 32, 24));
        assert!(fd(loop_ovf[4].flags) >= 4 && loop_ovf[4].flags & FLAG_REG_ONLY_D != 0 && ca(loop_ovf[4].flags) >= 4 && cb(loop_ovf[4].flags) >= 4);
        assert_eq!((loop_ovf[5].code, loop_ovf[5].flags & 7, loop_ovf[5].b), (OP_BR_OVF, 0, 1));
        assert_eq!((loop_ovf[6].code, loop_ovf[6].flags & 7, loop_ovf[6].d, loop_ovf[6].a, loop_ovf[6].b), (OP_ADDOVF_U, 3, 24, 24, 1));
        assert!(fd(loop_ovf[6].flags) >= 4 && loop_ovf[6].flags & FLAG_REG_ONLY_D != 0 && ca(loop_ovf[6].flags) >= 4 && cb(loop_ovf[6].flags) == 0);
        assert_eq!((loop_ovf[7].code, loop_ovf[7].flags & 7, loop_ovf[7].b, blocks), (OP_BR_OVF, 0, 1, vec![4, 10]));

        let mut user_ovf = vec![
            pro(96), prm(0, TY_I64, 16), kn(TY_I64, 24, 1), op(OP_SUBOVF_U, TY_I64, 32, 16, 24),
            op(OP_JMPNZ, TY_I8, 0, 40, 0), cp(TY_I64, 16, 32), reti(TY_I64, 16), reti(TY_I64, 16),
        ];
        assert_eq!(opt_b(&mut sc, &mut user_ovf, &mut [7], 0), 7);
        assert_eq!((user_ovf[2].code, user_ovf[2].flags & 7, user_ovf[2].d, user_ovf[3].code, user_ovf[3].flags & 7, user_ovf[4].code, user_ovf[4].d, user_ovf[4].a), (OP_SUBOVF_U, 3, 32, OP_BR_OVF, 1, OP_COPY, 16, 32));
    }

    #[test]
    fn callee_saved_x19_x26_and_x15_scratch_pack_4bit_tags_without_dead_d_collision() {
        let mut sc = Scratch::default();
        let make_loop = |k: usize| {
            let mut v = vec![pro(128)];
            v.extend((0..k).map(|i| prm(i as u16, TY_I64, 16 + 8 * i as u32)));
            v.push(call(7));
            v.extend((0..k).map(|i| op(OP_ADD, TY_I64, 16 + 8 * i as u32, 16 + 8 * i as u32, 16 + 8 * ((i + 1) % k) as u32)));
            v.extend([op(OP_JMP_ULT, TY_I64, 0, 16, 16 + 8 * (k as u32 - 1)), reti(TY_I64, 16)]);
            v
        };
        let mut loop8 = make_loop(8);
        assert_eq!(opt_b(&mut sc, &mut loop8, &mut [9], 0), 20);
        assert_eq!((loop8[0].ty, loop8[0].flags, loop8[0].a, loop8[19].flags & 7), (TY_PTR, 6, 192, 5));
        let mut param_tags: Vec<u16> = (1..=8).map(|i| fd(loop8[i].flags)).collect();
        param_tags.sort_unstable();
        assert_eq!(param_tags, vec![4, 5, 6, 7, 9, 10, 11, 12]);
        for i in 1..=8 {
            assert!(loop8[i].flags & FLAG_REG_ONLY_D != 0 && !has_dead_d(loop8[i].flags));
            if fd(loop8[i].flags) >= 9 {
                assert_ne!(loop8[i].flags & FLAG_FD_HI, 0);
            }
        }
        assert!(ca(loop8[19].flags) >= 4);

        let mut loop6 = make_loop(6);
        assert_eq!((opt_b(&mut sc, &mut loop6, &mut [7], 0), loop6[0].ty, loop6[0].flags, loop6[0].a, loop6[15].flags & 7), (16, TY_PTR, 5, 176, 4));

        let mut leaf4 = vec![
            pro(128), prm(0, TY_I64, 16), prm(1, TY_I64, 24), prm(2, TY_I64, 32), prm(3, TY_I64, 40),
            op(OP_ADD, TY_I64, 48, 16, 24), op(OP_ADD, TY_I64, 56, 48, 32), op(OP_ADD, TY_I64, 64, 56, 40), reti(TY_I64, 64),
        ];
        assert_eq!(opt(&mut sc, &mut leaf4), 9);
        assert_eq!((leaf4[0].ty, leaf4[0].flags, leaf4[0].a, leaf4[8].flags & 7, fd(leaf4[4].flags), cb(leaf4[7].flags)), (TY_I64, 4, 0, 1, 13, 13));
        assert!(leaf4[4].flags & FLAG_REG_ONLY_D != 0 && !has_dead_d(leaf4[4].flags));
        assert!(has_dead_d(leaf4[5].flags) && has_dead_d(leaf4[6].flags) && has_dead_d(leaf4[7].flags));
    }

    #[test]
    fn peephole_strength_reduces_pow2_udiv_urem_mul_and_folds_const_branches() {
        let mut sc = Scratch::default();
        let mut ops = vec![
            pro(160), prm(0, TY_I64, 16), kn(TY_I64, 24, 8), kn(TY_I64, 32, 0), op(OP_JMP_EQ, TY_I64, 0, 24, 32),
            op(OP_UDIV, TY_I64, 40, 16, 24), kn(TY_I64, 48, 16), op(OP_UREM, TY_I64, 56, 40, 48), kn(TY_I64, 64, 4),
            op(OP_MUL, TY_I64, 72, 56, 64), kn(TY_I64, 80, 63), kn(TY_I64, 88, 13), op(OP_JMP_ULT, TY_I64, 0, 80, 88),
            op(OP_SHL, TY_I64, 96, 72, 88), reti(TY_I64, 96),
        ];
        assert_eq!(opt(&mut sc, &mut ops), 7);
        assert_eq!((ops[2].code, ops[2].b, ops[3].code, ops[3].b, ops[4].code, ops[4].b, ops[5].code, ops[5].b, ops[0].flags, ops[0].a), (OP_LSHRI, 3, OP_ANDI, 15, OP_SHLI, 2, OP_SHLI, 13, 4, 0));

        let mut sdiv = vec![
            pro(128), prm(0, TY_I64, 16), kn(TY_I64, 24, 10), kn(TY_I64, 32, 0), op(OP_JMP_EQ, TY_I64, 1, 24, 32),
            op(OP_CONST, TY_I64, 40, u32::MAX, u32::MAX), op(OP_JMP_NE, TY_I64, 0, 24, 40),
            op(OP_CONST, TY_I64, 48, 0, 0x8000_0000), op(OP_JMP_EQ, TY_I64, 1, 16, 48),
            op(OP_SDIV, TY_I64, 56, 16, 24), reti(TY_I64, 56), op(OP_TRAP, TY_I8, 0, 0, 0),
        ];
        let mut sblocks = vec![9u32, 11];
        assert_eq!(opt_b(&mut sc, &mut sdiv, &mut sblocks, 0), 7);
        assert_eq!((sdiv[3].code, sdiv[3].a, sdiv[4].code, sblocks), (OP_BR, 0, OP_SDIV, vec![4, 6]));
    }

    #[test]
    fn op_retval_narrow_and_hi_x1_pin_and_cache_without_false_x0_forward() {
        let mut sc = Scratch::default();
        let mut pinned = vec![
            pro(128), call(1), op(OP_RETVAL, TY_I32, 16, 0, 0), opf(OP_RETVAL, TY_I64, 1, 24, 0, 0),
            op(OP_ARG, TY_I32, 0, 16, 0), opf(OP_ARG, TY_I64, 1, 0, 24, 0), call(2),
            op(OP_ADD, TY_I32, 32, 16, 16), op(OP_ARG, TY_I32, 0, 32, 0), call(3),
            op(OP_ADD, TY_I64, 40, 24, 24), reti(TY_I64, 40),
        ];
        assert_eq!(opt(&mut sc, &mut pinned), 12);
        assert_eq!((pinned[2].flags & 7, pinned[3].flags & 7), (0, 1));
        assert!(fd(pinned[2].flags) >= 4 && fd(pinned[3].flags) >= 4 && pinned[2].flags & FLAG_REG_ONLY_D != 0 && pinned[3].flags & FLAG_REG_ONLY_D != 0);
        assert_eq!((ca(pinned[7].flags), ca(pinned[10].flags)), (fd(pinned[2].flags), fd(pinned[3].flags)));

        let mut hi_only = vec![pro(128), call(1), opf(OP_RETVAL, TY_I64, 1, 24, 0, 0), op(OP_ADDI, TY_I64, 32, 24, 5), reti(TY_I64, 32)];
        assert_eq!((gpr_fwd_prod_kind(&hi_only[2]), exact_can_forward(&hi_only[2], &hi_only[3])), (0, false));
        assert_eq!(opt(&mut sc, &mut hi_only), 5);
        assert_eq!((has_dead_d(hi_only[2].flags), fd(hi_only[2].flags), ca(hi_only[3].flags), hi_only[2].flags & FLAG_REG_ONLY_D != 0), (false, 1, 1, true));

        for ty in [TY_I8, TY_I16, TY_I32] {
            let mut narrow = vec![pro(128), call(1), op(OP_RETVAL, ty, 16, 0, 0), op(OP_ADDI, ty, 24, 16, 1), reti(ty, 24)];
            assert_eq!(opt(&mut sc, &mut narrow), 5);
            assert_eq!((has_dead_d(narrow[2].flags), fd(narrow[2].flags), ca(narrow[3].flags), narrow[2].flags & FLAG_REG_ONLY_D != 0), (false, 1, 1, true));
        }
    }

    #[test]
    fn fuse_icmp_zext_jmp_folds_niche_option_branch() {
        let mut sc = Scratch::default();
        for (jmp_code, imm, want_code) in [(OP_JMP_EQ, 1u32, OP_JMP_NE), (OP_JMP_NE, 0, OP_JMP_NE), (OP_JMP_EQ, 0, OP_JMP_EQ), (OP_JMP_NE, 1, OP_JMP_EQ)] {
            let mut ops = vec![
                pro(128), prm(0, TY_I64, 16), kn(TY_I64, 24, 0), op(OP_ICMP_NE, TY_I64, 32, 16, 24),
                opf(OP_ZEXT, TY_I64, TY_I8 as u16, 40, 32, 0), kn(TY_I64, 48, imm), op(jmp_code, TY_I64, 0, 40, 48),
                kn(TY_I64, 56, 7), reti(TY_I64, 56), kn(TY_I64, 56, 9), reti(TY_I64, 56),
            ];
            let n = opt_b(&mut sc, &mut ops, &mut [9], 0);
            assert!(!ops[..n].iter().any(|o| matches!(o.code, OP_ICMP_EQ..=OP_ICMP_SLE | OP_ZEXT)));
            let jmp = ops[..n].iter().find(|o| o.code == want_code).expect("fused OP_JMP_*");
            assert_eq!((jmp.flags & 7, jmp.a, jmp.b), (1, 16, 0));
        }
    }

    #[test]
    fn dce_eliminates_dead_globaladdr_and_funcaddr_and_preserves_live() {
        let mut sc = Scratch::default();
        let mut ops = vec![pro(128), op(OP_GLOBALADDR, TY_PTR, 16, 0x10, 0), op(OP_FUNCADDR, TY_PTR, 24, 3, 0), op(OP_GLOBALADDR, TY_PTR, 32, 0x20, 0), reti(TY_I64, 32)];
        assert_eq!((opt(&mut sc, &mut ops), ops[1].code, ops[1].a, ops[2].code), (3, OP_GLOBALADDR, 0x20, OP_RETI));
    }

    #[test]
    fn narrow_bitwise_and_xori_earn_direct_reg_only_d() {
        let mut sc = Scratch::default();
        let mut ops = vec![pro(128), prm(0, TY_I8, 16), kn(TY_I8, 24, 1), op(OP_XOR, TY_I8, 32, 16, 24), reti(TY_I8, 32)];
        assert_eq!((opt(&mut sc, &mut ops), ops[2].code, ops[2].b, ops[0].a), (4, OP_XORI, 1, 0));
        assert!(ca(ops[2].flags) != 0 && fd(ops[2].flags) != 0 && ops[2].flags & FLAG_REG_ONLY_D != 0);

        let mut ops2 = vec![pro(128), prm(0, TY_I8, 16), prm(0, TY_I8, 24), op(OP_AND, TY_I8, 32, 16, 24), op(OP_LSHRI, TY_I8, 40, 32, 3), reti(TY_I8, 40)];
        assert_eq!(opt(&mut sc, &mut ops2), 6);
        assert!(ops2[3].flags & FLAG_REG_ONLY_D != 0 && ops2[4].flags & FLAG_REG_ONLY_D != 0 && ops2[0].a == 0);
    }

    #[test]
    fn x86_64_peephole_caps_callee_pins_at_5_and_protects_r8_r9_params_and_args() {
        let mut sc = Scratch::default();
        // 6 hot call-crossing slots: on x86_64 at most 5 get pinned (`PIN_TAGS[..5] = [4, 5, 6, 7, 9]`, never 10..=12).
        let mut ops = vec![
            pro(256),
            prm(0, TY_I64, 16), prm(1, TY_I64, 24), prm(2, TY_I64, 32),
            prm(3, TY_I64, 40), prm(4, TY_I64, 48), prm(5, TY_I64, 56),
            call(1),
            op(OP_ADD, TY_I64, 64, 16, 24), op(OP_ADD, TY_I64, 72, 32, 40), op(OP_ADD, TY_I64, 80, 48, 56),
            call(2),
            op(OP_ADD, TY_I64, 88, 16, 24), op(OP_ADD, TY_I64, 96, 32, 40), op(OP_ADD, TY_I64, 104, 48, 56),
            op(OP_ADD, TY_I64, 112, 64, 72), op(OP_ADD, TY_I64, 120, 80, 88), op(OP_ADD, TY_I64, 128, 96, 104),
            op(OP_ADD, TY_I64, 136, 112, 120), op(OP_ADD, TY_I64, 144, 136, 128),
            reti(TY_I64, 144),
        ];
        let n = optimize_ops(&mut sc, &mut ops, &mut [], 0, false, true, true, None);
        let mut pin_tags = std::collections::BTreeSet::new();
        for o in &ops[1..n] {
            for t in [ca(o.flags), cb(o.flags), fd(o.flags)] {
                if matches!(t, 4..=7 | 9..=12) {
                    assert!(matches!(t, 4 | 5 | 6 | 7 | 9), "x86_64 must never use callee tag {t}");
                    pin_tags.insert(t);
                }
            }
        }
        assert!(pin_tags.len() <= 5);
        // Incoming `OP_PARAM 0..=3` before `OP_PARAM 4/5` must never cache into scratch tag `1` (`r8`) or `2` (`r9`).
        for i in 1..=4 {
            assert!(!matches!(fd(ops[i].flags), 1 | 2), "op {i} clobbered incoming r8/r9 before OP_PARAM 4/5");
        }
    }

    #[test]
    fn frame_compaction_shrinks_oversized_disjoint_scalars_and_preserves_loops_and_frameaddr() {
        let mut sc = Scratch::default();
        // Simulated 8 KiB recursive-parser frame:
        // - `OP_FRAMEADDR` pinned at `[256, 288)`
        // - Cross-BB loop accumulator at `4096` (live across backward branch)
        // - 3 mutually-exclusive match arms with disjoint intra-BB temporaries at `5000..8000`
        let mut ops = vec![
            pro(8192),
            prm(0, TY_I64, 4096),                 // 1: BB0 entry
            op(OP_FRAMEADDR, TY_PTR, 5000, 256, 0), // 2: pinned [256, 288)
            op(OP_STORE, TY_I64, 5000, 4096, 0),  // 3
            op(OP_JMP_EQ, TY_I64, 1, 4096, 5008), // 4: -> arm B (blk 1)
            // Arm A (BB1, op 5..9): uses high slots 6000, 6008, 6016
            op(OP_CALL, TY_I64, 0, 1, 0),         // 5
            op(OP_RETVAL, TY_I64, 6000, 0, 0),    // 6
            op(OP_ADD, TY_I64, 6008, 6000, 4096), // 7
            op(OP_COPY, TY_I64, 4096, 6008, 0),   // 8
            op(OP_BR, TY_I8, 0, 2, 0),            // 9: -> merge (blk 2)
            // Arm B (BB2, op 10..13): uses high slots 7000, 7008
            op(OP_CALL, TY_I64, 0, 2, 0),         // 10
            op(OP_RETVAL, TY_I64, 7000, 0, 0),    // 11
            op(OP_SUB, TY_I64, 7008, 7000, 4096), // 12
            op(OP_COPY, TY_I64, 4096, 7008, 0),   // 13
            // Merge / loop back-edge (BB3, op 14..16): reads 4096, branches back to BB1 (blk 0)
            op(OP_LOAD, TY_I64, 7500, 5000, 0),   // 14: reads 5000 (cross-BB) + updates 4096
            op(OP_ADD, TY_I64, 4096, 4096, 7500), // 15
            op(OP_JMP_NE, TY_I64, 0, 4096, 5008), // 16: backward edge -> blk 0 (op 5)
            reti(TY_I64, 4096),                   // 17
        ];
        // Initialize 5008 in BB0 before the branch so it's cross-BB too.
        ops.insert(2, kn(TY_I64, 5008, 7));
        // Block targets: blk 0 -> op 6 (arm A), blk 1 -> op 11 (arm B), blk 2 -> op 15 (merge).
        let mut blocks = vec![6u32, 11, 15];
        let n = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false, true, false, Some((0, 16)));
        // Frame must shrink dramatically from 8192 B down to <= 384 B!
        assert!(ops[0].a < 512, "expected compacted frame < 512 B, got {}", ops[0].a);
        // `OP_FRAMEADDR` cluster `[256, 288)` shifts rigidly by a multiple of 16 bytes (preserving alignment & bounds).
        let fa = ops[1..n].iter().find(|o| o.code == OP_FRAMEADDR).expect("OP_FRAMEADDR present");
        assert!(fa.a >= 192 && fa.a <= 256 && (256 - fa.a).is_multiple_of(16), "bad relocated fa.a={}", fa.a);
        // No clean scalar slot may overlap `[0, 192)` or relocated `[fa.a, fa.a + 32)`, nor collide with cross-BB slots.
        let param_slot = ops[1].d;
        assert!(param_slot >= 192 && (param_slot + 8 <= fa.a || param_slot >= fa.a + 32));
        assert_ne!(fa.d, param_slot, "cross-BB `5000` and `4096` are live simultaneously and must not collide");

        // Also verify high `Base::Fr` cluster (`[6400, 6432)` with direct field store at `+8`) AND contiguous
        // `Base::Far` block (`[8000, 8192)`) both compact cleanly below 512 B with exact internal offsets!
        let mut far_ops = vec![
            pro(8192),
            prm(0, TY_I64, 4096),
            op(OP_COPY, TY_I64, 6408, 4096, 0),
            op(OP_FRAMEADDR, TY_PTR, 5000, 6400, 0),
            op(OP_FRAMEADDR, TY_PTR, 5008, 8000, 0),
            op(OP_FRAMEADDR, TY_PTR, 5016, 8048, 0),
            op(OP_LOAD, TY_I64, 6000, 5000, 8),
            op(OP_STORE, TY_I64, 5008, 6000, 0),
            op(OP_LOAD, TY_I64, 6008, 5016, 0),
            op(OP_ADD, TY_I64, 6016, 6008, 4096),
            reti(TY_I64, 6016),
        ];
        let fn2 = optimize_ops(&mut sc, &mut far_ops, &mut [], 0, false, true, false, Some((8000, 16)));
        assert!(far_ops[0].a < 512, "expected compacted cluster+Base::Far frame < 512 B, got {}", far_ops[0].a);
        let fas: Vec<u32> = far_ops[1..fn2].iter().filter(|o| o.code == OP_FRAMEADDR).map(|o| o.a).collect();
        assert_eq!(fas.len(), 3);
        let cp_dst = far_ops[1..fn2].iter().find(|o| o.code == OP_COPY).expect("cluster store").d;
        assert_eq!(cp_dst - fas[0], 8, "direct field store inside relocated Base::Fr cluster must keep +8 offset");
        assert!(fas[0] >= 192 && (6400 - fas[0]).is_multiple_of(16));
        assert_eq!(fas[2] - fas[1], 48, "relative offset inside Base::Far block must stay exact");
        assert!(fas[1] >= fas[0] + 32 && fas[1] < 384 && (fas[1] as usize).is_multiple_of(16));
    }

    #[test]
    fn x86_64_argstk_and_paramstk_i128_flush_r11_scratch_cache() {
        let mut sc = Scratch::default();
        // Force 4 live scratch values (filling tags 1=r8, 2=r9, 3=r10, 13=r11), then emit `OP_ARGSTK(TY_I128)`
        // which clobbers `r11` on x86_64 (`x86/table.rs:1390`), followed by consumers of all 4 values.
        let mut ops = vec![
            pro(256),
            prm(0, TY_I64, 16),
            kn(TY_I64, 24, 11),
            kn(TY_I64, 32, 22),
            kn(TY_I64, 40, 33),
            kn(TY_I64, 48, 44),
            op(OP_ADD, TY_I64, 56, 16, 24),
            op(OP_ADD, TY_I64, 64, 16, 32),
            op(OP_ADD, TY_I64, 72, 16, 40),
            op(OP_ADD, TY_I64, 80, 16, 48),
            // `OP_ARGSTK(TY_I128)` clobbers `r11` -> must act as Pass F barrier on x86_64!
            op(OP_ARGSTK, TY_I128, 0, 96, 0),
            op(OP_ADD, TY_I64, 112, 56, 64),
            op(OP_ADD, TY_I64, 120, 72, 80),
            op(OP_ADD, TY_I64, 128, 112, 120),
            reti(TY_I64, 128),
        ];
        let n = optimize_ops(&mut sc, &mut ops, &mut [], 0, false, true, true, None);
        let barrier = ops[1..n].iter().position(|o| o.code == OP_ARGSTK && o.ty == TY_I128).unwrap() + 1;
        // None of the ops AFTER `OP_ARGSTK(TY_I128)` may read a scratch tag (`1, 2, 3, 13`) produced BEFORE it.
        for o in &ops[barrier + 1..n] {
            if o.code == OP_ADD && (o.a == 56 || o.a == 72) {
                assert!(!is_scratch_tag(unpack_ca(o.flags)), "scratch tag leaked across OP_ARGSTK(I128): {o:?}");
                assert!(!is_scratch_tag(unpack_cb(o.flags)), "scratch tag leaked across OP_ARGSTK(I128): {o:?}");
            }
        }
    }

    #[test]
    fn pass_f_linear_backward_summary_matches_redef_self_update_and_store_idx() {
        let mut sc = Scratch::default();
        // Covers: self-updating `x = addi(x, 1)` (redefined in same BB), double read `add(x, x)`,
        // `OP_STORE_IDX` consuming `b` via `FD`, narrow `OP_ANDI` (`narrow_bitwise_direct_ok`), and live-out def.
        let mut ops = vec![
            pro(256),
            prm(0, TY_PTR, 16), // base ptr
            prm(1, TY_I64, 24), // idx
            prm(2, TY_I64, 32), // x
            prm(3, TY_I8, 40),  // narrow byte
            // Use `x` twice in one op, then redefine `x` in place (`redefined_in_bb = true` -> first def is `REG_ONLY_D`).
            op(OP_ADD, TY_I64, 48, 32, 32),
            op(OP_ADDI, TY_I64, 32, 32, 7),
            // Store `48` at `base[idx * 8]` (`OP_STORE_IDX` with `sub = 3`), reusing `idx` and `base`.
            opf(OP_STORE_IDX, TY_I64, 3, 16, 48, 24),
            // Narrow bitwise `OP_ANDI(TY_I8, 0x0F)` -> earns `FLAG_REG_ONLY_D` when sole read is cacheable.
            op(OP_ANDI, TY_I8, 41, 40, 0x0F),
            op(OP_ZEXT, TY_I64, 56, 41, 0),
            op(OP_ADD, TY_I64, 64, 32, 56),
            op(OP_ADD, TY_I64, 72, 64, 24),
            reti(TY_I64, 72),
        ];
        let n = optimize_ops(&mut sc, &mut ops, &mut [], 0, false, true, false, None);
        // `prm(2, TY_I64, 32)` is redefined in the same BB after cacheable reads -> must get `REG_ONLY_D`.
        let p_x = ops[1..n].iter().find(|o| o.code == OP_PARAM && o.d == 32).unwrap();
        assert_ne!(unpack_fd(p_x.flags), 0, "x param must be cached: {p_x:?}");
        assert_ne!(p_x.flags & FLAG_REG_ONLY_D, 0, "redefined x param must be REG_ONLY_D: {p_x:?}");
        // `OP_STORE_IDX` must get `FD` (for `idx`), `CA` (for `48` or forwarded), and `CB` (for `base`).
        let st = ops[1..n].iter().find(|o| o.code == OP_STORE_IDX).unwrap();
        assert!(is_scratch_tag(unpack_cb(st.flags)), "STORE_IDX base ptr must be cached in CB: {st:?}");
        assert!(is_scratch_tag(unpack_fd(st.flags)), "STORE_IDX idx must be cached in FD: {st:?}");
        // Narrow `OP_ANDI` with 1 cacheable `OP_ZEXT` read must earn `REG_ONLY_D`.
        let andi = ops[1..n].iter().find(|o| o.code == OP_ANDI).unwrap();
        assert!(is_scratch_tag(unpack_fd(andi.flags)), "narrow OP_ANDI must earn FD: {andi:?}");
        assert_ne!(andi.flags & FLAG_REG_ONLY_D, 0, "narrow OP_ANDI must earn REG_ONLY_D: {andi:?}");
    }

    #[test]
    fn pass_b_and_d2_fast_skip_preserves_frameless_leaf_and_dce() {
        let mut sc = Scratch::default();
        // Single-BB leaf with zero `OP_COPY`, zero `OP_CONST`, and zero `OP_ADDI`: triggers both the Pass B skip
        // and the Pass D2 (`pin_callee_saved_slots`) skip while still running DCE + Pass E/F + Pass G frameless leaf.
        let mut ops = vec![
            pro(128),
            prm(0, TY_I64, 16),
            prm(1, TY_I64, 24),
            op(OP_ADD, TY_I64, 32, 16, 24),
            op(OP_MUL, TY_I64, 40, 16, 24), // dead pure scalar op -> must still be DCE'd
            op(OP_SUB, TY_I64, 48, 32, 16),
            reti(TY_I64, 48),
        ];
        let n = optimize_ops(&mut sc, &mut ops, &mut [], 0, false, true, false, None);
        assert_eq!(ops[0].a, 0, "single-BB leaf must still promote to frameless (a == 0): {:?}", ops[0]);
        assert!(!ops[1..n].iter().any(|o| o.code == OP_MUL), "dead OP_MUL must still be DCE'd: {:?}", &ops[..n]);
        assert!(ops[1..n].iter().any(|o| o.code == OP_SUB), "live OP_SUB must remain: {:?}", &ops[..n]);
    }
}
