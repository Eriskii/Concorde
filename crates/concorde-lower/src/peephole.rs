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

/// Reusable per-shard / per-worker scratch buffers (zero per-function heap allocations).
#[derive(Default)]
pub struct Scratch {
    /// Current per-function generation for `slot_epoch`.
    epoch: u32,
    /// Per frame byte offset (`0..cap`): `slot_epoch[off] == epoch` means byte `off` was touched in this function.
    slot_epoch: Vec<u32>,
    /// `0` untouched, `1`/`2`/`4`/`8` clean single-width slot head, `0xFE` clean continuation byte, `0xFF` poisoned.
    slot_sz: Vec<u8>,
    /// Per clean slot head: function-wide read and write counts (zeroed on touch in Pass A).
    reads: Vec<u32>,
    writes: Vec<u32>,
    /// Current intra-BB generation for `copy_epoch` / `const_epoch` (O(1) reset per basic block).
    bb_epoch: u32,
    copy_epoch: Vec<u32>,
    copy_src: Vec<u32>,
    const_epoch: Vec<u32>,
    const_val: Vec<u64>,
    /// Active copy-prop destination slots in the current basic block (for O(active) invalidation on writes).
    copy_active: Vec<u32>,
    /// Per-BB pointer-offset tracking (`d = OP_ADDI(base, off)`) for folding into `OP_LOAD` / `OP_STORE`.
    addi_epoch: Vec<u32>,
    addi_base: Vec<u32>,
    addi_off: Vec<u32>,
    addi_active: Vec<u32>,
    /// Per-op basic-block head marker (`0..len`, includes fallthroughs after branches).
    is_head: Vec<bool>,
    /// Per-op explicit branch/landing-pad target marker (`0..len`, strictly from `block_first_ops`).
    is_target: Vec<bool>,
    /// Compaction index map (`0..=len`) for remapping `block_first_op`.
    remap: Vec<u32>,
    /// Reusable block-id and block-first-op scratch buffers for `optimize_and_prune_reachable`.
    fn_blocks: Vec<u32>,
    fn_block_ops: Vec<u32>,
    /// Reusable whole-function `x19..x22` pinning scratch buffers (zero per-function heap allocations).
    pin_bad: Vec<u32>,
    pin_cached: Vec<u32>,
    pin_seg: Vec<u32>,
    pin_bb0: Vec<u8>,
    pin_cands: Vec<(u32, u32, u8, bool)>,
}

impl Scratch {
    fn begin_fn(&mut self, max_off: usize, len: usize) {
        if self.slot_epoch.len() < max_off {
            let cap = max_off.next_power_of_two().min(MAX_SLOT_TABLE);
            self.slot_epoch.resize(cap, 0);
            self.slot_sz.resize(cap, 0);
            self.reads.resize(cap, 0);
            self.writes.resize(cap, 0);
            self.copy_epoch.resize(cap, 0);
            self.copy_src.resize(cap, 0);
            self.const_epoch.resize(cap, 0);
            self.const_val.resize(cap, 0);
            self.addi_epoch.resize(cap, 0);
            self.addi_base.resize(cap, 0);
            self.addi_off.resize(cap, 0);
            self.pin_bad.resize(cap, 0);
            self.pin_cached.resize(cap, 0);
            self.pin_seg.resize(cap, 0);
            self.pin_bb0.resize(cap, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.slot_epoch.fill(0);
            self.pin_bad.fill(0);
            self.epoch = 1;
        }
        self.is_head.clear();
        self.is_head.resize(len, false);
        self.is_target.clear();
        self.is_target.resize(len, false);
        self.copy_active.clear();
        self.addi_active.clear();
    }

    #[inline]
    fn begin_bb(&mut self) {
        self.bb_epoch = self.bb_epoch.wrapping_add(1);
        if self.bb_epoch == 0 {
            self.copy_epoch.fill(0);
            self.const_epoch.fill(0);
            self.addi_epoch.fill(0);
            self.bb_epoch = 1;
        }
        self.copy_active.clear();
        self.addi_active.clear();
    }

    #[inline]
    fn touch(&mut self, off: usize) {
        if self.slot_epoch[off] != self.epoch {
            self.slot_epoch[off] = self.epoch;
            self.slot_sz[off] = 0;
            self.reads[off] = 0;
            self.writes[off] = 0;
        }
    }

    #[inline]
    fn clean_size(&self, off: u32, max_off: usize) -> u8 {
        let i = off as usize;
        if i < max_off && self.slot_epoch[i] == self.epoch {
            let sz = self.slot_sz[i];
            if (1..=8).contains(&sz) { sz } else { 0 }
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
        while s > 0 && self.slot_epoch[s] == ep && self.slot_sz[s] == 0xFE {
            s -= 1;
        }
        let mut e = hi.min(max_off);
        while e < max_off && self.slot_epoch[e] == ep && self.slot_sz[e] == 0xFE {
            e += 1;
        }
        for k in s..e {
            self.slot_epoch[k] = ep;
            self.slot_sz[k] = 0xFF;
            self.reads[k] = 0;
            self.writes[k] = 0;
        }
    }
}

#[derive(Clone, Copy)]
struct Access {
    /// 0 = `op.d`, 1 = `op.a`, 2 = `op.b`.
    field: u8,
    size: u32,
    input: bool,
    lim: u32,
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

/// Zero-allocation slot operand descriptor matching `concorde_codegen::far::operands` exactly.
fn op_accesses(op: &Op) -> ([Access; 3], usize) {
    let z = Access { field: 0, size: 0, input: true, lim: 0 };
    let mut out = [z; 3];
    let t = tsz(op.ty);
    let sub = (op.flags & 7) as u8;
    let i = |field, size| Access { field, size, input: true, lim: reach(size) };
    let o = |field, size| Access { field, size, input: false, lim: reach(size) };
    let pair = |field, size| Access { field, size, input: false, lim: 4096 };
    let n = match op.code {
        OP_CONST | OP_GLOBALADDR | OP_FUNCADDR | OP_FRAMEADDR | OP_TLSADDR | OP_PARAMADDR => {
            out[0] = o(0, if op.code == OP_CONST { t } else { 8 });
            1
        }
        OP_COPY | OP_TRUNC => {
            out[0] = o(0, t);
            out[1] = i(1, t);
            2
        }
        OP_LOAD | OP_ATOMIC_LOAD => {
            out[0] = o(0, t);
            out[1] = i(1, 8);
            2
        }
        OP_LOAD_IDX => {
            out[0] = o(0, t);
            out[1] = i(1, 8);
            out[2] = i(2, 8);
            3
        }
        OP_STORE | OP_ATOMIC_STORE => {
            out[0] = i(0, 8);
            out[1] = i(1, t);
            2
        }
        OP_STORE_IDX => {
            out[0] = i(0, 8);
            out[1] = i(1, t);
            out[2] = i(2, 8);
            3
        }
        OP_MEMCPY => {
            out[0] = i(0, 8);
            out[1] = i(1, 8);
            2
        }
        OP_PTRIDX => {
            out[0] = o(0, 8);
            out[1] = i(1, 8);
            out[2] = i(2, 8);
            3
        }
        OP_ADD..=OP_SREM | OP_FADD..=OP_FDIV => {
            out[0] = o(0, t);
            out[1] = i(1, t);
            out[2] = i(2, t);
            3
        }
        OP_ADDI..=OP_ASHRI | OP_XORI | OP_NEG | OP_NOT | OP_FNEG | OP_FSQRT => {
            out[0] = o(0, t);
            out[1] = i(1, t);
            2
        }
        OP_ZEXT | OP_SEXT | OP_SITOFP | OP_UITOFP => {
            out[0] = o(0, t);
            out[1] = i(1, tsz(sub));
            2
        }
        OP_FPTOSI | OP_FPTOUI => {
            out[0] = o(0, t);
            out[1] = i(1, if sub == 0 { 4 } else { 8 });
            2
        }
        OP_FPEXT => {
            out[0] = o(0, 8);
            out[1] = i(1, 4);
            2
        }
        OP_FPTRUNC => {
            out[0] = o(0, 4);
            out[1] = i(1, 8);
            2
        }
        OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S if sub == 2 => {
            out[0] = o(0, t);
            out[1] = i(1, t);
            out[2] = i(2, t);
            3
        }
        OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S if sub == 3 => {
            out[0] = o(0, t);
            out[1] = i(1, t);
            2
        }
        OP_ADDOVF_U..=OP_MULOVF_S => {
            out[0] = pair(0, t + 1);
            out[1] = i(1, t);
            out[2] = i(2, t);
            3
        }
        OP_ICMP_EQ..=OP_ICMP_SLE if sub == 1 => {
            out[0] = o(0, 1);
            out[1] = i(1, t);
            2
        }
        OP_ICMP_EQ..=OP_ICMP_SLE | OP_FCMP_EQ..=OP_FCMP_GE => {
            out[0] = o(0, 1);
            out[1] = i(1, t);
            out[2] = i(2, t);
            3
        }
        OP_JMPNZ | OP_JMPZ => {
            out[0] = i(1, 1);
            1
        }
        OP_JMP_EQ..=OP_JMP_SLE if sub == 1 => {
            out[0] = i(1, t);
            1
        }
        OP_JMP_EQ..=OP_JMP_SLE => {
            out[0] = i(1, t);
            out[1] = i(2, t);
            2
        }
        OP_RETI => {
            out[0] = i(1, t);
            1
        }
        OP_PARAM | OP_PARAMF | OP_PARAMSTK | OP_RETVAL | OP_RETVALF => {
            out[0] = o(0, t);
            1
        }
        OP_ARG | OP_ARGS | OP_ARGF | OP_ARGSTK => {
            out[0] = i(1, t);
            1
        }
        OP_CALLIND | OP_TAILCALLIND | OP_VLD | OP_ZLD => {
            out[0] = i(1, 8);
            1
        }
        OP_VST | OP_ZST => {
            out[0] = i(0, 8);
            1
        }
        OP_ATOMIC_XCHG | OP_FETCH_ADD..=OP_FETCH_NAND => {
            out[0] = o(0, t);
            out[1] = i(1, 8);
            out[2] = i(2, t);
            3
        }
        OP_ATOMIC_CAS => {
            out[0] = pair(0, t + 1);
            out[1] = i(1, 8);
            out[2] = Access { field: 2, size: 2 * t, input: true, lim: 4096 };
            3
        }
        _ => 0,
    };
    (out, n)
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
fn fuse_ovf_jmp(sc: &mut Scratch, ops: &mut [Op], max_off: usize) {
    let len = ops.len();
    let has_cand = ops.iter().skip(1).any(|o| {
        matches!(o.code, OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S)
            && (o.flags & 7) == 0
            && matches!(o.ty, TY_I32 | TY_I64)
    });
    if !has_cand {
        return;
    }
    sc.reads[..max_off].fill(0);
    for op in ops.iter() {
        match op.code {
            OP_FRAMEADDR => {
                let lo = (op.a as usize).min(max_off);
                let hi = (op.a as usize).saturating_add(16).min(max_off);
                sc.reads[lo..hi].fill(255);
            }
            OP_COPYN => {
                let n = op.b.max(1) as usize;
                let d0 = (op.d as usize).min(max_off);
                let d1 = (op.d as usize).saturating_add(n).min(max_off);
                sc.reads[d0..d1].fill(255);
                let a0 = (op.a as usize).min(max_off);
                let a1 = (op.a as usize).saturating_add(n).min(max_off);
                sc.reads[a0..a1].fill(255);
            }
            _ => {}
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let lo = (slot_of(op, a.field) as usize).min(max_off);
            let hi = lo.saturating_add(a.size as usize).min(max_off);
            for k in lo..hi {
                sc.reads[k] = sc.reads[k].saturating_add(1);
            }
        }
    }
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
            || sc.reads[ovf_slot as usize] != 2
            || !op.d.is_multiple_of(sz)
            || op.d.saturating_add(sz) > reach(sz)
        {
            continue;
        }
        let next = ops[i + 1];
        if next.code != OP_JMPNZ || next.ty != TY_I8 || next.a != ovf_slot {
            continue;
        }
        ops[i].flags = (ops[i].flags & !7) | 2;
        let ovf_sub = match op.code {
            OP_ADDOVF_U => 0,
            OP_SUBOVF_U => 1,
            _ => 2,
        };
        ops[i + 1] = Op { code: OP_BR_OVF, ty: TY_I8, flags: ovf_sub, d: 0, a: 0, b: next.b };
    }
    sc.reads[..max_off].fill(0);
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
        if d1_sz == 0 || sc.reads[d1 as usize] != 1 {
            continue;
        }
        // Find the next non-NOP op in the SAME basic block (never cross a block head, even on a DCE'd NOP).
        let mut next = None;
        for j in (i + 1)..len {
            if sc.is_head[j] {
                break;
            }
            if ops[j].code != OP_NOP {
                next = Some(j);
                break;
            }
        }
        let Some(j) = next else { continue };
        // Fallthrough copy after `OP_ADDOVF/SUBOVF(sub=2|3); OP_BR_OVF panic_blk; dst = copy t`.
        let copy_idx = if is_scalar_ovf_op(&ops[i]) && ops[j].code == OP_BR_OVF {
            let mut k = None;
            for m in (j + 1)..len {
                if sc.is_target[m] {
                    break;
                }
                if ops[m].code != OP_NOP {
                    k = Some(m);
                    break;
                }
            }
            let Some(m) = k else { continue };
            if ops[m].code != OP_COPY || ops[m].a != d1 || ops[m].d == d1 {
                continue;
            }
            let d2 = ops[m].d;
            if sc.clean_size(d2, max_off) != d1_sz {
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
            if !block_traps_without_reading(ops, pb_start, d2) {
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
        if acc[0].size != d1_sz as u32
            || acc[0].size != tsz(ops[copy_idx].ty)
            || !d2.is_multiple_of(acc[0].size)
            || d2.saturating_add(acc[0].size) > acc[0].lim
        {
            continue;
        }
        ops[i].d = d2;
        ops[copy_idx] = NOP;
        sc.reads[d1 as usize] = 0;
        sc.writes[d1 as usize] = sc.writes[d1 as usize].saturating_sub(1);
        if ops[i].code == OP_COPY && ops[i].d == ops[i].a {
            ops[i] = NOP;
            let d2i = d2 as usize;
            if d2i < max_off {
                sc.reads[d2i] = sc.reads[d2i].saturating_sub(1);
                sc.writes[d2i] = sc.writes[d2i].saturating_sub(1);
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

/// Exact GPR `r0` store-to-load forwarding producer kind (`1` byte-clean `w0`, `2` half-clean `w0`, `3` zero-ext
/// `w0`, `4` `x0`, `0` ineligible), matching `concorde_codegen::cpu::tables::Tables::op_prod_kind`.
#[inline]
fn gpr_fwd_prod_kind(op: &Op) -> u8 {
    match op.code {
        OP_CONST | OP_COPY | OP_LOAD | OP_LOAD_IDX | OP_TRUNC => int_kind_1_4(op.ty),
        // Guard `OP_FRAMEADDR` with `a >= 1 << 24` because `FuncBuilder::finish` rewrites `op.flags = 1` on those.
        OP_FRAMEADDR => {
            if op.a < (1 << 24) { 4 } else { 0 }
        }
        OP_GLOBALADDR | OP_FUNCADDR | OP_PARAMADDR | OP_PTRIDX => 4,
        OP_ZEXT => match op.ty {
            TY_I16 => 2,
            TY_I32 => 3,
            TY_I64 => 4,
            _ => 0,
        },
        // `OP_SEXT` uses `ldrs* x0`, `OP_NOT` uses 64-bit `orn x0`: only `TY_I64` produces clean `prod == 4`.
        OP_SEXT | OP_NOT => {
            if op.ty == TY_I64 { 4 } else { 0 }
        }
        OP_ICMP_EQ..=OP_ICMP_SLE | OP_FCMP_EQ..=OP_FCMP_GE => 1,
        OP_ADD..=OP_SREM | OP_ADDI..=OP_ASHRI | OP_XORI | OP_NEG => match op.ty {
            TY_I32 => 3,
            TY_I64 => 4,
            _ => 0,
        },
        OP_ADDOVF_U | OP_ADDOVF_S | OP_SUBOVF_U | OP_SUBOVF_S if matches!(op.flags & 7, 2 | 3) => match op.ty {
            TY_I32 => 3,
            TY_I64 => 4,
            _ => 0,
        },
        OP_PARAM if (op.flags & 7) == 0 => {
            if matches!(op.ty, TY_I64 | TY_PTR) { 4 } else { 0 }
        }
        OP_RETVAL if (op.flags & 7) == 0 => {
            if matches!(op.ty, TY_I64 | TY_PTR) { 4 } else { 0 }
        }
        _ => 0,
    }
}

/// Exact GPR `fill_d_mov` cache producer kind (`1..=4`, `0` ineligible) for `FLAG_FD_SHIFT` (`x12..x15`, `x19..x26`)
/// and `FLAG_REG_ONLY_D`: extends `gpr_fwd_prod_kind` to ALL register-passed `OP_PARAM` `sub = 0..=7` and `OP_RETVAL`
/// (`sub = 0` for `TY_I8..=TY_I64 | TY_PTR`, `sub = 1` for `TY_I64` `x1`), matching `Tables::fill_d_mov` and
/// `cg_prelude.metal`.
#[inline]
fn gpr_fill_d_kind(op: &Op) -> u8 {
    if op.code == OP_PARAM && (op.flags & 7) <= 7 {
        return int_kind_1_4(op.ty);
    }
    if op.code == OP_RETVAL {
        let sub = op.flags & 7;
        if sub == 0 {
            return int_kind_1_4(op.ty);
        }
        if sub == 1 {
            return if op.ty == TY_I64 { 4 } else { 0 };
        }
        return 0;
    }
    gpr_fwd_prod_kind(op)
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
        | OP_ICMP_SLE | OP_JMP_SLT | OP_JMP_SLE => match op.ty {
            TY_I32 => 3,
            TY_I64 => 4,
            _ => 0,
        },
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
            let max_b = if op.ty == TY_I8 { 256u32 } else { 65536u32 };
            b < max_b && (b == 0 || (b & (b + 1)) == 0 || (b & (b - 1)) == 0)
        }
        OP_LSHRI => op.b < if op.ty == TY_I8 { 8 } else { 16 },
        _ => false,
    }
}

/// Whether `op` is an `OP_STORE_IDX` whose 3rd input (`op.b`, `TY_I64` index) can be served from `FD` (`pack_fd(k)`).
/// `OP_STORE_IDX` never writes a frame slot (`gpr_fill_d_kind == 0`), so `FD` is free to hold the cached index reg
/// (`1w` direct-reg `str` when `CA`, `CB`, and `FD` are all cached, or `mov x16, x{ri}` in stencil fallback).
#[inline]
fn store_idx_cons_fd_ok(op: &Op) -> bool {
    op.code == OP_STORE_IDX
        && matches!(op.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR)
        && {
            let sub = (op.flags & 7) as u8;
            sub == 0 || sub == TY_LOG2[op.ty as usize]
        }
}

/// Exact GPR `FLAG_CB_SHIFT` consumer `(kind, field)` (`field == 2` for `op.b`, `field == 0` for `OP_STORE` /
/// `OP_STORE_IDX` / `OP_ATOMIC_STORE` pointer `op.d`, `(0, 0)` ineligible), matching `Tables::cache_replacements`.
#[inline]
fn gpr_cons_b_kind(op: &Op) -> (u8, u8) {
    match op.code {
        OP_STORE | OP_STORE_IDX => (4, 0),
        OP_ATOMIC_STORE if op.ty != TY_I128 => (4, 0),
        OP_PTRIDX | OP_LOAD_IDX => (4, 2),
        OP_ADD | OP_SUB | OP_MUL | OP_AND | OP_OR | OP_XOR | OP_SHL | OP_LSHR | OP_UDIV | OP_UREM | OP_MULOVF_U => {
            let k = int_kind_1_4(op.ty);
            if k != 0 { (k, 2) } else { (0, 0) }
        }
        OP_ADDOVF_U | OP_SUBOVF_U if (op.flags & 7) != 3 => {
            let k = int_kind_1_4(op.ty);
            if k != 0 { (k, 2) } else { (0, 0) }
        }
        OP_ICMP_EQ | OP_ICMP_NE | OP_ICMP_ULT | OP_ICMP_ULE | OP_JMP_EQ | OP_JMP_NE | OP_JMP_ULT | OP_JMP_ULE
            if (op.flags & 7) == 0 =>
        {
            let k = int_kind_1_4(op.ty);
            if k != 0 { (k, 2) } else { (0, 0) }
        }
        OP_SDIV | OP_SREM | OP_ASHR | OP_MULOVF_S => match op.ty {
            TY_I32 => (3, 2),
            TY_I64 => (4, 2),
            _ => (0, 0),
        },
        OP_ADDOVF_S | OP_SUBOVF_S if (op.flags & 7) != 3 => match op.ty {
            TY_I32 => (3, 2),
            TY_I64 => (4, 2),
            _ => (0, 0),
        },
        OP_ICMP_SLT | OP_ICMP_SLE | OP_JMP_SLT | OP_JMP_SLE if (op.flags & 7) == 0 => match op.ty {
            TY_I32 => (3, 2),
            TY_I64 => (4, 2),
            _ => (0, 0),
        },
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
        let code = ops[i].code;
        if !(OP_ICMP_EQ..=OP_ICMP_SLE).contains(&code) || !matches!(ops[i].ty, TY_I8..=TY_I64 | TY_PTR) {
            continue;
        }
        let sub = ops[i].flags & 7;
        if sub > 1 {
            continue;
        }
        let d = ops[i].d;
        if sc.clean_size(d, max_off) != 1 || sc.reads[d as usize] != 1 {
            continue;
        }
        let mut next = None;
        for j in (i + 1)..len {
            if sc.is_head[j] {
                break;
            }
            if ops[j].code != OP_NOP {
                next = Some(j);
                break;
            }
        }
        let Some(j) = next else { continue };
        let jcode = ops[j].code;
        let (jmp_idx, zext_kill, jump_if_true, blk) = if matches!(jcode, OP_JMPNZ | OP_JMPZ) && ops[j].a == d {
            (j, None, jcode == OP_JMPNZ, ops[j].b)
        } else if jcode == OP_ZEXT
            && ops[j].ty == TY_I64
            && (ops[j].flags & 7) == TY_I8 as u16
            && ops[j].a == d
            && sc.clean_size(ops[j].d, max_off) == 8
            && sc.reads[ops[j].d as usize] == 1
        {
            // Fold `OP_ICMP_* -> OP_ZEXT(TY_I8 -> TY_I64) -> OP_JMP_EQ/NE sub=1 #0/#1` (emitted by branchless
            // 2-variant niche `Option<&T>` / `Option<NonNull<T>>` tag checks) directly into one `OP_JMP_*`.
            let z = ops[j].d;
            let mut next2 = None;
            for k in (j + 1)..len {
                if sc.is_head[k] {
                    break;
                }
                let kc = ops[k].code;
                if kc == OP_NOP
                    || (kc == OP_CONST
                        && sc.clean_size(ops[k].d, max_off) != 0
                        && sc.reads[ops[k].d as usize] == 0)
                {
                    continue;
                }
                next2 = Some(k);
                break;
            }
            let Some(k) = next2 else { continue };
            if !matches!(ops[k].code, OP_JMP_EQ | OP_JMP_NE)
                || (ops[k].flags & 7) != 1
                || ops[k].ty != TY_I64
                || ops[k].a != z
                || ops[k].b > 1
            {
                continue;
            }
            let jit = (ops[k].code == OP_JMP_EQ) == (ops[k].b == 1);
            (k, Some((j, z)), jit, ops[k].d)
        } else {
            continue;
        };
        let cmp_ty = if ops[i].ty == TY_PTR { TY_I64 } else { ops[i].ty };
        let (a, b) = (ops[i].a, ops[i].b);
        let (fused_code, mut fused_flags, lhs, mut rhs) = if sub == 1 {
            if jump_if_true {
                (OP_JMP_EQ + (code - OP_ICMP_EQ), 1u16, a, b)
            } else {
                match code {
                    OP_ICMP_EQ => (OP_JMP_NE, 1u16, a, b),
                    OP_ICMP_NE => (OP_JMP_EQ, 1u16, a, b),
                    _ => continue,
                }
            }
        } else if jump_if_true {
            (OP_JMP_EQ + (code - OP_ICMP_EQ), 0u16, a, b)
        } else {
            match code {
                OP_ICMP_EQ => (OP_JMP_NE, 0u16, a, b),
                OP_ICMP_NE => (OP_JMP_EQ, 0u16, a, b),
                OP_ICMP_ULT => (OP_JMP_ULE, 0u16, b, a),
                OP_ICMP_ULE => (OP_JMP_ULT, 0u16, b, a),
                OP_ICMP_SLT => (OP_JMP_SLE, 0u16, b, a),
                _ => (OP_JMP_SLT, 0u16, b, a),
            }
        };
        // If `OP_JMPZ` swapped a former LHS constant onto `rhs`, fold directly to `OP_JMP_* sub=1` so Pass C DCE
        // removes the `OP_CONST` (e.g. range patterns `lo <= x` -> `OP_JMP_ULT sub=1, x, #lo`).
        if fused_flags == 0
            && (rhs as usize) < max_off
            && sc.clean_size(rhs, max_off) == tsz(cmp_ty) as u8
            && sc.writes[rhs as usize] == 1
        {
            let mut k = i;
            while k > 1 {
                if sc.is_head[k] {
                    break;
                }
                k -= 1;
                if ops[k].code == OP_CONST
                    && ops[k].d == rhs
                    && matches!(ops[k].ty, TY_I8..=TY_I64 | TY_PTR)
                    && tsz(ops[k].ty) == tsz(cmp_ty)
                {
                    let v = ops[k].a as u64 | ((ops[k].b as u64) << 32);
                    if cmp_imm_ok(fused_code, cmp_ty, v) {
                        sc.reads[rhs as usize] = sc.reads[rhs as usize].saturating_sub(1);
                        fused_flags = 1;
                        rhs = v as u32;
                    }
                    break;
                }
            }
        }
        ops[i] = NOP;
        sc.reads[d as usize] = 0;
        sc.writes[d as usize] = sc.writes[d as usize].saturating_sub(1);
        if let Some((zi, z)) = zext_kill {
            ops[zi] = NOP;
            sc.reads[z as usize] = 0;
            sc.writes[z as usize] = sc.writes[z as usize].saturating_sub(1);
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
        if sc.clean_size(t, max_off) != 8 || sc.reads[t as usize] != 1 {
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
            if next.code == OP_LOAD
                && (next.flags & 7) == 0
                && next.a == t
                && next.b == 0
                && matches!(next.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_F32 | TY_F64 | TY_PTR)
            {
                ops[j] = Op { code: OP_LOAD_IDX, ty: next.ty, flags: sh, d: next.d, a: base, b: idx };
                ops[i] = NOP;
                sc.reads[t as usize] = 0;
                sc.writes[t as usize] = sc.writes[t as usize].saturating_sub(1);
                break;
            }
            if next.code == OP_STORE
                && (next.flags & 7) == 0
                && next.d == t
                && next.b == 0
                && next.a != t
                && matches!(next.ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_F32 | TY_F64 | TY_PTR)
            {
                ops[j] = Op { code: OP_STORE_IDX, ty: next.ty, flags: sh, d: base, a: next.a, b: idx };
                ops[i] = NOP;
                sc.reads[t as usize] = 0;
                sc.writes[t as usize] = sc.writes[t as usize].saturating_sub(1);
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
                    let s_end = s.saturating_add(a.size);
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
    let mut has_multi_bb = false;
    let mut worth_frame = false;
    let mut bb0_end = new_len;
    for (idx, op) in ops.iter().enumerate().take(new_len).skip(1) {
        if idx > 1 && sc.is_head[idx] {
            has_multi_bb = true;
            worth_frame = true;
            if sc.is_target[idx] && bb0_end == new_len {
                bb0_end = idx;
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
        // Straight-line padless calls (`op.b == 0`) do not branch locally, so post-call `OP_RETVAL` stays in the
        // entry dominator prefix `1..bb0_end` and earns `FLAG_REG_ONLY_D` (`1w` `mov r{pin}, r{0|1}`).
        if bb0_end == new_len
            && ends_bb(op.code)
            && !(matches!(op.code, OP_CALL | OP_CALLIND | OP_CALLEXT) && op.b == 0)
        {
            bb0_end = idx + 1;
        }
    }
    // Single-BB call-free pure scalar leaves stay framed=0 so Pass F (`x12..x14`) + Pass G promote them to 0-word leaves.
    if !worth_frame {
        return;
    }

    let ep = sc.epoch;
    sc.pin_cached[..max_off].fill(0);
    sc.pin_seg[..max_off].fill(0);
    sc.pin_bb0[..max_off].fill(0);
    let mut seg_id = 1u32;
    for (idx, op) in ops.iter().enumerate().take(new_len).skip(1) {
        if idx > 1 && sc.is_head[idx] {
            seg_id += 1;
        }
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
            if sc.pin_seg[si] == 0 {
                sc.pin_seg[si] = seg_id;
            } else if sc.pin_seg[si] != seg_id {
                sc.pin_seg[si] = u32::MAX;
            }
            let kind = match sz {
                1 => 1,
                2 => 2,
                4 => 3,
                8 => 4,
                _ => 0,
            };
            if !a.input {
                let is_scalar_d_write = op.code == OP_PARAM || op_writes_single_scalar_d(op);
                if a.field != 0
                    || !is_scalar_d_write
                    || gpr_fill_d_kind(op) != kind
                    || !aligned_and_in_reach(s, kind)
                {
                    sc.pin_bad[si] = ep;
                } else if idx < bb0_end && sc.pin_bb0[si] == 0 {
                    sc.pin_bb0[si] = 1;
                }
            } else if idx < bb0_end && sc.pin_bb0[si] == 0 {
                sc.pin_bb0[si] = 2;
            }
        }
        let cak = gpr_cons_a_kind(op);
        if cak != 0 {
            let s = op.a as usize;
            if s < max_off
                && sc.clean_size(op.a, max_off) == (1u8 << (cak - 1))
                && aligned_and_in_reach(op.a, cak)
            {
                sc.pin_cached[s] = sc.pin_cached[s].saturating_add(1);
            }
        }
        let (cbk, cbf) = gpr_cons_b_kind(op);
        if cbk != 0 {
            let b_slot = slot_of(op, cbf);
            let s = b_slot as usize;
            if s < max_off
                && sc.clean_size(b_slot, max_off) == (1u8 << (cbk - 1))
                && aligned_and_in_reach(b_slot, cbk)
            {
                sc.pin_cached[s] = sc.pin_cached[s].saturating_add(1);
            }
        }
        if store_idx_cons_fd_ok(op) {
            let s = op.b as usize;
            if s < max_off && sc.clean_size(op.b, max_off) == 8 && aligned_and_in_reach(op.b, 4) {
                sc.pin_cached[s] = sc.pin_cached[s].saturating_add(1);
            }
        }
        if op.code == OP_TLSADDR {
            seg_id += 1;
        }
    }

    let min_ops = if has_multi_bb { 3 } else { 4 };
    sc.pin_cands.clear();
    for s in 0..max_off {
        if sc.slot_epoch[s] != ep || sc.pin_bad[s] == ep || sc.pin_seg[s] != u32::MAX {
            continue;
        }
        let sz = sc.slot_sz[s];
        let kind = match sz {
            1 => 1u8,
            2 => 2,
            4 => 3,
            8 => 4,
            _ => continue,
        };
        let writes = sc.writes[s];
        let reads = sc.reads[s];
        let cached = sc.pin_cached[s];
        if writes == 0 || cached < 2 || writes.saturating_add(cached) < min_ops || !aligned_and_in_reach(s as u32, kind)
        {
            continue;
        }
        let reg_only = cached == reads && sc.pin_bb0[s] == 1;
        let score = cached.saturating_mul(2).saturating_add(if reg_only { writes } else { 0 });
        sc.pin_cands.push((score, s as u32, kind, reg_only));
    }
    if sc.pin_cands.is_empty() {
        return;
    }
    sc.pin_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let n_pin = sc.pin_cands.len().min(PIN_TAGS.len());
    let mut pinned = [(u32::MAX, 0u8, false); 8];
    for i in 0..n_pin {
        let (_, slot, kind, reg_only) = sc.pin_cands[i];
        pinned[i] = (slot, kind, reg_only);
    }

    let ret_sub: u16 = match n_pin {
        1..=2 => {
            ops[0].a = old_a + 16;
            if ops[0].a < 4096 {
                ops[0].ty = TY_I64;
                ops[0].flags = 5;
            } else {
                ops[0].ty = TY_PTR;
                ops[0].flags = 3;
            }
            2
        }
        3..=4 => {
            ops[0].a = old_a + 32;
            ops[0].ty = TY_I64;
            ops[0].flags = if ops[0].a < 4096 { 6 } else { 7 };
            3
        }
        5..=6 => {
            ops[0].a = old_a + 48;
            ops[0].ty = TY_PTR;
            ops[0].flags = if ops[0].a < 4096 { 5 } else { 4 };
            4
        }
        _ => {
            ops[0].a = old_a + 64;
            ops[0].ty = TY_PTR;
            ops[0].flags = if ops[0].a < 4096 { 6 } else { 7 };
            5
        }
    };

    for op in &mut ops[1..new_len] {
        if matches!(op.code, OP_RET | OP_RETI) {
            op.flags = (op.flags & !7) | ret_sub;
        }
        let cak = gpr_cons_a_kind(op);
        if cak != 0 {
            let a_slot = op.a;
            for (idx, &(slot, kind, _)) in pinned.iter().enumerate().take(n_pin) {
                if slot == a_slot && kind == cak {
                    op.flags |= pack_ca(PIN_TAGS[idx]);
                    break;
                }
            }
        }
        let (cbk, cbf) = gpr_cons_b_kind(op);
        if cbk != 0 {
            let b_slot = slot_of(op, cbf);
            for (idx, &(slot, kind, _)) in pinned.iter().enumerate().take(n_pin) {
                if slot == b_slot && kind == cbk {
                    op.flags |= pack_cb(PIN_TAGS[idx]);
                    break;
                }
            }
        }
        if store_idx_cons_fd_ok(op) {
            let b_slot = op.b;
            for (idx, &(slot, kind, _)) in pinned.iter().enumerate().take(n_pin) {
                if slot == b_slot && kind == 4 {
                    op.flags |= pack_fd(PIN_TAGS[idx]);
                    break;
                }
            }
        }
        if op.code == OP_PARAM || op_writes_single_scalar_d(op) {
            let d_slot = op.d;
            for (idx, &(slot, kind, reg_only)) in pinned.iter().enumerate().take(n_pin) {
                if slot == d_slot && gpr_fill_d_kind(op) == kind {
                    op.flags |= pack_fd(PIN_TAGS[idx]);
                    if reg_only {
                        op.flags |= FLAG_REG_ONLY_D;
                    }
                    break;
                }
            }
        }
    }
}

/// Promotes a 100% register-only leaf function (`0` stack writes, `0` stack reads, no calls/stack-ops, using only
/// caller-saved `x12..x15` `k in SCRATCH_TAGS` + `OP_PARAM 0..=7`) to frameless execution: `OP_PROLOGUE(sub=4)` (`0`
/// words) and `OP_RET`/`OP_RETI(sub=1)` (`1`-word `ret` / `2`-word `ldv+ret`).
fn promote_frameless_leaf(ops: &mut [Op], is_head: &[bool], new_len: usize, max_off: usize, after_b_finish: bool) {
    if new_len < 2 || ops[0].code != OP_PROLOGUE || (ops[0].flags & 7) != 0 {
        return;
    }
    // Before `FuncBuilder::finish`, guard frame size so `finish` cannot overwrite `flags = 4` with a stack probe.
    if !after_b_finish && (max_off >= 8192 || new_len > 64) {
        return;
    }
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
            OP_PARAM => (op.flags & 7) <= 7,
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

/// Collects the distinct block ids referenced by branch or landing-pad ops in `ops`.
fn collect_referenced_blocks(ops: &[Op], out: &mut Vec<u32>) {
    out.clear();
    for op in ops {
        match op.code {
            OP_BR => out.push(op.a),
            OP_JMPNZ | OP_JMPZ | OP_BR_OVF => out.push(op.b),
            OP_JMP_EQ..=OP_JMP_SLE => out.push(op.d),
            OP_CALL | OP_CALLIND | OP_CALLEXT if op.b & !LPAD_CATCH != 0 => {
                out.push((op.b & !LPAD_CATCH) - 1);
            }
            _ => {}
        }
    }
    out.sort_unstable();
    out.dedup();
}

/// Pure slice implementation of whole-program bottom-up `nounwind` LSDA pruning (unit-testable without `MetalContext`).
#[cfg(test)]
pub(crate) fn prune_nounwind_lsdas_slice(ops: &mut [Op], plan: &mut Funcs) -> usize {
    let n_ops = ops.len();
    let nf = plan.starts.len();
    if nf == 0 || !plan.live.iter().zip(&plan.pads).any(|(&l, &p)| l && p) {
        return 0;
    }

    let mut may_unwind = vec![false; nf];
    let mut worklist: Vec<usize> = Vec::new();
    let mut edges: Vec<(u32, u32)> = Vec::new();
    let mut fn_callees: Vec<u32> = Vec::new();

    for r in 0..nf {
        if !plan.live[r] {
            continue;
        }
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
            may_unwind[r] = true;
            worklist.push(r);
        } else if !fn_callees.is_empty() {
            fn_callees.sort_unstable();
            fn_callees.dedup();
            for &cr in &fn_callees {
                edges.push((cr, r as u32));
            }
        }
    }

    // Build flat CSR reverse call graph `(callee -> callers)` with zero hash maps.
    let mut rev_off = vec![0u32; nf + 1];
    for &(callee, _) in &edges {
        rev_off[callee as usize + 1] += 1;
    }
    for i in 0..nf {
        rev_off[i + 1] += rev_off[i];
    }
    let mut cur = rev_off[..nf].to_vec();
    let mut rev_callers = vec![0u32; edges.len()];
    for &(callee, caller) in &edges {
        let idx = cur[callee as usize] as usize;
        rev_callers[idx] = caller;
        cur[callee as usize] += 1;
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

    let mut pruned = 0usize;
    for r in 0..nf {
        if !plan.live[r] || !plan.pads[r] {
            continue;
        }
        let s = plan.starts[r] as usize;
        let e = plan.end(r, n_ops) as usize;
        let mut still_has_pad = false;
        for op in &mut ops[s..e] {
            if op.b & !LPAD_CATCH == 0 {
                continue;
            }
            match op.code {
                OP_CALL => {
                    let cr = plan.of_id.get(op.a as usize).copied().unwrap_or(u32::MAX);
                    if cr != u32::MAX && (cr as usize) < nf && !may_unwind[cr as usize] {
                        op.b = 0;
                    } else {
                        still_has_pad = true;
                    }
                }
                OP_CALLIND | OP_CALLEXT => {
                    still_has_pad = true;
                }
                _ => {}
            }
        }
        if !still_has_pad {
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
                fn_callees.sort_unstable();
                fn_callees.dedup();
                for &cr in &fn_callees {
                    edges.push((cr, r as u32));
                }
            }
        }
    };

    const SCAN_CHUNK: usize = 128;
    let pool = concorde_cpu::shared_pool();
    let (intr, edge_chunks) = if live_rs.len() <= SCAN_CHUNK * 2 || pool.threads() <= 1 {
        let mut intr = Vec::new();
        let mut edges = Vec::new();
        scan_slice(&live_rs, &mut intr, &mut edges);
        (intr, vec![edges])
    } else {
        let next = AtomicUsize::new(0);
        let acc = Mutex::new((Vec::<usize>::new(), Vec::<Vec<(u32, u32)>>::new()));
        pool.run(&|_| {
            let mut my_intr = Vec::new();
            let mut my_edges = Vec::new();
            loop {
                let lo = next.fetch_add(SCAN_CHUNK, Ordering::Relaxed);
                if lo >= live_rs.len() {
                    break;
                }
                let hi = (lo + SCAN_CHUNK).min(live_rs.len());
                scan_slice(&live_rs[lo..hi], &mut my_intr, &mut my_edges);
            }
            let mut g = acc.lock().unwrap_or_else(|e| e.into_inner());
            g.0.extend(my_intr);
            if !my_edges.is_empty() {
                g.1.push(my_edges);
            }
        });
        acc.into_inner().unwrap_or_else(|e| e.into_inner())
    };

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

    let todo: Vec<(usize, bool, bool)> = {
        let ops = &m.ops.as_slice()[..n_ops];
        (0..nf)
            .filter_map(|r| {
                if !plan.live[r] {
                    return None;
                }
                let s = plan.starts[r] as usize;
                let e = plan.end(r, n_ops) as usize;
                let strip_pads = has_may_unwind && plan.pads[r];
                let run_peep = do_peephole && s < e && ops[s].code == OP_PROLOGUE && ops[s].d == 1;
                (strip_pads || run_peep).then_some((r, strip_pads, run_peep))
            })
            .collect()
    };
    if todo.is_empty() {
        return;
    }

    let ops_ptr = OpsPtr(m.ops.as_mut_slice().as_mut_ptr());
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
                     meta_updates: &mut Vec<(usize, u32, bool)>| {
        for &(r, strip_pads, run_peep) in &todo[lo..hi] {
            let s = starts[r] as usize;
            let e = end_of(r);
            // SAFETY: live functions' `[s, e)` ranges in `plan.starts` are strictly sorted and non-overlapping.
            let fops = unsafe { std::slice::from_raw_parts_mut(ops_ptr.p().add(s), e - s) };
            let mut still_has_pad = false;
            if strip_pads {
                for op in fops.iter_mut() {
                    if op.b & !LPAD_CATCH == 0 {
                        continue;
                    }
                    match op.code {
                        OP_CALL => {
                            let cr = of_id.get(op.a as usize).copied().unwrap_or(u32::MAX);
                            if cr != u32::MAX && (cr as usize) < nf && !may_unwind_ref[cr as usize] {
                                op.b = 0;
                            } else {
                                still_has_pad = true;
                            }
                        }
                        OP_CALLIND | OP_CALLEXT => still_has_pad = true,
                        _ => {}
                    }
                }
                if !run_peep {
                    if !still_has_pad {
                        meta_updates.push((r, u32::MAX, false));
                    }
                    continue;
                }
            }
            fops[0].d = 0;
            if fops.len() <= 2 {
                if strip_pads && !still_has_pad {
                    meta_updates.push((r, u32::MAX, false));
                }
                continue;
            }
            let old_b: i64 = fops.iter().map(|o| op_bound(o) as i64).sum();
            collect_referenced_blocks(fops, &mut sc.fn_blocks);
            sc.fn_block_ops.clear();
            for &bid in &sc.fn_blocks {
                sc.fn_block_ops.push(bfo.get(bid as usize).copied().unwrap_or(u32::MAX));
            }
            let mut fn_block_ops = std::mem::take(&mut sc.fn_block_ops);
            let new_len = optimize_ops(sc, fops, &mut fn_block_ops, s, unlimited, true);
            if new_len < fops.len() {
                fops[new_len..].fill(NOP);
            }
            let (new_words, new_pads) = concorde_codegen::unwind::measure_fn_words_and_pads(&fops[..new_len]);
            *delta += new_words as i64 - old_b;
            for (&bid, &new_op) in sc.fn_blocks.iter().zip(&fn_block_ops) {
                if let Some(&old_op) = bfo.get(bid as usize)
                    && new_op != old_op
                {
                    b_updates.push((bid, new_op));
                }
            }
            sc.fn_block_ops = fn_block_ops;
            meta_updates.push((r, new_words, new_pads));
        }
    };

    const CHUNK: usize = 32;
    let pool = concorde_cpu::shared_pool();
    let (total_delta, all_updates, all_meta) = if todo.len() <= CHUNK || pool.threads() <= 1 {
        let mut sc = Scratch::default();
        let mut d = 0i64;
        let mut u = Vec::new();
        let mut mu = Vec::new();
        run_range(&mut sc, 0, todo.len(), &mut d, &mut u, &mut mu);
        (d, vec![u], vec![mu])
    } else {
        let next = AtomicUsize::new(0);
        let acc = Mutex::new((0i64, Vec::<Vec<(u32, u32)>>::new(), Vec::<Vec<(usize, u32, bool)>>::new()));
        pool.run(&|_| {
            let mut sc = Scratch::default();
            let mut my_delta = 0i64;
            let mut my_updates = Vec::new();
            let mut my_meta = Vec::new();
            loop {
                let lo = next.fetch_add(CHUNK, Ordering::Relaxed);
                if lo >= todo.len() {
                    break;
                }
                let hi = (lo + CHUNK).min(todo.len());
                run_range(&mut sc, lo, hi, &mut my_delta, &mut my_updates, &mut my_meta);
            }
            let mut g = acc.lock().unwrap_or_else(|e| e.into_inner());
            g.0 += my_delta;
            if !my_updates.is_empty() {
                g.1.push(my_updates);
            }
            if !my_meta.is_empty() {
                g.2.push(my_meta);
            }
        });
        acc.into_inner().unwrap_or_else(|e| e.into_inner())
    };

    let bfo_mut = m.block_first_op.as_mut_slice();
    for chunk in all_updates {
        for (bid, new_op) in chunk {
            bfo_mut[bid as usize] = new_op;
        }
    }
    for chunk in &all_meta {
        for &(r, new_words, new_pads) in chunk {
            if new_words != u32::MAX {
                plan.words[r] = new_words;
            }
            plan.pads[r] = new_pads;
        }
    }
    if let Some(ms) = m.measured.as_mut() {
        for chunk in &all_meta {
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

/// Pure slice implementation of Passes A–G (unit-testable without `MetalContext`); returns compacted `new_len`.
pub(crate) fn optimize_ops(
    sc: &mut Scratch,
    ops: &mut [Op],
    block_first_ops: &mut [u32],
    fn_start: usize,
    unlimited: bool,
    after_b_finish: bool,
) -> usize {
    let len = ops.len();
    if len <= 2 || (!unlimited && len > NORMAL_MAX_OPS) {
        return len;
    }

    // --- Pass A: Find direct scalar slot ceiling, mark BB heads, classify clean vs poisoned slots ---
    let mut max_off = 0usize;
    for op in ops.iter() {
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let off = slot_of(op, a.field) as usize;
            if off < MAX_SLOT_TABLE {
                max_off = max_off.max(off.saturating_add(a.size as usize).min(MAX_SLOT_TABLE));
            }
        }
    }
    if max_off == 0 {
        return len;
    }
    sc.begin_fn(max_off, len);
    sc.is_head[0] = true;
    for &b in block_first_ops.iter() {
        let bi = b as usize;
        if bi >= fn_start && bi < fn_start + len {
            sc.is_head[bi - fn_start] = true;
            sc.is_target[bi - fn_start] = true;
        }
    }
    // Pass A0: fuse checked `OP_ADDOVF/SUBOVF(sub=0)` + `OP_JMPNZ` -> scalar-dest `sub=2` + `OP_BR_OVF` before Pass A.
    fuse_ovf_jmp(sc, ops, max_off);
    let ep = sc.epoch;
    for (i, op) in ops.iter().enumerate() {
        if i + 1 < len && ends_bb(op.code) {
            sc.is_head[i + 1] = true;
        }
        match op.code {
            OP_FRAMEADDR => {
                // `Base::Fr` objects are <= 32 B (`place.rs`); conservatively poison `[a, a+32)`.
                let lo = op.a as usize;
                sc.poison_range(lo, lo.saturating_add(32), max_off);
            }
            OP_COPYN => {
                let n = op.b.max(1) as usize;
                let d = op.d as usize;
                let a = op.a as usize;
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
            let cur = sc.slot_sz[off];
            if cur == sz as u8 {
                // Exact same clean width as prior accesses.
            } else if cur == 0 && (off + 1..off + sz).all(|k| sc.slot_epoch[k] != ep || sc.slot_sz[k] == 0) {
                sc.slot_sz[off] = sz as u8;
                for k in off + 1..off + sz {
                    sc.slot_epoch[k] = ep;
                    sc.slot_sz[k] = 0xFE;
                    sc.reads[k] = 0;
                    sc.writes[k] = 0;
                }
            } else {
                sc.poison_range(off, off + sz, max_off);
            }
            if a.input {
                sc.reads[off] = sc.reads[off].saturating_add(1);
            }
        }
    }
    // Pre-copy-prop destination coalescing so loop updates (`tmp = addi i, 1; i = copy tmp; cmp i, n`) coalesce
    // directly into `i = addi i, 1` before copy-prop forwards `i -> tmp` into subsequent uses in the same BB.
    coalesce_dest_copies(sc, ops, block_first_ops, fn_start, max_off);

    // --- Pass B: Intra-BB copy propagation + `OP_CONST` -> immediate arithmetic, pow2 strength reduction & const-branch folding ---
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
            }
            continue;
        }
        // Rewrite read operands through `copy_src`.
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            if a.input {
                let s = slot_of(op, a.field) as usize;
                if s < max_off && sc.copy_epoch[s] == bb_ep {
                    let csz = sc.slot_sz[s] as u32;
                    let src = sc.copy_src[s];
                    if csz == a.size && src.is_multiple_of(a.size) && src + a.size <= a.lim {
                        *slot_mut(op, a.field) = src;
                    }
                }
            }
        }
        // Self-copy collapses immediately to `OP_NOP`.
        if op.code == OP_COPY && op.d == op.a {
            *op = NOP;
            continue;
        }
        // Fold intra-BB `p1 = OP_ADDI(base, off1)` directly into `OP_LOAD [p1 + off2]` / `OP_STORE [p1 + off2]`.
        if op.code == OP_LOAD {
            let pi = op.a as usize;
            if pi < max_off && sc.addi_epoch[pi] == bb_ep {
                let base = sc.addi_base[pi];
                let new_off = (op.b as u64).saturating_add(sc.addi_off[pi] as u64);
                if base.is_multiple_of(8) && base + 8 <= reach(8) && load_store_off_ok(op.ty, new_off) {
                    op.a = base;
                    op.b = new_off as u32;
                }
            }
        } else if op.code == OP_STORE {
            let pi = op.d as usize;
            if pi < max_off && sc.addi_epoch[pi] == bb_ep {
                let base = sc.addi_base[pi];
                let new_off = (op.b as u64).saturating_add(sc.addi_off[pi] as u64);
                if base.is_multiple_of(8) && base + 8 <= reach(8) && load_store_off_ok(op.ty, new_off) {
                    op.d = base;
                    op.b = new_off as u32;
                }
            }
        }
        // Fold `OP_CONST` into immediate arithmetic/shift/compare forms (`TY_I8..=TY_I64 | TY_PTR`).
        if matches!(op.ty, TY_I8..=TY_I64 | TY_PTR) {
            let sz = tsz(op.ty) as u8;
            let get_const = |s: u32| -> Option<u64> {
                let si = s as usize;
                (si < max_off && sc.const_epoch[si] == bb_ep && sc.slot_sz[si] == sz).then(|| sc.const_val[si])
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
                    let mask = if sz >= 8 { u64::MAX } else { (1u64 << (sz * 8)) - 1 };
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
                    let bits = (sz as u64) * 8;
                    if let Some(v) = get_const(op.b).filter(|&v| v < bits) {
                        if v == 0 {
                            *op = if op.d == op.a {
                                NOP
                            } else {
                                Op { code: OP_COPY, ty: op.ty, flags: 0, d: op.d, a: op.a, b: 0 }
                            };
                        } else {
                            let code = match op.code {
                                OP_SHL => OP_SHLI,
                                OP_LSHR => OP_LSHRI,
                                _ => OP_ASHRI,
                            };
                            *op = Op { code, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v as u32 };
                        }
                    }
                }
                OP_UDIV if op.ty != TY_PTR => {
                    let mask = if sz >= 8 { u64::MAX } else { (1u64 << (sz * 8)) - 1 };
                    if let Some(v) = get_const(op.b).map(|x| x & mask).filter(|&v| v > 0 && v.is_power_of_two()) {
                        *op = if v == 1 {
                            if op.d == op.a {
                                NOP
                            } else {
                                Op { code: OP_COPY, ty: op.ty, flags: 0, d: op.d, a: op.a, b: 0 }
                            }
                        } else {
                            Op { code: OP_LSHRI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: v.trailing_zeros() }
                        };
                    }
                }
                OP_UREM if op.ty != TY_PTR => {
                    let mask = if sz >= 8 { u64::MAX } else { (1u64 << (sz * 8)) - 1 };
                    if let Some(v) = get_const(op.b).map(|x| x & mask).filter(|&v| v > 0 && v.is_power_of_two()) {
                        if v == 1 {
                            *op = Op { code: OP_CONST, ty: op.ty, flags: 0, d: op.d, a: 0, b: 0 };
                        } else if v - 1 < 65536 {
                            *op = Op { code: OP_ANDI, ty: op.ty, flags: 0, d: op.d, a: op.a, b: (v - 1) as u32 };
                        }
                    }
                }
                OP_MUL if op.ty != TY_PTR => {
                    let mask = if sz >= 8 { u64::MAX } else { (1u64 << (sz * 8)) - 1 };
                    let pow2 = get_const(op.b)
                        .map(|x| (x & mask, op.a))
                        .filter(|&(v, _)| v == 0 || v.is_power_of_two())
                        .or_else(|| {
                            get_const(op.a)
                                .map(|x| (x & mask, op.b))
                                .filter(|&(v, _)| v == 0 || v.is_power_of_two())
                        });
                    if let Some((v, other)) = pow2 {
                        *op = if v == 0 {
                            Op { code: OP_CONST, ty: op.ty, flags: 0, d: op.d, a: 0, b: 0 }
                        } else if v == 1 {
                            if op.d == other {
                                NOP
                            } else {
                                Op { code: OP_COPY, ty: op.ty, flags: 0, d: op.d, a: other, b: 0 }
                            }
                        } else {
                            Op { code: OP_SHLI, ty: op.ty, flags: 0, d: op.d, a: other, b: v.trailing_zeros() }
                        };
                    }
                }
                OP_ICMP_EQ..=OP_ICMP_SLE | OP_JMP_EQ..=OP_JMP_SLE if matches!(op.flags & 7, 0 | 1) => {
                    let is_imm = (op.flags & 7) == 1;
                    let is_jmp = op.code >= OP_JMP_EQ;
                    let kind = if is_jmp { op.code - OP_JMP_EQ } else { op.code - OP_ICMP_EQ };
                    let va = get_const(op.a);
                    let vb = if is_imm { Some(op.b as u64) } else { get_const(op.b) };
                    if let (Some(va), Some(vb)) = (va, vb) {
                        let res = eval_const_cmp(kind, op.ty, va, vb, is_imm);
                        if is_jmp {
                            if res {
                                *op = Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: op.d, b: 0 };
                                dead_tail = true;
                            } else {
                                *op = NOP;
                                if i + 1 < len && !sc.is_target[i + 1] {
                                    sc.is_head[i + 1] = false;
                                }
                            }
                        } else {
                            *op = Op { code: OP_CONST, ty: TY_I8, flags: 0, d: op.d, a: res as u32, b: 0 };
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
                        let taken = if op.code == OP_JMPZ { (va & 0xff) == 0 } else { (va & 0xff) != 0 };
                        if taken {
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
                OP_ADDOVF_U | OP_ADDOVF_S if (op.flags & 7) == 2 && matches!(op.ty, TY_I32 | TY_I64) => {
                    if let Some(v) = get_const(op.b).filter(|&v| v < 4096) {
                        op.flags = (op.flags & !7) | 3;
                        op.b = v as u32;
                    } else if let Some(v) = get_const(op.a).filter(|&v| v < 4096) {
                        op.a = op.b;
                        op.b = v as u32;
                        op.flags = (op.flags & !7) | 3;
                    }
                }
                OP_SUBOVF_U | OP_SUBOVF_S if (op.flags & 7) == 2 && matches!(op.ty, TY_I32 | TY_I64) => {
                    if let Some(v) = get_const(op.b).filter(|&v| v < 4096) {
                        op.flags = (op.flags & !7) | 3;
                        op.b = v as u32;
                    }
                }
                _ => {}
            }
        }
        // Invalidate overwritten slots.
        let (acc2, n2) = op_accesses(op);
        for a in &acc2[..n2] {
            if !a.input {
                let w = slot_of(op, a.field);
                let wi = w as usize;
                if wi < max_off {
                    sc.copy_epoch[wi] = 0;
                    sc.const_epoch[wi] = 0;
                    sc.addi_epoch[wi] = 0;
                }
                sc.copy_active.retain(|&k| {
                    let ki = k as usize;
                    if sc.copy_epoch[ki] != bb_ep {
                        false
                    } else if sc.copy_src[ki] == w {
                        sc.copy_epoch[ki] = 0;
                        false
                    } else {
                        true
                    }
                });
                sc.addi_active.retain(|&k| {
                    let ki = k as usize;
                    if sc.addi_epoch[ki] != bb_ep {
                        false
                    } else if sc.addi_base[ki] == w {
                        sc.addi_epoch[ki] = 0;
                        false
                    } else {
                        true
                    }
                });
            }
        }
        // Record new intra-BB copy / constant / pointer-offset facts on clean scalar slots.
        if op.code == OP_COPY && op.d != op.a {
            let dsz = sc.clean_size(op.d, max_off);
            if dsz != 0 && sc.clean_size(op.a, max_off) == dsz {
                let di = op.d as usize;
                let ai = op.a as usize;
                if sc.copy_epoch[di] != bb_ep {
                    sc.copy_active.push(op.d);
                }
                sc.copy_epoch[di] = bb_ep;
                sc.copy_src[di] = op.a;
                if sc.const_epoch[ai] == bb_ep {
                    sc.const_epoch[di] = bb_ep;
                    sc.const_val[di] = sc.const_val[ai];
                }
                if dsz == 8 && sc.addi_epoch[ai] == bb_ep {
                    if sc.addi_epoch[di] != bb_ep {
                        sc.addi_active.push(op.d);
                    }
                    sc.addi_epoch[di] = bb_ep;
                    sc.addi_base[di] = sc.addi_base[ai];
                    sc.addi_off[di] = sc.addi_off[ai];
                }
            }
        } else if op.code == OP_CONST && matches!(op.ty, TY_I8..=TY_I64 | TY_PTR) {
            let dsz = sc.clean_size(op.d, max_off);
            if dsz != 0 && dsz == tsz(op.ty) as u8 {
                let di = op.d as usize;
                sc.const_epoch[di] = bb_ep;
                sc.const_val[di] = op.a as u64 | ((op.b as u64) << 32);
            }
        } else if op.code == OP_ADDI && matches!(op.ty, TY_I64 | TY_PTR) && op.d != op.a {
            if sc.clean_size(op.d, max_off) == 8 && sc.clean_size(op.a, max_off) == 8 {
                let di = op.d as usize;
                let ai = op.a as usize;
                let (base, off) = if sc.addi_epoch[ai] == bb_ep {
                    match sc.addi_off[ai].checked_add(op.b) {
                        Some(sum) => (sc.addi_base[ai], sum),
                        None => (op.a, op.b),
                    }
                } else {
                    (op.a, op.b)
                };
                if base != op.d {
                    if sc.addi_epoch[di] != bb_ep {
                        sc.addi_active.push(op.d);
                    }
                    sc.addi_epoch[di] = bb_ep;
                    sc.addi_base[di] = base;
                    sc.addi_off[di] = off;
                }
            }
        }
    }

    // --- Pass C: Exact read/write counts + backward pure-scalar DCE + destination copy coalescing ---
    sc.reads[..max_off].fill(0);
    sc.writes[..max_off].fill(0);
    for op in ops.iter().skip(1) {
        if op.code == OP_NOP {
            continue;
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            let s = slot_of(op, a.field) as usize;
            if s < max_off {
                if a.input {
                    sc.reads[s] = sc.reads[s].saturating_add(1);
                } else {
                    sc.writes[s] = sc.writes[s].saturating_add(1);
                }
            }
        }
    }
    // Fuse `OP_ICMP_*` + `OP_JMPZ`/`OP_JMPNZ` (incl. `sub=1` `#imm12` and swapped LHS constants) and
    // `OP_PTRIDX` + `OP_LOAD`/`OP_STORE` -> `OP_LOAD_IDX`/`OP_STORE_IDX` BEFORE backward DCE so dead intermediates
    // compact out too.
    coalesce_dest_copies(sc, ops, block_first_ops, fn_start, max_off);
    fuse_icmp_jmp(sc, ops, max_off);
    fuse_ptridx_mem(sc, ops, max_off);
    // Backward pure-scalar DCE.
    for i in (1..len).rev() {
        let op = ops[i];
        if !is_pure_scalar_def(&op) || sc.clean_size(op.d, max_off) == 0 {
            continue;
        }
        let di = op.d as usize;
        if sc.reads[di] == 0 {
            let (acc, n) = op_accesses(&op);
            for a in &acc[..n] {
                if a.input {
                    let s = slot_of(&op, a.field) as usize;
                    if s < max_off {
                        sc.reads[s] = sc.reads[s].saturating_sub(1);
                    }
                }
            }
            sc.writes[di] = sc.writes[di].saturating_sub(1);
            ops[i] = NOP;
        }
    }
    // Second coalescing sweep for any `t = expr; dst = copy t` pairs newly exposed by DCE.
    coalesce_dest_copies(sc, ops, block_first_ops, fn_start, max_off);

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
        sc.is_head[0] = true;
        for &b in block_first_ops.iter() {
            let bi = b as usize;
            if bi >= fn_start && bi < fn_start + w {
                sc.is_head[bi - fn_start] = true;
                sc.is_target[bi - fn_start] = true;
            }
        }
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

    // --- Pass D2: Whole-function callee-saved `x19..x26` (`k in PIN_TAGS`) pinning ---
    pin_callee_saved_slots(sc, ops, new_len, max_off, unlimited, after_b_finish);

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
        if sc.clean_size(d, max_off) != 0 && sc.reads[d as usize] == 1 && count_slot_reads(&ops[i + 1], d) == 1 {
            ops[i].flags |= FLAG_DEAD_D;
        }
    }

    // --- Pass F: Intra-BB 4-register (`x12..x15` / `w12..w15`, `k in SCRATCH_TAGS`) caching + pinned `FLAG_REG_ONLY_D` ---
    // Cap Pass F on normal builds to `<= 1024` ops and basic blocks `<= 128` ops to avoid quadratic scans on huge cold
    // `std` tables while keeping 100% of hot loops & user/generic functions cached.
    if !unlimited && new_len > 1024 {
        return new_len;
    }
    let mut reg_slot = [u32::MAX; 4];
    let mut reg_kind = [0u8; 4];
    let mut reg_pinned_until = [0usize; 4];
    let mut cur_bb_end = 1usize;
    let mut skip_bb = false;
    for i in 1..new_len {
        if sc.is_head[i] || i >= cur_bb_end {
            reg_slot = [u32::MAX; 4];
            reg_kind = [0u8; 4];
            reg_pinned_until = [0usize; 4];
            let mut e = i;
            while e < new_len {
                if e > i && sc.is_head[e] {
                    break;
                }
                let c = ops[e].code;
                if c == OP_TLSADDR || c == OP_INSN {
                    break;
                }
                e += 1;
                if ends_bb(c) {
                    break;
                }
            }
            cur_bb_end = e.max(i + 1);
            skip_bb = !unlimited && (cur_bb_end - i) > 128;
        }
        if skip_bb {
            continue;
        }
        if ops[i].code == OP_TLSADDR || ops[i].code == OP_INSN {
            reg_slot = [u32::MAX; 4];
            reg_kind = [0u8; 4];
            reg_pinned_until = [0usize; 4];
            continue;
        }
        // 1. Satisfy `CA` (`op.a`) and `CB` (`op.b` or `OP_STORE`/`OP_STORE_IDX`/`OP_ATOMIC_STORE` ptr `op.d`) from
        //    `x12..x15`, preserving any whole-function `x19..x26` tags already stamped by Pass D2.
        if unpack_ca(ops[i].flags) == 0 {
            let ca_kind = gpr_cons_a_kind(&ops[i]);
            if ca_kind != 0 {
                let a_slot = ops[i].a;
                for k in 0..4 {
                    if reg_slot[k] == a_slot && reg_kind[k] == ca_kind {
                        ops[i].flags |= pack_ca(SCRATCH_TAGS[k]);
                        break;
                    }
                }
            }
        }
        if unpack_cb(ops[i].flags) == 0 {
            let (cb_kind, cb_field) = gpr_cons_b_kind(&ops[i]);
            if cb_kind != 0 {
                let b_slot = slot_of(&ops[i], cb_field);
                for k in 0..4 {
                    if reg_slot[k] == b_slot && reg_kind[k] == cb_kind {
                        ops[i].flags |= pack_cb(SCRATCH_TAGS[k]);
                        break;
                    }
                }
            }
        }
        if store_idx_cons_fd_ok(&ops[i]) && unpack_fd(ops[i].flags) == 0 {
            let idx_slot = ops[i].b;
            for k in 0..4 {
                if reg_slot[k] == idx_slot && reg_kind[k] == 4 {
                    ops[i].flags |= pack_fd(SCRATCH_TAGS[k]);
                    break;
                }
            }
        }
        // 2. Invalidate any cached scratch register whose slot is written by `ops[i]`.
        let (acc, n) = op_accesses(&ops[i]);
        for a in &acc[..n] {
            if !a.input {
                let w = slot_of(&ops[i], a.field);
                for k in 0..4 {
                    if reg_slot[k] == w {
                        reg_slot[k] = u32::MAX;
                        reg_kind[k] = 0;
                        reg_pinned_until[k] = 0;
                    }
                }
            }
        }
        if ends_bb(ops[i].code) {
            reg_slot = [u32::MAX; 4];
            reg_kind = [0u8; 4];
            reg_pinned_until = [0usize; 4];
            continue;
        }
        // 3. Allocate a scratch cache register (`x12..x15`) for `ops[i].d` when not pinned to `x19..x26` or `FLAG_DEAD_D`.
        if has_dead_d(ops[i].flags) || unpack_fd(ops[i].flags) != 0 {
            continue;
        }
        let mut prod = gpr_fill_d_kind(&ops[i]);
        let require_reg_only = if prod == 0 && narrow_bitwise_direct_ok(&ops[i]) {
            prod = int_kind_1_4(ops[i].ty);
            true
        } else {
            false
        };
        if prod == 0 {
            continue;
        }
        let d = ops[i].d;
        if sc.clean_size(d, max_off) == 0 {
            continue;
        }
        // Scan forward in the same BB to measure intra-BB reads, cacheable reads, last use, and same-BB redefinition.
        let mut bb_uses = 0u32;
        let mut bb_cacheable = 0u32;
        let mut first_use = usize::MAX;
        let mut last_use = 0usize;
        let mut redefined_in_bb = false;
        for j in (i + 1)..cur_bb_end {
            let (j_acc, j_n) = op_accesses(&ops[j]);
            let mut j_reads = 0u32;
            let mut j_writes_d = false;
            for a in &j_acc[..j_n] {
                if slot_of(&ops[j], a.field) == d {
                    if a.input {
                        j_reads += 1;
                    } else {
                        j_writes_d = true;
                    }
                }
            }
            if j_reads > 0 {
                bb_uses += j_reads;
                if first_use == usize::MAX {
                    first_use = j;
                }
                last_use = j;
                let mut c = 0u32;
                if gpr_cons_a_kind(&ops[j]) == prod && ops[j].a == d {
                    c += 1;
                }
                let (jbk, jbf) = gpr_cons_b_kind(&ops[j]);
                if jbk == prod && slot_of(&ops[j], jbf) == d {
                    c += 1;
                }
                if prod == 4 && store_idx_cons_fd_ok(&ops[j]) && ops[j].b == d {
                    c += 1;
                }
                bb_cacheable += c.min(j_reads);
            }
            if j_writes_d {
                redefined_in_bb = true;
                break;
            }
        }
        if bb_cacheable == 0 {
            continue;
        }
        // `FLAG_REG_ONLY_D` omits `str r0, [sp, #d]` ONLY when every read of this definition is satisfied from the
        // cached register (which we pin until `last_use` so it can never be evicted before its final read!).
        let reg_only = bb_uses == bb_cacheable
            && (redefined_in_bb || (sc.writes[d as usize] == 1 && bb_uses == sc.reads[d as usize]));
        if require_reg_only && !reg_only {
            continue;
        }
        // Pick a free register, else an unpinned dead register, else the unpinned register with the furthest next use.
        let mut chosen: Option<usize> = None;
        for k in 0..4 {
            if reg_slot[k] == u32::MAX {
                chosen = Some(k);
                break;
            }
        }
        if chosen.is_none() {
            let mut best_k = None;
            let mut best_next = 0usize;
            for k in 0..4 {
                if i < reg_pinned_until[k] {
                    continue;
                }
                let s = reg_slot[k];
                let mut next_use = usize::MAX;
                for j in (i + 1)..cur_bb_end {
                    if count_slot_reads(&ops[j], s) > 0 {
                        next_use = j;
                        break;
                    }
                    let (j_acc, j_n) = op_accesses(&ops[j]);
                    if j_acc[..j_n].iter().any(|a| !a.input && slot_of(&ops[j], a.field) == s) {
                        break;
                    }
                }
                if next_use == usize::MAX {
                    best_k = Some(k);
                    best_next = usize::MAX;
                    break;
                }
                if next_use > best_next {
                    best_next = next_use;
                    best_k = Some(k);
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
            reg_slot[k] = d;
            reg_kind[k] = prod;
            reg_pinned_until[k] = if reg_only { last_use } else { 0 };
            ops[i].flags |= pack_fd(SCRATCH_TAGS[k]);
            if reg_only {
                ops[i].flags |= FLAG_REG_ONLY_D;
            }
        }
    }

    // --- Pass G: Frameless register-only leaf promotion (`OP_PROLOGUE sub=4` + `OP_RET`/`OP_RETI sub=1`) ---
    promote_frameless_leaf(ops, &sc.is_head, new_len, max_off, after_b_finish);

    new_len
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(code: u8, ty: u8, d: u32, a: u32, b: u32) -> Op {
        Op { code, ty, flags: 0, d, a, b }
    }

    fn ca(flags: u16) -> u16 {
        unpack_ca(flags) as u16
    }

    fn cb(flags: u16) -> u16 {
        unpack_cb(flags) as u16
    }

    fn fd(flags: u16) -> u16 {
        unpack_fd(flags) as u16
    }

    #[test]
    fn peephole_propagates_copies_folds_addi_dces_and_compacts_nops_with_block_remap() {
        // 0: prologue; 1: param -> s0(16); 2: s1(24) = copy s0; 3: c(32) = const 7; 4: s2(40) = add s1, c; 5: reti s2
        // Block table has a block at op 2 (DCE'd NOP -> must remap to surviving op 2 = OP_ADDI!) and trailing empty
        // block at op 6 (`fn_end` -> must remap to `new_len = 4`!).
        let mut sc = Scratch::default();
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_PARAM, TY_I64, 16, 0, 0),
            op(OP_COPY, TY_I64, 24, 16, 0),
            op(OP_CONST, TY_I64, 32, 7, 0),
            op(OP_ADD, TY_I64, 40, 24, 32),
            op(OP_RETI, TY_I64, 0, 40, 0),
        ];
        // Note: place block at op 1 (param), op 3 (DCE'd const), and op 6 (fn_end); ops 2 & 3 are in the same BB when
        // no block head splits copy/const from add, so test block remap with an extra block at op 5 (`OP_RETI`) & 6.
        let mut blocks = vec![101u32, 105u32, 106u32];
        let new_len = optimize_ops(&mut sc, &mut ops, &mut blocks, 100, false, true);
        assert_eq!(new_len, 4, "2 dead ops (copy + const) must be compacted out");
        assert_eq!(blocks, vec![101, 103, 104], "block_first_op must remap past removed NOPs and fn_end");
        assert_eq!(ops[2].code, OP_ADDI);
        assert_eq!((ops[2].d, ops[2].a, ops[2].b), (40, 16, 7));
        assert_eq!(ops[3].code, OP_RETI);
        assert_eq!(ops[3].a, 40);
    }

    #[test]
    fn peephole_coalesces_destination_copy_into_loop_increment() {
        // `tmp(24) = addi i(16), 1; i(16) = copy tmp(24); reti i(16)` -> `i(16) = addi i(16), 1; reti i(16)`
        let mut sc = Scratch::default();
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 48, 0),
            op(OP_PARAM, TY_I64, 16, 0, 0),
            op(OP_ADDI, TY_I64, 24, 16, 1),
            op(OP_COPY, TY_I64, 16, 24, 0),
            op(OP_RETI, TY_I64, 0, 16, 0),
        ];
        let mut blocks = vec![];
        let new_len = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false, true);
        assert_eq!(new_len, 4, "redundant copy after ADDI must be coalesced and compacted");
        assert_eq!(ops[2].code, OP_ADDI);
        assert_eq!((ops[2].d, ops[2].a, ops[2].b), (16, 16, 1));
        assert_eq!(ops[3].code, OP_RETI);
        assert_eq!(ops[3].a, 16);
        assert_eq!((ops[0].flags, ops[0].a), (4, 0), "register-only leaf must promote to frameless prologue");
        assert_eq!(ops[3].flags & 7, 1, "frameless leaf must promote OP_RETI to sub=1");
    }

    #[test]
    fn peephole_preserves_frameaddr_escaped_slots() {
        // Slot 16 has its address taken (`OP_FRAMEADDR` escapes 32 B `[16..48)`), so `OP_CONST 16, 42` AND
        // `OP_CONST 32, 99` (3rd word of a 24/32 B `Base::Fr` struct!) MUST NOT be DCE'd or stamped
        // `FLAG_DEAD_D` / `FLAG_REG_ONLY_D`; slots 48 and 56 (outside `[16..48)`) ARE clean single-use adjacent temps.
        let mut sc = Scratch::default();
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 80, 0),
            op(OP_CONST, TY_I64, 16, 42, 0),
            op(OP_CONST, TY_I64, 32, 99, 0),
            op(OP_FRAMEADDR, TY_PTR, 48, 16, 0),
            op(OP_LOAD, TY_I64, 56, 48, 0),
            op(OP_RETI, TY_I64, 0, 56, 0),
        ];
        let mut blocks = vec![];
        let new_len = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false, true);
        assert_eq!(new_len, 6);
        assert_eq!(ops[0].flags, 0, "OP_FRAMEADDR must prevent frameless promotion");
        assert_eq!(ops[1], op(OP_CONST, TY_I64, 16, 42, 0));
        assert_eq!(ops[2], op(OP_CONST, TY_I64, 32, 99, 0));
        assert!(has_dead_d(ops[3].flags));
        assert!(has_dead_d(ops[4].flags));
    }

    #[test]
    fn reg_cache_x12_x15_stamps_fd_reg_only_ca_cb_and_resets_on_clobbers() {
        let mut sc = Scratch::default();
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 80, 0),
            op(OP_PARAM, TY_PTR, 16, 0, 0),
            op(OP_LOAD, TY_I64, 24, 16, 0),
            op(OP_ADD, TY_I64, 32, 24, 16),
            op(OP_STORE, TY_I64, 16, 32, 0),
            op(OP_ADDI, TY_I64, 40, 24, 5),
            op(OP_TLSADDR, TY_PTR, 48, 0, 0),
            op(OP_ADD, TY_I64, 56, 40, 48),
            op(OP_RETI, TY_I64, 0, 56, 0),
        ];
        let mut blocks = vec![];
        let new_len = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false, true);
        assert_eq!(new_len, 9);
        assert_eq!(ops[0].flags, 0, "OP_TLSADDR must prevent frameless promotion");
        assert_eq!(fd(ops[1].flags), 1);
        assert_ne!(ops[1].flags & FLAG_REG_ONLY_D, 0);
        assert_eq!(ca(ops[2].flags), 1);
        assert_eq!(fd(ops[2].flags), 2);
        assert_ne!(ops[2].flags & FLAG_REG_ONLY_D, 0);
        assert_eq!(ca(ops[3].flags), 2);
        assert_eq!(cb(ops[3].flags), 1);
        assert_ne!(ops[3].flags & FLAG_DEAD_D, 0);
        assert_eq!(cb(ops[4].flags), 1);
        assert_eq!(ca(ops[5].flags), 2);
        assert_eq!(fd(ops[5].flags), 0);
        assert_eq!(ops[5].flags & FLAG_REG_ONLY_D, 0);
        assert_eq!(ca(ops[7].flags), 0);
        assert_eq!(cb(ops[7].flags), 0);
    }

    #[test]
    fn reg_cache_pins_reg_only_values_against_eviction_and_guards_block_heads() {
        let mut sc = Scratch::default();
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 128, 0),
            op(OP_CONST, TY_I64, 16, 10, 0),
            op(OP_CONST, TY_I64, 24, 20, 0),
            op(OP_CONST, TY_I64, 32, 30, 0),
            op(OP_CONST, TY_I64, 40, 40, 0),
            op(OP_LOAD, TY_I64, 48, 16, 0),
            op(OP_MUL, TY_I64, 56, 24, 32),
            op(OP_MUL, TY_I64, 64, 40, 48),
            op(OP_MUL, TY_I64, 72, 16, 24),
            op(OP_MUL, TY_I64, 80, 32, 40),
            op(OP_ADD, TY_I64, 88, 56, 64),
            op(OP_ADD, TY_I64, 96, 72, 80),
            op(OP_ADD, TY_I64, 104, 88, 96),
            op(OP_ADD, TY_I64, 112, 104, 48),
            op(OP_RETI, TY_I64, 0, 112, 0),
        ];
        let mut blocks = vec![];
        let new_len = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false, true);
        assert_eq!(new_len, 15);
        assert_eq!(ops[0].flags, 0, "spilled slots must prevent frameless promotion");
        for r in 1..=3 {
            assert_eq!(fd(ops[r].flags), r as u16);
            assert_ne!(ops[r].flags & FLAG_REG_ONLY_D, 0);
        }
        assert_eq!(fd(ops[4].flags), 13, "4th value takes 4th scratch reg x15 (k=13)");
        assert_ne!(ops[4].flags & FLAG_REG_ONLY_D, 0);
        assert!(!has_dead_d(ops[4].flags), "k=13 sets FLAG_FD_HI (bit 15) and must not be read as FLAG_DEAD_D");
        assert_eq!(fd(ops[5].flags), 0, "5th value spills when all 4 scratch regs x12..x15 are pinned");
        assert_eq!(ops[5].flags & FLAG_REG_ONLY_D, 0);
        assert_eq!((ca(ops[8].flags), cb(ops[8].flags)), (1, 2));
        assert_eq!((ca(ops[9].flags), cb(ops[9].flags)), (3, 13));
    }

    #[test]
    fn fuse_icmp_jmp_fuses_and_inverts_all_comparisons_and_ptr_ty() {
        let cases = [
            (OP_ICMP_EQ, TY_I64, OP_JMPZ, OP_JMP_NE, TY_I64, 16, 24),
            (OP_ICMP_NE, TY_PTR, OP_JMPZ, OP_JMP_EQ, TY_I64, 16, 24),
            (OP_ICMP_ULT, TY_I64, OP_JMPZ, OP_JMP_ULE, TY_I64, 24, 16),
            (OP_ICMP_ULE, TY_I32, OP_JMPZ, OP_JMP_ULT, TY_I32, 24, 16),
            (OP_ICMP_SLT, TY_I64, OP_JMPZ, OP_JMP_SLE, TY_I64, 24, 16),
            (OP_ICMP_SLE, TY_I64, OP_JMPZ, OP_JMP_SLT, TY_I64, 24, 16),
            (OP_ICMP_ULT, TY_PTR, OP_JMPNZ, OP_JMP_ULT, TY_I64, 16, 24),
        ];
        let mut sc = Scratch::default();
        for (ic, ty, jc, want_code, want_ty, want_a, want_b) in cases {
            let mut ops = vec![
                op(OP_PROLOGUE, TY_I64, 0, 64, 0),
                op(OP_PARAM, ty, 16, 0, 0),
                Op { code: OP_PARAM, ty, flags: 1, d: 24, a: 0, b: 0 },
                op(ic, ty, 32, 16, 24),
                op(jc, TY_I8, 0, 32, 7),
                op(OP_RET, TY_I8, 0, 0, 0),
            ];
            let mut blocks = vec![5];
            let new_len = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false, true);
            assert_eq!(new_len, 5, "ICMP + JMP must fuse into 1 op and compact out");
            assert_eq!(ops[3].code, want_code);
            assert_eq!(ops[3].ty, want_ty);
            assert_eq!((ops[3].d, ops[3].a, ops[3].b), (7, want_a, want_b));
            assert_eq!(blocks, vec![4], "block_first_op after fused ICMP must shift left by 1");
        }
    }

    #[test]
    fn frameless_leaf_promotes_multi_arg_and_narrow_param_leaves_and_rejects_calls() {
        let mut sc = Scratch::default();
        // 1. Register-only leaf: `fn get_field(p: &S) -> u64 { p.f1 }` (`param 0 -> load [p+8] -> reti`).
        let mut leaf = vec![
            op(OP_PROLOGUE, TY_I64, 0, 192, 0),
            op(OP_PARAM, TY_PTR, 16, 0, 0),
            op(OP_LOAD, TY_I64, 24, 16, 8),
            op(OP_RETI, TY_I64, 0, 24, 0),
        ];
        let mut blocks = vec![];
        let n = optimize_ops(&mut sc, &mut leaf, &mut blocks, 0, false, true);
        assert_eq!(n, 4);
        assert_eq!((leaf[0].flags, leaf[0].a), (4, 0), "register-only leaf must get frameless prologue");
        assert_eq!(leaf[3].flags & 7, 1, "register-only leaf must get frameless OP_RETI(sub=1)");

        // 2. Non-leaf containing `OP_CALL` must stay framed (`flags == 0`).
        let mut with_call = vec![
            op(OP_PROLOGUE, TY_I64, 0, 192, 0),
            op(OP_CALL, TY_I64, 0, 3, 0),
            op(OP_RET, TY_I8, 0, 0, 0),
        ];
        let _ = optimize_ops(&mut sc, &mut with_call, &mut blocks, 0, false, true);
        assert_eq!(with_call[0].flags, 0);
        assert_eq!(with_call[2].flags, 0);

        // 3. Multi-arg leaf (`OP_PARAM k=0, 1, 2` incl. narrow `TY_I8`) promotes to 0-word frameless leaf!
        let mut three_param = vec![
            op(OP_PROLOGUE, TY_I64, 0, 192, 0),
            op(OP_PARAM, TY_I64, 16, 0, 0),
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I8, flags: 2, d: 32, a: 0, b: 0 },
            op(OP_ADD, TY_I64, 40, 16, 24),
            Op { code: OP_ZEXT, ty: TY_I64, flags: TY_I8 as u16, d: 48, a: 32, b: 0 },
            op(OP_ADD, TY_I64, 56, 40, 48),
            op(OP_RETI, TY_I64, 0, 56, 0),
        ];
        let _ = optimize_ops(&mut sc, &mut three_param, &mut blocks, 0, false, true);
        assert_eq!((three_param[0].flags, three_param[0].a), (4, 0), "3-arg leaf must promote to frameless");
        assert_eq!(fd(three_param[1].flags), 1);
        assert_ne!(three_param[1].flags & FLAG_REG_ONLY_D, 0);
        assert_eq!(fd(three_param[2].flags), 2);
        assert_ne!(three_param[2].flags & FLAG_REG_ONLY_D, 0);
        assert_eq!(fd(three_param[3].flags), 3);
        assert_ne!(three_param[3].flags & FLAG_REG_ONLY_D, 0);
        assert_eq!(three_param[7].flags & 7, 1, "3-arg frameless leaf must get OP_RETI(sub=1)");
    }

    #[test]
    fn callee_saved_x19_x22_pins_hot_loop_and_call_crossing_slots_cleanly() {
        let mut sc = Scratch::default();
        // 1. Multi-BB loop with 2 hot slots (`i` @ 16, `sum` @ 24) + `OP_CALL` + `OP_ADDOVF_U`:
        //    both initialized in BB 0 and 100% cached -> 1 pair (`sub=5`, `a=64+16=80`, `RETI sub=2`, `FLAG_REG_ONLY_D`)!
        let mut loop2 = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_PARAM, TY_I64, 16, 0, 0),               // i = arg0 (BB0 init)
            op(OP_CONST, TY_I64, 24, 0, 0),               // sum = 0 (BB0 init)
            op(OP_JMP_EQ, TY_I64, 1, 16, 24),             // BB1 head at op 3: loop header
            op(OP_CALL, TY_I64, 0, 7, 0),                 // call crosses loop (x19/x20 survive!)
            op(OP_ADDOVF_U, TY_I64, 32, 24, 16),          // reads sum & i from x19/x20!
            op(OP_COPY, TY_I64, 24, 32, 0),               // writes sum (slot 32 is clean, wait: 32 is pair -> copy)
            op(OP_ADDI, TY_I64, 16, 16, 1),               // writes i -> FD=x19/x20
            op(OP_BR, TY_I8, 0, 0, 0),
            op(OP_RETI, TY_I64, 0, 24, 0),                // BB2 head at op 9: return sum (reads x19/x20!)
        ];
        let mut blocks = vec![3, 9];
        let n = optimize_ops(&mut sc, &mut loop2, &mut blocks, 0, false, true);
        assert_eq!(n, 10);
        assert_eq!((loop2[0].flags, loop2[0].a), (5, 80), "2 pinned slots < 4 KiB -> prologue sub=5, a+16");
        assert_eq!(loop2[9].flags & 7, 2, "1 pair -> OP_RETI sub=2");
        let i_reg = fd(loop2[1].flags);
        let s_reg = fd(loop2[2].flags);
        assert!((4..=5).contains(&i_reg) && (4..=5).contains(&s_reg) && i_reg != s_reg);
        assert_ne!(loop2[1].flags & FLAG_REG_ONLY_D, 0, "BB0-init 100%-cached slot i must set FLAG_REG_ONLY_D");
        assert_ne!(loop2[2].flags & FLAG_REG_ONLY_D, 0, "BB0-init 100%-cached slot sum must set FLAG_REG_ONLY_D");
        assert_eq!(ca(loop2[5].flags), s_reg, "OP_ADDOVF_U must consume sum from callee-saved register");
        assert_eq!(cb(loop2[5].flags), i_reg, "OP_ADDOVF_U must consume i from callee-saved register");
        assert_eq!(ca(loop2[9].flags), s_reg, "OP_RETI(sub=2) must consume sum from callee-saved register");

        // 2. Large frame (`old_a = 4096`) with 1 pinned slot -> must use 1-pair `TY_PTR sub=3`, `a=4096+16`, `RETI sub=2`!
        let mut big = vec![
            op(OP_PROLOGUE, TY_I64, 0, 4096, 0),
            op(OP_PARAM, TY_I64, 16, 0, 0),
            op(OP_CALL, TY_I64, 0, 1, 0),
            op(OP_ADDI, TY_I64, 16, 16, 1),
            op(OP_ADD, TY_I64, 24, 16, 16),
            op(OP_RETI, TY_I64, 0, 24, 0),
        ];
        let mut b2 = vec![];
        let _ = optimize_ops(&mut sc, &mut big, &mut b2, 0, false, true);
        assert_eq!(
            (big[0].ty, big[0].flags, big[0].a),
            (TY_PTR, 3, 4112),
            "frame >= 4096 with 1 pinned slot must use 1-pair TY_PTR prologue sub=3 (+16 B)"
        );
        assert_eq!(big[5].flags & 7, 2, "1-pair prologue must pair with OP_RETI sub=2");
        assert_eq!(fd(big[1].flags), 4);

        // 3. Function with `OP_TAILCALL` must NOT pin `x19..x22` (stays `prologue flags == 0`).
        let mut tc = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_PARAM, TY_I64, 16, 0, 0),
            op(OP_CALL, TY_I64, 0, 1, 0),
            op(OP_ADDI, TY_I64, 16, 16, 1),
            op(OP_ADD, TY_I64, 24, 16, 16),
            op(OP_TAILCALL, TY_I64, 0, 2, 0),
        ];
        let _ = optimize_ops(&mut sc, &mut tc, &mut b2, 0, false, true);
        assert_eq!(tc[0].flags, 0, "OP_TAILCALL must disable x19..x22 pinning");
    }

    #[test]
    fn collect_referenced_blocks_tracks_branches_and_landing_pads_and_tail_nop_compaction() {
        let mut ops = vec![
            Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 1, a: 64, b: 0 },
            op(OP_PARAM, TY_I64, 16, 0, 0),
            op(OP_COPY, TY_I64, 24, 16, 0),
            op(OP_CONST, TY_I64, 32, 1, 0),
            op(OP_ICMP_EQ, TY_I64, 40, 24, 32),
            op(OP_JMPZ, TY_I8, 0, 40, 10),
            op(OP_CALL, TY_I64, 0, 5, (11 + 1) | LPAD_CATCH),
            op(OP_BR, TY_I8, 0, 12, 0),
            op(OP_RET, TY_I8, 0, 0, 0),
        ];
        let mut bids = Vec::new();
        collect_referenced_blocks(&ops, &mut bids);
        assert_eq!(bids, vec![10, 11, 12]);
        // Simulate `optimize_reachable` tail-NOP padding + block remapping at `fn_start = 50`.
        let mut bops = vec![57u32, 58u32, 58u32];
        let mut sc = Scratch::default();
        ops[0].d = 0;
        let new_len = optimize_ops(&mut sc, &mut ops, &mut bops, 50, false, true);
        ops[new_len..].fill(NOP);
        assert!(new_len < ops.len(), "copy + fused ICMP must shrink live ops and pad tail with NOPs");
        assert!(ops[new_len..].iter().all(|o| o.code == OP_NOP));
        // Block 10 originally targeted op 57 (`OP_BR`), which shifted left by the exact number of compacted ops.
        let shift = (ops.len() - new_len) as u32;
        assert_eq!(bops, vec![57 - shift, 58 - shift, 58 - shift]);
    }

    #[test]
    fn prune_nounwind_lsdas_strips_nounwind_calls_and_preserves_unwinding_paths() {
        // Functions:
        // r0 (fid 0): pure leaf (`cannot_unwind`)
        // r1 (fid 1): calls r0 directly -> transitive `cannot_unwind`
        // r2 (fid 2): calls r1 with landing pad -> pad MUST be stripped & `plan.pads[2]` cleared!
        // r3 (fid 3): calls `OP_CALLEXT` -> intrinsic `may_unwind`
        // r4 (fid 4): calls r3 directly -> transitive `may_unwind`
        // r5 (fid 5): calls r1 (pad 10) AND r4 (pad 11) -> r1's pad stripped, r4's pad kept, `plan.pads[5]` stays true!
        let mut ops = vec![
            // r0 @ 0..2
            op(OP_PROLOGUE, TY_I64, 0, 32, 0),
            op(OP_RET, TY_I8, 0, 0, 0),
            // r1 @ 2..5
            op(OP_PROLOGUE, TY_I64, 0, 32, 0),
            op(OP_CALL, TY_I64, 0, 0, 0),
            op(OP_RET, TY_I8, 0, 0, 0),
            // r2 @ 5..8
            op(OP_PROLOGUE, TY_I64, 0, 32, 0),
            op(OP_CALL, TY_I64, 0, 1, 8),
            op(OP_RET, TY_I8, 0, 0, 0),
            // r3 @ 8..11
            op(OP_PROLOGUE, TY_I64, 0, 32, 0),
            op(OP_CALLEXT, TY_I64, 0, 0, 0),
            op(OP_RET, TY_I8, 0, 0, 0),
            // r4 @ 11..14
            op(OP_PROLOGUE, TY_I64, 0, 32, 0),
            op(OP_CALL, TY_I64, 0, 3, 0),
            op(OP_RET, TY_I8, 0, 0, 0),
            // r5 @ 14..18
            op(OP_PROLOGUE, TY_I64, 0, 32, 0),
            op(OP_CALL, TY_I64, 0, 1, 10),
            op(OP_CALL, TY_I64, 0, 4, 11),
            op(OP_RET, TY_I8, 0, 0, 0),
        ];
        let mut plan = Funcs::default();
        plan.starts = vec![0, 2, 5, 8, 11, 14];
        plan.pads = vec![false, false, true, false, false, true];
        plan.live = vec![true; 6];
        plan.words = vec![u32::MAX; 6];
        plan.of_id = vec![0, 1, 2, 3, 4, 5];
        let pruned = prune_nounwind_lsdas_slice(&mut ops, &mut plan);
        assert_eq!(pruned, 1, "only r2 loses all landing pads");
        assert_eq!(ops[6].b, 0, "r2's call to transitive-nounwind r1 must strip pad");
        assert!(!plan.pads[2], "r2 must clear plan.pads[2] so LSDA is omitted and ICF is unlocked");
        assert_eq!(ops[15].b, 0, "r5's call to nounwind r1 must strip pad even though r5 still unwinds");
        assert_eq!(ops[16].b, 11, "r5's call to may-unwind r4 must preserve landing pad");
        assert!(plan.pads[5], "r5 must retain plan.pads[5] == true");
        // Verify parallel `compute_may_unwind` matches exact bottom-up semantics.
        assert_eq!(compute_may_unwind(&ops, &plan), vec![false, false, false, true, true, true]);
    }

    #[test]
    fn peephole_folds_constant_shifts_within_bitwidth() {
        let mut sc = Scratch::default();
        for (src_code, dst_code, ty, amt) in [
            (OP_SHL, OP_SHLI, TY_I64, 3u32),
            (OP_LSHR, OP_LSHRI, TY_I32, 7u32),
            (OP_ASHR, OP_ASHRI, TY_I64, 63u32),
        ] {
            let mut ops = vec![
                op(OP_PROLOGUE, TY_I64, 0, 64, 0),
                op(OP_PARAM, ty, 16, 0, 0),
                op(OP_CONST, ty, 24, amt, 0),
                op(src_code, ty, 32, 16, 24),
                op(OP_RETI, ty, 0, 32, 0),
            ];
            let mut blocks = vec![];
            let n = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false, true);
            assert_eq!(n, 4, "constant shift must fold and DCE OP_CONST");
            assert_eq!(ops[2].code, dst_code);
            assert_eq!((ops[2].a, ops[2].b), (16, amt));
        }
        // Out-of-range shift amount (`>= 32` for `TY_I32`) must NOT fold to `OP_SHLI`.
        let mut bad = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_PARAM, TY_I32, 16, 0, 0),
            op(OP_CONST, TY_I32, 24, 32, 0),
            op(OP_SHL, TY_I32, 32, 16, 24),
            op(OP_RETI, TY_I32, 0, 32, 0),
        ];
        let mut blocks = vec![];
        let n = optimize_ops(&mut sc, &mut bad, &mut blocks, 0, false, true);
        assert_eq!(n, 5);
        assert_eq!(bad[3].code, OP_SHL);
    }

    #[test]
    fn fold_const_icmp_and_jmp_imm12_handles_rhs_lhs_swaps_and_signed_bounds() {
        let mut sc = Scratch::default();
        let mut blocks = vec![];

        // 1. Enum tag `tag == 3; jmpz fail` -> `OP_JMP_NE sub=1, tag, #3` + `OP_CONST` DCE'd + frameless leaf!
        let mut tag_eq = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_PARAM, TY_I8, 16, 0, 0),
            op(OP_CONST, TY_I8, 24, 3, 0),
            op(OP_ICMP_EQ, TY_I8, 32, 16, 24),
            op(OP_JMPZ, TY_I8, 0, 32, 7),
            op(OP_RET, TY_I8, 0, 0, 0),
        ];
        let n = optimize_ops(&mut sc, &mut tag_eq, &mut blocks, 0, false, true);
        assert_eq!(n, 4, "OP_CONST + OP_ICMP_EQ must fold into OP_JMP_NE sub=1 and compact out");
        assert_eq!(tag_eq[2].code, OP_JMP_NE);
        assert_eq!(tag_eq[2].flags & 7, 1);
        assert_eq!((tag_eq[2].d, tag_eq[2].a, tag_eq[2].b), (7, 16, 3));
        assert_eq!(cb(tag_eq[2].flags), 0, "sub=1 immediate op.b must never get CB register tag");
        assert_eq!(tag_eq[0].flags, 4, "register-only #imm12 tag check must promote to frameless leaf");

        // 2. LHS constant `0 == ptr; jmpz fail` -> commuted `OP_JMP_NE sub=1, ptr, #0`!
        let mut ptr_null = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_PARAM, TY_PTR, 16, 0, 0),
            op(OP_CONST, TY_PTR, 24, 0, 0),
            op(OP_ICMP_EQ, TY_PTR, 32, 24, 16),
            op(OP_JMPZ, TY_I8, 0, 32, 9),
            op(OP_RET, TY_I8, 0, 0, 0),
        ];
        let n = optimize_ops(&mut sc, &mut ptr_null, &mut blocks, 0, false, true);
        assert_eq!(n, 4);
        assert_eq!((ptr_null[2].code, ptr_null[2].ty, ptr_null[2].flags & 7), (OP_JMP_NE, TY_I64, 1));
        assert_eq!((ptr_null[2].d, ptr_null[2].a, ptr_null[2].b), (9, 16, 0));

        // 3. Range lower bound `10 <= x; jmpz fail` -> swapped `OP_JMP_ULT sub=1, x, #10` + `OP_CONST` DCE'd!
        let mut range_lo = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_PARAM, TY_I64, 16, 0, 0),
            op(OP_CONST, TY_I64, 24, 10, 0),
            op(OP_ICMP_ULE, TY_I64, 32, 24, 16),
            op(OP_JMPZ, TY_I8, 0, 32, 5),
            op(OP_RET, TY_I8, 0, 0, 0),
        ];
        let n = optimize_ops(&mut sc, &mut range_lo, &mut blocks, 0, false, true);
        assert_eq!(n, 4, "swapped LHS const in fuse_icmp_jmp must fold to sub=1 and DCE OP_CONST");
        assert_eq!((range_lo[2].code, range_lo[2].flags & 7), (OP_JMP_ULT, 1));
        assert_eq!((range_lo[2].d, range_lo[2].a, range_lo[2].b), (5, 16, 10));

        // 4. Signed `TY_I8` `SLT` with `200` (`-56i8`, >= 128) must NOT fold to `sub=1`; with `42` (< 128) MUST fold
        //    with `gpr_cons_a_kind == 0` and `gpr_cons_b_kind == 0`.
        let mut s8_neg = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_PARAM, TY_I8, 16, 0, 0),
            op(OP_CONST, TY_I8, 24, 200, 0),
            op(OP_ICMP_SLT, TY_I8, 32, 16, 24),
            op(OP_RETI, TY_I8, 0, 32, 0),
        ];
        let n = optimize_ops(&mut sc, &mut s8_neg, &mut blocks, 0, false, true);
        assert_eq!(n, 5);
        assert_eq!(s8_neg[3].flags & 7, 0, "TY_I8 signed negative const >= 128 must not fold to sub=1");

        let mut s8_pos = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_PARAM, TY_I8, 16, 0, 0),
            op(OP_CONST, TY_I8, 24, 42, 0),
            op(OP_ICMP_SLT, TY_I8, 32, 16, 24),
            op(OP_RETI, TY_I8, 0, 32, 0),
        ];
        let n = optimize_ops(&mut sc, &mut s8_pos, &mut blocks, 0, false, true);
        assert_eq!(n, 4);
        assert_eq!((s8_pos[2].code, s8_pos[2].flags & 7, s8_pos[2].b), (OP_ICMP_SLT, 1, 42));
        assert_eq!(gpr_cons_a_kind(&s8_pos[2]), 0, "signed TY_I8 sub=1 uses Ext::SignW so CA must be 0");
        assert_eq!(gpr_cons_b_kind(&s8_pos[2]), (0, 0), "sub=1 immediate op.b must have CB == 0");
    }

    #[test]
    fn peephole_folds_addi_pointer_offsets_into_load_and_store_and_dces_addi() {
        let mut sc = Scratch::default();
        let mut blocks = vec![];

        // 1. Chained `p1 = p + 8; p2 = p1 + 16; v = load [p2 + 8]; store [p1 + 24], v` folds both onto `p + 32`,
        //    DCEs both `OP_ADDI`s, and promotes to a 0-word frameless leaf!
        let mut chained = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_PARAM, TY_PTR, 16, 0, 0),
            op(OP_ADDI, TY_I64, 24, 16, 8),
            op(OP_ADDI, TY_I64, 32, 24, 16),
            op(OP_LOAD, TY_I64, 40, 32, 8),
            op(OP_STORE, TY_I64, 24, 40, 24),
            op(OP_RETI, TY_I64, 0, 40, 0),
        ];
        let n = optimize_ops(&mut sc, &mut chained, &mut blocks, 0, false, true);
        assert_eq!(n, 5, "both chained OP_ADDI ops must fold into load/store and compact out");
        assert_eq!((chained[2].code, chained[2].a, chained[2].b), (OP_LOAD, 16, 32));
        assert_eq!((chained[3].code, chained[3].d, chained[3].b), (OP_STORE, 16, 32));
        assert_eq!(chained[0].flags, 4, "folded register-only load+store leaf must promote to frameless");

        // 2. Overwriting `base` invalidates `addi` fact: `p1 = p + 8; p = p + 16; v = load [p1 + 0]` must NOT fold!
        let mut clobbered = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_PARAM, TY_PTR, 16, 0, 0),
            op(OP_ADDI, TY_I64, 24, 16, 8),
            op(OP_ADDI, TY_I64, 16, 16, 16),
            op(OP_LOAD, TY_I64, 32, 24, 0),
            op(OP_RETI, TY_I64, 0, 32, 0),
        ];
        let n = optimize_ops(&mut sc, &mut clobbered, &mut blocks, 0, false, true);
        assert_eq!(n, 6);
        assert_eq!((clobbered[4].code, clobbered[4].a, clobbered[4].b), (OP_LOAD, 24, 0));

        // 3. Unaligned offset (`4` for `TY_I64`) and out-of-reach offset (`32768` for `TY_I64`) must NOT fold.
        let mut unaligned = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_PARAM, TY_PTR, 16, 0, 0),
            op(OP_ADDI, TY_I64, 24, 16, 4),
            op(OP_LOAD, TY_I64, 32, 24, 0),
            op(OP_RETI, TY_I64, 0, 32, 0),
        ];
        let n = optimize_ops(&mut sc, &mut unaligned, &mut blocks, 0, false, true);
        assert_eq!(n, 5);
        assert_eq!((unaligned[3].code, unaligned[3].a, unaligned[3].b), (OP_LOAD, 24, 0));

        let mut too_far = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            op(OP_PARAM, TY_PTR, 16, 0, 0),
            op(OP_ADDI, TY_I64, 24, 16, 32768),
            op(OP_LOAD, TY_I64, 32, 24, 0),
            op(OP_RETI, TY_I64, 0, 32, 0),
        ];
        let n = optimize_ops(&mut sc, &mut too_far, &mut blocks, 0, false, true);
        assert_eq!(n, 5);
        assert_eq!((too_far[3].code, too_far[3].a, too_far[3].b), (OP_LOAD, 24, 0));
    }

    #[test]
    fn peephole_fuses_ptridx_and_load_into_load_idx_frameless_leaf() {
        let mut sc = Scratch::default();
        let mut blocks = vec![];

        // 1. `fn get(p: *const u64, idx: usize) -> u64`: `OP_PTRIDX(sh=3) + OP_LOAD(0)` -> `OP_LOAD_IDX(sh=3)`
        //    with `CA`/`CB` in `x12..x14`, `OP_PROLOGUE(sub=4)` (0 words), and `OP_RETI(sub=1)`!
        let mut fused = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            Op { code: OP_PARAM, ty: TY_PTR, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_PTRIDX, ty: TY_I64, flags: 3, d: 32, a: 16, b: 24 },
            op(OP_LOAD, TY_I64, 40, 32, 0),
            op(OP_RETI, TY_I64, 0, 40, 0),
        ];
        let n = optimize_ops(&mut sc, &mut fused, &mut blocks, 0, false, true);
        assert_eq!(n, 5, "OP_PTRIDX + OP_LOAD must fuse into OP_LOAD_IDX and compact out");
        assert_eq!(fused[3].code, OP_LOAD_IDX);
        assert_eq!((fused[3].ty, fused[3].flags & 7, fused[3].d, fused[3].a, fused[3].b), (TY_I64, 3, 40, 16, 24));
        assert_ne!(ca(fused[3].flags), 0, "OP_LOAD_IDX base pointer must be served from CA cache reg");
        assert_ne!(cb(fused[3].flags), 0, "OP_LOAD_IDX index must be served from CB cache reg");
        assert_eq!(fused[0].flags, 4, "OP_LOAD_IDX leaf must promote to 0-word frameless prologue");
        assert_eq!(fused[4].flags & 7, 1, "OP_LOAD_IDX leaf must promote to frameless OP_RETI sub=1");

        // 2. Guard: `TY_I128` has no `OP_LOAD_IDX` stencil -> must NOT fuse.
        let mut i128_load = vec![
            op(OP_PROLOGUE, TY_I64, 0, 96, 0),
            Op { code: OP_PARAM, ty: TY_PTR, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_PTRIDX, ty: TY_I64, flags: 4, d: 32, a: 16, b: 24 },
            op(OP_LOAD, TY_I128, 48, 32, 0),
            op(OP_RETI, TY_I128, 0, 48, 0),
        ];
        let n = optimize_ops(&mut sc, &mut i128_load, &mut blocks, 0, false, true);
        assert_eq!(n, 6);
        assert_eq!(i128_load[4].code, OP_LOAD);

        // 3. Guard: non-zero `OP_LOAD.b` must NOT fuse.
        let mut nonzero_off = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            Op { code: OP_PARAM, ty: TY_PTR, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_PTRIDX, ty: TY_I64, flags: 3, d: 32, a: 16, b: 24 },
            op(OP_LOAD, TY_I64, 40, 32, 8),
            op(OP_RETI, TY_I64, 0, 40, 0),
        ];
        let n = optimize_ops(&mut sc, &mut nonzero_off, &mut blocks, 0, false, true);
        assert_eq!(n, 6);
        assert_eq!(nonzero_off[4].code, OP_LOAD);

        // 4. Guard: clobbered `idx` between `OP_PTRIDX` and `OP_LOAD` must NOT fuse.
        let mut clobbered_idx = vec![
            op(OP_PROLOGUE, TY_I64, 0, 64, 0),
            Op { code: OP_PARAM, ty: TY_PTR, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_PTRIDX, ty: TY_I64, flags: 3, d: 32, a: 16, b: 24 },
            op(OP_ADDI, TY_I64, 24, 24, 1),
            op(OP_LOAD, TY_I64, 40, 32, 0),
            op(OP_ADD, TY_I64, 48, 40, 24),
            op(OP_RETI, TY_I64, 0, 48, 0),
        ];
        let n = optimize_ops(&mut sc, &mut clobbered_idx, &mut blocks, 0, false, true);
        assert_eq!(n, 8);
        assert_eq!(clobbered_idx[5].code, OP_LOAD);
    }

    #[test]
    fn peephole_fuses_ptridx_and_store_into_store_idx_with_ca_cb_and_guards() {
        let mut sc = Scratch::default();
        let mut blocks = vec![];

        // 1. `slice[idx] = val + 1`: `OP_PTRIDX(sh=3, base, idx)` + intervening pure `OP_ADDI` + `OP_STORE(d=t, a=v2, b=0)`
        //    fuses into `OP_STORE_IDX(sh=3, d=base, a=v2, b=idx)`, caches `d` via `CB`, `a` via `CA`, AND `b` (index)
        //    via `FD` (NO `FLAG_REG_ONLY_D` or `FLAG_DEAD_D` on `OP_STORE_IDX`!), marks `idx` `FLAG_REG_ONLY_D`, and
        //    promotes the entire leaf to 0-word frameless (`flags == 4`) with 1-word direct-reg `str`!
        let mut fused = vec![
            op(OP_PROLOGUE, TY_I64, 0, 96, 0),
            Op { code: OP_PARAM, ty: TY_PTR, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 2, d: 32, a: 0, b: 0 },
            Op { code: OP_PTRIDX, ty: TY_I64, flags: 3, d: 40, a: 16, b: 24 },
            op(OP_ADDI, TY_I64, 48, 32, 1),
            op(OP_STORE, TY_I64, 40, 48, 0),
            op(OP_RETI, TY_I64, 0, 48, 0),
        ];
        let n = optimize_ops(&mut sc, &mut fused, &mut blocks, 0, false, true);
        assert_eq!(n, 7, "OP_PTRIDX + OP_STORE must fuse into OP_STORE_IDX across intervening compute");
        assert_eq!(fused[5].code, OP_STORE_IDX);
        assert_eq!((fused[5].ty, fused[5].flags & 7, fused[5].d, fused[5].a, fused[5].b), (TY_I64, 3, 16, 48, 24));
        assert_ne!(cb(fused[5].flags), 0, "OP_STORE_IDX base pointer `d` must be served from CB cache reg");
        assert_ne!(ca(fused[5].flags), 0, "OP_STORE_IDX stored value `a` must be served from CA cache reg");
        assert_ne!(fd(fused[5].flags), 0, "OP_STORE_IDX index `b` must be served from FD cache reg for 1w str");
        assert_eq!(fused[5].flags & FLAG_REG_ONLY_D, 0, "OP_STORE_IDX must never carry FLAG_REG_ONLY_D");
        assert!(!has_dead_d(fused[5].flags), "OP_STORE_IDX must never carry FLAG_DEAD_D");
        assert_ne!(fused[2].flags & FLAG_REG_ONLY_D, 0, "OP_STORE_IDX index `b` is 100% cached via FD -> REG_ONLY_D");
        assert_eq!((fused[0].flags, fused[0].a), (4, 0), "1w direct-reg OP_STORE_IDX leaf must promote to frameless");

        // 1b. Guard: mismatched scale (`sh = 4` on `TY_I64` where `TY_LOG2 == 3`) must NOT use `FD` for `b`, keeps
        //     `idx` materialized on stack (`FLAG_REG_ONLY_D == 0`), and keeps prologue framed (`flags == 0`).
        let mut mismatched = vec![
            op(OP_PROLOGUE, TY_I64, 0, 96, 0),
            Op { code: OP_PARAM, ty: TY_PTR, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 2, d: 32, a: 0, b: 0 },
            Op { code: OP_PTRIDX, ty: TY_I64, flags: 4, d: 40, a: 16, b: 24 },
            op(OP_STORE, TY_I64, 40, 32, 0),
            op(OP_RET, TY_I8, 0, 0, 0),
        ];
        let n = optimize_ops(&mut sc, &mut mismatched, &mut blocks, 0, false, true);
        assert_eq!(n, 6);
        assert_eq!((mismatched[4].code, mismatched[4].flags & 7), (OP_STORE_IDX, 4));
        assert_eq!(fd(mismatched[4].flags), 0, "mismatched scale must not stamp FD on OP_STORE_IDX");
        assert_eq!(mismatched[2].flags & FLAG_REG_ONLY_D, 0);
        assert_eq!(mismatched[0].flags, 0);

        // 1c. Multi-BB loop (`for i in 0..n { dst[i] = i; } dst[0]`): `base` and `i` pin in `x19..x26` with
        //     `FLAG_REG_ONLY_D`, and `OP_STORE_IDX` receives `CA`, `CB`, AND `FD` all from pinned `x19..x26`!
        let mut store_loop = vec![
            op(OP_PROLOGUE, TY_I64, 0, 96, 0),
            Op { code: OP_PARAM, ty: TY_PTR, flags: 0, d: 16, a: 0, b: 0 }, // base @ 16
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 }, // n @ 24
            op(OP_CONST, TY_I64, 32, 0, 0),                                 // i @ 32 = 0
            // Block 0 (loop head = op 4)
            Op { code: OP_PTRIDX, ty: TY_I64, flags: 3, d: 40, a: 16, b: 32 },
            op(OP_STORE, TY_I64, 40, 32, 0),
            op(OP_ADDI, TY_I64, 32, 32, 1),
            op(OP_JMP_ULT, TY_I64, 0, 32, 24),
            op(OP_LOAD, TY_I64, 48, 16, 0),
            op(OP_RETI, TY_I64, 0, 48, 0),
        ];
        let mut sl_blocks = vec![4u32];
        let n = optimize_ops(&mut sc, &mut store_loop, &mut sl_blocks, 0, false, true);
        assert_eq!(n, 9);
        assert_eq!((store_loop[4].code, store_loop[4].flags & 7), (OP_STORE_IDX, 3));
        assert!(ca(store_loop[4].flags) >= 4 && cb(store_loop[4].flags) >= 4 && fd(store_loop[4].flags) >= 4);
        assert_eq!(ca(store_loop[4].flags), fd(store_loop[4].flags), "dst[i] = i must read `i` from same pinned reg");
        assert_ne!(store_loop[3].flags & FLAG_REG_ONLY_D, 0, "loop counter `i` must be 100% REG_ONLY_D");
        assert_ne!(store_loop[5].flags & FLAG_REG_ONLY_D, 0, "loop `i += 1` must be 100% REG_ONLY_D");

        // 2. Guard: `TY_I128` has no `OP_STORE_IDX` stencil -> must NOT fuse.
        let mut i128_store = vec![
            op(OP_PROLOGUE, TY_I64, 0, 96, 0),
            Op { code: OP_PARAM, ty: TY_PTR, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_PTRIDX, ty: TY_I64, flags: 4, d: 32, a: 16, b: 24 },
            op(OP_STORE, TY_I128, 32, 48, 0),
            op(OP_RET, TY_I8, 0, 0, 0),
        ];
        let n = optimize_ops(&mut sc, &mut i128_store, &mut blocks, 0, false, true);
        assert_eq!(n, 6);
        assert_eq!(i128_store[4].code, OP_STORE);

        // 3. Guard: non-zero `OP_STORE.b` must NOT fuse.
        let mut nonzero_off = vec![
            op(OP_PROLOGUE, TY_I64, 0, 96, 0),
            Op { code: OP_PARAM, ty: TY_PTR, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 2, d: 32, a: 0, b: 0 },
            Op { code: OP_PTRIDX, ty: TY_I64, flags: 3, d: 40, a: 16, b: 24 },
            op(OP_STORE, TY_I64, 40, 32, 8),
            op(OP_RET, TY_I8, 0, 0, 0),
        ];
        let n = optimize_ops(&mut sc, &mut nonzero_off, &mut blocks, 0, false, true);
        assert_eq!(n, 7);
        assert_eq!(nonzero_off[5].code, OP_STORE);

        // 4. Guard: clobbered `idx` between `OP_PTRIDX` and `OP_STORE` must NOT fuse.
        let mut clobbered_idx = vec![
            op(OP_PROLOGUE, TY_I64, 0, 96, 0),
            Op { code: OP_PARAM, ty: TY_PTR, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_PTRIDX, ty: TY_I64, flags: 3, d: 32, a: 16, b: 24 },
            op(OP_ADDI, TY_I64, 24, 24, 1),
            op(OP_STORE, TY_I64, 32, 24, 0),
            op(OP_RET, TY_I8, 0, 0, 0),
        ];
        let n = optimize_ops(&mut sc, &mut clobbered_idx, &mut blocks, 0, false, true);
        assert_eq!(n, 7);
        assert_eq!(clobbered_idx[5].code, OP_STORE);
    }

    #[test]
    fn peephole_sroa_two_word_copy_promotes_pairs_and_poisons_subword_overlaps() {
        let mut sc = Scratch::default();
        let mut blocks = vec![];

        // 1. 16-byte `(u64, u64)` / `&[u8]` SROA: `2 x OP_COPY(TY_I64)` from `(16, 24)` -> `(32, 40)` copy-propagates,
        //    DCEs BOTH dead 8-byte copy ops completely, and promotes the remaining leaf to frameless (`flags == 4`)!
        let mut pair64 = vec![
            op(OP_PROLOGUE, TY_I64, 0, 96, 0),
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            op(OP_COPY, TY_I64, 32, 16, 0),
            op(OP_COPY, TY_I64, 40, 24, 0),
            op(OP_ADD, TY_I64, 48, 32, 40),
            op(OP_RETI, TY_I64, 0, 48, 0),
        ];
        let n = optimize_ops(&mut sc, &mut pair64, &mut blocks, 0, false, true);
        assert_eq!(n, 5, "dead 2-word SROA OP_COPY pair must copy-prop and DCE completely");
        assert_eq!((pair64[3].code, pair64[3].a, pair64[3].b), (OP_ADD, 16, 24));
        assert_eq!(pair64[0].flags, 4, "SROA 2-word pair leaf must promote to 0-word frameless prologue");

        // 2a. `(u32, u32)` / `Option<u32>` 8-byte copy BEFORE 4-byte subword accesses at `+0` and `+4`:
        //     `poison_range` MUST walk back across `0xFE` so BOTH `[16..24)` AND `[24..32)` are poisoned (no REG_ONLY_D)!
        let mut subword_after = vec![
            op(OP_PROLOGUE, TY_I64, 0, 96, 0),
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            op(OP_COPY, TY_I64, 24, 16, 0),   // 8-byte write to [24..32) BEFORE 4-byte reads at 24 and 28!
            op(OP_ADD, TY_I32, 32, 24, 28),   // 4-byte reads at 24 (+0) and 28 (+4)
            op(OP_RETI, TY_I32, 0, 32, 0),
        ];
        let n = optimize_ops(&mut sc, &mut subword_after, &mut blocks, 0, false, true);
        assert_eq!(n, 5, "mixed 8B/4B overlap must NOT copy-prop or DCE the 8-byte copy");
        assert_eq!(subword_after[2].flags & FLAG_REG_ONLY_D, 0, "8B copy overlapping +4 read must NEVER be REG_ONLY_D");
        assert_eq!(subword_after[0].flags, 0, "subword-overlapping 8B copy must stay framed");

        // 2b. Reverse order: 4-byte writes at `+0` (16) and `+4` (20) BEFORE 8-byte copy from 16 -> 24:
        //     `poison_range` MUST poison BOTH 16 and 20 so NEITHER 4-byte write gets REG_ONLY_D!
        let mut subword_before = vec![
            op(OP_PROLOGUE, TY_I64, 0, 96, 0),
            Op { code: OP_PARAM, ty: TY_I32, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I32, flags: 1, d: 20, a: 0, b: 0 },
            op(OP_COPY, TY_I64, 24, 16, 0),   // 8-byte read of [16..24) AFTER 4-byte writes at 16 and 20!
            op(OP_RETI, TY_I64, 0, 24, 0),
        ];
        let n = optimize_ops(&mut sc, &mut subword_before, &mut blocks, 0, false, true);
        assert_eq!(n, 5);
        assert_eq!(subword_before[1].flags & FLAG_REG_ONLY_D, 0, "4B write at +0 overlapping 8B copy must not be REG_ONLY_D");
        assert_eq!(subword_before[2].flags & FLAG_REG_ONLY_D, 0, "4B write at +4 overlapping 8B copy must not be REG_ONLY_D");
        assert_eq!(subword_before[0].flags, 0);
    }

    #[test]
    fn peephole_fuses_checked_ovf_into_scalar_sub2_sub3_br_ovf_and_pins_x19() {
        let mut sc = Scratch::default();

        // 1. Real Default `-O0` checked loop (`sum += i; i += 1; if i < n goto loop`) with diverging `panic_blk`:
        //    - `sum += i` -> `OP_ADDOVF_U(sub=2, d=sum, a=sum, b=i)` + `OP_BR_OVF(sub=0)` + `x19..x22` `FLAG_REG_ONLY_D`!
        //    - `i += 1` -> `OP_ADDOVF_U(sub=3, d=i, a=i, b=#1)` + `OP_BR_OVF(sub=0)` + `OP_CONST 1` DCE'd + `FLAG_REG_ONLY_D`!
        //    - Both intermediate `OP_COPY` ops coalesced & compacted out!
        // Block 0 = loop head (op 4), Block 1 = panic_blk (op 14).
        let mut loop_ovf = vec![
            op(OP_PROLOGUE, TY_I64, 0, 128, 0),            // 0
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 }, // 1: n @ 16
            op(OP_CONST, TY_I64, 24, 0, 0),                // 2: i @ 24 = 0
            op(OP_CONST, TY_I64, 32, 0, 0),                // 3: sum @ 32 = 0
            // --- block 0 (loop head = op 4) ---
            op(OP_ADDOVF_U, TY_I64, 48, 32, 24),           // 4: pair @ 48..57 = sum + i
            op(OP_JMPNZ, TY_I8, 0, 56, 1),                 // 5: if pair.1 -> panic_blk (1)
            op(OP_COPY, TY_I64, 32, 48, 0),                // 6: sum = pair.0
            op(OP_CONST, TY_I64, 64, 1, 0),                // 7: one @ 64 = 1
            op(OP_ADDOVF_U, TY_I64, 80, 24, 64),           // 8: pair2 @ 80..89 = i + 1
            op(OP_JMPNZ, TY_I8, 0, 88, 1),                 // 9: if pair2.1 -> panic_blk (1)
            op(OP_COPY, TY_I64, 24, 80, 0),                // 10: i = pair2.0
            op(OP_JMP_ULT, TY_I64, 0, 24, 16),             // 11: if i < n -> loop (0)
            op(OP_RETI, TY_I64, 0, 32, 0),                 // 12: return sum
            // --- block 1 (panic_blk = op 13) ---
            op(OP_TRAP, TY_I8, 0, 0, 0),                   // 13
        ];
        let mut blocks = vec![4u32, 13u32];
        let n = optimize_ops(&mut sc, &mut loop_ovf, &mut blocks, 0, false, true);
        // Compacted out: op 6 (`sum = copy`), op 7 (`const 1`), op 10 (`i = copy`) -> 14 - 3 = 11 ops!
        assert_eq!(n, 11, "both pair copies and OP_CONST 1 must coalesce/DCE out");
        // Op 4: `sum += i` (`OP_ADDOVF_U sub=2, d=32, a=32, b=24`) + `x19..x22` `FLAG_REG_ONLY_D`!
        assert_eq!((loop_ovf[4].code, loop_ovf[4].flags & 7), (OP_ADDOVF_U, 2));
        assert_eq!((loop_ovf[4].d, loop_ovf[4].a, loop_ovf[4].b), (32, 32, 24));
        assert!(fd(loop_ovf[4].flags) >= 4 && (loop_ovf[4].flags & FLAG_REG_ONLY_D) != 0);
        assert!(ca(loop_ovf[4].flags) >= 4 && cb(loop_ovf[4].flags) >= 4);
        assert_eq!((loop_ovf[5].code, loop_ovf[5].flags & 7, loop_ovf[5].b), (OP_BR_OVF, 0, 1));
        // Op 6: `i += #1` (`OP_ADDOVF_U sub=3, d=24, a=24, b=1`) + `CB == 0` + `x19..x22` `FLAG_REG_ONLY_D`!
        assert_eq!((loop_ovf[6].code, loop_ovf[6].flags & 7), (OP_ADDOVF_U, 3));
        assert_eq!((loop_ovf[6].d, loop_ovf[6].a, loop_ovf[6].b), (24, 24, 1));
        assert!(fd(loop_ovf[6].flags) >= 4 && (loop_ovf[6].flags & FLAG_REG_ONLY_D) != 0);
        assert!(ca(loop_ovf[6].flags) >= 4 && cb(loop_ovf[6].flags) == 0);
        assert_eq!((loop_ovf[7].code, loop_ovf[7].flags & 7, loop_ovf[7].b), (OP_BR_OVF, 0, 1));
        assert_eq!(blocks, vec![4, 10], "block_first_ops must remap panic_blk from 13 -> 10");

        // 2. Guard: user `let (v, ovf) = a.overflowing_sub(1); if ovf { return a; } a = v; return a;`
        //    `ovf_blk` reads & returns `a`, so `OP_COPY(a, v)` MUST NOT coalesce into `OP_SUBOVF_U.d = a`!
        let mut user_ovf = vec![
            op(OP_PROLOGUE, TY_I64, 0, 96, 0),             // 0
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 }, // 1: a @ 16
            op(OP_CONST, TY_I64, 24, 1, 0),                // 2: one @ 24
            op(OP_SUBOVF_U, TY_I64, 32, 16, 24),           // 3: pair @ 32..41 = a - 1
            op(OP_JMPNZ, TY_I8, 0, 40, 0),                 // 4: if pair.1 -> ovf_blk (0)
            op(OP_COPY, TY_I64, 16, 32, 0),                // 5: a = pair.0
            op(OP_RETI, TY_I64, 0, 16, 0),                 // 6: return a
            // --- block 0 (ovf_blk = op 7): returns ORIGINAL `a`! ---
            op(OP_RETI, TY_I64, 0, 16, 0),                 // 7
        ];
        let mut ublocks = vec![7u32];
        let n = optimize_ops(&mut sc, &mut user_ovf, &mut ublocks, 0, false, true);
        // `const 1` folds into `sub=3` and compacts out (8 -> 7 ops), `OP_COPY(16, 32)` MUST survive!
        assert_eq!(n, 7);
        assert_eq!((user_ovf[2].code, user_ovf[2].flags & 7, user_ovf[2].d), (OP_SUBOVF_U, 3, 32));
        assert_eq!((user_ovf[3].code, user_ovf[3].flags & 7), (OP_BR_OVF, 1));
        assert_eq!((user_ovf[4].code, user_ovf[4].d, user_ovf[4].a), (OP_COPY, 16, 32));
    }

    #[test]
    fn callee_saved_x19_x26_and_x15_scratch_pack_4bit_tags_without_dead_d_collision() {
        let mut sc = Scratch::default();

        // 1. 8-slot hot loop -> 4 callee-saved pairs (`x19..x26`, tags `4..=7, 9..=12`), `OP_PROLOGUE(TY_PTR, sub=6, +64B)`,
        //    `OP_RETI(sub=5)`, and bit 15 (`FLAG_FD_HI`) on `k in 9..=12` MUST NEVER be misread as `FLAG_DEAD_D`!
        let mut loop8 = vec![
            op(OP_PROLOGUE, TY_I64, 0, 128, 0),
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 2, d: 32, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 3, d: 40, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 4, d: 48, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 5, d: 56, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 6, d: 64, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 7, d: 72, a: 0, b: 0 },
            // Block 0 (loop head = op 9)
            op(OP_CALL, TY_I64, 0, 7, 0),
            op(OP_ADD, TY_I64, 16, 16, 24),
            op(OP_ADD, TY_I64, 24, 24, 32),
            op(OP_ADD, TY_I64, 32, 32, 40),
            op(OP_ADD, TY_I64, 40, 40, 48),
            op(OP_ADD, TY_I64, 48, 48, 56),
            op(OP_ADD, TY_I64, 56, 56, 64),
            op(OP_ADD, TY_I64, 64, 64, 72),
            op(OP_ADD, TY_I64, 72, 72, 16),
            op(OP_JMP_ULT, TY_I64, 0, 16, 72),
            op(OP_RETI, TY_I64, 0, 16, 0),
        ];
        let mut blocks8 = vec![9u32];
        let n8 = optimize_ops(&mut sc, &mut loop8, &mut blocks8, 0, false, true);
        assert_eq!(n8, 20);
        assert_eq!(
            (loop8[0].ty, loop8[0].flags, loop8[0].a),
            (TY_PTR, 6, 192),
            "8 pinned slots < 4 KiB -> TY_PTR prologue sub=6, a+64"
        );
        assert_eq!(loop8[19].flags & 7, 5, "8 pinned slots -> OP_RETI sub=5");
        let mut param_tags: Vec<u16> = (1..=8).map(|i| fd(loop8[i].flags)).collect();
        param_tags.sort_unstable();
        assert_eq!(param_tags, vec![4, 5, 6, 7, 9, 10, 11, 12], "all 8 callee-saved tags x19..x26 must be assigned");
        for i in 1..=8 {
            assert_ne!(loop8[i].flags & FLAG_REG_ONLY_D, 0);
            assert!(!has_dead_d(loop8[i].flags), "FLAG_FD_HI on pinned tags 9..=12 must not collide with FLAG_DEAD_D");
            if fd(loop8[i].flags) >= 9 {
                assert_ne!(loop8[i].flags & FLAG_FD_HI, 0);
            }
        }
        assert!(ca(loop8[19].flags) >= 4, "OP_RETI must read pinned slot 16 directly from callee-saved reg");

        // 2. 6-slot hot loop -> 3 callee-saved pairs (`x19..x24`), `OP_PROLOGUE(TY_PTR, sub=5, +48B)`, `OP_RETI(sub=4)`.
        let mut loop6 = vec![
            op(OP_PROLOGUE, TY_I64, 0, 128, 0),
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 2, d: 32, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 3, d: 40, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 4, d: 48, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 5, d: 56, a: 0, b: 0 },
            op(OP_CALL, TY_I64, 0, 7, 0),
            op(OP_ADD, TY_I64, 16, 16, 24),
            op(OP_ADD, TY_I64, 24, 24, 32),
            op(OP_ADD, TY_I64, 32, 32, 40),
            op(OP_ADD, TY_I64, 40, 40, 48),
            op(OP_ADD, TY_I64, 48, 48, 56),
            op(OP_ADD, TY_I64, 56, 56, 16),
            op(OP_JMP_ULT, TY_I64, 0, 16, 56),
            op(OP_RETI, TY_I64, 0, 16, 0),
        ];
        let mut blocks6 = vec![7u32];
        let n6 = optimize_ops(&mut sc, &mut loop6, &mut blocks6, 0, false, true);
        assert_eq!(n6, 16);
        assert_eq!((loop6[0].ty, loop6[0].flags, loop6[0].a), (TY_PTR, 5, 176));
        assert_eq!(loop6[15].flags & 7, 4);

        // 3. 4-arg frameless leaf using 4th scratch register `x15` (`k = 13`): promotes to `OP_PROLOGUE(sub=4, a=0)`!
        let mut leaf4 = vec![
            op(OP_PROLOGUE, TY_I64, 0, 128, 0),
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 2, d: 32, a: 0, b: 0 },
            Op { code: OP_PARAM, ty: TY_I64, flags: 3, d: 40, a: 0, b: 0 },
            op(OP_ADD, TY_I64, 48, 16, 24),
            op(OP_ADD, TY_I64, 56, 48, 32),
            op(OP_ADD, TY_I64, 64, 56, 40),
            op(OP_RETI, TY_I64, 0, 64, 0),
        ];
        let mut blocks4 = vec![];
        let n4 = optimize_ops(&mut sc, &mut leaf4, &mut blocks4, 0, false, true);
        assert_eq!(n4, 9);
        assert_eq!((leaf4[0].ty, leaf4[0].flags, leaf4[0].a), (TY_I64, 4, 0), "4-arg leaf must promote to frameless");
        assert_eq!(leaf4[8].flags & 7, 1);
        assert_eq!(fd(leaf4[4].flags), 13, "4th arg must use x15 (k=13)");
        assert_ne!(leaf4[4].flags & FLAG_REG_ONLY_D, 0);
        assert!(!has_dead_d(leaf4[4].flags), "x15 (k=13) sets FLAG_FD_HI and must not be read as FLAG_DEAD_D");
        assert_eq!(cb(leaf4[7].flags), 13, "OP_ADD must consume 4th arg from CB=13 (x15)");
        assert!(has_dead_d(leaf4[5].flags) && has_dead_d(leaf4[6].flags) && has_dead_d(leaf4[7].flags));
    }

    #[test]
    fn peephole_strength_reduces_pow2_udiv_urem_mul_and_folds_const_branches() {
        let mut sc = Scratch::default();

        // 1. Checked unsigned `x / 8` + `y % 16` + `z * 4` + checked `x << 13`:
        //    Dead `jmp_eq(8, 0)` and `jmp_ult(63, 13)` fold to NOP, all dead constants DCE out,
        //    `UDIV 8 -> LSHRI 3`, `UREM 16 -> ANDI 15`, `MUL 4 -> SHLI 2`, `SHL 13 -> SHLI 13`!
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 160, 0),            // 0
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 }, // 1: x
            op(OP_CONST, TY_I64, 24, 8, 0),                // 2: d = 8
            op(OP_CONST, TY_I64, 32, 0, 0),                // 3: zero = 0
            op(OP_JMP_EQ, TY_I64, 0, 24, 32),              // 4: if 8 == 0 goto panic (dead!)
            op(OP_UDIV, TY_I64, 40, 16, 24),               // 5: x / 8 -> LSHRI 3
            op(OP_CONST, TY_I64, 48, 16, 0),               // 6: 16
            op(OP_UREM, TY_I64, 56, 40, 48),               // 7: % 16 -> ANDI 15
            op(OP_CONST, TY_I64, 64, 4, 0),                // 8: 4
            op(OP_MUL, TY_I64, 72, 56, 64),                // 9: * 4 -> SHLI 2
            op(OP_CONST, TY_I64, 80, 63, 0),               // 10: lim = 63
            op(OP_CONST, TY_I64, 88, 13, 0),               // 11: sh = 13
            op(OP_JMP_ULT, TY_I64, 0, 80, 88),             // 12: if 63 < 13 goto panic (dead!)
            op(OP_SHL, TY_I64, 96, 72, 88),                // 13: << 13 -> SHLI 13
            op(OP_RETI, TY_I64, 0, 96, 0),                 // 14
        ];
        let mut blocks = vec![];
        let n = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false, true);
        assert_eq!(n, 7, "all 6 dead consts and 2 dead panic branches must fold and compact out");
        assert_eq!((ops[2].code, ops[2].b), (OP_LSHRI, 3));
        assert_eq!((ops[3].code, ops[3].b), (OP_ANDI, 15));
        assert_eq!((ops[4].code, ops[4].b), (OP_SHLI, 2));
        assert_eq!((ops[5].code, ops[5].b), (OP_SHLI, 13));
        assert_eq!((ops[0].flags, ops[0].a), (4, 0), "straight-line strength-reduced leaf promotes to frameless");

        // 2. Signed checked `x / 10` (divisor from const slot): `10 == 0` -> NOP, `10 != -1 -> ok` -> `OP_BR(ok)`,
        //    dead `MIN` check in unreachable tail before `ok` compacts out cleanly!
        let mut sdiv = vec![
            op(OP_PROLOGUE, TY_I64, 0, 128, 0),            // 0
            Op { code: OP_PARAM, ty: TY_I64, flags: 0, d: 16, a: 0, b: 0 }, // 1: x
            op(OP_CONST, TY_I64, 24, 10, 0),               // 2: r = 10
            op(OP_CONST, TY_I64, 32, 0, 0),                // 3: zero = 0
            op(OP_JMP_EQ, TY_I64, 1, 24, 32),              // 4: if 10 == 0 goto panic(1) -> NOP
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 40, a: u32::MAX, b: u32::MAX }, // 5: m1 = -1
            op(OP_JMP_NE, TY_I64, 0, 24, 40),              // 6: if 10 != -1 goto ok(0) -> OP_BR(0)
            Op { code: OP_CONST, ty: TY_I64, flags: 0, d: 48, a: 0, b: 0x8000_0000 }, // 7: MIN (dead tail!)
            op(OP_JMP_EQ, TY_I64, 1, 16, 48),              // 8: if x == MIN goto panic(1) (dead tail!)
            // Block 0 (`ok` = op 9)
            op(OP_SDIV, TY_I64, 56, 16, 24),               // 9
            op(OP_RETI, TY_I64, 0, 56, 0),                 // 10
            // Block 1 (`panic` = op 11)
            op(OP_TRAP, TY_I8, 0, 0, 0),                   // 11
        ];
        let mut sblocks = vec![9u32, 11u32];
        let sn = optimize_ops(&mut sc, &mut sdiv, &mut sblocks, 0, false, true);
        // Surviving ops: prologue(0), param(1), const 10(2), br ok(3), sdiv(4), reti(5), trap(6) = 7 ops!
        assert_eq!(sn, 7, "zero/m1/MIN dead checks and constants must compact out");
        assert_eq!((sdiv[3].code, sdiv[3].a), (OP_BR, 0));
        assert_eq!(sdiv[4].code, OP_SDIV);
        assert_eq!(sblocks, vec![4, 6]);
    }

    #[test]
    fn op_retval_narrow_and_hi_x1_pin_and_cache_without_false_x0_forward() {
        let mut sc = Scratch::default();
        // 1. Entry padless `OP_CALL` -> `(OP_RETVAL, TY_I32, sub=0)` & `(OP_RETVAL, TY_I64, sub=1)` live across
        //    subsequent calls: both pin to `x19`/`x20` with `FLAG_REG_ONLY_D` (`1w` `mov w19, w0` / `mov x20, x1`).
        let mut pinned = vec![
            op(OP_PROLOGUE, TY_I64, 0, 128, 0),                             // 0
            op(OP_CALL, TY_I64, 0, 1, 0),                                   // 1
            Op { code: OP_RETVAL, ty: TY_I32, flags: 0, d: 16, a: 0, b: 0 }, // 2: w0 -> x19
            Op { code: OP_RETVAL, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 }, // 3: x1 -> x20
            Op { code: OP_ARG, ty: TY_I32, flags: 0, d: 0, a: 16, b: 0 },   // 4
            Op { code: OP_ARG, ty: TY_I64, flags: 1, d: 0, a: 24, b: 0 },   // 5
            op(OP_CALL, TY_I64, 0, 2, 0),                                   // 6
            op(OP_ADD, TY_I32, 32, 16, 16),                                 // 7
            Op { code: OP_ARG, ty: TY_I32, flags: 0, d: 0, a: 32, b: 0 },   // 8
            op(OP_CALL, TY_I64, 0, 3, 0),                                   // 9
            op(OP_ADD, TY_I64, 40, 24, 24),                                 // 10
            op(OP_RETI, TY_I64, 0, 40, 0),                                  // 11
        ];
        let mut blocks = vec![];
        let n = optimize_ops(&mut sc, &mut pinned, &mut blocks, 0, false, true);
        assert_eq!(n, 12);
        assert_eq!(pinned[2].flags & 7, 0);
        assert_eq!(pinned[3].flags & 7, 1);
        assert!(fd(pinned[2].flags) >= 4, "narrow OP_RETVAL(TY_I32, sub=0) must pin to x19..x26");
        assert!(fd(pinned[3].flags) >= 4, "hi OP_RETVAL(TY_I64, sub=1) must pin to x19..x26");
        assert_ne!(pinned[2].flags & FLAG_REG_ONLY_D, 0, "pinned OP_RETVAL(TY_I32) must earn FLAG_REG_ONLY_D");
        assert_ne!(pinned[3].flags & FLAG_REG_ONLY_D, 0, "pinned OP_RETVAL(TY_I64, sub=1) must earn FLAG_REG_ONLY_D");
        assert_eq!(ca(pinned[7].flags), fd(pinned[2].flags));
        assert_eq!(ca(pinned[10].flags), fd(pinned[3].flags));

        // 2. `(OP_RETVAL, TY_I64, sub=1)` (`x1`) MUST NEVER forward via `r0` (`x0`) or receive `FLAG_DEAD_D`;
        //    instead Pass F caches it in `x12` with `FLAG_REG_ONLY_D` (`mov x12, x1`).
        let mut hi_only = vec![
            op(OP_PROLOGUE, TY_I64, 0, 128, 0),                             // 0
            op(OP_CALL, TY_I64, 0, 1, 0),                                   // 1
            Op { code: OP_RETVAL, ty: TY_I64, flags: 1, d: 24, a: 0, b: 0 }, // 2: x1
            op(OP_ADDI, TY_I64, 32, 24, 5),                                 // 3: single adjacent use
            op(OP_RETI, TY_I64, 0, 32, 0),                                  // 4
        ];
        assert_eq!(gpr_fwd_prod_kind(&hi_only[2]), 0, "OP_RETVAL(sub=1) lives in x1, not x0");
        assert!(!exact_can_forward(&hi_only[2], &hi_only[3]), "OP_RETVAL(sub=1) must never forward x0");
        let hn = optimize_ops(&mut sc, &mut hi_only, &mut blocks, 0, false, true);
        assert_eq!(hn, 5);
        assert!(!has_dead_d(hi_only[2].flags), "OP_RETVAL(sub=1) must not get FLAG_DEAD_D");
        assert_eq!(fd(hi_only[2].flags), 1, "OP_RETVAL(sub=1) must cache in x12");
        assert_ne!(hi_only[2].flags & FLAG_REG_ONLY_D, 0, "OP_RETVAL(sub=1) must earn FLAG_REG_ONLY_D");
        assert_eq!(ca(hi_only[3].flags), 1, "consumer must read OP_RETVAL(sub=1) from x12");

        // 3. Narrow `(OP_RETVAL, TY_I8/TY_I16/TY_I32, sub=0)` adjacent to single consumer gets Pass F `x12` +
        //    `FLAG_REG_ONLY_D` (`uxtb`/`uxth`/`mov w12, w0`), NOT `FLAG_DEAD_D`.
        for ty in [TY_I8, TY_I16, TY_I32] {
            let mut narrow = vec![
                op(OP_PROLOGUE, TY_I64, 0, 128, 0),                         // 0
                op(OP_CALL, TY_I64, 0, 1, 0),                               // 1
                Op { code: OP_RETVAL, ty, flags: 0, d: 16, a: 0, b: 0 },    // 2
                op(OP_ADDI, ty, 24, 16, 1),                                 // 3
                op(OP_RETI, ty, 0, 24, 0),                                  // 4
            ];
            let nn = optimize_ops(&mut sc, &mut narrow, &mut blocks, 0, false, true);
            assert_eq!(nn, 5);
            assert!(!has_dead_d(narrow[2].flags), "narrow OP_RETVAL(ty={ty}) must not get FLAG_DEAD_D");
            assert_eq!(fd(narrow[2].flags), 1, "narrow OP_RETVAL(ty={ty}) must cache in x12");
            assert_ne!(narrow[2].flags & FLAG_REG_ONLY_D, 0, "narrow OP_RETVAL(ty={ty}) must earn FLAG_REG_ONLY_D");
            assert_eq!(ca(narrow[3].flags), 1, "consumer must read narrow OP_RETVAL(ty={ty}) from x12");
        }
    }

    #[test]
    fn fuse_icmp_zext_jmp_folds_niche_option_branch() {
        let mut sc = Scratch::default();
        // `c = OP_ICMP_NE(ptr, #0); z = OP_ZEXT(TY_I8 -> TY_I64, c); OP_JMP_EQ(z, #1, blk)`
        // (emitted by branchless `Option<&T>` `if let Some(...)`) must collapse into one `OP_JMP_NE(ptr, #0, blk)`.
        for (jmp_code, imm, want_code) in [
            (OP_JMP_EQ, 1u32, OP_JMP_NE),
            (OP_JMP_NE, 0u32, OP_JMP_NE),
            (OP_JMP_EQ, 0u32, OP_JMP_EQ),
            (OP_JMP_NE, 1u32, OP_JMP_EQ),
        ] {
            let mut ops = vec![
                op(OP_PROLOGUE, TY_I64, 0, 128, 0),                                   // 0
                op(OP_PARAM, TY_I64, 16, 0, 0),                                       // 1: ptr
                op(OP_CONST, TY_I64, 24, 0, 0),                                       // 2: #0
                op(OP_ICMP_NE, TY_I64, 32, 16, 24),                                   // 3: c = ptr != 0
                Op { code: OP_ZEXT, ty: TY_I64, flags: TY_I8 as u16, d: 40, a: 32, b: 0 }, // 4: z = zext(c)
                op(OP_CONST, TY_I64, 48, imm, 0),                                     // 5: #imm
                op(jmp_code, TY_I64, 0, 40, 48),                                      // 6: jmp if z ==/!= #imm -> blk 0
                op(OP_CONST, TY_I64, 56, 7, 0),                                       // 7
                op(OP_RETI, TY_I64, 0, 56, 0),                                        // 8
                op(OP_CONST, TY_I64, 56, 9, 0),                                       // 9 (blk 0)
                op(OP_RETI, TY_I64, 0, 56, 0),                                        // 10
            ];
            let mut blocks = vec![9u32];
            let n = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false, true);
            assert!(
                !ops[..n].iter().any(|o| matches!(o.code, OP_ICMP_EQ..=OP_ICMP_SLE | OP_ZEXT)),
                "icmp + zext must be eliminated for jmp_code={jmp_code} imm={imm}: {:?}",
                &ops[..n]
            );
            let jmp = ops[..n].iter().find(|o| o.code == want_code).expect("fused OP_JMP_* must exist");
            assert_eq!(jmp.flags & 7, 1, "fused jump must fold #0 into immediate sub=1");
            assert_eq!(jmp.a, 16);
            assert_eq!(jmp.b, 0);
        }
    }

    #[test]
    fn dce_eliminates_dead_globaladdr_and_funcaddr_and_preserves_live() {
        let mut sc = Scratch::default();
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 128, 0),    // 0
            op(OP_GLOBALADDR, TY_PTR, 16, 0x10, 0), // 1: dead Location::caller()
            op(OP_FUNCADDR, TY_PTR, 24, 3, 0),      // 2: dead fn ptr
            op(OP_GLOBALADDR, TY_PTR, 32, 0x20, 0), // 3: live global
            op(OP_RETI, TY_I64, 0, 32, 0),          // 4
        ];
        let mut blocks = vec![];
        let n = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false, true);
        assert_eq!(n, 3, "dead GLOBALADDR and FUNCADDR must be DCE'd: {:?}", &ops[..n]);
        assert_eq!(ops[1].code, OP_GLOBALADDR);
        assert_eq!(ops[1].a, 0x20);
        assert_eq!(ops[2].code, OP_RETI);
    }

    #[test]
    fn narrow_bitwise_and_xori_earn_direct_reg_only_d() {
        let mut sc = Scratch::default();
        // 1. `!bool` (`OP_XOR TY_I8, a, #1`) folds to `OP_XORI TY_I8, #1` and earns `CA + FD | FLAG_REG_ONLY_D`
        //    (1w direct-reg `eor w{rd}, w{ra}, #1`) and promotes to a frameless leaf!
        let mut ops = vec![
            op(OP_PROLOGUE, TY_I64, 0, 128, 0), // 0
            op(OP_PARAM, TY_I8, 16, 0, 0),      // 1: bool arg -> w12
            op(OP_CONST, TY_I8, 24, 1, 0),      // 2: #1 (folded into OP_XORI and DCE'd)
            op(OP_XOR, TY_I8, 32, 16, 24),      // 3: !arg -> OP_XORI TY_I8, #1 -> w13 (REG_ONLY_D)
            op(OP_RETI, TY_I8, 0, 32, 0),       // 4: return !arg
        ];
        let mut blocks = vec![];
        let n = optimize_ops(&mut sc, &mut ops, &mut blocks, 0, false, true);
        assert_eq!(n, 4, "OP_CONST #1 must fold into OP_XORI and DCE: {:?}", &ops[..n]);
        assert_eq!(ops[2].code, OP_XORI);
        assert_eq!(ops[2].b, 1);
        assert_ne!(ca(ops[2].flags), 0, "OP_XORI must consume cached CA");
        assert_ne!(fd(ops[2].flags), 0, "OP_XORI TY_I8 must allocate FD");
        assert_ne!(ops[2].flags & FLAG_REG_ONLY_D, 0, "OP_XORI TY_I8 must earn FLAG_REG_ONLY_D");
        assert_eq!(ops[0].a, 0, "frameless leaf must promote `!bool` to 0-byte frame");

        // 2. `TY_I8` `OP_AND` + `OP_LSHRI` earn `FLAG_REG_ONLY_D` when inputs & outputs are cacheable, and do NOT
        //    stamp `FD` when `!reg_only` (non-cacheable escape).
        let mut ops2 = vec![
            op(OP_PROLOGUE, TY_I64, 0, 128, 0), // 0
            op(OP_PARAM, TY_I8, 16, 0, 0),      // 1: a -> w12
            op(OP_PARAM, TY_I8, 24, 1, 0),      // 2: b -> w13
            op(OP_AND, TY_I8, 32, 16, 24),      // 3: c = a & b -> 1w direct-reg
            op(OP_LSHRI, TY_I8, 40, 32, 3),     // 4: d = c >> 3 -> 1w direct-reg
            op(OP_RETI, TY_I8, 0, 40, 0),       // 5
        ];
        let n2 = optimize_ops(&mut sc, &mut ops2, &mut blocks, 0, false, true);
        assert_eq!(n2, 6);
        assert_ne!(ops2[3].flags & FLAG_REG_ONLY_D, 0, "TY_I8 OP_AND must earn FLAG_REG_ONLY_D");
        assert_ne!(ops2[4].flags & FLAG_REG_ONLY_D, 0, "TY_I8 OP_LSHRI must earn FLAG_REG_ONLY_D");
        assert_eq!(ops2[0].a, 0, "frameless leaf must promote narrow bitwise chain");
    }
}
