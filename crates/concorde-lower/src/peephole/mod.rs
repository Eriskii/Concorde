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
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};


pub(crate) mod classify;
mod compact;
mod fuse;
mod regalloc;
#[cfg(test)]
pub(crate) use regalloc::optimize_ops_with_depth;
#[cfg(test)]
mod tests;

use classify::{is_ovf_cand_op, target_block_of};
use regalloc::optimize_ops_inner;

pub(super) const NOP: Op = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
/// Maximum function op count optimized on normal builds (proc-macro host builds have no cap).
/// Passes A–G are strictly O(L) linear time, so covering up to 6144 ops gives large `-O0` match/typeck functions
/// full loop-weighted `x19..x26` pinning, `x12..x15` BB caching, and `ICMP+JMP`/`PTRIDX` fusion without tail
/// stragglers on giant generated tables.
pub(crate) const NORMAL_MAX_OPS: usize = 6144;
/// `OP_PROLOGUE.d` tag bit certifying a contiguous `Base::Far` block at `[d & 0xFFFF, frame)` (`align = 1 << ((d >> 24) & 7)`).
pub(crate) const COMPACT_FAR_BIT: u32 = 0x8000_0000;
/// Direct scalar slots always live below 32 KiB (`reach(8) == 32768`); higher offsets belong to `Far`/`Huge` objects.
pub(super) const MAX_SLOT_TABLE: usize = 32768;

/// 4-bit register-cache tags matching `concorde-codegen` (`opcodes.rs` / `tables.rs` / `cg_prelude.metal`):
/// - Scratch caller-saved (`x12..x15`): `1, 2, 3, 13`.
/// - Callee-saved (`x19..x26`): `4, 5, 6, 7, 9, 10, 11, 12`.
pub(super) const SCRATCH_TAGS: [u16; 4] = [1, 2, 3, 13];
pub(super) const PIN_TAGS: [u16; 8] = [4, 5, 6, 7, 9, 10, 11, 12];

#[inline]
pub(super) fn is_scratch_tag(k: u32) -> bool {
    matches!(k, 1..=3 | 13)
}

/// Cache-packed per-slot metadata (`8` B = 1 cache line instead of 4 separate arrays).
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct SlotMeta {
    pub(super) epoch: u16,
    /// `0` untouched, `1`/`2`/`4`/`8` clean single-width slot head, `0xFE` continuation byte, `0xFF` poisoned.
    pub(super) sz: u8,
    pub(super) _pad: u8,
    pub(super) reads: u16,
    pub(super) writes: u16,
}

/// Tag bit in `BbSlot::val_tag_idx`: `0` = index into `Scratch::const_vals`, `1` = index into `Scratch::addi_vals`.
/// Constant and pointer-offset facts on a slot are mutually exclusive within a basic block.
pub(super) const BB_VAL_ADDI: u16 = 0x8000;
pub(super) const BB_VAL_IDX_MASK: u16 = 0x7FFF;

/// Cache-packed per-BB copy + mutually-exclusive const/addi tracking (`8` B power-of-2 word instead of 6 arrays).
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct BbSlot {
    pub(super) copy_ep: u16,
    pub(super) copy_src: u16,
    pub(super) val_ep: u16,
    pub(super) val_tag_idx: u16,
}

impl BbSlot {
    #[inline]
    pub(super) fn const_idx(self, bb_ep: u16) -> Option<usize> {
        (self.val_ep == bb_ep && (self.val_tag_idx & BB_VAL_ADDI) == 0).then_some(self.val_tag_idx as usize)
    }

    #[inline]
    pub(super) fn addi_idx(self, bb_ep: u16) -> Option<usize> {
        (self.val_ep == bb_ep && (self.val_tag_idx & BB_VAL_ADDI) != 0)
            .then_some((self.val_tag_idx & BB_VAL_IDX_MASK) as usize)
    }
}

/// Cache-packed Pass D2 (`x19..x26`) pinning metadata (`8` B = 1 cache line, lazily resized up to `16384`).
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct PinSlot {
    pub(super) bad: u16,
    pub(super) cached: u16,
    pub(super) seg: u16,
    pub(super) bb0: u8,
    pub(super) max_depth: u8,
}

/// Epoch-stamped per-slot forward-use state for Pass F's O(BB_LEN) backward summary pass.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct BbUseSlot {
    pub(super) ep: u16,
    pub(super) redefined: u8,
    pub(super) _pad: u8,
    pub(super) uses: u32,
    pub(super) cacheable: u32,
    pub(super) first_use: u32,
    pub(super) last_use: u32,
}

/// Precomputed intra-BB use summary for op `i`'s defined clean scalar slot in Pass F.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct BbDefInfo {
    pub(super) uses: u32,
    pub(super) cacheable: u32,
    pub(super) first_use: u32,
    pub(super) last_use: u32,
    pub(super) redefined: bool,
}

/// Reusable per-shard / per-worker scratch buffers (zero per-function heap allocations; cache-packed AoS arrays).
#[derive(Default)]
pub struct Scratch {
    /// Current per-function generation for `slots[off].epoch`.
    pub(super) epoch: u16,
    pub(super) slots: Vec<SlotMeta>,
    /// Current intra-BB generation for `bb[off].{copy_ep, const_ep, addi_ep}` (O(1) reset per basic block).
    pub(super) bb_epoch: u16,
    pub(super) bb: Vec<BbSlot>,
    /// Current intra-BB generation for Pass F's O(L) backward use-summary table (`bb_use`).
    pub(super) bb_use_epoch: u16,
    pub(super) bb_use: Vec<BbUseSlot>,
    pub(super) bb_def_info: Vec<BbDefInfo>,
    pub(super) const_vals: Vec<u64>,
    /// Active copy-prop destination slots in the current basic block (for O(active) invalidation on writes).
    pub(super) copy_active: Vec<u16>,
    /// Per-BB pointer-offset tracking (`d = OP_ADDI(base, off)`) for folding into `OP_LOAD` / `OP_STORE`.
    pub(super) addi_vals: Vec<(u16, u32)>,
    pub(super) addi_active: Vec<u16>,
    /// Per-op basic-block head marker (`0..len`, includes fallthroughs after branches).
    pub(super) is_head: Vec<bool>,
    /// Per-op explicit branch/landing-pad target marker (`0..len`, strictly from `block_first_ops`).
    pub(super) is_target: Vec<bool>,
    /// Compaction index map (`0..=len`) for remapping `block_first_op`.
    pub(super) remap: Vec<u32>,
    /// Reusable block-id and block-first-op scratch buffers for `optimize_and_prune_reachable`.
    pub(super) fn_blocks: Vec<u32>,
    pub(super) fn_block_ops: Vec<u32>,
    pub(super) live_mask: Vec<bool>,
    /// Reusable whole-function `x19..x26` pinning scratch buffers (lazily grown up to `16384` in Pass D2).
    pub(super) pin: Vec<PinSlot>,
    pub(super) pin_cands: Vec<(u32, u32, u8, bool)>,
    /// Reusable O(L) back-edge loop nesting depth buffers for Pass D2 when `mid_opt` loop depths are absent (`-O0`).
    pub(super) loop_diff: Vec<i16>,
    pub(super) loop_depth: Vec<u8>,
    /// Clean scalar slot head offsets discovered in Pass A (avoids O(`max_off`) fills/scans in Passes C & D2).
    pub(super) clean_heads: Vec<u32>,
    /// Reusable Pass D1.5 (`compact_clean_scalar_slots`) scratch buffers (zero per-function heap allocations).
    compact: compact::CompactScratch,
}

impl Scratch {
    #[inline]
    pub(super) fn ensure_slot_cap(&mut self, need: usize) {
        if self.slots.len() < need {
            let cap = need.next_multiple_of(1024).min(MAX_SLOT_TABLE);
            self.slots.resize(cap, SlotMeta::default());
            self.bb.resize(cap, BbSlot::default());
            self.bb_use.resize(cap, BbUseSlot::default());
        }
    }

    pub(super) fn reset_epoch(&mut self, max_off: usize) {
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

    pub(super) fn begin_fn(&mut self, max_off: usize, len: usize) {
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
    pub(super) fn begin_bb(&mut self) {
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
    pub(super) fn begin_bb_use(&mut self) -> u16 {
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
    pub(super) fn touch(&mut self, off: usize) {
        let s = &mut self.slots[off];
        if s.epoch != self.epoch {
            *s = SlotMeta { epoch: self.epoch, sz: 0, _pad: 0, reads: 0, writes: 0 };
        }
    }

    #[inline]
    pub(super) fn clean_size(&self, off: u32, max_off: usize) -> u8 {
        let i = off as usize;
        if i < max_off {
            let s = self.slots[i];
            if s.epoch == self.epoch && (1..=8).contains(&s.sz) { s.sz } else { 0 }
        } else {
            0
        }
    }

    #[inline]
    pub(super) fn resolve_block_op(&self, bid: u32, block_first_ops: &[u32]) -> Option<u32> {
        if !self.fn_blocks.is_empty() {
            self.fn_blocks.binary_search(&bid).ok().map(|idx| block_first_ops[idx])
        } else {
            block_first_ops.get(bid as usize).copied()
        }
    }

    #[inline]
    pub(super) fn poison_range(&mut self, lo: usize, hi: usize, max_off: usize) {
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
                    // Never clobber `u32::MAX` (`Measured::forget`): `mf.refs` is stale after `devirt`/`const_spec`
                    // rewrote `OP_CALL` targets, so subsequent `strip::Funcs::reachable` must rescan this fn's ops!
                    if mf.words != u32::MAX {
                        if new_words != u32::MAX {
                            mf.words = new_words;
                        }
                        mf.pads = new_pads;
                    }
                    return true;
                }
            }
            false
        }
    }
}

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
        if is_ovf_cand_op(op) {
            has_ovf_cand = true;
        }
    }
    if out_blocks.len() > 1 {
        out_blocks.sort_unstable();
        out_blocks.dedup();
    }
    (still_has_pad, old_b, has_ovf_cand)
}

/// Strips `op.b = 0` on direct `OP_CALL` ops targeting provably `!may_unwind` callees; returns whether any pad remains.
pub(super) fn strip_fn_pads(fops: &mut [Op], of_id: &[u32], nf: usize, may_unwind: &[bool]) -> bool {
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

/// Computes bottom-up `may_unwind[0..nf]` over reachable live functions in parallel (Phase 1 parallel op scan across
/// `shared_pool()`, Phase 2 linear CSR reverse-call-graph worklist).
pub(super) fn compute_may_unwind(ops: &[Op], plan: &Funcs) -> Vec<bool> {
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

/// Optimizes one standalone function slice `fops[..]` (after `FuncBuilder::finish`) with mid-end + peephole Passes A–G,
/// returning the compacted op count `new_len`. Used by incremental single-fn lowering (`prior_io::lower_dirty_fns`).
pub(crate) fn optimize_single_fn(
    fops: &mut [Op],
    fn_blocks: &[u32],
    fn_block_ops: &mut [u32],
    fn_start: usize,
    unlimited: bool,
    is_x86: bool,
    mid_opt: crate::opt::OptCfg,
) -> usize {
    if fops.len() <= 2 {
        return fops.len();
    }
    let compact_cfg = match fops[0].d {
        2 => Some((0u32, 16u32)),
        tag if tag & COMPACT_FAR_BIT != 0 => Some((tag & 0xFFFF, 1u32 << ((tag >> 24) & 7))),
        _ => None,
    };
    fops[0].d = 0;
    let scalar_lim = match compact_cfg {
        Some((0, _)) => u32::MAX,
        Some((fb, _)) => fb,
        None => 0,
    };
    let (opt_len, loop_depths) = if mid_opt.any() {
        crate::opt::optimize_fn_ir_with_far(fops, fn_blocks, fn_block_ops, fn_start, mid_opt, scalar_lim)
    } else {
        (fops.len(), Vec::new())
    };
    let mut sc = Scratch::default();
    optimize_ops_inner(
        &mut sc,
        &mut fops[..opt_len],
        fn_block_ops,
        fn_start,
        unlimited,
        true,
        is_x86,
        compact_cfg,
        None,
        if loop_depths.is_empty() { None } else { Some(loop_depths.as_slice()) },
        false,
    )
}

/// Fused parallel post-reachability pass (`worklist/names.rs`):
/// 1. When `do_prune_lsda`, computes `may_unwind` bottom-up in parallel (`compute_may_unwind`).
/// 2. In ONE parallel L1-hot pass over reachable live functions needing LSDA stripping and/or deferred peephole:
///    - strips `op.b = 0` on direct `OP_CALL` ops targeting provably `!may_unwind` callees,
///    - runs peephole Passes A–G (`optimize_ops`) on functions marked `OP_PROLOGUE.d == 1` with trailing `OP_NOP` padding,
///    - recomputes `(words, pads)` in-place via `concorde_codegen::unwind::measure_fn_words_and_pads` and updates
///      `plan.words[r]`, `plan.pads[r]`, `m.measured`, and `m.bound_words` without `ms.forget`.
#[cfg(test)]
pub fn optimize_and_prune_reachable(
    m: &mut ModuleBuf,
    plan: &mut Funcs,
    do_prune_lsda: bool,
    do_peephole: bool,
    unlimited: bool,
    is_x86: bool,
    mid_opt: crate::opt::OptCfg,
) {
    optimize_and_prune_reachable_ex(m, plan, do_prune_lsda, do_peephole, unlimited, is_x86, mid_opt, false);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_and_prune_reachable_ex(
    m: &mut ModuleBuf,
    plan: &mut Funcs,
    do_prune_lsda: bool,
    do_peephole: bool,
    unlimited: bool,
    is_x86: bool,
    mid_opt: crate::opt::OptCfg,
    skip_stencil_regalloc: bool,
) {
    let n_ops = m.n_ops;
    let n_blocks = m.n_blocks;
    let nf = plan.starts.len();
    if nf == 0 || (!do_prune_lsda && !do_peephole) {
        return;
    }
    if skip_stencil_regalloc {
        // (An `OP_PTRIDX` by a constant becomes an `OP_ADDI` of type `TY_PTR`.)
        m.has_nonnull = true;
    } else if m.has_nonnull {
        m.clear_nonnull(0..n_ops);
        m.has_nonnull = false;
    }

    let may_unwind: Vec<bool> =
        if do_prune_lsda && plan.live.iter().zip(&plan.pads).any(|(&l, &p)| l && p) {
            let _s = concorde_cpu::trace::span("peephole: compute_may_unwind");
            compute_may_unwind(&m.ops.as_slice()[..n_ops], plan)
        } else {
            Vec::new()
        };
    let has_may_unwind = !may_unwind.is_empty();

    // Skip stencil peephole for regions already compiled directly to native machine code (e.g. TPDE).
    let native_region: Vec<bool> = if m.has_native_fns() {
        let mut nr = vec![false; nf];
        for (fid, slot) in m.native_fns.iter().enumerate().take(m.n_funcs) {
            if slot.is_some()
                && let Some(&r) = plan.of_id.get(fid)
                && (r as usize) < nf
            {
                nr[r as usize] = true;
            }
        }
        nr
    } else {
        Vec::new()
    };

    // Discover `(r, strip_pads, run_peep)` in parallel across `0..nf`, pre-splitting heavy (`>= 256` ops) vs light
    // functions so we avoid 400k+ serial cold `ops[s]` cache misses and a serial partition pass.
    let (mut heavy, light_chunks) = {
        let ops = &m.ops.as_slice()[..n_ops];
        let starts = &plan.starts;
        let live = &plan.live;
        let pads = &plan.pads;
        let native_r = native_region.as_slice();
        par_chunks(
            nf,
            2048,
            4096,
            (Vec::<(usize, bool, bool)>::new(), Vec::<Vec<(usize, bool, bool)>>::new()),
            || (Vec::new(), Vec::new()),
            |l, lo, hi| {
                for r in lo..hi {
                    if !live[r] || (!native_r.is_empty() && native_r[r]) {
                        continue;
                    }
                    let s = starts[r] as usize;
                    let e = starts.get(r + 1).copied().unwrap_or(n_ops as u32) as usize;
                    let strip_pads = has_may_unwind && pads[r];
                    let run_peep = do_peephole && s < e && ops[s].code == OP_PROLOGUE && ops[s].d != 0;
                    if strip_pads || run_peep {
                        if e - s >= 256 {
                            l.0.push((r, strip_pads, run_peep));
                        } else {
                            l.1.push((r, strip_pads, run_peep));
                        }
                    }
                }
            },
            |g, (hv, lt)| {
                g.0.extend(hv);
                if !lt.is_empty() {
                    g.1.push(lt);
                }
            },
        )
    };
    let n_light: usize = light_chunks.iter().map(Vec::len).sum();
    if heavy.is_empty() && n_light == 0 {
        return;
    }
    heavy.sort_unstable_by(|a, b| {
        let la = plan.end(a.0, n_ops) - plan.starts[a.0];
        let lb = plan.end(b.0, n_ops) - plan.starts[b.0];
        lb.cmp(&la).then_with(|| a.0.cmp(&b.0))
    });
    let mut todo = Vec::with_capacity(heavy.len() + n_light);
    todo.extend(heavy);
    for ch in light_chunks {
        todo.extend(ch);
    }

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
    // SAFETY: `AtomicU32` has identical size and alignment to `u32`, `m.block_first_op` is exclusively borrowed here,
    // and every function's block IDs are disjoint; relaxed atomic loads/stores update `block_first_op` directly in
    // parallel with zero intermediate `Vec<(u32, u32)>` allocations and zero serial scatter.
    let bfo: &[AtomicU32] = unsafe {
        std::slice::from_raw_parts(m.block_first_op.as_mut_slice().as_mut_ptr() as *const AtomicU32, n_blocks)
    };
    let starts: &[u32] = &plan.starts;
    let of_id: &[u32] = &plan.of_id;
    let may_unwind_ref: &[bool] = &may_unwind;
    let end_of = |r: usize| starts.get(r + 1).copied().unwrap_or(n_ops as u32) as usize;

    let mut mid_opt = mid_opt;
    if skip_stencil_regalloc {
        // Under `-O1+` SSA compilation (`concorde-opt`), `lift.rs` ignores stencil register tags (Passes D2–G) and
        // `concorde-opt` runs full SSA SCCP, GVN, diamond if-conversion, magic-div, LICM, BCE, and loop unrolling +
        // NEON auto-vectorization. Keep ONLY the fast linear + ICF-enabling front passes (`sroa`, `cfg`, `tco`,
        // `-Os/-Oz` `size_opt`) and skip redundant CFG/DomTree/loop passes here (avoiding both duplicate mid-end
        // compile time and pre-inliner 4× loop unroll / `ops[0].a` growth that hurts `lift.rs` & `concorde-opt`!).
        mid_opt.enable_gvn = false;
        mid_opt.enable_select = false;
        mid_opt.enable_licm = false;
        mid_opt.enable_bce = false;
        mid_opt.unroll_factor = 1;
        mid_opt.enable_magic_div = false;
        mid_opt.enable_loop_weight = false;
    }

    let run_range = |sc: &mut Scratch,
                     lo: usize,
                     hi: usize,
                     delta: &mut i64,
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
                sc.fn_block_ops.push(bfo.get(bid as usize).map_or(u32::MAX, |a| a.load(Ordering::Relaxed)));
            }
            let mut fn_block_ops = std::mem::take(&mut sc.fn_block_ops);
            let scalar_lim = match compact_cfg {
                Some((0, _)) => u32::MAX,
                Some((fb, _)) => fb,
                None => 0,
            };
            // Mid-end optimization passes (`-O1/-O2/-O3/-Os/-Oz/-O4+` ONLY; zero cost on `DEFAULT -O0` & `FAST`!).
            let (opt_len, loop_depths) = if mid_opt.any() {
                crate::opt::optimize_fn_ir_with_far(fops, &sc.fn_blocks, &mut fn_block_ops, s, mid_opt, scalar_lim)
            } else {
                (fops.len(), Vec::new())
            };
            // After mid-end CFG simplification (`OP_SELECT`, const-branch fold, fallthrough `OP_BR` deletion),
            // drop dead block IDs no longer targeted by any op so `peephole` Pass B/E/F/G merge straight-line BBs!
            if mid_opt.any() && !sc.fn_blocks.is_empty() {
                sc.live_mask.clear();
                sc.live_mask.resize(sc.fn_blocks.len(), false);
                for op in &fops[1..opt_len] {
                    if let Some(bid) = target_block_of(op)
                        && let Ok(idx) = sc.fn_blocks.binary_search(&bid)
                    {
                        sc.live_mask[idx] = true;
                    }
                }
                let mut w = 0usize;
                for r in 0..sc.fn_blocks.len() {
                    if sc.live_mask[r] {
                        sc.fn_blocks[w] = sc.fn_blocks[r];
                        fn_block_ops[w] = fn_block_ops[r];
                        w += 1;
                    }
                }
                sc.fn_blocks.truncate(w);
                fn_block_ops.truncate(w);
            }
            let new_len = optimize_ops_inner(
                sc,
                &mut fops[..opt_len],
                &mut fn_block_ops,
                s,
                unlimited,
                true,
                is_x86,
                compact_cfg,
                if mid_opt.any() { None } else { Some(has_ovf_cand) },
                if loop_depths.is_empty() { None } else { Some(loop_depths.as_slice()) },
                skip_stencil_regalloc,
            );
            let blocks_dirty = opt_len < fops.len() || new_len < opt_len || mid_opt.any();
            if new_len < fops.len() {
                fops[new_len..].fill(NOP);
            }
            if blocks_dirty {
                for (&bid, &new_op) in sc.fn_blocks.iter().zip(&fn_block_ops) {
                    if let Some(slot) = bfo.get(bid as usize)
                        && slot.load(Ordering::Relaxed) != new_op
                    {
                        slot.store(new_op, Ordering::Relaxed);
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
    let (total_delta, all_ms_fallback) = {
        let _s = concorde_cpu::trace::span("peephole: parallel run_range");
        let pool = concorde_cpu::shared_pool();
        if todo.len() <= 16 || pool.threads() <= 1 {
            let (mut d, mut mu) = (0i64, Vec::new());
            PEEP_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                run_range(&mut sc, 0, todo.len(), &mut d, &mut mu);
            });
            (d, if mu.is_empty() { vec![] } else { vec![mu] })
        } else {
            // Tapered LPT: claim the top 128 heaviest functions 1-by-1 so all P-cores share the largest functions
            // simultaneously instead of one worker getting `todo[0..64]`, then batch the smaller tail in chunks of 64.
            const HEAD_SINGLE: usize = 128;
            const TAIL_CHUNK: usize = 64;
            let head_end = HEAD_SINGLE.min(todo.len());
            let next_head = AtomicUsize::new(0);
            let next_tail = AtomicUsize::new(head_end);
            let acc = Mutex::new((0i64, Vec::<Vec<(usize, u32, bool)>>::new()));
            pool.run(&|_| {
                let (mut d, mut mu) = (0i64, Vec::new());
                PEEP_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    loop {
                        let i = next_head.fetch_add(1, Ordering::Relaxed);
                        if i >= head_end {
                            break;
                        }
                        run_range(&mut sc, i, i + 1, &mut d, &mut mu);
                    }
                    loop {
                        let lo = next_tail.fetch_add(TAIL_CHUNK, Ordering::Relaxed);
                        if lo >= todo.len() {
                            break;
                        }
                        run_range(&mut sc, lo, (lo + TAIL_CHUNK).min(todo.len()), &mut d, &mut mu);
                    }
                });
                let mut g = acc.lock().unwrap_or_else(|e| e.into_inner());
                g.0 += d;
                if !mu.is_empty() {
                    g.1.push(mu);
                }
            });
            acc.into_inner().unwrap_or_else(|e| e.into_inner())
        }
    };

    if !all_ms_fallback.is_empty()
        && let Some(ms) = m.measured.as_mut()
    {
        for chunk in &all_ms_fallback {
            for &(r, new_words, new_pads) in chunk {
                let first = plan.starts[r];
                let i = ms.funcs.partition_point(|f| f.first < first);
                if let Some(mf) = ms.funcs.get_mut(i).filter(|f| f.first == first) {
                    if mf.words != u32::MAX {
                        if new_words != u32::MAX {
                            mf.words = new_words;
                        }
                        mf.pads = new_pads;
                    }
                }
            }
        }
    }
    m.bound_words = m.bound_words.wrapping_add_signed(total_delta);
}

