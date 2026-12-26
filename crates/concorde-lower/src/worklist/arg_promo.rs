//! Closed-world whole-crate dead-parameter elimination & read-only `&T` interprocedural SROA (`I-01`, Waves 108–112).
//!
//! Operates strictly on closed-world direct-call-only internal functions (`!exported`, not `entry_func`/`personality`,
//! zero `RelocTarget::Func` references in `relocs`/`tdata_relocs`, zero `OP_FUNCADDR` references anywhere in `m`):
//! 1. **Phase 1 — Dead-Parameter Elimination (100% in-place)**:
//!    - Strips `OP_PARAM(reg)` whose slot is never read or address-taken in the callee (never stripping `FN_HINT_SRET`
//!      param 0), replacing both the callee's `OP_PARAM` and every caller's matching `OP_ARG(reg)` with `OP_NOP`.
//!    - Frees argument GPRs (unlocking 2-field promotion) and lets `concorde-opt` DCE dead argument prep in callers.
//! 2. **Phase 2A/2C — Read-Only 1-Field Sparse `&T` Promotion**:
//!    - When `param_readonly[fid]` marks GPR `r` as a non-ZST `Freeze` `&T` and the callee ONLY reads a single constant
//!      offset `(off0, ty0)` (direct `OP_LOAD(ty0, d, p_slot, off0)` or 1-hop `OP_ADDI(p_slot, k) -> OP_LOAD`,
//!      `off0 % sz == 0 && off0 / sz < 4096`, slot never reassigned or escaped):
//!      - Rewrites the callee **in-place**: `OP_PARAM(TY_PTR, r, p_slot) -> OP_PARAM(ty0, r, p_slot)` and every
//!        matching `OP_LOAD -> OP_COPY(ty0, d, p_slot)` (NOPing dead 1-hop `OP_ADDI`s).
//!      - Rewrites `Case A` callers (`OP_FRAMEADDR(ptr_slot, src_off)` — e.g. `foo(&local)`) **in-place** to
//!        `OP_ARG(ty0, r, src_off + off0)` and NOPs single-use `OP_FRAMEADDR` so `local` is un-escaped for SROA!
//!      - Rewrites `Case B` callers (general pointer `ptr_slot`, strictly guarded by `must_exec` entry-block dominance
//!        so conditional loads on empty `&[T]`/`&str` never fault) at the tail of `m.ops[m.n_ops..]` inserting
//!        `OP_LOAD(ty0, tmp, ptr_slot, off0)` right before the call's contiguous arg list.
//! 3. **Phase 2B/2C — Read-Only 2-Field Sparse `&T` Promotion (Interprocedural SROA)**:
//!    - Same soundness proof when the callee ONLY reads 2 arbitrary non-overlapping constant offsets `(off0, ty0)` and
//!      `(off1, ty1)` (e.g. `&Vec<T>` reading ONLY `ptr` at `+0` and `len` at `+16`, skipping dead `cap` at `+8`!) and
//!      has a free GPR `r2 < max_gprs` (`8` on ARM64, `6` on x86_64): promotes just those 2 live fields into `(r, r2)`!

use crate::peephole::classify::{op_accesses, reach, slot_of, tsz};
use concorde_codegen::ir::{FN_HINT_RET_BOOL, FN_HINT_SRET, ModuleBuf, Op, RelocTarget, op_bound};
use concorde_codegen::opcodes::{
    FLAG_NONNULL, OP_ADDI, OP_ARG, OP_ARGF, OP_ARGS, OP_ARGSTK, OP_ATOMIC_CAS, OP_ATOMIC_STORE, OP_ATOMIC_XCHG, OP_BR,
    OP_BR_OVF, OP_CALL, OP_CALLEXT, OP_CALLIND, OP_CONST, OP_COPY, OP_COPYN, OP_FETCH_ADD, OP_FETCH_NAND, OP_FRAMEADDR,
    OP_FUNCADDR, OP_INSN, OP_JMP_EQ, OP_JMP_SLE, OP_JMPNZ, OP_JMPZ, OP_LOAD, OP_MEMCPY, OP_NOP, OP_PARAM, OP_PARAMADDR,
    OP_PROLOGUE, OP_RAW_A64, OP_RET, OP_RETI, OP_RETVAL, OP_RETVALF, OP_STORE, OP_STORE_IDX, OP_TAILCALL,
    OP_TAILCALLIND, OP_TRAP, OP_VST, OP_ZST, TY_I8, TY_I16, TY_I32, TY_I64, TY_I128, TY_PTR,
};
use concorde_cpu::{FxMap, FxSet};

/// Maximum `OP_PROLOGUE.a` frame size eligible for a `+16B` tail-rewrite bump (stays strictly `< PROBE_MIN = 16 KiB`).
const MAX_ORIG_FRAME_FOR_BUMP: u32 = 16384 - 16;
/// Maximum `OP_PROLOGUE.a` frame size eligible for a `+32B` 3-field `Case B` bump (stays `< PROBE_MIN = 16 KiB`).
const MAX_ORIG_FRAME_FOR_BUMP3: u32 = 16384 - 32;
/// Maximum same-block backward ops scanned from `OP_ARG` to locate `OP_FRAMEADDR(ptr_slot, src_off)`.
const MAX_FRAMEADDR_SCAN: usize = 24;

#[inline]
fn is_gpr_scalar_ty(ty: u8) -> bool {
    matches!(ty, TY_I8 | TY_I16 | TY_I32 | TY_I64 | TY_PTR)
}

#[inline]
fn ranges_overlap(a0: u32, a_len: u32, b0: u32, b_len: u32) -> bool {
    a0 < b0.saturating_add(b_len) && b0 < a0.saturating_add(a_len)
}

#[inline]
fn op_may_alias_mem(code: u8) -> bool {
    matches!(
        code,
        OP_STORE
            | OP_STORE_IDX
            | OP_MEMCPY
            | OP_CALL
            | OP_CALLIND
            | OP_CALLEXT
            | OP_ATOMIC_STORE
            | OP_ATOMIC_XCHG
            | OP_ATOMIC_CAS
            | OP_FETCH_ADD..=OP_FETCH_NAND
            | OP_VST
            | OP_ZST
            | OP_INSN
            | OP_RAW_A64
    )
}

/// Compact 1-bit-per-op block-start lookup (`8×` smaller than `Vec<bool>`, with 64-op word range checks).
struct BlockStartBits(Vec<u64>);

impl BlockStartBits {
    fn from_module(m: &ModuleBuf) -> Self {
        let n_ops = m.n_ops;
        let mut bits = vec![0u64; n_ops.div_ceil(64)];
        let bfo = m.block_first_op.as_slice();
        for &op_idx in &bfo[..m.n_blocks] {
            let idx = op_idx as usize;
            if idx < n_ops {
                bits[idx >> 6] |= 1u64 << (idx & 63);
            }
        }
        Self(bits)
    }

    #[inline]
    fn get(&self, idx: usize) -> bool {
        (self.0[idx >> 6] >> (idx & 63)) & 1 != 0
    }

    #[inline]
    fn any_in(&self, lo: usize, hi_incl: usize) -> bool {
        if lo > hi_incl {
            return false;
        }
        let w_lo = lo >> 6;
        let w_hi = hi_incl >> 6;
        let lo_mask = !0u64 << (lo & 63);
        let hi_mask = !0u64 >> (63 - (hi_incl & 63));
        if w_lo == w_hi {
            return (self.0[w_lo] & lo_mask & hi_mask) != 0;
        }
        if (self.0[w_lo] & lo_mask) != 0 {
            return true;
        }
        for w in (w_lo + 1)..w_hi {
            if self.0[w] != 0 {
                return true;
            }
        }
        (self.0[w_hi] & hi_mask) != 0
    }
}

/// Exact `[f_lo..f_hi)` spans for all active (and reachable when `live_fids` is set) functions `0..n_funcs`.
struct ActiveFuncs {
    spans: Vec<(usize, u32)>,
    bounds: Vec<(usize, usize)>,
}

impl ActiveFuncs {
    fn build_live(m: &ModuleBuf, live_fids: Option<&[bool]>) -> Self {
        let n_ops = m.n_ops;
        let n_funcs = m.n_funcs;
        let ffo = m.func_first_op.as_slice();
        let ops = m.ops.as_slice();
        let zero_ffo_count = ffo[..n_funcs].iter().filter(|&&o| o == 0).count();
        let cap = live_fids.map_or(n_funcs, |l| l.iter().take(n_funcs).filter(|&&b| b).count());
        let mut spans: Vec<(usize, u32)> = Vec::with_capacity(cap);
        for fid in 0..n_funcs {
            if let Some(live) = live_fids
                && !live.get(fid).copied().unwrap_or(false)
            {
                continue;
            }
            let f_lo = ffo[fid] as usize;
            if (f_lo > 0 || zero_ffo_count == 1 || fid == 0)
                && f_lo < n_ops
                && ops[f_lo].code == OP_PROLOGUE
            {
                spans.push((f_lo, fid as u32));
            }
        }
        spans.sort_unstable();
        spans.dedup_by_key(|x| x.0);

        let mut bounds = vec![(0usize, 0usize); n_funcs];
        let n_spans = spans.len();
        if n_spans >= 256 && concorde_cpu::shared_pool().threads() > 1 {
            let mut span_hi = vec![0usize; n_spans];
            #[derive(Clone, Copy)]
            struct HiPtr(*mut usize);
            unsafe impl Send for HiPtr {}
            unsafe impl Sync for HiPtr {}
            impl HiPtr {
                #[inline]
                fn p(self) -> *mut usize {
                    self.0
                }
            }
            let hi_ptr = HiPtr(span_hi.as_mut_ptr());
            let spans_ref = &spans;
            concorde_cpu::shared_pool().for_each_claimed(n_spans, 128, |idx| {
                let (f_lo, _) = spans_ref[idx];
                let next_start = spans_ref.get(idx + 1).map_or(n_ops, |x| x.0);
                let mut f_hi = f_lo + 1;
                while f_hi < next_start && ops[f_hi].code != OP_PROLOGUE {
                    f_hi += 1;
                }
                // SAFETY: each `idx` in `0..n_spans` is claimed at most once.
                unsafe { *hi_ptr.p().add(idx) = f_hi };
            });
            for (&(f_lo, fid), &f_hi) in spans.iter().zip(&span_hi) {
                bounds[fid as usize] = (f_lo, f_hi);
            }
        } else {
            for idx in 0..n_spans {
                let (f_lo, fid) = spans[idx];
                let next_start = spans.get(idx + 1).map_or(n_ops, |x| x.0);
                let mut f_hi = f_lo + 1;
                while f_hi < next_start && ops[f_hi].code != OP_PROLOGUE {
                    f_hi += 1;
                }
                bounds[fid as usize] = (f_lo, f_hi);
            }
        }
        Self { spans, bounds }
    }
}

/// Direct call sites grouped per non-address-taken callee, shared across Phase 0 & Phase 0.5.
struct RetSites {
    has_tail: bool,
    calls: Vec<(u32, usize)>, // (caller_fid, call_idx)
}

/// Single fused parallel pass over all active functions collecting BOTH `addr_taken` (`OP_FUNCADDR` + non-zero-flags
/// calls + ABI/reloc roots) AND every direct `OP_CALL`/`OP_TAILCALL` site (`RetSites`) for Phase 0 & Phase 0.5
/// (replaces 3 separate serial 30M-op scans!).
fn scan_addr_and_ret_sites(m: &ModuleBuf, af: &ActiveFuncs, collect_ret_sites: bool) -> (Vec<bool>, FxMap<u32, RetSites>) {
    let n_funcs = m.n_funcs;
    let mut taken = vec![false; n_funcs];
    if (m.entry_func as usize) < n_funcs {
        taken[m.entry_func as usize] = true;
    }
    if let Some((pf, _)) = m.personality
        && (pf.0 as usize) < n_funcs
    {
        taken[pf.0 as usize] = true;
    }
    for &(_, efid) in &m.exports {
        if (efid as usize) < n_funcs {
            taken[efid as usize] = true;
        }
    }
    for r in m.relocs.iter().chain(&m.tdata_relocs) {
        if let RelocTarget::Func(f) = r.target
            && (f.0 as usize) < n_funcs
        {
            taken[f.0 as usize] = true;
        }
    }

    #[derive(Default)]
    struct ScanChunk {
        taken: Vec<u32>,
        calls: Vec<(u32, u32, usize, bool)>, // (callee, caller_fid, call_idx, is_tail)
    }

    let ops = m.ops.as_slice();
    let spans = &af.spans;
    let bounds = &af.bounds;
    let scan_range = |lo: usize, hi: usize| -> ScanChunk {
        let mut ch = ScanChunk::default();
        for &(_, caller_fid) in &spans[lo..hi] {
            let (f_lo, f_hi) = bounds[caller_fid as usize];
            for i in (f_lo + 1)..f_hi {
                let op = ops[i];
                if op.code == OP_FUNCADDR {
                    if (op.a as usize) < n_funcs {
                        ch.taken.push(op.a);
                    }
                } else if matches!(op.code, OP_CALL | OP_TAILCALL) && (op.a as usize) < n_funcs {
                    if op.flags != 0 {
                        ch.taken.push(op.a);
                    } else if collect_ret_sites {
                        ch.calls.push((op.a, caller_fid, i, op.code == OP_TAILCALL));
                    }
                }
            }
        }
        ch
    };

    let pool = concorde_cpu::shared_pool();
    let n_spans = spans.len();
    let chunks: Vec<ScanChunk> = if n_spans >= 256 && pool.threads() > 1 {
        let n_chunks = (pool.threads() * 4).min(n_spans.div_ceil(64)).max(2);
        let chunk_sz = n_spans.div_ceil(n_chunks);
        let slots: Vec<std::sync::Mutex<Option<ScanChunk>>> =
            (0..n_chunks).map(|_| std::sync::Mutex::new(None)).collect();
        pool.for_each_claimed(n_chunks, 1, |ci| {
            let lo = ci * chunk_sz;
            let hi = (lo + chunk_sz).min(n_spans);
            if lo < hi {
                *slots[ci].lock().unwrap_or_else(|e| e.into_inner()) = Some(scan_range(lo, hi));
            }
        });
        slots.into_iter().filter_map(|s| s.into_inner().unwrap_or_else(|e| e.into_inner())).collect()
    } else {
        vec![scan_range(0, n_spans)]
    };

    for ch in &chunks {
        for &f in &ch.taken {
            taken[f as usize] = true;
        }
    }
    let mut by_callee: FxMap<u32, RetSites> = FxMap::default();
    if collect_ret_sites {
        for ch in chunks {
            for (callee, caller_fid, call_idx, is_tail) in ch.calls {
                if taken[callee as usize] {
                    continue;
                }
                let ent =
                    by_callee.entry(callee).or_insert_with(|| RetSites { has_tail: false, calls: Vec::new() });
                if is_tail {
                    ent.has_tail = true;
                } else {
                    ent.calls.push((caller_fid, call_idx));
                }
            }
        }
    }
    (taken, by_callee)
}

/// Proves whether a frame slot `[slot..slot+size)` is strictly non-escaped in `fid`.
fn slot_is_unescaped(m: &ModuleBuf, fid: u32, f_lo: usize, f_hi: usize, slot: u32, size: u32) -> bool {
    slot_is_unescaped_slices(m.ops.as_slice(), &m.func_frame_objs, &m.frame_objs, fid, f_lo, f_hi, slot, size)
}

fn slot_is_unescaped_slices(
    ops: &[Op],
    func_frame_objs: &[(u32, u32, u32)],
    frame_objs: &[(u32, u32)],
    fid: u32,
    f_lo: usize,
    f_hi: usize,
    slot: u32,
    size: u32,
) -> bool {
    if let Some(&(start, len, orig_frame)) = func_frame_objs.get(fid as usize)
        && len > 0
        && ops[f_lo].code == OP_PROLOGUE
        && ops[f_lo].flags == 0
        && ops[f_lo].a == orig_frame
        && let Some(objs) = frame_objs.get(start as usize..(start as usize).saturating_add(len as usize))
    {
        // Find the unique frame object strictly containing `[slot..slot+size)`.
        let end = slot.saturating_add(size);
        let mut enclosing: Option<(u32, u32)> = None;
        for &(o, sz) in objs {
            if ranges_overlap(slot, size, o, sz) {
                if slot >= o && end <= o.saturating_add(sz) && enclosing.is_none() {
                    enclosing = Some((o, sz));
                } else {
                    return false;
                }
            }
        }
        let Some((eo, esz)) = enclosing else {
            return false;
        };
        let eend = eo.saturating_add(esz);
        for op in &ops[f_lo + 1..f_hi] {
            if op.code == OP_FRAMEADDR {
                let fa = op.a;
                if fa >= eo && fa < eend {
                    return false;
                }
                // If `fa` isn't inside ANY recorded frame object, bail conservatively.
                if !objs.iter().any(|&(o, sz)| fa >= o && fa < o.saturating_add(sz)) {
                    return false;
                }
            }
        }
        return true;
    }
    // Fallback without `frame_objs`: require zero `OP_FRAMEADDR` at or below `slot + size` in the function.
    let end = slot.saturating_add(size);
    !ops[f_lo + 1..f_hi].iter().any(|op| op.code == OP_FRAMEADDR && op.a < end)
}

#[derive(Clone, Copy)]
struct CallSiteArg {
    caller_fid: u32,
    arg_lo: usize,
    call_idx: usize,
    arg_idx: usize,
    arg_slot: u32,
    arg_ty: u8,
    is_tail: bool,
    used_regs: u8,
}

#[derive(Default)]
struct CalleeCalls {
    /// Total direct call sites targeting this callee.
    total_sites: u32,
    /// Per register `0..8`: whether EVERY direct call site targeting this callee passed a clean non-I128 `OP_ARG(r)`.
    /// If `all_clean[r]`, `per_reg[r].len() == total_sites`.
    all_clean: [bool; 8],
    per_reg: [Vec<CallSiteArg>; 8],
    /// Bitmask of GPRs used by ANY call site targeting this callee.
    any_used_regs: u8,
}

/// Scans all active functions in parallel across `shared_pool()` and collects every direct `OP_CALL`/`OP_TAILCALL`
/// site targeting non-address-taken callees, merging chunks in exact ascending order for 100% deterministic ordering.
fn collect_direct_call_sites(
    m: &ModuleBuf,
    af: &ActiveFuncs,
    addr_taken: &[bool],
    is_block_start: &BlockStartBits,
) -> FxMap<u32, CalleeCalls> {
    let n_funcs = m.n_funcs;
    let ops = m.ops.as_slice();
    let spans = &af.spans;
    let bounds = &af.bounds;

    let scan_chunk = |lo: usize, hi: usize| -> FxMap<u32, CalleeCalls> {
        let mut map: FxMap<u32, CalleeCalls> = FxMap::default();
        for &(_, caller_fid) in &spans[lo..hi] {
            let (f_lo, f_hi) = bounds[caller_fid as usize];
            if f_hi <= f_lo + 1 {
                continue;
            }
            for i in (f_lo + 1)..f_hi {
                let op = ops[i];
                if !matches!(op.code, OP_CALL | OP_TAILCALL) || op.flags != 0 {
                    continue;
                }
                let callee_fid = op.a;
                if (callee_fid as usize) >= n_funcs || addr_taken[callee_fid as usize] {
                    continue;
                }
                let is_tail = op.code == OP_TAILCALL;

                let mut reg_arg: [Option<(usize, u32, u8)>; 8] = [None; 8];
                let mut reg_dirty = 0u8;
                let mut used_regs = 0u8;
                let mut j = i;
                let mut split_by_block = is_block_start.get(i);
                if !split_by_block {
                    while j > f_lo + 1 {
                        let prev = ops[j - 1];
                        match prev.code {
                            OP_ARG => {
                                let reg = (prev.flags & 7) as usize;
                                used_regs |= 1u8 << reg;
                                if prev.ty == TY_I128 && reg + 1 < 8 {
                                    used_regs |= 1u8 << (reg + 1);
                                }
                                if prev.flags > 7 || prev.ty == TY_I128 || reg_arg[reg].is_some() {
                                    reg_dirty |= 1u8 << reg;
                                    if prev.ty == TY_I128 && reg + 1 < 8 {
                                        reg_dirty |= 1u8 << (reg + 1);
                                    }
                                } else {
                                    reg_arg[reg] = Some((j - 1, prev.a, prev.ty));
                                }
                                j -= 1;
                                if is_block_start.get(j) {
                                    break;
                                }
                            }
                            OP_ARGS => {
                                if prev.ty == TY_PTR && (prev.flags & 7) == 0 {
                                    split_by_block = true;
                                } else {
                                    let reg = (prev.flags & 7) as usize;
                                    used_regs |= 1u8 << reg;
                                    reg_dirty |= 1u8 << reg;
                                }
                                j -= 1;
                                if is_block_start.get(j) {
                                    break;
                                }
                            }
                            OP_ARGF | OP_ARGSTK | OP_NOP => {
                                j -= 1;
                                if is_block_start.get(j) {
                                    break;
                                }
                            }
                            _ => break,
                        }
                    }
                    if is_block_start.any_in(j + 1, i) {
                        split_by_block = true;
                    }
                }

                let entry = map.entry(callee_fid).or_insert_with(|| CalleeCalls {
                    total_sites: 0,
                    all_clean: [true; 8],
                    per_reg: Default::default(),
                    any_used_regs: 0,
                });
                entry.total_sites = entry.total_sites.saturating_add(1);
                entry.any_used_regs |= used_regs;
                if split_by_block {
                    entry.all_clean = [false; 8];
                    continue;
                }
                for r in 0..8 {
                    if !entry.all_clean[r] {
                        continue;
                    }
                    if (reg_dirty & (1u8 << r)) != 0 {
                        entry.all_clean[r] = false;
                        entry.per_reg[r].clear();
                        continue;
                    }
                    if let Some((arg_idx, arg_slot, arg_ty)) = reg_arg[r] {
                        entry.per_reg[r].push(CallSiteArg {
                            caller_fid,
                            arg_lo: j,
                            call_idx: i,
                            arg_idx,
                            arg_slot,
                            arg_ty,
                            is_tail,
                            used_regs,
                        });
                    } else {
                        entry.all_clean[r] = false;
                        entry.per_reg[r].clear();
                    }
                }
            }
        }
        map
    };

    let pool = concorde_cpu::shared_pool();
    let n_spans = spans.len();
    if n_spans < 256 || pool.threads() <= 1 {
        return scan_chunk(0, n_spans);
    }
    let n_chunks = (pool.threads() * 4).min(n_spans.div_ceil(64)).max(2);
    let chunk_sz = n_spans.div_ceil(n_chunks);
    let slots: Vec<std::sync::Mutex<Option<FxMap<u32, CalleeCalls>>>> =
        (0..n_chunks).map(|_| std::sync::Mutex::new(None)).collect();
    pool.for_each_claimed(n_chunks, 1, |ci| {
        let lo = ci * chunk_sz;
        let hi = (lo + chunk_sz).min(n_spans);
        if lo < hi {
            *slots[ci].lock().unwrap_or_else(|e| e.into_inner()) = Some(scan_chunk(lo, hi));
        }
    });
    let mut map: FxMap<u32, CalleeCalls> = FxMap::default();
    for slot in slots {
        let Some(ch) = slot.into_inner().unwrap_or_else(|e| e.into_inner()) else { continue };
        for (callee_fid, mut cc) in ch {
            match map.entry(callee_fid) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(cc);
                }
                std::collections::hash_map::Entry::Occupied(mut e) => {
                    let dst = e.get_mut();
                    dst.total_sites = dst.total_sites.saturating_add(cc.total_sites);
                    dst.any_used_regs |= cc.any_used_regs;
                    for r in 0..8 {
                        if !dst.all_clean[r] || !cc.all_clean[r] {
                            dst.all_clean[r] = false;
                            dst.per_reg[r].clear();
                        } else {
                            dst.per_reg[r].append(&mut cc.per_reg[r]);
                        }
                    }
                }
            }
        }
    }
    map
}

#[derive(Clone, Copy)]
struct ParamDesc {
    op_idx: usize,
    slot: u32,
    ty: u8,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParamRole {
    Dead,
    ReadOnly1 { off0: u32, ty0: u8, must_exec0: bool },
    ReadOnly2 { off0: u32, ty0: u8, must_exec0: bool, off1: u32, ty1: u8, must_exec1: bool },
    ReadOnly3 {
        off0: u32,
        ty0: u8,
        must_exec0: bool,
        off1: u32,
        ty1: u8,
        must_exec1: bool,
        off2: u32,
        ty2: u8,
        must_exec2: bool,
    },
}

/// Optional 1- or 2-hop derived pointer (`OP_ADDI` / `OP_COPY` chain rooted at `p_slot`, Wave 113) used solely for
/// constant-offset loads from a read-only `&T` parameter.
#[derive(Clone, Copy)]
struct DerivedPtr {
    def_idx: usize,
    slot: u32,
    addi_off: u32,
}

struct CalleeAnalysis {
    params: [Option<ParamDesc>; 8],
    roles: [Option<ParamRole>; 8],
    derived: [Vec<DerivedPtr>; 8],
    used_param_regs: u8,
}

#[inline]
fn is_valid_load_off(off: u32, ty: u8) -> bool {
    let sz = tsz(ty);
    off % sz == 0 && (off / sz) < 4096
}

#[inline]
fn record_sparse_load(
    loads: &mut [Option<(u32, u8, bool)>; 3],
    bad: &mut bool,
    off: u32,
    ty: u8,
    must_exec: bool,
) {
    for slot in loads.iter_mut() {
        if let Some((o, t, me)) = slot {
            if *o == off {
                if *t != ty {
                    *bad = true;
                } else if must_exec {
                    *me = true;
                }
                return;
            }
        } else {
            *slot = Some((off, ty, must_exec));
            return;
        }
    }
    *bad = true;
}

/// Analyzes an internal non-address-taken callee for dead parameters and 1-/2-/3-field sparse read-only `&T`
/// interprocedural SROA promotion candidates (including nested 2-hop `OP_ADDI` / `OP_COPY` chains).
fn analyze_callee(
    ops: &[Op],
    fn_hints: &[u8],
    param_readonly: &[u16],
    func_frame_objs: &[(u32, u32, u32)],
    frame_objs: &[(u32, u32)],
    fid: u32,
    f_lo: usize,
    f_hi: usize,
    is_block_start: &BlockStartBits,
) -> Option<CalleeAnalysis> {
    if f_hi <= f_lo + 1 || ops[f_lo].code != OP_PROLOGUE {
        return None;
    }
    // Reject functions containing raw machine ops or C-variadic `OP_PARAMADDR`.
    for op in &ops[f_lo + 1..f_hi] {
        if matches!(op.code, OP_PARAMADDR | OP_INSN | OP_RAW_A64) {
            return None;
        }
    }

    let mut params: [Option<ParamDesc>; 8] = [None; 8];
    let mut poisoned = [false; 8];
    let mut used_param_regs = 0u8;

    for i in (f_lo + 1)..f_hi {
        let op = ops[i];
        if op.code == OP_PARAM {
            let clean = op.flags & !FLAG_NONNULL;
            let reg = (clean & 7) as usize;
            used_param_regs |= 1u8 << reg;
            if op.ty == TY_I128 && reg + 1 < 8 {
                used_param_regs |= 1u8 << (reg + 1);
            }
            if clean > 7 || op.ty == TY_I128 || params[reg].is_some() {
                poisoned[reg] = true;
                if op.ty == TY_I128 && reg + 1 < 8 {
                    poisoned[reg + 1] = true;
                }
                continue;
            }
            if is_gpr_scalar_ty(op.ty) {
                params[reg] = Some(ParamDesc { op_idx: i, slot: op.d, ty: op.ty });
            } else {
                poisoned[reg] = true;
            }
        }
    }

    let is_sret = (fn_hints.get(fid as usize).copied().unwrap_or(0) & FN_HINT_SRET) != 0;
    let ro_mask = param_readonly.get(fid as usize).copied().unwrap_or(0);

    let mut any_cand = false;
    for r in 0..8 {
        if poisoned[r] || (r == 0 && is_sret) {
            params[r] = None;
        } else if params[r].is_some() {
            any_cand = true;
        }
    }
    if !any_cand {
        return None;
    }

    // Discover clean 1- and 2-hop derived pointer trees (`OP_ADDI` / `OP_COPY` rooted at `p_slot`, Wave 113)
    // for readonly `&T` params (e.g. `p1 = OP_COPY(p); p2 = OP_ADDI(p1, 16); OP_LOAD(p2, 0)` or
    // `p1 = OP_ADDI(p, 8); p2 = OP_ADDI(p1, 8); OP_LOAD(p2, 0)`).
    let mut derived: [Vec<DerivedPtr>; 8] = Default::default();
    for r in 0..8 {
        let Some(pd) = params[r] else { continue };
        if !matches!(pd.ty, TY_PTR | TY_I64) || (ro_mask & (1u16 << r)) == 0 {
            continue;
        }
        let mut cands: Vec<DerivedPtr> = Vec::new();
        // Hop 1: directly from `pd.slot`; Hop 2: from any hop-1 candidate slot.
        for hop in 0..2u8 {
            let hop1_end = cands.len();
            for i in (pd.op_idx + 1)..f_hi {
                if cands.len() >= 8 {
                    break;
                }
                let op = ops[i];
                let step_off = match op.code {
                    OP_ADDI if matches!(op.ty, TY_PTR | TY_I64) && op.flags == 0 && op.b < 4096 => op.b,
                    OP_COPY if matches!(op.ty, TY_PTR | TY_I64) && op.flags == 0 => 0,
                    _ => continue,
                };
                let base_off = if hop == 0 {
                    if op.a != pd.slot {
                        continue;
                    }
                    0u32
                } else {
                    let Some(parent) = cands[..hop1_end].iter().find(|p| p.slot == op.a && i > p.def_idx) else {
                        continue;
                    };
                    parent.addi_off
                };
                let Some(eff_addi) = base_off.checked_add(step_off) else { continue };
                if eff_addi >= 4096 * 8
                    || op.d == pd.slot
                    || cands.iter().any(|dp| ranges_overlap(dp.slot, 8, op.d, 8))
                    || params.iter().flatten().any(|p| ranges_overlap(p.slot, tsz(p.ty), op.d, 8))
                    || !slot_is_unescaped_slices(ops, func_frame_objs, frame_objs, fid, f_lo, f_hi, op.d, 8)
                {
                    continue;
                }
                cands.push(DerivedPtr { def_idx: i, slot: op.d, addi_off: eff_addi });
            }
            if cands.is_empty() {
                break;
            }
        }
        if cands.is_empty() {
            continue;
        }
        // Fixed-point prune (2 passes cover depth-2 trees): keep only derived slots with 1 exact def (`def_idx`),
        // >= 1 valid use (clean `OP_LOAD` or surviving child derived op), and ZERO invalid reads/writes.
        for _ in 0..2 {
            let snapshot = cands.clone();
            cands.retain(|dp| {
                let mut defs = 0usize;
                let mut valid_uses = 0usize;
                for i in (f_lo + 1)..f_hi {
                    let op = ops[i];
                    if op.code == OP_COPYN {
                        if ranges_overlap(op.a, op.b, dp.slot, 8) || ranges_overlap(op.d, op.b, dp.slot, 8) {
                            return false;
                        }
                        continue;
                    }
                    let (acc, n) = op_accesses(&op);
                    for a in &acc[..n] {
                        let s = slot_of(&op, a.field);
                        let sz = a.size as u32;
                        if !ranges_overlap(s, sz, dp.slot, 8) {
                            continue;
                        }
                        if !a.input {
                            if i == dp.def_idx && a.field == 0 && s == dp.slot && sz == 8 {
                                defs += 1;
                            } else {
                                return false;
                            }
                        } else if op.code == OP_LOAD
                            && a.field == 1
                            && s == dp.slot
                            && (op.flags & !FLAG_NONNULL) == 0
                            && is_gpr_scalar_ty(op.ty)
                            && let Some(eff_off) = dp.addi_off.checked_add(op.b)
                            && is_valid_load_off(eff_off, op.ty)
                        {
                            valid_uses += 1;
                        } else if matches!(op.code, OP_ADDI | OP_COPY)
                            && a.field == 1
                            && s == dp.slot
                            && snapshot.iter().any(|ch| ch.def_idx == i)
                        {
                            valid_uses += 1;
                        } else {
                            return false;
                        }
                    }
                }
                defs == 1 && valid_uses >= 1
            });
            if cands.len() == snapshot.len() {
                break;
            }
        }
        derived[r] = cands;
    }

    // Track per-param slot reads, writes, and up to 3 arbitrary constant `OP_LOAD` offsets `(off, ty, must_exec)`.
    let mut any_read = [false; 8];
    let mut any_redef = [false; 8];
    let mut non_load_read = [false; 8];
    let mut loads: [[Option<(u32, u8, bool)>; 3]; 8] = [[None; 3]; 8];
    let mut load_bad = [false; 8];
    let mut in_entry_straightline = true;

    for i in (f_lo + 1)..f_hi {
        if is_block_start.get(i) {
            in_entry_straightline = false;
        }
        let op = ops[i];
        if op.code == OP_COPYN {
            for r in 0..8 {
                let Some(pd) = params[r] else { continue };
                let psz = tsz(pd.ty);
                if ranges_overlap(op.a, op.b, pd.slot, psz) {
                    any_read[r] = true;
                    non_load_read[r] = true;
                }
                if ranges_overlap(op.d, op.b, pd.slot, psz) {
                    any_redef[r] = true;
                }
            }
            continue;
        }
        let (acc, n) = op_accesses(&op);
        for a in &acc[..n] {
            let s = slot_of(&op, a.field);
            let sz = a.size as u32;
            for r in 0..8 {
                let Some(pd) = params[r] else { continue };
                if i == pd.op_idx {
                    continue;
                }
                let psz = tsz(pd.ty);
                if ranges_overlap(s, sz, pd.slot, psz) {
                    if !a.input {
                        any_redef[r] = true;
                        continue;
                    }
                    any_read[r] = true;
                    if op.code == OP_LOAD
                        && a.field == 1
                        && s == pd.slot
                        && (op.flags & !FLAG_NONNULL) == 0
                        && is_gpr_scalar_ty(op.ty)
                        && is_valid_load_off(op.b, op.ty)
                    {
                        record_sparse_load(&mut loads[r], &mut load_bad[r], op.b, op.ty, in_entry_straightline);
                    } else if matches!(op.code, OP_ADDI | OP_COPY)
                        && a.field == 1
                        && s == pd.slot
                        && derived[r].iter().any(|dp| dp.def_idx == i)
                    {
                        // Accounted for via the verified derived `OP_LOAD`s below.
                    } else {
                        non_load_read[r] = true;
                    }
                } else if a.input
                    && op.code == OP_LOAD
                    && a.field == 1
                    && let Some(dp) = derived[r].iter().find(|dp| dp.slot == s)
                {
                    let eff_off = dp.addi_off + op.b;
                    record_sparse_load(&mut loads[r], &mut load_bad[r], eff_off, op.ty, in_entry_straightline);
                }
            }
        }
        if matches!(
            op.code,
            OP_BR
                | OP_JMPZ
                | OP_JMPNZ
                | OP_BR_OVF
                | OP_JMP_EQ..=OP_JMP_SLE
                | OP_CALL
                | OP_CALLIND
                | OP_CALLEXT
                | OP_TAILCALL
                | OP_TAILCALLIND
                | OP_RET
                | OP_RETI
                | OP_TRAP
        ) {
            in_entry_straightline = false;
        }
    }

    let mut roles = [None; 8];
    let mut found_role = false;
    for r in 0..8 {
        let Some(pd) = params[r] else { continue };
        let psz = tsz(pd.ty);
        if !slot_is_unescaped_slices(ops, func_frame_objs, frame_objs, fid, f_lo, f_hi, pd.slot, psz) {
            continue;
        }
        if !any_read[r] {
            roles[r] = Some(ParamRole::Dead);
            found_role = true;
            continue;
        }
        if matches!(pd.ty, TY_PTR | TY_I64)
            && (ro_mask & (1u16 << r)) != 0
            && !any_redef[r]
            && !non_load_read[r]
            && !load_bad[r]
        {
            match (loads[r][0], loads[r][1], loads[r][2]) {
                (Some((off0, ty0, must_exec0)), None, None) => {
                    let sz0 = tsz(ty0);
                    if pd.slot % sz0 == 0 && pd.slot.saturating_add(sz0) <= reach(sz0) {
                        roles[r] = Some(ParamRole::ReadOnly1 { off0, ty0, must_exec0 });
                        found_role = true;
                    }
                }
                (Some(mut a), Some(mut b), None) => {
                    if b.0 < a.0 {
                        std::mem::swap(&mut a, &mut b);
                    }
                    let (off0, ty0, must_exec0) = a;
                    let (off1, ty1, must_exec1) = b;
                    let sz0 = tsz(ty0);
                    if off0.saturating_add(sz0) <= off1
                        && pd.slot % sz0 == 0
                        && pd.slot.saturating_add(sz0) <= reach(sz0)
                    {
                        roles[r] = Some(ParamRole::ReadOnly2 { off0, ty0, must_exec0, off1, ty1, must_exec1 });
                        found_role = true;
                    }
                }
                (Some(a), Some(b), Some(c)) => {
                    let mut arr = [a, b, c];
                    arr.sort_unstable_by_key(|x| x.0);
                    let (off0, ty0, must_exec0) = arr[0];
                    let (off1, ty1, must_exec1) = arr[1];
                    let (off2, ty2, must_exec2) = arr[2];
                    let sz0 = tsz(ty0);
                    let sz1 = tsz(ty1);
                    if off0.saturating_add(sz0) <= off1
                        && off1.saturating_add(sz1) <= off2
                        && pd.slot % sz0 == 0
                        && pd.slot.saturating_add(sz0) <= reach(sz0)
                    {
                        roles[r] = Some(ParamRole::ReadOnly3 {
                            off0,
                            ty0,
                            must_exec0,
                            off1,
                            ty1,
                            must_exec1,
                            off2,
                            ty2,
                            must_exec2,
                        });
                        found_role = true;
                    }
                }
                _ => {}
            }
        }
    }

    found_role.then_some(CalleeAnalysis { params, roles, derived, used_param_regs })
}

/// Scans backward within the same block from `arg_idx` (following `<= 1` `OP_COPY(TY_PTR|TY_I64)` hop for `ArgAbi::W8`
/// marshaling) to detect `OP_FRAMEADDR(TY_PTR, fa_slot, src_off)` for Case A zero-copy in-place `&local` promotion.
/// Returns `Some((src_off, fa_idx, fa_slot))`.
fn find_frameaddr_src(
    m: &ModuleBuf,
    caller_fid: u32,
    f_lo: usize,
    f_hi: usize,
    is_block_start: &BlockStartBits,
    arg_idx: usize,
    ptr_slot: u32,
) -> Option<(u32, usize, u32)> {
    let ops = m.ops.as_slice();
    let mut cur_slot = ptr_slot;
    let mut cur_unescaped = slot_is_unescaped(m, caller_fid, f_lo, f_hi, cur_slot, 8);
    let mut hops = 0u8;
    let mut i = arg_idx;
    let mut steps = 0usize;
    while i > f_lo && steps < MAX_FRAMEADDR_SCAN {
        if is_block_start.get(i) {
            return None;
        }
        i -= 1;
        steps += 1;
        let op = ops[i];
        if op.code == OP_PROLOGUE {
            return None;
        }
        if op.code == OP_COPYN {
            if ranges_overlap(op.d, op.b, cur_slot, 8) {
                return None;
            }
            continue;
        }
        let (acc, n) = op_accesses(&op);
        let mut writes_ptr = false;
        for a in &acc[..n] {
            if !a.input && ranges_overlap(slot_of(&op, a.field), a.size as u32, cur_slot, 8) {
                writes_ptr = true;
                break;
            }
        }
        if writes_ptr {
            if op.code == OP_FRAMEADDR && op.d == cur_slot && op.flags == 0 {
                return Some((op.a, i, cur_slot));
            }
            if op.code == OP_COPY
                && hops < 1
                && op.d == cur_slot
                && op.flags == 0
                && matches!(op.ty, TY_PTR | TY_I64)
            {
                cur_slot = op.a;
                cur_unescaped = slot_is_unescaped(m, caller_fid, f_lo, f_hi, cur_slot, 8);
                hops += 1;
                continue;
            }
            return None;
        }
        if !cur_unescaped && op_may_alias_mem(op.code) {
            return None;
        }
    }
    None
}

/// Checks whether `[src_off + off .. src_off + off + sz)` lies within the caller frame and (when `func_frame_objs` is
/// populated) strictly within the same enclosing frame object as `src_off`.
fn caller_frame_obj_covers(
    m: &ModuleBuf,
    caller_fid: u32,
    c_lo: usize,
    src_off: u32,
    off: u32,
    sz: u32,
) -> bool {
    let Some(s) = src_off.checked_add(off) else { return false };
    let Some(end) = s.checked_add(sz) else { return false };
    let c_pro = m.ops.as_slice()[c_lo];
    if end > c_pro.a {
        return false;
    }
    if let Some(&(st, ln, orig_fr)) = m.func_frame_objs.get(caller_fid as usize)
        && ln > 0
        && orig_fr == c_pro.a
        && let Some(objs) = m.frame_objs.get(st as usize..(st as usize).saturating_add(ln as usize))
    {
        return objs.iter().any(|&(o, osz)| src_off >= o && end <= o.saturating_add(osz));
    }
    true
}

/// Returns `true` iff `ptr_slot` is unescaped and `fa_idx` is its sole write and `arg_idx` is its sole read in
/// `[f_lo+1..f_hi)`, meaning NOPing `fa_idx` after promoting `arg_idx` eliminates the `OP_FRAMEADDR` escape cleanly!
fn frameaddr_is_single_use(
    m: &ModuleBuf,
    caller_fid: u32,
    f_lo: usize,
    f_hi: usize,
    ptr_slot: u32,
    fa_idx: usize,
    arg_idx: usize,
) -> bool {
    if !slot_is_unescaped(m, caller_fid, f_lo, f_hi, ptr_slot, 8) {
        return false;
    }
    let ops = m.ops.as_slice();
    let mut reads = 0usize;
    let mut writes = 0usize;
    for idx in (f_lo + 1)..f_hi {
        let op = ops[idx];
        if op.code == OP_COPYN {
            if ranges_overlap(op.a, op.b, ptr_slot, 8) || ranges_overlap(op.d, op.b, ptr_slot, 8) {
                return false;
            }
            continue;
        }
        let (acc, n) = op_accesses(&op);
        for a in &acc[..n] {
            if !ranges_overlap(slot_of(&op, a.field), a.size as u32, ptr_slot, 8) {
                continue;
            }
            if a.input {
                if idx != arg_idx {
                    return false;
                }
                reads += 1;
            } else if idx == fa_idx {
                writes += 1;
            } else {
                return false;
            }
        }
    }
    reads == 1 && writes == 1
}

fn clear_param_metadata(m: &mut ModuleBuf, fid: u32, reg: u8) {
    let f = fid as usize;
    if let Some(mask) = m.param_noalias.get_mut(f) {
        *mask &= !(1u16 << reg);
    }
    if let Some(mask) = m.param_readonly.get_mut(f) {
        *mask &= !(1u16 << reg);
    }
    if !m.param_word_freeze.is_empty() {
        let p = m.param_word_freeze.partition_point(|&(ff, _, _)| ff < fid);
        let mut idx = p;
        while idx < m.param_word_freeze.len() && m.param_word_freeze[idx].0 == fid {
            if m.param_word_freeze[idx].1 == reg {
                m.param_word_freeze.remove(idx);
            } else {
                idx += 1;
            }
        }
    }
}

/// Tail-rewrites a set of functions in `m.ops[m.n_ops..]`, remapping every owned block in `block_first_op`, updating
/// `func_first_op` and `func_frame_objs`.
struct TailCallerPatch {
    arg_lo: usize,
    items: Vec<CallerArgEdit>,
}

#[derive(Clone, Copy)]
enum CallerArgEdit {
    Load1 { arg_idx: usize, ptr_slot: u32, reg: u8, off0: u32, ty0: u8 },
    Frame2 {
        arg_idx: usize,
        src_off: u32,
        reg: u8,
        off0: u32,
        ty0: u8,
        r2: u8,
        off1: u32,
        ty1: u8,
        dead_fa_idx: Option<usize>,
    },
    Load2 { arg_idx: usize, ptr_slot: u32, reg: u8, off0: u32, ty0: u8, r2: u8, off1: u32, ty1: u8 },
    Frame3 {
        arg_idx: usize,
        src_off: u32,
        reg: u8,
        off0: u32,
        ty0: u8,
        r2: u8,
        off1: u32,
        ty1: u8,
        r3: u8,
        off2: u32,
        ty2: u8,
        dead_fa_idx: Option<usize>,
    },
    Load3 {
        arg_idx: usize,
        ptr_slot: u32,
        reg: u8,
        off0: u32,
        ty0: u8,
        r2: u8,
        off1: u32,
        ty1: u8,
        r3: u8,
        off2: u32,
        ty2: u8,
    },
}

fn caller_patches_bump(patches: &[TailCallerPatch]) -> u32 {
    let mut bump = 0u32;
    for p in patches {
        for it in &p.items {
            match it {
                CallerArgEdit::Load1 { .. } | CallerArgEdit::Load2 { .. } => bump = bump.max(16),
                CallerArgEdit::Load3 { .. } => bump = bump.max(32),
                CallerArgEdit::Frame2 { .. } | CallerArgEdit::Frame3 { .. } => {}
            }
        }
    }
    bump
}

fn apply_caller_tail_rewrites(
    m: &mut ModuleBuf,
    af: &ActiveFuncs,
    by_caller: FxMap<u32, Vec<TailCallerPatch>>,
) -> usize {
    if by_caller.is_empty() {
        return 0;
    }
    let orig_n_ops = m.n_ops;
    let orig_n_blocks = m.n_blocks;
    let ops_cap = m.ops.as_slice().len();

    let mut caller_list: Vec<(u32, usize, usize, u32, u32, u32, Vec<TailCallerPatch>)> =
        Vec::with_capacity(by_caller.len());
    {
        let ops = m.ops.as_slice();
        for (fid, mut patches) in by_caller {
            let (f_lo, f_hi) = af.bounds[fid as usize];
            if f_hi <= f_lo + 1 || ops[f_lo].code != OP_PROLOGUE || ops[f_lo].flags != 0 {
                continue;
            }
            let old_frame = ops[f_lo].a;
            let bump = caller_patches_bump(&patches);
            let max_frame = if bump == 32 { MAX_ORIG_FRAME_FOR_BUMP3 } else { MAX_ORIG_FRAME_FOR_BUMP };
            if bump > 0 && (old_frame > max_frame || old_frame % 8 != 0) {
                continue;
            }
            patches.sort_unstable_by_key(|p| p.arg_lo);
            caller_list.push((fid, f_lo, f_hi, old_frame, bump, ops[f_lo].d, patches));
        }
    }
    if caller_list.is_empty() {
        return 0;
    }
    caller_list.sort_unstable_by_key(|x| x.1);

    // Bucket existing blocks per rewritten caller.
    let mut fn_blocks: Vec<Vec<(u32, u32)>> = vec![Vec::new(); caller_list.len()];
    {
        let bfo = &m.block_first_op.as_slice()[..orig_n_blocks];
        for (blk, &op_idx) in bfo.iter().enumerate() {
            if op_idx == 0 || op_idx as usize >= orig_n_ops {
                continue;
            }
            let k = caller_list.partition_point(|x| x.1 < op_idx as usize);
            if k > 0 {
                let &(_, f_lo, f_hi, _, _, _, _) = &caller_list[k - 1];
                if (op_idx as usize) > f_lo && (op_idx as usize) < f_hi {
                    fn_blocks[k - 1].push((op_idx, blk as u32));
                }
            }
        }
    }

    let mut rewritten = 0usize;
    let mut buf: Vec<Op> = Vec::new();
    let mut old_to_new: Vec<u32> = Vec::new();

    for (ci, (fid, f_lo, f_hi, old_frame, bump, old_d, patches)) in caller_list.into_iter().enumerate() {
        let blks = &fn_blocks[ci];
        let new_frame = old_frame + bump;

        // Estimate extra ops.
        let mut extra_ops = 0usize;
        for p in &patches {
            for it in &p.items {
                match it {
                    CallerArgEdit::Load1 { .. } => extra_ops += 1,
                    CallerArgEdit::Frame2 { .. } => extra_ops += 1,
                    CallerArgEdit::Load2 { .. } => extra_ops += 3,
                    CallerArgEdit::Frame3 { .. } => extra_ops += 2,
                    CallerArgEdit::Load3 { .. } => extra_ops += 5,
                }
            }
        }
        let needed_ops = (f_hi - f_lo) + extra_ops;
        if m.n_ops + needed_ops > ops_cap {
            continue;
        }

        // Map `arg_lo -> patch_idx`, `arg_idx -> (patch_idx, item_idx)`, and dead `OP_FRAMEADDR` ops to NOP.
        let mut by_arg_lo: FxMap<usize, usize> = FxMap::default();
        let mut by_arg_idx: FxMap<usize, (usize, usize)> = FxMap::default();
        let mut dead_fas: FxSet<usize> = FxSet::default();
        for (pi, p) in patches.iter().enumerate() {
            by_arg_lo.insert(p.arg_lo, pi);
            for (ii, it) in p.items.iter().enumerate() {
                let ai = match *it {
                    CallerArgEdit::Load1 { arg_idx, .. }
                    | CallerArgEdit::Load2 { arg_idx, .. }
                    | CallerArgEdit::Load3 { arg_idx, .. } => arg_idx,
                    CallerArgEdit::Frame2 { arg_idx, dead_fa_idx, .. }
                    | CallerArgEdit::Frame3 { arg_idx, dead_fa_idx, .. } => {
                        if let Some(fa) = dead_fa_idx {
                            dead_fas.insert(fa);
                        }
                        arg_idx
                    }
                };
                by_arg_idx.insert(ai, (pi, ii));
            }
        }

        let new_f_lo = m.n_ops as u32;
        buf.clear();
        buf.reserve(needed_ops);
        old_to_new.clear();
        old_to_new.resize(f_hi - f_lo, u32::MAX);

        {
            let src = &m.ops.as_slice()[f_lo..f_hi];
            for rel in 0..(f_hi - f_lo) {
                let abs = f_lo + rel;
                // Record block landing point BEFORE any `OP_LOAD`s inserted right before `arg_lo`!
                old_to_new[rel] = new_f_lo + buf.len() as u32;
                if rel == 0 {
                    buf.push(Op {
                        code: OP_PROLOGUE,
                        ty: src[0].ty,
                        flags: 0,
                        d: if old_d != 0 { 1 } else { 0 },
                        a: new_frame,
                        b: src[0].b,
                    });
                    continue;
                }
                if let Some(&pi) = by_arg_lo.get(&abs) {
                    let mut tmp_cursor = old_frame;
                    for it in &patches[pi].items {
                        match *it {
                            CallerArgEdit::Load1 { ptr_slot, off0, ty0, .. } => {
                                buf.push(Op { code: OP_LOAD, ty: ty0, flags: 0, d: tmp_cursor, a: ptr_slot, b: off0 });
                                tmp_cursor += 8;
                            }
                            CallerArgEdit::Load2 { ptr_slot, off0, ty0, off1, ty1, .. } => {
                                buf.push(Op { code: OP_LOAD, ty: ty0, flags: 0, d: tmp_cursor, a: ptr_slot, b: off0 });
                                buf.push(Op {
                                    code: OP_LOAD,
                                    ty: ty1,
                                    flags: 0,
                                    d: tmp_cursor + 8,
                                    a: ptr_slot,
                                    b: off1,
                                });
                                tmp_cursor += 16;
                            }
                            CallerArgEdit::Load3 { ptr_slot, off0, ty0, off1, ty1, off2, ty2, .. } => {
                                buf.push(Op { code: OP_LOAD, ty: ty0, flags: 0, d: tmp_cursor, a: ptr_slot, b: off0 });
                                buf.push(Op {
                                    code: OP_LOAD,
                                    ty: ty1,
                                    flags: 0,
                                    d: tmp_cursor + 8,
                                    a: ptr_slot,
                                    b: off1,
                                });
                                buf.push(Op {
                                    code: OP_LOAD,
                                    ty: ty2,
                                    flags: 0,
                                    d: tmp_cursor + 16,
                                    a: ptr_slot,
                                    b: off2,
                                });
                                tmp_cursor += 24;
                            }
                            CallerArgEdit::Frame2 { .. } | CallerArgEdit::Frame3 { .. } => {}
                        }
                    }
                }
                if let Some(&(pi, ii)) = by_arg_idx.get(&abs) {
                    // Compute the exact tmp slot offset assigned to `(pi, ii)`.
                    let mut tmp_off = old_frame;
                    for prev_it in &patches[pi].items[..ii] {
                        match prev_it {
                            CallerArgEdit::Load1 { .. } => tmp_off += 8,
                            CallerArgEdit::Load2 { .. } => tmp_off += 16,
                            CallerArgEdit::Load3 { .. } => tmp_off += 24,
                            CallerArgEdit::Frame2 { .. } | CallerArgEdit::Frame3 { .. } => {}
                        }
                    }
                    match patches[pi].items[ii] {
                        CallerArgEdit::Load1 { reg, ty0, .. } => {
                            buf.push(Op { code: OP_ARG, ty: ty0, flags: reg as u16, d: 0, a: tmp_off, b: 0 });
                        }
                        CallerArgEdit::Frame2 { src_off, reg, off0, ty0, r2, off1, ty1, .. } => {
                            buf.push(Op { code: OP_ARG, ty: ty0, flags: reg as u16, d: 0, a: src_off + off0, b: 0 });
                            buf.push(Op { code: OP_ARG, ty: ty1, flags: r2 as u16, d: 0, a: src_off + off1, b: 0 });
                        }
                        CallerArgEdit::Load2 { reg, ty0, r2, ty1, .. } => {
                            buf.push(Op { code: OP_ARG, ty: ty0, flags: reg as u16, d: 0, a: tmp_off, b: 0 });
                            buf.push(Op { code: OP_ARG, ty: ty1, flags: r2 as u16, d: 0, a: tmp_off + 8, b: 0 });
                        }
                        CallerArgEdit::Frame3 { src_off, reg, off0, ty0, r2, off1, ty1, r3, off2, ty2, .. } => {
                            buf.push(Op { code: OP_ARG, ty: ty0, flags: reg as u16, d: 0, a: src_off + off0, b: 0 });
                            buf.push(Op { code: OP_ARG, ty: ty1, flags: r2 as u16, d: 0, a: src_off + off1, b: 0 });
                            buf.push(Op { code: OP_ARG, ty: ty2, flags: r3 as u16, d: 0, a: src_off + off2, b: 0 });
                        }
                        CallerArgEdit::Load3 { reg, ty0, r2, ty1, r3, ty2, .. } => {
                            buf.push(Op { code: OP_ARG, ty: ty0, flags: reg as u16, d: 0, a: tmp_off, b: 0 });
                            buf.push(Op { code: OP_ARG, ty: ty1, flags: r2 as u16, d: 0, a: tmp_off + 8, b: 0 });
                            buf.push(Op { code: OP_ARG, ty: ty2, flags: r3 as u16, d: 0, a: tmp_off + 16, b: 0 });
                        }
                    }
                } else if dead_fas.contains(&abs) {
                    buf.push(Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 });
                } else {
                    buf.push(src[rel]);
                }
            }
        }

        let added = buf.len();
        debug_assert!(m.n_ops + added <= ops_cap);
        m.ops.as_mut_slice()[m.n_ops..m.n_ops + added].copy_from_slice(&buf);
        m.bound_words += buf.iter().map(|op| op_bound(op) as u64).sum::<u64>();
        m.n_ops += added;
        m.func_first_op.as_mut_slice()[fid as usize] = new_f_lo;

        {
            let bfo = m.block_first_op.as_mut_slice();
            for &(old_op, blk) in blks {
                let mapped = old_to_new[(old_op as usize) - f_lo];
                debug_assert_ne!(mapped, u32::MAX);
                bfo[blk as usize] = mapped;
            }
        }

        if bump > 0
            && let Some(&(st, ln, orig_fr)) = m.func_frame_objs.get(fid as usize)
            && ln > 0
            && orig_fr == old_frame
        {
            let new_st = m.frame_objs.len() as u32;
            m.frame_objs.extend_from_within(st as usize..(st + ln) as usize);
            m.frame_objs.push((old_frame, 8));
            m.frame_objs.push((old_frame + 8, 8));
            let extra_objs = if bump == 32 {
                m.frame_objs.push((old_frame + 16, 8));
                3
            } else {
                2
            };
            m.func_frame_objs[fid as usize] = (new_st, ln + extra_objs, new_frame);
        }
        rewritten += 1;
    }

    rewritten
}

/// Returns `true` if NO op in `[f_lo+1..f_hi)` reads any byte in `[slot..slot+size)` (neither direct input nor
/// `OP_COPYN` source).
fn slot_never_read(ops: &[Op], f_lo: usize, f_hi: usize, slot: u32, size: u32) -> bool {
    for op in &ops[f_lo + 1..f_hi] {
        if op.code == OP_COPYN {
            if ranges_overlap(op.a, op.b, slot, size) {
                return false;
            }
            continue;
        }
        let (acc, n) = op_accesses(op);
        for a in &acc[..n] {
            if a.input && ranges_overlap(slot_of(op, a.field), a.size as u32, slot, size) {
                return false;
            }
        }
    }
    true
}

/// Checks whether every `OP_RETVAL`/`OP_RETVALF` immediately following `call_idx` writes to an unescaped, never-read
/// slot in `caller_fid`. Returns `Some(dead_retval_indices)` if the return value is 100% unused at this call site.
fn collect_dead_retvals(
    m: &ModuleBuf,
    caller_fid: u32,
    c_lo: usize,
    c_hi: usize,
    is_block_start: &BlockStartBits,
    call_idx: usize,
) -> Option<Vec<usize>> {
    let ops = m.ops.as_slice();
    // Bail if caller has raw/variadic ops.
    if ops[c_lo + 1..c_hi].iter().any(|op| matches!(op.code, OP_INSN | OP_RAW_A64 | OP_PARAMADDR)) {
        return None;
    }
    let mut dead_idxs = Vec::new();
    let mut k = call_idx + 1;
    while k < c_hi && !is_block_start.get(k) {
        let ro = ops[k];
        if ro.code == OP_NOP {
            k += 1;
            continue;
        }
        if !matches!(ro.code, OP_RETVAL | OP_RETVALF) {
            break;
        }
        let sz = tsz(ro.ty);
        if !slot_is_unescaped(m, caller_fid, c_lo, c_hi, ro.d, sz) || !slot_never_read(ops, c_lo, c_hi, ro.d, sz) {
            return None;
        }
        dead_idxs.push(k);
        k += 1;
    }
    // Defensive: if a block starts right at `k` and begins with `OP_RETVAL`/`OP_RETVALF`, bail.
    if k < c_hi && is_block_start.get(k) && matches!(ops[k].code, OP_RETVAL | OP_RETVALF) {
        return None;
    }
    Some(dead_idxs)
}

/// Checks whether a caller passes a single-use, never-read local stack buffer `&sret_buf` as `OP_ARG(TY_PTR, reg=0)`
/// to `call_idx`. Returns `Some((arg_idx, fa_idx))` when proven 100% dead.
fn match_dead_sret_caller_site(
    m: &ModuleBuf,
    caller_fid: u32,
    c_lo: usize,
    c_hi: usize,
    is_block_start: &BlockStartBits,
    call_idx: usize,
) -> Option<(usize, usize)> {
    let ops = m.ops.as_slice();
    let c_pro = ops[c_lo];
    if c_pro.code != OP_PROLOGUE || c_pro.flags != 0 || is_block_start.get(call_idx) {
        return None;
    }
    // Require exact `func_frame_objs` so we know the exact byte bounds of `sret_buf`.
    let &(st, ln, orig_frame) = m.func_frame_objs.get(caller_fid as usize)?;
    if ln == 0 || orig_frame != c_pro.a {
        return None;
    }
    let objs = m.frame_objs.get(st as usize..(st as usize).saturating_add(ln as usize))?;

    // Find `OP_ARG(TY_PTR, reg=0, ptr_slot)` in the contiguous arg list before `call_idx`.
    let mut arg0: Option<(usize, u32)> = None;
    let mut j = call_idx;
    while j > c_lo + 1 {
        let prev = ops[j - 1];
        match prev.code {
            OP_ARG => {
                if (prev.flags & 7) == 0 {
                    if prev.flags != 0 || prev.ty != TY_PTR || arg0.is_some() {
                        return None;
                    }
                    arg0 = Some((j - 1, prev.a));
                }
                j -= 1;
                if is_block_start.get(j) {
                    break;
                }
            }
            OP_ARGF | OP_ARGSTK | OP_ARGS | OP_NOP => {
                j -= 1;
                if is_block_start.get(j) {
                    break;
                }
            }
            _ => break,
        }
    }
    let (arg_idx, ptr_slot) = arg0?;
    if !slot_is_unescaped(m, caller_fid, c_lo, c_hi, ptr_slot, 8) {
        return None;
    }

    // Locate same-block `OP_FRAMEADDR(TY_PTR, ptr_slot, sret_buf)` and verify `ptr_slot` has NO other reads/writes
    // anywhere in `caller_fid`!
    let mut fa_idx: Option<usize> = None;
    let mut sret_buf = 0u32;
    let mut ptr_reads = 0usize;
    let mut ptr_writes = 0usize;
    for idx in (c_lo + 1)..c_hi {
        let op = ops[idx];
        if op.code == OP_COPYN {
            if ranges_overlap(op.a, op.b, ptr_slot, 8) || ranges_overlap(op.d, op.b, ptr_slot, 8) {
                return None;
            }
            continue;
        }
        let (acc, n) = op_accesses(&op);
        for a in &acc[..n] {
            if !ranges_overlap(slot_of(&op, a.field), a.size as u32, ptr_slot, 8) {
                continue;
            }
            if a.input {
                if idx != arg_idx {
                    return None;
                }
                ptr_reads += 1;
            } else {
                if op.code == OP_FRAMEADDR && op.d == ptr_slot && op.flags == 0 {
                    fa_idx = Some(idx);
                    sret_buf = op.a;
                    ptr_writes += 1;
                } else {
                    return None;
                }
            }
        }
    }
    let fa_idx = fa_idx?;
    if ptr_reads != 1 || ptr_writes != 1 || fa_idx >= arg_idx {
        return None;
    }
    // Verify `fa_idx` and `arg_idx` are in the same basic block.
    if is_block_start.any_in(fa_idx + 1, arg_idx) {
        return None;
    }

    // Verify `sret_buf` matches an exact recorded frame object `(o, sz)`, `fa_idx` is the SOLE `OP_FRAMEADDR` into
    // `[o..o+sz)` (and no `OP_FRAMEADDR` falls outside all recorded objects), and NO op reads `[o..o+sz)`.
    let &(o, sz) = objs.iter().find(|&&(o, _)| o == sret_buf)?;
    if sz == 0 {
        return None;
    }
    let o_end = o.saturating_add(sz);
    for (idx, op) in ops[c_lo + 1..c_hi].iter().enumerate() {
        let abs = c_lo + 1 + idx;
        if op.code == OP_FRAMEADDR {
            let fa = op.a;
            if fa >= o && fa < o_end {
                if abs != fa_idx {
                    return None;
                }
            } else if !objs.iter().any(|&(oo, ssz)| fa >= oo && fa < oo.saturating_add(ssz)) {
                return None;
            }
        }
    }
    if !slot_never_read(ops, c_lo, c_hi, o, sz) {
        return None;
    }

    Some((arg_idx, fa_idx))
}

/// Phase 0 (Wave 109 `I-01`): Whole-crate unused-return (3A) & unused-`FN_HINT_SRET` buffer (3B) elimination.
/// 100% in-place: returns `(unused_scalar_returns_eliminated, unused_sret_eliminated)`.
fn eliminate_unused_returns(
    m: &mut ModuleBuf,
    af: &ActiveFuncs,
    by_callee: &FxMap<u32, RetSites>,
    fids: &[u32],
    is_block_start: &BlockStartBits,
    dirty_measured_fids: &mut Vec<u32>,
) -> (usize, usize) {
    if fids.is_empty() {
        return (0, 0);
    }

    let mut n_unused_ret = 0usize;
    let mut n_unused_sret = 0usize;

    for &fid in fids {
        let rs = &by_callee[&fid];
        if rs.has_tail || rs.calls.is_empty() {
            continue;
        }
        let (f_lo, f_hi) = af.bounds[fid as usize];
        if f_hi <= f_lo + 1 || m.ops.as_slice()[f_lo].code != OP_PROLOGUE {
            continue;
        }
        if m.ops.as_slice()[f_lo + 1..f_hi]
            .iter()
            .any(|op| matches!(op.code, OP_INSN | OP_RAW_A64 | OP_PARAMADDR))
        {
            continue;
        }

        let is_sret = (m.fn_hints.get(fid as usize).copied().unwrap_or(0) & FN_HINT_SRET) != 0;

        if !is_sret {
            // --- Case 3A: Unused Scalar / Multi-Reg Return ---
            // Callee must actually emit at least one `OP_RETI` or `OP_ARG`/`OP_ARGF` before `OP_RET`.
            let mut callee_retis: Vec<usize> = Vec::new();
            let mut callee_ret_args: Vec<usize> = Vec::new();
            {
                let ops = m.ops.as_slice();
                for i in (f_lo + 1)..f_hi {
                    let op = ops[i];
                    if op.code == OP_RETI {
                        callee_retis.push(i);
                    } else if op.code == OP_RET {
                        let mut j = i;
                        while j > f_lo + 1 && !is_block_start.get(j) && matches!(ops[j - 1].code, OP_ARG | OP_ARGF) {
                            callee_ret_args.push(j - 1);
                            j -= 1;
                        }
                    }
                }
            }
            if callee_retis.is_empty() && callee_ret_args.is_empty() {
                continue;
            }

            // Verify EVERY caller ignores the return value (and collect any dead `OP_RETVAL`/`OP_RETVALF` ops).
            let mut caller_dead_retvals: Vec<(u32, Vec<usize>)> = Vec::with_capacity(rs.calls.len());
            let mut all_unused = true;
            for &(caller_fid, call_idx) in &rs.calls {
                let (c_lo, c_hi) = af.bounds[caller_fid as usize];
                if let Some(dead_rvs) = collect_dead_retvals(m, caller_fid, c_lo, c_hi, is_block_start, call_idx) {
                    caller_dead_retvals.push((caller_fid, dead_rvs));
                } else {
                    all_unused = false;
                    break;
                }
            }
            if !all_unused {
                continue;
            }

            // Commit 100% in-place!
            {
                let ops = m.ops.as_mut_slice();
                for idx in callee_retis {
                    ops[idx] = Op { code: OP_RET, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
                }
                for idx in callee_ret_args {
                    ops[idx] = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
                }
                for (caller_fid, dead_rvs) in caller_dead_retvals {
                    if !dead_rvs.is_empty() {
                        for idx in dead_rvs {
                            ops[idx] = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
                        }
                        dirty_measured_fids.push(caller_fid);
                    }
                }
            }
            if let Some(h) = m.fn_hints.get_mut(fid as usize) {
                *h &= !FN_HINT_RET_BOOL;
            }
            dirty_measured_fids.push(fid);
            n_unused_ret += 1;
        } else {
            // --- Case 3B: Unused `FN_HINT_SRET` Return Buffer ---
            // Locate single clean `OP_PARAM(TY_PTR, reg=0, sret_slot)` in `fid`.
            let mut sret_param: Option<(usize, u32)> = None;
            let mut bad_p0 = false;
            {
                let ops = m.ops.as_slice();
                for i in (f_lo + 1)..f_hi {
                    let op = ops[i];
                    if op.code == OP_PARAM && ((op.flags & !FLAG_NONNULL) & 7) == 0 {
                        if (op.flags & !FLAG_NONNULL) != 0 || op.ty != TY_PTR || sret_param.is_some() {
                            bad_p0 = true;
                            break;
                        }
                        sret_param = Some((i, op.d));
                    }
                }
            }
            let Some((p0_idx, sret_slot)) = sret_param else { continue };
            if bad_p0 || !slot_is_unescaped(m, fid, f_lo, f_hi, sret_slot, 8) {
                continue;
            }

            // Collect 1-hop clean derived pointers `p2 = OP_ADDI(TY_PTR|TY_I64, sret_slot, imm)` or
            // `OP_COPY(TY_PTR|TY_I64, sret_slot)` and verify `sret_slot` + every `p2` are strictly write-only
            // (`OP_STORE.d` / `OP_MEMCPY.d`) or x86_64 `OP_RETI(sret_slot)`.
            let mut derived_ptrs: Vec<(usize, u32)> = Vec::new();
            let mut sret_ok = true;
            {
                let ops = m.ops.as_slice();
                // First pass: discover candidate 1-hop derived ptrs from `sret_slot`.
                for i in (f_lo + 1)..f_hi {
                    let op = ops[i];
                    if matches!(op.code, OP_ADDI | OP_COPY)
                        && matches!(op.ty, TY_PTR | TY_I64)
                        && op.a == sret_slot
                        && op.d != sret_slot
                        && slot_is_unescaped(m, fid, f_lo, f_hi, op.d, 8)
                        && !derived_ptrs.iter().any(|&(_, s)| s == op.d)
                    {
                        derived_ptrs.push((i, op.d));
                    }
                }
            }

            let mut callee_nops: Vec<usize> = vec![p0_idx];
            let mut callee_retis: Vec<usize> = Vec::new();
            {
                let ops = m.ops.as_slice();
                for i in (f_lo + 1)..f_hi {
                    if i == p0_idx {
                        continue;
                    }
                    let op = ops[i];
                    if op.code == OP_COPYN {
                        let hits_any = ranges_overlap(op.a, op.b, sret_slot, 8)
                            || ranges_overlap(op.d, op.b, sret_slot, 8)
                            || derived_ptrs.iter().any(|&(_, ds)| {
                                ranges_overlap(op.a, op.b, ds, 8) || ranges_overlap(op.d, op.b, ds, 8)
                            });
                        if hits_any {
                            sret_ok = false;
                            break;
                        }
                        continue;
                    }
                    let (acc, n) = op_accesses(&op);
                    let mut op_kills_sret = false;
                    let mut op_is_sret_reti = false;
                    for a in &acc[..n] {
                        let s = slot_of(&op, a.field);
                        let sz = a.size as u32;
                        let hits_root = ranges_overlap(s, sz, sret_slot, 8);
                        let hit_derived = derived_ptrs.iter().find(|&&(_, ds)| ranges_overlap(s, sz, ds, 8)).copied();
                        if !hits_root && hit_derived.is_none() {
                            continue;
                        }
                        if !a.input {
                            // Allow ONLY the single defining op of a derived pointer; any redef of `sret_slot` or
                            // derived ptr aborts!
                            if let Some((def_i, ds)) = hit_derived
                                && def_i == i
                                && s == ds
                                && sz == 8
                            {
                                op_kills_sret = true;
                                continue;
                            }
                            sret_ok = false;
                            break;
                        }
                        // Input access of `sret_slot` or derived ptr:
                        if matches!(op.code, OP_STORE | OP_MEMCPY) && a.field == 0 {
                            op_kills_sret = true;
                        } else if hits_root
                            && matches!(op.code, OP_ADDI | OP_COPY)
                            && a.field == 1
                            && derived_ptrs.iter().any(|&(def_i, _)| def_i == i)
                        {
                            op_kills_sret = true;
                        } else if hits_root && op.code == OP_RETI && a.field == 1 {
                            op_is_sret_reti = true;
                        } else {
                            sret_ok = false;
                            break;
                        }
                    }
                    if !sret_ok {
                        break;
                    }
                    if op_kills_sret {
                        callee_nops.push(i);
                    } else if op_is_sret_reti {
                        callee_retis.push(i);
                    }
                }
            }
            if !sret_ok {
                continue;
            }

            // Verify EVERY caller passes a single-use, never-read `sret_buf` AND ignores any `OP_RETVAL`.
            let mut caller_edits: Vec<(u32, usize, usize, Vec<usize>)> = Vec::with_capacity(rs.calls.len());
            let mut all_callers_dead = true;
            for &(caller_fid, call_idx) in &rs.calls {
                if caller_fid == fid {
                    all_callers_dead = false;
                    break;
                }
                let (c_lo, c_hi) = af.bounds[caller_fid as usize];
                let Some(dead_rvs) = collect_dead_retvals(m, caller_fid, c_lo, c_hi, is_block_start, call_idx) else {
                    all_callers_dead = false;
                    break;
                };
                let Some((arg_idx, fa_idx)) =
                    match_dead_sret_caller_site(m, caller_fid, c_lo, c_hi, is_block_start, call_idx)
                else {
                    all_callers_dead = false;
                    break;
                };
                caller_edits.push((caller_fid, arg_idx, fa_idx, dead_rvs));
            }
            if !all_callers_dead {
                continue;
            }

            // Commit 100% in-place!
            {
                let ops = m.ops.as_mut_slice();
                for idx in callee_nops {
                    ops[idx] = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
                }
                for idx in callee_retis {
                    ops[idx] = Op { code: OP_RET, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
                }
                for (caller_fid, arg_idx, fa_idx, dead_rvs) in caller_edits {
                    ops[arg_idx] = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
                    ops[fa_idx] = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
                    for idx in dead_rvs {
                        ops[idx] = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
                    }
                    dirty_measured_fids.push(caller_fid);
                }
            }
            if let Some(h) = m.fn_hints.get_mut(fid as usize) {
                *h &= !FN_HINT_SRET;
            }
            clear_param_metadata(m, fid, 0);
            dirty_measured_fids.push(fid);
            n_unused_sret += 1;
        }
    }

    (n_unused_ret, n_unused_sret)
}

#[inline]
fn mask_for_ty(v: u64, ty: u8) -> u64 {
    match ty {
        TY_I8 => v & 0xff,
        TY_I16 => v & 0xffff,
        TY_I32 => v & 0xffff_ffff,
        _ => v,
    }
}

/// Traces a scalar slot backward within the same block from `reti_idx` (following `<= 1` `OP_COPY`) to detect a
/// compile-time `OP_CONST` value.
fn trace_same_block_const(
    m: &ModuleBuf,
    fid: u32,
    f_lo: usize,
    f_hi: usize,
    is_block_start: &BlockStartBits,
    reti_idx: usize,
    init_slot: u32,
    init_ty: u8,
) -> Option<u64> {
    if !is_gpr_scalar_ty(init_ty) {
        return None;
    }
    let ops = m.ops.as_slice();
    let mut cur_slot = init_slot;
    let cur_sz = tsz(init_ty);
    let mut cur_unescaped = slot_is_unescaped(m, fid, f_lo, f_hi, cur_slot, cur_sz);
    let mut hops = 0u8;

    let mut i = reti_idx;
    let mut steps = 0usize;
    while i > f_lo && steps < MAX_FRAMEADDR_SCAN {
        if is_block_start.get(i) {
            return None;
        }
        i -= 1;
        steps += 1;
        let op = ops[i];
        if op.code == OP_PROLOGUE {
            return None;
        }
        if op.code == OP_COPYN {
            if ranges_overlap(op.d, op.b, cur_slot, cur_sz) {
                return None;
            }
            continue;
        }
        let (acc, n) = op_accesses(&op);
        let mut writes_cur = false;
        let mut exact_write = false;
        for a in &acc[..n] {
            if !a.input && ranges_overlap(slot_of(&op, a.field), a.size as u32, cur_slot, cur_sz) {
                writes_cur = true;
                if a.field == 0 && op.d == cur_slot {
                    exact_write = true;
                }
            }
        }
        if writes_cur {
            if !exact_write {
                return None;
            }
            match op.code {
                OP_CONST if is_gpr_scalar_ty(op.ty) && tsz(op.ty) >= cur_sz => {
                    let raw = (op.a as u64) | ((op.b as u64) << 32);
                    return Some(mask_for_ty(raw, init_ty));
                }
                OP_COPY if hops < 1 && is_gpr_scalar_ty(op.ty) && tsz(op.ty) == cur_sz => {
                    cur_slot = op.a;
                    cur_unescaped = slot_is_unescaped(m, fid, f_lo, f_hi, cur_slot, cur_sz);
                    hops += 1;
                    continue;
                }
                _ => return None,
            }
        }
        if !cur_unescaped && op_may_alias_mem(op.code) {
            return None;
        }
    }
    None
}

/// Phase 0.5 (Wave 110 `I-01`): Whole-crate single-constant-return propagation (100% in-place).
///
/// When a closed-world non-address-taken callee (`!FN_HINT_SRET`, `0` `OP_TAILCALL` targeting it, `0` `OP_RET` /
/// `OP_TAILCALL*` inside it) ALWAYS returns the exact same constant integer/bool/null on every `OP_RETI` path, folds
/// every caller's `OP_RETVAL` directly into `OP_CONST` and converts the callee's `OP_RETI`s into `OP_RET`!
fn propagate_single_const_returns(
    m: &mut ModuleBuf,
    af: &ActiveFuncs,
    by_callee: &FxMap<u32, RetSites>,
    fids: &[u32],
    is_block_start: &BlockStartBits,
    dirty_measured_fids: &mut Vec<u32>,
) -> usize {
    if fids.is_empty() {
        return 0;
    }
    let mut n_const_ret = 0usize;

    for &fid in fids {
        let st = &by_callee[&fid];
        if st.has_tail || st.calls.is_empty() {
            continue;
        }
        if (m.fn_hints.get(fid as usize).copied().unwrap_or(0) & FN_HINT_SRET) != 0 {
            continue;
        }
        let (f_lo, f_hi) = af.bounds[fid as usize];
        if f_hi <= f_lo + 1 || m.ops.as_slice()[f_lo].code != OP_PROLOGUE {
            continue;
        }

        // Inspect all exits of `fid`: must have >= 1 `OP_RETI`, 0 `OP_RET`, 0 `OP_TAILCALL*`, and every `OP_RETI`
        // must produce the exact same constant `(ret_ty, const_val)`.
        let mut retis: Vec<usize> = Vec::new();
        let mut common: Option<(u8, u64)> = None;
        let mut ok = true;
        for i in (f_lo + 1)..f_hi {
            let op = m.ops.as_slice()[i];
            match op.code {
                OP_RET | OP_TAILCALL | OP_TAILCALLIND | OP_INSN | OP_RAW_A64 | OP_PARAMADDR => {
                    ok = false;
                    break;
                }
                OP_RETI => {
                    // Reject mixed int+FP returns (`OP_ARGF`/`OP_ARG` immediately preceding `OP_RETI`, e.g. SysV CRet::Mixed).
                    let ops = m.ops.as_slice();
                    let mut p = i;
                    while p > f_lo + 1 && !is_block_start.get(p) && ops[p - 1].code == OP_NOP {
                        p -= 1;
                    }
                    if p > f_lo + 1 && !is_block_start.get(p) && matches!(ops[p - 1].code, OP_ARG | OP_ARGF | OP_ARGS) {
                        ok = false;
                        break;
                    }
                    let Some(val) = trace_same_block_const(m, fid, f_lo, f_hi, is_block_start, i, op.a, op.ty) else {
                        ok = false;
                        break;
                    };
                    match common {
                        None => common = Some((op.ty, val)),
                        Some((pty, pval)) if pty == op.ty && pval == val => {}
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                    retis.push(i);
                }
                _ => {}
            }
        }
        let Some((ret_ty, const_val)) = common else { continue };
        if !ok || retis.is_empty() {
            continue;
        }

        // Validate every caller's `OP_RETVAL` after `OP_CALL(fid)` is clean (0 or 1 GPR `OP_RETVAL` with sub == 0,
        // width <= `tsz(ret_ty)`).
        let mut caller_retvals: Vec<(u32, usize, u8, u32)> = Vec::new();
        let mut all_callers_ok = true;
        {
            let ops = m.ops.as_slice();
            for &(caller_fid, call_idx) in &st.calls {
                let (_, c_hi) = af.bounds[caller_fid as usize];
                let mut k = call_idx + 1;
                while k < c_hi && !is_block_start.get(k) && ops[k].code == OP_NOP {
                    k += 1;
                }
                if k < c_hi && is_block_start.get(k) && matches!(ops[k].code, OP_RETVAL | OP_RETVALF) {
                    all_callers_ok = false;
                    break;
                }
                if k < c_hi && !is_block_start.get(k) && matches!(ops[k].code, OP_RETVAL | OP_RETVALF) {
                    let ro = ops[k];
                    if ro.code != OP_RETVAL
                        || (ro.flags & !FLAG_NONNULL) != 0
                        || !is_gpr_scalar_ty(ro.ty)
                        || tsz(ro.ty) > tsz(ret_ty)
                    {
                        all_callers_ok = false;
                        break;
                    }
                    // Reject if there's a second `OP_RETVAL` / `OP_RETVALF` right after (skipping `OP_NOP`s).
                    let mut k2 = k + 1;
                    while k2 < c_hi && !is_block_start.get(k2) && ops[k2].code == OP_NOP {
                        k2 += 1;
                    }
                    if k2 < c_hi && !is_block_start.get(k2) && matches!(ops[k2].code, OP_RETVAL | OP_RETVALF) {
                        all_callers_ok = false;
                        break;
                    }
                    caller_retvals.push((caller_fid, k, ro.ty, ro.d));
                }
            }
        }
        if !all_callers_ok || caller_retvals.is_empty() {
            continue;
        }

        // Commit 100% in-place: caller `OP_RETVAL -> OP_CONST`, callee `OP_RETI -> OP_RET`!
        {
            let ops = m.ops.as_mut_slice();
            for idx in retis {
                ops[idx] = Op { code: OP_RET, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
            }
            for (caller_fid, rv_idx, rv_ty, dst_slot) in caller_retvals {
                let mv = mask_for_ty(const_val, rv_ty);
                ops[rv_idx] = Op {
                    code: OP_CONST,
                    ty: rv_ty,
                    flags: 0,
                    d: dst_slot,
                    a: mv as u32,
                    b: (mv >> 32) as u32,
                };
                dirty_measured_fids.push(caller_fid);
            }
        }
        if let Some(h) = m.fn_hints.get_mut(fid as usize) {
            *h &= !FN_HINT_RET_BOOL;
        }
        dirty_measured_fids.push(fid);
        n_const_ret += 1;
    }

    n_const_ret
}

/// Whole-crate closed-world unused-return/sret elimination, single-constant-return propagation, dead-parameter
/// elimination & read-only small `&T` argument promotion (`I-01`).
/// Returns `(dead_params_stripped, ro_1w_promoted, ro_2w_promoted, unused_ret_elim, unused_sret_elim, const_ret_prop)`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn promote_dead_and_readonly_args(
    m: &mut ModuleBuf,
    is_x86: bool,
) -> (usize, usize, usize, usize, usize, usize) {
    promote_dead_and_readonly_args_live(m, is_x86, None)
}

/// Reachability-gated `I-01` argument/return promotion: when `live_fids` is provided, restricts all scans and
/// promotions strictly to reachable functions (avoiding dead-function overhead and dead-caller pollution of
/// `addr_taken` / `calls_by_callee`).
pub(crate) fn promote_dead_and_readonly_args_live(
    m: &mut ModuleBuf,
    is_x86: bool,
    live_fids: Option<&[bool]>,
) -> (usize, usize, usize, usize, usize, usize) {
    if std::env::var_os("CONCORDE_NO_ARG_PROMO").is_some() {
        return (0, 0, 0, 0, 0, 0);
    }
    if m.n_ops == 0 || m.n_funcs == 0 {
        return (0, 0, 0, 0, 0, 0);
    }

    let max_gprs: usize = if is_x86 { 6 } else { 8 };
    let af = ActiveFuncs::build_live(m, live_fids);
    if af.spans.is_empty() {
        return (0, 0, 0, 0, 0, 0);
    }
    let no_p0 = std::env::var_os("CONCORDE_ARG_PROMO_NO_P0").is_some();
    let no_p05 = std::env::var_os("CONCORDE_ARG_PROMO_NO_P05").is_some();
    let no_p1 = std::env::var_os("CONCORDE_ARG_PROMO_NO_P1").is_some();
    let no_p2a = std::env::var_os("CONCORDE_ARG_PROMO_NO_P2A").is_some();
    let no_p2b = std::env::var_os("CONCORDE_ARG_PROMO_NO_P2B").is_some();

    let (addr_taken, ret_sites_by_callee) = scan_addr_and_ret_sites(m, &af, !no_p0 || !no_p05);
    let is_block_start = BlockStartBits::from_module(m);

    let mut dirty_measured_fids: Vec<u32> = Vec::new();
    let mut ret_fids: Vec<u32> = ret_sites_by_callee.keys().copied().collect();
    ret_fids.sort_unstable();
    // Phase 0 (Wave 109): Unused scalar/multi-reg returns & unused `FN_HINT_SRET` return buffers (100% in-place).
    let (n_unused_ret, n_unused_sret) = if no_p0 {
        (0, 0)
    } else {
        eliminate_unused_returns(m, &af, &ret_sites_by_callee, &ret_fids, &is_block_start, &mut dirty_measured_fids)
    };
    // Phase 0.5 (Wave 110): Single-constant-return propagation (`OP_RETVAL -> OP_CONST`, `OP_RETI -> OP_RET`).
    let n_const_ret = if no_p05 {
        0
    } else {
        propagate_single_const_returns(
            m,
            &af,
            &ret_sites_by_callee,
            &ret_fids,
            &is_block_start,
            &mut dirty_measured_fids,
        )
    };
    drop(ret_sites_by_callee);
    drop(ret_fids);

    let calls_by_callee = collect_direct_call_sites(m, &af, &addr_taken, &is_block_start);
    if calls_by_callee.is_empty() {
        if let Some(ms) = m.measured.as_mut() {
            dirty_measured_fids.sort_unstable();
            dirty_measured_fids.dedup();
            for fid in &dirty_measured_fids {
                let (f_lo, _) = af.bounds[*fid as usize];
                ms.forget(f_lo as u32);
            }
        }
        return (0, 0, 0, n_unused_ret, n_unused_sret, n_const_ret);
    }

    // Analyze every direct-call-only callee that has >= 1 call site in parallel across `shared_pool()`.
    let cand_fids: Vec<u32> = calls_by_callee.iter().filter(|&(_, cc)| cc.total_sites > 0).map(|(&f, _)| f).collect();
    let mut analyses: FxMap<u32, CalleeAnalysis> = FxMap::default();
    let pool = concorde_cpu::shared_pool();
    let ops_ref = m.ops.as_slice();
    let fn_hints_ref = m.fn_hints.as_slice();
    let param_ro_ref = m.param_readonly.as_slice();
    let ffo_ref = m.func_frame_objs.as_slice();
    let fo_ref = m.frame_objs.as_slice();
    if cand_fids.len() >= 256 && pool.threads() > 1 {
        let mut results: Vec<Option<CalleeAnalysis>> = (0..cand_fids.len()).map(|_| None).collect();
        #[derive(Clone, Copy)]
        struct ResPtr(*mut Option<CalleeAnalysis>);
        unsafe impl Send for ResPtr {}
        unsafe impl Sync for ResPtr {}
        impl ResPtr {
            #[inline]
            fn p(self) -> *mut Option<CalleeAnalysis> {
                self.0
            }
        }
        let res_ptr = ResPtr(results.as_mut_ptr());
        let cand_ref = &cand_fids;
        let bounds_ref = &af.bounds;
        let bs_ref = &is_block_start;
        pool.for_each_claimed(cand_fids.len(), 64, |idx| {
            let fid = cand_ref[idx];
            let (f_lo, f_hi) = bounds_ref[fid as usize];
            let an = analyze_callee(ops_ref, fn_hints_ref, param_ro_ref, ffo_ref, fo_ref, fid, f_lo, f_hi, bs_ref);
            // SAFETY: each `idx` in `0..cand_fids.len()` is claimed at most once.
            unsafe { *res_ptr.p().add(idx) = an };
        });
        for (&fid, an) in cand_fids.iter().zip(results) {
            if let Some(an) = an {
                analyses.insert(fid, an);
            }
        }
    } else {
        for &fid in &cand_fids {
            let (f_lo, f_hi) = af.bounds[fid as usize];
            if let Some(an) =
                analyze_callee(ops_ref, fn_hints_ref, param_ro_ref, ffo_ref, fo_ref, fid, f_lo, f_hi, &is_block_start)
            {
                analyses.insert(fid, an);
            }
        }
    }
    if analyses.is_empty() {
        if let Some(ms) = m.measured.as_mut() {
            dirty_measured_fids.sort_unstable();
            dirty_measured_fids.dedup();
            for fid in &dirty_measured_fids {
                let (f_lo, _) = af.bounds[*fid as usize];
                ms.forget(f_lo as u32);
            }
        }
        if std::env::var_os("CONCORDE_ARG_PROMO_STATS").is_some() {
            eprintln!(
                "concorde arg_promo: dead_params=0, ro_1w_promoted=0 (sparse=0), ro_2w_promoted=0 (sparse=0), unused_ret={n_unused_ret}, unused_sret={n_unused_sret}, const_ret={n_const_ret}"
            );
        }
        return (0, 0, 0, n_unused_ret, n_unused_sret, n_const_ret);
    }

    let mut n_dead = 0usize;
    let mut n_ro1 = 0usize;
    let mut n_ro1_sparse = 0usize;
    let mut n_ro2 = 0usize;
    let mut n_ro2_sparse = 0usize;

    // -------------------------------------------------------------------------
    // Phase 1: Dead-Parameter Elimination (100% in-place -> OP_NOP)
    // -------------------------------------------------------------------------
    let mut sorted_fids: Vec<u32> = analyses.keys().copied().collect();
    sorted_fids.sort_unstable();

    if !no_p1 {
        for &fid in &sorted_fids {
            let Some(cc) = calls_by_callee.get(&fid) else { continue };
            let Some(an) = analyses.get_mut(&fid) else { continue };
            for r in 0..8usize {
                if an.roles[r] != Some(ParamRole::Dead) || !cc.all_clean[r] {
                    continue;
                }
                let Some(pd) = an.params[r] else { continue };
                // Replace callee `OP_PARAM(r)` with `OP_NOP`.
                {
                    let ops = m.ops.as_mut_slice();
                    ops[pd.op_idx] = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
                    for site in &cc.per_reg[r] {
                        ops[site.arg_idx] = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
                        dirty_measured_fids.push(site.caller_fid);
                    }
                }
                clear_param_metadata(m, fid, r as u8);
                an.used_param_regs &= !(1u8 << r);
                dirty_measured_fids.push(fid);
                n_dead += 1;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 2A / 2C: Read-Only 1-Field (Contiguous or Sparse Offset) `&T` Promotion
    // -------------------------------------------------------------------------
    // Track per-call-site Load1 count (cap at <= 2 Case B loads per call site so 1 `+16B` bump always fits)
    // and exact reserved tail ops so we NEVER partially commit a callee whose Case B callers wouldn't fit `ops_cap`.
    let ops_cap = m.ops.as_slice().len();
    let mut reserved_tail_ops = 0usize;
    let mut tail_callers_counted: FxSet<u32> = FxSet::default();
    let mut call_load_count: FxMap<usize, usize> = FxMap::default();
    let mut caller_tail_patches: FxMap<u32, FxMap<usize, TailCallerPatch>> = FxMap::default();

    for &fid in &sorted_fids {
        if no_p2a {
            break;
        }
        let Some(cc) = calls_by_callee.get(&fid) else { continue };
        let Some(an) = analyses.get(&fid) else { continue };
        let (f_lo, f_hi) = af.bounds[fid as usize];

        for r in 0..max_gprs {
            let Some(ParamRole::ReadOnly1 { off0, ty0, must_exec0 }) = an.roles[r] else { continue };
            if !cc.all_clean[r] {
                continue;
            }
            let Some(pd) = an.params[r] else { continue };
            let sz0 = tsz(ty0);
            let rch0 = reach(sz0);

            // Validate EVERY call site can be promoted (either Case A in-place or Case B tail-load).
            enum SitePlan {
                CaseA { arg_idx: usize, caller_fid: u32, field_off: u32, dead_fa_idx: Option<usize> },
                CaseB { site: CallSiteArg },
            }
            let mut plans: Vec<SitePlan> = Vec::with_capacity(cc.per_reg[r].len());
            let mut all_ok = true;
            let mut delta_tail_ops = 0usize;
            let mut new_tail_callers: FxSet<u32> = FxSet::default();
            for site in &cc.per_reg[r] {
                if !matches!(site.arg_ty, TY_PTR | TY_I64) {
                    all_ok = false;
                    break;
                }
                let (c_lo, c_hi) = af.bounds[site.caller_fid as usize];
                if !site.is_tail
                    && let Some((src_off, fa_idx, fa_slot)) = find_frameaddr_src(
                        m,
                        site.caller_fid,
                        c_lo,
                        c_hi,
                        &is_block_start,
                        site.arg_idx,
                        site.arg_slot,
                    )
                    && let Some(field_off) = src_off.checked_add(off0)
                    && field_off % sz0 == 0
                    && field_off.saturating_add(sz0) <= rch0
                    && caller_frame_obj_covers(m, site.caller_fid, c_lo, src_off, off0, sz0)
                {
                    let dead_fa_idx = (fa_slot == site.arg_slot
                        && frameaddr_is_single_use(
                            m,
                            site.caller_fid,
                            c_lo,
                            c_hi,
                            site.arg_slot,
                            fa_idx,
                            site.arg_idx,
                        ))
                    .then_some(fa_idx);
                    plans.push(SitePlan::CaseA {
                        arg_idx: site.arg_idx,
                        caller_fid: site.caller_fid,
                        field_off,
                        dead_fa_idx,
                    });
                } else {
                    // Case B requires entry-block `must_exec0` dominance (prevents speculative deref of dangling `&[]`),
                    // near caller frame <= MAX_ORIG_FRAME_FOR_BUMP, reachable `ptr_slot` & `tmp`, and <= 2 Case B loads.
                    let c_pro = m.ops.as_slice()[c_lo];
                    let cur_loads = call_load_count.get(&site.call_idx).copied().unwrap_or(0);
                    let tmp_slot = c_pro.a.saturating_add((cur_loads as u32) * 8);
                    if !must_exec0
                        || c_pro.flags != 0
                        || c_pro.a > MAX_ORIG_FRAME_FOR_BUMP
                        || c_pro.a % 8 != 0
                        || cur_loads >= 2
                        || site.arg_slot.saturating_add(8) > reach(8)
                        || tmp_slot.saturating_add(sz0) > rch0
                    {
                        all_ok = false;
                        break;
                    }
                    if !tail_callers_counted.contains(&site.caller_fid) && new_tail_callers.insert(site.caller_fid) {
                        delta_tail_ops += c_hi - c_lo;
                    }
                    delta_tail_ops += 1;
                    plans.push(SitePlan::CaseB { site: *site });
                }
            }
            if !all_ok || m.n_ops + reserved_tail_ops + delta_tail_ops > ops_cap {
                continue;
            }
            reserved_tail_ops += delta_tail_ops;
            tail_callers_counted.extend(new_tail_callers);

            // Commit callee in-place rewrite (`OP_PARAM` + `OP_LOAD -> OP_COPY` + NOP 1-hop `OP_ADDI`s).
            {
                let derived_r = &an.derived[r];
                let ops = m.ops.as_mut_slice();
                ops[pd.op_idx] = Op { code: OP_PARAM, ty: ty0, flags: r as u16, d: pd.slot, a: 0, b: 0 };
                for idx in (f_lo + 1)..f_hi {
                    if derived_r.iter().any(|dp| dp.def_idx == idx) {
                        ops[idx] = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
                        continue;
                    }
                    let op = ops[idx];
                    if op.code == OP_LOAD {
                        let matches_direct = op.a == pd.slot && op.b == off0;
                        let matches_derived = derived_r
                            .iter()
                            .any(|dp| dp.slot == op.a && dp.addi_off.checked_add(op.b) == Some(off0));
                        if matches_direct || matches_derived {
                            ops[idx] = Op { code: OP_COPY, ty: ty0, flags: 0, d: op.d, a: pd.slot, b: 0 };
                        }
                    }
                }
            }
            clear_param_metadata(m, fid, r as u8);
            dirty_measured_fids.push(fid);

            // Commit Case A callers in-place (NOPing dead single-use `OP_FRAMEADDR` escapes!) and queue Case B callers.
            for sp in plans {
                match sp {
                    SitePlan::CaseA { arg_idx, caller_fid, field_off, dead_fa_idx } => {
                        let ops = m.ops.as_mut_slice();
                        ops[arg_idx] = Op { code: OP_ARG, ty: ty0, flags: r as u16, d: 0, a: field_off, b: 0 };
                        if let Some(fa_idx) = dead_fa_idx {
                            ops[fa_idx] = Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 };
                        }
                        dirty_measured_fids.push(caller_fid);
                    }
                    SitePlan::CaseB { site } => {
                        *call_load_count.entry(site.call_idx).or_insert(0) += 1;
                        let entry = caller_tail_patches
                            .entry(site.caller_fid)
                            .or_default()
                            .entry(site.call_idx)
                            .or_insert_with(|| TailCallerPatch { arg_lo: site.arg_lo, items: Vec::new() });
                        entry.items.push(CallerArgEdit::Load1 {
                            arg_idx: site.arg_idx,
                            ptr_slot: site.arg_slot,
                            reg: r as u8,
                            off0,
                            ty0,
                        });
                    }
                }
            }
            n_ro1 += 1;
            if off0 != 0 {
                n_ro1_sparse += 1;
            }
        }
    }

    // Apply all queued Phase 2A Case B caller tail-rewrites.
    let p2a_moved_callers = !caller_tail_patches.is_empty();
    if p2a_moved_callers {
        let by_caller: FxMap<u32, Vec<TailCallerPatch>> = caller_tail_patches
            .into_iter()
            .map(|(fid, cmap)| (fid, cmap.into_values().collect()))
            .collect();
        apply_caller_tail_rewrites(m, &af, by_caller);
    }

    // Forget all in-place modified functions in `m.measured` before Phase 2B/2C.
    if let Some(ms) = m.measured.as_mut() {
        dirty_measured_fids.sort_unstable();
        dirty_measured_fids.dedup();
        for fid in &dirty_measured_fids {
            let (f_lo, _) = af.bounds[*fid as usize];
            ms.forget(f_lo as u32);
        }
    }

    // -------------------------------------------------------------------------
    // Phase 2B / 2C / 2D: Read-Only 2- & 3-Field Interprocedural SROA (`&(A, B)`, `&Vec<T>`, 3-word contexts)
    // -------------------------------------------------------------------------
    // Only callees that already exhibit at least one `ReadOnly2`/`ReadOnly3` parameter can be promoted in Phase 2B.
    let ro2_cands: Vec<u32> = if no_p2b {
        Vec::new()
    } else {
        sorted_fids
            .iter()
            .copied()
            .filter(|fid| {
                analyses.get(fid).is_some_and(|an| {
                    an.roles[..max_gprs]
                        .iter()
                        .any(|r| matches!(r, Some(ParamRole::ReadOnly2 { .. } | ParamRole::ReadOnly3 { .. })))
                })
            })
            .collect()
    };

    // Plan disjoint 2-/3-field promotions (<= 1 promoted multi-field param per callee, callers & callees disjoint).
    struct RoMultiPlan {
        fid: u32,
        reg: u8,
        r2: u8,
        pd: ParamDesc,
        off0: u32,
        ty0: u8,
        off1: u32,
        ty1: u8,
        /// Present for Wave 113 Phase 2D 3-field (`ReadOnly3`) ARM64 promotions: `(r3, off2, ty2)`.
        third: Option<(u8, u32, u8)>,
        derived: Vec<DerivedPtr>,
        caller_edits: Vec<(u32, usize, usize, CallerArgEdit)>,
    }
    let mut ro2_plans: Vec<RoMultiPlan> = Vec::new();
    let mut ro2_touched_fns: FxSet<u32> = FxSet::default();
    let mut ro2_used_calls: FxSet<usize> = FxSet::default();
    let mut n_ro3 = 0usize;

    // Only rebuild active spans/block-starts/call-sites when Phase 2B actually has candidates AND prior edits changed them.
    let af2_owned = (p2a_moved_callers && !ro2_cands.is_empty()).then(|| ActiveFuncs::build_live(m, live_fids));
    let af2: &ActiveFuncs = af2_owned.as_ref().unwrap_or(&af);
    let bs2_owned = (p2a_moved_callers && !ro2_cands.is_empty()).then(|| BlockStartBits::from_module(m));
    let is_block_start2: &BlockStartBits = bs2_owned.as_ref().unwrap_or(&is_block_start);
    let calls2_owned = (!ro2_cands.is_empty() && (p2a_moved_callers || n_dead > 0 || n_ro1 > 0))
        .then(|| collect_direct_call_sites(m, af2, &addr_taken, is_block_start2));
    let calls2: &FxMap<u32, CalleeCalls> = calls2_owned.as_ref().unwrap_or(&calls_by_callee);

    for &fid in &ro2_cands {
        if ro2_touched_fns.contains(&fid) {
            continue;
        }
        let Some(cc) = calls2.get(&fid) else { continue };
        if cc.total_sites == 0 {
            continue;
        }
        let (f_lo, f_hi) = af2.bounds[fid as usize];
        let Some(mut an) = analyze_callee(
            m.ops.as_slice(),
            &m.fn_hints,
            &m.param_readonly,
            &m.func_frame_objs,
            &m.frame_objs,
            fid,
            f_lo,
            f_hi,
            is_block_start2,
        ) else {
            continue;
        };

        let pro = m.ops.as_slice()[f_lo];
        if pro.code != OP_PROLOGUE || pro.flags != 0 || pro.a > MAX_ORIG_FRAME_FOR_BUMP || pro.a % 8 != 0 {
            continue;
        }
        let used_all = an.used_param_regs | cc.any_used_regs;
        // Find free GPRs `< max_gprs` unused in callee AND all callers.
        let mut free_gprs = (0..max_gprs).filter(|&k| (used_all & (1u8 << k)) == 0);
        let Some(r2) = free_gprs.next() else {
            continue;
        };
        // Wave 113 Phase 2D: 3-field `ReadOnly3` allowed strictly on ARM64 (`!is_x86`) when callee uses `<= 5` GPRs.
        let r3_opt = if !is_x86 && used_all.count_ones() <= 5 { free_gprs.next() } else { None };

        for r in 0..max_gprs {
            let role = an.roles[r];
            let (off0, ty0, must_exec0, off1, ty1, must_exec1, third_spec) = match role {
                Some(ParamRole::ReadOnly2 { off0, ty0, must_exec0, off1, ty1, must_exec1 }) => {
                    (off0, ty0, must_exec0, off1, ty1, must_exec1, None)
                }
                Some(ParamRole::ReadOnly3 {
                    off0,
                    ty0,
                    must_exec0,
                    off1,
                    ty1,
                    must_exec1,
                    off2,
                    ty2,
                    must_exec2,
                }) => {
                    let Some(r3) = r3_opt else { continue };
                    (off0, ty0, must_exec0, off1, ty1, must_exec1, Some((r3 as u8, off2, ty2, must_exec2)))
                }
                _ => continue,
            };
            if !cc.all_clean[r] {
                continue;
            }
            let Some(pd) = an.params[r] else { continue };
            let sz0 = tsz(ty0);
            let sz1 = tsz(ty1);
            let rch0 = reach(sz0);
            let rch1 = reach(sz1);
            // `p_slot2 = pro.a` must be within direct reach of `ty1`.
            if pro.a.saturating_add(sz1) > rch1 {
                continue;
            }
            if let Some((_, _, ty2, _)) = third_spec {
                let sz2 = tsz(ty2);
                if pro.a.saturating_add(8).saturating_add(sz2) > reach(sz2) {
                    continue;
                }
            }

            let mut edits: Vec<(u32, usize, usize, CallerArgEdit)> = Vec::with_capacity(cc.per_reg[r].len());
            let mut all_ok = true;
            let mut batch_callers: FxSet<u32> = FxSet::default();
            for site in &cc.per_reg[r] {
                let extra_reg_busy = third_spec.is_some_and(|(r3, ..)| (site.used_regs & (1u8 << r3)) != 0);
                if site.caller_fid == fid
                    || ro2_touched_fns.contains(&site.caller_fid)
                    || ro2_used_calls.contains(&site.call_idx)
                    || !matches!(site.arg_ty, TY_PTR | TY_I64)
                    || (site.used_regs & (1u8 << r2)) != 0
                    || extra_reg_busy
                {
                    all_ok = false;
                    break;
                }
                let (c_lo, c_hi) = af2.bounds[site.caller_fid as usize];
                let c_pro = m.ops.as_slice()[c_lo];
                if c_pro.code != OP_PROLOGUE || c_pro.flags != 0 {
                    all_ok = false;
                    break;
                }
                let fa_match = if !site.is_tail {
                    find_frameaddr_src(
                        m,
                        site.caller_fid,
                        c_lo,
                        c_hi,
                        is_block_start2,
                        site.arg_idx,
                        site.arg_slot,
                    )
                } else {
                    None
                };
                if let Some((src_off, fa_idx, fa_slot)) = fa_match
                    && let Some(f0) = src_off.checked_add(off0)
                    && let Some(f1) = src_off.checked_add(off1)
                    && f0 % sz0 == 0
                    && f1 % sz1 == 0
                    && f0.saturating_add(sz0) <= rch0
                    && f1.saturating_add(sz1) <= rch1
                    && caller_frame_obj_covers(m, site.caller_fid, c_lo, src_off, off0, sz0)
                    && caller_frame_obj_covers(m, site.caller_fid, c_lo, src_off, off1, sz1)
                    && third_spec.is_none_or(|(_, off2, ty2, _)| {
                        let sz2 = tsz(ty2);
                        src_off.checked_add(off2).is_some_and(|f2| {
                            f2 % sz2 == 0
                                && f2.saturating_add(sz2) <= reach(sz2)
                                && caller_frame_obj_covers(m, site.caller_fid, c_lo, src_off, off2, sz2)
                        })
                    })
                {
                    let dead_fa_idx = (fa_slot == site.arg_slot
                        && frameaddr_is_single_use(
                            m,
                            site.caller_fid,
                            c_lo,
                            c_hi,
                            site.arg_slot,
                            fa_idx,
                            site.arg_idx,
                        ))
                    .then_some(fa_idx);
                    let edit = match third_spec {
                        None => CallerArgEdit::Frame2 {
                            arg_idx: site.arg_idx,
                            src_off,
                            reg: r as u8,
                            off0,
                            ty0,
                            r2: r2 as u8,
                            off1,
                            ty1,
                            dead_fa_idx,
                        },
                        Some((r3, off2, ty2, _)) => CallerArgEdit::Frame3 {
                            arg_idx: site.arg_idx,
                            src_off,
                            reg: r as u8,
                            off0,
                            ty0,
                            r2: r2 as u8,
                            off1,
                            ty1,
                            r3,
                            off2,
                            ty2,
                            dead_fa_idx,
                        },
                    };
                    edits.push((site.caller_fid, site.arg_lo, site.call_idx, edit));
                } else {
                    let max_fr = if third_spec.is_some() { MAX_ORIG_FRAME_FOR_BUMP3 } else { MAX_ORIG_FRAME_FOR_BUMP };
                    let third_ok = third_spec.is_none_or(|(_, _, ty2, must_exec2)| {
                        let sz2 = tsz(ty2);
                        must_exec2 && c_pro.a.saturating_add(16).saturating_add(sz2) <= reach(sz2)
                    });
                    if !must_exec0
                        || !must_exec1
                        || !third_ok
                        || c_pro.a > max_fr
                        || c_pro.a % 8 != 0
                        || site.arg_slot.saturating_add(8) > reach(8)
                        || c_pro.a.saturating_add(sz0) > rch0
                        || c_pro.a.saturating_add(8).saturating_add(sz1) > rch1
                    {
                        all_ok = false;
                        break;
                    }
                    let edit = match third_spec {
                        None => CallerArgEdit::Load2 {
                            arg_idx: site.arg_idx,
                            ptr_slot: site.arg_slot,
                            reg: r as u8,
                            off0,
                            ty0,
                            r2: r2 as u8,
                            off1,
                            ty1,
                        },
                        Some((r3, off2, ty2, _)) => CallerArgEdit::Load3 {
                            arg_idx: site.arg_idx,
                            ptr_slot: site.arg_slot,
                            reg: r as u8,
                            off0,
                            ty0,
                            r2: r2 as u8,
                            off1,
                            ty1,
                            r3,
                            off2,
                            ty2,
                        },
                    };
                    edits.push((site.caller_fid, site.arg_lo, site.call_idx, edit));
                }
                batch_callers.insert(site.caller_fid);
            }
            if !all_ok || edits.is_empty() {
                continue;
            }
            // Reserve callee + callers + call sites in this disjoint batch.
            ro2_touched_fns.insert(fid);
            for cf in batch_callers {
                ro2_touched_fns.insert(cf);
            }
            for &(_, _, ci, _) in &edits {
                ro2_used_calls.insert(ci);
            }
            let derived = std::mem::take(&mut an.derived[r]);
            ro2_plans.push(RoMultiPlan {
                fid,
                reg: r as u8,
                r2: r2 as u8,
                pd,
                off0,
                ty0,
                off1,
                ty1,
                third: third_spec.map(|(r3, off2, ty2, _)| (r3, off2, ty2)),
                derived,
                caller_edits: edits,
            });
            break;
        }
    }

    if !ro2_plans.is_empty() {
        let ops_cap = m.ops.as_slice().len();
        let orig_n_ops2 = m.n_ops;
        let orig_n_blocks2 = m.n_blocks;

        // Collect blocks owned by Phase 2B/2C/2D callees.
        let mut callee_spans: Vec<(usize, usize, usize)> = ro2_plans
            .iter()
            .enumerate()
            .map(|(pi, p)| {
                let (lo, hi) = af2.bounds[p.fid as usize];
                (lo, hi, pi)
            })
            .collect();
        callee_spans.sort_unstable_by_key(|x| x.0);
        let mut callee_blks: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ro2_plans.len()];
        {
            let bfo = &m.block_first_op.as_slice()[..orig_n_blocks2];
            for (blk, &op_idx) in bfo.iter().enumerate() {
                if op_idx == 0 || op_idx as usize >= orig_n_ops2 {
                    continue;
                }
                let k = callee_spans.partition_point(|x| x.0 < op_idx as usize);
                if k > 0 {
                    let &(f_lo, f_hi, pi) = &callee_spans[k - 1];
                    if (op_idx as usize) > f_lo && (op_idx as usize) < f_hi {
                        callee_blks[pi].push((op_idx, blk as u32));
                    }
                }
            }
        }

        let mut ro2_caller_patches: FxMap<u32, FxMap<usize, TailCallerPatch>> = FxMap::default();
        let mut ro2_reserved_callers = 0usize;
        let mut buf: Vec<Op> = Vec::new();
        let mut old_to_new: Vec<u32> = Vec::new();

        for (pi, plan) in ro2_plans.into_iter().enumerate() {
            let (f_lo, f_hi) = af2.bounds[plan.fid as usize];
            let needed_ops = (f_hi - f_lo) + if plan.third.is_some() { 2 } else { 1 };
            // Also reserve enough op budget for all caller edits before committing the callee!
            let mut callers_extra = 0usize;
            let mut seen_c: FxSet<u32> = FxSet::default();
            for &(cf, _, _, edit) in &plan.caller_edits {
                if seen_c.insert(cf) {
                    let (clo, chi) = af2.bounds[cf as usize];
                    callers_extra += chi - clo;
                }
                callers_extra += match edit {
                    CallerArgEdit::Frame2 { .. } => 1,
                    CallerArgEdit::Load2 { .. } => 3,
                    CallerArgEdit::Frame3 { .. } => 2,
                    CallerArgEdit::Load3 { .. } => 5,
                    CallerArgEdit::Load1 { .. } => 1,
                };
            }
            if m.n_ops + ro2_reserved_callers + needed_ops + callers_extra > ops_cap {
                continue;
            }
            ro2_reserved_callers += callers_extra;

            let pro = m.ops.as_slice()[f_lo];
            let old_frame = pro.a;
            let p_slot2 = old_frame;
            let p_slot3 = old_frame + 8;
            let new_frame = old_frame + 16;
            let new_f_lo = m.n_ops as u32;

            buf.clear();
            buf.reserve(needed_ops);
            old_to_new.clear();
            old_to_new.resize(f_hi - f_lo, u32::MAX);

            {
                let src = &m.ops.as_slice()[f_lo..f_hi];
                for rel in 0..(f_hi - f_lo) {
                    let abs = f_lo + rel;
                    if rel == 0 {
                        old_to_new[0] = new_f_lo;
                        buf.push(Op {
                            code: OP_PROLOGUE,
                            ty: src[0].ty,
                            flags: 0,
                            d: if src[0].d != 0 { 1 } else { 0 },
                            a: new_frame,
                            b: src[0].b,
                        });
                        // Insert `OP_PARAM(ty1, r2, p_slot2)` (+ `OP_PARAM(ty2, r3, p_slot3)` for 3-field) after prologue.
                        buf.push(Op {
                            code: OP_PARAM,
                            ty: plan.ty1,
                            flags: plan.r2 as u16,
                            d: p_slot2,
                            a: 0,
                            b: 0,
                        });
                        if let Some((r3, _, ty2)) = plan.third {
                            buf.push(Op {
                                code: OP_PARAM,
                                ty: ty2,
                                flags: r3 as u16,
                                d: p_slot3,
                                a: 0,
                                b: 0,
                            });
                        }
                        continue;
                    }
                    old_to_new[rel] = new_f_lo + buf.len() as u32;
                    let op = src[rel];
                    if abs == plan.pd.op_idx {
                        buf.push(Op {
                            code: OP_PARAM,
                            ty: plan.ty0,
                            flags: plan.reg as u16,
                            d: plan.pd.slot,
                            a: 0,
                            b: 0,
                        });
                    } else if plan.derived.iter().any(|dp| dp.def_idx == abs) {
                        buf.push(Op { code: OP_NOP, ty: TY_I8, flags: 0, d: 0, a: 0, b: 0 });
                    } else if op.code == OP_LOAD {
                        let eff_off = if op.a == plan.pd.slot {
                            Some(op.b)
                        } else {
                            plan.derived.iter().find(|dp| dp.slot == op.a).and_then(|dp| dp.addi_off.checked_add(op.b))
                        };
                        if eff_off == Some(plan.off0) {
                            buf.push(Op { code: OP_COPY, ty: plan.ty0, flags: 0, d: op.d, a: plan.pd.slot, b: 0 });
                        } else if eff_off == Some(plan.off1) {
                            buf.push(Op { code: OP_COPY, ty: plan.ty1, flags: 0, d: op.d, a: p_slot2, b: 0 });
                        } else if let Some((_, off2, ty2)) = plan.third
                            && eff_off == Some(off2)
                        {
                            buf.push(Op { code: OP_COPY, ty: ty2, flags: 0, d: op.d, a: p_slot3, b: 0 });
                        } else {
                            buf.push(op);
                        }
                    } else {
                        buf.push(op);
                    }
                }
            }

            let added = buf.len();
            m.ops.as_mut_slice()[m.n_ops..m.n_ops + added].copy_from_slice(&buf);
            m.bound_words += buf.iter().map(|op| op_bound(op) as u64).sum::<u64>();
            m.n_ops += added;
            m.func_first_op.as_mut_slice()[plan.fid as usize] = new_f_lo;

            {
                let bfo = m.block_first_op.as_mut_slice();
                for &(old_op, blk) in &callee_blks[pi] {
                    let mapped = old_to_new[(old_op as usize) - f_lo];
                    debug_assert_ne!(mapped, u32::MAX);
                    bfo[blk as usize] = mapped;
                }
            }

            if let Some(&(st, ln, orig_fr)) = m.func_frame_objs.get(plan.fid as usize)
                && ln > 0
                && orig_fr == old_frame
            {
                let new_st = m.frame_objs.len() as u32;
                m.frame_objs.extend_from_within(st as usize..(st + ln) as usize);
                m.frame_objs.push((p_slot2, 8));
                let extra = if plan.third.is_some() {
                    m.frame_objs.push((p_slot3, 8));
                    2
                } else {
                    1
                };
                m.func_frame_objs[plan.fid as usize] = (new_st, ln + extra, new_frame);
            }
            clear_param_metadata(m, plan.fid, plan.reg);
            clear_param_metadata(m, plan.fid, plan.r2);
            if let Some((r3, ..)) = plan.third {
                clear_param_metadata(m, plan.fid, r3);
            }

            for (cf, arg_lo, call_idx, edit) in plan.caller_edits {
                let entry = ro2_caller_patches
                    .entry(cf)
                    .or_default()
                    .entry(call_idx)
                    .or_insert_with(|| TailCallerPatch { arg_lo, items: Vec::new() });
                entry.items.push(edit);
            }
            if plan.third.is_some() {
                n_ro3 += 1;
            } else {
                n_ro2 += 1;
                if plan.off0 != 0 || plan.off1 != 8 {
                    n_ro2_sparse += 1;
                }
            }
        }

        if !ro2_caller_patches.is_empty() {
            let by_caller: FxMap<u32, Vec<TailCallerPatch>> = ro2_caller_patches
                .into_iter()
                .map(|(fid, cmap)| (fid, cmap.into_values().collect()))
                .collect();
            apply_caller_tail_rewrites(m, &af2, by_caller);
        }
    }

    if std::env::var_os("CONCORDE_ARG_PROMO_STATS").is_some() {
        eprintln!(
            "concorde arg_promo: dead_params={n_dead}, ro_1w_promoted={n_ro1} (sparse={n_ro1_sparse}), ro_2w_promoted={n_ro2} (sparse={n_ro2_sparse}), ro_3w_promoted={n_ro3}, unused_ret={n_unused_ret}, unused_sret={n_unused_sret}, const_ret={n_const_ret}"
        );
    }

    (n_dead, n_ro1, n_ro2 + n_ro3, n_unused_ret, n_unused_sret, n_const_ret)
}

#[cfg(test)]
mod tests {
    use super::*;
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::Caps;
    use concorde_codegen::opcodes::{OP_ADD, OP_ICMP_EQ, OP_MUL};
    use concorde_gpu::MetalContext;

    fn test_caps() -> Caps {
        Caps { ops: 8192, funcs: 128, blocks: 512 }
    }

    #[test]
    fn wave108_dead_param_stripped_in_place_and_executes_correctly() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        // Callee `calc(x: i64, _dead_ctx: ptr, y: i64) -> i64 { x + y }`
        let calc = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, calc, 0);
            let x = b.param(TY_I64, 0);
            let _dead = b.param(TY_PTR, 1);
            let y = b.param(TY_I64, 2);
            let s = b.bin_new(OP_ADD, TY_I64, x, y);
            b.ret_val(TY_I64, s);
            b.finish();
        }
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let y = b.param(TY_I64, 1);
            let dummy = b.konst_new(TY_PTR, 0x1234);
            let r = b.call(calc, &[(TY_I64, x), (TY_PTR, dummy), (TY_I64, y)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }
        m.entry_func = entry.0;

        let (dead, ro1, ro2, uret, usret, cret) = promote_dead_and_readonly_args(&mut m, false);
        assert_eq!((dead, ro1, ro2, uret, usret, cret), (1, 0, 0, 0, 0, 0));

        // Verify reg 1 OP_PARAM is gone in `calc` and reg 1 OP_ARG is gone in `entry`.
        let c_lo = m.func_first_op.as_slice()[calc.0 as usize] as usize;
        for op in &m.ops.as_slice()[c_lo + 1..] {
            if op.code == OP_PROLOGUE {
                break;
            }
            assert!(!(op.code == OP_PARAM && (op.flags & 7) == 1), "dead OP_PARAM(1) must be stripped");
        }

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            assert_eq!(jit.call_i64(sym_hash("_entry"), 17, 25).expect("jit call"), 42);
        }
    }

    #[test]
    fn wave108_ro_1word_ref_promotes_both_frameaddr_and_general_ptr_callers() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        // Callee `add_ref(a: &i64, b: i64) -> i64 { *a + b }` with `param_readonly = 1 << 0`.
        let add_ref = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, add_ref, 0);
            let p = b.param(TY_PTR, 0);
            let y = b.param(TY_I64, 1);
            let v = b.slot(TY_I64);
            b.load(TY_I64, v, p, 0);
            let s = b.bin_new(OP_ADD, TY_I64, v, y);
            b.ret_val(TY_I64, s);
            b.finish();
        }
        // Helper taking external pointer `fwd(p: &i64, y: i64) -> i64 { add_ref(p, y) }` (Case B general ptr).
        let fwd = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, fwd, 0);
            let p = b.param(TY_PTR, 0);
            let y = b.param(TY_I64, 1);
            let r = b.call(add_ref, &[(TY_PTR, p), (TY_I64, y)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }
        // Entry calls BOTH `add_ref(&local, y)` (Case A `OP_FRAMEADDR`) AND `fwd(&local, y)` (Case B general ptr).
        // Expected: `(x + y) + (x + y) = 2*(x + y)`.
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let y = b.param(TY_I64, 1);
            let local = b.slot(TY_I64);
            b.copy(TY_I64, local, x);
            let p1 = b.slot(TY_PTR);
            b.frame_addr(p1, local);
            let r1 = b.call(add_ref, &[(TY_PTR, p1), (TY_I64, y)], Some(TY_I64)).unwrap();
            let p2 = b.slot(TY_PTR);
            b.frame_addr(p2, local);
            let r2 = b.call(fwd, &[(TY_PTR, p2), (TY_I64, y)], Some(TY_I64)).unwrap();
            let tot = b.bin_new(OP_ADD, TY_I64, r1, r2);
            b.ret_val(TY_I64, tot);
            b.finish();
        }
        m.entry_func = entry.0;
        m.param_readonly = vec![0; m.n_funcs];
        m.param_readonly[add_ref.0 as usize] = 1u16 << 0;

        let (dead, ro1, ro2, uret, usret, cret) = promote_dead_and_readonly_args(&mut m, false);
        assert_eq!((dead, ro1, ro2, uret, usret, cret), (0, 1, 0, 0, 0, 0));

        // Verify `add_ref` has ZERO `OP_LOAD` remaining!
        let a_lo = m.func_first_op.as_slice()[add_ref.0 as usize] as usize;
        for op in &m.ops.as_slice()[a_lo + 1..m.n_ops] {
            if op.code == OP_PROLOGUE {
                break;
            }
            assert_ne!(op.code, OP_LOAD, "promoted 1-word &T callee must have 0 OP_LOAD");
        }
        assert_eq!(m.param_readonly[add_ref.0 as usize], 0, "readonly bit must be cleared after promotion");

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            assert_eq!(jit.call_i64(sym_hash("_entry"), 10, 23).expect("jit call"), 66);
        }
    }

    #[test]
    fn wave108_ro_2word_16b_ref_promotes_into_two_gprs_and_executes_correctly() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        // Callee `pair_dot(pair: &(i64, i64), scale: i64) -> i64 { pair.0 * scale + pair.1 }`
        let pair_dot = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, pair_dot, 0);
            let p = b.param(TY_PTR, 0);
            let scale = b.param(TY_I64, 1);
            let f0 = b.slot(TY_I64);
            let f1 = b.slot(TY_I64);
            b.load(TY_I64, f0, p, 0);
            b.load(TY_I64, f1, p, 8);
            let prod = b.bin_new(OP_MUL, TY_I64, f0, scale);
            let sum = b.bin_new(OP_ADD, TY_I64, prod, f1);
            b.ret_val(TY_I64, sum);
            b.finish();
        }
        // Case B caller receiving general pointer.
        let fwd_pair = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, fwd_pair, 0);
            let p = b.param(TY_PTR, 0);
            let scale = b.param(TY_I64, 1);
            let r = b.call(pair_dot, &[(TY_PTR, p), (TY_I64, scale)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }
        // Entry builds `(x, y)` on stack, calls `pair_dot(&pair, 3)` (Case A) + `fwd_pair(&pair, 5)` (Case B).
        // Expected: `(3*x + y) + (5*x + y) = 8*x + 2*y`.
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let y = b.param(TY_I64, 1);
            let pair = b.slot_bytes(16, 8);
            b.copy(TY_I64, pair, x);
            b.copy(TY_I64, pair + 8, y);
            let p1 = b.slot(TY_PTR);
            b.frame_addr(p1, pair);
            let k3 = b.konst_new(TY_I64, 3);
            let r1 = b.call(pair_dot, &[(TY_PTR, p1), (TY_I64, k3)], Some(TY_I64)).unwrap();
            let p2 = b.slot(TY_PTR);
            b.frame_addr(p2, pair);
            let k5 = b.konst_new(TY_I64, 5);
            let r2 = b.call(fwd_pair, &[(TY_PTR, p2), (TY_I64, k5)], Some(TY_I64)).unwrap();
            let tot = b.bin_new(OP_ADD, TY_I64, r1, r2);
            b.ret_val(TY_I64, tot);
            b.finish();
        }
        m.entry_func = entry.0;
        m.param_readonly = vec![0; m.n_funcs];
        m.param_readonly[pair_dot.0 as usize] = 1u16 << 0;

        let (dead, ro1, ro2, uret, usret, cret) = promote_dead_and_readonly_args(&mut m, false);
        assert_eq!((dead, ro1, ro2, uret, usret, cret), (0, 0, 1, 0, 0, 0));

        // Verify `pair_dot` (now at tail of `m.ops`) has ZERO `OP_LOAD` remaining!
        let p_lo = m.func_first_op.as_slice()[pair_dot.0 as usize] as usize;
        for op in &m.ops.as_slice()[p_lo + 1..m.n_ops] {
            if op.code == OP_PROLOGUE {
                break;
            }
            assert_ne!(op.code, OP_LOAD, "promoted 2-word &T callee must have 0 OP_LOAD");
        }

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            assert_eq!(jit.call_i64(sym_hash("_entry"), 7, 11).expect("jit call"), 8 * 7 + 2 * 11);
        }
    }

    #[test]
    fn wave108_guards_address_taken_non_readonly_ptr_cmp_and_sret() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        // 1. Address-taken callee (must NOT touch dead param or ro ref).
        let addr_taken_fn = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, addr_taken_fn, 0);
            let _dead = b.param(TY_I64, 0);
            let k = b.konst_new(TY_I64, 1);
            b.ret_val(TY_I64, k);
            b.finish();
        }
        // 2. Non-readonly callee (`&mut i64`, `param_readonly == 0`).
        let non_ro_fn = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, non_ro_fn, 0);
            let p = b.param(TY_PTR, 0);
            let v = b.slot(TY_I64);
            b.load(TY_I64, v, p, 0);
            b.ret_val(TY_I64, v);
            b.finish();
        }
        // 3. Readonly callee that compares pointer identity (`p == q`) -> must NOT promote!
        let ptr_cmp_fn = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, ptr_cmp_fn, 0);
            let p = b.param(TY_PTR, 0);
            let q = b.param(TY_PTR, 1);
            let eq = b.cmp_new(OP_ICMP_EQ, TY_I64, p, q);
            let v = b.slot(TY_I64);
            b.load(TY_I64, v, p, 0);
            let _ = eq;
            b.ret_val(TY_I64, v);
            b.finish();
        }
        // 4. `FN_HINT_SRET` param 0 unused (e.g. trapping stub) -> must NOT strip param 0!
        let sret_fn = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, sret_fn, 0);
            let _sret = b.param(TY_PTR, 0);
            b.trap();
            b.finish();
        }
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let fa = b.slot(TY_PTR);
            b.func_addr(fa, addr_taken_fn);
            let _ = b.call(addr_taken_fn, &[(TY_I64, x)], Some(TY_I64));
            let local = b.slot(TY_I64);
            b.copy(TY_I64, local, x);
            let p = b.slot(TY_PTR);
            b.frame_addr(p, local);
            let r1 = b.call(non_ro_fn, &[(TY_PTR, p)], Some(TY_I64)).unwrap();
            let r2 = b.call(ptr_cmp_fn, &[(TY_PTR, p), (TY_PTR, p)], Some(TY_I64)).unwrap();
            let _ = b.call(sret_fn, &[(TY_PTR, p)], None);
            let s1 = b.bin_new(OP_ADD, TY_I64, x, r1);
            let s2 = b.bin_new(OP_ADD, TY_I64, s1, r2);
            b.ret_val(TY_I64, s2);
            b.finish();
        }
        m.entry_func = entry.0;
        m.param_readonly = vec![0; m.n_funcs];
        m.param_readonly[ptr_cmp_fn.0 as usize] = 1u16 << 0;
        m.fn_hints = vec![0; m.n_funcs];
        m.fn_hints[sret_fn.0 as usize] = FN_HINT_SRET;

        let (dead, ro1, ro2, uret, usret, cret) = promote_dead_and_readonly_args(&mut m, false);
        assert_eq!((dead, ro1, ro2, uret, usret, cret), (0, 0, 0, 0, 0, 0), "all 4 guarded functions must be untouched");
    }

    #[test]
    fn wave109_unused_scalar_return_eliminated_and_chains_dead_param() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        // Global counter so `bump` has a real observable side effect while its return value is unused.
        let ctr_off = m.add_data(&0i64.to_le_bytes(), 8);

        // Callee `bump(delta: i64, unused_ret_seed: i64) -> i64`:
        // `*ctr += delta; return unused_ret_seed;`
        // Phase 0 turns `OP_RETI(unused_ret_seed)` -> `OP_RET`, which makes `unused_ret_seed` DEAD ->
        // Phase 1 immediately strips `unused_ret_seed` too!
        let bump = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, bump, 0);
            let delta = b.param(TY_I64, 0);
            let seed = b.param(TY_I64, 1);
            let gp = b.slot(TY_PTR);
            b.global_addr(gp, false, ctr_off);
            let cur = b.slot(TY_I64);
            b.load(TY_I64, cur, gp, 0);
            let nxt = b.bin_new(OP_ADD, TY_I64, cur, delta);
            b.store(TY_I64, gp, nxt, 0);
            b.ret_val(TY_I64, seed);
            b.finish();
        }
        // Entry calls `bump(x, 999)` and `bump(y, 777)` ignoring returned slots, then returns `*ctr` (`x + y`).
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let y = b.param(TY_I64, 1);
            let k999 = b.konst_new(TY_I64, 999);
            let _ignored1 = b.call(bump, &[(TY_I64, x), (TY_I64, k999)], Some(TY_I64)).unwrap();
            let k777 = b.konst_new(TY_I64, 777);
            let _ignored2 = b.call(bump, &[(TY_I64, y), (TY_I64, k777)], Some(TY_I64)).unwrap();
            let gp = b.slot(TY_PTR);
            b.global_addr(gp, false, ctr_off);
            let out = b.slot(TY_I64);
            b.load(TY_I64, out, gp, 0);
            b.ret_val(TY_I64, out);
            b.finish();
        }
        m.entry_func = entry.0;
        m.fn_hints = vec![0; m.n_funcs];
        m.fn_hints[bump.0 as usize] = FN_HINT_RET_BOOL;

        let (dead, ro1, ro2, uret, usret, cret) = promote_dead_and_readonly_args(&mut m, false);
        assert_eq!((dead, ro1, ro2, uret, usret, cret), (1, 0, 0, 1, 0, 0));
        assert_eq!(m.fn_hints[bump.0 as usize] & FN_HINT_RET_BOOL, 0);

        // Verify `bump` now has ZERO `OP_RETI` and ZERO `OP_PARAM(1)`.
        let b_lo = m.func_first_op.as_slice()[bump.0 as usize] as usize;
        for op in &m.ops.as_slice()[b_lo + 1..m.n_ops] {
            if op.code == OP_PROLOGUE {
                break;
            }
            assert_ne!(op.code, OP_RETI);
            assert!(!(op.code == OP_PARAM && (op.flags & 7) == 1));
        }

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            assert_eq!(jit.call_i64(sym_hash("_entry"), 19, 23).expect("jit call"), 42);
            assert_eq!(jit.call_i64(sym_hash("_entry"), 100, -58).expect("jit call"), 42);
        }
    }

    #[test]
    fn wave109_unused_sret_buffer_eliminated_and_executes_correctly() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        let ctr_off = m.add_data(&0i64.to_le_bytes(), 8);

        // Callee `fill_big(sret: *mut [i64; 5], delta: i64)` with `FN_HINT_SRET`:
        // writes `*ctr += delta` (live side effect!), writes 5 words into `*sret` (including via derived `OP_ADDI`),
        // and returns `sret` in `OP_RETI` (testing x86_64 SysV ABI `rax = sret` path too!).
        let fill_big = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, fill_big, 0);
            let sret = b.param(TY_PTR, 0);
            let delta = b.param(TY_I64, 1);
            let gp = b.slot(TY_PTR);
            b.global_addr(gp, false, ctr_off);
            let cur = b.slot(TY_I64);
            b.load(TY_I64, cur, gp, 0);
            let nxt = b.bin_new(OP_ADD, TY_I64, cur, delta);
            b.store(TY_I64, gp, nxt, 0);

            // Dead sret stores (direct + 1-hop `OP_ADDI` derived pointer).
            b.store(TY_I64, sret, nxt, 0);
            b.store(TY_I64, sret, delta, 8);
            let p_hi = b.slot(TY_PTR);
            b.imm(OP_ADDI, TY_PTR, p_hi, sret, 24);
            b.store(TY_I64, p_hi, nxt, 0);
            b.ret_val(TY_I64, sret);
            b.finish();
        }
        // Entry allocates two 40-byte `sret_buf`s, passes them to `fill_big(x)` and `fill_big(y)`, never reads either,
        // and returns `*ctr` (`x + y`).
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let y = b.param(TY_I64, 1);
            let sret_buf1 = b.slot_bytes(40, 8);
            let sp1 = b.slot(TY_PTR);
            b.frame_addr(sp1, sret_buf1);
            let _ret1 = b.call(fill_big, &[(TY_PTR, sp1), (TY_I64, x)], Some(TY_I64)).unwrap();
            let sret_buf2 = b.slot_bytes(40, 8);
            let sp2 = b.slot(TY_PTR);
            b.frame_addr(sp2, sret_buf2);
            let _ret2 = b.call(fill_big, &[(TY_PTR, sp2), (TY_I64, y)], Some(TY_I64)).unwrap();
            let gp = b.slot(TY_PTR);
            b.global_addr(gp, false, ctr_off);
            let out = b.slot(TY_I64);
            b.load(TY_I64, out, gp, 0);
            b.ret_val(TY_I64, out);
            b.finish();
        }
        m.entry_func = entry.0;
        m.fn_hints = vec![0; m.n_funcs];
        m.fn_hints[fill_big.0 as usize] = FN_HINT_SRET;

        let (dead, ro1, ro2, uret, usret, cret) = promote_dead_and_readonly_args(&mut m, false);
        assert_eq!((dead, ro1, ro2, uret, usret, cret), (0, 0, 0, 0, 1, 0));
        assert_eq!(m.fn_hints[fill_big.0 as usize] & FN_HINT_SRET, 0, "FN_HINT_SRET must be cleared");

        // Verify `fill_big` has ONLY 1 `OP_STORE` left (the live global `*ctr` store; all 3 sret stores stripped!)
        // and ZERO `OP_PARAM(0)` / ZERO `OP_RETI`.
        let f_lo = m.func_first_op.as_slice()[fill_big.0 as usize] as usize;
        let mut stores = 0usize;
        for op in &m.ops.as_slice()[f_lo + 1..m.n_ops] {
            if op.code == OP_PROLOGUE {
                break;
            }
            if op.code == OP_STORE {
                stores += 1;
            }
            assert_ne!(op.code, OP_RETI);
            assert!(!(op.code == OP_PARAM && (op.flags & 7) == 0));
        }
        assert_eq!(stores, 1, "all 3 dead sret stores must be stripped, keeping only live global store");

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            assert_eq!(jit.call_i64(sym_hash("_entry"), 30, 12).expect("jit call"), 42);
            assert_eq!(jit.call_i64(sym_hash("_entry"), 50, -8).expect("jit call"), 42);
        }
    }

    #[test]
    fn wave109_unused_return_guards_tailcall_and_live_sret_read() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        // 1. Tail-called scalar callee: MUST NOT strip return value!
        let tail_target = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, tail_target, 0);
            let x = b.param(TY_I64, 0);
            let k1 = b.konst_new(TY_I64, 1);
            let s = b.bin_new(OP_ADD, TY_I64, x, k1);
            b.ret_val(TY_I64, s);
            b.finish();
        }
        // 2. Live `sret` callee whose caller reads `sret_buf[0]`: MUST NOT strip!
        let live_sret = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, live_sret, 0);
            let sret = b.param(TY_PTR, 0);
            let x = b.param(TY_I64, 1);
            b.store(TY_I64, sret, x, 0);
            b.ret();
            b.finish();
        }
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let sret_buf = b.slot_bytes(40, 8);
            let sp = b.slot(TY_PTR);
            b.frame_addr(sp, sret_buf);
            let _ = b.call(live_sret, &[(TY_PTR, sp), (TY_I64, x)], None);
            let read_back = b.slot(TY_I64);
            b.copy(TY_I64, read_back, sret_buf);
            b.tail_call(tail_target, &[(TY_I64, read_back)]);
            b.finish();
        }
        m.entry_func = entry.0;
        m.fn_hints = vec![0; m.n_funcs];
        m.fn_hints[live_sret.0 as usize] = FN_HINT_SRET;

        let (dead, ro1, ro2, uret, usret, cret) = promote_dead_and_readonly_args(&mut m, false);
        assert_eq!((dead, ro1, ro2, uret, usret, cret), (0, 0, 0, 0, 0, 0));
    }

    #[test]
    fn wave110_single_const_return_folds_caller_retval_and_guards_multi_const() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        let ctr_off = m.add_data(&0i64.to_le_bytes(), 8);

        // 1. Callee `always_ok(x: i64) -> i64`: two branches, BOTH return constant `7` (while updating `*ctr`).
        let always_ok = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, always_ok, 0);
            let x = b.param(TY_I64, 0);
            let b_neg = b.new_block();
            let gp = b.slot(TY_PTR);
            b.global_addr(gp, false, ctr_off);
            let zero = b.konst_new(TY_I64, 0);
            b.jmp_cmp(concorde_codegen::opcodes::OP_JMP_SLT, TY_I64, x, zero, b_neg);
            b.store(TY_I64, gp, x, 0);
            let c7a = b.konst_new(TY_I64, 7);
            b.ret_val(TY_I64, c7a);

            b.place(b_neg);
            let c7b = b.konst_new(TY_I64, 7);
            b.ret_val(TY_I64, c7b);
            b.finish();
        }
        // 2. Callee `two_consts(x: i64) -> i64`: returns `1` or `2` -> MUST NOT fold!
        let two_consts = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, two_consts, 0);
            let x = b.param(TY_I64, 0);
            let b_nz = b.new_block();
            let zero = b.konst_new(TY_I64, 0);
            b.jmp_cmp(concorde_codegen::opcodes::OP_JMP_NE, TY_I64, x, zero, b_nz);
            let c1 = b.konst_new(TY_I64, 1);
            b.ret_val(TY_I64, c1);

            b.place(b_nz);
            let c2 = b.konst_new(TY_I64, 2);
            b.ret_val(TY_I64, c2);
            b.finish();
        }
        // Entry: calls `always_ok(x)` + `two_consts(y)` + `*ctr` -> for `(10, 5)`: `7 + 2 + 10 = 19`.
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let y = b.param(TY_I64, 1);
            let r1 = b.call(always_ok, &[(TY_I64, x)], Some(TY_I64)).unwrap();
            let r2 = b.call(two_consts, &[(TY_I64, y)], Some(TY_I64)).unwrap();
            let gp = b.slot(TY_PTR);
            b.global_addr(gp, false, ctr_off);
            let cv = b.slot(TY_I64);
            b.load(TY_I64, cv, gp, 0);
            let s1 = b.bin_new(OP_ADD, TY_I64, r1, r2);
            let tot = b.bin_new(OP_ADD, TY_I64, s1, cv);
            b.ret_val(TY_I64, tot);
            b.finish();
        }
        m.entry_func = entry.0;

        let (dead, ro1, ro2, uret, usret, cret) = promote_dead_and_readonly_args(&mut m, false);
        assert_eq!((dead, ro1, ro2, uret, usret, cret), (0, 0, 0, 0, 0, 1));

        // Verify `always_ok` has ZERO `OP_RETI` remaining, while `two_consts` keeps BOTH `OP_RETI`s!
        let a_lo = m.func_first_op.as_slice()[always_ok.0 as usize] as usize;
        for op in &m.ops.as_slice()[a_lo + 1..m.n_ops] {
            if op.code == OP_PROLOGUE {
                break;
            }
            assert_ne!(op.code, OP_RETI, "always_ok OP_RETI must be converted to OP_RET");
        }
        let t_lo = m.func_first_op.as_slice()[two_consts.0 as usize] as usize;
        let mut t_retis = 0usize;
        for op in &m.ops.as_slice()[t_lo + 1..m.n_ops] {
            if op.code == OP_PROLOGUE {
                break;
            }
            if op.code == OP_RETI {
                t_retis += 1;
            }
        }
        assert_eq!(t_retis, 2, "two_consts must remain untouched");

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            assert_eq!(jit.call_i64(sym_hash("_entry"), 10, 5).expect("jit call"), 7 + 2 + 10);
            assert_eq!(jit.call_i64(sym_hash("_entry"), -3, 0).expect("jit call"), 7 + 1 + 0);
        }
    }

    #[test]
    fn wave112_sparse_vec_sroa_promotes_ptr_and_len_skipping_dead_cap_and_eliminates_frameaddr() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        // 1. Callee `vec_first_plus_len(v: &VecLayout { ptr@+0, cap@+8 (DEAD!), len@+16 }) -> i64`:
        //    Reads `ptr` directly at `+0` and `len` via 1-hop `OP_ADDI(v, 16) -> OP_LOAD(p_len, 0)`, then `*ptr + len`.
        let vec_first_plus_len = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, vec_first_plus_len, 0);
            let vp = b.param(TY_PTR, 0);
            let data_ptr = b.slot(TY_PTR);
            b.load(TY_PTR, data_ptr, vp, 0);
            let p_len = b.slot(TY_PTR);
            b.imm(OP_ADDI, TY_I64, p_len, vp, 16);
            let len = b.slot(TY_I64);
            b.load(TY_I64, len, p_len, 0);
            let elem = b.slot(TY_I64);
            b.load(TY_I64, elem, data_ptr, 0);
            let sum = b.bin_new(OP_ADD, TY_I64, elem, len);
            b.ret_val(TY_I64, sum);
            b.finish();
        }
        // 2. Callee `read_sparse_tag(ctx: &Big32 { pad: [i64; 3], tag@+24: i32 }) -> i64`:
        //    Reads ONLY offset `+24` (`TY_I32`), skipping offsets `0..24` completely!
        let read_sparse_tag = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, read_sparse_tag, 0);
            let cp = b.param(TY_PTR, 0);
            let tag32 = b.slot(TY_I32);
            b.load(TY_I32, tag32, cp, 24);
            let tag64 = b.slot(TY_I64);
            b.op(concorde_codegen::opcodes::OP_ZEXT, TY_I64, TY_I32 as u16, tag64, tag32, 0);
            b.ret_val(TY_I64, tag64);
            b.finish();
        }
        // 3. Case B general-pointer forwarder for `vec_first_plus_len`.
        let fwd_vec = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, fwd_vec, 0);
            let vp = b.param(TY_PTR, 0);
            let r = b.call(vec_first_plus_len, &[(TY_PTR, vp)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }
        // 4. Entry constructs:
        //    - `elem_box = x` on stack, `v = { ptr: &elem_box, cap: 9999, len: y }` (24B)
        //    - `big = { 0, 0, 0, tag@+24 = 77 }` (32B)
        //    Calls `vec_first_plus_len(&v)` (Case A -> OP_FRAMEADDR eliminated!), `fwd_vec(&v)` (Case B),
        //    and `read_sparse_tag(&big)` (Case A sparse 1-field -> OP_FRAMEADDR eliminated!).
        //    Expected: `(x + y) + (x + y) + 77 = 2*(x + y) + 77`.
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let y = b.param(TY_I64, 1);

            let elem_box = b.slot(TY_I64);
            b.copy(TY_I64, elem_box, x);
            let elem_ptr = b.slot(TY_PTR);
            b.frame_addr(elem_ptr, elem_box);

            let v = b.slot_bytes(24, 8);
            b.copy(TY_PTR, v, elem_ptr);
            let k_cap = b.konst_new(TY_I64, 9999);
            b.copy(TY_I64, v + 8, k_cap);
            b.copy(TY_I64, v + 16, y);

            let big = b.slot_bytes(32, 8);
            let k77 = b.konst_new(TY_I32, 77);
            b.copy(TY_I32, big + 24, k77);

            let p_v1 = b.slot(TY_PTR);
            b.frame_addr(p_v1, v);
            let r1 = b.call(vec_first_plus_len, &[(TY_PTR, p_v1)], Some(TY_I64)).unwrap();

            let p_v2 = b.slot(TY_PTR);
            b.frame_addr(p_v2, v);
            let r2 = b.call(fwd_vec, &[(TY_PTR, p_v2)], Some(TY_I64)).unwrap();

            let p_big = b.slot(TY_PTR);
            b.frame_addr(p_big, big);
            let r3 = b.call(read_sparse_tag, &[(TY_PTR, p_big)], Some(TY_I64)).unwrap();

            let s12 = b.bin_new(OP_ADD, TY_I64, r1, r2);
            let tot = b.bin_new(OP_ADD, TY_I64, s12, r3);
            b.ret_val(TY_I64, tot);
            b.finish();
        }
        m.entry_func = entry.0;
        m.param_readonly = vec![0; m.n_funcs];
        m.param_readonly[vec_first_plus_len.0 as usize] = 1u16 << 0;
        m.param_readonly[read_sparse_tag.0 as usize] = 1u16 << 0;

        let (dead, ro1, ro2, uret, usret, cret) = promote_dead_and_readonly_args(&mut m, false);
        assert_eq!((dead, ro1, ro2, uret, usret, cret), (0, 1, 1, 0, 0, 0));

        // Verify `read_sparse_tag` has ZERO `OP_LOAD` remaining and `entry` has NO `OP_FRAMEADDR` for `big`!
        let r_lo = m.func_first_op.as_slice()[read_sparse_tag.0 as usize] as usize;
        for op in &m.ops.as_slice()[r_lo + 1..m.n_ops] {
            if op.code == OP_PROLOGUE {
                break;
            }
            assert_ne!(op.code, OP_LOAD, "sparse 1-field callee must have 0 OP_LOAD");
        }
        // Verify `vec_first_plus_len` has ONLY 1 `OP_LOAD` (`*data_ptr`) and 0 `OP_ADDI`!
        let v_lo = m.func_first_op.as_slice()[vec_first_plus_len.0 as usize] as usize;
        let mut v_loads = 0usize;
        for op in &m.ops.as_slice()[v_lo + 1..m.n_ops] {
            if op.code == OP_PROLOGUE {
                break;
            }
            assert_ne!(op.code, OP_ADDI, "1-hop OP_ADDI for sparse len must be eliminated");
            if op.code == OP_LOAD {
                v_loads += 1;
            }
        }
        assert_eq!(v_loads, 1, "only *data_ptr load must remain in vec_first_plus_len");

        // Verify `entry` has ONLY 2 `OP_FRAMEADDR`s remaining (`elem_box` + `p_v2` for `fwd_vec`); both `p_v1` and
        // `p_big` escapes were eliminated!
        let e_lo = m.func_first_op.as_slice()[entry.0 as usize] as usize;
        let mut e_fas = 0usize;
        for op in &m.ops.as_slice()[e_lo + 1..m.n_ops] {
            if op.code == OP_PROLOGUE {
                break;
            }
            if op.code == OP_FRAMEADDR {
                e_fas += 1;
            }
        }
        assert_eq!(e_fas, 2, "single-use OP_FRAMEADDR escapes for p_v1 and p_big must be eliminated");

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            assert_eq!(jit.call_i64(sym_hash("_entry"), 15, 4).expect("jit call"), 2 * (15 + 4) + 77);
            assert_eq!(jit.call_i64(sym_hash("_entry"), 100, 0).expect("jit call"), 2 * 100 + 77);
        }
    }

    #[test]
    fn wave112_conditional_load_on_case_b_dangling_slice_ptr_is_not_speculatively_hoisted() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        // Callee `peek_first(ptr: *const i64 [param_readonly like &[i64]], len: i64) -> i64`:
        // `if len == 0 { return 0; } else { return *ptr; }`
        // Because `*ptr` is NOT executed unconditionally in the entry block, hoisting it into a Case B caller that
        // passes dangling `0x8` with `len == 0` would SEGFAULT! Must NOT promote Case B!
        let peek_first = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, peek_first, 0);
            let ptr = b.param(TY_PTR, 0);
            let len = b.param(TY_I64, 1);
            let b_nonempty = b.new_block();
            b.jmp_nz(len, b_nonempty);
            let z = b.konst_new(TY_I64, 0);
            b.ret_val(TY_I64, z);
            b.place(b_nonempty);
            let v = b.slot(TY_I64);
            b.load(TY_I64, v, ptr, 0);
            b.ret_val(TY_I64, v);
            b.finish();
        }
        // Entry calls `peek_first(0x8 /* NonNull::dangling */, len)` when `x == 0`, or `peek_first(&val, 1)`.
        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let len = b.param(TY_I64, 0);
            let val = b.param(TY_I64, 1);
            let dangling = b.konst_new(TY_PTR, 8);
            let r_empty = b.call(peek_first, &[(TY_PTR, dangling), (TY_I64, len)], Some(TY_I64)).unwrap();
            let sum = b.bin_new(OP_ADD, TY_I64, r_empty, val);
            b.ret_val(TY_I64, sum);
            b.finish();
        }
        m.entry_func = entry.0;
        m.param_readonly = vec![0; m.n_funcs];
        m.param_readonly[peek_first.0 as usize] = 1u16 << 0;

        let (dead, ro1, ro2, uret, usret, cret) = promote_dead_and_readonly_args(&mut m, false);
        assert_eq!((dead, ro1, ro2, uret, usret, cret), (0, 0, 0, 0, 0, 0));

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            // Passing `len = 0` with dangling `0x8` MUST return `0 + 42 = 42` without faulting!
            assert_eq!(jit.call_i64(sym_hash("_entry"), 0, 42).expect("jit call"), 42);
        }
    }

    #[test]
    fn wave113_phase2d_3field_vec_and_2hop_addi_copy_sroa_promotes_and_guards_x86_and_gpr_cap() {
        let ctx = MetalContext::host_only();

        // Helper building a 3-field `&Vec<u64>` callee (`ptr@+0` direct, `cap@+8` via 2-hop `OP_COPY -> OP_ADDI(8) ->
        // OP_LOAD`, `len@+16` via 2-hop `OP_ADDI(8) -> OP_ADDI(8) -> OP_LOAD`), plus BOTH Case A (`OP_FRAMEADDR`) and
        // Case B (`fwd`) callers, plus a 6-GPR callee (must NOT promote 3-field!).
        let build = || {
            let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
            m.record_frame_objs = true;

            // 1. 3-field `&Vec<u64>` callee with 1 param (`<= 5` GPRs): returns `*ptr + cap + len`.
            let vec_all3 = m.declare_func();
            {
                let mut b = FuncBuilder::new(&mut m, vec_all3, 0);
                let vp = b.param(TY_PTR, 0);
                // Field 0 (`+0`): direct `OP_LOAD`.
                let data_ptr = b.slot(TY_PTR);
                b.load(TY_PTR, data_ptr, vp, 0);
                // Field 1 (`+8`): 2-hop `OP_COPY` -> `OP_ADDI(+8)` -> `OP_LOAD(0)`.
                let vp_copy = b.slot(TY_PTR);
                b.copy(TY_PTR, vp_copy, vp);
                let p_cap = b.slot(TY_PTR);
                b.imm(OP_ADDI, TY_I64, p_cap, vp_copy, 8);
                let cap = b.slot(TY_I64);
                b.load(TY_I64, cap, p_cap, 0);
                // Field 2 (`+16`): 2-hop `OP_ADDI(+8)` -> `OP_ADDI(+8)` -> `OP_LOAD(0)`.
                let p_mid = b.slot(TY_PTR);
                b.imm(OP_ADDI, TY_I64, p_mid, vp, 8);
                let p_len = b.slot(TY_PTR);
                b.imm(OP_ADDI, TY_I64, p_len, p_mid, 8);
                let len = b.slot(TY_I64);
                b.load(TY_I64, len, p_len, 0);

                let elem = b.slot(TY_I64);
                b.load(TY_I64, elem, data_ptr, 0);
                let s1 = b.bin_new(OP_ADD, TY_I64, elem, cap);
                let s2 = b.bin_new(OP_ADD, TY_I64, s1, len);
                b.ret_val(TY_I64, s2);
                b.finish();
            }

            // 2. 6-GPR 3-field callee (`used_all.count_ones() == 6 > 5` -> MUST NOT promote ReadOnly3!).
            let busy_6gpr = m.declare_func();
            {
                let mut b = FuncBuilder::new(&mut m, busy_6gpr, 0);
                let vp = b.param(TY_PTR, 0);
                let a1 = b.param(TY_I64, 1);
                let a2 = b.param(TY_I64, 2);
                let a3 = b.param(TY_I64, 3);
                let a4 = b.param(TY_I64, 4);
                let a5 = b.param(TY_I64, 5);
                let f0 = b.slot(TY_I64);
                let f1 = b.slot(TY_I64);
                let f2 = b.slot(TY_I64);
                b.load(TY_I64, f0, vp, 0);
                b.load(TY_I64, f1, vp, 8);
                b.load(TY_I64, f2, vp, 16);
                let t1 = b.bin_new(OP_ADD, TY_I64, f0, f1);
                let t2 = b.bin_new(OP_ADD, TY_I64, t1, f2);
                let t3 = b.bin_new(OP_ADD, TY_I64, a1, a2);
                let t4 = b.bin_new(OP_ADD, TY_I64, a3, a4);
                let t5 = b.bin_new(OP_ADD, TY_I64, t3, t4);
                let t6 = b.bin_new(OP_ADD, TY_I64, t5, a5);
                let tot = b.bin_new(OP_ADD, TY_I64, t2, t6);
                b.ret_val(TY_I64, tot);
                b.finish();
            }

            // 3. Case B general-pointer forwarder for `vec_all3`.
            let fwd3 = m.declare_func();
            {
                let mut b = FuncBuilder::new(&mut m, fwd3, 0);
                let vp = b.param(TY_PTR, 0);
                let r = b.call(vec_all3, &[(TY_PTR, vp)], Some(TY_I64)).unwrap();
                b.ret_val(TY_I64, r);
                b.finish();
            }

            // 4. Entry constructs `elem_box = x`, `v = { ptr: &elem_box, cap: 100, len: y }` (24B),
            //    calls `vec_all3(&v)` (Case A), `fwd3(&v)` (Case B), and `busy_6gpr(&t3, 1,2,3,4,5)`.
            //    Expected: `2*(x + 100 + y) + (1 + 2 + 3 + 1 + 2 + 3 + 4 + 5) = 2*(x + y) + 221`.
            let entry = m.declare_func();
            {
                let mut b = FuncBuilder::new(&mut m, entry, 0);
                let x = b.param(TY_I64, 0);
                let y = b.param(TY_I64, 1);

                let elem_box = b.slot(TY_I64);
                b.copy(TY_I64, elem_box, x);
                let elem_ptr = b.slot(TY_PTR);
                b.frame_addr(elem_ptr, elem_box);

                let v = b.slot_bytes(24, 8);
                b.copy(TY_PTR, v, elem_ptr);
                let k100 = b.konst_new(TY_I64, 100);
                b.copy(TY_I64, v + 8, k100);
                b.copy(TY_I64, v + 16, y);

                let p_v1 = b.slot(TY_PTR);
                b.frame_addr(p_v1, v);
                let r1 = b.call(vec_all3, &[(TY_PTR, p_v1)], Some(TY_I64)).unwrap();

                let p_v2 = b.slot(TY_PTR);
                b.frame_addr(p_v2, v);
                let r2 = b.call(fwd3, &[(TY_PTR, p_v2)], Some(TY_I64)).unwrap();

                let t3 = b.slot_bytes(24, 8);
                let k1 = b.konst_new(TY_I64, 1);
                let k2 = b.konst_new(TY_I64, 2);
                let k3 = b.konst_new(TY_I64, 3);
                let k4 = b.konst_new(TY_I64, 4);
                let k5 = b.konst_new(TY_I64, 5);
                b.copy(TY_I64, t3, k1);
                b.copy(TY_I64, t3 + 8, k2);
                b.copy(TY_I64, t3 + 16, k3);
                let p_t3 = b.slot(TY_PTR);
                b.frame_addr(p_t3, t3);
                let r3 = b
                    .call(
                        busy_6gpr,
                        &[
                            (TY_PTR, p_t3),
                            (TY_I64, k1),
                            (TY_I64, k2),
                            (TY_I64, k3),
                            (TY_I64, k4),
                            (TY_I64, k5),
                        ],
                        Some(TY_I64),
                    )
                    .unwrap();

                let s12 = b.bin_new(OP_ADD, TY_I64, r1, r2);
                let tot = b.bin_new(OP_ADD, TY_I64, s12, r3);
                b.ret_val(TY_I64, tot);
                b.finish();
            }
            m.entry_func = entry.0;
            m.param_readonly = vec![0; m.n_funcs];
            m.param_readonly[vec_all3.0 as usize] = 1u16 << 0;
            m.param_readonly[busy_6gpr.0 as usize] = 1u16 << 0;
            (m, vec_all3, busy_6gpr, entry)
        };

        // 1. x86_64 guard: MUST NOT promote 3-field `ReadOnly3`!
        let (mut m_x86, _, _, _) = build();
        let res_x86 = promote_dead_and_readonly_args(&mut m_x86, true);
        assert_eq!(res_x86, (0, 0, 0, 0, 0, 0), "x86_64 must NOT promote ReadOnly3");

        // 2. ARM64 (`is_x86 = false`): promotes `vec_all3` (3 fields -> 3 GPRs!) and skips `busy_6gpr` (> 5 GPRs)!
        let (mut m_arm, vec_all3, busy_6gpr, entry) = build();
        let res_arm = promote_dead_and_readonly_args(&mut m_arm, false);
        assert_eq!(res_arm, (0, 0, 1, 0, 0, 0), "ARM64 must promote vec_all3 only (skipping 6-GPR busy_6gpr)");

        // Verify `vec_all3` has 3 `OP_PARAM`s, 0 `OP_ADDI`s, and ONLY 1 `OP_LOAD` (`*data_ptr`)!
        let v_lo = m_arm.func_first_op.as_slice()[vec_all3.0 as usize] as usize;
        let (mut n_params, mut n_loads) = (0usize, 0usize);
        for op in &m_arm.ops.as_slice()[v_lo + 1..m_arm.n_ops] {
            if op.code == OP_PROLOGUE {
                break;
            }
            assert_ne!(op.code, OP_ADDI, "2-hop OP_ADDI chains must be NOP'd in vec_all3");
            if op.code == OP_PARAM {
                n_params += 1;
            } else if op.code == OP_LOAD {
                n_loads += 1;
            }
        }
        assert_eq!((n_params, n_loads), (3, 1), "vec_all3 must have 3 GPR OP_PARAMs and only 1 *data_ptr OP_LOAD");
        assert_ne!(m_arm.param_readonly[busy_6gpr.0 as usize], 0, "busy_6gpr must remain unpromoted");

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m_arm.names = vec![Box::default(); m_arm.n_funcs];
            m_arm.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m_arm);
            crate::peephole::optimize_and_prune_reachable(
                &mut m_arm,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m_arm, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            assert_eq!(jit.call_i64(sym_hash("_entry"), 15, 7).expect("jit call"), 2 * (15 + 7) + 221);
            assert_eq!(jit.call_i64(sym_hash("_entry"), 40, 3).expect("jit call"), 2 * (40 + 3) + 221);
        }
    }

    #[test]
    fn wave115_ty_i64_w8_readonly_ref_promo_and_op_args_op_nop_hardening() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, test_caps()).unwrap();
        m.record_frame_objs = true;

        // 1. Real-Rust `ArgAbi::W8` `&Pair` callee receiving `OP_PARAM(TY_I64, 0)` (as `item/mod.rs:387` emits for
        //    thin `&T`!) reading `(off 0: i64, off 8: i64)` -> must promote via Phase 2B into `(r0, r1)`!
        let sum_w8_pair = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, sum_w8_pair, 0);
            let p = b.param(TY_I64, 0);
            let a = b.slot(TY_I64);
            let c = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, a, p, 0);
            b.op(OP_LOAD, TY_I64, 0, c, p, 8);
            let s = b.bin_new(OP_ADD, TY_I64, a, c);
            b.ret_val(TY_I64, s);
            b.finish();
        }

        // 2. Callee with signed narrow `OP_ARGS(TY_I8, 1)` on reg 1 AND `ReadOnly2` on reg 0: Phase 2B MUST skip reg 1
        //    and allocate `r2 = 2` (never colliding with `OP_ARGS` on reg 1!).
        let pair_with_args1 = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, pair_with_args1, 0);
            let p = b.param(TY_PTR, 0);
            let s8 = b.param(TY_I8, 1);
            let a = b.slot(TY_I64);
            let c = b.slot(TY_I64);
            b.op(OP_LOAD, TY_I64, 0, a, p, 0);
            b.op(OP_LOAD, TY_I64, 0, c, p, 8);
            let s64 = b.slot(TY_I64);
            b.op(concorde_codegen::opcodes::OP_ZEXT, TY_I64, TY_I8 as u16, s64, s8, 0);
            let t = b.bin_new(OP_ADD, TY_I64, a, c);
            let out = b.bin_new(OP_ADD, TY_I64, t, s64);
            b.ret_val(TY_I64, out);
            b.finish();
        }

        // 3. Callee whose return value IS live in caller after an intervening `OP_NOP`: Phase 0 MUST NOT strip `OP_RETI`!
        let keep_ret_after_nop = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, keep_ret_after_nop, 0);
            let x = b.param(TY_I64, 0);
            let k7 = b.konst_new(TY_I64, 7);
            let r = b.bin_new(OP_ADD, TY_I64, x, k7);
            b.ret_val(TY_I64, r);
            b.finish();
        }

        // Helper caller for `pair_with_args1` (separate caller so Phase 2B promotes both `sum_w8_pair` &
        // `pair_with_args1` in the same disjoint pass!).
        let call_args1 = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, call_args1, 0);
            let x = b.param(TY_I64, 0);
            let y = b.param(TY_I64, 1);
            let pair = b.slot_bytes(16, 8);
            b.copy(TY_I64, pair, x);
            b.copy(TY_I64, pair + 8, y);
            let k3 = b.konst_new(TY_I8, 3);
            let fa2 = b.slot(TY_PTR);
            b.frame_addr(fa2, pair);
            b.op(OP_ARG, TY_PTR, 0, 0, fa2, 0);
            b.op(OP_ARGS, TY_I8, 1, 0, k3, 0);
            b.op(OP_CALL, TY_I64, 0, 0, pair_with_args1.0, 0);
            let r2 = b.slot(TY_I64);
            b.op(OP_RETVAL, TY_I64, 0, r2, 0, 0);
            b.ret_val(TY_I64, r2);
            b.finish();
        }

        let entry = m.declare_func();
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let y = b.param(TY_I64, 1);

            let pair = b.slot_bytes(16, 8);
            b.copy(TY_I64, pair, x);
            b.copy(TY_I64, pair + 8, y);

            // Case A via 1-hop `OP_COPY(TY_I64)` from `OP_FRAMEADDR` + `OP_ARG(TY_I64)` (exact Rust `ArgAbi::W8` shape).
            let fa = b.slot(TY_PTR);
            b.frame_addr(fa, pair);
            let p_i64 = b.slot(TY_I64);
            b.copy(TY_I64, p_i64, fa);
            let r1 = b.call(sum_w8_pair, &[(TY_I64, p_i64)], Some(TY_I64)).unwrap();

            let r2 = b.call(call_args1, &[(TY_I64, x), (TY_I64, y)], Some(TY_I64)).unwrap();

            // Call `keep_ret_after_nop` with an intervening `OP_NOP` before its live `OP_RETVAL`!
            b.op(OP_ARG, TY_I64, 0, 0, x, 0);
            b.op(OP_CALL, TY_I64, 0, 0, keep_ret_after_nop.0, 0);
            b.op(OP_NOP, TY_I8, 0, 0, 0, 0);
            let r3 = b.slot(TY_I64);
            b.op(OP_RETVAL, TY_I64, 0, r3, 0, 0);

            let s1 = b.bin_new(OP_ADD, TY_I64, r1, r2);
            let tot = b.bin_new(OP_ADD, TY_I64, s1, r3);
            b.ret_val(TY_I64, tot);
            b.finish();
        }
        m.entry_func = entry.0;
        m.param_readonly = vec![0; m.n_funcs];
        m.param_readonly[sum_w8_pair.0 as usize] = 1u16 << 0;
        m.param_readonly[pair_with_args1.0 as usize] = 1u16 << 0;

        let (dead, ro1, ro2, uret, usret, cret) = promote_dead_and_readonly_args(&mut m, false);
        assert_eq!((dead, ro1, ro2, uret, usret, cret), (0, 0, 2, 0, 0, 0));

        // Verify `pair_with_args1` promoted second field into reg 2 (NEVER clobbering `OP_ARGS` reg 1!).
        let p_lo = m.func_first_op.as_slice()[pair_with_args1.0 as usize] as usize;
        let mut param_regs = Vec::new();
        for op in &m.ops.as_slice()[p_lo + 1..m.n_ops] {
            if op.code == OP_PROLOGUE {
                break;
            }
            if op.code == OP_PARAM {
                param_regs.push(op.flags & 7);
            }
        }
        param_regs.sort_unstable();
        assert_eq!(param_regs, vec![0, 1, 2], "r2 must avoid OP_ARGS reg 1 and land in reg 2");

        // Verify `keep_ret_after_nop` kept its `OP_RETI` despite intervening `OP_NOP`.
        let k_lo = m.func_first_op.as_slice()[keep_ret_after_nop.0 as usize] as usize;
        let mut saw_reti = false;
        for op in &m.ops.as_slice()[k_lo + 1..m.n_ops] {
            if op.code == OP_PROLOGUE {
                break;
            }
            if op.code == OP_RETI {
                saw_reti = true;
            }
        }
        assert!(saw_reti, "Phase 0 must scan past OP_NOP and preserve live OP_RETVAL / OP_RETI");

        #[cfg(target_arch = "aarch64")]
        {
            use crate::opt::OptCfg;
            use crate::worklist::opt_mode;
            use concorde_codegen::jit::{JitConfig, JitImage};
            use concorde_codegen::patch::sym_hash;
            m.names = vec![Box::default(); m.n_funcs];
            m.names[entry.0 as usize] = "_entry".into();
            let mut plan = concorde_codegen::strip::Funcs::reachable(&m);
            crate::peephole::optimize_and_prune_reachable(
                &mut m,
                &mut plan,
                false,
                true,
                true,
                false,
                OptCfg::from_mode(opt_mode::O2, false),
            );
            let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() })
                .expect("jit load");
            // r1 = x + y, r2 = x + y + 3, r3 = x + 7 => 3*x + 2*y + 10
            assert_eq!(jit.call_i64(sym_hash("_entry"), 10, 20).expect("jit call"), 80);
            assert_eq!(jit.call_i64(sym_hash("_entry"), 5, 11).expect("jit call"), 47);
        }
    }

    #[test]
    fn wave135_block_start_bits_and_reachability_gated_arg_promo() {
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 8, blocks: 16 }).unwrap();

        // 1. Verify `BlockStartBits::any_in` across single-word, cross-word, and multi-word spans.
        let mut bs = BlockStartBits(vec![0u64; 4]);
        for idx in [0usize, 63, 64, 130, 191] {
            bs.0[idx >> 6] |= 1u64 << (idx & 63);
            assert!(bs.get(idx));
        }
        assert!(!bs.any_in(1, 62));
        assert!(bs.any_in(1, 63));
        assert!(bs.any_in(62, 65));
        assert!(!bs.any_in(65, 129));
        assert!(bs.any_in(65, 130));
        assert!(bs.any_in(1, 190));
        assert!(!bs.any_in(131, 190));
        assert!(bs.any_in(131, 191));
        assert!(!bs.any_in(10, 5));

        // 2. Live callee `helper(x, dead)` + live caller `entry` + UNREACHABLE `dead_taker` taking `OP_FUNCADDR(helper)`.
        let helper = m.declare_func();
        let entry = m.declare_func();
        let dead_taker = m.declare_func();
        m.entry_func = entry.0;
        {
            let mut b = FuncBuilder::new(&mut m, helper, 0);
            let x = b.param(TY_I64, 0);
            let _dead = b.param(TY_I64, 1);
            let k = b.konst_new(TY_I64, 1);
            let r = b.bin_new(OP_ADD, TY_I64, x, k);
            b.ret_val(TY_I64, r);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, entry, 0);
            let x = b.param(TY_I64, 0);
            let y = b.param(TY_I64, 1);
            let r = b.call(helper, &[(TY_I64, x), (TY_I64, y)], Some(TY_I64)).unwrap();
            b.ret_val(TY_I64, r);
            b.finish();
        }
        {
            let mut b = FuncBuilder::new(&mut m, dead_taker, 0);
            let fp = b.slot(TY_PTR);
            b.func_addr(fp, helper);
            b.ret_val(TY_PTR, fp);
            b.finish();
        }

        // With `live_fids = [true, true, false]`, `dead_taker` is ignored so `helper`'s dead param IS eliminated!
        let live_fids = [true, true, false];
        let (dead_stripped, ..) = promote_dead_and_readonly_args_live(&mut m, false, Some(&live_fids));
        assert_eq!(dead_stripped, 1, "reachability-gated arg_promo must ignore dead OP_FUNCADDR and strip dead param");
    }
}
