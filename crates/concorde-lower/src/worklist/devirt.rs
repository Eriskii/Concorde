//! Closed-world whole-program vtable devirtualization:
//! - 1-impl (`TargetSet::One(f0)`): zero-cost in-place rewrite `OP_CALLIND -> OP_CALL(f0)` (preserving `lpad`) and
//!   `OP_TAILCALLIND -> OP_TAILCALL(f0)`.
//! - 2-impl (`TargetSet::Two(f0, f1)`) and 3-impl (`TargetSet::Three(f0, f1, f2)`): exact closed-world polymorphic
//!   guarded dispatch (`if fp == func_addr(f0) { call(f0) } else { call(f1) }` with ZERO indirect fallback!), rewritten
//!   at the tail of `ModuleBuf::ops` so no other function's op indices shift and `strip::Funcs::reachable` automatically
//!   strips the orphaned pre-rewrite copy.

use concorde_codegen::ir::{FN_HINT_INLINE_NEVER, ModuleBuf, Op, RelocTarget, op_bound};
use concorde_codegen::opcodes::{
    OP_ARG, OP_ARGF, OP_ARGS, OP_ARGSTK, OP_BR, OP_CALL, OP_CALLIND, OP_FUNCADDR, OP_JMP_EQ, OP_PARAM, OP_PARAMF,
    OP_PARAMSTK, OP_PROLOGUE, OP_RET, OP_RETI, OP_RETVAL, OP_RETVALF, OP_TAILCALL, OP_TAILCALLIND, TY_I8, TY_I64,
    TY_I128, TY_PTR,
};
use concorde_cpu::{FxMap, FxSet};

/// Maximum `OP_PROLOGUE.a` frame size we will bump by `+16` bytes for `tmp_fn` (stays strictly below
/// `PROBE_MIN = 16 KiB` so the prologue never needs stack-probe promotion, and well inside `reach(TY_I64) = 32 KiB`).
const POLY_MAX_ORIG_FRAME: u32 = 16384 - 16;

#[derive(Clone, Copy)]
pub(super) struct CalleeAbiSig {
    pub(super) param_regs: u8,
    pub(super) param_fregs: u8,
    pub(super) stk_count: u16,
    pub(super) stk_max_off: u32,
    pub(super) ret_regs: Option<u8>,
    pub(super) ret_fregs: Option<u8>,
    pub(super) ret_consistent: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetSet {
    One(u32),
    Two(u32, u32),
    Three(u32, u32, u32),
    Four(u32, u32, u32, u32),
    Ambiguous,
}

impl TargetSet {
    #[inline]
    fn insert(self, fid: u32) -> Self {
        if fid == u32::MAX {
            return TargetSet::Ambiguous;
        }
        match self {
            TargetSet::One(a) if a == fid => self,
            TargetSet::One(a) => {
                if fid < a { TargetSet::Two(fid, a) } else { TargetSet::Two(a, fid) }
            }
            TargetSet::Two(a, b) if a == fid || b == fid => self,
            TargetSet::Two(a, b) => {
                let mut arr = [a, b, fid];
                arr.sort_unstable();
                TargetSet::Three(arr[0], arr[1], arr[2])
            }
            TargetSet::Three(a, b, c) if a == fid || b == fid || c == fid => self,
            TargetSet::Three(a, b, c) => {
                let mut arr = [a, b, c, fid];
                arr.sort_unstable();
                TargetSet::Four(arr[0], arr[1], arr[2], arr[3])
            }
            TargetSet::Four(a, b, c, d) if a == fid || b == fid || c == fid || d == fid => self,
            TargetSet::Four(..) | TargetSet::Ambiguous => TargetSet::Ambiguous,
        }
    }
}

pub(super) fn inspect_callee_sig(ops: &[Op], f_lo: usize, n_ops: usize) -> Option<CalleeAbiSig> {
    if f_lo >= n_ops || ops[f_lo].code != OP_PROLOGUE {
        return None;
    }
    let mut param_regs = 0u8;
    let mut param_fregs = 0u8;
    let mut stk_count = 0u16;
    let mut stk_max_off = 0u32;
    let mut ret_regs: Option<u8> = None;
    let mut ret_fregs: Option<u8> = None;
    let mut ret_consistent = true;
    let mut i = f_lo + 1;
    while i < n_ops && ops[i].code != OP_PROLOGUE {
        let op = ops[i];
        match op.code {
            OP_PARAM => {
                let reg = op.flags & 7;
                param_regs |= 1u8 << reg;
                if op.ty == TY_I128 && reg + 1 < 8 {
                    param_regs |= 1u8 << (reg + 1);
                }
            }
            OP_PARAMF => {
                let reg = op.flags & 7;
                param_fregs |= 1u8 << reg;
            }
            OP_PARAMSTK => {
                let off = op.a.checked_sub(16)?;
                stk_count = stk_count.saturating_add(1);
                stk_max_off = stk_max_off.max(off);
                if op.ty == TY_I128 {
                    stk_count = stk_count.saturating_add(1);
                    stk_max_off = stk_max_off.max(off.saturating_add(8));
                }
            }
            OP_RETI => {
                let rmask = if op.ty == TY_I128 { 0b0011 } else { 0b0001 };
                let mut fmask = 0u8;
                let mut j = i;
                while j > f_lo && ops[j - 1].code == OP_ARGF {
                    j -= 1;
                    let reg = ops[j].flags & 7;
                    if reg < 4 {
                        fmask |= 1u8 << reg;
                    } else {
                        ret_consistent = false;
                    }
                }
                match (ret_regs, ret_fregs) {
                    (None, None) => {
                        ret_regs = Some(rmask);
                        ret_fregs = Some(fmask);
                    }
                    (Some(pr), Some(pf)) if pr == rmask && pf == fmask => {}
                    _ => ret_consistent = false,
                }
            }
            OP_RET => {
                let mut rmask = 0u8;
                let mut fmask = 0u8;
                let mut j = i;
                while j > f_lo && matches!(ops[j - 1].code, OP_ARG | OP_ARGF) {
                    j -= 1;
                    let ao = ops[j];
                    let reg = ao.flags & 7;
                    if ao.code == OP_ARG {
                        if reg < 8 {
                            rmask |= 1u8 << reg;
                            if ao.ty == TY_I128 && reg + 1 < 8 {
                                rmask |= 1u8 << (reg + 1);
                            }
                        } else {
                            ret_consistent = false;
                        }
                    } else if reg < 4 {
                        fmask |= 1u8 << reg;
                    } else {
                        ret_consistent = false;
                    }
                }
                match (ret_regs, ret_fregs) {
                    (None, None) => {
                        ret_regs = Some(rmask);
                        ret_fregs = Some(fmask);
                    }
                    (Some(pr), Some(pf)) if pr == rmask && pf == fmask => {}
                    _ => ret_consistent = false,
                }
            }
            _ => {}
        }
        i += 1;
    }
    Some(CalleeAbiSig { param_regs, param_fregs, stk_count, stk_max_off, ret_regs, ret_fregs, ret_consistent })
}

#[derive(Clone, Copy)]
struct CallSiteSig {
    arg_lo: usize,
    ci: usize,
    ret_hi: usize,
    call_regs: u8,
    call_fregs: u8,
    call_stk_count: u16,
    call_stk_max_off: u32,
    call_ret_regs: u8,
    call_ret_fregs: u8,
    has_sarg: bool,
    is_tail: bool,
}

fn inspect_call_site(ops: &[Op], ci: usize, n_ops: usize) -> Option<CallSiteSig> {
    if ci >= n_ops {
        return None;
    }
    let op = ops[ci];
    if !matches!(op.code, OP_CALLIND | OP_TAILCALLIND) || op.ty != TY_I64 || op.d != 0 || op.flags != 0 {
        return None;
    }
    let mut call_regs = 0u8;
    let mut call_fregs = 0u8;
    let mut call_stk_count = 0u16;
    let mut call_stk_max_off = 0u32;
    let mut has_sarg = false;
    let mut j = ci;
    while j > 0 && matches!(ops[j - 1].code, OP_ARG | OP_ARGSTK | OP_ARGF | OP_ARGS) {
        j -= 1;
        let ao = ops[j];
        if ao.code == OP_ARG {
            let reg = ao.flags & 7;
            call_regs |= 1u8 << reg;
            if ao.ty == TY_I128 && reg + 1 < 8 {
                call_regs |= 1u8 << (reg + 1);
            }
        } else if ao.code == OP_ARGF {
            let reg = ao.flags & 7;
            call_fregs |= 1u8 << reg;
        } else if ao.code == OP_ARGSTK {
            call_stk_count = call_stk_count.saturating_add(1);
            call_stk_max_off = call_stk_max_off.max(ao.b);
            if ao.ty == TY_I128 {
                call_stk_count = call_stk_count.saturating_add(1);
                call_stk_max_off = call_stk_max_off.max(ao.b.saturating_add(8));
            }
        } else {
            has_sarg = true;
        }
    }
    let is_tail = op.code == OP_TAILCALLIND;
    let mut call_ret_regs = 0u8;
    let mut call_ret_fregs = 0u8;
    let mut k = ci + 1;
    if !is_tail {
        while k < n_ops && matches!(ops[k].code, OP_RETVAL | OP_RETVALF) {
            let ro = ops[k];
            let reg = ro.flags & 7;
            if ro.code == OP_RETVALF {
                if reg >= 4 {
                    return None;
                }
                call_ret_fregs |= 1u8 << reg;
                k += 1;
                continue;
            }
            if reg >= 8 {
                return None;
            }
            call_ret_regs |= 1u8 << reg;
            if ro.ty == TY_I128 && reg + 1 < 8 {
                call_ret_regs |= 1u8 << (reg + 1);
            }
            k += 1;
        }
    }
    Some(CallSiteSig {
        arg_lo: j,
        ci,
        ret_hi: k,
        call_regs,
        call_fregs,
        call_stk_count,
        call_stk_max_off,
        call_ret_regs,
        call_ret_fregs,
        has_sarg,
        is_tail,
    })
}

#[inline]
fn sig_matches(site: &CallSiteSig, sig: &CalleeAbiSig) -> bool {
    if site.call_regs != sig.param_regs
        || site.call_fregs != sig.param_fregs
        || site.call_stk_count != sig.stk_count
        || site.call_stk_max_off != sig.stk_max_off
    {
        return false;
    }
    if !site.is_tail {
        if !sig.ret_consistent {
            return false;
        }
        if let Some(callee_ret) = sig.ret_regs
            && callee_ret != site.call_ret_regs
        {
            return false;
        }
        if let Some(callee_fret) = sig.ret_fregs
            && callee_fret != site.call_ret_fregs
        {
            return false;
        }
    }
    true
}

#[derive(Clone, Copy)]
struct PolySite {
    arg_lo: usize,
    ci: usize,
    ret_hi: usize,
    is_tail: bool,
    n_targets: u8,
    targets: [u32; 4],
}

/// Whole-program closed-world vtable devirtualization (1-impl direct + optional 2-impl & 3-impl exact guarded
/// polymorphic dispatch when `allow_poly` is true).
/// Returns total virtual call sites rewritten (`1-impl + 2-impl + 3-impl`).
#[cfg(test)]
pub(crate) fn devirt_vtable_calls(
    m: &mut ModuleBuf,
    ceval_blocked: impl Fn(u32) -> bool,
    ceval_sigs: &FxSet<(u32, u64)>,
    allow_poly: bool,
) -> usize {
    devirt_vtable_calls_live(m, ceval_blocked, ceval_sigs, allow_poly, None)
}

/// Reachability-gated vtable devirtualization: when `live_starts` (`(plan.starts, plan.live)`) is provided,
/// skips virtual call sites inside unreachable functions and reuses the live start table for polymorphic expansion.
pub(crate) fn devirt_vtable_calls_live(
    m: &mut ModuleBuf,
    ceval_blocked: impl Fn(u32) -> bool,
    ceval_sigs: &FxSet<(u32, u64)>,
    allow_poly: bool,
    live_starts: Option<(&[u32], &[bool])>,
) -> usize {
    if m.virt_call_sites.is_empty() || m.vtable_method_sigs.is_empty() || m.relocs.is_empty() {
        m.vtable_method_sigs.clear();
        m.virt_call_sites.clear();
        return 0;
    }
    let reloc_sorted_buf;
    let relocs: &[concorde_codegen::ir::Reloc] = if m.relocs.is_sorted_by_key(|r| r.at) {
        &m.relocs
    } else {
        let mut copy = m.relocs.clone();
        copy.sort_unstable_by_key(|r| r.at);
        reloc_sorted_buf = copy;
        &reloc_sorted_buf
    };

    let mut poisoned_methods: FxSet<u32> = FxSet::default();
    let mut key_targets: FxMap<(u32, u64), TargetSet> = FxMap::default();
    let vt_sigs = std::mem::take(&mut m.vtable_method_sigs);
    for &(at, meth, sig_hash) in &vt_sigs {
        if sig_hash == 0 || ceval_blocked(meth) {
            poisoned_methods.insert(meth);
            continue;
        }
        if ceval_sigs.contains(&(meth, sig_hash)) {
            key_targets.insert((meth, sig_hash), TargetSet::Ambiguous);
            continue;
        }
        let target = if at == u32::MAX {
            u32::MAX
        } else {
            match relocs.binary_search_by_key(&at, |r| r.at) {
                Ok(i) => {
                    let r = relocs[i];
                    let dup = (i > 0 && relocs[i - 1].at == at) || (i + 1 < relocs.len() && relocs[i + 1].at == at);
                    match r.target {
                        RelocTarget::Func(fid) if !dup && r.addend == 0 && (fid.0 as usize) < m.n_funcs => fid.0,
                        _ => u32::MAX,
                    }
                }
                Err(_) => u32::MAX,
            }
        };
        key_targets
            .entry((meth, sig_hash))
            .and_modify(|cur| *cur = cur.insert(target))
            .or_insert(if target == u32::MAX { TargetSet::Ambiguous } else { TargetSet::One(target) });
    }
    key_targets.retain(|&(meth, _), v| !matches!(*v, TargetSet::Ambiguous) && !poisoned_methods.contains(&meth));
    if key_targets.is_empty() {
        m.virt_call_sites.clear();
        return 0;
    }

    let n_ops = m.n_ops;
    let n_funcs = m.n_funcs;
    let sites = std::mem::take(&mut m.virt_call_sites);
    let zero_ffo_count = m.func_first_op.as_slice()[..n_funcs].iter().filter(|&&o| o == 0).count();
    let mut callee_sigs: FxMap<u32, Option<CalleeAbiSig>> = FxMap::default();
    let mut rewritten_1 = 0usize;
    let mut forget_ops: Vec<u32> = Vec::new();
    let mut poly_candidates: Vec<PolySite> = Vec::new();

    {
        let ffo = &m.func_first_op.as_slice()[..n_funcs];
        let fn_hints = &m.fn_hints;
        let ops = &mut m.ops.as_mut_slice()[..n_ops];
        let all_inline_never = |fids: &[u32]| {
            fids.iter().all(|&f| (fn_hints.get(f as usize).copied().unwrap_or(0) & FN_HINT_INLINE_NEVER) != 0)
        };

        let mut get_sig = |fid: u32, ops_ro: &[Op]| -> Option<CalleeAbiSig> {
            *callee_sigs.entry(fid).or_insert_with(|| {
                let f_lo = ffo[fid as usize] as usize;
                if f_lo == 0 && zero_ffo_count != 1 {
                    return None;
                }
                inspect_callee_sig(ops_ro, f_lo, n_ops)
            })
        };

        for &(idx, meth, sig_hash) in &sites {
            if sig_hash == 0 {
                continue;
            }
            if let Some((starts, live)) = live_starts {
                let k = starts.partition_point(|&st| st <= idx);
                if k == 0 || !live[k - 1] {
                    continue;
                }
            }
            let Some(&tset) = key_targets.get(&(meth, sig_hash)) else {
                continue;
            };
            let Some(site) = inspect_call_site(ops, idx as usize, n_ops) else {
                continue;
            };
            match tset {
                TargetSet::One(f0) => {
                    let Some(sig) = get_sig(f0, ops) else {
                        continue;
                    };
                    if !sig_matches(&site, &sig) {
                        continue;
                    }
                    if site.is_tail {
                        ops[site.ci].code = OP_TAILCALL;
                        ops[site.ci].a = f0;
                    } else {
                        ops[site.ci].code = OP_CALL;
                        ops[site.ci].a = f0;
                    }
                    rewritten_1 += 1;
                    forget_ops.push(idx);
                }
                TargetSet::Two(f0, f1) if allow_poly && !site.has_sarg && !all_inline_never(&[f0, f1]) => {
                    let n_arg_ops = site.ci - site.arg_lo;
                    if n_arg_ops > 8 || site.call_stk_count > 2 {
                        continue;
                    }
                    let (Some(s0), Some(s1)) = (get_sig(f0, ops), get_sig(f1, ops)) else {
                        continue;
                    };
                    if !sig_matches(&site, &s0) || !sig_matches(&site, &s1) {
                        continue;
                    }
                    poly_candidates.push(PolySite {
                        arg_lo: site.arg_lo,
                        ci: site.ci,
                        ret_hi: site.ret_hi,
                        is_tail: site.is_tail,
                        n_targets: 2,
                        targets: [f0, f1, 0, 0],
                    });
                }
                TargetSet::Three(f0, f1, f2) if allow_poly && !site.has_sarg && !all_inline_never(&[f0, f1, f2]) => {
                    let n_arg_ops = site.ci - site.arg_lo;
                    if n_arg_ops > 8 || site.call_stk_count > 2 {
                        continue;
                    }
                    let (Some(s0), Some(s1), Some(s2)) = (get_sig(f0, ops), get_sig(f1, ops), get_sig(f2, ops)) else {
                        continue;
                    };
                    if !sig_matches(&site, &s0) || !sig_matches(&site, &s1) || !sig_matches(&site, &s2) {
                        continue;
                    }
                    poly_candidates.push(PolySite {
                        arg_lo: site.arg_lo,
                        ci: site.ci,
                        ret_hi: site.ret_hi,
                        is_tail: site.is_tail,
                        n_targets: 3,
                        targets: [f0, f1, f2, 0],
                    });
                }
                TargetSet::Four(f0, f1, f2, f3)
                    if allow_poly && !site.has_sarg && !all_inline_never(&[f0, f1, f2, f3]) =>
                {
                    let n_arg_ops = site.ci - site.arg_lo;
                    if n_arg_ops > 8 || site.call_stk_count > 2 {
                        continue;
                    }
                    let (Some(s0), Some(s1), Some(s2), Some(s3)) =
                        (get_sig(f0, ops), get_sig(f1, ops), get_sig(f2, ops), get_sig(f3, ops))
                    else {
                        continue;
                    };
                    if !sig_matches(&site, &s0)
                        || !sig_matches(&site, &s1)
                        || !sig_matches(&site, &s2)
                        || !sig_matches(&site, &s3)
                    {
                        continue;
                    }
                    poly_candidates.push(PolySite {
                        arg_lo: site.arg_lo,
                        ci: site.ci,
                        ret_hi: site.ret_hi,
                        is_tail: site.is_tail,
                        n_targets: 4,
                        targets: [f0, f1, f2, f3],
                    });
                }
                _ => {}
            }
        }
    }

    if let Some(ms) = m.measured.as_mut() {
        for idx in forget_ops {
            if idx >= ms.lo && idx < ms.hi {
                let k = ms.funcs.partition_point(|f| f.first <= idx);
                if k > 0 {
                    ms.funcs[k - 1].words = u32::MAX;
                }
            }
        }
    }

    let (rewritten_2, rewritten_3, rewritten_4) = if !poly_candidates.is_empty() {
        expand_polymorphic_devirt(m, poly_candidates, live_starts)
    } else {
        (0, 0, 0)
    };

    if std::env::var_os("CONCORDE_DEVIRT_STATS").is_some() {
        let n1 = key_targets.values().filter(|v| matches!(v, TargetSet::One(_))).count();
        let n2 = key_targets.values().filter(|v| matches!(v, TargetSet::Two(..))).count();
        let n3 = key_targets.values().filter(|v| matches!(v, TargetSet::Three(..))).count();
        let n4 = key_targets.values().filter(|v| matches!(v, TargetSet::Four(..))).count();
        eprintln!(
            "[devirt] rewrote {}/{} virtual calls (1-impl: {rewritten_1} [{n1}], 2-impl: {rewritten_2} [{n2}], 3-impl: {rewritten_3} [{n3}], 4-impl: {rewritten_4} [{n4}], whole-poisoned: {}, ceval-sigs: {})",
            rewritten_1 + rewritten_2 + rewritten_3 + rewritten_4,
            sites.len(),
            poisoned_methods.len(),
            ceval_sigs.len(),
        );
    }
    rewritten_1 + rewritten_2 + rewritten_3 + rewritten_4
}

/// Expands validated 2-impl, 3-impl, and 4-impl polymorphic virtual call sites by rewriting each enclosing caller
/// function at the tail of `m.ops[m.n_ops..]`, redirecting `m.func_first_op` and remapping all blocks owned by that
/// function.
fn expand_polymorphic_devirt(
    m: &mut ModuleBuf,
    mut poly_sites: Vec<PolySite>,
    live_starts: Option<(&[u32], &[bool])>,
) -> (usize, usize, usize) {
    let orig_n_ops = m.n_ops;
    let orig_n_blocks = m.n_blocks;
    let n_funcs = m.n_funcs;
    let ops_cap = m.ops.as_slice().len();
    let blks_cap = m.block_first_op.as_slice().len();

    // Build sorted list of real function start op indices (reusing `live_starts` directly when available).
    let mut fn_starts: Vec<u32> = Vec::new();
    if let Some((starts, live)) = live_starts {
        let ops = &m.ops.as_slice()[..orig_n_ops];
        for (&o, &is_live) in starts.iter().zip(live) {
            if is_live && (o as usize) < orig_n_ops && ops[o as usize].code == OP_PROLOGUE {
                fn_starts.push(o);
            }
        }
    } else {
        let zero_ffo_count = m.func_first_op.as_slice()[..n_funcs].iter().filter(|&&o| o == 0).count();
        let ffo = &m.func_first_op.as_slice()[..n_funcs];
        let ops = &m.ops.as_slice()[..orig_n_ops];
        for &o in ffo {
            if (o > 0 || zero_ffo_count == 1) && (o as usize) < orig_n_ops && ops[o as usize].code == OP_PROLOGUE {
                fn_starts.push(o);
            }
        }
        fn_starts.sort_unstable();
        fn_starts.dedup();
    }
    if fn_starts.is_empty() {
        return (0, 0, 0);
    }

    // Group `poly_sites` by enclosing `f_lo` and sort by `ci`.
    poly_sites.sort_unstable_by_key(|s| s.ci);
    let mut by_fn: FxMap<u32, Vec<PolySite>> = FxMap::default();
    for s in poly_sites {
        let k = fn_starts.partition_point(|&st| st <= s.ci as u32);
        if k == 0 {
            continue;
        }
        let f_lo = fn_starts[k - 1];
        if s.arg_lo <= f_lo as usize {
            continue;
        }
        by_fn.entry(f_lo).or_default().push(s);
    }

    // Resolve `(f_lo, f_hi, sites)` for eligible callers (frame <= POLY_MAX_ORIG_FRAME, near prologue).
    struct FnRewrite {
        f_lo: u32,
        f_hi: u32,
        old_frame: u32,
        old_d: u32,
        sites: Vec<PolySite>,
    }
    let mut rewrites: Vec<FnRewrite> = Vec::with_capacity(by_fn.len());
    {
        let ops = &m.ops.as_slice()[..orig_n_ops];
        for (f_lo, mut f_sites) in by_fn {
            let p_op = ops[f_lo as usize];
            if p_op.code != OP_PROLOGUE || p_op.flags != 0 || p_op.a > POLY_MAX_ORIG_FRAME || p_op.a % 8 != 0 {
                continue;
            }
            let mut f_hi = f_lo as usize + 1;
            while f_hi < orig_n_ops && ops[f_hi].code != OP_PROLOGUE {
                f_hi += 1;
            }
            // Drop any overlapping or out-of-range sites defensively (non-tail sites need at least 1 op at `ret_hi`).
            f_sites.retain(|s| {
                s.arg_lo > f_lo as usize
                    && if s.is_tail { s.ret_hi <= f_hi } else { s.ret_hi < f_hi }
                    && ops[s.ci].a + 8 <= crate::place::reach(TY_I64)
            });
            let mut clean: Vec<PolySite> = Vec::with_capacity(f_sites.len());
            for s in f_sites {
                if clean.last().is_none_or(|prev| prev.ret_hi <= s.arg_lo) {
                    clean.push(s);
                }
            }
            if !clean.is_empty() {
                rewrites.push(FnRewrite {
                    f_lo,
                    f_hi: f_hi as u32,
                    old_frame: p_op.a,
                    old_d: p_op.d,
                    sites: clean,
                });
            }
        }
    }
    if rewrites.is_empty() {
        return (0, 0, 0);
    }
    rewrites.sort_unstable_by_key(|r| r.f_lo);

    // Bucket all existing blocks strictly inside `(f_lo..f_hi)` in one O(n_blocks * log(n_rewrites)) pass.
    let mut fn_blocks: Vec<Vec<(u32, u32)>> = vec![Vec::new(); rewrites.len()];
    {
        let bfo = &m.block_first_op.as_slice()[..orig_n_blocks];
        for (blk, &op_idx) in bfo.iter().enumerate() {
            if op_idx == 0 || op_idx as usize >= orig_n_ops {
                continue;
            }
            let k = rewrites.partition_point(|r| r.f_lo < op_idx);
            if k > 0 {
                let r = &rewrites[k - 1];
                if op_idx > r.f_lo && op_idx < r.f_hi {
                    fn_blocks[k - 1].push((op_idx, blk as u32));
                }
            }
        }
    }

    // Map `f_lo -> Vec<fid>` for updating `m.func_first_op` and `m.func_frame_objs`.
    let mut fids_at: FxMap<u32, Vec<u32>> = FxMap::default();
    {
        let ffo = &m.func_first_op.as_slice()[..n_funcs];
        for (fid, &o) in ffo.iter().enumerate() {
            if rewrites.binary_search_by_key(&o, |r| r.f_lo).is_ok() {
                fids_at.entry(o).or_default().push(fid as u32);
            }
        }
    }

    let mut rewritten_2 = 0usize;
    let mut rewritten_3 = 0usize;
    let mut rewritten_4 = 0usize;
    let mut buf: Vec<Op> = Vec::new();
    let mut old_to_new: Vec<u32> = Vec::new();

    for (ri, rw) in rewrites.into_iter().enumerate() {
        let f_lo = rw.f_lo as usize;
        let f_hi = rw.f_hi as usize;
        let blks = &fn_blocks[ri];

        // Reject any site that has an existing block starting strictly inside `(arg_lo..ret_hi)`.
        let valid_sites: Vec<PolySite> = rw
            .sites
            .into_iter()
            .filter(|s| {
                !blks.iter().any(|&(bop, _)| (bop as usize) > s.arg_lo && (bop as usize) < s.ret_hi)
            })
            .collect();
        if valid_sites.is_empty() {
            continue;
        }

        // Compute exact op & block budget before mutating `m`.
        let mut extra_ops = 0usize;
        let mut extra_blks = 0usize;
        for s in &valid_sites {
            let n = s.n_targets as usize;
            let n_arg = s.ci - s.arg_lo;
            let n_ret = s.ret_hi - (s.ci + 1);
            // Dispatch header: `(n - 1) * (FUNCADDR + JMP_EQ) + BR` = `2 * n - 1` ops.
            // Each arm: `n_arg + 1 (CALL/TAILCALL) + n_ret + (!is_tail as usize) (BR join)`.
            let arm_ops = n_arg + 1 + n_ret + usize::from(!s.is_tail);
            let total_site = (2 * n - 1) + n * arm_ops;
            extra_ops += total_site.saturating_sub(s.ret_hi - s.arg_lo);
            extra_blks += n + usize::from(!s.is_tail);
        }
        let needed_ops = (f_hi - f_lo) + extra_ops;
        if m.n_ops + needed_ops > ops_cap || m.n_blocks + extra_blks > blks_cap {
            continue;
        }

        let new_f_lo = m.n_ops as u32;
        let tmp_fn = rw.old_frame;
        let new_frame = rw.old_frame + 16;
        let new_d = if rw.old_d != 0 { 1 } else { 0 };

        buf.clear();
        buf.reserve(needed_ops);
        old_to_new.clear();
        old_to_new.resize(f_hi - f_lo, u32::MAX);

        let mut new_blk_starts: Vec<(u32, u32)> = Vec::with_capacity(extra_blks);
        let mut next_blk = m.n_blocks as u32;

        {
            let src = &m.ops.as_slice()[f_lo..f_hi];
            let mut si = 0usize;
            let mut i = f_lo;
            while i < f_hi {
                if i == f_lo {
                    old_to_new[0] = new_f_lo;
                    buf.push(Op {
                        code: OP_PROLOGUE,
                        ty: src[0].ty,
                        flags: 0,
                        d: new_d,
                        a: new_frame,
                        b: src[0].b,
                    });
                    i += 1;
                    continue;
                }
                if si < valid_sites.len() && i == valid_sites[si].arg_lo {
                    let s = valid_sites[si];
                    si += 1;
                    let call_op = src[s.ci - f_lo];
                    let fp = call_op.a;
                    let lpad = call_op.b;
                    let n = s.n_targets as usize;

                    // Any existing block pointing at `arg_lo` lands at the start of the guarded dispatch.
                    old_to_new[s.arg_lo - f_lo] = new_f_lo + buf.len() as u32;

                    let mut arm_blks = [0u32; 4];
                    for ab in &mut arm_blks[..n] {
                        *ab = next_blk;
                        next_blk += 1;
                    }
                    let (join_blk, join_is_new) = if !s.is_tail {
                        if let Some(&(_, existing)) = blks.iter().find(|&&(bop, _)| bop as usize == s.ret_hi) {
                            (existing, false)
                        } else {
                            let jb = next_blk;
                            next_blk += 1;
                            (jb, true)
                        }
                    } else {
                        (0, false)
                    };

                    // Dispatch checks: `if fp == func_addr(f_k) goto arm_k`, last arm by direct `OP_BR`.
                    for k in 0..(n - 1) {
                        buf.push(Op { code: OP_FUNCADDR, ty: TY_PTR, flags: 0, d: tmp_fn, a: s.targets[k], b: 0 });
                        buf.push(Op { code: OP_JMP_EQ, ty: TY_I64, flags: 0, d: arm_blks[k], a: fp, b: tmp_fn });
                    }
                    buf.push(Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: arm_blks[n - 1], b: 0 });

                    // Emit each direct-call arm.
                    for k in 0..n {
                        new_blk_starts.push((arm_blks[k], new_f_lo + buf.len() as u32));
                        buf.extend_from_slice(&src[(s.arg_lo - f_lo)..(s.ci - f_lo)]);
                        if s.is_tail {
                            buf.push(Op { code: OP_TAILCALL, ty: TY_I64, flags: 0, d: 0, a: s.targets[k], b: 0 });
                        } else {
                            buf.push(Op { code: OP_CALL, ty: TY_I64, flags: 0, d: 0, a: s.targets[k], b: lpad });
                            buf.extend_from_slice(&src[(s.ci + 1 - f_lo)..(s.ret_hi - f_lo)]);
                            buf.push(Op { code: OP_BR, ty: TY_I8, flags: 0, d: 0, a: join_blk, b: 0 });
                        }
                    }

                    if join_is_new {
                        new_blk_starts.push((join_blk, new_f_lo + buf.len() as u32));
                    }
                    match n {
                        2 => rewritten_2 += 1,
                        3 => rewritten_3 += 1,
                        _ => rewritten_4 += 1,
                    }
                    i = s.ret_hi;
                } else {
                    old_to_new[i - f_lo] = new_f_lo + buf.len() as u32;
                    buf.push(src[i - f_lo]);
                    i += 1;
                }
            }
        }

        // Commit rewritten ops, new blocks, remapped blocks, `func_first_op`, `func_frame_objs`, and `bound_words`.
        let added_ops = buf.len();
        debug_assert!(m.n_ops + added_ops <= ops_cap);
        let dst = &mut m.ops.as_mut_slice()[m.n_ops..m.n_ops + added_ops];
        dst.copy_from_slice(&buf);
        m.bound_words += buf.iter().map(|op| op_bound(op) as u64).sum::<u64>();
        m.n_ops += added_ops;
        m.n_blocks = next_blk as usize;

        {
            let bfo = m.block_first_op.as_mut_slice();
            for &(blk, start) in &new_blk_starts {
                bfo[blk as usize] = start;
            }
            for &(old_op, blk) in blks {
                let mapped = old_to_new[(old_op as usize) - f_lo];
                debug_assert_ne!(mapped, u32::MAX, "block start inside rewritten polymorphic site");
                bfo[blk as usize] = mapped;
            }
        }

        if let Some(fids) = fids_at.get(&rw.f_lo) {
            for &fid in fids {
                m.func_first_op.as_mut_slice()[fid as usize] = new_f_lo;
                if let Some(&(st, ln, orig_fr)) = m.func_frame_objs.get(fid as usize)
                    && ln > 0
                    && orig_fr == rw.old_frame
                {
                    let new_st = m.frame_objs.len() as u32;
                    m.frame_objs.extend_from_within(st as usize..(st + ln) as usize);
                    m.frame_objs.push((tmp_fn, 8));
                    m.func_frame_objs[fid as usize] = (new_st, ln + 1, new_frame);
                }
            }
        }
    }

    (rewritten_2, rewritten_3, rewritten_4)
}

#[cfg(test)]
mod tests {
    use super::devirt_vtable_calls;
    use concorde_codegen::builder::FuncBuilder;
    use concorde_codegen::ir::{Caps, Measured, MeasuredFn, ModuleBuf, RelocTarget};
    use concorde_codegen::opcodes::{
        OP_ADD, OP_CALL, OP_CALLIND, OP_MUL, OP_SUB, OP_TAILCALL, OP_TAILCALLIND, TY_I64, TY_PTR,
    };
    use concorde_gpu::MetalContext;

    fn test_mod() -> ModuleBuf {
        let ctx = MetalContext::host_only();
        let caps = Caps { ops: 1024, funcs: 16, blocks: 128 };
        ModuleBuf::new(&ctx, caps).expect("ModuleBuf")
    }

    #[test]
    fn devirt_single_impl_rewrites_callind_and_tailcallind_preserving_lpad_and_forgetting_measured() {
        let mut m = test_mod();
        let impl_fn = m.declare_func();
        let caller_call = m.declare_func();
        let caller_tail = m.declare_func();
        let untouched = m.declare_func();

        // impl_fn(self_ptr: ptr, x: i64) -> i64 { x + 7 }
        let impl_first = m.n_ops as u32;
        {
            let mut fb = FuncBuilder::new(&mut m, impl_fn, 0);
            let ps = fb.params(&[TY_PTR, TY_I64]);
            let c7 = fb.konst_new(TY_I64, 7);
            let sum = fb.bin_new(OP_ADD, TY_I64, ps[1], c7);
            fb.ret_val(TY_I64, sum);
            fb.finish();
        }

        let vt_off = m.add_data(&[0u8; 32], 8);
        m.add_reloc(vt_off + 24, RelocTarget::Func(impl_fn), 0);
        m.vtable_method_sigs.push((vt_off + 24, 100, 0x1001));

        let call_first = m.n_ops as u32;
        let callind_idx;
        {
            let mut fb = FuncBuilder::new(&mut m, caller_call, 0);
            let ps = fb.params(&[TY_PTR, TY_I64]);
            let vt = fb.slot(TY_PTR);
            fb.global_addr(vt, false, vt_off);
            let fp = fb.slot(TY_PTR);
            fb.load(TY_PTR, fp, vt, 24);
            fb.unwind = 7;
            let before = fb.m.n_ops;
            let r = fb.call_ind(fp, &[(TY_PTR, ps[0]), (TY_I64, ps[1])], Some(TY_I64)).unwrap();
            callind_idx = (before..fb.m.n_ops)
                .rev()
                .find(|&i| fb.m.ops.as_slice()[i].code == OP_CALLIND)
                .unwrap() as u32;
            fb.ret_val(TY_I64, r);
            fb.finish();
        }
        m.virt_call_sites.push((callind_idx, 100, 0x1001));

        let tail_first = m.n_ops as u32;
        let tailind_idx;
        {
            let mut fb = FuncBuilder::new(&mut m, caller_tail, 0);
            let ps = fb.params(&[TY_PTR, TY_I64]);
            let vt = fb.slot(TY_PTR);
            fb.global_addr(vt, false, vt_off);
            let fp = fb.slot(TY_PTR);
            fb.load(TY_PTR, fp, vt, 24);
            let before = fb.m.n_ops;
            fb.tail_call_ind(fp, &[(TY_PTR, ps[0]), (TY_I64, ps[1])]);
            tailind_idx = (before..fb.m.n_ops)
                .rev()
                .find(|&i| fb.m.ops.as_slice()[i].code == OP_TAILCALLIND)
                .unwrap() as u32;
            fb.finish();
        }
        m.virt_call_sites.push((tailind_idx, 100, 0x1001));

        let unt_first = m.n_ops as u32;
        {
            let mut fb = FuncBuilder::new(&mut m, untouched, 0);
            fb.ret();
            fb.finish();
        }

        m.measured = Some(Box::new(Measured {
            lo: 0,
            hi: m.n_ops as u32,
            funcs: vec![
                MeasuredFn { first: impl_first, id: impl_fn.0, words: 12, pads: false, refs: (0, 0, 0) },
                MeasuredFn { first: call_first, id: caller_call.0, words: 20, pads: true, refs: (0, 0, 0) },
                MeasuredFn { first: tail_first, id: caller_tail.0, words: 18, pads: false, refs: (0, 0, 0) },
                MeasuredFn { first: unt_first, id: untouched.0, words: 4, pads: false, refs: (0, 0, 0) },
            ],
            refs: vec![],
        }));

        let empty_ceval = concorde_cpu::FxSet::default();
        let n = devirt_vtable_calls(&mut m, |_| false, &empty_ceval, true);
        assert_eq!(n, 2);

        let ops = m.ops();
        assert_eq!(ops[callind_idx as usize].code, OP_CALL);
        assert_eq!(ops[callind_idx as usize].a, impl_fn.0);
        assert_eq!(ops[callind_idx as usize].b, 7, "lpad must be preserved verbatim");
        assert_eq!(ops[tailind_idx as usize].code, OP_TAILCALL);
        assert_eq!(ops[tailind_idx as usize].a, impl_fn.0);
        assert_eq!(ops[tailind_idx as usize].b, 0);

        let ms = m.measured.as_deref().unwrap();
        assert_eq!(ms.funcs[0].words, 12);
        assert_eq!(ms.funcs[1].words, u32::MAX);
        assert_eq!(ms.funcs[2].words, u32::MAX);
        assert_eq!(ms.funcs[3].words, 4);
    }

    #[test]
    fn devirt_guards_multi_impl_ceval_collision_zero_impl_and_abi_mismatch() {
        let mut m = test_mod();
        let impl_a = m.declare_func();
        let impl_b = m.declare_func();
        let impl_c = m.declare_func();
        let impl_d = m.declare_func();
        let impl_e = m.declare_func();
        let caller = m.declare_func();

        for f in [impl_a, impl_b, impl_c, impl_d, impl_e] {
            let mut fb = FuncBuilder::new(&mut m, f, 0);
            let _ = fb.params(&[TY_PTR]);
            let c = fb.konst_new(TY_I64, (f.0 + 10) as u64);
            fb.ret_val(TY_I64, c);
            fb.finish();
        }

        let vt1 = m.add_data(&[0u8; 32], 8);
        let vt2 = m.add_data(&[0u8; 32], 8);
        let vt3 = m.add_data(&[0u8; 32], 8);
        let vt4 = m.add_data(&[0u8; 32], 8);
        let vt5 = m.add_data(&[0u8; 32], 8);
        m.add_reloc(vt1 + 24, RelocTarget::Func(impl_a), 0);
        m.add_reloc(vt2 + 24, RelocTarget::Func(impl_b), 0);
        m.add_reloc(vt3 + 24, RelocTarget::Func(impl_c), 0);
        m.add_reloc(vt4 + 24, RelocTarget::Func(impl_d), 0);
        m.add_reloc(vt5 + 24, RelocTarget::Func(impl_e), 0);
        m.vtable_method_sigs.extend_from_slice(&[
            (vt1 + 24, 1, 0xA),
            // meth 2, 0xB has 5 distinct impls -> Ambiguous even with allow_poly (1..=4 are devirtualized)!
            (vt1 + 24, 2, 0xB),
            (vt2 + 24, 2, 0xB),
            (vt3 + 24, 2, 0xB),
            (vt4 + 24, 2, 0xB),
            (vt5 + 24, 2, 0xB),
            (vt2 + 24, 2, 0xC),
            (vt3 + 24, 3, 0xD),
            (vt4 + 24, 5, 0xE),
            (vt4 + 24, 5, 0),
            (vt1 + 24, 6, 0x11),
            (vt1 + 24, 6, 0x12),
            (u32::MAX, 6, 0x12),
            (vt1 + 24, 7, 0x21),
            (vt1 + 24, 7, 0x22),
        ]);

        let (
            idx_ok,
            idx_part_ok,
            idx_multi4,
            idx_ceval,
            idx_zero,
            idx_poisoned,
            idx_m6_ok,
            idx_m6_poisoned,
            idx_m7_ok,
            idx_m7_ceval_sig,
            idx_bad_args,
            idx_bad_ret,
        );
        {
            let mut fb = FuncBuilder::new(&mut m, caller, 0);
            let ps = fb.params(&[TY_PTR, TY_I64]);
            let vt = fb.slot(TY_PTR);
            fb.global_addr(vt, false, vt1);
            let fp = fb.slot(TY_PTR);
            fb.load(TY_PTR, fp, vt, 24);

            let emit = |fb: &mut FuncBuilder<'_>, args: &[(u8, u32)], ret: Option<u8>| -> u32 {
                let before = fb.m.n_ops;
                let _ = fb.call_ind(fp, args, ret);
                (before..fb.m.n_ops).rev().find(|&i| fb.m.ops.as_slice()[i].code == OP_CALLIND).unwrap() as u32
            };
            idx_ok = emit(&mut fb, &[(TY_PTR, ps[0])], Some(TY_I64));
            idx_part_ok = emit(&mut fb, &[(TY_PTR, ps[0])], Some(TY_I64));
            idx_multi4 = emit(&mut fb, &[(TY_PTR, ps[0])], Some(TY_I64));
            idx_ceval = emit(&mut fb, &[(TY_PTR, ps[0])], Some(TY_I64));
            idx_zero = emit(&mut fb, &[(TY_PTR, ps[0])], Some(TY_I64));
            idx_poisoned = emit(&mut fb, &[(TY_PTR, ps[0])], Some(TY_I64));
            idx_m6_ok = emit(&mut fb, &[(TY_PTR, ps[0])], Some(TY_I64));
            idx_m6_poisoned = emit(&mut fb, &[(TY_PTR, ps[0])], Some(TY_I64));
            idx_m7_ok = emit(&mut fb, &[(TY_PTR, ps[0])], Some(TY_I64));
            idx_m7_ceval_sig = emit(&mut fb, &[(TY_PTR, ps[0])], Some(TY_I64));
            idx_bad_args = emit(&mut fb, &[(TY_PTR, ps[0]), (TY_I64, ps[1])], Some(TY_I64));
            idx_bad_ret = emit(&mut fb, &[(TY_PTR, ps[0])], None);
            fb.ret();
            fb.finish();
        }
        m.virt_call_sites.extend_from_slice(&[
            (idx_ok, 1, 0xA),
            (idx_part_ok, 2, 0xC),
            (idx_multi4, 2, 0xB),
            (idx_ceval, 3, 0xD),
            (idx_zero, 4, 0xF),
            (idx_poisoned, 5, 0xE),
            (idx_m6_ok, 6, 0x11),
            (idx_m6_poisoned, 6, 0x12),
            (idx_m7_ok, 7, 0x21),
            (idx_m7_ceval_sig, 7, 0x22),
            (idx_bad_args, 1, 0xA),
            (idx_bad_ret, 1, 0xA),
        ]);

        let mut ceval_sigs = concorde_cpu::FxSet::default();
        ceval_sigs.insert((7, 0x22));
        let n = devirt_vtable_calls(&mut m, |meth| meth == 3, &ceval_sigs, true);
        assert_eq!(n, 4);
        let ops = m.ops();
        assert_eq!(ops[idx_ok as usize].code, OP_CALL);
        assert_eq!(ops[idx_ok as usize].a, impl_a.0);
        assert_eq!(ops[idx_part_ok as usize].code, OP_CALL);
        assert_eq!(ops[idx_part_ok as usize].a, impl_b.0);
        assert_eq!(ops[idx_m6_ok as usize].code, OP_CALL);
        assert_eq!(ops[idx_m6_ok as usize].a, impl_a.0);
        assert_eq!(ops[idx_m6_poisoned as usize].code, OP_CALLIND);
        assert_eq!(ops[idx_m7_ok as usize].code, OP_CALL);
        assert_eq!(ops[idx_m7_ok as usize].a, impl_a.0);
        assert_eq!(ops[idx_m7_ceval_sig as usize].code, OP_CALLIND);
        assert_eq!(ops[idx_multi4 as usize].code, OP_CALLIND, "5-impl must stay indirect");
        assert_eq!(ops[idx_ceval as usize].code, OP_CALLIND);
        assert_eq!(ops[idx_zero as usize].code, OP_CALLIND);
        assert_eq!(ops[idx_poisoned as usize].code, OP_CALLIND);
        assert_eq!(ops[idx_bad_args as usize].code, OP_CALLIND);
        assert_eq!(ops[idx_bad_ret as usize].code, OP_CALLIND);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn devirt_live_arm64_jit_executes_1impl_2impl_and_3impl_polymorphic_calls() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::OP_JMP_EQ;
        use concorde_codegen::patch::sym_hash;

        let mut m = test_mod();
        let impl_a = m.declare_func(); // x * 3 + 5
        let impl_b = m.declare_func(); // x * 2 - 1
        let impl_c = m.declare_func(); // x + 100
        let entry_2 = m.declare_func(); // dispatches between impl_a (sel==0) and impl_b (sel!=0)
        let entry_3 = m.declare_func(); // dispatches among impl_a (0), impl_b (1), impl_c (2)
        m.entry_func = entry_2.0;
        m.names = vec![
            "_impl_a".into(),
            "_impl_b".into(),
            "_impl_c".into(),
            "_devirt2_entry".into(),
            "_devirt3_entry".into(),
        ];

        {
            let mut fb = FuncBuilder::new(&mut m, impl_a, 0);
            let ps = fb.params(&[TY_PTR, TY_I64]);
            let c3 = fb.konst_new(TY_I64, 3);
            let c5 = fb.konst_new(TY_I64, 5);
            let p = fb.bin_new(OP_MUL, TY_I64, ps[1], c3);
            let r = fb.bin_new(OP_ADD, TY_I64, p, c5);
            fb.ret_val(TY_I64, r);
            fb.finish();
        }
        {
            let mut fb = FuncBuilder::new(&mut m, impl_b, 0);
            let ps = fb.params(&[TY_PTR, TY_I64]);
            let c2 = fb.konst_new(TY_I64, 2);
            let c1 = fb.konst_new(TY_I64, 1);
            let p = fb.bin_new(OP_MUL, TY_I64, ps[1], c2);
            let r = fb.bin_new(OP_SUB, TY_I64, p, c1);
            fb.ret_val(TY_I64, r);
            fb.finish();
        }
        {
            let mut fb = FuncBuilder::new(&mut m, impl_c, 0);
            let ps = fb.params(&[TY_PTR, TY_I64]);
            let c100 = fb.konst_new(TY_I64, 100);
            let r = fb.bin_new(OP_ADD, TY_I64, ps[1], c100);
            fb.ret_val(TY_I64, r);
            fb.finish();
        }

        let vt_a = m.add_data(&[0u8; 32], 8);
        let vt_b = m.add_data(&[0u8; 32], 8);
        let vt_c = m.add_data(&[0u8; 32], 8);
        m.add_reloc(vt_a + 24, RelocTarget::Func(impl_a), 0);
        m.add_reloc(vt_b + 24, RelocTarget::Func(impl_b), 0);
        m.add_reloc(vt_c + 24, RelocTarget::Func(impl_c), 0);
        // meth 77 -> 2-impl {impl_a, impl_b}; meth 88 -> 3-impl {impl_a, impl_b, impl_c}.
        m.vtable_method_sigs.extend_from_slice(&[
            (vt_a + 24, 77, 0x7700),
            (vt_b + 24, 77, 0x7700),
            (vt_a + 24, 88, 0x8800),
            (vt_b + 24, 88, 0x8800),
            (vt_c + 24, 88, 0x8800),
        ]);

        // `_devirt2_entry(sel, x)`: picks vt_a if sel==0 else vt_b, calls vtable slot 3 via OP_CALLIND.
        let ci2;
        {
            let mut fb = FuncBuilder::new(&mut m, entry_2, 0);
            let ps = fb.params(&[TY_I64, TY_I64]);
            let vt = fb.slot(TY_PTR);
            let c0 = fb.konst_new(TY_I64, 0);
            let b_a = fb.new_block();
            let b_b = fb.new_block();
            let b_call = fb.new_block();
            fb.jmp_cmp(OP_JMP_EQ, TY_I64, ps[0], c0, b_a);
            fb.br(b_b);
            fb.place(b_a);
            fb.global_addr(vt, false, vt_a);
            fb.br(b_call);
            fb.place(b_b);
            fb.global_addr(vt, false, vt_b);
            fb.br(b_call);
            fb.place(b_call);
            let fp = fb.slot(TY_PTR);
            fb.load(TY_PTR, fp, vt, 24);
            let before = fb.m.n_ops;
            let r = fb.call_ind(fp, &[(TY_PTR, vt), (TY_I64, ps[1])], Some(TY_I64)).unwrap();
            ci2 = (before..fb.m.n_ops).rev().find(|&i| fb.m.ops.as_slice()[i].code == OP_CALLIND).unwrap() as u32;
            fb.ret_val(TY_I64, r);
            fb.finish();
        }
        m.virt_call_sites.push((ci2, 77, 0x7700));

        // `_devirt3_entry(sel, x)`: picks vt_a (0), vt_b (1), vt_c (other), calls vtable slot 3 via OP_CALLIND.
        let ci3;
        {
            let mut fb = FuncBuilder::new(&mut m, entry_3, 0);
            let ps = fb.params(&[TY_I64, TY_I64]);
            let vt = fb.slot(TY_PTR);
            let c0 = fb.konst_new(TY_I64, 0);
            let c1 = fb.konst_new(TY_I64, 1);
            let b_a = fb.new_block();
            let b_b = fb.new_block();
            let b_c = fb.new_block();
            let b_call = fb.new_block();
            fb.jmp_cmp(OP_JMP_EQ, TY_I64, ps[0], c0, b_a);
            fb.jmp_cmp(OP_JMP_EQ, TY_I64, ps[0], c1, b_b);
            fb.br(b_c);
            fb.place(b_a);
            fb.global_addr(vt, false, vt_a);
            fb.br(b_call);
            fb.place(b_b);
            fb.global_addr(vt, false, vt_b);
            fb.br(b_call);
            fb.place(b_c);
            fb.global_addr(vt, false, vt_c);
            fb.br(b_call);
            fb.place(b_call);
            let fp = fb.slot(TY_PTR);
            fb.load(TY_PTR, fp, vt, 24);
            let before = fb.m.n_ops;
            let r = fb.call_ind(fp, &[(TY_PTR, vt), (TY_I64, ps[1])], Some(TY_I64)).unwrap();
            ci3 = (before..fb.m.n_ops).rev().find(|&i| fb.m.ops.as_slice()[i].code == OP_CALLIND).unwrap() as u32;
            fb.ret_val(TY_I64, r);
            fb.finish();
        }
        m.virt_call_sites.push((ci3, 88, 0x8800));

        let empty_ceval = concorde_cpu::FxSet::default();
        assert_eq!(devirt_vtable_calls(&mut m, |_| false, &empty_ceval, true), 2);

        // Verify ZERO `OP_CALLIND` remain in BOTH rewritten entry functions!
        for fid in [entry_2, entry_3] {
            let s = m.func_first_op.as_slice()[fid.0 as usize] as usize;
            let mut e = s + 1;
            while e < m.n_ops && m.ops()[e].code != concorde_codegen::opcodes::OP_PROLOGUE {
                assert_ne!(m.ops()[e].code, OP_CALLIND, "rewritten fn must have 0 OP_CALLIND");
                e += 1;
            }
        }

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
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");
        assert_eq!(jit.call_i64(sym_hash("_devirt2_entry"), 0, 10).unwrap(), 35);
        assert_eq!(jit.call_i64(sym_hash("_devirt2_entry"), 1, 10).unwrap(), 19);
        assert_eq!(jit.call_i64(sym_hash("_devirt3_entry"), 0, 10).unwrap(), 35);
        assert_eq!(jit.call_i64(sym_hash("_devirt3_entry"), 1, 10).unwrap(), 19);
        assert_eq!(jit.call_i64(sym_hash("_devirt3_entry"), 2, 10).unwrap(), 110);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn wave116_devirt_4impl_and_fp_dyn_fn_live_arm64_jit() {
        use crate::opt::OptCfg;
        use crate::worklist::opt_mode;
        use concorde_codegen::jit::{JitConfig, JitImage};
        use concorde_codegen::opcodes::{
            OP_ARGF, OP_FADD, OP_FMUL, OP_FPTOSI, OP_JMP_EQ, OP_PARAMF, OP_RET, OP_RETVALF, OP_SITOFP, TY_F64,
        };
        use concorde_codegen::patch::sym_hash;

        let mut m = test_mod();
        // 4 integer trait impls (`x + 1`, `x * 2`, `x * 3`, `x + 100`) for 4-impl guarded devirt:
        let f0 = m.declare_func();
        let f1 = m.declare_func();
        let f2 = m.declare_func();
        let f3 = m.declare_func();
        for (fid, op_kind) in [(f0, 0), (f1, 1), (f2, 2), (f3, 3)] {
            let mut fb = FuncBuilder::new(&mut m, fid, 0);
            let ps = fb.params(&[TY_PTR, TY_I64]);
            let r = match op_kind {
                0 => {
                    let k = fb.konst_new(TY_I64, 1);
                    fb.bin_new(OP_ADD, TY_I64, ps[1], k)
                }
                1 => {
                    let k = fb.konst_new(TY_I64, 2);
                    fb.bin_new(OP_MUL, TY_I64, ps[1], k)
                }
                2 => {
                    let k = fb.konst_new(TY_I64, 3);
                    fb.bin_new(OP_MUL, TY_I64, ps[1], k)
                }
                _ => {
                    let k = fb.konst_new(TY_I64, 100);
                    fb.bin_new(OP_ADD, TY_I64, ps[1], k)
                }
            };
            fb.ret_val(TY_I64, r);
            fb.finish();
        }

        // 2 FP `&dyn Fn(f64) -> f64` closure impls (`OP_PARAM(TY_PTR, 0)` + `OP_PARAMF(TY_F64, 0)` -> `OP_ARGF(0) + OP_RET`):
        let fp_add = m.declare_func(); // x + 5.0
        {
            let mut fb = FuncBuilder::new(&mut m, fp_add, 0);
            let _env = fb.param(TY_PTR, 0);
            let x = fb.slot(TY_F64);
            fb.op(OP_PARAMF, TY_F64, 0, x, 0, 0);
            let k5 = fb.konst_new(TY_F64, 5.0f64.to_bits());
            let r = fb.bin_new(OP_FADD, TY_F64, x, k5);
            fb.op(OP_ARGF, TY_F64, 0, 0, r, 0);
            fb.op(OP_RET, concorde_codegen::opcodes::TY_I8, 0, 0, 0, 0);
            fb.finish();
        }
        let fp_mul = m.declare_func(); // x * 3.0
        {
            let mut fb = FuncBuilder::new(&mut m, fp_mul, 0);
            let _env = fb.param(TY_PTR, 0);
            let x = fb.slot(TY_F64);
            fb.op(OP_PARAMF, TY_F64, 0, x, 0, 0);
            let k3 = fb.konst_new(TY_F64, 3.0f64.to_bits());
            let r = fb.bin_new(OP_FMUL, TY_F64, x, k3);
            fb.op(OP_ARGF, TY_F64, 0, 0, r, 0);
            fb.op(OP_RET, concorde_codegen::opcodes::TY_I8, 0, 0, 0, 0);
            fb.finish();
        }

        let mut vts = [0u32; 4];
        for (i, f) in [f0, f1, f2, f3].into_iter().enumerate() {
            vts[i] = m.add_data(&[0u8; 32], 8);
            m.add_reloc(vts[i] + 24, RelocTarget::Func(f), 0);
            m.vtable_method_sigs.push((vts[i] + 24, 91, 0x9100));
        }
        let vt_fa = m.add_data(&[0u8; 32], 8);
        let vt_fm = m.add_data(&[0u8; 32], 8);
        m.add_reloc(vt_fa + 24, RelocTarget::Func(fp_add), 0);
        m.add_reloc(vt_fm + 24, RelocTarget::Func(fp_mul), 0);
        m.vtable_method_sigs.push((vt_fa + 24, 92, 0x9200));
        m.vtable_method_sigs.push((vt_fm + 24, 92, 0x9200));

        let entry4 = m.declare_func();
        let entry_fp = m.declare_func();
        m.names = vec![Box::default(); m.n_funcs];
        m.names[entry4.0 as usize] = "_devirt4_entry".into();
        m.names[entry_fp.0 as usize] = "_devirt_fp_entry".into();
        m.exports.push(("_devirt4_entry".into(), entry4.0));
        m.exports.push(("_devirt_fp_entry".into(), entry_fp.0));
        m.entry_func = entry4.0;

        let ci4: u32;
        {
            let mut fb = FuncBuilder::new(&mut m, entry4, 0);
            let ps = fb.params(&[TY_I64, TY_I64]);
            let vt = fb.slot(TY_PTR);
            let (b1, b2, b3, b_go) = (fb.new_block(), fb.new_block(), fb.new_block(), fb.new_block());
            let c1 = fb.konst_new(TY_I64, 1);
            let c2 = fb.konst_new(TY_I64, 2);
            let c3 = fb.konst_new(TY_I64, 3);
            fb.jmp_cmp(OP_JMP_EQ, TY_I64, ps[0], c1, b1);
            fb.jmp_cmp(OP_JMP_EQ, TY_I64, ps[0], c2, b2);
            fb.jmp_cmp(OP_JMP_EQ, TY_I64, ps[0], c3, b3);
            fb.global_addr(vt, false, vts[0]);
            fb.br(b_go);
            fb.place(b1);
            fb.global_addr(vt, false, vts[1]);
            fb.br(b_go);
            fb.place(b2);
            fb.global_addr(vt, false, vts[2]);
            fb.br(b_go);
            fb.place(b3);
            fb.global_addr(vt, false, vts[3]);
            fb.br(b_go);
            fb.place(b_go);
            let fp = fb.slot(TY_PTR);
            fb.load(TY_PTR, fp, vt, 24);
            let before = fb.m.n_ops;
            let r = fb.call_ind(fp, &[(TY_PTR, vt), (TY_I64, ps[1])], Some(TY_I64)).unwrap();
            ci4 = (before..fb.m.n_ops).rev().find(|&i| fb.m.ops.as_slice()[i].code == OP_CALLIND).unwrap() as u32;
            fb.ret_val(TY_I64, r);
            fb.finish();
        }
        m.virt_call_sites.push((ci4, 91, 0x9100));

        let ci_fp: u32;
        {
            let mut fb = FuncBuilder::new(&mut m, entry_fp, 0);
            let ps = fb.params(&[TY_I64, TY_I64]);
            let vt = fb.slot(TY_PTR);
            let (b1, b_go) = (fb.new_block(), fb.new_block());
            let c1 = fb.konst_new(TY_I64, 1);
            fb.jmp_cmp(OP_JMP_EQ, TY_I64, ps[0], c1, b1);
            fb.global_addr(vt, false, vt_fa);
            fb.br(b_go);
            fb.place(b1);
            fb.global_addr(vt, false, vt_fm);
            fb.br(b_go);
            fb.place(b_go);
            let fp = fb.slot(TY_PTR);
            fb.load(TY_PTR, fp, vt, 24);
            let xf = fb.slot(TY_F64);
            fb.op(OP_SITOFP, TY_F64, TY_I64 as u16, xf, ps[1], 0);
            fb.op(concorde_codegen::opcodes::OP_ARG, TY_PTR, 0, 0, vt, 0);
            fb.op(OP_ARGF, TY_F64, 0, 0, xf, 0);
            ci_fp = fb.m.n_ops as u32;
            fb.op(OP_CALLIND, TY_I64, 0, 0, fp, 0);
            let rf = fb.slot(TY_F64);
            fb.op(OP_RETVALF, TY_F64, 0, rf, 0, 0);
            let ri = fb.slot(TY_I64);
            fb.op(OP_FPTOSI, TY_I64, 1, ri, rf, 0);
            fb.ret_val(TY_I64, ri);
            fb.finish();
        }
        m.virt_call_sites.push((ci_fp, 92, 0x9200));

        let empty_ceval = concorde_cpu::FxSet::default();
        assert_eq!(devirt_vtable_calls(&mut m, |_| false, &empty_ceval, true), 2);

        for fid in [entry4, entry_fp] {
            let s = m.func_first_op.as_slice()[fid.0 as usize] as usize;
            let mut e = s + 1;
            while e < m.n_ops && m.ops()[e].code != concorde_codegen::opcodes::OP_PROLOGUE {
                assert_ne!(m.ops()[e].code, OP_CALLIND, "rewritten fn must have 0 OP_CALLIND");
                e += 1;
            }
        }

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
        let mut jit = JitImage::load(&m, JitConfig { dead_strip: false, ..JitConfig::default() }).expect("JIT load");
        assert_eq!(jit.call_i64(sym_hash("_devirt4_entry"), 0, 10).unwrap(), 11);
        assert_eq!(jit.call_i64(sym_hash("_devirt4_entry"), 1, 10).unwrap(), 20);
        assert_eq!(jit.call_i64(sym_hash("_devirt4_entry"), 2, 10).unwrap(), 30);
        assert_eq!(jit.call_i64(sym_hash("_devirt4_entry"), 3, 10).unwrap(), 110);
        assert_eq!(jit.call_i64(sym_hash("_devirt_fp_entry"), 0, 10).unwrap(), 15);
        assert_eq!(jit.call_i64(sym_hash("_devirt_fp_entry"), 1, 10).unwrap(), 30);
    }

    #[test]
    fn wave134_devirt_skips_poly_when_all_targets_inline_never_but_keeps_single_impl() {
        use concorde_codegen::builder::FuncBuilder;
        use concorde_codegen::ir::{Caps, FN_HINT_INLINE_NEVER, Reloc};
        use concorde_codegen::opcodes::{OP_ARG, OP_PROLOGUE, OP_RETVAL};
        use concorde_gpu::MetalContext;

        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 256, funcs: 10, blocks: 32 }).expect("ModuleBuf");
        let mk_impl = |m: &mut ModuleBuf, k: u64| {
            let f = m.declare_func();
            let mut b = FuncBuilder::new(m, f, 192);
            let p = b.params(&[TY_I64])[0];
            let c = b.konst_new(TY_I64, k);
            let r = b.bin_new(concorde_codegen::opcodes::OP_ADD, TY_I64, p, c);
            b.ret_val(TY_I64, r);
            b.finish();
            f
        };
        let f_mono = mk_impl(&mut m, 1);
        let f_a = mk_impl(&mut m, 2);
        let f_b = mk_impl(&mut m, 3);
        let f_c = mk_impl(&mut m, 4);
        let f_inlinable = mk_impl(&mut m, 5);
        for f in [f_mono, f_a, f_b, f_c] {
            m.set_fn_hint(f.0, FN_HINT_INLINE_NEVER);
        }

        // Vtable relocs for 3 distinct methods:
        // - meth 100: 1-impl (`f_mono`, `#[inline(never)]`) -> MUST still rewrite `OP_CALLIND -> OP_CALL`.
        // - meth 101: 3-impl (`f_a, f_b, f_c`, ALL `#[inline(never)]`) -> MUST skip poly devirt.
        // - meth 102: 3-impl (`f_a, f_b, f_inlinable`, 1 inlinable) -> MUST still poly devirt.
        let mut at = 0u32;
        for (meth, sig, f) in [
            (100u32, 0x100u64, f_mono),
            (101, 0x101, f_a),
            (101, 0x101, f_b),
            (101, 0x101, f_c),
            (102, 0x102, f_a),
            (102, 0x102, f_b),
            (102, 0x102, f_inlinable),
        ] {
            m.relocs.push(Reloc { at, target: RelocTarget::Func(f), addend: 0 });
            m.vtable_method_sigs.push((at, meth, sig));
            at += 8;
        }

        let mk_caller = |m: &mut ModuleBuf, meth: u32, sig: u64| {
            let f = m.declare_func();
            let mut b = FuncBuilder::new(m, f, 192);
            let ps = b.params(&[TY_PTR, TY_I64]);
            b.op(OP_ARG, TY_I64, 0, 0, ps[1], 0);
            let ci = b.m.n_ops as u32;
            b.op(OP_CALLIND, TY_I64, 0, 0, ps[0], 0);
            let r = b.slot(TY_I64);
            b.op(OP_RETVAL, TY_I64, 0, r, 0, 0);
            b.ret_val(TY_I64, r);
            b.finish();
            m.virt_call_sites.push((ci, meth, sig));
            (f, ci)
        };
        let (c_mono, ci_mono) = mk_caller(&mut m, 100, 0x100);
        let (c_all_noinl, _) = mk_caller(&mut m, 101, 0x101);
        let (c_mixed, _) = mk_caller(&mut m, 102, 0x102);

        let empty_ceval = concorde_cpu::FxSet::default();
        assert_eq!(devirt_vtable_calls(&mut m, |_| false, &empty_ceval, true), 2);
        // 1. Single-impl `#[inline(never)]` still rewrote in place to direct `OP_CALL`.
        assert_eq!(m.ops()[ci_mono as usize].code, OP_CALL);
        assert_eq!(m.ops()[ci_mono as usize].a, f_mono.0);
        let has_callind = |m: &ModuleBuf, fid: u32| {
            let s = m.func_first_op.as_slice()[fid as usize] as usize;
            let mut e = s + 1;
            while e < m.n_ops && m.ops()[e].code != OP_PROLOGUE {
                if m.ops()[e].code == OP_CALLIND {
                    return true;
                }
                e += 1;
            }
            false
        };
        assert!(!has_callind(&m, c_mono.0));
        assert!(has_callind(&m, c_all_noinl.0), "all-inline(never) 3-impl site must keep direct blr (OP_CALLIND)");
        assert!(!has_callind(&m, c_mixed.0), "3-impl site with an inlinable impl must still poly-devirt");
    }
}
