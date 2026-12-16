//! The splice's walk takes clean subtrees as runs of old nodes (`dirty` says which), and its second pass writes the
//! rows and runs of each file in place (`place`).

use super::{Walked, flag};
use crate::cfgattr::{self, CfgAttrStats};
use crate::upload::Dst;
use concorde_expand::arena::{NONE, k};
use concorde_expand::driver::Expander;
use std::sync::atomic::{AtomicU8, Ordering};

/// Fused parallel pass building both `exp_at` (`NONE`-initialized flat table scattered with `ex.exp_of`) and `dirty`
/// (per old node, whether its subtree holds a node the walk must split: dead, expanded, size 0, item, macro call,
/// delegation, or parsed body leaf), plus whether any glob delegation exists. Fusing `exp_at` fill with `dirty`
/// removes a pool barrier and avoids reading 18–100 MB of `exp_at` across all 4.5M–25M nodes in the inner loop.
pub(super) fn dirty_and_exp_at(ex: &Expander) -> (Vec<u32>, Vec<AtomicU8>, bool) {
    use concorde_syntax::ast::CONST_INIT;
    let a = &ex.arena;
    let n = a.len();
    const { assert!(std::mem::size_of::<AtomicU8>() == 1 && std::mem::align_of::<AtomicU8>() == 1) };
    // Allocate via `vec![0u8; n]` (OS `calloc` zero pages) rather than a serial `n`-element init loop that page-faults
    // megabytes on one thread; parallel workers below fault touched pages concurrently.
    let mut raw = std::mem::ManuallyDrop::new(vec![0u8; n]);
    // SAFETY: `AtomicU8` has identical size, alignment, and zero bit-validity to `u8`, and `raw` is not dropped.
    let d: Vec<AtomicU8> =
        unsafe { Vec::from_raw_parts(raw.as_mut_ptr().cast::<AtomicU8>(), raw.len(), raw.capacity()) };
    let mut exp_at = Vec::<u32>::with_capacity(n);
    let exp_dst = concorde_cpu::RawSlice::new(exp_at.as_mut_ptr(), n);
    let glob = std::sync::atomic::AtomicBool::new(false);
    let mark_ancestors = |j: usize| {
        d[j].store(1, Ordering::Relaxed);
        // Bounded by the arena size (parent links of a valid arena form a forest).
        let (mut x, mut steps) = (a.parent[j], 0);
        while x != NONE && steps < n {
            if d[x as usize].swap(1, Ordering::Relaxed) != 0 {
                break;
            }
            x = a.parent[x as usize];
            steps += 1;
        }
    };
    ex.pool.for_each_claimed(n.div_ceil(DIRTY_BLOCK), 0, |b| {
        let lo = b * DIRTY_BLOCK;
        let hi = (lo + DIRTY_BLOCK).min(n);
        // SAFETY: chunks tile `0..n` disjointly within the reserved capacity of `exp_at`.
        unsafe { exp_dst.slice_mut(lo, hi).fill(NONE) };
        let heads = &a.head[lo..hi];
        let deads = &ex.dead[lo..hi];
        let sizes = &a.size[lo..hi];
        for off in 0..heads.len() {
            let kd = (heads[off] & 0xFFFF) as u16;
            let split = deads[off] != 0
                || sizes[off] == 0
                || ((k::MOD..=k::MACRO2).contains(&kd) && kd != k::FILE)
                || kd == k::MACRO_CALL
                || super::deleg::is_reuse(kd);
            if !split {
                continue;
            }
            let j = lo + off;
            if super::deleg::is_glob(ex, j) {
                glob.store(true, Ordering::Relaxed);
            }
            mark_ancestors(j);
        }
    });
    // SAFETY: every element in `0..n` was initialized to `NONE` in the parallel pass above.
    unsafe { exp_at.set_len(n) };
    // Scatter expanded nodes (`ex.exp_of`, ~0.4% of nodes) and parsed body leaves (`ex.body_root`, ~1% of nodes)
    // outside the full-arena loop to eliminate hash probes from the 4.5M-25M-node scan.
    for (&node, &e) in &ex.exp_of {
        let j = node as usize;
        exp_at[j] = e;
        if d[j].load(Ordering::Relaxed) == 0 {
            if super::deleg::is_glob(ex, j) {
                glob.store(true, Ordering::Relaxed);
            }
            mark_ancestors(j);
        }
    }
    for &leaf in ex.body_root.keys() {
        let j = leaf as usize;
        if j < n && d[j].load(Ordering::Relaxed) == 0 && matches!(a.kind(j), k::FN_BODY | CONST_INIT) {
            mark_ancestors(j);
        }
    }
    (exp_at, d, glob.into_inner())
}

/// Old nodes per unit of work of `dirty`.
const DIRTY_BLOCK: usize = 1 << 13;

/// Writes one file's rows and runs at `b` of the columns `dst` (head, parent, size, tok_lo, tok_hi, payload, old,
/// flags), applying `cfg_attr` to each node (`c`: the file's crate). Also returns whether any written node had a pin
/// syntax flag bit (`F_SELF_PIN | F_TY_PIN`), letting the caller skip the second `find_unsupported` scan over `head`
/// on clean files.
///
/// # Safety
/// `b..b + w.n` of every column is in bounds and written by this call only.
pub(super) unsafe fn place(ex: &Expander, c: usize, w: &Walked, b: u32, dst: &[Dst<u32>; 8]) -> (CfgAttrStats, bool) {
    const PIN_MASK: u32 = (concorde_syntax::ast::F_SELF_PIN | concorde_syntax::ast::F_TY_PIN) << 16;
    let a = &ex.arena;
    let mut st = CfgAttrStats::default();
    let mut head_or = 0u32;
    let mut at = b as usize;
    let (d0, d1, d2, d3, d4, d5, d6, d7) =
        (dst[0].0, dst[1].0, dst[2].0, dst[3].0, dst[4].0, dst[5].0, dst[6].0, dst[7].0);
    for r in &w.rows {
        let len = r[8];
        if len == 0 {
            continue;
        }
        let local = (at - b as usize) as u32;
        let base_old = r[6];
        let flags = r[7];
        // First node of the row (or single emitted node).
        let head = r[0];
        head_or |= head;
        let parent = if r[1] == NONE { NONE } else { r[1] + b };
        let size = r[2];
        let mut tok_lo = r[3];
        let tok_hi = r[4];
        let mut payload = r[5];
        cfgattr::row(ex, c, head, tok_hi, &mut payload, &mut tok_lo, &mut st);
        // SAFETY: `at < b + w.n`, owned by this call.
        unsafe {
            *d0.add(at) = head;
            *d1.add(at) = parent;
            *d2.add(at) = size;
            *d3.add(at) = tok_lo;
            *d4.add(at) = tok_hi;
            *d5.add(at) = payload;
            *d6.add(at) = base_old;
            *d7.add(at) = flags;
        }
        at += 1;
        // Remaining nodes of a clean run: parents shift by `local + b - base_old`.
        if len > 1 {
            let par_shift = (local + b).wrapping_sub(base_old);
            let rem = (len - 1) as usize;
            let o0 = (base_old + 1) as usize;
            if rem >= 8 {
                let o1 = o0 + rem;
                // SAFETY: `at..at + rem` is in `b..b + w.n` (owned by this call), and `o0..o1` is in `a`.
                unsafe {
                    std::ptr::copy_nonoverlapping(a.size.as_ptr().add(o0), d2.add(at), rem);
                    std::ptr::copy_nonoverlapping(a.tok_lo.as_ptr().add(o0), d3.add(at), rem);
                    std::ptr::copy_nonoverlapping(a.tok_hi.as_ptr().add(o0), d4.add(at), rem);
                    std::ptr::copy_nonoverlapping(a.payload.as_ptr().add(o0), d5.add(at), rem);
                    std::slice::from_raw_parts_mut(d7.add(at), rem).fill(flags);
                    for (dst, &src) in std::slice::from_raw_parts_mut(d1.add(at), rem).iter_mut().zip(&a.parent[o0..o1])
                    {
                        *dst = src.wrapping_add(par_shift);
                    }
                    for (i, dst) in std::slice::from_raw_parts_mut(d6.add(at), rem).iter_mut().enumerate() {
                        *dst = (o0 + i) as u32;
                    }
                    // Fused single pass over `a.head[o0..o1]`: copy to `d0`, accumulate `head_or`, and apply `cfg_attr`.
                    const ATTR_K: u32 = k::ATTR as u32;
                    let dst_head = std::slice::from_raw_parts_mut(d0.add(at), rem);
                    for (i, (&h, dh)) in a.head[o0..o1].iter().zip(dst_head.iter_mut()).enumerate() {
                        *dh = h;
                        head_or |= h;
                        if (h & 0x1_FFFF) == ATTR_K {
                            let mut pl = a.payload[o0 + i];
                            if pl == concorde_lex::sym::S_CFG_ATTR {
                                let mut tlo = a.tok_lo[o0 + i];
                                cfgattr::row(ex, c, h, a.tok_hi[o0 + i], &mut pl, &mut tlo, &mut st);
                                *d3.add(at + i) = tlo;
                                *d5.add(at + i) = pl;
                            }
                        }
                    }
                }
                at += rem;
            } else {
                for j in 1..len {
                    let o = (base_old + j) as usize;
                    let head = a.head[o];
                    head_or |= head;
                    let parent = a.parent[o].wrapping_add(par_shift);
                    let size = a.size[o];
                    let mut tok_lo = a.tok_lo[o];
                    let tok_hi = a.tok_hi[o];
                    let mut payload = a.payload[o];
                    cfgattr::row(ex, c, head, tok_hi, &mut payload, &mut tok_lo, &mut st);
                    // SAFETY: `at < b + w.n`, owned by this call.
                    unsafe {
                        *d0.add(at) = head;
                        *d1.add(at) = parent;
                        *d2.add(at) = size;
                        *d3.add(at) = tok_lo;
                        *d4.add(at) = tok_hi;
                        *d5.add(at) = payload;
                        *d6.add(at) = o as u32;
                        *d7.add(at) = flags;
                    }
                    at += 1;
                }
            }
        }
    }
    (st, head_or & PIN_MASK != 0)
}

/// The type paths and trait bounds of one file's nodes (`head`, `size`, `flags` of its placed range) that lie under
/// one of its body `leaves` (ascending local numbers) and are not flagged `NOT_HEADER`: every record the header pass
/// can write for the file's bodies is one of them (its walk visits the nodes of each body once and counts such nodes
/// only, skipping entire `NOT_HEADER` subtrees by `size[j]`).
pub(super) fn head_paths(head: &[u32], size: &[u32], flags: &[u32], leaves: &[u32]) -> usize {
    use concorde_syntax::ast::{TRAIT_BOUND, TY_PATH};
    if leaves.is_empty() {
        return 0;
    }
    let (mut n, mut next, mut end) = (0, 0, 0);
    let mut j = leaves[0] as usize;
    while j < head.len() {
        while next < leaves.len() && leaves[next] as usize <= j {
            let l = leaves[next] as usize;
            end = end.max(l + size[l] as usize);
            next += 1;
        }
        if j >= end {
            if next >= leaves.len() {
                break;
            }
            j = leaves[next] as usize;
            continue;
        }
        if flags[j] & flag::NOT_HEADER == 0 {
            let kd = (head[j] & 0xFFFF) as u16;
            if kd == TY_PATH || kd == TRAIT_BOUND {
                n += 1;
            }
            j += 1;
        } else {
            j += (size[j] as usize).max(1);
        }
    }
    n
}
