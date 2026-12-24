//! The splice's walk takes clean subtrees as runs of old nodes (`dirty` says which), and its second pass writes the
//! rows and runs of each file in place (`place`).

use super::{Walked, flag};
use crate::cfgattr::{self, CfgAttrStats};
use crate::upload::Dst;
use concorde_expand::arena::{NONE, k};
use concorde_expand::driver::Expander;
use std::sync::atomic::{AtomicU8, Ordering};

/// Node subtree must be walked (dead, expanded, size 0, item, macro call, delegation, or parsed body leaf).
pub(super) const F_DIRTY: u8 = 1;
/// Node has an entry in `ex.exp_of` (`~0.4%` of nodes; avoids allocating/faulting an 18 MB `exp_at: Vec<u32>` table).
pub(super) const F_EXP: u8 = 2;

const fn dirty_kind_mask() -> [u64; 4] {
    let mut m = [0u64; 4];
    let mut kd = k::MOD;
    while kd <= k::MACRO2 {
        if kd != k::FILE {
            m[(kd >> 6) as usize] |= 1u64 << (kd & 63);
        }
        kd += 1;
    }
    let extra = [k::MACRO_CALL, concorde_syntax::ast::REUSE, concorde_syntax::ast::REUSE_ITEM];
    let mut i = 0;
    while i < extra.len() {
        let e = extra[i];
        assert!(e < 256);
        m[(e >> 6) as usize] |= 1u64 << (e & 63);
        i += 1;
    }
    m
}

const DIRTY_KIND_MASK: [u64; 4] = dirty_kind_mask();

/// Parallel pass building `dirty` (`F_DIRTY` for subtrees the walk must split, `F_EXP` for nodes present in
/// `ex.exp_of`), plus whether any glob delegation exists.
pub(super) fn dirty_marks(ex: &Expander) -> (Vec<AtomicU8>, bool) {
    let a = &ex.arena;
    let n = a.len();
    const { assert!(std::mem::size_of::<AtomicU8>() == 1 && std::mem::align_of::<AtomicU8>() == 1) };
    // Allocate via `vec![0u8; n]` (OS `calloc` zero pages) rather than a serial `n`-element init loop; parallel
    // workers below fault only pages holding dirty nodes or ancestors.
    let mut raw = std::mem::ManuallyDrop::new(vec![0u8; n]);
    // SAFETY: `AtomicU8` has identical size, alignment, and zero bit-validity to `u8`, and `raw` is not dropped.
    let d: Vec<AtomicU8> =
        unsafe { Vec::from_raw_parts(raw.as_mut_ptr().cast::<AtomicU8>(), raw.len(), raw.capacity()) };
    let glob = std::sync::atomic::AtomicBool::new(false);
    let mark_ancestors = |j: usize| {
        if d[j].load(Ordering::Relaxed) & F_DIRTY != 0 || d[j].fetch_or(F_DIRTY, Ordering::Relaxed) & F_DIRTY != 0 {
            return;
        }
        // Bounded by the arena size (parent links of a valid arena form a forest).
        let (mut x, mut steps) = (a.parent[j], 0);
        while x != NONE && steps < n {
            if d[x as usize].load(Ordering::Relaxed) & F_DIRTY != 0
                || d[x as usize].fetch_or(F_DIRTY, Ordering::Relaxed) & F_DIRTY != 0
            {
                break;
            }
            x = a.parent[x as usize];
            steps += 1;
        }
    };
    ex.pool.for_each_claimed(n.div_ceil(DIRTY_BLOCK), 0, |b| {
        let lo = b * DIRTY_BLOCK;
        let hi = (lo + DIRTY_BLOCK).min(n);
        let heads = &a.head[lo..hi];
        let deads = &ex.dead[lo..hi];
        let sizes = &a.size[lo..hi];
        let len = heads.len();
        let mut off = 0usize;
        while off < len {
            let dead = deads[off] != 0;
            let sz = sizes[off];
            if dead {
                mark_ancestors(lo + off);
                // `kill_scan` marks entire dead subtrees and `Cx::item`/`Cx::body` stop immediately at `dead[n] != 0`,
                // so skip the rest of this dead subtree in O(1).
                off += (sz as usize).max(1);
                continue;
            }
            let kd = (heads[off] & 0xFFFF) as u16;
            let split = sz == 0
                || (kd < 256 && (DIRTY_KIND_MASK[(kd >> 6) as usize] & (1u64 << (kd & 63))) != 0);
            if split {
                let j = lo + off;
                if super::deleg::is_glob(ex, j) {
                    glob.store(true, Ordering::Relaxed);
                }
                mark_ancestors(j);
            }
            off += 1;
        }
    });
    // Scatter parsed body leaves (`ex.body_root`) directly instead of probing the hash map on every `FN_BODY` /
    // `CONST_INIT` node inside the hot block scan above.
    if !ex.body_root.is_empty() {
        if ex.body_root.len() >= 1024 {
            let keys: Vec<u32> = ex.body_root.keys().copied().collect();
            ex.pool.for_each_claimed(keys.len().div_ceil(512), 0, |b| {
                let lo = b * 512;
                let hi = (lo + 512).min(keys.len());
                for &k_node in &keys[lo..hi] {
                    let j = k_node as usize;
                    if j < n {
                        mark_ancestors(j);
                    }
                }
            });
        } else {
            for &k_node in ex.body_root.keys() {
                let j = k_node as usize;
                if j < n {
                    mark_ancestors(j);
                }
            }
        }
    }
    // Scatter expanded nodes (`ex.expansions`, ~0.4% of nodes) in parallel, setting `F_EXP | F_DIRTY` and marking
    // ancestors without serial cache misses.
    const EXP_BLOCK: usize = 512;
    let exps = &ex.expansions;
    let mark_exp = |node: u32| {
        let j = node as usize;
        if j < n {
            let prev = d[j].fetch_or(F_DIRTY | F_EXP, Ordering::Relaxed);
            if prev & F_DIRTY == 0 {
                if super::deleg::is_glob(ex, j) {
                    glob.store(true, Ordering::Relaxed);
                }
                let (mut x, mut steps) = (a.parent[j], 0);
                while x != NONE && steps < n {
                    if d[x as usize].load(Ordering::Relaxed) & F_DIRTY != 0
                        || d[x as usize].fetch_or(F_DIRTY, Ordering::Relaxed) & F_DIRTY != 0
                    {
                        break;
                    }
                    x = a.parent[x as usize];
                    steps += 1;
                }
            }
        }
    };
    if exps.len() >= 2 * EXP_BLOCK {
        ex.pool.for_each_claimed(exps.len().div_ceil(EXP_BLOCK), 0, |b| {
            let lo = b * EXP_BLOCK;
            let hi = (lo + EXP_BLOCK).min(exps.len());
            for e in &exps[lo..hi] {
                mark_exp(e.node);
            }
        });
    } else {
        for e in exps {
            mark_exp(e.node);
        }
    }
    (d, glob.into_inner())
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
    const ATTR_K: u32 = k::ATTR as u32;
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
        // First node of the row (or single emitted node). Guard `cfgattr::row` before taking `&mut` so `payload` and
        // `tok_lo` stay in registers on the 99.9% non-`cfg_attr` fast path.
        let head = r[0];
        head_or |= head;
        let parent = if r[1] == NONE { NONE } else { r[1] + b };
        let size = r[2];
        let mut tok_lo = r[3];
        let tok_hi = r[4];
        let mut payload = r[5];
        if (head & 0x1_FFFF) == ATTR_K && payload == concorde_lex::sym::S_CFG_ATTR {
            let (mut pl, mut tlo) = (payload, tok_lo);
            cfgattr::row(ex, c, head, tok_hi, &mut pl, &mut tlo, &mut st);
            payload = pl;
            tok_lo = tlo;
        }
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
            if rem >= 4 {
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
                    // Fuse `a.head[o0..o1]` copy with `head_or` / outer-`ATTR` detection in one SIMD-vectorizable
                    // pass so ~97% of clean body/expression subtrees touch `a.head` once and skip `cfg_attr` checks.
                    let src_head = &a.head[o0..o1];
                    let dst_head = std::slice::from_raw_parts_mut(d0.add(at), rem);
                    let mut any_attr = false;
                    for (dh, &h) in dst_head.iter_mut().zip(src_head) {
                        *dh = h;
                        head_or |= h;
                        any_attr |= (h & 0x1_FFFF) == ATTR_K;
                    }
                    if any_attr {
                        for (i, &h) in src_head.iter().enumerate() {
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
                    if (head & 0x1_FFFF) == ATTR_K && payload == concorde_lex::sym::S_CFG_ATTR {
                        let (mut pl, mut tlo) = (payload, tok_lo);
                        cfgattr::row(ex, c, head, tok_hi, &mut pl, &mut tlo, &mut st);
                        payload = pl;
                        tok_lo = tlo;
                    }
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
/// one of its body `leaves` (ascending local numbers) and are not flagged `NOT_HEADER`: returns `(total_paths,
/// active_global_leaves)` where `active_global_leaves` lists only the leaves that contain at least one such node
/// (matching `res_head_count`'s walk exactly, skipping nested `FN_BODY`/`CONST_INIT` and `NOT_HEADER` subtrees).
/// Also sets `flag::NO_HEAD_PATH` on every subtree with no such node, so the kernels skip it in one step.
pub(super) fn head_paths(
    head: &[u32],
    size: &[u32],
    flags: &mut [u32],
    leaves: &[u32],
    base: u32,
) -> (usize, Vec<u32>) {
    use concorde_syntax::ast::{CONST_INIT, FN_BODY, TRAIT_BOUND, TY_PATH};
    if leaves.is_empty() {
        return (0, Vec::new());
    }
    // Bottom-up: does this subtree's header walk contain a TY_PATH/TRAIT_BOUND? Nested bodies and `NOT_HEADER`
    // subtrees are skipped by the walk, so they carry nothing to the parent; each node's own children were computed.
    let n = head.len();
    let skip = flag::NOT_HEADER | flag::NO_HEAD_PATH;
    let mut has = vec![false; n];
    for i in (0..n).rev() {
        let kd = (head[i] & 0xFFFF) as u16;
        if kd == FN_BODY || kd == CONST_INIT || (flags[i] & flag::NOT_HEADER) != 0 {
            continue;
        }
        if kd == TY_PATH || kd == TRAIT_BOUND {
            has[i] = true;
            continue;
        }
        let end = (i + size[i] as usize).min(n);
        let mut c = i + 1;
        while c < end {
            if has[c] {
                has[i] = true;
                break;
            }
            c += (size[c] as usize).max(1);
        }
    }
    for i in 0..n {
        if has[i] {
            flags[i] &= !flag::NO_HEAD_PATH;
        } else {
            flags[i] |= flag::NO_HEAD_PATH;
        }
    }
    let mut total = 0usize;
    let mut active = Vec::new();
    for &leaf in leaves {
        let l = leaf as usize;
        let end = (l + size[l] as usize).min(head.len());
        let mut n = 0usize;
        let mut j = l + 1;
        while j < end {
            if (flags[j] & flag::NOT_HEADER) != 0 {
                j += (size[j] as usize).max(1);
                continue;
            }
            let kd = (head[j] & 0xFFFF) as u16;
            if kd == FN_BODY || kd == CONST_INIT || (flags[j] & skip) != 0 {
                j += (size[j] as usize).max(1);
                continue;
            }
            if kd == TY_PATH || kd == TRAIT_BOUND {
                n += 1;
            }
            j += 1;
        }
        if n > 0 {
            total += n;
            active.push(leaf + base);
        }
    }
    (total, active)
}
