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

const fn dirty_lut32(include_body_roots: bool) -> [u8; 32] {
    let mut m = DIRTY_KIND_MASK;
    if include_body_roots {
        let f = k::FN_BODY as usize;
        let c = concorde_syntax::ast::CONST_INIT as usize;
        m[f >> 6] |= 1u64 << (f & 63);
        m[c >> 6] |= 1u64 << (c & 63);
    }
    // Bit 255 must be clear so saturating `u16 -> u8` (`vqmovn_u16`) maps every kind `>= 255` to a non-match.
    assert!((m[3] >> 63) == 0);
    let mut lut = [0u8; 32];
    let mut w = 0;
    while w < 4 {
        let bytes = m[w].to_le_bytes();
        let mut b = 0;
        while b < 8 {
            lut[w * 8 + b] = bytes[b];
            b += 1;
        }
        w += 1;
    }
    lut
}

const DIRTY_TBL_BASE: [u8; 32] = dirty_lut32(false);
const DIRTY_TBL_BODY: [u8; 32] = dirty_lut32(true);

/// Whether all 16 nodes at `off..off + 16` are live (`dead == 0`), non-empty (`size != 0`), and have AST kinds
/// outside the 256-bit `tbl` (`bit 255 == 0`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dirty_block_clean_16(heads: &[u32], deads: &[u8], sizes: &[u32], off: usize, tbl: &[u8; 32]) -> bool {
    use std::arch::aarch64::*;
    const POW2: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0];
    // SAFETY: caller guarantees `off + 16 <= heads.len() == deads.len() == sizes.len()` and NEON is verified.
    unsafe {
        let v_dead = vld1q_u8(deads.as_ptr().add(off));
        let hp = heads.as_ptr().add(off);
        let lo0 = vcombine_u16(vmovn_u32(vld1q_u32(hp)), vmovn_u32(vld1q_u32(hp.add(4))));
        let lo1 = vcombine_u16(vmovn_u32(vld1q_u32(hp.add(8))), vmovn_u32(vld1q_u32(hp.add(12))));
        let kd8 = vcombine_u8(vqmovn_u16(lo0), vqmovn_u16(lo1));
        let lut = uint8x16x2_t(vld1q_u8(tbl.as_ptr()), vld1q_u8(tbl.as_ptr().add(16)));
        let byte = vqtbl2q_u8(lut, vshrq_n_u8::<3>(kd8));
        let bit = vqtbl1q_u8(vld1q_u8(POW2.as_ptr()), vandq_u8(kd8, vdupq_n_u8(7)));
        let hit = vtstq_u8(byte, bit);
        if vmaxvq_u8(vorrq_u8(v_dead, hit)) != 0 {
            return false;
        }
        let sp = sizes.as_ptr().add(off);
        let m0 = vminq_u32(vld1q_u32(sp), vld1q_u32(sp.add(4)));
        let m1 = vminq_u32(vld1q_u32(sp.add(8)), vld1q_u32(sp.add(12)));
        vminvq_u32(vminq_u32(m0, m1)) != 0
    }
}

/// Parallel pass building `dirty` (`F_DIRTY` for subtrees the walk must split, `F_EXP` for nodes present in
/// `ex.exp_of`), plus whether any glob delegation exists.
pub(super) fn dirty_marks(ex: &Expander) -> (Vec<AtomicU8>, bool) {
    dirty_marks_range(ex, 0, 0)
}

/// Like `dirty_marks`, scanning only expander nodes `start_node..ex.arena.len()` and expansions
/// `start_exp..ex.expansions.len()` into a compact `n - start_node`-element vector (indexed by `node - start_node`).
pub(super) fn dirty_marks_range(ex: &Expander, start_node: usize, start_exp: usize) -> (Vec<AtomicU8>, bool) {
    let a = &ex.arena;
    let n = a.len();
    let len_d = n.saturating_sub(start_node);
    const { assert!(std::mem::size_of::<AtomicU8>() == 1 && std::mem::align_of::<AtomicU8>() == 1) };
    // Parallel-zero large dirty tables across `ex.pool` so macOS `calloc` on reused large malloc blocks never stalls
    // the main thread for ~7 ms doing serial `bzero` before `scan_block`.
    let d: Vec<AtomicU8> = if len_d >= (1 << 18) && ex.pool.threads() > 1 {
        let mut buf: Vec<u8> = Vec::with_capacity(len_d);
        let ptr = crate::upload::Dst(buf.as_mut_ptr());
        let n_zero = len_d.div_ceil(DIRTY_BLOCK);
        ex.pool.for_each_claimed(n_zero, 0, |b| {
            let lo = b * DIRTY_BLOCK;
            let hi = (lo + DIRTY_BLOCK).min(len_d);
            let p = ptr;
            // SAFETY: block `b` exclusively owns `lo..hi` within `0..len_d <= capacity`.
            unsafe { std::ptr::write_bytes(p.0.add(lo), 0, hi - lo) };
        });
        // SAFETY: every byte in `0..len_d` was zero-initialized above; `AtomicU8` has identical layout to `u8`.
        unsafe {
            buf.set_len(len_d);
            let mut raw = std::mem::ManuallyDrop::new(buf);
            Vec::from_raw_parts(raw.as_mut_ptr().cast::<AtomicU8>(), raw.len(), raw.capacity())
        }
    } else {
        let mut raw = std::mem::ManuallyDrop::new(vec![0u8; len_d]);
        // SAFETY: `AtomicU8` has identical size, alignment, and zero bit-validity to `u8`, and `raw` is not dropped.
        unsafe { Vec::from_raw_parts(raw.as_mut_ptr().cast::<AtomicU8>(), raw.len(), raw.capacity()) }
    };
    if len_d == 0 {
        return (d, false);
    }
    let glob = std::sync::atomic::AtomicBool::new(false);
    let mark_ancestors = |j: usize| {
        if j < start_node {
            return;
        }
        let dj = j - start_node;
        if d[dj].load(Ordering::Relaxed) & F_DIRTY != 0 || d[dj].fetch_or(F_DIRTY, Ordering::Relaxed) & F_DIRTY != 0 {
            return;
        }
        // Bounded by the arena size (parent links of a valid arena form a forest).
        let (mut x, mut steps) = (a.parent[j], 0);
        while x != NONE && (x as usize) >= start_node && steps < len_d {
            let dx = x as usize - start_node;
            if d[dx].load(Ordering::Relaxed) & F_DIRTY != 0
                || d[dx].fetch_or(F_DIRTY, Ordering::Relaxed) & F_DIRTY != 0
            {
                break;
            }
            x = a.parent[x as usize];
            steps += 1;
        }
    };
    let n_blocks = len_d.div_ceil(DIRTY_BLOCK);
    // For large builds (`>= 1024` parsed bodies, e.g. `rustc-main` with ~100k+), fuse `ex.body_root` ancestor marking
    // into the parallel `scan_block` sweep (touching `body_root` only on live `FN_BODY`/`CONST_INIT` nodes while
    // `a.head`/`ex.dead` are hot in L1) instead of running a serial 100k-entry random-access loop on one thread.
    let par_body_roots = ex.body_root.len() >= 1024 && n_blocks > 1;
    let tbl = if par_body_roots { &DIRTY_TBL_BODY } else { &DIRTY_TBL_BASE };
    let neon = concorde_cpu::Capabilities::global().has_neon();
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (tbl, neon);
    let scan_block = |b: usize| {
        let lo = start_node + b * DIRTY_BLOCK;
        let hi = (lo + DIRTY_BLOCK).min(n);
        let heads = &a.head[lo..hi];
        let deads = &ex.dead[lo..hi];
        let sizes = &a.size[lo..hi];
        let len = heads.len();
        let mut off = 0usize;
        while off < len {
            #[cfg(target_arch = "aarch64")]
            if neon {
                while off + 16 <= len && dirty_block_clean_16(heads, deads, sizes, off, tbl) {
                    off += 16;
                }
                if off >= len {
                    break;
                }
            }
            let end = (off + 16).min(len);
            while off < end {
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
                let split =
                    sz == 0 || (kd < 256 && (DIRTY_KIND_MASK[(kd >> 6) as usize] & (1u64 << (kd & 63))) != 0);
                if split {
                    let j = lo + off;
                    if super::deleg::is_glob(ex, j) {
                        glob.store(true, Ordering::Relaxed);
                    }
                    mark_ancestors(j);
                } else if par_body_roots
                    && (kd == k::FN_BODY || kd == concorde_syntax::ast::CONST_INIT)
                    && ex.body_root.contains_key(&((lo + off) as u32))
                {
                    mark_ancestors(lo + off);
                }
                off += 1;
            }
        }
    };
    if n_blocks <= 1 {
        scan_block(0);
    } else {
        ex.pool.for_each_claimed(n_blocks, 0, scan_block);
    }
    if !par_body_roots {
        // Small crates/batches: scatter parsed body leaves directly without probing inside `scan_block`.
        for &leaf in ex.body_root.keys() {
            let j = leaf as usize;
            if j >= start_node
                && j < n
                && ex.dead[j] == 0
                && matches!(a.kind(j), k::FN_BODY | concorde_syntax::ast::CONST_INIT)
            {
                mark_ancestors(j);
            }
        }
    }
    // Scatter expanded nodes (`ex.expansions[start_exp..]`), setting `F_EXP | F_DIRTY` and marking ancestors.
    const EXP_BLOCK: usize = 512;
    let exps = &ex.expansions[start_exp.min(ex.expansions.len())..];
    let mark_exp = |node: u32| {
        let j = node as usize;
        if j >= start_node && j < n {
            let dj = j - start_node;
            let prev = d[dj].fetch_or(F_DIRTY | F_EXP, Ordering::Relaxed);
            if prev & F_DIRTY == 0 {
                if super::deleg::is_glob(ex, j) {
                    glob.store(true, Ordering::Relaxed);
                }
                let (mut x, mut steps) = (a.parent[j], 0);
                while x != NONE && (x as usize) >= start_node && steps < len_d {
                    let dx = x as usize - start_node;
                    if d[dx].load(Ordering::Relaxed) & F_DIRTY != 0
                        || d[dx].fetch_or(F_DIRTY, Ordering::Relaxed) & F_DIRTY != 0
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

/// Copies `src` into `dst`, adding `shift` (wrapping) to each element (NEON-vectorized on AArch64).
#[inline]
fn copy_shifted_parents(dst: &mut [u32], src: &[u32], shift: u32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: NEON is standard on aarch64; loop bounds guarantee all 4-lane loads/stores stay in `0..n`.
        unsafe {
            let v_shift = vdupq_n_u32(shift);
            while i + 16 <= n {
                vst1q_u32(dp.add(i), vaddq_u32(vld1q_u32(sp.add(i)), v_shift));
                vst1q_u32(dp.add(i + 4), vaddq_u32(vld1q_u32(sp.add(i + 4)), v_shift));
                vst1q_u32(dp.add(i + 8), vaddq_u32(vld1q_u32(sp.add(i + 8)), v_shift));
                vst1q_u32(dp.add(i + 12), vaddq_u32(vld1q_u32(sp.add(i + 12)), v_shift));
                i += 16;
            }
            while i + 4 <= n {
                vst1q_u32(dp.add(i), vaddq_u32(vld1q_u32(sp.add(i)), v_shift));
                i += 4;
            }
        }
        while i < n {
            dst[i] = src[i].wrapping_add(shift);
            i += 1;
        }
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = s.wrapping_add(shift);
    }
}

/// Fills `dst` with sequential `u32` values `start, start + 1, ...` (NEON-vectorized on AArch64).
#[inline]
fn fill_iota_u32(dst: &mut [u32], start: u32) {
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: NEON is standard on aarch64; loop bounds guarantee all 4-lane stores stay in `0..n`.
        unsafe {
            let ramp = [start, start.wrapping_add(1), start.wrapping_add(2), start.wrapping_add(3)];
            let mut v0 = vld1q_u32(ramp.as_ptr());
            let v4 = vdupq_n_u32(4);
            while i + 16 <= n {
                let v1 = vaddq_u32(v0, v4);
                let v2 = vaddq_u32(v1, v4);
                let v3 = vaddq_u32(v2, v4);
                vst1q_u32(dp.add(i), v0);
                vst1q_u32(dp.add(i + 4), v1);
                vst1q_u32(dp.add(i + 8), v2);
                vst1q_u32(dp.add(i + 12), v3);
                v0 = vaddq_u32(v3, v4);
                i += 16;
            }
            while i + 4 <= n {
                vst1q_u32(dp.add(i), v0);
                v0 = vaddq_u32(v0, v4);
                i += 4;
            }
        }
        while i < n {
            dst[i] = start.wrapping_add(i as u32);
            i += 1;
        }
        return;
    }
    for (i, d) in dst.iter_mut().enumerate() {
        *d = start.wrapping_add(i as u32);
    }
}

/// Copies `src` heads into `dst`, returning `(bitwise_or_of_all_heads, any_outer_attr)` where an outer `ATTR` satisfies
/// `(h & 0x1_FFFF) == attr_k` (NEON-vectorized on AArch64 so clean body/expr runs touch `head` once at DRAM speed).
#[inline]
fn copy_heads_scan_attr(dst: &mut [u32], src: &[u32], attr_k: u32) -> (u32, bool) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: NEON is standard on aarch64; loop bounds guarantee all 4-lane loads/stores stay in `0..n`.
        let (mut or_acc, mut any_attr) = unsafe {
            let v_mask = vdupq_n_u32(0x1_FFFF);
            let v_attr = vdupq_n_u32(attr_k);
            let mut v_or = vdupq_n_u32(0);
            let mut v_hit = vdupq_n_u32(0);
            while i + 16 <= n {
                let h0 = vld1q_u32(sp.add(i));
                let h1 = vld1q_u32(sp.add(i + 4));
                let h2 = vld1q_u32(sp.add(i + 8));
                let h3 = vld1q_u32(sp.add(i + 12));
                vst1q_u32(dp.add(i), h0);
                vst1q_u32(dp.add(i + 4), h1);
                vst1q_u32(dp.add(i + 8), h2);
                vst1q_u32(dp.add(i + 12), h3);
                v_or = vorrq_u32(v_or, vorrq_u32(vorrq_u32(h0, h1), vorrq_u32(h2, h3)));
                let m0 = vceqq_u32(vandq_u32(h0, v_mask), v_attr);
                let m1 = vceqq_u32(vandq_u32(h1, v_mask), v_attr);
                let m2 = vceqq_u32(vandq_u32(h2, v_mask), v_attr);
                let m3 = vceqq_u32(vandq_u32(h3, v_mask), v_attr);
                v_hit = vorrq_u32(v_hit, vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3)));
                i += 16;
            }
            while i + 4 <= n {
                let h = vld1q_u32(sp.add(i));
                vst1q_u32(dp.add(i), h);
                v_or = vorrq_u32(v_or, h);
                v_hit = vorrq_u32(v_hit, vceqq_u32(vandq_u32(h, v_mask), v_attr));
                i += 4;
            }
            let lanes: [u32; 4] = std::mem::transmute(v_or);
            (lanes[0] | lanes[1] | lanes[2] | lanes[3], vmaxvq_u32(v_hit) != 0)
        };
        while i < n {
            let h = src[i];
            dst[i] = h;
            or_acc |= h;
            any_attr |= (h & 0x1_FFFF) == attr_k;
            i += 1;
        }
        return (or_acc, any_attr);
    }
    let mut or_acc = 0u32;
    let mut any_attr = false;
    for (dh, &h) in dst.iter_mut().zip(src) {
        *dh = h;
        or_acc |= h;
        any_attr |= (h & 0x1_FFFF) == attr_k;
    }
    (or_acc, any_attr)
}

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
                    copy_shifted_parents(std::slice::from_raw_parts_mut(d1.add(at), rem), &a.parent[o0..o1], par_shift);
                    fill_iota_u32(std::slice::from_raw_parts_mut(d6.add(at), rem), o0 as u32);
                    // Fuse `a.head[o0..o1]` copy with `head_or` / outer-`ATTR` detection in one NEON pass so ~97%
                    // of clean body/expression subtrees touch `a.head` once and skip `cfg_attr` checks.
                    let src_head = &a.head[o0..o1];
                    let dst_head = std::slice::from_raw_parts_mut(d0.add(at), rem);
                    let (run_or, any_attr) = copy_heads_scan_attr(dst_head, src_head, ATTR_K);
                    head_or |= run_or;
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
pub(super) fn head_paths(head: &[u32], size: &[u32], flags: &[u32], leaves: &[u32], base: u32) -> (usize, Vec<u32>) {
    use concorde_syntax::ast::{CONST_INIT, FN_BODY, TRAIT_BOUND, TY_PATH};
    if leaves.is_empty() {
        return (0, Vec::new());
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
            if kd == FN_BODY || kd == CONST_INIT {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave134_neon_clean_run_helpers_bit_exact() {
        const ATTR_K: u32 = k::ATTR as u32;
        for len in 0..=67usize {
            let src_p: Vec<u32> = (0..len as u32).map(|i| i.wrapping_mul(2654435761) ^ 0xDEAD_BEEF).collect();
            let shift = 0xFFFF_FF80u32.wrapping_add(len as u32);
            let mut got_p = vec![0u32; len];
            copy_shifted_parents(&mut got_p, &src_p, shift);
            let exp_p: Vec<u32> = src_p.iter().map(|&x| x.wrapping_add(shift)).collect();
            assert_eq!(got_p, exp_p, "copy_shifted_parents mismatch at len={len}");

            let start = 0xFFFF_FFF0u32.wrapping_add(len as u32);
            let mut got_i = vec![0u32; len];
            fill_iota_u32(&mut got_i, start);
            let exp_i: Vec<u32> = (0..len as u32).map(|i| start.wrapping_add(i)).collect();
            assert_eq!(got_i, exp_i, "fill_iota_u32 mismatch at len={len}");

            // Clean heads without outer ATTR (inner ATTR has bit 16 set so `(h & 0x1_FFFF) != ATTR_K`).
            let mut src_h: Vec<u32> = (0..len as u32)
                .map(|i| {
                    let v = (i << 17) | ((i % 7) + 1);
                    if (v & 0x1_FFFF) == ATTR_K { v | (1 << 16) } else { v }
                })
                .collect();
            let mut got_h = vec![0u32; len];
            let (or_clean, any_clean) = copy_heads_scan_attr(&mut got_h, &src_h, ATTR_K);
            assert_eq!(got_h, src_h);
            assert_eq!(or_clean, src_h.iter().copied().fold(0u32, |a, b| a | b));
            assert!(!any_clean, "false ATTR positive at len={len}");

            // Place an outer ATTR at the last position (tests tail & every lane mod 16).
            if len > 0 {
                let pos = len - 1;
                src_h[pos] = (0xA5A0 << 16) | ATTR_K;
                let (or_hit, any_hit) = copy_heads_scan_attr(&mut got_h, &src_h, ATTR_K);
                assert_eq!(got_h, src_h);
                assert_eq!(or_hit, src_h.iter().copied().fold(0u32, |a, b| a | b));
                assert!(any_hit, "missed ATTR at pos={pos}, len={len}");
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn wave143_dirty_block_clean_16_exact_across_all_lanes_and_flags() {
        let mut heads = [(0xBEEFu32 << 16) | (k::E_LIT as u32); 16];
        let mut deads = [0u8; 16];
        let mut sizes = [1u32; 16];
        assert!(dirty_block_clean_16(&heads, &deads, &sizes, 0, &DIRTY_TBL_BASE));
        assert!(dirty_block_clean_16(&heads, &deads, &sizes, 0, &DIRTY_TBL_BODY));

        // Dead byte in any lane triggers dirty.
        for lane in 0..16 {
            deads[lane] = 1;
            assert!(!dirty_block_clean_16(&heads, &deads, &sizes, 0, &DIRTY_TBL_BASE));
            deads[lane] = 0;
        }
        // Zero size in any lane triggers dirty.
        for lane in 0..16 {
            sizes[lane] = 0;
            assert!(!dirty_block_clean_16(&heads, &deads, &sizes, 0, &DIRTY_TBL_BASE));
            sizes[lane] = 1;
        }
        // Every kind `0..=255` + overflow kinds matches `DIRTY_KIND_MASK` (+ `FN_BODY`/`CONST_INIT` for `BODY`).
        for kd in (0u32..=255).chain([256, 300, 65535]) {
            let in_base = kd < 256 && (DIRTY_KIND_MASK[(kd >> 6) as usize] & (1u64 << (kd & 63))) != 0;
            let in_body = in_base || kd == k::FN_BODY as u32 || kd == concorde_syntax::ast::CONST_INIT as u32;
            let lane = (kd as usize) & 15;
            let prev = heads[lane];
            heads[lane] = (0xCAFEu32 << 16) | kd;
            assert_eq!(dirty_block_clean_16(&heads, &deads, &sizes, 0, &DIRTY_TBL_BASE), !in_base, "base kd={kd}");
            assert_eq!(dirty_block_clean_16(&heads, &deads, &sizes, 0, &DIRTY_TBL_BODY), !in_body, "body kd={kd}");
            heads[lane] = prev;
        }
    }
}
