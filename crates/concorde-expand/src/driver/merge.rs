//! Merging a parsed segment into the arena and scanning it, on all cores: the segment is appended column by column
//! in parallel chunks, then `#[cfg]` is evaluated on every attribute (chunks collect the subtrees to strip) and
//! the nodes are classified (chunks collect macro definitions, invocations, derives and `mod name;` declarations).
//! Events are applied serially in node order, so the result is the one a single pass would give.

use super::defs::MacroDecl;
use super::jobs::SyncSlotPtr;
use super::*;
use crate::arena::{Seg, k};
use crate::cfg::CfgCx;
use crate::program::Program;
use concorde_cpu::RawSlice;

/// Nodes per chunk of the parallel passes.
const CHUNK: usize = 4096;
/// Fewer chunks than this are scanned on the calling thread.
const PAR_CHUNKS: usize = 2;

/// Subtrees stripped by `#[cfg]` (node ranges), diagnostics, classified events, `EXTERN_CRATE`/`USE_TREE`
/// candidates, attribute-macro `k::ATTR` candidates, and the attributes set aside (`unknown.rs`) for one chunk.
type ScanResult = (Vec<(u32, u32)>, Vec<Diag>, Vec<(u32, Ev)>, Vec<u32>, Vec<u32>, Vec<u32>);

#[derive(Clone, Copy)]
enum Ev {
    Macro,
    Call,
    Body,
    Derive,
    Link,
    /// A parenthesized node that is an invisible group (`F_PAREN_INVISIBLE`).
    Invis,
    /// A semantic attribute whose `= ...!(...)` value contains a macro call pending eager expansion.
    AttrVal,
}

/// Copies `src` into `dst`, adding `delta` (wrapping) to each element (NEON-vectorized on AArch64).
#[inline]
pub fn copy_add_u32(dst: &mut [u32], src: &[u32], delta: u32) {
    debug_assert_eq!(dst.len(), src.len());
    if delta == 0 {
        dst.copy_from_slice(src);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: NEON is standard on aarch64; loop bounds keep all 4-lane loads/stores in `0..n`.
        unsafe {
            let v_d = vdupq_n_u32(delta);
            while i + 16 <= n {
                vst1q_u32(dp.add(i), vaddq_u32(vld1q_u32(sp.add(i)), v_d));
                vst1q_u32(dp.add(i + 4), vaddq_u32(vld1q_u32(sp.add(i + 4)), v_d));
                vst1q_u32(dp.add(i + 8), vaddq_u32(vld1q_u32(sp.add(i + 8)), v_d));
                vst1q_u32(dp.add(i + 12), vaddq_u32(vld1q_u32(sp.add(i + 12)), v_d));
                i += 16;
            }
            while i + 4 <= n {
                vst1q_u32(dp.add(i), vaddq_u32(vld1q_u32(sp.add(i)), v_d));
                i += 4;
            }
        }
        while i < n {
            dst[i] = src[i].wrapping_add(delta);
            i += 1;
        }
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = s.wrapping_add(delta);
    }
}

/// Copies `src` parents into `dst`, mapping `NONE -> root_parent` and `p -> p.wrapping_add(base)` (NEON-vectorized).
#[inline]
pub fn copy_shift_parents_u32(dst: &mut [u32], src: &[u32], base: u32, root_parent: u32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: NEON is standard on aarch64; loop bounds keep all 4-lane loads/stores in `0..n`.
        unsafe {
            let v_none = vdupq_n_u32(NONE);
            let v_root = vdupq_n_u32(root_parent);
            let v_base = vdupq_n_u32(base);
            while i + 16 <= n {
                for off in (0..16).step_by(4) {
                    let p = vld1q_u32(sp.add(i + off));
                    let is_none = vceqq_u32(p, v_none);
                    let shifted = vaddq_u32(p, v_base);
                    vst1q_u32(dp.add(i + off), vbslq_u32(is_none, v_root, shifted));
                }
                i += 16;
            }
            while i + 4 <= n {
                let p = vld1q_u32(sp.add(i));
                let is_none = vceqq_u32(p, v_none);
                let shifted = vaddq_u32(p, v_base);
                vst1q_u32(dp.add(i), vbslq_u32(is_none, v_root, shifted));
                i += 4;
            }
        }
        while i < n {
            let p = src[i];
            dst[i] = if p == NONE { root_parent } else { p.wrapping_add(base) };
            i += 1;
        }
        return;
    }
    for (d, &p) in dst.iter_mut().zip(src) {
        *d = if p == NONE { root_parent } else { p.wrapping_add(base) };
    }
}

/// Like [`copy_shift_parents_u32`], also pushing `(node_base + i) as u32` into `roots` for every lane where
/// `src[i] == NONE` (16-lane NEON fast skip when no root occurs in the block).
#[inline]
pub fn copy_shift_parents_roots_u32(
    dst: &mut [u32],
    src: &[u32],
    base: u32,
    root_parent: u32,
    node_base: usize,
    roots: &mut Vec<u32>,
) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        let n = src.len();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: NEON is standard on aarch64; loop bounds keep all 4-lane loads/stores in `0..n`.
        unsafe {
            let v_none = vdupq_n_u32(NONE);
            let v_root = vdupq_n_u32(root_parent);
            let v_base = vdupq_n_u32(base);
            while i + 16 <= n {
                let p0 = vld1q_u32(sp.add(i));
                let m0 = vceqq_u32(p0, v_none);
                vst1q_u32(dp.add(i), vbslq_u32(m0, v_root, vaddq_u32(p0, v_base)));
                let p1 = vld1q_u32(sp.add(i + 4));
                let m1 = vceqq_u32(p1, v_none);
                vst1q_u32(dp.add(i + 4), vbslq_u32(m1, v_root, vaddq_u32(p1, v_base)));
                let p2 = vld1q_u32(sp.add(i + 8));
                let m2 = vceqq_u32(p2, v_none);
                vst1q_u32(dp.add(i + 8), vbslq_u32(m2, v_root, vaddq_u32(p2, v_base)));
                let p3 = vld1q_u32(sp.add(i + 12));
                let m3 = vceqq_u32(p3, v_none);
                vst1q_u32(dp.add(i + 12), vbslq_u32(m3, v_root, vaddq_u32(p3, v_base)));
                let any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
                if vmaxvq_u32(any) != 0 {
                    for k in 0..16 {
                        if *sp.add(i + k) == NONE {
                            roots.push((node_base + i + k) as u32);
                        }
                    }
                }
                i += 16;
            }
            while i + 4 <= n {
                let p = vld1q_u32(sp.add(i));
                let m = vceqq_u32(p, v_none);
                vst1q_u32(dp.add(i), vbslq_u32(m, v_root, vaddq_u32(p, v_base)));
                if vmaxvq_u32(m) != 0 {
                    for k in 0..4 {
                        if *sp.add(i + k) == NONE {
                            roots.push((node_base + i + k) as u32);
                        }
                    }
                }
                i += 4;
            }
        }
        while i < n {
            let p = src[i];
            if p == NONE {
                dst[i] = root_parent;
                roots.push((node_base + i) as u32);
            } else {
                dst[i] = p.wrapping_add(base);
            }
            i += 1;
        }
        return;
    }
    for (i, (d, &p)) in dst.iter_mut().zip(src).enumerate() {
        if p == NONE {
            *d = root_parent;
            roots.push((node_base + i) as u32);
        } else {
            *d = p.wrapping_add(base);
        }
    }
}

/// Copies `payload` into `dst`, adding `tok_base` wherever `Arena::payload_is_token_of(head, payload)` holds
/// (NEON-vectorized on AArch64 for full DRAM bandwidth across body/macro arena merges).
#[inline]
pub fn copy_rebase_payload_u32(dst: &mut [u32], heads: &[u32], payload: &[u32], tok_base: u32) {
    debug_assert_eq!(dst.len(), heads.len());
    debug_assert_eq!(dst.len(), payload.len());
    if tok_base == 0 {
        dst.copy_from_slice(payload);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if concorde_cpu::Capabilities::global().has_neon() {
        use std::arch::aarch64::*;
        let n = payload.len();
        let hp = heads.as_ptr();
        let pp = payload.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut i = 0usize;
        // SAFETY: NEON is standard on aarch64; loop bounds keep all 4-lane loads/stores in `0..n`.
        unsafe {
            let v_kmask = vdupq_n_u32(0xFFFF);
            let v_lit = vdupq_n_u32(k::E_LIT as u32);
            let v_tup = vdupq_n_u32(k::E_TUPLE_FIELD as u32);
            let v_abi = vdupq_n_u32(k::ABI as u32);
            let v_fi_mask = vdupq_n_u32((2u32 << 16) | 0xFFFF);
            let v_fi_val = vdupq_n_u32((2u32 << 16) | (k::E_FIELD_INIT as u32));
            let v_none = vdupq_n_u32(NONE);
            let v_tb = vdupq_n_u32(tok_base);
            while i + 16 <= n {
                for off in (0..16).step_by(4) {
                    let h = vld1q_u32(hp.add(i + off));
                    let pl = vld1q_u32(pp.add(i + off));
                    let kd = vandq_u32(h, v_kmask);
                    let m_lta = vorrq_u32(vorrq_u32(vceqq_u32(kd, v_lit), vceqq_u32(kd, v_tup)), vceqq_u32(kd, v_abi));
                    let m_lta_nn = vbicq_u32(m_lta, vceqq_u32(pl, v_none));
                    let m_fi = vceqq_u32(vandq_u32(h, v_fi_mask), v_fi_val);
                    let mask = vorrq_u32(m_lta_nn, m_fi);
                    vst1q_u32(dp.add(i + off), vaddq_u32(pl, vandq_u32(mask, v_tb)));
                }
                i += 16;
            }
            while i + 4 <= n {
                let h = vld1q_u32(hp.add(i));
                let pl = vld1q_u32(pp.add(i));
                let kd = vandq_u32(h, v_kmask);
                let m_lta = vorrq_u32(vorrq_u32(vceqq_u32(kd, v_lit), vceqq_u32(kd, v_tup)), vceqq_u32(kd, v_abi));
                let m_lta_nn = vbicq_u32(m_lta, vceqq_u32(pl, v_none));
                let m_fi = vceqq_u32(vandq_u32(h, v_fi_mask), v_fi_val);
                let mask = vorrq_u32(m_lta_nn, m_fi);
                vst1q_u32(dp.add(i), vaddq_u32(pl, vandq_u32(mask, v_tb)));
                i += 4;
            }
        }
        while i < n {
            let pl = payload[i];
            dst[i] = pl.wrapping_add(if Arena::payload_is_token_of(heads[i], pl) { tok_base } else { 0 });
            i += 1;
        }
        return;
    }
    for ((&h, &pl), d) in heads.iter().zip(payload).zip(dst.iter_mut()) {
        *d = pl.wrapping_add(if Arena::payload_is_token_of(h, pl) { tok_base } else { 0 });
    }
}

impl Expander {
    /// Appends `seg` (parsed from a token slice starting at global token `tok_base`) to the arena and returns the
    /// index of its first node. Roots get `root_parent`.
    pub(crate) fn append_parsed(&mut self, seg: Seg<'_>, tok_base: u32, root_parent: u32) -> usize {
        self.append_parsed_inner(seg, tok_base, root_parent, false).0
    }

    /// Appends `seg` (parsed from a token slice starting at global token `tok_base`) to the arena and returns
    /// `(first node index, root nodes where seg.parent == NONE)`, avoiding a second pass over `arena.parent` in
    /// `roots_from`. Roots get `root_parent`.
    pub(crate) fn append_parsed_roots(&mut self, seg: Seg<'_>, tok_base: u32, root_parent: u32) -> (usize, Vec<u32>) {
        self.append_parsed_inner(seg, tok_base, root_parent, true)
    }

    fn append_parsed_inner(
        &mut self,
        seg: Seg<'_>,
        tok_base: u32,
        root_parent: u32,
        collect_roots: bool,
    ) -> (usize, Vec<u32>) {
        let base = self.arena.len();
        let n = seg.len();
        if n < 2 * CHUNK {
            let base32 = base as u32;
            let a = &mut self.arena;
            a.head.extend_from_slice(seg.head);
            a.size.extend_from_slice(seg.size);
            a.parent.reserve(n);
            a.tok_lo.reserve(n);
            a.tok_hi.reserve(n);
            a.payload.reserve(n);
            let mut roots = Vec::new();
            // SAFETY: capacity was reserved for `n` elements in each column; every slot in `base..base + n` is written.
            unsafe {
                let p_dst = std::slice::from_raw_parts_mut(a.parent.as_mut_ptr().add(base), n);
                if collect_roots {
                    copy_shift_parents_roots_u32(p_dst, seg.parent, base32, root_parent, base, &mut roots);
                } else {
                    copy_shift_parents_u32(p_dst, seg.parent, base32, root_parent);
                }
                copy_add_u32(std::slice::from_raw_parts_mut(a.tok_lo.as_mut_ptr().add(base), n), seg.tok_lo, tok_base);
                copy_add_u32(std::slice::from_raw_parts_mut(a.tok_hi.as_mut_ptr().add(base), n), seg.tok_hi, tok_base);
                copy_rebase_payload_u32(
                    std::slice::from_raw_parts_mut(a.payload.as_mut_ptr().add(base), n),
                    seg.head,
                    seg.payload,
                    tok_base,
                );
                a.parent.set_len(base + n);
                a.tok_lo.set_len(base + n);
                a.tok_hi.set_len(base + n);
                a.payload.set_len(base + n);
            }
            return (base, roots);
        }
        let a = &mut self.arena;
        let cols = [&mut a.head, &mut a.parent, &mut a.size, &mut a.tok_lo, &mut a.tok_hi, &mut a.payload];
        // SAFETY: capacity was reserved; chunks write disjoint ranges of the spare capacity.
        let [head, parent, size, tok_lo, tok_hi, payload] = cols.map(|v| {
            v.reserve(n);
            RawSlice::new(unsafe { v.as_mut_ptr().add(base) }, n)
        });
        let n_chunks = n.div_ceil(CHUNK);
        let mut chunk_roots: Vec<Vec<u32>> = if collect_roots { vec![vec![]; n_chunks] } else { vec![] };
        let root_ptr = SyncSlotPtr::new(chunk_roots.as_mut_ptr());
        self.pool.for_each_claimed(n_chunks, 0, |c| {
            let lo = c * CHUNK;
            let hi = (lo + CHUNK).min(n);
            let base32 = base as u32;
            let mut local_roots = vec![];
            // SAFETY: chunk `lo..hi` of each destination column and slot `c` of `chunk_roots` belong to this worker.
            unsafe {
                head.slice_mut(lo, hi).copy_from_slice(&seg.head[lo..hi]);
                size.slice_mut(lo, hi).copy_from_slice(&seg.size[lo..hi]);
                copy_add_u32(tok_lo.slice_mut(lo, hi), &seg.tok_lo[lo..hi], tok_base);
                copy_add_u32(tok_hi.slice_mut(lo, hi), &seg.tok_hi[lo..hi], tok_base);
                if collect_roots {
                    copy_shift_parents_roots_u32(
                        parent.slice_mut(lo, hi),
                        &seg.parent[lo..hi],
                        base32,
                        root_parent,
                        base + lo,
                        &mut local_roots,
                    );
                } else {
                    copy_shift_parents_u32(parent.slice_mut(lo, hi), &seg.parent[lo..hi], base32, root_parent);
                }
                copy_rebase_payload_u32(payload.slice_mut(lo, hi), &seg.head[lo..hi], &seg.payload[lo..hi], tok_base);
                if collect_roots {
                    root_ptr.write(c, local_roots);
                }
            }
        });
        let a = &mut self.arena;
        // SAFETY: every node of `base..base + n` was written.
        unsafe {
            for v in [&mut a.head, &mut a.parent, &mut a.size, &mut a.tok_lo, &mut a.tok_hi, &mut a.payload] {
                v.set_len(base + n);
            }
        }
        let roots = if collect_roots {
            let total_roots: usize = chunk_roots.iter().map(Vec::len).sum();
            let mut out = Vec::with_capacity(total_roots);
            for v in chunk_roots {
                out.extend_from_slice(&v);
            }
            out
        } else {
            vec![]
        };
        (base, roots)
    }

    /// Applies `#[cfg]` to and scans the node ranges (whole subtrees), then, repeatedly, the files that `mod name;`
    /// declarations in them linked.
    pub(crate) fn kill_scan(&mut self, ranges: Vec<(usize, usize)>) {
        let mut ranges = ranges;
        let mut all_chunks: Vec<(usize, usize)> = vec![];
        let mut attr_cands: Vec<u32> = vec![];
        let check_attrs = self.any_attr_names();
        // Pre-resolve the 6 semantic attribute-value symbol IDs once per `kill_scan` so `scan_chunk` avoids
        // `syms.text()` pointer chases on hundreds of thousands of `#[doc]`/`#[cfg]`/`#[allow]` attributes.
        let attr_val_syms: [u32; 6] = [
            self.syms.peek(&self.src, b"link_name").unwrap_or(NONE),
            self.syms.peek(&self.src, b"export_name").unwrap_or(NONE),
            self.syms.peek(&self.src, b"link_section").unwrap_or(NONE),
            self.syms.peek(&self.src, b"path").unwrap_or(NONE),
            concorde_lex::sym::KW_UNSAFE,
            self.names.cfg_attr,
        ];
        let mut macro_nodes: Vec<u32> = vec![];
        // Only an all-crate-root scan covers the whole arena: on a restored snapshot (`--std-pack`), `renames` starts
        // empty while `start_crates` scans only newly appended user roots, so normal `prescan_uses` must still cover
        // the precompiled prefix (including std macro re-exports like `thread_local!`).
        let initial_scan = ranges.len() == self.crates.len()
            && ranges.iter().zip(&self.crates).all(|(&(lo, _), c)| lo == c.root as usize)
            && self.renames_upto_is_zero();
        let mut initial_uses: Vec<u32> = vec![];
        let mut linked_wave = false;
        while !ranges.is_empty() {
            self.dead.resize(self.arena.len(), 0);
            let mut chunks: Vec<(usize, usize)> = vec![];
            for &(lo, hi) in &ranges {
                let mut a = lo;
                while a < hi {
                    chunks.push((a, (a + CHUNK).min(hi)));
                    a += CHUNK;
                }
            }
            let n = chunks.len();
            let total_nodes: usize = ranges.iter().map(|&(lo, hi)| hi - lo).sum();
            // Fused cfg + classify + use-prescan + attr-candidate pass: one memory sweep over the arena chunks. Any
            // events whose nodes (or derive attributes) are killed by this wave's `#[cfg]` results are filtered after
            // `self.dead` updates.
            let collect_uses = initial_scan || (!linked_wave && ranges.len() == 1);
            let results: Vec<ScanResult> = if n < PAR_CHUNKS || total_nodes < PAR_CHUNKS * CHUNK {
                chunks
                    .iter()
                    .map(|&(lo, hi)| self.scan_chunk(lo, hi, collect_uses, check_attrs, &attr_val_syms))
                    .collect()
            } else {
                self.par_map_blocks(n, 1, 256, |c| {
                    self.scan_chunk(chunks[c].0, chunks[c].1, collect_uses, check_attrs, &attr_val_syms)
                })
            };
            let mut any_kills = false;
            let (mut evs, uses): (Vec<(u32, Ev)>, Vec<u32>) = if results.len() == 1 {
                let (ks, ds, es, us, ac, odd) = results.into_iter().next().unwrap();
                if !ks.is_empty() {
                    any_kills = true;
                    let len = self.dead.len();
                    for (a, b) in ks {
                        let a = (a as usize).min(len);
                        self.dead[a..(b as usize).clamp(a, len)].fill(1);
                    }
                }
                self.diags.extend(ds);
                self.odd_attrs.found.extend(odd);
                if check_attrs {
                    attr_cands.extend(ac);
                }
                (es, if collect_uses { us } else { Vec::new() })
            } else {
                let (mut n_evs, mut n_uses, mut n_ac) = (0usize, 0usize, 0usize);
                for (_, _, es, us, ac, _) in &results {
                    n_evs += es.len();
                    if collect_uses {
                        n_uses += us.len();
                    }
                    if check_attrs {
                        n_ac += ac.len();
                    }
                }
                let mut evs: Vec<(u32, Ev)> = Vec::with_capacity(n_evs);
                let mut uses: Vec<u32> = Vec::with_capacity(n_uses);
                if check_attrs && n_ac > 0 {
                    attr_cands.reserve(n_ac);
                }
                for (ks, ds, es, us, ac, odd) in results {
                    if !ks.is_empty() {
                        any_kills = true;
                        // Clamped: after a parse error (which the front stops at once the round ends) a size may be off,
                        // even wrap.
                        let len = self.dead.len();
                        for (a, b) in ks {
                            let a = (a as usize).min(len);
                            self.dead[a..(b as usize).clamp(a, len)].fill(1);
                        }
                    }
                    self.diags.extend(ds);
                    self.odd_attrs.found.extend(odd);
                    evs.extend(es);
                    if collect_uses {
                        uses.extend(us);
                    }
                    if check_attrs {
                        attr_cands.extend(ac);
                    }
                }
                (evs, uses)
            };
            if initial_scan {
                initial_uses.extend(uses);
            } else if collect_uses {
                let (lo, hi) = ranges[0];
                if !uses.is_empty() {
                    self.bump_item_epoch();
                }
                self.record_scanned_uses(lo, hi, uses);
            }
            if linked_wave && !initial_scan {
                self.note_linked_uses(&ranges);
                self.bump_item_epoch();
            }
            if any_kills {
                self.bump_item_epoch();
                evs.retain(|&(i, ev)| {
                    self.dead[i as usize] == 0 && (!matches!(ev, Ev::Derive) || self.has_derive(i as usize))
                });
            }
            let held_from = self.pm.as_ref().map_or(u16::MAX, |p| p.held_from);
            let mut item_ev = false;
            for (i, ev) in evs {
                match ev {
                    Ev::Macro => {
                        macro_nodes.push(i);
                        item_ev = true;
                    }
                    // A call that was expanded already (chained, see `chain.rs`) has its expansion attached.
                    Ev::Call => {
                        if !self.exp_of.contains_key(&i) {
                            if held_from != u16::MAX && self.crate_of(i) >= held_from {
                                self.pm.as_mut().unwrap().held_calls.push(i);
                            } else {
                                self.pending.push(i);
                                item_ev = true;
                            }
                        }
                    }
                    Ev::Body => self.body_pending.push(i),
                    Ev::Derive => {
                        if held_from != u16::MAX && self.crate_of(i) >= held_from {
                            self.pm.as_mut().unwrap().held_derives.push(i);
                        } else {
                            self.derive_pending.push(i);
                            item_ev = true;
                        }
                    }
                    Ev::Link => {
                        self.link_mod(i as usize);
                        item_ev = true;
                    }
                    Ev::Invis => self.arena.head[i as usize] |= crate::arena::F_PAREN_INVISIBLE << 16,
                    Ev::AttrVal => {
                        self.attr_value_pending.push(i);
                        item_ev = true;
                    }
                }
            }
            if item_ev {
                self.bump_item_epoch();
            }
            all_chunks.extend_from_slice(&chunks);
            ranges = std::mem::take(&mut self.linked)
                .into_iter()
                .map(|f| (f as usize, self.arena.end(f as usize)))
                .collect();
            linked_wave = true;
        }
        if initial_scan {
            if !initial_uses.is_empty() {
                self.bump_item_epoch();
            }
            self.record_initial_uses(self.arena.len(), initial_uses);
        }
        // Compile all macro definitions discovered across every wave in one parallel batch (before `attr_scan`),
        // committing them in exact wave/node order.
        if !macro_nodes.is_empty() {
            let decls: Vec<MacroDecl> = macro_nodes
                .into_iter()
                .filter(|&n| self.dead[n as usize] == 0)
                .filter_map(|n| self.macro_decl(n as usize))
                .collect();
            let to_compile: Vec<&MacroDecl> = decls.iter().collect();
            let compiled = self.compile_decls(&to_compile);
            for (d, r) in decls.into_iter().zip(compiled) {
                self.commit_macro(d, r);
            }
        }
        // Scan attribute macros after all reachable submodule files have been linked and cfg-evaluated, so
        // `resolve_path` / `with_renames` never scans unlinked preloaded files. When no new `macro_attr` rules or
        // `use`/`mod`/`extern crate` items arrived in this wave, inspect only the matching `k::ATTR` candidates
        // collected during `scan_chunk`.
        if self.any_attr_names() {
            let (mod_rev, block_anchors) = self.take_attr_scan_state();
            if self.attr_rule_names.len() != self.attr_names_scanned
                || mod_rev != self.attr_uses_rev
                || !check_attrs
            {
                self.attr_scan(&all_chunks);
            } else {
                self.attr_scan_cands(&attr_cands);
                if !block_anchors.is_empty() {
                    self.attr_scan_blocks(&block_anchors);
                }
            }
        }
    }

    /// Compiles the definitions, on the pool if there are enough of them.
    fn compile_decls(&self, decls: &[&MacroDecl]) -> Vec<Result<Program, crate::compile::CompileError>> {
        if decls.len() < 8 {
            decls.iter().map(|d| self.compile_decl(d)).collect()
        } else {
            self.par_map_blocks(decls.len(), 1, 256, |j| self.compile_decl(decls[j]))
        }
    }

    /// Fused `#[cfg]` evaluation, node classification, optional `EXTERN_CRATE`/`USE_TREE` collection, and optional
    /// attribute-macro candidate collection over `lo..hi`, in node order.
    fn scan_chunk(
        &self,
        lo: usize,
        hi: usize,
        collect_uses: bool,
        check_attrs: bool,
        attr_val_syms: &[u32; 6],
    ) -> ScanResult {
        let (mut kills, mut diags, mut evs, mut uses, mut attr_cands) = (vec![], vec![], vec![], vec![], vec![]);
        let mut odd = vec![];
        let a = &self.arena;
        // Consecutive `#[cfg]` attributes in an 8K-node chunk usually share an enclosing `FILE` or `MOD`; cache its
        // crate id to avoid walking to the crate root + hashing `root_crate` on every `#[cfg]`.
        let mut cached_anc = NONE;
        let mut cached_cr = 0usize;
        let mut crate_of_cached = |i: usize| -> usize {
            let mut anc = a.parent[i];
            while anc != NONE && !matches!(a.kind(anc as usize), k::FILE | k::MOD) {
                anc = a.parent[anc as usize];
            }
            if anc != NONE {
                if anc == cached_anc {
                    return cached_cr;
                }
                let cr = self.crate_of(anc) as usize;
                cached_anc = anc;
                cached_cr = cr;
                cr
            } else {
                self.crate_of(i as u32) as usize
            }
        };
        // Scan `a.head[lo..hi]` linearly first with a 256-bit kind bitmask (16 nodes at a time on AArch64 NEON) so ~96%
        // of expression/path/type nodes skip out before entering the `match` or touching `self.dead[i]`.
        const MASK_BASE: [u64; 4] = scan_kind_mask(false);
        const MASK_USES: [u64; 4] = scan_kind_mask(true);
        const TBL_BASE: [u8; 32] = mask_to_lut32(MASK_BASE);
        const TBL_USES: [u8; 32] = mask_to_lut32(MASK_USES);
        let mask = if collect_uses { &MASK_USES } else { &MASK_BASE };
        let tbl = if collect_uses { &TBL_USES } else { &TBL_BASE };
        let heads = &a.head[lo..hi];
        let len = heads.len();
        let neon = concorde_cpu::Capabilities::global().has_neon();
        let mut handle = |off: usize, h: u32, kd: u16| {
            match kd {
                k::ATTR => {
                    let i = lo + off;
                    if self.dead[i] != 0 {
                        return;
                    }
                    if check_attrs && self.attr_maybe_matches(i, |s| self.attr_name(s)) {
                        attr_cands.push(i as u32);
                    }
                    // A doc comment a `macro_rules!` call's arguments held, transcribed as the `#[doc = r".."]`
                    // attribute its matcher saw (`round::docs_as_attrs`; its `doc` spans the comment, whether the
                    // `#[..]` around it came from the call or from the macro's `#[$m]`): inert, and as a doc comment it
                    // made no node, so it is dropped again (an item of 150 such attributes ran the resolver's attribute
                    // scan out of fuel, and the front redid its resolution).
                    let p = a.payload[i];
                    if self.odd_attrs.odd(p) && self.odd_attrs.checks(crate_of_cached(i)) {
                        odd.push(i as u32);
                    }
                    if (a.tok_hi[i] as usize).saturating_sub(a.tok_lo[i] as usize) >= 9
                        && p != NONE
                        && attr_val_syms.contains(&p)
                    {
                        let (tlo, thi) = (a.tok_lo[i] as usize, (a.tok_hi[i] as usize).min(self.toks.len()));
                        let (mut has_eq, mut has_bang) = (false, false);
                        for k in tlo..thi {
                            if self.toks.kind[k] == kind::PUNCT {
                                if self.toks.aux[k] == b'=' as u32 {
                                    has_eq = true;
                                } else if self.toks.aux[k] == b'!' as u32 {
                                    has_bang = true;
                                }
                            }
                        }
                        if has_eq && has_bang {
                            evs.push((i as u32, Ev::AttrVal));
                        }
                    }
                    if p == self.names.doc && self.is_desugared_doc(self.attr_content(i).0) {
                        kills.push((i as u32, (i + a.size[i] as usize) as u32));
                    } else if (h >> 16) & 1 == 0
                        && (p == concorde_lex::sym::S_TEST
                            || (self.names.bench != NONE && p == self.names.bench)
                            || p == self.names.cfg_attr
                            || matches!(a.tok_hi[i].saturating_sub(a.tok_lo[i]), 13 | 15))
                        && {
                            let par = a.parent[i];
                            par != NONE && a.kind(par as usize) == k::FN
                        }
                        && self.test_attr_strips(i, crate_of_cached(i))
                    {
                        // Outside `cfg(test)`, `#[test]` and `#[bench]` remove their fn (rustc's `expand_test_or_bench`
                        // returns nothing unless the crate is built with `--test`): num-bigint's `#[test] fn
                        // test_u32_u128` calls a fn that only `cfg(test)` declares.
                        let item = a.parent[i];
                        kills.push((item, a.end(item as usize) as u32));
                    } else if p == self.names.cfg || p == self.names.cfg_attr {
                        let (clo, chi) = self.attr_content(i);
                        if chi > clo + 2 {
                            let cx = CfgCx { t: &self.toks, src: &self.src, syms: &self.syms };
                            let cr = crate_of_cached(i);
                            let res = if p == self.names.cfg {
                                if self.toks.flags[clo] & F_RAW == 0 && kind::is_open(self.toks.kind[clo + 1]) {
                                    cx.eval(&self.crates[cr].cfg, clo + 2, chi - 1)
                                } else {
                                    Ok(true)
                                }
                            } else {
                                self.eval_cfg_attr_cfgs(&cx, cr, clo, chi)
                            };
                            match res {
                                Ok(false) => {
                                    let (target, end) = self.cfg_target(i);
                                    // A false `#![cfg]` / `#![cfg_attr(..., cfg(...))]` of a crate root empties the
                                    // crate (rustc keeps the crate, without items or attributes); of a module file, it
                                    // removes the module.
                                    let crate_root =
                                        a.kind(target) == k::FILE && self.root_crate.contains_key(&(target as u32));
                                    kills.push((target as u32 + crate_root as u32, end as u32));
                                }
                                Ok(true) => {}
                                Err(e) => diags.push(Diag { node: i as u32, msg: format!("cfg: {}", e.0) }),
                            }
                        }
                    }
                }
                k::MACRO_RULES | k::MACRO2 => {
                    let i = lo + off;
                    if self.dead[i] == 0 {
                        evs.push((i as u32, Ev::Macro));
                    }
                }
                k::MACRO_CALL => {
                    let i = lo + off;
                    if self.dead[i] == 0 {
                        evs.push((i as u32, Ev::Call));
                    }
                }
                k::E_MACRO | k::STMT_MACRO | k::PAT_MACRO | k::TY_MACRO => {
                    let i = lo + off;
                    if self.dead[i] == 0 {
                        evs.push((i as u32, Ev::Body));
                    }
                }
                k::STRUCT | k::ENUM | k::UNION => {
                    let i = lo + off;
                    if self.dead[i] == 0 && self.has_derive(i) {
                        evs.push((i as u32, Ev::Derive));
                    }
                }
                k::MOD => {
                    let i = lo + off;
                    if self.dead[i] == 0 && !a.children(i).any(|c| a.kind(c) == k::ITEM_LIST) {
                        evs.push((i as u32, Ev::Link));
                    }
                    if collect_uses {
                        uses.push(i as u32);
                    }
                }
                k::E_PAREN | k::TY_PAREN => {
                    let i = lo + off;
                    if self.dead[i] == 0 && self.toks.flags[a.tok_lo[i] as usize] & F_INVIS != 0 {
                        evs.push((i as u32, Ev::Invis));
                    }
                }
                k::EXTERN_CRATE | super::scope::USE_TREE => {
                    if collect_uses {
                        uses.push((lo + off) as u32);
                    }
                }
                _ => {}
            }
        };
        let mut off = 0usize;
        #[cfg(target_arch = "aarch64")]
        if neon {
            while off + 16 <= len {
                let mut bits = scan_kind_hits_16(heads, off, tbl);
                while bits != 0 {
                    let tz = bits.trailing_zeros();
                    bits &= !(0xFu64 << tz);
                    let o = off + (tz >> 2) as usize;
                    let h = heads[o];
                    handle(o, h, (h & 0xFFFF) as u16);
                }
                off += 16;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        let _ = (neon, tbl);
        while off < len {
            let h = heads[off];
            let kd = (h & 0xFFFF) as u16;
            if kd < 256 && (mask[(kd >> 6) as usize] & (1u64 << (kd & 63))) != 0 {
                handle(off, h, kd);
            }
            off += 1;
        }
        (kills, diags, evs, uses, attr_cands, odd)
    }

    /// Whether token `t` is the `doc` of a doc comment written as an attribute (`desugar_docs`: its span is the
    /// comment's, where a written `doc` spans its three letters).
    fn is_desugared_doc(&self, t: usize) -> bool {
        if t >= self.toks.len() {
            return false;
        }
        let (lo, hi) = (self.toks.lo[t], self.toks.hi[t]);
        self.toks.kind[t] == kind::IDENT && hi > lo + 3 && {
            let s = self.src.text(lo, hi);
            s.starts_with(b"///") || s.starts_with(b"//!") || s.starts_with(b"/**") || s.starts_with(b"/*!")
        }
    }
}

const fn scan_kind_mask(collect_uses: bool) -> [u64; 4] {
    const BASE: &[u16] = &[
        k::ATTR,
        k::MACRO_RULES,
        k::MACRO2,
        k::MACRO_CALL,
        k::E_MACRO,
        k::STMT_MACRO,
        k::PAT_MACRO,
        k::TY_MACRO,
        k::STRUCT,
        k::ENUM,
        k::UNION,
        k::MOD,
        k::E_PAREN,
        k::TY_PAREN,
    ];
    let mut m = [0u64; 4];
    let mut i = 0;
    while i < BASE.len() {
        let kd = BASE[i] as usize;
        assert!(kd < 256);
        m[kd >> 6] |= 1u64 << (kd & 63);
        i += 1;
    }
    if collect_uses {
        let ex = k::EXTERN_CRATE as usize;
        let ut = super::scope::USE_TREE as usize;
        assert!(ex < 256 && ut < 256);
        m[ex >> 6] |= 1u64 << (ex & 63);
        m[ut >> 6] |= 1u64 << (ut & 63);
    }
    m
}

pub(super) const fn mask_to_lut32(m: [u64; 4]) -> [u8; 32] {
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

/// 64-bit nibble mask (4 bits per lane `0..16`) marking which of `heads[off..off + 16]` have a low-16-bit AST kind
/// present in the 256-bit `tbl` (`bit 255 == 0`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(super) fn scan_kind_hits_16(heads: &[u32], off: usize, tbl: &[u8; 32]) -> u64 {
    use std::arch::aarch64::*;
    const POW2: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 0, 0, 0, 0, 0, 0, 0, 0];
    // SAFETY: caller guarantees `off + 16 <= heads.len()` and NEON is verified.
    unsafe {
        let p = heads.as_ptr().add(off);
        let lo0 = vcombine_u16(vmovn_u32(vld1q_u32(p)), vmovn_u32(vld1q_u32(p.add(4))));
        let lo1 = vcombine_u16(vmovn_u32(vld1q_u32(p.add(8))), vmovn_u32(vld1q_u32(p.add(12))));
        let kd8 = vcombine_u8(vqmovn_u16(lo0), vqmovn_u16(lo1));
        let lut = uint8x16x2_t(vld1q_u8(tbl.as_ptr()), vld1q_u8(tbl.as_ptr().add(16)));
        let byte = vqtbl2q_u8(lut, vshrq_n_u8::<3>(kd8));
        let bit = vqtbl1q_u8(vld1q_u8(POW2.as_ptr()), vandq_u8(kd8, vdupq_n_u8(7)));
        let hit = vtstq_u8(byte, bit);
        vget_lane_u64::<0>(vreinterpret_u64_u8(vshrn_n_u16::<4>(vreinterpretq_u16_u8(hit))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn wave143_scan_kind_hits_16_exact_across_all_kinds_and_lanes() {
        for collect_uses in [false, true] {
            let mask = scan_kind_mask(collect_uses);
            let tbl = mask_to_lut32(mask);
            let mut heads = [0u32; 16];
            for kd in (0u32..=255).chain([256, 300, 1024, 65535]) {
                let want = kd < 256 && (mask[(kd >> 6) as usize] & (1u64 << (kd & 63))) != 0;
                for lane in 0..16usize {
                    heads.fill((0xBEEFu32 << 16) | (k::E_LIT as u32));
                    heads[lane] = (0xCAFEu32 << 16) | kd;
                    let bits = scan_kind_hits_16(&heads, 0, &tbl);
                    let expected = if want { 0xFu64 << (lane * 4) } else { 0 };
                    assert_eq!(bits, expected, "uses={collect_uses} kd={kd} lane={lane}");
                }
            }
        }
    }

    #[test]
    fn wave135_neon_append_parsed_helpers_bit_exact() {
        let kinds: [u32; 8] = [
            k::E_LIT as u32,
            k::E_TUPLE_FIELD as u32,
            k::ABI as u32,
            (2u32 << 16) | (k::E_FIELD_INIT as u32),
            k::E_FIELD_INIT as u32,
            (1u32 << 16) | (k::E_FIELD_INIT as u32),
            k::FN as u32,
            (0xFFFFu32 << 16) | (k::E_LIT as u32),
        ];
        for len in 0..=67usize {
            let src_t: Vec<u32> = (0..len as u32).map(|i| i.wrapping_mul(1_000_003)).collect();
            let mut got_t = vec![0u32; len];
            copy_add_u32(&mut got_t, &src_t, 777_777);
            let exp_t: Vec<u32> = src_t.iter().map(|&x| x.wrapping_add(777_777)).collect();
            assert_eq!(got_t, exp_t, "copy_add_u32 mismatch at len={len}");

            let src_p: Vec<u32> = (0..len as u32).map(|i| if i % 5 == 0 { NONE } else { i * 3 }).collect();
            let mut got_p = vec![0u32; len];
            copy_shift_parents_u32(&mut got_p, &src_p, 100_000, 999);
            let exp_p: Vec<u32> =
                src_p.iter().map(|&p| if p == NONE { 999 } else { p.wrapping_add(100_000) }).collect();
            assert_eq!(got_p, exp_p, "copy_shift_parents_u32 mismatch at len={len}");

            let mut got_pr = vec![0u32; len];
            let mut got_roots = Vec::new();
            copy_shift_parents_roots_u32(&mut got_pr, &src_p, 100_000, 999, 500, &mut got_roots);
            let exp_roots: Vec<u32> =
                src_p.iter().enumerate().filter(|&(_, &p)| p == NONE).map(|(i, _)| (500 + i) as u32).collect();
            assert_eq!(got_pr, exp_p, "copy_shift_parents_roots_u32 parent mismatch at len={len}");
            assert_eq!(got_roots, exp_roots, "copy_shift_parents_roots_u32 roots mismatch at len={len}");

            let heads: Vec<u32> = (0..len).map(|i| kinds[(i + len) % kinds.len()]).collect();
            let payload: Vec<u32> = (0..len as u32).map(|i| if i % 6 == 0 { NONE } else { i + 10 }).collect();
            let mut got_pl = vec![0u32; len];
            copy_rebase_payload_u32(&mut got_pl, &heads, &payload, 54_321);
            let exp_pl: Vec<u32> = heads
                .iter()
                .zip(&payload)
                .map(|(&h, &pl)| pl.wrapping_add(if Arena::payload_is_token_of(h, pl) { 54_321 } else { 0 }))
                .collect();
            assert_eq!(got_pl, exp_pl, "copy_rebase_payload_u32 mismatch at len={len}");
        }
    }
}
