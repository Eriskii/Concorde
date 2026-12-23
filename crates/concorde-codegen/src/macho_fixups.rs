//! The `__DATA` segment image: plain data, thread-local descriptors/templates, and the chained-fixup chains over
//! it (rebase entries for statics holding pointers, bind entries for TLV thunks). Everything here is independent of
//! the code size except the *values* of rebase entries, which `cg_reloc` writes after layout.
//!
//! Image layout: `[ m.data | __thread_vars (24 B per TLV) | __thread_data | __thread_bss (zeros) ]`, each part
//! 16-aligned. Chain format `DYLD_CHAINED_PTR_64`, stride 4, one chain per 16 KiB page, sorted by offset.

use crate::cpu::par_chunks;
use crate::ir::{ModuleBuf, Reloc, RelocTarget};
use crate::strip::{Funcs, tlv_ranges};

/// Copies `src` into `dst` (same length), parallelizing in 1 MiB chunks on `shared_pool()` when `>= 2 MiB`.
pub(crate) fn par_copy_bytes(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    const PAR_MIN: usize = 2 << 20;
    const CHUNK: usize = 1 << 20;
    if src.len() >= PAR_MIN {
        let src_base = src.as_ptr() as usize;
        let dst_base = dst.as_mut_ptr() as usize;
        let len_all = src.len();
        par_chunks(concorde_cpu::shared_pool(), len_all.div_ceil(CHUNK), 1, &|lo, hi| {
            let s = src_base as *const u8;
            let d = dst_base as *mut u8;
            for k in lo..hi {
                let at = k * CHUNK;
                let len = (len_all - at).min(CHUNK);
                // SAFETY: disjoint 1 MiB slices within `src` and `dst`.
                unsafe { std::ptr::copy_nonoverlapping(s.add(at), d.add(at), len) };
            }
        });
    } else if !src.is_empty() {
        dst.copy_from_slice(src);
    }
}

pub const PAGE: u32 = 0x4000;
pub const TLV_DESC: u32 = 24;

/// The chained-fixup import table: each distinct symbol once, in order of first use, and the table entry (bind
/// ordinal) of every import. `ModuleBuf::import` already returns one id per name, but a caller may rename imports
/// afterwards (the driver binds every symbol libSystem lacks to `_abort`, often thousands of them); dyld looks up
/// every table entry at launch, so the table must not repeat a name.
pub struct ImportTable<'a> {
    pub names: Vec<&'a str>,
    /// Bind ordinal of each import (indexed like `ModuleBuf::imports`, which is also the GOT slot).
    pub ordinal: Vec<u32>,
}

pub fn import_table(m: &ModuleBuf) -> ImportTable<'_> {
    let mut first: concorde_cpu::FxMap<&str, u32> =
        concorde_cpu::FxMap::with_capacity_and_hasher(m.imports.len().min(1024), Default::default());
    let mut names = Vec::with_capacity(m.imports.len().min(1024));
    let ordinal = m
        .imports
        .iter()
        .map(|s| {
            *first.entry(s.as_str()).or_insert_with(|| {
                names.push(s.as_str());
                names.len() as u32 - 1
            })
        })
        .collect();
    ImportTable { names, ordinal }
}

pub struct DataPlan {
    /// TLV descriptor writes `(at, entry_word0, offset_word2)` inside `__thread_vars`.
    pub tlv_descs: Vec<(u32, u64, u64)>,
    pub total: u32,
    pub tvars_off: u32,
    pub tvars_size: u32,
    pub tdata_off: u32,
    pub tdata_size: u32,
    pub tbss_off: u32,
    pub tbss_size: u32,
    /// Rebase records for `cg_reloc`: `{at, kind | next << 8, arg, addend}`; kind 0 func, 1 rodata, 2 data.
    pub relocs: Vec<[u32; 4]>,
    /// `page_start` per 16 KiB page of the segment (`0xFFFF` = no fixups).
    pub page_start: Vec<u16>,
    pub n_fixups: usize,
}

impl DataPlan {
    /// Writes the `__DATA` image (`m.data`, `__thread_vars`, `m.tdata`, `__thread_bss` zeros) directly into `dst`
    /// without an intermediate heap buffer. Every byte in `dst[..self.total]` is deterministically written.
    pub fn write_into(&self, m: &ModuleBuf, dst: &mut [u8]) {
        debug_assert_eq!(dst.len(), self.total as usize);
        par_copy_bytes(&mut dst[..m.data.len()], &m.data);
        let tdata_off = self.tdata_off as usize;
        if m.data.len() < tdata_off {
            dst[m.data.len()..tdata_off].fill(0);
        }
        par_copy_bytes(&mut dst[tdata_off..tdata_off + m.tdata.len()], &m.tdata);
        let after_tdata = tdata_off + m.tdata.len();
        if after_tdata < dst.len() {
            dst[after_tdata..].fill(0);
        }
        for &(at, entry, off) in &self.tlv_descs {
            let a = at as usize;
            dst[a..a + 8].copy_from_slice(&entry.to_le_bytes());
            // `dst[a + 8..a + 16]` (key) was zeroed in `m.data.len()..tdata_off`.
            dst[a + 16..a + 24].copy_from_slice(&off.to_le_bytes());
        }
    }
}

fn align16(v: u32) -> u32 {
    (v + 15) & !15
}

pub fn plan_data(m: &ModuleBuf, it: &ImportTable<'_>, funcs: Option<&Funcs>) -> DataPlan {
    let data_len = align16(m.data.len() as u32);
    let n_tlv = m.tlvs.len() as u32;
    let tvars_off = data_len;
    let tvars_size = n_tlv * TLV_DESC;
    let tdata_off = align16(tvars_off + tvars_size);
    let tdata_size = align16(m.tdata.len() as u32);
    let tbss_off = tdata_off + tdata_size;
    let tbss_size = align16(m.tbss_len);
    let total = tbss_off + tbss_size;
    // Prune rebase relocations inside dead-stripped data items and dead-stripped TLVs when `funcs` carries liveness.
    let items = &m.data_items;
    let item_live = funcs.map_or(&[][..], |f| &f.item_live[..]);
    let prune_items = !items.is_empty() && item_live.len() == items.len();
    let item_dead_hint = |o: u32, hint: &mut usize| -> bool {
        if !prune_items {
            return false;
        }
        let h = *hint;
        if let Some(&(lo, len)) = items.get(h) {
            if o >= lo {
                if o < lo + len {
                    return !item_live[h];
                }
                if let Some(&(lo2, len2)) = items.get(h + 1)
                    && o < lo2 + len2
                {
                    if o >= lo2 {
                        *hint = h + 1;
                        return !item_live[h + 1];
                    }
                    return false;
                }
            }
        }
        let Some(i) = items.partition_point(|x| x.0 <= o).checked_sub(1) else {
            return false;
        };
        *hint = i;
        o < items[i].0 + items[i].1 && !item_live[i]
    };
    let tlv_live = funcs.map_or(&[][..], |f| &f.tlv_live[..]);
    let tlv_spans: Vec<(u32, u32, usize)> =
        if !m.tdata_relocs.is_empty() && !m.tlvs.is_empty() && tlv_live.len() == m.tlvs.len() {
            tlv_ranges(m)
                .into_iter()
                .enumerate()
                .filter_map(|(i, (lo, hi))| (lo < hi).then_some((lo, hi, i)))
                .collect()
        } else {
            Vec::new()
        };
    let tlv_dead = |o: u32| -> bool {
        if tlv_spans.is_empty() {
            return false;
        }
        let Some(k) = tlv_spans.partition_point(|x| x.0 <= o).checked_sub(1) else {
            return false;
        };
        o < tlv_spans[k].1 && !tlv_live[tlv_spans[k].2]
    };
    let vfe_dead = funcs.map_or(&[][..], |f| &f.vfe_dead[..]);
    let vfe_pruned_hint = |r: &Reloc, hint: &mut usize| -> bool {
        if vfe_dead.is_empty() || !matches!(r.target, RelocTarget::Func(_)) {
            return false;
        }
        let mut h = *hint;
        if h < vfe_dead.len() && vfe_dead[h] <= r.at {
            while h < vfe_dead.len() && vfe_dead[h] < r.at {
                h += 1;
            }
            *hint = h;
            return h < vfe_dead.len() && vfe_dead[h] == r.at;
        }
        let p = vfe_dead.partition_point(|&x| x < r.at);
        *hint = p;
        p < vfe_dead.len() && vfe_dead[p] == r.at
    };
    // The template's pointers are rebases like the data image's (index past `n_data_relocs`).
    let m_relocs = m.relocs.as_slice();
    let mut all: Vec<Reloc> = if m_relocs.len() >= 16_384 && (prune_items || !vfe_dead.is_empty()) {
        const RELOC_CHUNK: usize = 4096;
        let n_chunks = m_relocs.len().div_ceil(RELOC_CHUNK);
        let mut chunks: Vec<Vec<Reloc>> = (0..n_chunks).map(|_| Vec::new()).collect();
        let chunks_base = chunks.as_mut_ptr() as usize;
        par_chunks(concorde_cpu::shared_pool(), n_chunks, 1, &|lo_c, hi_c| {
            let (mut item_hint, mut vfe_hint) = (0usize, 0usize);
            for c in lo_c..hi_c {
                let lo = c * RELOC_CHUNK;
                let hi = (lo + RELOC_CHUNK).min(m_relocs.len());
                let mut local = Vec::with_capacity(hi - lo);
                for &r in &m_relocs[lo..hi] {
                    if !item_dead_hint(r.at, &mut item_hint) && !vfe_pruned_hint(&r, &mut vfe_hint) {
                        local.push(r);
                    }
                }
                // SAFETY: chunk index `c` is uniquely owned by this worker.
                unsafe { *(chunks_base as *mut Vec<Reloc>).add(c) = local };
            }
        });
        let kept_n: usize = chunks.iter().map(Vec::len).sum();
        let mut v = Vec::with_capacity(kept_n + m.tdata_relocs.len());
        for ch in chunks {
            v.extend(ch);
        }
        v
    } else if prune_items || !vfe_dead.is_empty() {
        let (mut item_hint, mut vfe_hint) = (0usize, 0usize);
        let mut v = Vec::with_capacity(m_relocs.len() + m.tdata_relocs.len());
        for &r in m_relocs {
            if !item_dead_hint(r.at, &mut item_hint) && !vfe_pruned_hint(&r, &mut vfe_hint) {
                v.push(r);
            }
        }
        v
    } else {
        let mut v = Vec::with_capacity(m_relocs.len() + m.tdata_relocs.len());
        v.extend_from_slice(m_relocs);
        v
    };
    let n_data_relocs = all.len();
    for r in &m.tdata_relocs {
        if !tlv_dead(r.at) {
            all.push(Reloc { at: tdata_off + r.at, ..*r });
        }
    }
    // Pack `(at, idx | (is_tlv << 31))` in natural segment order (`__data`, `__thread_vars`, `__thread_data`) so
    // already-sorted relocation streams skip the O(N log N) sort completely and halve sort memory bandwidth.
    const FX_TLV_BIT: u32 = 1 << 31;
    assert!(all.len() < FX_TLV_BIT as usize && m.tlvs.len() < FX_TLV_BIT as usize);
    let mut fx: Vec<(u32, u32)> = Vec::with_capacity(all.len() + m.tlvs.len());
    fx.extend(all[..n_data_relocs].iter().enumerate().map(|(i, r)| (r.at, i as u32)));
    fx.extend((0..m.tlvs.len()).map(|i| (tvars_off + TLV_DESC * i as u32, (i as u32) | FX_TLV_BIT)));
    fx.extend(all[n_data_relocs..].iter().enumerate().map(|(i, r)| (r.at, (n_data_relocs + i) as u32)));
    if !fx.is_sorted_by_key(|x| x.0) {
        fx.sort_unstable_by_key(|x| x.0);
    }
    assert!(fx.windows(2).all(|w| w[1].0 >= w[0].0 + 8), "overlapping fixups in the data image");
    let tlv_import = if m.tlvs.is_empty() {
        0
    } else {
        m.imports.iter().position(|s| s == "__tlv_bootstrap").map_or(0, |i| it.ordinal[i]) as u64
    };
    let tls_base = if m.tdata.is_empty() { tbss_off } else { tdata_off };
    let pages = total.max(1).div_ceil(PAGE) as usize;
    let mut page_start = vec![0xFFFFu16; pages];
    let mut relocs = Vec::with_capacity(all.len());
    let mut tlv_descs = Vec::with_capacity(m.tlvs.len());
    for (k, &(at, tag)) in fx.iter().enumerate() {
        let page = (at / PAGE) as usize;
        if page_start[page] == 0xFFFF {
            page_start[page] = (at % PAGE) as u16;
        }
        let next = match fx.get(k + 1) {
            Some(&(nat, _)) if nat / PAGE == at / PAGE => (nat - at) / 4,
            _ => 0,
        };
        let idx = (tag & !FX_TLV_BIT) as usize;
        if (tag & FX_TLV_BIT) == 0 {
            let r = all[idx];
            let (kind, arg) = match r.target {
                RelocTarget::Func(f) => (0, f.0),
                RelocTarget::Rodata(o) => (1, o),
                RelocTarget::Data(o) => (2, o),
            };
            relocs.push([at, kind | next << 8, arg, r.addend]);
        } else {
            let t = m.tlvs[idx];
            let entry = tlv_import | (next as u64) << 51 | 1 << 63;
            // key stays zero; offset from the start of the thread-local template.
            let off = if t.zero { tbss_off - tls_base + t.off } else { tdata_off - tls_base + t.off };
            tlv_descs.push((at, entry, off as u64));
        }
    }
    DataPlan {
        tlv_descs,
        total,
        tvars_off,
        tvars_size,
        tdata_off,
        tdata_size,
        tbss_off,
        tbss_size,
        relocs,
        page_start,
        n_fixups: fx.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Caps, FuncId, Tlv};

    #[test]
    fn plan_data_sorted_and_unsorted_relocs_with_pruning_match_exactly() {
        let ctx = concorde_gpu::MetalContext::host_only();
        let make_mod = |reverse_relocs: bool| {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 8, funcs: 4, blocks: 4 }).unwrap();
            m.data = vec![0u8; 256];
            m.data_items = vec![(0, 64), (64, 64), (128, 128)];
            let mut relocs = vec![
                Reloc { at: 0, target: RelocTarget::Func(FuncId(0)), addend: 0 },
                Reloc { at: 16, target: RelocTarget::Data(128), addend: 4 },
                Reloc { at: 72, target: RelocTarget::Func(FuncId(1)), addend: 0 },   // dead item
                Reloc { at: 128, target: RelocTarget::Func(FuncId(2)), addend: 0 },  // vfe_dead
                Reloc { at: 144, target: RelocTarget::Rodata(8), addend: 0 },
            ];
            if reverse_relocs {
                relocs.reverse();
            }
            m.relocs = relocs;
            m.tdata = vec![0u8; 32];
            m.tlvs = vec![Tlv { off: 0, zero: false }, Tlv { off: 0, zero: true }];
            m.tbss_len = 16;
            m.tdata_relocs = vec![Reloc { at: 8, target: RelocTarget::Data(0), addend: 0 }];
            m.imports.push("__tlv_bootstrap".into());
            m
        };
        let mut fs = Funcs::default();
        fs.item_live = vec![true, false, true];
        fs.tlv_live = vec![true, true];
        fs.vfe_dead = vec![128];

        let m_sorted = make_mod(false);
        let m_rev = make_mod(true);
        let it_s = import_table(&m_sorted);
        let it_r = import_table(&m_rev);
        let p_s = plan_data(&m_sorted, &it_s, Some(&fs));
        let p_r = plan_data(&m_rev, &it_r, Some(&fs));
        assert_eq!(p_s.relocs, p_r.relocs);
        assert_eq!(p_s.tlv_descs, p_r.tlv_descs);
        assert_eq!(p_s.page_start, p_r.page_start);
        assert_eq!(p_s.n_fixups, p_r.n_fixups);
        // Kept: data relocs at 0, 16, 144 + 1 tdata_reloc + 2 TLVs = 6 fixups (72 dead item, 128 vfe_dead pruned).
        assert_eq!(p_s.relocs.len(), 4);
        assert_eq!(p_s.tlv_descs.len(), 2);
        assert_eq!(p_s.n_fixups, 6);
    }
}
