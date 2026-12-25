//! Mach-O `MH_DYLIB` (`.dylib`) writer, export trie, chained fixups, and ad-hoc SHA-256 code signature.

use std::path::Path;
use std::time::Instant;

use concorde_cpu::shared_pool;
use concorde_gpu::MetalContext;

use crate::cpu::{CompileError, CpuBackend, CpuTimes, par_chunks, sha256};
use crate::elf::{is_func_live, patch_lsda_offsets};
use crate::ir::{ModuleBuf, Op, RelocTarget};
use crate::macho::check_ids_opt;
use crate::macho_fixups::{ImportTable, import_table, par_copy_bytes};
use crate::opcodes::*;
use crate::strip::Funcs;
use crate::unwind::{ENC_FRAMELESS, ENC_LSDA, ENC_PERSONALITY1};

use super::{
    Buf, DualCodePlan, LiveFn, MachoDataPlan, S_MOD_INIT_FUNC_POINTERS, align_up, build_lsda_table, build_macho_unwind_info, collect_live_fns,
    compact_unwind_encoding, compact_unwind_entries, ensure_macho_sym, macho_unwind_info_len, plan_macho_data,
    push_section, push_segment, push_uleb, uleb_len, write_or_return,
};

/// The functions and statics `m` offers to other images: names, and the function or the offset in its data.
pub(crate) fn live_exports(m: &ModuleBuf, is_live: impl Fn(u32) -> bool) -> [Vec<(String, u32)>; 2] {
    let named = |items: &[(String, u32)], keep: &dyn Fn(u32) -> bool| -> Vec<(String, u32)> {
        let keep = |e: &&(String, u32)| !e.0.is_empty() && !e.0.contains('\0') && keep(e.1);
        items.iter().filter(keep).map(|(name, at)| (ensure_macho_sym(name), *at)).collect()
    };
    [named(&m.exports, &is_live), named(&m.data_exports, &|off| off as usize <= m.data.len())]
}

/// Build an exact `LC_DYLD_EXPORTS_TRIE` radix trie from `(symbol_name, image_offset)` pairs.
pub(crate) fn build_export_trie_exact(items_in: &[(String, u64)]) -> Vec<u8> {
    if items_in.is_empty() {
        return Vec::new();
    }
    let mut items: Vec<(&[u8], u64)> = items_in
        .iter()
        .filter(|(s, _)| !s.is_empty() && !s.as_bytes().contains(&0))
        .map(|(s, o)| (s.as_bytes(), *o))
        .collect();
    if items.is_empty() {
        return Vec::new();
    }
    items.sort_unstable_by_key(|x| x.0);
    items.dedup_by_key(|x| x.0);

    struct Node<'a> {
        off: Option<u64>,
        edges: Vec<(&'a [u8], usize)>,
    }
    fn build<'a>(nodes: &mut Vec<Node<'a>>, slice: &[(&'a [u8], u64)], pref: usize) -> usize {
        let idx = nodes.len();
        nodes.push(Node { off: None, edges: Vec::new() });
        let mut start = 0;
        if slice[0].0.len() == pref {
            nodes[idx].off = Some(slice[0].1);
            start = 1;
        }
        let mut i = start;
        let mut edges = Vec::new();
        while i < slice.len() {
            let b0 = slice[i].0[pref];
            let mut j = i + 1;
            while j < slice.len() && slice[j].0[pref] == b0 {
                j += 1;
            }
            let first = slice[i].0;
            let last = slice[j - 1].0;
            let mut lcp = pref + 1;
            while lcp < first.len() && lcp < last.len() && first[lcp] == last[lcp] {
                lcp += 1;
            }
            let child = build(nodes, &slice[i..j], lcp);
            edges.push((&first[pref..lcp], child));
            i = j;
        }
        nodes[idx].edges = edges;
        idx
    }

    let mut nodes = Vec::with_capacity(items.len() * 2);
    build(&mut nodes, &items, 0);

    let mut offs = vec![0usize; nodes.len()];
    loop {
        let mut cur = 0usize;
        let mut changed = false;
        for (k, node) in nodes.iter().enumerate() {
            if offs[k] != cur {
                offs[k] = cur;
                changed = true;
            }
            if let Some(addr) = node.off {
                let term_sz = 1 + uleb_len(addr); // flags (0) + addr
                cur += uleb_len(term_sz as u64) + term_sz;
            } else {
                cur += 1;
            }
            cur += 1; // edge count
            for &(label, child) in &node.edges {
                cur += label.len() + 1 + uleb_len(offs[child] as u64);
            }
        }
        if !changed {
            break;
        }
    }

    let mut bytes = Vec::with_capacity(offs.last().copied().unwrap_or(0) + 64);
    for node in &nodes {
        if let Some(addr) = node.off {
            let term_sz = 1 + uleb_len(addr);
            push_uleb(&mut bytes, term_sz as u64);
            bytes.push(0); // EXPORT_SYMBOL_FLAGS_KIND_REGULAR
            push_uleb(&mut bytes, addr);
        } else {
            bytes.push(0);
        }
        bytes.push(node.edges.len() as u8);
        for &(label, child) in &node.edges {
            bytes.extend_from_slice(label);
            bytes.push(0);
            push_uleb(&mut bytes, offs[child] as u64);
        }
    }
    while bytes.len() % 8 != 0 {
        bytes.push(0);
    }
    bytes
}


/// Build an `LC_DYLD_CHAINED_FIXUPS` blob for a Mach-O executable or dylib.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_chained_fixups(
    m: &ModuleBuf,
    d: &MachoDataPlan,
    it: &ImportTable<'_>,
    page: u16,
    seg_count: u32,
    got_seg_idx: u32,
    data_seg_idx: u32,
    ptr_fmt: u16,
    got_pages: u16,
    got_off: u64,
    data_off: u64,
) -> Vec<u8> {
    let has_got = !m.imports.is_empty();
    let has_data = d.n_fixups > 0;
    let starts_off = 32u32;
    let mut s_buf = Buf::new(128);
    s_buf.u32(seg_count);
    let o_seg = s_buf.0.len();
    for _ in 0..seg_count {
        s_buf.u32(0);
    }
    let push_seg_starts = |s_buf: &mut Buf, seg_idx: u32, seg_off: u64, pages: &[u16]| {
        let off = s_buf.0.len() as u32;
        let slot = o_seg + 4 * seg_idx as usize;
        s_buf.0[slot..slot + 4].copy_from_slice(&off.to_le_bytes());
        s_buf.u32((22 + 2 * pages.len() as u32 + 7) & !7);
        s_buf.u16(page);
        s_buf.u16(ptr_fmt);
        s_buf.u64(seg_off);
        s_buf.u32(0);
        s_buf.u16(pages.len() as u16);
        for &ps in pages {
            s_buf.u16(ps);
        }
        s_buf.pad_to(8);
    };
    if has_got {
        let zeros = vec![0u16; got_pages as usize];
        push_seg_starts(&mut s_buf, got_seg_idx, got_off, &zeros);
    }
    if has_data {
        push_seg_starts(&mut s_buf, data_seg_idx, data_off, &d.page_start);
    }
    s_buf.pad_to(8);
    let imports_off = starts_off + s_buf.0.len() as u32;
    let mut imp_buf = Buf::new(it.names.len() * 4);
    let mut str_buf = vec![0u8];
    for s in &it.names {
        let off = str_buf.len() as u32;
        str_buf.extend_from_slice(s.as_bytes());
        str_buf.push(0);
        let is_weak = m.weak_imports.binary_search_by(|w| w.as_str().cmp(*s)).is_ok();
        let ord = match m.import_lib.get(*s).copied() {
            Some(ord) => ord as u32,
            None if is_weak => 0xFE, // BIND_SPECIAL_DYLIB_FLAT_LOOKUP (-2i8 as u8)
            None => 1,
        };
        imp_buf.u32(ord | (u32::from(is_weak) << 8) | (off << 9));
    }
    let syms_off = imports_off + imp_buf.0.len() as u32;
    let mut w = Buf::new(syms_off as usize + str_buf.len() + 8);
    w.u32(0); // fixups_version
    w.u32(starts_off);
    w.u32(imports_off);
    w.u32(syms_off);
    w.u32(it.names.len() as u32);
    w.u32(1); // DYLD_CHAINED_IMPORT
    w.u32(0);
    w.u32(0);
    w.0.extend_from_slice(&s_buf.0);
    w.0.extend_from_slice(&imp_buf.0);
    w.0.extend_from_slice(&str_buf);
    w.pad_to(8);
    w.0
}

/// Write an ad-hoc SHA-256 `LC_CODE_SIGNATURE` (`SuperBlob` + `CodeDirectory` + parallel 4 KiB page hashes).
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_adhoc_codesig(
    pool: &concorde_cpu::Pool,
    out: &mut [u8],
    sig_off: u64,
    hash_off: u32,
    nslots: usize,
    text_seg_size: u64,
    exec_seg_flags: u64,
    ident: &str,
) {
    let cd_len = hash_off as u64 + 32 * nslots as u64;
    let sb_len = 20 + cd_len;
    let mut cd = Buf::new(20 + hash_off as usize);
    cd.be32(0xFADE_0CC0);
    cd.be32(sb_len as u32);
    cd.be32(1);
    cd.be32(0);
    cd.be32(20);
    cd.be32(0xFADE_0C02);
    cd.be32(cd_len as u32);
    cd.be32(0x0002_0400);
    cd.be32(0x0002_0002); // CS_ADHOC | CS_LINKER_SIGNED
    cd.be32(hash_off);
    cd.be32(88);
    cd.be32(0);
    cd.be32(nslots as u32);
    cd.be32(sig_off as u32);
    cd.0.extend_from_slice(&[32, 2, 0, 12]);
    for _ in 0..4 {
        cd.be32(0);
    }
    cd.be64(0);
    cd.be64(0);
    cd.be64(text_seg_size);
    cd.be64(exec_seg_flags);
    cd.cstr_pad(ident, (hash_off - 88) as usize);
    out[sig_off as usize..sig_off as usize + cd.0.len()].copy_from_slice(&cd.0);

    let hash_base = sig_off as usize + 20 + hash_off as usize;
    let out_base = out.as_mut_ptr() as usize;
    let sha_chunk = nslots.div_ceil(pool.threads() * 8).clamp(16, 128);
    par_chunks(pool, nslots, sha_chunk, &|lo, hi| {
        for g in lo..hi {
            let start = g * 4096;
            let len = (sig_off as usize - start).min(4096);
            // SAFETY: reads `[0..sig_off)` (immutable) and writes disjoint 32-byte slot at `hash_base + 32*g`.
            let h = sha256(unsafe { std::slice::from_raw_parts((out_base as *const u8).add(start), len) });
            unsafe {
                std::ptr::copy_nonoverlapping(h.as_ptr(), (out_base as *mut u8).add(hash_base + 32 * g), 32);
            }
        }
    });
}


/// Write a Mach-O `MH_DYLIB` (`aarch64-apple-darwin` or `x86_64-apple-darwin`) with `LC_ID_DYLIB`,
/// `LC_DYLD_EXPORTS_TRIE`, `LC_DYLD_CHAINED_FIXUPS` (`DYLD_CHAINED_PTR_64_OFFSET`), `LC_SYMTAB`, and ad-hoc SHA-256
/// `LC_CODE_SIGNATURE` so `dlopen()` + `dlsym()` work natively on macOS!
pub(super) fn compile_macho_cdylib_inner(
    m: &ModuleBuf,
    is_x86: bool,
    install_name: &str,
    ident: &str,
    dead_strip: bool,
    out_path: Option<&Path>,
    mut gpu: Option<&mut MetalContext>,
) -> Result<(Option<Vec<u8>>, CpuTimes), CompileError> {
    check_ids_opt(m, false).map_err(CompileError::Other)?;
    let t_all = Instant::now();
    let mut tm = CpuTimes::default();
    let pool = shared_pool();
    let page: u64 = if is_x86 { 0x1000 } else { 0x4000 };

    let use_native = m.has_native_fns() || !m.func_order.is_empty();

    let t = Instant::now();
    let owned_funcs = if use_native {
        (m.n_ops > 0).then(|| Funcs::reachable(m))
    } else {
        (dead_strip && m.strip_plan.is_none()).then(|| Funcs::reachable(m))
    };
    let fr: Option<&Funcs> = if use_native {
        owned_funcs.as_ref()
    } else if dead_strip {
        owned_funcs.as_ref().or(m.strip_plan.as_deref())
    } else {
        None
    };
    tm.strip_ms = t.elapsed().as_secs_f64() * 1e3;
    if let Some(f) = fr {
        tm.funcs = f.starts.len();
        tm.kept_funcs = f.live.iter().filter(|&&l| l).count();
    }

    // 1. Plan code (ARM64 native/stencil via `native.rs` or `CpuBackend`, or x86_64 via Metal GPU / CPU twin).
    let ops = m.ops();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let has_pers = m.personality.is_some();

    let t = Instant::now();
    let x64_layout = if use_native && is_x86 {
        Some(crate::native::plan_x64_native_layout(pool, m, dead_strip, fr).map_err(CompileError::Other)?)
    } else {
        None
    };
    let (native_be, native_layout, stencil_code, code_bytes) = if let Some(nl) = &x64_layout {
        (None, None, None, nl.total_bytes as u64)
    } else if use_native {
        let be = CpuBackend::new().dead_strip(dead_strip);
        let nl = crate::native::plan_native_layout(&be, m, dead_strip, fr).map_err(CompileError::Other)?;
        let cb = 4 * nl.total_words as u64;
        (Some(be), Some(nl), None, cb)
    } else {
        let code = DualCodePlan::plan(m, is_x86, dead_strip, fr, &mut gpu)?;
        let cb = code.code_bytes as u64;
        (None, None, Some(code), cb)
    };
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    let func_byte = |fid: u32| -> u64 {
        if let Some(nl) = &x64_layout {
            nl.reloc_func_off.get(fid as usize).copied().unwrap_or(0) as u64
        } else if let Some(nl) = native_layout.as_ref() {
            let w = nl.fn_word_off.get(fid as usize).copied().unwrap_or(0);
            if w == u32::MAX { 0 } else { 4 * w as u64 }
        } else {
            stencil_code.as_ref().unwrap().func_byte(ffo, fid)
        }
    };
    let fn_is_live = |fid: u32| -> bool {
        if let Some(nl) = &x64_layout {
            nl.live_ids.get(fid as usize).copied().unwrap_or(false)
        } else if let Some(nl) = native_layout.as_ref() {
            nl.live_ids.get(fid as usize).copied().unwrap_or(false)
        } else if let Some(&first) = ffo.get(fid as usize) {
            is_func_live(fr, fid, first)
        } else {
            false
        }
    };

    // 2. Plan unwind tables (`__TEXT,__unwind_info` + `__TEXT,__gcc_except_tab`) and segments (`VM_BASE = 0`, NO `__PAGEZERO`!).
    let t_img = Instant::now();
    // Of an optimized module, `LiveFn` holds code offsets (words on ARM64, bytes on x86_64) in place of op indices.
    let (live_fns, mut lsda, lsda_recs, unwind_ents): (Vec<LiveFn>, Vec<u8>, Vec<[u32; 4]>, Vec<(usize, u32)>) =
        if let Some(nl) = &x64_layout {
            let (fns, lsda) = crate::native::x64_eh_tables(m, nl, fr, |_| {}).map_err(CompileError::Other)?;
            let mut lfs = Vec::with_capacity(fns.len());
            let mut ents: Vec<(usize, u32)> = Vec::new();
            for f in &fns {
                let has_l = f.lsda_off != u32::MAX;
                let enc = f.compact_unwind(ops);
                if has_l || ents.last().is_none_or(|e| e.1 != enc) {
                    ents.push((lfs.len(), enc));
                }
                let (start, end) = (f.off as u32, (f.off + f.len) as u32);
                lfs.push(LiveFn {
                    start_op: start,
                    end_op: end,
                    next_live_op: end,
                    has_pads: has_l,
                    prologue: Op::default(),
                    lsda_off: f.lsda_off,
                });
            }
            (lfs, lsda, Vec::new(), ents)
        } else if let (Some(be), Some(nl)) = (native_be.as_ref(), native_layout.as_ref()) {
            let mut lfs: Vec<LiveFn> = Vec::with_capacity(nl.order.len() + 1);
            let mut lsda_buf = Vec::new();
            let mut ents: Vec<(usize, u32)> = Vec::new();
            let need_stub_sentinel = nl.stub_words > 0 || nl.cold_start_word > nl.hot_words;
            let mut stub_sentinel_emitted = false;
            let stub_end = nl.cold_start_word.max(nl.stub_start_word + nl.stub_words);
            for &fid in &nl.order {
                let i = fid as usize;
                let w_off = nl.fn_word_off[i];
                let w_len = nl.fn_word_len[i];
                if w_len == 0 {
                    continue;
                }
                if need_stub_sentinel && !stub_sentinel_emitted && w_off >= nl.stub_start_word {
                    stub_sentinel_emitted = true;
                    if ents.last().is_some_and(|e| e.1 != ENC_FRAMELESS && lfs[e.0].start_op < nl.stub_start_word) {
                        let sidx = lfs.len();
                        lfs.push(LiveFn {
                            start_op: nl.stub_start_word,
                            end_op: stub_end,
                            next_live_op: stub_end,
                            has_pads: false,
                            prologue: Op::default(),
                            lsda_off: u32::MAX,
                        });
                        ents.push((sidx, ENC_FRAMELESS));
                    }
                }
                let (enc, lsda_off) = if let Some(Some(nf)) = m.native_fns.get(i) {
                    let has_l = has_pers && !nf.call_sites.is_empty();
                    let lo = if has_l {
                        let o = lsda_buf.len() as u32;
                        lsda_buf.extend_from_slice(&crate::native::build_native_lsda_bytes(w_len, &nf.call_sites));
                        o
                    } else {
                        u32::MAX
                    };
                    (nf.unwind.compact_unwind_encoding(has_l), lo)
                } else if let Some((s, e)) = crate::native::stencil_op_range(ffo, ops, m.n_ops, fr, i) {
                    let prologue = ops.get(s).copied().unwrap_or_default();
                    let lo = if has_pers {
                        if let Some(bytes) = crate::native::build_stencil_lsda_bytes(be, m, nl, s, e, w_len)
                            .map_err(CompileError::Other)?
                        {
                            let o = lsda_buf.len() as u32;
                            lsda_buf.extend_from_slice(&bytes);
                            o
                        } else {
                            u32::MAX
                        }
                    } else {
                        u32::MAX
                    };
                    let has_l = lo != u32::MAX;
                    let base = compact_unwind_encoding(false, prologue, has_l);
                    (if has_l { base | ENC_LSDA | ENC_PERSONALITY1 } else { base }, lo)
                } else {
                    continue;
                };
                let idx = lfs.len();
                lfs.push(LiveFn {
                    start_op: w_off,
                    end_op: w_off + w_len,
                    next_live_op: w_off + w_len,
                    has_pads: lsda_off != u32::MAX,
                    prologue: Op::default(),
                    lsda_off,
                });
                if lsda_off != u32::MAX || ents.last().is_none_or(|e| e.1 != enc) {
                    ents.push((idx, enc));
                }
            }
            if need_stub_sentinel
                && !stub_sentinel_emitted
                && ents.last().is_some_and(|e| e.1 != ENC_FRAMELESS && lfs[e.0].start_op < nl.stub_start_word)
            {
                let sidx = lfs.len();
                lfs.push(LiveFn {
                    start_op: nl.stub_start_word,
                    end_op: stub_end,
                    next_live_op: stub_end,
                    has_pads: false,
                    prologue: Op::default(),
                    lsda_off: u32::MAX,
                });
                ents.push((sidx, ENC_FRAMELESS));
            }
            (lfs, lsda_buf, Vec::new(), ents)
        } else {
            let code = stencil_code.as_ref().unwrap();
            let mut lfs = collect_live_fns(ops, fr);
            let (lsda, lsda_recs) = build_lsda_table(m, code, &mut lfs)?;
            let ents = compact_unwind_entries(is_x86, has_pers, &lfs);
            (lfs, lsda, lsda_recs, ents)
        };
    let n_lsdas = live_fns.iter().filter(|lf| has_pers && lf.lsda_off != u32::MAX).count();
    let unwind_info_len = macho_unwind_info_len(has_pers, &unwind_ents, n_lsdas) as u64;
    let has_unwind = unwind_info_len > 0;
    let has_lsda = !lsda.is_empty();

    let code_sects = native_layout
        .as_ref()
        .and_then(|nl| nl.code_sects())
        .or_else(|| x64_layout.as_ref().and_then(|nl| nl.code_sects()));
    let n_extra_code = code_sects.map_or(0, |cs| u32::from(cs.has_stubs()) + u32::from(cs.has_cold()));
    let it = import_table(m);
    let dplan = plan_macho_data(m, &it, fr, page as u32);
    let ro_present = !m.rodata.is_empty();
    let got_bytes = m.imports.len() as u64 * 8;
    let n_tsect = 1 + n_extra_code + u32::from(ro_present) + u32::from(has_unwind) + u32::from(has_lsda);
    let n_gsect = u32::from(got_bytes > 0);
    // (The constructors' pointers are the end of the data.)
    let data_len = m.init_array.map_or(m.data.len() as u64, u64::from);
    let n_dsect = u32::from(data_len > 0)
        + u32::from(m.init_array.is_some())
        + u32::from(dplan.tvars_size > 0)
        + u32::from(dplan.tdata_size > 0)
        + u32::from(dplan.tbss_size > 0);

    let extra_len = |s: &str| align_up(24 + s.len() as u64 + 1, 8) as u32;
    let id_dylib_len = extra_len(install_name);
    let sys_dylib_len = extra_len("/usr/lib/libSystem.B.dylib");
    let extra_dylibs_size: u32 = m.dylibs.iter().map(|p| extra_len(p)).sum();

    // Collect live exports for `LC_DYLD_EXPORTS_TRIE` and `LC_SYMTAB`.
    let [live_fn_exports, live_data_exports] = live_exports(m, fn_is_live);
    let has_exports = !live_fn_exports.is_empty() || !live_data_exports.is_empty();

    let size_cmds: u32 = (72 + 80 * n_tsect)
        + (72 + 80 * n_gsect)
        + (72 + 80 * n_dsect)
        + 72
        + 16 // LC_DYLD_CHAINED_FIXUPS
        + if has_exports { 16 } else { 0 }
        + 24 + 80 + id_dylib_len + 24 + 24 + sys_dylib_len + extra_dylibs_size + 16;

    let text_off = align_up(32 + size_cmds as u64, 16);
    let ro_off = align_up(text_off + code_bytes, 16);
    let unwind_off = align_up(ro_off + m.rodata.len() as u64, 4);
    let lsda_off = align_up(unwind_off + unwind_info_len, 4);
    let text_seg_size = align_up(lsda_off + lsda.len() as u64, page).max(page);

    let got_off = text_seg_size;
    let got_seg_size = align_up(got_bytes.max(1), page);

    let data_off = got_off + got_seg_size;
    let data_file_size = align_up((dplan.tbss_off as u64).max(1), page);
    let data_seg_size = align_up((dplan.total as u64).max(1), page);

    // Export trie bytes (`image_off` = offset from `__TEXT` vmaddr 0).
    let mut export_pairs: Vec<(String, u64)> = Vec::with_capacity(live_fn_exports.len() + live_data_exports.len());
    for (name, fid) in &live_fn_exports {
        export_pairs.push((name.clone(), text_off + func_byte(*fid)));
    }
    for (name, off) in &live_data_exports {
        export_pairs.push((name.clone(), data_off + *off as u64));
    }
    let trie_bytes = build_export_trie_exact(&export_pairs);

    // Build `LC_DYLD_CHAINED_FIXUPS` (4 segments: 0=__TEXT, 1=__DATA_CONST, 2=__DATA, 3=__LINKEDIT; `DYLD_CHAINED_PTR_64_OFFSET = 6`).
    let got_pages = (got_bytes.div_ceil(page)).max(1) as u16;
    let fixups = build_chained_fixups(m, &dplan, &it, page as u16, 4, 1, 2, 6, got_pages, got_off, data_off);

    // Build `LC_SYMTAB` (external defined symbols for every export so `nm -gU` & debuggers see them).
    let data_sect_idx: u8 = (n_tsect + n_gsect + 1) as u8;
    let mut syms_nlist = Buf::new(export_pairs.len() * 16);
    let mut syms_str = vec![0u8];
    let mut nsyms = 0u32;
    let mut push_ext_sym = |name: &str, sect: u8, addr: u64| {
        let strx = syms_str.len() as u32;
        syms_str.extend_from_slice(name.as_bytes());
        syms_str.push(0);
        syms_nlist.u32(strx);
        syms_nlist.0.push(0x0F); // N_EXT | N_SECT
        syms_nlist.0.push(sect);
        syms_nlist.u16(0);
        syms_nlist.u64(addr);
        nsyms += 1;
    };
    let cold_split = code_sects.filter(|cs| cs.has_cold()).map(|cs| (cs.cold_off as u64, cs.cold_sect_idx()));
    for (name, fid) in &live_fn_exports {
        let rel = func_byte(*fid);
        let sect = match cold_split {
            Some((cold_off, cold_sect)) if rel >= cold_off => cold_sect,
            _ => 1,
        };
        push_ext_sym(name, sect, text_off + rel);
    }
    for (name, off) in &live_data_exports {
        push_ext_sym(name, data_sect_idx, data_off + *off as u64);
    }
    while syms_str.len() % 8 != 0 {
        syms_str.push(0);
    }

    let le_off = data_off + data_file_size;
    let trie_off_in_le = align_up(fixups.len() as u64, 8);
    let sym_off_in_le = align_up(trie_off_in_le + trie_bytes.len() as u64, 8);
    let str_off_in_le = sym_off_in_le + syms_nlist.0.len() as u64;
    let sig_off = align_up(le_off + str_off_in_le + syms_str.len() as u64, 16);
    let nslots = sig_off.div_ceil(4096) as usize;
    let hash_off = (88u32 + ident.len() as u32 + 1 + 3) & !3;
    let sb_len = 20 + hash_off as u64 + nslots as u64 * 32;
    let sig_size = align_up(sb_len, 16);
    let file_size = (sig_off + sig_size) as usize;
    let le_size = file_size as u64 - le_off;
    let le_vmsize = align_up(le_size, page);
    tm.image_ms = t_img.elapsed().as_secs_f64() * 1e3;

    // 3. Emit code (`VM_BASE = 0`).
    let t_emit = Instant::now();
    let mut layout = [0u64; N_LAYOUT];
    layout[LF_TEXT_OFF as usize] = 0;
    layout[LF_TEXT_WORDS as usize] = if let Some(nl) = native_layout.as_ref() {
        nl.total_words as u64
    } else {
        stencil_code.as_ref().and_then(|c| c.arm.as_ref()).map_or(0, |p| p.total_words as u64)
    };
    layout[LF_TEXT_VM as usize] = text_off;
    layout[LF_RODATA_VM as usize] = ro_off;
    layout[LF_GOT_VM as usize] = got_off;
    layout[LF_DATA_VM as usize] = data_off;
    layout[LF_TVARS_REL as usize] = dplan.tvars_off as u64;

    let (code_buf, kept_off, dead_rejects) = if let Some(nl) = &x64_layout {
        let mut buf = vec![0u8; code_bytes as usize];
        crate::native::emit_x64_native_bytes(pool, m, fr, nl, &layout, &[], &[], &mut buf)?;
        (buf, Vec::new(), Vec::new())
    } else if let (Some(be), Some(nl)) = (native_be.as_ref(), native_layout.as_ref())
    {
        let mut words = vec![0u32; nl.total_words as usize];
        crate::native::emit_native_words(be, m, fr, nl, &layout, None, &mut words).map_err(CompileError::Other)?;
        let mut buf = vec![0u8; code_bytes as usize];
        if !words.is_empty() {
            // SAFETY: `words` is `[u32; total_words]` and `buf` has exact byte length `code_bytes`.
            unsafe {
                std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, buf.as_mut_ptr(), code_bytes as usize);
            }
        }
        (buf, Vec::new(), Vec::new())
    } else {
        stencil_code.as_ref().unwrap().emit_bytes(m, fr, &layout, &gpu)?
    };
    tm.dead_rejects = dead_rejects;
    tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;

    // 4. Write Mach-O header, segments, load commands, code, rodata, unwind tables, GOT binds, data rebases, fixups, trie, symtab, signature.
    let t_lay = Instant::now();
    let mut out = vec![0u8; file_size];
    out[text_off as usize..text_off as usize + code_buf.len()].copy_from_slice(&code_buf);

    let mut hdr = Buf::new(text_off as usize);
    let ncmds = 12u32 + u32::from(has_exports) + m.dylibs.len() as u32;
    hdr.u32(0xFEED_FACF);
    hdr.u32(if is_x86 { 0x0100_0007 } else { 0x0100_000C }); // CPU_TYPE_X86_64 | CPU_TYPE_ARM64
    hdr.u32(if is_x86 { 3 } else { 0 });
    hdr.u32(6); // MH_DYLIB
    hdr.u32(ncmds);
    hdr.u32(size_cmds);
    hdr.u32(0x0000_0001 | 0x0000_0004 | 0x0000_0080 | if dplan.tvars_size > 0 { 0x0080_0000 } else { 0 });
    hdr.u32(0);

    push_segment(&mut hdr, "__TEXT", 0, text_seg_size, 0, text_seg_size, 5, n_tsect, 0);
    if let Some(cs) = code_sects {
        push_section(&mut hdr, "__text", "__TEXT", text_off, cs.hot_bytes as u64, text_off as u32, 4, 0x8000_0400);
        if cs.has_stubs() {
            let so = text_off + cs.stub_off as u64;
            push_section(&mut hdr, "__stubs", "__TEXT", so, cs.stub_bytes as u64, so as u32, 2, 0x8000_0400);
        }
        if cs.has_cold() {
            let co = text_off + cs.cold_off as u64;
            push_section(&mut hdr, "__text_cold", "__TEXT", co, cs.cold_bytes as u64, co as u32, 4, 0x8000_0400);
        }
    } else {
        push_section(&mut hdr, "__text", "__TEXT", text_off, code_bytes, text_off as u32, 4, 0x8000_0400);
    }
    if ro_present {
        push_section(&mut hdr, "__const", "__TEXT", ro_off, m.rodata.len() as u64, ro_off as u32, 4, 0);
    }
    if has_unwind {
        push_section(&mut hdr, "__unwind_info", "__TEXT", unwind_off, unwind_info_len, unwind_off as u32, 2, 0);
    }
    if has_lsda {
        push_section(&mut hdr, "__gcc_except_tab", "__TEXT", lsda_off, lsda.len() as u64, lsda_off as u32, 2, 0);
    }
    push_segment(&mut hdr, "__DATA_CONST", got_off, got_seg_size, got_off, got_seg_size, 3, n_gsect, 0x10);
    if got_bytes > 0 {
        push_section(&mut hdr, "__got", "__DATA_CONST", got_off, got_bytes, got_off as u32, 3, 6);
    }
    push_segment(&mut hdr, "__DATA", data_off, data_seg_size, data_off, data_file_size, 3, n_dsect, 0);
    if data_len > 0 {
        push_section(&mut hdr, "__data", "__DATA", data_off, data_len, data_off as u32, 4, 0);
    }
    if m.init_array.is_some() {
        let (at, len) = (data_off + data_len, m.data.len() as u64 - data_len);
        push_section(&mut hdr, "__mod_init_func", "__DATA", at, len, at as u32, 3, S_MOD_INIT_FUNC_POINTERS);
    }
    if dplan.tvars_size > 0 {
        push_section(&mut hdr, "__thread_vars", "__DATA", data_off + dplan.tvars_off as u64, dplan.tvars_size as u64, (data_off + dplan.tvars_off as u64) as u32, 4, 0x13);
    }
    if dplan.tdata_size > 0 {
        push_section(&mut hdr, "__thread_data", "__DATA", data_off + dplan.tdata_off as u64, dplan.tdata_size as u64, (data_off + dplan.tdata_off as u64) as u32, 4, 0x11);
    }
    if dplan.tbss_size > 0 {
        push_section(&mut hdr, "__thread_bss", "__DATA", data_off + dplan.tbss_off as u64, dplan.tbss_size as u64, 0, 4, 0x12);
    }
    // (`__DATA` may take more pages in memory than in the file: zeroed thread-locals.)
    push_segment(&mut hdr, "__LINKEDIT", data_off + data_seg_size, le_vmsize, le_off, le_size, 1, 0, 0);

    hdr.u32(0x8000_0034); // LC_DYLD_CHAINED_FIXUPS
    hdr.u32(16);
    hdr.u32(le_off as u32);
    hdr.u32(fixups.len() as u32);

    if has_exports {
        hdr.u32(0x8000_0033); // LC_DYLD_EXPORTS_TRIE
        hdr.u32(16);
        hdr.u32((le_off + trie_off_in_le) as u32);
        hdr.u32(trie_bytes.len() as u32);
    }

    hdr.u32(2); // LC_SYMTAB
    hdr.u32(24);
    hdr.u32((le_off + sym_off_in_le) as u32);
    hdr.u32(nsyms);
    hdr.u32((le_off + str_off_in_le) as u32);
    hdr.u32(syms_str.len() as u32);

    hdr.u32(0xB); // LC_DYSYMTAB
    hdr.u32(80);
    for v in [0, 0, 0, nsyms, nsyms, 0] {
        hdr.u32(v);
    }
    hdr.0.resize(hdr.0.len() + 48, 0);

    hdr.u32(0xD); // LC_ID_DYLIB
    hdr.u32(id_dylib_len);
    for v in [24, 2, 1 << 16, 1 << 16] {
        hdr.u32(v);
    }
    hdr.cstr_pad(install_name, (id_dylib_len - 24) as usize);

    hdr.u32(0x1B); // LC_UUID
    hdr.u32(24);
    hdr.0.extend_from_slice(if is_x86 { b"ConcordeDylibX86" } else { b"ConcordeDylibA64" });

    hdr.u32(0x32); // LC_BUILD_VERSION (macOS 14.0)
    for v in [24, 1, 14 << 16, 14 << 16, 0] {
        hdr.u32(v);
    }

    hdr.u32(0xC); // LC_LOAD_DYLIB libSystem
    hdr.u32(sys_dylib_len);
    for v in [24, 2, 1356 << 16, 1 << 16] {
        hdr.u32(v);
    }
    hdr.cstr_pad("/usr/lib/libSystem.B.dylib", (sys_dylib_len - 24) as usize);
    for p in &m.dylibs {
        let len = extra_len(p);
        hdr.u32(0xC);
        hdr.u32(len);
        for v in [24, 2, 1 << 16, 1 << 16] {
            hdr.u32(v);
        }
        hdr.cstr_pad(p, (len - 24) as usize);
    }

    hdr.u32(0x1D); // LC_CODE_SIGNATURE
    hdr.u32(16);
    hdr.u32(sig_off as u32);
    hdr.u32(sig_size as u32);
    debug_assert_eq!(hdr.0.len(), 32 + size_cmds as usize);
    out[..hdr.0.len()].copy_from_slice(&hdr.0);

    par_copy_bytes(&mut out[ro_off as usize..ro_off as usize + m.rodata.len()], &m.rodata);
    if has_unwind {
        let op_byte_fn = |i: u32| -> u64 {
            if use_native {
                if is_x86 { i as u64 } else { 4 * i as u64 }
            } else {
                stencil_code.as_ref().unwrap().op_byte_or_end(fr, &kept_off, m.n_ops, i)
            }
        };
        if has_lsda {
            if !use_native {
                patch_lsda_offsets(&mut lsda, &lsda_recs, op_byte_fn);
            }
            out[lsda_off as usize..lsda_off as usize + lsda.len()].copy_from_slice(&lsda);
        }
        let pers_img_off = m.personality.map_or(0, |(_, at)| (data_off + at as u64) as u32);
        let unwind_bytes = build_macho_unwind_info(
            has_pers,
            pers_img_off,
            text_off,
            code_bytes,
            lsda_off,
            &live_fns,
            &unwind_ents,
            op_byte_fn,
        );
        debug_assert_eq!(unwind_bytes.len() as u64, unwind_info_len);
        out[unwind_off as usize..unwind_off as usize + unwind_bytes.len()].copy_from_slice(&unwind_bytes);
    }

    // GOT chained bind entries
    let got_per_page = (page / 8) as usize;
    for (i, &ord) in it.ordinal.iter().enumerate() {
        let next: u64 = if i + 1 == it.ordinal.len() || (i + 1) % got_per_page == 0 { 0 } else { 2 };
        let entry = (ord as u64) | (next << 51) | (1u64 << 63);
        let at = got_off as usize + 8 * i;
        out[at..at + 8].copy_from_slice(&entry.to_le_bytes());
    }

    // Data + chained rebase entries (`DYLD_CHAINED_PTR_64_OFFSET`)
    let in_file = &dplan.bytes[..dplan.tbss_off as usize];
    par_copy_bytes(&mut out[data_off as usize..data_off as usize + in_file.len()], in_file);
    for &(at, next, r) in &dplan.rebases {
        let target = match r.target {
            RelocTarget::Func(f) => text_off + func_byte(f.0),
            RelocTarget::Rodata(o) => ro_off + o as u64,
            RelocTarget::Data(o) => data_off + o as u64,
        } + r.addend as u64;
        let encoded = (target & ((1u64 << 36) - 1)) | ((next as u64) << 51);
        let p = data_off as usize + at as usize;
        out[p..p + 8].copy_from_slice(&encoded.to_le_bytes());
    }

    // `__LINKEDIT`: fixups + export trie + symtab + strtab + ad-hoc SHA-256 CodeDirectory
    out[le_off as usize..le_off as usize + fixups.len()].copy_from_slice(&fixups);
    if !trie_bytes.is_empty() {
        let t0 = (le_off + trie_off_in_le) as usize;
        out[t0..t0 + trie_bytes.len()].copy_from_slice(&trie_bytes);
    }
    if !syms_nlist.0.is_empty() {
        let s0 = (le_off + sym_off_in_le) as usize;
        out[s0..s0 + syms_nlist.0.len()].copy_from_slice(&syms_nlist.0);
    }
    let st0 = (le_off + str_off_in_le) as usize;
    out[st0..st0 + syms_str.len()].copy_from_slice(&syms_str);

    write_adhoc_codesig(pool, &mut out, sig_off, hash_off, nslots, text_seg_size, 0, ident);
    tm.layout_image_ms = t_lay.elapsed().as_secs_f64() * 1e3;
    tm.file_bytes = file_size;
    tm.text_bytes = code_bytes as usize;
    write_or_return(pool, out_path, out, &mut tm, t_all)
}

