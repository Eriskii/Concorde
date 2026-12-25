//! Mach-O `MH_OBJECT` relocatable `.o` -> BSD `.a` (`staticlib`, AArch64 & x86_64).

use std::path::Path;
use std::time::Instant;

use concorde_cpu::{FxMap, shared_pool};
use concorde_gpu::MetalContext;

use crate::cpu::{CompileError, CpuBackend, CpuTimes, is_bit, measure_op_at};
use crate::elf::{collect_live_relocs, is_func_live, patch_lsda_offsets};
use crate::ir::{ModuleBuf, NativeReloc, Reloc, RelocTarget, with_far_call};
use crate::macho::check_ids_opt;
use crate::macho_fixups::TLV_DESC;
use crate::opcodes::*;
use crate::strip::Funcs;
use crate::unwind::{ENC_LSDA, ENC_PERSONALITY1};

use super::{
    Buf, DualCodePlan, S_MOD_INIT_FUNC_POINTERS, align_up, align16, build_lsda_table, clear_arm64_adrp_pair, collect_live_fns,
    compact_unwind_encoding, ensure_macho_sym, live_op_ranges, push_section, push_section_rel, push_segment,
    wrap_bsd_archive, write_or_return,
};

#[inline]
fn macho_reloc_info(sym: u32, pcrel: bool, length: u32, r_extern: bool, rtype: u32) -> u32 {
    (sym & 0x00FF_FFFF)
        | (u32::from(pcrel) << 24)
        | ((length & 3) << 25)
        | (u32::from(r_extern) << 27)
        | ((rtype & 0xF) << 28)
}

pub(super) fn compile_macho_staticlib_inner(
    m: &ModuleBuf,
    is_x86: bool,
    dead_strip: bool,
    out_path: Option<&Path>,
    mut gpu: Option<&mut MetalContext>,
) -> Result<(Option<Vec<u8>>, CpuTimes), CompileError> {
    check_ids_opt(m, false).map_err(CompileError::Other)?;
    let t_all = Instant::now();
    let mut tm = CpuTimes::default();
    let pool = shared_pool();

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

    // 1. Plan & emit raw code bytes (with dummy layout = 0; external/cross-section holes get real relocations below).
    let ops = m.ops();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let has_pers = m.personality.is_some();

    let x64_layout = if use_native && is_x86 {
        Some(crate::native::plan_x64_native_layout(pool, m, dead_strip, fr).map_err(CompileError::Other)?)
    } else {
        None
    };
    let (
        mut code_buf,
        code_bytes,
        native_be,
        native_layout,
        stencil_code,
        kept_off,
        lsda,
        cu_fns, // (fn_off, fn_len, raw_enc_without_lsda, lsda_off)
    ): (
        Vec<u8>,
        usize,
        Option<CpuBackend>,
        Option<crate::native::NativeLayout>,
        Option<DualCodePlan>,
        Vec<std::mem::MaybeUninit<u32>>,
        Vec<u8>,
        Vec<(u64, u64, u32, u32)>,
    ) = if let Some(nl) = &x64_layout {
        let t_emit = Instant::now();
        let mut buf = vec![0u8; nl.total_bytes as usize];
        crate::native::emit_x64_native_bytes(pool, m, fr, nl, &[0u64; N_LAYOUT], &[], &[], &mut buf)?;
        tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;
        let (fns, lsda) = crate::native::x64_eh_tables(m, nl, fr, |_| {}).map_err(CompileError::Other)?;
        let cu_fns = fns.iter().map(|f| (f.off, f.len, f.compact_unwind(ops) & !ENC_PERSONALITY1, f.lsda_off)).collect();
        (buf, nl.total_bytes as usize, None, None, None, Vec::new(), lsda, cu_fns)
    } else if use_native {
        let t = Instant::now();
        let be = CpuBackend::new().dead_strip(dead_strip);
        let nlayout = crate::native::plan_native_layout(&be, m, dead_strip, fr).map_err(CompileError::Other)?;
        tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

        let code_bytes = 4 * nlayout.total_words as usize;
        let t_emit = Instant::now();
        let mut layout = [0u64; N_LAYOUT];
        layout[LF_TEXT_WORDS as usize] = nlayout.total_words as u64;
        let mut words = vec![0u32; nlayout.total_words as usize];
        crate::native::emit_native_words(&be, m, fr, &nlayout, &layout, None, &mut words)
            .map_err(CompileError::Other)?;
        let mut buf = vec![0u8; code_bytes];
        if !words.is_empty() {
            // SAFETY: `words` is `[u32; total_words]` and `buf` has exact byte length `4 * total_words`.
            unsafe {
                std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, buf.as_mut_ptr(), code_bytes);
            }
        }
        tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;

        let mut lsda = Vec::new();
        let mut cu_fns = Vec::with_capacity(nlayout.order.len());
        for &fid in &nlayout.order {
            let i = fid as usize;
            let w_off = nlayout.fn_word_off[i];
            let w_len = nlayout.fn_word_len[i];
            if w_len == 0 {
                continue;
            }
            let (base_enc, lsda_off) = if let Some(Some(nf)) = m.native_fns.get(i) {
                let lo = if has_pers && !nf.call_sites.is_empty() {
                    let o = lsda.len() as u32;
                    lsda.extend_from_slice(&crate::native::build_native_lsda_bytes(w_len, &nf.call_sites));
                    o
                } else {
                    u32::MAX
                };
                (nf.unwind.compact_unwind_encoding(false), lo)
            } else if let Some((s, e)) = crate::native::stencil_op_range(ffo, ops, m.n_ops, fr, i) {
                let prologue = ops.get(s).copied().unwrap_or_default();
                let lo = if has_pers {
                    if let Some(bytes) = crate::native::build_stencil_lsda_bytes(&be, m, &nlayout, s, e, w_len)
                        .map_err(CompileError::Other)?
                    {
                        let o = lsda.len() as u32;
                        lsda.extend_from_slice(&bytes);
                        o
                    } else {
                        u32::MAX
                    }
                } else {
                    u32::MAX
                };
                (compact_unwind_encoding(false, prologue, lo != u32::MAX), lo)
            } else {
                continue;
            };
            cu_fns.push((4 * w_off as u64, 4 * w_len as u64, base_enc, lsda_off));
        }
        (buf, code_bytes, Some(be), Some(nlayout), None, Vec::new(), lsda, cu_fns)
    } else {
        let t = Instant::now();
        let code = DualCodePlan::plan(m, is_x86, dead_strip, fr, &mut gpu)?;
        tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

        let code_bytes = code.code_bytes;
        let t_emit = Instant::now();
        let mut layout = [0u64; N_LAYOUT];
        layout[LF_TEXT_WORDS as usize] = code.arm.as_ref().map_or(0, |p| p.total_words as u64);
        let (code_buf, kept_off, dead_rejects) = code.emit_bytes(m, fr, &layout, &gpu)?;
        tm.dead_rejects = dead_rejects;
        tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;

        let op_byte_end = |i: u32| code.op_byte_or_end(fr, &kept_off, m.n_ops, i);
        let mut live_fns = collect_live_fns(ops, fr);
        let (mut lsda, lsda_recs) = build_lsda_table(m, &code, &mut live_fns)?;
        if !lsda.is_empty() {
            patch_lsda_offsets(&mut lsda, &lsda_recs, op_byte_end);
        }
        let cu_fns: Vec<(u64, u64, u32, u32)> = live_fns
            .iter()
            .filter_map(|lf| {
                let s = op_byte_end(lf.start_op);
                let e = op_byte_end(lf.next_live_op);
                let len = e.saturating_sub(s);
                let has_entry_lsda = has_pers && lf.lsda_off != u32::MAX;
                (len > 0).then_some((s, len, compact_unwind_encoding(is_x86, lf.prologue, has_entry_lsda), lf.lsda_off))
            })
            .collect();
        (code_buf, code_bytes, None, None, Some(code), kept_off, lsda, cu_fns)
    };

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

    // Sections: 1 = __TEXT,__text; [__TEXT,__const]; [__TEXT,__gcc_except_tab]; [__DATA,__data];
    // [__DATA,__mod_init_func] (the end of the data); [__DATA,__thread_vars]; [__DATA,__thread_data]; [__LD,__compact_unwind]; [__DATA,__thread_bss]
    let has_ro = !m.rodata.is_empty();
    let has_lsda = !lsda.is_empty();
    let data_len = m.init_array.map_or(m.data.len() as u64, u64::from);
    let has_data = data_len > 0;
    let has_tvars = !m.tlvs.is_empty();
    let has_tdata = has_tvars && !m.tdata.is_empty();
    let has_cu = !cu_fns.is_empty();
    let has_tbss = has_tvars && m.tbss_len > 0;
    let mut next_sect = 2u8;
    let mut alloc_sect = |cond: bool| -> u8 {
        if cond { let s = next_sect; next_sect += 1; s } else { 0 }
    };
    let ro_sect = alloc_sect(has_ro);
    let lsda_sect = alloc_sect(has_lsda);
    let data_sect = alloc_sect(has_data);
    alloc_sect(m.init_array.is_some());
    let tvars_sect = alloc_sect(has_tvars);
    let tdata_sect = alloc_sect(has_tdata);
    let _cu_sect = alloc_sect(has_cu);
    let tbss_sect = alloc_sect(has_tbss);
    let nsects: u32 = (next_sect - 1) as u32;

    let tvars_size = (m.tlvs.len() as u64) * TLV_DESC as u64;
    let tdata_size = align16(m.tdata.len() as u32) as u64;
    let cu_size = (cu_fns.len() as u64) * 32;
    let tbss_size = align16(m.tbss_len) as u64;
    let text_vm: u64 = 0;
    let ro_vm: u64 = align_up(code_bytes as u64, 16);
    let lsda_vm: u64 = align_up(ro_vm + m.rodata.len() as u64, 4);
    let data_vm: u64 = align_up(lsda_vm + lsda.len() as u64, 16);
    let tvars_vm: u64 = align_up(data_vm + m.data.len() as u64, 16);
    let tdata_vm: u64 = align_up(tvars_vm + tvars_size, 16);
    let cu_vm: u64 = align_up(tdata_vm + tdata_size, 8);
    let tbss_vm: u64 = align_up(cu_vm + cu_size, 16);

    let live_ranges = live_op_ranges(fr, ops.len());

    // Symbol table layout: local anchors & per-function/LSDA atoms, then extdef exports, then undef imports.
    struct SymEntry {
        name: String,
        n_type: u8,
        n_sect: u8,
        n_value: u64,
    }
    let mut extdef_syms: Vec<SymEntry> = Vec::new();
    let mut extdef_fn_offs: FxMap<u64, usize> = FxMap::default();
    let mut exported_names: Vec<String> = Vec::new();
    let mut seen_exp: concorde_cpu::FxSet<String> = concorde_cpu::FxSet::default();
    let mut push_export = |raw: &str, sect: u8, val: u64| -> Option<usize> {
        let sname = ensure_macho_sym(raw);
        if seen_exp.insert(sname.clone()) {
            let idx = extdef_syms.len();
            exported_names.push(sname.clone());
            extdef_syms.push(SymEntry { name: sname, n_type: 0x0F, n_sect: sect, n_value: val });
            Some(idx)
        } else {
            None
        }
    };
    for (name, f) in &m.exports {
        if !name.is_empty() && !name.contains('\0') && fn_is_live(*f) {
            let off = func_byte(*f);
            if let Some(eidx) = push_export(name, 1, text_vm + off) {
                extdef_fn_offs.entry(off).or_insert(eidx);
            }
        }
    }
    for (name, off) in &m.data_exports {
        if has_data && !name.is_empty() && !name.contains('\0') && (*off as usize) <= m.data.len() {
            push_export(name, data_sect, data_vm + *off as u64);
        }
    }

    const MACHO_CHUNK_SHIFT: u32 = 22; // 4 MiB chunks (< signed 24-bit ARM64_RELOC_ADDEND limit 0x800000)
    const MACHO_CHUNK: u64 = 1u64 << MACHO_CHUNK_SHIFT;
    let mut local_syms: Vec<SymEntry> = Vec::new();
    let sym_text = local_syms.len() as u32;
    local_syms.push(SymEntry { name: "L_concorde_text".into(), n_type: 0x0E, n_sect: 1, n_value: text_vm });
    let mut sym_ro_chunks: Vec<u32> = Vec::new();
    if has_ro {
        let n_chunks = (m.rodata.len() as u64).div_ceil(MACHO_CHUNK).max(1);
        for c in 0..n_chunks {
            sym_ro_chunks.push(local_syms.len() as u32);
            let name = if c == 0 { "L_concorde_rodata".into() } else { format!("L_concorde_rodata_{c}") };
            local_syms.push(SymEntry { name, n_type: 0x0E, n_sect: ro_sect, n_value: ro_vm + c * MACHO_CHUNK });
        }
    }
    let sym_ro = sym_ro_chunks.first().copied();
    let mut sym_data_chunks: Vec<u32> = Vec::new();
    if has_data {
        let n_chunks = (m.data.len() as u64).div_ceil(MACHO_CHUNK).max(1);
        for c in 0..n_chunks {
            sym_data_chunks.push(local_syms.len() as u32);
            let name = if c == 0 { "L_concorde_data".into() } else { format!("L_concorde_data_{c}") };
            local_syms.push(SymEntry { name, n_type: 0x0E, n_sect: data_sect, n_value: data_vm + c * MACHO_CHUNK });
        }
    }
    let sym_data = sym_data_chunks.first().copied();
    let chunk_anchor = |chunks: &[u32], off: u64| -> Option<(u32, u64)> {
        if chunks.is_empty() {
            return None;
        }
        let ci = ((off >> MACHO_CHUNK_SHIFT) as usize).min(chunks.len() - 1);
        Some((chunks[ci], off - (ci as u64) * MACHO_CHUNK))
    };
    let mut sym_tlv_vars: Vec<u32> = Vec::with_capacity(m.tlvs.len());
    let mut sym_tlv_inits: Vec<u32> = Vec::with_capacity(m.tlvs.len());
    if has_tvars {
        for (i, t) in m.tlvs.iter().enumerate() {
            sym_tlv_vars.push(local_syms.len() as u32);
            local_syms.push(SymEntry { name: format!("l_concorde_tlv_{i}"), n_type: 0x0E, n_sect: tvars_sect, n_value: tvars_vm + (i as u64) * TLV_DESC as u64 });
            sym_tlv_inits.push(local_syms.len() as u32);
            let (sect, val) = if t.zero { (tbss_sect, tbss_vm + t.off as u64) } else { (tdata_sect, tdata_vm + t.off as u64) };
            local_syms.push(SymEntry { name: format!("l_concorde_tlv_{i}$tlv$init"), n_type: 0x0E, n_sect: sect, n_value: val });
        }
    }
    // Non-`L` local symbols for every non-exported live function and LSDA so Apple `ld` binds every
    // `__LD,__compact_unwind` row cleanly to its atom.
    let mut local_fn_offs: FxMap<u64, u32> = FxMap::default();
    let mut lsda_syms: Vec<u32> = vec![u32::MAX; cu_fns.len()];
    for (k, &(fn_off, _, _, lsda_off)) in cu_fns.iter().enumerate() {
        if !extdef_fn_offs.contains_key(&fn_off) && !local_fn_offs.contains_key(&fn_off) {
            let idx = local_syms.len() as u32;
            local_syms.push(SymEntry { name: format!("l_concorde_fn_{k}"), n_type: 0x0E, n_sect: 1, n_value: text_vm + fn_off });
            local_fn_offs.insert(fn_off, idx);
        }
        if has_pers && lsda_off != u32::MAX {
            let idx = local_syms.len() as u32;
            local_syms.push(SymEntry { name: format!("l_concorde_lsda_{k}"), n_type: 0x0E, n_sect: lsda_sect, n_value: lsda_vm + lsda_off as u64 });
            lsda_syms[k] = idx;
        }
    }
    if let Some((pers_fid, _)) = m.personality {
        let pers_off = func_byte(pers_fid.0);
        if !extdef_fn_offs.contains_key(&pers_off) && !local_fn_offs.contains_key(&pers_off) {
            let idx = local_syms.len() as u32;
            local_syms.push(SymEntry { name: "l_concorde_personality".into(), n_type: 0x0E, n_sect: 1, n_value: text_vm + pers_off });
            local_fn_offs.insert(pers_off, idx);
        }
    }
    let extdef_base = local_syms.len() as u32;
    let fn_anchor = |off: u64| -> (u32, u64) {
        local_fn_offs
            .get(&off)
            .copied()
            .or_else(|| extdef_fn_offs.get(&off).map(|&e| extdef_base + e as u32))
            .map_or((sym_text, off), |sym| (sym, 0))
    };
    let fn_sym_at = |off: u64| -> u32 { fn_anchor(off).0 };
    let pers_sym = m.personality.map(|(f, _)| fn_sym_at(func_byte(f.0)));

    // Collect live imports referenced by live ops -> undef symbols (deduplicated by Mach-O symbol name).
    let mut name_to_undef: FxMap<String, u32> = FxMap::default();
    let mut undef_syms: Vec<SymEntry> = Vec::new();
    let undef_base = (local_syms.len() + extdef_syms.len()) as u32;
    let mut get_undef_name = |raw: &str| -> u32 {
        let sname = ensure_macho_sym(raw);
        *name_to_undef.entry(sname.clone()).or_insert_with(|| {
            let idx = undef_base + undef_syms.len() as u32;
            undef_syms.push(SymEntry { name: sname, n_type: 0x01, n_sect: 0, n_value: 0 });
            idx
        })
    };
    let sym_tlv_boot = has_tvars.then(|| get_undef_name("__tlv_bootstrap"));
    let mut get_undef = |imp_idx: u32| -> u32 {
        get_undef_name(m.imports.get(imp_idx as usize).map(String::as_str).unwrap_or("_abort"))
    };

    // 3. Collect `__text`, `__data`, `__thread_vars`, and `__thread_data` Mach-O relocations.
    let mut text_relocs: Vec<(i32, u32)> = Vec::new();
    let push_arm64_page_pair = |buf: &mut [u8],
                                rels: &mut Vec<(i32, u32)>,
                                o: u32,
                                sym: u32,
                                add: u64,
                                hi_ty: u32,
                                lo_ty: u32|
     -> Result<(), CompileError> {
        clear_arm64_adrp_pair(buf, o as usize);
        if add != 0 {
            if add >= (1u64 << 23) {
                return Err(CompileError::Other(format!(
                    "Mach-O ARM64_RELOC_ADDEND overflow: addend {add:#x} exceeds signed 24-bit limit (< 0x800000)"
                )));
            }
            rels.push((o as i32, macho_reloc_info(add as u32, false, 2, false, 10))); // ARM64_RELOC_ADDEND
        }
        rels.push((o as i32, macho_reloc_info(sym, true, 2, true, hi_ty)));
        if add != 0 {
            rels.push((o as i32 + 4, macho_reloc_info(add as u32, false, 2, false, 10)));
        }
        rels.push((o as i32 + 4, macho_reloc_info(sym, false, 2, true, lo_ty)));
        Ok(())
    };
    // x86_64 Mach-O relocation of a `disp32` that ends its instruction; it holds the addend in place.
    let patch_x86 = |buf: &mut [u8], rels: &mut Vec<(i32, u32)>, at: u32, val: u32, sym: u32, rtype: u32| {
        buf[at as usize..at as usize + 4].copy_from_slice(&val.to_le_bytes());
        rels.push((at as i32, macho_reloc_info(sym, true, 2, true, rtype)));
    };
    const X86_64_RELOC_SIGNED: u32 = 1;
    const X86_64_RELOC_GOT_LOAD: u32 = 3;
    const X86_64_RELOC_GOT: u32 = 4;
    let stencil_x86 = |op: crate::ir::Op,
                       off: u32,
                       buf: &mut [u8],
                       rels: &mut Vec<(i32, u32)>,
                       get_undef: &mut dyn FnMut(u32) -> u32| {
        let sub = (op.flags & 7) as u8;
        match op.code {
            OP_CALLEXT => patch_x86(buf, rels, off + 7, 0, get_undef(op.a), X86_64_RELOC_GOT),
            OP_GLOBALADDR if sub == 2 => patch_x86(buf, rels, off + 3, 0, get_undef(op.a), X86_64_RELOC_GOT_LOAD),
            OP_GLOBALADDR if sub == 0 || sub == 1 => {
                if let Some(sym) = if sub == 0 { sym_data } else { sym_ro } {
                    patch_x86(buf, rels, off + 3, op.a, sym, X86_64_RELOC_SIGNED);
                }
            }
            OP_TLSADDR if sub == 0 => {
                if let Some(&sym) = sym_tlv_vars.get(op.a as usize) {
                    patch_x86(buf, rels, off + 3, 0, sym, X86_64_RELOC_SIGNED);
                }
            }
            OP_FUNCADDR => patch_x86(buf, rels, off + 3, func_byte(op.a) as u32, sym_text, X86_64_RELOC_SIGNED),
            _ => {}
        }
    };
    if let Some(nl) = &x64_layout {
        // References between functions stay inside `__text`: `emit_x64_native_bytes` has resolved them.
        for &fid in &nl.order {
            let i = fid as usize;
            let b0 = nl.fn_byte_off[i];
            if let Some(Some(nf)) = m.native_fns.get(i) {
                for &r in &nf.relocs {
                    let (off, val, sym, rtype) = match r {
                        NativeReloc::X64GotRel32Ext { off, import, .. } => (off, 0, Some(get_undef(import)), X86_64_RELOC_GOT),
                        NativeReloc::X64Rel32Rodata { off, ro_off }
                        | NativeReloc::X64Rel32JumpTable { off, jmptab: ro_off } => {
                            (off, ro_off, sym_ro, X86_64_RELOC_SIGNED)
                        }
                        NativeReloc::X64Rel32Data { off, data_off } => (off, data_off, sym_data, X86_64_RELOC_SIGNED),
                        NativeReloc::X64TlvDesc { off, tlv } => {
                            (off, 0, sym_tlv_vars.get(tlv as usize).copied(), X86_64_RELOC_SIGNED)
                        }
                        _ => continue,
                    };
                    if let Some(sym) = sym {
                        patch_x86(&mut code_buf, &mut text_relocs, b0 + off, val, sym, rtype);
                    }
                }
            } else if let Some((s, e)) = crate::native::stencil_op_range(ffo, ops, m.n_ops, fr, i) {
                for idx in s..e {
                    stencil_x86(ops[idx], nl.op_byte_off[idx], &mut code_buf, &mut text_relocs, &mut get_undef);
                }
            }
        }
    } else if let (Some(be), Some(nl)) = (native_be.as_ref(), native_layout.as_ref()) {
        let block_first = &m.block_first_op.as_slice()[..m.n_blocks];
        let tab = &be.tables;
        for &fid in &nl.order {
            let i = fid as usize;
            let fn_w0 = nl.fn_word_off[i];
            if let Some(Some(nf)) = m.native_fns.get(i) {
                for &r in &nf.relocs {
                    match r {
                        NativeReloc::CallFunc { word, func, .. } => {
                            let off = 4 * (fn_w0 + word);
                            let (sym, add) = fn_anchor(func_byte(func));
                            if add == 0 {
                                let at = off as usize;
                                let w = u32::from_le_bytes(code_buf[at..at + 4].try_into().unwrap()) & 0xFC00_0000;
                                code_buf[at..at + 4].copy_from_slice(&w.to_le_bytes());
                                text_relocs.push((off as i32, macho_reloc_info(sym, true, 2, true, 2))); // ARM64_RELOC_BRANCH26
                            }
                        }
                        NativeReloc::CallExt { word, import, .. } => {
                            let off = 4 * (fn_w0 + word);
                            let at = off as usize;
                            let w = u32::from_le_bytes(code_buf[at..at + 4].try_into().unwrap());
                            if crate::native::is_a64_branch26(w) {
                                code_buf[at..at + 4].copy_from_slice(&(w & 0xFC00_0000).to_le_bytes());
                                text_relocs.push((off as i32, macho_reloc_info(get_undef(import), true, 2, true, 2))); // ARM64_RELOC_BRANCH26
                            } else {
                                push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, get_undef(import), 0, 5, 6)?;
                            }
                        }
                        NativeReloc::ExtDataGot { word, import } => {
                            let off = 4 * (fn_w0 + word);
                            push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, get_undef(import), 0, 5, 6)?;
                        }
                        NativeReloc::FuncAddr { word, func } => {
                            let off = 4 * (fn_w0 + word);
                            let (sym, add) = fn_anchor(func_byte(func));
                            push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, sym, add, 3, 4)?;
                        }
                        NativeReloc::RodataAddr { word, off: ro_off } | NativeReloc::JumpTable { word, jmptab: ro_off } => {
                            let off = 4 * (fn_w0 + word);
                            if let Some((sym, add)) = chunk_anchor(&sym_ro_chunks, ro_off as u64) {
                                push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, sym, add, 3, 4)?;
                            }
                        }
                        NativeReloc::DataAddr { word, off: d_off } => {
                            let off = 4 * (fn_w0 + word);
                            if let Some((sym, add)) = chunk_anchor(&sym_data_chunks, d_off as u64) {
                                push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, sym, add, 3, 4)?;
                            }
                        }
                        NativeReloc::TlsAddr { word, tlv } => {
                            let off = 4 * (fn_w0 + word);
                            if let Some(&sym) = sym_tlv_vars.get(tlv as usize) {
                                push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, sym, 0, 3, 4)?;
                            }
                        }
                        _ => {} // other targets'
                    }
                }
            } else if let Some((s, e)) = crate::native::stencil_op_range(ffo, ops, m.n_ops, fr, i) {
                let mut cur = fn_w0;
                for idx in s..e {
                    let far = nl.stencil_far_calls
                        || (!nl.stencil_far_bits.is_empty() && is_bit(&nl.stencil_far_bits, idx));
                    let op = ops[idx];
                    let sub = (with_far_call(op, far).flags & 7) as u8;
                    let off = 4 * cur;
                    match op.code {
                        OP_CALLEXT => push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, get_undef(op.a), 0, 5, 6)?,
                        OP_GLOBALADDR if sub == 2 => push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, get_undef(op.a), 0, 5, 6)?,
                        OP_GLOBALADDR if sub == 0 || sub == 1 => {
                            let chunks = if sub == 0 { &sym_data_chunks } else { &sym_ro_chunks };
                            if let Some((sym, add)) = chunk_anchor(chunks, op.a as u64) {
                                push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, sym, add, 3, 4)?;
                            }
                        }
                        OP_TLSADDR if sub == 0 => {
                            if let Some(&sym) = sym_tlv_vars.get(op.a as usize) {
                                push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, sym, 0, 3, 4)?;
                            }
                        }
                        OP_FUNCADDR => {
                            let (sym, add) = fn_anchor(func_byte(op.a));
                            push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, sym, add, 3, 4)?;
                        }
                        OP_CALL if sub == 1 => {
                            let (sym, add) = fn_anchor(func_byte(op.a));
                            push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, sym, add, 3, 4)?;
                        }
                        OP_TAILCALL if sub == 1 => {
                            let (sym, add) = fn_anchor(func_byte(op.a));
                            push_arm64_page_pair(&mut code_buf, &mut text_relocs, off + 8, sym, add, 3, 4)?;
                        }
                        _ => {}
                    }
                    cur = cur.wrapping_add(
                        measure_op_at(ops, tab, &nl.stencil_bh, block_first, idx, s, e, far).1,
                    );
                }
            }
        }
    } else {
        let code = stencil_code.as_ref().unwrap();
        let op_byte = |i: usize| code.op_byte(fr, &kept_off, i);
        for &(lo, hi) in &live_ranges {
            for i in lo..hi {
                let op = ops[i];
                let sub = (with_far_call(op, code.arm.as_ref().is_some_and(|p| p.is_far_call(i))).flags & 7) as u8;
                let off = op_byte(i);
                if !is_x86 {
                    match op.code {
                        OP_CALLEXT => push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, get_undef(op.a), 0, 5, 6)?,
                        OP_GLOBALADDR if sub == 2 => push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, get_undef(op.a), 0, 5, 6)?,
                        OP_GLOBALADDR if sub == 0 || sub == 1 => {
                            let chunks = if sub == 0 { &sym_data_chunks } else { &sym_ro_chunks };
                            if let Some((sym, add)) = chunk_anchor(chunks, op.a as u64) {
                                push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, sym, add, 3, 4)?;
                            }
                        }
                        OP_TLSADDR if sub == 0 => {
                            if let Some(&sym) = sym_tlv_vars.get(op.a as usize) {
                                push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, sym, 0, 3, 4)?;
                            }
                        }
                        OP_FUNCADDR => {
                            let (sym, add) = fn_anchor(func_byte(op.a));
                            push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, sym, add, 3, 4)?;
                        }
                        OP_CALL if sub == 1 => {
                            let (sym, add) = fn_anchor(func_byte(op.a));
                            push_arm64_page_pair(&mut code_buf, &mut text_relocs, off, sym, add, 3, 4)?;
                        }
                        OP_TAILCALL if sub == 1 => {
                            let (sym, add) = fn_anchor(func_byte(op.a));
                            push_arm64_page_pair(&mut code_buf, &mut text_relocs, off + 8, sym, add, 3, 4)?;
                        }
                        _ => {}
                    }
                } else {
                    stencil_x86(op, off, &mut code_buf, &mut text_relocs, &mut get_undef);
                }
            }
        }
    }

    let collect_macho_ptr_relocs = |buf: &mut [u8], relocs: &[Reloc]| -> Vec<(i32, u32)> {
        let mut out = Vec::new();
        for r in relocs {
            let (sym, val) = match r.target {
                RelocTarget::Func(f) => (Some(sym_text), func_byte(f.0) + r.addend as u64),
                RelocTarget::Rodata(o) => (sym_ro, o as u64 + r.addend as u64),
                RelocTarget::Data(o) => (sym_data, o as u64 + r.addend as u64),
            };
            if let Some(s) = sym {
                let at = r.at as usize;
                buf[at..at + 8].copy_from_slice(&val.to_le_bytes());
                out.push((r.at as i32, macho_reloc_info(s, false, 3, true, 0))); // *_RELOC_UNSIGNED
            }
        }
        out
    };
    let (live_data_relocs, live_tdata_relocs) = collect_live_relocs(m, fr);
    let mut data_buf = m.data.clone();
    let (init_relocs, data_relocs): (Vec<_>, Vec<_>) =
        collect_macho_ptr_relocs(&mut data_buf, &live_data_relocs).into_iter().partition(|r| r.0 as u64 >= data_len);
    let init_relocs: Vec<(i32, u32)> = init_relocs.into_iter().map(|(at, info)| (at - data_len as i32, info)).collect();
    let tvars_buf = vec![0u8; tvars_size as usize];
    let mut tvars_relocs: Vec<(i32, u32)> = Vec::new();
    if let Some(boot_sym) = sym_tlv_boot {
        for (i, &init_sym) in sym_tlv_inits.iter().enumerate() {
            let at = i * TLV_DESC as usize;
            tvars_relocs.push((at as i32, macho_reloc_info(boot_sym, false, 3, true, 0)));
            tvars_relocs.push(((at + 16) as i32, macho_reloc_info(init_sym, false, 3, true, 0)));
        }
    }
    let mut tdata_buf = vec![0u8; tdata_size as usize];
    let tdata_relocs = if has_tdata {
        tdata_buf[..m.tdata.len()].copy_from_slice(&m.tdata);
        collect_macho_ptr_relocs(&mut tdata_buf, &live_tdata_relocs)
    } else {
        Vec::new()
    };

    // Build `__LD,__compact_unwind` 32-byte entries + relocations.
    let mut cu_buf = vec![0u8; cu_size as usize];
    let mut cu_relocs: Vec<(i32, u32)> = Vec::with_capacity(cu_fns.len() * 3);
    for (k, &(fn_off, fn_len, base_enc, lsda_off)) in cu_fns.iter().enumerate() {
        let entry_off = k * 32;
        let has_entry_lsda = has_pers && lsda_off != u32::MAX;
        let enc = base_enc | if has_entry_lsda { ENC_LSDA } else { 0 };
        cu_buf[entry_off + 8..entry_off + 12].copy_from_slice(&(fn_len as u32).to_le_bytes());
        cu_buf[entry_off + 12..entry_off + 16].copy_from_slice(&enc.to_le_bytes());
        cu_relocs.push((entry_off as i32, macho_reloc_info(fn_sym_at(fn_off), false, 3, true, 0)));
        if has_entry_lsda {
            if let Some(ps) = pers_sym {
                cu_relocs.push(((entry_off + 16) as i32, macho_reloc_info(ps, false, 3, true, 0)));
            }
            cu_relocs.push(((entry_off + 24) as i32, macho_reloc_info(lsda_syms[k], false, 3, true, 0)));
        }
    }

    // 4. Serialize `MH_OBJECT` `.o`.
    let size_cmds = (72 + 80 * nsects) + 24 + 24; // LC_SEGMENT_64 + LC_BUILD_VERSION + LC_SYMTAB
    let text_file_off = align_up(32 + size_cmds as u64, 16);
    let ro_file_off = align_up(text_file_off + code_bytes as u64, 16);
    let lsda_file_off = align_up(ro_file_off + m.rodata.len() as u64, 4);
    let data_file_off = align_up(lsda_file_off + lsda.len() as u64, 16);
    let tvars_file_off = align_up(data_file_off + data_buf.len() as u64, 16);
    let tdata_file_off = align_up(tvars_file_off + tvars_buf.len() as u64, 16);
    let cu_file_off = align_up(tdata_file_off + tdata_buf.len() as u64, 8);
    let seg_filesize = (cu_file_off + cu_buf.len() as u64) - text_file_off;
    let seg_vmsize = (tbss_vm + tbss_size).max(1);

    let text_reloff = align_up(text_file_off + seg_filesize, 8);
    let data_reloff = text_reloff + text_relocs.len() as u64 * 8;
    let init_reloff = data_reloff + data_relocs.len() as u64 * 8;
    let tvars_reloff = init_reloff + init_relocs.len() as u64 * 8;
    let tdata_reloff = tvars_reloff + tvars_relocs.len() as u64 * 8;
    let cu_reloff = tdata_reloff + tdata_relocs.len() as u64 * 8;
    let symoff = align_up(cu_reloff + cu_relocs.len() as u64 * 8, 8);

    let all_syms_len = local_syms.len() + extdef_syms.len() + undef_syms.len();
    let mut nlist = Buf::new(all_syms_len * 16);
    let mut strtab = vec![0u8];
    const N_WEAK_REF: u16 = 0x0040;
    for s in local_syms.iter().chain(&extdef_syms).chain(&undef_syms) {
        let strx = strtab.len() as u32;
        strtab.extend_from_slice(s.name.as_bytes());
        strtab.push(0);
        let is_weak_undef = s.n_type == 0x01
            && s.n_sect == 0
            && (m.weak_imports.binary_search(&s.name).is_ok()
                || s.name.strip_prefix('_').is_some_and(|raw| m.weak_imports.binary_search_by(|w| w.as_str().cmp(raw)).is_ok()));
        nlist.u32(strx);
        nlist.0.push(s.n_type);
        nlist.0.push(s.n_sect);
        nlist.u16(if is_weak_undef { N_WEAK_REF } else { 0 });
        nlist.u64(s.n_value);
    }
    while strtab.len() % 8 != 0 {
        strtab.push(0);
    }
    let stroff = symoff + nlist.0.len() as u64;
    let mut obj = vec![0u8; (stroff + strtab.len() as u64) as usize];
    let mut hdr = Buf::new(text_file_off as usize);
    hdr.u32(0xFEED_FACF);
    hdr.u32(if is_x86 { 0x0100_0007 } else { 0x0100_000C });
    hdr.u32(if is_x86 { 3 } else { 0 });
    for v in [1, 3, size_cmds, 0, 0] {
        hdr.u32(v);
    }

    push_segment(&mut hdr, "", 0, seg_vmsize, text_file_off, seg_filesize, 7, nsects, 0);
    let rel_off_if = |rels: &[(i32, u32)], off: u64| if rels.is_empty() { 0 } else { off as u32 };
    push_section_rel(&mut hdr, "__text", "__TEXT", text_vm, code_bytes as u64, text_file_off as u32, 4, rel_off_if(&text_relocs, text_reloff), text_relocs.len() as u32, 0x8000_0400);
    if has_ro {
        push_section(&mut hdr, "__const", "__TEXT", ro_vm, m.rodata.len() as u64, ro_file_off as u32, 4, 0);
    }
    if has_lsda {
        push_section(&mut hdr, "__gcc_except_tab", "__TEXT", lsda_vm, lsda.len() as u64, lsda_file_off as u32, 2, 0);
    }
    if has_data {
        push_section_rel(&mut hdr, "__data", "__DATA", data_vm, data_len, data_file_off as u32, 4, rel_off_if(&data_relocs, data_reloff), data_relocs.len() as u32, 0);
    }
    if m.init_array.is_some() {
        let (vm, len, file) = (data_vm + data_len, data_buf.len() as u64 - data_len, data_file_off + data_len);
        push_section_rel(&mut hdr, "__mod_init_func", "__DATA", vm, len, file as u32, 3, rel_off_if(&init_relocs, init_reloff), init_relocs.len() as u32, S_MOD_INIT_FUNC_POINTERS);
    }
    if has_tvars {
        push_section_rel(&mut hdr, "__thread_vars", "__DATA", tvars_vm, tvars_size, tvars_file_off as u32, 4, rel_off_if(&tvars_relocs, tvars_reloff), tvars_relocs.len() as u32, 0x13);
    }
    if has_tdata {
        push_section_rel(&mut hdr, "__thread_data", "__DATA", tdata_vm, tdata_size, tdata_file_off as u32, 4, rel_off_if(&tdata_relocs, tdata_reloff), tdata_relocs.len() as u32, 0x11);
    }
    if has_cu {
        push_section_rel(&mut hdr, "__compact_unwind", "__LD", cu_vm, cu_size, cu_file_off as u32, 3, rel_off_if(&cu_relocs, cu_reloff), cu_relocs.len() as u32, 0x0200_0000);
    }
    if has_tbss {
        push_section(&mut hdr, "__thread_bss", "__DATA", tbss_vm, tbss_size, 0, 4, 0x12);
    }
    for v in [0x32, 24, 1, 14 << 16, 14 << 16, 0, 2, 24, symoff as u32, all_syms_len as u32, stroff as u32, strtab.len() as u32] {
        hdr.u32(v);
    }
    obj[..hdr.0.len()].copy_from_slice(&hdr.0);

    for (off, data) in [
        (text_file_off, code_buf.as_slice()),
        (ro_file_off, if has_ro { m.rodata.as_slice() } else { &[] }),
        (lsda_file_off, if has_lsda { lsda.as_slice() } else { &[] }),
        (data_file_off, data_buf.as_slice()),
        (tvars_file_off, if has_tvars { tvars_buf.as_slice() } else { &[] }),
        (tdata_file_off, if has_tdata { tdata_buf.as_slice() } else { &[] }),
        (cu_file_off, if has_cu { cu_buf.as_slice() } else { &[] }),
        (symoff, nlist.0.as_slice()),
        (stroff, strtab.as_slice()),
    ] {
        if !data.is_empty() {
            obj[off as usize..off as usize + data.len()].copy_from_slice(data);
        }
    }
    for (base, rels) in [
        (text_reloff, &text_relocs),
        (data_reloff, &data_relocs),
        (init_reloff, &init_relocs),
        (tvars_reloff, &tvars_relocs),
        (tdata_reloff, &tdata_relocs),
        (cu_reloff, &cu_relocs),
    ] {
        for (i, &(addr, info)) in rels.iter().enumerate() {
            let at = base as usize + i * 8;
            obj[at..at + 4].copy_from_slice(&addr.to_le_bytes());
            obj[at + 4..at + 8].copy_from_slice(&info.to_le_bytes());
        }
    }

    let ar = wrap_bsd_archive("concorde.o", &obj, &exported_names);
    tm.file_bytes = ar.len();
    tm.text_bytes = code_bytes;
    write_or_return(pool, out_path, ar, &mut tm, t_all)
}

