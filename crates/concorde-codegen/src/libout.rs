//! `cdylib` (`.dylib` / `.so`) and `staticlib` (`.a` wrapping `MH_OBJECT` / `ET_REL` `.o`) artifact writers.
//!
//! Zero compile-time cost on normal `bin` builds: these entrypoints are only invoked when `--crate-type cdylib` or
//! `--crate-type staticlib` is requested. All writers accept library modules with `m.entry_func == u32::MAX` (no
//! `fn main()`) and export all live symbols from `m.exports` and `m.data_exports`.

use std::mem::MaybeUninit;
use std::path::Path;
use std::time::Instant;

use concorde_cpu::{FxMap, shared_pool};
use concorde_gpu::MetalContext;

use crate::cpu::{CompileError, CpuBackend, CpuTimes, par_chunks, sha256, write_file};
use crate::elf::{ElfArch, ElfConfig, ElfKind, compile_bytes_gpu, compile_collect_gpu};
use crate::ir::{ModuleBuf, Reloc, RelocTarget};
use crate::macho::check_ids_opt;
use crate::macho_fixups::{ImportTable, TLV_DESC, import_table, par_copy_bytes};
use crate::opcodes::*;
use crate::strip::{Funcs, tlv_ranges};
use crate::x86::gpu::{X86GpuBackend, emit_x86_cpu, plan_x86_cpu};

// ============================================================================
// Shared helpers
// ============================================================================

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

fn align16(v: u32) -> u32 {
    (v + 15) & !15
}

struct Buf(Vec<u8>);
impl Buf {
    fn new(cap: usize) -> Self {
        Self(Vec::with_capacity(cap))
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn be32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_be_bytes());
    }
    fn be64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_be_bytes());
    }
    fn name16(&mut self, s: &str) {
        let mut a = [0u8; 16];
        let b = s.as_bytes();
        a[..b.len().min(16)].copy_from_slice(&b[..b.len().min(16)]);
        self.0.extend_from_slice(&a);
    }
    fn cstr_pad(&mut self, s: &str, len: usize) {
        let b = s.as_bytes();
        let n = b.len().min(len.saturating_sub(1));
        self.0.extend_from_slice(&b[..n]);
        self.0.resize(self.0.len() + len - n, 0);
    }
    fn pad_to(&mut self, a: usize) {
        let rem = self.0.len() % a;
        if rem != 0 {
            self.0.resize(self.0.len() + a - rem, 0);
        }
    }
}

fn push_segment(
    b: &mut Buf,
    name: &str,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    prot: u32,
    nsect: u32,
    flags: u32,
) {
    b.u32(0x19); // LC_SEGMENT_64
    b.u32(72 + 80 * nsect);
    b.name16(name);
    b.u64(vmaddr);
    b.u64(vmsize);
    b.u64(fileoff);
    b.u64(filesize);
    b.u32(prot);
    b.u32(prot);
    b.u32(nsect);
    b.u32(flags);
}

#[allow(clippy::too_many_arguments)]
fn push_section_rel(
    b: &mut Buf,
    sect: &str,
    seg: &str,
    addr: u64,
    size: u64,
    off: u32,
    align: u32,
    reloff: u32,
    nreloc: u32,
    flags: u32,
) {
    b.name16(sect);
    b.name16(seg);
    b.u64(addr);
    b.u64(size);
    b.u32(off);
    b.u32(align);
    b.u32(reloff);
    b.u32(nreloc);
    b.u32(flags);
    b.u32(0);
    b.u32(0);
    b.u32(0);
}

fn push_uleb(dst: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        dst.push(byte);
        if v == 0 {
            break;
        }
    }
}

fn uleb_len(mut v: u64) -> usize {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

fn ensure_macho_sym(name: &str) -> String {
    if name.starts_with('_') { name.to_string() } else { format!("_{name}") }
}

fn strip_leading_us(name: &str) -> &str {
    name.strip_prefix('_').unwrap_or(name)
}

/// Build an exact `LC_DYLD_EXPORTS_TRIE` radix trie from `(symbol_name, image_offset)` pairs.
fn build_export_trie_exact(items_in: &[(String, u64)]) -> Vec<u8> {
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

/// Plan `__DATA` with configurable page size (`16 KiB` for ARM64, `4 KiB` for x86_64) for `MH_DYLIB`.
struct DylibDataPlan {
    bytes: Vec<u8>,
    total: u32,
    tvars_off: u32,
    tvars_size: u32,
    tdata_off: u32,
    tdata_size: u32,
    tbss_off: u32,
    tbss_size: u32,
    rebases: Vec<(u32, u32, Reloc)>,
    page_start: Vec<u16>,
    n_fixups: usize,
}

fn plan_dylib_data(m: &ModuleBuf, it: &ImportTable<'_>, funcs: Option<&Funcs>, page_sz: u32) -> DylibDataPlan {
    let data_len = align16(m.data.len() as u32);
    let tvars_off = data_len;
    let tvars_size = m.tlvs.len() as u32 * TLV_DESC;
    let tdata_off = align16(tvars_off + tvars_size);
    let tdata_size = align16(m.tdata.len() as u32);
    let tbss_off = tdata_off + tdata_size;
    let tbss_size = align16(m.tbss_len);
    let total = tbss_off + tbss_size;
    let mut bytes = vec![0u8; total as usize];
    par_copy_bytes(&mut bytes[..m.data.len()], &m.data);
    par_copy_bytes(&mut bytes[tdata_off as usize..tdata_off as usize + m.tdata.len()], &m.tdata);

    let items = &m.data_items;
    let item_live = funcs.map_or(&[][..], |f| &f.item_live[..]);
    let prune_items = !items.is_empty() && item_live.len() == items.len();
    let item_dead = |o: u32| -> bool {
        if !prune_items {
            return false;
        }
        let Some(i) = items.partition_point(|x| x.0 <= o).checked_sub(1) else { return false };
        o < items[i].0 + items[i].1 && !item_live[i]
    };
    let vfe_dead = funcs.map_or(&[][..], |f| &f.vfe_dead[..]);
    let vfe_pruned = |r: &Reloc| {
        !vfe_dead.is_empty() && matches!(r.target, RelocTarget::Func(_)) && vfe_dead.binary_search(&r.at).is_ok()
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
        let Some(k) = tlv_spans.partition_point(|x| x.0 <= o).checked_sub(1) else { return false };
        o < tlv_spans[k].1 && !tlv_live[tlv_spans[k].2]
    };

    let mut all: Vec<Reloc> = m.relocs.iter().copied().filter(|r| !item_dead(r.at) && !vfe_pruned(r)).collect();
    for r in &m.tdata_relocs {
        if !tlv_dead(r.at) {
            all.push(Reloc { at: tdata_off + r.at, ..*r });
        }
    }
    let mut fx: Vec<(u32, bool, usize)> = Vec::with_capacity(all.len() + m.tlvs.len());
    fx.extend(all.iter().enumerate().map(|(i, r)| (r.at, true, i)));
    fx.extend((0..m.tlvs.len()).map(|i| (tvars_off + TLV_DESC * i as u32, false, i)));
    fx.sort_unstable();

    let tlv_import = if m.tlvs.is_empty() {
        0
    } else {
        m.imports.iter().position(|s| s == "__tlv_bootstrap").map_or(0, |i| it.ordinal[i]) as u64
    };
    let tls_base = if m.tdata.is_empty() { tbss_off } else { tdata_off };
    let pages = total.max(1).div_ceil(page_sz) as usize;
    let mut page_start = vec![0xFFFFu16; pages];
    let mut rebases = Vec::with_capacity(all.len());
    for (k, &(at, is_rebase, idx)) in fx.iter().enumerate() {
        let page = (at / page_sz) as usize;
        if page_start[page] == 0xFFFF {
            page_start[page] = (at % page_sz) as u16;
        }
        let next = match fx.get(k + 1) {
            Some(&(nat, ..)) if nat / page_sz == at / page_sz => (nat - at) / 4,
            _ => 0,
        };
        if is_rebase {
            rebases.push((at, next, all[idx]));
        } else {
            let t = m.tlvs[idx];
            let entry = tlv_import | (next as u64) << 51 | (1u64 << 63);
            let a = at as usize;
            bytes[a..a + 8].copy_from_slice(&entry.to_le_bytes());
            let off = if t.zero { tbss_off - tls_base + t.off } else { tdata_off - tls_base + t.off };
            bytes[a + 16..a + 24].copy_from_slice(&(off as u64).to_le_bytes());
        }
    }
    DylibDataPlan {
        bytes,
        total,
        tvars_off,
        tvars_size,
        tdata_off,
        tdata_size,
        tbss_off,
        tbss_size,
        rebases,
        page_start,
        n_fixups: fx.len(),
    }
}

/// Write a Mach-O `MH_DYLIB` (`aarch64-apple-darwin` or `x86_64-apple-darwin`) with `LC_ID_DYLIB`,
/// `LC_DYLD_EXPORTS_TRIE`, `LC_DYLD_CHAINED_FIXUPS` (`DYLD_CHAINED_PTR_64_OFFSET`), `LC_SYMTAB`, and ad-hoc SHA-256
/// `LC_CODE_SIGNATURE` so `dlopen()` + `dlsym()` work natively on macOS!
fn compile_macho_cdylib_inner(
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

    let t = Instant::now();
    let owned_funcs = (dead_strip && m.strip_plan.is_none()).then(|| Funcs::reachable(m));
    let fr: Option<&Funcs> = if dead_strip { owned_funcs.as_ref().or(m.strip_plan.as_deref()) } else { None };
    tm.strip_ms = t.elapsed().as_secs_f64() * 1e3;
    if let Some(f) = fr {
        tm.funcs = f.starts.len();
        tm.kept_funcs = f.live.iter().filter(|&&l| l).count();
    }

    // 1. Plan code (ARM64 via CpuBackend, or x86_64 via Metal GPU / CPU twin).
    let t = Instant::now();
    let be = CpuBackend::new().dead_strip(dead_strip);
    let arm_plan = (!is_x86).then(|| be.plan_code(m, fr));
    let x86_gpu = if is_x86 {
        match gpu.as_deref_mut() {
            Some(ctx) => Some(X86GpuBackend::new(ctx).map_err(CompileError::Other)?),
            None => None,
        }
    } else {
        None
    };
    let x86_plan = if is_x86 {
        Some(match (&x86_gpu, gpu.as_deref()) {
            (Some(g), Some(ctx)) => g.plan_x86_gpu(ctx, m, fr).map_err(CompileError::Other)?,
            _ => plan_x86_cpu(m, fr),
        })
    } else {
        None
    };
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    let code_bytes: u64 = match (&arm_plan, &x86_plan) {
        (Some(p), _) => 4 * p.total_words as u64,
        (_, Some(p)) => p.total_bytes as u64,
        _ => 0,
    };

    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let func_byte = |fid: u32| -> u64 {
        if let Some(p) = &x86_plan {
            p.func_byte_off.get(fid as usize).copied().unwrap_or(0) as u64
        } else {
            let p = arm_plan.as_ref().unwrap();
            let w = if let Some(pl) = &p.placed {
                pl.reloc_func_off.get(fid as usize).copied().unwrap_or(0)
            } else {
                ffo.get(fid as usize).and_then(|&o| p.op_off.get(o as usize)).copied().unwrap_or(0)
            };
            4 * w as u64
        }
    };

    // 2. Plan segments (`VM_BASE = 0`, NO `__PAGEZERO`!).
    let t_img = Instant::now();
    let it = import_table(m);
    let dplan = plan_dylib_data(m, &it, fr, page as u32);
    let ro_present = !m.rodata.is_empty();
    let got_bytes = m.imports.len() as u64 * 8;
    let n_tsect = 1 + u32::from(ro_present);
    let n_gsect = u32::from(got_bytes > 0);
    let n_dsect = u32::from(!m.data.is_empty())
        + u32::from(dplan.tvars_size > 0)
        + u32::from(dplan.tdata_size > 0)
        + u32::from(dplan.tbss_size > 0);

    let extra_len = |s: &str| align_up(24 + s.len() as u64 + 1, 8) as u32;
    let id_dylib_len = extra_len(install_name);
    let sys_dylib_len = extra_len("/usr/lib/libSystem.B.dylib");
    let extra_dylibs_size: u32 = m.dylibs.iter().map(|p| extra_len(p)).sum();

    // Collect live exports for `LC_DYLD_EXPORTS_TRIE` and `LC_SYMTAB`.
    let mut live_fn_exports: Vec<(String, u32)> = Vec::new();
    for (name, f) in &m.exports {
        if name.is_empty() || name.contains('\0') {
            continue;
        }
        let Some(&first) = ffo.get(*f as usize) else { continue };
        let live = match fr {
            None => true,
            Some(fs) => {
                if (*f as usize) < fs.of_id.len() {
                    let r = fs.of_id[*f as usize];
                    r == u32::MAX || fs.live[r as usize]
                } else {
                    fs.holder(first).is_none_or(|r| fs.live[r])
                }
            }
        };
        if live {
            live_fn_exports.push((ensure_macho_sym(name), *f));
        }
    }
    let mut live_data_exports: Vec<(String, u32)> = Vec::new();
    for (name, off) in &m.data_exports {
        if !name.is_empty() && !name.contains('\0') && (*off as usize) <= m.data.len() {
            live_data_exports.push((ensure_macho_sym(name), *off));
        }
    }
    let has_exports = !live_fn_exports.is_empty() || !live_data_exports.is_empty();

    // Load commands:
    // 4 LC_SEGMENT_64 (__TEXT, __DATA_CONST, __DATA, __LINKEDIT)
    // + LC_DYLD_CHAINED_FIXUPS (16) + [LC_DYLD_EXPORTS_TRIE (16)]
    // + LC_SYMTAB (24) + LC_DYSYMTAB (80)
    // + LC_ID_DYLIB (id_dylib_len) + LC_UUID (24) + LC_BUILD_VERSION (24)
    // + LC_LOAD_DYLIB libSystem (sys_dylib_len) + m.dylibs
    // + LC_CODE_SIGNATURE (16)
    let size_cmds: u32 = (72 + 80 * n_tsect)
        + (72 + 80 * n_gsect)
        + (72 + 80 * n_dsect)
        + 72
        + 16 // LC_DYLD_CHAINED_FIXUPS
        + if has_exports { 16 } else { 0 }
        + 24 // LC_SYMTAB
        + 80 // LC_DYSYMTAB
        + id_dylib_len
        + 24 // LC_UUID
        + 24 // LC_BUILD_VERSION
        + sys_dylib_len
        + extra_dylibs_size
        + 16; // LC_CODE_SIGNATURE

    let text_off = align_up(32 + size_cmds as u64, 16);
    let ro_off = align_up(text_off + code_bytes, 16);
    let text_seg_size = align_up(ro_off + m.rodata.len() as u64, page).max(page);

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

    // Build `LC_DYLD_CHAINED_FIXUPS` (4 segments: 0=__TEXT, 1=__DATA_CONST, 2=__DATA, 3=__LINKEDIT;
    // `DYLD_CHAINED_PTR_64_OFFSET = 6`).
    let mut fixups = Buf::new(256);
    let got_pages = (got_bytes.div_ceil(page)).max(1) as u16;
    let has_got_fx = !m.imports.is_empty();
    let has_data_fx = dplan.n_fixups > 0;
    let starts_off = 32u32;
    let mut s_buf = Buf::new(128);
    s_buf.u32(4); // seg_count = 4 (NO __PAGEZERO!)
    let o_s1 = s_buf.0.len();
    for _ in 0..4 {
        s_buf.u32(0);
    }
    if has_got_fx {
        let seg1_off = s_buf.0.len() as u32;
        s_buf.0[o_s1 + 4..o_s1 + 8].copy_from_slice(&seg1_off.to_le_bytes());
        let seg_size = (22 + 2 * got_pages as u32 + 7) & !7;
        s_buf.u32(seg_size);
        s_buf.u16(page as u16);
        s_buf.u16(6); // DYLD_CHAINED_PTR_64_OFFSET
        s_buf.u64(got_off);
        s_buf.u32(0);
        s_buf.u16(got_pages);
        for _ in 0..got_pages {
            s_buf.u16(0);
        }
        s_buf.pad_to(8);
    }
    if has_data_fx {
        let seg2_off = s_buf.0.len() as u32;
        s_buf.0[o_s1 + 8..o_s1 + 12].copy_from_slice(&seg2_off.to_le_bytes());
        let seg_size = (22 + 2 * dplan.page_start.len() as u32 + 7) & !7;
        s_buf.u32(seg_size);
        s_buf.u16(page as u16);
        s_buf.u16(6); // DYLD_CHAINED_PTR_64_OFFSET
        s_buf.u64(data_off);
        s_buf.u32(0);
        s_buf.u16(dplan.page_start.len() as u16);
        for &ps in &dplan.page_start {
            s_buf.u16(ps);
        }
        s_buf.pad_to(8);
    }
    s_buf.pad_to(8);
    let imports_off = starts_off + s_buf.0.len() as u32;
    let mut imp_buf = Buf::new(it.names.len() * 4);
    let mut str_buf = vec![0u8];
    for s in &it.names {
        let off = str_buf.len() as u32;
        str_buf.extend_from_slice(s.as_bytes());
        str_buf.push(0);
        let ord = m.import_lib.get(*s).copied().unwrap_or(1) as u32;
        let entry = ord | (off << 9);
        imp_buf.u32(entry);
    }
    let syms_off = imports_off + imp_buf.0.len() as u32;
    fixups.u32(0);
    fixups.u32(starts_off);
    fixups.u32(imports_off);
    fixups.u32(syms_off);
    fixups.u32(it.names.len() as u32);
    fixups.u32(1); // DYLD_CHAINED_IMPORT
    fixups.u32(0);
    fixups.u32(0);
    fixups.0.extend_from_slice(&s_buf.0);
    fixups.0.extend_from_slice(&imp_buf.0);
    fixups.0.extend_from_slice(&str_buf);
    fixups.pad_to(8);

    // Build `LC_SYMTAB` (external defined symbols for every export so `nm -gU` & debuggers see them).
    let data_sect_idx: u8 = (n_tsect + n_gsect + 1) as u8;
    let mut syms_nlist = Buf::new(export_pairs.len() * 16);
    let mut syms_str = vec![0u8];
    let mut nsyms = 0u32;
    for (name, fid) in &live_fn_exports {
        let strx = syms_str.len() as u32;
        syms_str.extend_from_slice(name.as_bytes());
        syms_str.push(0);
        syms_nlist.u32(strx);
        syms_nlist.0.push(0x0F); // N_EXT | N_SECT
        syms_nlist.0.push(1); // __TEXT,__text
        syms_nlist.u16(0);
        syms_nlist.u64(text_off + func_byte(*fid));
        nsyms += 1;
    }
    for (name, off) in &live_data_exports {
        let strx = syms_str.len() as u32;
        syms_str.extend_from_slice(name.as_bytes());
        syms_str.push(0);
        syms_nlist.u32(strx);
        syms_nlist.0.push(0x0F); // N_EXT | N_SECT
        syms_nlist.0.push(data_sect_idx);
        syms_nlist.u16(0);
        syms_nlist.u64(data_off + *off as u64);
        nsyms += 1;
    }
    while syms_str.len() % 8 != 0 {
        syms_str.push(0);
    }

    let le_off = data_off + data_file_size;
    let trie_off_in_le = align_up(fixups.0.len() as u64, 8);
    let sym_off_in_le = align_up(trie_off_in_le + trie_bytes.len() as u64, 8);
    let str_off_in_le = sym_off_in_le + syms_nlist.0.len() as u64;
    let sig_off = align_up(le_off + str_off_in_le + syms_str.len() as u64, 16);
    let nslots = sig_off.div_ceil(4096) as usize;
    let hash_off = 88u32 + ident.len() as u32 + 1;
    let cd_len = hash_off as usize + nslots * 32;
    let sb_len = 20 + cd_len;
    let sig_size = align_up(sb_len as u64, 16);
    let file_size = (sig_off + sig_size) as usize;
    let le_size = file_size as u64 - le_off;
    let le_vmsize = align_up(le_size, page);
    tm.image_ms = t_img.elapsed().as_secs_f64() * 1e3;

    // 3. Emit code (`VM_BASE = 0`).
    let t_emit = Instant::now();
    let mut out_words = vec![0u32; file_size.div_ceil(4)];
    let mut layout = [0u64; N_LAYOUT];
    layout[LF_TEXT_OFF as usize] = text_off;
    layout[LF_TEXT_WORDS as usize] = arm_plan.as_ref().map_or(0, |p| p.total_words as u64);
    layout[LF_TEXT_VM as usize] = text_off;
    layout[LF_RODATA_VM as usize] = ro_off;
    layout[LF_GOT_VM as usize] = got_off;
    layout[LF_DATA_VM as usize] = data_off;
    layout[LF_TVARS_REL as usize] = dplan.tvars_off as u64;

    if let Some(p) = &arm_plan {
        let mut kept_off: Vec<MaybeUninit<u32>> = Vec::new();
        if fr.is_some() {
            kept_off.reserve_exact(m.n_ops);
            // SAFETY: `MaybeUninit<u32>` needs no initialization.
            unsafe { kept_off.set_len(m.n_ops) };
        }
        let dead_rejects = be.emit_code_words(m, fr, p, &layout, &mut out_words, &mut kept_off)?;
        tm.dead_rejects = dead_rejects;
    } else if let Some(p) = &x86_plan {
        // SAFETY: `out_words` covers at least `file_size` bytes.
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, file_size) };
        let code_slice = &mut out_bytes[text_off as usize..text_off as usize + code_bytes as usize];
        match (&x86_gpu, gpu.as_deref()) {
            (Some(g), Some(ctx)) => g.emit_x86_gpu(ctx, m, p, &layout, code_slice)?,
            _ => emit_x86_cpu(m, p, &layout, code_slice)?,
        }
    }
    tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;

    // 4. Write Mach-O header, segments, load commands, rodata, GOT binds, data rebases, fixups, trie, symtab, signature.
    let t_lay = Instant::now();
    // SAFETY: `out_words` covers at least `file_size` bytes.
    let out = unsafe { std::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, file_size) };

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
    push_section_rel(&mut hdr, "__text", "__TEXT", text_off, code_bytes, text_off as u32, 4, 0, 0, 0x8000_0400);
    if ro_present {
        push_section_rel(&mut hdr, "__const", "__TEXT", ro_off, m.rodata.len() as u64, ro_off as u32, 4, 0, 0, 0);
    }
    push_segment(&mut hdr, "__DATA_CONST", got_off, got_seg_size, got_off, got_seg_size, 3, n_gsect, 0x10);
    if got_bytes > 0 {
        push_section_rel(&mut hdr, "__got", "__DATA_CONST", got_off, got_bytes, got_off as u32, 3, 0, 0, 6);
    }
    push_segment(&mut hdr, "__DATA", data_off, data_seg_size, data_off, data_file_size, 3, n_dsect, 0);
    if !m.data.is_empty() {
        push_section_rel(&mut hdr, "__data", "__DATA", data_off, m.data.len() as u64, data_off as u32, 4, 0, 0, 0);
    }
    if dplan.tvars_size > 0 {
        push_section_rel(
            &mut hdr,
            "__thread_vars",
            "__DATA",
            data_off + dplan.tvars_off as u64,
            dplan.tvars_size as u64,
            (data_off + dplan.tvars_off as u64) as u32,
            4,
            0,
            0,
            0x13,
        );
    }
    if dplan.tdata_size > 0 {
        push_section_rel(
            &mut hdr,
            "__thread_data",
            "__DATA",
            data_off + dplan.tdata_off as u64,
            dplan.tdata_size as u64,
            (data_off + dplan.tdata_off as u64) as u32,
            4,
            0,
            0,
            0x11,
        );
    }
    if dplan.tbss_size > 0 {
        push_section_rel(
            &mut hdr,
            "__thread_bss",
            "__DATA",
            data_off + dplan.tbss_off as u64,
            dplan.tbss_size as u64,
            0,
            4,
            0,
            0,
            0x12,
        );
    }
    push_segment(&mut hdr, "__LINKEDIT", le_off, le_vmsize, le_off, le_size, 1, 0, 0);

    hdr.u32(0x8000_0034); // LC_DYLD_CHAINED_FIXUPS
    hdr.u32(16);
    hdr.u32(le_off as u32);
    hdr.u32(fixups.0.len() as u32);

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
    // ilocalsym=0, nlocalsym=0, iextdefsym=0, nextdefsym=nsyms, iundefsym=nsyms, nundefsym=0
    for v in [0, 0, 0, nsyms, nsyms, 0] {
        hdr.u32(v);
    }
    hdr.0.resize(hdr.0.len() + 48, 0);

    hdr.u32(0xD); // LC_ID_DYLIB
    hdr.u32(id_dylib_len);
    hdr.u32(24);
    hdr.u32(2);
    hdr.u32(1 << 16);
    hdr.u32(1 << 16);
    hdr.cstr_pad(install_name, (id_dylib_len - 24) as usize);

    hdr.u32(0x1B); // LC_UUID
    hdr.u32(24);
    hdr.0.extend_from_slice(if is_x86 { b"ConcordeDylibX86" } else { b"ConcordeDylibA64" });

    hdr.u32(0x32); // LC_BUILD_VERSION (macOS 14.0)
    hdr.u32(24);
    hdr.u32(1);
    hdr.u32(14 << 16);
    hdr.u32(14 << 16);
    hdr.u32(0);

    hdr.u32(0xC); // LC_LOAD_DYLIB libSystem
    hdr.u32(sys_dylib_len);
    hdr.u32(24);
    hdr.u32(2);
    hdr.u32(1356 << 16);
    hdr.u32(1 << 16);
    hdr.cstr_pad("/usr/lib/libSystem.B.dylib", (sys_dylib_len - 24) as usize);
    for p in &m.dylibs {
        let len = extra_len(p);
        hdr.u32(0xC);
        hdr.u32(len);
        hdr.u32(24);
        hdr.u32(2);
        hdr.u32(1 << 16);
        hdr.u32(1 << 16);
        hdr.cstr_pad(p, (len - 24) as usize);
    }

    hdr.u32(0x1D); // LC_CODE_SIGNATURE
    hdr.u32(16);
    hdr.u32(sig_off as u32);
    hdr.u32(sig_size as u32);
    debug_assert_eq!(hdr.0.len(), 32 + size_cmds as usize);
    out[..hdr.0.len()].copy_from_slice(&hdr.0);

    par_copy_bytes(&mut out[ro_off as usize..ro_off as usize + m.rodata.len()], &m.rodata);

    // GOT chained bind entries
    let got_per_page = (page / 8) as usize;
    for (i, &ord) in it.ordinal.iter().enumerate() {
        let last_in_page = i + 1 == it.ordinal.len() || (i + 1) % got_per_page == 0;
        let next: u64 = if last_in_page { 0 } else { 2 };
        let entry = (ord as u64) | (next << 51) | (1u64 << 63);
        let at = got_off as usize + 8 * i;
        out[at..at + 8].copy_from_slice(&entry.to_le_bytes());
    }

    // Data + chained rebase entries (`DYLD_CHAINED_PTR_64_OFFSET`)
    par_copy_bytes(&mut out[data_off as usize..data_off as usize + dplan.bytes.len()], &dplan.bytes);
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
    out[le_off as usize..le_off as usize + fixups.0.len()].copy_from_slice(&fixups.0);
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
    cd.be64(text_seg_size);
    cd.be64(0); // execSegFlags = 0 (dylib, NOT main binary!)
    cd.0.extend_from_slice(ident.as_bytes());
    cd.0.push(0);
    out[sig_off as usize..sig_off as usize + cd.0.len()].copy_from_slice(&cd.0);

    let hashes_base = sig_off as usize + 20 + hash_off as usize;
    let out_ptr = out.as_ptr() as usize;
    let h_ptr = out.as_mut_ptr() as usize + hashes_base;
    par_chunks(pool, nslots, 16, &|lo, hi| {
        for s in lo..hi {
            let start = s * 4096;
            let len = (sig_off as usize - start).min(4096);
            // SAFETY: reads `out[0..sig_off]`, writes disjoint 32-byte slot in `out[hashes_base..]`.
            let digest = unsafe { sha256(std::slice::from_raw_parts((out_ptr as *const u8).add(start), len)) };
            unsafe { std::ptr::copy_nonoverlapping(digest.as_ptr(), (h_ptr as *mut u8).add(s * 32), 32) };
        }
    });
    tm.layout_image_ms = t_lay.elapsed().as_secs_f64() * 1e3;
    tm.file_bytes = file_size;
    tm.text_bytes = code_bytes as usize;

    let t_wr = Instant::now();
    let ret = match out_path {
        Some(p) => {
            write_file(pool, p, out).map_err(CompileError::Other)?;
            None
        }
        None => Some(out.to_vec()),
    };
    tm.write_ms = t_wr.elapsed().as_secs_f64() * 1e3;
    tm.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
    Ok((ret, tm))
}

// ============================================================================
// Archive (`!<arch>\n`) wrappers for `staticlib` (`.a`)
// ============================================================================

fn push_ar_header(dst: &mut Vec<u8>, name: &str, size: usize) {
    let mut hdr = [b' '; 60];
    let nb = name.as_bytes();
    hdr[..nb.len().min(16)].copy_from_slice(&nb[..nb.len().min(16)]);
    // mtime=0, uid=0, gid=0, mode=100644
    hdr[16] = b'0';
    hdr[28] = b'0';
    hdr[34] = b'0';
    hdr[40..46].copy_from_slice(b"100644");
    let sz_s = format!("{size}");
    hdr[48..48 + sz_s.len()].copy_from_slice(sz_s.as_bytes());
    hdr[58] = b'`';
    hdr[59] = b'\n';
    dst.extend_from_slice(&hdr);
}

/// Wrap a Mach-O `MH_OBJECT` `.o` in a BSD `!<arch>\n` `.a` archive with `__.SYMDEF SORTED` for Apple `ld64`/`clang`.
fn wrap_bsd_archive(obj_name: &str, obj_bytes: &[u8], exported_syms: &[String]) -> Vec<u8> {
    let mut syms: Vec<&str> = exported_syms.iter().map(String::as_str).collect();
    syms.sort_unstable();
    syms.dedup();

    // Build `__.SYMDEF SORTED` payload:
    // u32 ranlib_bytes | (strx: u32, member_off: u32) * n | u32 strtab_bytes | strtab (4B aligned)
    let mut strtab = Vec::new();
    let mut strx_list = Vec::with_capacity(syms.len());
    for s in &syms {
        strx_list.push(strtab.len() as u32);
        strtab.extend_from_slice(s.as_bytes());
        strtab.push(0);
    }
    let symdef_name = b"__.SYMDEF SORTED\0\0\0\0"; // 20 bytes (4-byte aligned!)
    let ranlib_bytes = (syms.len() * 8) as u32;
    // Apple `ld64` requires 64-bit Mach-O `.o` member payload (`obj_member_off + 60`) to be 8-byte aligned!
    while strtab.len() % 4 != 0
        || (8 + 60 + symdef_name.len() + 4 + ranlib_bytes as usize + 4 + strtab.len() + 60) % 8 != 0
    {
        strtab.push(0);
    }
    let symdef_payload_len = symdef_name.len() + 4 + ranlib_bytes as usize + 4 + strtab.len();
    let obj_member_off = (8 + 60 + symdef_payload_len + (symdef_payload_len & 1)) as u32;
    debug_assert_eq!((obj_member_off + 60) % 8, 0);

    let mut symdef = Vec::with_capacity(symdef_payload_len);
    symdef.extend_from_slice(symdef_name);
    symdef.extend_from_slice(&ranlib_bytes.to_le_bytes());
    for strx in strx_list {
        symdef.extend_from_slice(&strx.to_le_bytes());
        symdef.extend_from_slice(&obj_member_off.to_le_bytes());
    }
    symdef.extend_from_slice(&(strtab.len() as u32).to_le_bytes());
    symdef.extend_from_slice(&strtab);

    let mut ar = Vec::with_capacity(obj_member_off as usize + 60 + obj_bytes.len() + 2);
    ar.extend_from_slice(b"!<arch>\n");
    push_ar_header(&mut ar, &format!("#1/{}", symdef_name.len()), symdef.len());
    ar.extend_from_slice(&symdef);
    if symdef.len() % 2 != 0 {
        ar.push(b'\n');
    }
    debug_assert_eq!(ar.len() as u32, obj_member_off);
    push_ar_header(&mut ar, obj_name, obj_bytes.len());
    ar.extend_from_slice(obj_bytes);
    if obj_bytes.len() % 2 != 0 {
        ar.push(b'\n');
    }
    ar
}

/// Wrap an ELF64 `ET_REL` `.o` in a GNU/SysV `!<arch>\n` `.a` archive with `/` big-endian symbol index.
fn wrap_gnu_archive(obj_name: &str, obj_bytes: &[u8], exported_syms: &[String]) -> Vec<u8> {
    let mut syms: Vec<&str> = exported_syms.iter().map(String::as_str).collect();
    syms.sort_unstable();
    syms.dedup();

    let mut symtab_names = Vec::new();
    for s in &syms {
        symtab_names.extend_from_slice(s.as_bytes());
        symtab_names.push(0);
    }
    let idx_payload_len = 4 + syms.len() * 4 + symtab_names.len();
    let obj_member_off = (8 + 60 + idx_payload_len + (idx_payload_len & 1)) as u32;

    let mut idx = Vec::with_capacity(idx_payload_len);
    idx.extend_from_slice(&(syms.len() as u32).to_be_bytes());
    for _ in 0..syms.len() {
        idx.extend_from_slice(&obj_member_off.to_be_bytes());
    }
    idx.extend_from_slice(&symtab_names);

    let mut ar = Vec::with_capacity(obj_member_off as usize + 60 + obj_bytes.len() + 2);
    ar.extend_from_slice(b"!<arch>\n");
    push_ar_header(&mut ar, "/", idx.len());
    ar.extend_from_slice(&idx);
    if idx.len() % 2 != 0 {
        ar.push(b'\n');
    }
    debug_assert_eq!(ar.len() as u32, obj_member_off);
    let gnu_name = format!("{obj_name}/");
    push_ar_header(&mut ar, &gnu_name, obj_bytes.len());
    ar.extend_from_slice(obj_bytes);
    if obj_bytes.len() % 2 != 0 {
        ar.push(b'\n');
    }
    ar
}

// ============================================================================
// Mach-O `MH_OBJECT` relocatable `.o` -> `.a` (`staticlib`, ARM64 & x86_64)
// ============================================================================

#[inline]
fn macho_reloc_info(sym: u32, pcrel: bool, length: u32, r_extern: bool, rtype: u32) -> u32 {
    (sym & 0x00FF_FFFF)
        | (u32::from(pcrel) << 24)
        | ((length & 3) << 25)
        | (u32::from(r_extern) << 27)
        | ((rtype & 0xF) << 28)
}

fn compile_macho_staticlib_inner(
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

    let t = Instant::now();
    let owned_funcs = (dead_strip && m.strip_plan.is_none()).then(|| Funcs::reachable(m));
    let fr: Option<&Funcs> = if dead_strip { owned_funcs.as_ref().or(m.strip_plan.as_deref()) } else { None };
    tm.strip_ms = t.elapsed().as_secs_f64() * 1e3;

    // 1. Plan & emit raw code bytes (with dummy layout = 0; external/cross-section holes get real relocations below).
    let t = Instant::now();
    let be = CpuBackend::new().dead_strip(dead_strip);
    let arm_plan = (!is_x86).then(|| be.plan_code(m, fr));
    let x86_gpu = if is_x86 {
        match gpu.as_deref_mut() {
            Some(ctx) => Some(X86GpuBackend::new(ctx).map_err(CompileError::Other)?),
            None => None,
        }
    } else {
        None
    };
    let x86_plan = if is_x86 {
        Some(match (&x86_gpu, gpu.as_deref()) {
            (Some(g), Some(ctx)) => g.plan_x86_gpu(ctx, m, fr).map_err(CompileError::Other)?,
            _ => plan_x86_cpu(m, fr),
        })
    } else {
        None
    };
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    let code_bytes = match (&arm_plan, &x86_plan) {
        (Some(p), _) => 4 * p.total_words as usize,
        (_, Some(p)) => p.total_bytes as usize,
        _ => 0,
    };

    let t_emit = Instant::now();
    let mut layout = [0u64; N_LAYOUT];
    layout[LF_TEXT_OFF as usize] = 0;
    layout[LF_TEXT_WORDS as usize] = arm_plan.as_ref().map_or(0, |p| p.total_words as u64);
    layout[LF_TEXT_VM as usize] = 0;
    layout[LF_RODATA_VM as usize] = 0;
    layout[LF_GOT_VM as usize] = 0;
    layout[LF_DATA_VM as usize] = 0;

    let mut code_buf = vec![0u8; code_bytes];
    let mut kept_off: Vec<MaybeUninit<u32>> = Vec::new();
    if let Some(p) = &arm_plan {
        let mut words = vec![0u32; p.total_words as usize];
        if fr.is_some() {
            kept_off.reserve_exact(m.n_ops);
            // SAFETY: `MaybeUninit<u32>` needs no initialization.
            unsafe { kept_off.set_len(m.n_ops) };
        }
        let dead_rejects = be.emit_code_words(m, fr, p, &layout, &mut words, &mut kept_off)?;
        tm.dead_rejects = dead_rejects;
        for (i, w) in words.iter().enumerate() {
            code_buf[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
    } else if let Some(p) = &x86_plan {
        match (&x86_gpu, gpu.as_deref()) {
            (Some(g), Some(ctx)) => g.emit_x86_gpu(ctx, m, p, &layout, &mut code_buf)?,
            _ => emit_x86_cpu(m, p, &layout, &mut code_buf)?,
        }
    }
    tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;

    let ops = m.ops();
    let n_ops = ops.len();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let op_byte = |i: usize| -> u32 {
        if let Some(p) = &x86_plan {
            p.op_byte_off[i]
        } else {
            let p = arm_plan.as_ref().unwrap();
            let w = match fr {
                // SAFETY: live ops were written by `emit_code_words`.
                Some(_) => unsafe { kept_off[i].assume_init() },
                None => p.op_off[i],
            };
            4 * w
        }
    };
    let func_byte = |fid: u32| -> u64 {
        if let Some(p) = &x86_plan {
            p.func_byte_off.get(fid as usize).copied().unwrap_or(0) as u64
        } else {
            let p = arm_plan.as_ref().unwrap();
            let w = if let Some(pl) = &p.placed {
                pl.reloc_func_off.get(fid as usize).copied().unwrap_or(0)
            } else {
                ffo.get(fid as usize).and_then(|&o| p.op_off.get(o as usize)).copied().unwrap_or(0)
            };
            4 * w as u64
        }
    };

    // 2. Collect live ops, imports, exports, and build `MH_OBJECT` sections & symbol table.
    // Sections: 1 = __TEXT,__text; [__TEXT,__const]; [__DATA,__data]; [__DATA,__thread_vars]; [__DATA,__thread_data]; [__DATA,__thread_bss]
    let has_ro = !m.rodata.is_empty();
    let has_data = !m.data.is_empty();
    let has_tvars = !m.tlvs.is_empty();
    let has_tdata = has_tvars && !m.tdata.is_empty();
    let has_tbss = has_tvars && m.tbss_len > 0;
    let mut next_sect = 2u8;
    let ro_sect = if has_ro { let s = next_sect; next_sect += 1; s } else { 0 };
    let data_sect = if has_data { let s = next_sect; next_sect += 1; s } else { 0 };
    let tvars_sect = if has_tvars { let s = next_sect; next_sect += 1; s } else { 0 };
    let tdata_sect = if has_tdata { let s = next_sect; next_sect += 1; s } else { 0 };
    let tbss_sect = if has_tbss { let s = next_sect; next_sect += 1; s } else { 0 };
    let nsects: u32 = (next_sect - 1) as u32;

    let tvars_size = (m.tlvs.len() as u64) * TLV_DESC as u64;
    let tdata_size = align16(m.tdata.len() as u32) as u64;
    let tbss_size = align16(m.tbss_len) as u64;
    let text_vm: u64 = 0;
    let ro_vm: u64 = align_up(code_bytes as u64, 16);
    let data_vm: u64 = align_up(ro_vm + m.rodata.len() as u64, 16);
    let tvars_vm: u64 = align_up(data_vm + m.data.len() as u64, 16);
    let tdata_vm: u64 = align_up(tvars_vm + tvars_size, 16);
    let tbss_vm: u64 = align_up(tdata_vm + tdata_size, 16);

    let mut live_ranges: Vec<(usize, usize)> = Vec::new();
    if let Some(fs) = fr {
        let pre = fs.starts.first().map_or(n_ops, |&s| (s as usize).min(n_ops));
        if pre > 0 {
            live_ranges.push((0, pre));
        }
        for r in 0..fs.starts.len() {
            if fs.live[r] {
                live_ranges.push((fs.starts[r] as usize, fs.end(r, n_ops) as usize));
            }
        }
    } else {
        live_ranges.push((0, n_ops));
    }

    // Symbol table layout:
    // Local anchors: __concorde_text, [__concorde_rodata], [__concorde_data], [__concorde_tvars], [__concorde_tdata], [__concorde_tbss]
    // Extdef: exported functions + exported statics (deduplicated)
    // Undef: live imports (+ `__tlv_bootstrap` when `has_tvars`)
    struct SymEntry {
        name: String,
        n_type: u8,
        n_sect: u8,
        n_value: u64,
    }
    let mut local_syms: Vec<SymEntry> = Vec::new();
    let sym_text = local_syms.len() as u32;
    local_syms.push(SymEntry { name: "L_concorde_text".into(), n_type: 0x0E, n_sect: 1, n_value: text_vm });
    let sym_ro = if has_ro {
        let idx = local_syms.len() as u32;
        local_syms.push(SymEntry { name: "L_concorde_rodata".into(), n_type: 0x0E, n_sect: ro_sect, n_value: ro_vm });
        Some(idx)
    } else {
        None
    };
    let sym_data = if has_data {
        let idx = local_syms.len() as u32;
        local_syms.push(SymEntry { name: "L_concorde_data".into(), n_type: 0x0E, n_sect: data_sect, n_value: data_vm });
        Some(idx)
    } else {
        None
    };
    let mut sym_tlv_vars: Vec<u32> = Vec::with_capacity(m.tlvs.len());
    let mut sym_tlv_inits: Vec<u32> = Vec::with_capacity(m.tlvs.len());
    if has_tvars {
        for (i, t) in m.tlvs.iter().enumerate() {
            let v_idx = local_syms.len() as u32;
            local_syms.push(SymEntry {
                name: format!("l_concorde_tlv_{i}"),
                n_type: 0x0E,
                n_sect: tvars_sect,
                n_value: tvars_vm + (i as u64) * TLV_DESC as u64,
            });
            sym_tlv_vars.push(v_idx);
            let i_idx = local_syms.len() as u32;
            let (sect, val) = if t.zero {
                (tbss_sect, tbss_vm + t.off as u64)
            } else {
                (tdata_sect, tdata_vm + t.off as u64)
            };
            local_syms.push(SymEntry {
                name: format!("l_concorde_tlv_{i}$tlv$init"),
                n_type: 0x0E,
                n_sect: sect,
                n_value: val,
            });
            sym_tlv_inits.push(i_idx);
        }
    }

    let mut extdef_syms: Vec<SymEntry> = Vec::new();
    let mut exported_names: Vec<String> = Vec::new();
    let mut seen_exp: concorde_cpu::FxSet<String> = concorde_cpu::FxSet::default();
    for (name, f) in &m.exports {
        if name.is_empty() || name.contains('\0') {
            continue;
        }
        let Some(&first) = ffo.get(*f as usize) else { continue };
        let live = fr.is_none_or(|fs| {
            if (*f as usize) < fs.of_id.len() {
                let r = fs.of_id[*f as usize];
                r == u32::MAX || fs.live[r as usize]
            } else {
                fs.holder(first).is_none_or(|r| fs.live[r])
            }
        });
        if live {
            let sname = ensure_macho_sym(name);
            if seen_exp.insert(sname.clone()) {
                exported_names.push(sname.clone());
                extdef_syms.push(SymEntry { name: sname, n_type: 0x0F, n_sect: 1, n_value: text_vm + func_byte(*f) });
            }
        }
    }
    for (name, off) in &m.data_exports {
        if has_data && !name.is_empty() && !name.contains('\0') && (*off as usize) <= m.data.len() {
            let sname = ensure_macho_sym(name);
            if seen_exp.insert(sname.clone()) {
                exported_names.push(sname.clone());
                extdef_syms.push(SymEntry {
                    name: sname,
                    n_type: 0x0F,
                    n_sect: data_sect,
                    n_value: data_vm + *off as u64,
                });
            }
        }
    }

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
        let raw = m.imports.get(imp_idx as usize).map(String::as_str).unwrap_or("_abort");
        get_undef_name(raw)
    };

    // 3. Collect `__text`, `__data`, `__thread_vars`, and `__thread_data` Mach-O relocations.
    let mut text_relocs: Vec<(i32, u32)> = Vec::new();
    for &(lo, hi) in &live_ranges {
        for i in lo..hi {
            let op = ops[i];
            let sub = (op.flags & 7) as u8;
            let off = op_byte(i);
            if !is_x86 {
                let clear_adrp = |buf: &mut [u8], o: usize| {
                    let w = u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) & 0x9F00_001F;
                    buf[o..o + 4].copy_from_slice(&w.to_le_bytes());
                };
                let clear_imm12 = |buf: &mut [u8], o: usize| {
                    let w = u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) & 0xFFC0_03FF;
                    buf[o..o + 4].copy_from_slice(&w.to_le_bytes());
                };
                match op.code {
                    OP_CALLEXT => {
                        let sym = get_undef(op.a);
                        clear_adrp(&mut code_buf, off as usize);
                        clear_imm12(&mut code_buf, off as usize + 4);
                        text_relocs.push((off as i32, macho_reloc_info(sym, true, 2, true, 5))); // GOT_LOAD_PAGE21
                        text_relocs.push((off as i32 + 4, macho_reloc_info(sym, false, 2, true, 6))); // GOT_LOAD_PAGEOFF12
                    }
                    OP_GLOBALADDR if sub == 2 => {
                        let sym = get_undef(op.a);
                        clear_adrp(&mut code_buf, off as usize);
                        clear_imm12(&mut code_buf, off as usize + 4);
                        text_relocs.push((off as i32, macho_reloc_info(sym, true, 2, true, 5)));
                        text_relocs.push((off as i32 + 4, macho_reloc_info(sym, false, 2, true, 6)));
                    }
                    OP_GLOBALADDR if sub == 0 || sub == 1 => {
                        let target_sym = if sub == 0 { sym_data } else { sym_ro };
                        if let Some(sym) = target_sym {
                            clear_adrp(&mut code_buf, off as usize);
                            clear_imm12(&mut code_buf, off as usize + 4);
                            if op.a != 0 {
                                text_relocs.push((off as i32, macho_reloc_info(op.a, false, 2, false, 10))); // ADDEND
                            }
                            text_relocs.push((off as i32, macho_reloc_info(sym, true, 2, true, 3))); // PAGE21
                            if op.a != 0 {
                                text_relocs.push((off as i32 + 4, macho_reloc_info(op.a, false, 2, false, 10)));
                            }
                            text_relocs.push((off as i32 + 4, macho_reloc_info(sym, false, 2, true, 4))); // PAGEOFF12
                        }
                    }
                    OP_TLSADDR if sub == 0 => {
                        if let Some(&sym) = sym_tlv_vars.get(op.a as usize) {
                            clear_adrp(&mut code_buf, off as usize);
                            clear_imm12(&mut code_buf, off as usize + 4);
                            text_relocs.push((off as i32, macho_reloc_info(sym, true, 2, true, 3)));
                            text_relocs.push((off as i32 + 4, macho_reloc_info(sym, false, 2, true, 4)));
                        }
                    }
                    OP_FUNCADDR => {
                        let add = func_byte(op.a) as u32;
                        clear_adrp(&mut code_buf, off as usize);
                        clear_imm12(&mut code_buf, off as usize + 4);
                        if add != 0 {
                            text_relocs.push((off as i32, macho_reloc_info(add, false, 2, false, 10)));
                        }
                        text_relocs.push((off as i32, macho_reloc_info(sym_text, true, 2, true, 3)));
                        if add != 0 {
                            text_relocs.push((off as i32 + 4, macho_reloc_info(add, false, 2, false, 10)));
                        }
                        text_relocs.push((off as i32 + 4, macho_reloc_info(sym_text, false, 2, true, 4)));
                    }
                    OP_CALL if sub == 1 => {
                        let add = func_byte(op.a) as u32;
                        clear_adrp(&mut code_buf, off as usize);
                        clear_imm12(&mut code_buf, off as usize + 4);
                        if add != 0 {
                            text_relocs.push((off as i32, macho_reloc_info(add, false, 2, false, 10)));
                        }
                        text_relocs.push((off as i32, macho_reloc_info(sym_text, true, 2, true, 3)));
                        if add != 0 {
                            text_relocs.push((off as i32 + 4, macho_reloc_info(add, false, 2, false, 10)));
                        }
                        text_relocs.push((off as i32 + 4, macho_reloc_info(sym_text, false, 2, true, 4)));
                    }
                    OP_TAILCALL if sub == 1 => {
                        let add = func_byte(op.a) as u32;
                        let o2 = off + 8;
                        clear_adrp(&mut code_buf, o2 as usize);
                        clear_imm12(&mut code_buf, o2 as usize + 4);
                        if add != 0 {
                            text_relocs.push((o2 as i32, macho_reloc_info(add, false, 2, false, 10)));
                        }
                        text_relocs.push((o2 as i32, macho_reloc_info(sym_text, true, 2, true, 3)));
                        if add != 0 {
                            text_relocs.push((o2 as i32 + 4, macho_reloc_info(add, false, 2, false, 10)));
                        }
                        text_relocs.push((o2 as i32 + 4, macho_reloc_info(sym_text, false, 2, true, 4)));
                    }
                    _ => {}
                }
            } else {
                // x86_64 Mach-O relocations: `disp32` holds the addend in-place.
                match op.code {
                    OP_CALLEXT => {
                        let sym = get_undef(op.a);
                        let at = off as usize + 7;
                        code_buf[at..at + 4].copy_from_slice(&0i32.to_le_bytes());
                        text_relocs.push((at as i32, macho_reloc_info(sym, true, 2, true, 4))); // X86_64_RELOC_GOT
                    }
                    OP_GLOBALADDR if sub == 2 => {
                        let sym = get_undef(op.a);
                        let at = off as usize + 3;
                        code_buf[at..at + 4].copy_from_slice(&0i32.to_le_bytes());
                        text_relocs.push((at as i32, macho_reloc_info(sym, true, 2, true, 3))); // X86_64_RELOC_GOT_LOAD
                    }
                    OP_GLOBALADDR if sub == 0 || sub == 1 => {
                        let target_sym = if sub == 0 { sym_data } else { sym_ro };
                        if let Some(sym) = target_sym {
                            let at = off as usize + 3;
                            code_buf[at..at + 4].copy_from_slice(&(op.a as i32).to_le_bytes());
                            text_relocs.push((at as i32, macho_reloc_info(sym, true, 2, true, 1))); // X86_64_RELOC_SIGNED
                        }
                    }
                    OP_TLSADDR if sub == 0 => {
                        if let Some(&sym) = sym_tlv_vars.get(op.a as usize) {
                            let at = off as usize + 3;
                            code_buf[at..at + 4].copy_from_slice(&0i32.to_le_bytes());
                            text_relocs.push((at as i32, macho_reloc_info(sym, true, 2, true, 1)));
                        }
                    }
                    OP_FUNCADDR => {
                        let at = off as usize + 3;
                        let add = func_byte(op.a) as i32;
                        code_buf[at..at + 4].copy_from_slice(&add.to_le_bytes());
                        text_relocs.push((at as i32, macho_reloc_info(sym_text, true, 2, true, 1)));
                    }
                    _ => {}
                }
            }
        }
    }

    let mut data_buf = m.data.clone();
    let mut data_relocs: Vec<(i32, u32)> = Vec::new();
    if has_data {
        for r in &m.relocs {
            let (sym, val) = match r.target {
                RelocTarget::Func(f) => (Some(sym_text), func_byte(f.0) + r.addend as u64),
                RelocTarget::Rodata(o) => (sym_ro, o as u64 + r.addend as u64),
                RelocTarget::Data(o) => (sym_data, o as u64 + r.addend as u64),
            };
            if let Some(s) = sym {
                let at = r.at as usize;
                data_buf[at..at + 8].copy_from_slice(&val.to_le_bytes());
                data_relocs.push((r.at as i32, macho_reloc_info(s, false, 3, true, 0))); // *_RELOC_UNSIGNED
            }
        }
    }

    let tvars_buf = vec![0u8; tvars_size as usize];
    let mut tvars_relocs: Vec<(i32, u32)> = Vec::new();
    if let Some(boot_sym) = sym_tlv_boot {
        for i in 0..m.tlvs.len() {
            let at = i * TLV_DESC as usize;
            // [0..8]: `__tlv_bootstrap` thunk pointer; [16..24]: per-TLV init symbol (`l_concorde_tlv_i$tlv$init`).
            tvars_relocs.push((at as i32, macho_reloc_info(boot_sym, false, 3, true, 0)));
            tvars_relocs.push(((at + 16) as i32, macho_reloc_info(sym_tlv_inits[i], false, 3, true, 0)));
        }
    }
    let mut tdata_buf = vec![0u8; tdata_size as usize];
    let mut tdata_relocs: Vec<(i32, u32)> = Vec::new();
    if has_tdata {
        tdata_buf[..m.tdata.len()].copy_from_slice(&m.tdata);
        for r in &m.tdata_relocs {
            let (sym, val) = match r.target {
                RelocTarget::Func(f) => (Some(sym_text), func_byte(f.0) + r.addend as u64),
                RelocTarget::Rodata(o) => (sym_ro, o as u64 + r.addend as u64),
                RelocTarget::Data(o) => (sym_data, o as u64 + r.addend as u64),
            };
            if let Some(s) = sym {
                let at = r.at as usize;
                tdata_buf[at..at + 8].copy_from_slice(&val.to_le_bytes());
                tdata_relocs.push((r.at as i32, macho_reloc_info(s, false, 3, true, 0)));
            }
        }
    }

    // 4. Serialize `MH_OBJECT` `.o`.
    let seg_cmd_size = 72 + 80 * nsects;
    let size_cmds = seg_cmd_size + 24 + 24; // LC_SEGMENT_64 + LC_BUILD_VERSION + LC_SYMTAB
    let text_file_off = align_up(32 + size_cmds as u64, 16);
    let ro_file_off = align_up(text_file_off + code_bytes as u64, 16);
    let data_file_off = align_up(ro_file_off + m.rodata.len() as u64, 16);
    let tvars_file_off = align_up(data_file_off + data_buf.len() as u64, 16);
    let tdata_file_off = align_up(tvars_file_off + tvars_buf.len() as u64, 16);
    let seg_filesize = (tdata_file_off + tdata_buf.len() as u64) - text_file_off;
    let seg_vmsize = (tbss_vm + tbss_size).max(1);

    let text_reloff = align_up(text_file_off + seg_filesize, 8);
    let data_reloff = text_reloff + text_relocs.len() as u64 * 8;
    let tvars_reloff = data_reloff + data_relocs.len() as u64 * 8;
    let tdata_reloff = tvars_reloff + tvars_relocs.len() as u64 * 8;
    let symoff = align_up(tdata_reloff + tdata_relocs.len() as u64 * 8, 8);

    let all_syms_len = local_syms.len() + extdef_syms.len() + undef_syms.len();
    let mut nlist = Buf::new(all_syms_len * 16);
    let mut strtab = vec![0u8];
    for s in local_syms.iter().chain(extdef_syms.iter()).chain(undef_syms.iter()) {
        let strx = strtab.len() as u32;
        strtab.extend_from_slice(s.name.as_bytes());
        strtab.push(0);
        nlist.u32(strx);
        nlist.0.push(s.n_type);
        nlist.0.push(s.n_sect);
        nlist.u16(0);
        nlist.u64(s.n_value);
    }
    while strtab.len() % 8 != 0 {
        strtab.push(0);
    }
    let stroff = symoff + nlist.0.len() as u64;
    let obj_size = (stroff + strtab.len() as u64) as usize;

    let mut obj = vec![0u8; obj_size];
    let mut hdr = Buf::new(text_file_off as usize);
    hdr.u32(0xFEED_FACF);
    hdr.u32(if is_x86 { 0x0100_0007 } else { 0x0100_000C });
    hdr.u32(if is_x86 { 3 } else { 0 });
    hdr.u32(1); // MH_OBJECT
    hdr.u32(3); // ncmds
    hdr.u32(size_cmds);
    hdr.u32(0); // flags = 0 (keep contiguous __text for intra-text b/bl)
    hdr.u32(0);

    push_segment(&mut hdr, "", 0, seg_vmsize, text_file_off, seg_filesize, 7, nsects, 0);
    push_section_rel(
        &mut hdr,
        "__text",
        "__TEXT",
        text_vm,
        code_bytes as u64,
        text_file_off as u32,
        4,
        if text_relocs.is_empty() { 0 } else { text_reloff as u32 },
        text_relocs.len() as u32,
        0x8000_0400,
    );
    if has_ro {
        push_section_rel(
            &mut hdr,
            "__const",
            "__TEXT",
            ro_vm,
            m.rodata.len() as u64,
            ro_file_off as u32,
            4,
            0,
            0,
            0,
        );
    }
    if has_data {
        push_section_rel(
            &mut hdr,
            "__data",
            "__DATA",
            data_vm,
            data_buf.len() as u64,
            data_file_off as u32,
            4,
            if data_relocs.is_empty() { 0 } else { data_reloff as u32 },
            data_relocs.len() as u32,
            0,
        );
    }
    if has_tvars {
        push_section_rel(
            &mut hdr,
            "__thread_vars",
            "__DATA",
            tvars_vm,
            tvars_size,
            tvars_file_off as u32,
            4,
            if tvars_relocs.is_empty() { 0 } else { tvars_reloff as u32 },
            tvars_relocs.len() as u32,
            0x13, // S_THREAD_LOCAL_VARIABLES
        );
    }
    if has_tdata {
        push_section_rel(
            &mut hdr,
            "__thread_data",
            "__DATA",
            tdata_vm,
            tdata_size,
            tdata_file_off as u32,
            4,
            if tdata_relocs.is_empty() { 0 } else { tdata_reloff as u32 },
            tdata_relocs.len() as u32,
            0x11, // S_THREAD_LOCAL_REGULAR
        );
    }
    if has_tbss {
        push_section_rel(&mut hdr, "__thread_bss", "__DATA", tbss_vm, tbss_size, 0, 4, 0, 0, 0x12);
    }
    hdr.u32(0x32); // LC_BUILD_VERSION (macOS 14.0)
    hdr.u32(24);
    hdr.u32(1);
    hdr.u32(14 << 16);
    hdr.u32(14 << 16);
    hdr.u32(0);

    hdr.u32(2); // LC_SYMTAB
    hdr.u32(24);
    hdr.u32(symoff as u32);
    hdr.u32(all_syms_len as u32);
    hdr.u32(stroff as u32);
    hdr.u32(strtab.len() as u32);
    obj[..hdr.0.len()].copy_from_slice(&hdr.0);

    obj[text_file_off as usize..text_file_off as usize + code_buf.len()].copy_from_slice(&code_buf);
    if has_ro {
        obj[ro_file_off as usize..ro_file_off as usize + m.rodata.len()].copy_from_slice(&m.rodata);
    }
    if has_data {
        obj[data_file_off as usize..data_file_off as usize + data_buf.len()].copy_from_slice(&data_buf);
    }
    if has_tvars {
        obj[tvars_file_off as usize..tvars_file_off as usize + tvars_buf.len()].copy_from_slice(&tvars_buf);
    }
    if has_tdata {
        obj[tdata_file_off as usize..tdata_file_off as usize + tdata_buf.len()].copy_from_slice(&tdata_buf);
    }
    for (i, &(addr, info)) in text_relocs.iter().enumerate() {
        let at = text_reloff as usize + i * 8;
        obj[at..at + 4].copy_from_slice(&addr.to_le_bytes());
        obj[at + 4..at + 8].copy_from_slice(&info.to_le_bytes());
    }
    for (i, &(addr, info)) in data_relocs.iter().enumerate() {
        let at = data_reloff as usize + i * 8;
        obj[at..at + 4].copy_from_slice(&addr.to_le_bytes());
        obj[at + 4..at + 8].copy_from_slice(&info.to_le_bytes());
    }
    for (i, &(addr, info)) in tvars_relocs.iter().enumerate() {
        let at = tvars_reloff as usize + i * 8;
        obj[at..at + 4].copy_from_slice(&addr.to_le_bytes());
        obj[at + 4..at + 8].copy_from_slice(&info.to_le_bytes());
    }
    for (i, &(addr, info)) in tdata_relocs.iter().enumerate() {
        let at = tdata_reloff as usize + i * 8;
        obj[at..at + 4].copy_from_slice(&addr.to_le_bytes());
        obj[at + 4..at + 8].copy_from_slice(&info.to_le_bytes());
    }
    obj[symoff as usize..symoff as usize + nlist.0.len()].copy_from_slice(&nlist.0);
    obj[stroff as usize..stroff as usize + strtab.len()].copy_from_slice(&strtab);

    let ar = wrap_bsd_archive("concorde.o", &obj, &exported_names);
    tm.file_bytes = ar.len();
    tm.text_bytes = code_bytes;

    let t_wr = Instant::now();
    let ret = match out_path {
        Some(p) => {
            write_file(pool, p, &ar).map_err(CompileError::Other)?;
            None
        }
        None => Some(ar),
    };
    tm.write_ms = t_wr.elapsed().as_secs_f64() * 1e3;
    tm.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
    Ok((ret, tm))
}

// ============================================================================
// ELF64 `ET_REL` relocatable `.o` -> GNU `.a` (`staticlib`, AArch64 & x86_64)
// ============================================================================

fn compile_elf_staticlib_inner(
    m: &mut ModuleBuf,
    cfg: ElfConfig,
    out_path: Option<&Path>,
) -> Result<(Option<Vec<u8>>, CpuTimes), CompileError> {
    check_ids_opt(m, false).map_err(CompileError::Other)?;
    let t_all = Instant::now();
    let mut tm = CpuTimes::default();
    let pool = shared_pool();
    let is_x86 = cfg.arch == ElfArch::X86_64;

    let t = Instant::now();
    let owned_funcs = (cfg.dead_strip && m.strip_plan.is_none()).then(|| Funcs::reachable(m));
    let fr: Option<&Funcs> = if cfg.dead_strip { owned_funcs.as_ref().or(m.strip_plan.as_deref()) } else { None };
    tm.strip_ms = t.elapsed().as_secs_f64() * 1e3;

    let t = Instant::now();
    let be = CpuBackend::new().dead_strip(cfg.dead_strip);
    let arm_plan = (!is_x86).then(|| be.plan_code(m, fr));
    let x86_plan = is_x86.then(|| plan_x86_cpu(m, fr));
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    let code_bytes = match (&arm_plan, &x86_plan) {
        (Some(p), _) => 4 * p.total_words as usize,
        (_, Some(p)) => p.total_bytes as usize,
        _ => 0,
    };

    let t_emit = Instant::now();
    let mut layout = [0u64; N_LAYOUT];
    layout[LF_TEXT_WORDS as usize] = arm_plan.as_ref().map_or(0, |p| p.total_words as u64);
    let mut code_buf = vec![0u8; code_bytes];
    let mut kept_off: Vec<MaybeUninit<u32>> = Vec::new();
    if let Some(p) = &arm_plan {
        let mut words = vec![0u32; p.total_words as usize];
        if fr.is_some() {
            kept_off.reserve_exact(m.n_ops);
            // SAFETY: `MaybeUninit<u32>` needs no initialization.
            unsafe { kept_off.set_len(m.n_ops) };
        }
        let dead_rejects = be.emit_code_words(m, fr, p, &layout, &mut words, &mut kept_off)?;
        tm.dead_rejects = dead_rejects;
        for (i, w) in words.iter().enumerate() {
            code_buf[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
        }
    } else if let Some(p) = &x86_plan {
        emit_x86_cpu(m, p, &layout, &mut code_buf)?;
    }
    tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;

    let ops = m.ops();
    let n_ops = ops.len();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let op_byte = |i: usize| -> u64 {
        if let Some(p) = &x86_plan {
            p.op_byte_off[i] as u64
        } else {
            let p = arm_plan.as_ref().unwrap();
            let w = match fr {
                // SAFETY: live ops were written by `emit_code_words`.
                Some(_) => unsafe { kept_off[i].assume_init() },
                None => p.op_off[i],
            };
            4 * w as u64
        }
    };
    let func_byte = |fid: u32| -> u64 {
        if let Some(p) = &x86_plan {
            p.func_byte_off.get(fid as usize).copied().unwrap_or(0) as u64
        } else {
            let p = arm_plan.as_ref().unwrap();
            let w = if let Some(pl) = &p.placed {
                pl.reloc_func_off.get(fid as usize).copied().unwrap_or(0)
            } else {
                ffo.get(fid as usize).and_then(|&o| p.op_off.get(o as usize)).copied().unwrap_or(0)
            };
            4 * w as u64
        }
    };

    // Sections in ET_REL:
    // [0] NULL, [1] .text, [2] .rodata, [3] .data, [4] .rela.text, [5] .rela.data, [6] .symtab, [7] .strtab, [8] .shstrtab
    const SH_TEXT: u16 = 1;
    const SH_RODATA: u16 = 2;
    const SH_DATA: u16 = 3;

    // Symtab: [0] UNDEF, [1] STT_SECTION .text, [2] STT_SECTION .rodata, [3] STT_SECTION .data,
    // then STB_GLOBAL exports & undefined imports.
    const SYM_TEXT: u32 = 1;
    const SYM_RODATA: u32 = 2;
    const SYM_DATA: u32 = 3;
    const FIRST_GLOBAL: u32 = 4;

    let mut strtab = vec![0u8];
    let mut add_str = |s: &str| -> u32 {
        let o = strtab.len() as u32;
        strtab.extend_from_slice(s.as_bytes());
        strtab.push(0);
        o
    };

    struct ElfSym {
        name: u32,
        info: u8,
        shndx: u16,
        value: u64,
    }
    let mut syms = vec![
        ElfSym { name: 0, info: 0, shndx: 0, value: 0 },
        ElfSym { name: 0, info: 3, shndx: SH_TEXT, value: 0 },   // STB_LOCAL | STT_SECTION
        ElfSym { name: 0, info: 3, shndx: SH_RODATA, value: 0 },
        ElfSym { name: 0, info: 3, shndx: SH_DATA, value: 0 },
    ];
    let mut exported_names: Vec<String> = Vec::new();
    for (name, f) in &m.exports {
        if name.is_empty() || name.contains('\0') {
            continue;
        }
        let Some(&first) = ffo.get(*f as usize) else { continue };
        let live = fr.is_none_or(|fs| {
            if (*f as usize) < fs.of_id.len() {
                let r = fs.of_id[*f as usize];
                r == u32::MAX || fs.live[r as usize]
            } else {
                fs.holder(first).is_none_or(|r| fs.live[r])
            }
        });
        if live {
            let raw = strip_leading_us(name).to_string();
            let noff = add_str(&raw);
            exported_names.push(raw);
            syms.push(ElfSym { name: noff, info: (1 << 4) | 2, shndx: SH_TEXT, value: func_byte(*f) });
        }
    }
    for (name, off) in &m.data_exports {
        if !name.is_empty() && !name.contains('\0') && (*off as usize) <= m.data.len() {
            let raw = strip_leading_us(name).to_string();
            let noff = add_str(&raw);
            exported_names.push(raw);
            syms.push(ElfSym { name: noff, info: (1 << 4) | 1, shndx: SH_DATA, value: *off as u64 });
        }
    }

    let mut imp_to_sym: FxMap<u32, u32> = FxMap::default();
    let mut get_imp_sym = |imp_idx: u32, syms: &mut Vec<ElfSym>| -> u32 {
        *imp_to_sym.entry(imp_idx).or_insert_with(|| {
            let idx = syms.len() as u32;
            let raw = m.imports.get(imp_idx as usize).map(String::as_str).unwrap_or("abort");
            let noff = add_str(strip_leading_us(raw));
            syms.push(ElfSym { name: noff, info: 1 << 4, shndx: 0, value: 0 });
            idx
        })
    };

    let mut live_ranges: Vec<(usize, usize)> = Vec::new();
    if let Some(fs) = fr {
        let pre = fs.starts.first().map_or(n_ops, |&s| (s as usize).min(n_ops));
        if pre > 0 {
            live_ranges.push((0, pre));
        }
        for r in 0..fs.starts.len() {
            if fs.live[r] {
                live_ranges.push((fs.starts[r] as usize, fs.end(r, n_ops) as usize));
            }
        }
    } else {
        live_ranges.push((0, n_ops));
    }

    // Collect `.rela.text` & `.rela.data` (`(offset, sym_idx, rtype, addend)`).
    let mut rela_text: Vec<(u64, u32, u32, i64)> = Vec::new();
    for &(lo, hi) in &live_ranges {
        for i in lo..hi {
            let op = ops[i];
            let sub = (op.flags & 7) as u8;
            let off = op_byte(i);
            if !is_x86 {
                let clear_adrp = |buf: &mut [u8], o: usize| {
                    let w = u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) & 0x9F00_001F;
                    buf[o..o + 4].copy_from_slice(&w.to_le_bytes());
                };
                let clear_imm12 = |buf: &mut [u8], o: usize| {
                    let w = u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) & 0xFFC0_03FF;
                    buf[o..o + 4].copy_from_slice(&w.to_le_bytes());
                };
                match op.code {
                    OP_CALLEXT => {
                        let s = get_imp_sym(op.a, &mut syms);
                        clear_adrp(&mut code_buf, off as usize);
                        clear_imm12(&mut code_buf, off as usize + 4);
                        rela_text.push((off, s, 311, 0)); // R_AARCH64_ADR_GOT_PAGE
                        rela_text.push((off + 4, s, 312, 0)); // R_AARCH64_LD64_GOT_LO12_NC
                    }
                    OP_GLOBALADDR if sub == 2 => {
                        let s = get_imp_sym(op.a, &mut syms);
                        clear_adrp(&mut code_buf, off as usize);
                        clear_imm12(&mut code_buf, off as usize + 4);
                        rela_text.push((off, s, 311, 0));
                        rela_text.push((off + 4, s, 312, 0));
                    }
                    OP_GLOBALADDR if sub == 0 || sub == 1 => {
                        let s = if sub == 0 { SYM_DATA } else { SYM_RODATA };
                        clear_adrp(&mut code_buf, off as usize);
                        clear_imm12(&mut code_buf, off as usize + 4);
                        rela_text.push((off, s, 275, op.a as i64)); // R_AARCH64_ADR_PREL_PG_HI21
                        rela_text.push((off + 4, s, 277, op.a as i64)); // R_AARCH64_ADD_ABS_LO12_NC
                    }
                    OP_FUNCADDR | OP_CALL if op.code == OP_FUNCADDR || sub == 1 => {
                        let add = func_byte(op.a) as i64;
                        clear_adrp(&mut code_buf, off as usize);
                        clear_imm12(&mut code_buf, off as usize + 4);
                        rela_text.push((off, SYM_TEXT, 275, add));
                        rela_text.push((off + 4, SYM_TEXT, 277, add));
                    }
                    _ => {}
                }
            } else {
                match op.code {
                    OP_CALLEXT => {
                        let s = get_imp_sym(op.a, &mut syms);
                        let at = off + 7;
                        code_buf[at as usize..at as usize + 4].copy_from_slice(&0i32.to_le_bytes());
                        rela_text.push((at, s, 9, -4)); // R_X86_64_GOTPCREL
                    }
                    OP_GLOBALADDR if sub == 2 => {
                        let s = get_imp_sym(op.a, &mut syms);
                        let at = off + 3;
                        code_buf[at as usize..at as usize + 4].copy_from_slice(&0i32.to_le_bytes());
                        rela_text.push((at, s, 9, -4));
                    }
                    OP_GLOBALADDR if sub == 0 || sub == 1 => {
                        let s = if sub == 0 { SYM_DATA } else { SYM_RODATA };
                        let at = off + 3;
                        code_buf[at as usize..at as usize + 4].copy_from_slice(&0i32.to_le_bytes());
                        rela_text.push((at, s, 2, op.a as i64 - 4)); // R_X86_64_PC32
                    }
                    OP_FUNCADDR => {
                        let at = off + 3;
                        code_buf[at as usize..at as usize + 4].copy_from_slice(&0i32.to_le_bytes());
                        rela_text.push((at, SYM_TEXT, 2, func_byte(op.a) as i64 - 4));
                    }
                    _ => {}
                }
            }
        }
    }

    let mut rela_data: Vec<(u64, u32, u32, i64)> = Vec::new();
    let abs64_type: u32 = if is_x86 { 1 } else { 257 }; // R_X86_64_64 | R_AARCH64_ABS64
    for r in &m.relocs {
        let (s, add) = match r.target {
            RelocTarget::Func(f) => (SYM_TEXT, func_byte(f.0) as i64 + r.addend as i64),
            RelocTarget::Rodata(o) => (SYM_RODATA, o as i64 + r.addend as i64),
            RelocTarget::Data(o) => (SYM_DATA, o as i64 + r.addend as i64),
        };
        rela_data.push((r.at as u64, s, abs64_type, add));
    }

    // Build `.shstrtab` & layout ET_REL sections.
    let mut shstr = vec![0u8];
    let mut add_sh = |s: &str| -> u32 {
        let o = shstr.len() as u32;
        shstr.extend_from_slice(s.as_bytes());
        shstr.push(0);
        o
    };
    let n_text = add_sh(".text");
    let n_rodata = add_sh(".rodata");
    let n_data = add_sh(".data");
    let n_rela_text = add_sh(".rela.text");
    let n_rela_data = add_sh(".rela.data");
    let n_symtab = add_sh(".symtab");
    let n_strtab = add_sh(".strtab");
    let n_shstrtab = add_sh(".shstrtab");

    let text_off = 64u64;
    let rodata_off = align_up(text_off + code_buf.len() as u64, 16);
    let data_off = align_up(rodata_off + m.rodata.len() as u64, 16);
    let rela_text_off = align_up(data_off + m.data.len() as u64, 8);
    let rela_data_off = rela_text_off + rela_text.len() as u64 * 24;
    let symtab_off = align_up(rela_data_off + rela_data.len() as u64 * 24, 8);
    let symtab_sz = syms.len() as u64 * 24;
    let strtab_off = symtab_off + symtab_sz;
    let shstr_off = strtab_off + strtab.len() as u64;
    let shoff = align_up(shstr_off + shstr.len() as u64, 8);
    let obj_size = (shoff + 9 * 64) as usize;

    let mut obj = vec![0u8; obj_size];
    // ELF64 header (`ET_REL = 1`)
    obj[0..4].copy_from_slice(b"\x7fELF");
    obj[4] = 2;
    obj[5] = 1;
    obj[6] = 1;
    obj[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
    obj[18..20].copy_from_slice(&(if is_x86 { 62u16 } else { 183u16 }).to_le_bytes());
    obj[20..24].copy_from_slice(&1u32.to_le_bytes());
    obj[40..48].copy_from_slice(&shoff.to_le_bytes());
    obj[52..54].copy_from_slice(&64u16.to_le_bytes());
    obj[58..60].copy_from_slice(&64u16.to_le_bytes());
    obj[60..62].copy_from_slice(&9u16.to_le_bytes());
    obj[62..64].copy_from_slice(&8u16.to_le_bytes()); // e_shstrndx

    obj[text_off as usize..text_off as usize + code_buf.len()].copy_from_slice(&code_buf);
    obj[rodata_off as usize..rodata_off as usize + m.rodata.len()].copy_from_slice(&m.rodata);
    obj[data_off as usize..data_off as usize + m.data.len()].copy_from_slice(&m.data);
    for (i, &(off, sym, rt, add)) in rela_text.iter().enumerate() {
        let at = rela_text_off as usize + i * 24;
        obj[at..at + 8].copy_from_slice(&off.to_le_bytes());
        obj[at + 8..at + 16].copy_from_slice(&(((sym as u64) << 32) | rt as u64).to_le_bytes());
        obj[at + 16..at + 24].copy_from_slice(&add.to_le_bytes());
    }
    for (i, &(off, sym, rt, add)) in rela_data.iter().enumerate() {
        let at = rela_data_off as usize + i * 24;
        obj[at..at + 8].copy_from_slice(&off.to_le_bytes());
        obj[at + 8..at + 16].copy_from_slice(&(((sym as u64) << 32) | rt as u64).to_le_bytes());
        obj[at + 16..at + 24].copy_from_slice(&add.to_le_bytes());
    }
    for (i, s) in syms.iter().enumerate() {
        let at = symtab_off as usize + i * 24;
        obj[at..at + 4].copy_from_slice(&s.name.to_le_bytes());
        obj[at + 4] = s.info;
        obj[at + 6..at + 8].copy_from_slice(&s.shndx.to_le_bytes());
        obj[at + 8..at + 16].copy_from_slice(&s.value.to_le_bytes());
    }
    obj[strtab_off as usize..strtab_off as usize + strtab.len()].copy_from_slice(&strtab);
    obj[shstr_off as usize..shstr_off as usize + shstr.len()].copy_from_slice(&shstr);

    let write_sh = |dst: &mut [u8], nm: u32, ty: u32, fl: u64, off: u64, sz: u64, lnk: u32, inf: u32, al: u64, es: u64| {
        dst[0..4].copy_from_slice(&nm.to_le_bytes());
        dst[4..8].copy_from_slice(&ty.to_le_bytes());
        dst[8..16].copy_from_slice(&fl.to_le_bytes());
        dst[24..32].copy_from_slice(&off.to_le_bytes());
        dst[32..40].copy_from_slice(&sz.to_le_bytes());
        dst[40..44].copy_from_slice(&lnk.to_le_bytes());
        dst[44..48].copy_from_slice(&inf.to_le_bytes());
        dst[48..56].copy_from_slice(&al.to_le_bytes());
        dst[56..64].copy_from_slice(&es.to_le_bytes());
    };
    let s = shoff as usize;
    write_sh(&mut obj[s + 64..s + 128], n_text, 1, 6, text_off, code_buf.len() as u64, 0, 0, 16, 0);
    write_sh(&mut obj[s + 128..s + 192], n_rodata, 1, 2, rodata_off, m.rodata.len() as u64, 0, 0, 16, 0);
    write_sh(&mut obj[s + 192..s + 256], n_data, 1, 3, data_off, m.data.len() as u64, 0, 0, 16, 0);
    write_sh(&mut obj[s + 256..s + 320], n_rela_text, 4, 0x40, rela_text_off, rela_text.len() as u64 * 24, 6, 1, 8, 24);
    write_sh(&mut obj[s + 320..s + 384], n_rela_data, 4, 0x40, rela_data_off, rela_data.len() as u64 * 24, 6, 3, 8, 24);
    write_sh(&mut obj[s + 384..s + 448], n_symtab, 2, 0, symtab_off, symtab_sz, 7, FIRST_GLOBAL, 8, 24);
    write_sh(&mut obj[s + 448..s + 512], n_strtab, 3, 0, strtab_off, strtab.len() as u64, 0, 0, 1, 0);
    write_sh(&mut obj[s + 512..s + 576], n_shstrtab, 3, 0, shstr_off, shstr.len() as u64, 0, 0, 1, 0);

    let ar = wrap_gnu_archive("concorde.o", &obj, &exported_names);
    tm.file_bytes = ar.len();
    tm.text_bytes = code_bytes;

    let t_wr = Instant::now();
    let ret = match out_path {
        Some(p) => {
            write_file(pool, p, &ar).map_err(CompileError::Other)?;
            None
        }
        None => Some(ar),
    };
    tm.write_ms = t_wr.elapsed().as_secs_f64() * 1e3;
    tm.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
    Ok((ret, tm))
}

// ============================================================================
// Public Entrypoints (Minute-1 API handshake `#965`)
// ============================================================================

fn dylib_names(path: &str) -> (String, String) {
    let fname = Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or("libconcorde.dylib");
    let install = format!("@rpath/{fname}");
    let ident: String = fname.chars().take(40).collect();
    (install, ident)
}

/// Compile `m` to a signed `aarch64-apple-darwin` `MH_DYLIB` (`.dylib`).
pub fn compile_macho_arm64_cdylib_collect(m: &ModuleBuf, path: &str, dead_strip: bool) -> Result<CpuTimes, CompileError> {
    let (install, ident) = dylib_names(path);
    let r = compile_macho_cdylib_inner(m, false, &install, &ident, dead_strip, Some(Path::new(path)), None);
    if r.is_err() {
        let _ = std::fs::remove_file(path);
    }
    r.map(|x| x.1)
}

/// Compile `m` to an in-memory signed `aarch64-apple-darwin` `MH_DYLIB`.
pub fn compile_macho_arm64_cdylib_bytes(
    m: &ModuleBuf,
    install_name: &str,
    dead_strip: bool,
) -> Result<(Vec<u8>, CpuTimes), String> {
    let ident: String = install_name.chars().take(40).collect();
    match compile_macho_cdylib_inner(m, false, install_name, &ident, dead_strip, None, None) {
        Ok((_, tm)) if !tm.dead_rejects.is_empty() => Err(CompileError::Ops(tm.dead_rejects).message(m)),
        Ok((b, tm)) => Ok((b.ok_or("no Mach-O dylib")?, tm)),
        Err(e) => Err(e.message(m)),
    }
}

/// Compile `m` to an `aarch64-apple-darwin` static archive (`.a` wrapping `MH_OBJECT`).
pub fn compile_macho_arm64_staticlib_collect(
    m: &ModuleBuf,
    path: &str,
    dead_strip: bool,
) -> Result<CpuTimes, CompileError> {
    let r = compile_macho_staticlib_inner(m, false, dead_strip, Some(Path::new(path)), None);
    if r.is_err() {
        let _ = std::fs::remove_file(path);
    }
    r.map(|x| x.1)
}

/// Compile `m` to an in-memory `aarch64-apple-darwin` static archive (`.a`).
pub fn compile_macho_arm64_staticlib_bytes(m: &ModuleBuf, dead_strip: bool) -> Result<(Vec<u8>, CpuTimes), String> {
    match compile_macho_staticlib_inner(m, false, dead_strip, None, None) {
        Ok((_, tm)) if !tm.dead_rejects.is_empty() => Err(CompileError::Ops(tm.dead_rejects).message(m)),
        Ok((b, tm)) => Ok((b.ok_or("no Mach-O staticlib")?, tm)),
        Err(e) => Err(e.message(m)),
    }
}

/// Compile `m` to a signed `x86_64-apple-darwin` `MH_DYLIB` (`.dylib`, Metal GPU when `gpu` is `Some`).
pub fn compile_macho_x86_cdylib_collect(
    m: &ModuleBuf,
    path: &str,
    dead_strip: bool,
    gpu: Option<&mut MetalContext>,
) -> Result<CpuTimes, CompileError> {
    let (install, ident) = dylib_names(path);
    let r = compile_macho_cdylib_inner(m, true, &install, &ident, dead_strip, Some(Path::new(path)), gpu);
    if r.is_err() {
        let _ = std::fs::remove_file(path);
    }
    r.map(|x| x.1)
}

/// Compile `m` to an in-memory signed `x86_64-apple-darwin` `MH_DYLIB`.
pub fn compile_macho_x86_cdylib_bytes(
    m: &ModuleBuf,
    install_name: &str,
    dead_strip: bool,
    gpu: Option<&mut MetalContext>,
) -> Result<(Vec<u8>, CpuTimes), String> {
    let ident: String = install_name.chars().take(40).collect();
    match compile_macho_cdylib_inner(m, true, install_name, &ident, dead_strip, None, gpu) {
        Ok((_, tm)) if !tm.dead_rejects.is_empty() => Err(CompileError::Ops(tm.dead_rejects).message(m)),
        Ok((b, tm)) => Ok((b.ok_or("no Mach-O x86 dylib")?, tm)),
        Err(e) => Err(e.message(m)),
    }
}

/// Compile `m` to an `x86_64-apple-darwin` static archive (`.a` wrapping `MH_OBJECT`).
pub fn compile_macho_x86_staticlib_collect(
    m: &ModuleBuf,
    path: &str,
    dead_strip: bool,
    gpu: Option<&mut MetalContext>,
) -> Result<CpuTimes, CompileError> {
    let r = compile_macho_staticlib_inner(m, true, dead_strip, Some(Path::new(path)), gpu);
    if r.is_err() {
        let _ = std::fs::remove_file(path);
    }
    r.map(|x| x.1)
}

/// Compile `m` to an in-memory `x86_64-apple-darwin` static archive (`.a`).
pub fn compile_macho_x86_staticlib_bytes(
    m: &ModuleBuf,
    dead_strip: bool,
    gpu: Option<&mut MetalContext>,
) -> Result<(Vec<u8>, CpuTimes), String> {
    match compile_macho_staticlib_inner(m, true, dead_strip, None, gpu) {
        Ok((_, tm)) if !tm.dead_rejects.is_empty() => Err(CompileError::Ops(tm.dead_rejects).message(m)),
        Ok((b, tm)) => Ok((b.ok_or("no Mach-O x86 staticlib")?, tm)),
        Err(e) => Err(e.message(m)),
    }
}

/// Compile `m` to an ELF64 shared library (`.so`, `ET_DYN`, `e_entry = 0`, no `PT_INTERP`, `.gnu.hash` exports).
pub fn compile_elf_cdylib_collect(
    m: &mut ModuleBuf,
    mut cfg: ElfConfig,
    path: &str,
    gpu: Option<&mut MetalContext>,
) -> Result<CpuTimes, CompileError> {
    cfg.kind = ElfKind::SharedLib;
    compile_collect_gpu(m, cfg, path, gpu)
}

/// Compile `m` to an in-memory ELF64 shared library (`.so`).
pub fn compile_elf_cdylib_bytes(
    m: &mut ModuleBuf,
    mut cfg: ElfConfig,
    gpu: Option<&mut MetalContext>,
) -> Result<(Vec<u8>, CpuTimes), String> {
    cfg.kind = ElfKind::SharedLib;
    compile_bytes_gpu(m, cfg, gpu)
}

/// Compile `m` to an ELF64 static archive (`.a` wrapping `ET_REL` `.o` for AArch64 or x86_64).
pub fn compile_elf_staticlib_collect(m: &mut ModuleBuf, cfg: ElfConfig, path: &str) -> Result<CpuTimes, CompileError> {
    let r = compile_elf_staticlib_inner(m, cfg, Some(Path::new(path)));
    if r.is_err() {
        let _ = std::fs::remove_file(path);
    }
    r.map(|x| x.1)
}

/// Compile `m` to an in-memory ELF64 static archive (`.a`).
pub fn compile_elf_staticlib_bytes(m: &mut ModuleBuf, cfg: ElfConfig) -> Result<(Vec<u8>, CpuTimes), String> {
    match compile_elf_staticlib_inner(m, cfg, None) {
        Ok((_, tm)) if !tm.dead_rejects.is_empty() => Err(CompileError::Ops(tm.dead_rejects).message(m)),
        Ok((b, tm)) => Ok((b.ok_or("no ELF staticlib")?, tm)),
        Err(e) => Err(e.message(m)),
    }
}
