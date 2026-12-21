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
use crate::elf::{
    ElfArch, ElfConfig, ElfKind, aarch64_cfi_for_prologue, build_dwarf_cies, collect_live_relocs, compile_bytes_gpu,
    compile_collect_gpu, fde_byte_len, is_func_live, patch_lsda_offsets,
};
use crate::ir::{ModuleBuf, Op, Reloc, RelocTarget, with_far_call};
use crate::macho::check_ids_opt;
use crate::macho_fixups::{ImportTable, TLV_DESC, import_table, par_copy_bytes};
use crate::opcodes::*;
use crate::strip::Funcs;
use crate::unwind::{
    ENC_FRAME, ENC_FRAME_X19_X20, ENC_FRAME_X21_X22, ENC_FRAME_X23_X24, ENC_FRAME_X25_X26, ENC_FRAMELESS, ENC_LSDA,
    ENC_PERSONALITY1, push_lsda_bounded,
};
use crate::x86::gpu::{X86GpuBackend, emit_x86_cpu, plan_x86_cpu};
use crate::x86::macho_x86::x86_cfi_for_prologue;

// ============================================================================
// Shared helpers (also reused by `x86::macho_x86`)
// ============================================================================

pub(crate) fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

pub(crate) fn align16(v: u32) -> u32 {
    (v + 15) & !15
}

pub(crate) struct Buf(pub(crate) Vec<u8>);
impl Buf {
    pub(crate) fn new(cap: usize) -> Self {
        Self(Vec::with_capacity(cap))
    }
    pub(crate) fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub(crate) fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub(crate) fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    pub(crate) fn be32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_be_bytes());
    }
    pub(crate) fn be64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_be_bytes());
    }
    pub(crate) fn name16(&mut self, s: &str) {
        let mut a = [0u8; 16];
        let b = s.as_bytes();
        a[..b.len().min(16)].copy_from_slice(&b[..b.len().min(16)]);
        self.0.extend_from_slice(&a);
    }
    pub(crate) fn cstr_pad(&mut self, s: &str, len: usize) {
        let b = s.as_bytes();
        let n = b.len().min(len.saturating_sub(1));
        self.0.extend_from_slice(&b[..n]);
        self.0.resize(self.0.len() + len - n, 0);
    }
    pub(crate) fn pad_to(&mut self, a: usize) {
        let rem = self.0.len() % a;
        if rem != 0 {
            self.0.resize(self.0.len() + a - rem, 0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_segment(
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
pub(crate) fn push_section_rel(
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_section(b: &mut Buf, sect: &str, seg: &str, addr: u64, size: u64, off: u32, align: u32, flags: u32) {
    push_section_rel(b, sect, seg, addr, size, off, align, 0, 0, flags);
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

/// Plan `__DATA` with configurable page size (`16 KiB` for ARM64, `4 KiB` for x86_64) for Mach-O images.
pub(crate) struct MachoDataPlan {
    pub(crate) bytes: Vec<u8>,
    pub(crate) total: u32,
    pub(crate) tvars_off: u32,
    pub(crate) tvars_size: u32,
    pub(crate) tdata_off: u32,
    pub(crate) tdata_size: u32,
    pub(crate) tbss_off: u32,
    pub(crate) tbss_size: u32,
    pub(crate) rebases: Vec<(u32, u32, Reloc)>,
    pub(crate) page_start: Vec<u16>,
    pub(crate) n_fixups: usize,
}

pub(crate) fn plan_macho_data(m: &ModuleBuf, it: &ImportTable<'_>, funcs: Option<&Funcs>, page_sz: u32) -> MachoDataPlan {
    let tvars_off = align16(m.data.len() as u32);
    let tvars_size = m.tlvs.len() as u32 * TLV_DESC;
    let tdata_off = align16(tvars_off + tvars_size);
    let tdata_size = align16(m.tdata.len() as u32);
    let tbss_off = tdata_off + tdata_size;
    let tbss_size = align16(m.tbss_len);
    let total = tbss_off + tbss_size;
    let mut bytes = vec![0u8; total as usize];
    par_copy_bytes(&mut bytes[..m.data.len()], &m.data);
    par_copy_bytes(&mut bytes[tdata_off as usize..tdata_off as usize + m.tdata.len()], &m.tdata);

    let (mut all, tdata_relocs) = collect_live_relocs(m, funcs);
    all.extend(tdata_relocs.into_iter().map(|r| Reloc { at: tdata_off + r.at, ..r }));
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
    MachoDataPlan {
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
        let ord = m.import_lib.get(*s).copied().unwrap_or(1) as u32;
        imp_buf.u32(ord | (off << 9));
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

/// Planned AArch64 (`CpuBackend`) or `x86_64` (Metal GPU / CPU twin) code for library writers.
struct DualCodePlan {
    be: CpuBackend,
    arm: Option<crate::cpu::CodePlan>,
    x86_gpu: Option<X86GpuBackend>,
    x86: Option<crate::x86::gpu::X86CodePlan>,
    code_bytes: usize,
}

impl DualCodePlan {
    fn plan(
        m: &ModuleBuf,
        is_x86: bool,
        dead_strip: bool,
        fr: Option<&Funcs>,
        gpu: &mut Option<&mut MetalContext>,
    ) -> Result<Self, CompileError> {
        let be = CpuBackend::new().dead_strip(dead_strip);
        let arm = (!is_x86).then(|| be.plan_code(m, fr));
        let x86_gpu = if is_x86 {
            match gpu.as_deref_mut() {
                Some(ctx) => Some(X86GpuBackend::new(ctx).map_err(CompileError::Other)?),
                None => None,
            }
        } else {
            None
        };
        let x86 = if is_x86 {
            Some(match (&x86_gpu, gpu.as_deref()) {
                (Some(g), Some(ctx)) => g.plan_x86_gpu(ctx, m, fr).map_err(CompileError::Other)?,
                _ => plan_x86_cpu(m, fr),
            })
        } else {
            None
        };
        let code_bytes = match (&arm, &x86) {
            (Some(p), _) => 4 * p.total_words as usize,
            (_, Some(p)) => p.total_bytes as usize,
            _ => 0,
        };
        Ok(Self { be, arm, x86_gpu, x86, code_bytes })
    }

    fn emit_bytes(
        &self,
        m: &ModuleBuf,
        fr: Option<&Funcs>,
        layout: &[u64; N_LAYOUT],
        gpu: &Option<&mut MetalContext>,
    ) -> Result<(Vec<u8>, Vec<MaybeUninit<u32>>, Vec<(u32, &'static str)>), CompileError> {
        let mut code_buf = vec![0u8; self.code_bytes];
        let mut kept_off: Vec<MaybeUninit<u32>> = Vec::new();
        let mut dead_rejects = Vec::new();
        if let Some(p) = &self.arm {
            let mut words = vec![0u32; p.total_words as usize];
            if fr.is_some() {
                kept_off.reserve_exact(m.n_ops);
                // SAFETY: `MaybeUninit<u32>` needs no initialization.
                unsafe { kept_off.set_len(m.n_ops) };
            }
            dead_rejects = self.be.emit_code_words(m, fr, p, layout, &mut words, &mut kept_off)?;
            for (i, w) in words.iter().enumerate() {
                code_buf[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
            }
        } else if let Some(p) = &self.x86 {
            match (&self.x86_gpu, gpu.as_deref()) {
                (Some(g), Some(ctx)) => g.emit_x86_gpu(ctx, m, p, layout, &mut code_buf)?,
                _ => emit_x86_cpu(m, p, layout, &mut code_buf)?,
            }
        }
        Ok((code_buf, kept_off, dead_rejects))
    }

    fn func_byte(&self, ffo: &[u32], fid: u32) -> u64 {
        if let Some(p) = &self.x86 {
            p.func_byte_off.get(fid as usize).copied().unwrap_or(0) as u64
        } else {
            let p = self.arm.as_ref().unwrap();
            let w = if let Some(pl) = &p.placed {
                pl.reloc_func_off.get(fid as usize).copied().unwrap_or(0)
            } else {
                ffo.get(fid as usize).and_then(|&o| p.op_off.get(o as usize)).copied().unwrap_or(0)
            };
            4 * w as u64
        }
    }

    fn op_byte(&self, fr: Option<&Funcs>, kept_off: &[MaybeUninit<u32>], i: usize) -> u32 {
        if let Some(p) = &self.x86 {
            p.op_byte_off[i]
        } else {
            let p = self.arm.as_ref().unwrap();
            let w = match fr {
                // SAFETY: live ops were written by `emit_code_words`.
                Some(_) => unsafe { kept_off[i].assume_init() },
                None => p.op_off[i],
            };
            4 * w
        }
    }

    fn op_byte_or_end(&self, fr: Option<&Funcs>, kept_off: &[MaybeUninit<u32>], n_ops: usize, i: u32) -> u64 {
        if (i as usize) >= n_ops {
            self.code_bytes as u64
        } else {
            self.op_byte(fr, kept_off, i as usize) as u64
        }
    }

    fn far_calls(&self) -> bool {
        self.arm.as_ref().is_some_and(|p| p.far_calls)
    }
}

struct LiveFn {
    start_op: u32,
    end_op: u32,
    next_live_op: u32,
    has_pads: bool,
    prologue: Op,
    lsda_off: u32,
}

fn collect_live_fns(ops: &[Op], fr: Option<&Funcs>) -> Vec<LiveFn> {
    let n_ops = ops.len();
    let mut live_fns = Vec::new();
    if let Some(fs) = fr {
        for r in 0..fs.starts.len() {
            if fs.live[r] {
                let s = fs.starts[r];
                live_fns.push(LiveFn {
                    start_op: s,
                    end_op: fs.end(r, n_ops),
                    next_live_op: n_ops as u32,
                    has_pads: fs.pads[r],
                    prologue: ops[s as usize],
                    lsda_off: u32::MAX,
                });
            }
        }
    } else {
        let (starts, pads) = crate::unwind::functions(ops);
        for (r, &s) in starts.iter().enumerate() {
            let e = starts.get(r + 1).copied().unwrap_or(n_ops as u32);
            live_fns.push(LiveFn {
                start_op: s,
                end_op: e,
                next_live_op: n_ops as u32,
                has_pads: pads[r],
                prologue: ops[s as usize],
                lsda_off: u32::MAX,
            });
        }
    }
    for i in 0..live_fns.len() {
        live_fns[i].next_live_op = live_fns.get(i + 1).map_or(n_ops as u32, |n| n.start_op);
    }
    live_fns
}

fn build_lsda_table(
    m: &ModuleBuf,
    code: &DualCodePlan,
    live_fns: &mut [LiveFn],
) -> Result<(Vec<u8>, Vec<[u32; 4]>), CompileError> {
    let mut lsda = Vec::new();
    let mut lsda_recs = Vec::new();
    if m.personality.is_none() {
        return Ok((lsda, lsda_recs));
    }
    let ops = m.ops();
    let blocks = &m.block_first_op.as_slice()[..m.n_blocks];
    let far_calls = code.far_calls();
    let mut sites = Vec::new();
    for lf in live_fns.iter_mut() {
        if !lf.has_pads {
            continue;
        }
        let min_byte_bound = if let Some(xp) = &code.x86 {
            let s_b = xp.op_byte_off.get(lf.start_op as usize).copied().unwrap_or(xp.total_bytes);
            let e_b = xp.op_byte_off.get(lf.next_live_op as usize).copied().unwrap_or(xp.total_bytes);
            e_b.saturating_sub(s_b) as u64
        } else {
            0
        };
        lf.lsda_off = lsda.len() as u32;
        if let Some(bad) = push_lsda_bounded(
            ops,
            blocks,
            lf.start_op,
            lf.end_op,
            lf.next_live_op,
            far_calls,
            min_byte_bound,
            &mut sites,
            &mut lsda,
            &mut lsda_recs,
        ) {
            return Err(CompileError::Other(format!(
                "codegen error at op {bad}: landing pad names a block that does not exist"
            )));
        }
    }
    Ok((lsda, lsda_recs))
}

/// Compact unwind encoding (without `ENC_LSDA` / `ENC_PERSONALITY1` bits) for a function's `OP_PROLOGUE`.
fn compact_unwind_encoding(is_x86: bool, prologue: Op, has_pads: bool) -> u32 {
    if is_x86 {
        if prologue.code != OP_PROLOGUE {
            return 0x0100_0000; // UNWIND_X86_64_MODE_RBP_FRAME
        }
        match (prologue.ty, prologue.flags & 7) {
            (TY_I64, 4) if !has_pads => 0x0201_0000, // UNWIND_X86_64_MODE_STACK_IMMD (8 B return address)
            (TY_I64, 5) | (TY_PTR, 3) => 0x0102_0011, // RBP_FRAME: rbx@-8, r12@-16
            (TY_I64, 6 | 7) => 0x0104_08D1,           // RBP_FRAME: rbx..-32 (4 regs)
            (TY_PTR, 4..=7) => 0x0105_58D1,           // RBP_FRAME: rbx..-40 (5 regs)
            _ => 0x0100_0000,                         // RBP_FRAME: no saved GPRs
        }
    } else {
        if prologue.code != OP_PROLOGUE {
            return ENC_FRAME;
        }
        match (prologue.ty, prologue.flags & 7) {
            (TY_I64, 4) if !has_pads => ENC_FRAMELESS,
            (TY_I64, 5) | (TY_PTR, 3) => ENC_FRAME | ENC_FRAME_X19_X20,
            (TY_I64, 6 | 7) => ENC_FRAME | ENC_FRAME_X19_X20 | ENC_FRAME_X21_X22,
            (TY_PTR, 4 | 5) => ENC_FRAME | ENC_FRAME_X19_X20 | ENC_FRAME_X21_X22 | ENC_FRAME_X23_X24,
            (TY_PTR, 6 | 7) => {
                ENC_FRAME | ENC_FRAME_X19_X20 | ENC_FRAME_X21_X22 | ENC_FRAME_X23_X24 | ENC_FRAME_X25_X26
            }
            _ => ENC_FRAME,
        }
    }
}

/// Coalesced compact unwind entries `(live_fn_idx, encoding)` matching `unwind.rs` (511 entries per regular page).
fn compact_unwind_entries(is_x86: bool, has_pers: bool, live_fns: &[LiveFn]) -> Vec<(usize, u32)> {
    let mut ents: Vec<(usize, u32)> = Vec::new();
    for (idx, lf) in live_fns.iter().enumerate() {
        let has_lsda = has_pers && lf.lsda_off != u32::MAX;
        let base_enc = compact_unwind_encoding(is_x86, lf.prologue, has_lsda);
        if has_lsda {
            ents.push((idx, base_enc | ENC_LSDA | ENC_PERSONALITY1));
        } else if ents.last().is_none_or(|e| e.1 != base_enc) {
            ents.push((idx, base_enc));
        }
    }
    ents
}

const UNWIND_PAGE_ENTRIES: usize = 511;

fn macho_unwind_info_len(has_pers: bool, ents: &[(usize, u32)], n_lsdas: usize) -> usize {
    if ents.is_empty() {
        return 0;
    }
    let pers_count = usize::from(has_pers);
    let n_pages = ents.len().div_ceil(UNWIND_PAGE_ENTRIES);
    let index_off = 28 + 4 * pers_count;
    let lsda_index_off = index_off + 12 * (n_pages + 1);
    let mut total = lsda_index_off + 8 * n_lsdas;
    for p in 0..n_pages {
        let cnt = (ents.len() - p * UNWIND_PAGE_ENTRIES).min(UNWIND_PAGE_ENTRIES);
        total += 8 + 8 * cnt;
    }
    total
}

#[allow(clippy::too_many_arguments)]
fn build_macho_unwind_info(
    has_pers: bool,
    pers_data_img_off: u32,
    text_off: u64,
    code_bytes: u64,
    lsda_sec_off: u64,
    live_fns: &[LiveFn],
    ents: &[(usize, u32)],
    op_byte: impl Fn(u32) -> u64,
) -> Vec<u8> {
    if ents.is_empty() {
        return Vec::new();
    }
    let pers_count = u32::from(has_pers);
    let n_pages = ents.len().div_ceil(UNWIND_PAGE_ENTRIES);
    let lsda_fns: Vec<usize> =
        live_fns.iter().enumerate().filter(|(_, lf)| has_pers && lf.lsda_off != u32::MAX).map(|(i, _)| i).collect();
    let pers_off = 28u32;
    let index_off = pers_off + 4 * pers_count;
    let lsda_index_off = index_off + 12 * (n_pages as u32 + 1);
    let mut page_offs = Vec::with_capacity(n_pages);
    let mut cur = lsda_index_off + 8 * lsda_fns.len() as u32;
    for p in 0..n_pages {
        page_offs.push(cur);
        let cnt = (ents.len() - p * UNWIND_PAGE_ENTRIES).min(UNWIND_PAGE_ENTRIES) as u32;
        cur += 8 + 8 * cnt;
    }

    let mut b = Buf::new(cur as usize);
    for v in [1u32, pers_off, 0, pers_off, pers_count, index_off, n_pages as u32 + 1] {
        b.u32(v);
    }
    if has_pers {
        b.u32(pers_data_img_off);
    }
    let mut lsda_before = 0u32;
    for p in 0..n_pages {
        let page = &ents[p * UNWIND_PAGE_ENTRIES..((p + 1) * UNWIND_PAGE_ENTRIES).min(ents.len())];
        let fn_off = (text_off + op_byte(live_fns[page[0].0].start_op)) as u32;
        b.u32(fn_off);
        b.u32(page_offs[p]);
        b.u32(lsda_index_off + 8 * lsda_before);
        lsda_before += page.iter().filter(|e| e.1 & ENC_LSDA != 0).count() as u32;
    }
    // Sentinel first-level index entry
    b.u32((text_off + code_bytes) as u32);
    b.u32(0);
    b.u32(lsda_index_off + 8 * lsda_before);

    for &fi in &lsda_fns {
        let lf = &live_fns[fi];
        b.u32((text_off + op_byte(lf.start_op)) as u32);
        b.u32((lsda_sec_off + lf.lsda_off as u64) as u32);
    }
    for p in 0..n_pages {
        let page = &ents[p * UNWIND_PAGE_ENTRIES..((p + 1) * UNWIND_PAGE_ENTRIES).min(ents.len())];
        b.u32(2); // UNWIND_SECOND_LEVEL_REGULAR
        b.u16(8);
        b.u16(page.len() as u16);
        for &(fi, enc) in page {
            b.u32((text_off + op_byte(live_fns[fi].start_op)) as u32);
            b.u32(enc);
        }
    }
    debug_assert_eq!(b.0.len(), cur as usize);
    b.0
}

fn live_op_ranges(fr: Option<&Funcs>, n_ops: usize) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    if let Some(fs) = fr {
        let pre = fs.starts.first().map_or(n_ops, |&s| (s as usize).min(n_ops));
        if pre > 0 {
            ranges.push((0, pre));
        }
        for r in 0..fs.starts.len() {
            if fs.live[r] {
                ranges.push((fs.starts[r] as usize, fs.end(r, n_ops) as usize));
            }
        }
    } else {
        ranges.push((0, n_ops));
    }
    ranges
}

fn clear_arm64_adrp_pair(buf: &mut [u8], o: usize) {
    let w0 = u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) & 0x9F00_001F;
    buf[o..o + 4].copy_from_slice(&w0.to_le_bytes());
    let w1 = u32::from_le_bytes(buf[o + 4..o + 8].try_into().unwrap()) & 0xFFC0_03FF;
    buf[o + 4..o + 8].copy_from_slice(&w1.to_le_bytes());
}

fn clear_arm64_tlsdesc_seq(buf: &mut [u8], o: usize) {
    let w0 = u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) & 0x9F00_001F;
    buf[o..o + 4].copy_from_slice(&w0.to_le_bytes());
    let w1 = u32::from_le_bytes(buf[o + 4..o + 8].try_into().unwrap()) & 0xFFC0_03FF;
    buf[o + 4..o + 8].copy_from_slice(&w1.to_le_bytes());
    let w2 = u32::from_le_bytes(buf[o + 8..o + 12].try_into().unwrap()) & 0xFFC0_03FF;
    buf[o + 8..o + 12].copy_from_slice(&w2.to_le_bytes());
}

fn write_or_return(
    pool: &concorde_cpu::Pool,
    out_path: Option<&Path>,
    bytes: Vec<u8>,
    tm: &mut CpuTimes,
    t_all: Instant,
) -> Result<(Option<Vec<u8>>, CpuTimes), CompileError> {
    let t_wr = Instant::now();
    let ret = match out_path {
        Some(p) => {
            write_file(pool, p, &bytes).map_err(CompileError::Other)?;
            None
        }
        None => Some(bytes),
    };
    tm.write_ms = t_wr.elapsed().as_secs_f64() * 1e3;
    tm.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
    Ok((ret, std::mem::take(tm)))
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
    let code = DualCodePlan::plan(m, is_x86, dead_strip, fr, &mut gpu)?;
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    let code_bytes = code.code_bytes as u64;
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let func_byte = |fid: u32| code.func_byte(ffo, fid);

    // 2. Plan unwind tables (`__TEXT,__unwind_info` + `__TEXT,__gcc_except_tab`) and segments (`VM_BASE = 0`, NO `__PAGEZERO`!).
    let t_img = Instant::now();
    let ops = m.ops();
    let has_pers = m.personality.is_some();
    let mut live_fns = collect_live_fns(ops, fr);
    let (mut lsda, lsda_recs) = build_lsda_table(m, &code, &mut live_fns)?;
    let unwind_ents = compact_unwind_entries(is_x86, has_pers, &live_fns);
    let n_lsdas = live_fns.iter().filter(|lf| has_pers && lf.lsda_off != u32::MAX).count();
    let unwind_info_len = macho_unwind_info_len(has_pers, &unwind_ents, n_lsdas) as u64;
    let has_unwind = unwind_info_len > 0;
    let has_lsda = !lsda.is_empty();

    let it = import_table(m);
    let dplan = plan_macho_data(m, &it, fr, page as u32);
    let ro_present = !m.rodata.is_empty();
    let got_bytes = m.imports.len() as u64 * 8;
    let n_tsect = 1 + u32::from(ro_present) + u32::from(has_unwind) + u32::from(has_lsda);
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
        if !name.is_empty() && !name.contains('\0') {
            if let Some(&first) = ffo.get(*f as usize) {
                if is_func_live(fr, *f, first) {
                    live_fn_exports.push((ensure_macho_sym(name), *f));
                }
            }
        }
    }
    let mut live_data_exports: Vec<(String, u32)> = Vec::new();
    for (name, off) in &m.data_exports {
        if !name.is_empty() && !name.contains('\0') && (*off as usize) <= m.data.len() {
            live_data_exports.push((ensure_macho_sym(name), *off));
        }
    }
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
    for (name, fid) in &live_fn_exports {
        push_ext_sym(name, 1, text_off + func_byte(*fid));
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
    layout[LF_TEXT_WORDS as usize] = code.arm.as_ref().map_or(0, |p| p.total_words as u64);
    layout[LF_TEXT_VM as usize] = text_off;
    layout[LF_RODATA_VM as usize] = ro_off;
    layout[LF_GOT_VM as usize] = got_off;
    layout[LF_DATA_VM as usize] = data_off;
    layout[LF_TVARS_REL as usize] = dplan.tvars_off as u64;

    let (code_buf, kept_off, dead_rejects) = code.emit_bytes(m, fr, &layout, &gpu)?;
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
    push_section(&mut hdr, "__text", "__TEXT", text_off, code_bytes, text_off as u32, 4, 0x8000_0400);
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
    if !m.data.is_empty() {
        push_section(&mut hdr, "__data", "__DATA", data_off, m.data.len() as u64, data_off as u32, 4, 0);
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
    push_segment(&mut hdr, "__LINKEDIT", le_off, le_vmsize, le_off, le_size, 1, 0, 0);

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
        let op_byte_fn = |i: u32| code.op_byte_or_end(fr, &kept_off, m.n_ops, i);
        if has_lsda {
            patch_lsda_offsets(&mut lsda, &lsda_recs, op_byte_fn);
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
    let code = DualCodePlan::plan(m, is_x86, dead_strip, fr, &mut gpu)?;
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    let code_bytes = code.code_bytes;
    let t_emit = Instant::now();
    let mut layout = [0u64; N_LAYOUT];
    layout[LF_TEXT_WORDS as usize] = code.arm.as_ref().map_or(0, |p| p.total_words as u64);
    let (mut code_buf, kept_off, dead_rejects) = code.emit_bytes(m, fr, &layout, &gpu)?;
    tm.dead_rejects = dead_rejects;
    tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;

    let ops = m.ops();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let op_byte = |i: usize| code.op_byte(fr, &kept_off, i);
    let op_byte_end = |i: u32| code.op_byte_or_end(fr, &kept_off, m.n_ops, i);
    let func_byte = |fid: u32| code.func_byte(ffo, fid);

    // 2. Plan unwind tables (`__TEXT,__gcc_except_tab` + `__LD,__compact_unwind`), sections & symbol table.
    let has_pers = m.personality.is_some();
    let mut live_fns = collect_live_fns(ops, fr);
    let (mut lsda, lsda_recs) = build_lsda_table(m, &code, &mut live_fns)?;
    if !lsda.is_empty() {
        patch_lsda_offsets(&mut lsda, &lsda_recs, op_byte_end);
    }
    let cu_fns: Vec<(u64, u64, Op, u32)> = live_fns
        .iter()
        .filter_map(|lf| {
            let s = op_byte_end(lf.start_op);
            let e = op_byte_end(lf.next_live_op);
            let len = e.saturating_sub(s);
            (len > 0).then_some((s, len, lf.prologue, lf.lsda_off))
        })
        .collect();

    // Sections: 1 = __TEXT,__text; [__TEXT,__const]; [__TEXT,__gcc_except_tab]; [__DATA,__data];
    // [__DATA,__thread_vars]; [__DATA,__thread_data]; [__LD,__compact_unwind]; [__DATA,__thread_bss]
    let has_ro = !m.rodata.is_empty();
    let has_lsda = !lsda.is_empty();
    let has_data = !m.data.is_empty();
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
        if !name.is_empty() && !name.contains('\0') {
            if let Some(&first) = ffo.get(*f as usize) {
                if is_func_live(fr, *f, first) {
                    let off = func_byte(*f);
                    if let Some(eidx) = push_export(name, 1, text_vm + off) {
                        extdef_fn_offs.entry(off).or_insert(eidx);
                    }
                }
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
    let far_calls = code.arm.as_ref().is_some_and(|p| p.far_calls);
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
    for &(lo, hi) in &live_ranges {
        for i in lo..hi {
            let op = ops[i];
            let sub = (with_far_call(op, far_calls).flags & 7) as u8;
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
                // x86_64 Mach-O relocations: `disp32` holds the addend in-place.
                let mut patch_x86 = |at: usize, val: i32, sym: u32, rtype: u32| {
                    code_buf[at..at + 4].copy_from_slice(&val.to_le_bytes());
                    text_relocs.push((at as i32, macho_reloc_info(sym, true, 2, true, rtype)));
                };
                match op.code {
                    OP_CALLEXT => patch_x86(off as usize + 7, 0, get_undef(op.a), 4), // X86_64_RELOC_GOT
                    OP_GLOBALADDR if sub == 2 => patch_x86(off as usize + 3, 0, get_undef(op.a), 3), // X86_64_RELOC_GOT_LOAD
                    OP_GLOBALADDR if sub == 0 || sub == 1 => {
                        if let Some(sym) = if sub == 0 { sym_data } else { sym_ro } {
                            patch_x86(off as usize + 3, op.a as i32, sym, 1); // X86_64_RELOC_SIGNED
                        }
                    }
                    OP_TLSADDR if sub == 0 => {
                        if let Some(&sym) = sym_tlv_vars.get(op.a as usize) {
                            patch_x86(off as usize + 3, 0, sym, 1);
                        }
                    }
                    OP_FUNCADDR => patch_x86(off as usize + 3, func_byte(op.a) as i32, sym_text, 1),
                    _ => {}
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
    let data_relocs = if has_data { collect_macho_ptr_relocs(&mut data_buf, &live_data_relocs) } else { Vec::new() };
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
    for (k, &(fn_off, fn_len, prologue, lsda_off)) in cu_fns.iter().enumerate() {
        let entry_off = k * 32;
        let has_entry_lsda = has_pers && lsda_off != u32::MAX;
        let enc = compact_unwind_encoding(is_x86, prologue, has_entry_lsda) | if has_entry_lsda { ENC_LSDA } else { 0 };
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
    let tvars_reloff = data_reloff + data_relocs.len() as u64 * 8;
    let tdata_reloff = tvars_reloff + tvars_relocs.len() as u64 * 8;
    let cu_reloff = tdata_reloff + tdata_relocs.len() as u64 * 8;
    let symoff = align_up(cu_reloff + cu_relocs.len() as u64 * 8, 8);

    let all_syms_len = local_syms.len() + extdef_syms.len() + undef_syms.len();
    let mut nlist = Buf::new(all_syms_len * 16);
    let mut strtab = vec![0u8];
    for s in local_syms.iter().chain(&extdef_syms).chain(&undef_syms) {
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
        push_section_rel(&mut hdr, "__data", "__DATA", data_vm, data_buf.len() as u64, data_file_off as u32, 4, rel_off_if(&data_relocs, data_reloff), data_relocs.len() as u32, 0);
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
        (data_file_off, if has_data { data_buf.as_slice() } else { &[] }),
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

// ============================================================================
// ELF64 `ET_REL` relocatable `.o` -> GNU `.a` (`staticlib`, AArch64 & x86_64)
// ============================================================================

/// Sub-opcode of `OP_TLSADDR` for ELF TLSDESC (shared with `.so` dynamic TLS in `elf.rs` / stencil tables).
const ELF_TLSDESC_SUB: u16 = 3;

/// RAII guard rewriting Darwin `OP_TLSADDR` (`sub == 0`, `a = tlv_idx`) to ELF TLSDESC (`sub == 3`, `a = tlv_idx`)
/// for `ET_REL` emission, restoring `m.ops` on drop.
struct ElfStaticTlsGuard<'a> {
    m: &'a mut ModuleBuf,
    saved: Vec<(usize, Op)>,
}

impl<'a> ElfStaticTlsGuard<'a> {
    fn lower_tlsdesc(m: &'a mut ModuleBuf) -> Self {
        let mut saved = Vec::new();
        if !m.tlvs.is_empty() {
            let n = m.n_ops;
            let ops = &mut m.ops.as_mut_slice()[..n];
            for (i, op) in ops.iter_mut().enumerate() {
                if op.code == OP_TLSADDR && (op.flags & 7) == 0 && (op.a as usize) < m.tlvs.len() {
                    saved.push((i, *op));
                    op.flags = (op.flags & !7) | ELF_TLSDESC_SUB;
                }
            }
        }
        Self { m, saved }
    }
}

impl Drop for ElfStaticTlsGuard<'_> {
    fn drop(&mut self) {
        let n = self.m.n_ops;
        let ops = &mut self.m.ops.as_mut_slice()[..n];
        for &(i, orig) in &self.saved {
            if i < ops.len() {
                ops[i] = orig;
            }
        }
    }
}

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

    // 1. Dead-stripping runs BEFORE rewriting OP_TLSADDR so `strip.rs` sees `flags & 7 == 0` TLV indices.
    let t = Instant::now();
    let owned_funcs = (cfg.dead_strip && m.strip_plan.is_none()).then(|| Funcs::reachable(m));
    tm.strip_ms = t.elapsed().as_secs_f64() * 1e3;

    // 2. Rewrite Darwin OP_TLSADDR (`sub == 0`) -> ELF TLSDESC (`sub == 3`), restored on drop.
    let tls_guard = ElfStaticTlsGuard::lower_tlsdesc(m);
    let m: &ModuleBuf = tls_guard.m;
    let fr: Option<&Funcs> = if cfg.dead_strip { owned_funcs.as_ref().or(m.strip_plan.as_deref()) } else { None };

    let t = Instant::now();
    let mut no_gpu = None;
    let code = DualCodePlan::plan(m, is_x86, cfg.dead_strip, fr, &mut no_gpu)?;
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    let code_bytes = code.code_bytes;
    let t_emit = Instant::now();
    let mut layout = [0u64; N_LAYOUT];
    layout[LF_TEXT_WORDS as usize] = code.arm.as_ref().map_or(0, |p| p.total_words as u64);
    let (mut code_buf, kept_off, dead_rejects) = code.emit_bytes(m, fr, &layout, &no_gpu)?;
    tm.dead_rejects = dead_rejects;
    tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;

    let ops = m.ops();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let op_byte = |i: usize| code.op_byte(fr, &kept_off, i) as u64;
    let op_byte_end = |i: u32| code.op_byte_or_end(fr, &kept_off, m.n_ops, i);
    let func_byte = |fid: u32| code.func_byte(ffo, fid);
    let far_calls = code.arm.as_ref().is_some_and(|p| p.far_calls);

    let (live_data_relocs, live_tdata_relocs) = collect_live_relocs(m, fr);
    let has_tdata = !m.tdata.is_empty() || m.tlvs.iter().any(|t| !t.zero);
    let has_tbss = m.tbss_len > 0 || m.tlvs.iter().any(|t| t.zero);
    let tdata_size = if has_tdata { align16(m.tdata.len() as u32) as u64 } else { 0 };
    let tbss_size = if has_tbss { align16(m.tbss_len) as u64 } else { 0 };
    let has_rela_tdata = has_tdata && !live_tdata_relocs.is_empty();

    // Unwind tables (`.gcc_except_table` + `.eh_frame` + `.rela.eh_frame`).
    let has_pers = m.personality.is_some();
    let mut live_fns = collect_live_fns(ops, fr);
    let (mut lsda, lsda_recs) = build_lsda_table(m, &code, &mut live_fns)?;
    if !lsda.is_empty() {
        patch_lsda_offsets(&mut lsda, &lsda_recs, op_byte_end);
    }
    let eh_fns: Vec<(u64, u64, Op, u32)> = live_fns
        .iter()
        .filter_map(|lf| {
            let s = op_byte_end(lf.start_op);
            let e = op_byte_end(lf.next_live_op);
            let len = e.saturating_sub(s);
            (len > 0).then_some((s, len, lf.prologue, lf.lsda_off))
        })
        .collect();
    let has_lsda = !lsda.is_empty();
    let has_eh = !eh_fns.is_empty();

    // Sections in ET_REL:
    // [0] NULL, [1] .text, [2] .rodata, [3] .data, [.tdata], [.tbss], [.gcc_except_table], [.eh_frame],
    // .rela.text, .rela.data, [.rela.tdata], [.rela.eh_frame], .symtab, .strtab, .shstrtab
    const SH_TEXT: u16 = 1;
    const SH_RODATA: u16 = 2;
    const SH_DATA: u16 = 3;
    const SYM_TEXT: u32 = 1;
    const SYM_RODATA: u32 = 2;
    const SYM_DATA: u32 = 3;

    let mut next_sh = 4u16;
    let mut alloc_sh = |cond: bool| -> Option<u16> {
        cond.then(|| {
            let s = next_sh;
            next_sh += 1;
            s
        })
    };
    let sh_tdata = alloc_sh(has_tdata);
    let sh_tbss = alloc_sh(has_tbss);
    let sh_gcc_except = alloc_sh(has_lsda);
    let sh_eh_frame = alloc_sh(has_eh);
    let sh_rela_text = alloc_sh(true).unwrap();
    let sh_rela_data = alloc_sh(true).unwrap();
    let sh_rela_tdata = alloc_sh(has_rela_tdata);
    let sh_rela_eh = alloc_sh(has_eh);
    let sh_symtab = alloc_sh(true).unwrap();
    let sh_strtab = alloc_sh(true).unwrap();
    let sh_shstrtab = alloc_sh(true).unwrap();
    let n_shdrs = next_sh;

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
        size: u64,
    }
    let mut syms = vec![
        ElfSym { name: 0, info: 0, shndx: 0, value: 0, size: 0 },
        ElfSym { name: 0, info: 3, shndx: SH_TEXT, value: 0, size: 0 }, // STB_LOCAL | STT_SECTION
        ElfSym { name: 0, info: 3, shndx: SH_RODATA, value: 0, size: 0 },
        ElfSym { name: 0, info: 3, shndx: SH_DATA, value: 0, size: 0 },
    ];
    let sym_gcc_except = sh_gcc_except.map(|sh| {
        let idx = syms.len() as u32;
        syms.push(ElfSym { name: 0, info: 3, shndx: sh, value: 0, size: 0 });
        idx
    });
    let mut sym_tlvs: Vec<u32> = Vec::with_capacity(m.tlvs.len());
    for (i, t) in m.tlvs.iter().enumerate() {
        let end = m.tlvs[i + 1..]
            .iter()
            .find(|n| n.zero == t.zero)
            .map_or(if t.zero { m.tbss_len } else { m.tdata.len() as u32 }, |n| n.off);
        let noff = add_str(&format!(".L_concorde_tlv_{i}"));
        let shndx = if t.zero { sh_tbss.unwrap() } else { sh_tdata.unwrap() };
        sym_tlvs.push(syms.len() as u32);
        // STB_LOCAL (0 << 4) | STT_TLS (6)
        syms.push(ElfSym {
            name: noff,
            info: 6,
            shndx,
            value: t.off as u64,
            size: end.saturating_sub(t.off) as u64,
        });
    }
    let first_global = syms.len() as u32;

    let mut exported_names: Vec<String> = Vec::new();
    for (name, f) in &m.exports {
        if !name.is_empty() && !name.contains('\0') {
            if let Some(&first) = ffo.get(*f as usize) {
                if is_func_live(fr, *f, first) {
                    let raw = strip_leading_us(name).to_string();
                    let noff = add_str(&raw);
                    exported_names.push(raw);
                    syms.push(ElfSym { name: noff, info: (1 << 4) | 2, shndx: SH_TEXT, value: func_byte(*f), size: 0 });
                }
            }
        }
    }
    for (name, off) in &m.data_exports {
        if !name.is_empty() && !name.contains('\0') && (*off as usize) <= m.data.len() {
            let raw = strip_leading_us(name).to_string();
            let noff = add_str(&raw);
            exported_names.push(raw);
            syms.push(ElfSym { name: noff, info: (1 << 4) | 1, shndx: SH_DATA, value: *off as u64, size: 0 });
        }
    }

    let mut imp_to_sym: FxMap<u32, u32> = FxMap::default();
    let mut get_imp_sym = |imp_idx: u32, syms: &mut Vec<ElfSym>| -> u32 {
        *imp_to_sym.entry(imp_idx).or_insert_with(|| {
            let idx = syms.len() as u32;
            let raw = m.imports.get(imp_idx as usize).map(String::as_str).unwrap_or("abort");
            let noff = add_str(strip_leading_us(raw));
            syms.push(ElfSym { name: noff, info: 1 << 4, shndx: 0, value: 0, size: 0 });
            idx
        })
    };

    let live_ranges = live_op_ranges(fr, ops.len());

    // Collect `.rela.text`, `.rela.data`, and `.rela.tdata` (`(offset, sym_idx, rtype, addend)`).
    let mut rela_text: Vec<(u64, u32, u32, i64)> = Vec::new();
    for &(lo, hi) in &live_ranges {
        for i in lo..hi {
            let op = ops[i];
            let sub = (with_far_call(op, far_calls).flags & 7) as u8;
            let off = op_byte(i);
            if !is_x86 {
                let mut push_pair = |at: u64, sym: u32, hi_ty: u32, lo_ty: u32, add: i64| {
                    clear_arm64_adrp_pair(&mut code_buf, at as usize);
                    rela_text.push((at, sym, hi_ty, add));
                    rela_text.push((at + 4, sym, lo_ty, add));
                };
                match op.code {
                    OP_CALLEXT => push_pair(off, get_imp_sym(op.a, &mut syms), 311, 312, 0),
                    OP_GLOBALADDR if sub == 2 => push_pair(off, get_imp_sym(op.a, &mut syms), 311, 312, 0),
                    OP_GLOBALADDR if sub == 0 || sub == 1 => {
                        push_pair(off, if sub == 0 { SYM_DATA } else { SYM_RODATA }, 275, 277, op.a as i64);
                    }
                    OP_TLSADDR if sub == ELF_TLSDESC_SUB as u8 => {
                        if let Some(&sym) = sym_tlvs.get(op.a as usize) {
                            clear_arm64_tlsdesc_seq(&mut code_buf, off as usize);
                            rela_text.push((off, sym, 562, 0));      // R_AARCH64_TLSDESC_ADR_PAGE21
                            rela_text.push((off + 4, sym, 563, 0));  // R_AARCH64_TLSDESC_LD64_LO12
                            rela_text.push((off + 8, sym, 564, 0));  // R_AARCH64_TLSDESC_ADD_LO12
                            rela_text.push((off + 12, sym, 569, 0)); // R_AARCH64_TLSDESC_CALL
                        }
                    }
                    OP_FUNCADDR | OP_CALL if op.code == OP_FUNCADDR || sub == 1 => {
                        push_pair(off, SYM_TEXT, 275, 277, func_byte(op.a) as i64);
                    }
                    OP_TAILCALL if sub == 1 => {
                        push_pair(off + 8, SYM_TEXT, 275, 277, func_byte(op.a) as i64);
                    }
                    _ => {}
                }
            } else {
                let mut push_x86 = |at: u64, sym: u32, rtype: u32, add: i64| {
                    code_buf[at as usize..at as usize + 4].copy_from_slice(&0i32.to_le_bytes());
                    rela_text.push((at, sym, rtype, add));
                };
                match op.code {
                    OP_CALLEXT => push_x86(off + 7, get_imp_sym(op.a, &mut syms), 9, -4), // R_X86_64_GOTPCREL
                    OP_GLOBALADDR if sub == 2 => push_x86(off + 3, get_imp_sym(op.a, &mut syms), 9, -4),
                    OP_GLOBALADDR if sub == 0 || sub == 1 => {
                        push_x86(off + 3, if sub == 0 { SYM_DATA } else { SYM_RODATA }, 2, op.a as i64 - 4);
                    }
                    OP_TLSADDR if sub == ELF_TLSDESC_SUB as u8 => {
                        if let Some(&sym) = sym_tlvs.get(op.a as usize) {
                            push_x86(off + 3, sym, 34, -4);        // R_X86_64_GOTPC32_TLSDESC
                            rela_text.push((off + 7, sym, 35, 0)); // R_X86_64_TLSDESC_CALL
                        }
                    }
                    OP_FUNCADDR => push_x86(off + 3, SYM_TEXT, 2, func_byte(op.a) as i64 - 4),
                    _ => {}
                }
            }
        }
    }

    let abs64_type: u32 = if is_x86 { 1 } else { 257 }; // R_X86_64_64 | R_AARCH64_ABS64
    let collect_elf_ptr_relocs = |relocs: &[Reloc]| -> Vec<(u64, u32, u32, i64)> {
        let mut out = Vec::with_capacity(relocs.len());
        for r in relocs {
            let (s, add) = match r.target {
                RelocTarget::Func(f) => (SYM_TEXT, func_byte(f.0) as i64 + r.addend as i64),
                RelocTarget::Rodata(o) => (SYM_RODATA, o as i64 + r.addend as i64),
                RelocTarget::Data(o) => (SYM_DATA, o as i64 + r.addend as i64),
            };
            out.push((r.at as u64, s, abs64_type, add));
        }
        out
    };
    let rela_data = collect_elf_ptr_relocs(&live_data_relocs);
    let rela_tdata = if has_rela_tdata { collect_elf_ptr_relocs(&live_tdata_relocs) } else { Vec::new() };
    let mut tdata_buf = vec![0u8; tdata_size as usize];
    if has_tdata {
        tdata_buf[..m.tdata.len()].copy_from_slice(&m.tdata);
    }

    // Build `.eh_frame` + `.rela.eh_frame` (no 0-length terminator in ET_REL; linker appends it).
    let mut eh_frame_buf = Vec::new();
    let mut rela_eh: Vec<(u64, u32, u32, i64)> = Vec::new();
    if has_eh {
        let prel32_type: u32 = if is_x86 { 2 } else { 261 }; // R_X86_64_PC32 | R_AARCH64_PREL32
        let (cie_bytes, cie1_off, pers_field_off) = build_dwarf_cies(is_x86, has_pers);
        let mut fde_offs = Vec::with_capacity(eh_fns.len());
        let mut eh_size = cie_bytes.len();
        for &(_, _, prologue, lsda_off) in &eh_fns {
            fde_offs.push(eh_size as u32);
            let cfi = if is_x86 { x86_cfi_for_prologue(prologue) } else { aarch64_cfi_for_prologue(prologue) };
            eh_size += fde_byte_len(cfi, has_pers && lsda_off != u32::MAX);
        }
        eh_frame_buf.resize(eh_size, 0);
        eh_frame_buf[..cie_bytes.len()].copy_from_slice(&cie_bytes);
        if let Some((pers_fid, _)) = m.personality {
            rela_eh.push((pers_field_off as u64, SYM_TEXT, prel32_type, func_byte(pers_fid.0) as i64));
        }
        for (idx, &(fn_off, fn_len, prologue, lsda_off)) in eh_fns.iter().enumerate() {
            let fde_off = fde_offs[idx] as usize;
            let has_fn_lsda = has_pers && lsda_off != u32::MAX;
            let cfi = if is_x86 { x86_cfi_for_prologue(prologue) } else { aarch64_cfi_for_prologue(prologue) };
            let total = fde_byte_len(cfi, has_fn_lsda);
            eh_frame_buf[fde_off..fde_off + 4].copy_from_slice(&((total - 4) as u32).to_le_bytes());
            let cie_ptr = (fde_off as u32 + 4) - if has_fn_lsda { cie1_off } else { 0 };
            eh_frame_buf[fde_off + 4..fde_off + 8].copy_from_slice(&cie_ptr.to_le_bytes());
            rela_eh.push((fde_off as u64 + 8, SYM_TEXT, prel32_type, fn_off as i64));
            eh_frame_buf[fde_off + 12..fde_off + 16].copy_from_slice(&(fn_len as u32).to_le_bytes());
            let mut p = fde_off + 16;
            if has_fn_lsda {
                eh_frame_buf[p] = 4;
                p += 1;
                if let Some(sym_lsda) = sym_gcc_except {
                    rela_eh.push((p as u64, sym_lsda, prel32_type, lsda_off as i64));
                }
                p += 4;
            } else {
                eh_frame_buf[p] = 0;
                p += 1;
            }
            eh_frame_buf[p..p + cfi.len()].copy_from_slice(cfi);
        }
    }

    // Build `.shstrtab` & layout ET_REL sections.
    let mut shstr = vec![0u8];
    let mut add_sh = |s: &str| -> u32 {
        let o = shstr.len() as u32;
        shstr.extend_from_slice(s.as_bytes());
        shstr.push(0);
        o
    };
    let [n_text, n_rodata, n_data, n_rela_text, n_rela_data, n_symtab, n_strtab, n_shstrtab] =
        [".text", ".rodata", ".data", ".rela.text", ".rela.data", ".symtab", ".strtab", ".shstrtab"].map(&mut add_sh);
    let n_tdata = has_tdata.then(|| add_sh(".tdata")).unwrap_or(0);
    let n_tbss = has_tbss.then(|| add_sh(".tbss")).unwrap_or(0);
    let n_gcc_except = has_lsda.then(|| add_sh(".gcc_except_table")).unwrap_or(0);
    let n_eh_frame = has_eh.then(|| add_sh(".eh_frame")).unwrap_or(0);
    let n_rela_tdata = has_rela_tdata.then(|| add_sh(".rela.tdata")).unwrap_or(0);
    let n_rela_eh = has_eh.then(|| add_sh(".rela.eh_frame")).unwrap_or(0);

    let text_off = 64u64;
    let rodata_off = align_up(text_off + code_buf.len() as u64, 16);
    let data_off = align_up(rodata_off + m.rodata.len() as u64, 16);
    let tdata_off = align_up(data_off + m.data.len() as u64, 16);
    let tbss_off = tdata_off + tdata_size;
    let gcc_except_off = align_up(tbss_off, 4);
    let eh_frame_off = align_up(gcc_except_off + lsda.len() as u64, 8);
    let rela_text_off = align_up(eh_frame_off + eh_frame_buf.len() as u64, 8);
    let rela_data_off = rela_text_off + rela_text.len() as u64 * 24;
    let rela_tdata_off = rela_data_off + rela_data.len() as u64 * 24;
    let rela_eh_off = rela_tdata_off + rela_tdata.len() as u64 * 24;
    let symtab_off = align_up(rela_eh_off + rela_eh.len() as u64 * 24, 8);
    let symtab_sz = syms.len() as u64 * 24;
    let strtab_off = symtab_off + symtab_sz;
    let shstr_off = strtab_off + strtab.len() as u64;
    let shoff = align_up(shstr_off + shstr.len() as u64, 8);
    let mut obj = vec![0u8; (shoff + n_shdrs as u64 * 64) as usize];

    // ELF64 header (`ET_REL = 1`)
    obj[0..7].copy_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1]);
    obj[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
    obj[18..20].copy_from_slice(&(if is_x86 { 62u16 } else { 183u16 }).to_le_bytes());
    obj[20..24].copy_from_slice(&1u32.to_le_bytes());
    obj[40..48].copy_from_slice(&shoff.to_le_bytes());
    obj[52..54].copy_from_slice(&64u16.to_le_bytes());
    obj[58..60].copy_from_slice(&64u16.to_le_bytes());
    obj[60..62].copy_from_slice(&n_shdrs.to_le_bytes());
    obj[62..64].copy_from_slice(&sh_shstrtab.to_le_bytes()); // e_shstrndx

    for (off, data) in [
        (text_off, code_buf.as_slice()),
        (rodata_off, m.rodata.as_slice()),
        (data_off, m.data.as_slice()),
        (tdata_off, tdata_buf.as_slice()),
        (gcc_except_off, lsda.as_slice()),
        (eh_frame_off, eh_frame_buf.as_slice()),
        (strtab_off, strtab.as_slice()),
        (shstr_off, shstr.as_slice()),
    ] {
        if !data.is_empty() {
            obj[off as usize..off as usize + data.len()].copy_from_slice(data);
        }
    }
    for (base, rels) in [
        (rela_text_off, &rela_text),
        (rela_data_off, &rela_data),
        (rela_tdata_off, &rela_tdata),
        (rela_eh_off, &rela_eh),
    ] {
        for (i, &(off, sym, rt, add)) in rels.iter().enumerate() {
            let at = base as usize + i * 24;
            obj[at..at + 8].copy_from_slice(&off.to_le_bytes());
            obj[at + 8..at + 16].copy_from_slice(&(((sym as u64) << 32) | rt as u64).to_le_bytes());
            obj[at + 16..at + 24].copy_from_slice(&add.to_le_bytes());
        }
    }
    for (i, s) in syms.iter().enumerate() {
        let at = symtab_off as usize + i * 24;
        obj[at..at + 4].copy_from_slice(&s.name.to_le_bytes());
        obj[at + 4] = s.info;
        obj[at + 6..at + 8].copy_from_slice(&s.shndx.to_le_bytes());
        obj[at + 8..at + 16].copy_from_slice(&s.value.to_le_bytes());
        obj[at + 16..at + 24].copy_from_slice(&s.size.to_le_bytes());
    }

    let write_sh = |obj: &mut [u8], idx: u16, nm: u32, ty: u32, fl: u64, off: u64, sz: u64, lnk: u32, inf: u32, al: u64, es: u64| {
        let base = shoff as usize + idx as usize * 64;
        let dst = &mut obj[base..base + 64];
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
    write_sh(&mut obj, SH_TEXT, n_text, 1, 6, text_off, code_buf.len() as u64, 0, 0, 16, 0);
    write_sh(&mut obj, SH_RODATA, n_rodata, 1, 2, rodata_off, m.rodata.len() as u64, 0, 0, 16, 0);
    write_sh(&mut obj, SH_DATA, n_data, 1, 3, data_off, m.data.len() as u64, 0, 0, 16, 0);
    if let Some(idx) = sh_tdata {
        write_sh(&mut obj, idx, n_tdata, 1, 0x403, tdata_off, tdata_size, 0, 0, 16, 0);
    }
    if let Some(idx) = sh_tbss {
        write_sh(&mut obj, idx, n_tbss, 8, 0x403, tbss_off, tbss_size, 0, 0, 16, 0);
    }
    if let Some(idx) = sh_gcc_except {
        write_sh(&mut obj, idx, n_gcc_except, 1, 2, gcc_except_off, lsda.len() as u64, 0, 0, 4, 0);
    }
    if let Some(idx) = sh_eh_frame {
        let eh_ty = if is_x86 { 0x7000_0001 } else { 1 }; // SHT_X86_64_UNWIND | SHT_PROGBITS
        write_sh(&mut obj, idx, n_eh_frame, eh_ty, 2, eh_frame_off, eh_frame_buf.len() as u64, 0, 0, 8, 0);
    }
    write_sh(&mut obj, sh_rela_text, n_rela_text, 4, 0x40, rela_text_off, rela_text.len() as u64 * 24, sh_symtab as u32, SH_TEXT as u32, 8, 24);
    write_sh(&mut obj, sh_rela_data, n_rela_data, 4, 0x40, rela_data_off, rela_data.len() as u64 * 24, sh_symtab as u32, SH_DATA as u32, 8, 24);
    if let Some(idx) = sh_rela_tdata {
        write_sh(&mut obj, idx, n_rela_tdata, 4, 0x40, rela_tdata_off, rela_tdata.len() as u64 * 24, sh_symtab as u32, sh_tdata.unwrap() as u32, 8, 24);
    }
    if let Some(idx) = sh_rela_eh {
        write_sh(&mut obj, idx, n_rela_eh, 4, 0x40, rela_eh_off, rela_eh.len() as u64 * 24, sh_symtab as u32, sh_eh_frame.unwrap() as u32, 8, 24);
    }
    write_sh(&mut obj, sh_symtab, n_symtab, 2, 0, symtab_off, symtab_sz, sh_strtab as u32, first_global, 8, 24);
    write_sh(&mut obj, sh_strtab, n_strtab, 3, 0, strtab_off, strtab.len() as u64, 0, 0, 1, 0);
    write_sh(&mut obj, sh_shstrtab, n_shstrtab, 3, 0, shstr_off, shstr.len() as u64, 0, 0, 1, 0);

    let ar = wrap_gnu_archive("concorde.o", &obj, &exported_names);
    tm.file_bytes = ar.len();
    tm.text_bytes = code_bytes;
    write_or_return(pool, out_path, ar, &mut tm, t_all)
}

// ============================================================================
// Public Entrypoints
// ============================================================================

fn dylib_names(path: &str) -> (String, String) {
    let fname = Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or("libconcorde.dylib");
    (format!("@rpath/{fname}"), fname.chars().take(40).collect())
}

fn finish_collect(path: &str, r: Result<(Option<Vec<u8>>, CpuTimes), CompileError>) -> Result<CpuTimes, CompileError> {
    if r.is_err() {
        let _ = std::fs::remove_file(path);
    }
    r.map(|x| x.1)
}

fn finish_bytes(
    m: &ModuleBuf,
    what: &str,
    r: Result<(Option<Vec<u8>>, CpuTimes), CompileError>,
) -> Result<(Vec<u8>, CpuTimes), String> {
    match r {
        Ok((_, tm)) if !tm.dead_rejects.is_empty() => Err(CompileError::Ops(tm.dead_rejects).message(m)),
        Ok((b, tm)) => Ok((b.ok_or(what)?, tm)),
        Err(e) => Err(e.message(m)),
    }
}

/// Compile `m` to a signed `aarch64-apple-darwin` `MH_DYLIB` (`.dylib`).
pub fn compile_macho_arm64_cdylib_collect(m: &ModuleBuf, path: &str, dead_strip: bool) -> Result<CpuTimes, CompileError> {
    let (install, ident) = dylib_names(path);
    finish_collect(path, compile_macho_cdylib_inner(m, false, &install, &ident, dead_strip, Some(Path::new(path)), None))
}

/// Compile `m` to an `aarch64-apple-darwin` static archive (`.a` wrapping `MH_OBJECT`).
pub fn compile_macho_arm64_staticlib_collect(m: &ModuleBuf, path: &str, dead_strip: bool) -> Result<CpuTimes, CompileError> {
    finish_collect(path, compile_macho_staticlib_inner(m, false, dead_strip, Some(Path::new(path)), None))
}

/// Compile `m` to a signed `x86_64-apple-darwin` `MH_DYLIB` (`.dylib`, Metal GPU when `gpu` is `Some`).
pub fn compile_macho_x86_cdylib_collect(
    m: &ModuleBuf,
    path: &str,
    dead_strip: bool,
    gpu: Option<&mut MetalContext>,
) -> Result<CpuTimes, CompileError> {
    let (install, ident) = dylib_names(path);
    finish_collect(path, compile_macho_cdylib_inner(m, true, &install, &ident, dead_strip, Some(Path::new(path)), gpu))
}

/// Compile `m` to an in-memory signed `x86_64-apple-darwin` `MH_DYLIB`.
pub fn compile_macho_x86_cdylib_bytes(
    m: &ModuleBuf,
    install_name: &str,
    dead_strip: bool,
    gpu: Option<&mut MetalContext>,
) -> Result<(Vec<u8>, CpuTimes), String> {
    let ident: String = install_name.chars().take(40).collect();
    finish_bytes(m, "no Mach-O x86 dylib", compile_macho_cdylib_inner(m, true, install_name, &ident, dead_strip, None, gpu))
}

/// Compile `m` to an `x86_64-apple-darwin` static archive (`.a` wrapping `MH_OBJECT`).
pub fn compile_macho_x86_staticlib_collect(
    m: &ModuleBuf,
    path: &str,
    dead_strip: bool,
    gpu: Option<&mut MetalContext>,
) -> Result<CpuTimes, CompileError> {
    finish_collect(path, compile_macho_staticlib_inner(m, true, dead_strip, Some(Path::new(path)), gpu))
}

/// Compile `m` to an in-memory `x86_64-apple-darwin` static archive (`.a`).
pub fn compile_macho_x86_staticlib_bytes(
    m: &ModuleBuf,
    dead_strip: bool,
    gpu: Option<&mut MetalContext>,
) -> Result<(Vec<u8>, CpuTimes), String> {
    finish_bytes(m, "no Mach-O x86 staticlib", compile_macho_staticlib_inner(m, true, dead_strip, None, gpu))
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
    finish_collect(path, compile_elf_staticlib_inner(m, cfg, Some(Path::new(path))))
}

/// Compile `m` to an in-memory ELF64 static archive (`.a`).
pub fn compile_elf_staticlib_bytes(m: &mut ModuleBuf, cfg: ElfConfig) -> Result<(Vec<u8>, CpuTimes), String> {
    let r = compile_elf_staticlib_inner(m, cfg, None);
    finish_bytes(m, "no ELF staticlib", r)
}
