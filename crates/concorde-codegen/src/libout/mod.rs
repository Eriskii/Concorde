//! `cdylib` (`.dylib` / `.so`) and `staticlib` (`.a` wrapping `MH_OBJECT` / `ET_REL` `.o`) artifact writers.
//!
//! Zero compile-time cost on normal `bin` builds: these entrypoints are only invoked when `--crate-type cdylib` or
//! `--crate-type staticlib` is requested. All writers accept library modules with `m.entry_func == u32::MAX` (no
//! `fn main()`) and export all live symbols from `m.exports` and `m.data_exports`.

use std::mem::MaybeUninit;
use std::path::Path;
use std::time::Instant;

use concorde_gpu::MetalContext;

use crate::cpu::{CompileError, CpuBackend, CpuTimes, write_file};
use crate::elf::{ElfConfig, ElfKind, collect_live_relocs, compile_bytes_gpu, compile_collect_gpu};
use crate::ir::{ModuleBuf, Op, Reloc};
use crate::macho_fixups::{ImportTable, TLV_DESC, par_copy_bytes};
use crate::native::x86_rbp_frame_unwind;
use crate::opcodes::*;
use crate::strip::Funcs;
use crate::unwind::{
    ENC_FRAME, ENC_FRAME_X19_X20, ENC_FRAME_X21_X22, ENC_FRAME_X23_X24, ENC_FRAME_X25_X26, ENC_FRAMELESS, ENC_LSDA,
    ENC_PERSONALITY1, push_lsda_bounded,
};
use crate::x86::gpu::{X86GpuBackend, emit_x86_cpu, plan_x86_cpu};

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

/// The type of a section with pointers to functions that dyld calls when it loads the image.
pub(super) const S_MOD_INIT_FUNC_POINTERS: u32 = 9;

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

pub(super) fn push_uleb(dst: &mut Vec<u8>, mut v: u64) {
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

pub(super) fn uleb_len(mut v: u64) -> usize {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

pub(super) fn ensure_macho_sym(name: &str) -> String {
    if name.starts_with('_') { name.to_string() } else { format!("_{name}") }
}


mod elf_staticlib;
mod macho_cdylib;
mod macho_staticlib;

pub(crate) use macho_cdylib::{build_chained_fixups, build_export_trie_exact, live_exports, write_adhoc_codesig};
use elf_staticlib::compile_elf_staticlib_inner;
use macho_cdylib::compile_macho_cdylib_inner;
use macho_staticlib::compile_macho_staticlib_inner;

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

/// Planned AArch64 (`CpuBackend`) or `x86_64` (Metal GPU / CPU twin) code for library writers.
pub(super) struct DualCodePlan {
    pub(super) be: CpuBackend,
    arm: Option<crate::cpu::CodePlan>,
    pub(super) x86_gpu: Option<X86GpuBackend>,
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

    pub(super) fn func_byte(&self, ffo: &[u32], fid: u32) -> u64 {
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

    pub(super) fn op_byte(&self, fr: Option<&Funcs>, kept_off: &[MaybeUninit<u32>], i: usize) -> u32 {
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
        self.arm.as_ref().is_some_and(|p| p.any_far_calls())
    }
}

pub(super) struct LiveFn {
    pub(super) start_op: u32,
    pub(super) end_op: u32,
    pub(super) next_live_op: u32,
    pub(super) has_pads: bool,
    pub(super) prologue: Op,
    pub(super) lsda_off: u32,
}

pub(super) fn collect_live_fns(ops: &[Op], fr: Option<&Funcs>) -> Vec<LiveFn> {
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

pub(super) fn build_lsda_table(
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
pub(crate) fn compact_unwind_encoding(is_x86: bool, prologue: Op, has_pads: bool) -> u32 {
    if is_x86 {
        if prologue.code != OP_PROLOGUE {
            return 0x0100_0000; // UNWIND_X86_64_MODE_RBP_FRAME
        }
        match (prologue.ty, prologue.flags & 7) {
            (TY_I64, 4) if !has_pads => 0x0201_0000, // UNWIND_X86_64_MODE_STACK_IMMD (8 B return address)
            // rbx at rbp - 8, then r12.. downwards.
            (TY_I64, 5) | (TY_PTR, 3) => x86_rbp_frame_unwind(0b11),
            (TY_I64, 6 | 7) => x86_rbp_frame_unwind(0b1111),
            (TY_PTR, 4..=7) => x86_rbp_frame_unwind(0b1_1111),
            _ => x86_rbp_frame_unwind(0),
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
pub(super) fn compact_unwind_entries(is_x86: bool, has_pers: bool, live_fns: &[LiveFn]) -> Vec<(usize, u32)> {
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

pub(super) fn macho_unwind_info_len(has_pers: bool, ents: &[(usize, u32)], n_lsdas: usize) -> usize {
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
pub(super) fn build_macho_unwind_info(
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

pub(super) fn live_op_ranges(fr: Option<&Funcs>, n_ops: usize) -> Vec<(usize, usize)> {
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

pub(super) fn clear_arm64_adrp_pair(buf: &mut [u8], o: usize) {
    let w0 = u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) & 0x9F00_001F;
    buf[o..o + 4].copy_from_slice(&w0.to_le_bytes());
    let w1 = u32::from_le_bytes(buf[o + 4..o + 8].try_into().unwrap()) & 0xFFC0_03FF;
    buf[o + 4..o + 8].copy_from_slice(&w1.to_le_bytes());
}

pub(super) fn clear_arm64_tlsdesc_seq(buf: &mut [u8], o: usize) {
    let w0 = u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) & 0x9F00_001F;
    buf[o..o + 4].copy_from_slice(&w0.to_le_bytes());
    let w1 = u32::from_le_bytes(buf[o + 4..o + 8].try_into().unwrap()) & 0xFFC0_03FF;
    buf[o + 4..o + 8].copy_from_slice(&w1.to_le_bytes());
    let w2 = u32::from_le_bytes(buf[o + 8..o + 12].try_into().unwrap()) & 0xFFC0_03FF;
    buf[o + 8..o + 12].copy_from_slice(&w2.to_le_bytes());
}

pub(super) fn write_or_return(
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
pub(super) fn wrap_bsd_archive(obj_name: &str, obj_bytes: &[u8], exported_syms: &[String]) -> Vec<u8> {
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
pub(super) fn wrap_gnu_archive(obj_name: &str, obj_bytes: &[u8], exported_syms: &[String]) -> Vec<u8> {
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
    cfg.kind = if matches!(cfg.kind, ElfKind::Android | ElfKind::AndroidSharedLib) {
        ElfKind::AndroidSharedLib
    } else {
        ElfKind::SharedLib
    };
    cfg.glibc = cfg.kind == ElfKind::SharedLib;
    compile_collect_gpu(m, cfg, path, gpu)
}

/// Compile `m` to an in-memory ELF64 shared library (`.so`).
pub fn compile_elf_cdylib_bytes(
    m: &mut ModuleBuf,
    mut cfg: ElfConfig,
    gpu: Option<&mut MetalContext>,
) -> Result<(Vec<u8>, CpuTimes), String> {
    cfg.kind = if matches!(cfg.kind, ElfKind::Android | ElfKind::AndroidSharedLib) {
        ElfKind::AndroidSharedLib
    } else {
        ElfKind::SharedLib
    };
    cfg.glibc = cfg.kind == ElfKind::SharedLib;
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
