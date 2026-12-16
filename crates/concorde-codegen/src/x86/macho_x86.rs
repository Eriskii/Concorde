//! Direct zero-`ld` Mach-O 64-bit executable writer for `x86_64-apple-darwin`.
//!
//! Emits a signed `CPU_TYPE_X86_64` (`0x0100_0007`), `CPU_SUBTYPE_X86_64_ALL` (`3`) Mach-O executable with 4 KiB
//! segment pages, `LC_DYLD_CHAINED_FIXUPS` (4 KiB page chains for `__DATA_CONST,__got` and `__DATA`),
//! `LC_SYMTAB`, `__TEXT,__eh_frame` + `__TEXT,__gcc_except_tab`, Darwin `__DATA,__thread_vars` TLV descriptors,
//! and ad-hoc SHA-256 `LC_CODE_SIGNATURE`. Uses the shared `x86` GPU or CPU twin backend byte-for-byte.

use std::path::Path;
use std::time::Instant;

use concorde_cpu::shared_pool;
use concorde_gpu::MetalContext;

use crate::cpu::{CompileError, CpuTimes, par_chunks, sha256, write_file};
use crate::ir::{ModuleBuf, Op, Reloc, RelocTarget};
use crate::macho::check_ids;
use crate::macho_fixups::{ImportTable, TLV_DESC, import_table, par_copy_bytes};
use crate::opcodes::*;
use crate::strip::{Funcs, tlv_ranges};
use crate::unwind::{R_DIFF, push_lsda_bounded, uleb_fixed};

use super::gpu::{X86GpuBackend, emit_x86_cpu, plan_x86_cpu};

const VM_BASE: u64 = 0x1_0000_0000;
const PAGE4K: u64 = 0x1000;
const CPU_TYPE_X86_64: u32 = 0x0100_0007;
const CPU_SUBTYPE_X86_64_ALL: u32 = 3;

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

fn align16(v: u32) -> u32 {
    (v + 15) & !15
}

/// DWARF CFI instructions for one x86_64 `OP_PROLOGUE` op (code_align = 1, data_align = -8, rip = 16, rsp = 7, rbp = 6).
pub(crate) fn x86_cfi_for_prologue(op: Op) -> &'static [u8] {
    // CIE initial: def_cfa(rsp=7, 8), offset(rip=16, 1) -> [rsp] = return rip.
    // Standard frame: `push rbp` (1 B) -> def_cfa_offset 16, offset rbp -16; `mov rbp, rsp` (3 B) -> def_cfa_reg rbp(6).
    const FRAMELESS: &[u8] = &[];
    const STD_FRAME: &[u8] = &[
        0x41, // advance_loc 1 (after push rbp)
        0x0E, 16, // DW_CFA_def_cfa_offset 16
        0x80 | 6, 2, // rbp at CFA - 16
        0x43, // advance_loc 3 (after mov rbp, rsp)
        0x0D, 6, // DW_CFA_def_cfa_register rbp
    ];
    // Saved regs at [rbp - 8 .. -40] = CFA - 24 .. -56 (factors 3..7): rbx(3), r12(12), r13(13), r14(14), r15(15).
    // Note: `sub rsp, imm32` is 7 B + 4 B per `mov [rbp - disp8], reg` (save happens after 11..31 B; mark right after).
    const FRAME_2: &[u8] = &[
        0x41, 0x0E, 16, 0x80 | 6, 2, 0x43, 0x0D, 6,
        0x4F, // advance_loc 15 (after sub rsp + 2 saves)
        0x80 | 3, 3, // rbx at CFA - 24
        0x80 | 12, 4, // r12 at CFA - 32
    ];
    const FRAME_4: &[u8] = &[
        0x41, 0x0E, 16, 0x80 | 6, 2, 0x43, 0x0D, 6,
        0x57, // advance_loc 23 (after sub rsp + 4 saves)
        0x80 | 3, 3, 0x80 | 12, 4, 0x80 | 13, 5, 0x80 | 14, 6,
    ];
    const FRAME_5: &[u8] = &[
        0x41, 0x0E, 16, 0x80 | 6, 2, 0x43, 0x0D, 6,
        0x5B, // advance_loc 27 (after sub rsp + 5 saves)
        0x80 | 3, 3, 0x80 | 12, 4, 0x80 | 13, 5, 0x80 | 14, 6, 0x80 | 15, 7,
    ];
    if op.code != OP_PROLOGUE {
        return FRAMELESS;
    }
    match (op.ty, op.flags & 7) {
        (TY_I64, 4) => FRAMELESS,
        (TY_I64, 5) | (TY_PTR, 3) => FRAME_2,
        (TY_I64, 6 | 7) => FRAME_4,
        (TY_PTR, 4..=7) => FRAME_5,
        _ => STD_FRAME,
    }
}

/// Build x86_64 DWARF CIE 0 (`"zR"`) and optional CIE 1 (`"zPLR"`) for `.eh_frame`.
/// Returns `(bytes, cie1_off, pers_field_off)`.
pub(crate) fn build_x86_cies(has_personality: bool) -> (Vec<u8>, u32, u32) {
    let mut b = Vec::with_capacity(64);
    let c0_start = b.len();
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.push(1); // version
    b.extend_from_slice(b"zR\0");
    b.push(1); // code_alignment_factor = 1 (x86_64 byte instructions)
    b.push(0x78); // data_alignment_factor = -8
    b.push(16); // return_address_register = rip (16)
    b.push(1); // aug_data_len = 1
    b.push(0x1B); // FDE encoding: pcrel | sdata4
    b.extend_from_slice(&[0x0C, 7, 8, 0x80 | 16, 1]); // def_cfa(rsp, 8); offset(rip, -8)
    while (b.len() - c0_start) % 8 != 0 {
        b.push(0);
    }
    let len0 = (b.len() - c0_start - 4) as u32;
    b[c0_start..c0_start + 4].copy_from_slice(&len0.to_le_bytes());
    if !has_personality {
        return (b, 0, 0);
    }
    let c1_start = b.len();
    b.extend_from_slice(&0u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b.push(1);
    b.extend_from_slice(b"zPLR\0");
    b.push(1);
    b.push(0x78);
    b.push(16);
    b.push(7);
    b.push(0x1B);
    let pers_field_off = b.len() as u32;
    b.extend_from_slice(&0i32.to_le_bytes());
    b.push(0x1B);
    b.push(0x1B);
    b.extend_from_slice(&[0x0C, 7, 8, 0x80 | 16, 1]);
    while (b.len() - c1_start) % 8 != 0 {
        b.push(0);
    }
    let len1 = (b.len() - c1_start - 4) as u32;
    b[c1_start..c1_start + 4].copy_from_slice(&len1.to_le_bytes());
    (b, c1_start as u32, pers_field_off)
}

pub(crate) fn x86_fde_len(cfi: &[u8], has_lsda: bool) -> usize {
    let raw = 4 + 4 + 4 + 4 + 1 + if has_lsda { 4 } else { 0 } + cfi.len();
    align_up(raw as u64, 8) as usize
}

/// 4 KiB-page `__DATA` plan (rebases + Darwin TLV descriptors) for x86_64 Mach-O.
struct DataPlan4K {
    bytes: Vec<u8>,
    total: u32,
    tvars_off: u32,
    tvars_size: u32,
    tdata_off: u32,
    tdata_size: u32,
    tbss_off: u32,
    tbss_size: u32,
    /// `(at, next_stride4, Reloc)`
    rebases: Vec<(u32, u32, Reloc)>,
    page_start: Vec<u16>,
    n_fixups: usize,
}

fn plan_data_4k(m: &ModuleBuf, it: &ImportTable<'_>, funcs: Option<&Funcs>) -> DataPlan4K {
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
    let pages = total.max(1).div_ceil(PAGE4K as u32) as usize;
    let mut page_start = vec![0xFFFFu16; pages];
    let mut rebases = Vec::with_capacity(all.len());
    for (k, &(at, is_rebase, idx)) in fx.iter().enumerate() {
        let page = (at / PAGE4K as u32) as usize;
        if page_start[page] == 0xFFFF {
            page_start[page] = (at % PAGE4K as u32) as u16;
        }
        let next = match fx.get(k + 1) {
            Some(&(nat, ..)) if nat / PAGE4K as u32 == at / PAGE4K as u32 => (nat - at) / 4,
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
    DataPlan4K {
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

struct Buf(Vec<u8>);
impl Buf {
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

fn push_segment(b: &mut Buf, name: &str, vmaddr: u64, vmsize: u64, fileoff: u64, filesize: u64, prot: u32, nsect: u32, flags: u32) {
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
fn push_section(b: &mut Buf, sect: &str, seg: &str, addr: u64, size: u64, off: u32, align: u32, flags: u32) {
    b.name16(sect);
    b.name16(seg);
    b.u64(addr);
    b.u64(size);
    b.u32(off);
    b.u32(align);
    b.u32(0); // reloff
    b.u32(0); // nreloc
    b.u32(flags);
    b.u32(0);
    b.u32(0);
    b.u32(0);
}

/// Compile `m` to a signed `x86_64-apple-darwin` Mach-O executable (on Metal GPU when `gpu` is `Some`, else CPU twin).
pub fn compile_macho_inner(
    m: &ModuleBuf,
    ident: &str,
    dead_strip: bool,
    strip_syms: bool,
    out_path: Option<&Path>,
    mut gpu: Option<&mut MetalContext>,
) -> Result<(Option<Vec<u8>>, CpuTimes), CompileError> {
    check_ids(m).map_err(CompileError::Other)?;
    let t_all = Instant::now();
    let mut tm = CpuTimes::default();
    let pool = shared_pool();

    let t = Instant::now();
    let owned_funcs = (dead_strip && m.strip_plan.is_none()).then(|| Funcs::reachable(m));
    let fr: Option<&Funcs> = if dead_strip { owned_funcs.as_ref().or(m.strip_plan.as_deref()) } else { None };
    tm.strip_ms = t.elapsed().as_secs_f64() * 1e3;
    if let Some(f) = fr {
        tm.funcs = f.starts.len();
        tm.kept_funcs = f.live.iter().filter(|&&l| l).count();
    }

    // 1. Measure & place x86_64 code (GPU or CPU twin).
    let t = Instant::now();
    let gpu_be = match gpu.as_deref_mut() {
        Some(ctx) => Some(X86GpuBackend::new(ctx).map_err(CompileError::Other)?),
        None => None,
    };
    let plan = match (&gpu_be, gpu.as_deref()) {
        (Some(be), Some(ctx)) => be.plan_x86_gpu(ctx, m, fr).map_err(CompileError::Other)?,
        _ => plan_x86_cpu(m, fr),
    };
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    let ops = m.ops();
    let n_ops = ops.len();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let blocks = &m.block_first_op.as_slice()[..m.n_blocks];

    // Live functions for `__eh_frame`, `__gcc_except_tab`, and `LC_SYMTAB`.
    let mut live_fns: Vec<(u32, u32, bool, Op, u32)> = Vec::new(); // (start_op, end_op, has_pads, prologue, lsda_off)
    if let Some(fs) = fr {
        for r in 0..fs.starts.len() {
            if fs.live[r] {
                let s = fs.starts[r];
                live_fns.push((s, fs.end(r, n_ops), fs.pads[r], ops[s as usize], u32::MAX));
            }
        }
    } else {
        let (starts, pads) = crate::unwind::functions(ops);
        for (r, &s) in starts.iter().enumerate() {
            let e = starts.get(r + 1).copied().unwrap_or(n_ops as u32);
            live_fns.push((s, e, pads[r], ops[s as usize], u32::MAX));
        }
    }

    // 2. Unwind tables (`__eh_frame` + `__gcc_except_tab`) and `__DATA` 4 KiB plan.
    let t_img = Instant::now();
    let has_pers = m.personality.is_some();
    let mut lsda = Vec::new();
    let mut lsda_recs = Vec::new();
    if has_pers {
        let mut sites = Vec::new();
        let n_live = live_fns.len();
        for idx in 0..n_live {
            if !live_fns[idx].2 {
                continue;
            }
            let (s, e) = (live_fns[idx].0, live_fns[idx].1);
            let end_ref = live_fns.get(idx + 1).map_or(n_ops as u32, |next| next.0);
            let s_byte = plan.op_byte_off.get(s as usize).copied().unwrap_or(plan.total_bytes);
            let e_byte = plan.op_byte_off.get(end_ref as usize).copied().unwrap_or(plan.total_bytes);
            let fn_byte_bound = e_byte.saturating_sub(s_byte) as u64;
            live_fns[idx].4 = lsda.len() as u32;
            if let Some(bad) = push_lsda_bounded(
                ops,
                blocks,
                s,
                e,
                end_ref,
                false,
                fn_byte_bound,
                &mut sites,
                &mut lsda,
                &mut lsda_recs,
            ) {
                return Err(CompileError::Other(format!(
                    "codegen error at op {bad}: landing pad names a block that does not exist"
                )));
            }
        }
    }
    let (cie_bytes, cie1_off, pers_field_off) = build_x86_cies(has_pers);
    let mut eh_frame_size = cie_bytes.len();
    let mut fde_offs = Vec::with_capacity(live_fns.len());
    for lf in &live_fns {
        fde_offs.push(eh_frame_size as u32);
        eh_frame_size += x86_fde_len(x86_cfi_for_prologue(lf.3), has_pers && lf.4 != u32::MAX);
    }
    eh_frame_size += 4; // 0 terminator

    let it = import_table(m);
    let dplan = plan_data_4k(m, &it, fr);

    // 3. Mach-O header & segment layout (4 KiB pages!).
    let ro_present = !m.rodata.is_empty();
    let lsda_present = !lsda.is_empty();
    let got_bytes = (8 * m.imports.len()) as u64;
    let got_pages = got_bytes.div_ceil(PAGE4K).max(1);
    let got_seg_size = got_pages * PAGE4K;
    let n_dsect = (!m.data.is_empty()) as u32
        + (dplan.tvars_size > 0) as u32
        + (dplan.tdata_size > 0) as u32
        + (dplan.tbss_size > 0) as u32;
    let n_tsect = 1 + ro_present as u32 + 1 /* __eh_frame */ + lsda_present as u32;
    let n_gsect = (got_bytes > 0) as u32;
    let dylib_len = 56u32;
    let extra_len = |p: &String| 24 + (p.len() as u32 + 1).next_multiple_of(8);
    let extra_dylibs: u32 = m.dylibs.iter().map(extra_len).sum();
    let nsect = n_tsect + n_gsect + n_dsect;
    let size_cmds = 72 * 5 + 80 * nsect + 16 + 24 + 80 + 32 + 24 + 24 + 24 + dylib_len + extra_dylibs + 16;
    let text_off = align_up(32 + size_cmds as u64, 16);
    let code_bytes = plan.total_bytes as u64;
    let ro_off = align_up(text_off + code_bytes, 16);
    let eh_off = align_up(ro_off + m.rodata.len() as u64, 8);
    let lsda_off = align_up(eh_off + eh_frame_size as u64, 4);
    let text_seg_size = align_up(lsda_off + lsda.len() as u64, PAGE4K);

    let got_off = text_seg_size;
    let data_off = got_off + got_seg_size;
    let data_seg_size = align_up((dplan.total as u64).max(1), PAGE4K);
    let le_off = data_off + data_seg_size;

    // Build chained fixups blob (with exact `got_off` and `data_off` already known!).
    let fixups = build_chained_fixups_4k(m, &dplan, &it, got_pages as u32, got_off, data_off);

    // Build local symbol table (`LC_SYMTAB`).
    let mut syms_nlist = Vec::new();
    let mut syms_str = vec![0u8];
    let mut nsyms = 0u32;
    if !strip_syms {
        let mut first_name: Vec<Option<&str>> = vec![None; live_fns.len()];
        for (fid, &first) in ffo.iter().enumerate() {
            let Some(name) = m.names.get(fid) else { break };
            if name.is_empty() {
                continue;
            }
            if let Ok(idx) = live_fns.binary_search_by_key(&first, |lf| lf.0) {
                if first_name[idx].is_none() {
                    first_name[idx] = Some(name.as_ref());
                }
            }
        }
        for (idx, nm) in first_name.into_iter().enumerate() {
            let Some(s) = nm else { continue };
            let strx = syms_str.len() as u32;
            syms_str.extend_from_slice(s.as_bytes());
            syms_str.push(0);
            let addr = VM_BASE + text_off + plan.op_byte_off[live_fns[idx].0 as usize] as u64;
            syms_nlist.extend_from_slice(&strx.to_le_bytes());
            syms_nlist.push(0x0E); // N_SECT
            syms_nlist.push(1); // section 1 (__TEXT,__text)
            syms_nlist.extend_from_slice(&0u16.to_le_bytes());
            syms_nlist.extend_from_slice(&addr.to_le_bytes());
            nsyms += 1;
        }
    }
    if syms_str.len() < 16 {
        syms_str.resize(16, 0);
    }
    let str_padded = (syms_str.len() + 15) & !15;
    syms_str.resize(str_padded, 0);
    let sym_off_in_le = fixups.len() as u64;
    let str_off_in_le = sym_off_in_le + syms_nlist.len() as u64;
    let le_before_sig = str_off_in_le + syms_str.len() as u64;

    let sig_off = le_off + le_before_sig;
    let nslots = sig_off.div_ceil(4096);
    let ident_bytes = ident.as_bytes();
    let ident_trunc = &ident_bytes[..ident_bytes.len().min(40)];
    let hash_off = (88 + ident_trunc.len() as u32 + 1 + 3) & !3;
    let cd_len = hash_off as u64 + 32 * nslots;
    let sb_len = 20 + cd_len;
    let sig_size = align_up(sb_len, 16);
    let file_size = (sig_off + sig_size) as usize;
    let le_size = file_size as u64 - le_off;
    let le_vmsize = align_up(le_size, PAGE4K);
    tm.image_ms = t_img.elapsed().as_secs_f64() * 1e3;

    // 4. Emit x86_64 code into `out[text_off..text_off + code_bytes]` (GPU or CPU twin).
    let t_emit = Instant::now();
    let mut out = vec![0u8; file_size];
    let mut layout = [0u64; N_LAYOUT];
    layout[LF_TEXT_OFF as usize] = text_off;
    layout[LF_TEXT_VM as usize] = VM_BASE + text_off;
    layout[LF_RODATA_VM as usize] = VM_BASE + ro_off;
    layout[LF_GOT_VM as usize] = VM_BASE + got_off;
    layout[LF_DATA_VM as usize] = VM_BASE + data_off;
    layout[LF_TVARS_REL as usize] = dplan.tvars_off as u64;

    match (&gpu_be, gpu.as_deref()) {
        (Some(be), Some(ctx)) => {
            be.emit_x86_gpu(ctx, m, &plan, &layout, &mut out[text_off as usize..text_off as usize + code_bytes as usize])?;
        }
        _ => {
            emit_x86_cpu(m, &plan, &layout, &mut out[text_off as usize..text_off as usize + code_bytes as usize])?;
        }
    }
    tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;

    // 5. Write Mach-O header, rodata, unwind tables, GOT binds, data rebases, fixups, symtab, signature.
    let t_lay = Instant::now();
    let mut hdr = Buf(Vec::with_capacity(text_off as usize));
    let ncmds = 14u32 + m.dylibs.len() as u32;
    hdr.u32(0xFEED_FACF);
    hdr.u32(CPU_TYPE_X86_64);
    hdr.u32(CPU_SUBTYPE_X86_64_ALL);
    hdr.u32(2); // MH_EXECUTE
    hdr.u32(ncmds);
    hdr.u32(size_cmds);
    hdr.u32(0x0000_0001 | 0x0000_0004 | 0x0000_0080 | 0x0020_0000 | if dplan.tvars_size > 0 { 0x0080_0000 } else { 0 });
    hdr.u32(0);

    push_segment(&mut hdr, "__PAGEZERO", 0, VM_BASE, 0, 0, 0, 0, 0);
    push_segment(&mut hdr, "__TEXT", VM_BASE, text_seg_size, 0, text_seg_size, 5, n_tsect, 0);
    push_section(&mut hdr, "__text", "__TEXT", VM_BASE + text_off, code_bytes, text_off as u32, 4, 0x8000_0400);
    if ro_present {
        push_section(&mut hdr, "__const", "__TEXT", VM_BASE + ro_off, m.rodata.len() as u64, ro_off as u32, 4, 0);
    }
    push_section(&mut hdr, "__eh_frame", "__TEXT", VM_BASE + eh_off, eh_frame_size as u64, eh_off as u32, 3, 0);
    if lsda_present {
        push_section(&mut hdr, "__gcc_except_tab", "__TEXT", VM_BASE + lsda_off, lsda.len() as u64, lsda_off as u32, 2, 0);
    }
    push_segment(&mut hdr, "__DATA_CONST", VM_BASE + got_off, got_seg_size, got_off, got_seg_size, 3, n_gsect, 0x10);
    if got_bytes > 0 {
        push_section(&mut hdr, "__got", "__DATA_CONST", VM_BASE + got_off, got_bytes, got_off as u32, 3, 6);
    }
    push_segment(&mut hdr, "__DATA", VM_BASE + data_off, data_seg_size, data_off, data_seg_size, 3, n_dsect, 0);
    if !m.data.is_empty() {
        push_section(&mut hdr, "__data", "__DATA", VM_BASE + data_off, m.data.len() as u64, data_off as u32, 4, 0);
    }
    if dplan.tvars_size > 0 {
        push_section(&mut hdr, "__thread_vars", "__DATA", VM_BASE + data_off + dplan.tvars_off as u64, dplan.tvars_size as u64, (data_off + dplan.tvars_off as u64) as u32, 4, 0x13);
    }
    if dplan.tdata_size > 0 {
        push_section(&mut hdr, "__thread_data", "__DATA", VM_BASE + data_off + dplan.tdata_off as u64, dplan.tdata_size as u64, (data_off + dplan.tdata_off as u64) as u32, 4, 0x11);
    }
    if dplan.tbss_size > 0 {
        push_section(&mut hdr, "__thread_bss", "__DATA", VM_BASE + data_off + dplan.tbss_off as u64, dplan.tbss_size as u64, 0, 4, 0x12);
    }
    push_segment(&mut hdr, "__LINKEDIT", VM_BASE + le_off, le_vmsize, le_off, le_size, 1, 0, 0);

    hdr.u32(0x8000_0034); // LC_DYLD_CHAINED_FIXUPS
    hdr.u32(16);
    hdr.u32(le_off as u32);
    hdr.u32(fixups.len() as u32);

    hdr.u32(2); // LC_SYMTAB
    hdr.u32(24);
    hdr.u32((le_off + sym_off_in_le) as u32);
    hdr.u32(nsyms);
    hdr.u32((le_off + str_off_in_le) as u32);
    hdr.u32(syms_str.len() as u32);

    hdr.u32(0xB); // LC_DYSYMTAB
    hdr.u32(80);
    for v in [0, nsyms, nsyms, 0, nsyms, 0] {
        hdr.u32(v);
    }
    hdr.0.resize(hdr.0.len() + 48, 0);

    hdr.u32(0xE); // LC_LOAD_DYLINKER
    hdr.u32(32);
    hdr.u32(12);
    hdr.cstr_pad("/usr/lib/dyld", 20);

    hdr.u32(0x1B); // LC_UUID
    hdr.u32(24);
    hdr.0.extend_from_slice(b"ConcordeX8664Mac");

    hdr.u32(0x32); // LC_BUILD_VERSION (macOS 14.0)
    hdr.u32(24);
    hdr.u32(1);
    hdr.u32(14 << 16);
    hdr.u32(14 << 16);
    hdr.u32(0);

    hdr.u32(0x8000_0028); // LC_MAIN
    hdr.u32(24);
    hdr.u64(text_off + plan.entry_byte_off as u64);
    hdr.u64(0);

    hdr.u32(0xC); // LC_LOAD_DYLIB libSystem
    hdr.u32(dylib_len);
    hdr.u32(24);
    hdr.u32(2);
    hdr.u32(1356 << 16);
    hdr.u32(1 << 16);
    hdr.cstr_pad("/usr/lib/libSystem.B.dylib", (dylib_len - 24) as usize);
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
    out[..hdr.0.len()].copy_from_slice(&hdr.0);

    // Rodata
    par_copy_bytes(&mut out[ro_off as usize..ro_off as usize + m.rodata.len()], &m.rodata);

    // Unwind: `__gcc_except_tab` + `__eh_frame`
    let op_byte = |i: u32| -> u32 {
        plan.op_byte_off.get(i as usize).copied().unwrap_or(plan.total_bytes)
    };
    if !lsda.is_empty() {
        for rec in &lsda_recs {
            let pos = rec[0] as usize;
            let kind = rec[1] & 0xFF;
            let width = (rec[1] >> 8) as usize;
            if kind == R_DIFF {
                let d = (op_byte(rec[2]) as u64).saturating_sub(op_byte(rec[3]) as u64);
                uleb_fixed(&mut lsda[pos..], d, width);
            }
        }
        out[lsda_off as usize..lsda_off as usize + lsda.len()].copy_from_slice(&lsda);
    }
    {
        let eh = &mut out[eh_off as usize..eh_off as usize + eh_frame_size];
        let eh_vaddr = VM_BASE + eh_off;
        let lsda_vaddr = VM_BASE + lsda_off;
        eh[..cie_bytes.len()].copy_from_slice(&cie_bytes);
        if let Some((pers_fn, _)) = m.personality {
            let pers_vaddr = VM_BASE + text_off + plan.func_byte_off[pers_fn.0 as usize] as u64;
            let rel = (pers_vaddr as i64 - (eh_vaddr + pers_field_off as u64) as i64) as i32;
            let po = pers_field_off as usize;
            eh[po..po + 4].copy_from_slice(&rel.to_le_bytes());
        }
        for (idx, lf) in live_fns.iter().enumerate() {
            let s_b = op_byte(lf.0);
            let e_b = live_fns.get(idx + 1).map_or(plan.total_bytes, |next| op_byte(next.0));
            let fn_vaddr = VM_BASE + text_off + s_b as u64;
            let fn_len = e_b.saturating_sub(s_b);
            let fde_off = fde_offs[idx] as usize;
            let has_lsda = has_pers && lf.4 != u32::MAX;
            let cfi = x86_cfi_for_prologue(lf.3);
            let total = x86_fde_len(cfi, has_lsda);
            eh[fde_off..fde_off + 4].copy_from_slice(&((total - 4) as u32).to_le_bytes());
            let cie_ptr = (fde_off as u32 + 4) - if has_lsda { cie1_off } else { 0 };
            eh[fde_off + 4..fde_off + 8].copy_from_slice(&cie_ptr.to_le_bytes());
            let pc_rel = (fn_vaddr as i64 - (eh_vaddr + fde_off as u64 + 8) as i64) as i32;
            eh[fde_off + 8..fde_off + 12].copy_from_slice(&pc_rel.to_le_bytes());
            eh[fde_off + 12..fde_off + 16].copy_from_slice(&fn_len.to_le_bytes());
            let mut p = fde_off + 16;
            if has_lsda {
                eh[p] = 4;
                p += 1;
                let lsda_rel = ((lsda_vaddr + lf.4 as u64) as i64 - (eh_vaddr + p as u64) as i64) as i32;
                eh[p..p + 4].copy_from_slice(&lsda_rel.to_le_bytes());
                p += 4;
            } else {
                eh[p] = 0;
                p += 1;
            }
            eh[p..p + cfi.len()].copy_from_slice(cfi);
        }
    }

    // GOT chained bind entries (512 entries per 4 KiB page, stride 4 -> next = 2)
    const GOT_PER_PAGE_4K: usize = (PAGE4K / 8) as usize;
    for (i, &ord) in it.ordinal.iter().enumerate() {
        let last_in_page = i + 1 == it.ordinal.len() || (i + 1) % GOT_PER_PAGE_4K == 0;
        let next: u64 = if last_in_page { 0 } else { 2 };
        let entry = (ord as u64) | (next << 51) | (1u64 << 63);
        let at = got_off as usize + 8 * i;
        out[at..at + 8].copy_from_slice(&entry.to_le_bytes());
    }

    // Data + chained rebase entries (`DYLD_CHAINED_PTR_64`)
    par_copy_bytes(&mut out[data_off as usize..data_off as usize + dplan.bytes.len()], &dplan.bytes);
    for &(at, next, r) in &dplan.rebases {
        let target = match r.target {
            RelocTarget::Func(f) => VM_BASE + text_off + plan.func_byte_off[f.0 as usize] as u64,
            RelocTarget::Rodata(o) => VM_BASE + ro_off + o as u64,
            RelocTarget::Data(o) => VM_BASE + data_off + o as u64,
        } + r.addend as u64;
        // DYLD_CHAINED_PTR_64 rebase: target in bits [0..36], next (stride 4) in bits [51..63], bind=0.
        let encoded = (target & ((1u64 << 36) - 1)) | ((next as u64) << 51);
        let p = data_off as usize + at as usize;
        out[p..p + 8].copy_from_slice(&encoded.to_le_bytes());
    }

    // `__LINKEDIT`: fixups + symtab + strtab + ad-hoc SHA-256 CodeDirectory
    out[le_off as usize..le_off as usize + fixups.len()].copy_from_slice(&fixups);
    if !syms_nlist.is_empty() {
        let s0 = (le_off + sym_off_in_le) as usize;
        out[s0..s0 + syms_nlist.len()].copy_from_slice(&syms_nlist);
    }
    let st0 = (le_off + str_off_in_le) as usize;
    out[st0..st0 + syms_str.len()].copy_from_slice(&syms_str);

    let mut cd = Buf(Vec::with_capacity(20 + hash_off as usize));
    cd.be32(0xFADE_0CC0);
    cd.be32(sb_len as u32);
    cd.be32(1);
    cd.be32(0);
    cd.be32(20);
    cd.be32(0xFADE_0C02);
    cd.be32(cd_len as u32);
    cd.be32(0x0002_0400);
    cd.be32(0x0002_0002);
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
    cd.be64(1);
    cd.cstr_pad(std::str::from_utf8(ident_trunc).unwrap_or("concorde_x86"), (hash_off - 88) as usize);
    out[sig_off as usize..sig_off as usize + cd.0.len()].copy_from_slice(&cd.0);
    tm.layout_image_ms = t_lay.elapsed().as_secs_f64() * 1e3;

    // Parallel SHA-256 code-signature hashing
    let t_sha = Instant::now();
    let hash_base = sig_off as usize + 20 + hash_off as usize;
    let out_base = out.as_mut_ptr() as usize;
    let sha_chunk = (nslots as usize).div_ceil(pool.threads() * 8).clamp(16, 128);
    par_chunks(pool, nslots as usize, sha_chunk, &|lo, hi| {
        for g in lo..hi {
            let start = g * 4096;
            let end = (start + 4096).min(sig_off as usize);
            // SAFETY: reads `[0..sig_off)` (immutable) and writes disjoint 32-byte slot at `hash_base + 32*g`.
            let bytes = unsafe { std::slice::from_raw_parts((out_base as *const u8).add(start), end - start) };
            let h = sha256(bytes);
            unsafe {
                std::ptr::copy_nonoverlapping(h.as_ptr(), (out_base as *mut u8).add(hash_base + 32 * g), 32);
            }
        }
    });
    tm.sha_ms = t_sha.elapsed().as_secs_f64() * 1e3;

    tm.file_bytes = file_size;
    tm.text_bytes = code_bytes as usize;
    let t_wr = Instant::now();
    let ret = match out_path {
        Some(p) => {
            write_file(pool, p, &out).map_err(CompileError::Other)?;
            None
        }
        None => Some(out),
    };
    tm.write_ms = t_wr.elapsed().as_secs_f64() * 1e3;
    tm.total_ms = t_all.elapsed().as_secs_f64() * 1e3;
    Ok((ret, tm))
}

fn build_chained_fixups_4k(
    m: &ModuleBuf,
    d: &DataPlan4K,
    it: &ImportTable<'_>,
    got_pages: u32,
    got_off: u64,
    data_off: u64,
) -> Vec<u8> {
    let n = m.imports.len() as u32;
    let n_names = it.names.len() as u32;
    let mut syms = Vec::new();
    let mut offs = Vec::new();
    for s in &it.names {
        offs.push(syms.len() as u32);
        syms.extend_from_slice(s.as_bytes());
        syms.push(0);
    }
    let starts = 32u32;
    let got_starts = 24u32;
    let got_len = if n > 0 { (22 + 2 * got_pages + 7) & !7 } else { 0 };
    let data_starts = got_starts + got_len;
    let data_len = if d.n_fixups > 0 { (22 + 2 * d.page_start.len() as u32 + 7) & !7 } else { 0 };
    let imports = starts + data_starts + data_len;
    let symbols = imports + 4 * n_names;
    let mut w = Buf(Vec::with_capacity(symbols as usize + syms.len() + 16));
    w.u32(0); // fixups_version
    w.u32(starts);
    w.u32(imports);
    w.u32(symbols);
    w.u32(n_names);
    w.u32(1); // DYLD_CHAINED_IMPORT
    w.u32(0);
    w.u32(0);
    w.u32(5); // seg_count
    for i in 0..5u32 {
        w.u32(match i {
            2 if n > 0 => got_starts,
            3 if d.n_fixups > 0 => data_starts,
            _ => 0,
        });
    }
    if n > 0 {
        w.u32(got_len);
        w.u16(PAGE4K as u16);
        w.u16(2); // DYLD_CHAINED_PTR_64
        w.u64(got_off);
        w.u32(0);
        w.u16(got_pages as u16);
        for _ in 0..got_pages {
            w.u16(0);
        }
        w.pad_to(8);
    }
    if d.n_fixups > 0 {
        w.u32(data_len);
        w.u16(PAGE4K as u16);
        w.u16(2); // DYLD_CHAINED_PTR_64
        w.u64(data_off);
        w.u32(0);
        w.u16(d.page_start.len() as u16);
        for &p in &d.page_start {
            w.u16(p);
        }
        w.pad_to(8);
    }
    debug_assert_eq!(w.0.len() as u32, imports);
    for (&o, s) in offs.iter().zip(&it.names) {
        let lib = m.import_lib.get(*s).copied().unwrap_or(1) as u32;
        w.u32(lib | (o << 9));
    }
    w.0.extend_from_slice(&syms);
    w.pad_to(8);
    w.0
}
