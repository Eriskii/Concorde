//! Direct zero-`ld` Mach-O 64-bit executable writer for `x86_64-apple-darwin`.
//!
//! Emits a signed `CPU_TYPE_X86_64` (`0x0100_0007`), `CPU_SUBTYPE_X86_64_ALL` (`3`) Mach-O executable with 4 KiB
//! segment pages, `LC_DYLD_CHAINED_FIXUPS` (4 KiB page chains for `__DATA_CONST,__got` and `__DATA`),
//! `LC_SYMTAB`, `__TEXT,__eh_frame` + `__TEXT,__gcc_except_tab`, Darwin `__DATA,__thread_vars` TLV descriptors,
//! and ad-hoc SHA-256 `LC_CODE_SIGNATURE`. Uses the shared `x86` GPU or CPU twin backend byte-for-byte, or the native
//! x86_64 linker (`native.rs`) when the module has optimized functions.

use std::path::Path;
use std::time::Instant;

use concorde_cpu::{FxMap, shared_pool};
use concorde_gpu::MetalContext;

use crate::cpu::{CompileError, CpuTimes, write_file};
use crate::elf::{
    build_dwarf_cies, fde_byte_len, is_func_live, patch_lsda_offsets, write_eh_frame_section, write_eh_frame_section_cfi,
};
use crate::ir::{ModuleBuf, Op, RelocTarget};
use crate::libout::{
    Buf, align_up, build_chained_fixups, build_export_trie_exact, live_exports, plan_macho_data, push_section, push_segment,
    write_adhoc_codesig,
};
use crate::macho::check_ids;
use crate::macho_fixups::{import_table, par_copy_bytes};
use crate::native::{X64FnEh, X64NativeLayout, emit_x64_native_bytes, plan_x64_native_layout, x64_eh_tables};
use crate::opcodes::*;
use crate::strip::Funcs;
use crate::unwind::{lsda_shape_eq, lsda_shape_hash, push_lsda_bounded};

use super::gpu::{X86CodePlan, X86GpuBackend, emit_x86_cpu, plan_x86_cpu};

const VM_BASE: u64 = 0x1_0000_0000;
const PAGE4K: u64 = 0x1000;
const CPU_TYPE_X86_64: u32 = 0x0100_0007;
const CPU_SUBTYPE_X86_64_ALL: u32 = 3;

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

/// Where the code of the module goes: every function a stencil function, or optimized functions among them.
enum CodeLayout {
    Stencil(X86CodePlan),
    Native(X64NativeLayout),
}

impl CodeLayout {
    fn total_bytes(&self) -> u32 {
        match self {
            CodeLayout::Stencil(p) => p.total_bytes,
            CodeLayout::Native(p) => p.total_bytes,
        }
    }

    fn entry_byte_off(&self) -> u64 {
        match self {
            CodeLayout::Stencil(p) => p.entry_byte_off as u64,
            CodeLayout::Native(p) => p.entry_off as u64,
        }
    }

    fn func_byte_off(&self, f: u32) -> u64 {
        match self {
            CodeLayout::Stencil(p) => p.func_byte_off[f as usize] as u64,
            CodeLayout::Native(p) => p.reloc_func_off[f as usize] as u64,
        }
    }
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
    let use_native = m.has_native_fns() || !m.func_order.is_empty();
    let gpu_be = match gpu.as_deref_mut() {
        Some(ctx) if !use_native => Some(X86GpuBackend::new(ctx).map_err(CompileError::Other)?),
        _ => None,
    };
    let plan = match (&gpu_be, gpu.as_deref()) {
        _ if use_native => {
            let nl = plan_x64_native_layout(pool, m, dead_strip, fr).map_err(CompileError::Other)?;
            tm.funcs = m.n_funcs;
            tm.kept_funcs = nl.order.len();
            CodeLayout::Native(nl)
        }
        (Some(be), Some(ctx)) => CodeLayout::Stencil(be.plan_x86_gpu(ctx, m, fr).map_err(CompileError::Other)?),
        _ => CodeLayout::Stencil(plan_x86_cpu(m, fr)),
    };
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    let ops = m.ops();
    let n_ops = ops.len();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let blocks = &m.block_first_op.as_slice()[..m.n_blocks];

    // Live functions for `__eh_frame`, `__gcc_except_tab`, and `LC_SYMTAB`.
    let mut live_fns: Vec<(u32, u32, bool, Op, u32)> = Vec::new(); // (start_op, end_op, has_pads, prologue, lsda_off)
    if use_native {
        // `x64_eh_tables` below lists them, with their unwind information.
    } else if let Some(fs) = fr {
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
    let mut native_eh: Vec<X64FnEh> = Vec::new();
    if let CodeLayout::Native(nl) = &plan {
        (native_eh, lsda) = x64_eh_tables(m, nl, fr, |_| {}).map_err(CompileError::Other)?;
    } else if let CodeLayout::Stencil(plan) = &plan
        && has_pers
    {
        let mut sites = Vec::new();
        let dedup = m.compact_eh;
        let mut lsda_dedup: FxMap<(u64, u32), Vec<(u32, u32, u32)>> = FxMap::default();
        let n_live = live_fns.len();
        for idx in 0..n_live {
            if !live_fns[idx].2 {
                continue;
            }
            let (s, e) = (live_fns[idx].0, live_fns[idx].1);
            if dedup {
                let key = (lsda_shape_hash(ops, blocks, s, e), e - s);
                if let Some(cands) = lsda_dedup.get(&key)
                    && let Some(&(_, _, off)) =
                        cands.iter().find(|&&(s1, e1, _)| lsda_shape_eq(ops, blocks, s1, e1, s, e))
                {
                    live_fns[idx].4 = off;
                    continue;
                }
            }
            let end_ref = live_fns.get(idx + 1).map_or(n_ops as u32, |next| next.0);
            let s_byte = plan.op_byte_off.get(s as usize).copied().unwrap_or(plan.total_bytes);
            let e_byte = plan.op_byte_off.get(end_ref as usize).copied().unwrap_or(plan.total_bytes);
            let fn_byte_bound = e_byte.saturating_sub(s_byte) as u64;
            let off = lsda.len() as u32;
            live_fns[idx].4 = off;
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
            if dedup {
                let key = (lsda_shape_hash(ops, blocks, s, e), e - s);
                lsda_dedup.entry(key).or_default().push((s, e, off));
            }
        }
    }
    let (cie_bytes, cie1_off, pers_field_off) = build_dwarf_cies(true, has_pers);
    let mut eh_frame_size = cie_bytes.len();
    let mut fde_offs = Vec::with_capacity(live_fns.len() + native_eh.len());
    for lf in &live_fns {
        fde_offs.push(eh_frame_size as u32);
        eh_frame_size += fde_byte_len(x86_cfi_for_prologue(lf.3), has_pers && lf.4 != u32::MAX);
    }
    for f in &native_eh {
        fde_offs.push(eh_frame_size as u32);
        eh_frame_size += fde_byte_len(&f.cfi, has_pers && f.lsda_off != u32::MAX);
    }
    eh_frame_size += 4; // 0 terminator

    let it = import_table(m);
    let dplan = plan_macho_data(m, &it, fr, PAGE4K as u32);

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
    // What libraries find in the program: C code linked into it (which becomes a library of its own), and plugins.
    let [fn_exports, data_exports] = live_exports(m, |f| match &plan {
        CodeLayout::Native(nl) => nl.live_ids.get(f as usize).copied().unwrap_or(false),
        CodeLayout::Stencil(_) => ffo.get(f as usize).is_some_and(|&first| is_func_live(fr, f, first)),
    });
    let has_exports = !fn_exports.is_empty() || !data_exports.is_empty();
    let dylib_len = 56u32;
    let extra_len = |p: &String| 24 + (p.len() as u32 + 1).next_multiple_of(8);
    let extra_dylibs: u32 = m.dylibs.iter().map(extra_len).sum();
    let nsect = n_tsect + n_gsect + n_dsect;
    let size_cmds = 72 * 5
        + 80 * nsect
        + 16 // LC_DYLD_CHAINED_FIXUPS
        + if has_exports { 16 } else { 0 }
        + 24 + 80 + 32 + 24 + 24 + 24 + dylib_len + extra_dylibs + 16;
    let text_off = align_up(32 + size_cmds as u64, 16);
    let code_bytes = plan.total_bytes() as u64;
    let ro_off = align_up(text_off + code_bytes, 16);
    let eh_off = align_up(ro_off + m.rodata.len() as u64, 8);
    let lsda_off = align_up(eh_off + eh_frame_size as u64, 4);
    let text_seg_size = align_up(lsda_off + lsda.len() as u64, PAGE4K);

    let got_off = text_seg_size;
    let data_off = got_off + got_seg_size;
    let data_seg_size = align_up((dplan.total as u64).max(1), PAGE4K);
    let le_off = data_off + data_seg_size;

    // Build chained fixups blob (5 segments: 0=__PAGEZERO, 1=__TEXT, 2=__DATA_CONST, 3=__DATA, 4=__LINKEDIT; `DYLD_CHAINED_PTR_64 = 2`).
    let fixups = build_chained_fixups(m, &dplan, &it, PAGE4K as u16, 5, 2, 3, 2, got_pages as u16, got_off, data_off);

    // Offsets in the image, whose `__TEXT` starts at its first byte.
    let mut exports: Vec<(String, u64)> = Vec::with_capacity(fn_exports.len() + data_exports.len());
    exports.extend(fn_exports.into_iter().map(|(name, f)| (name, text_off + plan.func_byte_off(f))));
    exports.extend(data_exports.into_iter().map(|(name, off)| (name, data_off + off as u64)));
    let mut trie = build_export_trie_exact(&exports);
    trie.resize(trie.len().next_multiple_of(8), 0);
    let trie_off = align_up(fixups.len() as u64, 8);

    // Build local symbol table (`LC_SYMTAB`).
    let mut syms_nlist = Vec::new();
    let mut syms_str = vec![0u8];
    let mut nsyms = 0u32;
    if !strip_syms {
        // `(name, code offset)` of each function, in code order.
        let mut named: Vec<(&str, u64)> = Vec::new();
        match &plan {
            CodeLayout::Native(_) => {
                for f in &native_eh {
                    if let Some(name) = m.names.get(f.fid as usize) {
                        named.push((name.as_ref(), f.off));
                    }
                }
            }
            CodeLayout::Stencil(plan) => {
                let mut first_name: Vec<Option<&str>> = vec![None; live_fns.len()];
                for (fid, &first) in ffo.iter().enumerate() {
                    let Some(name) = m.names.get(fid) else { break };
                    if !name.is_empty()
                        && let Ok(idx) = live_fns.binary_search_by_key(&first, |lf| lf.0)
                        && first_name[idx].is_none()
                    {
                        first_name[idx] = Some(name.as_ref());
                    }
                }
                for (lf, nm) in live_fns.iter().zip(first_name) {
                    if let Some(name) = nm {
                        named.push((name, plan.op_byte_off[lf.0 as usize] as u64));
                    }
                }
            }
        }
        for (s, off) in named {
            if s.is_empty() {
                continue;
            }
            let strx = syms_str.len() as u32;
            syms_str.extend_from_slice(s.as_bytes());
            syms_str.push(0);
            let addr = VM_BASE + text_off + off;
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
    let sym_off_in_le = if has_exports { trie_off + trie.len() as u64 } else { fixups.len() as u64 };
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

    let code_out = &mut out[text_off as usize..text_off as usize + code_bytes as usize];
    match (&plan, &gpu_be, gpu.as_deref()) {
        (CodeLayout::Native(p), _, _) => emit_x64_native_bytes(pool, m, fr, p, &layout, &[], &[], code_out)?,
        (CodeLayout::Stencil(p), Some(be), Some(ctx)) => be.emit_x86_gpu(ctx, m, p, &layout, code_out)?,
        (CodeLayout::Stencil(p), _, _) => emit_x86_cpu(m, p, &layout, code_out)?,
    }
    tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;

    // 5. Write Mach-O header, rodata, unwind tables, GOT binds, data rebases, fixups, symtab, signature.
    let t_lay = Instant::now();
    let mut hdr = Buf(Vec::with_capacity(text_off as usize));
    let ncmds = 14u32 + has_exports as u32 + m.dylibs.len() as u32;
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

    if has_exports {
        hdr.u32(0x8000_0033); // LC_DYLD_EXPORTS_TRIE
        hdr.u32(16);
        hdr.u32((le_off + trie_off) as u32);
        hdr.u32(trie.len() as u32);
    }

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
    hdr.u64(text_off + plan.entry_byte_off());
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
    let eh_out = &mut out[eh_off as usize..eh_off as usize + eh_frame_size];
    let pers_vm = m.personality.map(|(f, _)| VM_BASE + text_off + plan.func_byte_off(f.0));
    match &plan {
        CodeLayout::Native(_) => write_eh_frame_section_cfi(
            eh_out,
            &cie_bytes,
            cie1_off,
            pers_field_off,
            pers_vm,
            VM_BASE + eh_off,
            VM_BASE + lsda_off,
            &fde_offs,
            native_eh.iter().map(|f| (VM_BASE + text_off + f.off, f.len, f.cfi.as_slice(), f.lsda_off)),
        ),
        CodeLayout::Stencil(plan) => {
            let op_byte =
                |i: u32| -> u64 { plan.op_byte_off.get(i as usize).copied().unwrap_or(plan.total_bytes) as u64 };
            if !lsda.is_empty() {
                patch_lsda_offsets(&mut lsda, &lsda_recs, op_byte);
            }
            write_eh_frame_section(
                eh_out,
                &cie_bytes,
                cie1_off,
                pers_field_off,
                pers_vm,
                VM_BASE + eh_off,
                VM_BASE + lsda_off,
                &fde_offs,
                live_fns.iter().enumerate().map(|(idx, lf)| {
                    let s_b = op_byte(lf.0);
                    let e_b = live_fns.get(idx + 1).map_or(plan.total_bytes as u64, |next| op_byte(next.0));
                    (VM_BASE + text_off + s_b, e_b.saturating_sub(s_b), lf.3, lf.4)
                }),
                true,
            );
        }
    }
    out[lsda_off as usize..lsda_off as usize + lsda.len()].copy_from_slice(&lsda);

    // GOT chained bind entries (512 entries per 4 KiB page, stride 4 -> next = 2)
    const GOT_PER_PAGE_4K: usize = (PAGE4K / 8) as usize;
    for (i, &ord) in it.ordinal.iter().enumerate() {
        let next: u64 = if i + 1 == it.ordinal.len() || (i + 1) % GOT_PER_PAGE_4K == 0 { 0 } else { 2 };
        let entry = (ord as u64) | (next << 51) | (1u64 << 63);
        let at = got_off as usize + 8 * i;
        out[at..at + 8].copy_from_slice(&entry.to_le_bytes());
    }

    // Data + chained rebase entries (`DYLD_CHAINED_PTR_64`)
    par_copy_bytes(&mut out[data_off as usize..data_off as usize + dplan.bytes.len()], &dplan.bytes);
    for &(at, next, r) in &dplan.rebases {
        let target = match r.target {
            RelocTarget::Func(f) => VM_BASE + text_off + plan.func_byte_off(f.0),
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
    out[(le_off + trie_off) as usize..][..trie.len()].copy_from_slice(&trie);
    if !syms_nlist.is_empty() {
        let s0 = (le_off + sym_off_in_le) as usize;
        out[s0..s0 + syms_nlist.len()].copy_from_slice(&syms_nlist);
    }
    let st0 = (le_off + str_off_in_le) as usize;
    out[st0..st0 + syms_str.len()].copy_from_slice(&syms_str);
    tm.layout_image_ms = t_lay.elapsed().as_secs_f64() * 1e3;

    // Parallel SHA-256 code-signature hashing
    let t_sha = Instant::now();
    let ident_str = std::str::from_utf8(ident_trunc).unwrap_or("concorde_x86");
    write_adhoc_codesig(pool, &mut out, sig_off, hash_off, nslots as usize, text_seg_size, 1, ident_str);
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
