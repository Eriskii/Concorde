//! ELF64 `ET_REL` relocatable `.o` -> GNU `.a` (`staticlib`, AArch64 & x86_64).

use std::path::Path;
use std::time::Instant;

use concorde_cpu::{FxMap, shared_pool};

use crate::cpu::{CompileError, CpuBackend, CpuTimes, is_bit, measure_op_at};
use crate::elf::{
    ElfArch, ElfConfig, STB_GLOBAL, STB_WEAK, aarch64_cfi_for_prologue, build_dwarf_cies, collect_live_relocs,
    fde_byte_len, is_func_live, patch_lsda_offsets,
};
use crate::ir::{ModuleBuf, NativeReloc, Op, Reloc, RelocTarget, with_far_call};
use crate::macho::check_ids_opt;
use crate::native::{self, NativeTlsMode, stencil_op_range};
use crate::opcodes::*;
use crate::strip::Funcs;
use crate::x86::macho_x86::x86_cfi_for_prologue;

use super::{
    DualCodePlan, align_up, align16, build_lsda_table, clear_arm64_adrp_pair, clear_arm64_tlsdesc_seq,
    collect_live_fns, live_op_ranges, wrap_gnu_archive, write_or_return,
};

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

/// What an address in the code refers to that only the linker knows.
#[derive(Clone, Copy)]
enum Ref {
    /// The GOT entry of an import.
    Got(u32),
    Func(u32),
    Data(u32),
    Rodata(u32),
    /// The TLSDESC descriptor of a thread-local.
    Tls(u32),
}

/// The code of the object file, whichever way it was made.
struct Code {
    bytes: Vec<u8>,
    /// Per `FuncId`: byte offset, `u32::MAX` if the function is not in the file.
    func_off: Vec<u32>,
    /// References by byte offset: of the `adrp` on ARM64, of the `disp32` (the last bytes of its instruction) on x86_64.
    refs: Vec<(u64, Ref)>,
    /// Offset, length, CFI instructions and exception table offset (`u32::MAX` without one) of each function.
    eh: Vec<(u64, u64, Vec<u8>, u32)>,
    lsda: Vec<u8>,
}

impl Code {
    fn func_byte(&self, fid: u32) -> Option<u64> {
        self.func_off.get(fid as usize).filter(|&&o| o != u32::MAX).map(|&o| o as u64)
    }

    /// Where the function `fid` is, for a relocation that points at it.
    fn target(&self, m: &ModuleBuf, fid: u32) -> Result<i64, CompileError> {
        self.func_byte(fid).map(|o| o as i64).ok_or_else(|| {
            let name = m.names.get(fid as usize).filter(|n| !n.is_empty()).map_or("without a name", |n| n);
            CompileError::Other(format!("static library: a relocation points at function {fid} ({name}), which was left out"))
        })
    }
}

/// The reference of a stencil op emitted at byte `off`, if it has one (`far`: an ARM64 call through an address).
fn stencil_ref(op: Op, far: bool, is_x86: bool, off: u64) -> Option<(u64, Ref)> {
    let sub = with_far_call(op, far).flags & 7;
    let (r, x86_at) = match op.code {
        OP_CALLEXT => (Ref::Got(op.a), 7),
        OP_GLOBALADDR if sub == 2 => (Ref::Got(op.a), 3),
        OP_GLOBALADDR if sub == 1 => (Ref::Rodata(op.a), 3),
        OP_GLOBALADDR if sub == 0 => (Ref::Data(op.a), 3),
        OP_TLSADDR if sub == ELF_TLSDESC_SUB => (Ref::Tls(op.a), 3),
        OP_FUNCADDR => (Ref::Func(op.a), 3),
        OP_CALL if !is_x86 && sub == 1 => (Ref::Func(op.a), 0),
        OP_TAILCALL if !is_x86 && sub == 1 => return Some((off + 8, Ref::Func(op.a))),
        _ => return None,
    };
    Some((off + if is_x86 { x86_at } else { 0 }, r))
}

/// The reference of a relocation of an optimized function that starts at byte `off`; `None` for a call inside the
/// code, which is already resolved.
fn native_ref(r: NativeReloc, off: u64) -> Result<Option<(u64, Ref)>, CompileError> {
    let word = |w: u32| off + 4 * w as u64;
    let byte = |b: u32| off + b as u64;
    Ok(Some(match r {
        // The distance between two functions is the same wherever the code goes.
        NativeReloc::CallFunc { .. } | NativeReloc::X64Rel32Func { .. } => return Ok(None),
        NativeReloc::CallExt { word: w, import, .. } | NativeReloc::ExtDataGot { word: w, import } => {
            (word(w), Ref::Got(import))
        }
        NativeReloc::FuncAddr { word: w, func } => (word(w), Ref::Func(func)),
        NativeReloc::RodataAddr { word: w, off } | NativeReloc::JumpTable { word: w, jmptab: off } => {
            (word(w), Ref::Rodata(off))
        }
        NativeReloc::DataAddr { word: w, off } => (word(w), Ref::Data(off)),
        NativeReloc::Arm64TlsDescGot { word: w, tlv } => (word(w), Ref::Tls(tlv)),
        NativeReloc::X64GotRel32Ext { off: b, import, .. } => (byte(b), Ref::Got(import)),
        NativeReloc::X64Rel32Rodata { off: b, ro_off: o } | NativeReloc::X64Rel32JumpTable { off: b, jmptab: o } => {
            (byte(b), Ref::Rodata(o))
        }
        NativeReloc::X64Rel32Data { off: b, data_off } => (byte(b), Ref::Data(data_off)),
        NativeReloc::X64TlsDescGot { off: b, tlv } => (byte(b), Ref::Tls(tlv)),
        NativeReloc::TlsAddr { .. }
        | NativeReloc::Arm64TlsLocalExec { .. }
        | NativeReloc::X64TlsLocalExec { .. }
        | NativeReloc::X64TlvDesc { .. } => {
            return Err(CompileError::Other(format!("{r:?} in an ELF static library: thread-locals need TLSDESC")));
        }
    }))
}

/// Places and emits a module of stencils only (`-O0`).
fn stencil_code(m: &ModuleBuf, is_x86: bool, strip: bool, fr: Option<&Funcs>, tm: &mut CpuTimes) -> Result<Code, CompileError> {
    let t = Instant::now();
    let mut no_gpu = None;
    let code = DualCodePlan::plan(m, is_x86, strip, fr, &mut no_gpu)?;
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    let t_emit = Instant::now();
    let mut layout = [0u64; N_LAYOUT];
    layout[LF_TEXT_WORDS as usize] = code.arm.as_ref().map_or(0, |p| p.total_words as u64);
    let (bytes, kept_off, dead_rejects) = code.emit_bytes(m, fr, &layout, &no_gpu)?;
    tm.dead_rejects = dead_rejects;
    tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;

    let ops = m.ops();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let op_byte_end = |i: u32| code.op_byte_or_end(fr, &kept_off, m.n_ops, i);

    let mut live_fns = collect_live_fns(ops, fr);
    let (mut lsda, lsda_recs) = build_lsda_table(m, &code, &mut live_fns)?;
    if !lsda.is_empty() {
        patch_lsda_offsets(&mut lsda, &lsda_recs, op_byte_end);
    }
    let eh = live_fns
        .iter()
        .filter_map(|lf| {
            let s = op_byte_end(lf.start_op);
            let len = op_byte_end(lf.next_live_op).saturating_sub(s);
            (len > 0).then(|| (s, len, prologue_cfi(is_x86, lf.prologue), lf.lsda_off))
        })
        .collect();
    let mut refs = Vec::new();
    for (lo, hi) in live_op_ranges(fr, ops.len()) {
        for (i, &op) in ops.iter().enumerate().take(hi).skip(lo) {
            let far = code.arm.as_ref().is_some_and(|p| p.is_far_call(i));
            refs.extend(stencil_ref(op, far, is_x86, code.op_byte(fr, &kept_off, i) as u64));
        }
    }
    let func_off = (0..m.n_funcs as u32)
        .map(|f| if is_func_live(fr, f, ffo[f as usize]) { code.func_byte(ffo, f) as u32 } else { u32::MAX })
        .collect();
    Ok(Code { bytes, func_off, refs, eh, lsda })
}

/// Places and emits a module with optimized functions (stencils for the rest) for ARM64.
fn native_code_arm64(m: &ModuleBuf, strip: bool, fr: Option<&Funcs>, tm: &mut CpuTimes) -> Result<Code, CompileError> {
    let t = Instant::now();
    let be = CpuBackend::new().dead_strip(strip);
    let nl = native::plan_native_layout(&be, m, strip, fr).map_err(CompileError::Other)?;
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    // Every address is 0 for now; the relocations below give the linker what it needs.
    let t_emit = Instant::now();
    let mut layout = [0u64; N_LAYOUT];
    layout[LF_TEXT_WORDS as usize] = nl.total_words as u64;
    let mut words = vec![0u32; nl.total_words as usize];
    let descs = vec![Some(0); m.tlvs.len()];
    native::emit_native_words_tls(&be, m, fr, &nl, &layout, None, NativeTlsMode::ElfTlsDesc(&descs), &mut words)
        .map_err(CompileError::Other)?;
    let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;

    let ops = m.ops();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let blocks = &m.block_first_op.as_slice()[..m.n_blocks];
    let has_pers = m.personality.is_some();
    let (mut refs, mut eh, mut lsda) = (Vec::new(), Vec::with_capacity(nl.order.len()), Vec::new());
    for &fid in &nl.order {
        let i = fid as usize;
        let (w0, len) = (nl.fn_word_off[i], nl.fn_word_len[i]);
        if len == 0 {
            continue;
        }
        let off = 4 * w0 as u64;
        let (cfi, table) = if let Some(Some(nf)) = m.native_fns.get(i) {
            for &r in &nf.relocs {
                refs.extend(native_ref(r, off)?);
            }
            let table = (has_pers && !nf.call_sites.is_empty())
                .then(|| native::build_native_lsda_bytes(len, &nf.call_sites));
            (native::aarch64_cfi_for_native(nf.unwind), table)
        } else if let Some((s, e)) = stencil_op_range(ffo, ops, m.n_ops, fr, i) {
            let mut w = w0;
            for idx in s..e {
                let far = nl.stencil_far_calls || (!nl.stencil_far_bits.is_empty() && is_bit(&nl.stencil_far_bits, idx));
                refs.extend(stencil_ref(ops[idx], far, false, 4 * w as u64));
                w += measure_op_at(ops, &be.tables, &nl.stencil_bh, blocks, idx, s, e, far).1;
            }
            let table = if has_pers {
                native::build_stencil_lsda_bytes(&be, m, &nl, s, e, len).map_err(CompileError::Other)?
            } else {
                None
            };
            (prologue_cfi(false, ops[s]), table)
        } else {
            continue;
        };
        let lsda_off = table.map_or(u32::MAX, |t| {
            let at = lsda.len() as u32;
            lsda.extend_from_slice(&t);
            at
        });
        eh.push((off, 4 * len as u64, cfi, lsda_off));
    }
    // Far calls go through `adrp x16; add x16; br x16`.
    refs.extend(nl.veneers.iter().map(|v| (4 * v.word_off as u64, Ref::Func(v.callee_fid))));
    let func_off = nl.fn_word_off.iter().map(|&w| if w == u32::MAX { w } else { 4 * w }).collect();
    Ok(Code { bytes, func_off, refs, eh, lsda })
}

/// Places and emits a module with optimized functions (stencils for the rest) for x86_64.
fn native_code_x64(m: &ModuleBuf, strip: bool, fr: Option<&Funcs>, tm: &mut CpuTimes) -> Result<Code, CompileError> {
    let pool = shared_pool();
    let t = Instant::now();
    let nl = native::plan_x64_native_layout(pool, m, strip, fr).map_err(CompileError::Other)?;
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    let t_emit = Instant::now();
    let mut bytes = vec![0u8; nl.total_bytes as usize];
    let descs = vec![Some(0); m.tlvs.len()];
    native::emit_x64_native_bytes(pool, m, fr, &nl, &[0; N_LAYOUT], &[], &descs, &mut bytes)?;
    tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;

    let ops = m.ops();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let mut refs = Vec::new();
    for &fid in &nl.order {
        let i = fid as usize;
        if let Some(Some(nf)) = m.native_fns.get(i) {
            for &r in &nf.relocs {
                refs.extend(native_ref(r, nl.fn_byte_off[i] as u64)?);
            }
        } else if let Some((s, e)) = stencil_op_range(ffo, ops, m.n_ops, fr, i) {
            refs.extend((s..e).filter_map(|idx| stencil_ref(ops[idx], false, true, nl.op_byte_off[idx] as u64)));
        }
    }
    let (fns, lsda) = native::x64_eh_tables(m, &nl, fr, |_| {}).map_err(CompileError::Other)?;
    let eh = fns.into_iter().map(|f| (f.off, f.len, f.cfi, f.lsda_off)).collect();
    Ok(Code { bytes, func_off: nl.fn_byte_off, refs, eh, lsda })
}

fn prologue_cfi(is_x86: bool, prologue: Op) -> Vec<u8> {
    if is_x86 { x86_cfi_for_prologue(prologue) } else { aarch64_cfi_for_prologue(prologue) }.to_vec()
}

pub(super) fn compile_elf_staticlib_inner(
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

    let mut code = if !m.has_native_fns() && m.func_order.is_empty() {
        stencil_code(m, is_x86, cfg.dead_strip, fr, &mut tm)?
    } else if is_x86 {
        native_code_x64(m, cfg.dead_strip, fr, &mut tm)?
    } else {
        native_code_arm64(m, cfg.dead_strip, fr, &mut tm)?
    };
    let mut code_buf = std::mem::take(&mut code.bytes);
    let lsda = std::mem::take(&mut code.lsda);

    let (live_data_relocs, live_tdata_relocs) = collect_live_relocs(m, fr);
    let has_tdata = !m.tdata.is_empty() || m.tlvs.iter().any(|t| !t.zero);
    let has_tbss = m.tbss_len > 0 || m.tlvs.iter().any(|t| t.zero);
    let tdata_size = if has_tdata { align16(m.tdata.len() as u32) as u64 } else { 0 };
    let tbss_size = if has_tbss { align16(m.tbss_len) as u64 } else { 0 };
    let has_rela_tdata = has_tdata && !live_tdata_relocs.is_empty();

    // Unwind tables (`.gcc_except_table` + `.eh_frame` + `.rela.eh_frame`).
    let has_pers = m.personality.is_some();
    let has_lsda = !lsda.is_empty();
    let has_eh = !code.eh.is_empty();

    // Sections in ET_REL:
    // [0] NULL, [1] .text, [2] .rodata, [3] .data, [.init_array] (the end of the data), [.tdata], [.tbss],
    // [.gcc_except_table], [.eh_frame], .rela.text, .rela.data, [.rela.init_array], [.rela.tdata], [.rela.eh_frame],
    // .symtab, .strtab, .shstrtab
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
    let sh_init = alloc_sh(m.init_array.is_some());
    let sh_tdata = alloc_sh(has_tdata);
    let sh_tbss = alloc_sh(has_tbss);
    let sh_gcc_except = alloc_sh(has_lsda);
    let sh_eh_frame = alloc_sh(has_eh);
    let sh_rela_text = alloc_sh(true).unwrap();
    let sh_rela_data = alloc_sh(true).unwrap();
    let sh_rela_init = alloc_sh(m.init_array.is_some());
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
        if let Some(value) = code.func_byte(*f)
            && !name.is_empty()
            && !name.contains('\0')
        {
            let noff = add_str(name);
            exported_names.push(name.clone());
            syms.push(ElfSym { name: noff, info: (1 << 4) | 2, shndx: SH_TEXT, value, size: 0 });
        }
    }
    for (name, off) in &m.data_exports {
        if !name.is_empty() && !name.contains('\0') && (*off as usize) <= m.data.len() {
            let noff = add_str(name);
            exported_names.push(name.clone());
            syms.push(ElfSym { name: noff, info: (1 << 4) | 1, shndx: SH_DATA, value: *off as u64, size: 0 });
        }
    }

    let mut imp_to_sym: FxMap<u32, u32> = FxMap::default();
    let mut get_imp_sym = |imp_idx: u32, syms: &mut Vec<ElfSym>| -> u32 {
        *imp_to_sym.entry(imp_idx).or_insert_with(|| {
            let idx = syms.len() as u32;
            let raw = m.imports.get(imp_idx as usize).map(String::as_str).unwrap_or("abort");
            let noff = add_str(raw);
            let bind = if m.weak_imports.iter().any(|n| n == raw) { STB_WEAK } else { STB_GLOBAL };
            syms.push(ElfSym { name: noff, info: bind << 4, shndx: 0, value: 0, size: 0 });
            idx
        })
    };

    // Collect `.rela.text`, `.rela.data`, and `.rela.tdata` (`(offset, sym_idx, rtype, addend)`).
    let mut rela_text: Vec<(u64, u32, u32, i64)> = Vec::with_capacity(2 * code.refs.len());
    for &(at, r) in &code.refs {
        let (sym, add) = match r {
            Ref::Got(import) => (get_imp_sym(import, &mut syms), 0),
            Ref::Func(f) => (SYM_TEXT, code.target(m, f)?),
            Ref::Data(o) => (SYM_DATA, o as i64),
            Ref::Rodata(o) => (SYM_RODATA, o as i64),
            Ref::Tls(t) => match sym_tlvs.get(t as usize) {
                Some(&sym) => (sym, 0),
                None => return Err(CompileError::Other(format!("thread-local {t} does not exist"))),
            },
        };
        let o = at as usize;
        if is_x86 {
            code_buf[o..o + 4].fill(0);
            let rtype = match r {
                Ref::Got(_) => 9,  // R_X86_64_GOTPCREL
                Ref::Tls(_) => 34, // R_X86_64_GOTPC32_TLSDESC
                _ => 2,            // R_X86_64_PC32
            };
            rela_text.push((at, sym, rtype, add - 4));
            if let Ref::Tls(_) = r {
                rela_text.push((at + 4, sym, 35, 0)); // R_X86_64_TLSDESC_CALL
            }
        } else if let Ref::Tls(_) = r {
            clear_arm64_tlsdesc_seq(&mut code_buf, o);
            // R_AARCH64_TLSDESC_{ADR_PAGE21, LD64_LO12, ADD_LO12, CALL}
            rela_text.extend([562, 563, 564, 569].iter().zip(0..).map(|(&ty, k)| (at + 4 * k, sym, ty, 0)));
        } else {
            clear_arm64_adrp_pair(&mut code_buf, o);
            // R_AARCH64_{ADR_GOT_PAGE, LD64_GOT_LO12_NC} or R_AARCH64_{ADR_PREL_PG_HI21, ADD_ABS_LO12_NC}
            let (hi, lo) = if let Ref::Got(_) = r { (311, 312) } else { (275, 277) };
            rela_text.extend([(at, sym, hi, add), (at + 4, sym, lo, add)]);
        }
    }

    let abs64_type: u32 = if is_x86 { 1 } else { 257 }; // R_X86_64_64 | R_AARCH64_ABS64
    let collect_elf_ptr_relocs = |relocs: &[Reloc]| -> Result<Vec<(u64, u32, u32, i64)>, CompileError> {
        let mut out = Vec::with_capacity(relocs.len());
        for r in relocs {
            let (s, add) = match r.target {
                RelocTarget::Func(f) => (SYM_TEXT, code.target(m, f.0)? + r.addend as i64),
                RelocTarget::Rodata(o) => (SYM_RODATA, o as i64 + r.addend as i64),
                RelocTarget::Data(o) => (SYM_DATA, o as i64 + r.addend as i64),
            };
            out.push((r.at as u64, s, abs64_type, add));
        }
        Ok(out)
    };
    let data_len = m.init_array.map_or(m.data.len() as u64, u64::from);
    let (mut rela_init, rela_data): (Vec<_>, Vec<_>) =
        collect_elf_ptr_relocs(&live_data_relocs)?.into_iter().partition(|r| r.0 >= data_len);
    rela_init.iter_mut().for_each(|r| r.0 -= data_len);
    let rela_tdata = if has_rela_tdata { collect_elf_ptr_relocs(&live_tdata_relocs)? } else { Vec::new() };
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
        let mut fde_offs = Vec::with_capacity(code.eh.len());
        let mut eh_size = cie_bytes.len();
        for &(_, _, ref cfi, lsda_off) in &code.eh {
            fde_offs.push(eh_size as u32);
            eh_size += fde_byte_len(cfi, has_pers && lsda_off != u32::MAX);
        }
        eh_frame_buf.resize(eh_size, 0);
        eh_frame_buf[..cie_bytes.len()].copy_from_slice(&cie_bytes);
        if let Some((pers_fid, _)) = m.personality {
            rela_eh.push((pers_field_off as u64, SYM_TEXT, prel32_type, code.target(m, pers_fid.0)?));
        }
        for (idx, &(fn_off, fn_len, ref cfi, lsda_off)) in code.eh.iter().enumerate() {
            let fde_off = fde_offs[idx] as usize;
            let has_fn_lsda = has_pers && lsda_off != u32::MAX;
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
    let [n_init, n_rela_init] = match sh_init {
        Some(_) => [".init_array", ".rela.init_array"].map(&mut add_sh),
        None => [0; 2],
    };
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
    let rela_init_off = rela_data_off + rela_data.len() as u64 * 24;
    let rela_tdata_off = rela_init_off + rela_init.len() as u64 * 24;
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
        (rela_init_off, &rela_init),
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
    write_sh(&mut obj, SH_DATA, n_data, 1, 3, data_off, data_len, 0, 0, 16, 0);
    if let Some(idx) = sh_init {
        // (14: SHT_INIT_ARRAY)
        write_sh(&mut obj, idx, n_init, 14, 3, data_off + data_len, m.data.len() as u64 - data_len, 0, 0, 8, 8);
    }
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
    if let (Some(idx), Some(init)) = (sh_rela_init, sh_init) {
        write_sh(&mut obj, idx, n_rela_init, 4, 0x40, rela_init_off, rela_init.len() as u64 * 24, sh_symtab as u32, init as u32, 8, 24);
    }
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
    tm.text_bytes = code_buf.len();
    write_or_return(pool, out_path, ar, &mut tm, t_all)
}

