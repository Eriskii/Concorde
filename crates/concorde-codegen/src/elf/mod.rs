//! Direct zero-`ld` ELF64 executable writer (`EM_AARCH64`, extensible to `EM_X86_64`), sibling to `macho.rs`.
//!
//! Emits spec-compliant ELF64 PIE (`ET_DYN` for Linux `-gnu` / `-musl`) and static (`ET_EXEC` for `aarch64-unknown-none`)
//! executables straight from `ModuleBuf` with:
//! - Segments: `PT_PHDR`, `PT_INTERP` (dynamic), `PT_LOAD` (`PF_R`, `PF_R|PF_X`, `PF_R|PF_W`), `PT_DYNAMIC` (dynamic),
//!   `PT_TLS` (when TLS is present), `PT_GNU_EH_FRAME` (DWARF `.eh_frame_hdr` + `.eh_frame` + `.gcc_except_table`),
//!   and `PT_GNU_STACK` (`PF_R|PF_W`).
//! - Built-in AArch64 `_start` CRT entry stub calling `__libc_start_main` through `.got` (zero external `crt1.o` or
//!   Linux sysroot needed on macOS).
//! - Automatic lowering of `OP_TLSADDR` (`flags=0`, `a=tlv_idx`) to Linux ARM64 Local-Exec Variant-I TLS (`flags=1/2`,
//!   `mrs x0, tpidr_el0` + `max(16, tls_align) + tlv_off`), restored cleanly on return.

use std::path::Path;

use concorde_cpu::{FxMap, FxSet};
use concorde_gpu::MetalContext;

use crate::cpu::{CompileError, CpuTimes};
use crate::ir::{ModuleBuf, Op, Reloc, RelocTarget};
use crate::opcodes::*;
use crate::strip::{Funcs, tlv_ranges};

// ELF64 constants.
pub(super) const ELFCLASS64: u8 = 2;
pub(super) const ELFDATA2LSB: u8 = 1;
pub(super) const EV_CURRENT: u8 = 1;

pub(super) const ET_EXEC: u16 = 2;
pub(super) const ET_DYN: u16 = 3;

pub(super) const EM_X86_64: u16 = 62;
pub(super) const EM_AARCH64: u16 = 183;

pub(super) const PT_LOAD: u32 = 1;
pub(super) const PT_DYNAMIC: u32 = 2;
pub(super) const PT_INTERP: u32 = 3;
pub(super) const PT_PHDR: u32 = 6;
pub(super) const PT_TLS: u32 = 7;
pub(super) const PT_GNU_EH_FRAME: u32 = 0x6474_E550;
pub(super) const PT_GNU_STACK: u32 = 0x6474_E551;

pub(super) const PF_X: u32 = 1;
pub(super) const PF_W: u32 = 2;
pub(super) const PF_R: u32 = 4;

pub(super) const SHT_NULL: u32 = 0;
pub(super) const SHT_PROGBITS: u32 = 1;
pub(super) const SHT_SYMTAB: u32 = 2;
pub(super) const SHT_STRTAB: u32 = 3;
pub(super) const SHT_RELA: u32 = 4;
pub(super) const SHT_DYNAMIC: u32 = 6;
pub(super) const SHT_NOBITS: u32 = 8;
pub(super) const SHT_DYNSYM: u32 = 11;
pub(super) const SHT_GNU_HASH: u32 = 0x6FFF_FFF6;

pub(super) const SHF_WRITE: u64 = 1;
pub(super) const SHF_ALLOC: u64 = 2;
pub(super) const SHF_EXECINSTR: u64 = 4;
pub(super) const SHF_TLS: u64 = 0x400;

pub(super) const DT_NULL: u64 = 0;
pub(super) const DT_NEEDED: u64 = 1;
pub(super) const DT_STRTAB: u64 = 5;
pub(super) const DT_SYMTAB: u64 = 6;
pub(super) const DT_RELA: u64 = 7;
pub(super) const DT_RELASZ: u64 = 8;
pub(super) const DT_RELAENT: u64 = 9;
pub(super) const DT_STRSZ: u64 = 10;
pub(super) const DT_SYMENT: u64 = 11;
pub(super) const DT_SONAME: u64 = 14;
pub(super) const DT_INIT_ARRAY: u64 = 25;
pub(super) const DT_INIT_ARRAYSZ: u64 = 27;
pub(super) const DT_FINI_ARRAY: u64 = 26;
pub(super) const DT_FINI_ARRAYSZ: u64 = 28;
pub(super) const DT_GNU_HASH: u64 = 0x6FFF_FEF5;
pub(super) const DT_RELACOUNT: u64 = 0x6FFF_FFF9;
pub(super) const DT_FLAGS_1: u64 = 0x6FFF_FFFB;
pub(super) const DF_1_PIE: u64 = 0x0800_0000;

pub(super) const R_AARCH64_GLOB_DAT: u64 = 1025;
pub(super) const R_AARCH64_RELATIVE: u64 = 1027;
pub(super) const R_AARCH64_TLSDESC: u64 = 1031;
pub(super) const R_X86_64_GLOB_DAT: u64 = 6;
pub(super) const R_X86_64_RELATIVE: u64 = 8;
pub(super) const R_X86_64_TLSDESC: u64 = 36;

pub(super) const STB_LOCAL: u8 = 0;
pub(super) const STB_GLOBAL: u8 = 1;
pub(super) const STB_WEAK: u8 = 2;
pub(super) const STT_NOTYPE: u8 = 0;
pub(super) const STT_OBJECT: u8 = 1;
pub(super) const STT_FUNC: u8 = 2;

pub(super) const EHDR_SIZE: u64 = 64;
pub(super) const PHDR_SIZE: u64 = 56;
pub(super) const SHDR_SIZE: u64 = 64;
pub(super) const SYM_SIZE: u64 = 24;
pub(super) const RELA_SIZE: u64 = 24;
pub(super) const DYN_SIZE: u64 = 16;

/// Size of the built-in `_start` CRT stub at the beginning of `.text` for dynamic Linux executables.
pub(super) const CRT_STUB_BYTES: u64 = 64;
/// Size of the built-in self-relocating `_start` trampoline for zero-`PT_INTERP` static-PIE (`ET_DYN`).
pub(super) const STATIC_PIE_STUB_BYTES: u64 = 80;
/// Size of the built-in local `_Unwind_*` stub table appended to `.text` for `LinuxMusl` when needed.
pub(super) const MUSL_UNWIND_STUB_BYTES: u64 = 32;
/// Variant-I AArch64 TCB size (`max(16, tls_align)` with 16-byte aligned TLS).
pub(super) const TLS_ALIGN: u32 = 16;
pub(super) const TLS_TCB_SIZE: u32 = 16;

/// Target ISA for the ELF64 image header and relocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElfArch {
    Aarch64,
    X86_64,
}

impl ElfArch {
    /// The file header's `e_machine`.
    pub const fn machine(self) -> u16 {
        match self {
            ElfArch::Aarch64 => EM_AARCH64,
            ElfArch::X86_64 => EM_X86_64,
        }
    }

    pub(super) const fn rel_glob_dat(self) -> u64 {
        match self {
            ElfArch::Aarch64 => R_AARCH64_GLOB_DAT,
            ElfArch::X86_64 => R_X86_64_GLOB_DAT,
        }
    }

    pub(super) const fn rel_relative(self) -> u64 {
        match self {
            ElfArch::Aarch64 => R_AARCH64_RELATIVE,
            ElfArch::X86_64 => R_X86_64_RELATIVE,
        }
    }

    pub(super) const fn rel_tlsdesc(self) -> u64 {
        match self {
            ElfArch::Aarch64 => R_AARCH64_TLSDESC,
            ElfArch::X86_64 => R_X86_64_TLSDESC,
        }
    }
}

/// Target ELF artifact flavor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElfKind {
    /// Dynamic PIE (`ET_DYN`), `/lib/ld-linux-aarch64.so.1`, `DT_NEEDED: libc.so.6, libm.so.6, libgcc_s.so.1`.
    LinuxGnu,
    /// Dynamic PIE (`ET_DYN`), `/lib/ld-musl-aarch64.so.1`, `DT_NEEDED: libc.so`.
    LinuxMusl,
    /// Static bare-metal executable (`ET_EXEC`), no `PT_INTERP` / `PT_DYNAMIC`, `e_entry` directly at `entry_func`.
    BareMetal,
    /// Shared library (`ET_DYN` `.so`), `e_entry = 0`, no `PT_INTERP`, `DT_SONAME`, `.dynsym` + `.gnu.hash` exports.
    SharedLib,
    /// Android Bionic dynamic PIE (`ET_DYN`), `/system/bin/linker64`, `DT_NEEDED: libc.so, libm.so, libdl.so`.
    Android,
    /// Android Bionic shared library (`ET_DYN` `.so`), `e_entry = 0`, no `PT_INTERP`, `DT_SONAME`, `DT_NEEDED: libc.so, libm.so, libdl.so`.
    AndroidSharedLib,
}

impl ElfKind {
    pub(super) const fn is_dynamic(self) -> bool {
        !matches!(self, ElfKind::BareMetal)
    }

    pub(super) const fn is_shared(self) -> bool {
        matches!(self, ElfKind::SharedLib | ElfKind::AndroidSharedLib)
    }

    pub(super) const fn interp(self, arch: ElfArch) -> Option<&'static [u8]> {
        match (self, arch) {
            (ElfKind::LinuxGnu, ElfArch::Aarch64) => Some(b"/lib/ld-linux-aarch64.so.1\0"),
            (ElfKind::LinuxMusl, ElfArch::Aarch64) => Some(b"/lib/ld-musl-aarch64.so.1\0"),
            (ElfKind::LinuxGnu, ElfArch::X86_64) => Some(b"/lib64/ld-linux-x86-64.so.2\0"),
            (ElfKind::LinuxMusl, ElfArch::X86_64) => Some(b"/lib/ld-musl-x86_64.so.1\0"),
            (ElfKind::Android, _) => Some(b"/system/bin/linker64\0"),
            (ElfKind::BareMetal | ElfKind::SharedLib | ElfKind::AndroidSharedLib, _) => None,
        }
    }

    pub(super) const fn default_needed(self) -> &'static [&'static str] {
        match self {
            ElfKind::LinuxGnu => &["libc.so.6", "libm.so.6", "libgcc_s.so.1"],
            ElfKind::LinuxMusl => &["libc.so"],
            ElfKind::Android | ElfKind::AndroidSharedLib => &["libc.so", "libm.so", "libdl.so"],
            ElfKind::BareMetal | ElfKind::SharedLib => &[],
        }
    }
}

/// Configuration for direct ELF64 emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElfConfig {
    pub arch: ElfArch,
    pub kind: ElfKind,
    /// Omit `.symtab`/`.strtab` when `true` (default `false`: keeps full local/global function symbols).
    pub strip_syms: bool,
    /// Omit `.eh_frame`/`.eh_frame_hdr`/`PT_GNU_EH_FRAME` when whole-program `panic=abort` (`m.personality.is_none()`);
    /// also automatically honored when `strip_syms` is set and `m.personality.is_none()` (default `false`: keeps DWARF
    /// unwind tables intact for `RUST_BACKTRACE=1`).
    pub strip_unwind: bool,
    /// Dead-strip unreachable functions, data items, and TLVs (default `true`).
    pub dead_strip: bool,
    /// Base virtual address for `BareMetal` (`ET_EXEC`); ignored for dynamic PIE (`ET_DYN`), which uses `0`.
    pub base_vaddr: u64,
    /// For glibc, whose `libc.so.6` leaves a few functions to each program (`stubs::DSO_CALLS`); also in a `SharedLib`.
    pub glibc: bool,
    /// Emit a zero-`PT_INTERP` static-PIE `ET_DYN` when `true` and zero dynamic imports remain (`+crt-static`).
    pub static_pie: bool,
}

impl ElfConfig {
    pub(super) const fn new(arch: ElfArch, kind: ElfKind, base_vaddr: u64) -> Self {
        let glibc = matches!(kind, ElfKind::LinuxGnu | ElfKind::SharedLib);
        Self { arch, kind, strip_syms: false, strip_unwind: false, dead_strip: true, base_vaddr, glibc, static_pie: false }
    }

    pub const AARCH64_LINUX_GNU: Self = Self::new(ElfArch::Aarch64, ElfKind::LinuxGnu, 0);
    pub const AARCH64_LINUX_MUSL: Self = Self::new(ElfArch::Aarch64, ElfKind::LinuxMusl, 0);
    pub const AARCH64_LINUX_ANDROID: Self = Self::new(ElfArch::Aarch64, ElfKind::Android, 0);
    pub const AARCH64_NONE: Self = Self::new(ElfArch::Aarch64, ElfKind::BareMetal, 0x4000_0000);
    pub const X86_64_LINUX_GNU: Self = Self::new(ElfArch::X86_64, ElfKind::LinuxGnu, 0);
    pub const X86_64_LINUX_MUSL: Self = Self::new(ElfArch::X86_64, ElfKind::LinuxMusl, 0);
    pub const AARCH64_LINUX_CDYLIB: Self = Self::new(ElfArch::Aarch64, ElfKind::SharedLib, 0);
    pub const AARCH64_LINUX_ANDROID_CDYLIB: Self = Self::new(ElfArch::Aarch64, ElfKind::AndroidSharedLib, 0);
    pub const X86_64_LINUX_CDYLIB: Self = Self::new(ElfArch::X86_64, ElfKind::SharedLib, 0);
}

fn align_up(v: u64, a: u64) -> u64 {
    debug_assert!(a.is_power_of_two());
    (v + a - 1) & !(a - 1)
}

fn align16(v: u32) -> u32 {
    (v + 15) & !15
}

pub(super) fn gnu_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 5381;
    for &b in name {
        h = h.wrapping_mul(33).wrapping_add(b as u32);
    }
    h
}

/// RAII guard restoring `OP_TLSADDR` ops rewritten for ELF TLS (Local-Exec or `.so` TLSDESC) back to their original `ModuleBuf` form.
/// Optimized functions are left alone: `concorde-opt` emits the form the output needs (`OptConfig::elf_lib`).
pub(super) struct TlsRestoreGuard<'a> {
    pub(super) m: &'a mut ModuleBuf,
    saved: Vec<(usize, Op)>,
    pub(super) tpoffs: Vec<u32>,
    pub(super) tlsdesc_slot_of: Vec<Option<usize>>,
}

impl<'a> TlsRestoreGuard<'a> {
    pub(super) fn lower_local_exec(m: &'a mut ModuleBuf, arch: ElfArch, tdata_size: u32, tbss_size: u32) -> Self {
        let tls_total = align16(tdata_size + tbss_size);
        let mut tpoffs = Vec::with_capacity(m.tlvs.len());
        for t in &m.tlvs {
            let off = if t.zero { tdata_size + t.off } else { t.off };
            match arch {
                // Variant I (AArch64): `tpidr_el0 + max(16, align) + off`
                ElfArch::Aarch64 => tpoffs.push(TLS_TCB_SIZE.saturating_add(off)),
                // Variant II (x86_64): `%fs:0 - (align16(tls_total) - off)`
                ElfArch::X86_64 => tpoffs.push(tls_total.saturating_sub(off)),
            }
        }
        let mut saved = Vec::new();
        let n = m.n_ops;
        let ops = &mut m.ops.as_mut_slice()[..n];
        for (i, op) in ops.iter_mut().enumerate() {
            if op.code == OP_TLSADDR && (op.flags & 7) == 0 {
                if let Some(&tp) = tpoffs.get(op.a as usize) {
                    saved.push((i, *op));
                    let sub: u16 = if arch == ElfArch::X86_64 || tp < (1 << 24) { 1 } else { 2 };
                    op.flags = (op.flags & !7) | sub;
                    op.a = tp;
                }
            }
        }
        TlsRestoreGuard { m, saved, tpoffs, tlsdesc_slot_of: Vec::new() }
    }

    /// Lower Darwin `OP_TLSADDR` (`flags&7==0`, `a=tlv_idx`) to ELF `.so` TLSDESC (`flags&7==3`, `a=got_slot`),
    /// allocating one 16-byte (2-slot) `.got` descriptor per live TLV starting at `first_got_slot`.
    /// Returns `(guard, descriptors)` where each descriptor is `(got_slot, offset_in_module_tls_block)`.
    pub(super) fn lower_tlsdesc(
        m: &'a mut ModuleBuf,
        owned_funcs: Option<&Funcs>,
        dead_strip: bool,
        tdata_size: u32,
        first_got_slot: usize,
    ) -> (Self, Vec<(usize, u32)>) {
        let n = m.n_ops;
        let n_tlvs = m.tlvs.len();
        let mut live = vec![false; n_tlvs];
        {
            let fs = if dead_strip { owned_funcs.or(m.strip_plan.as_deref()) } else { None };
            let ops = &m.ops.as_slice()[..n];
            if let Some(f) = fs
                && f.tlv_live.len() == n_tlvs
            {
                live.copy_from_slice(&f.tlv_live);
                let pre = f.starts.first().map_or(n, |&s| (s as usize).min(n));
                for op in &ops[..pre] {
                    if op.code == OP_TLSADDR && (op.flags & 7) == 0 && (op.a as usize) < n_tlvs {
                        live[op.a as usize] = true;
                    }
                }
            } else {
                for op in ops {
                    if op.code == OP_TLSADDR && (op.flags & 7) == 0 && (op.a as usize) < n_tlvs {
                        live[op.a as usize] = true;
                    }
                }
                for nf in m.native_fns.iter().flatten() {
                    for &r in &nf.relocs {
                        let tlv = match r {
                            crate::ir::NativeReloc::TlsAddr { tlv, .. }
                            | crate::ir::NativeReloc::Arm64TlsLocalExec { tlv, .. }
                            | crate::ir::NativeReloc::Arm64TlsDescGot { tlv, .. }
                            | crate::ir::NativeReloc::X64TlsLocalExec { tlv, .. }
                            | crate::ir::NativeReloc::X64TlsDescGot { tlv, .. } => Some(tlv as usize),
                            _ => None,
                        };
                        if let Some(ti) = tlv
                            && ti < n_tlvs
                        {
                            live[ti] = true;
                        }
                    }
                }
            }
        }

        let mut slot_of: Vec<Option<usize>> = vec![None; n_tlvs];
        let mut descs: Vec<(usize, u32)> = Vec::new();
        let mut next_slot = first_got_slot;
        for (i, t) in m.tlvs.iter().enumerate() {
            if !live[i] {
                continue;
            }
            let off = if t.zero { tdata_size + t.off } else { t.off };
            slot_of[i] = Some(next_slot);
            descs.push((next_slot, off));
            next_slot += 2;
        }

        let mut saved = Vec::new();
        if !descs.is_empty() {
            let ops = &mut m.ops.as_mut_slice()[..n];
            for (i, op) in ops.iter_mut().enumerate() {
                if op.code == OP_TLSADDR && (op.flags & 7) == 0 {
                    if let Some(&Some(slot)) = slot_of.get(op.a as usize) {
                        saved.push((i, *op));
                        op.flags = (op.flags & !7) | 3;
                        op.a = slot as u32;
                    }
                }
            }
        }
        (TlsRestoreGuard { m, saved, tpoffs: Vec::new(), tlsdesc_slot_of: slot_of }, descs)
    }
}

impl Drop for TlsRestoreGuard<'_> {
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

/// Compile `m` into an ELF64 executable file at `path` (mode 0755) on the CPU twin.
pub fn compile(m: &mut ModuleBuf, cfg: ElfConfig, path: &str) -> Result<CpuTimes, String> {
    compile_gpu(m, cfg, path, None)
}

/// Compile `m` into an ELF64 executable file at `path` (using Metal GPU when `gpu` is `Some` and `cfg.arch == X86_64`).
pub fn compile_gpu(
    m: &mut ModuleBuf,
    cfg: ElfConfig,
    path: &str,
    gpu: Option<&mut MetalContext>,
) -> Result<CpuTimes, String> {
    match compile_collect_gpu(m, cfg, path, gpu) {
        Ok(tm) if !tm.dead_rejects.is_empty() => {
            let _ = std::fs::remove_file(path);
            Err(CompileError::Ops(tm.dead_rejects).message(m))
        }
        r => r.map_err(|e| e.message(m)),
    }
}

/// Same as [`compile`], returning [`CompileError::Ops`] with every rejected op so the driver can stub & retry.
pub fn compile_collect(m: &mut ModuleBuf, cfg: ElfConfig, path: &str) -> Result<CpuTimes, CompileError> {
    compile_collect_gpu(m, cfg, path, None)
}

/// Same as [`compile_collect`], accelerating `x86_64` emission on the Metal GPU when `gpu` is `Some`.
pub fn compile_collect_gpu(
    m: &mut ModuleBuf,
    cfg: ElfConfig,
    path: &str,
    gpu: Option<&mut MetalContext>,
) -> Result<CpuTimes, CompileError> {
    let r = compile_inner(m, cfg, Some(Path::new(path)), gpu);
    if r.is_err() {
        let _ = std::fs::remove_file(path);
    }
    r.map(|x| x.1)
}

/// Compile `m` into an in-memory ELF64 executable image (CPU twin).
pub fn compile_bytes(m: &mut ModuleBuf, cfg: ElfConfig) -> Result<(Vec<u8>, CpuTimes), String> {
    compile_bytes_gpu(m, cfg, None)
}

/// Compile `m` into an in-memory ELF64 executable image (Metal GPU when `gpu` is `Some` and `cfg.arch == X86_64`).
pub fn compile_bytes_gpu(
    m: &mut ModuleBuf,
    cfg: ElfConfig,
    gpu: Option<&mut MetalContext>,
) -> Result<(Vec<u8>, CpuTimes), String> {
    match compile_inner(m, cfg, None, gpu) {
        Ok((_, tm)) if !tm.dead_rejects.is_empty() => Err(CompileError::Ops(tm.dead_rejects).message(m)),
        Ok((bytes, tm)) => Ok((bytes.ok_or("no ELF image")?, tm)),
        Err(e) => Err(e.message(m)),
    }
}

pub(super) struct StrTab {
    bytes: Vec<u8>,
    index: FxMap<String, u32>,
}

impl StrTab {
    pub(super) fn new() -> Self {
        Self { bytes: vec![0], index: FxMap::default() }
    }

    pub(super) fn add(&mut self, s: &str) -> u32 {
        if s.is_empty() {
            return 0;
        }
        if let Some(&off) = self.index.get(s) {
            return off;
        }
        let off = self.bytes.len() as u32;
        self.bytes.extend_from_slice(s.as_bytes());
        self.bytes.push(0);
        self.index.insert(s.to_owned(), off);
        off
    }
}

#[derive(Clone, Copy)]
pub(super) struct LiveFn {
    start_op: u32,
    pub(super) end_op: u32,
    has_pads: bool,
    /// Prologue opcode (`OP_PROLOGUE`) used to select DWARF CFI rules.
    pub(super) prologue: Op,
    /// Offset of this function's LSDA inside `.gcc_except_table` (`u32::MAX` if none).
    pub(super) lsda_off: u32,
}


mod dwarf;
mod emit;
mod glibc;
mod stubs;
mod x64_split;

pub(crate) use dwarf::{
    aarch64_cfi_for_prologue, build_dwarf_cies, fde_byte_len, patch_lsda_offsets, write_eh_frame_section,
    write_eh_frame_section_cfi,
};
use emit::compile_inner;

#[derive(Clone, Copy)]
pub(super) struct Phdr {
    pub(super) p_type: u32,
    pub(super) p_flags: u32,
    pub(super) p_offset: u64,
    pub(super) p_vaddr: u64,
    p_paddr: u64,
    pub(super) p_filesz: u64,
    pub(super) p_memsz: u64,
    pub(super) p_align: u64,
}

impl Phdr {
    fn new(p_type: u32, p_flags: u32, p_offset: u64, p_vaddr: u64, p_filesz: u64, p_memsz: u64, p_align: u64) -> Self {
        Self { p_type, p_flags, p_offset, p_vaddr, p_paddr: p_vaddr, p_filesz, p_memsz, p_align }
    }

    pub(super) fn write(&self, dst: &mut [u8]) {
        dst[0..4].copy_from_slice(&self.p_type.to_le_bytes());
        dst[4..8].copy_from_slice(&self.p_flags.to_le_bytes());
        dst[8..16].copy_from_slice(&self.p_offset.to_le_bytes());
        dst[16..24].copy_from_slice(&self.p_vaddr.to_le_bytes());
        dst[24..32].copy_from_slice(&self.p_paddr.to_le_bytes());
        dst[32..40].copy_from_slice(&self.p_filesz.to_le_bytes());
        dst[40..48].copy_from_slice(&self.p_memsz.to_le_bytes());
        dst[48..56].copy_from_slice(&self.p_align.to_le_bytes());
    }
}

#[derive(Clone, Copy)]
pub(super) struct Shdr {
    sh_name: u32,
    pub(super) sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_link: u32,
    sh_info: u32,
    sh_addralign: u64,
    sh_entsize: u64,
}

impl Shdr {
    fn new(sh_type: u32, sh_flags: u64, sh_addr: u64, sh_offset: u64, sh_size: u64, sh_addralign: u64) -> Self {
        Self { sh_name: 0, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link: 0, sh_info: 0, sh_addralign, sh_entsize: 0 }
    }

    fn link_info_ent(mut self, sh_link: u32, sh_info: u32, sh_entsize: u64) -> Self {
        self.sh_link = sh_link;
        self.sh_info = sh_info;
        self.sh_entsize = sh_entsize;
        self
    }

    fn null() -> Self {
        Self::new(SHT_NULL, 0, 0, 0, 0, 0)
    }

    pub(super) fn write(&self, dst: &mut [u8]) {
        dst[0..4].copy_from_slice(&self.sh_name.to_le_bytes());
        dst[4..8].copy_from_slice(&self.sh_type.to_le_bytes());
        dst[8..16].copy_from_slice(&self.sh_flags.to_le_bytes());
        dst[16..24].copy_from_slice(&self.sh_addr.to_le_bytes());
        dst[24..32].copy_from_slice(&self.sh_offset.to_le_bytes());
        dst[32..40].copy_from_slice(&self.sh_size.to_le_bytes());
        dst[40..44].copy_from_slice(&self.sh_link.to_le_bytes());
        dst[44..48].copy_from_slice(&self.sh_info.to_le_bytes());
        dst[48..56].copy_from_slice(&self.sh_addralign.to_le_bytes());
        dst[56..64].copy_from_slice(&self.sh_entsize.to_le_bytes());
    }
}

pub(super) fn write_sym(dst: &mut [u8], name: u32, bind: u8, typ: u8, shndx: u16, value: u64, size: u64) {
    dst[0..4].copy_from_slice(&name.to_le_bytes());
    dst[4] = (bind << 4) | (typ & 0xF);
    dst[5] = 0; // STV_DEFAULT
    dst[6..8].copy_from_slice(&shndx.to_le_bytes());
    dst[8..16].copy_from_slice(&value.to_le_bytes());
    dst[16..24].copy_from_slice(&size.to_le_bytes());
}

pub(super) fn write_rela(dst: &mut [u8], offset: u64, sym: u32, rtype: u64, addend: i64) {
    dst[0..8].copy_from_slice(&offset.to_le_bytes());
    dst[8..16].copy_from_slice(&(((sym as u64) << 32) | rtype).to_le_bytes());
    dst[16..24].copy_from_slice(&addend.to_le_bytes());
}

pub(super) fn write_dyn(dst: &mut [u8], tag: u64, val: u64) {
    dst[0..8].copy_from_slice(&tag.to_le_bytes());
    dst[8..16].copy_from_slice(&val.to_le_bytes());
}

pub(crate) fn is_func_live(fr: Option<&Funcs>, fid: u32, first_op: u32) -> bool {
    fr.is_none_or(|fs| {
        if (fid as usize) < fs.of_id.len() {
            let r = fs.of_id[fid as usize];
            r == u32::MAX || fs.live[r as usize]
        } else {
            fs.holder(first_op).is_none_or(|r| fs.live[r])
        }
    })
}

pub(crate) fn collect_live_relocs(m: &ModuleBuf, funcs: Option<&Funcs>) -> (Vec<Reloc>, Vec<Reloc>) {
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
    let m_relocs = m.relocs.as_slice();
    let mut data_relocs: Vec<Reloc> = if m_relocs.len() >= 16_384 && (prune_items || !vfe_dead.is_empty()) {
        const RELOC_CHUNK: usize = 4096;
        let n_chunks = m_relocs.len().div_ceil(RELOC_CHUNK);
        let mut chunks: Vec<Vec<Reloc>> = (0..n_chunks).map(|_| Vec::new()).collect();
        let chunks_base = chunks.as_mut_ptr() as usize;
        crate::cpu::par_chunks(concorde_cpu::shared_pool(), n_chunks, 1, &|lo_c, hi_c| {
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
        let mut v = Vec::with_capacity(kept_n);
        for ch in chunks {
            v.extend(ch);
        }
        v
    } else if prune_items || !vfe_dead.is_empty() {
        let (mut item_hint, mut vfe_hint) = (0usize, 0usize);
        let mut v = Vec::with_capacity(m_relocs.len());
        for &r in m_relocs {
            if !item_dead_hint(r.at, &mut item_hint) && !vfe_pruned_hint(&r, &mut vfe_hint) {
                v.push(r);
            }
        }
        v
    } else {
        m_relocs.to_vec()
    };
    if !data_relocs.is_sorted_by_key(|r| r.at) {
        data_relocs.sort_unstable_by_key(|r| r.at);
    }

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
    let mut tdata_relocs: Vec<Reloc> = m.tdata_relocs.iter().copied().filter(|r| !tlv_dead(r.at)).collect();
    if !tdata_relocs.is_sorted_by_key(|r| r.at) {
        tdata_relocs.sort_unstable_by_key(|r| r.at);
    }
    (data_relocs, tdata_relocs)
}

#[cfg(test)]
mod tests {
    use super::stubs::*;
    use super::*;

    fn decode_adrp(word: u32, pc: u64) -> u64 {
        assert_eq!(word & 0x9F00_0000, 0x9000_0000, "not ADRP: {word:#010x}");
        let immlo = ((word >> 29) & 3) as i64;
        let immhi = ((word >> 5) & 0x7_FFFF) as i64;
        let raw = (immhi << 2) | immlo;
        let sext = (raw << 43) >> 43;
        ((pc & !0xFFF) as i64).wrapping_add(sext << 12) as u64
    }

    fn decode_add_imm12(word: u32) -> u64 {
        assert_eq!(word & 0xFFC0_0000, 0x9100_0000, "not ADD imm12: {word:#010x}");
        ((word >> 10) & 0xFFF) as u64
    }

    #[test]
    fn static_pie_trampoline_decodes_cleanly_at_aslr_load_bias() {
        let load_bias: u64 = 0x0000_5555_5555_0000;
        let stub_vaddr: u64 = 0x1_0000;
        let rela_vaddr: u64 = 0x0_0328;
        let n_rel: u64 = 0x0002_1234;
        let real_entry: u64 = 0x1_04C0;

        // AArch64: verify ADRP/ADD/MOVZ/MOVK/BR targets under ASLR `load_bias`.
        let a64 = emit_aarch64_static_pie_stub(stub_vaddr, rela_vaddr, n_rel, real_entry).unwrap();
        let x9_bias = decode_adrp(a64[0], load_bias + stub_vaddr);
        assert_eq!(x9_bias, load_bias);
        let x10_rela = decode_adrp(a64[1], load_bias + stub_vaddr + 4) + decode_add_imm12(a64[2]);
        assert_eq!(x10_rela, load_bias + rela_vaddr);
        let x11_cnt = (((a64[3] >> 5) & 0xFFFF) as u64) | ((((a64[4] >> 5) & 0xFFFF) as u64) << 16);
        assert_eq!(x11_cnt, n_rel);
        let x10_ent = decode_adrp(a64[14], load_bias + stub_vaddr + 56) + decode_add_imm12(a64[15]);
        assert_eq!(x10_ent, load_bias + real_entry);
        assert_eq!(a64[16], 0xD61F_0140); // br x10

        // x86_64: verify RIP-relative LEA/MOV/JZ/JNZ/JMP targets under ASLR `load_bias`.
        let x86 = emit_x86_64_static_pie_stub(stub_vaddr, rela_vaddr, n_rel, real_entry).unwrap();
        let rel_bias = i32::from_le_bytes(x86[3..7].try_into().unwrap()) as i64;
        assert_eq!((load_bias + stub_vaddr + 7).wrapping_add_signed(rel_bias), load_bias);
        let rel_rela = i32::from_le_bytes(x86[10..14].try_into().unwrap()) as i64;
        assert_eq!((load_bias + stub_vaddr + 14).wrapping_add_signed(rel_rela), load_bias + rela_vaddr);
        let imm_cnt = u32::from_le_bytes(x86[15..19].try_into().unwrap()) as u64;
        assert_eq!(imm_cnt, n_rel);
        assert_eq!(x86[22], 0x74); // jz done
        let done_off = 24usize + x86[23] as usize;
        assert_eq!(done_off, 47);
        assert_eq!(x86[45], 0x75); // jnz loop
        let loop_target = (47isize + (x86[46] as i8) as isize) as usize;
        assert_eq!(loop_target, 24);
        assert_eq!(x86[47], 0xE9); // jmp rel32
        let rel_ent = i32::from_le_bytes(x86[48..52].try_into().unwrap()) as i64;
        assert_eq!((load_bias + stub_vaddr + 52).wrapping_add_signed(rel_ent), load_bias + real_entry);
    }

    #[test]
    fn musl_unwind_stub_dispatch_table() {
        assert!(is_musl_unwind_stub(ElfKind::LinuxMusl, "_Unwind_Backtrace"));
        assert!(!is_musl_unwind_stub(ElfKind::LinuxGnu, "_Unwind_Backtrace"));
        assert!(!is_musl_unwind_stub(ElfKind::SharedLib, "_Unwind_Backtrace"));
        assert_eq!(musl_unwind_stub_off("_Unwind_Backtrace"), 0);
        assert_eq!(musl_unwind_stub_off("_Unwind_RaiseException"), 0);
        assert_eq!(musl_unwind_stub_off("_Unwind_DeleteException"), 8);
        assert_eq!(musl_unwind_stub_off("_Unwind_GetDataRelBase"), 8);
        assert_eq!(musl_unwind_stub_off("_Unwind_Resume"), 16);
        assert_eq!(emit_aarch64_musl_unwind_stubs()[0], 0x5280_00A0);
        assert_eq!(emit_x86_64_musl_unwind_stubs()[0..6], [0xB8, 0x05, 0x00, 0x00, 0x00, 0xC3]);
    }

    #[test]
    fn wave73_elf_arm64_and_x86_64_native_fns_icf_tls_relocs_and_eh_frame() {
        use crate::ir::{Caps, NativeCallSite, NativeFn, NativeReloc, NativeUnwind, Tlv};

        let ctx = MetalContext::host_only();
        let frameless_zero = NativeUnwind {
            frame_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };

        // Helper: find section `(sh_addr, sh_offset, sh_size)` by name in an ELF64 image.
        let find_sec = |img: &[u8], want: &str| -> Option<(u64, u64, u64)> {
            let e_shoff = u64::from_le_bytes(img[40..48].try_into().unwrap()) as usize;
            let e_shentsize = u16::from_le_bytes(img[58..60].try_into().unwrap()) as usize;
            let e_shnum = u16::from_le_bytes(img[60..62].try_into().unwrap()) as usize;
            let e_shstrndx = u16::from_le_bytes(img[62..64].try_into().unwrap()) as usize;
            let str_sh = e_shoff + e_shstrndx * e_shentsize;
            let str_off = u64::from_le_bytes(img[str_sh + 24..str_sh + 32].try_into().unwrap()) as usize;
            let str_sz = u64::from_le_bytes(img[str_sh + 32..str_sh + 40].try_into().unwrap()) as usize;
            let shstr = &img[str_off..str_off + str_sz];
            for i in 0..e_shnum {
                let sh = e_shoff + i * e_shentsize;
                let name_off = u32::from_le_bytes(img[sh..sh + 4].try_into().unwrap()) as usize;
                let end = shstr[name_off..].iter().position(|&b| b == 0).unwrap_or(0);
                if &shstr[name_off..name_off + end] == want.as_bytes() {
                    let addr = u64::from_le_bytes(img[sh + 16..sh + 24].try_into().unwrap());
                    let off = u64::from_le_bytes(img[sh + 24..sh + 32].try_into().unwrap());
                    let sz = u64::from_le_bytes(img[sh + 32..sh + 40].try_into().unwrap());
                    return Some((addr, off, sz));
                }
            }
            None
        };

        // 1. ARM64 Linux ELF (`AARCH64_LINUX_GNU`) pure-NativeFn with ICF, Local-Exec TLS, CallFunc, CallExt, Rodata, Data, EH!
        {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 0, funcs: 4, blocks: 0 }).unwrap();
            m.n_funcs = 4;
            m.entry_func = 0;
            m.personality = Some((crate::ir::FuncId(3), 0));
            m.names = vec!["main".into(), "helper_a".into(), "helper_b".into(), "rust_eh_personality".into()];
            m.imports = vec!["puts".into()];
            m.rodata = b"hello arm64 linux\0".to_vec();
            m.data = vec![0x42; 16];
            m.tdata = vec![1, 2, 3, 4, 5, 6, 7, 8];
            m.tlvs = vec![Tlv { off: 0, zero: false }];

            // f0 (main, >= 12 words -> 16B aligned!): calls helper_a, helper_b, puts, loads rodata/data, reads TLS!
            let f0 = NativeFn {
                words: vec![
                    0xA9BF_7BFD, // stp x29, x30, [sp, #-16]!
                    0x9100_03FD, // mov x29, sp
                    0x9400_0000, // [2] bl helper_a
                    0x9400_0000, // [3] bl helper_b (ICF folded onto helper_a!)
                    0x9000_0000, // [4] adrp x0, rodata
                    0x9100_0000, // [5] add x0, x0, #lo
                    0x9000_0010, // [6] adrp x16, puts@GOT
                    0xF940_0210, // [7] ldr x16, [x16, #lo]
                    0xD63F_0200, // [8] blr x16
                    0xD53B_D040, // [9] mrs x0, tpidr_el0 (Local-Exec TLS placeholder)
                    0xD503_201F, // [10] nop
                    0xD503_201F, // [11] nop
                    0xD503_201F, // [12] nop
                    0xA8C1_7BFD, // [13] ldp x29, x30, [sp], #16
                    0xD65F_03C0, // [14] ret
                ],
                bytes: Vec::new(),
                relocs: vec![
                    NativeReloc::CallFunc { word: 2, func: 1, is_tail: false },
                    NativeReloc::CallFunc { word: 3, func: 2, is_tail: false },
                    NativeReloc::RodataAddr { word: 4, off: 0 },
                    NativeReloc::CallExt { word: 6, import: 0, is_tail: false },
                    NativeReloc::Arm64TlsLocalExec { word: 9, tlv: 0 },
                ],
                unwind: NativeUnwind {
                    frame_bytes: 16,
                    saved_gpr_mask: 0,
                    saved_fpr_mask: 0,
                    has_fp_lr: true,
                    frameless: false,
                },
                call_sites: vec![NativeCallSite { call_word: 2, lpad_word: 13, is_catch: false }],
            };
            // f1 & f2: identical unpinned leaf functions -> MUST fold via Post-Opt Native ICF!
            let leaf = NativeFn {
                words: vec![0xD280_0540, 0xD65F_03C0], // mov x0, #42; ret
                bytes: Vec::new(),
                relocs: Vec::new(),
                unwind: frameless_zero,
                call_sites: Vec::new(),
            };
            let pers = NativeFn {
                words: vec![0xD280_0000, 0xD65F_03C0], // mov x0, #0; ret
                bytes: Vec::new(),
                relocs: Vec::new(),
                unwind: frameless_zero,
                call_sites: Vec::new(),
            };
            m.native_fns = vec![Some(f0), Some(leaf.clone()), Some(leaf), Some(pers)];

            let (img, tm) = compile_bytes(&mut m, ElfConfig::AARCH64_LINUX_GNU).expect("ARM64 Linux NativeFn ELF");
            assert_eq!(u16::from_le_bytes(img[18..20].try_into().unwrap()), EM_AARCH64);
            // 4 input funcs, f1 & f2 folded by ICF -> 3 kept functions!
            assert_eq!(tm.kept_funcs, 3, "identical ARM64 ELF NativeFns must fold via ICF");
            let (text_va, text_off, _) = find_sec(&img, ".text").expect(".text");
            let (ro_va, _, _) = find_sec(&img, ".rodata").expect(".rodata");
            let (got_va, _, _) = find_sec(&img, ".got").expect(".got");
            assert!(find_sec(&img, ".eh_frame").is_some());
            assert!(find_sec(&img, ".eh_frame_hdr").is_some());
            assert!(find_sec(&img, ".gcc_except_table").is_some());

            // Verify f0 starts at `text_off + CRT_STUB_BYTES` (16B aligned) and verify patched instructions!
            let code_off = (text_off + CRT_STUB_BYTES) as usize;
            let code_va = text_va + CRT_STUB_BYTES;
            let w = |i: usize| u32::from_le_bytes(img[code_off + 4 * i..code_off + 4 * i + 4].try_into().unwrap());
            // [2] & [3] both call the SAME folded helper (reloc diff differs by exactly -1 word)!
            let b2 = ((w(2) & 0x03FF_FFFF) as i32) << 6 >> 6;
            let b3 = ((w(3) & 0x03FF_FFFF) as i32) << 6 >> 6;
            assert_eq!(b2, b3 + 1, "ICF-folded helper_a & helper_b must target the exact same PC");
            // [4..5] ADRP + ADD targets `.rodata`!
            assert_eq!(decode_adrp(w(4), code_va + 16) + decode_add_imm12(w(5)), ro_va);
            // [6..7] ADRP + LDR64 targets `.got[0]` (`puts`)!
            let got_page = decode_adrp(w(6), code_va + 24);
            let got_lo = (((w(7) >> 10) & 0xFFF) as u64) << 3;
            assert_eq!(got_page + got_lo, got_va);
            // [9..12] Local-Exec Variant-I TLS (`tp = TLS_TCB_SIZE + 0 = 16`): `mrs x0, tpidr_el0; nop; add x0, x0, #16; nop`!
            assert_eq!(w(9), 0xD53B_D040);
            assert_eq!(w(10), 0xD503_201F);
            assert_eq!(w(11), 0x9100_0000 | (16 << 10));
            assert_eq!(w(12), 0xD503_201F);
        }

        // 2. x86_64 Linux ELF (`X86_64_LINUX_GNU`) byte-coded NativeFn with ICF, Local-Exec TLS, rel32 calls, GOT, EH!
        {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 0, funcs: 4, blocks: 0 }).unwrap();
            m.n_funcs = 4;
            m.entry_func = 0;
            m.personality = Some((crate::ir::FuncId(3), 0));
            m.names = vec!["main".into(), "helper_a".into(), "helper_b".into(), "rust_eh_personality".into()];
            m.imports = vec!["puts".into()];
            m.rodata = b"hello x64 linux\0".to_vec();
            m.data = vec![0x99; 16];
            m.tdata = vec![1, 2, 3, 4, 5, 6, 7, 8];
            m.tlvs = vec![Tlv { off: 0, zero: false }];

            // f0 (main, >= 16 bytes): push rbp; mov rbp, rsp; call helper_a; call helper_b; lea rdi,[rip+ro]; call [rip+got];
            //                         mov rax, fs:0; lea rax, [rax - tpoff]; pop rbp; ret
            let f0_bytes: Vec<u8> = vec![
                0x55, // [0] push rbp
                0x48, 0x89, 0xE5, // [1..4] mov rbp, rsp
                0xE8, 0, 0, 0, 0, // [4..9] call helper_a (disp32 at 5)
                0xE8, 0, 0, 0, 0, // [9..14] call helper_b (disp32 at 10)
                0x48, 0x8D, 0x3D, 0, 0, 0, 0, // [14..21] lea rdi, [rip+rodata] (disp32 at 17)
                0xFF, 0x15, 0, 0, 0, 0, // [21..27] call [rip+puts@GOT] (disp32 at 23)
                0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0, // [27..36] mov rax, fs:0
                0x48, 0x8D, 0x80, 0, 0, 0, 0, // [36..43] lea rax, [rax + disp32] (tpoff at 39)
                0x5D, // [43] pop rbp
                0xC3, // [44] ret
            ];
            let f0 = NativeFn {
                words: Vec::new(),
                bytes: f0_bytes,
                relocs: vec![
                    NativeReloc::X64Rel32Func { off: 5, func: 1, is_tail: false },
                    NativeReloc::X64Rel32Func { off: 10, func: 2, is_tail: false },
                    NativeReloc::X64Rel32Rodata { off: 17, ro_off: 0 },
                    NativeReloc::X64GotRel32Ext { off: 23, import: 0, is_tail: false },
                    NativeReloc::X64TlsLocalExec { off: 39, tlv: 0 },
                ],
                unwind: NativeUnwind {
                    frame_bytes: 0,
                    saved_gpr_mask: 0,
                    saved_fpr_mask: 0,
                    has_fp_lr: true,
                    frameless: false,
                },
                call_sites: vec![NativeCallSite { call_word: 8, lpad_word: 43, is_catch: false }],
            };
            let leaf = NativeFn {
                words: Vec::new(),
                bytes: vec![0xB8, 42, 0, 0, 0, 0xC3], // mov eax, 42; ret
                relocs: Vec::new(),
                unwind: frameless_zero,
                call_sites: Vec::new(),
            };
            let pers = NativeFn {
                words: Vec::new(),
                bytes: vec![0x31, 0xC0, 0xC3], // xor eax, eax; ret
                relocs: Vec::new(),
                unwind: frameless_zero,
                call_sites: Vec::new(),
            };
            m.native_fns = vec![Some(f0), Some(leaf.clone()), Some(leaf), Some(pers)];

            let (img, tm) = compile_bytes(&mut m, ElfConfig::X86_64_LINUX_GNU).expect("x86_64 Linux NativeFn ELF");
            assert_eq!(u16::from_le_bytes(img[18..20].try_into().unwrap()), EM_X86_64);
            assert_eq!(tm.kept_funcs, 3, "identical x86_64 ELF NativeFns must fold via ICF");
            let (text_va, text_off, _) = find_sec(&img, ".text").expect(".text");
            let (ro_va, _, _) = find_sec(&img, ".rodata").expect(".rodata");
            let (got_va, _, _) = find_sec(&img, ".got").expect(".got");
            assert!(find_sec(&img, ".eh_frame").is_some());
            assert!(find_sec(&img, ".eh_frame_hdr").is_some());
            assert!(find_sec(&img, ".gcc_except_table").is_some());

            let code_off = (text_off + CRT_STUB_BYTES) as usize;
            let code_va = text_va + CRT_STUB_BYTES;
            let rd_i32 = |at: usize| i32::from_le_bytes(img[code_off + at..code_off + at + 4].try_into().unwrap());
            // `call helper_a` (at 5, pc_next = +9) and `call helper_b` (at 10, pc_next = +14) target the EXACT SAME address!
            assert_eq!(code_va + 9 + rd_i32(5) as u64, code_va + 14 + rd_i32(10) as u64);
            // `lea rdi, [rip + rodata]` targets `.rodata`!
            assert_eq!((code_va + 21).wrapping_add_signed(rd_i32(17) as i64), ro_va);
            // `call [rip + puts@GOT]` targets `.got[0]`!
            assert_eq!((code_va + 27).wrapping_add_signed(rd_i32(23) as i64), got_va);
            // Variant-II x86_64 Local-Exec TLS (`tdata_size = align16(8) = 16`, `off = 0` -> `-16`)!
            assert_eq!(rd_i32(39), -16);
        }

        // 3. Mixed x86_64 NativeFn + stencil-fallback + pre-opt ICF alias + dead_strip (`reloc_func_off` safety).
        {
            use crate::opcodes::{OP_CALL, OP_PROLOGUE, OP_RET, TY_I64};
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 32, funcs: 5, blocks: 0 }).unwrap();
            let raw_ops = [
                // f0 (main, ops 0..2): overridden by NativeFn
                Op { code: OP_PROLOGUE, ty: 0, flags: 0, d: 0, a: 16, b: 0 },
                Op { code: OP_RET, ty: TY_I64, flags: 0, d: 0, a: 0, b: 0 },
                // f1 (stencil_bridge, ops 2..6): stays stencil, calls f2 (ICF alias -> f3 NativeFn) & f3 (NativeFn)
                Op { code: OP_PROLOGUE, ty: TY_I64, flags: 0, d: 0, a: 16, b: 0 },
                Op { code: OP_CALL, ty: TY_I64, flags: 0, d: 0, a: 2, b: 0 },
                Op { code: OP_CALL, ty: TY_I64, flags: 0, d: 0, a: 3, b: 0 },
                Op { code: OP_RET, ty: 0, flags: 0, d: 0, a: 0, b: 0 },
                // f3 (native_leaf, ops 6..8): canonical NativeFn; f2 shares ffo = 6 (pre-opt ICF alias!)
                Op { code: OP_PROLOGUE, ty: 0, flags: 0, d: 0, a: 16, b: 0 },
                Op { code: OP_RET, ty: TY_I64, flags: 0, d: 0, a: 0, b: 0 },
                // f4 (dead_leaf, ops 8..10): dead-stripped
                Op { code: OP_PROLOGUE, ty: 0, flags: 0, d: 0, a: 16, b: 0 },
                Op { code: OP_RET, ty: 0, flags: 0, d: 0, a: 0, b: 0 },
            ];
            m.ops.as_mut_slice()[..raw_ops.len()].copy_from_slice(&raw_ops);
            m.n_ops = raw_ops.len();
            m.func_first_op.as_mut_slice()[..5].copy_from_slice(&[0, 2, 6, 6, 8]);
            m.n_funcs = 5;
            m.entry_func = 0;
            m.names = vec![
                "main".into(),
                "stencil_bridge".into(),
                "icf_alias".into(),
                "native_leaf".into(),
                "dead_leaf".into(),
            ];
            let native_main = NativeFn {
                words: Vec::new(),
                bytes: vec![0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xC3],
                relocs: vec![
                    NativeReloc::X64Rel32Func { off: 1, func: 1, is_tail: false },
                    NativeReloc::X64Rel32Func { off: 6, func: 2, is_tail: false },
                ],
                unwind: frameless_zero,
                call_sites: Vec::new(),
            };
            let native_leaf = NativeFn {
                words: Vec::new(),
                bytes: vec![0xB8, 7, 0, 0, 0, 0xC3],
                relocs: Vec::new(),
                unwind: frameless_zero,
                call_sites: Vec::new(),
            };
            m.native_fns = vec![Some(native_main), None, None, Some(native_leaf), None];

            let (img, tm) =
                compile_bytes(&mut m, ElfConfig::X86_64_LINUX_GNU).expect("mixed x86_64 NativeFn + stencil + ICF ELF");
            assert_eq!(u16::from_le_bytes(img[18..20].try_into().unwrap()), EM_X86_64);
            // f0 (native), f1 (stencil), f3 (native; f2 aliased to f3, f4 dead-stripped) -> 3 kept!
            assert_eq!(tm.kept_funcs, 3, "f2 must alias f3 NativeFn and dead f4 must be stripped");
        }

        // 4. Static call-graph hot-function ordering (`m.func_order`) + frameless callee-save DWARF CFI on x86_64 ELF!
        {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 0, funcs: 4, blocks: 0 }).unwrap();
            m.n_funcs = 4;
            m.entry_func = 0;
            m.names = vec!["main".into(), "cold_fn".into(), "hot_b".into(), "hot_a".into()];
            // Order: main (0) -> hot_a (3) -> hot_b (2) -> cold_fn (1)!
            m.func_order = vec![0, 3, 2, 1];
            let mk_fn = |bytes: Vec<u8>, relocs: Vec<NativeReloc>, saved_gpr_mask: u16| NativeFn {
                words: Vec::new(),
                bytes,
                relocs,
                unwind: NativeUnwind {
                    frame_bytes: 0,
                    saved_gpr_mask,
                    saved_fpr_mask: 0,
                    has_fp_lr: false,
                    frameless: true,
                },
                call_sites: Vec::new(),
            };
            let f0 = mk_fn(
                vec![0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xC3],
                vec![
                    NativeReloc::X64Rel32Func { off: 1, func: 3, is_tail: false },
                    NativeReloc::X64Rel32Func { off: 6, func: 2, is_tail: false },
                    NativeReloc::X64Rel32Func { off: 11, func: 1, is_tail: false },
                ],
                0,
            );
            // Distinct bodies >= 16 bytes so ICF does not merge them and 16B alignment triggers!
            let f1 = mk_fn(vec![0x53, 0xB8, 1, 0, 0, 0, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x5B, 0xC3], vec![], 1);
            let f2 = mk_fn(vec![0xB8, 2, 0, 0, 0, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xC3], vec![], 0);
            let f3 = mk_fn(vec![0xB8, 3, 0, 0, 0, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xC3], vec![], 0);
            m.native_fns = vec![Some(f0), Some(f1), Some(f2), Some(f3)];

            let (img, tm) = compile_bytes(&mut m, ElfConfig::X86_64_LINUX_GNU).expect("x86_64 func_order ELF");
            assert_eq!(tm.kept_funcs, 4);
            let (text_va, text_off, _) = find_sec(&img, ".text").expect(".text");
            let code_off = (text_off + CRT_STUB_BYTES) as usize;
            let code_va = text_va + CRT_STUB_BYTES;
            let rd_i32 = |at: usize| i32::from_le_bytes(img[code_off + at..code_off + at + 4].try_into().unwrap());
            let va_hot_a = (code_va + 5).wrapping_add_signed(rd_i32(1) as i64);
            let va_hot_b = (code_va + 10).wrapping_add_signed(rd_i32(6) as i64);
            let va_cold = (code_va + 15).wrapping_add_signed(rd_i32(11) as i64);
            assert!(
                code_va < va_hot_a && va_hot_a < va_hot_b && va_hot_b < va_cold,
                "m.func_order [0, 3, 2, 1] must lay out main < hot_a < hot_b < cold_fn: {code_va:#x}, {va_hot_a:#x}, {va_hot_b:#x}, {va_cold:#x}"
            );
            assert_eq!(va_hot_a % 16, 0);
            assert_eq!(va_hot_b % 16, 0);
            assert_eq!(va_cold % 16, 0);
            // Verify frameless callee-saved `rbx` CFI encodes `DW_CFA_def_cfa_offset 16; DW_CFA_offset rbx(3), 2`!
            let cfi = crate::native::x86_cfi_for_native(NativeUnwind {
                frame_bytes: 0,
                saved_gpr_mask: 1,
                saved_fpr_mask: 0,
                has_fp_lr: false,
                frameless: true,
            });
            assert_eq!(cfi, vec![0x0E, 16, 0x80 | 3, 2]);
        }
    }

    #[test]
    fn wave106_elf_arm64_cold_bb_tail_split_and_x64_c3_clustering() {
        use crate::ir::{Caps, NativeCallSite, NativeFn, NativeReloc, NativeUnwind};
        let ctx = concorde_gpu::MetalContext::host_only();
        let find_sec = |img: &[u8], name: &str| -> Option<(u64, u64, u64)> {
            let e_shoff = u64::from_le_bytes(img[40..48].try_into().unwrap()) as usize;
            let e_shentsize = u16::from_le_bytes(img[58..60].try_into().unwrap()) as usize;
            let e_shnum = u16::from_le_bytes(img[60..62].try_into().unwrap()) as usize;
            let e_shstrndx = u16::from_le_bytes(img[62..64].try_into().unwrap()) as usize;
            let shstr_off =
                u64::from_le_bytes(img[e_shoff + e_shstrndx * e_shentsize + 24..][..8].try_into().unwrap()) as usize;
            for i in 0..e_shnum {
                let s = e_shoff + i * e_shentsize;
                let n_off = u32::from_le_bytes(img[s..s + 4].try_into().unwrap()) as usize;
                let end = img[shstr_off + n_off..].iter().position(|&b| b == 0).unwrap();
                if &img[shstr_off + n_off..shstr_off + n_off + end] == name.as_bytes() {
                    let va = u64::from_le_bytes(img[s + 16..s + 24].try_into().unwrap());
                    let off = u64::from_le_bytes(img[s + 24..s + 32].try_into().unwrap());
                    let sz = u64::from_le_bytes(img[s + 32..s + 40].try_into().unwrap());
                    return Some((va, off, sz));
                }
            }
            None
        };
        let find_sym = |img: &[u8], sym_name: &str| -> Option<(u64, u64, u16)> {
            let (_, sym_off, sym_sz) = find_sec(img, ".symtab")?;
            let (_, str_off, _) = find_sec(img, ".strtab")?;
            let n = (sym_sz / 24) as usize;
            for i in 0..n {
                let s = sym_off as usize + i * 24;
                let n_off = u32::from_le_bytes(img[s..s + 4].try_into().unwrap()) as usize;
                let end = img[str_off as usize + n_off..].iter().position(|&b| b == 0).unwrap();
                if &img[str_off as usize + n_off..str_off as usize + n_off + end] == sym_name.as_bytes() {
                    let shndx = u16::from_le_bytes(img[s + 6..s + 8].try_into().unwrap());
                    let val = u64::from_le_bytes(img[s + 8..s + 16].try_into().unwrap());
                    let sz = u64::from_le_bytes(img[s + 16..s + 24].try_into().unwrap());
                    return Some((val, sz, shndx));
                }
            }
            None
        };

        // 1. ARM64 Linux ELF basic-block `.text.cold` tail splitting (`COLD_SPLIT_MARKER`), patched cross-boundary
        //    branch, `<name>.cold` in `.symtab`, strictly sorted `.eh_frame_hdr`, and split LSDA!
        {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 0, funcs: 2, blocks: 0 }).unwrap();
            m.n_funcs = 2;
            m.entry_func = 0;
            m.personality = Some((crate::ir::FuncId(1), 0));
            m.names = vec!["main".into(), "rust_eh_personality".into()];
            // Hot prefix (4 words):
            //   [0] b +5 (unconditional B26 jump past marker to cold tail word 5 -> cold_start!)
            //   [1] nop (call_word for LSDA test)
            //   [2] mov x0, #0
            //   [3] ret
            //   [4] COLD_SPLIT_MARKER
            // Cold tail (3 words, starting at word 5):
            //   [5] mov x0, #1
            //   [6] b -3 (branches back to hot word 3 `ret`!)
            //   [7] brk #0
            let words = vec![
                0x1400_0005,                        // [0] b +5 words (-> word 5, cold tail start)
                0xD503_201F,                        // [1] nop (call_word for LSDA test)
                0xD280_0000,                        // [2] mov x0, #0
                0xD65F_03C0,                        // [3] ret
                crate::native::COLD_SPLIT_MARKER,   // [4] split marker
                0xD280_0020,                        // [5] mov x0, #1 (cold lpad)
                0x17FF_FFFD,                        // [6] b -3 words (-> word 3 `ret` in hot `.text`!)
                0xD420_0000,                        // [7] brk #0
            ];
            let main_fn = NativeFn {
                words,
                bytes: Vec::new(),
                relocs: Vec::new(),
                unwind: NativeUnwind {
                    frame_bytes: 0,
                    saved_gpr_mask: 0,
                    saved_fpr_mask: 0,
                    has_fp_lr: true,
                    frameless: false,
                },
                // Hot call site [1] whose landing pad is in the split cold tail [5],
                // plus a cold-tail call site [5] -> cold lpad [7]!
                call_sites: vec![
                    NativeCallSite { call_word: 1, lpad_word: 5, is_catch: false },
                    NativeCallSite { call_word: 5, lpad_word: 7, is_catch: true },
                ],
            };
            let pers_fn = NativeFn {
                words: vec![0xD280_0000, 0xD65F_03C0],
                bytes: Vec::new(),
                relocs: Vec::new(),
                unwind: NativeUnwind {
                    frame_bytes: 0,
                    saved_gpr_mask: 0,
                    saved_fpr_mask: 0,
                    has_fp_lr: false,
                    frameless: true,
                },
                call_sites: Vec::new(),
            };
            m.native_fns = vec![Some(main_fn), Some(pers_fn)];

            let (img, _) = compile_bytes(&mut m, ElfConfig::AARCH64_LINUX_GNU).expect("ARM64 ELF cold tail split");
            let (text_va, text_off, _) = find_sec(&img, ".text").expect(".text");
            let (cold_va, cold_off, cold_sz) = find_sec(&img, ".text.cold").expect(".text.cold must be emitted");
            assert_eq!(cold_sz, 12, "cold tail must be exactly 3 words = 12 bytes in .text.cold");
            let (main_va, main_sz, main_shndx) = find_sym(&img, "main").expect("main sym");
            let (cold_sym_va, cold_sym_sz, cold_shndx) = find_sym(&img, "main.cold").expect("main.cold sym");
            assert_eq!(main_sz, 16, "hot prefix of main must be 4 words = 16 bytes");
            assert_eq!(cold_sym_va, cold_va);
            assert_eq!(cold_sym_sz, 12);
            assert_ne!(main_shndx, cold_shndx, "main and main.cold must live in distinct sections (.text vs .text.cold)");
            assert!(find_sec(&img, ".gcc_except_table").is_some(), "LSDA must be emitted for split hot/cold tails");

            // Verify patched cross-boundary `b` at `main[0]` jumps directly to `main.cold` (`cold_va`)!
            let main_file_off = (text_off + (main_va - text_va)) as usize;
            let b_hot = u32::from_le_bytes(img[main_file_off..main_file_off + 4].try_into().unwrap());
            let b_hot_imm26 = ((b_hot & 0x03FF_FFFF) as i32) << 6 >> 6;
            assert_eq!(
                main_va.wrapping_add_signed((b_hot_imm26 as i64) * 4),
                cold_va,
                "patched hot->cold b must jump straight to main.cold"
            );
            // Verify patched cross-boundary `b` at `main.cold[1]` jumps back to `main[3]` (`main_va + 12`)!
            let cold_b_off = cold_off as usize + 4;
            let b_w = u32::from_le_bytes(img[cold_b_off..cold_b_off + 4].try_into().unwrap());
            let b_imm26 = ((b_w & 0x03FF_FFFF) as i32) << 6 >> 6;
            assert_eq!(
                (cold_va + 4).wrapping_add_signed((b_imm26 as i64) * 4),
                main_va + 12,
                "patched cold->hot b must jump straight back to main's `ret`"
            );

            // Verify `.eh_frame_hdr` binary-search table has strictly ascending FDE initial PCs!
            let (hdr_va, hdr_off, _) = find_sec(&img, ".eh_frame_hdr").expect(".eh_frame_hdr");
            let ho = hdr_off as usize;
            let fde_count = u32::from_le_bytes(img[ho + 8..ho + 12].try_into().unwrap()) as usize;
            assert!(fde_count >= 3, "expected FDEs for main, pers, and main.cold; got {fde_count}");
            let mut prev_pc = 0u64;
            for idx in 0..fde_count {
                let rel = i32::from_le_bytes(img[ho + 12 + idx * 8..ho + 16 + idx * 8].try_into().unwrap());
                let pc = hdr_va.wrapping_add_signed(rel as i64);
                assert!(pc > prev_pc, ".eh_frame_hdr entry {idx} not strictly ascending: {pc:#x} <= {prev_pc:#x}");
                prev_pc = pc;
            }
        }

        // 2. x86_64 Linux ELF post-ICF C³ call-chain clustering!
        {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 0, funcs: 6, blocks: 0 }).unwrap();
            m.n_funcs = 6;
            m.entry_func = 0;
            m.names = vec![
                "main".into(),
                "isolated_a".into(),
                "isolated_b".into(),
                "hot_driver".into(),
                "hot_leaf".into(),
                "hot_leaf_icf_dup".into(),
            ];
            let mk_fn = |bytes: Vec<u8>, relocs: Vec<NativeReloc>| NativeFn {
                words: Vec::new(),
                bytes,
                relocs,
                unwind: NativeUnwind {
                    frame_bytes: 0,
                    saved_gpr_mask: 0,
                    saved_fpr_mask: 0,
                    has_fp_lr: false,
                    frameless: true,
                },
                call_sites: Vec::new(),
            };
            // f0 (main): calls isolated_a, isolated_b, hot_driver
            let f0 = mk_fn(
                vec![0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xC3],
                vec![
                    NativeReloc::X64Rel32Func { off: 1, func: 1, is_tail: false },
                    NativeReloc::X64Rel32Func { off: 6, func: 2, is_tail: false },
                    NativeReloc::X64Rel32Func { off: 11, func: 3, is_tail: false },
                ],
            );
            // f1 & f2: large isolated leaves (low heat density)
            let mut iso_a = vec![0x90u8; 64];
            iso_a[0] = 0xB8;
            iso_a[1] = 1;
            iso_a[63] = 0xC3;
            let mut iso_b = vec![0x90u8; 64];
            iso_b[0] = 0xB8;
            iso_b[1] = 2;
            iso_b[63] = 0xC3;
            // f3 (hot_driver): calls hot_leaf (f4) x2 and hot_leaf_icf_dup (f5) x2 -> 4 combined sites after ICF!
            let f3 = mk_fn(
                vec![
                    0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xC3,
                ],
                vec![
                    NativeReloc::X64Rel32Func { off: 1, func: 4, is_tail: false },
                    NativeReloc::X64Rel32Func { off: 6, func: 4, is_tail: false },
                    NativeReloc::X64Rel32Func { off: 11, func: 5, is_tail: false },
                    NativeReloc::X64Rel32Func { off: 16, func: 5, is_tail: false },
                ],
            );
            // f4 & f5: identical compact hot leaf (post-ICF folded into f4!)
            let hot_leaf_bytes = vec![0xB8, 42, 0, 0, 0, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xC3];
            m.native_fns = vec![
                Some(f0),
                Some(mk_fn(iso_a, vec![])),
                Some(mk_fn(iso_b, vec![])),
                Some(f3),
                Some(mk_fn(hot_leaf_bytes.clone(), vec![])),
                Some(mk_fn(hot_leaf_bytes, vec![])),
            ];

            let ord = emit::cluster_x64_hot_order_c3(&m, None, false);
            assert_eq!(ord[0], 0, "main must stay pinned at index 0: {ord:?}");
            let pos_driver = ord.iter().position(|&f| f == 3).unwrap();
            let pos_leaf = ord.iter().position(|&f| f == 4).unwrap();
            let pos_iso_a = ord.iter().position(|&f| f == 1).unwrap();
            assert_eq!(pos_driver + 1, pos_leaf, "C³ must chain hot_driver -> hot_leaf contiguously: {ord:?}");
            assert!(
                pos_leaf < pos_iso_a,
                "C³ must pack hot chain ahead of isolated functions: {ord:?}"
            );

            // End-to-end compile_bytes must install C³ clustering automatically and restore `m.func_order`!
            assert!(m.func_order.is_empty());
            let (img, tm) = compile_bytes(&mut m, ElfConfig::X86_64_LINUX_GNU).expect("x86_64 C³ ELF");
            assert!(m.func_order.is_empty(), "FuncOrderRestoreGuard must restore caller's m.func_order");
            assert_eq!(tm.kept_funcs, 5, "f5 must ICF-fold into f4");
            let (va_main, _, _) = find_sym(&img, "main").unwrap();
            let (va_driver, _, _) = find_sym(&img, "hot_driver").unwrap();
            let (va_leaf, _, _) = find_sym(&img, "hot_leaf").unwrap();
            let (va_iso_a, _, _) = find_sym(&img, "isolated_a").unwrap();
            assert!(
                va_main < va_driver && va_driver < va_leaf && va_leaf < va_iso_a,
                "ELF .text must follow C³ order main < hot_driver < hot_leaf < isolated_a: {va_main:#x} {va_driver:#x} {va_leaf:#x} {va_iso_a:#x}"
            );

            // 3. x86_64 Linux ELF Cold-Tail Segregation: even a high-fan-in `panic_bounds_check` + `FN_HINT_COLD`
            //    + `ud2`-only trap function MUST stay strictly at the cold tail AFTER all hot functions!
            let mut mc = ModuleBuf::new(&ctx, Caps { ops: 0, funcs: 7, blocks: 0 }).unwrap();
            mc.n_funcs = 7;
            mc.entry_func = 0;
            mc.names = vec![
                "main".into(),
                "hot_a".into(),
                "hot_b".into(),
                "hot_c".into(),
                "_RNvNtC4core9panicking18panic_bounds_check".into(),
                "cold_hinted".into(),
                "trap_only_abort".into(),
            ];
            mc.set_fn_hint(5, crate::ir::FN_HINT_COLD);
            // Every hot fn calls panic_bounds_check (f4) so f4 has maximum fan-in (in_deg = 4)!
            let mk_hot_calling_panic = |tag: u8| {
                mk_fn(
                    vec![0xB8, tag, 0, 0, 0, 0xE8, 0, 0, 0, 0, 0xC3],
                    vec![NativeReloc::X64Rel32Func { off: 6, func: 4, is_tail: false }],
                )
            };
            mc.native_fns = vec![
                Some(mk_hot_calling_panic(0)),
                Some(mk_hot_calling_panic(1)),
                Some(mk_hot_calling_panic(2)),
                Some(mk_hot_calling_panic(3)),
                Some(mk_fn(vec![0xB8, 9, 0, 0, 0, 0xC3], vec![])), // panic_bounds_check (huge fan-in!)
                Some(mk_fn(vec![0xB8, 8, 0, 0, 0, 0xC3], vec![])), // cold_hinted (`FN_HINT_COLD`)
                Some(mk_fn(vec![0x0F, 0x0B], vec![])),             // trap_only_abort (`ud2`, no `ret`)
            ];
            let ord_c = emit::cluster_x64_hot_order_c3(&mc, None, false);
            assert_eq!(ord_c[0], 0, "main pinned first: {ord_c:?}");
            let max_hot_pos = [0u32, 1, 2, 3]
                .iter()
                .map(|f| ord_c.iter().position(|x| x == f).unwrap())
                .max()
                .unwrap();
            for cold_f in [4u32, 5, 6] {
                let cp = ord_c.iter().position(|&x| x == cold_f).unwrap();
                assert!(
                    cp > max_hot_pos,
                    "cold function {cold_f} must be segregated strictly after all hot functions (max_hot={max_hot_pos}): {ord_c:?}"
                );
            }
        }
    }

    #[test]
    fn wave115_elf_sorted_relative_relas_and_dt_relacount() {
        use crate::ir::{Caps, FuncId, NativeFn, NativeReloc, NativeUnwind, Reloc, RelocTarget};

        let ctx = MetalContext::host_only();
        let frameless = NativeUnwind {
            frame_bytes: 0,
            saved_gpr_mask: 0,
            saved_fpr_mask: 0,
            has_fp_lr: false,
            frameless: true,
        };
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 0, funcs: 2, blocks: 0 }).unwrap();
        m.n_funcs = 2;
        m.entry_func = 0;
        m.names = vec!["main".into(), "helper".into()];
        m.imports = vec!["puts".into()];
        m.data = vec![0u8; 40];
        // Deliberately insert out-of-order data relocs (`at = 24, 0, 16, 8`)!
        m.relocs = vec![
            Reloc { at: 24, target: RelocTarget::Func(FuncId(1)), addend: 0 },
            Reloc { at: 0, target: RelocTarget::Func(FuncId(0)), addend: 0 },
            Reloc { at: 16, target: RelocTarget::Data(0), addend: 0 },
            Reloc { at: 8, target: RelocTarget::Func(FuncId(1)), addend: 0 },
        ];
        m.native_fns = vec![
            Some(NativeFn {
                words: Vec::new(),
                bytes: vec![0x48, 0x8B, 0x05, 0, 0, 0, 0, 0x31, 0xC0, 0xC3],
                relocs: vec![NativeReloc::X64GotRel32Ext { off: 3, import: 0, is_tail: false }],
                unwind: frameless,
                call_sites: Vec::new(),
            }),
            Some(NativeFn {
                words: Vec::new(),
                bytes: vec![0xB8, 7, 0, 0, 0, 0xC3],
                relocs: Vec::new(),
                unwind: frameless,
                call_sites: Vec::new(),
            }),
        ];
        let (img, _) = compile_bytes(&mut m, ElfConfig::X86_64_LINUX_GNU).expect("ELF x64 relas");

        // Locate `.rela.dyn` and `.dynamic` via section header table.
        let e_shoff = u64::from_le_bytes(img[40..48].try_into().unwrap()) as usize;
        let e_shentsize = u16::from_le_bytes(img[58..60].try_into().unwrap()) as usize;
        let e_shnum = u16::from_le_bytes(img[60..62].try_into().unwrap()) as usize;
        let e_shstrndx = u16::from_le_bytes(img[62..64].try_into().unwrap()) as usize;
        let str_sh = e_shoff + e_shstrndx * e_shentsize;
        let str_off = u64::from_le_bytes(img[str_sh + 24..str_sh + 32].try_into().unwrap()) as usize;
        let str_sz = u64::from_le_bytes(img[str_sh + 32..str_sh + 40].try_into().unwrap()) as usize;
        let shstr = &img[str_off..str_off + str_sz];
        let find_sec = |want: &str| -> (usize, usize) {
            for i in 0..e_shnum {
                let sh = e_shoff + i * e_shentsize;
                let name_off = u32::from_le_bytes(img[sh..sh + 4].try_into().unwrap()) as usize;
                let end = shstr[name_off..].iter().position(|&b| b == 0).unwrap_or(0);
                if &shstr[name_off..name_off + end] == want.as_bytes() {
                    let off = u64::from_le_bytes(img[sh + 24..sh + 32].try_into().unwrap()) as usize;
                    let sz = u64::from_le_bytes(img[sh + 32..sh + 40].try_into().unwrap()) as usize;
                    return (off, sz);
                }
            }
            panic!("missing section {want}");
        };

        let (dyn_off, dyn_sz) = find_sec(".dynamic");
        let mut dt_relacount = 0usize;
        for chunk in img[dyn_off..dyn_off + dyn_sz].chunks_exact(16) {
            let tag = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
            let val = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
            if tag == DT_RELACOUNT {
                dt_relacount = val as usize;
            }
        }
        assert!(dt_relacount >= 4, "DT_RELACOUNT must cover all >=4 R_X86_64_RELATIVE entries: {dt_relacount}");

        let (rela_off, rela_sz) = find_sec(".rela.dyn");
        let entries: Vec<(u64, u64)> = img[rela_off..rela_off + rela_sz]
            .chunks_exact(24)
            .map(|c| {
                let r_off = u64::from_le_bytes(c[0..8].try_into().unwrap());
                let r_info = u64::from_le_bytes(c[8..16].try_into().unwrap());
                (r_off, r_info & 0xFFFF_FFFF)
            })
            .collect();
        assert!(entries.len() > dt_relacount, "must have R_X86_64_GLOB_DAT after relative prefix");
        // Prefix `[..dt_relacount]` must be ALL `R_X86_64_RELATIVE` (8) in strictly non-decreasing `r_offset` order!
        for w in entries[..dt_relacount].windows(2) {
            assert_eq!(w[0].1, 8, "relative prefix must be R_X86_64_RELATIVE");
            assert_eq!(w[1].1, 8, "relative prefix must be R_X86_64_RELATIVE");
            assert!(w[0].0 <= w[1].0, "R_X86_64_RELATIVE entries must be sorted by ascending r_offset: {:?}", entries);
        }
        // Suffix `[dt_relacount..]` must contain `R_X86_64_GLOB_DAT` (6), ZERO relative entries!
        assert!(
            entries[dt_relacount..].iter().all(|&(_, rt)| rt != 8),
            "no R_X86_64_RELATIVE may appear after DT_RELACOUNT: {:?}",
            entries
        );
    }

    #[test]
    fn wave118_elf_x64_direct_fs_tpoff_and_i02_slab_tls_reloc_patching() {
        use crate::ir::{Caps, NativeFn, NativeReloc, NativeUnwind, Tlv};
        use concorde_gpu::MetalContext;

        // Verify Linux x86_64 ELF Local-Exec patches BOTH:
        // 1. 1-instruction frameless direct `%fs:[-tpoff]` load (`64 48 8B 04 25 <neg_tp>`) & RMW
        //    (`64 48 83 04 25 <neg_tp> 01`) for standalone TLS accesses; AND
        // 2. `I-02 × I-07` MT-TLS slab `BoundaryRoot` (`mov r15, %fs:[0]; lea r15, [r15 + (-tpoff)]`) calling
        //    a frameless `PinnedCallee` (`mov rax, [r15 + 8]; ret`, 0 TLS relocs)!
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 0, funcs: 2, blocks: 0 }).unwrap();
        m.n_funcs = 2;
        m.entry_func = 0;
        m.names = vec!["main".into(), "slab_pinned_callee".into()];
        m.tdata = vec![0u8; 72];
        m.tlvs = vec![Tlv { off: 0, zero: false }, Tlv { off: 64, zero: false }];
        // f0: direct `%fs:[-tpoff0]` load (off 5), direct `%fs:[-tpoff1]` += 1 (off 14),
        //     `I-02` root `mov r15, %fs:[0]; lea r15, [r15 + (-tpoff0)]` (off 32), `call f1` (off 37), `ret`.
        let f0_bytes: Vec<u8> = vec![
            0x64, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0, 0, // [0..9]   mov rax, qword ptr %fs:[tpoff0] (reloc at 5)
            0x64, 0x48, 0x83, 0x04, 0x25, 0, 0, 0, 0, 0x01, // [9..19] add qword ptr %fs:[tpoff1], 1 (reloc at 14)
            0x64, 0x4C, 0x8B, 0x3C, 0x25, 0, 0, 0, 0, // [19..28] mov r15, qword ptr %fs:[0]
            0x4D, 0x8D, 0xBF, 0, 0, 0, 0, // [28..35] lea r15, [r15 + tpoff0] (reloc at 31)
            0xE8, 0, 0, 0, 0, // [35..40] call f1 (reloc at 36)
            0xC3, // [40] ret
        ];
        let f0 = NativeFn {
            words: Vec::new(),
            bytes: f0_bytes,
            relocs: vec![
                NativeReloc::X64TlsLocalExec { off: 5, tlv: 0 },
                NativeReloc::X64TlsLocalExec { off: 14, tlv: 1 },
                NativeReloc::X64TlsLocalExec { off: 31, tlv: 0 },
                NativeReloc::X64Rel32Func { off: 36, func: 1, is_tail: false },
            ],
            unwind: NativeUnwind {
                frame_bytes: 0,
                saved_gpr_mask: 0,
                saved_fpr_mask: 0,
                has_fp_lr: false,
                frameless: true,
            },
            call_sites: Vec::new(),
        };
        let f1 = NativeFn {
            words: Vec::new(),
            bytes: vec![0x49, 0x8B, 0x47, 0x08, 0xC3], // mov rax, [r15 + 8]; ret
            relocs: Vec::new(),
            unwind: NativeUnwind {
                frame_bytes: 0,
                saved_gpr_mask: 0,
                saved_fpr_mask: 0,
                has_fp_lr: false,
                frameless: true,
            },
            call_sites: Vec::new(),
        };
        m.native_fns = vec![Some(f0), Some(f1)];

        let (img, _) = compile_bytes(&mut m, ElfConfig::X86_64_LINUX_GNU).expect("ELF x86_64 direct %fs: TLS");
        assert_eq!(&img[0..4], b"\x7fELF");
        // Locate PT_TLS (`p_type == 7`) and verify non-zero memsz >= 72B.
        let e_phoff = u64::from_le_bytes(img[32..40].try_into().unwrap()) as usize;
        let e_phentsize = u16::from_le_bytes(img[54..56].try_into().unwrap()) as usize;
        let e_phnum = u16::from_le_bytes(img[56..58].try_into().unwrap()) as usize;
        let mut tls_memsz = 0u64;
        for i in 0..e_phnum {
            let ph = e_phoff + i * e_phentsize;
            if u32::from_le_bytes(img[ph..ph + 4].try_into().unwrap()) == 7 {
                tls_memsz = u64::from_le_bytes(img[ph + 40..ph + 48].try_into().unwrap());
            }
        }
        assert!(tls_memsz >= 72, "PT_TLS must cover both slab_bank (64B) and tls_ctr (8B): {tls_memsz}");

        // Find our `64 48 8B 04 25` instruction inside `.text` and verify ALL THREE patched Variant-II negative `tpoff`s!
        let pos = img
            .windows(5)
            .position(|w| w == [0x64, 0x48, 0x8B, 0x04, 0x25])
            .expect("patched direct %fs:[-tpoff] mov in ELF .text");
        let tp0_a = i32::from_le_bytes(img[pos + 5..pos + 9].try_into().unwrap());
        let tp1 = i32::from_le_bytes(img[pos + 14..pos + 18].try_into().unwrap());
        let tp0_b = i32::from_le_bytes(img[pos + 31..pos + 35].try_into().unwrap());
        assert!(tp0_a < 0 && tp1 < 0, "Variant-II x86_64 tpoffs must be negative: tp0={tp0_a}, tp1={tp1}");
        assert_eq!(tp0_a, tp0_b, "direct %fs: load and I-02 BoundaryRoot lea must patch identical tpoff0");
        assert_ne!(tp0_a, tp1, "distinct TLS vars (slab_bank vs tls_ctr) must get distinct tpoffs");
        assert!(
            (tp1 - tp0_a).abs() >= 8,
            "slab_bank (64B) and tls_ctr (8B) must not overlap: tp0={tp0_a}, tp1={tp1}"
        );
    }

    #[test]
    fn wave120_elf_strip_unwind_and_strip_syms_panic_abort() {
        use crate::ir::{Caps, FuncId, NativeFn, NativeUnwind};
        let ctx = MetalContext::host_only();
        let find_sec = |img: &[u8], want: &str| -> bool {
            let e_shoff = u64::from_le_bytes(img[40..48].try_into().unwrap()) as usize;
            let e_shentsize = u16::from_le_bytes(img[58..60].try_into().unwrap()) as usize;
            let e_shnum = u16::from_le_bytes(img[60..62].try_into().unwrap()) as usize;
            let e_shstrndx = u16::from_le_bytes(img[62..64].try_into().unwrap()) as usize;
            let shstr_off =
                u64::from_le_bytes(img[e_shoff + e_shstrndx * e_shentsize + 24..][..8].try_into().unwrap()) as usize;
            for i in 0..e_shnum {
                let sh = e_shoff + i * e_shentsize;
                let nm_off = u32::from_le_bytes(img[sh..sh + 4].try_into().unwrap()) as usize;
                let end = img[shstr_off + nm_off..].iter().position(|&b| b == 0).unwrap_or(0);
                if std::str::from_utf8(&img[shstr_off + nm_off..shstr_off + nm_off + end]).ok() == Some(want) {
                    return true;
                }
            }
            false
        };
        let has_eh_phdr = |img: &[u8]| -> bool {
            let e_phoff = u64::from_le_bytes(img[32..40].try_into().unwrap()) as usize;
            let e_phentsize = u16::from_le_bytes(img[54..56].try_into().unwrap()) as usize;
            let e_phnum = u16::from_le_bytes(img[56..58].try_into().unwrap()) as usize;
            (0..e_phnum).any(|i| {
                let ph = e_phoff + i * e_phentsize;
                u32::from_le_bytes(img[ph..ph + 4].try_into().unwrap()) == PT_GNU_EH_FRAME
            })
        };

        for (base_cfg, is_x64) in [(ElfConfig::AARCH64_LINUX_GNU, false), (ElfConfig::X86_64_LINUX_GNU, true)] {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 0, funcs: 2, blocks: 0 }).unwrap();
            m.n_funcs = 2;
            m.entry_func = 0;
            m.names = vec!["main".into(), "rust_eh_personality".into()];
            let mk_fn = |is_x64: bool| NativeFn {
                words: if is_x64 { Vec::new() } else { vec![0xD280_0000, 0xD65F_03C0] },
                bytes: if is_x64 { vec![0x31, 0xC0, 0xC3] } else { Vec::new() },
                relocs: Vec::new(),
                unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
                call_sites: Vec::new(),
            };
            m.native_fns = vec![Some(mk_fn(is_x64)), Some(mk_fn(is_x64))];

            // 1. Default (`strip_unwind=false, strip_syms=false`): keeps `.eh_frame`, `.eh_frame_hdr`, `PT_GNU_EH_FRAME`, `.symtab`.
            let (full, _) = compile_bytes(&mut m, base_cfg).expect("default ELF");
            assert!(find_sec(&full, ".eh_frame") && find_sec(&full, ".eh_frame_hdr") && has_eh_phdr(&full));
            assert!(find_sec(&full, ".symtab"));

            // 2. `panic=abort` (`personality=None`) + `strip_unwind=true`: omits `.eh_frame`, `.eh_frame_hdr`, `PT_GNU_EH_FRAME`!
            let (no_eh, _) = compile_bytes(&mut m, ElfConfig { strip_unwind: true, ..base_cfg }).expect("strip_unwind ELF");
            assert!(!find_sec(&no_eh, ".eh_frame") && !find_sec(&no_eh, ".eh_frame_hdr") && !has_eh_phdr(&no_eh));
            assert!(find_sec(&no_eh, ".symtab"));
            assert!(no_eh.len() <= full.len());

            // 3. `panic=abort` (`personality=None`) + `strip_syms=true`: omits BOTH unwind tables AND `.symtab`/`.strtab`!
            let (stripped, _) = compile_bytes(&mut m, ElfConfig { strip_syms: true, ..base_cfg }).expect("strip_syms ELF");
            assert!(!find_sec(&stripped, ".eh_frame") && !find_sec(&stripped, ".eh_frame_hdr") && !has_eh_phdr(&stripped));
            assert!(!find_sec(&stripped, ".symtab"));
            assert!(stripped.len() < full.len());

            // 4. `panic=unwind` (`personality=Some(...)`) + `strip_unwind=true, strip_syms=true`: MUST keep `.eh_frame` & `.eh_frame_hdr`!
            m.personality = Some((FuncId(1), 0));
            let (unwind_stripped, _) =
                compile_bytes(&mut m, ElfConfig { strip_syms: true, strip_unwind: true, ..base_cfg })
                    .expect("unwind strip_syms ELF");
            assert!(find_sec(&unwind_stripped, ".eh_frame") && find_sec(&unwind_stripped, ".eh_frame_hdr") && has_eh_phdr(&unwind_stripped));
            assert!(!find_sec(&unwind_stripped, ".symtab"));
        }
    }

    #[test]
    fn wave121_elf_x64_basic_block_text_cold_tail_split_rel32_symtab_eh_hdr_and_lsda() {
        use crate::ir::{Caps, FuncId, NativeCallSite, NativeFn, NativeReloc, NativeUnwind};
        let ctx = MetalContext::host_only();
        let mut m = ModuleBuf::new(&ctx, Caps { ops: 0, funcs: 3, blocks: 0 }).unwrap();
        m.n_funcs = 3;
        m.entry_func = 0;
        m.personality = Some((FuncId(2), 0));
        m.names = vec!["main".into(), "helper".into(), "rust_eh_personality".into()];

        // Build `main` with a valid X64_COLD_SPLIT_MAGIC12 boundary:
        // Hot bytes [0..17]:
        //   [0..4]   test rdi, rdi (48 85 FF) -> wait: 3 bytes [0..3]
        //   [3..9]   je cold_start (0F 84 rel32, disp_off = 5)
        //   [9..14]  call helper   (E8 rel32, reloc off = 10, call_end_m1 = 13)
        //   [14..16] xor eax, eax  (31 C0)   <--- cold->hot return target (offset 14)
        //   [16..17] ret           (C3)
        // Header [17..45] (20B + 2*4B = 28B -> cold_start = 45):
        //   X64_COLD_SPLIT_MAGIC12 (12B), cold_start=45u32, n_cross=2u32, [5u32, 51u32]
        // Cold tail [45..55] (10 bytes):
        //   [45..50] call helper   (E8 rel32, reloc off = 46, lpad target = 45!)
        //   [50..55] jmp hot_14    (E9 rel32, disp_off = 51 -> target 14!)
        let mut main_bytes: Vec<u8> = vec![
            0x48, 0x85, 0xFF, // [0..3] test rdi, rdi
            0x0F, 0x84, 0, 0, 0, 0, // [3..9] je rel32 (disp_off = 5)
            0xE8, 0, 0, 0, 0, // [9..14] call helper (reloc off = 10)
            0x31, 0xC0, // [14..16] xor eax, eax
            0xC3, // [16..17] ret
        ];
        assert_eq!(main_bytes.len(), 17);
        let cold_start: u32 = 17 + 20 + 8; // 45
        main_bytes.extend_from_slice(&x64_split::X64_COLD_SPLIT_MAGIC12);
        main_bytes.extend_from_slice(&cold_start.to_le_bytes());
        main_bytes.extend_from_slice(&2u32.to_le_bytes());
        main_bytes.extend_from_slice(&5u32.to_le_bytes());
        main_bytes.extend_from_slice(&51u32.to_le_bytes());
        assert_eq!(main_bytes.len(), cold_start as usize);
        main_bytes.extend_from_slice(&[
            0xE8, 0, 0, 0, 0, // [45..50] call helper (reloc off = 46)
            0xE9, 0, 0, 0, 0, // [50..55] jmp hot_14 (disp_off = 51)
        ]);
        // Patch original unsplit relative displacements:
        let hot_to_cold = (cold_start as i32) - (5 + 4);
        main_bytes[5..9].copy_from_slice(&hot_to_cold.to_le_bytes());
        let cold_to_hot = 14i32 - (51 + 4);
        main_bytes[51..55].copy_from_slice(&cold_to_hot.to_le_bytes());

        let fn_main = NativeFn {
            words: Vec::new(),
            bytes: main_bytes,
            relocs: vec![
                NativeReloc::X64Rel32Func { off: 10, func: 1, is_tail: false },
                NativeReloc::X64Rel32Func { off: 46, func: 1, is_tail: false },
            ],
            unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: true, frameless: false },
            call_sites: vec![NativeCallSite { call_word: 13, lpad_word: cold_start, is_catch: true }],
        };
        let fn_helper = NativeFn {
            words: Vec::new(),
            bytes: vec![0xB8, 0x2A, 0x00, 0x00, 0x00, 0xC3], // mov eax, 42; ret
            relocs: Vec::new(),
            unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
            call_sites: Vec::new(),
        };
        let fn_pers = NativeFn {
            words: Vec::new(),
            bytes: vec![0x31, 0xC0, 0xC3], // xor eax, eax; ret
            relocs: Vec::new(),
            unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
            call_sites: Vec::new(),
        };
        m.native_fns = vec![Some(fn_main), Some(fn_helper), Some(fn_pers)];

        let (elf, _) = compile_bytes(&mut m, ElfConfig::X86_64_LINUX_GNU).expect("compile split x64 ELF");

        // Parse section headers.
        let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
        let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
        let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
        let shstrndx = u16::from_le_bytes(elf[62..64].try_into().unwrap()) as usize;
        let shstr_off = u64::from_le_bytes(elf[shoff + shstrndx * shentsize + 24..][..8].try_into().unwrap()) as usize;
        let mut secs: FxMap<String, (u16, u64, usize, usize)> = FxMap::default();
        for i in 0..shnum {
            let sh = shoff + i * shentsize;
            let noff = u32::from_le_bytes(elf[sh..sh + 4].try_into().unwrap()) as usize;
            let end = elf[shstr_off + noff..].iter().position(|&b| b == 0).unwrap();
            let nm = std::str::from_utf8(&elf[shstr_off + noff..shstr_off + noff + end]).unwrap().to_string();
            let va = u64::from_le_bytes(elf[sh + 16..sh + 24].try_into().unwrap());
            let off = u64::from_le_bytes(elf[sh + 24..sh + 32].try_into().unwrap()) as usize;
            let sz = u64::from_le_bytes(elf[sh + 32..sh + 40].try_into().unwrap()) as usize;
            secs.insert(nm, (i as u16, va, off, sz));
        }

        let &(text_shndx, _text_va, text_off, text_sz) = secs.get(".text").expect(".text");
        let &(cold_shndx, _cold_va, cold_off, cold_sz) = secs.get(".text.cold").expect(".text.cold");
        assert!(secs.contains_key(".gcc_except_table"), "split LSDA must emit .gcc_except_table");
        // Marker header MUST be stripped from BOTH `.text` and `.text.cold`!
        assert!(!elf[text_off..text_off + text_sz].windows(12).any(|w| w == x64_split::X64_COLD_SPLIT_MAGIC12));
        assert!(!elf[cold_off..cold_off + cold_sz].windows(12).any(|w| w == x64_split::X64_COLD_SPLIT_MAGIC12));

        // Parse `.symtab` and verify `main` (in `.text`), `helper`, and `main.cold` (in `.text.cold`)!
        let &(_, _, sym_off, sym_sz) = secs.get(".symtab").expect(".symtab");
        let &(_, _, str_off, _) = secs.get(".strtab").expect(".strtab");
        let mut syms: FxMap<String, (u16, u64, u64)> = FxMap::default();
        for i in 0..(sym_sz / 24) {
            let so = sym_off + i * 24;
            let noff = u32::from_le_bytes(elf[so..so + 4].try_into().unwrap()) as usize;
            let shndx = u16::from_le_bytes(elf[so + 6..so + 8].try_into().unwrap());
            let val = u64::from_le_bytes(elf[so + 8..so + 16].try_into().unwrap());
            let sz = u64::from_le_bytes(elf[so + 16..so + 24].try_into().unwrap());
            let end = elf[str_off + noff..].iter().position(|&b| b == 0).unwrap();
            let nm = std::str::from_utf8(&elf[str_off + noff..str_off + noff + end]).unwrap().to_string();
            if !nm.is_empty() {
                syms.insert(nm, (shndx, val, sz));
            }
        }
        let &(main_sh, main_va, main_sz) = syms.get("main").expect("main sym");
        let &(cold_sym_sh, main_cold_va, main_cold_sz) = syms.get("main.cold").expect("main.cold sym");
        let &(_, helper_va, _) = syms.get("helper").expect("helper sym");
        assert_eq!(main_sh, text_shndx, "main must reside in .text");
        assert_eq!(main_sz, 17, "main hot prefix must be exactly 17 bytes (marker stripped!)");
        assert_eq!(cold_sym_sh, cold_shndx, "main.cold must reside in .text.cold");
        assert_eq!(main_cold_sz, 10, "main.cold tail must be exactly 10 bytes");

        // Verify exact machine-code branch & call targets across `.text` <-> `.text.cold`!
        let main_foff = main_va as usize; // PIE: vaddr == file_off
        let cold_foff = main_cold_va as usize;
        // 1. Hot `je rel32` at `main + 5` must land at exact `main_cold_va`!
        let je_rel = i32::from_le_bytes(elf[main_foff + 5..main_foff + 9].try_into().unwrap()) as i64;
        assert_eq!((main_va as i64) + 9 + je_rel, main_cold_va as i64, "hot->cold je must target main.cold");
        // 2. Hot `call helper` at `main + 10` must land at exact `helper_va`!
        let hot_call_rel = i32::from_le_bytes(elf[main_foff + 10..main_foff + 14].try_into().unwrap()) as i64;
        assert_eq!((main_va as i64) + 14 + hot_call_rel, helper_va as i64, "hot call must target helper");
        // 3. Cold `call helper` at `main.cold + 1` must land at exact `helper_va`!
        let cold_call_rel = i32::from_le_bytes(elf[cold_foff + 1..cold_foff + 5].try_into().unwrap()) as i64;
        assert_eq!((main_cold_va as i64) + 5 + cold_call_rel, helper_va as i64, "cold call must target helper");
        // 4. Cold `jmp hot_14` at `main.cold + 6` must land back at exact `main_va + 14`!
        let jmp_rel = i32::from_le_bytes(elf[cold_foff + 6..cold_foff + 10].try_into().unwrap()) as i64;
        assert_eq!((main_cold_va as i64) + 10 + jmp_rel, (main_va + 14) as i64, "cold->hot jmp must target main+14");

        // Verify `.eh_frame_hdr` has 4 strictly ascending FDEs (`main`, `helper`, `rust_eh_personality`, `main.cold`)!
        let &(_, hdr_va, hdr_off, _) = secs.get(".eh_frame_hdr").expect(".eh_frame_hdr");
        let fde_cnt = u32::from_le_bytes(elf[hdr_off + 8..hdr_off + 12].try_into().unwrap()) as usize;
        assert_eq!(fde_cnt, 4, "expected 4 FDEs (main, helper, personality, main.cold)");
        let mut fde_pcs = Vec::with_capacity(fde_cnt);
        for i in 0..fde_cnt {
            let loc_rel = i32::from_le_bytes(elf[hdr_off + 12 + 8 * i..][..4].try_into().unwrap()) as i64;
            fde_pcs.push((hdr_va as i64 + loc_rel) as u64);
        }
        assert!(fde_pcs.windows(2).all(|w| w[0] < w[1]), ".eh_frame_hdr FDE PCs must be strictly ascending: {fde_pcs:#x?}");
        assert!(fde_pcs.contains(&main_va) && fde_pcs.contains(&main_cold_va));
    }

    #[test]
    fn wave129_android_bionic_elf_exe_and_cdylib_headers_and_needed() {
        use crate::ir::{Caps, NativeFn, NativeReloc, NativeUnwind};

        assert!(!ElfConfig::AARCH64_LINUX_ANDROID.glibc);
        assert!(!ElfConfig::AARCH64_LINUX_ANDROID_CDYLIB.glibc);
        assert_eq!(ElfKind::Android.interp(ElfArch::Aarch64), Some(&b"/system/bin/linker64\0"[..]));
        assert_eq!(ElfKind::AndroidSharedLib.interp(ElfArch::Aarch64), None);
        assert!(ElfKind::AndroidSharedLib.is_shared());
        assert!(!ElfKind::Android.is_shared());

        let extract_needed_and_interp = |elf: &[u8]| -> (Option<String>, Vec<String>) {
            let e_phoff = u64::from_le_bytes(elf[32..40].try_into().unwrap()) as usize;
            let e_phentsize = u16::from_le_bytes(elf[54..56].try_into().unwrap()) as usize;
            let e_phnum = u16::from_le_bytes(elf[56..58].try_into().unwrap()) as usize;
            let mut interp = None;
            for i in 0..e_phnum {
                let p = e_phoff + i * e_phentsize;
                let p_type = u32::from_le_bytes(elf[p..p + 4].try_into().unwrap());
                if p_type == PT_INTERP {
                    let off = u64::from_le_bytes(elf[p + 8..p + 16].try_into().unwrap()) as usize;
                    let sz = u64::from_le_bytes(elf[p + 32..p + 40].try_into().unwrap()) as usize;
                    let s = elf[off..off + sz].strip_suffix(&[0]).unwrap_or(&elf[off..off + sz]);
                    interp = Some(std::str::from_utf8(s).unwrap().to_string());
                }
            }
            let e_shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
            let e_shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
            let e_shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
            let e_shstrndx = u16::from_le_bytes(elf[62..64].try_into().unwrap()) as usize;
            let str_sh = e_shoff + e_shstrndx * e_shentsize;
            let str_off = u64::from_le_bytes(elf[str_sh + 24..str_sh + 32].try_into().unwrap()) as usize;
            let str_sz = u64::from_le_bytes(elf[str_sh + 32..str_sh + 40].try_into().unwrap()) as usize;
            let shstr = &elf[str_off..str_off + str_sz];
            let mut dyn_off = 0usize;
            let mut dyn_sz = 0usize;
            let mut dstr_off = 0usize;
            let mut dstr_sz = 0usize;
            for i in 0..e_shnum {
                let sh = e_shoff + i * e_shentsize;
                let noff = u32::from_le_bytes(elf[sh..sh + 4].try_into().unwrap()) as usize;
                let end = shstr[noff..].iter().position(|&b| b == 0).unwrap_or(0);
                let nm = std::str::from_utf8(&shstr[noff..noff + end]).unwrap();
                let off = u64::from_le_bytes(elf[sh + 24..sh + 32].try_into().unwrap()) as usize;
                let sz = u64::from_le_bytes(elf[sh + 32..sh + 40].try_into().unwrap()) as usize;
                if nm == ".dynamic" {
                    (dyn_off, dyn_sz) = (off, sz);
                } else if nm == ".dynstr" {
                    (dstr_off, dstr_sz) = (off, sz);
                }
            }
            let dynstr = &elf[dstr_off..dstr_off + dstr_sz];
            let mut needed = Vec::new();
            for off in (dyn_off..dyn_off + dyn_sz).step_by(16) {
                let tag = u64::from_le_bytes(elf[off..off + 8].try_into().unwrap());
                let val = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap()) as usize;
                if tag == DT_NEEDED {
                    let end = dynstr[val..].iter().position(|&b| b == 0).unwrap();
                    needed.push(std::str::from_utf8(&dynstr[val..val + end]).unwrap().to_string());
                }
            }
            (interp, needed)
        };

        let ctx = MetalContext::host_only();
        let make_mod = |is_cdylib: bool| {
            let mut m = ModuleBuf::new(&ctx, Caps { ops: 0, funcs: 1, blocks: 0 }).unwrap();
            m.n_funcs = 1;
            m.entry_func = 0;
            m.names = vec![if is_cdylib { "Java_com_example_init".into() } else { "main".into() }];
            m.imports = vec!["__android_log_write".into()];
            m.dylibs = vec!["liblog.so".into(), "libc.so".into()];
            if is_cdylib {
                m.exports.push(("Java_com_example_init".into(), 0));
            }
            // `adrp x16, __android_log_write@GOT; ldr x16, [x16, #lo]; blr x16; ret`
            m.native_fns = vec![Some(NativeFn {
                words: vec![0x9000_0010, 0xF940_0210, 0xD63F_0200, 0xD65F_03C0],
                bytes: Vec::new(),
                relocs: vec![NativeReloc::CallExt { word: 0, import: 0, is_tail: false }],
                unwind: NativeUnwind { frame_bytes: 0, saved_gpr_mask: 0, saved_fpr_mask: 0, has_fp_lr: false, frameless: true },
                call_sites: vec![],
            })];
            m
        };

        // 1. Android executable (`ET_DYN` + `/system/bin/linker64` + Bionic DT_NEEDED, zero glibc sonames).
        let mut m_exe = make_mod(false);
        let (exe, _) = compile_bytes_gpu(&mut m_exe, ElfConfig::AARCH64_LINUX_ANDROID, None).expect("android exe");
        let (interp, needed) = extract_needed_and_interp(&exe);
        assert_eq!(interp.as_deref(), Some("/system/bin/linker64"));
        assert_eq!(needed, vec!["liblog.so", "libc.so", "libm.so", "libdl.so"]);

        // 2. Android cdylib (`ET_DYN` + NO PT_INTERP + Bionic DT_NEEDED deduplicated, zero glibc sonames).
        let mut m_so = make_mod(true);
        let (so, _) = crate::libout::compile_elf_cdylib_bytes(&mut m_so, ElfConfig::AARCH64_LINUX_ANDROID, None)
            .expect("android cdylib");
        let (interp_so, needed_so) = extract_needed_and_interp(&so);
        assert_eq!(interp_so, None);
        assert_eq!(needed_so, vec!["liblog.so", "libc.so", "libm.so", "libdl.so"]);
    }
}
