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

use std::mem::MaybeUninit;
use std::path::Path;
use std::time::Instant;

use concorde_cpu::{FxMap, FxSet, shared_pool};
use concorde_gpu::MetalContext;

use crate::cpu::{CompileError, CpuBackend, CpuTimes, par_chunks, write_file};
use crate::elf_link::{LinkLayout, LinkedArchives, link_archives};
use crate::ir::{ModuleBuf, Op, Reloc, RelocTarget};
use crate::macho::check_ids_opt;
use crate::macho_fixups::par_copy_bytes;
use crate::opcodes::*;
use crate::strip::{Funcs, tlv_ranges};
use crate::unwind::{R_DIFF, push_lsda_bounded, uleb_fixed};
use crate::x86::gpu::{X86GpuBackend, emit_x86_cpu, plan_x86_cpu};
use crate::x86::macho_x86::{build_x86_cies, x86_cfi_for_prologue, x86_fde_len};

// ELF64 constants.
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EV_CURRENT: u8 = 1;

const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;

const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_INTERP: u32 = 3;
const PT_PHDR: u32 = 6;
const PT_TLS: u32 = 7;
const PT_GNU_EH_FRAME: u32 = 0x6474_E550;
const PT_GNU_STACK: u32 = 0x6474_E551;

const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

const SHT_NULL: u32 = 0;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
const SHT_DYNAMIC: u32 = 6;
const SHT_NOBITS: u32 = 8;
const SHT_DYNSYM: u32 = 11;
const SHT_GNU_HASH: u32 = 0x6FFF_FFF6;

const SHF_WRITE: u64 = 1;
const SHF_ALLOC: u64 = 2;
const SHF_EXECINSTR: u64 = 4;
const SHF_TLS: u64 = 0x400;

const DT_NULL: u64 = 0;
const DT_NEEDED: u64 = 1;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_RELAENT: u64 = 9;
const DT_STRSZ: u64 = 10;
const DT_SYMENT: u64 = 11;
const DT_SONAME: u64 = 14;
const DT_GNU_HASH: u64 = 0x6FFF_FEF5;
const DT_RELACOUNT: u64 = 0x6FFF_FFF9;
const DT_FLAGS_1: u64 = 0x6FFF_FFFB;
const DF_1_PIE: u64 = 0x0800_0000;

const R_AARCH64_GLOB_DAT: u64 = 1025;
const R_AARCH64_RELATIVE: u64 = 1027;
const R_X86_64_GLOB_DAT: u64 = 6;
const R_X86_64_RELATIVE: u64 = 8;

const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STT_NOTYPE: u8 = 0;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;

const EHDR_SIZE: u64 = 64;
const PHDR_SIZE: u64 = 56;
const SHDR_SIZE: u64 = 64;
const SYM_SIZE: u64 = 24;
const RELA_SIZE: u64 = 24;
const DYN_SIZE: u64 = 16;

/// Size of the built-in `_start` CRT stub at the beginning of `.text` for dynamic Linux executables.
const CRT_STUB_BYTES: u64 = 64;
/// Size of the built-in self-relocating `_start` trampoline for zero-`PT_INTERP` static-PIE (`ET_DYN`).
const STATIC_PIE_STUB_BYTES: u64 = 80;
/// Size of the built-in local `_Unwind_*` stub table appended to `.text` for `LinuxMusl` when needed.
const MUSL_UNWIND_STUB_BYTES: u64 = 32;
/// Variant-I AArch64 TCB size (`max(16, tls_align)` with 16-byte aligned TLS).
const TLS_ALIGN: u32 = 16;
const TLS_TCB_SIZE: u32 = 16;

/// Target ISA for the ELF64 image header and relocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElfArch {
    Aarch64,
    X86_64,
}

impl ElfArch {
    const fn machine(self) -> u16 {
        match self {
            ElfArch::Aarch64 => EM_AARCH64,
            ElfArch::X86_64 => EM_X86_64,
        }
    }

    const fn rel_glob_dat(self) -> u64 {
        match self {
            ElfArch::Aarch64 => R_AARCH64_GLOB_DAT,
            ElfArch::X86_64 => R_X86_64_GLOB_DAT,
        }
    }

    const fn rel_relative(self) -> u64 {
        match self {
            ElfArch::Aarch64 => R_AARCH64_RELATIVE,
            ElfArch::X86_64 => R_X86_64_RELATIVE,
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
}

impl ElfKind {
    const fn is_dynamic(self) -> bool {
        !matches!(self, ElfKind::BareMetal)
    }

    const fn is_shared(self) -> bool {
        matches!(self, ElfKind::SharedLib)
    }

    const fn interp(self, arch: ElfArch) -> Option<&'static [u8]> {
        match (self, arch) {
            (ElfKind::LinuxGnu, ElfArch::Aarch64) => Some(b"/lib/ld-linux-aarch64.so.1\0"),
            (ElfKind::LinuxMusl, ElfArch::Aarch64) => Some(b"/lib/ld-musl-aarch64.so.1\0"),
            (ElfKind::LinuxGnu, ElfArch::X86_64) => Some(b"/lib64/ld-linux-x86-64.so.2\0"),
            (ElfKind::LinuxMusl, ElfArch::X86_64) => Some(b"/lib/ld-musl-x86_64.so.1\0"),
            (ElfKind::BareMetal | ElfKind::SharedLib, _) => None,
        }
    }

    const fn default_needed(self) -> &'static [&'static str] {
        match self {
            ElfKind::LinuxGnu => &["libc.so.6", "libm.so.6", "libgcc_s.so.1"],
            ElfKind::LinuxMusl => &["libc.so"],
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
    /// Dead-strip unreachable functions, data items, and TLVs (default `true`).
    pub dead_strip: bool,
    /// Base virtual address for `BareMetal` (`ET_EXEC`); ignored for dynamic PIE (`ET_DYN`), which uses `0`.
    pub base_vaddr: u64,
    /// Emit a zero-`PT_INTERP` static-PIE `ET_DYN` when `true` and zero dynamic imports remain (`+crt-static`).
    pub static_pie: bool,
}

impl ElfConfig {
    pub const AARCH64_LINUX_GNU: Self = Self {
        arch: ElfArch::Aarch64,
        kind: ElfKind::LinuxGnu,
        strip_syms: false,
        dead_strip: true,
        base_vaddr: 0,
        static_pie: false,
    };
    pub const AARCH64_LINUX_MUSL: Self = Self {
        arch: ElfArch::Aarch64,
        kind: ElfKind::LinuxMusl,
        strip_syms: false,
        dead_strip: true,
        base_vaddr: 0,
        static_pie: false,
    };
    pub const AARCH64_NONE: Self = Self {
        arch: ElfArch::Aarch64,
        kind: ElfKind::BareMetal,
        strip_syms: false,
        dead_strip: true,
        base_vaddr: 0x4000_0000,
        static_pie: false,
    };
    pub const X86_64_LINUX_GNU: Self = Self {
        arch: ElfArch::X86_64,
        kind: ElfKind::LinuxGnu,
        strip_syms: false,
        dead_strip: true,
        base_vaddr: 0,
        static_pie: false,
    };
    pub const X86_64_LINUX_MUSL: Self = Self {
        arch: ElfArch::X86_64,
        kind: ElfKind::LinuxMusl,
        strip_syms: false,
        dead_strip: true,
        base_vaddr: 0,
        static_pie: false,
    };
    pub const AARCH64_LINUX_CDYLIB: Self = Self {
        arch: ElfArch::Aarch64,
        kind: ElfKind::SharedLib,
        strip_syms: false,
        dead_strip: true,
        base_vaddr: 0,
        static_pie: false,
    };
    pub const X86_64_LINUX_CDYLIB: Self = Self {
        arch: ElfArch::X86_64,
        kind: ElfKind::SharedLib,
        strip_syms: false,
        dead_strip: true,
        base_vaddr: 0,
        static_pie: false,
    };
}

fn align_up(v: u64, a: u64) -> u64 {
    debug_assert!(a.is_power_of_two());
    (v + a - 1) & !(a - 1)
}

fn align16(v: u32) -> u32 {
    (v + 15) & !15
}

fn gnu_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 5381;
    for &b in name {
        h = h.wrapping_mul(33).wrapping_add(b as u32);
    }
    h
}

/// RAII guard restoring `OP_TLSADDR` ops rewritten for ELF Local-Exec TLS back to their original `ModuleBuf` form.
struct TlsRestoreGuard<'a> {
    m: &'a mut ModuleBuf,
    saved: Vec<(usize, Op)>,
}

impl<'a> TlsRestoreGuard<'a> {
    fn lower_local_exec(m: &'a mut ModuleBuf, arch: ElfArch, tdata_size: u32, tbss_size: u32) -> Self {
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
        TlsRestoreGuard { m, saved }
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

struct StrTab {
    bytes: Vec<u8>,
    index: FxMap<String, u32>,
}

impl StrTab {
    fn new() -> Self {
        Self { bytes: vec![0], index: FxMap::default() }
    }

    fn add(&mut self, s: &str) -> u32 {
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
struct LiveFn {
    start_op: u32,
    end_op: u32,
    has_pads: bool,
    /// Prologue opcode (`OP_PROLOGUE`) used to select DWARF CFI rules.
    prologue: Op,
    /// Offset of this function's LSDA inside `.gcc_except_table` (`u32::MAX` if none).
    lsda_off: u32,
}

/// DWARF CFI instructions for one AArch64 `OP_PROLOGUE` op.
fn aarch64_cfi_for_prologue(op: Op) -> &'static [u8] {
    // Code alignment factor = 4 (1 unit = 1 instruction = 4 B), data alignment factor = -8.
    // DW_CFA_advance_loc(n) = 0x40 | n; DW_CFA_def_cfa(reg, off) = [0x0c, reg, off];
    // DW_CFA_offset(reg, fact) = [0x80 | reg, fact] -> saved at CFA - 8 * fact.
    const FRAMELESS: &[u8] = &[];
    const STD_FRAME: &[u8] = &[
        0x42, // advance_loc 2 (8 B: after stp x29,x30 + mov x29,sp)
        0x0c, 29, 16, // def_cfa x29 + 16
        0x80 | 30, 1, // x30 at CFA - 8
        0x80 | 29, 2, // x29 at CFA - 16
    ];
    const FRAME_1P_SMALL: &[u8] = &[
        0x44, // advance_loc 4 (16 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4,
    ];
    const FRAME_1P_BIG: &[u8] = &[
        0x45, // advance_loc 5 (20 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4,
    ];
    const FRAME_2P_SMALL: &[u8] = &[
        0x45, // advance_loc 5 (20 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4, 0x80 | 21, 5, 0x80 | 22, 6,
    ];
    const FRAME_2P_BIG: &[u8] = &[
        0x46, // advance_loc 6 (24 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4, 0x80 | 21, 5, 0x80 | 22, 6,
    ];
    const FRAME_3P_SMALL: &[u8] = &[
        0x46, // advance_loc 6 (24 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4, 0x80 | 21, 5, 0x80 | 22, 6,
        0x80 | 23, 7, 0x80 | 24, 8,
    ];
    const FRAME_3P_BIG: &[u8] = &[
        0x47, // advance_loc 7 (28 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4, 0x80 | 21, 5, 0x80 | 22, 6,
        0x80 | 23, 7, 0x80 | 24, 8,
    ];
    const FRAME_4P_SMALL: &[u8] = &[
        0x47, // advance_loc 7 (28 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4, 0x80 | 21, 5, 0x80 | 22, 6,
        0x80 | 23, 7, 0x80 | 24, 8, 0x80 | 25, 9, 0x80 | 26, 10,
    ];
    const FRAME_4P_BIG: &[u8] = &[
        0x48, // advance_loc 8 (32 B)
        0x0c, 29, 16, 0x80 | 30, 1, 0x80 | 29, 2, 0x80 | 19, 3, 0x80 | 20, 4, 0x80 | 21, 5, 0x80 | 22, 6,
        0x80 | 23, 7, 0x80 | 24, 8, 0x80 | 25, 9, 0x80 | 26, 10,
    ];
    if op.code != OP_PROLOGUE {
        return FRAMELESS;
    }
    let sub = op.flags & 7;
    match (op.ty, sub) {
        (TY_I64, 4) => FRAMELESS,
        (TY_I64, 5) => FRAME_1P_SMALL,
        (TY_I64, 6) => FRAME_2P_SMALL,
        (TY_I64, 7) => FRAME_2P_BIG,
        (TY_PTR, 3) => FRAME_1P_BIG,
        (TY_PTR, 4) => FRAME_3P_BIG,
        (TY_PTR, 5) => FRAME_3P_SMALL,
        (TY_PTR, 6) => FRAME_4P_SMALL,
        (TY_PTR, 7) => FRAME_4P_BIG,
        _ => STD_FRAME,
    }
}

/// Build CIE 0 (plain `"zR"`) and optional CIE 1 (`"zPLR"` with personality) in `.eh_frame`.
/// Returns `(bytes, cie1_off, pers_rel_field_off)` where `pers_rel_field_off` is the offset of the `i32`
/// personality pcrel pointer inside `bytes` (`0` if no CIE 1).
fn build_cies(has_personality: bool) -> (Vec<u8>, u32, u32) {
    let mut b = Vec::with_capacity(64);
    // CIE 0: "zR"
    let c0_start = b.len();
    b.extend_from_slice(&0u32.to_le_bytes()); // length placeholder
    b.extend_from_slice(&0u32.to_le_bytes()); // CIE_id = 0
    b.push(1); // version = 1
    b.extend_from_slice(b"zR\0");
    b.push(4); // code_alignment_factor = 4
    b.push(0x78); // data_alignment_factor = -8 (SLEB128)
    b.push(30); // return_address_register = x30
    b.push(1); // aug_data_len = 1
    b.push(0x1B); // FDE encoding: DW_EH_PE_pcrel | DW_EH_PE_sdata4
    b.extend_from_slice(&[0x0c, 31, 0]); // DW_CFA_def_cfa(sp, 0)
    while (b.len() - c0_start) % 8 != 0 {
        b.push(0); // DW_CFA_nop
    }
    let len0 = (b.len() - c0_start - 4) as u32;
    b[c0_start..c0_start + 4].copy_from_slice(&len0.to_le_bytes());

    if !has_personality {
        return (b, 0, 0);
    }

    // CIE 1: "zPLR"
    let c1_start = b.len();
    b.extend_from_slice(&0u32.to_le_bytes()); // length placeholder
    b.extend_from_slice(&0u32.to_le_bytes()); // CIE_id = 0
    b.push(1); // version = 1
    b.extend_from_slice(b"zPLR\0");
    b.push(4); // code_alignment_factor = 4
    b.push(0x78); // data_alignment_factor = -8
    b.push(30); // return_address_register = x30
    b.push(7); // aug_data_len = 1 (pers_enc) + 4 (pers_ptr) + 1 (lsda_enc) + 1 (fde_enc)
    b.push(0x1B); // pers_enc: DW_EH_PE_pcrel | DW_EH_PE_sdata4
    let pers_field_off = b.len() as u32;
    b.extend_from_slice(&0i32.to_le_bytes()); // pers_ptr patched once layout is known
    b.push(0x1B); // lsda_enc: DW_EH_PE_pcrel | DW_EH_PE_sdata4
    b.push(0x1B); // fde_enc: DW_EH_PE_pcrel | DW_EH_PE_sdata4
    b.extend_from_slice(&[0x0c, 31, 0]); // DW_CFA_def_cfa(sp, 0)
    while (b.len() - c1_start) % 8 != 0 {
        b.push(0);
    }
    let len1 = (b.len() - c1_start - 4) as u32;
    b[c1_start..c1_start + 4].copy_from_slice(&len1.to_le_bytes());
    (b, c1_start as u32, pers_field_off)
}

/// Exact byte length of one FDE (total record length aligned to 8 bytes, including its 4-byte length field).
fn fde_byte_len(cfi: &[u8], has_lsda: bool) -> usize {
    // 4 (length) + 4 (cie_ptr) + 4 (pc_begin) + 4 (pc_range) + 1 (aug_len) + (4 if lsda) + cfi.len()
    let raw = 4 + 4 + 4 + 4 + 1 + if has_lsda { 4 } else { 0 } + cfi.len();
    align_up(raw as u64, 8) as usize
}

fn patch_adrp(base: u32, target_vm: u64, pc: u64) -> Result<u32, String> {
    let pg = ((target_vm >> 12) as i64).wrapping_sub((pc >> 12) as i64);
    if !(-(1 << 20)..(1 << 20)).contains(&pg) {
        return Err(format!("ELF _start adrp out of range: target={target_vm:#x} pc={pc:#x}"));
    }
    Ok(base | (((pg & 3) as u32) << 29) | ((((pg >> 2) & 0x7FFFF) as u32) << 5))
}

/// Emit the 64-byte (16-word) AArch64 `_start` CRT entry stub at `stub_vaddr` calling `__libc_start_main` via GOT.
fn emit_aarch64_start_stub(stub_vaddr: u64, main_vaddr: u64, lsm_got_vaddr: u64) -> Result<[u32; 16], String> {
    let adrp_main = patch_adrp(0x9000_0000, main_vaddr, stub_vaddr + 32)?;
    let add_main = 0x9100_0000 | (((main_vaddr & 0xFFF) as u32) << 10);
    let adrp_got = patch_adrp(0x9000_0010, lsm_got_vaddr, stub_vaddr + 40)?;
    let ldr_got = 0xF940_0210 | ((((lsm_got_vaddr & 0xFFF) >> 3) as u32) << 10);
    Ok([
        0xD280_001D, // mov  x29, #0
        0xD280_001E, // mov  x30, #0
        0xAA00_03E5, // mov  x5, x0        (rtld_fini)
        0xF940_03E1, // ldr  x1, [sp]      (argc)
        0x9100_23E2, // add  x2, sp, #8    (argv)
        0x9100_03E6, // mov  x6, sp        (stack_end)
        0xD280_0003, // mov  x3, #0        (init = NULL)
        0xD280_0004, // mov  x4, #0        (fini = NULL)
        adrp_main,   // adrp x0, main
        add_main,    // add  x0, x0, #:lo12:main
        adrp_got,    // adrp x16, GOT[__libc_start_main]
        ldr_got,     // ldr  x16, [x16, #:lo12:GOT[__libc_start_main]]
        0xD63F_0200, // blr  x16
        0xD420_0020, // brk  #1
        0xD503_201F, // nop
        0xD503_201F, // nop
    ])
}

/// Emit the 64-byte x86_64 `_start` CRT entry stub at `stub_vaddr` calling `__libc_start_main` via GOT.
fn emit_x86_64_start_stub(stub_vaddr: u64, main_vaddr: u64, lsm_got_vaddr: u64) -> Result<[u8; 64], String> {
    let mut b = [0x90u8; 64]; // padded with NOP
    let mut p = 0usize;
    let push = |b: &mut [u8; 64], p: &mut usize, s: &[u8]| {
        b[*p..*p + s.len()].copy_from_slice(s);
        *p += s.len();
    };
    push(&mut b, &mut p, &[0x31, 0xED]); // xor ebp, ebp
    push(&mut b, &mut p, &[0x49, 0x89, 0xD1]); // mov r9, rdx (rtld_fini)
    push(&mut b, &mut p, &[0x5E]); // pop rsi (argc)
    push(&mut b, &mut p, &[0x48, 0x89, 0xE2]); // mov rdx, rsp (argv)
    push(&mut b, &mut p, &[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
    push(&mut b, &mut p, &[0x50]); // push rax (16B alignment)
    push(&mut b, &mut p, &[0x54]); // push rsp (stack_end = arg7)
    push(&mut b, &mut p, &[0x31, 0xC9]); // xor ecx, ecx (init = NULL)
    push(&mut b, &mut p, &[0x45, 0x31, 0xC0]); // xor r8d, r8d (fini = NULL)
    // lea rdi, [rip + rel32(main)]
    push(&mut b, &mut p, &[0x48, 0x8D, 0x3D]);
    let rel_main = (main_vaddr as i64).wrapping_sub((stub_vaddr + p as u64 + 4) as i64);
    if rel_main < i32::MIN as i64 || rel_main > i32::MAX as i64 {
        return Err(format!("ELF x86_64 _start main out of rel32 range: {rel_main}"));
    }
    push(&mut b, &mut p, &(rel_main as i32).to_le_bytes());
    // call qword ptr [rip + rel32(GOT[__libc_start_main])]
    push(&mut b, &mut p, &[0xFF, 0x15]);
    let rel_got = (lsm_got_vaddr as i64).wrapping_sub((stub_vaddr + p as u64 + 4) as i64);
    if rel_got < i32::MIN as i64 || rel_got > i32::MAX as i64 {
        return Err(format!("ELF x86_64 _start GOT out of rel32 range: {rel_got}"));
    }
    push(&mut b, &mut p, &(rel_got as i32).to_le_bytes());
    push(&mut b, &mut p, &[0x0F, 0x0B]); // ud2
    debug_assert!(p <= 64);
    Ok(b)
}

/// Emit the 80-byte (20-word) AArch64 self-relocating `_start` trampoline for zero-`PT_INTERP` static-PIE (`ET_DYN`).
/// Computes `load_bias` via PC-relative `adrp x9, #0`, applies all `n_relative` `R_AARCH64_RELATIVE` entries in
/// `.rela.dyn` (`*(load_bias + r_offset) = load_bias + r_addend`), and tail-jumps to `load_bias + real_entry`
/// while preserving `sp` and `x0` untouched. Pure instructions (zero data literals in `.text`).
fn emit_aarch64_static_pie_stub(
    stub_vaddr: u64,
    rela_vaddr: u64,
    n_relative: u64,
    real_entry: u64,
) -> Result<[u32; 20], String> {
    if n_relative > u32::MAX as u64 {
        return Err(format!("ELF static-PIE n_relative exceeds u32: {n_relative}"));
    }
    let adrp_bias = patch_adrp(0x9000_0009, 0, stub_vaddr)?; // x9 = load_bias (runtime(0))
    let adrp_rela = patch_adrp(0x9000_000A, rela_vaddr, stub_vaddr + 4)?;
    let add_rela = 0x9100_014A | (((rela_vaddr & 0xFFF) as u32) << 10);
    let movz_cnt = 0xD280_000B | (((n_relative & 0xFFFF) as u32) << 5);
    let movk_cnt = 0xF2A0_000B | ((((n_relative >> 16) & 0xFFFF) as u32) << 5);
    let adrp_ent = patch_adrp(0x9000_000A, real_entry, stub_vaddr + 56)?;
    let add_ent = 0x9100_014A | (((real_entry & 0xFFF) as u32) << 10);
    Ok([
        adrp_bias,   // +0:  adrp x9, #0               (x9 = load_bias)
        adrp_rela,   // +4:  adrp x10, rela_vaddr
        add_rela,    // +8:  add  x10, x10, #:lo12:rela_vaddr
        movz_cnt,    // +12: movz x11, #(n_rel & 0xFFFF)
        movk_cnt,    // +16: movk x11, #(n_rel >> 16), lsl #16
        0xB400_012B, // +20: cbz  x11, +36             (-> +56 done)
        0xF940_014C, // +24: ldr  x12, [x10, #0]       (r_offset)
        0xF940_094D, // +28: ldr  x13, [x10, #16]      (r_addend)
        0x8B09_018C, // +32: add  x12, x12, x9         (load_bias + r_offset)
        0x8B09_01AD, // +36: add  x13, x13, x9         (load_bias + r_addend)
        0xF900_018D, // +40: str  x13, [x12]           (*(u64*)slot = target)
        0x9100_614A, // +44: add  x10, x10, #24        (next Elf64_Rela)
        0xD100_056B, // +48: sub  x11, x11, #1
        0xB5FF_FF2B, // +52: cbnz x11, -28             (-> +24 loop)
        adrp_ent,    // +56: adrp x10, real_entry
        add_ent,     // +60: add  x10, x10, #:lo12:real_entry
        0xD61F_0140, // +64: br   x10                  (tail-jump to real _start/main)
        0xD503_201F, // +68: nop
        0xD503_201F, // +72: nop
        0xD503_201F, // +76: nop
    ])
}

/// Emit the 80-byte x86_64 self-relocating `_start` trampoline for zero-`PT_INTERP` static-PIE (`ET_DYN`).
/// Computes `load_bias` via RIP-relative `lea r9, [rip - (stub_vaddr + 7)]`, applies all `n_relative`
/// `R_X86_64_RELATIVE` entries in `.rela.dyn`, and tail-jumps to `load_bias + real_entry` while preserving
/// `rsp` and `rdx` untouched. Pure instructions (zero data literals in `.text`).
fn emit_x86_64_static_pie_stub(
    stub_vaddr: u64,
    rela_vaddr: u64,
    n_relative: u64,
    real_entry: u64,
) -> Result<[u8; 80], String> {
    if n_relative > u32::MAX as u64 {
        return Err(format!("ELF static-PIE n_relative exceeds u32: {n_relative}"));
    }
    let mut b = [0x90u8; 80];
    let mut p = 0usize;
    let push = |b: &mut [u8; 80], p: &mut usize, s: &[u8]| {
        b[*p..*p + s.len()].copy_from_slice(s);
        *p += s.len();
    };
    let check_rel32 = |target: u64, next_pc: u64, what: &str| -> Result<[u8; 4], String> {
        let rel = (target as i64).wrapping_sub(next_pc as i64);
        if rel < i32::MIN as i64 || rel > i32::MAX as i64 {
            return Err(format!("ELF x86_64 static-PIE {what} out of rel32 range: {rel}"));
        }
        Ok((rel as i32).to_le_bytes())
    };
    // +0 (7B): lea r9, [rip + rel32(0)] -> r9 = load_bias
    push(&mut b, &mut p, &[0x4C, 0x8D, 0x0D]);
    let rel_bias = check_rel32(0, stub_vaddr + p as u64 + 4, "load_bias")?;
    push(&mut b, &mut p, &rel_bias);
    // +7 (7B): lea r10, [rip + rel32(rela_vaddr)] -> r10 = &rela[0]
    push(&mut b, &mut p, &[0x4C, 0x8D, 0x15]);
    let rel_rela = check_rel32(rela_vaddr, stub_vaddr + p as u64 + 4, "rela")?;
    push(&mut b, &mut p, &rel_rela);
    // +14 (5B): mov ecx, n_relative as u32 (zero-extends to rcx)
    push(&mut b, &mut p, &[0xB9]);
    push(&mut b, &mut p, &(n_relative as u32).to_le_bytes());
    // +19 (3B): test rcx, rcx
    push(&mut b, &mut p, &[0x48, 0x85, 0xC9]);
    // +22 (2B): jz done (patched once done offset is known)
    let jz_off = p;
    push(&mut b, &mut p, &[0x74, 0x00]);
    // +24: loop
    let loop_off = p;
    push(&mut b, &mut p, &[0x49, 0x8B, 0x02]); // mov rax, [r10] (r_offset)
    push(&mut b, &mut p, &[0x4D, 0x8B, 0x42, 0x10]); // mov r8, [r10 + 16] (r_addend)
    push(&mut b, &mut p, &[0x4D, 0x01, 0xC8]); // add r8, r9 (load_bias + r_addend)
    push(&mut b, &mut p, &[0x4D, 0x89, 0x04, 0x01]); // mov [r9 + rax], r8
    push(&mut b, &mut p, &[0x49, 0x83, 0xC2, 0x18]); // add r10, 24
    push(&mut b, &mut p, &[0x48, 0xFF, 0xC9]); // dec rcx
    let jnz_rel = (loop_off as isize) - ((p + 2) as isize);
    push(&mut b, &mut p, &[0x75, jnz_rel as u8]); // jnz loop
    // done:
    let done_off = p;
    b[jz_off + 1] = (done_off - (jz_off + 2)) as u8;
    // jmp rel32(real_entry)
    push(&mut b, &mut p, &[0xE9]);
    let rel_ent = check_rel32(real_entry, stub_vaddr + p as u64 + 4, "real_entry")?;
    push(&mut b, &mut p, &rel_ent);
    debug_assert_eq!(p, 52);
    Ok(b)
}

/// Whether `name` should be satisfied by a local `.text` unwind stub on `LinuxMusl` (where Ubuntu's dynamic
/// `musl` `libc.so` does not provide `_Unwind_*` and loading glibc's `libgcc_s.so.1` would crash musl).
fn is_musl_unwind_stub(kind: ElfKind, name: &str) -> bool {
    kind == ElfKind::LinuxMusl && name.starts_with("_Unwind_")
}

/// Byte offset inside the 32-byte local `_Unwind_*` stub block for `name`.
/// - `+0`: returns `_URC_END_OF_STACK` (`5`)
/// - `+8`: returns `0` / no-op
/// - `+16`: traps (`brk #1` / `ud2`)
fn musl_unwind_stub_off(name: &str) -> u64 {
    match name {
        "_Unwind_Backtrace"
        | "_Unwind_RaiseException"
        | "_Unwind_ForcedUnwind"
        | "_Unwind_Resume_or_Rethrow" => 0,
        "_Unwind_Resume" => 16,
        _ => 8,
    }
}

fn emit_aarch64_musl_unwind_stubs() -> [u32; 8] {
    [
        0x5280_00A0, // +0:  mov w0, #5 (_URC_END_OF_STACK)
        0xD65F_03C0, // +4:  ret
        0x5280_0000, // +8:  mov w0, #0
        0xD65F_03C0, // +12: ret
        0xD420_0020, // +16: brk #1 (_Unwind_Resume)
        0xD503_201F, // +20: nop
        0xD503_201F, // +24: nop
        0xD503_201F, // +28: nop
    ]
}

fn emit_x86_64_musl_unwind_stubs() -> [u8; 32] {
    let mut b = [0x90u8; 32];
    // +0: mov eax, 5; ret
    b[0..6].copy_from_slice(&[0xB8, 0x05, 0x00, 0x00, 0x00, 0xC3]);
    // +8: xor eax, eax; ret
    b[8..11].copy_from_slice(&[0x31, 0xC0, 0xC3]);
    // +16: ud2
    b[16..18].copy_from_slice(&[0x0F, 0x0B]);
    b
}

#[derive(Clone, Copy)]
struct Phdr {
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_paddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
}

impl Phdr {
    fn write(&self, dst: &mut [u8]) {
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
struct Shdr {
    sh_name: u32,
    sh_type: u32,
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
    fn null() -> Self {
        Self {
            sh_name: 0,
            sh_type: SHT_NULL,
            sh_flags: 0,
            sh_addr: 0,
            sh_offset: 0,
            sh_size: 0,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 0,
            sh_entsize: 0,
        }
    }

    fn write(&self, dst: &mut [u8]) {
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

fn write_sym(dst: &mut [u8], name: u32, bind: u8, typ: u8, shndx: u16, value: u64, size: u64) {
    dst[0..4].copy_from_slice(&name.to_le_bytes());
    dst[4] = (bind << 4) | (typ & 0xF);
    dst[5] = 0; // STV_DEFAULT
    dst[6..8].copy_from_slice(&shndx.to_le_bytes());
    dst[8..16].copy_from_slice(&value.to_le_bytes());
    dst[16..24].copy_from_slice(&size.to_le_bytes());
}

fn write_rela(dst: &mut [u8], offset: u64, sym: u32, rtype: u64, addend: i64) {
    dst[0..8].copy_from_slice(&offset.to_le_bytes());
    dst[8..16].copy_from_slice(&(((sym as u64) << 32) | rtype).to_le_bytes());
    dst[16..24].copy_from_slice(&addend.to_le_bytes());
}

fn write_dyn(dst: &mut [u8], tag: u64, val: u64) {
    dst[0..8].copy_from_slice(&tag.to_le_bytes());
    dst[8..16].copy_from_slice(&val.to_le_bytes());
}

fn collect_live_relocs(m: &ModuleBuf, funcs: Option<&Funcs>) -> (Vec<Reloc>, Vec<Reloc>) {
    let items = &m.data_items;
    let item_live = funcs.map_or(&[][..], |f| &f.item_live[..]);
    let prune_items = !items.is_empty() && item_live.len() == items.len();
    let item_dead = |o: u32| -> bool {
        if !prune_items {
            return false;
        }
        let Some(i) = items.partition_point(|x| x.0 <= o).checked_sub(1) else {
            return false;
        };
        o < items[i].0 + items[i].1 && !item_live[i]
    };
    let vfe_dead = funcs.map_or(&[][..], |f| &f.vfe_dead[..]);
    let vfe_pruned = |r: &Reloc| {
        !vfe_dead.is_empty() && matches!(r.target, RelocTarget::Func(_)) && vfe_dead.binary_search(&r.at).is_ok()
    };
    let mut data_relocs: Vec<Reloc> =
        m.relocs.iter().copied().filter(|r| !item_dead(r.at) && !vfe_pruned(r)).collect();
    data_relocs.sort_unstable_by_key(|r| r.at);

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
    tdata_relocs.sort_unstable_by_key(|r| r.at);
    (data_relocs, tdata_relocs)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum DynExport {
    Func(u32),
    Data(u32),
}

fn compile_inner(
    m: &mut ModuleBuf,
    cfg: ElfConfig,
    out_path: Option<&Path>,
    mut gpu: Option<&mut MetalContext>,
) -> Result<(Option<Vec<u8>>, CpuTimes), CompileError> {
    let is_shared = cfg.kind.is_shared();
    check_ids_opt(m, !is_shared).map_err(CompileError::Other)?;

    let t_all = Instant::now();
    let mut tm = CpuTimes::default();
    let pool = shared_pool();
    let is_dyn = cfg.kind.is_dynamic();
    let is_x86 = cfg.arch == ElfArch::X86_64;
    // 64 KiB segment alignment for ARM64 Linux PIE/SO (4K/16K/64K kernels); 4 KiB for x86_64 Linux & bare-metal.
    let seg_align: u64 = if is_dyn && !is_x86 { 0x1_0000 } else { 0x1000 };
    let base_vaddr: u64 = if is_dyn { 0 } else { cfg.base_vaddr };

    // 1. Dead-stripping (runs BEFORE OP_TLSADDR lowering so REF_TLV indices are intact).
    let t = Instant::now();
    let owned_funcs = (cfg.dead_strip && m.strip_plan.is_none()).then(|| Funcs::reachable(m));
    tm.strip_ms = t.elapsed().as_secs_f64() * 1e3;

    let tdata_size = align16(m.tdata.len() as u32);
    let tbss_size = align16(m.tbss_len);
    let has_tls = !m.tlvs.is_empty() || tdata_size > 0 || tbss_size > 0;

    // 2. Lower Darwin OP_TLSADDR (flags=0, a=tlv_idx) -> Linux Local-Exec OP_TLSADDR (flags=1/2, a=tpoff).
    let tls_guard = TlsRestoreGuard::lower_local_exec(m, cfg.arch, tdata_size, tbss_size);
    let m: &ModuleBuf = tls_guard.m;
    let fr: Option<&Funcs> = if cfg.dead_strip { owned_funcs.as_ref().or(m.strip_plan.as_deref()) } else { None };
    if let Some(f) = fr {
        tm.funcs = f.starts.len();
        tm.kept_funcs = f.live.iter().filter(|&&l| l).count();
    }

    // 3. Measure & place code (AArch64 via CpuBackend, or x86_64 via Metal GPU / CPU twin).
    let t = Instant::now();
    let be = CpuBackend::new().dead_strip(cfg.dead_strip);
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
    let far_calls = arm_plan.as_ref().is_some_and(|p| p.far_calls);
    tm.measure_scan_ms = t.elapsed().as_secs_f64() * 1e3;

    let ops = m.ops();
    let n_ops = ops.len();
    let ffo = &m.func_first_op.as_slice()[..m.n_funcs];
    let blocks = &m.block_first_op.as_slice()[..m.n_blocks];

    // 4. Enumerate live functions in ascending op order + collect live imports & live exports.
    let mut live_fns: Vec<LiveFn> = Vec::new();
    let mut live_imp = vec![false; m.imports.len()];
    let mark_imports = |slice: &[Op], live_imp: &mut [bool]| {
        for op in slice {
            let is_imp = op.code == OP_CALLEXT || (op.code == OP_GLOBALADDR && (op.flags & 7) == 2);
            if is_imp && (op.a as usize) < live_imp.len() {
                live_imp[op.a as usize] = true;
            }
        }
    };

    if let Some(fs) = fr {
        let pre = fs.starts.first().map_or(n_ops, |&s| (s as usize).min(n_ops));
        mark_imports(&ops[..pre], &mut live_imp);
        for r in 0..fs.starts.len() {
            if !fs.live[r] {
                continue;
            }
            let s = fs.starts[r];
            let e = fs.end(r, n_ops);
            mark_imports(&ops[s as usize..e as usize], &mut live_imp);
            live_fns.push(LiveFn {
                start_op: s,
                end_op: e,
                has_pads: fs.pads[r],
                prologue: ops[s as usize],
                lsda_off: u32::MAX,
            });
        }
    } else {
        let (starts, pads) = crate::unwind::functions(ops);
        mark_imports(ops, &mut live_imp);
        for (r, &s) in starts.iter().enumerate() {
            let e = starts.get(r + 1).copied().unwrap_or(n_ops as u32);
            live_fns.push(LiveFn {
                start_op: s,
                end_op: e,
                has_pads: pads[r],
                prologue: ops[s as usize],
                lsda_off: u32::MAX,
            });
        }
    }

    // 5. Build GCC LSDAs (`.gcc_except_table`) + DWARF CIEs & FDE sizing (`.eh_frame` + `.eh_frame_hdr`).
    let t_img = Instant::now();
    let has_pers = m.personality.is_some();
    let mut gcc_except_tab: Vec<u8> = Vec::new();
    let mut lsda_recs: Vec<[u32; 4]> = Vec::new();
    if has_pers {
        let mut sites = Vec::new();
        let n_live = live_fns.len();
        for idx in 0..n_live {
            if !live_fns[idx].has_pads {
                continue;
            }
            let start_op = live_fns[idx].start_op;
            let end_op = live_fns[idx].end_op;
            // End op in packed `.text` is the start of the next *live* function (or `n_ops` for the last live function)
            // so `op_byte(end_ref)` never reads a dead op's uninitialized `kept_off` entry.
            let end_ref = live_fns.get(idx + 1).map_or(n_ops as u32, |next| next.start_op);
            let min_byte_bound = if let Some(p) = &x86_plan {
                let s_b = p.op_byte_off.get(start_op as usize).copied().unwrap_or(p.total_bytes);
                let e_b = p.op_byte_off.get(end_ref as usize).copied().unwrap_or(p.total_bytes);
                e_b.saturating_sub(s_b) as u64
            } else {
                0
            };
            live_fns[idx].lsda_off = gcc_except_tab.len() as u32;
            if let Some(bad) = push_lsda_bounded(
                ops,
                blocks,
                start_op,
                end_op,
                end_ref,
                far_calls,
                min_byte_bound,
                &mut sites,
                &mut gcc_except_tab,
                &mut lsda_recs,
            ) {
                return Err(CompileError::Other(format!(
                    "codegen error at op {bad}: landing pad names a block that does not exist"
                )));
            }
        }
    }

    let (cie_bytes, cie1_off, pers_field_off) = if is_x86 { build_x86_cies(has_pers) } else { build_cies(has_pers) };
    let mut eh_frame_size = cie_bytes.len();
    let mut fde_offs: Vec<u32> = Vec::with_capacity(live_fns.len());
    for lf in &live_fns {
        fde_offs.push(eh_frame_size as u32);
        let has_lsda = has_pers && lf.lsda_off != u32::MAX;
        eh_frame_size += if is_x86 {
            x86_fde_len(x86_cfi_for_prologue(lf.prologue), has_lsda)
        } else {
            fde_byte_len(aarch64_cfi_for_prologue(lf.prologue), has_lsda)
        };
    }
    eh_frame_size += 4; // 0-length terminator
    let eh_frame_hdr_size = if live_fns.is_empty() { 0usize } else { 12 + 8 * live_fns.len() };

    // 6. Optional in-memory `.a`/`.o` static archive linking (`0.00 ms` when `m.static_archives` is empty)
    //    + dynamic tables (`.interp`, `.dynstr`, `.dynsym`, `.gnu.hash`, `.rela.dyn`, `.dynamic`, `.got`).
    let (data_relocs, tdata_relocs) = collect_live_relocs(m, fr);

    // Collect live exported functions & statics (used by `.dynsym`, `.gnu.hash`, `.symtab`, and `elf_link`).
    let mut live_exports: Vec<(&str, DynExport)> = Vec::new();
    if is_dyn || !m.static_archives.is_empty() {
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
                live_exports.push((name.as_str(), DynExport::Func(*f)));
            }
        }
        for &(ref name, off) in &m.data_exports {
            if !name.is_empty() && !name.contains('\0') && (off as usize) <= m.data.len() {
                live_exports.push((name.as_str(), DynExport::Data(off)));
            }
        }
        live_exports.sort_unstable_by_key(|x| x.0);
        live_exports.dedup_by_key(|x| x.0);
    }

    let linked: LinkedArchives = if !m.static_archives.is_empty() {
        let mut init_needs: Vec<String> = Vec::new();
        for (i, name) in m.imports.iter().enumerate() {
            if live_imp[i] && !name.is_empty() && name != "__tlv_bootstrap" {
                init_needs.push(name.clone());
            }
        }
        if cfg.static_pie && !is_shared && is_dyn {
            init_needs.push("_start".to_string());
        }
        let mut concorde_def: FxSet<String> = live_exports.iter().map(|&(n, _)| n.to_string()).collect();
        if !is_shared && (m.entry_func as usize) < m.n_funcs {
            concorde_def.insert("main".to_string());
        }
        link_archives(&m.static_archives, cfg.arch, &init_needs, &concorde_def).map_err(CompileError::Other)?
    } else {
        LinkedArchives::default()
    };
    let has_linked = !linked.is_empty();

    let mut dynstr = StrTab::new();
    // Map GOT slot index `i` -> dynsym index (`0` if unused/dead or statically resolved by `elf_link`).
    let mut got_dynsym: Vec<u32> = vec![0; m.imports.len()];
    // GOT slots resolved statically to a linked `.a`, Concorde export, `__dso_handle`, or musl `_Unwind_*` stub.
    let mut got_static: Vec<(usize, String)> = Vec::new();
    let mut got_slot_of: FxMap<String, usize> = FxMap::default();
    let mut imp_sym_names: Vec<u32> = Vec::new(); // dynstr offsets for undefined dynsym entries `1..`
    let mut lsm_got_slot: usize = 0;
    let mut got_slots: usize = m.imports.len();
    let mut needed_offs: Vec<u32> = Vec::new();
    let mut soname_off: u32 = 0;
    let mut need_dso_handle = false;
    let mut need_musl_unwind_stubs = false;
    let mut musl_unwind_linked_syms: Vec<String> = Vec::new();

    // Resolve `m.imports` against `linked`, local `__dso_handle`, and musl `_Unwind_*` stubs first
    // so locally-satisfied imports never enter `.dynsym`.
    let mut name_to_dynsym: FxMap<String, u32> = FxMap::default();
    let mut lsm_existing_slot: Option<usize> = None;
    for (i, name) in m.imports.iter().enumerate() {
        if !live_imp[i] || name.is_empty() || name == "__tlv_bootstrap" {
            continue;
        }
        got_slot_of.entry(name.clone()).or_insert(i);
        if linked.defined.contains_key(name) {
            got_static.push((i, name.clone()));
            continue;
        }
        if name == "__dso_handle" {
            need_dso_handle = true;
            got_static.push((i, name.clone()));
            continue;
        }
        if is_musl_unwind_stub(cfg.kind, name) {
            need_musl_unwind_stubs = true;
            got_static.push((i, name.clone()));
            continue;
        }
        if is_dyn {
            if name == "__libc_start_main" && lsm_existing_slot.is_none() {
                lsm_existing_slot = Some(i);
            }
            let sym_idx = *name_to_dynsym.entry(name.clone()).or_insert_with(|| {
                let off = dynstr.add(name);
                imp_sym_names.push(off);
                imp_sym_names.len() as u32
            });
            got_dynsym[i] = sym_idx;
        }
    }
    // Allocate GOT slots for any symbols requested by linked `.o` members (`GOTPCREL` / `ADR_GOT_PAGE` / PLT).
    for name in &linked.got_syms {
        if got_slot_of.contains_key(name) {
            continue;
        }
        let slot = got_slots;
        got_slots += 1;
        got_dynsym.push(0);
        got_slot_of.insert(name.clone(), slot);
        if linked.defined.contains_key(name) || live_exports.iter().any(|&(n, _)| n == name.as_str()) {
            got_static.push((slot, name.clone()));
        } else if name == "__dso_handle" {
            need_dso_handle = true;
            got_static.push((slot, name.clone()));
        } else if is_musl_unwind_stub(cfg.kind, name) {
            need_musl_unwind_stubs = true;
            got_static.push((slot, name.clone()));
        } else if is_dyn {
            let sym_idx = *name_to_dynsym.entry(name.clone()).or_insert_with(|| {
                let off = dynstr.add(name);
                imp_sym_names.push(off);
                imp_sym_names.len() as u32
            });
            got_dynsym[slot] = sym_idx;
        }
    }
    // Any remaining undefined symbols pulled in by linked `.o` members that did not already get a GOT slot.
    for name in &linked.dyn_imports {
        if name == "__dso_handle" {
            need_dso_handle = true;
            continue;
        }
        if is_musl_unwind_stub(cfg.kind, name) {
            need_musl_unwind_stubs = true;
            musl_unwind_linked_syms.push(name.clone());
            continue;
        }
        if is_dyn && !name_to_dynsym.contains_key(name) {
            let off = dynstr.add(name);
            imp_sym_names.push(off);
            let sym_idx = imp_sym_names.len() as u32;
            name_to_dynsym.insert(name.clone(), sym_idx);
        }
    }

    // Static-PIE (`+crt-static`): emit zero-`PT_INTERP` `ET_DYN` when 0 dynamic imports remain.
    let effective_static_pie = is_dyn && !is_shared && cfg.static_pie && imp_sym_names.is_empty();
    let has_interp = is_dyn && !is_shared && !effective_static_pie;
    let has_crt_stub = has_interp;
    let has_got = is_dyn || has_linked || !got_static.is_empty();

    if is_dyn {
        if is_shared {
            let soname = out_path
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .unwrap_or("libconcorde.so");
            soname_off = dynstr.add(soname);
            if !imp_sym_names.is_empty() {
                for &lib in ElfKind::LinuxGnu.default_needed() {
                    needed_offs.push(dynstr.add(lib));
                }
            }
        } else if !effective_static_pie {
            for &lib in cfg.kind.default_needed() {
                needed_offs.push(dynstr.add(lib));
            }
        }
        if !effective_static_pie {
            for d in &m.dylibs {
                if !d.is_empty() && !d.ends_with(".dylib") && !d.contains("libSystem") {
                    needed_offs.push(dynstr.add(d));
                }
            }
        }
        // Ensure `__libc_start_main` has a GOT slot for our built-in `_start` CRT stub on dynamic executables.
        if has_crt_stub {
            if let Some(slot) = lsm_existing_slot {
                lsm_got_slot = slot;
            } else {
                lsm_got_slot = got_slots;
                got_slots += 1;
                let sym_idx = *name_to_dynsym.entry("__libc_start_main".to_string()).or_insert_with(|| {
                    let off = dynstr.add("__libc_start_main");
                    imp_sym_names.push(off);
                    imp_sym_names.len() as u32
                });
                got_dynsym.push(sym_idx);
            }
        }
    }

    // Build `.gnu.hash` structure (sorts `live_exports` by bucket).
    let symoffset = 1u32 + imp_sym_names.len() as u32;
    let gnu_nbuckets = if live_exports.is_empty() {
        1u32
    } else {
        (live_exports.len() as u32).next_power_of_two().max(1)
    };
    let mut export_entries: Vec<(u32, u32, u32, DynExport)> = Vec::with_capacity(live_exports.len());
    for &(name, kind) in &live_exports {
        let h = gnu_hash(name.as_bytes());
        let b = h % gnu_nbuckets;
        let off = dynstr.add(name);
        export_entries.push((b, h, off, kind));
    }
    export_entries.sort_by_key(|e| (e.0, e.3));

    let gnu_hash_size = if is_dyn {
        // header (16 B) + 1 u64 bloom (8 B) + nbuckets * 4 + chain * 4
        16 + 8 + 4 * gnu_nbuckets as usize + 4 * export_entries.len()
    } else {
        0
    };
    let n_dynsyms = if is_dyn { symoffset as usize + export_entries.len() } else { 0 };
    let dynsym_size = n_dynsyms * SYM_SIZE as usize;
    let dynstr_size = if is_dyn { dynstr.bytes.len() } else { 0 };

    let n_glob_dat = if is_dyn { got_dynsym.iter().filter(|&&s| s != 0).count() } else { 0 };
    let n_relative = if is_dyn {
        data_relocs.len()
            + tdata_relocs.len()
            + linked.n_data_relatives
            + usize::from(need_dso_handle)
            + got_static.len()
    } else {
        0
    };
    let n_relas = n_relative + n_glob_dat;
    let rela_size = n_relas * RELA_SIZE as usize;

    // Count dynamic entries for `.dynamic`.
    let n_dyn_entries = if is_dyn {
        needed_offs.len()
            + usize::from(soname_off != 0) // DT_SONAME
            + 5 // DT_GNU_HASH, DT_STRTAB, DT_SYMTAB, DT_STRSZ, DT_SYMENT
            + if n_relas > 0 { 3 } else { 0 } // DT_RELA, DT_RELASZ, DT_RELAENT
            + if n_relative > 0 { 1 } else { 0 } // DT_RELACOUNT
            + usize::from(!is_shared) // DT_FLAGS_1 (DF_1_PIE on executables only, never on `.so`!)
            + 1 // DT_NULL
    } else {
        0
    };
    let dynamic_size = n_dyn_entries * DYN_SIZE as usize;
    let got_size = if has_got { got_slots * 8 } else { 0 };

    // Count program headers ahead of time so Segment 0 offsets are exact.
    let n_phdrs: u64 = (if is_dyn { 1 } else { 0 }) // PT_PHDR
        + (if has_interp { 1 } else { 0 }) // PT_INTERP
        + 3 // PT_LOAD (RO, RX, RW)
        + (if is_dyn { 1 } else { 0 }) // PT_DYNAMIC
        + (if has_tls { 1 } else { 0 }) // PT_TLS
        + (if eh_frame_hdr_size > 0 { 1 } else { 0 }) // PT_GNU_EH_FRAME
        + 1; // PT_GNU_STACK

    // 7. Exact file & virtual address layout.
    // --- Segment 0 (PF_R): Ehdr + Phdr[] + dynamic RO metadata + .rodata (+ ext_rodata) + unwind tables ---
    let mut cur: u64 = EHDR_SIZE + n_phdrs * PHDR_SIZE;
    let interp_bytes = if has_interp { cfg.kind.interp(cfg.arch).unwrap_or(&[]) } else { &[] };
    let interp_off = cur;
    if !interp_bytes.is_empty() {
        cur += interp_bytes.len() as u64;
    }

    let gnu_hash_off = align_up(cur, 8);
    if is_dyn {
        cur = gnu_hash_off + gnu_hash_size as u64;
    }
    let dynsym_off = align_up(cur, 8);
    if is_dyn {
        cur = dynsym_off + dynsym_size as u64;
    }
    let dynstr_off = cur;
    if is_dyn {
        cur = dynstr_off + dynstr_size as u64;
    }
    let rela_off = align_up(cur, 8);
    if is_dyn && rela_size > 0 {
        cur = rela_off + rela_size as u64;
    }
    let rodata_off = align_up(cur, 16);
    let ext_rodata_off = align_up(rodata_off + m.rodata.len() as u64, 16);
    let rodata_size = if linked.rodata.is_empty() {
        m.rodata.len() as u64
    } else {
        (ext_rodata_off - rodata_off) + linked.rodata.len() as u64
    };
    cur = rodata_off + rodata_size;

    let eh_frame_hdr_off = align_up(cur, 4);
    cur = eh_frame_hdr_off + eh_frame_hdr_size as u64;

    let eh_frame_off = align_up(cur, 8);
    cur = eh_frame_off + eh_frame_size as u64;

    let gcc_except_off = align_up(cur, 4);
    let gcc_except_size = gcc_except_tab.len() as u64;
    cur = gcc_except_off + gcc_except_size;
    let seg0_filesz = cur;

    // --- Segment 1 (PF_R | PF_X): .text ([_start / static-PIE stub] + compiled code [+ musl unwind stubs] [+ ext_text]) ---
    let text_off = align_up(seg0_filesz, seg_align);
    let stub_bytes = if has_crt_stub {
        CRT_STUB_BYTES
    } else if effective_static_pie {
        STATIC_PIE_STUB_BYTES
    } else {
        0
    };
    let code_off = text_off + stub_bytes;
    let code_bytes = match (&arm_plan, &x86_plan) {
        (Some(p), _) => 4 * p.total_words as u64,
        (_, Some(p)) => p.total_bytes as u64,
        _ => 0,
    };
    let unwind_stubs_off = align_up(code_off + code_bytes, 16);
    let unwind_stubs_size = if need_musl_unwind_stubs { MUSL_UNWIND_STUB_BYTES } else { 0 };
    let ext_text_off = align_up(unwind_stubs_off + unwind_stubs_size, 16);
    let text_size = if !linked.text.is_empty() {
        (ext_text_off - text_off) + linked.text.len() as u64
    } else if need_musl_unwind_stubs {
        (unwind_stubs_off - text_off) + unwind_stubs_size
    } else {
        stub_bytes + code_bytes
    };

    // --- Segment 2 (PF_R | PF_W): .tdata + .dynamic + .got + .data (+ ext_data [+ __dso_handle]) [+ .bss] ---
    let rw_off = align_up(text_off + text_size, seg_align);
    let mut rw_cur = rw_off;

    let tdata_off = align_up(rw_cur, TLS_ALIGN as u64);
    if has_tls {
        rw_cur = tdata_off + tdata_size as u64;
    }
    let dynamic_off = align_up(rw_cur, 8);
    if is_dyn {
        rw_cur = dynamic_off + dynamic_size as u64;
    }
    let got_off = align_up(rw_cur, 8);
    if has_got {
        rw_cur = got_off + got_size as u64;
    }
    let data_off = align_up(rw_cur, 16);
    let ext_data_off = align_up(data_off + m.data.len() as u64, 16);
    let data_base_size = if linked.data.is_empty() {
        m.data.len() as u64
    } else {
        (ext_data_off - data_off) + linked.data.len() as u64
    };
    let dso_handle_off = align_up(data_base_size, 8);
    let data_size = if need_dso_handle { dso_handle_off + 8 } else { data_base_size };
    rw_cur = data_off + data_size;
    let rw_filesz = (rw_cur - rw_off).max(1);
    let bss_off = align_up(rw_cur, 16);
    let rw_memsz = if linked.bss_size > 0 { (bss_off - rw_off) + linked.bss_size } else { rw_filesz };

    // Virtual addresses (for PIE/SO, base_vaddr == 0 so vaddr == file_off!).
    let text_vaddr = base_vaddr + text_off;
    let code_vaddr = base_vaddr + code_off;
    let unwind_stubs_vaddr = base_vaddr + unwind_stubs_off;
    let ext_text_vaddr = base_vaddr + ext_text_off;
    let rodata_vaddr = base_vaddr + rodata_off;
    let ext_rodata_vaddr = base_vaddr + ext_rodata_off;
    let got_vaddr = base_vaddr + got_off;
    let data_vaddr = base_vaddr + data_off;
    let ext_data_vaddr = base_vaddr + ext_data_off;
    let dso_handle_vaddr = data_vaddr + dso_handle_off;
    let bss_vaddr = base_vaddr + bss_off;
    let tdata_vaddr = base_vaddr + tdata_off;
    let dynamic_vaddr = base_vaddr + dynamic_off;
    let eh_frame_hdr_vaddr = base_vaddr + eh_frame_hdr_off;
    let eh_frame_vaddr = base_vaddr + eh_frame_off;
    let gcc_except_vaddr = base_vaddr + gcc_except_off;

    // 8. Non-alloc metadata at end of file (`.symtab`, `.strtab`, `.shstrtab`, `Shdr[]`).
    // Plan `.symtab` + `.strtab` before allocating `out` so we allocate once.
    let mut shstrtab = StrTab::new();
    let mut strtab = StrTab::new();
    // Local symbols (one per live named function in code order): `(strtab_off, live_fn_idx)`
    let mut local_syms: Vec<(u32, usize)> = Vec::new();
    let mut global_syms: Vec<(u32, u64, u64)> = Vec::new(); // (strtab_off, value, size)
    let mut sym_exports: Vec<(u32, DynExport)> = Vec::new(); // (strtab_off, DynExport)

    if !cfg.strip_syms {
        let mut first_name: Vec<Option<&str>> = vec![None; live_fns.len()];
        // Map op_start -> live_fn index for O(log N) lookup.
        for (fid, &first) in ffo.iter().enumerate() {
            let Some(name) = m.names.get(fid) else { break };
            if name.is_empty() {
                continue;
            }
            if let Ok(idx) = live_fns.binary_search_by_key(&first, |lf| lf.start_op) {
                if first_name[idx].is_none() {
                    first_name[idx] = Some(name.as_ref());
                }
            }
        }
        for (idx, nm) in first_name.into_iter().enumerate() {
            if let Some(s) = nm {
                let off = strtab.add(s);
                local_syms.push((off, idx));
            }
        }
        if has_crt_stub {
            let off = strtab.add("_start");
            global_syms.push((off, text_vaddr, CRT_STUB_BYTES));
        } else if effective_static_pie {
            let sym_name =
                if linked.defined.contains_key("_start") { "_concorde_static_pie_start" } else { "_start" };
            let off = strtab.add(sym_name);
            global_syms.push((off, text_vaddr, STATIC_PIE_STUB_BYTES));
        }
        for &(name, kind) in &live_exports {
            let off = strtab.add(name);
            sym_exports.push((off, kind));
        }
    }

    let n_symtab = if cfg.strip_syms { 0 } else { 1 + local_syms.len() + global_syms.len() + sym_exports.len() };
    let symtab_first_global = if cfg.strip_syms { 0 } else { 1 + local_syms.len() as u32 };
    let symtab_off = align_up(rw_off + rw_filesz, 8);
    let symtab_size = n_symtab as u64 * SYM_SIZE;
    let strtab_off = symtab_off + symtab_size;
    let strtab_size = if cfg.strip_syms { 0 } else { strtab.bytes.len() as u64 };

    // Pre-register section header names to know exact `.shstrtab` size & section indices.
    let mut shdrs: Vec<Shdr> = Vec::with_capacity(20);
    shdrs.push(Shdr::null()); // [0]
    let mut add_shdr = |shdrs: &mut Vec<Shdr>, name: &str, mut s: Shdr| -> u32 {
        s.sh_name = shstrtab.add(name);
        let idx = shdrs.len() as u32;
        shdrs.push(s);
        idx
    };

    if has_interp {
        add_shdr(
            &mut shdrs,
            ".interp",
            Shdr {
                sh_name: 0,
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC,
                sh_addr: base_vaddr + interp_off,
                sh_offset: interp_off,
                sh_size: interp_bytes.len() as u64,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 1,
                sh_entsize: 0,
            },
        );
    }
    let gnu_hash_shndx = if is_dyn {
        add_shdr(
            &mut shdrs,
            ".gnu.hash",
            Shdr {
                sh_name: 0,
                sh_type: SHT_GNU_HASH,
                sh_flags: SHF_ALLOC,
                sh_addr: base_vaddr + gnu_hash_off,
                sh_offset: gnu_hash_off,
                sh_size: gnu_hash_size as u64,
                sh_link: 0, // patched below -> dynsym_shndx
                sh_info: 0,
                sh_addralign: 8,
                sh_entsize: 4,
            },
        )
    } else {
        0
    };
    let dynsym_shndx = if is_dyn {
        add_shdr(
            &mut shdrs,
            ".dynsym",
            Shdr {
                sh_name: 0,
                sh_type: SHT_DYNSYM,
                sh_flags: SHF_ALLOC,
                sh_addr: base_vaddr + dynsym_off,
                sh_offset: dynsym_off,
                sh_size: dynsym_size as u64,
                sh_link: 0, // patched below -> dynstr_shndx
                sh_info: 1,
                sh_addralign: 8,
                sh_entsize: SYM_SIZE,
            },
        )
    } else {
        0
    };
    let dynstr_shndx = if is_dyn {
        add_shdr(
            &mut shdrs,
            ".dynstr",
            Shdr {
                sh_name: 0,
                sh_type: SHT_STRTAB,
                sh_flags: SHF_ALLOC,
                sh_addr: base_vaddr + dynstr_off,
                sh_offset: dynstr_off,
                sh_size: dynstr_size as u64,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 1,
                sh_entsize: 0,
            },
        )
    } else {
        0
    };
    if is_dyn && rela_size > 0 {
        add_shdr(
            &mut shdrs,
            ".rela.dyn",
            Shdr {
                sh_name: 0,
                sh_type: SHT_RELA,
                sh_flags: SHF_ALLOC,
                sh_addr: base_vaddr + rela_off,
                sh_offset: rela_off,
                sh_size: rela_size as u64,
                sh_link: dynsym_shndx,
                sh_info: 0,
                sh_addralign: 8,
                sh_entsize: RELA_SIZE,
            },
        );
    }
    if is_dyn {
        shdrs[gnu_hash_shndx as usize].sh_link = dynsym_shndx;
        shdrs[dynsym_shndx as usize].sh_link = dynstr_shndx;
    }

    add_shdr(
        &mut shdrs,
        ".rodata",
        Shdr {
            sh_name: 0,
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC,
            sh_addr: rodata_vaddr,
            sh_offset: rodata_off,
            sh_size: rodata_size,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 16,
            sh_entsize: 0,
        },
    );
    if eh_frame_hdr_size > 0 {
        add_shdr(
            &mut shdrs,
            ".eh_frame_hdr",
            Shdr {
                sh_name: 0,
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC,
                sh_addr: eh_frame_hdr_vaddr,
                sh_offset: eh_frame_hdr_off,
                sh_size: eh_frame_hdr_size as u64,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 4,
                sh_entsize: 0,
            },
        );
    }
    add_shdr(
        &mut shdrs,
        ".eh_frame",
        Shdr {
            sh_name: 0,
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC,
            sh_addr: eh_frame_vaddr,
            sh_offset: eh_frame_off,
            sh_size: eh_frame_size as u64,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 8,
            sh_entsize: 0,
        },
    );
    if gcc_except_size > 0 {
        add_shdr(
            &mut shdrs,
            ".gcc_except_table",
            Shdr {
                sh_name: 0,
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC,
                sh_addr: gcc_except_vaddr,
                sh_offset: gcc_except_off,
                sh_size: gcc_except_size,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 4,
                sh_entsize: 0,
            },
        );
    }
    let text_shndx = add_shdr(
        &mut shdrs,
        ".text",
        Shdr {
            sh_name: 0,
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC | SHF_EXECINSTR,
            sh_addr: text_vaddr,
            sh_offset: text_off,
            sh_size: text_size,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 16,
            sh_entsize: 0,
        },
    );
    if has_tls {
        add_shdr(
            &mut shdrs,
            ".tdata",
            Shdr {
                sh_name: 0,
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC | SHF_WRITE | SHF_TLS,
                sh_addr: tdata_vaddr,
                sh_offset: tdata_off,
                sh_size: tdata_size as u64,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: TLS_ALIGN as u64,
                sh_entsize: 0,
            },
        );
        if tbss_size > 0 {
            add_shdr(
                &mut shdrs,
                ".tbss",
                Shdr {
                    sh_name: 0,
                    sh_type: SHT_NOBITS,
                    sh_flags: SHF_ALLOC | SHF_WRITE | SHF_TLS,
                    sh_addr: tdata_vaddr + tdata_size as u64,
                    sh_offset: tdata_off + tdata_size as u64,
                    sh_size: tbss_size as u64,
                    sh_link: 0,
                    sh_info: 0,
                    sh_addralign: TLS_ALIGN as u64,
                    sh_entsize: 0,
                },
            );
        }
    }
    if is_dyn {
        add_shdr(
            &mut shdrs,
            ".dynamic",
            Shdr {
                sh_name: 0,
                sh_type: SHT_DYNAMIC,
                sh_flags: SHF_ALLOC | SHF_WRITE,
                sh_addr: dynamic_vaddr,
                sh_offset: dynamic_off,
                sh_size: dynamic_size as u64,
                sh_link: dynstr_shndx,
                sh_info: 0,
                sh_addralign: 8,
                sh_entsize: DYN_SIZE,
            },
        );
    }
    if has_got {
        add_shdr(
            &mut shdrs,
            ".got",
            Shdr {
                sh_name: 0,
                sh_type: SHT_PROGBITS,
                sh_flags: SHF_ALLOC | SHF_WRITE,
                sh_addr: got_vaddr,
                sh_offset: got_off,
                sh_size: got_size as u64,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 8,
                sh_entsize: 8,
            },
        );
    }
    let data_shndx = add_shdr(
        &mut shdrs,
        ".data",
        Shdr {
            sh_name: 0,
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC | SHF_WRITE,
            sh_addr: data_vaddr,
            sh_offset: data_off,
            sh_size: data_size,
            sh_link: 0,
            sh_info: 0,
            sh_addralign: 16,
            sh_entsize: 0,
        },
    );
    if linked.bss_size > 0 {
        add_shdr(
            &mut shdrs,
            ".bss",
            Shdr {
                sh_name: 0,
                sh_type: SHT_NOBITS,
                sh_flags: SHF_ALLOC | SHF_WRITE,
                sh_addr: bss_vaddr,
                sh_offset: bss_off,
                sh_size: linked.bss_size,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 16,
                sh_entsize: 0,
            },
        );
    }
    if !cfg.strip_syms {
        let symtab_shndx = add_shdr(
            &mut shdrs,
            ".symtab",
            Shdr {
                sh_name: 0,
                sh_type: SHT_SYMTAB,
                sh_flags: 0,
                sh_addr: 0,
                sh_offset: symtab_off,
                sh_size: symtab_size,
                sh_link: 0, // patched below -> strtab_shndx
                sh_info: symtab_first_global,
                sh_addralign: 8,
                sh_entsize: SYM_SIZE,
            },
        );
        let strtab_shndx = add_shdr(
            &mut shdrs,
            ".strtab",
            Shdr {
                sh_name: 0,
                sh_type: SHT_STRTAB,
                sh_flags: 0,
                sh_addr: 0,
                sh_offset: strtab_off,
                sh_size: strtab_size,
                sh_link: 0,
                sh_info: 0,
                sh_addralign: 1,
                sh_entsize: 0,
            },
        );
        shdrs[symtab_shndx as usize].sh_link = strtab_shndx;
    }

    let shstrtab_name_off = shstrtab.add(".shstrtab");
    let shstrtab_off = if cfg.strip_syms { symtab_off } else { strtab_off + strtab_size };
    let shstrtab_size = shstrtab.bytes.len() as u64;
    let shstrtab_shndx = shdrs.len() as u32;
    shdrs.push(Shdr {
        sh_name: shstrtab_name_off,
        sh_type: SHT_STRTAB,
        sh_flags: 0,
        sh_addr: 0,
        sh_offset: shstrtab_off,
        sh_size: shstrtab_size,
        sh_link: 0,
        sh_info: 0,
        sh_addralign: 1,
        sh_entsize: 0,
    });
    let shdr_off = align_up(shstrtab_off + shstrtab_size, 8);
    let file_size = (shdr_off + shdrs.len() as u64 * SHDR_SIZE) as usize;
    tm.image_ms = t_img.elapsed().as_secs_f64() * 1e3;

    // 9. Allocate output word buffer & emit all compiled code (GPU or parallel CPU twin)!
    let t_emit = Instant::now();
    let mut out_words = vec![0u32; file_size.div_ceil(4)];
    let mut layout = [0u64; N_LAYOUT];
    layout[LF_TEXT_OFF as usize] = code_off;
    layout[LF_TEXT_WORDS as usize] = arm_plan.as_ref().map_or(0, |p| p.total_words as u64);
    layout[LF_TEXT_VM as usize] = code_vaddr;
    layout[LF_RODATA_VM as usize] = rodata_vaddr;
    layout[LF_GOT_VM as usize] = got_vaddr;
    layout[LF_DATA_VM as usize] = data_vaddr;
    layout[LF_TVARS_REL as usize] = 0;

    let mut kept_off: Vec<MaybeUninit<u32>> = Vec::new();
    let entry_byte_off: u64;
    if let Some(p) = &arm_plan {
        if fr.is_some() {
            kept_off.reserve_exact(n_ops);
            // SAFETY: `MaybeUninit<u32>` requires no initialization.
            unsafe { kept_off.set_len(n_ops) };
        }
        let dead_rejects = be.emit_code_words(m, fr, p, &layout, &mut out_words, &mut kept_off)?;
        tm.dead_rejects = dead_rejects;
        entry_byte_off = 4 * p.entry_off as u64;
    } else if let Some(p) = &x86_plan {
        // SAFETY: `out_words` is uniquely owned and covers at least `file_size` bytes.
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, file_size) };
        let code_slice = &mut out_bytes[code_off as usize..code_off as usize + p.total_bytes as usize];
        match (&x86_gpu, gpu.as_deref()) {
            (Some(g), Some(ctx)) => g.emit_x86_gpu(ctx, m, p, &layout, code_slice)?,
            _ => emit_x86_cpu(m, p, &layout, code_slice)?,
        }
        entry_byte_off = p.entry_byte_off as u64;
    } else {
        unreachable!();
    }

    // Emit `_start` stub (dynamic PIE) or self-relocating `_start` trampoline (static-PIE) at `text_off`,
    // plus local `_Unwind_*` stubs at `unwind_stubs_off` when needed on `LinuxMusl`.
    let main_vaddr = code_vaddr + entry_byte_off;
    let static_pie_real_entry = if effective_static_pie {
        linked
            .symbol_vaddr("_start", ext_text_vaddr, ext_rodata_vaddr, ext_data_vaddr, bss_vaddr)
            .unwrap_or(main_vaddr)
    } else {
        0
    };
    if has_crt_stub {
        let lsm_got_vaddr = got_vaddr + 8 * lsm_got_slot as u64;
        if is_x86 {
            let stub = emit_x86_64_start_stub(text_vaddr, main_vaddr, lsm_got_vaddr).map_err(CompileError::Other)?;
            let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, file_size) };
            out_bytes[text_off as usize..text_off as usize + CRT_STUB_BYTES as usize].copy_from_slice(&stub);
        } else {
            let stub = emit_aarch64_start_stub(text_vaddr, main_vaddr, lsm_got_vaddr).map_err(CompileError::Other)?;
            let w0 = (text_off >> 2) as usize;
            out_words[w0..w0 + 16].copy_from_slice(&stub);
        }
    } else if effective_static_pie {
        debug_assert_eq!(base_vaddr, 0);
        let rela_vaddr = base_vaddr + rela_off;
        if is_x86 {
            let stub = emit_x86_64_static_pie_stub(text_vaddr, rela_vaddr, n_relative as u64, static_pie_real_entry)
                .map_err(CompileError::Other)?;
            let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, file_size) };
            out_bytes[text_off as usize..text_off as usize + STATIC_PIE_STUB_BYTES as usize].copy_from_slice(&stub);
        } else {
            let stub = emit_aarch64_static_pie_stub(text_vaddr, rela_vaddr, n_relative as u64, static_pie_real_entry)
                .map_err(CompileError::Other)?;
            let w0 = (text_off >> 2) as usize;
            out_words[w0..w0 + 20].copy_from_slice(&stub);
        }
    }
    if need_musl_unwind_stubs {
        let code_end = (code_off + code_bytes) as usize;
        let stubs_at = unwind_stubs_off as usize;
        if is_x86 {
            let stubs = emit_x86_64_musl_unwind_stubs();
            let out_bytes = unsafe { std::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, file_size) };
            out_bytes[code_end..stubs_at].fill(0x90);
            out_bytes[stubs_at..stubs_at + MUSL_UNWIND_STUB_BYTES as usize].copy_from_slice(&stubs);
        } else {
            let stubs = emit_aarch64_musl_unwind_stubs();
            out_words[(code_end >> 2)..(stubs_at >> 2)].fill(0xD503_201F);
            let w0 = stubs_at >> 2;
            out_words[w0..w0 + 8].copy_from_slice(&stubs);
        }
    }
    tm.emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;

    // Resolve byte offset (relative to `code_vaddr`) of any live op `i` or function id `fid`.
    let op_byte = |i: u32| -> u64 {
        if let Some(p) = &x86_plan {
            p.op_byte_off.get(i as usize).copied().unwrap_or(p.total_bytes) as u64
        } else {
            let p = arm_plan.as_ref().unwrap();
            let w = match (fr, i as usize) {
                (_, idx) if idx >= n_ops => p.total_words,
                // SAFETY: every live op's word offset was written by `emit_code_words`.
                (Some(_), idx) => unsafe { kept_off[idx].assume_init() },
                (None, idx) => p.op_off[idx],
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
    let live_fn_bounds = |idx: usize| -> (u64, u64) {
        let lf = &live_fns[idx];
        let s_b = op_byte(lf.start_op);
        let e_b = if let Some(next) = live_fns.get(idx + 1) {
            op_byte(next.start_op)
        } else {
            code_bytes
        };
        (code_vaddr + s_b, e_b.saturating_sub(s_b))
    };

    // 10. Serialize ELF headers, program headers, data, rodata, dynamic tables, relocations, unwind tables, symbols.
    let t_lay = Instant::now();
    // SAFETY: `out_words` is a uniquely owned `Vec<u32>` covering at least `file_size` bytes.
    let out = unsafe { std::slice::from_raw_parts_mut(out_words.as_mut_ptr() as *mut u8, file_size) };

    // --- ELF64 Header ---
    out[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    out[4] = ELFCLASS64;
    out[5] = ELFDATA2LSB;
    out[6] = EV_CURRENT;
    out[7] = 0; // ELFOSABI_NONE
    out[16..18].copy_from_slice(&(if is_dyn { ET_DYN } else { ET_EXEC }).to_le_bytes());
    out[18..20].copy_from_slice(&cfg.arch.machine().to_le_bytes());
    out[20..24].copy_from_slice(&1u32.to_le_bytes());
    let e_entry = if is_shared {
        0
    } else if has_crt_stub || effective_static_pie {
        text_vaddr
    } else {
        main_vaddr
    };
    out[24..32].copy_from_slice(&e_entry.to_le_bytes());
    out[32..40].copy_from_slice(&EHDR_SIZE.to_le_bytes()); // e_phoff
    out[40..48].copy_from_slice(&shdr_off.to_le_bytes()); // e_shoff
    out[48..52].copy_from_slice(&0u32.to_le_bytes()); // e_flags
    out[52..54].copy_from_slice(&(EHDR_SIZE as u16).to_le_bytes());
    out[54..56].copy_from_slice(&(PHDR_SIZE as u16).to_le_bytes());
    out[56..58].copy_from_slice(&(n_phdrs as u16).to_le_bytes());
    out[58..60].copy_from_slice(&(SHDR_SIZE as u16).to_le_bytes());
    out[60..62].copy_from_slice(&(shdrs.len() as u16).to_le_bytes());
    out[62..64].copy_from_slice(&(shstrtab_shndx as u16).to_le_bytes());

    // --- Program Headers ---
    let mut phdrs: Vec<Phdr> = Vec::with_capacity(n_phdrs as usize);
    if is_dyn {
        phdrs.push(Phdr {
            p_type: PT_PHDR,
            p_flags: PF_R,
            p_offset: EHDR_SIZE,
            p_vaddr: base_vaddr + EHDR_SIZE,
            p_paddr: base_vaddr + EHDR_SIZE,
            p_filesz: n_phdrs * PHDR_SIZE,
            p_memsz: n_phdrs * PHDR_SIZE,
            p_align: 8,
        });
    }
    if has_interp {
        phdrs.push(Phdr {
            p_type: PT_INTERP,
            p_flags: PF_R,
            p_offset: interp_off,
            p_vaddr: base_vaddr + interp_off,
            p_paddr: base_vaddr + interp_off,
            p_filesz: interp_bytes.len() as u64,
            p_memsz: interp_bytes.len() as u64,
            p_align: 1,
        });
    }
    // 3 PT_LOAD segments (RO, RX, RW) in strictly ascending vaddr order.
    phdrs.push(Phdr {
        p_type: PT_LOAD,
        p_flags: PF_R,
        p_offset: 0,
        p_vaddr: base_vaddr,
        p_paddr: base_vaddr,
        p_filesz: seg0_filesz,
        p_memsz: seg0_filesz,
        p_align: seg_align,
    });
    phdrs.push(Phdr {
        p_type: PT_LOAD,
        p_flags: PF_R | PF_X,
        p_offset: text_off,
        p_vaddr: text_vaddr,
        p_paddr: text_vaddr,
        p_filesz: text_size.max(4),
        p_memsz: text_size.max(4),
        p_align: seg_align,
    });
    phdrs.push(Phdr {
        p_type: PT_LOAD,
        p_flags: PF_R | PF_W,
        p_offset: rw_off,
        p_vaddr: base_vaddr + rw_off,
        p_paddr: base_vaddr + rw_off,
        p_filesz: rw_filesz,
        p_memsz: rw_memsz,
        p_align: seg_align,
    });
    if is_dyn {
        phdrs.push(Phdr {
            p_type: PT_DYNAMIC,
            p_flags: PF_R | PF_W,
            p_offset: dynamic_off,
            p_vaddr: dynamic_vaddr,
            p_paddr: dynamic_vaddr,
            p_filesz: dynamic_size as u64,
            p_memsz: dynamic_size as u64,
            p_align: 8,
        });
    }
    if has_tls {
        phdrs.push(Phdr {
            p_type: PT_TLS,
            p_flags: PF_R,
            p_offset: tdata_off,
            p_vaddr: tdata_vaddr,
            p_paddr: tdata_vaddr,
            p_filesz: tdata_size as u64,
            p_memsz: (tdata_size + tbss_size) as u64,
            p_align: TLS_ALIGN as u64,
        });
    }
    if eh_frame_hdr_size > 0 {
        phdrs.push(Phdr {
            p_type: PT_GNU_EH_FRAME,
            p_flags: PF_R,
            p_offset: eh_frame_hdr_off,
            p_vaddr: eh_frame_hdr_vaddr,
            p_paddr: eh_frame_hdr_vaddr,
            p_filesz: eh_frame_hdr_size as u64,
            p_memsz: eh_frame_hdr_size as u64,
            p_align: 4,
        });
    }
    phdrs.push(Phdr {
        p_type: PT_GNU_STACK,
        p_flags: PF_R | PF_W,
        p_offset: 0,
        p_vaddr: 0,
        p_paddr: 0,
        p_filesz: 0,
        p_memsz: 0,
        p_align: 16,
    });
    debug_assert_eq!(phdrs.len() as u64, n_phdrs);
    for (i, p) in phdrs.iter().enumerate() {
        let at = EHDR_SIZE as usize + i * PHDR_SIZE as usize;
        p.write(&mut out[at..at + PHDR_SIZE as usize]);
    }

    // --- `.interp` ---
    if !interp_bytes.is_empty() {
        out[interp_off as usize..interp_off as usize + interp_bytes.len()].copy_from_slice(interp_bytes);
    }

    // --- `.gnu.hash`, `.dynsym`, `.dynstr`, `.dynamic` ---
    if is_dyn {
        // `.gnu.hash`
        let gh = &mut out[gnu_hash_off as usize..gnu_hash_off as usize + gnu_hash_size];
        let bloom_shift = 6u32;
        gh[0..4].copy_from_slice(&gnu_nbuckets.to_le_bytes());
        gh[4..8].copy_from_slice(&symoffset.to_le_bytes());
        gh[8..12].copy_from_slice(&1u32.to_le_bytes()); // bloom_size = 1
        gh[12..16].copy_from_slice(&bloom_shift.to_le_bytes());
        let mut bloom = 0u64;
        let buckets_base = 24usize;
        let chain_base = buckets_base + 4 * gnu_nbuckets as usize;
        for (i, &(bucket, h, _, _)) in export_entries.iter().enumerate() {
            bloom |= 1u64 << (h % 64);
            bloom |= 1u64 << ((h >> bloom_shift) % 64);
            let sym_idx = symoffset + i as u32;
            let bo = buckets_base + 4 * bucket as usize;
            if u32::from_le_bytes(gh[bo..bo + 4].try_into().unwrap()) == 0 {
                gh[bo..bo + 4].copy_from_slice(&sym_idx.to_le_bytes());
            }
            let is_last = export_entries.get(i + 1).is_none_or(|next| next.0 != bucket);
            let ch = (h & !1) | u32::from(is_last);
            let co = chain_base + 4 * i;
            gh[co..co + 4].copy_from_slice(&ch.to_le_bytes());
        }
        gh[16..24].copy_from_slice(&bloom.to_le_bytes());

        // `.dynsym`: [0] STN_UNDEF, [1..symoffset] UND imports, [symoffset..] defined exports
        for (i, &name_off) in imp_sym_names.iter().enumerate() {
            let at = dynsym_off as usize + (i + 1) * SYM_SIZE as usize;
            write_sym(&mut out[at..at + SYM_SIZE as usize], name_off, STB_GLOBAL, STT_NOTYPE, 0, 0, 0);
        }
        for (i, &(_, _, name_off, kind)) in export_entries.iter().enumerate() {
            let sym_idx = symoffset as usize + i;
            let at = dynsym_off as usize + sym_idx * SYM_SIZE as usize;
            let (stt, shndx, addr) = match kind {
                DynExport::Func(fid) => (STT_FUNC, text_shndx as u16, code_vaddr + func_byte(fid)),
                DynExport::Data(off) => (STT_OBJECT, data_shndx as u16, data_vaddr + off as u64),
            };
            write_sym(&mut out[at..at + SYM_SIZE as usize], name_off, STB_GLOBAL, stt, shndx, addr, 0);
        }

        // `.dynstr`
        out[dynstr_off as usize..dynstr_off as usize + dynstr.bytes.len()].copy_from_slice(&dynstr.bytes);

        // `.dynamic`
        let mut d_at = dynamic_off as usize;
        let mut push_dyn = |tag: u64, val: u64| {
            write_dyn(&mut out[d_at..d_at + DYN_SIZE as usize], tag, val);
            d_at += DYN_SIZE as usize;
        };
        for &n_off in &needed_offs {
            push_dyn(DT_NEEDED, n_off as u64);
        }
        if soname_off != 0 {
            push_dyn(DT_SONAME, soname_off as u64);
        }
        push_dyn(DT_GNU_HASH, base_vaddr + gnu_hash_off);
        push_dyn(DT_STRTAB, base_vaddr + dynstr_off);
        push_dyn(DT_SYMTAB, base_vaddr + dynsym_off);
        push_dyn(DT_STRSZ, dynstr_size as u64);
        push_dyn(DT_SYMENT, SYM_SIZE);
        if n_relas > 0 {
            push_dyn(DT_RELA, base_vaddr + rela_off);
            push_dyn(DT_RELASZ, rela_size as u64);
            push_dyn(DT_RELAENT, RELA_SIZE);
        }
        if n_relative > 0 {
            push_dyn(DT_RELACOUNT, n_relative as u64);
        }
        if !is_shared {
            push_dyn(DT_FLAGS_1, DF_1_PIE);
        }
        push_dyn(DT_NULL, 0);
        debug_assert_eq!(d_at, dynamic_off as usize + dynamic_size);
    }

    // --- `.rodata`, `.data`, `.tdata`, plus linked `.a`/`.o` sections ---
    par_copy_bytes(&mut out[rodata_off as usize..rodata_off as usize + m.rodata.len()], &m.rodata);
    par_copy_bytes(&mut out[data_off as usize..data_off as usize + m.data.len()], &m.data);
    if !m.tdata.is_empty() {
        par_copy_bytes(&mut out[tdata_off as usize..tdata_off as usize + m.tdata.len()], &m.tdata);
    }
    let linked_data_relatives = if has_linked {
        if !linked.rodata.is_empty() {
            out[ext_rodata_off as usize..ext_rodata_off as usize + linked.rodata.len()].copy_from_slice(&linked.rodata);
        }
        if !linked.text.is_empty() {
            out[ext_text_off as usize..ext_text_off as usize + linked.text.len()].copy_from_slice(&linked.text);
        }
        if !linked.data.is_empty() {
            out[ext_data_off as usize..ext_data_off as usize + linked.data.len()].copy_from_slice(&linked.data);
        }
        let mut concorde_syms: FxMap<String, u64> = FxMap::default();
        for &(name, kind) in &live_exports {
            let va = match kind {
                DynExport::Func(fid) => code_vaddr + func_byte(fid),
                DynExport::Data(off) => data_vaddr + off as u64,
            };
            concorde_syms.insert(name.to_string(), va);
        }
        if !is_shared && (m.entry_func as usize) < m.n_funcs {
            concorde_syms.entry("main".to_string()).or_insert(main_vaddr);
        }
        if need_dso_handle {
            concorde_syms.entry("__dso_handle".to_string()).or_insert(dso_handle_vaddr);
        }
        if need_musl_unwind_stubs {
            for name in &musl_unwind_linked_syms {
                concorde_syms
                    .entry(name.clone())
                    .or_insert(unwind_stubs_vaddr + musl_unwind_stub_off(name));
            }
        }
        let lay = LinkLayout {
            text_vaddr: ext_text_vaddr,
            rodata_vaddr: ext_rodata_vaddr,
            data_vaddr: ext_data_vaddr,
            bss_vaddr,
            got_vaddr,
            is_dyn,
            concorde_syms: &concorde_syms,
            got_slot_of: &got_slot_of,
        };
        let mut ext_text_buf = out[ext_text_off as usize..ext_text_off as usize + linked.text.len()].to_vec();
        let mut ext_rodata_buf = out[ext_rodata_off as usize..ext_rodata_off as usize + linked.rodata.len()].to_vec();
        let mut ext_data_buf = out[ext_data_off as usize..ext_data_off as usize + linked.data.len()].to_vec();
        let rels = linked
            .apply_relocs(&lay, &mut ext_text_buf, &mut ext_rodata_buf, &mut ext_data_buf)
            .map_err(CompileError::Other)?;
        if !ext_text_buf.is_empty() {
            out[ext_text_off as usize..ext_text_off as usize + ext_text_buf.len()].copy_from_slice(&ext_text_buf);
        }
        if !ext_rodata_buf.is_empty() {
            out[ext_rodata_off as usize..ext_rodata_off as usize + ext_rodata_buf.len()].copy_from_slice(&ext_rodata_buf);
        }
        if !ext_data_buf.is_empty() {
            out[ext_data_off as usize..ext_data_off as usize + ext_data_buf.len()].copy_from_slice(&ext_data_buf);
        }
        rels
    } else {
        Vec::new()
    };

    // --- Relocations (`.rela.dyn` for PIE/SO/static-PIE, direct static patching for `BareMetal`) ---
    let resolve_target = |r: &Reloc| -> u64 {
        let base = match r.target {
            RelocTarget::Func(f) => code_vaddr + func_byte(f.0),
            RelocTarget::Rodata(o) => rodata_vaddr + o as u64,
            RelocTarget::Data(o) => data_vaddr + o as u64,
        };
        base + r.addend as u64
    };
    let mut r_at = rela_off as usize;
    for r in &data_relocs {
        let target = resolve_target(r);
        let slot_file = data_off as usize + r.at as usize;
        out[slot_file..slot_file + 8].copy_from_slice(&target.to_le_bytes());
        if is_dyn {
            write_rela(
                &mut out[r_at..r_at + RELA_SIZE as usize],
                data_vaddr + r.at as u64,
                0,
                cfg.arch.rel_relative(),
                target as i64,
            );
            r_at += RELA_SIZE as usize;
        }
    }
    for r in &tdata_relocs {
        let target = resolve_target(r);
        let slot_file = tdata_off as usize + r.at as usize;
        out[slot_file..slot_file + 8].copy_from_slice(&target.to_le_bytes());
        if is_dyn {
            write_rela(
                &mut out[r_at..r_at + RELA_SIZE as usize],
                tdata_vaddr + r.at as u64,
                0,
                cfg.arch.rel_relative(),
                target as i64,
            );
            r_at += RELA_SIZE as usize;
        }
    }
    if is_dyn {
        for &(slot_vaddr, target) in &linked_data_relatives {
            write_rela(
                &mut out[r_at..r_at + RELA_SIZE as usize],
                slot_vaddr,
                0,
                cfg.arch.rel_relative(),
                target as i64,
            );
            r_at += RELA_SIZE as usize;
        }
    }
    if need_dso_handle {
        let slot_file = data_off as usize + dso_handle_off as usize;
        out[slot_file..slot_file + 8].copy_from_slice(&dso_handle_vaddr.to_le_bytes());
        if is_dyn {
            write_rela(
                &mut out[r_at..r_at + RELA_SIZE as usize],
                dso_handle_vaddr,
                0,
                cfg.arch.rel_relative(),
                dso_handle_vaddr as i64,
            );
            r_at += RELA_SIZE as usize;
        }
    }
    // Populate statically-resolved GOT slots (`elf_link`, Concorde exports, `__dso_handle`, musl `_Unwind_*`)
    // and emit `R_*_RELATIVE` in `ET_DYN`.
    for (slot, name) in &got_static {
        let target = linked
            .symbol_vaddr(name, ext_text_vaddr, ext_rodata_vaddr, ext_data_vaddr, bss_vaddr)
            .or_else(|| {
                if need_dso_handle && name == "__dso_handle" {
                    Some(dso_handle_vaddr)
                } else if need_musl_unwind_stubs && name.starts_with("_Unwind_") {
                    Some(unwind_stubs_vaddr + musl_unwind_stub_off(name))
                } else {
                    live_exports.iter().find(|&&(n, _)| n == name.as_str()).map(|&(_, kind)| match kind {
                        DynExport::Func(fid) => code_vaddr + func_byte(fid),
                        DynExport::Data(off) => data_vaddr + off as u64,
                    })
                }
            })
            .ok_or_else(|| CompileError::Other(format!("elf_link: static GOT target `{name}` vanished")))?;
        let g_file = got_off as usize + 8 * *slot;
        out[g_file..g_file + 8].copy_from_slice(&target.to_le_bytes());
        if is_dyn {
            write_rela(
                &mut out[r_at..r_at + RELA_SIZE as usize],
                got_vaddr + 8 * *slot as u64,
                0,
                cfg.arch.rel_relative(),
                target as i64,
            );
            r_at += RELA_SIZE as usize;
        }
    }
    if is_dyn {
        for (slot, &sym_idx) in got_dynsym.iter().enumerate() {
            if sym_idx == 0 {
                continue;
            }
            write_rela(
                &mut out[r_at..r_at + RELA_SIZE as usize],
                got_vaddr + 8 * slot as u64,
                sym_idx,
                cfg.arch.rel_glob_dat(),
                0,
            );
            r_at += RELA_SIZE as usize;
        }
        debug_assert_eq!(r_at, rela_off as usize + rela_size);
    }

    // --- `.gcc_except_table` (patch LSDA ULEB128 offsets) ---
    if !gcc_except_tab.is_empty() {
        for rec in &lsda_recs {
            let pos = rec[0] as usize;
            let kind = rec[1] & 0xFF;
            let width = (rec[1] >> 8) as usize;
            if kind == R_DIFF {
                let d = op_byte(rec[2]).saturating_sub(op_byte(rec[3]));
                uleb_fixed(&mut gcc_except_tab[pos..], d, width);
            }
        }
        out[gcc_except_off as usize..gcc_except_off as usize + gcc_except_tab.len()]
            .copy_from_slice(&gcc_except_tab);
    }

    // --- `.eh_frame` & `.eh_frame_hdr` ---
    {
        let eh = &mut out[eh_frame_off as usize..eh_frame_off as usize + eh_frame_size];
        eh[..cie_bytes.len()].copy_from_slice(&cie_bytes);
        if let Some((pers_fn, _)) = m.personality {
            let pers_vaddr = code_vaddr + func_byte(pers_fn.0);
            let field_vaddr = eh_frame_vaddr + pers_field_off as u64;
            let rel = (pers_vaddr as i64 - field_vaddr as i64) as i32;
            let po = pers_field_off as usize;
            eh[po..po + 4].copy_from_slice(&rel.to_le_bytes());
        }
        for (idx, lf) in live_fns.iter().enumerate() {
            let (fn_vaddr, fn_len) = live_fn_bounds(idx);
            let fde_off = fde_offs[idx] as usize;
            let has_lsda = has_pers && lf.lsda_off != u32::MAX;
            let (cfi, total) = if is_x86 {
                let c = x86_cfi_for_prologue(lf.prologue);
                (c, x86_fde_len(c, has_lsda))
            } else {
                let c = aarch64_cfi_for_prologue(lf.prologue);
                (c, fde_byte_len(c, has_lsda))
            };
            let body_len = (total - 4) as u32;
            eh[fde_off..fde_off + 4].copy_from_slice(&body_len.to_le_bytes());
            let cie_base = if has_lsda { cie1_off } else { 0 };
            let cie_ptr = (fde_off as u32 + 4) - cie_base;
            eh[fde_off + 4..fde_off + 8].copy_from_slice(&cie_ptr.to_le_bytes());
            let pc_begin_vaddr = eh_frame_vaddr + fde_off as u64 + 8;
            let pc_begin_rel = (fn_vaddr as i64 - pc_begin_vaddr as i64) as i32;
            eh[fde_off + 8..fde_off + 12].copy_from_slice(&pc_begin_rel.to_le_bytes());
            eh[fde_off + 12..fde_off + 16].copy_from_slice(&(fn_len as u32).to_le_bytes());
            let mut p = fde_off + 16;
            if has_lsda {
                eh[p] = 4; // augmentation data length
                p += 1;
                let lsda_vaddr = gcc_except_vaddr + lf.lsda_off as u64;
                let lsda_field_vaddr = eh_frame_vaddr + p as u64;
                let lsda_rel = (lsda_vaddr as i64 - lsda_field_vaddr as i64) as i32;
                eh[p..p + 4].copy_from_slice(&lsda_rel.to_le_bytes());
                p += 4;
            } else {
                eh[p] = 0; // augmentation data length
                p += 1;
            }
            eh[p..p + cfi.len()].copy_from_slice(cfi);
        }
        // Trailing 0u32 terminator is already zeroed.
    }
    if eh_frame_hdr_size > 0 {
        let hdr = &mut out[eh_frame_hdr_off as usize..eh_frame_hdr_off as usize + eh_frame_hdr_size];
        hdr[0] = 1; // version
        hdr[1] = 0x1B; // eh_frame_ptr_enc: pcrel | sdata4
        hdr[2] = 0x03; // fde_count_enc: udata4
        hdr[3] = 0x3B; // table_enc: datarel | sdata4
        let eh_rel = (eh_frame_vaddr as i64 - (eh_frame_hdr_vaddr as i64 + 4)) as i32;
        hdr[4..8].copy_from_slice(&eh_rel.to_le_bytes());
        hdr[8..12].copy_from_slice(&(live_fns.len() as u32).to_le_bytes());
        for (idx, &fde_off) in fde_offs.iter().enumerate() {
            let (fn_vaddr, _) = live_fn_bounds(idx);
            let fde_vaddr = eh_frame_vaddr + fde_off as u64;
            let loc_rel = (fn_vaddr as i64 - eh_frame_hdr_vaddr as i64) as i32;
            let fde_rel = (fde_vaddr as i64 - eh_frame_hdr_vaddr as i64) as i32;
            let at = 12 + 8 * idx;
            hdr[at..at + 4].copy_from_slice(&loc_rel.to_le_bytes());
            hdr[at + 4..at + 8].copy_from_slice(&fde_rel.to_le_bytes());
        }
    }

    // --- `.symtab` + `.strtab` ---
    if !cfg.strip_syms {
        let mut s_idx = 1usize; // [0] is STN_UNDEF
        if local_syms.len() >= 4096 {
            let sym_base = out.as_mut_ptr() as usize + symtab_off as usize;
            let live_fn_vaddrs: Vec<(u64, u64)> = (0..live_fns.len()).map(live_fn_bounds).collect();
            par_chunks(pool, local_syms.len(), 2048, &|lo, hi| {
                for i in lo..hi {
                    let (name_off, fn_idx) = local_syms[i];
                    let (addr, sz) = live_fn_vaddrs[fn_idx];
                    // SAFETY: disjoint 24-byte slot inside `.symtab`.
                    let slot = unsafe {
                        std::slice::from_raw_parts_mut((sym_base as *mut u8).add((1 + i) * SYM_SIZE as usize), 24)
                    };
                    write_sym(slot, name_off, STB_LOCAL, STT_FUNC, text_shndx as u16, addr, sz);
                }
            });
            s_idx += local_syms.len();
        } else {
            for &(name_off, fn_idx) in &local_syms {
                let (addr, sz) = live_fn_bounds(fn_idx);
                let at = symtab_off as usize + s_idx * SYM_SIZE as usize;
                write_sym(&mut out[at..at + SYM_SIZE as usize], name_off, STB_LOCAL, STT_FUNC, text_shndx as u16, addr, sz);
                s_idx += 1;
            }
        }
        for &(name_off, addr, sz) in &global_syms {
            let at = symtab_off as usize + s_idx * SYM_SIZE as usize;
            write_sym(&mut out[at..at + SYM_SIZE as usize], name_off, STB_GLOBAL, STT_FUNC, text_shndx as u16, addr, sz);
            s_idx += 1;
        }
        for &(name_off, kind) in &sym_exports {
            let (stt, shndx, addr) = match kind {
                DynExport::Func(fid) => (STT_FUNC, text_shndx as u16, code_vaddr + func_byte(fid)),
                DynExport::Data(off) => (STT_OBJECT, data_shndx as u16, data_vaddr + off as u64),
            };
            let at = symtab_off as usize + s_idx * SYM_SIZE as usize;
            write_sym(&mut out[at..at + SYM_SIZE as usize], name_off, STB_GLOBAL, stt, shndx, addr, 0);
            s_idx += 1;
        }
        debug_assert_eq!(s_idx, n_symtab);
        out[strtab_off as usize..strtab_off as usize + strtab.bytes.len()].copy_from_slice(&strtab.bytes);
    }

    // --- `.shstrtab` & `Shdr[]` ---
    out[shstrtab_off as usize..shstrtab_off as usize + shstrtab.bytes.len()].copy_from_slice(&shstrtab.bytes);
    for (i, sh) in shdrs.iter().enumerate() {
        let at = shdr_off as usize + i * SHDR_SIZE as usize;
        sh.write(&mut out[at..at + SHDR_SIZE as usize]);
    }
    tm.layout_image_ms = t_lay.elapsed().as_secs_f64() * 1e3;

    tm.file_bytes = file_size;
    tm.text_bytes = text_size as usize;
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
    drop(tls_guard);
    Ok((ret, tm))
}

#[cfg(test)]
mod tests {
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
}
