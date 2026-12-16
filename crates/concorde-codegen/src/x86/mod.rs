//! Variable-length byte-stencil `x86_64` codegen backend (Metal GPU + parallel CPU Twin).
//!
//! Covers all 3 Concorde 1.0 `x86_64` cross-compilation targets:
//! - `x86_64-apple-darwin` (`macho_x86`, signed 4 KiB-page Mach-O 64-bit)
//! - `x86_64-unknown-linux-gnu` (`elf::ElfConfig::X86_64_LINUX_GNU`, PIE ELF64)
//! - `x86_64-unknown-linux-musl` (`elf::ElfConfig::X86_64_LINUX_MUSL`, PIE ELF64)
//!
//! Both Metal GPU (`shaders/cg_x86.metal`) and the CPU twin (`x86/emit.rs`) execute the exact same table-driven
//! byte copier & hole patcher (`x86/table.rs`), guaranteeing bit-for-bit `GPU == CPU` identity (Rule 0).

pub mod asm;
pub mod emit;
pub mod gpu;
pub mod macho_x86;
pub mod table;

use std::path::Path;

use concorde_gpu::MetalContext;

use crate::cpu::{CompileError, CpuTimes};
use crate::elf::{ElfConfig, compile_bytes_gpu, compile_collect_gpu, compile_gpu};
use crate::ir::ModuleBuf;

/// High-level x86_64 target selector for `concorde-driver`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86Target {
    LinuxGnu,
    LinuxMusl,
    Darwin,
}

/// Compile `m` to an `x86_64` Linux ELF64 executable file (GPU when `gpu` is `Some`, else CPU twin).
pub fn compile_elf(
    m: &mut ModuleBuf,
    cfg: ElfConfig,
    path: &str,
    gpu: Option<&mut MetalContext>,
) -> Result<CpuTimes, String> {
    compile_gpu(m, cfg, path, gpu)
}

/// Same as [`compile_elf`], returning [`CompileError::Ops`] so `driver` can stub & retry cleanly.
pub fn compile_elf_collect(
    m: &mut ModuleBuf,
    cfg: ElfConfig,
    path: &str,
    gpu: Option<&mut MetalContext>,
) -> Result<CpuTimes, CompileError> {
    compile_collect_gpu(m, cfg, path, gpu)
}

/// Compile `m` to an in-memory `x86_64` ELF64 executable (GPU when `gpu` is `Some`, else CPU twin).
pub fn compile_elf_bytes(
    m: &mut ModuleBuf,
    cfg: ElfConfig,
    gpu: Option<&mut MetalContext>,
) -> Result<(Vec<u8>, CpuTimes), String> {
    compile_bytes_gpu(m, cfg, gpu)
}

/// Compile `m` to a signed `x86_64-apple-darwin` Mach-O executable file (GPU when `gpu` is `Some`, else CPU twin).
pub fn compile_macho(
    m: &ModuleBuf,
    path: &str,
    dead_strip: bool,
    strip_syms: bool,
    gpu: Option<&mut MetalContext>,
) -> Result<CpuTimes, String> {
    match compile_macho_collect(m, path, dead_strip, strip_syms, gpu) {
        Ok(tm) if !tm.dead_rejects.is_empty() => {
            let _ = std::fs::remove_file(path);
            Err(CompileError::Ops(tm.dead_rejects).message(m))
        }
        r => r.map_err(|e| e.message(m)),
    }
}

/// Same as [`compile_macho`], returning [`CompileError::Ops`] so `driver` can stub & retry cleanly.
pub fn compile_macho_collect(
    m: &ModuleBuf,
    path: &str,
    dead_strip: bool,
    strip_syms: bool,
    gpu: Option<&mut MetalContext>,
) -> Result<CpuTimes, CompileError> {
    let ident = Path::new(path).file_name().and_then(|s| s.to_str()).unwrap_or("concorde_x86");
    let ident: String = ident.chars().take(40).collect();
    let r = macho_x86::compile_macho_inner(m, &ident, dead_strip, strip_syms, Some(Path::new(path)), gpu);
    if r.is_err() {
        let _ = std::fs::remove_file(path);
    }
    r.map(|x| x.1)
}

/// Compile `m` to an in-memory signed `x86_64-apple-darwin` Mach-O executable (GPU when `gpu` is `Some`, else CPU twin).
pub fn compile_macho_bytes(
    m: &ModuleBuf,
    ident: &str,
    dead_strip: bool,
    strip_syms: bool,
    gpu: Option<&mut MetalContext>,
) -> Result<(Vec<u8>, CpuTimes), String> {
    match macho_x86::compile_macho_inner(m, ident, dead_strip, strip_syms, None, gpu) {
        Ok((_, tm)) if !tm.dead_rejects.is_empty() => Err(CompileError::Ops(tm.dead_rejects).message(m)),
        Ok((bytes, tm)) => Ok((bytes.ok_or("no Mach-O x86_64 image")?, tm)),
        Err(e) => Err(e.message(m)),
    }
}
