//! Native `x86_64` System V AMD64 backend for `concorde-opt`.
//!
//! Pipeline (shared Stages 1–4 Fat-LTO SSA + Wave 65 `SsaFn` Superopt feed directly into Stage 5 `x64::compile_fn`):
//! 1. [`isel`]: pattern-matching instruction selector (`SsaFn` -> `X64Func`, SIB addressing, 3-op `lea`, `cmovcc`,
//!    `imul`/`idiv`, dense PIE jump tables, SSE2/SSE4.1 scalar FP & 128-bit `V128` SIMD, SysV AMD64 ABI).
//! 2. [`regalloc`]: 13/14-GPR + 15-XMM CFG-exact `crosses_call` + hole-aware linear-scan register allocator,
//!    2-address tying/coalescing, `ParCopy` cycle resolver, constant/`SlotAddr` rematerialization, 0-byte frameless leaves.
//! 3. [`peep`]: post-regalloc x86_64 peepholes (`xor eax, eax`, redundant `mov`, `test r, r; jz/jnz`,
//!    `sub r, 1; jne` macro-fusion, `[rsp]` store-to-load forwarding).
//! 4. [`emit`]: baseline x86_64 + SSE2/SSE4.1 machine-code byte encoder + byte-offset relocations + DWARF `.eh_frame`.

pub mod emit;
pub mod isel;
pub mod mir;
pub mod peep;
pub mod regalloc;

use concorde_codegen::ir::{NativeCallSite, NativeFn, NativeReloc, NativeUnwind};

use crate::ir::SsaFn;
use mir::{X64CompiledFn, X64Reloc};

/// Compiles one optimized `SsaFn` to raw [`X64CompiledFn`] bytes (`None` -> seamless fallback to stencils).
pub fn compile_fn_raw(f: &SsaFn) -> Option<X64CompiledFn> {
    let mut mf = isel::select_fn(f)?;
    if !regalloc::allocate(&mut mf) {
        return None;
    }
    peep::run(&mut mf);
    emit::emit_fn(&mf)
}

/// Converts an [`X64CompiledFn`] into a linker-ready [`NativeFn`] (`bytes` + `X64*` relocs + DWARF unwind info).
pub fn into_native_fn(c: X64CompiledFn) -> NativeFn {
    let relocs = c
        .relocs
        .into_iter()
        .map(|r| match r {
            X64Reloc::Rel32Func { off, func, is_tail } => NativeReloc::X64Rel32Func { off, func, is_tail },
            X64Reloc::GotRel32Ext { off, import, is_tail } => NativeReloc::X64GotRel32Ext { off, import, is_tail },
            X64Reloc::Rel32Rodata { off, ro_off } => NativeReloc::X64Rel32Rodata { off, ro_off },
            X64Reloc::Rel32Data { off, data_off } => NativeReloc::X64Rel32Data { off, data_off },
            X64Reloc::Rel32JumpTable { off, jmptab } => NativeReloc::X64Rel32JumpTable { off, jmptab },
            X64Reloc::TlsLocalExec { off, tlv } => NativeReloc::X64TlsLocalExec { off, tlv },
            X64Reloc::TlsDescGot { off, tlv } => NativeReloc::X64TlsDescGot { off, tlv },
        })
        .collect();
    let call_sites = c
        .call_sites
        .into_iter()
        .map(|cs| NativeCallSite { call_word: cs.call_end_m1, lpad_word: cs.lpad_off, is_catch: cs.is_catch })
        .collect();
    NativeFn {
        words: Vec::new(),
        bytes: c.bytes,
        relocs,
        unwind: NativeUnwind {
            frame_bytes: c.unwind.frame_bytes,
            saved_gpr_mask: c.unwind.saved_gpr_mask,
            saved_fpr_mask: 0,
            has_fp_lr: c.unwind.has_fp,
            frameless: c.unwind.frameless,
        },
        call_sites,
    }
}

/// Compiles one optimized `SsaFn` directly to a linker-ready x86_64 [`NativeFn`] (`None` -> stencil fallback).
pub fn compile_fn(f: &SsaFn) -> Option<NativeFn> {
    compile_fn_raw(f).map(into_native_fn)
}
