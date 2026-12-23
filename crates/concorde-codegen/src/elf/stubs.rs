//! ELF `_start` crt0, static-PIE self-relocation, and musl `_Unwind_*` stub machine-code emitters.

use super::ElfKind;

fn patch_adrp(base: u32, target_vm: u64, pc: u64) -> Result<u32, String> {
    let pg = ((target_vm >> 12) as i64).wrapping_sub((pc >> 12) as i64);
    if !(-(1 << 20)..(1 << 20)).contains(&pg) {
        return Err(format!("ELF _start adrp out of range: target={target_vm:#x} pc={pc:#x}"));
    }
    Ok(base | (((pg & 3) as u32) << 29) | ((((pg >> 2) & 0x7FFFF) as u32) << 5))
}

/// Emit the 64-byte (16-word) AArch64 `_start` CRT entry stub at `stub_vaddr` calling `__libc_start_main` via GOT.
pub(super) fn emit_aarch64_start_stub(stub_vaddr: u64, main_vaddr: u64, lsm_got_vaddr: u64) -> Result<[u32; 16], String> {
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
pub(super) fn emit_x86_64_start_stub(stub_vaddr: u64, main_vaddr: u64, lsm_got_vaddr: u64) -> Result<[u8; 64], String> {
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
pub(super) fn emit_aarch64_static_pie_stub(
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
pub(super) fn emit_x86_64_static_pie_stub(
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
pub(super) fn is_musl_unwind_stub(kind: ElfKind, name: &str) -> bool {
    kind == ElfKind::LinuxMusl && name.starts_with("_Unwind_")
}

/// Byte offset inside the 32-byte local `_Unwind_*` stub block for `name`.
/// - `+0`: returns `_URC_END_OF_STACK` (`5`)
/// - `+8`: returns `0` / no-op
/// - `+16`: traps (`brk #1` / `ud2`)
pub(super) fn musl_unwind_stub_off(name: &str) -> u64 {
    match name {
        "_Unwind_Backtrace"
        | "_Unwind_RaiseException"
        | "_Unwind_ForcedUnwind"
        | "_Unwind_Resume_or_Rethrow" => 0,
        "_Unwind_Resume" => 16,
        _ => 8,
    }
}

pub(super) fn emit_aarch64_musl_unwind_stubs() -> [u32; 8] {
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

pub(super) fn emit_x86_64_musl_unwind_stubs() -> [u8; 32] {
    let mut b = [0x90u8; 32];
    // +0: mov eax, 5; ret
    b[0..6].copy_from_slice(&[0xB8, 0x05, 0x00, 0x00, 0x00, 0xC3]);
    // +8: xor eax, eax; ret
    b[8..11].copy_from_slice(&[0x31, 0xC0, 0xC3]);
    // +16: ud2
    b[16..18].copy_from_slice(&[0x0F, 0x0B]);
    b
}

