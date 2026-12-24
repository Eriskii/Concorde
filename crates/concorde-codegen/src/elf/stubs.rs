//! ELF `_start` crt0, static-PIE self-relocation, musl `_Unwind_*` stub and glibc static-part machine-code emitters.

use super::{ElfArch, ElfKind};

fn patch_adrp(base: u32, target_vm: u64, pc: u64) -> Result<u32, String> {
    let pg = ((target_vm >> 12) as i64).wrapping_sub((pc >> 12) as i64);
    if !(-(1 << 20)..(1 << 20)).contains(&pg) {
        return Err(format!("ELF _start adrp out of range: target={target_vm:#x} pc={pc:#x}"));
    }
    Ok(base | (((pg & 3) as u32) << 29) | ((((pg >> 2) & 0x7FFFF) as u32) << 5))
}

/// The AArch64 instructions that put `target` into `reg`, at `pc`.
fn aarch64_address(reg: u32, target: u64, pc: u64) -> Result<[u32; 2], String> {
    Ok([patch_adrp(0x9000_0000 | reg, target, pc)?, 0x9100_0000 | reg << 5 | reg | ((target & 0xFFF) as u32) << 10])
}

/// The four bytes for `target` in an x86-64 instruction that ends at `next_pc`.
fn x86_64_rel32(target: u64, next_pc: u64) -> Result<[u8; 4], String> {
    let rel = (target as i64).wrapping_sub(next_pc as i64);
    let rel = i32::try_from(rel).map_err(|_| format!("ELF stub: {target:#x} is out of reach of {next_pc:#x}"))?;
    Ok(rel.to_le_bytes())
}

/// A small function that calls another one of glibc's with the image's `__dso_handle` as an additional argument.
pub(super) struct DsoCall {
    pub name: &'static str,
    pub callee: &'static str,
    /// The number of the argument that is `__dso_handle`, and of one that is 0.
    dso_arg: usize,
    zero_arg: Option<usize>,
}

/// What glibc has in `libc_nonshared.a`, a static library that is part of every program, and not in `libc.so.6`: these
/// functions tell it which program or library a handler belongs to. The last one has no name in glibc: it is what a
/// shared library runs when it is unloaded, so that its handlers are called then and not when their code is gone.
pub(super) const DSO_CALLS: [DsoCall; 4] = [
    DsoCall { name: "atexit", callee: "__cxa_atexit", dso_arg: 2, zero_arg: Some(1) },
    DsoCall { name: "at_quick_exit", callee: "__cxa_at_quick_exit", dso_arg: 1, zero_arg: None },
    DsoCall { name: "pthread_atfork", callee: "__register_atfork", dso_arg: 3, zero_arg: None },
    DsoCall { name: "", callee: "__cxa_finalize", dso_arg: 0, zero_arg: None },
];
/// The place of the last one.
pub(super) const DSO_FINALIZE: usize = 3;
pub(super) const DSO_CALL_BYTES: usize = 32;

/// The code of `call` at `at`. `got` is the slot with the address of its callee.
pub(super) fn emit_dso_call(
    arch: ElfArch,
    call: &DsoCall,
    at: u64,
    dso_handle: u64,
    got: u64,
) -> Result<[u8; DSO_CALL_BYTES], String> {
    let mut code: Vec<u8> = Vec::with_capacity(DSO_CALL_BYTES);
    match arch {
        ElfArch::Aarch64 => {
            let mut w: Vec<u32> = call.zero_arg.iter().map(|&n| 0xD280_0000 | n as u32).collect(); // mov xN, #0
            w.extend(aarch64_address(call.dso_arg as u32, dso_handle, at + 4 * w.len() as u64)?);
            w.push(patch_adrp(0x9000_0010, got, at + 4 * w.len() as u64)?); // adrp x16, got
            w.push(0xF940_0210 | (((got & 0xFFF) >> 3) as u32) << 10); // ldr x16, [x16, #:lo12:got]
            w.push(0xD61F_0200); // br x16
            w.resize(DSO_CALL_BYTES / 4, 0xD503_201F); // nop
            code.extend(w.iter().flat_map(|w| w.to_le_bytes()));
        }
        ElfArch::X86_64 => {
            const ARGS: [u8; 4] = [7, 6, 2, 1]; // rdi, rsi, rdx, rcx
            if let Some(n) = call.zero_arg {
                code.extend([0x31, 0xC0 | ARGS[n] << 3 | ARGS[n]]); // xor reg, reg
            }
            code.extend([0x48, 0x8D, ARGS[call.dso_arg] << 3 | 5]); // lea reg, [rip + dso_handle]
            code.extend(x86_64_rel32(dso_handle, at + code.len() as u64 + 4)?);
            code.extend([0xFF, 0x25]); // jmp [rip + got]
            code.extend(x86_64_rel32(got, at + code.len() as u64 + 4)?);
            code.resize(DSO_CALL_BYTES, 0x90);
        }
    }
    Ok(code.try_into().expect("a stub fits"))
}

pub(super) const RUN_INIT_BYTES: usize = 112;

/// `init(argc, argv, envp)` for `__libc_start_main`: calls the functions whose addresses are at `from..to` with the same
/// arguments. (glibc from 2.34 on does this itself for a program without an `init`; before, each program had its own.)
pub(super) fn emit_run_init(arch: ElfArch, at: u64, from: u64, to: u64) -> Result<[u8; RUN_INIT_BYTES], String> {
    let mut code: Vec<u8> = Vec::with_capacity(RUN_INIT_BYTES);
    match arch {
        ElfArch::Aarch64 => {
            let ([a, b], [c, d]) = (aarch64_address(22, from, at + 32)?, aarch64_address(23, to, at + 40)?);
            let mut w = vec![
                0xA9BC_7BFD, // stp x29, x30, [sp, #-64]!
                0x9100_03FD, // mov x29, sp
                0xA901_53F3, // stp x19, x20, [sp, #16]
                0xA902_5BF5, // stp x21, x22, [sp, #32]
                0xF900_1BF7, // str x23, [sp, #48]
                0xAA00_03F3, // mov x19, x0
                0xAA01_03F4, // mov x20, x1
                0xAA02_03F5, // mov x21, x2
                a, b, c, d, // x22 = from, x23 = to
                0xEB17_02DF, // 1: cmp x22, x23
                0x5400_00E0, // b.eq 2f
                0xF840_86D0, // ldr x16, [x22], #8
                0xAA13_03E0, // mov x0, x19
                0xAA14_03E1, // mov x1, x20
                0xAA15_03E2, // mov x2, x21
                0xD63F_0200, // blr x16
                0x17FF_FFF9, // b 1b
                0xF940_1BF7, // 2: ldr x23, [sp, #48]
                0xA942_5BF5, // ldp x21, x22, [sp, #32]
                0xA941_53F3, // ldp x19, x20, [sp, #16]
                0xA8C4_7BFD, // ldp x29, x30, [sp], #64
                0xD65F_03C0, // ret
            ];
            w.resize(RUN_INIT_BYTES / 4, 0xD503_201F); // nop
            code.extend(w.iter().flat_map(|w: &u32| w.to_le_bytes()));
        }
        ElfArch::X86_64 => {
            code.extend([0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56]); // push rbx, rbp, r12, r13, r14
            code.extend([0x89, 0xFB, 0x48, 0x89, 0xF5, 0x49, 0x89, 0xD4]); // mov ebx, edi; mov rbp, rsi; mov r12, rdx
            code.extend([0x4C, 0x8D, 0x2D]); // lea r13, [rip + from]
            code.extend(x86_64_rel32(from, at + code.len() as u64 + 4)?);
            code.extend([0x4C, 0x8D, 0x35]); // lea r14, [rip + to]
            code.extend(x86_64_rel32(to, at + code.len() as u64 + 4)?);
            code.extend([0x4D, 0x39, 0xF5, 0x74, 0x12]); // 1: cmp r13, r14; je 2f
            code.extend([0x89, 0xDF, 0x48, 0x89, 0xEE, 0x4C, 0x89, 0xE2]); // mov edi, ebx; mov rsi, rbp; mov rdx, r12
            code.extend([0x41, 0xFF, 0x55, 0x00]); // call [r13]
            code.extend([0x49, 0x83, 0xC5, 0x08, 0xEB, 0xE9]); // add r13, 8; jmp 1b
            code.extend([0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3]); // 2: pop r14, r13, r12, rbp, rbx; ret
            code.resize(RUN_INIT_BYTES, 0x90);
        }
    }
    Ok(code.try_into().expect("a stub fits"))
}

/// Emit the 64-byte (16-word) AArch64 `_start` CRT entry stub at `stub_vaddr` calling `__libc_start_main` via GOT.
/// `init`: a function of the program that runs its constructors, if it has some.
pub(super) fn emit_aarch64_start_stub(
    stub_vaddr: u64,
    main_vaddr: u64,
    lsm_got_vaddr: u64,
    init: Option<u64>,
) -> Result<[u32; 16], String> {
    if let Some(init) = init {
        let mut w = emit_aarch64_start_stub(stub_vaddr + 4, main_vaddr, lsm_got_vaddr, None)?;
        w.copy_within(7..14, 8); // (what follows `init` moves by one, which its addresses above account for)
        w[6..8].copy_from_slice(&aarch64_address(3, init, stub_vaddr + 24)?);
        return Ok(w);
    }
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
/// `init`: as above.
pub(super) fn emit_x86_64_start_stub(
    stub_vaddr: u64,
    main_vaddr: u64,
    lsm_got_vaddr: u64,
    init: Option<u64>,
) -> Result<[u8; 64], String> {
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
    if let Some(init) = init {
        push(&mut b, &mut p, &[0x48, 0x8D, 0x0D]); // lea rcx, [rip + rel32(init)]
        let rel = x86_64_rel32(init, stub_vaddr + p as u64 + 4)?;
        push(&mut b, &mut p, &rel);
    } else {
        push(&mut b, &mut p, &[0x31, 0xC9]); // xor ecx, ecx (init = NULL)
    }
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

