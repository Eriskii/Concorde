//! Comprehensive verification suite for the Wave 41 `x86_64` variable-byte-stencil GPU + CPU Twin backend:
//! 1. Pure-Rust `x86_exec` machine-code step-emulator executing real emitted `x86_64` ELF64 code (64/128-bit math,
//!    overflow + `OP_BR_OVF`, SSE2 FP + NaN-exact `fcmp`, SysV AMD64 multi-arg/XMM/stack/`sret` calls & recursion,
//!    memory + `rep movsb`, atomics + `lock cmpxchg16b`, 9-slot register cache, Variant-II `%fs:0` TLS) and asserting
//!    exact value parity.
//! 2. GPU Safety Rule 0 bit-for-bit twin proofs (`Metal GPU bytes == CPU Twin bytes`) for `x86_64-unknown-linux-gnu`,
//!    `x86_64-unknown-linux-musl`, and `x86_64-apple-darwin`.
//! 3. Container & disassembly validation via `llvm-readobj --all`, `llvm-objdump -d --dwarf=frames`,
//!    `/usr/bin/otool -hlv`, and `/usr/bin/codesign --verify`.

use std::process::Command;

use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::elf::{ElfConfig, compile_bytes, compile_bytes_gpu};
use concorde_codegen::ir::{Caps, LPAD_CATCH, ModuleBuf, Op, RelocTarget};
use concorde_codegen::opcodes::*;
use concorde_codegen::x86::compile_macho_bytes;
use concorde_gpu::MetalContext;

const LLVM_READOBJ: &str =
    "/Users/eris/.rustup/toolchains/nightly-2026-11-02-aarch64-apple-darwin/lib/rustlib/aarch64-apple-darwin/bin/llvm-readobj";
const LLVM_OBJDUMP: &str =
    "/Users/eris/.rustup/toolchains/nightly-2026-11-02-aarch64-apple-darwin/lib/rustlib/aarch64-apple-darwin/bin/llvm-objdump";

// ============================================================================
// Pure-Rust x86_64 Machine-Code Step-Emulator (`x86_exec`)
// ============================================================================

struct X86Cpu {
    mem: Vec<u8>,
    base_va: u64,
    regs: [u64; 16],
    xmm: [[u8; 16]; 16],
    rip: u64,
    fs_base: u64,
    cf: bool,
    pf: bool,
    zf: bool,
    sf: bool,
    of: bool,
}

impl X86Cpu {
    fn from_elf(elf: &[u8]) -> (Self, u64) {
        // Parse ELF64 `PT_LOAD` & `PT_TLS` program headers, map into a contiguous memory buffer.
        assert_eq!(&elf[0..4], b"\x7FELF");
        assert_eq!(u16::from_le_bytes(elf[18..20].try_into().unwrap()), 62, "expected EM_X86_64");
        let phoff = u64::from_le_bytes(elf[32..40].try_into().unwrap()) as usize;
        let phentsize = u16::from_le_bytes(elf[54..56].try_into().unwrap()) as usize;
        let phnum = u16::from_le_bytes(elf[56..58].try_into().unwrap()) as usize;

        let mut max_end = 0u64;
        let mut tls_filesz = 0u64;
        let mut tls_memsz = 0u64;
        let mut tls_off = 0usize;
        let mut tls_align = 16u64;
        for i in 0..phnum {
            let p = phoff + i * phentsize;
            let p_type = u32::from_le_bytes(elf[p..p + 4].try_into().unwrap());
            let p_offset = u64::from_le_bytes(elf[p + 8..p + 16].try_into().unwrap()) as usize;
            let p_vaddr = u64::from_le_bytes(elf[p + 16..p + 24].try_into().unwrap());
            let p_filesz = u64::from_le_bytes(elf[p + 32..p + 40].try_into().unwrap());
            let p_memsz = u64::from_le_bytes(elf[p + 40..p + 48].try_into().unwrap());
            let p_align = u64::from_le_bytes(elf[p + 48..p + 56].try_into().unwrap());
            if p_type == 1 {
                max_end = max_end.max(p_vaddr + p_memsz);
            } else if p_type == 7 {
                tls_off = p_offset;
                tls_filesz = p_filesz;
                tls_memsz = p_memsz;
                tls_align = p_align.max(16);
            }
        }
        let img_end = (max_end + 0xFFF) & !0xFFF;
        // Layout: [0..img_end] ELF image, [img_end..+4KB] Variant-II TLS + TCB, [stack_lo..stack_hi] 64 KiB stack.
        let tls_block_end = img_end + 0x800;
        let tcb_va = (tls_block_end + tls_align - 1) & !(tls_align - 1);
        let stack_lo = tcb_va + 0x1000;
        let stack_hi = stack_lo + 0x10000;
        let mut mem = vec![0u8; stack_hi as usize];

        for i in 0..phnum {
            let p = phoff + i * phentsize;
            let p_type = u32::from_le_bytes(elf[p..p + 4].try_into().unwrap());
            if p_type == 1 {
                let p_offset = u64::from_le_bytes(elf[p + 8..p + 16].try_into().unwrap()) as usize;
                let p_vaddr = u64::from_le_bytes(elf[p + 16..p + 24].try_into().unwrap()) as usize;
                let p_filesz = u64::from_le_bytes(elf[p + 32..p + 40].try_into().unwrap()) as usize;
                mem[p_vaddr..p_vaddr + p_filesz].copy_from_slice(&elf[p_offset..p_offset + p_filesz]);
            }
        }
        // Populate Variant-II TLS: `[fs_base - aligned_memsz .. fs_base]` with `.tdata` at start, `.tbss` zeroed,
        // and self-pointer at `[fs_base] = fs_base` (exact x86_64 Linux ABI!).
        if tls_memsz > 0 {
            let aligned = (tls_memsz + tls_align - 1) & !(tls_align - 1);
            let start = (tcb_va - aligned) as usize;
            mem[start..start + tls_filesz as usize].copy_from_slice(&elf[tls_off..tls_off + tls_filesz as usize]);
        }
        mem[tcb_va as usize..tcb_va as usize + 8].copy_from_slice(&tcb_va.to_le_bytes());

        // Find `main` symbol address from `.symtab` or fallback to `e_entry + 64`.
        let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
        let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
        let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
        let mut main_va = u64::from_le_bytes(elf[24..32].try_into().unwrap()) + 64;
        for i in 0..shnum {
            let s = shoff + i * shentsize;
            let sh_type = u32::from_le_bytes(elf[s + 4..s + 8].try_into().unwrap());
            if sh_type == 2 {
                // SHT_SYMTAB
                let sym_off = u64::from_le_bytes(elf[s + 24..s + 32].try_into().unwrap()) as usize;
                let sym_sz = u64::from_le_bytes(elf[s + 32..s + 40].try_into().unwrap()) as usize;
                let str_idx = u32::from_le_bytes(elf[s + 40..s + 44].try_into().unwrap()) as usize;
                let ss = shoff + str_idx * shentsize;
                let str_off = u64::from_le_bytes(elf[ss + 24..ss + 32].try_into().unwrap()) as usize;
                for j in 0..(sym_sz / 24) {
                    let at = sym_off + j * 24;
                    let name_off = u32::from_le_bytes(elf[at..at + 4].try_into().unwrap()) as usize;
                    let end = elf[str_off + name_off..].iter().position(|&b| b == 0).unwrap_or(0);
                    let name = &elf[str_off + name_off..str_off + name_off + end];
                    if name == b"main" {
                        main_va = u64::from_le_bytes(elf[at + 8..at + 16].try_into().unwrap());
                        break;
                    }
                }
            }
        }

        let mut regs = [0u64; 16];
        regs[4] = stack_hi - 16; // rsp (16-byte aligned before call)
        // Sentinel callee-saved values so we can verify callee-saved ABI preservation!
        regs[3] = 0xCAFE_0003; // rbx
        regs[5] = 0xCAFE_0005; // rbp
        regs[12] = 0xCAFE_0012; // r12
        regs[13] = 0xCAFE_0013; // r13
        regs[14] = 0xCAFE_0014; // r14
        regs[15] = 0xCAFE_0015; // r15
        (
            Self {
                mem,
                base_va: 0,
                regs,
                xmm: [[0u8; 16]; 16],
                rip: main_va,
                fs_base: tcb_va,
                cf: false,
                pf: false,
                zf: false,
                sf: false,
                of: false,
            },
            main_va,
        )
    }

    fn r8(&self, a: u64) -> u8 {
        self.mem[(a - self.base_va) as usize]
    }
    fn r16(&self, a: u64) -> u16 {
        let i = (a - self.base_va) as usize;
        u16::from_le_bytes(self.mem[i..i + 2].try_into().unwrap())
    }
    fn r32(&self, a: u64) -> u32 {
        let i = (a - self.base_va) as usize;
        u32::from_le_bytes(self.mem[i..i + 4].try_into().unwrap())
    }
    fn r64(&self, a: u64) -> u64 {
        let i = (a - self.base_va) as usize;
        u64::from_le_bytes(self.mem[i..i + 8].try_into().unwrap())
    }
    fn r_sz(&self, a: u64, sz: u8) -> u64 {
        match sz {
            1 => self.r8(a) as u64,
            2 => self.r16(a) as u64,
            4 => self.r32(a) as u64,
            _ => self.r64(a),
        }
    }
    fn w8(&mut self, a: u64, v: u8) {
        self.mem[(a - self.base_va) as usize] = v;
    }
    fn w16(&mut self, a: u64, v: u16) {
        let i = (a - self.base_va) as usize;
        self.mem[i..i + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn w32(&mut self, a: u64, v: u32) {
        let i = (a - self.base_va) as usize;
        self.mem[i..i + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn w64(&mut self, a: u64, v: u64) {
        let i = (a - self.base_va) as usize;
        self.mem[i..i + 8].copy_from_slice(&v.to_le_bytes());
    }
    fn w_sz(&mut self, a: u64, sz: u8, v: u64) {
        match sz {
            1 => self.w8(a, v as u8),
            2 => self.w16(a, v as u16),
            4 => self.w32(a, v as u32),
            _ => self.w64(a, v),
        }
    }

    fn fetch8(&mut self) -> u8 {
        let v = self.r8(self.rip);
        self.rip += 1;
        v
    }
    fn fetch16(&mut self) -> u16 {
        let v = self.r16(self.rip);
        self.rip += 2;
        v
    }
    fn fetch32(&mut self) -> u32 {
        let v = self.r32(self.rip);
        self.rip += 4;
        v
    }
    fn fetch64(&mut self) -> u64 {
        let v = self.r64(self.rip);
        self.rip += 8;
        v
    }

    fn get_reg(&self, r: usize, sz: u8, has_rex: bool) -> u64 {
        match sz {
            1 if !has_rex && r >= 4 && r < 8 => (self.regs[r - 4] >> 8) & 0xFF,
            1 => self.regs[r] & 0xFF,
            2 => self.regs[r] & 0xFFFF,
            4 => self.regs[r] & 0xFFFF_FFFF,
            _ => self.regs[r],
        }
    }
    fn set_reg(&mut self, r: usize, sz: u8, has_rex: bool, v: u64) {
        match sz {
            1 if !has_rex && r >= 4 && r < 8 => {
                self.regs[r - 4] = (self.regs[r - 4] & !0xFF00) | ((v & 0xFF) << 8);
            }
            1 => self.regs[r] = (self.regs[r] & !0xFF) | (v & 0xFF),
            2 => self.regs[r] = (self.regs[r] & !0xFFFF) | (v & 0xFFFF),
            4 => self.regs[r] = v & 0xFFFF_FFFF, // 32-bit write zero-extends to 64-bit!
            _ => self.regs[r] = v,
        }
    }

    fn xmm_f32(&self, r: usize) -> f32 {
        f32::from_le_bytes(self.xmm[r][0..4].try_into().unwrap())
    }
    fn xmm_f64(&self, r: usize) -> f64 {
        f64::from_le_bytes(self.xmm[r][0..8].try_into().unwrap())
    }
    fn set_xmm_f32(&mut self, r: usize, v: f32) {
        self.xmm[r][0..4].copy_from_slice(&v.to_le_bytes());
    }
    fn set_xmm_f64(&mut self, r: usize, v: f64) {
        self.xmm[r][0..8].copy_from_slice(&v.to_le_bytes());
    }

    fn set_zsp(&mut self, v: u64, sz: u8) {
        let bits = (sz as u32) * 8;
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let m = v & mask;
        self.zf = m == 0;
        self.sf = ((m >> (bits - 1)) & 1) != 0;
        self.pf = (m as u8).count_ones() % 2 == 0;
    }

    fn alu_add(&mut self, a: u64, b: u64, cin: bool, sz: u8) -> u64 {
        let bits = (sz as u32) * 8;
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let ua = (a & mask) as u128;
        let ub = (b & mask) as u128;
        let r = ua + ub + u128::from(cin);
        let res = (r as u64) & mask;
        self.cf = (r >> bits) != 0;
        let s_a = (a >> (bits - 1)) & 1;
        let s_b = (b >> (bits - 1)) & 1;
        let s_r = (res >> (bits - 1)) & 1;
        self.of = (s_a == s_b) && (s_r != s_a);
        self.set_zsp(res, sz);
        res
    }

    fn alu_sub(&mut self, a: u64, b: u64, bin: bool, sz: u8) -> u64 {
        let bits = (sz as u32) * 8;
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        let ua = (a & mask) as u128;
        let ub = (b & mask) as u128 + u128::from(bin);
        self.cf = ua < ub;
        let res = (ua.wrapping_sub(ub) as u64) & mask;
        let s_a = (a >> (bits - 1)) & 1;
        let s_b = (b >> (bits - 1)) & 1;
        let s_r = (res >> (bits - 1)) & 1;
        self.of = (s_a != s_b) && (s_r != s_a);
        self.set_zsp(res, sz);
        res
    }

    fn eval_cc(&self, cc: u8) -> bool {
        match cc & 0xF {
            0x0 => self.of,
            0x1 => !self.of,
            0x2 => self.cf,
            0x3 => !self.cf,
            0x4 => self.zf,
            0x5 => !self.zf,
            0x6 => self.cf || self.zf,
            0x7 => !self.cf && !self.zf,
            0x8 => self.sf,
            0x9 => !self.sf,
            0xA => self.pf,
            0xB => !self.pf,
            0xC => self.sf != self.of,
            0xD => self.sf == self.of,
            0xE => self.zf || (self.sf != self.of),
            0xF => !self.zf && (self.sf == self.of),
            _ => unreachable!(),
        }
    }

    /// Decodes ModRM (+ optional SIB/disp). Returns `(reg_field, Option<mem_addr>, rm_reg)`.
    fn decode_modrm(&mut self, rex_r: u8, rex_x: u8, rex_b: u8, fs_seg: bool) -> (usize, Option<u64>, usize) {
        let m = self.fetch8();
        let md = m >> 6;
        let reg = (((m >> 3) & 7) | (rex_r << 3)) as usize;
        let rm_lo = m & 7;
        let rm = (rm_lo | (rex_b << 3)) as usize;
        if md == 3 {
            return (reg, None, rm);
        }
        let mut ea: u64 = if rm_lo == 4 {
            // SIB
            let sib = self.fetch8();
            let scale = sib >> 6;
            let idx = (((sib >> 3) & 7) | (rex_x << 3)) as usize;
            let base_lo = sib & 7;
            let base = (base_lo | (rex_b << 3)) as usize;
            let b_val = if md == 0 && base_lo == 5 {
                let d = self.fetch32() as i32 as i64 as u64;
                d
            } else {
                self.regs[base]
            };
            let i_val = if idx == 4 { 0 } else { self.regs[idx].wrapping_shl(scale as u32) };
            b_val.wrapping_add(i_val)
        } else if md == 0 && rm_lo == 5 {
            let disp = self.fetch32() as i32 as i64 as u64;
            self.rip.wrapping_add(disp)
        } else {
            self.regs[rm]
        };
        if md == 1 {
            let disp = self.fetch8() as i8 as i64 as u64;
            ea = ea.wrapping_add(disp);
        } else if md == 2 {
            let disp = self.fetch32() as i32 as i64 as u64;
            ea = ea.wrapping_add(disp);
        }
        if fs_seg {
            ea = ea.wrapping_add(self.fs_base);
        }
        (reg, Some(ea), rm)
    }

    /// Run starting at `entry` with a sentinel return address until `main` returns.
    fn run_fn(&mut self, entry: u64) -> (u64, u64) {
        const HALT_PC: u64 = 0xDEAD_BEEF_0000_0000;
        self.regs[4] -= 8;
        self.w64(self.regs[4], HALT_PC);
        self.rip = entry;
        let mut steps = 0usize;
        while self.rip != HALT_PC {
            steps += 1;
            assert!(steps < 500_000, "x86_exec step limit exceeded at rip={:#x}", self.rip);
            self.step();
        }
        // Verify callee-saved ABI registers were preserved!
        assert_eq!(self.regs[3], 0xCAFE_0003, "callee-saved rbx clobbered!");
        assert_eq!(self.regs[5], 0xCAFE_0005, "callee-saved rbp clobbered!");
        assert_eq!(self.regs[12], 0xCAFE_0012, "callee-saved r12 clobbered!");
        assert_eq!(self.regs[13], 0xCAFE_0013, "callee-saved r13 clobbered!");
        assert_eq!(self.regs[14], 0xCAFE_0014, "callee-saved r14 clobbered!");
        assert_eq!(self.regs[15], 0xCAFE_0015, "callee-saved r15 clobbered!");
        (self.regs[0], self.regs[2])
    }

    fn step(&mut self) {
        let start_pc = self.rip;
        let (mut p66, mut pf2, mut pf3, mut fs_seg, mut _lock) = (false, false, false, false, false);
        let (mut has_rex, mut rex_w, mut rex_r, mut rex_x, mut rex_b) = (false, false, 0u8, 0u8, 0u8);

        let opc = loop {
            let b = self.fetch8();
            match b {
                0x66 => p66 = true,
                0xF2 => pf2 = true,
                0xF3 => pf3 = true,
                0x64 => fs_seg = true,
                0xF0 => _lock = true,
                0x40..=0x4F => {
                    has_rex = true;
                    rex_w = (b & 8) != 0;
                    rex_r = (b >> 2) & 1;
                    rex_x = (b >> 1) & 1;
                    rex_b = b & 1;
                }
                _ => break b,
            }
        };
        let op_sz: u8 = if rex_w { 8 } else if p66 { 2 } else { 4 };

        match opc {
            0x90 => {} // nop
            // PUSH r64 / POP r64
            0x50..=0x57 => {
                let r = ((opc - 0x50) | (rex_b << 3)) as usize;
                let v = self.regs[r];
                self.regs[4] -= 8;
                self.w64(self.regs[4], v);
            }
            0x58..=0x5F => {
                let r = ((opc - 0x58) | (rex_b << 3)) as usize;
                let v = self.r64(self.regs[4]);
                self.regs[4] += 8;
                self.regs[r] = v;
            }
            // CALL rel32 / JMP rel32 / JMP rel8 / RET
            0xE8 => {
                let rel = self.fetch32() as i32 as i64;
                let ret_pc = self.rip;
                self.regs[4] -= 8;
                self.w64(self.regs[4], ret_pc);
                self.rip = (ret_pc as i64).wrapping_add(rel) as u64;
            }
            0xE9 => {
                let rel = self.fetch32() as i32 as i64;
                self.rip = (self.rip as i64).wrapping_add(rel) as u64;
            }
            0xEB => {
                let rel = self.fetch8() as i8 as i64;
                self.rip = (self.rip as i64).wrapping_add(rel) as u64;
            }
            0xC3 => {
                let ret_pc = self.r64(self.regs[4]);
                self.regs[4] += 8;
                self.rip = ret_pc;
            }
            // Jcc rel8
            0x70..=0x7F => {
                let rel = self.fetch8() as i8 as i64;
                if self.eval_cc(opc - 0x70) {
                    self.rip = (self.rip as i64).wrapping_add(rel) as u64;
                }
            }
            // REP MOVSB
            0xA4 => {
                if pf3 {
                    let mut n = self.regs[1];
                    let mut src = self.regs[6];
                    let mut dst = self.regs[7];
                    while n > 0 {
                        let v = self.r8(src);
                        self.w8(dst, v);
                        src += 1;
                        dst += 1;
                        n -= 1;
                    }
                    self.regs[1] = 0;
                    self.regs[6] = src;
                    self.regs[7] = dst;
                } else {
                    let v = self.r8(self.regs[6]);
                    self.w8(self.regs[7], v);
                    self.regs[6] += 1;
                    self.regs[7] += 1;
                }
            }
            // MOV r/m, r & MOV r, r/m (8-bit and 16/32/64-bit)
            0x88 | 0x89 => {
                let sz = if opc == 0x88 { 1 } else { op_sz };
                let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                let v = self.get_reg(reg, sz, has_rex);
                if let Some(a) = ea { self.w_sz(a, sz, v); } else { self.set_reg(rm, sz, has_rex, v); }
            }
            0x8A | 0x8B => {
                let sz = if opc == 0x8A { 1 } else { op_sz };
                let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                let v = if let Some(a) = ea { self.r_sz(a, sz) } else { self.get_reg(rm, sz, has_rex) };
                self.set_reg(reg, sz, has_rex, v);
            }
            // LEA
            0x8D => {
                let (reg, ea, _) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                let a = ea.expect("LEA requires memory operand");
                self.set_reg(reg, op_sz, has_rex, a);
            }
            // MOV r, imm32/imm64
            0xB8..=0xBF => {
                let r = ((opc - 0xB8) | (rex_b << 3)) as usize;
                let v = if rex_w { self.fetch64() } else if p66 { self.fetch16() as u64 } else { self.fetch32() as u64 };
                self.set_reg(r, op_sz, has_rex, v);
            }
            // MOV r/m, imm
            0xC6 | 0xC7 => {
                let sz = if opc == 0xC6 { 1 } else { op_sz };
                let (_, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                let imm = match sz {
                    1 => self.fetch8() as u64,
                    2 => self.fetch16() as u64,
                    _ => self.fetch32() as i32 as i64 as u64,
                };
                if let Some(a) = ea { self.w_sz(a, sz, imm); } else { self.set_reg(rm, sz, has_rex, imm); }
            }
            // MOVSXD r64, r/m32
            0x63 => {
                let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                let v = if let Some(a) = ea { self.r32(a) } else { self.get_reg(rm, 4, has_rex) as u32 };
                self.set_reg(reg, op_sz, has_rex, v as i32 as i64 as u64);
            }
            // XCHG r/m, r
            0x86 | 0x87 => {
                let sz = if opc == 0x86 { 1 } else { op_sz };
                let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                let a = self.get_reg(reg, sz, has_rex);
                let b = if let Some(addr) = ea { self.r_sz(addr, sz) } else { self.get_reg(rm, sz, has_rex) };
                self.set_reg(reg, sz, has_rex, b);
                if let Some(addr) = ea { self.w_sz(addr, sz, a); } else { self.set_reg(rm, sz, has_rex, a); }
            }
            // CDQ / CQO / CWD
            0x99 => {
                if rex_w {
                    self.regs[2] = ((self.regs[0] as i64) >> 63) as u64;
                } else if p66 {
                    let s = ((self.regs[0] as i16) >> 15) as u16;
                    self.set_reg(2, 2, false, s as u64);
                } else {
                    let s = ((self.regs[0] as i32) >> 31) as u32;
                    self.regs[2] = s as u64;
                }
            }
            // CBW / CWDE / CDQE
            0x98 => {
                if rex_w {
                    self.regs[0] = (self.regs[0] as i32 as i64) as u64;
                } else if p66 {
                    let v = (self.regs[0] as i8 as i16) as u16;
                    self.set_reg(0, 2, false, v as u64);
                } else {
                    self.regs[0] = (self.regs[0] as i16 as i32) as u32 as u64;
                }
            }
            // ALU r/m, r (ADD=00/01, OR=08/09, ADC=10/11, SBB=18/19, AND=20/21, SUB=28/29, XOR=30/31, CMP=38/39)
            0x00 | 0x01 | 0x08 | 0x09 | 0x10 | 0x11 | 0x18 | 0x19 | 0x20 | 0x21 | 0x28 | 0x29 | 0x30 | 0x31 | 0x38
            | 0x39 => {
                let sz = if (opc & 1) == 0 { 1 } else { op_sz };
                let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                let dst = if let Some(a) = ea { self.r_sz(a, sz) } else { self.get_reg(rm, sz, has_rex) };
                let src = self.get_reg(reg, sz, has_rex);
                let res = self.exec_alu(opc >> 3, dst, src, sz);
                if (opc >> 3) != 7 {
                    if let Some(a) = ea { self.w_sz(a, sz, res); } else { self.set_reg(rm, sz, has_rex, res); }
                }
            }
            // XOR/AND/OR/ADD/SUB eax, imm32 (0x35 = xor eax, imm32; 0x25 = and; etc.)
            0x05 | 0x0D | 0x25 | 0x2D | 0x35 | 0x3D => {
                let imm = if p66 && !rex_w { self.fetch16() as u64 } else { self.fetch32() as i32 as i64 as u64 };
                let dst = self.get_reg(0, op_sz, has_rex);
                let res = self.exec_alu(opc >> 3, dst, imm, op_sz);
                if (opc >> 3) != 7 {
                    self.set_reg(0, op_sz, has_rex, res);
                }
            }
            // Group 1 ALU r/m, imm (0x80, 0x81, 0x83)
            0x80 | 0x81 | 0x83 => {
                let sz = if opc == 0x80 { 1 } else { op_sz };
                let (sub, ea, rm) = self.decode_modrm(0, rex_x, rex_b, fs_seg);
                let imm = match opc {
                    0x80 => self.fetch8() as u64,
                    0x83 => self.fetch8() as i8 as i64 as u64,
                    _ => if sz == 2 { self.fetch16() as u64 } else { self.fetch32() as i32 as i64 as u64 },
                };
                let dst = if let Some(a) = ea { self.r_sz(a, sz) } else { self.get_reg(rm, sz, has_rex) };
                let res = self.exec_alu(sub as u8, dst, imm, sz);
                if sub != 7 {
                    if let Some(a) = ea { self.w_sz(a, sz, res); } else { self.set_reg(rm, sz, has_rex, res); }
                }
            }
            // TEST r/m, r (0x84/0x85)
            0x84 | 0x85 => {
                let sz = if opc == 0x84 { 1 } else { op_sz };
                let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                let a = if let Some(addr) = ea { self.r_sz(addr, sz) } else { self.get_reg(rm, sz, has_rex) };
                let b = self.get_reg(reg, sz, has_rex);
                self.cf = false;
                self.of = false;
                self.set_zsp(a & b, sz);
            }
            // Shifts (0xC0/C1 imm8, 0xD0/D1 by 1, 0xD2/D3 by CL)
            0xC0 | 0xC1 | 0xD0 | 0xD1 | 0xD2 | 0xD3 => {
                let sz = if (opc & 1) == 0 { 1 } else { op_sz };
                let (sub, ea, rm) = self.decode_modrm(0, rex_x, rex_b, fs_seg);
                let cnt = match opc {
                    0xC0 | 0xC1 => self.fetch8() as u32,
                    0xD0 | 0xD1 => 1,
                    _ => (self.regs[1] & 0xFF) as u32,
                };
                let mask_cnt = if sz == 8 { 63 } else { 31 };
                let c = cnt & mask_cnt;
                let v = if let Some(a) = ea { self.r_sz(a, sz) } else { self.get_reg(rm, sz, has_rex) };
                let bits = (sz as u32) * 8;
                let wmask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
                let res = if c == 0 {
                    v
                } else {
                    match sub {
                        4 => {
                            let r = (v.wrapping_shl(c)) & wmask;
                            self.set_zsp(r, sz);
                            r
                        }
                        5 => {
                            let r = (v & wmask).wrapping_shr(c);
                            self.set_zsp(r, sz);
                            r
                        }
                        7 => {
                            let sv: i64 = match sz {
                                1 => (v as i8) as i64,
                                2 => (v as i16) as i64,
                                4 => (v as i32) as i64,
                                _ => v as i64,
                            };
                            let r = ((sv.wrapping_shr(c)) as u64) & wmask;
                            self.set_zsp(r, sz);
                            r
                        }
                        _ => panic!("unhandled shift sub={sub} at {start_pc:#x}"),
                    }
                };
                if let Some(a) = ea { self.w_sz(a, sz, res); } else { self.set_reg(rm, sz, has_rex, res); }
            }
            // Group 3 (0xF6/0xF7): TEST imm, NOT, NEG, MUL, IMUL, DIV, IDIV
            0xF6 | 0xF7 => {
                let sz = if opc == 0xF6 { 1 } else { op_sz };
                let (sub, ea, rm) = self.decode_modrm(0, rex_x, rex_b, fs_seg);
                let v = if let Some(a) = ea { self.r_sz(a, sz) } else { self.get_reg(rm, sz, has_rex) };
                match sub {
                    0 | 1 => {
                        let imm = match sz {
                            1 => self.fetch8() as u64,
                            2 => self.fetch16() as u64,
                            _ => self.fetch32() as i32 as i64 as u64,
                        };
                        self.cf = false;
                        self.of = false;
                        self.set_zsp(v & imm, sz);
                    }
                    2 => {
                        let r = !v;
                        if let Some(a) = ea { self.w_sz(a, sz, r); } else { self.set_reg(rm, sz, has_rex, r); }
                    }
                    3 => {
                        let r = self.alu_sub(0, v, false, sz);
                        if let Some(a) = ea { self.w_sz(a, sz, r); } else { self.set_reg(rm, sz, has_rex, r); }
                    }
                    4 => {
                        // MUL
                        match sz {
                            1 => {
                                let p = ((self.regs[0] & 0xFF) as u16) * ((v & 0xFF) as u16);
                                self.set_reg(0, 2, false, p as u64);
                                self.cf = (p >> 8) != 0;
                                self.of = self.cf;
                            }
                            2 => {
                                let p = ((self.regs[0] & 0xFFFF) as u32) * ((v & 0xFFFF) as u32);
                                self.set_reg(0, 2, false, p as u64);
                                self.set_reg(2, 2, false, (p >> 16) as u64);
                                self.cf = (p >> 16) != 0;
                                self.of = self.cf;
                            }
                            4 => {
                                let p = ((self.regs[0] & 0xFFFF_FFFF) as u64) * ((v & 0xFFFF_FFFF) as u64);
                                self.regs[0] = p & 0xFFFF_FFFF;
                                self.regs[2] = p >> 32;
                                self.cf = (p >> 32) != 0;
                                self.of = self.cf;
                            }
                            _ => {
                                let p = (self.regs[0] as u128) * (v as u128);
                                self.regs[0] = p as u64;
                                self.regs[2] = (p >> 64) as u64;
                                self.cf = (p >> 64) != 0;
                                self.of = self.cf;
                            }
                        }
                    }
                    5 => {
                        // IMUL 1-operand
                        match sz {
                            1 => {
                                let p = (self.regs[0] as i8 as i16) * (v as i8 as i16);
                                self.set_reg(0, 2, false, p as u16 as u64);
                                self.cf = (p as i8 as i16) != p;
                                self.of = self.cf;
                            }
                            2 => {
                                let p = (self.regs[0] as i16 as i32) * (v as i16 as i32);
                                self.set_reg(0, 2, false, p as u16 as u64);
                                self.set_reg(2, 2, false, ((p >> 16) as u16) as u64);
                                self.cf = (p as i16 as i32) != p;
                                self.of = self.cf;
                            }
                            4 => {
                                let p = (self.regs[0] as i32 as i64) * (v as i32 as i64);
                                self.regs[0] = (p as u32) as u64;
                                self.regs[2] = ((p >> 32) as u32) as u64;
                                self.cf = (p as i32 as i64) != p;
                                self.of = self.cf;
                            }
                            _ => {
                                let p = (self.regs[0] as i64 as i128) * (v as i64 as i128);
                                self.regs[0] = p as u64;
                                self.regs[2] = (p >> 64) as u64;
                                self.cf = (p as i64 as i128) != p;
                                self.of = self.cf;
                            }
                        }
                    }
                    6 => {
                        // DIV
                        match sz {
                            1 => {
                                let n = (self.regs[0] & 0xFFFF) as u16;
                                let d = (v & 0xFF) as u16;
                                let q = (n / d) as u8;
                                let r = (n % d) as u8;
                                self.set_reg(0, 2, false, (q as u64) | ((r as u64) << 8));
                            }
                            2 => {
                                let n = ((self.regs[2] & 0xFFFF) << 16) | (self.regs[0] & 0xFFFF);
                                let d = v & 0xFFFF;
                                self.set_reg(0, 2, false, n / d);
                                self.set_reg(2, 2, false, n % d);
                            }
                            4 => {
                                let n = ((self.regs[2] & 0xFFFF_FFFF) << 32) | (self.regs[0] & 0xFFFF_FFFF);
                                let d = v & 0xFFFF_FFFF;
                                self.regs[0] = (n / d) & 0xFFFF_FFFF;
                                self.regs[2] = (n % d) & 0xFFFF_FFFF;
                            }
                            _ => {
                                let n = ((self.regs[2] as u128) << 64) | (self.regs[0] as u128);
                                let d = v as u128;
                                self.regs[0] = (n / d) as u64;
                                self.regs[2] = (n % d) as u64;
                            }
                        }
                    }
                    7 => {
                        // IDIV
                        match sz {
                            1 => {
                                let n = self.regs[0] as i16;
                                let d = v as i8 as i16;
                                let q = (n / d) as i8 as u8;
                                let r = (n % d) as i8 as u8;
                                self.set_reg(0, 2, false, (q as u64) | ((r as u64) << 8));
                            }
                            2 => {
                                let n = (((self.regs[2] as u16) as u32) << 16 | (self.regs[0] as u16) as u32) as i32;
                                let d = v as i16 as i32;
                                self.set_reg(0, 2, false, (n / d) as i16 as u16 as u64);
                                self.set_reg(2, 2, false, (n % d) as i16 as u16 as u64);
                            }
                            4 => {
                                let n = (((self.regs[2] as u32) as u64) << 32 | (self.regs[0] as u32) as u64) as i64;
                                let d = v as i32 as i64;
                                self.regs[0] = ((n / d) as i32 as u32) as u64;
                                self.regs[2] = ((n % d) as i32 as u32) as u64;
                            }
                            _ => {
                                let n = (((self.regs[2] as u128) << 64) | (self.regs[0] as u128)) as i128;
                                let d = v as i64 as i128;
                                self.regs[0] = (n / d) as i64 as u64;
                                self.regs[2] = (n % d) as i64 as u64;
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
            // Group 5 (0xFF): CALL r/m64 (/2), JMP r/m64 (/4)
            0xFF => {
                let (sub, ea, rm) = self.decode_modrm(0, rex_x, rex_b, fs_seg);
                let target = if let Some(a) = ea { self.r64(a) } else { self.regs[rm] };
                match sub {
                    2 => {
                        let ret_pc = self.rip;
                        self.regs[4] -= 8;
                        self.w64(self.regs[4], ret_pc);
                        self.rip = target;
                    }
                    4 => self.rip = target,
                    _ => panic!("unhandled FF /{sub} at {start_pc:#x}"),
                }
            }
            // Two-byte 0x0F opcodes!
            0x0F => {
                let op2 = self.fetch8();
                match op2 {
                    // UD2
                    0x0B => panic!("hit UD2 trap at {start_pc:#x}"),
                    // Jcc rel32
                    0x80..=0x8F => {
                        let rel = self.fetch32() as i32 as i64;
                        if self.eval_cc(op2 - 0x80) {
                            self.rip = (self.rip as i64).wrapping_add(rel) as u64;
                        }
                    }
                    // SETcc r/m8
                    0x90..=0x9F => {
                        let (_, ea, rm) = self.decode_modrm(0, rex_x, rex_b, fs_seg);
                        let v = u64::from(self.eval_cc(op2 - 0x90));
                        if let Some(a) = ea { self.w8(a, v as u8); } else { self.set_reg(rm, 1, has_rex, v); }
                    }
                    // CMOVcc r, r/m
                    0x40..=0x4F => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let v = if let Some(a) = ea { self.r_sz(a, op_sz) } else { self.get_reg(rm, op_sz, has_rex) };
                        if self.eval_cc(op2 - 0x40) {
                            self.set_reg(reg, op_sz, has_rex, v);
                        }
                    }
                    // IMUL r, r/m
                    0xAF => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let a = self.get_reg(reg, op_sz, has_rex);
                        let b = if let Some(addr) = ea { self.r_sz(addr, op_sz) } else { self.get_reg(rm, op_sz, has_rex) };
                        let (res, ovf) = match op_sz {
                            2 => {
                                let p = (a as i16 as i32) * (b as i16 as i32);
                                (p as u16 as u64, (p as i16 as i32) != p)
                            }
                            4 => {
                                let p = (a as i32 as i64) * (b as i32 as i64);
                                (p as u32 as u64, (p as i32 as i64) != p)
                            }
                            _ => {
                                let p = (a as i64 as i128) * (b as i64 as i128);
                                (p as u64, (p as i64 as i128) != p)
                            }
                        };
                        self.cf = ovf;
                        self.of = ovf;
                        self.set_reg(reg, op_sz, has_rex, res);
                    }
                    // MOVZX r, r/m8 (0xB6) / MOVZX r, r/m16 (0xB7)
                    0xB6 | 0xB7 => {
                        let src_sz = if op2 == 0xB6 { 1 } else { 2 };
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let v = if let Some(a) = ea { self.r_sz(a, src_sz) } else { self.get_reg(rm, src_sz, has_rex) };
                        self.set_reg(reg, op_sz, has_rex, v);
                    }
                    // MOVSX r, r/m8 (0xBE) / MOVSX r, r/m16 (0xBF)
                    0xBE | 0xBF => {
                        let src_sz = if op2 == 0xBE { 1 } else { 2 };
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let v = if let Some(a) = ea { self.r_sz(a, src_sz) } else { self.get_reg(rm, src_sz, has_rex) };
                        let sv = if src_sz == 1 { (v as i8 as i64) as u64 } else { (v as i16 as i64) as u64 };
                        self.set_reg(reg, op_sz, has_rex, sv);
                    }
                    // SHLD r/m64, r64, CL (0xA5) / SHRD r/m64, r64, CL (0xAD)
                    0xA5 | 0xAD => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        assert_eq!(op_sz, 8);
                        let c = (self.regs[1] & 63) as u32;
                        let dst = if let Some(a) = ea { self.r64(a) } else { self.regs[rm] };
                        let src = self.regs[reg];
                        let res = if c == 0 {
                            dst
                        } else if op2 == 0xA5 {
                            (dst << c) | (src >> (64 - c))
                        } else {
                            (dst >> c) | (src << (64 - c))
                        };
                        if let Some(a) = ea { self.w64(a, res); } else { self.regs[rm] = res; }
                    }
                    // XADD (0xC0/0xC1)
                    0xC0 | 0xC1 => {
                        let sz = if op2 == 0xC0 { 1 } else { op_sz };
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let dst = if let Some(a) = ea { self.r_sz(a, sz) } else { self.get_reg(rm, sz, has_rex) };
                        let src = self.get_reg(reg, sz, has_rex);
                        let sum = self.alu_add(dst, src, false, sz);
                        self.set_reg(reg, sz, has_rex, dst);
                        if let Some(a) = ea { self.w_sz(a, sz, sum); } else { self.set_reg(rm, sz, has_rex, sum); }
                    }
                    // CMPXCHG (0xB0/0xB1)
                    0xB0 | 0xB1 => {
                        let sz = if op2 == 0xB0 { 1 } else { op_sz };
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let dst = if let Some(a) = ea { self.r_sz(a, sz) } else { self.get_reg(rm, sz, has_rex) };
                        let acc = self.get_reg(0, sz, has_rex);
                        self.alu_sub(acc, dst, false, sz);
                        if self.zf {
                            let src = self.get_reg(reg, sz, has_rex);
                            if let Some(a) = ea { self.w_sz(a, sz, src); } else { self.set_reg(rm, sz, has_rex, src); }
                        } else {
                            self.set_reg(0, sz, has_rex, dst);
                        }
                    }
                    // CMPXCHG16B (0x48 0x0F 0xC7 /1)
                    0xC7 => {
                        let (sub, ea, _) = self.decode_modrm(0, rex_x, rex_b, fs_seg);
                        assert_eq!(sub, 1);
                        let a = ea.expect("cmpxchg16b needs memory");
                        let lo = self.r64(a);
                        let hi = self.r64(a + 8);
                        if lo == self.regs[0] && hi == self.regs[2] {
                            self.zf = true;
                            self.w64(a, self.regs[3]); // rbx
                            self.w64(a + 8, self.regs[1]); // rcx
                        } else {
                            self.zf = false;
                            self.regs[0] = lo;
                            self.regs[2] = hi;
                        }
                    }
                    // MFENCE (0x0F 0xAE 0xF0)
                    0xAE => {
                        let m = self.fetch8();
                        assert_eq!(m, 0xF0, "unexpected 0F AE {m:#x}");
                    }
                    // SSE2: MOVSS (F3 0F 10/11) / MOVSD (F2 0F 10/11)
                    0x10 => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        if pf2 {
                            let v = if let Some(a) = ea { f64::from_bits(self.r64(a)) } else { self.xmm_f64(rm) };
                            self.set_xmm_f64(reg, v);
                        } else {
                            let v = if let Some(a) = ea { f32::from_bits(self.r32(a)) } else { self.xmm_f32(rm) };
                            self.set_xmm_f32(reg, v);
                        }
                    }
                    0x11 => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        if pf2 {
                            let v = self.xmm_f64(reg);
                            if let Some(a) = ea { self.w64(a, v.to_bits()); } else { self.set_xmm_f64(rm, v); }
                        } else {
                            let v = self.xmm_f32(reg);
                            if let Some(a) = ea { self.w32(a, v.to_bits()); } else { self.set_xmm_f32(rm, v); }
                        }
                    }
                    // SSE2: ADD (58), MUL (59), SUB (5C), DIV (5E), SQRT (51)
                    0x58 | 0x59 | 0x5C | 0x5E | 0x51 => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        if pf2 {
                            let a = self.xmm_f64(reg);
                            let b = if let Some(ad) = ea { f64::from_bits(self.r64(ad)) } else { self.xmm_f64(rm) };
                            let r = match op2 {
                                0x58 => a + b,
                                0x59 => a * b,
                                0x5C => a - b,
                                0x5E => a / b,
                                _ => b.sqrt(),
                            };
                            self.set_xmm_f64(reg, r);
                        } else {
                            let a = self.xmm_f32(reg);
                            let b = if let Some(ad) = ea { f32::from_bits(self.r32(ad)) } else { self.xmm_f32(rm) };
                            let r = match op2 {
                                0x58 => a + b,
                                0x59 => a * b,
                                0x5C => a - b,
                                0x5E => a / b,
                                _ => b.sqrt(),
                            };
                            self.set_xmm_f32(reg, r);
                        }
                    }
                    // UCOMISS (0F 2E) / UCOMISD (66 0F 2E)
                    0x2E => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let (nan, lt, eq) = if p66 {
                            let a = self.xmm_f64(reg);
                            let b = if let Some(ad) = ea { f64::from_bits(self.r64(ad)) } else { self.xmm_f64(rm) };
                            (a.is_nan() || b.is_nan(), a < b, a == b)
                        } else {
                            let a = self.xmm_f32(reg);
                            let b = if let Some(ad) = ea { f32::from_bits(self.r32(ad)) } else { self.xmm_f32(rm) };
                            (a.is_nan() || b.is_nan(), a < b, a == b)
                        };
                        self.of = false;
                        self.sf = false;
                        if nan {
                            self.zf = true;
                            self.pf = true;
                            self.cf = true;
                        } else if eq {
                            self.zf = true;
                            self.pf = false;
                            self.cf = false;
                        } else if lt {
                            self.zf = false;
                            self.pf = false;
                            self.cf = true;
                        } else {
                            self.zf = false;
                            self.pf = false;
                            self.cf = false;
                        }
                    }
                    // CVTSI2SS/SD (F3/F2 0F 2A)
                    0x2A => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let iv = if let Some(a) = ea { self.r_sz(a, op_sz) } else { self.get_reg(rm, op_sz, has_rex) };
                        let sv: i64 = if rex_w { iv as i64 } else { (iv as i32) as i64 };
                        if pf2 { self.set_xmm_f64(reg, sv as f64); } else { self.set_xmm_f32(reg, sv as f32); }
                    }
                    // CVTTSS2SI/SD2SI (F3/F2 0F 2C)
                    0x2C => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let sv: i64 = if pf2 {
                            let f = if let Some(a) = ea { f64::from_bits(self.r64(a)) } else { self.xmm_f64(rm) };
                            f as i64
                        } else {
                            let f = if let Some(a) = ea { f32::from_bits(self.r32(a)) } else { self.xmm_f32(rm) };
                            f as i64
                        };
                        self.set_reg(reg, op_sz, has_rex, sv as u64);
                    }
                    // CVTSS2SD (F3 0F 5A) / CVTSD2SS (F2 0F 5A)
                    0x5A => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        if pf2 {
                            let f = if let Some(a) = ea { f64::from_bits(self.r64(a)) } else { self.xmm_f64(rm) };
                            self.set_xmm_f32(reg, f as f32);
                        } else {
                            let f = if let Some(a) = ea { f32::from_bits(self.r32(a)) } else { self.xmm_f32(rm) };
                            self.set_xmm_f64(reg, f as f64);
                        }
                    }
                    // MOVD/MOVQ xmm, r/m (66 0F 6E)
                    0x6E => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        self.xmm[reg] = [0u8; 16];
                        if rex_w {
                            let v = if let Some(a) = ea { self.r64(a) } else { self.regs[rm] };
                            self.xmm[reg][0..8].copy_from_slice(&v.to_le_bytes());
                        } else {
                            let v = if let Some(a) = ea { self.r32(a) } else { self.regs[rm] as u32 };
                            self.xmm[reg][0..4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    _ => panic!("unhandled 0F {op2:#04x} at {start_pc:#x}"),
                }
            }
            _ => panic!("unhandled opcode {opc:#04x} at {start_pc:#x}"),
        }
    }

    fn exec_alu(&mut self, op: u8, dst: u64, src: u64, sz: u8) -> u64 {
        match op {
            0 => self.alu_add(dst, src, false, sz),
            1 => {
                let r = dst | src;
                self.cf = false;
                self.of = false;
                self.set_zsp(r, sz);
                r
            }
            2 => self.alu_add(dst, src, self.cf, sz),
            3 => self.alu_sub(dst, src, self.cf, sz),
            4 => {
                let r = dst & src;
                self.cf = false;
                self.of = false;
                self.set_zsp(r, sz);
                r
            }
            5 => self.alu_sub(dst, src, false, sz),
            6 => {
                let r = dst ^ src;
                self.cf = false;
                self.of = false;
                self.set_zsp(r, sz);
                r
            }
            7 => self.alu_sub(dst, src, false, sz),
            _ => unreachable!(),
        }
    }
}

fn run_x86_elf(m: &mut ModuleBuf) -> (u64, u64) {
    let cfg = ElfConfig { dead_strip: false, ..ElfConfig::X86_64_LINUX_GNU };
    let (bytes, _tm) = compile_bytes(m, cfg).expect("compile x86_64 ELF");
    let (mut cpu, main_va) = X86Cpu::from_elf(&bytes);
    cpu.run_fn(main_va)
}

fn set_name(m: &mut ModuleBuf, f: concorde_codegen::ir::FuncId, name: &str) {
    if m.names.len() <= f.0 as usize {
        m.names.resize_with(f.0 as usize + 1, || Box::<str>::from(""));
    }
    m.names[f.0 as usize] = Box::<str>::from(name);
}

fn ret_int(fb: &mut FuncBuilder<'_>, ty: u8, slot: u32) {
    fb.m.push(Op { code: OP_RETI, ty, flags: 0, d: 0, a: slot, b: 0 });
}

fn new_mod(ctx: &MetalContext) -> ModuleBuf {
    ModuleBuf::new(ctx, Caps { ops: 2048, funcs: 16, blocks: 64 }).expect("ModuleBuf")
}

fn pack_reg_flags(sub: u16, ca: u16, cb: u16, fd: u16) -> u16 {
    (sub & 7)
        | ((ca & 7) << 3)
        | ((cb & 7) << 6)
        | ((fd & 7) << 9)
        | (((ca >> 3) & 1) << 13)
        | (((cb >> 3) & 1) << 14)
        | (((fd >> 3) & 1) << 15)
}

fn push_op(fb: &mut FuncBuilder<'_>, code: u8, ty: u8, flags: u16, d: u32, a: u32, b: u32) {
    fb.m.push(Op { code, ty, flags, d, a, b });
}

fn c64(fb: &mut FuncBuilder<'_>, v: u64) -> u32 {
    let s = fb.slot_bytes(8, 8);
    fb.konst(TY_I64, s, v);
    s
}

fn c32(fb: &mut FuncBuilder<'_>, v: u32) -> u32 {
    let s = fb.slot_bytes(4, 4);
    fb.konst(TY_I32, s, v as u64);
    s
}

fn c128(fb: &mut FuncBuilder<'_>, v: u128) -> u32 {
    let s = fb.slot_bytes(16, 16);
    fb.konst(TY_I64, s, v as u64);
    fb.konst(TY_I64, s + 8, (v >> 64) as u64);
    s
}

// ============================================================================
// 1. Differential Execution Tests on `x86_exec`
// ============================================================================

#[test]
fn x86_exec_int_arith_and_div_rem() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let mut m = new_mod(&ctx);
    let f = m.declare_func();
    set_name(&mut m, f, "main");
    m.entry_func = f.0;
    {
        let mut fb = FuncBuilder::new(&mut m, f, 0);
        let a = c64(&mut fb, 100_000_000_007);
        let c = c64(&mut fb, 97);
        let sum = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_ADD, TY_I64, 0, sum, a, c);
        let diff = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_SUB, TY_I64, 0, diff, sum, c);
        let prod = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_MUL, TY_I64, 0, prod, c, c);
        let quot = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_UDIV, TY_I64, 0, quot, a, c);
        let rem = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_UREM, TY_I64, 0, rem, a, c);
        let neg = c64(&mut fb, (-1000i64) as u64);
        let seven = c64(&mut fb, 7);
        let sq = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_SDIV, TY_I64, 0, sq, neg, seven);
        let sr = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_SREM, TY_I64, 0, sr, neg, seven);
        let sh = c64(&mut fb, 3);
        let shl = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_SHL, TY_I64, 0, shl, prod, sh);
        let ashr = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_ASHR, TY_I64, 0, ashr, neg, sh);

        let t1 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_ADD, TY_I64, 0, t1, quot, rem);
        let t2 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_ADD, TY_I64, 0, t2, t1, shl);
        let t3 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_ADD, TY_I64, 0, t3, t2, sq);
        let t4 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_ADD, TY_I64, 0, t4, t3, sr);
        let t5 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_ADD, TY_I64, 0, t5, t4, ashr);
        let t6 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_XOR, TY_I64, 0, t6, t5, diff);
        ret_int(&mut fb, TY_I64, t6);
        fb.finish();
    }
    let (rax, _) = run_x86_elf(&mut m);

    let expected = (100_000_000_007u64 / 97)
        .wrapping_add(100_000_000_007u64 % 97)
        .wrapping_add((97u64 * 97) << 3)
        .wrapping_add((-1000i64 / 7) as u64)
        .wrapping_add((-1000i64 % 7) as u64)
        .wrapping_add((-1000i64 >> 3) as u64)
        ^ 100_000_000_007u64;
    assert_eq!(rax, expected);
}

#[test]
fn x86_exec_i128_full() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let mut m = new_mod(&ctx);
    let f = m.declare_func();
    set_name(&mut m, f, "main");
    m.entry_func = f.0;
    let va: u128 = 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3211;
    let vb: u128 = 0x0000_0000_0000_0003_FFFF_FFFF_FFFF_FFFF;
    {
        let mut fb = FuncBuilder::new(&mut m, f, 0);
        let a = c128(&mut fb, va);
        let c = c128(&mut fb, vb);
        let sum = fb.slot_bytes(16, 16);
        push_op(&mut fb, OP_ADD, TY_I128, 0, sum, a, c);
        let diff = fb.slot_bytes(16, 16);
        push_op(&mut fb, OP_SUB, TY_I128, 0, diff, sum, c);
        let prod = fb.slot_bytes(16, 16);
        push_op(&mut fb, OP_MUL, TY_I128, 0, prod, diff, c);
        let sh1 = c64(&mut fb, 13);
        let s1 = fb.slot_bytes(16, 16);
        push_op(&mut fb, OP_SHL, TY_I128, 0, s1, prod, sh1);
        let sh2 = c64(&mut fb, 70);
        let s2 = fb.slot_bytes(16, 16);
        push_op(&mut fb, OP_LSHR, TY_I128, 0, s2, prod, sh2);
        let neg_v = c128(&mut fb, (-1234567890123456789012345i128) as u128);
        let s3 = fb.slot_bytes(16, 16);
        push_op(&mut fb, OP_ASHR, TY_I128, 0, s3, neg_v, sh2);
        let out1 = fb.slot_bytes(16, 16);
        push_op(&mut fb, OP_XOR, TY_I128, 0, out1, s1, s2);
        let out2 = fb.slot_bytes(16, 16);
        push_op(&mut fb, OP_ADD, TY_I128, 0, out2, out1, s3);
        ret_int(&mut fb, TY_I128, out2);
        fb.finish();
    }
    let (rax, rdx) = run_x86_elf(&mut m);
    let got = (rax as u128) | ((rdx as u128) << 64);

    let prod_e = va.wrapping_mul(vb);
    let expected = ((prod_e << 13) ^ (prod_e >> 70))
        .wrapping_add(((-1234567890123456789012345i128) >> 70) as u128);
    assert_eq!(got, expected);
}

#[test]
fn x86_exec_overflow_and_br_ovf() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let mut m = new_mod(&ctx);
    let f = m.declare_func();
    set_name(&mut m, f, "main");
    m.entry_func = f.0;
    {
        let mut fb = FuncBuilder::new(&mut m, f, 0);
        let max64 = c64(&mut fb, u64::MAX);
        let one64 = c64(&mut fb, 1);
        let pair = fb.slot_bytes(16, 8);
        push_op(&mut fb, OP_ADDOVF_U, TY_I64, 0, pair, max64, one64);

        let big128 = c128(&mut fb, 1u128 << 70);
        let mul128 = fb.slot_bytes(24, 16);
        push_op(&mut fb, OP_MULOVF_S, TY_I128, 0, mul128, big128, big128);

        let imax = c64(&mut fb, i64::MAX as u64);
        let ssum = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_ADDOVF_S, TY_I64, 2, ssum, imax, one64);
        let b_ovf = fb.m.new_block();
        push_op(&mut fb, OP_BR_OVF, TY_I8, 2, 0, b_ovf.0, 0);
        let bad = c64(&mut fb, 0xBAD);
        ret_int(&mut fb, TY_I64, bad);

        fb.m.place_block(b_ovf);
    // Test OP_ICMP_* sub=1 & OP_JMP_* sub=1 (signed negative i8 < 10 and unsigned u64 == 3!)
    let neg5 = fb.slot_bytes(1, 1);
    fb.konst(TY_I8, neg5, (-5i8 as u8) as u64);
    let slt_ok = fb.slot_bytes(1, 1);
    push_op(&mut fb, OP_ICMP_SLT, TY_I8, 1, slt_ok, neg5, 10); // -5 < 10 => 1
    let b_jmp_ok = fb.m.new_block();
    push_op(&mut fb, OP_JMP_SLT, TY_I8, 1, b_jmp_ok.0, neg5, 0); // -5 < 0 => taken!
    let bad2 = c64(&mut fb, 0xBAD2);
    ret_int(&mut fb, TY_I64, bad2);
    fb.m.place_block(b_jmp_ok);

    let o1 = fb.slot_bytes(8, 8);
    push_op(&mut fb, OP_ZEXT, TY_I64, TY_I8 as u16, o1, pair + 8, 0);
    let o2 = fb.slot_bytes(8, 8);
    push_op(&mut fb, OP_ZEXT, TY_I64, TY_I8 as u16, o2, mul128 + 16, 0);
    let o3 = fb.slot_bytes(8, 8);
    push_op(&mut fb, OP_ZEXT, TY_I64, TY_I8 as u16, o3, slt_ok, 0);
    let sh = c64(&mut fb, 1);
    let o1s = fb.slot_bytes(8, 8);
    push_op(&mut fb, OP_SHL, TY_I64, 0, o1s, o1, sh);
    let res0 = fb.slot_bytes(8, 8);
    push_op(&mut fb, OP_OR, TY_I64, 0, res0, o1s, o2);
    let res = fb.slot_bytes(8, 8);
    push_op(&mut fb, OP_ADD, TY_I64, 0, res, res0, o3);
    ret_int(&mut fb, TY_I64, res);
    fb.finish();
    }
    let (rax, _) = run_x86_elf(&mut m);
    assert_eq!(rax, 4);
}

#[test]
fn x86_exec_sse2_fp_and_nan() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let mut m = new_mod(&ctx);
    let f = m.declare_func();
    set_name(&mut m, f, "main");
    m.entry_func = f.0;
    {
        let mut fb = FuncBuilder::new(&mut m, f, 0);
        let f9 = fb.slot_bytes(8, 8);
        fb.konst(TY_F64, f9, 9.0f64.to_bits());
        let f4 = fb.slot_bytes(8, 8);
        fb.konst(TY_F64, f4, 4.0f64.to_bits());
        let f25 = fb.slot_bytes(8, 8);
        fb.konst(TY_F64, f25, 2.5f64.to_bits());
        let sq = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_FSQRT, TY_F64, 0, sq, f9, 0);
        let mul = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_FMUL, TY_F64, 0, mul, sq, f4);
        let neg25 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_FNEG, TY_F64, 0, neg25, f25, 0);
        let sum = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_FADD, TY_F64, 0, sum, mul, neg25);
        let int9 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_FPTOSI, TY_I64, 1, int9, sum, 0);

        let big_u = c64(&mut fb, 0x8000_0000_0000_0800u64); // 2^63 + 2048 (exact in f64!)
        let big_f = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_UITOFP, TY_F64, TY_I64 as u16, big_f, big_u, 0);
        let big_back = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_FPTOUI, TY_I64, 1, big_back, big_f, 0);
        let eq_big = fb.slot_bytes(1, 1);
        push_op(&mut fb, OP_ICMP_EQ, TY_I64, 0, eq_big, big_back, big_u);

        let nan = fb.slot_bytes(8, 8);
        fb.konst(TY_F64, nan, f64::NAN.to_bits());
        let c_eq = fb.slot_bytes(1, 1);
        push_op(&mut fb, OP_FCMP_EQ, TY_F64, 0, c_eq, nan, nan);
        let c_ne = fb.slot_bytes(1, 1);
        push_op(&mut fb, OP_FCMP_NE, TY_F64, 0, c_ne, nan, nan);
        let c_lt = fb.slot_bytes(1, 1);
        push_op(&mut fb, OP_FCMP_LT, TY_F64, 0, c_lt, nan, f9);
        let c_le = fb.slot_bytes(1, 1);
        push_op(&mut fb, OP_FCMP_LE, TY_F64, 0, c_le, nan, f9);
        let c_gt = fb.slot_bytes(1, 1);
        push_op(&mut fb, OP_FCMP_GT, TY_F64, 0, c_gt, nan, f9);
        let c_ge = fb.slot_bytes(1, 1);
        push_op(&mut fb, OP_FCMP_GE, TY_F64, 0, c_ge, nan, f9);

        let mut acc = fb.slot_bytes(8, 8);
        let c100 = c64(&mut fb, 100);
        push_op(&mut fb, OP_MUL, TY_I64, 0, acc, int9, c100);
        for (flag, weight) in [
            (eq_big, 10u64),
            (c_ne, 1),
            (c_eq, 1000),
            (c_lt, 1000),
            (c_le, 1000),
            (c_gt, 1000),
            (c_ge, 1000),
        ] {
            let z = fb.slot_bytes(8, 8);
            push_op(&mut fb, OP_ZEXT, TY_I64, TY_I8 as u16, z, flag, 0);
            let w = c64(&mut fb, weight);
            let p = fb.slot_bytes(8, 8);
            push_op(&mut fb, OP_MUL, TY_I64, 0, p, z, w);
            let nxt = fb.slot_bytes(8, 8);
            push_op(&mut fb, OP_ADD, TY_I64, 0, nxt, acc, p);
            acc = nxt;
        }
        ret_int(&mut fb, TY_I64, acc);
        fb.finish();
    }
    let (rax, _) = run_x86_elf(&mut m);
    assert_eq!(rax, 911);
}

#[test]
fn x86_exec_sysv_abi_calls_and_recursion() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let mut m = new_mod(&ctx);
    let f_fib = m.declare_func();
    let f_many = m.declare_func();
    let f_main = m.declare_func();
    set_name(&mut m, f_fib, "fib");
    set_name(&mut m, f_many, "sum_many");
    set_name(&mut m, f_main, "main");
    m.entry_func = f_main.0;

    // fib(n)
    {
        let mut fb = FuncBuilder::new(&mut m, f_fib, 0);
        let n = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_PARAM, TY_I64, 0, n, 0, 0);
        let two = c64(&mut fb, 2);
        let cond = fb.slot_bytes(1, 1);
        push_op(&mut fb, OP_ICMP_ULT, TY_I64, 0, cond, n, two);
        let b_rec = fb.m.new_block();
        push_op(&mut fb, OP_JMPZ, TY_I8, 0, 0, cond, b_rec.0);
        ret_int(&mut fb, TY_I64, n);
        fb.m.place_block(b_rec);
        let one = c64(&mut fb, 1);
        let nm1 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_SUB, TY_I64, 0, nm1, n, one);
        push_op(&mut fb, OP_ARG, TY_I64, 0, 0, nm1, 0);
        push_op(&mut fb, OP_CALL, TY_I64, 0, 0, f_fib.0, 0);
        let r1 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_RETVAL, TY_I64, 0, r1, 0, 0);
        let nm2 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_SUB, TY_I64, 0, nm2, n, two);
        push_op(&mut fb, OP_ARG, TY_I64, 0, 0, nm2, 0);
        push_op(&mut fb, OP_CALL, TY_I64, 0, 0, f_fib.0, 0);
        let r2 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_RETVAL, TY_I64, 0, r2, 0, 0);
        let tot = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_ADD, TY_I64, 0, tot, r1, r2);
        ret_int(&mut fb, TY_I64, tot);
        fb.finish();
    }

    // sum_many(g0..g5, stk0, stk1, f0..f7)
    {
        let mut fb = FuncBuilder::new(&mut m, f_many, 0);
        let mut g = [0u32; 8];
        for i in 0..6 {
            g[i] = fb.slot_bytes(8, 8);
            push_op(&mut fb, OP_PARAM, TY_I64, i as u16, g[i], 0, 0);
        }
        g[6] = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_PARAMSTK, TY_I64, 0, g[6], 16, 0);
        g[7] = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_PARAMSTK, TY_I64, 0, g[7], 24, 0);
        let mut fp = [0u32; 8];
        for i in 0..8 {
            fp[i] = fb.slot_bytes(8, 8);
            push_op(&mut fb, OP_PARAMF, TY_F64, i as u16, fp[i], 0, 0);
        }
        let mut acc = g[0];
        for &s in &g[1..] {
            let nxt = fb.slot_bytes(8, 8);
            push_op(&mut fb, OP_ADD, TY_I64, 0, nxt, acc, s);
            acc = nxt;
        }
        for &fs in &fp {
            let iv = fb.slot_bytes(8, 8);
            push_op(&mut fb, OP_FPTOSI, TY_I64, 1, iv, fs, 0);
            let nxt = fb.slot_bytes(8, 8);
            push_op(&mut fb, OP_ADD, TY_I64, 0, nxt, acc, iv);
            acc = nxt;
        }
        ret_int(&mut fb, TY_I64, acc);
        fb.finish();
    }

    // main: fib(15) + sum_many(1..=8, 10.0..=80.0) = 610 + 36 + 360 = 1006
    {
        let mut fb = FuncBuilder::new(&mut m, f_main, 16);
        let n15 = c64(&mut fb, 15);
        push_op(&mut fb, OP_ARG, TY_I64, 0, 0, n15, 0);
        push_op(&mut fb, OP_CALL, TY_I64, 0, 0, f_fib.0, 0);
        let fib15 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_RETVAL, TY_I64, 0, fib15, 0, 0);

        for i in 0..6u64 {
            let s = c64(&mut fb, i + 1);
            push_op(&mut fb, OP_ARG, TY_I64, i as u16, 0, s, 0);
        }
        let s7 = c64(&mut fb, 7);
        let s8 = c64(&mut fb, 8);
        push_op(&mut fb, OP_ARGSTK, TY_I64, 0, 0, s7, 0);
        push_op(&mut fb, OP_ARGSTK, TY_I64, 0, 0, s8, 8);
        for i in 0..8u64 {
            let fs = fb.slot_bytes(8, 8);
            fb.konst(TY_F64, fs, (((i + 1) * 10) as f64).to_bits());
            push_op(&mut fb, OP_ARGF, TY_F64, i as u16, 0, fs, 0);
        }
        let fp_many = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_FUNCADDR, TY_PTR, 0, fp_many, f_many.0, 0);
        push_op(&mut fb, OP_CALLIND, TY_I64, 0, 0, fp_many, 0);
        let many_res = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_RETVAL, TY_I64, 0, many_res, 0, 0);
        let ans = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_ADD, TY_I64, 0, ans, fib15, many_res);
        ret_int(&mut fb, TY_I64, ans);
        fb.finish();
    }

    let (rax, _) = run_x86_elf(&mut m);
    assert_eq!(rax, 1006);
}

#[test]
fn x86_exec_memory_copyn_atomics_regcache_and_tls() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let mut m = new_mod(&ctx);
    let ro_off = m.add_rodata(b"CONCORDE_X86_64!", 16);
    let tlv0 = m.add_tlv(Some(&0x1122_3344_5566_7788u64.to_le_bytes()), 8, 8);
    let tlv1 = m.add_tlv(None, 8, 8);

    let f_main = m.declare_func();
    set_name(&mut m, f_main, "main");
    m.entry_func = f_main.0;
    {
        let mut fb = FuncBuilder::new(&mut m, f_main, 0);
        // 1. Copy 16 bytes from `.rodata` into local `buf` via `OP_MEMCPY`, then `buf` -> `buf2` via `OP_COPYN`!
        let ro_p = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_GLOBALADDR, TY_PTR, 1, ro_p, ro_off, 0); // sub 1 = .rodata
        let buf = fb.slot_bytes(16, 16);
        let buf_p = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_FRAMEADDR, TY_PTR, 0, buf_p, buf, 0);
        push_op(&mut fb, OP_MEMCPY, TY_I8, 0, buf_p, ro_p, 16);
        let buf2 = fb.slot_bytes(16, 16);
        push_op(&mut fb, OP_COPYN, TY_I8, 0, buf2, buf, 16);
        let buf2_p = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_FRAMEADDR, TY_PTR, 0, buf2_p, buf2, 0);

        let idx9 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_CONST, TY_I64, pack_reg_flags(0, 0, 0, 5), idx9, 9, 0); // fd = r12
        let ch9 = fb.slot_bytes(1, 1);
        push_op(&mut fb, OP_LOAD_IDX, TY_I8, pack_reg_flags(0, 0, 5, 0), ch9, buf2_p, idx9); // cb = r12

        let idx10 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_CONST, TY_I64, pack_reg_flags(0, 0, 0, 6), idx10, 10, 0); // fd = r13
        let val_z = fb.slot_bytes(1, 1);
        push_op(&mut fb, OP_CONST, TY_I8, pack_reg_flags(0, 0, 0, 13), val_z, b'Z' as u32, 0); // fd = r11
        push_op(&mut fb, OP_STORE_IDX, TY_I8, pack_reg_flags(0, 13, 0, 6), buf2_p, val_z, idx10);
        let ch10 = fb.slot_bytes(1, 1);
        push_op(&mut fb, OP_LOAD_IDX, TY_I8, 0, ch10, buf2_p, idx10);

        // 2. 64-bit atomics + 128-bit `lock cmpxchg16b`!
        let a64 = fb.slot_bytes(8, 8);
        fb.konst(TY_I64, a64, 100);
        let a64_p = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_FRAMEADDR, TY_PTR, 0, a64_p, a64, 0);
        let add25 = c64(&mut fb, 25);
        let old_a = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_FETCH_ADD, TY_I64, ORD_ACQREL as u16, old_a, a64_p, add25);
        let max200 = c64(&mut fb, 200);
        let old_m = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_FETCH_UMAX, TY_I64, ORD_ACQREL as u16, old_m, a64_p, max200);
        let cur_a = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_ATOMIC_LOAD, TY_I64, ORD_ACQREL as u16, cur_a, a64_p, 0);
        push_op(&mut fb, OP_FENCE, TY_I8, ORD_ACQREL as u16, 0, 0, 0);

        let a128 = c128(&mut fb, 0xAAAA_BBBB_CCCC_DDDD_0000_0000_0000_0005);
        let a128_p = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_FRAMEADDR, TY_PTR, 0, a128_p, a128, 0);
        let exp_des = fb.slot_bytes(32, 16);
        fb.konst(TY_I64, exp_des, 5);
        fb.konst(TY_I64, exp_des + 8, 0xAAAA_BBBB_CCCC_DDDD);
        fb.konst(TY_I64, exp_des + 16, 42);
        fb.konst(TY_I64, exp_des + 24, 0x1111_2222_3333_4444);
        let cas_out = fb.slot_bytes(24, 16);
        push_op(&mut fb, OP_ATOMIC_CAS, TY_I128, ORD_ACQREL as u16, cas_out, a128_p, exp_des);
        let loaded128 = fb.slot_bytes(16, 16);
        push_op(&mut fb, OP_ATOMIC_LOAD, TY_I128, ORD_ACQREL as u16, loaded128, a128_p, 0);

        // 3. Variant-II Linux TLS (`%fs:0 - tpoff`)
        let tp0 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_TLSADDR, TY_PTR, 0, tp0, tlv0, 0);
        let tv0 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_LOAD, TY_I64, 0, tv0, tp0, 0);
        let tp1 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_TLSADDR, TY_PTR, 0, tp1, tlv1, 0);
        let c77 = c64(&mut fb, 77);
        push_op(&mut fb, OP_STORE, TY_I64, 0, tp1, c77, 0);
        let tv1 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_LOAD, TY_I64, 0, tv1, tp1, 0);

        let z9 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_ZEXT, TY_I64, TY_I8 as u16, z9, ch9, 0);
        let z10 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_ZEXT, TY_I64, TY_I8 as u16, z10, ch10, 0);
        let zok = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_ZEXT, TY_I64, TY_I8 as u16, zok, cas_out + 16, 0);
        let mask_ff = c64(&mut fb, 0xFF);
        let tv0_lo = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_AND, TY_I64, 0, tv0_lo, tv0, mask_ff);

        let mut acc = z9;
        for s in [z10, old_a, old_m, cur_a, zok, loaded128, tv1, tv0_lo] {
            let nxt = fb.slot_bytes(8, 8);
            push_op(&mut fb, OP_ADD, TY_I64, 0, nxt, acc, s);
            acc = nxt;
        }
        ret_int(&mut fb, TY_I64, acc);
        fb.finish();
    }
    // Mark 4 callee-saved regs (`rbx, r12, r13, r14`: OP_PROLOGUE sub 6 + OP_RETI sub 3) + 32B save area!
    let n_ops = m.n_ops;
    m.ops.as_mut_slice()[0].flags = 6;
    m.ops.as_mut_slice()[0].a += 32;
    m.ops.as_mut_slice()[n_ops - 1].flags = 3;

    let (rax, _) = run_x86_elf(&mut m);
    assert_eq!(rax, 88 + 90 + 100 + 125 + 200 + 1 + 42 + 77 + 0x88);
}

// ============================================================================
// Rich Module Builder for GPU == CPU Twin & Container Tooling Validation
// ============================================================================

fn build_rich_x86_module(ctx: &MetalContext) -> ModuleBuf {
    let mut m = new_mod(ctx);
    let imp_puts = m.import("puts");
    let _imp_tlv = m.import("__tlv_bootstrap");
    let ro_msg = m.add_rodata(b"hello x86_64!\0", 16);
    let d_ptr = m.add_data(&[0u8; 16], 16);
    let tlv_init = m.add_tlv(Some(&42u64.to_le_bytes()), 8, 8);
    let tlv_zero = m.add_tlv(None, 16, 16);

    let f_pers = m.declare_func();
    let f_helper = m.declare_func();
    let f_dead = m.declare_func();
    let f_main = m.declare_func();

    set_name(&mut m, f_pers, "rust_eh_personality");
    set_name(&mut m, f_helper, "helper_with_lpad");
    set_name(&mut m, f_dead, "unreachable_dead_fn");
    set_name(&mut m, f_main, "main");
    m.entry_func = f_main.0;
    m.add_reloc(d_ptr, RelocTarget::Func(f_helper), 0);
    m.add_reloc(d_ptr + 8, RelocTarget::Rodata(ro_msg), 0);
    m.add_export("concorde_exported_helper", f_helper);
    m.personality = Some((f_pers, 0));

    // Personality stub
    {
        let mut fb = FuncBuilder::new(&mut m, f_pers, 0);
        let z = c32(&mut fb, 0);
        ret_int(&mut fb, TY_I32, z);
        fb.finish();
    }

    // Helper with landing pad + TLS + register-cache tags + immediate compare/branch (sub=1)
    {
        let mut fb = FuncBuilder::new(&mut m, f_helper, 0);
        let p0 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_PARAM, TY_I64, pack_reg_flags(0, 0, 0, 4), p0, 0, 0);
        let is7 = fb.slot_bytes(1, 1);
        push_op(&mut fb, OP_ICMP_EQ, TY_I64, pack_reg_flags(1, 4, 0, 0), is7, p0, 7);
        let b_ok = fb.m.new_block();
        push_op(&mut fb, OP_JMP_ULT, TY_I64, 1, b_ok.0, p0, 100);
        fb.m.place_block(b_ok);
        let tp = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_TLSADDR, TY_PTR, 0, tp, tlv_init, 0);
        let tv = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_LOAD, TY_I64, 0, tv, tp, 0);
        let lpad = fb.m.new_block();
        let msg = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_GLOBALADDR, TY_PTR, 0, msg, ro_msg, 0);
        push_op(&mut fb, OP_ARG, TY_PTR, 0, 0, msg, 0);
        push_op(&mut fb, OP_CALLEXT, TY_I64, 0, 0, imp_puts.0, lpad.0 + 1);
        let sum = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_ADD, TY_I64, pack_reg_flags(0, 4, 0, 5), sum, p0, tv);
        ret_int(&mut fb, TY_I64, sum);
        fb.m.place_block(lpad);
        ret_int(&mut fb, TY_I64, tv);
        fb.finish();
    }

    // Dead function (eliminated when dead_strip = true)
    {
        let mut fb = FuncBuilder::new(&mut m, f_dead, 0);
        let d99 = c64(&mut fb, 0xDEAD_BEEF);
        ret_int(&mut fb, TY_I64, d99);
        fb.finish();
    }

    // Main with 2nd landing pad (catch) + call to helper + TLS bss
    {
        let mut fb = FuncBuilder::new(&mut m, f_main, 0);
        let lpad2 = fb.m.new_block();
        let a0 = c64(&mut fb, 7);
        push_op(&mut fb, OP_ARG, TY_I64, 0, 0, a0, 0);
        push_op(&mut fb, OP_CALL, TY_I64, 0, 0, f_helper.0, (lpad2.0 + 1) | LPAD_CATCH);
        let r = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_RETVAL, TY_I64, 0, r, 0, 0);
        let tp2 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_TLSADDR, TY_PTR, 0, tp2, tlv_zero, 0);
        push_op(&mut fb, OP_STORE, TY_I64, 0, tp2, r, 0);
        let r32 = fb.slot_bytes(4, 4);
        push_op(&mut fb, OP_TRUNC, TY_I32, 0, r32, r, 0);
        ret_int(&mut fb, TY_I32, r32);
        fb.m.place_block(lpad2);
        let one = c32(&mut fb, 1);
        ret_int(&mut fb, TY_I32, one);
        fb.finish();
    }

    m
}

// ============================================================================
// 2. GPU Rule 0 Bit-for-Bit Twin Tests (`GPU bytes == CPU Twin bytes`)
// ============================================================================

#[test]
fn x86_gpu_matches_cpu_bit_for_bit_elf_and_macho() {
    let mut ctx = MetalContext::empty().expect("MetalContext");
    let mut m = build_rich_x86_module(&ctx);

    // 1. `x86_64-unknown-linux-gnu` (unstripped + dead-stripped)
    for strip in [false, true] {
        let cfg = ElfConfig { dead_strip: strip, ..ElfConfig::X86_64_LINUX_GNU };
        let (cpu, _) = compile_bytes(&mut m, cfg).expect("ELF GNU CPU");
        let (gpu, _) = compile_bytes_gpu(&mut m, cfg, Some(&mut ctx)).expect("ELF GNU GPU");
        assert_eq!(gpu, cpu, "GPU != CPU for x86_64-unknown-linux-gnu (strip={strip})");
    }

    // 2. `x86_64-unknown-linux-musl` (dead-stripped)
    {
        let cfg = ElfConfig { dead_strip: true, ..ElfConfig::X86_64_LINUX_MUSL };
        let (cpu, _) = compile_bytes(&mut m, cfg).expect("ELF musl CPU");
        let (gpu, _) = compile_bytes_gpu(&mut m, cfg, Some(&mut ctx)).expect("ELF musl GPU");
        assert_eq!(gpu, cpu, "GPU != CPU for x86_64-unknown-linux-musl");
    }

    // 3. `x86_64-apple-darwin` Mach-O (unstripped + dead-stripped)
    for strip in [false, true] {
        let (cpu, _) = compile_macho_bytes(&m, "x86_twin_test", strip, false, None).expect("Mach-O x86_64 CPU");
        let (gpu, _) =
            compile_macho_bytes(&m, "x86_twin_test", strip, false, Some(&mut ctx)).expect("Mach-O x86_64 GPU");
        assert_eq!(gpu, cpu, "GPU != CPU for x86_64-apple-darwin Mach-O (strip={strip})");
    }
}

// ============================================================================
// 3. Container Structural, Disassembly & Signature Validation
// ============================================================================

#[test]
fn x86_elf_gnu_and_musl_readobj_and_objdump() {
    if !std::path::Path::new(LLVM_READOBJ).exists() || !std::path::Path::new(LLVM_OBJDUMP).exists() {
        return;
    }
    let ctx = MetalContext::empty().expect("MetalContext");
    let mut m = build_rich_x86_module(&ctx);
    for (label, cfg, interp) in [
        ("gnu", ElfConfig::X86_64_LINUX_GNU, "/lib64/ld-linux-x86-64.so.2"),
        ("musl", ElfConfig::X86_64_LINUX_MUSL, "/lib/ld-musl-x86_64.so.1"),
    ] {
        let (bytes, _tm) = compile_bytes(&mut m, ElfConfig { dead_strip: true, ..cfg }).expect("compile ELF x86_64");
        let path = std::env::temp_dir().join(format!("concorde_test_x86_{label}.elf"));
        std::fs::write(&path, &bytes).unwrap();

        let ro = Command::new(LLVM_READOBJ).args(["--all", path.to_str().unwrap()]).output().unwrap();
        assert!(ro.status.success(), "llvm-readobj failed ({label}): {}", String::from_utf8_lossy(&ro.stderr));
        let ro_s = String::from_utf8_lossy(&ro.stdout);
        for needle in [
            "Machine: EM_X86_64",
            "Type: SharedObject",
            "PT_INTERP",
            "PT_TLS",
            "PT_GNU_EH_FRAME",
            "R_X86_64_RELATIVE",
            "R_X86_64_GLOB_DAT",
            "GNU_HASH",
            "PIE",
            "concorde_exported_helper",
        ] {
            assert!(ro_s.contains(needle), "ELF x86_64 ({label}) missing `{needle}` in llvm-readobj output");
        }
        assert!(bytes.windows(interp.len()).any(|w| w == interp.as_bytes()), "missing interp {interp}");
        assert!(!ro_s.contains("unreachable_dead_fn"), "dead function was not stripped ({label})");

        let od = Command::new(LLVM_OBJDUMP)
            .args(["-d", "--dwarf=frames", path.to_str().unwrap()])
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(od.status.success(), "llvm-objdump failed ({label}): {}", String::from_utf8_lossy(&od.stderr));
        let od_s = String::from_utf8_lossy(&od.stdout);
        assert!(!od_s.contains("<unknown>"), "ELF x86_64 ({label}) contains `<unknown>` insns:\n{od_s}");
        assert!(od_s.contains("<_start>:"), "missing `_start` symbol ({label})");
        assert!(od_s.contains("fs:0x0") || od_s.contains("fs:0"), "missing Variant-II `%fs:0` TLS ({label})");
        assert!(od_s.contains("Return address column: 16"), "missing x86_64 DWARF CIE rip=16 ({label})");
    }
}

#[test]
fn x86_macho_darwin_otool_objdump_and_codesign() {
    let ctx = MetalContext::empty().expect("MetalContext");
    let m = build_rich_x86_module(&ctx);
    let (bytes, _tm) = compile_macho_bytes(&m, "x86_darwin_test", true, false, None).expect("compile x86_64 Mach-O");
    let path = std::env::temp_dir().join("concorde_test_x86_darwin.macho");
    std::fs::write(&path, &bytes).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755));
    }

    let ot = Command::new("/usr/bin/otool").args(["-hl", path.to_str().unwrap()]).output().unwrap();
    assert!(ot.status.success(), "otool failed: {}", String::from_utf8_lossy(&ot.stderr));
    let ot_s = String::from_utf8_lossy(&ot.stdout);
    for needle in [
        "16777223", // CPU_TYPE_X86_64 (0x01000007)
        "LC_DYLD_CHAINED_FIXUPS",
        "LC_MAIN",
        "LC_CODE_SIGNATURE",
        "__eh_frame",
        "__gcc_except_tab",
        "__thread_vars",
    ] {
        assert!(ot_s.contains(needle), "Mach-O x86_64 missing `{needle}` in otool output:\n{ot_s}");
    }

    let cs = Command::new("/usr/bin/codesign")
        .args(["--verify", "--strict", path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        cs.status.success(),
        "codesign --verify failed on x86_64 Mach-O: {}",
        String::from_utf8_lossy(&cs.stderr)
    );

    if std::path::Path::new(LLVM_OBJDUMP).exists() {
        let od = Command::new(LLVM_OBJDUMP)
            .args(["-d", "--dwarf=frames", path.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(od.status.success(), "llvm-objdump failed on Mach-O: {}", String::from_utf8_lossy(&od.stderr));
        let od_s = String::from_utf8_lossy(&od.stdout);
        assert!(!od_s.contains("<unknown>"), "Mach-O x86_64 contains `<unknown>` insns:\n{od_s}");
        assert!(od_s.contains("Return address column: 16"), "missing x86_64 DWARF CIE in Mach-O");
    }
    let _ = std::fs::remove_file(&path);
}
