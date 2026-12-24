//! Comprehensive verification suite for the Wave 41 `x86_64` variable-byte-stencil GPU + CPU Twin backend:
//! 1. Pure-Rust `x86_exec` machine-code step-emulator executing real emitted `x86_64` ELF64 code (64/128-bit math,
//!    overflow + `OP_BR_OVF`, SSE2 FP + NaN-exact `fcmp`, SysV AMD64 multi-arg/XMM/stack/`sret` calls & recursion,
//!    memory + `rep movsb`, atomics + `lock cmpxchg16b`, 9-slot register cache, Variant-II `%fs:0` TLS) and asserting
//!    exact value parity.
//! 2. GPU Safety Rule 0 bit-for-bit twin proofs (`Metal GPU bytes == CPU Twin bytes`) for `x86_64-unknown-linux-gnu`,
//!    `x86_64-unknown-linux-musl`, and `x86_64-apple-darwin`.
//! 3. Container & disassembly validation via `llvm-readobj --all`, `llvm-objdump -d --dwarf=frames`,
//!    `/usr/bin/otool -hlv`, and `/usr/bin/codesign --verify`.

mod common;

use std::process::Command;

use common::{assert_has_all, assert_has_none, inspect_elf, llvm_tool};
use concorde_codegen::builder::FuncBuilder;
use concorde_codegen::cpu::CpuBackend;
use concorde_codegen::elf::{ElfConfig, compile_bytes, compile_bytes_gpu};
use concorde_codegen::ir::{Caps, LPAD_CATCH, ModuleBuf, Op, RelocTarget};
use concorde_codegen::opcodes::*;
use concorde_codegen::x86::compile_macho_bytes;
use concorde_gpu::MetalContext;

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
        let main_va = elf_sym_addr_opt(elf, "main")
            .unwrap_or_else(|| u64::from_le_bytes(elf[24..32].try_into().unwrap()) + 64);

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

    fn rm_r(&self, ea: Option<u64>, rm: usize, sz: u8, has_rex: bool) -> u64 {
        if let Some(a) = ea { self.r_sz(a, sz) } else { self.get_reg(rm, sz, has_rex) }
    }
    fn rm_w(&mut self, ea: Option<u64>, rm: usize, sz: u8, has_rex: bool, v: u64) {
        if let Some(a) = ea { self.w_sz(a, sz, v); } else { self.set_reg(rm, sz, has_rex, v); }
    }
    fn push64(&mut self, v: u64) {
        self.regs[4] -= 8;
        self.w64(self.regs[4], v);
    }
    fn pop64(&mut self) -> u64 {
        let v = self.r64(self.regs[4]);
        self.regs[4] += 8;
        v
    }
    fn xmm_r32(&self, ea: Option<u64>, rm: usize) -> f32 {
        if let Some(a) = ea { f32::from_bits(self.r32(a)) } else { self.xmm_f32(rm) }
    }
    fn xmm_r64(&self, ea: Option<u64>, rm: usize) -> f64 {
        if let Some(a) = ea { f64::from_bits(self.r64(a)) } else { self.xmm_f64(rm) }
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
        self.decode_modrm_imm(rex_r, rex_x, rex_b, fs_seg, 0)
    }

    fn decode_modrm_imm(
        &mut self,
        rex_r: u8,
        rex_x: u8,
        rex_b: u8,
        fs_seg: bool,
        trailing_imm: u64,
    ) -> (usize, Option<u64>, usize) {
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
            self.rip.wrapping_add(trailing_imm).wrapping_add(disp)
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
                self.push64(v);
            }
            0x58..=0x5F => {
                let r = ((opc - 0x58) | (rex_b << 3)) as usize;
                self.regs[r] = self.pop64();
            }
            // CALL rel32 / JMP rel32 / JMP rel8 / RET
            0xE8 => {
                let rel = self.fetch32() as i32 as i64;
                let ret_pc = self.rip;
                self.push64(ret_pc);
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
            0xC3 => self.rip = self.pop64(),
            // Jcc rel8
            0x70..=0x7F => {
                let rel = self.fetch8() as i8 as i64;
                if self.eval_cc(opc - 0x70) {
                    self.rip = (self.rip as i64).wrapping_add(rel) as u64;
                }
            }
            // REP MOVSB
            0xA4 => {
                let count = if pf3 { let n = self.regs[1]; self.regs[1] = 0; n } else { 1 };
                for _ in 0..count {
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
                self.rm_w(ea, rm, sz, has_rex, v);
            }
            0x8A | 0x8B => {
                let sz = if opc == 0x8A { 1 } else { op_sz };
                let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                let v = self.rm_r(ea, rm, sz, has_rex);
                self.set_reg(reg, sz, has_rex, v);
            }
            // LEA
            0x8D => {
                let (reg, ea, _) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                self.set_reg(reg, op_sz, has_rex, ea.expect("LEA requires memory operand"));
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
                let (_, ea, rm) = self.decode_modrm_imm(rex_r, rex_x, rex_b, fs_seg, sz.min(4) as u64);
                let imm = match sz {
                    1 => self.fetch8() as u64,
                    2 => self.fetch16() as u64,
                    _ => self.fetch32() as i32 as i64 as u64,
                };
                self.rm_w(ea, rm, sz, has_rex, imm);
            }
            // MOVSXD r64, r/m32
            0x63 => {
                let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                let v = self.rm_r(ea, rm, 4, has_rex) as u32;
                self.set_reg(reg, op_sz, has_rex, v as i32 as i64 as u64);
            }
            // XCHG r/m, r
            0x86 | 0x87 => {
                let sz = if opc == 0x86 { 1 } else { op_sz };
                let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                let a = self.get_reg(reg, sz, has_rex);
                let b = self.rm_r(ea, rm, sz, has_rex);
                self.set_reg(reg, sz, has_rex, b);
                self.rm_w(ea, rm, sz, has_rex, a);
            }
            // CDQ / CQO / CWD
            0x99 => match op_sz {
                8 => self.regs[2] = ((self.regs[0] as i64) >> 63) as u64,
                2 => self.set_reg(2, 2, false, ((self.regs[0] as i16) >> 15) as u16 as u64),
                _ => self.regs[2] = ((self.regs[0] as i32) >> 31) as u32 as u64,
            },
            // CBW / CWDE / CDQE
            0x98 => match op_sz {
                8 => self.regs[0] = (self.regs[0] as i32 as i64) as u64,
                2 => self.set_reg(0, 2, false, (self.regs[0] as i8 as i16) as u16 as u64),
                _ => self.regs[0] = (self.regs[0] as i16 as i32) as u32 as u64,
            },
            // ALU r/m, r (ADD=00/01, OR=08/09, ADC=10/11, SBB=18/19, AND=20/21, SUB=28/29, XOR=30/31, CMP=38/39)
            0x00 | 0x01 | 0x08 | 0x09 | 0x10 | 0x11 | 0x18 | 0x19 | 0x20 | 0x21 | 0x28 | 0x29 | 0x30 | 0x31 | 0x38
            | 0x39 => {
                let sz = if (opc & 1) == 0 { 1 } else { op_sz };
                let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                let dst = self.rm_r(ea, rm, sz, has_rex);
                let src = self.get_reg(reg, sz, has_rex);
                let res = self.exec_alu(opc >> 3, dst, src, sz);
                if (opc >> 3) != 7 {
                    self.rm_w(ea, rm, sz, has_rex, res);
                }
            }
            // ALU r, r/m (ADD=02/03, OR=0A/0B, ADC=12/13, SBB=1A/1B, AND=22/23, SUB=2A/2B, XOR=32/33, CMP=3A/3B)
            0x02 | 0x03 | 0x0A | 0x0B | 0x12 | 0x13 | 0x1A | 0x1B | 0x22 | 0x23 | 0x2A | 0x2B | 0x32 | 0x33 | 0x3A
            | 0x3B => {
                let sz = if (opc & 1) == 0 { 1 } else { op_sz };
                let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                let dst = self.get_reg(reg, sz, has_rex);
                let src = self.rm_r(ea, rm, sz, has_rex);
                let res = self.exec_alu(opc >> 3, dst, src, sz);
                if (opc >> 3) != 7 {
                    self.set_reg(reg, sz, has_rex, res);
                }
            }
            // XOR/AND/OR/ADD/SUB eax, imm32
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
                let imm_len = match opc { 0x80 | 0x83 => 1, _ => if sz == 2 { 2 } else { 4 } };
                let (sub, ea, rm) = self.decode_modrm_imm(0, rex_x, rex_b, fs_seg, imm_len);
                let imm = match opc {
                    0x80 => self.fetch8() as u64,
                    0x83 => self.fetch8() as i8 as i64 as u64,
                    _ => if sz == 2 { self.fetch16() as u64 } else { self.fetch32() as i32 as i64 as u64 },
                };
                let dst = self.rm_r(ea, rm, sz, has_rex);
                let res = self.exec_alu(sub as u8, dst, imm, sz);
                if sub != 7 {
                    self.rm_w(ea, rm, sz, has_rex, res);
                }
            }
            // TEST r/m, r (0x84/0x85)
            0x84 | 0x85 => {
                let sz = if opc == 0x84 { 1 } else { op_sz };
                let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                let a = self.rm_r(ea, rm, sz, has_rex);
                let b = self.get_reg(reg, sz, has_rex);
                self.alu_logic(a & b, sz);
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
                let c = cnt & if sz == 8 { 63 } else { 31 };
                let v = self.rm_r(ea, rm, sz, has_rex);
                let bits = (sz as u32) * 8;
                let wmask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
                let res = if c == 0 {
                    v
                } else {
                    let r = match sub {
                        4 => (v.wrapping_shl(c)) & wmask,
                        5 => (v & wmask).wrapping_shr(c),
                        7 => {
                            let sv: i64 = match sz {
                                1 => (v as i8) as i64,
                                2 => (v as i16) as i64,
                                4 => (v as i32) as i64,
                                _ => v as i64,
                            };
                            ((sv.wrapping_shr(c)) as u64) & wmask
                        }
                        _ => panic!("unhandled shift sub={sub} at {start_pc:#x}"),
                    };
                    self.set_zsp(r, sz);
                    r
                };
                self.rm_w(ea, rm, sz, has_rex, res);
            }
            // Group 3 (0xF6/0xF7): TEST imm, NOT, NEG, MUL, IMUL, DIV, IDIV
            0xF6 | 0xF7 => {
                let sz = if opc == 0xF6 { 1 } else { op_sz };
                let (sub, ea, rm) = self.decode_modrm(0, rex_x, rex_b, fs_seg);
                let v = self.rm_r(ea, rm, sz, has_rex);
                match sub {
                    0 | 1 => {
                        let imm = match sz {
                            1 => self.fetch8() as u64,
                            2 => self.fetch16() as u64,
                            _ => self.fetch32() as i32 as i64 as u64,
                        };
                        self.alu_logic(v & imm, sz);
                    }
                    2 => self.rm_w(ea, rm, sz, has_rex, !v),
                    3 => {
                        let r = self.alu_sub(0, v, false, sz);
                        self.rm_w(ea, rm, sz, has_rex, r);
                    }
                    4 => {
                        let (lo, hi, ovf) = match sz {
                            1 => { let p = ((self.regs[0] & 0xFF) * (v & 0xFF)) as u64; (p, 0, (p >> 8) != 0) }
                            2 => { let p = (self.regs[0] & 0xFFFF) * (v & 0xFFFF); (p, p >> 16, (p >> 16) != 0) }
                            4 => { let p = (self.regs[0] & 0xFFFF_FFFF) * (v & 0xFFFF_FFFF); (p & 0xFFFF_FFFF, p >> 32, (p >> 32) != 0) }
                            _ => { let p = (self.regs[0] as u128) * (v as u128); (p as u64, (p >> 64) as u64, (p >> 64) != 0) }
                        };
                        self.set_reg(0, if sz == 1 { 2 } else { sz }, false, lo);
                        if sz > 1 { self.set_reg(2, sz, false, hi); }
                        self.cf = ovf;
                        self.of = ovf;
                    }
                    5 => {
                        let (lo, hi, ovf) = match sz {
                            1 => { let p = (self.regs[0] as i8 as i16) * (v as i8 as i16); (p as u16 as u64, 0, (p as i8 as i16) != p) }
                            2 => { let p = (self.regs[0] as i16 as i32) * (v as i16 as i32); (p as u16 as u64, (p >> 16) as u16 as u64, (p as i16 as i32) != p) }
                            4 => { let p = (self.regs[0] as i32 as i64) * (v as i32 as i64); (p as u32 as u64, (p >> 32) as u32 as u64, (p as i32 as i64) != p) }
                            _ => { let p = (self.regs[0] as i64 as i128) * (v as i64 as i128); (p as u64, (p >> 64) as u64, (p as i64 as i128) != p) }
                        };
                        self.set_reg(0, if sz == 1 { 2 } else { sz }, false, lo);
                        if sz > 1 { self.set_reg(2, sz, false, hi); }
                        self.cf = ovf;
                        self.of = ovf;
                    }
                    6 => match sz {
                        1 => {
                            let (n, d) = ((self.regs[0] & 0xFFFF) as u16, (v & 0xFF) as u16);
                            self.set_reg(0, 2, false, ((n / d) as u8 as u64) | (((n % d) as u8 as u64) << 8));
                        }
                        2 => {
                            let (n, d) = (((self.regs[2] & 0xFFFF) << 16) | (self.regs[0] & 0xFFFF), v & 0xFFFF);
                            self.set_reg(0, 2, false, n / d);
                            self.set_reg(2, 2, false, n % d);
                        }
                        4 => {
                            let (n, d) = (((self.regs[2] & 0xFFFF_FFFF) << 32) | (self.regs[0] & 0xFFFF_FFFF), v & 0xFFFF_FFFF);
                            self.regs[0] = (n / d) & 0xFFFF_FFFF;
                            self.regs[2] = (n % d) & 0xFFFF_FFFF;
                        }
                        _ => {
                            let (n, d) = (((self.regs[2] as u128) << 64) | (self.regs[0] as u128), v as u128);
                            self.regs[0] = (n / d) as u64;
                            self.regs[2] = (n % d) as u64;
                        }
                    },
                    7 => match sz {
                        1 => {
                            let (n, d) = (self.regs[0] as i16, v as i8 as i16);
                            self.set_reg(0, 2, false, ((n / d) as i8 as u8 as u64) | (((n % d) as i8 as u8 as u64) << 8));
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
                    },
                    _ => unreachable!(),
                }
            }
            // Group 5 (0xFF): DEC r/m (/1), CALL r/m64 (/2), JMP r/m64 (/4)
            0xFF => {
                let (sub, ea, rm) = self.decode_modrm(0, rex_x, rex_b, fs_seg);
                match sub {
                    1 => {
                        let v = self.rm_r(ea, rm, op_sz, has_rex);
                        let saved_cf = self.cf;
                        let r = self.alu_sub(v, 1, false, op_sz);
                        self.cf = saved_cf;
                        self.rm_w(ea, rm, op_sz, has_rex, r);
                    }
                    2 => {
                        let target = self.rm_r(ea, rm, 8, true);
                        let ret_pc = self.rip;
                        self.push64(ret_pc);
                        self.rip = target;
                    }
                    4 => self.rip = self.rm_r(ea, rm, 8, true),
                    _ => panic!("unhandled FF /{sub} at {start_pc:#x}"),
                }
            }
            // Two-byte 0x0F opcodes!
            0x0F => {
                let op2 = self.fetch8();
                match op2 {
                    0x0B => panic!("hit UD2 trap at {start_pc:#x}"),
                    0x80..=0x8F => {
                        let rel = self.fetch32() as i32 as i64;
                        if self.eval_cc(op2 - 0x80) {
                            self.rip = (self.rip as i64).wrapping_add(rel) as u64;
                        }
                    }
                    0x90..=0x9F => {
                        let (_, ea, rm) = self.decode_modrm(0, rex_x, rex_b, fs_seg);
                        let v = u64::from(self.eval_cc(op2 - 0x90));
                        self.rm_w(ea, rm, 1, has_rex, v);
                    }
                    0x40..=0x4F => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let v = self.rm_r(ea, rm, op_sz, has_rex);
                        if self.eval_cc(op2 - 0x40) {
                            self.set_reg(reg, op_sz, has_rex, v);
                        }
                    }
                    0xAF => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let a = self.get_reg(reg, op_sz, has_rex);
                        let b = self.rm_r(ea, rm, op_sz, has_rex);
                        let (res, ovf) = match op_sz {
                            2 => { let p = (a as i16 as i32) * (b as i16 as i32); (p as u16 as u64, (p as i16 as i32) != p) }
                            4 => { let p = (a as i32 as i64) * (b as i32 as i64); (p as u32 as u64, (p as i32 as i64) != p) }
                            _ => { let p = (a as i64 as i128) * (b as i64 as i128); (p as u64, (p as i64 as i128) != p) }
                        };
                        self.cf = ovf;
                        self.of = ovf;
                        self.set_reg(reg, op_sz, has_rex, res);
                    }
                    0xB6 | 0xB7 | 0xBE | 0xBF => {
                        let src_sz = if (op2 & 1) == 0 { 1 } else { 2 };
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let v = self.rm_r(ea, rm, src_sz, has_rex);
                        let out = if op2 >= 0xBE {
                            if src_sz == 1 { (v as i8 as i64) as u64 } else { (v as i16 as i64) as u64 }
                        } else {
                            v
                        };
                        self.set_reg(reg, op_sz, has_rex, out);
                    }
                    0xA5 | 0xAD => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        assert_eq!(op_sz, 8);
                        let c = (self.regs[1] & 63) as u32;
                        let dst = self.rm_r(ea, rm, 8, true);
                        let src = self.regs[reg];
                        let res = if c == 0 {
                            dst
                        } else if op2 == 0xA5 {
                            (dst << c) | (src >> (64 - c))
                        } else {
                            (dst >> c) | (src << (64 - c))
                        };
                        self.rm_w(ea, rm, 8, true, res);
                    }
                    0xC0 | 0xC1 => {
                        let sz = if op2 == 0xC0 { 1 } else { op_sz };
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let dst = self.rm_r(ea, rm, sz, has_rex);
                        let src = self.get_reg(reg, sz, has_rex);
                        let sum = self.alu_add(dst, src, false, sz);
                        self.set_reg(reg, sz, has_rex, dst);
                        self.rm_w(ea, rm, sz, has_rex, sum);
                    }
                    0xB0 | 0xB1 => {
                        let sz = if op2 == 0xB0 { 1 } else { op_sz };
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let dst = self.rm_r(ea, rm, sz, has_rex);
                        let acc = self.get_reg(0, sz, has_rex);
                        self.alu_sub(acc, dst, false, sz);
                        if self.zf {
                            let src = self.get_reg(reg, sz, has_rex);
                            self.rm_w(ea, rm, sz, has_rex, src);
                        } else {
                            self.set_reg(0, sz, has_rex, dst);
                        }
                    }
                    0xC7 => {
                        let (sub, ea, _) = self.decode_modrm(0, rex_x, rex_b, fs_seg);
                        assert_eq!(sub, 1);
                        let a = ea.expect("cmpxchg16b needs memory");
                        let (lo, hi) = (self.r64(a), self.r64(a + 8));
                        if lo == self.regs[0] && hi == self.regs[2] {
                            self.zf = true;
                            self.w64(a, self.regs[3]);
                            self.w64(a + 8, self.regs[1]);
                        } else {
                            self.zf = false;
                            self.regs[0] = lo;
                            self.regs[2] = hi;
                        }
                    }
                    0xAE => assert_eq!(self.fetch8(), 0xF0, "unexpected 0F AE"),
                    0x10 => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        if pf2 {
                            let v = self.xmm_r64(ea, rm);
                            self.set_xmm_f64(reg, v);
                        } else {
                            let v = self.xmm_r32(ea, rm);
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
                    0x58 | 0x59 | 0x5C | 0x5E | 0x51 => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        if pf2 {
                            let (a, b) = (self.xmm_f64(reg), self.xmm_r64(ea, rm));
                            let r = match op2 { 0x58 => a + b, 0x59 => a * b, 0x5C => a - b, 0x5E => a / b, _ => b.sqrt() };
                            self.set_xmm_f64(reg, r);
                        } else {
                            let (a, b) = (self.xmm_f32(reg), self.xmm_r32(ea, rm));
                            let r = match op2 { 0x58 => a + b, 0x59 => a * b, 0x5C => a - b, 0x5E => a / b, _ => b.sqrt() };
                            self.set_xmm_f32(reg, r);
                        }
                    }
                    0x2E => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let (nan, lt, eq) = if p66 {
                            let (a, b) = (self.xmm_f64(reg), self.xmm_r64(ea, rm));
                            (a.is_nan() || b.is_nan(), a < b, a == b)
                        } else {
                            let (a, b) = (self.xmm_f32(reg), self.xmm_r32(ea, rm));
                            (a.is_nan() || b.is_nan(), a < b, a == b)
                        };
                        self.of = false;
                        self.sf = false;
                        (self.zf, self.pf, self.cf) = if nan { (true, true, true) } else if eq { (true, false, false) } else if lt { (false, false, true) } else { (false, false, false) };
                    }
                    0x2A => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let iv = self.rm_r(ea, rm, op_sz, has_rex);
                        let sv: i64 = if rex_w { iv as i64 } else { (iv as i32) as i64 };
                        if pf2 { self.set_xmm_f64(reg, sv as f64); } else { self.set_xmm_f32(reg, sv as f32); }
                    }
                    0x2C => {
                        // Intel SDM CVTTSS2SI / CVTTSD2SI: NaN or out-of-range yields integer indefinite
                        // (`i64::MIN` for 64-bit, `i32::MIN` for 32-bit), NOT Rust's saturating `as`.
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let v = if pf2 { self.xmm_r64(ea, rm) } else { self.xmm_r32(ea, rm) as f64 };
                        let sv: i64 = if op_sz == 8 {
                            if v.is_nan() || v < -9223372036854775808.0 || v >= 9223372036854775808.0 {
                                i64::MIN
                            } else {
                                v as i64
                            }
                        } else if v.is_nan() || v < -2147483648.0 || v >= 2147483648.0 {
                            i32::MIN as i64
                        } else {
                            v as i32 as i64
                        };
                        self.set_reg(reg, op_sz, has_rex, sv as u64);
                    }
                    0x57 => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        let rhs = if let Some(a) = ea {
                            let mut b = [0u8; 16];
                            for (i, slot) in b.iter_mut().enumerate() {
                                *slot = self.r8(a + i as u64);
                            }
                            b
                        } else {
                            self.xmm[rm]
                        };
                        for i in 0..16 {
                            self.xmm[reg][i] ^= rhs[i];
                        }
                    }
                    0x5A => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        if pf2 {
                            let v = self.xmm_r64(ea, rm) as f32;
                            self.set_xmm_f32(reg, v);
                        } else {
                            let v = self.xmm_r32(ea, rm) as f64;
                            self.set_xmm_f64(reg, v);
                        }
                    }
                    0x6E => {
                        let (reg, ea, rm) = self.decode_modrm(rex_r, rex_x, rex_b, fs_seg);
                        self.xmm[reg] = [0u8; 16];
                        if rex_w {
                            let v = self.rm_r(ea, rm, 8, true);
                            self.xmm[reg][0..8].copy_from_slice(&v.to_le_bytes());
                        } else {
                            let v = self.rm_r(ea, rm, 4, true) as u32;
                            self.xmm[reg][0..4].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    _ => panic!("unhandled 0F {op2:#04x} at {start_pc:#x}"),
                }
            }
            _ => panic!("unhandled opcode {opc:#04x} at {start_pc:#x}"),
        }
    }

    fn alu_logic(&mut self, r: u64, sz: u8) -> u64 {
        self.cf = false;
        self.of = false;
        self.set_zsp(r, sz);
        r
    }

    fn exec_alu(&mut self, op: u8, dst: u64, src: u64, sz: u8) -> u64 {
        match op {
            0 => self.alu_add(dst, src, false, sz),
            1 => self.alu_logic(dst | src, sz),
            2 => self.alu_add(dst, src, self.cf, sz),
            3 => self.alu_sub(dst, src, self.cf, sz),
            4 => self.alu_logic(dst & src, sz),
            5 | 7 => self.alu_sub(dst, src, false, sz),
            6 => self.alu_logic(dst ^ src, sz),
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

fn op_s(fb: &mut FuncBuilder<'_>, code: u8, ty: u8, flags: u16, a: u32, b: u32) -> u32 {
    let sz = match ty {
        TY_I8 => 1,
        TY_I16 => 2,
        TY_I32 | TY_F32 => 4,
        TY_I128 => 16,
        _ => 8,
    };
    let d = fb.slot_bytes(sz, sz);
    push_op(fb, code, ty, flags, d, a, b);
    d
}

fn op_b(fb: &mut FuncBuilder<'_>, code: u8, ty: u8, flags: u16, a: u32, b: u32) -> u32 {
    let d = fb.slot_bytes(1, 1);
    push_op(fb, code, ty, flags, d, a, b);
    d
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

fn cf64(fb: &mut FuncBuilder<'_>, v: f64) -> u32 {
    let s = fb.slot_bytes(8, 8);
    fb.konst(TY_F64, s, v.to_bits());
    s
}

fn c128(fb: &mut FuncBuilder<'_>, v: u128) -> u32 {
    let s = fb.slot_bytes(16, 16);
    fb.konst(TY_I64, s, v as u64);
    fb.konst(TY_I64, s + 8, (v >> 64) as u64);
    s
}

fn assert_objdump_clean(bytes: &[u8], tag: &str) {
    let objdump = llvm_tool("llvm-objdump");
    if objdump.exists() {
        let path = std::env::temp_dir().join(format!("concorde_x86_{tag}.elf"));
        std::fs::write(&path, bytes).unwrap();
        let od = Command::new(&objdump).args(["-d", path.to_str().unwrap()]).output().unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(od.status.success());
        let dis = String::from_utf8_lossy(&od.stdout);
        assert_has_none(&dis, &["<unknown>", "(bad)"], tag);
    }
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
        let sum = op_s(&mut fb, OP_ADD, TY_I64, 0, a, c);
        let diff = op_s(&mut fb, OP_SUB, TY_I64, 0, sum, c);
        let prod = op_s(&mut fb, OP_MUL, TY_I64, 0, c, c);
        let quot = op_s(&mut fb, OP_UDIV, TY_I64, 0, a, c);
        let rem = op_s(&mut fb, OP_UREM, TY_I64, 0, a, c);
        let neg = c64(&mut fb, (-1000i64) as u64);
        let seven = c64(&mut fb, 7);
        let sq = op_s(&mut fb, OP_SDIV, TY_I64, 0, neg, seven);
        let sr = op_s(&mut fb, OP_SREM, TY_I64, 0, neg, seven);
        let sh = c64(&mut fb, 3);
        let shl = op_s(&mut fb, OP_SHL, TY_I64, 0, prod, sh);
        let ashr = op_s(&mut fb, OP_ASHR, TY_I64, 0, neg, sh);

        let mut acc = quot;
        for s in [rem, shl, sq, sr, ashr] {
            acc = op_s(&mut fb, OP_ADD, TY_I64, 0, acc, s);
        }
        let t6 = op_s(&mut fb, OP_XOR, TY_I64, 0, acc, diff);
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
        let sum = op_s(&mut fb, OP_ADD, TY_I128, 0, a, c);
        let diff = op_s(&mut fb, OP_SUB, TY_I128, 0, sum, c);
        let prod = op_s(&mut fb, OP_MUL, TY_I128, 0, diff, c);
        let sh1 = c64(&mut fb, 13);
        let s1 = op_s(&mut fb, OP_SHL, TY_I128, 0, prod, sh1);
        let sh2 = c64(&mut fb, 70);
        let s2 = op_s(&mut fb, OP_LSHR, TY_I128, 0, prod, sh2);
        let neg_v = c128(&mut fb, (-1234567890123456789012345i128) as u128);
        let s3 = op_s(&mut fb, OP_ASHR, TY_I128, 0, neg_v, sh2);
        let out1 = op_s(&mut fb, OP_XOR, TY_I128, 0, s1, s2);
        let out2 = op_s(&mut fb, OP_ADD, TY_I128, 0, out1, s3);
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
        let _ssum = op_s(&mut fb, OP_ADDOVF_S, TY_I64, 2, imax, one64);
        let b_ovf = fb.m.new_block();
        push_op(&mut fb, OP_BR_OVF, TY_I8, 2, 0, b_ovf.0, 0);
        let bad = c64(&mut fb, 0xBAD);
        ret_int(&mut fb, TY_I64, bad);

        fb.m.place_block(b_ovf);
        let neg5 = fb.slot_bytes(1, 1);
        fb.konst(TY_I8, neg5, (-5i8 as u8) as u64);
        let slt_ok = op_b(&mut fb, OP_ICMP_SLT, TY_I8, 1, neg5, 10);
        let b_jmp_ok = fb.m.new_block();
        push_op(&mut fb, OP_JMP_SLT, TY_I8, 1, b_jmp_ok.0, neg5, 0);
        let bad2 = c64(&mut fb, 0xBAD2);
        ret_int(&mut fb, TY_I64, bad2);
        fb.m.place_block(b_jmp_ok);

        let o1 = op_s(&mut fb, OP_ZEXT, TY_I64, TY_I8 as u16, pair + 8, 0);
        let o2 = op_s(&mut fb, OP_ZEXT, TY_I64, TY_I8 as u16, mul128 + 16, 0);
        let o3 = op_s(&mut fb, OP_ZEXT, TY_I64, TY_I8 as u16, slt_ok, 0);
        let sh = c64(&mut fb, 1);
        let o1s = op_s(&mut fb, OP_SHL, TY_I64, 0, o1, sh);
        let res0 = op_s(&mut fb, OP_OR, TY_I64, 0, o1s, o2);
        let res = op_s(&mut fb, OP_ADD, TY_I64, 0, res0, o3);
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
        let (f9, f4, f25) = (cf64(&mut fb, 9.0), cf64(&mut fb, 4.0), cf64(&mut fb, 2.5));
        let sq = op_s(&mut fb, OP_FSQRT, TY_F64, 0, f9, 0);
        let mul = op_s(&mut fb, OP_FMUL, TY_F64, 0, sq, f4);
        let neg25 = op_s(&mut fb, OP_FNEG, TY_F64, 0, f25, 0);
        let sum = op_s(&mut fb, OP_FADD, TY_F64, 0, mul, neg25);
        let int9 = op_s(&mut fb, OP_FPTOSI, TY_I64, 1, sum, 0);

        let big_u = c64(&mut fb, 0x8000_0000_0000_0800u64);
        let big_f = op_s(&mut fb, OP_UITOFP, TY_F64, TY_I64 as u16, big_u, 0);
        let big_back = op_s(&mut fb, OP_FPTOUI, TY_I64, 1, big_f, 0);
        let eq_big = op_b(&mut fb, OP_ICMP_EQ, TY_I64, 0, big_back, big_u);

        let nan = cf64(&mut fb, f64::NAN);
        let c_eq = op_b(&mut fb, OP_FCMP_EQ, TY_F64, 0, nan, nan);
        let c_ne = op_b(&mut fb, OP_FCMP_NE, TY_F64, 0, nan, nan);
        let c_lt = op_b(&mut fb, OP_FCMP_LT, TY_F64, 0, nan, f9);
        let c_le = op_b(&mut fb, OP_FCMP_LE, TY_F64, 0, nan, f9);
        let c_gt = op_b(&mut fb, OP_FCMP_GT, TY_F64, 0, nan, f9);
        let c_ge = op_b(&mut fb, OP_FCMP_GE, TY_F64, 0, nan, f9);

        let c100 = c64(&mut fb, 100);
        let mut acc = op_s(&mut fb, OP_MUL, TY_I64, 0, int9, c100);
        for (flag, weight) in [(eq_big, 10u64), (c_ne, 1), (c_eq, 1000), (c_lt, 1000), (c_le, 1000), (c_gt, 1000), (c_ge, 1000)] {
            let z = op_s(&mut fb, OP_ZEXT, TY_I64, TY_I8 as u16, flag, 0);
            let w = c64(&mut fb, weight);
            let p = op_s(&mut fb, OP_MUL, TY_I64, 0, z, w);
            acc = op_s(&mut fb, OP_ADD, TY_I64, 0, acc, p);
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
    let (f_fib, f_many, f_main) = (m.declare_func(), m.declare_func(), m.declare_func());
    set_name(&mut m, f_fib, "fib");
    set_name(&mut m, f_many, "sum_many");
    set_name(&mut m, f_main, "main");
    m.entry_func = f_main.0;

    // fib(n)
    {
        let mut fb = FuncBuilder::new(&mut m, f_fib, 0);
        let n = op_s(&mut fb, OP_PARAM, TY_I64, 0, 0, 0);
        let two = c64(&mut fb, 2);
        let cond = op_b(&mut fb, OP_ICMP_ULT, TY_I64, 0, n, two);
        let b_rec = fb.m.new_block();
        push_op(&mut fb, OP_JMPZ, TY_I8, 0, 0, cond, b_rec.0);
        ret_int(&mut fb, TY_I64, n);
        fb.m.place_block(b_rec);
        let one = c64(&mut fb, 1);
        let nm1 = op_s(&mut fb, OP_SUB, TY_I64, 0, n, one);
        push_op(&mut fb, OP_ARG, TY_I64, 0, 0, nm1, 0);
        push_op(&mut fb, OP_CALL, TY_I64, 0, 0, f_fib.0, 0);
        let r1 = op_s(&mut fb, OP_RETVAL, TY_I64, 0, 0, 0);
        let nm2 = op_s(&mut fb, OP_SUB, TY_I64, 0, n, two);
        push_op(&mut fb, OP_ARG, TY_I64, 0, 0, nm2, 0);
        push_op(&mut fb, OP_CALL, TY_I64, 0, 0, f_fib.0, 0);
        let r2 = op_s(&mut fb, OP_RETVAL, TY_I64, 0, 0, 0);
        let tot = op_s(&mut fb, OP_ADD, TY_I64, 0, r1, r2);
        ret_int(&mut fb, TY_I64, tot);
        fb.finish();
    }

    // sum_many(g0..g5, stk0, stk1, f0..f7)
    {
        let mut fb = FuncBuilder::new(&mut m, f_many, 0);
        let mut g = [0u32; 8];
        for i in 0..6 {
            g[i] = op_s(&mut fb, OP_PARAM, TY_I64, i as u16, 0, 0);
        }
        g[6] = op_s(&mut fb, OP_PARAMSTK, TY_I64, 0, 16, 0);
        g[7] = op_s(&mut fb, OP_PARAMSTK, TY_I64, 0, 24, 0);
        let mut fp = [0u32; 8];
        for i in 0..8 {
            fp[i] = op_s(&mut fb, OP_PARAMF, TY_F64, i as u16, 0, 0);
        }
        let mut acc = g[0];
        for &s in &g[1..] {
            acc = op_s(&mut fb, OP_ADD, TY_I64, 0, acc, s);
        }
        for &fs in &fp {
            let iv = op_s(&mut fb, OP_FPTOSI, TY_I64, 1, fs, 0);
            acc = op_s(&mut fb, OP_ADD, TY_I64, 0, acc, iv);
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
        let fib15 = op_s(&mut fb, OP_RETVAL, TY_I64, 0, 0, 0);

        for i in 0..6u64 {
            let s = c64(&mut fb, i + 1);
            push_op(&mut fb, OP_ARG, TY_I64, i as u16, 0, s, 0);
        }
        let (s7, s8) = (c64(&mut fb, 7), c64(&mut fb, 8));
        push_op(&mut fb, OP_ARGSTK, TY_I64, 0, 0, s7, 0);
        push_op(&mut fb, OP_ARGSTK, TY_I64, 0, 0, s8, 8);
        for i in 0..8u64 {
            let fs = cf64(&mut fb, ((i + 1) * 10) as f64);
            push_op(&mut fb, OP_ARGF, TY_F64, i as u16, 0, fs, 0);
        }
        let fp_many = op_s(&mut fb, OP_FUNCADDR, TY_PTR, 0, f_many.0, 0);
        push_op(&mut fb, OP_CALLIND, TY_I64, 0, 0, fp_many, 0);
        let many_res = op_s(&mut fb, OP_RETVAL, TY_I64, 0, 0, 0);
        let ans = op_s(&mut fb, OP_ADD, TY_I64, 0, fib15, many_res);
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
        let ro_p = op_s(&mut fb, OP_GLOBALADDR, TY_PTR, 1, ro_off, 0);
        let buf = fb.slot_bytes(16, 16);
        let buf_p = op_s(&mut fb, OP_FRAMEADDR, TY_PTR, 0, buf, 0);
        push_op(&mut fb, OP_MEMCPY, TY_I8, 0, buf_p, ro_p, 16);
        let buf2 = fb.slot_bytes(16, 16);
        push_op(&mut fb, OP_COPYN, TY_I8, 0, buf2, buf, 16);
        let buf2_p = op_s(&mut fb, OP_FRAMEADDR, TY_PTR, 0, buf2, 0);

        let idx9 = op_s(&mut fb, OP_CONST, TY_I64, pack_reg_flags(0, 0, 0, 5), 9, 0);
        let ch9 = op_b(&mut fb, OP_LOAD_IDX, TY_I8, pack_reg_flags(0, 0, 5, 0), buf2_p, idx9);
        let idx10 = op_s(&mut fb, OP_CONST, TY_I64, pack_reg_flags(0, 0, 0, 6), 10, 0);
        let val_z = op_b(&mut fb, OP_CONST, TY_I8, pack_reg_flags(0, 0, 0, 13), b'Z' as u32, 0);
        push_op(&mut fb, OP_STORE_IDX, TY_I8, pack_reg_flags(0, 13, 0, 6), buf2_p, val_z, idx10);
        let ch10 = op_b(&mut fb, OP_LOAD_IDX, TY_I8, 0, buf2_p, idx10);

        let a64 = c64(&mut fb, 100);
        let a64_p = op_s(&mut fb, OP_FRAMEADDR, TY_PTR, 0, a64, 0);
        let add25 = c64(&mut fb, 25);
        let old_a = op_s(&mut fb, OP_FETCH_ADD, TY_I64, ORD_ACQREL as u16, a64_p, add25);
        let max200 = c64(&mut fb, 200);
        let old_m = op_s(&mut fb, OP_FETCH_UMAX, TY_I64, ORD_ACQREL as u16, a64_p, max200);
        let cur_a = op_s(&mut fb, OP_ATOMIC_LOAD, TY_I64, ORD_ACQREL as u16, a64_p, 0);
        push_op(&mut fb, OP_FENCE, TY_I8, ORD_ACQREL as u16, 0, 0, 0);

        let a128 = c128(&mut fb, 0xAAAA_BBBB_CCCC_DDDD_0000_0000_0000_0005);
        let a128_p = op_s(&mut fb, OP_FRAMEADDR, TY_PTR, 0, a128, 0);
        let exp_des = fb.slot_bytes(32, 16);
        fb.konst(TY_I64, exp_des, 5);
        fb.konst(TY_I64, exp_des + 8, 0xAAAA_BBBB_CCCC_DDDD);
        fb.konst(TY_I64, exp_des + 16, 42);
        fb.konst(TY_I64, exp_des + 24, 0x1111_2222_3333_4444);
        let cas_out = fb.slot_bytes(24, 16);
        push_op(&mut fb, OP_ATOMIC_CAS, TY_I128, ORD_ACQREL as u16, cas_out, a128_p, exp_des);
        let loaded128 = op_s(&mut fb, OP_ATOMIC_LOAD, TY_I128, ORD_ACQREL as u16, a128_p, 0);

        let tp0 = op_s(&mut fb, OP_TLSADDR, TY_PTR, 0, tlv0, 0);
        let tv0 = op_s(&mut fb, OP_LOAD, TY_I64, 0, tp0, 0);
        let tp1 = op_s(&mut fb, OP_TLSADDR, TY_PTR, 0, tlv1, 0);
        let c77 = c64(&mut fb, 77);
        push_op(&mut fb, OP_STORE, TY_I64, 0, tp1, c77, 0);
        let tv1 = op_s(&mut fb, OP_LOAD, TY_I64, 0, tp1, 0);

        let z9 = op_s(&mut fb, OP_ZEXT, TY_I64, TY_I8 as u16, ch9, 0);
        let z10 = op_s(&mut fb, OP_ZEXT, TY_I64, TY_I8 as u16, ch10, 0);
        let zok = op_s(&mut fb, OP_ZEXT, TY_I64, TY_I8 as u16, cas_out + 16, 0);
        let mask_ff = c64(&mut fb, 0xFF);
        let tv0_lo = op_s(&mut fb, OP_AND, TY_I64, 0, tv0, mask_ff);

        let mut acc = z9;
        for s in [z10, old_a, old_m, cur_a, zok, loaded128, tv1, tv0_lo] {
            acc = op_s(&mut fb, OP_ADD, TY_I64, 0, acc, s);
        }
        ret_int(&mut fb, TY_I64, acc);
        fb.finish();
    }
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
    if !llvm_tool("llvm-readobj").exists() || !llvm_tool("llvm-objdump").exists() {
        return;
    }
    let ctx = MetalContext::empty().expect("MetalContext");
    let mut m = build_rich_x86_module(&ctx);
    for (label, cfg, interp) in [
        ("gnu", ElfConfig::X86_64_LINUX_GNU, "/lib64/ld-linux-x86-64.so.2"),
        ("musl", ElfConfig::X86_64_LINUX_MUSL, "/lib/ld-musl-x86_64.so.1"),
    ] {
        let (bytes, _tm) = compile_bytes(&mut m, ElfConfig { dead_strip: true, ..cfg }).expect("compile ELF x86_64");
        let (ro_s, od_s) = inspect_elf(&bytes, &format!("test_x86_{label}"), &["-d", "--dwarf=frames"]);
        assert_has_all(
            &ro_s,
            &[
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
            ],
            label,
        );
        assert!(bytes.windows(interp.len()).any(|w| w == interp.as_bytes()), "missing interp {interp}");
        assert_has_none(&ro_s, &["unreachable_dead_fn"], label);
        assert_has_none(&od_s, &["<unknown>"], label);
        assert_has_all(&od_s, &["<_start>:", "Return address column: 16"], label);
        assert!(od_s.contains("fs:0x0") || od_s.contains("fs:0"), "missing Variant-II `%fs:0` TLS ({label})");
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
    assert_has_all(
        &ot_s,
        &["16777223", "LC_DYLD_CHAINED_FIXUPS", "LC_MAIN", "LC_CODE_SIGNATURE", "__eh_frame", "__gcc_except_tab", "__thread_vars"],
        "x86_macho otool",
    );

    let cs = Command::new("/usr/bin/codesign").args(["--verify", "--strict", path.to_str().unwrap()]).output().unwrap();
    assert!(cs.status.success(), "codesign --verify failed on x86_64 Mach-O: {}", String::from_utf8_lossy(&cs.stderr));

    let objdump = llvm_tool("llvm-objdump");
    if objdump.exists() {
        let od = Command::new(&objdump).args(["-d", "--dwarf=frames", path.to_str().unwrap()]).output().unwrap();
        assert!(od.status.success(), "llvm-objdump failed on Mach-O: {}", String::from_utf8_lossy(&od.stderr));
        let od_s = String::from_utf8_lossy(&od.stdout);
        assert_has_none(&od_s, &["<unknown>"], "x86_macho objdump");
        assert_has_all(&od_s, &["Return address column: 16"], "x86_macho objdump");
    }
    let _ = std::fs::remove_file(&path);
}

// ============================================================================
// 4. Wave 42 Direct-Register Synthesis Exhaustive & 120-Program Differential Fuzz
// ============================================================================

fn elf_sym_addr_opt(elf: &[u8], target: &str) -> Option<u64> {
    let shoff = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
    let shentsize = u16::from_le_bytes(elf[58..60].try_into().unwrap()) as usize;
    let shnum = u16::from_le_bytes(elf[60..62].try_into().unwrap()) as usize;
    for i in 0..shnum {
        let s = shoff + i * shentsize;
        if u32::from_le_bytes(elf[s + 4..s + 8].try_into().unwrap()) == 2 {
            let sym_off = u64::from_le_bytes(elf[s + 24..s + 32].try_into().unwrap()) as usize;
            let sym_sz = u64::from_le_bytes(elf[s + 32..s + 40].try_into().unwrap()) as usize;
            let str_idx = u32::from_le_bytes(elf[s + 40..s + 44].try_into().unwrap()) as usize;
            let ss = shoff + str_idx * shentsize;
            let str_off = u64::from_le_bytes(elf[ss + 24..ss + 32].try_into().unwrap()) as usize;
            for j in 0..(sym_sz / 24) {
                let at = sym_off + j * 24;
                let name_off = u32::from_le_bytes(elf[at..at + 4].try_into().unwrap()) as usize;
                let end = elf[str_off + name_off..].iter().position(|&b| b == 0).unwrap_or(0);
                if &elf[str_off + name_off..str_off + name_off + end] == target.as_bytes() {
                    return Some(u64::from_le_bytes(elf[at + 8..at + 16].try_into().unwrap()));
                }
            }
        }
    }
    None
}

fn elf_sym_addr(elf: &[u8], target: &str) -> u64 {
    elf_sym_addr_opt(elf, target).unwrap_or_else(|| panic!("symbol `{target}` not found in ELF .symtab"))
}

fn pack_ro(sub: u16, ca: u16, cb: u16, fd: u16) -> u16 {
    pack_reg_flags(sub, ca, cb, fd) | FLAG_REG_ONLY_D
}

/// Compile `m` natively for host `aarch64-apple-darwin` via `CpuBackend`, run it, and read `n_u64` 64-bit results
/// written to stdout by `main`.
fn run_arm64_native_u64s(m: &ModuleBuf, n_u64: usize, tag: &str) -> Vec<u64> {
    let path = std::env::temp_dir().join(format!("concorde_arm64_ref_{tag}.bin"));
    CpuBackend::new()
        .dead_strip(false)
        .compile(m, path.to_str().unwrap())
        .expect("ARM64 CpuBackend compile");
    let out = Command::new(&path).output().expect("execute native ARM64 reference binary");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "ARM64 native ref `{tag}` exited {:?}: stderr={}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout.len(), n_u64 * 8, "unexpected ARM64 stdout byte count");
    out.stdout.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

#[test]
fn x86_direct_reg_exhaustive_and_size_check() {
    let mut ctx = MetalContext::empty().expect("MetalContext");
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 4096, funcs: 16, blocks: 64 }).unwrap();
    let imp_write = m.import("_write");
    let f_helper = m.declare_func();
    let f_main = m.declare_func();
    set_name(&mut m, f_helper, "direct_helper");
    set_name(&mut m, f_main, "main");
    m.entry_func = f_main.0;

    // `direct_helper(a: u64, b: u64) -> u64`: exercises ALL 9 cache regs (`1=r8, 2=r9, 3=r10, 13=r11,
    // 4=rbx, 5=r12 [SIB!], 6=r13 [disp8=0!], 7=r14, 9=r15`), `FLAG_REG_ONLY_D`, `OP_COPY` 0-byte no-op,
    // 3-addr `lea` `OP_ADD`, `OP_SUB` with `rd==rb`, `OP_MUL`, `OP_SHL/LSHR/ASHR` with `rd==rb`,
    // `OP_ADDI/SUBI/ANDI/ORI/XORI`, `OP_SHLI/LSHRI/ASHRI`, `OP_NEG/NOT`, `OP_ZEXT/SEXT/TRUNC`,
    // `OP_LOAD/STORE/LOAD_IDX/STORE_IDX/PTRIDX` with `r12` & `r13` bases/indices, `OP_ADDOVF/SUBOVF sub=2|3`
    // + `OP_BR_OVF`, `OP_ICMP_* sub=0|1`, `OP_JMP_* sub=0|1`, `OP_JMPZ/JMPNZ`, `OP_RETI` direct!
    {
        let mut fb = FuncBuilder::new(&mut m, f_helper, 0);
        let p0 = fb.slot_bytes(8, 8);
        let p1 = fb.slot_bytes(8, 8);
        let t0 = fb.slot_bytes(8, 8);
        let t1 = fb.slot_bytes(8, 8);
        let t2 = fb.slot_bytes(8, 8);
        let t3 = fb.slot_bytes(8, 8);
        let arr = fb.slot_bytes(64, 16);
        let ptr_s = fb.slot_bytes(8, 8);
        let idx_s = fb.slot_bytes(8, 8);
        let tmp1 = fb.slot_bytes(1, 1);
        let tmp2 = fb.slot_bytes(2, 2);
        let tmp4 = fb.slot_bytes(4, 4);

        // OP_PARAM -> callee-saved r12 (5) & r13 (6) (reg-only!)
        push_op(&mut fb, OP_PARAM, TY_I64, pack_ro(0, 0, 0, 5), p0, 0, 0);
        push_op(&mut fb, OP_PARAM, TY_I64, pack_ro(1, 0, 0, 6), p1, 0, 0);

        // OP_COPY ra == rd (0 bytes!) and ra != rd (r14 = 7)
        push_op(&mut fb, OP_COPY, TY_I64, pack_ro(0, 5, 0, 5), p0, p0, 0);
        push_op(&mut fb, OP_COPY, TY_I64, pack_ro(0, 5, 0, 7), t0, p0, 0);

        // OP_CONST: 0 (xor), u32, negative i32 in i64, full u64
        let c0 = fb.slot_bytes(8, 8);
        let c1 = fb.slot_bytes(8, 8);
        let cneg = fb.slot_bytes(8, 8);
        let cbig = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_CONST, TY_I64, pack_ro(0, 0, 0, 1), c0, 0, 0); // r8 = 0
        push_op(&mut fb, OP_CONST, TY_I64, pack_ro(0, 0, 0, 2), c1, 0x12345, 0); // r9 = 0x12345
        push_op(&mut fb, OP_CONST, TY_I64, pack_ro(0, 0, 0, 3), cneg, (-17i64) as u32, ((-17i64) >> 32) as u32); // r10 = -17
        push_op(&mut fb, OP_CONST, TY_I64, pack_ro(0, 0, 0, 13), cbig, 0xDEAD_BEEF, 0x0123_4567); // r11

        // 3-address `OP_ADD`: r15 (9) = r12 (5) + r13 (6) -> `lea r15, [r12 + r13]`
        push_op(&mut fb, OP_ADD, TY_I64, pack_ro(0, 5, 6, 9), t1, p0, p1);
        // `OP_SUB` with `rd == rb` (`r9 = r15 - r9`)!
        push_op(&mut fb, OP_SUB, TY_I64, pack_ro(0, 9, 2, 2), c1, t1, c1);
        // `OP_MUL`, `OP_AND`, `OP_OR`, `OP_XOR`
        push_op(&mut fb, OP_MUL, TY_I64, pack_ro(0, 2, 3, 2), c1, c1, cneg);
        push_op(&mut fb, OP_XOR, TY_I64, pack_ro(0, 2, 13, 2), c1, c1, cbig);
        // `OP_SHL` with `rd == rb`!
        let sh = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_CONST, TY_I64, pack_ro(0, 0, 0, 4), sh, 5, 0); // rbx = 5
        push_op(&mut fb, OP_SHL, TY_I64, pack_ro(0, 7, 4, 4), sh, t0, sh); // rbx = r14 << 5
        // `OP_ADDI` (3-addr lea & in-place), `OP_SUBI`, `OP_ANDI` (> 2^31!), `OP_ORI`, `OP_XORI`
        push_op(&mut fb, OP_ADDI, TY_I64, pack_ro(0, 4, 0, 1), t2, sh, 200); // r8 = rbx + 200
        push_op(&mut fb, OP_SUBI, TY_I64, pack_ro(0, 1, 0, 1), t2, t2, 17); // r8 -= 17
        push_op(&mut fb, OP_ANDI, TY_I64, pack_ro(0, 2, 0, 3), t3, c1, 0x0FFF); // fits both ARM64 imm16 & x86_64!
        push_op(&mut fb, OP_ORI, TY_I64, pack_ro(0, 3, 0, 3), t3, t3, 0x55);
        push_op(&mut fb, OP_XORI, TY_I64, pack_ro(0, 3, 0, 3), t3, t3, 0xAA);
        // `OP_SHLI`, `OP_LSHRI`, `OP_ASHRI`, `OP_NEG`, `OP_NOT`
        push_op(&mut fb, OP_SHLI, TY_I64, pack_ro(0, 3, 0, 3), t3, t3, 1);
        push_op(&mut fb, OP_LSHRI, TY_I64, pack_ro(0, 3, 0, 3), t3, t3, 3);
        push_op(&mut fb, OP_NEG, TY_I64, pack_ro(0, 3, 0, 3), t3, t3, 0);
        push_op(&mut fb, OP_NOT, TY_I64, pack_ro(0, 3, 0, 3), t3, t3, 0);
        // `OP_TRUNC`, `OP_SEXT`, `OP_ZEXT`
        push_op(&mut fb, OP_TRUNC, TY_I8, pack_ro(0, 3, 0, 13), tmp1, t3, 0); // r11 = i8
        push_op(&mut fb, OP_SEXT, TY_I16, pack_ro(TY_I8 as u16, 13, 0, 13), tmp2, tmp1, 0); // i8 -> i16 (zero-ext upper!)
        push_op(&mut fb, OP_SEXT, TY_I32, pack_ro(TY_I16 as u16, 13, 0, 13), tmp4, tmp2, 0); // i16 -> i32
        push_op(&mut fb, OP_SEXT, TY_I64, pack_ro(TY_I32 as u16, 13, 0, 13), cbig, tmp4, 0); // i32 -> i64
        push_op(&mut fb, OP_ZEXT, TY_I64, pack_ro(TY_I16 as u16, 13, 0, 13), cbig, cbig, 0);

        // `OP_FRAMEADDR` -> r12 (5, tests SIB!), `OP_STORE` disp=0, `OP_LOAD` disp=0,
        // `OP_STORE_IDX` with `base=r13` (6, disp8=0!) and `idx=r12` (5, SIB index=r12!)
        push_op(&mut fb, OP_FRAMEADDR, TY_PTR, pack_ro(0, 0, 0, 6), ptr_s, arr, 0); // r13 = &arr
        push_op(&mut fb, OP_STORE, TY_I64, pack_reg_flags(0, 1, 6, 0), ptr_s, t2, 0); // [r13 + 0] = r8
        push_op(&mut fb, OP_STORE, TY_I64, pack_reg_flags(0, 3, 6, 0), ptr_s, t3, 8); // [r13 + 8] = r10
        push_op(&mut fb, OP_CONST, TY_I64, pack_ro(0, 0, 0, 5), idx_s, 3, 0); // r12 = 3
        push_op(&mut fb, OP_STORE_IDX, TY_I64, pack_reg_flags(3, 13, 6, 5), ptr_s, cbig, idx_s); // [r13 + r12*8] = r11
        let l0 = fb.slot_bytes(8, 8);
        let l3 = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_LOAD, TY_I64, pack_ro(0, 6, 0, 4), l0, ptr_s, 0); // rbx = [r13 + 0]
        push_op(&mut fb, OP_LOAD_IDX, TY_I64, pack_ro(3, 6, 5, 7), l3, ptr_s, idx_s); // r14 = [r13 + r12*8]

        // `OP_ADDOVF_S` sub=2 + `OP_BR_OVF` sub=2 (no overflow -> falls through!)
        push_op(&mut fb, OP_ADDOVF_S, TY_I64, pack_ro(2, 4, 7, 4), l0, l0, l3);
        let b_trap = fb.m.new_block();
        let b_ok = fb.m.new_block();
        push_op(&mut fb, OP_BR_OVF, TY_I8, 2, 0, 0, b_trap.0);

        // `OP_ICMP_EQ` sub=1 & `OP_JMP_NE` sub=1 & `OP_JMPZ`
        let flg = fb.slot_bytes(1, 1);
        push_op(&mut fb, OP_ICMP_SLT, TY_I64, pack_ro(1, 4, 0, 1), flg, l0, 100);
        push_op(&mut fb, OP_JMPZ, TY_I8, pack_reg_flags(0, 1, 0, 0), 0, flg, b_ok.0);
        push_op(&mut fb, OP_ADDI, TY_I64, pack_ro(0, 4, 0, 4), l0, l0, 1);
        push_op(&mut fb, OP_BR, TY_I8, 0, 0, b_ok.0, 0);

        fb.m.place_block(b_trap);
        push_op(&mut fb, OP_CONST, TY_I64, pack_ro(0, 0, 0, 4), l0, 0xBAD, 0);
        fb.m.place_block(b_ok);
        push_op(&mut fb, OP_XOR, TY_I64, pack_ro(0, 4, 9, 4), l0, l0, t1);
        // `OP_RETI` direct from rbx (4), restoring 5 callee-saved regs (sub=4)!
        push_op(&mut fb, OP_RETI, TY_I64, pack_reg_flags(4, 4, 0, 0), 0, l0, 0);
        fb.finish();
    }
    // Mark `direct_helper` prologue as 5 callee-saved regs (`TY_PTR sub 4` saves rbx, r12, r13, r14, r15) + 48 B area.
    m.ops.as_mut_slice()[0].ty = TY_PTR;
    m.ops.as_mut_slice()[0].flags = 4;
    m.ops.as_mut_slice()[0].a += 64;

    // `main`: call `direct_helper(123456, 789012)` and write 8 bytes to stdout (for native ARM64 check) + return it!
    {
        let mut fb = FuncBuilder::new(&mut m, f_main, 0);
        let a0 = c64(&mut fb, 123456);
        let a1 = c64(&mut fb, 789012);
        push_op(&mut fb, OP_ARG, TY_I64, 0, 0, a0, 0);
        push_op(&mut fb, OP_ARG, TY_I64, 1, 0, a1, 0);
        push_op(&mut fb, OP_CALL, TY_I64, 0, 0, f_helper.0, 0);
        let r = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_RETVAL, TY_I64, 0, r, 0, 0);
        let rp = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_FRAMEADDR, TY_PTR, 0, rp, r, 0);
        let fd1 = c64(&mut fb, 1);
        let len8 = c64(&mut fb, 8);
        push_op(&mut fb, OP_ARG, TY_I64, 0, 0, fd1, 0);
        push_op(&mut fb, OP_ARG, TY_PTR, 1, 0, rp, 0);
        push_op(&mut fb, OP_ARG, TY_I64, 2, 0, len8, 0);
        push_op(&mut fb, OP_CALLEXT, TY_I64, 0, 0, imp_write.0, 0);
        let z = c32(&mut fb, 0);
        ret_int(&mut fb, TY_I32, z);
        fb.finish();
    }

    // 1. Native ARM64 reference result!
    let arm_res = run_arm64_native_u64s(&m, 1, "direct_reg")[0];

    // 2. x86_64 GPU == CPU BIT-FOR-BIT!
    let cfg = ElfConfig { dead_strip: false, ..ElfConfig::X86_64_LINUX_GNU };
    m.imports[imp_write.0 as usize] = "write".into();
    let (cpu_elf, tm_cpu) = compile_bytes(&mut m, cfg).expect("x86 CPU ELF");
    let (gpu_elf, _) = compile_bytes_gpu(&mut m, cfg, Some(&mut ctx)).expect("x86 GPU ELF");
    assert_eq!(gpu_elf, cpu_elf, "GPU != CPU on exhaustive direct-reg test!");

    // 3. Verify compact direct-reg code size (was ~1,450 B before direct-reg; now well under 550 B!)
    eprintln!("direct_reg exhaustive .text = {} bytes", tm_cpu.text_bytes);
    assert!(tm_cpu.text_bytes < 600, "direct-reg .text unexpectedly large: {} B", tm_cpu.text_bytes);

    // 4. Verify 0 `<unknown>` in `llvm-objdump -d`!
    assert_objdump_clean(&gpu_elf, "direct_reg");

    // 5. Execute `direct_helper(123456, 789012)` on `x86_exec` and assert exact 64-bit parity with ARM64!
    let (mut cpu, _) = X86Cpu::from_elf(&gpu_elf);
    cpu.regs[7] = 123456; // rdi
    cpu.regs[6] = 789012; // rsi
    let helper_va = elf_sym_addr(&gpu_elf, "direct_helper");
    let (x86_res, _) = cpu.run_fn(helper_va);
    assert_eq!(x86_res, arm_res, "x86_exec ({x86_res:#x}) != ARM64 native ({arm_res:#x})!");
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

#[test]
fn x86_randir_120_programs_match_gpu_and_native_arm64() {
    const N_PROGS: usize = 120;
    let mut ctx = MetalContext::empty().expect("MetalContext");
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 32768, funcs: 256, blocks: 2048 }).unwrap();
    let imp_write = m.import("_write");

    let mut fids = Vec::with_capacity(N_PROGS);
    for k in 0..N_PROGS {
        let fid = m.declare_func();
        set_name(&mut m, fid, &format!("fuzz_{k}"));
        fids.push(fid);
    }
    let f_main = m.declare_func();
    set_name(&mut m, f_main, "main");
    m.entry_func = f_main.0;

    // 9 x86_64/ARM64 shared cache tags: caller-saved `[1, 2, 3, 13]` + callee-saved `[4, 5, 6, 7, 9]`.
    // Wait: inside a single function with no calls, all 9 are live & callee-saved `4,5,6,7,9` are saved/restored!
    const TAGS: [u16; 9] = [1, 2, 3, 13, 4, 5, 6, 7, 9];
    let mut rng = Rng(0xC0C0_4242_1234_5678);

    for (k, &fid) in fids.iter().enumerate() {
        let first_op = m.n_ops;
        let mut fb = FuncBuilder::new(&mut m, fid, 0);
        // 6 scalar u64/u32 slots + a 64-byte scratch array for indexed load/store!
        let mut slots = [0u32; 6];
        let mut tags = [0u16; 6]; // current cache tag per slot (0 = memory)
        for i in 0..6 {
            slots[i] = fb.slot_bytes(8, 8);
            let t = if rng.pick(4) != 0 { TAGS[i] } else { 0 };
            let ro = if t != 0 && rng.pick(2) == 0 { FLAG_REG_ONLY_D } else { 0 };
            let init_v = match rng.pick(4) {
                0 => 0u64,
                1 => rng.next() & 0xFFFF,
                2 => (rng.next() as i32 as i64) as u64,
                _ => rng.next(),
            };
            push_op(
                &mut fb,
                OP_CONST,
                TY_I64,
                pack_reg_flags(0, 0, 0, t) | ro,
                slots[i],
                init_v as u32,
                (init_v >> 32) as u32,
            );
            tags[i] = t;
        }
        let arr = fb.slot_bytes(64, 16);
        let arr_p = fb.slot_bytes(8, 8);
        let ptr_tag = TAGS[6]; // r13!
        push_op(&mut fb, OP_FRAMEADDR, TY_PTR, pack_reg_flags(0, 0, 0, ptr_tag), arr_p, arr, 0);
        // Zero-init 8 u64 elements of `arr` via direct `OP_STORE`
        let zero_s = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_CONST, TY_I64, pack_ro(0, 0, 0, TAGS[7]), zero_s, 0, 0);
        for off in (0..64u32).step_by(8) {
            push_op(&mut fb, OP_STORE, TY_I64, pack_reg_flags(0, TAGS[7], ptr_tag, 0), arr_p, zero_s, off);
        }

        // Emit 22..36 random ops across 2–3 basic blocks (straight-line + conditional diamond)!
        let n_ops = 22 + rng.pick(15);
        let mid = n_ops / 2;
        let b_then = fb.m.new_block();
        let b_join = fb.m.new_block();

        for step in 0..n_ops {
            if step == mid {
                // Random conditional branch (`OP_JMP_* sub=0|1` or `OP_JMPZ/JMPNZ`) over cached/uncached operands!
                let a = rng.pick(6);
                let b = rng.pick(6);
                let use_imm = rng.pick(2) == 0;
                let jops = [OP_JMP_EQ, OP_JMP_NE, OP_JMP_ULT, OP_JMP_ULE, OP_JMP_SLT, OP_JMP_SLE];
                let jop = jops[rng.pick(jops.len())];
                if use_imm {
                    let imm = (rng.next() & 0x3FF) as u32;
                    push_op(&mut fb, jop, TY_I64, pack_reg_flags(1, tags[a], 0, 0), b_then.0, slots[a], imm);
                } else {
                    push_op(&mut fb, jop, TY_I64, pack_reg_flags(0, tags[a], tags[b], 0), b_then.0, slots[a], slots[b]);
                }
                // False path: modify slot 0 (keeping cache consistent with stack by writing without reg_only!)
                let fl = pack_reg_flags(0, tags[0], 0, tags[0]);
                push_op(&mut fb, OP_ADDI, TY_I64, fl, slots[0], slots[0], 13);
                push_op(&mut fb, OP_BR, TY_I8, 0, 0, b_join.0, 0);
                fb.m.place_block(b_then);
                push_op(&mut fb, OP_XORI, TY_I64, fl, slots[0], slots[0], 0x5A);
                fb.m.place_block(b_join);
                continue;
            }

            let d = rng.pick(6);
            let a = rng.pick(6);
            let b = rng.pick(6);
            // Keep slot `d`'s tag consistent across block joins (preserve `tags[d]`!).
            let td = tags[d];
            let ta = tags[a];
            let tb = tags[b];
            let ro = if td != 0 && rng.pick(3) != 0 { FLAG_REG_ONLY_D } else { 0 };
            let kind = rng.pick(16);
            match kind {
                0..=4 => {
                    let ops = [OP_ADD, OP_SUB, OP_MUL, OP_AND, OP_OR, OP_XOR];
                    let c = ops[rng.pick(ops.len())];
                    push_op(&mut fb, c, TY_I64, pack_reg_flags(0, ta, tb, td) | ro, slots[d], slots[a], slots[b]);
                }
                5 => {
                    let ops = [OP_SHL, OP_LSHR, OP_ASHR];
                    let c = ops[rng.pick(ops.len())];
                    push_op(&mut fb, c, TY_I64, pack_reg_flags(0, ta, tb, td) | ro, slots[d], slots[a], slots[b]);
                }
                6 => {
                    let ops = [OP_ADDI, OP_SUBI, OP_ANDI, OP_ORI, OP_XORI];
                    let c = ops[rng.pick(ops.len())];
                    let imm = (rng.next() & 0xFFF) as u32;
                    push_op(&mut fb, c, TY_I64, pack_reg_flags(0, ta, 0, td) | ro, slots[d], slots[a], imm);
                }
                7 => {
                    let ops = [OP_SHLI, OP_LSHRI, OP_ASHRI];
                    let c = ops[rng.pick(ops.len())];
                    let imm = (rng.next() & 63) as u32;
                    push_op(&mut fb, c, TY_I64, pack_reg_flags(0, ta, 0, td) | ro, slots[d], slots[a], imm);
                }
                8 => {
                    let c = if rng.pick(2) == 0 { OP_NEG } else { OP_NOT };
                    push_op(&mut fb, c, TY_I64, pack_reg_flags(0, ta, 0, td) | ro, slots[d], slots[a], 0);
                }
                9 => {
                    // Narrow trunc + sext/zext roundtrip into `slots[d]`
                    let mid_ty = [TY_I8, TY_I16, TY_I32][rng.pick(3)];
                    let tmp = fb.slot_bytes(4, 4);
                    let tt = TAGS[8]; // r15
                    let ext = if rng.pick(2) == 0 { OP_ZEXT } else { OP_SEXT };
                    // ARM64 `OP_SEXT` stencil reads `[sp, #a]` via `ldrsb/ldrsh/ldrsw` when `fd == 0` (direct-reg
                    // only fires when `fd != 0`), so mirror `peephole`'s exact `FLAG_REG_ONLY_D` legality rule.
                    let trunc_ro = if ext == OP_ZEXT || (td != 0 && ro != 0) { FLAG_REG_ONLY_D } else { 0 };
                    push_op(&mut fb, OP_TRUNC, mid_ty, pack_reg_flags(0, ta, 0, tt) | trunc_ro, tmp, slots[a], 0);
                    push_op(&mut fb, ext, TY_I64, pack_reg_flags(mid_ty as u16, tt, 0, td) | ro, slots[d], tmp, 0);
                }
                10 => {
                    // `OP_ICMP_*` (sub=0 or sub=1) -> zext to i64
                    let cmp_ops = [OP_ICMP_EQ, OP_ICMP_NE, OP_ICMP_ULT, OP_ICMP_ULE, OP_ICMP_SLT, OP_ICMP_SLE];
                    let c = cmp_ops[rng.pick(cmp_ops.len())];
                    let tmp = fb.slot_bytes(1, 1);
                    let tt = TAGS[8];
                    if rng.pick(2) == 0 {
                        let imm = (rng.next() & 0x3FF) as u32;
                        push_op(&mut fb, c, TY_I64, pack_ro(1, ta, 0, tt), tmp, slots[a], imm);
                    } else {
                        push_op(&mut fb, c, TY_I64, pack_ro(0, ta, tb, tt), tmp, slots[a], slots[b]);
                    }
                    push_op(&mut fb, OP_ZEXT, TY_I64, pack_reg_flags(TY_I8 as u16, tt, 0, td) | ro, slots[d], tmp, 0);
                }
                11 => {
                    // `OP_STORE_IDX` + `OP_LOAD_IDX` on `arr` (index 0..7)
                    let idx_val = (rng.next() & 7) as u32;
                    let idx_slot = fb.slot_bytes(8, 8);
                    let itag = TAGS[7]; // r14
                    push_op(&mut fb, OP_CONST, TY_I64, pack_reg_flags(0, 0, 0, itag), idx_slot, idx_val, 0);
                    push_op(&mut fb, OP_STORE_IDX, TY_I64, pack_reg_flags(3, ta, ptr_tag, itag), arr_p, slots[a], idx_slot);
                    let idx2 = (rng.next() & 7) as u32;
                    push_op(&mut fb, OP_CONST, TY_I64, pack_reg_flags(0, 0, 0, itag), idx_slot, idx2, 0);
                    push_op(&mut fb, OP_LOAD_IDX, TY_I64, pack_reg_flags(3, ptr_tag, itag, td) | ro, slots[d], arr_p, idx_slot);
                }
                12 => {
                    // `OP_ADDOVF_U/S` or `OP_SUBOVF_U/S` (`sub=2|3`) + `OP_BR_OVF`
                    let ov_ops = [(OP_ADDOVF_U, 0u16), (OP_SUBOVF_U, 1), (OP_ADDOVF_S, 2), (OP_SUBOVF_S, 2)];
                    let (op_c, br_sub) = ov_ops[rng.pick(ov_ops.len())];
                    let b_ov = fb.m.new_block();
                    let b_done = fb.m.new_block();
                    if rng.pick(2) == 0 {
                        let imm = (rng.next() & 0x3FF) as u32;
                        push_op(&mut fb, op_c, TY_I64, pack_reg_flags(3, ta, 0, td), slots[d], slots[a], imm);
                    } else {
                        push_op(&mut fb, op_c, TY_I64, pack_reg_flags(2, ta, tb, td), slots[d], slots[a], slots[b]);
                    }
                    push_op(&mut fb, OP_BR_OVF, TY_I8, br_sub, 0, 0, b_ov.0);
                    push_op(&mut fb, OP_BR, TY_I8, 0, 0, b_done.0, 0);
                    fb.m.place_block(b_ov);
                    push_op(&mut fb, OP_XORI, TY_I64, pack_reg_flags(0, td, 0, td), slots[d], slots[d], 0x777);
                    fb.m.place_block(b_done);
                }
                13 => {
                    // Safe 32-bit unsigned div/rem (`divisor = (val & 0xFF) | 1`, guaranteed non-zero!)
                    let d32 = fb.slot_bytes(4, 4);
                    let a32 = fb.slot_bytes(4, 4);
                    let b32 = fb.slot_bytes(4, 4);
                    push_op(&mut fb, OP_TRUNC, TY_I32, pack_reg_flags(0, ta, 0, 0), a32, slots[a], 0);
                    push_op(&mut fb, OP_TRUNC, TY_I32, pack_reg_flags(0, tb, 0, 0), b32, slots[b], 0);
                    push_op(&mut fb, OP_ANDI, TY_I32, 0, b32, b32, 0xFF);
                    push_op(&mut fb, OP_ORI, TY_I32, 0, b32, b32, 1);
                    let dc = if rng.pick(2) == 0 { OP_UDIV } else { OP_UREM };
                    push_op(&mut fb, dc, TY_I32, 0, d32, a32, b32);
                    push_op(&mut fb, OP_ZEXT, TY_I64, pack_reg_flags(TY_I32 as u16, 0, 0, td) | ro, slots[d], d32, 0);
                }
                14 => {
                    // `OP_COPY` (including `d == a` 0-byte copy!)
                    push_op(&mut fb, OP_COPY, TY_I64, pack_reg_flags(0, ta, 0, td) | ro, slots[d], slots[a], 0);
                }
                _ => {
                    // `OP_FADD`/`OP_FMUL` on bounded i32 -> f64 -> i64
                    let fa = fb.slot_bytes(8, 8);
                    let fb_ = fb.slot_bytes(8, 8);
                    let fr = fb.slot_bytes(8, 8);
                    let a32 = fb.slot_bytes(8, 8);
                    let b32 = fb.slot_bytes(8, 8);
                    push_op(&mut fb, OP_ANDI, TY_I64, pack_reg_flags(0, ta, 0, 0), a32, slots[a], 0x3FF);
                    push_op(&mut fb, OP_ANDI, TY_I64, pack_reg_flags(0, tb, 0, 0), b32, slots[b], 0x3FF);
                    push_op(&mut fb, OP_SITOFP, TY_F64, TY_I32 as u16, fa, a32, 0);
                    push_op(&mut fb, OP_SITOFP, TY_F64, TY_I32 as u16, fb_, b32, 0);
                    let fc = if rng.pick(2) == 0 { OP_FADD } else { OP_FMUL };
                    push_op(&mut fb, fc, TY_F64, 0, fr, fa, fb_);
                    push_op(&mut fb, OP_FPTOSI, TY_I64, pack_reg_flags(1, 0, 0, td) | ro, slots[d], fr, 0);
                }
            }
        }

        // Fold all 6 slots into one 64-bit checksum and return via `OP_RETI` (restoring 5 callee-saved regs)!
        let mut acc_s = slots[0];
        let mut acc_t = tags[0];
        for i in 1..6 {
            let nxt = fb.slot_bytes(8, 8);
            let nt = TAGS[7];
            push_op(&mut fb, OP_ADD, TY_I64, pack_reg_flags(0, acc_t, tags[i], nt), nxt, acc_s, slots[i]);
            push_op(&mut fb, OP_XORI, TY_I64, pack_reg_flags(0, nt, 0, nt), nxt, nxt, (k as u32) * 31 + i as u32);
            acc_s = nxt;
            acc_t = nt;
        }
        push_op(&mut fb, OP_RETI, TY_I64, pack_reg_flags(4, acc_t, 0, 0), 0, acc_s, 0);
        fb.finish();
        // Save all 5 callee-saved regs (`rbx, r12, r13, r14, r15` on x86_64; `x19..x24` on ARM64) + 64B save area!
        m.ops.as_mut_slice()[first_op].ty = TY_PTR;
        m.ops.as_mut_slice()[first_op].flags = 4;
        m.ops.as_mut_slice()[first_op].a += 64;
    }

    // `main`: call all 120 `fuzz_k` functions, store their 64-bit results into `out_buf[0..960]`, `write(1, out_buf, 960)`.
    {
        let mut fb = FuncBuilder::new(&mut m, f_main, 0);
        let out_buf = fb.slot_bytes((N_PROGS * 8) as u32, 16);
        let buf_p = fb.slot_bytes(8, 8);
        push_op(&mut fb, OP_FRAMEADDR, TY_PTR, 0, buf_p, out_buf, 0);
        for (k, &fid) in fids.iter().enumerate() {
            push_op(&mut fb, OP_CALL, TY_I64, 0, 0, fid.0, 0);
            let r = fb.slot_bytes(8, 8);
            push_op(&mut fb, OP_RETVAL, TY_I64, 0, r, 0, 0);
            push_op(&mut fb, OP_STORE, TY_I64, 0, buf_p, r, (k * 8) as u32);
        }
        let fd1 = c64(&mut fb, 1);
        let len = c64(&mut fb, (N_PROGS * 8) as u64);
        push_op(&mut fb, OP_ARG, TY_I64, 0, 0, fd1, 0);
        push_op(&mut fb, OP_ARG, TY_PTR, 1, 0, buf_p, 0);
        push_op(&mut fb, OP_ARG, TY_I64, 2, 0, len, 0);
        push_op(&mut fb, OP_CALLEXT, TY_I64, 0, 0, imp_write.0, 0);
        let z = c32(&mut fb, 0);
        ret_int(&mut fb, TY_I32, z);
        fb.finish();
    }

    // 1. Native ARM64 execution -> 120 exact 64-bit reference values!
    let arm_vals = run_arm64_native_u64s(&m, N_PROGS, "randir_120");

    // 2. x86_64 GPU == CPU BIT-FOR-BIT on both Linux ELF64 and Darwin Mach-O!
    let cfg = ElfConfig { dead_strip: false, ..ElfConfig::X86_64_LINUX_GNU };
    m.imports[imp_write.0 as usize] = "write".into();
    let (cpu_elf, tm_elf) = compile_bytes(&mut m, cfg).expect("randir x86 CPU ELF");
    let (gpu_elf, _) = compile_bytes_gpu(&mut m, cfg, Some(&mut ctx)).expect("randir x86 GPU ELF");
    assert_eq!(gpu_elf, cpu_elf, "GPU != CPU on 120-program randir ELF!");
    m.imports[imp_write.0 as usize] = "_write".into();

    let (cpu_macho, _) = compile_macho_bytes(&m, "randir120", false, false, None).expect("randir x86 CPU Mach-O");
    let (gpu_macho, _) =
        compile_macho_bytes(&m, "randir120", false, false, Some(&mut ctx)).expect("randir x86 GPU Mach-O");
    assert_eq!(gpu_macho, cpu_macho, "GPU != CPU on 120-program randir Mach-O!");

    // 3. Disassemble ALL 120 functions with `llvm-objdump` -> 0 `<unknown>` / `(bad)`!
    assert_objdump_clean(&gpu_elf, "randir_120");

    // 4. Execute ALL 120 functions on `x86_exec` and assert 64-bit exact parity with native ARM64!
    let (mut cpu, _) = X86Cpu::from_elf(&gpu_elf);
    for k in 0..N_PROGS {
        let va = elf_sym_addr(&gpu_elf, &format!("fuzz_{k}"));
        let (got, _) = cpu.run_fn(va);
        assert_eq!(
            got, arm_vals[k],
            "randir fuzz_{k} mismatch: x86_exec={got:#018x} != arm64_native={:#018x}",
            arm_vals[k]
        );
    }
    eprintln!(
        "ALL {N_PROGS}/{N_PROGS} random register-cached multi-block IR programs PASSED: GPU==CPU bit-exact AND x86_exec == native ARM64 64-bit exact ({} B x86_64 .text)!",
        tm_elf.text_bytes
    );
}

#[test]
fn x86_exec_linked_c_static_archive_live() {
    let dir = std::env::temp_dir().join(format!("concorde_x86_ar_live_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Real 2-member C archive with `.rodata`, `.data`, `.bss`, function pointer table, and callback into Concorde!
    let c1 = dir.join("outer.c");
    std::fs::write(
        &c1,
        r#"
extern long c_inner(long x);
extern long concorde_cb(long x);
static const long RO[4] = { 11, 22, 33, 44 };
static long DATA_V = 100;
static long BSS_V;
typedef long (*fn_t)(long);
static fn_t TBL[1] = { c_inner };
long c_outer(long a, long idx) {
    long r = TBL[0](a) + RO[idx & 3] + DATA_V + BSS_V + concorde_cb(a);
    DATA_V += 5;
    BSS_V += 7;
    return r;
}
"#,
    )
    .unwrap();
    let c2 = dir.join("inner.c");
    std::fs::write(&c2, "long c_inner(long x) { return x * 4 + 3; }\n").unwrap();
    let o1 = dir.join("outer.o");
    let o2 = dir.join("inner.o");
    for (src, obj) in [(&c1, &o1), (&c2, &o2)] {
        let out = Command::new("/usr/bin/clang")
            .args(["-target", "x86_64-unknown-linux-gnu", "-O2", "-fPIC", "-fno-asynchronous-unwind-tables", "-c"])
            .arg(src)
            .arg("-o")
            .arg(obj)
            .output()
            .expect("clang cross x86_64");
        assert!(out.status.success(), "clang failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    let llvm_ar = llvm_tool("llvm-ar");
    let ar = dir.join("libcx86.a");
    let out = Command::new(&llvm_ar).args(["rcs"]).arg(&ar).args([&o1, &o2]).output().expect("llvm-ar");
    assert!(out.status.success(), "llvm-ar failed: {}", String::from_utf8_lossy(&out.stderr));

    let mut ctx = MetalContext::empty().expect("MetalContext");
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 8, blocks: 16 }).unwrap();
    let imp_outer = m.import("c_outer");
    let f_cb = m.declare_func();
    let f_main = m.declare_func();
    set_name(&mut m, f_cb, "concorde_cb");
    set_name(&mut m, f_main, "main");
    // `concorde_cb(x) = x + 1000`
    {
        let mut fb = FuncBuilder::new(&mut m, f_cb, 0);
        let p = fb.param(TY_I64, 0);
        let k = c64(&mut fb, 1000);
        let r = fb.bin_new(OP_ADD, TY_I64, p, k);
        ret_int(&mut fb, TY_I64, r);
        fb.finish();
    }
    // `main() = c_outer(10, 2) + c_outer(10, 1)`
    // Call 1: c_inner(10)=43 + RO[2]=33 + DATA_V=100 + BSS_V=0 + cb(10)=1010 = 1186 (DATA_V->105, BSS_V->7)
    // Call 2: c_inner(10)=43 + RO[1]=22 + DATA_V=105 + BSS_V=7 + cb(10)=1010 = 1187
    // Total = 2373!
    {
        let mut fb = FuncBuilder::new(&mut m, f_main, 0);
        let a = c64(&mut fb, 10);
        let i2 = c64(&mut fb, 2);
        let i1 = c64(&mut fb, 1);
        let r1 = fb.call_ext(imp_outer, &[(TY_I64, a), (TY_I64, i2)], Some(TY_I64)).unwrap();
        let r2 = fb.call_ext(imp_outer, &[(TY_I64, a), (TY_I64, i1)], Some(TY_I64)).unwrap();
        let sum = fb.bin_new(OP_ADD, TY_I64, r1, r2);
        ret_int(&mut fb, TY_I64, sum);
        fb.finish();
    }
    m.entry_func = f_main.0;
    m.add_export("concorde_cb", f_cb);
    m.link_files.push(ar);

    let cfg = ElfConfig { static_pie: true, ..ElfConfig::X86_64_LINUX_MUSL };
    let (cpu_elf, _) = compile_bytes(&mut m, cfg).expect("x86 static-PIE CPU");
    let (gpu_elf, _) = compile_bytes_gpu(&mut m, cfg, Some(&mut ctx)).expect("x86 static-PIE GPU");
    assert_eq!(gpu_elf, cpu_elf, "static-PIE x86 ELF with linked .a: GPU != CPU!");

    let (mut cpu, entry_va) = X86Cpu::from_elf(&gpu_elf);
    let (got, _) = cpu.run_fn(entry_va);
    assert_eq!(got, 2373, "linked x86_64 C .a live execution mismatch: got {got}, expected 2373");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn x86_large_frame_prologue_preserves_all_sysv_args() {
    let mut ctx = MetalContext::empty().expect("MetalContext");
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 512, funcs: 4, blocks: 8 }).unwrap();
    let f_big = m.declare_func();
    let f_main = m.declare_func();
    set_name(&mut m, f_big, "big_frame_callee");
    set_name(&mut m, f_main, "main");

    // Callee with a 32 KiB frame (`OP_PROLOGUE sub=1` inline stack-probe loop) taking 6 SysV GPR args
    // (`rdi, rsi, rdx, rcx, r8, r9`) + 128-bit stack arg: must NOT clobber `rcx` or `rdx`!
    {
        let mut fb = FuncBuilder::new(&mut m, f_big, 0);
        let p0 = fb.param(TY_I64, 0);
        let p1 = fb.param(TY_I64, 1);
        let p2 = fb.param(TY_I64, 2);
        let p3 = fb.param(TY_I64, 3); // `%rcx`!
        let p4 = fb.param(TY_I64, 4);
        let p5 = fb.param(TY_I64, 5);
        let p6 = fb.slot(TY_I128);
        fb.op(OP_PARAMSTK, TY_I128, 0, p6, 16, 0);
        let s1 = fb.bin_new(OP_ADD, TY_I64, p0, p1);
        let s2 = fb.bin_new(OP_ADD, TY_I64, s1, p2);
        let s3 = fb.bin_new(OP_ADD, TY_I64, s2, p3);
        let s4 = fb.bin_new(OP_ADD, TY_I64, s3, p4);
        let s5 = fb.bin_new(OP_ADD, TY_I64, s4, p5);
        let lo = fb.slot(TY_I64);
        fb.op(OP_TRUNC, TY_I64, 0, lo, p6, 0);
        let s6 = fb.bin_new(OP_ADD, TY_I64, s5, lo);
        // Reserve 32 KiB of frame at the top so `finish()` selects `OP_PROLOGUE sub=1` (`PROBE_MIN = 16 KiB`).
        let _big_obj = fb.slot_bytes(32768, 16);
        ret_int(&mut fb, TY_I64, s6);
        fb.finish();
    }
    // Caller emits `OP_ARG` 0..6 AND `OP_ARGSTK TY_I128` AFTER `OP_ARG` 0..6 to verify neither clobbers `rdx`/`rcx`.
    {
        let mut fb = FuncBuilder::new(&mut m, f_main, 2);
        let a0 = c64(&mut fb, 1);
        let a1 = c64(&mut fb, 20);
        let a2 = c64(&mut fb, 300);
        let a3 = c64(&mut fb, 4000);
        let a4 = c64(&mut fb, 50000);
        let a5 = c64(&mut fb, 600000);
        let lo = c64(&mut fb, 7_000_000);
        let a6 = fb.slot(TY_I128);
        fb.op(OP_ZEXT, TY_I128, TY_I64 as u16, a6, lo, 0);
        for (k, a) in [a0, a1, a2, a3, a4, a5].into_iter().enumerate() {
            fb.op(OP_ARG, TY_I64, k as u16, 0, a, 0);
        }
        fb.op(OP_ARGSTK, TY_I128, 0, 0, a6, 0);
        fb.op(OP_CALL, TY_I64, 0, 0, f_big.0, 0);
        let res = fb.slot(TY_I64);
        fb.op(OP_RETVAL, TY_I64, 0, res, 0, 0);
        ret_int(&mut fb, TY_I64, res);
        fb.finish();
    }
    m.entry_func = f_main.0;

    let cfg = ElfConfig { static_pie: true, ..ElfConfig::X86_64_LINUX_MUSL };
    let (cpu_elf, _) = compile_bytes(&mut m, cfg).expect("x86 large-frame CPU");
    let (gpu_elf, _) = compile_bytes_gpu(&mut m, cfg, Some(&mut ctx)).expect("x86 large-frame GPU");
    assert_eq!(gpu_elf, cpu_elf, "large-frame x86 ELF: GPU != CPU!");

    let (mut cpu, entry_va) = X86Cpu::from_elf(&gpu_elf);
    let (got, _) = cpu.run_fn(entry_va);
    assert_eq!(got, 7_654_321, "large-frame prologue or I128 argstk clobbered SysV arg: got {got}");
}

#[test]
fn x86_exec_saturating_fptosi_and_fptoui() {
    let mut ctx = MetalContext::empty().expect("MetalContext");
    let cases_f64: &[f64] = &[
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
        -0.0,
        -1.5,
        42.9,
        200.0,
        -200.0,
        70_000.0,
        -70_000.0,
        3_000_000_000.0,
        -3_000_000_000.0,
        9_223_372_036_854_775_808.0,   // 2^63
        18_446_744_073_709_549_568.0,  // 2^64 - 2048 (largest exact f64 < 2^64)
        18_446_744_073_709_551_616.0,  // 2^64
        -9_223_372_036_854_775_808.0,  // -2^63
        -1e20,
    ];
    let cases_f32: &[f32] = &[
        f32::NAN,
        f32::NEG_INFINITY,
        f32::INFINITY,
        -0.0,
        -1.5,
        42.9,
        200.0,
        -200.0,
        70_000.0,
        -70_000.0,
        3_000_000_000.0,
        -3_000_000_000.0,
        9_223_372_036_854_775_808.0,   // 2^63
        18_446_742_974_197_923_840.0,  // largest f32 < 2^64
        18_446_744_073_709_551_616.0,  // 2^64
        -9_223_372_036_854_775_808.0,  // -2^63
        -1e20,
    ];

    let mut m = ModuleBuf::new(&ctx, Caps { ops: 8192, funcs: 4, blocks: 1024 }).unwrap();
    let f = m.declare_func();
    set_name(&mut m, f, "main");
    m.entry_func = f.0;
    {
        let mut fb = FuncBuilder::new(&mut m, f, 0);
        let (sf64, sf32, s_got, s_got64, s_exp, s_ok, s_fail) = (
            fb.slot(TY_F64),
            fb.slot(TY_F32),
            fb.slot(TY_I64),
            fb.slot(TY_I64),
            fb.slot(TY_I64),
            fb.slot(TY_I8),
            fb.slot(TY_I64),
        );
        let mut idx = 1u64;
        let mut check_case = |fb: &mut FuncBuilder<'_>, code: u8, ty: u8, fsub: u16, fslot: u32, expect: u64| {
            push_op(fb, code, ty, fsub, s_got, fslot, 0);
            let got64 = if ty == TY_I64 {
                s_got
            } else {
                push_op(fb, OP_ZEXT, TY_I64, ty as u16, s_got64, s_got, 0);
                s_got64
            };
            push_op(fb, OP_CONST, TY_I64, 0, s_exp, expect as u32, (expect >> 32) as u32);
            push_op(fb, OP_ICMP_EQ, TY_I64, 0, s_ok, got64, s_exp);
            let next = fb.m.new_block();
            push_op(fb, OP_JMPNZ, TY_I8, 0, 0, s_ok, next.0);
            push_op(fb, OP_CONST, TY_I64, 0, s_fail, idx as u32, (idx >> 32) as u32);
            ret_int(fb, TY_I64, s_fail);
            fb.m.place_block(next);
            idx += 1;
        };
        for &v in cases_f64 {
            let bits = v.to_bits();
            push_op(&mut fb, OP_CONST, TY_F64, 0, sf64, bits as u32, (bits >> 32) as u32);
            check_case(&mut fb, OP_FPTOSI, TY_I8, 1, sf64, (v as i8) as u8 as u64);
            check_case(&mut fb, OP_FPTOSI, TY_I16, 1, sf64, (v as i16) as u16 as u64);
            check_case(&mut fb, OP_FPTOSI, TY_I32, 1, sf64, (v as i32) as u32 as u64);
            check_case(&mut fb, OP_FPTOSI, TY_I64, 1, sf64, (v as i64) as u64);
            check_case(&mut fb, OP_FPTOUI, TY_I8, 1, sf64, (v as u8) as u64);
            check_case(&mut fb, OP_FPTOUI, TY_I16, 1, sf64, (v as u16) as u64);
            check_case(&mut fb, OP_FPTOUI, TY_I32, 1, sf64, (v as u32) as u64);
            check_case(&mut fb, OP_FPTOUI, TY_I64, 1, sf64, v as u64);
        }
        for &v in cases_f32 {
            push_op(&mut fb, OP_CONST, TY_F32, 0, sf32, v.to_bits(), 0);
            check_case(&mut fb, OP_FPTOSI, TY_I8, 0, sf32, (v as i8) as u8 as u64);
            check_case(&mut fb, OP_FPTOSI, TY_I16, 0, sf32, (v as i16) as u16 as u64);
            check_case(&mut fb, OP_FPTOSI, TY_I32, 0, sf32, (v as i32) as u32 as u64);
            check_case(&mut fb, OP_FPTOSI, TY_I64, 0, sf32, (v as i64) as u64);
            check_case(&mut fb, OP_FPTOUI, TY_I8, 0, sf32, (v as u8) as u64);
            check_case(&mut fb, OP_FPTOUI, TY_I16, 0, sf32, (v as u16) as u64);
            check_case(&mut fb, OP_FPTOUI, TY_I32, 0, sf32, (v as u32) as u64);
            check_case(&mut fb, OP_FPTOUI, TY_I64, 0, sf32, v as u64);
        }
        let zero = c64(&mut fb, 0);
        ret_int(&mut fb, TY_I64, zero);
        fb.finish();
    }

    let cfg = ElfConfig { dead_strip: false, ..ElfConfig::X86_64_LINUX_GNU };
    let (cpu_elf, _) = compile_bytes(&mut m, cfg).expect("x86 fp sat CPU");
    let (gpu_elf, _) = compile_bytes_gpu(&mut m, cfg, Some(&mut ctx)).expect("x86 fp sat GPU");
    assert_eq!(gpu_elf, cpu_elf, "x86 saturating fp->int: GPU != CPU!");

    let (mut cpu, entry_va) = X86Cpu::from_elf(&gpu_elf);
    let (got, _) = cpu.run_fn(entry_va);
    assert_eq!(got, 0, "x86 saturating OP_FPTOSI/OP_FPTOUI failed at case #{got}");
}

#[test]
fn x86_exec_i128_atomics_and_mulovf_aliasing() {
    let mut ctx = MetalContext::empty().expect("MetalContext");
    let mut m = ModuleBuf::new(&ctx, Caps { ops: 4096, funcs: 4, blocks: 128 }).unwrap();
    let f = m.declare_func();
    set_name(&mut m, f, "main");
    m.entry_func = f.0;
    {
        let mut fb = FuncBuilder::new(&mut m, f, 0);
        let cell = fb.slot_bytes(16, 16);
        let p_cell = fb.slot(TY_PTR);
        fb.frame_addr(p_cell, cell);
        let s_op = fb.slot_bytes(16, 16);
        let s_old = fb.slot_bytes(16, 16);
        let s_cur = fb.slot_bytes(16, 16);
        let s_exp = fb.slot_bytes(16, 16);
        let s_ok = fb.slot(TY_I8);
        let s_fail = fb.slot(TY_I64);
        let mut idx = 1u64;

        let store128 = |fb: &mut FuncBuilder<'_>, slot: u32, v: u128| {
            let lo = v as u64;
            let hi = (v >> 64) as u64;
            push_op(fb, OP_CONST, TY_I64, 0, slot, lo as u32, (lo >> 32) as u32);
            push_op(fb, OP_CONST, TY_I64, 0, slot + 8, hi as u32, (hi >> 32) as u32);
        };
        let assert128 = |fb: &mut FuncBuilder<'_>, got_slot: u32, exp: u128, idx: &mut u64| {
            let lo = exp as u64;
            let hi = (exp >> 64) as u64;
            push_op(fb, OP_CONST, TY_I64, 0, s_exp, lo as u32, (lo >> 32) as u32);
            push_op(fb, OP_CONST, TY_I64, 0, s_exp + 8, hi as u32, (hi >> 32) as u32);
            push_op(fb, OP_ICMP_EQ, TY_I128, 0, s_ok, got_slot, s_exp);
            let next = fb.m.new_block();
            push_op(fb, OP_JMPNZ, TY_I8, 0, 0, s_ok, next.0);
            push_op(fb, OP_CONST, TY_I64, 0, s_fail, *idx as u32, (*idx >> 32) as u32);
            ret_int(fb, TY_I64, s_fail);
            fb.m.place_block(next);
            *idx += 1;
        };

        // 1. All 10 `TY_I128` atomic fetch ops: verify BOTH returned old value AND stored new value!
        let mut cur: u128 = 0x0000_0001_FFFF_FFFF_FFFF_FFFF_FFFF_FFFE;
        store128(&mut fb, cell, cur);
        let ops: &[(u8, u128, u128)] = &[
            (OP_FETCH_ADD, 5, cur.wrapping_add(5)),
            (OP_FETCH_SUB, 10, cur.wrapping_add(5).wrapping_sub(10)),
            (OP_FETCH_AND, 0xFFFF_0000_FFFF_0000_FFFF_0000_FFFF_0000, 0),
            (OP_FETCH_OR, 0x0000_0000_0000_0001_0000_0000_0000_0003, 0),
            (OP_FETCH_XOR, 0x8000_0000_0000_0000_0000_0000_0000_0001, 0),
            (OP_FETCH_NAND, 0x0000_FFFF_0000_FFFF_0000_FFFF_0000_FFFF, 0),
            (OP_FETCH_SMAX, (-5i128) as u128, 0),
            (OP_FETCH_SMIN, (-100i128) as u128, 0),
            (OP_FETCH_UMAX, u128::MAX - 7, 0),
            (OP_FETCH_UMIN, 42, 0),
        ];
        for &(code, arg, _) in ops {
            let next_v = match code {
                OP_FETCH_ADD => cur.wrapping_add(arg),
                OP_FETCH_SUB => cur.wrapping_sub(arg),
                OP_FETCH_AND => cur & arg,
                OP_FETCH_OR => cur | arg,
                OP_FETCH_XOR => cur ^ arg,
                OP_FETCH_NAND => !(cur & arg),
                OP_FETCH_SMAX => (cur as i128).max(arg as i128) as u128,
                OP_FETCH_SMIN => (cur as i128).min(arg as i128) as u128,
                OP_FETCH_UMAX => cur.max(arg),
                OP_FETCH_UMIN => cur.min(arg),
                _ => unreachable!(),
            };
            store128(&mut fb, s_op, arg);
            push_op(&mut fb, code, TY_I128, ORD_ACQREL as u16, s_old, p_cell, s_op);
            assert128(&mut fb, s_old, cur, &mut idx);
            push_op(&mut fb, OP_ATOMIC_LOAD, TY_I128, ORD_ACQREL as u16, s_cur, p_cell, 0);
            assert128(&mut fb, s_cur, next_v, &mut idx);
            cur = next_v;
        }

        // 2. `OP_MULOVF_U(TY_I128)` & `OP_MULOVF_S(TY_I128)` with IN-PLACE ALIASING (`d == a` AND `d == b`)!
        let ali_a = fb.slot_bytes(24, 16);
        let ali_b = fb.slot_bytes(24, 16);
        let check_ovf = |fb: &mut FuncBuilder<'_>, slot: u32, exp_flag: u8, idx: &mut u64| {
            push_op(fb, OP_CONST, TY_I8, 0, s_exp, exp_flag as u32, 0);
            push_op(fb, OP_ICMP_EQ, TY_I8, 0, s_ok, slot + 16, s_exp);
            let next = fb.m.new_block();
            push_op(fb, OP_JMPNZ, TY_I8, 0, 0, s_ok, next.0);
            push_op(fb, OP_CONST, TY_I64, 0, s_fail, *idx as u32, (*idx >> 32) as u32);
            ret_int(fb, TY_I64, s_fail);
            fb.m.place_block(next);
            *idx += 1;
        };
        // Unsigned aliasing `d == a` (non-ovf & ovf) and `d == b` (ovf):
        for (a_v, b_v, alias_b) in [
            ((1u128 << 70) + 3, 5u128, false),
            ((1u128 << 80) + 7, (1u128 << 60) + 9, false),
            ((1u128 << 64) + 11, (1u128 << 64) + 13, true),
        ] {
            let (exp_val, exp_ovf) = a_v.overflowing_mul(b_v);
            store128(&mut fb, ali_a, a_v);
            store128(&mut fb, ali_b, b_v);
            let dst = if alias_b { ali_b } else { ali_a };
            push_op(&mut fb, OP_MULOVF_U, TY_I128, 0, dst, ali_a, ali_b);
            assert128(&mut fb, dst, exp_val, &mut idx);
            check_ovf(&mut fb, dst, u8::from(exp_ovf), &mut idx);
        }
        // Signed aliasing `d == a` & `d == b` (negative * positive, overflow, non-overflow):
        for (a_v, b_v, alias_b) in [
            (-((1i128 << 70) + 3), 5i128, false),
            (-((1i128 << 80) + 7), (1i128 << 60) + 9, false),
            (i128::MIN, -1i128, true),
            (-((1i128 << 62) + 1), -((1i128 << 62) + 1), true),
        ] {
            let (exp_val, exp_ovf) = a_v.overflowing_mul(b_v);
            store128(&mut fb, ali_a, a_v as u128);
            store128(&mut fb, ali_b, b_v as u128);
            let dst = if alias_b { ali_b } else { ali_a };
            push_op(&mut fb, OP_MULOVF_S, TY_I128, 0, dst, ali_a, ali_b);
            assert128(&mut fb, dst, exp_val as u128, &mut idx);
            check_ovf(&mut fb, dst, u8::from(exp_ovf), &mut idx);
        }

        let zero = c64(&mut fb, 0);
        ret_int(&mut fb, TY_I64, zero);
        fb.finish();
    }

    let cfg = ElfConfig { dead_strip: false, ..ElfConfig::X86_64_LINUX_GNU };
    let (cpu_elf, _) = compile_bytes(&mut m, cfg).expect("x86 i128 atomics CPU");
    let (gpu_elf, _) = compile_bytes_gpu(&mut m, cfg, Some(&mut ctx)).expect("x86 i128 atomics GPU");
    assert_eq!(gpu_elf, cpu_elf, "x86 i128 atomics/mulovf: GPU != CPU!");

    let (mut cpu, entry_va) = X86Cpu::from_elf(&gpu_elf);
    let (got, _) = cpu.run_fn(entry_va);
    assert_eq!(got, 0, "x86 i128 atomics/mulovf aliasing failed at case #{got}");
}
