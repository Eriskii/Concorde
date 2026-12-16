//! Minimal x86_64 machine-code encoder for byte stencils (`x86/table.rs`).
//!
//! Uses uniform 32-bit stack displacements (`[rsp + disp32]`, `[rbp + disp32]`) and 32-bit RIP-relative
//! displacements (`[rip + disp32]`, `call/jmp/jcc rel32`) so every stencil has a static byte length and reaches
//! +-2 GiB with zero variable-displacement relaxation or branch veneers.

/// Hole kinds patched by both `x86/emit.rs` (CPU twin) and `shaders/cg_x86.metal` (Metal GPU).
pub const XK_DISP32: u8 = 1; // little-endian u32 = v as u32
pub const XK_IMM64: u8 = 2; // little-endian u64 = v
pub const XK_REL32: u8 = 3; // little-endian i32 = v - (pc_at_hole + 4)
pub const XK_IMM8: u8 = 4; // u8 = v as u8

/// One patch site inside an x86_64 byte stencil (`4` bytes packed into a `u32` in the GPU/CPU blob).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct XHole {
    pub byte_off: u8,
    pub kind: u8,
    pub src: u8,
}

/// x86_64 general-purpose register encoding (`0..=15`).
pub const RAX: u8 = 0;
pub const RCX: u8 = 1;
pub const RDX: u8 = 2;
pub const RBX: u8 = 3;
pub const RSP: u8 = 4;
pub const RBP: u8 = 5;
pub const RSI: u8 = 6;
pub const RDI: u8 = 7;
pub const R8: u8 = 8;
pub const R9: u8 = 9;
pub const R10: u8 = 10;
pub const R11: u8 = 11;
pub const R12: u8 = 12;
pub const R13: u8 = 13;
pub const R14: u8 = 14;
pub const R15: u8 = 15;

/// System V AMD64 integer argument registers `0..=5`.
pub const SYSV_GPRS: [u8; 6] = [RDI, RSI, RDX, RCX, R8, R9];

/// Register-cache tag (`1..=7, 9, 13`) -> x86_64 GPR (`0..=15`), `0xFF` for invalid/unused.
/// Matches `peephole.rs` 9-slot x86_64 register cache:
/// - Caller-saved scratch: `1=r8, 2=r9, 3=r10, 13=r11`
/// - Callee-saved pinned:  `4=rbx, 5=r12, 6=r13, 7=r14, 9=r15`
#[inline]
pub const fn x86_cache_reg(k: u32) -> u8 {
    match k {
        1 => R8,
        2 => R9,
        3 => R10,
        13 => R11,
        4 => RBX,
        5 => R12,
        6 => R13,
        7 => R14,
        9 => R15,
        _ => 0xFF,
    }
}

/// Condition codes for `Jcc` (`0x0F 0x80 | cc`) and `SETcc` (`0x0F 0x90 | cc`).
pub const CC_O: u8 = 0x0;
pub const CC_B: u8 = 0x2; // CF=1 (unsigned <, unsigned borrow/overflow)
pub const CC_AE: u8 = 0x3; // CF=0 (unsigned >=)
pub const CC_E: u8 = 0x4; // ZF=1
pub const CC_NE: u8 = 0x5; // ZF=0
pub const CC_BE: u8 = 0x6; // CF=1 || ZF=1 (unsigned <=)
pub const CC_A: u8 = 0x7; // CF=0 && ZF=0 (unsigned >)
pub const CC_S: u8 = 0x8; // SF=1
pub const CC_P: u8 = 0xA; // PF=1 (parity / NaN)
pub const CC_NP: u8 = 0xB; // PF=0
pub const CC_L: u8 = 0xC; // signed <
pub const CC_GE: u8 = 0xD; // signed >=
pub const CC_LE: u8 = 0xE; // signed <=
pub const CC_G: u8 = 0xF; // signed >

#[derive(Default, Clone)]
pub struct XAsm {
    pub bytes: Vec<u8>,
    pub holes: Vec<XHole>,
}

impl XAsm {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn b(&mut self, v: u8) -> &mut Self {
        self.bytes.push(v);
        self
    }

    pub fn slice(&mut self, s: &[u8]) -> &mut Self {
        self.bytes.extend_from_slice(s);
        self
    }

    pub fn u32(&mut self, v: u32) -> &mut Self {
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self
    }

    pub fn hole32(&mut self, kind: u8, src: u8) -> &mut Self {
        let off = self.bytes.len() as u8;
        self.holes.push(XHole { byte_off: off, kind, src });
        self.bytes.extend_from_slice(&[0; 4]);
        self
    }

    pub fn hole64(&mut self, src: u8) -> &mut Self {
        let off = self.bytes.len() as u8;
        self.holes.push(XHole { byte_off: off, kind: XK_IMM64, src });
        self.bytes.extend_from_slice(&[0; 8]);
        self
    }

    pub fn hole8(&mut self, src: u8) -> &mut Self {
        let off = self.bytes.len() as u8;
        self.holes.push(XHole { byte_off: off, kind: XK_IMM8, src });
        self.bytes.push(0);
        self
    }

    /// Emit REX prefix when needed (`w`, `r`, `x`, `b`, or `force` for low byte regs `spl/bpl/sil/dil`).
    pub fn rex(&mut self, w: bool, r: u8, x: u8, b: u8, force: bool) -> &mut Self {
        let v = 0x40
            | (u8::from(w) << 3)
            | (((r >> 3) & 1) << 2)
            | (((x >> 3) & 1) << 1)
            | ((b >> 3) & 1);
        if v != 0x40 || force {
            self.b(v);
        }
        self
    }

    /// ModRM for register-register `reg` and `rm`.
    pub fn modrm_rr(&mut self, reg: u8, rm: u8) -> &mut Self {
        self.b(0xC0 | ((reg & 7) << 3) | (rm & 7))
    }

    /// ModRM + SIB + disp32 hole for `[rsp + src]` with register field `reg`.
    pub fn mem_rsp_hole(&mut self, reg: u8, src: u8) -> &mut Self {
        self.b(0x80 | ((reg & 7) << 3) | 4); // mod=10, rm=4 (SIB)
        self.b(0x24); // SIB: scale=0, index=4 (none), base=4 (rsp)
        self.hole32(XK_DISP32, src)
    }

    /// ModRM + disp32 hole for `[rbp + src]` with register field `reg`.
    pub fn mem_rbp_hole(&mut self, reg: u8, src: u8) -> &mut Self {
        self.b(0x80 | ((reg & 7) << 3) | 5); // mod=10, rm=5 (rbp)
        self.hole32(XK_DISP32, src)
    }

    /// ModRM + disp8 for `[rbp + disp8]` with register field `reg`.
    pub fn mem_rbp_i8(&mut self, reg: u8, disp: i8) -> &mut Self {
        self.b(0x40 | ((reg & 7) << 3) | 5); // mod=01, rm=5 (rbp)
        self.b(disp as u8)
    }

    /// ModRM + disp32 for `[base + disp32]` (works for any `base`, emits SIB if `base & 7 == 4`).
    pub fn mem_base_disp32(&mut self, reg: u8, base: u8, disp: i32) -> &mut Self {
        self.b(0x80 | ((reg & 7) << 3) | (base & 7));
        if (base & 7) == 4 {
            self.b(0x24);
        }
        self.u32(disp as u32)
    }

    /// ModRM + disp32 hole for `[base + src]` (`base & 7 != 4`, e.g. `rcx`, `rsi`, `rdi`).
    pub fn mem_base_hole(&mut self, reg: u8, base: u8, src: u8) -> &mut Self {
        debug_assert_ne!(base & 7, 4);
        self.b(0x80 | ((reg & 7) << 3) | (base & 7));
        self.hole32(XK_DISP32, src)
    }

    /// ModRM + [base] (zero displacement, `base & 7` not 4 or 5).
    pub fn mem_base0(&mut self, reg: u8, base: u8) -> &mut Self {
        debug_assert!((base & 7) != 4 && (base & 7) != 5);
        self.b(((reg & 7) << 3) | (base & 7))
    }

    /// ModRM + SIB for `[base + idx * (1 << scale)]` (`scale in 0..=3`, `idx != RSP`).
    pub fn mem_base_idx(&mut self, reg: u8, base: u8, idx: u8, scale: u8) -> &mut Self {
        debug_assert!(scale <= 3 && idx != RSP);
        if (base & 7) == 5 {
            // mod=01 + disp8=0 required when base is rbp/r13
            self.b(0x40 | ((reg & 7) << 3) | 4);
            self.b((scale << 6) | ((idx & 7) << 3) | (base & 7));
            self.b(0)
        } else {
            self.b(((reg & 7) << 3) | 4);
            self.b((scale << 6) | ((idx & 7) << 3) | (base & 7))
        }
    }

    /// ModRM + RIP-relative `rel32` hole `[rip + src]`.
    pub fn mem_rip_hole(&mut self, reg: u8, src: u8) -> &mut Self {
        self.b(((reg & 7) << 3) | 5);
        self.hole32(XK_REL32, src)
    }

    // --- Common high-level x86_64 instructions ---

    pub fn push(&mut self, r: u8) -> &mut Self {
        self.rex(false, 0, 0, r, false).b(0x50 | (r & 7))
    }

    pub fn pop(&mut self, r: u8) -> &mut Self {
        self.rex(false, 0, 0, r, false).b(0x58 | (r & 7))
    }

    pub fn ret(&mut self) -> &mut Self {
        self.b(0xC3)
    }

    pub fn mov_rr64(&mut self, dst: u8, src: u8) -> &mut Self {
        self.rex(true, src, 0, dst, false).b(0x89).modrm_rr(src, dst)
    }

    pub fn mov_rr32(&mut self, dst: u8, src: u8) -> &mut Self {
        self.rex(false, src, 0, dst, false).b(0x89).modrm_rr(src, dst)
    }

    /// Load `bytes` (1, 2, 4, or 8) from `[rsp + src]` into `dst` (zero-extending 1/2/4-byte loads into 64-bit `dst`).
    pub fn ld_rsp(&mut self, dst: u8, bytes: u8, src: u8) -> &mut Self {
        match bytes {
            1 => self.rex(false, dst, 0, RSP, false).slice(&[0x0F, 0xB6]).mem_rsp_hole(dst, src),
            2 => self.rex(false, dst, 0, RSP, false).slice(&[0x0F, 0xB7]).mem_rsp_hole(dst, src),
            4 => self.rex(false, dst, 0, RSP, false).b(0x8B).mem_rsp_hole(dst, src),
            _ => self.rex(true, dst, 0, RSP, false).b(0x8B).mem_rsp_hole(dst, src),
        }
    }

    /// Sign-extending load of `bytes` (1, 2, or 4) from `[rsp + src]` into 64-bit `dst`.
    pub fn lds_rsp(&mut self, dst: u8, bytes: u8, src: u8) -> &mut Self {
        match bytes {
            1 => self.rex(true, dst, 0, RSP, false).slice(&[0x0F, 0xBE]).mem_rsp_hole(dst, src),
            2 => self.rex(true, dst, 0, RSP, false).slice(&[0x0F, 0xBF]).mem_rsp_hole(dst, src),
            4 => self.rex(true, dst, 0, RSP, false).b(0x63).mem_rsp_hole(dst, src),
            _ => self.ld_rsp(dst, 8, src),
        }
    }

    /// Store `bytes` (1, 2, 4, or 8) from `val` into `[rsp + dst]`.
    pub fn st_rsp(&mut self, val: u8, bytes: u8, dst: u8) -> &mut Self {
        match bytes {
            1 => self.rex(false, val, 0, RSP, val >= 4).b(0x88).mem_rsp_hole(val, dst),
            2 => self.b(0x66).rex(false, val, 0, RSP, false).b(0x89).mem_rsp_hole(val, dst),
            4 => self.rex(false, val, 0, RSP, false).b(0x89).mem_rsp_hole(val, dst),
            _ => self.rex(true, val, 0, RSP, false).b(0x89).mem_rsp_hole(val, dst),
        }
    }

    /// Load `bytes` (1, 2, 4, or 8) from `[base + src]` into `dst` (zero-extending 1/2/4-byte loads).
    pub fn ld_base_hole(&mut self, dst: u8, base: u8, bytes: u8, src: u8) -> &mut Self {
        match bytes {
            1 => self.rex(false, dst, 0, base, false).slice(&[0x0F, 0xB6]).mem_base_hole(dst, base, src),
            2 => self.rex(false, dst, 0, base, false).slice(&[0x0F, 0xB7]).mem_base_hole(dst, base, src),
            4 => self.rex(false, dst, 0, base, false).b(0x8B).mem_base_hole(dst, base, src),
            _ => self.rex(true, dst, 0, base, false).b(0x8B).mem_base_hole(dst, base, src),
        }
    }

    /// Store `bytes` (1, 2, 4, or 8) from `val` into `[base + dst_off]`.
    pub fn st_base_hole(&mut self, base: u8, val: u8, bytes: u8, dst_off: u8) -> &mut Self {
        match bytes {
            1 => self.rex(false, val, 0, base, val >= 4).b(0x88).mem_base_hole(val, base, dst_off),
            2 => self.b(0x66).rex(false, val, 0, base, false).b(0x89).mem_base_hole(val, base, dst_off),
            4 => self.rex(false, val, 0, base, false).b(0x89).mem_base_hole(val, base, dst_off),
            _ => self.rex(true, val, 0, base, false).b(0x89).mem_base_hole(val, base, dst_off),
        }
    }

    /// Load `f32` (`movss`) or `f64` (`movsd`) from `[rsp + src]` into `xmm`.
    pub fn ldf_rsp(&mut self, xmm: u8, is_f64: bool, src: u8) -> &mut Self {
        self.b(if is_f64 { 0xF2 } else { 0xF3 })
            .rex(false, xmm, 0, RSP, false)
            .slice(&[0x0F, 0x10])
            .mem_rsp_hole(xmm, src)
    }

    /// Store `f32` (`movss`) or `f64` (`movsd`) from `xmm` into `[rsp + dst]`.
    pub fn stf_rsp(&mut self, xmm: u8, is_f64: bool, dst: u8) -> &mut Self {
        self.b(if is_f64 { 0xF2 } else { 0xF3 })
            .rex(false, xmm, 0, RSP, false)
            .slice(&[0x0F, 0x11])
            .mem_rsp_hole(xmm, dst)
    }

    /// `lea dst, [rsp + src]`
    pub fn lea_rsp(&mut self, dst: u8, src: u8) -> &mut Self {
        self.rex(true, dst, 0, RSP, false).b(0x8D).mem_rsp_hole(dst, src)
    }

    /// `lea dst, [rbp + src]`
    pub fn lea_rbp(&mut self, dst: u8, src: u8) -> &mut Self {
        self.rex(true, dst, 0, RBP, false).b(0x8D).mem_rbp_hole(dst, src)
    }

    /// `lea dst, [rip + src]`
    pub fn lea_rip(&mut self, dst: u8, src: u8) -> &mut Self {
        self.rex(true, dst, 0, 0, false).b(0x8D).mem_rip_hole(dst, src)
    }

    /// `mov dst, [rip + src]`
    pub fn mov_rip(&mut self, dst: u8, src: u8) -> &mut Self {
        self.rex(true, dst, 0, 0, false).b(0x8B).mem_rip_hole(dst, src)
    }

    /// `jmp rel32` to hole `src`.
    pub fn jmp_rel32(&mut self, src: u8) -> &mut Self {
        self.b(0xE9).hole32(XK_REL32, src)
    }

    /// `jcc rel32` to hole `src`.
    pub fn jcc_rel32(&mut self, cc: u8, src: u8) -> &mut Self {
        self.slice(&[0x0F, 0x80 | (cc & 0xF)]).hole32(XK_REL32, src)
    }

    /// `call rel32` to hole `src`.
    pub fn call_rel32(&mut self, src: u8) -> &mut Self {
        self.b(0xE8).hole32(XK_REL32, src)
    }

    /// `setcc r8` (into `al` when `reg = RAX`, `dl` when `reg = RDX`).
    pub fn setcc(&mut self, cc: u8, reg: u8) -> &mut Self {
        self.rex(false, 0, 0, reg, reg >= 4).slice(&[0x0F, 0x90 | (cc & 0xF)]).modrm_rr(0, reg)
    }

    /// Short forward relative jump (`jcc rel8` / `jmp rel8`): returns patch byte index.
    pub fn jcc_short(&mut self, cc: u8) -> usize {
        self.b(0x70 | (cc & 0xF));
        let p = self.bytes.len();
        self.b(0);
        p
    }

    pub fn jmp_short(&mut self) -> usize {
        self.b(0xEB);
        let p = self.bytes.len();
        self.b(0);
        p
    }

    pub fn patch_short(&mut self, at: usize) {
        let rel = (self.bytes.len() as isize) - (at as isize + 1);
        assert!((-128..=127).contains(&rel), "short branch out of range: {rel}");
        self.bytes[at] = rel as i8 as u8;
    }

    /// Emit `mov [rsp + disp32], r_cache` for a register-cache operand spill (`bytes` in 1,2,4,8).
    /// Used dynamically by both `x86/emit.rs` and `shaders/cg_x86.metal`.
    pub fn emit_st_rsp_raw(out: &mut [u8], reg: u8, bytes: u8, disp: u32) -> usize {
        let mut n = 0usize;
        match bytes {
            1 => {
                if reg >= 4 {
                    out[n] = 0x40 | (((reg >> 3) & 1) << 2);
                    n += 1;
                }
                out[n] = 0x88;
                n += 1;
            }
            2 => {
                out[n] = 0x66;
                n += 1;
                if reg >= 8 {
                    out[n] = 0x44;
                    n += 1;
                }
                out[n] = 0x89;
                n += 1;
            }
            4 => {
                if reg >= 8 {
                    out[n] = 0x44;
                    n += 1;
                }
                out[n] = 0x89;
                n += 1;
            }
            _ => {
                out[n] = 0x48 | (((reg >> 3) & 1) << 2);
                n += 1;
                out[n] = 0x89;
                n += 1;
            }
        }
        out[n] = 0x80 | ((reg & 7) << 3) | 4;
        out[n + 1] = 0x24;
        out[n + 2..n + 6].copy_from_slice(&disp.to_le_bytes());
        n + 6
    }

    /// Emit `mov r_dst, rax` (3 bytes, 64-bit) or `movzx r_dst, al/ax` / `mov r_dst32, eax` for register-cache `fd`.
    pub fn emit_mov_from_reg_raw(out: &mut [u8], dst: u8, src: u8, bytes: u8) -> usize {
        match bytes {
            1 => {
                // movzx dst32, src8 (zero-extends to 64-bit!)
                let mut n = 0usize;
                let rex = 0x40 | (((dst >> 3) & 1) << 2) | ((src >> 3) & 1);
                if rex != 0x40 || src >= 4 {
                    out[n] = rex;
                    n += 1;
                }
                out[n] = 0x0F;
                out[n + 1] = 0xB6;
                out[n + 2] = 0xC0 | ((dst & 7) << 3) | (src & 7);
                n + 3
            }
            2 => {
                // movzx dst32, src16
                let mut n = 0usize;
                let rex = 0x40 | (((dst >> 3) & 1) << 2) | ((src >> 3) & 1);
                if rex != 0x40 {
                    out[n] = rex;
                    n += 1;
                }
                out[n] = 0x0F;
                out[n + 1] = 0xB7;
                out[n + 2] = 0xC0 | ((dst & 7) << 3) | (src & 7);
                n + 3
            }
            4 => {
                // mov dst32, src32 (zero-extends to 64-bit!)
                let mut n = 0usize;
                let rex = 0x40 | (((src >> 3) & 1) << 2) | ((dst >> 3) & 1);
                if rex != 0x40 {
                    out[n] = rex;
                    n += 1;
                }
                out[n] = 0x89;
                out[n + 1] = 0xC0 | ((src & 7) << 3) | (dst & 7);
                n + 2
            }
            _ => {
                // mov dst64, src64 (always 3 bytes with REX.W)
                out[0] = 0x48 | (((src >> 3) & 1) << 2) | ((dst >> 3) & 1);
                out[1] = 0x89;
                out[2] = 0xC0 | ((src & 7) << 3) | (dst & 7);
                3
            }
        }
    }
}
