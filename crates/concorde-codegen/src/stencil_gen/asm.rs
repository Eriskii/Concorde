//! A tiny ARM64 assembler for stencils. Every instruction is recorded as a machine word plus its assembly text,
//! so a test can assemble the text with clang and compare words (encoder check). Holes are recorded against the
//! last pushed word; its immediate field is left zero.

use crate::opcodes::*;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Hole {
    pub word: u8,
    pub kind: u8,
    pub src: u8,
}

#[derive(Default, Clone)]
pub struct Asm {
    pub words: Vec<u32>,
    pub text: Vec<String>,
    pub holes: Vec<Hole>,
}

pub const SP: u32 = 31;
pub const ZR: u32 = 31;
pub const FP: u32 = 29;

pub const EQ: u32 = 0;
pub const NE: u32 = 1;
pub const HS: u32 = 2;
pub const LO: u32 = 3;
pub const MI: u32 = 4;
pub const VS: u32 = 6;
pub const VC: u32 = 7;
pub const LS: u32 = 9;
pub const GE: u32 = 10;
pub const LT: u32 = 11;
pub const GT: u32 = 12;
pub const LE: u32 = 13;

pub fn cond_name(c: u32) -> &'static str {
    ["eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le"][c as usize]
}

/// Register name: `sf` selects x/w; number 31 prints as the zero register (use `spn` for the stack pointer).
pub fn rn(sf: bool, n: u32) -> String {
    match (sf, n) {
        (true, 31) => "xzr".into(),
        (false, 31) => "wzr".into(),
        (true, n) => format!("x{n}"),
        (false, n) => format!("w{n}"),
    }
}

fn base(n: u32) -> String {
    if n == 31 { "sp".into() } else { format!("x{n}") }
}

fn fr(dbl: bool, n: u32) -> String {
    format!("{}{n}", if dbl { 'd' } else { 's' })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Ext {
    Zero,
    SignW,
    SignX,
}

impl Asm {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn raw(&mut self, w: u32, t: impl Into<String>) -> &mut Self {
        self.words.push(w);
        self.text.push(t.into());
        self
    }

    /// Attach a hole to the most recently pushed word.
    pub fn hole(&mut self, kind: u8, src: u8) -> &mut Self {
        let word = (self.words.len() - 1) as u8;
        self.holes.push(Hole { word, kind, src });
        self
    }

    // ---- loads / stores relative to a base register (sp or x9..), unsigned scaled immediate ----
    /// Integer load of 2^`sz` bytes. Immediate patched by `K_LDST<sz>` from `src` (0 = fixed zero offset).
    pub fn ld(&mut self, sz: u32, ext: Ext, rt: u32, rbase: u32, src: u8) -> &mut Self {
        let (opc, dst_x, mn) = match (sz, ext) {
            (3, _) => (1, true, "ldr"),
            (2, Ext::SignX) => (2, true, "ldrsw"),
            (2, _) => (1, false, "ldr"),
            (1, Ext::Zero) => (1, false, "ldrh"),
            (1, Ext::SignW) => (3, false, "ldrsh"),
            (1, Ext::SignX) => (2, true, "ldrsh"),
            (0, Ext::Zero) => (1, false, "ldrb"),
            (0, Ext::SignW) => (3, false, "ldrsb"),
            (0, Ext::SignX) => (2, true, "ldrsb"),
            _ => panic!("bad ld size {sz}"),
        };
        let w = 0x3900_0000 | (sz << 30) | (opc << 22) | (rbase << 5) | rt;
        self.raw(w, format!("{mn} {}, [{}, #0]", rn(dst_x, rt), base(rbase)));
        if src != S_NONE {
            self.hole(K_LDST0 + sz as u8, src);
        }
        self
    }

    pub fn st(&mut self, sz: u32, rt: u32, rbase: u32, src: u8) -> &mut Self {
        let mn = ["strb", "strh", "str", "str"][sz as usize];
        let w = 0x3900_0000 | (sz << 30) | (rbase << 5) | rt;
        self.raw(w, format!("{mn} {}, [{}, #0]", rn(sz == 3, rt), base(rbase)));
        if src != S_NONE {
            self.hole(K_LDST0 + sz as u8, src);
        }
        self
    }

    /// `ldr{b,h,} wt/xt, [xn, xm{, lsl #sz}]` (register-offset load; `scaled` shifts `xm` by `sz`, valid for `sz > 0`).
    pub fn ld_idx(&mut self, sz: u32, rt: u32, rbase: u32, ridx: u32, scaled: bool) -> &mut Self {
        assert!(!scaled || sz > 0, "byte register-offset load cannot be scaled");
        let mn = ["ldrb", "ldrh", "ldr", "ldr"][sz as usize];
        let w = 0x3860_6800 | (sz << 30) | (ridx << 16) | ((scaled as u32) << 12) | (rbase << 5) | rt;
        let dst = rn(sz == 3, rt);
        let text = if scaled {
            format!("{mn} {dst}, [{}, {}, lsl #{sz}]", base(rbase), rn(true, ridx))
        } else {
            format!("{mn} {dst}, [{}, {}]", base(rbase), rn(true, ridx))
        };
        self.raw(w, text)
    }

    /// `str{b,h,} wt/xt, [xn, xm{, lsl #sz}]` (register-offset store; `scaled` shifts `xm` by `sz`, valid for `sz > 0`).
    pub fn st_idx(&mut self, sz: u32, rt: u32, rbase: u32, ridx: u32, scaled: bool) -> &mut Self {
        assert!(!scaled || sz > 0, "byte register-offset store cannot be scaled");
        let mn = ["strb", "strh", "str", "str"][sz as usize];
        let w = 0x3820_6800 | (sz << 30) | (ridx << 16) | ((scaled as u32) << 12) | (rbase << 5) | rt;
        let src = rn(sz == 3, rt);
        let text = if scaled {
            format!("{mn} {src}, [{}, {}, lsl #{sz}]", base(rbase), rn(true, ridx))
        } else {
            format!("{mn} {src}, [{}, {}]", base(rbase), rn(true, ridx))
        };
        self.raw(w, text)
    }

    /// FP load/store of s (sz=2) or d (sz=3) register.
    pub fn ldf(&mut self, sz: u32, rt: u32, rbase: u32, src: u8) -> &mut Self {
        let w = 0x3D40_0000 | (sz << 30) | (rbase << 5) | rt;
        self.raw(w, format!("ldr {}, [{}, #0]", fr(sz == 3, rt), base(rbase)));
        self.hole(K_LDST0 + sz as u8, src)
    }

    pub fn stf(&mut self, sz: u32, rt: u32, rbase: u32, src: u8) -> &mut Self {
        let w = 0x3D00_0000 | (sz << 30) | (rbase << 5) | rt;
        self.raw(w, format!("str {}, [{}, #0]", fr(sz == 3, rt), base(rbase)));
        self.hole(K_LDST0 + sz as u8, src)
    }

    /// `stp x29, x30, [sp, #-16]!` and `ldp x29, x30, [sp], #16`.
    pub fn push_frame(&mut self) -> &mut Self {
        self.raw(0xA9BF_7BFD, "stp x29, x30, [sp, #-16]!")
    }

    pub fn pop_frame(&mut self) -> &mut Self {
        self.raw(0xA8C1_7BFD, "ldp x29, x30, [sp], #16")
    }

    // ---- add/sub immediate ----
    #[allow(clippy::too_many_arguments)]
    pub fn addsub_imm(
        &mut self,
        sub: bool,
        flags: bool,
        sf: bool,
        rd: u32,
        rnn: u32,
        imm: u32,
        sh12: bool,
    ) -> &mut Self {
        let w = ((sf as u32) << 31)
            | ((sub as u32) << 30)
            | ((flags as u32) << 29)
            | 0x1100_0000
            | ((sh12 as u32) << 22)
            | (imm << 10)
            | (rnn << 5)
            | rd;
        let mn = match (sub, flags) {
            (false, false) => "add",
            (true, false) => "sub",
            (false, true) => "adds",
            (true, true) => "subs",
        };
        let dst = if flags {
            rn(sf, rd)
        } else if rd == 31 {
            "sp".into()
        } else {
            rn(sf, rd)
        };
        let src = if rnn == 31 { "sp".into() } else { rn(sf, rnn) };
        let sh = if sh12 { ", lsl #12" } else { "" };
        self.raw(w, format!("{mn} {dst}, {src}, #{imm}{sh}"))
    }

    /// `add xd, xn|sp, xm, uxtx` (extended register: `xn` may be `sp`).
    pub fn add_ext(&mut self, rd: u32, rnn: u32, rm: u32) -> &mut Self {
        let w = 0x8B20_6000 | (rm << 16) | (rnn << 5) | rd;
        self.raw(w, format!("add {}, {}, {}, uxtx", base(rd), base(rnn), rn(true, rm)))
    }

    /// `cmp sp, xm` (`subs xzr, sp, xm, uxtx`).
    pub fn cmp_sp(&mut self, rm: u32) -> &mut Self {
        self.raw(0xEB20_63FF | (rm << 16), format!("cmp sp, {}", rn(true, rm)))
    }

    /// `sub xd|sp, xn|sp, xm, uxtx` (extended register).
    pub fn sub_ext(&mut self, rd: u32, rnn: u32, rm: u32) -> &mut Self {
        let w = 0xCB20_6000 | (rm << 16) | (rnn << 5) | rd;
        self.raw(w, format!("sub {}, {}, {}, uxtx", base(rd), base(rnn), rn(true, rm)))
    }

    pub fn mov_sp_from(&mut self, rd: u32, rs: u32) -> &mut Self {
        let w = 0x9100_0000 | (rs << 5) | rd;
        self.raw(w, format!("mov {}, {}", base(rd), base(rs)))
    }

    // ---- register-register ALU ----
    pub fn alu(&mut self, op: &str, sf: bool, rd: u32, rnn: u32, rm: u32) -> &mut Self {
        let (b, text) = match op {
            "add" => (0x0B00_0000u32, "add"),
            "adds" => (0x2B00_0000, "adds"),
            "sub" => (0x4B00_0000, "sub"),
            "subs" => (0x6B00_0000, "subs"),
            "and" => (0x0A00_0000, "and"),
            "orr" => (0x2A00_0000, "orr"),
            "eor" => (0x4A00_0000, "eor"),
            "orn" => (0x2A20_0000, "orn"),
            "adc" => (0x1A00_0000, "adc"),
            "adcs" => (0x3A00_0000, "adcs"),
            "sbc" => (0x5A00_0000, "sbc"),
            "sbcs" => (0x7A00_0000, "sbcs"),
            "lslv" => (0x1AC0_2000, "lsl"),
            "lsrv" => (0x1AC0_2400, "lsr"),
            "asrv" => (0x1AC0_2800, "asr"),
            "rorv" => (0x1AC0_2C00, "ror"),
            "udiv" => (0x1AC0_0800, "udiv"),
            "sdiv" => (0x1AC0_0C00, "sdiv"),
            "mul" => (0x1B00_7C00, "mul"),
            _ => panic!("alu op {op}"),
        };
        let w = b | ((sf as u32) << 31) | (rm << 16) | (rnn << 5) | rd;
        self.raw(w, format!("{text} {}, {}, {}", rn(sf, rd), rn(sf, rnn), rn(sf, rm)))
    }

    /// `add xd, xn, xm, lsl #sh`
    pub fn add_lsl(&mut self, rd: u32, rnn: u32, rm: u32, sh: u32) -> &mut Self {
        let w = 0x8B00_0000 | (rm << 16) | (sh << 10) | (rnn << 5) | rd;
        self.raw(w, format!("add x{rd}, x{rnn}, x{rm}, lsl #{sh}"))
    }

    pub fn madd(&mut self, sf: bool, rd: u32, rnn: u32, rm: u32, ra: u32) -> &mut Self {
        let w = 0x1B00_0000 | ((sf as u32) << 31) | (rm << 16) | (ra << 10) | (rnn << 5) | rd;
        self.raw(w, format!("madd {}, {}, {}, {}", rn(sf, rd), rn(sf, rnn), rn(sf, rm), rn(sf, ra)))
    }

    pub fn msub(&mut self, sf: bool, rd: u32, rnn: u32, rm: u32, ra: u32) -> &mut Self {
        let w = 0x1B00_8000 | ((sf as u32) << 31) | (rm << 16) | (ra << 10) | (rnn << 5) | rd;
        self.raw(w, format!("msub {}, {}, {}, {}", rn(sf, rd), rn(sf, rnn), rn(sf, rm), rn(sf, ra)))
    }

    /// 64-bit high multiply / widening multiply. `kind`: "umulh", "smulh", "umull", "smull".
    pub fn mulx(&mut self, kind: &str, rd: u32, rnn: u32, rm: u32) -> &mut Self {
        let (b, t) = match kind {
            "umulh" => (0x9BC0_7C00u32, format!("umulh x{rd}, x{rnn}, x{rm}")),
            "smulh" => (0x9B40_7C00, format!("smulh x{rd}, x{rnn}, x{rm}")),
            "umull" => (0x9BA0_7C00, format!("umull x{rd}, w{rnn}, w{rm}")),
            "smull" => (0x9B20_7C00, format!("smull x{rd}, w{rnn}, w{rm}")),
            _ => panic!(),
        };
        self.raw(b | (rm << 16) | (rnn << 5) | rd, t)
    }

    pub fn clz(&mut self, sf: bool, rd: u32, rnn: u32) -> &mut Self {
        let w = 0x5AC0_1000 | ((sf as u32) << 31) | (rnn << 5) | rd;
        self.raw(w, format!("clz {}, {}", rn(sf, rd), rn(sf, rnn)))
    }

    pub fn rbit(&mut self, sf: bool, rd: u32, rnn: u32) -> &mut Self {
        let w = 0x5AC0_0000 | ((sf as u32) << 31) | (rnn << 5) | rd;
        self.raw(w, format!("rbit {}, {}", rn(sf, rd), rn(sf, rnn)))
    }

    pub fn rev16(&mut self, rd: u32, rnn: u32) -> &mut Self {
        let w = 0x5AC0_0400 | (rnn << 5) | rd;
        self.raw(w, format!("rev16 w{rd}, w{rnn}"))
    }

    pub fn rev(&mut self, sf: bool, rd: u32, rnn: u32) -> &mut Self {
        let w = (if sf { 0xDAC0_0C00 } else { 0x5AC0_0800 }) | (rnn << 5) | rd;
        self.raw(w, format!("rev {}, {}", rn(sf, rd), rn(sf, rnn)))
    }

    /// `lsr xd, xn, #sh` (`sh in 1..64`).
    pub fn lsr_imm64(&mut self, rd: u32, rnn: u32, sh: u32) -> &mut Self {
        let w = 0xD340_FC00 | ((sh & 63) << 16) | (rnn << 5) | rd;
        self.raw(w, format!("lsr x{rd}, x{rnn}, #{sh}"))
    }

    /// Sign/zero extend the low `bits` (8/16/32) of `rs` into `rd`. `to64` for sxtw / sxtb x.
    pub fn ext(&mut self, signed: bool, bits: u32, to64: bool, rd: u32, rs: u32) -> &mut Self {
        let imms = bits - 1;
        let (b, mn) = match (signed, to64) {
            (true, false) => (0x1300_0000u32, "sxt"),
            (true, true) => (0x9340_0000, "sxt"),
            (false, _) => (0x5300_0000, "uxt"),
        };
        let w = b | (imms << 10) | (rs << 5) | rd;
        let suffix = match bits {
            8 => "b",
            16 => "h",
            _ => "w",
        };
        if !signed && bits == 32 {
            return self.alu("orr", false, rd, ZR, rs);
        }
        self.raw(w, format!("{mn}{suffix} {}, w{rs}", rn(to64, rd)))
    }

    pub fn mov(&mut self, sf: bool, rd: u32, rm: u32) -> &mut Self {
        let w = 0x2A00_03E0 | ((sf as u32) << 31) | (rm << 16) | rd;
        self.raw(w, format!("mov {}, {}", rn(sf, rd), rn(sf, rm)))
    }

    pub fn cmp(&mut self, sf: bool, rnn: u32, rm: u32) -> &mut Self {
        self.alu("subs", sf, ZR, rnn, rm);
        let i = self.text.len() - 1;
        self.text[i] = format!("cmp {}, {}", rn(sf, rnn), rn(sf, rm));
        self
    }

    pub fn cmp_imm0(&mut self, sf: bool, rnn: u32) -> &mut Self {
        self.addsub_imm(true, true, sf, ZR, rnn, 0, false)
    }

    /// `cmp xn, xm, asr #63` style: compare with shifted register (shift type 2 = asr).
    pub fn cmp_asr(&mut self, rnn: u32, rm: u32, sh: u32) -> &mut Self {
        let w = 0xEB80_001F | (rm << 16) | (sh << 10) | (rnn << 5);
        self.raw(w, format!("cmp x{rnn}, x{rm}, asr #{sh}"))
    }

    pub fn ccmp(&mut self, rnn: u32, rm: u32, nzcv: u32, cond: u32) -> &mut Self {
        let w = 0xFA40_0000 | (rm << 16) | (cond << 12) | (rnn << 5) | nzcv;
        self.raw(w, format!("ccmp x{rnn}, x{rm}, #{nzcv}, {}", cond_name(cond)))
    }

    pub fn cset(&mut self, rd: u32, cond: u32) -> &mut Self {
        let w = 0x1A9F_07E0 | (((cond ^ 1) & 15) << 12) | rd;
        self.raw(w, format!("cset w{rd}, {}", cond_name(cond)))
    }

    pub fn csel(&mut self, sf: bool, rd: u32, rnn: u32, rm: u32, cond: u32) -> &mut Self {
        let w = 0x1A80_0000 | ((sf as u32) << 31) | (rm << 16) | (cond << 12) | (rnn << 5) | rd;
        self.raw(w, format!("csel {}, {}, {}, {}", rn(sf, rd), rn(sf, rnn), rn(sf, rm), cond_name(cond)))
    }

    // ---- move wide ----
    /// `movz`/`movk` with a hole patched from `src` (chunk index `k` selects `K_MOVW<k>`).
    pub fn movz_hole(&mut self, sf: bool, rd: u32, k: u8, src: u8) -> &mut Self {
        let w = 0x5280_0000 | ((sf as u32) << 31) | ((k as u32) << 21) | rd;
        self.raw(
            w,
            format!("movz {}, #0{}", rn(sf, rd), if k > 0 { format!(", lsl #{}", 16 * k) } else { String::new() }),
        );
        self.hole(K_MOVW0 + k, src)
    }

    pub fn movk_hole(&mut self, sf: bool, rd: u32, k: u8, src: u8) -> &mut Self {
        let w = 0x7280_0000 | ((sf as u32) << 31) | ((k as u32) << 21) | rd;
        self.raw(w, format!("movk {}, #0, lsl #{}", rn(sf, rd), 16 * k));
        self.hole(K_MOVW0 + k, src)
    }

    pub fn movz(&mut self, sf: bool, rd: u32, imm: u32) -> &mut Self {
        let w = 0x5280_0000 | ((sf as u32) << 31) | (imm << 5) | rd;
        self.raw(w, format!("movz {}, #{imm}", rn(sf, rd)))
    }

    // ---- branches ----
    pub fn b_hole(&mut self, src: u8) -> &mut Self {
        self.raw(0x1400_0000, "b #0");
        self.hole(K_B26, src)
    }

    pub fn bl_hole(&mut self, src: u8) -> &mut Self {
        self.raw(0x9400_0000, "bl #0");
        self.hole(K_B26, src)
    }

    pub fn b_cond_skip(&mut self, cond: u32, words: u32) -> &mut Self {
        self.raw(0x5400_0000 | (words << 5) | cond, format!("b.{} #{}", cond_name(cond), words * 4))
    }

    pub fn cbz_skip(&mut self, nz: bool, rt: u32, words: u32) -> &mut Self {
        let b = if nz { 0x3500_0000u32 } else { 0x3400_0000 };
        self.raw(b | (words << 5) | rt, format!("{} w{rt}, #{}", if nz { "cbnz" } else { "cbz" }, words * 4))
    }

    pub fn b_cond_hole(&mut self, cond: u32, src: u8) -> &mut Self {
        self.raw(0x5400_0000 | cond, format!("b.{} #0", cond_name(cond)));
        self.hole(K_B19, src)
    }

    pub fn cbz_hole(&mut self, nz: bool, rt: u32, src: u8) -> &mut Self {
        let b = if nz { 0x3500_0000u32 } else { 0x3400_0000 };
        self.raw(b | rt, format!("{} w{rt}, #0", if nz { "cbnz" } else { "cbz" }));
        self.hole(K_B19, src)
    }

    pub fn blr(&mut self, r: u32) -> &mut Self {
        self.raw(0xD63F_0000 | (r << 5), format!("blr x{r}"))
    }

    pub fn br(&mut self, r: u32) -> &mut Self {
        self.raw(0xD61F_0000 | (r << 5), format!("br x{r}"))
    }

    pub fn ret(&mut self) -> &mut Self {
        self.raw(0xD65F_03C0, "ret")
    }

    pub fn brk(&mut self, imm: u32) -> &mut Self {
        self.raw(0xD420_0000 | (imm << 5), format!("brk #{imm}"))
    }

    pub fn adrp_hole(&mut self, rd: u32, src: u8) -> &mut Self {
        self.raw(0x9000_0000 | rd, format!("adrp x{rd}, #0"));
        self.hole(K_ADRP, src)
    }

    /// `add xd, xn, #imm` with hole kind `kind` and source `src` (for stack/frame addresses).
    pub fn add_hole(&mut self, sf: bool, rd: u32, rnn: u32, sh12: bool, kind: u8, src: u8) -> &mut Self {
        self.addsub_imm(false, false, sf, rd, rnn, 0, sh12);
        self.hole(kind, src)
    }

    pub fn sub_hole(&mut self, rd: u32, rnn: u32, sh12: bool, kind: u8, src: u8) -> &mut Self {
        self.addsub_imm(true, false, true, rd, rnn, 0, sh12);
        self.hole(kind, src)
    }
}
