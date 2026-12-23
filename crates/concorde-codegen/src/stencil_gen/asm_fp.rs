//! Floating-point and rarely used encoders for the stencil assembler.

use super::asm::*;

fn fr(dbl: bool, n: u32) -> String {
    format!("{}{n}", if dbl { 'd' } else { 's' })
}

impl Asm {
    // ---- floating point (`dbl` selects d/s) ----
    pub fn fop(&mut self, op: &str, dbl: bool, rd: u32, rnn: u32, rm: u32) -> &mut Self {
        let (b, binary) = match op {
            "fadd" => (0x1E20_2800u32, true),
            "fsub" => (0x1E20_3800, true),
            "fmul" => (0x1E20_0800, true),
            "fdiv" => (0x1E20_1800, true),
            "fneg" => (0x1E21_4000, false),
            "fsqrt" => (0x1E21_C000, false),
            _ => panic!(),
        };
        let b = b | if dbl { 0x0040_0000 } else { 0 };
        if binary {
            self.raw(
                b | (rm << 16) | (rnn << 5) | rd,
                format!("{op} {}, {}, {}", fr(dbl, rd), fr(dbl, rnn), fr(dbl, rm)),
            )
        } else {
            self.raw(b | (rnn << 5) | rd, format!("{op} {}, {}", fr(dbl, rd), fr(dbl, rnn)))
        }
    }

    pub fn fcmp(&mut self, dbl: bool, rnn: u32, rm: u32) -> &mut Self {
        let b = 0x1E20_2000 | if dbl { 0x0040_0000 } else { 0 };
        self.raw(b | (rm << 16) | (rnn << 5), format!("fcmp {}, {}", fr(dbl, rnn), fr(dbl, rm)))
    }

    pub fn fcsel(&mut self, dbl: bool, rd: u32, rnn: u32, rm: u32, cond: u32) -> &mut Self {
        let b = 0x1E20_0C00 | if dbl { 0x0040_0000 } else { 0 };
        self.raw(
            b | (rm << 16) | (cond << 12) | (rnn << 5) | rd,
            format!("fcsel {}, {}, {}, {}", fr(dbl, rd), fr(dbl, rnn), fr(dbl, rm), cond_name(cond)),
        )
    }

    /// `fmadd`/`fmsub`: `rd = ra +/- (rn * rm)`.
    pub fn fmadd_sub(&mut self, sub: bool, dbl: bool, rd: u32, rnn: u32, rm: u32, ra: u32) -> &mut Self {
        let b = (if sub { 0x1F00_8000 } else { 0x1F00_0000 }) | if dbl { 0x0040_0000 } else { 0 };
        let mn = if sub { "fmsub" } else { "fmadd" };
        self.raw(
            b | (rm << 16) | (ra << 10) | (rnn << 5) | rd,
            format!("{mn} {}, {}, {}, {}", fr(dbl, rd), fr(dbl, rnn), fr(dbl, rm), fr(dbl, ra)),
        )
    }

    /// int -> float. `src64`: source is x. `signed`.
    pub fn cvtf(&mut self, signed: bool, dbl: bool, src64: bool, rd: u32, rs: u32) -> &mut Self {
        let b = 0x1E22_0000
            | if signed { 0 } else { 0x0001_0000 }
            | if dbl { 0x0040_0000 } else { 0 }
            | if src64 { 0x8000_0000 } else { 0 };
        self.raw(
            b | (rs << 5) | rd,
            format!("{} {}, {}", if signed { "scvtf" } else { "ucvtf" }, fr(dbl, rd), rn(src64, rs)),
        )
    }

    /// float -> int (round toward zero, saturating).
    pub fn fcvtz(&mut self, signed: bool, dbl: bool, dst64: bool, rd: u32, rs: u32) -> &mut Self {
        let b = 0x1E38_0000
            | if signed { 0 } else { 0x0001_0000 }
            | if dbl { 0x0040_0000 } else { 0 }
            | if dst64 { 0x8000_0000 } else { 0 };
        self.raw(
            b | (rs << 5) | rd,
            format!("{} {}, {}", if signed { "fcvtzs" } else { "fcvtzu" }, rn(dst64, rd), fr(dbl, rs)),
        )
    }

    /// `fcvt d, s` (widen) or `fcvt s, d` (narrow).
    pub fn fcvt(&mut self, to_dbl: bool, rd: u32, rs: u32) -> &mut Self {
        if to_dbl {
            self.raw(0x1E22_C000 | (rs << 5) | rd, format!("fcvt d{rd}, s{rs}"))
        } else {
            self.raw(0x1E62_4000 | (rs << 5) | rd, format!("fcvt s{rd}, d{rs}"))
        }
    }
    /// `asr xd, xn, #63` (sign word of a 64-bit value).
    pub fn asr63(&mut self, rd: u32, rs: u32) -> &mut Self {
        self.raw(0x937F_FC00 | (rs << 5) | rd, format!("asr x{rd}, x{rs}, #63"))
    }

    /// `movn wd, #imm` (rd = !imm).
    pub fn movn_w(&mut self, rd: u32, imm: u32) -> &mut Self {
        self.raw(0x1280_0000 | (imm << 5) | rd, format!("movn w{rd}, #{imm}"))
    }

    /// `cmp xn, wm, uxtw|sxtw`
    pub fn cmp_ext32(&mut self, signed: bool, rnn: u32, rm: u32) -> &mut Self {
        let b = if signed { 0xEB20_C01F } else { 0xEB20_401F };
        self.raw(b | (rm << 16) | (rnn << 5), format!("cmp x{rnn}, w{rm}, {}", if signed { "sxtw" } else { "uxtw" }))
    }
}
