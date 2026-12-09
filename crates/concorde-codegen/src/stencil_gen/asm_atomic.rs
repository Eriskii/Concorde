//! Encoders for the atomic instructions (LSE, `ldar`/`stlr`, `dmb`) and the pair/branch helpers they need.

use super::asm::*;

fn sfx(sz: u32) -> &'static str {
    ["b", "h", "", ""][sz as usize]
}

fn ord_sfx(ord: u8) -> &'static str {
    ["", "a", "l", "al"][ord as usize & 3]
}

/// (A, R) bits of an ordering.
fn ar(ord: u8) -> (u32, u32) {
    (ord as u32 & 1, (ord as u32 >> 1) & 1)
}

fn r(sz: u32, n: u32) -> String {
    rn(sz == 3, n)
}

impl Asm {
    /// `ld<op>{a,l,al}{b,h} Rs, Rt, [Xn]`: `opc` 0 add, 1 clr, 2 eor, 3 set, 4 smax, 5 smin, 6 umax, 7 umin.
    pub fn lse_rmw(&mut self, opc: u32, sz: u32, ord: u8, rs: u32, rt: u32, rnn: u32) -> &mut Self {
        let (a, rr) = ar(ord);
        let w = (sz << 30) | 0x3820_0000 | (a << 23) | (rr << 22) | (rs << 16) | (opc << 12) | (rnn << 5) | rt;
        let name = ["ldadd", "ldclr", "ldeor", "ldset", "ldsmax", "ldsmin", "ldumax", "ldumin"][opc as usize];
        self.raw(w, format!("{name}{}{} {}, {}, [x{rnn}]", ord_sfx(ord), sfx(sz), r(sz, rs), r(sz, rt)))
    }

    /// `swp{a,l,al}{b,h} Rs, Rt, [Xn]`
    pub fn swp(&mut self, sz: u32, ord: u8, rs: u32, rt: u32, rnn: u32) -> &mut Self {
        let (a, rr) = ar(ord);
        let w = (sz << 30) | 0x3820_8000 | (a << 23) | (rr << 22) | (rs << 16) | (rnn << 5) | rt;
        self.raw(w, format!("swp{}{} {}, {}, [x{rnn}]", ord_sfx(ord), sfx(sz), r(sz, rs), r(sz, rt)))
    }

    /// `cas{a,l,al}{b,h} Rs, Rt, [Xn]` (Rs = expected in, old out; Rt = desired).
    pub fn cas(&mut self, sz: u32, ord: u8, rs: u32, rt: u32, rnn: u32) -> &mut Self {
        let (a, rr) = ar(ord);
        let w = (sz << 30) | 0x08A0_7C00 | (a << 22) | (rr << 15) | (rs << 16) | (rnn << 5) | rt;
        self.raw(w, format!("cas{}{} {}, {}, [x{rnn}]", ord_sfx(ord), sfx(sz), r(sz, rs), r(sz, rt)))
    }

    /// `casp{a,l,al} Xs, Xs+1, Xt, Xt+1, [Xn]` (64-bit halves; `rs` and `rt` even).
    pub fn casp(&mut self, ord: u8, rs: u32, rt: u32, rnn: u32) -> &mut Self {
        let (a, rr) = ar(ord);
        let w = 0x4820_7C00 | (a << 22) | (rr << 15) | (rs << 16) | (rnn << 5) | rt;
        self.raw(w, format!("casp{} x{rs}, x{}, x{rt}, x{}, [x{rnn}]", ord_sfx(ord), rs + 1, rt + 1))
    }

    /// `ldar{b,h} Rt, [Xn]`
    pub fn ldar(&mut self, sz: u32, rt: u32, rnn: u32) -> &mut Self {
        let w = (sz << 30) | 0x08DF_FC00 | (rnn << 5) | rt;
        self.raw(w, format!("ldar{} {}, [x{rnn}]", sfx(sz), r(sz, rt)))
    }

    /// `stlr{b,h} Rt, [Xn]`
    pub fn stlr(&mut self, sz: u32, rt: u32, rnn: u32) -> &mut Self {
        let w = (sz << 30) | 0x089F_FC00 | (rnn << 5) | rt;
        self.raw(w, format!("stlr{} {}, [x{rnn}]", sfx(sz), r(sz, rt)))
    }

    /// `dmb ish` (full) or `dmb ishld` (loads).
    pub fn dmb(&mut self, ld_only: bool) -> &mut Self {
        if ld_only { self.raw(0xD503_39BF, "dmb ishld") } else { self.raw(0xD503_3BBF, "dmb ish") }
    }

    /// `ldp xa, xb, [xn, #off]` and `stp`, signed offset form, `off` a multiple of 8 in -512..504.
    pub fn ldp(&mut self, ra: u32, rb: u32, rnn: u32, off: i32) -> &mut Self {
        let w = 0xA940_0000 | (((off / 8) as u32 & 0x7F) << 15) | (rb << 10) | (rnn << 5) | ra;
        self.raw(w, format!("ldp x{ra}, x{rb}, [{}, #{off}]", if rnn == 31 { "sp".into() } else { format!("x{rnn}") }))
    }

    pub fn stp(&mut self, ra: u32, rb: u32, rnn: u32, off: i32) -> &mut Self {
        let w = 0xA900_0000 | (((off / 8) as u32 & 0x7F) << 15) | (rb << 10) | (rnn << 5) | ra;
        self.raw(w, format!("stp x{ra}, x{rb}, [{}, #{off}]", if rnn == 31 { "sp".into() } else { format!("x{rnn}") }))
    }

    /// `b.<cond>` backwards by `words` instructions (the branch itself is the last word counted... it targets
    /// `words` words before itself).
    pub fn b_cond_back(&mut self, cond: u32, words: u32) -> &mut Self {
        let imm = (-(words as i32)) as u32 & 0x7FFFF;
        self.raw(0x5400_0000 | (imm << 5) | cond, format!("b.{} #-{}", cond_name(cond), words * 4))
    }
}
