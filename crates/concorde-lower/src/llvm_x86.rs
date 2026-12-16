//! Extended `core::arch::x86` / `x86_64` LLVM intrinsics lowered into pure target-agnostic IR (zero ARM64 ops):
//! ADX (`addcarry`/`subborrow`), SSE3 (`ldu.dq`), SSSE3/AVX2 (`pmadd.ub.sw`/`pmul.hr.sw`/`psign`), SSE/SSE2/AVX
//! float compares (`cmp.*`), SSE4.1/AVX rounding (`round.*`, `insertps`, `dpps`, `dppd`, `phminposuw`), F16C
//! (`vcvtps2ph`/`vcvtph2ps`), PCLMULQDQ (`pclmulqdq`), SSE4.2 CRC32C (`crc32.*`), SHA-NI (`sha1*`/`sha256*`),
//! and AES-NI (`aesenc`/`aesenclast`/`aesdec`/`aesdeclast`/`aesimc`/`aeskeygenassist`).

use crate::R;
use crate::expr::V;
use crate::fx::Fx;
use concorde_codegen::ir::Slot;
use concorde_codegen::opcodes::*;

#[rustfmt::skip]
const AES_SBOX: [u8; 256] = [
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16,
];

#[rustfmt::skip]
const AES_INV_SBOX: [u8; 256] = [
    0x52,0x09,0x6a,0xd5,0x30,0x36,0xa5,0x38,0xbf,0x40,0xa3,0x9e,0x81,0xf3,0xd7,0xfb,
    0x7c,0xe3,0x39,0x82,0x9b,0x2f,0xff,0x87,0x34,0x8e,0x43,0x44,0xc4,0xde,0xe9,0xcb,
    0x54,0x7b,0x94,0x32,0xa6,0xc2,0x23,0x3d,0xee,0x4c,0x95,0x0b,0x42,0xfa,0xc3,0x4e,
    0x08,0x2e,0xa1,0x66,0x28,0xd9,0x24,0xb2,0x76,0x5b,0xa2,0x49,0x6d,0x8b,0xd1,0x25,
    0x72,0xf8,0xf6,0x64,0x86,0x68,0x98,0x16,0xd4,0xa4,0x5c,0xcc,0x5d,0x65,0xb6,0x92,
    0x6c,0x70,0x48,0x50,0xfd,0xed,0xb9,0xda,0x5e,0x15,0x46,0x57,0xa7,0x8d,0x9d,0x84,
    0x90,0xd8,0xab,0x00,0x8c,0xbc,0xd3,0x0a,0xf7,0xe4,0x58,0x05,0xb8,0xb3,0x45,0x06,
    0xd0,0x2c,0x1e,0x8f,0xca,0x3f,0x0f,0x02,0xc1,0xaf,0xbd,0x03,0x01,0x13,0x8a,0x6b,
    0x3a,0x91,0x11,0x41,0x4f,0x67,0xdc,0xea,0x97,0xf2,0xcf,0xce,0xf0,0xb4,0xe6,0x73,
    0x96,0xac,0x74,0x22,0xe7,0xad,0x35,0x85,0xe2,0xf9,0x37,0xe8,0x1c,0x75,0xdf,0x6e,
    0x47,0xf1,0x1a,0x71,0x1d,0x29,0xc5,0x89,0x6f,0xb7,0x62,0x0e,0xaa,0x18,0xbe,0x1b,
    0xfc,0x56,0x3e,0x4b,0xc6,0xd2,0x79,0x20,0x9a,0xdb,0xc0,0xfe,0x78,0xcd,0x5a,0xf4,
    0x1f,0xdd,0xa8,0x33,0x88,0x07,0xc7,0x31,0xb1,0x12,0x10,0x59,0x27,0x80,0xec,0x5f,
    0x60,0x51,0x7f,0xa9,0x19,0xb5,0x4a,0x0d,0x2d,0xe5,0x7a,0x9f,0x93,0xc9,0x9c,0xef,
    0xa0,0xe0,0x3b,0x4d,0xae,0x2a,0xf5,0xb0,0xc8,0xeb,0xbb,0x3c,0x83,0x53,0x99,0x61,
    0x17,0x2b,0x04,0x7e,0xba,0x77,0xd6,0x26,0xe1,0x69,0x14,0x63,0x55,0x21,0x0c,0x7d,
];

const SHIFT_ROWS: [u32; 16] = [0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11];
const INV_SHIFT_ROWS: [u32; 16] = [0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3];

impl Fx<'_, '_, '_> {
    fn ror32(&mut self, x: Slot, n: u64) -> Slot {
        let kn = self.konst(TY_I32, n);
        let kr = self.konst(TY_I32, 32 - n);
        let lo = self.b.bin_new(OP_LSHR, TY_I32, x, kn);
        let hi = self.b.bin_new(OP_SHL, TY_I32, x, kr);
        self.b.bin_new(OP_OR, TY_I32, lo, hi)
    }

    fn rol32(&mut self, x: Slot, n: u64) -> Slot {
        self.ror32(x, 32 - n)
    }

    fn sha256_s0(&mut self, x: Slot) -> Slot {
        let a = self.ror32(x, 7);
        let b = self.ror32(x, 18);
        let k3 = self.konst(TY_I32, 3);
        let c = self.b.bin_new(OP_LSHR, TY_I32, x, k3);
        let t = self.b.bin_new(OP_XOR, TY_I32, a, b);
        self.b.bin_new(OP_XOR, TY_I32, t, c)
    }

    fn sha256_s1(&mut self, x: Slot) -> Slot {
        let a = self.ror32(x, 17);
        let b = self.ror32(x, 19);
        let k10 = self.konst(TY_I32, 10);
        let c = self.b.bin_new(OP_LSHR, TY_I32, x, k10);
        let t = self.b.bin_new(OP_XOR, TY_I32, a, b);
        self.b.bin_new(OP_XOR, TY_I32, t, c)
    }

    fn sha256_cap_s0(&mut self, x: Slot) -> Slot {
        let a = self.ror32(x, 2);
        let b = self.ror32(x, 13);
        let c = self.ror32(x, 22);
        let t = self.b.bin_new(OP_XOR, TY_I32, a, b);
        self.b.bin_new(OP_XOR, TY_I32, t, c)
    }

    fn sha256_cap_s1(&mut self, x: Slot) -> Slot {
        let a = self.ror32(x, 6);
        let b = self.ror32(x, 11);
        let c = self.ror32(x, 25);
        let t = self.b.bin_new(OP_XOR, TY_I32, a, b);
        self.b.bin_new(OP_XOR, TY_I32, t, c)
    }

    fn aes_xtime(&mut self, b: Slot) -> Slot {
        let k1 = self.konst(TY_I8, 1);
        let k7 = self.konst(TY_I8, 7);
        let poly = self.konst(TY_I8, 0x1B);
        let sh = self.b.bin_new(OP_SHL, TY_I8, b, k1);
        let msb = self.b.bin_new(OP_LSHR, TY_I8, b, k7);
        let mask = self.tmp(TY_I8);
        self.b.op(OP_NEG, TY_I8, 0, mask, msb, 0);
        let corr = self.b.bin_new(OP_AND, TY_I8, mask, poly);
        self.b.bin_new(OP_XOR, TY_I8, sh, corr)
    }

    fn aes_mix_col(&mut self, s: [Slot; 4]) -> [Slot; 4] {
        let t01 = self.b.bin_new(OP_XOR, TY_I8, s[0], s[1]);
        let t23 = self.b.bin_new(OP_XOR, TY_I8, s[2], s[3]);
        let t = self.b.bin_new(OP_XOR, TY_I8, t01, t23);
        let mut out = [0; 4];
        for i in 0..4 {
            let pair = self.b.bin_new(OP_XOR, TY_I8, s[i], s[(i + 1) & 3]);
            let xt = self.aes_xtime(pair);
            let a = self.b.bin_new(OP_XOR, TY_I8, s[i], t);
            out[i] = self.b.bin_new(OP_XOR, TY_I8, a, xt);
        }
        out
    }

    fn aes_inv_mix_col(&mut self, s: [Slot; 4]) -> [Slot; 4] {
        let d02 = self.b.bin_new(OP_XOR, TY_I8, s[0], s[2]);
        let u1 = self.aes_xtime(d02);
        let u = self.aes_xtime(u1);
        let d13 = self.b.bin_new(OP_XOR, TY_I8, s[1], s[3]);
        let v1 = self.aes_xtime(d13);
        let v = self.aes_xtime(v1);
        let pre = [
            self.b.bin_new(OP_XOR, TY_I8, s[0], u),
            self.b.bin_new(OP_XOR, TY_I8, s[1], v),
            self.b.bin_new(OP_XOR, TY_I8, s[2], u),
            self.b.bin_new(OP_XOR, TY_I8, s[3], v),
        ];
        self.aes_mix_col(pre)
    }

    fn aes_sbox_lookup(&mut self, tbl_ptr: Slot, b: Slot) -> Slot {
        let idx = self.int_conv(b, TY_I8, TY_I64, false);
        let p = self.scaled_ptr(tbl_ptr, idx, 1);
        let d = self.tmp(TY_I8);
        self.b.load(TY_I8, d, p, 0);
        d
    }

    /// Extended x86_64 LLVM intrinsics dispatched from `llvm.rs::x86_arch_call`.
    pub(crate) fn x86_arch_call_ext(&mut self, link: &str, argn: &[u32], ret: u32) -> R<Option<V>> {
        match link {
            // ADX `addcarry` / `subborrow`: `(c_in: u8, a: u32|u64, b: u32|u64) -> (u8, u32|u64)`.
            "llvm.x86.addcarry.32"
            | "llvm.x86.addcarry.64"
            | "llvm.x86.subborrow.32"
            | "llvm.x86.subborrow.64"
            | "llvm.x86.addcarryx.u32"
            | "llvm.x86.addcarryx.u64" => {
                let (cv, _) = self.expr_t(argn[0])?;
                let (av, _) = self.expr_t(argn[1])?;
                let (bv, _) = self.expr_t(argn[2])?;
                let ity = if link.ends_with("32") { TY_I32 } else { TY_I64 };
                let is_sub = link.contains("subborrow");
                let c8 = self.sc(cv, TY_I8)?;
                let a = self.sc(av, ity)?;
                let b = self.sc(bv, ity)?;
                let z8 = self.konst(TY_I8, 0);
                let cbit = self.b.cmp_new(OP_ICMP_NE, TY_I8, c8, z8);
                let cin = self.int_conv(cbit, TY_I8, ity, false);
                let op = if is_sub { OP_SUBOVF_U } else { OP_ADDOVF_U };
                let p1 = self.b.pair_slot(ity);
                self.b.bin(op, ity, p1, a, b);
                let s1 = self.ld(crate::fx::Pl { b: crate::fx::Base::Fr(p1), off: 0, meta: None }, ity);
                let o1 = self.ld(
                    crate::fx::Pl { b: crate::fx::Base::Fr(p1), off: crate::place::tsize(ity), meta: None },
                    TY_I8,
                );
                let p2 = self.b.pair_slot(ity);
                self.b.bin(op, ity, p2, s1, cin);
                let s2 = self.ld(crate::fx::Pl { b: crate::fx::Base::Fr(p2), off: 0, meta: None }, ity);
                let o2 = self.ld(
                    crate::fx::Pl { b: crate::fx::Base::Fr(p2), off: crate::place::tsize(ity), meta: None },
                    TY_I8,
                );
                let carry = self.b.bin_new(OP_OR, TY_I8, o1, o2);
                let rtl = self.tl(ret)?;
                return Ok(Some(V::Mem(self.store_pair(&rtl, TY_I8, carry, ity, s2)?)));
            }
            // SSSE3 / AVX2 `pmaddubsw`: `(a: u8xN, b: i8xN) -> i16x(N/2)` saturating pairwise multiply-add.
            "llvm.x86.ssse3.pmadd.ub.sw.128" | "llvm.x86.avx2.pmadd.ub.sw" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (bv, bt) = self.expr_t(argn[1])?;
                let (atl, btl, rtl) = (self.tl(at)?, self.tl(bt)?, self.tl(ret)?);
                let (ap, bp) = (self.v_place(av, &atl), self.v_place(bv, &btl));
                let out = self.obj(rtl.size, rtl.align);
                let lo_k = self.konst(TY_I32, (-32768i32) as u32 as u64);
                let hi_k = self.konst(TY_I32, 32767);
                for i in 0..(rtl.size / 2) {
                    let la0 = self.ld(ap.at(i * 2), TY_I8);
                    let lb0 = self.ld(bp.at(i * 2), TY_I8);
                    let la1 = self.ld(ap.at(i * 2 + 1), TY_I8);
                    let lb1 = self.ld(bp.at(i * 2 + 1), TY_I8);
                    let a0 = self.int_conv(la0, TY_I8, TY_I32, false);
                    let b0 = self.int_conv(lb0, TY_I8, TY_I32, true);
                    let a1 = self.int_conv(la1, TY_I8, TY_I32, false);
                    let b1 = self.int_conv(lb1, TY_I8, TY_I32, true);
                    let p0 = self.b.bin_new(OP_MUL, TY_I32, a0, b0);
                    let p1 = self.b.bin_new(OP_MUL, TY_I32, a1, b1);
                    let sum = self.b.bin_new(OP_ADD, TY_I32, p0, p1);
                    let cl = self.tmp(TY_I32);
                    let (chk_hi, set_lo, set_hi, done) =
                        (self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block());
                    self.b.jmp_cmp(OP_JMP_SLT, TY_I32, sum, lo_k, set_lo);
                    self.goto(chk_hi);
                    self.b.place(chk_hi);
                    self.b.jmp_cmp(OP_JMP_SLT, TY_I32, hi_k, sum, set_hi);
                    self.b.copy(TY_I32, cl, sum);
                    self.goto(done);
                    self.b.place(set_lo);
                    self.b.copy(TY_I32, cl, lo_k);
                    self.goto(done);
                    self.b.place(set_hi);
                    self.b.copy(TY_I32, cl, hi_k);
                    self.goto(done);
                    self.b.place(done);
                    let narrow = self.int_conv(cl, TY_I32, TY_I16, false);
                    self.st(out.at(i * 2), TY_I16, narrow);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            // SSSE3 / AVX2 `pmulhrsw`: `((i32(a) * i32(b) + 0x4000) >> 15) as i16`.
            "llvm.x86.ssse3.pmul.hr.sw.128" | "llvm.x86.avx2.pmul.hr.sw" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (bv, bt) = self.expr_t(argn[1])?;
                let (atl, btl, rtl) = (self.tl(at)?, self.tl(bt)?, self.tl(ret)?);
                let (ap, bp) = (self.v_place(av, &atl), self.v_place(bv, &btl));
                let out = self.obj(rtl.size, rtl.align);
                let rnd = self.konst(TY_I32, 0x4000);
                let k15 = self.konst(TY_I32, 15);
                for i in 0..(rtl.size / 2) {
                    let la = self.ld(ap.at(i * 2), TY_I16);
                    let lb = self.ld(bp.at(i * 2), TY_I16);
                    let a = self.int_conv(la, TY_I16, TY_I32, true);
                    let b = self.int_conv(lb, TY_I16, TY_I32, true);
                    let prod = self.b.bin_new(OP_MUL, TY_I32, a, b);
                    let biased = self.b.bin_new(OP_ADD, TY_I32, prod, rnd);
                    let shifted = self.b.bin_new(OP_ASHR, TY_I32, biased, k15);
                    let narrow = self.int_conv(shifted, TY_I32, TY_I16, false);
                    self.st(out.at(i * 2), TY_I16, narrow);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            // SSSE3 / AVX2 `psign.{b,w,d}`: `b < 0 ? -a : (b == 0 ? 0 : a)`.
            "llvm.x86.ssse3.psign.b.128"
            | "llvm.x86.ssse3.psign.w.128"
            | "llvm.x86.ssse3.psign.d.128"
            | "llvm.x86.avx2.psign.b"
            | "llvm.x86.avx2.psign.w"
            | "llvm.x86.avx2.psign.d" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (bv, bt) = self.expr_t(argn[1])?;
                let (atl, btl, rtl) = (self.tl(at)?, self.tl(bt)?, self.tl(ret)?);
                let (ap, bp) = (self.v_place(av, &atl), self.v_place(bv, &btl));
                let out = self.obj(rtl.size, rtl.align);
                let (ety, esz) = if link.contains(".b") {
                    (TY_I8, 1u32)
                } else if link.contains(".w") {
                    (TY_I16, 2u32)
                } else {
                    (TY_I32, 4u32)
                };
                let zero = self.konst(ety, 0);
                for i in 0..(rtl.size / esz) {
                    let x = self.ld(ap.at(i * esz), ety);
                    let y = self.ld(bp.at(i * esz), ety);
                    let d = self.tmp(ety);
                    let (chk_neg, is_zero, is_neg, done) =
                        (self.b.new_block(), self.b.new_block(), self.b.new_block(), self.b.new_block());
                    self.b.jmp_cmp(OP_JMP_EQ, ety, y, zero, is_zero);
                    self.goto(chk_neg);
                    self.b.place(chk_neg);
                    self.b.jmp_cmp(OP_JMP_SLT, ety, y, zero, is_neg);
                    self.b.copy(ety, d, x);
                    self.goto(done);
                    self.b.place(is_zero);
                    self.b.copy(ety, d, zero);
                    self.goto(done);
                    self.b.place(is_neg);
                    self.b.op(OP_NEG, ety, 0, d, x, 0);
                    self.goto(done);
                    self.b.place(done);
                    self.st(out.at(i * esz), ety, d);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            // F16C `vcvtps2ph.{128,256}` (`f32x4|8 -> i16x8`) and `vcvtph2ps.{128,256}` (`i16x8 -> f32x4|8`).
            "llvm.x86.vcvtps2ph.128" | "llvm.x86.vcvtps2ph.256" => {
                let (av, at) = self.expr_t(argn[0])?;
                let _ = self.expr_t(argn[1])?;
                let (atl, rtl) = (self.tl(at)?, self.tl(ret)?);
                let ap = self.v_place(av, &atl);
                let out = self.obj(rtl.size, rtl.align);
                self.zero(out, rtl.size);
                for i in 0..(atl.size / 4) {
                    let f = self.ld(ap.at(i * 4), TY_F32);
                    let h = self.half_from(f, TY_F32);
                    self.st(out.at(i * 2), TY_I16, h);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "llvm.x86.vcvtph2ps.128" | "llvm.x86.vcvtph2ps.256" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (atl, rtl) = (self.tl(at)?, self.tl(ret)?);
                let ap = self.v_place(av, &atl);
                let out = self.obj(rtl.size, rtl.align);
                for i in 0..(rtl.size / 4) {
                    let h = self.ld(ap.at(i * 2), TY_I16);
                    let f = self.half_to(h, TY_F32);
                    self.st(out.at(i * 4), TY_F32, f);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            // SSE / SSE2 / AVX predicate float comparisons (`cmp.{ps,ss,pd,sd}` -> all-1s / 0 mask lanes).
            "llvm.x86.sse.cmp.ps"
            | "llvm.x86.sse.cmp.ss"
            | "llvm.x86.sse2.cmp.pd"
            | "llvm.x86.sse2.cmp.sd"
            | "llvm.x86.avx.cmp.ps.256"
            | "llvm.x86.avx.cmp.pd.256" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (bv, bt) = self.expr_t(argn[1])?;
                let imm_t = self.nty(argn[2])?;
                let pred = (self.arch_imm(argn[2], imm_t)? as u32) & 0x1F;
                let (atl, btl, rtl) = (self.tl(at)?, self.tl(bt)?, self.tl(ret)?);
                let (ap, bp) = (self.v_place(av, &atl), self.v_place(bv, &btl));
                let out = self.obj(rtl.size, rtl.align);
                self.copy(out, ap, rtl.size);
                let is_f64 = link.contains(".pd") || link.contains(".sd");
                let is_scalar = link.ends_with(".ss") || link.ends_with(".sd");
                let (fty, mty, esz) = if is_f64 { (TY_F64, TY_I64, 8u32) } else { (TY_F32, TY_I32, 4u32) };
                let n = if is_scalar { 1 } else { rtl.size / esz };
                let one8 = self.konst(TY_I8, 1);
                for i in 0..n {
                    let x = self.ld(ap.at(i * esz), fty);
                    let y = self.ld(bp.at(i * esz), fty);
                    let bit = match pred {
                        0 | 16 => self.b.cmp_new(OP_FCMP_EQ, fty, x, y),
                        1 | 17 => self.b.cmp_new(OP_FCMP_LT, fty, x, y),
                        2 | 18 => self.b.cmp_new(OP_FCMP_LE, fty, x, y),
                        3 | 19 => {
                            let ox = self.b.cmp_new(OP_FCMP_NE, fty, x, x);
                            let oy = self.b.cmp_new(OP_FCMP_NE, fty, y, y);
                            self.b.bin_new(OP_OR, TY_I8, ox, oy)
                        }
                        4 | 20 => self.b.cmp_new(OP_FCMP_NE, fty, x, y),
                        5 | 21 => {
                            let c = self.b.cmp_new(OP_FCMP_LT, fty, x, y);
                            self.b.bin_new(OP_XOR, TY_I8, c, one8)
                        }
                        6 | 22 => {
                            let c = self.b.cmp_new(OP_FCMP_LE, fty, x, y);
                            self.b.bin_new(OP_XOR, TY_I8, c, one8)
                        }
                        7 | 23 => {
                            let ox = self.b.cmp_new(OP_FCMP_EQ, fty, x, x);
                            let oy = self.b.cmp_new(OP_FCMP_EQ, fty, y, y);
                            self.b.bin_new(OP_AND, TY_I8, ox, oy)
                        }
                        8 | 24 => {
                            let eq = self.b.cmp_new(OP_FCMP_EQ, fty, x, y);
                            let nx = self.b.cmp_new(OP_FCMP_NE, fty, x, x);
                            let ny = self.b.cmp_new(OP_FCMP_NE, fty, y, y);
                            let u = self.b.bin_new(OP_OR, TY_I8, nx, ny);
                            self.b.bin_new(OP_OR, TY_I8, eq, u)
                        }
                        9 | 25 => {
                            let c = self.b.cmp_new(OP_FCMP_GE, fty, x, y);
                            self.b.bin_new(OP_XOR, TY_I8, c, one8)
                        }
                        10 | 26 => {
                            let c = self.b.cmp_new(OP_FCMP_GT, fty, x, y);
                            self.b.bin_new(OP_XOR, TY_I8, c, one8)
                        }
                        11 | 27 => self.konst(TY_I8, 0),
                        12 | 28 => {
                            let ne = self.b.cmp_new(OP_FCMP_NE, fty, x, y);
                            let ox = self.b.cmp_new(OP_FCMP_EQ, fty, x, x);
                            let oy = self.b.cmp_new(OP_FCMP_EQ, fty, y, y);
                            let o = self.b.bin_new(OP_AND, TY_I8, ox, oy);
                            self.b.bin_new(OP_AND, TY_I8, ne, o)
                        }
                        13 | 29 => self.b.cmp_new(OP_FCMP_GE, fty, x, y),
                        14 | 30 => self.b.cmp_new(OP_FCMP_GT, fty, x, y),
                        _ => one8,
                    };
                    let wide = self.int_conv(bit, TY_I8, mty, false);
                    let mask = self.tmp(mty);
                    self.b.op(OP_NEG, mty, 0, mask, wide, 0);
                    self.st(out.at(i * esz), mty, mask);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            // SSE4.1 / AVX `round.{ps,pd,ss,sd}`: round lanes using C `nearbyint`/`floor`/`ceil`/`trunc`.
            "llvm.x86.sse41.round.ps"
            | "llvm.x86.sse41.round.pd"
            | "llvm.x86.sse41.round.ss"
            | "llvm.x86.sse41.round.sd"
            | "llvm.x86.avx.round.ps.256"
            | "llvm.x86.avx.round.pd.256" => {
                let is_scalar = link.ends_with(".ss") || link.ends_with(".sd");
                let (av, at) = self.expr_t(argn[0])?;
                let (src_v, src_t, imm_idx) = if is_scalar {
                    let (bv, bt) = self.expr_t(argn[1])?;
                    (bv, bt, 2usize)
                } else {
                    (av, at, 1usize)
                };
                let imm_t = self.nty(argn[imm_idx])?;
                let mode = (self.arch_imm(argn[imm_idx], imm_t)? as u32) & 3;
                let (atl, stl, rtl) = (self.tl(at)?, self.tl(src_t)?, self.tl(ret)?);
                let (ap, sp) = (self.v_place(av, &atl), self.v_place(src_v, &stl));
                let out = self.obj(rtl.size, rtl.align);
                self.copy(out, ap, rtl.size);
                let is_f64 = link.contains(".pd") || link.contains(".sd");
                let (fty, esz) = if is_f64 { (TY_F64, 8u32) } else { (TY_F32, 4u32) };
                let cname = match (mode, is_f64) {
                    (1, false) => "floorf",
                    (1, true) => "floor",
                    (2, false) => "ceilf",
                    (2, true) => "ceil",
                    (3, false) => "truncf",
                    (3, true) => "trunc",
                    (_, false) => "nearbyintf",
                    (_, true) => "nearbyint",
                };
                let imp = self.import_c(cname);
                let n = if is_scalar { 1 } else { rtl.size / esz };
                for i in 0..n {
                    let x = self.ld(sp.at(i * esz), fty);
                    self.b.op(OP_ARGF, fty, 0, 0, x, 0);
                    self.b.op(OP_CALLEXT, TY_I64, 0, 0, imp.0, 0);
                    let r = self.tmp(fty);
                    self.b.op(OP_RETVALF, fty, 0, r, 0, 0);
                    self.st(out.at(i * esz), fty, r);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            // SSE4.1 `insertps` (`(a, b, imm8) -> __m128`).
            "llvm.x86.sse41.insertps" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (bv, bt) = self.expr_t(argn[1])?;
                let imm_t = self.nty(argn[2])?;
                let imm = (self.arch_imm(argn[2], imm_t)? as u32) & 0xFF;
                let (atl, btl, rtl) = (self.tl(at)?, self.tl(bt)?, self.tl(ret)?);
                let (ap, bp) = (self.v_place(av, &atl), self.v_place(bv, &btl));
                let out = self.obj(rtl.size, rtl.align);
                self.copy(out, ap, rtl.size);
                let src_lane = (imm >> 6) & 3;
                let dst_lane = (imm >> 4) & 3;
                let elem = self.ld(bp.at(src_lane * 4), TY_I32);
                self.st(out.at(dst_lane * 4), TY_I32, elem);
                let zero = self.konst(TY_I32, 0);
                for lane in 0..4u32 {
                    if (imm >> lane) & 1 != 0 {
                        self.st(out.at(lane * 4), TY_I32, zero);
                    }
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            // SSE4.1 `dpps` / `dppd`: masked float dot product.
            "llvm.x86.sse41.dpps" | "llvm.x86.sse41.dppd" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (bv, bt) = self.expr_t(argn[1])?;
                let imm_t = self.nty(argn[2])?;
                let imm = (self.arch_imm(argn[2], imm_t)? as u32) & 0xFF;
                let (atl, btl, rtl) = (self.tl(at)?, self.tl(bt)?, self.tl(ret)?);
                let (ap, bp) = (self.v_place(av, &atl), self.v_place(bv, &btl));
                let out = self.obj(rtl.size, rtl.align);
                let is_f64 = link.ends_with("dppd");
                let (fty, esz, n) = if is_f64 { (TY_F64, 8u32, 2u32) } else { (TY_F32, 4u32, 4u32) };
                let zero = self.konst(fty, 0);
                let mut sum = zero;
                for i in 0..n {
                    if (imm >> (4 + i)) & 1 != 0 {
                        let x = self.ld(ap.at(i * esz), fty);
                        let y = self.ld(bp.at(i * esz), fty);
                        let p = self.b.bin_new(OP_FMUL, fty, x, y);
                        sum = self.b.bin_new(OP_FADD, fty, sum, p);
                    }
                }
                for i in 0..n {
                    let v = if (imm >> i) & 1 != 0 { sum } else { zero };
                    self.st(out.at(i * esz), fty, v);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            // PCLMULQDQ / VPCLMULQDQ (128/256/512-bit): per-128-bit-lane 64x64 -> 128-bit GF(2) carryless multiply.
            "llvm.x86.pclmulqdq" | "llvm.x86.pclmulqdq.256" | "llvm.x86.pclmulqdq.512" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (bv, bt) = self.expr_t(argn[1])?;
                let imm_t = self.nty(argn[2])?;
                let imm = self.arch_imm(argn[2], imm_t)? as u32;
                let (atl, btl, rtl) = (self.tl(at)?, self.tl(bt)?, self.tl(ret)?);
                let (ap, bp) = (self.v_place(av, &atl), self.v_place(bv, &btl));
                let out = self.obj(rtl.size, rtl.align);
                let a_off = if imm & 0x01 != 0 { 8u32 } else { 0u32 };
                let b_off = if imm & 0x10 != 0 { 8u32 } else { 0u32 };
                let zero = self.konst(TY_I64, 0);
                let one = self.konst(TY_I64, 1);
                let k64 = self.konst(TY_I64, 64);
                for lane in 0..(rtl.size / 16) {
                    let base = lane * 16;
                    let a = self.ld(ap.at(base + a_off), TY_I64);
                    let b = self.ld(bp.at(base + b_off), TY_I64);
                    let lo = self.tmp(TY_I64);
                    let hi = self.tmp(TY_I64);
                    let idx = self.tmp(TY_I64);
                    self.b.copy(TY_I64, lo, zero);
                    self.b.copy(TY_I64, hi, zero);
                    self.b.copy(TY_I64, idx, zero);
                    let (head, body, skip_hi, next, done) = (
                        self.b.new_block(),
                        self.b.new_block(),
                        self.b.new_block(),
                        self.b.new_block(),
                        self.b.new_block(),
                    );
                    self.enter(head);
                    self.b.jmp_cmp(OP_JMP_ULT, TY_I64, idx, k64, body);
                    self.goto(done);
                    self.b.place(body);
                    let bs = self.b.bin_new(OP_LSHR, TY_I64, b, idx);
                    let bit = self.b.bin_new(OP_AND, TY_I64, bs, one);
                    self.b.jmp_cmp(OP_JMP_EQ, TY_I64, bit, zero, next);
                    let sh_lo = self.b.bin_new(OP_SHL, TY_I64, a, idx);
                    self.b.bin(OP_XOR, TY_I64, lo, lo, sh_lo);
                    self.b.jmp_cmp(OP_JMP_EQ, TY_I64, idx, zero, skip_hi);
                    let rsh = self.b.bin_new(OP_SUB, TY_I64, k64, idx);
                    let sh_hi = self.b.bin_new(OP_LSHR, TY_I64, a, rsh);
                    self.b.bin(OP_XOR, TY_I64, hi, hi, sh_hi);
                    self.goto(skip_hi);
                    self.b.place(skip_hi);
                    self.goto(next);
                    self.b.place(next);
                    self.b.bin(OP_ADD, TY_I64, idx, idx, one);
                    self.goto(head);
                    self.b.place(done);
                    self.st(out.at(base), TY_I64, lo);
                    self.st(out.at(base + 8), TY_I64, hi);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            // SSE4.2 CRC32C (`0x82F63B78` reflected polynomial).
            "llvm.x86.sse42.crc32.32.8"
            | "llvm.x86.sse42.crc32.32.16"
            | "llvm.x86.sse42.crc32.32.32"
            | "llvm.x86.sse42.crc32.64.64" => {
                let (cv, _) = self.expr_t(argn[0])?;
                let (vv, _) = self.expr_t(argn[1])?;
                let (cty, vty, nbits) = match link {
                    "llvm.x86.sse42.crc32.32.8" => (TY_I32, TY_I8, 8u64),
                    "llvm.x86.sse42.crc32.32.16" => (TY_I32, TY_I16, 16u64),
                    "llvm.x86.sse42.crc32.32.32" => (TY_I32, TY_I32, 32u64),
                    _ => (TY_I64, TY_I64, 64u64),
                };
                let c0 = self.sc(cv, cty)?;
                let v0 = self.sc(vv, vty)?;
                let c64 = self.int_conv(c0, cty, TY_I64, false);
                let v64 = self.int_conv(v0, vty, TY_I64, false);
                let mask32 = self.konst(TY_I64, 0xFFFF_FFFF);
                let c_lo = self.b.bin_new(OP_AND, TY_I64, c64, mask32);
                let acc = self.tmp(TY_I64);
                self.b.bin(OP_XOR, TY_I64, acc, c_lo, v64);
                let idx = self.tmp(TY_I64);
                let zero = self.konst(TY_I64, 0);
                let one = self.konst(TY_I64, 1);
                let lim = self.konst(TY_I64, nbits);
                let poly = self.konst(TY_I64, 0x82F6_3B78);
                self.b.copy(TY_I64, idx, zero);
                let (head, body, done) = (self.b.new_block(), self.b.new_block(), self.b.new_block());
                self.enter(head);
                self.b.jmp_cmp(OP_JMP_ULT, TY_I64, idx, lim, body);
                self.goto(done);
                self.b.place(body);
                let lsb = self.b.bin_new(OP_AND, TY_I64, acc, one);
                let neg = self.tmp(TY_I64);
                self.b.op(OP_NEG, TY_I64, 0, neg, lsb, 0);
                let xor_p = self.b.bin_new(OP_AND, TY_I64, neg, poly);
                let sh = self.b.bin_new(OP_LSHR, TY_I64, acc, one);
                self.b.bin(OP_XOR, TY_I64, acc, sh, xor_p);
                self.b.bin(OP_ADD, TY_I64, idx, idx, one);
                self.goto(head);
                self.b.place(done);
                let res = self.int_conv(acc, TY_I64, cty, false);
                return Ok(Some(V::Sc(res, cty)));
            }
            // SHA-256 (`sha256msg1`, `sha256msg2`, `sha256rnds2`).
            "llvm.x86.sha256msg1" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (bv, bt) = self.expr_t(argn[1])?;
                let (atl, btl, rtl) = (self.tl(at)?, self.tl(bt)?, self.tl(ret)?);
                let (ap, bp) = (self.v_place(av, &atl), self.v_place(bv, &btl));
                let a = [0u32, 4, 8, 12].map(|o| self.ld(ap.at(o), TY_I32));
                let b0 = self.ld(bp.at(0), TY_I32);
                let s = [a[1], a[2], a[3], b0];
                let out = self.obj(rtl.size, rtl.align);
                for i in 0..4usize {
                    let sig = self.sha256_s0(s[i]);
                    let r = self.b.bin_new(OP_ADD, TY_I32, a[i], sig);
                    self.st(out.at(i as u32 * 4), TY_I32, r);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "llvm.x86.sha256msg2" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (bv, bt) = self.expr_t(argn[1])?;
                let (atl, btl, rtl) = (self.tl(at)?, self.tl(bt)?, self.tl(ret)?);
                let (ap, bp) = (self.v_place(av, &atl), self.v_place(bv, &btl));
                let a = [0u32, 4, 8, 12].map(|o| self.ld(ap.at(o), TY_I32));
                let b2 = self.ld(bp.at(8), TY_I32);
                let b3 = self.ld(bp.at(12), TY_I32);
                let s0 = self.sha256_s1(b2);
                let o0 = self.b.bin_new(OP_ADD, TY_I32, a[0], s0);
                let s1 = self.sha256_s1(b3);
                let o1 = self.b.bin_new(OP_ADD, TY_I32, a[1], s1);
                let s2 = self.sha256_s1(o0);
                let o2 = self.b.bin_new(OP_ADD, TY_I32, a[2], s2);
                let s3 = self.sha256_s1(o1);
                let o3 = self.b.bin_new(OP_ADD, TY_I32, a[3], s3);
                let out = self.obj(rtl.size, rtl.align);
                for (i, w) in [o0, o1, o2, o3].into_iter().enumerate() {
                    self.st(out.at(i as u32 * 4), TY_I32, w);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "llvm.x86.sha256rnds2" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (bv, bt) = self.expr_t(argn[1])?;
                let (kv, kt) = self.expr_t(argn[2])?;
                let (atl, btl, ktl, rtl) = (self.tl(at)?, self.tl(bt)?, self.tl(kt)?, self.tl(ret)?);
                let (ap, bp, kp) = (self.v_place(av, &atl), self.v_place(bv, &btl), self.v_place(kv, &ktl));
                let (mut h, mut g, mut d, mut c) = (
                    self.ld(ap.at(0), TY_I32),
                    self.ld(ap.at(4), TY_I32),
                    self.ld(ap.at(8), TY_I32),
                    self.ld(ap.at(12), TY_I32),
                );
                let (mut f, mut e, mut b, mut a) = (
                    self.ld(bp.at(0), TY_I32),
                    self.ld(bp.at(4), TY_I32),
                    self.ld(bp.at(8), TY_I32),
                    self.ld(bp.at(12), TY_I32),
                );
                let wk = [self.ld(kp.at(0), TY_I32), self.ld(kp.at(4), TY_I32)];
                let all1 = self.konst(TY_I32, u32::MAX as u64);
                for w in wk {
                    let ef = self.b.bin_new(OP_AND, TY_I32, e, f);
                    let ne = self.b.bin_new(OP_XOR, TY_I32, e, all1);
                    let neg = self.b.bin_new(OP_AND, TY_I32, ne, g);
                    let ch = self.b.bin_new(OP_XOR, TY_I32, ef, neg);
                    let ab = self.b.bin_new(OP_AND, TY_I32, a, b);
                    let ac = self.b.bin_new(OP_AND, TY_I32, a, c);
                    let bc = self.b.bin_new(OP_AND, TY_I32, b, c);
                    let m0 = self.b.bin_new(OP_XOR, TY_I32, ab, ac);
                    let maj = self.b.bin_new(OP_XOR, TY_I32, m0, bc);
                    let s1 = self.sha256_cap_s1(e);
                    let s0 = self.sha256_cap_s0(a);
                    let t1a = self.b.bin_new(OP_ADD, TY_I32, ch, s1);
                    let t1b = self.b.bin_new(OP_ADD, TY_I32, w, h);
                    let t1 = self.b.bin_new(OP_ADD, TY_I32, t1a, t1b);
                    let t2 = self.b.bin_new(OP_ADD, TY_I32, maj, s0);
                    let new_a = self.b.bin_new(OP_ADD, TY_I32, t1, t2);
                    let new_e = self.b.bin_new(OP_ADD, TY_I32, t1, d);
                    (h, g, f, e, d, c, b, a) = (g, f, e, new_e, c, b, a, new_a);
                }
                let out = self.obj(rtl.size, rtl.align);
                for (i, w) in [f, e, b, a].into_iter().enumerate() {
                    self.st(out.at(i as u32 * 4), TY_I32, w);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            // SHA-1 (`sha1msg1`, `sha1msg2`, `sha1nexte`, `sha1rnds4`).
            "llvm.x86.sha1msg1" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (bv, bt) = self.expr_t(argn[1])?;
                let (atl, btl, rtl) = (self.tl(at)?, self.tl(bt)?, self.tl(ret)?);
                let (ap, bp) = (self.v_place(av, &atl), self.v_place(bv, &btl));
                let a = [0u32, 4, 8, 12].map(|o| self.ld(ap.at(o), TY_I32));
                let b2 = self.ld(bp.at(8), TY_I32);
                let b3 = self.ld(bp.at(12), TY_I32);
                let o3 = self.b.bin_new(OP_XOR, TY_I32, a[3], a[1]);
                let o2 = self.b.bin_new(OP_XOR, TY_I32, a[2], a[0]);
                let o1 = self.b.bin_new(OP_XOR, TY_I32, a[1], b3);
                let o0 = self.b.bin_new(OP_XOR, TY_I32, a[0], b2);
                let out = self.obj(rtl.size, rtl.align);
                for (i, w) in [o0, o1, o2, o3].into_iter().enumerate() {
                    self.st(out.at(i as u32 * 4), TY_I32, w);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "llvm.x86.sha1msg2" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (bv, bt) = self.expr_t(argn[1])?;
                let (atl, btl, rtl) = (self.tl(at)?, self.tl(bt)?, self.tl(ret)?);
                let (ap, bp) = (self.v_place(av, &atl), self.v_place(bv, &btl));
                let a = [0u32, 4, 8, 12].map(|o| self.ld(ap.at(o), TY_I32));
                let b = [0u32, 4, 8].map(|o| self.ld(bp.at(o), TY_I32));
                let x3 = self.b.bin_new(OP_XOR, TY_I32, a[3], b[2]);
                let o3 = self.rol32(x3, 1);
                let x2 = self.b.bin_new(OP_XOR, TY_I32, a[2], b[1]);
                let o2 = self.rol32(x2, 1);
                let x1 = self.b.bin_new(OP_XOR, TY_I32, a[1], b[0]);
                let o1 = self.rol32(x1, 1);
                let x0 = self.b.bin_new(OP_XOR, TY_I32, a[0], o3);
                let o0 = self.rol32(x0, 1);
                let out = self.obj(rtl.size, rtl.align);
                for (i, w) in [o0, o1, o2, o3].into_iter().enumerate() {
                    self.st(out.at(i as u32 * 4), TY_I32, w);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "llvm.x86.sha1nexte" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (bv, bt) = self.expr_t(argn[1])?;
                let (atl, btl, rtl) = (self.tl(at)?, self.tl(bt)?, self.tl(ret)?);
                let (ap, bp) = (self.v_place(av, &atl), self.v_place(bv, &btl));
                let out = self.obj(rtl.size, rtl.align);
                self.copy(out, bp, rtl.size);
                let a3 = self.ld(ap.at(12), TY_I32);
                let b3 = self.ld(bp.at(12), TY_I32);
                let r = self.rol32(a3, 30);
                let s = self.b.bin_new(OP_ADD, TY_I32, b3, r);
                self.st(out.at(12), TY_I32, s);
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "llvm.x86.sha1rnds4" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (bv, bt) = self.expr_t(argn[1])?;
                let imm_t = self.nty(argn[2])?;
                let func = (self.arch_imm(argn[2], imm_t)? as u32) & 3;
                let (atl, btl, rtl) = (self.tl(at)?, self.tl(bt)?, self.tl(ret)?);
                let (ap, bp) = (self.v_place(av, &atl), self.v_place(bv, &btl));
                let (mut d, mut c, mut b, mut a) = (
                    self.ld(ap.at(0), TY_I32),
                    self.ld(ap.at(4), TY_I32),
                    self.ld(ap.at(8), TY_I32),
                    self.ld(ap.at(12), TY_I32),
                );
                let mut e = self.konst(TY_I32, 0);
                let w = [
                    self.ld(bp.at(12), TY_I32),
                    self.ld(bp.at(8), TY_I32),
                    self.ld(bp.at(4), TY_I32),
                    self.ld(bp.at(0), TY_I32),
                ];
                let k_val = match func {
                    0 => 0x5A82_7999u64,
                    1 => 0x6ED9_EBA1u64,
                    2 => 0x8F1B_BCDCu64,
                    _ => 0xCA62_C1D6u64,
                };
                let k = self.konst(TY_I32, k_val);
                let all1 = self.konst(TY_I32, u32::MAX as u64);
                for wi in w {
                    let f = match func {
                        0 => {
                            let bc = self.b.bin_new(OP_AND, TY_I32, b, c);
                            let nb = self.b.bin_new(OP_XOR, TY_I32, b, all1);
                            let nbd = self.b.bin_new(OP_AND, TY_I32, nb, d);
                            self.b.bin_new(OP_XOR, TY_I32, bc, nbd)
                        }
                        1 | 3 => {
                            let t = self.b.bin_new(OP_XOR, TY_I32, b, c);
                            self.b.bin_new(OP_XOR, TY_I32, t, d)
                        }
                        _ => {
                            let bc = self.b.bin_new(OP_AND, TY_I32, b, c);
                            let bd = self.b.bin_new(OP_AND, TY_I32, b, d);
                            let cd = self.b.bin_new(OP_AND, TY_I32, c, d);
                            let t = self.b.bin_new(OP_XOR, TY_I32, bc, bd);
                            self.b.bin_new(OP_XOR, TY_I32, t, cd)
                        }
                    };
                    let ra = self.rol32(a, 5);
                    let t0 = self.b.bin_new(OP_ADD, TY_I32, ra, f);
                    let t1 = self.b.bin_new(OP_ADD, TY_I32, e, k);
                    let t2 = self.b.bin_new(OP_ADD, TY_I32, t0, t1);
                    let new_a = self.b.bin_new(OP_ADD, TY_I32, t2, wi);
                    let new_c = self.rol32(b, 30);
                    (e, d, c, b, a) = (d, c, new_c, a, new_a);
                }
                let out = self.obj(rtl.size, rtl.align);
                for (i, word) in [d, c, b, a].into_iter().enumerate() {
                    self.st(out.at(i as u32 * 4), TY_I32, word);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            // AES-NI (`aesenc`, `aesenclast`, `aesdec`, `aesdeclast`, `aesimc`, `aeskeygenassist`).
            "llvm.x86.aesni.aesenc"
            | "llvm.x86.aesni.aesenclast"
            | "llvm.x86.aesni.aesdec"
            | "llvm.x86.aesni.aesdeclast" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (kv, kt) = self.expr_t(argn[1])?;
                let (atl, ktl, rtl) = (self.tl(at)?, self.tl(kt)?, self.tl(ret)?);
                let (ap, kp) = (self.v_place(av, &atl), self.v_place(kv, &ktl));
                let is_dec = link.contains("aesdec");
                let do_mix = !link.ends_with("last");
                let perm = if is_dec { &INV_SHIFT_ROWS } else { &SHIFT_ROWS };
                let sbox_off = self.cx.rodata(self.b.m, if is_dec { &AES_INV_SBOX } else { &AES_SBOX });
                let sbox_ptr = self.tmp(TY_PTR);
                self.b.global_addr(sbox_ptr, true, sbox_off);
                let mut st = [0u32; 16];
                for i in 0..16usize {
                    let b = self.ld(ap.at(perm[i]), TY_I8);
                    st[i] = self.aes_sbox_lookup(sbox_ptr, b);
                }
                if do_mix {
                    for c in 0..4usize {
                        let col = [st[c * 4], st[c * 4 + 1], st[c * 4 + 2], st[c * 4 + 3]];
                        let m = if is_dec { self.aes_inv_mix_col(col) } else { self.aes_mix_col(col) };
                        st[c * 4..c * 4 + 4].copy_from_slice(&m);
                    }
                }
                let out = self.obj(rtl.size, rtl.align);
                for i in 0..16usize {
                    let rk = self.ld(kp.at(i as u32), TY_I8);
                    let r = self.b.bin_new(OP_XOR, TY_I8, st[i], rk);
                    self.st(out.at(i as u32), TY_I8, r);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "llvm.x86.aesni.aesimc" => {
                let (av, at) = self.expr_t(argn[0])?;
                let (atl, rtl) = (self.tl(at)?, self.tl(ret)?);
                let ap = self.v_place(av, &atl);
                let out = self.obj(rtl.size, rtl.align);
                for c in 0..4u32 {
                    let col = [0, 1, 2, 3].map(|j| self.ld(ap.at(c * 4 + j), TY_I8));
                    let m = self.aes_inv_mix_col(col);
                    for j in 0..4u32 {
                        self.st(out.at(c * 4 + j), TY_I8, m[j as usize]);
                    }
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            "llvm.x86.aesni.aeskeygenassist" => {
                let (av, at) = self.expr_t(argn[0])?;
                let imm_t = self.nty(argn[1])?;
                let rcon = (self.arch_imm(argn[1], imm_t)? as u32) & 0xFF;
                let (atl, rtl) = (self.tl(at)?, self.tl(ret)?);
                let ap = self.v_place(av, &atl);
                let sbox_off = self.cx.rodata(self.b.m, &AES_SBOX);
                let sbox_ptr = self.tmp(TY_PTR);
                self.b.global_addr(sbox_ptr, true, sbox_off);
                let rcon_k = self.konst(TY_I8, rcon as u64);
                let out = self.obj(rtl.size, rtl.align);
                for (half, src_base) in [(0u32, 4u32), (8u32, 12u32)] {
                    let sub = [0u32, 1, 2, 3].map(|j| {
                        let b = self.ld(ap.at(src_base + j), TY_I8);
                        self.aes_sbox_lookup(sbox_ptr, b)
                    });
                    for j in 0..4u32 {
                        self.st(out.at(half + j), TY_I8, sub[j as usize]);
                    }
                    // RotWord(SubWord(x)) ^ rcon (rcon only XORs into byte 0 of the rotated word).
                    let rot0 = self.b.bin_new(OP_XOR, TY_I8, sub[1], rcon_k);
                    self.st(out.at(half + 4), TY_I8, rot0);
                    self.st(out.at(half + 5), TY_I8, sub[2]);
                    self.st(out.at(half + 6), TY_I8, sub[3]);
                    self.st(out.at(half + 7), TY_I8, sub[0]);
                }
                return Ok(Some(self.load_v(out, &rtl)));
            }
            _ => Ok(None),
        }
    }
}
